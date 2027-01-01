"""Staging of fragment tiles for the anchored chunk grams.

``cute_fragment_padded_rows`` (bank-conflict-free row strides),
``cute_fragment_unrolled_loops`` (constexpr element walks), the in-place
read of a whole-tile tf32 ``mma`` operand from staged leaves, the diagonal
walk of a copy that reads a tile by columns, the readonly proof for loads
beside a freshly allocated output, and the fp32-dot seed by total
multiply-adds.  The CPU tests pin the search surface and the generated code;
the GPU tests check the numerics against torch.
"""

from __future__ import annotations

import itertools
import math
import re
from typing import TYPE_CHECKING

import pytest
import torch

import helion
from helion import exc
from helion._compiler.cute.fragment_context import Fragment
from helion._compiler.cute.fragment_context import FragmentContext
from helion._compiler.cute.fragment_context import TileRead
from helion._compiler.cute.fragment_context import broadcast_reads
from helion._compiler.cute.fragment_context import subscript_reads
from helion._testing import DEVICE
from helion._testing import cpu_render_target
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import tcgen05_mma_support
from helion._testing.cute_fragment_kernels import anchored_gram
from helion._testing.cute_fragment_kernels import anchored_gram_reference
from helion._testing.cute_fragment_kernels import batched_dot
from helion._testing.cute_fragment_kernels import gram_inputs
from helion.autotuner.config_fragment import BooleanFragment
import helion.language as hl

if TYPE_CHECKING:
    from collections.abc import Sequence

PAD = "cute_fragment_padded_rows"
UNROLL = "cute_fragment_unrolled_loops"
THREADS = "cute_fragment_threads"
PACKETS = "cute_fragment_packet_loads"
DOT = "cute_fp32_dot"
MMA = "_helion_fragment_mma.mma_tf32("
pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["cute"])]


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _sliced_gram_adjoint(
    k: torch.Tensor, gc: torch.Tensor, dA: torch.Tensor
) -> torch.Tensor:
    """One block pair of the gram adjoint: 16-row sub-block windows over a
    tiled channel axis, two tiny fp32 dots (one over a transposed load) and
    read-modify-write stores into a zero-filled output."""
    BHN = k.size(0)
    C = hl.specialize(k.size(1))
    K = k.size(2)
    dk = torch.zeros([BHN, C, K], dtype=torch.float32, device=k.device)
    block_k = hl.register_block_size(K)
    for tile_b, tile_k in hl.tile([BHN, K], block_size=[1, block_k]):
        rows = 16 + hl.arange(16)
        cols = hl.arange(16)
        gn = gc[tile_b, 16, tile_k]
        k_r = k[tile_b, rows, tile_k].to(torch.float32)
        k_c = k[tile_b, cols, tile_k].to(torch.float32)
        erow = torch.exp2(gc[tile_b, rows, tile_k] - gn[:, None, :])
        ecol = torch.exp2(gn[:, None, :] - gc[tile_b, cols, tile_k])
        kgr = k_r * erow
        kg = k_c * ecol
        dA_b = dA[tile_b, rows, cols]
        d_kgr = hl.dot(dA_b, kg)
        d_kg = hl.dot(dA_b.transpose(-2, -1), kgr)
        dk[tile_b, rows, tile_k] += d_kgr * erow
        dk[tile_b, cols, tile_k] += d_kg * ecol
    return dk


def _sliced_gram_adjoint_reference(
    k: torch.Tensor, gc: torch.Tensor, dA: torch.Tensor
) -> torch.Tensor:
    gn = gc[:, 16, :]
    erow = torch.exp2(gc[:, 16:32, :] - gn[:, None, :])
    ecol = torch.exp2(gn[:, None, :] - gc[:, 0:16, :])
    kgr = k[:, 16:32, :].float() * erow
    kg = k[:, 0:16, :].float() * ecol
    dA_b = dA[:, 16:32, 0:16]
    dk = torch.zeros(k.shape, dtype=torch.float32, device=k.device)
    dk[:, 16:32, :] += (dA_b @ kg) * erow
    dk[:, 0:16, :] += (dA_b.transpose(-2, -1) @ kgr) * ecol
    return dk


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _transposed_products(
    k: torch.Tensor, v: torch.Tensor, w: torch.Tensor
) -> torch.Tensor:
    """The softmax of ``(k.T * w) @ v.exp() + k.T @ v`` for each block.  Both products
    copy the staged tile of ``k`` by columns, into rows of an operand."""
    blocks, _, m = k.shape
    out = torch.empty([blocks, m, v.size(2)], dtype=torch.float32, device=k.device)
    for block in hl.grid(blocks):
        key, value = k[block, :, :], v[block, :, :]
        weighted = key.T * w[block, :][None, :]
        total = hl.dot(weighted, value.exp(), out_dtype=torch.float32)
        total = total + hl.dot(key.T, value, out_dtype=torch.float32)
        out[block, :, :] = torch.softmax(total, dim=-1)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _running_totals(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for row in hl.tile(x.size(0)):
        total = hl.cumsum(x[row, :] + 1, dim=-1)
        out[row, :] = total + total[:, None, :].amax(1) + total.sum(-1)[:, None]
    return out


@pytest.fixture
def _cpu_only():
    with cpu_render_target(mma_support=tcgen05_mma_support()):
        yield


def _config(bound: object, **overrides: object) -> helion.Config:
    spec = bound.config_spec  # type: ignore[attr-defined]
    return helion.Config.from_dict(dict(spec.default_config()) | overrides)


def test_staging_knobs_join_the_search_surface(_cpu_only: None) -> None:
    bound = cpu_bind(anchored_gram, gram_inputs())
    spec = bound.config_spec
    assert spec.cute_fragment_padded_rows_root_ids
    assert spec.cute_fragment_unrolled_loops_root_ids
    fields = spec._flat_fields()
    assert isinstance(fields[PAD], BooleanFragment)
    assert isinstance(fields[UNROLL], BooleanFragment)
    default = spec.default_config()
    assert PAD not in default and UNROLL not in default
    for key in (PAD, UNROLL):
        off = _config(bound, **{key: False})
        spec.normalize(off.config)
        assert off == default
        # Each knob is a coverage witness of its own.
        assert any(
            group.key == key and any(w.value is True for w in group.witnesses)
            for group in spec.compiler_coverage_groups
        )
        with pytest.raises(exc.InvalidConfig, match="complete fragment root"):
            spec.normalize(_config(bound, **{key: 1}).config)


def test_loads_beside_a_fresh_zero_filled_output_are_readonly(
    _cpu_only: None,
) -> None:
    # The gram's outputs are ``torch.zeros`` the host function allocates on
    # every call: a storage no input can alias, so the loads beside its
    # stores are readonly and the packet-load knob is offered.
    bound = cpu_bind(anchored_gram, gram_inputs())
    assert bound.config_spec.cute_fragment_packet_load_root_ids
    assert PACKETS in bound.config_spec._flat_fields()
    code = bound.to_code(_config(bound, **{PACKETS: True}))
    assert "num_bits_per_copy=64" in code  # bf16 packets of q / k


def test_padded_rows_stride_every_staged_tile(_cpu_only: None) -> None:
    bound = cpu_bind(anchored_gram, gram_inputs())
    dense = bound.to_code(_config(bound))
    padded = bound.to_code(_config(bound, **{PAD: True}))
    # [rows, 128] fp32 tiles stride 132 words, [rows, 128] bf16 tiles 136
    # elements (68 words): both put consecutive rows four banks apart.
    assert "* 132 +" not in dense and "* 136 +" not in dense
    assert "* 132 +" in padded and "* 136 +" in padded
    sizes = [int(m) for m in re.findall(r"cute\.make_layout\(\((\d+),\)\)", padded)]
    assert any(size % 132 == 0 for size in sizes)  # rows x 132 fp32
    assert any(size % 136 == 0 for size in sizes)  # rows x 136 bf16
    # The 128-wide anchor row is a single row: nothing to conflict with, so
    # it stays dense; the stores and barriers are unchanged.
    assert "[0 * 132 +" not in padded and "[0 * 128 +" in padded
    assert dense.count(".store(") == padded.count(".store(")
    assert dense.count("sync_threads") == padded.count("sync_threads")


def test_unrolled_loops_walk_slots_as_constexpr(_cpu_only: None) -> None:
    bound = cpu_bind(anchored_gram, gram_inputs())
    rolled = bound.to_code(_config(bound))
    unrolled = bound.to_code(_config(bound, **{UNROLL: True}))
    assert "fragment_slot in cutlass.range_constexpr(" not in rolled
    assert re.search(
        r"for fragment_index(_\d+)? in range\(fragment_thread, 2048, 128\)", rolled
    )
    # 2048 elements over 128 threads: 16 slots, no remainder guard.
    assert "cutlass.range_constexpr(16):" in unrolled
    assert re.search(
        r"fragment_index(_\d+)? = fragment_thread \+ fragment_slot(_\d+)? \* 128",
        unrolled,
    )
    assert not re.search(r"if fragment_index(_\d+)? < 2048", unrolled)
    # The anchor row (128 elements) is one slot; the 32 x 128 column tile at
    # 128 threads is 32 slots, past the unroll bound, so it stays rolled.
    assert "cutlass.range_constexpr(1):" in unrolled
    assert "in range(fragment_thread, 4096, 128)" in unrolled
    assert rolled.count("sync_threads") == unrolled.count("sync_threads")


def test_whole_tile_transposed_operand_is_read_in_place(_cpu_only: None) -> None:
    bound = cpu_bind(anchored_gram, gram_inputs())
    simt = bound.to_code(_config(bound))
    tf32 = bound.to_code(_config(bound, **{DOT: "tf32_mma", PAD: True}))
    assert tf32.count(MMA) == 2
    # Each dot's [128, cols] column operand has one 16-row tile along M, so
    # its lanes evaluate the recipe (the exp2 decay) in place: the operand
    # copy and its barrier are gone, one per dot.
    assert simt.count("sync_threads") - tf32.count("sync_threads") == 2
    mma_loops = tf32.split("for fragment_mma_tile")[1:]
    assert len(mma_loops) == 2
    for body in mma_loops:
        loop = body.split("cute.arch.sync_threads()")[0]
        assert "cute.math.exp2(" in loop
        # The transposed read of the padded k tile: row stride 136 bf16.
        assert "* 136 +" in loop
    # The 16-row operand is re-read per 8-column tile: still staged (padded).
    assert "cute.make_layout((2112,))" in tf32


def test_a_partial_tile_keeps_the_staged_operands(_cpu_only: None) -> None:
    x = torch.ones(2, 24, 20)
    y = torch.ones(2, 20, 12)
    z = torch.ones(2, 24, 12)

    bound = cpu_bind(batched_dot, (x, y, z))
    simt = bound.to_code(_config(bound, cute_fragment_register_lanes=0))
    tf32 = bound.to_code(_config(bound, **{DOT: "tf32_mma"}))
    # Both operands keep their staged (padded) copies, one barrier each
    # beyond the simt path's direct reads of the loaded tiles: the lanes
    # never evaluate a recipe past the end of a partial tile.  (The result
    # itself is stored from the lanes -- test_cute_fragment_direct_store --
    # which takes one barrier back.)
    assert MMA in tf32
    assert "fragment_mma_c)" in tf32.split("for fragment_mma_tile")[1]
    assert tf32.count("sync_threads") - simt.count("sync_threads") == 1


@pytest.mark.parametrize("shape", [(6, 4), (5, 8), (3, 16, 64)])
def test_a_skewed_walk_visits_every_element_once(shape: tuple[int, ...]) -> None:
    elements = sorted(itertools.product(*map(range, shape)))
    for skew in (0, 1, 2, 4, 8, 16):
        walk = FragmentContext.walk_coordinates("step", shape, skew)
        steps = [
            tuple(eval(axis, {"step": step}) for axis in walk)
            for step in range(math.prod(shape))
        ]
        assert sorted(steps) == elements
        assert (steps == elements) == (skew % shape[-2] == 0)


def _tile(shape: tuple[int, ...], *strides: Sequence[int] | None) -> Fragment:
    """A recipe over staged tiles whose axes are ``strides`` bytes apart."""
    reads = None
    if None not in strides:
        reads = frozenset(
            TileRead(f"tile_{i}", 0, tuple(by)) for i, by in enumerate(strides)
        )
    return Fragment(shape, torch.float32, lambda _: "0", tile_reads=reads)


def test_a_copy_walks_diagonally_where_columns_share_a_bank() -> None:
    skew = FragmentContext.copy_skew
    dense = _tile((64, 64), (256, 4))
    # Rows of 64 words: 32 lanes along a row of the transpose read one bank.
    columns = _tile((64, 64), (4, 256))
    assert skew(columns, dense) == 1
    assert skew(_tile((64, 64), (4, 256), (0, 4)), _tile((64, 64), (272, 4))) == 1
    # Every lane has a bank of its own along the rows of a tile, and down its columns
    # when a row takes 65 words.
    assert skew(dense, dense) == 0
    assert skew(_tile((64, 64), (4, 260)), dense) == 0
    # Host memory has no banks, one row has no diagonal, and an empty tile no lanes.
    assert skew(_tile((64, 64), None), dense) == 0
    assert skew(_tile((1, 64), (4, 256)), _tile((1, 64), (256, 4))) == 0
    assert skew(_tile((0, 64), (4, 256)), _tile((0, 64), (256, 4))) == 0


def test_a_window_of_a_narrow_tile_starts_inside_a_word() -> None:
    # Every other element of the rows of a bf16 tile, 95 elements wide.  A column of them
    # has a bank for each of its 32 rows when it starts at the second element, and not
    # when it starts at the first.
    tile = _tile((32, 95), (190, 2))
    for first, slope in ((0, 1), (1, 0)):
        reads = subscript_reads(tile, [slice(None), slice(first, first + 64, 2)])
        assert reads == {TileRead("tile_0", 2 * first, (190, 4))}
        assert reads is not None
        (read,) = reads
        columns = frozenset({read._replace(strides=read.strides[::-1])})
        source = Fragment((32, 32), torch.float32, lambda _: "0", tile_reads=columns)
        target = _tile((32, 32), (128, 4))
        assert FragmentContext.copy_skew(source, target) == slope
    # A position that is not known here may lie anywhere.
    assert subscript_reads(tile, [slice(None), "column"]) is None
    assert subscript_reads(tile, ["row"]) is None


def test_a_window_that_a_recipe_reads_twice_counts_once() -> None:
    recipe = tile = _tile((64, 64), (4, 256))
    for _ in range(12):
        reads = broadcast_reads((recipe, recipe), 2)
        recipe = Fragment((64, 64), torch.float32, lambda _: "0", tile_reads=reads)
    assert recipe.tile_reads == tile.tile_reads
    # Four windows of one tile are four reads.  A slope of one row would suit the
    # transposed tile and one of them best.
    columns = Fragment(
        (32, 32),
        torch.float32,
        lambda _: "0",
        tile_reads=frozenset({TileRead("columns", 0, (4, 144))}),
    )
    rows = _tile((128, 33), (132, 4))
    for count, slope in ((1, 1), (4, 2)):
        windows = [
            Fragment(
                (32, 32),
                torch.float32,
                lambda _: "0",
                tile_reads=subscript_reads(
                    rows, [slice(first, first + 32), slice(0, 32)]
                ),
            )
            for first in range(0, 32 * count, 32)
        ]
        reads = broadcast_reads([columns, *windows], 2)
        assert reads is not None and len(reads) == 1 + count
        source = Fragment((32, 32), torch.float32, lambda _: "0", tile_reads=reads)
        target = _tile((32, 32), (128, 4))
        assert FragmentContext.copy_skew(source, target) == slope


def test_an_empty_narrow_tile_can_be_subscripted(_cpu_only: None) -> None:
    for columns in (0, 5):
        bound = cpu_bind(_running_totals, (torch.empty(4, columns, dtype=torch.half),))
        assert "fragment_buffer" in bound.to_code(bound.config_spec.default_config())


def test_operands_from_a_transposed_tile_are_copied_diagonally(_cpu_only: None) -> None:
    args = (torch.empty(8, 64, 64), torch.empty(8, 64, 32), torch.empty(8, 64))
    bound = cpu_bind(_transposed_products, args)
    code = bound.to_code(_config(bound, **{DOT: "tf32_mma"}))
    copies = re.findall(r"^ *(fragment_buffer\w*)\[(.*?)\] = (.*)$", code, re.MULTILINE)
    diagonal = r"\((fragment_index\w*) // 64 \+ \1 // 1 % 64 \* 1\) % 64 \* 68"
    # Both products stage ``k.T`` with rows of 68 words.  ``v`` keeps its row order.
    walks = [
        bool(re.match(diagonal, index)) for _, index, _ in copies if "* 68 " in index
    ]
    assert walks == [True, True]
    rows = r"(?:0 \* \d+ \+ )?fragment_index\w* // 32 % 64 \* 40 \+ fragment_index\w* // 1 % 32"
    assert [bool(re.match(rows, i)) for _, i, _ in copies if "* 40 " in i] == [True] * 2


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("unroll", [False, True])
def test_a_diagonal_copy_gives_the_same_bits(
    unroll: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    torch.manual_seed(0)
    k, v = (torch.randn(8, 64, n, device=DEVICE) * 0.2 for n in (64, 32))
    w = torch.rand(8, 64, device=DEVICE)
    results = []
    for diagonal in (True, False):
        if not diagonal:
            monkeypatch.setattr(FragmentContext, "copy_skew", lambda *_: 0)
        kernel = helion.kernel(
            _transposed_products.fn, backend="cute", static_shapes=True
        )
        bound = kernel.bind((k, v, w))
        # (A thread's 16 elements of a copy are few enough to unroll with 256 threads.)
        config = _config(
            bound, **{DOT: "tf32_mma", UNROLL: unroll, THREADS: 256 if unroll else 128}
        )
        code = bound.to_code(config)
        assert (") % 64 * 68" in code) == diagonal
        # The innermost loop around each copy of ``k.T``.
        inside = r"\(.*\n(?: (?! *for ).*\n)*? .*% 64 \* 68"
        loops = re.findall(rf"in (\S*range\S*){inside}", code)
        assert loops and all(("constexpr" in loop) == unroll for loop in loops)
        results.append(bound.compile_config(config)(k, v, w))
    assert torch.equal(*results)
    left = k.mT.double() * w.double()[:, None, :]
    expected = left @ v.double().exp() + k.mT.double() @ v.double()
    torch.testing.assert_close(
        results[0].double(), expected.softmax(-1), rtol=2e-2, atol=1e-4
    )


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    ("dot", "threads", "pad", "unroll"),
    [
        ("simt", 128, True, True),
        ("tf32_mma", 128, True, True),
        ("tf32_mma", 512, True, True),
        ("tf32_mma", 256, True, False),
        ("tf32_mma", 256, False, True),
    ],
)
def test_anchored_gram_matches_reference(
    dot: str, threads: int, pad: bool, unroll: bool
) -> None:
    torch.manual_seed(0)
    q = torch.randn(64, 32, 128, device=DEVICE, dtype=torch.bfloat16)
    k = torch.randn(64, 32, 128, device=DEVICE, dtype=torch.bfloat16)
    gc = (-torch.rand(64, 32, 128, device=DEVICE) * 0.1).cumsum(1)
    scale = 0.125
    bound = anchored_gram.bind((q, k, gc, scale))
    config = _config(
        bound,
        **{DOT: dot, PAD: pad, UNROLL: unroll, "cute_fragment_threads": threads},
    )
    code = bound.to_code(config)
    assert (MMA in code) == (dot == "tf32_mma")
    # The bf16 k tiles stride 136 only with padded rows (the tf32 path pads
    # its staged 16-row operand to 132 words on its own).
    assert ("* 136 +" in code) == pad
    assert ("fragment_slot in cutlass.range_constexpr(" in code) == unroll
    out = bound.compile_config(config)(q, k, gc, scale)
    torch.cuda.synchronize()
    expected = anchored_gram_reference(q, k, gc, scale)
    # bf16 output rounding dominates; tf32 adds ~1e-3 relative per product.
    torch.testing.assert_close(out.float(), expected, rtol=2e-2, atol=2e-2)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize(
    ("dot", "block", "threads"),
    [("simt", 32, 128), ("tf32_mma", 32, 128), ("tf32_mma", 64, 256)],
)
def test_sliced_gram_adjoint_matches_reference(
    dot: str, block: int, threads: int
) -> None:
    torch.manual_seed(0)
    k = torch.randn(16, 32, 128, device=DEVICE, dtype=torch.bfloat16)
    gc = (-torch.rand(16, 32, 128, device=DEVICE) * 0.1).cumsum(1)
    dA = torch.randn(16, 32, 32, device=DEVICE) * 0.1
    bound = _sliced_gram_adjoint.bind((k, gc, dA))
    config = _config(
        bound,
        **{
            DOT: dot,
            PAD: True,
            UNROLL: True,
            "block_sizes": [block],
            "cute_fragment_threads": threads,
        },
    )
    code = bound.to_code(config)
    assert (MMA in code) == (dot == "tf32_mma")
    assert "fragment_slot in cutlass.range_constexpr(" in code
    out = bound.compile_config(config)(k, gc, dA)
    torch.cuda.synchronize()
    expected = _sliced_gram_adjoint_reference(k, gc, dA)
    tolerance = 1e-4 if dot == "simt" else 2e-2
    torch.testing.assert_close(out, expected, rtol=tolerance, atol=tolerance)
