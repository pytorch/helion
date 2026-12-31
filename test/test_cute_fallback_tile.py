"""Seed of ``CuteFallbackTileHeuristic``: the generic layout of a nest of
tile loops, planted only where the kernel has no other seed, as its one
lead seed, with the default config left alone.

Most kernels a test can write have seeds, so the layout rules are checked on
the layout such a kernel would get (``_own_layout``), and the planting on the
kernels no heuristic seeds."""

from __future__ import annotations

import functools
import re
from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest
import torch

import helion
from helion._compiler.cute.autotune.heuristics import cute_nest_storage
from helion._compiler.cute.autotune.heuristics.cute_fallback_tile import (
    CuteFallbackTileHeuristic,
)
from helion._testing import DEVICE
from helion._testing import cpu_render_target
from helion._testing.cute_codegen import cpu_bind
import helion.language as hl
from helion.runtime.config import Config

pytestmark = [pytest.mark.cpu_only, pytest.mark.usefixtures("seeds_by_structure")]

if TYPE_CHECKING:
    from collections.abc import Iterator

    from helion.autotuner.config_fragment import BlockSizeFragment
    from helion.runtime.kernel import BoundKernel

cutlass = pytest.importorskip("cutlass")

NAME = CuteFallbackTileHeuristic.name


@pytest.fixture(autouse=True)
def cpu_only(request: pytest.FixtureRequest) -> Iterator[None]:
    # A ``cuda``-marked test launches on the device it runs on.
    if request.node.get_closest_marker("cuda") is not None:
        yield
        return
    with cpu_render_target(reduction_smem_budget_bytes=232448):
        yield


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _scatter(
    offsets: torch.Tensor, grad: torch.Tensor, out: torch.Tensor, in_w: hl.constexpr
) -> torch.Tensor:
    """A max-unpool: every element of the channels-last ``grad`` is added to
    ``out[n, c, plane]`` at the plane position its window offset names.  An
    atomic has no pointwise fact, and no heuristic seeds the kernel."""
    batch, height, width, channels = grad.shape
    for tile_n, tile_h, tile_w, tile_c in hl.tile([batch, height, width, channels]):
        offset = offsets[tile_n, tile_h, tile_w, tile_c].to(torch.int32)
        row = (tile_h.index * 2)[None, :, None, None] + offset // 2
        col = (tile_w.index * 2)[None, None, :, None] + offset % 2
        hl.atomic_add(
            out,
            [
                tile_n.index[:, None, None, None],
                tile_c.index[None, None, None, :],
                row * in_w + col,
            ],
            grad[tile_n, tile_h, tile_w, tile_c].to(torch.float32),
        )
    return out


@helion.kernel(backend="cute", static_shapes=False, autotune_effort="none")
def _dynamic_scatter(
    offsets: torch.Tensor, grad: torch.Tensor, out: torch.Tensor, in_w: hl.constexpr
) -> torch.Tensor:
    """``_scatter`` without static extents."""
    batch, height, width, channels = grad.shape
    for tile_n, tile_h, tile_w, tile_c in hl.tile([batch, height, width, channels]):
        offset = offsets[tile_n, tile_h, tile_w, tile_c].to(torch.int32)
        row = (tile_h.index * 2)[None, :, None, None] + offset // 2
        col = (tile_w.index * 2)[None, None, :, None] + offset % 2
        hl.atomic_add(
            out,
            [
                tile_n.index[:, None, None, None],
                tile_c.index[None, None, None, :],
                row * in_w + col,
            ],
            grad[tile_n, tile_h, tile_w, tile_c].to(torch.float32),
        )
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _fixed_batch_scatter(
    offsets: torch.Tensor, grad: torch.Tensor, out: torch.Tensor, in_w: hl.constexpr
) -> torch.Tensor:
    """``_scatter`` with one batch element per CTA, fixed: a tile axis the
    search does not size."""
    batch, height, width, channels = grad.shape
    for tile_n, tile_h, tile_w, tile_c in hl.tile(
        [batch, height, width, channels], block_size=[1, None, None, None]
    ):
        offset = offsets[tile_n, tile_h, tile_w, tile_c].to(torch.int32)
        row = (tile_h.index * 2)[None, :, None, None] + offset // 2
        col = (tile_w.index * 2)[None, None, :, None] + offset % 2
        hl.atomic_add(
            out,
            [
                tile_n.index[:, None, None, None],
                tile_c.index[None, None, None, :],
                row * in_w + col,
            ],
            grad[tile_n, tile_h, tile_w, tile_c].to(torch.float32),
        )
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _bounded_scatter(
    offsets: torch.Tensor, grad: torch.Tensor, out: torch.Tensor, in_w: hl.constexpr
) -> torch.Tensor:
    """``_scatter`` with bounds on three of its blocks: four to 16 batch
    elements, at most four widths, at most eight channels."""
    batch, height, width, channels = grad.shape
    block_n = hl.register_block_size(4, 16)
    block_w = hl.register_block_size(4)
    block_c = hl.register_block_size(8)
    for tile_n, tile_h, tile_w, tile_c in hl.tile(
        [batch, height, width, channels],
        block_size=[block_n, None, block_w, block_c],
    ):
        offset = offsets[tile_n, tile_h, tile_w, tile_c].to(torch.int32)
        row = (tile_h.index * 2)[None, :, None, None] + offset // 2
        col = (tile_w.index * 2)[None, None, :, None] + offset % 2
        hl.atomic_add(
            out,
            [
                tile_n.index[:, None, None, None],
                tile_c.index[None, None, None, :],
                row * in_w + col,
            ],
            grad[tile_n, tile_h, tile_w, tile_c].to(torch.float32),
        )
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _capped_scatter(
    offsets: torch.Tensor, grad: torch.Tensor, out: torch.Tensor, in_w: hl.constexpr
) -> torch.Tensor:
    """``_scatter`` with at most four channels to a block: half a 16-byte
    packet of bf16, a quarter of a thread's run."""
    batch, height, width, channels = grad.shape
    block_c = hl.register_block_size(4)
    for tile_n, tile_h, tile_w, tile_c in hl.tile(
        [batch, height, width, channels], block_size=[None, None, None, block_c]
    ):
        offset = offsets[tile_n, tile_h, tile_w, tile_c].to(torch.int32)
        row = (tile_h.index * 2)[None, :, None, None] + offset // 2
        col = (tile_w.index * 2)[None, None, :, None] + offset % 2
        hl.atomic_add(
            out,
            [
                tile_n.index[:, None, None, None],
                tile_c.index[None, None, None, :],
                row * in_w + col,
            ],
            grad[tile_n, tile_h, tile_w, tile_c].to(torch.float32),
        )
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _repeated_scatter(
    offsets: torch.Tensor,
    grad: torch.Tensor,
    out: torch.Tensor,
    in_w: hl.constexpr,
    weights: torch.Tensor,
) -> torch.Tensor:
    """``_scatter`` made once for every tile of a fifth axis, scaled by the
    weight at that tile's begin: an axis that no load or store runs over.
    The one weight is for the whole tile; the facts record its load as an
    access along the axis, and codegen gives the axis no threads."""
    batch, height, width, channels = grad.shape
    for tile_n, tile_h, tile_w, tile_c, tile_g in hl.tile(
        [batch, height, width, channels, weights.size(0)]
    ):
        offset = offsets[tile_n, tile_h, tile_w, tile_c].to(torch.int32)
        row = (tile_h.index * 2)[None, :, None, None] + offset // 2
        col = (tile_w.index * 2)[None, None, :, None] + offset % 2
        hl.atomic_add(
            out,
            [
                tile_n.index[:, None, None, None],
                tile_c.index[None, None, None, :],
                row * in_w + col,
            ],
            grad[tile_n, tile_h, tile_w, tile_c].to(torch.float32)
            * weights[tile_g.begin],
        )
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _repeated_add(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """Every element added once for each tile of a second axis, which no
    load or store follows at all."""
    for tile_r, _tile_g in hl.tile([x.size(0), 64]):
        hl.atomic_add(out, [tile_r], x[tile_r])
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _outer_histogram(
    rows: torch.Tensor, columns: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    """Every product of a row weight and a column weight, added to one of
    seven buckets: no load or store follows both axes.  The block of the
    columns, the second axis, is registered, and the spec lists it first."""
    block_c = hl.register_block_size(1024)
    for tile_r, tile_c in hl.tile(
        [rows.size(0), columns.size(0)], block_size=[None, block_c]
    ):
        bucket = (tile_r.index[:, None] + tile_c.index[None, :]) % 7
        hl.atomic_add(out, [bucket], rows[tile_r][:, None] * columns[tile_c][None, :])
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _bucket_bias(table: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """A relative-position bias: a row of ``table`` per (query, key) pair,
    stored along the heads.  A pointwise kernel whose stride-1 axis is one
    packet wide and that reads its tile indices: the pointwise heuristic has
    no tile seed for it and does not flatten it."""
    batch, q_len, k_len, heads = out.shape
    for tile_b, tile_q, tile_k, tile_h in hl.tile([batch, q_len, k_len, heads]):
        q = tile_q.index[:, None]
        k = tile_k.index[None, :]
        bucket = torch.clamp(k - q, 0, 31)
        value = table[bucket, tile_h].to(torch.float32)
        out[tile_b, tile_q, tile_k, tile_h] = value[None, :, :, :].to(out.dtype)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _add(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile_r, tile_c in hl.tile(x.shape):
        out[tile_r, tile_c] = x[tile_r, tile_c] + y[tile_r, tile_c]
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _add_1d(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] + y[tile]
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _add_1d_bounded(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    block = hl.register_block_size(128, 256)
    for tile in hl.tile(x.size(0), block_size=block):
        out[tile] = x[tile] + y[tile]
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _scale_5d(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile_a, tile_b, tile_c, tile_d, tile_e in hl.tile(x.shape):
        out[tile_a, tile_b, tile_c, tile_d, tile_e] = (
            x[tile_a, tile_b, tile_c, tile_d, tile_e] * 2
        )
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _depth_first_scale(x: torch.Tensor) -> torch.Tensor:
    """The tile axes against the order of memory: the last dim of ``x``,
    its stride-1 dim, is the first tile axis."""
    rows, columns, depth = x.shape
    out = torch.empty_like(x)
    for tile_d, tile_r, tile_c in hl.tile([depth, rows, columns]):
        out[tile_r, tile_c, tile_d] = x[tile_r, tile_c, tile_d] * 2
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _flag_then_scale(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """A transposed store ahead of the load: the first access that follows
    both axes runs along the rows, the first load along the columns."""
    rows, columns = x.shape
    flag = torch.empty([columns, rows], dtype=x.dtype, device=x.device)
    out = torch.empty_like(x)
    for tile_r, tile_c in hl.tile([rows, columns]):
        flag[tile_c, tile_r] = 1.0
        out[tile_r, tile_c] = x[tile_r, tile_c] * 2
    return out, flag


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _every_other_column(x: torch.Tensor) -> torch.Tensor:
    """A gather along the columns, the only load, beside a dense store."""
    rows, columns = x.size(0), x.size(1) // 2
    out = torch.empty([rows, columns], dtype=x.dtype, device=x.device)
    for tile_r, tile_c in hl.tile([rows, columns]):
        out[tile_r, tile_c] = x[tile_r, tile_c.index * 2]
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _transpose(x: torch.Tensor) -> torch.Tensor:
    rows, columns = x.shape
    out = torch.empty([columns, rows], dtype=x.dtype, device=x.device)
    for tile_r, tile_c in hl.tile([rows, columns]):
        out[tile_c, tile_r] = x[tile_r, tile_c].T
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _row_sum(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(0)], dtype=torch.float32, device=x.device)
    for tile_r in hl.tile(x.size(0)):
        out[tile_r] = torch.sum(x[tile_r, :], dim=1)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _nested_scale(x: torch.Tensor) -> torch.Tensor:
    """The columns in a loop of their own: two nests, no common loop order."""
    out = torch.empty_like(x)
    for tile_r in hl.tile(x.size(0)):
        for tile_c in hl.tile(x.size(1)):
            out[tile_r, tile_c] = x[tile_r, tile_c] * 2
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _two_scales(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Two root grids: a nest of tiles, and a second of fixed blocks."""
    double = torch.empty_like(x)
    triple = torch.empty_like(x)
    for tile_r, tile_c in hl.tile(x.shape):
        double[tile_r, tile_c] = x[tile_r, tile_c] * 2
    for tile_r, tile_c in hl.tile(x.shape, block_size=[1, 32]):
        triple[tile_r, tile_c] = x[tile_r, tile_c] * 3
    return double, triple


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _total(x: torch.Tensor) -> torch.Tensor:
    """A reduction in a grid of one CTA: no tile axis to lay out."""
    out = torch.empty([1], dtype=torch.float32, device=x.device)
    for index in hl.grid(1):
        out[index] = torch.sum(x[:].to(torch.float32))
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _add_and_two_copies(
    x: torch.Tensor, out: torch.Tensor, first: torch.Tensor, second: torch.Tensor
) -> torch.Tensor:
    """An atomic add, so that no heuristic seeds the kernel, and two stores
    of the tile."""
    for tile_r, tile_c in hl.tile(x.shape):
        v = x[tile_r, tile_c]
        hl.atomic_add(out, [tile_r, tile_c], v)
        first[tile_r, tile_c] = v
        second[tile_r, tile_c] = -v
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _add_and_copy(
    x: torch.Tensor, out: torch.Tensor, copy: torch.Tensor
) -> torch.Tensor:
    for tile_r, tile_c in hl.tile(x.shape):
        v = x[tile_r, tile_c]
        hl.atomic_add(out, [tile_r, tile_c], v)
        copy[tile_r, tile_c] = v
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _add_and_copy_a_stack_tensor(
    template: torch.Tensor,
    pointers: torch.Tensor,
    out: torch.Tensor,
    copy: torch.Tensor,
) -> torch.Tensor:
    """``_add_and_copy`` with the tile loaded through a row's pointer."""
    rows, cols = copy.shape
    for tile_r, tile_c in hl.tile([rows, cols]):
        v = hl.stacktensor_like(template, pointers[tile_r])[tile_c]
        hl.atomic_add(out, [tile_r, tile_c], v)
        copy[tile_r, tile_c] = v
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _add_and_copy_under_a_new_axis(
    x: torch.Tensor, out: torch.Tensor, copy: torch.Tensor
) -> torch.Tensor:
    for tile_r, tile_c in hl.tile(x.shape):
        v = x[tile_r, tile_c]
        hl.atomic_add(out, [tile_r, tile_c], v)
        copy[None, tile_r, tile_c] = v[None]
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _add_a_draw(x: torch.Tensor, out: torch.Tensor, seed: int) -> torch.Tensor:
    """An atomic add of the tile where a random draw exceeds one half."""
    for tile_r, tile_c in hl.tile(x.shape):
        keep = hl.rand([tile_r, tile_c], seed=seed) > 0.5
        hl.atomic_add(out, [tile_r, tile_c], x[tile_r, tile_c] * keep)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _asm_store_and_copy(
    x: torch.Tensor, addrs: torch.Tensor, copy: torch.Tensor
) -> torch.Tensor:
    """Inline asm that stores its second operand through its first, and is
    not declared pure, beside a store of the tile."""
    for tile_r, tile_c in hl.tile(x.shape):
        v = x[tile_r, tile_c]
        hl.inline_asm_elementwise(
            "st.global.f32 [$1], $2; mov.u32 $0, 0;",
            "=r,l,f",
            [addrs[tile_r, tile_c], v.to(torch.float32)],
            dtype=torch.int32,
            is_pure=False,
            pack=1,
        )
        copy[tile_r, tile_c] = v
    return copy


def _scatter_args(shape: tuple[int, int, int, int]) -> tuple[object, ...]:
    batch, height, width, channels = shape
    return (
        torch.empty(shape, dtype=torch.int8),
        torch.empty(shape, dtype=torch.bfloat16),
        torch.empty(batch, channels, 4 * height * width),
        2 * width,
    )


_SCATTERS = (
    _scatter,
    _dynamic_scatter,
    _fixed_batch_scatter,
    _bounded_scatter,
    _capped_scatter,
    _repeated_scatter,
)


@functools.cache
def _bound(
    kernel: helion.Kernel,
    shape: tuple[int, ...],
    dtype: torch.dtype = torch.float32,
) -> BoundKernel:
    """``kernel`` bound on CPU, once per module, at ``shape``: the scatters,
    the bias and the histogram on their own dtypes, any other kernel on
    ``dtype``."""
    if kernel in _SCATTERS:
        assert len(shape) == 4
        args = _scatter_args(shape)
        if kernel is _repeated_scatter:
            args = (*args, torch.empty(64, dtype=torch.int64))
    elif kernel is _bucket_bias:
        args = (
            torch.empty(32, shape[-1], dtype=torch.bfloat16),
            torch.empty(shape, dtype=torch.bfloat16),
        )
    elif kernel is _outer_histogram:
        args = (torch.empty(shape[0]), torch.empty(shape[1]), torch.empty(7))
    elif kernel in (_add, _add_1d, _add_1d_bounded, _repeated_add):
        args = (torch.empty(shape, dtype=dtype), torch.empty(shape, dtype=dtype))
    else:
        args = (torch.empty(shape, dtype=dtype),)
    return cpu_bind(kernel, args)


def _assert_taken_as_it_is(bound: BoundKernel, seed: Config) -> None:
    """The search times the layout ``seed`` names: it needs no repair, and
    no block is raised to a minimum on the way."""
    generation = bound.config_spec.create_config_generation()
    _flat, taken = generation.strict_config_pair(seed)
    for key, value in seed.config.items():
        assert taken.config[key] == value, key


def _layout(
    bound: BoundKernel,
) -> tuple[list[int], list[int], list[int], list[list[int]] | None] | None:
    """The kernel's one seed as ``(block sizes, threads, vector widths, loop
    order)``, each per tile axis in source order; ``None`` for a kernel the
    heuristic left without one.  Checks that the seed is the whole seed
    list and the lead seed, and that the search takes it as it is."""
    spec = bound.config_spec
    if NAME not in spec.autotuner_heuristics:
        assert spec.autotuner_lead_seeds == []
        return None
    (seed,) = spec.compiler_seed_configs
    assert spec.autotuner_lead_seeds == [seed]
    assert spec.autotuner_heuristics == [NAME]
    _assert_taken_as_it_is(bound, seed)
    ids = [item.block_id for item in spec.block_sizes]
    config = seed.config
    widths = config.get("cute_vector_widths")
    return (
        list(config["block_sizes"]),
        [spec.num_threads.config_get(config["num_threads"], b) for b in ids],
        [
            1 if widths is None else spec.cute_vector_widths.config_get(widths, b)
            for b in ids
        ],
        config.get("loop_orders"),
    )


def _block_fragments(bound: BoundKernel) -> list[BlockSizeFragment]:
    spec = bound.config_spec
    return [item._fragment(spec) for item in spec.block_sizes]


def _control(
    kernel: helion.Kernel,
    shape: tuple[int, ...],
    dtype: torch.dtype = torch.float32,
) -> BoundKernel:
    """``kernel`` bound as ``_bound`` binds it, without the heuristic."""
    with patch.object(CuteFallbackTileHeuristic, "get_seed_configs", return_value=[]):
        return _bound.__wrapped__(kernel, shape, dtype)


def _floors(bound: BoundKernel) -> list[int]:
    """The block of every tile axis the search starts at."""
    return [fragment.low for fragment in _block_fragments(bound)]


def test_scatter_gets_the_layout_as_its_one_lead_seed() -> None:
    """16 channels are one thread's run of two 16-byte bf16 packets: the
    channels are that thread's lanes, the CTA's two warps lie on the width
    and the height, and the batch is walked one element at a time.  The
    kernel has no seed without the heuristic, and runs untuned as before."""
    bound = _bound(_scatter, (2, 8, 8, 16))
    assert _layout(bound) == ([1, 8, 8, 16], [1, 8, 8, 1], [1, 1, 1, 8], [[2, 1, 0, 3]])
    spec = bound.config_spec
    control = _control(_scatter, (2, 8, 8, 16)).config_spec
    assert control.compiler_seed_configs == []
    assert control.autotuner_heuristics == []
    assert spec.compiler_default_config is None
    assert spec.default_config() == control.default_config()
    assert spec._flat_fields().keys() == control._flat_fields().keys()


def test_scatter_seed_renders_packets_under_threads_on_the_next_axes() -> None:
    bound = _bound(_scatter, (2, 8, 8, 16))
    (seed,) = bound.config_spec.compiler_seed_configs
    code = bound.to_code(bound.config_spec.normalized_config(seed))
    # Each stream loads its eight channels at once, twice per thread: 8
    # bytes of offsets, 16 of gradients.
    assert len(re.findall(r"cute\.arch\.load\(offsets\.iterator", code)) == 1
    assert len(re.findall(r"cute\.arch\.load\(grad\.iterator", code)) == 1
    assert "ir.VectorType.get([8], cutlass.Uint16.mlir_type)" in code
    assert ".load()" not in code
    # Thread axis 0 on the width, axis 1 on the height; the grid walks the
    # width fastest and the batch slowest.
    launch = re.search(r"_launcher\(.*block=\((\d+), (\d+), (\d+)\)", code)
    assert launch is not None
    assert launch.groups() == ("8", "8", "1")
    assert re.search(r"indices_2 = tile_offset_2 \+ .*thread_idx\(\)\[0\]", code)
    assert re.search(r"indices_1 = tile_offset_1 \+ .*thread_idx\(\)\[1\]", code)
    assert "tile_offset_2 = pid_0 * _BLOCK_SIZE_2" in code
    assert "tile_offset_0 = pid_2\n" in code


@pytest.mark.parametrize(
    ("kernel", "shape", "floors", "expected"),
    [
        # 64 channels: four threads of two packets each, and the 16 threads
        # they leave of the two warps on the width.
        (
            _scatter,
            (4, 16, 16, 64),
            [1, 1, 1, 4],
            ([1, 1, 16, 64], [1, 1, 16, 4], [1, 1, 1, 8], [[2, 1, 0, 3]]),
        ),
        # A grid too large for a CTA per element starts the search at four
        # elements of the height.  A thread that holds a run of packets
        # walks no further element: the height gives its floor up.
        (
            _scatter,
            (16, 64, 64, 64),
            [1, 4, 4, 4],
            ([1, 1, 16, 64], [1, 1, 16, 4], [1, 1, 1, 8], [[2, 1, 0, 3]]),
        ),
        # Eight heads are one packet, which the gather loads from its row
        # of the table: a thread per key takes it, and 32 keys by two
        # queries are the CTA's two warps.
        (
            _bucket_bias,
            (2, 32, 32, 8),
            [1, 1, 1, 1],
            ([1, 2, 32, 8], [1, 2, 32, 1], [1, 1, 1, 8], [[2, 1, 0, 3]]),
        ),
        # 64 threads on the keys, and the queries start at 16 a CTA: a
        # thread holds one packet of the heads and walks two queries, the
        # second packet of its run.
        (
            _bucket_bias,
            (4, 1024, 1024, 8),
            [1, 16, 16, 1],
            ([1, 2, 64, 8], [1, 1, 64, 1], [1, 1, 1, 8], [[2, 1, 0, 3]]),
        ),
        # Four is the largest power of two that divides a width and a height
        # of 12: four threads on each, where eight would leave half of every
        # second block idle, and the two of the batch make one warp.
        (
            _scatter,
            (2, 12, 12, 16),
            [1, 1, 1, 1],
            ([2, 4, 4, 16], [2, 4, 4, 1], [1, 1, 1, 8], [[2, 1, 0, 3]]),
        ),
        # No power of two divides a width and a height of 57: they keep the
        # four elements the search starts them at, a thread each, which with
        # the four runs of the channels are the two warps.
        (
            _scatter,
            (16, 57, 57, 64),
            [1, 4, 4, 4],
            ([1, 4, 4, 64], [1, 4, 4, 4], [1, 1, 1, 8], [[2, 1, 0, 3]]),
        ),
    ],
)
def test_layout_follows_the_extents_and_the_floors(
    kernel: helion.Kernel,
    shape: tuple[int, ...],
    floors: list[int],
    expected: tuple[list[int], list[int], list[int], list[list[int]]],
) -> None:
    bound = _bound(kernel, shape)
    assert _floors(bound) == floors
    assert _layout(bound) == expected


@pytest.mark.parametrize(
    ("bound_as", "floors"),
    [
        # A prime extent under a warp: the block that divides it is one
        # element on one thread, where the default config has 32.
        ((_add_1d, (31,), torch.int64), [1]),
        # Two odd extents and a floor of two columns: CTAs of two threads.
        ((_add, (127, 289), torch.int64), [1, 2]),
        # An odd height and width: the four runs of the channels and the
        # four batch elements are 16 threads, none of them on the width.
        ((_scatter, (4, 15, 15, 64)), [1, 1, 1, 4]),
    ],
)
def test_no_seed_for_a_layout_under_one_warp(
    bound_as: tuple[object, ...], floors: list[int]
) -> None:
    """Axes that no power of two divides get their floors, and floors of an
    element or two are no warp: the kernel stays without a seed, as it is
    without the heuristic."""
    bound = _bound(*bound_as)
    assert _floors(bound) == floors
    assert bound.config_spec.compiler_seed_configs == []
    assert _layout(bound) is None
    with bound.env:
        assert not CuteFallbackTileHeuristic.get_seed_configs(
            bound.env, bound.host_function.device_ir
        )


def _thread_choices(bound: BoundKernel) -> tuple[object, ...] | None:
    """The thread counts the search takes for the kernel's one tile axis
    where it floors them (an ``EnumFragment``), else ``None``."""
    spec = bound.config_spec
    (block,) = spec.block_sizes
    fragment = spec.num_threads.block_id_lookup(block.block_id)._fragment(spec)
    return getattr(fragment, "search_choices", None)


def test_no_seed_for_one_axis_whose_layout_is_the_default_config() -> None:
    """A 1-D pointwise nest of more than a warp starts its search at a block
    of 32 and at thread counts of a warp or more
    (``floor_single_axis_pointwise_warp_search``).  At a prime extent of a
    dtype without packets no heuristic seeds it, and the layout is that
    block with a thread to an element, the code of the default config: no
    seed."""
    bound = _bound(_add_1d, (4099,), torch.int64)
    spec = bound.config_spec
    assert _floors(bound) == [32]
    assert _thread_choices(bound) == (0, 32, 64, 128, 256, 512, 1024)
    assert spec.compiler_seed_configs == []
    assert _layout(bound) is None
    with bound.env:
        assert not CuteFallbackTileHeuristic.get_seed_configs(
            bound.env, bound.host_function.device_ir
        )
    floor = Config.from_dict({"block_sizes": [32], "num_threads": [32]})
    assert bound.to_code(spec.normalized_config(floor)) == bound.to_code(
        spec.normalized_config(spec.default_config())
    )


def test_a_floored_axis_bounded_above_two_warps_gets_the_seed() -> None:
    """The same nest with its block registered at 128 elements or more: the
    search floors its thread counts as well, and the layout is the two warps
    of that block, two elements to a thread, where the default config has a
    thread to each element.  The seed's count is one the search takes, and
    the seed is the kernel's one seed; a pinned count still takes none."""
    bound = _bound(_add_1d_bounded, (4099,), torch.int64)
    spec = bound.config_spec
    assert _floors(bound) == [128]
    assert _thread_choices(bound) == (0, 32, 64, 128, 256, 512, 1024)
    layout = _layout(bound)
    assert layout == ([128], [64], [1], None)
    assert layout[1][0] in _thread_choices(bound)
    control = _control(_add_1d_bounded, (4099,), torch.int64).config_spec
    assert control.compiler_seed_configs == []
    assert spec.default_config() == control.default_config()
    (seed,) = spec.compiler_seed_configs
    code = bound.to_code(spec.normalized_config(seed))
    default = bound.to_code(spec.normalized_config(spec.default_config()))
    assert "block=(64, 1, 1)" in code
    assert "for lane_0 in range(2):" in code
    assert "block=(128, 1, 1)" in default
    assert "for lane_0 in range(" not in default
    surface = type(spec.search_surface)
    with bound.env, patch.object(surface, "pins_thread_knobs", return_value=True):
        assert not CuteFallbackTileHeuristic.get_seed_configs(
            bound.env, bound.host_function.device_ir
        )


def test_a_block_registered_above_the_axis_is_not_the_default_config() -> None:
    """33 elements under a block registered at 128 or more: the search has
    one block for the axis, 64, and every config's block is raised to the
    128 the kernel registered.  The layout's 64 threads then hold two
    elements each where the default config has a thread to each: not its
    code, so the seed stays."""
    bound = _bound(_add_1d_bounded, (33,), torch.int64)
    spec = bound.config_spec
    assert _floors(bound) == [64]
    assert spec.autotuner_heuristics == [NAME]
    (seed,) = spec.compiler_seed_configs
    assert seed == Config.from_dict({"block_sizes": [64], "num_threads": [64]})
    taken = spec.normalized_config(seed)
    assert taken.config["block_sizes"] == [128]
    code = bound.to_code(taken)
    assert code != bound.to_code(spec.normalized_config(spec.default_config()))
    assert "block=(64, 1, 1)" in code
    assert "for lane_0 in range(2):" in code


def test_a_thread_to_each_element_of_another_block_is_a_layout() -> None:
    """64 divides 4096 int64 elements, which take no packets: the layout is
    a block of 64 with a thread to each element where the default config
    has a block of 32, so it is not the default config's code and is not
    declined (the kernel has seeds; this is the layout it would get)."""
    bound = _bound(_add_1d, (4096,), torch.int64)
    assert _floors(bound) == [32]
    assert _block_fragments(bound)[0].default() == 32
    seed = _own_layout(bound)
    assert seed == Config.from_dict({"block_sizes": [64], "num_threads": [64]})
    spec = bound.config_spec
    assert bound.to_code(spec.normalized_config(seed)) != bound.to_code(
        spec.normalized_config(spec.default_config())
    )


def test_axes_no_power_of_two_divides_keep_their_floors() -> None:
    """No power of two divides 4097 rows or 289 columns.  The search starts
    them at 32 and two elements, and the layout keeps those blocks with a
    thread to an element: two warps.  (At 127 rows the floors are one and
    two elements, and the kernel has no seed.)"""
    bound = _bound(_add, (4097, 289), torch.int64)
    assert _floors(bound) == [32, 2]
    assert _layout(bound) == ([32, 2], [32, 2], [1, 1], [[0, 1]])


def test_axes_are_ranked_by_address_and_the_packets_stay_innermost() -> None:
    """The depth is the first tile axis and the stride-1 dim, one bf16
    packet wide: no heuristic seeds the kernel (as the bias).  The layout
    ranks the axes by the load's strides: the depth is a thread's lanes, the
    threads lie on the columns, next to it in memory, and a thread walks the
    two rows the search starts at, the second packet of its run."""
    bound = _bound(_depth_first_scale, (64, 256, 8), torch.bfloat16)
    assert _floors(bound) == [1, 2, 8]
    assert _layout(bound) == ([8, 2, 64], [1, 1, 64], [8, 1, 1], [[2, 1, 0]])
    spec = bound.config_spec
    (seed,) = spec.compiler_seed_configs
    code = bound.to_code(spec.normalized_config(seed))
    assert len(re.findall(r"cute\.arch\.load\(x\.iterator", code)) == 1
    assert ".load()" not in code
    assert "_cute_store_u16_vec(out.iterator" in code
    # Why the depth is last in the loop order: in source order the rows'
    # lane loop is inside the depth's, and the load and the store render one
    # element at a time.
    source_order = Config.from_dict({**seed.config, "loop_orders": [[0, 1, 2]]})
    code = bound.to_code(spec.normalized_config(source_order))
    assert "cute.arch.load(" not in code
    assert "_cute_store_u16_vec" not in code


def test_blocks_stay_within_their_bounds() -> None:
    """The spec lists the registered blocks first: batch, width, channels,
    height.  The channels' largest block is one packet of the run of two.
    The width has the four threads its largest block holds, the height
    eight, and the batch the two that leaves of the two warps, in its
    smallest block of four elements: it is not lowered to the one element a
    thread with packets walks."""
    bound = _bound(_bounded_scatter, (16, 8, 8, 16))
    spec = bound.config_spec
    assert _floors(bound) == [4, 1, 1, 1]
    assert [fragment.high for fragment in _block_fragments(bound)] == [16, 4, 8, 8]
    assert _layout(bound) == ([4, 4, 8, 8], [2, 4, 1, 8], [1, 1, 8, 1], [[2, 1, 0, 3]])
    # The loop order counts the axes as the loop has them (batch, height,
    # width, channels), not as the spec does: width, height, batch, channels.
    loop_axes = spec.loop_orders[0].block_ids
    assert [spec.block_sizes.block_id_to_index(b) for b in loop_axes] == [0, 3, 1, 2]


def test_packets_fit_the_largest_block_of_their_axis() -> None:
    """At most four channels to a block (the spec lists them first): a
    packet of four, where eight are 16 bytes of bf16 and would load one
    element at a time in a block of four.  The block is half a thread's run
    of two such packets, so its thread walks two of the four heights the
    search starts at, and the 64 threads lie on the width."""
    bound = _bound(_capped_scatter, (16, 64, 64, 16))
    assert _floors(bound) == [1, 1, 4, 4]
    assert [fragment.high for fragment in _block_fragments(bound)] == [4, 16, 64, 64]
    assert _layout(bound) == (
        [4, 1, 2, 64],
        [1, 1, 1, 64],
        [4, 1, 1, 1],
        [[2, 1, 0, 3]],
    )
    spec = bound.config_spec
    (seed,) = spec.compiler_seed_configs
    code = bound.to_code(spec.normalized_config(seed))
    assert len(re.findall(r"cute\.arch\.load\(offsets\.iterator", code)) == 1
    assert len(re.findall(r"cute\.arch\.load\(grad\.iterator", code)) == 1
    assert "ir.VectorType.get([4], cutlass.Uint16.mlir_type)" in code
    assert ".load()" not in code


def test_an_expanded_load_does_not_rank_the_axes() -> None:
    """Offsets of one batch element expanded to two have no stride along
    the batch, and are the first load that follows every axis.  Ranked by
    them the batch would be the innermost axis, the lanes of threads that
    load single elements.  The gradient ranks the axes, and the layout is
    the one of offsets that are stored for every batch element."""
    shape = (2, 8, 8, 16)
    offsets, *rest = _scatter_args(shape)
    expanded = torch.empty((1, *shape[1:]), dtype=offsets.dtype).expand(shape)
    assert expanded.stride() == (0, 128, 16, 1)
    assert _layout(cpu_bind(_scatter, (expanded, *rest))) == _layout(
        _bound(_scatter, shape)
    )


def test_axes_no_access_ranks_keep_their_source_order() -> None:
    """No load or store follows both axes of the histogram, so the columns,
    the last axis of the loop, are the stride-1 axis: packets of four fp32
    weights on 64 threads, and the rows one at a time.  The spec lists the
    columns first, as a registered block; in that order the rows would hold
    the packets."""
    bound = _bound(_outer_histogram, (256, 1024))
    spec = bound.config_spec
    loop_axes = spec.loop_orders[0].block_ids
    assert [spec.block_sizes.block_id_to_index(b) for b in loop_axes] == [1, 0]
    assert spec.compiler_seed_configs
    assert NAME not in spec.autotuner_heuristics
    assert _own_layout(bound) == Config.from_dict(
        {
            "block_sizes": [512, 1],
            "num_threads": [64, 1],
            "cute_vector_widths": [4, 1],
            "loop_orders": [[0, 1]],
        }
    )


def test_no_seed_for_a_grid_a_launch_does_not_take() -> None:
    """The layout of this scatter is 16 * 64 * 4 CTAs of 16 widths and all
    64 channels.  The walked blocks are below the floors that bound the
    grids the search makes, so the layout counts its own: no seed for more
    CTAs than a launch takes."""
    bound = _bound(_scatter, (16, 64, 64, 64))
    assert _layout(bound) == (
        [1, 1, 16, 64],
        [1, 1, 16, 4],
        [1, 1, 1, 8],
        [[2, 1, 0, 3]],
    )
    assert CuteFallbackTileHeuristic.GRID_CTAS == 2**31 - 1
    for limit, seeds in ((4096, 1), (4095, 0)):
        with (
            bound.env,
            patch.object(CuteFallbackTileHeuristic, "GRID_CTAS", limit),
        ):
            found = CuteFallbackTileHeuristic.get_seed_configs(
                bound.env, bound.host_function.device_ir
            )
        assert len(found) == seeds


def test_no_layout_where_the_search_pins_the_thread_counts() -> None:
    bound = _bound(_scatter, (2, 8, 8, 16))
    surface = type(bound.config_spec.search_surface)
    with bound.env, patch.object(surface, "pins_thread_knobs", return_value=True):
        assert not CuteFallbackTileHeuristic.get_seed_configs(
            bound.env, bound.host_function.device_ir
        )


def _lanes_may_meet(bound: BoundKernel) -> bool:
    """What the rule that this module binds without (``cute_tile_packets``) asks
    before it gives a thread several lanes."""
    grid = bound.config_spec.kernel_grid_fact
    assert bound.host_function is not None and grid is not None
    with bound.env:
        return cute_nest_storage.lanes_may_meet(
            bound.env, bound.host_function.device_ir, grid
        )


def test_two_writes_that_may_overlap_take_no_seed() -> None:
    """Sixteen int64 columns are one thread's lanes, and the lowering runs
    the stores of such a thread lane by lane (``KNOWN_GAPS.md``,
    cute-lane-loop-runs-accesses-lane-by-lane, which the last assertion
    pins): two stores into tensors proven apart take the seed, and two into
    views of one buffer a column apart, where an element both write would
    keep the first store's value of the next lane, take none."""
    x = torch.empty(512, 16, dtype=torch.int64)
    out = torch.empty(512, 16, dtype=torch.int64)
    apart = cpu_bind(
        _add_and_two_copies, (x, out, torch.empty_like(x), torch.empty_like(x))
    )
    layout = _layout(apart)
    assert layout is not None
    assert layout[:2] == ([64, 16], [64, 1])
    buffer = torch.empty(512, 17, dtype=torch.int64)
    overlapping = cpu_bind(_add_and_two_copies, (x, out, buffer[:, :-1], buffer[:, 1:]))
    assert _layout(overlapping) is None
    assert overlapping.config_spec.compiler_seed_configs == []
    assert _lanes_may_meet(overlapping) and not _lanes_may_meet(apart)
    (seed,) = apart.config_spec.compiler_seed_configs
    code = overlapping.to_code(overlapping.config_spec.normalized_config(seed))
    (lanes,) = re.findall(r"\n( +)for lane_1 in range\(16\):\n((?:\1 .*\n)+)", code)
    assert lanes[1].count("first.iterator") == lanes[1].count("second.iterator") == 1


def test_a_load_that_a_write_may_reach_takes_no_seed() -> None:
    """Sixteen int64 columns are one thread's lanes, each of which loads,
    adds and stores before the next one loads, where the program loads its
    tile before it stores it: a kernel that stores into a tensor proven
    apart from the one it loads takes the seed, and one whose store may
    land on an element a later lane loads (two views of one buffer a column
    apart, or the loaded tensor itself) takes none.  The last assertions
    pin the pass of such a thread on the views."""
    out = torch.empty(512, 16, dtype=torch.int64)
    x = torch.empty(512, 16, dtype=torch.int64)
    assert _layout(cpu_bind(_add_and_copy, (x, out, torch.empty_like(x)))) is not None
    buffer = torch.empty(512, 17, dtype=torch.int64)
    bound_views = cpu_bind(_add_and_copy, (buffer[:, :-1], out, buffer[:, 1:]))
    for bound in (bound_views, cpu_bind(_add_and_copy, (x, out, x))):
        assert _layout(bound) is None
        assert bound.config_spec.compiler_seed_configs == []
        assert _lanes_may_meet(bound)
    # The config itself is taken, on the views as well: one pass over a
    # thread's 16 lanes holds the load and, behind it, the store
    # (``KNOWN_GAPS.md``, cute-lane-loop-runs-accesses-lane-by-lane).
    code = bound_views.to_code(
        bound_views.config_spec.normalized_config(
            Config(block_sizes=[64, 16], num_threads=[64, 1])
        )
    )
    (lanes,) = re.findall(r"\n( +)for lane_1 in range\(16\):\n((?:\1 .*\n)+)", code)
    load, store = lanes[1].index("x.iterator"), lanes[1].index("copy.iterator")
    assert load < lanes[1].index(".load()") < store < lanes[1].index(".store(")


def test_a_load_through_a_stack_tensor_takes_no_seed() -> None:
    """A stack tensor's load reads the memory behind its pointers, which is
    no tensor of the kernel and may be one the kernel stores into: no seed,
    where the same nest over a tensor argument has one."""
    out = torch.empty(512, 16, dtype=torch.int64)
    args = (
        torch.empty(16, dtype=torch.int64),
        torch.empty(512, dtype=torch.uint64),
        out,
        torch.empty_like(out),
    )
    bound = cpu_bind(_add_and_copy_a_stack_tensor, args)
    assert _layout(bound) is None
    assert bound.config_spec.compiler_seed_configs == []
    assert _lanes_may_meet(bound)
    layout = _layout(cpu_bind(_add_and_copy, (torch.empty_like(out), *args[2:])))
    assert layout is not None
    assert layout[:2] == ([64, 16], [64, 1])


def test_a_call_kept_for_its_effect_takes_no_seed() -> None:
    """Inline asm that is not declared pure may write memory the graph does
    not show, which a store of the tile may overlap: no seed."""
    x = torch.empty(512, 16, dtype=torch.int64)
    bound = cpu_bind(_asm_store_and_copy, (x, torch.empty_like(x), torch.empty_like(x)))
    assert _layout(bound) is None
    assert bound.config_spec.compiler_seed_configs == []
    assert _lanes_may_meet(bound)
    with (
        bound.env,
        patch.object(cute_nest_storage, "is_impure_node", return_value=False),
    ):
        # The nest is one the heuristic lays out but for that call.
        assert CuteFallbackTileHeuristic.get_seed_configs(
            bound.env, bound.host_function.device_ir
        )


def test_a_random_draw_keeps_the_seed() -> None:
    """A random draw is no call kept for its effect: the device graph holds
    it as inline asm that is declared pure, and the nest takes its seed."""
    x = torch.empty(512, 16, dtype=torch.int64)
    bound = cpu_bind(_add_a_draw, (x, torch.empty_like(x), 7))
    layout = _layout(bound)
    assert layout is not None
    assert layout[:2] == ([64, 16], [64, 1])
    assert len(bound.config_spec.compiler_seed_configs) == 1


def test_a_store_under_a_new_axis_takes_no_seed() -> None:
    """A ``None`` among a store's subscripts has a position and no entry in
    the store's fact, whose entries the heuristic pairs with the subscripts
    by position: the store would drop out of what the layout reads along
    the columns, which would get packets under a store that is not dense
    along them.  No seed; the same store without the ``None`` is read as
    it is, single elements for columns stored two apart."""
    x = torch.empty(512, 64, dtype=torch.int32)
    out = torch.empty(512, 64, dtype=torch.int32)
    strided = torch.empty(512, 128, dtype=torch.int32)[:, ::2]
    plain = cpu_bind(_add_and_copy, (x, out, strided))
    layout = _layout(plain)
    assert layout is not None
    assert layout[2] == [1, 1]
    new_axis = cpu_bind(_add_and_copy_under_a_new_axis, (x, out, strided))
    assert _layout(new_axis) is None
    assert new_axis.config_spec.compiler_seed_configs == []


def _own_layout(bound: BoundKernel) -> Config:
    """The layout a kernel with seeds would get, were it without one."""
    with bound.env:
        (seed,) = CuteFallbackTileHeuristic.get_seed_configs(
            bound.env, bound.host_function.device_ir
        )
    _assert_taken_as_it_is(bound, seed)
    return seed


@pytest.mark.parametrize(
    ("kernel", "shape", "dtype", "expected"),
    [
        # 96 columns of single elements: 32 divides them where 64 does not,
        # and the rows take the two threads that leaves.
        (
            _transpose,
            (64, 96),
            torch.bfloat16,
            {"block_sizes": [2, 32], "num_threads": [2, 32], "loop_orders": [[0, 1]]},
        ),
        # The axes are ranked by the first load, not by the transposed
        # store ahead of it, which leaves the columns without packets.
        (
            _flag_then_scale,
            (64, 256),
            torch.float32,
            {"block_sizes": [1, 64], "num_threads": [1, 64], "loop_orders": [[0, 1]]},
        ),
        # The only load along the columns is a gather: no packets, though
        # the store is dense.
        (
            _every_other_column,
            (64, 512),
            torch.float32,
            {"block_sizes": [1, 64], "num_threads": [1, 64], "loop_orders": [[0, 1]]},
        ),
        # 250 bf16 columns: two elements is the widest packet that divides
        # them, and 64 threads of two such packets take a block of 256,
        # which a packet has to divide and the block does not.
        (
            _add,
            (16, 250),
            torch.bfloat16,
            {
                "block_sizes": [1, 256],
                "num_threads": [1, 64],
                "cute_vector_widths": [1, 2],
                "loop_orders": [[0, 1]],
            },
        ),
        # A launch has three thread axes: the outermost of the five gets no
        # thread, and the CTA is one warp.
        (
            _scale_5d,
            (4, 2, 4, 4, 16),
            torch.bfloat16,
            {
                "block_sizes": [1, 2, 4, 4, 16],
                "num_threads": [1, 2, 4, 4, 1],
                "cute_vector_widths": [1, 1, 1, 1, 8],
                "loop_orders": [[3, 2, 1, 0, 4]],
            },
        ),
    ],
)
def test_layout_rules_on_kernels_that_have_seeds(
    kernel: helion.Kernel,
    shape: tuple[int, ...],
    dtype: torch.dtype,
    expected: dict[str, object],
) -> None:
    bound = _bound(kernel, shape, dtype)
    spec = bound.config_spec
    assert spec.compiler_seed_configs
    assert NAME not in spec.autotuner_heuristics
    assert _own_layout(bound) == Config.from_dict(expected)


def test_single_elements_walk_the_floor_up_to_a_run() -> None:
    """A transposed store is not dense along the columns, the load's
    stride-1 axis: a thread takes one element of them, and walks the rows at
    their floor of 32 lowered to the 16 elements of its run."""
    bound = _bound(_transpose, (4096, 256), torch.bfloat16)
    assert _floors(bound) == [32, 2]
    assert _own_layout(bound) == Config.from_dict(
        {"block_sizes": [16, 64], "num_threads": [1, 64], "loop_orders": [[0, 1]]}
    )


def test_single_elements_lower_the_largest_floors_first() -> None:
    """The lowering loads int64 one element at a time (uint8 and fp64 too;
    it can store them as packets), and the layout takes no packets for a
    dtype it does not load as packets, where two elements would fit 16
    bytes: 64 threads along the last axis, an element each.  The floors of
    the four other axes are 64 elements to a thread; they are halved to the
    16 of a run, the largest first and of equals the outermost."""
    bound = _bound(_scale_5d, (2, 16, 32, 64, 256), torch.int64)
    assert _floors(bound) == [1, 2, 4, 8, 16]
    assert _own_layout(bound) == Config.from_dict(
        {
            "block_sizes": [1, 2, 2, 4, 64],
            "num_threads": [1, 1, 1, 1, 64],
            "loop_orders": [[3, 2, 1, 0, 4]],
        }
    )


def test_seeded_kernel_keeps_its_seed_list() -> None:
    """A kernel some heuristic seeds is not touched."""
    spec = _bound(_add, (256, 1024)).config_spec
    control = _control(_add, (256, 1024)).config_spec
    assert NAME not in spec.autotuner_heuristics
    assert spec.compiler_seed_configs
    assert spec.compiler_seed_configs == control.compiler_seed_configs
    assert spec.autotuner_lead_seeds == control.autotuner_lead_seeds
    # The layout it would get, were it without a seed: packets along the
    # row, the rows one at a time.
    assert _own_layout(_bound(_add, (256, 1024))) == Config.from_dict(
        {
            "block_sizes": [1, 512],
            "num_threads": [1, 64],
            "cute_vector_widths": [1, 4],
            "loop_orders": [[0, 1]],
        }
    )


@pytest.mark.parametrize(
    ("kernel", "shape"),
    [
        # No static extents to size the tiles from.
        (_dynamic_scatter, (2, 8, 8, 16)),
        # A tile axis the search does not size.
        (_fixed_batch_scatter, (2, 8, 8, 16)),
        # A second root grid beside the nest.
        (_two_scales, (64, 256)),
        # No tile axis at all.
        (_total, (4096,)),
        # An axis that no load or store runs over gets no threads from
        # codegen: the 64 threads the layout would put on it, as the
        # innermost axis in source order, would launch as one.
        (_repeated_scatter, (2, 8, 8, 16)),
    ],
)
def test_other_kernels_without_a_seed_stay_without_one(
    kernel: helion.Kernel, shape: tuple[int, ...]
) -> None:
    bound = _bound(kernel, shape)
    assert bound.config_spec.compiler_seed_configs == []
    assert _layout(bound) is None
    with bound.env:
        assert not CuteFallbackTileHeuristic.get_seed_configs(
            bound.env, bound.host_function.device_ir
        )


@pytest.mark.parametrize(
    ("kernel", "shape"),
    [
        # A reduction loop takes its row's threads, which the layout does not
        # count.
        (_row_sum, (4096, 256)),
        # A tile loop inside the grid's is no axis of one nest.
        (_nested_scale, (4096, 256)),
        # An axis that no load or store follows: no threads from codegen.
        (_repeated_add, (256,)),
    ],
)
def test_no_layout_for_a_kernel_that_is_not_one_nest_of_tiles(
    kernel: helion.Kernel, shape: tuple[int, ...]
) -> None:
    bound = _bound(kernel, shape)
    assert NAME not in bound.config_spec.autotuner_heuristics
    with bound.env:
        assert not CuteFallbackTileHeuristic.get_seed_configs(
            bound.env, bound.host_function.device_ir
        )


def _launched(kernel: helion.Kernel, args: tuple[object, ...]) -> torch.Tensor:
    """What ``kernel`` computes with the seed it is bound with on the
    device: the fallback seed, its one lead seed, which has packets."""
    bound = kernel.bind(args)
    spec = bound.config_spec
    (seed,) = spec.compiler_seed_configs
    assert spec.autotuner_lead_seeds == [seed]
    assert spec.autotuner_heuristics == [NAME]
    assert max(seed.config["cute_vector_widths"]) > 1
    return bound.compile_config(spec.normalized_config(seed))(*args)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_layouts_compute_what_eager_computes() -> None:
    """The seeds of the two kernels the heuristic is for, launched: packets
    of offsets and gradients under threads on the width and the height,
    added where the offsets say, and a packet of the heads gathered for
    each key."""
    shape = (2, 8, 8, 16)
    batch, height, width, channels = shape
    offsets = torch.randint(0, 4, shape, dtype=torch.int8, device=DEVICE)
    grad = torch.randn(shape, device=DEVICE).to(torch.bfloat16)
    out = torch.zeros(batch, channels, 4 * height * width, device=DEVICE)
    # One add to each element of the plane that a window names: exact.
    rows = 2 * torch.arange(height, device=DEVICE)[None, :, None, None] + offsets // 2
    cols = 2 * torch.arange(width, device=DEVICE)[None, None, :, None] + offsets % 2
    plane = (rows * 2 * width + cols).permute(0, 3, 1, 2).reshape(batch, channels, -1)
    expected = torch.zeros_like(out).scatter_add_(
        2, plane.long(), grad.float().permute(0, 3, 1, 2).reshape(batch, channels, -1)
    )
    result = _launched(_scatter, (offsets, grad, out, 2 * width))
    torch.testing.assert_close(result, expected, rtol=0, atol=0)

    table = torch.randn(32, 8, device=DEVICE).to(torch.bfloat16)
    out = torch.zeros(2, 32, 32, 8, dtype=torch.bfloat16, device=DEVICE)
    keys = torch.arange(32, device=DEVICE)
    expected = table[torch.clamp(keys[None, :] - keys[:, None], 0, 31)].expand_as(out)
    result = _launched(_bucket_bias, (table, out))
    torch.testing.assert_close(result, expected, rtol=0, atol=0)
