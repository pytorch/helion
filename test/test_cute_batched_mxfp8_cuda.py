"""The batched whole-K MXFP8 contraction on a device, against references
that do not use the batched consumer.

Operand values are small dyadic numbers and the scales powers of two, so
every product and partial sum is exact in FP32 and a BF16 result is checked
bit for bit against the FP64 product. A gate stored in BF16 is compared with
torch on that rounded product. A gate stored as its FP32 product is compared
bit for bit, and a gate quantized again byte for byte and code for code,
with its own source through the generic lowering
(``gate_rows`` and ``quant_rows`` of ``helion._testing.cute_batched_mxfp8``).

Every kernel is given a handful of workers (``persistent_reserved_sms``), so
a worker walks several tiles and a pool of them crosses from one batch into
the next, and runs for three sets of row counts, the last one empty.

The forms that read the right operand along its leading axis, contract a
device-bounded prefix of K blocks or store their rows behind a device offset
of a flat destination run under the schedules they add: workers divided by
the batches' work, two CTAs a tile and two accumulators that share columns.
Every kind of store also runs with its workers counting a column tile's live
row tiles first (``cute_scaled_rows_first``). A flat destination is also
launched with offsets that put rows in front of it and behind it: the
elements it holds are stored and nothing around it is written.
"""

from __future__ import annotations

import pytest
import torch

import helion
from helion._testing import DEVICE
from helion._testing import skipIfRefEager
from helion._testing.cute_batched_block_scaled import _offset
from helion._testing.cute_batched_mxfp8 import FACTORS
from helion._testing.cute_batched_mxfp8 import FLAT_FORMS
from helion._testing.cute_batched_mxfp8 import K_PREFIX_FORMS
from helion._testing.cute_batched_mxfp8 import MX_WINDOWS
from helion._testing.cute_batched_mxfp8 import atom_bytes
from helion._testing.cute_batched_mxfp8 import batched_mxfp8
from helion._testing.cute_batched_mxfp8 import batched_mxfp8_config
from helion._testing.cute_batched_mxfp8 import batched_mxfp8_operands
from helion._testing.cute_batched_mxfp8 import gate_rows
from helion._testing.cute_batched_mxfp8 import gathered_mxfp8
from helion._testing.cute_batched_mxfp8 import gathered_mxfp8_config
from helion._testing.cute_batched_mxfp8 import gathered_mxfp8_gate
from helion._testing.cute_batched_mxfp8 import gathered_mxfp8_operands
from helion._testing.cute_batched_mxfp8 import moved_mxfp8
from helion._testing.cute_batched_mxfp8 import moved_mxfp8_config
from helion._testing.cute_batched_mxfp8 import moved_mxfp8_operands
from helion._testing.cute_batched_mxfp8 import paired_gate
from helion._testing.cute_batched_mxfp8 import place_scales
from helion._testing.cute_batched_mxfp8 import quant_rows
from helion._testing.cute_batched_mxfp8 import reference_product
from helion._testing.cute_codegen import with_index_type
from helion._testing.cute_dense_tcgen05 import wrapper_plans
from helion.dist_moe.kernels.helion_blockscaled_activation import _fill_swiglu_bf16_gate

pytest.importorskip("cutlass.cute")
pytest.importorskip("cuda.bindings.driver")

from cuda.bindings import driver
import cutlass.cute as cute

from helion._compiler.cute.block_scaled_window_runtime import run_window_program

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")

# Every batch of four has a pair of them where a schedule divides them (a
# wave per batch under the reservation, as "shared" does).
_WORKERS = 8
_SENTINEL = 0x21
_POOLED = {"cute_scaled_persistent": "pooled"}
_WINDOWS = {"block_sizes": [64, 64]}
_SHAPE = {"e": 4, "m": 300, "k": 256, "columns": 512}
# Whole tile pairs, and four K blocks for a prefix of them.
_DEEP = {"e": 4, "m": 512, "k": 512, "columns": 512}
_BALANCED = {"cute_scaled_persistent": "balanced"}
_PAIR = {"cute_scaled_cluster_m": 2}
# Two accumulators of 256 columns: they share the columns the scales take.
_OVERLAP = {
    "cute_scaled_tile_n": 256,
    "cute_scaled_stages": 4,
    "cute_scaled_accumulator_stages": 2,
}
_ROWS_FIRST = {"cute_scaled_rows_first": True}
_LEADING = ("leading", "leading_placed", "k_prefix_leading", "flat_leading")
_PLACED = ("placed", "leading_placed")
# The K elements in front of each batch's bound: all, one block, none, and a
# bound inside the third block (which keeps that block).
_K_SPANS = (512, 128, 0, 300)
# form, operand shape, config: every epilogue of the format, and the pool of
# workers under each kind of store (dense, placed, a window program).
_CASES = [
    pytest.param("plain", {}, {}, id="plain"),
    pytest.param("scaled", _SHAPE, _POOLED, id="scaled-pooled"),
    # One scalar factor without the two multipliers: on a wave per batch and
    # from the pool, with the factors of the unbatched device module.
    pytest.param("factor", _SHAPE, {}, id="factor"),
    pytest.param("negated", _SHAPE, _POOLED, id="negated-pooled"),
    pytest.param(
        "placed",
        _SHAPE | {"slots": 640},
        _POOLED | {"cute_scaled_accumulator_stages": 2, "cute_scaled_stages": 3},
        id="placed-pooled",
    ),
    # Run the dependent launch with early route reads and empty batches.
    # The offline PTX test checks ordering relative to the entry wait.
    pytest.param(
        "placed",
        _SHAPE | {"slots": 640},
        {
            "cute_pdl": True,
            "cute_scaled_reuse_row_scale": "tile",
            "cute_scaled_warp_route": True,
            "cute_scaled_idle_exit": True,
        },
        id="placed-dependent-launch",
    ),
    # Two CTAs a tile, each placing its own 128 rows from one route lookup a
    # warp: under two overlapped accumulators of 256 columns from the pool,
    # and under one accumulator on a grid of workers per batch.
    pytest.param(
        "placed",
        _SHAPE | {"m": 512, "slots": 1100},
        _POOLED
        | {
            "cute_scaled_cluster_m": 2,
            "cute_scaled_tile_n": 256,
            "cute_scaled_stages": 3,
            "cute_scaled_accumulator_stages": 2,
            "cute_scaled_warp_route": True,
        },
        id="placed-two-cta-pooled",
    ),
    # Three live row tiles make the mixed order visit tiles 0, 2, 1.
    pytest.param(
        "placed",
        _DEEP | {"m": 768, "slots": 1536, "k": 1024},
        _POOLED
        | _PAIR
        | _OVERLAP
        | {
            "cute_scaled_mixed_rows": True,
            "cute_scaled_warp_route": True,
            "cute_scaled_reuse_row_scale": "tile",
            "cute_scaled_stages": 6,
        },
        id="placed-two-cta-pooled-early-route",
    ),
    pytest.param(
        "placed",
        _SHAPE | {"m": 512, "slots": 1100},
        {
            "cute_scaled_cluster_m": 2,
            "cute_scaled_stages": 3,
            "cute_scaled_warp_route": True,
        },
        id="placed-two-cta-route",
    ),
    pytest.param(
        "glu8_bf16", _SHAPE, {"cute_scaled_persistent": "shared"}, id="glu8_bf16-shared"
    ),
    # A gate stored as its FP32 product, the default of these two forms: on
    # a wave per batch, and clamped from the pool under two accumulators.
    pytest.param("glu8", _SHAPE, {}, id="glu8"),
    pytest.param(
        "clamped",
        _SHAPE,
        _POOLED | {"cute_scaled_accumulator_stages": 2, "cute_scaled_stages": 3},
        id="clamped-pooled",
    ),
    pytest.param(
        "glu8_mx",
        _SHAPE,
        _WINDOWS | {"cute_scaled_tile_n": 256, "cute_scaled_epilogue_teams": 4},
        id="glu8_mx-teams",
    ),
    pytest.param(
        "bounded_mx",
        _SHAPE | {"m": 512},
        _WINDOWS
        | _POOLED
        | {
            "cute_scaled_cluster_m": 2,
            "cute_scaled_tile_n": 256,
            "cute_scaled_epilogue_teams": 4,
            "cute_scaled_idle_exit": True,
        },
        id="bounded_mx-two-cta-pooled",
    ),
    pytest.param("plain", _SHAPE, _BALANCED, id="plain-balanced"),
    # The weights' loads under the cache policy that gives their lines up.
    pytest.param(
        "plain", _SHAPE, {"cute_scaled_retain_rhs": "stream"}, id="plain-streamed"
    ),
    pytest.param(
        "plain", _SHAPE, {"cute_scaled_retain_rhs": 2}, id="plain-live-row-cache"
    ),
    pytest.param("plain", _DEEP, _OVERLAP, id="plain-overlap"),
    pytest.param("leading", _SHAPE, {}, id="leading"),
    pytest.param(
        "leading",
        _SHAPE | {"columns": 384},
        {"cute_scaled_tile_n": 192},
        id="leading-192",
    ),
    pytest.param(
        "leading_placed",
        _SHAPE | {"slots": 640},
        _BALANCED,
        id="leading_placed-balanced",
    ),
    pytest.param(
        "leading_placed", _DEEP | {"slots": 1024}, _PAIR, id="leading_placed-two-cta"
    ),
    # The pool walks a right operand read along its leading axis as well:
    # dense rows with one CTA a tile, and a placement by two CTAs a tile
    # under two overlapped accumulators, its row tiles in the mixed order.
    pytest.param("leading", _SHAPE, _POOLED, id="leading-pooled"),
    pytest.param(
        "leading_placed",
        _DEEP | {"slots": 1024},
        _POOLED
        | _PAIR
        | _OVERLAP
        | {"cute_scaled_warp_route": True, "cute_scaled_mixed_rows": True},
        id="leading_placed-two-cta-pooled-mixed",
    ),
    pytest.param(
        "k_prefix", _DEEP, {"cute_scaled_persistent": "shared"}, id="k_prefix-shared"
    ),
    pytest.param(
        "k_prefix",
        _DEEP,
        _BALANCED | {"cute_scaled_accumulator_stages": 2},
        id="k_prefix-balanced-two-accumulators",
    ),
    pytest.param(
        "k_prefix_leading",
        _DEEP,
        _PAIR | _OVERLAP,
        id="k_prefix_leading-two-cta-overlap",
    ),
    pytest.param("flat", _SHAPE, {}, id="flat"),
    pytest.param(
        "flat_leading", _DEEP, _PAIR | _OVERLAP, id="flat_leading-two-cta-overlap"
    ),
    # The row tiles first: a placement on a grid of workers per batch with
    # one CTA a tile and with two (a shared route, two overlapped
    # accumulators), dense rows under divided workers, the odd tile width
    # whose scale chunks follow the column tile, a K prefix and rows behind
    # a device offset.
    pytest.param(
        "placed", _SHAPE | {"slots": 640}, _ROWS_FIRST, id="placed-rows-first"
    ),
    pytest.param(
        "placed",
        _SHAPE | {"m": 512, "slots": 1100},
        _ROWS_FIRST
        | _OVERLAP
        | {"cute_scaled_cluster_m": 2, "cute_scaled_warp_route": True},
        id="placed-two-cta-route-rows-first",
    ),
    pytest.param(
        "plain", _SHAPE, _BALANCED | _ROWS_FIRST, id="plain-balanced-rows-first"
    ),
    pytest.param(
        "leading",
        _SHAPE | {"columns": 384},
        _ROWS_FIRST | {"cute_scaled_tile_n": 192},
        id="leading-192-rows-first",
    ),
    pytest.param(
        "k_prefix",
        _DEEP,
        _ROWS_FIRST | {"cute_scaled_persistent": "shared"},
        id="k_prefix-shared-rows-first",
    ),
    pytest.param("flat", _SHAPE, _ROWS_FIRST, id="flat-rows-first"),
]


def _fill(tensor: torch.Tensor) -> None:
    tensor.view(torch.uint8).fill_(_SENTINEL)


def _untouched(tensor: torch.Tensor) -> torch.Tensor:
    return (tensor.view(torch.uint8) == _SENTINEL).view(*tensor.shape, -1).all(-1)


def _operands(form: str, shape: dict[str, int]) -> tuple[tuple, torch.Tensor]:
    """The fixture's operands with exact data, and their FP64 product."""
    args = batched_mxfp8_operands(DEVICE, form, **shape)
    a, b, sa, sb = args[:4]
    gen = torch.Generator().manual_seed(1234 + a.numel() + b.numel())
    values = torch.tensor([-3.0, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0])
    for operand in (a, b):
        picks = torch.randint(len(values), tuple(operand.shape), generator=gen)
        operand.copy_(values[picks].to(DEVICE).to(torch.float8_e4m3fn))
    # A zero row; a gate needs products near one to exercise its sigmoid.
    a.view(torch.uint8)[0, 1].zero_()
    gated = form in MX_WINDOWS or form in ("glu8", "glu8_bf16", "clamped")
    lo, hi = (122, 125) if gated else (126, 129)
    # The right operand as rows of K: a leading form holds it turned.
    right = b.transpose(1, 2) if form in _LEADING else b
    natural = [
        torch.randint(lo, hi, (*operand.shape[:2], a.size(2) // 32), generator=gen).to(
            device=DEVICE, dtype=torch.uint8
        )
        for operand in (a, right)
    ]
    sa.copy_(place_scales(natural[0]))
    sb.copy_(place_scales(natural[1]))
    if form in K_PREFIX_FORMS:
        # Each batch contracts the whole 128-element blocks that begin in
        # front of its bound: the reference takes zeros behind them.
        spans = torch.tensor(_K_SPANS[: a.size(0)])
        bounds = args[-1]
        bounds[0] = 0
        bounds[1:].copy_(spans.cumsum(0))
        left, right = a.clone(), right.clone()
        for batch, span in enumerate(spans.tolist()):
            kept = min(a.size(2), (span + 127) // 128 * 128)
            left.view(torch.uint8)[batch, :, kept:] = 0
            right.view(torch.uint8)[batch, :, kept:] = 0
        return args, reference_product(left, right, *natural)
    if form in FLAT_FORMS:
        # The second entry, in units of two: an odd one rounds down.
        args[-1].copy_(torch.tensor([7, 81]))
    if form == "scaled":
        row, post = args[7:9]
        factors = torch.tensor([1.0, -0.5, 2.0, -1.0])
        picks = torch.randint(len(factors), tuple(row.shape), generator=gen)
        row.copy_(factors[picks])
        post.copy_(2.0 ** torch.randint(-2, 3, tuple(post.shape), generator=gen))
    return args, reference_product(a, right, *natural)


def _route(args: tuple, sizes: list[int]) -> None:
    """Routes of every row into either destination; each seventh live row is
    stale (its slot names another owner) and stores nothing."""
    a, out = args[0], args[4]
    routes, owners = args[9:11]
    e, m = a.shape[:2]
    slots = out.size(0)
    gen = torch.Generator().manual_seed(sum(sizes))
    codes = torch.randperm(2 * slots, generator=gen)[: e * m].view(e, m)
    owner = torch.full((2, slots), -1, dtype=torch.int32)
    for batch in range(e):
        for r in range(sizes[batch]):
            code = int(codes[batch, r])
            if (batch * m + r) % 7:
                owner[code // slots, code % slots] = batch * m + r
    routes.copy_(codes)
    owners.copy_(owner)


def _check_placed(args: tuple, h: torch.Tensor, sizes: list[int]) -> None:
    routes, owners, other = args[9:12]
    e, m = h.shape[:2]
    for peer, target in enumerate((args[4], other)):
        expected = torch.full_like(target.view(torch.uint8), _SENTINEL)
        tags = owners[peer]
        slot = torch.nonzero(tags >= 0).flatten()
        batch, row = tags[slot] // m, tags[slot] % m
        live = row < torch.tensor(sizes, device=DEVICE)[batch]
        named = routes[batch, row] == peer * target.size(0) + slot
        keep = live & named
        expected.view(target.size(0), -1)[slot[keep]] = (
            h[batch[keep], row[keep]]
            .contiguous()
            .view(torch.uint8)
            .view(-1, 2 * h.size(2))
        )
        assert torch.equal(target.view(torch.uint8), expected), f"destination {peer}"
        assert int(keep.sum()) > 0 or sum(sizes) == 0


def _gate_reference(form: str, h: torch.Tensor) -> torch.Tensor:
    """The gate as a thread kernel on the rounded product: ``[e * m, n / 2]``."""
    e, m, columns = h.shape
    gate = torch.empty(e * m, columns // 2, device=DEVICE)
    gate_args = (h.view(e * m, -1, 2, 8), gate.view(e * m, -1, 8), form)
    gate_rows.bind(gate_args).compile_config(helion.Config(block_sizes=[1, 1]))(
        *gate_args
    )
    torch.cuda.synchronize()
    return gate


def _quantized_reference(form: str, h: torch.Tensor):
    """The gate and its quantizer as thread kernels on the rounded product."""
    e, m, columns = h.shape
    width = MX_WINDOWS[form]
    gate = _gate_reference(form, h)
    payload = torch.empty(e * m, columns // 2, dtype=torch.float8_e4m3fn, device=DEVICE)
    codes = torch.empty(e * m, columns // (2 * width), dtype=torch.uint8, device=DEVICE)
    quant_args = (gate, payload, codes, width)
    quant_rows.bind(quant_args).compile_config(helion.Config(block_sizes=[1, width]))(
        *quant_args
    )
    torch.cuda.synchronize()
    return payload.view(e, m, -1), codes.view(e, m, -1)


def _check_flat_bounds(compiled, args: tuple, h: torch.Tensor) -> None:
    """Offsets that put rows in front of a flat destination and behind it.

    The destination is a window of a longer buffer, so a store outside it
    lands in the buffer's guards: the elements the window holds take their
    rows' values and nothing else is written, whether a row's packets lie
    on sixteen bytes (one store a packet) or off them (one an element).
    """
    a, out, edges, base = args[0], args[4], args[5], args[-1]
    e, m = a.shape[:2]
    width, elements = h.size(2), out.numel()
    sizes = [m, 9, 0, 17][:e]
    edges[0] = 0
    edges[1:].copy_(torch.tensor(sizes, device=DEVICE).cumsum(0))
    want = torch.cat([h[batch, :size] for batch, size in enumerate(sizes)]).flatten()
    guard = 4 * width
    buffer = torch.empty(guard + elements + guard, dtype=out.dtype, device=DEVICE)
    window = buffer[guard : guard + elements]
    behind = elements - want.numel() + 2 * width
    for first in (-2 * width - 8, -2 * width - 4, behind + 8, behind + 4):
        # The second entry, in units of two (an odd one rounds down).
        base.copy_(torch.tensor([7, 2 * first + 1]))
        _fill(buffer)
        compiled(*args[:4], window, *args[5:])
        torch.cuda.synchronize()
        image = torch.arange(want.numel(), device=DEVICE) + first
        held = (image >= 0) & (image < elements)
        assert 0 < int(held.sum()) < want.numel()
        assert torch.equal(
            window[image[held]].view(torch.int16), want[held].view(torch.int16)
        )
        written = torch.zeros(buffer.numel(), dtype=torch.bool, device=DEVICE)
        written[guard + image[held]] = True
        assert bool(_untouched(buffer)[~written].all())


@pytest.mark.parametrize(("form", "shape", "overrides"), _CASES)
def test_batched_mxfp8_matches_its_reference(
    form: str, shape: dict[str, int], overrides: dict[str, object]
) -> None:
    _matches_its_reference(form, shape, overrides)


def test_an_fp32_gate_off_16_bytes_is_stored_by_element() -> None:
    """The halves of a packet of FP32 gate products are stored as 16-byte
    vectors where the destination starts on 16 bytes. One that starts four
    bytes behind such an address takes the stores of single elements: the
    same products at the same elements, and the element in front of the
    destination keeps what it held."""
    _matches_its_reference("glu8", _SHAPE, {}, shifted=True)


@pytest.mark.parametrize("clamped", [False, True])
@skipIfRefEager("compares the compiled table setup with the compiled direct gate")
def test_prepared_swiglu_gate_covers_every_bf16_encoding(clamped: bool) -> None:
    domain = (
        torch.arange(65536, device=DEVICE, dtype=torch.int32)
        .to(torch.int16)
        .view(torch.bfloat16)
    )
    gate = domain.view(256, 32, 8)
    # The direct gate's up factor is one in either mode. Its clamped
    # reference uses nondefault coefficients, so both affect this check.
    up = torch.full_like(gate, 0 if clamped else 1)
    panels = torch.stack((gate, up), dim=2)
    expected = torch.empty_like(gate, dtype=torch.float32)
    args = (panels, expected, "clamped" if clamped else "glu8")
    gate_rows.bind(args).compile_config(helion.Config(block_sizes=[1, 4]))(*args)

    storage = torch.full((65536 + 32,), -99.0, device=DEVICE, dtype=torch.float32)
    table = storage[16:-16]
    _fill_swiglu_bf16_gate(domain, table, clamped, 1.625, 4.75)
    # The generic paired_gate fixture uses an ordered where, which selects
    # the numeric bound for NaNs. The Dist-MoE clamp propagates them.
    if clamped:
        nan = domain.isnan()
        assert table[nan].isnan().all()
        expected = expected.flatten()[~nan]
        table = table[~nan]
    assert torch.equal(table.view(torch.int32), expected.flatten().view(torch.int32))
    assert (storage[:16] == -99.0).all() and (storage[-16:] == -99.0).all()


def test_dense_table_gate_preserves_its_fp32_product() -> None:
    if torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("SM100-family native block scaling required")
    args, product = _operands("glu8", {"e": 3, "m": 19, "k": 128, "columns": 128})
    out, edges = args[4], args[5]
    edges.copy_(edges.new_tensor([0, 19, 19, 26]))
    live = torch.arange(19, device=DEVICE)[None, :] < edges.diff()[:, None]
    factor = 1.0 + 2**-10
    table = torch.full((65536,), factor, device=DEVICE)
    kernel = with_index_type(batched_mxfp8)
    values = kernel.normalize_args(*args, gate_table=table)
    compiled = kernel.bind(values).compile_config(batched_mxfp8_config())
    _fill(out)
    compiled(*values)
    up = product.to(torch.bfloat16).unflatten(-1, (-1, 2, 8))[..., 1, :].flatten(2)
    expected = up.float() * factor
    assert out.dtype == torch.float32
    assert (expected[live] != expected[live].bfloat16().float()).any()
    assert torch.equal(out[live], expected[live]) and _untouched(out)[~live].all()


def test_window_tables_read_live_values_during_graph_replay() -> None:
    if torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("SM100-family native block scaling required")
    args, product = _operands("glu8_mx", {"e": 3, "m": 19, "k": 128, "columns": 128})
    out, edges, scales = args[4], args[5], args[12]
    edges.copy_(torch.tensor([0, 19, 19, 26], device=DEVICE))
    live = torch.arange(19, device=DEVICE)[None, :] < edges.diff()[:, None]
    indices = torch.arange(65537, device=DEVICE)
    gate_table = (1 + ((indices ^ (indices >> 8)) % 11)).float()[1:]
    up_table = (1 + ((indices ^ (indices >> 5)) % 7)).float()[1:]
    args = (*args, None, None, None, gate_table, up_table)
    compiled = (
        with_index_type(batched_mxfp8)
        .bind(args)
        .compile_config(batched_mxfp8_config(**_WINDOWS))
    )
    compiled(*args)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        compiled(*args)

    # Every expected byte follows the independently computed product, including
    # the untouched rows and the padding of the physical scale atoms.
    bits = product.to(torch.bfloat16).view(torch.int16).int().bitwise_and(65535)
    x, y = bits.reshape(3, 19, -1, 2, 8).unbind(dim=3)
    for sign in (1, -1):
        gate_table.mul_(sign)
        _fill(out)
        _fill(scales)
        graph.replay()
        values = (gate_table[x] * up_table[y]).reshape(3, 19, -1, 32)
        exponent = torch.ceil(torch.log2(values.abs().amax(-1) / 448))
        payload = (values * torch.exp2(-exponent)[..., None]).to(torch.float8_e4m3fn)
        expected = torch.full_like(out.view(torch.uint8), _SENTINEL)
        expected[live] = payload.reshape_as(out).view(torch.uint8)[live]
        assert torch.equal(out.view(torch.uint8), expected)
        windows = exponent.size(2)
        positions = _offset(
            torch.arange(19, device=DEVICE)[:, None],
            torch.arange(windows, device=DEVICE)[None, :],
            windows,
        )
        expected_scales = torch.full_like(scales, _SENTINEL)
        expected_scales[:, positions] = torch.where(
            live[:, :, None], (exponent + 127).to(torch.uint8), _SENTINEL
        )
        assert torch.equal(scales, expected_scales)


def test_window_lookup_preserves_bf16_nan_payloads() -> None:
    program = (
        ("in", "float32"),
        ("in", "float32"),
        ("lookup_bf16", "float32", 0, 0),
        ("const", "int32", 1),
        ("cast", "uint8", 3),
        ("cast", "float8_e4m3fn", 2),
    )

    @cute.kernel
    def read(words, table, out):  # type: ignore[no-untyped-def]
        i = cute.arch.block_idx()[0] * 128 + cute.arch.thread_idx()[0]
        lane = [words[i]]
        values, _code = run_window_program(program, 5, 4, (lane, lane), (table,))
        out[i] = values[0]

    @cute.jit
    def launch(words, table, out, stream):  # type: ignore[no-untyped-def]
        read(words, table, out).launch(
            grid=(512, 1, 1), block=(128, 1, 1), stream=stream
        )

    # Every encoding has a distinct finite table value, including the signaling
    # and quiet NaNs that can collapse when a BF16 value passes through FP32.
    indices = torch.arange(65536, dtype=torch.int32, device=DEVICE)
    words = indices.to(torch.int16).view(torch.bfloat16)
    table = indices.float()
    out = torch.full_like(table, -1.0)
    tensors = tuple(cute.runtime.from_dlpack(t) for t in (words, table, out))
    launch(*tensors, driver.CUstream(torch.cuda.current_stream().cuda_stream))
    assert torch.equal(out, table)


def _matches_its_reference(
    form: str,
    shape: dict[str, int],
    overrides: dict[str, object],
    shifted: bool = False,
) -> None:
    if torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("SM100-family native block scaling required")
    args, product = _operands(form, shape)
    front = None
    if shifted:
        # The same destination one element into storage of its own.
        dense = args[4]
        storage = torch.empty(dense.numel() + 1, dtype=dense.dtype, device=DEVICE)
        assert storage.data_ptr() % 16 == 0
        front = storage[:1]
        args = (*args[:4], storage[1:].view(dense.shape), *args[5:])
        assert args[4].data_ptr() % 16 == 4
    a, out, edges = args[0], args[4], args[5]
    e, m = a.shape[:2]
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    # 32-bit row indices by name, the type these operands get when none is
    # set.  Under 64-bit ones the plan declines a gated epilogue and a window
    # program is not offered the form: the template matches a gate's columns
    # as the 32-bit ``hl.arange``
    # (``test_row_indices_of_64_bits_keep_the_form_and_decline_a_gate`` of
    # ``test_cute_batched_mxfp8.py`` holds that on a CPU, with the forms that
    # keep the template).  Named, the cases are the same programs under
    # either setting of HELION_INDEX_DTYPE.
    kernel = helion.kernel(
        batched_mxfp8.fn,
        backend="cute",
        static_shapes=True,
        autotune_effort="none",
        fast_math=False,
        cute_exact_division=True,
        persistent_reserved_sms=max(0, sms - _WORKERS),
        index_dtype=torch.int32,
    )
    bound = kernel.bind(args)
    config = batched_mxfp8_config(**overrides)
    (plan,) = wrapper_plans(bound.to_code(config))
    assert plan["kind"] == "block_scaled_mma"
    # Fewer workers than tiles: each walks several of them.
    assert plan["num_sm"] <= _WORKERS
    assert plan.get("pooled", False) is (
        overrides.get("cute_scaled_persistent") == "pooled"
    )
    assert plan.get("rows_first", False) is ("cute_scaled_rows_first" in overrides)
    assert plan.get("stream_rhs", False) is (
        overrides.get("cute_scaled_retain_rhs") == "stream"
    )
    compiled = bound.compile_config(config)
    product = product.to(torch.float32)
    if form == "scaled":
        product = (product * args[7][:, :, None]) * args[8][:, None, None]
    elif form in FACTORS:
        product = product * FACTORS[form]
        assert plan["scale_value"] == FACTORS[form]
    h = product.to(torch.bfloat16)
    scales = args[-1] if form in MX_WINDOWS else None
    gate = None
    if form in ("glu8", "clamped"):
        gate = _gate_reference(form, h).view(e, m, -1)
    if form in MX_WINDOWS:
        payload, codes = _quantized_reference(form, h)
        windows = codes.size(2)
        row = torch.arange(m, device=DEVICE)[:, None]
        window = torch.arange(windows, device=DEVICE)[None, :]
        position = _offset(row, window, windows).flatten()
        assert scales is not None and scales.size(1) == atom_bytes(m, windows)
    for sizes in ([m, 9, 0, 17][:e], [7, m - 6, 17, 0][:e], [0] * e):
        edges[0] = 0
        edges[1:].copy_(torch.tensor(sizes, device=DEVICE).cumsum(0))
        _fill(out)
        if front is not None:
            _fill(front)
        if form in _PLACED:
            _fill(args[11])
            _route(args, sizes)
        if scales is not None:
            _fill(scales)
        compiled(*args)
        torch.cuda.synchronize()
        if form in _PLACED:
            _check_placed(args, h, sizes)
            continue
        if form in FLAT_FORMS:
            # The live rows of every batch, one batch behind the other, from
            # the element the offset names; nothing else is written.
            first, width, total = 81 // 2, h.size(2), sum(sizes)
            stored = out[first : first + total * width].view(total, width)
            want = torch.cat([h[batch, :size] for batch, size in enumerate(sizes)])
            assert torch.equal(stored.view(torch.int16), want.view(torch.int16))
            assert bool(_untouched(out)[:first].all())
            assert bool(_untouched(out)[first + total * width :].all())
            continue
        live = (
            torch.arange(m, device=DEVICE)[None, :]
            < torch.tensor(sizes, device=DEVICE)[:, None]
        )
        # A row past its batch's count keeps what the result held.
        assert bool(_untouched(out)[~live].all())
        assert front is None or bool(_untouched(front).all())
        if form in MX_WINDOWS:
            assert scales is not None
            assert torch.equal(
                out.view(torch.uint8)[live], payload.view(torch.uint8)[live]
            )
            stored = scales[:, position].view(e, m, windows)
            assert torch.equal(stored[live], codes[live])
            # No code lands outside the windows of a live row.
            written = torch.zeros_like(scales, dtype=torch.bool)
            written[:, position] = live[:, :, None].expand(e, m, windows).reshape(e, -1)
            assert bool((scales[~written] == _SENTINEL).all())
        elif gate is not None:
            assert torch.equal(
                out.view(torch.int32)[live], gate.view(torch.int32)[live]
            )
        elif form == "glu8_bf16":
            pairs = h.view(e, m, -1, 2, 8).float()
            x = pairs[:, :, :, 0, :].reshape(e, m, -1)
            y = pairs[:, :, :, 1, :].reshape(e, m, -1)
            expected = paired_gate(form, x, y).to(torch.bfloat16)
            distance = out.view(torch.int16).int() - expected.view(torch.int16).int()
            assert not bool((distance[live].abs() > 1).any())
        else:
            assert torch.equal(out.view(torch.int16)[live], h.view(torch.int16)[live])
    if form in FLAT_FORMS:
        _check_flat_bounds(compiled, args, h)


_GATHER_SHAPE = {"e": 4, "m": 300, "k": 512, "columns": 512}
# kernel form, operand shape, the contraction's config, companion warps,
# tasks per ticket and rows of a ticket in flight: the mover of the row
# operand inside the launch under each walk of the tiles (a grid per batch,
# one pool, two CTAs per tile), with a ragged last ticket, with every CTA's
# teams ahead of the companion warps and with four rows of a ticket in flight.
_GATHER_CASES = [
    pytest.param("plain", {}, {}, 2, 4, 1, id="plain"),
    pytest.param("plain", _GATHER_SHAPE, _POOLED, 1, 7, 1, id="plain-pooled-one-warp"),
    pytest.param(
        "gate",
        _GATHER_SHAPE,
        _WINDOWS
        | _POOLED
        | {
            "cute_scaled_tile_n": 128,
            "cute_scaled_stages": 6,
            "cute_scaled_accumulator_stages": 2,
            "cute_scaled_epilogue_teams": 2,
        },
        2,
        4,
        1,
        id="gate-teams-pooled",
    ),
    pytest.param(
        "gate",
        _GATHER_SHAPE | {"m": 512},
        _WINDOWS
        | _POOLED
        | {
            "cute_scaled_cluster_m": 2,
            "cute_scaled_tile_n": 256,
            "cute_scaled_epilogue_teams": 4,
            "cute_scaled_idle_exit": True,
        },
        2,
        16,
        1,
        id="gate-two-cta-pooled",
    ),
    # Two CTAs a 256-column tile under two overlapped accumulators and two
    # teams, tickets of sixteen rows of which a warp keeps four in flight.
    pytest.param(
        "gate",
        _GATHER_SHAPE | {"m": 512},
        _WINDOWS
        | _POOLED
        | {
            "cute_scaled_cluster_m": 2,
            "cute_scaled_tile_n": 256,
            "cute_scaled_stages": 6,
            "cute_scaled_accumulator_stages": 2,
            "cute_scaled_epilogue_teams": 2,
        },
        2,
        16,
        4,
        id="gate-two-cta-overlap-rows-in-flight",
    ),
]


def _check_gathered(
    results: object,
    a: torch.Tensor,
    moved: torch.Tensor,
    live: torch.Tensor,
    expected: tuple[torch.Tensor, ...],
) -> None:
    """The rows the mover wrote (those inside each count and no other) and
    the contraction's results on them: BF16, or bytes and window codes."""
    torch.cuda.synchronize()
    assert torch.equal(a.view(torch.uint8)[live], moved[live])
    assert bool(_untouched(a)[~live].all())
    if isinstance(results, torch.Tensor):
        (product,) = expected
        assert torch.equal(
            results.view(torch.int16)[live], product.view(torch.int16)[live]
        )
        return
    assert isinstance(results, tuple)
    out, scales = results
    payload, codes = expected
    assert torch.equal(out.view(torch.uint8)[live], payload.view(torch.uint8)[live])
    e, m = live.shape
    windows = out.size(2) // 32
    position = _offset(
        torch.arange(m, device=DEVICE)[:, None],
        torch.arange(windows, device=DEVICE)[None, :],
        windows,
    ).flatten()
    stored = scales[:, position].view(e, m, windows)
    assert torch.equal(stored[live], codes[:, position].view(e, m, windows)[live])


@pytest.mark.parametrize(
    ("form", "shape", "overrides", "warps", "chunk", "flight"), _GATHER_CASES
)
def test_gathered_mxfp8_moves_its_rows_inside_the_launch(
    form: str,
    shape: dict[str, int],
    overrides: dict[str, object],
    warps: int,
    chunk: int,
    flight: int,
) -> None:
    """``cross_loop_pipeline="companion"`` over the batched consumer: the
    rows the mover writes and the contraction of them, bit for bit against
    the rows gathered on the host and the batched kernel on those, over
    repeated launches, row counts that leave CTAs without a tile, graph
    replay, the row operand 128 rows inside a larger storage, and its refusal
    four bytes into one."""
    if torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("SM100-family native block scaling required")
    a, b, sa, sb, edges, ptrs, row_like, source = gathered_mxfp8_operands(
        DEVICE, **shape
    )
    e, m, k = a.shape
    columns = b.size(1)
    gen = torch.Generator().manual_seed(4321 + a.numel())
    values = torch.tensor([-3.0, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0])
    for operand in (source, b):
        picks = torch.randint(len(values), tuple(operand.shape), generator=gen)
        operand.copy_(values[picks].to(DEVICE).to(torch.float8_e4m3fn))
    lo, hi = (126, 129) if form == "plain" else (122, 125)
    natural = [
        torch.randint(lo, hi, (e, rows, k // 32), generator=gen).to(
            device=DEVICE, dtype=torch.uint8
        )
        for rows in (m, columns)
    ]
    sa.copy_(place_scales(natural[0]))
    sb.copy_(place_scales(natural[1]))
    # Every row of the batch names a source row. One has no address and reads
    # as zeros; one starts a word late, where no 16-byte packet can be read
    # (the row after the last one the others name ends it).
    index = torch.randint(source.size(0) - 1, (e * m,), generator=gen).to(DEVICE)
    ptrs.copy_(source.data_ptr() + index * k)
    ptrs[3] = 0
    ptrs[m + 5] += 4
    moved = source.view(torch.uint8).flatten()[
        (index * k)[:, None] + torch.arange(k, device=DEVICE)[None, :]
    ]
    moved[3] = 0
    late = int(index[m + 5]) * k + 4
    moved[m + 5] = source.view(torch.uint8).flatten()[late : late + k]
    moved = moved.view(e, m, k)

    sms = torch.cuda.get_device_properties(0).multi_processor_count
    # A gated launch names 32-bit row indices, the type its operands get when
    # none is set: under 64-bit ones the template takes no gate.  A launch
    # without a gate takes the setting of HELION_INDEX_DTYPE.
    index = {} if form == "plain" else {"index_dtype": torch.int32}
    settings = {
        "backend": "cute",
        "static_shapes": True,
        "autotune_effort": "none",
        "fast_math": False,
        "cute_exact_division": True,
        "persistent_reserved_sms": max(0, sms - _WORKERS),
        **index,
    }
    kernel = helion.kernel(
        (gathered_mxfp8 if form == "plain" else gathered_mxfp8_gate).fn, **settings
    )
    args = (a, b, sa, sb, edges, ptrs, row_like)
    bound = kernel.bind(args)
    config = gathered_mxfp8_config(
        k // 4, warps=warps, chunk=chunk, rows=flight, **overrides
    )
    compiled = bound.compile_config(config)

    if form == "plain":
        product = reference_product(
            moved.view(torch.float8_e4m3fn), b, natural[0], natural[1]
        )
        expected = (product.to(torch.float32).to(torch.bfloat16),)
    else:
        # The batched kernel on the rows the host gathered, under the same
        # config: its own tests hold it to the generic lowering.
        reference_args = batched_mxfp8_operands(
            DEVICE, "glu8_mx", e=e, m=m, k=k, columns=columns
        )
        for target, value in zip(reference_args[:4], (moved, b, sa, sb), strict=True):
            target.view(torch.uint8).copy_(value.view(torch.uint8).view(target.shape))
        reference = helion.kernel(batched_mxfp8.fn, **settings)
        run = reference.bind(reference_args).compile_config(
            batched_mxfp8_config(**overrides)
        )

    # The same operand inside a larger storage.  The binding's key holds no
    # storage offset, so a call with it runs this compiled kernel: the
    # mover's view of the operand starts where the operand does in every
    # launch, and task ``r`` writes the operand's row ``r`` there too.
    lead = 128 * k
    backing = torch.empty(lead + a.numel(), dtype=a.dtype, device=DEVICE)
    inside = backing[lead:].view(a.shape)
    assert inside.storage_offset() == lead
    # And four bytes into one: the launcher hands a kernel an aligned copy of
    # an under-aligned TMA operand, and a joined launch cannot read a copy
    # in place of the rows its movers write while the contraction reads
    # them.  The launch refuses before it launches: no row is written.
    late_backing = torch.empty(4 + a.numel(), dtype=a.dtype, device=DEVICE)
    late = late_backing[4:].view(a.shape)
    assert late.data_ptr() % 16 == 4
    shape_only = b.view(torch.int32).view(-1)[: row_like.numel()].view(row_like.shape)
    assert shape_only.untyped_storage()._cdata == b.untyped_storage()._cdata

    rows = torch.arange(m, device=DEVICE)[None, :]
    for sizes in ([m, 9, 0, 17][:e], [7, m - 6, 17, 0][:e], [0] * e):
        counts = torch.tensor(sizes, device=DEVICE)
        edges[0] = 0
        edges[1:].copy_(counts.cumsum(0))
        live = rows < counts[:, None]
        if form != "plain":
            reference_args[5].copy_(edges)
            run(*reference_args)
            torch.cuda.synchronize()
            expected = (reference_args[4].clone(), reference_args[-1].clone())
        for _launch in range(2):
            _fill(a)
            # Two launches of one state, no host sync between them.
            first = compiled(*args)
            second = compiled(*args)
            _check_gathered(first, a, moved, live, expected)
            _check_gathered(second, a, moved, live, expected)
        _fill(backing)
        shifted = compiled(inside, *args[1:])
        _check_gathered(shifted, inside, moved, live, expected)
        assert bool(_untouched(backing[:lead].view(128, k)).all())
        # The argument passed for its shape as a view of the column
        # operand's storage: no root's order rests on the two lying apart,
        # and the launch runs as it does for a tensor of its own.
        _fill(a)
        borrowed = compiled(*args[:6], shape_only)
        _check_gathered(borrowed, a, moved, live, expected)
        _fill(late_backing)
        with pytest.raises(
            helion.exc.BackendUnsupported,
            match="writes the row operand in the launch that reads it: the "
            "operand must be 16-byte aligned",
        ):
            compiled(late, *args[1:])
        torch.cuda.synchronize()
        assert bool(_untouched(late_backing).all())
        # Two captures of two launches each: each owns its launch state.
        graphs = []
        for _capture in range(2):
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                first = compiled(*args)
                second = compiled(*args)
            graphs.append((graph, first, second))
        for graph, first, second in (*graphs, *graphs):
            _fill(a)
            graph.replay()
            _check_gathered(first, a, moved, live, expected)
            _check_gathered(second, a, moved, live, expected)
        del graphs, graph


@pytest.mark.parametrize(
    ("overrides", "warps", "chunk"),
    [({}, 2, 4), ({"cute_scaled_persistent": "pooled"}, 1, 7)],
    ids=["two-warps", "pooled-one-warp"],
)
def test_two_movers_share_the_launch_of_the_contraction(
    overrides: dict[str, object], warps: int, chunk: int
) -> None:
    """Two movers on the companion warps of the batched consumer: every row
    of both is written by the end of the launch, whatever the contraction
    reads, and the contraction of the moved rows is bit for bit the product
    of the rows, over repeated launches, row counts that leave CTAs without
    a tile, and graph replay."""
    if torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("SM100-family native block scaling required")
    args = moved_mxfp8_operands(DEVICE, e=3, m=256, k=512, columns=256)
    a, b, sa, sb, edges, source, extra, saved = args
    e, m, k = a.shape
    gen = torch.Generator().manual_seed(977 + a.numel())
    values = torch.tensor([-3.0, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0])
    rows = torch.empty_like(a)
    for operand in (rows, b):
        picks = torch.randint(len(values), tuple(operand.shape), generator=gen)
        operand.copy_(values[picks].to(DEVICE).to(torch.float8_e4m3fn))
    source.view(torch.uint8).copy_(rows.view(torch.uint8).view(e * m, k))
    extra.copy_(torch.randint(-(2**30), 2**30, tuple(extra.shape), generator=gen))
    natural = [
        torch.randint(126, 129, (e, count, k // 32), generator=gen).to(
            device=DEVICE, dtype=torch.uint8
        )
        for count in (m, b.size(1))
    ]
    sa.copy_(place_scales(natural[0]))
    sb.copy_(place_scales(natural[1]))
    product = reference_product(rows, b, natural[0], natural[1])
    expected = product.to(torch.float32).to(torch.bfloat16)

    sms = torch.cuda.get_device_properties(0).multi_processor_count
    kernel = helion.kernel(
        moved_mxfp8.fn,
        backend="cute",
        static_shapes=True,
        autotune_effort="none",
        fast_math=False,
        cute_exact_division=True,
        persistent_reserved_sms=max(0, sms - _WORKERS),
    )
    config = moved_mxfp8_config(
        k // 4, extra.size(1), warps=warps, chunk=chunk, **overrides
    )
    compiled = kernel.bind(args).compile_config(config)

    def check(out: torch.Tensor, live: torch.Tensor) -> None:
        torch.cuda.synchronize()
        assert torch.equal(a.view(torch.uint8), rows.view(torch.uint8))
        assert torch.equal(saved, extra)
        assert torch.equal(
            out.view(torch.int16)[live], expected.view(torch.int16)[live]
        )

    # The compiled kernel called with the second mover's destination inside
    # the other operand's memory, which the binding held apart: its tiles
    # would load those rows without waiting for that mover. The launch
    # refuses before any root runs, and nothing is written.
    inside = b.view(torch.int32).view(-1, saved.size(1))[: saved.size(0)]
    assert inside.shape == saved.shape
    kept = b.clone()
    _fill(a)
    _fill(saved)
    with pytest.raises(
        helion.exc.BackendUnsupported,
        match="two tensor arguments of the call share memory",
    ):
        compiled(*args[:-1], inside)
    torch.cuda.synchronize()
    assert bool(_untouched(a).all()) and bool(_untouched(saved).all())
    assert torch.equal(b.view(torch.uint8), kept.view(torch.uint8))

    index = torch.arange(m, device=DEVICE)[None, :]
    for sizes in ([m, 9, 0], [7, m - 6, 17], [0] * e):
        counts = torch.tensor(sizes, device=DEVICE)
        edges[0] = 0
        edges[1:].copy_(counts.cumsum(0))
        live = index < counts[:, None]
        for _launch in range(2):
            _fill(a)
            _fill(saved)
            # Two launches of one state, no host sync between them.
            first = compiled(*args)
            second = compiled(*args)
            check(first, live)
            check(second, live)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = compiled(*args)
        for _replay in range(2):
            _fill(a)
            _fill(saved)
            graph.replay()
            check(out, live)
        del graph


def _plain_gather(shape: dict[str, int]) -> tuple:
    """The plain gathered kernel compiled with its mover on companion warps:
    the compiled callable, its arguments, the rows the mover writes, the
    natural scales of the two operands, and the source rows, which the
    caller keeps alive: the arguments hold their addresses and no tensor."""
    a, b, sa, sb, edges, ptrs, row_like, source = gathered_mxfp8_operands(
        DEVICE, **shape
    )
    e, m, k = a.shape
    gen = torch.Generator().manual_seed(977 + a.numel())
    values = torch.tensor([-3.0, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0])
    for operand in (source, b):
        picks = torch.randint(len(values), tuple(operand.shape), generator=gen)
        operand.copy_(values[picks].to(DEVICE).to(torch.float8_e4m3fn))
    natural = [
        torch.randint(126, 129, (e, rows, k // 32), generator=gen).to(
            device=DEVICE, dtype=torch.uint8
        )
        for rows in (m, b.size(1))
    ]
    sa.copy_(place_scales(natural[0]))
    sb.copy_(place_scales(natural[1]))
    index = torch.randint(source.size(0), (e * m,), generator=gen).to(DEVICE)
    ptrs.copy_(source.data_ptr() + index * k)
    moved = source.view(torch.uint8)[index].view(e, m, k)
    # Every row of every product is live.
    edges.copy_(torch.arange(e + 1, device=DEVICE) * m)
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    kernel = helion.kernel(
        gathered_mxfp8.fn,
        backend="cute",
        static_shapes=True,
        autotune_effort="none",
        fast_math=False,
        cute_exact_division=True,
        persistent_reserved_sms=max(0, sms - _WORKERS),
    )
    args = (a, b, sa, sb, edges, ptrs, row_like)
    compiled = kernel.bind(args).compile_config(
        gathered_mxfp8_config(k // 4, warps=2, chunk=4, rows=1)
    )
    return compiled, args, moved, natural, source


def test_a_gathered_row_operand_passed_as_both_operands_is_refused() -> None:
    """The compiled callable called with the row operand in the place of the
    other operand too, which its binding held apart: the tiles of a joined
    launch load that side's rows without waiting for the movers. The launch
    refuses before it launches (no row is written), and the two operands
    apart still run."""
    if torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("SM100-family native block scaling required")
    compiled, args, moved, natural, source = _plain_gather({"m": 128, "columns": 128})
    a, b = args[:2]
    assert a.shape == b.shape and a.dtype == b.dtype
    expected = (
        reference_product(moved.view(torch.float8_e4m3fn), b, natural[0], natural[1])
        .to(torch.float32)
        .to(torch.bfloat16)
    )
    live = torch.ones(a.shape[:2], dtype=torch.bool, device=DEVICE)
    for _launch in range(2):
        _fill(a)
        with pytest.raises(
            helion.exc.BackendUnsupported,
            match="two tensor arguments of the call share memory",
        ):
            compiled(a, a, *args[2:])
        torch.cuda.synchronize()
        assert bool(_untouched(a).all())
        _check_gathered(compiled(*args), a, moved, live, (expected,))
