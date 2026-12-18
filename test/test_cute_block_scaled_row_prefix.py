from __future__ import annotations

import re

import pytest
import torch

import helion
from helion import exc
from helion._testing.cute_batched_block_scaled import batched_config
from helion._testing.cute_batched_block_scaled import batched_contraction
from helion._testing.cute_batched_block_scaled import batched_operands
from helion._testing.cute_batched_block_scaled import gated_batched_contraction
from helion._testing.cute_batched_block_scaled import placed_operands
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import cpu_target
from helion._testing.cute_dense_tcgen05 import wrapper_plans
import helion.language as hl
from helion.runtime.cute.host_wrappers.block_scaled import emit_block_scaled
from helion.runtime.cute.host_wrappers.context import HostWrapperContext

CUDA_DEVICE = "cuda"

pytestmark = pytest.mark.cpu_only

# The device replays run each form once in the pull-request tier (the prefix
# of one product, the masked store of a batch, the gate at its three panel
# widths and clamped, the placement on one CTA and on two) and each schedule
# once: a wave per product, the shared wave, the pool, idle exit, mixed rows,
# epilogue teams, the second accumulator, lane pairs, the row scale reused per
# chunk and per tile, the warp route, the 192-column tile, the deep ring and
# two CTAs. The other cases, which combine those schedules or repeat one at
# another chunk width or tile size, are in the slow tier.
_SLOW = pytest.mark.slow


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _prefix_mm(a, b, sa, sb, out, bounds, form: hl.constexpr, scales=None):
    for m, n in hl.tile([a.size(0), b.size(2)]):
        acc = hl.zeros([m, n], dtype=torch.float32)
        for k in hl.tile(a.size(1)):
            left = sa[m, k].to(torch.float32)
            right = sb[k, n].to(torch.float32)
            for byte in hl.static_range(8):
                a0, a1 = hl.float4_e2m1fn_x2_to_float32(a[m, k, byte])
                b0, b1 = hl.float4_e2m1fn_x2_to_float32(b[k, byte, n])
                acc = acc + (
                    (
                        a0.unsqueeze(2) * b0.unsqueeze(0)
                        + a1.unsqueeze(2) * b1.unsqueeze(0)
                    )
                    * left.unsqueeze(2)
                    * right.unsqueeze(0)
                ).sum(1)
        if scales is not None:
            row, post = scales
            if form == "wrong_order":
                acc = (acc * post[0]) * row[m].unsqueeze(1)
            else:
                acc = (acc * row[m].unsqueeze(1)) * post[0]
            acc = acc.to(torch.bfloat16)
        if form == "column":
            hl.store(out, [m, n], acc, extra_mask=(n.index < bounds[1])[None, :])
        else:
            live = bounds[1] if form == "single" else bounds[1] - bounds[0]
            hl.store(out, [m, n], acc, extra_mask=(m.index < live)[:, None])
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _shifted_prefix_mm(a, b, sa, sb, out, bounds, form: hl.constexpr):
    for m, n in hl.tile([1, 0], [a.size(0) + 1, b.size(2)]):
        acc = hl.zeros([m, n], dtype=torch.float32)
        for k in hl.tile(a.size(1)):
            left = sa[m, k].to(torch.float32)
            right = sb[k, n].to(torch.float32)
            for byte in hl.static_range(8):
                a0, a1 = hl.float4_e2m1fn_x2_to_float32(a[m, k, byte])
                b0, b1 = hl.float4_e2m1fn_x2_to_float32(b[k, byte, n])
                acc = acc + (
                    (
                        a0.unsqueeze(2) * b0.unsqueeze(0)
                        + a1.unsqueeze(2) * b1.unsqueeze(0)
                    )
                    * left.unsqueeze(2)
                    * right.unsqueeze(0)
                ).sum(1)
        hl.store(out, [m, n], acc, extra_mask=(m.index < bounds[1])[:, None])
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _ranged_mm(a, b, sa, sb, out, bounds, form: hl.constexpr, ranges: hl.constexpr):
    """One product over a grid the call does not spell out; ``form`` picks
    the store, or a contraction-axis bound that is a device value."""
    for m, n in hl.tile(*ranges):
        acc = hl.zeros([m, n], dtype=torch.float32)
        for k in hl.tile(bounds[0] if form == "device_k" else a.size(1)):
            left = sa[m, k].to(torch.float32)
            right = sb[k, n].to(torch.float32)
            for byte in hl.static_range(8):
                a0, a1 = hl.float4_e2m1fn_x2_to_float32(a[m, k, byte])
                b0, b1 = hl.float4_e2m1fn_x2_to_float32(b[k, byte, n])
                acc = acc + (
                    (
                        a0.unsqueeze(2) * b0.unsqueeze(0)
                        + a1.unsqueeze(2) * b1.unsqueeze(0)
                    )
                    * left.unsqueeze(2)
                    * right.unsqueeze(0)
                ).sum(1)
        if form == "masked":
            hl.store(out, [m, n], acc, extra_mask=(m.index < bounds[1])[:, None])
        elif form == "subscript":
            out[m.index - 0, n] = acc
        else:
            out[m, n] = acc
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _two_products_mm(a, b, sa, sb, out, other, second: hl.constexpr):
    """Two products that a barrier separates; ``second`` is the grid of the
    second one."""
    for m, n in hl.tile([out.size(0), b.size(2)]):
        acc = hl.zeros([m, n], dtype=torch.float32)
        for k in hl.tile(a.size(1)):
            left = sa[m, k].to(torch.float32)
            right = sb[k, n].to(torch.float32)
            for byte in hl.static_range(8):
                a0, a1 = hl.float4_e2m1fn_x2_to_float32(a[m, k, byte])
                b0, b1 = hl.float4_e2m1fn_x2_to_float32(b[k, byte, n])
                acc = acc + (
                    (
                        a0.unsqueeze(2) * b0.unsqueeze(0)
                        + a1.unsqueeze(2) * b1.unsqueeze(0)
                    )
                    * left.unsqueeze(2)
                    * right.unsqueeze(0)
                ).sum(1)
        out[m, n] = acc
    hl.barrier()
    for m, n in hl.tile(*second):
        acc = hl.zeros([m, n], dtype=torch.float32)
        for k in hl.tile(a.size(1)):
            left = sa[m, k].to(torch.float32)
            right = sb[k, n].to(torch.float32)
            for byte in hl.static_range(8):
                a0, a1 = hl.float4_e2m1fn_x2_to_float32(a[m, k, byte])
                b0, b1 = hl.float4_e2m1fn_x2_to_float32(b[k, byte, n])
                acc = acc + (
                    (
                        a0.unsqueeze(2) * b0.unsqueeze(0)
                        + a1.unsqueeze(2) * b1.unsqueeze(0)
                    )
                    * left.unsqueeze(2)
                    * right.unsqueeze(0)
                ).sum(1)
        other[m, n] = acc
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _device_rows_mxfp8(a, b, sa, sb, out, rows):
    """One MXFP8 product over a grid whose row bound is a device value."""
    for row, col in hl.tile([rows, b.size(0)]):
        acc = hl.zeros([row, col], dtype=torch.float32)
        out[row, col] = hl.dot_scaled(
            a[row, :], sa[row, :], "e4m3", b[col, :].T, sb[col, :], "e4m3", acc=acc
        ).to(out.dtype)
    return out


def _config(native: bool = True) -> helion.Config:
    return helion.Config(
        block_sizes=[64, 32, 2],
        num_threads=[4, 32, 1],
        pid_type="flat",
        cute_scaled_mma=native,
        cute_collective_mma=False,
    )


@pytest.mark.parametrize(
    "form", ["single", "range", "column", "alias", "shifted", "wide"]
)
def test_static_native_mask_proof(form: str) -> None:
    """Use the actual contraction pass on unrelated ragged shapes; reject other store semantics."""
    m, g, n = 73, 5, 41
    out = torch.empty(m, n)
    bounds = (
        out.view(torch.int32)[0, :2]
        if form == "alias"
        else torch.empty(2, dtype=torch.int64)
    )
    args = (
        torch.empty(m, g, 8, dtype=torch.float4_e2m1fn_x2),
        torch.empty(g, 8, n, dtype=torch.float4_e2m1fn_x2),
        torch.empty(m, g, dtype=torch.float8_e4m3fn),
        torch.empty(g, n, dtype=torch.float8_e4m3fn),
        out,
        bounds,
        form,
    )
    kernel = _shifted_prefix_mm if form == "shifted" else _prefix_mm
    if form == "wide":
        kernel = helion.kernel(
            _prefix_mm.fn, backend="cute", static_shapes=True, index_dtype=torch.int64
        )
    with cpu_target():
        bound = cpu_bind(kernel, args)
        if form in ("column", "alias", "shifted"):
            with pytest.raises(
                exc.BackendUnsupported, match="block-scaled contraction proof declined"
            ):
                bound.to_code(_config())
        else:
            (plan,) = wrapper_plans(bound.to_code(_config()))
            assert plan["kind"] == "block_scaled_mma"
            assert plan["row_prefix_indices"] == (1, None if form == "single" else 0)
            assert isinstance(plan["row_prefix_idx"], int)
            assert plan["row_prefix_comparison_int32"] is (form != "wide")


@pytest.mark.parametrize("multipliers", [False, True])
def test_one_product_holds_its_bounds_and_multipliers_to_their_layouts(
    multipliers: bool,
) -> None:
    """The device code of one product reads its row bounds, and its two
    multipliers where it has them, in the element types and layouts of the
    binding. The plan records those, and the wrapper, which is built for the
    layouts of a launch, compares them: a host function kept from the bind
    is refused bounds of another type (FP32 bounds ``[0.0, 1.5]`` keep two
    rows of the source and one of the kernel's integer read) or a multiplier
    of another layout."""
    m, g, n = 73, 5, 41
    bounds = torch.empty(2, dtype=torch.int64)
    scales = (torch.empty(m), torch.empty(1)) if multipliers else None
    args = (
        torch.empty(m, g, 8, dtype=torch.float4_e2m1fn_x2),
        torch.empty(g, 8, n, dtype=torch.float4_e2m1fn_x2),
        torch.empty(m, g, dtype=torch.float8_e4m3fn),
        torch.empty(g, n, dtype=torch.float8_e4m3fn),
        torch.empty(m, n, dtype=torch.bfloat16 if multipliers else torch.float32),
        bounds,
        "range",
        scales,
    )
    with cpu_target():
        (plan,) = wrapper_plans(cpu_bind(_prefix_mm, args).to_code(_config()))
    held = dict(
        zip(("lhs", "rhs", "lhs_scale", "rhs_scale", "out"), args, strict=False)
    )
    held["row_prefix"] = bounds
    if scales is not None:
        held |= {"row_multiplier": scales[0], "post_multiplier": scales[1]}
    assert plan["operand_layouts"] == {
        role: (str(t.dtype), tuple(t.shape), t.stride()) for role, t in held.items()
    }

    def validate(p: dict[str, object], launched: dict[str, torch.Tensor]) -> None:
        schema: list[tuple[object, ...]] = [()] * 16
        for role, t in launched.items():
            schema[plan[role + "_idx"]] = (
                "tensor",
                str(t.dtype),
                t.ndim,
                tuple(t.shape),
                t.stride(),
                16,
            )
        emit_block_scaled(HostWrapperContext([], [], p, None, schema, None, None), p)

    validate(plan, held)
    for role, other in (
        ("row_prefix", torch.empty(2, dtype=torch.float32)),
        ("row_prefix", torch.empty(2, dtype=torch.int32)),
        ("row_prefix", torch.empty(4, dtype=torch.int64)[::2]),
        ("row_multiplier", torch.empty(m, dtype=torch.float64)),
        ("post_multiplier", torch.empty(1, dtype=torch.bfloat16)),
        # The scale bytes read as integers, which the source would scale by
        # and the kernel's preparation reads as E4M3; other operands, and an
        # output of another type.
        ("lhs_scale", args[2].view(torch.uint8)),
        ("rhs_scale", torch.empty(g, n + 1, dtype=torch.float8_e4m3fn)[:, :n]),
        ("lhs", args[0].view(torch.uint8)),
        ("rhs", torch.empty(g, 8, n + 1, dtype=torch.float4_e2m1fn_x2)[..., :n]),
        ("out", torch.empty(m, n, dtype=torch.float16)),
    ):
        if role in held:
            with pytest.raises(
                exc.BackendUnsupported,
                match=f"block-scaled {role} does not match the bound layout",
            ):
                validate(plan, held | {role: other})
    # A plan that names the tensors and not their layouts, or a launch whose
    # layouts the wrapper is not told, is refused as well.
    bare = {key: value for key, value in plan.items() if key != "operand_layouts"}
    with pytest.raises(exc.BackendUnsupported, match="needs the bound layouts"):
        validate(bare, held)
    with pytest.raises(exc.BackendUnsupported, match="needs the bound layouts"):
        emit_block_scaled(
            HostWrapperContext([], [], plan, None, None, None, None), plan
        )


def _ranged_operands(form: str, ranges: tuple[tuple[int, int], ...]) -> tuple:
    """Operands of ``_ranged_mm`` over ``ranges`` (tuples, which a bound
    kernel's key can hash), whose rows end at the last row of ``a`` and
    count the rows of ``out``."""
    begin, end = ranges if len(ranges) == 2 else ((0, 0), ranges[0])
    rows, m, n, g = end[0], end[0] - begin[0], end[1], 5
    return (
        torch.empty(rows, g, 8, dtype=torch.float4_e2m1fn_x2),
        torch.empty(g, 8, n, dtype=torch.float4_e2m1fn_x2),
        torch.empty(rows, g, dtype=torch.float8_e4m3fn),
        torch.empty(g, n, dtype=torch.float8_e4m3fn),
        torch.empty(m, n),
        torch.empty(2, dtype=torch.int64),
        form,
        ranges,
    )


@pytest.mark.parametrize("form", ["plain", "subscript", "masked"])
def test_a_grid_begins_at_zero_by_the_bounds_its_call_resolves_to(form: str) -> None:
    """The consumer counts rows from 0 and adds no begin, so the kernel's
    grid has to begin at the literal 0, whatever the store. The begin is the
    one the call resolves to: a range ``hl.tile(*ranges)`` does not spell out
    plans as a spelled-out one does, with its default begin or with literal
    zeros. A grid that begins at row 1 stays on the generic contraction:
    its store through a tensor subscript is bounded by the output's height
    there, so it leaves row 0 alone, which the consumer would write."""
    m, n = 128, 128
    with cpu_target():
        for ranges in (((m, n),), ((0, 0), (m, n))):
            bound = cpu_bind(_ranged_mm, _ranged_operands(form, ranges))
            (plan,) = wrapper_plans(bound.to_code(_config()))
            assert plan["kind"] == "block_scaled_mma" and plan["m"] == m
            assert ("row_prefix_idx" in plan) is (form == "masked")
        shifted = ((1, 0), (m + 1, n))
        bound = cpu_bind(_ranged_mm, _ranged_operands(form, shifted))
        with pytest.raises(
            exc.BackendUnsupported, match="grid has to begin at the literal 0"
        ):
            bound.to_code(_config())
        generic = bound.to_code(_config(native=False))
        # The bound of a tensor subscript against the output's height.
        assert (f"< {m}:" in generic) is (form == "subscript")


def test_a_stage_of_a_split_kernel_proves_its_own_grid() -> None:
    """A kernel that ``hl.barrier()`` splits is generated a stage at a time,
    and a stage's device IR keeps every root loop of the kernel beside its
    own phase: the begin is read from the phase's root. Two products that
    begin at 0 are both planned; a second product over a grid that begins at
    row 1 is declined by name."""
    m, n = 128, 128
    with cpu_target():
        for second, planned in ((((m, n),), True), (((1, 0), (m + 1, n)), False)):
            operands = _ranged_operands("plain", second)
            bound = cpu_bind(
                _two_products_mm, (*operands[:5], torch.empty(m, n), second)
            )
            values = bound.config_spec.default_config().config
            values.update(
                pid_type="flat", cute_scaled_mma=True, cute_collective_mma=False
            )
            config = helion.Config.from_dict(values)
            if planned:
                # One plan a stage; a stage's source is a quoted literal.
                kinds = re.findall(r"'kind\W+block_scaled_mma", bound.to_code(config))
                assert len(kinds) == 2
            else:
                with pytest.raises(
                    exc.BackendUnsupported, match="grid has to begin at the literal 0"
                ):
                    bound.to_code(config)


def test_a_contraction_axis_with_a_device_bound_stays_generic() -> None:
    """A loop bound that is a device value leaves its block without a size:
    the kernel binds, the consumer declines by name and the generic
    contraction renders."""
    with cpu_target():
        bound = cpu_bind(_ranged_mm, _ranged_operands("device_k", ((128, 128),)))
        with pytest.raises(
            exc.BackendUnsupported, match="block-scaled contraction proof declined"
        ):
            bound.to_code(_config())
        bound.to_code(_config(native=False))


def test_an_mxfp8_grid_with_a_device_bound_has_no_native_plan() -> None:
    """The matcher of one MXFP8 product, which asserted a block's size
    while the kernel was bound, finds no native plan for a grid whose row
    bound is a device value; the generic ``hl.dot_scaled`` declines by
    name."""
    m, n, k = 128, 128, 256
    args = (
        torch.empty(m, k, dtype=torch.float8_e4m3fn),
        torch.empty(n, k, dtype=torch.float8_e4m3fn),
        torch.empty(m, k // 32, dtype=torch.uint8),
        torch.empty(n, k // 32, dtype=torch.uint8),
        torch.empty(m, n, dtype=torch.bfloat16),
        torch.tensor(m),
    )
    with cpu_target():
        bound = cpu_bind(_device_rows_mxfp8, args)
        assert not bound.config_spec.cute_mxfp8_mma_available
        with pytest.raises(exc.BackendUnsupported, match="hl.dot_scaled needs"):
            bound.to_code(bound.config_spec.default_config())


@pytest.mark.cuda
def test_device_shifted_grid_store_leaves_the_first_row() -> None:
    """The generic contraction of a grid that begins at row 1, storing
    through a tensor subscript: rows 1 to 127 hold their products, the
    store of row 128 is outside the output and dropped, row 0 is not
    written."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in (
        (10, 0),
        (10, 3),
    ):
        pytest.skip("requires Blackwell block-scaled MMA")
    m, g, n = 128, 16, 128
    # Each packed nibble encodes +1, and a row's scale tells the rows apart:
    # the exact sum of row r is 16 * groups * 2 ** (r % 4).
    a = torch.full((m + 1, g, 8), 0x22, dtype=torch.uint8, device=CUDA_DEVICE).view(
        torch.float4_e2m1fn_x2
    )
    b = torch.full((g, 8, n), 0x22, dtype=torch.uint8, device=CUDA_DEVICE).view(
        torch.float4_e2m1fn_x2
    )
    scale = 2.0 ** (torch.arange(m + 1, device=CUDA_DEVICE) % 4)
    sa = scale[:, None].expand(m + 1, g).to(torch.float8_e4m3fn)
    sb = torch.ones((g, n), device=CUDA_DEVICE).to(torch.float8_e4m3fn)
    out = torch.full((m, n), -321.0, device=CUDA_DEVICE)
    bounds = torch.empty(2, dtype=torch.int64, device=CUDA_DEVICE)
    args = (a, b, sa, sb, out, bounds, "subscript", ((1, 0), (m + 1, n)))
    _ranged_mm.bind(args).compile_config(_config(native=False))(*args)
    expected = (16.0 * g * scale[:m, None]).expand(m, n).clone()
    expected[0] = -321.0
    torch.testing.assert_close(out, expected, rtol=0, atol=0)


@pytest.mark.cuda
def test_device_prefix_replay_preserves_unwritten_rows() -> None:
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in (
        (10, 0),
        (10, 3),
    ):
        pytest.skip("requires Blackwell block-scaled MMA")
    # Each packed nibble encodes +1. The exact sum is 16 * groups on every live row.
    m, g, n = 145, 16, 128
    a = torch.full((m, g, 8), 0x22, dtype=torch.uint8, device=CUDA_DEVICE).view(
        torch.float4_e2m1fn_x2
    )
    b = torch.full((g, 8, n), 0x22, dtype=torch.uint8, device=CUDA_DEVICE).view(
        torch.float4_e2m1fn_x2
    )
    sa = torch.ones((m, g), device=CUDA_DEVICE).to(torch.float8_e4m3fn)
    sb = torch.ones((g, n), device=CUDA_DEVICE).to(torch.float8_e4m3fn)
    out = torch.empty((m, n), device=CUDA_DEVICE)
    bounds = torch.tensor([17, 18], dtype=torch.int64, device=CUDA_DEVICE)
    args = (a, b, sa, sb, out, bounds, "range")
    compiled = _prefix_mm.bind(args).compile_config(_config())
    compiled(*args)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        compiled(*args)
    rows = torch.arange(m, dtype=torch.int32, device=CUDA_DEVICE)
    for count in (0, 1, 127, 128, 129, m + 9, -3, 2**32 + 1, 2**32 - 1):
        bounds[1] = 17 + count
        out.fill_(-321.0)
        graph.replay()
        # PyTorch's row/tensor-scalar comparison is the independent mask oracle.
        live = (rows < bounds[1] - bounds[0])[:, None]
        expected = torch.where(live, 16.0 * g, -321.0).expand_as(out)
        torch.testing.assert_close(out, expected, rtol=0, atol=0)


@pytest.mark.parametrize(
    "fault", [None, "column", "wrong_order", "bounds", "row_scale", "post_scale"]
)
def test_prefix_and_scaled_store_require_independent_proofs(fault: str | None) -> None:
    m, g, n = 73, 5, 42
    out = torch.empty(m, n, dtype=torch.bfloat16)
    shared = out.flatten().view(torch.float32)
    bounds = (
        shared.view(torch.int32)
        if fault == "bounds"
        else torch.empty(2, dtype=torch.int32)
    )[:2]
    row = (shared if fault == "row_scale" else torch.empty(m))[:m]
    post = (shared if fault == "post_scale" else torch.empty(1))[:1]
    args = (
        torch.empty(m, g, 8, dtype=torch.float4_e2m1fn_x2),
        torch.empty(g, 8, n, dtype=torch.float4_e2m1fn_x2),
        torch.empty(m, g, dtype=torch.float8_e4m3fn),
        torch.empty(g, n, dtype=torch.float8_e4m3fn),
        out,
        bounds,
        fault or "range",
        (row, post),
    )
    cfg = _config()
    with cpu_target():
        bound = cpu_bind(_prefix_mm, args)
        if fault is not None:
            with pytest.raises(
                exc.BackendUnsupported, match="block-scaled contraction proof declined"
            ):
                bound.to_code(cfg)
        else:
            (plan,) = wrapper_plans(bound.to_code(cfg))
            assert plan["row_prefix_indices"] == (1, 0)
            assert (
                len(
                    {
                        plan[k]
                        for k in (
                            "out_idx",
                            "row_prefix_idx",
                            "row_multiplier_idx",
                            "post_multiplier_idx",
                        )
                    }
                )
                == 4
            )


@pytest.mark.cuda
@pytest.mark.parametrize(
    ("policy", "prepare", "reuse_row_scale"),
    [
        (True, "fused", False),
        ("shared", "fused", False),
        pytest.param("shared", "fused_active", False, marks=_SLOW),
        ("shared", "fused_active", True),
        ("shared", "fused_active", "tile"),
        ("pooled", "fused", False),
        pytest.param("pooled", "fused_active", "tile", marks=_SLOW),
    ],
    ids=[
        "per-product",
        "shared",
        "shared-active",
        "reuse-row-scale",
        "row-scale-per-tile",
        "pooled",
        "pooled-row-scale-per-tile",
    ],
)
def test_batched_signed_prefix_replay(
    policy: bool | str, prepare: str, reuse_row_scale: bool | str
) -> None:
    _batched_signed_prefix_replay(
        paired=False,
        policy=policy,
        prepare=prepare,
        reuse_row_scale=reuse_row_scale,
        retain_rhs=policy is True,
    )


@pytest.mark.cuda
@pytest.mark.parametrize(
    "policy",
    [True, pytest.param("shared", marks=_SLOW), pytest.param("pooled", marks=_SLOW)],
    ids=["per-product", "shared", "pooled"],
)
def test_batched_two_cta_signed_prefix_replay(policy: str | bool) -> None:
    _batched_signed_prefix_replay(
        paired=True, policy=policy, prepare="fused", retain_rhs=policy is True
    )


@pytest.mark.cuda
@pytest.mark.parametrize(
    ("paired", "policy", "tile_n"),
    [
        (False, "shared", None),
        pytest.param(True, "shared", None, marks=_SLOW),
        pytest.param(False, "pooled", None, marks=_SLOW),
        (True, "pooled", 256),
    ],
    ids=["single-cta", "two-cta", "pooled", "two-cta-256-columns-pooled"],
)
def test_batched_two_accumulator_prefix_replay(
    paired: bool, policy: str, tile_n: int | None
) -> None:
    """Two accumulators; those of a 256-column tile share the columns the
    scales take, and a pair's worker drains its two tiles from either slot."""
    _batched_signed_prefix_replay(
        paired=paired,
        policy=policy,
        prepare="fused",
        accumulators=2,
        tile_n=tile_n,
        stages=None if tile_n is None else 4,
    )


@pytest.mark.cuda
@pytest.mark.parametrize(
    ("paired", "policy", "accumulators", "tile_n", "stages"),
    [
        (False, "shared", 1, None, 3),
        pytest.param(True, "pooled", 2, 256, 4, marks=_SLOW),
    ],
    ids=["single-cta", "two-cta-256-columns-pooled"],
)
def test_batched_sparse_signs_prefix_replay(
    paired: bool, policy: str, accumulators: int, tile_n: int | None, stages: int
) -> None:
    """One signed scale in a K step, among unsigned ones: a single lane of
    the transform warps folds it and its warp fences and resynchronizes,
    while the warps beside it, a pair's other CTA and the steps around it
    have nothing to fold, and every one of them still signals its stage."""
    _batched_signed_prefix_replay(
        paired=paired,
        policy=policy,
        prepare="fused",
        accumulators=accumulators,
        tile_n=tile_n,
        stages=stages,
        sparse_signs=True,
    )


@pytest.mark.cuda
def test_batched_mixed_rows_prefix_replay() -> None:
    """The pool's mixed row order: three workers take the eight tiles of a
    product's four row tiles as rows 0, 2, 1, 3 (and three row tiles as 0, 2,
    1 after the prefixes change), under two accumulators. Every live row is
    still written once and no other, replay after replay."""
    _batched_signed_prefix_replay(
        paired=False,
        policy="pooled",
        prepare="fused",
        accumulators=2,
        mixed_rows=True,
    )


@pytest.mark.cuda
@pytest.mark.parametrize(
    ("stages", "policy"),
    [
        (4, "shared"),
        pytest.param(8, "shared", marks=_SLOW),
        pytest.param(4, "pooled", marks=_SLOW),
    ],
    ids=["four-stages", "deepest-ring", "pooled"],
)
def test_batched_wide_tile_prefix_replay(stages: int, policy: str) -> None:
    """Two 192-column tiles per product: the second starts 64 rows into a
    scale chunk, with distinct scales on both sides of every chunk boundary.
    A pool's worker finds which of a product's tiles it holds for that."""
    _batched_signed_prefix_replay(
        paired=False, policy=policy, prepare="fused", stages=stages, tile_n=192
    )


@pytest.mark.cuda
@pytest.mark.parametrize(
    ("paired", "policy", "stages"),
    [
        pytest.param(False, True, 2, marks=_SLOW),
        (False, "shared", 11),
        pytest.param(True, True, 7, marks=_SLOW),
        pytest.param(False, "pooled", 3, marks=_SLOW),
        pytest.param(True, "pooled", 4, marks=_SLOW),
    ],
    ids=[
        "per-product",
        "shared-deep-ring",
        "two-cta-deep-ring",
        "pooled",
        "two-cta-pooled",
    ],
)
def test_batched_idle_workers_exit_prefix_replay(
    paired: bool, policy: str | bool, stages: int
) -> None:
    """Workers past the live prefix return before the prologue; the replays
    shrink, empty and regrow every product's prefix under one captured graph.
    The deep rings (the most stages their tiles fit) wrap inside one tile."""
    _batched_signed_prefix_replay(
        paired=paired,
        policy=policy,
        prepare="fused",
        idle_exit=True,
        stages=stages,
    )


@pytest.mark.cuda
@pytest.mark.parametrize(
    ("teams", "epilogue_n", "tile_n", "idle_exit", "policy"),
    [
        (2, 64, None, False, "shared"),
        (4, 32, None, True, "shared"),
        pytest.param(3, 32, 192, False, "shared", marks=_SLOW),
        pytest.param(4, 32, None, True, "pooled", marks=_SLOW),
    ],
    ids=[
        "two-chunks",
        "four-chunks-idle-exit",
        "six-chunks-wide-tile",
        "four-chunks-idle-exit-pooled",
    ],
)
def test_batched_epilogue_teams_prefix_replay(
    teams: int, epilogue_n: int, tile_n: int | None, idle_exit: bool, policy: str
) -> None:
    """Every team drains its own column chunks of each tile: all of a tile's
    columns are written once, by rows the prefix keeps, under one graph."""
    _batched_signed_prefix_replay(
        paired=False,
        policy=policy,
        prepare="fused",
        stages=3,
        tile_n=tile_n,
        epilogue_n=epilogue_n,
        teams=teams,
        idle_exit=idle_exit,
    )


def _batched_signed_prefix_replay(
    *,
    paired: bool,
    policy: str | bool,
    prepare: str,
    reuse_row_scale: bool | str = False,
    retain_rhs: bool = False,
    accumulators: int = 1,
    idle_exit: bool = False,
    stages: int | None = None,
    tile_n: int | None = None,
    tile_k: int | None = None,
    epilogue_n: int | None = None,
    teams: int = 1,
    sparse_signs: bool = False,
    mixed_rows: bool = False,
) -> None:
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in (
        (10, 0),
        (10, 3),
    ):
        pytest.skip("requires Blackwell block-scaled MMA")
    # Group-2 spans two M tiles, two N tiles and seven K steps, so the
    # six-stage ring wraps (including a full CTA with no live output).
    wide = paired or accumulators == 2
    a, b, sa, sb, out, row, post, edges = batched_operands(
        CUDA_DEVICE,
        m=512 if wide else 137,
        columns=256 if wide else 2 * tile_n if tile_n is not None else 128,
        # A requested ring depth gets fourteen K128 steps to wrap in.
        groups=112 if paired or stages is not None else 8,
    )
    e, m, g, _ = a.shape
    n = out.size(2)

    def index(count):
        return torch.arange(count, device=out.device)

    expert = index(e)[:, None, None]
    group = index(g)[None, :]
    ri = index(m)[:, None]
    ni = index(n)[:, None]
    # Repeat an exactly representable +/-1/2 nibble pair across each K group.
    # Store different E4M3 scales for rows, columns, K groups and experts.
    a_sign = 1 - 2 * ((expert + ri + group) % 2)
    aval = (1 + (ri + expert) % 2) * a_sign
    bval = 1 + ((expert + ni + group) % 2)
    a.view(torch.uint8).copy_(
        (
            (torch.where(aval.abs() == 1, 2, 4) + torch.where(aval < 0, 8, 0)) * 17
        ).unsqueeze(-1)
    )
    b.permute(0, 3, 1, 2).view(torch.uint8).copy_(
        (torch.where(bval == 1, 2, 4) * 17).unsqueeze(-1)
    )
    sl = (1 - 2 * ((expert + ri // 3 + group // 2) % 2)).float()
    if sparse_signs:
        # The scales a quantizer writes, but for one lhs scale in each of
        # four K steps, early and late ones: live rows of every product, in
        # its first and second row tile and, in a pair, in both CTAs.
        sl = torch.ones_like(sl)
        rows = (5, 200, 384, 130) if wide else (5, 62, 130, 16)
        steps = (3, g - g // 8, g // 2, g // 3)
        for at in zip((1, 0, 0, 2), rows, steps, strict=True):
            sl[at] = -1
    # Break the +/- group symmetry so a wrong operand, or substituting a
    # zero accumulator, cannot satisfy the oracle.  All products remain
    # exactly representable within FP32's integer precision.
    sl *= (2**expert).float()
    sl[:, :, 0] *= 2
    sr = (1 + (expert + ni // 5 + group) % 2).float()
    if sparse_signs:
        # And three rhs scales, of columns in both halves of a wide tile.
        for at in ((0, 3, g // 2 + 1), (2, 70, 9), (1, n - 56, g - 3)):
            sr[at] *= -1
    # This blocked packing is an independent reshape/permute, not the DSL's
    # integer indexing formula. Padded scale rows intentionally remain poison.

    def pack(data, plane):
        tmp = torch.full((e, plane.size(1) // g, g), float("nan"), device=out.device)
        tmp[:, : data.size(1)] = data
        return (
            tmp.reshape(e, -1, 4, 32, g // 4, 4)
            .permute(0, 1, 4, 3, 2, 5)
            .reshape_as(plane)
            .to(plane.dtype)
        )

    if paired and not sparse_signs:
        # Distinguish both halves of each replicated SFB page, independent
        # expert payloads, and the second 256-row A tile.
        sr *= 1 - 2 * ((ni // 64 + expert) % 2)
        sl *= 1 - 2 * ((ri // 128) % 2)
    sa.copy_(pack(sl, sa))
    sb.copy_(pack(sr, sb))
    row.copy_((1 - 2 * ((expert.view(e, 1) + ri.T) % 2)).float())
    row[:, 2] = -0.0
    cargs = (a, b, sa, sb, out, row, post, edges, "plain")
    edges.zero_()
    # Restrict the shared grid to one cluster per expert so a worker
    # must advance to the other partially live tile after the first wave.
    bound = batched_contraction._bind_isolated(cargs)
    cluster = 2 if paired else 1
    bound.config_spec.num_sm = e * cluster
    config = batched_config().config | {
        "cute_scaled_persistent": policy,
        "cute_scaled_prepare": prepare,
        "cute_scaled_cluster_m": cluster,
    }
    if accumulators == 2:
        config["cute_scaled_accumulator_stages"] = 2
    if paired:
        config.update(cute_scaled_tile_k=256, cute_scaled_stages=6)
    if stages is not None:
        config["cute_scaled_stages"] = stages
    if tile_n is not None:
        config["cute_scaled_tile_n"] = tile_n
    if tile_k is not None:
        config["cute_scaled_tile_k"] = tile_k
    if epilogue_n is not None:
        config["cute_scaled_epilogue_n"] = epilogue_n
    if teams != 1:
        config["cute_scaled_epilogue_teams"] = teams
    if idle_exit:
        config["cute_scaled_idle_exit"] = True
    if retain_rhs:
        config["cute_scaled_retain_rhs"] = True
    if reuse_row_scale:
        config["cute_scaled_reuse_row_scale"] = reuse_row_scale
    if mixed_rows:
        config["cute_scaled_mixed_rows"] = True
    cfg = helion.Config.from_dict(config)
    (plan,) = wrapper_plans(bound.to_code(cfg))
    assert plan.get("mixed_rows", False) is mixed_rows
    assert plan.get("retain_rhs", False) is retain_rhs
    assert plan.get("reuse_row_scale", False) is bool(reuse_row_scale)
    assert plan.get("row_scale_per_tile", False) is (reuse_row_scale == "tile")
    assert plan.get("idle_exit", False) is idle_exit
    assert plan.get("epilogue_teams", 1) == teams
    assert tile_k is None or plan["bk"] == tile_k
    assert stages is None or plan["stages"] == stages
    assert tile_n is None or plan["bn"] == tile_n
    # A pool keeps the whole budget: its workers cross from one product's
    # tiles into the next one's, whatever each product's prefix leaves live.
    assert plan["num_sm"] == (e * cluster if policy in (True, "pooled") else cluster)
    assert plan.get("pooled", False) is (policy == "pooled")
    assert plan.get("accumulator_stages", 1) == accumulators
    compiled = bound.compile_config(cfg)
    compiled(*cargs)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        compiled(*cargs)
    original = None
    initial = [385, 129, 17] if wide else [137, 9, 17]
    changed = [7, 257, 131] if wide else [7, 131, 17]
    for sizes, sign in (
        (initial, 1),
        (changed, -1),
        ([0, changed[1], changed[2]], 1),
        ([0, 0, 0], 1),
        (initial, 1),
    ):
        s = torch.tensor(sizes, dtype=torch.int64, device=out.device)
        edges[1:].copy_(s.cumsum(0))
        post.fill_(1)
        if sign < 0:
            post[1] = -0.0
        rhs_scale = sr.clone()
        rhs_scale[2, :, 0] *= sign
        sb.copy_(pack(rhs_scale, sb))
        out.view(torch.int16).fill_(0x5321)
        graph.replay()
        # All integer products/sums are exact; only the final BF16 cast
        # may round. Keep raw signed zero and every unwritten suffix byte.
        product = 16 * torch.bmm(
            (aval * sl).float(), (bval * rhs_scale).float().transpose(1, 2)
        )
        # Check the reference itself before it can bless a zero or a
        # duplicated expert. On expert 2 the same live row tests a changed
        # RHS scale with unchanged row and post factors on the next replay.
        anchor = product[:, 0, 0]
        assert torch.all(anchor != 0) and torch.unique(anchor).numel() == e
        sample = int(product[2, 0, 0].item())
        if sizes == initial:
            original = (sample, int(anchor[0].item()))
        if sign < 0:
            assert (
                original is not None
                and sample != original[0]
                and int(anchor[0].item()) == original[1]
            )
        expected = (
            ((product * row[:, :, None]) * post[:, None, None])
            .to(torch.bfloat16)
            .view(torch.int16)
        )
        live = index(m)[None, :] < s[:, None]
        torch.testing.assert_close(
            out.view(torch.int16),
            torch.where(live[:, :, None], expected, 0x5321),
            rtol=0,
            atol=0,
        )


# Each case is one store path of the placed epilogue, not a product of the
# axes: the route decides who stores a row (scalar, or staged per warp under
# one shared route), the chunk width and the row-scale reuse decide whether
# a lane owns the row it scales, the per-tile reuse moves its loads ahead of
# the tile, and teams split the chunks.
@pytest.mark.cuda
# One case per way a row's multiplier and route reach its stores (per chunk,
# per tile, shared by a warp, drained by teams); the last two repeat the
# plain and the fullest one on a pool of two workers for all three products.
@pytest.mark.parametrize(
    ("reuse_row_scale", "epilogue_n", "warp_route", "teams", "pooled"),
    [
        (False, 64, False, 1, False),
        pytest.param(True, 64, False, 1, False, marks=_SLOW),
        pytest.param(False, 32, True, 1, False, marks=_SLOW),
        (True, 64, True, 1, False),
        pytest.param(False, 64, False, 2, False, marks=_SLOW),
        pytest.param(True, 32, True, 4, False, marks=_SLOW),
        pytest.param("tile", 32, True, 1, False, marks=_SLOW),
        pytest.param("tile", 64, True, 2, False, marks=_SLOW),
        (False, 64, False, 1, True),
        pytest.param("tile", 64, True, 2, True, marks=_SLOW),
    ],
    ids=[
        "ordinary",
        "reuse-row-scale",
        "warp-route-32",
        "warp-route-64",
        "two-teams",
        "warp-route-four-teams",
        "warp-route-32-per-tile",
        "warp-route-64-two-teams-per-tile",
        "pooled",
        "pooled-warp-route-64-two-teams-per-tile",
    ],
)
def test_bounded_scatter_unique_owner_retargets_cuda_graph(
    reuse_row_scale: bool | str,
    epilogue_n: int,
    warp_route: bool,
    teams: int,
    pooled: bool,
) -> None:
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in (
        (10, 0),
        (10, 3),
    ):
        pytest.skip("requires Blackwell block-scaled MMA")
    a, b, sa, sb, out, row, post, edges, form, routes, owners, other = args = (
        placed_operands("cuda")
    )
    e, m, g, _ = a.shape
    n = out.size(1)
    r = out.size(0)
    a.view(torch.uint8).fill_(0x22)
    # Each column's packed G bits encode its one-based index. The independent
    # expected dot is 16*(column+1). Repeating an 8-column vector cannot pass.
    assert g == 8 and n == 128
    group = torch.arange(g, device=out.device)
    column = torch.arange(n, device=out.device) + 1
    bits = (column[None, :] >> group[:, None]) & 1
    b.view(torch.uint8).copy_(
        (bits.to(torch.uint8) * 0x22)[None, :, None, :].expand_as(b)
    )
    left = (2**group).float()[None, None, :].expand(e, sa.size(1) // g, g)
    sa.copy_(
        left.reshape(e, -1, 4, 32, g // 4, 4)
        .permute(0, 1, 4, 3, 2, 5)
        .reshape_as(sa)
        .to(sa.dtype)
    )
    sb.fill_(1)
    row.copy_(
        (1 + torch.arange(m, device=out.device, dtype=torch.float32) / 128)[
            None, :
        ].expand_as(row)
    )
    row[:, 2] = -0.0
    post.copy_(post.new_tensor([-1.0, 2.0, -3.0]))
    edges.fill_(0)
    routes.fill_(-1)
    owners.fill_(-1)
    cfg = batched_config()
    cfg.config["cute_scaled_epilogue_n"] = epilogue_n
    if warp_route:
        cfg.config["cute_scaled_warp_route"] = warp_route
    if reuse_row_scale:
        cfg.config["cute_scaled_reuse_row_scale"] = reuse_row_scale
    if teams != 1:
        cfg.config["cute_scaled_epilogue_teams"] = teams
    if pooled:
        # Two workers for the six tiles of three products: each crosses
        # from one product's rows, routes and multipliers into the next's.
        cfg.config["cute_scaled_persistent"] = "pooled"
        bound = batched_contraction._bind_isolated(args)
        bound.config_spec.num_sm = 2
    else:
        bound = batched_contraction.bind(args)
    (plan,) = wrapper_plans(bound.to_code(cfg))
    assert plan.get("pooled", False) is pooled
    assert plan.get("reuse_row_scale", False) is bool(reuse_row_scale)
    assert plan.get("row_scale_per_tile", False) is (reuse_row_scale == "tile")
    assert plan.get("warp_route", False) is warp_route
    assert plan.get("epilogue_teams", 1) == teams
    f = bound.compile_config(cfg)
    f(*args)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        f(*args)
    for epoch in (0, 1, 2, 0):
        # Noncanonical modulo (139 rows), collisions, wrong owners, padding,
        # empty expert and entire empty/return. Program must preserve row bits.
        heights = [0, 0, 0] if epoch == 2 else [137, 0, 5] if epoch == 0 else [2, 7, 1]
        packed = torch.tensor(heights, dtype=torch.int64).cumsum(0)
        edges.copy_(torch.cat([torch.tensor([7]), packed + 7]).to(edges.device))
        fw = torch.full((e, m), -1, dtype=torch.int32)
        rev = torch.full((2, r), -1, dtype=torch.int32)
        for expert, count in enumerate(heights):
            for j in range(count):
                peer = (expert + j + epoch) % 2
                slot = (3 * j + expert + epoch) % r
                fw[expert, j] = peer * r + slot
                rev[peer, slot] = expert * m + j
        fw[0, 0] = -(1 << 31)
        fw[0, 1] = 2 * r
        fw[0, 3] = 0
        fw[1, 0] = 0
        rev[0, 0] = m
        routes.copy_(fw)
        owners.copy_(rev)
        # Both the input scales and the destinations change between replays.
        sf = -2 if epoch == 1 else 1
        sb.fill_(sf)
        out.fill_(-317)
        other.fill_(-317)
        graph.replay()
        ref = torch.full((2, r, n), -317.0, dtype=torch.bfloat16)
        for expert, count in enumerate(heights):
            for j in range(count):
                code = int(fw[expert, j])
                if (
                    0 <= code < 2 * r
                    and int(rev[code // r, code % r]) == expert * m + j
                ):
                    row_factor = -0.0 if j == 2 else 1 + j / 128
                    ref[code // r, code % r].copy_(
                        (
                            ((torch.arange(n, dtype=torch.float32) + 1) * (16 * sf))
                            * row_factor
                        )
                        * [-1.0, 2.0, -3.0][expert]
                    )
        actual = torch.stack((out, other)).cpu()
        assert torch.equal(actual.view(torch.int16), ref.view(torch.int16))


# Not a product of the axes: the gate's packet width (4, 8 or 16 columns)
# decides where the two halves of a pair lie in a tile; a lane-pair store,
# where two neighboring lanes write one 32-byte sector, runs at each width
# and, at width 8, on two CTAs a tile; the clamped gate, fed a NaN row
# multiplier, runs under the plain store and under lane pairs on two CTAs.
@pytest.mark.cuda
@pytest.mark.parametrize(
    ("grain", "lane_pairs", "cluster", "clamped"),
    [
        pytest.param(4, False, 1, False, id="4-False-1"),
        pytest.param(8, False, 1, False, id="8-False-1"),
        pytest.param(16, False, 1, False, id="16-False-1"),
        pytest.param(8, True, 1, False, id="8-True-1"),
        pytest.param(8, True, 2, False, id="8-True-2", marks=_SLOW),
        pytest.param(4, True, 1, False, id="4-True-1", marks=_SLOW),
        pytest.param(16, True, 1, False, id="16-True-1", marks=_SLOW),
        pytest.param(8, False, 1, True, id="ordered-clamp"),
        pytest.param(8, True, 2, True, id="ordered-clamp-lane-pairs", marks=_SLOW),
    ],
)
def test_paired_columns_replay_preserves_rounding_and_row_ownership(
    grain: int, lane_pairs: bool, cluster: int, clamped: bool
) -> None:
    _check_gated_c_slots(grain, lane_pairs, cluster, clamped, accumulators=1)


@pytest.mark.cuda
@pytest.mark.parametrize(
    ("cluster", "policy"),
    [
        (1, "shared"),
        pytest.param(2, "shared", marks=_SLOW),
        pytest.param(1, "pooled", marks=_SLOW),
    ],
    ids=["1", "2", "pooled"],
)
def test_batched_g8_two_accumulator_prefix_replay(cluster: int, policy: str) -> None:
    """Exercise C0→C1→C0 under signed clamped G8, including a partial cluster."""
    _check_gated_c_slots(8, True, cluster, True, accumulators=2, policy=policy)


@pytest.mark.cuda
def test_batched_g8_dependent_launch_replay() -> None:
    """The entry wait covers the live row bounds and the signed scale team."""
    _check_gated_c_slots(8, True, 1, True, accumulators=2, pdl=True)


@pytest.mark.cuda
@pytest.mark.parametrize(
    ("teams", "epilogue_n", "stages", "policy", "reuse"),
    [
        (4, 32, 4, "pooled", "tile"),
        pytest.param(1, 32, 5, "shared", False, marks=_SLOW),
        pytest.param(2, 64, 4, "shared", False, marks=_SLOW),
    ],
    ids=[
        "four-teams-pooled-per-tile",
        "one-team-two-shared-chunks",
        "two-teams-one-shared-chunk",
    ],
)
def test_batched_wide_g8_shared_accumulators_replay(
    teams: int, epilogue_n: int, stages: int, policy: str, reuse: bool | str
) -> None:
    """Two accumulators of a 256-column tile share the columns the scales
    take: C0→C1→C0→C1 on a pair of CTAs under signed clamped G8, each slot
    drained toward the columns it keeps, the stage returned behind the last
    shared chunk a thread reads. A team for each of the two shared 32-column
    chunks (the pair of the seeds), one team that reads both, and two teams
    over one shared 64-column chunk; the teams' staging leaves four stages."""
    _check_gated_c_slots(
        8,
        True,
        2,
        True,
        accumulators=2,
        wide_panel=True,
        teams=teams,
        epilogue_n=epilogue_n,
        stages=stages,
        policy=policy,
        reuse=reuse,
    )


@pytest.mark.cuda
def test_batched_wide_two_cta_g8_signed_prefix_replay() -> None:
    """Both B pages, signed scales, a five-stage ring wrap and empty CTA partners."""
    _check_gated_c_slots(8, True, 2, True, accumulators=1, wide_panel=True)


@pytest.mark.cuda
@pytest.mark.parametrize(
    ("lane_pairs", "teams", "epilogue_n", "cluster", "reuse"),
    [
        (True, 2, 64, 1, False),
        pytest.param(True, 4, 32, 1, False, marks=_SLOW),
        pytest.param(False, 4, 32, 1, False, marks=_SLOW),
        pytest.param(True, 2, 64, 2, False, marks=_SLOW),
        pytest.param(True, 3, 32, 1, "tile", marks=_SLOW),
        pytest.param(True, 2, 64, 2, "tile", marks=_SLOW),
    ],
    ids=[
        "lane-pairs-two-teams",
        "lane-pairs-four-teams",
        "four-teams",
        "two-cta-lane-pairs-two-teams",
        "lane-pairs-three-teams-per-tile",
        "two-cta-lane-pairs-two-teams-per-tile",
    ],
)
def test_gated_epilogue_teams_replay(
    lane_pairs: bool, teams: int, epilogue_n: int, cluster: int, reuse: bool | str
) -> None:
    """Gate and up columns of a pair stay in one team's chunk: the clamped
    gate, its BF16 rounding and the prefix are those of one team. Each CTA of
    a pair drains its own rows with its own teams, and a lane may load its
    row's multiplier once per tile."""
    _check_gated_c_slots(
        8,
        lane_pairs,
        cluster,
        True,
        accumulators=1,
        teams=teams,
        epilogue_n=epilogue_n,
        reuse=reuse,
    )


@pytest.mark.cuda
@pytest.mark.parametrize(
    ("grain", "lane_pairs", "clamped", "propagate_nan"),
    [(4, False, False, False), (8, True, True, False), (8, True, True, True)],
)
def test_dense_gate_reads_live_table_after_capture(
    grain: int, lane_pairs: bool, clamped: bool, propagate_nan: bool
) -> None:
    _check_gated_c_slots(
        grain,
        lane_pairs,
        1,
        clamped,
        accumulators=1,
        indexed_gate=True,
        propagate_nan=propagate_nan,
    )


def _check_gated_c_slots(
    grain: int,
    lane_pairs: bool,
    cluster: int,
    clamped: bool,
    *,
    accumulators: int,
    wide_panel: bool = False,
    teams: int = 1,
    epilogue_n: int | None = None,
    stages: int = 5,
    reuse: bool | str = False,
    policy: str = "shared",
    indexed_gate: bool = False,
    propagate_nan: bool = False,
    pdl: bool = False,
) -> None:
    """``stages`` is the ring of a wide panel (256 columns on two CTAs)."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in (
        (10, 0),
        (10, 3),
    ):
        pytest.skip("requires Blackwell block-scaled MMA")
    device = torch.device("cuda")
    e, n = 2, 512 if wide_panel else 256
    exercise_ring = accumulators == 2 or wide_panel
    m = 512 if exercise_ring else (137 if cluster == 1 else 256)
    g = 112 if exercise_ring else 8
    a, b, sa, sb, _, row, post, edges = batched_operands(
        device, e=e, m=m, columns=n, groups=g
    )
    # An output packet spans two panels, one panel, or half a panel.
    ix = torch.arange(n, device=device)
    panel = 2 * grain
    packed_col = ix // panel * grain + ix % grain + (ix % panel // grain) * (n // 2)
    gen = torch.Generator(device=device).manual_seed(417)

    def signed(shape):
        return 1 - 2 * torch.randint(2, shape, generator=gen, device=device)

    av = signed((e, m, g))
    bv = signed((e, n, g))
    lhs = signed((e, m, g)) * torch.randint(
        1, 3, (e, m, g), generator=gen, device=device
    )
    rhs = signed((e, n, g)) * torch.randint(
        1, 3, (e, n, g), generator=gen, device=device
    )

    def fp4(data):
        # Both nibbles of each byte encode the same +1 or -1.
        return torch.where(data > 0, 0x22, 0xAA).to(torch.uint8).unsqueeze(-1)

    def blocked(data, plane):
        pad = torch.full((e, plane.shape[1] // g, g), float("nan"), device=device)
        pad[:, : data.size(1)] = data
        return (
            pad.reshape(e, -1, 4, 32, g // 4, 4)
            .permute(0, 1, 4, 3, 2, 5)
            .reshape_as(plane)
            .to(plane.dtype)
        )

    a.view(torch.uint8).copy_(fp4(av))
    b.permute(0, 3, 1, 2).view(torch.uint8).copy_(fp4(bv[:, packed_col]))
    sa.copy_(blocked(lhs, sa))
    row.copy_((torch.arange(m, device=device)[None, :] % 13 - 6.1) / 121.0)
    post.copy_(torch.tensor([0.87, -1.13], device=device))
    if clamped:
        row[0, 1] = float("nan")
    gu = 0x5143
    bank = torch.full((e * m * (n // 2) + 16,), gu, device=device, dtype=torch.int16)
    out = bank[8:-8].view(torch.bfloat16).view(e, m, n // 2)
    edges.zero_()
    sb.copy_(blocked(rhs[:, packed_col], sb))
    aa = (
        a,
        b,
        sa,
        sb,
        out,
        row,
        post,
        edges,
        "clamp_up" if propagate_nan else "clamped_glu" if clamped else f"glu{grain}",
    )
    table = None
    if indexed_gate:
        bits = torch.arange(65537, device=device)
        table = (1 + ((bits ^ (bits >> 8)) % 11)).float()[1:]
        aa = gated_batched_contraction.normalize_args(*aa, gate_table=table)
    bound = gated_batched_contraction._bind_isolated(aa)
    config = batched_config()
    if exercise_ring:
        # One complete worker cluster per expert: four tiles in the tall case
        # force bank wrap even on large devices.
        bound.config_spec.num_sm = e * cluster
        config.config.update(
            cute_scaled_persistent=policy,
            cute_scaled_tile_k=256,
            cute_scaled_stages=stages if wide_panel else 6 if cluster == 2 else 3,
            cute_scaled_epilogue_n=64,
            cute_scaled_reuse_row_scale=True,
            cute_scaled_accumulator_stages=accumulators,
        )
    if wide_panel:
        config.config["cute_scaled_tile_n"] = 256
    if lane_pairs:
        config.config.update(
            cute_scaled_gated_lane_pairs=True, cute_scaled_cluster_m=cluster
        )
    if epilogue_n is not None:
        config.config["cute_scaled_epilogue_n"] = epilogue_n
    if teams != 1:
        config.config["cute_scaled_epilogue_teams"] = teams
    if reuse:
        config.config["cute_scaled_reuse_row_scale"] = reuse
    if pdl:
        config.config["cute_pdl"] = True
    (plan,) = wrapper_plans(bound.to_code(config))
    assert plan["pdl"] is pdl
    assert plan.get("accumulator_stages", 1) == accumulators
    assert plan.get("epilogue_teams", 1) == teams
    assert plan.get("row_scale_per_tile", False) is (reuse == "tile")
    if exercise_ring:
        # A pool keeps the budget of both products for the tiles of either.
        workers = e * cluster if policy == "pooled" else cluster
        assert plan["reuse_row_scale"] is True and plan["num_sm"] == workers
        assert plan.get("pooled", False) is (policy == "pooled")
        assert (g * 16) // plan["bk"] > plan["stages"]
    if wide_panel:
        assert (plan["bn"], plan["bk"], plan["stages"]) == (256, 256, stages)
    assert plan["gated_columns"] == grain
    assert ("gate_table_idx" in plan) is indexed_gate
    assert plan.get("gated_lane_pairs", False) is lane_pairs
    assert plan["cluster_m"] == cluster
    fn = bound.compile_config(config)
    fn(*aa)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        fn(*aa)
    initial, moved = ([385, 129], [7, 257]) if exercise_ring else ([137, 29], [7, 132])
    epochs = [
        (initial, "original"),
        (moved, "moved"),
        ([0, 0], "empty"),
        (initial, "original"),
    ]
    for sizes, epoch in epochs:
        left = lhs
        scales = rhs.clone()
        if epoch != "original":
            scales[1, :, 3] *= -1
        sb.copy_(blocked(scales[:, packed_col], sb))
        counts = edges.new_tensor(sizes)
        edges[1:].copy_(counts.cumsum(0))
        bank.fill_(gu)
        if table is not None:
            table.neg_()
        graph.replay()
        # Exact integer dot product in canonical (unpaired) column order.
        raw = 16 * torch.bmm((av * left).float(), (bv * scales).float().transpose(1, 2))
        raw = (raw * row[:, :, None]) * post[:, None, None]
        x, y = raw.to(torch.bfloat16).chunk(2, dim=-1)

        def activate(x, y):
            y = y.float()
            if table is not None:
                index = x.view(torch.int16).int().bitwise_and(65535)
                if propagate_nan:
                    y = torch.clamp(y, -4.75, 4.75) + 1.0
                elif clamped:
                    hi = torch.full_like(y, 4.75)
                    y = torch.fmin(torch.fmax(y, -hi), hi) + 1.0
                return (table[index] * y).to(torch.bfloat16)
            x = x.float()
            arg = x
            if clamped:
                hi = torch.full_like(x, 4.75)
                x = torch.fmin(x, hi)
                y = torch.fmin(torch.fmax(y, -hi), hi) + 1.0
                arg = 1.625 * x
            return ((x * (1.0 / (1.0 + torch.exp(-arg)))) * y).to(torch.bfloat16)

        ref = activate(x, y)
        if sizes[0]:
            xx, yy = raw.chunk(2, dim=-1)
            unrounded = activate(x if table is not None else xx, yy)
            finite = ref.isfinite() & unrounded.isfinite()
            assert (finite & (ref != unrounded)).any() and (finite & (ref != 0)).any()
        live = torch.arange(m, device=device)[None, :] < counts[:, None]
        if propagate_nan and sizes[0]:
            # The table factors are finite. Compare the NaN up row by
            # classification, and every other BF16 value by its bits.
            assert out[0, 1].isnan().all()
            ref[0, 1] = out[0, 1]
        assert torch.equal(
            out.view(torch.int16),
            torch.where(live[:, :, None], ref.view(torch.int16), gu),
        )
        assert (bank[:8] == gu).all() and (bank[-8:] == gu).all()


@pytest.mark.cuda
@pytest.mark.parametrize(
    (
        "tile_n",
        "tile_k",
        "stages",
        "warp_route",
        "teams",
        "chunk",
        "policy",
        "accumulators",
    ),
    [
        (256, 256, 5, True, 1, 64, "shared", 1),
        pytest.param(128, 128, 6, True, 1, 64, "shared", 1, marks=_SLOW),
        pytest.param(128, 256, 5, False, 1, 64, "shared", 1, marks=_SLOW),
        (256, 128, 4, False, 1, 64, "shared", 1),
        pytest.param(256, 256, 4, True, 2, 64, "shared", 1, marks=_SLOW),
        pytest.param(256, 256, 4, True, 4, 32, "shared", 1, marks=_SLOW),
        pytest.param(256, 256, 5, True, 1, 64, "pooled", 1, marks=_SLOW),
        pytest.param(256, 256, 4, True, 2, 64, "pooled", 2, marks=_SLOW),
    ],
    ids=[
        "wide-shared-route",
        "narrow-shared-route",
        "k256-own-route",
        "n256-own-route",
        "wide-shared-route-two-teams-per-tile",
        "wide-shared-route-four-teams-per-tile",
        "wide-shared-route-pooled",
        "wide-shared-route-two-teams-shared-accumulators-pooled",
    ],
)
def test_paired_owned_rows_signed_changed_maps_replay(
    tile_n: int,
    tile_k: int,
    stages: int,
    warp_route: bool,
    teams: int,
    chunk: int,
    policy: str,
    accumulators: int,
) -> None:
    """Disjoint typed destinations on two banks, including an inactive CTA
    partner, on each of the pair's tiles with and without a shared route;
    each CTA's rows drained on two teams of 64-column chunks (the pair of
    the seeds) and on four of 32, with the routes and multipliers loaded
    once per tile; and the pair of the seeds on its two accumulators, which
    share the scales' columns: each CTA places its rows from either slot."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in (
        (10, 0),
        (10, 3),
    ):
        pytest.skip("requires Blackwell NVFP4 tensor cores")
    m, n, g, slots = 512, 512, 112, 263
    args = list(placed_operands(CUDA_DEVICE, m=m, columns=n, groups=g, slots=slots))
    poison = 0x5427

    def guarded():
        bank = torch.full(
            (slots * n + 16,), poison, device=CUDA_DEVICE, dtype=torch.int16
        )
        return bank, bank[8:-8].view(torch.bfloat16).view(slots, n)

    guards, args[4] = guarded()
    other_guard, args[-1] = guarded()
    a, b, sa, sb, out, row, post, edges, _, routes, owners, other = args
    e = a.size(0)
    gen = torch.Generator().manual_seed(8893)

    def signs(shape):
        return 1 - 2 * torch.randint(2, shape, generator=gen)

    av, bv = signs((e, m, g)), signs((e, n, g))
    left = signs((e, m, g)) * torch.randint(1, 3, (e, m, g), generator=gen)
    right = signs((e, n, g)) * torch.randint(1, 3, (e, n, g), generator=gen)

    def blocked(scale):
        return (
            scale.reshape(e, -1, 4, 32, g // 4, 4)
            .permute(0, 1, 4, 3, 2, 5)
            .reshape(e, -1)
            .to(torch.float8_e4m3fn)
        )

    a.view(torch.uint8).copy_(torch.where(av > 0, 0x22, 0xAA).unsqueeze(-1))
    b.permute(0, 3, 1, 2).view(torch.uint8).copy_(
        torch.where(bv > 0, 0x22, 0xAA).unsqueeze(-1)
    )
    sa.copy_(blocked(left))
    sb.copy_(blocked(right))
    rs = (
        (torch.arange(m)[None, :] + 17 * torch.arange(e)[:, None]) % 23 - 11
    ).float() / 16
    rs[:, 2] = -0.0
    ps = torch.tensor([-0.75, 1.25, -2.5])
    row.copy_(rs)
    post.copy_(ps)
    edges.zero_()
    routes.fill_(-1)
    owners.fill_(-1)
    bound = batched_contraction._bind_isolated(tuple(args))
    bound.config_spec.num_sm = e * 2
    cfg = helion.Config.from_dict(
        batched_config().config
        | {
            "cute_scaled_tile_n": tile_n,
            "cute_scaled_tile_k": tile_k,
            "cute_scaled_stages": stages,
            "cute_scaled_epilogue_n": chunk,
            "cute_scaled_cluster_m": 2,
            "cute_scaled_warp_route": warp_route,
            "cute_scaled_reuse_row_scale": True if teams == 1 else "tile",
            "cute_scaled_persistent": policy,
            "cute_scaled_accumulator_stages": accumulators,
        }
        | ({} if teams == 1 else {"cute_scaled_epilogue_teams": teams})
    )
    (plan,) = wrapper_plans(bound.to_code(cfg))
    assert plan.get("accumulator_stages", 1) == accumulators
    assert (
        plan.get("warp_route", False) is warp_route
        and plan["row_placement_slots"] == slots
        # A pair for each product, or the three pairs for all their tiles.
        and plan["num_sm"] == (2 * e if policy == "pooled" else 2)
        and plan.get("pooled", False) is (policy == "pooled")
    )
    assert plan.get("epilogue_teams", 1) == teams
    assert plan.get("row_scale_per_tile", False) is (teams != 1)
    assert (
        plan["cluster_m"] == 2
        and (plan["bn"], plan["bk"], plan["stages"]) == (tile_n, tile_k, stages)
        and g * 16 // plan["bk"] > plan["stages"]
    )
    run = bound.compile_config(cfg)
    run(*args)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run(*args)
    for heights, change in (
        ([385, 0, 129], False),
        ([7, 257, 1], True),
        ([0, 0, 0], True),
        ([385, 0, 129], False),
    ):
        fw = torch.full((e, m), -1, dtype=torch.int32)
        rev = torch.full((2, slots), -1, dtype=torch.int32)
        # Reverse assignment is independent of the compiler mapping. A unique
        # witness selects at most one producer when live rows collide.
        for ex, count in enumerate(heights):
            for j in range(count):
                slab = (j + ex + int(change)) % 2
                dst = (73 * j + 19 * ex + int(change)) % slots
                fw[ex, j] = slab * slots + dst
                rev[slab, dst] = ex * m + j
        fw[0, 0] = -(1 << 31)
        fw[0, 1] = 2 * slots
        fw[0, 2] = 0
        rev[0, 0] = m + 2
        # A stale yet mutually agreeing pair outside the source prefix cannot write.
        fw[2, 400] = slots - 1
        rev[0, slots - 1] = 2 * m + 400
        rhs = right.clone()
        if change:
            rhs[:, 128:, 65:] *= -1
        sb.copy_(blocked(rhs))
        routes.copy_(fw)
        owners.copy_(rev)
        edges.copy_(
            torch.tensor(
                [11] + [11 + x for x in torch.tensor(heights).cumsum(0).tolist()]
            )
        )
        guards.fill_(poison)
        other_guard.fill_(poison)
        graph.replay()
        vals = (
            (
                16
                * torch.bmm((av * left).float(), (bv * rhs).float().transpose(1, 2))
                * rs[:, :, None]
                * ps[:, None, None]
            )
            .to(torch.bfloat16)
            .view(torch.int16)
        )
        ref = torch.full((2, slots, n), poison, dtype=torch.int16)
        for ex, count in enumerate(heights):
            for j in range(count):
                code = int(fw[ex, j])
                if (
                    0 <= code < 2 * slots
                    and int(rev[code // slots, code % slots]) == ex * m + j
                ):
                    ref[code // slots, code % slots] = vals[ex, j]
        assert torch.equal(torch.stack((out, other)).view(torch.int16).cpu(), ref)
        for bank in (guards, other_guard):
            assert (bank[:8] == poison).all() and (bank[-8:] == poison).all()
