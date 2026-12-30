"""Tests for ``hoist_vector_broadcast_loads`` (straddling broadcast hoist)."""

from __future__ import annotations

import ast
import re
import textwrap

import pytest
import torch

import helion
from helion._compiler.cute.hoist_vector_broadcast_loads import (
    hoist_vector_broadcast_loads,
)
from helion._compiler.cute.lane_invariant_division import LaunchExtents
from helion._testing import DEVICE
from helion._testing import skipIfNotCUDA
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import cpu_bind
import helion.language as hl

pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["cute"])]

_META = torch.device("meta")


def _run_pass(
    source: str,
    *,
    tensors: dict[str, torch.Tensor] | None = None,
    disjoint: set[frozenset[str]] | None = None,
    constexpr_values: dict[str, int] | None = None,
    launch: LaunchExtents | None = None,
    repeated: int | None = None,
) -> str:
    """``repeated``: the statement that also stands at the end, as the same object."""
    tree = ast.parse(textwrap.dedent(source))
    if repeated is not None:
        tree.body.append(tree.body[repeated])
    counter = 0

    def new_var(prefix: str) -> str:
        nonlocal counter
        name = prefix if counter == 0 else f"{prefix}_{counter}"
        counter += 1
        return name

    if tensors is None:
        tensors = {
            "in0": torch.empty((128, 2048, 49), dtype=torch.bfloat16, device=_META),
            "in1": torch.empty((2048,), dtype=torch.float32, device=_META),
            "out0": torch.empty((128, 2048, 49), dtype=torch.bfloat16, device=_META),
        }
    if disjoint is None:
        disjoint = {frozenset(("in1", "out0")), frozenset(("in0", "out0"))}
    if constexpr_values is None:
        constexpr_values = {"_BLOCK_SIZE_0_1_2": 4096}
    if launch is None:
        launch = LaunchExtents(threads=(256, 1, 1), blocks=(3136, 1, 1))
    rewritten = hoist_vector_broadcast_loads(
        tree.body,
        tensors=tensors,
        proven_disjoint_tensor_pairs=disjoint,
        constexpr_values=constexpr_values,
        launch=launch,
        new_var=new_var,
    )
    return ast.unparse(ast.Module(body=rewritten, type_ignores=[]))


@pytest.mark.parametrize("repeated", [None, 1])
def test_a_name_that_a_branch_rebinds_loses_its_bounds(repeated: int | None) -> None:
    """``base`` is 0 or 2**32 at the load. Under the bounds of the first the pass would
    divide ``cutlass.Uint32(base)``, which is 0 for both."""
    source = """
    base = cutlass.Int64(0)
    if flag:
        base = cutlass.Int64(4294967296)
    for v in cutlass.range_constexpr(2):
        offsets = base + cutlass.Int64(v)
        value = (in1.iterator + (offsets // 3 % 2)).load()
        (out0.iterator + v).store(cutlass.BFloat16(value))
    """
    out = _run_pass(source, repeated=repeated)
    assert "cutlass.Uint32(base)" not in out
    # Without the branch it does.
    lines = [line for line in source.split("\n") if "flag" not in line]
    lines = [line for line in lines if "4294967296" not in line]
    assert "cutlass.Uint32(base)" in _run_pass("\n".join(lines))


def test_form_b_hoists_above_blocked_outer_lane_loop() -> None:
    src = """
    pid_flat = cutlass.Int32(cute.arch.block_idx()[0])
    offsets_base = pid_flat * _BLOCK_SIZE_0_1_2 + cutlass.Int32(cute.arch.thread_idx()[0]) * 16
    for lane in cutlass.range_constexpr(2):
        lane_base = offsets_base + cutlass.Int32(lane) * 8
        _tile_store_vals = []
        for vec_lane in cutlass.range_constexpr(8):
            offsets = lane_base + cutlass.Int32(vec_lane)
            indices_1 = cutlass.Int32(cutlass.Uint32(cutlass.Int32(cutlass.Uint32(offsets) // cutlass.Uint32(49))) % cutlass.Uint32(2048))
            mask = True
            tmp1 = (in1.iterator + cutlass.Int32(indices_1) * cutlass.Int32(in1.layout.stride[0])).load() if mask else cutlass.Float32(0)
            _tile_store_vals.append(cutlass.BFloat16(tmp1).bitcast(cutlass.Uint16))
        _cute_store_u16_vec(out0.iterator + cutlass.Int32(lane_base), _tile_store_vals)
    """
    out = _run_pass(src)
    assert "_straddle_q0 = cutlass.Uint32(offsets_base) // cutlass.Uint32(49)" in out
    assert out.index("_straddle_q0") < out.index(
        "for lane in cutlass.range_constexpr(2):"
    )
    assert "cutlass.Int32(34)" in out  # 49 - (16 - 1) == 34
    assert "49 - (lane * 8 + vec_lane)" in out
    assert out.count("// cutlass.Uint32(49)") == 1
    assert "indices_1 =" not in out


def test_form_b_picks_the_lane_base_used_by_offsets() -> None:
    # Two `X = B + lane * 8` bindings precede the V-loop; the pass must pick
    # the base `48` of `b` (which `offsets` actually uses), not `0` of `a`.
    src = """
    for lane in cutlass.range_constexpr(2):
        a = 0 + cutlass.Int32(lane) * 8
        b = 48 + cutlass.Int32(lane) * 8
        for vec_lane in cutlass.range_constexpr(8):
            offsets = b + cutlass.Int32(vec_lane)
            indices_1 = offsets // 49 % 2048
            tmp1 = (in1.iterator + cutlass.Int32(indices_1)).load()
            y = tmp1 + tmp1
    """
    out = _run_pass(src)
    assert "_straddle_q0 = cutlass.Uint32(48) // cutlass.Uint32(49)" in out
    assert "cutlass.Uint32(0)" not in out


def test_form_b_falls_back_to_form_a_when_divisor_smaller_than_outer_span() -> None:
    # Inner divisor 9 < L * V = 16, but 9 >= V = 8 -> Form A inside `for lane`.
    src = """
    pid_flat = cutlass.Int32(cute.arch.block_idx()[0])
    offsets_base = pid_flat * _BLOCK_SIZE_0_1_2 + cutlass.Int32(cute.arch.thread_idx()[0]) * 16
    for lane in cutlass.range_constexpr(2):
        lane_base = offsets_base + cutlass.Int32(lane) * 8
        _tile_store_vals = []
        for vec_lane in cutlass.range_constexpr(8):
            offsets = lane_base + cutlass.Int32(vec_lane)
            indices_1 = offsets // 9 % 64
            mask = True
            tmp1 = (in1.iterator + cutlass.Int32(indices_1) * cutlass.Int32(in1.layout.stride[0])).load() if mask else cutlass.Float32(0)
            _tile_store_vals.append(cutlass.BFloat16(tmp1).bitcast(cutlass.Uint16))
        _cute_store_u16_vec(out0.iterator + cutlass.Int32(lane_base), _tile_store_vals)
    """
    out = _run_pass(src)
    assert out.index("for lane in cutlass.range_constexpr(2):") < out.index(
        "_straddle_q0"
    )
    assert out.index("_straddle_q0") < out.index(
        "for vec_lane in cutlass.range_constexpr(8):"
    )
    assert "cutlass.Int32(2)" in out  # 9 - (8 - 1) == 2


def test_form_b_falls_back_to_form_a_when_store_may_alias() -> None:
    src = """
    pid_flat = cutlass.Int32(cute.arch.block_idx()[0])
    offsets_base = pid_flat * _BLOCK_SIZE_0_1_2 + cutlass.Int32(cute.arch.thread_idx()[0]) * 16
    for lane in cutlass.range_constexpr(2):
        lane_base = offsets_base + cutlass.Int32(lane) * 8
        _tile_store_vals = []
        for vec_lane in cutlass.range_constexpr(8):
            offsets = lane_base + cutlass.Int32(vec_lane)
            indices_1 = offsets // 49 % 2048
            tmp1 = (in1.iterator + cutlass.Int32(indices_1) * cutlass.Int32(in1.layout.stride[0])).load()
            _tile_store_vals.append(cutlass.BFloat16(tmp1).bitcast(cutlass.Uint16))
        _cute_store_u16_vec(out0.iterator + cutlass.Int32(lane_base), _tile_store_vals)
    """
    # Empty disjoint pairs: out0 store in outer_loop may alias in1, so Form B
    # declines, while inner v_loop has no memory store and Form A still fires.
    out = _run_pass(src, disjoint=set())
    assert out.index("for lane in cutlass.range_constexpr(2):") < out.index(
        "_straddle_q0"
    )
    assert out.index("_straddle_q0") < out.index(
        "for vec_lane in cutlass.range_constexpr(8):"
    )


def test_masked_lt_emits_overflow_free_guards() -> None:
    src = """
    pid_flat = cutlass.Int32(cute.arch.block_idx()[0])
    offsets_base = pid_flat * _BLOCK_SIZE_0_1_2 + cutlass.Int32(cute.arch.thread_idx()[0]) * 16
    for lane in cutlass.range_constexpr(2):
        lane_base = offsets_base + cutlass.Int32(lane) * 8
        for vec_lane in cutlass.range_constexpr(8):
            offsets = lane_base + cutlass.Int32(vec_lane)
            indices_1 = offsets // 49 % 2048
            mask = offsets < 12845056
            tmp1 = (in1.iterator + cutlass.Int32(indices_1) * cutlass.Int32(in1.layout.stride[0])).load() if mask else cutlass.Float32(0)
            y = tmp1 + tmp1
    """
    out = _run_pass(src)
    assert "< cutlass.Int32(12845056)" in out
    # (12845056 - 1) // 49 == 262143
    assert "< cutlass.Uint32(262143)" in out
    assert "if mask else cutlass.Float32(0)" in out


def test_multi_divisor_common_base_and_policy_load() -> None:
    src = """
    pid_flat = cutlass.Int32(cute.arch.block_idx()[0])
    offsets_base = pid_flat * _BLOCK_SIZE_0_1_2 + cutlass.Int32(cute.arch.thread_idx()[0]) * 8
    for vec_lane in cutlass.range_constexpr(8):
        offsets = offsets_base + cutlass.Int32(vec_lane)
        idx0 = offsets // 98
        idx1 = offsets // 49 % 2
        tmp1 = _cute_scalar_policy_load(in1.iterator + cutlass.Int32(idx0) * cutlass.Int32(in1.layout.stride[0]) + cutlass.Int32(idx1), cutlass.Float32, 'last')
        y = tmp1 + cutlass.Float32(idx1)
    """
    out = _run_pass(src)
    assert out.count("// cutlass.Uint32(49)") == 1
    assert "// cutlass.Uint32(2)" in out
    assert out.count("_cute_scalar_policy_load(") == 2
    # idx1 is still used by `y = tmp1 + cutlass.Float32(idx1)`, so it stays as a select.
    assert "idx1 = " in out
    assert "idx0 = " not in out


def test_int64_and_int32_offsets_preserve_their_own_quotient_types() -> None:
    # Int64 offsets preserve Int64 on an uncast `offsets // 49`.
    src_i64 = """
    pid_flat = cutlass.Int64(cute.arch.block_idx()[0])
    offsets_base = pid_flat * _BLOCK_SIZE_0_1_2 + cutlass.Int32(cute.arch.thread_idx()[0]) * 8
    for vec_lane in cutlass.range_constexpr(8):
        offsets = offsets_base + cutlass.Int32(vec_lane)
        indices_1 = offsets // 49 % 2048
        tmp1 = (in1.iterator + indices_1).load()
        y = tmp1 + tmp1
    """
    out_i64 = _run_pass(src_i64)
    assert "cutlass.Int64(_straddle_q0" in out_i64
    assert "cutlass.Int64(_straddle_q1" in out_i64

    # Int32 offsets stay Int32 (never widened to Int64, preserving Int32 wrap).
    src_i32 = """
    offsets_base = cutlass.Int32(98)
    for vec_lane in cutlass.range_constexpr(8):
        offsets = offsets_base + cutlass.Int32(vec_lane)
        q = offsets // 49
        product = q * cutlass.Int32(1073741824)
        idx = product // cutlass.Int32(1073741824) + 2
        tmp = (in1.iterator + idx).load()
        y = tmp + tmp
    """
    out_i32 = _run_pass(src_i32)
    assert "cutlass.Int32(_straddle_q0" in out_i32
    assert "cutlass.Int64(" not in out_i32

    # A Python int outside Int32 range promotes via Numeric._from_python_value
    # to Int64, so `2147483648 - cutlass.Int32(2147483550)` is Int64 (not Int32).
    src_large_pyint = """
    offsets_base = 2147483648 - cutlass.Int32(2147483550)
    for vec_lane in cutlass.range_constexpr(8):
        offsets = offsets_base + cutlass.Int32(vec_lane)
        q = offsets // 49
        product = q * cutlass.Int32(1073741824)
        idx = product // cutlass.Int32(1073741824) + 2
        tmp = (in1.iterator + idx).load()
        y = tmp + tmp
    """
    out_large_pyint = _run_pass(src_large_pyint)
    assert "cutlass.Int64(_straddle_q0" in out_large_pyint
    assert "cutlass.Int64(_straddle_q1" in out_large_pyint

    # Arithmetic done entirely in Python stays a Python int (`98`), so meeting
    # `cutlass.Int32(vec_lane)` converts `98` to Int32 (not Int64).
    src_pure_pyint = """
    offsets_base = 2147483648 - 2147483550
    for vec_lane in cutlass.range_constexpr(8):
        offsets = offsets_base + cutlass.Int32(vec_lane)
        q = offsets // 49
        product = q * cutlass.Int32(1073741824)
        idx = product // cutlass.Int32(1073741824) + 2
        tmp = (in1.iterator + idx).load()
        y = tmp + tmp
    """
    out_pure_pyint = _run_pass(src_pure_pyint)
    assert "cutlass.Int32(_straddle_q0" in out_pure_pyint
    assert "cutlass.Int64(" not in out_pure_pyint


def test_none_launch_extents_do_not_crash() -> None:
    # Dynamic/persistent/cluster kernels have `LaunchExtents()` (threads=None,
    # blocks=None) and still assign `block_idx()[0]` / `thread_idx()[0]`.
    src = """
    pid_shared = cutlass.Int32(cute.arch.block_idx()[0])
    tid = cutlass.Int32(cute.arch.thread_idx()[0])
    offsets_base = pid_shared * _BLOCK_SIZE_0_1_2 + tid * 8
    for vec_lane in cutlass.range_constexpr(8):
        offsets = offsets_base + cutlass.Int32(vec_lane)
        indices_1 = offsets // 49 % 64
        tmp1 = (in1.iterator + cutlass.Int32(indices_1)).load()
    """
    expected = ast.unparse(ast.parse(textwrap.dedent(src)))
    actual = _run_pass(src, launch=LaunchExtents())
    assert actual == expected


@pytest.mark.parametrize(
    ("name", "src", "kwargs"),
    [
        (
            "multiple_of_vec_width",
            """
            pid_flat = cutlass.Int32(cute.arch.block_idx()[0])
            offsets_base = pid_flat * _BLOCK_SIZE_0_1_2 + cutlass.Int32(cute.arch.thread_idx()[0]) * 8
            for vec_lane in cutlass.range_constexpr(8):
                offsets = offsets_base + cutlass.Int32(vec_lane)
                indices_1 = offsets // 16 % 64
                tmp1 = (in1.iterator + cutlass.Int32(indices_1)).load()
            """,
            {},
        ),
        (
            "divisor_smaller_than_vec_width",
            """
            pid_flat = cutlass.Int32(cute.arch.block_idx()[0])
            offsets_base = pid_flat * _BLOCK_SIZE_0_1_2 + cutlass.Int32(cute.arch.thread_idx()[0]) * 8
            for vec_lane in cutlass.range_constexpr(8):
                offsets = offsets_base + cutlass.Int32(vec_lane)
                indices_1 = offsets // 5 % 64
                tmp1 = (in1.iterator + cutlass.Int32(indices_1)).load()
            """,
            {},
        ),
        (
            "nonzero_range_constexpr_start",
            """
            offsets_base = 0
            for vec_lane in cutlass.range_constexpr(8, 16):
                offsets = offsets_base + cutlass.Int32(vec_lane)
                indices_1 = offsets // 9 % 64
                tmp1 = (in1.iterator + cutlass.Int32(indices_1)).load()
            """,
            {},
        ),
        (
            "aliasing_in_loop_store",
            """
            pid_flat = cutlass.Int32(cute.arch.block_idx()[0])
            offsets_base = pid_flat * _BLOCK_SIZE_0_1_2 + cutlass.Int32(cute.arch.thread_idx()[0]) * 8
            for vec_lane in cutlass.range_constexpr(8):
                offsets = offsets_base + cutlass.Int32(vec_lane)
                indices_1 = offsets // 49 % 64
                tmp1 = (in1.iterator + cutlass.Int32(indices_1)).load()
                (out0.iterator + offsets).store(tmp1)
            """,
            {"disjoint": set()},
        ),
        (
            "unknown_call_in_loop",
            """
            pid_flat = cutlass.Int32(cute.arch.block_idx()[0])
            offsets_base = pid_flat * _BLOCK_SIZE_0_1_2 + cutlass.Int32(cute.arch.thread_idx()[0]) * 8
            for vec_lane in cutlass.range_constexpr(8):
                offsets = offsets_base + cutlass.Int32(vec_lane)
                indices_1 = offsets // 49 % 64
                cute.arch.sync_threads()
                tmp1 = (in1.iterator + cutlass.Int32(indices_1)).load()
            """,
            {},
        ),
        (
            "unbounded_blocks",
            """
            pid_flat = cutlass.Int32(cute.arch.block_idx()[0])
            offsets_base = pid_flat * _BLOCK_SIZE_0_1_2 + cutlass.Int32(cute.arch.thread_idx()[0]) * 8
            for vec_lane in cutlass.range_constexpr(8):
                offsets = offsets_base + cutlass.Int32(vec_lane)
                indices_1 = offsets // 49 % 64
                tmp1 = (in1.iterator + cutlass.Int32(indices_1)).load()
            """,
            {"launch": LaunchExtents(threads=(256, 1, 1), blocks=None)},
        ),
        (
            "int32_overflow_in_base",
            """
            pid_flat = cutlass.Int32(cute.arch.block_idx()[0])
            offsets_base = pid_flat * _BLOCK_SIZE_0_1_2 + cutlass.Int32(cute.arch.thread_idx()[0]) * 8
            for vec_lane in cutlass.range_constexpr(8):
                offsets = offsets_base + cutlass.Int32(vec_lane)
                indices_1 = offsets // 49 % 64
                tmp1 = (in1.iterator + cutlass.Int32(indices_1)).load()
            """,
            {"launch": LaunchExtents(threads=(256, 1, 1), blocks=(1 << 20, 1, 1))},
        ),
        (
            "arbitrary_extra_mask",
            """
            pid_flat = cutlass.Int32(cute.arch.block_idx()[0])
            offsets_base = pid_flat * _BLOCK_SIZE_0_1_2 + cutlass.Int32(cute.arch.thread_idx()[0]) * 8
            for vec_lane in cutlass.range_constexpr(8):
                offsets = offsets_base + cutlass.Int32(vec_lane)
                indices_1 = offsets // 49 % 64
                extra = indices_1 >= 3
                tmp1 = (in1.iterator + cutlass.Int32(indices_1)).load() if extra else cutlass.Float32(0)
            """,
            {},
        ),
        (
            "non_constant_fill_orelse",
            """
            pid_flat = cutlass.Int32(cute.arch.block_idx()[0])
            offsets_base = pid_flat * _BLOCK_SIZE_0_1_2 + cutlass.Int32(cute.arch.thread_idx()[0]) * 8
            for vec_lane in cutlass.range_constexpr(8):
                offsets = offsets_base + cutlass.Int32(vec_lane)
                indices_1 = offsets // 49 % 64
                mask = True
                tmp1 = (in1.iterator + cutlass.Int32(indices_1)).load() if mask else in0.iterator.load()
            """,
            {},
        ),
        (
            "target_read_after_loop",
            """
            pid_flat = cutlass.Int32(cute.arch.block_idx()[0])
            offsets_base = pid_flat * _BLOCK_SIZE_0_1_2 + cutlass.Int32(cute.arch.thread_idx()[0]) * 8
            for vec_lane in cutlass.range_constexpr(8):
                offsets = offsets_base + cutlass.Int32(vec_lane)
                indices_1 = offsets // 49 % 64
                tmp1 = (in1.iterator + cutlass.Int32(indices_1)).load()
            sink = tmp1
            """,
            {},
        ),
    ],
)
def test_refusals_leave_ast_unchanged(
    name: str, src: str, kwargs: dict[str, object]
) -> None:
    expected = ast.unparse(ast.parse(textwrap.dedent(src)))
    actual = _run_pass(src, **kwargs)  # type: ignore[arg-type]
    assert actual == expected, f"{name} unexpectedly modified AST"


@helion.kernel(
    backend="cute",
    static_shapes=True,
    autotune_effort="none",
    fp_contraction=False,
)
def _bcast_3d_kernel(
    a0: torch.Tensor,
    p1: torch.Tensor,
    p2: torch.Tensor,
    out0: torch.Tensor,
) -> None:
    for tz, ty, tx in hl.tile(a0.shape):
        x = a0[tz, ty, tx].to(torch.float32)
        out0[tz, ty, tx] = ((x - p1[ty]) * p2[ty]).to(torch.bfloat16)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _exp_rows(
    a: torch.Tensor, scale: torch.Tensor, shift: torch.Tensor, out: torch.Tensor
) -> None:
    for tz, ty, tx in hl.tile(a.shape):
        value = torch.exp(a[tz, ty, tx].to(torch.float32))
        out[tz, ty, tx] = (value * scale[ty] + shift[ty]).to(out.dtype)


# A flattened tile of 16 values a thread, in packets of 8.
_FLAT = {
    "block_sizes": [4, 16, 64],
    "num_threads": [1, 4, 64],
    "cute_vector_widths": [1, 1, 8],
    "flatten_loops": [True],
}


def test_paired_lanes_keep_the_hoist() -> None:
    """``cute_pair_lane_math``, on by default, numbers the lanes ``2 * pair`` and
    ``2 * pair + 1``: the hoist runs first, and the pair reads what it loaded.  The
    division by the row's length stays out of the lane loop, as with scalar lanes."""
    args = (
        torch.empty((128, 2048, 49), dtype=torch.bfloat16, device=_META),
        torch.empty((2048,), device=_META),
        torch.empty((2048,), device=_META),
        torch.empty((128, 2048, 49), dtype=torch.bfloat16, device=_META),
    )
    bound = cpu_bind(_exp_rows, args, capability=(10, 0))
    paired = bound.to_code(helion.Config(**_FLAT))
    scalar = bound.to_code(helion.Config(**_FLAT, cute_pair_lane_math=False))
    assert "= _cute_exp_f32x2_parts(" in paired
    assert "cute.math.exp(" in scalar
    for code in (paired, scalar):
        assert code.count("// cutlass.Uint32(49)") == 1
        assert code.index("_straddle_q0 =") < code.index("for vec_lane")
    # Each lane of a pair asks for itself whether it lies in the second row.
    pair = "vec_lane_0_1_2_pair"
    for lane in (f"2 * {pair})", f"(2 * {pair} + 1))"):
        assert f">= cutlass.Int32(49 - {lane}" in paired


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _shifted_rows(
    a: torch.Tensor, scale: torch.Tensor, shift: torch.Tensor, out: torch.Tensor
) -> None:
    for tz, ty, tx in hl.tile(a.shape):
        value = a[tz, ty, tx]
        out[tz, ty, tx] = (value + shift[ty]) * 2.0 + value * scale[ty]


def test_what_reads_a_hoisted_operand_stays_scalar() -> None:
    """``value + shift`` packed beside the last sum would change which of its two
    products that sum fuses, and so its last bits, and gains nothing.  It stayed scalar
    while each lane loaded ``shift`` itself."""
    args = (
        torch.empty((128, 2048, 49), device=_META),
        torch.empty((2048,), device=_META),
        torch.empty((2048,), device=_META),
        torch.empty((128, 2048, 49), device=_META),
    )
    bound = cpu_bind(_shifted_rows, args, capability=(10, 0))
    tile = {
        "block_sizes": [4, 16, 64],
        "num_threads": [1, 4, 64],
        "cute_vector_widths": [1, 1, 4],
        "flatten_loops": [True],
        "cute_proven_bounds": True,
    }
    paired, scalar = (
        bound.to_code(helion.Config(**tile, cute_pair_lane_math=on))
        for on in (True, False)
    )
    assert "_straddle_q0 =" in paired
    assert "_packed_f32x2(" not in paired
    assert paired.count("for vec_lane_0_1_2 in") == scalar.count(
        "for vec_lane_0_1_2 in"
    )


def test_a_hoisted_load_keeps_its_address_as_written() -> None:
    """Each offset moves the pointer by itself: the sum of two Int32 offsets that fit
    may wrap (``in1[1, y]`` of a tensor whose rows lie almost 2**31 elements apart)."""
    offsets = (
        "cutlass.Int32(1) * cutlass.Int32(in1.layout.stride[0])",
        "cutlass.Int32({}) * cutlass.Int32(in1.layout.stride[1])",
    )
    address = "in1.iterator + " + " + ".join(offsets)
    code = _run_pass(
        f"""
    offsets_base = cutlass.Int32(cute.arch.thread_idx()[0]) * 8
    vals = []
    for vec_lane in cutlass.range_constexpr(8):
        offsets = offsets_base + cutlass.Int32(vec_lane)
        row = cutlass.Int32(cutlass.Uint32(offsets) // cutlass.Uint32(49))
        tmp1 = ({address.format("row")}).load()
        vals.append(cutlass.BFloat16(tmp1).bitcast(cutlass.Uint16))
    _cute_store_u16_vec(out0.iterator + cutlass.Int32(offsets_base), vals)
    """,
        tensors={
            "in1": torch.empty((2, 2048), device=_META),
            "out0": torch.empty((2048, 49), dtype=torch.bfloat16, device=_META),
        },
        disjoint={frozenset(("in1", "out0"))},
    )
    # (the names end in a number: ``_straddle_row_0_5``)
    code = re.sub(r"(_straddle_row_[01])_\d+", r"\1", code)
    for row in ("_straddle_row_0", "_straddle_row_1"):
        assert f"({address.format(row)}).load()" in code


def test_codegen_e2e_vector_widths_and_policy_hints() -> None:
    a0 = torch.empty((128, 2048, 49), dtype=torch.bfloat16, device=_META)
    p1 = torch.empty((2048,), dtype=torch.float32, device=_META)
    p2 = torch.empty((2048,), dtype=torch.float32, device=_META)
    out0 = torch.empty((128, 2048, 49), dtype=torch.bfloat16, device=_META)
    bk = cpu_bind(_bcast_3d_kernel, (a0, p1, p2, out0))

    cfg_v8 = helion.Config(
        block_sizes=[4, 16, 64],
        num_threads=[1, 4, 64],
        cute_vector_widths=[1, 1, 8],
        cute_lane_layouts=["blocked", "blocked", "blocked"],
        flatten_loops=[True],
        cute_proven_bounds=True,
        cute_scalar_load_hints=True,
        load_eviction_policies=["first", "last", "last"],
    )
    code_v8 = bk.to_triton_code(cfg_v8)
    assert "_straddle_q0" in code_v8
    assert code_v8.count("// cutlass.Uint32(49)") == 1
    assert "_cute_scalar_policy_load(" in code_v8
    assert "_cute_element_policy_load_if(" in code_v8

    cfg_v16 = helion.Config(
        block_sizes=[4, 32, 32],
        num_threads=[1, 8, 32],
        cute_vector_widths=[1, 1, 16],
        cute_lane_layouts=["blocked", "blocked", "blocked"],
        flatten_loops=[True],
        cute_proven_bounds=True,
    )
    code_v16 = bk.to_triton_code(cfg_v16)
    assert "_straddle_q0" in code_v16
    assert code_v16.count("// cutlass.Uint32(49)") == 1
    assert "cutlass.Int32(34)" in code_v16


@pytest.mark.cuda
@skipIfNotCUDA()
def test_cuda_hoisted_straddling_broadcast_loads_bit_exact() -> None:
    # Covers Form B unconditional + policy hints, Form B masked partial tail,
    # Form A masked partial tail, and Form A fallback when inner dim < L * V.
    torch.manual_seed(0)
    cases = [
        (
            (32, 128, 49),
            helion.Config(
                block_sizes=[4, 16, 64],
                num_threads=[1, 4, 64],
                cute_vector_widths=[1, 1, 8],
                cute_lane_layouts=["blocked", "blocked", "blocked"],
                flatten_loops=[True],
                cute_proven_bounds=True,
                cute_scalar_load_hints=True,
                load_eviction_policies=["first", "last", "last"],
            ),
            True,
        ),
        (
            (16, 64, 49),
            helion.Config(
                block_sizes=[4, 16, 64],
                num_threads=[1, 4, 64],
                cute_vector_widths=[1, 1, 8],
                cute_lane_layouts=["blocked", "blocked", "blocked"],
                flatten_loops=[True],
                cute_proven_bounds=True,
            ),
            True,
        ),
        (
            (13, 37, 49),
            helion.Config(
                block_sizes=[4, 16, 64],
                num_threads=[1, 4, 64],
                cute_vector_widths=[1, 1, 8],
                cute_lane_layouts=["blocked", "blocked", "blocked"],
                flatten_loops=[True],
                cute_proven_bounds=False,
            ),
            False,
        ),
        (
            (7, 19, 9),
            helion.Config(
                block_sizes=[4, 16, 64],
                num_threads=[1, 4, 64],
                cute_vector_widths=[1, 1, 8],
                cute_lane_layouts=["blocked", "blocked", "blocked"],
                flatten_loops=[True],
                cute_proven_bounds=False,
            ),
            False,
        ),
    ]
    for shape, cfg, expect_form_b in cases:
        a0 = torch.randn(shape, dtype=torch.bfloat16, device=DEVICE)
        p1 = torch.randn(shape[1], dtype=torch.float32, device=DEVICE)
        p2 = torch.randn(shape[1], dtype=torch.float32, device=DEVICE)
        out = torch.empty_like(a0)
        expected = ((a0.float() - p1[None, :, None]) * p2[None, :, None]).to(
            torch.bfloat16
        )

        bound = _bcast_3d_kernel._bind_isolated((a0, p1, p2, out))
        code = bound.to_code(cfg)
        assert "_straddle_q0" in code
        if expect_form_b:
            assert "49 - (lane_0_1_2 * 8 + vec_lane_0_1_2)" in code
        bound.compile_config(cfg)(a0, p1, p2, out)

        assert torch.equal(out.view(torch.uint16), expected.view(torch.uint16))


def test_hoists_pure_broadcast_expr_chain_and_drops_dead_selects() -> None:
    src = """
    pid_flat = cutlass.Int32(cute.arch.block_idx()[0])
    offsets_base = pid_flat * _BLOCK_SIZE_0_1_2 + cutlass.Int32(cute.arch.thread_idx()[0]) * 16
    eps = 0.001
    for lane in cutlass.range_constexpr(2):
        lane_base = offsets_base + cutlass.Int32(lane) * 8
        _tile_store_vals = []
        for vec_lane in cutlass.range_constexpr(8):
            offsets = lane_base + cutlass.Int32(vec_lane)
            indices_1 = cutlass.Int32(cutlass.Uint32(cutlass.Int32(cutlass.Uint32(offsets) // cutlass.Uint32(49))) % cutlass.Uint32(2048))
            mask = True
            load_x = (in0.iterator + cutlass.Int32(offsets)).load()
            v_x = cutlass.Float32(load_x)
            load_1 = (in1.iterator + cutlass.Int32(indices_1) * cutlass.Int32(in1.layout.stride[0])).load() if mask else cutlass.BFloat16(0)
            v_1 = cutlass.Float32(load_1)
            load_2 = (in2.iterator + cutlass.Int32(indices_1) * cutlass.Int32(in2.layout.stride[0])).load() if mask else cutlass.BFloat16(0)
            v_2 = cutlass.Float32(load_2)
            v_var = v_2 + eps
            v_inv = cute.math.rsqrt(v_var)
            v_out = (v_x - v_1) * v_inv
            _tile_store_vals.append(cutlass.BFloat16(v_out).bitcast(cutlass.Uint16))
        _cute_store_u16_vec(out0.iterator + cutlass.Int32(lane_base), _tile_store_vals)
    """
    tensors = {
        "in0": torch.empty((128, 2048, 49), dtype=torch.bfloat16, device=_META),
        "in1": torch.empty((2048,), dtype=torch.bfloat16, device=_META),
        "in2": torch.empty((2048,), dtype=torch.bfloat16, device=_META),
        "out0": torch.empty((128, 2048, 49), dtype=torch.bfloat16, device=_META),
    }
    disjoint = {
        frozenset(("in0", "out0")),
        frozenset(("in1", "out0")),
        frozenset(("in2", "out0")),
    }
    out = _run_pass(src, tensors=tensors, disjoint=disjoint)
    loop_pos = out.index("for lane in cutlass.range_constexpr(2):")
    # Both rsqrt evaluations sit ahead of the outer lane loop, never inside it.
    assert out.count("cute.math.rsqrt") == 2
    assert out.rindex("cute.math.rsqrt") < loop_pos
    loop_body = out[loop_pos:]
    # Intermediate values that only fed hoisted expressions drop their selects.
    assert "load_1 =" not in loop_body
    assert "load_2 =" not in loop_body
    assert "v_2 =" not in loop_body
    assert "v_var =" not in loop_body
    # Boundary values consumed by non-hoisted arithmetic keep their selects.
    assert "v_1 = _hoist_v_1_1" in loop_body
    assert "v_inv = _hoist_v_inv_1" in loop_body

    # Rounded multiply (`fp_contraction=False`), float `/`, and `.bitcast(...)`
    # also hoist cleanly out of the vector loop.
    src_special = """
    pid_flat = cutlass.Int32(cute.arch.block_idx()[0])
    offsets_base = pid_flat * _BLOCK_SIZE_0_1_2 + cutlass.Int32(cute.arch.thread_idx()[0]) * 8
    for vec_lane in cutlass.range_constexpr(8):
        offsets = offsets_base + cutlass.Int32(vec_lane)
        indices_1 = offsets // 49 % 2048
        mask = True
        load_x = (in0.iterator + cutlass.Int32(offsets)).load()
        a = (in1.iterator + cutlass.Int32(indices_1)).load() if mask else cutlass.BFloat16(0)
        b = (in2.iterator + cutlass.Int32(indices_1)).load() if mask else cutlass.BFloat16(0)
        af = cutlass.Float32(a)
        bf = cutlass.Float32(b)
        prod = _cute_inline_asm_elementwise((af, bf), asm='mul.rn.f32 $0, $1, $2;', constraints='=f,f,f', dtype=cutlass.Float32, is_pure=True)
        inv = 1.0 / prod
        bits = inv.bitcast(cutlass.Uint32)
        out_v = cutlass.Float32(load_x) + bits.bitcast(cutlass.Float32)
        (out0.iterator + cutlass.Int32(offsets)).store(cutlass.BFloat16(out_v))
    """
    out_sp = _run_pass(src_special, tensors=tensors, disjoint=disjoint)
    sp_loop_pos = out_sp.index("for vec_lane in cutlass.range_constexpr(8):")
    assert out_sp.count("_cute_inline_asm_elementwise") == 2
    assert out_sp.rindex("_cute_inline_asm_elementwise") < sp_loop_pos
    assert out_sp.count("1.0 /") == 2
    assert out_sp.rindex("1.0 /") < sp_loop_pos
    assert "_hoist_bits_0" in out_sp[:sp_loop_pos]
    assert "prod =" not in out_sp[sp_loop_pos:]
    assert "inv =" not in out_sp[sp_loop_pos:]
    assert "bits = _hoist_bits_1" in out_sp[sp_loop_pos:]


def test_broadcast_expr_hoist_refusals() -> None:
    tensors = {
        "in0": torch.empty((128, 2048, 49), dtype=torch.bfloat16, device=_META),
        "in1": torch.empty((2048,), dtype=torch.float32, device=_META),
        "in2": torch.empty((2048,), dtype=torch.float32, device=_META),
        "in_i": torch.empty((2048,), dtype=torch.int32, device=_META),
        "out0": torch.empty((128, 2048, 49), dtype=torch.bfloat16, device=_META),
    }
    disjoint = {
        frozenset(("in0", "out0")),
        frozenset(("in1", "out0")),
        frozenset(("in2", "out0")),
        frozenset(("in_i", "out0")),
    }
    # 1. Integer division by a hoisted value must not hoist (zero fill traps).
    src_div = """
    pid_flat = cutlass.Int32(cute.arch.block_idx()[0])
    offsets_base = pid_flat * _BLOCK_SIZE_0_1_2 + cutlass.Int32(cute.arch.thread_idx()[0]) * 8
    for vec_lane in cutlass.range_constexpr(8):
        offsets = offsets_base + cutlass.Int32(vec_lane)
        indices_1 = offsets // 49 % 2048
        mask = True
        d_val = (in_i.iterator + cutlass.Int32(indices_1)).load() if mask else cutlass.Int32(0)
        q = cutlass.Int32(100) // d_val
        (out0.iterator + offsets).store(cutlass.BFloat16(q))
    """
    out_div = _run_pass(src_div, tensors=tensors, disjoint=disjoint)
    assert "_hoist_q_" not in out_div
    assert "q = cutlass.Int32(100) // d_val" in out_div

    # 2. Tail-masked ("lt") broadcast loads must not propagate into hoisted math.
    src_lt = """
    pid_flat = cutlass.Int32(cute.arch.block_idx()[0])
    offsets_base = pid_flat * _BLOCK_SIZE_0_1_2 + cutlass.Int32(cute.arch.thread_idx()[0]) * 8
    for vec_lane in cutlass.range_constexpr(8):
        offsets = offsets_base + cutlass.Int32(vec_lane)
        indices_1 = offsets // 49 % 2048
        mask = offsets < 100000
        tmp1 = (in1.iterator + cutlass.Int32(indices_1)).load() if mask else cutlass.Float32(0)
        v_1 = tmp1 + 1.0
        if mask:
            (out0.iterator + offsets).store(cutlass.BFloat16(v_1))
    """
    out_lt = _run_pass(src_lt, tensors=tensors, disjoint=disjoint)
    assert "_hoist_tmp1_0" in out_lt
    assert "_hoist_v_1_" not in out_lt
    assert "v_1 = tmp1 + 1.0" in out_lt

    # 3. Mixed base divisors (49 and 97) must not combine into one hoisted expr.
    src_mixed = """
    pid_flat = cutlass.Int32(cute.arch.block_idx()[0])
    offsets_base = pid_flat * _BLOCK_SIZE_0_1_2 + cutlass.Int32(cute.arch.thread_idx()[0]) * 8
    for vec_lane in cutlass.range_constexpr(8):
        offsets = offsets_base + cutlass.Int32(vec_lane)
        i1 = offsets // 49 % 2048
        i2 = offsets // 97 % 2048
        mask = True
        a = (in1.iterator + cutlass.Int32(i1)).load() if mask else cutlass.Float32(0)
        b = (in2.iterator + cutlass.Int32(i2)).load() if mask else cutlass.Float32(0)
        s = a + b
        (out0.iterator + offsets).store(cutlass.BFloat16(s))
    """
    out_mixed = _run_pass(src_mixed, tensors=tensors, disjoint=disjoint)
    assert "_hoist_a_0" in out_mixed
    assert "_hoist_b_0" in out_mixed
    assert "_hoist_s_" not in out_mixed

    # 4. Dead broadcast expression with no live consumer is not hoisted.
    src_dead = """
    pid_flat = cutlass.Int32(cute.arch.block_idx()[0])
    offsets_base = pid_flat * _BLOCK_SIZE_0_1_2 + cutlass.Int32(cute.arch.thread_idx()[0]) * 8
    for vec_lane in cutlass.range_constexpr(8):
        offsets = offsets_base + cutlass.Int32(vec_lane)
        i1 = offsets // 49 % 2048
        mask = True
        a = (in1.iterator + cutlass.Int32(i1)).load() if mask else cutlass.Float32(0)
        dead = cute.math.rsqrt(a)
        (out0.iterator + offsets).store(cutlass.BFloat16(a))
    """
    out_dead = _run_pass(src_dead, tensors=tensors, disjoint=disjoint)
    assert "_hoist_dead_" not in out_dead


@helion.kernel(
    backend="cute",
    static_shapes=True,
    autotune_effort="none",
    fp_contraction=False,
    ignore_warnings=[helion.exc.FastMathUnused],
)
def _bn_infer_3d_kernel(
    a0: torch.Tensor,
    mean: torch.Tensor,
    var: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    out0: torch.Tensor,
) -> None:
    for tz, ty, tx in hl.tile(a0.shape):
        x = a0[tz, ty, tx].to(torch.float32)
        m = mean[ty].to(torch.float32)
        v = var[ty].to(torch.float32)
        w = weight[ty].to(torch.float32)
        b = bias[ty].to(torch.float32)
        inv = torch.rsqrt(v + 0.001)
        y = (x - m) * inv * w + b
        out0[tz, ty, tx] = torch.relu(y).to(torch.bfloat16)


def test_codegen_e2e_bn_infer_hoists_rsqrt_out_of_vector_loop() -> None:
    # Distinct CPU tensors give real disjoint storage so Form B hoists above
    # the outer `lane_0_1_2` loop even when all parameters share bfloat16;
    # 4 * 256 * 196 = 49 * 4096 keeps `cute_proven_bounds=True` unmasked.
    a0 = torch.empty((4, 256, 196), dtype=torch.bfloat16)
    mean = torch.empty((256,), dtype=torch.bfloat16)
    var = torch.empty((256,), dtype=torch.bfloat16)
    weight = torch.empty((256,), dtype=torch.bfloat16)
    bias = torch.empty((256,), dtype=torch.bfloat16)
    out0 = torch.empty_like(a0)
    bk = cpu_bind(_bn_infer_3d_kernel, (a0, mean, var, weight, bias, out0))
    cfg = helion.Config(
        block_sizes=[1, 32, 128],
        num_threads=[1, 1, 256],
        cute_vector_widths=[1, 1, 8],
        cute_lane_layouts=["blocked", "blocked", "blocked"],
        flatten_loops=[True],
        cute_proven_bounds=True,
    )
    code = bk.to_triton_code(cfg)
    assert "_straddle_q0" in code
    loop_pos = code.rindex("for lane_0_1_2 in cutlass.range_constexpr(2):")
    assert code.count("cute.math.rsqrt") == 2
    assert code.rindex("cute.math.rsqrt") < loop_pos


@pytest.mark.cuda
@skipIfNotCUDA()
def test_cuda_hoisted_broadcast_expr_chain_bit_exact() -> None:
    torch.manual_seed(0)
    cases = [
        (
            (32, 128, 49),
            helion.Config(
                block_sizes=[4, 16, 64],
                num_threads=[1, 4, 64],
                cute_vector_widths=[1, 1, 8],
                cute_lane_layouts=["blocked", "blocked", "blocked"],
                flatten_loops=[True],
                cute_proven_bounds=True,
            ),
            True,
        ),
        (
            (13, 37, 49),
            helion.Config(
                block_sizes=[4, 16, 64],
                num_threads=[1, 4, 64],
                cute_vector_widths=[1, 1, 8],
                cute_lane_layouts=["blocked", "blocked", "blocked"],
                flatten_loops=[True],
                cute_proven_bounds=False,
            ),
            False,
        ),
    ]
    for shape, cfg, expect_hoisted_rsqrt in cases:
        a0 = torch.randn(shape, dtype=torch.bfloat16, device=DEVICE)
        mean = torch.randn(shape[1], dtype=torch.bfloat16, device=DEVICE)
        var = torch.rand(shape[1], dtype=torch.bfloat16, device=DEVICE) + 0.1
        weight = torch.randn(shape[1], dtype=torch.bfloat16, device=DEVICE)
        bias = torch.randn(shape[1], dtype=torch.bfloat16, device=DEVICE)
        out = torch.empty_like(a0)
        expected = torch.relu(
            (a0.float() - mean.float()[None, :, None])
            * torch.rsqrt(var.float() + 0.001)[None, :, None]
            * weight.float()[None, :, None]
            + bias.float()[None, :, None]
        ).to(torch.bfloat16)

        bound = _bn_infer_3d_kernel._bind_isolated((a0, mean, var, weight, bias, out))
        code = bound.to_code(cfg)
        assert "_straddle_q0" in code
        if expect_hoisted_rsqrt:
            assert code.count("cute.math.rsqrt") == 2
        else:
            # 8 lanes do not divide 13 * 37 * 49 elements.  Whole packets take both
            # values of the rsqrt ahead of their loop.  The last elements have masked
            # ("lt") loads, which keep it inside.
            assert "_hoist_" in code
            packets, last = code.split("        else:\n")
            assert packets.count("cute.math.rsqrt") == 2
            assert last.count("cute.math.rsqrt") == 1
        bound.compile_config(cfg)(a0, mean, var, weight, bias, out)
        # Compare bitwise against the same CuTe kernel without loop flattening
        # (same CuTe rsqrt/fma rounding, no broadcast hoisting) as well as close
        # against eager PyTorch.
        ref_cfg = helion.Config(
            block_sizes=[1, 16, 64],
            num_threads=[1, 4, 64],
            cute_vector_widths=[1, 1, 1],
            cute_lane_layouts=["blocked", "blocked", "blocked"],
            flatten_loops=[False],
        )
        ref_code = bound.to_code(ref_cfg)
        assert "_straddle_q0" not in ref_code
        ref_out = torch.empty_like(a0)
        bound.compile_config(ref_cfg)(a0, mean, var, weight, bias, ref_out)
        assert torch.equal(out.view(torch.uint16), ref_out.view(torch.uint16))
        torch.testing.assert_close(out, expected, atol=1e-2, rtol=1e-2)
