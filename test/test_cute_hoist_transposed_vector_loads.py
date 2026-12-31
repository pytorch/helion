from __future__ import annotations

import ast
from dataclasses import dataclass
import math
import operator
from types import SimpleNamespace

import pytest
import torch

import helion
from helion._compiler.cute.hoist_transposed_vector_loads import (
    hoist_transposed_vector_loads,
)
from helion._testing import DEVICE
from helion._testing import code_and_output
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import cpu_target
import helion.language as hl

pytestmark = pytest.mark.cpu_only


@helion.kernel(backend="cute", static_shapes=True)
def _transpose_3d(x: torch.Tensor, out: torch.Tensor) -> None:
    for z, y, w in hl.tile(out.shape):
        out[z, y, w] = x[z, y, w]


@helion.kernel(backend="cute", static_shapes=True)
def _transpose_4d(x: torch.Tensor, out: torch.Tensor) -> None:
    for a, b, c, d in hl.tile(out.shape):
        out[a, b, c, d] = x[a, b, c, d]


@helion.kernel(backend="cute", static_shapes=True)
def _transpose_3d_silu(x: torch.Tensor, out: torch.Tensor) -> None:
    for z, y, w in hl.tile(out.shape):
        v = x[z, y, w].to(torch.float32)
        out[z, y, w] = (v * torch.sigmoid(v)).to(torch.bfloat16)


@helion.kernel(backend="cute", static_shapes=True)
def _transpose_3d_scaled(
    x: torch.Tensor, scale: torch.Tensor, out: torch.Tensor
) -> None:
    for z, y, w in hl.tile(out.shape):
        weight = y.index.to(torch.float32) * scale[0]
        out[z, y, w] = x[z, y, w] * weight[None, :, None]


@helion.kernel(backend="cute", static_shapes=True)
def _transpose_3d_shifted(x: torch.Tensor, out: torch.Tensor) -> None:
    for z, y, w in hl.tile(out.shape):
        out[z, y, w] = x[z, y.index + 1, w]


@helion.kernel(backend="cute", static_shapes=True)
def _transpose_3d_masked(x: torch.Tensor, m: torch.Tensor, out: torch.Tensor) -> None:
    for z, y, w in hl.tile(out.shape):
        out[z, y, w] = hl.load(x, [z, y, w], extra_mask=m[z, y, w] > 0)


@helion.kernel(backend="cute", static_shapes=True)
def _transpose_3d_inplace(x: torch.Tensor) -> None:
    for z, y, w in hl.tile(x.shape):
        x[z, y, w] = x[z, y, w]


def _render_sm100(kernel: object, args: tuple[torch.Tensor, ...], cfg: dict) -> str:
    with cpu_target():
        bound = cpu_bind(kernel, args)
        return bound.to_triton_code(helion.Config.from_dict(cfg))


def _make_3d_transpose_tensors(
    B: int, M: int, N: int, dtype: torch.dtype = torch.bfloat16, device: str = "cpu"
) -> tuple[torch.Tensor, torch.Tensor]:
    raw = torch.empty(B, N, M, dtype=dtype, device=device)
    x = raw.transpose(1, 2)  # shape [B, M, N], strides (N*M, 1, M)
    out = torch.empty(B, M, N, dtype=dtype, device=device)
    return x, out


@pytest.mark.parametrize(
    "launch",
    [{}, {"pid_type": "persistent_interleaved"}, {"l2_groupings": [4]}],
    ids=["flat", "persistent", "grouped"],
)
def test_3d_masked_uniform_guard_hoists_unmasked_32b_loads(launch: dict) -> None:
    x, out = _make_3d_transpose_tensors(16, 64, 196)
    cfg = {
        "block_sizes": [1, 32, 64],
        "num_threads": [1, 2, 16],
        "cute_vector_widths": [1, 16, 4],
        "loop_orders": [[0, 1, 2]],
        **launch,
    }
    code = _render_sm100(_transpose_3d, (x, out), cfg)
    assert "_reg2d_vec" in code
    assert "ir.VectorType.get([16], cutlass.Uint16.mlir_type)" in code
    assert "_cute_store_u16_vec(" in code
    assert "_cute_load_v32b_if" not in code
    assert (
        "if cutlass.Int32(cute.arch.thread_idx()[1]) < 16 and lane_base_2 < 196:"
        in code
    )


def test_3d_unmasked_exact_divisors_hoists_32b_loads() -> None:
    x, out = _make_3d_transpose_tensors(16, 64, 128)
    cfg = {
        "block_sizes": [1, 32, 64],
        "num_threads": [1, 2, 16],
        "cute_vector_widths": [1, 16, 4],
        "loop_orders": [[0, 1, 2]],
    }
    code = _render_sm100(_transpose_3d, (x, out), cfg)
    assert "_reg2d_vec" in code
    assert "ir.VectorType.get([16], cutlass.Uint16.mlir_type)" in code
    assert "_cute_store_u16_vec(" in code


def test_4d_transpose_hoists_32b_loads() -> None:
    raw = torch.empty(16, 64, 32, 16, dtype=torch.bfloat16)
    x = raw.permute(0, 3, 2, 1)  # shape [16, 16, 32, 64], stride[1] == 1
    out = torch.empty(16, 16, 32, 64, dtype=torch.bfloat16)
    cfg = {
        "block_sizes": [1, 16, 1, 64],
        "num_threads": [1, 1, 1, 16],
        "cute_vector_widths": [1, 16, 1, 4],
        "loop_orders": [[0, 2, 1, 3]],
    }
    code = _render_sm100(_transpose_4d, (x, out), cfg)
    assert "_reg2d_vec" in code
    assert "ir.VectorType.get([16], cutlass.Uint16.mlir_type)" in code
    assert "_cute_store_u16_vec(" in code


def test_predicated_packet_non_multiple_store_dim() -> None:
    # Store dim 98 is not divisible by V_B=4, so the uniform guard declines and
    # the pass falls back to predicated _cute_load_v32b_if loads.
    x, out = _make_3d_transpose_tensors(4, 64, 98)
    cfg = {
        "block_sizes": [1, 32, 64],
        "num_threads": [1, 2, 16],
        "cute_vector_widths": [1, 16, 4],
        "loop_orders": [[0, 1, 2]],
    }
    code = _render_sm100(_transpose_3d, (x, out), cfg)
    assert "_reg2d_vec" in code
    assert "_cute_load_v32b_if(" in code
    assert (
        "if cutlass.Int32(cute.arch.thread_idx()[1]) < 16 and lane_base_2 < 98:"
        not in code
    )


def test_a_axis_masked_hoist_rewrites_load_bound() -> None:
    # Load dim 48 is divisible by V_A=16 but not by block_size=32, so the load
    # is masked along A (indices_1 < 48) and rewrites cleanly to lane_base_1 < 48.
    x, out = _make_3d_transpose_tensors(4, 48, 128)
    cfg = {
        "block_sizes": [1, 32, 64],
        "num_threads": [1, 2, 16],
        "cute_vector_widths": [1, 16, 4],
        "loop_orders": [[0, 1, 2]],
    }
    code = _render_sm100(_transpose_3d, (x, out), cfg)
    assert "_reg2d_vec" in code
    assert "_cute_load_v32b_if(" in code
    assert "lane_base_1 < 48" in code


def test_silu_fused_inside_2d_register_transpose() -> None:
    x, out = _make_3d_transpose_tensors(8, 64, 196)
    cfg = {
        "block_sizes": [1, 32, 64],
        "num_threads": [1, 2, 16],
        "cute_vector_widths": [1, 16, 4],
        "loop_orders": [[0, 1, 2]],
    }
    code = _render_sm100(_transpose_3d_silu, (x, out), cfg)
    assert "_reg2d_vec" in code
    assert "ir.VectorType.get([16], cutlass.Uint16.mlir_type)" in code
    assert "_cute_store_u16_vec(" in code


def test_l2_eviction_policy_preserved_on_hoisted_loads() -> None:
    x, out = _make_3d_transpose_tensors(8, 64, 128)
    cfg = {
        "block_sizes": [1, 32, 64],
        "num_threads": [1, 4, 16],
        "cute_vector_widths": [1, 8, 4],
        "loop_orders": [[0, 1, 2]],
        "load_eviction_policies": ["l2_last"],
    }
    code = _render_sm100(_transpose_3d, (x, out), cfg)
    assert "_reg2d_vec" in code
    assert "_cute_load_l2_evict_last(" in code


def test_a_store_in_two_packets_keeps_the_hoist() -> None:
    # The policy stores the 16 values of a lane as vals[0:8] and vals[8:16].
    x, out = _make_3d_transpose_tensors(8, 64, 64)
    cfg = {
        "block_sizes": [1, 16, 64],
        "num_threads": [1, 2, 4],
        "cute_vector_widths": [1, 8, 16],
        "loop_orders": [[0, 1, 2]],
        "cute_store_policy": "streaming",
    }
    code = _render_sm100(_transpose_3d, (x, out), cfg)
    stores = [
        line for line in code.splitlines() if "_cute_store_u16x8_streaming(" in line
    ]
    assert [line.rpartition("[")[2] for line in stores] == ["0:8])", "8:16])"]
    assert "_reg2d_vec" in code


def test_32b_wide_packet_l2_hint_preserved() -> None:
    x, out = _make_3d_transpose_tensors(8, 64, 128)
    cfg = {
        "block_sizes": [1, 32, 64],
        "num_threads": [1, 2, 16],
        "cute_vector_widths": [1, 16, 4],
        "loop_orders": [[0, 1, 2]],
        "load_eviction_policies": ["l2_last"],
        "cute_wide_packet_hints": True,
    }
    code = _render_sm100(_transpose_3d, (x, out), cfg)
    assert "_reg2d_vec" in code
    assert "_cute_load_l2_evict_last_32b(" in code


def test_fp32_scalar_policy_load_preserves_l1_hint() -> None:
    x, out = _make_3d_transpose_tensors(4, 32, 64, dtype=torch.float32)
    cfg = {
        "block_sizes": [1, 16, 32],
        "num_threads": [1, 4, 8],
        "cute_vector_widths": [1, 4, 4],
        "loop_orders": [[0, 1, 2]],
        "load_eviction_policies": ["first"],
    }
    code = _render_sm100(_transpose_3d, (x, out), cfg)
    assert "_reg2d_vec" in code
    assert 'level1_eviction_priority="evict_first"' in code or (
        "level1_eviction_priority='evict_first'" in code
    )


def test_a_product_with_a_hinted_load_keeps_the_hoist() -> None:
    """The factor of a column is computed between the two loops, from a load with a cache
    policy, and stays there."""
    x, out = _make_3d_transpose_tensors(8, 64, 64)
    cfg = {
        "block_sizes": [1, 16, 64],
        "num_threads": [1, 2, 4],
        "cute_vector_widths": [1, 8, 16],
        "loop_orders": [[0, 1, 2]],
        "load_eviction_policies": ["first", "first"],
    }
    code = _render_sm100(_transpose_3d_scaled, (x, torch.empty(1), out), cfg)
    assert "_cute_scalar_policy_load(scale.iterator" in code
    assert "_reg2d_vec" in code


def test_unaligned_shift_declines_hoist() -> None:
    # Extent and stride 80 are multiples of V_A=16 so ONLY the +1 shift blocks
    # packet alignment (y.index + 1 <= 64 stays in bounds).
    raw = torch.empty(4, 128, 80, dtype=torch.bfloat16)
    x = raw.transpose(1, 2)  # shape [4, 80, 128], stride[1] == 1, stride[2] == 80
    out = torch.empty(4, 64, 128, dtype=torch.bfloat16)
    cfg = {
        "block_sizes": [1, 32, 64],
        "num_threads": [1, 2, 16],
        "cute_vector_widths": [1, 16, 4],
        "loop_orders": [[0, 1, 2]],
    }
    code = _render_sm100(_transpose_3d_shifted, (x, out), cfg)
    assert "_reg2d_vec" not in code


def test_non_multiple_load_dim_declines_hoist() -> None:
    x, out = _make_3d_transpose_tensors(4, 50, 128)
    cfg = {
        "block_sizes": [1, 32, 64],
        "num_threads": [1, 2, 16],
        "cute_vector_widths": [1, 16, 4],
        "loop_orders": [[0, 1, 2]],
    }
    code = _render_sm100(_transpose_3d, (x, out), cfg)
    assert "_reg2d_vec" not in code


def test_inplace_aliasing_declines_hoist() -> None:
    raw = torch.empty(4, 128, 64, dtype=torch.bfloat16)
    x = raw.transpose(1, 2)
    cfg = {
        "block_sizes": [1, 32, 64],
        "num_threads": [1, 2, 16],
        "cute_vector_widths": [1, 16, 4],
        "loop_orders": [[0, 1, 2]],
    }
    code = _render_sm100(_transpose_3d_inplace, (x,), cfg)
    assert "_reg2d_vec" not in code


def test_non_uniform_extra_mask_declines_unsafe_unmasked_hoist() -> None:
    x, out = _make_3d_transpose_tensors(4, 64, 128)
    m = torch.ones(4, 64, 128, dtype=torch.bfloat16)
    cfg = {
        "block_sizes": [1, 32, 64],
        "num_threads": [1, 2, 16],
        "cute_vector_widths": [1, 16, 4],
        "loop_orders": [[0, 1, 2]],
    }
    code = _render_sm100(_transpose_3d_masked, (x, m, out), cfg)
    assert "_reg2d_vec" not in code


_LOOPS = """
base_a = 0
base_b = 0
for va in cutlass.range_constexpr(4):
    ia = base_a + cutlass.Int32(va)
    for vb in cutlass.range_constexpr(2):
        ib = base_b + cutlass.Int32(vb)
        v = (x.iterator + cutlass.Int32(ia) * cutlass.Int32(x.layout.stride[0]) + cutlass.Int32(ib) * cutlass.Int32(x.layout.stride[1])).load()
        out.iterator.store(v)
"""


def _run_pass(src: str, target: type[ast.expr_context] = ast.Store) -> str:
    """``src`` behind the pass, with ``target`` as the context of what it assigns to."""
    x = torch.empty(16, 8, dtype=torch.float32).t()  # shape (8, 16), strides (1, 8)
    out = torch.empty(8, 16, dtype=torch.float32)
    whole = torch.empty(128, dtype=torch.int32)
    body = ast.parse(src).body
    for node in ast.walk(ast.Module(body=body, type_ignores=[])):
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            node.targets[0].ctx = target()
    idx = 0

    def new_var(prefix: str) -> str:
        nonlocal idx
        idx += 1
        return f"{prefix}_{idx}"

    rewritten = hoist_transposed_vector_loads(
        body,
        tensors={"x": x, "out": out, "whole": whole},
        base_aligned=lambda _t, _n: True,
        proven_disjoint_tensor_pairs=[frozenset({"x", "out"})],
        proven_tensor_stride_values={("x", 0): 1, ("x", 1): 8},
        constexpr_values={},
        packet_policies={"x": None, "out": None},
        max_packet_bytes=16,
        wide_packets=False,
        integer_names=(),
        float_names=(),
        rename_groups={},
        new_var=new_var,
    )
    return ast.unparse(
        ast.fix_missing_locations(ast.Module(body=rewritten, type_ignores=[]))
    )


def test_pass_level_soundness_controls_and_refusals() -> None:
    # Positive control: clean aligned loop hoists.
    assert "_reg2d_vec" in _run_pass(_LOOPS)

    # 1) Control flow overwrites base_a with unaligned offset 1 -> declines.
    src_cf = """
base_a = 0
if flag:
    base_a = 1
base_b = 0
for va in cutlass.range_constexpr(4):
    ia = base_a + cutlass.Int32(va)
    for vb in cutlass.range_constexpr(2):
        ib = base_b + cutlass.Int32(vb)
        v = (x.iterator + cutlass.Int32(ia) * cutlass.Int32(x.layout.stride[0]) + cutlass.Int32(ib) * cutlass.Int32(x.layout.stride[1])).load()
        out.iterator.store(v)
"""
    assert "_reg2d_vec" not in _run_pass(src_cf)

    # 2) base_a mutated inside outer_loop -> declines.
    src_mut_a = """
base_a = 0
base_b = 0
for va in cutlass.range_constexpr(4):
    ia = base_a + cutlass.Int32(va)
    for vb in cutlass.range_constexpr(2):
        ib = base_b + cutlass.Int32(vb)
        v = (x.iterator + cutlass.Int32(ia) * cutlass.Int32(x.layout.stride[0]) + cutlass.Int32(ib) * cutlass.Int32(x.layout.stride[1])).load()
        out.iterator.store(v)
    base_a += 1
"""
    assert "_reg2d_vec" not in _run_pass(src_mut_a)

    # 3) Setup inside range(1) reads a prefix def inside outer_loop -> declines
    #    (while moving pref outside outer_loop hoists as positive control).
    src_setup_ok = """
base_a = 0
pref = 0
for va in cutlass.range_constexpr(4):
    ia = base_a + cutlass.Int32(va)
    for lane_b in range(1):
        base_b = pref + cutlass.Int32(lane_b) * 2
        for vb in cutlass.range_constexpr(2):
            ib = base_b + cutlass.Int32(vb)
            v = (x.iterator + cutlass.Int32(ia) * cutlass.Int32(x.layout.stride[0]) + cutlass.Int32(ib) * cutlass.Int32(x.layout.stride[1])).load()
            out.iterator.store(v)
"""
    assert "_reg2d_vec" in _run_pass(src_setup_ok)

    src_setup_bad = """
base_a = 0
for va in cutlass.range_constexpr(4):
    ia = base_a + cutlass.Int32(va)
    pref = 0
    for lane_b in range(1):
        base_b = pref + cutlass.Int32(lane_b) * 2
        for vb in cutlass.range_constexpr(2):
            ib = base_b + cutlass.Int32(vb)
            v = (x.iterator + cutlass.Int32(ia) * cutlass.Int32(x.layout.stride[0]) + cutlass.Int32(ib) * cutlass.Int32(x.layout.stride[1])).load()
            out.iterator.store(v)
"""
    assert "_reg2d_vec" not in _run_pass(src_setup_bad)

    # 4) Inner body transitive dep on skipped A-dependent temp -> declines.
    src_trans = """
base_a = 0
base_b = 0
for va in cutlass.range_constexpr(4):
    ia = base_a + cutlass.Int32(va)
    for vb in cutlass.range_constexpr(2):
        ib = base_b + cutlass.Int32(vb)
        t = ia * 2
        q = t + 0
        v = (x.iterator + cutlass.Int32(ia) * cutlass.Int32(x.layout.stride[0]) + cutlass.Int32(ib) * cutlass.Int32(x.layout.stride[1])).load() if q > 0 else cutlass.Float32(0.0)
        out.iterator.store(v)
"""
    assert "_reg2d_vec" not in _run_pass(src_trans)

    # 5) Lane-varying bound t = 4 * ib; mask = ib < t -> must NOT emit uniform
    #    guard (falls back to predicated load instead of base_b < 4 * base_b).
    src_varying_bound = """
base_a = 0
base_b = 0
for va in cutlass.range_constexpr(4):
    ia = base_a + cutlass.Int32(va)
    for vb in cutlass.range_constexpr(2):
        ib = base_b + cutlass.Int32(vb)
        t = 4 * ib
        mask = ib < t
        v = (x.iterator + cutlass.Int32(ia) * cutlass.Int32(x.layout.stride[0]) + cutlass.Int32(ib) * cutlass.Int32(x.layout.stride[1])).load() if mask else cutlass.Float32(0.0)
        if mask:
            out.iterator.store(v)
"""
    out_varying = _run_pass(src_varying_bound)
    assert "if base_b <" not in out_varying
    assert "_cute_load_v16b_if(" in out_varying


def test_a_predicated_packet_gives_the_zeros_by_itself() -> None:
    zero = _run_pass(_masked("ia < 0"))
    assert "_cute_load_v16b_if(" in zero and " else " not in zero
    assert " else cutlass.Float32(1)" in _run_pass(
        _masked("ia < 0", "cutlass.Float32(1)")
    )


class _Value(float):
    mlir_type = None

    def bitcast(self, _dtype: type) -> _Value:
        return self


@dataclass
class _Address:
    """An address in the 128 elements of a tensor."""

    elements: list[float]
    stored: list[tuple[object, float]]
    offset: int = 0

    def __add__(self, count: int) -> _Address:
        return _Address(self.elements, self.stored, self.offset + count)

    def load(self) -> float:
        return self.packet(1)[0]

    def packet(self, width: int) -> list[float]:
        assert 0 <= self.offset <= len(self.elements) - width
        return self.elements[self.offset : self.offset + width]

    def store(self, value: float) -> None:
        self.elements[self.offset] = value
        self.stored.append((self.offset, value))


class _Tensor:
    layout = SimpleNamespace(stride=(1, 8))

    def __init__(self, first: int, stored: list[tuple[object, float]]) -> None:
        elements: list[float] = [_Value(first + i) for i in range(128)]
        self.iterator = _Address(elements, stored)

    def __setitem__(self, index: object, value: float) -> None:
        self.iterator.stored.append((index, value))


class _Registers:
    """A register tensor with one dim that is longer than 1. ``keep[0, None]`` is a view."""

    def __init__(self, size: int | tuple[int, ...]) -> None:
        self.elements: list[object] = [0] * math.prod(
            (size,) if isinstance(size, int) else size
        )

    def __getitem__(self, at: int | tuple[int | None, ...]) -> object:
        if isinstance(at, tuple) and None in at:
            assert not any(at)
            return self
        return self.elements[at if isinstance(at, int) else sum(at)]

    def __setitem__(self, at: int | tuple[int, ...], value: object) -> None:
        self.elements[at if isinstance(at, int) else sum(at)] = value


def _stored(src: str) -> list[tuple[object, float]]:
    """What the statements store and where, one after another, as Python runs them."""
    stored: list[tuple[object, float]] = []
    names = {
        "cutlass": SimpleNamespace(
            range_constexpr=range, Int32=int, Uint32=_Value, Float32=_Value
        ),
        "cute": SimpleNamespace(
            arch=SimpleNamespace(
                load=lambda at, _type: at.packet(4), warp_reduction_sum=_Value
            ),
            make_rmem_tensor=lambda size, _dtype: _Registers(size),
        ),
        "ir": SimpleNamespace(VectorType=SimpleNamespace(get=lambda *_: None)),
        "_cute_grouped_reduce_shared_columns": list,
        "_cute_grouped_reduce_warp": lambda value, *_, **__: value,
        "_cute_grouped_reduce_cluster": lambda value, *_, **__: value,
        "_cute_scalar_policy_load": lambda at, _type, _policy: at.load(),
        "_cute_load_v16b_if": lambda at, holds, _type: (
            at.packet(4) if holds else [_Value(0)] * 4
        ),
        "x": _Tensor(100, stored),
        "other": _Tensor(1000, stored),
        "whole": _Tensor(0, stored),
        "out": _Tensor(0, stored),
        "math": math,
        "operator": operator,
        "flag": True,
    }
    exec(src, names)
    return stored


def _ahead_of(start: str, added: str, loops: str = _LOOPS) -> str:
    """``loops`` with the statement ``added`` ahead of the one that starts with
    ``start``."""
    (line,) = (line for line in loops.splitlines() if line.strip().startswith(start))
    return loops.replace(line, line[: line.index(start)] + added + "\n" + line)


def _masked(mask: str, fill: str = "cutlass.Float32(0)", loops: str = _LOOPS) -> str:
    return loops.replace(".load()", f".load() if {mask} else {fill}")


def _inside(header: str, loops: str) -> str:
    return header + "\n    " + loops.strip().replace("\n", "\n    ") + "\n"


_ROW_MASK = _ahead_of("for vb", "mask = ia < limit", _masked("mask"))
_SETUP = _ahead_of("for vb", "for lane_b in range(1):").replace(
    "    for vb", "        base_b = first_b + cutlass.Int32(lane_b)\n        for vb"
)
_SETUP = _SETUP.replace("        ib", "            ib").replace(
    "        v =", "            v ="
)
_SETUP = "first_b = 0\n" + _SETUP.replace("        out.", "            out.")
_PID_LOOPS = _LOOPS.replace("base_a = 0", "base_a = pid * 4")
# No column of the packets is in the range: v is 0, and only a store of it is guarded.
_NO_COLUMN = _ahead_of("v =", "mask = ib < 0", _masked("mask")).replace(
    "        out.", "        if mask:\n            out."
)


# Whether the loads move, and that the loops store the same as before
@pytest.mark.parametrize(
    ("src", "hoists"),
    [
        (_LOOPS, True),
        # limit is read with the n of that place, 1 and no multiple of 4.
        ("n = 4\nlimit = n\n" + _masked("ia < limit"), True),
        ("n = 1\nlimit = n\nn = 4\n" + _masked("ia < limit"), False),
        (
            "n = 1\nlimit = n\nif flag:\n    n = 4\nn = 4\n" + _masked("ia < limit"),
            False,
        ),
        (
            "n = 1\nlimit = n\n" + _ahead_of("v =", "n = 4", _masked("ia < limit")),
            False,
        ),
        # A product is a multiple of 4 if one factor is and the other is an integer.
        ("k = 3\nlimit = k * 4\n" + _masked("ia < limit"), True),
        ("limit = cutlass.Int32(0.25 * 4)\n" + _masked("ia < limit"), False),
        # The block of a persistent launch, and the size of a group of blocks
        (_inside("for pid in range(2):", _PID_LOOPS), True),
        ("pid = min(7 // 2, 1)\n" + _PID_LOOPS, True),
        ("pid = 1\n" + _PID_LOOPS + "pid = 0.25\n", True),
        # Each value is asked for once, not 2**1000 times, and none asks for the next.
        (
            "a0 = 0\n"
            + "".join(f"a{i + 1} = a{i} + a{i}\n" for i in range(1000))
            + _LOOPS.replace("base_a = 0", "base_a = 4 * a1000")
            + "a1000 = 0.25\n",
            True,
        ),
        (
            "out.iterator.store(0.25)\nwhole = out\nscale = whole.iterator.load()\n"
            "limit = cutlass.Int32(scale * 4)\n" + _masked("ia < limit"),
            False,
        ),
        # The packets at base_a have the rows of the first ia, and the mask of that place.
        ("limit = 4\n" + _ROW_MASK, True),
        (_ahead_of("for vb", "ia = ia + 4"), False),
        (_ahead_of("v =", "ia = ia + 4"), False),
        ("limit = 1\n" + _ahead_of("for vb", "limit = 4", _ROW_MASK), False),
        ("limit = 4\n" + _ahead_of("v =", "mask = vb < 1", _ROW_MASK), True),
        # vb numbers the packets, and is no value from ahead of its loop.
        ("vb = 4\n" + _masked("ia < vb"), False),
        (_ahead_of("v =", "vb = 0"), False),
        (
            "vb = 4\n" + _ahead_of("for vb", "old = vb").replace("(v)", "(v + old)"),
            False,
        ),
        # What moves ahead of the loops is not read there with its older value.
        (_SETUP, True),
        ("base_b = 5\n" + _ahead_of("for lane_b", "old = base_b", _SETUP), False),
        (
            "ib = 7\n" + _ahead_of("ib =", "old = ib").replace("(v)", "(v + old)"),
            False,
        ),
        (
            "k = 7\n"
            + _ahead_of("v =", "old = k\n        k = 2 * vb", _masked("k < 2")).replace(
                "(v)", "(v + old)"
            ),
            False,
        ),
        # The first loops leave 1 in limit, although its statement has moved out of them.
        (
            "limit = 4\n"
            + _ahead_of("base_b = first", "limit = 1", _SETUP)
            + _masked("ia < limit"),
            True,
        ),
        # Only a zero is what a predicated packet gives the lanes outside of the mask.
        (_masked("ia < 0"), True),
        (_masked("ia < 0", "math.exp(0.0)"), True),
        (_masked("(True if vb == 0 else False)", "math.cos(0.0)"), True),
        # A mask or an offset that reads what the loops write
        ("at = out.iterator\n" + _masked("at.load() == 0"), False),
        ("at = out.iterator.elements\n" + _masked("at[0] == 0"), False),
        (
            "at = out.iterator.elements\n"
            + _ahead_of("v =", "mask = max(at, at)[0] == 0", _masked("mask")),
            False,
        ),
        (
            "at = out.iterator.elements\n"
            + _ahead_of("v =", "mask = min(at) == 0", _masked("mask")),
            False,
        ),
        ("at = out.iterator.elements\n" + _masked("(*at,)[0] == 0"), False),
        (
            "at = out.iterator.elements\n"
            + _ahead_of("v =", "mask = min(1, *at) == 0", _masked("mask")),
            False,
        ),
        ("at = out.iterator.elements\n" + _masked("100 not in at"), False),
        (_masked("(True, False)[vb]"), True),
        # What no generated mask has: a callback, a test for an element
        (
            "at = out.iterator.elements\n"
            + _ahead_of(
                "v =", "mask = min((0, 1), key=at.__getitem__) == 0", _masked("mask")
            ),
            False,
        ),
        (_masked("vb in (0, 2)"), False),
        # Two lists are equal if their elements are.
        ("at = out.iterator.elements\nsaved = at[:]\n" + _masked("at == saved"), False),
        ("kept = []\n" + _masked("kept == []") + "        kept.append(v)\n", False),
        (
            "at = out.iterator.elements\nsaved = at[:]\n"
            + _ahead_of("v =", "mask = operator.eq(at, saved)", _masked("mask")),
            False,
        ),
        (
            "at = out.iterator.elements\n"
            + _ahead_of("v =", "mask = len(min(at, [1])) == 128", _masked("mask")),
            False,
        ),
        (
            "at = out.iterator.elements\n"
            + _ahead_of("v =", "mask = math.prod(at) == 0", _masked("mask")),
            False,
        ),
        (
            "at = out.iterator.elements\n"
            + _ahead_of("v =", "mask = len('%s' % at) < 787", _masked("mask")),
            False,
        ),
        *(
            (
                "at = out.iterator.elements\n"
                + _ahead_of("base_b = first", f"old = {copy}", _SETUP).replace(
                    "store(v)", "store(v + old[0])"
                ),
                False,
            )
            for copy in ("at[:]", "at + []", "at * 1", "operator.add(at, [])")
        ),
        # math.prod() of nothing is what it starts with, a list or an index.
        (
            "at = out.iterator.elements\n"
            "saved = math.prod((), start=at[:])\n" + _masked("at == saved"),
            False,
        ),
        (
            "keep = cute.make_rmem_tensor((1, 1), cutlass.Float32)\n"
            "keep[0, 0] = 7\nat = math.prod((), start=(0, None))\nalias = keep[at]\n"
            + _NO_COLUMN
            + "        keep[0, 0] = v\nout.iterator.store(alias[0])\n",
            False,
        ),
        # The same name holds a list, whose slice is a new list, and a register tensor,
        # whose slice is a view.
        (
            "keep = []\nkeep = cute.make_rmem_tensor((1, 1), cutlass.Float32)\n"
            "keep[0, 0] = 7\nalias = keep[0, None]\n"
            + _NO_COLUMN
            + "        keep[0, 0] = v\nout.iterator.store(alias[0])\n",
            False,
        ),
        # A callback that stores: in loops that would be skipped as a whole, and to the
        # tensor that they load
        *(
            (_ahead_of(at, "w = min((ia,), key=out.iterator.store)", _NO_COLUMN), False)
            for at in ("for vb", "v =")
        ),
        (_ahead_of("v =", "w = min((ia,), key=x.iterator.store)"), False),
        # A list that grows in place, by another name than the mask reads
        (
            "kept = []\nalias = kept\n"
            + _ahead_of("v =", "mask = len(alias) == 0", _masked("mask"))
            + "        kept += [v]\n",
            False,
        ),
        (
            "row = []\nrows = [row]\n"
            + _ahead_of("v =", "mask = len(row) == 0", _masked("mask"))
            + "        rows[0] += [v]\n",
            False,
        ),
        # A sum of numbers makes a new one.
        (
            "acc = cutlass.Float32(0)\n"
            + _LOOPS
            + "        acc += v\nout.iterator.store(acc)\n",
            True,
        ),
        # Stores that no mask guards, in loops without a column in the range
        (
            _ahead_of("for vb", "vals = []", _NO_COLUMN)
            + "        vals.append(out.iterator.store(v))\n",
            True,
        ),
        (
            _NO_COLUMN
            + "        for k in (out.iterator.store(v),):\n            pass\n",
            True,
        ),
        # Numbers are compared as numbers.
        ("limit = 4\nother = 4\n" + _masked("limit == other"), True),
        ("limit = 4.0\nother = 4.0\n" + _masked("limit == other"), True),
        (
            "scale = math.exp(0.0)\n"
            + _ahead_of(
                "v =",
                "mask = operator.lt(cutlass.Float32(vb), scale)",
                _masked("mask"),
            ),
            True,
        ),
        # Masks with a product of a load, of a sum over the threads and of a register
        *(
            (f"s = {number}\n" + _masked("s * vb == 0"), True)
            for number in (
                "_cute_scalar_policy_load(whole.iterator, cutlass.Float32, 'first')",
                "cute.arch.warp_reduction_sum(cutlass.Float32(2))",
                *(
                    f"_cute_grouped_reduce_{scope}(cutlass.Float32(2), 'sum', "
                    f"cutlass.Float32(0), cutlass.Int32(0), {more})"
                    for scope, more in (
                        ("warp", "pre=1, group_span=4"),
                        ("cluster", "0, 0, group_span=32, cluster_n=2"),
                    )
                ),
            )
        ),
        (
            "keep = cute.make_rmem_tensor(1, cutlass.Int32)\nkeep[0] = 1\n"
            + _masked("keep[0] * vb == 0"),
            True,
        ),
        # A value that is read between the loops and stays there
        (
            "at = out.iterator.elements\n"
            + _ahead_of("for vb", "w = at[0]").replace("store(v)", "store(v + w)"),
            True,
        ),
        # A mask that takes it in would move the read.
        (
            "at = out.iterator.elements\n"
            + _ahead_of("for vb", "mask = at[0] == 0", _masked("mask")),
            False,
        ),
        # A sum of the row, and a list of values, that the loops do not move
        (
            _ahead_of("for vb", "acc = cutlass.Float32(0)").replace(
                "out.iterator.store(v)", "acc = acc + v"
            )
            + "    out.iterator.store(acc)\n",
            True,
        ),
        (
            _ahead_of("base_b = first", "old = [base_b]", _SETUP)
            .replace("base_b = 0", "base_b = 5")
            .replace("store(v)", "store(v + old[0])"),
            False,
        ),
        (
            "k = 5\n"
            + _ahead_of("for vb", "old = [k]", _masked("k < 2")).replace(
                "v =", "k = 2 * vb\n        v ="
            )
            + "    out.iterator.store(old[0])\n",
            False,
        ),
        # A register tensor, or a list, that the loops leave as it is
        (
            "keep = cute.make_rmem_tensor(1, cutlass.Int32)\nkeep[0] = 1\n"
            + _masked("keep[0]"),
            True,
        ),
        (
            "kept = cute.make_rmem_tensor((2,), cutlass.Float32)\n"
            + _LOOPS
            + "        kept[vb] = v\n",
            True,
        ),
        (
            _ahead_of("for vb", "vals = []").replace(
                "out.iterator.store(v)", "vals.append(v)"
            )
            + "    out.iterator.store(vals[1])\n",
            True,
        ),
        (
            _ahead_of("for vb", "vals = []").replace(
                "out.iterator.store(v)", "vals.append(v)"
            )
            + "    out.iterator.store(vals[0:2][1])\n",
            True,
        ),
        # The sums of a tile of columns, which a helper adds up over the threads
        (
            "acc = [cutlass.Float32(0), cutlass.Float32(0)]\n"
            + _LOOPS.replace("out.iterator.store(v)", "acc[vb] = acc[vb] + v")
            + "total = _cute_grouped_reduce_shared_columns(acc)\n"
            "out.iterator.store(total[0] + total[1])\n",
            True,
        ),
        (
            "keep = cute.make_rmem_tensor((2, 1), cutlass.Float32)\n"
            + _LOOPS.replace(
                "out.iterator.store(v)", "at = (vb, 0)\n        keep[at] = v"
            )
            + "    out.iterator.store(keep[1, 0])\n",
            True,
        ),
        # A list from ahead of the loops, as of a packet with several values of a lane
        ("vals = []\n" + _LOOPS + "        vals.append(v)\n", False),
        # And one that they change, also by another name
        (
            "at = out.iterator\n"
            + _LOOPS.replace("cutlass.Int32(ib)", "cutlass.Int32(at.load() == 0)"),
            False,
        ),
        (
            "keep = cute.make_rmem_tensor(1, cutlass.Int32)\nkeep[0] = 1\n"
            + _masked("keep[0]")
            + "        keep[0] = 0\n",
            False,
        ),
        (
            "keep = cute.make_rmem_tensor(1, cutlass.Int32)\nkeep[0] = 1\nalias = keep\n"
            + _masked("alias[0]")
            + "        keep[0] = 0\n",
            False,
        ),
        ("kept = [1]\n" + _masked("len(kept) < 2") + "        kept.append(0)\n", False),
        (
            _ahead_of(
                "v =",
                "kept = []\n        kept.append(vb)\n        mask = len(kept) == 1",
                _masked("mask"),
            ),
            False,
        ),
        (
            "kept = []\n"
            + _ahead_of("v =", "mask = len(kept) == 0", _masked("mask"))
            + "        again = []\n        again = kept\n        again.append(v)\n",
            False,
        ),
        (
            "keep = cute.make_rmem_tensor(1, cutlass.Float32)\nkeep[0] = 7\nalias = keep\n"
            + _NO_COLUMN
            + "        keep[0] = v\nout.iterator.store(alias[0])\n",
            False,
        ),
        (
            "keep = cute.make_rmem_tensor((1, 1), cutlass.Float32)\n"
            "keep[0, 0] = 7\nalias = keep[0, None]\n"
            + _NO_COLUMN
            + "        keep[0, 0] = v\nout.iterator.store(alias[0])\n",
            False,
        ),
        (
            "keep = cute.make_rmem_tensor((1, 1), cutlass.Float32)\n"
            "keep[0, 0] = 7\nat = (0, None)\nalias = keep[at]\n"
            + _NO_COLUMN
            + "        keep[0, 0] = v\nout.iterator.store(alias[0])\n",
            False,
        ),
        (
            "keep = alias = [7]\n"
            + _NO_COLUMN
            + "        keep[0] = v\nout.iterator.store(alias[0])\n",
            False,
        ),
        ("(keep,) = [out]\n" + _NO_COLUMN + "        keep[ia, ib] = v\n", False),
        ("parts = [out]\n" + _NO_COLUMN + "        parts[0][ia, ib] = v\n", False),
        (
            "if not flag:\n    out = cute.make_rmem_tensor(1, cutlass.Int32)\n"
            + _ahead_of("v =", "mask = ib < 0", _masked("mask")).replace(
                "out.iterator.store(v)", "out[ia, ib] = v"
            ),
            False,
        ),
        # Loops without a column in the range still store and leave these values.
        (_NO_COLUMN, True),
        (_NO_COLUMN + "        out[ia, ib] = v\n", True),
        (
            "keep = cute.make_rmem_tensor(1, cutlass.Int32)\nkeep = out\n"
            + _NO_COLUMN
            + "        keep[ia, ib] = v\n",
            False,
        ),
        (_NO_COLUMN + "out[0, 0] = 0\n", True),
        ("v = 7\n" + _inside("if flag:", _NO_COLUMN) + "out.iterator.store(v)\n", True),
        (
            "v = 7\n"
            + _inside("for again in range(2):\n    out.iterator.store(v)", _NO_COLUMN),
            True,
        ),
        # The packet of column 16 would be outside of x.
        (
            _LOOPS.replace("base_b = 0", "base_b = 15") + "        break\n",
            False,
        ),
        ("limit = 4\nn = (limit := 1)\n" + _masked("ia < limit"), False),
        ("limit = 4\n" + _inside("if (limit := 1):", _masked("ia < limit")), False),
        # Another tensor by the name of x
        (
            _ahead_of("for vb", "x = other").replace("x.layout.stride[1]", "8"),
            False,
        ),
        # No generated loop has an else block.
        (
            "limit = 4\nfor k in range(1):\n    limit = 1\n"
            + _inside("else:", _masked("ia < limit")),
            False,
        ),
    ],
)
def test_the_loops_store_what_they_stored_before(src: str, hoists: bool) -> None:
    rewritten = _run_pass(src)
    assert ("_reg2d_vec" in rewritten) is hoists
    assert _stored(rewritten) == _stored(src)
    # Generated targets can have no Store context.
    assert _run_pass(src, ast.Load) == rewritten


@pytest.mark.cuda
def test_hoisted_2d_register_transpose_cuda() -> None:
    torch.manual_seed(0)
    cap = torch.cuda.get_device_capability(DEVICE)
    vw_load = 16 if cap[0] >= 10 else 8
    nt_load = 32 // vw_load
    nbytes_load = vw_load * 2
    cfg = {
        "block_sizes": [1, 32, 64],
        "num_threads": [1, nt_load, 16],
        "cute_vector_widths": [1, vw_load, 4],
        "loop_orders": [[0, 1, 2]],
    }

    # 1) Uniform-guard masked transpose (196 % 4 == 0) + fused SiLU.
    raw = torch.randn(8, 196, 64, dtype=torch.bfloat16, device=DEVICE)
    x = raw.transpose(1, 2)
    out = torch.empty(8, 64, 196, dtype=torch.bfloat16, device=DEVICE)
    code1, _ = code_and_output(_transpose_3d_silu, (x, out), **cfg)
    assert "_reg2d_vec" in code1
    assert f"_cute_load_v{nbytes_load}b_if(" not in code1
    expected = torch.nn.functional.silu(x.float()).to(torch.bfloat16)
    torch.testing.assert_close(out, expected, atol=1e-2, rtol=1e-2)

    # 2) Non-multiple store dim (98 % 4 != 0) exercising _cute_load_v{16,32}b_if.
    raw2 = torch.randn(4, 98, 64, dtype=torch.bfloat16, device=DEVICE)
    x2 = raw2.transpose(1, 2)
    out2 = torch.empty(4, 64, 98, dtype=torch.bfloat16, device=DEVICE)
    code2, _ = code_and_output(_transpose_3d, (x2, out2), **cfg)
    assert "_reg2d_vec" in code2
    assert f"_cute_load_v{nbytes_load}b_if(" in code2
    torch.testing.assert_close(out2, x2)
