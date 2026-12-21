from __future__ import annotations

import ast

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


def test_3d_masked_uniform_guard_hoists_unmasked_32b_loads() -> None:
    x, out = _make_3d_transpose_tensors(16, 64, 196)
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


def test_pass_level_soundness_controls_and_refusals() -> None:
    x = torch.empty(16, 8, dtype=torch.float32).t()  # shape (8, 16), strides (1, 8)
    out = torch.empty(8, 16, dtype=torch.float32)

    def _run_pass(src: str) -> str:
        body = ast.parse(src).body
        idx = 0

        def new_var(prefix: str) -> str:
            nonlocal idx
            idx += 1
            return f"{prefix}_{idx}"

        rewritten = hoist_transposed_vector_loads(
            body,
            tensors={"x": x, "out": out},
            base_aligned=lambda _t, _n: True,
            proven_disjoint_tensor_pairs=[frozenset({"x", "out"})],
            proven_tensor_stride_values={("x", 0): 1, ("x", 1): 8},
            constexpr_values={},
            packet_policies={"x": None, "out": None},
            max_packet_bytes=16,
            wide_packets=False,
            new_var=new_var,
        )
        return ast.unparse(
            ast.fix_missing_locations(ast.Module(body=rewritten, type_ignores=[]))
        )

    # Positive control: clean aligned loop hoists.
    src_ok = """
base_a = 0
base_b = 0
for va in cutlass.range_constexpr(4):
    ia = base_a + cutlass.Int32(va)
    for vb in cutlass.range_constexpr(2):
        ib = base_b + cutlass.Int32(vb)
        v = (x.iterator + cutlass.Int32(ia) * cutlass.Int32(x.layout.stride[0]) + cutlass.Int32(ib) * cutlass.Int32(x.layout.stride[1])).load()
        out.iterator.store(v)
"""
    assert "_reg2d_vec" in _run_pass(src_ok)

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
