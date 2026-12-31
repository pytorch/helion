"""CPU-only tests for general Inductor ``PointwiseLowering`` -> ``cute.TensorSSA``
epilogue DAG lowering on Blackwell ``tcgen05`` matmuls.
"""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

import helion
from helion._compiler.cute.aux_tensor import analyze_tcgen05_matmul_store_chains
from helion._compiler.cute.cute_epilogue import Tcgen05UnaryEpilogueChain
from helion._compiler.cute.cute_epilogue import _AuxiliaryTensorExprStep
from helion._compiler.cute.cute_epilogue import _AuxiliaryTensorLoadExpr
from helion._compiler.cute.cute_epilogue import _BinaryTensorExpr
from helion._compiler.cute.cute_epilogue import _CurrentTensorExpr
from helion._compiler.cute.cute_epilogue import _PointwiseTensorExpr
from helion._compiler.cute.cute_epilogue import _SelectTensorExpr
from helion._compiler.cute.cute_epilogue import _UnaryOp
from helion._compiler.cute.cute_epilogue import _UnaryTensorExpr
from helion._compiler.cute.epilogue_fanout import _chain_key
from helion._compiler.cute.epilogue_fanout import shared_prefix
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import cpu_target
from helion._testing.cute_codegen import forbid_cuda_work
from helion._testing.cute_codegen import tcgen05_target
import helion.language as hl

pytestmark = pytest.mark.cpu_only


def _default_args() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        torch.empty((256, 64), dtype=torch.bfloat16),
        torch.empty((64, 256), dtype=torch.bfloat16),
        torch.empty((256,), dtype=torch.bfloat16),
    )


def _bind_and_codegen(
    kernel: object, args: tuple[object, ...]
) -> tuple[helion.runtime.BoundKernel, str]:
    with cpu_target():
        bound = cpu_bind(kernel, args)
        assert bound.config_spec.tcgen05.search_enabled
        code = bound.to_code(bound.config_spec.default_config())
    return bound, code


def _extract_chains(bound: helion.runtime.BoundKernel) -> list[object]:
    graphs = bound.host_function.device_ir.graphs
    mma_nodes = [
        node
        for graph in graphs
        for node in graph.graph.nodes
        if node.op == "call_function"
        and node.target in (torch.ops.aten.addmm.default, torch.ops.aten.mm.default)
    ]
    assert len(mma_nodes) == 1
    with bound.env:
        analyzed = analyze_tcgen05_matmul_store_chains(graphs, mma_nodes[0])
    assert analyzed is not None
    return [chain for _store, chain in analyzed]


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _general_activation_mm(
    x: torch.Tensor,
    w: torch.Tensor,
    b: torch.Tensor,
    mode: hl.constexpr,
) -> torch.Tensor:
    m, kk = x.size()
    _, n = w.size()
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tm, tn in hl.tile([m, n]):
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(kk):
            acc = torch.addmm(acc, x[tm, tk], w[tk, tn])
        pre = acc + b[tn].to(torch.float32)
        if mode == "elu":
            val = F.elu(pre, alpha=1.5)
        elif mode == "celu":
            val = F.celu(pre, alpha=0.5)
        elif mode == "hardsigmoid":
            val = F.hardsigmoid(pre)
        elif mode == "hardtanh":
            val = F.hardtanh(pre, -1.5, 2.5)
        elif mode == "logsigmoid":
            val = F.logsigmoid(pre)
        elif mode == "pow_diamond":
            val = torch.pow(torch.abs(acc) + 1e-4, 1.5) + acc * b[tn].to(torch.float32)
        elif mode == "trig_expm1_rsqrt":
            s = torch.rsqrt(torch.abs(b[tn].to(torch.float32)) + 1.0)
            val = torch.sin(acc) + torch.expm1(acc * 0.1) * s
        elif mode == "qat_int8":
            q = torch.round(acc * 16.0).clamp(-128.0, 127.0).to(torch.int8)
            val = q.to(torch.float32) * (1.0 / 16.0) + b[tn].to(torch.float32)
        elif mode == "deep50_diamond":
            v = acc
            for _step in hl.static_range(25):
                v = v * 0.99 + 0.01
            val = v + torch.sin(acc) * 0.1
        elif mode == "add_alpha":
            val = torch.add(acc, 1.0, alpha=2.0)
        elif mode == "bool_to_float":
            val = (acc > 0.0).to(torch.float32)
        else:
            raise AssertionError(f"unexpected mode {mode}")
        out[tm, tn] = val.to(x.dtype)
    return out


# Each mode tests a distinct non-whitelisted FX pattern (decomposed activations,
# 0-d aten.full constants, pow/multi-use diamonds, rowvec subexpressions, int8
# QAT casts, >32-op _new_var diamonds, kwarg-bearing ops, and bool-to-float).
@pytest.mark.parametrize(
    ("mode", "expected_snippet"),
    [
        ("elu", "cute.math.expm1("),
        ("celu", "cute.math.expm1("),
        ("hardsigmoid", "cute.where("),
        ("hardtanh", "cute.where("),
        ("logsigmoid", "_cute_log1p_exact_f32x2("),
        ("pow_diamond", "cute.math.pow("),
        ("trig_expm1_rsqrt", "cute.math.rsqrt("),
        ("qat_int8", ".to(cutlass.Int8)"),
        ("deep50_diamond", "cute.math.sin("),
        ("add_alpha", "1.0 * 2.0"),
        ("bool_to_float", ".to(cutlass.Float32)"),
    ],
)
def test_general_fx_epilogues_fuse_on_tcgen05(mode: str, expected_snippet: str) -> None:
    x, w, b = _default_args()
    bound, code = _bind_and_codegen(_general_activation_mm, (x, w, b, mode))
    assert "cute.gemm(" in code
    assert expected_snippet in code
    chains = _extract_chains(bound)
    assert len(chains) == 1
    assert chains[0].steps


def test_fp8_quantizing_epilogue_fuses_on_tcgen05() -> None:
    @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
    def fp8_quant(x: torch.Tensor, w: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        m, kk = x.size()
        _, n = w.size()
        out = torch.empty([m, n], dtype=torch.float8_e4m3fn, device=x.device)
        for tm, tn in hl.tile([m, n]):
            acc = hl.zeros([tm, tn], dtype=torch.float32)
            for tk in hl.tile(kk):
                acc = torch.addmm(acc, x[tm, tk], w[tk, tn])
            out[tm, tn] = (
                (acc * s[tn].to(torch.float32))
                .clamp(-448.0, 448.0)
                .to(torch.float8_e4m3fn)
            )
        return out

    x, w, s = _default_args()
    _bound, code = _bind_and_codegen(fp8_quant, (x, w, s))
    assert "cute.gemm(" in code
    assert ".to(cutlass.Float8E4M3FN)" in code


def test_rich_math_nan_inf_copysign_preserves_nested_tensorssa_shape() -> None:
    @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
    def rich_math(x: torch.Tensor, w: torch.Tensor, aux: torch.Tensor) -> torch.Tensor:
        m, kk = x.size()
        _, n = w.size()
        out = torch.empty([m, n], dtype=torch.float32, device=x.device)
        for tm, tn in hl.tile([m, n]):
            acc = hl.zeros([tm, tn], dtype=torch.float32)
            for tk in hl.tile(kk):
                acc = torch.addmm(acc, x[tm, tk], w[tk, tn])
            a2 = aux[tm, tn]
            bad = torch.isnan(a2) | torch.isinf(a2)
            safe = torch.where(~bad, a2, 0.25)
            out[tm, tn] = (
                torch.atan2(acc, safe)
                + torch.copysign(torch.erfc(acc * 0.5), safe)
                + torch.sign(acc)
            )
        return out

    x = torch.empty((256, 64), dtype=torch.bfloat16)
    w = torch.empty((64, 256), dtype=torch.bfloat16)
    aux = torch.empty((256, 256), dtype=torch.float32)
    bound, code = _bind_and_codegen(rich_math, (x, w, aux))
    assert "cute.gemm(" in code
    # CuTeDSL cute.math.isnan/isinf crash on TensorSSA; verified replacements.
    assert "cute.math.isnan(" not in code
    assert "cute.math.isinf(" not in code
    # Boolean negation uses ``== False``, not ``~`` (which crashes CuTeDSL).
    assert "== False" in code
    # FP32 copysign restores the nested TensorSSA shape after bitcast.
    assert "cute.TensorSSA(" in code
    assert "cute.math.atan2(" in code
    assert "cute.math.erfc(" in code
    chains = _extract_chains(bound)
    assert chains[0].transcendental_op_count >= 2
    assert chains[0].uses_tensor_only_ops


def test_fast_math_flag_controls_general_transcendentals_not_rounding() -> None:
    def _body(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        m, kk = x.size()
        _, n = w.size()
        out = torch.empty([m, n], dtype=torch.float32, device=x.device)
        for tm, tn in hl.tile([m, n]):
            acc = hl.zeros([tm, tn], dtype=torch.float32)
            for tk in hl.tile(kk):
                acc = torch.addmm(acc, x[tm, tk], w[tk, tn])
            out[tm, tn] = torch.sin(acc) + torch.round(acc) + torch.floor(acc)
        return out

    x = torch.empty((256, 64), dtype=torch.bfloat16)
    w = torch.empty((64, 256), dtype=torch.bfloat16)
    k_exact = helion.kernel(
        _body,
        backend="cute",
        static_shapes=True,
        autotune_effort="none",
        fast_math=False,
    )
    k_fast = helion.kernel(
        _body,
        backend="cute",
        static_shapes=True,
        autotune_effort="none",
        fast_math=True,
    )
    _, exact_code = _bind_and_codegen(k_exact, (x, w))
    _, fast_code = _bind_and_codegen(k_fast, (x, w))
    assert "cute.math.sin(" in exact_code
    assert "fastmath=True" not in exact_code
    assert "cute.math.sin(" in fast_code and "fastmath=True)" in fast_code
    assert "cute.math.roundeven(" in fast_code
    assert "roundeven(" in fast_code and "roundeven(tcgen05_acc_loaded" in fast_code
    assert "floor(" in fast_code
    floor_line = next(
        line for line in fast_code.splitlines() if "cute.math.floor(" in line
    )
    assert "fastmath=True" not in floor_line


def test_fast_path_silu_peephole_preserved() -> None:
    @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
    def silu_mm(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        m, kk = x.size()
        _, n = w.size()
        out = torch.empty([m, n], dtype=x.dtype, device=x.device)
        for tm, tn in hl.tile([m, n]):
            acc = hl.zeros([tm, tn], dtype=torch.float32)
            for tk in hl.tile(kk):
                acc = torch.addmm(acc, x[tm, tk], w[tk, tn])
            out[tm, tn] = F.silu(acc).to(x.dtype)
        return out

    x = torch.empty((256, 64), dtype=torch.bfloat16)
    w = torch.empty((64, 256), dtype=torch.bfloat16)
    bound, code = _bind_and_codegen(silu_mm, (x, w))
    assert "cute.gemm(" in code
    chains = _extract_chains(bound)
    assert len(chains) == 1
    assert not any(
        isinstance(step.expr, _PointwiseTensorExpr) for step in chains[0].steps
    )


def test_fanout_chain_key_supports_pointwise_tensor_expr() -> None:
    @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
    def fanout_elu(
        x: torch.Tensor, w: torch.Tensor, b: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        m, kk = x.size()
        _, n = w.size()
        out1 = torch.empty([m, n], dtype=x.dtype, device=x.device)
        out2 = torch.empty([m, n], dtype=x.dtype, device=x.device)
        for tm, tn in hl.tile([m, n]):
            acc = hl.zeros([tm, tn], dtype=torch.float32)
            for tk in hl.tile(kk):
                acc = torch.addmm(acc, x[tm, tk], w[tk, tn])
            pre = acc + b[tn].to(torch.float32)
            out1[tm, tn] = pre.to(x.dtype)
            out2[tm, tn] = F.elu(pre, alpha=1.5).to(x.dtype)
        return out1, out2

    x, w, b = _default_args()
    bound, code = _bind_and_codegen(fanout_elu, (x, w, b))
    assert "cute.gemm(" in code
    assert "cute.math.expm1(" in code
    chains = _extract_chains(bound)
    assert len(chains) == 2
    key1, key2 = _chain_key(chains[0]), _chain_key(chains[1])
    assert key1 != key2
    assert key1[0] == key2[0]


@pytest.mark.parametrize(
    ("dtype", "ctype"),
    [
        (torch.int8, "Int8"),
        (torch.uint8, "Uint8"),
        (torch.int16, "Int16"),
        (torch.int32, "Int32"),
        (torch.float64, "Float64"),
        (torch.float8_e4m3fn, "Float8E4M3FN"),
        (torch.float8_e5m2, "Float8E5M2"),
    ],
)
def test_tcgen05_terminal_cast(dtype: torch.dtype, ctype: str) -> None:
    @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
    def cast_mm(x: torch.Tensor, w: torch.Tensor, target: hl.constexpr) -> torch.Tensor:
        m, k = x.shape
        n = w.shape[1]
        out = torch.empty([m, n], dtype=target, device=x.device)
        for tm, tn in hl.tile([m, n]):
            acc = hl.zeros([tm, tn], dtype=torch.float32)
            for tk in hl.tile(k):
                acc = torch.addmm(acc, x[tm, tk], w[tk, tn])
            out[tm, tn] = acc.bfloat16().float().to(target)
        return out

    x, w, _ = _default_args()
    _, code = _bind_and_codegen(cast_mm, (x, w, dtype))
    assert "_cute_bf16_roundtrip" in code or ".to(cutlass.BFloat16)" in code
    assert f".to(cutlass.{ctype})" in code
    assert f"make_smem_layout_epi(cutlass.{ctype}" in code
    if dtype == torch.float64:
        assert "get_tmem_load_op" in code
        assert "(tcgen05_load_desc, " in code
        assert not any(
            "cutlass.Float64" in line and "get_tmem_load_op(" in line
            for line in code.splitlines()
        )
    elif not dtype.is_floating_point and dtype != torch.int32:
        word = "Int32" if dtype.is_signed else "Int64"
        assert f".to(cutlass.{word}).to(cutlass.{ctype})" in code


def test_terminal_cast_keeps_input_precision() -> None:
    @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
    def cast_mm(x: torch.Tensor, w: torch.Tensor, target: hl.constexpr) -> torch.Tensor:
        m, k = x.shape
        n = w.shape[1]
        out = torch.empty([m, n], dtype=target, device=x.device)
        for tm, tn in hl.tile([m, n]):
            acc = hl.zeros([tm, tn], dtype=torch.float32)
            for tk in hl.tile(k):
                acc = torch.addmm(acc, x[tm, tk], w[tk, tn])
            if target == torch.uint8:
                out[tm, tn] = acc.to(target)
            elif target == torch.int16:
                out[tm, tn] = acc.to(torch.uint8).to(target)
            elif target == torch.float8_e4m3fn:
                out[tm, tn] = acc.to(torch.int8).to(target)
            else:
                out[tm, tn] = (acc.int() + 1).to(target)
        return out

    x, w, _ = _default_args()
    _, code = _bind_and_codegen(cast_mm, (x, w, torch.uint8))
    assert ".to(cutlass.Int64).to(cutlass.Uint8)" in code
    _, code = _bind_and_codegen(cast_mm, (x, w, torch.int16))
    assert ".to(cutlass.Int64).to(cutlass.Uint8)" in code
    _, code = _bind_and_codegen(cast_mm, (x, w, torch.float8_e4m3fn))
    assert ".to(cutlass.Int32).to(cutlass.Int8)" in code
    assert ".to(cutlass.Float32) + cutlass.Float32(0.0)" in code
    _, code = _bind_and_codegen(cast_mm, (x, w, torch.float64))
    # For acc = 2**24 the integer sum is 16777217. A Float32 step
    # before converting to Float64 would lose the low bit.
    tail = code.split(" + cutlass.Int32(1)", 1)[1]
    assert ".to(cutlass.Float64)" in tail
    assert ".to(cutlass.Float32)" not in tail.split(".to(cutlass.Float64)", 1)[0]


def test_bool_out_and_guards_for_index_remapping_and_float64() -> None:
    @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
    def flip_mm(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        m, kk = x.size()
        _, n = w.size()
        out = torch.empty([m, n], dtype=x.dtype, device=x.device)
        for tm, tn in hl.tile([m, n]):
            acc = hl.zeros([tm, tn], dtype=torch.float32)
            for tk in hl.tile(kk):
                acc = torch.addmm(acc, x[tm, tk], w[tk, tn])
            out[tm, tn] = torch.flip(acc, [1]).to(x.dtype)
        return out

    @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
    def bool_out_mm(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        m, kk = x.size()
        _, n = w.size()
        out = torch.empty([m, n], dtype=torch.bool, device=x.device)
        for tm, tn in hl.tile([m, n]):
            acc = hl.zeros([tm, tn], dtype=torch.float32)
            for tk in hl.tile(kk):
                acc = torch.addmm(acc, x[tm, tk], w[tk, tn])
            out[tm, tn] = acc > 0.0
        return out

    @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
    def fp64_intermediate_mm(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        m, kk = x.size()
        _, n = w.size()
        out = torch.empty([m, n], dtype=x.dtype, device=x.device)
        for tm, tn in hl.tile([m, n]):
            acc = hl.zeros([tm, tn], dtype=torch.float32)
            for tk in hl.tile(kk):
                acc = torch.addmm(acc, x[tm, tk], w[tk, tn])
            out[tm, tn] = torch.sin(acc.to(torch.float64)).to(x.dtype)
        return out

    x = torch.empty((256, 64), dtype=torch.bfloat16)
    w = torch.empty((64, 256), dtype=torch.bfloat16)
    with cpu_target():
        b_flip = cpu_bind(flip_mm, (x, w))
        with pytest.raises(helion.exc.UnsupportedIndexRemapping):
            b_flip.to_code(b_flip.config_spec.default_config())

        b_bool = cpu_bind(bool_out_mm, (x, w))
        code = b_bool.to_code(b_bool.config_spec.default_config())
        assert any(
            " > 0.0" in line and "tcgen05_chain_step" in line
            for line in code.splitlines()
        )
        assert ".to(cutlass.Uint8)" in code

        b_f64 = cpu_bind(fp64_intermediate_mm, (x, w))
        assert not b_f64.config_spec.tcgen05.search_enabled
        assert "out.iterator" in b_f64.to_code(b_f64.config_spec.default_config())


def test_non_float_intermediate_carriers_emit_explicit_casts_and_typed_ops() -> None:
    """Intermediate int8/int32/FP8 carriers retain their actual TensorSSA dtype
    so subsequent casts (``q.to(float32)``), int arithmetic (``q + 1``), and
    math ops (``relu(q.to(float32))``, ``exp(acc.to(int32))``) do not treat the
    non-float carrier as Float32."""

    @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
    def typed_carriers(
        x: torch.Tensor, w: torch.Tensor, mode: hl.constexpr
    ) -> torch.Tensor:
        m, kk = x.size()
        _, n = w.size()
        out = torch.empty([m, n], dtype=torch.float32, device=x.device)
        for tm, tn in hl.tile([m, n]):
            acc = hl.zeros([tm, tn], dtype=torch.float32)
            for tk in hl.tile(kk):
                acc = torch.addmm(acc, x[tm, tk], w[tk, tn])
            if mode == "int8_square":
                q = torch.round(acc * 16.0).clamp(-128.0, 127.0).to(torch.int8)
                qf = q.to(torch.float32)
                val = qf * qf
            elif mode == "int8_relu":
                q = torch.round(acc * 16.0).clamp(-128.0, 127.0).to(torch.int8)
                val = torch.relu(q.to(torch.float32))
            elif mode == "int8_wrap_add":
                q = torch.round(acc * 16.0).clamp(-128.0, 127.0).to(torch.int8)
                val = (q + 1).to(torch.float32)
            elif mode == "int32_exp":
                val = torch.exp(acc.to(torch.int32))
            elif mode == "fp8_roundtrip":
                val = acc.to(torch.float8_e4m3fn).to(torch.float32)
            else:
                raise AssertionError(mode)
            out[tm, tn] = val
        return out

    x = torch.empty((256, 64), dtype=torch.bfloat16)
    w = torch.empty((64, 256), dtype=torch.bfloat16)

    _, code_sq = _bind_and_codegen(typed_carriers, (x, w, "int8_square"))
    assert ".to(cutlass.Int8)" in code_sq
    assert ".to(cutlass.Float32)" in code_sq
    assert code_sq.index(".to(cutlass.Int8)") < code_sq.rindex(".to(cutlass.Float32)")

    _, code_relu = _bind_and_codegen(typed_carriers, (x, w, "int8_relu"))
    assert ".to(cutlass.Int8)" in code_relu
    assert ".to(cutlass.Float32)" in code_relu

    _, code_add = _bind_and_codegen(typed_carriers, (x, w, "int8_wrap_add"))
    assert "cutlass.Int8(1)" in code_add
    assert "+ 1.0" not in code_add

    _, code_exp = _bind_and_codegen(typed_carriers, (x, w, "int32_exp"))
    assert ".to(cutlass.Int32)" in code_exp
    assert ".to(cutlass.Float32)" in code_exp
    assert code_exp.index(".to(cutlass.Int32)") < code_exp.index("cute.math.exp(")

    _, code_fp8 = _bind_and_codegen(typed_carriers, (x, w, "fp8_roundtrip"))
    assert ".to(cutlass.Float8E4M3FN)" in code_fp8
    assert code_fp8.index(".to(cutlass.Float8E4M3FN)") < code_fp8.rindex(
        ".to(cutlass.Float32)"
    )


def test_bool_cast_tests_nonzero_and_bitwise_not_uses_xor() -> None:
    @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
    def bool_and_bitnot(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        m, kk = x.size()
        _, n = w.size()
        out = torch.empty([m, n], dtype=torch.float32, device=x.device)
        for tm, tn in hl.tile([m, n]):
            acc = hl.zeros([tm, tn], dtype=torch.float32)
            for tk in hl.tile(kk):
                acc = torch.addmm(acc, x[tm, tk], w[tk, tn])
            b1 = acc.to(torch.bool).to(torch.float32)
            b2 = torch.logical_not(acc).to(torch.float32)
            bn = torch.bitwise_not(acc.to(torch.int32)).to(torch.float32)
            out[tm, tn] = b1 + b2 + bn
        return out

    x = torch.empty((256, 64), dtype=torch.bfloat16)
    w = torch.empty((64, 256), dtype=torch.bfloat16)
    _, code = _bind_and_codegen(bool_and_bitnot, (x, w))
    assert ".to(cutlass.Boolean)" not in code
    assert "!= 0.0" in code
    assert "^ cutlass.Int32(-1)" in code


def test_runtime_scalar_extremum_promotes_scalar_and_declines_colvec_and_int32_extremum() -> (
    None
):
    @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
    def scalar_max_mm(
        x: torch.Tensor, w: torch.Tensor, lo: torch.Tensor
    ) -> torch.Tensor:
        m, kk = x.size()
        _, n = w.size()
        out = torch.empty([m, n], dtype=torch.float32, device=x.device)
        for tm, tn in hl.tile([m, n]):
            acc = hl.zeros([tm, tn], dtype=torch.float32)
            for tk in hl.tile(kk):
                acc = torch.addmm(acc, x[tm, tk], w[tk, tn])
            out[tm, tn] = torch.maximum(acc, lo[()])
        return out

    @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
    def colvec_pow_mm(
        x: torch.Tensor, w: torch.Tensor, col: torch.Tensor
    ) -> torch.Tensor:
        m, kk = x.size()
        _, n = w.size()
        out = torch.empty([m, n], dtype=torch.float32, device=x.device)
        for tm, tn in hl.tile([m, n]):
            acc = hl.zeros([tm, tn], dtype=torch.float32)
            for tk in hl.tile(kk):
                acc = torch.addmm(acc, x[tm, tk], w[tk, tn])
            out[tm, tn] = torch.pow(torch.abs(acc) + 0.1, col[tm, tn])
        return out

    @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
    def int32_max_mm(
        x: torch.Tensor, w: torch.Tensor, a: torch.Tensor, b: torch.Tensor
    ) -> torch.Tensor:
        m, kk = x.size()
        _, n = w.size()
        out = torch.empty([m, n], dtype=torch.float32, device=x.device)
        for tm, tn in hl.tile([m, n]):
            acc = hl.zeros([tm, tn], dtype=torch.float32)
            for tk in hl.tile(kk):
                acc = torch.addmm(acc, x[tm, tk], w[tk, tn])
            out[tm, tn] = acc + torch.maximum(-a[tm, tn], -b[tm, tn]).to(torch.float32)
        return out

    x = torch.empty((256, 64), dtype=torch.bfloat16)
    w = torch.empty((64, 256), dtype=torch.bfloat16)
    lo = torch.empty((), dtype=torch.float32)
    _, code_max = _bind_and_codegen(scalar_max_mm, (x, w, lo))
    assert "cute.full(" in code_max
    assert "cute.where(" in code_max

    col = torch.empty((256, 1), dtype=torch.bfloat16).expand(256, 256)
    ai = torch.empty((256, 256), dtype=torch.int32)
    bi = torch.empty((256, 256), dtype=torch.int32)
    with cpu_target():
        for fn, fn_args in (
            (colvec_pow_mm, (x, w, col)),
            (int32_max_mm, (x, w, ai, bi)),
        ):
            bound = cpu_bind(fn, fn_args)
            graphs = bound.host_function.device_ir.graphs
            mma_nodes = [
                node
                for graph in graphs
                for node in graph.graph.nodes
                if node.op == "call_function"
                and node.target is torch.ops.aten.addmm.default
            ]
            assert len(mma_nodes) == 1
            with bound.env:
                assert analyze_tcgen05_matmul_store_chains(graphs, mma_nodes[0]) is None


def test_nested_colvec_fp8_where_and_int32_relu_declined_and_deep_where_iterative() -> (
    None
):
    """Nested column vectors, FP8 ``where`` selects, and signed ``int32``
    ``relu`` are declined cleanly; a 200-deep nested ``where`` diamond classifies
    and renders iteratively under the default recursion limit without raising
    ``RecursionError``."""

    @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
    def nested_colvec_pow(
        x: torch.Tensor, w: torch.Tensor, col: torch.Tensor
    ) -> torch.Tensor:
        m, kk = x.size()
        _, n = w.size()
        out = torch.empty([m, n], dtype=torch.float32, device=x.device)
        for tm, tn in hl.tile([m, n]):
            acc = hl.zeros([tm, tn], dtype=torch.float32)
            for tk in hl.tile(kk):
                acc = torch.addmm(acc, x[tm, tk], w[tk, tn])
            out[tm, tn] = torch.pow(torch.abs(acc) + 0.1, col[tm, tn] + 1.0)
        return out

    @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
    def nested_colvec_int8(
        x: torch.Tensor, w: torch.Tensor, col: torch.Tensor
    ) -> torch.Tensor:
        m, kk = x.size()
        _, n = w.size()
        out = torch.empty([m, n], dtype=torch.float32, device=x.device)
        for tm, tn in hl.tile([m, n]):
            acc = hl.zeros([tm, tn], dtype=torch.float32)
            for tk in hl.tile(kk):
                acc = torch.addmm(acc, x[tm, tk], w[tk, tn])
            out[tm, tn] = acc + torch.exp(col[tm, tn]).to(torch.int8).to(torch.float32)
        return out

    @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
    def colvec_where_mm(
        x: torch.Tensor, w: torch.Tensor, mask: torch.Tensor, col: torch.Tensor
    ) -> torch.Tensor:
        m, kk = x.size()
        _, n = w.size()
        out = torch.empty([m, n], dtype=x.dtype, device=x.device)
        for tm, tn in hl.tile([m, n]):
            acc = hl.zeros([tm, tn], dtype=torch.float32)
            for tk in hl.tile(kk):
                acc = torch.addmm(acc, x[tm, tk], w[tk, tn])
            out[tm, tn] = (acc * torch.where(mask[tm, tn], col[tm, tn], 0.0)).to(
                x.dtype
            )
        return out

    @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
    def fp8_where_mm(
        x: torch.Tensor, w: torch.Tensor, mask: torch.Tensor
    ) -> torch.Tensor:
        m, kk = x.size()
        _, n = w.size()
        out = torch.empty([m, n], dtype=x.dtype, device=x.device)
        for tm, tn in hl.tile([m, n]):
            acc = hl.zeros([tm, tn], dtype=torch.float32)
            for tk in hl.tile(kk):
                acc = torch.addmm(acc, x[tm, tk], w[tk, tn])
            out[tm, tn] = torch.where(
                mask[tm, tn], acc.to(torch.float8_e4m3fn), 0.0
            ).to(x.dtype)
        return out

    @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
    def int32_relu_mm(
        x: torch.Tensor, w: torch.Tensor, a: torch.Tensor
    ) -> torch.Tensor:
        m, kk = x.size()
        _, n = w.size()
        out = torch.empty([m, n], dtype=torch.float32, device=x.device)
        for tm, tn in hl.tile([m, n]):
            acc = hl.zeros([tm, tn], dtype=torch.float32)
            for tk in hl.tile(kk):
                acc = torch.addmm(acc, x[tm, tk], w[tk, tn])
            out[tm, tn] = acc + torch.relu(a[tm, tn]).to(torch.float32)
        return out

    @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
    def deep200_where_diamond(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        m, kk = x.size()
        _, n = w.size()
        out = torch.empty([m, n], dtype=x.dtype, device=x.device)
        for tm, tn in hl.tile([m, n]):
            acc = hl.zeros([tm, tn], dtype=torch.float32)
            for tk in hl.tile(kk):
                acc = torch.addmm(acc, x[tm, tk], w[tk, tn])
            v = acc
            for _step in hl.static_range(200):
                v = torch.where(acc > 0.0, v, 0.0)
            out[tm, tn] = (v + acc).to(x.dtype)
        return out

    x = torch.empty((256, 64), dtype=torch.bfloat16)
    w = torch.empty((64, 256), dtype=torch.bfloat16)
    col = torch.empty((256, 1), dtype=torch.float32).expand(256, 256)
    mask = torch.empty((256, 256), dtype=torch.bool)
    ai = torch.empty((256, 256), dtype=torch.int32)

    with cpu_target():
        for fn, fn_args in (
            (nested_colvec_pow, (x, w, col)),
            (nested_colvec_int8, (x, w, col)),
            (colvec_where_mm, (x, w, mask, col)),
            (fp8_where_mm, (x, w, mask)),
            (int32_relu_mm, (x, w, ai)),
        ):
            bound = cpu_bind(fn, fn_args)
            graphs = bound.host_function.device_ir.graphs
            mma_nodes = [
                node
                for graph in graphs
                for node in graph.graph.nodes
                if node.op == "call_function"
                and node.target is torch.ops.aten.addmm.default
            ]
            assert len(mma_nodes) == 1
            with bound.env:
                assert analyze_tcgen05_matmul_store_chains(graphs, mma_nodes[0]) is None

    _, deep_code = _bind_and_codegen(deep200_where_diamond, (x, w))
    assert "cute.gemm(" in deep_code
    assert deep_code.count("cute.where(") >= 200


def test_fanout_shared_prefix_compares_2000_deep_chains_without_recursion_error() -> (
    None
):
    """Flat structurally-interned ``_chain_key`` records compare two independent
    2,000-deep chains without hitting CPython's tuple-comparison recursion limit
    and stay independent of Python object sharing."""
    graph = torch.fx.Graph()
    mask_load = graph.placeholder("mask_load")

    def build_deep_chain(depth: int) -> Tcgen05UnaryEpilogueChain:
        cond = _AuxiliaryTensorLoadExpr(
            load_node=mask_load, broadcast_axis=None, template="{aux}"
        )
        cur: object = _CurrentTensorExpr()
        for _ in range(depth):
            cur = _SelectTensorExpr(condition=cond, on_true=cur, on_false=0.0)  # type: ignore[arg-type]
        return Tcgen05UnaryEpilogueChain(
            steps=(_AuxiliaryTensorExprStep(expr=cur),)  # type: ignore[arg-type]
        )

    first = build_deep_chain(2000)
    second = build_deep_chain(2000)
    third = build_deep_chain(1999)
    assert shared_prefix(first, second, torch.bfloat16, torch.float32) == (
        1,
        False,
        False,
    )
    assert shared_prefix(first, third, torch.bfloat16, torch.float32) is None

    # Shared vs distinct equal subexpressions must produce identical keys.
    op = _UnaryOp(op_name="neg", template="(-({inner}))")
    shared_u = _UnaryTensorExpr(step=op, operand=_CurrentTensorExpr())
    shared_chain = Tcgen05UnaryEpilogueChain(
        steps=(
            _AuxiliaryTensorExprStep(
                expr=_BinaryTensorExpr("add", "{lhs} + {rhs}", shared_u, shared_u)
            ),
        )
    )
    split_chain = Tcgen05UnaryEpilogueChain(
        steps=(
            _AuxiliaryTensorExprStep(
                expr=_BinaryTensorExpr(
                    "add",
                    "{lhs} + {rhs}",
                    _UnaryTensorExpr(step=op, operand=_CurrentTensorExpr()),
                    _UnaryTensorExpr(step=op, operand=_CurrentTensorExpr()),
                )
            ),
        )
    )
    assert _chain_key(shared_chain) == _chain_key(split_chain)


def test_trunc_float_div_declined_and_bool_ordered_compare_avoids_signed_i1() -> None:
    """Float truncating division declines the fused approximate-div path, and
    two-bool ordered comparisons / maximum / minimum use boolean algebra rather
    than CuTe's signed 1-bit cmpi."""

    @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
    def _trunc_div_mm(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        m, k = x.size()
        _, n = w.size()
        out = torch.empty([m, n], dtype=x.dtype, device=x.device)
        for tm, tn in hl.tile([m, n]):
            acc = hl.zeros([tm, tn], dtype=torch.float32)
            for tk in hl.tile(k):
                acc = torch.addmm(acc, x[tm, tk], w[tk, tn])
            out[tm, tn] = torch.div(acc, 33.0, rounding_mode="trunc").to(x.dtype)
        return out

    @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
    def _bool_cmp_max_mm(
        x: torch.Tensor, w: torch.Tensor, m0: torch.Tensor, m1: torch.Tensor
    ) -> torch.Tensor:
        m, k = x.size()
        _, n = w.size()
        out = torch.empty([m, n], dtype=x.dtype, device=x.device)
        for tm, tn in hl.tile([m, n]):
            acc = hl.zeros([tm, tn], dtype=torch.float32)
            for tk in hl.tile(k):
                acc = torch.addmm(acc, x[tm, tk], w[tk, tn])
            a = acc > 0.0
            b = m0[tm, tn]
            c = torch.gt(a, b) | torch.maximum(a, m1[tm, tn]) | torch.minimum(a, b)
            out[tm, tn] = torch.where(c, acc, 0.0).to(x.dtype)
        return out

    x = torch.empty((256, 64), dtype=torch.bfloat16)
    w = torch.empty((64, 256), dtype=torch.bfloat16)
    m0 = torch.empty((256, 256), dtype=torch.bool)
    m1 = torch.empty((256, 256), dtype=torch.bool)
    with tcgen05_target(), forbid_cuda_work():
        b_div = _trunc_div_mm._bind_isolated((x, w))
        # Must NOT fuse truncating float division through approximate truediv.
        graphs = b_div.host_function.device_ir.graphs
        mma_node = next(
            n
            for g in graphs
            for n in g.graph.nodes
            if n.op == "call_function" and n.target is torch.ops.aten.addmm.default
        )
        with b_div.env:
            assert analyze_tcgen05_matmul_store_chains(graphs, mma_node) is None
        assert not b_div.config_spec.tcgen05.search_enabled
        assert "out.iterator" in b_div.to_code(b_div.config_spec.default_config())

        b_bool = _bool_cmp_max_mm._bind_isolated((x, w, m0, m1))
        cfg = b_bool.config_spec.default_config()
        code_bool = b_bool.to_code(cfg)
        assert "tcgen05_tma_store" in code_bool
        assert "== False" in code_bool
        assert " | " in code_bool
        assert " & " in code_bool
