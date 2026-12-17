from __future__ import annotations

import importlib.util
from typing import Any
from unittest.mock import patch

import pytest
import torch

import helion
from helion._testing import DEVICE
from helion._testing import skipUnlessCuteAvailable
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import forbid_native_compile
from helion._testing.cute_codegen import mock_cuda_unavailable
import helion.language as hl

pytestmark = pytest.mark.cpu_only

# CuTe's generated launcher resolves kernel annotations and DSL primitives in
# module globals. Keep these optional imports available there while allowing
# the pure AST tests in this file to run without the SDK.
if importlib.util.find_spec("cutlass") is not None:
    import cutlass
    import cutlass.cute as cute


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _quantize_rows(x: torch.Tensor, dtype: torch.dtype, limit: int) -> torch.Tensor:
    rows, width = x.shape
    out = torch.empty(x.shape, dtype=dtype, device=x.device)
    for row in hl.tile(rows):
        columns = hl.arange(width)
        data = x[row, columns].float()
        maximum = torch.clamp(data.abs().amax(-1), min=1)
        encoded = (data / maximum[:, None]).to(dtype)
        if limit >= width:
            out[row, columns] = encoded
        else:
            hl.store(out, [row, columns], encoded, extra_mask=columns[None, :] < limit)
    return out


def _config(bound: Any, vec_width: int) -> helion.Config:
    (reduction,) = [
        block.block_id for block in bound.env.block_sizes if block.reduction
    ]
    spec = bound.config_spec
    return helion.Config(
        block_sizes=[16],
        num_threads=[
            32 // vec_width if block == reduction else 8
            for block in spec.num_threads.valid_block_ids()
        ],
        cute_vector_widths=[
            vec_width if block == reduction else 1
            for block in spec.cute_vector_widths.valid_block_ids()
        ],
        cute_lane_layouts=[
            "strided" if block == reduction else "blocked"
            for block in spec.cute_lane_layouts.valid_block_ids()
        ],
    )


@pytest.mark.parametrize("dtype", [torch.float8_e4m3fn, torch.float8_e5m2])
@pytest.mark.parametrize("vec_width", [2, 4, 8, 16])
def test_persistent_row_store_is_one_fp8_packet(
    dtype: torch.dtype, vec_width: int
) -> None:
    # A partial outer row tile must predicate the packet as a whole.
    args = (torch.empty((37, 32), dtype=torch.bfloat16), dtype, hl.constexpr(32))
    with mock_cuda_unavailable(), forbid_native_compile():
        bound = cpu_bind(_quantize_rows, args)
        code = bound.to_code(_config(bound, vec_width))
    helper = (
        "_cute_store_fp8e4m3fn_vec"
        if dtype is torch.float8_e4m3fn
        else "_cute_store_fp8e5m2_vec"
    )
    assert code.count(f"{helper}(") == 1, code
    assert "_helion_persistent_branch_vec_store" not in code, code
    assert ".store(cutlass.Float8" not in code, code
    # The packet collects the unconverted lanes; the helper converts them.
    assert "= cutlass.Float8" not in code, code


@pytest.mark.parametrize("limit", [16, 17])
def test_lane_mask_keeps_partial_packet_stores(limit: int) -> None:
    args = (
        torch.empty((37, 32), dtype=torch.bfloat16),
        torch.float8_e4m3fn,
        hl.constexpr(limit),
    )
    with mock_cuda_unavailable(), forbid_native_compile():
        bound = cpu_bind(_quantize_rows, args)
        code = bound.to_code(_config(bound, 8))
    assert "_helion_persistent_branch_vec_store" not in code, code
    # An explicit lane mask retains scalar stores, even at a packet boundary.
    assert "_cute_store_fp8e4m3fn_vec(" not in code, code
    assert ".store(cutlass.Float8E4M3FN(" in code, code


@pytest.mark.parametrize("dtype_name", ["Float8E4M3FN", "Float8E5M2"])
@pytest.mark.parametrize("source_dtype_name", ["Float32", "Float16", "BFloat16"])
def test_float_helper_emits_vector_conversion_and_integer_packet(
    dtype_name: str, source_dtype_name: str
) -> None:
    cutlass = pytest.importorskip("cutlass")
    from cutlass._mlir.dialects import arith

    from helion._compiler.cute import vec_utils
    from helion._compiler.cute._mlir_compat import ir

    helper = (
        vec_utils.store_fp8e4m3fn_vec
        if dtype_name == "Float8E4M3FN"
        else vec_utils.store_fp8e5m2_vec
    )
    stored = []
    with ir.Context(), ir.Location.unknown():
        module = ir.Module.create()
        source_dtype = getattr(cutlass, source_dtype_name)
        with (
            ir.InsertionPoint(module.body),
            patch.object(
                vec_utils.cute.arch,
                "store",
                side_effect=lambda pointer, value: stored.append(value),
            ),
        ):
            values = [
                source_dtype(
                    arith.constant(
                        source_dtype.mlir_type,
                        ir.FloatAttr.get(source_dtype.mlir_type, value),
                    )
                )
                for value in (0.0, -0.0, 1.0625, -1.0625)
            ]
            helper(None, values)
        source = str(module)
        assert f"vector<4x{source_dtype.mlir_type}>" in source
        assert "arith.truncf" in source
        assert f"vector<4x{getattr(cutlass, dtype_name).mlir_type}>" in source
        assert len(stored) == 1 and type(stored[0]) is cutlass.Uint32


@skipUnlessCuteAvailable("requires the supported CuTe DSL")
@pytest.mark.parametrize(
    ("lanes", "stored_type"),
    [(2, "i16"), (4, "i32"), (8, "i64"), (16, "vector<2xi64>")],
)
def test_byte_packets_store_exactly_their_lane_bytes(
    lanes: int, stored_type: str
) -> None:
    cutlass = pytest.importorskip("cutlass")
    from cutlass._mlir.dialects import arith

    from helion._compiler.cute import vec_utils
    from helion._compiler.cute._mlir_compat import ir

    stored = []
    with ir.Context(), ir.Location.unknown():
        module = ir.Module.create()
        with (
            ir.InsertionPoint(module.body),
            patch.object(
                vec_utils.cute.arch,
                "store",
                side_effect=lambda pointer, value: stored.append(value),
            ),
        ):
            # Float64 lanes convert one at a time and pack the bytes.
            values = [
                cutlass.Float64(
                    arith.constant(
                        cutlass.Float64.mlir_type,
                        ir.FloatAttr.get(cutlass.Float64.mlir_type, 1.0),
                    )
                )
                for _ in range(lanes)
            ]
            vec_utils.store_fp8e4m3fn_vec(None, values)
        (value,) = stored
        raw = value if isinstance(value, ir.Value) else value.ir_value()
        assert str(raw.type) == stored_type


@skipUnlessCuteAvailable("requires the supported CuTe DSL")
def test_fp64_helper_keeps_scalar_conversion_precision() -> None:
    cutlass = pytest.importorskip("cutlass")
    from cutlass._mlir.dialects import arith

    from helion._compiler.cute import vec_utils
    from helion._compiler.cute._mlir_compat import ir

    with ir.Context(), ir.Location.unknown():
        module = ir.Module.create()
        with ir.InsertionPoint(module.body), patch.object(vec_utils.cute.arch, "store"):
            values = [
                cutlass.Float64(
                    arith.constant(
                        cutlass.Float64.mlir_type,
                        ir.FloatAttr.get(cutlass.Float64.mlir_type, 1.0625),
                    )
                )
                for _ in range(2)
            ]
            vec_utils.store_fp8e4m3fn_vec(None, values)
        source = str(module)
        assert "vector<" not in source
        assert source.count("arith.truncf") == 2
        assert "f64 to f8E4M3FN" in source


@skipUnlessCuteAvailable("requires the supported CuTe DSL")
@pytest.mark.parametrize(
    ("dtype_name", "midpoint", "rounded"),
    [("Float8E4M3FN", 1.0625, 1.125), ("Float8E5M2", 1.125, 1.25)],
)
@pytest.mark.parametrize("source_dtype_name", ["Float32", "Float16", "BFloat16"])
def test_literal_fp32_helper_keeps_direct_fp8_rounding(
    dtype_name: str, midpoint: float, rounded: float, source_dtype_name: str
) -> None:
    cutlass = pytest.importorskip("cutlass")

    from helion._compiler.cute import vec_utils
    from helion._compiler.cute._mlir_compat import ir

    helper = (
        vec_utils.store_fp8e4m3fn_vec
        if dtype_name == "Float8E4M3FN"
        else vec_utils.store_fp8e5m2_vec
    )
    stored_lanes = []
    with ir.Context(), ir.Location.unknown():
        module = ir.Module.create()
        with (
            ir.InsertionPoint(module.body),
            patch.object(
                vec_utils,
                "store_u8_vec",
                side_effect=lambda pointer, values, **_: stored_lanes.extend(values),
            ),
        ):
            value = midpoint + 2.0**-26
            source_dtype = getattr(cutlass, source_dtype_name)
            helper(None, [source_dtype(value), source_dtype(-value)])
            # Uint8 lanes bitcast the FP8 constants emitted by the scalar
            # constructor. Materializing the wrapper as FP32 instead rounds
            # back to the exact midpoint, which then rounds down in FP8.
            actual = [
                ir.FloatAttr(
                    byte.value.owner.operands[0].owner.attributes["value"]
                ).value
                for byte in stored_lanes
            ]
        assert actual == [rounded, -rounded]
        source = str(module)
        assert "f32" not in source
        assert "arith.truncf" not in source


@skipUnlessCuteAvailable("requires the supported CuTe DSL")
@pytest.mark.parametrize("source_dtype", ["bf16", "f16"])
@pytest.mark.parametrize("destination_dtype", ["f8E4M3FN", "f8E5M2"])
def test_half_scalar_and_vector_lower_to_same_native_rounding(
    source_dtype: str, destination_dtype: str
) -> None:
    pytest.importorskip("cutlass")
    from cutlass._mlir import passmanager

    from helion._compiler.cute._mlir_compat import ir

    # Keep both conversions live through byte stores. The CPU lowering does
    # not create a CUDA context, load a GPU module or execute either kernel.
    with ir.Context(), ir.Location.unknown():
        module = ir.Module.parse(
            f"""
module {{
  gpu.module @kernels {{
    gpu.func @kernel(%x: {source_dtype}, %v: vector<4x{source_dtype}>, %out: !llvm.ptr<1>) kernel {{
      %a = arith.truncf %x : {source_dtype} to {destination_dtype}
      %b = arith.truncf %v : vector<4x{source_dtype}> to vector<4x{destination_dtype}>
      %ia = arith.bitcast %a : {destination_dtype} to i8
      %ib = vector.bitcast %b : vector<4x{destination_dtype}> to vector<1xi32>
      llvm.store %ia, %out : i8, !llvm.ptr<1>
      llvm.store %ib, %out : vector<1xi32>, !llvm.ptr<1>
      gpu.return
    }}
  }}
}}
"""
        )
        manager: Any = passmanager
        manager.PassManager.parse(
            "builtin.module(nvvm-attach-target{chip=sm_100},core-to-llvm-prepare,"
            "one-shot-convert-to-llvm{index-bitwidth=64})"
        ).run(module.operation)
        # CuTe 4.8.1 uses nvvm.convert operations. Their pretty printer omits
        # default rounding/saturation attributes, so inspect the generic form.
        source = module.operation.get_asm(print_generic_op_form=True)
        conversion_source = "f16" if source_dtype == "f16" else "f32"
        conversion_op = f'"nvvm.convert.{conversion_source}x2.to.f8x2"'
        conversions = [line for line in source.splitlines() if conversion_op in line]
        assert len(conversions) >= 2
        assert all("rn>" in line and "satfinite>" in line for line in conversions)
        assert all(f"dstTy = {destination_dtype}" in line for line in conversions)
        if source_dtype == "bf16":
            # Current CUTLASS first widens BF16 exactly to FP32. A later
            # direct-BF16 instruction path must preserve this scalar contract.
            assert "bf16 to f32" in str(module)
            assert "vector<4xbf16> to vector<4xf32>" in str(module)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _convert_rows(
    x: torch.Tensor, dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor]:
    output = torch.empty(x.shape, dtype=dtype, device=x.device)
    maxima = torch.empty((x.size(0),), dtype=torch.float32, device=x.device)
    for row in hl.tile(x.size(0)):
        columns = hl.arange(x.size(1))
        values = x[row, columns]
        maxima[row] = values.abs().amax(-1)
        output[row, columns] = values.to(dtype)
    return output, maxima


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@skipUnlessCuteAvailable("requires CuTe DSL")
@pytest.mark.parametrize("dtype", [torch.float8_e4m3fn, torch.float8_e5m2])
@pytest.mark.parametrize("vec_width", [2, 4, 8, 16])
def test_cuda_fp8_conversion_packets_match_scalar(
    dtype: torch.dtype, vec_width: int
) -> None:
    values = torch.tensor(
        [
            0.0,
            -0.0,
            2.0**-10,
            -(2.0**-10),
            2.0**-17,
            -(2.0**-17),
            448.0,
            -448.0,
            57344.0,
            -57344.0,
            float("inf"),
            -float("inf"),
            float("nan"),
            -float("nan"),
        ],
        dtype=torch.float32,
    )

    def with_neighbors(boundaries: tuple[float, ...]) -> torch.Tensor:
        points = []
        for boundary in boundaries:
            point = torch.tensor(boundary, dtype=torch.float32)
            points += [
                torch.nextafter(point, torch.tensor(-float("inf"))),
                point,
                torch.nextafter(point, torch.tensor(float("inf"))),
            ]
        points_tensor = torch.stack(points)
        return torch.cat((points_tensor, -points_tensor))

    # An exact E4M3FN midpoint and the E4M3FN/E5M2 overflow boundaries, each
    # with its neighboring FP32 values and both signs.
    values = torch.cat((values, with_neighbors((1.0625, 464.0, 61440.0))))
    assert values.numel() == 32
    # E5M2 midpoints: a normal one and two between subnormals.
    ties = with_neighbors((1.125, 3 * 2.0**-17, 7 * 2.0**-17))
    ties = torch.cat((ties, torch.zeros(32 - ties.numel())))
    x = torch.stack((values, ties)).repeat(19, 1)[:37].to(DEVICE)
    args = (x, dtype)
    # Isolated bindings keep each pinned configuration independent.
    scalar_bound = _convert_rows._bind_isolated(args)
    scalar, scalar_maxima = scalar_bound.compile_config(_config(scalar_bound, 1))(*args)
    packet_bound = _convert_rows._bind_isolated(args)
    packet, packet_maxima = packet_bound.compile_config(
        _config(packet_bound, vec_width)
    )(*args)
    assert torch.equal(packet.view(torch.uint8), scalar.view(torch.uint8))
    # CuTe's cvt.rn.satfinite saturates finite overflow and infinities, and
    # canonicalizes both NaN signs to 0x7f, for both formats. PyTorch's cast
    # differs by format and version, so spell those bytes out in the oracle.
    maximum = torch.finfo(dtype).max
    reference_bytes = torch.where(
        torch.isnan(x),
        0x7F,
        x.clamp(-maximum, maximum).to(dtype).view(torch.uint8),
    ).to(torch.uint8)
    assert torch.equal(packet.view(torch.uint8), reference_bytes)
    torch.testing.assert_close(
        packet_maxima, scalar_maxima, rtol=0, atol=0, equal_nan=True
    )


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@skipUnlessCuteAvailable("requires CuTe DSL")
@pytest.mark.parametrize("source_dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("destination_dtype", [torch.float8_e4m3fn, torch.float8_e5m2])
@pytest.mark.parametrize("vec_width", [2, 4, 8, 16])
def test_cuda_half_packet_conversion_matches_every_scalar_encoding(
    source_dtype: torch.dtype, destination_dtype: torch.dtype, vec_width: int
) -> None:
    from helion._compiler.cute import vec_utils
    from helion.runtime import default_cute_launcher

    destination = (
        cutlass.Float8E4M3FN
        if destination_dtype is torch.float8_e4m3fn
        else cutlass.Float8E5M2
    )
    helper = (
        vec_utils.store_fp8e4m3fn_vec
        if destination_dtype is torch.float8_e4m3fn
        else vec_utils.store_fp8e5m2_vec
    )

    @cute.kernel
    def convert(inputs: cute.Tensor, output: cute.Tensor, packed: cutlass.Constexpr):
        base = (
            cutlass.Int32(cute.arch.block_idx()[0]) * (128 * vec_width)
            + cutlass.Int32(cute.arch.thread_idx()[0]) * vec_width
        )
        if packed:
            values = []
            for lane in cutlass.range_constexpr(vec_width):
                values.append(inputs[base + lane])
            helper(output.iterator + base, values)
        else:
            for lane in cutlass.range_constexpr(vec_width):
                output[base + lane] = destination(inputs[base + lane]).bitcast(
                    cutlass.Uint8
                )

    # All 65,536 source encodings cover every rounding transition, signed
    # zero, subnormal, finite overflow, infinity, and NaN sign/payload.
    x = (
        torch.arange(65536, dtype=torch.int32, device=DEVICE)
        .to(torch.uint16)
        .view(source_dtype)
    )
    original = torch.empty_like(x, dtype=torch.uint8)
    packed = torch.empty_like(original)
    grid = (x.numel() // (128 * vec_width),)
    default_cute_launcher(convert, grid, x, original, False, block=(128, 1, 1))
    default_cute_launcher(convert, grid, x, packed, True, block=(128, 1, 1))
    assert torch.equal(packed, original)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _quantize_twice(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    first = torch.empty(x.shape, dtype=torch.float8_e4m3fn, device=x.device)
    second = torch.empty(x.shape, dtype=torch.float8_e5m2, device=x.device)
    for row in hl.tile(x.size(0)):
        columns = hl.arange(x.size(1))
        data = x[row, columns].float()
        scaled = data / torch.clamp(data.abs().amax(-1), min=1)[:, None]
        first[row, columns] = scaled.to(torch.float8_e4m3fn)
        second[row, columns] = (scaled * 2).to(torch.float8_e5m2)
    return first, second


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@skipUnlessCuteAvailable("requires CuTe DSL")
@pytest.mark.parametrize("vec_width", [2, 4, 8, 16])
def test_cuda_second_and_per_lane_fp8_packets_match_scalar(vec_width: int) -> None:
    # Every FP8 store of a row loop gets its own packet, and Float64 lanes
    # take the per-lane conversion; both must store exactly their own bytes.
    x = torch.randn((37, 32), dtype=torch.bfloat16, device=DEVICE) * 8
    scalar_bound = _quantize_twice._bind_isolated((x,))
    expected = scalar_bound.compile_config(_config(scalar_bound, 1))(x)
    packet_bound = _quantize_twice._bind_isolated((x,))
    config = _config(packet_bound, vec_width)
    code = packet_bound.to_code(config)
    assert code.count("_cute_store_fp8e4m3fn_vec(") == 1, code
    assert code.count("_cute_store_fp8e5m2_vec(") == 1, code
    actual = packet_bound.compile_config(config)(x)
    for result, reference in zip(actual, expected, strict=True):
        assert torch.equal(result.view(torch.uint8), reference.view(torch.uint8))

    wide = x.double()
    args = (wide, torch.float8_e4m3fn)
    scalar_bound = _convert_rows._bind_isolated(args)
    scalar, _ = scalar_bound.compile_config(_config(scalar_bound, 1))(*args)
    packet_bound = _convert_rows._bind_isolated(args)
    config = _config(packet_bound, vec_width)
    assert "_cute_store_fp8e4m3fn_vec(" in packet_bound.to_code(config)
    packet, _ = packet_bound.compile_config(config)(*args)
    assert torch.equal(packet.view(torch.uint8), scalar.view(torch.uint8))


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _quantize_tile_2d(x: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    rows, cols = x.shape
    out = torch.empty([rows, cols], dtype=dtype, device=x.device)
    for tile_m, tile_n in hl.tile([rows, cols]):
        g = x[tile_m, tile_n].to(torch.float32)
        out[tile_m, tile_n] = torch.clamp(g, -448.0, 448.0).to(dtype)
    return out


@helion.kernel(
    backend="cute",
    static_shapes=True,
    autotune_effort="none",
    ignore_warnings=[helion.exc.FastMathUnused],
)
def _quantize_rows_two_tile_loops(
    y: torch.Tensor, dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor]:
    rows, cols = y.shape
    q = torch.empty([rows, cols], dtype=dtype, device=y.device)
    s_out = torch.empty([rows, 1], dtype=torch.float32, device=y.device)
    for tile_m in hl.tile(rows):
        rmax = hl.zeros([tile_m], dtype=torch.float32)
        for tile_n in hl.tile(cols):
            rmax = torch.maximum(
                rmax, torch.amax(torch.abs(y[tile_m, tile_n].to(torch.float32)), 1)
            )
        s = torch.clamp_min(rmax, 1e-12) / 448.0
        s_out[tile_m, 0] = s
        for tile_n in hl.tile(cols):
            g = y[tile_m, tile_n].to(torch.float32)
            q[tile_m, tile_n] = torch.clamp(g / s[:, None], -448.0, 448.0).to(dtype)
    return q, s_out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _copy_fp8_tile_2d(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    rows, cols = x.shape
    for tile_m, tile_n in hl.tile([rows, cols]):
        out[tile_m, tile_n] = x[tile_m, tile_n]
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _quantize_rolled_reduction(x: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    rows, cols = x.shape
    out = torch.empty([rows, cols], dtype=dtype, device=x.device)
    for tile_m in hl.tile(rows):
        data = x[tile_m, :].to(torch.float32)
        maximum = torch.clamp(data.abs().amax(-1), min=1.0)
        out[tile_m, :] = (data / maximum[:, None]).to(dtype)
    return out


def _tile_2d_config(vec_width: int, *, store_policy: str = "default") -> helion.Config:
    return helion.Config(
        block_sizes=[1, 128],
        num_threads=[1, 128 // max(vec_width, 1)],
        cute_vector_widths=[1, vec_width],
        cute_lane_layouts=["blocked", "strided"],
        cute_store_policy=store_policy,
    )


@pytest.mark.parametrize(
    ("dtype", "vec_width"),
    [
        (torch.float8_e4m3fn, 2),
        (torch.float8_e4m3fn, 4),
        (torch.float8_e4m3fn, 8),
        (torch.float8_e4m3fn, 16),
        (torch.float8_e5m2, 4),
        (torch.float8_e5m2, 8),
        (torch.float8_e5m2, 16),
    ],
)
def test_tile_unroll_fp8_store_is_one_packet(
    dtype: torch.dtype, vec_width: int
) -> None:
    args = (torch.empty((37, 128), dtype=torch.bfloat16), dtype)
    with mock_cuda_unavailable(), forbid_native_compile():
        bound = cpu_bind(_quantize_tile_2d, args)
        code = bound.to_code(_tile_2d_config(vec_width))
    helper = (
        "_cute_store_fp8e4m3fn_vec"
        if dtype is torch.float8_e4m3fn
        else "_cute_store_fp8e5m2_vec"
    )
    assert code.count(f"{helper}(") == 1, code
    assert ".store(cutlass.Float8" not in code, code
    # The list collects the unconverted FP32 lane values so ``_store_fp8_vec``
    # lowers one vector ``arith.truncf`` instead of per-lane bitcast + shift-OR.
    assert ".append(cutlass.Float8" not in code, code


def test_tile_unroll_fp8_store_streaming_policy_gates_on_16_bytes() -> None:
    args = (torch.empty((32, 256), dtype=torch.bfloat16), torch.float8_e4m3fn)
    with mock_cuda_unavailable(), forbid_native_compile():
        bound = cpu_bind(_quantize_tile_2d, args)
        # 16-byte FP8 packet rewrites under streaming store policy; 8-byte stays plain.
        stream16 = bound.to_code(_tile_2d_config(16, store_policy="streaming"))
        assert "_cute_store_fp8e4m3fn_vec_streaming(" in stream16, stream16
        stream8 = bound.to_code(_tile_2d_config(8, store_policy="streaming"))
        assert "_cute_store_fp8e4m3fn_vec(" in stream8, stream8
        assert "_cute_store_fp8e4m3fn_vec_streaming(" not in stream8, stream8


def test_resident_two_tile_loop_fp8_row_quant_packs_store_and_reuses_packets() -> None:
    args = (torch.empty((64, 512), dtype=torch.bfloat16), torch.float8_e4m3fn)
    with (
        mock_cuda_unavailable(),
        forbid_native_compile(),
        patch(
            "helion._compiler.cute.thread_budget.shared_memory_budget_bytes",
            return_value=232448,
        ),
    ):
        bound = cpu_bind(_quantize_rows_two_tile_loops, args)
        cfg = helion.Config(
            block_sizes=[1, 512, 512],
            num_threads=[1, 64, 64],
            cute_vector_widths=[1, 8, 8],
            cute_lane_layouts=["blocked", "strided", "strided"],
            cute_reduction_sequence="scalar",
        )
        code = bound.to_code(cfg)
    assert "_one_trip_packets_" in code, code
    assert code.count("_cute_store_fp8e4m3fn_vec(") == 1, code
    assert ".store(cutlass.Float8" not in code, code


@pytest.mark.parametrize(
    ("dtype", "rows", "cols", "expect_packet"),
    [
        (torch.float8_e4m3fn, 16, 256, True),
        (torch.float8_e5m2, 16, 256, True),
        (torch.float8_e4m3fn, 1, 260, True),
        (torch.float8_e4m3fn, 16, 260, False),
    ],
)
def test_looped_reduction_fp8_store_is_one_packet(
    dtype: torch.dtype, rows: int, cols: int, expect_packet: bool
) -> None:
    args = (torch.empty((rows, cols), dtype=torch.bfloat16), dtype)
    with mock_cuda_unavailable(), forbid_native_compile():
        bound = cpu_bind(_quantize_rolled_reduction, args)
        spec = bound.config_spec
        (reduction,) = [
            block.block_id for block in bound.env.block_sizes if block.reduction
        ]
        row_block = min(4, rows)
        cfg = helion.Config(
            block_sizes=[row_block],
            reduction_loops=[128],
            num_threads=[
                16 if block == reduction else row_block
                for block in spec.num_threads.valid_block_ids()
            ],
            cute_vector_widths=[
                8 if block == reduction else 1
                for block in spec.cute_vector_widths.valid_block_ids()
            ],
            cute_lane_layouts=[
                "strided" if block == reduction else "blocked"
                for block in spec.cute_lane_layouts.valid_block_ids()
            ],
        )
        code = bound.to_code(cfg)
    helper = (
        "_cute_store_fp8e4m3fn_vec"
        if dtype is torch.float8_e4m3fn
        else "_cute_store_fp8e5m2_vec"
    )
    if expect_packet:
        assert code.count(f"{helper}(") == 1, code
        # Aligned straddling tail (rows=1, cols=260) keeps scalar tail fallback.
        if cols % 8 == 0:
            assert ".store(cutlass.Float8" not in code, code
        else:
            assert ".store(cutlass.Float8" in code, code
    else:
        # Row stride 260 is not 8-byte aligned; packet store stays scalar.
        assert f"{helper}(" not in code, code


def test_tile_fp8_e5m2_alignment_specialization_falls_back_on_misaligned_view() -> None:
    buf_x = torch.empty((16, 136), dtype=torch.float8_e5m2)
    buf_o = torch.empty((16, 136), dtype=torch.float8_e5m2)
    aligned_args = (buf_x[:, :128], buf_o[:, :128])
    misaligned_args = (buf_x[:, 1:129], buf_o[:, 1:129])
    with mock_cuda_unavailable(), forbid_native_compile():
        b_aligned = cpu_bind(_copy_fp8_tile_2d, aligned_args)
        c_aligned = b_aligned.to_code(_tile_2d_config(8))
        b_misaligned = cpu_bind(_copy_fp8_tile_2d, misaligned_args)
        c_misaligned = b_misaligned.to_code(_tile_2d_config(8))
    assert "_cute_store_fp8e5m2_vec(" in c_aligned, c_aligned
    assert "_cute_store_fp8e5m2_vec(" not in c_misaligned, c_misaligned


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _quantize_rolled_col_reduction(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    rows, cols = x.shape
    for tile_n in hl.tile(cols):
        data = x[:, tile_n].to(torch.float32)
        maximum = torch.clamp(data.abs().amax(0), min=1.0)
        out[:, tile_n] = (data / maximum[None, :]).to(out.dtype)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _copy_fp8_persistent_rows(
    x: torch.Tensor, out: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    rows, cols = x.shape
    sums = torch.empty([rows], dtype=torch.float32, device=x.device)
    for row in hl.tile(rows):
        columns = hl.arange(cols)
        vals = x[row, columns]
        sums[row] = vals.to(torch.float32).sum(-1)
        out[row, columns] = vals
    return out, sums


def test_looped_reduction_fp8_store_uses_actual_non_trailing_lane_axis() -> None:
    # Column-major [256, 16] tensors (strides (1, 256)) place the stride-1
    # reduction axis at subscript position 0 rather than ``len(index_exprs) - 1``.
    x = torch.empty((16, 256), dtype=torch.bfloat16).t()
    out = torch.empty((16, 256), dtype=torch.float8_e4m3fn).t()
    with mock_cuda_unavailable(), forbid_native_compile():
        bound = cpu_bind(_quantize_rolled_col_reduction, (x, out))
        spec = bound.config_spec
        (reduction,) = [
            block.block_id for block in bound.env.block_sizes if block.reduction
        ]
        cfg = helion.Config(
            block_sizes=[4],
            reduction_loops=[128],
            num_threads=[
                16 if block == reduction else 4
                for block in spec.num_threads.valid_block_ids()
            ],
            cute_vector_widths=[
                8 if block == reduction else 1
                for block in spec.cute_vector_widths.valid_block_ids()
            ],
            cute_lane_layouts=[
                "strided" if block == reduction else "blocked"
                for block in spec.cute_lane_layouts.valid_block_ids()
            ],
        )
        code = bound.to_code(cfg)
    assert code.count("_cute_store_fp8e4m3fn_vec(") == 1, code
    # The flush pointer must put ``reduction_lane_base_`` on dim 0 (stride[0]),
    # keeping ``indices_0`` on dim 1 (stride[1]).
    flush_line = next(
        line for line in code.splitlines() if "_cute_store_fp8e4m3fn_vec(" in line
    )
    assert "reduction_lane_base_" in flush_line.split("out.layout.stride[0]")[0], (
        flush_line
    )
    assert "indices_0" in flush_line.split("out.layout.stride[0]")[1], flush_line
    # The hoisted column-major load also places the lane base on dim 0.
    load_line = next(
        line
        for line in code.splitlines()
        if "x.iterator" in line and "VectorType.get([8]" in line
    )
    assert "x.layout.stride[0]" in load_line, load_line
    assert "_pipe_lane_base_" in load_line.split("x.layout.stride[0]")[0] or (
        "reduction_lane_base_" in load_line.split("x.layout.stride[0]")[0]
    ), load_line
    assert "indices_0" in load_line.split("x.layout.stride[0]")[1], load_line


def test_e4m3fn_load_copy_uses_bitcast_and_stays_packetized() -> None:
    x = torch.empty((16, 128), dtype=torch.float8_e4m3fn)
    out = torch.empty((16, 128), dtype=torch.float8_e4m3fn)
    with mock_cuda_unavailable(), forbid_native_compile():
        # Scalar & tile-unroll copy must bitcast raw Uint8 load bits (no uitofp).
        b_tile = cpu_bind(_copy_fp8_tile_2d, (x, out))
        c_scalar = b_tile.to_code(_tile_2d_config(1))
        assert ".bitcast(cutlass.Float8E4M3FN)" in c_scalar, c_scalar
        assert "cutlass.Float8E4M3FN(load)" not in c_scalar, c_scalar
        c_vec = b_tile.to_code(_tile_2d_config(8))
        assert "_cute_store_fp8e4m3fn_vec(" in c_vec, c_vec
        assert ".bitcast(cutlass.Float8E4M3FN)" in c_vec, c_vec
        assert "cutlass.Float8E4M3FN(load)" not in c_vec, c_vec

        # Persistent-reduction copy also stays packetized via `_fp8_lane_value`.
        b_pers = cpu_bind(
            _copy_fp8_persistent_rows,
            (x[:, :32].contiguous(), out[:, :32].contiguous()),
        )
        c_pers = b_pers.to_code(_config(b_pers, 8))
        assert "_cute_store_fp8e4m3fn_vec(" in c_pers, c_pers
        assert ".bitcast(cutlass.Float8E4M3FN)" in c_pers, c_pers


@pytest.mark.parametrize("dtype", [torch.float8_e4m3fn, torch.float8_e5m2])
def test_unversioned_aot_bundle_declines_input_fp8_store_packets(
    dtype: torch.dtype,
) -> None:
    x = torch.empty((16, 128), dtype=dtype)
    out = torch.empty((16, 128), dtype=dtype)
    helper = (
        "_cute_store_fp8e4m3fn_vec("
        if dtype is torch.float8_e4m3fn
        else "_cute_store_fp8e5m2_vec("
    )
    with mock_cuda_unavailable(), forbid_native_compile():
        # Input-backed output tensor declines tile FP8 store packets under
        # unversioned AOT for every width (alignment rests on input residue).
        b_in = cpu_bind(_copy_fp8_tile_2d, (x, out))
        assert helper in b_in.to_code(_tile_2d_config(8))
        b_in.config_spec.unversioned_aot_bundle = True
        for vw in (2, 4, 8, 16):
            assert helper not in b_in.to_code(_tile_2d_config(vw))

        # Fresh compiler-allocated output remains 256-byte aligned and keeps packets.
        b_alloc = cpu_bind(
            _quantize_tile_2d, (torch.empty((16, 128), dtype=torch.bfloat16), dtype)
        )
        b_alloc.config_spec.unversioned_aot_bundle = True
        assert helper in b_alloc.to_code(_tile_2d_config(8))

        # Persistent e5m2 store into an input tensor also declines under unversioned AOT.
        if dtype is torch.float8_e5m2:
            b_pers = cpu_bind(
                _copy_fp8_persistent_rows,
                (x[:, :32].contiguous(), out[:, :32].contiguous()),
            )
            assert helper in b_pers.to_code(_config(b_pers, 8))
            b_pers.config_spec.unversioned_aot_bundle = True
            assert helper not in b_pers.to_code(_config(b_pers, 8))


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@skipUnlessCuteAvailable("requires CuTe DSL")
@pytest.mark.parametrize(
    ("dtype", "vec_widths"),
    [
        (torch.float8_e4m3fn, (8, 16)),
        (torch.float8_e5m2, (8,)),
    ],
)
def test_cuda_tile_and_resident_fp8_packets_match_scalar(
    dtype: torch.dtype, vec_widths: tuple[int, ...]
) -> None:
    x = torch.randn((37, 512), dtype=torch.bfloat16, device=DEVICE) * 8
    # Compile each width-1 scalar reference once per dtype.
    scalar_tile = _quantize_tile_2d._bind_isolated((x, dtype))
    expected_tile = scalar_tile.compile_config(_tile_2d_config(1))(x, dtype)

    cfg_scalar_res = helion.Config(
        block_sizes=[1, 512, 512],
        num_threads=[1, 64, 64],
        cute_vector_widths=[1, 1, 1],
        cute_lane_layouts=["blocked", "strided", "strided"],
        cute_reduction_sequence="scalar",
    )
    scalar_res = _quantize_rows_two_tile_loops._bind_isolated((x, dtype))
    q_ref, s_ref = scalar_res.compile_config(cfg_scalar_res)(x, dtype)

    out_ref = torch.empty_like(q_ref)
    scalar_copy = _copy_fp8_tile_2d._bind_isolated((q_ref, out_ref))
    scalar_copy.compile_config(_tile_2d_config(1))(q_ref, out_ref)

    vec_tile = _quantize_tile_2d._bind_isolated((x, dtype))
    vec_res = _quantize_rows_two_tile_loops._bind_isolated((x, dtype))
    out_got = torch.empty_like(q_ref)
    vec_copy = _copy_fp8_tile_2d._bind_isolated((q_ref, out_got))
    for vec_width in vec_widths:
        actual_tile = vec_tile.compile_config(_tile_2d_config(vec_width))(x, dtype)
        assert torch.equal(
            actual_tile.view(torch.uint8), expected_tile.view(torch.uint8)
        )

        cfg_vec_res = helion.Config(
            block_sizes=[1, 512, 512],
            num_threads=[1, 512 // (vec_width * 2), 512 // (vec_width * 2)],
            cute_vector_widths=[1, vec_width, vec_width],
            cute_lane_layouts=["blocked", "strided", "strided"],
            cute_reduction_sequence="scalar",
        )
        q_got, s_got = vec_res.compile_config(cfg_vec_res)(x, dtype)
        assert torch.equal(q_got.view(torch.uint8), q_ref.view(torch.uint8))
        assert torch.equal(s_got, s_ref)

        out_got.zero_()
        vec_copy.compile_config(_tile_2d_config(vec_width))(q_ref, out_got)
        assert torch.equal(out_got.view(torch.uint8), out_ref.view(torch.uint8))
