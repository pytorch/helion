from __future__ import annotations

import contextlib
import io
import itertools
import os
from typing import Callable
import unittest
from unittest.mock import patch

import torch
from torch.testing._internal.common_utils import instantiate_parametrized_tests
from torch.testing._internal.common_utils import parametrize

from helion.runtime.settings import _get_backend

if _get_backend() in ("triton", "tileir"):
    import triton

import helion
from helion import _compat
from helion._compat import min_dot_size
from helion._compiler.cute.mma_support import get_cute_mma_support
from helion._testing import DEVICE
from helion._testing import HALF_DTYPE
from helion._testing import RefEagerTestBase
from helion._testing import TestCase
from helion._testing import code_and_output
from helion._testing import get_test_dot_precision
from helion._testing import in_ref_eager_mode
from helion._testing import is_cuda
from helion._testing import onlyBackends
from helion._testing import output_only
from helion._testing import skipIfCudaCapabilityLessThan
from helion._testing import skipIfFn
from helion._testing import skipIfNotTriton
from helion._testing import skipIfRefEager
from helion._testing import skipIfRocm
import helion.language as hl


@helion.kernel(
    config=helion.Config(block_sizes=[32, 32, 32]),
    dot_precision=get_test_dot_precision(),
)
def dot_kernel_acc_arg(
    x: torch.Tensor, y: torch.Tensor, acc_dtype: torch.dtype
) -> torch.Tensor:
    m, k = x.size()
    _, n = y.size()
    out = torch.empty([m, n], dtype=acc_dtype, device=x.device)

    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=acc_dtype)
        for tile_k in hl.tile(k):
            acc = hl.dot(x[tile_m, tile_k], y[tile_k, tile_n], acc=acc)
        out[tile_m, tile_n] = acc
    return out


@helion.kernel(
    config=helion.Config(block_sizes=[32, 32, 32]),
    dot_precision=get_test_dot_precision(),
)
def dot_kernel_no_acc_arg(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    m, k = x.size()
    _, n = y.size()
    if x.dtype == torch.int8:
        acc_dtype = torch.int32
    else:
        acc_dtype = torch.float32
    out = torch.empty([m, n], dtype=acc_dtype, device=x.device)

    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=acc_dtype)
        for tile_k in hl.tile(k):
            acc += hl.dot(x[tile_m, tile_k], y[tile_k, tile_n])
        out[tile_m, tile_n] = acc
    return out


# Define test parameters
INPUT_DTYPES = [
    torch.float16,
    torch.bfloat16,
    torch.float32,
    torch.int8,
    torch.float8_e4m3fn,
    torch.float8_e5m2,
]
ACC_DTYPES = [None, torch.float16, torch.float32, torch.int32]
STATIC_SHAPES_OPTIONS = [True, False]

# Define expected failures
# With revised codegen (no fused acc when dtypes differ), many combinations are supported via
# separate addition. We keep only truly unsupported cases here.
EXPECTED_FAILURES = {
    # int8 requires int32 accumulator
    (torch.int8, torch.int8, torch.float16),
    (torch.int8, torch.int8, torch.float32),
    # int32 accumulation for floating inputs is not supported yet in our numeric checks
    (torch.float16, torch.float16, torch.int32),
    (torch.float32, torch.float32, torch.int32),
    (torch.bfloat16, torch.bfloat16, torch.int32),
}


def make_test_function(input_dtype, acc_dtype, static_shapes_option):
    """Create a test function for a specific combination of parameters."""
    combo = (input_dtype, input_dtype, acc_dtype)

    def test_impl(self):
        # Skip FP8 tests if GPU doesn't support it
        def _is_cuda_fp8_supported():
            if not is_cuda():
                return False
            return torch.cuda.get_device_capability(0)[0] >= 9

        def _is_xpu_fp8_supported():
            if not torch.xpu.is_available():
                return False

            from packaging import version

            return version.parse(triton.__version__) >= version.parse("3.5")

        is_fp8_supported = _is_cuda_fp8_supported() or _is_xpu_fp8_supported()
        if (
            input_dtype in (torch.float8_e4m3fn, torch.float8_e5m2)
            and not is_fp8_supported
        ):
            self.skipTest(f"FP8 dtype {input_dtype} not supported on this GPU")

        # Create test tensors
        if input_dtype == torch.int8:
            x = torch.randint(-10, 10, (64, 64), device=DEVICE, dtype=input_dtype)
            y = torch.randint(-10, 10, (64, 64), device=DEVICE, dtype=input_dtype)
        elif input_dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
            x = torch.randn(64, 64, device=DEVICE, dtype=torch.float32) * 0.5
            y = torch.randn(64, 64, device=DEVICE, dtype=torch.float32) * 0.5
            x = x.to(input_dtype)
            y = y.to(input_dtype)
        else:
            x = torch.randn(64, 64, device=DEVICE, dtype=input_dtype)
            y = torch.randn(64, 64, device=DEVICE, dtype=input_dtype)

        def run_kernel():
            # Use smaller block sizes for cute to stay within thread budget
            extra_kwargs: dict[str, object] = {}
            if _get_backend() == "cute":
                extra_kwargs["block_sizes"] = [16, 16, 16]

            if acc_dtype is None:
                dot_kernel_no_acc_arg.settings.static_shapes = static_shapes_option
                dot_kernel_no_acc_arg.reset()
                return code_and_output(dot_kernel_no_acc_arg, (x, y), **extra_kwargs)
            dot_kernel_acc_arg.settings.static_shapes = static_shapes_option
            dot_kernel_acc_arg.reset()
            return code_and_output(
                dot_kernel_acc_arg, (x, y, acc_dtype), **extra_kwargs
            )

        if combo in EXPECTED_FAILURES:
            expected_exceptions = [
                RuntimeError,
                helion.exc.InternalError,
                ValueError,
                OSError,
                TypeError,
            ]
            if _get_backend() in ("triton", "tileir"):
                expected_exceptions.append(triton.compiler.errors.CompilationError)
            else:
                expected_exceptions.append(helion.exc.BackendUnsupported)
            with self.assertRaises(tuple(expected_exceptions)):
                code, result = run_kernel()
            return

        # Normal test execution for non-failing cases
        code, result = run_kernel()

        # Compute expected result based on accumulator dtype
        if input_dtype == torch.int8:
            expected = (x.cpu().to(torch.int32) @ y.cpu().to(torch.int32)).to(DEVICE)
        else:
            # For floating point, compute in float32 for accuracy
            x_f32 = x.to(torch.float32)
            y_f32 = y.to(torch.float32)
            expected = x_f32 @ y_f32

            # Convert expected to match kernel output dtype
            if acc_dtype == torch.float16:
                expected = expected.to(torch.float16)
            elif acc_dtype == torch.int32:
                expected = expected.to(torch.int32)
            # else: already float32 for acc_f32 or implicit float32 acc

        # Check result with appropriate tolerance
        if input_dtype == torch.int8:
            torch.testing.assert_close(result, expected, atol=0, rtol=0)
        elif input_dtype in (torch.float8_e4m3fn, torch.float8_e5m2):
            # FP8 has lower precision, use higher tolerance
            torch.testing.assert_close(result, expected, atol=5e-3, rtol=0.5)
        elif input_dtype == torch.float16 and acc_dtype == torch.float16:
            # Use higher tolerance when accumulator is float16 due to precision limits
            torch.testing.assert_close(result, expected, atol=1e-2, rtol=0.5)
        elif input_dtype == torch.bfloat16 and acc_dtype == torch.float16:
            # bfloat16 inputs with float16 accumulation can be noisier
            torch.testing.assert_close(result, expected, atol=2e-2, rtol=0.5)
        elif input_dtype == torch.float32:
            # Use higher tolerance for TF32 mode
            torch.testing.assert_close(result, expected, atol=1e-1, rtol=1e-1)
        else:
            torch.testing.assert_close(result, expected)

        if _get_backend() in ("triton", "tileir"):
            self.assertIn("tl.dot", code)

    return test_impl


@onlyBackends(["triton", "cute"])
class TestDot(RefEagerTestBase, TestCase):
    def test_hl_dot_operands_uniform_along_k(self):
        """Operands expanded from size-1 dims are uniform along K, but each of
        K's lanes is still a product of the contraction: CuTe's scalar matmul
        summed one product per K tile (1/16 of the result)."""

        @helion.kernel(
            static_shapes=True, config=helion.Config(block_sizes=[16, 16, 16])
        )
        def outer_dot(
            x: torch.Tensor, y: torch.Tensor, c: torch.Tensor, d: torch.Tensor
        ) -> torch.Tensor:
            m, k = x.size()
            n = y.size(1)
            out = torch.empty([m, n], device=x.device, dtype=torch.float32)
            for tile_m, tile_n in hl.tile([m, n]):
                acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
                for tile_k in hl.tile(k):
                    lhs = c[tile_m][:, None].expand_as(x[tile_m, tile_k])
                    rhs = d[tile_n][None, :].expand_as(y[tile_k, tile_n])
                    acc = hl.dot(lhs, rhs, acc=acc)
                out[tile_m, tile_n] = acc
            return out

        for k in (48, 40):
            with self.subTest(k=k):
                x = torch.randn(32, k, device=DEVICE)
                y = torch.randn(k, 32, device=DEVICE)
                c = torch.randn(32, device=DEVICE)
                d = torch.randn(32, device=DEVICE)
                torch.testing.assert_close(
                    outer_dot(x, y, c, d),
                    k * c[:, None] * d[None, :],
                    rtol=1e-2,
                    atol=1e-1,
                )

    def test_hl_dot_masks_computed_operands_along_k(self):
        """``hl.dot`` sums over K, so the products past the K tile must be 0:
        two computed operands (``x + 1``, a broadcast add) both held real
        values there, and K=40 with 16-wide tiles summed them."""
        config = helion.Config(block_sizes=[16, 16, 16])

        @helion.kernel(static_shapes=True, config=config)
        def dot_plus_one(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            m, k = x.size()
            n = y.size(1)
            out = torch.empty([m, n], device=x.device, dtype=torch.float32)
            for tile_m, tile_n in hl.tile([m, n]):
                acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
                for tile_k in hl.tile(k):
                    acc = hl.dot(
                        x[tile_m, tile_k] + 1.0, y[tile_k, tile_n] + 1.0, acc=acc
                    )
                out[tile_m, tile_n] = acc
            return out

        @helion.kernel(static_shapes=True, config=config)
        def dot_with_biases(
            x: torch.Tensor, c: torch.Tensor, y: torch.Tensor, d: torch.Tensor
        ) -> torch.Tensor:
            m, k = x.size()
            n = y.size(1)
            out = torch.empty([m, n], device=x.device, dtype=torch.float32)
            for tile_m, tile_n in hl.tile([m, n]):
                acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
                for tile_k in hl.tile(k):
                    a = x[tile_m, tile_k] + c[tile_m][:, None]
                    b = y[tile_k, tile_n] + d[tile_n][None, :]
                    acc = hl.dot(a, b, acc=acc)
                out[tile_m, tile_n] = acc
            return out

        x = torch.randn(32, 40, device=DEVICE)
        y = torch.randn(40, 32, device=DEVICE)
        c = torch.randn(32, device=DEVICE)
        d = torch.randn(32, device=DEVICE)
        tolerance = {"rtol": 1e-2, "atol": 1e-1}
        torch.testing.assert_close(
            dot_plus_one(x, y), (x + 1.0) @ (y + 1.0), **tolerance
        )
        torch.testing.assert_close(
            dot_with_biases(x, c, y, d),
            (x + c[:, None]) @ (y + d[None, :]),
            **tolerance,
        )

    def test_hl_dot_operand_also_summed(self):
        """A sum of a dot operand ahead of the dot masks it too: it must not
        reuse the dot's mask, which comes after it, nor keep the dot's operand
        masked when the loaded partner's zeros already cancel its padding."""

        @helion.kernel(
            static_shapes=True, config=helion.Config(block_sizes=[16, 16, 16])
        )
        def sum_and_dot(
            x: torch.Tensor, y: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor]:
            m, k = x.size()
            n = y.size(1)
            out = torch.empty([m, n], device=x.device, dtype=torch.float32)
            sums = torch.empty([m, n], device=x.device, dtype=torch.float32)
            for tile_m, tile_n in hl.tile([m, n]):
                acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
                total = hl.zeros([tile_m], dtype=torch.float32)
                for tile_k in hl.tile(k):
                    p = torch.exp(x[tile_m, tile_k])
                    total = total + torch.sum(p, -1)
                    acc = hl.dot(p, y[tile_k, tile_n], acc=acc)
                out[tile_m, tile_n] = acc
                sums[tile_m, tile_n] = total[:, None].expand_as(acc)
            return out, sums

        x = torch.randn(32, 40, device=DEVICE)
        y = torch.randn(40, 32, device=DEVICE)
        out, sums = sum_and_dot(x, y)
        torch.testing.assert_close(out, torch.exp(x) @ y, rtol=1e-2, atol=1e-1)
        torch.testing.assert_close(
            sums, torch.exp(x).sum(-1)[:, None].expand(32, 32), rtol=1e-4, atol=1e-4
        )

    @skipIfRefEager("Compares generated code")
    @skipIfNotTriton("The transposed-operand loads are a Triton lowering")
    @skipIfFn(lambda: not _compat.is_hip(), "transposed_dot_loads is a ROCm option")
    def test_hl_dot_transposed_operand_loads(self):
        """Both operands reach the dot through a transpose; with
        ``transposed_dot_loads`` they are loaded in the transposed order
        (test_transposed_dot_loads.py), which must give the same result as
        transposing the loaded tiles."""

        def transposed_operands(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            k, m = x.size()
            n = y.size(0)
            out = torch.empty([m, n], device=x.device, dtype=torch.float32)
            for tile_m, tile_n in hl.tile([m, n]):
                acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
                for tile_k in hl.tile(k):
                    acc = hl.dot(x[tile_k, tile_m].T, y[tile_n, tile_k].T, acc=acc)
                out[tile_m, tile_n] = acc
            return out

        def compile_and_run(fold: bool) -> tuple[str, torch.Tensor]:
            config = helion.Config(
                block_sizes=[32, 32, 32], num_stages=2, transposed_dot_loads=fold
            )
            kernel = helion.kernel(
                transposed_operands, static_shapes=True, config=config
            )
            return code_and_output(kernel, (x, y))

        # Masked tiles along every dim.
        x = torch.randn(72, 100, device=DEVICE, dtype=torch.bfloat16)
        y = torch.randn(80, 72, device=DEVICE, dtype=torch.bfloat16)
        code, out = compile_and_run(fold=True)
        plain_code, plain_out = compile_and_run(fold=False)
        torch.testing.assert_close(out, x.float().T @ y.float().T, rtol=1e-3, atol=1e-3)
        self.assertEqual(plain_code.count("tl.permute"), 2)
        self.assertEqual(code.count("tl.permute"), 0)
        self.assertTrue(torch.equal(out, plain_out))

    @skipIfCudaCapabilityLessThan((9, 0), reason="FP8 requires CUDA capability >= 9.0")
    def test_hl_dot_masks_computed_float8_operands_along_k(self):
        """Float8 conversions of computed operands hold real values past the K
        tile too (K=48 in 32-wide tiles: float8 matmuls need K divisible by
        16)."""

        @helion.kernel(
            static_shapes=True, config=helion.Config(block_sizes=[16, 16, 32])
        )
        def dot_float8(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            m, k = x.size()
            n = y.size(1)
            out = torch.empty([m, n], device=x.device, dtype=torch.float32)
            for tile_m, tile_n in hl.tile([m, n]):
                acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
                for tile_k in hl.tile(k):
                    a = (x[tile_m, tile_k] + 1.0).to(torch.float8_e4m3fn)
                    b = (y[tile_k, tile_n] + 1.0).to(torch.float8_e4m3fn)
                    acc = hl.dot(a, b, acc=acc)
                out[tile_m, tile_n] = acc
            return out

        x = torch.randn(32, 48, device=DEVICE)
        y = torch.randn(48, 32, device=DEVICE)
        expected = (x + 1.0).to(torch.float8_e4m3fn).float() @ (y + 1.0).to(
            torch.float8_e4m3fn
        ).float()
        torch.testing.assert_close(dot_float8(x, y), expected, rtol=1e-2, atol=1e-1)

    @skipIfNotTriton(
        "asserts the tl.dot/tl.cast codegen; test_input_* cover the numerics"
    )
    @skipIfRefEager("Codegen inspection not applicable in ref eager mode")
    def test_hl_dot_codegen_acc_differs_uses_addition(self):
        # Test case 1: fused accumulation (acc_dtype = float32, common dtype = bfloat16)
        input_dtype = torch.bfloat16
        acc_dtype = torch.float32
        x = torch.randn(64, 64, device=DEVICE, dtype=input_dtype)
        y = torch.randn(64, 64, device=DEVICE, dtype=input_dtype)
        code, out = code_and_output(dot_kernel_acc_arg, (x, y, acc_dtype))
        # Validate we use tl.dot with out_dtype parameter (fused accumulation)
        self.assertIn("tl.dot(", code)
        self.assertIn("out_dtype=tl.float32", code)

        # Test case 2: separate addition (acc_dtype = float16, common dtype = float32)
        # TODO(Eikan): Support this case on XPU
        if not torch.xpu.is_available():
            input_dtype_2 = torch.float32
            acc_dtype_2 = torch.float16
            x2 = torch.randn(64, 64, device=DEVICE, dtype=input_dtype_2)
            y2 = torch.randn(64, 64, device=DEVICE, dtype=input_dtype_2)
            code2, out2 = code_and_output(dot_kernel_acc_arg, (x2, y2, acc_dtype_2))
            # Validate we use separate addition pattern with cast
            self.assertIn("tl.dot(", code2)
            # Check for the addition pattern: acc + result
            self.assertIn(" + ", code2)
            # Check that we cast the result to acc_dtype
            self.assertIn("tl.cast", code2)

        # Test case 3: separate addition (acc_dtype = int32, common dtype = int8)
        input_dtype_3 = torch.int8
        acc_dtype_3 = torch.int32
        x3 = torch.randint(-10, 10, (64, 64), device=DEVICE, dtype=input_dtype_3)
        y3 = torch.randint(-10, 10, (64, 64), device=DEVICE, dtype=input_dtype_3)
        code3, out3 = code_and_output(dot_kernel_acc_arg, (x3, y3, acc_dtype_3))
        # Validate we use separate addition pattern
        self.assertIn("tl.dot(", code3)
        # Check for the addition pattern: acc + result
        self.assertIn(" + ", code3)
        # Check that we cast the result to acc_dtype
        self.assertIn("tl.cast", code3)

    @skipIfRefEager("Codegen inspection not applicable in ref eager mode")
    def test_hl_dot_out_dtype_argument(self):
        @helion.kernel(
            config=helion.Config(block_sizes=[32, 32, 32]),
            dot_precision=get_test_dot_precision(),
        )
        def dot_kernel_out_dtype(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            m, k = x.size()
            _, n = y.size()
            out = torch.empty([m, n], dtype=torch.float16, device=x.device)

            for tile_m, tile_n in hl.tile([m, n]):
                acc = hl.zeros([tile_m, tile_n], dtype=torch.float16)
                for tile_k in hl.tile(k):
                    acc = hl.dot(
                        x[tile_m, tile_k],
                        y[tile_k, tile_n],
                        acc=acc,
                        out_dtype=torch.float16,
                    )
                out[tile_m, tile_n] = acc
            return out

        x = torch.randn(32, 48, device=DEVICE, dtype=torch.float32)
        y = torch.randn(48, 16, device=DEVICE, dtype=torch.float32)

        code, result = code_and_output(dot_kernel_out_dtype, (x, y))

        self.assertEqual(result.dtype, torch.float16)
        expected = (x @ y).to(torch.float16)
        torch.testing.assert_close(result, expected, atol=3 * 1e-2, rtol=3 * 1e-2)
        if _get_backend() == "triton":
            self.assertIn("out_dtype=tl.float16", code)

    def test_hl_dot_square_k_float16_accumulator(self):
        """An fp32 dot whose K is the full M (the serial-K lowering on CuTe)
        into an fp16 accumulator sums in fp32 and rounds once: rounding every
        step to fp16 is off by several ulps over K=64."""

        @helion.kernel(static_shapes=True)
        def dot_acc16(t: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
            bhn = k.size(0)
            m = hl.specialize(t.size(1))
            d = k.size(2)
            out = torch.empty([bhn, m, d], dtype=torch.float16, device=k.device)
            for tile_bhn in hl.tile(bhn):
                for tile_d in hl.tile(d):
                    acc = hl.zeros([tile_bhn, m, tile_d], dtype=torch.float16)
                    acc = hl.dot(t[tile_bhn, :, :], k[tile_bhn, :, tile_d], acc=acc)
                    out[tile_bhn, :, tile_d] = acc
            return out

        torch.manual_seed(0)
        t = torch.randn(4, 64, 64, device=DEVICE) * 8
        k = torch.randn(4, 64, 16, device=DEVICE) * 8
        _, out = code_and_output(dot_acc16, (t, k), block_sizes=[1, 16])
        expected = torch.bmm(t.double(), k.double()).half()
        torch.testing.assert_close(out, expected, rtol=2e-3, atol=0.5)

    def test_an_fp16_accumulator_is_added_up_in_fp32(self):
        def from_zeros(a, b, start, out):
            for i, j in hl.tile([a.size(0), b.size(1)]):
                acc = hl.zeros([i, j], dtype=torch.float16)
                zeros = acc
                for k in hl.tile(a.size(1)):
                    acc = hl.dot(a[i, k], b[k, j], acc=acc)
                out[i, j] = torch.maximum(acc, zeros)

        def from_memory(a, b, start, out):
            for i, j in hl.tile([a.size(0), b.size(1)]):
                acc = start[i, j]
                for k in hl.tile(a.size(1)):
                    hl.prefetch(b, [k, j])
                    acc = torch.addmm(acc, a[i, k], b[k, j])
                out[i, j] = acc + torch.relu(acc)

        def from_a_constant(a, b, start, out):
            for i, j in hl.tile([a.size(0), b.size(1)]):
                acc = hl.full([i, j], 0.1, dtype=torch.float16)
                for k in hl.tile(a.size(1)):
                    ahead = k.index + 32
                    hl.prefetch(a, [i, ahead], extra_mask=(ahead < 128)[None, :])
                    acc = hl.dot(a[i, k], b[k, j], acc=acc)
                out[i, j] = acc

        def with_transposed_factors(a, b, start, out):
            for i, j in hl.tile([b.size(1), a.size(0)]):
                acc = start[j, i].T
                for k in hl.tile(a.size(1)):
                    acc = torch.addmm(acc, b[k, i].T, a[j, k].T)
                out[j, i] = acc.T

        def of_batches(a, b, start, out):
            lefts = a[None, :, :].expand(2, -1, -1)
            rights = b.view(128, 2, 64).permute(1, 0, 2)
            sums = out.view(128, 2, 64).permute(1, 0, 2)
            for batch, i, j in hl.tile([2, 128, 64], block_size=[1, None, None]):
                acc = hl.zeros([batch, i, j], dtype=torch.float16)
                for k in hl.tile(128):
                    acc = torch.baddbmm(acc, lefts[batch, i, k], rights[batch, k, j])
                sums[batch, i, j] = acc

        # 256 * 256 is infinite in fp16, and so is the sum over the first tile of K.
        a = torch.full((128, 128), 256.0, device=DEVICE, dtype=torch.float16)
        b, start = torch.zeros_like(a), torch.ones_like(a)
        b[0], b[1], b[-1] = 256, 0.0625, -256
        for kernel, result in (
            (from_zeros, 16),
            (from_memory, 34),
            (from_a_constant, 16.09375),
            (with_transposed_factors, 17),
            (of_batches, 16),
        ):
            with self.subTest(kernel=kernel.__name__):
                out = torch.full_like(a, -1)
                bound = helion.kernel(static_shapes=True)(kernel)
                output_only(bound, (a, b, start, out), block_sizes=[32, 32, 32])
                self.assertTrue(torch.equal(out, torch.full_like(out, result)))

    def test_torch_matmul_3d(self):
        @helion.kernel(static_shapes=True)
        def bmm(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
            b, m, k = A.size()
            _, _, n = B.size()
            out = torch.empty(
                [b, m, n],
                device=A.device,
                dtype=torch.promote_types(A.dtype, B.dtype),
            )
            for tile_b, tile_m, tile_n in hl.tile([b, m, n]):
                acc = hl.zeros([tile_b, tile_m, tile_n], dtype=torch.float32)
                for tile_k in hl.tile(k):
                    acc += torch.matmul(
                        A[tile_b, tile_m, tile_k],
                        B[tile_b, tile_k, tile_n],
                    )
                    acc += A[tile_b, tile_m, tile_k] @ B[tile_b, tile_k, tile_n]
                out[tile_b, tile_m, tile_n] = acc
            return out

        batch, m, k, n = 4, 32, 16, 24
        A = torch.randn([batch, m, k], device=DEVICE, dtype=HALF_DTYPE)
        B = torch.randn([batch, k, n], device=DEVICE, dtype=HALF_DTYPE)

        _, result = code_and_output(bmm, (A, B))
        expected = torch.bmm(A, B).to(result.dtype) * 2
        torch.testing.assert_close(result, expected, atol=1e-2, rtol=1e-2)

    def test_hl_dot_3d_out_dtype(self):
        @helion.kernel(
            config=helion.Config(block_sizes=[1, 16, 16]),
            static_shapes=True,
            dot_precision=get_test_dot_precision(),
        )
        def bmm(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
            b, m, k = A.size()
            _, _, n = B.size()
            out = torch.empty([b, m, n], device=A.device, dtype=torch.float32)
            for tile_b, tile_m, tile_n in hl.tile([b, m, n]):
                out[tile_b, tile_m, tile_n] = hl.dot(
                    A[tile_b, tile_m, :],
                    B[tile_b, :, tile_n],
                    out_dtype=torch.float32,
                )
            return out

        A = torch.randn([2, 32, 24], device=DEVICE, dtype=torch.bfloat16)
        B = torch.randn([2, 24, 16], device=DEVICE, dtype=torch.bfloat16)

        _, result = code_and_output(bmm, (A, B))
        expected = torch.bmm(A, B, out_dtype=torch.float32)
        torch.testing.assert_close(result, expected, atol=1e-2, rtol=1e-2)

    @skipIfNotTriton("Singleton batch lowering targets Triton")
    def test_chained_dot_singleton_batch(self):
        @helion.kernel(
            config=helion.Config(num_warps=4, num_stages=1),
            static_shapes=True,
        )
        def chained(
            a: torch.Tensor, b: torch.Tensor, batch_block: hl.constexpr
        ) -> tuple[torch.Tensor, torch.Tensor]:
            left = torch.empty_like(a, dtype=torch.float32)
            right = torch.empty_like(a, dtype=torch.float32)
            for tile_b in hl.tile(a.size(0), block_size=batch_block):
                x = a[tile_b, :, :]
                y = b[tile_b, :, :]
                left[tile_b, :, :] = hl.dot(hl.dot(x, y).to(a.dtype), x)
                right[tile_b, :, :] = hl.dot(x, hl.dot(y, x).to(a.dtype))
            return left, right

        a = torch.randn([2, 64, 64], device=DEVICE, dtype=torch.bfloat16) * 0.1
        b = torch.randn_like(a) * 0.1
        for batch_block in (1, 2):
            with self.subTest(batch_block=batch_block):
                code, (left, right) = code_and_output(chained, (a, b, batch_block))
                ab = torch.bmm(a, b, out_dtype=torch.float32).to(a.dtype)
                ba = torch.bmm(b, a, out_dtype=torch.float32).to(a.dtype)
                torch.testing.assert_close(
                    left,
                    torch.bmm(ab, a, out_dtype=torch.float32),
                    atol=1e-2,
                    rtol=1e-2,
                )
                torch.testing.assert_close(
                    right,
                    torch.bmm(a, ba, out_dtype=torch.float32),
                    atol=1e-2,
                    rtol=1e-2,
                )
                if not self._in_ref_eager_mode:
                    # Both operand positions use 2D dots for unit batches;
                    # larger batches retain their leading dimension.
                    self.assertEqual(
                        code.count("tl.reshape(tl.dot("), 4 if batch_block == 1 else 0
                    )

    def _assert_warning_in_stderr(
        self, kernel, args, expected_result, warning_str, *, atol=1e-2, rtol=1e-2
    ):
        stderr_buffer = io.StringIO()
        with contextlib.redirect_stderr(stderr_buffer):
            _, out = code_and_output(kernel, args)

        torch.testing.assert_close(out, expected_result, atol=atol, rtol=rtol)

        warning_text = stderr_buffer.getvalue()
        self.assertIn(warning_str, warning_text)

    @skipIfRefEager("Warning emitted in compile mode only")
    def test_augassign_at_operator_warning(self):
        @helion.kernel(static_shapes=True)
        def warn_kernel(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            m, k = x.shape
            k2, n = y.shape
            assert k == k2
            out = torch.empty([m, n], dtype=x.dtype, device=x.device)
            for tile_m, tile_n in hl.tile([m, n]):
                acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
                for tile_k in hl.tile(k):
                    lhs = x[tile_m, tile_k]
                    rhs = y[tile_k, tile_n]
                    acc += lhs @ rhs
                out[tile_m, tile_n] = acc
            return out

        x = torch.randn(32, 16, device=DEVICE, dtype=torch.float32)
        y = torch.randn(16, 32, device=DEVICE, dtype=torch.float32)

        self._assert_warning_in_stderr(
            warn_kernel, (x, y), x @ y, "WARNING[TiledKMatmulAccumulationWarning]"
        )

    @skipIfRefEager("Warning emitted in compile mode only")
    def test_augassign_torch_matmul_warning(self):
        @helion.kernel(static_shapes=True)
        def warn_kernel(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            m, k = x.shape
            k2, n = y.shape
            assert k == k2
            out = torch.empty([m, n], dtype=x.dtype, device=x.device)
            for tile_m, tile_n in hl.tile([m, n]):
                acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
                for tile_k in hl.tile(k):
                    lhs = x[tile_m, tile_k]
                    rhs = y[tile_k, tile_n]
                    acc += torch.matmul(lhs, rhs)
                out[tile_m, tile_n] = acc
            return out

        x = torch.randn(32, 16, device=DEVICE, dtype=torch.float32)
        y = torch.randn(16, 32, device=DEVICE, dtype=torch.float32)

        self._assert_warning_in_stderr(
            warn_kernel, (x, y), x @ y, "WARNING[TiledKMatmulAccumulationWarning]"
        )

    @skipIfRefEager("Warning emitted in compile mode only")
    def test_augassign_torch_mm_warning(self):
        @helion.kernel(static_shapes=True)
        def warn_kernel(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            m, k = x.shape
            k2, n = y.shape
            assert k == k2
            out = torch.empty([m, n], dtype=x.dtype, device=x.device)
            for tile_m, tile_n in hl.tile([m, n]):
                acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
                for tile_k in hl.tile(k):
                    lhs = x[tile_m, tile_k]
                    rhs = y[tile_k, tile_n]
                    acc += torch.mm(lhs, rhs)
                out[tile_m, tile_n] = acc
            return out

        x = torch.randn(32, 16, device=DEVICE, dtype=torch.float32)
        y = torch.randn(16, 32, device=DEVICE, dtype=torch.float32)

        self._assert_warning_in_stderr(
            warn_kernel, (x, y), x @ y, "WARNING[TiledKMatmulAccumulationWarning]"
        )

    @skipIfRefEager("Warning emitted in compile mode only")
    def test_augassign_torch_bmm_warning(self):
        @helion.kernel(static_shapes=True)
        def warn_kernel(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            b, m, k = x.shape
            b2, k2, n = y.shape
            assert b == b2 and k == k2
            out = torch.empty([b, m, n], dtype=x.dtype, device=x.device)
            for tile_b, tile_m, tile_n in hl.tile([b, m, n]):
                acc = hl.zeros([tile_b, tile_m, tile_n], dtype=torch.float32)
                for tile_k in hl.tile(k):
                    lhs = x[tile_b, tile_m, tile_k]
                    rhs = y[tile_b, tile_k, tile_n]
                    acc += torch.bmm(lhs, rhs)
                out[tile_b, tile_m, tile_n] = acc
            return out

        x = torch.randn(4, 32, 16, device=DEVICE, dtype=torch.float32)
        y = torch.randn(4, 16, 32, device=DEVICE, dtype=torch.float32)

        self._assert_warning_in_stderr(
            warn_kernel,
            (x, y),
            torch.bmm(x, y),
            "WARNING[TiledKMatmulAccumulationWarning]",
        )

    @skipIfRefEager("Warning emitted in compile mode only")
    def test_augassign_hl_dot_warning(self):
        @helion.kernel(static_shapes=True)
        def no_warn_kernel(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            m, k = x.shape
            k2, n = y.shape
            assert k == k2
            out = torch.empty([m, n], dtype=x.dtype, device=x.device)
            for tile_m, tile_n in hl.tile([m, n]):
                acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
                for tile_k in hl.tile(k):
                    lhs = x[tile_m, tile_k]
                    rhs = y[tile_k, tile_n]
                    acc += hl.dot(lhs, rhs)
                out[tile_m, tile_n] = acc
            return out

        x = torch.randn(32, 16, device=DEVICE, dtype=torch.float32)
        y = torch.randn(16, 32, device=DEVICE, dtype=torch.float32)

        self._assert_warning_in_stderr(
            no_warn_kernel, (x, y), x @ y, "WARNING[TiledKMatmulAccumulationWarning]"
        )

    # Note: numerical behavior for differing acc dtype is covered by existing dot tests; here we focus on codegen shape

    # torch.baddbmm codegen shape is covered indirectly by broader matmul tests; skipping a brittle code-inspection here

    @skipIfNotTriton(
        "debug_dtype_asserts emits Triton tl.cast/tl.static_assert; the test "
        "checks those strings and no numerics"
    )
    @skipIfRefEager("Debug dtype codegen checks rely on compiled code")
    def test_baddbmm_pipeline_debug_dtype_asserts(self):
        # Reproduces scripts/repro512.py within the test suite and asserts
        # the kernel compiles and runs with debug dtype asserts enabled.
        @helion.kernel(
            autotune_effort="none",
            static_shapes=True,
            dot_precision=get_test_dot_precision(),
            debug_dtype_asserts=True,
        )
        def repro_baddbmm_kernel(
            q_in: torch.Tensor, k_in: torch.Tensor, v_in: torch.Tensor
        ) -> torch.Tensor:
            # This kernel mirrors the pipeline from scripts/repro512.py and will
            # trigger dtype checks when HELION_DEBUG_DTYPE_ASSERTS is enabled.
            b_dim = hl.specialize(q_in.size(0))
            m_dim = hl.specialize(q_in.size(1))  # noqa: F841
            n_dim = hl.specialize(k_in.size(1))
            head_dim = hl.specialize(q_in.size(2))
            assert n_dim == v_in.size(1)
            assert head_dim == k_in.size(2) == v_in.size(2)

            q = q_in  # [B, M, H]
            k = k_in.transpose(1, 2)  # [B, H, N]
            v = v_in  # [B, N, H]

            out = torch.empty_like(q)
            # Single tile over full batch to avoid symbolic broadcasting in baddbmm
            for tile_b in hl.tile(b_dim, block_size=b_dim):
                qb = q[tile_b, :, :]
                kb = k[tile_b, :, :]
                vb = v[tile_b, :, :]
                qk = torch.bmm(qb, kb)  # [tile_b, M, N]
                p = torch.sigmoid(qk)
                p = qk * p
                acc0 = torch.zeros_like(qb, dtype=torch.float32)
                out[tile_b, :, :] = torch.baddbmm(acc0, p.to(vb.dtype), vb)
            return out

        B, M, N, H = 1, 64, 64, 64
        x_dtype = torch.bfloat16
        q = torch.randn(B, M, H, device=DEVICE, dtype=x_dtype)
        k = torch.randn(B, N, H, device=DEVICE, dtype=x_dtype)
        v = torch.randn(B, N, H, device=DEVICE, dtype=x_dtype)
        code, out = code_and_output(repro_baddbmm_kernel, (q, k, v))
        self.assertEqual(out.dtype, x_dtype)
        self.assertEqual(list(out.shape), [B, M, H])
        # Ensure debug assertions and safe sigmoid casting are present in codegen
        self.assertIn("tl.static_assert", code)
        self.assertIn("tl.sigmoid(", code)
        self.assertIn("tl.cast(qk, tl.float32)", code)

    def _test_small_dims(
        self,
        m_dim,
        k_dim,
        n_dim,
        mm_func,
        check_code=False,
        check_matmul_cast_pattern=False,
        *,
        rtol: float = 1e-2,
        atol: float = 1e-3,
    ):
        @helion.kernel(config=helion.Config(block_sizes=[16, 16, 16]))
        def mm_small_dims(
            x: torch.Tensor,
            y: torch.Tensor,
            mm_func: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor],
        ) -> torch.Tensor:
            m, k = x.size()
            _, n = y.size()
            out = torch.zeros(m, n, dtype=torch.float32, device=x.device)
            for tile_m, tile_n in hl.tile([m, n]):
                acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
                for tile_k in hl.tile(k):
                    acc = mm_func(acc, x[tile_m, tile_k], y[tile_k, tile_n])
                out[tile_m, tile_n] = acc
            return out

        x = torch.randn(m_dim, k_dim, device=DEVICE, dtype=torch.bfloat16)
        y = torch.randn(k_dim, n_dim, device=DEVICE, dtype=torch.bfloat16)

        if check_code:
            code, result = code_and_output(mm_small_dims, (x, y, mm_func))
            if check_matmul_cast_pattern and _get_backend() in ("triton", "tileir"):
                expected_precision = get_test_dot_precision()
                self.assertIn(
                    f"mm = tl.cast(tl.dot(tl.cast(load, tl.bfloat16), tl.cast(load_1, tl.bfloat16), input_precision='{expected_precision}', out_dtype=tl.float32), tl.bfloat16)",
                    code,
                )
        else:
            result = mm_small_dims(x, y, mm_func)

        expected = torch.matmul(x, y).to(torch.float32)
        torch.testing.assert_close(result, expected, rtol=rtol, atol=atol)

    def _test_reshape_m_1(
        self, mm_func, check_code=False, *, rtol: float = 1e-2, atol: float = 1e-3
    ):
        """Test matrix multiplication with M=1 created through reshape."""

        @helion.kernel(config=helion.Config(block_sizes=[16, 16]))
        def mm_reshape_m_1(
            x: torch.Tensor,
            y: torch.Tensor,
            mm_func: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor],
        ) -> torch.Tensor:
            # x is a vector that we reshape to have M=1
            k = x.size(0)
            x_reshaped = x.view(1, k)  # M=1, K=k

            k2, n = y.size()
            assert k == k2

            out = torch.zeros(1, n, dtype=torch.float32, device=x.device)

            # Only tile over the N dimension; use ':' for the size-1 M dim
            for tile_n in hl.tile(n):
                acc = hl.zeros([1, tile_n], dtype=torch.float32)
                for tile_k in hl.tile(k):
                    acc = mm_func(acc, x_reshaped[:, tile_k], y[tile_k, tile_n])
                out[:, tile_n] = acc

            return out.view(n)  # Reshape back to vector

        k, n = 32, 64
        x = torch.randn(k, device=DEVICE, dtype=torch.bfloat16)
        y = torch.randn(k, n, device=DEVICE, dtype=torch.bfloat16)

        # Use dynamic shapes for this test to stabilize codegen
        mm_reshape_m_1.settings.static_shapes = False
        mm_reshape_m_1.reset()

        check_journal = (
            check_code
            and is_cuda()
            and min_dot_size(DEVICE, x.dtype, y.dtype) == (1, 1, 16)
        )

        if check_journal:
            code, result = code_and_output(mm_reshape_m_1, (x, y, mm_func))
        else:
            result = mm_reshape_m_1(x, y, mm_func)

        expected = (x.view(1, k) @ y).view(n).to(torch.float32)
        torch.testing.assert_close(result, expected, rtol=rtol, atol=atol)

    def _test_reshape_n_1(self, mm_func, *, rtol: float = 1e-2, atol: float = 1e-3):
        """Test matrix multiplication with N=1 created through reshape."""

        @helion.kernel(config=helion.Config(block_sizes=[16, 16]))
        def mm_reshape_n_1(
            x: torch.Tensor,
            y: torch.Tensor,
            mm_func: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor],
        ) -> torch.Tensor:
            m, k = x.size()

            # y is a vector that we reshape to have N=1
            k2 = y.size(0)
            assert k == k2
            y_reshaped = y.view(k, 1)  # K=k, N=1

            out = torch.zeros(m, 1, dtype=torch.float32, device=x.device)

            for tile_m in hl.tile(m):
                acc = hl.zeros([tile_m, 1], dtype=torch.float32)
                for tile_k in hl.tile(k):
                    acc = mm_func(acc, x[tile_m, tile_k], y_reshaped[tile_k, :])
                out[tile_m, :] = acc

            return out.view(m)  # Reshape back to vector

        m, k = 64, 32
        x = torch.randn(m, k, device=DEVICE, dtype=torch.bfloat16)
        y = torch.randn(k, device=DEVICE, dtype=torch.bfloat16)

        result = mm_reshape_n_1(x, y, mm_func)
        expected = (x @ y.view(k, 1)).view(m).to(torch.float32)
        torch.testing.assert_close(result, expected, rtol=rtol, atol=atol)

    def _test_reshape_k_1(self, mm_func):
        """Test matrix multiplication with K=1 created through reshape."""

        @helion.kernel(config=helion.Config(block_sizes=[16, 16]))
        def mm_reshape_k_1(
            x: torch.Tensor,
            y: torch.Tensor,
            mm_func: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor],
        ) -> torch.Tensor:
            # x is a vector reshaped to have K=1
            m = x.size(0)
            x_reshaped = x.view(m, 1)  # M=m, K=1

            # y is a vector reshaped to have K=1
            n = y.size(0)
            y_reshaped = y.view(1, n)  # K=1, N=n

            out = torch.zeros(m, n, dtype=torch.float32, device=x.device)

            for tile_m, tile_n in hl.tile([m, n]):
                acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
                # K is 1; don't tile it — slice with ':'
                acc = mm_func(acc, x_reshaped[tile_m, :], y_reshaped[:, tile_n])
                out[tile_m, tile_n] = acc

            return out

        m, n = 64, 32
        x = torch.randn(m, device=DEVICE, dtype=torch.bfloat16)
        y = torch.randn(n, device=DEVICE, dtype=torch.bfloat16)

        result = mm_reshape_k_1(x, y, mm_func)
        expected = (x.view(m, 1) @ y.view(1, n)).to(torch.float32)
        torch.testing.assert_close(result, expected, rtol=1e-2, atol=1e-3)

    def _test_reshape_k_2(
        self, mm_func, check_code=False, *, rtol: float = 1e-2, atol: float = 1e-3
    ):
        """Test matrix multiplication with K=2 created through reshape."""

        @helion.kernel(config=helion.Config(block_sizes=[16, 16]))
        def mm_reshape_k_2(
            x: torch.Tensor,
            y: torch.Tensor,
            mm_func: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor],
        ) -> torch.Tensor:
            # x is a 2*m vector reshaped to have K=2
            m_total = x.size(0)
            m = m_total // 2
            x_reshaped = x.view(m, 2)  # M=m, K=2

            # y is a 2*n vector reshaped to have K=2
            n_total = y.size(0)
            n = n_total // 2
            y_reshaped = y.view(2, n)  # K=2, N=n

            out = torch.zeros(m, n, dtype=torch.float32, device=x.device)

            for tile_m, tile_n in hl.tile([m, n]):
                acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
                # K is 2; don't tile it — slice with ':'
                acc = mm_func(acc, x_reshaped[tile_m, :], y_reshaped[:, tile_n])
                out[tile_m, tile_n] = acc

            return out

        m, n = 64, 32
        x = torch.randn(2 * m, device=DEVICE, dtype=torch.bfloat16)
        y = torch.randn(2 * n, device=DEVICE, dtype=torch.bfloat16)

        # Use dynamic shapes for this test to stabilize codegen
        mm_reshape_k_2.settings.static_shapes = False
        mm_reshape_k_2.reset()

        check_journal = (
            check_code
            and is_cuda()
            and min_dot_size(DEVICE, x.dtype, y.dtype) == (1, 1, 16)
        )

        if check_journal:
            code, result = code_and_output(mm_reshape_k_2, (x, y, mm_func))
        else:
            result = mm_reshape_k_2(x, y, mm_func)

        expected = (x.view(m, 2) @ y.view(2, n)).to(torch.float32)
        torch.testing.assert_close(result, expected, rtol=rtol, atol=atol)

    def test_hl_dot_small_m_dim(self):
        """Test hl.dot with M=2 which is smaller than the minimum of 16 for tl.dot."""
        self._test_small_dims(
            m_dim=2,
            k_dim=32,
            n_dim=64,
            mm_func=lambda acc, a, b: hl.dot(a, b, acc=acc),
        )

    def test_hl_dot_small_n_dim(self):
        """Test hl.dot with N=3 which is smaller than the minimum of 16 for tl.dot."""
        self._test_small_dims(
            m_dim=32,
            k_dim=64,
            n_dim=3,
            mm_func=lambda acc, a, b: hl.dot(a, b, acc=acc),
        )

    def test_hl_dot_small_k_dim(self):
        """Test hl.dot with K=4 which is smaller than the minimum of 16 for tl.dot."""
        self._test_small_dims(
            m_dim=32,
            k_dim=4,
            n_dim=64,
            mm_func=lambda acc, a, b: hl.dot(a, b, acc=acc),
        )

    def test_hl_dot_multiple_small_dims(self):
        """Test hl.dot with multiple dims smaller than the minimum of 16 for tl.dot."""
        self._test_small_dims(
            m_dim=5,
            k_dim=6,
            n_dim=7,
            mm_func=lambda acc, a, b: hl.dot(a, b, acc=acc),
            check_code=True,
        )

    def test_addmm_small_m_dim(self):
        """Test torch.addmm with M=2 smaller than the minimum of 16 for tl.dot."""
        self._test_small_dims(m_dim=2, k_dim=32, n_dim=64, mm_func=torch.addmm)

    def test_addmm_small_n_dim(self):
        """Test torch.addmm with N=3 smaller than the minimum of 16 for tl.dot."""
        self._test_small_dims(m_dim=32, k_dim=64, n_dim=3, mm_func=torch.addmm)

    def test_addmm_small_k_dim(self):
        """Test torch.addmm with K=4 smaller than the minimum of 16 for tl.dot."""
        self._test_small_dims(m_dim=32, k_dim=4, n_dim=64, mm_func=torch.addmm)

    def test_addmm_multiple_small_dims(self):
        """Test torch.addmm with multiple dims smaller than the minimum of 16 for tl.dot."""
        self._test_small_dims(
            m_dim=5, k_dim=6, n_dim=7, mm_func=torch.addmm, check_code=True
        )

    def test_addmm_reshape_m_1(self):
        """Test torch.addmm with M=1 created through reshape."""
        self._test_reshape_m_1(torch.addmm, check_code=True)

    def test_addmm_reshape_n_1(self):
        """Test torch.addmm with N=1 created through reshape."""
        self._test_reshape_n_1(torch.addmm)

    def test_addmm_reshape_k_1(self):
        """Test torch.addmm with K=1 created through reshape."""
        self._test_reshape_k_1(torch.addmm)

    def test_addmm_reshape_k_2(self):
        """Test torch.addmm with K=2 created through reshape."""
        self._test_reshape_k_2(torch.addmm, check_code=True)

    def _test_reshape_m_2(self, mm_func, *, rtol: float = 1e-2, atol: float = 1e-3):
        """Test matrix multiplication with M=2 created through reshape."""

        @helion.kernel(config=helion.Config(block_sizes=[16, 16]))
        def mm_reshape_m_2(
            x: torch.Tensor,
            y: torch.Tensor,
            mm_func: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor],
        ) -> torch.Tensor:
            # x is a 2*k vector that we reshape to have M=2
            k_total = x.size(0)
            k = k_total // 2
            x_reshaped = x.view(2, k)  # M=2, K=k

            k2, n = y.size()
            assert k == k2

            out = torch.zeros(2, n, dtype=torch.float32, device=x.device)

            # M is 2; don't tile it — slice with ':'
            for tile_n in hl.tile(n):
                acc = hl.zeros([2, tile_n], dtype=torch.float32)
                for tile_k in hl.tile(k):
                    acc = mm_func(acc, x_reshaped[:, tile_k], y[tile_k, tile_n])
                out[:, tile_n] = acc

            return out.view(2 * n)  # Reshape back to vector

        k, n = 32, 64
        torch.manual_seed(0)
        x = torch.randn(2 * k, device=DEVICE, dtype=torch.bfloat16)
        y = torch.randn(k, n, device=DEVICE, dtype=torch.bfloat16)

        result = mm_reshape_m_2(x, y, mm_func)
        expected = (x.view(2, k) @ y).view(2 * n).to(torch.float32)
        torch.testing.assert_close(result, expected, rtol=rtol, atol=atol)

    def _test_reshape_n_2(self, mm_func, *, rtol: float = 1e-2, atol: float = 1e-3):
        """Test matrix multiplication with N=2 created through reshape."""

        @helion.kernel(config=helion.Config(block_sizes=[16, 16]))
        def mm_reshape_n_2(
            x: torch.Tensor,
            y: torch.Tensor,
            mm_func: Callable[[torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor],
        ) -> torch.Tensor:
            m, k = x.size()

            # y is a 2*k vector that we reshape to have N=2
            k_total = y.size(0)
            k2 = k_total // 2
            assert k == k2
            y_reshaped = y.view(k, 2)  # K=k, N=2

            out = torch.zeros(m, 2, dtype=torch.float32, device=x.device)

            for tile_m in hl.tile(m):
                acc = hl.zeros([tile_m, 2], dtype=torch.float32)
                for tile_k in hl.tile(k):
                    acc = mm_func(acc, x[tile_m, tile_k], y_reshaped[tile_k, :])
                out[tile_m, :] = acc

            return out.view(m * 2)  # Reshape back to vector

        m, k = 64, 32
        x = torch.randn(m, k, device=DEVICE, dtype=torch.bfloat16)
        y = torch.randn(k * 2, device=DEVICE, dtype=torch.bfloat16)

        result = mm_reshape_n_2(x, y, mm_func)
        expected = (x @ y.view(k, 2)).view(m * 2).to(torch.float32)
        torch.testing.assert_close(result, expected, rtol=rtol, atol=atol)

    def test_addmm_reshape_m_2(self):
        """Test torch.addmm with M=2 created through reshape."""
        self._test_reshape_m_2(torch.addmm)

    def test_addmm_reshape_n_2(self):
        """Test torch.addmm with N=2 created through reshape."""
        self._test_reshape_n_2(torch.addmm)

    def test_hl_dot_reshape_m_1(self):
        """Test hl.dot with M=1 created through reshape."""
        self._test_reshape_m_1(lambda acc, a, b: hl.dot(a, b, acc=acc))

    def test_hl_dot_reshape_n_1(self):
        """Test hl.dot with N=1 created through reshape."""
        self._test_reshape_n_1(lambda acc, a, b: hl.dot(a, b, acc=acc))

    def test_hl_dot_reshape_k_1(self):
        """Test hl.dot with K=1 created through reshape."""
        self._test_reshape_k_1(lambda acc, a, b: hl.dot(a, b, acc=acc))

    def test_hl_dot_reshape_k_2(self):
        """Test hl.dot with K=2 created through reshape."""
        self._test_reshape_k_2(lambda acc, a, b: hl.dot(a, b, acc=acc))

    def test_hl_dot_reshape_m_2(self):
        """Test hl.dot with M=2 created through reshape."""
        self._test_reshape_m_2(lambda acc, a, b: hl.dot(a, b, acc=acc))

    def test_hl_dot_reshape_n_2(self):
        """Test hl.dot with N=2 created through reshape."""
        self._test_reshape_n_2(lambda acc, a, b: hl.dot(a, b, acc=acc))

    def test_mm_small_m_dim(self):
        """Test torch.mm with M=2 smaller than the minimum of 16 for tl.dot."""
        # Allow slightly larger absolute error for torch.mm small-dim tiles
        self._test_small_dims(
            m_dim=2,
            k_dim=32,
            n_dim=64,
            mm_func=lambda acc, a, b: acc + torch.mm(a, b),
            atol=6e-2,
            rtol=1e-2,
        )

    def test_mm_small_n_dim(self):
        """Test torch.mm with N=3 smaller than the minimum of 16 for tl.dot."""
        # Allow slightly larger absolute error for torch.mm small-dim tiles
        self._test_small_dims(
            m_dim=32,
            k_dim=64,
            n_dim=3,
            mm_func=lambda acc, a, b: acc + torch.mm(a, b),
            atol=6e-2,
            rtol=1e-2,
        )

    def test_mm_small_k_dim(self):
        """Test torch.mm with K=4 smaller than the minimum of 16 for tl.dot."""
        self._test_small_dims(
            m_dim=32,
            k_dim=4,
            n_dim=64,
            mm_func=lambda acc, a, b: acc + torch.mm(a, b),
        )

    def test_mm_multiple_small_dims(self):
        """Test torch.mm with multiple dims smaller than the minimum of 16 for tl.dot."""
        self._test_small_dims(
            m_dim=5,
            k_dim=6,
            n_dim=7,
            mm_func=lambda acc, a, b: acc + torch.mm(a, b),
            check_code=True,
            check_matmul_cast_pattern=True,
        )

    def test_mm_reshape_m_1(self):
        """Test torch.mm with M=1 created through reshape."""
        self._test_reshape_m_1(
            lambda acc, a, b: acc + torch.mm(a, b), rtol=1e-2, atol=5e-2
        )

    def test_mm_reshape_n_1(self):
        """Test torch.mm with N=1 created through reshape."""
        self._test_reshape_n_1(
            lambda acc, a, b: acc + torch.mm(a, b), rtol=1e-2, atol=5e-2
        )

    def test_mm_reshape_k_1(self):
        """Test torch.mm with K=1 created through reshape."""
        self._test_reshape_k_1(lambda acc, a, b: acc + torch.mm(a, b))

    def test_mm_reshape_k_2(self):
        """Test torch.mm with K=2 created through reshape."""
        self._test_reshape_k_2(
            lambda acc, a, b: acc + torch.mm(a, b), rtol=1e-2, atol=5e-2
        )

    def test_mm_reshape_m_2(self):
        """Test torch.mm with M=2 created through reshape."""
        self._test_reshape_m_2(
            lambda acc, a, b: acc + torch.mm(a, b), rtol=1e-2, atol=5e-2
        )

    def test_mm_reshape_n_2(self):
        """Test torch.mm with N=2 created through reshape."""
        self._test_reshape_n_2(
            lambda acc, a, b: acc + torch.mm(a, b), rtol=1e-2, atol=5e-2
        )

    def test_matmul_small_m_dim(self):
        """Test torch.matmul with M=2 smaller than the minimum of 16 for tl.dot."""
        # Allow slightly larger absolute error for small-dim tiles
        self._test_small_dims(
            m_dim=2,
            k_dim=32,
            n_dim=64,
            mm_func=lambda acc, a, b: acc + torch.matmul(a, b),
            atol=6e-2,
            rtol=1e-2,
        )

    def test_matmul_small_n_dim(self):
        """Test torch.matmul with N=3 smaller than the minimum of 16 for tl.dot."""
        # Allow slightly larger absolute error for small-dim tiles
        self._test_small_dims(
            m_dim=32,
            k_dim=64,
            n_dim=3,
            mm_func=lambda acc, a, b: acc + torch.matmul(a, b),
            atol=6e-2,
            rtol=1e-2,
        )

    def test_matmul_small_k_dim(self):
        """Test torch.matmul with K=4 smaller than the minimum of 16 for tl.dot."""
        self._test_small_dims(
            m_dim=32,
            k_dim=4,
            n_dim=64,
            mm_func=lambda acc, a, b: acc + torch.matmul(a, b),
        )

    def test_matmul_multiple_small_dims(self):
        """Test torch.matmul with multiple dims smaller than the minimum of 16 for tl.dot."""
        self._test_small_dims(
            m_dim=5,
            k_dim=6,
            n_dim=7,
            mm_func=lambda acc, a, b: acc + torch.matmul(a, b),
            check_code=True,
            check_matmul_cast_pattern=True,
        )

    def test_matmul_reshape_m_1(self):
        """Test torch.matmul with M=1 created through reshape."""
        self._test_reshape_m_1(
            lambda acc, a, b: acc + torch.matmul(a, b), rtol=1e-2, atol=6.3e-2
        )

    def test_matmul_reshape_n_1(self):
        """Test torch.matmul with N=1 created through reshape."""
        self._test_reshape_n_1(
            lambda acc, a, b: acc + torch.matmul(a, b), rtol=1e-2, atol=5e-2
        )

    def test_matmul_reshape_k_1(self):
        """Test torch.matmul with K=1 created through reshape."""
        self._test_reshape_k_1(lambda acc, a, b: acc + torch.matmul(a, b))

    def test_matmul_reshape_k_2(self):
        """Test torch.matmul with K=2 created through reshape."""
        self._test_reshape_k_2(
            lambda acc, a, b: acc + torch.matmul(a, b), rtol=1e-2, atol=5e-2
        )

    def test_matmul_reshape_m_2(self):
        """Test torch.matmul with M=2 created through reshape."""
        self._test_reshape_m_2(
            lambda acc, a, b: acc + torch.matmul(a, b), rtol=1e-2, atol=6.3e-2
        )

    def test_matmul_reshape_n_2(self):
        """Test torch.matmul with N=2 created through reshape."""
        self._test_reshape_n_2(
            lambda acc, a, b: acc + torch.matmul(a, b), rtol=1e-2, atol=5e-2
        )

    def _make_chained_dot_kernel(self, with_acc: bool = False):
        """Chained dot whose second dot has a dot-derived LHS and N=512.

        Repro for https://github.com/pytorch/helion/issues/3472: on sm100
        Triton promotes the dot-derived LHS to tensor memory and crashes with
        a misaligned address when the accumulator is wider than 256 columns.
        The wide dimension only appears in the second dot's RHS so the kernel
        also fits in shared memory on smaller GPUs (e.g. A10G).
        """

        @helion.kernel(
            autotune_effort="none",
            static_shapes=True,
            dot_precision=get_test_dot_precision(),
        )
        def chained_dot(
            q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
        ) -> torch.Tensor:
            m_dim, _ = q.size()
            n_dim, _ = k.size()
            _, out_dim = v.size()
            out = torch.empty([m_dim, out_dim], dtype=q.dtype, device=q.device)
            for tile_m in hl.tile(m_dim, block_size=64):
                q_tile = q[tile_m, :]
                acc = hl.zeros([tile_m, out_dim], dtype=torch.float32)
                for tile_n in hl.tile(n_dim, block_size=32):
                    k_tile = k[tile_n, :]
                    v_tile = v[tile_n, :]
                    qk = hl.dot(q_tile, torch.transpose(k_tile, 0, 1))
                    acc = hl.dot(qk.to(q_tile.dtype), v_tile, acc=acc)
                out[tile_m, :] = acc.to(q.dtype)
            return out

        @helion.kernel(
            autotune_effort="none",
            static_shapes=True,
            dot_precision=get_test_dot_precision(),
        )
        def chained_dot_no_acc(
            q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
        ) -> torch.Tensor:
            m_dim, _ = q.size()
            n_dim, _ = k.size()
            _, out_dim = v.size()
            out = torch.empty([m_dim, out_dim], dtype=q.dtype, device=q.device)
            for tile_m in hl.tile(m_dim, block_size=64):
                q_tile = q[tile_m, :]
                for tile_n in hl.tile(n_dim, block_size=32):
                    k_tile = k[tile_n, :]
                    v_tile = v[tile_n, :]
                    qk = hl.dot(q_tile, torch.transpose(k_tile, 0, 1))
                    qk2 = hl.dot(qk.to(q_tile.dtype), v_tile)
                    out[tile_m, :] = qk2
            return out

        return chained_dot if with_acc else chained_dot_no_acc

    @staticmethod
    def _make_chained_dot_args(
        with_acc: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        # A single inner iteration for the no-acc kernel so its full-slice
        # store is written exactly once (order-independent reference).
        n_dim = 64 if with_acc else 32
        q = torch.randn(32, 64, device=DEVICE, dtype=torch.bfloat16)
        k = torch.randn(n_dim, 64, device=DEVICE, dtype=torch.bfloat16)
        v = torch.randn(n_dim, 512, device=DEVICE, dtype=torch.bfloat16)
        return q, k, v

    @staticmethod
    def _chained_dot_ref(
        q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
    ) -> torch.Tensor:
        acc = torch.zeros(q.size(0), v.size(1), dtype=torch.float32, device=q.device)
        for i in range(0, k.size(0), 32):
            k_tile = k[i : i + 32].float()
            v_tile = v[i : i + 32].float()
            qk = (q.float() @ k_tile.T).to(q.dtype)
            acc = acc + qk.float() @ v_tile
        return acc.to(q.dtype)

    def test_chained_dot_wide_n(self):
        # https://github.com/pytorch/helion/issues/3472: misaligned address on
        # sm100 with the default config; exercises the split-M workaround there.
        for with_acc in (False, True):
            kernel = self._make_chained_dot_kernel(with_acc)
            args = self._make_chained_dot_args(with_acc)
            _, result = code_and_output(kernel, args)
            ref = self._chained_dot_ref(*args)
            torch.testing.assert_close(result, ref, atol=1.0, rtol=0.02)

    @skipIfRefEager("tests generated code")
    @skipIfNotTriton(
        "asserts Triton's sm100 TMEM-LHS dot workaround (tl.join of two M halves)"
    )
    @patch.object(_compat, "_sm100_dot_tmem_lhs_broken", lambda device: True)
    def test_chained_dot_wide_n_split_m_codegen(self):
        # With the sm100 workaround forced on, a dot-derived LHS with N=512
        # must be split into two M=32 dots (tl.join of the halves)...
        for with_acc in (False, True):
            kernel = self._make_chained_dot_kernel(with_acc)
            args = self._make_chained_dot_args(with_acc)
            code, result = code_and_output(kernel, args)
            self.assertIn("tl.join", code)
            ref = self._chained_dot_ref(*args)
            torch.testing.assert_close(result, ref, atol=1.0, rtol=0.02)

        # ...while a plain load-fed dot with the same shape must not be split.
        @helion.kernel(
            autotune_effort="none",
            static_shapes=True,
            dot_precision=get_test_dot_precision(),
        )
        def plain_dot(a: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
            m_dim, n_dim = a.size()
            _, d_dim = k.size()
            out = torch.empty([m_dim, d_dim], dtype=a.dtype, device=a.device)
            for tile_m in hl.tile(m_dim, block_size=64):
                a_tile = a[tile_m, :]
                out[tile_m, :] = hl.dot(a_tile, k[:, :]).to(a.dtype)
            return out

        a = torch.randn(64, 32, device=DEVICE, dtype=torch.bfloat16)
        k = torch.randn(32, 512, device=DEVICE, dtype=torch.bfloat16)
        code, result = code_and_output(plain_dot, (a, k))
        self.assertNotIn("tl.join", code)
        ref = (a.float() @ k.float()).to(a.dtype)
        torch.testing.assert_close(result, ref, atol=1.0, rtol=0.02)

    def test_scalar_arg_specialization_not_reused_across_values(self):
        """A runtime scalar epilogue arg must not poison later calls.

        ``s`` is a non-constexpr scalar threaded straight to the Triton
        launcher. Triton constant-folds a scalar arg equal to ``1`` into
        the compiled binary, but Helion reuses a single ``BoundKernel``
        across every value of ``s`` (only dtype/shape/stride/device feed
        the bind cache key). Whichever ``s`` value first primes a given
        Triton spec bakes its specialized binary in; a launcher whose
        spec key omits scalar specialization reuses that binary for
        every later call sharing the same tensor-pointer alignment -- so
        a kernel primed with ``s == 1`` silently returns ``x @ y + 1``
        for ``s == 5``.
        """

        @helion.kernel(
            config=helion.Config(block_sizes=[32, 32, 32]),
            dot_precision=get_test_dot_precision(),
        )
        def scaled_dot(x: torch.Tensor, y: torch.Tensor, s: int) -> torch.Tensor:
            m, k = x.size()
            _, n = y.size()
            out = torch.empty([m, n], dtype=x.dtype, device=x.device)
            for tile_m, tile_n in hl.tile([m, n]):
                acc = hl.zeros([tile_m, tile_n], dtype=x.dtype)
                for tile_k in hl.tile(k):
                    acc = hl.dot(x[tile_m, tile_k], y[tile_k, tile_n], acc=acc)
                out[tile_m, tile_n] = acc + s
            return out

        x = torch.randn(64, 64, device=DEVICE, dtype=torch.float32)
        y = torch.randn(64, 64, device=DEVICE, dtype=torch.float32)
        baseline = x @ y

        # Prime the launcher with the ``== 1`` specialization. Same
        # tensor alignment + knob state on both calls, so the only thing
        # that may differ is the scalar specialization.
        torch.testing.assert_close(
            scaled_dot(x, y, 1), baseline + 1, rtol=1e-2, atol=1e-1
        )
        torch.testing.assert_close(
            scaled_dot(x, y, 5), baseline + 5, rtol=1e-2, atol=1e-1
        )


# Define ref mode test failures
REF_EAGER_TEST_FAILURES = {
    "test_input_float8_e5m2_acc_None_dynamic_shape": "Matmul with float8_e5m2 dtype not supported in ref eager mode",
    "test_input_float8_e5m2_acc_None_static_shape": "Matmul with float8_e5m2 dtype not supported in ref eager mode",
    "test_input_float8_e5m2_acc_float32_dynamic_shape": "Matmul with float8_e5m2 dtype not supported in ref eager mode",
    "test_input_float8_e5m2_acc_float32_static_shape": "Matmul with float8_e5m2 dtype not supported in ref eager mode",
    "test_input_float8_e5m2_acc_int32_dynamic_shape": "Matmul with float8_e5m2 dtype not supported in ref eager mode",
    "test_input_float8_e5m2_acc_int32_static_shape": "Matmul with float8_e5m2 dtype not supported in ref eager mode",
    "test_input_int8_acc_None_dynamic_shape": "int8 @ int8 -> int32 is not supported in ref eager mode",
    "test_input_int8_acc_None_static_shape": "int8 @ int8 -> int32 is not supported in ref eager mode",
    "test_input_int8_acc_int32_dynamic_shape": "int8 @ int8 -> int32 is not supported in ref eager mode",
    "test_input_int8_acc_int32_static_shape": "int8 @ int8 -> int32 is not supported in ref eager mode",
}

# Define ref mode test failures for FP8 e4m3fn on GPUs with low compute capability (< 9.0)
REF_EAGER_TEST_FAILURES_FP8_E4M3FN_LOW_COMPUTE_CAP = {
    "test_input_float8_e4m3fn_acc_None_dynamic_shape": "Matmul with float8_e4m3fn dtype not supported on this GPU in ref eager mode",
    "test_input_float8_e4m3fn_acc_None_static_shape": "Matmul with float8_e4m3fn dtype not supported on this GPU in ref eager mode",
    "test_input_float8_e4m3fn_acc_float16_dynamic_shape": "Matmul with float8_e4m3fn dtype not supported on this GPU in ref eager mode",
    "test_input_float8_e4m3fn_acc_float16_static_shape": "Matmul with float8_e4m3fn dtype not supported on this GPU in ref eager mode",
    "test_input_float8_e4m3fn_acc_float32_dynamic_shape": "Matmul with float8_e4m3fn dtype not supported on this GPU in ref eager mode",
    "test_input_float8_e4m3fn_acc_float32_static_shape": "Matmul with float8_e4m3fn dtype not supported on this GPU in ref eager mode",
    "test_input_float8_e4m3fn_acc_int32_dynamic_shape": "Matmul with float8_e4m3fn dtype not supported on this GPU in ref eager mode",
    "test_input_float8_e4m3fn_acc_int32_static_shape": "Matmul with float8_e4m3fn dtype not supported on this GPU in ref eager mode",
}

# Dynamically generate test methods
for input_dtype, acc_dtype, static_shapes_option in itertools.product(
    INPUT_DTYPES, ACC_DTYPES, STATIC_SHAPES_OPTIONS
):
    # Create test method name
    input_dtype_name = str(input_dtype).split(".")[-1]
    acc_dtype_name = "None" if acc_dtype is None else str(acc_dtype).split(".")[-1]
    static_shapes_name = "static_shape" if static_shapes_option else "dynamic_shape"
    test_name = (
        f"test_input_{input_dtype_name}_acc_{acc_dtype_name}_{static_shapes_name}"
    )

    # Create and add the test method
    _test_func = make_test_function(input_dtype, acc_dtype, static_shapes_option)
    _test_func.__name__ = test_name

    # Skip int accumulator with floating-point inputs — not a meaningful configuration
    if acc_dtype is torch.int32 and input_dtype in (
        torch.float16,
        torch.float32,
        torch.bfloat16,
        torch.float8_e4m3fn,
        torch.float8_e5m2,
    ):
        _test_func = unittest.skip(
            "skip: int accumulator with float matmul is not supported"
        )(_test_func)

    # Apply skipIfRefEager decorator if needed
    if test_name in REF_EAGER_TEST_FAILURES:
        _test_func = skipIfRefEager(REF_EAGER_TEST_FAILURES[test_name])(_test_func)
    elif test_name in REF_EAGER_TEST_FAILURES_FP8_E4M3FN_LOW_COMPUTE_CAP:
        # For e4m3fn tests, only skip if GPU capability < 9
        _test_func = skipIfFn(
            lambda: (
                in_ref_eager_mode()
                and torch.cuda.is_available()
                and torch.cuda.get_device_capability(0)[0] < 9
            ),
            reason=REF_EAGER_TEST_FAILURES_FP8_E4M3FN_LOW_COMPUTE_CAP[test_name],
        )(_test_func)

    setattr(TestDot, test_name, _test_func)


@onlyBackends(["triton", "pallas", "cute"])
class TestDotPrecision(TestCase):
    @parametrize(
        "backend, env_var, env_val, expected",
        [
            ("triton", "TRITON_F32_DEFAULT", "default", "default"),
            ("triton", "TRITON_F32_DEFAULT", "high", "high"),
            ("triton", "TRITON_F32_DEFAULT", "highest", "highest"),
            ("triton", "TRITON_F32_DEFAULT", "tf32", "tf32"),
            ("triton", "TRITON_F32_DEFAULT", "tf32x3", "tf32x3"),
            ("triton", "TRITON_F32_DEFAULT", "ieee", "ieee"),
            ("pallas", "JAX_DEFAULT_MATMUL_PRECISION", "default", "default"),
            ("pallas", "JAX_DEFAULT_MATMUL_PRECISION", "high", "high"),
            ("pallas", "JAX_DEFAULT_MATMUL_PRECISION", "highest", "highest"),
            ("pallas", "JAX_DEFAULT_MATMUL_PRECISION", "bfloat16", "default"),
            ("pallas", "JAX_DEFAULT_MATMUL_PRECISION", "tensorfloat32", "default"),
            ("pallas", "JAX_DEFAULT_MATMUL_PRECISION", "float32", "default"),
        ],
    )
    def test_env_var_overrides(
        self, backend: str, env_var: str, env_val: str, expected: str
    ) -> None:
        from unittest.mock import patch

        with patch.dict(os.environ, {env_var: env_val, "HELION_BACKEND": backend}):
            settings = helion.Settings()
            self.assertEqual(settings.dot_precision, expected)

    def test_env_var_overrides_invalid(self) -> None:
        from unittest.mock import patch

        with (
            patch.dict(
                os.environ,
                {"TRITON_F32_DEFAULT": "invalid", "HELION_BACKEND": "triton"},
            ),
            self.assertRaises(ValueError),
        ):
            helion.Settings()

        with (
            patch.dict(
                os.environ,
                {"JAX_DEFAULT_MATMUL_PRECISION": "invalid", "HELION_BACKEND": "pallas"},
            ),
            self.assertRaises(ValueError),
        ):
            helion.Settings()

    _PR_TF32 = "input_precision='tf32'"
    _PR_TF32x3 = "input_precision='tf32x3'"
    _PR_IEEE = "input_precision='ieee'"
    _PR_DEFAULT = "precision='default'"

    @skipIfRocm("No support for tf32x3 and no tf32 in some ROCm hardware")
    @skipIfRefEager("Codegen inspection not applicable in ref eager mode")
    @parametrize(
        "helion_precision, expected_triton, expected_pallas",
        [
            ("default", _PR_TF32, _PR_DEFAULT),
            ("high", _PR_TF32x3, _PR_DEFAULT),
            ("highest", _PR_IEEE, _PR_DEFAULT),
            ("tf32", _PR_TF32, _PR_DEFAULT),
            ("tf32x3", _PR_TF32x3, _PR_DEFAULT),
            ("ieee", _PR_IEEE, _PR_DEFAULT),
        ],
    )
    def test_dot_precision_codegen(
        self, helion_precision: str, expected_triton: str, expected_pallas: str
    ) -> None:
        backend = _get_backend()
        if backend == "cute" and not get_cute_mma_support().tcgen05_tf32:
            self.skipTest(
                "CuTe only maps dot_precision onto the tcgen05 tf32 MMA; this "
                "GPU has none, so every precision emits the same exact code"
            )
        # CuTe keeps a 32x32 fp32 tile on its exact scalar path whatever the
        # precision; a tcgen05-sized tile shows the tf32 mapping.
        size, block_sizes = (
            (256, [128, 128, 32]) if backend == "cute" else (32, [32, 32, 32])
        )

        x = torch.randn(size, size, device=DEVICE, dtype=torch.float32)
        y = torch.randn(size, size, device=DEVICE, dtype=torch.float32)

        def make_kernel(precision: str):
            @helion.kernel(
                config=helion.Config(block_sizes=block_sizes),
                dot_precision=precision,
            )
            def matmul_kernel(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
                m, k = x.size()
                _, n = y.size()
                out = torch.empty([m, n], dtype=torch.float32, device=x.device)
                for tile_m, tile_n in hl.tile([m, n]):
                    acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
                    for tile_k in hl.tile(k):
                        acc = hl.dot(x[tile_m, tile_k], y[tile_k, tile_n], acc=acc)
                    out[tile_m, tile_n] = acc
                return out

            return matmul_kernel

        code, _ = code_and_output(make_kernel(helion_precision), (x, y))
        if backend == "triton":
            self.assertIn(expected_triton, code)
        elif backend == "pallas":
            self.assertIn(expected_pallas, code)
        elif backend == "cute":
            # Only tf32 may take the tf32 tcgen05 MMA; the others stay exact.
            self.assertEqual(
                "cutlass.TFloat32" in code, expected_triton == self._PR_TF32
            )


instantiate_parametrized_tests(TestDotPrecision)


if __name__ == "__main__":
    unittest.main()
