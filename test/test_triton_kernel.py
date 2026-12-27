from __future__ import annotations

import math as nested_math
from types import FunctionType
import unittest

import torch

from helion.runtime.settings import _get_backend

if _get_backend() not in ("triton", "tileir"):
    raise unittest.SkipTest("triton not available")

import triton
import triton.language as tl

import helion
from helion._compat import supports_torch_compile_template_lowering
from helion._compat import use_tileir_tunables
from helion._compiler._dynamo.variables import torch_compile_captures_kernel_hop
from helion._testing import DEVICE
from helion._testing import RefEagerTestDisabled
from helion._testing import TestCase
from helion._testing import code_and_output
from helion._testing import onlyBackends
import helion.language as hl

# Global constant used by triton kernel
# Use tl.constexpr() for float constants to make them accessible in @triton.jit functions
GLOBAL_SCALE_FACTOR = tl.constexpr(2.0)
GLOBAL_EPSILON = tl.constexpr(1e-6)
OFFSETS = tl.constexpr((2, 3))
FACTOR = 3
OUTPUT_DTYPE = tl.dtype("int32")
PTR = tl.pi32_t
CONST_PTR = tl.constexpr(PTR)


# Mirror two imported functions with the same defining name and different
# module globals, without importing extra test modules.
def _inc():
    def transform(x, scale=GLOBAL_SCALE_FACTOR):
        return x + scale + GLOBAL_SCALE_FACTOR

    return triton.jit(transform)


def _times_five():
    def transform(x):
        return x * GLOBAL_SCALE_FACTOR

    return triton.jit(
        FunctionType(
            transform.__code__,
            {**globals(), "GLOBAL_SCALE_FACTOR": tl.constexpr(5.0)},
        )
    )


inc = _inc()
times_five = _times_five()


@triton.jit
def difference(x):
    return inc(x) - times_five(x)


@triton.jit
def with_defaults(
    x, dtype: tl.constexpr = OUTPUT_DTYPE, offsets: tl.constexpr = OFFSETS
):
    return x.to(dtype) + offsets[0]


@triton.constexpr_function
def nested_constant(n):
    return sum(nested_math.ceil(FACTOR) for _ in range(n))


@triton.jit
def default_user(x):
    return with_defaults(x) + x.to(OUTPUT_DTYPE) + OFFSETS[1] + nested_constant(2)


@triton.jit
def pointer_roundtrip(x):
    return x.to(PTR).to(tl.int64)


@triton.jit
def constexpr_pointer_roundtrip(x):
    return x.to(CONST_PTR).to(tl.int64)


def plain_add(x):
    return add_pairs(x, 2)


@triton.jit
def add_pairs(a, b):
    return a + b


# Helper function used by nested helpers
@triton.jit
def _helper_add_one(x):
    return x + 1.0


# Triton kernel that uses multiple global variables
@triton.jit
def normalize_with_globals(a):
    return a * GLOBAL_SCALE_FACTOR + GLOBAL_EPSILON


# Triton kernel with nested helper calls
@triton.jit
def _helper_double(x):
    return x * 2.0


@triton.jit
def _helper_process(x):
    doubled = _helper_double(x)
    return _helper_add_one(doubled)


@triton.jit
def nested_helper_calls(a):
    return _helper_process(a)


@triton.jit
def pairwise_ops(a, b):
    sum_val = a + b
    prod_val = a * b
    return sum_val, prod_val


@triton.jit
def vector_mix_norm(a, b):
    mixed = tl.where(a > b, a - b, a + b)
    l2sq = tl.sum(mixed * mixed)
    inv = tl.rsqrt(tl.maximum(l2sq, 1e-12))
    return mixed * inv


@triton.jit
def side_effect_noop(x):
    # Use debug_barrier as a side-effect that doesn't require output
    tl.debug_barrier()


@helion.kernel(autotune_effort="none")
def triton_kernel_add_pairs(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.shape):
        x_val = x[tile]
        y_val = y[tile]
        # Pass by function name string to avoid closures in kernels
        result = hl.triton_kernel("add_pairs", args=(x_val, y_val), output_like=x_val)
        out[tile] = result
    return out


@onlyBackends(["triton"])
class TestTritonKernel(RefEagerTestDisabled, TestCase):
    def test_independent_inline_modules(self) -> None:
        @helion.kernel(autotune_effort="none")
        def k(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.shape):
                value = x[tile]
                first = hl.triton_kernel(
                    "SCALE = tl.constexpr(3)\n"
                    "def entry(x):\n    return operation(x, SCALE)\n"
                    "def operation(x, SCALE):\n    return x + SCALE",
                    args=(value,),
                    output_like=value,
                )
                out[tile] = hl.triton_kernel(
                    "SCALE = tl.constexpr(5)\n"
                    "def entry(x):\n    return operation(x, 2) + SCALE\n"
                    "def operation(x, SCALE):\n    return x * SCALE",
                    args=(first,),
                    output_like=value,
                )
            return out

        x = torch.arange(65536, device=DEVICE, dtype=torch.int32)
        torch.testing.assert_close(k(x), (x + 3) * 2 + 5)

    def test_unsupported_inline_import(self) -> None:
        @helion.kernel(autotune_effort="none")
        def k(x: torch.Tensor, src: hl.constexpr) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.shape):
                out[tile] = hl.triton_kernel(src, args=(x[tile],), output_like=x[tile])
            return out

        x = torch.ones(32, device=DEVICE)
        for line in ("from triton.language import *", "from .m import op"):
            with self.assertRaisesRegex(
                helion.exc.Base, "absolute imports with explicit names"
            ):
                k(x, f"{line}\ndef entry(x): return x + 1")

    def test_inline_module_import(self) -> None:
        @helion.kernel(autotune_effort="none")
        def k(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.shape):
                value = x[tile]
                out[tile] = hl.triton_kernel(
                    "import triton.language as lang\n"
                    "def entry(v):\n    return lang.where(v >= 0, v + 2, v - 3)",
                    args=(value,),
                    output_like=value,
                )
            return out

        x = torch.arange(-8, 8, device=DEVICE, dtype=torch.int32)
        torch.testing.assert_close(k(x), torch.where(x >= 0, x + 2, x - 3))

    def test_inline_module_definition_order(self) -> None:
        @helion.kernel(autotune_effort="none")
        def k(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.shape):
                value = x[tile]
                out[tile] = hl.triton_kernel(
                    "def entry(x):\n    return second(alias(x))\n"
                    "def helper(x):\n    return x * 2\n"
                    "alias = helper\n"
                    "def second(x, n=len(alias.arg_names)):\n    return x + n",
                    args=(value,),
                    output_like=value,
                )
            return out

        x = torch.arange(16, device=DEVICE, dtype=torch.int32)
        torch.testing.assert_close(k(x), x * 2 + 1)

    def test_same_named_jit_dependencies(self) -> None:
        @helion.kernel(autotune_effort="none")
        def k(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.shape):
                value = x[tile]
                out[tile] = hl.triton_kernel(
                    difference, args=(value,), output_like=value
                )
            return out

        x = torch.arange(-4, 4, device=DEVICE, dtype=torch.float32)
        torch.testing.assert_close(k(x), x + 4 - x * 5)

    def test_plain_function_and_forward_constant(self) -> None:
        @helion.kernel(autotune_effort="none")
        def k(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.shape):
                value = x[tile]
                first = hl.triton_kernel(plain_add, args=(value,), output_like=value)
                out[tile] = hl.triton_kernel(
                    "LOW: int\n"
                    "def entry(x, n=LOW+SCALE):\n    return plain_add(x) + n\n"
                    "LOW, OTHER = (3, 7)\nMETA = (SCALE := 2)\n"
                    "def plain_add(x):\n    return x * 3",
                    args=(first,),
                    output_like=value,
                )
            return out

        x = torch.arange(16, device=DEVICE, dtype=torch.int32)
        torch.testing.assert_close(k(x), (x + 2) * 3 + 5)

    def test_pointer_dtype_globals(self) -> None:
        @helion.kernel(autotune_effort="none")
        def k(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.shape):
                value = x[tile]
                result = hl.triton_kernel(
                    pointer_roundtrip, args=(value,), output_like=value
                )
                out[tile] = hl.triton_kernel(
                    constexpr_pointer_roundtrip, args=(result,), output_like=value
                )
            return out

        # The pointers are only converted back to integers, never read.
        x = torch.arange(32, device=DEVICE, dtype=torch.int64)
        torch.testing.assert_close(k(x), x)

    def test_tuple_and_dtype_defaults(self) -> None:
        @helion.kernel(autotune_effort="none")
        def k(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.shape):
                out[tile] = hl.triton_kernel(
                    default_user, args=(x[tile],), output_like=x[tile]
                )
            return out

        x = torch.arange(32, device=DEVICE, dtype=torch.int32)
        torch.testing.assert_close(k(x), 2 * x + 11)

    def test_inline_constexpr_helper(self) -> None:
        @helion.kernel(autotune_effort="none")
        def k(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.shape):
                value = x[tile]
                out[tile] = hl.triton_kernel(
                    "def entry(x):\n    return x + offset(5)\n"
                    "from triton import constexpr_function as compile_time\n"
                    "@compile_time\n"
                    "def offset(value):\n    return len(range(value))",
                    args=(value,),
                    output_like=value,
                )
            return out

        x = torch.arange(16, device=DEVICE, dtype=torch.int32)
        torch.testing.assert_close(k(x), x + 5)

    def test_default_cache_identity(self) -> None:
        @helion.kernel(
            static_shapes=True, autotune_effort="none", output_origin_lines=False
        )
        def k(x: torch.Tensor, source: hl.constexpr) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.shape):
                out[tile] = hl.triton_kernel(
                    source, args=(x[tile],), output_like=x[tile]
                )
            return out

        x = torch.arange(32, device=DEVICE, dtype=torch.int32)
        for n in (-1, -2):
            source = f"def entry(x, n={n}): return x + n"
            torch.testing.assert_close(k(x, source), x + n)
        source = (
            "def entry(x, n=(lambda helper: helper)(1)):\n    return helper(x) + n\n"
            "def helper(x, m=len(entry.__name__)):\n    return x + m"
        )
        torch.testing.assert_close(k(x, source), x + 6)
        updated = (
            "(N := 1)\nN += (M := 2)\n"
            "def entry(x, n=(P := N)): return read(x) + n\n"
            "def read(x, m=M, p=P): return x + m + p\n"
            "M = 8\nN = 9\nP = 10"
        )
        torch.testing.assert_close(k(x, updated), x + 8)
        ordered = (
            "A = [0]\nA[(M := 0)] = 1\nflag = False\n"
            "@triton.jit(debug=(flag := True))\n"
            "def entry(x, n=int(flag) + M): return x + n\nM = 3"
        )
        torch.testing.assert_close(k(x, ordered), x + 1)
        repeated = (
            "def entry(x): return read(x)\n"
            "def helper(x): return x\n"
            "first = helper\n"
            "def helper(x): return x + 1\n"
            "def read(x, n=len(helper.__name__)): return helper(x) - first(x) + n"
        )
        torch.testing.assert_close(k(x, repeated), torch.full_like(x, 7))
        for op in ("minimum", "maximum"):
            source = (
                f"from triton.language import {op} as op\ndef entry(x): return op(x, 0)"
            )
            expected = getattr(torch, op)(x, torch.zeros_like(x))
            torch.testing.assert_close(k(x, source), expected)

    @unittest.skipUnless(
        supports_torch_compile_template_lowering()
        and torch_compile_captures_kernel_hop("triton"),
        "needs Helion template lowering",
    )
    def test_inline_under_inductor(self) -> None:
        @helion.kernel(static_shapes=True, autotune_effort="none")
        def k(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.shape):
                out[tile] = hl.triton_kernel(
                    "from triton.runtime.jit import jit as compile_fn\n"
                    "@compile_fn\ndef k(x): return x + 1",
                    args=(x[tile],),
                    output_like=x[tile],
                )
            return out

        x = torch.arange(32, device=DEVICE, dtype=torch.int32)
        # TileIR lacks the KernelMetadata.shared field required by
        # Inductor's static launcher. Still run the generated wrapper.
        with torch._inductor.config.patch(
            {"use_static_cuda_launcher": False} if use_tileir_tunables() else {}
        ):
            actual = torch.compile(lambda x: k(x), fullgraph=True, dynamic=False)(x)
        torch.testing.assert_close(actual, x + 1)

    def test_triton_kernel_simple_add(self) -> None:
        x = torch.randn(128, device=DEVICE, dtype=torch.float32)
        y = torch.randn_like(x)
        code, result = code_and_output(triton_kernel_add_pairs, (x, y))
        self.assertIn("@triton.jit", code)
        self.assertIn("add_pairs", code)
        torch.testing.assert_close(result, x + y)

    def test_triton_kernel_multi_output(self) -> None:
        @helion.kernel(autotune_effort="none")
        def k(x: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            sum_out = torch.empty_like(x)
            prod_out = torch.empty_like(x)
            for tile in hl.tile(x.shape):
                x_val = x[tile]
                y_val = y[tile]
                sum_val, prod_val = hl.triton_kernel(
                    "pairwise_ops",
                    args=(x_val, y_val),
                    output_like=(x_val, x_val),
                )
                sum_out[tile] = sum_val
                prod_out[tile] = prod_val
            return sum_out, prod_out

        x = torch.randn(64, device=DEVICE, dtype=torch.float32)
        y = torch.randn_like(x)
        code, (sum_result, prod_result) = code_and_output(k, (x, y))
        self.assertIn("pairwise_ops", code)
        torch.testing.assert_close(sum_result, x + y)
        torch.testing.assert_close(prod_result, x * y)

    def test_triton_kernel_tl_ops(self) -> None:
        @helion.kernel(autotune_effort="none")
        def k(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.shape):
                x_val = x[tile]
                y_val = y[tile]
                out[tile] = hl.triton_kernel(
                    "vector_mix_norm",
                    args=(x_val, y_val),
                    output_like=x_val,
                )
            return out

        x = torch.randn(96, device=DEVICE, dtype=torch.float32)
        y = torch.randn_like(x)
        code, result = code_and_output(k, (x, y))
        self.assertIn("vector_mix_norm", code)

        bs = 32
        expected = torch.empty_like(x)
        for i in range(0, x.numel(), bs):
            xa = x[i : i + bs]
            ya = y[i : i + bs]
            mixed = torch.where(xa > ya, xa - ya, xa + ya)
            l2sq = torch.sum(mixed * mixed)
            inv = torch.rsqrt(
                torch.maximum(l2sq, torch.tensor(1e-12, device=DEVICE, dtype=x.dtype))
            )
            expected[i : i + bs] = mixed * inv
        torch.testing.assert_close(result, expected, rtol=1e-5, atol=1e-5)

    def test_triton_kernel_with_multiple_globals(self) -> None:
        """Test that triton_kernel correctly copies global variables."""

        @helion.kernel(autotune_effort="none")
        def k(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.shape):
                x_val = x[tile]
                out[tile] = hl.triton_kernel(
                    "normalize_with_globals",
                    args=(x_val,),
                    output_like=x_val,
                )
            return out

        x = torch.randn(128, device=DEVICE, dtype=torch.float32)
        code, result = code_and_output(k, (x,))
        # Verify both global variables are copied
        self.assertIn("GLOBAL_SCALE_FACTOR", code)
        self.assertIn("GLOBAL_EPSILON", code)
        self.assertIn("normalize_with_globals", code)
        # Use .value to extract the raw float from tl.constexpr for comparison
        torch.testing.assert_close(
            result, x * GLOBAL_SCALE_FACTOR.value + GLOBAL_EPSILON.value
        )

    def test_triton_kernel_with_nested_helpers(self) -> None:
        """Test that triton_kernel correctly copies nested helper functions."""

        @helion.kernel(autotune_effort="none")
        def k(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.shape):
                x_val = x[tile]
                out[tile] = hl.triton_kernel(
                    "nested_helper_calls",
                    args=(x_val,),
                    output_like=x_val,
                )
            return out

        x = torch.randn(128, device=DEVICE, dtype=torch.float32)
        code, result = code_and_output(k, (x,))
        # Verify all nested helper functions are copied
        self.assertIn("nested_helper_calls", code)
        self.assertIn("_helper_process", code)
        self.assertIn("_helper_double", code)
        self.assertIn("_helper_add_one", code)
        # Expected: (x * 2.0) + 1.0
        torch.testing.assert_close(result, x * 2.0 + 1.0)

    def test_triton_kernel_output_like_none(self) -> None:
        """Test that triton_kernel with output_like=None emits the call."""

        @helion.kernel(autotune_effort="none")
        def k(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.shape):
                x_val = x[tile]
                # Call triton_kernel with output_like=None (side-effect only)
                hl.triton_kernel(
                    "side_effect_noop",
                    args=(x_val,),
                    output_like=None,
                )
                out[tile] = x_val
            return out

        x = torch.randn(128, device=DEVICE, dtype=torch.float32)
        code, result = code_and_output(k, (x,))
        # Verify the side-effect function is included in generated code
        self.assertIn("side_effect_noop", code)
        self.assertIn("tl.debug_barrier", code)
        # Output should be unchanged (side_effect_noop doesn't modify x_val)
        torch.testing.assert_close(result, x)

    def test_triton_kernel_function_object(self) -> None:
        """Test that triton_kernel accepts function objects directly (not just function string names)."""

        @helion.kernel(autotune_effort="none")
        def k(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.shape):
                x_val = x[tile]
                y_val = y[tile]
                # Pass function object directly instead of string name
                result = hl.triton_kernel(
                    add_pairs, args=(x_val, y_val), output_like=x_val
                )
                out[tile] = result
            return out

        x = torch.randn(128, device=DEVICE, dtype=torch.float32)
        y = torch.randn_like(x)
        code, result = code_and_output(k, (x, y))
        self.assertIn("@triton.jit", code)
        self.assertIn("add_pairs", code)
        torch.testing.assert_close(result, x + y)

    def test_triton_kernel_function_object_with_helpers(self) -> None:
        """Test that triton_kernel with function object correctly copies nested helpers."""

        @helion.kernel(autotune_effort="none")
        def k(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.shape):
                x_val = x[tile]
                # Pass function object directly
                out[tile] = hl.triton_kernel(
                    nested_helper_calls,
                    args=(x_val,),
                    output_like=x_val,
                )
            return out

        x = torch.randn(128, device=DEVICE, dtype=torch.float32)
        code, result = code_and_output(k, (x,))
        # Verify all nested helper functions are copied
        self.assertIn("nested_helper_calls", code)
        self.assertIn("_helper_process", code)
        self.assertIn("_helper_double", code)
        self.assertIn("_helper_add_one", code)
        # Expected: (x * 2.0) + 1.0
        torch.testing.assert_close(result, x * 2.0 + 1.0)


if __name__ == "__main__":
    import unittest

    unittest.main()
