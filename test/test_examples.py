from __future__ import annotations

import contextlib
import copy
import itertools
import math
from pathlib import Path
import tempfile
import typing
import unittest
from unittest.mock import Mock
from unittest.mock import patch
import warnings

from packaging import version
import pytest
import torch
from torch._decomp.decompositions import silu as core_silu
import torch._inductor.decomposition as inductor_decomp
from torch._subclasses.fake_tensor import FakeTensorMode
from torch.nn.attention.flex_attention import create_block_mask
from torch.nn.attention.flex_attention import create_mask
import torch.nn.functional as F
from torch.testing._internal.common_utils import instantiate_parametrized_tests
from torch.testing._internal.common_utils import parametrize

import helion
from helion import _compat
from helion._testing import DEVICE
from helion._testing import EXAMPLES_DIR
from helion._testing import HALF_DTYPE
from helion._testing import LONG_INT_TYPE
from helion._testing import CosSimilarity
from helion._testing import RefEagerTestBase
from helion._testing import TestCase
from helion._testing import _get_backend
from helion._testing import check_example
from helion._testing import float32_matmul_precision
from helion._testing import get_test_float32_matmul_precision
from helion._testing import import_example
from helion._testing import import_path
from helion._testing import in_ref_eager_mode
from helion._testing import is_rocm
from helion._testing import onlyBackends
from helion._testing import onlyOn
from helion._testing import output_only
from helion._testing import skipIfA10G
from helion._testing import skipIfCudaCapabilityLessThan
from helion._testing import skipIfFn
from helion._testing import skipIfNotCUDA
from helion._testing import skipIfNotTriton
from helion._testing import skipIfPallas
from helion._testing import skipIfPallasInterpret
from helion._testing import skipIfPallasTpu
from helion._testing import skipIfRefEager
from helion._testing import skipIfSharedMemoryLessThan
from helion._testing import skipIfTileIR
from helion._testing import skipIfXPU
from helion._testing import skipUnlessTensorDescriptor
from helion._testing import xfailIfPallas
from helion._testing import xfailIfPallasInterpret
from helion._testing import xfailIfPallasTpu
from helion._testing import xfailIfTileIR
from helion._testing.paged_attention_batch import KV_HEAD_FROM_THE_END
from helion._testing.paged_attention_batch import PARTIAL_FULL_TILES
from helion._testing.paged_attention_batch import POOL_SIZE_SPECIALIZED
from helion._testing.paged_attention_batch import TABLE_SIZE_SPECIALIZED
from helion._testing.paged_attention_batch import example_variant
from helion._testing.paged_attention_batch import fused_projection_query
from helion._testing.paged_attention_batch import kernel_arguments
from helion._testing.paged_attention_batch import one_element_table_batch
from helion._testing.paged_attention_batch import one_page_pool_batch
from helion._testing.paged_attention_batch import paged_batch
from helion._testing.paged_attention_batch import shared_page_batch
import helion.language as hl
from helion.runtime.config import Config
from helion.runtime.ref_mode import is_ref_mode_enabled
from helion.runtime.settings import is_pallas_interpret

_orig_cudnn_fp32_precision: str = "none"
_orig_float32_matmul_precision: str = "none"


def _compile_only(
    fn: helion.Kernel,
    args: tuple[object, ...],
    **kwargs: object,
) -> object:
    bound = fn.bind(args)
    if kwargs:
        config = Config(
            # pyrefly: ignore [bad-argument-type]
            **kwargs
        )
    elif fn.configs:
        (config,) = fn.configs
    else:
        config = bound.config_spec.default_config()
    for key in bound.config_spec.unsupported_config_keys(config.config):
        config.config.pop(key, None)
    if is_ref_mode_enabled(bound.kernel.settings):
        bound._config = config
        return bound
    return bound.compile_config(config)


@contextlib.contextmanager
def _core_silu_decomposition() -> typing.Iterator[None]:
    """Trace ``aten.silu`` with the core decomposition instead of Inductor's.

    Inductor's custom silu decomposition (pytorch PR #171723) changes the
    codegen between torch 2.9 and nightly.  ``fast_random_decomps()`` caches
    a copy of the decomposition table, so the cache is cleared on entry, for
    the patch to take effect, and again on exit: otherwise every later kernel
    in the process traces silu with the core decomposition.
    """

    def clear_cache() -> None:
        if hasattr(inductor_decomp.fast_random_decomps, "cache_clear"):
            inductor_decomp.fast_random_decomps.cache_clear()

    clear_cache()
    try:
        with patch.dict(
            inductor_decomp.decompositions, {torch.ops.aten.silu.default: core_silu}
        ):
            yield
    finally:
        clear_cache()


def setUpModule() -> None:
    global _orig_cudnn_fp32_precision, _orig_float32_matmul_precision
    cudnn_conv = torch.backends.cudnn.conv  # pyrefly: ignore[missing-attribute]
    _orig_cudnn_fp32_precision = cudnn_conv.fp32_precision
    _orig_float32_matmul_precision = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision(get_test_float32_matmul_precision())
    cudnn_conv.fp32_precision = "tf32"


def tearDownModule() -> None:
    cudnn_conv = torch.backends.cudnn.conv  # pyrefly: ignore[missing-attribute]
    torch.set_float32_matmul_precision(_orig_float32_matmul_precision)
    cudnn_conv.fp32_precision = _orig_cudnn_fp32_precision


@onlyBackends(["triton", "cute", "pallas"])
class TestExamples(RefEagerTestBase, TestCase):
    def test_add(self):
        args = (
            torch.randn([512, 512], device=DEVICE, dtype=torch.float32),
            torch.randn([512], device=DEVICE, dtype=HALF_DTYPE),
        )
        check_example("add", args, sum(args), block_sizes=[128, 1], flatten_loop=True)

    def test_add_loop_order(self):
        args = (
            torch.randn([512, 512], device=DEVICE, dtype=torch.float32),
            torch.randn([512, 512], device=DEVICE, dtype=HALF_DTYPE),
        )
        check_example(
            "add", args, sum(args), block_sizes=[256, 128], loop_orders=[[1, 0]]
        )

    @skipIfSharedMemoryLessThan(
        131072, reason="block sizes exceed device shared memory limit"
    )
    def test_matmul(self):
        args = (
            torch.randn([1024, 256], device=DEVICE, dtype=torch.float32),
            torch.randn([256, 512], device=DEVICE, dtype=torch.float32),
        )
        check_example(
            "matmul",
            args,
            args[0] @ args[1],
            block_sizes=[128, 128, 128],
        )

    @skipIfNotTriton("the matmul backward uses the split-K kernel on Triton only")
    def test_matmul_split_k_partials(self):
        # k = 1200 splits into 8 chunks of 160 (5 tiles) with a short last one,
        # and m and n are not multiples of the tile: split_k=1 stores, split_k=8
        # adds the partial sums of 8 programs per tile and scales the sum.
        args = (
            torch.randn([1200, 72], device=DEVICE, dtype=HALF_DTYPE).T,
            torch.randn([1200, 40], device=DEVICE, dtype=HALF_DTYPE),
            2.0,
        )
        expected = 2.0 * (args[0].float() @ args[1].float())
        for split_k in (1, 8):
            check_example(
                "matmul",
                args,
                expected.to(HALF_DTYPE),
                fn_name="matmul_split_k_partials",
                block_sizes=[32, 32, 32],
                split_k=split_k,
            )
        # m = n = 128, k = 64: the partials are capped at one slice, so
        # split_k=8 sums a single chunk.
        args = (
            torch.randn([64, 128], device=DEVICE, dtype=HALF_DTYPE).T,
            torch.randn([64, 128], device=DEVICE, dtype=HALF_DTYPE),
            1.0,
        )
        check_example(
            "matmul",
            args,
            (args[0].float() @ args[1].float()).to(HALF_DTYPE),
            fn_name="matmul_split_k_partials",
            block_sizes=[32, 32, 16],
            split_k=8,
        )
        # alpha scales the sum of the partials: partial sums of +16 and -16
        # scaled by 2**125 one by one would overflow to inf - inf.
        y = torch.ones([32, 16], device=DEVICE)
        y[16:] = -1
        check_example(
            "matmul",
            (torch.ones([16, 32], device=DEVICE), y, 2.0**125),
            torch.zeros([16, 16], device=DEVICE),
            fn_name="matmul_split_k_partials",
            block_sizes=[16, 16, 16],
            split_k=2,
        )

    def test_matmul_default(self):
        """Matmul without explicit block_sizes to exercise autotuner defaults."""
        args = (
            torch.randn([1024, 1024], device=DEVICE, dtype=torch.float32),
            torch.randn([1024, 1024], device=DEVICE, dtype=torch.float32),
        )
        check_example(
            "matmul",
            args,
            args[0] @ args[1],
        )

    def test_matmul_bias_epilogue_wrapper(self):
        from typing import Any
        from typing import Callable
        from typing import NamedTuple

        class BiasEpilogue(NamedTuple):
            bias: torch.Tensor

            @property
            def fn(
                self,
            ) -> Callable[[torch.Tensor, tuple[torch.Tensor, ...]], torch.Tensor]:
                bias = self.bias

                def epilogue(
                    acc: torch.Tensor, tile: tuple[torch.Tensor, ...]
                ) -> torch.Tensor:
                    return acc + bias[tile[1]]

                return epilogue

            def __call__(
                self, acc: torch.Tensor, tile: tuple[torch.Tensor, ...]
            ) -> torch.Tensor:
                return self.fn(acc, tile)

            @property
            def __closure__(self) -> tuple[Any, ...] | None:
                return self.fn.__closure__

        a = torch.randn([128, 64], device=DEVICE, dtype=torch.float32)
        b = torch.randn([64, 96], device=DEVICE, dtype=torch.float32)
        bias = torch.randn([96], device=DEVICE, dtype=torch.float32)

        check_example(
            "matmul",
            (a, b, BiasEpilogue(bias)),
            a @ b + bias,
            block_sizes=[32, 32, 32],
        )

    def test_matmul_bf16_tcgen05(self):
        """Matmul at 256^3 bf16 — fixture sized just above the cute
        tcgen05 admission floor (M >= 64 divisible by 64) so the cute
        autotune sub-sweep fires the ``uses_tcgen05`` codegen marker.
        """
        args = (
            torch.randn([256, 256], device=DEVICE, dtype=torch.bfloat16),
            torch.randn([256, 256], device=DEVICE, dtype=torch.bfloat16),
        )
        check_example(
            "matmul",
            args,
            args[0] @ args[1],
            block_sizes=[64, 64, 32],
        )

    @xfailIfPallas("missing barrier implementation")
    @skipIfXPU("Split-K barrier not supported on XPU backend")
    def test_split_k_barrier(self):
        m, k, n = 64, 512, 64
        a = torch.randn([m, k], device=DEVICE, dtype=torch.float32)
        b = torch.randn([k, n], device=DEVICE, dtype=torch.float32)
        expected = a @ b

        check_example(
            "split_k_barrier",
            (a, b),
            expected,
            fn_name="split_k_matmul",
            block_sizes=[16, 8, 16, 16, 16],
            pid_type="persistent_blocked",
            split_k=64,
        )

    @xfailIfPallas("missing barrier implementation")
    @skipIfRefEager("Test requires compiled kernel with specific config")
    def test_split_k_barrier_accuracy(self):
        """Test split_k_barrier with a shape that exposes accuracy issues.

        This test uses shape (64, 33, 64) where K is not divisible by split_k.
        The bug manifests after multiple kernel executions - errors accumulate
        due to improper handling of the tmp tensor across invocations.
        """
        split_k_matmul = import_example("split_k_barrier").split_k_matmul

        m, k, n = 64, 33, 64
        config = helion.Config(
            block_sizes=[16, 8, 16, 16, 16],
            pid_type="persistent_blocked",
            split_k=32,
        )

        # Compile once and reuse - this triggers the accumulating error bug
        torch.manual_seed(0)
        a0 = torch.randn([m, k], device=DEVICE, dtype=torch.float32)
        b0 = torch.randn([k, n], device=DEVICE, dtype=torch.float32)
        bound = split_k_matmul.bind((a0, b0))
        compiled = bound.compile_config(config)

        # Run multiple iterations - errors accumulate starting around iteration 2-3
        for seed in range(5):
            torch.manual_seed(seed)
            a = torch.randn([m, k], device=DEVICE, dtype=torch.float32)
            b = torch.randn([k, n], device=DEVICE, dtype=torch.float32)
            expected = a @ b
            result = compiled(a, b)

            torch.testing.assert_close(
                result,
                expected,
                atol=1e-1,
                rtol=1e-2,
                msg=f"Accuracy failure at iteration {seed}",
            )

    def test_matmul_bwd(self):
        """Test backward pass for matmul via matmul_autograd."""
        mod = import_path(EXAMPLES_DIR / "matmul.py")
        # Set a fixed config to avoid autotuning in CI.  ``import_path`` caches
        # the module in ``sys.modules``, so ``mod.matmul`` is a process-wide
        # singleton shared with every other test that imports the matmul
        # example.  Restore ``configs`` on teardown so this mutation does not
        # leak: a leaked non-empty ``configs`` makes the kernel skip autotuning
        # entirely, which e.g. breaks ``test_cache``'s cache-miss assertions
        # when that test later runs the same singleton on the same worker.
        config = helion.Config(block_sizes=[16, 16, 16])
        original_configs = mod.matmul.configs
        self.addCleanup(setattr, mod.matmul, "configs", original_configs)
        mod.matmul.configs = [config]
        # The weight gradient on Triton: two K splits, so the partial sums are
        # added. The other backends compute it with ``matmul``.
        split_kernel = mod.matmul_split_k_partials
        self.addCleanup(setattr, split_kernel, "configs", split_kernel.configs)
        split_kernel.configs = [helion.Config(block_sizes=[16, 16, 16], split_k=2)]

        mat1 = torch.randn(
            [128, 128], device=DEVICE, dtype=torch.float32, requires_grad=True
        )
        mat2 = torch.randn(
            [128, 128], device=DEVICE, dtype=torch.float32, requires_grad=True
        )

        mat1_ref = mat1.detach().clone().requires_grad_(True)
        mat2_ref = mat2.detach().clone().requires_grad_(True)
        ref_out = torch.matmul(mat1_ref, mat2_ref)
        grad_out = torch.randn_like(ref_out)
        ref_out.backward(grad_out)

        result = mod.matmul_autograd(mat1, mat2)
        result.backward(grad_out)

        torch.testing.assert_close(result, ref_out, atol=1e-1, rtol=1e-2)
        torch.testing.assert_close(mat1.grad, mat1_ref.grad, atol=1e-1, rtol=1e-2)
        torch.testing.assert_close(mat2.grad, mat2_ref.grad, atol=1e-1, rtol=1e-2)

    def test_addmm_bwd(self):
        """Test backward pass for addmm via addmm_autograd."""
        mod = import_path(EXAMPLES_DIR / "matmul.py")
        # Set a fixed config to avoid autotuning in CI.  ``mod.matmul`` is a
        # process-wide singleton (``import_path`` caches the module), so
        # restore ``configs`` on teardown to avoid leaking the mutation into
        # other tests (a non-empty ``configs`` makes the kernel skip
        # autotuning).  See ``test_matmul_bwd``.
        config = helion.Config(block_sizes=[16, 16, 16])
        original_configs = mod.matmul.configs
        self.addCleanup(setattr, mod.matmul, "configs", original_configs)
        mod.matmul.configs = [config]
        split_kernel = mod.matmul_split_k_partials
        self.addCleanup(setattr, split_kernel, "configs", split_kernel.configs)
        split_kernel.configs = [helion.Config(block_sizes=[16, 16, 16], split_k=2)]

        bias = torch.randn(
            [128, 128], device=DEVICE, dtype=torch.float32, requires_grad=True
        )
        mat1 = torch.randn(
            [128, 128], device=DEVICE, dtype=torch.float32, requires_grad=True
        )
        mat2 = torch.randn(
            [128, 128], device=DEVICE, dtype=torch.float32, requires_grad=True
        )
        alpha, beta = 2.0, 0.5

        bias_ref = bias.detach().clone().requires_grad_(True)
        mat1_ref = mat1.detach().clone().requires_grad_(True)
        mat2_ref = mat2.detach().clone().requires_grad_(True)
        ref_out = torch.addmm(bias_ref, mat1_ref, mat2_ref, alpha=alpha, beta=beta)
        grad_out = torch.randn_like(ref_out)
        ref_out.backward(grad_out)

        result = mod.addmm_autograd(bias, mat1, mat2, alpha, beta)
        result.backward(grad_out)

        torch.testing.assert_close(result, ref_out, atol=1e-1, rtol=1e-2)
        torch.testing.assert_close(bias.grad, bias_ref.grad, atol=1e-1, rtol=1e-2)
        torch.testing.assert_close(mat1.grad, mat1_ref.grad, atol=1e-1, rtol=1e-2)
        torch.testing.assert_close(mat2.grad, mat2_ref.grad, atol=1e-1, rtol=1e-2)

    @skipIfNotTriton("the matmul backward uses the split-K kernel on Triton only")
    def test_matmul_bwd_small_shapes(self):
        """The backward of matmul_autograd and addmm_autograd over dimensions
        of 0 to 3 and a short last chunk of k, against eager autograd: the
        weight gradient takes ``matmul`` for a batch of 0 or 1 rows and for an
        empty gradient, and the split kernel otherwise."""
        mod = import_path(EXAMPLES_DIR / "matmul.py")
        split_kernel = mod.matmul_split_k_partials
        # Pinned configs, restored on teardown (see test_matmul_bwd).
        for kernel, config in (
            (mod.matmul, helion.Config(block_sizes=[16, 16, 16])),
            (
                mod.matmul_split_k_partials,
                helion.Config(block_sizes=[16, 16, 16], split_k=2),
            ),
        ):
            self.addCleanup(setattr, kernel, "configs", kernel.configs)
            kernel.configs = [config]

        def check(fn, ref_fn, *shapes):
            inputs = [torch.randn(s, device=DEVICE, requires_grad=True) for s in shapes]
            refs = [t.detach().clone().requires_grad_(True) for t in inputs]
            out, ref = fn(*inputs), ref_fn(*refs)
            grad_out = torch.randn_like(ref)
            out.backward(grad_out)
            ref.backward(grad_out)
            torch.testing.assert_close(out, ref, atol=1e-1, rtol=1e-2)
            for t, r in zip(inputs, refs, strict=True):
                torch.testing.assert_close(t.grad, r.grad, atol=1e-1, rtol=1e-2)

        # (M, K, N) of mat1 [M, K] @ mat2 [K, N], and whether the weight
        # gradient mat1.T @ grad_out (a reduction over M) is split.
        for (m, k, n), splits in (
            ((0, 3, 2), False),
            ((1, 3, 2), False),
            ((3, 0, 2), False),
            ((3, 2, 0), False),
            ((2, 1, 3), True),
            ((33, 3, 1), True),  # chunks of 32 rows and of 1 row
        ):
            # Count the backward's calls of the split kernel.
            calls = Mock(wraps=split_kernel, settings=split_kernel.settings)
            with patch.object(mod, "matmul_split_k_partials", calls):
                check(mod.matmul_autograd, torch.matmul, [m, k], [k, n])
                check(
                    lambda bias, mat1, mat2: mod.addmm_autograd(
                        bias, mat1, mat2, 2.0, 0.5
                    ),
                    lambda bias, mat1, mat2: torch.addmm(
                        bias, mat1, mat2, alpha=2.0, beta=0.5
                    ),
                    [m, n],
                    [m, k],
                    [k, n],
                )
            self.assertEqual(calls.call_count, 2 if splits else 0)
        # A backend set on ``matmul`` alone moves the weight gradient too.
        with patch.object(mod.matmul.settings, "backend", "metal"):
            self.assertFalse(
                mod._splits_weight_grad(
                    torch.empty([33, 3], device=DEVICE),
                    torch.empty([33, 1], device=DEVICE),
                )
            )

    def test_matmul_layernorm_static_shapes(self):
        args = (
            torch.randn([1024, 256], device=DEVICE, dtype=torch.float32),
            torch.randn([256, 512], device=DEVICE, dtype=torch.float32),
            torch.randn([512], device=DEVICE, dtype=torch.float32),
            torch.randn([512], device=DEVICE, dtype=torch.float32),
        )
        check_example(
            "matmul_layernorm",
            args,
            torch.nn.functional.layer_norm(
                (args[0] @ args[1]),
                normalized_shape=(512,),
                weight=args[2],
                bias=args[3],
            ),
            block_sizes=[16, 16],
            static_shapes=True,
        )

    @xfailIfPallasTpu(
        "Mosaic cannot lower the fp16 row-block load: 'Invalid vector type for "
        "load' on a (16,128)-tiled f16 VMEM ref"
    )
    def test_layernorm_rows(self):
        # The second launch of ``matmul_layernorm_unfused``.
        args = (
            torch.randn([64, 256], device=DEVICE, dtype=torch.float16),
            torch.randn([256], device=DEVICE, dtype=torch.float16),
            torch.randn([256], device=DEVICE, dtype=torch.float16),
        )
        check_example(
            "matmul_layernorm",
            args,
            torch.nn.functional.layer_norm(
                args[0].float(),
                normalized_shape=(256,),
                weight=args[1].float(),
                bias=args[2].float(),
            ).to(torch.float16),
            fn_name="layernorm_rows",
            block_sizes=[16],
            static_shapes=True,
        )

    @onlyBackends(["pallas", "cute", "triton"])
    def test_matmul_layernorm_half_dtype_multi_k_tile(self):
        """Guards K-loop accumulator precision when inputs are half-precision.

        Across multiple K-tile iterations the partial-sum accumulator must
        stay in fp32 to keep the layernorm output within tight tolerance;
        regressions here surface as out-of-tolerance results on bf16/fp16.
        """
        m, k, n = 1024, 1024, 1024
        args = (
            torch.randn([m, k], device=DEVICE, dtype=HALF_DTYPE),
            torch.randn([k, n], device=DEVICE, dtype=HALF_DTYPE),
            torch.randn([n], device=DEVICE, dtype=HALF_DTYPE),
            torch.randn([n], device=DEVICE, dtype=HALF_DTYPE),
        )
        expected = torch.nn.functional.layer_norm(
            (args[0] @ args[1]).to(torch.float32),
            normalized_shape=(n,),
            weight=args[2].to(torch.float32),
            bias=args[3].to(torch.float32),
        ).to(HALF_DTYPE)
        check_example(
            "matmul_layernorm",
            args,
            expected,
            # [32, 256] keeps a whole [32, 1024] fp32 accumulator per program,
            # which overflows Triton's shared memory and is refused by CuTe;
            # [16, 16] still accumulates 64 K tiles.
            block_sizes=[32, 256] if _get_backend() == "pallas" else [16, 16],
            static_shapes=True,
            atol=0.02,
            rtol=0.2,
        )

    def test_matmul_layernorm_small_shapes_compile_on_cute(self):
        if _get_backend() != "cute":
            self.skipTest("CuTe-specific compile coverage")

        mod = import_path(EXAMPLES_DIR / "matmul_layernorm.py")
        args = (
            torch.randn([32, 64], device=DEVICE, dtype=torch.float32),
            torch.randn([64, 128], device=DEVICE, dtype=torch.float32),
            torch.randn([128], device=DEVICE, dtype=torch.float32),
            torch.randn([128], device=DEVICE, dtype=torch.float32),
        )
        _compile_only(mod.matmul_layernorm, args, block_sizes=[16, 16])

    def test_matmul_layernorm_dynamic_shapes(self):
        args = (
            torch.randn([128, 256], device=DEVICE, dtype=torch.float32),
            torch.randn([256, 400], device=DEVICE, dtype=torch.float32),
            torch.randn([400], device=DEVICE, dtype=torch.float32),
            torch.randn([400], device=DEVICE, dtype=torch.float32),
        )
        check_example(
            "matmul_layernorm",
            args,
            torch.nn.functional.layer_norm(
                (args[0] @ args[1]),
                normalized_shape=(400,),
                weight=args[2],
                bias=args[3],
            ),
            block_sizes=[16, 16],
            static_shapes=False,
        )

    @unittest.skipIf(
        version.parse(torch.__version__.split("+")[0]) < version.parse("2.8"),
        "Requires torch 2.8+",
    )
    def test_bmm(self):
        args = (
            torch.randn([16, 512, 768], device=DEVICE, dtype=HALF_DTYPE),
            torch.randn([16, 768, 1024], device=DEVICE, dtype=HALF_DTYPE),
        )
        check_example(
            "bmm",
            args,
            torch.bmm(args[0], args[1]),
            block_sizes=[16, 16, 16, 16],
        )

    def test_bmm_non_divisible_k(self):
        args = (
            torch.randn([4, 128, 384], device=DEVICE, dtype=HALF_DTYPE),
            torch.randn([4, 384, 128], device=DEVICE, dtype=HALF_DTYPE),
        )
        check_example(
            "bmm",
            args,
            torch.bmm(args[0], args[1]),
            block_sizes=[1, 128, 128, 256],
        )

    @onlyBackends(["triton", "pallas", "cute"])
    @skipIfCudaCapabilityLessThan((9, 0), reason="FP8 requires CUDA capability >= 9.0")
    def test_fp8_gemm(self):
        # Create FP32 tensors and convert to FP8
        x = torch.randn([256, 256], device=DEVICE, dtype=torch.float32)
        y = torch.randn([256, 256], device=DEVICE, dtype=torch.float32)

        # Convert to FP8 format
        x_fp8 = x.to(torch.float8_e4m3fn)
        y_fp8 = y.to(torch.float8_e4m3fn).T.contiguous().T

        args = (x_fp8, y_fp8)

        # Import the reference implementation
        mod = import_path(EXAMPLES_DIR / "fp8_gemm.py")
        scale_a = torch.tensor(1.0, device=DEVICE)
        scale_b = torch.tensor(1.0, device=DEVICE)
        expected = mod.reference_fp8_gemm_pytorch(x_fp8, y_fp8, scale_a, scale_b)

        # Pallas tiles the K reduction, so a tiny fraction of outputs can land
        # on the other side of a bf16 rounding boundary vs PyTorch's full-K dot.
        max_mismatch_pct = 0.03 if _get_backend() == "pallas" else None
        max_mismatched_abs_diff = 1.0 if max_mismatch_pct is not None else None

        check_example(
            "fp8_gemm",
            args,
            expected,
            block_sizes=[16, 16, 32],
            num_warps=4,
            num_stages=3,
            max_mismatch_pct=max_mismatch_pct,
            max_mismatched_abs_diff=max_mismatched_abs_diff,
        )

    @onlyBackends(["triton", "cute"])
    @skipIfCudaCapabilityLessThan((9, 0), reason="FP8 requires CUDA capability >= 9.0")
    def test_fp8_gemm_scaled(self):
        # Match TritonBench: non-unit tensor-wise scales and a column-major B
        x = torch.randn([256, 128], device=DEVICE, dtype=torch.float32)
        y = torch.randn([128, 192], device=DEVICE, dtype=torch.float32)
        x_fp8 = x.to(torch.float8_e4m3fn)
        y_fp8 = y.to(torch.float8_e4m3fn).T.contiguous().T
        scale_a = torch.tensor(0.5, device=DEVICE)
        scale_b = torch.tensor(0.25, device=DEVICE)
        args = (x_fp8, y_fp8, scale_a, scale_b)

        mod = import_path(EXAMPLES_DIR / "fp8_gemm.py")
        check_example(
            "fp8_gemm",
            args,
            mod.reference_fp8_gemm_pytorch(*args),
            block_sizes=[16, 16, 32],
            num_warps=4,
            num_stages=3,
        )

    def test_template_via_closure0(self):
        bias = torch.randn([1, 512], device=DEVICE, dtype=HALF_DTYPE)
        args = (
            torch.randn([512, 512], device=DEVICE, dtype=HALF_DTYPE),
            torch.randn([512, 512], device=DEVICE, dtype=HALF_DTYPE),
            lambda acc, tile: torch.relu(acc + bias[tile]),
        )
        check_example(
            "matmul",
            args,
            torch.relu(args[0] @ args[1] + bias),
            fn_name="matmul",
            emit_code=False,
            block_sizes=[64, 64, 16],
            loop_orders=[[0, 1]],
            num_warps=2,
            num_stages=4,
            indexing="pointer",
            l2_grouping=64,
        )

    @patch.object(_compat, "_supports_tensor_descriptor", lambda: False)
    @skipIfXPU("Failed on XPU - https://github.com/pytorch/helion/issues/795")
    def test_template_via_closure1(self):
        bias = torch.randn([1, 512], device=DEVICE, dtype=HALF_DTYPE)
        args = (
            torch.randn([512, 512], device=DEVICE, dtype=HALF_DTYPE),
            torch.randn([512, 512], device=DEVICE, dtype=HALF_DTYPE),
            lambda acc, tile: torch.relu(acc + bias[tile]),
        )
        check_example(
            "matmul",
            args,
            torch.relu(args[0] @ args[1] + bias),
            fn_name="matmul",
            emit_code=False,
            block_sizes=[64, 64, 16],
            loop_orders=[[0, 1]],
            num_warps=2,
            num_stages=4,
            indexing="block_ptr",
            l2_grouping=64,
        )

    @patch.object(_compat, "_supports_tensor_descriptor", lambda: False)
    def test_template_via_closure2(self):
        args = (
            torch.randn([512, 512], device=DEVICE, dtype=HALF_DTYPE),
            torch.randn([512, 512], device=DEVICE, dtype=HALF_DTYPE),
            lambda x, _: torch.nn.functional.relu(x),
        )
        check_example(
            "matmul",
            args,
            torch.relu(args[0] @ args[1]),
            fn_name="matmul",
            emit_code=False,
            block_sizes=[64, 64, 16],
            loop_orders=[[0, 1]],
            num_warps=2,
            num_stages=4,
            indexing="block_ptr",
            l2_grouping=64,
        )

    @patch.object(_compat, "_supports_tensor_descriptor", lambda: False)
    def test_softmax(self):
        args = (torch.randn([512, 512], device=DEVICE, dtype=torch.float32),)
        check_example(
            "softmax",
            args,
            torch.nn.functional.softmax(*args, dim=1),
            emit_code=False,
            block_size=1,
            num_warps=4,
            num_stages=1,
            indexing="block_ptr",
        )

    @patch.object(_compat, "_supports_tensor_descriptor", lambda: False)
    def test_softmax_looped(self):
        args = (torch.randn([512, 512], device=DEVICE, dtype=torch.float32),)
        check_example(
            "softmax",
            args,
            torch.nn.functional.softmax(*args, dim=1),
            emit_code=False,
            block_size=1,
            num_warps=4,
            num_stages=1,
            indexing="block_ptr",
            reduction_loop=32,
        )

    @patch.object(_compat, "_supports_tensor_descriptor", lambda: False)
    def test_softmax_decomposed(self):
        args = (torch.randn([512, 512], device=DEVICE, dtype=torch.float32),)
        check_example(
            "softmax",
            args,
            torch.nn.functional.softmax(*args, dim=1),
            fn_name="softmax_decomposed",
            emit_code=False,
            block_size=1,
            num_warps=4,
            num_stages=1,
            indexing="block_ptr",
        )

    def test_softmax_two_pass_leading_empty_tiles(self):
        x = torch.full((11, 515), -torch.inf, device=DEVICE)
        x[1, -1] = -7.0
        x[2, 128:] = 0.0
        x[3, 512:] = torch.arange(3, device=DEVICE)
        x[4, 0] = 5.0
        x[5, 128] = torch.inf
        x[6, 0] = torch.nan
        x[6, -1] = 1.0
        x[7] = torch.randn(515, device=DEVICE)
        x[8] = 0
        x[8, 0] = torch.finfo(x.dtype).max
        x[9] = torch.finfo(x.dtype).min
        x[10, -1] = torch.finfo(x.dtype).min
        two_pass = import_example("softmax").softmax_two_pass
        cases = [(two_pass, True), (import_example("aot_example").row_softmax, False)]
        if x.device.type == "xpu":
            # XPU fast math can change NaN/Inf propagation. Check the
            # undefined rows with precise math too, and keep the fast
            # path under test for every row with a finite distribution.
            cases.append((two_pass, False))
        expected = x.softmax(1)
        for fn, fast in cases:
            with self.subTest(kernel=fn.fn.__name__, fast_math=fast):
                kernel = helion.kernel(
                    fn.fn, config=helion.Config(block_sizes=[4, 128]), fast_math=fast
                )
                actual = kernel(x)
                if x.device.type == "xpu" and fast:
                    # Select by input, independently of the kernel result.
                    # Rows 0, 5 and 6 contain all -inf, +inf and NaN.
                    rows = [1, 2, 3, 4, 7, 8, 9, 10]
                    torch.testing.assert_close(actual[rows], expected[rows])
                else:
                    torch.testing.assert_close(actual, expected, equal_nan=True)

    def test_softmax_two_pass(self):
        args = (torch.randn([512, 512], device=DEVICE, dtype=torch.float32),)
        check_example(
            "softmax",
            args,
            torch.nn.functional.softmax(*args, dim=1),
            fn_name="softmax_two_pass",
            emit_code=False,
        )

    @patch.object(_compat, "_supports_tensor_descriptor", lambda: False)
    def test_softmax_two_pass_block_ptr(self):
        args = (torch.randn([512, 512], device=DEVICE, dtype=torch.float32),)
        check_example(
            "softmax",
            args,
            torch.nn.functional.softmax(*args, dim=1),
            fn_name="softmax_two_pass",
            emit_code=False,
            block_sizes=[8, 64],
            indexing="block_ptr",
        )

    def test_cross_entropy(self):
        n, v = 128, 1000
        logits = torch.randn(n, v, device=DEVICE, dtype=torch.float32)
        labels = torch.randint(0, v, (n,), device=DEVICE, dtype=LONG_INT_TYPE)
        # PyTorch cross_entropy requires Long labels for the reference
        expected = torch.nn.functional.cross_entropy(logits, labels.long())
        check_example(
            "cross_entropy",
            (logits, labels),
            expected,
        )

    def test_welford(self):
        s, d = 128, 1024
        weight = torch.rand((d,), device=DEVICE, dtype=torch.float32)
        bias = torch.rand((d,), device=DEVICE, dtype=torch.float32)
        x = torch.rand((s, d), device=DEVICE, dtype=torch.float32)

        check_example(
            "welford",
            (weight, bias, x),
            torch.nn.functional.layer_norm(
                x,
                normalized_shape=(x.shape[-1],),
                weight=weight,
                bias=bias,
                eps=1e-05,
            ),
        )

    @parametrize("reduction_block_size", (32, 1024))
    @onlyBackends(["triton", "cute"])
    @onlyOn(["cuda", "xpu"])
    @skipIfRefEager("Test requires compiling a specific reduction config")
    @skipIfFn(
        lambda: _get_backend() != "cute" and not _compat.supports_tensor_descriptor(),
        "Test configs require tensor descriptor support",
    )
    def test_welford_bfloat16_accuracy(self, reduction_block_size):
        _examples_welford = import_example("welford")
        eager_layer_norm = _examples_welford.eager_layer_norm
        welford = _examples_welford.welford

        if _get_backend() == "cute":
            # The Triton config below pins Triton-only knobs (indexing,
            # num_warps, range hints); cute checks the same reduction tiling.
            config = helion.Config(block_sizes=[16, reduction_block_size, 256])
        else:
            config = helion.Config(
                atomic_indexing=[],
                block_sizes=[16, reduction_block_size, 256],
                indexing=[
                    "pointer",
                    "pointer",
                    "pointer",
                    "tensor_descriptor",
                    "pointer",
                ],
                load_eviction_policies=["last", "first", "", "last"],
                num_stages=1,
                num_warps=4,
                pid_type="flat",
                range_flattens=[None, None, None],
                range_multi_buffers=[None, None, None],
                range_num_stages=[0, 0, 0],
                range_unroll_factors=[0, 0, 0],
            )

        torch.manual_seed(1337)
        rows, columns = 4096, 1024
        weight = torch.randn(columns, device=DEVICE, dtype=torch.bfloat16)
        bias = torch.randn(columns, device=DEVICE, dtype=torch.bfloat16)
        x = torch.randn(rows, columns, device=DEVICE, dtype=torch.bfloat16)
        expected = eager_layer_norm(weight, bias, x)

        actual = welford.bind((weight, bias, x)).compile_config(config)(weight, bias, x)

        torch.testing.assert_close(actual, expected, atol=1e-2, rtol=1e-2)

    def test_low_mem_dropout(self):
        _examples_low_mem_dropout = import_example("low_mem_dropout")
        low_mem_dropout = _examples_low_mem_dropout.low_mem_dropout
        low_mem_dropout_bwd = _examples_low_mem_dropout.low_mem_dropout_bwd

        p = 0.25
        size = 1024
        block_size = 512
        seed = 123
        seed2 = 456
        x = torch.randn(size=(size,)).to(device=DEVICE)
        out_fwd = _compile_only(
            low_mem_dropout, (p, x, seed), block_sizes=[block_size]
        )(p, x, seed)

        grad_y = torch.ones_like(x)
        bwd = _compile_only(
            low_mem_dropout_bwd,
            (p, grad_y, seed),
            block_sizes=[block_size],
        )
        grad_x = bwd(p, grad_y, seed)

        grad_x2 = bwd(p, grad_y, seed2)

        mask_fwd = out_fwd != 0
        mask_bwd = grad_x != 0
        self.assertTrue(
            torch.equal(mask_fwd, mask_bwd),
            "Same elements should be dropped in fwd and bwd with the same seed",
        )

        mask_bwd2 = grad_x2 != 0
        self.assertFalse(
            torch.equal(mask_bwd, mask_bwd2),
            "Different elements should be dropped when using a different seed",
        )

        check_example(
            "low_mem_dropout",
            (p, grad_y, seed),
            grad_x,
            block_sizes=[block_size],
        )

    @skipIfPallasInterpret(
        "GEMM pair is too slow under CPU interpret -- at the original 65536-row "
        "shape it exceeded the 300s per-test timeout"
    )
    @skipIfTileIR("precision differences with bf16xint16 operations on tileir")
    @skipIfXPU("precision differences with bf16xint16 operations on xpu")
    def test_bf16xint16(self):
        reference_bf16xint16_pytorch = import_example(
            "bf16xint16_gemm"
        ).reference_bf16xint16_pytorch

        m, k, n = 2048, 1024, 1280

        x = torch.randn([m, k], device=DEVICE, dtype=torch.bfloat16)
        w = torch.randint(-(2**15), 2**15 - 1, (k, n), device=DEVICE, dtype=torch.int16)
        # Pallas tiles the K reduction, the CuTe backend runs the cast operand
        # through its tensor-core GEMM (materialized or converted in the TMA
        # pipeline), and ROCm's torch.matmul adds the products in another
        # order than the kernel's tiles, so the fp32 accumulation order
        # differs from the reference's full-K dot; with int16-magnitude
        # operands a tiny fraction of the nearly-cancelling outputs lands on
        # the other side of a bf16 rounding boundary.
        reorders_k = _get_backend() in ("pallas", "cute") or is_rocm()
        max_mismatch_pct = 1e-4 if reorders_k else None
        max_mismatched_abs_diff = 0.5 if _get_backend() == "pallas" else None

        check_example(
            "bf16xint16_gemm",
            (x, w),
            reference_bf16xint16_pytorch(x, w, False),
            fn_name="_bf16xint16_gemm",
            max_mismatch_pct=max_mismatch_pct,
            max_mismatched_abs_diff=max_mismatched_abs_diff,
        )

        x_int16 = torch.randint(
            -(2**15), 2**15 - 1, (m, k), device=DEVICE, dtype=torch.int16
        )
        w_bf16 = torch.randn([k, n], device=DEVICE, dtype=torch.bfloat16)

        check_example(
            "bf16xint16_gemm",
            (x_int16, w_bf16),
            reference_bf16xint16_pytorch(x_int16, w_bf16, True),
            fn_name="_int16xbf16_gemm",
            max_mismatch_pct=max_mismatch_pct,
            max_mismatched_abs_diff=max_mismatched_abs_diff,
        )

    def test_rms_norm_fwd(self):
        args = (
            torch.randn([128, 256], device=DEVICE, dtype=HALF_DTYPE),
            torch.randn([256], device=DEVICE, dtype=HALF_DTYPE),
            1e-5,
        )
        # Import and use the reference implementation from rms_norm.py
        mod = import_path(EXAMPLES_DIR / "rms_norm.py")
        expected = mod.rms_norm_pytorch(*args)

        check_example(
            "rms_norm",
            args,
            (expected, None),  # Expected: (output, 1/rms)
            fn_name="rms_norm_fwd",
            block_sizes=[16],
            indexing="pointer",
        )

    @skipIfPallas("hl.split/hl.join over permuted pair views is not verified on Pallas")
    def test_rope_fwd(self):
        batch, q_heads, k_heads, seq_len, head_dim = 1, 4, 2, 128, 64
        q = torch.randn(
            [batch, q_heads, seq_len, head_dim], device=DEVICE, dtype=torch.bfloat16
        )
        k = torch.randn(
            [batch, k_heads, seq_len, head_dim], device=DEVICE, dtype=torch.bfloat16
        )
        angles = torch.randn(
            [batch, seq_len, head_dim], device=DEVICE, dtype=torch.bfloat16
        )
        cos, sin = angles.cos(), angles.sin()
        mod = import_path(EXAMPLES_DIR / "rope.py")
        check_example(
            "rope",
            (q, k, cos, sin),
            mod.rope_pytorch(q, k, cos, sin),
            fn_name="rope_fwd",
            block_sizes=[1, 32],
        )

    @skipIfPallas("hl.split/hl.join over permuted pair views is not verified on Pallas")
    def test_rope_bwd(self):
        batch, q_heads, k_heads, seq_len, head_dim = 1, 4, 2, 128, 64
        q = torch.randn(
            [batch, q_heads, seq_len, head_dim],
            device=DEVICE,
            dtype=torch.bfloat16,
            requires_grad=True,
        )
        k = torch.randn(
            [batch, k_heads, seq_len, head_dim],
            device=DEVICE,
            dtype=torch.bfloat16,
            requires_grad=True,
        )
        angles = torch.randn(
            [batch, seq_len, head_dim], device=DEVICE, dtype=torch.bfloat16
        )
        cos, sin = angles.cos(), angles.sin()
        mod = import_path(EXAMPLES_DIR / "rope.py")
        q_out, k_out = mod.rope_pytorch(q, k, cos, sin)
        grad_q_out = torch.randn_like(q_out)
        grad_k_out = torch.randn_like(k_out)
        torch.autograd.backward((q_out, k_out), (grad_q_out, grad_k_out))
        check_example(
            "rope",
            (grad_q_out, grad_k_out, cos, sin),
            (q.grad, k.grad),
            fn_name="rope_bwd",
            block_sizes=[1, 32],
        )

    def test_swiglu_bwd(self):
        """Test backward pass for swiglu."""
        x1, x2 = [
            torch.randn(1024, device=DEVICE, dtype=torch.bfloat16, requires_grad=True)
            for _ in range(2)
        ]

        out = F.silu(x1) * x2

        grad_out = torch.randn_like(out)
        out.backward(grad_out)

        args = (
            grad_out,
            x1,
            x2,
        )

        check_example(
            "swiglu",
            args,
            (x1.grad, x2.grad),
            fn_name="swiglu_bwd",
        )

    @parametrize("dtype", (torch.float32, HALF_DTYPE))
    def test_rms_norm_bwd(self, dtype):
        """Test backward pass for rms norm weight gradient."""
        batch_size, dim = 2048, 2048
        x = torch.randn([batch_size, dim], device=DEVICE, dtype=dtype)
        weight = torch.randn([dim], device=DEVICE, dtype=dtype, requires_grad=True)
        grad_out = torch.randn([batch_size, dim], device=DEVICE, dtype=dtype)
        eps = 1e-5

        # Compute forward pass to get rms
        rms_norm_fwd = import_example("rms_norm").rms_norm_fwd

        # Create configured kernel with explicit config
        config = helion.Config(block_size=32, num_warps=4, num_stages=3)
        configured_kernel = helion.kernel(rms_norm_fwd.fn, config=config)
        y, rms = configured_kernel(x, weight, eps)

        # Compute expected gradients with PyTorch
        x_torch = x.detach().clone().requires_grad_(True)
        weight_torch = weight.detach().clone().requires_grad_(True)
        y_torch = torch.nn.functional.rms_norm(x_torch, [dim], weight_torch, eps)
        y_torch.backward(grad_out)

        # Test the kernel using check_example
        args = (
            grad_out,
            x,
            weight,
            rms,
        )

        # rms_norm_bwd_dw returns grad_weight
        check_example(
            "rms_norm",
            args,
            (x_torch.grad, weight_torch.grad),  # Expected: grad_weight
            fn_name="rms_norm_bwd",
            block_size=[32, 1],
            num_warps=4,
            num_stages=3,
            rtol=1e-2,
            atol=1e-2,
        )

    @onlyBackends(["triton"])
    @skipIfRefEager("checks the padded feature dimension in compiled code")
    def test_rms_norm_bwd_unpadded_mean(self):
        x = torch.randn(128, 96, device=DEVICE, requires_grad=True)
        weight = torch.randn(96, device=DEVICE, requires_grad=True)
        grad = torch.randn_like(x)
        torch.nn.functional.rms_norm(x, [96], weight, 1e-5).backward(grad)
        inv_rms = torch.rsqrt(x.detach().square().mean(-1, keepdim=True) + 1e-5)
        check_example(
            "rms_norm",
            (grad, x.detach(), weight.detach(), inv_rms),
            (x.grad, weight.grad),
            fn_name="rms_norm_bwd",
            block_sizes=[32, 1],
            rtol=1e-4,
            atol=1e-4,
        )

    @skipIfNotTriton("RMSNormFunction launches rms_norm_bwd_partials on Triton")
    def test_rms_norm_bwd_partials(self):
        """The backward that RMSNormFunction launches on Triton: the partial
        weight gradients of 67 blocks of 32 rows in tiles of 16 (the last
        block 8 rows) and a gradient for the input whose hidden size is no
        power of two, then the partials' sum in chunks of 16 rows and 64-wide
        tiles (the last ones short), into the weight's dtype."""
        mod = import_example("rms_norm")
        self.assertTrue(mod._rms_norm_bwd_on_triton())
        m, n, rows_per_block = 2120, 1000, 32
        x = torch.randn([m, n], device=DEVICE)
        weight = torch.randn([n], device=DEVICE)
        grad_out = torch.randn([m, n], device=DEVICE)
        # The fewest rows, a power of two, that make at most one block per
        # compute unit for the Helion sum, and a quarter as many for ATen's.
        num_sm = helion.runtime.get_num_sm(x.device)
        for helion_sum, max_blocks in ((True, num_sm), (False, max(num_sm // 4, 1))):
            rows = mod.rms_norm_bwd_rows_per_block(m, x.device, helion_sum)
            self.assertEqual(rows, helion.next_power_of_2(rows))
            self.assertLessEqual(helion.cdiv(m, rows), max_blocks)
            if rows > 1:
                self.assertGreater(helion.cdiv(m, rows // 2), max_blocks)
        rsqrt = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-5)
        x_ref = x.detach().clone().requires_grad_(True)
        weight_ref = weight.detach().clone().requires_grad_(True)
        torch.nn.functional.rms_norm(x_ref, [n], weight_ref, 1e-5).backward(grad_out)
        products = torch.nn.functional.pad(
            x * grad_out * rsqrt, (0, 0, 0, -m % rows_per_block)
        )
        expected_blocks = products.view(-1, rows_per_block, n).sum(1)

        grad_x, grad_weight_blocks = output_only(
            mod.rms_norm_bwd_partials,
            (grad_out, x, weight, rsqrt, rows_per_block),
            block_sizes=[16],
            num_warps=4,
        )
        torch.testing.assert_close(grad_x, x_ref.grad, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(
            grad_weight_blocks, expected_blocks, rtol=1e-4, atol=1e-4
        )
        for dtype in (torch.float32, HALF_DTYPE):
            grad_weight = output_only(
                mod.rms_norm_bwd_sum_partials,
                (grad_weight_blocks, weight.to(dtype)),
                block_sizes=[64],
                reduction_loops=[16],
            )
            torch.testing.assert_close(
                grad_weight,
                weight_ref.grad.to(dtype),
                rtol=1e-4 if dtype == torch.float32 else 1e-2,
                atol=1e-3 if dtype == torch.float32 else 1e-1,
            )

    def test_embedding_pointers(self):
        args = (
            torch.randint(0, 1024, [8, 128], device=DEVICE, dtype=torch.int32),
            torch.randn([1024, 256], device=DEVICE, dtype=HALF_DTYPE),
        )
        check_example(
            "embedding",
            args,
            torch.nn.functional.embedding(*args),
            block_sizes=[1, 256],
            indexing="pointer",
        )

    @patch.object(_compat, "_supports_tensor_descriptor", lambda: False)
    def test_embedding_block_ptr(self):
        args = (
            torch.randint(0, 1024, [8, 128], device=DEVICE, dtype=torch.int32),
            torch.randn([1024, 256], device=DEVICE, dtype=HALF_DTYPE),
        )
        check_example(
            "embedding",
            args,
            torch.nn.functional.embedding(*args),
            block_sizes=[8, 64],
            indexing="block_ptr",
            pid_type="xyz",
        )

    def test_epilogue_subtiling_residual_gelu(self):
        m, k, n = 1024, 1024, 1024
        x = torch.randn([m, k], device=DEVICE, dtype=HALF_DTYPE)
        w = torch.randn([k, n], device=DEVICE, dtype=HALF_DTYPE)
        bias = torch.randn([n], device=DEVICE, dtype=HALF_DTYPE)
        residual = torch.randn([m, n], device=DEVICE, dtype=HALF_DTYPE)
        acc = x.float() @ w.float()
        expected = torch.nn.functional.gelu(
            acc * 1.25 + residual.float() * 0.5 + bias.float()
        ).half()
        block_sizes = [16, 16, 16] if _get_backend() == "cute" else [64, 64, 64]
        check_example(
            "epilogue_subtiling",
            (x, w, bias, residual),
            expected,
            fn_name="matmul_bias_residual_gelu_cast",
            block_sizes=block_sizes,
        )

    def test_epilogue_subtiling_gelu_aux(self):
        m, k, n = 1024, 1024, 1024
        x = torch.randn([m, k], device=DEVICE, dtype=HALF_DTYPE)
        w = torch.randn([k, n], device=DEVICE, dtype=HALF_DTYPE)
        bias = torch.randn([n], device=DEVICE, dtype=HALF_DTYPE)
        acc = x.float() @ w.float()
        pre = acc * 1.25 + bias.float()
        expected = (
            torch.nn.functional.gelu(pre).half(),
            pre.half(),
        )
        block_sizes = [16, 16, 16] if _get_backend() == "cute" else [64, 64, 64]
        check_example(
            "epilogue_subtiling",
            (x, w, bias),
            expected,
            fn_name="matmul_bias_gelu_aux",
            block_sizes=block_sizes,
        )

    def test_attention_pointer(self):
        args = (
            torch.randn(1, 32, 512, 64, dtype=torch.float32, device=DEVICE),
            torch.randn(1, 32, 512, 64, dtype=torch.float32, device=DEVICE),
            torch.randn(1, 32, 512, 64, dtype=torch.float32, device=DEVICE),
        )
        check_example(
            "attention",
            args,
            (torch.nn.functional.scaled_dot_product_attention(*args), None),
            block_sizes=[1, 64, 32],
            indexing="pointer",
        )

    @skipIfRefEager("checks the example's reference, not a kernel")
    @skipIfFn(
        lambda: DEVICE.type == "tpu",
        "the reference does not run on TPU (_baseline_unless_tpu)",
    )
    def test_attention_baseline_keeps_no_autograd_graph(self):
        # The autotuner keeps the baseline output for the whole search, and
        # benchmark harnesses (tritonbench) pass inputs that require grad: a
        # graph behind the output pinned every score block of the reference's
        # LSE loop, ~50 GiB at (4, 48, 8192, 128).
        mod = import_path(EXAMPLES_DIR / "attention.py")
        args = [
            torch.randn(1, 2, 128, 64, device=DEVICE, requires_grad=True)
            for _ in range(3)
        ]
        for baseline in (mod._attention_baseline, mod._causal_attention_baseline):
            for output in baseline(*args):
                self.assertFalse(output.requires_grad)

    def test_attention_output(self):
        args = (
            torch.randn(1, 32, 512, 64, dtype=torch.float32, device=DEVICE),
            torch.randn(1, 32, 512, 64, dtype=torch.float32, device=DEVICE),
            torch.randn(1, 32, 512, 64, dtype=torch.float32, device=DEVICE),
        )
        check_example(
            "attention",
            args,
            torch.nn.functional.scaled_dot_product_attention(*args),
            fn_name="attention_output",
            block_sizes=[1, 64, 32],
        )

    def test_causal_attention_output(self):
        args = (
            torch.randn(1, 32, 512, 64, dtype=torch.float32, device=DEVICE),
            torch.randn(1, 32, 512, 64, dtype=torch.float32, device=DEVICE),
            torch.randn(1, 32, 512, 64, dtype=torch.float32, device=DEVICE),
        )
        check_example(
            "attention",
            args,
            torch.nn.functional.scaled_dot_product_attention(*args, is_causal=True),
            fn_name="causal_attention_output",
            block_sizes=[1, 64, 32],
        )

    def test_biased_attention_output(self):
        args = (
            torch.randn(1, 2, 128, 64, dtype=HALF_DTYPE, device=DEVICE),
            torch.randn(1, 2, 128, 64, dtype=HALF_DTYPE, device=DEVICE),
            torch.randn(1, 2, 128, 64, dtype=HALF_DTYPE, device=DEVICE),
            torch.randn(1, 2, 128, 128, dtype=HALF_DTYPE, device=DEVICE) * 0.25,
        )
        check_example(
            "attention",
            args,
            torch.nn.functional.scaled_dot_product_attention(
                args[0],
                args[1],
                args[2],
                attn_mask=args[3],
            ),
            fn_name="biased_attention_output",
            block_sizes=[1, 128, 128],
            atol=5e-2,
            rtol=2e-2,
        )

    # Only the CuTe path lowers the fused flash body and the mul.f32x2 idiom
    # this test exercises.
    @onlyBackends(["cute"])
    @onlyOn(["cuda", "xpu"])
    @skipIfCudaCapabilityLessThan(
        (10, 0), reason="the fused flash body and mul.f32x2 require Blackwell"
    )
    @skipIfRefEager("inline asm codegen is not available in ref eager mode")
    def test_blackwell_attention(self):
        # The forward is the flattened-rows attention form (one root axis
        # over B*H*M rows, a runtime softmax scale, a packed ``mul.f32x2``
        # rescale): on cute it takes the fused flash body, as the backward
        # takes the fused flash backward.  The forward has no pinned config
        # on cute, so pin its default config (the flash default, restored on
        # teardown) instead of autotuning.
        mod = self._check_blackwell_attention()
        # The fused body takes the row max of the raw scores and scales it,
        # so the generated host function asserts the runtime scale positive
        # before the launch (the SIMT twin computes the kernel as written).
        q, k, v = (
            torch.randn((1, 4, 256, 64), dtype=torch.bfloat16, device=DEVICE)
            for _ in range(3)
        )
        with self.assertRaisesRegex(AssertionError, "softmax scale must be positive"):
            mod.blackwell_attention_kernel(q, k, v, -0.125)

    @onlyBackends(["cute"])
    @onlyOn(["cuda", "xpu"])
    @skipIfCudaCapabilityLessThan(
        (10, 0), reason="the example's raw mul.f32x2 requires Blackwell"
    )
    @skipIfRefEager("inline asm codegen is not available in ref eager mode")
    def test_blackwell_attention_simt(self):
        # The same forward with the fused flash body gated off: the split /
        # join round trip over the accumulator is elided and the packed pure
        # asm relocates through the staged lane schedule.
        with patch.dict("os.environ", {"HELION_CUTE_FLASH": "0"}):
            self._check_blackwell_attention()

    def _check_blackwell_attention(self):
        mod = import_path(EXAMPLES_DIR / "blackwell_attention.py")
        kernel = mod.blackwell_attention_kernel
        kernel.reset()
        self.addCleanup(kernel.reset)
        self.addCleanup(setattr, kernel, "configs", kernel.configs)
        shape = (1, 4, 256, 64)
        q, k, v = (
            torch.randn(shape, dtype=torch.bfloat16, device=DEVICE, requires_grad=True)
            for _ in range(3)
        )
        qk_scale = math.sqrt(1.0 / shape[-1])
        kernel.configs = [kernel.bind((q, k, v, qk_scale)).config_spec.default_config()]
        q_ref, k_ref, v_ref = (
            t.detach().clone().requires_grad_(True) for t in (q, k, v)
        )
        expected = F.scaled_dot_product_attention(q_ref, k_ref, v_ref)
        grad_out = torch.randn_like(expected)
        expected.backward(grad_out)
        result = mod.blackwell_attention_fwd_bwd(q, k, v)
        result.backward(grad_out)
        torch.testing.assert_close(result, expected, atol=1e-1, rtol=1e-1)
        for got, ref in (
            (q.grad, q_ref.grad),
            (k.grad, k_ref.grad),
            (v.grad, v_ref.grad),
        ):
            torch.testing.assert_close(got, ref, atol=1e-1, rtol=1e-1)
        return mod

    def _check_paged_attention(
        self,
        blocks: list[int],
        lens: tuple[list[int], list[int]] = (
            [1, 5, 40, 3, 1, 4],
            [40, 37, 200, 3, 130, 70],
        ),
        reserved_pages: int = 0,
        mod: typing.Any = None,
        table_columns: int | None = None,
        fused_query: bool = False,
        heads: tuple[int, int] = (8, 2),
        **config: object,
    ):
        """The example (or ``mod``, a variant of it) on a small mixed batch
        -- decodes with context, a prefill longer than a query tile, ragged
        prefills (one of sixteen query rows, one of twenty) and a sequence
        shorter than a page -- at one config instead of its listed ones.
        With ``table_columns`` the block table is the slice of a table of
        that many columns; with ``fused_query`` the queries are a view of a
        fused projection (``fused_projection_query``); ``heads`` are the
        query and KV head counts (64-wide heads)."""
        if mod is None:
            mod = import_path(EXAMPLES_DIR / "paged_attention.py")
        kernel = mod.paged_attention_kernel
        kernel.reset()
        self.addCleanup(kernel.reset)
        self.addCleanup(setattr, kernel, "configs", kernel.configs)
        kernel.configs = [helion.Config(block_sizes=blocks, **config)]
        args = paged_batch(
            *lens,
            num_heads=heads[0],
            num_kv_heads=heads[1],
            head_dim=64,
            dtype=HALF_DTYPE,
            device=DEVICE,
            reserved_pages=reserved_pages,
        )
        if table_columns is not None:
            table = args[3]
            assert isinstance(table, torch.Tensor)
            # The slice takes every column but the last, those past a
            # sequence's pages naming page 0.  Flattened and read at the
            # wider table's row stride, it would give sequence s its entries
            # s columns further on: inside the flattened slice, which has
            # room for that shift, and on that padding.
            assert table.size(0) + table.size(1) <= table_columns
            wide = table.new_zeros(table.size(0), table_columns)
            wide[:, : table.size(1)] = table
            args = (*args[:3], wide[:, : table_columns - 1], *args[4:])
        if fused_query:
            args = fused_projection_query(args, 2)
        result = mod.paged_attention(*args)
        expected = mod.paged_attention_reference(*args)
        torch.testing.assert_close(
            result.float(), expected.float(), atol=2e-2, rtol=2e-2
        )
        bound = kernel.bind(kernel_arguments(mod, args))
        return bound, bound.config_spec.normalized_config(kernel.configs[0])

    def _check_one_binding_per_bucket(
        self, batches: list[tuple[object, ...]], **config: object
    ) -> helion.Config:
        """The example at one config on ``batches``, calls of one
        ``(q_block_padded_size, num_seqs_padded)`` bucket at other sizes:
        each matches the reference, and one binding with one compiled
        launcher serves them all.  Returns the config as that binding
        normalizes it."""
        from helion.runtime.cute import launcher

        mod = import_path(EXAMPLES_DIR / "paged_attention.py")
        kernel = mod.paged_attention_kernel
        kernel.reset()
        self.addCleanup(kernel.reset)
        self.addCleanup(setattr, kernel, "configs", kernel.configs)
        kernel.configs = [helion.Config(**config)]
        with patch.object(
            launcher, "_create_cute_wrapper", wraps=launcher._create_cute_wrapper
        ) as wrappers:
            for args in batches:
                torch.testing.assert_close(
                    mod.paged_attention(*args).float(),
                    mod.paged_attention_reference(*args).float(),
                    atol=2e-2,
                    rtol=2e-2,
                )
        self.assertEqual(len(kernel._bound_kernels), 1)
        self.assertEqual(wrappers.call_count, 1)
        (bound,) = kernel._bound_kernels.values()
        return bound.config_spec.normalized_config(kernel.configs[0])

    @onlyBackends(["cute"])
    @skipIfNotCUDA()
    @skipIfRefEager("the example's reductions over hl.arange need the compiler")
    def test_paged_attention_one_binding_per_bucket(self):
        # Decodes at sizes of other residues: four and three tokens, pools
        # of twelve, one and fifteen pages.  The warp mode's launcher takes
        # the tensors' layouts at run time.
        heads = {"num_heads": 8, "num_kv_heads": 2, "head_dim": 64}
        batch = {"dtype": HALF_DTYPE, "device": DEVICE, **heads}
        self._check_one_binding_per_bucket(
            [
                paged_batch([1] * 4, [40, 37, 20, 50], **batch),
                shared_page_batch([1] * 3, [5, 16, 9], **batch),
                paged_batch([1] * 4, [100, 3, 17, 70], **batch),
            ],
            block_sizes=[1, 4, 4],
            cute_mma_dag="warp",
        )

    @onlyBackends(["cute"])
    @skipIfNotCUDA()
    @skipIfCudaCapabilityLessThan((10, 0), reason="tensor-memory MMA is Blackwell's")
    @skipIfRefEager("the example's reductions over hl.arange need the compiler")
    def test_paged_attention_tensor_memory_one_binding_per_bucket(self):
        if torch.cuda.get_device_capability()[0] != 10:
            self.skipTest("tcgen05 MMA-DAG currently admits only major architecture 10")
        # Prefills of at most sixteen tokens in sixteen-token tiles (64
        # fragment rows), one of them over a pool of one page.
        heads = {"num_heads": 8, "num_kv_heads": 2, "head_dim": 64}
        batch = {"dtype": HALF_DTYPE, "device": DEVICE, **heads}
        self._check_one_binding_per_bucket(
            [
                paged_batch([16, 9], [40, 60], **batch),
                shared_page_batch([12, 16], [16, 16], **batch),
                paged_batch([3, 11], [200, 11], **batch),
            ],
            block_sizes=[16, 2, 2],
            cute_mma_dag="tcgen05",
        )

    @onlyBackends(["triton", "cute"])
    @skipIfRefEager("the example's reductions over hl.arange need the compiler")
    def test_paged_attention_fused_projection_query(self):
        # The queries as a view of a fused query-key-value projection: a
        # token stride of twelve heads, not eight, with NaN in the key and
        # value parts.  On cute the warp mode reads q's rows at that stride
        # on the mixed batch; the decodes on cute are those of
        # test_paged_attention_fused_projection_query_one_binding_per_bucket.
        _bound, config = self._check_paged_attention([4, 2, 2], fused_query=True)
        if _get_backend() == "cute":
            self.assertEqual(config.config["cute_mma_dag"], "warp")
            return
        decodes = ([1] * 4, [40, 37, 20, 50])
        self._check_paged_attention([1, 4, 4], lens=decodes, fused_query=True)

    @onlyBackends(["cute"])
    @skipIfNotCUDA()
    @skipIfRefEager("the example's reductions over hl.arange need the compiler")
    def test_paged_attention_fused_projection_query_one_binding_per_bucket(self):
        # Decodes of one bucket with the queries of a fused projection: the
        # binding keys q's strides, not its sizes, and the tiles alone
        # normalize to the warp mode.
        heads = {"num_heads": 8, "num_kv_heads": 2, "head_dim": 64}
        batch = {"dtype": HALF_DTYPE, "device": DEVICE, **heads}
        config = self._check_one_binding_per_bucket(
            [
                fused_projection_query(
                    paged_batch([1] * 4, [40, 37, 20, 50], **batch), 2
                ),
                fused_projection_query(paged_batch([1] * 3, [100, 3, 17], **batch), 2),
            ],
            block_sizes=[1, 4, 4],
        )
        self.assertEqual(config.config["cute_mma_dag"], "warp")

    @onlyBackends(["cute"])
    @skipIfNotCUDA()
    @skipIfCudaCapabilityLessThan((10, 0), reason="tensor-memory MMA is Blackwell's")
    def test_paged_attention_tensor_memory_fused_projection_query(self):
        if torch.cuda.get_device_capability()[0] != 10:
            self.skipTest("tcgen05 MMA-DAG currently admits only major architecture 10")
        # The tensor map of the queries of a fused projection takes their
        # token stride at the launch: the mixed batch, and prefills of one
        # bucket on one binding.
        _bound, config = self._check_paged_attention([16, 2, 2], fused_query=True)
        self.assertEqual(config.config["cute_mma_dag"], "tcgen05")
        heads = {"num_heads": 8, "num_kv_heads": 2, "head_dim": 64}
        batch = {"dtype": HALF_DTYPE, "device": DEVICE, **heads}
        self._check_one_binding_per_bucket(
            [
                fused_projection_query(paged_batch([16, 9], [40, 60], **batch), 2),
                fused_projection_query(paged_batch([3, 11], [200, 11], **batch), 2),
            ],
            block_sizes=[16, 2, 2],
            cute_mma_dag="tcgen05",
        )

    @onlyBackends(["triton", "cute"])
    @skipIfRefEager("the example's reductions over hl.arange need the compiler")
    def test_paged_attention(self):
        # Four query rows a token: a tile of four tokens.  On cute the folded
        # rows are the MMA dataflow owner's (sixteen-row fragments here).
        # Page 0 is no sequence's and holds NaN; the padding of the block
        # table names it, and its keys and values reach no output.  The
        # table is a column slice of a wider one, as an engine that keeps a
        # column for each page of the longest sequence it admits passes the
        # columns a batch uses: its rows do not follow each other, and the
        # wrapper copies it.
        _bound, config = self._check_paged_attention(
            [4, 2, 2], reserved_pages=1, table_columns=64
        )
        if _get_backend() == "cute":
            self.assertEqual(config.config["cute_mma_dag"], "warp")

    @onlyBackends(["triton", "cute"])
    @skipIfRefEager("checks the wrapper's arguments; runs no kernel")
    def test_paged_attention_block_table_arguments(self):
        # The kernel reads page slot j of sequence s at s * stride + j of the
        # flattened table.  A contiguous table reaches it uncopied, with its
        # own row stride; a column slice of a wider table, as its rows back
        # to back, with the slice's width.
        mod = import_path(EXAMPLES_DIR / "paged_attention.py")
        heads = {"num_heads": 8, "num_kv_heads": 2, "head_dim": 64}
        args = paged_batch([1, 1], [40, 20], device=DEVICE, **heads)
        table, flat, stride = args[3], *kernel_arguments(mod, args)[3:5]
        assert isinstance(table, torch.Tensor) and isinstance(flat, torch.Tensor)
        self.assertEqual((flat.data_ptr(), stride), (table.data_ptr(), table.size(1)))
        wide = table.new_zeros(table.size(0), 64)
        wide[:, : table.size(1)] = table
        sliced = (*args[:3], wide[:, : table.size(1)], *args[4:])
        flat, stride = kernel_arguments(mod, sliced)[3:5]
        assert isinstance(flat, torch.Tensor)
        self.assertEqual(stride, table.size(1))
        self.assertTrue(torch.equal(flat.view(-1, stride), table))

    # TileIR's assembler rejects the kernel at sixteen tokens a tile
    # ("tileiras failed with error code 5 ... failed to compile Tile IR
    # program"); at four tokens a tile and at one it compiles, so those
    # tests run there.
    @onlyBackends(["triton", "cute"])
    @skipIfTileIR("tileiras fails to compile sixteen tokens a tile")
    @skipIfRefEager("the example's reductions over hl.arange need the compiler")
    def test_paged_attention_slots_past_a_range(self):
        # The last sequence has the most pages, three: its last tile of two
        # ends one slot past the block table, which is not read.
        self._check_paged_attention([16, 2, 2], lens=([1, 1, 16], [16, 16, 33]))
        # With the NaN page: the first query tile of the second sequence
        # sees one page of its four.  The other slot of its tile of two lies
        # past the boundary loop's range, so its page id is not read and
        # its keys and values are zero, like those of the slots past a
        # sequence's last page.
        self._check_paged_attention(
            [16, 2, 2], lens=([1, 64], [16, 64]), reserved_pages=1
        )

    @onlyBackends(["triton", "cute"])
    @skipIfTileIR("tileiras fails to compile sixteen tokens a tile")
    @skipIfRefEager("the example's reductions over hl.arange need the compiler")
    def test_paged_attention_padding_query_block(self):
        # Seventeen decodes at sixteen tokens a tile: the sixteenth
        # sequence owns a second, padding query block (its guard is false:
        # no loop of it runs), whose full-pages range is three pages at two
        # a tile.
        padded = ([1] * 17, [40] * 15 + [48, 40])
        self._check_paged_attention([16, 2, 2], lens=padded)
        if _get_backend() == "cute":
            self._check_paged_attention([16, 2, 2], lens=padded, cute_mma_dag="warp")

    @onlyBackends(["triton", "cute"])
    @skipIfRefEager("the example's reductions over hl.arange need the compiler")
    def test_paged_attention_head_from_the_end(self):
        # The KV head as an entry below zero: it counts from the end of its
        # dim and names the same head.  On cute it is the scalar entry of
        # the folded key and value loads.
        with tempfile.TemporaryDirectory() as directory:
            mod = example_variant(
                Path(directory), "from_the_end", *KV_HEAD_FROM_THE_END
            )
            _bound, config = self._check_paged_attention([4, 2, 2], mod=mod)
            if _get_backend() == "cute":
                self.assertEqual(config.config["cute_mma_dag"], "warp")

    def _check_dim_of_one_element(
        self, mod: typing.Any, blocks: list[int], batch: typing.Any
    ):
        """A sequence of two pages over a dim of one element whose size
        ``mod`` specializes (``batch``: the block table as a view of one
        element, or the caches as views of one page): both page slots read
        that element, as with a table that names page 0 twice."""
        kernel = mod.paged_attention_kernel
        kernel.reset()
        self.addCleanup(kernel.reset)
        self.addCleanup(setattr, kernel, "configs", kernel.configs)
        kernel.configs = [helion.Config(block_sizes=blocks)]
        one, twice, whole = batch(
            num_heads=8, num_kv_heads=2, head_dim=64, dtype=HALF_DTYPE, device=DEVICE
        )
        result = mod.paged_attention(*one)
        torch.testing.assert_close(result, mod.paged_attention(*twice), rtol=0, atol=0)
        self.assertFalse(torch.equal(result, mod.paged_attention(*whole)))

    @onlyBackends(["triton", "cute"])
    @skipIfRefEager("the example's reductions over hl.arange need the compiler")
    def test_paged_attention_table_of_one_element(self):
        # An unmasked index tensor into a dim of one element reads the only
        # element: Triton's offset has no term for such a dim, and on cute
        # the folded rows read their table the same way.
        with tempfile.TemporaryDirectory() as directory:
            mod = example_variant(
                Path(directory), "table_size", *TABLE_SIZE_SPECIALIZED
            )
            self._check_dim_of_one_element(mod, [4, 2, 2], one_element_table_batch)

    @onlyBackends(["triton", "cute"])
    @skipIfRefEager("the example's reductions over hl.arange need the compiler")
    def test_paged_attention_pool_of_one_page(self):
        # The same for the dim the page ids index: every slot of a pool of
        # one page reads that page, whatever its page id.
        with tempfile.TemporaryDirectory() as directory:
            mod = example_variant(Path(directory), "pool_size", *POOL_SIZE_SPECIALIZED)
            self._check_dim_of_one_element(mod, [4, 2, 2], one_page_pool_batch)

    def _check_partial_full_tiles(self, *configs: list[int]):
        """The example with a full-pages loop over a range that is no whole
        number of tiles (the variant masks the scores of the slots past
        it), with NaN in page 0: those slots are the loop's tile mask
        alone, so their page ids are not read and their rows are zero."""
        with tempfile.TemporaryDirectory() as directory:
            mod = example_variant(Path(directory), "partial", *PARTIAL_FULL_TILES)
            for blocks in configs:
                self._check_paged_attention(blocks, reserved_pages=1, mod=mod)

    @onlyBackends(["triton", "cute"])
    @skipIfTileIR("tileiras fails to compile sixteen tokens a tile")
    @skipIfRefEager("the example's reductions over hl.arange need the compiler")
    def test_paged_attention_partial_full_tiles(self):
        # Sixteen and 32 tokens a tile: 64 and 128 fragment rows on cute.
        self._check_partial_full_tiles([16, 2, 2], [32, 2, 4])

    @onlyBackends(["triton", "cute"])
    @skipIfRefEager("the example's reductions over hl.arange need the compiler")
    def test_paged_attention_partial_full_tiles_of_few_tokens(self):
        # Four tokens and one a tile, four pages a full tile: the warp
        # mode's tiles on cute.
        self._check_partial_full_tiles([4, 2, 2], [1, 4, 4])

    @onlyBackends(["cute"])
    @skipIfNotCUDA()
    @skipIfCudaCapabilityLessThan((10, 0), reason="tensor-memory MMA is Blackwell's")
    def test_paged_attention_tensor_memory(self):
        if torch.cuda.get_device_capability()[0] != 10:
            self.skipTest("tcgen05 MMA-DAG currently admits only major architecture 10")
        # Sixteen tokens a tile are 64 fragment rows: the config names tiles
        # alone and takes the tensor-memory mode with the lookahead schedule;
        # the decodes' and the short sequence's tiles have dead rows.
        bound, config = self._check_paged_attention([16, 2, 2])
        self.assertEqual(config.config["cute_mma_dag"], "tcgen05")
        self.assertEqual(config.config["cute_mma_dag_lookahead"], "on")
        source = bound.to_code(config)
        self.assertIn("md_pre0", source)
        self.assertIn("if md_epi and md_live:", source)
        # ... and in program order, at two pages a full tile and one a
        # boundary tile.
        self._check_paged_attention([16, 1, 2], cute_mma_dag_lookahead="off")

    @onlyBackends(["cute"])
    @skipIfNotCUDA()
    @skipIfCudaCapabilityLessThan((10, 0), reason="tensor-memory MMA is Blackwell's")
    def test_paged_attention_tensor_memory_head_from_the_end(self):
        if torch.cuda.get_device_capability()[0] != 10:
            self.skipTest("tcgen05 MMA-DAG currently admits only major architecture 10")
        # The KV head as an entry below zero selects the same head in the
        # coordinates of the key and value boxes.
        with tempfile.TemporaryDirectory() as directory:
            mod = example_variant(
                Path(directory), "from_the_end", *KV_HEAD_FROM_THE_END
            )
            _bound, config = self._check_paged_attention([16, 2, 2], mod=mod)
            self.assertEqual(config.config["cute_mma_dag"], "tcgen05")

    @onlyBackends(["cute"])
    @skipIfNotCUDA()
    @skipIfCudaCapabilityLessThan((10, 0), reason="tensor-memory MMA is Blackwell's")
    def test_paged_attention_tensor_memory_table_of_one_element(self):
        if torch.cuda.get_device_capability()[0] != 10:
            self.skipTest("tcgen05 MMA-DAG currently admits only major architecture 10")
        # A block table of one element: the page ids of the boxes are read
        # at that element.
        with tempfile.TemporaryDirectory() as directory:
            mod = example_variant(
                Path(directory), "table_size", *TABLE_SIZE_SPECIALIZED
            )
            self._check_dim_of_one_element(mod, [16, 2, 2], one_element_table_batch)

    @onlyBackends(["cute"])
    @skipIfNotCUDA()
    @skipIfCudaCapabilityLessThan((10, 0), reason="tensor-memory MMA is Blackwell's")
    def test_paged_attention_few_row_tiles(self):
        if torch.cuda.get_device_capability()[0] != 10:
            self.skipTest("tcgen05 MMA-DAG currently admits only major architecture 10")
        # 128-row tiles: the tiles of at most sixteen live rows (the decodes,
        # the three- and four-token sequences) issue 64-row MMAs, the one of
        # twenty rows 128-row ones; a decode's accumulator is rescaled only
        # where its maximum moved.
        bound, config = self._check_paged_attention([32, 2, 2])
        self.assertEqual(config.config["cute_mma_dag"], "tcgen05")
        source = bound.to_code(config)
        self.assertIn("if md_few else", source)
        self.assertIn("cute.arch.vote_any_sync(md_lrow and", source)

    @onlyBackends(["cute"])
    @skipIfNotCUDA()
    @skipIfCudaCapabilityLessThan((10, 0), reason="tensor-memory MMA is Blackwell's")
    def test_paged_attention_heads_first(self):
        if torch.cuda.get_device_capability()[0] != 10:
            self.skipTest("tcgen05 MMA-DAG currently admits only major architecture 10")
        # The KV heads first in the launch order, in both modes.
        _bound, config = self._check_paged_attention([32, 2, 2], loop_orders=[[1, 0]])
        self.assertEqual(config.config["cute_mma_dag"], "tcgen05")
        self.assertEqual(config.config["loop_orders"], [[1, 0]])
        _bound, config = self._check_paged_attention([4, 2, 2], loop_orders=[[1, 0]])
        self.assertEqual(config.config["cute_mma_dag"], "warp")
        self.assertEqual(config.config["loop_orders"], [[1, 0]])

    @onlyBackends(["triton", "cute"])
    @skipIfRefEager("the example's reductions over hl.arange need the compiler")
    def test_paged_attention_requires_whole_head_groups(self):
        mod = import_path(EXAMPLES_DIR / "paged_attention.py")
        kernel = mod.paged_attention_kernel
        kernel.reset()
        self.addCleanup(kernel.reset)
        self.addCleanup(setattr, kernel, "configs", kernel.configs)
        kernel.configs = [helion.Config(block_sizes=[1, 1, 1])]
        args = paged_batch(
            [1],
            [16],
            num_heads=10,
            num_kv_heads=3,
            head_dim=64,
            dtype=HALF_DTYPE,
            device=DEVICE,
        )
        q, key, value, *rest = args
        with self.assertRaisesRegex(AssertionError, "incomplete query head group"):
            mod.paged_attention(*args)
        with self.assertRaisesRegex(AssertionError, "key and value head counts differ"):
            mod.paged_attention(q[:, :9], key, value[:, :, :2], *rest)

    @onlyBackends(["triton"])
    @skipIfRefEager("the example's reductions over hl.arange need the compiler")
    def test_paged_attention_split_head_groups(self):
        # Odd groups split to one head, groups of six to two. In both
        # cases every subgroup must use the original KV head.
        self._check_paged_attention([4, 2, 2], reserved_pages=1, heads=(12, 4))
        self._check_paged_attention(
            [1, 4, 4], lens=([1] * 3, [40, 37, 20]), heads=(12, 2)
        )

    @onlyBackends(["cute"])
    @skipIfNotCUDA()
    @skipIfRefEager("the example's reductions over hl.arange need the compiler")
    def test_paged_attention_head_group_of_three(self):
        # Twelve query heads over four KV heads: three query rows a token.
        # The warp mode pads the rows to a power of two, the extra rows
        # dead: four tokens are 12 of 16 rows, sixteen tokens 48 of 64.
        # With page 0 holding NaN; and a batch of decodes, one token a tile.
        for blocks in ([4, 2, 2], [16, 4, 4]):
            _bound, config = self._check_paged_attention(
                blocks, reserved_pages=1, heads=(12, 4), cute_mma_dag="warp"
            )
            self.assertEqual(config.config["cute_mma_dag"], "warp")
        decodes = ([1] * 9, [40, 37, 20, 50, 1, 16, 17, 33, 300])
        self._check_paged_attention(
            [1, 4, 4], lens=decodes, reserved_pages=1, heads=(12, 4)
        )

    @onlyBackends(["cute"])
    @skipIfNotCUDA()
    @skipIfRefEager("the example's reductions over hl.arange need the compiler")
    def test_paged_attention_head_group_of_seven(self):
        # 28 query heads over four KV heads: seven query rows a token, 14
        # of 16 rows at two tokens a tile and 112 of 128 at sixteen.
        for blocks in ([2, 1, 1], [16, 2, 2]):
            _bound, config = self._check_paged_attention(
                blocks, reserved_pages=1, heads=(28, 4), cute_mma_dag="warp"
            )
            self.assertEqual(config.config["cute_mma_dag"], "warp")
        decodes = ([1] * 5, [40, 37, 20, 50, 300])
        self._check_paged_attention([1, 2, 8], lens=decodes, heads=(28, 4))

    @onlyBackends(["cute"])
    @skipIfNotCUDA()
    @skipIfCudaCapabilityLessThan((10, 0), reason="tensor-memory MMA is Blackwell's")
    def test_paged_attention_tensor_memory_head_groups(self):
        if torch.cuda.get_device_capability()[0] != 10:
            self.skipTest("tcgen05 MMA-DAG currently admits only major architecture 10")
        # Head groups of three and seven on tensor memory: the query rows
        # are one box in the first rows of the tile, the rows past it dead
        # (96 and 48 rows of a group of three at 32 and 16 tokens, 112 of a
        # group of seven at 16), with page 0 holding NaN.
        for heads, blocks in (((12, 4), [32, 2, 2]), ((12, 4), [16, 4, 4])):
            _bound, config = self._check_paged_attention(
                blocks, reserved_pages=1, heads=heads
            )
            self.assertEqual(config.config["cute_mma_dag"], "tcgen05")
        _bound, config = self._check_paged_attention(
            [16, 2, 2], reserved_pages=1, heads=(28, 4), cute_mma_dag_lookahead="off"
        )
        self.assertEqual(config.config["cute_mma_dag"], "tcgen05")

    @patch.object(_compat, "_supports_tensor_descriptor", lambda: False)
    @skipIfXPU("failure on XPU")
    def test_attention_block_pointer(self):
        args = (
            torch.randn(2, 32, 1024, 64, dtype=HALF_DTYPE, device=DEVICE),
            torch.randn(2, 32, 512, 64, dtype=HALF_DTYPE, device=DEVICE),
            torch.randn(2, 32, 512, 64, dtype=HALF_DTYPE, device=DEVICE),
        )
        check_example(
            "attention",
            args,
            (torch.nn.functional.scaled_dot_product_attention(*args), None),
            block_sizes=[16, 32, 16],
            num_stages=1,
            indexing="block_ptr",
        )

    def test_attention_dynamic(self):
        args = (
            torch.randn(1, 32, 512, 64, dtype=torch.float32, device=DEVICE),
            torch.randn(1, 32, 512, 64, dtype=torch.float32, device=DEVICE),
            torch.randn(1, 32, 512, 64, dtype=torch.float32, device=DEVICE),
        )
        check_example(
            "attention",
            args,
            (torch.nn.functional.scaled_dot_product_attention(*args), None),
            fn_name="attention_dynamic",
            block_sizes=[1, 64, 32],
        )

    def test_sparse_attn_indexer(self):
        mod = import_path(EXAMPLES_DIR / "sparse_attn_indexer.py")
        torch.manual_seed(0)
        args = mod.indexer_inputs(num_tokens=128, kv_len=512)
        # Kernel and reference both round each head's bf16 score before the
        # weighted sum, so they agree exactly except where a different fp32
        # accumulation order lands a score on the other side of a bf16 rounding
        # boundary; see MAX_MISMATCH_PCT in the example. Positions outside the
        # window are -inf on both sides and compare equal.
        check_example(
            "sparse_attn_indexer",
            args,
            mod.ref_mqa_logits(*args),
            fn_name="mqa_logits",
            block_sizes=[16, 128],
            atol=1e-2,
            max_mismatch_pct=mod.MAX_MISMATCH_PCT,
            max_mismatched_abs_diff=mod.MAX_MISMATCHED_ABS_DIFF,
        )

    @skipIfPallasInterpret("numerical mismatch in JAX interpret mode")
    def test_sparse_attn_indexer_decode(self):
        mod = import_path(EXAMPLES_DIR / "sparse_attn_indexer.py")
        torch.manual_seed(0)
        args = mod.indexer_inputs(num_tokens=1, kv_len=512)
        # Same rounding-boundary budget as test_sparse_attn_indexer above.
        check_example(
            "sparse_attn_indexer",
            args,
            mod.ref_mqa_logits(*args),
            fn_name="mqa_logits_decode",
            block_sizes=[1, 128],
            atol=1e-2,
            max_mismatch_pct=mod.MAX_MISMATCH_PCT,
            max_mismatched_abs_diff=mod.MAX_MISMATCHED_ABS_DIFF,
        )

    @xfailIfPallasInterpret("jax interpret-mode discharge bug on fp16 pipeline buffers")
    def test_xsa(self):
        args = (
            torch.randn(2, 32, 1024, 64, dtype=HALF_DTYPE, device=DEVICE),
            torch.randn(2, 32, 1024, 64, dtype=HALF_DTYPE, device=DEVICE),
            torch.randn(2, 32, 1024, 64, dtype=HALF_DTYPE, device=DEVICE),
        )
        mod = import_path(EXAMPLES_DIR / "xsa.py")
        check_example(
            "xsa",
            args,
            mod.ref_xsa(*args),
            fn_name="xsa_kernel",
            block_sizes=[1, 64, 32],
        )

    @xfailIfPallasInterpret("jax interpret-mode discharge bug on fp16 pipeline buffers")
    def test_xsa_near_zero_v(self):
        q = torch.randn(2, 4, 128, 64, dtype=HALF_DTYPE, device=DEVICE)
        k = torch.randn_like(q)
        v = torch.randn_like(q)
        # Force ||V_i|| = 0 < eps so F.normalize's eps-clamp matters.
        v[..., 0, :] = 0.0
        args = (q, k, v)
        mod = import_path(EXAMPLES_DIR / "xsa.py")
        check_example(
            "xsa",
            args,
            mod.ref_xsa(*args),
            fn_name="xsa_kernel",
            block_sizes=[1, 64, 32],
        )

    def test_concat_simple(self):
        args = (
            torch.randn(512, 500, device=DEVICE),
            torch.randn(512, 512, device=DEVICE),
        )
        check_example(
            "concatenate",
            args,
            torch.cat(args, dim=1),
            fn_name="concat2d_dim1_simple",
        )

    @skipIfPallas("indirect access is unsupported by both one-hot and DMA lowering")
    def test_concat(self):
        args = (
            torch.randn(512, 500, device=DEVICE),
            torch.randn(512, 512, device=DEVICE),
        )
        check_example(
            "concatenate",
            args,
            torch.cat(args, dim=1),
            fn_name="concat2d_dim1",
        )

    @skipIfPallas("indirect access is unsupported by both one-hot and DMA lowering")
    @patch.object(_compat, "_supports_tensor_descriptor", lambda: False)
    def test_concat_block_ptr(self):
        args = (
            torch.randn(222, 100, device=DEVICE),
            torch.randn(222, 151, device=DEVICE),
        )
        check_example(
            "concatenate",
            args,
            torch.cat(args, dim=1),
            fn_name="concat2d_dim1",
            indexing="block_ptr",
            block_sizes=[128, 64],
        )

    @xfailIfPallas("BlockSpec tiling failure")
    def test_jagged_dense_add(self):
        mod = import_path(EXAMPLES_DIR / "jagged_dense_add.py")
        args = (
            *mod.random_jagged_2d(500, 5000, device=DEVICE),
            torch.randn(500, 5000, device=DEVICE),
        )
        check_example(
            "jagged_dense_add",
            args,
            mod.jagged_dense_add_2d_reference(*args),
            fn_name="jagged_dense_add_2d",
        )

    @xfailIfPallas("Pallas rejects int64 inputs (jagged offsets)")
    @skipIfXPU("Jagged tensor operations not fully supported on XPU")
    @skipIfRefEager("hl.jagged_tile does not support ref mode yet")
    def test_jagged_dense_bmm(self):
        mod = import_path(EXAMPLES_DIR / "jagged_dense_bmm.py")
        seq_offsets, jagged, dense, bias = mod.random_input(
            D=32, K=24, batch_size=16, max_seq_len=32, dtype=torch.float32
        )
        args = (seq_offsets, jagged, dense, bias)
        check_example(
            "jagged_dense_bmm",
            args,
            mod.jagged_dense_bmm_reference(*args),
        )

    @skipIfPallas("masked indirect store is unsupported by one-hot and DMA lowering")
    def test_moe_matmul_ogs(self):
        mod = import_path(EXAMPLES_DIR / "moe_matmul_ogs.py")

        B = 1000  # tokens / rows
        K = 500  # hidden size
        N = 200  # output size
        n_experts = 30
        A = torch.randn(B, K, device=DEVICE, dtype=HALF_DTYPE)
        W = torch.randn(n_experts, K, N, device=DEVICE, dtype=HALF_DTYPE)
        top1_expert_per_token = torch.randint(n_experts, (B,), device=DEVICE)

        args = (A, W, top1_expert_per_token)
        helion_kernel_args = mod.moe_matmul_ogs_helion_kernel_args_gen(
            A, W, top1_expert_per_token
        )
        expected = mod.moe_matmul_ogs_reference(*args)
        # A 64-row token tile is larger than any expert's ~33 tokens, so each
        # expert's first tile also holds padding rows that alias its first token.
        for block_sizes in ([16, 16, 16], [64, 16, 16]):
            check_example(
                "moe_matmul_ogs",
                helion_kernel_args,
                expected,
                block_sizes=block_sizes,
            )

    @patch.object(_compat, "_supports_tensor_descriptor", lambda: False)
    def test_matmul_split_k(self):
        args = (
            torch.randn(64, 1024, device=DEVICE),
            torch.randn(1024, 64, device=DEVICE),
        )
        check_example(
            "matmul_split_k",
            args,
            torch.matmul(*args),
            indexing="block_ptr",
            block_sizes=[16, 16, 32],
            split_k=8,
        )

    @onlyBackends(["triton", "pallas"])
    @skipIfFn(
        lambda: _get_backend() == "pallas" and not is_pallas_interpret(),
        "uint8 and bool rows on a TPU are not checked here",
    )
    def test_sum_integer_dtypes(self):
        # A row of 256 uint8 or bool ones sums to 256, which neither input
        # dtype holds: such rows sum to int32, as int32 rows do.
        sum_kernel = import_example("sum").sum_kernel
        expected = torch.full([8], 256, device=DEVICE, dtype=torch.int32)
        for dtype in (torch.uint8, torch.bool, torch.int32):
            x = torch.ones([8, 256], device=DEVICE, dtype=dtype)
            torch.testing.assert_close(
                output_only(sum_kernel, (x,), block_sizes=[8]), expected
            )

    def test_sum(self):
        args = (torch.randn([512, 512], device=DEVICE, dtype=torch.float32),)
        check_example(
            "sum",
            args,
            torch.sum(args[0], dim=-1),
            fn_name="sum_kernel",
            block_sizes=[8],
        )

    def test_sum_1d_split(self):
        # A long 1D sum runs as two launches of sum_kernel: the rows of a view,
        # then their partial sums (and the elements past the last full row).
        mod = import_example("sum")
        kernel = helion.kernel(
            mod.sum_kernel.fn, config=helion.Config(block_sizes=[1], num_warps=4)
        )
        shapes = []

        def sum_kernel(x: torch.Tensor) -> torch.Tensor:
            shapes.append(tuple(x.shape))
            return kernel(x)

        with patch.object(mod, "sum_kernel", sum_kernel):
            for n in (65536, 65536 + 5):
                x = torch.randn([n], device=DEVICE, dtype=torch.float32)
                # The FP64 reference on the host: a TPU has no 64-bit types.
                torch.testing.assert_close(
                    mod.sum_1d(x).cpu(),
                    x.cpu().double().sum().float(),
                    rtol=1e-5,
                    atol=1e-3,
                )
        self.assertEqual(shapes, [(16, 4096), (1, 16), (16, 4096), (1, 21)])

    def test_long_sum_manual(self):
        # longsum_manual uses hl.register_block_size to get a static bound for the
        # inner reduction loop, so range() receives a plain Python int — no JAX
        # tracer wrapping.  Use n=65536 (2x the 32768 block size) to exercise two
        # reduction loop iterations on Pallas.
        x = torch.randn([4, 65536], device=DEVICE, dtype=torch.float32)
        check_example(
            "long_sum",
            (x,),
            x.sum(-1),
            fn_name="longsum_manual",
        )

    def test_long_sum_manual_non_divisible(self):
        """Reduction loop OOB when block_size doesn't divide the reduction dim.

        longsum_manual uses dynamic shapes (static_shapes=False by default).
        Two different non-divisible N values exercise the runtime pad
        computation with different pad amounts.
        """
        for n in [50000, 40000]:
            x = torch.randn([4, n], device=DEVICE, dtype=torch.float32)
            check_example(
                "long_sum",
                (x,),
                x.sum(-1),
                fn_name="longsum_manual",
                block_sizes=[32768, 1],
            )

    @xfailIfPallas("JAX tracer error with dynamic shapes")
    @skipIfFn(
        lambda: _get_backend() == "cute" and in_ref_eager_mode(),
        "hl.jagged_tile does not support ref mode yet",
    )
    def test_jagged_mean(self):
        if _get_backend() == "cute":
            self._check_cute_jagged_mean()
            return
        num_rows, max_cols = 32, 64
        M = 8  # number of features
        lengths = torch.randint(1, max_cols + 1, (num_rows,), device=DEVICE)
        # Rows without elements: the kernel stores their zeros itself.
        lengths[::7] = 0
        x_offsets = torch.cat(
            [
                torch.zeros(1, dtype=torch.long, device=DEVICE),
                torch.cumsum(lengths, dim=0),
            ]
        )
        nnz = int(x_offsets[-1])
        x_data = torch.randn(nnz, M, dtype=torch.float32, device=DEVICE)
        # Rows without valid features, and rows whose features end before
        # the second feature tile, which reads none of their elements.
        feature_counts = torch.randint(
            0, M + 1, (num_rows,), dtype=torch.int32, device=DEVICE
        )
        args = (x_data, x_offsets, feature_counts, M)

        mod = import_path(EXAMPLES_DIR / "jagged_mean.py")
        expected = mod.reference_jagged_mean_kernel_pytorch(
            x_data, x_offsets, feature_counts, M
        )

        check_example(
            "jagged_mean",
            args,
            expected,
            fn_name="jagged_mean_kernel",
            block_sizes=[16, 4],
            rows_per_tile=2,
        )

    def _check_cute_jagged_mean(self):
        # On CuTe, jagged_mean_kernel is the example's rows-only kernel
        # (_jagged_mean_kernel_cute), checked with its own inputs and config.
        num_rows, max_cols = 32, 64
        M = 8  # number of features
        lengths = torch.randint(1, max_cols + 1, (num_rows,), device=DEVICE)
        x_offsets = torch.cat(
            [
                torch.zeros(1, dtype=torch.long, device=DEVICE),
                torch.cumsum(lengths, dim=0),
            ]
        )
        nnz = int(x_offsets[-1])
        x_data = torch.randn(nnz, M, dtype=torch.float32, device=DEVICE)
        feature_counts = torch.randint(
            1, M + 1, (num_rows,), dtype=torch.int32, device=DEVICE
        )
        args = (x_data, x_offsets, feature_counts, M)

        mod = import_path(EXAMPLES_DIR / "jagged_mean.py")
        expected = mod.reference_jagged_mean_kernel_pytorch(
            x_data, x_offsets, feature_counts, M
        )

        check_example(
            "jagged_mean",
            args,
            expected,
            fn_name="jagged_mean_kernel",
            block_sizes=[16, 8, 16],
        )

    @xfailIfPallas("requires triton module")
    @skipIfRefEager(
        "torch._higher_order_ops.associative_scan with tuple arg is not supported by ref eager mode yet"
    )
    def test_segment_reduction(self):
        num_nodes = 100
        num_edges = 1000
        num_features = 32
        dtype = torch.float32

        # Create sorted indices for segmented reduction
        indices = torch.randint(0, num_nodes, (num_edges,), device=DEVICE).sort()[0]
        input_data = torch.randn(num_edges, num_features, device=DEVICE, dtype=dtype)

        # Import and use the reference implementation
        mod = import_path(EXAMPLES_DIR / "segment_reduction.py")

        # Random segments, then one segment on node 0, whose last row only the
        # last-row flush ends: its masked next index (0) equals its own.
        for segment_ids in (indices, torch.zeros_like(indices)):
            args = (segment_ids, input_data, num_nodes)
            check_example(
                "segment_reduction",
                args,
                mod.segmented_reduction_pytorch(*args),
                fn_name="segmented_reduction_helion",
            )

    @onlyBackends(["triton"])
    @skipIfRefEager("checks the example's Triton reference, not a kernel")
    def test_segment_reduction_triton_reference(self):
        """The example's Triton reference ends the last segment at the last
        element too: one segment on node 0 over 1001 rows, which leaves the
        last block partial at every block size it autotunes over."""
        mod = import_path(EXAMPLES_DIR / "segment_reduction.py")
        indices = torch.zeros(1001, dtype=torch.int64, device=DEVICE)
        # Small integers: the atomic adds sum them exactly in any order.
        input_data = torch.randint(-4, 5, (1001, 32), device=DEVICE).float()
        args = (indices, input_data, 4)
        torch.testing.assert_close(
            mod.segmented_reduction_triton(*args),
            mod.segmented_reduction_pytorch(*args),
            rtol=0,
            atol=0,
        )

    @patch.object(_compat, "_supports_tensor_descriptor", lambda: False)
    @skipIfXPU("failure on XPU")
    def test_attention_persistent_interleaved_l2_grouping(self):
        """Test attention with persistent interleaved execution and L2 grouping for optimal performance."""
        args = (
            torch.randn(2, 16, 512, 64, dtype=HALF_DTYPE, device=DEVICE),
            torch.randn(2, 16, 512, 64, dtype=HALF_DTYPE, device=DEVICE),
            torch.randn(2, 16, 512, 64, dtype=HALF_DTYPE, device=DEVICE),
        )

        check_example(
            "attention",
            args,
            (torch.nn.functional.scaled_dot_product_attention(*args), None),
            block_sizes=[16, 32, 16],
            num_stages=1,
            pid_type="persistent_interleaved",
            l2_grouping=4,
            indexing="block_ptr",
        )

    @onlyBackends(["triton", "pallas", "cute"])
    @skipIfCudaCapabilityLessThan((9, 0), reason="FP8 requires CUDA capability >= 9.0")
    @xfailIfPallasInterpret("unsupported torch.float8_e4m3fn dtype")
    def test_fp8_attention(self):
        batch = 2
        heads = 4
        seq_len = 256
        head_dim = 64

        # Create FP16 tensors
        q = torch.randn(
            batch, heads, seq_len, head_dim, dtype=HALF_DTYPE, device=DEVICE
        )
        k = torch.randn(
            batch, heads, seq_len, head_dim, dtype=HALF_DTYPE, device=DEVICE
        )
        v = torch.randn(
            batch, heads, seq_len, head_dim, dtype=HALF_DTYPE, device=DEVICE
        )

        # Import the module
        mod = import_path(EXAMPLES_DIR / "fp8_attention.py")

        # Prepare FP8 inputs using the module's preprocessing function
        q_fp8, k_fp8, v_fp8 = mod.preprocess_fp8_attention_inputs(q, k, v)
        args = (q_fp8, k_fp8, v_fp8, batch, heads)

        # Get expected output from kernel
        expected = mod.fp8_attention_pytorch(q, k, v)()

        check_example(
            "fp8_attention",
            args,
            expected,
            fn_name="fp8_attention_kernel",
            block_sizes=[64, 64],
            atol=0.2,
            rtol=0.1,
        )

    @onlyBackends(["triton"])
    @skipIfCudaCapabilityLessThan((9, 0), reason="FP8 requires CUDA capability >= 9.0")
    def test_fp8_attention_long_uniform_rows(self):
        """At 2048 equal scores every softmax weight is 2**-11, below FP8's
        smallest subnormal (2**-9).  The kernel casts the weights relative to
        the row max (here 1) to FP8, and so does the reference: both give the
        mean of V, where normalized weights cast to FP8 would give zero."""
        batch, heads, seq_len, head_dim = 1, 2, 2048, 64
        shape = (batch, heads, seq_len, head_dim)
        q = torch.zeros(shape, dtype=HALF_DTYPE, device=DEVICE)
        k = torch.randn(shape, dtype=HALF_DTYPE, device=DEVICE)
        v = 1.0 + 0.5 * torch.randn(shape, dtype=HALF_DTYPE, device=DEVICE)
        mod = import_path(EXAMPLES_DIR / "fp8_attention.py")
        q_fp8, k_fp8, v_fp8 = mod.preprocess_fp8_attention_inputs(q, k, v)
        expected = mod.fp8_attention_pytorch(q, k, v)()
        # Each row is the mean of V, within half an FP8 step near 1.
        mean_v = v_fp8.float().mean(dim=-1).reshape(batch, heads, 1, head_dim)
        torch.testing.assert_close(
            expected.float(), mean_v.expand(shape), atol=0.0625, rtol=0.0
        )
        check_example(
            "fp8_attention",
            (q_fp8, k_fp8, v_fp8, batch, heads),
            expected,
            fn_name="fp8_attention_kernel",
            block_sizes=[64, 64],
            atol=0.2,
            rtol=0.1,
        )

    def test_layernorm_with_bias(self):
        x = -2.3 + 0.5 * torch.randn([32, 64], device=DEVICE, dtype=torch.bfloat16)
        weight = torch.randn([64], device=DEVICE, dtype=torch.bfloat16)
        bias = torch.randn([64], device=DEVICE, dtype=torch.bfloat16)

        args = (x, [64], weight, bias)

        # layer_norm_fwd returns (out, mean, rstd)
        # We only check the output tensor, not mean/rstd
        expected_out = torch.nn.functional.layer_norm(*args)

        check_example(
            "layer_norm",
            args,
            (expected_out, None, None),  # Expected: (output, mean, rstd)
            fn_name="layer_norm_fwd",
            block_size=32,
            num_warps=4,
            num_stages=3,
        )

    def test_layernorm_no_bias(self):
        """Test forward pass for layer normalization without bias."""
        x = -2.3 + 0.5 * torch.randn([32, 64], device=DEVICE, dtype=torch.bfloat16)
        weight = torch.randn([64], device=DEVICE, dtype=torch.bfloat16)

        args = (x, [64], weight, None)

        # layer_norm_fwd returns (out, mean, rstd)
        # We only check the output tensor, not mean/rstd
        expected_out = torch.nn.functional.layer_norm(*args)

        check_example(
            "layer_norm",
            args,
            (expected_out, None, None),  # Expected: (output, mean, rstd)
            fn_name="layer_norm_fwd",
            block_size=32,
            num_warps=4,
            num_stages=3,
        )

    def test_layernorm_reduction_not_divisible(self):
        """Reduction loop OOB when reduction_loops doesn't divide the reduction dim."""
        batch_size = 4
        dim = 48  # not divisible by reduction_loops=32
        x = torch.randn([batch_size, dim], device=DEVICE, dtype=HALF_DTYPE)
        weight = torch.randn([dim], device=DEVICE, dtype=HALF_DTYPE)
        bias = torch.randn([dim], device=DEVICE, dtype=HALF_DTYPE)

        args = (x, [dim], weight, bias, 1e-5)
        expected_out = torch.nn.functional.layer_norm(*args)

        check_example(
            "layer_norm",
            args,
            (expected_out, None, None),
            fn_name="layer_norm_fwd",
            block_size=1,
            reduction_loops=32,
        )

    def _run_layernorm_bwd(
        self,
        batch_size: int,
        dim: int,
        seed: int = 0,
        fn_name: str = "layer_norm_bwd",
        compute_bias_grad: bool = True,
    ) -> None:
        eps = 1e-4
        atol = 3e-2
        rtol = 5e-2

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        x = -2.3 + 0.5 * torch.randn([batch_size, dim], device=DEVICE, dtype=HALF_DTYPE)
        weight = torch.randn([dim], device=DEVICE, dtype=HALF_DTYPE)
        bias = torch.randn([dim], device=DEVICE, dtype=HALF_DTYPE)
        grad_out = torch.randn([batch_size, dim], device=DEVICE, dtype=HALF_DTYPE)

        x_fp32 = x.to(torch.float32)
        mean = x_fp32.mean(dim=-1)
        var = x_fp32.var(dim=-1, unbiased=False)
        rstd = torch.rsqrt(var + eps)

        x_ref = x.clone().detach().requires_grad_(True)
        weight_ref = weight.clone().detach().requires_grad_(True)
        bias_ref = bias.clone().detach().requires_grad_(True)

        y_ref = torch.nn.functional.layer_norm(x_ref, [dim], weight_ref, bias_ref, eps)
        y_ref.backward(grad_out.detach())

        expected = (
            x_ref.grad.detach(),
            weight_ref.grad.detach(),
            bias_ref.grad.detach() if compute_bias_grad else None,
        )

        args = (grad_out, x, mean, rstd, weight, compute_bias_grad)
        config = {"block_sizes": [32, 1], "num_warps": 4, "num_stages": 3}

        check_example(
            "layer_norm",
            args,
            expected,
            fn_name=fn_name,
            rtol=rtol,
            atol=atol,
            **config,
        )
        if not compute_bias_grad:
            # check_example reads an expected None as "any value".
            kernel = getattr(import_example("layer_norm"), fn_name)
            self.assertIsNone(output_only(kernel, args, **config)[2])

    @skipIfA10G("accuracy check fails on A10G GPUs")
    def test_layernorm_bwd(self):
        """Test combined backward pass for layer norm with bias."""
        self._run_layernorm_bwd(batch_size=32, dim=64)

    @xfailIfPallas("VMEM OOM: untiled block specs load full tensors")
    @skipIfA10G("accuracy check fails on A10G GPUs")
    def test_layernorm_bwd_large_batch(self):
        """Regression test: large batch, small dim."""
        self._run_layernorm_bwd(batch_size=1152 * 1000, dim=16, seed=1)

    @onlyBackends(["triton", "cute"])
    @skipIfRefEager("large reduction tests the compiled partial sums")
    def test_layernorm_bwd_mixed_bias_dtype(self):
        # The FP32 bias gradient of 65536 overflows the FP16 weight dtype.
        mod = import_example("layer_norm")
        m, n = 65536, 16
        x = torch.zeros((m, n), device=DEVICE, dtype=torch.float16)
        weight = torch.ones_like(x[0])
        args = (
            torch.ones_like(x),
            x,
            torch.zeros(m, device=DEVICE),
            torch.ones(m, device=DEVICE),
            weight,
            True,
            torch.float32,
        )
        kernels = [mod.layer_norm_bwd]
        if _get_backend() == "triton":
            kernels.append(mod.layer_norm_bwd_one_sum)
        for kernel in kernels:
            with self.subTest(kernel=kernel.name):
                dx, dw, db = output_only(kernel, args, block_sizes=[64, 16])
                torch.testing.assert_close(dx, x)
                torch.testing.assert_close(dw, torch.zeros_like(weight))
                torch.testing.assert_close(
                    db, torch.full((n,), float(m), device=DEVICE)
                )
                reverse = (
                    args[0][:64],
                    x[:64],
                    args[2][:64],
                    args[3][:64],
                    weight.float(),
                    True,
                    torch.float16,
                )
                _, dw, db = output_only(kernel, reverse, block_sizes=[64, 16])
                self.assertEqual(dw.dtype, torch.float32)
                torch.testing.assert_close(db, torch.full_like(weight, 64))

    @skipIfNotTriton("LayerNormFunction launches layer_norm_bwd_one_sum on Triton")
    @skipIfA10G("accuracy check fails on A10G GPUs")
    def test_layernorm_bwd_one_sum(self):
        """The backward that LayerNormFunction launches on Triton: the dW and
        dB partial rows of 64 blocks of rows in one buffer and one host sum,
        with and without the bias gradient."""
        mod = import_example("layer_norm")
        self.assertIs(mod._layer_norm_bwd_kernel(), mod.layer_norm_bwd_one_sum)
        for compute_bias_grad in (True, False):
            self._run_layernorm_bwd(
                batch_size=2048,
                dim=64,
                fn_name="layer_norm_bwd_one_sum",
                compute_bias_grad=compute_bias_grad,
            )

    @skipIfNotTriton(
        "LayerNormFunction sums the partials with layer_norm_bwd_sum_partials on Triton"
    )
    @skipIfA10G("accuracy check fails on A10G GPUs")
    def test_layernorm_bwd_partials(self):
        """The backward that LayerNormFunction launches on Triton: the partial
        weight and bias gradients of 67 blocks of 32 rows in tiles of 16 (the
        last block 8 rows), then their sums in chunks of 16 rows and 64-wide
        tiles (the last ones short), with and without the bias gradient, and
        into a bias of another dtype than the weight's."""
        mod = import_example("layer_norm")
        m, n, rows_per_block, eps = 2120, 1000, 32, 1e-5
        x = -2.3 + 0.5 * torch.randn([m, n], device=DEVICE)
        weight = torch.randn([n], device=DEVICE)
        bias = torch.randn([n], device=DEVICE)
        # Inputs up to 16 MiB keep layer_norm_bwd_one_sum and its host sum.
        big = x.new_empty([4096, 1025])
        self.assertTrue(mod._layer_norm_bwd_sums_partials_in_helion(big))
        self.assertFalse(mod._layer_norm_bwd_sums_partials_in_helion(big[:, :1024]))
        # At most one block of rows per compute unit, the fewest rows that do.
        rows = mod.layer_norm_bwd_rows_per_block(4096, big.device)
        num_sm = helion.runtime.get_num_sm(big.device)
        self.assertEqual(rows, helion.next_power_of_2(rows))
        self.assertLessEqual(helion.cdiv(4096, rows), num_sm)
        if rows > 1:
            self.assertGreater(helion.cdiv(4096, rows // 2), num_sm)
        grad_out = torch.randn([m, n], device=DEVICE)
        mean = x.mean(dim=-1)
        rstd = torch.rsqrt(x.var(dim=-1, unbiased=False) + eps)
        x_ref, weight_ref, bias_ref = (
            t.detach().clone().requires_grad_(True) for t in (x, weight, bias)
        )
        torch.nn.functional.layer_norm(x_ref, [n], weight_ref, bias_ref, eps).backward(
            grad_out
        )
        x_hat = (x - mean[:, None]) * rstd[:, None]

        def per_block(products: torch.Tensor) -> torch.Tensor:
            products = torch.nn.functional.pad(products, (0, 0, 0, -m % rows_per_block))
            return products.view(-1, rows_per_block, n).sum(1)

        sum_config = {"block_sizes": [64], "reduction_loops": [16]}
        for compute_bias_grad in (True, False):
            grad_x, grad_weight_blocks, grad_bias_blocks = output_only(
                mod.layer_norm_bwd_partials,
                (grad_out, x, mean, rstd, weight, rows_per_block, compute_bias_grad),
                block_sizes=[16],
                num_warps=4,
            )
            torch.testing.assert_close(grad_x, x_ref.grad, rtol=1e-4, atol=1e-4)
            torch.testing.assert_close(
                grad_weight_blocks, per_block(grad_out * x_hat), rtol=1e-4, atol=1e-4
            )
            if compute_bias_grad:
                torch.testing.assert_close(
                    grad_bias_blocks, per_block(grad_out), rtol=1e-4, atol=1e-4
                )
            else:
                self.assertIsNone(grad_bias_blocks)
            grad_weight, grad_bias = output_only(
                mod.layer_norm_bwd_sum_partials,
                (
                    grad_weight_blocks,
                    grad_bias_blocks,
                    weight,
                    bias if compute_bias_grad else None,
                ),
                **sum_config,
            )
            torch.testing.assert_close(
                grad_weight, weight_ref.grad, rtol=1e-4, atol=1e-3
            )
            if compute_bias_grad:
                torch.testing.assert_close(
                    grad_bias, bias_ref.grad, rtol=1e-4, atol=1e-3
                )
            else:
                self.assertIsNone(grad_bias)
        # The bias gradient takes the bias's dtype, FP32 beside a HALF_DTYPE
        # weight, where rounding to HALF_DTYPE would miss the tolerance.
        grad_weight, grad_bias = output_only(
            mod.layer_norm_bwd_sum_partials,
            (grad_weight_blocks, per_block(grad_out), weight.to(HALF_DTYPE), bias),
            **sum_config,
        )
        self.assertEqual(grad_weight.dtype, HALF_DTYPE)
        self.assertEqual(grad_bias.dtype, torch.float32)
        torch.testing.assert_close(grad_bias, bias_ref.grad, rtol=1e-4, atol=1e-3)

    @skipIfNotTriton("LayerNormFunction launches layer_norm_bwd_one_sum on Triton")
    def test_layernorm_function_bias_of_another_dtype(self):
        """LayerNormFunction below 16 MiB, with a HALF_DTYPE weight and an
        FP32 bias: the bias gradient comes in FP32, at column sums of -65536,
        which HALF_DTYPE would round (float16 to infinity)."""
        mod = import_example("layer_norm")
        m, n = 65536, 16
        x = torch.randn([m, n], device=DEVICE, requires_grad=True)
        weight = torch.randn([n], device=DEVICE, dtype=HALF_DTYPE).requires_grad_()
        bias = torch.randn([n], device=DEVICE, requires_grad=True)
        self.assertFalse(mod._layer_norm_bwd_sums_partials_in_helion(x))

        def configured(kernel: helion.Kernel, **config: object) -> helion.Kernel:
            return helion.kernel(
                kernel.fn,
                config=helion.Config(**config),
                ignore_warnings=list(kernel.settings.ignore_warnings),
            )

        with (
            patch.object(
                mod, "layer_norm_fwd", configured(mod.layer_norm_fwd, block_sizes=[32])
            ),
            patch.object(
                mod,
                "layer_norm_bwd_one_sum",
                configured(mod.layer_norm_bwd_one_sum, block_sizes=[64, 16]),
            ),
        ):
            result = mod.layer_norm(x, [n], weight, bias, 1e-5)
            result.backward(torch._neg_view(torch.ones_like(x)))
            grad = torch.ones_like(x, requires_grad=True)
            result = mod.layer_norm(x, [n], weight, bias, 1e-5)
            (db,) = torch.autograd.grad(result, bias, grad, create_graph=True)
            (dgrad,) = torch.autograd.grad(db.sum(), grad)
            torch.testing.assert_close(dgrad, torch.ones_like(grad))
        self.assertEqual(bias.grad.dtype, torch.float32)
        torch.testing.assert_close(bias.grad, torch.full_like(bias, -float(m)))

    def test_softmax_bwd(self):
        m, n = 2048, 2048
        x = torch.randn([m, n], device=DEVICE, dtype=torch.bfloat16, requires_grad=True)
        grad_out = torch.randn([m, n], device=DEVICE, dtype=torch.bfloat16)

        softmax_two_pass = import_example("softmax").softmax_two_pass

        config = helion.Config(block_size=[128, 128], num_warps=4, num_stages=3)
        configured_kernel = helion.kernel(softmax_two_pass.fn, config=config)
        y = configured_kernel(x)

        x_torch = x.detach().clone().requires_grad_(True)
        y_torch = torch.nn.functional.softmax(x_torch, dim=-1)
        y_torch.backward(grad_out)

        check_example(
            "softmax",
            (grad_out, y),
            x_torch.grad,
            fn_name="softmax_bwd",
            rtol=1e-3,
            atol=1e-3,
        )

    def test_softmax_bwd_tile_sums_keep_fp32(self):
        # Each row's sum of softmax_output * grad_output is 1 + eps / 2, exact
        # in FP32 and a tie that rounds to 1 in the inputs' dtype. With the
        # tile sums in FP32 the first two columns' gradients are -eps / 4 and
        # eps / 4; tile sums rounded to the inputs' dtype give 0 and eps / 2.
        m, n = 8, 128
        eps = torch.finfo(HALF_DTYPE).eps
        softmax_output = torch.zeros([m, n], device=DEVICE, dtype=HALF_DTYPE)
        softmax_output[:, :2] = 0.5
        grad_out = torch.zeros([m, n], device=DEVICE, dtype=HALF_DTYPE)
        grad_out[:, 0] = 1.0
        grad_out[:, 1] = 1.0 + eps
        expected = torch.zeros_like(grad_out)
        expected[:, 0] = -eps / 4
        expected[:, 1] = eps / 4
        check_example(
            "softmax",
            (grad_out, softmax_output),
            expected,
            fn_name="softmax_bwd",
            block_sizes=[8, 128, 128],
            rtol=0,
            atol=0,
        )

    @skipIfNotTriton("FP64 sums are checked on Triton")
    def test_softmax_bwd_fp64_sums_in_fp64(self):
        # Each row's products, about 2**23 + 0.125 and -2**23 + 0.125, sum to
        # 0.25 in FP64 and to 0 in FP32, which rounds both to +-2**23: the
        # third column's gradient is 0.5 * (0 - 0.25) only with FP64 sums. An
        # FP64 softmax_output makes the sums FP64 whatever grad_output's dtype.
        m, n = 8, 128
        softmax_output = torch.zeros([m, n], device=DEVICE, dtype=torch.float64)
        softmax_output[:, :3] = torch.tensor(
            [0.25 + 2**-28, 0.25 - 2**-28, 0.5], dtype=torch.float64
        )
        for dtype in (torch.float64, torch.float32):
            grad_out = torch.zeros([m, n], device=DEVICE, dtype=dtype)
            grad_out[:, :2] = torch.tensor([2.0**25, -(2.0**25)], dtype=dtype)
            result = output_only(
                import_example("softmax").softmax_bwd,
                (grad_out, softmax_output),
                block_sizes=[8, 128, 128],
            )
            expected = softmax_output * (grad_out.double() - 0.25)
            torch.testing.assert_close(result, expected.to(dtype), rtol=0, atol=0)

    def test_layernorm_without_bias(self):
        x = -2.3 + 0.5 * torch.randn([32, 64], device=DEVICE, dtype=torch.bfloat16)
        weight = torch.randn([64], device=DEVICE, dtype=torch.bfloat16)

        args = (x, [64], weight, None)
        # Test returns (output, mean, rstd) tuple
        expected_out = torch.nn.functional.layer_norm(x, [64], weight)
        expected = (expected_out, None, None)
        check_example(
            "layer_norm",
            args,
            expected,
            fn_name="layer_norm_fwd",
            block_size=32,
            num_warps=4,
            num_stages=3,
        )

    @xfailIfPallas("JAX tracer error with dynamic shapes")
    @skipIfRefEager("hl.jagged_tile does not support ref mode yet")
    def test_jagged_softmax(self):
        if _get_backend() == "cute":
            self._check_cute_jagged_softmax()
            return
        num_rows, max_cols = 128, 64
        M = 13  # number of features: a second feature tile, cut short
        lengths = torch.randint(1, max_cols + 1, (num_rows,), device=DEVICE)
        x_offsets = torch.cat(
            [
                torch.zeros(1, dtype=torch.long, device=DEVICE),
                torch.cumsum(lengths, dim=0),
            ]
        )
        nnz = int(x_offsets[-1])
        x_data = torch.randn(nnz, M, dtype=torch.float32, device=DEVICE)
        args = (x_data, x_offsets)

        # Import and use the reference implementation
        mod = import_path(EXAMPLES_DIR / "jagged_softmax.py")
        expected = mod.reference_jagged_softmax_pytorch(x_data, x_offsets)

        check_example(
            "jagged_softmax",
            args,
            expected,
            fn_name="jagged_softmax_kernel",
            block_sizes=[8, 16, 16],
            rows_per_tile=2,
        )

    def _check_cute_jagged_softmax(self):
        # On CuTe, jagged_softmax_kernel is the example's rows-only kernel
        # (_jagged_softmax_kernel_cute), checked with its own inputs and config.
        num_rows, max_cols = 128, 64
        M = 8  # number of features
        lengths = torch.randint(1, max_cols + 1, (num_rows,), device=DEVICE)
        x_offsets = torch.cat(
            [
                torch.zeros(1, dtype=torch.long, device=DEVICE),
                torch.cumsum(lengths, dim=0),
            ]
        )
        nnz = int(x_offsets[-1])
        x_data = torch.randn(nnz, M, dtype=torch.float32, device=DEVICE)
        args = (x_data, x_offsets)

        # Import and use the reference implementation
        mod = import_path(EXAMPLES_DIR / "jagged_softmax.py")
        expected = mod.reference_jagged_softmax_pytorch(x_data, x_offsets)

        check_example(
            "jagged_softmax",
            args,
            expected,
            fn_name="jagged_softmax_kernel",
            block_sizes=[16, 8, 16, 16],
        )

    @xfailIfPallas("JAX tracer error with dynamic shapes")
    @skipIfRefEager("hl.jagged_tile does not support ref mode yet")
    def test_jagged_softmax_bfloat16_and_infinities(self):
        # Row 0: feature 0 starts with a block of -inf (no NaN may come of
        # it). Row 1: 8192 zeros, whose sum a bfloat16 accumulator stops
        # at 4096.
        x_data = torch.randn(17 + 8192, 2, device=DEVICE).to(torch.bfloat16)
        x_data[:16, 0] = float("-inf")
        x_data[17:] = 0
        x_offsets = torch.tensor([0, 17, 17 + 8192], device=DEVICE)
        mod = import_path(EXAMPLES_DIR / "jagged_softmax.py")
        expected = mod.reference_jagged_softmax_pytorch(x_data, x_offsets)
        check_example(
            "jagged_softmax",
            (x_data, x_offsets),
            expected,
            fn_name="jagged_softmax_kernel",
            block_sizes=[2, 2, 16, 16] if _get_backend() == "cute" else [2, 16, 16],
            atol=1e-6,
            rtol=2e-2,
        )

    @onlyBackends(["cute", "triton"])
    @skipIfRefEager("hl.jagged_tile does not support ref mode yet")
    def test_jagged_integer_sum_and_softmax(self):
        values = torch.ones((16, 8), device=DEVICE, dtype=torch.int32)
        offsets = torch.tensor([0, 16], device=DEVICE)
        cute = _get_backend() == "cute"
        check_example(
            "jagged_sum",
            (values, offsets),
            torch.full_like(values[:1], 16),
            fn_name="jagged_sum_kernel",
            block_sizes=[1, 8, 8] if cute else [8, 8],
            rtol=0,
            atol=0,
        )
        with self.assertRaisesRegex(AssertionError, "floating-point"):
            output_only(
                import_example("jagged_softmax").jagged_softmax_kernel,
                (values, offsets),
                block_sizes=[1, 8, 8, 8] if cute else [8, 8, 8],
            )

    @skipIfRefEager("checks the decomposition cache; runs no kernel")
    def test_core_silu_decomposition_does_not_outlive_its_patch(self):
        # A patched decomposition table left in fast_random_decomps()'s cache
        # changed the codegen of every later kernel in the process (the CuTe
        # flash_gated tests failed after the HSTU examples).
        silu = torch.ops.aten.silu.default
        inductor_silu = inductor_decomp.select_decomp_table()[silu]
        with _core_silu_decomposition():
            self.assertIs(inductor_decomp.select_decomp_table()[silu], core_silu)
        self.assertIs(inductor_decomp.select_decomp_table()[silu], inductor_silu)

    @xfailIfPallas("tensor-derived if-predicates not supported")
    @skipIfXPU("Jagged tensor operations not fully supported on XPU")
    def test_jagged_hstu_attn(self):
        batch_size = 4
        max_seq_len = 64
        heads = 8
        head_dim = 32

        # Generate random sequence lengths
        min_seq_len = max_seq_len // 2
        seq_lengths = torch.randint(
            min_seq_len,
            max_seq_len + 1,
            (batch_size,),
            dtype=torch.int32,
            device=DEVICE,
        )
        seq_offsets = torch.cat(
            [
                torch.tensor([0], dtype=torch.int32, device=DEVICE),
                torch.cumsum(seq_lengths, dim=0),
            ]
        )
        total_seq_len = int(seq_offsets[-1].item())

        # Create input tensors: [total_seq_len, heads, head_dim]
        q = torch.randn(
            (total_seq_len, heads, head_dim),
            dtype=torch.bfloat16,
            device=DEVICE,
        )
        k = torch.randn(
            (total_seq_len, heads, head_dim),
            dtype=torch.bfloat16,
            device=DEVICE,
        )
        v = torch.randn(
            (total_seq_len, heads, head_dim),
            dtype=torch.bfloat16,
            device=DEVICE,
        )

        # Make each sequence's first diagonal term exceed the tolerance.
        # Its first query can attend only to itself.
        starts = seq_offsets[:-1]
        q[starts, 0] = 8
        k[starts, 0] = 8
        v[starts, 0] = 1

        # The kernel expects: max_seq_len, alpha, q, k, v, seq_offsets
        alpha = 1.0 / v.size(2) ** 2
        args = (max_seq_len, alpha, q, k, v, seq_offsets)

        # Import and use the reference implementation
        mod = import_path(EXAMPLES_DIR / "jagged_hstu_attn.py")
        expected = mod.reference_jagged_hstu_kernel_pytorch(
            q, k, v, seq_offsets, None, max_seq_len
        )

        with _core_silu_decomposition():
            check_example(
                "jagged_hstu_attn",
                args,
                expected,
                fn_name="_helion_jagged_attention_kernel",
                block_sizes=[16, 16],
                atol=1e-2,
                rtol=1e-2,
            )

    @xfailIfPallas("tensor-derived if-predicates not supported")
    @skipIfXPU("Jagged tensor operations not fully supported on XPU")
    def test_jagged_hstu_attn_masks_sequence_tails(self):
        max_seq_len, heads, head_dim = 16, 1, 16
        total_seq_len = 5
        q = torch.zeros((32, heads, head_dim), dtype=torch.bfloat16, device=DEVICE)[
            :total_seq_len
        ]
        k = torch.zeros_like(q)
        v_storage = torch.full(
            (32, heads, head_dim),
            float("nan"),
            dtype=torch.bfloat16,
            device=DEVICE,
        )
        v = v_storage[:total_seq_len]
        v.fill_(1)
        seq_offsets = torch.tensor([0, 3, 5], dtype=torch.int64, device=DEVICE)
        # Zero scores must produce zero output even when storage beyond the
        # final sequence contains NaNs: masking scores after a load is too late.
        with _core_silu_decomposition():
            check_example(
                "jagged_hstu_attn",
                (max_seq_len, 1.0 / head_dim**2, q, k, v, seq_offsets),
                torch.zeros_like(v),
                fn_name="_helion_jagged_attention_kernel",
                block_sizes=[16, 16],
                atol=0,
                rtol=0,
            )

    @parametrize(
        "helion_precision,torch_precision,atol,rtol",
        [
            ("highest", "medium", 1.5, 5e-2),
            ("default", "medium", 1.5, 5e-2),
        ],
    )
    @onlyBackends(["pallas", "cute"])
    def test_jagged_hstu_attn_2(self, helion_precision, torch_precision, atol, rtol):
        torch.manual_seed(0)
        num_sequnces = 4
        heads = 4
        head_dim = 64
        max_seq_len = 128
        alpha = 1.23
        attn_scale = 4.56

        lengths = torch.randint(
            max_seq_len // 2,
            max_seq_len + 1,
            (num_sequnces,),
            dtype=torch.int32,
        )
        seq_offsets = torch.cat(
            [
                torch.zeros(1, dtype=torch.int32),
                torch.cumsum(lengths, dim=0).to(torch.int32),
            ]
        ).to(DEVICE)
        L = int(seq_offsets[-1].item())

        q = torch.randn(L, heads, head_dim, dtype=torch.float32, device=DEVICE)
        k = torch.randn(L, heads, head_dim, dtype=torch.float32, device=DEVICE)
        v = torch.randn(L, heads, head_dim, dtype=torch.float32, device=DEVICE)

        args = (max_seq_len, alpha, attn_scale, q, k, v, seq_offsets)

        with float32_matmul_precision(torch_precision):
            mod = import_path(EXAMPLES_DIR / "jagged_hstu_attn_2.py")
            expected = mod.reference_jagged_hstu_attention(*args)

            with (
                patch.object(
                    mod.jagged_hstu_attention.settings,
                    "dot_precision",
                    helion_precision,
                ),
                _core_silu_decomposition(),
            ):
                # Clear the cache to ensure the modified settings are used.
                mod.jagged_hstu_attention._bound_kernels.clear()

                check_example(
                    "jagged_hstu_attn_2",
                    args,
                    expected,
                    fn_name="jagged_hstu_attention",
                    block_sizes=[128, 128],
                    cos_sim=CosSimilarity(dim=-1, min_similarity=0.999),
                    atol=atol,
                    rtol=rtol,
                )

    def test_grouped_gemm_jagged(self):
        # Build small jagged grouped GEMM inputs
        torch.manual_seed(0)
        G = 3
        K, N = 64, 64
        dtype = torch.bfloat16
        group_A = [
            torch.randn(32 * (i + 1), K, device=DEVICE, dtype=dtype).contiguous()
            for i in range(G)
        ]
        B_shared = torch.randn(K, N, device=DEVICE, dtype=dtype).contiguous()

        # Pack A and offsets
        M_sizes = [int(a.size(0)) for a in group_A]
        starts = [0]
        for m in M_sizes:
            starts.append(starts[-1] + m)
        group_offsets = torch.tensor(starts, device=DEVICE, dtype=torch.int32)
        A_packed = torch.cat(group_A, dim=0).contiguous()

        # Reference result
        expected = torch.cat([a @ B_shared for a in group_A], dim=0)

        # Run kernel and check
        args = (A_packed, B_shared, group_offsets)
        check_example(
            "grouped_gemm",
            args,
            expected,
            fn_name="grouped_gemm_jagged",
        )

    @xfailIfPallasInterpret(
        "the partial last M tile makes emit_pipeline's writeback a dynamic-size "
        "DMA slice (pl.ds with a traced size) that JAX interpret mode cannot "
        "discharge"
    )
    def test_grouped_gemm_shared_weight(self):
        # The shared-weight formulation: one tile space over the packed rows,
        # with ragged groups whose packed total (100 rows) ends in a partial
        # tile.
        torch.manual_seed(0)
        K, N = 64, 64
        dtype = torch.bfloat16
        group_A = [
            torch.randn(rows, K, device=DEVICE, dtype=dtype).contiguous()
            for rows in (17, 50, 33)
        ]
        B_shared = torch.randn(K, N, device=DEVICE, dtype=dtype).contiguous()
        starts = [0]
        for a in group_A:
            starts.append(starts[-1] + int(a.size(0)))
        group_offsets = torch.tensor(starts, device=DEVICE, dtype=torch.int32)
        A_packed = torch.cat(group_A, dim=0).contiguous()
        expected = torch.cat([a @ B_shared for a in group_A], dim=0)
        check_example(
            "grouped_gemm",
            (A_packed, B_shared, group_offsets),
            expected,
            fn_name="grouped_gemm_shared_weight",
        )

    @xfailIfPallas("Pallas scatter: multiple indirect dims are not supported")
    def test_grouped_gemm_jagged_persistent(self):
        # Build small jagged grouped GEMM inputs
        torch.manual_seed(0)
        G = 3
        K, N = 64, 64
        dtype = torch.bfloat16
        group_A = [
            torch.randn(32 * (i + 1), K, device=DEVICE, dtype=dtype).contiguous()
            for i in range(G)
        ]
        B_shared = torch.randn(K, N, device=DEVICE, dtype=dtype).contiguous()

        # Pack A and offsets
        M_sizes = [int(a.size(0)) for a in group_A]
        starts = [0]
        for m in M_sizes:
            starts.append(starts[-1] + m)
        group_offsets = torch.tensor(starts, device=DEVICE, dtype=torch.int32)
        A_packed = torch.cat(group_A, dim=0).contiguous()

        # Reference result
        expected = torch.cat([a @ B_shared for a in group_A], dim=0)

        # Run kernel and check
        args = (
            A_packed,
            B_shared,
            group_offsets,
        )
        check_example(
            "grouped_gemm",
            args,
            expected,
            fn_name="grouped_gemm_jagged_persistent",
        )

    @onlyBackends(["triton"])
    @skipUnlessTensorDescriptor("TensorDescriptor support is required")
    def test_grouped_gemm_jagged_persistent_tensor_descriptor_uneven_groups(self):
        # Uneven and empty groups with tiles spanning group boundaries and
        # partial N tiles under device tensor descriptors with L2 swizzling.
        # The group of 160 rows has five row tiles: a full swizzle group of
        # four and a second one of the one that is left.
        torch.manual_seed(0)
        K, N = 64, 80
        sizes = [33, 0, 160, 31]
        dtype = torch.bfloat16
        group_A = [
            torch.randn(m, K, device=DEVICE, dtype=dtype).contiguous() for m in sizes
        ]
        B_shared = torch.randn(K, N, device=DEVICE, dtype=dtype).contiguous()
        starts = [0]
        for m in sizes:
            starts.append(starts[-1] + m)
        group_offsets = torch.tensor(starts, device=DEVICE, dtype=torch.int32)
        A_packed = torch.cat(group_A, dim=0).contiguous()
        expected = torch.cat([a @ B_shared for a in group_A], dim=0)

        mod = import_example("grouped_gemm")
        with patch.object(
            mod.grouped_gemm_jagged_persistent.settings, "static_shapes", True
        ):
            code = check_example(
                "grouped_gemm",
                (A_packed, B_shared, group_offsets),
                expected,
                fn_name="grouped_gemm_jagged_persistent",
                indexing="tensor_descriptor",
                block_sizes=[32, 32, 32],
                group_m=4,
            )
        if not self._in_ref_eager_mode:
            self.assertEqual(code.count(_compat.get_tensor_descriptor_fn_name()), 3)
            self.assertIn("out_desc.store(", code)

    @onlyBackends(["triton"])
    def test_grouped_gemm_jagged_persistent_round_robin(self):
        # An empty group, a group of one row, groups whose sizes are not
        # multiples of the row tile (the deal across groups then starts from
        # an inexact count of the earlier tiles), and a group of 564 32x32
        # tiles: more tiles than current GPUs have workers, with a partial
        # last round.
        torch.manual_seed(0)
        K, N = 64, 64
        dtype = torch.bfloat16
        mod = import_example("grouped_gemm")
        group_A = [
            torch.randn(rows, K, device=DEVICE, dtype=dtype)
            for rows in (33, 0, 64, 95, 1, 9001)
        ]
        group_B = [torch.randn(K, N, device=DEVICE, dtype=dtype)] * len(group_A)
        args = mod._pack_group_inputs(group_A, group_B)
        expected = torch.cat([a @ group_B[0] for a in group_A], dim=0)
        for block_sizes in ([32, 32, 32], [64, 128, 64]):
            check_example(
                "grouped_gemm",
                args,
                expected,
                fn_name="grouped_gemm_jagged_persistent_round_robin",
                block_sizes=block_sizes,
            )

        # The per-call wrapper's packing builds the same tensors, and the
        # TritonBench wrappers run this kernel on the Triton backend only:
        # TileIR, which this test also runs on, keeps
        # grouped_gemm_jagged_persistent there.
        for got, want in zip(
            mod._pack_group_inputs_per_call(group_A, group_B), args, strict=True
        ):
            self.assertEqual(got.dtype, want.dtype)
            torch.testing.assert_close(got, want, rtol=0, atol=0)
        self.assertIs(
            mod._tritonbench_persistent_kernel(),
            mod.grouped_gemm_jagged_persistent_round_robin
            if _get_backend() == "triton"
            else mod.grouped_gemm_jagged_persistent,
        )

        # The per-call closure packs in every call, the pack-once closure
        # once, when it is built (a stub stands in for the kernel).
        packs = []

        def counted(packer):
            def pack(*packer_args):
                packs.append(packer.__name__)
                return packer(*packer_args)

            return pack

        with (
            patch.object(mod, "_pack_group_inputs", counted(mod._pack_group_inputs)),
            patch.object(
                mod,
                "_pack_group_inputs_per_call",
                counted(mod._pack_group_inputs_per_call),
            ),
            patch.object(
                mod, "_tritonbench_persistent_kernel", return_value=lambda *a: a[0]
            ),
        ):
            per_call = mod.grouped_gemm_jagged_persistent_tritonbench(
                None, group_A, group_B
            )
            self.assertEqual(packs, [])
            per_call()
            per_call()
            self.assertEqual(packs, ["_pack_group_inputs_per_call"] * 2)
            packs.clear()
            pack_once = mod.grouped_gemm_jagged_persistent_preprocessed_tritonbench(
                None, group_A, group_B
            )
            self.assertEqual(packs, ["_pack_group_inputs"])
            pack_once()
            pack_once()
            self.assertEqual(packs, ["_pack_group_inputs"])

    def test_grouped_gemm_jagged_moe(self):
        # One weight matrix per group. Uneven groups: an empty one, and ones
        # that start and end inside a row tile.
        torch.manual_seed(0)
        K, N = 64, 64
        sizes = [33, 0, 64, 31]
        dtype = torch.bfloat16
        A_packed = torch.randn(sum(sizes), K, device=DEVICE, dtype=dtype)
        B = torch.randn(len(sizes), K, N, device=DEVICE, dtype=dtype)
        starts = [0]
        for m in sizes:
            starts.append(starts[-1] + m)
        group_offsets = torch.tensor(starts, device=DEVICE, dtype=torch.int32)

        expected = torch.cat(
            [
                A_packed[s:e] @ B[g]
                for g, (s, e) in enumerate(itertools.pairwise(starts))
            ]
        )

        check_example(
            "grouped_gemm",
            (A_packed, B, group_offsets),
            expected,
            fn_name="grouped_gemm_jagged_moe",
        )

    def test_geglu(self):
        args = (
            torch.randn([256, 256], device=DEVICE, dtype=torch.bfloat16),
            torch.randn([256, 256], device=DEVICE, dtype=torch.bfloat16),
        )
        check_example(
            "geglu",
            args,
            torch.nn.functional.gelu(args[0], approximate="tanh") * args[1],
            fn_name="_geglu",
            block_sizes=[1024],
            num_warps=4,
            num_stages=3,
        )

    def test_geglu_bwd(self):
        x1, x2 = [
            torch.randn(1024, device=DEVICE, dtype=torch.bfloat16, requires_grad=True)
            for _ in range(2)
        ]

        out = torch.nn.functional.gelu(x1, approximate="tanh") * x2
        grad_out = torch.randn_like(out)
        out.backward(grad_out)

        args = (grad_out, x1, x2)

        check_example(
            "geglu",
            args,
            (x1.grad, x2.grad),
            fn_name="geglu_bwd",
            block_sizes=[16],
            num_warps=4,
            num_stages=3,
        )

    def test_swiglu(self):
        args = (
            torch.randn([256, 256], device=DEVICE, dtype=torch.bfloat16),
            torch.randn([256, 256], device=DEVICE, dtype=torch.bfloat16),
        )
        check_example(
            "swiglu",
            args,
            torch.nn.functional.silu(args[0]) * args[1],
            fn_name="_swiglu_fwd",
            block_sizes=[1024],
            num_warps=4,
            num_stages=3,
        )

    def test_jsd(self):
        args = (
            torch.randn([1024, 4096], device=DEVICE, dtype=torch.float32).log_softmax(
                dim=-1
            ),
            torch.randn([1024, 4096], device=DEVICE, dtype=torch.float32).log_softmax(
                dim=-1
            ),
            None,
        )

        # Import and use the reference implementation
        mod = import_path(EXAMPLES_DIR / "jsd.py")
        expected = mod.TorchJSDBaseline()
        check_example(
            "jsd",
            args,
            (expected(*args), None),
            fn_name="jsd_forward",
            emit_code=False,
            block_sizes=[1, 4096],
            num_warps=4,
            num_stages=3,
        )

    def test_kl_div(self):
        args = (
            torch.randn([1024, 4096], device=DEVICE, dtype=torch.float32).log_softmax(
                dim=-1
            ),
            torch.randn([1024, 4096], device=DEVICE, dtype=torch.float32).softmax(
                dim=-1
            ),
        )
        torch_kl_div = torch.nn.KLDivLoss(reduction="batchmean", log_target=False).to(
            device=DEVICE
        )
        check_example(
            "kl_div",
            args,
            torch_kl_div(*args),
            fn_name="kl_div_forward",
            emit_code=False,
            block_sizes=[1, 4096],
            num_warps=4,
            num_stages=3,
        )

    def _check_gather_gemv(self, dtype: torch.dtype, atol=0.1, rtol=0.01):
        args = (
            torch.randn([4, 512, 512], device=DEVICE, dtype=dtype),
            torch.randint(0, 4, [2], device=DEVICE, dtype=torch.int32),
            torch.randn([512], device=DEVICE, dtype=dtype),
        )

        def expected(w, idx, x):
            return w[idx].to(x.dtype) @ x

        check_example(
            "gather_gemv",
            args,
            expected(*args),
            fn_name="gather_gemv",
            emit_code=False,
            block_sizes=[16, 16],
            num_warps=8,
            num_stages=1,
            atol=atol,
            rtol=rtol,
        )

    # Pallas f32 succeeds under CPU emulation but fails on TPU.
    @skipIfPallas("Pallas int32 gather coverage uses test_gather_gemv_half")
    @skipIfXPU("Timeout on XPU")
    def test_gather_gemv(self):
        self._check_gather_gemv(torch.float32)

    @skipIfXPU("Timeout on XPU")
    @xfailIfPallasInterpret("jax interpret-mode discharge bug on fp16 pipeline buffers")
    def test_gather_gemv_half(self):
        self._check_gather_gemv(HALF_DTYPE, atol=0.2, rtol=0.2)

    # On Pallas ``gather_gemv`` is the kernel that converts the whole table
    # before its loop, as it did for every backend: the interpreter then
    # stops where test_gather_gemv_half does.
    @skipIfXPU("Timeout on XPU")
    @xfailIfPallasInterpret("jax interpret-mode discharge bug on fp16 pipeline buffers")
    def test_gather_gemv_int8(self):
        """The tritonbench operator's input format: one-byte weights, which
        the kernel converts to the vector's dtype tile by tile, the backend's
        long indices and a bfloat16 vector.  The binding that the weights make
        also serves a lazily negated view of them, which is resolved before
        the kernel reads the weights' storage, and other weights; the view
        makes a binding as well."""
        idx = torch.randint(0, 4, [2], device=DEVICE, dtype=LONG_INT_TYPE)
        x = torch.randn([512], device=DEVICE, dtype=torch.bfloat16)
        host_idx, host_x = idx.cpu().long(), x.cpu()

        def check(weights: torch.Tensor, host_weights: torch.Tensor) -> None:
            # The reference accumulates in float64, which not every device
            # has (the TPU): it is computed on the host.
            expected = (
                (host_weights[host_idx].double() @ host_x.double())
                .to(torch.bfloat16)
                .to(DEVICE)
            )
            check_example(
                "gather_gemv",
                (weights, idx, x),
                expected,
                fn_name="gather_gemv",
                emit_code=False,
                block_sizes=[16, 16],
                num_warps=8,
                num_stages=1,
                atol=1.0,
                rtol=0.02,
            )

        weights = torch.randint(
            -128, 128, [4, 512, 512], device=DEVICE, dtype=torch.int8
        )
        others = torch.randint(
            -128, 128, [4, 512, 512], device=DEVICE, dtype=torch.int8
        )
        check(weights, weights.cpu())

        # A lazy negation is the device's to materialize, by the conversion to
        # another dtype (the kernel that converts the table) or by
        # ``resolve_neg()`` (the kernel that reads the bytes).  (The negation
        # of an int8 -128 is -128.)
        lazy = torch._neg_view(torch.tensor([7, -128], device=DEVICE, dtype=torch.int8))
        converted = lazy.to(torch.bfloat16).cpu().tolist()
        resolved = lazy.resolve_neg().cpu().tolist()
        observed = (
            "of a lazily negated int8 [7, -128], the conversion to bfloat16 "
            f"gives {converted} and resolve_neg() gives {resolved}"
        )
        negated = (converted == [-7.0, -128.0], resolved == [-7, -128])
        if not any(negated):
            # Neither gives the negated values.  On the native Pallas TPU,
            # with exactly the stored values from both, the test checks the
            # other weights and ends as an expected failure, without a call
            # with the view; anything else fails here with the two outputs.
            self.assertTrue(
                _get_backend() == "pallas"
                and not is_pallas_interpret()
                and (converted, resolved) == ([7.0, -128.0], [7, -128]),
                f"the device materializes no lazy negation: {observed}",
            )
            check(others, others.cpu())
            pytest.xfail(f"the device returns the stored values: {observed}")
        if not all(negated):
            # The calls below say whether the kernel gets by with the one.
            warnings.warn(
                f"one operation alone materializes a lazy negation: {observed}",
                stacklevel=1,
            )

        with self.subTest(call="the view on the binding of the weights"):
            check(torch._neg_view(weights), -weights.cpu())
        # Other values in a tensor of the same class: a warm binding reads the
        # weights of the call at hand.
        with self.subTest(call="other weights"):
            check(others, others.cpu())
        import_example("gather_gemv").gather_gemv.reset()
        with self.subTest(call="the view on a binding of its own"):
            check(torch._neg_view(weights), -weights.cpu())

    @xfailIfPallas("int4 unpacking not supported on pallas")
    def test_int4_gemm(self):
        self._check_int4_gemm(automatic=False)

    @unittest.skipUnless(_get_backend() == "cute", "CuTe automatic-policy coverage")
    def test_int4_gemm_cute_automatic_policy(self):
        self._check_int4_gemm(automatic=True)

    def _check_int4_gemm(self, *, automatic: bool):
        # Matrix dimensions
        M, K, N = 256, 512, 256

        # Create bfloat16 matrix A
        A = torch.randn(M, K, dtype=torch.bfloat16, device=DEVICE)

        # Create packed int4 matrix B
        # Generate random int4 values in range [-8, 7]
        B_unpacked = torch.randint(-8, 8, (K, N), dtype=torch.int8, device=DEVICE)

        # Pack two int4 values per int8
        B_reshaped = B_unpacked.reshape(K // 2, 2, N).permute(1, 0, 2)
        B_packed = ((B_reshaped[0] & 0xF) | (B_reshaped[1] << 4)).to(torch.int8)

        # Convert unpacked to bfloat16 for expected result
        B_unpacked_bf16 = B_unpacked.to(torch.bfloat16)
        expected = torch.matmul(A, B_unpacked_bf16)

        args = (A, B_packed)

        mod = import_path(EXAMPLES_DIR / "int4_gemm.py")
        kernel = mod.matmul_bf16_int4
        if _get_backend() == "cute":
            settings: dict[str, typing.Any] = (
                {} if automatic else {"cute_materialize_transformed_operands": False}
            )
            kernel = helion.kernel(
                kernel.fn, backend="cute", static_shapes=False, **settings
            )
        config: dict[str, typing.Any] = (
            {}
            if automatic
            else {"block_sizes": [64, 64, 32], "num_warps": 4, "num_stages": 3}
        )
        with patch.object(mod, "matmul_bf16_int4", kernel):
            check_example(
                "int4_gemm",
                args,
                expected,
                fn_name="matmul_bf16_int4",
                rtol=2e-1,
                atol=1.0,
                **config,
            )

    @skipIfNotTriton("int4_gemm's kernels are written for the Triton backend")
    def test_int4_gemm_triton(self):
        mod = import_path(EXAMPLES_DIR / "int4_gemm.py")
        K, N = 1024, 256
        A = torch.randn(64, K, dtype=torch.bfloat16, device=DEVICE)
        B_unpacked = torch.randint(-8, 8, (K, N), dtype=torch.int8, device=DEVICE)
        B_halves = mod.pack_int4_halves(B_unpacked)
        W = B_unpacked.to(torch.bfloat16)
        configs = {
            "matmul_bf16_int4_halves_split_k": {
                "block_sizes": [16, 64, 64],
                "num_warps": 4,
                "num_stages": 2,
            },
            "sum_partials": {"block_sizes": [16, 64], "num_warps": 4},
            "matmul_bf16": {"block_sizes": [32, 64, 64], "num_warps": 4},
        }
        # unpack_int4_halves keeps the fixed config it ships with.
        with contextlib.ExitStack() as stack:
            for name, config in configs.items():
                kernel = helion.kernel(
                    getattr(mod, name).fn,
                    static_shapes=True,
                    config=helion.Config(**config),
                )
                stack.enter_context(patch.object(mod, name, kernel))
            stack.enter_context(patch.object(mod, "UNPACK_ONCE_MIN_M", 64))
            torch.testing.assert_close(
                mod.unpack_int4_halves(B_halves).view(K, N), W, rtol=0, atol=0
            )
            # 1 and 32 rows run the split-K kernel in two chunks of K (both
            # leave only a few output tiles), 64 (the patched threshold) the
            # unpack-once GEMM.
            programs = helion.runtime.get_num_sm(A.device)
            for m in (1, 32, 64):
                with self.subTest(m=m):
                    if m < 64:
                        self.assertEqual(mod.split_k_chunks(m, N, K // 2, programs), 2)
                    torch.testing.assert_close(
                        mod.int4_gemm(A[:m], B_halves).float(),
                        A[:m].float() @ W.float(),
                        rtol=1e-2,
                        atol=1e-2,
                    )
        # The split follows the device's program count: one row by 7168
        # columns is 112 output tiles, which 132 programs (H100) split in 2
        # chunks of K and 256 (MI350) in 4.
        self.assertEqual(mod.split_k_chunks(1, 7168, 4096, 132), 2)
        self.assertEqual(mod.split_k_chunks(1, 7168, 4096, 256), 4)

    @onlyBackends(["cute"])
    @onlyOn(["cuda", "xpu"])
    @skipIfCudaCapabilityLessThan(
        (10, 0), reason="NVFP4 conversion instructions require Blackwell"
    )
    @skipIfRefEager("inline asm codegen is not available in ref eager mode")
    def test_nvfp4_gemm(self):
        mod = import_path(EXAMPLES_DIR / "nvfp4_gemm.py")

        M, K, N = 64, 128, 64

        A = torch.randn(M, K, dtype=torch.bfloat16, device=DEVICE)
        W = torch.randn(K, N, dtype=torch.bfloat16, device=DEVICE)

        W_quantized = mod.quantize_fp4_e2m1(W)
        W_packed = mod.pack_fp4(W_quantized).view(torch.float4_e2m1fn_x2)
        weight_scale = mod.make_fp8_scales((N, K // 16), DEVICE)

        result = mod.nvfp4_w4a16_matmul(A, W_packed, weight_scale)
        expected = mod.reference_nvfp4_w4a16_matmul(A, W_packed, weight_scale)
        torch.testing.assert_close(
            result,
            expected,
            atol=1.0,
            rtol=2e-1,
        )
        A_quantized = mod.quantize_fp4_e2m1(A)
        A_packed = mod.pack_fp4_last_dim(A_quantized).view(torch.float4_e2m1fn_x2)
        act_scale = mod.make_fp8_scales((M, K // 16), DEVICE)

        result = mod.nvfp4_w4a4_matmul(A_packed, W_packed, act_scale, weight_scale)
        expected = mod.reference_nvfp4_w4a4_matmul(
            A_packed, W_packed, act_scale, weight_scale
        )
        torch.testing.assert_close(
            result,
            expected,
            atol=1.0,
            rtol=2e-1,
        )
        M, K, N = 128, 256, 256
        A_packed = mod.make_random_fp4((M, K), DEVICE)
        B_packed = mod.make_random_fp4((N, K), DEVICE)
        B_packed_t = B_packed.T
        scale_a = mod.make_fp8_scales((M, K // 16), DEVICE)
        scale_b = mod.make_fp8_scales((N, K // 16), DEVICE)

        result = mod.nvfp4_scaled_matmul(A_packed, B_packed_t, scale_a, scale_b)
        expected = mod.reference_nvfp4_scaled_matmul(
            A_packed,
            B_packed_t,
            scale_a,
            scale_b,
        )
        torch.testing.assert_close(
            result,
            expected,
            atol=1.0,
            rtol=2e-1,
        )

    @onlyBackends(["cute", "triton"])
    @skipIfNotCUDA()
    @skipIfCudaCapabilityLessThan(
        (10, 0), reason="NVFP4 conversion instructions require Blackwell"
    )
    @skipIfRefEager("inline asm codegen is not available in ref eager mode")
    def test_nvfp4_gemv(self):
        mod = import_path(EXAMPLES_DIR / "nvfp4_gemv.py")

        M, K_bytes = 64, 128
        weight = torch.randint(0, 256, (M, K_bytes), dtype=torch.uint8, device=DEVICE)
        weight_scale = mod.make_fp8_scales((M, K_bytes // 8), DEVICE)

        x_bf16 = torch.randn(K_bytes * 2, dtype=torch.bfloat16, device=DEVICE)
        bf16_result = mod.nvfp4_gemv_bf16in(weight, x_bf16, weight_scale)
        bf16_expected = mod.reference_nvfp4_gemv_bf16in(weight, x_bf16, weight_scale)
        torch.testing.assert_close(
            bf16_result,
            bf16_expected,
            atol=4.0,
            rtol=2e-1,
        )

        x_packed = torch.randint(0, 256, (K_bytes,), dtype=torch.uint8, device=DEVICE)
        x_scale = mod.make_fp8_scales((K_bytes // 8,), DEVICE)
        fp4_result = mod.nvfp4_gemv_fp4in(weight, x_packed, weight_scale, x_scale)
        fp4_expected = mod.reference_nvfp4_gemv_fp4in(
            weight, x_packed, weight_scale, x_scale
        )
        torch.testing.assert_close(
            fp4_result,
            fp4_expected,
            atol=4.0,
            rtol=2e-1,
        )

        with self.assertRaisesRegex(ValueError, "x_bf16 must contain"):
            mod.nvfp4_gemv_bf16in(weight, x_bf16[:-16], weight_scale)
        with self.assertRaisesRegex(ValueError, "x_packed must contain"):
            mod.nvfp4_gemv_fp4in(weight, x_packed[:-8], weight_scale, x_scale)

        noncontiguous_weight = torch.randint(
            0,
            256,
            (M, K_bytes + 8),
            dtype=torch.uint8,
            device=DEVICE,
        )[:, :K_bytes]
        self.assertFalse(noncontiguous_weight.is_contiguous())
        with self.assertRaisesRegex(ValueError, "weight_packed must be contiguous"):
            mod.nvfp4_gemv_bf16in(noncontiguous_weight, x_bf16, weight_scale)

        bad_k_weight = torch.randint(
            0,
            256,
            (M, K_bytes - 1),
            dtype=torch.uint8,
            device=DEVICE,
        )
        with self.assertRaisesRegex(ValueError, "K bytes must be divisible by 8"):
            mod.nvfp4_gemv_bf16in(bad_k_weight, x_bf16[:-2], weight_scale)

    @xfailIfPallas("JAX tracer error")
    @skipIfFn(
        lambda: _get_backend() == "cute" and in_ref_eager_mode(),
        "hl.jagged_tile does not support ref mode yet",
    )
    def test_jagged_sum(self):
        if _get_backend() == "cute":
            self._check_cute_jagged_sum()
            return
        num_rows, max_cols = 128, 64
        M = 13  # number of features: a second feature tile, cut short
        lengths = torch.randint(1, max_cols + 1, (num_rows,), device=DEVICE)
        # Rows without elements: the kernel stores their zeros itself.
        lengths[::7] = 0
        x_offsets = torch.cat(
            [
                torch.zeros(1, dtype=torch.long, device=DEVICE),
                torch.cumsum(lengths, dim=0),
            ]
        )
        nnz = int(x_offsets[-1])
        x_data = torch.randn(nnz, M, dtype=torch.float32, device=DEVICE)
        args = (x_data, x_offsets)

        # Import and use the reference implementation
        mod = import_path(EXAMPLES_DIR / "jagged_sum.py")
        expected = mod.reference_jagged_sum_kernel_pytorch(x_data, x_offsets)

        check_example(
            "jagged_sum",
            args,
            expected,
            fn_name="jagged_sum_kernel",
            block_sizes=[16, 8],
            rows_per_tile=4,
        )

    def _check_cute_jagged_sum(self):
        # On CuTe, jagged_sum_kernel is the example's rows-only kernel
        # (_jagged_sum_kernel_cute), checked with its own inputs and config.
        num_rows, max_cols = 128, 64
        M = 8  # number of features
        lengths = torch.randint(1, max_cols + 1, (num_rows,), device=DEVICE)
        x_offsets = torch.cat(
            [
                torch.zeros(1, dtype=torch.long, device=DEVICE),
                torch.cumsum(lengths, dim=0),
            ]
        )
        nnz = int(x_offsets[-1])
        x_data = torch.randn(nnz, M, dtype=torch.float32, device=DEVICE)
        args = (x_data, x_offsets)

        # Import and use the reference implementation
        mod = import_path(EXAMPLES_DIR / "jagged_sum.py")
        expected = mod.reference_jagged_sum_kernel_pytorch(x_data, x_offsets)

        check_example(
            "jagged_sum",
            args,
            expected,
            fn_name="jagged_sum_kernel",
            block_sizes=[16, 8, 16],
        )

    @onlyBackends(["cute", "triton"])
    @skipIfFn(
        lambda: _get_backend() == "cute" and in_ref_eager_mode(),
        "hl.jagged_tile does not support ref mode yet",
    )
    def test_jagged_half_subtotals_cancel_without_overflow(self):
        # Each sequence tile overflows fp16. The complete row sums to zero.
        values = torch.full((16, 8), 16384, device=DEVICE, dtype=torch.float16)
        values[8:] = -16384
        offsets = torch.tensor([0, 16], device=DEVICE)
        counts = torch.tensor([8], device=DEVICE, dtype=torch.int32)
        blocks = [1, 8, 8] if _get_backend() == "cute" else [8, 8]
        for name, args in (
            ("jagged_sum", (values, offsets)),
            ("jagged_mean", (values, offsets, counts, 8)),
        ):
            check_example(
                name,
                args,
                torch.zeros_like(values[:1]),
                fn_name=f"{name}_kernel",
                block_sizes=blocks,
                rtol=0,
                atol=0,
            )

    # Checks the tiled kernels' own accumulator dtypes, which every backend but
    # CuTe (it runs the rows-only kernels) inherits; float64 and int64 values
    # are out of the other backends' way.
    @onlyBackends(["triton"])
    def test_jagged_sum_and_mean_keep_wide_dtypes(self):
        lengths = torch.tensor([3, 0, 1, 9, 256], device=DEVICE)
        x_offsets = torch.cat(
            [
                torch.zeros(1, dtype=torch.long, device=DEVICE),
                torch.cumsum(lengths, dim=0),
            ]
        )
        nnz = int(x_offsets[-1])
        sum_mod = import_path(EXAMPLES_DIR / "jagged_sum.py")
        mean_mod = import_path(EXAMPLES_DIR / "jagged_mean.py")
        # float64 values add up in float64 ...
        x64 = torch.randn(nnz, 8, dtype=torch.float64, device=DEVICE)
        result = output_only(
            sum_mod.jagged_sum_kernel, (x64, x_offsets), block_sizes=[16, 8]
        )
        expected = sum_mod.reference_jagged_sum_kernel_pytorch(x64, x_offsets)
        torch.testing.assert_close(result, expected, atol=1e-12, rtol=1e-12)
        counts = torch.tensor([8, 3, 8, 5, 8], dtype=torch.int32, device=DEVICE)
        result = output_only(
            mean_mod.jagged_mean_kernel,
            (x64, x_offsets, counts, 8),
            block_sizes=[16, 8],
        )
        expected = mean_mod.reference_jagged_mean_kernel_pytorch(
            x64, x_offsets, counts, 8
        )
        torch.testing.assert_close(result, expected, atol=1e-12, rtol=1e-12)
        # ... integers exactly (float32 would round 2**24 + 1) ...
        x_int = torch.full((nnz, 8), 2**24 + 1, dtype=torch.int64, device=DEVICE)
        result = output_only(
            sum_mod.jagged_sum_kernel, (x_int, x_offsets), block_sizes=[16, 8]
        )
        expected = sum_mod.reference_jagged_sum_kernel_pytorch(x_int, x_offsets)
        torch.testing.assert_close(result, expected, atol=0, rtol=0)
        # ... and the mean, like torch.mean, takes no integers.
        x_int8 = torch.ones((nnz, 8), dtype=torch.int8, device=DEVICE)
        with self.assertRaisesRegex(AssertionError, "floating-point"):
            output_only(
                mean_mod.jagged_mean_kernel,
                (x_int8, x_offsets, counts, 8),
                block_sizes=[16, 8],
            )

    @skipIfXPU("Timeout on XPU")
    def test_fused_linear_jsd(self):
        args, expected = self._fused_linear_jsd_case()
        check_example(
            "fused_linear_jsd",
            args,
            expected,
            fn_name="fused_linear_jsd_kernel",
            block_sizes=[64],
        )

    @skipIfXPU("Timeout on XPU")
    # Pallas has no reduction_loops: it would rerun the persistent config.
    @onlyBackends(["triton", "cute"])
    def test_fused_linear_jsd_rolled(self):
        """Both softmaxes rolled: reduction_loops=[64] splits the max, sum and
        consumer passes over each 256-wide row into sweeps of 64 columns."""
        args, expected = self._fused_linear_jsd_case()
        check_example(
            "fused_linear_jsd",
            args,
            expected,
            fn_name="fused_linear_jsd_kernel",
            emit_code=False,
            block_sizes=[64],
            reduction_loops=[64],
        )

    @staticmethod
    def _fused_linear_jsd_case() -> tuple[
        tuple[float, int, float, torch.Tensor, torch.Tensor], torch.Tensor
    ]:
        """fused_linear_jsd_kernel's arguments for 64 rows of 256 logits, and
        the loss of the PyTorch reference."""
        beta = 0.5
        ignore_index = -100
        temperature = 1.0
        m, n, k = 64, 128, 256

        student_input = torch.randn([m, n], device=DEVICE, dtype=torch.float32)
        teacher_input = torch.randn([m, n], device=DEVICE, dtype=torch.float32)
        student_weight = torch.randn([k, n], device=DEVICE, dtype=torch.float32)
        teacher_weight = torch.randn([k, n], device=DEVICE, dtype=torch.float32)
        student_logits = student_input @ student_weight.T
        teacher_logits = teacher_input @ teacher_weight.T

        args = (
            beta,
            ignore_index,
            temperature,
            student_logits,
            teacher_logits,
        )

        # Import and use the reference implementation
        mod = import_path(EXAMPLES_DIR / "fused_linear_jsd.py")
        # fused_linear_jsd_pytorch signature:
        # (beta, ignore_index, temperature, student_weight, teacher_weight, student_input, teacher_input)
        expected = mod.fused_linear_jsd_pytorch(
            beta,
            ignore_index,
            temperature,
            student_weight,
            teacher_weight,
            student_input,
            teacher_input,
        )
        return args, expected

    def test_fused_linear_jsd_flushed_probabilities(self):
        """Rows whose softmax probabilities are fp32 subnormals.

        fast_math's approximate exp and division flush them to zero; the JSD
        kernels clamp the mixture before its log, otherwise the loss and the
        gradient are p * (log p - log 0) = NaN.  student == teacher, so the
        JSD and the gradient are zero.
        """
        beta = 0.5
        ignore_index = -100
        temperature = 1.0
        student_logits = torch.full([16, 1024], -100.0, device=DEVICE)
        student_logits[:, 0] = 0.0
        teacher_logits = student_logits.clone()
        args = (beta, ignore_index, temperature, student_logits, teacher_logits)

        # One row per CTA covers the subnormal regression without the slow
        # fbtriton lowering of sixteen 1024-element rows in a single CTA.
        check_example(
            "fused_linear_jsd",
            args,
            torch.zeros((), device=DEVICE),
            fn_name="fused_linear_jsd_kernel",
            emit_code=False,
            block_sizes=[1],
            atol=1e-6,
            rtol=0,
        )
        # Every row's max is 0, its sum of exp is 1 (log sum 0), and the loss
        # and both KL terms are 0.
        zeros = torch.zeros(16, device=DEVICE)
        check_example(
            "fused_linear_jsd",
            (beta, temperature, student_logits, teacher_logits),
            (zeros,) * 7,
            fn_name="jsd_loss_kernel",
            emit_code=False,
            block_sizes=[1, 256],
            atol=1e-6,
            rtol=0,
        )
        check_example(
            "fused_linear_jsd",
            (1 - beta, beta, temperature, student_logits, teacher_logits)
            + (zeros,) * 5,
            torch.zeros_like(student_logits),
            fn_name="jsd_grad_kernel",
            emit_code=False,
            block_sizes=[1, 256],
            atol=1e-6,
            rtol=0,
        )

    def test_fused_linear_jsd_fwd(self):
        """Exercise both autograd functions: FusedLinearJSDFunction, which
        takes the gradients in its chunked forward, and LinearJSDFunction,
        which computes the loss only and the gradients in its backward.

        This is the user-facing API; the existing `test_fused_linear_jsd`
        only covers the simpler `fused_linear_jsd_kernel` JSD-only path.
        The default budget makes this shape a single chunk; four chunks of
        32 rows of fp32 [chunk, k] logits exercise the multi-chunk loop.
        Both heads' inputs and weights require gradients.
        """
        self._check_fused_linear_jsd_fwd(
            m=128,
            n=512,
            k=1024,
            chunk_rows=32,
            train_teacher=True,
            check_linear_jsd_fwd=True,
        )

    def test_fused_linear_jsd_fwd_ragged_chunks(self):
        """Chunking whose last chunk is shorter (49 rows in chunks of 25 and
        24): the forward writes grad_input row slices and the weight
        gradient without zero fills, so every row must be covered exactly
        once and the first chunk must initialize the accumulators.  The
        teacher is frozen, so only the student's gradients are taken.
        linear_jsd_fwd does not chunk, test_fused_linear_jsd_fwd covers it.
        """
        self._check_fused_linear_jsd_fwd(
            m=49,
            n=256,
            k=512,
            chunk_rows=32,
            train_teacher=False,
            check_linear_jsd_fwd=False,
        )

    def test_fused_linear_jsd_fwd_bf16(self):
        """bf16 heads, every gradient: linear_jsd_fwd casts the logits
        gradient to bf16 for the GEMMs, as autograd of the reference does,
        and matches it in bf16.  fused_linear_jsd_fwd takes no bf16 head's
        input gradient (test_fused_linear_jsd_fwd_half_input_gradients).
        """
        self._check_fused_linear_jsd_fwd(
            m=48,
            n=256,
            k=512,
            chunk_rows=24,
            train_teacher=True,
            check_linear_jsd_fwd=True,
            dtype=torch.bfloat16,
            check_fused_linear_jsd_fwd=False,
        )

    @skipIfPallasTpu("float16 is not supported on TPU")
    def test_fused_linear_jsd_fwd_half_input_gradients(self):
        """fp16 heads whose input gradient of the per-row loss sum is 2.7
        times fp16's largest value per row, where eager's, of the mean over
        16 rows, fits.  FusedLinearJSDFunction's forward takes the gradient
        of that sum (it cannot know grad_output) with an fp32 input-gradient
        GEMM, which refuses an fp16 or bf16 weight.  LinearJSDFunction scales
        the logits gradient by grad_output / batch before the cast, as
        autograd of the reference does, and gives the reference's finite
        gradients.
        """
        m = k = 16
        temperature = 1 / 32
        mod = import_path(EXAMPLES_DIR / "fused_linear_jsd.py")
        self._pin_jsd_kernels(mod, chunk_rows=8, k=k)

        def operand(column_1: torch.Tensor | float) -> torch.Tensor:
            """An fp16 input or weight (both [16, 2]): column 1 as given,
            column 0 zero."""
            t = torch.zeros([m, 2], device=DEVICE, dtype=torch.float16)
            t[:, 1] = column_1
            return t

        # Hidden size 2.  Column 1 makes the logits: the student prefers the
        # last classes, the teacher the first.  Column 0 of the weights, which
        # the inputs leave at zero, is set below to +-32768 with the sign of
        # the head's logits gradient for each class, so column 0 of a row's
        # input gradient is 32768 times the L1 norm of its logits gradient.
        preference = torch.linspace(-1 / 16, 1 / 16, k, device=DEVICE)
        tensors = [operand(1), operand(preference), operand(1), operand(-preference)]

        def loss_and_grads(
            fn: typing.Callable[..., torch.Tensor], tensors: list[torch.Tensor]
        ) -> tuple[torch.Tensor, ...]:
            leaves = [t.clone().requires_grad_(True) for t in tensors]
            x, w, tx, tw = leaves
            loss = fn(0.5, -100, temperature, w, tw, x, tx)
            return loss.detach(), *torch.autograd.grad(loss, leaves)

        # The weights' gradients (column 1: the mean over rows of the logits
        # gradient) give each class's sign.
        grads = loss_and_grads(mod.fused_linear_jsd_pytorch, tensors)
        for weight, grad in zip(tensors[1::2], grads[2::2], strict=True):
            weight[:, 0] = torch.where(grad[:, 1] >= 0, 32768.0, -32768.0)
        expected = loss_and_grads(mod.fused_linear_jsd_pytorch, tensors)
        result = loss_and_grads(mod.linear_jsd_fwd, tensors)
        for grad, expected_grad in zip(result, expected, strict=True):
            self.assertTrue(expected_grad.isfinite().all().item())
            torch.testing.assert_close(grad, expected_grad, atol=1e-2, rtol=1e-2)
        for dtype in (torch.float16, torch.bfloat16):
            with self.assertRaisesRegex(RuntimeError, "same dtype"):
                loss_and_grads(mod.fused_linear_jsd_fwd, [t.to(dtype) for t in tensors])

    @onlyOn(["cuda", "rocm", "xpu"])
    def test_fused_linear_jsd_fwd_autocast(self):
        """Mixed precision: fp32 weights, bf16 activations, the forward under
        bf16 autocast and the backward outside it.  LinearJSDFunction's
        backward runs its GEMMs in the logits' bf16, as autograd of the
        reference does, and keeps no operand of the frozen teacher's GEMM,
        whose input here is an inference tensor (which cannot be saved).
        Neither backward is differentiable again: asking for a second
        derivative raises instead of returning a partial one.
        """
        m, n, k = 48, 256, 512
        beta = 0.25
        ignore_index = -100
        temperature = float(n) ** 0.5
        mod = import_path(EXAMPLES_DIR / "fused_linear_jsd.py")
        self._pin_jsd_kernels(mod, chunk_rows=24, k=k)
        student_input = torch.randn([m, n], device=DEVICE, dtype=torch.bfloat16)
        student_weight = torch.randn([k, n], device=DEVICE)
        teacher_weight = torch.randn([k, n], device=DEVICE)
        with torch.inference_mode():
            teacher_input = torch.randn([m, n], device=DEVICE, dtype=torch.bfloat16)

        def loss_and_grads(
            fn: typing.Callable[..., torch.Tensor],
        ) -> tuple[torch.Tensor, ...]:
            x = student_input.clone().requires_grad_(True)
            w = student_weight.clone().requires_grad_(True)
            with torch.enable_grad():
                with torch.autocast(DEVICE.type, dtype=torch.bfloat16):
                    loss = fn(
                        beta,
                        ignore_index,
                        temperature,
                        w,
                        teacher_weight,
                        x,
                        teacher_input,
                    )
                return loss.detach(), *torch.autograd.grad(loss, (x, w))

        expected = loss_and_grads(mod.fused_linear_jsd_pytorch)
        for fn in (mod.fused_linear_jsd_fwd, mod.linear_jsd_fwd):
            result = loss_and_grads(fn)
            torch.testing.assert_close(result[0], expected[0], atol=1e-1, rtol=1e-2)
            for grad, expected_grad in zip(result[1:], expected[1:], strict=True):
                torch.testing.assert_close(grad, expected_grad, atol=2e-6, rtol=2e-2)
            x = student_input.clone().requires_grad_(True)
            w = student_weight.clone().requires_grad_(True)
            with torch.enable_grad():
                with torch.autocast(DEVICE.type, dtype=torch.bfloat16):
                    loss = fn(
                        beta,
                        ignore_index,
                        temperature,
                        w,
                        teacher_weight,
                        x,
                        teacher_input,
                    )
                (grad_x,) = torch.autograd.grad(loss, x, create_graph=True)
                with self.assertRaises(RuntimeError):
                    torch.autograd.grad(grad_x.sum(), w)

    def test_fused_linear_jsd_fwd_empty_batch(self):
        """No rows: both functions give the loss and gradients of autograd of
        the reference, a NaN mean, empty input gradients and zero weight
        gradients.  FusedLinearJSDFunction's chunking divided by zero there,
        and scaling its weight gradients by grad_output / 0 makes NaNs."""
        n, k = 64, 256
        mod = import_path(EXAMPLES_DIR / "fused_linear_jsd.py")
        self._pin_jsd_kernels(mod, chunk_rows=32, k=k)
        leaves = [
            torch.randn(shape, device=DEVICE).requires_grad_(True)
            for shape in ([0, n], [k, n], [0, n], [k, n])
        ]
        x, w, tx, tw = leaves

        def loss_and_grads(
            fn: typing.Callable[..., torch.Tensor],
        ) -> tuple[torch.Tensor, ...]:
            loss = fn(0.25, -100, 8.0, w, tw, x, tx)
            return loss.detach(), *torch.autograd.grad(loss, leaves)

        expected = loss_and_grads(mod.fused_linear_jsd_pytorch)
        for fn in (mod.fused_linear_jsd_fwd, mod.linear_jsd_fwd):
            result = loss_and_grads(fn)
            self.assertTrue(result[0].isnan().item())
            for grad, expected_grad in zip(result, expected, strict=True):
                torch.testing.assert_close(grad, expected_grad, equal_nan=True)

    def _pin_jsd_kernels(self, mod: typing.Any, chunk_rows: int, k: int) -> None:
        """Pin the JSD kernels' configs so we skip autotune (CI speed) and
        shrink the logits byte budget to chunk_rows rows of fp32 [chunk, k].
        Block sizes [16, 128] are a small safe pick across backends.  The
        kernels are process-wide singletons (``import_path`` caches the
        module); restore the mutated ``configs`` / ``settings.static_shapes``
        and budget on teardown so the changes don't leak into other tests.
        """
        for kernel in (mod.jsd_loss_kernel, mod.jsd_grad_kernel):
            self.addCleanup(setattr, kernel, "configs", kernel.configs)
            self.addCleanup(
                setattr,
                kernel.settings,
                "static_shapes",
                kernel.settings.static_shapes,
            )
            kernel.settings.static_shapes = True
            kernel.configs = [helion.Config(block_sizes=[16, 128], num_warps=16)]
        self.addCleanup(setattr, mod, "LOGITS_CHUNK_BYTES", mod.LOGITS_CHUNK_BYTES)
        mod.LOGITS_CHUNK_BYTES = chunk_rows * k * 4

    def _check_fused_linear_jsd_fwd(
        self,
        m: int,
        n: int,
        k: int,
        chunk_rows: int,
        train_teacher: bool,
        check_linear_jsd_fwd: bool,
        dtype: torch.dtype = torch.float32,
        check_fused_linear_jsd_fwd: bool = True,
    ):
        # Not 0.5, so that swapping the mixture weights in the teacher's
        # gradient would change it.
        beta = 0.25
        ignore_index = -100
        # Use temperature = sqrt(hidden_dim) so logits/temperature has std ~1
        # and softmax stays in fp32 range.
        temperature = float(n) ** 0.5

        student_input = torch.randn([m, n], device=DEVICE, dtype=dtype)
        teacher_input = torch.randn([m, n], device=DEVICE, dtype=dtype)
        student_weight = torch.randn([k, n], device=DEVICE, dtype=dtype)
        teacher_weight = torch.randn([k, n], device=DEVICE, dtype=dtype)

        mod = import_path(EXAMPLES_DIR / "fused_linear_jsd.py")
        self._pin_jsd_kernels(mod, chunk_rows, k)

        def loss_and_grads(
            fn: typing.Callable[..., torch.Tensor],
        ) -> tuple[torch.Tensor, ...]:
            # Compare the gradients of the mean loss with autograd of the
            # reference, not only the loss.
            leaves = [
                t.detach().clone().requires_grad_(True)
                for t in (student_input, student_weight, teacher_input, teacher_weight)
            ]
            x, w, tx, tw = leaves
            if not train_teacher:
                tx, tw = teacher_input, teacher_weight
            with torch.enable_grad():
                loss = fn(beta, ignore_index, temperature, w, tw, x, tx)
                wrt = (x, w, tx, tw) if train_teacher else (x, w)
                grads = torch.autograd.grad(loss, wrt)
            return loss.detach(), *grads

        expected = loss_and_grads(mod.fused_linear_jsd_pytorch)
        fns = [mod.fused_linear_jsd_fwd] if check_fused_linear_jsd_fwd else []
        if check_linear_jsd_fwd:
            fns.append(mod.linear_jsd_fwd)
        # In bf16 the reference and the functions round to bf16 at different
        # steps (the logits gradient, GEMM outputs): a looser absolute tolerance.
        grad_atol = 1e-6 if dtype == torch.float32 else 2e-6
        for fn in fns:
            result = loss_and_grads(fn)
            torch.testing.assert_close(result[0], expected[0], atol=1e-1, rtol=1e-2)
            for grad, expected_grad in zip(result[1:], expected[1:], strict=True):
                torch.testing.assert_close(
                    grad, expected_grad, atol=grad_atol, rtol=2e-2
                )

    @xfailIfPallas("JAX tracer error")
    @skipIfRefEager("hl.jagged_tile does not support ref mode yet")
    def test_jagged_layer_norm(self):
        num_rows, max_cols = 128, 64
        M = 8  # number of features
        lengths = torch.randint(1, max_cols + 1, (num_rows,), device=DEVICE)
        x_offsets = torch.cat(
            [
                torch.zeros(1, dtype=torch.long, device=DEVICE),
                torch.cumsum(lengths, dim=0),
            ]
        )
        nnz = int(x_offsets[-1])
        x_data = torch.randn(nnz, M, dtype=torch.float32, device=DEVICE)
        eps = 1e-6
        args = (x_data, x_offsets, eps)

        # Import and use the reference implementation
        mod = import_path(EXAMPLES_DIR / "jagged_layer_norm.py")
        expected = mod.reference_jagged_layer_norm_pytorch(x_data, x_offsets, eps)

        check_example(
            "jagged_layer_norm",
            args,
            expected,
            fn_name="jagged_layer_norm_kernel",
            block_sizes=[4, 8, 8, 8, 8, 8, 8],
        )

    @xfailIfPallas("JAX tracer error")
    @skipIfRefEager("hl.jagged_tile does not support ref mode yet")
    def test_jagged_layer_norm_dtypes(self):
        # The mean and variance of float16 values accumulate in float32, each
        # block cast before its sum: the last row's block of eight 16384s adds
        # up to 131072, past float16's largest value.
        lengths = torch.tensor([7, 1, 30, 12, 8], device=DEVICE)
        x_offsets = torch.cat(
            [
                torch.zeros(1, dtype=torch.long, device=DEVICE),
                torch.cumsum(lengths, dim=0),
            ]
        )
        x_data = torch.randn(int(x_offsets[-1]), 8, device=DEVICE).half()
        x_data[-8:] = 16384
        mod = import_path(EXAMPLES_DIR / "jagged_layer_norm.py")
        expected = mod.reference_jagged_layer_norm_pytorch(
            x_data.float(), x_offsets, 1e-6
        ).half()
        check_example(
            "jagged_layer_norm",
            (x_data, x_offsets, 1e-6),
            expected,
            fn_name="jagged_layer_norm_kernel",
            block_sizes=[4, 8, 8, 8, 8, 8, 8],
            atol=1e-2,
            rtol=1e-2,
        )
        # Integers, which layer_norm rejects as well, would truncate the output.
        with self.assertRaisesRegex(AssertionError, "floating-point"):
            output_only(
                mod.jagged_layer_norm_kernel,
                (x_data.to(torch.int32), x_offsets, 1e-6),
                block_sizes=[4, 8, 8, 8, 8, 8, 8],
            )

    @onlyBackends(["cute", "triton"])
    @skipIfRefEager("hl.jagged_tile does not support ref mode yet")
    def test_jagged_layer_norm_keeps_double_precision(self):
        values = torch.tensor([[2**30, 2**30 + 2]], dtype=torch.float64, device=DEVICE)
        offsets = torch.tensor([0, 1], device=DEVICE)
        check_example(
            "jagged_layer_norm",
            (values, offsets, 1e-6),
            torch.nn.functional.layer_norm(values, (2,), eps=1e-6),
            fn_name="jagged_layer_norm_kernel",
            block_sizes=[1, 2, 1, 2, 1, 2, 1],
            rtol=1e-6,
            atol=1e-6,
        )

    @skipIfFn(
        lambda: _get_backend() != "cute",
        "CuTe lane-reduction coverage for the example's default shape",
    )
    @skipIfRefEager("hl.jagged_tile does not support ref mode yet")
    def test_jagged_layer_norm_lane_split(self):
        # M=32 features over 16-wide tiles gives a 16-lane / 1-thread lane
        # loop whose per-lane row sums are updated by the inner jagged loop
        # under an SSA alias before the lane reduction feeds the carried mean.
        num_rows, max_cols, M = 16, 32, 32
        lengths = torch.randint(1, max_cols + 1, (num_rows,), device=DEVICE)
        x_offsets = torch.cat(
            [
                torch.zeros(1, dtype=torch.long, device=DEVICE),
                torch.cumsum(lengths, dim=0),
            ]
        )
        nnz = int(x_offsets[-1])
        x_data = torch.randn(nnz, M, dtype=torch.float32, device=DEVICE)
        eps = 1e-6
        args = (x_data, x_offsets, eps)

        mod = import_path(EXAMPLES_DIR / "jagged_layer_norm.py")
        expected = mod.reference_jagged_layer_norm_pytorch(x_data, x_offsets, eps)

        check_example(
            "jagged_layer_norm",
            args,
            expected,
            fn_name="jagged_layer_norm_kernel",
            block_sizes=[16] * 7,
            atol=1e-3,
            rtol=1e-3,
        )

    def test_exp_fwd(self):
        x = torch.randn([1024], device=DEVICE, dtype=torch.bfloat16)
        args = (x,)
        check_example(
            "exp",
            args,
            torch.exp(x),
            fn_name="exp_fwd",
            block_sizes=[16],
            num_warps=4,
            num_stages=3,
        )

    def test_exp_bwd(self):
        x = torch.randn([1024], device=DEVICE, dtype=torch.bfloat16).requires_grad_(
            True
        )
        y = torch.exp(x)
        grad_out = torch.randn_like(y)
        y.backward(grad_out)
        torch_out = x.grad
        args = (
            grad_out,
            y,
        )
        check_example(
            "exp",
            args,
            torch_out,
            fn_name="exp_bwd",
            block_sizes=[16],
            num_warps=4,
            num_stages=3,
        )

    @skipIfSharedMemoryLessThan(
        131072, reason="block sizes exceed device shared memory limit"
    )
    @skipIfXPU("Squeeze-and-excitation network not supported on XPU")
    def test_squeeze_and_excitation_net_fwd(self):
        self._check_squeeze_and_excitation_net_fwd(automatic=False)

    @unittest.skipUnless(_get_backend() == "cute", "CuTe automatic-policy coverage")
    @skipIfSharedMemoryLessThan(
        131072, reason="block sizes exceed device shared memory limit"
    )
    def test_squeeze_and_excitation_net_fwd_cute_automatic_policy(self):
        self._check_squeeze_and_excitation_net_fwd(automatic=True)

    def _check_squeeze_and_excitation_net_fwd(self, *, automatic: bool):
        m, n, k = 128, 128, 128
        x = torch.randn([m, n], device=DEVICE, dtype=torch.float32)
        a = torch.randn([n, k], device=DEVICE, dtype=torch.float32)
        b = torch.randn([k, n], device=DEVICE, dtype=torch.float32)

        args = (x, a, b)

        expected_out = torch.mul(x, torch.sigmoid(torch.relu(x @ a) @ b))
        c = torch.relu(x @ a)
        d = torch.sigmoid(c @ b)

        mod = import_path(EXAMPLES_DIR / "squeeze_and_excitation_net.py")
        kernel = mod.squeeze_and_excitation_net_fwd
        if _get_backend() == "cute":
            settings: dict[str, typing.Any] = (
                {} if automatic else {"cute_region_fission": False}
            )
            kernel = helion.kernel(
                kernel.fn, backend="cute", static_shapes=True, **settings
            )
        config: dict[str, typing.Any] = (
            {}
            if automatic
            else {"block_sizes": [128, 128, 128, 128], "num_warps": 4, "num_stages": 2}
        )
        with patch.object(mod, "squeeze_and_excitation_net_fwd", kernel):
            check_example(
                "squeeze_and_excitation_net",
                args,
                (expected_out, c, d),
                fn_name="squeeze_and_excitation_net_fwd",
                atol=0.15,
                **config,
            )

    def _squeeze_and_excitation_net_bwd_inputs(self):
        """Forward intermediates from the configured Helion forward, a random
        grad_out, the torch autograd gradients of x, a and b, and the shared
        backward intermediates (grad_cb, grad_c) computed with torch in fp32
        and rounded to the input dtype as the dc kernel stores them."""
        torch.manual_seed(0)
        m, n, k = 256, 256, 256
        x = torch.randn([m, n], device=DEVICE, dtype=HALF_DTYPE)
        a = torch.randn([n, k], device=DEVICE, dtype=HALF_DTYPE)
        b = torch.randn([k, n], device=DEVICE, dtype=HALF_DTYPE)

        squeeze_and_excitation_net_fwd = import_example(
            "squeeze_and_excitation_net"
        ).squeeze_and_excitation_net_fwd

        config = helion.Config(block_size=[16, 16, 16, 16], num_warps=4, num_stages=3)
        configured_kernel = helion.kernel(
            squeeze_and_excitation_net_fwd.fn, config=config
        )
        _out, c, d = configured_kernel(x, a, b)

        # Create gradient for backward pass
        grad_out = torch.randn([m, n], device=DEVICE, dtype=HALF_DTYPE)

        # Compute expected gradients with PyTorch autograd
        x_torch = x.detach().clone().requires_grad_(True)
        a_torch = a.detach().clone().requires_grad_(True)
        b_torch = b.detach().clone().requires_grad_(True)
        out_torch = torch.mul(
            x_torch, torch.sigmoid(torch.relu(x_torch @ a_torch) @ b_torch)
        )
        out_torch.backward(grad_out)

        grad_cb = grad_out.float() * x.float() * d.float() * (1.0 - d.float())
        grad_cb = grad_cb.to(HALF_DTYPE)
        grad_c = (grad_cb.float() @ b.float().T) * (c > 0)
        grad_c = grad_c.to(HALF_DTYPE)
        tensors = {"x": x, "a": a, "b": b, "c": c, "d": d, "grad_out": grad_out}
        grads = {"x": x_torch.grad, "a": a_torch.grad, "b": b_torch.grad}
        return tensors, grads, grad_cb, grad_c

    @xfailIfPallas("conflicting tiling patterns")
    @skipIfA10G("failure on a10g")
    @skipIfXPU("Squeeze-and-excitation network not supported on XPU")
    def test_squeeze_and_excitation_net_bwd_dc(self):
        t, _grads, _grad_cb, _grad_c = self._squeeze_and_excitation_net_bwd_inputs()

        # The shared intermediates are the autograd gradients of the forward's
        # pre-activation intermediates: grad_cb of c @ b (before the sigmoid)
        # and grad_c of x @ a (before the relu, so the relu mask is applied).
        x_torch = t["x"].detach().clone().requires_grad_(True)
        xa_torch = x_torch @ t["a"]
        cb_torch = torch.relu(xa_torch) @ t["b"]
        out_torch = torch.mul(x_torch, torch.sigmoid(cb_torch))
        grad_cb_torch, grad_c_torch = torch.autograd.grad(
            out_torch, (cb_torch, xa_torch), t["grad_out"]
        )

        args = (t["grad_out"], t["x"], t["b"], t["c"], t["d"])
        check_example(
            "squeeze_and_excitation_net",
            args,
            (grad_cb_torch, grad_c_torch),
            fn_name="squeeze_and_excitation_net_bwd_dc",
            block_sizes=[16] * 5,
            pid_type="persistent_blocked",
            num_warps=4,
            num_stages=2,
            atol=0.3,
        )

    @skipIfA10G("failure on a10g")
    @skipIfXPU("Squeeze-and-excitation network not supported on XPU")
    def test_squeeze_and_excitation_net_bwd_dx(self):
        t, grads, _grad_cb, grad_c = self._squeeze_and_excitation_net_bwd_inputs()

        args = (t["grad_out"], t["a"], t["d"], grad_c)
        check_example(
            "squeeze_and_excitation_net",
            args,
            grads["x"],
            fn_name="squeeze_and_excitation_net_bwd_dx",
            block_sizes=[16] * 3,
            num_warps=4,
            num_stages=2,
            atol=0.3,
            # grad_c carries the forward's half-precision c through the relu
            # mask (c > 0); a flip at |c| ~ 0 shifts a whole row of grad_x by
            # one grad_c element (0.1 % of the elements on the Pallas TPU row).
            max_mismatch_pct=0.5,
        )

    @skipIfA10G("failure on a10g")
    @skipIfXPU("ocloc compilation failure with 256-GRF kernel on XPU backend")
    def test_squeeze_and_excitation_net_bwd_da(self):
        t, grads, _grad_cb, grad_c = self._squeeze_and_excitation_net_bwd_inputs()

        args = (t["x"], grad_c)
        check_example(
            "squeeze_and_excitation_net",
            args,
            grads["a"],
            fn_name="squeeze_and_excitation_net_bwd_da",
            block_sizes=[16] * 3,
            num_warps=4,
            num_stages=2,
            atol=0.3,
        )

    @skipIfA10G("failure on a10g")
    @skipIfXPU("ocloc compilation failure with 256-GRF kernel on XPU backend")
    def test_squeeze_and_excitation_net_bwd_db(self):
        t, grads, grad_cb, _grad_c = self._squeeze_and_excitation_net_bwd_inputs()

        args = (t["c"], grad_cb)
        check_example(
            "squeeze_and_excitation_net",
            args,
            grads["b"],
            fn_name="squeeze_and_excitation_net_bwd_db",
            block_sizes=[16] * 3,
            num_warps=4,
            num_stages=2,
            atol=2.0,
            rtol=0.05,
        )

    def test_grpo_loss_fwd(self):
        """Test forward pass for GRPO loss."""
        B, L, V = 4, 512, 2048
        temperature = 0.9
        beta = 0.04
        eps_low = 0.2
        eps_high = 0.4

        torch.manual_seed(42)
        logits = torch.randn([B, L + 1, V], device=DEVICE, dtype=torch.bfloat16)
        completion_ids = torch.randint(0, V, (B, L), device=DEVICE, dtype=torch.int64)
        old_logp = torch.randn(B, L, device=DEVICE, dtype=torch.float32)
        ref_logp = torch.randn(B, L, device=DEVICE, dtype=torch.float32)
        advantages = torch.randn(B, device=DEVICE, dtype=torch.float32)
        completion_mask = torch.ones(B, L, device=DEVICE, dtype=torch.float32)

        _examples_grpo_loss = import_example("grpo_loss")
        eager_selected_logits = _examples_grpo_loss.eager_selected_logits
        torch_grpo_loss = _examples_grpo_loss.torch_grpo_loss

        # None on the GPU backends (the kernel gathers), eager on Pallas.
        selected_logits = eager_selected_logits(logits, completion_ids)

        expected_loss, expected_kl, expected_clipped = torch_grpo_loss(
            logits.float(),
            old_logp,
            ref_logp,
            completion_ids,
            advantages,
            completion_mask,
            temperature,
            beta,
            eps_low,
            eps_high,
        )

        args = (
            logits,
            completion_ids,
            selected_logits,
            old_logp,
            ref_logp,
            advantages,
            completion_mask,
            temperature,
            beta,
            eps_low,
            eps_high,
        )

        # grpo_loss_forward returns (loss, kl_loss, is_clipped, lse)
        # We only check loss, kl_loss, is_clipped (lse is None in expected)
        expected = (expected_loss, expected_kl, expected_clipped, None)

        check_example(
            "grpo_loss",
            args,
            expected,
            fn_name="grpo_loss_forward",
            rtol=1e-2,
            atol=1e-1,
            block_sizes=[4, 16, 16],
        )

    @xfailIfPallas("InductorLoweringError")
    def test_grpo_loss_bwd(self):
        """Test backward pass for GRPO loss."""
        B, L, V = 2, 64, 128
        temperature = 0.9
        beta = 0.04
        eps_low = 0.2
        eps_high = 0.4

        torch.manual_seed(42)
        logits = torch.randn(
            [B, L + 1, V], device=DEVICE, dtype=torch.bfloat16, requires_grad=True
        )
        completion_ids = torch.randint(0, V, (B, L), device=DEVICE, dtype=torch.int64)
        old_logp = torch.randn(B, L, device=DEVICE, dtype=torch.float32)
        ref_logp = torch.randn(B, L, device=DEVICE, dtype=torch.float32)
        advantages = torch.randn(B, device=DEVICE, dtype=torch.float32)
        completion_mask = torch.ones(B, L, device=DEVICE, dtype=torch.float32)

        # Run the forward pass to get lse
        _examples_grpo_loss = import_example("grpo_loss")
        eager_selected_logits = _examples_grpo_loss.eager_selected_logits
        grpo_loss_forward = _examples_grpo_loss.grpo_loss_forward

        from helion._testing import code_and_output

        selected_logits = eager_selected_logits(logits, completion_ids)

        forward_args = (
            logits,
            completion_ids,
            selected_logits,
            old_logp,
            ref_logp,
            advantages,
            completion_mask,
            temperature,
            beta,
            eps_low,
            eps_high,
        )

        _, (_, _, _, lse) = code_and_output(
            grpo_loss_forward,
            forward_args,
            block_sizes=[4, 16, 16],
        )

        grad_output = torch.randn(B, L, device=DEVICE, dtype=torch.float32)

        logits_torch = logits.detach().clone().float().requires_grad_(True)
        torch_grpo_loss = import_example("grpo_loss").torch_grpo_loss

        loss_torch, _, _ = torch_grpo_loss(
            logits_torch,
            old_logp,
            ref_logp,
            completion_ids,
            advantages,
            completion_mask,
            temperature,
            beta,
            eps_low,
            eps_high,
        )
        loss_torch.backward(grad_output)
        expected_grad = logits_torch.grad

        args = (
            grad_output,
            logits,
            completion_ids,
            selected_logits,
            old_logp,
            ref_logp,
            advantages,
            completion_mask,
            lse,
            temperature,
            beta,
            eps_low,
            eps_high,
        )

        check_example(
            "grpo_loss",
            args,
            expected_grad,
            fn_name="grpo_loss_backward",
            rtol=1e-2,
            atol=1e-1,
            block_sizes=[4, 16, 16],
        )

    @skipIfSharedMemoryLessThan(
        131072, reason="block sizes exceed device shared memory limit"
    )
    def test_broadcast_matmul(self):
        args = (
            torch.randn([16, 512, 768], device=DEVICE, dtype=torch.float32),
            torch.randn([768, 1024], device=DEVICE, dtype=torch.float32),
        )
        check_example(
            "broadcast_matmul",
            args,
            torch.matmul(args[0], args[1]),
            block_sizes=[128, 128, 128],
        )

    def test_batch_softmax(self):
        args = (torch.randn([16, 512, 1024], device=DEVICE, dtype=torch.bfloat16),)
        check_example(
            "batch_softmax",
            args,
            torch.nn.functional.softmax(args[0], dim=-1),
            block_sizes=[1, 8],
        )

    @patch.object(_compat, "_supports_tensor_descriptor", lambda: False)
    def test_batch_softmax_block_ptr(self):
        args = (torch.randn([4, 128, 1024], device=DEVICE, dtype=torch.bfloat16),)
        check_example(
            "batch_softmax",
            args,
            torch.nn.functional.softmax(args[0], dim=-1),
            block_sizes=[1, 8],
            indexing="block_ptr",
        )

    def test_gdn_fwd_h(self):
        """Test gated delta net forward h kernel."""
        batch = 2
        nheads = 4
        seqlen = 512
        chunk_size = 64
        dhead = 16
        dstate = 32

        k = torch.randn(
            batch, seqlen, nheads, dhead, dtype=torch.bfloat16, device=DEVICE
        )
        k = torch.nn.functional.rms_norm(k, (dhead,))
        w = torch.randn(
            batch,
            seqlen // chunk_size,
            chunk_size,
            nheads,
            dhead,
            dtype=torch.float32,
            device=DEVICE,
        )
        wu, ws, wv = torch.linalg.svd(w.permute(0, 1, 3, 2, 4), full_matrices=False)
        w = torch.einsum("bnhik,bnhkj->bnhij", wu, wv)
        w = (
            w.permute(0, 1, 3, 2, 4)
            .reshape(batch, seqlen, nheads, dhead)
            .to(torch.bfloat16)
        )
        u = torch.randn(
            batch, seqlen, nheads, dstate, dtype=torch.bfloat16, device=DEVICE
        )
        u = torch.nn.functional.rms_norm(u, (dstate,))
        g = torch.cumsum(
            0.5
            * math.log(1 / dhead)
            * torch.rand(batch, seqlen, nheads, dtype=torch.float32, device=DEVICE),
            dim=1,
        )

        args = (k, w, u, g, chunk_size)

        # Import and use the reference implementation
        mod = import_path(EXAMPLES_DIR / "gdn_fwd_h.py")
        expected = mod.ref_gdn_fwd_h(*args)

        check_example(
            "gdn_fwd_h",
            args,
            expected,
            fn_name="helion_gdn_fwd_h",
        )

    def test_long_sum(self):
        args = (torch.randn([4, 130000], device=DEVICE, dtype=torch.float32),)
        check_example(
            "long_sum",
            args,
            args[0].sum(-1),
            fn_name="longsum",
        )

    def test_long_sum_looped(self):
        args = (torch.randn([4, 130000], device=DEVICE, dtype=torch.float32),)
        check_example(
            "long_sum",
            args,
            args[0].sum(-1),
            fn_name="longsum_w_red_loop",
            block_sizes=[1],
            reduction_loops=[32768],
        )

    @skipIfRefEager("scalar_prefetch indexing not supported in ref interpreter")
    @xfailIfTileIR("tileir fails to compile flex attention")
    def test_flex_attention(self):
        z, h, n_ctx, head_dim = 2, 4, 256, 64
        q, k, v = [
            torch.randn((z, h, n_ctx, head_dim), dtype=HALF_DTYPE, device=DEVICE)
            for _ in range(3)
        ]

        mod = import_path(EXAMPLES_DIR / "flex_attention.py")
        # Set a fixed config to skip autotuning (exceeds CI timeout).
        # ``mod.helion_flex_attention_kernel`` is a process-wide singleton
        # (``import_path`` caches the module); restore ``configs`` on teardown
        # so the mutation doesn't leak into other tests.
        config = helion.Config(block_sizes=[64, 64])
        original_configs = mod.helion_flex_attention_kernel.configs
        self.addCleanup(
            setattr, mod.helion_flex_attention_kernel, "configs", original_configs
        )
        mod.helion_flex_attention_kernel.configs = [config]
        out = mod.helion_flex_attention(q, k, v)
        expected = torch.nn.functional.scaled_dot_product_attention(q, k, v)
        torch.testing.assert_close(out, expected, atol=1e-1, rtol=1e-1)
        # ``block_mask=None`` reuses one empty mask per device rather than
        # building one on every call.
        self.assertIs(mod._empty_block_mask(q, k), mod._empty_block_mask(q, k))

    @skipIfRefEager("scalar_prefetch indexing not supported in ref interpreter")
    @onlyOn(["cuda", "rocm"])
    def test_flex_attention_empty_mask_in_cuda_graph(self):
        """A captured call without a mask reads the cached empty mask (no mask
        construction in the graph), as does a call on another stream; a
        capture with nothing cached builds a mask and zero tables for itself
        and leaves the caches empty; fake tensors and torch.compile neither
        read nor fill the caches; tables made in inference mode are ordinary
        tensors."""
        q, k, v = [
            torch.randn((2, 4, 256, 64), dtype=HALF_DTYPE, device=DEVICE)
            for _ in range(3)
        ]
        mod = import_path(EXAMPLES_DIR / "flex_attention.py")
        original_configs = mod.helion_flex_attention_kernel.configs
        self.addCleanup(
            setattr, mod.helion_flex_attention_kernel, "configs", original_configs
        )
        mod.helion_flex_attention_kernel.configs = [helion.Config(block_sizes=[64, 64])]
        self.addCleanup(mod._EMPTY_BLOCK_MASKS.update, dict(mod._EMPTY_BLOCK_MASKS))
        self.addCleanup(mod._ZERO_BLOCK_TABLES.update, dict(mod._ZERO_BLOCK_TABLES))
        mod._EMPTY_BLOCK_MASKS.clear()
        mod._ZERO_BLOCK_TABLES.clear()

        with torch.inference_mode():
            eager = mod.helion_flex_attention(q, k, v)
        cached = mod._empty_block_mask(q, k)
        self.assertIs(mod._EMPTY_BLOCK_MASKS[q.device], cached)
        self.assertFalse(cached.kv_num_blocks.is_inference())
        self.assertTrue(mod._ZERO_BLOCK_TABLES)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            self.assertIs(mod._empty_block_mask(q, k), cached)
            captured = mod.helion_flex_attention(q, k, v)
        captured.zero_()
        graph.replay()
        torch.testing.assert_close(captured, eager, rtol=0, atol=0)
        # Another stream reads the same, filled, mask.
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            self.assertIs(mod._empty_block_mask(q, k), cached)
            other = mod.helion_flex_attention(q, k, v)
        torch.cuda.synchronize()
        torch.testing.assert_close(other, eager, rtol=0, atol=0)

        with FakeTensorMode() as fake_mode:
            fake_q, fake_k = fake_mode.from_tensor(q), fake_mode.from_tensor(k)
            self.assertIsNot(mod._empty_block_mask(fake_q, fake_k), cached)
        # Fake inputs outside their mode do not read the cache either.
        self.assertIsNot(mod._empty_block_mask(fake_q, fake_k), cached)
        self.assertIs(mod._empty_block_mask(q, k), cached)
        # torch.compile traces the construction of a table (no graph break).
        compiled = torch.compile(
            mod._zero_block_table_like, backend="eager", fullgraph=True
        )
        torch.testing.assert_close(
            compiled(cached.kv_num_blocks), torch.zeros_like(cached.kv_num_blocks)
        )

        # A capture with nothing cached makes its tables inside the graph and
        # keeps none of them.
        mod._EMPTY_BLOCK_MASKS.clear()
        mod._ZERO_BLOCK_TABLES.clear()
        with torch.cuda.graph(torch.cuda.CUDAGraph()):
            self.assertIsNot(mod._empty_block_mask(q, k), cached)
            mod.helion_flex_attention(q, k, v)
        self.assertEqual(mod._EMPTY_BLOCK_MASKS, {})
        self.assertEqual(mod._ZERO_BLOCK_TABLES, {})
        with FakeTensorMode() as fake_mode:
            fake_q, fake_k = fake_mode.from_tensor(q), fake_mode.from_tensor(k)
            mod._empty_block_mask(fake_q, fake_k)
        mod._empty_block_mask(fake_q, fake_k)
        self.assertEqual(mod._EMPTY_BLOCK_MASKS, {})

    def _flex_attention_block_mask_cases(self):
        """Run the example with multi-block causal and 2D-neighborhood BlockMasks.

        Yields ``(out, lse, expected, expected_lse)`` per mask, the references
        computed from the dense mask.
        """
        z, h, n_ctx, head_dim = 2, 2, 512, 64
        q, k, v = [
            torch.randn((z, h, n_ctx, head_dim), dtype=HALF_DTYPE, device=DEVICE)
            for _ in range(3)
        ]

        def causal(b, h, q_idx, kv_idx):
            return q_idx >= kv_idx

        def neighborhood(b, h, q_idx, kv_idx):
            # 2D 32x16 canvas, 5x5 window: leaves fully masked rows in partial blocks
            q_x, q_y = q_idx // 16, q_idx % 16
            kv_x, kv_y = kv_idx // 16, kv_idx % 16
            return ((q_x - kv_x).abs() <= 2) & ((q_y - kv_y).abs() <= 2)

        mod = import_path(EXAMPLES_DIR / "flex_attention.py")
        config = helion.Config(block_sizes=[64, 64])
        original_configs = mod.helion_flex_attention_kernel.configs
        self.addCleanup(
            setattr, mod.helion_flex_attention_kernel, "configs", original_configs
        )
        mod.helion_flex_attention_kernel.configs = [config]
        for mask_mod in (causal, neighborhood):
            block_mask = create_block_mask(mask_mod, z, h, n_ctx, n_ctx, device=DEVICE)
            visited = block_mask.kv_num_blocks + block_mask.full_kv_num_blocks
            self.assertGreater(visited.max().item(), 1)
            out, lse = mod.helion_flex_attention(
                q, k, v, block_mask=block_mask, return_lse=True
            )
            dense = create_mask(mask_mod, z, h, n_ctx, n_ctx, device=DEVICE)
            expected = torch.nn.functional.scaled_dot_product_attention(
                q, k, v, attn_mask=dense
            )
            scores = torch.matmul(q.float(), k.float().transpose(-1, -2)) / math.sqrt(
                head_dim
            )
            expected_lse = torch.logsumexp(
                scores.masked_fill(~dense, float("-inf")), dim=-1
            )
            yield out, lse, expected, expected_lse

    @skipIfRefEager("scalar_prefetch indexing not supported in ref interpreter")
    @xfailIfTileIR("tileir fails to compile flex attention")
    def test_flex_attention_block_mask(self):
        """Multi-block BlockMasks: kv_indices are block ids, masks broadcast over kv,
        and partially masked rows must not produce NaN."""
        for (
            out,
            _lse,
            expected,
            _expected_lse,
        ) in self._flex_attention_block_mask_cases():
            self.assertFalse(torch.isnan(out).any().item())
            torch.testing.assert_close(out, expected, atol=2e-2, rtol=2e-2)

    @skipIfRefEager("scalar_prefetch indexing not supported in ref interpreter")
    @xfailIfTileIR("tileir fails to compile flex attention")
    @onlyBackends(["triton"])
    def test_flex_attention_backward(self):
        """The example's backward against autograd through SDPA, for a
        multi-block causal BlockMask (its Q-block walks have whole tiles)."""
        z, h, n_ctx, head_dim = 2, 2, 256, 64
        q, k, v = [
            torch.randn(
                (z, h, n_ctx, head_dim),
                dtype=HALF_DTYPE,
                device=DEVICE,
                requires_grad=True,
            )
            for _ in range(3)
        ]

        def causal(b, h, q_idx, kv_idx):
            return q_idx >= kv_idx

        mod = import_path(EXAMPLES_DIR / "flex_attention.py")
        for kernel, block_sizes in (
            (mod.helion_flex_attention_kernel, [64, 64]),
            (mod._flex_attention_bwd_preprocess, [1, 1, 64]),
            (mod.helion_flex_attention_backward_kernel, [64, 64]),
        ):
            self.addCleanup(setattr, kernel, "configs", kernel.configs)
            kernel.configs = [helion.Config(block_sizes=block_sizes)]
        block_mask = create_block_mask(causal, z, h, n_ctx, n_ctx, device=DEVICE)
        out, lse = mod.helion_flex_attention(
            q, k, v, block_mask=block_mask, return_lse=True
        )
        grad_out = torch.randn_like(out)
        grads = mod.helion_flex_attention_backward(
            q, k, v, out, lse, grad_out, block_mask=block_mask
        )
        dense = create_mask(causal, z, h, n_ctx, n_ctx, device=DEVICE)
        expected = torch.nn.functional.scaled_dot_product_attention(
            q.float(), k.float(), v.float(), attn_mask=dense
        )
        expected_grads = torch.autograd.grad(expected, (q, k, v), grad_out.float())
        for grad, expected_grad in zip(grads, expected_grads, strict=True):
            torch.testing.assert_close(
                grad.float(), expected_grad.float(), atol=2e-2, rtol=2e-2
            )

    @skipIfRefEager("scalar_prefetch indexing not supported in ref interpreter")
    @xfailIfTileIR("tileir fails to compile flex attention")
    @onlyBackends(["triton"])
    def test_flex_attention_document_mask(self):
        """TritonBench's document mask, a mask_mod that subscripts the tensors
        it captures by the positions, runs through the TritonBench adapter
        (which rewrites it with ``hl.load``) and matches the dense mask:
        documents of uneven lengths, the last tile partial."""
        lengths = [100, 37, 238, 125]
        n_ctx = sum(lengths)

        def prefix_lm(b, h, q_idx, kv_idx):
            # Depends on the positions within the document, not only on
            # their difference: the first 16 keys of a document are visible
            # from all of it.
            return (kv_idx < 16) | (q_idx >= kv_idx)

        # A per-position table sized to the longest document: every seventh
        # key of a document is visible from all of it.
        table = (torch.arange(max(lengths), device=DEVICE) % 7 == 0).to(torch.int32)

        def global_keys(b, h, q_idx, kv_idx):
            return (q_idx >= kv_idx) | (table[kv_idx] != 0)

        def global_keys_hl(b, h, q_idx, kv_idx):
            # The same mask reading its table with hl.load, which the kernel
            # compiles: it must get positions within the table, the lanes of
            # the partial last tile included.
            return (q_idx >= kv_idx) | (hl.load(table, [kv_idx]) != 0)

        def generate_doc_mask_mod(mask_mod, offsets):
            # As TritonBench's (and attention-gym's) generate_doc_mask_mod.
            counts = offsets[1:] - offsets[:-1]
            document_id = torch.repeat_interleave(
                torch.arange(len(counts), device=DEVICE, dtype=torch.int32), counts
            )

            def doc_mask_mod(b, h, q_idx, kv_idx):
                same_doc = document_id[q_idx] == document_id[kv_idx]
                q_logical = q_idx - offsets[document_id[q_idx]]
                kv_logical = kv_idx - offsets[document_id[kv_idx]]
                return same_doc & mask_mod(b, h, q_logical, kv_logical)

            return doc_mask_mod

        offsets = torch.cumsum(
            torch.tensor([0, *lengths], dtype=torch.int32, device=DEVICE), dim=-1
        )
        q, k, v = [
            torch.randn((1, 2, n_ctx, 64), dtype=HALF_DTYPE, device=DEVICE)
            for _ in range(3)
        ]
        mod = import_path(EXAMPLES_DIR / "flex_attention.py")
        original_configs = mod.helion_flex_attention_kernel.configs
        self.addCleanup(
            setattr, mod.helion_flex_attention_kernel, "configs", original_configs
        )
        mod.helion_flex_attention_kernel.configs = [helion.Config(block_sizes=[64, 64])]
        # The inner mask of the dense mask and the block tables, and the one
        # of the mask Helion runs.
        for inner, helion_inner in [
            (prefix_lm, prefix_lm),
            (global_keys, global_keys_hl),
        ]:
            doc_mask_mod = generate_doc_mask_mod(inner, offsets)
            block_mask = copy.copy(
                create_block_mask(doc_mask_mod, 1, 1, n_ctx, n_ctx, device=DEVICE)
            )
            block_mask.mask_mod = generate_doc_mask_mod(helion_inner, offsets)
            run = mod.flex_attention_tritonbench(
                None, q, k, v, None, block_mask, "document_mask", {}
            )
            out = run()
            dense = create_mask(doc_mask_mod, 1, 1, n_ctx, n_ctx, device=DEVICE)
            expected = torch.nn.functional.scaled_dot_product_attention(
                q.float(), k.float(), v.float(), attn_mask=dense
            )
            torch.testing.assert_close(out.float(), expected, atol=2e-2, rtol=2e-2)

    @skipIfRefEager("scalar_prefetch indexing not supported in ref interpreter")
    @xfailIfPallas(
        "the (B, H, M) lse is stored one head per grid step, but H is the sublane "
        "dim of its TPU block and a block of 1 head is not expressible, so the "
        "Pallas backend keeps the whole H extent in the block and each step "
        "leaves the other heads' rows undefined"
    )
    @xfailIfTileIR("tileir fails to compile flex attention")
    def test_flex_attention_block_mask_lse(self):
        """The LSE matches torch.logsumexp over the dense mask (natural log; -inf for
        rows with no visible key)."""
        for (
            _out,
            lse,
            _expected,
            expected_lse,
        ) in self._flex_attention_block_mask_cases():
            torch.testing.assert_close(lse, expected_lse, atol=2e-2, rtol=2e-2)

    def test_mamba2_chunk_state(self):
        batch, nheads, ngroups, seqlen, chunk_size, headdim, dstate = (
            2,
            8,
            1,
            256,
            64,
            32,
            16,
        )
        nchunks = seqlen // chunk_size
        B = torch.rand(batch, seqlen, ngroups, dstate, dtype=HALF_DTYPE, device=DEVICE)
        x = torch.rand(batch, seqlen, nheads, headdim, dtype=HALF_DTYPE, device=DEVICE)
        dt = torch.rand(
            batch, nheads, nchunks, chunk_size, dtype=HALF_DTYPE, device=DEVICE
        )
        dA_cumsum = torch.rand(
            batch, nheads, nchunks, chunk_size, dtype=HALF_DTYPE, device=DEVICE
        )
        args = (B, x, dt, dA_cumsum)

        mod = import_path(EXAMPLES_DIR / "mamba2_chunk_state.py")
        expected = mod.ref_chunk_state(*args)

        check_example(
            "mamba2_chunk_state",
            args,
            expected,
            fn_name="helion_mamba2_chunk_state_kernel",
            atol=0.1,
            rtol=0.1,
        )

    def test_mamba2_chunk_state_partial_chunk(self):
        batch, nheads, ngroups, chunk_size, headdim, dstate = 2, 8, 1, 64, 32, 16
        mod = import_path(EXAMPLES_DIR / "mamba2_chunk_state.py")
        for seqlen in (100, 65, 128):
            with self.subTest(seqlen=seqlen):
                torch.manual_seed(0)
                nchunks = (seqlen + chunk_size - 1) // chunk_size
                pad_seq = nchunks * chunk_size
                B_buf = torch.full(
                    (batch, pad_seq, ngroups, dstate),
                    50.0,
                    dtype=HALF_DTYPE,
                    device=DEVICE,
                )
                x_buf = torch.full(
                    (batch, pad_seq, nheads, headdim),
                    50.0,
                    dtype=HALF_DTYPE,
                    device=DEVICE,
                )
                B_buf[:, :seqlen] = torch.rand(
                    batch, seqlen, ngroups, dstate, dtype=HALF_DTYPE, device=DEVICE
                )
                x_buf[:, :seqlen] = torch.rand(
                    batch, seqlen, nheads, headdim, dtype=HALF_DTYPE, device=DEVICE
                )
                B = B_buf[:, :seqlen]
                x = x_buf[:, :seqlen]
                dt = torch.rand(
                    batch, nheads, nchunks, chunk_size, dtype=HALF_DTYPE, device=DEVICE
                )
                dA_cumsum = torch.rand(
                    batch, nheads, nchunks, chunk_size, dtype=HALF_DTYPE, device=DEVICE
                )
                args = (B, x, dt, dA_cumsum)
                expected = mod.ref_chunk_state(*args)
                check_example(
                    "mamba2_chunk_state",
                    args,
                    expected,
                    fn_name="helion_mamba2_chunk_state_kernel",
                    atol=0.1,
                    rtol=0.1,
                )

    @xfailIfPallasTpu("BlockSpec tiling failure")
    def test_mamba2_chunk_scan(self):
        batch, nheads, ngroups, seqlen, chunk_size, headdim, dstate = (
            2,
            8,
            1,
            256,
            64,
            32,
            16,
        )
        nchunks = seqlen // chunk_size
        cb = torch.zeros(
            batch,
            nchunks,
            ngroups,
            chunk_size,
            chunk_size,
            dtype=HALF_DTYPE,
            device=DEVICE,
        )
        torch.manual_seed(0)
        x = torch.zeros(batch, seqlen, nheads, headdim, dtype=HALF_DTYPE, device=DEVICE)
        dt = torch.zeros(
            batch, nheads, nchunks, chunk_size, dtype=HALF_DTYPE, device=DEVICE
        )
        dA_cumsum = torch.zeros(
            batch, nheads, nchunks, chunk_size, dtype=HALF_DTYPE, device=DEVICE
        )
        # Keep the recurrence path deterministic and non-zero so backend bugs
        # cannot hide behind allocator state when output buffers are recycled.
        C = torch.randn(batch, seqlen, ngroups, dstate, dtype=HALF_DTYPE, device=DEVICE)
        prev_states = torch.randn(
            batch,
            nchunks,
            nheads,
            headdim,
            dstate,
            dtype=HALF_DTYPE,
            device=DEVICE,
        )
        D_param = torch.zeros(nheads, dtype=HALF_DTYPE, device=DEVICE)
        args = (cb, x, dt, dA_cumsum, C, prev_states, D_param)

        mod = import_path(EXAMPLES_DIR / "mamba2_chunk_scan.py")
        expected = mod.ref_chunk_scan(*args)

        check_example(
            "mamba2_chunk_scan",
            args,
            expected,
            fn_name="helion_mamba2_chunk_scan_kernel",
            atol=0.1,
            rtol=0.1,
        )

    @xfailIfPallasTpu("BlockSpec tiling failure")
    def test_mamba2_chunk_scan_partial_chunk(self):
        batch, nheads, ngroups, chunk_size, headdim, dstate = 2, 8, 1, 64, 32, 16
        mod = import_path(EXAMPLES_DIR / "mamba2_chunk_scan.py")
        for seqlen in (100, 65, 128):
            with self.subTest(seqlen=seqlen):
                torch.manual_seed(0)
                nchunks = (seqlen + chunk_size - 1) // chunk_size
                pad_seq = nchunks * chunk_size
                cb = (
                    torch.rand(
                        batch,
                        nchunks,
                        ngroups,
                        chunk_size,
                        chunk_size,
                        dtype=HALF_DTYPE,
                        device=DEVICE,
                    )
                    * 0.1
                )
                x_buf = torch.full(
                    (batch, pad_seq, nheads, headdim),
                    50.0,
                    dtype=HALF_DTYPE,
                    device=DEVICE,
                )
                C_buf = torch.full(
                    (batch, pad_seq, ngroups, dstate),
                    50.0,
                    dtype=HALF_DTYPE,
                    device=DEVICE,
                )
                x_buf[:, :seqlen] = (
                    torch.randn(
                        batch, seqlen, nheads, headdim, dtype=HALF_DTYPE, device=DEVICE
                    )
                    * 0.25
                )
                C_buf[:, :seqlen] = (
                    torch.randn(
                        batch, seqlen, ngroups, dstate, dtype=HALF_DTYPE, device=DEVICE
                    )
                    * 0.25
                )
                x = x_buf[:, :seqlen]
                C = C_buf[:, :seqlen]
                dt = (
                    torch.rand(
                        batch,
                        nheads,
                        nchunks,
                        chunk_size,
                        dtype=HALF_DTYPE,
                        device=DEVICE,
                    )
                    * 0.25
                )
                dA_cumsum = (
                    -torch.rand(
                        batch,
                        nheads,
                        nchunks,
                        chunk_size,
                        dtype=HALF_DTYPE,
                        device=DEVICE,
                    )
                    * 0.25
                )
                prev_states = (
                    torch.randn(
                        batch,
                        nchunks,
                        nheads,
                        headdim,
                        dstate,
                        dtype=HALF_DTYPE,
                        device=DEVICE,
                    )
                    * 0.25
                )
                D_param = torch.randn(nheads, dtype=HALF_DTYPE, device=DEVICE) * 0.5
                args = (cb, x, dt, dA_cumsum, C, prev_states, D_param)
                expected = mod.ref_chunk_scan(*args)
                check_example(
                    "mamba2_chunk_scan",
                    args,
                    expected,
                    fn_name="helion_mamba2_chunk_scan_kernel",
                    atol=0.1,
                    rtol=0.1,
                )

    @xfailIfPallasTpu("BlockSpec tiling failure")
    def test_mamba2_chunk_scan_non_divisible_chunk_size(self):
        batch, nheads, ngroups, seqlen, chunk_size, headdim, dstate = (
            2,
            8,
            1,
            125,
            80,
            32,
            16,
        )
        torch.manual_seed(0)
        nchunks = (seqlen + chunk_size - 1) // chunk_size
        cb = (
            torch.rand(
                batch,
                nchunks,
                ngroups,
                chunk_size,
                chunk_size,
                dtype=HALF_DTYPE,
                device=DEVICE,
            )
            * 0.1
        )
        x = (
            torch.randn(batch, seqlen, nheads, headdim, dtype=HALF_DTYPE, device=DEVICE)
            * 0.25
        )
        dt = (
            torch.rand(
                batch, nheads, nchunks, chunk_size, dtype=HALF_DTYPE, device=DEVICE
            )
            * 0.25
        )
        dA_cumsum = (
            -torch.rand(
                batch, nheads, nchunks, chunk_size, dtype=HALF_DTYPE, device=DEVICE
            )
            * 0.25
        )
        C = (
            torch.randn(batch, seqlen, ngroups, dstate, dtype=HALF_DTYPE, device=DEVICE)
            * 0.25
        )
        prev_states = (
            torch.randn(
                batch,
                nchunks,
                nheads,
                headdim,
                dstate,
                dtype=HALF_DTYPE,
                device=DEVICE,
            )
            * 0.25
        )
        D_param = torch.randn(nheads, dtype=HALF_DTYPE, device=DEVICE) * 0.5
        args = (cb, x, dt, dA_cumsum, C, prev_states, D_param)

        mod = import_path(EXAMPLES_DIR / "mamba2_chunk_scan.py")
        expected = mod.ref_chunk_scan(*args)
        extra_kwargs: dict[str, object] = (
            {"block_sizes": [32, 32, 64]}
            if _get_backend() in ("triton", "tileir")
            else {}
        )
        code = check_example(
            "mamba2_chunk_scan",
            args,
            expected,
            fn_name="helion_mamba2_chunk_scan_kernel",
            atol=0.1,
            rtol=0.1,
            **extra_kwargs,
        )
        if _get_backend() in ("triton", "tileir") and not in_ref_eager_mode():
            self.assertIn("tile_end = tl.minimum(", code)
            self.assertIn(", 80)", code)

    @skipIfA10G("failure on a10g")
    @skipIfCudaCapabilityLessThan((9, 0), reason="se_block CUDA path requires H100+")
    @xfailIfPallasInterpret("jax interpret-mode discharge bug on fp16 pipeline buffers")
    def test_se_block_fwd(self):
        self._check_se_block_fwd(128, 128)

    @skipIfA10G("failure on a10g")
    @skipIfCudaCapabilityLessThan((9, 0), reason="se_block CUDA path requires H100+")
    @xfailIfPallasInterpret("jax interpret-mode discharge bug on fp16 pipeline buffers")
    def test_se_block_fwd_wide_rows(self):
        # w is 512 KB at n = 512: the forward tiles the output columns and
        # the reduction, so no config needs a whole row of w on chip (the
        # earlier whole-row ``x_tile @ w[:, :]`` ran out of shared memory
        # under every block size from this width on).
        self._check_se_block_fwd(256, 512)

    def _check_se_block_fwd(self, m: int, n: int) -> None:
        x = torch.randn([m, n], device=DEVICE, dtype=torch.bfloat16)
        w = torch.randn([n, n], device=DEVICE, dtype=torch.bfloat16)

        # Compute expected output with PyTorch
        expected = 2 * x * torch.sigmoid(x @ w)

        args = (x, w)

        check_example(
            "se_block",
            args,
            (expected, None),  # (output, sigmoid)
            fn_name="se_block_fwd",
            block_sizes=[32, 32, 32],
            num_warps=4,
            num_stages=3,
        )

    @skipIfA10G("failure on a10g")
    @skipIfCudaCapabilityLessThan((9, 0), reason="se_block CUDA path requires H100+")
    def test_se_block_bwd_dx(self):
        m, n = 128, 128
        x = torch.randn([m, n], device=DEVICE, dtype=HALF_DTYPE, requires_grad=True)
        w = torch.randn([n, n], device=DEVICE, dtype=HALF_DTYPE, requires_grad=True)
        grad_out = torch.randn([m, n], device=DEVICE, dtype=HALF_DTYPE)

        # Compute expected gradients with PyTorch
        x_torch = x.detach().clone().requires_grad_(True)
        w_torch = w.detach().clone().requires_grad_(True)
        out_torch = 2 * x_torch * torch.sigmoid(x_torch @ w_torch)
        out_torch.backward(grad_out)

        # Compute sigmoid values using PyTorch reference, and the shared
        # matmul operand the example's producer kernel writes
        s = torch.sigmoid(x @ w)
        g = (2.0 * grad_out.float() * x.float() * s.float() * (1.0 - s.float())).to(
            x.dtype
        )

        args = (grad_out, g, w, s)

        check_example(
            "se_block",
            args,
            x_torch.grad,
            fn_name="se_block_bwd_dx",
            block_sizes=[32, 32, 32],
            num_warps=4,
            num_stages=3,
        )

    @skipIfA10G("failure on a10g")
    @skipIfCudaCapabilityLessThan((9, 0), reason="se_block CUDA path requires H100+")
    def test_se_block_bwd_grad_to_w(self):
        m, n = 128, 128
        x = torch.randn([m, n], device=DEVICE, dtype=HALF_DTYPE)
        w = torch.randn([n, n], device=DEVICE, dtype=HALF_DTYPE)
        grad_out = torch.randn([m, n], device=DEVICE, dtype=HALF_DTYPE)
        s = torch.sigmoid(x @ w)
        expected = (
            2.0 * grad_out.float() * x.float() * s.float() * (1.0 - s.float())
        ).to(x.dtype)

        check_example(
            "se_block",
            (grad_out, x, s),
            expected,
            fn_name="se_block_bwd_grad_to_w",
            block_sizes=[32, 32],
            num_warps=4,
            num_stages=3,
        )

    @skipIfA10G("failure on a10g")
    @skipIfCudaCapabilityLessThan((9, 0), reason="se_block CUDA path requires H100+")
    def test_se_block_bwd_dw(self):
        m, n = 128, 128
        x = torch.randn([m, n], device=DEVICE, dtype=HALF_DTYPE, requires_grad=True)
        w = torch.randn([n, n], device=DEVICE, dtype=HALF_DTYPE, requires_grad=True)
        grad_out = torch.randn([m, n], device=DEVICE, dtype=HALF_DTYPE)

        # Compute expected gradients with PyTorch
        x_torch = x.detach().clone().requires_grad_(True)
        w_torch = w.detach().clone().requires_grad_(True)
        out_torch = 2 * x_torch * torch.sigmoid(x_torch @ w_torch)
        out_torch.backward(grad_out)

        # Compute sigmoid values using PyTorch reference, and the shared
        # matmul operand the example's producer kernel writes
        s = torch.sigmoid(x @ w)
        g = (2.0 * grad_out.float() * x.float() * s.float() * (1.0 - s.float())).to(
            x.dtype
        )

        args = (x, g)

        check_example(
            "se_block",
            args,
            w_torch.grad,
            fn_name="se_block_bwd_dw",
            block_sizes=[32, 32, 32],
            num_warps=4,
            num_stages=3,
            rtol=1e-2,
        )

    # ══════════════════════════════════════════════════════════════════════
    # Linear attention examples (examples/linear/)
    # ══════════════════════════════════════════════════════════════════════

    def _skip_linear_engine_autotune(self) -> None:
        # These tests only assert correctness. Pin a fixed default config;
        # restored after the test.
        from helion.experimental import linear_attention as engine

        # Free cached GPU memory after each test so xdist workers
        # sharing one GPU don't OOM.
        if torch.cuda.is_available():
            self.addCleanup(torch.cuda.empty_cache)

        for kernel in vars(engine).values():
            if isinstance(kernel, helion.Kernel):
                original_effort = kernel.settings.autotune_effort
                self.addCleanup(
                    setattr, kernel.settings, "autotune_effort", original_effort
                )
                kernel.settings.autotune_effort = "none"

        if _get_backend() == "triton" and torch.version.cuda is not None:
            # Sixteen warps avoid Triton 3.7.1's loop-to-dot layout-conversion
            # failure in this correctness-only schedule. Keep the tiled loops
            # and arithmetic intact, and restore production configs afterward.
            kernel = engine.chunk_bwd_wy_dL_delta_helion
            self.addCleanup(kernel.reset)
            self.addCleanup(setattr, kernel, "configs", kernel.configs)
            kernel.configs = [helion.Config(block_sizes=[16, 16, 16], num_warps=16)]
            kernel.reset()

    def _run_linear_example(self, name: str, method: str = "test") -> None:

        self._skip_linear_engine_autotune()
        mod = import_example(f"linear.{name}")
        harness = getattr(mod, "HARNESS", None)
        if harness is not None:
            getattr(harness, method)()
        else:
            mod.test()

    @pytest.mark.timeout(600)
    @skipIfRefEager("linear examples assert against their own reference")
    @onlyOn(["cuda", "xpu"])
    def test_linear_simple_gla(self):
        self._run_linear_example("example_simple_gla")

    @pytest.mark.timeout(600)
    @skipIfRefEager("linear examples assert against their own reference")
    @onlyOn(["cuda", "xpu"])
    def test_linear_full_gla(self):
        self._run_linear_example("example_full_gla")

    @pytest.mark.timeout(600)
    @skipIfRefEager("linear examples assert against their own reference")
    @onlyOn(["cuda", "xpu"])
    def test_linear_vanilla_linear_attn(self):
        self._run_linear_example("example_vanilla_linear_attn")

    @pytest.mark.timeout(600)
    @skipIfRefEager("linear examples assert against their own reference")
    @onlyOn(["cuda", "xpu"])
    def test_linear_retention(self):
        self._run_linear_example("example_retention")

    @pytest.mark.timeout(600)
    @skipIfRefEager("linear examples assert against their own reference")
    @onlyOn(["cuda", "xpu"])
    def test_linear_mamba2_ssd(self):
        self._run_linear_example("example_mamba2_ssd")

    @pytest.mark.timeout(600)
    @skipIfRefEager("linear examples assert against their own reference")
    @onlyOn(["cuda", "xpu"])
    def test_linear_delta_rule(self):
        self._run_linear_example("example_delta_rule")

    @pytest.mark.timeout(600)
    @skipIfRefEager("linear examples assert against their own reference")
    @onlyOn(["cuda", "xpu"])
    def test_linear_gated_delta_rule(self):
        self._run_linear_example("example_gated_delta_rule")

    @pytest.mark.timeout(600)
    @skipIfRefEager("linear examples assert against their own reference")
    @onlyOn(["cuda", "xpu"])
    def test_linear_kda(self):
        self._run_linear_example("example_kda")

    @pytest.mark.timeout(600)
    @skipIfRefEager("linear examples assert against their own reference")
    @onlyOn(["cuda", "xpu"])
    def test_linear_kda_fused_preamble(self):
        self._run_linear_example("example_kda", method="test_fused_preamble")

    @pytest.mark.timeout(600)
    @skipIfRefEager("linear examples assert against their own reference")
    @skipIfNotCUDA()
    def test_linear_kda_varlen(self):
        self._run_linear_example("example_kda", method="test_varlen")

    @pytest.mark.timeout(600)
    @skipIfRefEager("linear examples assert against their own reference")
    @skipIfNotCUDA()
    def test_linear_kda_varlen_cuda_graph(self):
        # The varlen forward reads cu_seqlens on the host only when it first sees
        # the tensor (its validation and chunk tables are built together, cached
        # by identity), so a warmed-up forward holds no device-to-host sync and a
        # CUDA graph captures it; a fresh, malformed vector still raises.
        import dataclasses

        from helion._testing import linear_attention_harness as harness_mod

        HARNESS = import_example("linear.example_kda").HARNESS

        self._skip_linear_engine_autotune()
        torch.manual_seed(42)
        B, H, T, D, DV = harness_mod.VARLEN_TEST_SHAPE
        inputs = HARNESS.make_inputs(
            B,
            H,
            T,
            D,
            DV,
            dtype=harness_mod.DTYPE,
            device=DEVICE,
            varlen=True,
            varlen_lengths=harness_mod.VARLEN_TEST_LENGTHS,
        )
        C = harness_mod.TEST_C
        eager = HARNESS.helion_fwd(inputs, C).clone()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            HARNESS.helion_fwd(inputs, C)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = HARNESS.helion_fwd(inputs, C)
        captured.zero_()
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(captured, eager, rtol=0, atol=0)

        cu_seqlens = inputs.preamble["cu_seqlens"]

        def with_cu_seqlens(vector: torch.Tensor) -> torch.Tensor:
            preamble = {**inputs.preamble, "cu_seqlens": vector}
            return HARNESS.helion_fwd(dataclasses.replace(inputs, preamble=preamble), C)

        short = cu_seqlens.clone()
        short[-1] -= 1
        with pytest.raises(ValueError, match="must end at"):
            with_cu_seqlens(short)
        flat = cu_seqlens.clone()
        flat[1] = flat[2]
        with pytest.raises(ValueError, match="strictly increase"):
            with_cu_seqlens(flat)

    # ── Monkey-patch tests: plug our engine into FLA layers ──

    def _linear_attn_monkeypatch_test(
        self,
        variant,
        make_layer,
        seq_len,
        fla_mod,
        fla_attr,
        preprocess=None,
        dtype=torch.bfloat16,
    ):
        from helion._testing.linear_attention_utils import head_to_time_first as _tf
        from helion.experimental.linear_attention import get_helion_fwd_kernel

        self._skip_linear_engine_autotune()
        helion_fwd = get_helion_fwd_kernel(variant)
        engine_calls = [0]

        def _our_chunk(
            q, k, v, g=None, beta=None, scale=None, use_qk_l2norm_in_kernel=False, **kw
        ):
            engine_calls[0] += 1
            if scale is None:
                scale = q.shape[-1] ** -0.5
            if use_qk_l2norm_in_kernel:
                q = F.normalize(q, p=2, dim=-1)
                k = F.normalize(k, p=2, dim=-1)
            if preprocess is not None:
                g, beta = preprocess(q, g, beta, kw)
            q_hf = _tf(q)
            k_hf = _tf(k)
            v_hf = _tf(v)
            g_hf = _tf(g) if g is not None else None
            beta_hf = _tf(beta) if beta is not None else None
            o_hf = helion_fwd(q_hf, k_hf, v_hf, g_hf, beta_hf, C=64, scale=scale)
            assert isinstance(o_hf, torch.Tensor)
            return _tf(o_hf), None

        # Seed before the layer initializes its weights, so that the
        # tolerances below do not depend on what ran before this test.
        torch.manual_seed(42)
        layer = make_layer().cuda().to(dtype)
        hidden = torch.randn(2, seq_len, 256, device=DEVICE, dtype=dtype)

        # Reference
        h_ref = hidden.detach().clone().requires_grad_(True)
        out_ref, _, _ = layer(h_ref)
        out_ref.sum().backward()
        grad_ref = h_ref.grad.clone()

        # Ours
        orig = getattr(fla_mod, fla_attr)
        setattr(fla_mod, fla_attr, _our_chunk)
        try:
            h_ours = hidden.detach().clone().requires_grad_(True)
            out_ours, _, _ = layer(h_ours)
            out_ours.sum().backward()
            grad_ours = h_ours.grad.clone()
        finally:
            setattr(fla_mod, fla_attr, orig)

        label = variant.name
        # FLA's layers pick their kernel by mode and sequence length (GLA's
        # takes fused_recurrent for 64 tokens or fewer): the comparison
        # below only tests the engine if the layer called the patched chunk
        # function.
        self.assertGreater(
            engine_calls[0], 0, f"{label}: the layer did not call {fla_attr}"
        )
        fwd_err = (
            out_ours.float() - out_ref.float()
        ).norm() / out_ref.float().norm().clamp(min=1e-8)
        bwd_err = (
            grad_ours.float() - grad_ref.float()
        ).norm() / grad_ref.float().norm().clamp(min=1e-8)
        # (assertGreater: ref-eager mode counts it, not assertLess)
        self.assertGreater(
            0.05, fwd_err.item(), f"{label} monkeypatch fwd error: {fwd_err}"
        )
        self.assertGreater(
            0.10, bwd_err.item(), f"{label} monkeypatch bwd error: {bwd_err}"
        )

    @pytest.mark.timeout(600)
    @skipIfFn(
        lambda: DEVICE.type != "cuda",
        "the FLA layer is moved to a CUDA device (make_layer().cuda())",
    )
    def test_linear_monkeypatch_gla(self):
        """Monkey-patch FLA's GatedLinearAttention to use our engine, verify fwd+bwd."""
        from helion.experimental.linear_attention import LinearAttentionVariant

        try:
            import fla.layers.gla as _fla_gla_mod
            from fla.layers.gla import GatedLinearAttention
        except ImportError:
            self.skipTest("fla not installed")

        self._linear_attn_monkeypatch_test(
            LinearAttentionVariant.FULL_GLA,
            lambda: GatedLinearAttention(
                hidden_size=256,
                num_heads=4,
                expand_k=0.5,
                expand_v=1.0,
                use_short_conv=False,
                use_output_gate=True,
                fuse_norm=True,
            ),
            seq_len=128,
            fla_mod=_fla_gla_mod,
            fla_attr="chunk_gla",
            dtype=torch.float32,
        )

    @pytest.mark.timeout(600)
    @skipIfFn(
        lambda: DEVICE.type != "cuda",
        "the FLA layer is moved to a CUDA device (make_layer().cuda())",
    )
    def test_linear_monkeypatch_delta_rule(self):
        """Monkey-patch FLA's DeltaNet to use our engine, verify fwd+bwd."""
        from helion.experimental.linear_attention import LinearAttentionVariant

        try:
            import fla.layers.delta_net as _fla_dn_mod
            from fla.layers.delta_net import DeltaNet
        except ImportError:
            self.skipTest("fla not installed")

        # FLA's DeltaNet has no decay; our delta twin needs an explicit zero g.
        def preprocess(q, g, beta, kw):
            g = torch.zeros_like(beta)
            return g, beta

        self._linear_attn_monkeypatch_test(
            LinearAttentionVariant.DELTA_RULE,
            lambda: DeltaNet(
                hidden_size=256,
                num_heads=4,
                expand_k=1.0,
                expand_v=1.0,
                use_short_conv=True,
                qk_norm="l2",
                use_gate=False,
                use_beta=True,
            ),
            seq_len=128,
            fla_mod=_fla_dn_mod,
            fla_attr="chunk_delta_rule",
            preprocess=preprocess,
        )

    @pytest.mark.timeout(600)
    @skipIfFn(
        lambda: DEVICE.type != "cuda",
        "the FLA layer is moved to a CUDA device (make_layer().cuda())",
    )
    def test_linear_monkeypatch_gated_delta_rule(self):
        """Monkey-patch FLA's GatedDeltaNet to use our engine, verify fwd+bwd."""
        from helion.experimental.linear_attention import LinearAttentionVariant

        try:
            import fla.layers.gated_deltanet as _fla_gdn_mod
            from fla.layers.gated_deltanet import GatedDeltaNet
        except ImportError:
            self.skipTest("fla not installed")

        # FLA folds the gate/beta activations into its kernel (use_gate_in_kernel /
        # use_beta_sigmoid_in_kernel); our engine wants a per-timestep log-decay and
        # an activated beta, so reproduce FLA's elementwise transforms here.
        def preprocess(q, g, beta, kw):
            if kw.get("use_gate_in_kernel", False):
                A_log, dt_bias = kw["A_log"], kw.get("dt_bias")
                # gate == FLA naive_gdn_gate (fla/ops/gated_delta_rule/gate.py):
                # https://github.com/fla-org/flash-linear-attention/blob/6bd90692588c81fe102ee6e12ac70686359658a2/fla/ops/gated_delta_rule/gate.py#L20
                g = g.float()
                g = g + dt_bias.float() if dt_bias is not None else g
                g = -A_log.float().exp() * F.softplus(g)
            # beta == FLA fused_beta_sigmoid, scale=2 if allow_neg_eigval else 1
            # (fla/ops/gated_delta_rule/chunk.py, use_beta_sigmoid_in_kernel branch):
            # https://github.com/fla-org/flash-linear-attention/blob/6bd90692588c81fe102ee6e12ac70686359658a2/fla/ops/gated_delta_rule/chunk.py#L286
            if kw.get("use_beta_sigmoid_in_kernel", False):
                scale = 2.0 if kw.get("allow_neg_eigval") else 1.0
                beta = scale * torch.sigmoid(beta.float())
            # Older FLA versions activate these inputs in the layer itself.
            return g, beta

        self._linear_attn_monkeypatch_test(
            LinearAttentionVariant.GATED_DELTA_RULE,
            lambda: GatedDeltaNet(
                hidden_size=256,
                num_heads=4,
                expand_k=1.0,
                expand_v=1.0,
                use_short_conv=True,
                qk_norm="l2",
                use_gate=False,
                use_beta=True,
            ),
            seq_len=128,
            fla_mod=_fla_gdn_mod,
            fla_attr="chunk_gated_delta_rule",
            preprocess=preprocess,
        )

    @pytest.mark.timeout(600)
    @skipIfFn(
        lambda: DEVICE.type != "cuda",
        "the FLA layer is moved to a CUDA device (make_layer().cuda())",
    )
    def test_linear_monkeypatch_simple_gla(self):
        """Monkey-patch FLA's SimpleGatedLinearAttention to use our engine."""
        from helion.experimental.linear_attention import LinearAttentionVariant

        try:
            import fla.layers.simple_gla as _fla_sgla_mod
            from fla.layers.simple_gla import SimpleGatedLinearAttention
        except ImportError:
            self.skipTest("fla not installed")

        self._linear_attn_monkeypatch_test(
            LinearAttentionVariant.SIMPLE_GLA,
            lambda: SimpleGatedLinearAttention(
                hidden_size=256,
                num_heads=4,
                expand_k=1.0,
                expand_v=1.0,
                use_short_conv=False,
                fuse_norm=True,
            ),
            seq_len=64,
            fla_mod=_fla_sgla_mod,
            fla_attr="chunk_simple_gla",
        )

    @onlyBackends(["triton"])
    def test_grouped_gemm_capacity(self):
        # Forward kernel of the padded-capacity grouped GEMM example
        # (examples/grouped_gemm_capacity.py); the host wrapper's guards are
        # covered in test/test_grouped_gemm_capacity.py.
        torch.manual_seed(0)
        counts = [40, 64, 0, 30]  # includes a full group and an empty group
        cap = 64
        K, N = 64, 64
        dtype = torch.bfloat16
        group_A = [torch.randn(rows, K, device=DEVICE, dtype=dtype) for rows in counts]
        starts = [0]
        for rows in counts:
            starts.append(starts[-1] + rows)
        group_offsets = torch.tensor(starts, device=DEVICE, dtype=torch.int32)
        A_packed = torch.cat(group_A, dim=0).contiguous()
        for trans_b in (True, False):
            with self.subTest(trans_b=trans_b):
                shape = (len(counts), N, K) if trans_b else (len(counts), K, N)
                W = torch.randn(*shape, device=DEVICE, dtype=dtype) * 0.05
                expected = torch.cat(
                    [a @ (W[i].T if trans_b else W[i]) for i, a in enumerate(group_A)],
                    dim=0,
                )
                check_example(
                    "grouped_gemm_capacity",
                    # block_m pinned to cap: the kernel asserts it divides.
                    (A_packed, W, group_offsets, cap, cap, trans_b),
                    expected,
                    fn_name="gg_capacity_fwd",
                )


instantiate_parametrized_tests(TestExamples)


if __name__ == "__main__":
    unittest.main()
