from __future__ import annotations

import locale
import operator
import os
import unittest
from unittest.mock import patch

import pytest
import torch
from torch._inductor.codecache import PyCodeCache
from torch.fx.experimental.proxy_tensor import make_fx

import helion
from helion._testing import DEVICE
from helion._testing import RefEagerTestDisabled
from helion._testing import TestCase
from helion._testing import import_example
from helion._testing import onlyBackends
from helion._testing import skipIfCute
from helion._testing import skipIfMTIA
from helion._testing import skipIfRocm
from helion._testing import skipIfXPU
from helion._testing.autodiff_shapes import ALIAS_SHAPE_CASES
from helion._testing.autodiff_shapes import TRITON_ONLY_ALIAS_SHAPE_CASES
from helion._testing.autodiff_shapes import alias_shape_backward
from helion._testing.autodiff_shapes import alias_shape_case
from helion.autotuner.effort_profile import _PROFILES
from helion.autotuner.effort_profile import AutotuneEffortProfile
from helion.autotuner.effort_profile import DifferentialEvolutionConfig
from helion.autotuner.effort_profile import PatternSearchConfig
from helion.autotuner.effort_profile import RandomSearchConfig
from helion.experimental.autodiff import FXToHelionConverter
from helion.experimental.autodiff import InputMapping
from helion.experimental.autodiff import differentiate_graph
import helion.language as hl

# Triton writes its generated launcher source with the process locale encoding;
# force a UTF-8 locale so a non-UTF-8 worker doesn't fail to encode non-ASCII bytes.
for _utf8_locale in ("C.UTF-8", "en_US.UTF-8", "C.utf8", "en_US.utf8"):
    try:
        locale.setlocale(locale.LC_CTYPE, _utf8_locale)
        break
    except locale.Error:
        continue


def _right_projection(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return b + 0.0


@skipIfMTIA("autodiff not tested on MTIA")
@onlyBackends(["triton", "cute"])
class TestAutodiff(RefEagerTestDisabled, TestCase):
    def test_aliased_shape_branches_replay(self):
        self._check_alias_shape_replay(ALIAS_SHAPE_CASES)

    @onlyBackends(["triton"])
    def test_literal_singleton_expand_replay(self):
        # The separate CuTe multidimensional-reduction limitation is unchanged.
        self._check_alias_shape_replay(TRITON_ONLY_ALIAS_SHAPE_CASES)

    def _check_alias_shape_replay(self, cases):
        for case in cases:
            with self.subTest(case=case):
                forward, inputs, _blocks = alias_shape_case(case, DEVICE)
                outputs = forward(*inputs)
                gradients = tuple(torch.randn_like(value) for value in outputs)
                _graph, _converter, module, _source = alias_shape_backward(
                    forward, inputs, outputs
                )
                module.backward_kernel.settings.autotune_effort = "none"
                for replay in range(2):
                    actual = module.backward_kernel(*gradients, *inputs)
                    if len(inputs) == 1:
                        actual = (actual,)
                    reference_inputs = tuple(
                        value.detach().clone().requires_grad_(value.is_floating_point())
                        for value in inputs
                    )
                    torch.autograd.backward(forward(*reference_inputs), gradients)
                    for value, reference in zip(actual, reference_inputs, strict=True):
                        if reference.is_floating_point():
                            torch.testing.assert_close(
                                value, reference.grad, rtol=1e-5, atol=1e-5
                            )
                    if replay == 0:
                        inputs[0].neg_().add_(0.375)
                        if len(inputs) == 2 and inputs[1].ndim != 0:
                            if inputs[1].is_floating_point():
                                inputs[1].mul_(-0.75).add_(0.125)
                            else:
                                inputs[1].logical_not_()
                        gradients[0].mul_(-0.5)

    def _check_backward(
        self,
        kernel_fn,
        pytorch_fn,
        n_inputs,
        shape=(128,),
        grad_shape=None,
        autotune=False,
        autotune_effort="none",
        rtol=1e-5,
        atol=1e-5,
        inputs_fn=None,
    ):
        """
        Validate helion.experimental.backward against PyTorch autograd.

        ``inputs_fn`` overrides the default randn input factory (callable
        returning a list of tensors). ``rtol``/``atol`` configure the
        tolerance passed to ``torch.testing.assert_close``.

        Returns (helion_code, triton_code) for additional assertions.
        """
        # Deterministic inputs: the tf32 matmul tests compare two different
        # accumulation orders under a tolerance that unseeded draws crossed
        # once in a while.
        torch.manual_seed(0)
        if inputs_fn is None:
            inputs = [
                torch.randn(*shape, device=DEVICE, dtype=torch.float32)
                for _ in range(n_inputs)
            ]
        else:
            inputs = inputs_fn()
        if grad_shape is None:
            grad_shape = shape
        grad_out = torch.randn(*grad_shape, device=DEVICE, dtype=torch.float32)

        # Pin the forward call to "none": ``autotune_effort`` targets the
        # backward kernel (helion.experimental.backward applies it itself), and
        # imported example kernels would otherwise autotune here.
        kernel_fn.settings.autotune_effort = "none"
        kernel_fn(*[inp.clone() for inp in inputs])
        result = helion.experimental.backward(
            kernel_fn,
            grad_out,
            *inputs,
            return_code=True,
            autotune=autotune,
            autotune_effort=autotune_effort,
        )
        grads, helion_code, triton_code = result

        inputs_pt = [inp.requires_grad_(True) for inp in inputs]
        pytorch_fn(*inputs_pt).backward(grad_out)

        if isinstance(grads, tuple):
            for i, inp_pt in enumerate(inputs_pt):
                torch.testing.assert_close(grads[i], inp_pt.grad, rtol=rtol, atol=atol)
        else:
            torch.testing.assert_close(grads, inputs_pt[0].grad, rtol=rtol, atol=atol)

        self.assertIn("backward_kernel", helion_code)

        return helion_code, triton_code

    def test_reverse_cumsum_preserves_suffixes(self):
        @helion.kernel(autotune_effort="none")
        def rows(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for r in hl.tile(x.size(0)):
                out[r, :] = torch.cumsum(x[r, :], dim=-1)
            return out

        @helion.kernel(autotune_effort="none")
        def columns(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for c in hl.tile(x.size(1)):
                out[:, c] = torch.cumsum(x[:, c], dim=0)
            return out

        for kernel, dim, dtype, reference in (
            (rows, -1, torch.float32, lambda t: (t.cumsum(-1),)),
            (columns, 0, torch.bfloat16, lambda t: (t.cumsum(0),)),
        ):
            with self.subTest(dim=dim, dtype=dtype):
                g = torch.ones(11, 37, device=DEVICE, dtype=dtype)
                g[0, 0] = float("nan")
                g[1, 0] = float("inf")
                g[2, 0] = 1e20
                if dim == 0:
                    g = g.T.contiguous()
                x = torch.ones_like(g)
                expected = g.flip([dim]).cumsum(dim).flip([dim])
                forward = make_fx(reference)(x)
                graph = differentiate_graph(forward.graph, (x,))
                (fx_grad,) = torch.fx.GraphModule({}, graph)(g)
                torch.testing.assert_close(fx_grad, expected, equal_nan=True)
                kernel(x)
                grad = helion.experimental.backward(
                    kernel, g, x, autotune=False, autotune_effort="none"
                )
                torch.testing.assert_close(grad, expected, equal_nan=True)

    def test_cumsum_and_reduction_use_two_full_axes(self):
        @helion.kernel(autotune_effort="none")
        def kernel(x: torch.Tensor) -> torch.Tensor:
            out = x.new_empty([x.size(0), x.size(1)])
            for r in hl.tile(x.size(0)):
                out[r, :] = torch.cumsum(x[r, :, :], dim=1).sum(2)
            return out

        @helion.kernel(autotune_effort="none")
        def after(x: torch.Tensor) -> torch.Tensor:
            out = x.new_empty([x.size(0), x.size(2)])
            for r in hl.tile(x.size(0)):
                values = x[r, :, :].sum(1).unsqueeze(-1)
                out[r, :] = torch.cumsum(values, dim=1).squeeze(-1)
            return out

        # Both gradients broadcast the same suffix sums. Eager accumulates
        # them in different orders for the two layouts, so use a double
        # reference for the generated hl.cumsum(..., reverse=True) in both.
        self._check_backward(
            after,
            lambda t: t.double().sum(1).cumsum(1),
            1,
            shape=(8, 4, 513),
            grad_shape=(8, 513),
        )
        self._check_backward(
            kernel,
            lambda t: t.double().cumsum(1).sum(2),
            1,
            shape=(8, 513, 4),
            grad_shape=(8, 513),
        )

    @skipIfCute("CuTe refuses a forward scan over the matmul accumulator's block id")
    def test_cumsum_after_inner_loop(self):
        @helion.kernel(autotune_effort="none")
        def kernel(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            m, k = a.shape
            n = hl.specialize(b.size(1))
            out = torch.empty([m, n], device=a.device, dtype=a.dtype)
            for r in hl.tile(m):
                acc = hl.zeros([r, n], dtype=torch.float32)
                for c in hl.tile(k):
                    acc = torch.addmm(acc, a[r, c], b[c, :])
                out[r, :] = torch.cumsum(acc, dim=1)
            return out

        # The reverse scan runs on the host before the backward tile loop.
        a = torch.ones(32, 64, device=DEVICE)
        b = torch.ones(64, 32, device=DEVICE)
        g = torch.ones_like(kernel(a, b))
        da, db = helion.experimental.backward(kernel, g, a, b)
        suffix = g.flip([1]).cumsum(1).flip([1])
        torch.testing.assert_close(da, suffix @ b.T)
        torch.testing.assert_close(db, a.T @ suffix)

    def test_cumsum_between_two_inner_loops(self):
        @helion.kernel(autotune_effort="none")
        def kernel(a: torch.Tensor, b: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
            m, k, n = a.shape
            out = torch.empty_like(x)
            for r in hl.tile(m):
                left = hl.zeros([r, n], dtype=a.dtype)
                for j in hl.tile(k, block_size=4):
                    left = left + a[r, j, :].sum(1)
                right = torch.cumsum(x[r, :], dim=1)
                for col in hl.tile(k, block_size=4):
                    right = right + b[r, col, :].sum(1)
                out[r, :] = left + right
            return out

        # Both loops survive, so the backward scans inside the device wrapper.
        a = torch.ones(4, 8, 16, device=DEVICE)
        b = torch.ones_like(a)
        x = torch.ones(4, 16, device=DEVICE)
        g = torch.ones_like(kernel(a, b, x))
        da, db, dx = helion.experimental.backward(kernel, g, a, b, x)
        torch.testing.assert_close(da, a)
        torch.testing.assert_close(db, b)
        torch.testing.assert_close(dx, g.flip([1]).cumsum(1).flip([1]))

    def test_cumsum_requires_an_add_over_a_whole_axis(self):
        @helion.kernel(autotune_effort="none")
        def reduced(x: torch.Tensor) -> torch.Tensor:
            out = x.new_empty([x.size(0)])
            for r in hl.tile(x.size(0)):
                out[r] = torch.cumsum(x[r, :], dim=1).sum(1)
            return out

        @helion.kernel(autotune_effort="none")
        def tiled(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for r, c in hl.tile(x.size(), block_size=[2, 4]):
                out[r, c] = torch.cumsum(x[r, c], dim=1)
            return out

        @helion.kernel(autotune_effort="none")
        def projection(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for r in hl.tile(x.size(0)):
                out[r, :] = hl.associative_scan(_right_projection, x[r, :], dim=1)
            return out

        x = torch.ones(8, 8, device=DEVICE)
        for kernel, reason in (
            (reduced, "aliased expand"),
            (tiled, "multiple forward tiles"),
            (projection, "both operands"),
        ):
            with self.subTest(reason=reason):
                g = torch.ones_like(kernel(x))
                with self.assertRaisesRegex(helion.exc.AutodiffNotSupported, reason):
                    helion.experimental.backward(kernel, g, x)

    @onlyBackends(["triton"])
    def test_untuned_wide_cumsum_gradient_sizes_the_row_tile(self):
        @helion.kernel(autotune_effort="none")
        def kernel(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for r in hl.tile(x.size(0)):
                out[r, :] = torch.cumsum(x[r, :], dim=1)
            return out

        x = torch.ones(2048, 1024, device=DEVICE)
        grad = torch.ones_like(kernel(x))
        dx = helion.experimental.backward(kernel, grad, x)
        torch.testing.assert_close(dx, grad.flip([1]).cumsum(1).flip([1]))
        # One row per program. With the generic default the program
        # would have to scan a tile of 32,768 elements.
        (entry,) = kernel.bind((x,))._backward_compiled_cache.values()
        self.assertEqual(entry[2]._config.block_sizes, [1])

    @onlyBackends(["triton"])
    def test_untuned_batched_cumsum_bounds_the_row_count(self):
        # Only the backward is under test. Compiling a 32 x 32 x 512
        # forward tile can time out in ptxas before the backward runs.
        @helion.kernel(config=helion.Config(block_sizes=[2, 1]))
        def kernel(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for i, j in hl.tile([x.size(0), x.size(1)]):
                out[i, j, :] = torch.cumsum(x[i, j, :], dim=2)
            return out

        x = torch.ones(32, 128, 512, device=DEVICE)
        g = torch.ones_like(kernel(x))
        dx = helion.experimental.backward(kernel, g, x)
        torch.testing.assert_close(dx, g.flip([2]).cumsum(2).flip([2]))
        (entry,) = kernel.bind((x,))._backward_compiled_cache.values()
        rows, batches = entry[2]._config.block_sizes
        self.assertLessEqual(rows * batches, 2)

    def test_transposed_cumsum_keeps_the_original_axis_whole(self):
        @helion.kernel(autotune_effort="none")
        def kernel(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for r in hl.tile(x.size(0)):
                value = x[r, :].transpose(0, 1)
                out[r, :] = torch.cumsum(value, dim=0).transpose(0, 1)
            return out

        # Axis extents cannot distinguish a square tile from its transpose.
        x = torch.ones(512, 512, device=DEVICE)
        g = torch.ones_like(kernel(x))
        dx = helion.experimental.backward(kernel, g, x)
        torch.testing.assert_close(dx, g.flip([1]).cumsum(1).flip([1]))

    @skipIfCute("CuTe refuses a reverse scan of a computed tile")
    def test_transposed_cumsum_through_views_and_broadcast(self):
        @helion.kernel(autotune_effort="none")
        def singleton(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for r in hl.tile(x.size(0)):
                value = x[r, :].transpose(0, 1)
                scan = torch.cumsum(value.unsqueeze(-1), dim=0)
                out[r, :] = scan.squeeze(-1).transpose(0, 1)
            return out

        @helion.kernel(autotune_effort="none")
        def masked(x: torch.Tensor, keep: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for r in hl.tile(x.size(0)):
                value = x[r, :].transpose(0, 1)
                scan = torch.where(keep[:, :], torch.cumsum(value, dim=0), 0)
                out[r, :] = scan.transpose(0, 1)
            return out

        @helion.kernel(autotune_effort="none")
        def reduced(x: torch.Tensor) -> torch.Tensor:
            out = x.new_empty([x.size(0)])
            for r in hl.tile(x.size(0)):
                value = x[r, :].transpose(0, 1)
                out[r] = torch.cumsum(value, dim=0).transpose(0, 1).sum(1)
            return out

        x = torch.ones(512, 512, device=DEVICE)
        with self.assertRaisesRegex(helion.exc.AutodiffNotSupported, "aliased expand"):
            helion.experimental.backward(reduced, torch.ones_like(reduced(x)), x)

        g = torch.ones_like(singleton(x))
        dx = helion.experimental.backward(singleton, g, x)
        torch.testing.assert_close(dx, g.flip([1]).cumsum(1).flip([1]))

        keep = torch.arange(x.size(1), device=DEVICE)[:, None] % 2 == 0
        g = torch.ones_like(masked(x, keep))
        dx, dkeep = helion.experimental.backward(masked, g, x, keep)
        torch.testing.assert_close(dkeep, torch.zeros_like(keep))
        expected = torch.where(keep.T, g, 0).flip([1]).cumsum(1).flip([1])
        torch.testing.assert_close(dx, expected)

    def test_split_gradient_sum_accumulates_in_fp32(self):
        @helion.kernel(autotune_effort="none")
        def kernel(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for r in hl.tile(x.size(0)):
                out[r, :] = torch.cumsum(x[r, :] + w[:, :], dim=1)
            return out

        for dtype in (torch.float16, torch.bfloat16):
            x = torch.ones(4096, 32, device=DEVICE, dtype=dtype)
            w = torch.ones(1, 32, device=DEVICE, dtype=dtype)
            g = torch.zeros_like(kernel(x, w))
            if dtype == torch.float16:
                g[:2, -1], g[-2:, -1] = 40000, -40000
            else:
                g[0, -1], g[1, -1], g[-1, -1] = 256, 1, -256
            _, dw = helion.experimental.backward(kernel, g, x, w)
            expected = g.float().flip([1]).cumsum(1).flip([1]).sum(0, keepdim=True)
            torch.testing.assert_close(dw, expected.to(dtype), rtol=0, atol=0)

    @skipIfCute("CuTe refuses a computed fragment through a bounded slice")
    def test_expand_broadcast_mask_in_a_reduction(self):
        def forward(value: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor]:
            counts = mask.expand(1, 2).sum(1, keepdim=True)
            return (torch.where(counts > 1, value, 0),)

        x = torch.randn(8, 16, device=DEVICE)
        mask = torch.ones(1, 1, dtype=torch.bool, device=DEVICE)
        inputs = (x, mask)
        _, _, module, _ = alias_shape_backward(forward, inputs, forward(*inputs))
        module.backward_kernel.settings.autotune_effort = "none"
        g = torch.randn_like(x)
        for flag in (True, False):
            mask.fill_(flag)
            result = module.backward_kernel(g, x, mask)
            torch.testing.assert_close(result[0], g if flag else torch.zeros_like(g))

    def test_cumsum_keeps_the_only_axis_whole(self):
        @helion.kernel(autotune_effort="none")
        def vector(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for r in hl.tile(x.size(0), block_size=4096):
                out[r] = torch.cumsum(x[r], dim=0)
            return out

        x = torch.ones(4096, device=DEVICE)
        g = torch.ones_like(vector(x))
        dx = helion.experimental.backward(vector, g, x)
        torch.testing.assert_close(dx, g.flip([0]).cumsum(0).flip([0]))

        @helion.kernel(autotune_effort="none")
        def matrix(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
            out = x.new_empty([x.size(0)])
            for r in hl.tile(x.size(0), block_size=8):
                out[r] = torch.cumsum(x[r, :].sum(1) + w[r], dim=0)
            return out

        self._check_backward(
            matrix,
            lambda t, w: (t.sum(1) + w).cumsum(0),
            2,
            inputs_fn=lambda: [
                torch.randn(8, 4, device=DEVICE),
                torch.randn(8, device=DEVICE),
            ],
            grad_shape=(8,),
        )

        @helion.kernel(autotune_effort="none")
        def scalar(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
            out = x.new_empty([x.size(0)])
            for r in hl.tile(x.size(0), block_size=8):
                out[r] = torch.cumsum(x[r, :].sum(1) + w[()], dim=0)
            return out

        self._check_backward(
            scalar,
            lambda t, w: (t.sum(1) + w).cumsum(0),
            2,
            inputs_fn=lambda: [
                torch.randn(8, 4, device=DEVICE),
                torch.randn((), device=DEVICE),
            ],
            grad_shape=(8,),
        )

    def test_cumsum_tiles_a_weight_gradient(self):
        @helion.kernel(autotune_effort="none")
        def kernel(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for r in hl.tile(x.size(0)):
                out[r, :] = torch.cumsum(x[r, :] + w[:], dim=1)
            return out

        # The whole matrix would exceed Triton's single-block element limit.
        x = torch.ones(4096, 512, device=DEVICE)
        w = torch.ones(512, device=DEVICE)
        g = torch.ones_like(kernel(x, w))
        dx, dw = helion.experimental.backward(kernel, g, x, w)
        expected = g.flip([1]).cumsum(1).flip([1])
        torch.testing.assert_close(dx, expected)
        torch.testing.assert_close(dw, expected.sum(0))

        @helion.kernel(autotune_effort="none")
        def broadcast(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for r in hl.tile(x.size(0)):
                out[r, :] = torch.cumsum(w[:, :] + x[r, :], dim=1)
            return out

        w_row = w[None, :]
        g = torch.ones_like(broadcast(x, w_row))
        dx, dw = helion.experimental.backward(broadcast, g, x, w_row)
        torch.testing.assert_close(dx, expected)
        torch.testing.assert_close(dw, expected.sum(0, keepdim=True))

    def test_cumsum_combines_partials_before_rounding(self):
        @helion.kernel(autotune_effort="none")
        def kernel(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for r in hl.tile(x.size(0)):
                out[r, :] = torch.cumsum(x[r, :] + w[:], dim=1)
            return out

        x = torch.ones(4096, 512, device=DEVICE)
        w = torch.ones(512, dtype=torch.bfloat16, device=DEVICE)
        # Rounding the first partial in BF16 would lose the residual.
        g = torch.zeros_like(kernel(x, w))
        g[0, -1] = 257
        g[-1, -1] = -256
        _, dw = helion.experimental.backward(kernel, g, x, w)
        torch.testing.assert_close(dw, w, rtol=0, atol=0)

    @skipIfCute("CuTe refuses the multi-axis sum over the scanned tile")
    def test_cumsum_with_a_scalar_weight(self):
        @helion.kernel(autotune_effort="none")
        def kernel(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for r in hl.tile(x.size(0)):
                out[r, :] = torch.cumsum(x[r, :] + 2.0 * w[()], dim=1)
            return out

        x = torch.ones(4096, 512, device=DEVICE)
        w = torch.ones((), device=DEVICE)
        g = torch.ones_like(kernel(x, w))
        _, dw = helion.experimental.backward(kernel, g, x, w)
        torch.testing.assert_close(dw, 2 * g.flip([1]).cumsum(1).sum())

    def test_broadcast_weight_gradient_without_scan(self):
        @helion.kernel(autotune_effort="none")
        def kernel(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for r in hl.tile(x.size(0)):
                out[r, :] = x[r, :] + w[:, :]
            return out

        self._check_backward(
            kernel,
            operator.add,
            2,
            inputs_fn=lambda: [
                torch.randn(128, 32, device=DEVICE),
                torch.randn(1, 32, device=DEVICE),
            ],
            grad_shape=(128, 32),
        )

    def test_split_gradient_combines_before_a_scale_and_squeeze(self):
        @helion.kernel(autotune_effort="none")
        def kernel(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for r in hl.tile(x.size(0)):
                out[r, :] = torch.cumsum(x[r, :] + 2.0 * w[:].unsqueeze(0), dim=1)
            return out

        x = torch.ones(4096, 512, device=DEVICE)
        w = torch.ones(512, device=DEVICE)
        g = torch.ones_like(kernel(x, w))
        _, dw = helion.experimental.backward(kernel, g, x, w)
        torch.testing.assert_close(dw, 2 * g.flip([1]).cumsum(1).flip([1]).sum(0))

        # The scale would overflow both partials before cancellation.
        g.zero_()
        g[0, -1], g[-1, -1] = 2e38, -2e38
        _, dw = helion.experimental.backward(kernel, g, x, w)
        torch.testing.assert_close(dw, torch.zeros_like(w), rtol=0, atol=0)

    def test_split_gradient_keeps_the_full_operand_and_rounds_once(self):
        @helion.kernel(autotune_effort="none")
        def kernel(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for r in hl.tile(x.size(0)):
                weight = w[:, :].float()
                values = x[r, :]
                out[r, :] = weight + values + values.sum(1, keepdim=True)
            return out

        x = torch.ones(128, 32, device=DEVICE)
        w = torch.ones(1, 32, dtype=torch.bfloat16, device=DEVICE)
        g = torch.zeros_like(kernel(x, w))
        g[0, -1], g[-1, -1] = 257, -256
        dx, dw = helion.experimental.backward(kernel, g, x, w)
        torch.testing.assert_close(dx, g + g.sum(1, keepdim=True))
        torch.testing.assert_close(
            dw, g.sum(0, keepdim=True).to(w.dtype), rtol=0, atol=0
        )

    def test_cumsum_preserves_an_intermediate_sum(self):
        @helion.kernel(autotune_effort="none")
        def kernel(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for c in hl.tile(512, block_size=512):
                v = x[:, c]
                out[:, c] = torch.cumsum(v + v.sum(1, keepdim=True), dim=0)
            return out

        x = torch.ones(4, 512, device=DEVICE)
        g = torch.ones_like(kernel(x))
        dx = helion.experimental.backward(kernel, g, x)
        h = g.flip([0]).cumsum(0).flip([0])
        torch.testing.assert_close(dx, h + h.sum(1, keepdim=True))

    @skipIfCute("CuTe refuses the forward scan of a computed matmul tile")
    def test_cumsum_over_matmul_columns(self):
        @helion.kernel(autotune_effort="none")
        def kernel(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
            out = x.new_empty([x.size(0), w.size(1)])
            for r in hl.tile(x.size(0)):
                out[r, :] = torch.cumsum(x[r, :] @ w[:, :], dim=1)
            return out

        x = torch.ones(64, 48, device=DEVICE)
        w = torch.ones(48, 32, device=DEVICE)
        g = torch.ones_like(kernel(x, w))
        dx, dw = helion.experimental.backward(kernel, g, x, w)
        h = g.flip([1]).cumsum(1).flip([1])
        torch.testing.assert_close(dx, h @ w.T)
        torch.testing.assert_close(dw, x.T @ h)

    def test_cumsum_over_a_singleton_view(self):
        @helion.kernel(autotune_effort="none")
        def kernel(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for r in hl.tile(x.size(0)):
                out[r, :] = torch.cumsum(x[r, :].unsqueeze(-1), dim=1).squeeze(-1)
            return out

        self._check_backward(kernel, lambda x: x.cumsum(1), 1, shape=(8, 32))

    def test_dynamic_cumsum_checks_the_current_width(self):
        @helion.kernel(autotune_effort="none", static_shapes=False)
        def tiled(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for r, c in hl.tile(x.size(), block_size=[2, 8]):
                out[r, c] = torch.cumsum(x[r, c], dim=1)
            return out

        @helion.kernel(autotune_effort="none")
        def by_arg(x: torch.Tensor, half_width: int) -> torch.Tensor:
            out = torch.empty_like(x)
            for r, c in hl.tile([x.size(0), 2 * half_width], block_size=[2, 8]):
                out[r, c] = torch.cumsum(x[r, c], dim=1)
            return out

        # A scalar argument is symbolic even with static tensor shapes.
        for width in (8, 16, 8):
            x = torch.ones(8, width, device=DEVICE)
            for kernel, args in ((tiled, (x,)), (by_arg, (x, width // 2))):
                with self.subTest(width=width, kernel=kernel.fn.__name__):
                    g = torch.ones_like(kernel(*args))
                    if width == 8:
                        dx = helion.experimental.backward(kernel, g, *args)
                        torch.testing.assert_close(dx, g.flip([1]).cumsum(1).flip([1]))
                    else:
                        with self.assertRaisesRegex(
                            helion.exc.AutodiffNotSupported, "multiple forward tiles"
                        ):
                            helion.experimental.backward(kernel, g, *args)

    def test_add(self):
        @helion.kernel(autotune_effort="none")
        def kernel(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            x, y = torch.broadcast_tensors(x, y)
            out = torch.empty_like(x)
            for tile in hl.tile(x.shape):
                out[tile] = x[tile] + y[tile]
            return out

        self._check_backward(kernel, operator.add, 2)

    def test_mul(self):
        @helion.kernel(autotune_effort="none")
        def kernel(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            x, y = torch.broadcast_tensors(x, y)
            out = torch.empty_like(x)
            for tile in hl.tile(x.shape):
                out[tile] = x[tile] * y[tile]
            return out

        self._check_backward(kernel, operator.mul, 2)

    def test_sub(self):
        @helion.kernel(autotune_effort="none")
        def kernel(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            x, y = torch.broadcast_tensors(x, y)
            out = torch.empty_like(x)
            for tile in hl.tile(x.shape):
                out[tile] = x[tile] - y[tile]
            return out

        self._check_backward(kernel, operator.sub, 2)

    def test_fma(self):
        @helion.kernel(autotune_effort="none")
        def kernel(x: torch.Tensor, y: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
            x, y, z = torch.broadcast_tensors(x, y, z)
            out = torch.empty_like(x)
            for tile in hl.tile(x.shape):
                out[tile] = x[tile] * y[tile] + z[tile]
            return out

        self._check_backward(kernel, lambda x, y, z: x * y + z, 3)

    def test_x_squared(self):
        @helion.kernel(autotune_effort="none")
        def kernel(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.shape):
                out[tile] = x[tile] * x[tile]
            return out

        self._check_backward(kernel, lambda x: x * x, 1)

    def test_sum_of_products(self):
        @helion.kernel(autotune_effort="none")
        def kernel(x: torch.Tensor, y: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
            x, y, z = torch.broadcast_tensors(x, y, z)
            out = torch.empty_like(x)
            for tile in hl.tile(x.shape):
                out[tile] = x[tile] * y[tile] + y[tile] * z[tile]
            return out

        self._check_backward(kernel, lambda x, y, z: x * y + y * z, 3)

    def test_triple_mul(self):
        @helion.kernel(autotune_effort="none")
        def kernel(x: torch.Tensor, y: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
            x, y, z = torch.broadcast_tensors(x, y, z)
            out = torch.empty_like(x)
            for tile in hl.tile(x.shape):
                out[tile] = x[tile] * y[tile] * z[tile]
            return out

        self._check_backward(kernel, lambda x, y, z: x * y * z, 3)

    def test_sin(self):
        @helion.kernel(autotune_effort="none")
        def kernel(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.shape):
                out[tile] = torch.sin(x[tile])
            return out

        self._check_backward(kernel, lambda x: torch.sin(x), 1)

    def test_exp(self):
        @helion.kernel(autotune_effort="none")
        def kernel(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.shape):
                out[tile] = torch.exp(x[tile])
            return out

        self._check_backward(kernel, lambda x: torch.exp(x), 1)

    def test_relu(self):
        @helion.kernel(autotune_effort="none")
        def kernel(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.shape):
                out[tile] = torch.relu(x[tile])
            return out

        self._check_backward(kernel, lambda x: torch.relu(x), 1)

    def test_log(self):
        @helion.kernel(autotune_effort="none")
        def kernel(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.shape):
                out[tile] = torch.log(x[tile])
            return out

        self._check_backward(kernel, lambda x: torch.log(x), 1)

    def test_tanh(self):
        @helion.kernel(autotune_effort="none")
        def kernel(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.shape):
                out[tile] = torch.tanh(x[tile])
            return out

        self._check_backward(kernel, lambda x: torch.tanh(x), 1)

    def test_sigmoid(self):
        @helion.kernel(autotune_effort="none")
        def kernel(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.shape):
                out[tile] = torch.sigmoid(x[tile])
            return out

        self._check_backward(kernel, lambda x: torch.sigmoid(x), 1)

    def test_sin_cos(self):
        @helion.kernel(autotune_effort="none")
        def kernel(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.shape):
                out[tile] = torch.sin(x[tile]) * torch.cos(x[tile])
            return out

        self._check_backward(kernel, lambda x: torch.sin(x) * torch.cos(x), 1)

    def test_exp_sin(self):
        @helion.kernel(autotune_effort="none")
        def kernel(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.shape):
                out[tile] = torch.exp(torch.sin(x[tile]))
            return out

        self._check_backward(kernel, lambda x: torch.exp(torch.sin(x)), 1)

    def test_x_times_sin(self):
        @helion.kernel(autotune_effort="none")
        def kernel(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.shape):
                out[tile] = x[tile] * torch.sin(x[tile])
            return out

        self._check_backward(kernel, lambda x: x * torch.sin(x), 1)

    def test_sin_squared(self):
        @helion.kernel(autotune_effort="none")
        def kernel(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.shape):
                sin_x = torch.sin(x[tile])
                out[tile] = sin_x * sin_x
            return out

        self._check_backward(kernel, lambda x: torch.sin(x) ** 2, 1)

    def test_softplus(self):
        @helion.kernel(autotune_effort="none")
        def kernel(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.shape):
                out[tile] = torch.log(1.0 + torch.exp(x[tile]))
            return out

        self._check_backward(kernel, lambda x: torch.log(1.0 + torch.exp(x)), 1)

    def test_exp_x_sin_y(self):
        @helion.kernel(autotune_effort="none")
        def kernel(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            x, y = torch.broadcast_tensors(x, y)
            out = torch.empty_like(x)
            for tile in hl.tile(x.shape):
                out[tile] = torch.exp(x[tile]) * torch.sin(y[tile])
            return out

        self._check_backward(kernel, lambda x, y: torch.exp(x) * torch.sin(y), 2)

    def test_sin_x_cos_y(self):
        @helion.kernel(autotune_effort="none")
        def kernel(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            x, y = torch.broadcast_tensors(x, y)
            out = torch.empty_like(x)
            for tile in hl.tile(x.shape):
                out[tile] = torch.sin(x[tile]) + torch.cos(y[tile])
            return out

        self._check_backward(kernel, lambda x, y: torch.sin(x) + torch.cos(y), 2)

    def test_backward_cache(self):
        @helion.kernel(autotune_effort="none")
        def kernel(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            x, y = torch.broadcast_tensors(x, y)
            out = torch.empty_like(x)
            for tile in hl.tile(x.shape):
                out[tile] = x[tile] * y[tile]
            return out

        x = torch.randn(64, device=DEVICE, dtype=torch.float32)
        y = torch.randn(64, device=DEVICE, dtype=torch.float32)
        grad_out = torch.randn(64, device=DEVICE, dtype=torch.float32)

        kernel(x.clone(), y.clone())
        helion.experimental.backward(kernel, grad_out, x, y)

        # Second call should hit the compiled cache on bound
        bound = kernel.bind((x, y))
        self.assertTrue(getattr(bound, "_backward_compiled_cache", None))
        helion.experimental.backward(kernel, grad_out, x, y)

    def test_load_store_load_pattern(self):
        @helion.kernel(autotune_effort="none")
        def load_store_load(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.shape):
                val1 = x[tile]  # load x (original)
                x[tile] = val1 * 2  # store 2*x back to x
                val2 = x[tile]  # load x (should get 2*x)
                out[tile] = torch.sin(val2)  # compute sin(2*x)
            return out

        self._check_backward(load_store_load, lambda x: torch.sin(x * 2), 1)

    def test_matmul_multi_tile_loops(self):
        @helion.kernel(autotune_effort="none")
        def kernel(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            m, k = a.shape
            _, n = b.shape
            out = torch.empty(
                [m, n],
                dtype=torch.promote_types(a.dtype, b.dtype),
                device=a.device,
            )
            for tile_m, tile_n in hl.tile([m, n]):
                acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
                for tile_k in hl.tile(k):
                    acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
                out[tile_m, tile_n] = acc
            return out

        self._check_backward(
            kernel,
            operator.matmul,
            2,
            shape=(32, 32),
            inputs_fn=lambda: [
                torch.randn(32, 64, device=DEVICE, dtype=torch.float32),
                torch.randn(64, 32, device=DEVICE, dtype=torch.float32),
            ],
            rtol=1e-2,
            atol=1e-2,
        )

    def test_unchanged_scan_carry_is_not_written_back(self):
        # The scan-hop backward of a multi-tile-loop matmul carries grad_out
        # unchanged (the combine_fn returns a clone of it); the generated
        # kernel loads the carry each step but must not store it back.
        @helion.kernel(autotune_effort="none")
        def kernel(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            m, k = a.shape
            _, n = b.shape
            out = torch.empty([m, n], dtype=a.dtype, device=a.device)
            for tile_m, tile_n in hl.tile([m, n]):
                acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
                for tile_k in hl.tile(k):
                    acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
                out[tile_m, tile_n] = acc
            return out

        helion_code, _ = self._check_backward(
            kernel,
            operator.matmul,
            2,
            shape=(32, 32),
            inputs_fn=lambda: [
                torch.randn(32, 64, device=DEVICE, dtype=torch.float32),
                torch.randn(64, 32, device=DEVICE, dtype=torch.float32),
            ],
            rtol=1e-2,
            atol=1e-2,
        )
        self.assertRegex(helion_code, r"cur_carry_\d+ = carry_\d+\[:, :\]")
        self.assertNotRegex(helion_code, r"\bcarry_\d+\[:, :\] = ")

    def test_single_loop_matmul(self):
        # A matmul fused into a *single* tile loop (the weight `w` is loaded
        # fully). Its backward must tile only `m`, keep `w` whole, and accumulate
        # grad_w across tiles (split-reduction) — not block-slice `w`.
        @helion.kernel(autotune_effort="none", static_shapes=True)
        def kernel(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
            m, _k = x.size()
            _, n = w.size()
            out = torch.empty([m, n], dtype=torch.float32, device=x.device)
            for tile_m in hl.tile(m):
                out[tile_m, :] = x[tile_m, :] @ w[:, :]
            return out

        self._check_backward(
            kernel,
            operator.matmul,
            2,
            shape=(64, 32),
            inputs_fn=lambda: [
                torch.randn(64, 48, device=DEVICE, dtype=torch.float32),
                torch.randn(48, 32, device=DEVICE, dtype=torch.float32),
            ],
            rtol=1e-2,
            atol=1e-2,
        )

    @skipIfCute("CuTe refuses a reverse scan of the computed matmul tile")
    def test_cumsum_before_square_matmul(self):
        @helion.kernel(autotune_effort="none")
        def kernel(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
            out = x.new_empty([x.size(0), w.size(1)])
            for r in hl.tile(x.size(0)):
                out[r, :] = torch.cumsum(x[r, :], dim=1) @ w[:, :]
            return out

        # The reverse scan consumes a square grad_out @ w.T. Its
        # contraction axis remains known even with equal extents.
        # Use exactly representable values even on the TF32 dot path.
        x = torch.randint(-2, 3, (64, 64), device=DEVICE).float()
        w = torch.randint(-2, 3, (64, 32), device=DEVICE).float()
        g = torch.randint_like(kernel(x, w), -2, 3)
        dx, dw = helion.experimental.backward(kernel, g, x, w)
        upstream = g @ w.T
        torch.testing.assert_close(dx, upstream.flip([1]).cumsum(1).flip([1]))
        torch.testing.assert_close(dw, x.cumsum(1).T @ g)

    @onlyBackends(["tileir"])
    def test_tileir_scans_of_both_matmul_inputs(self):
        @helion.kernel(autotune_effort="none")
        def kernel(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
            out = x.new_empty([x.size(0), w.size(1)])
            for r in hl.tile(x.size(0)):
                left = torch.relu(torch.cumsum(x[r, :], dim=1))
                out[r, :] = left @ torch.cumsum(w[:, :], dim=1)
            return out

        # A pointwise op separates the row product from its scan. The
        # shared weight has the same shape, but its gradient reduces rows.
        x = torch.randint(-2, 3, (64, 64), device=DEVICE).float()
        w = torch.randint_like(x, -2, 3)
        g = torch.randint_like(kernel(x, w), -2, 3)
        actual = helion.experimental.backward(kernel, g, x, w)
        a = x.detach().requires_grad_(True)
        b = w.detach().requires_grad_(True)
        expected = torch.autograd.grad(a.cumsum(1).relu() @ b.cumsum(1), (a, b), g)
        torch.testing.assert_close(actual, expected)
        # The cached host product must keep its traced FP32 dtype.
        x.fill_(1.0)
        w.fill_(256.0)
        g.fill_(256.0)
        with torch.autocast("cuda", dtype=torch.float16):
            dx, dw = helion.experimental.backward(kernel, g, x, w)
        a, b = x.detach().requires_grad_(True), w.detach().requires_grad_(True)
        expected = torch.autograd.grad(a.cumsum(1).relu() @ b.cumsum(1), (a, b), g)
        torch.testing.assert_close((dx, dw), expected)

    @onlyBackends(["tileir"])
    def test_tileir_materialized_weight_only_gradient(self):
        @helion.kernel(autotune_effort="none")
        def kernel(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
            out = w.new_empty([x.size(0), w.size(1)])
            for r in hl.tile(x.size(0)):
                out[r, :] = x[r, :].float() @ torch.cumsum(w[:, :], dim=1)
            return out

        x = torch.ones(64, 64, device=DEVICE, dtype=torch.int32)
        w = torch.ones(64, 32, device=DEVICE)
        g = torch.full_like(kernel(x, w), 2048.0)
        product = x.float().T @ g
        expected = product.flip(1).cumsum(1).flip(1)
        for enabled in (True, False):
            with torch.autocast("cuda", dtype=torch.float16, enabled=enabled):
                (dx, dw), _, triton_code = helion.experimental.backward(
                    kernel, g, x, w, return_code=True
                )
            self.assertEqual(triton_code, "")
            torch.testing.assert_close(dx, torch.zeros_like(x))
            torch.testing.assert_close(dw, expected)

    def test_single_loop_matmul_fused_pointwise(self):
        # Matmul fused with a (smooth) pointwise op in one tile loop — the grad
        # flows through the pointwise op into both matmul operands. A smooth op
        # (sigmoid) avoids relu's kink, which makes element-wise comparison flaky.
        @helion.kernel(autotune_effort="none", static_shapes=True)
        def kernel(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
            m, _k = x.size()
            _, n = w.size()
            out = torch.empty([m, n], dtype=torch.float32, device=x.device)
            for tile_m in hl.tile(m):
                out[tile_m, :] = torch.sigmoid(x[tile_m, :] @ w[:, :])
            return out

        self._check_backward(
            kernel,
            lambda x, w: torch.sigmoid(x @ w),
            2,
            shape=(64, 32),
            inputs_fn=lambda: [
                torch.randn(64, 48, device=DEVICE, dtype=torch.float32),
                torch.randn(48, 32, device=DEVICE, dtype=torch.float32),
            ],
            rtol=1e-2,
            atol=1e-2,
        )

    def test_single_loop_matmul_bias(self):
        # Linear layer `x @ w + b` in one tile loop — the most common pattern.
        # The bias grad sums over the tiled `m` dim, so it must be a
        # split-reduction; it must NOT make the kernel full-slice `m` (which
        # would mis-tile the matmul). w-grad and b-grad both reduce over `m`.
        @helion.kernel(autotune_effort="none", static_shapes=True)
        def kernel(x: torch.Tensor, w: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            m, _k = x.size()
            _, n = w.size()
            out = torch.empty([m, n], dtype=torch.float32, device=x.device)
            for tile_m in hl.tile(m):
                out[tile_m, :] = x[tile_m, :] @ w[:, :] + b[:]
            return out

        self._check_backward(
            kernel,
            lambda x, w, b: x @ w + b,
            3,
            shape=(64, 32),
            inputs_fn=lambda: [
                torch.randn(64, 48, device=DEVICE, dtype=torch.float32),
                torch.randn(48, 32, device=DEVICE, dtype=torch.float32),
                torch.randn(32, device=DEVICE, dtype=torch.float32),
            ],
            rtol=1e-2,
            # A10G TF32 reduction order can leave an isolated w-grad element
            # just above 1e-2 absolute error (same as test_example_bmm).
            atol=2e-2,
        )

    def test_single_loop_batched_bmm(self):
        # Batched bmm tiled over the batch dim: both operands are tiled, so each
        # batch element's grad is per-tile (no cross-tile reduction). Must NOT
        # be rejected just because there's no shared full weight.
        @helion.kernel(autotune_effort="none", static_shapes=True)
        def kernel(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            bsz, m, _k = a.size()
            _, _, n = b.size()
            out = torch.empty([bsz, m, n], dtype=torch.float32, device=a.device)
            for tile_b in hl.tile(bsz):
                out[tile_b, :, :] = torch.bmm(a[tile_b, :, :], b[tile_b, :, :])
            return out

        self._check_backward(
            kernel,
            torch.bmm,
            2,
            shape=(8, 16, 10),
            grad_shape=(8, 16, 10),
            inputs_fn=lambda: [
                torch.randn(8, 16, 12, device=DEVICE, dtype=torch.float32),
                torch.randn(8, 12, 10, device=DEVICE, dtype=torch.float32),
            ],
            rtol=1e-2,
            atol=1e-2,
        )

    def test_single_loop_hl_dot(self):
        # Explicit hl.dot (instead of @) in a single tile loop. The compute-graph
        # extraction must lower it to an aten matmul without its None defaults
        # (acc/out_dtype) being clobbered into tensors.
        @helion.kernel(autotune_effort="none", static_shapes=True)
        def kernel(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
            m, _k = x.size()
            _, n = w.size()
            out = torch.empty([m, n], dtype=torch.float32, device=x.device)
            for tile_m in hl.tile(m):
                out[tile_m, :] = hl.dot(x[tile_m, :], w[:, :])
            return out

        self._check_backward(
            kernel,
            operator.matmul,
            2,
            shape=(64, 32),
            inputs_fn=lambda: [
                torch.randn(64, 48, device=DEVICE, dtype=torch.float32),
                torch.randn(48, 32, device=DEVICE, dtype=torch.float32),
            ],
            rtol=1e-2,
            # Both sides run tf32 with different accumulation orders over
            # K=48 products of unit-normal values; 1e-2 sits at about three
            # standard deviations of that difference.
            atol=2e-2,
        )

    def test_single_loop_matmul_low_precision(self):
        # fp16/bf16 matmul: the weight gradient must accumulate in fp32 (and be
        # zero-initialized) — accumulating in the weight's low-precision dtype
        # previously produced NaN.
        @helion.kernel(autotune_effort="none", static_shapes=True)
        def kernel(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
            m, _k = x.size()
            _, n = w.size()
            out = torch.empty([m, n], dtype=x.dtype, device=x.device)
            for tile_m in hl.tile(m):
                out[tile_m, :] = (
                    x[tile_m, :].to(torch.float32) @ w[:, :].to(torch.float32)
                ).to(x.dtype)
            return out

        for dtype in (torch.float16, torch.bfloat16):
            x = torch.randn(64, 48, device=DEVICE, dtype=dtype)
            w = torch.randn(48, 32, device=DEVICE, dtype=dtype)
            kernel(x.clone(), w.clone())
            out = kernel(x.clone(), w.clone())
            grad_out = torch.randn_like(out)
            grad_x, grad_w = helion.experimental.backward(
                kernel, grad_out, x.clone(), w.clone(), autotune_effort="none"
            )
            self.assertFalse(torch.isnan(grad_x).any(), f"{dtype} grad_x has NaN")
            self.assertFalse(torch.isnan(grad_w).any(), f"{dtype} grad_w has NaN")
            xp = x.clone().float().requires_grad_(True)
            wp = w.clone().float().requires_grad_(True)
            (xp @ wp).backward(grad_out.float())

            # Norm-based check: low-precision grads are correct to their dtype's
            # precision (a few small-magnitude elements carry fp16/bf16 rounding
            # noise, so element-wise atol is the wrong metric here).
            def relf(a: torch.Tensor, b: torch.Tensor) -> float:
                return (a.float() - b).norm().item() / (b.norm().item() + 1e-12)

            tol = 1e-2  # well above fp16 (~3e-4) / bf16 (~2e-3), well below "wrong"
            self.assertLess(relf(grad_x, xp.grad), tol, f"{dtype} grad_x")
            self.assertLess(relf(grad_w, wp.grad), tol, f"{dtype} grad_w")

    def test_softmax_two_pass_multi_tile_loops(self):
        @helion.kernel(autotune_effort="none")
        def kernel(x: torch.Tensor) -> torch.Tensor:
            m, n = x.size()
            out = torch.empty_like(x)
            block_size_m = hl.register_block_size(m)
            block_size_n = hl.register_block_size(n)
            for tile_m in hl.tile(m, block_size=block_size_m):
                mi = hl.full([tile_m], float("-inf"), dtype=torch.float32)
                di = hl.zeros([tile_m], dtype=torch.float32)
                for tile_n in hl.tile(n, block_size=block_size_n):
                    values = x[tile_m, tile_n]
                    local_amax = torch.amax(values, dim=1)
                    mi_next = torch.maximum(mi, local_amax)
                    di = di * torch.exp(mi - mi_next) + torch.exp(
                        values - mi_next[:, None]
                    ).sum(dim=1)
                    mi = mi_next
                for tile_n in hl.tile(n, block_size=block_size_n):
                    values = x[tile_m, tile_n]
                    out[tile_m, tile_n] = torch.exp(values - mi[:, None]) / di[:, None]
            return out

        self._check_backward(
            kernel,
            lambda x: torch.nn.functional.softmax(x, dim=1),
            1,
            shape=(64, 32),
        )

    def test_softmax_two_pass_backward_takes_forward_block_sizes(self):
        # CuTe rewrites the online softmax into three passes, so the backward
        # analyzes a separate bind of the kernel as written; its scan still
        # takes the forward's 8-wide column chunks, not that bind's defaults.
        @helion.kernel(config=helion.Config(block_sizes=[16, 8]))
        def kernel(x: torch.Tensor) -> torch.Tensor:
            m, n = x.size()
            out = torch.empty_like(x)
            block_size_m = hl.register_block_size(m)
            block_size_n = hl.register_block_size(n)
            for tile_m in hl.tile(m, block_size=block_size_m):
                mi = hl.full([tile_m], float("-inf"), dtype=torch.float32)
                di = hl.zeros([tile_m], dtype=torch.float32)
                for tile_n in hl.tile(n, block_size=block_size_n):
                    values = x[tile_m, tile_n]
                    local_amax = torch.amax(values, dim=1)
                    mi_next = torch.maximum(mi, local_amax)
                    di = di * torch.exp(mi - mi_next) + torch.exp(
                        values - mi_next[:, None]
                    ).sum(dim=1)
                    mi = mi_next
                for tile_n in hl.tile(n, block_size=block_size_n):
                    values = x[tile_m, tile_n]
                    out[tile_m, tile_n] = torch.exp(values - mi[:, None]) / di[:, None]
            return out

        helion_code, _ = self._check_backward(
            kernel,
            lambda x: torch.nn.functional.softmax(x, dim=1),
            1,
            shape=(64, 32),
        )
        self.assertIn("x.view([-1, 4, 8])", helion_code)

    def test_loop_carry_on_its_loops_block(self):
        # The carry's update takes a `_mask_select` (mask_loop_carries) that
        # keeps a partial tile's padded lanes out of it: the scan re-applies
        # it where the last tile is partial (500 columns) and passes the
        # value through where every tile is full (512).
        @helion.kernel(autotune_effort="none")
        def kernel(x: torch.Tensor) -> torch.Tensor:
            m, n = x.size()
            block_size_n = hl.register_block_size(n)
            out = torch.empty([m], device=x.device)
            for tile_m in hl.tile(m):
                acc = hl.zeros([tile_m, block_size_n], dtype=torch.float32)
                for tile_n in hl.tile(n, block_size=block_size_n):
                    acc = acc + torch.exp(x[tile_m, tile_n])
                out[tile_m] = acc.sum(dim=1)
            return out

        # The same carry with the loop's dim first: the scan lays its mask
        # along that dim.
        @helion.kernel(autotune_effort="none")
        def transposed(x: torch.Tensor) -> torch.Tensor:
            m, n = x.size()
            block_size_n = hl.register_block_size(n)
            out = torch.empty([m], device=x.device)
            for tile_m in hl.tile(m):
                acc = hl.zeros([block_size_n, tile_m], dtype=torch.float32)
                for tile_n in hl.tile(n, block_size=block_size_n):
                    acc = acc + torch.exp(x[tile_m, tile_n].T)
                out[tile_m] = acc.sum(dim=0)
            return out

        for fn in (kernel, transposed):
            for n in (512, 500):
                self._check_backward(
                    fn,
                    lambda x: torch.exp(x).sum(dim=1),
                    1,
                    shape=(64, n),
                    grad_shape=(64,),
                )

    def test_multi_output_reordered_stores(self):
        @helion.kernel(autotune_effort="none")
        def kernel(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            m, n = x.shape
            out = torch.empty([m, n], dtype=x.dtype, device=x.device)
            aux = torch.empty([m], dtype=x.dtype, device=x.device)
            for tile_m in hl.tile(m):
                x_tile = x[tile_m, :]
                aux[tile_m] = x_tile.sum(-1)
                out[tile_m, :] = x_tile * 2
            return out, aux

        m, n = 64, 32
        x = torch.randn(m, n, device=DEVICE, dtype=torch.float32)
        kernel(x.clone())
        grad_out = torch.randn(m, n, device=DEVICE, dtype=torch.float32)
        grad_aux = torch.randn(m, device=DEVICE, dtype=torch.float32)
        result = helion.experimental.backward(
            kernel, (grad_out, grad_aux), x, return_code=True
        )
        grads, helion_code, triton_code = result

        x_ref = x.clone().requires_grad_(True)
        loss = (x_ref * 2 * grad_out).sum() + (x_ref.sum(-1) * grad_aux).sum()
        loss.backward()
        torch.testing.assert_close(grads, x_ref.grad, rtol=1e-4, atol=1e-4)

        self.assertIn("backward_kernel", helion_code)

    def test_sum_reduction(self):
        @helion.kernel(autotune_effort="none")
        def kernel(x: torch.Tensor) -> torch.Tensor:
            m, n = x.shape
            out = torch.empty([m], dtype=x.dtype, device=x.device)
            for tile_m in hl.tile(m):
                out[tile_m] = x[tile_m, :].sum(-1)
            return out

        self._check_backward(
            kernel, lambda x: x.sum(-1), 1, shape=(64, 32), grad_shape=(64,)
        )

    def test_sum_reduction_middle_dim(self):
        @helion.kernel(autotune_effort="none")
        def kernel(x: torch.Tensor) -> torch.Tensor:
            a, b, c = x.shape
            out = torch.empty([a, c], dtype=x.dtype, device=x.device)
            for tile_a in hl.tile(a):
                out[tile_a, :] = x[tile_a, :, :].sum(-2)
            return out

        self._check_backward(
            kernel, lambda x: x.sum(1), 1, shape=(8, 16, 32), grad_shape=(8, 32)
        )

    def test_mean_reduction(self):
        @helion.kernel(autotune_effort="none")
        def kernel(x: torch.Tensor) -> torch.Tensor:
            m, n = x.shape
            out = torch.empty([m], dtype=x.dtype, device=x.device)
            for tile_m in hl.tile(m):
                out[tile_m] = x[tile_m, :].mean(-1)
            return out

        self._check_backward(
            kernel, lambda x: x.mean(-1), 1, shape=(64, 32), grad_shape=(64,)
        )

    def test_weighted_sum_reduction(self):
        @helion.kernel(autotune_effort="none")
        def kernel(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
            m, n = x.shape
            out = torch.empty([m], dtype=x.dtype, device=x.device)
            for tile_m in hl.tile(m):
                out[tile_m] = (x[tile_m, :] * w[tile_m, :]).sum(-1)
            return out

        self._check_backward(
            kernel,
            lambda x, w: (x * w).sum(-1),
            2,
            shape=(64, 32),
            grad_shape=(64,),
        )

    def test_sum_mul_reduction(self):
        @helion.kernel(autotune_effort="none")
        def kernel(x: torch.Tensor) -> torch.Tensor:
            m, n = x.shape
            out = torch.empty([m], dtype=x.dtype, device=x.device)
            for tile_m in hl.tile(m):
                out[tile_m] = (x[tile_m, :] * 2).sum(-1)
            return out

        self._check_backward(
            kernel, lambda x: (x * 2).sum(-1), 1, shape=(64, 32), grad_shape=(64,)
        )

    def test_exp_sum_reduction(self):
        @helion.kernel(autotune_effort="none")
        def kernel(x: torch.Tensor) -> torch.Tensor:
            m, n = x.shape
            out = torch.empty([m], dtype=x.dtype, device=x.device)
            for tile_m in hl.tile(m):
                out[tile_m] = torch.exp(x[tile_m, :]).sum(-1)
            return out

        self._check_backward(
            kernel,
            lambda x: torch.exp(x).sum(-1),
            1,
            shape=(64, 32),
            grad_shape=(64,),
        )

    def test_sin_sum_reduction(self):
        @helion.kernel(autotune_effort="none")
        def kernel(x: torch.Tensor) -> torch.Tensor:
            m, n = x.shape
            out = torch.empty([m], dtype=x.dtype, device=x.device)
            for tile_m in hl.tile(m):
                out[tile_m] = torch.sin(x[tile_m, :]).sum(-1)
            return out

        self._check_backward(
            kernel,
            lambda x: torch.sin(x).sum(-1),
            1,
            shape=(64, 32),
            grad_shape=(64,),
        )

    def test_squared_sum_reduction(self):
        @helion.kernel(autotune_effort="none")
        def kernel(x: torch.Tensor) -> torch.Tensor:
            m, n = x.shape
            out = torch.empty([m], dtype=x.dtype, device=x.device)
            for tile_m in hl.tile(m):
                out[tile_m] = (x[tile_m, :] * x[tile_m, :]).sum(-1)
            return out

        self._check_backward(
            kernel, lambda x: (x * x).sum(-1), 1, shape=(64, 32), grad_shape=(64,)
        )

    def test_exp_mean_reduction(self):
        @helion.kernel(autotune_effort="none")
        def kernel(x: torch.Tensor) -> torch.Tensor:
            m, n = x.shape
            out = torch.empty([m], dtype=x.dtype, device=x.device)
            for tile_m in hl.tile(m):
                out[tile_m] = torch.exp(x[tile_m, :]).mean(-1)
            return out

        self._check_backward(
            kernel,
            lambda x: torch.exp(x).mean(-1),
            1,
            shape=(64, 32),
            grad_shape=(64,),
        )

    def test_amax_reduction(self):
        @helion.kernel(autotune_effort="none")
        def kernel(x: torch.Tensor) -> torch.Tensor:
            m, n = x.shape
            out = torch.empty([m], dtype=x.dtype, device=x.device)
            for tile_m in hl.tile(m):
                out[tile_m] = torch.amax(x[tile_m, :], -1)
            return out

        self._check_backward(
            kernel, lambda x: x.amax(-1), 1, shape=(64, 32), grad_shape=(64,)
        )

    def test_amin_reduction(self):
        @helion.kernel(autotune_effort="none")
        def kernel(x: torch.Tensor) -> torch.Tensor:
            m, n = x.shape
            out = torch.empty([m], dtype=x.dtype, device=x.device)
            for tile_m in hl.tile(m):
                out[tile_m] = torch.amin(x[tile_m, :], -1)
            return out

        self._check_backward(
            kernel, lambda x: x.amin(-1), 1, shape=(64, 32), grad_shape=(64,)
        )

    def test_softmax(self):
        @helion.kernel(autotune_effort="none")
        def kernel(x: torch.Tensor) -> torch.Tensor:
            n, _m = x.size()
            out = torch.empty_like(x)
            for tile_n in hl.tile(n):
                out[tile_n, :] = torch.nn.functional.softmax(x[tile_n, :], dim=1)
            return out

        self._check_backward(
            kernel,
            lambda x: torch.nn.functional.softmax(x, dim=1),
            1,
            shape=(64, 32),
        )

    def test_softmax_decomposed(self):
        @helion.kernel(autotune_effort="none")
        def kernel(x: torch.Tensor) -> torch.Tensor:
            n, _m = x.size()
            out = torch.empty_like(x)
            for tile_n in hl.tile(n):
                values = x[tile_n, :]
                amax = torch.amax(values, dim=1, keepdim=True)
                exp = torch.exp(values - amax)
                sum_exp = torch.sum(exp, dim=1, keepdim=True)
                out[tile_n, :] = exp / sum_exp
            return out

        self._check_backward(
            kernel,
            lambda x: torch.nn.functional.softmax(x, dim=1),
            1,
            shape=(64, 32),
        )

    def test_batch_softmax_3d(self):
        @helion.kernel(autotune_effort="none")
        def kernel(x: torch.Tensor) -> torch.Tensor:
            b, m, n = x.shape
            out = torch.empty_like(x)
            for tile_b, tile_m in hl.tile([b, m]):
                row = x[tile_b, tile_m, :]
                mx = torch.amax(row, -1, True)
                e = torch.exp(row - mx)
                out[tile_b, tile_m, :] = e / torch.sum(e, -1, True)
            return out

        self._check_backward(
            kernel,
            lambda x: torch.nn.functional.softmax(x, dim=-1),
            1,
            shape=(4, 16, 32),
        )

    def test_rms_norm(self):
        @helion.kernel(autotune_effort="none")
        def kernel(x: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
            m, n = x.size()
            out = torch.empty_like(x)
            for tile_m in hl.tile(m):
                x_tile = x[tile_m, :]
                x_squared = x_tile * x_tile
                mean_x_squared = torch.mean(x_squared, dim=-1)
                inv_rms = torch.rsqrt(mean_x_squared + eps)
                out[tile_m, :] = x_tile * inv_rms[:, None]
            return out

        def ref(x):
            var = x.pow(2).mean(-1, keepdim=True)
            return x * torch.rsqrt(var + 1e-5)

        self._check_backward(kernel, ref, 1, shape=(64, 32))

    def test_layer_norm(self):
        @helion.kernel(autotune_effort="none")
        def kernel(x: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
            m, n = x.size()
            out = torch.empty_like(x)
            for tile_m in hl.tile(m):
                acc = x[tile_m, :]
                mean_val = torch.sum(acc, dim=-1) / n
                centered = acc - mean_val[:, None]
                var_val = torch.sum(centered * centered, dim=-1) / n
                rstd_val = torch.rsqrt(var_val + eps)
                out[tile_m, :] = centered * rstd_val[:, None]
            return out

        def ref(x):
            mean = x.mean(-1, keepdim=True)
            var = ((x - mean) ** 2).mean(-1, keepdim=True)
            return (x - mean) * torch.rsqrt(var + 1e-5)

        self._check_backward(kernel, ref, 1, shape=(64, 32))

    def test_rms_norm_multiout(self):
        @helion.kernel(autotune_effort="none")
        def rms_norm_fwd(
            x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-5
        ) -> tuple[torch.Tensor, torch.Tensor]:
            m, n = x.size()
            assert weight.size(0) == n
            out = torch.empty_like(x)
            inv_rms = torch.empty([m], dtype=x.dtype, device=x.device)
            for tile_m in hl.tile(m):
                x_tile = x[tile_m, :].to(torch.float32)
                x_squared = x_tile * x_tile
                mean_x_squared = torch.mean(x_squared, dim=-1)
                inv_rms_tile = torch.rsqrt(mean_x_squared + eps)
                normalized = x_tile * inv_rms_tile[:, None]
                out[tile_m, :] = (normalized * weight[:].to(torch.float32)).to(
                    out.dtype
                )
                inv_rms[tile_m] = inv_rms_tile.to(out.dtype)
            return out, inv_rms.reshape(-1, 1)

        m, n = 64, 32
        x = torch.randn(m, n, device=DEVICE, dtype=torch.float32)
        w = torch.randn(n, device=DEVICE, dtype=torch.float32)

        out, inv_rms = rms_norm_fwd(x.clone(), w.clone())

        grad_out = torch.randn_like(out)
        grad_inv_rms = torch.randn_like(inv_rms)

        result = helion.experimental.backward(
            rms_norm_fwd,
            (grad_out, grad_inv_rms),
            x,
            w,
            return_code=True,
        )
        grads, helion_code, triton_code = result
        assert isinstance(grads, tuple)

        # Reference: use the same math as the helion kernel via PyTorch autograd
        x_ref = x.clone().to(torch.float32).requires_grad_(True)
        w_ref = w.clone().to(torch.float32).requires_grad_(True)
        variance = x_ref.pow(2).mean(-1, keepdim=True)
        inv_rms_ref = torch.rsqrt(variance + 1e-5)
        out_ref = x_ref * inv_rms_ref * w_ref
        inv_rms_out = inv_rms_ref  # shape [M, 1], matches forward output
        loss = (out_ref * grad_out).sum() + (inv_rms_out * grad_inv_rms).sum()
        loss.backward()

        torch.testing.assert_close(grads[0], x_ref.grad, rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(grads[1], w_ref.grad, rtol=1e-4, atol=1e-4)

        self.assertIn("backward_kernel", helion_code)

    def test_sum_reduction_last_dim_3d(self):
        @helion.kernel(autotune_effort="none")
        def kernel(x: torch.Tensor) -> torch.Tensor:
            a, b, c = x.shape
            out = torch.empty([a, b], dtype=x.dtype, device=x.device)
            for tile_a in hl.tile(a):
                out[tile_a, :] = x[tile_a, :, :].sum(-1)
            return out

        self._check_backward(
            kernel, lambda x: x.sum(-1), 1, shape=(8, 16, 32), grad_shape=(8, 16)
        )

    def test_mean_reduction_3d_last_dim(self):
        @helion.kernel(autotune_effort="none")
        def kernel(x: torch.Tensor) -> torch.Tensor:
            a, b, c = x.shape
            out = torch.empty([a, b], dtype=x.dtype, device=x.device)
            for tile_a in hl.tile(a):
                out[tile_a, :] = x[tile_a, :, :].mean(-1)
            return out

        self._check_backward(
            kernel, lambda x: x.mean(-1), 1, shape=(8, 16, 32), grad_shape=(8, 16)
        )

    def test_mean_reduction_middle_dim(self):
        @helion.kernel(autotune_effort="none")
        def kernel(x: torch.Tensor) -> torch.Tensor:
            a, b, c = x.shape
            out = torch.empty([a, c], dtype=x.dtype, device=x.device)
            for tile_a in hl.tile(a):
                out[tile_a, :] = x[tile_a, :, :].mean(-2)
            return out

        self._check_backward(
            kernel, lambda x: x.mean(1), 1, shape=(8, 16, 32), grad_shape=(8, 32)
        )

    def test_scalar_arithmetic_before_tangent_unsqueeze(self):
        @helion.kernel(autotune_effort="none")
        def scaled_mean(x: torch.Tensor) -> torch.Tensor:
            a, b, _c = x.shape
            out = torch.empty([a, b], dtype=x.dtype, device=x.device)
            for tile_a in hl.tile(a):
                out[tile_a, :] = 3 * x[tile_a, :, :].mean(-1)
            return out

        @helion.kernel(autotune_effort="none")
        def negated_sum(x: torch.Tensor) -> torch.Tensor:
            a, _b, c = x.shape
            out = torch.empty([a, c], dtype=x.dtype, device=x.device)
            for tile_a in hl.tile(a):
                out[tile_a, :] = -x[tile_a, :, :].sum(1)
            return out

        for kernel, reference, grad_shape in (
            (scaled_mean, lambda x: 3 * x.mean(-1), (8, 16)),
            (negated_sum, lambda x: -x.sum(1), (8, 32)),
        ):
            with self.subTest(kernel=kernel.fn.__name__):
                self._check_backward(
                    kernel, reference, 1, shape=(8, 16, 32), grad_shape=grad_shape
                )

    def test_dtype_cast_before_tangent_unsqueeze(self):
        @helion.kernel(autotune_effort="none")
        def kernel(x: torch.Tensor) -> torch.Tensor:
            a, _b, c = x.shape
            out = torch.empty([a, c], dtype=torch.bfloat16, device=x.device)
            for tile_a in hl.tile(a):
                out[tile_a, :] = x[tile_a, :, :].mean(1).to(torch.bfloat16)
            return out

        torch.manual_seed(0)
        x = torch.randn(8, 16, 32, device=DEVICE)
        grad_out = torch.randn(8, 32, dtype=torch.bfloat16, device=DEVICE)
        kernel(x)
        grad = helion.experimental.backward(kernel, grad_out, x, autotune=False)
        x_ref = x.detach().clone().requires_grad_(True)
        x_ref.mean(1).to(torch.bfloat16).backward(grad_out)
        torch.testing.assert_close(grad, x_ref.grad)

    def test_mixed_output_tangent_inverse_views(self):
        @helion.kernel(autotune_effort="none")
        def kernel(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            a, b, _c = x.shape
            full = torch.empty_like(x)
            reduced = torch.empty([a, b], dtype=x.dtype, device=x.device)
            for tile_a in hl.tile(a):
                values = x[tile_a, :, :]
                full[tile_a, :, :] = (2 * values).unsqueeze(-1).squeeze(-1)
                reduced[tile_a, :] = values.mean(-1)
            return full, reduced

        torch.manual_seed(0)
        x = torch.randn(8, 16, 32, device=DEVICE)
        grad_full = torch.randn_like(x)
        grad_reduced = torch.randn(8, 16, device=DEVICE)
        kernel(x)
        grad = helion.experimental.backward(
            kernel, (grad_full, grad_reduced), x, autotune=False
        )
        x_ref = x.detach().clone().requires_grad_(True)
        first = (2 * x_ref).unsqueeze(-1).squeeze(-1)
        torch.autograd.backward((first, x_ref.mean(-1)), (grad_full, grad_reduced))
        torch.testing.assert_close(grad, x_ref.grad)

    def test_mixed_output_tangent_arithmetic_between_views(self):
        @helion.kernel(autotune_effort="none")
        def kernel(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            a, b, _c = x.shape
            full = torch.empty_like(x, dtype=torch.bfloat16)
            reduced = torch.empty([a, b], dtype=x.dtype, device=x.device)
            for tile_a in hl.tile(a):
                values = x[tile_a, :, :]
                expanded = (3 * values.unsqueeze(1)).to(torch.bfloat16)
                full[tile_a, :, :] = expanded.squeeze(1)
                reduced[tile_a, :] = values.mean(-1)
            return full, reduced

        torch.manual_seed(0)
        x = torch.randn(8, 16, 32, device=DEVICE)
        grad_full = torch.randn_like(x, dtype=torch.bfloat16)
        grad_reduced = torch.randn(8, 16, device=DEVICE)
        kernel(x)
        grad = helion.experimental.backward(
            kernel, (grad_full, grad_reduced), x, autotune=False
        )
        x_ref = x.detach().clone().requires_grad_(True)
        first = (3 * x_ref.unsqueeze(1)).to(torch.bfloat16).squeeze(1)
        torch.autograd.backward((first, x_ref.mean(-1)), (grad_full, grad_reduced))
        torch.testing.assert_close(grad, x_ref.grad)

    def test_nonlinear_tangent_singleton_views(self):
        @helion.kernel(autotune_effort="none")
        def single(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.shape):
                out[tile] = x[tile].view(-1, 1).sin().squeeze(-1)
            return out

        @helion.kernel(autotune_effort="none")
        def multiple(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.shape):
                value = x[tile].view(1, -1, 1, 1).sin()
                out[tile] = value.squeeze(0).squeeze(-1).squeeze(-1)
            return out

        for kernel in (single, multiple):
            with self.subTest(kernel=kernel.fn.__name__):
                self._check_backward(kernel, torch.sin, 1)

        @helion.kernel(autotune_effort="none")
        def mixed(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            a, b, c = x.shape
            full = torch.empty_like(x)
            reduced = torch.empty([a, b], dtype=x.dtype, device=x.device)
            for tile_a in hl.tile(a):
                value = x[tile_a, :, :]
                full[tile_a, :, :] = value.view(-1, 1, b, c).sin().squeeze(1)
                reduced[tile_a, :] = value.mean(-1)
            return full, reduced

        x = torch.randn(8, 16, 32, device=DEVICE)
        outputs = mixed(x)
        gradients = tuple(torch.randn_like(value) for value in outputs)
        actual = helion.experimental.backward(mixed, gradients, x, autotune=False)
        x_ref = x.detach().clone().requires_grad_(True)
        torch.autograd.backward((x_ref.sin(), x_ref.mean(-1)), gradients)
        torch.testing.assert_close(actual, x_ref.grad)

    def test_nonlinear_tangent_arbitrary_view_controls(self):
        # Differentiate real arbitrary-view graphs directly: the forward Helion
        # tracer cannot specialize a tile's symbolic size to the literal 8*16.
        def composed(value: torch.Tensor) -> tuple[torch.Tensor]:
            return ((2 * value.view(8, 16)).view(8, 16, 1).sin().view(128),)

        def restored(value: torch.Tensor) -> tuple[torch.Tensor]:
            value = (2 * value.view(8, 16)).view(128)
            return (value.view(128, 1).sin().view(128),)

        def noop(value: torch.Tensor) -> tuple[torch.Tensor]:
            return (value.squeeze().sin(),)

        def leading(value: torch.Tensor) -> tuple[torch.Tensor]:
            return (value.squeeze(0).sin(),)

        def trailing(value: torch.Tensor) -> tuple[torch.Tensor]:
            return (value.squeeze(-1).sin(),)

        def expanded_padding(value: torch.Tensor) -> tuple[torch.Tensor]:
            return (value.view(8, 16).sin().view(8, 1, 16).sum(-1),)

        def later_arbitrary(value: torch.Tensor) -> tuple[torch.Tensor]:
            return (value.view(8, 16, 1).sin().view(128).cos().view(8, 16),)

        def intermediate_padding(value: torch.Tensor) -> tuple[torch.Tensor]:
            return (value.view(8, 16).sin().view(8, 16, 1),)

        def multiple_padding(value: torch.Tensor) -> tuple[torch.Tensor]:
            return (value.view(8, 16).sin(),)

        def singleton_roundtrip(value: torch.Tensor) -> tuple[torch.Tensor, ...]:
            value = value.squeeze()
            return (value.sin(), (3 * value.unsqueeze(0)).sin().squeeze(0))

        # Distinct view/loader proof edges, not a Cartesian knob product.
        for forward, shape in (
            (composed, (128,)),
            (restored, (128,)),
            (noop, (8, 16, 32)),
            (leading, (1, 128)),
            (trailing, (128, 1)),
            (singleton_roundtrip, (1, 128)),
            (singleton_roundtrip, (128, 1)),
            (multiple_padding, (1, 8, 16, 1)),
            (expanded_padding, (8, 1, 16)),
            (intermediate_padding, (1, 8, 16, 1)),
            (later_arbitrary, (8, 16)),
        ):
            with self.subTest(forward=forward.__name__, shape=shape):
                x = torch.randn(shape, device=DEVICE)
                gradients = tuple(torch.randn_like(value) for value in forward(x))
                graph = differentiate_graph(make_fx(forward)(x).graph, (x,))
                converter = FXToHelionConverter(
                    graph,
                    [InputMapping("x_1", "x", x)],
                    (x,),
                    tuple(tuple(gradient.shape) for gradient in gradients),
                )
                module = PyCodeCache.load(converter.convert())
                module.backward_kernel.settings.autotune_effort = "none"
                actual = module.backward_kernel(*gradients, x)
                x_ref = x.detach().clone().requires_grad_(True)
                torch.autograd.backward(forward(x_ref), gradients)
                torch.testing.assert_close(actual, x_ref.grad, rtol=1e-5, atol=1e-5)

    def test_tangent_inverse_views_after_branch_merge(self):
        @helion.kernel(autotune_effort="none")
        def vector(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            first = torch.empty_like(x)
            second = torch.empty_like(x)
            for tile in hl.tile(x.shape):
                values = (2 * x[tile]).unsqueeze(-1)
                first[tile] = values.squeeze(-1)
                second[tile] = (3 * values).squeeze(-1)
            return first, second

        @helion.kernel(autotune_effort="none")
        def reduced(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            a, _b, c = x.shape
            first = torch.empty([a, c], dtype=x.dtype, device=x.device)
            second = torch.empty_like(first)
            for tile_a in hl.tile(a):
                values = x[tile_a, :, :].mean(1).unsqueeze(-1)
                first[tile_a, :] = values.squeeze(-1)
                second[tile_a, :] = (3 * values).squeeze(-1)
            return first, second

        torch.manual_seed(0)
        for kernel, shape, reference in (
            (vector, (128,), lambda x: 2 * x),
            (reduced, (8, 16, 32), lambda x: x.mean(1)),
        ):
            with self.subTest(kernel=kernel.fn.__name__):
                x = torch.randn(shape, device=DEVICE)
                outputs = kernel(x)
                gradients = tuple(torch.randn_like(value) for value in outputs)
                actual = helion.experimental.backward(
                    kernel, gradients, x, autotune=False
                )
                x_ref = x.detach().clone().requires_grad_(True)
                value = reference(x_ref)
                torch.autograd.backward((value, 3 * value), gradients)
                torch.testing.assert_close(actual, x_ref.grad)

    def test_tangent_inverse_view_chains(self):
        @helion.kernel(autotune_effort="none")
        def vector(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.shape):
                values = 2 * x[tile]
                out[tile] = (3 * values.view(-1, 1)).squeeze(-1)
            return out

        @helion.kernel(autotune_effort="none")
        def middle(x: torch.Tensor) -> torch.Tensor:
            a, _b, c = x.shape
            out = torch.empty([a, c], dtype=x.dtype, device=x.device)
            for tile_a in hl.tile(a):
                values = x[tile_a, :, :].mean(1)
                out[tile_a, :] = (3 * values.unsqueeze(-1)).squeeze(-1)
            return out

        @helion.kernel(autotune_effort="none")
        def rank_one(x: torch.Tensor) -> torch.Tensor:
            a, _b = x.shape
            out = torch.empty([a], dtype=x.dtype, device=x.device)
            for tile_a in hl.tile(a):
                values = x[tile_a, :].mean(1)
                out[tile_a] = (3 * values.unsqueeze(0)).squeeze(0)
            return out

        for kernel, reference, shape, grad_shape in (
            (vector, lambda x: (3 * (2 * x).view(-1, 1)).squeeze(-1), (128,), (128,)),
            (middle, lambda x: 3 * x.mean(1), (8, 16, 32), (8, 32)),
            (rank_one, lambda x: 3 * x.mean(1), (8, 16), (8,)),
        ):
            with self.subTest(kernel=kernel.fn.__name__):
                self._check_backward(
                    kernel, reference, 1, shape=shape, grad_shape=grad_shape
                )

    def test_amax_reduction_3d(self):
        @helion.kernel(autotune_effort="none")
        def kernel(x: torch.Tensor) -> torch.Tensor:
            a, b, c = x.shape
            out = torch.empty([a, b], dtype=x.dtype, device=x.device)
            for tile_a in hl.tile(a):
                out[tile_a, :] = x[tile_a, :, :].amax(-1)
            return out

        self._check_backward(
            kernel, lambda x: x.amax(-1), 1, shape=(8, 16, 32), grad_shape=(8, 16)
        )

    def test_amin_reduction_3d(self):
        @helion.kernel(autotune_effort="none")
        def kernel(x: torch.Tensor) -> torch.Tensor:
            a, b, c = x.shape
            out = torch.empty([a, b], dtype=x.dtype, device=x.device)
            for tile_a in hl.tile(a):
                out[tile_a, :] = x[tile_a, :, :].amin(-1)
            return out

        self._check_backward(
            kernel, lambda x: x.amin(-1), 1, shape=(8, 16, 32), grad_shape=(8, 16)
        )

    def test_logsumexp_reduction(self):
        @helion.kernel(autotune_effort="none")
        def kernel(x: torch.Tensor) -> torch.Tensor:
            m, n = x.shape
            out = torch.empty([m], dtype=x.dtype, device=x.device)
            for tile_m in hl.tile(m):
                tile = x[tile_m, :]
                max_val = tile.amax(-1)
                out[tile_m] = (
                    torch.log(torch.exp(tile - max_val[:, None]).sum(-1)) + max_val
                )
            return out

        self._check_backward(
            kernel,
            lambda x: torch.logsumexp(x, dim=-1),
            1,
            shape=(64, 32),
            grad_shape=(64,),
        )

    def test_abs_sum_reduction(self):
        @helion.kernel(autotune_effort="none")
        def kernel(x: torch.Tensor) -> torch.Tensor:
            m, n = x.shape
            out = torch.empty([m], dtype=x.dtype, device=x.device)
            for tile_m in hl.tile(m):
                out[tile_m] = torch.abs(x[tile_m, :]).sum(-1)
            return out

        self._check_backward(
            kernel,
            lambda x: torch.abs(x).sum(-1),
            1,
            shape=(64, 32),
            grad_shape=(64,),
        )

    def test_squared_mean_reduction(self):
        @helion.kernel(autotune_effort="none")
        def kernel(x: torch.Tensor) -> torch.Tensor:
            m, n = x.shape
            out = torch.empty([m], dtype=x.dtype, device=x.device)
            for tile_m in hl.tile(m):
                tile = x[tile_m, :]
                out[tile_m] = (tile * tile).mean(-1)
            return out

        self._check_backward(
            kernel,
            lambda x: (x * x).mean(-1),
            1,
            shape=(64, 32),
            grad_shape=(64,),
        )

    def test_exp_amax_reduction(self):
        @helion.kernel(autotune_effort="none")
        def kernel(x: torch.Tensor) -> torch.Tensor:
            m, n = x.shape
            out = torch.empty([m], dtype=x.dtype, device=x.device)
            for tile_m in hl.tile(m):
                out[tile_m] = torch.exp(x[tile_m, :]).amax(-1)
            return out

        self._check_backward(
            kernel,
            lambda x: torch.exp(x).amax(-1),
            1,
            shape=(64, 32),
            grad_shape=(64,),
        )

    def test_two_input_sum_reduction(self):
        @helion.kernel(autotune_effort="none")
        def kernel(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            m, n = x.shape
            out = torch.empty([m], dtype=x.dtype, device=x.device)
            for tile_m in hl.tile(m):
                out[tile_m] = (x[tile_m, :] * y[tile_m, :]).sum(-1)
            return out

        self._check_backward(
            kernel,
            lambda x, y: (x * y).sum(-1),
            2,
            shape=(64, 32),
            grad_shape=(64,),
        )

    def test_compare_against_whole_loaded_input(self):
        @helion.kernel(autotune_effort="none")
        def x_first(x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.size(0)):
                out[tile] = (x[tile].unsqueeze(1) > t[None, :]).sum(1) * x[tile]
            return out

        @helion.kernel(autotune_effort="none")
        def t_first(x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.size(0)):
                out[tile] = (t[None, :] < x[tile].unsqueeze(1)).sum(1) * x[tile]
            return out

        @helion.kernel(autotune_effort="none")
        def step_slice(x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.size(0)):
                out[tile] = (x[tile].unsqueeze(1) > t[::1]).sum(1) * x[tile]
            return out

        @helion.kernel(autotune_effort="none")
        def start_slice(x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.size(0)):
                out[tile] = (x[tile].unsqueeze(1) > t[0:]).sum(1) * x[tile]
            return out

        # Each count spans all of t, also when t is exactly as long as x, and
        # the loop follows x even when the forward loads t first, which shows
        # only when t has another length. t[::1] and t[0:] read all of t too.
        for kernel, ns in (
            (x_first, (5, 64)),
            (t_first, (5, 64)),
            (step_slice, (5,)),
            (start_slice, (5,)),
        ):
            for n in ns:
                with self.subTest(kernel=kernel.fn.__name__, n=n):
                    torch.manual_seed(0)
                    x = torch.randn(64, device=DEVICE)
                    t = torch.randn(n, device=DEVICE)
                    grad_out = torch.randn_like(x)
                    kernel(x, t)
                    grad_x, grad_t = helion.experimental.backward(
                        kernel, grad_out, x, t
                    )
                    x_ref = x.clone().requires_grad_(True)
                    ((x_ref.unsqueeze(1) > t[None, :]).sum(1) * x_ref).backward(
                        grad_out
                    )
                    torch.testing.assert_close(grad_x, x_ref.grad)
                    torch.testing.assert_close(grad_t, torch.zeros_like(t))

    def test_grid_indexed_input(self):
        @helion.kernel(autotune_effort="none")
        def kernel(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for i in hl.grid(x.size(0)):
                out[i] = x[i] * 2
            return out

        self._check_backward(kernel, lambda x: x * 2, n_inputs=1, shape=(64,))

    def test_gradient_of_whole_loaded_input_is_rejected(self):
        @helion.kernel(autotune_effort="none")
        def weighted_sum(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.size(0)):
                out[tile] = (x[tile].unsqueeze(1) * w[None, :]).sum(1)
            return out

        @helion.kernel(autotune_effort="none")
        def scaled_sum(
            x: torch.Tensor, w: torch.Tensor, scale: torch.Tensor
        ) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.size(0)):
                out[tile] = (x[tile].unsqueeze(1) * w[None, :]).sum(1) * scale[()]
            return out

        @helion.kernel(autotune_effort="none")
        def scaled_whole(x: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.size(0), block_size=64):
                out[tile] = x[:] * scale[()]
            return out

        x = torch.randn(64, device=DEVICE)
        w = torch.randn(5, device=DEVICE)
        scale = torch.tensor(2, dtype=torch.int32, device=DEVICE)
        # The rank-0 input moves the loop onto the broadcast path, and does
        # not take the loop over from an x that the forward reads whole.
        for kernel, args in (
            (weighted_sum, (x, w)),
            (scaled_sum, (x, w, scale)),
            (scaled_whole, (x, scale)),
        ):
            with self.subTest(kernel=kernel.fn.__name__):
                kernel(*args)
                with self.assertRaisesRegex(
                    helion.exc.AutodiffNotSupported, "which the forward loads whole"
                ):
                    helion.experimental.backward(kernel, torch.ones_like(x), *args)

    def test_inserted_axis_after_whole_slice_is_rejected(self):
        @helion.kernel(autotune_effort="none")
        def kernel(x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.size(0)):
                out[tile] = (t[:, None] < x[tile].unsqueeze(0)).sum(0) * x[tile]
            return out

        # Squeezing the leading None keeps the inserted one.
        @helion.kernel(autotune_effort="none")
        def squeezed_kernel(x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.size(0)):
                t_col = t[None, :, None].squeeze(0)
                out[tile] = (t_col < x[tile].unsqueeze(0)).sum(0) * x[tile]
            return out

        # w's inserted axis meets z's axis in an outer product, also after a
        # squeeze of a leading None.
        @helion.kernel(autotune_effort="none")
        def outer_kernel(
            x: torch.Tensor, w: torch.Tensor, z: torch.Tensor
        ) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile_m in hl.tile(x.size(0)):
                out[tile_m, :] = x[tile_m, :] * (w[:, None] * z[None, :]).sum(0)
            return out

        @helion.kernel(autotune_effort="none")
        def squeezed_outer_kernel(
            x: torch.Tensor, w: torch.Tensor, z: torch.Tensor
        ) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile_m in hl.tile(x.size(0)):
                w_col = w[None, :, None].squeeze(0)
                out[tile_m, :] = x[tile_m, :] * (w_col * z[None, :]).sum(0)
            return out

        # The sum over the inserted axis sums the row in the backward.
        @helion.kernel(autotune_effort="none")
        def summed_axis_kernel(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile_m in hl.tile(x.size(0)):
                out[tile_m, :] = x[tile_m, :] * w[:, None, :].sum(1)
            return out

        # Without the axis, equal lengths compare x and t pairwise.
        x = torch.randn(64, device=DEVICE)
        t = torch.randn(64, device=DEVICE)
        rows = torch.randn(4, 32, device=DEVICE)
        w = torch.randn(32, device=DEVICE)
        z = torch.randn(32, device=DEVICE)
        for k, args in (
            (kernel, (x, t)),
            (squeezed_kernel, (x, t)),
            (outer_kernel, (rows, w, z)),
            (squeezed_outer_kernel, (rows, w, z)),
            (summed_axis_kernel, (rows, w[None, :])),
        ):
            k(*args)
            with self.assertRaisesRegex(
                helion.exc.AutodiffNotSupported, "axis inserted after a sliced one"
            ):
                helion.experimental.backward(k, torch.ones_like(args[0]), *args)

    def test_2d_whole_loaded_input_is_rejected(self):
        @helion.kernel(autotune_effort="none")
        def broadcast_kernel(x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile_m, tile_n in hl.tile(x.shape):
                out[tile_m, tile_n] = (
                    x[tile_m, tile_n].unsqueeze(2) > t[None, None, :]
                ).sum(2) * x[tile_m, tile_n]
            return out

        @helion.kernel(autotune_effort="none")
        def same_rank_kernel(x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile_m in hl.tile(x.size(0)):
                out[tile_m, :] = (x[tile_m, :].unsqueeze(2) > t[None, :, :]).sum(2) * x[
                    tile_m, :
                ]
            return out

        x = torch.randn(16, 32, device=DEVICE)
        t_1d = torch.randn(32, device=DEVICE)
        broadcast_kernel(x, t_1d)
        with self.assertRaisesRegex(
            helion.exc.AutodiffNotSupported, "which the forward loads whole"
        ):
            helion.experimental.backward(broadcast_kernel, torch.ones_like(x), x, t_1d)

        t_2d = torch.randn(32, 5, device=DEVICE)
        same_rank_kernel(x, t_2d)
        with self.assertRaisesRegex(
            helion.exc.AutodiffNotSupported, "which the forward loads whole"
        ):
            helion.experimental.backward(same_rank_kernel, torch.ones_like(x), x, t_2d)

        # Only axes that the subscript inserts count: an unsqueeze after the
        # load keeps the backward of main, which is right when t is as long
        # as the rows.
        @helion.kernel(autotune_effort="none")
        def unsqueezed_kernel(x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile_m in hl.tile(x.size(0)):
                out[tile_m, :] = (x[tile_m, :].unsqueeze(2) > t[:].unsqueeze(0)).sum(
                    2
                ) * x[tile_m, :]
            return out

        x_rows = torch.randn(200, 300, device=DEVICE)
        t_rows = torch.randn(200, device=DEVICE)
        grad_out = torch.randn_like(x_rows)
        unsqueezed_kernel(x_rows, t_rows)
        grad_x, grad_t = helion.experimental.backward(
            unsqueezed_kernel, grad_out, x_rows, t_rows
        )
        x_ref = x_rows.clone().requires_grad_(True)
        ((x_ref.unsqueeze(2) > t_rows).sum(2) * x_ref).backward(grad_out)
        torch.testing.assert_close(grad_x, x_ref.grad)
        torch.testing.assert_close(grad_t, torch.zeros_like(t_rows))

    def test_2d_iteration_axis_full_slice_input(self):
        @helion.kernel(autotune_effort="none")
        def mul_weight(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile_m in hl.tile(x.size(0)):
                out[tile_m, :] = x[tile_m, :] * w[:]
            return out

        @helion.kernel(autotune_effort="none")
        def mul_mask(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile_m in hl.tile(x.size(0)):
                out[tile_m, :] = x[tile_m, :] * mask[:]
            return out

        # The subscript is as long as the loop's rank: still an iteration axis.
        @helion.kernel(autotune_effort="none")
        def mul_weight_none(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile_m in hl.tile(x.size(0)):
                out[tile_m, :] = x[tile_m, :] * w[None, :]
            return out

        # The squeeze drops an inserted axis before w meets x.
        @helion.kernel(autotune_effort="none")
        def mul_weight_squeeze(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile_m in hl.tile(x.size(0)):
                out[tile_m, :] = x[tile_m, :] * w[None, None, :].squeeze(0)
            return out

        # Every use of the squeezed weight counts, not only a single one.
        @helion.kernel(autotune_effort="none")
        def mul_add_weight_squeeze(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile_m in hl.tile(x.size(0)):
                v = w[None, None, :].squeeze(0)
                out[tile_m, :] = x[tile_m, :] * v + v
            return out

        # A value computed from w alone, also through two paths, is still w.
        @helion.kernel(autotune_effort="none")
        def mul_weight_square_squeeze(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile_m in hl.tile(x.size(0)):
                v = w[None, None, :]
                out[tile_m, :] = x[tile_m, :] * (v * v).squeeze(0)
            return out

        @helion.kernel(autotune_effort="none")
        def mul_weight_gelu_squeeze(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile_m in hl.tile(x.size(0)):
                v = w[None, None, :]
                gelu = v * torch.sigmoid(1.702 * v)
                out[tile_m, :] = x[tile_m, :] * gelu.squeeze(0)
            return out

        # A squeeze or a reshape removes an axis inserted after w's own.
        @helion.kernel(autotune_effort="none")
        def mul_weight_trailing_squeeze(
            x: torch.Tensor, w: torch.Tensor
        ) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile_m in hl.tile(x.size(0)):
                out[tile_m, :] = x[tile_m, :] * w[None, :, None].squeeze(-1)
            return out

        @helion.kernel(autotune_effort="none")
        def mul_weight_reshape(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile_m in hl.tile(x.size(0)):
                out[tile_m, :] = x[tile_m, :] * w[:, None].reshape(1, w.size(0))
            return out

        @helion.kernel(autotune_effort="none")
        def mul_weight_view_chain(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile_m in hl.tile(x.size(0)):
                v = w[None, :, None].squeeze(-1).unsqueeze(-1).squeeze(-1)
                out[tile_m, :] = x[tile_m, :] * v
            return out

        @helion.kernel(autotune_effort="none")
        def mul_weight_squeeze_all(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile_m in hl.tile(x.size(0)):
                out[tile_m, :] = x[tile_m, :] * w[:, None].squeeze().unsqueeze(0)
            return out

        torch.manual_seed(0)
        x = torch.randn(16, 32, device=DEVICE)
        w = torch.randn(32, device=DEVICE)
        grad_out = torch.randn_like(x)
        for kernel, reference in (
            (mul_weight, operator.mul),
            (mul_weight_none, operator.mul),
            (mul_weight_squeeze, operator.mul),
            (mul_add_weight_squeeze, lambda x, w: x * w + w),
            (mul_weight_square_squeeze, lambda x, w: x * (w * w)),
            (
                mul_weight_gelu_squeeze,
                lambda x, w: x * (w * torch.sigmoid(1.702 * w)),
            ),
            (mul_weight_trailing_squeeze, operator.mul),
            (mul_weight_reshape, operator.mul),
            (mul_weight_view_chain, operator.mul),
            (mul_weight_squeeze_all, operator.mul),
        ):
            kernel(x, w)
            grad_x, grad_w = helion.experimental.backward(kernel, grad_out, x, w)
            x_ref = x.clone().requires_grad_(True)
            w_ref = w.clone().requires_grad_(True)
            reference(x_ref, w_ref).backward(grad_out)
            torch.testing.assert_close(grad_x, x_ref.grad)
            torch.testing.assert_close(grad_w, w_ref.grad)

        mask = torch.randint(0, 2, (32,), dtype=torch.int32, device=DEVICE)
        mul_mask(x, mask)
        grad_x_m, grad_mask = helion.experimental.backward(mul_mask, grad_out, x, mask)
        x_ref_m = x.clone().requires_grad_(True)
        (x_ref_m * mask).backward(grad_out)
        torch.testing.assert_close(grad_x_m, x_ref_m.grad)
        torch.testing.assert_close(grad_mask, torch.zeros_like(mask))

    def test_whole_loaded_input_across_loop_paths(self):
        @helion.kernel(autotune_effort="none")
        def bin_count(x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.size(0)):
                out[tile] = (x[tile].unsqueeze(1) > t[None, :]).sum(1) * x[tile]
            return out

        @helion.kernel(autotune_effort="none")
        def bin_count_scaled(
            x: torch.Tensor, t: torch.Tensor, scale: torch.Tensor
        ) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.size(0)):
                out[tile] = (
                    (x[tile].unsqueeze(1) > t[None, :]).sum(1) * x[tile] * scale[()]
                )
            return out

        @helion.kernel(autotune_effort="none")
        def add_row_weight(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile_m in hl.tile(x.size(0)):
                out[tile_m, :] = x[tile_m, :] + w[:, :]
            return out

        @helion.kernel(autotune_effort="none")
        def mul_row_weight_squeeze(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile_m in hl.tile(x.size(0)):
                out[tile_m, :] = x[tile_m, :] * w[:, None, :].squeeze(1)
            return out

        @helion.kernel(autotune_effort="none")
        def mul_row_weight_scaled_squeeze(
            x: torch.Tensor, w: torch.Tensor, scale: torch.Tensor
        ) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile_m in hl.tile(x.size(0)):
                out[tile_m, :] = x[tile_m, :] * (w[:, None, :] * scale[()]).squeeze(1)
            return out

        @helion.kernel(autotune_effort="none")
        def mul_joined_weights_squeeze(
            x: torch.Tensor, w: torch.Tensor, z: torch.Tensor
        ) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile_m in hl.tile(x.size(0)):
                joined = w[:, None, :] * z[:, None, :] * w[:, None, :]
                out[tile_m, :] = x[tile_m, :] * joined.squeeze(1)
            return out

        @helion.kernel(autotune_effort="none")
        def mul_leading_weight_bias_squeeze(
            x: torch.Tensor, w: torch.Tensor, b: torch.Tensor
        ) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile_m in hl.tile(x.size(0)):
                out[tile_m, :] = x[tile_m, :] * (w[None, :, :] * b[:]).squeeze(0)
            return out

        @helion.kernel(autotune_effort="none")
        def add_whole_rows(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile_n in hl.tile(x.size(1), block_size=32):
                out[:, tile_n] = x[:, :] + y[tile_n]
            return out

        @helion.kernel(autotune_effort="none")
        def scan_whole_compare(x: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.size(0), block_size=64):
                out[tile] = torch.cumsum((x[tile] > t[None, :]).squeeze(0) * x[tile], 0)
            return out

        @helion.kernel(autotune_effort="none")
        def mul_whole_by_row(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile_n in hl.tile(x.size(1), block_size=32):
                out[:, tile_n] = x[:, :] * y[:, tile_n]
            return out

        @helion.kernel(autotune_effort="none")
        def mul_row_weight_join(
            x: torch.Tensor, w: torch.Tensor, z: torch.Tensor
        ) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile_m in hl.tile(x.size(0)):
                out[tile_m, :] = x[tile_m, :] * (w[:, None, :] * z[:, :]).squeeze(1)
            return out

        @helion.kernel(autotune_effort="none")
        def mul_row_weight_normalized(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile_m in hl.tile(x.size(0)):
                v = w[:, None, :]
                v = v / v.abs().sum(-1, keepdim=True)
                out[tile_m, :] = x[tile_m, :] * v.squeeze(1)
            return out

        torch.manual_seed(0)
        x = torch.randn(64, device=DEVICE)
        t = torch.randn(5, device=DEVICE)
        scale = torch.tensor(2, dtype=torch.int32, device=DEVICE)
        row = torch.randn(1, 256, device=DEVICE)
        rows = torch.randn(4, 256, device=DEVICE)
        w = torch.randn(1, 256, device=DEVICE)
        z = torch.randn(1, 256, device=DEVICE)
        b = torch.randn(256, device=DEVICE)
        # A rank-0 input sends the 1-D loop down the broadcast path, which must
        # still read t whole. A 2-D loop keeps its per-tile loads of a weight
        # that the forward reads whole along the loop's own axes, also when a
        # squeeze drops an axis that its subscript inserts, after a rank-0
        # scale, other whole reads or a reduction with keepdim. An input read
        # whole with more than one axis still sets the iteration shape, and a
        # scan with no tiled axis reads every input whole.
        cases = (
            ("1d", bin_count, (x, t), lambda x, t: (x.unsqueeze(1) > t).sum(1) * x),
            (
                "1d_rank0_input",
                bin_count_scaled,
                (x, t, scale),
                lambda x, t, scale: (x.unsqueeze(1) > t).sum(1) * x * scale,
            ),
            ("2d_same_rank_weight", add_row_weight, (row, w), operator.add),
            ("2d_squeezed_weight", mul_row_weight_squeeze, (row, w), operator.mul),
            (
                "2d_squeezed_weight_rows",
                mul_row_weight_squeeze,
                (rows, w),
                operator.mul,
            ),
            (
                "2d_scaled_squeezed_weight",
                mul_row_weight_scaled_squeeze,
                (rows, w, scale),
                lambda x, w, scale: x * (w * scale),
            ),
            (
                "2d_joined_squeezed_weights",
                mul_joined_weights_squeeze,
                (rows, w, z),
                lambda x, w, z: x * (w * z * w),
            ),
            (
                "2d_leading_axis_weight_and_bias",
                mul_leading_weight_bias_squeeze,
                (rows, w, b),
                lambda x, w, b: x * (w * b),
            ),
            (
                "1d_loop_whole_2d_input",
                add_whole_rows,
                (torch.randn(8, 32, device=DEVICE), torch.randn(32, device=DEVICE)),
                operator.add,
            ),
            (
                "1d_loop_whole_2d_input_by_int_row",
                mul_whole_by_row,
                (
                    torch.randn(8, 32, device=DEVICE),
                    torch.randint(1, 4, (1, 32), dtype=torch.int32, device=DEVICE),
                ),
                operator.mul,
            ),
            (
                "2d_inserted_axis_beside_row",
                mul_row_weight_join,
                (rows, w, z),
                lambda x, w, z: x * (w * z),
            ),
            (
                "2d_keepdim_normalized_weight",
                mul_row_weight_normalized,
                (rows, w),
                lambda x, w: x * (w / w.abs().sum(-1, keepdim=True)),
            ),
            (
                "1d_scan_whole_input",
                scan_whole_compare,
                (x, torch.randn(64, device=DEVICE)),
                lambda x, t: torch.cumsum((x > t) * x, 0),
            ),
        )
        for case, kernel, args, reference in cases:
            with self.subTest(case=case):
                grad_out = torch.randn_like(args[0])
                kernel(*args)
                grads = helion.experimental.backward(kernel, grad_out, *args)
                refs = [a.clone().requires_grad_(a.is_floating_point()) for a in args]
                reference(*refs).backward(grad_out)
                for grad, ref in zip(grads, refs, strict=True):
                    expected = torch.zeros_like(ref) if ref.grad is None else ref.grad
                    torch.testing.assert_close(grad, expected)

    def test_unassigned_tiled_input_grad_is_zero(self):
        @helion.kernel(autotune_effort="none")
        def kernel(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.size(0)):
                out[tile] = (x[tile] > y[tile]) * x[tile]
            return out

        torch.manual_seed(0)
        x = torch.randn(64, device=DEVICE)
        y = torch.randn(64, device=DEVICE)
        grad_out = torch.randn_like(x)
        kernel(x, y)
        (grad_x, grad_y), code, _ = helion.experimental.backward(
            kernel, grad_out, x, y, return_code=True
        )
        x_ref = x.clone().requires_grad_(True)
        ((x_ref > y) * x_ref).backward(grad_out)
        torch.testing.assert_close(grad_x, x_ref.grad)
        torch.testing.assert_close(grad_y, torch.zeros_like(y))
        # Fresh memory is often zero, so the values alone pass without the fix.
        self.assertIn("grad_y = torch.zeros_like(y)", code)

    def test_softmax_3d_last_dim(self):
        @helion.kernel(autotune_effort="none")
        def kernel(x: torch.Tensor) -> torch.Tensor:
            a, b, c = x.shape
            out = torch.empty_like(x)
            for tile_a in hl.tile(a):
                tile = x[tile_a, :, :]
                max_val = tile.amax(-1)
                exp_val = torch.exp(tile - max_val[:, :, None])
                out[tile_a, :, :] = exp_val / exp_val.sum(-1)[:, :, None]
            return out

        self._check_backward(
            kernel,
            lambda x: torch.softmax(x, dim=-1),
            1,
            shape=(4, 8, 32),
        )

    def test_reciprocal_sum_reduction(self):
        @helion.kernel(autotune_effort="none")
        def kernel(x: torch.Tensor) -> torch.Tensor:
            m, n = x.shape
            out = torch.empty([m], dtype=x.dtype, device=x.device)
            for tile_m in hl.tile(m):
                out[tile_m] = torch.reciprocal(x[tile_m, :]).sum(-1)
            return out

        # Inputs are bounded away from zero so the reciprocal stays
        # numerically stable; the looser tolerance accounts for the
        # 1/x derivative's high sensitivity near zero.
        self._check_backward(
            kernel,
            lambda x: torch.reciprocal(x).sum(-1),
            1,
            shape=(32, 64),
            grad_shape=(32,),
            rtol=1e-4,
            atol=1e-4,
            inputs_fn=lambda: [
                torch.randn(32, 64, device=DEVICE, dtype=torch.float32).abs() + 0.1
            ],
        )

    def test_amax_reduction_middle_dim_3d(self):
        @helion.kernel(autotune_effort="none")
        def kernel(x: torch.Tensor) -> torch.Tensor:
            a, b, c = x.shape
            out = torch.empty([a, c], dtype=x.dtype, device=x.device)
            for tile_a in hl.tile(a):
                out[tile_a, :] = x[tile_a, :, :].amax(1)
            return out

        self._check_backward(
            kernel, lambda x: x.amax(1), 1, shape=(8, 16, 32), grad_shape=(8, 32)
        )

    def test_sum_reduction_dim0(self):
        @helion.kernel(autotune_effort="none")
        def kernel(x: torch.Tensor) -> torch.Tensor:
            m, n = x.shape
            out = torch.empty([n], dtype=x.dtype, device=x.device)
            for tile_n in hl.tile(n):
                out[tile_n] = x[:, tile_n].sum(0)
            return out

        self._check_backward(
            kernel, lambda x: x.sum(0), 1, shape=(32, 64), grad_shape=(64,)
        )

    def test_sum_reduction_keepdim(self):
        @helion.kernel(autotune_effort="none")
        def kernel(x: torch.Tensor) -> torch.Tensor:
            m, n = x.shape
            out = torch.empty([m, 1], dtype=x.dtype, device=x.device)
            for tile_m in hl.tile(m):
                out[tile_m, :] = x[tile_m, :].sum(-1, keepdim=True)
            return out

        self._check_backward(
            kernel,
            lambda x: x.sum(-1, keepdim=True),
            1,
            shape=(64, 32),
            grad_shape=(64, 1),
        )

    # A real autotune pass: CuTe compiles each candidate cold (~80s on B200).
    @pytest.mark.slow
    @pytest.mark.timeout(300)
    @skipIfRocm("backward autotuning times out on ROCm")
    def test_backward_autotune(self):
        @helion.kernel(autotune_effort="none")
        def kernel(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.shape):
                out[tile] = torch.sin(x[tile]) * y[tile]
            return out

        # The test only needs to prove the backward kernel goes through a real
        # autotune pass; the stock "quick" profile takes ~30s, so shrink it.
        tiny_pattern_search = PatternSearchConfig(
            initial_population=2, copies=1, max_generations=0
        )
        tiny_profile = AutotuneEffortProfile(
            pattern_search=tiny_pattern_search,
            lfbo_pattern_search=tiny_pattern_search,
            differential_evolution=DifferentialEvolutionConfig(
                population_size=4, max_generations=1
            ),
            random_search=RandomSearchConfig(count=4),
            rebenchmark_threshold=0.9,  # <1.0 disables the rebenchmark pass
        )
        with (
            patch.dict(_PROFILES, {"quick": tiny_profile}),
            patch.dict(
                os.environ,
                {
                    # Pin the seed so the two-config population is reproducible.
                    "HELION_AUTOTUNE_RANDOM_SEED": "123",
                    # LFBOTreeSearch by name: the search the profile shrinks
                    # (lfbo_pattern_search), under every backend. On CuTe
                    # the default at quick effort is the backend's
                    # HeuristicSearch, whose budget the backend gives: the
                    # profile does not shrink it.
                    "HELION_AUTOTUNER": "LFBOTreeSearch",
                },
            ),
        ):
            self._check_backward(
                kernel,
                lambda x, y: torch.sin(x) * y,
                2,
                shape=(64, 32),
                autotune=True,
                autotune_effort="quick",
            )

    def test_example_bmm(self):
        bmm = import_example("bmm").bmm

        # examples/bmm.py uses check(16, 512, 768, 1024)
        B, M, K, N = 4, 32, 48, 64
        self._check_backward(
            bmm,
            lambda a, b: torch.bmm(a, b),
            2,
            inputs_fn=lambda: [
                torch.randn(B, M, K, device=DEVICE, dtype=torch.float32),
                torch.randn(B, K, N, device=DEVICE, dtype=torch.float32),
            ],
            grad_shape=(B, M, N),
            rtol=1e-2,
            # A10G TF32 reduction order can leave an isolated gradient element
            # just above 1e-2 absolute error.
            atol=2e-2,
        )

    def test_example_softmax(self):
        softmax = import_example("softmax").softmax

        # examples/softmax.py uses check(4096, 2560).
        # Use a reduction dim of 32 (not 160): the autograd-generated softmax
        # backward divides repeatedly by the row sum and feeds the result into
        # further reductions, which Triton lowers into a pathologically large
        # kernel once the reduction dim is padded up to 256 (~24s of ptxas,
        # tripping the 60s per-test CI timeout and crashing the xdist worker).
        # See https://github.com/triton-lang/triton/issues/10987.
        # A width-32 reduction avoids that expansion; it exercises the same
        # backward code path and keeps identical fp semantics.
        self._check_backward(
            softmax,
            lambda x: torch.nn.functional.softmax(x, dim=-1),
            1,
            shape=(256, 32),
        )

    def test_example_batch_softmax(self):
        batch_softmax = import_example("batch_softmax").batch_softmax

        # examples/batch_softmax.py uses check(16, 512, 1024)
        self._check_backward(
            batch_softmax,
            lambda x: torch.nn.functional.softmax(x, dim=-1),
            1,
            shape=(4, 32, 64),
            rtol=1e-2,
            atol=1e-2,
        )

    def test_example_geglu(self):
        geglu = import_example("geglu").geglu

        # examples/geglu.py uses 1D shape from config (typically 8192)
        self._check_backward(
            geglu,
            lambda a, b: torch.nn.functional.gelu(a, approximate="tanh") * b,
            2,
            shape=(8192,),
            rtol=1e-5,
            atol=1e-5,
        )

    def test_example_swiglu(self):
        swiglu_fwd = import_example("swiglu").swiglu_fwd

        # examples/swiglu.py uses 1D shape from config (typically 8192)
        self._check_backward(
            swiglu_fwd,
            lambda a, b: torch.nn.functional.silu(a) * b,
            2,
            shape=(8192,),
            rtol=1e-5,
            atol=1e-5,
        )

    @skipIfCute(
        "the scan-hop backward's [M, M] gradient product repeats a block id when "
        "M equals the K chunk; at other M it contracts the computed gradient "
        "carry, which the CuTe matmul fallbacks cannot re-read"
    )
    def test_example_matmul_layernorm(self):
        matmul_layernorm = import_example("matmul_layernorm").matmul_layernorm

        # examples/matmul_layernorm.py uses check(32, 64, 200);
        # use 128 (power-of-2) for clean block_size alignment
        M, K, N = 32, 64, 128
        self._check_backward(
            matmul_layernorm,
            lambda x, y, w, b: torch.nn.functional.layer_norm(x @ y, [N], w, b),
            4,
            inputs_fn=lambda: [
                torch.randn(M, K, device=DEVICE, dtype=torch.float32),
                torch.randn(K, N, device=DEVICE, dtype=torch.float32),
                torch.randn(N, device=DEVICE, dtype=torch.float32),
                torch.randn(N, device=DEVICE, dtype=torch.float32),
            ],
            grad_shape=(M, N),
            rtol=1e-2,
            atol=1e-2,
        )

    @skipIfCute(
        "the scan-hop backward's bmms contract a scaled load (q * scale) and the "
        "computed gradient carry, which the CuTe matmul fallbacks cannot re-read"
    )
    def test_example_attention(self):
        attention = import_example("attention").attention

        # examples/attention.py uses test(2, 32, 1024, 64, HALF_DTYPE)
        B, H, M, D = 2, 2, 64, 32
        self._check_backward(
            attention,
            lambda q, k, v: torch.nn.functional.scaled_dot_product_attention(q, k, v),
            3,
            inputs_fn=lambda: [
                torch.randn(B, H, M, D, device=DEVICE, dtype=torch.float32),
                torch.randn(B, H, M, D, device=DEVICE, dtype=torch.float32),
                torch.randn(B, H, M, D, device=DEVICE, dtype=torch.float32),
            ],
            grad_shape=(B, H, M, D),
            rtol=1e-2,
            atol=1e-2,
        )

    @skipIfCute(
        "the scan-hop backward's Q K^T bmm reduces head_dim across threads with "
        "batch, M and the key chunk already on CuTe's three thread axes"
    )
    @skipIfXPU(
        "Intel's Triton compiler fails in TritonIntelGPURemoveLayoutConversions "
        "on the padded scan-hop backward"
    )
    def test_example_attention_non_divisible_seqlen(self):
        # Non-block-divisible sequence length: the scan zero-pads the key dim
        # and must re-apply the forward's OOB mask, else the softmax is
        # polluted. M=100 is not a multiple of typical block sizes.
        attention = import_example("attention").attention

        B, H, M, D = 1, 2, 100, 32
        self._check_backward(
            attention,
            lambda q, k, v: torch.nn.functional.scaled_dot_product_attention(q, k, v),
            3,
            inputs_fn=lambda: [
                torch.randn(B, H, M, D, device=DEVICE, dtype=torch.float32),
                torch.randn(B, H, M, D, device=DEVICE, dtype=torch.float32),
                torch.randn(B, H, M, D, device=DEVICE, dtype=torch.float32),
            ],
            grad_shape=(B, H, M, D),
            rtol=1e-2,
            atol=1e-2,
        )

    def test_intermediate_buffer(self):
        @helion.kernel(autotune_effort="none")
        def kernel(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            temp = torch.empty_like(x)
            for tile in hl.tile(x.shape):
                temp[tile] = x[tile] * 2
                out[tile] = temp[tile] + 1
            return out

        self._check_backward(
            kernel,
            lambda x: x * 2 + 1,
            1,
            shape=(64, 32),
        )


if __name__ == "__main__":
    unittest.main()
