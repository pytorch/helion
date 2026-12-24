"""Tests for helion.inductor.decision_hook tracing and per-subgraph overrides."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any
import unittest

import pytest
import torch
from torch._inductor import config as inductor_config

from helion._compat import requires_torch_version
from helion._testing import DEVICE
from helion._testing import TestCase
from helion._testing import skipIfNotCUDA
from helion._testing import skipUnlessCuteAvailable

if not requires_torch_version("2.16"):
    pytest.skip("helion.inductor needs torch 2.16", allow_module_level=True)

from helion.inductor import DecisionEvent
from helion.inductor import DecisionPolicy
from helion.inductor import HelionChoices
from helion.inductor import decision_context
from helion.inductor.decision_hook import apply_decision
from helion.inductor.decision_hook import is_active


class _OverridePolicy(DecisionPolicy):
    def use_native_matmul(self, ctx, default):
        s1 = ctx["shapes"][0]
        if s1 and s1[-1] % 16 != 0:
            return False
        return True if default is False else None

    def kernel_backend(self, ctx, default):
        return "triton" if ctx.get("has_reduction") else "cute"

    def can_fuse(self, ctx, default):
        return False if "blocked_op" in ctx["ops"] else None


class TestInductorDecisionHook(TestCase):
    def test_inactive_fast_path_and_trace_only(self) -> None:
        self.assertFalse(is_active())
        self.assertTrue(
            apply_decision(
                "use_native_matmul",
                ops=("mm",),
                shapes=((64, 64), (64, 64)),
                default_decision=True,
                reason="default",
            )
        )
        prev_cache = inductor_config.fx_graph_cache
        with decision_context() as trace:
            self.assertTrue(is_active())
            self.assertFalse(inductor_config.fx_graph_cache)
            res = apply_decision(
                "kernel_backend",
                ops=("aten.add",),
                shapes=(),
                default_decision="cute",
                reason="config.backend=cute",
                node_names=("buf0",),
                extra={"has_reduction": False, "num_nodes": 1},
            )
            self.assertEqual(res, "cute")
        self.assertFalse(is_active())
        self.assertEqual(inductor_config.fx_graph_cache, prev_cache)
        self.assertEqual(len(trace), 1)
        self.assertIsInstance(trace[0], DecisionEvent)
        self.assertFalse(trace[0].overridden)
        self.assertEqual(trace[0].extra, {"has_reduction": False, "num_nodes": 1})

    def test_context_restores_on_exception_and_nesting(self) -> None:
        prev_cache = inductor_config.fx_graph_cache
        with self.assertRaises(RuntimeError), decision_context():
            self.assertFalse(inductor_config.fx_graph_cache)
            raise RuntimeError("boom")
        self.assertFalse(is_active())
        self.assertEqual(inductor_config.fx_graph_cache, prev_cache)

        class _Outer(DecisionPolicy):
            def kernel_backend(self, ctx, default):
                return "cute"

        class _Inner(DecisionPolicy):
            def kernel_backend(self, ctx, default):
                return "triton"

        with decision_context(policy=_Outer()) as outer_trace:
            self.assertEqual(
                apply_decision(
                    "kernel_backend",
                    ops=("aten.add",),
                    shapes=(),
                    default_decision="triton",
                    reason="default",
                ),
                "cute",
            )
            with decision_context(policy=_Inner()) as inner_trace:
                self.assertEqual(
                    apply_decision(
                        "kernel_backend",
                        ops=("aten.add",),
                        shapes=(),
                        default_decision="cute",
                        reason="default",
                    ),
                    "triton",
                )
            self.assertEqual(
                apply_decision(
                    "kernel_backend",
                    ops=("aten.add",),
                    shapes=(),
                    default_decision="triton",
                    reason="default",
                ),
                "cute",
            )
        self.assertEqual(len(outer_trace), 2)
        self.assertEqual(len(inner_trace), 1)

    def test_policy_overrides_clamps_and_validation(self) -> None:
        with decision_context(policy=_OverridePolicy()) as trace:
            r_unaligned = apply_decision(
                "use_native_matmul",
                ops=("mm",),
                shapes=((4096, 780), (780, 1060)),
                default_decision=True,
                reason="default",
            )
            r_ineligible = apply_decision(
                "use_native_matmul",
                ops=("mm",),
                shapes=(),
                default_decision=False,
                reason="ineligible",
                allow_override=False,
            )
            r_red = apply_decision(
                "kernel_backend",
                ops=("aten.sum",),
                shapes=(),
                default_decision="cute",
                reason="config.backend=cute",
                extra={"has_reduction": True},
            )
            r_fuse_opt_out = apply_decision(
                "can_fuse",
                ops=("blocked_op",),
                shapes=(),
                default_decision=True,
                reason="inductor_default",
                allow_override=True,
            )
            r_fuse_clamped = apply_decision(
                "can_fuse",
                ops=("aten.add",),
                shapes=(),
                default_decision=False,
                reason="blocked_masked_or_batchnorm",
                allow_override=False,
            )
        self.assertFalse(r_unaligned)
        self.assertFalse(r_ineligible)
        self.assertEqual(r_red, "triton")
        self.assertFalse(r_fuse_opt_out)
        self.assertFalse(r_fuse_clamped)
        self.assertEqual(
            [e.overridden for e in trace], [True, False, True, True, False]
        )

        class _BadBackend(DecisionPolicy):
            def __init__(self, value: str) -> None:
                self.value = value

            def kernel_backend(self, ctx: dict[str, Any], default: str) -> Any:
                return self.value

        fake_cuda_node = SimpleNamespace(
            get_name=lambda: "buf0",
            node=None,
            is_reduction=lambda: False,
            get_device=lambda: torch.device("cuda"),
        )
        with (
            decision_context(policy=_BadBackend("invalid_backend")),
            self.assertRaisesRegex(ValueError, "invalid backend"),
        ):
            HelionChoices.select_kernel_backend([fake_cuda_node])  # type: ignore[list-item]
        with (
            decision_context(policy=_BadBackend("metal")),
            self.assertRaisesRegex(ValueError, "metal"),
        ):
            HelionChoices.select_kernel_backend([fake_cuda_node])  # type: ignore[list-item]

    @skipIfNotCUDA()
    @skipUnlessCuteAvailable("requires CuTeDSL")
    def test_mixed_backend_compile_on_gpu(self) -> None:
        class _Block(torch.nn.Module):
            def forward(self, x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
                xf = x.float()
                xn = (xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + 1e-5)).to(
                    x.dtype
                )
                y = torch.mm(xn, w)
                return torch.nn.functional.silu(y) + x

        torch._dynamo.reset()
        x = torch.randn(32, 256, device=DEVICE, dtype=torch.bfloat16)
        w = torch.randn(256, 256, device=DEVICE, dtype=torch.bfloat16) * 0.05
        ref = _Block()(x, w)
        compiled = torch.compile(
            _Block(),
            backend="helion",
            options={
                "helion.backend": "triton",
                "helion.native_matmul": False,
                "helion.autotune_effort": "none",
            },
        )

        class _MixedBackendPolicy(DecisionPolicy):
            def kernel_backend(self, ctx, default):
                return "triton" if ctx.get("has_reduction") else "cute"

        with decision_context(policy=_MixedBackendPolicy()) as trace:
            out = compiled(x, w)
        kb = [e for e in trace if e.kind == "kernel_backend"]
        self.assertTrue(len(kb) >= 2)
        self.assertEqual({e.decision for e in kb}, {"triton", "cute"})
        self.assertTrue(any(e.decision == "cute" and e.overridden for e in kb))
        torch.testing.assert_close(out, ref, atol=2e-2, rtol=2e-2)


if __name__ == "__main__":
    unittest.main()
