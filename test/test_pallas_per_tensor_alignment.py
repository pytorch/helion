from __future__ import annotations

import math

import torch
from torch.testing._internal.common_utils import instantiate_parametrized_tests
from torch.testing._internal.common_utils import parametrize

import helion
from helion._testing import DEVICE
from helion._testing import TestCase
from helion._testing import code_and_output
from helion._testing import onlyBackends
from helion._testing import skipUnlessPallas
import helion.language as hl


def _make_attention_2d_lse(*, static_shapes: bool = True):
    @helion.kernel(backend="pallas", static_shapes=static_shapes, fast_math=True)
    def attention_2d_lse(
        q_in: torch.Tensor,
        k_in: torch.Tensor,
        v_in: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        m_dim = q_in.size(-2)
        n_dim = k_in.size(-2)
        head_dim = hl.specialize(q_in.size(-1))
        q_view = q_in.reshape([-1, m_dim, head_dim])
        v_view = v_in.reshape([-1, n_dim, head_dim])
        k_view = k_in.reshape([-1, n_dim, head_dim])
        out = torch.empty_like(q_view)
        lse = torch.empty(
            [q_view.size(0), m_dim], device=q_in.device, dtype=torch.float32
        )
        sm_scale = 1.0 / math.sqrt(head_dim)
        qk_scale = sm_scale * 1.44269504
        for tile_b, tile_m in hl.tile([q_view.size(0), m_dim]):
            m_i = hl.full([tile_b, tile_m], float("-inf"), dtype=torch.float32)
            l_i = torch.full_like(m_i, 1.0)
            acc = hl.zeros([tile_b, tile_m, head_dim], dtype=torch.float32)
            q = q_view[tile_b, tile_m, :]
            for tile_n in hl.tile(v_view.size(1)):
                q_scaled = q * qk_scale
                k = k_view[tile_b, tile_n, :]
                qk = torch.bmm(q_scaled, k.transpose(1, 2), torch.float32)
                m_ij = torch.maximum(m_i, torch.amax(qk, -1))
                qk = qk - m_ij[:, :, None]
                p = torch.exp2(qk)
                l_ij = torch.sum(p, -1)
                alpha = torch.exp2(m_i - m_ij)
                l_i = l_i * alpha + l_ij
                acc = acc * alpha[:, :, None]
                v = v_view[tile_b, tile_n, :]
                p = p.to(v.dtype)
                acc = torch.baddbmm(acc, p, v)
                m_i = m_ij
            acc = acc / l_i[:, :, None]
            lse[tile_b, tile_m] = m_i + torch.log2(l_i)
            out[tile_b, tile_m, :] = acc.to(out.dtype)
        return out.view(q_in.size()), lse.reshape(q_in.size()[:-1])

    return attention_2d_lse


def _reference_attention_and_lse(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    head_dim = q.size(-1)
    sm_scale = 1.0 / math.sqrt(head_dim)
    scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) * sm_scale
    lse = torch.logsumexp(scores, dim=-1) / math.log(2.0)
    probs = torch.softmax(scores, dim=-1).to(v.dtype)
    out = torch.matmul(probs.float(), v.float()).to(q.dtype)
    return out, lse


@onlyBackends(["pallas"])
@skipUnlessPallas("JAX/Pallas TPU not available")
class TestPallasPerTensorAlignment(TestCase):
    def test_attention_2d_lse_no_block_b_inflation_codegen(self) -> None:
        """Issue #2842: 2D lse[B*H, S] must not inflate block_b on 3D Q/K/V/out."""
        kernel = _make_attention_2d_lse(static_shapes=True)
        q = torch.empty(8, 32, 8192, 256, device=DEVICE, dtype=torch.bfloat16)
        k = torch.empty(8, 32, 8192, 256, device=DEVICE, dtype=torch.bfloat16)
        v = torch.empty(8, 32, 8192, 256, device=DEVICE, dtype=torch.bfloat16)
        bound = kernel.bind((q, k, v))

        self.assertEqual(bound.config_spec.block_sizes[0].min_size, 1)
        self.assertLess(bound.config_spec.block_sizes[1].min_size, 128)

        for loop_type in ("unroll", "fori_loop", "emit_pipeline"):
            with self.subTest(loop_type=loop_type):
                cfg = helion.Config(
                    block_sizes=[2, 512, 2048],
                    pallas_loop_type=loop_type,
                    pallas_pre_broadcast=False,
                )
                code = bound.to_code(cfg)
                self.assertIn("_BLOCK_SIZE_0 = int(2)", code)
                self.assertIn("_BLOCK_SIZE_0 = 2", code)
                self.assertNotIn("_BLOCK_SIZE_0 = int(8)", code)
                self.assertIn(
                    "_block_spec_info=["
                    "((2, 512, None), (0, 1, None)), "
                    "((2, None, None), (0, None, None)), "
                    "((2, None, None), (0, None, None)), "
                    "((2, 512, None), (0, 1, None)), "
                    "((2, 512, None), (0, 1, None))]",
                    code,
                )
                self.assertIn("_trailing_unit_dims=[(3, 1)]", code)
                self.assertIn("jnp.expand_dims(", code)
                if loop_type == "emit_pipeline":
                    self.assertIn("_pipeline_vmem_bytes=8388608", code)

    @parametrize(
        "loop_type,static_shapes",
        (
            ("unroll", True),
            ("fori_loop", True),
            ("fori_loop", False),
            ("emit_pipeline", True),
            ("emit_pipeline", False),
        ),
    )
    def test_attention_2d_lse_numerical_correctness(
        self, loop_type: str, static_shapes: bool
    ) -> None:
        """2D lse attention with block_b=2 matches PyTorch reference on out and lse."""
        kernel = _make_attention_2d_lse(static_shapes=static_shapes)
        q = torch.randn(2, 4, 128, 64, device=DEVICE, dtype=torch.bfloat16)
        k = torch.randn(2, 4, 128, 64, device=DEVICE, dtype=torch.bfloat16)
        v = torch.randn(2, 4, 128, 64, device=DEVICE, dtype=torch.bfloat16)
        code, (out, lse) = code_and_output(
            kernel,
            (q, k, v),
            block_sizes=[2, 64, 64],
            pallas_loop_type=loop_type,
            pallas_pre_broadcast=False,
        )
        self.assertIn("_BLOCK_SIZE_0 = 2", code)
        self.assertIn("_trailing_unit_dims=[(3, 1)]", code)
        ref_out, ref_lse = _reference_attention_and_lse(q, k, v)
        self.assertEqual(out.shape, ref_out.shape)
        self.assertEqual(lse.shape, ref_lse.shape)
        torch.testing.assert_close(out, ref_out, atol=5e-2, rtol=2e-2)
        torch.testing.assert_close(lse, ref_lse, atol=5e-2, rtol=2e-2)

    def test_read_only_2d_input_with_3d_tensor(self) -> None:
        """Read-only 2D input sharing block_b=2 with 3D tensors gets p=1 promotion."""

        @helion.kernel(backend="pallas", static_shapes=True)
        def add_2d_bias(x: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile_b, tile_m in hl.tile([x.size(0), x.size(1)]):
                out[tile_b, tile_m, :] = (
                    x[tile_b, tile_m, :] + bias[tile_b, tile_m][:, :, None]
                )
            return out

        x = torch.randn(16, 128, 128, device=DEVICE, dtype=torch.float32)
        bias = torch.randn(16, 128, device=DEVICE, dtype=torch.float32)
        code, result = code_and_output(add_2d_bias, (x, bias), block_sizes=[2, 64])
        self.assertIn("_BLOCK_SIZE_0 = 2", code)
        self.assertIn("_trailing_unit_dims=[(1, 1)]", code)
        self.assertIn("jnp.squeeze(", code)
        torch.testing.assert_close(result, x + bias[:, :, None])

    def test_1d_tensor_sharing_block_b_needs_two_trailing_dims(self) -> None:
        """1D input sharing block_b=2 with 3D tensors gets p=2 trailing unit dims."""

        @helion.kernel(backend="pallas", static_shapes=True)
        def scale_by_1d(x: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile_b, tile_m in hl.tile([x.size(0), x.size(1)]):
                out[tile_b, tile_m, :] = (
                    x[tile_b, tile_m, :] * scale[tile_b][:, None, None]
                )
            return out

        x = torch.randn(16, 64, 128, device=DEVICE, dtype=torch.float32)
        scale = torch.randn(16, device=DEVICE, dtype=torch.float32)
        code, result = code_and_output(scale_by_1d, (x, scale), block_sizes=[2, 32])
        self.assertIn("_BLOCK_SIZE_0 = 2", code)
        self.assertIn("_trailing_unit_dims=[(1, 2)]", code)
        self.assertIn("axis=(-2, -1)", code)
        torch.testing.assert_close(result, x * scale[:, None, None])

    def test_1d_output_sharing_block_m_with_2d_input(self) -> None:
        """1D output sharing block_m=16 with 2D input gets p=1 without inflating input."""

        @helion.kernel(backend="pallas", static_shapes=True)
        def row_sum(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty([x.size(0)], device=x.device, dtype=torch.float32)
            for tile_m in hl.tile(x.size(0)):
                out[tile_m] = x[tile_m, :].to(torch.float32).sum(-1)
            return out

        x = torch.randn(64, 128, device=DEVICE, dtype=torch.bfloat16)
        code, result = code_and_output(row_sum, (x,), block_sizes=[16])
        self.assertIn(
            "_block_spec_info=[((16, None), (0, None)), ((16, None), (0, None))]",
            code,
        )
        self.assertIn("_trailing_unit_dims=[(1, 1)]", code)
        torch.testing.assert_close(result, x.float().sum(-1), atol=1e-2, rtol=1e-2)

    @parametrize("non_contiguous", (False, True))
    def test_inplace_promoted_2d_tensor(self, non_contiguous: bool) -> None:
        """In-place mutated 2D tensor sharing block_b=2 writes back accurately."""

        @helion.kernel(backend="pallas", static_shapes=True)
        def inplace_acc(x: torch.Tensor, acc2d: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile_b, tile_m in hl.tile([x.size(0), x.size(1)]):
                v = x[tile_b, tile_m, :]
                acc2d[tile_b, tile_m] = acc2d[tile_b, tile_m] + v.sum(-1)
                out[tile_b, tile_m, :] = v * 2.0
            return out

        x = torch.randn(16, 64, 128, device=DEVICE, dtype=torch.float32)
        if non_contiguous:
            base = torch.randn(64, 16, device=DEVICE, dtype=torch.float32)
            acc2d = base.transpose(0, 1)
            self.assertFalse(acc2d.is_contiguous())
        else:
            acc2d = torch.randn(16, 64, device=DEVICE, dtype=torch.float32)
        expected_acc = acc2d.clone() + x.sum(-1)
        code, out = code_and_output(inplace_acc, (x, acc2d), block_sizes=[2, 32])
        self.assertIn("_BLOCK_SIZE_0 = 2", code)
        self.assertIn("_trailing_unit_dims=[(1, 1)]", code)
        torch.testing.assert_close(out, x * 2.0)
        torch.testing.assert_close(acc2d, expected_acc, atol=1e-4, rtol=1e-4)

    def test_atomic_on_promoted_2d_tensor(self) -> None:
        """Atomic add on a promoted 2D tensor preserves numerical correctness."""

        @helion.kernel(backend="pallas", static_shapes=True)
        def atomic_row_reduce(x: torch.Tensor, dst: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile_b, tile_m in hl.tile([x.size(0), x.size(1)]):
                v = x[tile_b, tile_m, :]
                hl.atomic_add(dst, [tile_b, tile_m], v.sum(-1))
                out[tile_b, tile_m, :] = v
            return out

        x = torch.randn(16, 64, 128, device=DEVICE, dtype=torch.float32)
        dst = torch.randn(16, 64, device=DEVICE, dtype=torch.float32)
        expected_dst = dst.clone() + x.sum(-1)
        code, out = code_and_output(atomic_row_reduce, (x, dst), block_sizes=[2, 32])
        self.assertIn("_BLOCK_SIZE_0 = 2", code)
        self.assertIn("_trailing_unit_dims=[(1, 1)]", code)
        torch.testing.assert_close(out, x)
        torch.testing.assert_close(dst, expected_dst, atol=1e-4, rtol=1e-4)

    @parametrize("batch_size", (6, 10))
    def test_non_multiple_of_sublane_dims_with_promoted_tensor(
        self, batch_size: int
    ) -> None:
        """Batch sizes not divisible by 8 (e.g. 6, 10) work cleanly at block_b=2."""

        @helion.kernel(backend="pallas", static_shapes=True)
        def non_sublane_multiple_mixed(
            x: torch.Tensor, bias: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor]:
            out = torch.empty_like(x)
            row_out = torch.empty(
                [x.size(0), x.size(1)], device=x.device, dtype=torch.float32
            )
            for tile_b, tile_m in hl.tile([x.size(0), x.size(1)]):
                v = x[tile_b, tile_m, :] + bias[tile_b, tile_m][:, :, None]
                out[tile_b, tile_m, :] = v
                row_out[tile_b, tile_m] = v.sum(-1)
            return out, row_out

        x = torch.randn(batch_size, 128, 128, device=DEVICE, dtype=torch.float32)
        bias = torch.randn(batch_size, 128, device=DEVICE, dtype=torch.float32)
        code, (out, row_out) = code_and_output(
            non_sublane_multiple_mixed, (x, bias), block_sizes=[2, 64]
        )
        self.assertIn(
            "_block_spec_info=["
            "((2, 64, None), (0, 1, None)), "
            "((2, 64, None), (0, 1, None)), "
            "((2, 64, None), (0, 1, None)), "
            "((2, 64, None), (0, 1, None))]",
            code,
        )
        self.assertIn("_trailing_unit_dims=[(1, 1), (3, 1)]", code)
        expected_out = x + bias[:, :, None]
        self.assertEqual(out.shape, expected_out.shape)
        self.assertEqual(row_out.shape, (batch_size, 128))
        torch.testing.assert_close(out, expected_out, atol=1e-4, rtol=1e-4)
        torch.testing.assert_close(row_out, expected_out.sum(-1), atol=1e-3, rtol=1e-3)

    @parametrize("loop_type", ("unroll", "fori_loop", "emit_pipeline"))
    def test_inner_loop_promoted_2d_tensor(self, loop_type: str) -> None:
        """Promoted 2D tensor accessed inside inner loop works across loop types."""

        @helion.kernel(backend="pallas", static_shapes=True)
        def inner_weighted_sum(x: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
            out = torch.empty(
                [x.size(1), x.size(2)], device=x.device, dtype=torch.float32
            )
            for tile_m in hl.tile(x.size(1)):
                acc = hl.zeros([tile_m, x.size(2)], dtype=torch.float32)
                for tile_k in hl.tile(x.size(0)):
                    w = weights[tile_k, tile_m]
                    v = x[tile_k, tile_m, :]
                    acc = acc + (v * w[:, :, None]).sum(0)
                out[tile_m, :] = acc
            return out

        x = torch.randn(8, 64, 128, device=DEVICE, dtype=torch.float32)
        weights = torch.randn(8, 64, device=DEVICE, dtype=torch.float32)
        code, result = code_and_output(
            inner_weighted_sum,
            (x, weights),
            block_sizes=[32, 2],
            pallas_loop_type=loop_type,
        )
        self.assertIn("_BLOCK_SIZE_1 = int(2)", code)
        self.assertIn("_trailing_unit_dims=[(0, 1)]", code)
        expected = (x * weights[:, :, None]).sum(0)
        torch.testing.assert_close(result, expected, atol=1e-4, rtol=1e-4)

    def test_uniform_rank_kernels_preserve_strict_alignment_floor(self) -> None:
        """Uniform-rank kernels must keep strict min_size and emit no trailing dims."""

        @helion.kernel(backend="pallas", static_shapes=True)
        def add_2d(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile_m, tile_n in hl.tile([x.size(0), x.size(1)]):
                out[tile_m, tile_n] = x[tile_m, tile_n] + y[tile_m, tile_n]
            return out

        @helion.kernel(backend="pallas", static_shapes=True)
        def add_1d(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile_n in hl.tile(x.size(0)):
                out[tile_n] = x[tile_n] + y[tile_n]
            return out

        x2 = torch.empty(256, 512, device=DEVICE, dtype=torch.float32)
        y2 = torch.empty(256, 512, device=DEVICE, dtype=torch.float32)
        b2 = add_2d.bind((x2, y2))
        self.assertEqual(b2.config_spec.block_sizes[0].min_size, 8)
        self.assertEqual(b2.config_spec.block_sizes[1].min_size, 128)
        self.assertNotIn(
            "_trailing_unit_dims", b2.to_code(helion.Config(block_sizes=[8, 128]))
        )

        x1 = torch.empty(1024, device=DEVICE, dtype=torch.bfloat16)
        y1 = torch.empty(1024, device=DEVICE, dtype=torch.bfloat16)
        b1 = add_1d.bind((x1, y1))
        self.assertEqual(b1.config_spec.block_sizes[0].min_size, 256)
        self.assertNotIn(
            "_trailing_unit_dims", b1.to_code(helion.Config(block_sizes=[256]))
        )

    def test_jax_fn_and_standalone_export_with_promoted_tensor(self) -> None:
        """Promoted tensors work through kernel.jax_fn and pure-JAX to_code export."""
        import jax.numpy as jnp

        @helion.kernel(
            backend="pallas",
            static_shapes=True,
            config=helion.Config(block_sizes=[2, 64]),
        )
        def mixed_read_write(
            x: torch.Tensor, bias: torch.Tensor
        ) -> tuple[torch.Tensor, torch.Tensor]:
            out = torch.empty_like(x)
            row_out = torch.empty(
                [x.size(0), x.size(1)], device=x.device, dtype=torch.float32
            )
            for tile_b, tile_m in hl.tile([x.size(0), x.size(1)]):
                v = x[tile_b, tile_m, :] + bias[tile_b, tile_m][:, :, None]
                out[tile_b, tile_m, :] = v
                row_out[tile_b, tile_m] = v.sum(-1)
            return out, row_out

        x = torch.randn(10, 128, 128, device=DEVICE, dtype=torch.float32)
        bias = torch.randn(10, 128, device=DEVICE, dtype=torch.float32)
        expected_out = x + bias[:, :, None]
        expected_row = expected_out.sum(-1)

        # (1) Runtime jax_fn
        j_out, j_row = mixed_read_write.jax_fn(
            jnp.asarray(x.cpu().numpy()), jnp.asarray(bias.cpu().numpy())
        )
        torch.testing.assert_close(
            torch.from_numpy(j_out.__array__().copy()),
            expected_out.cpu(),
            atol=1e-4,
            rtol=1e-4,
        )
        torch.testing.assert_close(
            torch.from_numpy(j_row.__array__().copy()),
            expected_row.cpu(),
            atol=1e-3,
            rtol=1e-3,
        )

        # (2) Pure-JAX standalone export (no helion/torch runtime deps)
        bound = mixed_read_write.bind((x, bias))
        jax_code = bound.to_code(
            helion.Config(block_sizes=[2, 64]),
            options=helion.OutputCodeOptions(jax_fn=True, allow_helion_deps=False),
        )
        self.assertIn("_TRAILING_UNIT_DIMS", jax_code)
        ns: dict[str, object] = {}
        exec(jax_code, ns)
        standalone_fn = ns["mixed_read_write"]
        assert callable(standalone_fn)
        s_out, s_row = standalone_fn(
            jnp.asarray(x.cpu().numpy()), jnp.asarray(bias.cpu().numpy())
        )
        torch.testing.assert_close(
            torch.from_numpy(s_out.__array__().copy()),
            expected_out.cpu(),
            atol=1e-4,
            rtol=1e-4,
        )
        torch.testing.assert_close(
            torch.from_numpy(s_row.__array__().copy()),
            expected_row.cpu(),
            atol=1e-3,
            rtol=1e-3,
        )


instantiate_parametrized_tests(TestPallasPerTensorAlignment)
