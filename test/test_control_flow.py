from __future__ import annotations

import ast
import re
import unittest
from unittest.mock import patch

import torch

import helion
from helion import _compat
from helion._compiler.device_ir import IfGraphInfo
from helion._compiler.device_ir import uses_input
from helion._testing import DEVICE
from helion._testing import RefEagerTestBase
from helion._testing import TestCase
from helion._testing import _get_backend
from helion._testing import code_and_output
from helion._testing import in_ref_eager_mode
from helion._testing import onlyBackends
from helion._testing import output_only
from helion._testing import skipIfPallas
from helion._testing import skipIfRefEager
from helion._testing import xfailIfPallas
from helion._testing.constant_membership import filtered_collection_predicate
from helion._testing.constant_membership import filtered_collection_reduction
from helion.autotuner import BooleanFragment
import helion.language as hl


def _same(value: torch.Tensor) -> torch.Tensor:
    return value


def _add_one(value: torch.Tensor, really: bool = True) -> torch.Tensor:
    if really:
        value += 1
    return value


def _one_if_same(value: torch.Tensor, other: torch.Tensor) -> int:
    return 1 if value is other else 2


@onlyBackends(["triton", "pallas", "cute"])
class TestControlFlow(RefEagerTestBase, TestCase):
    @onlyBackends(["triton", "cute"])
    @skipIfRefEager("checks reuse of the compiled binding")
    def test_filtered_host_collection_device_branch(self):
        kernel = helion.kernel(
            filtered_collection_predicate,
            config=helion.Config(block_sizes=[8]),
        )
        x = torch.arange(7, device=DEVICE, dtype=torch.float32)
        original = x.clone()
        bound = kernel.bind((x, 3, "truth", True))
        for limit, bias in ((3, 7), (0, 3), (3, 7)):
            self.assertIs(kernel.bind((x, limit, "truth", True)), bound)
            torch.testing.assert_close(
                kernel(x, limit, "truth", True), x + bias, rtol=0, atol=0
            )
        torch.testing.assert_close(x, original, rtol=0, atol=0)

    @onlyBackends(["triton", "cute"])
    @skipIfRefEager("checks reuse of the compiled binding")
    def test_filtered_host_reduction_passes_current_scalar(self):
        x = torch.arange(7, device=DEVICE, dtype=torch.float32)
        for form in ("sum", "float", "any", "shape"):
            kernel = helion.kernel(
                filtered_collection_reduction,
                config=helion.Config(block_sizes=[8]),
            )
            bound = kernel.bind((x, 3, form))
            for limit in (9, 0, 1, 9):
                self.assertIs(kernel.bind((x, limit, form)), bound)
                choices = x.shape if form == "shape" else (1, 2, 3)
                values = [value for value in choices if value > limit]
                bias = {
                    "sum": sum(values),
                    "shape": sum(values),
                    "float": sum(values, 0.5),
                    "any": any(values),
                }[form]
                torch.testing.assert_close(
                    kernel(x, limit, form), x + bias, rtol=0, atol=0
                )

    def test_if_arg(self):
        @helion.kernel()
        def fn(x, v):
            out = torch.empty_like(x)
            for tile in hl.tile(x.size()):
                if 3 < v < 7:
                    out[tile] = torch.sigmoid(x[tile])
                else:
                    out[tile] = torch.sin(x[tile])
            return out

        x = torch.randn([512, 512], device=DEVICE)
        code0, result = code_and_output(
            fn,
            (x, 5),
        )
        torch.testing.assert_close(result, torch.sigmoid(x))
        code1, result = code_and_output(
            fn,
            (x, 10),
        )
        torch.testing.assert_close(result, torch.sin(x))
        self.assertEqual(code0, code1)

    def test_if_branch_modifies_nonlocal_var(self):
        @helion.kernel()
        def fn(x, v):
            out = torch.empty_like(x)
            for tile in hl.tile(x.size()):
                delta = torch.zeros_like(x[tile])
                if 3 < v < 7:
                    delta += 1.0
                    out[tile] = torch.sigmoid(x[tile])
                else:
                    delta += 2.0
                    out[tile] = torch.sin(x[tile])
                out[tile] = out[tile] + delta
            return out

        x = torch.randn([512, 512], device=DEVICE)
        code0, result = code_and_output(
            fn,
            (x, 5),
        )
        torch.testing.assert_close(result, torch.sigmoid(x) + 1.0)
        code1, result = code_and_output(
            fn,
            (x, 10),
        )
        torch.testing.assert_close(result, torch.sin(x) + 2.0)
        self.assertEqual(code0, code1)

    def test_if_arg_indexed_scalar(self):
        @helion.kernel
        def fn(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            output = torch.zeros_like(x)

            for idx in hl.grid(x.shape[0]):
                # Since `y[idx]` is a scalar, comparing it against 0 will also create a scalar.
                if y[idx] != 0:
                    output[idx] = x[idx] * 2
                else:
                    output[idx] = x[idx]

            return output

        x = torch.tensor([1.0, 2.0, 3.0, 4.0], device=DEVICE)
        y = torch.tensor([0, 1, 0, 1], device=DEVICE, dtype=torch.int32)
        expected = torch.tensor([1.0, 4.0, 3.0, 8.0], device=DEVICE)
        code, result = code_and_output(
            fn,
            (x, y),
        )
        torch.testing.assert_close(result, expected)

    @skipIfPallas("requires per-element tiling unavailable for small 1D tensors on TPU")
    @skipIfRefEager(
        "Test is block size dependent which is not supported in ref eager mode"
    )
    def test_if_arg_tensor_sum(self):
        @helion.kernel
        def fn(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            output = torch.zeros_like(x)

            for tile in hl.tile(x.shape[0]):
                # Since `y[idx]` is a tensor, comparing it against 0 will also create a tensor.
                # if condition must takes a scalar, therefore we call .sum() to reduce the tensor to a scalar.
                if (y[tile] != 0).sum():
                    output[tile] = x[tile] * 2
                if (
                    y[tile] == 0
                ).sum():  # TODO(yf225): `else:` raises MLIR error in Triton, so we use a second if.
                    output[tile] = x[tile]

            return output

        x = torch.tensor([1.0, 2.0, 3.0, 4.0], device=DEVICE)
        y = torch.tensor([0, 1, 0, 1], device=DEVICE, dtype=torch.int32)
        expected = torch.tensor([1.0, 4.0, 3.0, 8.0], device=DEVICE)
        code, result = code_and_output(
            fn,
            (x, y),
            block_size=1,
        )
        torch.testing.assert_close(result, expected)

    @skipIfPallas("requires per-element tiling unavailable for small 1D tensors on TPU")
    @skipIfRefEager(
        "Test is block size dependent which is not supported in ref eager mode"
    )
    def test_if_stores_to_host_tensor_list(self):
        @helion.kernel
        def fn(x: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            outputs = [torch.zeros_like(x), torch.zeros_like(x)]
            for tile in hl.tile(x.shape[0]):
                if (y[tile] != 0).sum():
                    for output in outputs:
                        output[tile] = x[tile] * 2
            return outputs[0], outputs[1]

        x = torch.tensor([1.0, 2.0, 3.0, 4.0], device=DEVICE)
        y = torch.tensor([0, 1, 0, 1], device=DEVICE, dtype=torch.int32)
        expected = torch.tensor([0.0, 4.0, 0.0, 8.0], device=DEVICE)
        code, (first, second) = code_and_output(fn, (x, y), block_size=1)
        torch.testing.assert_close(first, expected)
        torch.testing.assert_close(second, expected)

    @patch.object(_compat, "_supports_tensor_descriptor", lambda: False)
    def test_constant_true(self):
        @helion.kernel(
            config={
                "block_sizes": [128, 1],
                "flatten_loop": True,
                "indexing": "block_ptr",
            }
        )
        def fn(x):
            out = torch.empty_like(x)
            v = 4
            for tile in hl.tile(x.size()):
                if 3 < v < 7:
                    out[tile] = torch.sigmoid(x[tile])
                else:
                    out[tile] = torch.sin(x[tile])
            return out

        x = torch.randn([512, 512], device=DEVICE)
        code, result = code_and_output(
            fn,
            (x,),
        )
        torch.testing.assert_close(result, torch.sigmoid(x))

    @patch.object(_compat, "_supports_tensor_descriptor", lambda: False)
    def test_constant_false(self):
        @helion.kernel(config={"block_size": [32, 32], "indexing": "block_ptr"})
        def fn(x):
            out = torch.empty_like(x)
            v = 15
            for tile in hl.tile(x.size()):
                if 3 < v < 7:
                    out[tile] = torch.sigmoid(x[tile])
                else:
                    out[tile] = torch.sin(x[tile])
            return out

        x = torch.randn([512, 512], device=DEVICE)
        code, result = code_and_output(
            fn,
            (x,),
        )
        torch.testing.assert_close(result, torch.sin(x))

    def test_constant_branch_true_simple(self):
        @helion.kernel()
        def fn(x):
            out = torch.empty_like(x)
            v = 4
            for tile in hl.tile(x.size()):
                if 3 < v < 7:
                    out[tile] = torch.sigmoid(x[tile])
                else:
                    out[tile] = torch.sin(x[tile])
            return out

        x = torch.randn([512, 512], device=DEVICE)
        code, result = code_and_output(fn, (x,))
        torch.testing.assert_close(result, torch.sigmoid(x), rtol=1e-5, atol=1e-5)

    def test_constant_branch_false_simple(self):
        @helion.kernel()
        def fn(x):
            out = torch.empty_like(x)
            v = 15
            for tile in hl.tile(x.size()):
                if 3 < v < 7:
                    out[tile] = torch.sigmoid(x[tile])
                else:
                    out[tile] = torch.sin(x[tile])
            return out

        x = torch.randn([512, 512], device=DEVICE)
        code, result = code_and_output(fn, (x,))
        torch.testing.assert_close(result, torch.sin(x), rtol=1e-5, atol=1e-5)

    def test_if_arg_side_effect(self):
        """Test that lax.cond is used for scalar predicates with side effects.

        Both branches write to different outputs — jnp.where would incorrectly
        execute both branches, but lax.cond only executes the taken branch.
        """

        @helion.kernel()
        def fn(x: torch.Tensor, v: int) -> tuple[torch.Tensor, torch.Tensor]:
            out_a = torch.zeros_like(x)
            out_b = torch.zeros_like(x)
            for tile in hl.tile(x.size()):
                if v > 0:
                    out_a[tile] = x[tile] + 1.0
                else:
                    out_b[tile] = x[tile] + 2.0
            return out_a, out_b

        x = torch.randn([512, 512], device=DEVICE)

        # v=1: only out_a should be written
        code, (out_a, out_b) = code_and_output(fn, (x, 1))
        torch.testing.assert_close(out_a, x + 1.0, rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(out_b, torch.zeros_like(x), rtol=1e-5, atol=1e-5)

        # v=-1: only out_b should be written
        code, (out_a, out_b) = code_and_output(fn, (x, -1))
        torch.testing.assert_close(out_a, torch.zeros_like(x), rtol=1e-5, atol=1e-5)
        torch.testing.assert_close(out_b, x + 2.0, rtol=1e-5, atol=1e-5)

    @skipIfPallas("atomic_add not supported on Pallas")
    def test_error_in_non_taken_branch(self):
        def mul_relu_block_back_spec(x, y, dz):
            z = torch.relu(x * y[:, None])
            grad_x, grad_y = torch.autograd.grad(z, [x, y], dz, retain_graph=True)
            return grad_x, grad_y

        @helion.kernel(config=helion.Config(block_sizes=[32, 32]))
        def mul_relu_block_backward_kernel(
            x: torch.Tensor,
            y: torch.Tensor,
            dz: torch.Tensor,
            use_atomics: hl.constexpr = False,
        ):
            # Get tensor sizes
            m, n = x.shape
            # Create output tensor for gradients
            dx = torch.empty_like(x)

            if use_atomics:
                dy = torch.zeros_like(y)
            else:
                dy = torch.empty_like(x)

            # Use Helion to tile the computation
            for tile_i, tile_j in hl.tile([m, n]):
                # Get input tiles
                x_tile = x[tile_i, tile_j]
                y_tile = y[tile_i]
                dz_tile = dz[tile_i, tile_j]

                # For ReLU, gradient is 1 where input > 0, 0 otherwise
                relu_mask = (x_tile * y_tile[:, None]) > 0
                # Chain rule: dx = dz * relu_grad * y
                relu_grad = torch.where(relu_mask, 1, 0)
                dx[tile_i, tile_j] = dz_tile * relu_grad * y_tile[:, None]

                # Chain rule: dy = dz * relu_grad * x -> backwards of broadcast(sum)
                if use_atomics:
                    local_dy_grad = torch.sum(dz_tile * relu_grad * x_tile, dim=1)
                    hl.atomic_add(dy, [tile_i], local_dy_grad)
                else:
                    local_dy_grad = dz_tile * relu_grad * x_tile
                    dy[tile_i, tile_j] = local_dy_grad

            if use_atomics:
                return dx, dy
            return dx, dy.sum(axis=-1)

        x = torch.randn(512, 1024, device=DEVICE, requires_grad=True)
        y = torch.randn(512, device=DEVICE, requires_grad=True)
        dz = torch.randn(512, 1024, device=DEVICE)
        expected = mul_relu_block_back_spec(x, y, dz)
        torch.testing.assert_close(
            mul_relu_block_backward_kernel(x, y, dz, False),
            expected,
            atol=1e-4,
            rtol=1e-4,
        )
        code, output = code_and_output(
            mul_relu_block_backward_kernel,
            (x, y, dz, True),
        )
        torch.testing.assert_close(
            output,
            expected,
            atol=1e-4,
            rtol=1e-4,
        )

    def test_if_new_variable_in_static_range(self):
        """Test that variables defined inside if/else within static_range work correctly.

        When a host bool gates an if/else inside hl.static_range, the variable
        assigned in the branches must be available after the if/else.
        Regression test for https://github.com/pytorch/helion/issues/1584
        """

        @helion.kernel()
        def fn(x: torch.Tensor, flag: bool) -> torch.Tensor:
            T, D = x.shape
            y = torch.empty_like(x)
            for tile_t, tile_d in hl.tile([T, D]):
                acc = hl.zeros([tile_t, tile_d], dtype=torch.float32)
                for iw in hl.static_range(2):
                    if flag and iw == 0:
                        val = x[tile_t, tile_d].to(torch.float32) + 1
                    else:
                        val = x[tile_t, tile_d].to(torch.float32)
                    acc = acc + val
                y[tile_t, tile_d] = acc.to(y.dtype)
            return y

        x = torch.randn(4, 64, dtype=torch.bfloat16, device=DEVICE)

        # flag=True: first iteration adds 1, second doesn't
        code, result = code_and_output(fn, (x, True))
        expected = (x.float() + 1 + x.float()).to(x.dtype)
        torch.testing.assert_close(result, expected)

        # flag=False: neither iteration adds 1
        code, result = code_and_output(fn, (x, False))
        expected = (x.float() + x.float()).to(x.dtype)
        torch.testing.assert_close(result, expected)

    @skipIfPallas("Pallas gather supports only dim-0 indirect indexing")
    def test_grid_if_reduction_rolling_branch_graph_ids(self):
        """Test for reductions under branch-by-grid control flow.

        Reduction rolling must inspect both _if branch graph ids. The _if node
        also carries branch args, so unpacking the old 3-arg form misses this
        case before codegen.
        """

        # This branch-by-grid pattern is used by the fused kernel work in
        # https://github.com/vllm-project/vllm/pull/38595.
        @helion.kernel(static_shapes=False)
        def fn(
            a: torch.Tensor,
            b: torch.Tensor,
            c: torch.Tensor,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            t = a.size(0)
            ha = hl.specialize(a.shape[1])
            hc = hl.specialize(c.shape[1])
            hmax = hl.specialize(max(a.shape[1], c.shape[1]))
            da = hl.specialize(a.shape[2])
            db = hl.specialize(b.shape[2])
            dc = hl.specialize(c.shape[2])

            out_a = torch.empty_like(a, dtype=torch.float32)
            out_b = torch.empty_like(b, dtype=torch.float32)
            out_c = torch.empty_like(c, dtype=torch.float32)

            for pid, tile_t, tile_h in hl.grid([3, t, hmax]):
                if pid == 0:
                    if tile_h < ha:
                        a_offsets = hl.arange(0, da)
                        a_vals = a[tile_t, tile_h, a_offsets].to(torch.float32)
                        a_scale = torch.rsqrt(
                            torch.sum(a_vals * a_vals, dim=-1) / da + 1.0e-6
                        )
                        out_a[tile_t, tile_h, a_offsets] = a_vals * a_scale
                elif pid == 1:
                    if tile_h < ha:
                        b_offsets = hl.arange(0, db)
                        b_vals = b[tile_t, tile_h, b_offsets].to(torch.float32)
                        b_scale = torch.amax(torch.abs(b_vals), dim=-1)
                        out_b[tile_t, tile_h, b_offsets] = b_vals / b_scale
                elif pid == 2:
                    if tile_h < hc:
                        c_offsets = hl.arange(0, dc)
                        c_vals = c[tile_t, tile_h, c_offsets].to(torch.float32)
                        out_c[tile_t, tile_h, c_offsets] = c_vals + 1.0
            return out_a, out_b, out_c

        t, ha, hc = 4, 8, 12
        da, db, dc = 32, 64, 16
        a = torch.randn(t, ha, da, device=DEVICE, dtype=torch.bfloat16)
        b = torch.randn(t, ha, db, device=DEVICE, dtype=torch.bfloat16)
        c = torch.randn(t, hc, dc, device=DEVICE, dtype=torch.bfloat16)

        code, result = code_and_output(fn, (a, b, c))
        a_ref = a.float()
        a_scale = torch.rsqrt(
            torch.sum(a_ref * a_ref, dim=-1, keepdim=True) / da + 1.0e-6
        )
        b_ref = b.float()
        b_scale = torch.amax(torch.abs(b_ref), dim=-1, keepdim=True)
        expected = (a_ref * a_scale, b_ref / b_scale, c.float() + 1.0)
        for actual, expected_tensor in zip(result, expected, strict=True):
            torch.testing.assert_close(
                actual, expected_tensor, rtol=1.0e-2, atol=1.0e-2
            )

    @skipIfPallas("Pallas gather supports only dim-0 indirect indexing")
    def test_grid_if_reduction_keepdim_true(self):
        @helion.kernel(static_shapes=False)
        def fn(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x, dtype=torch.float32)
            n = x.size(0)
            d = hl.specialize(x.shape[1])
            for pid, row in hl.grid([2, n]):
                if pid == 0:
                    offsets = hl.arange(0, d)
                    vals = x[row, offsets].to(torch.float32)
                    scale = torch.sum(vals * vals, dim=-1, keepdim=True)
                    out[row, offsets] = vals / scale
            return out

        x = torch.randn(4, 32, device=DEVICE, dtype=torch.bfloat16)
        _, output = code_and_output(fn, (x,))
        expected = x.float() / torch.sum(x.float() * x.float(), dim=-1, keepdim=True)
        torch.testing.assert_close(output, expected, rtol=1e-4, atol=1e-4)

    @skipIfPallas("tensor gather indexing not supported on Pallas")
    def test_optional_tensor_is_none_constexpr(self):
        """Test that `tensor is None` and `tensor is not None` are evaluated as constexpr.

        When an optional tensor parameter is None or not None, the condition should
        be evaluated at compile time and only the relevant branch should be processed.
        """

        @helion.kernel()
        def fn_with_optional(
            data: torch.Tensor,
            optional_indices: torch.Tensor | None,
        ) -> torch.Tensor:
            n = data.size(0)
            out = torch.empty_like(data)
            for tile in hl.tile(n):
                if optional_indices is not None:
                    # Use provided indices
                    idx = optional_indices[tile]
                    out[tile] = data[idx]
                else:
                    # Use identity indices (just copy)
                    out[tile] = data[tile]
            return out

        data = torch.randn(64, device=DEVICE)

        # Test with None - should use else branch
        code_none, result_none = code_and_output(fn_with_optional, (data, None))
        torch.testing.assert_close(result_none, data)
        # Verify that the generated code doesn't have optional_indices at all
        # (it's been eliminated since it's None)
        self.assertNotIn("optional_indices", code_none.split("def fn_with_optional")[0])

        # Test with tensor - should use if branch
        indices = torch.randperm(64, device=DEVICE)
        code_tensor, result_tensor = code_and_output(fn_with_optional, (data, indices))
        expected = data[indices]
        torch.testing.assert_close(result_tensor, expected)
        # Verify that optional_indices IS used in the tensor case
        self.assertIn("optional_indices", code_tensor.split("def fn_with_optional")[0])

    def test_if_not_symbolic_condition(self):
        """``not`` of a tile-dependent condition is traced, not decided at trace time."""

        @helion.kernel(static_shapes=True)
        def fn(x: torch.Tensor) -> torch.Tensor:
            out = torch.zeros_like(x)
            for tile_m in hl.tile(x.size(0), block_size=8):
                if not (tile_m.begin < 8):
                    out[tile_m, :] = x[tile_m, :] + 1
                if not (tile_m.begin < 16):
                    out[tile_m, :] = out[tile_m, :] * 2
                else:
                    out[tile_m, :] = out[tile_m, :] - 1
                if not tile_m.id:
                    out[tile_m, :] = out[tile_m, :] + 10
                ends_early = not (tile_m.end > 24)
                if not ends_early:
                    out[tile_m, :] = out[tile_m, :] + 100
            return out

        x = torch.randn([32, 16], device=DEVICE)
        expected = torch.zeros_like(x)
        expected[8:] = x[8:] + 1
        expected[16:] *= 2
        expected[:16] -= 1
        expected[:8] += 10
        expected[24:] += 100
        _, result = code_and_output(fn, (x,))
        torch.testing.assert_close(result, expected)

    def test_if_not_in_bool_op(self):
        """A traced ``not`` combines with ``and`` instead of folding the branch away."""

        @helion.kernel(static_shapes=True)
        def fn(x: torch.Tensor, k: int) -> torch.Tensor:
            out = torch.zeros_like(x)
            for tile_m in hl.tile(x.size(0), block_size=8):
                if tile_m.begin >= 8 and tile_m.id != k and not (tile_m.end > 24):
                    out[tile_m, :] = x[tile_m, :] + 1
            return out

        x = torch.randn([32, 16], device=DEVICE)
        for k, rows in ((1, slice(16, 24)), (2, slice(8, 16))):
            expected = torch.zeros_like(x)
            expected[rows] = x[rows] + 1
            _, result = code_and_output(fn, (x, k))
            torch.testing.assert_close(result, expected)

    def test_if_not_loaded_scalar(self):
        """``not`` of a loaded integer scalar is ``== 0``."""

        @helion.kernel(static_shapes=True)
        def fn(x: torch.Tensor, flags: torch.Tensor) -> torch.Tensor:
            out = torch.zeros_like(x)
            for tile_m in hl.tile(x.size(0), block_size=8):
                if not flags[tile_m.id]:
                    out[tile_m, :] = x[tile_m, :] + 1
            return out

        x = torch.randn([32, 16], device=DEVICE)
        flags = torch.tensor([1, 0, 2, 0], device=DEVICE, dtype=torch.int32)
        expected = torch.zeros_like(x)
        expected[8:16] = x[8:16] + 1
        expected[24:] = x[24:] + 1
        _, result = code_and_output(fn, (x, flags))
        torch.testing.assert_close(result, expected)

    @xfailIfPallas(
        "Pallas lowers only statically counted while loops (StaticLoopUnroller)"
    )
    def test_while_not_condition(self):
        @helion.kernel(autotune_effort="none")
        def fn(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.shape):
                acc = torch.zeros_like(x[tile])
                steps = torch.zeros([], device=x.device, dtype=torch.int32)
                while not (steps >= 4):
                    acc = acc + 1
                    steps = steps + 1
                out[tile] = acc
            return out

        x = torch.zeros(16, device=DEVICE, dtype=torch.float32)
        _, result = code_and_output(fn, (x,))
        torch.testing.assert_close(result, torch.full_like(x, 4.0))

    @skipIfRefEager("ref eager mode evaluates the conditional expression in Python")
    def test_conditional_expression_not_symbolic_condition_is_rejected(self):
        @helion.kernel(static_shapes=True)
        def fn(x: torch.Tensor) -> torch.Tensor:
            out = torch.zeros_like(x)
            for tile_m in hl.tile(x.size(0), block_size=8):
                scale = 2.0 if not (tile_m.begin < 8) else 3.0
                out[tile_m, :] = x[tile_m, :] * scale
            return out

        x = torch.randn([32, 16], device=DEVICE)
        with self.assertRaisesRegex(
            helion.exc.StatementNotSupported, "dynamic conditional expression"
        ):
            fn.bind((x,))

    @skipIfRefEager("ref eager raises PyTorch's RuntimeError")
    def test_not_of_tile_is_ambiguous(self):
        # As in PyTorch, a tensor of many elements has no single truth value;
        # ``not v`` must not silently become the elementwise ``v == 0``.
        @helion.kernel(static_shapes=True)
        def fn(x: torch.Tensor) -> torch.Tensor:
            out = torch.zeros_like(x)
            for tile_m in hl.tile(x.size(0)):
                v = x[tile_m]
                out[tile_m] = v + (not v)
            return out

        x = torch.randn([64], device=DEVICE)
        with self.assertRaisesRegex(
            helion.exc.TypeInferenceError, "more than one value is ambiguous"
        ):
            fn.bind((x,))

    @skipIfRefEager("checks the device IR")
    def test_if_not_tile_keeps_tensor_predicate(self):
        # ``if not v:`` is ``if v:`` with the branches swapped, so each backend
        # lowers (or rejects) the tile predicate as it does for ``if v:``.
        @helion.kernel(static_shapes=True)
        def fn(x: torch.Tensor) -> torch.Tensor:
            out = torch.zeros_like(x)
            for tile_m in hl.tile(x.size(0)):
                v = x[tile_m]
                if not v:
                    out[tile_m] = v + 1
                else:
                    out[tile_m] = v - 1
            return out

        graphs = fn.bind(
            (torch.randn([64], device=DEVICE),)
        ).host_function.device_ir.graphs
        [if_graph] = [graph for graph in graphs if isinstance(graph, IfGraphInfo)]
        self.assertTrue(if_graph.predicate_is_tensor)
        else_branch = if_graph.else_branch
        assert isinstance(else_branch, int)

        def targets(graph: torch.fx.Graph) -> set[object]:
            return {node.target for node in graph.nodes}

        self.assertIn(torch.ops.aten.sub.Tensor, targets(if_graph.graph))
        self.assertIn(torch.ops.aten.add.Tensor, targets(graphs[else_branch].graph))


@onlyBackends(["triton", "cute"])
class TestUniformBranchBarriers(RefEagerTestBase, TestCase):
    @skipIfRefEager("checks the barrier placement in the generated code")
    def test_uniform_branch_orders_racing_accesses(self):
        # Inside the branch, the full-row store and the per-column update
        # address ``out`` through different threads.  The condition (a grid
        # tile's begin or an ``hl.grid`` index against a kernel argument, or a
        # flag nothing in the kernel writes) is one value per CTA, so CuTe can
        # order them with a block-wide barrier inside the branch instead of
        # rejecting the kernel.
        @helion.kernel(static_shapes=True, autotune_effort="none")
        def by_tile(x: torch.Tensor, rows: int) -> torch.Tensor:
            m, n = x.size()
            out = torch.zeros_like(x)
            for tile_m in hl.tile(m, block_size=8):
                if tile_m.begin < rows:
                    out[tile_m, :] = x[tile_m, :] + 1
                    for tile_n in hl.tile(n, block_size=8):
                        out[tile_m, tile_n] += x[tile_m, tile_n]
            return out

        @helion.kernel(static_shapes=True, autotune_effort="none")
        def by_grid(x: torch.Tensor, rows: int) -> torch.Tensor:
            m, n = x.size()
            out = torch.zeros_like(x)
            for i in hl.grid(m):
                if i < rows:
                    out[i, :] = x[i, :] + 1
                    for tile_n in hl.tile(n, block_size=8):
                        out[i, tile_n] += x[i, tile_n]
            return out

        @helion.kernel(static_shapes=True, autotune_effort="none")
        def by_loaded_flag(x: torch.Tensor, flags: torch.Tensor) -> torch.Tensor:
            m, n = x.size()
            out = torch.zeros_like(x)
            for tile_m in hl.tile(m, block_size=8):
                # Nothing in the kernel can write ``flags`` (only the fresh
                # ``out`` is written): every thread loads the same flag.
                if flags[tile_m.begin] > 0:
                    out[tile_m, :] = x[tile_m, :] + 1
                    for tile_n in hl.tile(n, block_size=8):
                        out[tile_m, tile_n] += x[tile_m, tile_n]
            return out

        x = torch.randn(32, 16, device=DEVICE)
        flags = (torch.arange(32, device=DEVICE) < 16).to(torch.float32)
        expected = torch.zeros_like(x)
        expected[:16] = 2 * x[:16] + 1
        for kernel, args in (
            (by_tile, (x, 16)),
            (by_grid, (x, 16)),
            (by_loaded_flag, (x, flags)),
        ):
            with self.subTest(kernel=kernel.name):
                code, result = code_and_output(kernel, args)
                torch.testing.assert_close(result, expected)
                if _get_backend() == "cute":
                    self.assertTrue(
                        any(
                            "cute.arch.sync_threads()" in ast.unparse(node.body)
                            for node in ast.walk(ast.parse(code))
                            if isinstance(node, ast.If)
                        ),
                        code,
                    )


# Triton and CuTe emit Python ``if``/``for`` statements that assign the
# variables the phi after them merges (Pallas returns branch and loop values
# from ``lax.cond``/``fori_loop`` instead).
@onlyBackends(["triton", "cute"])
class TestControlFlowJoins(RefEagerTestBase, TestCase):
    def test_loop_keeps_fp32_accumulators_as_emitted(self):
        # Only values whose DSL type can drift are joined; an fp32 accumulator
        # of a reduction or matmul loop keeps the loop exactly as emitted.
        @helion.kernel(static_shapes=False)
        def row_sums(x: torch.Tensor) -> torch.Tensor:
            m, n = x.shape
            out = torch.empty([m], dtype=torch.float32, device=x.device)
            for tile_m in hl.tile(m):
                acc = hl.zeros([tile_m], dtype=torch.float32)
                for tile_n in hl.tile(n, block_size=16):
                    acc = acc + x[tile_m, tile_n].to(torch.float32).sum(-1)
                out[tile_m] = acc
            return out

        @helion.kernel(static_shapes=False)
        def matmul(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            m, k = x.shape
            n = y.size(1)
            out = torch.empty([m, n], dtype=torch.float32, device=x.device)
            for tile_m, tile_n in hl.tile([m, n]):
                acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
                for tile_k in hl.tile(k, block_size=16):
                    acc = torch.addmm(acc, x[tile_m, tile_k], y[tile_k, tile_n])
                out[tile_m, tile_n] = acc
            return out

        x = torch.randn(32, 64, device=DEVICE, dtype=torch.bfloat16)
        y = torch.randn(64, 32, device=DEVICE, dtype=torch.bfloat16)
        code, result = code_and_output(row_sums, (x,))
        torch.testing.assert_close(result, x.float().sum(-1), rtol=1e-4, atol=1e-4)
        self.assertNotIn("_cute_join_cast", code)
        code, result = code_and_output(matmul, (x, y))
        torch.testing.assert_close(result, x.float() @ y.float(), rtol=1e-2, atol=1e-2)
        self.assertNotIn("_cute_join_cast", code)

    def test_loop_carries_half_precision_value(self):
        # The body's ``value * 0.5`` is Float32 in CuTe DSL; the carried value
        # keeps the type it had before the loop.
        @helion.kernel(static_shapes=False)
        def halve_per_tile(x: torch.Tensor) -> torch.Tensor:
            m, n = x.shape
            out = torch.empty([m], dtype=x.dtype, device=x.device)
            for tile_m in hl.tile(m):
                value = x[tile_m, 0]
                for _tile_n in hl.tile(n, block_size=16):
                    value = value * 0.5
                out[tile_m] = value
            return out

        @helion.kernel(static_shapes=False)
        def count_tiles(x: torch.Tensor) -> torch.Tensor:
            m, n = x.shape
            out = torch.empty([m], dtype=torch.int32, device=x.device)
            for tile_m in hl.tile(m):
                index = tile_m.index + 0
                for _tile_n in hl.tile(n, block_size=16):
                    index = index + 1
                out[tile_m] = index
            return out

        for dtype in (torch.bfloat16, torch.float16):
            x = torch.randn(10, 64, device=DEVICE, dtype=dtype)
            # Four 16-column tiles halve each row's first element exactly.
            _, result = code_and_output(halve_per_tile, (x,))
            torch.testing.assert_close(result, x[:, 0] * 0.0625, rtol=0, atol=0)
        _, result = code_and_output(count_tiles, (x,))
        torch.testing.assert_close(
            result, torch.arange(10, device=DEVICE, dtype=torch.int32) + 4
        )

    def test_if_branch_output_names_outer_value(self):
        # ``tile_n.index`` names a value defined before the if; the other
        # branch's value must not overwrite it for later uses of tile_n.
        @helion.kernel(static_shapes=False)
        def fn(x: torch.Tensor, flag: bool) -> torch.Tensor:
            m, n = x.shape
            out = torch.zeros([m, n], dtype=torch.int32, device=x.device)
            for tile_m, tile_n in hl.tile([m, n], block_size=[1, None]):
                if flag:
                    idx = tile_n.index
                else:
                    idx = tile_n.index + 100
                out[tile_m, tile_n] = idx[None, :] + x[tile_m, tile_n]
            return out

        x = torch.zeros(3, 40, device=DEVICE, dtype=torch.int32)
        expected = torch.arange(40, device=DEVICE, dtype=torch.int32).expand(3, 40)
        for flag, offset in ((True, 0), (False, 100)):
            _, result = code_and_output(fn, (x, flag))
            torch.testing.assert_close(result, expected + offset)

    def test_if_branch_reassigns_half_precision_quotient(self):
        # A 16-bit true division stays fp32 on Triton until a consumer casts,
        # while torch.exp of a 16-bit value is computed in fp32 and rounded.
        @helion.kernel(static_shapes=False)
        def fn(x: torch.Tensor, y: torch.Tensor, flag: bool) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.size(0)):
                value = x[tile] / y[tile]
                if flag:
                    value = torch.exp(value)
                out[tile] = value
            return out

        x = torch.rand(1000, device=DEVICE, dtype=torch.bfloat16)
        y = torch.rand(1000, device=DEVICE, dtype=torch.bfloat16) + 1.0
        for flag in (True, False):
            _, result = code_and_output(fn, (x, y, flag))
            expected = torch.exp(x / y) if flag else x / y
            torch.testing.assert_close(result, expected, rtol=1e-2, atol=1e-2)

    def test_if_branch_reassigns_half_precision_value(self):
        @helion.kernel(static_shapes=False)
        def fn(x: torch.Tensor, flag: bool) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.size(0)):
                value = x[tile]
                if flag:
                    value = value * 2.0
                out[tile] = value
            return out

        @helion.kernel(static_shapes=False)
        def carried(x: torch.Tensor, flag: bool) -> torch.Tensor:
            m, n = x.shape
            out = torch.empty([m], dtype=x.dtype, device=x.device)
            for tile_m in hl.tile(m):
                value = x[tile_m, 0] * 0.5
                for _tile_n in hl.tile(n):
                    if flag:
                        value = value * 0.5
                out[tile_m] = value
            return out

        x = torch.randn(1000, device=DEVICE, dtype=torch.bfloat16)
        y = torch.randn(8, 64, device=DEVICE, dtype=torch.bfloat16)
        for flag in (True, False):
            _, result = code_and_output(fn, (x, flag))
            torch.testing.assert_close(result, x * 2.0 if flag else x)
            # One 64-column tile: the branch scales once, exactly.
            _, result = code_and_output(carried, (y, flag), block_sizes=[8, 64])
            torch.testing.assert_close(result, y[:, 0] * (0.25 if flag else 0.5))

    def test_if_branch_unpacks_one_value_into_two_names(self):
        # ``v, w = t, t`` binds both names to one value: the branch carries
        # each out in a variable of its own (``_collect_outputs``), or the
        # merges after the if share one name and the other branch's two
        # values overwrite each other. ``t.clone()`` is a second value in the
        # variable of ``t`` (``_results_apart``).
        @helion.kernel(static_shapes=False)
        def fn(x: torch.Tensor, flag: torch.Tensor) -> torch.Tensor:
            out = torch.empty([2, x.size(0)], dtype=x.dtype, device=x.device)
            for tile in hl.tile(x.size(0)):
                if flag[0] > 0:
                    t = x[tile] + 1
                    v, w = t, t
                    y, z = t, t.clone()
                else:
                    v = x[tile] + 2
                    w = x[tile] + 3
                    y = x[tile] + 4
                    z = x[tile] + 5
                out[0, tile] = v + w
                out[1, tile] = y + 10 * z
            return out

        x = torch.arange(300, dtype=torch.float32, device=DEVICE)
        for flag, rows in (
            (1, [2 * x + 2, 11 * x + 11]),
            (0, [2 * x + 5, 11 * x + 54]),
        ):
            flags = torch.tensor([flag], device=DEVICE, dtype=torch.int32)
            _, result = code_and_output(fn, (x, flags))
            torch.testing.assert_close(result, torch.stack(rows))

    def test_a_loop_unpacks_one_value_into_two_names(self):
        # As in a branch: the merges behind the loop gave ``v`` and ``w`` one
        # variable, and so what they hold ahead of it. A float is one object
        # for both names.
        @helion.kernel(static_shapes=False)
        def fn(x: torch.Tensor, scale: float) -> torch.Tensor:
            out = torch.empty([2, x.size(0)], dtype=x.dtype, device=x.device)
            for tile in hl.tile(x.size(0)):
                v = x[tile]
                w = x[tile] * 2
                for _i in range(2):
                    t = v + w
                    v, w = t.clone(), t.clone()
                out[0, tile] = v + 10 * w
                low = scale * 2
                high = scale + 3
                for _i in range(2):
                    both = low + high
                    (low, high) = (both, both)
                out[1, tile] = x[tile] * (low + 10 * high)
            return out

        x = torch.arange(300, dtype=torch.float32, device=DEVICE)
        _, result = code_and_output(fn, (x, 0.5))
        expected = torch.stack([66 * x, 11 * 9 * x])
        torch.testing.assert_close(result, expected, rtol=0, atol=0)

    def test_a_loop_hands_one_name_the_value_of_another(self):
        # Two names start from one value, and the loop gives one of them what
        # the other holds. Triton took it for unchanged, and it kept its first
        # value (``helion/_compiler/triton/loop_starts.py``).
        @helion.kernel(static_shapes=False)
        def fn(x: torch.Tensor, flag: int, scale: float) -> torch.Tensor:
            out = torch.empty([7, x.size(0)], dtype=x.dtype, device=x.device)
            for tile in hl.tile(x.size(0)):
                value = x[tile]
                last = value
                for _i in range(3):
                    last = value
                    value = value + 1
                older = x[tile]
                newer = older
                for _i in range(4):
                    older, newer = newer, older + newer
                # The change is in a branch, in a loop inside the loop.
                left = x[tile]
                right = left
                for _i in range(2):
                    for _j in range(2):
                        if flag > 0:
                            left, right = right, left + right
                for row, result in enumerate((last, value, older, newer, left, right)):
                    out[row, tile] = result
                # Two scalars of one number are one value for Triton.
                power = hl.full([], scale, dtype=x.dtype)
                before = hl.full([], scale, dtype=x.dtype)
                for _i in range(3):
                    before = power
                    power = power * 2
                out[6, tile] = x[tile] + before
            return out

        x = torch.arange(300, dtype=torch.float32, device=DEVICE)
        for flag in (0, 1):
            _, result = code_and_output(fn, (x, flag, 1.5))
            rows = [x + 2, x + 3, 5 * x, 8 * x, x + 4 * flag * x, x + 7 * flag * x]
            rows.append(x + 6)
            torch.testing.assert_close(result, torch.stack(rows), rtol=0, atol=0)

    @skipIfRefEager("the config of a tunable")
    def test_a_loop_behind_a_branch_that_the_config_decides(self):
        # Triton decides ``if use_add`` while it compiles: with the tunable the
        # two names start from one value, and without it they do not.
        @helion.kernel(static_shapes=False)
        def fn(x: torch.Tensor) -> torch.Tensor:
            use_add = hl.register_tunable("use_add", BooleanFragment())
            out = torch.empty_like(x)
            for tile in hl.tile(x.size(0)):
                value = x[tile]
                last = value + 1
                if use_add:
                    last = value
                for _i in range(3):
                    last = value
                    value = value + 1
                out[tile] = last
            return out

        x = torch.arange(300, dtype=torch.float32, device=DEVICE)
        for use_add in (True, False):
            code, result = code_and_output(fn, (x,), block_size=32, use_add=use_add)
            torch.testing.assert_close(result, x + 2, rtol=0, atol=0)
            if _get_backend() == "triton":
                self.assertEqual("= tl.where(True, " in code, use_add)

    @onlyBackends(["triton"])
    @skipIfRefEager("hl.inline_triton")
    def test_a_snippet_reads_a_loop_variable(self):
        @helion.kernel(static_shapes=False)
        def fn(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.size(0)):
                value = x[tile]
                last = value
                for _i in range(3):
                    last = value
                    value = value + 1
                out[tile] = hl.inline_triton(
                    "{0} + 1.0", args=(last,), output_like=last
                )
            return out

        x = torch.arange(300, dtype=torch.float32, device=DEVICE)
        _, result = code_and_output(fn, (x,))
        torch.testing.assert_close(result, x + 3, rtol=0, atol=0)

    def test_a_carried_value_starts_from_another_names_value(self):
        # ``a.clone()`` generates no statement, and ``a.float()`` of an fp32
        # ``a`` is ``a`` itself. The merge behind the loop, the ``while`` or the
        # branch gave the carried value the variable of ``a``, and the store
        # read the updated value for ``a``.
        @helion.kernel(static_shapes=False)
        def fn(x: torch.Tensor, flag: int) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile_m, tile_n in hl.tile(x.shape):
                a = x[tile_m, tile_n]
                looped = a.clone()
                joined = a.clone()
                same = a.float()
                (listed,) = (a,)
                for _i in range(3):
                    # The body reads both names of one value.
                    looped = looped + 1
                    same = same + a
                if flag > 0:
                    joined = joined + 4
                    listed = listed * 2
                # Two carried values swap, and both start from ``a``.
                older, newer = a, a.clone()
                for _i in range(3):
                    older, newer = newer, older + newer
                out[tile_m, tile_n] = (
                    a + 10 * looped + joined - same + 7 * listed + 1000 * older
                )
            return out

        x = torch.arange(300, dtype=torch.float32, device=DEVICE).view(5, 60)
        for flag in (0, 1):
            _, result = code_and_output(fn, (x, flag))
            expected = x + 10 * (x + 3) + (x + 4 * flag) - 4 * x
            expected += 7 * x * (1 + flag) + 3000 * x
            torch.testing.assert_close(result, expected, rtol=0, atol=0)

    @xfailIfPallas(
        "Pallas lowers only statically counted while loops (StaticLoopUnroller)"
    )
    def test_a_value_that_a_while_loop_carries_starts_from_another_names_value(self):
        @helion.kernel(static_shapes=False)
        def fn(x: torch.Tensor, scale: float, mode: hl.constexpr) -> torch.Tensor:
            out = torch.empty([6, x.size(0)], dtype=x.dtype, device=x.device)
            for tile in hl.tile(x.size(0)):
                a = x[tile]
                cloned = a.clone()
                # ``torch.zeros`` as the counter would unroll the loops.
                step = hl.full([], 0, dtype=torch.int32)
                while step < 2:
                    cloned = cloned + a
                    step = step + 1
                out[0, tile] = a + 10 * cloned
                # The copies are made in the body, which a second pass reads.
                total = a * 0
                step = hl.full([], 0, dtype=torch.int32)
                while step < 3:
                    inner = a.float()
                    for _i in range(2):
                        inner = inner + 1
                    total = total + inner + 10 * a
                    step = step + 1
                out[1, tile] = total
                # The body ends with one value under two names.
                older, newer = x[tile], x[tile] * 2
                step = hl.full([], 0, dtype=torch.int32)
                while step < 2:
                    value = older + newer
                    older, newer = value.clone(), value.clone()
                    step = step + 1
                out[2, tile] = older + 10 * newer
                # Two names of one tensor, and of one float.
                first = scale * 2
                (same,) = (a,)
                (factor,) = (first,)
                step = hl.full([], 0, dtype=torch.int32)
                while step < 3:
                    same = same + 1
                    factor = factor + 1
                    step = step + 1
                out[3, tile] = a + 100 * same
                out[4, tile] = a * (first + 100 * factor)
                # Two names of one tensor that the loop only writes, or reads by
                # one of them.
                (left,) = (a,)
                (right,) = (a,)
                (other,) = (a,)
                step = hl.full([], 0, dtype=torch.int32)
                while step < 2:
                    if mode > 1:
                        a = x[tile] * 2
                    right = right + 1
                    left = x[tile] * 2
                    other = x[tile] * 3
                    step = step + 1
                out[5, tile] = left + 10 * other + 100 * right + 1000 * a
            return out

        x = torch.arange(300, dtype=torch.float32, device=DEVICE)
        code, result = code_and_output(fn, (x, 1.5, 0))
        if not in_ref_eager_mode():
            self.assertEqual(len(re.findall(r"^ +while ", code, re.MULTILINE)), 5)
        rows = [31 * x, 33 * x + 6, 66 * x, 101 * x + 300, 603 * x, 1132 * x + 200]
        torch.testing.assert_close(result, torch.stack(rows), rtol=0, atol=0)

    @skipIfRefEager("compares the generated code of two configs")
    def test_a_while_loop_over_a_row_keeps_its_reductions_persistent(self):
        # A loop over chunks of the row cannot run the ``while`` loop inside it, so a
        # config with ``reduction_loops`` generates the code of one without.
        def changes_the_row(x: torch.Tensor, out: torch.Tensor) -> None:
            for row in hl.tile(x.size(0)):
                a = x[row, :]
                step = hl.full([], 0, dtype=torch.int32)
                while step < 3:
                    a = a + 1
                    step = step + 1
                out[0, row] = a.sum(-1)
                out[1, row] = a.amax(-1)

        def reads_the_row(x: torch.Tensor, out: torch.Tensor) -> None:
            for row in hl.tile(x.size(0)):
                a = x[row, :]
                total = x[row, 0] * 0
                step = hl.full([], 0, dtype=torch.int32)
                while step < 3:
                    total = total + (a * 2).sum(-1)
                    step = step + 1
                out[0, row] = total
                out[1, row] = a.amax(-1)

        def reads_the_row_in_a_branch(x: torch.Tensor, out: torch.Tensor) -> None:
            for row in hl.tile(x.size(0)):
                a = x[row, :]
                total = x[row, 0] * 0
                step = hl.full([], 0, dtype=torch.int32)
                while step < 3:
                    b = x[row, :]
                    if step > 0:
                        b = b + a
                    total = total + b.sum(-1)
                    step = step + 1
                out[0, row] = total
                out[1, row] = a.amax(-1)

        def hands_the_row_on(x: torch.Tensor, out: torch.Tensor) -> None:
            for row in hl.tile(x.size(0)):
                a = x[row, :]
                total = x[row, 0] * 0
                step = hl.full([], 0, dtype=torch.int32)
                while step < 3:
                    b = a
                    if step > 0:
                        b = x[row, :] * 2
                    total = total + b.sum(-1)
                    step = step + 1
                out[0, row] = total
                out[1, row] = a.amax(-1)

        def replaces_the_row(x: torch.Tensor, out: torch.Tensor) -> None:
            for row in hl.tile(x.size(0)):
                a, count = x[row, :] * 2, x[row, 0] * 0
                step = hl.full([], 0, dtype=torch.int32)
                while step < 3:
                    count = count + 1
                    a = x[row, :] + step
                    step = step + 1
                out[0, row] = a.sum(-1) + count
                out[1, row] = a.amax(-1)

        def binds_a_maximum_in_a_branch(x: torch.Tensor, out: torch.Tensor) -> None:
            for row in hl.tile(x.size(0)):
                a = x[row, :]
                last = x[row, 0]
                step = hl.full([], 0, dtype=torch.int32)
                while step < 3:
                    if step > 0:
                        last = a.amax(-1)
                    step = step + 1
                out[0, row] = a.sum(-1)
                out[1, row] = last

        # 65 of the 128 lanes hold data: a sum of all of them ends the loop early.
        def sums_the_row_in_the_condition(x: torch.Tensor, out: torch.Tensor) -> None:
            for row in hl.grid(x.size(0)):
                a = x[row, :] * 0
                while a.sum() < 100:
                    a = a + 1
                out[0, row] = a.sum()
                out[1, row] = a.amax()

        x = torch.arange(5 * 65, dtype=torch.float32, device=DEVICE).view(5, 65)
        total, last = x.sum(-1), x.amax(-1)
        for fn, blocks, expected in (
            (changes_the_row, [1], torch.stack((total + 195, last + 3))),
            (reads_the_row, [1], torch.stack((total * 6, last))),
            (reads_the_row_in_a_branch, [1], torch.stack((total * 5, last))),
            (hands_the_row_on, [1], torch.stack((total * 5, last))),
            (replaces_the_row, [1], torch.stack((total + 133, last + 2))),
            (binds_a_maximum_in_a_branch, [1], torch.stack((total, last))),
            (
                sums_the_row_in_the_condition,
                [],
                torch.tensor([[130.0], [2.0]], device=DEVICE).expand(2, 5),
            ),
        ):
            with self.subTest(fn=fn.__name__):
                out = torch.zeros(2, 5, device=DEVICE)
                bound = helion.kernel(static_shapes=True)(fn).bind((x, out))
                rolled, persistent = (
                    helion.Config(block_sizes=blocks, reduction_loops=loops)
                    for loops in ([16], [None])
                )
                self.assertEqual(bound.to_code(rolled), bound.to_code(persistent))
                if fn is replaces_the_row and DEVICE.type == "xpu":
                    # Its code is the same without this config, and has no loop over
                    # the row.
                    self.skipTest("triton-xpu's make_ttgir: PassManager::run failed")
                bound.compile_config(rolled)(x, out)
                torch.testing.assert_close(out, expected, rtol=0, atol=0)

    @skipIfRefEager("checks the search space")
    def test_a_row_that_a_while_loop_names_or_loads_rolls(self):
        # ``a.ndim`` makes the row an input of the loops, but nothing uses it there.
        def names_the_row(
            x: torch.Tensor, out: torch.Tensor, nested: hl.constexpr
        ) -> None:
            for row in hl.tile(x.size(0)):
                a = x[row, :]
                total = a.sum(-1)
                step = hl.full([], 0, dtype=torch.int32)
                while step < 4:
                    if nested:
                        for _ in range(2):
                            step = step + a.ndim
                    else:
                        step = step + a.ndim
                out[row] = total + step

        # The body has the loop over the chunks of its own row.
        def loads_the_row(
            x: torch.Tensor, out: torch.Tensor, nested: hl.constexpr
        ) -> None:
            for row in hl.tile(x.size(0)):
                a = x[row, :]
                total = x[row, 0] * 0
                step = hl.full([], 0, dtype=torch.int32)
                while step < 4:
                    b = x[row, :]
                    if nested:
                        if step > 0:
                            b = b + 1
                    total = total + b.sum(-1) + a.ndim
                    step = step + 1
                out[row] = total

        # The tile's size comes from the row, the first input that has its dim.
        def reads_the_size(
            x: torch.Tensor, out: torch.Tensor, by_load: hl.constexpr
        ) -> None:
            for row in hl.tile(x.size(0)):
                a = x[row, :]
                total = a.sum(-1)
                step = hl.full([], 0, dtype=torch.int32)
                while step < 4:
                    step = step + a.ndim - 1
                    if by_load:
                        total = total + x[row, 1]
                    else:
                        total = hl.full([row], 1, dtype=a.dtype) + total
                out[row] = total

        def reads_the_layout(
            x: torch.Tensor, out: torch.Tensor, stride: hl.constexpr
        ) -> None:
            for row in hl.tile(x.size(0)):
                a = x[row, :]
                total = x[row, 0] * 0
                step = hl.full([], 0, dtype=torch.int32)
                while step < 4:
                    step = step + 1
                    if stride:
                        total = total + a.stride(0)
                    else:
                        total = total + a.numel() // a.size(0)
                out[row] = total + a.sum(-1)

        x = torch.arange(3 * 4096, dtype=torch.float32, device=DEVICE).view(3, 4096)
        x = x % 7
        total = x.sum(-1)
        for fn, variant, expected in (
            (reads_the_layout, False, total + 4 * 4096),
            (reads_the_layout, True, total + 4 * 4096),
            (reads_the_size, False, total + 4),
            (reads_the_size, True, total + 4 * x[:, 1]),
            (names_the_row, False, total + 4),
            (names_the_row, True, total + 4),
            (loads_the_row, False, 4 * total + 8),
            (loads_the_row, True, 4 * total + 3 * 4096 + 8),
        ):
            with self.subTest(fn=fn.__name__, variant=variant):
                out = torch.zeros(3, device=DEVICE)
                bound = helion.kernel(static_shapes=True)(fn).bind((x, out, variant))
                (slot,) = bound.config_spec.reduction_loops
                self.assertFalse(slot.pinned)
                config = helion.Config(block_sizes=[1], reduction_loops=[256])
                bound.compile_config(config)(x, out, variant)
                torch.testing.assert_close(out, expected, rtol=0, atol=0)

    def test_a_while_loop_moves_values_behind_a_branch_or_a_loop(self):
        # The body starts with copies of its inputs, which the branch or the inner loop
        # assigns. The merge behind the ``while`` gave them each other's names, so that
        # the first copy overwrote the input of the second: ``b = a``, ``a = b``.
        @helion.kernel(static_shapes=False)
        def fn(x: torch.Tensor, flag: int) -> torch.Tensor:
            out = torch.empty([11, x.size(0)], dtype=x.dtype, device=x.device)
            for tile in hl.tile(x.size(0)):
                a, b = x[tile], 10 * x[tile]
                step = hl.full([], 0, dtype=torch.int32)
                while step < 3:
                    if flag > 0:
                        a, b = a + 1, b + 2
                    a, b = b, a
                    step = step + 1
                out[0, tile] = a
                out[1, tile] = b
                # The branch assigns one of them.
                a, b = x[tile], 10 * x[tile]
                step = hl.full([], 0, dtype=torch.int32)
                while step < 3:
                    if flag > 0:
                        b = b + 2
                    a, b = b, a
                    step = step + 1
                out[2, tile] = a
                out[3, tile] = b
                # Three values, behind another ``while``
                a, b, c = x[tile], 10 * x[tile], 100 * x[tile]
                step = hl.full([], 0, dtype=torch.int32)
                while step < 2:
                    inner = hl.full([], 0, dtype=torch.int32)
                    while inner < 2:
                        a, b = a + 1, b + flag
                        inner = inner + 1
                    a, b, c = b, c, a
                    step = step + 1
                out[4, tile] = a
                out[5, tile] = b
                out[6, tile] = c
                # Two values, behind a loop of the device
                a, b = x[tile] + 1, 10 * x[tile]
                step = hl.full([], 0, dtype=torch.int32)
                while step < 3:
                    for _i in hl.grid(2):
                        a, b = a + 1, b + 2
                    a, b = b, a
                    step = step + 1
                out[7, tile] = a
                out[8, tile] = b
                # The branch reads neither. Where it does not run, both stay.
                a, b = x[tile], 10 * x[tile]
                step = hl.full([], 0, dtype=torch.int32)
                while step < 3:
                    if step < 1:
                        a, b = x[tile] + 1, x[tile] + 2
                    a, b = b, a
                    step = step + 1
                out[9, tile] = a
                out[10, tile] = b
            return out

        x = torch.arange(300, dtype=torch.float32, device=DEVICE)
        for flag in (0, 1):
            _, result = code_and_output(fn, (x, flag))
            rows = [10 * x + 5 * flag, x + 4 * flag, 10 * x + 4 * flag, x + 2 * flag]
            rows += [100 * x + 2 * flag, x + 2, 10 * x + 2 * flag + 2]
            rows += [10 * x + 10, x + 9, x + 2, x + 1]
            torch.testing.assert_close(result, torch.stack(rows), rtol=0, atol=0)

    def test_a_while_loop_keeps_the_bound_of_a_nested_loop(self):
        # The next values of the bounds are written ahead of the loops that end at them.
        @helion.kernel(static_shapes=True)
        def fn(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty([2, x.size(0)], dtype=x.dtype, device=x.device)
            for i in hl.grid(x.size(0)):
                limit, width = x[i], x[i] + 1
                step = hl.full([], 0, dtype=torch.int32)
                count = hl.full([], 0, dtype=torch.int32)
                pairs = hl.full([], 0, dtype=torch.int32)
                while step < 3:
                    next_limit, next_width = step + 2, step + 3
                    for _ in hl.grid(limit):
                        count = count + 1
                    for _i, _j in hl.grid([2, width]):
                        pairs = pairs + 1
                    limit, width, step = next_limit, next_width, step + 1
                out[0, i] = count
                out[1, i] = pairs
            return out

        x = torch.tensor([1, 1, 2, 4], dtype=torch.int32, device=DEVICE)
        _, result = code_and_output(fn, (x,))
        expected = torch.stack((x + 5, 2 * x + 16))
        torch.testing.assert_close(result, expected, rtol=0, atol=0)

    @skipIfRefEager("checks the device IR")
    def test_an_input_that_an_op_takes_by_keyword_is_used(self):
        graph = torch.fx.Graph()
        x, y, scale = (graph.placeholder(name) for name in ("x", "y", "scale"))
        graph.call_function(torch.ops.aten.sub.Tensor, (x, y), {"alpha": scale})
        self.assertTrue(uses_input(scale, lambda _: self.fail("no graph is nested")))

    def test_a_while_loop_keeps_the_value_that_a_branch_tests(self):
        # The new values of ``go`` and ``stop`` are written ahead of the branches, which
        # test the copies that the body starts with.
        @helion.kernel(static_shapes=True)
        def fn(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for i in hl.grid(x.size(0)):
                go, stop, a = x[i] > 2, x[i] > 5, x[i] * 1
                step = hl.full([], 0, dtype=torch.int32)
                while step < 3:
                    n, m = a > 3, a > 6
                    if go:
                        a = a + 1
                    if stop:
                        a = a * 2
                    go, stop = n, m
                    step = step + 1
                out[i] = a
            return out

        x = torch.arange(10, dtype=torch.float32, device=DEVICE)
        _, result = code_and_output(fn, (x,))
        expected = torch.tensor([0, 1, 2, 5, 7, 8, 32, 70, 78, 86], device=DEVICE)
        torch.testing.assert_close(result, expected.to(x.dtype), rtol=0, atol=0)

    def test_a_while_loop_moves_no_value_where_a_tensor_is_updated_in_place(self):
        @helion.kernel(static_shapes=False)
        def fn(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty([4, x.size(0)], dtype=x.dtype, device=x.device)
            for tile in hl.tile(x.size(0)):
                # Both names are in the copy of ``b``. The update reaches both.
                a, b = x[tile], x[tile] + 1
                step = hl.full([], 0, dtype=torch.int32)
                while step < 2:
                    for _i in hl.grid(2):
                        b = b + 1
                    a = b.detach()
                    step = step + 1
                for _i in hl.grid(3):
                    b += 1
                out[0, tile] = a
                out[1, tile] = b
                # Only the merges of the outer loop join the copies of ``a`` and ``b``.
                a = x[tile] * 2
                b = a.detach()
                for _k in hl.grid(2):
                    step = hl.full([], 0, dtype=torch.int32)
                    while step < 2:
                        for _i in hl.grid(2):
                            a += 1
                        for _i in hl.grid(2):
                            b += 1
                        a, b = b, a
                        step = step + 1
                out[2, tile] = a
                out[3, tile] = b
            return out

        x = torch.arange(300, dtype=torch.float32, device=DEVICE)
        _, result = code_and_output(fn, (x,))
        rows = [x + 8, x + 8, 2 * x + 16, 2 * x + 16]
        torch.testing.assert_close(result, torch.stack(rows), rtol=0, atol=0)

    def test_a_later_pass_of_an_unrolled_loop_reads_the_value(self):
        # Behind the inner loop only the next pass reads ``a``. An unrolled loop
        # copies nothing into a pass, unlike a loop on the device.
        @helion.kernel(static_shapes=False)
        def fn(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty([6, x.size(0)], dtype=x.dtype, device=x.device)
            for tile in hl.tile(x.size(0)):
                a = x[tile]
                b = a.float()
                for i in hl.static_range(2):
                    out[i, tile] = a
                    for _j in range(3):
                        b = b + 1
                a = b
                out[2, tile] = a
                # Both passes hold the same statements.
                for i in (3, 4):
                    c = x[tile] * 2
                    (d,) = (c,)
                    for _j in range(3):
                        d = d + 1
                    out[i, tile] = d
                out[5, tile] = c
            return out

        x = torch.arange(300, dtype=torch.float32, device=DEVICE)
        _, result = code_and_output(fn, (x,))
        rows = [x, x, x + 6, 2 * x + 3, 2 * x + 3, 2 * x]
        torch.testing.assert_close(result, torch.stack(rows), rtol=0, atol=0)

    def test_a_later_pass_reads_the_value_out_of_a_sequence(self):
        # No name of the inner loop holds what a later pass of the outer one
        # reads: the sequence does, or only the loop over a comprehension.
        @helion.kernel(static_shapes=False)
        def fn(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty([2, x.size(0)], dtype=x.dtype, device=x.device)
            for tile in hl.tile(x.size(0)):
                a = x[tile]
                b = a.float()
                pair, total = (a, a), a * 0
                for item in pair:
                    total = total + item
                    for _j in range(3):
                        b = b + 1
                out[0, tile] = 100 * total + b
                b, total = x[tile] * 2, a * 0
                for item in [value.float() for value in (a, b)]:
                    total = total + item
                    for _j in range(3):
                        b = b + 1
                out[1, tile] = 100 * total + b
            return out

        x = torch.arange(300, dtype=torch.float32, device=DEVICE)
        _, result = code_and_output(fn, (x,))
        rows = [201 * x + 6, 302 * x + 6]
        torch.testing.assert_close(result, torch.stack(rows), rtol=0, atol=0)

    def test_a_function_of_the_kernel_changes_its_argument(self):
        # The caller and the function hold one value under two names.
        @helion.kernel(static_shapes=False)
        def fn(x: torch.Tensor, flag: int) -> torch.Tensor:
            def steps(value: torch.Tensor) -> torch.Tensor:
                for _i in range(3):
                    value = value + 1
                return value

            def taken(value: torch.Tensor) -> torch.Tensor:
                (kept,) = (value,)
                if flag > 0:
                    value = value + 1
                return kept * 10 + value

            def held() -> torch.Tensor:
                return a * 100

            out = torch.empty([3, x.size(0)], dtype=x.dtype, device=x.device)
            for tile in hl.tile(x.size(0)):
                a = x[tile]
                out[0, tile] = steps(a) + a * 100
                out[1, tile] = taken(a) + a * 100
                # Only the function reads ``a`` behind the loop.
                b = a.float()
                for _i in range(3):
                    b = b + 1
                out[2, tile] = b + held()
                a = b
            return out

        x = torch.arange(300, dtype=torch.float32, device=DEVICE)
        for flag in (0, 1):
            _, result = code_and_output(fn, (x, flag))
            rows = [101 * x + 3, 111 * x + flag, 101 * x + 3]
            torch.testing.assert_close(result, torch.stack(rows), rtol=0, atol=0)

    def test_a_branch_reads_a_value_out_of_a_tuple(self):
        @helion.kernel(static_shapes=False)
        def fn(x: torch.Tensor, flag: int) -> torch.Tensor:
            out = torch.empty([3, x.size(0)], dtype=x.dtype, device=x.device)
            for tile in hl.tile(x.size(0)):
                a = x[tile]
                pair = (a * 3, a)
                if flag > 0:
                    a = a + pair[1]
                    b = pair[0] + 1
                else:
                    b = a + pair[0]
                out[0, tile] = a
                out[1, tile] = b
                out[2, tile] = pair[1]
            return out

        x = torch.arange(300, dtype=torch.float32, device=DEVICE)
        for flag, rows in ((1, [2 * x, 3 * x + 1, x]), (0, [x, 4 * x, x])):
            _, result = code_and_output(fn, (x, flag))
            torch.testing.assert_close(result, torch.stack(rows), rtol=0, atol=0)

    def test_a_carried_value_starts_from_a_value_in_a_tuple_or_from_a_float(self):
        @helion.kernel(static_shapes=False)
        def fn(x: torch.Tensor, scale: float, flag: int) -> torch.Tensor:
            out = torch.empty([3, x.size(0)], dtype=x.dtype, device=x.device)
            for tile in hl.tile(x.size(0)):
                value = x[tile]
                pair, items = (value, value + 1), [value + 2, value]
                for _i in range(3):
                    value = value + 1
                out[0, tile] = pair[0] + 100 * items[1] + 10000 * value
                first = scale * 2
                (factor,) = (first,)
                for _i in range(3):
                    factor = factor + 1
                out[1, tile] = x[tile] * (first + 100 * factor)
                (factor,) = (first,)
                if flag > 0:
                    factor = factor + 1
                out[2, tile] = x[tile] * (first + 100 * factor)
            return out

        x = torch.arange(300, dtype=torch.float32, device=DEVICE)
        for flag in (0, 1):
            _, result = code_and_output(fn, (x, 1.5, flag))
            rows = [101 * x + 10000 * (x + 3), 603 * x, (303 + 100 * flag) * x]
            torch.testing.assert_close(result, torch.stack(rows), rtol=0, atol=0)

    def test_a_saved_value_outlives_the_loop_that_updates_it(self):
        # The copy is the name that stays: ``saved`` had the variable of ``acc``,
        # and the second loop overwrote both.
        @helion.kernel(static_shapes=False)
        def fn(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty([x.size(0)], dtype=x.dtype, device=x.device)
            for tile_m in hl.tile(x.size(0)):
                acc = hl.zeros([tile_m], dtype=x.dtype)
                for _i in range(2):
                    acc = acc + x[tile_m, 0]
                saved = acc.clone()
                for _i in range(3):
                    acc = acc + x[tile_m, 1]
                out[tile_m] = saved * 100 + acc
            return out

        x = torch.arange(20, dtype=torch.float32, device=DEVICE).view(10, 2)
        _, result = code_and_output(fn, (x,))
        saved = 2 * x[:, 0]
        torch.testing.assert_close(result, saved * 100 + saved + 3 * x[:, 1])

    @onlyBackends(["triton", "cute"])
    def test_a_rolled_reduction_reads_a_row_from_ahead_of_the_loop(self):
        # The source loads ``x[row, :]`` ahead of the statement that changes
        # ``row``. A rolled sum loads it in its own loop, behind that statement,
        # where it read the new ``row``.
        @helion.kernel(static_shapes=True)
        def fn(x: torch.Tensor, rows: torch.Tensor, flag: int) -> torch.Tensor:
            out = torch.empty([2, rows.size(0)], dtype=x.dtype, device=x.device)
            for tile in hl.tile(rows.size(0)):
                row = rows[tile]
                values = x[row, :]
                for _i in range(3):
                    row = (row + 1) % 4
                out[0, tile] = (values + row[:, None]).sum(-1)
                row = rows[tile]
                values = x[row, :]
                if flag > 0:
                    row = row + 1
                out[1, tile] = (values * row[:, None]).sum(-1)
            return out

        x = torch.arange(4 * 256, dtype=torch.float32, device=DEVICE).view(4, 256)
        rows = torch.tensor([2, 0, 3, 1, 1], device=DEVICE)
        for flag in (0, 1):
            _, result = code_and_output(
                fn, (x, rows, flag), block_sizes=[1], reduction_loops=[64]
            )
            sums = x[rows].sum(-1)
            looped = sums + 256 * ((rows + 3) % 4)
            expected = torch.stack([looped, sums * (rows + flag)])
            torch.testing.assert_close(result, expected, rtol=0, atol=0)

    def test_a_later_sweep_runs_all_steps_of_a_loop(self):
        # The store of the first sum ends the sweep over the row. What comes later, a
        # sum or a store of the row, runs the loop again and reads one of its results.
        # The code computed ``a + 1`` there, but no pass read it: ``b`` was half of the
        # ``a`` from ahead of the loop.
        @helion.kernel(static_shapes=True)
        def fn(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            out = torch.empty([5, x.size(0)], dtype=x.dtype, device=x.device)
            rows = torch.empty_like(x)
            for row in hl.tile(x.size(0)):
                a, b = x[row, :], x[row, :] * 2
                for _i in range(3):
                    b = a * 0.5
                    a = a + 1
                out[0, row] = a.sum(-1)
                out[1, row] = b.sum(-1)
            for row in hl.tile(x.size(0)):
                a, b = x[row, :], x[row, :] * 2
                for _i in range(2):
                    a, b = b, a
                out[2, row] = a.sum(-1)
                out[3, row] = b.sum(-1)
            for row in hl.tile(x.size(0)):
                a, b, c = x[row, :], x[row, :] * 2, x[row, :] * 3
                before = a
                for _i in range(3):
                    c = b * 2
                    b = a * 0.5
                    for _j in range(2):
                        a = a + 1
                out[4, row] = a.sum(-1)
                rows[row, :] = c + before
            return out, rows

        x = torch.arange(5 * 65, dtype=torch.float32, device=DEVICE).view(5, 65)
        config = {"block_sizes": [1, 1, 1], "reduction_loops": [16]}
        out, rows = output_only(fn, (x,), **config)
        expected = torch.stack([x + 3, (x + 2) * 0.5, x, x * 2, x + 6]).sum(-1)
        torch.testing.assert_close(out, expected, rtol=0, atol=0)
        torch.testing.assert_close(rows, x * 2 + 2, rtol=0, atol=0)

    def test_a_repeated_loop_changes_no_value_from_ahead_of_it(self):
        # The second sum of each pair runs the loop or the branch again. ``before``
        # and the index of the columns, by which CuTe loads ``x``, are from ahead of
        # it, but the code reads them behind it.
        @helion.kernel(static_shapes=True)
        def fn(x: torch.Tensor, flag: int) -> torch.Tensor:
            out = torch.empty([8, x.size(0)], dtype=x.dtype, device=x.device)
            for row in hl.tile(x.size(0)):
                a, b = x[row, :], x[row, :] * 2
                before = a * 4
                for _i in range(3):
                    b = a * 0.5
                    a = -a
                later = b + before
                out[0, row] = a.sum(-1)
                out[1, row] = later.sum(-1)
            for row in hl.tile(x.size(0)):
                a, b = x[row, :], x[row, :] * 2
                before = b * 4
                for _i in range(3):
                    b = a * 0.5
                later = b + before
                out[2, row] = a.sum(-1)
                out[3, row] = later.sum(-1)
            for row in hl.tile(x.size(0)):
                a, b = x[row, :], x[row, :] * 2
                before = b * 4
                if flag > 0:
                    b = a * 0.5
                later = b + before
                out[4, row] = a.sum(-1)
                out[5, row] = later.sum(-1)
            for row in hl.tile(x.size(0)):
                a = x[row, :]
                columns = hl.arange(a.size(1))
                for _i in range(3):
                    columns = columns // 2
                later = columns + x[row, :] * 2
                out[6, row] = a.sum(-1)
                out[7, row] = later.sum(-1)
            return out

        x = torch.arange(5 * 65, dtype=torch.float32, device=DEVICE).view(5, 65)
        result = output_only(fn, (x, 1), block_sizes=[1] * 4, reduction_loops=[16])
        columns = torch.arange(65, device=DEVICE) // 8
        rows = [-x, x * 4.5, x, x * 8.5, x, x * 8.5, x, x * 2 + columns]
        expected = torch.stack(rows).sum(-1)
        torch.testing.assert_close(result, expected, rtol=0, atol=0)

    def test_a_repeated_loop_in_a_kernel_with_an_update_in_place(self):
        # Such a kernel keeps one variable for two names of one value. Each second sum
        # here is right, and wrong if its sweep is repaired in part: the first one if
        # ``before * 4`` runs behind the loop, as in the source, the second one if ``a``
        # gets a variable of its own, and the third one, where two errors cancel, if the
        # loop hands ``a`` on.
        @helion.kernel(static_shapes=True)
        def fn(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty([6, x.size(0)], dtype=x.dtype, device=x.device)
            for row in hl.tile(x.size(0)):
                first = x[row, 0] + 0.0
                first += 1
                a = x[row, :]
                before = a.detach()
                for _i in range(2):
                    a = a + 1
                later = before * 4 + a
                out[0, row] = a.sum(-1) + first
                out[1, row] = later.sum(-1)
            for row in hl.tile(x.size(0)):
                a, b = x[row, :], x[row, :] * 2
                for _i in range(2):
                    b = b + 1
                    a = b.detach()
                out[2, row] = a.sum(-1)
                out[3, row] = b.sum(-1)
            for row in hl.tile(x.size(0)):
                a = x[row, :]
                b = a * 2 - 1
                before = b * 2
                for _i in range(2):
                    b = a * 2
                    a = a + 1
                later = b + before
                out[4, row] = a.sum(-1)
                out[5, row] = later.sum(-1)
            return out

        x = torch.arange(5 * 65, dtype=torch.float32, device=DEVICE).view(5, 65)
        result = output_only(fn, (x,), block_sizes=[1, 1, 1], reduction_loops=[16])
        rows = [x + 2, x * 5 + 2, x * 2 + 2, x * 2 + 2, x + 2, x * 6]
        expected = torch.stack(rows).sum(-1)
        expected[0] += x[:, 0] + 1
        torch.testing.assert_close(result, expected, rtol=0, atol=0)

    def test_a_repeated_loop_whose_values_start_alike(self):
        # CuTe computes ``v - v.amax(-1, keepdim=True)`` once. ``p`` and ``q`` still need
        # a variable each, in the loop and in a sweep that runs it again. The last sum
        # is right as well if both of its loops lose their step, and wrong if one does.
        @helion.kernel(static_shapes=True)
        def fn(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty([7, x.size(0)], dtype=x.dtype, device=x.device)
            for row in hl.tile(x.size(0)):
                v = x[row, :]
                p = v - v.amax(-1, keepdim=True)
                q = v - v.amax(-1, keepdim=True)
                for _i in range(2):
                    p = p * 2
                    q = q + 1
                out[0, row] = v.sum(-1)
                out[1, row] = q.sum(-1)
                out[2, row] = (p + q * 3).sum(-1)
            for row in hl.tile(x.size(0)):
                v = x[row, :]
                p = v - v.amax(-1, keepdim=True)
                q = v - v.amax(-1, keepdim=True)
                total = v * 3
                for _i in range(2):
                    total = total + p
                    q = q + 1
                out[3, row] = v.sum(-1)
                out[4, row] = total.sum(-1)
            for row in hl.tile(x.size(0)):
                v = x[row, :]
                p = v - v.amax(-1, keepdim=True)
                q = v - v.amax(-1, keepdim=True)
                step, first, second = v * 3, v * 2, v * 4
                for _i in range(2):
                    first = first + p + q
                    q = q + 1
                for _i in range(2):
                    second = second + step
                    step = step + 1
                out[5, row] = v.sum(-1)
                out[6, row] = (second - first).sum(-1)
            return out

        x = torch.arange(5 * 65, dtype=torch.float32, device=DEVICE).view(5, 65)
        result = output_only(fn, (x,), block_sizes=[1, 1, 1], reduction_loops=[16])
        start = x - x.amax(-1, keepdim=True)
        rows = [x, start + 2, start * 7 + 6, x, x * 3 + start * 2, x, x * 8 - start * 4]
        expected = torch.stack(rows).sum(-1)
        torch.testing.assert_close(result, expected, rtol=0, atol=0)

    @onlyBackends(["triton", "cute"])
    def test_a_rolled_reduction_leaves_the_index_of_a_tile_alone(self):
        # The loop changes the variable of the tile's index, which the store of
        # ``out[tile]`` and the rolled load both read (KNOWN_GAPS.md,
        # tile-index-written-by-a-loop-or-branch): each row is right, stored
        # from the other end. A copy for the load alone would mix two rows.
        @helion.kernel(static_shapes=True)
        def fn(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty([8], dtype=x.dtype, device=x.device)
            for tile in hl.tile(8):
                row = tile.index.clone()
                values = x[row, :]
                for _i in range(3):
                    row = 7 - row
                out[tile] = (values + (row * (7 - row))[:, None]).sum(-1)
            return out

        x = torch.arange(8 * 256, dtype=torch.float32, device=DEVICE).view(8, 256)
        _, result = code_and_output(fn, (x,), block_sizes=[8], reduction_loops=[64])
        rows = torch.arange(8, device=DEVICE)
        expected = x.sum(-1) + 256 * rows * (7 - rows)
        torch.testing.assert_close(result, expected, rtol=0, atol=0)

    @skipIfRefEager("the generated code")
    def test_an_update_in_place_leaves_shared_variables_alone(self):
        # In eager mode ``b`` shares the storage of ``a``, which sees ``b += 1``,
        # so the two keep one variable. The kernel without the update copies the
        # value; ``step += one`` of a number is no update, nor is a call with
        # ``inplace=False`` or of a function outside the kernel that updates
        # nothing.
        def rebound(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.size(0)):
                a = torch.nn.functional.relu(_same(x[tile]), inplace=False)
                b = a.detach()
                step, one = 0, 1
                for _i in range(3):
                    b = b + 1
                step += one
                out[tile] = a * 100 + b + step
            return out

        def in_place(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.size(0)):
                a = x[tile] + 0.0
                b: torch.Tensor = a.detach()
                for _i in range(3):
                    b += 1
                out[tile] = a
            return out

        def in_a_function(x: torch.Tensor) -> torch.Tensor:
            # Only the last pass of the unrolled loop updates ``b``.
            out = torch.empty_like(x)
            for tile in hl.tile(x.size(0)):
                a = x[tile] + 0.0
                b = a.detach()
                really = (False, False, True)
                for i in hl.static_range(3):
                    for _i in range(3):
                        b = _add_one(b, really[i])
                out[tile] = a
            return out

        def in_a_while_loop(x: torch.Tensor) -> torch.Tensor:
            # The first pass reads the update of ``b`` through ``a``.
            out = torch.empty_like(x)
            for tile in hl.tile(x.size(0)):
                a = x[tile] + 0.0
                (b,) = (a,)
                total = a * 0
                step = hl.full([], 0, dtype=torch.int32)
                while step < 1:
                    b.add_(1.0)
                    total = total + a
                    step = step + 1
                out[tile] = total
            return out

        def seen_by_a_function(x: torch.Tensor) -> torch.Tensor:
            # So is the question of a function outside the kernel.
            out = torch.empty_like(x)
            for tile in hl.tile(x.size(0)):
                a = x[tile] + 0.0
                (b,) = (a,)
                step = hl.full([], 0, dtype=torch.int32)
                while step < 1:
                    b = b + _one_if_same(a, b)
                    step = step + 1
                out[tile] = b + a * 0
            return out

        x = torch.arange(64, dtype=torch.float32, device=DEVICE)
        for fn, copies, expected in (
            (rebound, 1, x * 101 + 4),
            (in_place, 0, x + 3),
            (in_a_function, 0, x + 3),
            (in_a_while_loop, 0, x + 1),
            (seen_by_a_function, 0, x + 1),
        ):
            code, out = code_and_output(helion.kernel(fn, static_shapes=True), (x,))
            self.assertEqual(len(re.findall(r"\bb = \w+\n", code)), copies)
            torch.testing.assert_close(out, expected, rtol=0, atol=0)

    @skipIfRefEager("reads the config's option")
    def test_an_update_in_place_reaches_a_rolled_reduction(self):
        # ``values`` is a view of ``a``. The rolled sum reads it in its loop.
        @helion.kernel(static_shapes=True)
        def fn(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.size(0)):
                a = x[tile][:, None] + 0.0
                matrix = y[tile, :]
                values = a.expand_as(matrix)
                for _i in range(3):
                    a += 1
                out[tile] = (values + matrix + a).sum(-1)
            return out

        x = torch.arange(8, dtype=torch.float32, device=DEVICE)
        y = torch.zeros(8, 256, device=DEVICE)
        _, result = code_and_output(fn, (x, y), block_sizes=[8], reduction_loops=[64])
        torch.testing.assert_close(result, 512 * (x + 3), rtol=0, atol=0)

    def test_an_update_in_place_reaches_both_results_of_a_loop(self):
        # ``v`` and ``w`` are one tensor out of the loop and the branch, and keep
        # one variable, also if that tensor is a clone (``both``). The copy that
        # ``clone`` makes of a tensor has its own.
        @helion.kernel(static_shapes=False)
        def fn(x: torch.Tensor, flag: int) -> torch.Tensor:
            out = torch.empty([2, x.size(0)], dtype=x.dtype, device=x.device)
            for tile in hl.tile(x.size(0)):
                v, w, copy = x[tile] * 2, x[tile] * 3, x[tile] * 4
                for _i in range(2):
                    value = x[tile] + 1
                    v, w, copy = value, value.detach(), value.clone()
                for _i in range(3):
                    v += 1
                out[0, tile] = v + 100 * w + 10000 * copy
                if flag > 0:
                    value = x[tile] + 5
                    v, w, copy = value, value.detach(), value.clone()
                for _i in range(3):
                    v += 1
                out[1, tile] = v + 100 * w + 10000 * copy
            return out

        @helion.kernel(static_shapes=False)
        def both(x: torch.Tensor, flag: int) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.size(0)):
                v, w = x[tile] * 2, x[tile] * 3
                for _i in range(2):
                    v = (x[tile] + 1).clone()
                    w = v.detach()
                    if flag > 0:
                        w = w.detach()
                for _i in range(3):
                    v += 1
                out[tile] = v + 100 * w
            return out

        # ``saved`` has a variable of its own, so the clone gets one as well.
        @helion.kernel(static_shapes=False)
        def saved_clone(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.size(0)):
                v, w, saved = x[tile], x[tile] * 2, x[tile] * 3
                other = x[tile] + 0.0
                other += 1
                for _i in range(2):
                    total = v + w + saved
                    v, w = total, total.clone()
                    saved = w
                out[tile] = v + w + saved + other
            return out

        x = torch.arange(300, dtype=torch.float32, device=DEVICE)
        _, result = code_and_output(saved_clone, (x,))
        torch.testing.assert_close(result, 55 * x + 1, rtol=0, atol=0)
        _, result = code_and_output(fn, (x, 1))
        rows = [101 * (x + 4) + 10000 * (x + 1), 101 * (x + 8) + 10000 * (x + 5)]
        torch.testing.assert_close(result, torch.stack(rows), rtol=0, atol=0)
        for flag in (0, 1):
            _, result = code_and_output(both, (x, flag))
            torch.testing.assert_close(result, 101 * (x + 4), rtol=0, atol=0)

    @onlyBackends(["triton"])
    def test_an_update_in_place_reaches_both_results_of_a_branch_in_a_loop(self):
        # CuTe gives ``w`` a variable of its own in each arm.
        @helion.kernel(static_shapes=False)
        def fn(x: torch.Tensor, flag: int) -> torch.Tensor:
            out = torch.empty_like(x)
            for tile in hl.tile(x.size(0)):
                v, w = x[tile] * 2, x[tile] * 3
                for _i in range(2):
                    if flag > 0:
                        value = x[tile] + 1
                        v, w = value, value.detach()
                    else:
                        other = x[tile] + 2
                        v, w = other, other.detach()
                for _i in range(3):
                    v += 1
                out[tile] = v + 100 * w
            return out

        x = torch.arange(300, dtype=torch.float32, device=DEVICE)
        for flag, expected in ((1, 101 * (x + 4)), (0, 101 * (x + 5))):
            _, result = code_and_output(fn, (x, flag))
            torch.testing.assert_close(result, expected, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
