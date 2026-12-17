from __future__ import annotations

import ast
import unittest

import torch

import helion
from helion._testing import DEVICE
from helion._testing import RefEagerTestDisabled
from helion._testing import TestCase
from helion._testing import code_and_output
from helion._testing import onlyBackends
import helion.language as hl
from helion.runtime.settings import _get_backend


@onlyBackends(["triton", "cute"])
class TestJaggedTile(RefEagerTestDisabled, TestCase):
    def test_inline_jagged_parent(self):
        @helion.kernel(static_shapes=True, config=helion.Config(block_sizes=[2, 4]))
        def copy(x, lengths, biases, out, from_tuple: hl.constexpr):
            for rows in hl.tile(x.size(0)):
                bias = biases[rows]
                if from_tuple:
                    captures = (bias, lengths[rows])
                    for cols in hl.jagged_tile(captures[1]):
                        out[rows, cols] = x[rows, cols] + captures[0][:, None]
                else:
                    for cols in hl.jagged_tile(lengths[rows]):
                        out[rows, cols] = x[rows, cols] + bias[:, None]

        x = torch.arange(48, device=DEVICE, dtype=torch.int32).reshape(6, 8)
        lengths = torch.tensor([0, 0, 2, 4, 5, 8], device=DEVICE, dtype=torch.int32)
        biases = torch.tensor([3, 5, 7, 11, 13, 17], device=DEVICE, dtype=torch.int32)
        expected = torch.full((6, 10), -71, device=DEVICE, dtype=torch.int32)
        valid = torch.arange(8, device=DEVICE) < lengths[:, None]
        expected[:, 1:9] = torch.where(valid, x + biases[:, None], -71)
        for from_tuple in (False, True):
            backing = torch.full_like(expected, -71)
            copy(x, lengths, biases, backing[:, 1:9], from_tuple)
            torch.testing.assert_close(backing, expected, rtol=0, atol=0)

    def test_jagged_parent_is_evaluated_before_the_body_rebinds_it(self):
        @helion.kernel(static_shapes=True, config=helion.Config(block_sizes=[2, 4]))
        def copy(x, lengths, out, remaining, from_tuple: hl.constexpr):
            for rows in hl.tile(x.size(0)):
                ends = lengths[rows]
                if from_tuple:
                    pair = (ends + 1, ends)
                    for cols in hl.jagged_tile(pair[1]):
                        out[rows, cols] = x[rows, cols]
                        ends = ends - 4
                else:
                    for cols in hl.jagged_tile(ends):
                        out[rows, cols] = x[rows, cols]
                        ends = ends - 4
                remaining[rows] = ends

        x = torch.arange(32, device=DEVICE, dtype=torch.int32).reshape(4, 8)
        lengths = x.new_tensor([8, 5, 0, 0])
        valid = torch.arange(8, device=DEVICE) < lengths[:, None]
        expected = torch.full((4, 10), -71, device=DEVICE, dtype=torch.int32)
        expected[:, 1:9] = torch.where(valid, x, -71)
        for from_tuple in (False, True):
            backing = torch.full_like(expected, -71)
            remaining = torch.full_like(lengths, -71)
            copy(x, lengths, backing[:, 1:9], remaining, from_tuple)
            torch.testing.assert_close(backing, expected, rtol=0, atol=0)
            torch.testing.assert_close(remaining, x.new_tensor([0, -3, 0, 0]))

    def test_jagged_header_argument_spellings_without_other_captures(self):
        @helion.kernel(static_shapes=True, config=helion.Config(block_sizes=[2, 4]))
        def copy(x, lengths, out, spelling: hl.constexpr):
            for rows in hl.tile(x.size(0)):
                if spelling == "tile_alias":
                    ends = lengths[rows]
                    idx = rows
                    for cols in hl.jagged_tile(ends):
                        idx = rows
                        out[idx, cols] = x[idx, cols]
                elif spelling == "keyword":
                    for cols in hl.jagged_tile(parent=lengths[rows]):
                        out[rows, cols] = x[rows, cols]
                elif spelling == "star":
                    for cols in hl.jagged_tile(*(lengths[rows],)):
                        out[rows, cols] = x[rows, cols]
                else:
                    for cols in hl.jagged_tile(lengths[rows]):
                        out[rows, cols] = x[rows, cols]

        x = torch.arange(16, device=DEVICE, dtype=torch.int32).reshape(2, 8)
        lengths = x.new_tensor([8, 5])
        expected = torch.where(
            torch.arange(8, device=DEVICE) < lengths[:, None], x, -71
        )
        for spelling in ("keyword", "star", "positional", "tile_alias"):
            out = torch.full_like(x, -71)
            copy(x, lengths, out, spelling)
            torch.testing.assert_close(out, expected, rtol=0, atol=0)

    def test_jagged_tile_jagged_sum(self):
        @helion.kernel(autotune_effort="none")
        def jagged_row_sum(
            x_data: torch.Tensor, x_offsets: torch.Tensor
        ) -> torch.Tensor:
            b = x_offsets.size(0) - 1
            out = torch.zeros([b], dtype=x_data.dtype, device=x_data.device)

            for tile_b in hl.tile(b):
                starts = x_offsets[tile_b]
                ends = x_offsets[tile_b.index + 1]
                nnz = ends - starts
                acc = hl.zeros([tile_b], dtype=x_data.dtype)

                for tile_k in hl.jagged_tile(nnz):
                    idx = starts[:, None] + tile_k.index[None, :]
                    acc += x_data[idx].sum(dim=1)

                out[tile_b] = acc
            return out

        offsets = torch.tensor([0, 3, 4, 8, 10], device=DEVICE, dtype=torch.long)
        x = torch.randn(int(offsets[-1].item()), device=DEVICE, dtype=torch.float32)

        def ref(x_data: torch.Tensor, x_offsets: torch.Tensor) -> torch.Tensor:
            b = x_offsets.numel() - 1
            out = torch.zeros([b], dtype=x_data.dtype, device=x_data.device)
            for i in range(b):
                s = int(x_offsets[i].item())
                e = int(x_offsets[i + 1].item())
                out[i] = x_data[s:e].sum()
            return out

        _, result = code_and_output(jagged_row_sum, (x, offsets))
        torch.testing.assert_close(result, ref(x, offsets))

    def test_jagged_tile_singleton_parent(self):
        @helion.kernel(autotune_effort="none")
        def jagged_row_sum(values: torch.Tensor, offsets: torch.Tensor) -> torch.Tensor:
            out = torch.empty(
                offsets.numel() - 1, device=values.device, dtype=values.dtype
            )
            for row in hl.tile(out.numel(), block_size=1):
                starts = offsets[row]
                lengths = offsets[row.index + 1] - starts
                acc = hl.zeros([row], dtype=values.dtype)
                for column in hl.jagged_tile(lengths):
                    indices = starts[:, None] + column.index[None, :]
                    acc += values[indices].sum(dim=1)
                out[row] = acc
            return out

        values = torch.arange(1, 13, dtype=torch.float32, device=DEVICE)
        offsets = torch.tensor([0, 3, 3, 11, 12], device=DEVICE)
        _, result = code_and_output(jagged_row_sum, (values, offsets), block_sizes=[4])
        torch.testing.assert_close(
            result, torch.tensor([6.0, 0.0, 60.0, 12.0], device=DEVICE)
        )

    def test_jagged_tile_mean_over_the_jagged_dim_is_rejected(self):
        """Each row of the parent tile holds its own number of elements, so a mean over the jagged dim has no one divisor; it used to divide by the block."""

        @helion.kernel(autotune_effort="none")
        def jagged_row_means(
            x_data: torch.Tensor, x_offsets: torch.Tensor
        ) -> torch.Tensor:
            b = x_offsets.size(0) - 1
            out = torch.zeros([b], dtype=x_data.dtype, device=x_data.device)

            for tile_b in hl.tile(b):
                starts = x_offsets[tile_b]
                ends = x_offsets[tile_b.index + 1]
                nnz = ends - starts
                acc = hl.zeros([tile_b], dtype=x_data.dtype)

                for tile_k in hl.jagged_tile(nnz):
                    idx = starts[:, None] + tile_k.index[None, :]
                    acc += x_data[idx].mean(dim=1)

                out[tile_b] = acc
            return out

        offsets = torch.tensor([0, 3, 4, 8, 10], device=DEVICE, dtype=torch.long)
        x = torch.randn(int(offsets[-1].item()), device=DEVICE, dtype=torch.float32)
        with self.assertRaisesRegex(
            helion.exc.InductorLoweringError, "mean over the jagged tile dim"
        ):
            jagged_row_means.bind((x, offsets))

    def test_jagged_tile_mean_over_a_derived_jagged_dim_is_rejected(self):
        """``torch.cat([v, v], dim=1)`` sizes its dim ``2 * block`` rather than the block symbol; the mean divided by the padded ``2 * 4096``."""

        @helion.kernel(autotune_effort="none")
        def jagged_doubled_row_means(
            x_data: torch.Tensor, x_offsets: torch.Tensor
        ) -> torch.Tensor:
            b = x_offsets.size(0) - 1
            out = torch.zeros([b], dtype=x_data.dtype, device=x_data.device)

            for tile_b in hl.tile(b):
                starts = x_offsets[tile_b]
                ends = x_offsets[tile_b.index + 1]
                nnz = ends - starts
                acc = hl.zeros([tile_b], dtype=x_data.dtype)

                for tile_k in hl.jagged_tile(nnz):
                    idx = starts[:, None] + tile_k.index[None, :]
                    v = x_data[idx]
                    acc += torch.cat([v, v], dim=1).mean(dim=1)

                out[tile_b] = acc
            return out

        offsets = torch.tensor([0, 3, 4, 8, 10], device=DEVICE, dtype=torch.long)
        x = torch.randn(int(offsets[-1].item()), device=DEVICE, dtype=torch.float32)
        with self.assertRaisesRegex(
            helion.exc.InductorLoweringError, "mean over the jagged tile dim"
        ):
            jagged_doubled_row_means.bind((x, offsets))

    def test_jagged_tile_mean_over_a_sibling_dim_is_allowed(self):
        """A sum over the jagged dim followed by a mean over the sibling feature dim has one divisor per tile and stays."""

        @helion.kernel(autotune_effort="none")
        def jagged_sum_then_feature_mean(
            x: torch.Tensor, lengths: torch.Tensor
        ) -> torch.Tensor:
            b, _, f = x.size()
            out = torch.zeros([b], dtype=x.dtype, device=x.device)
            for tile_b in hl.tile(b):
                lens = lengths[tile_b]
                for tile_m in hl.tile(f):
                    acc = hl.zeros([tile_b, tile_m], dtype=x.dtype)
                    for tile_k in hl.jagged_tile(lens):
                        acc = acc + x[tile_b, tile_k, tile_m].sum(dim=1)
                    hl.atomic_add(out, [tile_b], acc.mean(dim=1))
            return out

        lengths = torch.tensor([3, 0, 8, 5], device=DEVICE, dtype=torch.long)
        x = torch.randn(4, 8, 16, device=DEVICE, dtype=torch.float32)
        keep = torch.arange(8, device=DEVICE)[None, :, None] < lengths[:, None, None]
        expected = (x * keep).sum(dim=1).mean(dim=1)
        _, result = code_and_output(jagged_sum_then_feature_mean, (x, lengths))
        torch.testing.assert_close(result, expected)

    def test_jagged_tile_reduction_mask(self):
        @helion.kernel(autotune_effort="none")
        def jagged_row_sum(
            x_data: torch.Tensor, x_offsets: torch.Tensor
        ) -> torch.Tensor:
            b = x_offsets.size(0) - 1
            out = torch.zeros([b], dtype=x_data.dtype, device=x_data.device)

            for tile_b in hl.tile(b):
                starts = x_offsets[tile_b]
                ends = x_offsets[tile_b.index + 1]
                nnz = ends - starts
                acc = hl.zeros([tile_b], dtype=x_data.dtype)

                for tile_k in hl.jagged_tile(nnz):
                    idx = starts[:, None] + tile_k.index[None, :]
                    acc += (x_data[idx] + 1).sum(dim=1)

                out[tile_b] = acc
            return out

        offsets = torch.tensor([0, 3, 4, 8, 10], device=DEVICE, dtype=torch.long)
        x = torch.randn(int(offsets[-1].item()), device=DEVICE, dtype=torch.float32)

        def ref(x_data: torch.Tensor, x_offsets: torch.Tensor) -> torch.Tensor:
            b = x_offsets.numel() - 1
            out = torch.zeros([b], dtype=x_data.dtype, device=x_data.device)
            for i in range(b):
                s = int(x_offsets[i].item())
                e = int(x_offsets[i + 1].item())
                out[i] = (x_data[s:e] + 1).sum()
            return out

        code, result = code_and_output(jagged_row_sum, (x, offsets))
        if _get_backend() == "cute":
            self.assertIn("mask_1 = indices_1 < v_2", code)
            self.assertIn("if mask_1 else cutlass.Float32(0)", code)
        else:
            self.assertIn("tl.where", code)
        torch.testing.assert_close(result, ref(x, offsets))

    def test_jagged_tile_blocksize_1(self):
        @helion.kernel(config={"block_sizes": [32, 1]})
        def jagged_row_sum(
            x_data: torch.Tensor, x_offsets: torch.Tensor
        ) -> torch.Tensor:
            b = x_offsets.size(0) - 1
            out = torch.zeros([b], dtype=x_data.dtype, device=x_data.device)

            for tile_b in hl.tile(b):
                starts = x_offsets[tile_b]
                ends = x_offsets[tile_b.index + 1]
                nnz = ends - starts
                acc = hl.zeros([tile_b], dtype=x_data.dtype)

                for tile_k in hl.jagged_tile(nnz):
                    idx = starts[:, None] + tile_k.index[None, :]
                    acc = acc + x_data[idx].sum(dim=1)

                out[tile_b] = acc
            return out

        offsets = torch.tensor([0, 3, 4, 8, 10], device=DEVICE, dtype=torch.long)
        x = torch.randn(int(offsets[-1].item()), device=DEVICE, dtype=torch.float32)

        def ref(x_data: torch.Tensor, x_offsets: torch.Tensor) -> torch.Tensor:
            b = x_offsets.numel() - 1
            out = torch.zeros([b], dtype=x_data.dtype, device=x_data.device)
            for i in range(b):
                s = int(x_offsets[i].item())
                e = int(x_offsets[i + 1].item())
                out[i] = x_data[s:e].sum()
            return out

        code, result = code_and_output(jagged_row_sum, (x, offsets))
        torch.testing.assert_close(result, ref(x, offsets))
        if _get_backend() == "cute":
            self.assertIn(
                "mask_0 = cutlass.Int32(cute.arch.thread_idx()[0]) < _BLOCK_SIZE_0 and indices_0 < 4",
                code,
            )
            self.assertIn("mask_1 = indices_1 < v_2", code)
            self.assertIn("if mask_0 and mask_1 else cutlass.Float32(0)", code)
        else:
            self.assertIn("mask_1 = indices_1[None, :] < v_2[:, None]", code)
            self.assertIn("mask_0[:, None] & mask_1", code)

    def test_nested_jagged_tile(self):
        @helion.kernel(autotune_effort="none")
        def dense_jagged_mean(
            x: torch.Tensor,
            lengths: torch.Tensor,
            feature_counts: torch.Tensor,
        ) -> torch.Tensor:
            b = x.size(0)
            max_m = x.size(2)
            out = torch.zeros([b, max_m], dtype=x.dtype, device=x.device)

            for tile_b in hl.tile(b):
                row_lengths = lengths[tile_b]
                row_feature_counts = feature_counts[tile_b]

                for tile_m in hl.jagged_tile(row_feature_counts):
                    acc = hl.zeros([tile_b, tile_m], dtype=x.dtype)

                    for tile_k in hl.jagged_tile(row_lengths):
                        acc += x[tile_b, tile_k, tile_m].sum(dim=1)

                    out[tile_b, tile_m] = acc / row_lengths.to(x.dtype)[:, None]

            return out

        lengths = torch.tensor([3, 1, 2], device=DEVICE, dtype=torch.long)
        feature_counts = torch.tensor([2, 4, 3], device=DEVICE, dtype=torch.int32)
        max_k = 4
        max_m = 5
        x = torch.arange(
            lengths.numel() * max_k * max_m,
            device=DEVICE,
            dtype=torch.float32,
        ).view(-1, max_k, max_m)

        def ref(
            x_data: torch.Tensor,
            row_lengths: torch.Tensor,
            row_feature_counts: torch.Tensor,
        ) -> torch.Tensor:
            b = x_data.size(0)
            out = torch.zeros(
                (b, x_data.size(2)),
                dtype=x_data.dtype,
                device=x_data.device,
            )
            for i in range(b):
                k = int(row_lengths[i].item())
                f = int(row_feature_counts[i].item())
                out[i, :f] = x_data[i, :k, :f].mean(dim=0)
            return out

        code, result = code_and_output(dense_jagged_mean, (x, lengths, feature_counts))
        if _get_backend() == "cute":
            self.assertIn("mask_1 = indices_1 < row_feature_counts", code)
            self.assertIn("mask_2 = indices_2 < row_lengths_copy_0", code)
            # Boolean balancing may change parentheses, while the guarded
            # load must retain all three masks in their short-circuit order.
            loads = [
                node.value
                for node in ast.walk(ast.parse(code))
                if isinstance(node, ast.Assign)
                and any(
                    isinstance(target, ast.Name) and target.id == "load"
                    for target in node.targets
                )
            ]
            self.assertEqual(len(loads), 1)
            load = loads[0]
            assert isinstance(load, ast.IfExp)

            def conjuncts(node: ast.AST) -> list[str]:
                if isinstance(node, ast.BoolOp) and isinstance(node.op, ast.And):
                    return [term for value in node.values for term in conjuncts(value)]
                return [ast.unparse(node)]

            self.assertEqual(conjuncts(load.test), ["mask_0", "mask_2", "mask_1"])
        else:
            self.assertIn(
                "mask_1 = indices_1[None, :] < row_feature_counts[:, None]", code
            )
            self.assertIn(
                "mask_2 = indices_2[None, :] < row_lengths_copy_0[:, None]", code
            )
            self.assertIn(
                "mask_0[:, None, None] & mask_2[:, :, None] & mask_1[:, None, :]",
                code,
            )
            self.assertIn("mask_0[:, None] & mask_1", code)

        torch.testing.assert_close(result, ref(x, lengths, feature_counts))

    def test_jagged_tile_cannot_be_used_without_parent(self):
        @helion.kernel(autotune_effort="none")
        def chained_jagged_mean(
            x: torch.Tensor,
            lengths: torch.Tensor,
            feature_counts: torch.Tensor,
        ) -> torch.Tensor:
            b = x.size(0)
            out = torch.zeros([b], dtype=x.dtype, device=x.device)

            for tile_b in hl.tile(b):
                row_lengths = lengths[tile_b]
                row_acc = hl.zeros([tile_b], dtype=x.dtype)

                for tile_k in hl.jagged_tile(row_lengths):
                    # jagged_tile (tile_k) cannot be used alone; the parent tile (tile_b) must be involved.
                    # Correct code should be :
                    # token_feature_counts = feature_counts[tile_b[:,None]*0 + tile_k[None,:]]
                    token_feature_counts = feature_counts[tile_k]
                    token_acc = hl.zeros([tile_b, tile_k], dtype=x.dtype)

                    for tile_m in hl.jagged_tile(token_feature_counts):
                        token_acc += x[tile_b, tile_k, tile_m].sum(dim=2)

                    row_acc += (
                        token_acc / token_feature_counts[None, :].to(x.dtype)
                    ).sum(dim=1)

                out[tile_b] = row_acc / row_lengths.to(x.dtype)

            return out

        lengths = torch.tensor([3, 1, 2], device=DEVICE, dtype=torch.long)
        feature_counts = torch.tensor([2, 4, 3, 5], device=DEVICE, dtype=torch.int32)
        max_k = 4
        max_m = 5
        x = torch.arange(
            lengths.numel() * max_k * max_m,
            device=DEVICE,
            dtype=torch.float32,
        ).view(-1, max_k, max_m)

        with self.assertRaises(helion.exc.InvalidJaggedTileUsage):
            _, result = code_and_output(
                chained_jagged_mean, (x, lengths, feature_counts)
            )

    def test_jagged_tile_cannot_be_outermost_loop(self):
        @helion.kernel(autotune_effort="none")
        def bad_outer_jagged_tile(
            x: torch.Tensor, lengths: torch.Tensor
        ) -> torch.Tensor:
            out = torch.zeros_like(x)
            for tile_i in hl.jagged_tile(lengths):
                out[tile_i] = x[tile_i]
            return out

        x = torch.randn(8, device=DEVICE)
        lengths = torch.tensor([2, 3], device=DEVICE, dtype=torch.long)

        with self.assertRaises(helion.exc.InvalidJaggedTileUsage):
            code_and_output(bad_outer_jagged_tile, (x, lengths))

    def test_jagged_tile_cannot_be_outer_and_scalar(self):
        @helion.kernel(autotune_effort="none")
        def bad_outer_jagged_tile(
            x: torch.Tensor, lengths: torch.Tensor
        ) -> torch.Tensor:
            out = torch.zeros_like(x)
            (m,) = x.size()
            for tile_i in hl.jagged_tile(m):
                out[tile_i] = x[tile_i]
            return out

        x = torch.randn(8, device=DEVICE)
        lengths = torch.tensor([2, 3], device=DEVICE, dtype=torch.long)

        with self.assertRaises(helion.exc.InvalidJaggedTileUsage):
            code_and_output(bad_outer_jagged_tile, (x, lengths))

    def test_jagged_tile_no_scalar_bound(self):
        @helion.kernel(autotune_effort="none")
        def dense_add_bad_jagged_tile(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            m, n = x.size()
            out = torch.empty_like(x)
            for tile_m in hl.tile(m):
                for tile_n in hl.jagged_tile(n):
                    out[tile_m, tile_n] = x[tile_m, tile_n] + y[tile_m, tile_n]
            return out

        x = torch.randn([8, 16], device=DEVICE)
        y = torch.randn([8, 16], device=DEVICE)

        with self.assertRaises(helion.exc.InvalidJaggedTileUsage):
            code_and_output(dense_add_bad_jagged_tile, (x, y))

    def test_jagged_tile_2d_parent(self):
        @helion.kernel(autotune_effort="none")
        def jagged_tile_2d_parent(
            x: torch.Tensor, lengths: torch.Tensor
        ) -> torch.Tensor:
            b1, b2 = lengths.size()
            out = torch.zeros([b1, b2], dtype=x.dtype, device=x.device)
            for tile_b1, tile_b2 in hl.tile([b1, b2]):
                row_lengths = lengths[tile_b1, tile_b2]
                acc = hl.zeros([tile_b1, tile_b2], dtype=x.dtype)
                for tile_k in hl.jagged_tile(row_lengths):
                    acc += x[tile_b1, tile_b2, tile_k].sum(dim=2)
                out[tile_b1, tile_b2] = acc
            return out

        lengths = torch.tensor([[3, 1], [2, 4]], device=DEVICE, dtype=torch.long)
        max_k = 5
        x = torch.randn(2, 2, max_k, device=DEVICE, dtype=torch.float32)

        def ref(x_data: torch.Tensor, row_lengths: torch.Tensor) -> torch.Tensor:
            b1, b2 = row_lengths.size()
            out = torch.zeros((b1, b2), dtype=x_data.dtype, device=x_data.device)
            for i in range(b1):
                for j in range(b2):
                    L = int(row_lengths[i, j].item())
                    out[i, j] = x_data[i, j, :L].sum()
            return out

        code, result = code_and_output(jagged_tile_2d_parent, (x, lengths))
        if _get_backend() == "cute":
            self.assertIn("mask_2 = indices_2 < row_lengths", code)
        else:
            self.assertIn(
                "mask_2 = indices_2[None, None, :] < row_lengths[:, :, None]",
                code,
            )
        torch.testing.assert_close(result, ref(x, lengths))

    def test_jagged_tile_tensor_index_parent_blocksize_1(self):
        # Regression: jagged_tile with parent block_size=1 exercises
        # jagged_tile_expand_str on a (P_b, P_k) mask against a (1, P_k)-style
        # output, which is where the size-1 dst fallback becomes relevant.
        @helion.kernel(config={"block_sizes": [1, 4]})
        def jagged_row_sum(
            x_data: torch.Tensor, x_offsets: torch.Tensor
        ) -> torch.Tensor:
            b = x_offsets.size(0) - 1
            out = torch.zeros([b], dtype=x_data.dtype, device=x_data.device)
            for tile_b in hl.tile(b):
                starts = x_offsets[tile_b]
                ends = x_offsets[tile_b.index + 1]
                nnz = ends - starts
                acc = hl.zeros([tile_b], dtype=x_data.dtype)
                for tile_k in hl.jagged_tile(nnz):
                    idx = starts[:, None] + tile_k.index[None, :]
                    acc += x_data[idx].sum(dim=1)
                out[tile_b] = acc
            return out

        offsets = torch.tensor([0, 3, 4, 8, 10], device=DEVICE, dtype=torch.long)
        x = torch.randn(int(offsets[-1].item()), device=DEVICE, dtype=torch.float32)

        def ref(x_data: torch.Tensor, x_offsets: torch.Tensor) -> torch.Tensor:
            b = x_offsets.numel() - 1
            out = torch.zeros([b], dtype=x_data.dtype, device=x_data.device)
            for i in range(b):
                s = int(x_offsets[i].item())
                e = int(x_offsets[i + 1].item())
                out[i] = x_data[s:e].sum()
            return out

        _, result = code_and_output(jagged_row_sum, (x, offsets))
        torch.testing.assert_close(result, ref(x, offsets))

    def test_jagged_tile_fixed_blocksize_1_parent(self):
        # Regression: a parent tile with a fixed block_size=1 must keep its
        # block id in derived shapes. Narrowing its block symbol to [1, 1]
        # traced x_offsets[tile_b.index + 1] as shape [1], so idx lost the
        # parent dim and raised InvalidJaggedTileUsage.
        @helion.kernel(autotune_effort="none")
        def jagged_row_sum(
            x_data: torch.Tensor, x_offsets: torch.Tensor
        ) -> torch.Tensor:
            b = x_offsets.size(0) - 1
            out = torch.zeros([b], dtype=x_data.dtype, device=x_data.device)
            for tile_b in hl.tile(b, block_size=1):
                starts = x_offsets[tile_b]
                ends = x_offsets[tile_b.index + 1]
                nnz = ends - starts
                acc = hl.zeros([tile_b], dtype=x_data.dtype)
                for tile_k in hl.jagged_tile(nnz):
                    idx = starts[:, None] + tile_k.index[None, :]
                    acc += x_data[idx].sum(dim=1)
                out[tile_b] = acc
            return out

        offsets = torch.tensor([0, 3, 4, 8, 10], device=DEVICE, dtype=torch.long)
        x = torch.randn(int(offsets[-1].item()), device=DEVICE, dtype=torch.float32)
        expected = torch.stack(
            [
                x[s:e].sum()
                for s, e in zip(
                    offsets[:-1].tolist(), offsets[1:].tolist(), strict=True
                )
            ]
        )

        _, result = code_and_output(jagged_row_sum, (x, offsets))
        torch.testing.assert_close(result, expected)

    def test_jagged_tile_tensor_index_2d_parent_blocksize_1(self):
        # Regression: 2-D parent with block_sizes=[1, 1, 4] routes a 3-D jagged
        # mask through the handle_broadcast_tensor + jagged_tile_expand_str
        # pipeline. Verifies the dispatch path on an ND parent shape.
        @helion.kernel(config={"block_sizes": [1, 1, 4]})
        def jagged_tile_2d_parent(
            x_data: torch.Tensor, offsets: torch.Tensor
        ) -> torch.Tensor:
            b1, b2 = offsets.size(0) - 1, offsets.size(1)
            out = torch.zeros([b1, b2], dtype=x_data.dtype, device=x_data.device)
            for tile_b1, tile_b2 in hl.tile([b1, b2]):
                starts = offsets[tile_b1, tile_b2]
                ends = offsets[tile_b1.index + 1, tile_b2]
                nnz = ends - starts
                acc = hl.zeros([tile_b1, tile_b2], dtype=x_data.dtype)
                for tile_k in hl.jagged_tile(nnz):
                    idx = starts[:, :, None] + tile_k.index[None, None, :]
                    acc += x_data[idx].sum(dim=2)
                out[tile_b1, tile_b2] = acc
            return out

        offsets = torch.tensor(
            [[0, 0], [3, 2], [4, 5], [8, 7]], device=DEVICE, dtype=torch.long
        )
        total = int(offsets[-1].max().item()) + 4
        x = torch.randn(total, device=DEVICE, dtype=torch.float32)

        def ref(x_data: torch.Tensor, off: torch.Tensor) -> torch.Tensor:
            b1 = off.size(0) - 1
            b2 = off.size(1)
            out = torch.zeros((b1, b2), dtype=x_data.dtype, device=x_data.device)
            for i in range(b1):
                for j in range(b2):
                    s = int(off[i, j].item())
                    e = int(off[i + 1, j].item())
                    out[i, j] = x_data[s:e].sum()
            return out

        _, result = code_and_output(jagged_tile_2d_parent, (x, offsets))
        torch.testing.assert_close(result, ref(x, offsets))


if __name__ == "__main__":
    unittest.main()
