from __future__ import annotations

import torch

import helion
from helion._testing import DEVICE
from helion._testing import TestCase
from helion._testing import onlyBackends
from helion._testing import skipIfRefEager
import helion.language as hl


# Covers HelionTritonOverrides (floordiv/mod simplification and pow lowering);
# CuTe prints arithmetic through its own op overrides.
@onlyBackends(["triton"])
class TestTritonDivisionSimplification(TestCase):
    @skipIfRefEager("to_triton_code() requires compilation")
    def test_tile_index_divmod_simplified(self):

        @helion.kernel(
            config=helion.Config(block_sizes=[32, 32, 32], num_warps=4),
            static_shapes=True,
        )
        def gather_kernel(
            x: torch.Tensor,
            w: torch.Tensor,
            out: torch.Tensor,
            M_cols: hl.constexpr,
            K_b: hl.constexpr,
        ) -> None:
            M, N = out.size()
            K = w.size(0)
            for tile_m, tile_n in hl.tile([M, N]):
                acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
                for tile_k in hl.tile(K):
                    row = tile_m.index // M_cols
                    a = tile_k.index // K_b
                    b = tile_k.index % K_b
                    flat_idx = row[:, None] * K + a[None, :] * K_b + b[None, :]
                    a_tile = hl.load(x, [flat_idx])
                    acc = torch.addmm(acc, a_tile, w[tile_k, tile_n])
                out[tile_m, tile_n] = acc

        M_rows, M_cols, K_a, K_b, N = 16, 16, 4, 8, 32
        M, K = M_rows * M_cols, K_a * K_b

        x = torch.randn(M_rows * K, device=DEVICE)
        w = torch.randn(K, N, device=DEVICE)
        out = torch.empty(M, N, device=DEVICE)

        bound = gather_kernel.bind((x, w, out, M_cols, K_b))
        code = bound.to_triton_code()

        self.assertIn(" // ", code)
        self.assertIn(" % ", code)
        self.assertNotIn("signbit", code)
        self.assertNotIn("bitwise_not", code)
        self.assertNotIn("~", code)

        gather_kernel(x, w, out, M_cols, K_b)
        x_2d = x.view(M_rows, K)
        idx = torch.arange(M, device=DEVICE)
        rows = idx // M_cols
        expected = x_2d[rows] @ w
        torch.testing.assert_close(out, expected, rtol=1e-2, atol=1e-2)

    @skipIfRefEager("to_triton_code() requires compilation")
    def test_chained_divmod_simplified(self):

        @helion.kernel(
            config=helion.Config(block_sizes=[32], num_warps=4),
            static_shapes=True,
        )
        def decompose_kernel(
            out_row: torch.Tensor,
            out_col: torch.Tensor,
            W_out: hl.constexpr,
        ) -> None:
            (N,) = out_row.size()
            for tile in hl.tile(N):
                idx = tile.index
                row = idx // W_out
                col = idx % W_out
                out_row[tile] = row // 2
                out_col[tile] = col % 3

        H_out_val = 8
        W_out_val = 4
        total = H_out_val * W_out_val

        out_row = torch.empty(total, device=DEVICE, dtype=torch.int32)
        out_col = torch.empty(total, device=DEVICE, dtype=torch.int32)

        bound = decompose_kernel.bind((out_row, out_col, W_out_val))
        code = bound.to_triton_code()

        self.assertIn(" // ", code)
        self.assertIn(" % ", code)
        self.assertNotIn("signbit", code)
        self.assertNotIn("~", code)

        decompose_kernel(out_row, out_col, W_out_val)
        expected_row = (torch.arange(total, device=DEVICE) // W_out_val) // 2
        expected_col = (torch.arange(total, device=DEVICE) % W_out_val) % 3
        torch.testing.assert_close(out_row, expected_row.to(torch.int32))
        torch.testing.assert_close(out_col, expected_col.to(torch.int32))

    def test_dynamic_signed_divisors(self) -> None:
        @helion.kernel(config=helion.Config(block_sizes=[8]), static_shapes=False)
        def divmod_kernel(out: torch.Tensor, divisor: int) -> None:
            for tile in hl.tile(out.size(1)):
                index = tile.index
                negative_extent = -out.size(1)
                out[0, tile] = index // negative_extent
                out[1, tile] = index % negative_extent
                out[2, tile] = index // divisor
                out[3, tile] = index % divisor
                out[4, tile] = (index % divisor) // 3

        out = torch.empty((5, 8), device=DEVICE, dtype=torch.int32)
        index = torch.arange(out.size(1), device=DEVICE, dtype=torch.int32)
        for divisor in (5, -5):
            divmod_kernel(out, divisor)
            expected = torch.stack(
                (
                    index // -out.size(1),
                    index % -out.size(1),
                    index // divisor,
                    index % divisor,
                    (index % divisor) // 3,
                )
            )
            torch.testing.assert_close(out, expected)

    def test_divmod_of_a_tile_with_negative_origin(self) -> None:
        @helion.kernel(config=helion.Config(block_sizes=[8]), static_shapes=True)
        def divide(out: torch.Tensor) -> None:
            for tile in hl.tile(-4, 4):
                index = tile.index
                out[0, index + 4] = index // 3
                out[1, index + 4] = index % 3

        out = torch.empty((2, 8), device=DEVICE, dtype=torch.int32)
        divide(out)
        index = torch.arange(-4, 4, device=DEVICE, dtype=torch.int32)
        torch.testing.assert_close(out, torch.stack((index // 3, index % 3)))

    def test_divmod_of_signed_iotas(self) -> None:
        @helion.kernel(config=helion.Config(block_sizes=[8]), static_shapes=True)
        def divide(out: torch.Tensor, start: hl.constexpr, step: hl.constexpr) -> None:
            for tile in hl.tile(8):
                values = torch.ops.prims.iota.default(
                    8,
                    start=start,
                    step=step,
                    dtype=out.dtype,
                    device=out.device,
                    requires_grad=False,
                )
                out[0, tile] = values // 3
                out[1, tile] = values % 3

        out = torch.empty((2, 8), device=DEVICE, dtype=torch.int32)
        for start, step in ((-4, 1), (3, -1), (7, -1)):
            divide(out, start, step)
            values = torch.arange(8, device=DEVICE, dtype=torch.int32) * step + start
            torch.testing.assert_close(out, torch.stack((values // 3, values % 3)))

    def test_signed_iota_in_a_rolled_reduction(self) -> None:
        @helion.kernel(
            config=helion.Config(block_sizes=[2], reduction_loops=[8]),
            static_shapes=False,
        )
        def sum_rows(x: torch.Tensor, out: torch.Tensor) -> None:
            for tile in hl.tile(x.size(0)):
                row = x[tile, :]
                values = torch.ops.prims.iota.default(
                    row.size(1),
                    start=120,
                    step=1,
                    dtype=torch.int8,
                    device=x.device,
                    requires_grad=False,
                )
                out[tile] = (row + (values % 3).int()[None, :]).sum(1)

        x = torch.arange(32, dtype=torch.int32, device=DEVICE).reshape(2, 16)
        out = torch.empty(2, dtype=torch.int32, device=DEVICE)
        sum_rows(x, out)
        values = torch.arange(120, 136, dtype=torch.int8, device=DEVICE)
        torch.testing.assert_close(out, (x + (values % 3).int()).sum(1).int())


@onlyBackends(["triton"])
class TestTritonPow(TestCase):
    def test_pow_lowering(self) -> None:
        @helion.kernel(
            config=helion.Config(block_sizes=[32], num_warps=4),
            static_shapes=True,
        )
        def pow_kernel(x: torch.Tensor, y: torch.Tensor, out: torch.Tensor) -> None:
            for tile in hl.tile(x.size(0)):
                out[tile] = torch.pow(x[tile], y[tile])

        @helion.kernel(
            config=helion.Config(block_sizes=[32], num_warps=4),
            static_shapes=True,
        )
        def pow_scalar_kernel(x: torch.Tensor, out: torch.Tensor) -> None:
            for tile in hl.tile(x.size(0)):
                out[tile] = (10000.0 ** x[tile]) + ((x[tile] + 0.5) ** 1.5)

        a = torch.tensor(
            [2.0, 0.0, -2.0, -2.0, -2.0, 1.0, 0.5, float("nan")],
            device=DEVICE,
            dtype=torch.float32,
        )
        b = torch.tensor(
            [3.0, 0.0, 2.0, 3.0, 0.5, float("nan"), -2.0, 0.0],
            device=DEVICE,
            dtype=torch.float32,
        )
        for u, v, rtol, atol in (
            (a, b, 1e-5, 1e-5),
            (a.double(), b.double(), 1e-12, 1e-12),
            (
                torch.rand(32, device=DEVICE, dtype=torch.bfloat16) + 0.1,
                torch.rand(32, device=DEVICE, dtype=torch.bfloat16) * 2.0,
                1e-2,
                1e-2,
            ),
        ):
            out = torch.empty_like(u)
            pow_kernel(u, v, out)
            torch.testing.assert_close(
                out, torch.pow(u, v), equal_nan=True, rtol=rtol, atol=atol
            )

        exponents = torch.arange(32, device=DEVICE, dtype=torch.float32) / 32.0
        out_s = torch.empty_like(exponents)
        pow_scalar_kernel(exponents, out_s)
        expected_s = (10000.0**exponents) + ((exponents + 0.5) ** 1.5)
        torch.testing.assert_close(out_s, expected_s, rtol=1e-4, atol=1e-4)
