from __future__ import annotations

from pathlib import Path
import unittest
from unittest.mock import patch

import torch
from torch._inductor.utils import device_supports_fp64

import helion
from helion import Config
from helion import _compat
from helion._compiler import matmul_utils
from helion._testing import DEVICE
from helion._testing import HALF_DTYPE
from helion._testing import RefEagerTestBase
from helion._testing import TestCase
from helion._testing import code_and_output
from helion._testing import import_path
from helion._testing import in_ref_eager_mode
from helion._testing import is_xpu
from helion._testing import onlyBackends
from helion._testing import output_only
from helion._testing import skipIfNotTriton
from helion._testing import skipIfRefEager
from helion._testing import skipIfTileIR
from helion._testing import skipIfXPU
from helion._testing import skipUnlessBlockPtr
from helion._testing import skipUnlessTensorDescriptor
import helion.language as hl
from helion.runtime.settings import _get_backend

_orig_matmul_fp32_precision: str = "none"
_orig_cudnn_fp32_precision: str = "none"


def setUpModule() -> None:
    global _orig_matmul_fp32_precision, _orig_cudnn_fp32_precision
    _orig_matmul_fp32_precision = torch.backends.cuda.matmul.fp32_precision
    _orig_cudnn_fp32_precision = torch.backends.cudnn.conv.fp32_precision
    torch.backends.cuda.matmul.fp32_precision = "tf32"
    torch.backends.cudnn.conv.fp32_precision = "tf32"


def tearDownModule() -> None:
    torch.backends.cuda.matmul.fp32_precision = _orig_matmul_fp32_precision
    torch.backends.cudnn.conv.fp32_precision = _orig_cudnn_fp32_precision


examples_dir = Path(__file__).parent.parent / "examples"


def _get_examples_matmul():
    """Lazy accessor to avoid CUDA init during pytest-xdist collection."""
    return import_path(examples_dir / "matmul.py").matmul


@helion.kernel
def matmul_with_addmm(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    m, k = x.size()
    _, n = y.size()
    out = torch.empty(
        [m, n], dtype=torch.promote_types(x.dtype, y.dtype), device=x.device
    )
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], y[tile_k, tile_n])
        out[tile_m, tile_n] = acc
    return out


@helion.kernel
def matmul_without_addmm(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    m, k = x.size()
    _, n = y.size()
    out = torch.empty(
        [m, n], dtype=torch.promote_types(x.dtype, y.dtype), device=x.device
    )
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc += torch.matmul(x[tile_m, tile_k], y[tile_k, tile_n])
        out[tile_m, tile_n] = acc
    return out


@helion.kernel(static_shapes=True)
def matmul_static_shapes(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    m, k = x.size()
    k2, n = y.size()
    assert k == k2, f"size mismatch {k} != {k2}"
    out = torch.empty(
        [m, n], dtype=torch.promote_types(x.dtype, y.dtype), device=x.device
    )
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc += torch.matmul(x[tile_m, tile_k], y[tile_k, tile_n])
        out[tile_m, tile_n] = acc
    return out


@onlyBackends(["triton", "cute"])
class TestMatmul(RefEagerTestBase, TestCase):
    def test_matmul0(self):
        args = (
            torch.randn([128, 128], device=DEVICE, dtype=torch.float32),
            torch.randn([128, 128], device=DEVICE, dtype=torch.float32),
        )
        code, output = code_and_output(
            matmul_without_addmm,
            args,
            block_sizes=[16, 16, 16],
            num_threads=[16, 16, 1],
            l2_grouping=4,
        )
        torch.testing.assert_close(output, args[0] @ args[1], atol=1e-1, rtol=1e-2)

    def test_matmul1(self):
        args = (
            torch.randn([128, 128], device=DEVICE, dtype=torch.float32),
            torch.randn([128, 128], device=DEVICE, dtype=torch.float32),
        )
        code, output = code_and_output(
            _get_examples_matmul(),
            args,
            block_sizes=[16, 16, 16],
            loop_order=[1, 0],
        )
        torch.testing.assert_close(output, args[0] @ args[1], atol=1e-1, rtol=1e-2)

    def test_matmul3(self):
        args = (
            torch.randn([128, 128], device=DEVICE, dtype=torch.float32),
            torch.randn([128, 128], device=DEVICE, dtype=torch.float32),
        )
        code, output = code_and_output(
            matmul_with_addmm,
            args,
            block_sizes=[16, 16, 16],
            num_threads=[16, 16, 1],
            l2_grouping=4,
        )
        torch.testing.assert_close(output, args[0] @ args[1], atol=1e-1, rtol=1e-2)

    def test_matmul_transposed_rhs_fallback(self):
        @helion.kernel
        def matmul_transposed_rhs(
            x: torch.Tensor, weight: torch.Tensor
        ) -> torch.Tensor:
            m, k = x.size()
            n, k2 = weight.size()
            assert k == k2, f"size mismatch {k} != {k2}"
            out = torch.empty(
                [m, n],
                dtype=torch.promote_types(x.dtype, weight.dtype),
                device=x.device,
            )
            for tile_m, tile_n, tile_k in hl.tile([m, n, k]):
                out[tile_m, tile_n] = torch.mm(
                    x[tile_m, tile_k],
                    weight[tile_n, tile_k].T,
                )
            return out

        args = (
            torch.randn([4, 8], device=DEVICE, dtype=torch.float32),
            torch.randn([6, 8], device=DEVICE, dtype=torch.float32),
        )
        code, output = code_and_output(
            matmul_transposed_rhs,
            args,
            block_sizes=[1, 1, 8],
            num_threads=[1, 1, 8],
        )
        expected = args[0] @ args[1].T
        torch.testing.assert_close(output, expected, atol=1e-2, rtol=1e-3)
        if _get_backend() == "cute":
            self.assertNotIn("cute.gemm", code)
            self.assertNotIn("permute_smem", code)

    def test_addmm_transposed_rhs_fallback(self):
        @helion.kernel
        def addmm_transposed_rhs(
            x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor
        ) -> torch.Tensor:
            m, k = x.size()
            n, k2 = weight.size()
            assert k == k2, f"size mismatch {k} != {k2}"
            out = torch.empty([m, n], dtype=bias.dtype, device=x.device)
            for tile_m, tile_n, tile_k in hl.tile([m, n, k]):
                out[tile_m, tile_n] = torch.addmm(
                    bias[tile_m, tile_n],
                    x[tile_m, tile_k],
                    weight[tile_n, tile_k].T,
                )
            return out

        args = (
            torch.randn([4, 8], device=DEVICE, dtype=torch.float32),
            torch.randn([6, 8], device=DEVICE, dtype=torch.float32),
            torch.randn([4, 6], device=DEVICE, dtype=torch.float32),
        )
        code, output = code_and_output(
            addmm_transposed_rhs,
            args,
            block_sizes=[1, 1, 8],
            num_threads=[1, 1, 8],
        )
        expected = torch.addmm(args[2], args[0], args[1].T)
        torch.testing.assert_close(output, expected, atol=1e-2, rtol=1e-3)
        if _get_backend() == "cute":
            self.assertNotIn("cute.gemm", code)
            self.assertNotIn("permute_smem", code)

    def test_tcgen05_fused_colvec_scale_emits_scalar_read(self):
        """End-to-end: a per-row column-vector scale spelled explicitly as
        ``scale_a.unsqueeze(1).expand(m, n)`` (a full ``(M, N)`` view with
        trailing stride 0) classifies as ``("broadcast", 2)`` and the
        generated cute epilogue reads it as a SCALAR per subtile
        (``aux_loaded = ttr_aux_grouped[(0, 0, 0, subtile)]``) instead of a
        redundant N-wide vector ``.load()`` — matching CUTLASS's
        ``sa = tTR_gSA[(0,0,0,subtile)]``. Numerics are checked on every
        backend; the scalar-read codegen pin is cute-only.
        """
        if _get_backend() != "cute":
            self.skipTest("colvec scalar-read codegen is cute-specific")

        from helion._compiler.cute.mma_support import get_cute_mma_support

        if not get_cute_mma_support().tcgen05_f16bf16:
            self.skipTest("tcgen05 F16/BF16 MMA is not supported on this machine")

        @helion.kernel(backend="cute")
        def cute_matmul_colvec_scale(
            x: torch.Tensor, y: torch.Tensor, scale_a: torch.Tensor
        ) -> torch.Tensor:
            m, k = x.size()
            _, n = y.size()
            out = torch.empty([m, n], dtype=x.dtype, device=x.device)
            for tile_m, tile_n in hl.tile([m, n]):
                acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
                for tile_k in hl.tile(k):
                    acc = torch.addmm(acc, x[tile_m, tile_k], y[tile_k, tile_n])
                # Explicit per-row column-vector broadcast over N.
                out[tile_m, tile_n] = (acc * scale_a[tile_m, tile_n]).to(x.dtype)
            return out

        x = torch.randn(128, 128, dtype=torch.bfloat16, device=DEVICE)
        y = torch.randn(128, 128, dtype=torch.bfloat16, device=DEVICE)
        scale_a_vec = torch.randn(128, dtype=torch.float32, device=DEVICE)
        # ``(M,) -> (M, N)`` with trailing stride 0: the colvec form.
        scale_a = scale_a_vec.unsqueeze(1).expand(128, 128)
        self.assertEqual(scale_a.stride(), (1, 0))

        code, output = code_and_output(
            cute_matmul_colvec_scale,
            (x, y, scale_a),
            block_sizes=[128, 128, 32],
            pid_type="persistent_interleaved",
        )

        # Codegen pin: the colvec aux is read as a scalar (T2R index
        # (0, 0, 0) plus the subtile) with NO trailing ``.load()`` — that
        # is the whole point of the ``("broadcast", 2)`` classification.
        scalar_read = (
            "tcgen05_aux_loaded_0 = tcgen05_tTR_gAux_grouped_0"
            "[0, 0, 0, cutlass.Int32(_tcgen05_subtile)]"
        )
        self.assertIn(scalar_read, code)
        # It must NOT fall back to the N-wide vector load the rowvec /
        # exact forms use.
        self.assertNotIn(
            "tcgen05_aux_loaded_0 = tcgen05_tTR_gAux_grouped_0.load()", code
        )

        # Numerics: the scalar broadcast must compute acc * scale_a[m].
        ref = (x.float() @ y.float()) * scale_a_vec.unsqueeze(1)
        torch.testing.assert_close(output.float(), ref, atol=1.0, rtol=1e-1)

    @skipIfNotTriton("block_ptr is triton-only")
    @patch.object(_compat, "_supports_tensor_descriptor", lambda: False)
    @skipIfTileIR("TileIR does not support block_ptr indexing")
    @skipUnlessBlockPtr("asserts tl.make_block_ptr in the generated code")
    def test_matmul_block_ptr(self):
        args = (
            torch.randn([128, 128], device=DEVICE, dtype=torch.float32),
            torch.randn([128, 128], device=DEVICE, dtype=torch.float32),
        )
        code, output = code_and_output(
            _get_examples_matmul(),
            args,
            block_sizes=[16, 16, 16],
            l2_grouping=4,
            indexing="block_ptr",
        )
        torch.testing.assert_close(output, args[0] @ args[1], atol=1e-1, rtol=1e-2)
        self.assertIn("tl.make_block_ptr", code)

    @skipIfNotTriton("tensor_descriptor is triton-only")
    @skipUnlessTensorDescriptor("TensorDescriptor not supported")
    @skipIfRefEager("to_triton_code is not supported in ref eager mode")
    def test_matmul_tensor_descriptor(self):
        args = (
            torch.randn([128, 128], device=DEVICE, dtype=torch.float32),
            torch.randn([128, 128], device=DEVICE, dtype=torch.float32),
        )
        config = Config(
            block_sizes=[16, 16, 16],
            l2_grouping=4,
            indexing="tensor_descriptor",
        )
        # Note TensorDescriptor doesn't run on older cards
        code = _get_examples_matmul().bind(args).to_triton_code(config)
        self.assertIn("make_tensor_descriptor", code)

    def test_matmul_static_shapes0(self):
        args = (
            torch.randn([128, 128], device=DEVICE, dtype=torch.float32),
            torch.randn([128, 128], device=DEVICE, dtype=torch.float32),
        )
        code, output = code_and_output(
            matmul_static_shapes,
            args,
            block_sizes=[16, 16, 16],
            l2_grouping=4,
            indexing="pointer",
        )
        torch.testing.assert_close(output, args[0] @ args[1], atol=1e-1, rtol=1e-2)

    def test_matmul_static_shapes1(self):
        args = (
            torch.randn([128, 128], device=DEVICE, dtype=torch.float32),
            torch.randn([128, 128], device=DEVICE, dtype=torch.float32),
        )
        code, output = code_and_output(
            matmul_static_shapes,
            args,
            block_sizes=[16, 16, 16],
            num_threads=[16, 16, 1],
            l2_grouping=4,
        )
        torch.testing.assert_close(output, args[0] @ args[1], atol=1e-1, rtol=1e-2)

    def test_matmul_static_shapes2(self):
        args = (
            torch.randn([128, 127], device=DEVICE, dtype=torch.float32),
            torch.randn([127, 128], device=DEVICE, dtype=torch.float32),
        )
        code, output = code_and_output(
            matmul_static_shapes,
            args,
            block_sizes=[16, 16, 16],
            num_threads=[16, 16, 1],
            l2_grouping=4,
        )
        torch.testing.assert_close(output, args[0] @ args[1], atol=1e-1, rtol=1e-2)

    def test_matmul_static_shapes3(self):
        args = (
            torch.randn([127, 128], device=DEVICE, dtype=torch.float32),
            torch.randn([128, 127], device=DEVICE, dtype=torch.float32),
        )
        code, output = code_and_output(
            matmul_static_shapes,
            args,
            block_sizes=[16, 16, 16],
            num_threads=[16, 16, 1],
            l2_grouping=4,
        )
        torch.testing.assert_close(output, args[0] @ args[1], atol=1e-1, rtol=1e-2)

    def test_matmul_packed_int4_block_size_constexpr(self):
        torch.manual_seed(0)
        M = N = K = 32

        @helion.kernel(autotune_effort="none", static_shapes=True)
        def matmul_bf16_packed_int4(
            A: torch.Tensor, B_packed: torch.Tensor, C: torch.Tensor
        ) -> torch.Tensor:
            M0, K0 = A.shape
            _, N0 = B_packed.shape

            block_n = hl.register_block_size(N0)
            block_k = hl.register_block_size(K0)

            for tile_m in hl.tile(M0):
                for tile_n in hl.tile(N0, block_size=block_n):
                    acc = hl.zeros((tile_m, tile_n), dtype=torch.float32)

                    for tile_k in hl.tile(K0, block_size=block_k):
                        tile_k_begin = tile_k.begin
                        b_tile = B_packed[
                            tile_k_begin // 2 : tile_k_begin // 2 + block_k // 2,
                            tile_n,
                        ]
                        shift = hl.full((1,), 4, dtype=torch.int8)
                        b_lo = (b_tile << shift) >> shift
                        b_hi = b_tile >> shift
                        stacked = torch.stack(
                            (b_lo.to(A.dtype), b_hi.to(A.dtype)), dim=2
                        )
                        stacked = stacked.permute(0, 2, 1)
                        b_block = stacked.reshape([block_k, block_n])
                        acc = hl.dot(A[tile_m, tile_k], b_block, acc=acc)

                    C[tile_m, tile_n] = acc

            return C

        A = torch.randn((M, K), dtype=torch.bfloat16, device=DEVICE)
        B_packed = torch.randint(0, 16, (K // 2, N), dtype=torch.int8, device=DEVICE)
        C = torch.zeros((M, N), dtype=torch.float32, device=DEVICE)

        matmul_bf16_packed_int4(A, B_packed, C)
        torch.accelerator.synchronize()

        self.assertTrue(torch.isfinite(C).all())
        self.assertFalse(torch.allclose(C, torch.zeros_like(C)))

    def test_matmul_split_k(self):
        @helion.kernel(dot_precision="ieee")
        def matmul_split_k(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            m, k = x.size()
            k2, n = y.size()
            out = torch.zeros([m, n], dtype=x.dtype, device=x.device)
            for tile_m, tile_n, outer_k in hl.tile([m, n, k]):
                acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
                for inner_k in hl.tile(outer_k.begin, outer_k.end):
                    acc = torch.addmm(acc, x[tile_m, inner_k], y[inner_k, tile_n])
                hl.atomic_add(out, [tile_m, tile_n], acc)
            return out

        x = torch.randn([32, 2000], device=DEVICE, dtype=torch.float32)
        y = torch.randn([2000, 32], device=DEVICE, dtype=torch.float32)
        code, result = code_and_output(
            matmul_split_k,
            (x, y),
            block_sizes=[16, 16, 256, 32],
            indexing="pointer",
        )
        expected = x @ y
        torch.testing.assert_close(result, expected, atol=1e-1, rtol=1e-2)
        if _get_backend() == "cute":
            self.assertIn("cute.arch.atomic_add", code)
        else:
            self.assertIn("tl.atomic_add", code)

    @skipIfRefEager("config_spec is not supported in ref eager mode")
    def test_matmul_config_reuse_with_unit_dim(self):
        torch.manual_seed(0)
        big_args = (
            torch.randn([64, 64], device=DEVICE, dtype=torch.float32),
            torch.randn([64, 64], device=DEVICE, dtype=torch.float32),
        )
        big_bound = matmul_with_addmm.bind(big_args)
        big_spec = big_bound.config_spec
        self.assertEqual(len(big_spec.block_sizes), 3)
        big_config = big_spec.default_config()

        small_args = (
            torch.randn([1, 64], device=DEVICE, dtype=torch.float32),
            torch.randn([64, 64], device=DEVICE, dtype=torch.float32),
        )
        small_bound = matmul_with_addmm.bind(small_args)
        small_spec = small_bound.config_spec
        self.assertEqual(len(small_spec.block_sizes), 3)

        # Previously raised when reusing configs tuned on larger shapes.
        small_bound.set_config(big_config)
        result = small_bound(*small_args)
        expected = small_args[0] @ small_args[1]
        torch.testing.assert_close(result, expected, atol=1e-1, rtol=1e-2)

    def test_matmul_packed_rhs(self):
        @helion.kernel(static_shapes=False)
        def matmul_with_packed_b(
            A: torch.Tensor, B: torch.Tensor, C: torch.Tensor
        ) -> None:
            M, K = A.shape
            _, N = B.shape

            block_size_k = hl.register_block_size(K // 2)

            for tile_m, tile_n in hl.tile([M, N]):
                acc = hl.zeros([tile_m, tile_n], dtype=A.dtype)

                for tile_k in hl.tile(K // 2, block_size=block_size_k):
                    lhs = A[
                        tile_m,
                        tile_k.begin * 2 : tile_k.begin * 2 + tile_k.block_size * 2,
                    ]
                    packed = B[tile_k, tile_n]
                    rhs = torch.stack([packed, packed], dim=1).reshape(
                        tile_k.block_size * 2, tile_n.block_size
                    )
                    acc = torch.addmm(acc, lhs, rhs)

                C[tile_m, tile_n] = acc

        M, K, N = 32, 70, 32
        # The last tile of K reads behind the last row of A, for lanes where packed is
        # 0. An inf or a NaN there would make the row NaN, so a finite row follows.
        A = torch.randn(M + 1, K, device=DEVICE, dtype=torch.float32)[:M]
        B = torch.randn(K // 2, N, device=DEVICE, dtype=torch.float32)
        C = torch.empty(M, N, device=DEVICE, dtype=torch.float32)
        code, _ = code_and_output(matmul_with_packed_b, (A, B, C))
        B_unpacked = torch.stack([B, B], dim=1).reshape(K, N)
        expected = A @ B_unpacked
        torch.testing.assert_close(C, expected, atol=5e-2, rtol=1e-3)

    def test_addmm_under_autocast(self):
        """Test torch.addmm with float32 accumulator under active autocast.

        In mixed-precision training:
        - autocast(bf16) is active from the model's forward pass
        - x is bf16 (autocast output), weights are fp32 (nn.Linear params)
        - x_tile = x.to(weight.dtype) casts to fp32
        - addmm(f32_acc, f32_x_tile, f32_weight) under autocast may
          incorrectly return bf16 during Helion's type propagation,
          because autocast leaks into propagate_types
        """

        @helion.kernel(static_shapes=False, autotune_effort="none")
        def matmul_with_cast(
            x: torch.Tensor,
            weight: torch.Tensor,
        ) -> torch.Tensor:
            m, k = x.size()
            n, k2 = weight.size()
            out = torch.empty([m, n], dtype=x.dtype, device=x.device)
            for tile_m, tile_n in hl.tile([m, n]):
                acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
                for tile_k in hl.tile(k):
                    x_tile = x[tile_m, tile_k].to(weight.dtype)
                    acc = torch.addmm(acc, x_tile, weight[tile_n, tile_k].T)
                out[tile_m, tile_n] = acc.to(x.dtype)
            return out

        # x is bf16 (from autocast), weight is fp32 (nn.Linear parameter)
        x = torch.randn(128, 64, device=DEVICE, dtype=torch.bfloat16)
        weight = torch.randn(32, 64, device=DEVICE, dtype=torch.float32)

        # Call the kernel under autocast, simulating the model's forward pass
        with torch.autocast("cuda", dtype=torch.bfloat16):
            code, result = code_and_output(matmul_with_cast, (x, weight))

        expected = (x.float() @ weight.T).to(x.dtype)
        torch.testing.assert_close(result, expected, atol=1e-1, rtol=1e-2)

    def test_matmul_3d_2d_broadcast(self):
        """torch.matmul broadcasts a 2-D rhs across a 3-D lhs's batch."""

        @helion.kernel(static_shapes=True)
        def bmm_3d_2d(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            bsz, m, _ = a.size()
            n = b.size(1)
            out = torch.empty([bsz, m, n], dtype=torch.float32, device=a.device)
            for tile_b, tile_m, tile_n in hl.tile([bsz, m, n]):
                out[tile_b, tile_m, tile_n] = torch.matmul(
                    a[tile_b, tile_m, :], b[:, tile_n]
                ).to(torch.float32)
            return out

        a = torch.randn(4, 64, 32, device=DEVICE, dtype=torch.bfloat16)
        b = torch.randn(32, 48, device=DEVICE, dtype=torch.bfloat16)
        # batch tile of 2: the 2-D operand is broadcast across a tile, not a row.
        _code, result = code_and_output(bmm_3d_2d, (a, b), block_sizes=[2, 32, 16])
        torch.testing.assert_close(
            result, torch.matmul(a.float(), b.float()), rtol=1e-2, atol=1e-2
        )

    def test_matmul_2d_3d_broadcast(self):
        """torch.matmul broadcasts a 2-D lhs across a 3-D rhs's batch."""

        @helion.kernel(static_shapes=True)
        def bmm_2d_3d(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            m, _ = a.size()
            bsz, _, n = b.size()
            out = torch.empty([bsz, m, n], dtype=torch.float32, device=a.device)
            for tile_b, tile_m, tile_n in hl.tile([bsz, m, n]):
                out[tile_b, tile_m, tile_n] = torch.matmul(
                    a[tile_m, :], b[tile_b, :, tile_n]
                ).to(torch.float32)
            return out

        a = torch.randn(64, 32, device=DEVICE, dtype=torch.bfloat16)
        b = torch.randn(4, 32, 48, device=DEVICE, dtype=torch.bfloat16)
        _code, result = code_and_output(bmm_2d_3d, (a, b), block_sizes=[2, 32, 16])
        torch.testing.assert_close(
            result, torch.matmul(a.float(), b.float()), rtol=1e-2, atol=1e-2
        )

    @onlyBackends(["triton"])
    def test_a_batch_of_matrices_by_a_column(self):
        """Triton 3.9 mixes the results up where a warp holds several matrices."""

        def column(a, b, out):
            for h in hl.tile(a.size(0)):
                out[h, :, :] = torch.bmm(a[h, :, :], b[h, :, :])

        def tiled_columns(a, b, out):
            for h, i, j in hl.tile([a.size(0), a.size(1), b.size(2)]):
                acc = hl.zeros([h, i, j], dtype=torch.float32)
                for k in hl.tile(a.size(2)):
                    acc = hl.dot(a[h, i, k], b[h, k, j], acc=acc)
                out[h, i, j] = acc

        def product_of_rows(a, b, out):
            for h, i in hl.tile([a.size(0), a.size(1)]):
                rows = a[h, i, :]
                out[h, i, 0] = torch.einsum("abk,abk->ab", rows, rows)

        def squares(a, b):
            return (a * a).sum(-1, keepdim=True)

        for kernel, dtype, n, blocks, eager in (
            (column, torch.float32, 1, [16], torch.bmm),
            (column, torch.float64, 1, [16], torch.bmm),
            (tiled_columns, torch.float32, 3, [16, 16, 1, 16], torch.bmm),
            (tiled_columns, HALF_DTYPE, 3, [16, 16, 1, 16], torch.bmm),
            (product_of_rows, torch.float32, 1, [16, 1], squares),
            (product_of_rows, torch.float64, 1, [16, 1], squares),
        ):
            if is_xpu() and (kernel, dtype) == (product_of_rows, torch.float32):
                # (Intel's compiler fails on it: "PassManager::run failed".)
                continue
            with self.subTest(kernel=kernel.__name__, dtype=dtype):
                a = torch.randint(-3, 4, (16, 16, 32), device=DEVICE).to(dtype)
                b = torch.randint(-3, 4, (16, 32, n), device=DEVICE).to(dtype)
                out = torch.full((16, 16, n), -1.0, device=DEVICE, dtype=dtype)
                bound = helion.kernel(static_shapes=True)(kernel)
                output_only(bound, (a, b, out), block_sizes=blocks)
                self.assertTrue(torch.equal(out, eager(a, b)))

    @skipIfXPU("min_dot_size pads the rows, one in a flattened tile, by the block size")
    @onlyBackends(["triton"])
    def test_a_column_in_a_flattened_tile(self):
        """Its batch and its rows both have 16 elements in the code, for blocks of 2
        and 8."""

        def rows_by_a_column(a, b, zeros, out):
            for i in hl.tile(zeros.size(0)):
                zeros[i] = 0
            for h, i in hl.tile([a.size(0), a.size(1)]):
                out[h, i, :] = torch.matmul(a[h, i, :], b[:, :])

        a = torch.randint(-3, 4, (32, 16, 32), device=DEVICE).float()
        b = torch.randint(-3, 4, (32, 1), device=DEVICE).float()
        zeros = torch.ones(32, device=DEVICE)
        out = torch.full((32, 16, 32), -1.0, device=DEVICE)
        output_only(
            helion.kernel(static_shapes=True)(rows_by_a_column),
            (a, b, zeros, out),
            block_sizes=[1, 2, 8],
            flatten_loops=[True],
            num_warps=4,
        )
        self.assertTrue(torch.equal(out, (a @ b).expand(32, 16, 32)))

    @skipIfXPU("a size that only a launch knows is not padded to min_dot_size")
    @onlyBackends(["triton"])
    def test_a_column_that_only_a_launch_knows(self):
        """One code serves all sizes, with one column and with several."""

        def columns_of_a_slice(a, b, out):
            for i in hl.tile(a.size(1)):
                product = torch.baddbmm(out[:, i, :], a[:, i, :], b[:, :, :])
                out[:, i, :] = product

        def columns_of_a_fixed_tile(a, b, out):
            for h, i, j in hl.tile(
                [a.size(0), a.size(1), b.size(2)],
                block_size=[None, None, (b.size(2) + 3) // 4],
            ):
                out[h, i, j] = torch.baddbmm(out[h, i, j], a[h, i, :], b[h, :, j])

        one = [(16, 32, 1), (16, 64, 1), (4, 32, 1)]
        for fn, blocks, sizes in (
            (columns_of_a_slice, [16], [(4, 32, 3), *one, (16, 32, 8)]),
            # (A tile of one element in the first call would fix the size of the grid.)
            (columns_of_a_fixed_tile, [16, 16], [(16, 32, 8), *one, (4, 32, 3)]),
        ):
            config = helion.Config(block_sizes=blocks, num_warps=4)
            kernel = helion.kernel(static_shapes=False, config=config)(fn)
            for size in sizes:
                with self.subTest(kernel=fn.__name__, size=size):
                    h, k, n = size
                    a = torch.randint(-3, 4, (h, 16, k), device=DEVICE).float()
                    b = torch.randint(-3, 4, (h, k, n), device=DEVICE).float()
                    out = torch.ones(h, 16, n, device=DEVICE)
                    kernel(a, b, out)
                    self.assertTrue(torch.equal(out, 1 + a @ b))
                    if fn is columns_of_a_slice and not in_ref_eager_mode():
                        self.assertEqual(len(kernel._bound_kernels), 1)

    @skipIfNotTriton("FP64 tl.dot accumulation is checked on Triton")
    def test_addmm_float64_accumulator(self):
        """torch.addmm with float64 inputs and accumulator preserves FP64 precision."""
        if not device_supports_fp64(torch.device(DEVICE)):
            self.skipTest("Device does not support float64")

        @helion.kernel(static_shapes=True, config=Config(block_sizes=[16, 16, 16]))
        def addmm_fp64(
            a: torch.Tensor, b: torch.Tensor, c: torch.Tensor
        ) -> torch.Tensor:
            m, k = a.shape
            _, n = b.shape
            out = torch.empty([m, n], dtype=a.dtype, device=a.device)
            for tile_m, tile_n in hl.tile([m, n]):
                acc = c[tile_m, tile_n]
                for tile_k in hl.tile(k):
                    acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
                out[tile_m, tile_n] = acc
            return out

        torch.manual_seed(0)
        a = torch.randn(32, 64, device=DEVICE, dtype=torch.float64)
        b = torch.randn(64, 32, device=DEVICE, dtype=torch.float64)
        # Non-zero accumulator whose magnitude exceeds FP32 ULP resolution.
        c = (
            torch.full((32, 32), float(2**30), device=DEVICE, dtype=torch.float64)
            + torch.randn(32, 32, device=DEVICE, dtype=torch.float64) * 1e-3
        )
        code, result = code_and_output(addmm_fp64, (a, b, c))
        expected = torch.addmm(c, a, b)
        torch.testing.assert_close(result, expected, atol=1e-9, rtol=1e-11)
        if not in_ref_eager_mode():
            self.assertIn("out_dtype=tl.float64", code)
            self.assertIn("acc=", code)

    def test_addmm_bfloat16_accumulator(self):
        """torch.addmm with bfloat16 operands and accumulator widens acc to fp32."""

        @helion.kernel(static_shapes=True, config=Config(block_sizes=[16, 16, 16]))
        def addmm_bf16(
            a: torch.Tensor, b: torch.Tensor, c: torch.Tensor
        ) -> torch.Tensor:
            m, k = a.shape
            _, n = b.shape
            out = torch.empty([m, n], dtype=a.dtype, device=a.device)
            for tile_m, tile_n in hl.tile([m, n]):
                acc = c[tile_m, tile_n]
                for tile_k in hl.tile(k):
                    acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
                out[tile_m, tile_n] = acc
            return out

        torch.manual_seed(0)
        a = torch.randn(32, 64, device=DEVICE, dtype=torch.bfloat16)
        b = torch.randn(64, 32, device=DEVICE, dtype=torch.bfloat16)
        c = torch.randn(32, 32, device=DEVICE, dtype=torch.bfloat16)
        code, result = code_and_output(addmm_bf16, (a, b, c))
        expected = torch.addmm(c, a, b)
        torch.testing.assert_close(result, expected, atol=2e-1, rtol=5e-2)
        if _get_backend() in ("triton", "tileir") and not in_ref_eager_mode():
            self.assertIn("out_dtype=tl.float32", code)
            self.assertIn("acc=tl.cast(", code)
            self.assertIn("tl.cast(tl.dot(", code)

    @skipIfNotTriton("Padding codegen path is Triton-specific")
    def test_addmm_bfloat16_accumulator_padded(self):
        """Widening fused bfloat16 acc runs before min-dot-size padding."""

        @helion.kernel(static_shapes=True, config=Config(block_sizes=[16]))
        def addmm_bf16_padded(
            a: torch.Tensor, b: torch.Tensor, c: torch.Tensor
        ) -> torch.Tensor:
            m, k = a.shape
            _, n = b.shape
            out = torch.empty([m, n], dtype=a.dtype, device=a.device)
            for _ in hl.tile(1, block_size=1):
                acc = c[:, :]
                for tile_k in hl.tile(k):
                    acc = torch.addmm(acc, a[:, tile_k], b[tile_k, :])
                out[:, :] = acc
            return out

        torch.manual_seed(0)
        a = torch.randn(4, 48, device=DEVICE, dtype=torch.bfloat16)
        b = torch.randn(48, 16, device=DEVICE, dtype=torch.bfloat16)
        c = torch.randn(4, 16, device=DEVICE, dtype=torch.bfloat16)
        with patch.object(matmul_utils, "min_dot_size", return_value=(16, 16, 16)):
            code, result = code_and_output(addmm_bf16_padded, (a, b, c))
        expected = torch.addmm(c, a, b)
        torch.testing.assert_close(result, expected, atol=2e-1, rtol=5e-2)
        if not in_ref_eager_mode():
            self.assertIn("out_dtype=tl.float32", code)
            self.assertIn("tl.join(", code)

    @skipIfXPU("Split-K barrier not supported on XPU backend")
    def test_split_k_barrier_bfloat16(self):
        """Smoke check split_k_barrier with bfloat16 operands and accumulator."""
        split_k_matmul = import_path(examples_dir / "split_k_barrier.py").split_k_matmul
        torch.manual_seed(0)
        a = torch.randn(64, 512, device=DEVICE, dtype=torch.bfloat16)
        b = torch.randn(512, 64, device=DEVICE, dtype=torch.bfloat16)
        _code, result = code_and_output(
            split_k_matmul,
            (a, b),
            block_sizes=[16, 8, 16, 16, 16],
            pid_type="persistent_blocked",
            split_k=64,
        )
        expected = torch.matmul(a, b)
        torch.testing.assert_close(result, expected, atol=1.0, rtol=5e-2)


if __name__ == "__main__":
    unittest.main()
