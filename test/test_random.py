from __future__ import annotations

import importlib
import unittest

import pytest
import torch

import helion
from helion._compiler.rng_utils import philox_rand4x_ref
from helion._compiler.rng_utils import philox_rand_ref
from helion._compiler.rng_utils import philox_randint_ref
from helion._testing import DEVICE
from helion._testing import RefEagerTestBase
from helion._testing import TestCase
from helion._testing import code_and_output
from helion._testing import in_ref_eager_mode
from helion._testing import onlyBackends
from helion._testing import output_only
from helion._testing import skipIfMTIA
from helion._testing import skipIfRefEager
import helion.language as hl
from helion.runtime.config import Config
from helion.runtime.ref_mode import is_ref_mode_enabled
from helion.runtime.settings import _get_backend

try:
    triton = importlib.import_module("triton")
    tl = importlib.import_module("triton.language")
except ModuleNotFoundError:
    triton = None
    tl = None


def _assert_uses_philox(testcase: TestCase, code: str) -> None:
    if in_ref_eager_mode():
        return
    if "tl.randint4x(" in code:
        # Triton's own Philox4x32-10 (``TritonBackend.lowers_philox_words``).
        return
    testcase.assertTrue(
        ("3528531795" in code and "3449720151" in code)
        or ("36183" in code and "52638" in code and "8019" in code and "53841" in code)
        or ("0xD2511F53" in code and "0xCD9E8D57" in code),
        "Philox round constants not found in generated code",
    )
    testcase.assertTrue(
        ("2654435769" in code or "-1640531527" in code or "0x9E3779B9" in code)
        and ("3144134277" in code or "-1150833019" in code or "0xBB67AE85" in code),
        "Philox key schedule constants not found in generated code",
    )


def _assert_bitwise_equal_float(
    testcase: TestCase, actual: torch.Tensor, expected: torch.Tensor
) -> None:
    testcase.assertTrue(
        torch.equal(
            actual.detach().cpu().view(torch.int32),
            expected.detach().cpu().view(torch.int32),
        )
    )


def _rng_2d_block_sizes() -> list[int]:
    # RNG offsets are block-size independent; small blocks compile much faster
    if _get_backend() == "cute":
        return [32, 32]
    return [16, 16]


def _rng_3d_block_sizes() -> list[int]:
    if _get_backend() == "cute":
        return [4, 8, 32]
    return [4, 8, 16]


def _rng_determinism_block_sizes() -> list[list[int]]:
    # Two variants are enough to prove block-size invariance; each one costs
    # a full kernel compile.
    return [[8, 8], [32, 32]]


def _compile_once(
    fn: helion.Kernel,
    args: tuple[object, ...],
    **kwargs: object,
) -> tuple[str, object]:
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
    code = bound.to_triton_code(config)
    compiled = bound.compile_config(config)
    return code, compiled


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


def _helper_seeded_rand(tile_m, tile_n, seed: int) -> torch.Tensor:
    return hl.rand([tile_m, tile_n], seed=seed)


def _helper_seeded_randint(tile_m, tile_n, seed: int) -> torch.Tensor:
    return hl.randint([tile_m, tile_n], low=-5, high=17, seed=seed)


if triton is not None and tl is not None:

    @triton.jit
    def _triton_rand_from_offsets(
        seed, offsets_ptr, out_ptr, n_elements, BLOCK: tl.constexpr
    ):
        idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = idx < n_elements
        offsets = tl.load(offsets_ptr + idx, mask=mask, other=0)
        values = tl.rand(seed, offsets)
        tl.store(out_ptr + idx, values, mask=mask)

    @triton.jit
    def _triton_rand4x_from_offsets(
        seed,
        offsets_ptr,
        out0_ptr,
        out1_ptr,
        out2_ptr,
        out3_ptr,
        n_elements,
        BLOCK: tl.constexpr,
    ):
        idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = idx < n_elements
        offsets = tl.load(offsets_ptr + idx, mask=mask, other=0)
        r0, r1, r2, r3 = tl.rand4x(seed, offsets)
        tl.store(out0_ptr + idx, r0, mask=mask)
        tl.store(out1_ptr + idx, r1, mask=mask)
        tl.store(out2_ptr + idx, r2, mask=mask)
        tl.store(out3_ptr + idx, r3, mask=mask)

    @triton.jit
    def _triton_randint_from_offsets(
        seed,
        offsets_ptr,
        out_ptr,
        low,
        high,
        n_elements,
        BLOCK: tl.constexpr,
    ):
        idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = idx < n_elements
        offsets = tl.load(offsets_ptr + idx, mask=mask, other=0)
        values = low + tl.abs(tl.randint(seed, offsets).to(tl.int32)) % (high - low)
        tl.store(out_ptr + idx, values, mask=mask)

    def _triton_rand_reference(seed: int, offsets: torch.Tensor) -> torch.Tensor:
        out = torch.empty(offsets.numel(), device=offsets.device, dtype=torch.float32)
        _triton_rand_from_offsets[(triton.cdiv(offsets.numel(), 256),)](
            seed,
            offsets,
            out,
            offsets.numel(),
            BLOCK=256,
        )
        return out

    def _triton_rand4x_reference(
        seed: int, offsets: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        n = offsets.numel()
        out0 = torch.empty(n, device=offsets.device, dtype=torch.float32)
        out1 = torch.empty(n, device=offsets.device, dtype=torch.float32)
        out2 = torch.empty(n, device=offsets.device, dtype=torch.float32)
        out3 = torch.empty(n, device=offsets.device, dtype=torch.float32)
        _triton_rand4x_from_offsets[(triton.cdiv(n, 256),)](
            seed,
            offsets,
            out0,
            out1,
            out2,
            out3,
            n,
            BLOCK=256,
        )
        return out0, out1, out2, out3

    def _triton_randint_reference(
        seed: int,
        offsets: torch.Tensor,
        low: int,
        high: int,
    ) -> torch.Tensor:
        out = torch.empty(offsets.numel(), device=offsets.device, dtype=torch.int32)
        _triton_randint_from_offsets[(triton.cdiv(offsets.numel(), 256),)](
            seed,
            offsets,
            out,
            low,
            high,
            offsets.numel(),
            BLOCK=256,
        )
        return out

else:

    def _triton_rand_reference(seed: int, offsets: torch.Tensor) -> torch.Tensor:
        raise unittest.SkipTest("requires Triton")

    def _triton_rand4x_reference(
        seed: int, offsets: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        raise unittest.SkipTest("requires Triton")

    def _triton_randint_reference(
        seed: int,
        offsets: torch.Tensor,
        low: int,
        high: int,
    ) -> torch.Tensor:
        raise unittest.SkipTest("requires Triton")


def _hl_rand_outer_loop_expected(
    shape: tuple[int, int],
    block_sizes: tuple[int, int],
    seed: int,
) -> torch.Tensor:
    m, n = shape
    block_m, block_n = block_sizes
    expected = torch.empty(shape, device=DEVICE, dtype=torch.float32)
    for m_begin in range(0, m, block_m):
        tile_m = min(block_m, m - m_begin)
        row_offsets = torch.arange(
            m_begin, m_begin + tile_m, device=DEVICE, dtype=torch.int64
        )
        values = _triton_rand_reference(seed, row_offsets).reshape(tile_m, 1)
        for n_begin in range(0, n, block_n):
            tile_n = min(block_n, n - n_begin)
            expected[m_begin : m_begin + tile_m, n_begin : n_begin + tile_n] = values
    return expected


def _hl_randint_outer_loop_expected(
    shape: tuple[int, int],
    block_sizes: tuple[int, int],
    seed: int,
    low: int,
    high: int,
) -> torch.Tensor:
    m, n = shape
    block_m, block_n = block_sizes
    expected = torch.empty(shape, device=DEVICE, dtype=torch.int32)
    for m_begin in range(0, m, block_m):
        tile_m = min(block_m, m - m_begin)
        row_offsets = torch.arange(
            m_begin, m_begin + tile_m, device=DEVICE, dtype=torch.int64
        )
        values = _triton_randint_reference(
            seed,
            row_offsets,
            low,
            high,
        ).reshape(tile_m, 1)
        for n_begin in range(0, n, block_n):
            tile_n = min(block_n, n - n_begin)
            expected[m_begin : m_begin + tile_m, n_begin : n_begin + tile_n] = values
    return expected


@onlyBackends(["triton", "pallas", "cute"])
class TestRandom(RefEagerTestBase, TestCase):
    def test_hl_rand_randint_1d(self):
        """Test hl.rand and hl.randint with 1D output using a single kernel."""

        @helion.kernel(static_shapes=False, autotune_effort="none")
        def rng_kernel_1d(
            x: torch.Tensor, seed: int
        ) -> tuple[torch.Tensor, torch.Tensor]:
            out_f = torch.zeros_like(x)
            out_i = torch.zeros(x.shape, dtype=torch.int32, device=x.device)
            (m,) = x.shape
            for tile_m in hl.tile(m):
                out_f[tile_m] = hl.rand([tile_m], seed=seed)
                out_i[tile_m] = hl.randint([tile_m], low=-50, high=50, seed=seed)
            return out_f, out_i

        x = torch.ones(1024, device=DEVICE)
        code, (out_f, out_i) = code_and_output(
            rng_kernel_1d, (x, 42), block_sizes=[256]
        )
        out_f2, out_i2 = output_only(rng_kernel_1d, (x, 1337), block_sizes=[256])

        # Different seeds should produce different outputs
        self.assertFalse(
            torch.allclose(out_f, out_f2),
            "Different seeds should produce different outputs",
        )
        self.assertFalse(
            torch.allclose(out_i.float(), out_i2.float()),
            "Different seeds should produce different outputs",
        )

        # Same seed should produce identical outputs
        out_f3, out_i3 = output_only(rng_kernel_1d, (x, 42), block_sizes=[256])
        torch.testing.assert_close(
            out_f, out_f3, msg="Same seed should produce identical outputs"
        )
        torch.testing.assert_close(
            out_i, out_i3, msg="Same seed should produce identical outputs"
        )
        _assert_uses_philox(self, code)

        # Check that all values are in the expected ranges
        self.assertTrue(torch.all(out_f >= 0.0), "All values should be >= 0")
        self.assertTrue(torch.all(out_f < 1.0), "All values should be < 1")
        self.assertTrue(torch.all(out_i >= -50), "All values should be >= -50")
        self.assertTrue(torch.all(out_i < 50), "All values should be < 50")
        self.assertEqual(out_i.dtype, torch.int32, "Output dtype should be int32")

        # Check that we have both negative and positive values (statistically very likely)
        self.assertTrue(torch.any(out_i < 0), "Should have some negative values")
        self.assertTrue(torch.any(out_i >= 0), "Should have some non-negative values")

    def test_hl_rand_randint_2d(self):
        """Test hl.rand and hl.randint with 2D output using a single kernel."""

        @helion.kernel(static_shapes=False, autotune_effort="none")
        def rng_kernel_2d(
            x: torch.Tensor, seed: int
        ) -> tuple[torch.Tensor, torch.Tensor]:
            out_f = torch.zeros_like(x)
            out_i = torch.zeros(x.shape, dtype=torch.int32, device=x.device)
            m, n = x.shape
            for tile_m, tile_n in hl.tile([m, n]):
                out_f[tile_m, tile_n] = hl.rand([tile_m, tile_n], seed=seed)
                out_i[tile_m, tile_n] = hl.randint(
                    [tile_m, tile_n], low=10, high=50, seed=seed
                )
            return out_f, out_i

        # 256x256 keeps 65536 samples for the quantile checks below
        x = torch.ones(256, 256, device=DEVICE)
        block_sizes = _rng_2d_block_sizes()
        code, (out_f, out_i) = code_and_output(
            rng_kernel_2d, (x, 42), block_sizes=block_sizes
        )
        out_f2, _out_i2 = output_only(rng_kernel_2d, (x, 1337), block_sizes=block_sizes)

        self.assertFalse(
            torch.allclose(out_f, out_f2),
            "Different seeds should produce different outputs",
        )

        out_f3, out_i3 = output_only(rng_kernel_2d, (x, 42), block_sizes=block_sizes)
        torch.testing.assert_close(
            out_f, out_f3, msg="Same seed should produce identical outputs"
        )
        torch.testing.assert_close(
            out_i, out_i3, msg="Same seed should be deterministic"
        )
        _assert_uses_philox(self, code)

        self.assertTrue(torch.all(out_f >= 0.0), "All values should be >= 0")
        self.assertTrue(torch.all(out_f < 1.0), "All values should be < 1")
        self.assertTrue(torch.all(out_i >= 10), "All values should be >= 10")
        self.assertTrue(torch.all(out_i < 50), "All values should be < 50")

        # Uniqueness and quantile checks on the uniform output
        sorted_values = torch.sort(out_f.flatten()).values.cpu()

        unique_values = torch.unique(sorted_values)
        total_values = out_f.numel()
        uniqueness_ratio = len(unique_values) / total_values

        self.assertGreater(
            uniqueness_ratio,
            0.99,
            f"Expected >99% unique values, got {uniqueness_ratio:.4f}",
        )

        n_quartile = total_values // 4
        q1_val = sorted_values[n_quartile].item()
        q2_val = sorted_values[2 * n_quartile].item()
        q3_val = sorted_values[3 * n_quartile].item()

        self.assertTrue(
            0.2 < q1_val < 0.3, f"First quartile {q1_val:.3f} should be around 0.25"
        )
        self.assertTrue(
            0.45 < q2_val < 0.55, f"Median {q2_val:.3f} should be around 0.5"
        )
        self.assertTrue(
            0.7 < q3_val < 0.8, f"Third quartile {q3_val:.3f} should be around 0.75"
        )

    @skipIfRefEager("compile_config is not supported in ref eager mode")
    def test_hl_rand_3d(self):
        @helion.kernel(static_shapes=False, autotune_effort="none")
        def rand_kernel_tiled_3d(x: torch.Tensor, seed: int) -> torch.Tensor:
            output = torch.zeros_like(x)
            b, m, n = x.shape
            for tile_b, tile_m, tile_n in hl.tile([b, m, n]):
                output[tile_b, tile_m, tile_n] = hl.rand(
                    [tile_b, tile_m, tile_n], seed=seed
                )
            return output

        x_small = torch.ones(16, 32, 64, device=DEVICE)
        block_sizes = _rng_3d_block_sizes()
        code3, compiled = _compile_once(
            rand_kernel_tiled_3d, (x_small, 42), block_sizes=block_sizes
        )
        output = compiled(x_small, 42)
        output2 = compiled(x_small, 1337)

        self.assertFalse(
            torch.allclose(output, output2),
            "Different seeds should produce different outputs",
        )

        output3 = compiled(x_small, 42)
        self.assertTrue(
            torch.allclose(output, output3),
            "Same seed should produce identical outputs",
        )
        _assert_uses_philox(self, code3)

        self.assertTrue(torch.all(output >= 0.0), "All values should be >= 0")
        self.assertTrue(torch.all(output < 1.0), "All values should be < 1")

        # Check distribution properties
        mean_val = output.mean().item()
        self.assertTrue(
            0.4 < mean_val < 0.6,
            f"Mean {mean_val:.3f} should be around 0.5 for uniform distribution",
        )

    @skipIfRefEager("compile_config is not supported in ref eager mode")
    def test_hl_rand_block_size_determinism(self):
        @helion.kernel(static_shapes=False, autotune_effort="none")
        def rand_kernel_2d(x: torch.Tensor, seed: int) -> torch.Tensor:
            output = torch.zeros_like(x)
            m, n = x.shape
            for tile_m, tile_n in hl.tile([m, n]):
                output[tile_m, tile_n] = hl.rand([tile_m, tile_n], seed=seed)
            return output

        x = torch.ones(64, 128, device=DEVICE)
        seed = 42

        block_sizes = _rng_determinism_block_sizes()
        compiled_kernels = [
            _compile_only(rand_kernel_2d, (x, seed), block_sizes=bs)
            for bs in block_sizes
        ]
        outputs = [compiled(x, seed) for compiled in compiled_kernels]

        for block_sizes_variant, output in zip(
            block_sizes[1:], outputs[1:], strict=True
        ):
            torch.testing.assert_close(
                outputs[0],
                output,
                msg=(
                    "rand should be deterministic across different block sizes "
                    f"({block_sizes[0]} vs {block_sizes_variant})"
                ),
            )

        self.assertTrue(torch.all(outputs[0] >= 0.0))
        self.assertTrue(torch.all(outputs[0] < 1.0))

    # The TileIR B200 job loses its xdist worker in this test with no
    # traceback, as in test_hl_rand_rolled_reductions below; the same test
    # takes ~5s on Triton.
    def test_hl_rand_non_tiled_dimensions(self):
        @helion.kernel(static_shapes=False)
        def rand_kernel_partial_tile(x: torch.Tensor, seed: int) -> torch.Tensor:
            output = torch.zeros_like(x)
            m, n, k = x.shape
            k = hl.specialize(k)
            for tile_m, tile_n in hl.tile([m, n]):
                output[tile_m, tile_n, :] = hl.rand([tile_m, tile_n, k], seed=seed)
            return output

        x = torch.ones(64, 64, 8, device=DEVICE)
        seed = 1337

        _, output = code_and_output(
            rand_kernel_partial_tile, (x, seed), block_sizes=[8, 8]
        )

        self.assertTrue(torch.all(output >= 0.0))
        self.assertTrue(torch.all(output < 1.0))

        code2, output2 = code_and_output(
            rand_kernel_partial_tile, (x, seed), block_sizes=[8, 8]
        )
        torch.testing.assert_close(output, output2, msg="it should deterministic")

    @skipIfMTIA("Skip on MTIA due to unaligned address crash")
    def test_hl_rand_mixed_argument_order(self):
        @helion.kernel(static_shapes=False)
        def rand_kernel_normal_order(x: torch.Tensor, seed: int) -> torch.Tensor:
            output = torch.zeros_like(x)
            m, n, k = x.shape
            for tile_m, tile_n, tile_k in hl.tile([m, n, k]):
                output[tile_m, tile_n, tile_k] = hl.rand(
                    [tile_m, tile_n, tile_k], seed=seed
                )
            return output

        @helion.kernel(static_shapes=False)
        def rand_kernel_mixed_order(x: torch.Tensor, seed: int) -> torch.Tensor:
            output = torch.zeros_like(x)
            m, n, k = x.shape
            for tile_k, tile_m, tile_n in hl.tile([k, m, n]):
                output[tile_m, tile_n, tile_k] = hl.rand(
                    [tile_m, tile_n, tile_k], seed=seed
                )
            return output

        x = torch.ones(16, 32, 8, device=DEVICE)
        seed = 1337
        block_sizes = [4, 8, 8]

        output1 = _compile_only(
            rand_kernel_normal_order, (x, seed), block_sizes=block_sizes
        )(x, seed)
        output2 = _compile_only(
            rand_kernel_mixed_order, (x, seed), block_sizes=block_sizes
        )(x, seed)

        torch.testing.assert_close(
            output1,
            output2,
            msg="Mixed tile argument order should produce identical results",
        )

    # The TileIR B200 job (eight xdist workers) has lost its worker in this test
    # with no traceback, the signature of pytest-timeout's thread method killing
    # a test past 60s; the two cold TileIR compiles here are the likely cause.
    @pytest.mark.timeout(300)
    def test_hl_rand_rolled_reductions(self):
        @helion.kernel(static_shapes=False)
        def rand_kernel_with_reduction(x: torch.Tensor, seed: int) -> torch.Tensor:
            m, n = x.shape
            output = torch.zeros([m], device=x.device)
            for tile_m in hl.tile(m):
                tile_values = x[tile_m, :]
                rand_values = hl.rand([tile_m], seed=seed)
                mean_val = tile_values.mean(-1)
                output[tile_m] = rand_values * mean_val
            return output

        x = torch.ones(64, 128, device=DEVICE)
        seed = 42

        code1, output_persistent = code_and_output(
            rand_kernel_with_reduction,
            (x, seed),
            block_sizes=[32],
            reduction_loops=[None],
        )
        code2, output_rolled = code_and_output(
            rand_kernel_with_reduction,
            (x, seed),
            block_sizes=[32],
            reduction_loops=[64],
        )

        torch.testing.assert_close(
            output_persistent,
            output_rolled,
            msg="Persistent and rolled reductions should produce identical results",
        )

    @skipIfRefEager("compile_config is not supported in ref eager mode")
    @skipIfMTIA("MTIA tl.rand bit patterns differ from Helion Philox lowering")
    def test_hl_rand_offsets_independence(self):
        """Two hl.rand calls with different offset expressions are different but deterministic."""

        @helion.kernel(
            static_shapes=False, autotune_effort="none", cute_rng_stream="word0"
        )
        def rand_two_streams_kernel(
            x: torch.Tensor, seed: int
        ) -> tuple[torch.Tensor, torch.Tensor]:
            out_a = torch.zeros_like(x)
            out_b = torch.zeros_like(x)
            (m,) = x.shape
            for tile_m in hl.tile(m):
                idx = hl.tile_index(tile_m).to(torch.int64)
                out_a[tile_m] = hl.rand([], seed=seed, offsets=idx * 3)
                out_b[tile_m] = hl.rand([], seed=seed, offsets=idx * 3 + 1)
            return out_a, out_b

        @helion.kernel(
            static_shapes=False,
            autotune_effort="none",
            ref_mode=helion.RefMode.EAGER,
            cute_rng_stream="word0",
        )
        def rand_two_streams_kernel_ref(
            x: torch.Tensor, seed: int
        ) -> tuple[torch.Tensor, torch.Tensor]:
            out_a = torch.zeros_like(x)
            out_b = torch.zeros_like(x)
            (m,) = x.shape
            for tile_m in hl.tile(m):
                idx = hl.tile_index(tile_m).to(torch.int64)
                out_a[tile_m] = hl.rand([], seed=seed, offsets=idx * 3)
                out_b[tile_m] = hl.rand([], seed=seed, offsets=idx * 3 + 1)
            return out_a, out_b

        x = torch.empty(128, device=DEVICE, dtype=torch.float32)
        seed = 4242
        code, compiled = _compile_once(
            rand_two_streams_kernel, (x, seed), block_sizes=[32]
        )
        a, b = compiled(x, seed)
        self.assertFalse(
            torch.allclose(a, b),
            "Different offset expressions should produce different outputs",
        )
        a2, b2 = compiled(x, seed)
        _assert_bitwise_equal_float(self, a, a2)
        _assert_bitwise_equal_float(self, b, b2)

        ref_offsets_a = torch.arange(x.numel(), device=DEVICE, dtype=torch.int64) * 3
        ref_offsets_b = ref_offsets_a + 1
        rand_reference = (
            philox_rand_ref if x.device.type == "cpu" else _triton_rand_reference
        )
        expected_a = rand_reference(seed, ref_offsets_a).reshape_as(x)
        expected_b = rand_reference(seed, ref_offsets_b).reshape_as(x)
        _assert_bitwise_equal_float(self, a, expected_a)
        _assert_bitwise_equal_float(self, b, expected_b)
        _assert_uses_philox(self, code)

        # Ref eager mode should match the compiled kernel bit-for-bit
        ref_a, ref_b = rand_two_streams_kernel_ref(x, seed)
        _assert_bitwise_equal_float(self, a, ref_a)
        _assert_bitwise_equal_float(self, b, ref_b)

    @skipIfRefEager("compile_config is not supported in ref eager mode")
    @skipIfMTIA("MTIA tl.rand4x bit patterns differ from Helion Philox lowering")
    def test_hl_rand4x_dropout_pattern(self):
        """Generate three sibling dropout masks per element with a single rand4x call."""

        @helion.kernel(static_shapes=False, autotune_effort="none")
        def triple_dropout_kernel(x: torch.Tensor, seed: int) -> torch.Tensor:
            m = x.size(0)
            output = torch.zeros((3, m), device=x.device, dtype=x.dtype)
            for tile_m in hl.tile(m):
                idx = hl.tile_index(tile_m).to(torch.int64)
                r0, r1, r2, _ = hl.rand4x(seed, idx)
                output[0, tile_m] = (r0 > 0.1).to(x.dtype) * x[tile_m]
                output[1, tile_m] = (r1 > 0.2).to(x.dtype) * x[tile_m]
                output[2, tile_m] = (r2 > 0.3).to(x.dtype) * x[tile_m]
            return output

        x = torch.ones(256, device=DEVICE, dtype=torch.float32)
        seed = 9999
        code, compiled = _compile_once(
            triple_dropout_kernel, (x, seed), block_sizes=[64]
        )
        out = compiled(x, seed)

        ref_offsets = torch.arange(x.numel(), device=DEVICE, dtype=torch.int64)
        rand4x_reference = (
            philox_rand4x_ref if x.device.type == "cpu" else _triton_rand4x_reference
        )
        r0, r1, r2, _ = rand4x_reference(seed, ref_offsets)
        expected_0 = ((r0 > 0.1).to(x.dtype) * x).reshape(x.shape)
        expected_1 = ((r1 > 0.2).to(x.dtype) * x).reshape(x.shape)
        expected_2 = ((r2 > 0.3).to(x.dtype) * x).reshape(x.shape)
        _assert_bitwise_equal_float(self, out[0], expected_0)
        _assert_bitwise_equal_float(self, out[1], expected_1)
        _assert_bitwise_equal_float(self, out[2], expected_2)
        _assert_uses_philox(self, code)

    def test_hl_rand_randint_static_shapes(self):
        """Test hl.rand and hl.randint with static_shapes=True (default)."""

        @helion.kernel(static_shapes=True)
        def rng_kernel_static(
            x: torch.Tensor, seed: int
        ) -> tuple[torch.Tensor, torch.Tensor]:
            out_f = torch.zeros_like(x)
            out_i = torch.zeros(x.shape, dtype=torch.int32, device=x.device)
            (m,) = x.shape
            for tile_m in hl.tile(m):
                out_f[tile_m] = hl.rand([tile_m], seed=seed)
                out_i[tile_m] = hl.randint([tile_m], low=0, high=100, seed=seed)
            return out_f, out_i

        x = torch.ones(256, device=DEVICE)
        _, (out_f, out_i) = code_and_output(
            rng_kernel_static, (x, 1337), block_sizes=[256]
        )
        out_f2, out_i2 = output_only(rng_kernel_static, (x, 1337), block_sizes=[256])
        torch.testing.assert_close(
            out_f, out_f2, msg="Same seed should produce identical outputs"
        )
        torch.testing.assert_close(
            out_i, out_i2, msg="Same seed should produce identical outputs"
        )

    @skipIfMTIA(
        "MTIA requires all tensor inputs to be aligned and/or padded according to the MTIA HW requirements"
    )
    def test_hl_rand_randint_specialize(self):
        @helion.kernel()
        def fn(out_f: torch.Tensor, out_i: torch.Tensor, seed: int) -> None:
            m = out_f.size(0)
            n = hl.specialize(out_f.size(1))
            for tile_m in hl.tile(m):
                out_f[tile_m, :] = hl.rand([tile_m, n], seed=seed)
                out_i[tile_m, :] = hl.randint([tile_m, n], low=15, high=75, seed=seed)

        out_f = torch.empty(128, 1, device=DEVICE)
        out_i = torch.empty(128, 1, device=DEVICE)
        code_and_output(fn, (out_f, out_i, 1337), block_sizes=[128])
        # Rerun on fresh tensors: the TPU runtime donates mutated input
        # buffers to XLA, so re-passing the same tensors to a second call
        # would hand Execute() an already-donated buffer.
        out_f2 = torch.empty(128, 1, device=DEVICE)
        out_i2 = torch.empty(128, 1, device=DEVICE)
        output_only(fn, (out_f2, out_i2, 1337), block_sizes=[128])
        torch.testing.assert_close(
            out_f2, out_f, msg="Same seed should produce identical outputs"
        )
        torch.testing.assert_close(
            out_i2, out_i, msg="Same seed should produce identical outputs"
        )

    @onlyBackends(["triton", "cute"])
    def test_sort_of_rand_samples(self):
        """``torch.sort`` of ``hl.rand`` samples, values that no load produced:
        a random permutation per column, with the sorted dim leading and the
        tile last, is eager's stable order of the samples the kernel drew."""

        @helion.kernel(static_shapes=True)
        def random_order(
            x: torch.Tensor, seed: int
        ) -> tuple[torch.Tensor, torch.Tensor]:
            samples = torch.zeros_like(x)
            order = torch.zeros(x.shape, dtype=torch.int16, device=x.device)
            count, columns = x.shape
            for tile in hl.tile(columns):
                sample = hl.rand([count, tile], seed=seed)
                _, index = torch.sort(sample.permute(1, 0), dim=-1)
                samples[:, tile] = sample
                order[:, tile] = index.permute(1, 0).to(order.dtype)
            return samples, order

        x = torch.ones(8, 37, device=DEVICE)
        code, (samples, order) = code_and_output(
            random_order, (x, 1337), block_sizes=[4]
        )
        _assert_uses_philox(self, code)
        self.assertTrue(torch.all(samples >= 0.0))
        self.assertTrue(torch.all(samples < 1.0))
        self.assertGreater(samples.unique().numel(), samples.numel() // 2)
        expected = torch.sort(samples.permute(1, 0), dim=-1, stable=True).indices
        self.assertTrue(torch.equal(order.to(torch.int64), expected.permute(1, 0)))


@onlyBackends(["triton", "cute"])
@skipIfRefEager("compiled RNG parity checks are not applicable in ref eager mode")
@skipIfMTIA(
    "Skip due to unaligned/unpadded tensor inputs that don't meet MTIA HW requirements"
)
class TestRandomPhiloxParity(TestCase):
    def test_reference_matches_triton(self):
        seed = 42
        offsets = torch.arange(257, device=DEVICE, dtype=torch.int64)

        triton_rand = _triton_rand_reference(seed, offsets)
        ref_rand = philox_rand_ref(seed, offsets)
        _assert_bitwise_equal_float(self, triton_rand, ref_rand)

        low, high = -17, 29
        triton_randint = _triton_randint_reference(seed, offsets, low, high)
        ref_randint = philox_randint_ref(seed, offsets, low, high)
        self.assertTrue(torch.equal(triton_randint.cpu(), ref_randint.cpu()))

    def test_hl_rand_randint_match_triton_reference(self):
        @helion.kernel(static_shapes=False, cute_rng_stream="word0")
        def rng_kernel(
            x: torch.Tensor, seed: int
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            out_f = torch.zeros_like(x)
            m, n = x.shape
            out_i = torch.zeros((m, n), dtype=torch.int32, device=x.device)
            out_h = torch.zeros((2, m, n), dtype=torch.int32, device=x.device)
            for tile_m, tile_n in hl.tile([m, n]):
                out_f[tile_m, tile_n] = hl.rand([tile_m, tile_n], seed=seed)
                out_i[tile_m, tile_n] = hl.randint(
                    [tile_m, tile_n], low=-11, high=23, seed=seed
                )
                out_h[0, tile_m, tile_n] = _helper_seeded_randint(tile_m, tile_n, seed)
                out_h[1, tile_m, tile_n] = _helper_seeded_randint(tile_m, tile_n, seed)
            return out_f, out_i, out_h

        shape = (17, 19)
        x = torch.empty(shape, device=DEVICE, dtype=torch.float32)
        seed = 1337
        _code, (out_f, out_i, out_h) = code_and_output(
            rng_kernel, (x, seed), block_sizes=[8, 16]
        )
        offsets = torch.arange(x.numel(), device=DEVICE, dtype=torch.int64)
        expected_f = _triton_rand_reference(seed, offsets).reshape(shape)
        _assert_bitwise_equal_float(self, out_f, expected_f)
        expected_i = _triton_randint_reference(seed, offsets, -11, 23).reshape(shape)
        self.assertTrue(torch.equal(out_i.cpu(), expected_i.cpu()))
        # Repeated helper invocations reuse the same explicit seed stream
        expected_h = _triton_randint_reference(seed, offsets, -5, 17).reshape(shape)
        self.assertTrue(torch.equal(out_h[0].cpu(), expected_h.cpu()))
        self.assertTrue(torch.equal(out_h[1].cpu(), expected_h.cpu()))

    def test_hl_rand_randint_outer_loop_offsets_match_triton_reference(self):
        @helion.kernel(
            static_shapes=False, autotune_effort="none", cute_rng_stream="word0"
        )
        def outer_loop_kernel(
            x: torch.Tensor, seed: int
        ) -> tuple[torch.Tensor, torch.Tensor]:
            out_f = torch.zeros_like(x)
            m, n = x.shape
            out_i = torch.zeros((m, n), dtype=torch.int32, device=x.device)
            for tile_n in hl.tile(n):
                for tile_m in hl.tile(m):
                    values = hl.rand([tile_m], seed=seed)
                    out_f[tile_m, tile_n] = values[:, None].expand(tile_m, tile_n)
                    ivalues = hl.randint([tile_m], low=-9, high=19, seed=seed)
                    out_i[tile_m, tile_n] = ivalues[:, None].expand(tile_m, tile_n)
            return out_f, out_i

        @helion.kernel(
            cute_rng_stream="word0",
            static_shapes=False,
            autotune_effort="none",
            ref_mode=helion.RefMode.EAGER,
        )
        def outer_loop_kernel_ref(
            x: torch.Tensor, seed: int
        ) -> tuple[torch.Tensor, torch.Tensor]:
            out_f = torch.zeros_like(x)
            m, n = x.shape
            out_i = torch.zeros((m, n), dtype=torch.int32, device=x.device)
            for tile_n in hl.tile(n):
                for tile_m in hl.tile(m):
                    values = hl.rand([tile_m], seed=seed)
                    out_f[tile_m, tile_n] = values[:, None].expand(tile_m, tile_n)
                    ivalues = hl.randint([tile_m], low=-9, high=19, seed=seed)
                    out_i[tile_m, tile_n] = ivalues[:, None].expand(tile_m, tile_n)
            return out_f, out_i

        shape = (17, 23)
        block_sizes = (8, 8)
        x = torch.empty(shape, device=DEVICE, dtype=torch.float32)
        seed = 314
        _code, (out_f, out_i) = code_and_output(
            outer_loop_kernel,
            (x, seed),
            block_sizes=list(block_sizes),
        )
        expected_f = _hl_rand_outer_loop_expected(shape, block_sizes, seed)
        _assert_bitwise_equal_float(self, out_f, expected_f)
        expected_i = _hl_randint_outer_loop_expected(shape, block_sizes, seed, -9, 19)
        self.assertTrue(torch.equal(out_i.cpu(), expected_i.cpu()))

        # Ref eager mode should match the compiled kernel bit-for-bit
        ref_f, ref_i = outer_loop_kernel_ref(x, seed)
        _assert_bitwise_equal_float(self, out_f, ref_f)
        self.assertTrue(torch.equal(out_i.cpu(), ref_i.cpu()))

    def test_hl_rand_repeated_callsites_reuse_explicit_seed_stream(self):
        @helion.kernel(
            static_shapes=False, autotune_effort="none", cute_rng_stream="word0"
        )
        def rand_callsites_kernel(x: torch.Tensor, seed: int) -> torch.Tensor:
            m, n = x.shape
            out = torch.zeros((3, m, n), device=x.device, dtype=x.dtype)
            for tile_m, tile_n in hl.tile([m, n]):
                out[0, tile_m, tile_n] = hl.rand([tile_m, tile_n], seed=seed)
                out[1, tile_m, tile_n] = hl.rand([tile_m, tile_n], seed=seed)
                out[2, tile_m, tile_n] = _helper_seeded_rand(tile_m, tile_n, seed)
            return out

        @helion.kernel(
            cute_rng_stream="word0",
            static_shapes=False,
            autotune_effort="none",
            ref_mode=helion.RefMode.EAGER,
        )
        def rand_callsites_kernel_ref(x: torch.Tensor, seed: int) -> torch.Tensor:
            m, n = x.shape
            out = torch.zeros((3, m, n), device=x.device, dtype=x.dtype)
            for tile_m, tile_n in hl.tile([m, n]):
                out[0, tile_m, tile_n] = hl.rand([tile_m, tile_n], seed=seed)
                out[1, tile_m, tile_n] = hl.rand([tile_m, tile_n], seed=seed)
                out[2, tile_m, tile_n] = _helper_seeded_rand(tile_m, tile_n, seed)
            return out

        x = torch.empty((11, 13), device=DEVICE, dtype=torch.float32)
        seed = 777
        _code, out = code_and_output(
            rand_callsites_kernel, (x, seed), block_sizes=[8, 8]
        )
        offsets = torch.arange(x.numel(), device=DEVICE, dtype=torch.int64)
        expected = _triton_rand_reference(seed, offsets).reshape_as(x)
        # Direct calls and helper invocations all reuse the same seed stream
        _assert_bitwise_equal_float(self, out[0], expected)
        _assert_bitwise_equal_float(self, out[1], expected)
        _assert_bitwise_equal_float(self, out[2], expected)

        # Ref eager mode should match the compiled kernel bit-for-bit
        ref_out = rand_callsites_kernel_ref(x, seed)
        _assert_bitwise_equal_float(self, out, ref_out)

    def test_hl_rand_randint_sibling_loops_reuse_explicit_seed_stream(self):
        @helion.kernel(
            static_shapes=False, autotune_effort="none", cute_rng_stream="word0"
        )
        def sibling_loops_kernel(
            x: torch.Tensor, seed: int
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            m, n = x.shape
            out0_f = torch.zeros_like(x)
            out1_f = torch.zeros_like(x)
            out0_i = torch.zeros((m, n), dtype=torch.int32, device=x.device)
            out1_i = torch.zeros((m, n), dtype=torch.int32, device=x.device)
            for tile_m, tile_n in hl.tile([m, n]):
                out0_f[tile_m, tile_n] = hl.rand([tile_m, tile_n], seed=seed)
                out0_i[tile_m, tile_n] = hl.randint(
                    [tile_m, tile_n], low=-5, high=17, seed=seed
                )
            for tile_m, tile_n in hl.tile([m, n]):
                out1_f[tile_m, tile_n] = hl.rand([tile_m, tile_n], seed=seed)
                out1_i[tile_m, tile_n] = hl.randint(
                    [tile_m, tile_n], low=-5, high=17, seed=seed
                )
            return out0_f, out1_f, out0_i, out1_i

        x = torch.empty((11, 13), device=DEVICE, dtype=torch.float32)
        seed = 1777
        _code, (out0_f, out1_f, out0_i, out1_i) = code_and_output(
            sibling_loops_kernel, (x, seed), block_sizes=[8, 16, 8, 16]
        )
        offsets = torch.arange(x.numel(), device=DEVICE, dtype=torch.int64)
        expected_f = _triton_rand_reference(seed, offsets).reshape_as(x)
        _assert_bitwise_equal_float(self, out0_f, expected_f)
        _assert_bitwise_equal_float(self, out1_f, expected_f)
        expected_i = _triton_randint_reference(seed, offsets, -5, 17).reshape_as(out0_i)
        self.assertTrue(torch.equal(out0_i.cpu(), expected_i.cpu()))
        self.assertTrue(torch.equal(out1_i.cpu(), expected_i.cpu()))

    def test_hl_rand_explicit_offsets_ref_matches_triton(self):
        seed = 12321
        offsets = torch.arange(64, device=DEVICE, dtype=torch.int64) * 5 + 7
        triton_out = _triton_rand_reference(seed, offsets)
        ref_out = philox_rand_ref(seed, offsets)
        _assert_bitwise_equal_float(self, triton_out, ref_out)

    def test_hl_rand4x_matches_triton_reference(self):
        @helion.kernel(
            static_shapes=False, autotune_effort="none", cute_rng_stream="word0"
        )
        def rand4x_kernel(x: torch.Tensor, seed: int) -> torch.Tensor:
            (m,) = x.shape
            out = torch.zeros((4, m), device=x.device, dtype=torch.float32)
            for tile_m in hl.tile(m):
                idx = hl.tile_index(tile_m).to(torch.int64)
                r0, r1, r2, r3 = hl.rand4x(seed, idx)
                out[0, tile_m] = r0
                out[1, tile_m] = r1
                out[2, tile_m] = r2
                out[3, tile_m] = r3
            return out

        @helion.kernel(
            cute_rng_stream="word0",
            static_shapes=False,
            autotune_effort="none",
            ref_mode=helion.RefMode.EAGER,
        )
        def rand4x_kernel_ref(x: torch.Tensor, seed: int) -> torch.Tensor:
            (m,) = x.shape
            out = torch.zeros((4, m), device=x.device, dtype=torch.float32)
            for tile_m in hl.tile(m):
                idx = hl.tile_index(tile_m).to(torch.int64)
                r0, r1, r2, r3 = hl.rand4x(seed, idx)
                out[0, tile_m] = r0
                out[1, tile_m] = r1
                out[2, tile_m] = r2
                out[3, tile_m] = r3
            return out

        x = torch.empty(123, device=DEVICE, dtype=torch.float32)
        seed = 271828
        code, out = code_and_output(rand4x_kernel, (x, seed), block_sizes=[16])
        offsets = torch.arange(x.numel(), device=DEVICE, dtype=torch.int64)
        e0, e1, e2, e3 = _triton_rand4x_reference(seed, offsets)
        _assert_bitwise_equal_float(self, out[0], e0.reshape_as(x))
        _assert_bitwise_equal_float(self, out[1], e1.reshape_as(x))
        _assert_bitwise_equal_float(self, out[2], e2.reshape_as(x))
        _assert_bitwise_equal_float(self, out[3], e3.reshape_as(x))
        _assert_uses_philox(self, code)

        # Ref eager mode should match the compiled kernel bit-for-bit
        ref_out = rand4x_kernel_ref(x, seed)
        _assert_bitwise_equal_float(self, out, ref_out)

    def test_hl_rand_rand4x_wide_offsets_and_seeds_match_reference(self):
        """Offsets and seeds whose high 32 bits are set (the counter's and the
        key's second words) give the bits of the int64 reference."""

        @helion.kernel(
            static_shapes=False, autotune_effort="none", cute_rng_stream="word0"
        )
        def rand_from_offsets(offsets: torch.Tensor, seed: int) -> torch.Tensor:
            (n,) = offsets.shape
            out = torch.empty((5, n), device=offsets.device, dtype=torch.float32)
            for tile in hl.tile(n):
                o = offsets[tile]
                out[0, tile] = hl.rand([], seed=seed, offsets=o)
                r0, r1, r2, r3 = hl.rand4x(seed, o)
                out[1, tile] = r0
                out[2, tile] = r1
                out[3, tile] = r2
                out[4, tile] = r3
            return out

        edges = [0, 1, 2**31 - 1, 2**31, 2**32 - 1, 2**32, 2**32 + 1, 3 << 40]
        edges += [2**62 + 12345, 2**63 - 1, -1, -(2**31), -(2**32) - 7, -(2**63)]
        generator = torch.Generator().manual_seed(0)
        wide = torch.randint(-(2**63), 2**63 - 1, (50,), generator=generator)
        offsets = torch.cat([torch.tensor(edges, dtype=torch.int64), wide]).to(DEVICE)
        bound = rand_from_offsets.bind((offsets, 1337))
        compiled = bound.compile_config(Config(block_sizes=[32]))
        for seed in (1337, -(2**40) - 3):
            out = compiled(offsets, seed)
            _assert_bitwise_equal_float(self, out[0], philox_rand_ref(seed, offsets))
            for actual, expected in zip(
                out[1:], philox_rand4x_ref(seed, offsets), strict=True
            ):
                _assert_bitwise_equal_float(self, actual, expected)

    def test_hl_rand4x_ref_matches_triton(self):
        seed = 54321
        offsets = torch.arange(96, device=DEVICE, dtype=torch.int64) * 4
        t0, t1, t2, t3 = _triton_rand4x_reference(seed, offsets)
        r0, r1, r2, r3 = philox_rand4x_ref(seed, offsets)
        _assert_bitwise_equal_float(self, t0, r0)
        _assert_bitwise_equal_float(self, t1, r1)
        _assert_bitwise_equal_float(self, t2, r2)
        _assert_bitwise_equal_float(self, t3, r3)


if __name__ == "__main__":
    unittest.main()
