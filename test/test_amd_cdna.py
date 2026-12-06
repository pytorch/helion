from __future__ import annotations

from unittest.mock import patch

import torch

import helion
from helion import _compat
from helion._compiler.compile_environment import CompileEnvironment
from helion._testing import DEVICE
from helion._testing import TestCase
from helion._testing import code_and_output
from helion._testing import in_ref_eager_mode
from helion._testing import onlyBackends
from helion._testing import skipIfFn
from helion._testing import skipIfRefEager
from helion._testing import skipUnlessAMDCDNA
from helion._testing import skipUnlessMultiXCD
from helion.exc import InvalidConfig
import helion.language as hl


@onlyBackends(["triton"])
class TestAMDCDNA(TestCase):
    @skipUnlessAMDCDNA("Test requires AMD CDNA GPU (MI200/MI300 series)")
    def test_amd_cdna_tunables_in_kernel(self) -> None:
        """Test that AMD CDNA tunables are supported."""

        @helion.kernel(
            autotune_effort="none",
            config=helion.Config(
                block_sizes=[32, 32],
                waves_per_eu=2,
                matrix_instr_nonkdim=16,
            ),
        )
        def add_kernel(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
            result = torch.empty_like(x)
            for tile in hl.tile(x.shape):
                result[tile] = x[tile] + y[tile]
            return result

        x = torch.randn(128, 128, device=DEVICE, dtype=torch.float32)
        y = torch.randn(128, 128, device=DEVICE, dtype=torch.float32)

        code, result = code_and_output(add_kernel, (x, y))
        expected = x + y

        torch.testing.assert_close(result, expected)

        # Verify that the tunables are passed to Triton
        self.assertIn("waves_per_eu=2", code)
        self.assertIn("matrix_instr_nonkdim=16", code)

    def test_amd_tunables_error_when_not_supported(self) -> None:
        """Test that specifying AMD tunables on non-AMD hardware raises an error."""
        device = torch.device("cuda")
        settings = helion.Settings(backend="triton")

        with (
            patch(
                "helion._compat.is_hip",
                return_value=False,
            ),
            patch(
                "helion.autotuner.config_spec.supports_amd_cdna_tunables",
                return_value=False,
            ),
            patch(
                "helion._compat.supports_amd_cdna_tunables",
                return_value=False,
            ),
        ):
            env = CompileEnvironment(device, settings)

            config = helion.Config(waves_per_eu=2)
            with self.assertRaisesRegex(
                helion.exc.InvalidConfig,
                rf"Unsupported config keys for backend '{env.backend_name}': \['waves_per_eu'\]",
            ):
                env.config_spec.normalize(config)

            config = helion.Config(matrix_instr_nonkdim=16)
            with self.assertRaisesRegex(
                helion.exc.InvalidConfig,
                rf"Unsupported config keys for backend '{env.backend_name}': \['matrix_instr_nonkdim'\]",
            ):
                env.config_spec.normalize(config)

    def test_rdna_supports_waves_per_eu_only(self) -> None:
        """Test that RDNA hardware supports waves_per_eu but not matrix_instr_nonkdim."""
        device = torch.device("cuda")
        settings = helion.Settings(backend="triton")

        with (
            patch(
                "helion._compat.is_hip",
                return_value=True,
            ),
            patch(
                "helion.autotuner.config_spec.supports_amd_cdna_tunables",
                return_value=False,
            ),
            patch(
                "helion._compat.supports_amd_cdna_tunables",
                return_value=False,
            ),
            patch(
                "helion.autotuner.config_spec.is_amd_cdna_device",
                return_value=False,
            ),
        ):
            env = CompileEnvironment(device, settings)

            # waves_per_eu should be accepted on RDNA
            config = helion.Config(waves_per_eu=2)
            env.config_spec.normalize(config)

            # matrix_instr_nonkdim should still raise on RDNA (CDNA-only)
            config = helion.Config(matrix_instr_nonkdim=16)
            with self.assertRaisesRegex(
                helion.exc.InvalidConfig,
                rf"Unsupported config keys for backend '{env.backend_name}': \['matrix_instr_nonkdim'\]",
            ):
                env.config_spec.normalize(config)

            # So should flatten_dot_stores, which asks the compile device.
            config = helion.Config(flatten_dot_stores=True)
            with self.assertRaisesRegex(
                helion.exc.InvalidConfig,
                rf"Unsupported config keys for backend '{env.backend_name}': \['flatten_dot_stores'\]",
            ):
                env.config_spec.normalize(config)

    def test_rdna_tunable_fragments(self) -> None:
        """Test that RDNA hardware only includes waves_per_eu in tunable fragments."""
        device = torch.device("cuda")
        settings = helion.Settings(backend="triton")

        with (
            patch(
                "helion._compat.is_hip",
                return_value=True,
            ),
            patch(
                "helion.autotuner.config_spec.supports_amd_cdna_tunables",
                return_value=False,
            ),
            patch(
                "helion._compat.supports_amd_cdna_tunables",
                return_value=False,
            ),
            patch(
                "helion.autotuner.config_spec.is_amd_cdna_device",
                return_value=False,
            ),
        ):
            env = CompileEnvironment(device, settings)
            fragments = env.config_spec.backend_tunable_fragments
            self.assertIn("waves_per_eu", fragments)
            self.assertNotIn("matrix_instr_nonkdim", fragments)

    @skipUnlessAMDCDNA("Test requires AMD CDNA GPU (MI200/MI300 series)")
    def test_unit_tile_loads_match_eager(self) -> None:
        """On gfx950 a tile of block size 1 drops its dim from the loads it
        indexes (test_rocm_codegen.py::test_unit_tile_loads_drop_their_size_one_dims);
        the masks of the other dims (40 and 24 rows over tiles of 32 and 16)
        keep their lanes.  Other CDNA targets keep the full-rank loads."""
        q = torch.randn(3, 40, 32, device=DEVICE, dtype=torch.bfloat16)
        k = torch.randn(3, 24, 32, device=DEVICE, dtype=torch.bfloat16)
        code, out = code_and_output(_unit_tile_scores, (q, k), block_sizes=[1, 32, 16])
        if not in_ref_eager_mode():
            # (Ref eager mode runs the kernel's Python and returns its source.)
            squeezed = 2 if _compat.is_amd_gfx950(DEVICE) else 0
            self.assertEqual(code.count("tl.reshape(tl.load("), squeezed)
        torch.testing.assert_close(
            out, torch.bmm(q, k.transpose(1, 2)).float(), atol=1e-2, rtol=1e-2
        )


@helion.kernel(static_shapes=True)
def _unit_tile_scores(q: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    b, m, _ = q.shape
    n = k.size(1)
    out = torch.empty([b, m, n], dtype=torch.float32, device=q.device)
    for tile_b, tile_m, tile_n in hl.tile([b, m, n]):
        qk = torch.bmm(q[tile_b, tile_m, :], k[tile_b, tile_n, :].transpose(1, 2))
        out[tile_b, tile_m, tile_n] = qk.float()
    return out


@helion.kernel()
def _add(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(out.size()):
        out[tile] = x[tile] + y[tile]
    return out


# Separate kernel object so the single-XCD test does not reuse the compile cache
# of the multi-XCD tests.
@helion.kernel()
def _add_single_xcd(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(out.size()):
        out[tile] = x[tile] + y[tile]
    return out


# Separate kernel object so num_sm is captured fresh under the mock (the shared
# kernel above would reuse a ConfigSpec built with the real num_sm).
@helion.kernel()
def _add_misalign(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(out.size()):
        out[tile] = x[tile] + y[tile]
    return out


@helion.kernel()
def _add_partial_active(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(out.size()):
        out[tile] = x[tile] + y[tile]
    return out


class TestXCDRemapConfig(TestCase):
    """xcd_remap config-API tests that do not require AMD hardware."""

    def test_config_roundtrip(self) -> None:
        cfg = helion.Config(block_sizes=[64, 64], xcd_remap=True)
        self.assertTrue(cfg.xcd_remap)
        self.assertEqual(dict(cfg).get("xcd_remap"), True)
        # repr round-trips back to an equal config
        self.assertEqual(eval(repr(cfg)), cfg)

    def test_config_default_false(self) -> None:
        self.assertFalse(helion.Config(block_sizes=[64, 64]).xcd_remap)


@onlyBackends(["triton"])
class TestXCDRemapCodegen(TestCase):
    """xcd_remap codegen + correctness tests; require a multi-XCD AMD CDNA GPU."""

    def _args(self) -> tuple[torch.Tensor, torch.Tensor]:
        x = torch.randn(2048, 2048, device=DEVICE, dtype=torch.float16)
        y = torch.randn(2048, 2048, device=DEVICE, dtype=torch.float16)
        return x, y

    @skipUnlessMultiXCD("Requires a multi-XCD AMD CDNA GPU")
    def test_flat_remap_codegen_and_correctness(self) -> None:
        x, y = self._args()
        code, result = code_and_output(
            _add, (x, y), block_sizes=[64, 64], xcd_remap=True
        )
        torch.testing.assert_close(result, x + y)
        self.assertIn("_NUM_XCDS", code)
        self.assertIn("xcd_pid", code)
        self.assertIn("get_num_xcd", code)

    @skipUnlessAMDCDNA("Requires AMD CDNA GPU")
    def test_baseline_has_no_remap(self) -> None:
        x, y = self._args()
        code, result = code_and_output(_add, (x, y), block_sizes=[64, 64])
        torch.testing.assert_close(result, x + y)
        self.assertNotIn("_NUM_XCDS", code)

    @skipUnlessMultiXCD("Requires a multi-XCD AMD CDNA GPU")
    def test_l2_grouping_composition_order(self) -> None:
        x, y = self._args()
        code, result = code_and_output(
            _add, (x, y), block_sizes=[64, 64], l2_groupings=[4], xcd_remap=True
        )
        torch.testing.assert_close(result, x + y)
        # remap must run before the L2 grouping math consumes the pid
        self.assertIn("_NUM_XCDS", code)
        self.assertLess(code.index("xcd_pid ="), code.index("group_id ="))

    @skipUnlessMultiXCD("Requires a multi-XCD AMD CDNA GPU")
    def test_persistent_blocked_remap(self) -> None:
        # blocked: remap the worker->block assignment (program_id), not per-pid.
        x, y = self._args()
        code, result = code_and_output(
            _add,
            (x, y),
            block_sizes=[64, 64],
            pid_type="persistent_blocked",
            xcd_remap=True,
        )
        torch.testing.assert_close(result, x + y)
        self.assertIn("_NUM_XCDS", code)
        self.assertIn("xcd_id = tl.program_id(0)", code)  # worker-level remap

    @skipUnlessMultiXCD("Requires a multi-XCD AMD CDNA GPU")
    def test_persistent_blocked_overprovisioned_remap(self) -> None:
        # Regression: blocked + xcd_remap must not collapse when the worker grid
        # is overprovisioned (num_sm_multiplier>1 makes grid_size exceed the tile
        # count, so block_size==1 and most workers idle). The contiguous-per-XCD
        # remap would otherwise pile every valid block onto a couple of XCDs and
        # idle the rest (~3-4x slowdown). Remapping over active workers keeps
        # slack workers out of the schedule while preserving per-XCD contiguity.
        x, y = self._args()
        code, result = code_and_output(
            _add,
            (x, y),
            block_sizes=[64, 64],
            pid_type="persistent_blocked",
            num_sm_multiplier=8,
            xcd_remap=True,
        )
        torch.testing.assert_close(result, x + y)
        self.assertIn("xcd_active_workers", code)
        self.assertIn("tl.where(tl.program_id(0) < xcd_active_workers", code)

    @skipUnlessMultiXCD("Requires a multi-XCD AMD CDNA GPU")
    def test_persistent_blocked_partial_active_workers(self) -> None:
        # Regression: the overprovisioned case is only the smallest instance of
        # the load-balance issue.  With T=2049 tiles and W=2048 workers,
        # block_size=2, so only ceil(T / block_size)=1025 workers are active.
        # The XCD remap must use that active-worker domain, not W.
        x = torch.randn(2049 * 16, 16, device=DEVICE, dtype=torch.float16)
        y = torch.randn_like(x)
        with patch("helion.runtime.get_num_sm", lambda *a, **k: 256):
            code, result = code_and_output(
                _add_partial_active,
                (x, y),
                block_sizes=[16, 16],
                pid_type="persistent_blocked",
                num_sm_multiplier=8,
                xcd_remap=True,
            )
        torch.testing.assert_close(result, x + y)
        self.assertIn("tl.where(tl.program_id(0) < xcd_active_workers", code)

    @skipUnlessMultiXCD("Requires a multi-XCD AMD CDNA GPU")
    def test_persistent_interleaved_remap(self) -> None:
        # interleaved: remap each virtual_pid inside the grid-stride loop.
        x, y = self._args()
        code, result = code_and_output(
            _add,
            (x, y),
            block_sizes=[64, 64],
            pid_type="persistent_interleaved",
            xcd_remap=True,
        )
        torch.testing.assert_close(result, x + y)
        self.assertIn("_NUM_XCDS", code)
        self.assertIn("xcd_id = virtual_pid", code)  # per-virtual-pid remap

    @skipUnlessMultiXCD("Requires a multi-XCD AMD CDNA GPU")
    def test_persistent_interleaved_overprovisioned_remap(self) -> None:
        # Unlike blocked, interleaved remaps the PID over the tile count (not the
        # worker over the worker grid), so an overprovisioned grid
        # (num_sm_multiplier>1, W>>tiles) stays a balanced bijection and needs no
        # fallback. Guard that it remains correct and keeps the remap enabled.
        x, y = self._args()
        code, result = code_and_output(
            _add,
            (x, y),
            block_sizes=[64, 64],
            pid_type="persistent_interleaved",
            num_sm_multiplier=8,
            xcd_remap=True,
        )
        torch.testing.assert_close(result, x + y)
        self.assertIn("xcd_id = virtual_pid", code)  # remap still active (pid-space)
        self.assertNotIn("xcd_worker", code)  # no blocked-style worker fallback

    @skipUnlessMultiXCD("Requires a multi-XCD AMD CDNA GPU")
    def test_interleaved_misaligned_grid_disables(self) -> None:
        # If the persistent grid stride is not XCD-aligned (e.g. reserved_sms),
        # interleaved xcd_remap is silently disabled (perf no-op, still correct).
        x, y = self._args()
        with patch("helion.runtime.get_num_sm", lambda *a, **k: 7):
            code, result = code_and_output(
                _add_misalign,
                (x, y),
                block_sizes=[64, 64],
                pid_type="persistent_interleaved",
                xcd_remap=True,
            )
            torch.testing.assert_close(result, x + y)
            self.assertNotIn("_NUM_XCDS", code)

    @skipUnlessMultiXCD("Requires a multi-XCD AMD CDNA GPU")
    def test_aot_standalone_inlines_get_num_xcd(self) -> None:
        # AOT standalone output must inline get_num_xcd (no Helion runtime dep).
        from pathlib import Path
        import tempfile

        from helion.autotuner.aot_compile import generate_standalone_file

        x, y = self._args()
        code, _ = code_and_output(
            _add, (x, y), block_sizes=[64, 64], xcd_remap=True, pid_type="flat"
        )
        self.assertIn("helion.runtime.get_num_xcd(", code)
        out = generate_standalone_file("add", [code], "", Path(tempfile.mkdtemp()))
        txt = out.read_text()
        self.assertIn("get_num_xcd=get_num_xcd", txt)
        self.assertIn("helion.runtime.get_num_xcd(", txt)
        self.assertNotIn("import helion", txt)
        self.assertNotIn("from helion", txt)

    @skipUnlessMultiXCD("Requires a multi-XCD AMD CDNA GPU")
    def test_direct_configspec_derives_num_sm(self) -> None:
        # A direct ConfigSpec (e.g. UserConfigSpec) must derive num_sm from the
        # device like num_xcd -- not default to 1 -- so the interleaved alignment
        # check doesn't falsely disable xcd_remap.
        from helion._compat import device_num_sm
        from helion._compiler.triton.backend import TritonBackend
        from helion.autotuner.config_spec import ConfigSpec

        spec = ConfigSpec(backend=TritonBackend())
        # num_sm is device-derived (the CU count), not the old default of 1.
        self.assertEqual(spec.num_sm, device_num_sm())

    @skipUnlessMultiXCD("Requires a multi-XCD AMD CDNA GPU")
    def test_rejects_xyz(self) -> None:
        x, y = self._args()
        with self.assertRaises(InvalidConfig):
            code_and_output(
                _add, (x, y), block_sizes=[64, 64], pid_type="xyz", xcd_remap=True
            )

    @skipUnlessAMDCDNA("Requires AMD CDNA GPU")
    def test_noop_when_single_xcd(self) -> None:
        # On a single-XCD device xcd_remap=True is a no-op: production
        # normalization (strict, no _fix_invalid) downgrades it to False rather
        # than raising, and no remap is emitted.
        x, y = self._args()
        # Patch where it is used: config_spec imports get_num_xcd at module load.
        with patch("helion.autotuner.config_spec.get_num_xcd", lambda *a, **k: 1):
            bound = _add_single_xcd.bind((x, y))
            cfg = helion.Config(block_sizes=[64, 64], xcd_remap=True)
            bound.config_spec.normalize(cfg)  # strict production path; must not raise
            self.assertFalse(cfg.xcd_remap)
            code, result = code_and_output(
                _add_single_xcd, (x, y), block_sizes=[64, 64], xcd_remap=True
            )
            torch.testing.assert_close(result, x + y)
            self.assertNotIn("_NUM_XCDS", code)


@helion.kernel(static_shapes=True)
def _matmul_bias(x: torch.Tensor, y: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    m, k = x.size()
    _, n = y.size()
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], y[tile_k, tile_n])
        out[tile_m, tile_n] = acc + bias[tile_m, tile_n]
    return out


@helion.kernel(static_shapes=True)
def _matmul_column_mask(
    x: torch.Tensor, y: torch.Tensor, keep: torch.Tensor
) -> torch.Tensor:
    m, k = x.size()
    _, n = y.size()
    out = torch.zeros([m, n], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], y[tile_k, tile_n])
        hl.store(out, [tile_m, tile_n], acc, extra_mask=keep[tile_n])
    return out


@onlyBackends(["triton"])
class TestFlattenDotStores(TestCase):
    """``flatten_dot_stores`` writes what the MFMA-layout store writes (the
    codegen is checked on CPU in ``test_flatten_dot_stores.py``)."""

    @skipIfRefEager("checks generated Triton code")
    # The option's own gate, which leaves out the GCN 5 APUs that
    # skipUnlessAMDCDNA admits (KNOWN_GAPS.md, amd-cdna-gate-counts-gcn5-apus).
    @skipIfFn(
        lambda: not _compat.is_amd_cdna_device(DEVICE),
        "Requires an AMD CDNA GPU (flatten_dot_stores)",
    )
    def test_flat_store_is_bitwise_equal(self) -> None:
        # Partial tiles on both axes, so the store is masked on both.
        x = torch.randn(200, 96, device=DEVICE, dtype=torch.float16)
        y = torch.randn(96, 136, device=DEVICE, dtype=torch.float16)
        bias = torch.randn(200, 136, device=DEVICE, dtype=torch.float16)
        config = {"block_sizes": [64, 64, 32], "num_warps": 4, "num_stages": 2}
        for nonkdim in (16, 32):
            _, expected = code_and_output(
                _matmul_bias, (x, y, bias), matrix_instr_nonkdim=nonkdim, **config
            )
            code, result = code_and_output(
                _matmul_bias,
                (x, y, bias),
                matrix_instr_nonkdim=nonkdim,
                flatten_dot_stores=True,
                store_cache_modifiers=[".cs"],
                **config,
            )
            self.assertIn("tl.store(tl.reshape(out + ", code)
            self.assertTrue(torch.equal(result, expected))
        torch.testing.assert_close(
            result, torch.addmm(bias, x, y), atol=1e-2, rtol=1e-2
        )

    @skipIfRefEager("checks generated Triton code")
    # The option's own gate, which leaves out the GCN 5 APUs that
    # skipUnlessAMDCDNA admits (KNOWN_GAPS.md, amd-cdna-gate-counts-gcn5-apus).
    @skipIfFn(
        lambda: not _compat.is_amd_cdna_device(DEVICE),
        "Requires an AMD CDNA GPU (flatten_dot_stores)",
    )
    def test_flat_store_under_a_column_mask_is_bitwise_equal(self) -> None:
        # Full tiles, so the 1-D extra mask is the store's only mask.
        x = torch.randn(128, 64, device=DEVICE, dtype=torch.float16)
        y = torch.randn(64, 128, device=DEVICE, dtype=torch.float16)
        keep = torch.arange(128, device=DEVICE) % 3 != 0
        config = {"block_sizes": [64, 64, 32], "num_warps": 4, "num_stages": 2}
        args = (x, y, keep)
        _, expected = code_and_output(_matmul_column_mask, args, **config)
        code, result = code_and_output(
            _matmul_column_mask, args, flatten_dot_stores=True, **config
        )
        self.assertIn("tl.store(tl.reshape(out + ", code)
        self.assertTrue(torch.equal(result, expected))


@helion.kernel(static_shapes=True)
def _row_sum(x: torch.Tensor) -> torch.Tensor:
    m, _ = x.shape
    narrow = (torch.bool, torch.int8)
    out = torch.empty(
        [m], dtype=torch.int32 if x.dtype in narrow else x.dtype, device=x.device
    )
    for tile_m in hl.tile(m):
        out[tile_m] = x[tile_m, :].sum(-1)
    return out


@helion.kernel(static_shapes=True)
def _row_sum_into(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    for tile_m in hl.tile(x.size(0)):
        out[tile_m] = x[tile_m, :].sum(-1)
    return out


@helion.kernel(static_shapes=True)
def _row_amax(x: torch.Tensor) -> torch.Tensor:
    m, _ = x.shape
    out = torch.empty([m], dtype=x.dtype, device=x.device)
    for tile_m in hl.tile(m):
        out[tile_m] = torch.amax(x[tile_m, :], -1)
    return out


@helion.kernel(static_shapes=True)
def _row_amin(x: torch.Tensor) -> torch.Tensor:
    m, _ = x.shape
    out = torch.empty([m], dtype=x.dtype, device=x.device)
    for tile_m in hl.tile(m):
        out[tile_m] = torch.amin(x[tile_m, :], -1)
    return out


@onlyBackends(["triton"])
class TestReductionSplits(TestCase):
    """``reduction_splits`` computes the row reductions it splits across
    programs (the codegen is checked on CPU in ``test_reduction_splits.py``).
    Odd row lengths leave a partial last chunk; more splits than the row's
    elements, or than its chunks of whole loop blocks, launch a program per
    chunk."""

    def _split(
        self,
        kernel: helion.Kernel,
        x: torch.Tensor,
        **config: object,
    ) -> torch.Tensor:
        code, result = code_and_output(kernel, (x,), **config)
        self.assertIn("tl.program_id(1)", code)
        self.assertIn("_rsplit_workspace, -1", code)
        return result

    @skipIfRefEager("checks generated Triton code")
    @skipUnlessAMDCDNA("Requires AMD CDNA GPU")
    def test_float_sums(self) -> None:
        x = torch.randn(3, 100003, device=DEVICE)
        for config in (
            {"block_sizes": [1], "reduction_loops": [None], "reduction_splits": [64]},
            {
                "block_sizes": [2],
                "reduction_loops": [1024],
                "reduction_splits": [8],
                "pid_type": "persistent_blocked",
            },
        ):
            torch.testing.assert_close(
                self._split(_row_sum, x, **config),
                x.double().sum(-1).float(),
                rtol=1e-5,
                atol=1e-3,
            )
        # fp16 rows sum through fp32 partials: as close to the exact sum as
        # eager's fp32 accumulation, both rounded to fp16 once.
        half = torch.randn(2, 4097, device=DEVICE, dtype=torch.float16)
        result = self._split(
            _row_sum,
            half,
            block_sizes=[1],
            reduction_loops=[256],
            reduction_splits=[16],
            pid_type="persistent_interleaved",
        )
        self.assertEqual(result.dtype, torch.float16)
        torch.testing.assert_close(result, half.double().sum(-1).half())

    @skipIfRefEager("checks generated Triton code")
    @skipUnlessAMDCDNA("Requires AMD CDNA GPU")
    def test_integer_and_bool_sums_are_exact(self) -> None:
        ints = torch.randint(-128, 128, (5, 1000), device=DEVICE, dtype=torch.int8)
        # 4096 splits of a 1000-element row: 1000 programs of one element.
        result = self._split(_row_sum, ints, block_sizes=[4], reduction_splits=[4096])
        self.assertTrue(torch.equal(result, ints.sum(-1).int()))
        flags = torch.rand(1, 777, device=DEVICE) > 0.5
        # 16 splits of loops of 64: 13 programs of one block, the last partial.
        result = self._split(
            _row_sum,
            flags,
            block_sizes=[1],
            reduction_loops=[64],
            reduction_splits=[16],
        )
        self.assertTrue(torch.equal(result, flags.sum(-1).int()))

    @skipIfRefEager("checks generated Triton code")
    @skipUnlessAMDCDNA("Requires AMD CDNA GPU")
    def test_output_that_requires_grad(self) -> None:
        # The combine writes a caller's output as the kernel's store does,
        # under grad mode and whether or not it requires grad.
        x = torch.randn(2, 5000, device=DEVICE)
        out = torch.empty(2, device=DEVICE, requires_grad=True)
        code, result = code_and_output(
            _row_sum_into, (x, out), block_sizes=[1], reduction_splits=[8]
        )
        self.assertIn("out=out.detach()", code)
        self.assertIs(result, out)
        torch.testing.assert_close(
            out.detach(), x.double().sum(-1).float(), rtol=1e-5, atol=1e-3
        )

    @skipIfRefEager("checks generated Triton code")
    @skipUnlessAMDCDNA("Requires AMD CDNA GPU")
    def test_max_and_min_are_exact(self) -> None:
        x = torch.randn(4, 3001, device=DEVICE, dtype=torch.bfloat16)
        x[1, 2000] = float("nan")
        for config in (
            {"block_sizes": [1], "reduction_loops": [None], "reduction_splits": [16]},
            {"block_sizes": [2], "reduction_loops": [128], "reduction_splits": [32]},
        ):
            result = self._split(_row_amax, x, **config)
            expected = torch.amax(x, -1)
            self.assertTrue(torch.isnan(result[1]))
            self.assertTrue(torch.equal(result[[0, 2, 3]], expected[[0, 2, 3]]))
        # 64 splits of a 17-element row: 17 programs of one element.
        y = torch.randn(3, 17, device=DEVICE, dtype=torch.bfloat16)
        result = self._split(
            _row_amax, y, block_sizes=[1], reduction_loops=[None], reduction_splits=[64]
        )
        self.assertTrue(torch.equal(result, torch.amax(y, -1)))
        ints = torch.randint(
            -(2**30), 2**30, (3, 50000), device=DEVICE, dtype=torch.int32
        )
        result = self._split(
            _row_amin,
            ints,
            block_sizes=[1],
            reduction_loops=[None],
            reduction_splits=[32],
        )
        self.assertTrue(torch.equal(result, torch.amin(ints, -1)))
