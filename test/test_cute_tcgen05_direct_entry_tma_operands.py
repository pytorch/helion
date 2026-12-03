from __future__ import annotations

import contextlib
import re
from typing import TYPE_CHECKING
import unittest
from unittest.mock import patch

import torch

from test.test_cute_shared_rhs_grouped import _bind as _bind_shared_rhs_grouped
from test.test_cute_shared_rhs_grouped import _inputs as _shared_rhs_grouped_inputs

import helion
from helion._compiler.cute import target_facts
from helion._compiler.cute.autotune.heuristics.cute import (
    CuteTcgen05ClusterM2FfiHeuristic,
)
from helion._compiler.cute.cute_mma import _CuteMmaNode
from helion._compiler.cute.cute_mma import _tcgen05_grouped_rhs_keeps_store_protocol
from helion._compiler.cute.cute_mma import _tcgen05_mma_output_tma_store_provable
from helion._compiler.cute.cute_mma import analyze_cute_mma_node
from helion._compiler.cute.mma_support import get_cute_mma_support
from helion._compiler.cute.tcgen05_config import seeds
from helion._hardware import HardwareInfo
from helion._testing import DEVICE
from helion._testing import import_example
from helion._testing import onlyBackends
from helion._testing import patch_cute_mma_support
from helion._testing.cute_codegen import mock_cuda_unavailable
from helion._testing.cute_dense_tcgen05 import wrapper_plans
import helion.language as hl
from helion.runtime.cute.launcher import _append_cute_wrapper_plan

broadcast_matmul = import_example("broadcast_matmul").broadcast_matmul
grouped_gemm_jagged = import_example("grouped_gemm").grouped_gemm_jagged

if TYPE_CHECKING:
    from collections.abc import Iterator


@helion.kernel(backend="cute", static_shapes=True)
def _ordinary_gemm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    m, k = a.shape
    _, n = b.shape
    out = torch.empty((m, n), dtype=a.dtype, device=a.device)
    for tile_m, tile_n in hl.tile((m, n)):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
        out[tile_m, tile_n] = acc.to(out.dtype)
    return out


def _make_ordinary_gemm_into() -> helion.Kernel:
    """A fresh kernel per bind: ``Kernel.bind`` memoizes by argument key."""

    @helion.kernel(backend="cute", static_shapes=True)
    def _ordinary_gemm_into(
        a: torch.Tensor, b: torch.Tensor, out: torch.Tensor
    ) -> torch.Tensor:
        m, k = a.shape
        _, n = b.shape
        for tile_m, tile_n in hl.tile((m, n)):
            acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
            for tile_k in hl.tile(k):
                acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
            out[tile_m, tile_n] = acc.to(out.dtype)
        return out

    return _ordinary_gemm_into


def _direct_entry_seeds(
    bound: helion.runtime.kernel.BoundKernel,
) -> list[helion.Config]:
    return [
        config
        for config in bound.config_spec.compiler_seed_configs
        if config.config.get("tcgen05_tvm_ffi_launch")
        or config.config.get("tcgen05_flat_role_coordinates")
    ]


def _output_destinations(
    m: int, n: int, dtype: torch.dtype
) -> dict[str, tuple[torch.Tensor, bool]]:
    """Output tensors for an ``m x n`` GEMM paired with their TMA-store legality.

    Aligned row-major and N-major allocations satisfy the TensorMap proof:
    the epilogue stages D in the destination's layout. An outer stride that
    is not a 16-byte multiple or a base offset of 8 bytes takes the SIMT
    store body, which rejects the flat-role / TVM-FFI seed in either layout.
    """
    return {
        "aligned": (torch.empty([m, n], device=DEVICE, dtype=dtype), True),
        "under_aligned_stride": (
            torch.empty([m, n + 4], device=DEVICE, dtype=dtype)[:, :n],
            False,
        ),
        "n_major": (torch.empty([n, m], device=DEVICE, dtype=dtype).t(), True),
        "n_major_under_aligned_stride": (
            torch.empty([n, m + 4], device=DEVICE, dtype=dtype).t()[:m, :],
            False,
        ),
        "n_major_offset_base": (
            torch.empty([m * n + 4], device=DEVICE, dtype=dtype)[4:].view(n, m).t(),
            False,
        ),
        "offset_base": (
            torch.empty([m * n + 4], device=DEVICE, dtype=dtype)[4:].view(m, n),
            False,
        ),
    }


def _assert_default_output_tma_layout(
    bound: helion.runtime.kernel.BoundKernel,
    config: helion.Config,
    out: torch.Tensor,
    *,
    tma_store_legal: bool,
) -> None:
    """The selected default must lower and describe the same output layout."""
    source = bound.to_code(config)
    plans = wrapper_plans(source)
    output_plans = [plan for plan in plans if plan["kind"] == "tcgen05_d_tma"]
    assert len(output_plans) == int(tma_store_legal)
    if not tma_store_legal:
        return
    output = output_plans[0]
    column_major = out.stride(0) == 1
    assert bool(output.get("d_column_major")) == column_major
    assert output["d_idx"] == 2
    assert output.get("orientation", "mn") == "mn"
    assert (output["bm"], output["bn"]) == tuple(config.block_sizes[:2])
    assert (output["epi_tile_m"], output["epi_tile_n"]) == (128, 32)
    assert output["d_store_box_n"] == 32
    assert "--enable-tvm-ffi" in source
    ab = next(plan for plan in plans if plan["kind"] == "tcgen05_ab_tma")
    assert (ab["lhs_idx"], ab["rhs_idx"]) == (0, 1)
    wrapper: list[str] = []
    _append_cute_wrapper_plan(wrapper, [], output)
    wrapper_source = "\n".join(wrapper)
    layout = "COL_MAJOR" if column_major else "ROW_MAJOR"
    assert f"LayoutEnum.{layout}" in source
    assert f"LayoutEnum.{layout}" in wrapper_source
    # A column-major store changes staging, not the logical M/N coordinates
    # or the output pointer: the descriptor uses the destination's strides.
    if output.get("rank3_mnl_tensor"):
        assert "(arg2_shape0, arg2_shape1, 1)" in wrapper_source
        assert "stride=(arg2_stride0, arg2_stride1, 0)" in wrapper_source
    else:
        assert ", arg2, " in wrapper_source


@onlyBackends(["cute"])
class TestCuteTcgen05DirectEntryTmaOperands(unittest.TestCase):
    def setUp(self) -> None:
        super().setUp()
        if not get_cute_mma_support().tcgen05_f16bf16:
            self.skipTest("tcgen05 F16/BF16 MMA is not supported on this machine")
        torch.manual_seed(0)

    def test_unaligned_stride_lhs_default_config_runs(self) -> None:
        """An unaligned input must not select the TMA-only direct-entry seed.

        The 8192x768x1024 GEMM is shape-eligible for the flat-role / TVM-FFI
        seed, but a 772-element bf16 row stride (1544 bytes) fails the
        TensorMap alignment proof, so codegen keeps the scalar SMEM producers
        and rejects the seed config. The default config has to fall back to a
        compiling cluster_m=1 config and produce correct results.

        The staging pass (``cute_stage_unaligned_operands``) would relay the
        operand out to aligned rows before the proof runs; this test pins it
        off to exercise the unaligned path, and ``test_unaligned_stride_lhs_is_staged``
        covers the default.
        """
        a = torch.randn([8192, 772], device=DEVICE, dtype=torch.bfloat16)[:, :768]
        b = torch.randn([768, 1024], device=DEVICE, dtype=torch.bfloat16)
        kernel = helion.kernel(
            _ordinary_gemm.fn,
            backend="cute",
            static_shapes=True,
            cute_stage_unaligned_operands=False,
        )
        bound = kernel.bind((a, b))
        spec = bound.config_spec
        self.assertFalse(spec.tcgen05.matmul_operands_tma_provable)
        self.assertFalse(seeds.full_tile_direct_entry_seed_eligible(spec.tcgen05))
        config = spec.default_config()
        self.assertIsNot(config.config.get("tcgen05_tvm_ffi_launch"), True)
        self.assertIsNot(config.config.get("tcgen05_flat_role_coordinates"), True)
        self.assertEqual(config.config["tcgen05_cluster_m"], 1)
        bound.set_config(config)
        out = bound(a, b)
        torch.testing.assert_close(out, torch.matmul(a, b), rtol=1e-2, atol=1e-1)

    def test_unaligned_stride_lhs_is_staged(self) -> None:
        """With the staging pass on, the 772-stride A is relaid out to aligned
        rows on the host (through the module's copy kernel), the operands
        prove TMA-able and the default config keeps the direct-entry seed."""
        a = torch.randn([8192, 772], device=DEVICE, dtype=torch.bfloat16)[:, :768]
        b = torch.randn([768, 1024], device=DEVICE, dtype=torch.bfloat16)
        bound = _ordinary_gemm.bind((a, b))
        spec = bound.config_spec
        self.assertTrue(spec.tcgen05.matmul_operands_tma_provable)
        self.assertTrue(seeds.full_tile_direct_entry_seed_eligible(spec.tcgen05))
        config = spec.default_config()
        code = bound.to_code(config)
        self.assertIn("a_staged = torch.empty((8192, 832)", code)
        self.assertIn("a = a_staged[:, :768]", code)
        bound.set_config(config)
        out = bound(a, b)
        torch.testing.assert_close(out, torch.matmul(a, b), rtol=1e-2, atol=1e-1)

    def test_m_major_lhs_uses_the_tma_pipeline_and_direct_entry_seed(self) -> None:
        """``x.T @ y`` stages its M-major A through TMA like a row-major A.

        It used to keep the scalar SMEM producer and lose the row-major GEMM's
        seeds, so its default config ran ~250x slower than the same GEMM on a
        row-major copy of ``x.T``.
        """
        x = torch.randn([2048, 1024], device=DEVICE, dtype=torch.bfloat16)
        b = torch.randn([2048, 1024], device=DEVICE, dtype=torch.bfloat16)
        a = x.T
        bound = _ordinary_gemm.bind((a, b))
        spec = bound.config_spec
        row_major_spec = _ordinary_gemm.bind((a.contiguous(), b)).config_spec
        self.assertEqual(
            seeds.full_tile_direct_entry_seed_eligible(spec.tcgen05),
            seeds.full_tile_direct_entry_seed_eligible(row_major_spec.tcgen05),
        )
        self.assertEqual(spec.default_config(), row_major_spec.default_config())
        a_major = re.compile(
            r"make_trivial_tiled_mma\([^,]+, [^,]+, cute\.nvgpu\.OperandMajorMode\.MN"
        )
        for config in (spec.default_config(), helion.Config(block_sizes=[128, 64, 64])):
            self.assertRegex(bound.to_code(config), a_major)
            bound.set_config(config)
            torch.testing.assert_close(
                bound(a, b), torch.matmul(a, b), rtol=1e-2, atol=1e-1
            )

    def test_k_major_b_block_n8_short_k_is_refused(self) -> None:
        """An 8-row stage of 32-byte K-major B rows cannot be one TMA box.

        CuTe splits it into one bulk copy per row at 32-byte shared offsets,
        which faults with a sticky misaligned-address error. The config must be
        refused at codegen instead (a wider K tile keeps the same B layout).
        """
        a = torch.randn([256, 256], device=DEVICE, dtype=torch.float16)
        b = torch.randn([256, 256], device=DEVICE, dtype=torch.float16).T
        bound = _ordinary_gemm.bind((a, b))
        with self.assertRaisesRegex(helion.exc.BackendUnsupported, "block_n=8"):
            bound.to_code(helion.Config(block_sizes=[64, 8, 16]))
        config = helion.Config(block_sizes=[64, 8, 32])
        self.assertIn("tcgen05", bound.to_code(config))
        bound.set_config(config)
        torch.testing.assert_close(
            bound(a, b), torch.matmul(a, b), rtol=1e-2, atol=1e-1
        )

    def test_reshape_view_lhs_keeps_direct_entry_seed(self) -> None:
        """A pointer-preserving host view keeps the direct-entry seed.

        ``broadcast_matmul`` flattens ``x`` with ``x.reshape([b * m, k])``;
        codegen proves the view's TMA descriptor through the input's recorded
        base alignment, and the bind-time proof must agree so the validated
        FFI default is kept and compiles.
        """
        x = torch.randn([16, 512, 768], device=DEVICE, dtype=torch.bfloat16)
        w = torch.randn([768, 1024], device=DEVICE, dtype=torch.bfloat16)
        bound = broadcast_matmul.bind((x, w))
        spec = bound.config_spec
        self.assertTrue(spec.tcgen05.matmul_operands_tma_provable)
        self.assertTrue(seeds.full_tile_direct_entry_seed_eligible(spec.tcgen05))
        config = spec.default_config()
        self.assertIs(config.config.get("tcgen05_tvm_ffi_launch"), True)
        self.assertIs(config.config.get("tcgen05_flat_role_coordinates"), True)
        bound.set_config(config)
        out = bound(x, w)
        torch.testing.assert_close(out, torch.matmul(x, w), rtol=1e-2, atol=1e-1)

    def _assert_output_destination_default_runs(
        self, out: torch.Tensor, *, tma_store_legal: bool
    ) -> None:
        a = torch.randn([8192, 768], device=DEVICE, dtype=torch.bfloat16)
        b = torch.randn([768, 1024], device=DEVICE, dtype=torch.bfloat16)
        bound = _make_ordinary_gemm_into().bind((a, b, out))
        spec = bound.config_spec
        self.assertEqual(spec.tcgen05.matmul_operands_tma_provable, tma_store_legal)
        self.assertEqual(
            seeds.full_tile_direct_entry_seed_eligible(spec.tcgen05), tma_store_legal
        )
        config = spec.default_config()
        self.assertEqual(
            config.config.get("tcgen05_tvm_ffi_launch") is True, tma_store_legal
        )
        self.assertEqual(
            config.config.get("tcgen05_flat_role_coordinates") is True,
            tma_store_legal,
        )
        _assert_default_output_tma_layout(
            bound, config, out, tma_store_legal=tma_store_legal
        )
        bound.set_config(config)
        result = bound(a, b, out)
        self.assertEqual(result.data_ptr(), out.data_ptr())
        self.assertEqual(result.stride(), out.stride())
        torch.testing.assert_close(result, torch.matmul(a, b), rtol=1e-2, atol=1e-1)

    def test_unaligned_output_stride_default_config_runs(self) -> None:
        """An under-aligned output must not select the TMA-store direct-entry seed.

        The 8192x768x1024 GEMM is shape-eligible for the flat-role / TVM-FFI
        seed and its A/B operands pass the TensorMap proof, but a 1028-element
        bf16 output row stride (2056 bytes) fails it for the destination, so
        codegen takes the SIMT store body and rejects the seed config. The
        default config has to fall back to a compiling config and produce
        correct results.
        """
        out = torch.empty([8192, 1028], device=DEVICE, dtype=torch.bfloat16)[:, :1024]
        self._assert_output_destination_default_runs(out, tma_store_legal=False)

    def test_n_major_output_default_config_runs(self) -> None:
        """An aligned N-major output keeps the TMA-store direct-entry seed.

        The ordinary GEMM stages its D tile column-major to match this
        destination, preserving its logical shape, pointer and strides.
        """
        out = torch.empty([1024, 8192], device=DEVICE, dtype=torch.bfloat16).t()
        self._assert_output_destination_default_runs(out, tma_store_legal=True)


@contextlib.contextmanager
def _blackwell_bind_patches() -> Iterator[None]:
    with (
        patch_cute_mma_support(),
        patch(
            "helion._compiler.cute.tcgen05.search_plan._cuda_num_sms_or_zero",
            return_value=132,
        ),
        patch.object(target_facts, "per_cta_smem_capacity_bytes", return_value=232448),
    ):
        yield


@onlyBackends(["cute"])
class TestCuteTcgen05DirectEntryTmaOutputProof(unittest.TestCase):
    """Bind-time output-destination proof on a patched Blackwell target."""

    def test_output_destination_gates_direct_entry_seed(self) -> None:
        a = torch.empty([8192, 768], device=DEVICE, dtype=torch.bfloat16)
        b = torch.empty([768, 1024], device=DEVICE, dtype=torch.bfloat16)
        for name, (out, tma_store_legal) in _output_destinations(
            8192, 1024, torch.bfloat16
        ).items():
            with self.subTest(output=name), _blackwell_bind_patches():
                bound = _make_ordinary_gemm_into().bind((a, b, out))
                spec = bound.config_spec
                self.assertEqual(
                    spec.tcgen05.matmul_operands_tma_provable, tma_store_legal
                )
                self.assertEqual(
                    seeds.full_tile_direct_entry_seed_eligible(spec.tcgen05),
                    tma_store_legal,
                )
                self.assertEqual(
                    CuteTcgen05ClusterM2FfiHeuristic.name in spec.autotuner_heuristics,
                    tma_store_legal,
                )
                self.assertEqual(len(_direct_entry_seeds(bound)), int(tma_store_legal))
                default_config = spec.default_config()
                default = default_config.config
                self.assertEqual(
                    default.get("tcgen05_tvm_ffi_launch") is True, tma_store_legal
                )
                _assert_default_output_tma_layout(
                    bound, default_config, out, tma_store_legal=tma_store_legal
                )

    def _single_mma_candidate(
        self, bound: helion.runtime.kernel.BoundKernel
    ) -> tuple[torch.fx.Node, _CuteMmaNode]:
        device_ir = bound.host_function.device_ir
        with bound.env, bound.host_function:
            candidates = [
                (node, candidate)
                for graph_info in device_ir.graphs
                for node in graph_info.graph.nodes
                if (candidate := analyze_cute_mma_node(node, device_ir=device_ir))
                is not None
            ]
        self.assertEqual(len(candidates), 1)
        return candidates[0]

    def _assert_output_proof_consulted(
        self, bound: helion.runtime.kernel.BoundKernel, *, consulted: bool
    ) -> None:
        """Whether the bind-time output proof evaluates the store destination.

        The kernels allocate their output, so the destination is aligned and
        the proof holds; forcing the destination check to fail shows whether
        the grouped form is exempt from it.
        """
        node, candidate = self._single_mma_candidate(bound)
        self.assertEqual(
            _tcgen05_grouped_rhs_keeps_store_protocol(candidate.operands.rhs),
            not consulted,
        )
        device_ir = bound.host_function.device_ir
        with bound.env, bound.host_function:
            self.assertTrue(
                _tcgen05_mma_output_tma_store_provable(
                    bound.env, node, candidate, device_ir.graphs
                )
            )
            with patch(
                "helion._compiler.cute.cute_mma._tcgen05_tma_destination_is_legal",
                return_value=False,
            ):
                self.assertEqual(
                    _tcgen05_mma_output_tma_store_provable(
                        bound.env, node, candidate, device_ir.graphs
                    ),
                    not consulted,
                )

    def test_shared_rhs_packed_group_keeps_output_proof(self) -> None:
        """The shared rank-2 RHS stores through the plain epilogue.

        Its RHS is grouped (a packed group over the shared weight) but not the
        rank-3 N,K-major form, so codegen proves its destination like a plain
        GEMM's; the bind-time proof must not exempt it.
        """
        with mock_cuda_unavailable():
            bound = _bind_shared_rhs_grouped(
                grouped_gemm_jagged.fn, _shared_rhs_grouped_inputs()
            )
        self.assertTrue(bound.config_spec.tcgen05.search_enabled)
        _node, candidate = self._single_mma_candidate(bound)
        rhs = candidate.operands.rhs
        self.assertTrue(rhs.rhs_is_grouped)
        self.assertFalse(rhs.rhs_rank3_grouped_nt)
        self.assertIsNotNone(rhs.rhs_packed_group)
        self.assertIsNone(rhs.rhs_segment_group)
        self.assertTrue(bound.config_spec.tcgen05.matmul_operands_tma_provable)
        self._assert_output_proof_consulted(bound, consulted=True)

    def test_rank3_nk_major_grouped_rhs_is_exempt_from_output_proof(self) -> None:
        """The rank-3 N,K-major grouped RHS keeps its own store protocol."""

        @helion.kernel(backend="cute", static_shapes=True)
        def grouped_worklist(
            a_packed: torch.Tensor, b_grouped: torch.Tensor, worklist: torch.Tensor
        ) -> torch.Tensor:
            m_total, k = a_packed.shape
            _groups, n, k2 = b_grouped.shape
            assert k == k2
            block_m = hl.register_block_size(256)
            block_n = hl.register_block_size(128)
            block_k = hl.register_block_size(64, 128)
            out = torch.empty(
                [m_total, n], dtype=a_packed.dtype, device=a_packed.device
            )
            for work_tile, tile_m, tile_n in hl.tile(
                [worklist.size(0), 256, n],
                block_size=[1, block_m, block_n],
            ):
                work_id = work_tile.begin
                group_id = worklist[work_id, 0]
                start = worklist[work_id, 1]
                valid_m = worklist[work_id, 2]
                store_m = worklist[work_id, 3]
                local_m = tile_m.index
                row = start + local_m
                acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
                for tile_k in hl.tile(k, block_size=block_k):
                    a_block = hl.load(
                        a_packed,
                        [row, tile_k],
                        extra_mask=(local_m < valid_m)[:, None],  # pyrefly: ignore[bad-index]
                    )
                    acc = torch.addmm(
                        acc, a_block, b_grouped[group_id, tile_n, tile_k].T
                    )
                hl.store(
                    out,
                    [row, tile_n],
                    acc.to(out.dtype),
                    extra_mask=(local_m < store_m)[:, None],  # pyrefly: ignore[bad-index]
                )
            return out

        groups, tiles_per_group = 4, 2
        a = torch.empty(
            (groups * tiles_per_group * 256, 128), device=DEVICE, dtype=torch.bfloat16
        )
        b = torch.empty((groups, 256, 128), device=DEVICE, dtype=torch.bfloat16)
        rows = [
            [group, (group * tiles_per_group + tile) * 256, 256, 256]
            for group in range(groups)
            for tile in range(tiles_per_group)
        ]
        worklist = torch.tensor(rows, device=DEVICE, dtype=torch.int32)
        with (
            patch_cute_mma_support(),
            patch(
                "helion._compiler.cute.autotune.heuristics.cute."
                "tcgen05_runtime_n_ptx_compatible",
                return_value=True,
            ),
            patch(
                "helion._compiler.cute.cutedsl_compat.check_cute_backend_requirements"
            ),
            patch(
                "helion._hardware.get_hardware_info",
                return_value=HardwareInfo(
                    device_kind="cuda",
                    hardware_name="NVIDIA B200",
                    runtime_version="12.8",
                    compute_capability="sm100",
                ),
            ),
        ):
            bound = grouped_worklist.bind((a, b, worklist))
        _node, candidate = self._single_mma_candidate(bound)
        self.assertTrue(candidate.operands.rhs.rhs_rank3_grouped_nt)
        self._assert_output_proof_consulted(bound, consulted=False)


if __name__ == "__main__":
    unittest.main()
