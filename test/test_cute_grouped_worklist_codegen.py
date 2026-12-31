"""CPU-only grouped worklist code generation and legality checks."""

from __future__ import annotations

import pytest
import torch

import helion
from helion._compiler.autotuner_heuristics import compiler_seed_configs
from helion._compiler.cute import cute_mma
from helion._compiler.host_function import HostFunction
from helion._testing import TestCase
from helion._testing import cpu_render_target
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import forbid_cuda_work
from helion._testing.cute_codegen import mock_cuda_unavailable
from helion._testing.cute_codegen import tcgen05_mma_support
from helion._testing.cute_codegen import tcgen05_target
from helion._testing.cute_dense_tcgen05 import wrapper_plans
from helion._testing.cute_grouped_gemm import _grouped_offsets_k64
from helion._testing.cute_grouped_gemm import _unsupported_k_loop
from helion._testing.cute_grouped_gemm import fresh_grouped_offsets_k64
from helion._testing.cute_grouped_gemm import grouped_ab_k_args
from helion._testing.cute_grouped_gemm import grouped_ab_k_config
from helion._testing.cute_grouped_gemm import grouped_d_shift_args
from helion._testing.cute_grouped_gemm import grouped_d_shift_config
from helion._testing.cute_launcher import MARSHALLED_STEPS
from helion._testing.cute_launcher import marshalled_launch
from helion.exc import BackendUnsupported
from helion.exc import InvalidConfig
from helion.runtime.cute.launch_descriptor import CuteLaunchDescriptor

pytestmark = pytest.mark.cpu_only


def _sm107_offset_gemm(
    *,
    check_launchers: bool = False,
    n: int = 1536,
    k: int = 2048,
    dtype: torch.dtype = torch.bfloat16,
    offset_dtype: torch.dtype = torch.int32,
    shift: int = 0,
    offset_stride: int = 1,
    smem: int = 232448,
    capability: tuple[int, int] = (10, 7),
):
    rows = 2048
    args = (
        torch.empty(rows * k + shift, dtype=dtype)[shift:].reshape(rows, k),
        torch.empty((16, n, k), dtype=dtype),
        (torch.arange(17, dtype=offset_dtype) * 128).repeat_interleave(offset_stride)[
            ::offset_stride
        ],
    )
    with cpu_render_target(
        capability=capability,
        num_sm=212,
        fake_device_sm_count=212,
        smem_capacity_bytes=smem,
        mma_support=tcgen05_mma_support(),
    ):
        bound = fresh_grouped_offsets_k64(torch.int32)._bind_isolated(args)
        # A direct call, as tests and tools make, ranks the bind's seeds
        # with no host function current.
        host = bound.host_function
        assert host is not None and not HostFunction.has_current()
        direct = compiler_seed_configs(bound.env, host.device_ir)
        spec = bound.config_spec
        assert direct == spec.compiler_seed_configs
        default = spec.default_config()
        if not check_launchers:
            return spec, []
        assert default.get("tcgen05_grouped_mode") == "worklist_nm"
        generation = spec.create_config_generation()
        seeds = [
            pair
            for pair in generation.seed_flat_config_pairs()
            if pair[1].get("tcgen05_grouped_mode") == "worklist_nm"
        ]
        assert generation.transfer_seed(default) == seeds[0]
        fields = generation._key_to_flat_indices
        (tile_k,), _ = fields["tcgen05_grouped_ab_tile_k"]
        (cluster_m,), _ = fields["tcgen05_cluster_m"]
        plans = {}
        for flat, config in seeds:
            depth = config["tcgen05_ab_stages"]
            explicit = grouped_ab_k_config(1, stages=depth)
            if depth in (4, 6):
                explicit.config.pop("tcgen05_grouped_ab_tile_k")
            assert generation.transfer_seed(explicit) == (flat, config)
            source = bound.to_code(config)
            if not plans:
                assert bound.to_code(default) == source == bound.to_code(explicit)
            plans[config] = wrapper_plans(source)
            # Fusing a deep ring must shrink it to fit shared memory.
            # A CTA pair can hold one more K128 stage than a single CTA.
            tile = explicit.get("tcgen05_grouped_ab_tile_k")
            flipped = 128 if tile is None else None
            for physical, cluster in ((tile, 2), (flipped, 1), (flipped, 2)):
                neighbor = list(flat)
                neighbor[tile_k], neighbor[cluster_m] = physical, cluster
                other = generation.unflatten(neighbor)
                assert other.get("tcgen05_grouped_mode") == "worklist_nm"
                assert other.get("tcgen05_grouped_ab_tile_k") == physical
                assert other.get("tcgen05_cluster_m") == cluster
                limit = 3 if cluster == 1 else 4
                assert other.get("tcgen05_ab_stages") == (
                    min(depth, limit) if physical == 128 else depth
                )
                # Both unfused seeds reach the same repaired K128 rings.
                if other not in plans:
                    plans[other] = wrapper_plans(bound.to_code(other))
        return spec, list(plans.values())


@pytest.fixture(scope="module")
def sm107_offset_example():
    return _sm107_offset_gemm(check_launchers=True)


@pytest.mark.parametrize(
    "n,k,smem,depths",
    [
        (1536, 2048, 232448, (6, 4, 2)),
        (1024, 512, 232448, (2,)),
        (1536, 896, 232448, (2,)),
        # Six stages: 213888 bytes of arrays, 36 of padding between them as ptxas lays
        # them out, and 1024 that every seed leaves.
        (1536, 1024, 214948, (6, 4, 2)),
        (1536, 1024, 214947, (4, 2)),
        (1536, 8192, 232448, (6, 4, 2)),
    ],
)
def test_sm107_offset_worklist_default(
    sm107_offset_example, n: int, k: int, smem: int, depths: tuple[int, ...]
) -> None:
    spec, _ = (
        sm107_offset_example
        if (n, k, smem) == (1536, 2048, 232448)
        else _sm107_offset_gemm(n=n, k=k, smem=smem)
    )
    default = spec.default_config()
    assert default.get("tcgen05_grouped_mode") == "worklist_nm"
    assert default.get("tcgen05_cluster_m") == 1
    assert default.get("tcgen05_grouped_ab_tile_k") == (128 if depths[0] == 2 else None)
    assert default.get("tcgen05_ab_stages") == depths[0]
    assert (
        tuple(
            config["tcgen05_ab_stages"]
            for _, config in spec.create_config_generation().seed_flat_config_pairs()
            if config.get("tcgen05_grouped_mode") == "worklist_nm"
        )
        == depths
    )
    assert default.block_sizes == [256, 128, 64]
    assert spec.autotune_reference_config().get("tcgen05_grouped_mode") is None
    assert spec.compiler_default_config in spec.compiler_seed_configs


def test_sm107_offset_worklist_holds_layout_dtype(
    sm107_offset_example,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _, schedules = sm107_offset_example
    assert len(schedules) == 10
    launch = marshalled_launch(monkeypatch)
    offsets = torch.arange(17, dtype=torch.int32) * 128
    for plans in schedules:
        ((position, dtype),) = CuteLaunchDescriptor.of(plans).held_layouts
        assert dtype == "torch.int32"
        prefix = (None,) * position
        assert launch(plans, (*prefix, offsets)) == MARSHALLED_STEPS
        with pytest.raises(BackendUnsupported, match="compiled for torch.int32"):
            launch(plans, (*prefix, offsets.long()))


def test_sm107_offset_worklist_shared_search_fields(sm107_offset_example) -> None:
    compact, _ = sm107_offset_example
    strided, _ = _sm107_offset_gemm(offset_stride=2)
    assert compact.compiler_default_config is not None
    assert strided.compiler_default_config is None
    assert compact.structural_fingerprint() == strided.structural_fingerprint()
    for spec in (compact, strided):
        generation = spec.create_config_generation()
        assert (
            generation.unflatten(generation.default_flat()).get("tcgen05_grouped_mode")
            is None
        )
        for key in ("tcgen05_grouped_mode", "tcgen05_grouped_worklist_source_m_tile"):
            assert spec._flat_fields()[key].search_choices == (None,)


def _assert_sm107_offset_worklist_declined(**options) -> None:
    spec, _ = _sm107_offset_gemm(**options)
    assert spec.default_config().get("tcgen05_grouped_mode") is None
    assert not any(
        c.get("tcgen05_grouped_mode") == "worklist_nm"
        for c in spec.compiler_seed_configs
    )


@pytest.mark.parametrize(
    "options",
    [
        {"dtype": torch.float16},
        {"n": 1440},
        {"k": 192},
        {"shift": 1},
        {"offset_dtype": torch.int64},
        {"offset_stride": 2},
        {"smem": 65536},
        {"capability": (10, 6)},
    ],
)
def test_sm107_offset_worklist_declines_unsupported_inputs(options) -> None:
    _assert_sm107_offset_worklist_declined(**options)


def test_sm107_offset_worklist_declines_refused_launches(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The planner refuses physical K128 under a forced non-tcgen05 MMA, and
    # the launch refuses a tensor on another device than the offsets. The
    # generic default compiles in both cases, so keep it.
    with monkeypatch.context() as forced:
        forced.setenv("HELION_CUTE_MMA_IMPL", "universal")
        _assert_sm107_offset_worklist_declined()
    with monkeypatch.context() as elsewhere:
        # (``test_cute_operand_row_view`` covers the fact on a second device)
        elsewhere.setattr(
            cute_mma, "_row_view_tensors_on_one_device", lambda env, host: False
        )
        _assert_sm107_offset_worklist_declined()


@pytest.mark.parametrize("variant", [1, 2, 3, 5])
def test_noncanonical_k_loops_cannot_request_physical128(variant: int) -> None:
    with forbid_cuda_work(), tcgen05_target(), mock_cuda_unavailable():
        args = (*grouped_ab_k_args(), variant)
        bound = cpu_bind(_unsupported_k_loop, args)
        assert not bound.config_spec._cute_tcgen05_config.grouped_ab_k_fusion_supported
        with pytest.raises((InvalidConfig, BackendUnsupported)):
            bound.to_code(grouped_ab_k_config(2))


@pytest.mark.parametrize("variant", [1, 2, 3, 5])
def test_noncanonical_reductions_cannot_request_bounded_d_shift(variant: int) -> None:
    with forbid_cuda_work(), tcgen05_target(), mock_cuda_unavailable():
        args = (*grouped_d_shift_args("fp32", torch.int32), variant)
        bound = cpu_bind(_unsupported_k_loop, args)
        assert not bound.config_spec._cute_tcgen05_config.grouped_d_shift_supported
        with pytest.raises((InvalidConfig, BackendUnsupported)):
            bound.to_code(grouped_d_shift_config("mn"))


class TestRoleLocalGroupedRenders(TestCase):
    def test_p2_panel_raster(self) -> None:
        pytest.importorskip("cutlass.cute")
        # The MN orientation with an L2 swizzle: the scheduler warp walks M,N
        # panels and publishes the panel-local index.
        config = helion.Config(
            block_sizes=[256, 128, 64],
            l2_groupings=[1],
            loop_orders=[[0, 1, 2]],
            num_stages=7,
            num_warps=8,
            pid_type="persistent_interleaved",
            tcgen05_cluster_m=2,
            tcgen05_cluster_n=1,
            tcgen05_ab_stages=13,
            tcgen05_acc_stages=2,
            tcgen05_c_stages=2,
            tcgen05_num_epi_warps=4,
            tcgen05_consumer_regs=256,
            tcgen05_grouped_mode="worklist_nm",
            tcgen05_grouped_worklist_orientation="mn",
            tcgen05_grouped_worklist_source_m_tile=128,
            tcgen05_grouped_worklist_mma_n=128,
            tcgen05_grouped_d_shift=True,
            tcgen05_grouped_full_allocation_a=True,
            tcgen05_l2_swizzle_size=4,
        )
        args = (
            torch.empty((2048, 2048), dtype=torch.bfloat16),
            torch.empty((16, 1536, 2048), dtype=torch.bfloat16),
            torch.arange(17, dtype=torch.int32) * 128,
        )
        with cpu_render_target(mma_support=tcgen05_mma_support()):
            bound = cpu_bind(_grouped_offsets_k64, args)
            code = bound.to_code(config, output_origin_lines=False)
        self.assertIn("tcgen05_grouped_panel_local_index", code)
        self.assertIn("StaticPersistentGroupTileScheduler.create", code)
        self.assertIn("tcgen05_role_local_0_valid", code)
        self.assertExpectedJournal(code)
