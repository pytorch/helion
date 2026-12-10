"""A grouped candidate the strict normalization rejects must not abort the search.

CPU-only (fake CUDA target): the grouped jagged kernel at the catalogue's s2
shape (10240 x 1024 x 1024 over 16 groups). Its default config normalizes
strictly; a search candidate carrying ``tcgen05_warp_register_reallocation=False``
on a row-union schedule (which has no static register profile) is rejected by
the strict normalization, repaired by the search's normalization, and answers
``has_compiled_config() == False`` instead of raising into the render-ahead
batch (the after4 grouped_gemm s2 failure).
"""

from __future__ import annotations

import random
from typing import TYPE_CHECKING

import pytest
import torch

from test._cute_grouped_gemm_split_sizes import _device_offsets_kernel
from test.cute_population_contracts import tcgen05_mma_support

import helion
from helion import exc
from helion._compiler.cute.backend import CuteBackend
from helion._compiler.cute.tcgen05_config.repair import (
    _fix_grouped_worklist_warp_choices,
)
from helion._testing import cpu_render_target
from helion._testing import import_example
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import with_index_type
from helion.autotuner.config_spec import ConfigSpec
from helion.autotuner.config_spec import NumThreadsSpec

grouped_gemm_jagged = import_example("grouped_gemm").grouped_gemm_jagged

if TYPE_CHECKING:
    from collections.abc import Generator

    from helion.runtime.kernel import BoundKernel

pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["cute"])]

ROW_UNION_KEY = "tcgen05_grouped_dense_row_union"
SCHEDULE_KEY = "tcgen05_grouped_row_union_schedule"
REALLOCATION_KEY = "tcgen05_warp_register_reallocation"


@pytest.fixture(scope="module", autouse=True)
def _cpu_only() -> Generator[None, None, None]:
    old_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    with cpu_render_target(mma_support=tcgen05_mma_support()):
        yield
    torch.set_num_threads(old_threads)


def _bound_s2() -> BoundKernel:
    m, n, k, groups = 10240, 1024, 1024, 16
    args = (
        torch.empty((m, k), dtype=torch.bfloat16),
        torch.empty((k, n), dtype=torch.bfloat16),
        torch.arange(groups + 1, dtype=torch.int32) * (m // groups),
    )
    kernel = helion.kernel(
        grouped_gemm_jagged.fn,
        backend="cute",
        static_shapes=False,
        autotune_effort="full",
        cute_segmented_matmul_tiling=True,
    )
    return kernel.bind(args)


# The after-sweep #3 s2 winner (row-union schedule nm_m256_n192_k64_clc), the
# config the catalogue's s2 search had landed on before the failure.
S2_WINNER = {
    "block_sizes": [128, 64, 128],
    "loop_orders": [[0, 1, 2]],
    "l2_groupings": [1],
    "cute_proven_bounds": False,
    "cute_pdl": False,
    "indexing": ["pointer", "pointer", "pointer", "tensor_descriptor", "pointer"],
    "pid_type": "persistent_interleaved",
    "tcgen05_cta_group": "auto",
    "tcgen05_cluster_m": 1,
    "tcgen05_cluster_n": 1,
    "tcgen05_ab_stages": 2,
    "tcgen05_acc_stages": 2,
    "tcgen05_c_stages": 2,
    "tcgen05_num_epi_warps": 4,
    "tcgen05_l2_swizzle_size": 1,
    "tcgen05_batch_raster": "batch_fastest",
    "tcgen05_grouped_dense_row_union": True,
    "tcgen05_grouped_row_union_schedule": "nm_m256_n192_k64_clc",
    "tcgen05_ab_startup_prefill": True,
    "tcgen05_c_store_mode": "normal",
    "tcgen05_strategy": "role_local_monolithic",
    "tcgen05_layout_strategy": "default",
    "tcgen05_warp_spec_mma_warps": 1,
    "tcgen05_warp_spec_ab_load_warps": 1,
    "tcgen05_warp_spec_epi_load_warps": 0,
    "tcgen05_warp_spec_scheduler_warps": 0,
    "tcgen05_warp_spec_c_input_warps": 0,
    "tcgen05_warp_spec_store_warps": 0,
    "tcgen05_warp_spec_register_decrease": 120,
    "tcgen05_warp_spec_register_increase": 256,
    "tcgen05_consumer_regs": 256,
    "tcgen05_persistence_model": "static_persistent",
    "cute_min_blocks_per_mp": 1,
    "cute_collective_mma": False,
    "cute_collective_native_seeded": False,
    "cute_collective_tmem_seed": False,
    "cute_collective_tmem_a": False,
    "cute_collective_copy": "scalar",
    "cute_collective_compute": "warp",
    "cute_vector_widths": [1, 1, 1, 1],
    "cute_lane_layouts": ["blocked", "blocked", "blocked", "blocked"],
}


def test_default_config_normalizes_and_a_rejected_candidate_does_not_raise() -> None:
    bound = _bound_s2()
    with bound.env:
        spec = bound.config_spec
        default = spec.default_config()
        # the default config carries no register profile knob and normalizes
        normalized = spec.normalized_config(default)
        assert REALLOCATION_KEY not in normalized.config
        assert bound.has_compiled_config(default) is False
        # the s2 winner itself normalizes
        winner = spec.normalized_config(helion.Config(**S2_WINNER))
        assert winner.config[SCHEDULE_KEY] == "nm_m256_n192_k64_clc"
        # a candidate the search can draw from it: the register profile knob's
        # False value on a row-union schedule, which has no static profile
        candidate = helion.Config(**{**S2_WINNER, REALLOCATION_KEY: False})
        with pytest.raises(exc.InvalidConfig, match="warp_register_reallocation"):
            spec.normalized_config(candidate)
        # the search's normalization repairs it by dropping the knob
        repaired = dict(candidate.config)
        spec.normalize(repaired, _fix_invalid=True)
        assert REALLOCATION_KEY not in repaired
        # and asking whether it is compiled is a plain "no", not an abort
        assert bound.has_compiled_config(candidate) is False


def test_grouped_one_cta_policies_follow_the_repaired_cluster() -> None:
    bound = _bound_s2()
    with bound.env:
        spec = bound.config_spec
        # The default 224-row source tile is only implemented for a pair.
        # A neighbor independently sampled a single CTA with its register
        # policy and its grid multiplier, which only a single CTA runs.
        sampled = {
            "block_sizes": [256, 128, 64],
            "pid_type": "persistent_interleaved",
            "tcgen05_grouped_mode": "worklist_nm",
            "tcgen05_cluster_m": 1,
            "num_sm_multiplier": 2,
            REALLOCATION_KEY: False,
        }
        repaired = dict(sampled)
        spec.normalize(repaired, _fix_invalid=True)
        assert repaired["tcgen05_cluster_m"] == 2
        assert REALLOCATION_KEY not in repaired
        assert repaired.get("num_sm_multiplier", 1) == 1
        spec.normalized_config(helion.Config.from_dict(repaired))
        with pytest.raises(exc.InvalidConfig, match="warp_register_reallocation"):
            spec.normalized_config(
                helion.Config.from_dict({**repaired, REALLOCATION_KEY: False})
            )
        with pytest.raises(exc.InvalidConfig, match="grid multipliers"):
            spec.normalized_config(
                helion.Config.from_dict({**repaired, "num_sm_multiplier": 2})
            )
        # The 32-row source tile keeps the single CTA, and both with it.
        kept = sampled | {"tcgen05_grouped_worklist_source_m_tile": 32}
        spec.normalize(kept, _fix_invalid=True)
        assert kept["tcgen05_cluster_m"] == 1
        assert kept[REALLOCATION_KEY] is False and kept["num_sm_multiplier"] == 2
        spec.normalized_config(helion.Config.from_dict(kept))


def test_native_worklist_and_flat_warp_have_independent_thread_choices() -> None:
    args = (
        torch.empty((128, 256), dtype=torch.bfloat16),
        torch.empty((8, 256, 256), dtype=torch.bfloat16),
        torch.arange(9, dtype=torch.int32) * 16,
    )
    bound = cpu_bind(with_index_type(_device_offsets_kernel), args)
    spec = bound.config_spec
    assert spec.tcgen05.grouped_warp_mma_search_supported
    gen = spec.create_config_generation()
    native = spec.compiler_seed_configs[0]
    assert native["tcgen05_grouped_mode"] == "worklist_nm"
    control = gen.unflatten(gen.flatten(native))
    polluted = helion.Config.from_dict(
        native.config
        | {
            "num_threads": [128, 0, 0],
            "cute_collective_mma": True,
            "cute_collective_static_layouts": True,
        }
    )
    assert gen.unflatten(gen.flatten(polluted)) == control
    assert not control.get("num_threads") and not control.get("cute_collective_mma")
    assert not control.get("cute_collective_static_layouts")
    with pytest.raises(exc.BackendUnsupported, match="MMA pipeline was not admitted"):
        bound.to_code(polluted)
    with pytest.raises(exc.InvalidConfig):
        gen.strict_config_pair(polluted)

    # A source-compatible explicit flag did not replace the native MMA;
    # an invalid flag or a static layout without a collective still fails.
    alias = helion.Config.from_dict(native.config | {"cute_collective_mma": True})
    assert bound.to_code(alias) == bound.to_code(native)
    for conflicting in (
        {"cute_collective_mma": "invalid"},
        {"cute_collective_static_layouts": True, "cute_collective_mma": False},
    ):
        with pytest.raises(exc.InvalidConfig, match="cute_collective"):
            spec.normalized_config(helion.Config.from_dict(native.config | conflicting))

    warp = next(c for c in spec.compiler_seed_configs if c.get("cute_collective_mma"))
    flat, transferred = gen.strict_config_pair(warp)
    assert gen.unflatten(flat) == transferred
    assert transferred["num_threads"] == [4, 32, 1]
    assert "MmaF16BF16Op(" in bound.to_code(transferred)

    # A warp launch is one coherent tile, thread layout and flat PID. Random
    # coordinates keep the native and SIMT defaults: drawn independently,
    # the thread counts and the collective only produce programs that codegen
    # refuses (K lanes without a launch dimension, a collective under a
    # persistent walk).
    rng_state = random.getstate()
    try:
        random.seed(20261125)
        for _ in range(24):
            sampled = gen.unflatten(gen.random_flat())
            assert not sampled.get("cute_collective_mma")
            assert not any(sampled.get("num_threads", []))
    finally:
        random.setstate(rng_state)


def test_native_thread_repair_keeps_other_block_owners() -> None:
    spec = ConfigSpec(
        backend=CuteBackend(),
        target_device_capability=(10, 0),
        device=torch.device("cpu"),
        num_sm=148,
    )
    state = spec.tcgen05
    state.matmul_block_ids = (2, 4, 5)
    state.grouped_warp_mma_search_supported = True
    spec.cute_pointwise_region_block_ids = frozenset({4})
    # The N slot also runs pointwise; the K slot has a second block owner.
    # Neither is exclusively owned by the grouped contraction.
    for index in (4, 2, 5, 7):
        slot = NumThreadsSpec(block_id=index, size_hint=128)
        if index == 5:
            slot.block_ids.append(8)
        spec.num_threads.append(slot)
    sampled: dict[str, object] = {
        "tcgen05_grouped_mode": "worklist_nm",
        "num_threads": [8, 32, 4, 16],
    }
    _fix_grouped_worklist_warp_choices(state, sampled)
    assert sampled["num_threads"] == [8, 0, 4, 16]
