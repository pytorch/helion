"""CPU admission/codegen proofs for exact tiles within non-power-of-two shapes.

Also covers the paired TMA K-tail protocol and target-specific native proofs.
"""

from __future__ import annotations

import ast
from dataclasses import replace
import itertools
import os
import re
from types import SimpleNamespace
from typing import TYPE_CHECKING
from typing import cast
from unittest.mock import patch

import pytest
import torch

import helion
from helion import exc
from helion._compiler.cute import cute_epilogue
from helion._compiler.cute.autotune.heuristics.cute import (
    CuteTcgen05ThreadLocalEpilogueHeuristic,
)
from helion._compiler.cute.autotune.heuristics.cute_tcgen05_default import (
    CuteTcgen05DefaultTileHeuristic,
)
from helion._compiler.cute.autotune.heuristics.cute_tcgen05_schedule import (
    CuteTcgen05ScheduleHeuristic,
)
from helion._compiler.cute.aux_tensor import stages_through_epi_tma_ring
from helion._compiler.cute.dense_gemm import prove_dense_gemm_facts
from helion._compiler.cute.one_cta_pipeline import prove_one_cta_pipeline_facts
from helion._compiler.cute.tcgen05.search_plan import tcgen05_shape_rejected
from helion._compiler.cute.tcgen05_config import _TWO_CTA_PERSISTENT_PID_VETO
from helion._compiler.cute.tcgen05_config import facts
from helion._compiler.cute.tcgen05_config import repair
from helion._compiler.cute.tcgen05_config import seeds
from helion._compiler.cute.tcgen05_config import smem
from helion._compiler.cute.tcgen05_config import surface
from helion._compiler.cute.tcgen05_constants import (
    TCGEN05_BATCHED_ONE_K_TILE_SEED_AB_STAGES,
)
from helion._compiler.cute.tcgen05_constants import (
    TCGEN05_BATCHED_ONE_ROW_TILE_SEED_AB_STAGES,
)
from helion._compiler.cute.tcgen05_constants import TCGEN05_CLC_SEARCH_SCHED_STAGE_COUNT
from helion._compiler.cute.tcgen05_constants import TCGEN05_LARGE_BN_PROOF_BLOCK_SIZES
from helion._compiler.cute.tcgen05_constants import TCGEN05_LARGE_BN_PROOF_CLUSTER_M
from helion._compiler.cute.tcgen05_constants import TCGEN05_LARGE_BN_PROOF_CONFIG_KEY
from helion._compiler.cute.tcgen05_constants import TCGEN05_LARGE_BN_PROOF_PID_TYPE
from helion._compiler.cute.tcgen05_constants import TCGEN05_LARGE_BN_PROOF_PROBLEM_SHAPE
from helion._compiler.cute.tcgen05_constants import TCGEN05_LARGE_BN_PROOF_STAGE_CONFIGS
from helion._compiler.cute.tcgen05_constants import TCGEN05_TWO_CTA_SEED_L2_GROUPING
from helion._compiler.cute.tcgen05_constants import tcgen05_tma_store_run
from helion._compiler.cute.tcgen05_schedule_facts import Tcgen05FullTileScheduleFacts
from helion._compiler.cute.tcgen05_schedule_facts import analyze_native_gemm
from helion._compiler.cute.tcgen05_schedule_facts import full_tile_schedule_supported
from helion._compiler.cute.tcgen05_schedule_facts import native_tma_schedule_supported
from helion._compiler.cute.tcgen05_schedule_facts import (
    paired_k_tail_schedule_supported,
)
from helion._compiler.cute.tcgen05_schedule_facts import prove_full_tile_schedule_facts
from helion._testing import import_example
from helion._testing import patch_target_facts
from helion._testing import skipUnlessBackends
from helion._testing.cute_aux import epilogue_gemm
from helion._testing.cute_aux import rank_two_aux
from helion._testing.cute_aux import two_residual_aux
from helion._testing.cute_codegen import forbid_cuda_work
from helion._testing.cute_codegen import full_and_edge_store_bodies
from helion._testing.cute_dense_tcgen05 import atomic_output_mm
from helion._testing.cute_dense_tcgen05 import batched_gemm
from helion._testing.cute_dense_tcgen05 import bf16_mm_args
from helion._testing.cute_dense_tcgen05 import bias_mm_into
from helion._testing.cute_dense_tcgen05 import bind_bmm
from helion._testing.cute_dense_tcgen05 import blackwell_capability
from helion._testing.cute_dense_tcgen05 import clustered_edge_config
from helion._testing.cute_dense_tcgen05 import cpu_codegen_target
from helion._testing.cute_dense_tcgen05 import extra_store_mm
from helion._testing.cute_dense_tcgen05 import gb300_target
from helion._testing.cute_dense_tcgen05 import plain_mm
from helion._testing.cute_dense_tcgen05 import plain_mm_into
from helion._testing.cute_dense_tcgen05 import promoted_bias_mm_into
from helion._testing.cute_dense_tcgen05 import relu_mm
from helion._testing.cute_dense_tcgen05 import scale_bias_mm_into
from helion._testing.cute_dense_tcgen05 import scaled_args
from helion._testing.cute_dense_tcgen05 import scaled_bmm_args
from helion._testing.cute_dense_tcgen05 import scaled_bmm_into
from helion._testing.cute_dense_tcgen05 import scaled_mm
from helion._testing.cute_dense_tcgen05 import user_bound_mm
from helion._testing.cute_dense_tcgen05 import vector_scaled_mm
from helion._testing.cute_dense_tcgen05 import without_product_tile_default
from helion._testing.cute_dense_tcgen05 import wrapper_plans
from helion._testing.cute_inductor_epilogues import INDUCTOR_EPILOGUES
from helion._testing.cute_inductor_epilogues import dropout_mm_into
from helion._testing.cute_inductor_epilogues import gelu_tanh_grad_mm_into
from helion._testing.cute_inductor_epilogues import inductor_epilogue_args
from helion.autotuner.config_generation import ConfigGeneration
from helion.exc import InvalidConfig
import helion.language as hl
from helion.runtime.cute.launcher import _append_cute_wrapper_plan

if TYPE_CHECKING:
    from collections.abc import Iterator

    from helion import Config
    from helion.autotuner.config_spec import ConfigSpec
    from helion.runtime.kernel import BoundKernel
    from helion.runtime.kernel import Kernel


CPU_DEVICE = "cpu"

pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["cute"])]


@pytest.fixture(autouse=True)
def _cpu_codegen() -> Iterator[None]:
    with cpu_codegen_target(), forbid_cuda_work():
        yield


def _bind(shape: tuple[int, int, int]) -> BoundKernel:
    return vector_scaled_mm._bind_isolated(scaled_args(*shape))


@pytest.mark.parametrize("capability", ((10, 0), (10, 3)))
@pytest.mark.parametrize(
    ("shape", "tile", "cluster_m"),
    (
        ((128, 5120, 2880), (128, 128, 64), 1),
        ((4096, 2880, 4096), (128, 64, 128), 1),
        ((256, 2048, 4096), (128, 128, 128), 2),
    ),
)
def test_exact_tile_is_reachable_and_emits_native_pipeline(
    shape: tuple[int, int, int],
    tile: tuple[int, int, int],
    cluster_m: int,
    capability: tuple[int, int],
) -> None:
    with blackwell_capability(capability):
        bound = _bind(shape)
        spec = bound.config_spec
        state = spec._cute_tcgen05_config
        assert spec.target_device_capability == capability
        assert state.full_tile_schedule_facts is not None
        assert "persistent_interleaved" in spec.allowed_pid_types
        config = helion.Config(
            block_sizes=list(tile),
            pid_type="persistent_interleaved",
            tcgen05_cluster_m=cluster_m,
            tcgen05_cluster_n=1,
            tcgen05_ab_stages=2,
        )
        with bound.env:
            generator = ConfigGeneration(spec)
            _flat, canonical = generator.canonicalize_flat(generator.flatten(config))
            assert canonical.block_sizes == list(tile)
            assert canonical.config["pid_type"] == "persistent_interleaved"
            assert canonical.config["tcgen05_cluster_m"] == cluster_m
            seed_configs = seeds.full_tile_schedule_seed_configs(state)
            assert seed_configs
            assert all(
                repair._full_tile_schedule_config_supported(state, seed.config)
                for seed in seed_configs
            )
        source = bound.to_code(config)
        # The search-normalized schedule emits the same kernel.
        assert bound.to_code(canonical) == source
    assert "PipelineTmaUmma.create" in source or "make_tma_umma_pipeline(" in source
    assert "PipelineTmaStore.create" in source
    assert "StaticPersistentTileScheduler.create" in source
    assert f"CtaGroup.{'TWO' if cluster_m == 2 else 'ONE'}" in source


def _paired_fp8_config() -> helion.Config:
    return helion.Config(
        block_sizes=[128, 128, 128],
        tcgen05_cta_group="two",
        tcgen05_cluster_m=2,
        tcgen05_cluster_n=1,
        pid_type="persistent_blocked",
        tcgen05_ab_stages=13,
        tcgen05_c_stages=2,
        tcgen05_acc_stages=2,
    )


@pytest.mark.parametrize(
    "capability", (None, (9, 0), (10, 1), (10, 7), (11, 0), (12, 0))
)
def test_other_capability_cannot_reuse_native_proofs(
    capability: tuple[int, int] | None,
) -> None:
    """The native FP8 schedule proofs are limited to SM100 and SM103."""
    bound = scaled_mm._bind_isolated(scaled_args(256, 2048, 4096))
    spec = bound.config_spec
    state = spec._cute_tcgen05_config
    paired = _paired_fp8_config().config

    def proofs() -> tuple[object, ...]:
        gemm = analyze_native_gemm(bound.env, bound.host_function.device_ir)
        return (
            prove_full_tile_schedule_facts(gemm),
            prove_one_cta_pipeline_facts(bound.env, gemm),
            prove_dense_gemm_facts(gemm),
            seeds._paired_pipeline_parameters(state, paired),
        )

    # Positive control: the native target proves every family.
    assert None not in proofs()
    with patch.object(spec, "target_device_capability", capability):
        assert proofs() == (None, None, None, None)


def test_sm107_dense_gemm_search_reaches_the_swapped_pair() -> None:
    # 16 x 19 tiles on 106 SM pairs instead of 16 x 16 full tiles. Both
    # take three waves, with fewer idle pairs at physical width 224.
    kernel = import_example("matmul").matmul
    args = tuple(torch.empty(4096, 4096, dtype=torch.bfloat16) for _ in range(2))
    with patch_target_facts(capability=(10, 7), num_sm=212, matmul_num_sm=212):
        bound = kernel._bind_isolated(args)
        spec = bound.config_spec
        assert spec.tcgen05.swapped_dense_gemm_facts is not None
        assert spec.compiler_default_config is None
        default = spec.default_config()
        assert default == spec.autotune_reference_config()
        assert default.block_sizes == [256, 256, 64]
        assert not default.get("tcgen05_tile_n")
        generation = spec.create_config_generation(
            overrides=kernel.settings.autotune_config_overrides
        )
        winner = next(
            seed
            for seed in spec.compiler_seed_configs
            if seed.get("tcgen05_tile_n") == 224
            and seed.get("tcgen05_swap_ab")
            and seed.get("l2_groupings") == [1]
        )
        pair = generation.transfer_seed(winner)
        assert pair is not None
        assert pair in generation.seed_flat_config_pairs()
        config = pair[1]
        assert config["tcgen05_tile_n"] == 224
        assert config["tcgen05_swap_ab"] is True
        assert config["tcgen05_cluster_m"] == 2
        assert config["tcgen05_ab_stages"] == 7
        assert config["l2_groupings"] == [1]
        source = bound.to_code(config)
        assert "CtaGroup.TWO" in source
        assert "make_smem_layout_a(tiled_mma, (256, 224, 64)" in source

        # The 6656-row product nearly fills four waves at width 256. It
        # wants no swap but must still share the autotune_multi layout.
        def other(m: int, transpose: bool = False) -> ConfigSpec:
            a = torch.empty(m, 4096, dtype=torch.bfloat16)
            b = args[1].T if transpose else args[1]
            return kernel._bind_isolated((a, b)).config_spec

        straight = other(6656)
        assert straight.tcgen05.swapped_dense_gemm_facts is None
        for peer in (straight, other(6144), other(4096, transpose=True)):
            assert peer.structural_fingerprint() == spec.structural_fingerprint()
        with pytest.raises(InvalidConfig, match="tcgen05_swap_ab"):
            straight.normalized_config(config)
        # Non-whole rows already have a different surface. They must
        # continue to agree with one another.
        edge = other(6655)
        assert edge.tcgen05.dense_gemm_facts is None
        assert edge.structural_fingerprint() == other(4080).structural_fingerprint()


@pytest.mark.parametrize("case", ["fp16", "n_tail", "k_tail", "transposed", "relu"])
def test_sm107_dense_gemm_search_requires_plain_bf16_full_tiles(case: str) -> None:
    dtype = torch.float16 if case == "fp16" else torch.bfloat16
    n = 496 if case == "n_tail" else 512
    k = 480 if case == "k_tail" else 512
    a = torch.empty(512, k, dtype=dtype)
    b = torch.empty(k, n, dtype=dtype)
    kernel = relu_mm if case == "relu" else import_example("matmul").matmul
    with patch_target_facts(capability=(10, 7)):
        bound = kernel._bind_isolated((a, b.T if case == "transposed" else b))
        assert analyze_native_gemm(bound.env, bound.host_function.device_ir) is None
        assert bound.config_spec.tcgen05.dense_gemm_facts is None


@pytest.mark.parametrize("disabled", (False, True))
def test_registration_is_idempotent_even_without_heuristic_seeds(
    disabled: bool,
) -> None:
    kernel = helion.kernel(
        vector_scaled_mm.fn,
        backend="cute",
        static_shapes=True,
        autotune_effort="none",
        disable_autotuner_heuristics=disabled,
    )
    bound = kernel._bind_isolated(scaled_args(128, 5120, 2880))
    state = bound.config_spec._cute_tcgen05_config
    assert state.full_tile_schedule_facts is not None
    previous = (state.full_tile_schedule_facts, bound.config_spec.allowed_pid_types)
    CuteTcgen05ScheduleHeuristic.register_facts(
        bound.env, bound.host_function.device_ir
    )
    assert (
        state.full_tile_schedule_facts,
        bound.config_spec.allowed_pid_types,
    ) == previous
    if disabled:
        assert not bound.config_spec.compiler_seed_configs


def test_unaligned_operand_does_not_restore_persistence() -> None:
    shape = (128, 5120, 2880)
    args = list(scaled_args(*shape))
    storage = torch.empty(shape[0] * shape[2] + 1, dtype=torch.float8_e4m3fn)
    args[0] = storage[1:].view(shape[0], shape[2])
    # Disable host staging to exercise the unstaged unaligned-base TMA refusal.
    unstaged = helion.kernel(
        vector_scaled_mm.fn,
        backend="cute",
        static_shapes=True,
        cute_stage_unaligned_operands=False,
    )
    state = unstaged._bind_isolated(tuple(args)).config_spec._cute_tcgen05_config
    assert not state.matmul_operands_tma_provable
    assert state.full_tile_schedule_facts is None


def test_extra_output_keeps_original_admission() -> None:
    args = scaled_args(128, 5120, 2880)
    state = extra_store_mm._bind_isolated(args[:2]).config_spec._cute_tcgen05_config
    assert state.full_tile_schedule_facts is None


@pytest.mark.parametrize(
    ("shape", "tile"),
    (
        ((128, 5120, 2880), (128, 128, 128)),
        ((4096, 2880, 4096), (128, 128, 128)),
    ),
)
def test_new_persistent_search_does_not_admit_tail_samples(
    shape: tuple[int, int, int], tile: tuple[int, int, int]
) -> None:
    bound = _bind(shape)
    with bound.env:
        generator = ConfigGeneration(bound.config_spec)
        config = helion.Config(
            block_sizes=list(tile),
            pid_type="persistent_interleaved",
            tcgen05_cluster_m=1,
            tcgen05_cluster_n=1,
            tcgen05_ab_stages=2,
        )
        _flat, canonical = generator.canonicalize_flat(generator.flatten(config))
        assert canonical.config["pid_type"] == "flat"


@pytest.mark.parametrize(
    ("tile", "cluster_m", "cluster_n"),
    (
        ((128, 128, 128), 1, 1),  # K tail.
        ((256, 128, 64), 2, 1),  # M tail.
        ((128, 128, 64), 2, 2),  # Unproved multicast topology.
        ((128, 64, 64), 2, 1),  # Unproved narrow paired instruction.
        ((128, 128, 0), 1, 1),
        ((128, 128, 64), True, 1),
    ),
)
def test_common_predicate_rejects_unproved_schedules(
    tile: tuple[int, int, int], cluster_m: int, cluster_n: int
) -> None:
    facts = Tcgen05FullTileScheduleFacts(
        (0, 1, 2), (128, 5120, 2880), torch.float8_e4m3fn
    )
    assert not full_tile_schedule_supported(
        facts, tile, cluster_m=cluster_m, cluster_n=cluster_n
    )


def _unregistered_full_tile(
    *reasons: str | None,
) -> tuple[BoundKernel, Tcgen05FullTileScheduleFacts]:
    """Undo the full-tile registration, then veto both persistent pid types."""
    bound = _bind((128, 5120, 2880))
    state = bound.config_spec._cute_tcgen05_config
    facts = state.full_tile_schedule_facts
    assert facts is not None
    state.full_tile_schedule_facts = None
    state.full_tile_restored_pid_types = ()
    state.full_tile_added_pairing = False
    for pid in ("persistent_interleaved", "persistent_blocked"):
        for reason in reasons:
            bound.config_spec.disallow_pid_type(pid, reason=reason)
    return bound, facts


def _assert_owned_veto_is_lifted() -> None:
    """Positive control: registration lifts the CuTe-owned veto alone."""
    bound, schedule_facts = _unregistered_full_tile(_TWO_CTA_PERSISTENT_PID_VETO)
    state = bound.config_spec._cute_tcgen05_config
    facts.register_full_tile_schedule_facts(state, schedule_facts)
    assert state.full_tile_schedule_facts == schedule_facts
    assert "persistent_interleaved" in bound.config_spec.allowed_pid_types


def test_unrelated_pid_restriction_is_not_resurrected() -> None:
    _assert_owned_veto_is_lifted()
    bound, schedule_facts = _unregistered_full_tile("another loop forbids persistence")
    state = bound.config_spec._cute_tcgen05_config
    facts.register_full_tile_schedule_facts(state, schedule_facts)
    assert state.full_tile_schedule_facts is None
    assert "persistent_interleaved" not in bound.config_spec.allowed_pid_types


@pytest.mark.parametrize("second_reason", (None, "another loop forbids persistence"))
def test_later_independent_pid_veto_is_not_hidden_by_first_reason(
    second_reason: str | None,
) -> None:
    _assert_owned_veto_is_lifted()
    bound, schedule_facts = _unregistered_full_tile(
        _TWO_CTA_PERSISTENT_PID_VETO, second_reason
    )
    for pid in ("persistent_interleaved", "persistent_blocked"):
        assert (
            bound.config_spec.disallowed_pid_type_reasons[pid]
            == _TWO_CTA_PERSISTENT_PID_VETO
        )
        assert bound.config_spec.disallowed_pid_type_causes[pid] == {
            _TWO_CTA_PERSISTENT_PID_VETO,
            second_reason,
        }
    state = bound.config_spec._cute_tcgen05_config
    facts.register_full_tile_schedule_facts(state, schedule_facts)
    assert state.full_tile_schedule_facts is None
    assert "persistent_interleaved" not in bound.config_spec.allowed_pid_types
    assert "persistent_blocked" not in bound.config_spec.allowed_pid_types


# Search and codegen preserve the existing paired TMA K-tail protocol.


@pytest.mark.parametrize("shape", ((128, 5120, 2880), (256, 512, 576)))
def test_paired_k_tail_survives_search_and_emits_tma(
    shape: tuple[int, int, int],
) -> None:
    bound = _bind(shape)
    state = bound.config_spec._cute_tcgen05_config
    facts = state.full_tile_schedule_facts
    assert facts is not None and facts.rhs_k_major
    config = helion.Config(
        block_sizes=[128, 128, 128],
        pid_type="persistent_interleaved",
        tcgen05_cluster_m=2,
        tcgen05_cluster_n=1,
        tcgen05_ab_stages=2,
    )
    with bound.env:
        generation = ConfigGeneration(bound.config_spec)
        _flat, canonical = generation.canonicalize_flat(generation.flatten(config))
        assert canonical.block_sizes == config.block_sizes
        assert canonical.config["pid_type"] == "persistent_interleaved"
        assert canonical.config["tcgen05_cluster_m"] == 2
        seed_configs = seeds.full_tile_schedule_seed_configs(state)
        assert any(
            seed.block_sizes == config.block_sizes
            and seed.config["tcgen05_cluster_m"] == 2
            for seed in seed_configs
        )
    source = bound.to_code(canonical)
    # The split-barrier-init prologue builds the pipeline through the runtime
    # helper instead of the DSL constructor.
    assert "PipelineTmaUmma.create" in source or "make_tma_umma_pipeline(" in source
    assert "PipelineTmaStore.create" in source
    assert "StaticPersistentTileScheduler.create" in source
    assert "CtaGroup.TWO" in source


@pytest.mark.parametrize(
    ("shape", "tile", "cluster_m", "cluster_n", "rhs_k_major"),
    (
        ((128, 5120, 2880), (128, 128, 128), 1, 1, True),
        ((128, 5120, 2880), (128, 128, 128), 2, 2, True),
        ((128, 5120, 2880), (128, 128, 128), 2, 1, False),
        ((128, 5120, 64), (128, 128, 128), 2, 1, True),
        ((128, 5120, 128), (128, 128, 128), 2, 1, True),
        ((128, 5120, 2880), (256, 128, 128), 2, 1, True),
        ((128, 5168, 2880), (128, 128, 128), 2, 1, True),
        ((128, 5120, 2880), (128, 64, 128), 2, 1, True),
        ((128, 5120, 2880), (128, 128, 0), 2, 1, True),
        ((128, 5120, 65568), (128, 128, 128), 2, 1, True),
    ),
)
def test_unproved_k_tail_schedules_stay_excluded(
    shape: tuple[int, int, int],
    tile: tuple[int, int, int],
    cluster_m: int,
    cluster_n: int,
    rhs_k_major: bool,
) -> None:
    facts = Tcgen05FullTileScheduleFacts(
        (0, 1, 2), shape, torch.float8_e4m3fn, rhs_k_major=rhs_k_major
    )
    assert not paired_k_tail_schedule_supported(
        facts, tile, cluster_m=cluster_m, cluster_n=cluster_n
    )


def test_k_tail_does_not_widen_other_instruction_families() -> None:
    facts = Tcgen05FullTileScheduleFacts(
        (0, 1, 2), (128, 5120, 2880), torch.float8_e4m3fn, rhs_k_major=True
    )
    assert native_tma_schedule_supported(
        facts, (128, 128, 128), cluster_m=2, cluster_n=1
    )
    for dtype in (torch.float16, torch.bfloat16, torch.float32):
        assert not native_tma_schedule_supported(
            replace(facts, dtype=dtype), (128, 128, 128), cluster_m=2, cluster_n=1
        )


@helion.kernel(backend="cute")
def _addmm_mm(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    m, k = x.size()
    _, n = y.size()
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], y[tile_k, tile_n])
        out[tile_m, tile_n] = acc.to(x.dtype)
    return out


@helion.kernel(backend="cute")
def _relu_mm(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    m, k = x.size()
    _, n = y.size()
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], y[tile_k, tile_n])
        out[tile_m, tile_n] = torch.relu(acc).to(x.dtype)
    return out


def _plain_bind(
    m: int, n: int, k: int, dtype: torch.dtype = torch.bfloat16
) -> BoundKernel:
    return plain_mm._bind_isolated(
        (torch.empty((m, k), dtype=dtype), torch.empty((n, k), dtype=dtype).T)
    )


def _k_block_max(bound: BoundKernel) -> int:
    fragments = facts._matmul_block_fragments(bound.config_spec._cute_tcgen05_config)
    assert fragments is not None
    return fragments[2].high


@pytest.mark.parametrize(
    ("bias", "one_cta_pid_type"),
    ((False, "persistent_interleaved"), (True, "flat")),
    ids=("plain", "bias"),
)
def test_output_edge_admits_two_cta_pairs_and_the_one_cta_tiles_of_a_plain_product(
    bias: bool, one_cta_pid_type: str
) -> None:
    """Ragged M, whole K: persistent and CtaGroup.TWO search on 64-deep K tiles.

    A plain product's one-CTA persistent kernel clips the last rows of M as the
    pairs do. One whose epilogue reads a tensor does not run ragged-M tiles (the
    host multi-tile guard; only N-edge tiles take the one-CTA partial-output
    store), so the search flattens its partial-tile samples while the
    two-CTA pairs keep their persistent schedule.
    """
    m, n, k = 1000, 4096, 2880
    a, b, out = bf16_mm_args(m, n, k)
    with gb300_target(), forbid_cuda_work():
        bound = (
            bias_mm_into._bind_isolated((a, b, torch.empty(n, dtype=b.dtype), out))
            if bias
            else plain_mm_into._bind_isolated((a, b, out))
        )
    state = bound.config_spec._cute_tcgen05_config
    assert "persistent_interleaved" in bound.config_spec.allowed_pid_types
    constraints = state.cluster_m2_search_constraints
    assert constraints is not None and not constraints.allow_edge_k_tail_family
    assert state.output_edge_persistent_admitted
    assert _k_block_max(bound) == 64
    # the FFI direct-entry seed assumes whole 256x256 tiles
    assert not seeds.full_tile_direct_entry_seed_eligible(state)
    one_cta = {
        "block_sizes": [128, 256, 64],
        "pid_type": "persistent_interleaved",
        "tcgen05_cluster_m": 1,
    }
    repair._fix_cluster_m1_persistent_search_config(state, one_cta)
    assert one_cta["pid_type"] == one_cta_pid_type
    pair = {
        "block_sizes": [256, 256, 64],
        "pid_type": "persistent_interleaved",
        "tcgen05_cluster_m": 2,
    }
    repair._fix_cluster_m1_persistent_search_config(state, pair)
    assert pair["pid_type"] == "persistent_interleaved"


@pytest.mark.parametrize(
    ("shape", "dtype"),
    (
        # Ragged M below the 256-row pair tile.
        ((16, 14336, 4096), torch.bfloat16),
        # Ragged in both M and N with a K tail: the edge + K-tail family.
        ((3000, 3000, 3000), torch.bfloat16),
        # Ragged in both M and N over an M whole in 64-row one-CTA tiles: the
        # one-CTA N-edge family's persistent schedules.
        ((3008, 3000, 3072), torch.bfloat16),
        # FP8 keeps its exact-tile restoration.
        ((1000, 4096, 2880), torch.float8_e4m3fn),
    ),
)
def test_output_edge_admission_excludes_unpaired_and_one_cta_double_edges(
    shape: tuple[int, int, int], dtype: torch.dtype
) -> None:
    bound = _plain_bind(*shape, dtype=dtype)
    assert not bound.config_spec._cute_tcgen05_config.output_edge_persistent_admitted


def test_output_edge_admits_double_edge_whole_k_pairs() -> None:
    """bf16 1000x2880x4096 is ragged in both M and N with whole K tiles, and no
    one-CTA tile height divides M, so no persistent one-CTA schedule runs it:
    the 256-row pairs take it, their TMA store clipping both edges. On GB300
    the flat one-CTA winner ran 0.64 of cuBLAS; the default 256x160 pair (one
    wave of 72 pairs, 160 dividing N) ran 1.03."""
    bound = _plain_bind(1000, 2880, 4096)
    state = bound.config_spec._cute_tcgen05_config
    assert state.output_edge_persistent_admitted
    assert state.cluster_m2_search_constraints is not None
    config = bound.config_spec.default_config()
    assert config.config["tcgen05_cluster_m"] == 2
    assert config.config["tcgen05_tile_n"] == 160
    assert "CtaGroup.TWO, (256, 160)" in bound.to_code(config)


def test_double_edge_without_pairs_keeps_the_one_cta_m_ceiling() -> None:
    """bf16 200x1000x4096 is a double edge of 32 128x64 pairs, under the
    quarter-wave gate: with no pair to run it, the flat pipeline takes it at
    the planner's one-CTA M ceiling, which a double edge keeps unless its
    pairs run it."""
    bound = _plain_bind(200, 1000, 4096)
    state = bound.config_spec._cute_tcgen05_config
    assert state.cluster_m2_search_constraints is None
    fragments = facts._matmul_block_fragments(state)
    assert fragments is not None
    assert fragments[0].high == 128


def test_single_m_edge_without_pairs_keeps_256_rows() -> None:
    """bf16 1000x128x2880 (four pairs, under the quarter-wave gate) keeps the
    256-row M ceiling: an M-contiguous A that TMA cannot load (cp.async-A,
    M = 1002) runs a flat 256-row tile as two 128-row MMAs, and the repair
    projects a TMA kernel's flat 256-row sample to 128 rows."""
    k_major_b = torch.empty((128, 2880), dtype=torch.bfloat16).T
    for lhs, rows in (
        (torch.empty((1000, 2880), dtype=torch.bfloat16), 128),
        (torch.empty((2880, 1002), dtype=torch.bfloat16).T, 256),
    ):
        bound = plain_mm._bind_isolated((lhs, k_major_b))
        spec = bound.config_spec
        state = spec._cute_tcgen05_config
        assert state.cluster_m2_search_constraints is None
        fragments = facts._matmul_block_fragments(state)
        assert fragments is not None
        assert fragments[0].high == 256
        config = helion.Config(
            **{
                **spec.default_config().config,
                "block_sizes": [256, 128, 64],
                "pid_type": "flat",
                "tcgen05_cluster_m": 1,
                "tcgen05_cluster_n": 1,
                "tcgen05_cta_group": "auto",
            }
        )
        spec.normalize(config, _fix_invalid=True)
        assert config.config["block_sizes"][0] == rows
        assert "tiled_mma" in bound.to_code(config)


def test_flat_one_cta_samples_keep_128_rows() -> None:
    """A flat one-CTA sample runs 128 rows at most: two 128-row subtiles per
    CTA run only on the pairs (or the cp.async-A kernel), and a flat 256-row
    sample renders the SIMT fallback with no MMA."""
    bound = _plain_bind(1000, 2304, 2048)
    spec = bound.config_spec
    config = helion.Config(
        **{
            **spec.default_config().config,
            "block_sizes": [256, 128, 64],
            "pid_type": "flat",
            "tcgen05_cluster_m": 1,
            "tcgen05_cluster_n": 1,
            "tcgen05_cta_group": "auto",
        }
    )
    spec.normalize(config, _fix_invalid=True)
    assert config.config["block_sizes"][0] == 128
    assert "tiled_mma" in bound.to_code(config)


def test_one_wave_pairs_run_over_an_output_edge_m() -> None:
    """bf16 1000x2304x2048: its 36 256x256 pairs are under the quarter-wave
    gate (152 // 4), but 72 256x128 pairs fill one wave, one per SM pair (the
    144 CTAs cuBLAS launches), and their TMA store clips the partial last M
    tile. On GB300 the flat one-CTA winner ran 0.77 of cuBLAS, the seeded
    256x128 pair 0.97."""
    bound = _plain_bind(1000, 2304, 2048)
    state = bound.config_spec._cute_tcgen05_config
    constraints = state.cluster_m2_search_constraints
    assert constraints is not None
    assert constraints.allow_one_wave_tiles and constraints.one_wave_only
    narrow = [
        seed
        for seed in bound.config_spec.compiler_seed_configs
        if seed.config.get("tcgen05_cluster_m") == 2
        and seed.config["block_sizes"][:2] == [256, 128]
        and not seed.config.get("tcgen05_tile_n")
    ]
    assert narrow
    assert "CtaGroup.TWO, (256, 128)" in bound.to_code(narrow[0])


def test_search_tries_clipped_widths_the_seeds_leave_out() -> None:
    """bf16 1000x4096x2880: one wave of 76 clipped 256x224 pairs is 11% ahead
    of 64 256x256 pairs by the wave model (it measured 10% ahead on GB300).
    The seeds, which the autotune-off default picks among, take a clipped
    width from a 15% lead; the search tries it."""
    bound = _plain_bind(1000, 4096, 2880)
    state = bound.config_spec._cute_tcgen05_config
    assert 224 in facts._dense_aligned_n_widths(state)
    assert all(
        seed.config.get("tcgen05_tile_n") != 224
        for seed in seeds.dense_aligned_n_seed_configs(state)
    )


def test_n_edge_cluster_n_seeds_take_one_n_cluster() -> None:
    """4096x1000x4096 with an N-major B: the CtaGroup.TWO seeds' cluster_n=2
    variants (L2 grouped, or with a scheduler warp) fall outside the proved
    N-edge multicast schedule, which codegen requires; normalization takes
    them to one N cluster, and they render."""
    with patch(
        "helion._compiler.cute.tcgen05.search_plan._cuda_num_sms_or_zero",
        return_value=148,
    ):
        bound = plain_mm._bind_isolated(
            (
                torch.empty((4096, 4096), dtype=torch.bfloat16),
                torch.empty((4096, 1000), dtype=torch.bfloat16),
            )
        )
        spec = bound.config_spec
        generation = spec.create_config_generation()
        paired = [
            generation.unflatten(generation.flatten(seed))
            for seed in spec.compiler_seed_configs
            if seed.config.get("tcgen05_cluster_n") == 2
        ]
        assert paired
        assert all(seed.config["tcgen05_cluster_n"] == 1 for seed in paired)
        bound.to_code(paired[0])


def test_k_cap_applies_only_where_whole_k_tiles_admit_persistence() -> None:
    """200x1000x2880 is ragged in both M and N: no persistent schedule, no cap."""
    capped = _plain_bind(1000, 4096, 2880)
    uncapped = _plain_bind(200, 1000, 2880)
    assert _k_block_max(capped) == 64
    assert _k_block_max(uncapped) > 64


def test_m_edge_two_cta_ab6_keeps_tma_store_and_drains_after_dealloc() -> None:
    """1000x4096x2880 bf16 at 2x1 256x256x64 ab=6 keeps the TMA-store epilogue.

    The arena (192 KiB AB ring, 32 KiB (128, 64) C ring and the barriers) fits
    the opt-in capacity, which the AB-gate-budget check refused, and the two-CTA
    teardown frees TMEM before draining the bulk stores.
    """
    bound = plain_mm._bind_isolated(
        (
            torch.empty((1000, 2880), dtype=torch.bfloat16),
            torch.empty((4096, 2880), dtype=torch.bfloat16).T,
        )
    )
    source = bound.to_code(
        helion.Config(
            block_sizes=[256, 256, 64],
            pid_type="persistent_interleaved",
            tcgen05_cluster_m=2,
            tcgen05_cluster_n=1,
            tcgen05_ab_stages=6,
            tcgen05_c_stages=2,
        )
    )
    assert "'kind': 'tcgen05_d_tma'" in source
    assert "'ab_stage_count': 6" in source
    assert "cute.copy(tcgen05_tma_store_atom" in source
    assert source.count("tcgen05_c_pipeline.producer_tail()") == 1
    assert source.rindex("tcgen05_tmem_allocator.free(") < source.index(
        "tcgen05_c_pipeline.producer_tail()"
    )


def _default_with_sms(shape: tuple[int, int, int], num_sms: int) -> helion.Config:
    with patch(
        "helion._compiler.cute.tcgen05.search_plan._cuda_num_sms_or_zero",
        return_value=num_sms,
    ):
        return _plain_bind(*shape).config_spec.default_config()


def test_default_tile_one_cta_tile_quantizes_m_into_whole_waves() -> None:
    """25216 rows: 197 one-CTA 128x256 rows of tiles fill 4 waves of 148 SMs;
    the 256-row pair tile leaves a fifth, nearly empty wave."""
    config = _default_with_sms((25216, 768, 3072), 148)
    assert config.block_sizes == [128, 256, 64]
    assert config.config["tcgen05_cluster_m"] == 1
    assert config.config["pid_type"] == "persistent_interleaved"


def test_default_tile_pair_replaces_ffi_on_a_partial_wave() -> None:
    """8192x768x3072: 96 FFI pair tiles are 1.3 waves; the aligned-N 192-wide
    pair (128 tiles, under two waves; 0.95 -> 1.03 of cuBLAS against the
    256x128 pair) wins, with the FFI controls off and the grouped raster for
    its several waves."""
    config = _default_with_sms((8192, 768, 3072), 148)
    assert config.block_sizes == [256, 256, 64]
    assert config.config["tcgen05_tile_n"] == 192
    assert config.config["tcgen05_cluster_m"] == 2
    assert not config.config.get("tcgen05_tvm_ffi_launch")
    assert config.config.get("tcgen05_layout_strategy") == "default"
    assert config.config["l2_groupings"] == [TCGEN05_TWO_CTA_SEED_L2_GROUPING]


def test_default_tile_counts_partial_tiles() -> None:
    """1000x2560x2048: 40 256x256 pair tiles counting the partial last row.
    30 whole ones fell below the quarter-wave gate: only the one-wave tiles,
    which need whole M tiles, stayed on, no two-CTA seed survived and the GEMM
    defaulted to the flat 128x16 kernel (0.11 of cuBLAS). Counted, the
    256x256 families seed again, and one wave of 64 aligned-N 256x160 pairs
    (0.93) beats one of 40 256x256 pairs (0.72) as the default."""
    with patch(
        "helion._compiler.cute.tcgen05.search_plan._cuda_num_sms_or_zero",
        return_value=148,
    ):
        bound = _plain_bind(1000, 2560, 2048)
        state = bound.config_spec._cute_tcgen05_config
        constraints = state.cluster_m2_search_constraints
        assert constraints is not None and not constraints.one_wave_only
        with bound.env:
            assert any(
                seed.config.get("block_sizes") == [256, 256, 64]
                for seed in seeds.autotune_seed_configs(state)
            )
        config = bound.config_spec.default_config()
    assert config.block_sizes == [256, 256, 64]
    assert config.config["tcgen05_tile_n"] == 160
    assert config.config["pid_type"] == "persistent_interleaved"


def test_default_tile_keeps_the_256x128_pair() -> None:
    """8192x1408x3072 seeds no aligned-N width (none divides 1408 or clears
    the clipped widths' gain), so the default stays the 256x128 pair."""
    config = _default_with_sms((8192, 1408, 3072), 148)
    assert config.block_sizes == [256, 128, 64]
    assert not config.config.get("tcgen05_tile_n")


def test_default_tile_mn_major_b_takes_192() -> None:
    """MN-major B seeds only the 192-wide aligned-N pair (whole 64-byte
    swizzle rows): 20008x768x2048 defaults to it."""
    with patch(
        "helion._compiler.cute.tcgen05.search_plan._cuda_num_sms_or_zero",
        return_value=148,
    ):
        bound = plain_mm._bind_isolated(
            (
                torch.empty((20008, 2048), dtype=torch.bfloat16),
                torch.empty((2048, 768), dtype=torch.bfloat16),
            )
        )
        config = bound.config_spec.default_config()
    assert config.block_sizes == [256, 256, 64]
    assert config.config["tcgen05_tile_n"] == 192


def test_default_tile_k_major_b_leaves_widths_under_128() -> None:
    """K-major B at 16384x960x1024 seeds the 96- and 192-wide aligned-N
    pairs; a width under 128 is no candidate of the wave-quantized default
    (the 96 pair ran 40-42 us against 38), so it takes the 192 pair."""
    with patch(
        "helion._compiler.cute.tcgen05.search_plan._cuda_num_sms_or_zero",
        return_value=148,
    ):
        bound = plain_mm._bind_isolated(
            (
                torch.empty((16384, 1024), dtype=torch.bfloat16),
                torch.empty((960, 1024), dtype=torch.bfloat16).T,
            )
        )
        config = bound.config_spec.default_config()
    assert config.block_sizes == [256, 256, 64]
    assert config.config["tcgen05_tile_n"] == 192


def test_default_tile_mn_major_b_skips_widths_off_whole_swizzle_rows() -> None:
    """MN-major B at 8008x2560x4096: each CTA's 80-column (160-byte) half of
    the 160-wide pair's B rows is not a whole 64-byte swizzle row, so the
    default stays the 256x256 pair (the 160 pair ran 0.74 of cuBLAS)."""
    with patch(
        "helion._compiler.cute.tcgen05.search_plan._cuda_num_sms_or_zero",
        return_value=148,
    ):
        bound = plain_mm._bind_isolated(
            (
                torch.empty((8008, 4096), dtype=torch.bfloat16),
                torch.empty((4096, 2560), dtype=torch.bfloat16),
            )
        )
        config = bound.config_spec.default_config()
    assert config.block_sizes == [256, 256, 64]
    assert "tcgen05_tile_n" not in config.config


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _three_f32_rows_residual_mm(
    a: torch.Tensor,
    b: torch.Tensor,
    r0: torch.Tensor,
    r1: torch.Tensor,
    r2: torch.Tensor,
    residual: torch.Tensor,
    out: torch.Tensor,
) -> None:
    """``acc`` plus three FP32 rows and a residual."""
    m, k = a.shape
    n = b.shape[1]
    for rows, cols in hl.tile((m, n)):
        acc = hl.zeros((rows, cols), dtype=torch.float32)
        for inner in hl.tile(k):
            acc = torch.addmm(acc, a[rows, inner], b[inner, cols])
        acc = acc + r0[cols] + r1[cols] + r2[cols] + residual[rows, cols]
        out[rows, cols] = acc.to(out.dtype)


def test_rows_past_the_arena_keep_the_split_store() -> None:
    """Three FP32 rows (3 KiB of a 256-wide tile) do not fit beside a
    256x256 ab=6 pair: the output-edge kernel keeps the full tiles on the
    TMA store and the fringe tiles on the SIMT store, the residual read on
    both."""
    m, n, k = 8192, 9536, 768
    row = torch.empty((n,), dtype=torch.float32)
    with patch(
        "helion._compiler.cute.tcgen05.search_plan._cuda_num_sms_or_zero",
        return_value=148,
    ):
        bound = _three_f32_rows_residual_mm._bind_isolated(
            (
                torch.empty((m, k), dtype=torch.bfloat16),
                torch.empty((k, n), dtype=torch.bfloat16),
                row,
                row,
                row,
                torch.empty((m, n), dtype=torch.bfloat16),
                torch.empty((m, n), dtype=torch.bfloat16),
            )
        )
        config = bound.config_spec.default_config()
        config.config.update(
            block_sizes=[256, 256, 64],
            pid_type="persistent_interleaved",
            tcgen05_persistence_model="static_persistent",
            tcgen05_cluster_m=2,
            tcgen05_ab_stages=6,
            tcgen05_c_stages=2,
            tcgen05_aux_load_placement="post_acc_wait",
        )
        code = bound.to_code(config)
    assert "tcgen05_tma_store_atom" in code
    assert "cute.nvgpu.CopyR2GOp()" in code


@pytest.mark.parametrize(
    "shape",
    (
        # 32 x 38 pair tiles: 17 per CTA pair
        (8192, 9536, 768),
        # 32 x 9: 4 per pair
        (8192, 2112, 768),
        # 26 tiles per pair, two K tiles
        (4096, 30000, 128),
        # 6 tiles per pair, two K tiles
        (32768, 576, 128),
    ),
)
def test_default_tile_output_edge_bias_takes_the_partial_output_store(
    shape: tuple[int, int, int],
) -> None:
    """An output-edge bias default stores every tile through TMA at any tile
    count (``post_acc_wait`` at the seed's ring, the row staged per tile,
    one tile ahead, through a predicated copy) instead of keeping fringe
    tiles, or every tile, on the SIMT store: Inductor corpus + bias on B200,
    of the ATen GEMM, 32768x576x192 0.50 -> 1.02, 25216x2304x768 0.69 ->
    1.02, 4096x30000x128 0.79 -> 0.90 (1.06 with the row one tile ahead)."""
    m, n, k = shape
    with patch(
        "helion._compiler.cute.tcgen05.search_plan._cuda_num_sms_or_zero",
        return_value=148,
    ):
        bound = bias_mm_into._bind_isolated(
            (
                torch.empty((m, k), dtype=torch.bfloat16),
                torch.empty((k, n), dtype=torch.bfloat16),
                torch.empty((n,), dtype=torch.bfloat16),
                torch.empty((m, n), dtype=torch.bfloat16),
            )
        )
        config = bound.config_spec.default_config()
        code = bound.to_code(config)
    assert config.block_sizes == [256, 256, 64]
    assert config.config["tcgen05_aux_load_placement"] == "post_acc_wait"
    assert config.config["tcgen05_ab_stages"] == 6
    assert "pred=tcgen05_aux_rowvec_smem_0_pf_pred_row_lookahead)" in code
    assert "tcgen05_tma_store_atom" in code
    assert "cute.nvgpu.CopyR2GOp()" not in code


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _three_row_mm(
    a: torch.Tensor,
    b: torch.Tensor,
    r0: torch.Tensor,
    r1: torch.Tensor,
    r2: torch.Tensor,
    out: torch.Tensor,
) -> None:
    """``acc`` plus three unpromoted BF16 rows."""
    m, k = a.shape
    n = b.shape[1]
    for rows, cols in hl.tile((m, n)):
        acc = hl.zeros((rows, cols), dtype=torch.float32)
        for inner in hl.tile(k):
            acc = torch.addmm(acc, a[rows, inner], b[inner, cols])
        acc = acc + r0[cols] + r1[cols] + r2[cols]
        out[rows, cols] = acc.to(out.dtype)


def test_rows_without_a_second_slot_keep_the_synchronous_copy() -> None:
    """Three BF16 rows fit beside a 256x256 ab=6 pair in one slot each (1.5
    KiB of stages: every tile stays on the partial-output TMA store) but not
    in the two slots of the one-tile-ahead copy (3 KiB), so the epilogue
    copies them at the top of each tile instead."""
    m, n, k = 8192, 9536, 768
    row = torch.empty((n,), dtype=torch.bfloat16)
    with patch(
        "helion._compiler.cute.tcgen05.search_plan._cuda_num_sms_or_zero",
        return_value=148,
    ):
        bound = _three_row_mm._bind_isolated(
            (
                torch.empty((m, k), dtype=torch.bfloat16),
                torch.empty((k, n), dtype=torch.bfloat16),
                row,
                row,
                row,
                torch.empty((m, n), dtype=torch.bfloat16),
            )
        )
        config = bound.config_spec.default_config()
        values = config.config
        bm, bn, bk = cast("list[int]", values["block_sizes"])
        fits = [
            smem.partial_output_row_stage_fits(
                bound.config_spec._cute_tcgen05_config,
                values,
                bm=bm,
                bn=bn,
                bk=bk,
                cluster_m=cast("int", values["tcgen05_cluster_m"]),
                ab_stages=cast("int", values["tcgen05_ab_stages"]),
                c_stages=cast("int", values["tcgen05_c_stages"]),
                slots=slots,
            )
            for slots in (1, 2)
        ]
        code = bound.to_code(config)
    assert values["block_sizes"] == [256, 256, 64]
    assert values["tcgen05_cluster_m"] == 2
    assert values["tcgen05_ab_stages"] == 6
    assert fits == [True, False]
    assert "cute.nvgpu.CopyR2GOp()" not in code
    assert "row_lookahead" not in code
    assert "pred=tcgen05_aux_rowvec_pred_0" in code


def test_partial_output_rows_load_one_tile_ahead() -> None:
    """On the persistent partial-output store the epilogue role loads its
    staged rows one tile ahead: a lookahead copy of its tile scheduler issues
    the next tile's ``cp.async`` row copies (one group per tile, two rows
    here) into the other of two SMEM slots before this tile waits for its own
    (``cp.async.wait_group 1``); the epilogue barrier then publishes them,
    without a fence. A flat walk (one tile per CTA) has nothing to load
    ahead."""
    with patch(
        "helion._compiler.cute.tcgen05.search_plan._cuda_num_sms_or_zero",
        return_value=148,
    ):
        m, n, k = 2048, 3000, 128
        bound = scale_bias_mm_into._bind_isolated(
            (
                torch.empty((m, k), dtype=torch.bfloat16),
                torch.empty((k, n), dtype=torch.bfloat16),
                torch.empty((n,), dtype=torch.bfloat16),
                torch.empty((n,), dtype=torch.bfloat16),
                torch.empty((m, n), dtype=torch.bfloat16),
            )
        )
        spec = bound.config_spec
        config = spec.default_config()
        # Two promoted 16-bit lookahead rows + FP32 promotion buffers need
        # 4 KiB, which exceeds ab_stages=6 spare SMEM on 256x256.
        config.config["tcgen05_ab_stages"] = 5
        code = bound.to_code(config)
        flat = helion.Config(
            **{
                **config.config,
                "pid_type": "flat",
                "block_sizes": [128, 256, 64],
                "tcgen05_cluster_m": 1,
            }
        )
        spec.normalize(flat, _fix_invalid=True)
        flat_code = bound.to_code(flat)
    assert config.config["pid_type"] == "persistent_interleaved"
    # two rows, each issued ahead of the loop and at the top of every tile
    assert code.count("cute.nvgpu.cpasync.CopyG2SOp()") == 4
    assert code.count("cute.arch.cp_async_commit_group()") == 2
    assert code.count("cute.arch.cp_async_wait_group(1)") == 1
    assert code.count("make_layout((2, 256), stride=(256, 1))") == 2
    assert code.count("tcgen05_tma_store_role_tile % cutlass.Int32(2), None]") == 2
    assert "fence_acq_rel_cta" not in code
    assert flat.config["pid_type"] == "flat"
    assert "row_lookahead" not in flat_code
    assert "cp_async" not in flat_code


def test_long_n_sweep_defaults_group_by_32() -> None:
    """A multi-wave pair default walks groups of 32 M tiles on a long N sweep
    whatever grouping its seed carried (a plain output-edge GEMM's seed walks
    groups of 4)."""
    with patch(
        "helion._compiler.cute.tcgen05.search_plan._cuda_num_sms_or_zero",
        return_value=148,
    ):
        plain = plain_mm_into._bind_isolated(
            (
                torch.empty((16384, 768), dtype=torch.bfloat16),
                torch.empty((768, 30528), dtype=torch.bfloat16),
                torch.empty((16384, 30528), dtype=torch.bfloat16),
            )
        ).config_spec.default_config()
    assert plain.block_sizes == [256, 256, 64]
    assert plain.config["l2_groupings"] == [32]


def test_straddled_output_rows_seed_wide_subtile_rounds() -> None:
    """A plain pair GEMM whose output rows straddle L2 lines (N = 50264:
    100528-byte rows, 48 bytes past a line) seeds twins of its static
    persistent 256x256 pairs that store 64-column subtiles two to a round on
    the output edge's partial-output store, encoded in the search's flat
    fields; its default keeps the default subtile, and rows of whole lines
    (N = 50240) and a non-identity epilogue get no twin."""

    def seeds_of(
        n: int,
    ) -> tuple[BoundKernel, dict[str, object], list[dict[str, object]]]:
        with patch(
            "helion._compiler.cute.tcgen05.search_plan._cuda_num_sms_or_zero",
            return_value=148,
        ):
            bound = plain_mm_into._bind_isolated(
                (
                    torch.empty((16384, 768), dtype=torch.bfloat16),
                    torch.empty((n, 768), dtype=torch.bfloat16).T,
                    torch.empty((16384, n), dtype=torch.bfloat16),
                )
            )
        spec = bound.config_spec
        with bound.env:
            generation = ConfigGeneration(spec)
            return (
                bound,
                spec.default_config().config,
                [
                    generation.unflatten(flat).config
                    for flat, _config in generation.seed_flat_config_pairs()
                ],
            )

    bound, default, straddled = seeds_of(50264)
    assert default.get("tcgen05_epi_subtile_n") is None, default
    twins = [
        config
        for config in straddled
        if config.get("tcgen05_epi_subtile_n") == 64
        and config["block_sizes"] == [256, 256, 64]
        and config["tcgen05_epi_round_subtiles"] == 2
        and config["l2_groupings"] == [32]
    ]
    assert twins, straddled
    # the (128, 64) subtile's TMA store box, and a store pipeline counting
    # rounds of two subtiles over the two C stages (one stage per round)
    code = bound.to_code(helion.Config(**twins[0]))
    assert "cute.make_layout(64)" in code
    assert "PipelineTmaStore.create(num_stages=1," in code
    _bound, _default, aligned = seeds_of(50240)
    assert all(config.get("tcgen05_epi_subtile_n") is None for config in aligned)
    # A chain step (the ReLU) has no rounds in the store lowering: no twin.
    with patch(
        "helion._compiler.cute.tcgen05.search_plan._cuda_num_sms_or_zero",
        return_value=148,
    ):
        relu = _relu_mm._bind_isolated(
            (
                torch.empty((16384, 768), dtype=torch.bfloat16),
                torch.empty((50264, 768), dtype=torch.bfloat16).T,
            )
        )
    state = relu.config_spec._cute_tcgen05_config
    assert state.matmul_compile_time_static_extents == (16384, 50264, 768)
    with relu.env:
        pairs = [
            seed
            for seed in seeds.autotune_seed_configs(state)
            if seed.config.get("tcgen05_cluster_m") == 2
            and seed.config["block_sizes"][:2] == [256, 256]
        ]
        assert pairs
        assert not seeds.straddled_row_store_seed_configs(state, pairs)


def test_m_edge_without_a_reachable_pair_keeps_the_flat_search() -> None:
    """An M ragged for every one-CTA tile height runs persistent only
    through the CtaGroup.TWO pairs where an epilogue reads a tensor: with a
    bias, bf16 1000x128x2880 has four pairs, under the quarter-wave gate, so
    the search stays flat with its 128-deep K tiles (no whole-K cap), and a
    persistent one-CTA config is repaired to the flat pid type. A plain
    product keeps it, and clips the last rows. An M of whole 128-row tiles
    (1152x1792x4096, 35 pairs) keeps the persistent one-CTA tiles, as do an M
    of whole 64-row tiles (1088x128x2880) and an N edge over whole 64-row
    tiles (64x9000x4096)."""
    with patch(
        "helion._compiler.cute.tcgen05.search_plan._cuda_num_sms_or_zero",
        return_value=148,
    ):
        plain, whole_rows, half_rows, n_edge = (
            plain_mm._bind_isolated(
                (
                    torch.empty((m, k), dtype=torch.bfloat16),
                    torch.empty((k, n), dtype=torch.bfloat16),
                )
            )
            for m, n, k in (
                (1000, 128, 2880),
                (1152, 1792, 4096),
                (1088, 128, 2880),
                (64, 9000, 4096),
            )
        )
        a, b, out = bf16_mm_args(1000, 128, 2880, rhs_k_major=False)
        bound = bias_mm_into._bind_isolated(
            (a, b, torch.empty(128, dtype=b.dtype), out)
        )
        spec = bound.config_spec
        persistent = {
            "block_sizes": [128, 128, 64],
            "pid_type": "persistent_interleaved",
            "tcgen05_cluster_m": 1,
        }
        spec.normalize(persistent, _fix_invalid=True)
    assert spec.allowed_pid_types == ("flat",)
    assert persistent["pid_type"] == "flat"
    view = facts._matmul_block_fragments(spec.tcgen05)
    assert view is not None
    assert view[2].high == 128
    for other in (plain, whole_rows, half_rows, n_edge):
        assert "persistent_interleaved" in other.config_spec.allowed_pid_types


@pytest.mark.parametrize("column_major", [False, True])
def test_output_wider_than_n_stores_stop_at_the_gemm_extents(
    column_major: bool,
) -> None:
    """A 640-wide output written over N = 576, row- or column-major: the
    edge stores stop at the GEMM's (M, N), not the destination's shape,
    whose columns past N other writers own. The TMA store's TensorMap views
    the GEMM's extents (``d_extents``) on the pair's partial-output store
    and on the one-CTA N-edge tiles, and the SIMT edge predicate reads N."""
    m, n, k = 25600, 576, 192
    args = (
        torch.empty((m, k), dtype=torch.bfloat16),
        torch.empty((k, n), dtype=torch.bfloat16),
        torch.empty((640, m), dtype=torch.bfloat16).T
        if column_major
        else torch.empty((m, 640), dtype=torch.bfloat16),
    )
    pair = helion.Config(
        block_sizes=[256, 256, 64],
        l2_groupings=[1],
        pid_type="persistent_interleaved",
        tcgen05_cluster_m=2,
        tcgen05_ab_stages=4,
        tcgen05_acc_stages=2,
        tcgen05_c_stages=2,
    )
    one_cta = helion.Config(
        block_sizes=[128, 256, 64],
        l2_groupings=[1],
        pid_type="persistent_interleaved",
        tcgen05_cluster_m=1,
        tcgen05_ab_stages=3,
        tcgen05_acc_stages=2,
        tcgen05_c_stages=2,
    )
    flat = helion.Config(block_sizes=[128, 256, 64], l2_groupings=[1])
    with patch(
        "helion._compiler.cute.tcgen05.search_plan._cuda_num_sms_or_zero",
        return_value=148,
    ):
        bound = plain_mm_into._bind_isolated(args)
        for config in (pair, one_cta):
            code = bound.to_code(config)
            assert f"'d_extents': [{m}, {n}]" in code
        code = bound.to_code(flat)
    if not column_major:
        assert f"_chunk_pred = _coord[0] < {m} and " in code
        assert f"<= {n}\n" in code
        assert "<= 640" not in code


@pytest.mark.parametrize("column_major", [False, True])
@pytest.mark.parametrize(
    ("height", "width", "use_tma"),
    [
        (1023, 259, True),  # The product ends the run at 256, not 259.
        (1024, 248, True),  # The view removes one whole packet.
        (1024, 253, False),  # The view ends inside a packet.
        (768, 256, False),  # The view removes an entire tile.
    ],
)
def test_tma_store_to_a_smaller_view(
    column_major: bool, height: int, width: int, use_tma: bool
) -> None:
    m, n = (256, 1024) if column_major else (1024, 256)
    out = torch.empty((1024, 288), dtype=torch.bfloat16)[:height, :width]
    args = (
        torch.empty((m, 256), dtype=out.dtype),
        torch.empty((n, 256), dtype=out.dtype).T,
        out.T if column_major else out,
    )
    config = helion.Config(
        block_sizes=[256, 256, 64],
        pid_type="persistent_interleaved",
        tcgen05_cluster_m=2,
        tcgen05_ab_stages=3,
    )
    code = plain_mm_into._bind_isolated(args).to_code(config)
    assert "cute.gemm(" in code
    assert ("cute.copy(tcgen05_tma_store_atom" in code) == use_tma
    if use_tma:
        bounds = [height, min(width, 256)]
        if column_major:
            bounds.reverse()
        assert f"'d_extents': {bounds}" in code
    else:
        # The coordinates run over all 1024 rows, which the bounds clip. Rows
        # of cutlass.Int32(768) would do the same with CuTe DSL 4.8.1 only.
        # 4.9.0 makes them static, and tiles past a short static extent get
        # the coordinates of tile 0.
        grid, clip = (m, n), (min(m, args[2].shape[0]), min(n, args[2].shape[1]))
        assert f"cute.make_identity_tensor(({grid[0]}, {grid[1]}))" in code
        assert f"cutlass.Int32({clip[0]})" in code or f"({clip[0]}, {clip[1]})" in code
        assert "make_identity_tensor((cutlass.Int32(" not in code


def test_output_edge_bias_default_tile_order() -> None:
    """An output-edge bias GEMM walks groups of 32 M tiles on a long N sweep
    and of 4 on a short one (the plain raster where the group is as tall as
    the M tiles). A sampled persistent tile order survives the search
    projection; the swizzle goes back to 1 where nothing runs it: on a flat
    walk, and under ``tcgen05_cluster_n=2``, whose edge schedule refuses
    it."""
    defaults = {}
    with patch(
        "helion._compiler.cute.tcgen05.search_plan._cuda_num_sms_or_zero",
        return_value=148,
    ):
        for m, n, k in (
            (32768, 8128, 768),
            (32768, 9536, 768),
            (8192, 9536, 768),
            (8192, 2112, 768),
        ):
            bound = bias_mm_into._bind_isolated(
                (
                    torch.empty((m, k), dtype=torch.bfloat16),
                    torch.empty((k, n), dtype=torch.bfloat16),
                    torch.empty((n,), dtype=torch.bfloat16),
                    torch.empty((m, n), dtype=torch.bfloat16),
                )
            )
            config = bound.config_spec.default_config().config
            defaults[m, n] = (config["l2_groupings"], config["tcgen05_l2_swizzle_size"])
        # an M edge only, where two-cluster N samples stay
        bound = bias_mm_into._bind_isolated(
            (
                torch.empty((8000, 768), dtype=torch.bfloat16),
                torch.empty((768, 8192), dtype=torch.bfloat16),
                torch.empty((8192,), dtype=torch.bfloat16),
                torch.empty((8000, 8192), dtype=torch.bfloat16),
            )
        )
        spec = bound.config_spec
        sampled = {}
        configs = {}
        for name, tile in (
            ("persistent", {"pid_type": "persistent_interleaved"}),
            # a one-CTA flat tile (a flat pair goes back to the pair schedule)
            (
                "flat",
                {
                    "pid_type": "flat",
                    "block_sizes": [128, 128, 64],
                    "tcgen05_cluster_m": 1,
                },
            ),
            (
                "cluster_n",
                {"pid_type": "persistent_interleaved", "tcgen05_cluster_n": 2},
            ),
        ):
            config = helion.Config(
                **{
                    **spec.default_config().config,
                    **tile,
                    "l2_groupings": [4],
                    "tcgen05_l2_swizzle_size": 4,
                }
            )
            spec.normalize(config, _fix_invalid=True)
            configs[name] = config
            sampled[name] = (
                config.config["pid_type"],
                config.config.get("tcgen05_cluster_n", 1),
                config.config["l2_groupings"],
                config.config["tcgen05_l2_swizzle_size"],
            )
        # the cluster_n sample compiles (its edge schedule refuses a swizzle),
        # as does a plain GEMM's on the same M edge
        bound.to_code(configs["cluster_n"])
        plain = plain_mm_into._bind_isolated(
            (
                torch.empty((8000, 768), dtype=torch.bfloat16),
                torch.empty((768, 8192), dtype=torch.bfloat16),
                torch.empty((8000, 8192), dtype=torch.bfloat16),
            )
        )
        plain_config = helion.Config(
            **{
                **plain.config_spec.default_config().config,
                "pid_type": "persistent_interleaved",
                "tcgen05_cluster_n": 2,
                "tcgen05_l2_swizzle_size": 4,
            }
        )
        plain.config_spec.normalize(plain_config, _fix_invalid=True)
        plain.to_code(plain_config)
    # 128 M tiles over 32 and 38 N tiles; 32 M tiles (a group of 32 is the
    # plain raster); 9 N tiles (a short sweep) over 32 M tiles
    assert defaults == {
        (32768, 8128): ([32], 1),
        (32768, 9536): ([32], 1),
        (8192, 9536): ([1], 1),
        (8192, 2112): ([4], 1),
    }
    assert sampled == {
        "persistent": ("persistent_interleaved", 1, [4], 4),
        "flat": ("flat", 1, [4], 1),
        "cluster_n": ("persistent_interleaved", 2, [4], 1),
    }
    assert plain_config.config["tcgen05_cluster_n"] == 2
    assert plain_config.config["tcgen05_l2_swizzle_size"] == 1


@pytest.mark.parametrize("kernel", (bias_mm_into, promoted_bias_mm_into))
def test_direct_entry_bias_default_stages_the_row(kernel: helion.Kernel) -> None:
    """Whole tiles keep the direct-entry pair, now with the promoted bias row
    staged per tile (``pre_acc_wait`` at the seed's own rings)."""
    with patch(
        "helion._compiler.cute.tcgen05.search_plan._cuda_num_sms_or_zero",
        return_value=148,
    ):
        bound = kernel._bind_isolated(
            (
                torch.empty((8192, 768), dtype=torch.bfloat16),
                torch.empty((768, 2304), dtype=torch.bfloat16),
                torch.empty((2304,), dtype=torch.bfloat16),
                torch.empty((8192, 2304), dtype=torch.bfloat16),
            )
        )
        config = bound.config_spec.default_config()
        code = bound.to_code(config)
    assert config.config["tcgen05_tvm_ffi_launch"] is True
    assert config.config["tcgen05_ab_stages"] == 6
    assert config.config["tcgen05_aux_load_placement"] == "pre_acc_wait"
    assert "tcgen05_aux_rowvec_smem" in code


def test_direct_entry_drops_a_staged_fp32_row() -> None:
    """The direct-entry projection keeps a sampled ``pre_acc_wait`` only for
    promoted rows: an FP32 bias row (read per subtile, never staged by the
    defaults) comes back without the placement."""
    with patch(
        "helion._compiler.cute.tcgen05.search_plan._cuda_num_sms_or_zero",
        return_value=148,
    ):
        bound = bias_mm_into._bind_isolated(
            (
                torch.empty((8192, 768), dtype=torch.bfloat16),
                torch.empty((768, 2304), dtype=torch.bfloat16),
                torch.empty((2304,), dtype=torch.float32),
                torch.empty((8192, 2304), dtype=torch.bfloat16),
            )
        )
        spec = bound.config_spec
        default = spec.default_config()
        sampled = helion.Config(
            **{**default.config, "tcgen05_aux_load_placement": "pre_acc_wait"}
        )
        spec.normalize(sampled, _fix_invalid=True)
    assert default.config["tcgen05_tvm_ffi_launch"] is True
    assert "tcgen05_aux_load_placement" not in default.config
    assert sampled.config["tcgen05_tvm_ffi_launch"] is True
    assert sampled.config.get("tcgen05_aux_load_placement") is None


def test_one_cta_n_edge_samples_stay_persistent_on_the_tma_store() -> None:
    """A one-CTA persistent sample whose partial tiles are N-edge tiles
    (25216x576: 128x256 tiles end 64 columns into the third) stays
    persistent where register auxiliary loads take the partial-output TMA
    store, and goes flat where they do not: ``pre_acc_wait``, the ``direct``
    store (no TMA epilogue), 64-row tiles (1024x576, where they are
    searchable: that body does not lay out their register auxiliary
    fragment), a column-major output (nor its auxiliary reads), and operands
    TMA cannot load (N=580: a 1160-byte row stride)."""
    projected = {}
    with patch(
        "helion._compiler.cute.tcgen05.search_plan._cuda_num_sms_or_zero",
        return_value=148,
    ):
        for name, m, n, column_major, overrides in (
            ("post", 25216, 576, False, {}),
            ("pre", 25216, 576, False, {"tcgen05_aux_load_placement": "pre_acc_wait"}),
            ("direct", 25216, 576, False, {"tcgen05_c_store_mode": "direct"}),
            ("64 rows", 1024, 576, False, {"block_sizes": [64, 256, 64]}),
            ("column-major", 25216, 576, True, {}),
            ("no TMA", 8192, 580, False, {}),
        ):
            out = (
                torch.empty((n, m), dtype=torch.bfloat16).T
                if column_major
                else torch.empty((m, n), dtype=torch.bfloat16)
            )
            bound = bias_mm_into._bind_isolated(
                (
                    torch.empty((m, 192), dtype=torch.bfloat16),
                    torch.empty((192, n), dtype=torch.bfloat16),
                    torch.empty((n,), dtype=torch.bfloat16),
                    out,
                )
            )
            spec = bound.config_spec
            config = spec.default_config()
            config.config.update(
                block_sizes=[128, 256, 64],
                pid_type="persistent_interleaved",
                tcgen05_cluster_m=1,
                tcgen05_ab_stages=3,
                tcgen05_aux_load_placement="post_acc_wait",
            )
            config.config.update(overrides)
            spec.normalize(config, _fix_invalid=True)
            projected[name] = (config.config["block_sizes"], config.config["pid_type"])
            if name == "post":
                code = bound.to_code(config)
    assert projected == {
        "post": ([128, 256, 64], "persistent_interleaved"),
        "pre": ([128, 256, 64], "flat"),
        "direct": ([128, 256, 64], "flat"),
        "64 rows": ([64, 256, 64], "flat"),
        "column-major": ([128, 256, 64], "flat"),
        "no TMA": ([128, 256, 64], "flat"),
    }
    assert "tcgen05_tma_store_atom" in code
    assert "cute.nvgpu.CopyR2GOp()" not in code


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _two_output_bias_mm(
    a: torch.Tensor,
    b: torch.Tensor,
    bias: torch.Tensor,
    out0: torch.Tensor,
    out1: torch.Tensor,
) -> None:
    """One biased accumulator stored to two outputs (no store facts)."""
    m, k = a.shape
    n = b.shape[1]
    for rows, cols in hl.tile((m, n)):
        acc = hl.zeros((rows, cols), dtype=torch.float32)
        for inner in hl.tile(k):
            acc = torch.addmm(acc, a[rows, inner], b[inner, cols])
        value = acc + bias[cols].to(torch.float32)
        out0[rows, cols] = value.to(out0.dtype)
        out1[rows, cols] = value.to(out1.dtype)


@pytest.mark.parametrize("aux_load_mode", ("simt", "tma", "epi_tma"))
def test_one_cta_n_edge_sample_is_judged_on_its_final_epilogue(
    aux_load_mode: str,
) -> None:
    """A persistent one-CTA N-edge sample keeps its persistence through the
    auxiliary fixups that change its load mode (a sampled ``tma`` load ends
    on ``simt``): the partial-output store is judged on the final config, so
    the three modes leave the same persistent kernel."""
    m, n, k = 25216, 576, 1024
    with patch(
        "helion._compiler.cute.tcgen05.search_plan._cuda_num_sms_or_zero",
        return_value=148,
    ):
        bound = rank_two_aux._bind_isolated(
            (
                torch.empty((m, k), dtype=torch.bfloat16),
                torch.empty((k, n), dtype=torch.bfloat16),
                torch.empty((m, n), dtype=torch.bfloat16),
            )
        )
        values = {
            **bound.config_spec.default_config().config,
            "block_sizes": [128, 256, 64],
            "pid_type": "persistent_interleaved",
            "tcgen05_cluster_m": 1,
            "tcgen05_ab_stages": 3,
            "tcgen05_aux_load_placement": "post_acc_wait",
            "tcgen05_aux_load_mode": aux_load_mode,
        }
        bound.config_spec.normalize(values, _fix_invalid=True)
    assert values["pid_type"] == "persistent_interleaved"
    assert values["block_sizes"] == [128, 256, 64]


def test_small_grid_default_takes_the_128_row_pair() -> None:
    """A GEMM with fewer 128x128 tiles than SMs defaults to the paired-pipeline
    seeds' 128-row pair that fills the most SMs in one wave: 128x9216x4096
    + bias runs 72 128x128 pairs, 144 CTAs (B200: 0.19 of the ATen GEMM on
    the flat 64x16 base default, 1.15 on the pair)."""
    m, n, k = 128, 9216, 4096
    with patch(
        "helion._compiler.cute.tcgen05.search_plan._cuda_num_sms_or_zero",
        return_value=148,
    ):
        bound = bias_mm_into._bind_isolated(
            (
                torch.empty((m, k), dtype=torch.bfloat16),
                torch.empty((k, n), dtype=torch.bfloat16),
                torch.empty((n,), dtype=torch.bfloat16),
                torch.empty((m, n), dtype=torch.bfloat16),
            )
        )
        config = bound.config_spec.default_config()
    assert config.block_sizes == [128, 128, 64]
    assert config.config["tcgen05_cluster_m"] == 2
    assert config.config["pid_type"] != "flat"


@helion.kernel(static_shapes=True, backend="cute")
def _two_output_dropout_mm_into(
    a: torch.Tensor,
    b: torch.Tensor,
    keep: torch.Tensor,
    out1: torch.Tensor,
    out2: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    m, k = a.size()
    n = b.size(1)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
        v = torch.where(keep[tile_m, tile_n], acc, 0.0).to(out1.dtype)
        out1[tile_m, tile_n] = v
        out2[tile_m, tile_n] = v
    return out1, out2


@helion.kernel(static_shapes=True, backend="cute")
def _batched_residual_with_shared_r2_mask(
    a: torch.Tensor,
    b: torch.Tensor,
    res: torch.Tensor,
    mask: torch.Tensor,
    out: torch.Tensor,
) -> torch.Tensor:
    batch, m, k = a.size()
    n = b.size(2)
    for tile_b, tile_m, tile_n in hl.tile([batch, m, n], block_size=[1, None, None]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(
                acc, a[tile_b.begin, tile_m, tile_k], b[tile_b.begin, tile_k, tile_n]
            )
        y = acc + res[tile_b.begin, tile_m, tile_n].to(torch.float32)
        out[tile_b.begin, tile_m, tile_n] = torch.where(
            mask[tile_m, tile_n], y, 0.0
        ).to(out.dtype)
    return out


@helion.kernel(static_shapes=True, backend="cute")
def _batched_r3_bool_with_shared_r2_mask(
    a: torch.Tensor,
    b: torch.Tensor,
    keep3: torch.Tensor,
    mask2: torch.Tensor,
    out: torch.Tensor,
) -> torch.Tensor:
    batch, m, k = a.size()
    n = b.size(2)
    for tile_b, tile_m, tile_n in hl.tile([batch, m, n], block_size=[1, None, None]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(
                acc, a[tile_b.begin, tile_m, tile_k], b[tile_b.begin, tile_k, tile_n]
            )
        y = torch.where(keep3[tile_b.begin, tile_m, tile_n], acc, 0.0)
        out[tile_b.begin, tile_m, tile_n] = torch.where(
            mask2[tile_m, tile_n], y, 0.0
        ).to(out.dtype)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _batched_residual_with_r3_bool_mask(
    a: torch.Tensor,
    b: torch.Tensor,
    residual: torch.Tensor,
    mask: torch.Tensor,
    out: torch.Tensor,
) -> torch.Tensor:
    batch, m, k = a.shape
    n = b.shape[2]
    for tile_b, tile_m, tile_n in hl.tile([batch, m, n], block_size=[1, None, None]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(
                acc, a[tile_b.id, tile_m, tile_k], b[tile_b.id, tile_k, tile_n]
            )
        out[tile_b.id, tile_m, tile_n] = torch.where(
            mask[tile_b.id, tile_m, tile_n],
            acc + residual[tile_b.id, tile_m, tile_n].to(torch.float32),
            0.0,
        ).to(out.dtype)
    return out


def test_boolean_mask_rides_no_staged_ring() -> None:
    """A boolean mask never rides the producer warp's ``tma`` ring (an explicit
    ``tma`` config is refused and ``_aux_tma_search_enabled`` is False), and
    sole rank-2 mask kernels keep their measured SIMT default config. A sole
    row-aligned rank-2 boolean mask is eligible for epilogue-issued ``epi_tma``
    staging as 1-byte ``cutlass.Uint8``: unaligned strides (``N=5000``) stay
    off the ring, while a row-aligned mask with a misaligned base enters the
    ring facts and has ``epi_tma`` turned off via ``exact_aux_tma_provable``
    while keeping ``fallback_cluster_search_enabled`` True (for both single-
    and multi-output kernels). Beside a rank-2 or rank-3 non-boolean residual,
    a rank-2 mask stays off the ring altogether."""
    m, n, k = 8192, 1024, 1024
    with patch(
        "helion._compiler.cute.tcgen05.search_plan._cuda_num_sms_or_zero",
        return_value=148,
    ):
        bound = dropout_mm_into._bind_isolated(
            inductor_epilogue_args(
                next(e for e in INDUCTOR_EPILOGUES if e.kernel is dropout_mm_into),
                m,
                n,
                k,
                device=CPU_DEVICE,
                random=False,
            )
        )
        spec = bound.config_spec
        state = spec._cute_tcgen05_config
        facts = state.pipeline_smem_facts
        config = spec.default_config()
        # on the one-group register epilogue the producer ring would replace
        explicit = dict(
            config.config,
            tcgen05_aux_load_mode="tma",
            tcgen05_epi_warp_groups=1,
            tcgen05_epi_subtile_n=None,
            tcgen05_aux_load_placement="post_acc_wait",
            tcgen05_aux_prefetch_subtiles=0,
        )
        with bound.env, pytest.raises(InvalidConfig, match="producer's ring carries"):
            spec.normalize(explicit)
    assert facts is not None
    assert facts.exact_aux_itemsizes == (1,)
    assert facts.ring_aux_itemsizes == (1,)
    assert facts.rank2_bool_ring_aux_count == 1
    assert surface.epi_tma_search_enabled(state)
    assert not surface._aux_tma_search_enabled(state)
    assert config.config.get("tcgen05_aux_load_mode", "simt") == "simt"
    ep = next(e for e in INDUCTOR_EPILOGUES if e.kernel is dropout_mm_into)
    with patch(
        "helion._compiler.cute.tcgen05.search_plan._cuda_num_sms_or_zero",
        return_value=148,
    ):
        # Unaligned row stride (N=5000, N % 16 != 0) stays off the ring.
        bound_unaligned = dropout_mm_into._bind_isolated(
            inductor_epilogue_args(
                ep, 5000, 5000, 5000, device=CPU_DEVICE, random=False
            )
        )
        u_state = bound_unaligned.config_spec._cute_tcgen05_config
        u_facts = u_state.pipeline_smem_facts
        # Row-aligned mask with misaligned base enters ring facts and has
        # epi_tma turned off by exact_aux_tma_provable while keeping
        # fallback_cluster_search_enabled True (single- and multi-output).
        a_b, b_b, _keep_b, out_b = inductor_epilogue_args(
            ep, 4096, 4096, 1024, device=CPU_DEVICE, random=False
        )
        misaligned_keep = torch.empty(
            (4096, 4112), dtype=torch.bool, device=CPU_DEVICE
        )[:, 1:4097]
        bound_misbase = dropout_mm_into._bind_isolated(
            (a_b, b_b, misaligned_keep, out_b)
        )
        mb_state = bound_misbase.config_spec._cute_tcgen05_config
        bound_two_out = _two_output_dropout_mm_into._bind_isolated(
            (a_b, b_b, misaligned_keep, out_b, torch.empty_like(out_b))
        )
        two_state = bound_two_out.config_spec._cute_tcgen05_config
        # Batched rank-3 residual beside a shared rank-2 mask (even misaligned)
        # keeps the mask off the ring so the residual keeps its staged modes.
        bat_a = torch.empty((4, 512, 128), dtype=torch.bfloat16, device=CPU_DEVICE)
        bat_b = torch.empty((4, 128, 512), dtype=torch.bfloat16, device=CPU_DEVICE)
        bat_res = torch.empty((4, 512, 512), dtype=torch.bfloat16, device=CPU_DEVICE)
        bat_mask = torch.empty((512, 528), dtype=torch.bool, device=CPU_DEVICE)[
            :, 1:513
        ]
        bat_out = torch.empty((4, 512, 512), dtype=torch.bfloat16, device=CPU_DEVICE)
        bound_bat = _batched_residual_with_shared_r2_mask._bind_isolated(
            (bat_a, bat_b, bat_res, bat_mask, bat_out)
        )
        bat_state = bound_bat.config_spec._cute_tcgen05_config
    assert u_facts is not None and u_facts.ring_aux_itemsizes == ()
    assert not surface.epi_tma_search_enabled(u_state)
    assert not mb_state.exact_aux_tma_provable
    assert mb_state.exact_aux_tma_failure_is_rank2_bool_only
    assert not surface.epi_tma_search_enabled(mb_state)
    assert surface.fallback_cluster_search_enabled(mb_state)
    assert two_state.pipeline_smem_facts is None
    assert not two_state.exact_aux_tma_provable
    assert two_state.exact_aux_tma_failure_is_rank2_bool_only
    assert surface.fallback_cluster_search_enabled(two_state)
    assert bat_state.exact_aux_tma_provable
    assert surface.epi_tma_search_enabled(bat_state)
    assert bat_state.pipeline_smem_facts is not None
    assert bat_state.pipeline_smem_facts.ring_aux_itemsizes == (2,)
    assert bat_state.pipeline_smem_facts.rank2_bool_ring_aux_count == 0
    # Batched rank-3 boolean mask beside a shared rank-2 boolean mask (aligned
    # or misaligned base) keeps the rank-2 mask off the ring so the rank-3
    # mask keeps its exact baseline epi_tma ring and proof.
    with patch(
        "helion._compiler.cute.tcgen05.search_plan._cuda_num_sms_or_zero",
        return_value=148,
    ):
        r3_keep = torch.empty((4, 512, 512), dtype=torch.bool, device=CPU_DEVICE)
        for shared_m in (
            torch.empty((512, 512), dtype=torch.bool, device=CPU_DEVICE),
            torch.empty((512, 528), dtype=torch.bool, device=CPU_DEVICE)[:, 1:513],
        ):
            bound_r3m = _batched_r3_bool_with_shared_r2_mask._bind_isolated(
                (bat_a, bat_b, r3_keep, shared_m, bat_out)
            )
            r3m_state = bound_r3m.config_spec._cute_tcgen05_config
            assert r3m_state.exact_aux_tma_provable
            assert surface.epi_tma_search_enabled(r3m_state)
            assert r3m_state.pipeline_smem_facts is not None
            assert r3m_state.pipeline_smem_facts.ring_aux_itemsizes == (1,)
            assert r3m_state.pipeline_smem_facts.rank2_bool_ring_aux_count == 0
        # Unaligned rank-3 boolean mask (N=520, N % 16 == 8) beside a 16-byte
        # row-aligned bf16 residual stays off the epi_tma ring so the residual
        # keeps exact_aux_tma_provable and epi_tma enabled.
        bat_b_520 = torch.empty((4, 128, 520), dtype=torch.bfloat16, device=CPU_DEVICE)
        bat_res_520 = torch.empty(
            (4, 512, 520), dtype=torch.bfloat16, device=CPU_DEVICE
        )
        r3_unaligned = torch.empty((4, 512, 520), dtype=torch.bool, device=CPU_DEVICE)
        bat_out_520 = torch.empty(
            (4, 512, 520), dtype=torch.bfloat16, device=CPU_DEVICE
        )
        bound_r3_un = _batched_r3_bool_with_shared_r2_mask._bind_isolated(
            (
                bat_a,
                bat_b_520,
                r3_unaligned,
                torch.empty((512, 520), dtype=torch.bool, device=CPU_DEVICE),
                bat_out_520,
            )
        )
        r3_un_state = bound_r3_un.config_spec._cute_tcgen05_config
        assert r3_un_state.exact_aux_tma_provable
        assert r3_un_state.pipeline_smem_facts is not None
        assert r3_un_state.pipeline_smem_facts.ring_aux_itemsizes == ()
        assert not surface.epi_tma_search_enabled(r3_un_state)
        assert not stages_through_epi_tma_ring(None, r3_unaligned)
        assert stages_through_epi_tma_ring(None, bat_res_520)
        # Unaligned-base rank-3 boolean masks (column slice or 1-byte offset
        # view) stay off the epi_tma ring, so an unaligned-base rank-3 boolean
        # mask beside a sibling bf16 residual stays on direct reads while the
        # residual retains exact_aux_tma_provable and explicit epi_tma staging.
        r3_col_slice = torch.empty((4, 512, 528), dtype=torch.bool, device=CPU_DEVICE)[
            :, :, 8:520
        ]
        r3_byte_offset = torch.empty(
            4 * 512 * 512 + 1, dtype=torch.bool, device=CPU_DEVICE
        )[1:].view(4, 512, 512)
        assert not stages_through_epi_tma_ring(None, r3_col_slice)
        assert not stages_through_epi_tma_ring(None, r3_byte_offset)
        for bad_r3_mask in (r3_col_slice, r3_byte_offset):
            bound_r3_res = _batched_residual_with_r3_bool_mask._bind_isolated(
                (bat_a, bat_b, bat_res, bad_r3_mask, bat_out)
            )
            r3_res_state = bound_r3_res.config_spec._cute_tcgen05_config
            assert r3_res_state.exact_aux_tma_provable
            assert surface.epi_tma_search_enabled(r3_res_state)
            assert r3_res_state.pipeline_smem_facts is not None
            assert r3_res_state.pipeline_smem_facts.ring_aux_itemsizes == (2,)
            epi_cfg = dict(
                bound_r3_res.config_spec.default_config().config,
                block_sizes=[256, 128, 64],
                tcgen05_aux_load_mode="epi_tma",
            )
            with bound_r3_res.env:
                bound_r3_res.config_spec.normalize(epi_cfg, _fix_invalid=False)


def test_math_bound_residual_pair_default_keeps_simt_loads() -> None:
    """A residual read through a transcendental keeps the SIMT loads: staging
    it buys no latency the math does not already hide (GELU backward,
    16384x4096x1024: 0.33 of the ATen GEMM on SIMT loads, 0.29 staged)."""
    m, n, k = 8192, 1024, 1024
    with patch(
        "helion._compiler.cute.tcgen05.search_plan._cuda_num_sms_or_zero",
        return_value=148,
    ):
        bound = gelu_tanh_grad_mm_into._bind_isolated(
            inductor_epilogue_args(
                next(
                    e for e in INDUCTOR_EPILOGUES if e.kernel is gelu_tanh_grad_mm_into
                ),
                m,
                n,
                k,
                device=CPU_DEVICE,
                random=False,
            )
        )
        facts = bound.config_spec._cute_tcgen05_config.pipeline_smem_facts
        config = bound.config_spec.default_config()
    assert facts is not None
    assert facts.epilogue_transcendental
    assert config.config["tcgen05_cluster_m"] == 2
    assert config.config["tcgen05_aux_load_mode"] == "simt"


def test_math_bound_residual_pair_default_keeps_its_groups_on_a_one_wave_grid() -> None:
    """The same kernel on a grid that one wave of 256x256 pairs covers (64
    tiles), whose default is the half-depth 256x256x32 pair. The search
    repair completes only a pair that asks for the producer warp's ring, so
    this default keeps the register reads and the two epilogue warp groups
    that the heuristic gives a math-bound epilogue; the repair used to
    project it onto the producer warp, with one group."""
    m, n, k = 4096, 1024, 1024
    with patch(
        "helion._compiler.cute.tcgen05.search_plan._cuda_num_sms_or_zero",
        return_value=148,
    ):
        bound = gelu_tanh_grad_mm_into._bind_isolated(
            inductor_epilogue_args(
                next(
                    e for e in INDUCTOR_EPILOGUES if e.kernel is gelu_tanh_grad_mm_into
                ),
                m,
                n,
                k,
                device=CPU_DEVICE,
                random=False,
            )
        )
        config = bound.config_spec.default_config()
        # (the default generates code: two groups of epilogue warps)
        code = bound.to_code(config)
    assert "tcgen05_epi_group = tcgen05_warp_idx // cutlass.Int32(4)" in code
    assert config.block_sizes == [256, 256, 32]
    assert config.config["tcgen05_cluster_m"] == 2
    assert config.config["tcgen05_aux_load_mode"] == "simt"
    assert config.config["tcgen05_epi_warp_groups"] == 2
    assert config.config["tcgen05_warp_spec_c_input_warps"] == 0


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _residual_mm_narrow_n_blocks(
    a: torch.Tensor, b: torch.Tensor, residual: torch.Tensor
) -> torch.Tensor:
    """A residual GEMM whose N block size is registered at 16-64."""
    m, k = a.shape
    n = b.shape[1]
    block_n = hl.register_block_size(16, 64)
    out = torch.empty((m, n), dtype=torch.bfloat16, device=a.device)
    for rows, cols in hl.tile([m, n], block_size=[None, block_n]):
        acc = hl.zeros((rows, cols), dtype=torch.float32)
        for inner in hl.tile(k):
            acc = torch.addmm(acc, a[rows, inner], b[inner, cols])
        out[rows, cols] = (acc + residual[rows, cols].to(torch.float32)).to(
            torch.bfloat16
        )
    return out


def test_narrow_n_pair_keeps_a_registered_n_range() -> None:
    """N = 128 runs the 256 x 128 pair, unless the kernel registered an N
    block size range without 128: the two-CTA search stays off and a
    sampled pair keeps its N tile inside the range."""
    m, n, k = 19000, 128, 256
    with patch(
        "helion._compiler.cute.tcgen05.search_plan._cuda_num_sms_or_zero",
        return_value=148,
    ):
        bound = _residual_mm_narrow_n_blocks._bind_isolated(
            (
                torch.empty((m, k), dtype=torch.bfloat16),
                torch.empty((k, n), dtype=torch.bfloat16),
                torch.empty((m, n), dtype=torch.bfloat16),
            )
        )
        spec = bound.config_spec
        assert spec.tcgen05.cluster_m_search_choices == (1,)
        # block 0 is the registered N block size, then M and K
        sample = helion.Config(
            block_sizes=[64, 256, 64],
            pid_type="persistent_interleaved",
            tcgen05_cluster_m=2,
        )
        spec.normalize(sample, _fix_invalid=True)
        bound.to_code(sample)
    assert 16 <= sample.config["block_sizes"][0] <= 64


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _residual_mm_m_blocks(
    a: torch.Tensor, b: torch.Tensor, residual: torch.Tensor
) -> torch.Tensor:
    """A residual GEMM whose M block size is registered at 16-128."""
    m, k = a.shape
    n = b.shape[1]
    block_m = hl.register_block_size(16, 128)
    out = torch.empty((m, n), dtype=torch.bfloat16, device=a.device)
    for rows, cols in hl.tile([m, n], block_size=[block_m, None]):
        acc = hl.zeros((rows, cols), dtype=torch.float32)
        for inner in hl.tile(k):
            acc = torch.addmm(acc, a[rows, inner], b[inner, cols])
        out[rows, cols] = (acc + residual[rows, cols].to(torch.float32)).to(
            torch.bfloat16
        )
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _residual_mm_k_blocks(
    a: torch.Tensor, b: torch.Tensor, residual: torch.Tensor
) -> torch.Tensor:
    """A residual GEMM whose K block size is registered at 64-128."""
    m, k = a.shape
    n = b.shape[1]
    block_k = hl.register_block_size(64, 128)
    out = torch.empty((m, n), dtype=torch.bfloat16, device=a.device)
    for rows, cols in hl.tile([m, n]):
        acc = hl.zeros((rows, cols), dtype=torch.float32)
        for inner in hl.tile(k, block_size=block_k):
            acc = torch.addmm(acc, a[rows, inner], b[inner, cols])
        out[rows, cols] = (acc + residual[rows, cols].to(torch.float32)).to(
            torch.bfloat16
        )
    return out


def _bind_residual(kernel: helion.Kernel, m: int, n: int, k: int):
    return kernel._bind_isolated(
        (
            torch.empty((m, k), dtype=torch.bfloat16),
            torch.empty((k, n), dtype=torch.bfloat16),
            torch.empty((m, n), dtype=torch.bfloat16),
        )
    )


def test_registered_block_sizes_shape_the_pair_defaults() -> None:
    """An M block size registered at 16-128 keeps N = 128 off the 256 x 128
    pair's search; a K block size registered at 64-128 keeps the M-edge
    pair (1000x4096x4096 + residual) on 64-deep k-blocks instead of losing
    it to the flat base tile."""
    with patch(
        "helion._compiler.cute.tcgen05.search_plan._cuda_num_sms_or_zero",
        return_value=148,
    ):
        narrow = _bind_residual(_residual_mm_m_blocks, 19000, 128, 256)
        assert narrow.config_spec.tcgen05.cluster_m_search_choices == (1,)
        edge = _bind_residual(_residual_mm_k_blocks, 1000, 4096, 4096)
        config = edge.config_spec.default_config()
        edge.to_code(config)
    # block 0 is the registered K block size, then M and N
    assert config.block_sizes == [64, 256, 256]
    assert config.config["tcgen05_cluster_m"] == 2


def test_mask_only_producer_warp_keeps_any_ab_depth() -> None:
    """A mask-only kernel's C-input warp stages nothing (a mask rides no
    ring), so the strict pass leaves its AB depth to codegen, as before
    masks counted as exact-shape operands: dropout at 8192x1024x1024 keeps
    three AB stages beside the warp."""
    (dropout,) = [e for e in INDUCTOR_EPILOGUES if e.name == "dropout"]
    with patch(
        "helion._compiler.cute.tcgen05.search_plan._cuda_num_sms_or_zero",
        return_value=148,
    ):
        spec = dropout.kernel._bind_isolated(
            inductor_epilogue_args(
                dropout, 8192, 1024, 1024, device=CPU_DEVICE, random=False
            )
        ).config_spec
        config = {
            "block_sizes": [256, 256, 64],
            "pid_type": "persistent_interleaved",
            "tcgen05_cluster_m": 2,
            "tcgen05_strategy": "role_local_with_scheduler",
            "tcgen05_warp_spec_scheduler_warps": 1,
            "tcgen05_warp_spec_c_input_warps": 1,
            "tcgen05_ab_stages": 3,
        }
        spec.normalize(config)
    assert config["tcgen05_ab_stages"] == 3
    assert config["tcgen05_warp_spec_c_input_warps"] == 1


def test_m_edge_pair_keeps_two_ab_stages_over_one_k_block() -> None:
    """The M-edge pair default over a single k-block (30000x128x64) keeps a
    second AB stage, which loads the pair's next tile while the MMA reads
    this one."""
    with patch(
        "helion._compiler.cute.tcgen05.search_plan._cuda_num_sms_or_zero",
        return_value=148,
    ):
        config = _plain_bind(
            30000, 128, 64, torch.bfloat16
        ).config_spec.default_config()
    assert config.block_sizes == [256, 128, 64]
    assert config.config["tcgen05_cluster_m"] == 2
    assert config.config["tcgen05_ab_stages"] == 2


def test_narrow_edge_seed_takes_a_two_stage_aux_ring() -> None:
    """The edge family's narrow CLC aux-TMA seed (256x128x256 at two AB
    stages, 4000x4000x4008 + residual) searches two and three aux stages;
    three overflow beside its 256-deep ring, so a three-stage sample takes
    two and keeps the producer warp, TMA loads and CLC persistence."""
    args = (
        torch.empty((4000, 4008), dtype=torch.bfloat16),
        torch.empty((4008, 4000), dtype=torch.bfloat16),
        torch.empty((4000, 4000), dtype=torch.bfloat16),
    )
    with patch(
        "helion._compiler.cute.tcgen05.search_plan._cuda_num_sms_or_zero",
        return_value=148,
    ):
        spec = rank_two_aux._bind_isolated(args).config_spec
        (seed,) = [
            seed
            for seed in spec.compiler_seed_configs
            if seed.config["block_sizes"][:3] == [256, 128, 256]
        ]
        sample = {**seed.config, "tcgen05_aux_stages": 3}
        spec.normalize(sample, _fix_invalid=True)
    assert sample["tcgen05_aux_stages"] == 2
    assert sample["block_sizes"][:3] == [256, 128, 256]
    assert sample["tcgen05_warp_spec_c_input_warps"] == 1
    assert sample["tcgen05_aux_load_mode"] == "tma"
    assert sample["tcgen05_persistence_model"] == "clc_persistent"


@pytest.mark.parametrize(
    ("bk", "l2_groupings"),
    ((16, [1]), (64, [4])),
    ids=("k16", "grouped"),
)
def test_n_edge_cluster_n_samples_repair_to_compiling_configs(
    bk: int, l2_groupings: list[int]
) -> None:
    """A persistent 2x2-cluster sample over an N edge (16384x384x768) outside
    the proved N-multicast schedule (a 16-deep K tile; a grouped tile order)
    repairs to one the codegen runs, instead of one it refuses (``tcgen05
    N-edge cluster_n=2 requires ...``)."""
    with patch(
        "helion._compiler.cute.tcgen05.search_plan._cuda_num_sms_or_zero",
        return_value=148,
    ):
        bound = plain_mm._bind_isolated(
            (
                torch.empty((16384, 768), dtype=torch.bfloat16),
                torch.empty((768, 384), dtype=torch.bfloat16),
            )
        )
        sample = helion.Config(
            block_sizes=[256, 256, bk],
            l2_groupings=l2_groupings,
            pid_type="persistent_interleaved",
            tcgen05_cluster_m=2,
            tcgen05_cluster_n=2,
            tcgen05_ab_stages=4,
            tcgen05_c_stages=2,
        )
        bound.config_spec.normalize(sample, _fix_invalid=True)
        bound.to_code(sample)


@pytest.mark.parametrize(
    "move",
    ({"tcgen05_c_store_mode": "direct"}, {"tcgen05_warp_spec_c_input_warps": 1}),
)
def test_epi_tma_default_neighbours_repair_to_valid_configs(
    move: dict[str, object],
) -> None:
    """A search move off the four-stage ``epi_tma`` default repairs to a
    config strict normalization accepts: one that leaves the
    epilogue-issued ring drops its four stages with it, and the ring's AB
    stages are judged on the tile the projections leave (a C-input warp's
    neighbour widened the pair to a tile where no ``epi_tma`` stage fits)."""
    with patch(
        "helion._compiler.cute.tcgen05.search_plan._cuda_num_sms_or_zero",
        return_value=148,
    ):
        spec = _three_residual_mm._bind_isolated(
            (
                torch.empty((16384, 256), dtype=torch.bfloat16),
                torch.empty((256, 256), dtype=torch.bfloat16),
                *(torch.empty((16384, 256), dtype=torch.bfloat16) for _ in range(3)),
            )
        ).config_spec
        default = spec.default_config()
        assert default.config["tcgen05_aux_load_mode"] == "epi_tma"
        assert default.config["tcgen05_aux_stages"] == 4
        repaired = helion.Config(**{**default.config, **move})
        spec.normalize(repaired, _fix_invalid=True)
        spec.normalize(helion.Config(**repaired.config))
        # The repair is a fixed point: a second pass (a flat round trip's
        # decode) leaves the benchmarked kernel unchanged.
        again = helion.Config(**repaired.config)
        spec.normalize(again, _fix_invalid=True)
    assert again.config == repaired.config
    if repaired.config["tcgen05_aux_load_mode"] != "epi_tma":
        assert repaired.config.get("tcgen05_aux_stages", 2) != 4


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _six_residual_mm(
    a: torch.Tensor,
    b: torch.Tensor,
    r0: torch.Tensor,
    r1: torch.Tensor,
    r2: torch.Tensor,
    r3: torch.Tensor,
    r4: torch.Tensor,
    r5: torch.Tensor,
) -> torch.Tensor:
    """Six exact-shape operands added to the accumulator."""
    m, k = a.shape
    n = b.shape[1]
    out = torch.empty_like(r0)
    for rows, cols in hl.tile((m, n)):
        acc = hl.zeros((rows, cols), dtype=torch.float32)
        for inner in hl.tile(k):
            acc = torch.addmm(acc, a[rows, inner], b[inner, cols])
        acc = acc + r0[rows, cols].to(torch.float32)
        acc = acc + r1[rows, cols].to(torch.float32)
        acc = acc + r2[rows, cols].to(torch.float32)
        acc = acc + r3[rows, cols].to(torch.float32)
        acc = acc + r4[rows, cols].to(torch.float32)
        out[rows, cols] = (acc + r5[rows, cols].to(torch.float32)).to(out.dtype)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _three_residual_mm(
    a: torch.Tensor,
    b: torch.Tensor,
    r0: torch.Tensor,
    r1: torch.Tensor,
    r2: torch.Tensor,
) -> torch.Tensor:
    """Three exact-shape operands added to the accumulator."""
    m, k = a.shape
    n = b.shape[1]
    out = torch.empty_like(r0)
    for rows, cols in hl.tile((m, n)):
        acc = hl.zeros((rows, cols), dtype=torch.float32)
        for inner in hl.tile(k):
            acc = torch.addmm(acc, a[rows, inner], b[inner, cols])
        acc = acc + r0[rows, cols].to(torch.float32)
        acc = acc + r1[rows, cols].to(torch.float32)
        acc = acc + r2[rows, cols].to(torch.float32)
        out[rows, cols] = acc.to(out.dtype)
    return out


def test_whole_tile_residual_pair_default_stages_through_the_ring() -> None:
    """A whole-tile residual pair's default loads its exact-shape operands
    through the epilogue-issued TMA ring, on the widest N tile whose AB ring
    keeps four stages beside it, the ring deepened where the AB ring still
    holds a whole tile's K (B200, of the ATen GEMM: 8192x1024x1024 +
    residual 0.83 on SIMT loads -> 1.05; 32768x256x256 + three operands
    0.50 -> 0.97, where 256x256 keeps three AB stages and 256x128 runs, its
    four k-blocks beside a four-stage ring)."""
    with patch(
        "helion._compiler.cute.tcgen05.search_plan._cuda_num_sms_or_zero",
        return_value=148,
    ):
        one = rank_two_aux._bind_isolated(
            (
                torch.empty((8192, 1024), dtype=torch.bfloat16),
                torch.empty((1024, 1024), dtype=torch.bfloat16),
                torch.empty((8192, 1024), dtype=torch.bfloat16),
            )
        ).config_spec.default_config()
        # 16384 rows: two waves of the narrower tile's pairs, one of 256x256
        m, n, k = 16384, 256, 256
        three_spec = _three_residual_mm._bind_isolated(
            (
                torch.empty((m, k), dtype=torch.bfloat16),
                torch.empty((k, n), dtype=torch.bfloat16),
                *(torch.empty((m, n), dtype=torch.bfloat16) for _ in range(3)),
            )
        ).config_spec
        three = three_spec.default_config()
        # the flat search space encodes the promoted ring depth
        generation = ConfigGeneration(three_spec)
        round_trip = generation.unflatten(generation.flatten(three))
    assert one.block_sizes == [256, 256, 64]
    assert one.config["tcgen05_aux_load_mode"] == "epi_tma"
    # sixteen k-blocks: the ring keeps its two stages beside five AB stages
    assert one.config.get("tcgen05_aux_stages") is None
    assert one.config["tcgen05_ab_stages"] == 5
    assert three.block_sizes == [256, 128, 64]
    assert three.config["tcgen05_aux_load_mode"] == "epi_tma"
    # four k-blocks: the AB ring holds them beside a four-stage ring
    assert three.config["tcgen05_aux_stages"] == 4
    assert three.config["tcgen05_ab_stages"] == 4
    assert round_trip.config["tcgen05_aux_stages"] == 4
    # the narrower tile's two waves of pairs walk the grouped raster
    assert three.config["l2_groupings"] == [TCGEN05_TWO_CTA_SEED_L2_GROUPING]


def test_residuals_shorten_the_groups_of_a_long_sweep() -> None:
    """The residuals of a group pass through L2 beside its rows of A. With
    100 MiB of L2, K = 4096 leaves 16 M tiles to a group of a plain GEMM and
    8 where the epilogue adds three residuals."""
    m, n, k = 4096, 16384, 4096
    groupings = []
    with (
        patch(
            "helion._compiler.cute.tcgen05.search_plan._cuda_num_sms_or_zero",
            return_value=148,
        ),
        patch("helion._compiler.cute.target_facts.l2_bytes", return_value=100 << 20),
    ):
        for kernel, residuals in ((plain_mm_into, 0), (_three_residual_mm, 3)):
            config = kernel._bind_isolated(
                (
                    torch.empty((m, k), dtype=torch.bfloat16),
                    torch.empty((k, n), dtype=torch.bfloat16),
                    *(
                        torch.empty((m, n), dtype=torch.bfloat16)
                        for _ in range(residuals)
                    ),
                    *([torch.empty((m, n), dtype=torch.bfloat16)] * (not residuals)),
                )
            ).config_spec.default_config()
            groupings.append((config.config["block_sizes"][0], config.l2_groupings))
    assert groupings == [(256, [16]), (256, [8])]


@pytest.mark.parametrize(
    ("m", "n", "k", "mode"),
    (
        # an M edge: the producer warp's pair
        (1000, 4096, 4096, "tma"),
        # whole tiles: the epilogue-issued ring
        (8192, 1024, 4096, "epi_tma"),
    ),
)
def test_captured_residual_default_is_the_argument_forms(
    m: int, n: int, k: int, mode: str
) -> None:
    """A TensorMap is provable over an exact-shape operand that the epilogue
    callable captures, as over an argument, so the default of such a kernel
    is the default of the kernel that takes the operand as an argument (it
    was the default of the register reads, which no staged mode reached)."""
    a = torch.empty((m, k), dtype=torch.bfloat16)
    b = torch.empty((k, n), dtype=torch.bfloat16)
    r = torch.empty((m, n), dtype=torch.bfloat16)
    with patch(
        "helion._compiler.cute.tcgen05.search_plan._cuda_num_sms_or_zero",
        return_value=148,
    ):
        argument = rank_two_aux._bind_isolated((a, b, r)).config_spec.default_config()
        captured = epilogue_gemm._bind_isolated(
            (a, b, lambda acc, tile: acc + r[tile[0], tile[1]])
        ).config_spec.default_config()
    assert argument.config["tcgen05_aux_load_mode"] == mode
    assert captured.config == argument.config


@pytest.mark.parametrize(
    ("m", "n", "k", "residual_dtype", "block_k", "ab_stages"),
    (
        # a wide N: the shallowest k-blocks, ten 32-deep stages
        (1000, 4096, 4096, torch.bfloat16, 32, 10),
        # 512 32-deep K tiles would pass the pair's cap: 64-deep ones
        (1000, 4096, 16384, torch.bfloat16, 64, 5),
        # one 256-wide N tile, an FP32 residual
        (19000, 256, 256, torch.float32, 32, 10),
    ),
)
def test_m_edge_residual_default_takes_the_producer_pair(
    m: int,
    n: int,
    k: int,
    residual_dtype: torch.dtype,
    block_k: int,
    ab_stages: int,
) -> None:
    """Rows that one-CTA 128-row tiles do not cover, under a wide N or one
    256-wide N tile, take the persistent 256x256 pair with the residual's TMA
    producer warp, at the shallowest k-blocks within the pair's K-tile cap
    (B200, of the ATen GEMM: 1000x4096x4096 + residual 0.09 on the flat base
    default -> 0.93; FP32 residual: 30000x256x4096 616 -> 91 us, 19000x256x256
    47 -> 21 us)."""
    with patch(
        "helion._compiler.cute.tcgen05.search_plan._cuda_num_sms_or_zero",
        return_value=148,
    ):
        bound = rank_two_aux._bind_isolated(
            (
                torch.empty((m, k), dtype=torch.bfloat16),
                torch.empty((k, n), dtype=torch.bfloat16),
                torch.empty((m, n), dtype=residual_dtype),
            )
        )
        config = bound.config_spec.default_config()
    assert config.block_sizes == [256, 256, block_k]
    assert config.config["tcgen05_ab_stages"] == ab_stages
    assert config.config["tcgen05_cluster_m"] == 2
    assert config.config["tcgen05_aux_load_mode"] == "tma"
    assert config.config["tcgen05_strategy"] == "role_local_with_scheduler"


@pytest.mark.parametrize(
    ("residuals", "block_sizes", "cluster_m", "ab_stages", "keeps_producer"),
    (
        # beside one residual's ring: the bytes of two 128-deep stages of the
        # BF16 pair, four 64-deep and eight 32-deep ones
        (1, [256, 256, 64], 2, 4, True),
        (1, [256, 256, 32], 2, 8, True),
        # three 128-deep stages overshoot the cap
        (1, [256, 256, 128], 2, 3, False),
        # one CTA holds both operands: four 64-deep 128x256 stages are 192 KB
        (1, [128, 256, 64], 1, 4, False),
        # three residuals' rings leave room for six 32-deep stages, not eight
        (3, [256, 256, 32], 2, 8, False),
        (3, [256, 256, 32], 2, 6, True),
    ),
)
def test_aux_producer_warp_admits_the_ring_the_arena_leaves(
    residuals: int,
    block_sizes: list[int],
    cluster_m: int,
    ab_stages: int,
    keeps_producer: bool,
) -> None:
    """The residuals' producer warp keeps an AB ring the arena model fits
    beside its rings (one per residual) and the C ring; a deeper one drops
    the warp in the search and is refused by codegen."""
    m, n, k = 4096, 4096, 4096
    lhs = torch.empty((m, k), dtype=torch.bfloat16)
    rhs = torch.empty((k, n), dtype=torch.bfloat16)
    res = [torch.empty((m, n), dtype=torch.bfloat16) for _ in range(residuals)]
    kernel = rank_two_aux if residuals == 1 else _three_residual_mm
    with patch(
        "helion._compiler.cute.tcgen05.search_plan._cuda_num_sms_or_zero",
        return_value=148,
    ):
        bound = kernel._bind_isolated((lhs, rhs, *res))
        config = {
            "block_sizes": block_sizes,
            "tcgen05_cluster_m": cluster_m,
            "tcgen05_ab_stages": ab_stages,
            "tcgen05_c_stages": 2,
            "tcgen05_strategy": "role_local_with_scheduler",
            "tcgen05_warp_spec_scheduler_warps": 1,
            "tcgen05_warp_spec_c_input_warps": 1,
        }
        repair._fix_with_scheduler_search_config(bound.config_spec.tcgen05, config)
        assert (config["tcgen05_warp_spec_c_input_warps"] == 1) is keeps_producer
        producer = helion.Config(
            block_sizes=block_sizes,
            l2_groupings=[1],
            pid_type="persistent_interleaved",
            tcgen05_cluster_m=cluster_m,
            tcgen05_ab_stages=ab_stages,
            tcgen05_acc_stages=2,
            tcgen05_c_stages=2,
            tcgen05_strategy="role_local_with_scheduler",
            tcgen05_warp_spec_scheduler_warps=1,
            tcgen05_warp_spec_c_input_warps=1,
            tcgen05_aux_load_mode="tma",
        )
        if not keeps_producer:
            # The strict normalizer refuses the overflowing rings ahead of
            # codegen (``_normalize_aux_producer_ab_stages``).
            with pytest.raises(exc.InvalidConfig, match="incompatible"):
                bound.to_code(producer)
            return
        code = bound.to_code(producer)
    assert "tcgen05_aux_pipeline.producer_acquire(" in code
    assert f"make_tma_umma_pipeline(num_stages={ab_stages}" in code


@pytest.mark.parametrize(
    ("kernel", "residuals", "c_stages"),
    ((two_residual_aux, 2, 4), (_three_residual_mm, 3, 2)),
)
def test_direct_store_producer_prices_no_c_ring(
    kernel: Kernel, residuals: int, c_stages: int
) -> None:
    """A direct store allocates no C ring and is priced without one: two
    128-deep pair stages fit beside two residuals' rings where the TMA
    store's four C stages overflow (262 KB of 232; NVVM refuses it), and
    beside three residuals' rings where even two C stages overflow."""
    m, n, k = 4096, 4096, 4096
    args = (
        torch.empty((m, k), dtype=torch.bfloat16),
        torch.empty((k, n), dtype=torch.bfloat16),
        *(torch.empty((m, n), dtype=torch.bfloat16) for _ in range(residuals)),
    )
    values = {
        "block_sizes": [256, 256, 128],
        "l2_groupings": [1],
        "pid_type": "persistent_interleaved",
        "tcgen05_cluster_m": 2,
        "tcgen05_ab_stages": 2,
        "tcgen05_acc_stages": 2,
        "tcgen05_c_stages": c_stages,
        "tcgen05_strategy": "role_local_with_scheduler",
        "tcgen05_warp_spec_scheduler_warps": 1,
        "tcgen05_warp_spec_c_input_warps": 1,
        "tcgen05_aux_load_mode": "tma",
    }
    with patch(
        "helion._compiler.cute.tcgen05.search_plan._cuda_num_sms_or_zero",
        return_value=148,
    ):
        bound = kernel._bind_isolated(args)
        with pytest.raises(exc.InvalidConfig, match="incompatible"):
            bound.to_code(helion.Config(**values))
        code = bound.to_code(helion.Config(**values, tcgen05_c_store_mode="direct"))
    assert "tcgen05_aux_pipeline.producer_acquire(" in code


def test_m_edge_producer_pair_default_prices_every_residual_ring() -> None:
    """Over an M edge with two residuals, the producer pair's default takes
    the deepest AB ring the arena model fits beside both rings: eight 32-deep
    stages at two C stages (beside four C stages only six fit; eight are 262
    KB of 232, which NVVM refused). B200, bf16 1000x4096x4096 + two
    residuals: 32.2 us at six stages and four C stages, 31.3 at eight and
    two."""
    m, n, k = 1000, 4096, 1088
    with patch(
        "helion._compiler.cute.tcgen05.search_plan._cuda_num_sms_or_zero",
        return_value=148,
    ):
        bound = two_residual_aux._bind_isolated(
            (
                torch.empty((m, k), dtype=torch.bfloat16),
                torch.empty((k, n), dtype=torch.bfloat16),
                torch.empty((m, n), dtype=torch.bfloat16),
                torch.empty((m, n), dtype=torch.bfloat16),
            )
        )
        config = bound.config_spec.default_config()
    assert config.block_sizes == [256, 256, 32]
    assert config.config["tcgen05_aux_load_mode"] == "tma"
    assert config.config["tcgen05_ab_stages"] == 8
    assert config.config["tcgen05_c_stages"] == 2


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _residual_power_mm(
    a: torch.Tensor, b: torch.Tensor, r: torch.Tensor
) -> torch.Tensor:
    """``acc + r ** 2**24`` as 24 nested squares: every level reads the
    previous one twice, so the chain is a DAG of 24 shared subtrees with no
    transcendental, which a classifier must walk to its leaves."""
    m, k = a.shape
    n = b.shape[1]
    out = torch.empty_like(r)
    for rows, cols in hl.tile((m, n)):
        acc = hl.zeros((rows, cols), dtype=torch.float32)
        for inner in hl.tile(k):
            acc = torch.addmm(acc, a[rows, inner], b[inner, cols])
        t = r[rows, cols].to(torch.float32)
        for _ in hl.static_range(24):
            t = t * t
        out[rows, cols] = (acc + t).to(out.dtype)
    return out


def test_transcendental_fact_walks_shared_subtrees_once() -> None:
    """The transcendental fact walks the whole chain once per node, by
    identity: a walk without the identity set visits 2**24 nodes here, and
    hashing the value-compared nodes rehashes each shared subtree. The bind
    expands each node's children a few dozen times in all (once per walk),
    not millions."""
    m, n, k = 8192, 1024, 1024
    calls = 0

    def counted(expr: object) -> tuple[object, ...]:
        nonlocal calls
        calls += 1
        return children(expr)

    children = cute_epilogue._tensor_expr_children
    with (
        patch(
            "helion._compiler.cute.tcgen05.search_plan._cuda_num_sms_or_zero",
            return_value=148,
        ),
        patch.object(cute_epilogue, "_tensor_expr_children", counted),
    ):
        bound = _residual_power_mm._bind_isolated(
            (
                torch.empty((m, k), dtype=torch.bfloat16),
                torch.empty((k, n), dtype=torch.bfloat16),
                torch.empty((m, n), dtype=torch.bfloat16),
            )
        )
        facts = bound.config_spec._cute_tcgen05_config.pipeline_smem_facts
    assert facts is not None
    assert not facts.epilogue_transcendental
    assert 0 < calls < 10_000


def test_narrow_n_m_edge_default_takes_the_256xn_pair() -> None:
    """A GEMM one 128-wide N tile wide over an M edge defaults to the
    persistent CtaGroup.TWO 256x128 pair: the proved-schedule seeds all ask
    for whole tiles, and the 256x256 projection would run half of each MMA
    past N (30000x128x4096 + residual on B200: the flat 128x16 base default
    0.19 of the ATen GEMM, the 256x128 pair 0.86)."""
    m, n, k = 19000, 128, 256
    with patch(
        "helion._compiler.cute.tcgen05.search_plan._cuda_num_sms_or_zero",
        return_value=148,
    ):
        bound = rank_two_aux._bind_isolated(
            (
                torch.empty((k, m), dtype=torch.bfloat16).T,
                torch.empty((k, n), dtype=torch.bfloat16),
                torch.empty((m, n), dtype=torch.float32),
            )
        )
        config = bound.config_spec.default_config()
        assert config.block_sizes == [256, 128, 64]
        assert config.config["tcgen05_cluster_m"] == 2
        assert config.config["pid_type"] == "persistent_interleaved"
        # Every two-CTA sample runs the 256 x 128 pair too, whatever its
        # sampled M and N tiles.
        for block_sizes in ([128, 128, 64], [128, 64, 64], [512, 128, 64]):
            sampled = {
                **config.config,
                "block_sizes": block_sizes,
                "tcgen05_ab_stages": 4,
            }
            bound.config_spec.normalize(sampled, _fix_invalid=True)
            assert sampled["block_sizes"] == [256, 128, 64]


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _residual_atomic_mm(
    a: torch.Tensor, b: torch.Tensor, residual: torch.Tensor, counter: torch.Tensor
) -> torch.Tensor:
    """``acc + residual`` beside an atomic counter."""
    m, k = a.shape
    n = b.shape[1]
    out = torch.empty_like(residual)
    for rows, cols in hl.tile((m, n)):
        acc = hl.zeros((rows, cols), dtype=torch.float32)
        for inner in hl.tile(k):
            acc = torch.addmm(acc, a[rows, inner], b[inner, cols])
        out[rows, cols] = (acc + residual[rows, cols].to(torch.float32)).to(out.dtype)
        hl.atomic_add(counter, [0], 1)
    return out


def test_m_edge_pair_default_keeps_64_deep_blocks_without_a_producer_ring() -> None:
    """Six residuals' rings leave no room for two AB stages beside them even
    at 32-deep k-blocks (one ring each: 32 + 32 + 6 x 32 KB of 232), so the
    projection keeps the pair's register loads, and with them the M-edge
    default's 64-deep k-blocks (the shallow ones only serve the producer's
    ring)."""
    m, n, k = 1000, 4096, 1024
    args = (
        torch.empty((m, k), dtype=torch.bfloat16),
        torch.empty((k, n), dtype=torch.bfloat16),
        *(torch.empty((m, n), dtype=torch.bfloat16) for _ in range(6)),
    )
    with patch(
        "helion._compiler.cute.tcgen05.search_plan._cuda_num_sms_or_zero",
        return_value=148,
    ):
        bound = _six_residual_mm._bind_isolated(args)
        config = bound.config_spec.default_config()
        bound.to_code(config)
    assert config.block_sizes == [256, 256, 64]
    assert config.config.get("tcgen05_aux_load_mode") != "tma"


def test_m_edge_pair_default_renders_beside_masks_atomics_and_offsets() -> None:
    """Over an M edge the pair's producer warp takes only an operand its ring
    carries and a TensorMap proves, and no default runs an atomic beside the
    warp roles: a boolean mask alone keeps the pair's register loads, an
    atomic the flat base default, and a residual off its 16-byte alignment
    the register loads at 64-deep k-blocks. Each default renders its source
    (CPU codegen; ``test_cute_tcgen05_flat_edge_gpu`` runs the residual
    defaults)."""
    m, n, k = 1000, 4096, 1024
    a = torch.empty((m, k), dtype=torch.bfloat16)
    b = torch.empty((k, n), dtype=torch.bfloat16)
    shifted = torch.empty((m * n + 1,), dtype=torch.bfloat16)[1:].view(m, n)
    with patch(
        "helion._compiler.cute.tcgen05.search_plan._cuda_num_sms_or_zero",
        return_value=148,
    ):
        configs = []
        for bound in (
            dropout_mm_into._bind_isolated(
                (
                    a,
                    b,
                    torch.empty((m, n), dtype=torch.bool),
                    torch.empty((m, n), dtype=torch.bfloat16),
                )
            ),
            _residual_atomic_mm._bind_isolated(
                (
                    a,
                    b,
                    torch.empty((m, n), dtype=torch.bfloat16),
                    torch.zeros((1,), dtype=torch.int32),
                )
            ),
            rank_two_aux._bind_isolated((a, b, shifted)),
        ):
            config = bound.config_spec.default_config()
            bound.to_code(config)
            configs.append(config.config)
    mask, atomic, offset = configs
    assert mask["tcgen05_cluster_m"] == 2
    assert mask.get("tcgen05_aux_load_mode", "simt") == "simt"
    assert atomic.get("tcgen05_cluster_m", 1) == 1
    assert atomic.get("pid_type", "flat") == "flat"
    assert offset.get("tcgen05_aux_load_mode", "simt") == "simt"
    assert offset["block_sizes"][-1] == 64


def test_column_major_output_keeps_pre_acc_wait_off_the_128_row_pair() -> None:
    """Beside a column-major output the 128-row CTA pair loads its rows after
    the accumulator wait (the whole-row load before it fails in CuTe):
    normalization repairs or refuses ``pre_acc_wait`` there and the seeds
    offer only ``post_acc_wait``, while the 256-row pairs keep both."""
    m, n, k = 512, 2048, 512
    args = (
        torch.empty((m, k), dtype=torch.bfloat16),
        torch.empty((k, n), dtype=torch.bfloat16),
        torch.empty((n,), dtype=torch.bfloat16),
        torch.empty((n, m), dtype=torch.bfloat16).T,
    )
    with patch(
        "helion._compiler.cute.tcgen05.search_plan._cuda_num_sms_or_zero",
        return_value=148,
    ):
        spec = bias_mm_into._bind_isolated(args).config_spec
    placements = {
        (seed.block_sizes[0], seed.config.get("tcgen05_aux_load_placement"))
        for seed in spec.compiler_seed_configs
        if seed.config.get("tcgen05_cluster_m") == 2
    }
    assert (128, "pre_acc_wait") not in placements
    assert {(128, "post_acc_wait"), (256, "pre_acc_wait")} <= placements
    pair = next(
        seed
        for seed in spec.compiler_seed_configs
        if seed.block_sizes[0] == 128 and seed.config.get("tcgen05_cluster_m") == 2
    )
    sampled = helion.Config(
        **{**pair.config, "tcgen05_aux_load_placement": "pre_acc_wait"}
    )
    with pytest.raises(helion.exc.InvalidConfig, match="128-row CTA pair"):
        spec.normalize(helion.Config(**sampled.config))
    spec.normalize(sampled, _fix_invalid=True)
    assert sampled.config["tcgen05_aux_load_placement"] == "post_acc_wait"


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _scaled_bmm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """``0.125 * bmm(a, b)``."""
    batch, m, k = a.shape
    n = b.shape[2]
    out = torch.empty((batch, m, n), dtype=a.dtype, device=a.device)
    for tile_b, tile_m, tile_n in hl.tile((batch, m, n)):
        acc = hl.zeros((tile_b, tile_m, tile_n), dtype=torch.float32)
        for inner in hl.tile(k):
            acc = torch.baddbmm(acc, a[tile_b, tile_m, inner], b[tile_b, inner, tile_n])
        out[tile_b, tile_m, tile_n] = (acc * 0.125).to(out.dtype)
    return out


@pytest.mark.parametrize(
    ("shape", "block_sizes", "pid_type", "ctas", "ab_stages"),
    (
        # whole tiles, one after another, with a deep ring of operands: 31.0 us
        # on GB300, 37.3 with a launch for each
        ((1024, 256, 64, 256), [1, 128, 64, 64], "persistent_interleaved", 1, 8),
        # 64 rows by the widest dividing N tile; eight k-blocks
        ((384, 64, 512, 512), [1, 64, 256, 64], "persistent_interleaved", 1, 4),
        # K below one 64-deep k-block: a 32-deep one (9.0 us, 11.2 launched)
        ((1024, 128, 128, 32), [1, 128, 128, 32], "persistent_interleaved", 1, 12),
        # K ends within a 64-deep block: a pair, whose TMA fills the rest with
        # zeros (14.4 us, 16.9 with one CTA and 32-deep blocks)
        ((1024, 128, 128, 96), [1, 128, 128, 64], "persistent_blocked", 2, 12),
    ),
)
def test_narrow_batched_default_takes_the_tile_of_its_extents(
    shape: tuple[int, int, int, int],
    block_sizes: list[int],
    pid_type: str,
    ctas: int,
    ab_stages: int,
) -> None:
    """Per-batch matrices narrower than 128 rows or columns, or with a K not
    whole in 64-deep k-blocks, default to the tile of their extents (B200, of
    the ATen GEMM: 1024 x 256x64x256 + scale 1.09, 384 x 64x512x512 1.03,
    1024 x 128x128x32 0.98), not the 64x16 base."""
    batch, m, n, k = shape
    with patch(
        "helion._compiler.cute.tcgen05.search_plan._cuda_num_sms_or_zero",
        return_value=148,
    ):
        bound = _scaled_bmm._bind_isolated(
            (
                torch.empty((batch, m, k), dtype=torch.bfloat16),
                torch.empty((batch, k, n), dtype=torch.bfloat16),
            )
        )
        config = bound.config_spec.default_config()
        bound.to_code(config)
    assert config.block_sizes == block_sizes
    assert config.config["pid_type"] == pid_type
    assert config.config["tcgen05_ab_stages"] == ab_stages
    assert config.config["tcgen05_cluster_m"] == ctas
    # the persistent CTAs walk the batches slowest, ungrouped
    assert config.config["tcgen05_batch_raster"] == "batch_slowest"
    assert config.config["l2_groupings"] == [1]


# Rows of 201 bf16 (402 bytes) take no 16-byte store: the flat 64x128 tile
# stores through the staged SMEM tile, at one AB stage over one k-block and
# two over two; rows of 208 (416 bytes) keep the direct vector copy.
@pytest.mark.parametrize(
    ("k", "row", "ab_stages", "staged"),
    ((64, 201, 1, True), (128, 201, 2, True), (64, 208, None, False)),
)
def test_unaligned_rows_store_through_the_staged_tile(
    k: int, row: int, ab_stages: int | None, staged: bool
) -> None:
    with patch(
        "helion._compiler.cute.tcgen05.search_plan._cuda_num_sms_or_zero",
        return_value=148,
    ):
        args, _padded = scaled_bmm_args(32, 200, 200, k, row=row, device=CPU_DEVICE)
        bound = scaled_bmm_into._bind_isolated(args)
        config = bound.config_spec.default_config()
        source = bound.to_code(config)
        # the search keeps one AB stage only where it is all the K loop fills
        sample = {**config.config, "tcgen05_ab_stages": 1}
        bound.config_spec.normalize(sample, _fix_invalid=True)
    assert ("tcgen05_staged_tile" in source) is staged
    if staged:
        assert config.block_sizes == [1, 64, 128, 64]
        assert config.config["pid_type"] == "flat"
        assert config.config["tcgen05_ab_stages"] == ab_stages
        assert sample["tcgen05_ab_stages"] == ab_stages
        # each warp stores its 16 rows, lane l column 32 * c + l
        assert "_staged_col = cutlass.Int32(_staged_c * 32) + " in source


@pytest.mark.parametrize("n", range(193, 200))
def test_padded_rows_store_their_last_columns_in_few_pieces(n: int) -> None:
    """Whole vectors store 192 of 197 columns that lie 200 apart. A store of 4
    elements and a store of 1 take the rest: each column once, no padding. If
    the output starts between two vectors, all of these stores are narrower."""
    a, b, _ = bf16_mm_args(200, n, 64)
    out = torch.empty_strided((200, n), (200, 1), dtype=a.dtype)
    config = helion.Config(block_sizes=[128, 64, 64], pid_type="flat")
    with gb300_target(), forbid_cuda_work():
        code = plain_mm_into._bind_isolated((a, b, out)).to_code(config)
    _, edge = full_and_edge_store_bodies(code)
    pieces = [int(width) for width in re.findall(r"const_expr\((\d) < ", edge)]
    predicates = re.findall(r"_chunk_pred = (.+)", edge)
    assert sum(pieces) == n % 8
    for vector in (8, 4, 2, 1):
        names = {
            "tcgen05_num_bits": 16 * vector,
            "cutlass": SimpleNamespace(BFloat16=SimpleNamespace(width=16)),
        }
        stores = [
            (vector, predicates[0]),
            *(
                (width, predicate)
                for width, predicate in zip(pieces, predicates[1:], strict=True)
                if width < vector
            ),
        ]
        columns = [
            column + i
            for width, predicate in stores
            for column in range(0, 200, width)
            if eval(predicate, names, {"_coord": (0, column)})
            for i in range(width)
        ]
        assert sorted(columns) == list(range(n))


@pytest.mark.parametrize("column_major", [False, True])
def test_pair_stores_through_an_unaligned_output(column_major: bool) -> None:
    """Both orientations of the same physical destination. A T2R thread
    owns a row, so only row-major stores need the warp transpose in SMEM."""
    a, b, out = bf16_mm_args(1024, 515, 512)
    args = (b.T, a.T, out.T) if column_major else (a, b, out)
    config = helion.Config(
        block_sizes=[256, 256, 128],
        pid_type="persistent_interleaved",
        tcgen05_cluster_m=2,
        tcgen05_ab_stages=3,
    )
    with gb300_target(), forbid_cuda_work():
        code = plain_mm_into._bind_isolated(args).to_code(config)
    assert "CtaGroup.TWO" in code
    if column_major:
        full, edge = full_and_edge_store_bodies(code)
        assert "cute.copy(tcgen05_simt_atom, tcgen05_tTR_rD" in full
        assert "num_bits_per_copy=cutlass.BFloat16.width" in edge
        assert "tcgen05_edge_dst, pred=tcgen05_edge_pred)" in edge
        assert "tcgen05_tTR_rD[_edge_i]" not in edge
        assert "tcgen05_staged_tile" not in code
    else:
        # Three AB stages leave room for one 128x64 fragment per CTA.
        assert "tcgen05_staged_tile" in code
        assert "cute.make_layout((128, 64), stride=(72, 1))" in code
        assert "tcgen05_staged_bounds" in code
        assert "cute.make_identity_tensor((1024, 515))" in code
        assert "tcgen05_staged_barrier.arrive_and_wait()" in code


@pytest.mark.parametrize(
    ("shape", "run"),
    [((64, 40, 1), 1), ((64, 1), 0), ((1, 64, 40), 2), ((1, 1), None)],
)
def test_tma_store_run_skips_dims_of_one_element(
    shape: tuple[int, ...], run: int | None
) -> None:
    # Strides are (40, 1, 1) for the first shape and (1, 1) for the second.
    assert tcgen05_tma_store_run(torch.empty(shape)) == run


def test_swapped_tma_packet_bounds() -> None:
    a = torch.empty(4096, 512, dtype=torch.bfloat16)
    b = torch.empty(1004, 512, dtype=a.dtype).T
    out = torch.empty(4096, 1024, dtype=a.dtype)[:, :1004]
    config = helion.Config(
        block_sizes=[256, 256, 64],
        pid_type="persistent_blocked",
        tcgen05_cluster_m=2,
        tcgen05_tile_n=224,
        tcgen05_swap_ab=True,
        tcgen05_ab_stages=4,
    )
    with gb300_target(), forbid_cuda_work():
        code = plain_mm_into._bind_isolated((a, b, out)).to_code(config)
    assert "'d_extents': [4096, 1004]" in code
    assert "'d_tma_extents': [4096, 1000]" in code
    assert "_coord[0] >= 1000 and cute.elem_less(_coord, (1004, 4096))" in code


def test_a_persistent_auxiliary_store_stages_unaligned_rows() -> None:
    a, b, out = bf16_mm_args(1024, 515, 512)
    bias = torch.empty(515, dtype=out.dtype)
    config = helion.Config(
        block_sizes=[128, 128, 64],
        pid_type="persistent_interleaved",
        tcgen05_ab_stages=2,
    )
    with gb300_target(), forbid_cuda_work():
        code = bias_mm_into._bind_isolated((a, b, bias, out)).to_code(config)
    assert "tcgen05_staged_tile" in code
    assert "tcgen05_staged_bounds" in code


@pytest.mark.parametrize("l2_grouping", [1, 4])
@pytest.mark.parametrize("cluster_m", [1, 2])
@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64])
def test_a_persistent_tile_has_the_type_of_the_indices(
    l2_grouping: int, cluster_m: int, index_dtype: torch.dtype
) -> None:
    """The scheduler counts in Int32. An output of more than 2**31 elements, whose
    kernel has Int64 indices, needs the first element of a tile in Int64 too."""
    kernel = helion.kernel(
        bias_mm_into.fn,
        backend="cute",
        static_shapes=True,
        autotune_effort="none",
        index_dtype=index_dtype,
    )
    a, b, out = bf16_mm_args(4096, 515, 512)
    config = helion.Config(
        block_sizes=[128 * cluster_m, 128, 64],
        l2_groupings=[l2_grouping],
        pid_type="persistent_interleaved",
        tcgen05_cluster_m=cluster_m,
        tcgen05_ab_stages=2,
    )
    with gb300_target(), forbid_cuda_work():
        bias = torch.empty(515, dtype=out.dtype)
        code = kernel._bind_isolated((a, b, bias, out)).to_code(config)
    tiles = re.findall(r"^ *virtual_pid = (.*)", code, re.MULTILINE)
    assert tiles
    wide = index_dtype == torch.int64
    assert all(("cutlass.Int64(tcgen05_" in tile) == wide for tile in tiles), tiles


@pytest.mark.parametrize(
    ("rows", "settings", "index_dtype"),
    [
        (4096, {}, torch.int32),
        (65536, {}, torch.int64),
        (65536, {"index_dtype": torch.int32}, torch.int32),
        # (such a kernel serves other sizes than those it is traced with)
        (65536, {"static_shapes": False}, torch.int32),
    ],
)
def test_the_indices_reach_an_output_that_the_kernel_creates(
    rows: int, settings: dict[str, object], index_dtype: torch.dtype
) -> None:
    """65,536 x 50,257 elements, of which the small arguments tell nothing."""

    def logits(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        out = torch.empty([x.size(0), w.size(1)], dtype=x.dtype, device=x.device)
        for tile_m, tile_n in hl.tile(out.size()):
            acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
            for tile_k in hl.tile(x.size(1)):
                acc = torch.addmm(acc, x[tile_m, tile_k], w[tile_k, tile_n])
            out[tile_m, tile_n] = acc.to(out.dtype)
        return out

    options = {"static_shapes": True, "autotune_effort": "none", **settings}
    kernel = helion.kernel(logits, backend="cute", **options)
    x = torch.empty(rows, 64, dtype=torch.bfloat16)
    w = torch.empty(50257, 64, dtype=torch.bfloat16).T
    with gb300_target(), forbid_cuda_work():
        bound = kernel._bind_isolated((x, w))
        assert bound.env.index_dtype == index_dtype
        assert bound.to_code()


def test_a_size_that_is_an_argument_does_not_choose_the_indices() -> None:
    """The next call may ask for another number of columns."""

    @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
    def repeated(x: torch.Tensor, columns: int) -> torch.Tensor:
        out = torch.empty([x.size(0), columns], dtype=x.dtype, device=x.device)
        for tile_m, tile_n in hl.tile(out.size()):
            out[tile_m, tile_n] = x[tile_m][:, None]
        return out

    x = torch.empty(65536, dtype=torch.bfloat16)
    with gb300_target(), forbid_cuda_work():
        bound = repeated._bind_isolated((x, 50257))
    assert bound.env.index_dtype == torch.int32


@pytest.mark.parametrize("columns", (64, 50257))
def test_a_stride_that_is_an_argument_leaves_the_number_of_elements(
    columns: int,
) -> None:
    @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
    def outer(x: torch.Tensor, y: torch.Tensor, pitch: int) -> torch.Tensor:
        shape = x.size(0), y.size(0)
        out = torch.empty_strided(shape, (pitch, 1), dtype=x.dtype, device=x.device)
        for tile_m, tile_n in hl.tile(shape):
            out[tile_m, tile_n] = x[tile_m][:, None] * y[tile_n][None, :]
        return out

    x, y = (torch.empty(size, dtype=torch.bfloat16) for size in (65536, columns))
    with gb300_target(), forbid_cuda_work():
        bound = outer._bind_isolated((x, y, 50264))
    wide = columns == 50257
    assert bound.env.index_dtype == (torch.int64 if wide else torch.int32)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _two_output_mm_into(
    a: torch.Tensor, b: torch.Tensor, out: torch.Tensor, out2: torch.Tensor
) -> None:
    m, k = a.shape
    n = b.shape[1]
    for rows, cols in hl.tile((m, n)):
        acc = hl.zeros((rows, cols), dtype=torch.float32)
        for inner in hl.tile(k):
            acc = torch.addmm(acc, a[rows, inner], b[inner, cols])
        out[rows, cols] = acc.to(torch.bfloat16)
        out2[rows, cols] = (acc * 2).to(torch.bfloat16)


def test_staged_store_of_a_wider_output_stops_at_the_gemm_extents() -> None:
    """A 1001-wide output (2002-byte rows) written over N=1000 stages its
    rows and bounds the staged copy at the GEMM's (M, N), not the
    destination's shape, whose column 1000 another writer owns."""
    args = (
        torch.empty((1000, 512), dtype=torch.bfloat16),
        torch.empty((512, 1000), dtype=torch.bfloat16),
        torch.empty((1000, 1001), dtype=torch.bfloat16),
    )
    code = plain_mm_into._bind_isolated(args).to_code(
        helion.Config(block_sizes=[128, 128, 64], l2_groupings=[1])
    )
    assert "tcgen05_staged_bounds" in code
    assert "cute.make_identity_tensor((1000, 1000))" in code
    assert "cute.make_identity_tensor((1000, 1001))" not in code


def test_two_unaligned_outputs_keep_the_direct_store() -> None:
    """Each store site would allocate its own staged tile beside the AB
    ring: two outputs into 1001-element rows keep the direct copy, where one
    output stages its tile at the same config (normalization takes the
    sampled 64-row tile to the 128x128 one; at two AB stages it leaves room
    for one staged tile)."""
    m, n, k = 1000, 1000, 512
    config = {
        "block_sizes": [64, 128, 64],
        "pid_type": "flat",
        "tcgen05_persistence_model": "non_persistent",
        "tcgen05_ab_stages": 2,
        "tcgen05_cluster_m": 1,
        "tcgen05_cluster_n": 1,
        "tcgen05_cta_group": "auto",
    }

    def unaligned() -> torch.Tensor:
        return torch.empty((m, n + 1), dtype=torch.bfloat16)[:, :n]

    operands = (
        torch.empty((m, k), dtype=torch.bfloat16),
        torch.empty((k, n), dtype=torch.bfloat16),
    )
    with patch(
        "helion._compiler.cute.tcgen05.search_plan._cuda_num_sms_or_zero",
        return_value=148,
    ):
        sources = []
        for kernel, outputs in (
            (plain_mm_into, (unaligned(),)),
            (_two_output_mm_into, (unaligned(), unaligned())),
        ):
            bound = kernel._bind_isolated((*operands, *outputs))
            sources.append(
                bound.to_code(
                    helion.Config(
                        **{**bound.config_spec.default_config().config, **config}
                    )
                )
            )
    one, two = sources
    assert "tcgen05_staged_tile" in one
    assert "cute.gemm(" in two
    assert "tcgen05_staged_tile" not in two


# The direct entry over whole 256x256 tiles, and a promoted pair seed over
# many waves and over one (whose seed carries no grouping).
@pytest.mark.parametrize(
    ("shape", "block_sizes", "ffi"),
    (
        ((256, 512, 1024, 64), [1, 256, 256, 64], True),
        ((75, 256, 256, 64), [1, 256, 128, 64], False),
        ((37, 256, 256, 256), [1, 256, 128, 64], False),
    ),
)
def test_batched_pair_default_walks_batches_slowest(
    shape: tuple[int, int, int, int], block_sizes: list[int], ffi: bool
) -> None:
    """A batched pair default walks its batches slowest and ungrouped, so
    the pairs share one batch's A and B tiles at the same time (B200, 256 x
    512x1024x64 on the direct entry: 0.78 -> 0.90 of the ATen bmm)."""
    batch, m, n, k = shape
    with patch(
        "helion._compiler.cute.tcgen05.search_plan._cuda_num_sms_or_zero",
        return_value=148,
    ):
        bound = _scaled_bmm._bind_isolated(
            (
                torch.empty((batch, m, k), dtype=torch.bfloat16),
                torch.empty((batch, k, n), dtype=torch.bfloat16),
            )
        )
        config = bound.config_spec.default_config()
        bound.to_code(config)
    assert config.block_sizes == block_sizes
    assert config.config["tcgen05_cluster_m"] == 2
    assert config.config["tcgen05_tvm_ffi_launch"] is ffi
    assert config.config["tcgen05_batch_raster"] == "batch_slowest"
    assert config.config["l2_groupings"] == [1]


# Window attention's batches of matrices inside one tile.
@pytest.mark.parametrize(
    ("shape", "a_m_major", "b_k_major", "block_sizes", "ctas"),
    (
        # 112-byte rows TMA addresses
        ((4096, 56, 56, 32), False, False, [1, 64, 64, 32], 1),
        # 49 columns: 98-byte output rows, a K-major B
        ((4096, 49, 49, 32), False, True, [1, 64, 64, 32], 1),
        # a 49-deep K: two 32-deep k-blocks, an M-major A
        ((4096, 32, 49, 49), True, False, [1, 64, 64, 32], 1),
        # 200 rows: a partial last pair per matrix (GB300: 19.3 us, and 25.1
        # with a launch for each 64 rows)
        ((768, 200, 64, 200), False, False, [1, 128, 64, 128], 2),
        # 196 columns (392-byte output rows): 128-wide tiles
        ((768, 196, 196, 64), False, True, [1, 64, 128, 64], 1),
    ),
)
def test_many_small_batched_matrices_take_zero_filled_tiles(
    shape: tuple[int, int, int, int],
    a_m_major: bool,
    b_k_major: bool,
    block_sizes: list[int],
    ctas: int,
) -> None:
    """Many batched matrices about as large as one tile run in zero-filled
    tiles, not the SIMT lowering or the base 64x16x16 tile
    (B200, of the ATen bmm: 32768 x 56x56x32 0.010 -> 0.59, 32768 x
    49x49x32 0.023 -> 0.93, 32768 x 32x49x49 0.068 -> 1.34, 768 x
    200x64x200 0.008 -> 0.73, 768 x 196x196x64 0.016 -> 0.79)."""
    batch, m, n, k = shape
    a = (
        torch.empty((batch, k, m), dtype=torch.bfloat16).transpose(1, 2)
        if a_m_major
        else torch.empty((batch, m, k), dtype=torch.bfloat16)
    )
    b = (
        torch.empty((batch, n, k), dtype=torch.bfloat16).transpose(1, 2)
        if b_k_major
        else torch.empty((batch, k, n), dtype=torch.bfloat16)
    )
    with patch(
        "helion._compiler.cute.tcgen05.search_plan._cuda_num_sms_or_zero",
        return_value=148,
    ):
        bound = _scaled_bmm._bind_isolated((a, b))
        config = bound.config_spec.default_config()
        bound.to_code(config)
    assert config.block_sizes == block_sizes
    assert config.config["tcgen05_cluster_m"] == ctas
    assert (config.config["pid_type"] == "flat") is (ctas == 1)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _scores_into(a: torch.Tensor, b: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """``out = 0.125 * bmm(a, b)`` into a caller's (padded) output."""
    batch, m, k = a.shape
    n = b.shape[2]
    for tile_b, tile_m, tile_n in hl.tile((batch, m, n)):
        acc = hl.zeros((tile_b, tile_m, tile_n), dtype=torch.float32)
        for inner in hl.tile(k):
            acc = torch.baddbmm(acc, a[tile_b, tile_m, inner], b[tile_b, inner, tile_n])
        out[tile_b, tile_m, tile_n] = (acc * 0.125).to(out.dtype)
    return out


def test_unaligned_batched_output_takes_the_one_cta_tile() -> None:
    """Attention scores stored into 1001-element rows (no TMA store) take
    the one-CTA 64x128 tile, not the base 64x16x16 one (B200, 64 x
    1000x1000x64 + mask, of the ATen bmm: 0.008 -> 0.35)."""
    args = (
        torch.empty((64, 1000, 64), dtype=torch.bfloat16),
        torch.empty((64, 1000, 64), dtype=torch.bfloat16).transpose(1, 2),
        torch.empty((64, 1000, 1001), dtype=torch.bfloat16)[:, :, :1000],
    )
    with patch(
        "helion._compiler.cute.tcgen05.search_plan._cuda_num_sms_or_zero",
        return_value=148,
    ):
        bound = _scores_into._bind_isolated(args)
        config = bound.config_spec.default_config()
        bound.to_code(config)
    assert config.block_sizes == [1, 64, 128, 64]
    assert config.config["pid_type"] == "flat"


def test_batched_output_wider_than_n_stores_stop_at_the_gemm_extents() -> None:
    """Matrices 96 columns wide written over N = 80: the flat edge store
    predicates at the GEMM's (M, N), not at the destination's, whose columns
    past N the loops never cover (eager leaves them as they are). Over
    whole tiles (N = 64) the TMA store's (M, N, L) TensorMap view stops at
    N as well (``d_extents``)."""
    config = helion.Config(block_sizes=[1, 128, 64, 64], pid_type="flat")
    codes = {}
    for n in (80, 64):
        bound = _scores_into._bind_isolated(
            (
                torch.empty((4, 128, 128), dtype=torch.bfloat16),
                torch.empty((4, n, 128), dtype=torch.bfloat16).transpose(1, 2),
                torch.empty((4, 128, 96), dtype=torch.bfloat16),
            )
        )
        codes[n] = bound.to_code(config)
    assert "_chunk_pred = _coord[0] < 128 and " in codes[80]
    assert "<= 80\n" in codes[80]
    assert "<= 96" not in codes[80]
    (d_plan,) = (
        plan for plan in wrapper_plans(codes[64]) if plan["kind"] == "tcgen05_d_tma"
    )
    assert d_plan["d_extents"] == [128, 64]
    body: list[str] = []
    _append_cute_wrapper_plan(body, [], d_plan)
    assert any("cute.make_layout((128, 64, arg2_shape0)," in line for line in body)


def test_a_narrow_batch_takes_a_persistent_tile_that_it_fills() -> None:
    """N = 16 leaves a 32-wide tile, the narrowest that the ragged batched
    pipeline lowers, partial in every matrix, for which a CTA is launched. A
    16-wide one is whole, so that a persistent CTA takes one after another."""
    with patch(
        "helion._compiler.cute.tcgen05.search_plan._cuda_num_sms_or_zero",
        return_value=148,
    ):
        bound = helion.kernel(
            batched_gemm, backend="cute", static_shapes=True
        )._bind_isolated(
            (
                torch.empty((1024, 128, 512), dtype=torch.bfloat16),
                torch.empty((1024, 512, 16), dtype=torch.bfloat16),
            )
        )
        config = bound.config_spec.default_config()
        code = bound.to_code(config)
    assert config.block_sizes == [1, 128, 16, 64]
    assert config.config["pid_type"] == "persistent_interleaved"
    assert "cute.gemm(" in code


@without_product_tile_default()
def test_one_cta_persistent_k_tail_keeps_the_tma_producer() -> None:
    """A persistent one-CTA kernel over whole output tiles with a K tail runs
    the role-local TMA producer, which issues the partial last K tile as a
    whole box (zero-filled past K), not the scalar-copy body the host guard
    refuses: helion.inductor's transposed bf16 128x768x1000 with b stored
    [K, N] (768 x 128 over K = 3 x 256 + 232) on [64, 16, 256] tiles."""
    a, b, out = bf16_mm_args(128, 768, 1000, rhs_k_major=False)
    with gb300_target(), forbid_cuda_work():
        bound = plain_mm_into._bind_isolated((b.T, a.T, out.T))
        config = bound.config_spec.default_config()
        config.config.update(
            block_sizes=[64, 16, 256],
            pid_type="persistent_interleaved",
            tcgen05_persistence_model="static_persistent",
            tcgen05_ab_stages=4,
            tcgen05_cluster_m=1,
            tcgen05_cluster_n=1,
            tcgen05_cta_group="auto",
        )
        code = bound.to_code(config)
    assert "_helion_tcgen05_persistent_total_tiles" not in code
    assert "tcgen05_role_local_0_tile_sched.initial_work_tile_info()" in code
    # the producer's guard on k-block 3, the last of its initial ring: it
    # starts inside K, so it is issued
    assert "(cutlass.Int32(768) < cutlass.Int32(1000))" in code
    # The search runs the persistent pid types over the K tail, and the
    # small-grid seeds take the widest K packet (no packet divides K) with
    # a ring as deep as the K loop: ceil(1000 / 128) = 8.
    assert "persistent_interleaved" in bound.config_spec.tcgen05.allowed_pid_types
    seeded = {
        (tuple(seed.config["block_sizes"]), seed.config["tcgen05_ab_stages"])
        for seed in seeds._small_grid_seed_configs(bound.config_spec.tcgen05)
    }
    assert ((64, 16, 128), 8) in seeded


def test_untma_operand_batched_default_stays_flat() -> None:
    """A batched A one element into its storage, which TMA cannot load: the
    small-matrix default keeps the flat 64-row tile at eight k-blocks, where
    the persistent loop's multi-tile guard refuses a launch of 256 tiles."""
    storage = torch.empty(256 * 64 * 512 + 1, dtype=torch.bfloat16)
    with patch(
        "helion._compiler.cute.tcgen05.search_plan._cuda_num_sms_or_zero",
        return_value=148,
    ):
        bound = helion.kernel(
            batched_gemm,
            backend="cute",
            static_shapes=True,
            cute_stage_unaligned_operands=False,
        )._bind_isolated(
            (
                storage[1:].view(256, 64, 512),
                torch.empty((256, 512, 128), dtype=torch.bfloat16),
            )
        )
        config = bound.config_spec.default_config()
        code = bound.to_code(config)
    assert not bound.config_spec.tcgen05.matmul_operands_tma_provable
    assert config.config["pid_type"] == "flat"
    assert "_helion_tcgen05_persistent_total_tiles" not in code


@pytest.mark.parametrize("mma_impl", ["auto", "tcgen05"])
def test_few_rows_over_a_short_k_keep_the_simt_lowering(mma_impl: str) -> None:
    """Matrices of fewer than 64 rows over fewer than ``TCGEN05_FEW_ROWS_MIN_K``
    steps of K keep the SIMT lowering, and a tile as large as a tcgen05 one
    renders there without the tcgen05 fields the kernel never registered, also
    under a forced ``HELION_CUTE_MMA_IMPL=tcgen05``."""
    args = (
        torch.empty((8, 56, 8), dtype=torch.bfloat16),
        torch.empty((8, 8, 56), dtype=torch.bfloat16),
    )
    with (
        patch(
            "helion._compiler.cute.tcgen05.search_plan._cuda_num_sms_or_zero",
            return_value=148,
        ),
        patch.dict(os.environ, {"HELION_CUTE_MMA_IMPL": mma_impl}),
    ):
        bound = _scaled_bmm._bind_isolated(args)
        assert not bound.config_spec.tcgen05.search_enabled
        config = bound.config_spec.default_config()
        config.config["block_sizes"] = [1, 64, 64, 8]
        code = bound.to_code(config)
    assert "blackwell_helpers.make_trivial_tiled_mma" not in code


@pytest.mark.parametrize(
    ("batch", "m", "n", "k", "rejected"),
    [
        (None, 128, 256, 64, False),
        # fewer rows than a tile has, unless K is short as well
        (None, 40, 96, 64, False),
        (None, 40, 96, 8, True),
        # K under one MMA step
        (None, 4096, 2048, 2, True),
        # as in a batch, of however many matrices
        (8, 56, 56, 32, False),
        (8192, 56, 56, 8, True),
        (768, 200, 200, 64, False),
    ],
)
def test_shape_rejection_is_the_planners(
    batch: int | None, m: int, n: int, k: int, rejected: bool
) -> None:
    """``tcgen05_shape_rejected``, which helion.inductor asks before it writes
    a dot's K loop, answers as the planner does for the same problem."""
    args = (
        torch.empty((m, k) if batch is None else (batch, m, k), dtype=torch.bfloat16),
        torch.empty((k, n) if batch is None else (batch, k, n), dtype=torch.bfloat16),
    )
    kernel = (
        plain_mm
        if batch is None
        else helion.kernel(batched_gemm, backend="cute", static_shapes=True)
    )
    with patch(
        "helion._compiler.cute.tcgen05.search_plan._cuda_num_sms_or_zero",
        return_value=148,
    ):
        bound = kernel._bind_isolated(args)
    assert bound.config_spec.tcgen05.search_enabled is not rejected
    assert tcgen05_shape_rejected(m, n, k, torch.bfloat16) is rejected


def test_a_batch_of_matrices_one_pair_covers_seeds_that_pair() -> None:
    """A batch of 200 x 200 matrices (K = 64) searches one 256x256 CTA pair
    per matrix, persistent, and seeds it; a 128-row batch keeps its 128-row
    ceiling (the power-of-two floor, no pair)."""
    kernel = helion.kernel(batched_gemm, backend="cute", static_shapes=True)

    def bind(m: int, n: int) -> BoundKernel:
        args = (
            torch.empty((768, m, 64), dtype=torch.bfloat16),
            torch.empty((768, 64, n), dtype=torch.bfloat16),
        )
        with patch(
            "helion._compiler.cute.tcgen05.search_plan._cuda_num_sms_or_zero",
            return_value=148,
        ):
            return kernel._bind_isolated(args)

    bound = bind(200, 200)
    spec = bound.config_spec
    assert 2 in spec.tcgen05.cluster_m_search_choices
    assert "persistent_interleaved" in spec.allowed_pid_types
    assert [b.max_size for b in spec.block_sizes][1:3] == [256, 256]
    assert any(
        c.config.get("block_sizes") == [1, 256, 256, 64]
        and c.config.get("tcgen05_cluster_m") == 2
        for c in spec.compiler_seed_configs
    )
    spec = bind(128, 200).config_spec
    assert spec.block_sizes[1].max_size == 128


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _batched_gemm_k_blocks(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """``bmm(a, b)`` whose K block size is registered at 16-32."""
    batch, m, k = a.shape
    n = b.shape[2]
    block_k = hl.register_block_size(16, 32)
    out = torch.empty((batch, m, n), dtype=a.dtype, device=a.device)
    for tile_b, tile_m, tile_n in hl.tile((batch, m, n)):
        acc = hl.zeros([tile_b, tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k, block_size=block_k):
            acc = torch.baddbmm(
                acc, a[tile_b, tile_m, tile_k], b[tile_b, tile_k, tile_n]
            )
        out[tile_b, tile_m, tile_n] = acc.to(out.dtype)
    return out


def test_one_k_tile_batched_pairs_keep_k_whole() -> None:
    """A batched 16-bit GEMM whose K is one 64-deep K tile (512 x
    512x512x64): a sampled CTA pair that splits K into 16- or 32-deep
    k-blocks is projected onto K in one k-block (its AB ring refitted), which
    the per-call final selection ranks as it runs in a CUDA graph; one-CTA
    tiles keep their k-blocks, and a rank-2 GEMM of K = 64 keeps its split
    pairs (``Tcgen05ClusterM2SearchConstraints.whole_k``), as does a kernel
    whose K block size it bounds below K (``hl.register_block_size(16,
    32)``)."""

    def normalized(
        bound: BoundKernel, block_sizes: list[int], cluster_m: int
    ) -> dict[str, object]:
        config: dict[str, object] = {
            "block_sizes": list(block_sizes),
            "pid_type": "persistent_interleaved",
            "tcgen05_cluster_m": cluster_m,
            "tcgen05_ab_stages": 12,
        }
        bound.config_spec.normalize(config, _fix_invalid=True)
        return config

    with patch(
        "helion._compiler.cute.tcgen05.search_plan._cuda_num_sms_or_zero",
        return_value=148,
    ):
        batched = helion.kernel(
            batched_gemm, backend="cute", static_shapes=True
        )._bind_isolated(
            (
                torch.empty((512, 512, 64), dtype=torch.bfloat16),
                torch.empty((512, 64, 512), dtype=torch.bfloat16),
            )
        )
        plain = plain_mm._bind_isolated(
            (
                torch.empty((16384, 64), dtype=torch.bfloat16),
                torch.empty((64, 4096), dtype=torch.bfloat16),
            )
        )
        bounded = _batched_gemm_k_blocks._bind_isolated(
            (
                torch.empty((512, 512, 64), dtype=torch.bfloat16),
                torch.empty((512, 64, 512), dtype=torch.bfloat16),
            )
        )
    for bk in (16, 32):
        pair = normalized(batched, [1, 256, 256, bk], 2)
        assert pair["block_sizes"] == [1, 256, 256, 64]
        assert pair["tcgen05_cluster_m"] == 2
        assert cast("int", pair["tcgen05_ab_stages"]) <= 6
    one_cta = normalized(batched, [1, 128, 128, 32], 1)
    assert one_cta["block_sizes"] == [1, 128, 128, 32]
    constraints = plain.config_spec._cute_tcgen05_config.cluster_m2_search_constraints
    assert constraints is not None and not constraints.whole_k
    # (the registered K block comes first in this kernel's block sizes)
    constraints = bounded.config_spec._cute_tcgen05_config.cluster_m2_search_constraints
    assert constraints is not None and not constraints.whole_k
    for bk in (16, 32):
        pair = normalized(bounded, [bk, 1, 256, 256], 2)
        assert pair["block_sizes"] == [bk, 1, 256, 256]
        assert pair["tcgen05_cluster_m"] == 2


def test_a_batch_of_matrices_ragged_past_one_pair_searches_the_pairs() -> None:
    """A batch of 1000 x 1000 matrices (K = 64), four 256x256 pair tiles each
    way with the last row and column of tiles partial, searches the
    persistent pairs over every matrix (whose TMA store clips each matrix's
    edges) and seeds them, deep-ringed and batch-major; before, the planner
    capped M at 128 rows and left only the flat one-CTA tiles. Matrices whole
    in pair tiles keep their search, and their 2x2 twin."""
    kernel = helion.kernel(batched_gemm, backend="cute", static_shapes=True)

    def bind(m: int, n: int) -> BoundKernel:
        args = (
            torch.empty((64, m, 64), dtype=torch.bfloat16),
            torch.empty((64, 64, n), dtype=torch.bfloat16),
        )
        with patch(
            "helion._compiler.cute.tcgen05.search_plan._cuda_num_sms_or_zero",
            return_value=148,
        ):
            return kernel._bind_isolated(args)

    def pair_seeds(spec: ConfigSpec) -> list[dict[str, object]]:
        return [
            seed.config
            for seed in spec.compiler_seed_configs
            if seed.config.get("block_sizes") == [1, 256, 256, 64]
            and seed.config.get("tcgen05_cluster_m") == 2
        ]

    spec = bind(1000, 1000).config_spec
    assert 2 in spec.tcgen05.cluster_m_search_choices
    assert "persistent_interleaved" in spec.allowed_pid_types
    assert [b.max_size for b in spec.block_sizes][1:3] == [256, 256]
    assert any(
        seed.get("tcgen05_batch_raster") == "batch_slowest"
        and seed.get("tcgen05_ab_stages") == 6
        and seed.get("tcgen05_cluster_n") == 1
        for seed in pair_seeds(spec)
    )
    assert all(seed.get("tcgen05_cluster_n", 1) == 1 for seed in pair_seeds(spec))
    spec = bind(1024, 1024).config_spec
    assert any(seed.get("tcgen05_cluster_n") == 2 for seed in pair_seeds(spec))


@pytest.mark.parametrize(
    ("shape", "block_m", "block_k", "pairs"),
    (
        # an M edge over 256- and 512-byte half rows: the pairs
        ((2, 300, 256, 128), 256, 64, True),
        # half rows of N = 300 or K = 100 elements (600 / 200 bytes) fit no
        # TensorMap, under the staging floor: the N edge, the K tail and the
        # double edge with a K tail
        ((2, 256, 300, 128), 256, 64, False),
        ((2, 256, 256, 100), 256, 64, False),
        ((2, 300, 300, 100), 256, 64, False),
        # the 128-row clustered CtaGroup.ONE tile, and K under one K tile
        ((2, 300, 256, 128), 128, 64, False),
        ((2, 256, 256, 48), 256, 64, False),
    ),
)
def test_ragged_batched_pairs_need_the_tma_producer(
    shape: tuple[int, int, int, int], block_m: int, block_k: int, pairs: bool
) -> None:
    """An explicit persistent cluster_m=2 config over a ragged batched GEMM
    runs on the CTA pairs only where their role-local TMA producer takes it
    (``_ragged_batched_pair_config``); elsewhere the pairs would be the shared
    scalar-copy kernel, whose host guard refuses every launch (the double
    edge does not compile), so the GEMM keeps the generic lowering."""
    batch, m, n, k = shape
    bound = helion.kernel(
        batched_gemm, backend="cute", static_shapes=True
    )._bind_isolated(
        (
            torch.empty((batch, m, k), dtype=torch.float16),
            torch.empty((batch, k, n), dtype=torch.float16),
        )
    )
    code = bound.to_code(
        helion.Config(
            block_sizes=[1, block_m, 256, block_k],
            pid_type="persistent_interleaved",
            tcgen05_persistence_model="static_persistent",
            tcgen05_cluster_m=2,
            tcgen05_ab_stages=2,
        )
    )
    assert ("CtaGroup.TWO" in code) is pairs
    assert ("tcgen05_gC3d" in code) is pairs
    assert "_helion_tcgen05_persistent_total_tiles" not in code


@pytest.mark.parametrize(
    ("shape", "l2_grouping", "pairs"),
    (
        # an M edge over two 256-wide N tiles: one multicast N-tile pair
        ((2, 300, 512, 128), 1, True),
        # whole M and N tiles with a K tail
        ((2, 256, 512, 136), 1, True),
        # an M edge and a K tail: the families' K tail beside an edge is a
        # one-N-tile cluster's
        ((2, 300, 512, 136), 1, False),
        # an L2 grouping pairs (batch, M) on a batched grid
        ((2, 300, 512, 128), 2, False),
    ),
)
def test_ragged_batched_cluster_n2_pairs_follow_the_multicast_families(
    shape: tuple[int, int, int, int], l2_grouping: int, pairs: bool
) -> None:
    """A tcgen05_cluster_n=2 pair (B multicast over two N tiles) over a ragged
    batched GEMM runs where ``plan_tcgen05_pipeline``'s families take it:
    whole N-tile pairs without L2 grouping, and a K tail only over whole M
    tiles. Elsewhere the pair would be the guarded scalar-copy kernel or a
    refused batched cluster_n=2, so the GEMM keeps the generic lowering."""
    batch, m, n, k = shape
    bound = helion.kernel(
        batched_gemm, backend="cute", static_shapes=True
    )._bind_isolated(
        (
            torch.empty((batch, m, k), dtype=torch.float16),
            torch.empty((batch, k, n), dtype=torch.float16),
        )
    )
    code = bound.to_code(
        helion.Config(
            block_sizes=[1, 256, 256, 64],
            l2_groupings=[l2_grouping],
            pid_type="persistent_interleaved",
            tcgen05_persistence_model="static_persistent",
            tcgen05_cluster_m=2,
            tcgen05_cluster_n=2,
            tcgen05_ab_stages=2,
        )
    )
    assert ("CtaGroup.TWO" in code) is pairs
    assert "_helion_tcgen05_persistent_total_tiles" not in code


# The consumer roles' decode of a scheduler work tile: the virtual pid, the
# grouped decode's setup and temporaries, and the batch, M and N pids.
_BATCHED_DECODE_NAMES = (
    "_BLOCK_SIZE_1",
    "_BLOCK_SIZE_2",
    "num_blocks_0",
    "num_blocks_1",
    "num_pid_m",
    "num_pid_n",
    "inner_2d_size",
    "num_pid_in_group",
    "group_size_m",
    "virtual_pid",
    "inner_2d_pid",
    "group_id",
    "first_pid_m",
    "pid_0",
    "pid_1",
    "pid_2",
)


@pytest.mark.parametrize(
    ("l2_grouping", "raster"),
    ((1, "batch_fastest"), (2, "batch_fastest"), (1, "batch_slowest")),
)
def test_ragged_batched_pair_scheduler_splits_tiles_as_the_consumers_decode(
    l2_grouping: int, raster: str
) -> None:
    """The scheduler warp of a ragged batched pair kernel whose auxiliary
    loads keep the full / fringe store split (``role_local_with_scheduler``,
    ``pre_acc_wait``) publishes a work tile as full exactly when the tile the
    consumer roles decode from it is full: the predicate decodes the batch
    out of the virtual pid as they do
    (``_tcgen05_output_full_tile_expr_for_work_tile``). Read as an (m, n) pid,
    [2, 300, 512] on 256x256 pairs published batch 0's M-fringe tile as full,
    whose unguarded loads read the [300, 512] mask past its last row, and its
    L2-grouped decode divided by a zero group size. Both decodes are
    evaluated from the generated source."""
    (a, b, mask, out), _ = scaled_bmm_args(2, 300, 512, 128, row=512, device=CPU_DEVICE)
    code = scaled_bmm_into._bind_isolated((a, b, mask, out)).to_code(
        helion.Config(
            block_sizes=[1, 256, 256, 64],
            l2_groupings=[l2_grouping],
            pid_type="persistent_interleaved",
            tcgen05_persistence_model="static_persistent",
            tcgen05_cluster_m=2,
            tcgen05_ab_stages=2,
            tcgen05_batch_raster=raster,
            tcgen05_strategy="role_local_with_scheduler",
            tcgen05_warp_spec_scheduler_warps=1,
            tcgen05_aux_load_placement="pre_acc_wait",
        )
    )
    assert "CtaGroup.TWO" in code
    assert "tcgen05_gC3d" in code
    first: dict[str, ast.Assign] = {}
    for node in sorted(
        (
            node
            for node in ast.walk(ast.parse(code))
            if isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
        ),
        key=lambda node: node.lineno,
    ):
        first.setdefault(cast("ast.Name", node.targets[0]).id, node)
    decode = compile(
        ast.Module(
            body=sorted(
                (first[name] for name in _BATCHED_DECODE_NAMES if name in first),
                key=lambda node: node.lineno,
            ),
            type_ignores=[],
        ),
        "<decode>",
        "exec",
    )
    full_tile = compile(
        ast.Expression(first["tcgen05_scheduler_warp_full_tile"].value),
        "<full-tile>",
        "eval",
    )
    decoded: list[tuple[int, int, int]] = []
    for batch, m_tile, n_tile, rank in itertools.product(range(2), repeat=4):
        # the pair's CTA slots count along the scheduler's dim 0: the batch
        # walked fastest, or the M tiles (batch slowest); the work-tile
        # mailbox mirrors tile_idx, its last slot the valid flag
        tile_idx = (
            (2 * batch + rank, m_tile, n_tile, 1)
            if raster == "batch_fastest"
            else (2 * m_tile + rank, n_tile, batch, 1)
        )
        scope: dict[str, object] = {
            "__builtins__": {},
            "cutlass": SimpleNamespace(Int32=int),
            "min": min,
            "tcgen05_scheduler_warp_work_tile": SimpleNamespace(tile_idx=tile_idx),
            "tcgen05_work_tile_smem": tile_idx,
        }
        exec(decode, scope)
        pid_b, pid_m, pid_n = (cast("int", scope[f"pid_{axis}"]) for axis in range(3))
        decoded.append((pid_b, pid_m, pid_n))
        decoded_full = pid_m * 256 + 256 <= 300 and pid_n * 256 + 256 <= 512
        assert bool(eval(full_tile, scope)) is decoded_full, tile_idx
    # each of the two matrices' 2 x 2 tiles, once per CTA of its pair
    assert sorted(decoded) == sorted(list(itertools.product(range(2), repeat=3)) * 2)


@pytest.mark.parametrize("grouping", [1, 2])
def test_scheduler_publishes_multicast_peers_in_the_same_phase(grouping: int) -> None:
    # Three whole tiles on each axis. Only the first pair of columns
    # can enter the full-tile phase, on each of the first three rows.
    with gb300_target(), forbid_cuda_work():
        a, b, out = bf16_mm_args(1000, 1000, 488)
        bias = torch.empty(1000, dtype=a.dtype)
        bound = bias_mm_into._bind_isolated((a, b, bias, out))
        code = bound.to_code(clustered_edge_config(grouping))
    predicates = [
        node.value
        for node in ast.walk(ast.parse(code))
        if isinstance(node, ast.Assign)
        and ast.unparse(node.targets[0]) == "tcgen05_scheduler_warp_full_tile"
    ]
    assert len(predicates) == 2
    for predicate in predicates:
        full = compile(ast.Expression(predicate), "<full-tile>", "eval")
        count = 0
        for row, col in itertools.product(range(4), range(0, 4, 2)):
            phases = set()
            for rank, lane in itertools.product(range(2), repeat=2):
                work = SimpleNamespace(tile_idx=(2 * row + rank, col + lane, 0, 1))
                scope = {
                    "__builtins__": {},
                    "cutlass": SimpleNamespace(Int32=int),
                    "min": min,
                    "_BLOCK_SIZE_0": 256,
                    "_BLOCK_SIZE_1": 256,
                    "tcgen05_scheduler_warp_work_tile": work,
                }
                phases.add(bool(eval(full, scope)))
            assert len(phases) == 1, (row, col)
            count += phases.pop()
        assert count == 3


def test_a_batch_of_unaligned_matrices_keeps_one_cta_tiles() -> None:
    """The pair's seed and cluster_m=2 choice need both operands loaded
    through TMA (``batched_pair_matrix``'s ``ab_tma``): bf16 40 x [200, 32]
    @ [32, 196] has 392-byte B rows, too few elements to stage, and keeps
    the one-CTA tiles; 200-element rows search and seed the pair."""
    kernel = helion.kernel(batched_gemm, backend="cute", static_shapes=True)

    def spec(n: int) -> ConfigSpec:
        args = (
            torch.empty((40, 200, 32), dtype=torch.bfloat16),
            torch.empty((40, 32, n), dtype=torch.bfloat16),
        )
        with patch(
            "helion._compiler.cute.tcgen05.search_plan._cuda_num_sms_or_zero",
            return_value=148,
        ):
            return kernel._bind_isolated(args).config_spec

    def pair_seeded(config_spec: ConfigSpec) -> bool:
        return any(
            c.config.get("tcgen05_cluster_m") == 2
            for c in config_spec.compiler_seed_configs
        )

    aligned = spec(200)
    assert 2 in aligned.tcgen05.cluster_m_search_choices
    assert pair_seeded(aligned)
    unaligned = spec(196)
    assert unaligned.tcgen05.cluster_m_search_choices == (1,)
    assert not pair_seeded(unaligned)


def test_a_batch_of_ragged_matrices_runs_the_pairs_over_a_k_tail() -> None:
    """A batch of matrices on the persistent 256x256 CTA pairs
    (``batched_pair_matrix``) keeps them when K ends in a partial k-block past
    the first: bf16 16 x 1000x1000x1000 ran 49.0 us on the flat one-CTA tiles
    the search was left with, the pairs on a six-stage 64-deep ring 36.6 to
    38.7 (cuBLAS 36.7; GB300, CUDA graphs over cold inputs). The pairs are
    seeded and a sample keeps its tile, its k-block and its ring. A K that
    whole 64-deep k-blocks cover (1088) is capped to them and runs the
    whole-K pairs; a batch too small for the pairs (2 x 500x504x1000: 8
    pair tiles on 152 SMs) keeps the flat tiles."""
    kernel = helion.kernel(batched_gemm, backend="cute", static_shapes=True)

    def spec(batch: int, m: int, n: int, k: int) -> ConfigSpec:
        args = (
            torch.empty((batch, m, k), dtype=torch.bfloat16),
            torch.empty((batch, k, n), dtype=torch.bfloat16),
        )
        with gb300_target(), forbid_cuda_work():
            return kernel._bind_isolated(args).config_spec

    def pair_seeds(config_spec: ConfigSpec) -> list[tuple[list[int], int]]:
        return [
            (c.config["block_sizes"], c.config["tcgen05_ab_stages"])
            for c in config_spec.compiler_seed_configs
            if c.config.get("tcgen05_cluster_m") == 2
        ]

    tail = spec(16, 1000, 1000, 1000)
    state = tail._cute_tcgen05_config
    constraints = state.cluster_m2_search_constraints
    assert constraints is not None and constraints.k_tail
    assert not constraints.allow_edge_k_tail_family
    assert state.output_edge_persistent_admitted
    assert not state.batched_pair128_matrix
    assert repair.cluster_m2_bk_is_valid(64, constraints)
    assert repair.cluster_m2_bk_is_valid(128, constraints)
    assert ([1, 256, 256, 64], 6) in pair_seeds(tail)
    with gb300_target(), forbid_cuda_work():
        gen = ConfigGeneration(tail)
        for block_k, stages in ((64, 6), (64, 4), (128, 3)):
            sample = helion.Config(
                block_sizes=[1, 256, 256, block_k],
                pid_type="persistent_interleaved",
                tcgen05_cluster_m=2,
                tcgen05_ab_stages=stages,
                tcgen05_acc_stages=2,
                tcgen05_persistence_model="static_persistent",
            )
            normalized = gen.unflatten(gen.flatten(sample)).config
            assert normalized["block_sizes"] == [1, 256, 256, block_k]
            assert normalized["tcgen05_cluster_m"] == 2
            assert normalized["tcgen05_cluster_n"] == 1
            assert normalized["tcgen05_ab_stages"] == stages
            assert normalized["pid_type"] == "persistent_interleaved"
        # A persistent one-CTA sample has no schedule over the ragged
        # matrices: it runs flat, as before.
        one_cta = helion.Config(
            block_sizes=[1, 128, 256, 64], pid_type="persistent_interleaved"
        )
        normalized = gen.unflatten(gen.flatten(one_cta)).config
        assert normalized["tcgen05_cluster_m"] == 1
        assert normalized["pid_type"] == "flat"
    # M ragged alone, a K tail of 72 past one 128-deep k-block
    assert pair_seeds(spec(16, 1000, 512, 200))
    # a K of 96 runs 64-deep k-blocks (one whole, one of 32)
    short = spec(16, 1000, 1000, 96)
    short_constraints = short._cute_tcgen05_config.cluster_m2_search_constraints
    assert short_constraints is not None and short_constraints.k_tail
    assert repair.cluster_m2_bk_is_valid(64, short_constraints)
    assert not repair.cluster_m2_bk_is_valid(128, short_constraints)
    assert ([1, 256, 256, 64], 6) in pair_seeds(short)
    # Two matrices fill the pairs with tiles of half as many columns: 8.6 us
    # instead of 2214 in flat tiles (``torch.bmm``: 6.2).
    assert ([1, 256, 128, 64], 8) in pair_seeds(spec(2, 1000, 1000, 1000))
    flat = spec(2, 500, 504, 1000)
    assert flat._cute_tcgen05_config.cluster_m_search_choices == (1,)
    assert not pair_seeds(flat)
    for k, block_k in ((1024, 128), (1088, 64)):
        whole = spec(16, 1000, 1000, k)
        whole_constraints = whole._cute_tcgen05_config.cluster_m2_search_constraints
        assert whole_constraints is not None and not whole_constraints.k_tail
        assert whole.block_sizes[3].max_size == block_k
        assert ([1, 256, 256, 64], 6) in pair_seeds(whole)


def test_a_batch_of_whole_pair_tiles_over_a_k_tail_keeps_its_static_search() -> None:
    """A batch of whole 256x256 matrices takes the plain family's CLC
    schedule over whole k-blocks, the shapes its CLC pairs were run on.
    Over a K that ends in a partial k-block the pairs are the ones whose
    producer zero-fills that k-block (``constraints.k_tail``), run on the
    static schedules alone: the CLC keys stay off the kernel's surface, and
    a sampled CLC pair comes back static, on its grid of even rounds."""
    kernel = helion.kernel(batched_gemm, backend="cute", static_shapes=True)

    def bind(k: int) -> ConfigSpec:
        args = (
            torch.empty((384, 256, k), dtype=torch.bfloat16),
            torch.empty((384, k, 256), dtype=torch.bfloat16),
        )
        with gb300_target(), forbid_cuda_work():
            return kernel._bind_isolated(args).config_spec

    def flat_keys(config_spec: ConfigSpec) -> set[str]:
        return {key for key, _count, _is_sequence in config_spec.flat_key_layout()}

    whole = bind(1024)
    whole_state = whole._cute_tcgen05_config
    whole_constraints = whole_state.cluster_m2_search_constraints
    assert whole_constraints is not None and not whole_constraints.k_tail
    assert surface._batched_whole_pair_tiles(whole_state)
    assert surface._plain_clc_persistence_search_enabled(whole_state)
    assert "tcgen05_persistence_model" in flat_keys(whole)

    tail = bind(1000)
    state = tail._cute_tcgen05_config
    constraints = state.cluster_m2_search_constraints
    assert constraints is not None and constraints.k_tail
    assert surface._batched_whole_pair_tiles(state)
    assert not surface._plain_clc_persistence_search_enabled(state)
    assert "tcgen05_persistence_model" not in flat_keys(tail)
    assert not any(
        seed.config.get("tcgen05_persistence_model") == "clc_persistent"
        for seed in tail.compiler_seed_configs
    )
    with gb300_target(), forbid_cuda_work():
        gen = ConfigGeneration(tail)
        sample = helion.Config(
            block_sizes=[1, 256, 256, 128],
            pid_type="persistent_interleaved",
            tcgen05_cluster_m=2,
            tcgen05_ab_stages=3,
            tcgen05_persistence_model="clc_persistent",
            tcgen05_strategy="role_local_with_scheduler",
            tcgen05_warp_spec_scheduler_warps=1,
            tcgen05_persistent_grid_rounds="even",
        )
        normalized = gen.unflatten(gen.flatten(sample)).config
    assert normalized["block_sizes"] == [1, 256, 256, 128]
    assert normalized["tcgen05_cluster_m"] == 2
    assert normalized["tcgen05_persistence_model"] == "static_persistent"
    assert normalized["tcgen05_persistent_grid_rounds"] == "even"


def _pair128_seeds(config_spec: ConfigSpec) -> set[tuple[int, ...]]:
    """The block sizes of the 128- and 256-row CTA pair seeds."""
    return {
        tuple(c.config["block_sizes"])
        for c in config_spec.compiler_seed_configs
        if c.config.get("tcgen05_cluster_m") == 2
        and c.config.get("tcgen05_cta_group") == "two"
    }


def _searches_pairs(config_spec: ConfigSpec) -> bool:
    """Whether the search samples persistent CTA pairs."""
    fields = surface.optional_fragments(config_spec.tcgen05, for_search=True)
    return (
        2 in fields["tcgen05_cluster_m"].choices
        and "two" in fields["tcgen05_cta_group"].choices
        and "persistent_blocked" in config_spec.allowed_pid_types
    )


def test_a_batch_over_an_n_edge_or_k_tail_searches_the_128_row_pairs() -> None:
    """A batch of 128-row matrices over an N no 64-wide pair tile divides
    (bf16 512 x [128, 128] @ [128, 80], b K-major) or a K tail past the first
    64-deep k-block (512 x [128, 80] @ [80, 128]) searches the persistent
    128-row CTA pairs (``batched_pair128_matrix``) and seeds them, the N edge
    on a pair tile as wide as the next power of two (one tile a matrix);
    before, only the flat one-CTA tiles ran either; a K of three k-blocks
    keeps its 128-deep K ceiling. An N of one 32-wide tile (over a K tail
    too), a K under one k-block (48) and an auxiliary epilogue (attention
    scores plus a mask, whose store below one full N tile stays on the SIMT
    edge store) keep the families they had."""
    kernel = helion.kernel(batched_gemm, backend="cute", static_shapes=True)

    def spec(m: int, n: int, k: int) -> ConfigSpec:
        args = (
            torch.empty((512, m, k), dtype=torch.bfloat16),
            torch.empty((512, n, k), dtype=torch.bfloat16).transpose(1, 2),
        )
        with gb300_target(), forbid_cuda_work():
            return kernel._bind_isolated(args).config_spec

    n_edge = spec(128, 80, 128)
    assert _searches_pairs(n_edge)
    assert n_edge.block_sizes[2].max_size == 128
    # each matrix's N on one 128-wide tile (``batched_pair128_whole_n_tile``),
    # over two 64-deep k-blocks of K = 128 (``batched_pair128_block_k``)
    assert _pair128_seeds(n_edge) == {(1, 128, 128, 64)}
    k_tail = spec(128, 128, 80)
    assert _searches_pairs(k_tail)
    assert k_tail.block_sizes[3].max_size == 64
    assert _pair128_seeds(k_tail) == {(1, 128, 128, 64)}
    for config_spec, seeded in (
        (n_edge, _pair128_seeds(n_edge)),
        (k_tail, _pair128_seeds(k_tail)),
    ):
        # the autotuner's seed transfer keeps every seeded pair (no projection
        # onto one CTA)
        transferred = {
            tuple(normalized.config["block_sizes"])
            for _flat, normalized in ConfigGeneration(
                config_spec
            ).seed_flat_config_pairs()
            if normalized.config.get("tcgen05_cluster_m") == 2
            and normalized.config.get("tcgen05_cta_group") == "two"
        }
        assert transferred == seeded
    # a K of three 64-deep k-blocks keeps its 128-deep K ceiling (two
    # k-blocks, the second partial) beside the pairs
    deep_k = spec(128, 80, 192)
    assert _searches_pairs(deep_k)
    assert deep_k.block_sizes[3].max_size == 128
    for shape in ((128, 32, 128), (128, 32, 80), (128, 128, 48)):
        config_spec = spec(*shape)
        assert not _searches_pairs(config_spec), shape
        assert not _pair128_seeds(config_spec), shape
    # (an N under the narrowest pair tile over a K tail keeps the flat tiles)
    assert spec(128, 32, 80).allowed_pid_types == ("flat",)
    (a, b, mask, out), _padded = scaled_bmm_args(
        512, 128, 80, 128, row=80, device=CPU_DEVICE
    )
    with gb300_target(), forbid_cuda_work():
        aux = scaled_bmm_into._bind_isolated((a, b, mask, out)).config_spec
    assert not _pair128_seeds(aux)


def test_a_batch_of_ragged_matrices_taller_than_one_pair_tile_searches_the_pairs() -> (
    None
):
    """A batch of matrices taller than one 128-row pair tile whose M neither
    64- nor 128-row tiles divide searches and seeds the persistent 128-row
    CTA pairs (``batched_pair128_matrix``): bf16 64 x [1000, 1000] @ [1000,
    64] (b N-major; M = 7 x 128 + 104, K = 15 x 64 + 40), whose N = 64 the
    256-row pairs leave out (``batched_pair_matrix`` needs N > 128),
    searched only the flat one-CTA tiles before. Its pair renders the
    role-local TMA producer, which issues the partial last k-block
    (zero-filled past K and past each matrix's row 1000), and stores every
    tile through the 3-D TMA store, which clips the last pair tile at row
    1000; no host guard. The last pair tile's rows need not reach its second
    CTA (M = 136: rows 128 to 135 on the first), and an N edge beside the M
    edge (512 x [200, 128] @ [128, 80]) takes the pairs too. A 48-row M
    keeps the flat tiles, an M whole in 64-row tiles (576) its one-CTA
    schedules, and a single matrix (a batch of one) the families of its
    shape."""
    kernel = helion.kernel(batched_gemm, backend="cute", static_shapes=True)

    def bind(batch: int, m: int, n: int, k: int) -> BoundKernel:
        args = (
            torch.empty((batch, m, k), dtype=torch.bfloat16),
            torch.empty((batch, k, n), dtype=torch.bfloat16),
        )
        with gb300_target(), forbid_cuda_work():
            return kernel._bind_isolated(args)

    bound = bind(64, 1000, 64, 1000)
    tall = bound.config_spec
    assert tall.tcgen05.batched_pair128_matrix
    assert _searches_pairs(tall)
    # each matrix's N on one 64-wide tile (``batched_pair128_whole_n_tile``)
    assert _pair128_seeds(tall) == {(1, 128, 64, 64), (1, 128, 64, 128)}
    # the autotuner's seed transfer keeps every seeded pair
    transferred = {
        tuple(normalized.config["block_sizes"])
        for _flat, normalized in ConfigGeneration(tall).seed_flat_config_pairs()
        if normalized.config.get("tcgen05_cluster_m") == 2
        and normalized.config.get("tcgen05_cta_group") == "two"
    }
    assert transferred == _pair128_seeds(tall)
    config = tall.default_config()
    config.config.update(
        block_sizes=[1, 128, 64, 64],
        pid_type="persistent_interleaved",
        tcgen05_persistence_model="static_persistent",
        tcgen05_cluster_m=2,
        tcgen05_cta_group="two",
        tcgen05_ab_stages=12,
        tcgen05_batch_raster="batch_slowest",
    )
    with gb300_target(), forbid_cuda_work():
        code = bound.to_code(config)
    assert "CtaGroup.TWO" in code
    assert "tcgen05_gC3d" in code
    assert "cute.copy(tcgen05_tma_store_atom" in code
    assert "tcgen05_edge_pred" not in code
    assert "_helion_tcgen05_persistent_total_tiles" not in code
    # k-block 15 starts inside K = 1000 and is issued: the ring's lookahead
    # (12 k-blocks of 64) guards on ``<``, not on the whole-K ``<=``
    assert "tile_offset_3 + cutlass.Int32(768) < cutlass.Int32(1000)" in code
    for shape in ((40, 136, 128, 128), (512, 200, 80, 128)):
        config_spec = bind(*shape).config_spec
        assert _searches_pairs(config_spec), shape
        assert _pair128_seeds(config_spec), shape
    for shape in ((512, 48, 128, 128), (64, 576, 64, 576), (1, 1000, 64, 1000)):
        kept = bind(*shape).config_spec
        assert not kept.tcgen05.batched_pair128_matrix, shape
        assert not _pair128_seeds(kept), shape


def test_a_batch_of_matrices_shorter_than_one_pair_tile_searches_the_pairs() -> None:
    """A batch of matrices more than 64 and fewer than 128 rows tall (bf16
    512 x [80, 128] @ [128, 128], a M-major and b N-major: attention's
    attn.transpose(1, 2) @ v) searches the persistent 128-row CTA pairs over
    the M edge (``tcgen05_batched_pair128_m_edge``) and seeds them on one
    128-row tile a matrix, which renders on the TMA store (clipped at row
    80); before, the M search stopped at the 64-row power-of-two floor and
    only the flat one-CTA tiles ran it, a whole and a partial tile a matrix.
    A 64-row M (no rows for the pair's second CTA), a 48-row one and an
    auxiliary epilogue keep the families they had."""
    kernel = helion.kernel(batched_gemm, backend="cute", static_shapes=True)

    def bind(m: int, n: int = 128, k: int = 128) -> BoundKernel:
        args = (
            torch.empty((512, k, m), dtype=torch.bfloat16).transpose(1, 2),
            torch.empty((512, k, n), dtype=torch.bfloat16),
        )
        with gb300_target(), forbid_cuda_work():
            return kernel._bind_isolated(args)

    bound = bind(80)
    m_edge = bound.config_spec
    assert _searches_pairs(m_edge)
    assert m_edge.block_sizes[1].max_size == 128
    # (two 64-deep k-blocks of K = 128: ``batched_pair128_block_k``)
    assert _pair128_seeds(m_edge) == {(1, 128, 128, 64)}
    # the autotuner's seed transfer keeps every seeded pair
    transferred = {
        tuple(normalized.config["block_sizes"])
        for _flat, normalized in ConfigGeneration(m_edge).seed_flat_config_pairs()
        if normalized.config.get("tcgen05_cluster_m") == 2
        and normalized.config.get("tcgen05_cta_group") == "two"
    }
    assert transferred == _pair128_seeds(m_edge)
    config = m_edge.default_config()
    config.config.update(
        block_sizes=[1, 128, 128, 64],
        pid_type="persistent_blocked",
        tcgen05_persistence_model="static_persistent",
        tcgen05_cluster_m=2,
        tcgen05_cta_group="two",
        tcgen05_ab_stages=8,
    )
    with gb300_target(), forbid_cuda_work():
        code = bound.to_code(config)
    assert "CtaGroup.TWO" in code
    assert "tcgen05_gC3d" in code
    assert "cute.copy(tcgen05_tma_store_atom" in code
    assert "tcgen05_edge_pred" not in code
    for m in (96, 112):
        assert _searches_pairs(bind(m).config_spec), m
    for m in (64, 48):
        config_spec = bind(m).config_spec
        assert not _searches_pairs(config_spec), m
        assert not _pair128_seeds(config_spec), m
        assert config_spec.block_sizes[1].max_size == 64, m
    (a, b, mask, out), _padded = scaled_bmm_args(
        512, 80, 128, 128, row=128, device=CPU_DEVICE
    )
    with gb300_target(), forbid_cuda_work():
        aux = scaled_bmm_into._bind_isolated((a, b, mask, out)).config_spec
    assert not _pair128_seeds(aux)
    assert aux.block_sizes[1].max_size == 64


def test_a_pair_tile_wider_than_n_stores_through_tma() -> None:
    """A CTA pair whose N tile is wider than N (no full tile) stores through
    TMA under a plain epilogue -- the batched 128-row pair over [128, 128] @
    [128, 80] on its 128-wide tile and a rank-2 4096x80x128 GEMM on an
    explicit 128x128 pair -- where every element used to go through the
    predicated SIMT edge store; an auxiliary epilogue (scores * 0.125 + mask)
    keeps that store below one full tile."""
    pair = {
        "pid_type": "persistent_blocked",
        "tcgen05_persistence_model": "static_persistent",
        "tcgen05_cluster_m": 2,
        "tcgen05_cta_group": "two",
        "tcgen05_ab_stages": 4,
    }

    def render(bound: BoundKernel, block_sizes: list[int]) -> str:
        config = bound.config_spec.default_config()
        config.config.update(block_sizes=block_sizes, **pair)
        return bound.to_code(config)

    kernel = helion.kernel(batched_gemm, backend="cute", static_shapes=True)
    with gb300_target(), forbid_cuda_work():
        batched = render(
            kernel._bind_isolated(
                (
                    torch.empty((40, 128, 128), dtype=torch.bfloat16),
                    torch.empty((40, 80, 128), dtype=torch.bfloat16).transpose(1, 2),
                )
            ),
            [1, 128, 128, 64],
        )
        rank_two = render(
            plain_mm_into._bind_isolated(bf16_mm_args(4096, 80, 128)), [128, 128, 64]
        )
        (a, b, mask, out), _padded = scaled_bmm_args(
            40, 128, 80, 128, row=80, device=CPU_DEVICE
        )
        aux = render(
            scaled_bmm_into._bind_isolated((a, b, mask, out)), [1, 128, 128, 64]
        )
    for code in (batched, rank_two):
        assert "CtaGroup.TWO" in code
        assert "cute.copy(tcgen05_tma_store_atom" in code
        assert "tcgen05_edge_pred" not in code
    assert "tcgen05_gC3d" in batched
    assert "CtaGroup.TWO" in aux
    assert "tcgen05_edge_pred" in aux


def test_batched_pairs_over_one_tile_matrices_keep_their_n_whole() -> None:
    """The 128-row CTA pairs over a batch of matrices whose N one 128-wide
    pair tile covers (bf16 512 x [128, 128] @ [128, 128], b K-major) are
    seeded and searched on that width alone, beside four C stages, over
    64-deep k-blocks: a sampled pair that splits N into two 64-wide tiles over
    two C stages is projected onto one tile and four C stages, its AB ring
    refitted (``batched_pair128_whole_n_tile``, ``batched_pair128_c_stages``);
    one over K whole in a 128-deep k-block takes two 64-deep ones and twice
    the stages (``batched_pair128_block_k``); and over a K loop of at most
    three k-blocks a tile it runs one A/B-load warp
    (``_batched_pair128_short_k_loop``). A batch too small to give every SM
    pair a matrix (16 matrices) keeps its 64-wide pairs and two C stages, as
    does a 256-wide N; a 64-wide N (already one tile) takes the four C stages;
    a K of eight k-blocks keeps its 128-deep k-blocks, its two load warps and
    its sampled C ring, and matrices two pair tiles tall take N whole beside
    their sampled C ring (the four C stages were measured over one pair tile
    a matrix, K <= 128)."""
    kernel = helion.kernel(batched_gemm, backend="cute", static_shapes=True)

    def spec(batch: int, n: int, k: int = 128, m: int = 128) -> ConfigSpec:
        args = (
            torch.empty((batch, m, k), dtype=torch.bfloat16),
            torch.empty((batch, n, k), dtype=torch.bfloat16).transpose(1, 2),
        )
        with gb300_target(), forbid_cuda_work():
            return kernel._bind_isolated(args).config_spec

    def pairs(config_spec: ConfigSpec) -> list[Config]:
        return [
            c
            for c in config_spec.compiler_seed_configs
            if c.config.get("tcgen05_cta_group") == "two"
        ]

    def project(
        config_spec: ConfigSpec,
        seed: Config,
        block_sizes: list[int],
        ab_stages: int = 16,
    ) -> dict[str, object]:
        generation = ConfigGeneration(config_spec)
        sample = {
            **seed.config,
            "block_sizes": block_sizes,
            "tcgen05_ab_stages": ab_stages,
            "tcgen05_c_stages": 2,
            "tcgen05_warp_spec_ab_load_warps": 2,
        }
        with gb300_target(), forbid_cuda_work():
            return generation.unflatten(
                generation.flatten(helion.Config(**sample))
            ).config

    batch = spec(512, 128)
    assert {tuple(c.config["block_sizes"]) for c in pairs(batch)} == {
        (1, 128, 128, 64),
    }
    assert {c.config["tcgen05_c_stages"] for c in pairs(batch)} == {4}
    projected = project(batch, pairs(batch)[0], [1, 128, 64, 64])
    assert projected["block_sizes"] == [1, 128, 128, 64]
    assert projected["tcgen05_cluster_m"] == 2
    assert projected["tcgen05_ab_stages"] < 16
    assert projected["tcgen05_c_stages"] == 4
    assert projected["tcgen05_warp_spec_ab_load_warps"] == 1
    split = project(batch, pairs(batch)[0], [1, 128, 128, 128], ab_stages=5)
    assert split["block_sizes"] == [1, 128, 128, 64]
    assert split["tcgen05_ab_stages"] == 10
    for config_spec, c_stages in (
        (spec(16, 128), 2),
        (spec(512, 64), 4),
        (spec(512, 256), 2),
    ):
        assert (1, 128, 64, 64) in {
            tuple(c.config["block_sizes"]) for c in pairs(config_spec)
        }
        kept = project(config_spec, pairs(config_spec)[0], [1, 128, 64, 64])
        assert kept["block_sizes"] == [1, 128, 64, 64]
        assert kept["tcgen05_c_stages"] == c_stages
    deep_k = spec(512, 128, k=512)
    kept = project(deep_k, pairs(deep_k)[0], [1, 128, 128, 64])
    assert kept["tcgen05_warp_spec_ab_load_warps"] == 2
    assert kept["tcgen05_c_stages"] == 2
    kept = project(deep_k, pairs(deep_k)[0], [1, 128, 128, 128], ab_stages=4)
    assert kept["block_sizes"] == [1, 128, 128, 128]
    assert kept["tcgen05_ab_stages"] == 4
    tall = spec(512, 128, m=256)
    for config_spec in (deep_k, tall):
        assert {
            c.config["tcgen05_c_stages"]
            for c in pairs(config_spec)
            if c.config["block_sizes"][1] == 128
        } == {2}
    kept = project(tall, pairs(tall)[0], [1, 128, 64, 64])
    assert kept["block_sizes"] == [1, 128, 128, 64]
    assert kept["tcgen05_c_stages"] == 2


def test_one_tile_batched_matrices_search_only_the_pairs() -> None:
    """A batch of matrices each one 128-row CTA pair tile over a K loop of
    two or more 64-deep k-blocks, in fewer than six waves of one-CTA tiles
    (``batched_pair128_one_tile_matrices``): the search projects one-CTA
    samples, flat or persistent, onto the pair, on the family's 64-deep
    k-blocks and four C stages with an AB ring of four tiles' k-blocks
    (eight stages over K = 128). bf16 512 x [128, 128] @ [128, 64]
    (helion.inductor's transposed 512 x 64x128x128: a full-effort pick was
    the flat one-CTA [1, 128, 64, 64] tile, 19% behind the pair) and 512 x
    [80, 128] @ [128, 128] (a M-major, its default the flat one-CTA tile).
    One K tile (K = 64) and 1024 matrices (6.7 waves of one-CTA tiles on 152
    SMs) keep their one-CTA samples."""
    kernel = helion.kernel(batched_gemm, backend="cute", static_shapes=True)

    def spec(batch: int, m: int, n: int, k: int) -> ConfigSpec:
        args = (
            torch.empty((batch, k, m), dtype=torch.bfloat16).transpose(1, 2),
            torch.empty((batch, k, n), dtype=torch.bfloat16),
        )
        with gb300_target(), forbid_cuda_work():
            return kernel._bind_isolated(args).config_spec

    def project(config_spec: ConfigSpec, **knobs: object) -> dict[str, object]:
        generation = ConfigGeneration(config_spec)
        config = config_spec.default_config()
        config.config.update(knobs)
        with gb300_target(), forbid_cuda_work():
            return generation.unflatten(generation.flatten(config)).config

    one_cta = {
        "tcgen05_cluster_m": 1,
        "tcgen05_cta_group": "auto",
        "tcgen05_ab_stages": 2,
    }
    transposed = spec(512, 128, 64, 128)
    for pid_type in ("flat", "persistent_blocked"):
        projected = project(
            transposed, block_sizes=[1, 128, 64, 64], pid_type=pid_type, **one_cta
        )
        assert projected["tcgen05_cta_group"] == "two", pid_type
        assert projected["tcgen05_cluster_m"] == 2, pid_type
        assert projected["pid_type"] == "persistent_blocked", pid_type
        assert projected["block_sizes"] == [1, 128, 64, 64], pid_type
        assert projected["tcgen05_ab_stages"] == 8, pid_type
        assert projected["tcgen05_c_stages"] == 4, pid_type
    m_edge = spec(512, 80, 128, 128)
    default = m_edge.default_config().config
    assert default["tcgen05_cta_group"] == "two"
    assert default["block_sizes"] == [1, 128, 128, 64]
    assert default["tcgen05_ab_stages"] == 8
    projected = project(m_edge, block_sizes=[1, 128, 128, 128], **one_cta)
    assert projected["tcgen05_cta_group"] == "two"
    assert projected["block_sizes"] == [1, 128, 128, 64]
    assert projected["tcgen05_ab_stages"] == 8
    for config_spec in (spec(512, 128, 64, 64), spec(1024, 128, 64, 128)):
        kept = project(
            config_spec,
            block_sizes=[1, 128, 64, 64],
            pid_type="persistent_blocked",
            **one_cta,
        )
        assert kept["tcgen05_cluster_m"] == 1
        assert kept["tcgen05_cta_group"] != "two"


def _pdl_batched_gemm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """``batched_gemm`` behind an explicit dependent-launch wait."""
    batch, m, k = a.shape
    _, _, n = b.shape
    out = torch.empty((batch, m, n), dtype=a.dtype, device=a.device)
    hl.pdl_wait()
    for tile_b, tile_m, tile_n in hl.tile((batch, m, n)):
        acc = hl.zeros([tile_b, tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.baddbmm(
                acc, a[tile_b, tile_m, tile_k], b[tile_b, tile_k, tile_n]
            )
        out[tile_b, tile_m, tile_n] = acc.to(out.dtype)
    return out


def test_one_tile_batched_matrices_keep_one_cta_behind_explicit_pdl() -> None:
    """A kernel whose explicit ``hl.pdl_wait()`` owns its launch searches one
    CTA only, so the one-tile pair projection
    (``batched_pair128_one_tile_matrices``) leaves it alone: bf16 512 x
    [128, 128] @ [128, 64] keeps a one-CTA default the backend renders, and a
    flat sample stays one CTA."""
    kernel = helion.kernel(_pdl_batched_gemm, backend="cute", static_shapes=True)
    args = (
        torch.empty((512, 128, 128), dtype=torch.bfloat16),
        torch.empty((512, 128, 64), dtype=torch.bfloat16),
    )
    with gb300_target(), forbid_cuda_work():
        bound = kernel._bind_isolated(args)
        config_spec = bound.config_spec
        assert not repair.batched_pair128_one_tile_matrices(config_spec.tcgen05)
        default = config_spec.default_config()
        assert default.config.get("tcgen05_cluster_m", 1) == 1
        assert default.config.get("tcgen05_cta_group", "auto") != "two"
        assert bound.env.backend.autotune_config_is_viable(config_spec, default)
        bound.to_code(default)
        generation = ConfigGeneration(config_spec)
        sample = config_spec.default_config()
        sample.config.update(
            block_sizes=[1, 128, 64, 64],
            pid_type="flat",
            tcgen05_cluster_m=1,
            tcgen05_cta_group="auto",
        )
        projected = generation.unflatten(generation.flatten(sample)).config
    assert projected.get("tcgen05_cluster_m", 1) == 1
    assert projected.get("tcgen05_cta_group", "auto") != "two"


def _batch_split_bmm(a: torch.Tensor, b: torch.Tensor, out: torch.Tensor) -> None:
    """``bmm(a, b)`` into a [B // 4, 4, M, N] ``out``, the batch split over
    its two leading dims: a hierarchical store (``radix_store``) whose
    destination ends in the matrix's (M, N)."""
    batch, m, k = a.shape
    n = b.shape[2]
    for tile_z, tile_y, tile_x in hl.tile([batch, m, n]):
        acc = hl.zeros([tile_z, tile_y, tile_x], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.baddbmm(
                acc, a[tile_z, tile_y, tile_k], b[tile_z, tile_k, tile_x]
            )
        z = tile_z.index.reshape([tile_z, 1, 1])  # pyrefly: ignore[no-matching-overload]
        y = tile_y.index.reshape([1, tile_y, 1])  # pyrefly: ignore[no-matching-overload]
        x = tile_x.index.reshape([1, 1, tile_x])  # pyrefly: ignore[no-matching-overload]
        out[z // 4, z % 4, y, x] = acc.to(out.dtype)


def test_one_tile_batched_matrices_keep_one_cta_where_pairs_cannot_run() -> None:
    """bf16 512 x [128, 128] @ [128, 64] whose A sits one element into its
    storage (no TMA: the pair's scalar producers refuse a launch of more than
    one tile) or whose store splits the batch through a hierarchical layout
    (``radix_store``, which the 128-row pairs do not render, a destination
    ending in the matrix's (M, N) included) takes no whole-N pair
    (``batched_pair128_whole_n_tile``), so the one-tile pair projection
    leaves it alone: each keeps the flat one-CTA default it had before the
    projection, which renders (the head merge's: ``test_cute_radix_store``)."""
    storage = torch.empty(512 * 128 * 128 + 1, dtype=torch.bfloat16)
    b = torch.empty((512, 128, 64), dtype=torch.bfloat16)
    with gb300_target(), forbid_cuda_work():
        unaligned = helion.kernel(
            batched_gemm,
            backend="cute",
            static_shapes=True,
            cute_stage_unaligned_operands=False,
        )._bind_isolated((storage[1:].view(512, 128, 128), b))
        radix = helion.kernel(
            _batch_split_bmm, backend="cute", static_shapes=True
        )._bind_isolated(
            (
                torch.empty((512, 128, 128), dtype=torch.bfloat16),
                b,
                torch.empty((128, 4, 128, 64), dtype=torch.bfloat16),
            )
        )
        for bound in (unaligned, radix):
            state = bound.config_spec.tcgen05
            assert repair.batched_pair128_whole_n_tile(state) is None
            assert not repair.batched_pair128_one_tile_matrices(state)
            default = bound.config_spec.default_config()
            assert default.config["pid_type"] == "flat"
            assert default.config.get("tcgen05_cta_group", "auto") != "two"
            assert "_helion_tcgen05_persistent_total_tiles" not in bound.to_code(
                default
            )
    assert not unaligned.config_spec.tcgen05.matmul_operands_tma_provable
    assert radix.config_spec.tcgen05.matmul_radix_store
    assert radix.config_spec.tcgen05.matmul_output_matches_extents


def test_a_batched_one_k_tile_gemm_seeds_the_deep_ring_tile() -> None:
    """A batch of 512 x 512 x 64 GEMMs (K one tile: output-bound) seeds the
    persistent one-CTA 128x64 tile on a six-deep AB ring (seven also fit;
    ``TCGEN05_BATCHED_ONE_K_TILE_SEED_AB_STAGES``), with double-buffered
    accumulators and the batch-major raster; a rank-2 GEMM of the same rows
    does not."""

    def one_cta_persistent(bound: BoundKernel) -> list[dict[str, object]]:
        with bound.env:
            seed_configs = seeds.autotune_seed_configs(
                bound.config_spec._cute_tcgen05_config
            )
        return [
            seed.config
            for seed in seed_configs
            if seed.config.get("tcgen05_cluster_m") == 1
            and seed.config.get("pid_type") == "persistent_interleaved"
        ]

    with patch(
        "helion._compiler.cute.tcgen05.search_plan._cuda_num_sms_or_zero",
        return_value=148,
    ):
        batched = helion.kernel(
            batched_gemm, backend="cute", static_shapes=True
        )._bind_isolated(
            (
                torch.empty((512, 512, 64), dtype=torch.bfloat16),
                torch.empty((512, 64, 512), dtype=torch.bfloat16),
            )
        )
        plain = plain_mm._bind_isolated(
            (
                torch.empty((4096, 64), dtype=torch.bfloat16),
                torch.empty((64, 512), dtype=torch.bfloat16),
            )
        )
    (seed,) = one_cta_persistent(batched)
    assert seed["block_sizes"] == [1, 128, 64, 64]
    assert (seed["tcgen05_ab_stages"], seed["tcgen05_acc_stages"]) == (6, 2)
    assert seed["tcgen05_batch_raster"] == "batch_slowest"
    assert not any(
        config["block_sizes"] == [128, 64, 64]
        and config["tcgen05_ab_stages"] == TCGEN05_BATCHED_ONE_K_TILE_SEED_AB_STAGES
        for config in one_cta_persistent(plain)
    )


def test_a_batched_one_row_tile_gemm_seeds_the_64x64_deep_ring() -> None:
    """A batch of 192 GEMMs of 64 x 512 x 512 with A stored M-major (one
    64-row tile a matrix: memory-bound) seeds the persistent 64x64 tile on a
    twelve-deep ring of 64-deep k-blocks
    (``TCGEN05_BATCHED_ONE_ROW_TILE_SEED_AB_STAGES``), with double-buffered
    accumulators, a four-deep C ring and the batch-fastest raster, beside the
    default's four-deep 64x64 tile; a batch of fewer than two tiles a SM, an
    N of one 64-wide tile, a K of two 64-deep k-blocks and a rank-2 GEMM do
    not."""

    def ring_seeds(bound: BoundKernel) -> list[dict[str, object]]:
        with bound.env:
            seed_configs = seeds.autotune_seed_configs(
                bound.config_spec._cute_tcgen05_config
            )
        return [
            seed.config
            for seed in seed_configs
            if seed.config.get("tcgen05_ab_stages")
            == TCGEN05_BATCHED_ONE_ROW_TILE_SEED_AB_STAGES
        ]

    def bind(batch: int, n: int, k: int) -> BoundKernel:
        return helion.kernel(
            batched_gemm, backend="cute", static_shapes=True
        )._bind_isolated(
            (
                torch.empty((batch, k, 64), dtype=torch.bfloat16).transpose(1, 2),
                torch.empty((batch, k, n), dtype=torch.bfloat16),
            )
        )

    with patch(
        "helion._compiler.cute.tcgen05.search_plan._cuda_num_sms_or_zero",
        return_value=148,
    ):
        batched = bind(192, 512, 512)
        # 2 x 8 tiles; one 64-wide tile; two 64-deep k-blocks
        others = [bind(2, 512, 512), bind(192, 64, 512), bind(192, 512, 128)]
        plain = plain_mm._bind_isolated(
            (
                torch.empty((512, 64), dtype=torch.bfloat16).T,
                torch.empty((512, 512), dtype=torch.bfloat16),
            )
        )
    # (the default takes the search's 64-wide N ceiling for these products too)
    assert batched.config_spec.default_config().block_sizes == [1, 64, 64, 64]
    (seed,) = ring_seeds(batched)
    assert seed["block_sizes"] == [1, 64, 64, 64]
    assert seed["pid_type"] == "persistent_interleaved"
    assert (seed["tcgen05_acc_stages"], seed["tcgen05_c_stages"]) == (2, 4)
    assert seed["tcgen05_batch_raster"] == "batch_fastest"
    assert not any(ring_seeds(bound) for bound in (*others, plain))


def test_a_batched_one_row_tile_gemm_searches_64_wide_tiles() -> None:
    """A batch of 192 GEMMs of 64 x 512 x 512 with A stored M-major (one
    64-row tile a matrix over eight k-blocks) caps the tcgen05 search's N
    tiles at 64 (tcgen05_one_row_tile_batched_narrow_n: the final selection's
    per-call timer reads 64x128 tiles ahead of the 64x64 ring that runs ahead
    of them back to back), and its default takes the 64-wide tile; K = 128
    (two k-blocks, where the 64x128 tile runs ahead), 128-row matrices and a
    batch of fewer than two 64x64 tiles a SM keep their 256-wide ceilings."""

    def bind(batch: int, m: int, n: int, k: int) -> BoundKernel:
        return helion.kernel(
            batched_gemm, backend="cute", static_shapes=True
        )._bind_isolated(
            (
                torch.empty((batch, k, m), dtype=torch.bfloat16).transpose(1, 2),
                torch.empty((batch, k, n), dtype=torch.bfloat16),
            )
        )

    with patch(
        "helion._compiler.cute.tcgen05.search_plan._cuda_num_sms_or_zero",
        return_value=148,
    ):
        capped = bind(192, 64, 512, 512)
        others = [
            bind(192, 64, 512, 128),
            bind(192, 128, 512, 512),
            bind(2, 64, 512, 512),
        ]
    assert [block.max_size for block in capped.config_spec.block_sizes][2] == 64
    assert capped.config_spec.default_config().block_sizes == [1, 64, 64, 64]
    for bound in others:
        assert [block.max_size for block in bound.config_spec.block_sizes][2] == 256


def _sched_pipeline_stages(code: str) -> int:
    """The stage count of the generated scheduler pipeline."""
    (line,) = [
        line
        for line in code.splitlines()
        if "tcgen05_sched_pipeline = cutlass.pipeline.PipelineAsync.create(" in line
    ]
    return int(line.split("num_stages=")[1].split(",")[0])


def test_a_batched_pair_gemm_searches_the_staged_clc_schedule() -> None:
    """A batch of 32 GEMMs of 4096 x 4096 x 128 (store-bound 256x256 CTA-pair
    tiles over two k-blocks) searches the CLC schedule: its batched 2x1 pair
    seed has a CLC twin (``_batched_clc_seed_config``: the scheduler warp, a
    four-record work-tile mailbox and a four-deep C ring beside the six-deep AB
    ring), a sampled CLC candidate takes the same mailbox and keeps the C ring
    through the search's repair, and the twin renders the mailbox, each role
    reading its record from the stage its pipeline state names:

        tcgen05_work_tile_smem_tensor = cute.make_tensor(
            tcgen05_work_tile_smem_ptr, cute.make_layout((4, 4), stride=(1, 4)))
        tcgen05_sched_pipeline = cutlass.pipeline.PipelineAsync.create(
            num_stages=4, ...)

    A rank-2 GEMM's CLC candidates keep their one-record mailbox."""
    with gb300_target(), forbid_cuda_work():
        batched = bind_bmm((32, 4096, 4096, 128), torch.bfloat16, b_k_major=True)
        plain = plain_mm._bind_isolated(
            (
                torch.empty((4096, 4096), dtype=torch.bfloat16),
                torch.empty((4096, 4096), dtype=torch.bfloat16),
            )
        )
        state = batched.config_spec.tcgen05
        with batched.env:
            fragments = surface.persistence_model_autotune_fragments(state)
            seed_configs = seeds.autotune_seed_configs(state)
        assert "clc_persistent" in fragments["tcgen05_persistence_model"].choices
        (twin,) = [
            seed.config
            for seed in seed_configs
            if seed.config.get("tcgen05_persistence_model") == "clc_persistent"
        ]
        assert twin["block_sizes"] == [1, 256, 256, 64]
        assert twin["tcgen05_strategy"] == "role_local_with_scheduler"
        assert twin["tcgen05_warp_spec_scheduler_warps"] == 1
        assert twin["tcgen05_sched_stage_count"] == TCGEN05_CLC_SEARCH_SCHED_STAGE_COUNT
        assert (twin["tcgen05_ab_stages"], twin["tcgen05_c_stages"]) == (6, 4)
        assert twin["tcgen05_batch_raster"] == "batch_slowest"
        sample = {**twin}
        del sample["tcgen05_sched_stage_count"]
        with batched.env:
            repair.fix_search_config(state, sample)
        assert sample["tcgen05_persistence_model"] == "clc_persistent"
        assert (
            sample["tcgen05_sched_stage_count"] == TCGEN05_CLC_SEARCH_SCHED_STAGE_COUNT
        )
        assert (sample["tcgen05_ab_stages"], sample["tcgen05_c_stages"]) == (6, 4)
        code = batched.to_code(helion.Config(**twin))
        assert _sched_pipeline_stages(code) == TCGEN05_CLC_SEARCH_SCHED_STAGE_COUNT
        assert "cute.make_layout((4, 4), stride=(1, 4))" in code
        # The SMEM model charges the mailbox stages past the two its
        # small-allocation allowance covers: two 8 B mbarriers and a 16 B
        # record each.
        arena = {
            stages: smem.default_layout_smem_bytes(
                state,
                bm=256,
                bn=256,
                bk=64,
                cluster_m=2,
                ab_stages=6,
                c_stages=4,
                stage_rows=False,
                sched_stage_count=stages,
            )
            for stages in (1, 2, 4, 8)
        }
        assert arena[1] == arena[2]
        assert (arena[4] - arena[2], arena[8] - arena[2]) == (2 * 32, 6 * 32)

        plain_state = plain.config_spec.tcgen05
        with plain.env:
            plain_seeds = seeds.autotune_seed_configs(plain_state)
        plain_clc = [
            seed.config
            for seed in plain_seeds
            if seed.config.get("tcgen05_persistence_model") == "clc_persistent"
        ]
        assert plain_clc
        assert all("tcgen05_sched_stage_count" not in seed for seed in plain_clc)
        plain_sample = {**plain_clc[0]}
        with plain.env:
            repair.fix_search_config(plain_state, plain_sample)
        assert plain_sample["tcgen05_persistence_model"] == "clc_persistent"
        assert "tcgen05_sched_stage_count" not in plain_sample


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _inductor_bmm_into(a: torch.Tensor, b: torch.Tensor, out: torch.Tensor) -> None:
    batch, m, k = a.shape
    n = b.shape[2]
    for tile_b, tile_m, tile_n in hl.tile((batch, m, n)):
        acc = hl.zeros([tile_b, tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.baddbmm(
                acc, a[tile_b, tile_m, tile_k], b[tile_b, tile_k, tile_n]
            )
        out[tile_b, tile_m, tile_n] = acc.to(out.dtype)


def test_a_batched_clc_pair_keeps_four_c_stages_where_the_arena_prices_them() -> None:
    """The search keeps a batched CLC candidate's four-deep C ring beside six
    AB stages where the arena model prices the subtile codegen renders: a
    row-major output over whole tiles ((128, 32) subtiles, 32 KiB). The
    static schedule of the same rings, a column-major output (CuTe's
    (128, 64) subtile, 64 KiB) and a K tail keep ``c_stages_fits``'s two C
    stages, and so does the CLC twin seed of the column-major output."""

    def bmm_into(k: int, *, column_major: bool) -> BoundKernel:
        out = torch.empty((32, 4096, 4096), dtype=torch.bfloat16)
        return _inductor_bmm_into._bind_isolated(
            (
                torch.empty((32, 4096, k), dtype=torch.bfloat16),
                torch.empty((32, 4096, k), dtype=torch.bfloat16).mT,
                out.mT if column_major else out,
            )
        )

    def twin(bound: BoundKernel) -> dict[str, object]:
        with bound.env:
            (config,) = [
                dict(seed.config)
                for seed in seeds.autotune_seed_configs(bound.config_spec.tcgen05)
                if seed.config.get("tcgen05_persistence_model") == "clc_persistent"
            ]
        return config

    def repaired(bound: BoundKernel, config: dict[str, object]) -> dict[str, object]:
        config = {**config, "tcgen05_c_stages": 4}
        with bound.env:
            repair.fix_search_config(bound.config_spec.tcgen05, config)
        return config

    with gb300_target(), forbid_cuda_work():
        row_major = bmm_into(128, column_major=False)
        column_major = bmm_into(128, column_major=True)
        clc = twin(row_major)
        assert (clc["tcgen05_ab_stages"], clc["tcgen05_c_stages"]) == (6, 4)
        assert twin(column_major)["tcgen05_c_stages"] == 2
        kept = repaired(row_major, clc)
        assert kept["tcgen05_persistence_model"] == "clc_persistent"
        assert kept["tcgen05_c_stages"] == 4
        static_with_scheduler = {
            **clc,
            "tcgen05_persistence_model": "static_persistent",
        }
        static_monolithic = {
            **static_with_scheduler,
            "tcgen05_strategy": "role_local_monolithic",
            "tcgen05_warp_spec_scheduler_warps": 0,
        }
        for static in (static_with_scheduler, static_monolithic):
            static = repaired(row_major, static)
            assert static["tcgen05_persistence_model"] == "static_persistent"
            assert static["tcgen05_c_stages"] == 2
        # The column-major candidate stays a CLC pair: the C-ring gate, not
        # the CLC check, takes its four C stages.
        dropped = repaired(column_major, clc)
        assert dropped["tcgen05_persistence_model"] == "clc_persistent"
        assert dropped["tcgen05_c_stages"] == 2
        k_tail = bmm_into(4096 + 32, column_major=False)
        assert smem.batched_clc_c_ring_priced(row_major.config_spec.tcgen05, bk=64)
        assert not smem.batched_clc_c_ring_priced(k_tail.config_spec.tcgen05, bk=64)
        assert repaired(k_tail, clc)["tcgen05_c_stages"] == 2


def test_one_cta_clc_gemms_render_the_staged_mailbox() -> None:
    """One-CTA CLC kernels take the staged work-tile mailbox too: their
    scheduler warp publishes each record into its own CTA's next stage, so a
    batch of 384 GEMMs of 512 x 512 x 64 on 128x64 tiles (one k-block a tile)
    renders an eight-stage scheduler pipeline. A one-CTA tile on a two-CTA
    cluster (the guarded CtaGroup.ONE bridge) keeps the one-record mailbox."""
    clc = {
        "block_sizes": [1, 128, 64, 64],
        "pid_type": "persistent_interleaved",
        "indexing": ["tensor_descriptor"] * 3,
        "tcgen05_ab_stages": 7,
        "tcgen05_batch_raster": "batch_slowest",
        "tcgen05_persistence_model": "clc_persistent",
        "tcgen05_strategy": "role_local_with_scheduler",
        "tcgen05_warp_spec_scheduler_warps": 1,
    }
    with gb300_target(), forbid_cuda_work():
        bound = bind_bmm((384, 512, 512, 64), torch.bfloat16, b_k_major=True)
        code = bound.to_code(
            helion.Config(**clc, tcgen05_cluster_m=1, tcgen05_sched_stage_count=8)
        )
        assert _sched_pipeline_stages(code) == 8
        assert "cute.make_layout((4, 8), stride=(1, 4))" in code
        with pytest.raises(InvalidConfig, match="tcgen05_sched_stage_count > 1"):
            bound.config_spec.normalize(
                {**clc, "tcgen05_cluster_m": 2, "tcgen05_sched_stage_count": 4}
            )


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _five_row_mm(
    a: torch.Tensor,
    b: torch.Tensor,
    r0: torch.Tensor,
    r1: torch.Tensor,
    r2: torch.Tensor,
    r3: torch.Tensor,
    r4: torch.Tensor,
    out: torch.Tensor,
) -> torch.Tensor:
    """``acc + r0[cols] + ... + r4[cols]``: five unpromoted bf16 rows."""
    m, k = a.shape
    n = b.shape[1]
    for rows, cols in hl.tile((m, n)):
        acc = hl.zeros((rows, cols), dtype=torch.float32)
        for inner in hl.tile(k):
            acc = torch.addmm(acc, a[rows, inner], b[inner, cols])
        out[rows, cols] = (
            acc + r0[cols] + r1[cols] + r2[cols] + r3[cols] + r4[cols]
        ).to(out.dtype)
    return out


def test_many_tile_bias_defaults_pick_the_row_placement() -> None:
    """Many tiles per pair: static full 256x128 tiles stage a promoted bias
    row before the accumulator wait (two K tiles: the epilogue bounds the
    pair), and five unpromoted rows the partial-output store cannot hold
    leave ``pre_acc_wait`` for the full tiles' TMA store (B200: promoted
    bias 65536x1152x128 44.3 -> 42.0 us, five rows 16384x30528x768 3284 ->
    2539 us)."""
    bf16 = torch.bfloat16
    with patch(
        "helion._compiler.cute.tcgen05.search_plan._cuda_num_sms_or_zero",
        return_value=148,
    ):
        bias = promoted_bias_mm_into._bind_isolated(
            (
                torch.empty((65536, 128), dtype=bf16),
                torch.empty((128, 1152), dtype=bf16),
                torch.empty((1152,), dtype=bf16),
                torch.empty((65536, 1152), dtype=bf16),
            )
        ).config_spec.default_config()
        rows_spec = _five_row_mm._bind_isolated(
            (
                torch.empty((16384, 768), dtype=bf16),
                torch.empty((768, 30528), dtype=bf16),
                *(torch.empty((30528,), dtype=bf16) for _ in range(5)),
                torch.empty((16384, 30528), dtype=bf16),
            )
        ).config_spec
        rows = rows_spec.default_config()
    assert bias.block_sizes == [256, 128, 64]
    assert bias.config["tcgen05_aux_load_placement"] == "pre_acc_wait"
    assert bias.config["tcgen05_ab_stages"] == 7
    # the partial-output store does not hold the five rows: the full tiles'
    # TMA store, the edge tiles' SIMT store
    assert rows.config["tcgen05_aux_load_placement"] == "post_acc_wait"
    assert not smem.simt_aux_partial_output_fits(
        rows_spec._cute_tcgen05_config,
        dict(rows.config),
        bm=256,
        bn=256,
        bk=64,
        cluster_m=2,
        ab_stages=rows.config["tcgen05_ab_stages"],
        c_stages=rows.config["tcgen05_c_stages"],
    )


def test_one_cta_n_edge_admission_needs_known_store_facts() -> None:
    """Two column-major outputs of a biased accumulator leave the search no
    store facts: their persistent one-CTA N-edge sample goes flat instead of
    running persistent on the SIMT store codegen gives a column-major
    auxiliary epilogue."""
    m, n, k = 8192, 576, 192
    with patch(
        "helion._compiler.cute.tcgen05.search_plan._cuda_num_sms_or_zero",
        return_value=148,
    ):
        bound = _two_output_bias_mm._bind_isolated(
            (
                torch.empty((m, k), dtype=torch.bfloat16),
                torch.empty((k, n), dtype=torch.bfloat16),
                torch.empty((n,), dtype=torch.bfloat16),
                torch.empty((n, m), dtype=torch.bfloat16).T,
                torch.empty((n, m), dtype=torch.bfloat16).T,
            )
        )
        spec = bound.config_spec
        config = spec.default_config()
        config.config.update(
            block_sizes=[128, 256, 64],
            pid_type="persistent_interleaved",
            tcgen05_cluster_m=1,
            tcgen05_ab_stages=3,
            tcgen05_aux_load_placement="post_acc_wait",
        )
        spec.normalize(config, _fix_invalid=True)
    assert spec._cute_tcgen05_config.pipeline_smem_facts is None
    assert config.config["pid_type"] == "flat"


@pytest.mark.parametrize(
    ("m", "n", "block_sizes", "ab_stages"),
    (
        # one row of M tiles: 394 128x128 tiles (2.66 waves of 148) over 197
        # 128x256 ones (1.33 waves)
        (128, 50400, [128, 128, 64], 6),
        # two rows: the 256x256 pair keeps the MMA width
        (256, 50400, [256, 256, 64], 6),
        # five rows of N-edge tiles keep the 128x256 tile (the 128-wide one
        # is a single-row candidate only)
        (640, 9000, [128, 256, 64], 3),
    ),
)
def test_decode_bias_default_tile(
    m: int, n: int, block_sizes: list[int], ab_stages: int
) -> None:
    """A decode GEMM (one row of M tiles) streams B: the MMA width buys
    nothing and the N tiles' wave quantization decides, so 128x50400x4096 +
    bias defaults to the persistent one-CTA 128x128 tile at the deepest ring
    (0.99 of the ATen GEMM, against 0.83 on 128x256), storing every tile
    through TMA; more rows of M tiles keep the wider tiles."""
    k = 4096
    with patch(
        "helion._compiler.cute.tcgen05.search_plan._cuda_num_sms_or_zero",
        return_value=148,
    ):
        bound = bias_mm_into._bind_isolated(
            (
                torch.empty((m, k), dtype=torch.bfloat16),
                torch.empty((k, n), dtype=torch.bfloat16),
                torch.empty((n,), dtype=torch.bfloat16),
                torch.empty((m, n), dtype=torch.bfloat16),
            )
        )
        config = bound.config_spec.default_config()
        code = bound.to_code(config)
    assert config.block_sizes == block_sizes
    assert config.config["pid_type"] == "persistent_interleaved"
    assert config.config["tcgen05_ab_stages"] == ab_stages
    assert "tcgen05_tma_store_atom" in code
    assert "cute.nvgpu.CopyR2GOp()" not in code


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _bf16_residual_f32_mm(
    a: torch.Tensor, b: torch.Tensor, residual: torch.Tensor, out: torch.Tensor
) -> None:
    """An FP32 output plus a bf16 exact-shape residual (no dtype match)."""
    m, k = a.shape
    n = b.shape[1]
    for rows, cols in hl.tile((m, n)):
        acc = hl.zeros((rows, cols), dtype=torch.float32)
        for inner in hl.tile(k):
            acc = torch.addmm(acc, a[rows, inner], b[inner, cols])
        out[rows, cols] = acc + residual[rows, cols].to(torch.float32)


def test_one_cta_n_edge_residual_default_needs_k_tiles() -> None:
    """An exact-shape residual bounds the 256-wide tile's epilogue on few K
    tiles: the one-CTA 128x256 N-edge default takes it from 8 K tiles
    (25216x576x1024 + residual: 100 us against the flat default's 260), and
    25216x576x192 keeps the flat default (78 us against 88 at K=256)."""
    defaults = {}
    with patch(
        "helion._compiler.cute.tcgen05.search_plan._cuda_num_sms_or_zero",
        return_value=148,
    ):
        for k in (192, 1024):
            bound = rank_two_aux._bind_isolated(
                (
                    torch.empty((25216, k), dtype=torch.bfloat16),
                    torch.empty((k, 576), dtype=torch.bfloat16),
                    torch.empty((25216, 576), dtype=torch.bfloat16),
                )
            )
            config = bound.config_spec.default_config().config
            defaults[k] = (config["block_sizes"], config["pid_type"])
    assert defaults[192][1] == "flat"
    assert defaults[1024] == ([128, 256, 64], "persistent_interleaved")


def test_one_cta_n_edge_residual_gate_ignores_the_residual_dtype() -> None:
    """A bf16 residual of an FP32 output bounds the 256-wide tile's epilogue
    as much as one of the output's dtype: 25216x576x192 keeps the flat
    default too."""
    with patch(
        "helion._compiler.cute.tcgen05.search_plan._cuda_num_sms_or_zero",
        return_value=148,
    ):
        bound = _bf16_residual_f32_mm._bind_isolated(
            (
                torch.empty((25216, 192), dtype=torch.bfloat16),
                torch.empty((192, 576), dtype=torch.bfloat16),
                torch.empty((25216, 576), dtype=torch.bfloat16),
                torch.empty((25216, 576), dtype=torch.float32),
            )
        )
        state = bound.config_spec._cute_tcgen05_config
        config = bound.config_spec.default_config().config
    assert state.exact_shape_aux_kernel_detected
    assert config["pid_type"] == "flat"


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _bmm_into(a: torch.Tensor, b: torch.Tensor, out: torch.Tensor) -> None:
    """A batched GEMM: partial tiles only on the flat one-CTA pipeline."""
    bsz, m, k = a.shape
    n = b.shape[2]
    for bi, rows, cols in hl.tile((bsz, m, n), block_size=[1, None, None]):
        acc = hl.zeros((bi, rows, cols), dtype=torch.float32)
        for inner in hl.tile(k):
            acc = torch.baddbmm(acc, a[bi, rows, inner], b[bi, inner, cols])
        out[bi, rows, cols] = acc.to(out.dtype)


@without_product_tile_default()
def test_one_cta_n_edge_default_survives_the_search_fixups() -> None:
    """The one-CTA 128x256 N-edge default is the deepest ring the search
    fixups keep persistent (an auxiliary edge epilogue's C ring goes to 4
    stages: K=768 takes ab=3), a sampled deeper AB ring shortens to it
    instead of going flat, and batched GEMMs keep their flat default (a
    persistent batched partial tile falls back to scalar code)."""
    bf16 = torch.bfloat16
    with patch(
        "helion._compiler.cute.tcgen05.search_plan._cuda_num_sms_or_zero",
        return_value=148,
    ):
        bias = bias_mm_into._bind_isolated(
            (
                torch.empty((25216, 768), dtype=bf16),
                torch.empty((768, 576), dtype=bf16),
                torch.empty((576,), dtype=bf16),
                torch.empty((25216, 576), dtype=bf16),
            )
        )
        bias_config = bias.config_spec.default_config()
        bias_code = bias.to_code(bias_config)
        sampled = helion.Config(**{**bias_config.config, "tcgen05_ab_stages": 6})
        bias.config_spec.normalize(sampled, _fix_invalid=True)
        batched = _bmm_into._bind_isolated(
            (
                torch.empty((4, 1024, 192), dtype=bf16),
                torch.empty((4, 192, 576), dtype=bf16),
                torch.empty((4, 1024, 576), dtype=bf16),
            )
        )
        batched_config = batched.config_spec.default_config()
    assert bias_config.config["pid_type"] == "persistent_interleaved"
    assert bias_config.config["tcgen05_ab_stages"] == 3
    assert sampled.config["pid_type"] == "persistent_interleaved"
    assert sampled.config["tcgen05_ab_stages"] == 3
    assert "tcgen05_tma_store_atom" in bias_code
    assert "cute.nvgpu.CopyR2GOp()" not in bias_code
    assert batched_config.config["pid_type"] == "flat"


def test_one_k_tile_n_edge_default_runs_one_ab_stage() -> None:
    """With one K tile the one-CTA N-edge candidate runs one AB stage, and
    the ring fixup keeps it persistent there (bf16 25216x576x64: 8.2 us
    persistent at ab=1, 26.9 on the flat 128x16 default)."""
    with patch(
        "helion._compiler.cute.tcgen05.search_plan._cuda_num_sms_or_zero",
        return_value=148,
    ):
        bound = plain_mm_into._bind_isolated(
            (
                torch.empty((25216, 64), dtype=torch.bfloat16),
                torch.empty((64, 576), dtype=torch.bfloat16),
                torch.empty((25216, 576), dtype=torch.bfloat16),
            )
        )
        config = bound.config_spec.default_config().config
    assert config["block_sizes"] == [128, 256, 64]
    assert config["pid_type"] == "persistent_interleaved"
    assert config["tcgen05_ab_stages"] == 1


def test_one_cta_n_edge_rings_are_judged_after_the_ring_fixups() -> None:
    """The persistence of a one-CTA N-edge sample follows its final rings:
    samples the ring fixups leave identical (a sampled C ring of 4 goes to
    2 on this plain one-CTA tile) project to the same persistent kernel on
    the TMA store."""
    with patch(
        "helion._compiler.cute.tcgen05.search_plan._cuda_num_sms_or_zero",
        return_value=148,
    ):
        bound = plain_mm_into._bind_isolated(
            (
                torch.empty((25216, 768), dtype=torch.bfloat16),
                torch.empty((768, 576), dtype=torch.bfloat16),
                torch.empty((25216, 576), dtype=torch.bfloat16),
            )
        )
        spec = bound.config_spec
        projected = []
        for c_stages in (4, 2):
            config = helion.Config(
                **{
                    **spec.default_config().config,
                    "block_sizes": [128, 256, 64],
                    "pid_type": "persistent_interleaved",
                    "tcgen05_cluster_m": 1,
                    "tcgen05_ab_stages": 4,
                    "tcgen05_c_stages": c_stages,
                }
            )
            spec.normalize(config, _fix_invalid=True)
            projected.append(config)
        code = bound.to_code(projected[0])
    assert projected[0].config == projected[1].config
    assert projected[0].config["pid_type"] == "persistent_interleaved"
    assert "tcgen05_tma_store_atom" in code
    assert "cute.nvgpu.CopyR2GOp()" not in code


def test_hybrid_store_edge_reads_a_staged_row_from_global_memory() -> None:
    """A ``pre_acc_wait`` row stage lives in the full-tile branch of the
    hybrid TMA/SIMT store; the SIMT edge branch reads the row from global
    memory instead of the stage it never allocated (``NameError`` in the DSL
    when the edge built its view over the stage)."""
    with patch(
        "helion._compiler.cute.tcgen05.search_plan._cuda_num_sms_or_zero",
        return_value=148,
    ):
        bound = promoted_bias_mm_into._bind_isolated(
            (
                torch.empty((4096, 128), dtype=torch.bfloat16),
                torch.empty((128, 30000), dtype=torch.bfloat16),
                torch.empty((30000,), dtype=torch.bfloat16),
                torch.empty((4096, 30000), dtype=torch.bfloat16),
            )
        )
        config = bound.config_spec.default_config()
        # ab5 leaves SMEM for the C ring and the row stage: the hybrid store
        config.config.update(
            tcgen05_aux_load_placement="pre_acc_wait", tcgen05_ab_stages=5
        )
        code = bound.to_code(config)
    full, edge = full_and_edge_store_bodies(code)
    assert "tcgen05_tma_store_atom" in full
    assert "make_tensor(tcgen05_aux_rowvec_smem_0.iterator" in full
    assert "tcgen05_aux_rowvec_smem" not in edge
    assert "make_tensor(bias.iterator" in edge


def _k_tail_bind(m: int, n: int, k: int) -> BoundKernel:
    return plain_mm_into._bind_isolated(
        (
            torch.empty((m, k), dtype=torch.bfloat16),
            torch.empty((n, k), dtype=torch.bfloat16).T,
            torch.empty((m, n), dtype=torch.float32),
        )
    )


@pytest.mark.parametrize(
    ("shape", "family"),
    (
        # whole M and N, a K no 64-deep tile divides (Blenderbot's 8008)
        ((2048, 2560, 8008), True),
        # ragged in both M and N with a K tail: the family's own shapes
        ((3000, 3000, 3000), True),
        # a single ragged edge with a K tail: the family's pairs clip it too
        ((1000, 2560, 8008), True),
        # whole K: the dense families
        ((2048, 2560, 8000), False),
    ),
)
def test_k_tail_shapes_take_the_edge_k_tail_family(
    shape: tuple[int, int, int], family: bool
) -> None:
    """A K tail on whole M and N tiles runs the edge + K-tail CtaGroup.TWO
    family (bf16 2048x2560x8008: 0.92 of cuBLAS on its 256x256x64 seed, 0.75
    on the flat winner), whose tile the autotune-off default takes instead of
    the flat 128x16 kernel (0.08)."""
    with patch(
        "helion._compiler.cute.tcgen05.search_plan._cuda_num_sms_or_zero",
        return_value=148,
    ):
        bound = _k_tail_bind(*shape)
        state = bound.config_spec._cute_tcgen05_config
        constraints = state.cluster_m2_search_constraints
        config = bound.config_spec.default_config()
    assert (constraints is not None and constraints.allow_edge_k_tail_family) == family
    if family:
        assert config.block_sizes == [256, 256, 64]
        assert config.config["tcgen05_cluster_m"] == 2
        # the family's own seed, with its deep bk=64 ring as normalization keeps it
        assert ([256, 256, 64], "clc_persistent", 5) in [
            (
                seed.config["block_sizes"],
                seed.config.get("tcgen05_persistence_model"),
                seed.config.get("tcgen05_ab_stages"),
            )
            for seed in bound.config_spec.compiler_seed_configs
        ]


def test_edge_k_tail_default_needs_the_dense_gemm_body() -> None:
    """The family's default promotes only a plain dense GEMM body: an atomic
    beside the warp roles keeps the flat default."""
    with patch(
        "helion._compiler.cute.tcgen05.search_plan._cuda_num_sms_or_zero",
        return_value=148,
    ):
        bound = atomic_output_mm._bind_isolated(
            (
                torch.empty((3000, 3000), dtype=torch.bfloat16),
                torch.empty((3000, 3000), dtype=torch.bfloat16),
                torch.zeros((1,), dtype=torch.int32),
            )
        )
        config = bound.config_spec.default_config()
    assert config.config.get("tcgen05_persistence_model") != "clc_persistent"


@pytest.mark.parametrize(
    ("m", "n", "k"),
    (
        # the small-grid pair, an N-edge 256x256 pair, a persistent one-CTA
        # 128x256 tile on N-edge tiles, the FFI direct-entry pair of whole
        # 256x256 tiles
        (128, 4096, 9216),
        (4096, 2000, 768),
        (25216, 576, 192),
        (4096, 4096, 4096),
    ),
)
def test_default_keeps_atomics_on_the_flat_base_default(m: int, n: int, k: int) -> None:
    """An atomic beside the warp roles keeps every grid on the flat base
    default: codegen refuses atomics on two-CTA pairs and on persistent CTAs
    that own several tiles (``reject_atomics_beside_warp_roles``), the FFI
    direct-entry base default of whole 256x256 tiles included."""
    with patch(
        "helion._compiler.cute.tcgen05.search_plan._cuda_num_sms_or_zero",
        return_value=148,
    ):
        bound = atomic_output_mm._bind_isolated(
            (
                torch.empty((m, k), dtype=torch.bfloat16),
                torch.empty((k, n), dtype=torch.bfloat16),
                torch.zeros((1,), dtype=torch.int32),
            )
        )
        config = bound.config_spec.default_config()
        bound.to_code(config)
    assert config.config.get("tcgen05_cluster_m", 1) == 1
    assert config.config.get("pid_type", "flat") == "flat"


@without_product_tile_default()
def test_small_grid_default_keeps_the_search_bounds() -> None:
    """Two 128x128 output tiles on 148 SMs: the search admits the 64-row
    one-CTA tile for grids smaller than the SM count (the 256-row operands
    alone would pin the floor at 128 rows), and the register-MMA family
    admitted on this latency-bound problem widens the M floor to its 16-row
    atom; K tiles reach min(128, K). The small-N problem cannot form the
    256x256 CtaGroup.TWO tile, so the cluster search stays at one CTA, and
    the default is the paired-pipeline 128-row pair seed, which the
    allocation proof validates outside that search."""
    args = (
        torch.empty([256, 64], dtype=torch.float16),
        torch.empty([64, 128], dtype=torch.float16),
    )
    with patch(
        "helion._compiler.cute.tcgen05.search_plan._cuda_num_sms_or_zero",
        return_value=148,
    ):
        spec = _addmm_mm._bind_isolated(args).config_spec
        default = spec.default_config().config
    assert [x.min_size for x in spec.block_sizes] == [16, 8, 16]
    assert [x.max_size for x in spec.block_sizes] == [256, 128, 64]
    assert default["l2_groupings"] == [1]
    assert spec.tcgen05.cluster_m_search_choices == (1,)
    assert default["block_sizes"] == [128, 64, 64]
    assert default["tcgen05_cluster_m"] == 2
    assert "persistent_blocked" in spec.allowed_pid_types
    assert "persistent_interleaved" in spec.allowed_pid_types


@without_product_tile_default()
def test_small_grid_relu_default_is_the_pair_not_a_thread_local_tile() -> None:
    """A regular (ReLU) epilogue does not take the thread-local epilogue
    heuristic; the paired-pipeline seeds' 128-row pair is the default."""
    args = (
        torch.empty([128, 128], dtype=torch.bfloat16),
        torch.empty([128, 128], dtype=torch.bfloat16),
    )
    with patch(
        "helion._compiler.cute.tcgen05.search_plan._cuda_num_sms_or_zero",
        return_value=148,
    ):
        spec = _relu_mm._bind_isolated(args).config_spec
        default = spec.compiler_default_config
    assert CuteTcgen05ThreadLocalEpilogueHeuristic.name not in spec.autotuner_heuristics
    assert default is not None
    assert default.config["tcgen05_cluster_m"] == 2
    assert default.config["block_sizes"][0] == 128


@pytest.mark.parametrize(("m", "n", "k"), ((128, 9600, 4096), (1152, 1152, 1024)))
@without_product_tile_default()
def test_small_grid_default_takes_the_fewest_waves(m: int, n: int, k: int) -> None:
    """Where no 128-row pair fits one wave the small-grid default takes the
    one with the fewest (the 128x128 pair's two), not the flat 64x16 base
    tile (B200: 128x9600x4096 137 -> 29 us, 1152x1152x1024 37 -> 12 us; ATen
    27 and 10.8 us)."""
    with patch(
        "helion._compiler.cute.tcgen05.search_plan._cuda_num_sms_or_zero",
        return_value=148,
    ):
        bound = plain_mm._bind_isolated(
            (
                torch.empty((m, k), dtype=torch.bfloat16),
                torch.empty((k, n), dtype=torch.bfloat16),
            )
        )
        config = bound.config_spec.default_config()
        bound.to_code(config)
    assert config.block_sizes[:2] == [128, 128]
    assert config.config["tcgen05_cluster_m"] == 2


# Small grids no 128-row pair serves: a 32-row M (32x4096x4096; a 64-row M
# over whole K packets runs the persistent one-CTA tile,
# ``test_cute_tcgen05_fixed_cost.py``), K tails
# under 128-row M (K=1000, 16 k-blocks: unsplit, at two per-SM CTA counts;
# a single ragged edge with 128 rows or more runs the edge family's pairs,
# ``test_single_edge_k_tail_runs_the_128_row_pair``, and its 64-wide pairs
# where their grid fills a quarter of the SMs: 128x4096x1000,
# ``test_edge_family_runs_the_64_wide_pair_over_a_k_tail_on_a_half_empty_grid``;
# 128x1024x1000's 16 of them do not), a K loop
# past the pairs' 256 k-blocks, the 32 k-block minimum's edge (31 unsplit,
# 32 in four slices) and three CTAs per SM capping 216 tiles at two slices.
@pytest.mark.parametrize(
    ("m", "n", "k", "split"),
    (
        (32, 4096, 4096, 4),
        (32, 1280, 1000, 1),
        (128, 1024, 1000, 1),
        (256, 512, 32768, 8),
        (32, 4096, 1984, 1),
        (32, 4096, 2048, 4),
        (64, 13824, 2048, 2),
    ),
)
def test_small_grid_without_a_pair_splits_k(m: int, n: int, k: int, split: int) -> None:
    """The flat one-CTA 64x64x64 tile, not the flat 64x16 base tile, over a
    K loop of 32 k-blocks or more splitting K into the most slices of at
    least four k-blocks whose CTAs three per SM hold (64 tiles of
    32x4096x4096: four slices, 256 CTAs); unsplit over 16 k-blocks. A plain
    product of fewer than 64 rows, or whose rows of a are no whole cache
    lines, has it for a seed: ``cute_product_tile`` has the default."""
    with patch(
        "helion._compiler.cute.tcgen05.search_plan._cuda_num_sms_or_zero",
        return_value=148,
    ):
        bound = plain_mm._bind_isolated(
            (
                torch.empty((m, k), dtype=torch.bfloat16),
                torch.empty((k, n), dtype=torch.bfloat16),
            )
        )
        spec = bound.config_spec
        with bound.env:
            seed = CuteTcgen05DefaultTileHeuristic.get_seed_config(
                bound.env, bound.host_function.device_ir
            )
            assert seed is not None
            generation = ConfigGeneration(spec)
            _, config = generation.canonicalize_flat(generation.flatten(seed))
        source = bound.to_code(config)
    assert config.block_sizes == [64, 64, 64]
    assert config.config["pid_type"] == "flat"
    assert config.config["tcgen05_split_k"] == split
    assert config.config["tcgen05_ab_stages"] == 4
    assert "cute.gemm(" in source


# Short K loops keep the 64x64 tile unsplit (under the 32 k-block minimum:
# five k-blocks, three at three AB stages, and a 16 k-block K tail);
# without the flat-edge TMA path a K tail stays unsplit too, and a sampled
# split is dropped there.
@pytest.mark.parametrize(
    ("m", "n", "k", "ab_stages", "flat_edge_tma"),
    (
        (64, 4096, 320, 4, True),
        (64, 4096, 192, 3, True),
        (128, 1024, 1000, 4, True),
        (64, 4096, 4000, 4, False),
    ),
)
@without_product_tile_default()
def test_small_grid_split_k_default_edges(
    m: int, n: int, k: int, ab_stages: int, flat_edge_tma: bool
) -> None:
    # (The rows of a lie in whole cache lines, also where K does not fill the last.
    # Others take the tiles of ``cute_product_tile``.)
    with patch(
        "helion._compiler.cute.tcgen05.search_plan._cuda_num_sms_or_zero",
        return_value=148,
    ):
        bound = helion.kernel(
            plain_mm.fn,
            backend="cute",
            static_shapes=True,
            autotune_effort="none",
            cute_flat_edge_tma=flat_edge_tma,
        )._bind_isolated(
            (
                torch.empty((m, -(-k // 64) * 64), dtype=torch.bfloat16)[:, :k],
                torch.empty((k, n), dtype=torch.bfloat16),
            )
        )
        config = bound.config_spec.default_config()
        assert "cute.gemm(" in bound.to_code(config)
        # a sampled split stays off a ragged grid without the flat-edge path
        sample = {**config.config, "tcgen05_split_k": 4}
        bound.config_spec.normalize(sample, _fix_invalid=True)
        if not flat_edge_tma:
            # and an explicit one is refused before codegen
            with pytest.raises(exc.InvalidConfig, match="splits whole tiles only"):
                bound.config_spec.normalize(
                    helion.Config(**{**config.config, "tcgen05_split_k": 4})
                )
    assert config.block_sizes == [64, 64, 64]
    assert config.config["pid_type"] == "flat"
    assert config.config["tcgen05_split_k"] == 1
    assert config.config["tcgen05_ab_stages"] == ab_stages
    # (four slices need four k-blocks)
    assert sample["tcgen05_split_k"] == (4 if flat_edge_tma and k >= 4 * 64 else 1)


@pytest.mark.parametrize(
    ("m", "n", "k", "columns"), ((320, 2048, 1000, 128), (1280, 1600, 1000, 256))
)
def test_single_edge_k_tail_runs_the_128_row_pair(
    m: int, n: int, k: int, columns: int
) -> None:
    """One ragged edge (of the 256-row pair) with a 16-bit K tail joins the
    edge + K-tail family, whose 128-row pair the default takes (GB300,
    full-effort autotune, of cuBLAS: 320x2048x1000 0.57 on the flat winner ->
    0.71, 1280x1600x1000 0.70 -> 0.99; the latter untuned: 8.2 us with 128
    columns, 5.9 us with 256, cuBLAS 5.4 us): the role-local producer issues
    the partial last K tile, which TMA zero-fills."""
    with patch(
        "helion._compiler.cute.tcgen05.search_plan._cuda_num_sms_or_zero",
        return_value=148,
    ):
        bound = plain_mm._bind_isolated(
            (
                torch.empty((m, k), dtype=torch.bfloat16),
                torch.empty((k, n), dtype=torch.bfloat16),
            )
        )
        constraints = (
            bound.config_spec._cute_tcgen05_config.cluster_m2_search_constraints
        )
        config = bound.config_spec.default_config()
        source = bound.to_code(config)
    assert constraints is not None and constraints.allow_edge_k_tail_family
    assert config.block_sizes[:2] == [128, columns]
    assert config.config["tcgen05_cta_group"] == "two"
    # the producer issues a K tile that starts inside K (``tile_offset_2 +
    # ... < K``), the partial last one included, not only tiles that end
    # inside it (``... <= K``)
    assert f") < cutlass.Int32({k}))" in source
    assert "_helion_tcgen05_persistent_total_tiles" not in source


def test_single_edge_k_tail_pairs_take_one_n_cluster() -> None:
    """``cute_mma`` runs a single ragged edge's K tail on one N cluster only
    (``tcgen05_single_edge_k_tail``); a pair on two N clusters there falls
    back to the guarded path, whose host guard refuses every launch. Over an
    even count of 256-wide N tiles, an M edge (320x2048x1000) and an N edge
    (1280x1800x1000) seed no 2x2 cluster, and a sampled one takes one N
    cluster."""
    with patch(
        "helion._compiler.cute.tcgen05.search_plan._cuda_num_sms_or_zero",
        return_value=148,
    ):
        for (m, n, k), render in (
            ((320, 2048, 1000), True),
            ((1280, 1800, 1000), False),
        ):
            bound = plain_mm._bind_isolated(
                (
                    torch.empty((m, k), dtype=torch.bfloat16),
                    torch.empty((k, n), dtype=torch.bfloat16),
                )
            )
            spec = bound.config_spec
            state = spec._cute_tcgen05_config
            constraints = state.cluster_m2_search_constraints
            assert constraints is not None and constraints.allow_edge_k_tail_family
            pairs = [
                seed.config
                for seed in seeds.autotune_seed_configs(state)
                if seed.config.get("tcgen05_cluster_m") == 2
            ]
            assert pairs
            assert all(pair.get("tcgen05_cluster_n", 1) == 1 for pair in pairs)
            edge_seed = seeds._plain_edge_seed_config(state)
            assert edge_seed is not None
            config = helion.Config(**{**edge_seed.config, "tcgen05_cluster_n": 2})
            spec.normalize(config, _fix_invalid=True)
            assert config.config["tcgen05_cluster_m"] == 2
            assert config.config["tcgen05_cluster_n"] == 1
            if render:
                source = bound.to_code(config)
                assert "_helion_tcgen05_persistent_total_tiles" not in source


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _pinned_k_block_mm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    m, k = a.shape
    n = b.shape[1]
    block_k = hl.register_block_size(128, 128)
    out = torch.empty((m, n), dtype=torch.bfloat16, device=a.device)
    for rows, cols in hl.tile((m, n)):
        acc = hl.zeros((rows, cols), dtype=torch.float32)
        for inner in hl.tile(k, block_size=block_k):
            acc = hl.dot(a[rows, inner], b[inner, cols], acc=acc)
        out[rows, cols] = acc.to(torch.bfloat16)
    return out


@without_product_tile_default()
def test_split_k_default_counts_slices_on_the_tile_that_runs() -> None:
    """A K block pinned to 128 runs 128-deep k-blocks: 4096 deep holds 32,
    so eight slices of four (the 64-deep count would split in sixteen, two
    128-deep k-blocks each)."""
    m, n, k = 128, 512, 4096
    with patch(
        "helion._compiler.cute.tcgen05.search_plan._cuda_num_sms_or_zero",
        return_value=148,
    ):
        bound = _pinned_k_block_mm._bind_isolated(
            (
                torch.empty((m, k), dtype=torch.bfloat16),
                torch.empty((k, n), dtype=torch.bfloat16),
            )
        )
        config = bound.config_spec.default_config()
    # the registered K block comes first: K, M, N
    assert config.block_sizes == [128, 64, 64]
    assert config.config["tcgen05_split_k"] == 8


def test_unaligned_output_small_grid_takes_the_one_cta_tile() -> None:
    """TMA operands into 65-column rows (130 bytes, no TensorMap): the small
    grid takes the split-K default's one-CTA tile, unsplit over its eight
    k-blocks, its SIMT store taking the output."""
    m, n, k = 96, 65, 512
    with patch(
        "helion._compiler.cute.tcgen05.search_plan._cuda_num_sms_or_zero",
        return_value=148,
    ):
        bound = bias_mm_into._bind_isolated(
            (
                torch.empty((m, k), dtype=torch.bfloat16),
                torch.empty((n, k), dtype=torch.bfloat16).T,
                torch.empty((n,), dtype=torch.bfloat16),
                torch.empty((m, n), dtype=torch.bfloat16),
            )
        )
        spec = bound.config_spec
        config = spec.default_config()
        source = bound.to_code(config)
    assert not spec.tcgen05.matmul_operands_tma_provable
    assert spec.tcgen05.matmul_inputs_tma_provable
    assert config.block_sizes == [64, 64, 64]
    assert config.config["tcgen05_split_k"] == 1
    assert "cute.gemm(" in source


# A batch of one: codegen splits no leading passthrough axis, so split-K is
# off its search surface (and its default keeps the base default's tile).
def test_batch_of_one_takes_no_split_k_search() -> None:
    with patch(
        "helion._compiler.cute.tcgen05.search_plan._cuda_num_sms_or_zero",
        return_value=148,
    ):
        bound = _scaled_bmm._bind_isolated(
            (
                torch.empty((1, 64, 1000), dtype=torch.bfloat16),
                torch.empty((1, 1000, 4096), dtype=torch.bfloat16),
            )
        )
        state = bound.config_spec._cute_tcgen05_config
        config = bound.config_spec.default_config()
        # an explicit split is refused by the strict pass, not by codegen
        explicit = helion.Config(
            block_sizes=[1, 64, 64, 64], pid_type="flat", tcgen05_split_k=4
        )
        with pytest.raises(helion.exc.InvalidConfig, match="tcgen05_split_k=4"):
            bound.config_spec.normalize(explicit)
    assert state.matmul_has_leading_passthrough
    assert surface.split_k_search_choices(state) == ()
    assert config.config.get("tcgen05_split_k", 1) == 1


def test_small_grid_default_loads_the_row_before_the_accumulator_wait() -> None:
    """On the small-grid pair the bias row loaded before the accumulator wait
    (``pre_acc_wait``) wins the tie, and the AB ring stops at the K loop's
    one 64-deep block."""
    m, n, k = 128, 9216, 64
    with patch(
        "helion._compiler.cute.tcgen05.search_plan._cuda_num_sms_or_zero",
        return_value=148,
    ):
        bound = bias_mm_into._bind_isolated(
            (
                torch.empty((m, k), dtype=torch.bfloat16),
                torch.empty((k, n), dtype=torch.bfloat16),
                torch.empty((n,), dtype=torch.bfloat16),
                torch.empty((m, n), dtype=torch.bfloat16),
            )
        )
        config = bound.config_spec.default_config()
    assert config.block_sizes[0] == 128
    assert config.config["tcgen05_cluster_m"] == 2
    assert config.config["tcgen05_aux_load_placement"] == "pre_acc_wait"
    assert config.config["tcgen05_ab_stages"] == 2


def test_edge_k_tail_cluster_n2_seed_needs_even_n_tiles() -> None:
    """The family's 4-CTA seed pairs N tiles: 1100 columns are 5 tiles of
    256, which the cluster refuses."""
    with patch(
        "helion._compiler.cute.tcgen05.search_plan._cuda_num_sms_or_zero",
        return_value=148,
    ):
        bound = _k_tail_bind(1100, 1100, 3000)
        state = bound.config_spec._cute_tcgen05_config
        with bound.env:
            seed_configs = seeds.autotune_seed_configs(state)
    assert state.cluster_m2_search_constraints is not None
    assert state.cluster_m2_search_constraints.allow_edge_k_tail_family
    assert seed_configs
    assert all(seed.config.get("tcgen05_cluster_n") != 2 for seed in seed_configs)


def test_default_tile_keeps_ffi_on_whole_waves() -> None:
    """The direct-entry default runs six 64-deep AB stages."""
    config = _default_with_sms((4096, 4096, 4096), 148)
    assert config.config.get("tcgen05_tvm_ffi_launch") is True
    assert config.block_sizes == [256, 256, 64]
    assert config.config["tcgen05_ab_stages"] == 6
    assert config.config["tcgen05_c_stages"] == 2


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _mm_k128(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    m, k = a.shape
    n = b.shape[1]
    out = torch.empty((m, n), dtype=torch.bfloat16, device=a.device)
    block_k = hl.register_block_size(128, 128)
    for rows, cols in hl.tile((m, n)):
        acc = hl.zeros((rows, cols), dtype=torch.float32)
        for inner in hl.tile(k, block_size=block_k):
            acc = hl.dot(a[rows, inner], b[inner, cols], acc=acc)
        out[rows, cols] = acc.to(torch.bfloat16)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _mm_n128(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    m, k = a.shape
    n = b.shape[1]
    out = torch.empty((m, n), dtype=torch.bfloat16, device=a.device)
    block_n = hl.register_block_size(16, 128)
    for rows, cols in hl.tile((m, n), block_size=[None, block_n]):
        acc = hl.zeros((rows, cols), dtype=torch.float32)
        for inner in hl.tile(k):
            acc = hl.dot(a[rows, inner], b[inner, cols], acc=acc)
        out[rows, cols] = acc.to(torch.bfloat16)
    return out


def test_default_tile_stays_inside_registered_block_sizes() -> None:
    """An N tile registered at most 128 wide keeps the promoted default
    inside it: the one-CTA 128x256 candidate the M quantization prefers at
    25216x768x3072 would leave the declared range."""
    with patch(
        "helion._compiler.cute.tcgen05.search_plan._cuda_num_sms_or_zero",
        return_value=148,
    ):
        bound = _mm_n128._bind_isolated(
            (
                torch.empty((25216, 3072), dtype=torch.bfloat16),
                torch.empty((3072, 768), dtype=torch.bfloat16),
            )
        )
        config = bound.config_spec.default_config()
    view = facts._matmul_config_view(bound.config_spec.tcgen05, dict(config.config))
    assert view is not None
    blocks, _m_index, n_index, _k_index = view
    assert blocks[n_index] <= 128


def test_direct_entry_seed_deepens_64_deep_k_tiles() -> None:
    """K=576 takes only 64-deep tiles: six stages instead of three."""
    seed = seeds.full_tile_direct_entry_seed_config(
        _plain_bind(8192, 4096, 576).config_spec.tcgen05
    )
    assert seed is not None
    assert seed.block_sizes == [256, 256, 64]
    assert seed.config["tcgen05_ab_stages"] == 6
    assert seed.config["tcgen05_c_stages"] == 2


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _mm_three_outputs(
    a: torch.Tensor, b: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    m, k = a.shape
    n = b.shape[1]
    out0 = torch.empty((m, n), dtype=torch.bfloat16, device=a.device)
    out1 = torch.empty((m, n), dtype=torch.bfloat16, device=a.device)
    out2 = torch.empty((m, n), dtype=torch.bfloat16, device=a.device)
    for rows, cols in hl.tile((m, n)):
        acc = hl.zeros((rows, cols), dtype=torch.float32)
        for inner in hl.tile(k):
            acc = hl.dot(a[rows, inner], b[inner, cols], acc=acc)
        out0[rows, cols] = acc.to(torch.bfloat16)
        out1[rows, cols] = (acc * 2.0).to(torch.bfloat16)
        out2[rows, cols] = (acc + 1.0).to(torch.bfloat16)
    return out0, out1, out2


def test_direct_entry_seed_stays_shallow_when_the_c_rings_do_not_fit() -> None:
    """K=576 with three outputs: 192 KiB of AB plus three 16 KiB C rings
    overflow the arena, so the 64-deep seed keeps three stages."""
    bound = _mm_three_outputs._bind_isolated(
        (
            torch.empty((8192, 576), dtype=torch.bfloat16),
            torch.empty((4096, 576), dtype=torch.bfloat16).T,
        )
    )
    seed = seeds.full_tile_direct_entry_seed_config(bound.config_spec.tcgen05)
    assert seed is not None
    assert seed.block_sizes == [256, 256, 64]
    assert seed.config["tcgen05_ab_stages"] == 3


def test_direct_entry_seed_takes_three_64_deep_stages_past_the_128_deep_ring() -> None:
    """K=1024 with three outputs: the three 128-deep stages hold the deep
    ring's 192 KiB of AB, beside which three C rings overflow the arena as
    well, so the seed runs three 64-deep stages."""
    bound = _mm_three_outputs._bind_isolated(
        (
            torch.empty((8192, 1024), dtype=torch.bfloat16),
            torch.empty((4096, 1024), dtype=torch.bfloat16).T,
        )
    )
    state = bound.config_spec.tcgen05
    seed = seeds.full_tile_direct_entry_seed_config(state)
    assert seed is not None
    assert seed.block_sizes == [256, 256, 64]
    assert seed.config["tcgen05_ab_stages"] == 3
    assert seeds.full_tile_direct_entry_seed_eligible(state)


def test_direct_entry_seed_keeps_a_declared_k_block_size() -> None:
    """A K fragment pinned to 128 keeps the three-stage 128-deep seed."""
    bound = _mm_k128._bind_isolated(
        (
            torch.empty((4096, 1024), dtype=torch.bfloat16),
            torch.empty((4096, 1024), dtype=torch.bfloat16).T,
        )
    )
    seed = seeds.full_tile_direct_entry_seed_config(bound.config_spec.tcgen05)
    assert seed is not None
    # The registered K block size is block 0; the M/N tile follows.
    assert seed.block_sizes == [128, 256, 256]
    assert seed.config["tcgen05_ab_stages"] == 3


def test_default_tile_one_cta_tile_keeps_a_registered_k_block() -> None:
    """A K block size registered at 32 keeps the default inside it: the
    one-CTA 128x256x64 candidate is left out at 25216x768x3072, where it is
    the pick otherwise."""
    with patch(
        "helion._compiler.cute.tcgen05.search_plan._cuda_num_sms_or_zero",
        return_value=148,
    ):
        config = user_bound_mm._bind_isolated(
            (
                torch.empty((25216, 3072), dtype=torch.bfloat16),
                torch.empty((3072, 768), dtype=torch.bfloat16),
                32,
            )
        ).config_spec.default_config()
    # block 0 is the registered K block size
    assert config.block_sizes[0] == 32


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _k_first_mm_into(a: torch.Tensor, b: torch.Tensor, out: torch.Tensor) -> None:
    """``plain_mm_into`` with its K block size registered first: the config
    orders the block sizes [K, M, N]."""
    m, k = a.shape
    n = b.shape[1]
    block_k = hl.register_block_size(k)
    for rows, cols in hl.tile((m, n)):
        acc = hl.zeros((rows, cols), dtype=torch.float32)
        for inner in hl.tile(k, block_size=block_k):
            acc = torch.addmm(acc, a[rows, inner], b[inner, cols])
        out[rows, cols] = acc.to(out.dtype)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _residual_mm_into(
    a: torch.Tensor, b: torch.Tensor, residual: torch.Tensor, out: torch.Tensor
) -> None:
    m, k = a.shape
    n = b.shape[1]
    for rows, cols in hl.tile((m, n)):
        acc = hl.zeros((rows, cols), dtype=torch.float32)
        for inner in hl.tile(k):
            acc = torch.addmm(acc, a[rows, inner], b[inner, cols])
        out[rows, cols] = (acc + residual[rows, cols].to(torch.float32)).to(out.dtype)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _k_first_residual_mm_into(
    a: torch.Tensor, b: torch.Tensor, residual: torch.Tensor, out: torch.Tensor
) -> None:
    """``_residual_mm_into`` with its K block size registered first."""
    m, k = a.shape
    n = b.shape[1]
    block_k = hl.register_block_size(k)
    for rows, cols in hl.tile((m, n)):
        acc = hl.zeros((rows, cols), dtype=torch.float32)
        for inner in hl.tile(k, block_size=block_k):
            acc = torch.addmm(acc, a[rows, inner], b[inner, cols])
        out[rows, cols] = (acc + residual[rows, cols].to(torch.float32)).to(out.dtype)


def _seed_lists(bound: BoundKernel) -> list[list[dict[str, object]]]:
    """The kernel's tcgen05 seeds, the same seeds after the search's
    projection (``normalize(_fix_invalid=True)``), and its default."""
    spec = bound.config_spec
    raw = [dict(seed.config) for seed in spec.autotune_seed_configs()]
    projected = []
    for seed in raw:
        values = dict(seed)
        spec.normalize(values, _fix_invalid=True)
        projected.append(values)
    return [raw, projected, [dict(spec.default_config().config)]]


def _assert_k_first_seeds_permute_mnk_seeds(
    mnk_kernel: Kernel, k_first_kernel: Kernel, args: tuple[torch.Tensor, ...]
) -> tuple[BoundKernel, list[dict[str, object]]]:
    """The K-first kernel's seed lists are the [M, N, K] kernel's with each
    block size moved to its index; returns the K-first kernel and its seeds."""

    def in_k_first_order(values: dict[str, object]) -> dict[str, object]:
        bm, bn, bk = cast("list[int]", values["block_sizes"])
        return {**values, "block_sizes": [bk, bm, bn]}

    with gb300_target():
        mnk = mnk_kernel._bind_isolated(args)
        k_first = k_first_kernel._bind_isolated(args)
        expected = [
            [in_k_first_order(values) for values in seed_list]
            for seed_list in _seed_lists(mnk)
        ]
        actual = _seed_lists(k_first)
    assert facts._matmul_block_indices(k_first.config_spec.tcgen05) == (1, 2, 0)
    assert actual == expected
    return k_first, actual[0]


@pytest.mark.parametrize("extent", (4096, 5000))
def test_seeds_write_each_block_size_at_its_matmul_index(extent: int) -> None:
    """A kernel that registers its K block size first takes the [M, N, K]
    kernel's seeds, projected seeds and default with each block size at its
    index: the whole-tile families at 4096^3, the edge family at 5000^3.
    Seeds written by position as [bm, bn, bk] put a 256- or 512-deep K tile
    there, above K's 16..128 range, and made the edge family's promoted
    default [256, 256, 256]."""
    args = tuple(torch.empty((extent, extent), dtype=torch.bfloat16) for _ in range(3))
    k_first, raw = _assert_k_first_seeds_permute_mnk_seeds(
        plain_mm_into, _k_first_mm_into, args
    )
    k_block = k_first.config_spec.block_sizes[0]
    for values in raw:
        block_k = cast("list[int]", values["block_sizes"])[0]
        assert k_block.min_size <= block_k <= k_block.max_size, values


def test_aux_edge_seeds_keep_their_schedule_in_either_block_order() -> None:
    """The residual edge family at 5000^3: the C-input seeds, their CLC and
    aux-TMA twins and the narrow-N twin survive the search's projection in
    either block order, as the CLC check and the narrow-N projection read
    the tiles at the matmul's indices."""
    args = tuple(torch.empty((5000, 5000), dtype=torch.bfloat16) for _ in range(4))
    _assert_k_first_seeds_permute_mnk_seeds(
        _residual_mm_into, _k_first_residual_mm_into, args
    )


def test_tile_checks_read_a_k_first_kernels_tiles() -> None:
    """The scheduler-mailbox and large-BN checks judge a K-first config by
    its M, N and K tiles, not by its first three positions; a batched GEMM's
    CLC pair takes the staged mailbox as well, on its 2x1 cluster only."""
    with gb300_target():
        args = tuple(torch.empty((4096, 4096), dtype=torch.bfloat16) for _ in range(3))
        spec = _k_first_mm_into._bind_isolated(args).config_spec
        clc = next(
            dict(seed.config)
            for seed in spec.autotune_seed_configs()
            if seed.config.get("tcgen05_persistence_model") == "clc_persistent"
        )
        # the 256x256 CTA pair at a 128-deep K tile, K first
        assert clc["block_sizes"] == [128, 256, 256]
        clc["tcgen05_sched_stage_count"] = 2
        spec.normalize(clc)
        assert clc["tcgen05_sched_stage_count"] == 2
        # The same CLC pair on a batched GEMM, its 256-row M tile behind the
        # batch block: the staged mailbox passes on the 2x1 cluster and stays
        # refused on the 2x2 one.
        batched = (
            helion.kernel(batched_gemm, backend="cute", static_shapes=True)
            ._bind_isolated(
                tuple(
                    torch.empty((8, 2048, 2048), dtype=torch.bfloat16) for _ in range(2)
                )
            )
            .config_spec
        )
        assert batched.tcgen05.matmul_has_leading_passthrough
        pair = {
            "block_sizes": [1, 256, 256, 128],
            "pid_type": "persistent_interleaved",
            "tcgen05_cluster_m": 2,
            "tcgen05_cluster_n": 1,
            "tcgen05_strategy": "role_local_with_scheduler",
            "tcgen05_persistence_model": "clc_persistent",
            "tcgen05_warp_spec_scheduler_warps": 1,
        }
        batched.normalize({**pair, "tcgen05_sched_stage_count": 1})
        staged = {**pair, "tcgen05_sched_stage_count": 4}
        batched.normalize(staged)
        assert staged["tcgen05_sched_stage_count"] == 4
        with pytest.raises(InvalidConfig, match="tcgen05_sched_stage_count > 1"):
            batched.normalize(
                {**pair, "tcgen05_cluster_n": 2, "tcgen05_sched_stage_count": 2}
            )
        m, n, k = TCGEN05_LARGE_BN_PROOF_PROBLEM_SHAPE
        spec = _k_first_mm_into._bind_isolated(
            (
                torch.empty((m, k), dtype=torch.bfloat16),
                torch.empty((k, n), dtype=torch.bfloat16),
                torch.empty((m, n), dtype=torch.bfloat16),
            )
        ).config_spec
        proof = {
            "tcgen05_cluster_m": TCGEN05_LARGE_BN_PROOF_CLUSTER_M,
            "pid_type": TCGEN05_LARGE_BN_PROOF_PID_TYPE,
            **dict(TCGEN05_LARGE_BN_PROOF_STAGE_CONFIGS),
            TCGEN05_LARGE_BN_PROOF_CONFIG_KEY: True,
        }
        bm, bn, bk = TCGEN05_LARGE_BN_PROOF_BLOCK_SIZES
        config = {**proof, "block_sizes": [bk, bm, bn]}
        spec.normalize(config)
        assert config[TCGEN05_LARGE_BN_PROOF_CONFIG_KEY] is True
        with pytest.raises(
            InvalidConfig, match=f"{TCGEN05_LARGE_BN_PROOF_CONFIG_KEY}=True requires"
        ):
            spec.normalize({**proof, "block_sizes": [bm, bn, bk]})


def test_default_tile_promotion_survives_ffi_normalization() -> None:
    """A one-CTA pick over an FFI-eligible shape keeps its tile: the promoted
    values turn the FFI controls off instead of relying on the winning seed.
    On 147 SMs the 147 FFI pair tiles take three waves of 73 pairs, where the
    294 one-CTA tiles take two; on 148 the pair would stay."""
    config = _default_with_sms((5376, 1792, 4096), 147)
    assert config.block_sizes == [128, 256, 64]
    assert not config.config.get("tcgen05_tvm_ffi_launch")


def test_default_tile_gives_small_grids_the_pair_that_fills_one_wave() -> None:
    """Fewer 128x128 tiles than SMs: the default is the paired-pipeline seeds'
    128-row pair with the fewest waves, then the most CTAs (1024x1024x4096:
    64 128x128 pairs, 128 CTAs in one wave; 128x64 pairs would need two)."""
    bound = _plain_bind(1024, 1024, 4096)
    with bound.env:
        config = CuteTcgen05DefaultTileHeuristic._pick(
            bound.env, bound.host_function.device_ir
        )
    assert config is not None
    assert config.block_sizes == [128, 128, 64]
    assert config.config["tcgen05_cluster_m"] == 2


def test_plain_pair_prices_the_narrow_store_subtile() -> None:
    """A plain 16-bit 256x256 pair stores through (128, 32) C subtiles, so a
    six-deep 64-wide AB ring keeps a four-deep C ring (192 + 32 KiB).  Pricing
    the C ring at CuTe's with-source (128, 64) subtile capped the ring at five
    stages and rejected the config."""
    bound = _plain_bind(16384, 768, 768)
    values = {
        "block_sizes": [256, 256, 64],
        "pid_type": "persistent_blocked",
        "tcgen05_cta_group": "two",
        "tcgen05_cluster_m": 2,
        "tcgen05_cluster_n": 1,
        "tcgen05_ab_stages": 6,
        "tcgen05_c_stages": 4,
        "tcgen05_tvm_ffi_launch": False,
    }
    state = bound.config_spec._cute_tcgen05_config
    assert smem._paired_pipeline_stage_limit(state, values) == 6
    # Each epilogue warp group owns its own ring: two groups of four (128, 32)
    # stages take 64 KiB, which leaves room for five AB stages, not six.
    assert (
        smem._paired_pipeline_stage_limit(
            state, values | {"tcgen05_epi_warp_groups": 2}
        )
        == 5
    )
    # A K tail leaves the static-full-tile rule: codegen keeps the with-source
    # (128, 64) subtile, so four C stages again cap the AB ring at five.
    k_tail = _plain_bind(16384, 768, 800).config_spec._cute_tcgen05_config
    assert smem._paired_pipeline_stage_limit(k_tail, values) == 5
    config = helion.Config(**values)
    bound.config_spec.normalize(config)
    assert config["tcgen05_ab_stages"] == 6
    assert config["tcgen05_c_stages"] == 4
    source = bound.to_code(config)
    assert "PipelineTmaStore.create(num_stages=4" in source
    assert "(cute.make_layout(128), cute.make_layout(32))" in source


def test_one_wave_pair_count_needs_a_ragged_plain_gemm() -> None:
    """The one-wave gate counts a 16-bit GEMM's work in 128x64 pair tiles
    only where the family runs those pairs: a plain epilogue over an M that
    whole 128-row tiles do not cover. 1500x384x384 (36 tiles of 256x64, 72
    pairs of 128x64) opens the family; a bias row (an auxiliary operand
    keeps the 256-row tiles) and a whole-tile M (1536 rows: the
    paired-pipeline search runs the 128-row pairs) keep the 256-row count,
    under the quarter wave."""

    def constraints(m: int, *, bias: bool = False):
        a = torch.empty((m, 384), dtype=torch.bfloat16)
        b = torch.empty((384, 384), dtype=torch.bfloat16).T
        out = torch.empty((m, 384), dtype=torch.bfloat16)
        bound = (
            bias_mm_into._bind_isolated(
                (a, b, torch.empty(384, dtype=torch.bfloat16), out)
            )
            if bias
            else plain_mm_into._bind_isolated((a, b, out))
        )
        return bound.config_spec._cute_tcgen05_config.cluster_m2_search_constraints

    with patch(
        "helion._compiler.cute.tcgen05.search_plan._cuda_num_sms_or_zero",
        return_value=148,
    ):
        plain = constraints(1500)
        assert plain is not None and plain.one_wave_only
        assert constraints(1536) is None
        assert constraints(1500, bias=True) is None


def test_a_tall_product_over_one_128_wide_n_tile_seeds_the_split_n_cluster() -> None:
    """A tall bf16 product whose N is one 128-wide tile (401408 x 128, 41
    waves of 256x64 pair tiles) seeds the 2x2 cluster of 256x64 pairs that
    splits N between its two pairs with four C stages beside the deepest A/B
    ring that fits (nine), next to the two-C-stage twin; N over more 64-wide
    tiles (384, 512) and a short walk (32768 x 128: 3.4 waves) keep only the
    twin (``repair.split_n_cluster_c_stages``)."""

    def split_seeds(m: int, n: int, k: int) -> list[tuple[int, int]]:
        with gb300_target(), forbid_cuda_work(), patch_target_facts(num_sm=152):
            bound = plain_mm_into._bind_isolated(bf16_mm_args(m, n, k))
            state = bound.config_spec._cute_tcgen05_config
            return [
                (seed.config["tcgen05_ab_stages"], seed.config["tcgen05_c_stages"])
                for seed in seeds.autotune_seed_configs(state)
                if seed.config.get("tcgen05_cluster_n") == 2
                and seed.config["block_sizes"] == [256, 64, 64]
                and not seed.config.get("l2_groupings")
            ]

    assert split_seeds(401408, 128, 128) == [(10, 2), (9, 4)]
    for m, n, k in ((401408, 384, 128), (401408, 512, 128), (32768, 128, 128)):
        assert split_seeds(m, n, k) == [(10, 2)], (m, n, k)


def test_k_tail_runs_persistent_over_narrower_whole_n_tiles() -> None:
    """A 16-bit K tail (K = 56: one 32-deep k-block and a partial one) over an
    N of 384, three whole 128-wide tiles but one and a half 256-wide ones:
    the search admits the persistent one-CTA K-tail kernel over the 128-wide
    tiles and narrows its wider persistent samples to them, which then keep
    TMA; an N whose widest whole power-of-two tile is narrower (320: 64)
    keeps ``k_tail_persistent_n = None``, and an N of whole 256-wide tiles
    (512) is admitted as before, without narrowing. A plain product's program
    clips the last tile of N too; with a bias, the search flattens the 1-CTA
    K-tail persistent samples of an N of 320 (while single-K-tile 2-CTA admits
    ``[256, 64, 64]`` at K = 56), and stays flat-only at multi-K-block tails
    such as K = 88."""

    def bind(n: int, k: int = 56, *, bias: bool = False) -> BoundKernel:
        a, b, out = bf16_mm_args(16384, n, k, rhs_k_major=False)
        with gb300_target(), patch_target_facts(num_sm=152):
            if bias:
                return bias_mm_into._bind_isolated(
                    (a, b, torch.empty(n, dtype=b.dtype), out)
                )
            return plain_mm_into._bind_isolated((a, b, out))

    bound = bind(384)
    spec = bound.config_spec
    assert {"persistent_blocked", "persistent_interleaved"} <= set(
        spec.allowed_pid_types
    )
    assert spec._cute_tcgen05_config.k_tail_persistent_n == 128
    config = helion.Config(
        **{
            **spec.default_config().config,
            "block_sizes": [128, 256, 32],
            "pid_type": "persistent_interleaved",
            "tcgen05_persistence_model": "static_persistent",
            "tcgen05_ab_stages": 3,
            "tcgen05_cluster_m": 1,
            "tcgen05_cluster_n": 1,
            "tcgen05_cta_group": "auto",
        }
    )
    with bound.env:
        generation = ConfigGeneration(spec)
        _flat, canonical = generation.canonicalize_flat(generation.flatten(config))
    assert canonical.config["pid_type"] == "persistent_interleaved"
    assert canonical.block_sizes == [128, 128, 32]
    with gb300_target(), patch_target_facts(num_sm=152):
        code = bound.to_code(canonical)
    assert "tma_atom_a" in code
    assert "_helion_tcgen05_persistent_total_tiles" not in code

    # At K = 56 (< 64), N = 320 (5 * 64) keeps k_tail_persistent_n = None: the
    # plain product clips its last tile, and beside a bias the ragged 1-CTA
    # K-tail persistent samples go flat, so that they never hit the host guard.
    for bias, pid_type in ((False, "persistent_interleaved"), (True, "flat")):
        bound_n320 = bind(320, bias=bias)
        n320_k56 = bound_n320.config_spec
        assert n320_k56._cute_tcgen05_config.k_tail_persistent_n is None
        one_cta_k56 = helion.Config(
            **{
                **n320_k56.default_config().config,
                "block_sizes": [128, 128, 32],
                "pid_type": "persistent_interleaved",
                "tcgen05_persistence_model": "static_persistent",
                "tcgen05_cluster_m": 1,
            }
        )
        with bound_n320.env:
            gen320 = ConfigGeneration(n320_k56)
            _, canon320 = gen320.canonicalize_flat(gen320.flatten(one_cta_k56))
        assert canon320.config["pid_type"] == pid_type
        with gb300_target(), patch_target_facts(num_sm=152):
            code = bound_n320.to_code(canon320)
        assert "_helion_tcgen05_persistent_total_tiles" not in code
    flat_only = bind(320, 88, bias=True).config_spec
    assert "persistent_interleaved" not in flat_only.allowed_pid_types
    assert flat_only._cute_tcgen05_config.k_tail_persistent_n is None
    whole = bind(512).config_spec
    assert "persistent_interleaved" in whole.allowed_pid_types
    assert whole._cute_tcgen05_config.k_tail_persistent_n is None
    # A registered N block size that leaves the 128-wide tile out keeps its
    # 256 columns, whose last tile the persistent program clips.
    with gb300_target(), patch_target_facts(num_sm=152):
        registered = _registered_n_mm_into._bind_isolated(
            bf16_mm_args(16384, 384, 56, rhs_k_major=False)
        ).config_spec
    assert "persistent_interleaved" in registered.allowed_pid_types
    assert registered._cute_tcgen05_config.k_tail_persistent_n is None


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _registered_n_mm_into(a: torch.Tensor, b: torch.Tensor, out: torch.Tensor) -> None:
    m, k = a.shape
    n = b.shape[1]
    block_n = hl.register_block_size(256, 256)
    for rows, cols in hl.tile((m, n), block_size=[None, block_n]):
        acc = hl.zeros((rows, cols), dtype=torch.float32)
        for inner in hl.tile(k):
            acc = torch.addmm(acc, a[rows, inner], b[inner, cols])
        out[rows, cols] = acc.to(out.dtype)
