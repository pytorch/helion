"""CPU tests of the matmul lead seeds (``ConfigSpec.autotuner_lead_seeds``)."""

from __future__ import annotations

import functools
import re
from typing import TYPE_CHECKING

import pytest
import torch

import helion
from helion._compiler.autotuner_heuristics import compiler_seed_specialization_facts
from helion._compiler.cute.autotune.heuristics.cute_materialized_operand import (
    CuteMaterializedOperandHeuristic,
)
from helion._compiler.cute.autotune.heuristics.cute_matmul_lead_seeds import (
    mark_matmul_lead_seeds,
)
from helion._compiler.cute.autotune.heuristics.cute_simt_mma import CuteSimtMmaHeuristic
from helion._compiler.cute.split_k_workspace_config import ATOMIC_EPILOGUE_KEY
from helion._compiler.cute.split_k_workspace_config import REDUCER_SPREAD_KEY
from helion._compiler.cute.split_k_workspace_config import WORKSPACE_KEY
from helion._compiler.cute.state import cute_env_state
from helion._testing import default_cute_mma_support
from helion._testing import import_example
from helion._testing import patch_target_facts
from helion._testing.cute_codegen import bind_full_slice_matmul
from helion.autotuner import PowerOfTwoFragment
import helion.language as hl

if TYPE_CHECKING:
    from typing import Any

    from helion.runtime.kernel import BoundKernel

matmul = import_example("matmul").matmul
matmul_bf16_int4 = import_example("int4_gemm").matmul_bf16_int4
matmul_split_k = import_example("matmul_split_k").matmul_split_k
moe_matmul_ogs = import_example("moe_matmul_ogs").moe_matmul_ogs
split_k_matmul = import_example("split_k_barrier").split_k_matmul
squeeze_and_excitation_net_bwd_dc = import_example(
    "squeeze_and_excitation_net"
).squeeze_and_excitation_net_bwd_dc

# The B200 model with a CUDA device, which the native GEMM's promoted default
# needs, and the full opt-in SMEM as the AB budget.
pytestmark = [
    pytest.mark.cpu_only,
    pytest.mark.cpu_render(
        mma_support=default_cute_mma_support(),
        smem_budget_bytes=232448,
        fake_device_sm_count=148,
    ),
]

# The exact fp32 GEMM's ladder of tiles, and its lead, are those of a device
# that does one multiply-add an instruction: from sm_100 on the packed layout
# has seeds of its own (``test_cute_simt_gemm_packed.py``).
one_multiply_add = pytest.mark.cpu_render(
    mma_support=default_cute_mma_support(),
    smem_budget_bytes=232448,
    fake_device_sm_count=148,
    capability=(9, 0),
)

PDL = "tcgen05_materialized_pdl"
# What the producer's vector layout writes into a native seed.
PRODUCER_KEYS = frozenset(
    {
        "block_sizes",
        "num_threads",
        "cute_vector_widths",
        "cute_lane_layouts",
        "cute_pointwise_pid_type",
        PDL,
    }
)


@functools.cache
def _packed_gemm(materialize: bool, m: int = 512) -> BoundKernel[Any]:
    """bf16 x packed int4, m x 2m x m: with the operand materialized in a
    launch of its own, or as one collective-matmul kernel."""
    kernel = helion.kernel(
        backend="cute",
        static_shapes=False,
        autotune_effort="none",
        cute_materialize_transformed_operands=materialize,
    )(matmul_bf16_int4.fn)
    return kernel._bind_isolated(
        (
            torch.empty((m, 2 * m), dtype=torch.bfloat16),
            torch.empty((m, m), dtype=torch.int8),
        )
    )


def _routed_variant(
    a: torch.Tensor,
    w: torch.Tensor,
    counts: torch.Tensor,
    offsets: torch.Tensor,
    order: torch.Tensor,
    max_rows: int,
    variant: hl.constexpr,
) -> torch.Tensor:
    """``moe_matmul_ogs`` ("plain"), or with one thing about its result
    changed: the accumulator starts from one ("seeded"), a bias is added to
    it ("epilogue"), the store's mask reads it ("masked"), or each row is
    stored where the routing table lists it and not where it was gathered
    from ("other_rows")."""
    rows, k = a.shape
    groups, _, n = w.shape
    out = torch.zeros(rows, n, dtype=a.dtype, device=a.device)
    for group in hl.grid(groups):
        start = offsets[group]
        count = counts[group]
        if count != 0:
            for tile_m, tile_n in hl.tile([max_rows, n]):
                valid = tile_m.index < count
                listed = (start + torch.where(valid, tile_m.index, 0)).squeeze(0)
                source = order[listed]
                if variant == "seeded":
                    acc = hl.full([tile_m, tile_n], 1.0, dtype=torch.float32)
                else:
                    acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
                for tile_k in hl.tile(k):
                    acc = torch.addmm(acc, a[source, tile_k], w[group, tile_k, tile_n])
                block_m, block_n = acc.size()
                mask = valid.view(block_m, 1).expand(block_m, block_n)
                if variant == "epilogue":
                    acc = acc + 1
                if variant == "masked":
                    mask = mask & (acc > 0)
                if variant == "other_rows":
                    source = listed
                hl.store(out, [source, tile_n], acc.to(out.dtype), extra_mask=mask)
    return out


@functools.cache
def _routed_matmul(n: int = 512, variant: str | None = None) -> BoundKernel[Any]:
    """Rows of A gathered through a routing table, B indexed by group: the
    example, or that ``variant`` of it."""
    rows, k, groups = 1024, 512, 8
    dtype = torch.float16
    kernel = helion.kernel(backend="cute", static_shapes=False, autotune_effort="none")(
        moe_matmul_ogs.fn if variant is None else _routed_variant
    )
    return kernel._bind_isolated(
        (
            torch.empty((rows, k), dtype=dtype),
            torch.empty((groups, k, n), dtype=dtype),
            torch.empty(groups, dtype=torch.int32),
            torch.empty(groups + 1, dtype=torch.int32),
            torch.empty(rows, dtype=torch.int32),
            rows // groups + 32,
            *(() if variant is None else (variant,)),
        )
    )


@functools.cache
def _split_k(
    m: int, dtype: torch.dtype = torch.float16, **settings: object
) -> BoundKernel[Any]:
    """An m x 4096 x 64 matmul that splits K by its own tunable and adds each
    split's partial tile into the output, which keeps its dtype (an fp16
    output promoted to fp32 takes no atomic epilogue)."""
    kernel = helion.kernel(
        backend="cute",
        static_shapes=True,
        autotune_effort="none",
        cute_promote_half_atomic_outputs=False,
        **settings,
    )(matmul_split_k.fn)
    return kernel._bind_isolated(
        (torch.empty((m, 4096), dtype=dtype), torch.empty((4096, 64), dtype=dtype))
    )


@functools.cache
def _split_k_barrier(m: int, k: int, n: int) -> BoundKernel[Any]:
    """The exact fp32 split-K matmul whose partials go to a workspace that a
    phase behind a barrier reduces."""
    kernel = helion.kernel(
        backend="cute",
        static_shapes=True,
        autotune_effort="none",
        dot_precision="ieee",
    )(split_k_matmul.fn)
    return kernel._bind_isolated((torch.empty((m, k)), torch.empty((k, n))))


def _split_k_4096(
    a: torch.Tensor, b: torch.Tensor, variant: hl.constexpr
) -> torch.Tensor:
    """``split_k_matmul`` of a K of 4096, a literal, so that the split is
    known under dynamic M and N ("workspace"), or with one thing about its
    partials changed.  "copied": the phase behind the barrier scales every
    split's partial into a second tensor, takes the first split's as the
    output and reduces nothing.  "broadcast": that phase sums the first
    split's partial (a slice of one) with the second tensor over the
    splits.  "atomic": each partial is added into one tile of M x N, which
    that phase scales.  "counted": as "atomic", and that phase adds the sum
    over the splits of the second tensor, which the producer fills with
    ones."""
    m = a.shape[0]
    n = b.shape[1]
    split_k = hl.register_tunable("split_k", PowerOfTwoFragment(16, 512, 64))
    block_k = helion.next_power_of_2(helion.cdiv(4096, split_k))
    stored = variant != "atomic" and variant != "counted"
    if stored:
        tmp = torch.zeros((m, n, split_k), device=a.device, dtype=a.dtype)
    else:
        tmp = torch.zeros((m, n), device=a.device, dtype=a.dtype)
    counts = torch.zeros((m, n, split_k), device=a.device, dtype=a.dtype)
    out = torch.empty((m, n), device=a.device, dtype=a.dtype)
    for tile_m, tile_n, tile_k_outer in hl.tile(
        [m, n, 4096], block_size=[None, None, block_k]
    ):
        acc = hl.zeros([tile_m, tile_n], device=a.device, dtype=a.dtype)
        for tile_k_inner in hl.tile(tile_k_outer.begin, tile_k_outer.end):
            acc = torch.addmm(acc, a[tile_m, tile_k_inner], b[tile_k_inner, tile_n])
        if stored:
            tmp[tile_m, tile_n, tile_k_outer.id] = acc
        else:
            hl.atomic_add(tmp, [tile_m, tile_n], acc)
        if variant == "counted":
            counts[tile_m, tile_n, tile_k_outer.id] = hl.full(
                [tile_m, tile_n], 1.0, dtype=a.dtype, device=a.device
            )
    hl.barrier()
    for tile_m, tile_n in hl.tile([m, n]):
        if variant == "workspace":
            out[tile_m, tile_n] = torch.sum(tmp[tile_m, tile_n, :], dim=-1)
        elif variant == "copied":
            counts[tile_m, tile_n, :] = tmp[tile_m, tile_n, :] * 2
            out[tile_m, tile_n] = tmp[tile_m, tile_n, 0]
        elif variant == "broadcast":
            out[tile_m, tile_n] = torch.sum(
                tmp[tile_m, tile_n, 0:1] + counts[tile_m, tile_n, :], dim=-1
            )
        elif variant == "counted":
            out[tile_m, tile_n] = tmp[tile_m, tile_n] + torch.sum(
                counts[tile_m, tile_n, :], dim=-1
            )
        else:
            out[tile_m, tile_n] = tmp[tile_m, tile_n] * 2
    return out


def _reduce_then_split_k_4096(
    a: torch.Tensor, b: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """The two phases of ``_split_k_4096`` the other way round: the
    workspace is reduced, still zero, ahead of the barrier, and the GEMM's
    partials go into it behind it.  A third phase, behind the GEMM, scales
    the output on the tiles of the first: the two have one pair of block
    sizes."""
    m = a.shape[0]
    n = b.shape[1]
    split_k = hl.register_tunable("split_k", PowerOfTwoFragment(16, 512, 64))
    block_k = helion.next_power_of_2(helion.cdiv(4096, split_k))
    block_m = hl.register_block_size(m)
    block_n = hl.register_block_size(n)
    tmp = torch.zeros((m, n, split_k), device=a.device, dtype=a.dtype)
    out = torch.empty((m, n), device=a.device, dtype=a.dtype)
    for tile_m, tile_n in hl.tile([m, n], block_size=[block_m, block_n]):
        out[tile_m, tile_n] = torch.sum(tmp[tile_m, tile_n, :], dim=-1)
    hl.barrier()
    for tile_m, tile_n, tile_k_outer in hl.tile(
        [m, n, 4096], block_size=[None, None, block_k]
    ):
        acc = hl.zeros([tile_m, tile_n], device=a.device, dtype=a.dtype)
        for tile_k_inner in hl.tile(tile_k_outer.begin, tile_k_outer.end):
            acc = torch.addmm(acc, a[tile_m, tile_k_inner], b[tile_k_inner, tile_n])
        tmp[tile_m, tile_n, tile_k_outer.id] = acc
    hl.barrier()
    for tile_m, tile_n in hl.tile([m, n], block_size=[block_m, block_n]):
        out[tile_m, tile_n] = out[tile_m, tile_n] * 2
    return out, tmp


def _gathered(bound: BoundKernel[Any]) -> list[helion.Config]:
    return [
        seed
        for seed in bound.config_spec.compiler_seed_configs
        if seed.config.get("cute_collective_compute") == "tma_gather"
    ]


def _search_positions(bound: BoundKernel[Any]) -> list[int | None]:
    """Where the search finds each lead seed among the compiler seeds it
    times (it looks them up as transferred flat configs)."""
    spec = bound.config_spec
    with bound.env:
        generation = spec.create_config_generation()
        flats = [flat for flat, _config in generation.seed_flat_config_pairs()]
        positions: list[int | None] = []
        for lead in spec.autotuner_lead_seeds:
            pair = generation.transfer_seed(lead)
            positions.append(
                flats.index(pair[0]) if pair is not None and pair[0] in flats else None
            )
    return positions


def test_materialized_operand_leads_are_the_promoted_defaults_producer_twins() -> None:
    bound = _packed_gemm(True)
    spec = bound.config_spec
    promoted = spec.compiler_default_config
    assert promoted is not None
    seeds = spec.compiler_seed_configs
    flat, inherited = spec.autotuner_lead_seeds
    for lead in (flat, inherited):
        # A seed of the list that differs from the promoted default in the
        # producer launch alone: the GEMM's tiles and schedule are its own.
        assert lead in seeds
        assert {
            key: value for key, value in lead.config.items() if key not in PRODUCER_KEYS
        } == {
            key: value
            for key, value in promoted.config.items()
            if key not in PRODUCER_KEYS
        }
        assert lead.block_sizes[2:] == promoted.block_sizes[2:]
        assert lead.block_sizes[:2] != promoted.block_sizes[:2]
        assert lead.config[PDL] is True
    assert flat.config["cute_pointwise_pid_type"] == "flat"
    assert "cute_pointwise_pid_type" not in inherited.config
    # The untuned config and the list are as they were: the leads are named,
    # not moved, and the promoted default is neither of them.
    assert promoted in seeds
    assert seeds.index(promoted) > seeds.index(inherited) > seeds.index(flat)
    assert spec.default_config().block_sizes == promoted.block_sizes
    assert None not in _search_positions(bound)


def test_no_lead_without_a_materialized_or_gathered_operand() -> None:
    # The same GEMM as one kernel: collective-matmul seeds, no producer
    # launch to pair with a promoted default and no gathered operand.
    spec = _packed_gemm(False).config_spec
    assert "cute_collective_matmul" in spec.autotuner_heuristics
    assert "cute_materialized_operand" not in spec.autotuner_heuristics
    assert spec.autotuner_lead_seeds == []


def test_no_lead_for_a_barrier_chains_pointwise_phase() -> None:
    # One native GEMM behind a barrier, its other operand's phase pointwise:
    # the heuristic fires, promotes a default and emits that default on the
    # producer's layout, but no fission plan materializes the operand, and
    # only that structure was measured.
    generator = torch.Generator().manual_seed(31)
    grad_out, x, b, c, d = (
        torch.randn(shape, generator=generator, dtype=torch.float16)
        for shape in ((256, 256), (256, 256), (64, 256), (256, 64), (256, 256))
    )
    bound = bind_full_slice_matmul(
        squeeze_and_excitation_net_bwd_dc.fn, (grad_out, x, b, c, d)
    )
    spec = bound.config_spec
    host = bound.host_function
    promoted = spec.compiler_default_config
    assert host is not None and promoted is not None
    assert "cute_materialized_operand" in spec.autotuner_heuristics
    assert cute_env_state(bound.env).fission_plan is None
    with bound.env, host:
        twins = CuteMaterializedOperandHeuristic._with_producer_layout(
            bound.env, host.device_ir, [promoted]
        )
    assert any(twin in spec.compiler_seed_configs for twin in twins)
    assert spec.autotuner_lead_seeds == []


def test_no_lead_without_a_promoted_default() -> None:
    # 2048x4096x2048: the producer-layout seeds are there, but the kernel
    # runs untuned on no seed of the list, so no seed is its twin.
    spec = _packed_gemm(True, 2048).config_spec
    assert "cute_materialized_operand" in spec.autotuner_heuristics
    assert any(seed.config.get(PDL) for seed in spec.compiler_seed_configs)
    assert spec.compiler_default_config is None
    assert spec.autotuner_lead_seeds == []


def test_gathered_matmul_leads_are_its_deepest_ring_and_its_widest_tile() -> None:
    bound = _routed_matmul()
    spec = bound.config_spec
    gathered = _gathered(bound)
    assert len(gathered) == 7
    leads = spec.autotuner_lead_seeds
    assert [
        (lead.config["cute_gathered_mma_n"], lead.config["cute_gathered_mma_stages"])
        for lead in leads
    ] == [(256, 4), (512, 2)]
    assert all(lead in gathered for lead in leads)
    # Nothing is promoted (the gathered pipeline is admitted on the generated
    # code), so the search takes the leads first.
    assert spec.compiler_default_config is None
    assert None not in _search_positions(bound)
    # A lead is a config the backend takes: the first one renders the
    # pipeline.
    assert "gathered_mma_tma" in bound.to_code(
        helion.Config.from_dict(dict(leads[0].config))
    )


@pytest.mark.parametrize(
    "variant", ["plain", "epilogue", "seeded", "other_rows", "masked"]
)
def test_gathered_leads_need_the_result_the_proof_admits(variant: str) -> None:
    # The operands pass the proof's facts, so the seven gathered seeds are
    # there in every variant.  The proof on the generated code admits the
    # plain kernel alone: in the others a lead would be the search's first
    # trial and a refused one, for what the kernel stores.  (Operands that
    # fail the facts get no gathered seed and no lead:
    # test_gathered_seeds_need_operands_the_proof_admits.)
    bound = _routed_matmul(variant=variant)
    gathered = _gathered(bound)
    assert len(gathered) == 7
    [deepest] = [
        seed
        for seed in gathered
        if seed.config["cute_gathered_mma_n"] == 256
        and seed.config["cute_gathered_mma_stages"] == 4
    ]
    leads = bound.config_spec.autotuner_lead_seeds
    if variant == "plain":
        assert leads[0] == deepest
        assert "gathered_mma_tma" in bound.to_code(
            helion.Config.from_dict(dict(deepest.config))
        )
    else:
        assert leads == []
        with pytest.raises(
            helion.exc.BackendUnsupported, match="unproved gathered MMA"
        ):
            bound.to_code(helion.Config.from_dict(dict(deepest.config)))


@pytest.mark.parametrize(
    ("n", "expected"),
    [(256, [(256, 4)]), (64, [])],
    ids=["n256", "n64"],
)
def test_gathered_leads_are_no_wider_than_the_output(
    n: int, expected: list[tuple[int, int]]
) -> None:
    # The seven gathered seeds are the same at every N and the pipeline
    # masks a tile wider than the output, but only tiles within N were
    # measured: the deepest ring on the widest of those, or no lead.
    bound = _routed_matmul(n)
    assert len(_gathered(bound)) == 7
    assert [
        (lead.config["cute_gathered_mma_n"], lead.config["cute_gathered_mma_stages"])
        for lead in bound.config_spec.autotuner_lead_seeds
    ] == expected


def test_split_k_workspace_leads_are_its_first_schedule_without_and_with_reducer() -> (
    None
):
    bound = _split_k(128)
    spec = bound.config_spec
    seeds = spec.compiler_seed_configs
    twin, first = spec.autotuner_lead_seeds
    # The seed the heuristic ranks first heads the list, and its twin whose
    # producer reduces into the output follows it: the leads are named in the
    # other order, not moved.
    assert first == seeds[0] and twin == seeds[1]
    assert first.config[WORKSPACE_KEY] is True
    assert ATOMIC_EPILOGUE_KEY not in first.config
    # The first seed pads its reducer's CTAs; the twin has no reducer launch
    # and so none of its knobs.
    assert first.config[REDUCER_SPREAD_KEY] is True
    assert twin.config == {
        key: value for key, value in first.config.items() if key != REDUCER_SPREAD_KEY
    } | {ATOMIC_EPILOGUE_KEY: True}
    # Nothing is promoted, so the search starts at the twin.
    assert spec.compiler_default_config is None
    assert _search_positions(bound) == [1, 0]
    # The twin is the schedule without the partials and their reducer: its
    # producer adds into the output.
    partials = "_helion_split_k_partials"
    code = bound.to_code(helion.Config.from_dict(dict(first.config)))
    assert partials in code and "'epilogue': 'reducer'" in code
    code = bound.to_code(helion.Config.from_dict(dict(twin.config)))
    assert partials not in code and "'epilogue': 'atomic'" in code


def test_a_list_of_two_lead_families_names_the_first_two_leads(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # No kernel bound here has a list of two of the families, so one is
    # made: a routed matmul's list with a split-K workspace seed and its
    # reducer-free twin put in.  (Gathered seeds put into a split-K matmul's
    # list make none: the gathered leads are named from the kernel's graphs,
    # and that kernel gathers no rows.)
    def marked(
        bound: BoundKernel[Any],
    ) -> tuple[list[helion.Config], helion.Config, list[helion.Config]]:
        spec = bound.config_spec
        host = bound.host_function
        assert host is not None
        seeds = spec.compiler_seed_configs
        gathered = list(spec.autotuner_lead_seeds)
        first = helion.Config.from_dict({**seeds[0].config, WORKSPACE_KEY: True})
        twin = helion.Config.from_dict({**first.config, ATOMIC_EPILOGUE_KEY: True})
        monkeypatch.setattr(spec, "autotuner_lead_seeds", [])
        with bound.env, host:
            mark_matmul_lead_seeds(bound.env, host.device_ir, [*seeds, first, twin])
        return gathered, twin, spec.autotuner_lead_seeds

    # Two gathered leads: they are the two, and the workspace pair is not
    # named.
    gathered, _twin, leads = marked(_routed_matmul())
    assert len(gathered) == 2
    assert leads == gathered
    # One gathered lead (an output of one tile width): the workspace list's
    # first lead, the twin, is named beside it.
    gathered, twin, leads = marked(_routed_matmul(256))
    assert len(gathered) == 1
    assert leads == [*gathered, twin]


def test_no_split_k_workspace_lead_without_the_reducer_free_twin() -> None:
    # A plain store: the workspace seeds are there (the schedule partitions K
    # through its own knob), but no producer may reduce into an output that
    # the kernel stores.
    kernel = helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")(
        matmul.fn
    )
    operand = torch.empty((1024, 1024), dtype=torch.bfloat16)
    spec = kernel._bind_isolated((operand, operand)).config_spec
    assert "cute_split_k_workspace" in spec.autotuner_heuristics
    seeds = spec.compiler_seed_configs
    assert any(seed.config.get(WORKSPACE_KEY) for seed in seeds)
    assert not any(seed.config.get(ATOMIC_EPILOGUE_KEY) for seed in seeds)
    assert spec.autotuner_lead_seeds == []
    # No workspace schedule at all (no tile of the schedule divides 64 rows).
    spec = _split_k(64).config_spec
    assert "cute_split_k_workspace" not in spec.autotuner_heuristics
    assert spec.autotuner_lead_seeds == []


@one_multiply_add
@pytest.mark.parametrize(
    ("shape", "tiles", "threads"),
    [
        # Four warps: the ladder has 8x16 threads for the 64x64 tile.
        ((128, 4096, 128), [64, 64, 16, 8, 16], [8, 16]),
        # The 32x32 tile has two warps (8x8) or eight: the eight.
        ((64, 8192, 64), [32, 32, 16, 4, 8], [16, 16]),
    ],
    ids=["128x4096x128", "64x8192x64"],
)
def test_simt_gemm_lead_is_the_half_tile_on_one_wave_with_the_reducer_sized(
    shape: tuple[int, int, int], tiles: list[int], threads: list[int]
) -> None:
    bound = _split_k_barrier(*shape)
    spec = bound.config_spec
    seeds = spec.compiler_seed_configs
    (lead,) = spec.autotuner_lead_seeds
    # Two tiles along M and along N, the 16-wide K step, blocked reads, and
    # 4 x 32 = 128 CTAs for 148 SMs.
    assert lead.block_sizes == tiles
    assert lead.num_threads[:2] == threads
    assert lead.config["split_k"] == 32
    assert lead.config["cute_simt_mma_layout"] == "blocked"
    assert lead.config["pid_type"] == "flat"
    # It is the last seed: the list before it is the heuristic's, with the
    # lead's own geometry on the reducer tiles every other seed has.
    assert lead == seeds[-1]
    assert all(seed.block_sizes[3:] == [16, 16] for seed in seeds[:-1])
    assert (
        helion.Config.from_dict({**lead.config, "block_sizes": [*tiles[:3], 16, 16]})
        in seeds[:-1]
    )
    assert spec.compiler_default_config is None
    assert _search_positions(bound) == [len(seeds) - 1]
    # The reducer launches a wave of CTAs: 128 of them on both outputs.
    code = bound.to_code(helion.Config.from_dict(dict(lead.config)))
    assert "cute.math.fma(" in code
    assert re.findall(r"region_1, \((\d+),\)", code) == ["128"]


@one_multiply_add
def test_simt_gemm_lead_takes_the_fewest_threads_of_four_warps_or_more() -> None:
    # 256x4096x256: the ladder has the half tile, its widest, on 16x16 and on
    # 16x32 threads.  Neither layout is four warps, and the lead takes the
    # one of fewer threads.
    bound = _split_k_barrier(256, 4096, 256)
    spec = bound.config_spec
    seeds = spec.compiler_seed_configs
    (lead,) = spec.autotuner_lead_seeds
    assert lead.block_sizes == [128, 128, 16, 16, 16]
    assert lead.num_threads[:2] == [16, 16]
    assert lead.config["split_k"] == 32
    assert any(
        seed.block_sizes[:2] == [128, 128] and seed.num_threads[:2] == [16, 32]
        for seed in seeds
    )
    # The reducer's 16x16 tiles launch 256 CTAs as they are: the lead is a
    # seed the list has, and nothing is appended.
    assert all(seed.block_sizes[3:] == [16, 16] for seed in seeds)
    assert _search_positions(bound) == [seeds.index(lead)]


@one_multiply_add
def test_no_simt_gemm_lead_outside_a_split_k_workspace_with_two_tiles() -> None:
    # No ladder tile is half the output along M and along N: 16x4096x16 is
    # narrower than two of the smallest tile, 512x4096x512 takes four of the
    # widest a side (and would exceed a wave on the tunable's smallest
    # split), and 128x4096x64 has no tile of 64x32.
    for shape in ((16, 4096, 16), (512, 4096, 512), (128, 4096, 64)):
        spec = _split_k_barrier(*shape).config_spec
        seeds = spec.compiler_seed_configs
        assert any(seed.config.get("cute_simt_mma") for seed in seeds)
        assert spec.autotuner_lead_seeds == []
        # Nothing sizes the reducer's tiles, so nothing was appended.
        assert all(seed.block_sizes[3:] == [16, 16] for seed in seeds)
    # The same split through the kernel's tunable, the partials added into
    # the output: no workspace and no phase behind a barrier.  The 64x64
    # output has the half tile on a one-wave split (4 x 32 CTAs), so those
    # two are all that this kernel lacks.
    bound = _split_k(64, torch.float32, dot_precision="ieee")
    spec = bound.config_spec
    seeds = spec.compiler_seed_configs
    assert not bound.env.has_barrier
    assert all(seed.config.get("cute_simt_mma") for seed in seeds)
    assert any(
        seed.block_sizes[:2] == [32, 32] and seed.config["split_k"] == 32
        for seed in seeds
    )
    assert spec.autotuner_lead_seeds == []


@one_multiply_add
@pytest.mark.parametrize(
    ("variant", "static_shapes", "led"),
    [
        ("workspace", True, True),
        ("copied", True, False),
        ("broadcast", True, False),
        ("reversed", True, False),
        ("atomic", True, False),
        ("counted", True, False),
        ("workspace", False, False),
    ],
    ids=[
        "workspace",
        "copied",
        "broadcast",
        "reversed",
        "atomic",
        "counted",
        "dynamic",
    ],
)
def test_simt_gemm_lead_needs_a_reduced_workspace_and_a_static_output(
    variant: str, static_shapes: bool, led: bool
) -> None:
    # 64x4096x64 behind a barrier, with the half tile on a one-wave split in
    # every case.  The lead is for partials that go to a workspace which a
    # later phase reduces over the split, on an output of static extents.
    # That is not a workspace which the later phase copies, nor one of which
    # it sums a single split with another tensor over the splits, nor one
    # that the phase before the GEMM reduces (also where a phase after the
    # GEMM has that phase's block sizes), nor partials added into one tile
    # (also where the later phase reduces another tensor that the producer
    # stores a tile of for every split); and the matmul fact holds a
    # dynamic output's hint, which is no extent to tile by.
    kernel = helion.kernel(
        backend="cute",
        static_shapes=static_shapes,
        autotune_effort="none",
        dot_precision="ieee",
    )(_reduce_then_split_k_4096 if variant == "reversed" else _split_k_4096)
    operands = (torch.empty((64, 4096)), torch.empty((4096, 64)))
    bound = kernel._bind_isolated(
        operands if variant == "reversed" else (*operands, variant)
    )
    spec = bound.config_spec
    seeds = spec.compiler_seed_configs
    fact = spec.matmul_facts[0]
    # Where the GEMM's M and N tiles and the other phases' tiles sit in
    # ``block_sizes`` (the reducer's come first where its phase does).
    position = {item.block_id: index for index, item in enumerate(spec.block_sizes)}
    gemm = [position[fact.m_block_id], position[fact.n_block_id]]
    others = sorted(set(position.values()) - {*gemm, position[fact.k_block_id]})
    assert bound.env.has_barrier
    assert fact.static_m == fact.static_n == 64
    assert any(
        [seed.block_sizes[index] for index in gemm] == [32, 32]
        and seed.config["split_k"] == 32
        and seed.config["pid_type"] == "flat"
        for seed in seeds
    )
    if led:
        (lead,) = spec.autotuner_lead_seeds
        assert lead == seeds[-1]
        assert lead.block_sizes == [32, 32, 16, 4, 8]
    else:
        assert spec.autotuner_lead_seeds == []
        # Nothing sizes the other phases' tiles, so nothing was appended.
        assert all(
            [seed.block_sizes[index] for index in others] == [16, 16] for seed in seeds
        )


@one_multiply_add
def test_no_simt_gemm_lead_where_the_phases_do_not_launch_in_order(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The lead is a seed of the ordered per-phase launch (pid_type flat).  A
    # kernel that may not take that launch is seeded without it and has no
    # lead: the heuristic asked again about the 64x8192x64 kernel, with flat
    # taken out of what its spec allows.
    bound = _split_k_barrier(64, 8192, 64)
    spec = bound.config_spec
    host = bound.host_function
    assert host is not None
    (lead,) = spec.autotuner_lead_seeds
    with bound.env, host:
        assert CuteSimtMmaHeuristic.lead_seed_config(bound.env, host.device_ir) == lead
        monkeypatch.setattr(
            spec,
            "allowed_pid_types",
            tuple(pid for pid in spec.allowed_pid_types if pid != "flat"),
        )
        seeds = CuteSimtMmaHeuristic.get_seed_configs(bound.env, host.device_ir)
        assert seeds and not any("pid_type" in seed.config for seed in seeds)
        assert CuteSimtMmaHeuristic.lead_seed_config(bound.env, host.device_ir) is None


@one_multiply_add
def test_simt_gemm_binding_follows_the_sm_count() -> None:
    # The splits that fill a wave, and with them the lead, are of the SM
    # count a kernel was bound on, so that count keys the binding: one kernel
    # bound through its cache on 148 SMs and on 40, in both orders, has the
    # lead of 148 and none on 40.
    args = (torch.empty((64, 8192)), torch.empty((8192, 64)))
    for counts in ((148, 40), (40, 148)):
        kernel = helion.kernel(
            backend="cute",
            static_shapes=True,
            autotune_effort="none",
            dot_precision="ieee",
        )(split_k_matmul.fn)
        leads = {}
        for num_sm in counts:
            with patch_target_facts(num_sm=num_sm):
                spec = kernel.bind(args).config_spec
            assert spec.num_sm == num_sm
            assert "config_num_sm" in compiler_seed_specialization_facts(
                "cute", spec.autotuner_heuristics
            )
            leads[num_sm] = len(spec.autotuner_lead_seeds)
        assert leads == {148: 1, 40: 0}


@pytest.mark.cpu_render(
    mma_support=default_cute_mma_support(),
    smem_budget_bytes=232448,
    fake_device_sm_count=40,
    num_sm=40,
    capability=(9, 0),
)
def test_no_simt_gemm_lead_where_the_smallest_split_is_past_a_wave() -> None:
    # 40 SMs: the half tile's four CTAs times the tunable's smallest split,
    # 16, are 64, which is past the second wave target (60).  The lead's
    # split fills one wave, so there is none.  (Bound under this test's
    # device, not from the module's cache of 148-SM kernels.)
    spec = _split_k_barrier.__wrapped__(64, 8192, 64).config_spec
    seeds = spec.compiler_seed_configs
    assert spec.num_sm == 40
    assert any(
        seed.block_sizes[:2] == [32, 32] and seed.config["split_k"] == 16
        for seed in seeds
    )
    assert spec.autotuner_lead_seeds == []
    assert all(seed.block_sizes[3:] == [16, 16] for seed in seeds)
