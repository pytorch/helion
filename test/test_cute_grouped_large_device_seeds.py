from __future__ import annotations

from contextlib import nullcontext
from unittest.mock import patch

import pytest
import torch

from test._cute_grouped_gemm_split_sizes import _device_split_sizes_kernel
from test.cute_population_contracts import _target

import helion
from helion import exc
from helion._compiler.cute.autotune.heuristics import cute as heuristics
from helion._compiler.cute.tcgen05_constants import tcgen05_grouped_worklist_smem_bytes
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import forbid_cuda_work
from helion._testing.cute_codegen import mock_cuda_unavailable
from helion._testing.cute_d_shift_gate import d_shift_proposals
from helion._testing.cute_dense_tcgen05 import wrapper_plans
from helion._testing.cute_grouped_gemm import fresh_grouped_offsets_k64 as _kernel

pytestmark = pytest.mark.cpu_only

SOURCE = "tcgen05_grouped_worklist_source_m_tile"
IMMUTABLE = "tcgen05_grouped_full_allocation_a"
PHYSICAL_K = "tcgen05_grouped_ab_tile_k"
SHIFTED = "tcgen05_grouped_d_shift"
ORIENTATION = "tcgen05_grouped_worklist_orientation"
HEIGHT = "tcgen05_grouped_worklist_mma_m"
ROUNDS = "tcgen05_epi_round_subtiles"
REGISTERS = "tcgen05_consumer_regs"
REALLOCATION = "tcgen05_warp_register_reallocation"


def _matching(seeds, source=256):
    return [
        seed
        for seed in seeds
        if seed.get(SOURCE) == source
        and seed.block_sizes == [256, 128, 64]
        and seed.get(PHYSICAL_K) is None
        and seed.get("tcgen05_cluster_m") == 2
        and seed.get("tcgen05_c_stages") == 2
        and seed.get("tcgen05_consumer_regs") == 256
        and seed.get(IMMUTABLE) is True
        and seed.get(SHIFTED) is not True
        and seed.get(ORIENTATION, "nm") == "nm"
    ]


def test_sparse_user_seed_keeps_its_grouped_worklist_pipeline():
    args = (
        torch.empty((256, 512), dtype=torch.bfloat16),
        torch.empty((8, 1024, 512), dtype=torch.bfloat16),
        torch.arange(9, dtype=torch.int64) * 32,
    )
    seed = helion.Config(
        block_sizes=[256, 128, 64],
        pid_type="persistent_interleaved",
        tcgen05_grouped_mode="worklist_nm",
        tcgen05_cluster_m=2,
        tcgen05_ab_stages=7,
        tcgen05_acc_stages=2,
        tcgen05_c_stages=2,
        tcgen05_num_epi_warps=4,
    )
    with forbid_cuda_work(), _target(), mock_cuda_unavailable():
        bound = cpu_bind(_kernel(), args)
        gen = bound.config_spec.create_config_generation()
        [(flat, transferred)] = gen.user_seed_flat_config_pairs([seed])
        gen.encode_config(flat)
        assert gen.unflatten(flat) == transferred
        assert transferred.block_sizes == seed.block_sizes
        assert transferred["tcgen05_ab_stages"] == seed["tcgen05_ab_stages"]
        code = bound.to_code(transferred)
        assert code == bound.to_code(seed)
        assert "'device_layout_kind': 'offsets'" in code
        assert "CtaGroup.TWO, (256, 224)" in code and "'ab_stage_count': 7" in code


def _ragged_groups(columns: int = 256, reduction: int = 256, transposed: bool = False):
    """A 256-row buffer of four ragged groups, one of them empty, with weights
    as stored or as the transposed view of ``[groups, reduction, columns]``."""
    weights = torch.empty((4, columns, reduction), dtype=torch.bfloat16)
    if transposed:
        weights = torch.empty((4, reduction, columns), dtype=torch.bfloat16)
        weights = weights.transpose(1, 2)
    return (
        torch.empty((256, reduction), dtype=torch.bfloat16),
        weights,
        torch.tensor([0, 0, 1, 77, 193]),
    )


def _nm_worklist(cluster: int) -> helion.Config:
    return helion.Config(
        block_sizes=[256, 128, 64],
        pid_type="persistent_interleaved",
        tcgen05_grouped_mode="worklist_nm",
        tcgen05_cluster_m=cluster,
        tcgen05_cluster_n=1,
        tcgen05_grouped_worklist_source_m_tile=32 if cluster == 1 else 128,
        tcgen05_ab_stages=5,
        tcgen05_acc_stages=2,
        tcgen05_c_stages=2,
        tcgen05_num_epi_warps=4,
    )


def test_one_cta_worklist_without_reallocation_survives_the_strict_decode() -> None:
    """A full config materializes the grouped consumer-register default (240,
    where a dense kernel's is 256). Without the ``setmaxnreg`` pair either
    default is inert: the compiler's one-CTA seeds (reallocation off, no
    register key) pass the strict decode that compiler refinement, cached
    coverage configs and the coverage transfer run, and a sparse user seed
    survives an override that pins the policy. Any other budget still asks
    for a reallocation that is not emitted."""
    with forbid_cuda_work(), _target(), mock_cuda_unavailable():
        bound = cpu_bind(_kernel(), _ragged_groups())
        spec = bound.config_spec
        generation = spec.create_config_generation()
        seeds = [
            seed
            for seed in spec.compiler_seed_configs
            if seed.get("tcgen05_cluster_m") == 1
            and seed.get(REALLOCATION) is False
            and REGISTERS not in seed.config
        ]
        assert seeds
        for seed in seeds:
            flat = generation.flatten(seed)
            strict = generation.strict_unflatten(flat)
            assert strict[REALLOCATION] is False and REGISTERS not in strict.config
            assert strict == generation.unflatten(flat)
            _flat, transferred = generation.strict_config_pair(strict)
            assert transferred == strict
        seed = seeds[0]
        assert bound.to_code(
            generation.strict_unflatten(generation.flatten(seed))
        ) == bound.to_code(seed)
        pinned = spec.create_config_generation(overrides={REALLOCATION: False})
        [(_flat, kept)] = pinned.user_seed_flat_config_pairs([_nm_worklist(1)])
        assert kept["tcgen05_cluster_m"] == 1 and kept[REALLOCATION] is False
        explicit = dict(_nm_worklist(1).config) | {REALLOCATION: False}
        for inert in (240, 256):
            normalized = spec.normalized_config(
                helion.Config.from_dict(explicit | {REGISTERS: inert})
            )
            assert REGISTERS not in normalized.config
        with pytest.raises(exc.InvalidConfig, match="requires warp register"):
            spec.normalized_config(helion.Config.from_dict(explicit | {REGISTERS: 232}))


def test_search_repairs_a_flat_grid_of_a_device_worklist() -> None:
    """A device worklist's tiles are issued by a persistent worker. The search
    takes a sampled flat grid to that worker and keeps the worklist and its
    MMA choices; the explicit config keeps its refusal."""
    candidate = helion.Config(
        block_sizes=[256, 128, 64],
        pid_type="flat",
        tcgen05_persistence_model="non_persistent",
        tcgen05_grouped_mode="worklist_nm",
        tcgen05_grouped_worklist_source_m_tile=128,
        tcgen05_cluster_m=1,
        tcgen05_cluster_n=1,
        tcgen05_ab_stages=5,
        tcgen05_acc_stages=2,
        tcgen05_c_stages=2,
        tcgen05_num_epi_warps=4,
    )
    with forbid_cuda_work(), _target(), mock_cuda_unavailable():
        bound = cpu_bind(_kernel(), _ragged_groups())
        with pytest.raises(exc.BackendUnsupported, match="persistent_pid"):
            bound.to_code(candidate)
        repaired = dict(candidate.config)
        with bound.env:
            bound.config_spec.normalize(repaired, _fix_invalid=True)
        assert repaired["pid_type"] == "persistent_interleaved"
        assert repaired["tcgen05_persistence_model"] == "static_persistent"
        (worklist,) = (
            plan
            for plan in wrapper_plans(bound.to_code(helion.Config.from_dict(repaired)))
            if plan["kind"] == "tcgen05_grouped_static_persistent"
        )
        assert worklist["source_m_tile"] == 128 and worklist["device_split_sizes"]


def test_search_keeps_an_nm_worklist_on_one_n_peer() -> None:
    """Only an M,N worklist multicasts across N. A sampled second N peer of an
    N,M worklist is dropped before the dense cluster projection reads it, which
    would widen the worklist's logical 128-column tile to 256."""
    config = _nm_worklist(2)
    with forbid_cuda_work(), _target(), mock_cuda_unavailable():
        bound = cpu_bind(_kernel(), _ragged_groups(columns=512, reduction=512))
        candidate = dict(config.config) | {"tcgen05_cluster_n": 2}
        expected = dict(config.config)
        with bound.env:
            bound.config_spec.normalize(candidate, _fix_invalid=True)
            bound.config_spec.normalize(expected, _fix_invalid=True)
        assert candidate == expected
        assert candidate["block_sizes"] == [256, 128, 64]
        assert (candidate["tcgen05_cluster_m"], candidate["tcgen05_cluster_n"]) == (
            2,
            1,
        )
        plans = wrapper_plans(bound.to_code(helion.Config.from_dict(candidate)))
        assert any(plan.get("worklist_metadata") for plan in plans)


@pytest.mark.parametrize(
    "columns,transposed,cluster,immutable",
    [
        (256, False, 2, True),
        # a transposed view has no compact [group * N, K] rows
        (256, True, 2, False),
        # 384 output features are whole 128-row tiles of one CTA, but not
        # whole 256-row tiles of a pair
        (384, False, 2, False),
        (384, False, 1, True),
    ],
)
def test_sampled_immutable_descriptor_follows_the_weight_layout(
    columns: int, transposed: bool, cluster: int, immutable: bool
) -> None:
    """In N,M orientation the grouped weight is the physical A, and its
    immutable descriptor needs compact ``[group * N, K]`` rows over whole
    physical M tiles. Weights that are a transposed view have no such rows,
    and an N that the physical tile does not divide has a partial one: a
    sample keeps its schedule on the mutable descriptor, and the explicit
    config keeps the codegen refusal."""
    with forbid_cuda_work(), _target(), mock_cuda_unavailable():
        bound = cpu_bind(
            _kernel(), _ragged_groups(columns=columns, transposed=transposed)
        )
        spec = bound.config_spec
        generation = spec.create_config_generation()
        requested = spec.normalized_config(
            helion.Config.from_dict(
                dict(_nm_worklist(cluster).config) | {IMMUTABLE: True}
            )
        )
        assert requested[IMMUTABLE] is True
        # the flat decode of a sampled candidate
        recovered = generation.unflatten(generation.flatten(requested))
        assert recovered.get(IMMUTABLE, False) is immutable
        assert generation.unflatten(generation.flatten(recovered)) == recovered
        options = dict(requested.config)
        if not immutable:
            with pytest.raises(exc.BackendUnsupported, match="physical A requires"):
                bound.to_code(requested)
            options.pop(IMMUTABLE)
        # the search may fill other defaults in: compare with the one-key control
        control = generation.unflatten(
            generation.flatten(helion.Config.from_dict(options))
        )
        assert recovered == control
        (group,) = (
            plan
            for plan in wrapper_plans(bound.to_code(recovered))
            if plan["kind"] == "tcgen05_grouped_static_persistent"
        )
        assert group["orientation"] == "nm" and group["cluster_m"] == cluster


def _searched(columns: int, *, shift_proposed: bool):
    """The ragged kernel as a search binds it. The output shift is one of the
    search's coordinates only where the search proposes it
    (``d_shift_proposals``); otherwise a sample is transferred without it."""
    with d_shift_proposals() if shift_proposed else nullcontext():
        return cpu_bind(_kernel(), _ragged_groups(columns=columns))


def test_sampled_descriptor_is_judged_on_the_promoted_pair() -> None:
    """The search runs a 224 or 256 row tile on the CTA pair, whatever
    cluster the sample carries, and the pair's physical M tile of 256 output
    features does not divide N=384. The immutable descriptor of such a
    one-CTA sample goes before the output shift, which requires it, is
    judged: the sample decodes to a kernel, and to itself. On N=256 the
    pair's tile divides N and the sample keeps the descriptor, and the shift
    with it in a search that proposes the shift."""
    cases = [
        (columns, kept, proposed)
        for columns, kept in ((384, False), (256, True))
        for proposed in (False, True)
    ]
    with forbid_cuda_work(), _target(), mock_cuda_unavailable():
        for columns, kept, proposed in cases:
            bound = _searched(columns, shift_proposed=proposed)
            spec = bound.config_spec
            assert spec.tcgen05.grouped_d_shift_supported
            generation = spec.create_config_generation()
            for source in (224, 256):
                sample = _nm_worklist(1)
                sample.config.update({SOURCE: source, IMMUTABLE: True, SHIFTED: True})
                decoded = generation.unflatten(generation.flatten(sample))
                assert decoded["tcgen05_cluster_m"] == 2 and decoded[SOURCE] == source
                assert decoded.get(IMMUTABLE, False) is kept
                assert decoded.get(SHIFTED, False) is (kept and proposed)
                assert spec.normalized_config(decoded) == decoded
                assert generation.unflatten(generation.flatten(decoded)) == decoded
                (group,) = (
                    plan
                    for plan in wrapper_plans(bound.to_code(decoded))
                    if plan["kind"] == "tcgen05_grouped_static_persistent"
                )
                assert group["orientation"] == "nm" and group["cluster_m"] == 2


@pytest.mark.parametrize(("source", "height"), [(None, None), (96, None), (224, 96)])
def test_sampled_descriptor_is_judged_on_the_repaired_row_tile(
    source: int | None, height: int | None
) -> None:
    """A row tile that names no device row tile (``None``, or a value outside
    the choices) is dropped, and the worklist runs on the default 224 rows,
    which the search runs on the CTA pair. The row tile is repaired before
    the options that are judged on it, so the sample decodes as the one that
    omits the key does. On N=384 it loses the immutable descriptor and the
    output shift together. (Repaired behind them, the shift outlived the
    descriptor it requires, and strict normalization and codegen refused the
    decoded config.) On N=256 it keeps both: the config that names the shift
    wherever it is normalized, its flat decode in a search that proposes the
    shift, and the descriptor alone in a search that does not. The flat
    decode hands the pass a ``None`` row tile as an absent key, so ``None``
    reaches it through ``normalize`` on the config itself.

    An MMA height that names no profile (96 on a 224-row tile) hides the
    profile from those options in the same way and is repaired behind them.
    Whatever key does that, the worklist projection settles it: where it drops
    the descriptor, the shift goes with it, and the epilogue rounds, which
    an N,M worklist stores in only with the shift, are judged after that.
    The height is no search field, so it reaches the pass through
    ``normalize`` too."""
    unusable = SOURCE if height is None else HEIGHT

    def sample(*, omit_unusable: bool = False) -> dict[str, object]:
        config = dict(_nm_worklist(1).config)
        config.update({SOURCE: source, IMMUTABLE: True, SHIFTED: True, ROUNDS: 2})
        if height is not None:
            config[HEIGHT] = height
        if omit_unusable:
            config.pop(unusable)
        return config

    cases = [
        (columns, kept, proposed)
        for columns, kept in ((384, False), (256, True))
        for proposed in (False, True)
    ]
    with forbid_cuda_work(), _target(), mock_cuda_unavailable():
        for columns, kept, proposed in cases:
            bound = _searched(columns, shift_proposed=proposed)
            spec = bound.config_spec
            generation = spec.create_config_generation()
            repaired, omitted = sample(), sample(omit_unusable=True)
            with bound.env:
                spec.normalize(repaired, _fix_invalid=True)
                spec.normalize(omitted, _fix_invalid=True)
            assert repaired == omitted and unusable not in repaired
            assert repaired.get(IMMUTABLE, False) is kept
            assert repaired.get(SHIFTED, False) is kept
            assert repaired.get(ROUNDS, 1) == (2 if kept else 1)
            # (an unusable height reaches the repair through ``normalize``
            # alone, so strict normalization is asked of its result directly)
            strict = helion.Config.from_dict(repaired)
            assert spec.normalized_config(strict) == strict
            # the flat decode of a transferred config
            decoded = generation.unflatten(
                generation.flatten(helion.Config.from_dict(sample()))
            )
            assert decoded["tcgen05_cluster_m"] == 2 and unusable not in decoded.config
            assert decoded.get(IMMUTABLE, False) is kept
            assert decoded.get(SHIFTED, False) is (kept and proposed)
            assert spec.normalized_config(decoded) == decoded
            assert generation.unflatten(generation.flatten(decoded)) == decoded
            # the repaired config and the sample transfer to the same
            # searched config, the fixed point above
            assert (
                generation.unflatten(
                    generation.flatten(helion.Config.from_dict(repaired))
                )
                == decoded
            )
            (group,) = (
                plan
                for plan in wrapper_plans(bound.to_code(decoded))
                if plan["kind"] == "tcgen05_grouped_static_persistent"
            )
            assert group["orientation"] == "nm" and group["cluster_m"] == 2


def test_actual_k1_metadata_adds_deep_immutable_seed_without_changing_the_prefix():
    args = (
        torch.empty((8192, 2048), dtype=torch.bfloat16),
        torch.empty((16, 1536, 2048), dtype=torch.bfloat16),
        torch.arange(17, dtype=torch.int32) * 512,
    )
    original = heuristics._tcgen05_grouped_device_tile_seeds

    def legacy(*arguments, **keywords):
        if (
            keywords["source_m_tile"] in (224, 256)
            and keywords.get("physical_k") is None
        ):
            return []
        return original(*arguments, **keywords)

    with forbid_cuda_work(), _target(), mock_cuda_unavailable():
        with patch.object(
            heuristics, "_tcgen05_grouped_device_tile_seeds", side_effect=legacy
        ):
            before = cpu_bind(_kernel(), args)
            old_seeds = [
                seed
                for seed in before.config_spec.compiler_seed_configs
                if seed.get(ORIENTATION) != "mn"
            ]
            old_default = before.config_spec.compiler_default_config
        bound = cpu_bind(_kernel(), args)
        spec = bound.config_spec
        seeds = spec.compiler_seed_configs
        # The M,N tiles follow every N,M seed, so the additions extend the
        # N,M seeds ahead of them.
        nm = [seed for seed in seeds if seed.get(ORIENTATION) != "mn"]
        mn = [seed for seed in seeds if seed.get(ORIENTATION) == "mn"]
        assert mn and seeds == [*nm, *mn]
        assert nm[: len(old_seeds)] == old_seeds
        assert spec.compiler_default_config == old_default
        assert spec.block_sizes[2].max_size == 64
        expected = _matching(seeds)
        assert len(expected) == 1 and expected[0]["tcgen05_ab_stages"] == 6
        normalized = spec.normalized_config(expected[0])
        assert normalized.block_sizes == [256, 128, 64]
        assert normalized.get(PHYSICAL_K) is None
        code = bound.to_code(normalized)
        assert "'ab_stage_count': 6" in code
        assert "'full_allocation_a': True" in code
        assert "CtaGroup.TWO, (256, 256)" in code
        assert _matching(seeds, source=224)
        generation = spec.create_config_generation()
        transferred = [config for _, config in generation.seed_flat_config_pairs()]
        transferred_match = _matching(transferred)
        assert len(transferred_match) == 1
        assert transferred_match[0]["tcgen05_ab_stages"] == 6
        assert bound.to_code(transferred_match[0]) == code


@pytest.mark.parametrize("offset_dtype", [torch.int32, torch.int64])
def test_split_sizes_receive_the_same_large_source_device_pipeline(offset_dtype):
    args = (
        torch.empty((2048, 512), dtype=torch.bfloat16),
        torch.empty((8, 512, 512), dtype=torch.bfloat16),
        torch.full((8,), 256, dtype=offset_dtype),
    )
    kernel = helion.kernel(
        _device_split_sizes_kernel.fn,
        backend="cute",
        static_shapes=True,
        autotune_effort="none",
    )
    with forbid_cuda_work(), _target(), mock_cuda_unavailable():
        bound = cpu_bind(kernel, args)
        assert bound.config_spec.block_sizes[2].max_size == 64
        seeds = _matching(bound.config_spec.compiler_seed_configs)
        assert seeds
        for seed in seeds:
            normalized = bound.config_spec.normalized_config(seed)
            assert normalized.get(PHYSICAL_K) is None
            assert "'device_layout_kind': 'split_sizes'" in bound.to_code(normalized)


@pytest.mark.parametrize(
    ("groups", "columns", "reduction", "major", "immutable"),
    [
        (16, 1536, 2048, "k", True),
        (16, 160, 2048, "k", False),
        (2048, 256, 4096, "k", False),
        (16, 1536, 2048, "n", False),
    ],
)
def test_large_source_helper_keeps_feature_signed_domain_and_resource_guards(
    groups, columns, reduction, major, immutable
):
    args = (
        torch.empty((512, 256), dtype=torch.bfloat16),
        torch.empty((2, 256, 256), dtype=torch.bfloat16),
        torch.tensor([0, 256, 512], dtype=torch.int32),
    )
    with forbid_cuda_work(), _target(), mock_cuda_unavailable():
        bound = cpu_bind(_kernel(), args)
        seeds = heuristics._tcgen05_grouped_device_tile_seeds(
            bound.config_spec,
            groups=groups,
            n=columns,
            k=reduction,
            b_major=major,
            dtype_bytes=2,
            output_dtype_bytes=2,
            capacity_bytes=232448,
            source_m_tile=256,
        )
        assert seeds
        assert any(seed.get(IMMUTABLE) is True for seed in seeds) == immutable
        for seed in seeds:
            assert seed.block_sizes == [256, 128, 64]
            assert seed.get(PHYSICAL_K) is None
            assert (
                tcgen05_grouped_worklist_smem_bytes(
                    group_count=groups,
                    device_split_sizes=True,
                    sched_stage_count=1,
                    bm=256,
                    bn=256,
                    bk=64,
                    dtype_bytes=2,
                    output_dtype_bytes=2,
                    ab_stages=seed["tcgen05_ab_stages"],
                    acc_stages=2,
                    c_stages=2,
                    cluster_m=2,
                )
                <= 232448
            )
