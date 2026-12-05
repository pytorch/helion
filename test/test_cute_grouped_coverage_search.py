from __future__ import annotations

from copy import deepcopy
import random
from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest
import torch

from test.cute_population_contracts import tcgen05_mma_support

import helion
from helion._testing import cpu_render_target
from helion._testing import import_example
from helion._testing import skipUnlessBackends
from helion._testing.cute_worklist_program import plain_fresh
from helion.autotuner import LFBOTreeSearch
from helion.autotuner.local_cache import LocalAutotuneCache
from helion.autotuner.metrics import AutotuneMetrics
from helion.exc import BackendUnsupported
from helion.exc import InvalidConfig
from helion.runtime.settings import default_autotuner_fn

grouped_gemm_jagged = import_example("grouped_gemm").grouped_gemm_jagged

pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["cute"])]

if TYPE_CHECKING:
    from collections.abc import Generator
    from collections.abc import Sequence

    from helion.autotuner.base_search import PopulationMember
    from helion.runtime.kernel import BoundKernel


KEY = "tcgen05_grouped_full_coverage"
REGISTERS = "tcgen05_warp_register_reallocation"
MODEL = "tcgen05_persistence_model"
DIRECT = "tcgen05_grouped_runtime_direct"


@pytest.fixture(autouse=True)
def _cpu_only(monkeypatch: pytest.MonkeyPatch) -> Generator[None, None, None]:
    for name in (
        "HELION_AUTOTUNE_EFFORT",
        "HELION_AUTOTUNER",
        "HELION_AUTOTUNER_INITIAL_POPULATION",
        "HELION_AUTOTUNE_CONFIG_OVERRIDES",
        "HELION_CUTE_REGION_FISSION",
        "HELION_CUTE_FULL_SLICE_MATMUL_TILING",
        "HELION_CUTE_SEGMENTED_MATMUL_TILING",
        "HELION_CUTE_FLATTEN_NESTED_REDUCTIONS",
        "HELION_CUTE_MATERIALIZE_TRANSFORMED_OPERANDS",
    ):
        monkeypatch.delenv(name, raising=False)
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    with cpu_render_target(mma_support=tcgen05_mma_support()):
        yield
    torch.set_num_threads(previous)


def _bound(
    shape: int = 0, **settings: object
) -> tuple[BoundKernel, tuple[torch.Tensor, ...]]:
    settings = {"cute_segmented_matmul_tiling": True} | settings
    m, n, k, groups = ((640, 128, 128, 4), (2560, 512, 512, 8))[shape]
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
        **settings,
    )
    return kernel.bind(args), args


def _search(
    bound: BoundKernel, args: tuple[torch.Tensor, ...], **options: object
) -> LFBOTreeSearch:
    # CPU tensor inputs have no production CUDA cache key. Hold only that query;
    # the ordinary full-effort factory and search constructor remain real.
    with bound.env, patch.object(LocalAutotuneCache, "_generate_key"):
        cache = default_autotuner_fn(bound, args, **options)
    assert isinstance(cache, LocalAutotuneCache)
    search = cache.autotuner
    assert type(search) is LFBOTreeSearch and search.initial_population == 100
    return search


@pytest.mark.parametrize("shape", (0, 1))
@pytest.mark.parametrize(
    ("strategy", "pad"),
    (
        (None, True),
        ("from_random", True),
        ("from_best_available", False),
        ("from_best_available", True),
    ),
)
def test_ordinary_full_search_discovers_dense_without_extra_seeds(
    shape: int, strategy: str | None, pad: bool
) -> None:
    bound, args = _bound(shape, autotune_initial_population_strategy=strategy)
    spec = bound.config_spec
    assert bound.host_function is not None
    groups = spec.compiler_coverage_groups
    (group,) = (candidate for candidate in groups if candidate.key == KEY)
    assert group.key == KEY and group.domain == (
        "off",
        "fixed_tma_dense",
        "fixed_tma_dense_local",
    )
    assert [witness.value for witness in group.witnesses] == [
        "off",
        "fixed_tma_dense",
        "fixed_tma_dense",
        "fixed_tma_dense_local",
    ]
    assert group.witnesses[0].carrier == group.witnesses[1].carrier
    assert all(KEY not in witness.carrier for witness in group.witnesses)
    old_seeds = deepcopy(spec.compiler_seed_configs)
    assert all(
        KEY not in seed
        for seed in old_seeds
        if seed.get("tcgen05_grouped_worklist_source_m_tile") != 64
    )
    wide = [
        seed
        for seed in old_seeds
        if seed.get("tcgen05_grouped_worklist_source_m_tile") == 64
    ]
    assert len(wide) == 1 and wide[0][KEY] == "fixed_tma_dense_local"
    search = _search(bound, args, best_available_pad_random=pad)
    with (
        bound.env,
        patch.object(search, "_find_similar_cached_configs", return_value=[]),
    ):
        random.seed(2026091459)
        rows = search._generate_initial_population_flat()
    accepted = [
        outcome.effective
        for outcome in search.compiler_coverage_outcomes
        if outcome.mechanism == group.mechanism
        and outcome.outcome in ("added", "already_present")
    ]
    assert {config.get(KEY, "off") for config in accepted} == {
        "off",
        "fixed_tma_dense",
        "fixed_tma_dense_local",
    }
    assert len(rows) <= max(100, len(old_seeds) + 1) + sum(
        outcome.outcome == "added" for outcome in search.compiler_coverage_outcomes
    )
    assert len(search.compiler_coverage_outcomes) == sum(
        len(candidate.witnesses) for candidate in groups
    )
    assert spec.compiler_seed_configs == old_seeds
    assert all(config in search._pinned_finalist_configs for config in accepted)
    for config in accepted:
        assert config is not None
        _flat, checked = search.config_gen.strict_config_pair(config)
        assert checked == config
        assert (
            (KEY + " =") in bound.to_code(config)
            if config.get(KEY) in ("fixed_tma_dense", "fixed_tma_dense_local")
            else (KEY + " =") not in bound.to_code(config)
        )


@pytest.mark.parametrize("shape", (0, 1))
def test_dense_reaches_actual_first_benchmark(shape: int) -> None:
    bound, args = _bound(shape)
    search = _search(bound, args)
    search._autotune_metrics = AutotuneMetrics()
    delivered = []

    class HeldBenchmark(Exception):
        pass

    def hold(
        members: Sequence[PopulationMember],
        *,
        desc: str,
        raise_if_no_viable_config: bool = True,
    ) -> None:
        assert desc == "Initial population"
        delivered.extend(deepcopy(member.config) for member in members)
        raise HeldBenchmark

    with (
        bound.env,
        patch.object(search, "_find_similar_cached_configs", return_value=[]),
        patch.object(search, "benchmark_population", side_effect=hold),
        pytest.raises(HeldBenchmark),
    ):
        random.seed(2026091461)
        search._autotune()
    dense = [
        entry.effective
        for entry in search.compiler_coverage_outcomes
        if entry.requested.get(KEY) == "fixed_tma_dense"
    ]
    assert len(dense) == 2 and all(config is not None for config in dense)
    assert all(
        config in delivered and config in search._pinned_finalist_configs
        for config in dense
    )
    local = [
        entry.effective
        for entry in search.compiler_coverage_outcomes
        if entry.requested.get(KEY) == "fixed_tma_dense_local"
    ]
    assert len(local) == 1 and local[0] is not None
    assert local[0] in delivered and local[0] in search._pinned_finalist_configs


@pytest.mark.parametrize("disabled", (False, True))
def test_explicit_off_and_disabled_sampling_keep_full_serializable_domain(
    disabled: bool,
) -> None:
    settings = (
        {"disable_autotuner_heuristics": True}
        if disabled
        else {"autotune_config_overrides": {KEY: "off"}}
    )
    bound, args = _bound(cute_segmented_matmul_tiling=True, **settings)
    groups = bound.config_spec.compiler_coverage_groups
    (group,) = (candidate for candidate in groups if candidate.key == KEY)
    assert group.domain == ("off", "fixed_tma_dense", "fixed_tma_dense_local")
    search = _search(bound, args)
    with bound.env:
        rows = search._generate_initial_population_flat()
    if disabled:
        assert "compiler_coverage_outcomes" not in vars(search)
    else:
        assert not any(
            entry.requested.get(KEY) in ("fixed_tma_dense", "fixed_tma_dense_local")
            and entry.outcome in ("added", "already_present")
            for entry in search.compiler_coverage_outcomes
        )
    assert all(
        search.config_gen.unflatten(row).get(KEY, "off") == "off" for row in rows
    )
    for mode in ("fixed_tma_dense", "fixed_tma_dense_local"):
        explicit = group.witnesses[1].carrier
        explicit.config[KEY] = mode
        assert (KEY + " =") in bound.to_code(explicit)


@pytest.mark.parametrize(
    "overrides", [{}, {KEY: "off"}, {KEY: "off", REGISTERS: False}]
)
def test_register_policy_follows_final_worklist_geometry(
    overrides: dict[str, object],
) -> None:
    bound, args = _bound(autotune_config_overrides=overrides)
    generator = _search(bound, args).config_gen
    sampled = {
        "block_sizes": [256, 16, 32],
        "pid_type": "flat",
        "tcgen05_grouped_mode": "worklist_nm",
        "tcgen05_cluster_m": 1,
        "tcgen05_cluster_n": 1,
        "tcgen05_consumer_regs": 256,
        REGISTERS: False,
    }
    with bound.env:
        # The default source M224 projects this real flat choice onto two
        # CTAs, while source M32 can keep both the one CTA and its policy.
        for source, ctas in (
            ({}, 2),
            ({"tcgen05_grouped_worklist_source_m_tile": 32}, 1),
        ):
            flat = generator.flatten(helion.Config.from_dict(sampled | source))
            if ctas == 2 and REGISTERS in overrides:
                # An explicitly pinned policy must not be repaired away.
                with pytest.raises(InvalidConfig, match=REGISTERS):
                    generator.unflatten(flat)
                continue
            config = generator.unflatten(flat)
            assert config["tcgen05_cluster_m"] == ctas
            assert config.get(REGISTERS, True) is (ctas == 2)
            assert config.get(KEY, "off") == "off"
            assert bound.config_spec.normalized_config(config) == config
            if ctas == 2:
                explicit = helion.Config.from_dict(config.config | {REGISTERS: False})
                with pytest.raises(InvalidConfig, match=REGISTERS):
                    bound.config_spec.normalized_config(explicit)
                with pytest.raises(InvalidConfig, match=REGISTERS):
                    generator.strict_config_pair(explicit)


def test_sampled_flat_worklist_runs_under_the_worklist_seeds_pid() -> None:
    """A sampled worklist on a flat grid takes the persistent pid type of the
    compiler's worklist seeds. The kernel's own pid types are flat here (the
    two-CTA launch-grid contract vetoes the persistent ones for its dense
    schedules), so the repair cannot take one of those, and codegen refuses a
    worklist without a persistent worker: the sample was a dead candidate.
    That holds whatever persistence model the sample carries. A device
    worklist has the static-persistent worker alone: codegen admits
    runtime-direct only on a kernel without device split sizes, and a grouped
    CLC schedule only on the runtime-direct worklist. A sample takes the
    static model, and loses a runtime-direct request, before the options that
    depend on them are judged: a sample that carries CLC keeps what the
    static one keeps, here the register policy, on the flat grid and on a
    persistent pid type alike."""
    bound, args = _bound(index_dtype=torch.int32)
    spec = bound.config_spec
    assert spec.allowed_pid_types == ("flat",)
    seed_pids = {
        seed["pid_type"]
        for seed in spec.compiler_seed_configs
        if seed.get("tcgen05_grouped_mode") == "worklist_nm"
    }
    assert seed_pids == {"persistent_interleaved"}
    generator = _search(bound, args).config_gen
    flat_worklist = {
        "block_sizes": [256, 128, 64],
        "pid_type": "flat",
        "tcgen05_grouped_mode": "worklist_nm",
        "tcgen05_grouped_worklist_source_m_tile": 128,
        "tcgen05_cluster_m": 1,
        "tcgen05_cluster_n": 1,
        "tcgen05_ab_stages": 3,
        REGISTERS: False,
    }
    repaired = []
    for model in (None, "non_persistent", "static_persistent", "clc_persistent"):
        sampled = helion.Config.from_dict(
            flat_worklist | ({} if model is None else {MODEL: model})
        )
        with bound.env:
            config = generator.unflatten(generator.flatten(sampled))
            assert config["pid_type"] == "persistent_interleaved", model
            assert config[MODEL] == "static_persistent", model
            assert config["tcgen05_grouped_mode"] == "worklist_nm"
            assert config.block_sizes == [256, 128, 64]
            assert config[REGISTERS] is False, model
            assert spec.normalized_config(config) == config
        repaired.append(config)
        # A config that names the flat grid itself is not repaired.
        with pytest.raises((InvalidConfig, BackendUnsupported)):
            bound.to_code(sampled)
    # Every sample is the one static-persistent worklist.
    assert all(config == repaired[0] for config in repaired)
    assert "'worklist_metadata': True" in bound.to_code(repaired[0])
    with pytest.raises(BackendUnsupported, match="persistent_pid"):
        bound.to_code(helion.Config.from_dict(flat_worklist))
    # So is a CLC sample that sits on the persistent pid type already.
    persistent_clc = helion.Config.from_dict(
        flat_worklist | {"pid_type": "persistent_interleaved", MODEL: "clc_persistent"}
    )
    with bound.env:
        assert generator.unflatten(generator.flatten(persistent_clc)) == repaired[0]
    # This kernel has device split sizes: codegen refuses runtime-direct on
    # any of its configs. Its flat fields hold no runtime-direct, so the
    # request reaches the repair through ``normalize`` on a config that
    # carries it, and such a sample is the same worklist again.
    assert DIRECT not in spec._flat_fields()

    def normalized(**options: object) -> dict[str, object]:
        config = deepcopy(flat_worklist) | options
        with bound.env:
            spec.normalize(config, _fix_invalid=True)
        return config

    static = normalized(**{MODEL: "static_persistent"})
    assert static["pid_type"] == "persistent_interleaved"
    assert static[REGISTERS] is False and DIRECT not in static
    for pid in ("flat", "persistent_interleaved"):
        for model in ("static_persistent", "clc_persistent"):
            direct = normalized(**{"pid_type": pid, MODEL: model, DIRECT: True})
            assert direct == static, (pid, model)
    # (the explicit request, without the register policy it also rules out)
    explicit = {key: value for key, value in static.items() if key != REGISTERS}
    with pytest.raises(BackendUnsupported, match="runtime-direct was explicitly"):
        bound.to_code(helion.Config.from_dict(explicit | {DIRECT: True}))
    # Under the persistent worker the one-CTA sample keeps the worklist's
    # logical 256x128 tile and the ring it sampled, here six stages. (Left on
    # the flat grid, it was cut to 128 rows and a three-stage ring.)
    deep = helion.Config.from_dict(flat_worklist | {"tcgen05_ab_stages": 6})
    with bound.env:
        config = generator.unflatten(generator.flatten(deep))
        assert config["pid_type"] == "persistent_interleaved"
        assert config.block_sizes == [256, 128, 64]
        assert config["tcgen05_ab_stages"] == 6
        assert spec.normalized_config(config) == config


def test_sampled_nm_worklist_drops_epilogue_rounds() -> None:
    """Epilogue rounds are searched where the transposed row-union profile is
    reachable, and an N,M worklist without the output shift cannot store in
    rounds (its store bounds each segment's rows): the sample keeps its
    worklist and loses the rounds, and the explicit config is refused with
    the reason instead of reaching the store lowering."""
    bound, args = _bound(1)
    spec = bound.config_spec
    generator = _search(bound, args).config_gen
    rounds = "tcgen05_epi_round_subtiles"
    assert rounds in spec._flat_fields()
    seed = next(
        seed
        for seed in spec.compiler_seed_configs
        if seed.get("tcgen05_grouped_mode") == "worklist_nm"
        and seed.get("tcgen05_grouped_d_shift") is not True
        and seed.get("tcgen05_c_stages", 2) == 2
    )
    sampled = helion.Config.from_dict(seed.config | {rounds: 2})
    with bound.env:
        config = generator.unflatten(generator.flatten(sampled))
        assert rounds not in config.config
        assert config == generator.unflatten(generator.flatten(seed))
        with pytest.raises(InvalidConfig, match="tcgen05_grouped_d_shift=True"):
            spec.normalized_config(sampled)
    # A weight all groups share launches on the N,M route alone: the binding
    # has no M,N seed.
    assert not any(
        seed.get("tcgen05_grouped_worklist_orientation") == "mn"
        for seed in spec.compiler_seed_configs
    )
    # The M,N worklist of transposed weights of a group each has no output
    # shift either: a config of one of its seeds with rounds is refused for
    # the same reason, and a repair drops the rounds.
    a = torch.empty((2560, 512), dtype=torch.bfloat16)
    transposed = torch.empty((8, 512, 512), dtype=a.dtype).transpose(1, 2)
    # (32-bit row indices: the M,N seeds on such weights are a held bind's,
    # and no bind is held under 64-bit ones)
    grouped = helion.kernel(
        plain_fresh.fn,
        backend="cute",
        static_shapes=True,
        fast_math=False,
        index_dtype=torch.int32,
    ).bind((a, transposed, torch.arange(9) * 320))
    spec = grouped.config_spec
    assert spec.tcgen05.grouped_device_rhs_n_major
    seed = next(
        seed
        for seed in spec.compiler_seed_configs
        if seed.get("tcgen05_grouped_worklist_orientation") == "mn"
        and seed.get("tcgen05_c_stages", 2) == 2
    )
    assert seed.get("tcgen05_grouped_d_shift") is not True
    asked = seed.config | {rounds: 2}
    with grouped.env:
        with pytest.raises(InvalidConfig, match="tcgen05_grouped_d_shift=True"):
            spec.normalized_config(helion.Config.from_dict(asked))
        spec.normalize(asked, _fix_invalid=True)
    assert rounds not in asked


@pytest.mark.parametrize("shape", (0, 1))
def test_each_class_of_initial_rows_renders(shape: int) -> None:
    """The search's initial population (seeds and random samples) spends no
    candidate on a class of configs that codegen refuses: one row of every
    combination of grouped mode, pid type, CTA pair, source tile, orientation,
    output shift and epilogue rounds renders. The draw is seeded, as a search
    seeds it (``BaseSearch._prepare``): its 107 rows hold 63 worklists at the
    smaller shape and 66 at the larger one. Without the search's repairs 38
    and 39 of those were worklists on a flat grid, 22 of the 39 with epilogue
    rounds on an unshifted N,M worklist as well; codegen refuses them all."""
    bound, args = _bound(shape, index_dtype=torch.int32)
    search = _search(bound, args)
    rng_state = random.getstate()
    try:
        random.seed(2026091459)
        with bound.env:
            rows = search._generate_initial_population_flat()
            configs = [search.config_gen.unflatten(row) for row in rows]
    finally:
        random.setstate(rng_state)
    assert len(configs) >= 100
    classes: dict[tuple[object, ...], helion.Config] = {}
    for config in configs:
        key = tuple(
            config.get(name)
            for name in (
                "tcgen05_grouped_mode",
                "pid_type",
                "tcgen05_cluster_m",
                "tcgen05_grouped_worklist_source_m_tile",
                "tcgen05_grouped_worklist_orientation",
                "tcgen05_grouped_d_shift",
                "tcgen05_epi_round_subtiles",
            )
        )
        classes.setdefault(key, config)
    modes = {key[0] for key in classes}
    assert modes == {None, "worklist_nm"}
    assert not any(key[:2] == ("worklist_nm", "flat") for key in classes)
    for config in classes.values():
        bound.to_code(config)


def test_bad_mode_and_repaired_geometry_do_not_count_as_coverage() -> None:
    bound, args = _bound(
        cute_segmented_matmul_tiling=True,
        autotune_config_overrides={"tcgen05_cluster_m": 2},
    )
    search = _search(bound, args)
    (group,) = (
        candidate
        for candidate in bound.config_spec.compiler_coverage_groups
        if candidate.key == KEY
    )
    malformed = group.witnesses[0].carrier
    malformed.config[KEY] = "unknown"
    with pytest.raises((InvalidConfig, ValueError)):
        search.config_gen.strict_config_pair(malformed)
    with bound.env:
        search._generate_initial_population_flat()
    assert not any(
        entry.effective is not None
        and entry.effective.get(KEY) in ("fixed_tma_dense", "fixed_tma_dense_local")
        and entry.outcome in ("added", "already_present")
        for entry in search.compiler_coverage_outcomes
    )
