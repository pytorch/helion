from __future__ import annotations

import ast
from copy import deepcopy
import itertools
import random
from typing import TYPE_CHECKING
from typing import cast
from unittest.mock import patch

import numpy as np
import pytest
import torch

from test.test_cute_resident_serial_row_seeds import _bind
from test.test_cute_resident_serial_row_seeds import _cpu_only  # noqa: F401
from test.test_cute_resident_serial_row_seeds import (
    _initial_population_with_legacy_prefix,
)

import helion
from helion._compiler.autotuner_heuristics import compiler_seed_configs
from helion._compiler.cute.autotune.heuristics.cute_resident_reductions import (
    CuteResidentReductionHeuristic,
)
from helion._compiler.cute.autotune.search_surface import host_sum_choices
from helion._testing.cute_resident_reductions import _FEATURES
from helion._testing.cute_resident_reductions import _rewrite
from helion._testing.cute_resident_reductions import _run_pipeline
from helion._testing.cute_resident_reductions import _source
from helion._testing.cute_resident_reductions import staged_tensors
from helion.autotuner.config_generation import ConfigGeneration

pytestmark = pytest.mark.cpu_only

if TYPE_CHECKING:
    from helion.runtime.kernel import BoundKernel


KEY = "cute_reduction_pipeline_depth"
VALUES = "cute_reduction_row_values"
LOADS = "cute_reduction_repeated_loads"


def _family(bound: BoundKernel) -> list[helion.Config]:
    assert bound.host_function is not None
    with bound.env:
        return CuteResidentReductionHeuristic.pipeline_depth_seed_configs(
            bound.env, bound.host_function.device_ir
        )


# The ring's edges come from all three of depth, rows a group and rows: no row,
# fewer groups than slots, a partial last group, and rings that go around more
# than once.  Those three stay a full product; the width of a load and where the
# row's own values wait are independent of the ring, and take turns.
_RINGS = tuple(
    (depth, rows, group_rows, *loads)
    for (depth, rows, group_rows), loads in zip(
        itertools.product((2, 4), (0, 1, 2, 3, 4, 5, 7, 13, 17), (1, 2, 4)),
        itertools.cycle(itertools.product((1, 4), ("register", "stage"))),
        strict=False,
    )
)


@pytest.mark.parametrize("depth,rows,group_rows,width,row_values", _RINGS)
def test_pipeline_depth_preserves_carries_masks_and_copy_lifetimes(
    depth: int, rows: int, group_rows: int, width: int, row_values: str
) -> None:
    source = _rewrite(
        _source(rows=rows, width=width),
        width=width,
        group_rows=group_rows,
        pipelined=True,
        pipeline_depth=depth,
        row_values=row_values,
    )
    assert "resident_state" in source
    assert ("resident_row_ahead" in source) is (row_values == "register")
    _run_pipeline(source, rows, depth, group_rows)


def test_async_model_detects_an_incomplete_current_group() -> None:
    source = _rewrite(_source(rows=7), pipelined=True, pipeline_depth=4)
    wrong_wait = source.replace("cp_async_wait_group(3)", "cp_async_wait_group(4)")
    assert wrong_wait != source
    with pytest.raises(AssertionError):
        _run_pipeline(wrong_wait, 7, 4, 1)


@pytest.mark.parametrize("group_rows", (1, 2, 4))
@pytest.mark.parametrize("begin", (-(2**31), 2**31 - 8))
def test_pipeline_depth_keeps_original_int32_endpoints(
    group_rows: int, begin: int
) -> None:
    end = begin + 7
    source = _source(rows=7).replace(
        "range(cutlass.Int32(0), cutlass.Int32(7))",
        f"range(cutlass.Int32({begin}), cutlass.Int32({end}))",
    )
    source = source.replace(
        "cutlass.Int32(row)", f"(cutlass.Int32(row) - cutlass.Int32({begin}))"
    )
    rewritten = _rewrite(
        source, group_rows=group_rows, pipelined=True, pipeline_depth=4
    )
    assert "resident_state" in rewritten
    with np.errstate(over="raise", invalid="raise"):
        _run_pipeline(rewritten, 7, 4, group_rows)


@pytest.mark.parametrize("row_values", ("stage", "register"))
@pytest.mark.parametrize("group_rows", (1, 2, 4))
def test_pipeline_budget_accounts_for_every_slot_and_reduction_scratch(
    group_rows: int, row_values: str
) -> None:
    # Two rows, and the row's own two values unless registers hold them, each in an
    # allocation on 16 bytes.  Rows of 20 values are 80 bytes and lie one behind the
    # other as well: a copy of 16 bytes can start at each.  One thread needs no
    # scratch for its two sums, but "serial" allocates it.
    own = ["mean", "scale"] if row_values == "stage" else []
    for depth, features, schedule in itertools.product(
        (2, 4), (_FEATURES, 20), ("batched", "serial")
    ):
        slots = depth * group_rows
        row, value = slots * features * 4, -(-slots * 4 // 16) * 16
        scratch = group_rows * 2 * 4 if schedule == "serial" else 0
        for budget, staged in (
            (row - 1, []),
            (row, ["x"]),
            (2 * row - 1, [*own, "x"]),
            (2 * row, ["dy", "x"]),
            (2 * row + 2 * value - 1, ["dy", *own[:1], "x"]),
            (2 * row + 2 * value, ["dy", *own, "x"]),
        ):
            source = _rewrite(
                _source(rows=7, features=features),
                features=features,
                group_rows=group_rows,
                pipelined=True,
                pipeline_depth=depth,
                row_values=row_values,
                row_schedule=schedule,
                shared_memory_budget=budget + scratch,
            )
            assert sorted(staged_tensors(source)) == staged
            assert ("resident_state" in source) is bool(staged)


@pytest.mark.parametrize("rows", [0, 7])
@pytest.mark.parametrize("limit", ["static_memory_limit", "shared_memory_budget"])
def test_the_memory_of_a_target_holds_for_a_stage_that_is_kept(
    rows: int, limit: str
) -> None:
    # Two slots of 16 values. The compiler drops the stage of a loop without a row.
    row = 2 * _FEATURES * 4
    for size, staged in ((row, True), (row - 1, rows == 0)):
        source = _rewrite(_source(rows=rows), pipelined=True, **{limit: size})
        assert ("resident_state" in source) is staged


def test_depth_does_not_bypass_effect_alignment_or_alias_proofs() -> None:
    for kwargs in ({"disjoint": False}, {"alignment": 2}):
        source = _rewrite(_source(), pipelined=True, pipeline_depth=4, **kwargs)
        assert "resident_state" not in source
    original = _source().replace(
        "old_carry = carry", "old_carry = carry\n        opaque(x)"
    )
    source = _rewrite(original, pipelined=True, pipeline_depth=4)
    assert ast.dump(ast.parse(source)) == ast.dump(ast.parse(original))
    for depth in (False, True, 0, 1, 3, 8, "4", None):
        source = _rewrite(_source(), pipelined=True, pipeline_depth=cast("int", depth))
        assert "resident_state" not in source


def test_depth_config_default_validation_and_inactive_repair() -> None:
    assert helion.Config().cute_reduction_pipeline_depth == 2
    assert KEY not in helion.Config()
    assert helion.Config(cute_reduction_pipeline_depth=4)[KEY] == 4
    bound, _args = _bind(64, 4096, kind="layer", dtype=torch.bfloat16)
    seed = _family(bound)[0]
    spec = bound.config_spec
    for depth in (False, True, 0, 1, 3, 8, "4", None):
        with pytest.raises(helion.exc.InvalidConfig, match="pipeline depth"):
            spec.normalize(deepcopy(seed.config) | {KEY: depth})
    # Public optional arguments use None to mean omitted; raw dictionaries
    # passed directly to strict normalization must contain actual integers.
    assert KEY not in spec.normalized_config(seed.config | {KEY: None})
    for schedule in ("scalar", "resident"):
        config = helion.Config.from_dict(
            seed.config | {"cute_reduction_schedule": schedule}
        )
        with pytest.raises(helion.exc.InvalidConfig, match="pipeline depth 4"):
            spec.normalize(config)
        spec.normalize(config, _fix_invalid=True)
        assert config[KEY] == 2
    legacy = helion.Config.from_dict({k: v for k, v in seed.items() if k != KEY})
    assert KEY not in spec.normalized_config(legacy)
    with (
        patch.object(spec, "cute_resident_reduction_blocks", set()),
        pytest.raises(helion.exc.InvalidConfig, match="static serial-row sums"),
    ):
        spec.normalized_config(helion.Config.from_dict({KEY: 4}))


def test_row_values_config_default_validation_and_seeds() -> None:
    """A config that omits the option keeps the row's own values in the
    stage, and the code it had; it is offered where the row loop loads one."""
    assert VALUES not in helion.Config()
    bound, _args = _bind(64, 4096, kind="layer", dtype=torch.bfloat16)
    spec = bound.config_spec
    seeds = [
        seed
        for seed in spec.compiler_seed_configs
        if seed.config.get("cute_reduction_schedule") == "pipelined"
        and not seed.config.get("cute_reduction_row_schedule")
    ]
    # At either depth they load into registers.
    assert {(seed.config.get(KEY, 2), seed.config.get(VALUES)) for seed in seeds} == {
        (2, "register"),
        (4, "register"),
    }
    register = next(seed for seed in seeds if VALUES in seed.config)
    omitted = helion.Config.from_dict(
        {k: v for k, v in register.items() if k != VALUES}
    )
    assert VALUES not in spec.normalized_config(omitted)
    code = bound.to_code(omitted)
    assert "resident_row_ahead" not in code
    for tensor in ("mean", "rstd"):
        assert f"_cute_resident_copy_async({tensor}," in code
        assert f"_cute_resident_copy_async({tensor}," not in bound.to_code(register)
    named = helion.Config.from_dict(omitted.config | {VALUES: "stage"})
    _header, _line, body = bound.to_code(named).partition("@cute.kernel")
    assert body and body == code.partition("@cute.kernel")[2]
    for value in ("gmem", True, 1):
        with pytest.raises(helion.exc.InvalidConfig, match="row values"):
            spec.normalize(deepcopy(register.config) | {VALUES: value})
    resident = helion.Config.from_dict(
        register.config | {"cute_reduction_schedule": "resident"}
    )
    with pytest.raises(helion.exc.InvalidConfig, match="pipelined schedule"):
        spec.normalize(resident)
    spec.normalize(resident, _fix_invalid=True)
    assert VALUES not in resident
    with patch.object(spec, "cute_resident_row_values", False):
        assert VALUES not in spec._flat_fields()
        with pytest.raises(helion.exc.InvalidConfig, match="of the row's own"):
            spec.normalize(deepcopy(register.config))
    assert VALUES in spec._flat_fields()


def test_repeated_loads_config_default_validation_and_seeds() -> None:
    """A config that omits the option loads RMSNorm's weight for each row, as
    it did before; the seeds load it once.  LayerNorm's example loads its weight
    ahead of the rows itself and has no use for the option."""
    assert LOADS not in helion.Config()
    bound, _args = _bind(64, 4096, kind="layer", dtype=torch.bfloat16)
    assert LOADS not in bound.config_spec._flat_fields()
    bound, _args = _bind(64, 4096, kind="rms", dtype=torch.bfloat16)
    spec = bound.config_spec
    seeds = [
        seed
        for seed in spec.compiler_seed_configs
        if seed.config.get("cute_reduction_schedule") in ("pipelined", "resident")
        and not seed.config.get("cute_reduction_row_schedule")
    ]
    assert seeds and {seed.config.get(LOADS) for seed in seeds} == {"block"}
    omitted = helion.Config.from_dict({k: v for k, v in seeds[0].items() if k != LOADS})
    assert LOADS not in spec.normalized_config(omitted)

    def in_rows(config: helion.Config) -> bool:
        parts = bound.to_code(config).split("for resident_row_group", 1)
        ahead, rows = ("_load_vector(weight," in part for part in parts)
        assert ahead is not rows
        return rows

    assert in_rows(omitted) and not in_rows(seeds[0])
    for value in ("register", True, 1):
        with pytest.raises(helion.exc.InvalidConfig, match="repeated loads"):
            spec.normalize(deepcopy(seeds[0].config) | {LOADS: value})
    scalar = helion.Config.from_dict(
        {k: v for k, v in seeds[0].items() if k != VALUES}
        | {"cute_reduction_schedule": "scalar"}
    )
    with pytest.raises(helion.exc.InvalidConfig, match="repeated loads"):
        spec.normalize(scalar)
    spec.normalize(scalar, _fix_invalid=True)
    assert LOADS not in scalar


def test_the_search_leaves_the_pipeline_from_a_seed_with_row_values_in_registers() -> (
    None
):
    """Another schedule reads no row values ahead: a neighbor of the seed takes
    the option's default with it, rather than be refused."""
    bound, _args = _bind(64, 4096, kind="layer", dtype=torch.bfloat16)
    spec = bound.config_spec
    seed = next(seed for seed in spec.compiler_seed_configs if VALUES in seed.config)
    with bound.env:
        generation = ConfigGeneration(spec)
        flat, normalized = generation.canonicalize_flat(generation.flatten(seed))
        assert normalized[VALUES] == "register"
        assert normalized in [
            config for _flat, config in generation.seed_flat_config_pairs()
        ]
        (schedule,) = generation._key_to_flat_indices["cute_reduction_schedule"][0]
        for value in ("scalar", "resident", "pipelined"):
            trial = flat.copy()
            trial[schedule] = value
            canonical, config = generation.canonicalize_flat(trial)
            assert config["cute_reduction_schedule"] == value
            assert config.config.get(VALUES, "stage") == (
                "register" if value == "pipelined" else "stage"
            )
            assert generation.unflatten(canonical.copy()) == config
        neighbors = generation.coordinate_neighbor_projections(
            generation.flatten(normalized)
        )
        for key, values in (
            ("cute_reduction_schedule", {"scalar", "resident"}),
            (VALUES, {"stage"}),
        ):
            assert values <= {
                row.to_value
                for row in neighbors
                if row.key == key and row.config is not None
            }


def test_old_seed_prefix_default_and_owned_lists_are_preserved() -> None:
    bound, _args = _bind(64, 4096, kind="layer", dtype=torch.bfloat16)
    assert bound.host_function is not None
    spec = bound.config_spec
    family = _family(bound)
    # One seed per tail choice and coarse tile (the host's sums, the two
    # helper layouts and the kernel's own sum): the lattice's sixteen rows
    # and, for 64 rows on a 128-SM device, the occupancy seed's four.
    tails = list(host_sum_choices(spec))
    assert tails == ["off", "mapped", "narrow", "epilogue"]
    assert len(family) % len(tails) == 0
    assert [seed["cute_host_paired_sum"] for seed in family] == tails * (
        len(family) // len(tails)
    )
    current = deepcopy(spec.compiler_seed_configs)
    promoted = deepcopy(spec.compiler_default_config)
    with bound.env:
        default = spec.default_config()
        with patch.object(
            CuteResidentReductionHeuristic,
            "pipeline_depth_seed_configs",
            return_value=[],
        ):
            old = compiler_seed_configs(bound.env, bound.host_function.device_ir)
        assert spec.default_config() == default
        assert spec.compiler_default_config == promoted
    # The later local-tree overlay preserves the complete depth-family prefix.
    current = [
        seed
        for seed in current
        if not seed.config.get("cute_reduction_local_tree")
        and not seed.config.get("cute_reduction_row_schedule")
    ]
    old = [
        seed
        for seed in old
        if not seed.config.get("cute_reduction_local_tree")
        and not seed.config.get("cute_reduction_row_schedule")
    ]
    assert current == [*old, *family]
    assert all(KEY not in seed for seed in old)
    first = deepcopy(family[0])
    family[1].config["num_threads"][0] = 7
    assert family[0] == first and family[2].config["num_threads"][0] != 7


def test_depth_survives_flat_random_biased_and_neighbor_routes() -> None:
    bound, _args = _bind(64, 4096)
    spec = bound.config_spec
    seed = _family(bound)[0]
    with bound.env:
        generation = ConfigGeneration(spec)
        flat, normalized = generation.strict_config_pair(seed)
        assert generation.unflatten(flat.copy()) == normalized
        schedule_index = generation._key_to_flat_indices["cute_reduction_schedule"][0][
            0
        ]
        depth_index = generation._key_to_flat_indices[KEY][0][0]
        for schedule in ("scalar", "resident", "pipelined"):
            trial = flat.copy()
            trial[schedule_index], trial[depth_index] = schedule, 4
            canonical, config = generation.canonicalize_flat(trial)
            assert config[KEY] == (4 if schedule == "pipelined" else 2)
            assert generation.unflatten(canonical.copy()) == config
        for seed_value in range(8):
            random.seed(seed_value)
            for trial in (
                generation.random_config(),
                generation.unflatten(generation.biased_random_flat()),
            ):
                flat, config = generation.canonicalize_flat(generation.flatten(trial))
                assert generation.unflatten(flat.copy()) == config
                assert config[KEY] in (2, 4)
                assert (
                    config[KEY] == 2 or config["cute_reduction_schedule"] == "pipelined"
                )
        neighbors = generation.coordinate_neighbor_projections(
            generation.flatten(normalized)
        )
        assert any(
            row.key == KEY and row.to_value == 2 and row.config is not None
            for row in neighbors
        )
        for depth in (2, 4):
            explicit = ConfigGeneration(
                spec, overrides={KEY: depth, "cute_reduction_schedule": "pipelined"}
            )
            flat, config = explicit.strict_config_pair(seed)
            assert config[KEY] == depth
            assert explicit.unflatten(flat.copy()) == config


def test_full_lfbo_initial_population_receives_deep_pipeline_seeds() -> None:
    bound, args = _bind(64, 4096, kind="layer", dtype=torch.bfloat16)
    family = _family(bound)
    search, delivered = _initial_population_with_legacy_prefix(bound, args, 2026092811)
    for seed in family:
        _flat, normalized = search.config_gen.strict_config_pair(seed)
        assert normalized in delivered and normalized[KEY] == 4


@pytest.mark.parametrize(
    "kind,dtype,static,rows,columns",
    [
        ("layer", torch.bfloat16, True, 4096, 4096),
        ("layer", torch.float16, False, 17, 512),
        ("rms", torch.float16, True, 17, 2048),
        ("rms", torch.float32, False, 17, 1024),
    ],
)
def test_ordinary_codegen_preserves_host_abi_and_compute(
    kind: str, dtype: torch.dtype, static: bool, rows: int, columns: int
) -> None:
    bound, _args = _bind(rows, columns, kind=kind, static=static, dtype=dtype)
    family = _family(bound)
    assert family
    # The last seed whose sums stay on the host: a kernel that sums its own
    # partial rows allocates a flag that no depth doubles.
    seed = [
        seed
        for seed in family
        if seed.config.get("cute_host_paired_sum", "off") != "epilogue"
    ][-1]
    codes = [
        bound.to_code(helion.Config.from_dict(seed.config | {KEY: depth}))
        for depth in (2, 4)
    ]
    trees = [ast.parse(code) for code in codes]
    hosts = [
        [
            ast.dump(node)
            for node in tree.body
            if isinstance(node, ast.FunctionDef) and not node.decorator_list
        ]
        for tree in trees
    ]
    assert hosts[0] and hosts[0] == hosts[1]
    kernels = [
        next(
            node
            for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name.startswith("_helion_")
        )
        for tree in trees
    ]
    assert ast.dump(kernels[0].args) == ast.dump(kernels[1].args)
    loops = [
        next(
            node
            for node in kernel.body
            if isinstance(node, ast.For)
            and isinstance(node.target, ast.Name)
            and node.target.id == "resident_row_group"
        )
        for kernel in kernels
    ]
    # What the rows compute, from the barrier behind the stage's wait to the
    # one ahead of the next group's copies.
    computes = []
    for loop in loops:
        dumps = [ast.unparse(statement) for statement in loop.body]
        first, *_rest, last = (
            index
            for index, text in enumerate(dumps)
            if text == "cute.arch.sync_threads()"
        )
        assert last - first > 2
        computes.append(dumps[first:last])
    assert computes[0] == computes[1]
    assert "cp_async_wait_group(1)" in codes[0]
    assert "cp_async_wait_group(3)" in codes[1]
    for code in codes:
        assert "cp_async_wait_group(0)" in code
        assert "block=(128, 1, 1)" in code
        assert "_cute_resident_copy_async" in code
    allocation_sizes = []
    for kernel in kernels:
        allocation_sizes.append(
            [
                ast.literal_eval(node.args[1])
                for node in ast.walk(kernel)
                if isinstance(node, ast.Call)
                and ast.unparse(node.func) == "cute.arch.alloc_smem"
            ]
        )
    assert allocation_sizes[1] == [2 * size for size in allocation_sizes[0]]


@pytest.mark.parametrize("columns", (32, 256, 513, 1025))
def test_unmatched_feature_lattice_has_no_deeper_seed(columns: int) -> None:
    bound, _args = _bind(17, columns)
    assert not _family(bound)


def test_disabling_heuristics_keeps_explicit_depth_support() -> None:
    bound, _args = _bind(17, 1024, disable_autotuner_heuristics=True)
    assert not bound.config_spec.compiler_seed_configs
    assert "cp_async_wait_group(3)" in bound.to_code(_family(bound)[0])
