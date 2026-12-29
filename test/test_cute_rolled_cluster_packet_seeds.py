from __future__ import annotations

import ast
import random
from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest
import torch

from test.test_cute_bounded_cache_codegen import _cpu_target
from test.test_cute_full_chunk_row_seeds import bind
from test.test_cute_full_chunk_row_seeds import column_sum
from test.test_cute_full_chunk_row_seeds import normalize_rows

import helion
from helion._compiler.autotuner_heuristics import compiler_seed_specialization_facts
from helion._compiler.compile_environment import HELION_STATIC_DIMS_ATTR
from helion._compiler.cute.autotune.heuristics.cute_rolled_cluster_packet import (
    CuteRolledClusterPacketHeuristic,
)
from helion._compiler.cute.prefetch_reduction_packets import _containers
from helion._testing import cpu_render_target
from helion._testing.cute_codegen import forbid_native_compile
from helion._testing.cute_codegen import without_packed_register_row_twins
from helion._testing.cute_codegen import without_unrolled_masked_row_seeds
from helion.autotuner.config_fragment import EnumFragment
from helion.autotuner.config_generation import ConfigGeneration
from helion.autotuner.effort_profile import get_effort_profile
import helion.language as hl

pytestmark = pytest.mark.cpu_only

if TYPE_CHECKING:
    from collections.abc import Iterator

    from helion.runtime.kernel import BoundKernel


@pytest.fixture(autouse=True)
def cpu_only() -> Iterator[None]:
    initialized = torch.cuda.is_initialized()
    with _cpu_target(), forbid_native_compile() as native:
        yield
        assert all(mock.call_count == 0 for mock in native)
    assert torch.cuda.is_initialized() == initialized


def _seeds(bound: BoundKernel) -> list[helion.Config]:
    with bound.env:
        return CuteRolledClusterPacketHeuristic._cluster_seed_configs(
            bound.env, bound.host_function.device_ir
        )


def _fused_rows(
    x: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    m, n = x.size()
    output = torch.empty_like(x)
    residual_out = torch.empty_like(x)
    for rows in hl.tile(m):
        value = x[rows, :].to(torch.float32) + residual[rows, :].to(torch.float32)
        scale = torch.rsqrt(torch.mean(value * value, -1) + 1e-6)
        output[rows, :] = (value * scale[:, None] * weight[:].to(torch.float32)).to(
            x.dtype
        )
        residual_out[rows, :] = value.to(x.dtype)
    return output, residual_out


def _fixed_unit_jagged_row_sum(
    data: torch.Tensor, offsets: torch.Tensor
) -> torch.Tensor:
    rows, columns = offsets.size(0) - 1, offsets.size(1)
    output = torch.empty((rows, columns), dtype=data.dtype, device=data.device)
    for row, column in hl.tile([rows, columns], block_size=[1, 1]):
        starts = offsets[row, column]
        ends = offsets[row.index + 1, column]
        lengths = ends - starts
        acc = hl.zeros([row, column], dtype=data.dtype)
        for jagged in hl.jagged_tile(lengths):
            indices = starts[:, :, None] + jagged.index[None, None, :]
            acc += data[indices].sum(dim=2)
        output[row, column] = acc
    return output


def test_fixed_unit_jagged_row_declines_before_scalar_extent_specialization() -> None:
    kernel = helion.kernel(
        _fixed_unit_jagged_row_sum, backend="cute", config={"block_sizes": [4]}
    )
    args = (
        torch.arange(9, dtype=torch.float32),
        torch.tensor([[0, 1], [3, 1], [4, 6], [8, 9]]),
    )
    with patch.object(
        CuteRolledClusterPacketHeuristic, "get_seed_configs", return_value=[]
    ):
        control = kernel._bind_isolated(args)
    bound = kernel._bind_isolated(args)
    spec = bound.config_spec
    row = spec.block_sizes[0].block_id
    assert bound.env.is_jagged_tile(row)
    assert bound.env.block_sizes[row].size is None
    assert not _seeds(bound)
    assert spec.compiler_seed_configs == control.config_spec.compiler_seed_configs
    assert spec.compiler_default_config == control.config_spec.compiler_default_config
    config = helion.Config(block_sizes=[4])
    assert bound.to_code(config) == control.to_code(config)


@pytest.mark.parametrize(
    "dtype,size", [(torch.bfloat16, 7168), (torch.float16, 6144), (torch.float32, 8196)]
)
def test_masked_packet_seeds_strictly_roundtrip_and_emit_cluster_prefetch(
    dtype: torch.dtype, size: int
) -> None:
    bound = bind(4, size, dtype)
    seeds = _seeds(bound)
    assert 0 < len(seeds) <= 16
    prefetch_sources = 0
    for seed in seeds:
        with bound.env:
            generation = ConfigGeneration(bound.config_spec)
            flat, effective = generation.strict_config_pair(seed)
            assert generation.strict_unflatten(flat) == effective == seed
        assert seed.config["cute_vector_widths"][0] == (
            4 if dtype == torch.float32 else 8
        )
        assert seed.config["cute_reduction_reloads"] == ["register_prefetch"]
        source = bound.to_code(seed)
        assert "_cute_grouped_reduce_cluster(" in source
        assert f"< {size}" in source
        prefetch_sources += "_consume_prefetch_" in source
        assert "_helion_cute_cluster_shape" in source
        kernel = next(
            node
            for node in ast.parse(source).body
            if isinstance(node, ast.FunctionDef)
            and any(
                ast.unparse(decorator) == "cute.kernel"
                for decorator in node.decorator_list
            )
        )
        classified = _containers(kernel.body, {})
        assert classified is not None and classified[2] <= 128
    assert prefetch_sources > 0


def test_exact_cluster_packet_slices_stay_unmasked() -> None:
    bound = bind(4, 8192, torch.bfloat16)
    seeds = _seeds(bound)
    assert seeds
    assert all("_cute_grouped_reduce_cluster(" in bound.to_code(seed) for seed in seeds)
    assert all("mask_1" not in bound.to_code(seed) for seed in seeds)


def test_full_fused_population_contains_both_packet_profiles() -> None:
    kernel = helion.kernel(
        _fused_rows,
        backend="cute",
        static_shapes=True,
        autotune_effort="full",
        autotune_initial_population_strategy="from_random",
        autotune_seed_configs=None,
    )
    args = (
        torch.empty((16, 7168), dtype=torch.bfloat16),
        torch.empty((16, 7168), dtype=torch.bfloat16),
        torch.empty(7168, dtype=torch.bfloat16),
    )
    bound = kernel._bind_isolated(args)
    spec = bound.config_spec
    seeds = _seeds(bound)
    assert len(seeds) == 10
    neutral = next(
        seed
        for seed in seeds
        if seed.num_threads == [1, 128]
        and seed.config["cute_cluster_n"] == 8
        and seed.config["cute_pdl"]
    )
    retained = next(
        seed
        for seed in seeds
        if seed.num_threads == [1, 256]
        and seed.config["cute_cluster_n"] == 4
        and not seed.config["cute_pdl"]
    )
    assert (
        neutral.reduction_loops == [1024]
        and neutral.config["cute_min_blocks_per_mp"] == 2
    )
    assert neutral.config["load_eviction_policies"] == [""] * 8
    assert (
        retained.reduction_loops == [2048]
        and retained.config["cute_min_blocks_per_mp"] == 1
    )
    # The rolled code lowers five loads (x and the residual, then all three
    # again in the second loop) into the first five slots and leaves the
    # last three unused.
    assert retained.config["load_eviction_policies"] == [
        "first",
        *["l2_last"] * 4,
        *[""] * 3,
    ]
    profile = get_effort_profile("full").pattern_search
    assert profile is not None and profile.initial_population_strategy == "from_random"
    with bound.env:
        generation = ConfigGeneration(spec)
        random.seed(152100)
        population = [
            generation.unflatten(flat)
            for flat in generation.random_population_flat(profile.initial_population)
        ]
        assert all(seed in population for seed in seeds)
    for seed in (neutral, retained):
        source = bound.to_code(seed)
        assert (
            "_consume_prefetch_" in source and "_cute_grouped_reduce_cluster(" in source
        )
    # The retained profile's first source, x, evicts first; the other loads
    # its rolled code lowers keep their lines.
    loads = {
        name: [line for line in source.splitlines() if f"({name}.iterator" in line]
        for name in ("x", "residual", "weight")
    }
    assert all(loads.values()), loads
    assert all("level1_eviction_priority='evict_first'" in line for line in loads["x"])
    assert all(
        "_cute_load_l2_evict_last(" in line
        for line in loads["residual"] + loads["weight"]
    )


# Pins this family after the older ones; the unrolled masked row's seeds,
# appended after every family, are pinned in their own module.
@without_unrolled_masked_row_seeds()
def test_legacy_seed_prefix_and_default_are_unchanged() -> None:
    # (the launch-bound twins of the register rows follow every family, this
    # one too: without them its seeds are the last)
    with without_packed_register_row_twins():
        with patch.object(
            CuteRolledClusterPacketHeuristic, "get_seed_configs", return_value=[]
        ):
            previous = bind(4, 7168, torch.bfloat16)
        current = bind(4, 7168, torch.bfloat16)
    old = previous.config_spec.compiler_seed_configs
    assert current.config_spec.compiler_seed_configs[: len(old)] == old
    assert len(current.config_spec.compiler_seed_configs) > len(old)
    with previous.env:
        default = previous.config_spec.default_config()
        reference = previous.config_spec.autotune_reference_config()
    with current.env:
        assert current.config_spec.default_config() == default
        assert current.config_spec.autotune_reference_config() == reference
    assert current.to_code(default) == previous.to_code(default)
    assert all(current.to_code(seed) == previous.to_code(seed) for seed in old)


@pytest.mark.parametrize("layout", ["strided", "row_stride"])
def test_non_packet_input_layouts_decline(layout: str) -> None:
    assert not _seeds(bind(4, 7168, torch.bfloat16, layout=layout))


def test_real_pointer_offsets_use_existing_alignment_cache_key() -> None:
    kernel = helion.kernel(normalize_rows, backend="cute", static_shapes=True)
    aligned = torch.empty((4, 7168), dtype=torch.bfloat16)
    offset = torch.empty(4 * 7168 + 1, dtype=torch.bfloat16)[1:].view(4, 7168)
    weight = torch.empty(7168, dtype=torch.bfloat16)
    aligned_bound = kernel.bind((aligned, weight))
    offset_bound = kernel.bind((offset, weight))
    assert aligned_bound is not offset_bound
    # Tracing may normalize FakeTensor storage offsets to zero. The existing
    # pointer-residue key owns real address admission, separately from these
    # geometry hints and their shape/stride specialization facts.
    assert _seeds(aligned_bound) and _seeds(offset_bound)


@pytest.mark.parametrize("dtype", [torch.int8, torch.float64])
def test_unsupported_dtypes_decline(dtype: torch.dtype) -> None:
    assert not _seeds(bind(4, 7168, dtype))


def test_dynamic_or_high_grid_rows_decline() -> None:
    assert not _seeds(bind(4, 7168, torch.bfloat16, static=False))
    assert not _seeds(bind(149, 7168, torch.bfloat16))


def _rows_beside_a_data_dependent_loop(
    x: torch.Tensor, offsets: torch.Tensor
) -> torch.Tensor:
    m, n = x.size()
    out = torch.empty_like(x)
    for tile_m in hl.tile(m, block_size=1):
        mean = x[tile_m, :].mean(dim=-1, keepdim=True)
        start = offsets[tile_m.begin]
        end = offsets[tile_m.begin + 1]
        for tile_k in hl.tile(start, end):
            out[tile_m, tile_k] = x[tile_m, tile_k] - mean
    return out


def test_a_loop_over_data_dependent_bounds_declines() -> None:
    # The fixed row tile leaves the loop over ``offsets``' bounds the sole
    # tunable block, which has no extent to seed a cluster by.
    bound = helion.kernel(
        _rows_beside_a_data_dependent_loop, backend="cute", static_shapes=True
    )._bind_isolated((torch.empty((8, 512)), torch.arange(0, 513, 64)))
    row = bound.config_spec.block_sizes[0].block_id
    assert bound.env.block_sizes[row].size is None
    assert not bound.env.is_jagged_tile(row)
    assert not _seeds(bound)


@pytest.mark.parametrize("reason", ["atomic", "indexed", "warp", "thread_domain"])
def test_side_effect_and_unreachable_thread_guards(reason: str) -> None:
    bound = bind(4, 7168, torch.bfloat16)
    spec = bound.config_spec
    ir = bound.host_function.device_ir
    if reason == "atomic":
        with patch.object(ir, "has_atomic_ops", return_value=True):
            assert not _seeds(bound)
    elif reason == "indexed":
        with patch.object(
            spec, "cute_indexed_reduction_block_ids", {spec.reduction_loops[0].block_id}
        ):
            assert not _seeds(bound)
    elif reason == "warp":
        with patch.object(spec, "max_reduction_threads", 32):
            assert not _seeds(bound)
    else:
        item = spec.num_threads.block_id_lookup(spec.reduction_loops[0].block_id)
        with patch.object(item, "_fragment", return_value=EnumFragment((0, 32, 64))):
            assert not _seeds(bound)


def test_noncanonical_and_non_full_slice_loads_decline() -> None:
    bound = helion.kernel(
        column_sum, backend="cute", static_shapes=True
    )._bind_isolated((torch.empty((4, 7168)),))
    assert not _seeds(bound)
    bound = bind(4, 7168, torch.bfloat16)
    ir = bound.host_function.device_ir
    graph = ir.graphs[ir.rolled_reductions[0].original_graph_id].graph
    node = next(
        node for node in graph.nodes if node.target is helion.language.memory_ops.load
    )
    original = node.args
    node.args = (node.args[0], [*node.args[1][:-1], slice(1, None)])
    try:
        assert not _seeds(bound)
    finally:
        node.args = original


def test_cache_budget_charges_all_original_loads_and_reserve() -> None:
    bound = bind(4, 7168, torch.bfloat16)
    with patch.object(
        CuteRolledClusterPacketHeuristic,
        "_load_metadata",
        return_value=(torch.bfloat16, 100, ()),
    ):
        assert not _seeds(bound)


def test_seed_cache_facts_are_local_to_the_fired_family() -> None:
    assert compiler_seed_specialization_facts("cute", ()) == frozenset()
    assert compiler_seed_specialization_facts(
        "cute", (CuteRolledClusterPacketHeuristic.name,)
    ) == frozenset({"device_num_sm", "input_tensor_metadata"})


def _registered(bound: BoundKernel) -> frozenset[str]:
    """The facts the family asks the binding's key for before it seeds."""
    with bound.env:
        return CuteRolledClusterPacketHeuristic.register_facts(
            bound.env, bound.host_function.device_ir
        )


def _key_facts(bound: BoundKernel) -> list[str]:
    """The compiler facts in the key of ``bound``."""
    return [
        extractor.fact for extractor in bound._compiler_seed_specialization_extractors
    ]


@pytest.mark.parametrize(
    "order", [(114, 132), (132, 114)], ids=["fewer-sms-first", "more-sms-first"]
)
def test_a_device_of_more_sms_binds_again_and_gets_the_seeds(
    order: tuple[int, int],
) -> None:
    """120 rows fit the SMs of a 132-SM device and not of a 114-SM one.  The
    binding is keyed on the SM count with or without the seeds, so in either
    order the second device binds for itself, and each device gets its
    binding again."""
    kernel = helion.kernel(
        _fused_rows, backend="cute", static_shapes=True, autotune_effort="none"
    )
    args = (
        torch.empty((120, 7168), dtype=torch.bfloat16),
        torch.empty((120, 7168), dtype=torch.bfloat16),
        torch.empty(7168, dtype=torch.bfloat16),
    )
    bounds = {}
    for num_sm in order:
        # The CPU arguments stand for a device's: ``Kernel.bind`` keys them
        # on that device's SM count (a CPU tensor's key has none).
        with cpu_render_target(
            fake_device_sm_count=num_sm,
            num_sm=num_sm,
            reduction_smem_budget_bytes=232448,
        ):
            bounds[num_sm] = kernel.bind(args)
            assert kernel.bind(args) is bounds[num_sm]
    assert bounds[114] is not bounds[132]
    clusters = {
        num_sm: [
            seed.config["cute_cluster_n"]
            for seed in bound.config_spec.compiler_seed_configs
            if seed.config.get("cute_cluster_n", 1) != 1
        ]
        for num_sm, bound in bounds.items()
    }
    name = CuteRolledClusterPacketHeuristic.name
    assert name not in bounds[114].config_spec.autotuner_heuristics
    assert clusters[114] == []
    assert name in bounds[132].config_spec.autotuner_heuristics
    assert len(clusters[132]) == 10
    for bound in bounds.values():
        assert "device_num_sm" in _key_facts(bound)


def _variant_rows(x: torch.Tensor, i: int) -> torch.Tensor:
    """Each row scaled to unit RMS: of ``x`` where ``i`` is 1, and of its
    even columns where ``i`` is 0, which are no contiguous rows for the
    packets to read."""
    source = (x[:, ::2], x)[hl.specialize(i)]
    out = torch.empty_like(source)
    for rows in hl.tile(source.size(0)):
        value = source[rows, :].to(torch.float32)
        scale = torch.rsqrt(torch.mean(value * value, -1) + 1e-6)
        out[rows, :] = (value * scale[:, None]).to(x.dtype)
    return out


def test_a_later_variant_of_a_signature_keys_on_the_sm_count() -> None:
    """The count joins the key whichever binding of a signature registers
    it.  The ``i=0`` variant, bound first, registers none; the ``i=1``
    variant, bound next on 114 SMs, whose 120 rows do not fit, does.  A
    132-SM device then binds ``i=1`` for itself, with the cluster seeds."""
    name = CuteRolledClusterPacketHeuristic.name
    kernel = helion.kernel(
        _variant_rows, backend="cute", static_shapes=True, autotune_effort="none"
    )
    x = torch.empty((120, 7168), dtype=torch.bfloat16)
    bounds = []
    for i, num_sm in ((0, 114), (1, 114), (1, 132)):
        with cpu_render_target(
            fake_device_sm_count=num_sm,
            num_sm=num_sm,
            reduction_smem_budget_bytes=232448,
        ):
            bounds.append(kernel.bind((x, i)))
    first, fewer, more = bounds
    assert _registered(first) == frozenset()
    assert _registered(fewer) == {"device_num_sm"}
    assert name not in fewer.config_spec.autotuner_heuristics
    assert more is not fewer
    assert name in more.config_spec.autotuner_heuristics
    assert (
        sum(
            seed.config.get("cute_cluster_n", 1) != 1
            for seed in more.config_spec.compiler_seed_configs
        )
        == 10
    )


def test_a_row_keys_on_the_sm_count_by_the_gates_before_its_seeds() -> None:
    """The count is registered by the two gates the seed lists start with:
    149 rows, which get the seeds on a device of 149 SMs, are keyed on a
    device of 148, and so is a row no SM count seeds (no chunk of 1024 fp16
    elements fills the vectors of 128 threads).  A row the packets cannot
    read (fp64, a strided row, a symbolic extent) is not, nor is any row
    with the heuristics disabled.  Only the SM count is asked for."""
    name = CuteRolledClusterPacketHeuristic.name
    for bound in (bind(149, 7168, torch.bfloat16), bind(4, 1024, torch.float16)):
        assert name not in bound.config_spec.autotuner_heuristics
        assert _registered(bound) == {"device_num_sm"}
        assert "device_num_sm" in _key_facts(bound)
    fired = bind(4, 7168, torch.bfloat16)
    assert name in fired.config_spec.autotuner_heuristics
    assert _registered(fired) == {"device_num_sm"}
    assert "device_num_sm" in _key_facts(fired)
    unseeded = helion.kernel(
        normalize_rows,
        backend="cute",
        static_shapes=True,
        disable_autotuner_heuristics=True,
    )._bind_isolated(
        (
            torch.empty((149, 7168), dtype=torch.bfloat16),
            torch.empty(7168, dtype=torch.bfloat16),
        )
    )
    for bound in (
        unseeded,
        bind(149, 7168, torch.float64),
        bind(149, 7168, torch.bfloat16, layout="strided"),
        bind(149, 7168, torch.bfloat16, static=False),
    ):
        assert name not in bound.config_spec.autotuner_heuristics
        assert _registered(bound) == frozenset()
        assert "device_num_sm" not in _key_facts(bound)


def _viewed_rows(flat: torch.Tensor) -> torch.Tensor:
    """Each of 149 rows of 7168 elements, viewed at a literal width in a
    flat input, scaled to unit RMS."""
    x = flat.as_strided((149, 7168), (7168, 1), 0)
    out = torch.empty_like(x)
    for rows in hl.tile(149):
        value = x[rows, :].to(torch.float32)
        scale = torch.rsqrt(torch.mean(value * value, -1) + 1e-6)
        out[rows, :] = (value * scale[:, None]).to(x.dtype)
    return out


def test_a_dynamic_row_of_literal_width_keys_on_the_sm_count() -> None:
    """A dynamic binding passes the gates where its trace has a literal
    width, strides and offset on the row's loads.  Rows that the host code
    views at a literal width bind through ``Kernel.bind``: 149 of them
    bound on 148 SMs bind again on 170, with the seeds, and each device
    gets its binding again.  The torch.compile lowering keeps the static
    dims of its example inputs literal and binds in isolation; that binding
    registers the count as well."""
    name = CuteRolledClusterPacketHeuristic.name
    kernel = helion.kernel(
        _viewed_rows,
        backend="cute",
        static_shapes=False,
        autotune_effort="none",
        ignore_warnings=[helion.exc.TensorOperationInWrapper],
    )
    flat = (torch.empty(149 * 7168, dtype=torch.bfloat16),)
    bounds = {}
    for num_sm in (148, 170):
        with cpu_render_target(
            fake_device_sm_count=num_sm,
            num_sm=num_sm,
            reduction_smem_budget_bytes=232448,
        ):
            bounds[num_sm] = kernel.bind(flat)
            assert kernel.bind(flat) is bounds[num_sm]
    assert bounds[148] is not bounds[170]
    assert name not in bounds[148].config_spec.autotuner_heuristics
    assert name in bounds[170].config_spec.autotuner_heuristics
    for bound in bounds.values():
        assert _registered(bound) == {"device_num_sm"}
        assert "device_num_sm" in _key_facts(bound)

    args = (
        torch.empty((149, 7168), dtype=torch.bfloat16),
        torch.empty(7168, dtype=torch.bfloat16),
    )
    for tensor in args:
        setattr(tensor, HELION_STATIC_DIMS_ATTR, frozenset(range(tensor.ndim)))
    lowered = helion.kernel(
        normalize_rows, backend="cute", static_shapes=False
    )._bind_isolated(args)
    assert name not in lowered.config_spec.autotuner_heuristics
    assert _registered(lowered) == {"device_num_sm"}
    assert "device_num_sm" in _key_facts(lowered)
