"""CPU-only proof, source and search tests for SIMT-to-MMA PDL."""

from __future__ import annotations

import ast
from hashlib import sha256
import textwrap
from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest
import torch

from test.test_cute_materialize_operand import _args
from test.test_cute_materialize_operand import _bind
from test.test_cute_materialize_operand import _computed_rhs
from test.test_cute_materialize_operand import _direct_rhs
from test.test_cute_materialize_operand import _int16_args
from test.test_cute_materialize_operand import _int16_bare_cast_rhs
from test.test_cute_materialize_operand import _producer_seed
from test.test_cute_materialize_operand import _stage_sources

import helion
from helion._compiler.cute import cute_mma
from helion._compiler.cute.autotune.heuristics.cute_materialized_operand import (
    CuteMaterializedOperandHeuristic,
)
from helion._compiler.cute.materialized_fission_codegen import (
    _tma_role_waits_before_dependent_loads,
)
from helion._compiler.cute.materialized_pdl import prove_materialized_operand_pdl
from helion._compiler.cute.state import cute_env_state
from helion._compiler.cute.tcgen05_config import facts
from helion._compiler.cute.tcgen05_config import seeds
from helion._compiler.cute.tcgen05_constants import (
    TCGEN05_FLAT_ROLE_COORDINATES_CONFIG_KEY,
)
from helion._compiler.cute.tcgen05_constants import TCGEN05_TVM_FFI_LAUNCH_CONFIG_KEY
from helion._testing import DEVICE
from helion._testing import default_cute_mma_support
from helion._testing import import_example
from helion.autotuner.benchmarking import _make_cudagraph_replay
from helion.autotuner.compiler_coverage import append_compiler_coverage
from helion.exc import BackendUnsupported
from helion.exc import InvalidConfig

matmul_bf16_int4 = import_example("int4_gemm").matmul_bf16_int4

# ``tcgen05_cpu_target``: the B200 model with the default (tcgen05-on) MMA
# support record and the full 227 KiB opt-in SMEM as the AB budget.
pytestmark = [
    pytest.mark.cpu_only,
    pytest.mark.cpu_render(
        mma_support=default_cute_mma_support(), smem_budget_bytes=232448
    ),
]

if TYPE_CHECKING:
    from typing import Any

    from helion.autotuner.compiler_coverage import CompilerCoverageGroup
    from helion.runtime.kernel import BoundKernel
    from helion.runtime.kernel import Kernel


KEY = "tcgen05_materialized_pdl"


def _group(bound: BoundKernel[Any]) -> CompilerCoverageGroup:
    return next(g for g in bound.config_spec.compiler_coverage_groups if g.key == KEY)


def _serial(bound: BoundKernel[Any]) -> helion.Config:
    return _group(bound).witnesses[2].carrier


def _device(source: str) -> ast.FunctionDef:
    return next(
        node
        for node in ast.parse(source).body
        if isinstance(node, ast.FunctionDef) and node.name.startswith("_helion_")
    )


@pytest.mark.parametrize(
    "kernel,packed", [(matmul_bf16_int4, True), (_computed_rhs, False)]
)
def test_pdl_source_changes_only_entry_release_and_consumer_launch(
    kernel: Kernel[Any], packed: bool
) -> None:
    bound = _bind(kernel, _args(packed=packed))
    serial = _serial(bound)
    pdl = helion.Config.from_dict(serial.config | {KEY: True})
    baseline = bound.to_code(serial)
    assert (
        bound.to_code(helion.Config.from_dict(serial.config | {KEY: False})) == baseline
    )
    changed = bound.to_code(pdl)
    before = _stage_sources(baseline)
    after = _stage_sources(changed)
    assert len(before) == len(after) == 2
    producer = _device(after[0])
    release = producer.body.pop(0)
    assert ast.unparse(release) == "cute.arch.griddepcontrol_launch_dependents()"
    assert ast.dump(producer) == ast.dump(_device(before[0]))
    # The paired consumer always waits ahead of its whole TMA role (the wait
    # is inert without a programmatic dependency), so only the launch flag
    # changes; the one-CTA family splits its loads around the wait instead
    # (see test_cute_materialize_operand.py).
    assert ast.dump(_device(after[1])) == ast.dump(_device(before[1]))
    assert "cute.arch.griddepcontrol_wait()" in after[1]
    assert after[1].index("cute.arch.griddepcontrol_wait()") < after[1].index(
        "cute.copy(tma_atom_"
    )
    # The plain clustered consumer publishes its pipeline init through the
    # cluster-wide ``pipeline_init_wait`` and the TMEM allocation through
    # ``wait_for_alloc``; the CTA-wide ``sync_threads`` stays only on the grouped
    # and row-union kernels, whose prologues publish SMEM tables through it.
    assert "sync_threads()" not in after[1]
    assert "pipeline_init_wait(" in after[1]
    assert after[1].count("wait_for_alloc()") == 1
    assert after[1].replace(", 'use_pdl': True", "") == before[1]
    # Full caller/allocation/ABI inverse, including the embedded source hashes.
    restored = changed
    for old, new in zip(before, after, strict=True):
        restored = restored.replace(repr(new), repr(old))
        restored = restored.replace(
            sha256(new.encode()).hexdigest(), sha256(old.encode()).hexdigest()
        )
    assert ast.dump(ast.parse(restored)) == ast.dump(ast.parse(baseline))


@pytest.mark.parametrize(
    "kernel,packed", [(matmul_bf16_int4, True), (_computed_rhs, False)]
)
def test_cute_pdl_never_reaches_the_stage_that_releases_dependents_at_entry(
    kernel: Kernel[Any], packed: bool
) -> None:
    bound = _bind(kernel, _args(packed=packed))
    serial = _serial(bound)
    # With the protocol on, the producer stage releases its dependents at
    # entry and the consumer's TMA role loads the ordinary operand ahead of
    # its own wait, relying on the producer being an ordinary launch that
    # started after everything ahead of it.  ``cute_pdl`` must not turn the
    # producer into a programmatic dependent launch (its wait would land
    # behind the release), and the consumer's plan already launches with one:
    # the knob is inert on the whole bundle.
    protocol = bound.to_code(helion.Config.from_dict(serial.config | {KEY: True}))
    assert (
        bound.to_code(
            helion.Config.from_dict(serial.config | {KEY: True, "cute_pdl": True})
        )
        == protocol
    )
    producer, consumer = _stage_sources(protocol)
    assert (
        ast.unparse(_device(producer).body[0])
        == "cute.arch.griddepcontrol_launch_dependents()"
    )
    assert WAIT not in producer and "_helion_cute_use_pdl" not in producer
    assert "'use_pdl': True" in consumer and "_helion_cute_use_pdl" not in consumer
    # Without the protocol the producer is an ordinary pointwise stage and
    # takes the knob like any kernel: the wait ahead of its first access,
    # the launch attribute and, when its static grid fits in one wave of
    # resident CTAs, the release of its own dependents right after the wait
    # (``cute_pdl_release``'s ``auto`` default), nothing else.  The consumer
    # keeps its role-local wait and stays inert.
    off = _stage_sources(bound.to_code(serial))
    on = _stage_sources(
        bound.to_code(helion.Config.from_dict(serial.config | {"cute_pdl": True}))
    )
    device = _device(on[0])
    attribute = f"{device.name}._helion_cute_use_pdl = True"
    release = "cute.arch.griddepcontrol_launch_dependents()"
    assert ast.unparse(device.body[0]) == WAIT
    assert on[0].count(WAIT) == 1 and on[0].count(attribute) == 1
    assert on[0].count(release) <= 1
    if release in on[0]:
        assert ast.unparse(device.body[1]) == release
    assert [
        line
        for line in on[0].splitlines()
        if WAIT not in line and attribute not in line and release not in line
    ] == off[0].splitlines()
    assert on[1] == off[1]
    # The bundle's search space comes from the tcgen05 branch, which never
    # offers the knob; only an explicit config reaches the producer with it.
    assert "cute_pdl" not in bound.config_spec._flat_fields()


def test_coverage_is_additive_serial_default_and_acc1_is_capacity_derived() -> None:
    cuda_initialized = torch.cuda.is_initialized()
    bound = _bind(matmul_bf16_int4, _args(packed=True))
    spec = bound.config_spec
    state = spec._cute_tcgen05_config
    group = _group(bound)
    assert [w.value for w in group.witnesses] == [False, True, False, True]
    assert [w.carrier.config["tcgen05_acc_stages"] for w in group.witnesses] == [
        2,
        2,
        1,
        1,
    ]
    carrier = group.witnesses[2].carrier
    assert carrier.block_sizes[2:] == [128, 64, 128]
    assert carrier.config["tcgen05_ab_stages"] == 8
    assert KEY not in spec.default_config().config
    # The coverage carriers stay serial and enumerate both values.
    assert all(KEY not in w.carrier.config for w in group.witnesses)
    with bound.env:
        expanded = CuteMaterializedOperandHeuristic.get_seed_configs(
            bound.env, bound.host_function.device_ir
        )
        # Producer-layout seeds request the dependent launch on every schedule
        # that supports it.
        assert expanded
        assert all(
            c.config.get(KEY) is True
            for c in expanded
            if facts.materialized_operand_pdl_supported(state, c.config)
        )
        roots = state.materialized_operand_pdl_roots
        try:
            state.materialized_operand_pdl_roots = None
            original = CuteMaterializedOperandHeuristic.get_seed_configs(
                bound.env, bound.host_function.device_ir
            )
        finally:
            state.materialized_operand_pdl_roots = roots
        # The proof only adds the dependent-launch request to the existing
        # prefix and appends the capacity-priced ACC1 variants after it.
        assert [
            helion.Config.from_dict(
                {key: value for key, value in c.config.items() if key != KEY}
            )
            for c in expanded[: len(original)]
        ] == original
        assert all(
            c.config["tcgen05_acc_stages"] == 1 for c in expanded[len(original) :]
        )
        generation = spec.create_config_generation()
        for witness in group.witnesses:
            requested = witness.carrier
            requested.config[KEY] = witness.value
            flat, effective = generation.strict_config_pair(requested)
            assert effective.config.get(KEY, False) is witness.value
            assert generation.unflatten(flat) == effective
        population, outcomes = append_compiler_coverage(
            [], generation, cached_configs=list, pin=lambda config: None
        )
        actual = [item for item in outcomes if item.mechanism == group.mechanism]
        assert len(actual) == 4
        assert all(item.outcome == "added" for item in actual)
        assert any(
            generation.unflatten(row).config.get(KEY) is True for row in population
        )
    assert torch.cuda.is_initialized() is cuda_initialized


@pytest.mark.parametrize(
    "kernel,packed", [(matmul_bf16_int4, True), (_computed_rhs, False)]
)
def test_coverage_strict_transfer_without_direct_entry_surface(
    kernel: Kernel[Any], packed: bool
) -> None:
    cuda_initialized = torch.cuda.is_initialized()
    # The smaller output still admits the paired pipeline, but cannot reach
    # the separate 256x256 direct-entry seed and its flat-role / FFI fields.
    bound = _bind(kernel, _args(shape=(128, 1024, 128), packed=packed))
    spec = bound.config_spec
    group = _group(bound)
    inactive = (
        TCGEN05_FLAT_ROLE_COORDINATES_CONFIG_KEY,
        TCGEN05_TVM_FFI_LAUNCH_CONFIG_KEY,
    )
    with bound.env:
        assert not seeds.full_tile_direct_entry_seed_eligible(spec._cute_tcgen05_config)
        assert all(key not in spec._flat_fields() for key in inactive)
        generation = spec.create_config_generation()
        assert [
            (w.carrier.config["tcgen05_acc_stages"], w.value) for w in group.witnesses
        ] == [(2, False), (2, True), (1, False), (1, True)]
        for witness in group.witnesses:
            requested = witness.carrier
            requested.config[KEY] = witness.value
            flat, effective = generation.strict_config_pair(requested)
            assert effective.config.get(KEY, False) is witness.value
            assert generation.unflatten(flat) == effective
            assert all(key not in effective.config for key in inactive)
            # Carrier construction may omit known neutral inactive settings;
            # strict transfer must still reject supplied fields that it drops.
            for key in inactive:
                supplied = helion.Config.from_dict(requested.config | {key: False})
                with pytest.raises(
                    InvalidConfig,
                    match=f"Coverage transfer changed supplied field '{key}'",
                ):
                    generation.strict_config_pair(supplied)
                supplied = helion.Config.from_dict(requested.config | {key: True})
                with pytest.raises(InvalidConfig):
                    generation.strict_config_pair(supplied)
        population, outcomes = append_compiler_coverage(
            [], generation, cached_configs=list, pin=lambda config: None
        )
        actual = [item for item in outcomes if item.mechanism == group.mechanism]
        assert len(actual) == 4
        assert all(item.outcome == "added" for item in actual)
        for item in actual:
            assert item.effective is not None
            assert generation.flatten(item.effective) in population
    assert torch.cuda.is_initialized() is cuda_initialized


@pytest.mark.parametrize(
    "update",
    [
        {KEY: 1},
        {"tcgen05_cta_group": "auto"},
        {"pid_type": "flat"},
        {"tcgen05_persistence_model": "clc"},
        {"tcgen05_strategy": "warp_specialized"},
        {"cute_materialized_operand_schedule": "packed_warp"},
        {"cute_materialized_schedule": "row_resident"},
    ],
)
def test_unsupported_schedules_cannot_inherit_pdl(update: dict[str, object]) -> None:
    bound = _bind(matmul_bf16_int4, _args(packed=True))
    config = helion.Config.from_dict(_serial(bound).config | {KEY: True} | update)
    with bound.env, pytest.raises(InvalidConfig):
        bound.config_spec.normalize(config)


def test_no_typed_materialization_means_no_pdl_fragment() -> None:
    bound = _bind(_direct_rhs, _args())
    assert cute_env_state(bound.env).fission_plan is None
    assert not any(g.key == KEY for g in bound.config_spec.compiler_coverage_groups)
    with bound.env, pytest.raises(InvalidConfig):
        bound.config_spec.normalize(
            helion.Config.from_dict(
                bound.config_spec.default_config().config | {KEY: True}
            )
        )


def test_missing_proof_rejects_an_otherwise_legal_pdl_carrier() -> None:
    bound = _bind(matmul_bf16_int4, _args(packed=True))
    state = bound.config_spec._cute_tcgen05_config
    config = helion.Config.from_dict(_serial(bound).config | {KEY: True})
    state.materialized_operand_pdl_roots = None
    with bound.env, pytest.raises(InvalidConfig):
        bound.config_spec.normalize(config)


def test_actual_retraced_scratch_edge_is_required() -> None:
    from helion.language import memory_ops

    with patch(
        "helion._compiler.cute.materialized_pdl.prove_materialized_operand_pdl",
        wraps=prove_materialized_operand_pdl,
    ) as observed:
        bound = _bind(matmul_bf16_int4, _args(packed=True))
    env, ir, candidate = observed.call_args.args
    roots = env.config_spec._cute_tcgen05_config.materialized_operand_pdl_roots
    assert roots is not None
    producer, consumer = roots.producer, roots.consumer
    assert producer != consumer
    assert roots.dependent_side == "rhs"
    stores = [
        node
        for node in ir.graphs[producer].graph.nodes
        if node.target is memory_ops.store
    ]
    assert stores
    scratch_node = stores[0].args[0]
    original = scratch_node.meta["val"]
    with bound.env, bound.host_function:
        assert prove_materialized_operand_pdl(env, ir, candidate) == (
            producer,
            consumer,
            "rhs",
        )
        try:
            # A different input-backed tensor cannot stand in for the fresh RHS.
            scratch_node.meta["val"] = candidate.operands.lhs.source_fake
            assert prove_materialized_operand_pdl(env, ir, candidate) is None
        finally:
            scratch_node.meta["val"] = original
        try:
            for node in stores:
                node.target = memory_ops.load
            assert prove_materialized_operand_pdl(env, ir, candidate) is None
        finally:
            for node in stores:
                node.target = memory_ops.store


def test_unaligned_input_cannot_enable_a_tma_dependent_launch() -> None:
    a, b = _args(packed=True)
    a = torch.empty(a.numel() + 1, dtype=a.dtype)[1:].view(a.shape)
    bound = _bind(matmul_bf16_int4, (a, b))
    assert cute_env_state(bound.env).fission_plan is not None
    # Input specialization facts are published after semantic edge registration.
    # Actual codegen must reject the unaligned consumer instead of returning a
    # bundle whose sender releases a scalar/fallback consumer without its wait.
    config = helion.Config.from_dict(_serial(bound).config | {KEY: True})
    with pytest.raises((InvalidConfig, BackendUnsupported)):
        bound.to_code(config)


def test_partial_native_tile_does_not_inherit_the_full_tile_pdl_schedule() -> None:
    bound = _bind(_computed_rhs, _args(shape=(384, 1024, 512)))
    config = _serial(bound)
    config.block_sizes[2] = 256
    config.config.update({KEY: True, "tcgen05_ab_stages": 2})
    assert not facts.materialized_operand_pdl_supported(
        bound.config_spec._cute_tcgen05_config, config.config
    )
    with bound.env, pytest.raises(InvalidConfig):
        bound.config_spec.normalize(config)


def test_two_by_two_cluster_seeds_do_not_ask_for_pdl() -> None:
    bound = _bind(matmul_bf16_int4, _args(packed=True))
    spec = bound.config_spec
    with bound.env:
        configs = CuteMaterializedOperandHeuristic.get_seed_configs(
            bound.env, bound.host_function.device_ir
        )
    clustered = [c for c in configs if c.config.get("tcgen05_cluster_n", 1) == 2]
    # Codegen accepts the paired family's dependent launch at ``cluster_n`` 1
    # only: the 2x2 cluster's seeds launch serially, beside the pair seeds of
    # the same tiles that ask for the dependent launch.
    assert clustered
    assert all(KEY not in c.config for c in clustered)
    assert any(
        c.config.get(KEY) is True
        and c.block_sizes == clustered[0].block_sizes
        and c.config.get("tcgen05_cluster_n", 1) == 1
        for c in configs
    )
    requested = helion.Config.from_dict(clustered[0].config | {KEY: True})
    assert not facts.materialized_operand_pdl_supported(
        spec._cute_tcgen05_config, requested.config
    )
    with bound.env:
        # Validation refuses the request before anything is generated, and
        # the search's repair turns it back into the serial seed.
        with pytest.raises(InvalidConfig, match="dependency-wait schedule"):
            spec.normalized_config(requested)
        spec.normalize(requested, _fix_invalid=True)
        assert requested == spec.normalized_config(clustered[0])
    assert requested.config["tcgen05_cluster_n"] == 2
    assert KEY not in requested.config
    producer, consumer = _stage_sources(bound.to_code(clustered[0]))
    assert "cute.arch.griddepcontrol_launch_dependents()" not in producer
    assert "'use_pdl': True" not in consumer
    # The serial consumer keeps the role's wait, inert without the dependency.
    assert WAIT in consumer


def test_four_by_one_cluster_does_not_inherit_pdl() -> None:
    bound = _bind(matmul_bf16_int4, _args(packed=True))
    spec = bound.config_spec
    state = spec._cute_tcgen05_config
    with bound.env:
        configs = CuteMaterializedOperandHeuristic.get_seed_configs(
            bound.env, bound.host_function.device_ir
        )

    def m_tile(config: helion.Config) -> object:
        view = facts._matmul_config_view(state, config.config)
        assert view is not None
        blocks, m_index, _n_index, _k_index = view
        return blocks[m_index]

    # A pair seed of 256-row tiles that asks for the dependent launch, moved
    # to the 4x1 cluster of CTA pairs, as an explicit config can be. The
    # paired family takes that cluster, and codegen accepts the pair's
    # dependent launch at ``cluster_m`` 2 only.
    pair = next(c for c in configs if c.config.get(KEY) is True and m_tile(c) == 256)
    assert pair.config["tcgen05_cluster_m"] == 2
    four = helion.Config.from_dict(
        {key: value for key, value in pair.config.items() if key != KEY}
        | {"tcgen05_cluster_m": 4}
    )
    requested = helion.Config.from_dict(four.config | {KEY: True})
    assert seeds._paired_pipeline_parameters(state, requested.config) is not None
    assert facts.materialized_operand_pdl_supported(state, pair.config)
    assert not facts.materialized_operand_pdl_supported(state, requested.config)
    with bound.env:
        # Validation refuses the request before anything is generated, and
        # admits the cluster without it.
        with pytest.raises(InvalidConfig, match="dependency-wait schedule"):
            spec.normalized_config(requested)
        serial = spec.normalized_config(four)
        # The search's repair leaves a config the emitter takes. (Here it
        # puts the cluster back on the pair, the widest ``tcgen05_cluster_m``
        # this kernel's field offers, where the request stands.)
        spec.normalize(requested, _fix_invalid=True)
    assert serial.config["tcgen05_cluster_m"] == 4
    assert KEY not in serial.config
    producer, consumer = _stage_sources(bound.to_code(serial))
    assert "cute.arch.griddepcontrol_launch_dependents()" not in producer
    assert "'use_pdl': True" not in consumer
    assert not (
        requested.config.get(KEY) is True and requested.config["tcgen05_cluster_m"] == 4
    )
    bound.to_code(requested)


def test_two_load_warps_do_not_inherit_pdl() -> None:
    bound = _bind(matmul_bf16_int4, _args(packed=True))
    spec = bound.config_spec
    state = spec._cute_tcgen05_config
    serial = _serial(bound)
    two_warps = helion.Config.from_dict(
        serial.config | {"tcgen05_warp_spec_ab_load_warps": 2}
    )
    requested = helion.Config.from_dict(two_warps.config | {KEY: True})
    # ``cute_mma`` admits the shared-ring producer of two A/B-load warps
    # without ``tcgen05_materialized_pdl`` only, and the load-warp knob is a
    # search field here: a move of it on a config that carries the request
    # has to be refused in validation, where the search's repair keeps the
    # second warp and drops the request.
    assert "tcgen05_warp_spec_ab_load_warps" in spec._flat_fields()
    assert facts.materialized_operand_pdl_supported(state, serial.config | {KEY: True})
    assert not facts.materialized_operand_pdl_supported(state, requested.config)
    with bound.env:
        with pytest.raises(InvalidConfig, match="dependency-wait schedule"):
            spec.normalized_config(requested)
        spec.normalize(requested, _fix_invalid=True)
        assert requested == spec.normalized_config(two_warps)
    assert requested.config["tcgen05_warp_spec_ab_load_warps"] == 2
    assert KEY not in requested.config
    # The repaired config is one the emitter takes, on two serial launches.
    producer, consumer = _stage_sources(bound.to_code(requested))
    assert "cute.arch.griddepcontrol_launch_dependents()" not in producer
    assert "'use_pdl': True" not in consumer


@pytest.mark.parametrize("disabled", [False, True])
def test_full_search_declares_coverage_without_automatic_heuristics(
    disabled: bool,
) -> None:
    bound = helion.kernel(
        matmul_bf16_int4.fn,
        backend="cute",
        autotune_effort="full",
        static_shapes=False,
        cute_materialize_transformed_operands=True,
        disable_autotuner_heuristics=disabled,
    )._bind_isolated(_args(packed=True))
    assert [w.value for w in _group(bound).witnesses] == [False, True, False, True]


_TMA_ROLE = "cute.arch.make_warp_uniform(cute.arch.warp_idx()) == cutlass.Int32(5)"
_MMA_ROLE = "cute.arch.make_warp_uniform(cute.arch.warp_idx()) == cutlass.Int32(4)"
_LOAD_A = "cute.copy(tma_atom_a, tma_gA[None, 0], tma_sA[None, 0], tma_bar_ptr=bar)"
_LOAD_B = "cute.copy(tma_atom_b, tma_gB[None, 0], tma_sB[None, 0], tma_bar_ptr=bar)"
WAIT = "cute.arch.griddepcontrol_wait()"


def _consumer(body: str) -> ast.FunctionDef:
    return _device("def _helion_consumer():\n" + textwrap.indent(body, "    "))


@pytest.mark.parametrize(
    "body,guarded",
    [
        pytest.param(
            f"if {_TMA_ROLE}:\n"
            f"    if gate:\n        {_LOAD_A}\n"
            f"    {WAIT}\n"
            f"    if gate:\n        {_LOAD_B}\n",
            True,
            id="one_shot_split",
        ),
        pytest.param(
            f"if {_TMA_ROLE}:\n"
            f"    while tile.is_valid_tile:\n"
            f"        if gate:\n            {_LOAD_A}\n"
            f"        {WAIT}\n"
            f"        if gate:\n            {_LOAD_B}\n"
            f"        for k in range(4):\n            {_LOAD_A}\n            {_LOAD_B}\n",
            True,
            id="persistent_split",
        ),
        pytest.param(
            f"if {_TMA_ROLE}:\n    {WAIT}\n    if gate:\n        {_LOAD_A}\n        {_LOAD_B}\n",
            True,
            id="prelude_wait",
        ),
        pytest.param(
            f"if {_TMA_ROLE}:\n    if gate:\n        {_LOAD_B}\n    {WAIT}\n",
            False,
            id="load_before_wait",
        ),
        pytest.param(
            f"if {_TMA_ROLE}:\n    if gate:\n        {WAIT}\n    {_LOAD_B}\n",
            False,
            id="conditional_wait",
        ),
        pytest.param(
            f"if {_TMA_ROLE}:\n    while tile.is_valid_tile:\n        {WAIT}\n    {_LOAD_B}\n",
            False,
            id="wait_inside_loop_load_after",
        ),
        pytest.param(
            f"if {_MMA_ROLE}:\n    {WAIT}\nif {_TMA_ROLE}:\n    {_LOAD_B}\n",
            False,
            id="wait_in_another_role",
        ),
        pytest.param(
            f"if tcgen05_tma_warp and gate:\n    {WAIT}\n    {_LOAD_B}\n",
            False,
            id="loads_outside_a_role_block",
        ),
        pytest.param(
            f"if {_TMA_ROLE}:\n    {WAIT}\n    {_LOAD_B}\nif {_TMA_ROLE}:\n    {_LOAD_B}\n",
            False,
            id="loads_in_two_blocks",
        ),
        pytest.param(
            f"if {_TMA_ROLE}:\n    {WAIT}\n    {_LOAD_A}\n",
            False,
            id="no_dependent_load",
        ),
    ],
)
def test_tma_role_wait_must_dominate_the_dependent_loads(
    body: str, guarded: bool
) -> None:
    assert _tma_role_waits_before_dependent_loads(_consumer(body), "tma_atom_b") is (
        guarded
    )


def test_dependent_side_selects_the_atom() -> None:
    split = _consumer(
        f"if {_TMA_ROLE}:\n"
        f"    if gate:\n        {_LOAD_A}\n"
        f"    {WAIT}\n"
        f"    if gate:\n        {_LOAD_B}\n"
    )
    # The same split guards B (an rhs scratch) but not A (an lhs scratch).
    assert _tma_role_waits_before_dependent_loads(split, "tma_atom_b")
    assert not _tma_role_waits_before_dependent_loads(split, "tma_atom_a")


def test_codegen_rejects_a_wait_after_the_materialized_operand_loads() -> None:
    with patch(
        "helion._compiler.cute.tcgen05.search_plan._cuda_num_sms_or_zero",
        return_value=148,
    ):
        bound = _bind(_int16_bare_cast_rhs, _int16_args((128, 256, 128)))
    with bound.env:
        config = _producer_seed(bound, tcgen05_cta_group="auto")
    build = cute_mma._build_split_initial_prefetch

    def wait_last(*args: object, **kwargs: object) -> list[ast.stmt]:
        statements = build(*args, **kwargs)  # pyrefly: ignore [bad-argument-type]
        waits = [stmt for stmt in statements if ast.unparse(stmt) == WAIT]
        assert len(waits) == 1
        return [stmt for stmt in statements if stmt is not waits[0]] + waits

    with (
        patch.object(cute_mma, "_build_split_initial_prefetch", side_effect=wait_last),
        pytest.raises(InvalidConfig, match="first load of the materialized operand"),
    ):
        bound.to_code(config)


def test_one_cta_pdl_waits_inside_the_persistent_tile_loop() -> None:
    # Three SMs for sixteen 128x16 tiles (the 64-row small-grid seeds are only
    # offered within one wave, which three SMs cannot give): the TMA role loops
    # over tiles and the split prefetch, wait included, sits inside that loop.
    with (
        patch(
            "helion._compiler.cute.tcgen05.search_plan._cuda_num_sms_or_zero",
            return_value=3,
        ),
        patch("helion.runtime.get_num_sm", return_value=3),
    ):
        bound = _bind(_int16_bare_cast_rhs, _int16_args((128, 256, 128)))
        with bound.env:
            config = _producer_seed(bound, tcgen05_cta_group="auto")
        assert config.block_sizes[2:] == [128, 16, 128]
        producer, consumer = _stage_sources(bound.to_code(config))
    assert "cute.arch.griddepcontrol_launch_dependents()" in producer
    assert ".is_valid_tile:" in consumer
    assert consumer.count(WAIT) == 1
    loop = consumer.index(".is_valid_tile:")
    assert loop < consumer.index("cute.copy(tma_atom_a") < consumer.index(WAIT)
    assert consumer.index(WAIT) < consumer.index("cute.copy(tma_atom_b")
    assert _tma_role_waits_before_dependent_loads(_device(consumer), "tma_atom_b")


def test_plain_initial_prefetch_keeps_each_stage_gate_by_its_block() -> None:
    # Without the split, the stage-1 gate is assigned after the stage-0
    # prefetch block, as before the split existed; the split assigns every
    # gate first because its first block reads them all.
    with patch(
        "helion._compiler.cute.tcgen05.search_plan._cuda_num_sms_or_zero",
        return_value=148,
    ):
        bound = _bind(_int16_bare_cast_rhs, _int16_args((128, 256, 128)))
    with bound.env:
        split = _producer_seed(bound, tcgen05_cta_group="auto")
        plain = bound._normalized_config_copy(
            helion.Config.from_dict(split.config | {KEY: False})
        )
    stage0 = "if tcgen05_tma_initial_full_tile:"
    gate1 = "tcgen05_tma_initial_next_full_tile = "
    _producer, consumer = _stage_sources(bound.to_code(plain))
    assert WAIT not in consumer
    assert consumer.index(stage0) < consumer.index(gate1)
    _producer, consumer = _stage_sources(bound.to_code(split))
    assert consumer.index(gate1) < consumer.index("tcgen05_pdl_producer_state = ")
    assert consumer.index(gate1) < consumer.index(stage0)


# Real CUDA coverage for the ordinary transformed-RHS materialized pipeline.


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("pdl", [False, True], ids=["serial", "pdl"])
def test_transformed_rhs_numerics_and_graph(pdl: bool) -> None:
    if torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("requires SM100-family")
    generator = torch.Generator().manual_seed(257)
    a_cpu = torch.randn((128, 256), generator=generator, dtype=torch.bfloat16)
    b_cpu = torch.randn((256, 128), generator=generator, dtype=torch.bfloat16)
    a, b = a_cpu.to(DEVICE), b_cpu.to(DEVICE)
    bound = helion.kernel(
        _computed_rhs.fn,
        backend="cute",
        static_shapes=False,
        autotune_effort="none",
        cute_materialize_transformed_operands=True,
    )._bind_isolated((a, b))
    group = next(
        group
        for group in bound.config_spec.compiler_coverage_groups
        if group.key == "tcgen05_materialized_pdl"
    )
    config = group.witnesses[2].carrier
    config.config["tcgen05_materialized_pdl"] = pdl
    bound.set_config(config)

    def call() -> torch.Tensor:
        return bound(a, b)

    def expected() -> torch.Tensor:
        # CPU reference keeps whole-process sanitizer runs free of an unrelated
        # vendor GEMM. Preserve the source's BF16 rounding before contraction.
        rhs = (b_cpu.float() * 0.25 + 2).to(a_cpu.dtype)
        return (a_cpu.float() @ rhs.float()).to(a_cpu.dtype)

    torch.testing.assert_close(call().cpu(), expected(), atol=0.25, rtol=1e-2)
    replay = _make_cudagraph_replay(call)
    for _ in range(2):
        a_cpu.normal_(generator=generator)
        b_cpu.normal_(generator=generator)
        a.copy_(a_cpu)
        b.copy_(b_cpu)
        reference = expected()
        torch.testing.assert_close(call().cpu(), reference, atol=0.25, rtol=1e-2)
        for _ in range(3):
            actual = replay()
            torch.testing.assert_close(actual.cpu(), reference, atol=0.25, rtol=1e-2)
            actual.fill_(float("nan"))
    torch.cuda.synchronize()


def _producer_seeds(bound: helion.runtime.kernel.BoundKernel) -> list[helion.Config]:
    """The one-CTA small-grid seed and the deepest 128x64 paired seed, both
    with the flat producer grid and the programmatic dependent launch."""
    spec = bound.config_spec
    chosen: dict[str, helion.Config] = {}
    with bound.env:
        for seed in spec.compiler_seed_configs:
            values = seed.config
            widths = values.get("cute_vector_widths", [])
            if (
                spec.cute_vector_widths.config_get(widths, 1) != 8
                or values.get("cute_pointwise_pid_type") != "flat"
                or values.get("tcgen05_materialized_pdl") is not True
            ):
                continue
            if values.get("tcgen05_cta_group") == "auto" and tuple(
                seed.block_sizes[2:4]
            ) < tuple(
                chosen.get(
                    "one_cta", helion.Config(block_sizes=[0, 0, 512, 512])
                ).block_sizes[2:4]
            ):
                # The smallest one-CTA tile: 64 rows where the search admits
                # them (M < 256), otherwise 128 rows.
                chosen["one_cta"] = seed
            if (
                values.get("tcgen05_cta_group") == "two"
                and seed.block_sizes[2:] == [128, 64, 64]
                and values.get("tcgen05_acc_stages") == 2
                and values.get("tcgen05_ab_stages", 0)
                > chosen.get("paired", helion.Config()).config.get(
                    "tcgen05_ab_stages", 0
                )
            ):
                chosen["paired"] = seed
        assert set(chosen) == {"one_cta", "paired"}, list(chosen)
        return [
            bound._normalized_config_copy(
                helion.Config.from_dict(spec.default_config().config | seed.config)
            )
            for seed in chosen.values()
        ]


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    "shape", [(128, 256, 128), (512, 1024, 512), (1024, 2048, 1024)]
)
@pytest.mark.parametrize("transpose", [False, True], ids=["bf16xint16", "int16xbf16"])
def test_bf16xint16_seeds_match_torch_matmul(
    shape: tuple[int, int, int], transpose: bool
) -> None:
    if torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("requires SM100-family")
    _examples_bf16xint16_gemm = import_example("bf16xint16_gemm")
    _bf16xint16_gemm = _examples_bf16xint16_gemm._bf16xint16_gemm
    _int16xbf16_gemm = _examples_bf16xint16_gemm._int16xbf16_gemm

    m, k, n = shape
    generator = torch.Generator().manual_seed(m + k + n)

    def inputs() -> tuple[torch.Tensor, torch.Tensor]:
        if transpose:
            x = torch.randint(
                -(2**15), 2**15 - 1, (m, k), generator=generator, dtype=torch.int16
            )
            w = torch.randn((k, n), generator=generator, dtype=torch.bfloat16)
        else:
            x = torch.randn((m, k), generator=generator, dtype=torch.bfloat16)
            w = torch.randint(
                -(2**15), 2**15 - 1, (k, n), generator=generator, dtype=torch.int16
            )
        return x.to(DEVICE), w.to(DEVICE)

    def expected(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        if transpose:
            return torch.matmul(x.to(torch.bfloat16), w)
        return torch.matmul(x, w.to(torch.bfloat16))

    x, w = inputs()
    example = _int16xbf16_gemm if transpose else _bf16xint16_gemm
    bound = helion.kernel(
        example.fn,
        backend="cute",
        static_shapes=True,
        autotune_effort="none",
        cute_materialize_transformed_operands=True,
    )._bind_isolated((x, w))
    if cute_env_state(bound.env).fission_plan is None:
        # The latency-bound shape stays one launch: the register-MMA family
        # converts the int16 packets in registers; every one of its seeds
        # (and each with the dependent launch) must match torch.
        with bound.env:
            spec = bound.config_spec
            state = spec._cute_tcgen05_config
            assert state.warp_mma_admitted and not state.tcgen05_family_admitted
            seeds = [
                bound._normalized_config_copy(seed)
                for seed in spec.compiler_seed_configs
                if seed.config.get("cute_matmul_family") == "warp_mma"
            ]
            seeds += [
                bound._normalized_config_copy(
                    helion.Config.from_dict({**seed.config, "cute_pdl": True})
                )
                for seed in seeds
            ]
        assert seeds
        for config in seeds:
            bound.set_config(config)
            torch.testing.assert_close(
                bound(x, w), expected(x, w), atol=1e-2, rtol=1e-2
            )
        return
    for config in _producer_seeds(bound):
        bound.set_config(config)
        torch.testing.assert_close(bound(x, w), expected(x, w), atol=1e-2, rtol=1e-2)
        replay = _make_cudagraph_replay(lambda: bound(x, w))
        for _ in range(2):
            fresh_x, fresh_w = inputs()
            x.copy_(fresh_x)
            w.copy_(fresh_w)
            reference = expected(x, w)
            actual = replay()
            torch.testing.assert_close(actual, reference, atol=1e-2, rtol=1e-2)
            actual.fill_(float("nan"))
    torch.cuda.synchronize()
