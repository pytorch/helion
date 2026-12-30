"""Ordinary source forms the thread-local tcgen05 epilogue planner admits.

The kernels are batched BF16 or FP16 GEMMs followed by an epilogue
(``helion._testing.cute_epilogue``); every test binds on CPU for a GB300 and
inspects the generated source or the reason of a decline.
"""

from __future__ import annotations

import functools
import inspect
import logging
import random
import re
from types import SimpleNamespace
from typing import TYPE_CHECKING
from typing import Annotated
from typing import Any
from typing import NamedTuple
from typing import cast
from unittest.mock import Mock

import pytest
import sympy
import torch

import helion
from helion import exc
from helion._compiler._inductor.template_buffer import inductor_call_facts
from helion._compiler.cute import cute_mma
from helion._compiler.cute import fragment_epilogue
from helion._compiler.cute.cute_mma_dag_codegen import ALIAS_KIND
from helion._compiler.device_ir import IfGraphInfo
from helion._compiler.device_ir import control_flow_child_graph_ids
from helion._testing import cute_epilogue
from helion._testing.cute_dense_tcgen05 import bind_bmm
from helion._testing.cute_dense_tcgen05 import wrapper_plans
from helion._testing.cute_population_contracts import checked_initial_population
from helion.autotuner.effort_profile import get_effort_profile
from helion.autotuner.surrogate_pattern_search import LFBOTreeSearch
import helion.language as hl
from helion.language import _tracing_ops
from helion.runtime.cute.host_wrappers.mma_dag import mma_dag_alias_guard

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Generator

    from helion.runtime.kernel import BoundKernel

pytestmark = pytest.mark.cpu_only

OPS = cute_epilogue.operands()
SOURCE_FILE = "cute_epilogue.py"

# ``dist_fresh`` arguments (value, activation, columns, mask, pairing group)
# of the forms of the Dist-MoE W13 epilogue, each adding one construct.
FORMS = {
    # a unit leading tile used as a scalar, rank-2 tile values
    "lead_scalar": ("rounded", "swiglu", "index", "none", 8),
    # + store columns ``tile.begin // 2 + hl.arange(...)``
    "arange_columns": ("rounded", "swiglu", "arange", "none", 8),
    # + side loads at tile-uniform scalars: ``row_scale[e, m]``, ``post[e]``
    "scalar_side_loads": ("scaled", "swiglu", "arange", "none", 8),
    "clamped": ("scaled", "clamped", "arange", "none", 8),
    "situ": ("scaled", "situ", "arange", "none", 8),
    # the accumulator consumed by a view without a cast first (``_phi``)
    "unrounded": ("raw", "swiglu", "arange", "none", 8),
}
# The same rules on programs that are not the Dist form.
VARIANTS = {
    "pairs_of_4": ("scaled", "swiglu", "arange", "none", 4),
    "pairs_of_4_index_columns": ("rounded", "swiglu", "index", "none", 4),
    "pairs_of_16": ("scaled", "swiglu", "arange", "none", 16),
    "tanh_log1p": ("scaled", "tanh_log1p", "arange", "none", 8),
}
# ``dist_caller`` arguments (value, activation, mask): a row mask on a store
# into the caller's tensor, where the rows it excludes keep their contents.
MASKED = {
    "rounded": ("rounded", "swiglu", "live"),
    "scaled": ("scaled", "swiglu", "live"),
    "clamped": ("scaled", "clamped", "live"),
    # two conjuncts: ``(m.index >= first) & (m.index < last)``
    "window": ("scaled", "swiglu", "window"),
}
# The same store into a fresh output.
MASKED_FRESH = ("scaled", "swiglu", "arange", "live", 8)


@pytest.fixture(autouse=True)
def _gb300() -> Generator[None, None, None]:
    with cute_epilogue.gb300_render_target():
        yield


@functools.cache
def _fresh(form: tuple[str, str, str, str, int]) -> BoundKernel:
    return cute_epilogue.dist_fresh._bind_isolated(
        (OPS.a, OPS.w, OPS.row_scale, OPS.post, OPS.edges, *form)
    )


@functools.cache
def _fresh_code(form: tuple[str, str, str, str, int], block_n: int = 128) -> str:
    return _fresh(form).to_code(cute_epilogue.dense_config(block_n))


@functools.cache
def _caller(form: tuple[str, str, str]) -> BoundKernel:
    return cute_epilogue.dist_caller._bind_isolated(
        (OPS.a, OPS.w, OPS.row_scale, OPS.post, OPS.edges, OPS.out, *form)
    )


@functools.cache
def _direct_code(form: tuple[str, str, str]) -> str:
    return _caller(form).to_code(
        cute_epilogue.dense_config(tcgen05_c_store_mode="direct")
    )


@functools.cache
def _reference_code() -> str:
    bound = cute_epilogue.reference._bind_isolated(
        (OPS.a, OPS.w, OPS.row_scale, OPS.post, "swiglu")
    )
    return bound.to_code(cute_epilogue.dense_config())


def _assert_native(code: str, destination_bn: int) -> None:
    assert cute_epilogue.FRAGMENT_LOOP in code
    assert f"'kind': 'tcgen05_d_tma', 'bm': 128, 'bn': {destination_bn}" in code


@pytest.mark.parametrize("name", FORMS)
def test_ordinary_source_form_lowers_natively(name: str) -> None:
    assert _fresh(FORMS[name]).config_spec.tcgen05.search_enabled
    code = _fresh_code(FORMS[name])
    _assert_native(code, 64)
    # The same accumulator registers as the accepted idiom, loop by loop.
    loops = cute_epilogue.position_loops(code)
    reference = cute_epilogue.position_loops(_reference_code())
    assert len(loops) == len(reference) > 0
    for loop, expected in zip(loops, reference, strict=True):
        assert cute_epilogue.accumulator_reads(loop) == cute_epilogue.accumulator_reads(
            expected
        )


@pytest.mark.parametrize("name", ["lead_scalar", "scalar_side_loads"])
def test_ordinary_source_form_lowers_natively_for_a_b200(name: str) -> None:
    # Every other test of this module binds for a GB300.  The planner's
    # layouts are the tcgen05 pipeline's, which a B200 runs as well: a
    # program in no later form and one in the later forms are candidates
    # there too, and render the code they render for a GB300.
    args = (OPS.a, OPS.w, OPS.row_scale, OPS.post, OPS.edges, *FORMS[name])
    with cute_epilogue.b200_render_target():
        bound = cute_epilogue.dist_fresh._bind_isolated(args)
        assert bound.config_spec.target_device_capability == (10, 0)
        assert bound.config_spec.tcgen05.search_enabled
        code = bound.to_code(cute_epilogue.dense_config())
    _assert_native(code, 64)
    assert _fresh(FORMS[name]).config_spec.target_device_capability == (10, 3)
    assert cute_epilogue.position_loops(code) == cute_epilogue.position_loops(
        _fresh_code(FORMS[name])
    )


def test_device_targets_set_every_fact_the_planner_reads() -> None:
    # The module's fixture is the GB300 target.  The B200 target inside it
    # replaces every fact: one it left to its model would stay the GB300's.
    # Both devices have the same shared memory: the tcgen05 budget is the
    # capacity less the AB reserve, the reduction budget the capacity.
    capacity, budget = 232448, 203776
    assert cute_epilogue.planner_target_facts() == {
        "capability": (10, 3),
        "num_sm": 152,
        "matmul_num_sm": 152,
        "smem_capacity_bytes": capacity,
        "smem_budget_bytes": budget,
        "reduction_smem_budget_bytes": capacity,
    }
    with cute_epilogue.b200_render_target():
        assert cute_epilogue.planner_target_facts() == {
            "capability": (10, 0),
            "num_sm": 148,
            "matmul_num_sm": 148,
            "smem_capacity_bytes": capacity,
            "smem_budget_bytes": budget,
            "reduction_smem_budget_bytes": capacity,
        }


def test_scalar_side_loads_run_the_reference_program() -> None:
    loops = cute_epilogue.position_loops(_fresh_code(FORMS["scalar_side_loads"]))
    reference = cute_epilogue.position_loops(_reference_code())
    assert len(loops) == len(reference) > 0
    for loop, expected in zip(loops, reference, strict=True):
        statements = cute_epilogue.pointwise_statements(loop)
        assert statements
        assert statements == cute_epilogue.pointwise_statements(expected)
    # One element per tile, proved in bounds by the plan: no runtime predicate.
    loads = [line for line in loops[0] if ".load()" in line]
    assert len(loads) == 2
    assert "row_scale.iterator" in loads[0]
    assert "post.iterator" in loads[1]
    assert not any(" if " in line for line in loads)


def test_narrow_source_tile_lowers_natively() -> None:
    _assert_native(_fresh_code(FORMS["scalar_side_loads"], 64), 32)


@pytest.mark.parametrize("name", VARIANTS)
def test_rules_hold_beyond_the_dist_form(name: str) -> None:
    _assert_native(_fresh_code(VARIANTS[name]), 64)


def test_two_kernel_form_runs_the_fused_contraction() -> None:
    # The GPU tests compare a fused kernel with ``index_value`` followed by
    # ``gate_rows`` bit for bit: the value kernel is the same tcgen05 tile,
    # and its scale and rounding are the fused program's first statements.
    dense = (OPS.a, OPS.w, OPS.row_scale, OPS.post)
    code = cute_epilogue.index_value._bind_isolated(dense).to_code(
        cute_epilogue.dense_config()
    )
    _assert_native(code, 128)

    def operations(render: str) -> list[str]:
        loop = cute_epilogue.position_loops(render)[0]
        return [
            statement.split(" = ", 1)[1]
            for statement in cute_epilogue.pointwise_statements(loop)
        ]

    value = operations(code)
    assert value == ["_ * _", "_ * _", "cutlass.BFloat16(_)"]
    assert operations(_fresh_code(FORMS["scalar_side_loads"]))[:3] == value

    rows = torch.empty([4 * 128, 512], dtype=torch.bfloat16)
    gated = torch.empty([4 * 128, 256], dtype=torch.bfloat16)
    gate = cute_epilogue.gate_rows._bind_isolated((rows, gated, "swiglu"))
    assert not gate.config_spec.tcgen05.search_enabled
    assert "cute.math.exp" in gate.to_code(helion.Config(block_sizes=[1, 128]))


def test_torch_epilogue_pairs_interleaved_groups_of_eight() -> None:
    generator = torch.Generator().manual_seed(0)
    a = torch.randn([2, 3, 5], generator=generator).to(torch.bfloat16)
    w = torch.randn([2, 5, 32], generator=generator).to(torch.bfloat16)
    row_scale = torch.rand([2, 3], generator=generator) + 0.5
    post = torch.rand([2], generator=generator) + 0.5
    product = torch.bmm(a.float(), w.float())
    scaled = ((product * row_scale[:, :, None]) * post[:, None, None]).to(
        torch.bfloat16
    )
    column = torch.arange(16)
    first = column // 8 * 16 + column % 8
    for value, source in (
        ("scaled", scaled.float()),
        ("rounded", product.to(torch.bfloat16).float()),
        ("raw", product),
    ):
        expected = cute_epilogue.gate(
            source[:, :, first], source[:, :, first + 8], "swiglu"
        ).to(torch.bfloat16)
        actual = cute_epilogue.torch_epilogue(a, w, row_scale, post, "swiglu", value)
        assert actual.shape == (2, 3, 16)
        assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))


def test_other_compaction_ratio_and_side_load_index() -> None:
    bound = cute_epilogue.quarter._bind_isolated((OPS.a, OPS.w, OPS.stripes))
    code = bound.to_code(cute_epilogue.dense_config())
    _assert_native(code, 32)
    # ``stripes[2 * e + 1]``: a tile-uniform index, proved inside [1, 2E - 1].
    (load,) = (
        line for line in cute_epilogue.position_loops(code)[0] if ".load()" in line
    )
    assert "stripes.iterator" in load
    assert "cutlass.Int32(2) * cutlass.Int32(tile_offset_0)" in load
    assert " if " not in load
    # A 64-column tile would store 16 columns: no ownership layout.
    with pytest.raises(exc.BackendUnsupported, match="C-RESIDENCY"):
        bound.to_code(cute_epilogue.dense_config(64))


def test_index_arithmetic_is_evaluated_per_element() -> None:
    table = torch.empty([128 * 256], dtype=torch.float32)
    bound = cute_epilogue.arange_address._bind_isolated((OPS.a, OPS.w, table))
    code = bound.to_code(cute_epilogue.dense_config())
    _assert_native(code, 64)
    loop = "\n".join(cute_epilogue.position_loops(code)[0])
    # ``hl.arange`` is the destination column, ``tile.begin // 2`` its origin.
    assert "cutlass.Int32(tcgen05_epi_coord[1]) % cutlass.Int32(64)" in loop
    assert "cutlass.Int32(tile_offset_2) // cutlass.Int32(2)" in loop
    # A computed address keeps its runtime bounds predicate, in the type of
    # the kernel's indices (Int64 under ``HELION_INDEX_DTYPE=int64``).
    index_type = bound.env.index_type()
    assert index_type in ("cutlass.Int32", "cutlass.Int64")
    assert f"< {index_type}(32768) else cutlass.Float32(0)" in loop


def test_product_of_the_lane_coordinate_takes_the_whole_coordinate() -> None:
    column_scale = torch.empty([OPS.w.shape[2]], dtype=torch.float32)
    bound = cute_epilogue.column_pairs._bind_isolated((OPS.a, OPS.w, column_scale))
    code = bound.to_code(cute_epilogue.dense_config())
    _assert_native(code, 64)
    loads = [
        line for line in cute_epilogue.position_loops(code)[0] if ".load()" in line
    ]
    assert len(loads) == 2
    assert all("column_scale.iterator" in load for load in loads)
    # Destination column c loads the source columns 2c and 2c + 1 of the tile:
    # 64 and 65 at c = 32, where ``2 * c % 64`` would be 0 and 1.
    column = "(cutlass.Int32(tcgen05_epi_coord[1]) % cutlass.Int32(64))"
    assert f"cutlass.Int32(cutlass.Int32(2) * {column})" in loads[0]
    assert f"cutlass.Int32(cutlass.Int32(1) + cutlass.Int32(2) * {column})" in loads[1]


@pytest.mark.parametrize("step", [-1, 1])
def test_remainder_of_a_tile_uniform_index_is_pythons(step: int) -> None:
    # ``post[(e + step * m.begin) % 3]`` is proved inside [0, 2] by Python's
    # remainder.  CuTe's ``%`` keeps the dividend's sign (-128 % 3 is -2, an
    # element before ``post``), so a dividend that can be negative takes the
    # helper with Python's semantics.  For ``step`` -1 the dividend is
    # ``e - m.begin`` as sympy before 1.15 holds it, which takes the helper,
    # and ``e + 2 * m.begin`` from 1.15 on, the same remainder of a dividend
    # that is never negative.
    bound = cute_epilogue.wrapped_scale._bind_isolated((OPS.a, OPS.w, OPS.post, step))
    assert bound.config_spec.tcgen05.search_enabled
    code = bound.to_code(cute_epilogue.dense_config())
    _assert_native(code, 64)
    (load,) = (
        line for line in cute_epilogue.position_loops(code)[0] if ".load()" in line
    )
    assert "post.iterator" in load
    assert " if " not in load
    python_mod = "_cute_python_mod(" in load
    assert python_mod == ("cutlass.Int32(-1) * cutlass.Int32(tile_offset_1)" in load)
    assert (") % cutlass.Int32(3)" in load) != python_mod
    assert ("import python_mod as _cute_python_mod" in code) == python_mod
    if step > 0:
        assert not python_mod
    else:
        assert python_mod or ("cutlass.Int32(2) * cutlass.Int32(tile_offset_1)" in load)


def test_caller_owned_output_needs_disjoint_side_loads() -> None:
    form = ("scaled", "swiglu", "none")
    bound = _caller(form)
    assert bound.config_spec.tcgen05.search_enabled
    _assert_native(bound.to_code(cute_epilogue.dense_config()), 64)

    # ``row_scale`` and ``out`` are views of one buffer.
    experts, rows, columns = OPS.out.shape
    buffer = torch.empty([experts * rows * columns // 2], dtype=torch.float32)
    out = buffer.view(torch.bfloat16).view(experts, rows, columns)
    row_scale = buffer[: experts * rows].view(experts, rows)
    aliased = cute_epilogue.dist_caller._bind_isolated(
        (OPS.a, OPS.w, row_scale, OPS.post, OPS.edges, out, *form)
    )
    state = aliased.config_spec.tcgen05
    assert not state.search_enabled
    assert state.epilogue_decline is not None
    assert state.epilogue_decline.code == "E-ALIAS"
    assert state.epilogue_decline.node == "load"


def test_pairing_wider_than_a_residency_subtile_is_refused_per_config() -> None:
    bound = _fresh(("scaled", "swiglu", "arange", "none", 32))
    state = bound.config_spec.tcgen05
    assert state.search_enabled
    with pytest.raises(exc.BackendUnsupported) as error:
        bound.to_code(cute_epilogue.dense_config())
    message = str(error.value)
    assert "thread-local epilogue ownership proof rejected this config" in message
    assert "C-RESIDENCY" in message
    assert state.epilogue_decline is None
    assert state.epilogue_plan_decline is not None
    assert state.epilogue_plan_decline.code == "C-RESIDENCY"


def test_config_level_declines_name_a_node(monkeypatch: pytest.MonkeyPatch) -> None:
    # Refused with the plan in hand: the store.
    masked = _caller(MASKED["scaled"])
    with pytest.raises(exc.BackendUnsupported) as raised:
        masked.to_code(cute_epilogue.dense_config())
    assert f"(node store at {SOURCE_FILE}:" in str(raised.value)
    assert "hl.store(out, [e, m, cols], result, extra_mask=" in str(raised.value)
    decline = masked.config_spec.tcgen05.epilogue_plan_decline
    assert decline is not None
    assert (decline.code, decline.node) == ("C-SINK", "store")

    # Refused before there is a plan: the contraction.
    fresh = _fresh(FORMS["scalar_side_loads"])
    contraction = "acc = torch.addmm(acc, a[e, m, k], w[e, k, n])"
    with pytest.raises(exc.BackendUnsupported) as raised:
        fresh.to_code(cute_epilogue.dense_config(tcgen05_cluster_m=2))
    assert f"(node acc at {SOURCE_FILE}:" in str(raised.value)
    assert contraction in str(raised.value)
    decline = fresh.config_spec.tcgen05.epilogue_plan_decline
    assert decline is not None
    assert (decline.code, decline.node) == ("C-RESIDENCY", "acc")

    # A proof that ends in an exception of its own: the contraction too.
    def no_lane_facts(ownership: object, itemsize: int) -> tuple[str, int]:
        raise ValueError("no lane facts")

    monkeypatch.setattr(fragment_epilogue, "_destination_lane_facts", no_lane_facts)
    with pytest.raises(exc.BackendUnsupported) as raised:
        fresh.to_code(cute_epilogue.dense_config())
    assert (
        "C-RESIDENCY: the ownership proof ended in ValueError: no lane facts "
        f"(node acc at {SOURCE_FILE}:"
    ) in str(raised.value)
    assert contraction in str(raised.value)


def _masked(bound: BoundKernel) -> bool:
    return cute_mma.tcgen05_fragment_epilogue_masked(
        bound.host_function.device_ir.graphs
    )


def test_row_mask_on_a_fresh_output_is_kept() -> None:
    # A fresh output gets the masked program of a caller's tensor: what the
    # rows a mask excludes hold in it is torch's to say (``torch.empty`` can
    # be filled), so the program does not store them.
    bound = _fresh(MASKED_FRESH)
    assert bound.config_spec.tcgen05.search_enabled
    assert _masked(bound)
    default = bound.config_spec.default_config()
    assert default["tcgen05_c_store_mode"] == "direct"
    code = bound.to_code(default)
    (mask,) = cute_epilogue.row_mask_statements(code)
    # The live count, ``edges[e + 1] - edges[e]``.
    assert sum("edges.iterator" in statement for statement in mask) == 2
    assert code.count("pred=tcgen05_compact_store_pred") == 2
    with pytest.raises(exc.BackendUnsupported, match="C-SINK"):
        bound.to_code(cute_epilogue.dense_config())


def test_row_mask_computes_with_the_tile_index_in_its_dtype() -> None:
    # ``row * row`` of an Int64 ``tile.index`` does not wrap where an Int32
    # product does: the mask's arithmetic takes the index in the dtype the
    # program gives it, the kernel's index dtype.
    form = ("rounded", "swiglu", "squared")
    index_type = _caller(form).env.index_type()
    assert index_type in ("cutlass.Int32", "cutlass.Int64")
    code = _direct_code(form)
    (index,) = (
        line.strip()
        for line in code.splitlines()
        if line.strip().startswith("tcgen05_epi_index = ")
    )
    begin = "cutlass.Int32(tile_offset_1) + cutlass.Int32("
    wide = "cutlass.Int64(" if index_type == "cutlass.Int64" else ""
    assert index.startswith(f"tcgen05_epi_index = {wide}{begin}")
    assert "tcgen05_epi_index * tcgen05_epi_index" in code


@pytest.mark.parametrize("name", MASKED)
def test_row_mask_predicates_the_direct_store(name: str) -> None:
    bound = _caller(MASKED[name])
    state = bound.config_spec.tcgen05
    assert state.search_enabled
    assert _masked(bound)
    code = _direct_code(MASKED[name])
    assert cute_epilogue.FRAGMENT_LOOP in code
    assert "tcgen05_d_tma" not in code
    # One evaluation of the row predicate per tile: the ownership data proves
    # a thread's destination registers lie in one row.
    (mask,) = cute_epilogue.row_mask_statements(code)
    assert "_cD_subtile[0]" in mask[0]
    assert not any(" if " in statement for statement in mask)
    # Every destination subtile is stored by one predicated copy ...
    copies = re.findall(r"cute\.copy\(tcgen05_simt_atom, .*", code)
    assert len(copies) == 2
    assert all("pred=tcgen05_compact_store_pred" in copy for copy in copies)
    # ... in 16-byte packets: the proved alignment is asserted on the pointer.
    assert (
        "tcgen05_num_bits = min(min(out.iterator.alignment, 16) * 8, "
        "cute.size(tcgen05_mcld) * cutlass.BFloat16.width)"
    ) in code
    assert code.count("assumed_align=min(out.iterator.alignment, 16)") == 2

    # The TMA store writes whole tiles: refused for this program.
    with pytest.raises(exc.BackendUnsupported) as error:
        bound.to_code(cute_epilogue.dense_config())
    assert "C-SINK: a row-masked store needs the register-direct store" in str(
        error.value
    )
    assert "tcgen05_c_store_mode='direct'" in str(error.value)
    assert state.epilogue_plan_decline is not None
    assert state.epilogue_plan_decline.code == "C-SINK"


def test_row_mask_conjuncts_are_separate_statements() -> None:
    (mask,) = cute_epilogue.row_mask_statements(_direct_code(MASKED["window"]))
    comparisons = [
        match.group(1)
        for statement in mask
        if (match := re.fullmatch(r"v_\d+ = operator\.(\w+)\(.*\)", statement))
    ]
    assert comparisons == ["ge", "lt"]
    conjunctions = [statement for statement in mask if " & " in statement]
    assert len(conjunctions) == 1
    assert re.fullmatch(
        r"v_\d+ = tcgen05_epi_value_\d+ & tcgen05_epi_value_\d+", conjunctions[0]
    )
    # No boolean chain for the DSL's preprocessor to expand.
    assert not any(" and " in statement or " or " in statement for statement in mask)
    # ``edges[e]`` and ``edges[e + 1]``: proved in bounds, loaded once per tile.
    loads = [statement for statement in mask if ".load()" in statement]
    assert len(loads) == 2
    assert all("edges.iterator" in load for load in loads)


def test_thread_local_seed_plants_the_direct_store_for_a_row_mask() -> None:
    bound = _caller(MASKED["scaled"])
    default = bound.config_spec.default_config()
    assert default["tcgen05_c_store_mode"] == "direct"
    code = bound.to_code(default)
    assert cute_epilogue.FRAGMENT_LOOP in code
    assert "pred=tcgen05_compact_store_pred" in code
    unmasked = _caller(("scaled", "swiglu", "none")).config_spec.default_config()
    assert unmasked.get("tcgen05_c_store_mode", "normal") == "normal"


def test_compact_direct_store_writes_16_byte_packets() -> None:
    # Unmasked too: the alignment argument does not depend on the mask.
    code = _fresh(FORMS["scalar_side_loads"]).to_code(
        cute_epilogue.dense_config(tcgen05_c_store_mode="direct")
    )
    assert "pred=" not in code
    assert code.count("cute.copy(tcgen05_simt_atom, tcgen05_tTR_rD, ") == 2
    assert "tcgen05_num_bits = min(min(out.iterator.alignment, 16) * 8, " in code
    assert code.count("assumed_align=min(out.iterator.alignment, 16)") == 2


def _ownership(
    rows: int,
    columns: int,
    slot: Callable[[int, int], tuple[int, int, int]],
) -> fragment_epilogue._FragmentOwnership:
    """A destination layout: ``slot(row, column)`` is (thread, subtile, register)."""
    slots = tuple(
        fragment_epilogue._FragmentSlot(*slot(row, column))
        for row in range(rows)
        for column in range(columns)
    )
    registers = 1 + max(slot.register for slot in slots)
    return fragment_epilogue._FragmentOwnership(
        source_shape=(rows, columns),
        destination_shape=(rows, columns),
        source_slots=slots,
        destination_slots=slots,
        source_subtile_count=1,
        destination_subtile_count=1 + max(slot.subtile for slot in slots),
        source_register_count=registers,
        destination_register_count=registers,
        thread_count=1 + max(slot.thread for slot in slots),
    )


@pytest.mark.parametrize(
    ("columns", "slot", "itemsize", "expected"),
    [
        # A thread per row: one predicate per lane, two 16-byte packets.
        (16, lambda row, column: (row, 0, column), 2, ("lane", 8)),
        (16, lambda row, column: (row, 0, column), 4, ("lane", 4)),
        # The second subtile of a thread is another row.
        (
            16,
            lambda row, column: ((row + column // 8) % 4, column // 8, column % 8),
            2,
            ("subtile", 8),
        ),
        # A thread's subtile spans the rows: only a packet is in one row.
        (
            16,
            lambda row, column: (column // 8, 0, 8 * row + column % 8),
            2,
            ("packet", 8),
        ),
        # Twelve columns are not whole 16-byte packets.
        (12, lambda row, column: (row, 0, column), 2, ("lane", 1)),
        # A packet's registers are not consecutive columns.
        (16, lambda row, column: (row, 0, column ^ 1), 2, ("lane", 1)),
        # Packets start one column late.
        (
            16,
            lambda row, column: (row, 0, (column + 15) % 16),
            2,
            ("lane", 1),
        ),
    ],
)
def test_destination_lane_facts_come_from_the_ownership_data(
    columns: int,
    slot: Callable[[int, int], tuple[int, int, int]],
    itemsize: int,
    expected: tuple[str, int],
) -> None:
    ownership = _ownership(4, columns, slot)
    assert fragment_epilogue._destination_lane_facts(ownership, itemsize) == expected


@pytest.mark.parametrize(
    ("facts", "evaluations", "packet_loop", "element_stores"),
    [
        (("subtile", 8), 2, False, False),
        (("packet", 8), 2, True, False),
        (("packet", 1), 2, True, True),
    ],
)
def test_row_mask_scope_follows_the_lane_facts(
    monkeypatch: pytest.MonkeyPatch,
    facts: tuple[str, int],
    evaluations: int,
    packet_loop: bool,
    element_stores: bool,
) -> None:
    # Today's layouts prove the lane scope; the others are what a layout
    # without that property would get.
    monkeypatch.setattr(
        fragment_epilogue, "_destination_lane_facts", lambda ownership, itemsize: facts
    )
    code = _caller(MASKED["scaled"]).to_code(
        cute_epilogue.dense_config(tcgen05_c_store_mode="direct")
    )
    masks = cute_epilogue.row_mask_statements(code)
    assert len(masks) == evaluations
    assert code.count("pred=tcgen05_compact_store_pred") == 2
    # Per packet: the predicate is evaluated at each packet's first element.
    assert all(
        ("tcgen05_compact_store_coord[0, tcgen05_compact_packet" in mask[0])
        == packet_loop
        for mask in masks
    )
    assert ("tcgen05_num_bits = cutlass.BFloat16.width" in code) == element_stores
    assert ("assumed_align=min(out.iterator.alignment, 16)" in code) == (facts[1] == 8)


def _two_stores() -> BoundKernel:
    return _caller(("rounded", "swiglu", "twice"))


def _window_reduce() -> BoundKernel:
    return cute_epilogue.window_reduce._bind_isolated((OPS.a, OPS.w))


def _shifted_columns() -> BoundKernel:
    return _fresh(("rounded", "swiglu", "shifted", "none", 8))


def _load_out_of_bounds() -> BoundKernel:
    return _fresh(("overrun", "swiglu", "arange", "none", 8))


def _masked_same_shape() -> BoundKernel:
    wide = torch.empty([*OPS.out.shape[:2], OPS.w.shape[2]], dtype=torch.bfloat16)
    return cute_epilogue.masked_same_shape._bind_isolated(
        (OPS.a, OPS.w, OPS.edges, wide)
    )


def _element_mask() -> BoundKernel:
    return _caller(("rounded", "swiglu", "element"))


def _column_mask() -> BoundKernel:
    return _caller(("rounded", "swiglu", "columns"))


def _mask_load_out_of_bounds() -> BoundKernel:
    return _caller(("rounded", "swiglu", "overrun"))


@pytest.mark.parametrize(
    ("bind", "error", "code", "node", "source"),
    [
        (
            _two_stores,
            exc.InvalidConfig,
            "E-LIMIT",
            "store_1",
            "hl.store(out, [e, m, cols], result)",
        ),
        (_window_reduce, exc.InvalidConfig, "E-LIMIT", "peak", "amax(dim=2)"),
        (
            _shifted_columns,
            exc.BackendUnsupported,
            "E-LIMIT",
            "cols",
            "cols = n.begin // 2 + 1 + hl.arange(n.block_size // 2)",
        ),
        (_load_out_of_bounds, exc.InvalidConfig, "E-BOUNDS", "load", "post[e + 1]"),
        (
            _masked_same_shape,
            exc.InvalidConfig,
            "E-LIMIT",
            "store",
            "hl.store(out, [e, m, n], result",
        ),
        (_element_mask, exc.InvalidConfig, "E-MASK", "gt", "extra_mask=result > 0"),
        (
            _column_mask,
            exc.InvalidConfig,
            "E-MASK",
            "lt",
            "extra_mask=reach < edges[e + 1]",
        ),
        (
            _mask_load_out_of_bounds,
            exc.InvalidConfig,
            "E-BOUNDS",
            "load",
            "live = edges[e + 2] - edges[e]",
        ),
    ],
)
def test_decline_names_its_reason(
    bind: object, error: type[Exception], code: str, node: str, source: str
) -> None:
    bound = bind()  # type: ignore[operator]
    with pytest.raises(error) as raised:
        bound.to_code(cute_epilogue.dense_config())
    message = str(raised.value)
    assert f"{code}: " in message
    assert f"(node {node} at {SOURCE_FILE}:" in message
    assert source in message
    # The first line of the store or load the reason is about.
    (line,) = re.findall(rf"at {re.escape(SOURCE_FILE)}:(\d+): ", message)
    assert source in inspect.getsourcelines(cute_epilogue)[0][int(line) - 1]
    state = bound.config_spec.tcgen05
    decline = (
        state.epilogue_plan_decline
        if error is exc.BackendUnsupported
        else state.epilogue_decline
    )
    assert decline is not None
    assert (decline.code, decline.node) == (code, node)
    # The kernel-level declines leave an ordinary kernel behind.
    assert state.search_enabled == (error is exc.BackendUnsupported)


def test_mask_with_more_axes_than_the_value_is_declined() -> None:
    # ``(m.index < live)[None, :, None]`` on a rank-2 value: the planner
    # declines the kernel, where the renderer used to fail inside codegen.
    bound = _caller(("rounded", "swiglu", "leading"))
    state = bound.config_spec.tcgen05
    assert not state.search_enabled
    assert state.epilogue_decline is not None
    assert state.epilogue_decline.code == "E-MASK"
    assert state.epilogue_decline.node == "rows"
    with pytest.raises(exc.InvalidConfig) as raised:
        bound.to_code(cute_epilogue.dense_config(tcgen05_c_store_mode="direct"))
    message = str(raised.value)
    assert "E-MASK: the store mask of shape " in message
    assert "rows = (m.index < live)[None, :, None]" in message


@pytest.mark.parametrize(
    ("mask", "reason", "source"),
    [
        # the elements of an ``hl.arange``
        ("far_arange", "outside Int32", "far = hl.arange("),
        # a tile-uniform operand: ``m.begin + 2**31``
        ("far_operand", "outside Int32", "+ (m.begin + 2**31)"),
        # the constants of a side-load index that is in bounds
        (
            "far_load",
            "outside Int32",
            "live = edges[((e * 2**31) % (2**31 + 1)) % 4]",
        ),
        # a divisor with no range to bound the quotient by
        ("zero_divisor", "can be zero", "// (m.begin + e)"),
    ],
)
def test_index_arithmetic_outside_int32_is_declined(
    mask: str, reason: str, source: str
) -> None:
    # The epilogue computes tile-uniform integers and ``hl.arange`` elements
    # in Int32, whatever dtype they are cast to afterwards.
    state = _caller(("rounded", "swiglu", mask)).config_spec.tcgen05
    assert not state.search_enabled
    decline = state.epilogue_decline
    assert decline is not None
    assert decline.code == "E-LIMIT"
    assert reason in decline.message
    assert decline.location is not None
    assert source in decline.location


def test_store_index_arithmetic_that_wraps_in_its_dtype_is_refused() -> None:
    # Over the integers ``((i + 10**9) * 3) // 3 - 10**9`` is ``i``, and the
    # store at ``n.begin // 2 + that % 64`` writes its tile.  The program
    # computes it in the tensor's dtype: in Int32 the product wraps and the
    # store is a rotation of the tile, which the ownership proof of a config
    # refuses; in Int64 it is the tile.
    with pytest.raises(exc.BackendUnsupported) as raised:
        _fresh_code(("rounded", "swiglu", "wrapped", "none", 8))
    message = str(raised.value)
    assert "ownership proof rejected this config: E-LIMIT: index arithmetic" in message
    assert "[3000000000, 3000000189], outside its dtype int32" in message
    assert "lane = ((lane + 1_000_000_000) * 3) // 3 - 1_000_000_000" in message
    _assert_native(_fresh_code(("rounded", "swiglu", "wide", "none", 8)), 64)


def test_store_index_remainder_by_a_value_that_can_be_zero_is_refused() -> None:
    # ``lane % (n.begin // 2)`` divides by 0 in the first tile.  The proof of
    # the store's columns declines the divisor as it declines a quotient's.
    with pytest.raises(exc.BackendUnsupported) as raised:
        _fresh_code(("rounded", "swiglu", "zero_remainder", "none", 8))
    message = str(raised.value)
    assert "E-LIMIT: index arithmetic" in message
    assert "divides by a value that can be zero" in message
    assert "cols = n.begin // 2 + lane % (n.begin // 2)" in message


def test_arange_that_wraps_in_its_dtype_is_declined() -> None:
    # ``hl.arange(128, 129, dtype=torch.int8)`` holds -128.  Over the integers
    # its third is 42 and the store columns are the tile's; in the program
    # the third is -43 and the columns are a rotation of the tile.
    state = _fresh(("rounded", "swiglu", "narrow", "none", 8)).config_spec.tcgen05
    assert not state.search_enabled
    decline = state.epilogue_decline
    assert decline is not None
    assert decline.code == "E-LIMIT"
    assert "a value in [128, 128], outside its dtype int8" in decline.message
    assert decline.location is not None
    assert "third = hl.arange(128, 129, dtype=torch.int8) // 3" in decline.location


@pytest.mark.parametrize(
    ("columns", "source"),
    [
        ("modulus", "seven = hl.arange(7, 8, dtype=torch.int8) % 129"),
        ("quotient", "zero = hl.arange(7, 8, dtype=torch.int8) // 129"),
        ("modulus_0d", "seven = hl.arange(7, 8, dtype=torch.int8) % divisor"),
        ("quotient_0d", "zero = hl.arange(7, 8, dtype=torch.int8) // divisor"),
    ],
)
def test_store_index_operand_outside_its_dtype_is_refused(
    columns: str, source: str
) -> None:
    # The program converts a constant to the dtype of its operation first,
    # and a tensor without dims as well (type promotion takes it for a
    # scalar): an int8 holds 129 as -127, so ``7 % 129`` is -120 and
    # ``7 // 129`` is -1 there, where the proof would read 7 and 0 and see
    # the tile.
    with pytest.raises(exc.BackendUnsupported) as raised:
        _fresh_code(("rounded", "swiglu", columns, "none", 8))
    message = str(raised.value)
    assert "E-LIMIT: index arithmetic takes the operand 129" in message
    assert "[129, 129], outside its dtype int8" in message
    assert source in message


@pytest.mark.parametrize(
    "columns",
    ["fitting", "fitting_0d", "modulus_1d", "quotient_1d", "widened_square"],
)
def test_store_index_operand_its_dtype_holds_is_read_as_written(columns: str) -> None:
    # A divisor an int8 holds, as a constant or as a tensor without dims;
    # 129 in a tensor of one element, whose dim makes the operation int64;
    # and an int32 square under an int64 remainder, which widens it: a
    # conversion that changes no value asks nothing of the operand's range,
    # which the proofs do not compute for a square.
    _assert_native(_fresh_code(("rounded", "swiglu", columns, "none", 8)), 64)


def test_window_reduction_reason_reaches_the_generic_config_error() -> None:
    # A GEMM tile on a kernel that is not a tcgen05 kernel is refused as a
    # generic config before any tcgen05 knob is looked at: that error names
    # the epilogue's decline too, and only for a config that asks for tcgen05.
    bound = _window_reduce()
    with pytest.raises(exc.InvalidConfig) as raised:
        bound.to_code(cute_epilogue.dense_config())
    assert "has no thread budget left" in str(raised.value)
    assert "E-LIMIT: reduction" in str(raised.value)
    assert "reductions over windows of a tile are not built" in str(raised.value)
    assert bound.config_spec.tcgen05.epilogue_decline_note({"block_sizes": []}) == ""


@helion.kernel(backend="cute", static_shapes=True, fast_math=False)
def through_an_instruction(
    a: torch.Tensor, w: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    """A batched product moved through an instruction that is not declared
    pure on its way to the store."""
    for batch, m, n in hl.tile(
        (a.shape[0], a.shape[1], w.shape[2]), block_size=(1, None, None)
    ):
        e = batch.begin
        acc = hl.zeros([m, n], dtype=torch.float32)
        for k in hl.tile(a.shape[2]):
            acc = torch.addmm(acc, a[e, m, k], w[e, k, n])
        moved = hl.inline_asm_elementwise(
            "mov.b32 $0, $1;", "=f,f", [acc], dtype=torch.float32, is_pure=False, pack=1
        )
        out[e, m, n] = moved.to(torch.bfloat16)
    return out


def test_decline_names_a_function_without_its_address() -> None:
    # The repr of a function holds an address, which differs from run to run.
    bound = through_an_instruction._bind_isolated((OPS.a, OPS.w, OPS.out))
    decline = bound.config_spec.tcgen05.epilogue_decline
    assert decline is not None
    assert decline.code == "E-NODE"
    assert decline.message == "inline_asm_elementwise is not an epilogue operator"


def test_decline_is_logged(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.INFO, logger="helion._compiler.cute.tcgen05_config"):
        cute_epilogue.dist_caller._bind_isolated(
            (
                OPS.a,
                OPS.w,
                OPS.row_scale,
                OPS.post,
                OPS.edges,
                OPS.out,
                "rounded",
                "swiglu",
                "twice",
            )
        )
    messages = [record.getMessage() for record in caplog.records]
    assert sum("E-LIMIT: 2 stores read one accumulator" in m for m in messages) == 1


def test_every_decline_has_a_code() -> None:
    source = inspect.getsource(fragment_epilogue)
    assert "_UnsupportedFragment(" in source
    assert not re.search(r"raise _UnsupportedFragment\s*$", source, re.MULTILINE)
    codes = set(re.findall(r'"([EC]-[A-Z]+)"', source))
    assert codes == {
        "E-NODE",
        "E-REGION",
        "E-MASK",
        "E-BOUNDS",
        "E-ALIAS",
        "E-STORE",
        "E-LIMIT",
        "C-RESIDENCY",
    }


@helion.kernel(backend="cute", static_shapes=True, fast_math=False)
def shifted_loop(
    a: torch.Tensor, w: torch.Tensor, post: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    """The gate of a batched product scaled by ``post[e]`` whose batch loop
    begins at 1."""
    for batch, m, n in hl.tile(
        [1, 0, 0],
        [a.shape[0] + 1, a.shape[1], w.shape[2]],
        block_size=[1, None, None],
    ):
        e = batch.begin
        acc = hl.zeros([m, n], dtype=torch.float32)
        for k in hl.tile(a.shape[2]):
            acc = torch.addmm(acc, a[e, m, k], w[e, k, n])
        v = (acc * post[e]).to(torch.bfloat16)
        panels = v.reshape(m.block_size, n.block_size // 16, 2, 8).permute(0, 1, 3, 2)
        x, y = hl.split(panels)
        x = x.reshape(m.block_size, n.block_size // 2).float()
        y = y.reshape(m.block_size, n.block_size // 2).float()
        cols = n.begin // 2 + hl.arange(n.block_size // 2)
        hl.store(
            out, [e, m, cols], cute_epilogue.gate(x, y, "swiglu").to(torch.bfloat16)
        )
    return out


def test_loop_that_does_not_begin_at_zero_is_declined() -> None:
    # The loop has the extent of the product's operands, so the contraction
    # stays a tcgen05 candidate; the bounds proof of ``post[e]`` would take
    # ``e`` from 0.
    batches = OPS.a.shape[0] + 1
    post = torch.empty([batches], dtype=torch.float32)
    out = torch.empty(
        [batches, OPS.a.shape[1], OPS.w.shape[2] // 2], dtype=torch.bfloat16
    )
    bound = shifted_loop._bind_isolated((OPS.a, OPS.w, post, out))
    state = bound.config_spec.tcgen05
    assert not state.search_enabled
    decline = state.epilogue_decline
    assert decline is not None
    assert decline.code == "E-LIMIT"
    with pytest.raises(exc.InvalidConfig, match="E-LIMIT: a loop of the kernel"):
        bound.to_code(cute_epilogue.dense_config())


@helion.kernel(backend="cute", static_shapes=True, fast_math=False)
def shifted_program(
    a: torch.Tensor, w: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    """Two float64 functions of the accumulator (outside the TensorSSA epilogue
    chain), stored at the begin of a batch tile whose loop begins at 1: none of
    the later forms."""
    for batch, m, n in hl.tile(
        [1, 0, 0],
        [a.shape[0] + 1, a.shape[1], w.shape[2]],
        block_size=[1, None, None],
    ):
        e = batch.begin
        acc = hl.zeros([m, n], dtype=torch.float32)
        for k in hl.tile(a.shape[2]):
            acc = torch.addmm(acc, a[e, m, k], w[e, k, n])
        v = acc.to(torch.float64)
        out[e, m, n] = (torch.sin(v) + torch.cos(v)).to(torch.bfloat16)
    return out


def test_loop_that_does_not_begin_at_zero_refuses_a_program_in_no_later_form() -> None:
    # The same loop around a program that names none of the later forms.  Its
    # kernel was a candidate that no config planned (a rank-2 value) and
    # stays one; the program is new to the planner all the same, and each
    # config is refused as the kernel of a later form is at bind.
    out = torch.empty(
        [OPS.a.shape[0], OPS.a.shape[1], OPS.w.shape[2]], dtype=torch.bfloat16
    )
    bound = shifted_program._bind_isolated((OPS.a, OPS.w, out))
    assert bound.config_spec.tcgen05.search_enabled
    for config in (bound.config_spec.default_config(), cute_epilogue.dense_config()):
        with pytest.raises(
            exc.BackendUnsupported,
            match="rejected this config: E-LIMIT: a loop of the kernel",
        ):
            bound.to_code(config)


@helion.kernel(backend="cute", static_shapes=True, fast_math=False)
def live_tiles(
    a: torch.Tensor,
    w: torch.Tensor,
    row_scale: torch.Tensor,
    post: torch.Tensor,
    edges: torch.Tensor,
    out: torch.Tensor,
) -> torch.Tensor:
    """The scaled product of ``dist_value`` for the tiles that hold live rows:
    the contraction and its epilogue run under a data-dependent ``if``."""
    for batch, m, n in hl.tile(
        (a.shape[0], a.shape[1], w.shape[2]), block_size=(1, None, None)
    ):
        e = batch.begin
        if m.begin < edges[e + 1] - edges[e]:
            acc = hl.zeros([m, n], dtype=torch.float32)
            for k in hl.tile(a.shape[2]):
                acc = torch.addmm(acc, a[e, m, k], w[e, k, n])
            out[e, m, n] = ((acc * row_scale[e, m].unsqueeze(1)) * post[e]).to(
                torch.bfloat16
            )
    return out


def test_epilogue_under_a_data_dependent_if_keeps_the_generic_lowering() -> None:
    # The branch hands nothing on; the program lacks the later forms' split,
    # and the kernel binds for its generic lowering as before.
    out = torch.empty(
        [OPS.a.shape[0], OPS.a.shape[1], OPS.w.shape[2]], dtype=torch.bfloat16
    )
    bound = live_tiles._bind_isolated(
        (OPS.a, OPS.w, OPS.row_scale, OPS.post, OPS.edges, out)
    )
    state = bound.config_spec.tcgen05
    assert not state.search_enabled
    decline = state.epilogue_decline
    assert decline is not None
    assert decline.code == "E-LIMIT"
    assert "tcgen05" not in bound.to_code(bound.config_spec.default_config())
    with pytest.raises(exc.InvalidConfig, match="E-LIMIT: a program in these"):
        bound.to_code(cute_epilogue.dense_config(pid_type="flat"))


def _paired_gate(acc: torch.Tensor, m: hl.Tile, n: hl.Tile) -> torch.Tensor:
    """The paired gate of the rounded accumulator.  Written in a function, it
    binds no name of the kernel that calls it."""
    v = acc.to(torch.bfloat16)
    panels = v.reshape(m.block_size, n.block_size // 16, 2, 8).permute(0, 1, 3, 2)
    x, y = hl.split(panels)
    x = x.reshape(m.block_size, n.block_size // 2).float()
    y = y.reshape(m.block_size, n.block_size // 2).float()
    return cute_epilogue.gate(x, y, "swiglu").to(torch.bfloat16)


def _two_functions(acc: torch.Tensor) -> torch.Tensor:
    """Two float64 functions of the accumulator: outside the TensorSSA epilogue
    chain and none of the later forms."""
    v = acc.to(torch.float64)
    return (torch.sin(v) + torch.cos(v)).to(torch.bfloat16)


@helion.kernel(backend="cute", static_shapes=True, fast_math=False)
def rebound_under_if(
    a: torch.Tensor,
    w: torch.Tensor,
    edges: torch.Tensor,
    out: torch.Tensor,
    branch: Annotated[str, hl.constexpr],
    program: Annotated[str, hl.constexpr],
) -> torch.Tensor:
    """A contraction and its epilogue under an ``if`` that binds the
    accumulator again right after the store, so the branch hands no program
    value on.  The ``if`` tests loaded data, a tile's position or a block
    size; the program is the paired gate (a later form) or
    ``_two_functions``."""
    for batch, m, n in hl.tile(
        (a.shape[0], a.shape[1], w.shape[2]), block_size=(1, None, None)
    ):
        e = batch.begin
        if branch == "data":
            live = m.begin < edges[e + 1] - edges[e]
        elif branch == "place":
            live = m.begin + 64 <= a.shape[1]
        else:
            live = m.block_size > 32
        if live:
            acc = hl.zeros([m, n], dtype=torch.float32)
            for k in hl.tile(a.shape[2]):
                acc = torch.addmm(acc, a[e, m, k], w[e, k, n])
            if program == "gate":
                # The columns stand in the store: a name bound to them here
                # would be a program value that the branch hands on.
                hl.store(
                    out,
                    [e, m, n.begin // 2 + hl.arange(n.block_size // 2)],
                    _paired_gate(acc, m, n),
                )
            else:
                out[e, m, n] = _two_functions(acc)
            acc = hl.zeros([m, n], dtype=torch.float32)
    return out


def _rebound(branch: str, program: str) -> BoundKernel:
    columns = OPS.w.shape[2] // (2 if program == "gate" else 1)
    out = torch.empty([OPS.a.shape[0], OPS.a.shape[1], columns], dtype=torch.bfloat16)
    return rebound_under_if._bind_isolated(
        (OPS.a, OPS.w, OPS.edges, out, branch, program)
    )


@pytest.mark.parametrize("branch", ["data", "place"])
def test_later_form_under_an_if_of_the_device_is_declined(branch: str) -> None:
    # The region check passes (the branch hands on the new accumulator, no
    # program value), and so do the planner's other questions.  The kernel
    # declines the scalar exchange under a device branch. A persistent
    # tcgen05 schedule here also lacks a role-partitioning proof.
    bound = _rebound(branch, "gate")
    state = bound.config_spec.tcgen05
    assert not state.search_enabled
    decline = state.epilogue_decline
    assert decline is not None
    assert decline.code == "E-REGION"
    assert "an `if` that the device decides" in decline.message
    assert decline.location is not None
    assert decline.location.endswith("if live:")
    with pytest.raises(exc.BackendUnsupported, match="consumed by split"):
        bound.to_code(bound.config_spec.default_config())
    for pid_type in ("persistent_interleaved", "flat"):
        with pytest.raises(
            exc.InvalidConfig, match="E-REGION: the program's store runs under"
        ):
            bound.to_code(cute_epilogue.dense_config(pid_type=pid_type))


def test_later_form_under_an_if_on_a_block_size_keeps_its_lowering() -> None:
    # Codegen folds a test on block sizes, and a config of 32 rows or fewer
    # leaves the program out: the generic lowering compiles that kernel, the
    # default config among them.  It is no kernel that no other lowering
    # compiles, so it keeps its default and what the default renders.
    bound = _rebound("size", "gate")
    state = bound.config_spec.tcgen05
    assert not state.search_enabled
    decline = state.epilogue_decline
    assert decline is not None
    assert decline.code == "E-LIMIT"
    assert "a config decides this `if`" in decline.message
    default = bound.config_spec.default_config()
    assert default.block_sizes[0] <= 32
    code = bound.to_code(default)
    assert "tcgen05" not in code
    assert ".store(" not in code
    with pytest.raises(exc.InvalidConfig, match="E-LIMIT: a config decides this"):
        bound.to_code(cute_epilogue.dense_config())


@pytest.mark.parametrize("branch", ["data", "place"])
def test_program_in_no_later_form_under_an_if_of_the_device_is_refused(
    branch: str,
) -> None:
    # Its kernel was a candidate that no config planned and stays one; each
    # config is refused by name, the default too.
    bound = _rebound(branch, "functions")
    assert bound.config_spec.tcgen05.search_enabled
    for config in (
        bound.config_spec.default_config(),
        cute_epilogue.dense_config(),
        cute_epilogue.dense_config(pid_type="flat"),
    ):
        with pytest.raises(
            exc.BackendUnsupported,
            match="rejected this config: E-REGION: the program's store runs under",
        ):
            bound.to_code(config)


def test_program_in_no_later_form_under_an_if_on_a_block_size_is_planned() -> None:
    # Codegen emits the taken side inline under every config, so the
    # contraction is one that every tile of the grid runs.
    bound = _rebound("size", "functions")
    assert bound.config_spec.tcgen05.search_enabled
    for config in (bound.config_spec.default_config(), cute_epilogue.dense_config()):
        assert cute_epilogue.FRAGMENT_LOOP in bound.to_code(config)


@helion.kernel(backend="cute", static_shapes=True)
def branch_sum(x: torch.Tensor, edges: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """A reduction over a full slice that stands alone in a branch: a body
    that reduction rolling rolls together with its caller."""
    for t in hl.tile(x.shape[0]):
        total = hl.zeros([t], dtype=torch.float32)
        if t.begin < edges[0]:
            total = x[t, 0, :].sum(-1)
        out[t, 0] = total
    return out


def test_the_walk_to_the_ifs_follows_every_entry_of_a_rolled_graph() -> None:
    # Reduction rolling appends the rolled branch under a new id, points the
    # original entry at the same graph object, and gives the sweep that runs
    # the branch a copy of its own.  From a node of each of these bodies the
    # walk has to reach the ``if`` over it; a walk that kept one id for a
    # graph object ended at the entry nothing calls.
    #
    # No program of the planner stands in such a body: a branch or a loop
    # that holds a store beside the reduction is not rolled, and the root,
    # which is, has no caller.
    bound = branch_sum._bind_isolated(
        (
            torch.empty([256, 4, 4096]),
            torch.zeros([4], dtype=torch.int32),
            torch.empty([256, 4]),
        )
    )
    config = bound.config_spec.default_config()
    config.config["reduction_loops"] = [1024]
    with bound.env, bound.host_function:
        graphs = bound.host_function.device_ir.build_codegen_graphs(config)
        entries: dict[int, list[int]] = {}
        for info in graphs:
            entries.setdefault(id(info.graph), []).append(info.graph_id)
        branches = [info for info in graphs if type(info) is IfGraphInfo]
        # The rolled branch under two ids, and the sweep's copy of it.
        assert any(len(entries[id(info.graph)]) > 1 for info in branches)
        assert len({id(info.graph) for info in branches}) > 1
        for info in branches:
            (node, *_) = info.graph.nodes
            over = cute_mma._ifs_over(graphs, [node])
            assert over, info.graph_id
            for branch in over:
                assert branch.target is _tracing_ops._if
                called = set(control_flow_child_graph_ids(branch))
                assert called & set(entries[id(info.graph)])
                assert not cute_mma._config_picks_the_side(branch)


@helion.kernel(backend="cute", static_shapes=True, fast_math=False)
def caller_rows(
    a: torch.Tensor, w: torch.Tensor, scale: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    """The paired gate of rows scaled by ``scale[m]``, a side load at a tile,
    stored into the caller's tensor."""
    for batch, m, n in hl.tile(
        (a.shape[0], a.shape[1], w.shape[2]), block_size=(1, None, None)
    ):
        e = batch.begin
        acc = hl.zeros([m, n], dtype=torch.float32)
        for k in hl.tile(a.shape[2]):
            acc = torch.addmm(acc, a[e, m, k], w[e, k, n])
        v = (acc * scale[m].unsqueeze(1)).to(torch.bfloat16)
        panels = v.reshape(m.block_size, n.block_size // 16, 2, 8).permute(0, 1, 3, 2)
        x, y = hl.split(panels)
        x = x.reshape(m.block_size, n.block_size // 2).float()
        y = y.reshape(m.block_size, n.block_size // 2).float()
        result = cute_epilogue.gate(x, y, "swiglu").to(torch.bfloat16)
        cols = n.begin // 2 + hl.arange(n.block_size // 2)
        hl.store(out, [e, m, cols], result)
    return out


@helion.kernel(backend="cute", static_shapes=True, fast_math=False)
def caller_index(
    a: torch.Tensor, w: torch.Tensor, scale: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    """The program of ``caller_rows`` in the index idiom: ``scale`` is loaded
    at the row tile's index tensor."""
    for bi, mi, ni in hl.tile(
        [a.shape[0], a.shape[1], w.shape[2]], block_size=[1, None, None]
    ):
        acc = hl.zeros([bi, mi, ni], dtype=torch.float32)
        for ki in hl.tile(a.shape[2]):
            acc = torch.baddbmm(acc, a[bi, mi, ki], w[bi, ki, ni])
        value = (acc * scale[mi.index[None, :, None]]).to(torch.bfloat16)
        panels = value.reshape(
            bi.block_size, mi.block_size, ni.block_size // 16, 2, 8
        ).permute(0, 1, 2, 4, 3)
        x, y = hl.split(panels)
        x = x.reshape(bi.block_size, mi.block_size, ni.block_size // 2).float()
        y = y.reshape(bi.block_size, mi.block_size, ni.block_size // 2).float()
        result = cute_epilogue.gate(x, y, "swiglu").to(torch.bfloat16)
        gate_col = hl.split(ni.index.view(ni.block_size // 16, 2, 8).permute(0, 2, 1))[
            0
        ].reshape(ni.block_size // 2)
        cols = gate_col // 16 * 8 + gate_col % 16
        out[bi.index[:, None, None], mi.index[None, :, None], cols[None, None, :]] = (
            result
        )
    return out


@helion.kernel(backend="cute", static_shapes=True, fast_math=False)
def caller_squared(
    a: torch.Tensor,
    w: torch.Tensor,
    scale: torch.Tensor,
    out: torch.Tensor,
    form: hl.constexpr,  # type: ignore[valid-type]
) -> torch.Tensor:
    """``caller_index`` with rows ``r + d % d``, the tile's rows through a
    remainder by a square: ``d`` is ``(r + 1) * (r + 1)``, or the
    ``centered`` ``(r - 64) * (r - 64) + 1``, whose base crosses 0."""
    for bi, mi, ni in hl.tile(
        [a.shape[0], a.shape[1], w.shape[2]], block_size=[1, None, None]
    ):
        acc = hl.zeros([bi, mi, ni], dtype=torch.float32)
        for ki in hl.tile(a.shape[2]):
            acc = torch.baddbmm(acc, a[bi, mi, ki], w[bi, ki, ni])
        value = (acc * scale[mi.index[None, :, None]]).to(torch.bfloat16)
        panels = value.reshape(
            bi.block_size, mi.block_size, ni.block_size // 16, 2, 8
        ).permute(0, 1, 2, 4, 3)
        x, y = hl.split(panels)
        x = x.reshape(bi.block_size, mi.block_size, ni.block_size // 2).float()
        y = y.reshape(bi.block_size, mi.block_size, ni.block_size // 2).float()
        result = cute_epilogue.gate(x, y, "swiglu").to(torch.bfloat16)
        gate_col = hl.split(ni.index.view(ni.block_size // 16, 2, 8).permute(0, 2, 1))[
            0
        ].reshape(ni.block_size // 2)
        cols = gate_col // 16 * 8 + gate_col % 16
        r = mi.index
        d = (r - 64) * (r - 64) + 1 if form == "centered" else (r + 1) * (r + 1)
        rows = r + d % d
        out[bi.index[:, None, None], rows[None, :, None], cols[None, None, :]] = result
    return out


@pytest.mark.parametrize("form", ["square", "centered"])
def test_remainder_by_a_square_is_planned(form: str) -> None:
    # sympy holds ``(r + 1) * (r + 1)`` as a power.  The divisor's range is
    # read through it as the range of one value's square: positive, also
    # where the base crosses 0 (``(r - 64) * (r - 64) + 1`` is in
    # [1, 4097]), so the store through ``r + d % d`` is the store at the
    # tile's rows that it was before the divisor was asked.
    scale = torch.empty([OPS.out.shape[1]], dtype=torch.bfloat16)
    bound = caller_squared._bind_isolated((OPS.a, OPS.w, scale, OPS.out, form))
    assert bound.config_spec.tcgen05.search_enabled
    _assert_native(bound.to_code(cute_epilogue.dense_config()), 64)


class _SharedIndices(NamedTuple):
    bound: BoundKernel
    lanes: torch.fx.Node
    origin: torch.fx.Node
    modulo: torch.fx.Node
    mixed: torch.fx.Node


@functools.cache
def _shared_index_nodes(size: int = 128) -> _SharedIndices:
    @helion.kernel(backend="cute", static_shapes=True)
    def shared_indices(x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        for t in hl.tile(2, x.size(0)):
            lane = t.index
            p = lane % 3 + lane // 5
            lanes = p % 3 + p // 5
            base = t.begin
            q = base % 3 + base // 5
            origin = q % 3 + q // 5
            mixed = (lanes + origin) + (lanes * origin)
            out[t] = x[lanes] + x[origin] + x[7 % (t.begin // 2)] + x[mixed % x.numel()]
        return out

    bound = shared_indices._bind_isolated((torch.empty(size),))
    (graph,) = bound.host_function.device_ir.graphs
    lanes, origin, modulo, mixed = (
        cast("list[torch.fx.Node]", node.args[1])[0]
        for node in graph.graph.nodes
        if node.target is hl.load
    )
    return _SharedIndices(bound, lanes, origin, modulo, mixed)


def test_uniform_index_reuses_shared_terms_within_one_interpretation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    case = _shared_index_nodes()
    bound, origin = case.bound, case.origin
    binary = Mock(wraps=fragment_epilogue._binary)
    monkeypatch.setattr(fragment_epilogue, "_binary", binary)
    with bound.env, bound.host_function:
        # The same tile begin has a different meaning for each interpretation.
        for start in (7, 15):
            begin = Mock(return_value=fragment_epilogue._Index.constant(start))
            binary.reset_mock()
            result = fragment_epilogue._uniform_index(
                origin.meta["val"], origin, begin=begin
            )
            q = start % 3 + start // 5
            assert result.semantic == q % 3 + q // 5
            begin.assert_called_once_with(0)
            # Both levels have exactly three operations (%3, //5, and +).
            assert binary.call_count == 6


def test_uniform_index_provenance_does_not_invent_a_zero_divisor() -> None:
    case = _shared_index_nodes()
    bound, modulo = case.bound, case.modulo
    with bound.env, bound.host_function:
        # The tile starts at 2. Substituting zero for its begin while
        # collecting provenance would evaluate 7 % (0 // 2).
        assert fragment_epilogue._uniform_block_ids(modulo.meta["val"], modulo) == {0}


def test_uniform_index_bounds_declines_a_divisor_that_folds_to_zero() -> None:
    case = _shared_index_nodes(4)
    bound, modulo = case.bound, case.modulo
    # The value proof models the two-row loop from zero and can therefore
    # only decline its divisor. Shifted loops with a scalar side load are
    # declined when the planner checks the loop origin.
    with (
        bound.env,
        bound.host_function,
        pytest.raises(fragment_epilogue._UnsupportedFragment, match="can be zero"),
    ):
        fragment_epilogue._prove_uniform_index_in_bounds(modulo.meta["val"], 8, modulo)


def test_index_provenance_visits_a_shared_scalar_operand_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    case = _shared_index_nodes()
    collect = Mock(wraps=fragment_epilogue._uniform_block_ids)
    monkeypatch.setattr(fragment_epilogue, "_uniform_block_ids", collect)
    with case.bound.env, case.bound.host_function:
        assert fragment_epilogue._tile_index_block_ids(case.mixed) == {0}
    assert [call.args[1] for call in collect.call_args_list] == [case.origin]


@pytest.mark.parametrize("walk", ["roots", "blocks", "blocks_before_the_forms"])
def test_index_provenance_visits_each_pointwise_node_once(
    walk: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    case = _shared_index_nodes()
    bound, lane = case.bound, case.lanes
    operands = Mock(wraps=fragment_epilogue._pointwise_operands)
    monkeypatch.setattr(fragment_epilogue, "_pointwise_operands", operands)
    with bound.env, bound.host_function:
        if walk == "roots":
            (root,) = fragment_epilogue._tile_index_roots(lane)
            assert root.target is hl.tile_index
        else:
            assert fragment_epilogue._tile_index_block_ids(
                lane, before_the_forms=walk == "blocks_before_the_forms"
            ) == {0}
    visited = [call.args[0] for call in operands.call_args_list]
    assert visited and len(visited) == len(set(visited))


def test_a_power_above_the_grammars_is_refused() -> None:
    # Squaring a value k times is one power of 2**k to sympy, also of a
    # value that stays 0 or 1, which no wrap check stops.  The index grammar
    # takes a power as a product of that many factors and refuses one above
    # its bound, where expanding it would not end.
    bit = fragment_epilogue._Index.variable("bit", 1)
    node = cast("Any", None)

    def power(exponent: int) -> fragment_epilogue._Index:
        return fragment_epilogue._Index(bit.semantic**exponent, bit.bounds)

    assert fragment_epilogue._int32_range(power(16), node) == (0, 1)
    assert power(16).compile()({"bit": 1}) == 1
    for interpret in (
        lambda index: fragment_epilogue._int32_range(index, node),
        lambda index: index.compile(),
        lambda index: index.render({"bit": "bit"}),
    ):
        with pytest.raises(fragment_epilogue._UnsupportedFragment) as raised:
            interpret(power(2**30))
        assert raised.value.code == "E-LIMIT"
        assert "is a power above 16" in raised.value.message
    # The range of a square is the range of one value's square.
    row = fragment_epilogue._Index.variable("row", 127)
    centered = fragment_epilogue._Index((row.semantic - 64) ** 2 + 1, row.bounds)
    assert fragment_epilogue._int32_range(centered, node) == (1, 4097)
    # Powers nest: ``p = (p**16 + 1) // 2`` keeps each exponent at 16 and
    # its value at 0 or 1, in a few terms a step.  A range and an evaluator
    # take a power's base once, and the text, which holds the base once a
    # factor, is refused where it would pass the renderer's limit.
    nested = bit.semantic
    for _ in range(5):
        nested = sympy.floor((nested**16 + 1) / 2)
    index = fragment_epilogue._Index(nested, bit.bounds)
    assert fragment_epilogue._int32_range(index, node) == (0, 1)
    assert index.compile()({"bit": 1}) == 1
    with pytest.raises(fragment_epilogue._UnsupportedFragment) as raised:
        index.render({"bit": "bit"})
    assert raised.value.code == "E-LIMIT"
    assert "nested powers" in raised.value.message
    # An expression that names the term before it twice a step
    # (``p = (p * p + p + 1) // 3``) has few distinct terms and more places
    # than a walk ends on.  An index of more than 128 places is refused
    # where it is built, by its constructor and by its operations, which
    # ask ahead of their simplification; the places are counted over the
    # distinct terms, so sixty such steps are refused at once.
    shared = bit.semantic
    for _ in range(60):
        shared = sympy.Mul(
            sympy.Add(shared, 1, evaluate=False),
            sympy.Add(shared, 2, evaluate=False),
            evaluate=False,
        )
    with pytest.raises(fragment_epilogue._UnsupportedFragment) as raised:
        fragment_epilogue._Index(shared, bit.bounds)
    assert raised.value.code == "E-LIMIT"
    assert "more than 128 terms" in raised.value.message
    left, right = (
        fragment_epilogue._Index(
            sympy.Add(*sympy.symbols(f"{name}:70", integer=True)), bit.bounds
        )
        for name in "xy"
    )
    for combine in (fragment_epilogue._add, fragment_epilogue._mul):
        with pytest.raises(fragment_epilogue._UnsupportedFragment) as raised:
            combine(left, right)
        assert raised.value.code == "E-LIMIT"
        assert "more than 128 terms" in raised.value.message


@helion.kernel(backend="cute", static_shapes=True, fast_math=False)
def caller_begin(
    a: torch.Tensor, w: torch.Tensor, scale: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    """The program of ``caller_rows`` with its store columns computed from the
    column tile's index tensor: none of the later forms, a rank-2 value
    stored at the batch tile's begin."""
    for batch, m, n in hl.tile(
        (a.shape[0], a.shape[1], w.shape[2]), block_size=(1, None, None)
    ):
        e = batch.begin
        acc = hl.zeros([m, n], dtype=torch.float32)
        for k in hl.tile(a.shape[2]):
            acc = torch.addmm(acc, a[e, m, k], w[e, k, n])
        v = (acc * scale[m].unsqueeze(1)).to(torch.bfloat16)
        panels = v.reshape(m.block_size, n.block_size // 16, 2, 8).permute(0, 1, 3, 2)
        x, y = hl.split(panels)
        x = x.reshape(m.block_size, n.block_size // 2).float()
        y = y.reshape(m.block_size, n.block_size // 2).float()
        result = cute_epilogue.gate(x, y, "swiglu").to(torch.bfloat16)
        gate_col = hl.split(n.index.view(n.block_size // 16, 2, 8).permute(0, 2, 1))[
            0
        ].reshape(n.block_size // 2)
        cols = gate_col // 16 * 8 + gate_col % 16
        hl.store(out, [e, m, cols], result)
    return out


@helion.kernel(backend="cute", static_shapes=True, fast_math=False)
def caller_entry_at_the_block_size(
    a: torch.Tensor, w: torch.Tensor, scale: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    """``caller_begin`` scaled by one entry at the batch tile's begin, a later
    form, and stored at the tile's block size through the column tensor."""
    for batch, m, n in hl.tile(
        (a.shape[0], a.shape[1], w.shape[2]), block_size=(1, None, None)
    ):
        e = batch.begin
        acc = hl.zeros([m, n], dtype=torch.float32)
        for k in hl.tile(a.shape[2]):
            acc = torch.addmm(acc, a[e, m, k], w[e, k, n])
        v = (acc * scale[e]).to(torch.bfloat16)
        panels = v.reshape(m.block_size, n.block_size // 16, 2, 8).permute(0, 1, 3, 2)
        x, y = hl.split(panels)
        x = x.reshape(m.block_size, n.block_size // 2).float()
        y = y.reshape(m.block_size, n.block_size // 2).float()
        result = cute_epilogue.gate(x, y, "swiglu").to(torch.bfloat16)
        gate_col = hl.split(n.index.view(n.block_size // 16, 2, 8).permute(0, 2, 1))[
            0
        ].reshape(n.block_size // 2)
        cols = gate_col // 16 * 8 + gate_col % 16
        hl.store(out, [batch.block_size, m, cols], result.unsqueeze(0))
    return out


def test_a_declined_leading_block_size_ends_the_bind_it_ended() -> None:
    # A load of one entry at a scalar of a tile ended this kernel's bind
    # before the forms.  The planner takes that load now, and declines the
    # program for its store, which leads with the tile's block size, at
    # bind: the kernel is no candidate whose every config is refused, and
    # its bind ends as it did.
    scale = torch.empty([OPS.out.shape[0]], dtype=torch.bfloat16)
    with pytest.raises(
        exc.BackendUnsupported, match="a load of one entry at a scalar of a tile"
    ):
        caller_entry_at_the_block_size._bind_isolated((OPS.a, OPS.w, scale, OPS.out))


@helion.kernel(backend="cute", static_shapes=True, fast_math=False)
def caller_mixed(
    a: torch.Tensor, w: torch.Tensor, scale: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    """The program of ``caller_index``, rank-3 values and all, stored through
    the batch and row tiles and a one-dimensional column tensor: none of the
    later forms, and no store the planner took before them."""
    for bi, mi, ni in hl.tile(
        [a.shape[0], a.shape[1], w.shape[2]], block_size=[1, None, None]
    ):
        acc = hl.zeros([bi, mi, ni], dtype=torch.float32)
        for ki in hl.tile(a.shape[2]):
            acc = torch.baddbmm(acc, a[bi, mi, ki], w[bi, ki, ni])
        value = (acc * scale[mi.index[None, :, None]]).to(torch.bfloat16)
        panels = value.reshape(
            bi.block_size, mi.block_size, ni.block_size // 16, 2, 8
        ).permute(0, 1, 2, 4, 3)
        x, y = hl.split(panels)
        x = x.reshape(bi.block_size, mi.block_size, ni.block_size // 2).float()
        y = y.reshape(bi.block_size, mi.block_size, ni.block_size // 2).float()
        result = cute_epilogue.gate(x, y, "swiglu").to(torch.bfloat16)
        gate_col = hl.split(ni.index.view(ni.block_size // 16, 2, 8).permute(0, 2, 1))[
            0
        ].reshape(ni.block_size // 2)
        cols = gate_col // 16 * 8 + gate_col % 16
        out[bi, mi, cols] = result
    return out


@helion.kernel(backend="cute", static_shapes=True, fast_math=False)
def caller_two_reads(
    a: torch.Tensor, w: torch.Tensor, scale: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    """The program of ``caller_index`` with its store rows written from two
    reads of the row tile's index: none of the later forms, and no store the
    planner took before them (of a store that compacts its tile it asked for
    one ``tile.index`` in each subscript)."""
    for bi, mi, ni in hl.tile(
        [a.shape[0], a.shape[1], w.shape[2]], block_size=[1, None, None]
    ):
        acc = hl.zeros([bi, mi, ni], dtype=torch.float32)
        for ki in hl.tile(a.shape[2]):
            acc = torch.baddbmm(acc, a[bi, mi, ki], w[bi, ki, ni])
        value = (acc * scale[mi.index[None, :, None]]).to(torch.bfloat16)
        panels = value.reshape(
            bi.block_size, mi.block_size, ni.block_size // 16, 2, 8
        ).permute(0, 1, 2, 4, 3)
        x, y = hl.split(panels)
        x = x.reshape(bi.block_size, mi.block_size, ni.block_size // 2).float()
        y = y.reshape(bi.block_size, mi.block_size, ni.block_size // 2).float()
        result = cute_epilogue.gate(x, y, "swiglu").to(torch.bfloat16)
        gate_col = hl.split(ni.index.view(ni.block_size // 16, 2, 8).permute(0, 2, 1))[
            0
        ].reshape(ni.block_size // 2)
        cols = gate_col // 16 * 8 + gate_col % 16
        rows = (mi.index // 2) * 2 + mi.index % 2
        out[bi.index[:, None, None], rows[None, :, None], cols[None, None, :]] = result
    return out


@helion.kernel(backend="cute", static_shapes=True, fast_math=False)
def caller_rejoined(
    a: torch.Tensor, w: torch.Tensor, scale: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    """An activation at full width over pairs of columns that are split and
    joined again, stored at the kernel's tiles: the planner has always
    taken it, though the joined value's columns are written ``(n // 2) * 2``,
    which nothing proves to be the tile's."""
    for bi, mi, ni in hl.tile(
        [a.shape[0], a.shape[1], w.shape[2]], block_size=[1, None, None]
    ):
        acc = hl.zeros([bi, mi, ni], dtype=torch.float32)
        for ki in hl.tile(a.shape[2]):
            acc = torch.baddbmm(acc, a[bi, mi, ki], w[bi, ki, ni])
        value = (acc * scale[mi.index[None, :, None]]).to(torch.bfloat16)
        x, y = hl.split(
            value.reshape(bi.block_size, mi.block_size, ni.block_size // 2, 2)
        )
        out[bi, mi, ni] = hl.join(torch.sin(x), torch.cos(y)).reshape(
            bi.block_size, mi.block_size, (ni.block_size // 2) * 2
        )
    return out


@helion.kernel(backend="cute", static_shapes=True, fast_math=False)
def caller_printed(
    a: torch.Tensor, w: torch.Tensor, scale: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    """A rank-2 value stored at the batch tile's begin through index-tensor
    columns, none of the later forms, with a print of a row's value beside
    the store."""
    for batch, m, n in hl.tile(
        (a.shape[0], a.shape[1], w.shape[2]), block_size=(1, None, None)
    ):
        e = batch.begin
        acc = hl.zeros([m, n], dtype=torch.float32)
        for k in hl.tile(a.shape[2]):
            acc = torch.addmm(acc, a[e, m, k], w[e, k, n])
        v = acc.to(torch.bfloat16)
        panels = v.reshape(m.block_size, n.block_size // 16, 2, 8).permute(0, 1, 3, 2)
        x, y = hl.split(panels)
        x = x.reshape(m.block_size, n.block_size // 2).float()
        y = y.reshape(m.block_size, n.block_size // 2).float()
        result = cute_epilogue.gate(x, y, "swiglu").to(torch.bfloat16)
        gate_col = hl.split(n.index.view(n.block_size // 16, 2, 8).permute(0, 2, 1))[
            0
        ].reshape(n.block_size // 2)
        cols = gate_col // 16 * 8 + gate_col % 16
        hl.store(out, [e, m, cols], result)
        hl.device_print("row ", scale[m])
    return out


def test_effect_beside_a_program_without_a_later_form_is_refused() -> None:
    # The planner made a candidate of this kernel all along and planned it
    # under no config (a rank-2 value).  It is still a candidate, and no
    # config is planned: the fragment ownership check refuses the separate
    # effect, which requires real row coordinates for the printed value.
    scale = torch.empty([OPS.out.shape[1]], dtype=torch.bfloat16)
    bound = caller_printed._bind_isolated((OPS.a, OPS.w, scale, OPS.out))
    assert bound.config_spec.tcgen05.search_enabled
    for config in (bound.config_spec.default_config(), cute_epilogue.dense_config()):
        with pytest.raises(exc.BackendUnsupported) as raised:
            bound.to_code(config)
        message = str(raised.value)
        assert "ownership proof rejected this config: E-REGION" in message
        assert "an effect of its own beside the contraction's store" in message
        assert 'hl.device_print("row ", scale[m])' in message


@helion.kernel(backend="cute", static_shapes=True, fast_math=False)
def stored_at_a_scalar(
    a: torch.Tensor,
    w: torch.Tensor,
    out: torch.Tensor,
    where: hl.constexpr,  # type: ignore[valid-type]
) -> torch.Tensor:
    """A program of two float64 functions of the accumulator (outside the
    TensorSSA epilogue chain, which is planned apart), stored at a scalar of
    the unit batch tile: its begin, or its end, id or count, or the tile's
    block size in three spellings (``mixed`` with an index tensor for the
    columns)."""
    for batch, m, n in hl.tile(
        (a.shape[0], a.shape[1], w.shape[2]), block_size=(1, None, None)
    ):
        e = batch.begin
        acc = hl.zeros([m, n], dtype=torch.float32)
        for k in hl.tile(a.shape[2]):
            acc = torch.addmm(acc, a[e, m, k], w[e, k, n])
        v = acc.to(torch.float64)
        result = (torch.sin(v) + torch.cos(v)).to(torch.bfloat16)
        if where == "end":
            out[batch.end, m, n] = result
        elif where == "id":
            out[batch.id, m, n] = result
        elif where == "count":
            out[batch.count, m, n] = result
        elif where == "block_size":
            out[batch.block_size, m, n] = result
        elif where == "block_size, unsqueezed":
            hl.store(out, [batch.block_size, m, n], result.unsqueeze(0))
        elif where == "block_size, mixed":
            cols = n.begin + hl.arange(n.block_size)
            hl.store(out, [batch.block_size, m, cols], result.unsqueeze(0))
        else:
            out[batch.begin, m, n] = result
    return out


def test_scalar_store_subscript_is_its_tiles_begin() -> None:
    # A tile's end, id and count carry the tile's block as its begin does,
    # and a store at the kernel's tiles is emitted at the tile's begin, the
    # slab before the one ``batch.end`` names.  The kernel was a candidate
    # that no config planned (a rank-2 value) and stays one.  The id of the
    # batch tile, one batch wide, is its begin.
    out = torch.empty(
        [OPS.a.shape[0], OPS.a.shape[1], OPS.w.shape[2]], dtype=torch.bfloat16
    )
    config = cute_epilogue.dense_config()
    for where in ("end", "count"):
        bound = stored_at_a_scalar._bind_isolated((OPS.a, OPS.w, out, where))
        assert bound.config_spec.tcgen05.search_enabled
        with pytest.raises(exc.BackendUnsupported) as raised:
            bound.to_code(config)
        message = str(raised.value)
        assert "ownership proof rejected this config: E-STORE" in message
        assert "a scalar store subscript is not the begin of its tile" in message
        assert f"out[batch.{where}, m, n] = result" in message
    for where in ("begin", "id"):
        bound = stored_at_a_scalar._bind_isolated((OPS.a, OPS.w, out, where))
        _assert_native(bound.to_code(config), 128)
    # ``batch.block_size`` names batch 1 on every tile and is traced as the
    # batch tile itself (KNOWN_GAPS.md,
    # tile-block-size-subscript-read-as-the-tile).  A program that is new
    # with the forms does not lead its store with it, whatever the ranks of
    # its value and of its accumulator and whatever its other subscripts.
    # The planner declines it at bind, and the kernel keeps what it had: the
    # candidate that no config planned (a rank-2 value at exact tiles), each
    # config refused for the decline's reason, or no candidate at all (a
    # store through a column tensor that the planner never took).
    for where, candidate in (
        ("block_size", True),
        ("block_size, unsqueezed", True),
        ("block_size, mixed", False),
    ):
        bound = stored_at_a_scalar._bind_isolated((OPS.a, OPS.w, out, where))
        state = bound.config_spec.tcgen05
        assert state.search_enabled == candidate, where
        if candidate:
            with pytest.raises(exc.BackendUnsupported) as raised:
                bound.to_code(config)
            message = str(raised.value)
            assert "ownership proof rejected this config: E-STORE" in message
        else:
            decline = state.epilogue_decline
            assert decline is not None
            assert decline.code == "E-STORE"
            message = f"{decline.message} {decline.location}"
        assert "leads with its batch tile or the tile's block size" in message
        assert "[batch.block_size, m, " in message


@pytest.mark.parametrize(
    "kernel", [caller_rows, caller_index], ids=["tile", "index_tensor"]
)
def test_caller_owned_output_needs_disjoint_loads_at_tiles_too(
    kernel: helion.Kernel[torch.Tensor],
) -> None:
    # ``scale`` is loaded per row, at no tile-uniform index.
    scale = torch.empty([OPS.out.shape[1]], dtype=torch.bfloat16)
    bound = kernel._bind_isolated((OPS.a, OPS.w, scale, OPS.out))
    assert bound.config_spec.tcgen05.search_enabled

    # ``scale`` is the first column of the destination's first batch: the
    # position loops of a tile's later subtiles would load it behind the
    # store of the first.
    out = torch.empty_like(OPS.out)
    aliased = kernel._bind_isolated((OPS.a, OPS.w, out[0, :, 0], out))
    state = aliased.config_spec.tcgen05
    assert not state.search_enabled
    decline = state.epilogue_decline
    assert decline is not None
    assert decline.code == "E-ALIAS"
    assert decline.location is not None
    assert "scale[" in decline.location


def test_a_candidate_that_no_config_planned_stays_one_over_an_aliased_load() -> None:
    # A rank-2 value stored at a tile's begin made a candidate of its kernel
    # before the later forms, and no config planned it: the kernel compiled
    # under none.  A decline would hand it to the generic lowering, so the
    # planner's decline of the aliased load leaves it the candidate it was,
    # and each config is refused for the decline's reason.
    out = torch.empty_like(OPS.out)
    aliased = caller_begin._bind_isolated((OPS.a, OPS.w, out[0, :, 0], out))
    state = aliased.config_spec.tcgen05
    assert state.search_enabled
    assert state.epilogue_decline is None
    for config in (aliased.config_spec.default_config(), cute_epilogue.dense_config()):
        with pytest.raises(
            exc.BackendUnsupported,
            match="ownership proof rejected this config: E-ALIAS: the loaded "
            "tensor is not proved disjoint from the tensors the kernel writes",
        ):
            aliased.to_code(config)


def test_inductor_keeps_only_the_plans_it_had_over_a_callers_output() -> None:
    # Inductor binds a kernel to example tensors of its own, one allocation
    # each, and calls the code with its graph's buffers: disjoint examples
    # say nothing about two views of one buffer.  For its calls a program
    # that loads a host tensor is planned over a caller's output only if the
    # planner took it before it proved anything there: rank-3 values, the
    # accumulator's reads included, in none of the later forms, stored at
    # the kernel's tiles or at index tensors throughout, a compacting store
    # with one ``tile.index`` in each.  A later form is refused, and so are
    # two programs that were candidates before and that no config planned:
    # a rank-2 value stored at a tile's begin and a compacting store whose
    # rows read the tile's index twice.
    scale = torch.empty([OPS.out.shape[1]], dtype=torch.bfloat16)
    args = (OPS.a, OPS.w, scale, OPS.out)
    config = cute_epilogue.dense_config()
    # The third such program, rank-3 values stored through the batch and row
    # tiles and a one-dimensional tensor, leads its store with the batch
    # tile, which the trace does not tell from the tile's block size
    # (KNOWN_GAPS.md, tile-block-size-subscript-read-as-the-tile): it stays
    # the candidate that no config plans.
    mixed = caller_mixed._bind_isolated(args)
    assert mixed.config_spec.tcgen05.search_enabled
    with pytest.raises(
        exc.BackendUnsupported, match="E-STORE: the store leads with its batch tile"
    ):
        mixed.to_code(config)
    for kernel in (caller_rows, caller_begin, caller_two_reads):
        bound = kernel._bind_isolated(args)
        _assert_native(bound.to_code(config), 64)
        with (
            inductor_call_facts(bound, symbolic_input_layouts=False),
            pytest.raises(
                exc.BackendUnsupported, match="E-ALIAS: .* an Inductor graph"
            ),
        ):
            bound.to_code(config)
        # A module exported without its storage facts asks no call which of
        # its tensors share memory: the binding's proof is none for it.
        with (
            bound.env.without_storage_facts(),
            pytest.raises(
                exc.BackendUnsupported, match="E-ALIAS: .* without its storage facts"
            ),
        ):
            bound.to_code(config)
    index = caller_index._bind_isolated(args)
    with inductor_call_facts(index, symbolic_input_layouts=False):
        _assert_native(index.to_code(config), 64)
    with index.env.without_storage_facts():
        _assert_native(index.to_code(config), 64)
    # Exact tiles are the planner's own store, whatever proof equates the
    # value's shape with the tile's: here its columns are ``(n // 2) * 2``.
    full = torch.empty([*OPS.a.shape[:2], OPS.w.shape[2]], dtype=torch.bfloat16)
    rejoined = caller_rejoined._bind_isolated((OPS.a, OPS.w, scale, full))
    with inductor_call_facts(rejoined, symbolic_input_layouts=False):
        _assert_native(rejoined.to_code(config), 128)


def test_calls_that_the_bind_does_not_check_carry_the_launch_guard() -> None:
    # The fused epilogue loads ``scale`` with each subtile of a tile, behind
    # the stores of the tile's earlier subtiles.  A kernel's own launches are
    # checked against the bind, which proved ``scale`` apart from ``out``:
    # their code names no guard.  The calls of an Inductor graph and of a
    # module exported without its storage facts are not: a program that is
    # planned for them (the index idiom) gains the launcher's alias guard
    # over the loaded tensor and the destination, and no other line.
    scale = torch.empty([OPS.out.shape[1]], dtype=torch.bfloat16)
    index = caller_index._bind_isolated((OPS.a, OPS.w, scale, OPS.out))
    config = cute_epilogue.dense_config()
    own_code = index.to_code(config, output_origin_lines=False)
    own = wrapper_plans(own_code)
    assert all(plan["kind"] != ALIAS_KIND for plan in own)
    with index.env.without_storage_facts():
        module_code = index.to_code(config, output_origin_lines=False)
    module = wrapper_plans(module_code)
    (guard_plan,) = (plan for plan in module if plan["kind"] == ALIAS_KIND)
    assert guard_plan["family"] == "fused tcgen05 epilogue"
    assert guard_plan["tensor_names"] == ["scale", "out"]
    assert guard_plan["stored"] == [False, True]
    assert [plan for plan in module if plan["kind"] != ALIAS_KIND] == own
    differing = [
        guarded_line
        for own_line, guarded_line in zip(
            own_code.splitlines(), module_code.splitlines(), strict=True
        )
        if own_line != guarded_line
    ]
    assert len(differing) == 1
    assert "._helion_cute_wrapper_plans = " in differing[0]
    # A graph's buffers: guarded unless the graph gives the destination
    # memory of its own, a copy that it makes of the argument for the call.
    with inductor_call_facts(index, symbolic_input_layouts=False):
        graph = wrapper_plans(index.to_code(config, output_origin_lines=False))
    assert [plan for plan in graph if plan["kind"] == ALIAS_KIND] == [guard_plan]
    with inductor_call_facts(
        index, symbolic_input_layouts=False, cloned_inputs=("out",)
    ):
        copied = wrapper_plans(index.to_code(config, output_origin_lines=False))
    assert all(plan["kind"] != ALIAS_KIND for plan in copied)
    # An output that the kernel allocates is apart from every argument.
    fresh = cute_epilogue.index_value._bind_isolated(
        (OPS.a, OPS.w, OPS.row_scale, OPS.post)
    )
    with fresh.env.without_storage_facts():
        allocated = wrapper_plans(fresh.to_code(config, output_origin_lines=False))
    assert all(plan["kind"] != ALIAS_KIND for plan in allocated)
    # The guard is the epilogue's, with the operands' TensorMaps or without:
    # an A operand that no TensorMap takes (a row stride of K + 1, with the
    # staging of unaligned operands off) is loaded by the scalar producer,
    # and the fused render carries the guard all the same.
    wide = torch.empty([*OPS.a.shape[:2], OPS.a.shape[2] + 1], dtype=torch.bfloat16)
    unstaged = helion.kernel(
        caller_index.fn,
        backend="cute",
        static_shapes=True,
        fast_math=False,
        cute_stage_unaligned_operands=False,
    )
    unaligned = unstaged._bind_isolated(
        (wide[:, :, : OPS.a.shape[2]], OPS.w, scale, OPS.out)
    )
    with unaligned.env.without_storage_facts():
        scalar_code = unaligned.to_code(config, output_origin_lines=False)
    assert cute_epilogue.FRAGMENT_LOOP in scalar_code
    assert "tma_tensor_a" not in scalar_code
    assert [plan["kind"] for plan in wrapper_plans(scalar_code)] == [ALIAS_KIND]

    # The guard that the launcher finds for those plans, on CPU tensors: a
    # call whose ``scale`` lies in the destination is refused, and one with
    # a tensor of its own passes.
    def launch(scale: torch.Tensor, out: torch.Tensor) -> tuple[object, ...]:
        positions = cast("list[int]", guard_plan["tensor_idx"])
        args: list[object] = [None] * (max(positions) + 1)
        args[positions[0]], args[positions[1]] = scale, out
        return tuple(args)

    out = torch.empty_like(OPS.out)
    kernel = SimpleNamespace(_helion_cute_wrapper_plans=module)
    guard = mma_dag_alias_guard(kernel, launch(scale, out))
    assert guard is not None
    guard.check(launch(scale, out))
    with pytest.raises(
        exc.BackendUnsupported,
        match="fused tcgen05 epilogue arguments 'scale' and 'out' alias",
    ):
        guard.check(launch(out[0, :, 0], out))
    unguarded = SimpleNamespace(_helion_cute_wrapper_plans=own)
    assert mma_dag_alias_guard(unguarded, launch(scale, out)) is None


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="full")
def batched_bias(
    a: torch.Tensor,
    w: torch.Tensor,
    bias: torch.Tensor,
    v: torch.Tensor | None,
    out: torch.Tensor,
) -> None:
    for z, y, x in hl.tile([a.size(0), a.size(1), w.size(2)]):
        acc = hl.zeros([z, y, x], dtype=torch.float32)
        for r in hl.tile(a.size(2)):
            acc = torch.baddbmm(acc, a[z, y, r], w[z, r, x])
        if v is None:
            col = (0.25 * bias[y].float()).reshape([y, 1])
            out[z, y, x] = (col - 1.5 * acc).to(a.dtype)
        else:
            col = (0.5 * bias[y].float()).reshape([y, 1])
            value = -2.0 * (col + v[x].float()) + 0.125 * acc.half().float()
            out[z, y, x] = torch.relu(value).half()


@pytest.mark.parametrize(
    ("n", "k", "computed"), [(512, 96, False), (512, 96, True), (192, 80, False)]
)
def test_fragment_search_offers_only_whole_source_tiles(
    n: int, k: int, computed: bool
) -> None:
    b, m = 4, 2304
    dtype = torch.float16 if computed else torch.bfloat16
    args = (
        torch.empty((b, m, k), dtype=dtype),
        torch.empty((b, k, n), dtype=dtype),
        torch.empty(m, dtype=dtype),
        torch.empty(n, dtype=dtype) if computed else None,
        torch.empty((b, m, n), dtype=dtype),
    )
    bound = batched_bias._bind_isolated(args)
    spec = bound.config_spec
    # A 128x256 source has no fragment layout, and a 64-deep K
    # tile leaves a partial tile at K=96.
    allowed = {
        (1, 128, width, depth)
        for width in (64, 128)
        for depth in (16, 32, 64)
        if n % width == 0 and k % depth == 0
    }
    assert tuple(spec.default_config()["block_sizes"]) in allowed
    state = random.getstate()
    try:
        random.seed(931904)
        with bound.env:
            kwargs = LFBOTreeSearch.get_kwargs_from_profile(
                get_effort_profile("full"), bound.settings
            )
            search = LFBOTreeSearch(bound, args, **kwargs)
            population = checked_initial_population(search)
            tiles = {
                tuple(search.config_gen.unflatten(row)["block_sizes"])
                for row in population
            }
    finally:
        random.setstate(state)
    assert tiles <= allowed


def test_plain_batched_store_keeps_its_narrow_seed() -> None:
    # A 64-row seed normalizes to 128 rows. Dropping it leaves a
    # 128x16 default that emits no cute.gemm.
    bound = bind_bmm((2, 1536, 1131, 128), torch.bfloat16, b_k_major=True)
    assert bound.config_spec.default_config()["block_sizes"] == [1, 128, 128, 64]
