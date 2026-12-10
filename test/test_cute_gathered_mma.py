from __future__ import annotations

import ast
import dataclasses
import itertools
from types import SimpleNamespace
from typing import TYPE_CHECKING

import pytest
import torch

import helion
from helion._compiler.cute.collective_matmul import CollectiveMmaSite
from helion._compiler.cute.collective_matmul import _region_write_roots
from helion._compiler.cute.gathered_mma import GatherTensorFacts
from helion._compiler.cute.gathered_mma import _expanded
from helion._compiler.cute.gathered_mma import analyze_gathered_mma_region
from helion._compiler.cute.gathered_mma_codegen import _hoist_group_metadata_loads
from helion._compiler.cute.gathered_mma_codegen import _row_limit
from helion._testing import import_example
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import cpu_target
from helion._testing.cute_codegen import load_generated_module
import helion.language as hl

if TYPE_CHECKING:
    from pathlib import Path

moe_matmul_ogs = import_example("moe_matmul_ogs").moe_matmul_ogs

pytestmark = pytest.mark.cpu_only

SOURCE = """
group = cutlass.Int32(cute.arch.block_idx()[0]) % groups
column_offset = cutlass.Int32(cute.arch.block_idx()[0]) // groups * BN
n = column_offset + cutlass.Int32(cute.arch.thread_idx()[0])
column_mask = cutlass.Int32(cute.arch.thread_idx()[0]) < BN and n < width
begin = (starts.iterator + cutlass.Int32(group) * cutlass.Int32(starts.layout.stride[0])).load()
count = (lengths.iterator + cutlass.Int32(group) * cutlass.Int32(lengths.layout.stride[0])).load()
if count != 0:
    for m_offset in range(cutlass.Int32(0), cutlass.Int32(maximum), cutlass.Int32(BM)):
        for m_lane in range(32):
            m = m_offset + cutlass.Int32(cute.arch.thread_idx()[1]) * 32 + cutlass.Int32(m_lane)
            row_mask = cutlass.Int32(cute.arch.thread_idx()[1]) < 4 and m < maximum
            active = m < count
            safe_m = cutlass.Int32(m) if active else cutlass.Int32(0)
            position = begin + safe_m
            row = (indices.iterator + cutlass.Int32(position) * cutlass.Int32(indices.layout.stride[0])).load() if position < index_length else cutlass.Int32(0)
            total = cutlass.Float32(0.0)
            for k_offset in range(cutlass.Int32(0), cutlass.Int32(inner), cutlass.Int32(BK)):
                for k_lane in range(64):
                    k = k_offset + cutlass.Int32(k_lane)
                    k_mask = k < inner
                    a = (left.iterator + cutlass.Int32(row) * cutlass.Int32(left.layout.stride[0]) + cutlass.Int32(k) * cutlass.Int32(left.layout.stride[1])).load() if cutlass.Int32(row) < source_rows and k_mask else cutlass.Float16(0)
                    b = (right.iterator + cutlass.Int32(group) * cutlass.Int32(right.layout.stride[0]) + cutlass.Int32(k) * cutlass.Int32(right.layout.stride[1]) + cutlass.Int32(n) * cutlass.Int32(right.layout.stride[2])).load() if k_mask and column_mask else cutlass.Float16(0)
                    total = _helion_pending_collective_mma(0, a, b, total)
            rounded = cutlass.Float16(total)
            if active and row_mask and column_mask:
                (result.iterator + cutlass.Int32(row) * cutlass.Int32(result.layout.stride[0]) + cutlass.Int32(n) * cutlass.Int32(result.layout.stride[1])).store(cutlass.Float16(rounded))
"""


def analyze(source: str = SOURCE, *, updates=None, site_updates=None):
    tensors = {
        "left": GatherTensorFacts("cutlass.Float16", (4096, 1024), (1024, 1), 16),
        "right": GatherTensorFacts(
            "cutlass.Float16", (16, 1024, 1024), (1048576, 1024, 1), 16
        ),
        "result": GatherTensorFacts("cutlass.Float16", (4096, 1024), (1024, 1), 16),
        "indices": GatherTensorFacts("cutlass.Int32", (4096,), (1,), 16),
        "lengths": GatherTensorFacts("cutlass.Int32", (16,), (1,), 16),
        "starts": GatherTensorFacts("cutlass.Int32", (17,), (1,), 16),
    }
    constants = {
        "source_rows": 4096,
        "index_length": 4096,
        "inner": 1024,
        "width": 1024,
        "groups": 16,
        "BM": 128,
        "BN": 32,
        "BK": 64,
    }
    site = CollectiveMmaSite(
        0,
        "m",
        "n",
        "k",
        "m_offset",
        "column_offset",
        "k_offset",
        128,
        32,
        64,
        1,
        0,
        "cutlass.Float16",
        None,
    )
    arguments = {
        "boundary_names": set(tensors) | set(constants) | {"maximum"},
        "tensors": tensors,
        "constants": constants,
        "thread_dims": (32, 4, 1),
        "disjoint_pairs": {
            frozenset((a, b)) for a in tensors for b in tensors if a != b
        },
    }
    if updates:
        arguments.update(updates(tensors, constants, arguments))
    if site_updates:
        site = dataclasses.replace(site, **site_updates)
    return analyze_gathered_mma_region(ast.parse(source).body, site, **arguments)


def test_direct_gather_is_admitted_without_index_values() -> None:
    plan = analyze()
    assert plan is not None
    assert (plan.lhs, plan.rhs, plan.output) == ("left", "right", "result")
    assert (plan.group_count, plan.n_size, plan.k_size) == (16, 1024, 1024)
    assert "indices.iterator" in ast.unparse(plan.row)
    # Keep the original masked metadata access and explicit index casts.
    assert "else cutlass.Int32(0)" in ast.unparse(plan.row)
    assert ast.unparse(plan.m_extent) == "cutlass.Int32(maximum)"
    assert "maximum" in ast.unparse(plan.row_predicate)


def _with_tensor_index_domain_masks() -> str:
    return SOURCE.replace(
        "if position < index_length", "if row_mask and position < index_length"
    ).replace("source_rows and k_mask", "source_rows and k_mask and row_mask")


@pytest.mark.parametrize(
    "thread_bound", ["4", "cutlass.Int32(4)", "cutlass.Int64(cutlass.Int32(4))"]
)
def test_tensor_index_domain_masks_preserve_metadata_guard(thread_bound: str) -> None:
    source = _with_tensor_index_domain_masks().replace(
        "cutlass.Int32(cute.arch.thread_idx()[1]) < 4",
        f"cutlass.Int32(cute.arch.thread_idx()[1]) < {thread_bound}",
    )
    plan = analyze(source)
    assert plan is not None
    row = ast.unparse(plan.row)
    assert "m < maximum" in row
    assert "else cutlass.Int32(0)" in row
    assert "thread_idx" not in row
    assert "m < maximum" in ast.unparse(plan.row_predicate)
    # Outside the logical domain, the row recipe must return zero without even
    # evaluating the metadata addresses (no tensor bindings are supplied).
    for m in (17, 18, 127):
        assert (
            eval(
                compile(
                    ast.fix_missing_locations(ast.Expression(plan.row)),
                    "<gather-row>",
                    "eval",
                ),
                {"__builtins__": {}},
                {"m": m, "maximum": 17, "cutlass": SimpleNamespace(Int32=int)},
            )
            == 0
        )


@pytest.mark.parametrize(
    "predicate",
    [
        "m < maximum - 1",
        "m <= maximum",
        "m < inner",
        "n < maximum",
        "row_mask and active",
    ],
)
def test_tensor_index_domain_mask_rejects_different_a_bound(predicate: str) -> None:
    source = _with_tensor_index_domain_masks().replace(
        "source_rows and k_mask and row_mask",
        f"source_rows and k_mask and ({predicate})",
    )
    assert analyze(source) is None


def test_tensor_index_domain_mask_requires_matching_scatter_bound() -> None:
    source = _with_tensor_index_domain_masks().replace(
        "if active and row_mask and column_mask:",
        "if active and column_mask:",
    )
    assert analyze(source) is None


@pytest.mark.parametrize(
    "predicate",
    [
        "cutlass.Int32(cute.arch.thread_idx()[1]) < 3",
        "cutlass.Int32(cute.arch.thread_idx()[0]) < 31",
        "_gather_thread_1 < 4",
    ],
)
def test_metadata_domain_rejects_partial_or_impostor_thread_masks(
    predicate: str,
) -> None:
    source = _with_tensor_index_domain_masks().replace(
        "if row_mask and position < index_length",
        f"if ({predicate}) and m < maximum and position < index_length",
    )
    assert analyze(source) is None


@pytest.mark.parametrize(
    "bound",
    [
        "cutlass.Int32(4294967296)",
        "cutlass.Int64(18446744073709551616)",
        "cutlass.Int32(cutlass.Int64(4294967296))",
        "cutlass.Int64(cutlass.Int32(4294967296))",
        "cutlass.Int32(-4294967296)",
        "cutlass.Int64(-18446744073709551616)",
        "cutlass.Int32(thread_bound)",
        "4294967296",
    ],
)
def test_metadata_thread_mask_rejects_unrepresentable_casts(bound: str) -> None:
    source = _with_tensor_index_domain_masks().replace(
        "if row_mask and position < index_length",
        f"if cutlass.Int32(cute.arch.thread_idx()[1]) < {bound} and m < maximum and position < index_length",
    )

    def update(tensors, constants, arguments):
        constants["thread_bound"] = 1 << 32
        return {}

    assert analyze(source, updates=update) is None


def test_user_scalar_cannot_impersonate_normalized_block_index() -> None:
    source = SOURCE.replace(
        "column_offset = cutlass.Int32(cute.arch.block_idx()[0])",
        "column_offset = cutlass.Int32(_gather_block)",
    )

    def update(tensors, constants, arguments):
        arguments["boundary_names"].add("_gather_block")
        return {}

    assert analyze(source, updates=update) is None


def test_extra_integer_row_predicate_is_preserved() -> None:
    source = SOURCE.replace(
        "if active and row_mask and column_mask:",
        "if active and row_mask and column_mask and (m + begin) % 3 == 0:",
    )
    plan = analyze(source)
    assert plan is not None
    assert "% 3 == 0" in ast.unparse(plan.row_predicate)


@pytest.mark.parametrize(
    "predicate",
    [
        "cutlass.Float32(m) * cutlass.Float32(1.1) - cutlass.Float32(m) * cutlass.Float32(1.1) == cutlass.Float32(0.0)",
        "(left.iterator + cutlass.Int32(row) * cutlass.Int32(left.layout.stride[0]) + cutlass.Int32(0) * cutlass.Int32(left.layout.stride[1])).load() > cutlass.Float16(0)",
        "left[0, 0] > 0",
        "left[0, 0] * m - left[0, 0] * m == 0",
        "indices[0] > 0",
    ],
)
def test_floating_row_predicate_is_not_rematerialized(predicate: str) -> None:
    source = SOURCE.replace(
        "if active and row_mask and column_mask:",
        f"if active and row_mask and column_mask and ({predicate}):",
    )
    assert analyze(source) is None


def test_floating_subscript_cannot_hide_in_integer_row_cast() -> None:
    source = SOURCE.replace(
        "position = begin + safe_m",
        "position = begin + safe_m + cutlass.Int32(left[0, 0])",
    )
    assert analyze(source) is None


def test_known_tensor_shape_metadata_is_integer() -> None:
    source = SOURCE.replace(
        "if active and row_mask and column_mask:",
        "if active and row_mask and column_mask and starts.shape[0] > 0:",
    )
    assert analyze(source) is not None


# The next group's count, as the fixture writes it and as the region expands it.
_NEXT_COUNT = "(lengths.iterator + cutlass.Int32(group + 1) * cutlass.Int32(lengths.layout.stride[0])).load()"
_EXPANDED_NEXT_COUNT = _NEXT_COUNT.replace(
    "group", "cutlass.Int32(cute.arch.block_idx()[0]) % groups"
)
_SITE = SimpleNamespace(m_index="m")
_STORE_TEST = "if active and row_mask and column_mask:"


def _hoist(plan):
    counter = itertools.count()
    statements, region = _hoist_group_metadata_loads(
        plan,
        _SITE,
        SimpleNamespace(new_var=lambda name: f"{name}_{next(counter)}"),
    )
    return [ast.unparse(ast.fix_missing_locations(item)) for item in statements], region


@pytest.mark.parametrize(
    ("term", "bound_ahead"),
    [
        # A masked load: the last group has no next one.
        pytest.param(
            f"m + ({_NEXT_COUNT} if group + 1 < groups else cutlass.Int32(0)) >= 0",
            False,
            id="group_mask",
        ),
        # The address is free of the row, the mask is not.
        pytest.param(
            f"m + ({_NEXT_COUNT} if m < 3 else cutlass.Int32(0)) >= 0",
            False,
            id="row_mask",
        ),
        # No guard: CuTe evaluates both operands of a runtime ``or``, and the
        # operand behind the literal that cannot end one.
        pytest.param(f"m + {_NEXT_COUNT} >= 0", True, id="unguarded"),
        pytest.param(f"(m < 3 or m + {_NEXT_COUNT} >= 0)", True, id="runtime_or"),
        pytest.param(f"(False or m + {_NEXT_COUNT} >= 0)", True, id="literal_or"),
        # Issued in every row beside its masked twin: one local serves both.
        pytest.param(
            f"m + ({_NEXT_COUNT} if group + 1 < groups else cutlass.Int32(0)) + {_NEXT_COUNT} >= 0",
            True,
            id="masked_and_unguarded",
        ),
    ],
)
def test_metadata_load_is_bound_ahead_only_where_every_row_issues_it(
    term: str, bound_ahead: bool
) -> None:
    plan = analyze(SOURCE.replace(_STORE_TEST, f"{_STORE_TEST[:-1]} and {term}:"))
    assert plan is not None
    statements, region = _hoist(plan)
    # The kernel's own registers hold the group's offset and count.
    assert statements[:2] == [
        "gathered_group_meta_0 = begin",
        "gathered_group_meta_1 = count",
    ]
    # A load of the pipeline's own waits for the M loop to have a row, as
    # the kernel's does.
    fresh = (
        f"gathered_group_meta_2 = {_EXPANDED_NEXT_COUNT}"
        " if 0 < cutlass.Int32(maximum) else cutlass.Int32(0)"
    )
    assert statements[2:] == [fresh] * bound_ahead
    predicate = ast.unparse(region.row_predicate)
    assert (_EXPANDED_NEXT_COUNT in predicate) != bound_ahead
    assert ("gathered_group_meta_2" in predicate) == bound_ahead


@pytest.mark.parametrize(
    ("old", "new"),
    [
        # A trace-time ``False`` ends the inner ``and`` in the kernel. The
        # scatter's flat conjunction would evaluate what stands behind it: a
        # load, a division.
        pytest.param(
            _STORE_TEST,
            f"{_STORE_TEST[:-1]} and (False and m + {_NEXT_COUNT} >= 0):",
            id="literal_and",
        ),
        pytest.param(
            _STORE_TEST,
            f"{_STORE_TEST[:-1]} and (False and m < 128 // maximum):",
            id="division",
        ),
        # CuTe's numbers have no unary plus: tracing one raises.
        pytest.param(
            _STORE_TEST,
            f"{_STORE_TEST[:-1]} and (False and operator.pos(m) > 0):",
            id="untraceable",
        ),
        # An operand that may be a trace-time bool.
        pytest.param(
            _STORE_TEST,
            f"{_STORE_TEST[:-1]} and (groups > 99 or m + {_NEXT_COUNT} >= 0):",
            id="constant_or",
        ),
        pytest.param(
            "if position < index_length",
            "if groups > 0 and position < index_length",
            id="row_recipe",
        ),
        # No integers: CuTe decides an identity test at trace time, and so a
        # comparison of a runtime value with what is no number.
        pytest.param(
            _STORE_TEST,
            f"{_STORE_TEST[:-1]} and (m is m or m + {_NEXT_COUNT} >= 0):",
            id="identity",
        ),
        pytest.param(
            _STORE_TEST,
            f"{_STORE_TEST[:-1]} and ((m,) != () or m + {_NEXT_COUNT} >= 0):",
            id="tuples",
        ),
        pytest.param(
            _STORE_TEST,
            f"{_STORE_TEST[:-1]} and (m != right.shape or m + {_NEXT_COUNT} >= 0):",
            id="shape",
        ),
        pytest.param(
            _STORE_TEST,
            f"{_STORE_TEST[:-1]} and (m != right or m + {_NEXT_COUNT} >= 0):",
            id="tensor",
        ),
    ],
)
def test_guard_the_replay_cannot_keep_rejects(old: str, new: str) -> None:
    assert old in SOURCE
    assert analyze(SOURCE.replace(old, new)) is None


def _limit(old: str, new: str) -> tuple[list[str], str]:
    """The pipeline's bindings and its row limit for ``SOURCE`` with ``old``
    replaced by ``new``."""
    facts = {}

    def capture(tensors, constants, arguments):
        facts.update(constants=constants, thread_dims=arguments["thread_dims"])
        return {}

    assert old in SOURCE
    plan = analyze(SOURCE.replace(old, new), updates=capture)
    assert plan is not None
    statements, region = _hoist(plan)
    return statements, ast.unparse(_row_limit(region, _SITE, **facts))


def test_row_limit_computes_nothing_for_an_empty_loop() -> None:
    # The row limit is evaluated once ahead of the pipeline, whether or not
    # the M loop has a row.
    extent = "cutlass.Int32(maximum)"
    has_row = f" if 0 < {extent} else "
    count = "count = (lengths.iterator + cutlass.Int32(group) * cutlass.Int32(lengths.layout.stride[0])).load()"
    # The kernel's own register bounds the rows.
    statements, text = _limit(count, count)
    assert text == f"cutlass.min({extent}, gathered_group_meta_1)"
    # A count behind a mask stays under it, so it cannot bound the rows.
    statements, text = _limit(count, f"{count} if group < groups else cutlass.Int32(0)")
    assert statements == ["gathered_group_meta_0 = begin"]
    assert text == extent
    # The kernel divides in no row of an empty loop, where the divisor may
    # be zero: the extent itself, a register of the kernel, or a local the
    # pipeline loads, which is zero then.
    first = "(lengths.iterator + cutlass.Int32(0) * cutlass.Int32(lengths.layout.stride[0])).load()"
    for divisor, bounds in (
        # ``maximum`` now occurs in the recipe, so it bounds the rows as well.
        ("maximum", f"cutlass.min(cutlass.min({extent}, 128 // maximum), maximum)"),
        ("begin", f"cutlass.min({extent}, 128 // gathered_group_meta_0)"),
        (first, f"cutlass.min({extent}, 128 // gathered_group_meta_1)"),
    ):
        statements, text = _limit(
            "active = m < count", f"active = m < 128 // {divisor}"
        )
        assert text == (
            f"cutlass.Int32(cutlass.max(0, {bounds})){has_row}cutlass.Int32(0)"
        )
    assert statements == [
        "gathered_group_meta_0 = begin",
        f"gathered_group_meta_1 = {first}{has_row}cutlass.Int32(0)",
    ]


def test_guarded_row_limit_has_one_type_for_a_wide_bound(tmp_path: Path) -> None:
    # A literal past Int32 makes a bound an Int64 to CuTe, which refuses a
    # conditional expression whose branches differ in type
    # (TYPE_CONDITIONAL_BRANCH_MISMATCH).  The limit behind ``0 < extent`` is
    # an Int32 on both branches, whatever its bounds are: compiled here as
    # the pipeline uses it, through the DSL.
    cutlass = pytest.importorskip("cutlass")
    cute = pytest.importorskip("cutlass.cute")
    from cutlass.cute.runtime import from_dlpack

    statements, text = _limit(
        "active = m < count", "active = m < count + 4294967296 - 4294967296"
    )
    assert statements == [
        "gathered_group_meta_0 = begin",
        "gathered_group_meta_1 = count",
    ]
    assert "gathered_group_meta_1 + 4294967296 - 4294967296" in text
    source = f"""
import cutlass
import cutlass.cute as cute


@cute.kernel
def limited(lengths, maximum):
    gathered_group_meta_1 = (lengths.iterator + cutlass.Int32(0)).load()
    live_rows = cutlass.max(0, {text})
    row = cutlass.Int32(cute.arch.thread_idx()[0])
    if row < live_rows:
        (lengths.iterator + row).store(cutlass.Int32(1))


@cute.jit
def launch(lengths: cute.Tensor, maximum: cutlass.Int32) -> None:
    limited(lengths, maximum).launch(grid=(1, 1, 1), block=(32, 1, 1))
"""
    path = tmp_path / "limited.py"
    path.write_text(source)
    # An offline compile for the SDK's sm100a target, which probes no device
    # and keeps no cache entry.
    with cpu_target(forbid_native=False):
        cute.compile(
            load_generated_module(path).launch,
            from_dlpack(torch.zeros(32, dtype=torch.int32)),
            cutlass.Int32(16),
            no_jit_engine=True,
            no_cache=True,
        )


_LAST_START = "(starts.iterator + cutlass.Int32(groups) * cutlass.Int32(starts.layout.stride[0])).load()"


@pytest.mark.parametrize(
    ("guarded", "term", "admitted"),
    [
        # The nested test replays values the kernel computes in every row, a
        # register the kernel loaded ahead of the loop, a division that is
        # defined for every operand.
        pytest.param("limit = count + 1", "m < limit", True, id="no_load"),
        pytest.param("limit = last + 1", "m < limit", True, id="register"),
        pytest.param("limit = 128 // groups", "m < limit", True, id="constant_divisor"),
        # A load under the outer ``if``, by a statement of its own or in the
        # nested test: the scatter's conjunction would issue it for every
        # group. A division by zero for the last group likewise.
        pytest.param(
            f"following = {_NEXT_COUNT}", "m + following >= 0", False, id="statement"
        ),
        pytest.param(
            "limit = count + 1", f"m + {_NEXT_COUNT} >= limit", False, id="nested_test"
        ),
        pytest.param(
            "limit = 128 // (groups - group - 1)", "m < limit", False, id="division"
        ),
        # To CuTe this divisor is an Int64 of minus one.
        pytest.param(
            "limit = (-9223372036854775808 + (groups - group - 1)) // 0xffffffffffffffff",
            "m < limit",
            False,
            id="wide_divisor",
        ),
    ],
)
def test_nested_if_of_the_row_loop_keeps_its_guard(
    guarded: str, term: str, admitted: bool
) -> None:
    store = f"            {_STORE_TEST}\n                (result"
    assert store in SOURCE
    plan = analyze(
        SOURCE.replace(
            "if count != 0:", f"last = {_LAST_START}\nif count != 0:"
        ).replace(
            store,
            "            if group + 1 < groups:\n"
            f"                {guarded}\n"
            f"                {_STORE_TEST[:-1]} and {term}:\n"
            "                    (result",
        )
    )
    assert (plan is not None) == admitted
    if plan is not None:
        assert "+ 1 < groups" in ast.unparse(plan.row_predicate)
        # The nested test issues no load: the kernel's registers hold them.
        statements, region = _hoist(plan)
        assert all(" = " in item and ".load()" not in item for item in statements)
        assert ".load()" not in ast.unparse(region.row_predicate)


@pytest.mark.parametrize(
    ("outer", "inner"),
    [
        pytest.param("if groups > 0:", _STORE_TEST, id="outer"),
        pytest.param(_STORE_TEST, "if groups > 0:", id="innermost"),
    ],
)
def test_trace_time_test_of_a_nested_if_is_admitted(outer: str, inner: str) -> None:
    # CuTe traces the body of an ``if`` whatever its test is, as the
    # scatter's conjunction evaluates the nested test; the loads of the
    # store test are those of the row recipe.
    store = f"            {_STORE_TEST}\n                (result"
    assert store in SOURCE
    plan = analyze(
        SOURCE.replace(
            store,
            f"            {outer}\n                {inner}\n                    (result",
        )
    )
    assert plan is not None
    assert "groups > 0" in ast.unparse(plan.row_predicate)


def test_load_for_the_store_address_under_a_nested_if_is_admitted() -> None:
    # The scatter stores at the producer's row and never replays the address.
    row = "(indices.iterator + cutlass.Int32(position) * cutlass.Int32(indices.layout.stride[0])).load() if position < index_length else cutlass.Int32(0)"
    store = f"            {_STORE_TEST}\n                (result.iterator + cutlass.Int32(row)"
    assert store in SOURCE
    assert (
        analyze(
            SOURCE.replace(
                store,
                "            if group + 1 < groups:\n"
                f"                again = {row}\n"
                f"                {_STORE_TEST}\n"
                "                    (result.iterator + cutlass.Int32(again)",
            )
        )
        is not None
    )


def test_small_integer_dag_preserves_values() -> None:
    statements = ast.parse(
        "\n".join(
            ["h0 = seed"]
            + [f"h{i} = (h{i - 1} * h{i - 1} + 1) % 32" for i in range(1, 5)]
        )
    ).body
    expression = _expanded(ast.Name(id="h4", ctx=ast.Load()), statements, {"seed"})
    assert expression is not None
    code = compile(
        ast.fix_missing_locations(ast.Expression(expression)), "<recipe>", "eval"
    )
    for seed in (0, 1, 7, 15, 31):
        expected = seed
        for _iteration in range(4):
            expected = (pow(expected, 2) + 1) % 32
        assert eval(code, {"__builtins__": {}, "seed": seed}) == expected


@pytest.mark.parametrize("depth", [8, 12, 40])
def test_large_integer_dag_declines_complete_admission(depth: int) -> None:
    steps = ["h0 = safe_m"]
    steps.extend(f"h{i} = (h{i - 1} * h{i - 1} + 1) % 32" for i in range(1, depth + 1))
    steps.append(f"position = begin + h{depth}")
    source = SOURCE.replace("position = begin + safe_m", "\n            ".join(steps))
    assert analyze(source) is None


def test_padded_bfloat16_tails() -> None:
    def update(tensors, constants, arguments):
        for name, shape, strides in (
            ("left", (4096, 78), (80, 1)),
            ("right", (16, 78, 70), (5760, 72, 1)),
            ("result", (4096, 70), (70, 1)),
        ):
            tensors[name] = GatherTensorFacts("cutlass.BFloat16", shape, strides, 16)
        constants.update(inner=78, width=70)
        return {}

    assert (
        analyze(
            SOURCE.replace("cutlass.Float16", "cutlass.BFloat16"),
            updates=update,
            site_updates={"dtype": "cutlass.BFloat16"},
        )
        is not None
    )


@pytest.mark.parametrize(
    ("old", "new"),
    [
        ("cutlass.Float16(total)", "cutlass.Float16(total + 1.0)"),
        (
            "cutlass.Int32(row) * cutlass.Int32(result.layout.stride[0])",
            "cutlass.Int32(row + 1) * cutlass.Int32(result.layout.stride[0])",
        ),
        (
            "cutlass.Int32(n) * cutlass.Int32(result.layout.stride[1])",
            "cutlass.Int32(n % 16) * cutlass.Int32(result.layout.stride[1])",
        ),
        (
            "cutlass.Int32(group) * cutlass.Int32(right.layout.stride[0])",
            "cutlass.Int32(group + m) * cutlass.Int32(right.layout.stride[0])",
        ),
        (
            "cutlass.Int32(n) * cutlass.Int32(right.layout.stride[2])",
            "cutlass.Int32(n + 1) * cutlass.Int32(right.layout.stride[2])",
        ),
        ("source_rows and k_mask", "source_rows and k_mask and active"),
        ("if k_mask and column_mask", "if k_mask and column_mask and n % 2 == 0"),
        (
            "cutlass.Int32(inner), cutlass.Int32(BK)",
            "cutlass.Int32(inner - 1), cutlass.Int32(BK)",
        ),
        (
            "range(cutlass.Int32(0), cutlass.Int32(inner)",
            "range(cutlass.Int32(16), cutlass.Int32(inner)",
        ),
        ("if count != 0:", "if cute.arch.thread_idx()[0] == 0:"),
        ("if count != 0:", "if cute.arch.thread_idx()[0] < 32:"),
        ("if count != 0:", "if cute.arch.block_dim()[0] == 128:"),
        (
            "if active and row_mask and column_mask:",
            "if (active if cute.arch.thread_idx()[0] < 32 else False) and row_mask and column_mask:",
        ),
        (
            "safe_m = cutlass.Int32(m)",
            "safe_m = cutlass.Int32(m + cute.arch.thread_idx()[0])",
        ),
        ("position = begin + safe_m", "position = cutlass.Int64(begin) + safe_m"),
        ("position = begin + safe_m", "position = cutlass.Int16(begin + safe_m)"),
        ("position = begin + safe_m", "position = cutlass.Int32((begin + safe_m) / 2)"),
        (
            "position = begin + safe_m",
            "position = cute.arch.inline_ptx('mov.u32 %0, %tid.x;', read_only_args=[])",
        ),
        (
            "rounded = cutlass.Float16(total)",
            "rounded = (result.iterator + cutlass.Int32(row) * cutlass.Int32(result.layout.stride[0]) + cutlass.Int32(n) * cutlass.Int32(result.layout.stride[1])).load()",
        ),
        (
            "total = cutlass.Float32(0.0)",
            "total = cutlass.Float32(0.0)\n            cute.arch.atomic_add(result.iterator, cutlass.Float16(1.0))",
        ),
        (
            "total = cutlass.Float32(0.0)",
            "total = cutlass.Float32(0.0)\n            opaque_effect()",
        ),
        ("if count != 0:", "if count != 0:\n    count = count + 1"),
        ("total = cutlass.Float32(0.0)", "total = cutlass.Float32(1.0)"),
        (
            "rounded = cutlass.Float16(total)",
            "total = total + 1.0\n            rounded = cutlass.Float16(total)",
        ),
        (
            "total = _helion_pending_collective_mma(0, a, b, total)",
            "total = _helion_pending_collective_mma(0, a, b, total)\n                    total += 1.0",
        ),
        (
            "_helion_pending_collective_mma(0, a, b, total)",
            "_helion_pending_collective_mma(0, a, b, cutlass.Float32(0.0))",
        ),
        ("cutlass.Int32(maximum)", "cutlass.Int64(maximum)"),
        ("for m_lane in range(32):", "for m_lane in range(16):"),
        ("for k_lane in range(64):", "for k_lane in range(32):"),
        (
            "column_offset + cutlass.Int32(cute.arch.thread_idx()[0])",
            "column_offset + cutlass.Int32(cute.arch.thread_idx()[0]) * 2",
        ),
        (
            "// groups * BN",
            "// groups * BN + 1",
        ),
    ],
)
def test_semantic_mismatches_reject(old: str, new: str) -> None:
    assert old in SOURCE
    assert analyze(SOURCE.replace(old, new)) is None


def test_second_store_rejects_even_when_same_tensor() -> None:
    assert (
        analyze(SOURCE + "\n(result.iterator + 0).store(cutlass.Float16(1.0))\n")
        is None
    )


@pytest.mark.parametrize("scope", ["cta", "gpu"])
def test_relaxed_atomic_to_same_output_is_not_discarded(scope: str) -> None:
    module = ast.parse(SOURCE)
    store = next(
        node
        for node in ast.walk(module)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "store"
    )
    parent = next(
        node
        for node in ast.walk(module)
        if isinstance(node, ast.If)
        and any(
            isinstance(statement, ast.Expr) and statement.value is store
            for statement in node.body
        )
    )
    assert isinstance(store.func, ast.Attribute)
    pointer = ast.unparse(store.func.value)
    parent.body.extend(
        ast.parse(
            f"cute.arch.atomic_add(({pointer}).llvm_ptr, "
            f"val=cutlass.Float16(1), sem='relaxed', scope={scope!r})"
        ).body
    )
    # This is a classified effect, unlike an opaque or malformed atomic call.
    # For unique routing, each source element receives its store then +1.
    assert _region_write_roots(module.body, 0) == {"result"}
    assert analyze(ast.unparse(module)) is None


@pytest.mark.parametrize("extent", [0, 1, 2])
def test_additional_epilogue_loop_rejects(extent: int) -> None:
    module = ast.parse(SOURCE)
    parent = next(
        node
        for node in ast.walk(module)
        if isinstance(node, ast.For)
        and isinstance(node.target, ast.Name)
        and node.target.id == "m_lane"
    )
    statement = parent.body[-1]
    parent.body[-1] = ast.For(
        target=ast.Name(id="extra", ctx=ast.Store()),
        iter=ast.Call(
            func=ast.Name(id="range", ctx=ast.Load()),
            args=[ast.Constant(extent)],
            keywords=[],
        ),
        body=[statement],
        orelse=[],
    )
    assert analyze(ast.unparse(ast.fix_missing_locations(module))) is None


def test_ordered_carry_rejects() -> None:
    source = SOURCE.replace("if count != 0:", "cursor = 0\nif count != 0:")
    source = source.replace(
        "for m_lane in range(32):",
        "cursor = cursor + 1\n        for m_lane in range(32):",
    )
    assert analyze(source) is None


def test_current_k_iteration_accumulator_alias_is_admitted() -> None:
    source = SOURCE.replace(
        "total = _helion_pending_collective_mma(0, a, b, total)",
        "current = total\n                    total = _helion_pending_collective_mma(0, a, b, current)",
    )
    assert analyze(source) is not None


@pytest.mark.parametrize("inside_k", [False, True])
def test_stale_or_shadowed_accumulator_alias_rejects(inside_k: bool) -> None:
    source = SOURCE.replace(
        "total = cutlass.Float32(0.0)",
        "total = cutlass.Float32(0.0)\n            current = total",
    )
    replacement = "total = _helion_pending_collective_mma(0, a, b, current)"
    if inside_k:
        replacement = (
            "current = total\n                    current = cutlass.Float32(0.0)\n                    "
            + replacement
        )
    source = source.replace(
        "total = _helion_pending_collective_mma(0, a, b, total)", replacement
    )
    assert analyze(source) is None


@pytest.mark.parametrize("missing", ["a_k", "b_k", "b_n"])
def test_missing_tail_load_masks_reject(missing: str) -> None:
    def update(tensors, constants, arguments):
        for name, shape, strides in (
            ("left", (4096, 78), (80, 1)),
            ("right", (16, 78, 70), (5760, 72, 1)),
            ("result", (4096, 70), (70, 1)),
        ):
            tensors[name] = dataclasses.replace(
                tensors[name], shape=shape, strides=strides
            )
        constants.update(inner=78, width=70)
        return {}

    replacements = {
        "a_k": ("source_rows and k_mask", "source_rows"),
        "b_k": ("if k_mask and column_mask", "if column_mask"),
        "b_n": ("if k_mask and column_mask", "if k_mask"),
    }
    before, after = replacements[missing]
    assert analyze(SOURCE.replace(before, after), updates=update) is None


@pytest.mark.parametrize(
    ("tensor", "field", "value"),
    [
        ("left", "alignment", 2),
        ("right", "strides", (1048576, 1025, 1)),
        ("left", "strides", (-1024, 1)),
        ("result", "strides", (512, 1)),
        ("right", "strides", (1 << 31, 1024, 1)),
        ("indices", "dtype", "cutlass.Int64"),
        ("starts", "dtype", "cutlass.Int64"),
        ("lengths", "dtype", "cutlass.Int64"),
    ],
)
def test_metadata_contract_rejects(tensor, field, value) -> None:
    def update(tensors, constants, arguments):
        tensors[tensor] = dataclasses.replace(tensors[tensor], **{field: value})
        return {}

    assert analyze(updates=update) is None


@pytest.mark.parametrize("name", ["left", "right", "indices", "starts", "lengths"])
def test_all_read_roots_require_disjoint_output(name: str) -> None:
    def update(tensors, constants, arguments):
        arguments["disjoint_pairs"].remove(frozenset((name, "result")))
        return {}

    assert analyze(updates=update) is None


@pytest.mark.parametrize(
    "updates",
    [
        {"zero_seed": False},
        {"bm": 64},
        {"bk": 128},
        {"k_factor": 2},
        {"synthetic_k_lane": "synthetic"},
        {"grid_row_lane": "row_lane"},
    ],
)
def test_other_collective_envelopes_remain_on_existing_path(updates) -> None:
    assert analyze(site_updates=updates) is None


def _moe_matmul_ogs_masked_next_count(
    A: torch.Tensor,
    W: torch.Tensor,
    expert_token_counts: torch.Tensor,
    expert_token_offsets: torch.Tensor,
    sorted_to_orig_token_idx: torch.Tensor,
    max_T_per_expert: int,
) -> torch.Tensor:
    """``moe_matmul_ogs`` reading its group's offset and count inside the tile
    loop, and storing only the rows below the next group's count as well.  The
    last group has no next one: its read is a masked load, and it stores
    nothing."""
    T, K = A.shape
    E, _, N = W.shape
    C = torch.zeros(T, N, dtype=A.dtype, device=A.device)
    for e_idx in hl.grid(E):
        for tile_t, tile_n in hl.tile([max_T_per_expert, N]):
            start = expert_token_offsets[e_idx]
            num_tokens = expert_token_counts[e_idx]
            next_count = hl.load(
                expert_token_counts, [e_idx + 1], extra_mask=e_idx + 1 < E
            )
            local_token_offsets = tile_t.index
            token_valid = local_token_offsets < num_tokens
            local_token_offsets_valid = torch.where(token_valid, local_token_offsets, 0)
            expert_sorted_token_indices = start + local_token_offsets_valid
            expert_orig_token_indices = sorted_to_orig_token_idx[
                expert_sorted_token_indices.squeeze(0)
            ]
            acc = hl.zeros([tile_t, tile_n], dtype=torch.float32)
            for tile_k in hl.tile(K):
                A_frag = A[expert_orig_token_indices, tile_k]
                W_frag = W[e_idx, tile_k, tile_n]
                acc = torch.addmm(acc, A_frag, W_frag)
            block_T, block_N = acc.size()
            keep = token_valid & (local_token_offsets < next_count)
            hl.store(
                C,
                [expert_orig_token_indices, tile_n],
                acc.to(C.dtype),
                extra_mask=keep.view(block_T, 1).expand(block_T, block_N),
            )
    return C


def _moe_matmul_ogs_next_count_under_if(
    A: torch.Tensor,
    W: torch.Tensor,
    expert_token_counts: torch.Tensor,
    expert_token_offsets: torch.Tensor,
    sorted_to_orig_token_idx: torch.Tensor,
    max_T_per_expert: int,
) -> torch.Tensor:
    """``moe_matmul_ogs`` with its store, and a plain read of the next group's
    count for the store mask, under ``if e_idx + 1 < E:``."""
    T, K = A.shape
    E, _, N = W.shape
    C = torch.zeros(T, N, dtype=A.dtype, device=A.device)
    for e_idx in hl.grid(E):
        start = expert_token_offsets[e_idx]
        num_tokens = expert_token_counts[e_idx]
        if num_tokens != 0:
            for tile_t, tile_n in hl.tile([max_T_per_expert, N]):
                local_token_offsets = tile_t.index
                token_valid = local_token_offsets < num_tokens
                local_token_offsets_valid = torch.where(
                    token_valid, local_token_offsets, 0
                )
                expert_sorted_token_indices = start + local_token_offsets_valid
                expert_orig_token_indices = sorted_to_orig_token_idx[
                    expert_sorted_token_indices.squeeze(0)
                ]
                acc = hl.zeros([tile_t, tile_n], dtype=torch.float32)
                for tile_k in hl.tile(K):
                    A_frag = A[expert_orig_token_indices, tile_k]
                    W_frag = W[e_idx, tile_k, tile_n]
                    acc = torch.addmm(acc, A_frag, W_frag)
                block_T, block_N = acc.size()
                if e_idx + 1 < E:
                    next_count = expert_token_counts[e_idx + 1]
                    keep = token_valid & (local_token_offsets + next_count >= 0)
                    hl.store(
                        C,
                        [expert_orig_token_indices, tile_n],
                        acc.to(C.dtype),
                        extra_mask=keep.view(block_T, 1).expand(block_T, block_N),
                    )
    return C


def _gathered_code(fn) -> str:
    """The pinned gathered pipeline of ``fn``, bound on CPU."""
    rows, k, n, groups = 256, 128, 128, 4
    kernel = helion.kernel(
        fn, backend="cute", static_shapes=False, autotune_effort="none"
    )
    bound = cpu_bind(
        kernel,
        (
            torch.empty((rows, k), dtype=torch.float16),
            torch.empty((groups, k, n), dtype=torch.float16),
            torch.empty(groups, dtype=torch.int32),
            torch.empty(groups + 1, dtype=torch.int32),
            torch.empty(rows, dtype=torch.int32),
            rows // groups + 32,
        ),
    )
    return bound.to_code(
        helion.Config(
            block_sizes=[128, 32, 64],
            num_threads=[4, 32, 1],
            cute_vector_widths=[1, 1, 1, 1],
            cute_collective_mma=True,
            cute_collective_compute="tma_gather",
            cute_gathered_mma_n=128,
            cute_gathered_mma_stages=2,
        )
    )


def test_group_metadata_loads_are_bound_only_where_the_kernel_issues_them() -> None:
    source = _gathered_code(_moe_matmul_ogs_masked_next_count)
    kernel = source[
        source.index("@cute.kernel") : source.index("_helion_cute_wrapper_plans")
    ]
    lines = [line.strip() for line in kernel.splitlines()]
    group = "cutlass.Int64(cutlass.Int32(cute.arch.block_idx()[0]) % cutlass.Int32(E))"

    def load(tensor: str, index: str) -> str:
        return (
            f"({tensor}.iterator + cutlass.Int32({index})"
            f" * cutlass.Int32({tensor}.layout.stride[0])).load()"
        )

    # The kernel reads its group's offset and count in every row of the tile
    # loop, which has no row when ``max_T_per_expert`` is zero: each is bound
    # once ahead of the pipeline, behind that condition.
    has_row = (
        " if 0 < cutlass.Int32(cutlass.Int32(max_T_per_expert)) else cutlass.Int32(0)"
    )
    assert [line for line in lines if line.startswith("gathered_group_meta")] == [
        f"gathered_group_meta = {load('expert_token_offsets', group)}{has_row}",
        f"gathered_group_meta_1 = {load('expert_token_counts', group)}{has_row}",
    ]
    # The next group's count is a masked load, one element past the end for
    # the last group without its mask: it stays in the scatter's predicate,
    # under the mask, and is not bound ahead of the pipeline.
    next_count = load("expert_token_counts", f"1 + {group}")
    assert kernel.count(next_count) == 1
    predicate = next(
        line
        for line in lines
        if line.startswith("if (operator.lt(gathered_logical_row")
    )
    assert f"{next_count} if 1 + {group} < E else cutlass.Int32(0)" in predicate
    live = next(line for line in lines if line.startswith("gathered_live_rows = "))
    assert ".load()" not in live
    ast.parse(source)


def test_group_metadata_load_under_an_if_of_the_tile_loop_refuses_the_pipeline() -> (
    None
):
    # The scatter of the pipeline tests one conjunction, whose operands CuTe
    # all evaluates: it would read the next group's count for the last group
    # too, outside the ``if`` that keeps the read in bounds.
    with pytest.raises(helion.exc.BackendUnsupported, match="unproved gathered"):
        _gathered_code(_moe_matmul_ogs_next_count_under_if)


def _routing(
    rows: int, groups: int, variant: int
) -> tuple[list[int], list[int], list[int]]:
    """Generate routing without assuming sorted offsets or unique row IDs."""
    counts = [3 * rows // 4, *([0] * (groups - 1))]
    for position in range(rows - counts[0]):
        counts[1 + position % (groups - 2)] += 1
    if variant == 1:
        counts = counts[-1:] + counts[:-1]
    elif variant == 2:
        counts = [0] * groups
    elif variant == 3:
        counts = [max(0, count - 7) for count in counts]
    order = list(range(groups))
    if variant % 2:
        order.reverse()
    starts = [0] * (groups + 1)
    indices = [0] * rows
    generator = torch.Generator().manual_seed(411 + variant)
    cursor = 0
    for group in order:
        starts[group] = cursor
        count = counts[group]
        values = (torch.randperm(count, generator=generator) + cursor).tolist()
        # Equal gathered rows in different M CTAs must write equal values.
        if count > 128:
            values[128] = values[0]
        if count > 260:
            values[260] = values[130]
        indices[cursor : cursor + count] = values
        cursor += count
    starts[-1] = cursor
    return counts, starts, indices


def _check_pipeline(
    shape: tuple[int, int, int, int],
    dtype: torch.dtype,
    bn: int,
    stages: int,
    *,
    padded: bool,
    static: bool = False,
    fn=moe_matmul_ogs.fn,
    below_next_count: bool = False,
) -> None:
    if torch.cuda.get_device_capability()[0] != 10:
        pytest.skip("SM100-family TMA gather required")
    rows, k, n, groups = shape
    device = torch.device("cuda")
    generator = torch.Generator(device=device).manual_seed(901)
    a_pitch = (k + 7) // 8 * 8 if padded else k
    b_pitch = (n + 7) // 8 * 8 if padded else n
    a = torch.randn((rows, a_pitch), device=device, dtype=dtype, generator=generator)[
        :, :k
    ]
    b = torch.randn(
        (groups, a_pitch, b_pitch), device=device, dtype=dtype, generator=generator
    )[:, :k, :n]
    routing = _routing(rows, groups, 0)
    metadata = tuple(
        torch.tensor(values, device=device, dtype=torch.int32) for values in routing
    )
    maximum = max(routing[0]) + 17
    args = (a, b, *metadata, maximum)
    kernel = helion.kernel(
        fn,
        backend="cute",
        static_shapes=static,
        autotune_effort="none",
    )
    bound = kernel.bind(args)
    config = helion.Config(
        block_sizes=[128, 32, 64],
        num_threads=[4, 32, 1],
        cute_vector_widths=[1, 1, 1, 1],
        cute_collective_mma=True,
        cute_collective_compute="tma_gather",
        cute_gathered_mma_n=bn,
        cute_gathered_mma_stages=stages,
    )
    assert "gathered_mma_tma" in bound.to_code(config)
    bound.set_config(config)

    def expected(left: torch.Tensor, right: torch.Tensor, limit: int) -> torch.Tensor:
        result = torch.zeros((rows, n), device=device, dtype=dtype)
        counts, starts, indices = routing
        for group, count in enumerate(counts):
            count = min(count, max(0, limit))
            if below_next_count:
                count = min(count, counts[group + 1] if group + 1 < groups else 0)
            if count == 0:
                continue
            chosen = torch.tensor(
                indices[starts[group] : starts[group] + count],
                device=device,
                dtype=torch.int64,
            )
            values = (left.index_select(0, chosen).float() @ right[group].float()).to(
                dtype
            )
            result.index_copy_(0, chosen, values)
        return result

    torch.testing.assert_close(
        bound(*args), expected(a, b, maximum), rtol=1e-2, atol=1e-1
    )
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = bound(*args)
    for variant in (1, 2, 3):
        routing = _routing(rows, groups, variant)
        for target, values in zip(metadata, routing, strict=True):
            target.copy_(target.new_tensor(values))
        a.normal_(generator=generator)
        b.normal_(generator=generator)
        graph.replay()
        torch.testing.assert_close(
            captured, expected(a, b, maximum), rtol=1e-2, atol=1e-1
        )

    # The cached wrapper must build descriptors for the replacement pointers.
    replacement_a = torch.empty_strided(a.shape, a.stride(), device=device, dtype=dtype)
    replacement_b = torch.empty_strided(b.shape, b.stride(), device=device, dtype=dtype)
    replacement_a.normal_(generator=generator)
    replacement_b.normal_(generator=generator)
    shorter = min(maximum, 129)
    replaced = bound(replacement_a, replacement_b, *metadata, shorter)
    torch.testing.assert_close(
        replaced, expected(replacement_a, replacement_b, shorter), rtol=1e-2, atol=1e-1
    )


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize(
    "shape", [(256, 128, 128, 4), (1024, 512, 512, 8), (4096, 1024, 1024, 16)]
)
def test_original_shapes_with_mutated_routing_and_replacement_pointers(
    shape: tuple[int, int, int, int], dtype: torch.dtype
) -> None:
    _check_pipeline(shape, dtype, 512, 2, padded=False)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
# Every (bn, stages) pair, with each dtype at every bn and every stage count.
@pytest.mark.parametrize(
    ("dtype", "bn", "stages"),
    [
        (torch.float16, 128, 2),
        (torch.bfloat16, 128, 3),
        (torch.float16, 128, 4),
        (torch.bfloat16, 256, 2),
        (torch.float16, 256, 3),
        (torch.bfloat16, 256, 4),
        (torch.float16, 512, 2),
        (torch.bfloat16, 512, 2),
    ],
)
def test_padded_input_and_unaligned_output_row_tails(
    dtype: torch.dtype, bn: int, stages: int
) -> None:
    _check_pipeline((385, 78, 70, 4), dtype, bn, stages, padded=True)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize("padded", [False, True])
def test_static_shapes_with_mutated_routing_and_replacement_pointers(
    dtype: torch.dtype, padded: bool
) -> None:
    shape = (385, 78, 70, 4) if padded else (256, 128, 128, 4)
    _check_pipeline(shape, dtype, 128, 3, padded=padded, static=True)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_group_metadata_read_in_the_tile_loop_and_behind_a_mask() -> None:
    # The pipeline binds the group's offset and count where the tile loop has
    # a row and keeps the next group's count under its mask. The stored rows
    # depend on all three.
    _check_pipeline(
        (256, 128, 128, 4),
        torch.float16,
        128,
        2,
        padded=False,
        fn=_moe_matmul_ogs_masked_next_count,
        below_next_count=True,
    )
