from __future__ import annotations

import ast
import unittest

import pytest

from helion._compiler.cute import cluster_online_pair as pair
from helion._compiler.cute import register_row_reduction
from helion._compiler.cute import rolled_cluster_online_pair as rolled
from helion._compiler.cute._ast_pass_utils import is_name_assign
from helion._compiler.cute.analysis.online_pair import _assigned_name
from helion._compiler.cute.analysis.online_pair import _find_sites
from helion._compiler.cute.analysis.online_pair import _prove
from helion._compiler.cute.analysis.online_pair import _reaching_definitions
from helion._compiler.cute.analysis.online_pair import _Variables

pytestmark = pytest.mark.cpu_only

# No rename groups: every name is a variable of its own.
_NAMES = _Variables(None)


def _program() -> list[ast.stmt]:
    return ast.parse(
        """
row = cutlass.Int32(cute.arch.block_idx()[0])
sequence = row // 1024
raw_row = row + sequence
maximum_acc = cutlass.Float32(float('-inf'))
for offset in range(0, 4096, 2048):
    for lane in range(2):
        base = offset + cutlass.Int32(cute.arch.thread_idx()[0]) * 8 + lane * 1024
        mask = base < 32000
        for element in cutlass.range_constexpr(8):
            index = base + element
            value = cutlass.Float32((matrix.iterator + raw_row * 32000 + index).load() if raw_row < 4100 and mask else cutlass.BFloat16(0))
            term = cutlass.Float32(value) if mask else cutlass.Float32(float('-inf'))
            maximum_acc = cute.arch.fmax(maximum_acc, cutlass.Float32(term), nan=True)
reduce_lane = cutlass.Int32(cute.arch.thread_idx()[0])
reduced_max = _cute_grouped_reduce_cluster(maximum_acc, 'max', cutlass.Float32(float('-inf')), reduce_lane, buffer_a, barrier_a, group_span=256, cluster_n=2)
maximum = cutlass.Float32(reduced_max)
denominator_acc = cutlass.Float32(0)
for other_offset in range(0, 4096, 2048):
    for other_lane in range(2):
        other_base = other_offset + cutlass.Int32(cute.arch.thread_idx()[0]) * 8 + other_lane * 1024
        other_mask = other_base < 32000
        for other_element in cutlass.range_constexpr(8):
            other_index = other_base + other_element
            equivalent_row = row + sequence
            other_value = cutlass.Float32((matrix.iterator + equivalent_row * 32000 + other_index).load() if equivalent_row < 4100 and other_mask else cutlass.BFloat16(0))
            difference = other_value - maximum
            exponential = cute.math.exp2(cutlass.Float32(difference) * 1.4426950408889634, fastmath=True)
            other_term = cutlass.Float32(exponential) if other_mask else cutlass.Float32(0)
            denominator_acc = denominator_acc + cutlass.Float32(other_term)
other_reduce_lane = cutlass.Int32(cute.arch.thread_idx()[0])
reduced_sum = _cute_grouped_reduce_cluster(denominator_acc, 'sum', cutlass.Float32(0), other_reduce_lane, buffer_b, barrier_b, group_span=256, cluster_n=2)
denominator = cutlass.Float32(reduced_sum)
"""
    ).body


def _sites(body: list[ast.stmt]) -> tuple[list[ast.stmt], pair._Site, pair._Site]:
    working, owners = rolled._wrap_sites(body)
    sites = _find_sites(working)
    assert sites is not None and len(sites) == 2
    assert all(id(site.for_node) in owners for site in sites)
    return working, sites[0], sites[1]


class TestCuTeClusterOuterAliases(unittest.TestCase):
    def test_equivalent_scalar_row_addresses(self) -> None:
        body, first, second = _sites(_program())
        self.assertIsNotNone(_prove(body, first, second, _NAMES))

    def test_reassigned_alias_and_dependencies_decline(self) -> None:
        for statement in (
            "raw_row = raw_row + 1",
            "sequence = sequence + 1",
            "if predicate:\n    sequence = sequence + 1",
            "for sequence in range(2):\n    pass",
        ):
            with self.subTest(statement=statement):
                body, first, second = _sites(_program())
                body.insert(second.top_idx, ast.parse(statement).body[0])
                sites = _find_sites(body)
                assert sites is not None and len(sites) == 2
                self.assertIsNone(_prove(body, *sites, _NAMES))

    def test_memory_load_alias_declines(self) -> None:
        program = _program()
        aliases = [
            statement
            for statement in program
            if is_name_assign(statement) and _assigned_name(statement) == "raw_row"
        ]
        self.assertEqual(len(aliases), 1)
        aliases[0].value = ast.parse(
            "(row_indices.iterator + row).load()", mode="eval"
        ).body
        body, first, second = _sites(program)
        self.assertIsNone(_prove(body, first, second, _NAMES))

    def test_different_load_mask_declines(self) -> None:
        body, first, second = _sites(_program())
        for node in ast.walk(second.for_node):
            if isinstance(node, ast.Constant) and node.value == 4100:
                node.value = 4099
        self.assertIsNone(_prove(body, first, second, _NAMES))

    def test_sum_under_another_mask_than_the_max_declines(self) -> None:
        body, first, second = _sites(_program())
        terms = [
            node
            for node in ast.walk(second.for_node)
            if is_name_assign(node) and _assigned_name(node) == "other_term"
        ]
        self.assertEqual(len(terms), 1)
        term = terms[0].value
        assert isinstance(term, ast.IfExp)
        term.test = ast.parse("other_base < 31000", mode="eval").body
        self.assertIsNone(_prove(body, first, second, _NAMES))

    def test_sum_started_ahead_of_the_sweeps_declines(self) -> None:
        program = _program()
        (start,) = [
            statement
            for statement in program
            if ast.unparse(statement) == "denominator_acc = cutlass.Float32(0)"
        ]
        program.remove(start)
        program.insert(0, ast.parse("denominator_acc = cutlass.Float32(5.0)").body[0])
        body, first, second = _sites(program)
        self.assertIsNone(_prove(body, first, second, _NAMES))

    def test_different_conversion_declines(self) -> None:
        body, first, second = _sites(_program())
        assignments = [
            node
            for node in ast.walk(second.for_node)
            if is_name_assign(node) and _assigned_name(node) == "other_value"
        ]
        self.assertEqual(len(assignments), 1)
        cast = assignments[0].value
        assert isinstance(cast, ast.Call) and isinstance(cast.func, ast.Attribute)
        cast.func.attr = "Float16"
        self.assertIsNone(_prove(body, first, second, _NAMES))


# Ahead of ``ast_rename`` a value that a loop carries or a branch joins has
# several names; the rename groups name the variable of each.  The rolled
# passes (the warp pair and the register row) take the same proof.

WARP_PAIR = "_cute_grouped_reduce_cluster_warp_online_pair("


def _warp_pair(body: list[ast.stmt], rename_groups: dict[str, str] | None) -> bool:
    result = rolled.fuse_rolled_cluster_online_pair(
        body, {}, rename_groups=rename_groups, fast_math=False
    )
    return WARP_PAIR in ast.unparse(ast.Module(body=result, type_ignores=[]))


def _register_row(body: list[ast.stmt], rename_groups: dict[str, str] | None) -> bool:
    result = register_row_reduction.lower_register_row_reduction(
        body, {}, rename_groups=rename_groups
    )
    return "_register_row" in ast.unparse(ast.Module(body=result, type_ignores=[]))


def _with_statement_between_the_sweeps(statement: str) -> list[ast.stmt]:
    body = _program()
    (position,) = [
        index
        for index, top in enumerate(body)
        if ast.unparse(top) == "denominator_acc = cutlass.Float32(0)"
    ]
    body[position:position] = ast.parse(statement).body
    return body


# The statement between the max sweep and the sum sweep, the rename groups,
# and whether the sum may still move into the frame of a warp's own maximum.
_BETWEEN_THE_SWEEPS = [
    # ``sequence`` is part of both sweeps' row address: bound again under
    # another name of the variable, the two addresses are not one element.
    ("sequence_1 = sequence + 1", {"sequence_1": "sequence"}, False),
    (
        "for step in range(2):\n    sequence_1 = sequence + 1",
        {"sequence_1": "sequence"},
        False,
    ),
    # The maximum itself bound again: sweep B no longer subtracts site A's
    # result (with or without a rename group).
    ("maximum_1 = cutlass.Float32(1.0)", {"maximum_1": "maximum"}, False),
    ("maximum = cutlass.Float32(1.0)", None, False),
    (
        "for step in range(2):\n    maximum_1 = cutlass.Float32(1.0)",
        {"maximum_1": "maximum"},
        False,
    ),
    # Other variables.
    ("sequence_1 = sequence + 1", None, True),
    ("maximum_1 = cutlass.Float32(1.0)", {"maximum_1": "other"}, True),
]


@pytest.mark.parametrize("statement,rename_groups,paired", _BETWEEN_THE_SWEEPS)
def test_rolled_pair_asks_about_variables(
    statement: str, rename_groups: dict[str, str] | None, paired: bool
) -> None:
    body = _with_statement_between_the_sweeps(statement)
    assert _warp_pair(body, rename_groups) == paired


@pytest.mark.parametrize("statement,rename_groups,lowered", _BETWEEN_THE_SWEEPS)
def test_register_row_asks_about_variables(
    statement: str, rename_groups: dict[str, str] | None, lowered: bool
) -> None:
    body = _with_statement_between_the_sweeps(statement)
    assert _register_row(body, rename_groups) == lowered


def test_rolled_passes_take_the_plain_program() -> None:
    assert _warp_pair(_program(), None)
    assert _register_row(_program(), None)


def test_a_loop_target_without_a_store_context_is_a_binding() -> None:
    """A loop that a pass built may have a target with no Store context."""
    (loop,) = ast.parse("for a_1 in range(2):\n    pass").body
    assert isinstance(loop, ast.For)
    variables = _Variables({"a_1": "a"})
    assert variables.bound([loop])["a"] == 1
    loop.target = ast.Name("a_1", ast.Load())
    assert variables.bound([loop])["a"] == 1


@pytest.mark.parametrize("accumulator_first", [True, False])
def test_register_row_holds_the_element_beside_another_name_of_the_accumulator(
    accumulator_first: bool,
) -> None:
    """Ahead of the rename the max fold may read its accumulator under
    another name of the variable.  The proof takes the other operand as the
    element, and the register row has to hold that operand too."""
    body = _program()
    (fold,) = [
        node
        for node in ast.walk(ast.Module(body=body, type_ignores=[]))
        if is_name_assign(node)
        and _assigned_name(node) == "maximum_acc"
        and isinstance(node.value, ast.Call)
        and ast.unparse(node.value.func) == "cute.arch.fmax"
    ]
    assert isinstance(fold.value, ast.Call)
    element = fold.value.args[1]
    alias = ast.Name("maximum_previous", ast.Load())
    fold.value.args[:2] = [alias, element] if accumulator_first else [element, alias]
    result = register_row_reduction.lower_register_row_reduction(
        body, {}, rename_groups={"maximum_previous": "maximum_acc"}
    )
    text = ast.unparse(ast.Module(body=result, type_ignores=[]))
    (store,) = [
        line.strip()
        for line in text.splitlines()
        if line.strip().startswith("_register_row[")
    ]
    assert store.endswith("= cutlass.Float32(term)")
    assert "maximum_previous" not in text


def _with_statement_in_the_sum_sweep(statement: str) -> list[ast.stmt]:
    """The program with ``saved`` bound ahead of the sweeps and stored behind
    them, and ``statement`` behind the sum sweep's load of its element."""
    body = [*ast.parse("saved = cutlass.Float32(0)").body, *_program()]
    (loop,) = [
        node
        for node in ast.walk(ast.Module(body=body, type_ignores=[]))
        if isinstance(node, ast.For)
        and any(
            is_name_assign(inner) and _assigned_name(inner) == "other_value"
            for inner in node.body
        )
    ]
    (position,) = [
        index
        for index, inner in enumerate(loop.body)
        if is_name_assign(inner) and _assigned_name(inner) == "other_value"
    ]
    loop.body[position + 1 : position + 1] = ast.parse(statement).body
    return [*body, *ast.parse("(out.iterator + 0).store(saved)").body]


# The register row replaces the sum sweep's loops by one vector statement,
# so a binding inside them that a statement behind the sweep reads would be
# lost; the warp pair keeps the loops and such a binding with them.
@pytest.mark.parametrize(
    "statement,rename_groups,lowered",
    [
        ("saved = other_value", None, False),
        ("saved_1 = other_value", {"saved_1": "saved"}, False),
        ("for saved in range(2):\n    pass", None, False),
        # Bound in the sweep and read by nothing behind it.
        ("unread = other_value", None, True),
        ("saved_1 = other_value", {"saved_1": "other"}, True),
    ],
)
def test_register_row_leaves_a_sum_sweep_whose_binding_is_read_behind_it(
    statement: str, rename_groups: dict[str, str] | None, lowered: bool
) -> None:
    assert (
        _register_row(_with_statement_in_the_sum_sweep(statement), rename_groups)
        == lowered
    )
    result = rolled.fuse_rolled_cluster_online_pair(
        _with_statement_in_the_sum_sweep(statement),
        {},
        rename_groups=rename_groups,
        fast_math=False,
    )
    text = ast.unparse(ast.Module(body=result, type_ignores=[]))
    assert WARP_PAIR in text
    assert ast.unparse(ast.parse(statement)).splitlines()[0] in text


_THREAD = "cutlass.Int32(cute.arch.thread_idx()[0])"
_SUM_LANE = f"other_reduce_lane = {_THREAD}"
_SUM_ARGUMENTS = "other_reduce_lane, buffer_b, barrier_b"
_MAX_ARGUMENTS = "reduce_lane, buffer_a, barrier_a"
_MAX_FOLD = "maximum_acc = cute.arch.fmax(maximum_acc, cutlass.Float32(term), nan=True)"
_SUM_START = "denominator_acc = cutlass.Float32(0)"


def _program_with(
    *replacements: tuple[str, str], ahead: str = "", behind: str = ""
) -> list[ast.stmt]:
    """The program with each ``(old, new)`` text replaced once, and statements
    ahead of it and behind it."""
    source = ast.unparse(ast.Module(body=_program(), type_ignores=[]))
    for old, new in replacements:
        assert source.count(old) == 1, old
        source = source.replace(old, new)
    return ast.parse(f"{ahead}\n{source}\n{behind}").body


# The register row keeps some statements of the two sweeps, adds its own and
# drops the rest.  One case per reader that stays (the sum's lane
# assignments, the sum reduce's lane argument, a statement between the
# sweeps, one behind them, one inside the max sweep, the max reduce's lane
# argument) and per binding that goes (an assignment of the sum sweep, its
# loop, the sum's fold, the max reduce's own target, the max's fold), and the
# readers of the sum's accumulator behind its reduce: the reader, the
# statements that make it one, the rename groups.
_READERS_OF_A_DROPPED_BINDING = [
    pytest.param(
        "other_reduce_lane = lane_source",
        _program_with(
            (_SUM_LANE, f"lane_source = {_THREAD}\nother_reduce_lane = lane_source")
        ),
        None,
        id="lane_assignment",
    ),
    pytest.param(
        "other_reduce_lane = lane_source",
        _program_with(
            (_SUM_LANE, f"lane_source = {_THREAD}\nother_reduce_lane = lane_source"),
            ahead="lane_source = cutlass.Int32(0)",
        ),
        None,
        id="lane_assignment_with_an_earlier_binding",
    ),
    pytest.param(
        "other_reduce_lane = lane_source",
        _program_with(
            (_SUM_LANE, f"lane_source_1 = {_THREAD}\nother_reduce_lane = lane_source"),
            ahead="lane_source = cutlass.Int32(0)",
        ),
        {"lane_source_1": "lane_source"},
        id="lane_assignment_under_another_name",
    ),
    pytest.param(
        "other_reduce_lane = cutlass.Int32(denominator_acc)",
        _program_with(
            (_SUM_LANE, "other_reduce_lane = cutlass.Int32(denominator_acc)")
        ),
        None,
        id="lane_assignment_reads_the_sum",
    ),
    pytest.param(
        "lane_source + 0",
        _program_with(
            (_SUM_LANE, f"lane_source = {_THREAD}"),
            (_SUM_ARGUMENTS, "lane_source + 0, buffer_b, barrier_b"),
        ),
        None,
        id="lane_argument",
    ),
    pytest.param(
        "other_lane, buffer_b",
        _program_with(
            (_SUM_LANE + "\n", ""),
            (_SUM_ARGUMENTS, "other_lane, buffer_b, barrier_b"),
        ),
        None,
        id="lane_argument_is_a_loop_target",
    ),
    pytest.param(
        "saved = reduced_max",
        _program_with((_SUM_START, f"saved = reduced_max\n{_SUM_START}")),
        None,
        id="between_reads_the_max_reduce",
    ),
    pytest.param(
        "saved = maximum_acc",
        _program_with((_SUM_START, f"saved = maximum_acc\n{_SUM_START}")),
        None,
        id="between_reads_the_max_accumulator",
    ),
    pytest.param(
        "store(reduced_max)",
        _program_with(behind="(out.iterator + 0).store(reduced_max)"),
        None,
        id="behind_reads_the_max_reduce",
    ),
    pytest.param(
        "store(maximum_acc)",
        _program_with(behind="(out.iterator + 0).store(maximum_acc)"),
        None,
        id="behind_reads_the_max_accumulator",
    ),
    pytest.param(
        "seen = maximum_acc",
        _program_with((_MAX_FOLD, f"{_MAX_FOLD}\n            seen = maximum_acc")),
        None,
        id="max_sweep_reads_its_accumulator",
    ),
    pytest.param(
        "cutlass.Int32(maximum_acc), buffer_a",
        _program_with(
            (_MAX_ARGUMENTS, "cutlass.Int32(maximum_acc), buffer_a, barrier_a")
        ),
        None,
        id="max_lane_argument",
    ),
    # The sum's accumulator behind its reduce.  The rewrite binds it anew, to
    # the sum in the frame of the warp's own maximum, which only the pair's
    # call rescales: a reader would get another value than the fold's.
    pytest.param(
        "store(denominator_acc)",
        _program_with(behind="(out.iterator + 0).store(denominator_acc)"),
        None,
        id="behind_reads_the_sum_accumulator",
    ),
    pytest.param(
        "store(denominator_acc)",
        _program_with(
            behind="for k in range(2):\n    (out.iterator + k).store(denominator_acc)"
        ),
        None,
        id="a_later_loop_reads_the_sum_accumulator",
    ),
    pytest.param(
        "saved = denominator_acc",
        _program_with(behind="saved = denominator_acc"),
        None,
        id="an_assignment_reads_the_sum_accumulator",
    ),
    pytest.param(
        "store(denominator_acc_1)",
        _program_with(behind="(out.iterator + 0).store(denominator_acc_1)"),
        {"denominator_acc_1": "denominator_acc"},
        id="behind_reads_the_sum_accumulator_under_another_name",
    ),
]


@pytest.mark.parametrize("reader,body,rename_groups", _READERS_OF_A_DROPPED_BINDING)
def test_register_row_leaves_a_program_whose_dropped_binding_is_still_read(
    reader: str, body: list[ast.stmt], rename_groups: dict[str, str] | None
) -> None:
    """Whatever the rewritten sweeps still run, a statement that the rewrite
    keeps or one that it adds, reads no variable whose binding the rewrite
    drops: the pass leaves such a program as it is."""
    before = ast.unparse(ast.Module(body=body, type_ignores=[]))
    assert reader in before
    result = register_row_reduction.lower_register_row_reduction(
        body, {}, rename_groups=rename_groups
    )
    assert ast.unparse(ast.Module(body=result, type_ignores=[])) == before


@pytest.mark.parametrize(
    "source,rename_groups,later,holding",
    [
        ("a = x\nb = a + 1", None, (), {"a", "b"}),
        # The variable bound again, under the same name or another one.
        ("a = x\na = y", None, (), {"a"}),
        ("a = x\na_1 = y", {"a_1": "a"}, (), {"a_1"}),
        ("a = x\nif t:\n    a_1 = y", {"a_1": "a"}, (), set()),
        ("a = x\nfor a_1 in range(2):\n    pass", {"a_1": "a"}, (), set()),
        # A variable the value reads, bound again behind it.
        ("a = b + 1\nb = 5", None, (), {"b"}),
        ("a = b + 1\nb_1 = 5", {"b_1": "b"}, (), {"b_1"}),
        # Bound behind the statements, where the caller says so.
        ("a = x\nb = a + 1", None, ("a",), set()),
        ("a_1 = x", {"a_1": "a"}, ("a",), set()),
        # A value that reads its own variable is no definition.
        ("a = a + 1", None, (), set()),
        ("a_1 = a + 1", {"a_1": "a"}, (), set()),
    ],
)
def test_reaching_definitions(
    source: str,
    rename_groups: dict[str, str] | None,
    later: tuple[str, ...],
    holding: set[str],
) -> None:
    definitions = _reaching_definitions(
        ast.parse(source).body, later, _Variables(rename_groups)
    )
    assert set(definitions) == holding


if __name__ == "__main__":
    unittest.main()
