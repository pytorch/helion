from __future__ import annotations

import ast
import textwrap
from types import SimpleNamespace

import numpy as np
import pytest

from helion._compiler.cute.vector_reduction_packets import split_rolled_vector_sums

pytestmark = pytest.mark.cpu_only

PROGRAM = """
accumulator = cutlass.Float32(0)
for offset in range(3):
    for lane in range(2):
        base = offset * 16 + lane * 8
        for element in cutlass.range_constexpr(8):
            index = base + element
            value = values[index]
            accumulator = accumulator + value
answer = accumulator
"""


def test_independent_streams_cover_the_original_traversal():
    original = ast.parse(PROGRAM)
    changed = ast.Module(body=split_rolled_vector_sums(original.body), type_ignores=[])
    ast.fix_missing_locations(changed)
    namespace = {
        "cutlass": SimpleNamespace(Float32=np.float32, range_constexpr=range),
        "values": np.arange(48, dtype=np.float32),
    }
    exec(compile(changed, "<independent-sums>", "exec"), namespace)
    assert namespace["answer"] == np.arange(48, dtype=np.float32).sum()
    initializers = [
        statement
        for statement in changed.body
        if isinstance(statement, ast.Assign)
        and isinstance(statement.targets[0], ast.Name)
        and statement.targets[0].id.startswith("_cute_rolled_sum_")
    ]
    assert len(initializers) == 8


@pytest.mark.parametrize("width", [2, 16])
def test_independent_streams_inside_a_row_loop(width):
    # Two rows in the lanes of one thread, with packets of any width.
    body = textwrap.indent(PROGRAM.strip(), "    ")
    program = f"answers = []\nfor row in range(2):\n{body}"
    program = program.replace("* 16", f"* {2 * width}").replace("* 8", f"* {width}")
    program = program.replace("range_constexpr(8)", f"range_constexpr({width})")
    program = program.replace("answer = accumulator", "answers.append(accumulator)")
    tree = ast.parse(program)
    changed = ast.Module(body=split_rolled_vector_sums(tree.body), type_ignores=[])
    ast.fix_missing_locations(changed)
    values = np.arange(6 * width, dtype=np.float32)
    namespace = {
        "cutlass": SimpleNamespace(Float32=np.float32, range_constexpr=range),
        "values": values,
    }
    exec(compile(changed, "<independent-row-sums>", "exec"), namespace)
    assert namespace["answers"] == [values.sum()] * 2
    sums = {n.id for n in ast.walk(changed) if isinstance(n, ast.Name)}
    assert sum(name.startswith("_cute_rolled_sum_") for name in sums) == width


@pytest.mark.parametrize("reread", [False, True])
def test_independent_streams_behind_a_pipelined_load(reread):
    # The first packet is loaded before the loop, between the zero and it.
    # A statement there that reads the accumulator keeps the one sum.
    program = f"""
accumulator = cutlass.Float32(0)
packet = values[0:8] + {"accumulator" if reread else "0"}
for offset in range(3):
    current = packet
    packet = values[(offset + 1) * 8 : (offset + 2) * 8]
    for element in cutlass.range_constexpr(8):
        accumulator = accumulator + current[element]
answer = accumulator
"""
    tree = ast.parse(program)
    changed = ast.Module(body=split_rolled_vector_sums(tree.body), type_ignores=[])
    ast.fix_missing_locations(changed)
    values = np.arange(24, dtype=np.float32)
    namespace = {
        "cutlass": SimpleNamespace(Float32=np.float32, range_constexpr=range),
        "values": values,
    }
    exec(compile(changed, "<pipelined-sum>", "exec"), namespace)
    assert namespace["answer"] == values.sum()
    assert ("_cute_rolled_sum_" in ast.unparse(changed)) != reread


def test_other_loop_carried_state_keeps_the_original_order():
    program = PROGRAM.replace("value = values[index]", "value = value + values[index]")
    original = ast.parse(program)
    before = ast.unparse(original)
    changed = ast.Module(body=split_rolled_vector_sums(original.body), type_ignores=[])
    assert ast.unparse(changed) == before
