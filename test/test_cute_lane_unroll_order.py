"""The loads-first lane unroll (``cute_lane_unroll``,
``helion/_compiler/cute/unroll_lane_loads.py``) emits the same code in every
process: the pure statements a nested lane loop's loads pull out of the outer
lane body enter the load phase in the order the loads read them, not in the
iteration order of a set of their names, which string hashing changes from one
process to the next."""

from __future__ import annotations

import ast

import pytest

from helion._compiler.ast_read_writes import HELION_LANE_LOOP_VAR_ATTR
from helion._compiler.cute.unroll_lane_loads import unroll_lane_loads

pytestmark = pytest.mark.cpu_only


def test_outer_dependencies_hoist_in_the_order_the_loads_read_them() -> None:
    # Eight offsets of the outer lane body, read by the nested lane loop's
    # load in reverse order: a set of their names would match that order in
    # one of 8! cases.
    names = [f"offset_{i}" for i in range(8)]
    source = "\n".join(
        [
            "for lane_1 in range(2):",
            *(f"    {name} = lane_1 + {i}" for i, name in enumerate(names)),
            "    for lane_0 in range(2):",
            f"        value = (ptr + lane_0 + {' + '.join(reversed(names))}).load()",
            "        (out + lane_0).store(value)",
        ]
    )
    (outer,) = ast.parse(source).body
    assert isinstance(outer, ast.For)
    setattr(outer, HELION_LANE_LOOP_VAR_ATTR, "lane_1")
    setattr(outer.body[-1], HELION_LANE_LOOP_VAR_ATTR, "lane_0")
    body, fired = unroll_lane_loads([outer], 2, lambda name: name)
    assert fired
    load_phase = next(
        stmt
        for stmt in body
        if isinstance(stmt, ast.For)
        and "_lane_unroll_loads_0.append" in ast.unparse(stmt)
    )
    hoisted = [
        stmt.targets[0].id  # type: ignore[union-attr]
        for stmt in load_phase.body
        if isinstance(stmt, ast.Assign)
    ]
    assert hoisted == names[::-1]


def _packet_lanes(lanes: int) -> ast.For:
    """A lane loop that loads a predicated and a plain packet per lane."""
    words = "ir.VectorType.get([4], cutlass.Uint32.mlir_type)"
    halves = "ir.VectorType.get([8], cutlass.Uint16.mlir_type)"
    product = (
        "cutlass.Float32(cutlass.Uint32(w[vec_lane_0])) "
        "* cutlass.Float32(cutlass.Uint16(x[vec_lane_0]))"
    )
    source = "\n".join(
        [
            f"for lane_0 in range({lanes}):",
            "    base = lane_0 * 16",
            f"    w = _cute_load_v16b_if(weights.iterator + base, row < rows, {words})",
            f"    x = cute.arch.load(vector.iterator + base, {halves})",
            "    for vec_lane_0 in cutlass.range_constexpr(4):",
            f"        total = total + {product}",
        ]
    )
    (loop,) = ast.parse(source).body
    assert isinstance(loop, ast.For)
    setattr(loop, HELION_LANE_LOOP_VAR_ATTR, "lane_0")
    return loop


def test_predicated_packets_issue_in_the_load_phase() -> None:
    """A predicated packet load (``_cute_load_vNb_if``) is a load like any
    other: the unroll issues it with the plain packets before the first
    lane computes, and counts it among the packets a thread holds live."""
    body, fired = unroll_lane_loads([_packet_lanes(4)], 4, lambda name: name)
    assert fired
    load_phase, compute_phase = (stmt for stmt in body if isinstance(stmt, ast.For))
    loads = ast.unparse(load_phase)
    assert "w = _cute_load_v16b_if(" in loads
    assert "_lane_unroll_loads_0.append(w)" in loads
    assert "_lane_unroll_loads_1.append(x)" in loads
    assert "_cute_load_v16b_if(" not in ast.unparse(compute_phase)
    # Two packets per lane: sixteen lanes unroll eight ways, sixteen packets.
    body, fired = unroll_lane_loads([_packet_lanes(16)], 16, lambda name: name)
    assert fired
    unrolled = ast.unparse(ast.Module(body=body, type_ignores=[]))
    assert "for lane_0_blk in range(2):" in unrolled
    assert unrolled.count("for lane_0_u in cutlass.range_constexpr(8):") == 2
