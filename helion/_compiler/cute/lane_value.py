"""The value of one element of a tile whose elements all hold one value (CuTe).

``names_a_lane`` tells the reduction emitter whether the code of a value reads
a lane of the loop that walks the reduced block; ``lane_value`` is what the
generated code calls where it does not (``CuteBlockReductionEmitter.
lane_element``).
"""

from __future__ import annotations

import ast
from typing import TYPE_CHECKING

from ..ast_read_writes import ReadWrites

if TYPE_CHECKING:
    from collections.abc import Iterable
    from collections.abc import Sequence


def lane_value(value: object, *lanes: object) -> object:
    """``value``, as the element at ``lanes`` of a tile that holds it everywhere.

    Called while the DSL traces the kernel (plain Python): the kernel gets
    ``value`` itself, and nothing uses the lanes.
    """
    return value


def names_a_lane(
    value: str,
    statements: Sequence[Sequence[ast.AST]],
    lane_names: Iterable[str],
    masks: Iterable[str],
) -> bool:
    """Whether the code that computes the expression ``value`` reads one of
    ``lane_names``, as the lane placement sees it (``lane_loops/placement.py``).

    ``statements`` are the statement lists emitted so far, from the outermost
    to the innermost, and ``masks`` the tile masks: a mask reads the lane's
    index, but the placement takes a value that it selects for one that is the
    same in every lane.  False also where a loop computes the value from a
    later iteration's statement, which one walk from the end does not follow.
    """
    # (that module reaches the backend, which imports this one)
    from .lane_loops.statements import _dependence_pieces

    lanes, ignored = frozenset(lane_names), frozenset(masks)
    wanted = set(ReadWrites.from_ast(ast.parse(value, mode="eval")).reads)
    if wanted & lanes:
        return True
    for body in reversed(statements):
        for statement in reversed(body):
            for reads, writes in reversed([*_dependence_pieces(statement, {})]):
                if writes & wanted:
                    wanted |= reads - ignored
                    if wanted & lanes:
                        return True
    return False
