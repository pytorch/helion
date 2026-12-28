"""Shared operation boundaries for row-wise sorting and prefix selection.

The order of every sort and top-k of this backend is eager's. A NaN is above
every number, the infinities included: last ascending, first descending. The
two zeros are equal. A sort keeps equal elements, NaNs among them, in their
input order, which the default sort's unspecified ties allow; a top-k may
take equal elements in another order (``ordered_selection_args``). The values
are the selected elements' bits.

The row and fragment owners keep this order by integer ranks
(``topk_codegen``, ``..fragment_selection``): a NaN's rank is the largest, and
the two zeros share one in every sort. A top-k's ``ordinal`` rank mode gives
them two, -0.0 below +0.0, one of the orders of equal elements that a top-k
may take. The ordinary lowering's rank sort compares the values themselves
and gives a NaN, which compares false with everything, terms of its own
(``..scan_ops.cute_rank_sort_lines``).
"""

from __future__ import annotations

import operator

import torch
from torch.fx import Node

# The element types whose keys are 64 bits wide: a value of 32 bits with its column, or
# an int64 value alone.
INTEGER_SELECTION_DTYPES = (torch.int32, torch.int64)
FULL_PRECISION_DTYPES = (torch.float32, *INTEGER_SELECTION_DTYPES)


def integer_selection_fits(n: int, k: int, lanes: int = 16) -> bool:
    """Whether ``lanes`` threads select the ``k`` first of ``n`` integers in registers.

    The network is unrolled: a lane (of the default 16 of a row) sorts its keys in
    chunks of ``k`` and merges the chunks.  By the count below a compile takes, on a
    GB300's host, 5 seconds for 16 of 4,096 (3,840), 17 for 128 of 1,024 (4,608), 11 for
    16 of 8,192 (7,680), 71 for 16 of 32,768 (30,720), 126 for 128 of 8,192 (18,432) and
    six minutes for a sort of 256 (11,520).  The count is rough: 1 of 32,768 (2,048)
    takes 36, for the loads of a lane's 2,048 keys.  A search gives a candidate 60.
    """
    padded_k = 1 << (k - 1).bit_length()
    per_lane = max((n + lanes - 1) // lanes, padded_k)
    keys = 1 << (per_lane - 1).bit_length()
    depth = padded_k.bit_length() - 1
    return keys * (depth + 1) * (depth + 2) // 2 <= 7680


def is_ordered_selection(node: Node) -> bool:
    return node.target in (
        torch.ops.aten.topk.default,
        torch.ops.aten.sort.default,
        torch.ops.aten.sort.stable,
    )


def ordered_selection_args(
    node: Node,
) -> tuple[Node, int | None, int, bool, bool] | None:
    """Return the shared arguments of sorting and prefix selection.

    A missing count denotes a complete sort. Sorting always uses first-index
    ties, which also satisfies the default sort's unspecified tie ordering.
    Top-k may distinguish the two zero signs to permit exact value decoding.
    """
    if not is_ordered_selection(node) or not node.args:
        return None
    source = node.args[0]
    if not isinstance(source, Node):
        return None
    sorting = node.target in (torch.ops.aten.sort.default, torch.ops.aten.sort.stable)
    if sorting:
        if node.target is torch.ops.aten.sort.stable:
            if (
                len(node.args) != 1
                or set(node.kwargs) - {"stable", "dim", "descending"}
                or "stable" not in node.kwargs
                or node.kwargs["stable"] is not None
                and type(node.kwargs["stable"]) is not bool
            ):
                return None
        elif len(node.args) > 3 or set(node.kwargs) - {"dim", "descending"}:
            return None
        k = None
        dim = node.args[1] if len(node.args) > 1 else node.kwargs.get("dim", -1)
        descending = (
            node.args[2] if len(node.args) > 2 else node.kwargs.get("descending", False)
        )
    else:
        if not 2 <= len(node.args) <= 5 or node.kwargs:
            return None
        k = node.args[1]
        if type(k) is not int:
            return None
        dim = node.args[2] if len(node.args) > 2 else -1
        descending = node.args[3] if len(node.args) > 3 else True
    if type(dim) is not int or type(descending) is not bool:
        return None
    return source, k, dim, descending, sorting


def selection_args(node: Node) -> tuple[Node, int | None, bool, bool] | None:
    """Restrict shared selection arguments to a complete row's last axis."""
    arguments = ordered_selection_args(node)
    if arguments is None:
        return None
    source, k, dim, descending, sorting = arguments
    if dim not in (-1, 1):
        return None
    return source, k, descending, sorting


def selection_values_only(node: Node) -> bool:
    """Prove that the selection's tuple and original indices are unobserved.

    Every direct user must be the value getter in this graph. Shape queries,
    tuple returns, index getters and cross-graph escapes decline. This proof
    is independent of the value dtype and bounded-axis admission.
    """
    return (
        ordered_selection_args(node) is not None
        and bool(node.users)
        and all(
            user.graph is node.graph
            and user.target is operator.getitem
            and len(user.args) == 2
            and user.args[0] is node
            and type(user.args[1]) is int
            and user.args[1] == 0
            and not user.kwargs
            for user in node.users
        )
    )


def unordered_topk_args(node: Node) -> tuple[Node, int, int, bool] | None:
    """Bind a literal unordered top-k without borrowing sorting admission.

    The ordinary sorting owners may emit ordered results for either top-k mode.
    A compaction owner needs the explicit False rather than a schema default.
    """
    if node.target is not torch.ops.aten.topk.default:
        return None
    schema = node.target._schema.arguments
    if len(node.args) > len(schema) or set(node.kwargs) - {
        argument.name for argument in schema
    }:
        return None
    arguments: dict[str, object] = {}
    for position, argument in enumerate(schema):
        if position < len(node.args):
            if argument.name in node.kwargs:
                return None
            arguments[argument.name] = node.args[position]
        elif argument.name in node.kwargs:
            arguments[argument.name] = node.kwargs[argument.name]
        elif argument.has_default_value():
            arguments[argument.name] = argument.default_value
        else:
            return None
    source = arguments["self"]
    k, dim, largest = (
        arguments["k"],
        arguments["dim"],
        arguments["largest"],
    )
    if (
        not isinstance(source, Node)
        or type(k) is not int
        or type(dim) is not int
        or type(largest) is not bool
        or arguments["sorted"] is not False
    ):
        return None
    return source, k, dim, largest


def topk_outputs_keep_sort_lanes(node: Node) -> bool:
    """Whether every consumer preserves the sorted input's physical lane."""
    from ....language import memory_ops
    from ..memory_ops import _cute_topk_cast_input

    # Output ``j`` is held on the lane at position ``j`` of the sorted input
    # dim, which only a store addresses (``_cute_topk_store_index_exprs``);
    # dtype conversions retain that lane. Other consumers would read it on
    # the output dim's own lanes.
    pending = list(node.users)
    visited: set[Node] = set()
    while pending:
        output = pending.pop()
        if output in visited:
            continue
        visited.add(output)
        for user in output.users:
            if user.target is memory_ops.store and user.args[2] is output:
                continue
            if _cute_topk_cast_input(user) is output:
                pending.append(user)
                continue
            return False
    return True
