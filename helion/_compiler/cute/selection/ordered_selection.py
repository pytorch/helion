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

from ...._utils import cdiv
from ...._utils import next_power_of_2
from .sorting_networks import COMPACT_SORT_LAYERS


def supports_row_topk(dtype: torch.dtype, n: int, k: int) -> bool:
    """Both directions return ordered results, also valid for sorted=False."""
    return (
        dtype in (torch.float16, torch.bfloat16, torch.float32) and 0 < k <= n <= 32768
    )


def topk_keys_may_fit(n: int, lanes: int) -> bool:
    """Lower bound on key pressure for a row divided among these lanes."""
    # At least one register per real key, even with a compact encoding.
    # Padding a 200-element fragment to 256 adds constant sentinels, not
    # 56 more inputs. Counting every slot would reject this schedule even
    # though ptxas can keep the selection in 246 registers.
    registers_per_thread = 255
    return n <= lanes * registers_per_thread


def topk_comparison_words(dtype: torch.dtype, n: int, k: int, lanes: int) -> int:
    """Estimate the unrolled comparisons per thread in the default network.

    topk_codegen rounds the replicated prefix and the input fragment up
    to powers of two. selection_network._local_selection sorts each chunk
    of that prefix width in 1 + ... + depth layers. Each local or cross-lane
    merge takes one max and depth bitonic layers. Count one comparison per
    position per layer (min and max use the same operands), in 32-bit words.
    The FP32 keys pack the column alongside the value in an Int64.
    """
    width = next_power_of_2(k)
    depth = width.bit_length() - 1
    chunks = next_power_of_2(cdiv(n, lanes * width))
    sort_layers = chunks * depth * (depth + 1) // 2
    merges = chunks - 1 + (lanes.bit_length() - 1)
    words = 2 if dtype == torch.float32 else 1
    return words * width * (sort_layers + merges * (depth + 1))


def register_topk_ops(dtype: torch.dtype, n: int, k: int) -> int:
    """Count the instructions of the thread that ranks a row in register_topk.

    It sorts as many values as it keeps and merges them with the largest ones
    so far. Exchanging two 16-bit values with their columns takes one maximum
    and one minimum. FP32 values take a compare and four selects. The first
    layer of a merge keeps only the larger halves.
    """
    width = next_power_of_2(k)
    exchanges = sum(map(len, COMPACT_SORT_LAYERS.get(width, ())))
    exchanges += width // 2 * (width.bit_length() - 1)
    swap, keep = (5, 3) if dtype == torch.float32 else (2, 1)
    # Sign, inversion, NaN test, its select and the column.
    return cdiv(n, width) * (swap * exchanges + keep * width) + 5 * n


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
