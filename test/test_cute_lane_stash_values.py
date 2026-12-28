"""The lane split's register stash holds one scalar per lane, nothing else.

A lane loop that runs an operation once per lane (a matrix product, a
reduction across threads) ahead of a reduction over the lanes is split around
that operation: its region runs once, and each value the later sweeps read is
kept in ``_lane_stash_<n>_<name>``, one register slot per lane.  A slot is a
scalar of the DSL.  The accumulator fragment of a universal MMA is a value of
that region which the statements after it read (they copy it to shared
memory), and so was written to a slot: the DSL then failed the kernel with
``ValueError: unsupported data type`` when it was compiled for a device.  The
split now refuses a stashed value that the loop shows to be no scalar, by
name.  The rule is tested on lane loops built by hand, one per kind of value,
and on a kernel rendered on CPU for a B200.

The later sweeps also have to read every value that only that region can
produce, as the region left it: a sum that the region used before its next
operation, two states of one sum, a product it read back from shared memory.
Lane loops built by hand are lowered and run by a small interpreter, whose
slots take one type and whose buffers start out as NaN
(``test_cute_lane_loop_reduce_two_pass.py`` runs such kernels on a GPU).
"""

from __future__ import annotations

import ast
import math
import re
from types import SimpleNamespace
from typing import TYPE_CHECKING

import pytest
import torch

import helion
from helion._compiler.ast_read_writes import ast_rename
from helion._compiler.cute.lane_loops import split
from helion._compiler.cute.lane_loops.markers import _create_lane_loop
from helion._compiler.cute.lane_loops.markers import _lane_reduce_marker_expr
from helion._compiler.cute.lane_loops.split import _non_scalar_lane_value
from helion._compiler.cute.lane_loops.split import split_lane_loop_reductions
from helion._testing import default_cute_mma_support
from helion._testing.lane_stash_kernels import running_product
from helion._testing.lane_stash_kernels import scaled_first_half
from helion._testing.lane_stash_kernels import two_products_and_row_sums
from helion._testing.lane_stash_kernels import whole_products
import helion.language as hl

if TYPE_CHECKING:
    from collections.abc import Callable

pytestmark = pytest.mark.cpu_only

_COLLECTIVE = (
    "_cute_grouped_reduce_shared_two_stage(cutlass.Float32(lane + 1), 'sum', "
    "cutlass.Float32(0), cutlass.Int32(0), cutlass.Int32(0), cutlass.Int32(0), "
    "pre=1, group_span=64, group_count=1)"
)
_RENAMES = {"acc_1": "acc", "mma_result": "acc", "acc": "acc"}
# A product that goes through a view into a buffer of the lane.
_FILL = f"""
fragment = cute.make_rmem_tensor(1, cutlass.Float32)
buffer = cute.arch.alloc_smem(cutlass.Float32, 8)
tensor = cute.make_tensor(buffer, cute.make_layout((8,)))
for step in range(2):
    fragment[0] = {_COLLECTIVE}
part = thr_mma.partition_C(tensor)
part[lane] = fragment[0]
"""
# Two steps of a device loop that adds a collective of ``{2}`` to ``{0}``.
_K_LOOP = (
    "for step in range(2):\n    {0}_copy = {0}\n    {1} = {0}_copy + "
    + _COLLECTIVE.replace("lane + 1", "{2}")
)


def _lane_loop(
    in_loop: str,
    read: str = "cutlass.Float32(0)",
    setup: str = "",
    after: str = "",
    total: str = "acc_1",
) -> ast.For:
    """matmul_layernorm's shape: a collective K loop re-derives the per-lane
    ``acc`` that the reduction over the lane axis consumes.  ``in_loop`` holds
    statements of the K loop that write one more value, ``setup`` and ``after``
    statements ahead of the loop and behind it, and ``read`` is an expression
    of the store behind the reduction.  ``total`` is the K loop's name for
    ``acc``."""
    marker = _lane_reduce_marker_expr(
        "acc", "sum", "cutlass.Float32(0)", 1, owner_lane="lane"
    )
    k_loop = "".join(f"    {line}\n" for line in in_loop.splitlines())
    source = (
        "acc = cutlass.Float32(0.0)\n"
        f"{setup}\n"
        "for step in range(2):\n"
        "    acc_copy = acc\n"
        f"    partial = {_COLLECTIVE}\n"
        f"{k_loop}"
        f"    {total} = acc_copy + partial\n"
        f"{after}\n"
        f"reduced = {marker}\n"
        f"(out.iterator + lane).store(acc - reduced + {read})"
    )
    return _create_lane_loop("lane", 8, list(ast.parse(source).body))


def _lower(loop: ast.For, renames: dict[str, str] = _RENAMES) -> str:
    lowered = split_lane_loop_reductions([loop], rename_groups=renames)
    return ast.unparse(ast.Module(body=lowered, type_ignores=[]))


def _slots(code: str) -> list[tuple[str, str]]:
    """The name and the type of each register stash."""
    return re.findall(
        r"_lane_stash_\d+_(\w+) = cute\.make_rmem_tensor\(\d+, cutlass\.(\w+)\)", code
    )


# One case per kind of value the generated code binds in a lane loop that is
# not a scalar, and per sign of it the rule reads: how the name is bound (a
# tensor constructor, a method that makes a fragment or a partition, a
# display), how it is used (an index, an attribute, an iteration), and which
# call takes it (``cute.gemm``, ``cute.size``).  The first is the universal
# MMA's own shape: the K loop fills the fragment, and the statements behind it
# copy the fragment to shared memory and read the thread's element back.
_NON_SCALARS = {
    "accumulator_fragment": SimpleNamespace(
        loop=_lane_loop(
            "acc_frag[0] = partial\ncute.gemm(tiled_mma, acc_frag, r_a, r_b, acc_frag)",
            setup=(
                "acc_frag = cute.make_rmem_tensor(4, cutlass.Float32)\n"
                "c_smem = cute.make_tensor(c_buffer, c_layout)"
            ),
            after=(
                "t_c = thr_mma.partition_C(c_smem)\n"
                "t_c[0] = acc_frag[0]\n"
                "mma_result = c_smem[lane]"
            ),
        ),
        name="acc_frag",
        kind="the accumulator fragment of a matrix product",
    ),
    "register_fragment": SimpleNamespace(
        loop=_lane_loop(
            "kept = cute.make_rmem_tensor(1, cutlass.Float32)\nkept[0] = partial",
            "kept[0]",
        ),
        name="kept",
        kind="a tensor or a register fragment",
    ),
    # Read behind the region alone: a later sweep would allocate another buffer.
    "filled_buffer": SimpleNamespace(
        loop=_lane_loop("", "tensor[lane]", setup=_FILL),
        name="tensor",
        kind="a tensor or a register fragment",
    ),
    # Behind the region alone, too, and by another name.
    "filled_alias": SimpleNamespace(
        loop=_lane_loop(
            "",
            "view[lane]",
            setup=_FILL.replace("part =", "alias = tensor\npart ="),
            after="view = thr_mma.partition_C(alias)",
        ),
        name="alias",
        kind="a tensor or a register fragment",
    ),
    "partition": SimpleNamespace(
        loop=_lane_loop(
            "kept = thr_mma.partition_C(c_smem)", "cutlass.Float32(cute.size(kept))"
        ),
        name="kept",
        kind="a tensor or a register fragment",
    ),
    "sized": SimpleNamespace(
        loop=_lane_loop("kept = packet_of(partial)", "cute.size(kept)"),
        name="kept",
        kind="a tensor or a register fragment",
    ),
    "tuple": SimpleNamespace(
        loop=_lane_loop("kept = (partial, step)", "kept[0]"),
        name="kept",
        kind="a Python sequence",
    ),
    "iterated": SimpleNamespace(
        loop=_lane_loop(
            "kept = values_of(partial)\nfor value in kept:\n    consume(value)",
            "total_of(kept)",
        ),
        name="kept",
        kind="a Python sequence",
    ),
    "unpacked": SimpleNamespace(
        loop=_lane_loop("kept = values_of(partial)\nhead, rest = kept", "last(kept)"),
        name="kept",
        kind="a Python sequence",
    ),
    "indexed": SimpleNamespace(
        loop=_lane_loop("kept = packet_of(partial)", "kept[0]"),
        name="kept",
        kind=r"a container \(the loop indexes it\)",
    ),
    "object": SimpleNamespace(
        loop=_lane_loop(
            "kept = tiled_mma.get_slice(lane + step)", "cutlass.Float32(kept.thr_idx)"
        ),
        name="kept",
        kind=r"an object \(the loop reads its attributes\)",
    ),
}


@pytest.mark.parametrize("case", sorted(_NON_SCALARS))
def test_register_stash_refuses_a_value_that_is_no_scalar(case: str) -> None:
    value = _NON_SCALARS[case]
    with pytest.raises(
        helion.exc.BackendUnsupported,
        match=rf"would keep '{value.name}' for every lane: '{value.name}' is "
        rf"{value.kind}, and a per-lane register stash holds one scalar per lane. "
        "Set num_threads so that the reduced dimension has one thread per element",
    ):
        _lower(value.loop)


def test_register_stash_keeps_the_scalars_of_the_collective_region() -> None:
    """The twin that compiles: a second value of the K loop that is a scalar
    takes a slot beside the accumulator's.  Its own conversion (``.to``) is
    an attribute a scalar has."""
    code = _lower(
        _lane_loop(
            "kept = cutlass.Float32(partial)",
            "cutlass.Float32(kept.to(cutlass.Float64))",
        )
    )
    assert "_helion_lane_reduce" not in code
    for name in ("acc", "kept"):
        (stash,) = {
            line.split(" = ")[0]
            for line in code.splitlines()
            if line.endswith(f"_{name} = cute.make_rmem_tensor(8, cutlass.Float32)")
        }
        assert stash.startswith("_lane_stash_")
        # One compute pass writes the slot; each of the two later sweeps (the
        # fold of the reduction and the store) reads it.
        assert code.count(f"{stash}[lane] = {name}\n") == 1
        assert code.count(f"{name} = {stash}[lane]\n") == 2
    assert code.count(_COLLECTIVE) == 1


@pytest.mark.parametrize("element", ["x_copy", "x_1"])
def test_what_a_loop_only_reads_takes_no_slot(element: str) -> None:
    """A loop reads each of its inputs through a copy, ``x_copy = x``, and may name
    another value after it."""
    body = f"x_copy = x\n{element} = x_copy[lane]\npartial = partial + {element}"
    assert _slots(_lower(_lane_loop(body, "x[lane]"))) == [("acc", "Float32")]
    # A kernel that merges no names has no rename groups.
    loop = _lane_loop(body, "x[lane]", total="acc")
    assert _slots(_lower(loop, {})) == [("acc", "Float32")]


def test_the_type_of_a_slot_is_found_in_one_pass() -> None:
    """Each of these values names the one ahead of it twice."""
    chain = "\n".join(f"v{i + 1} = v{i} + v{i}" for i in range(2000))
    code = _lower(_lane_loop(f"v0 = partial\n{chain}", "v2000"))
    assert sorted(_slots(code)) == [("acc", "Float32"), ("v2000", "Float32")]


def test_a_predicate_takes_a_boolean_slot() -> None:
    marker = _lane_reduce_marker_expr(
        "found", "any", "cutlass.Boolean(False)", 1, owner_lane="lane"
    )
    source = (
        f"flag = cute.math.isinf({_COLLECTIVE})\nfound = flag\nreduced = {marker}\n"
        "(out.iterator + lane).store(cute.select(reduced, flag, lane))"
    )
    code = _lower(_create_lane_loop("lane", 8, list(ast.parse(source).body)))
    assert _slots(code) == [("flag", "Boolean")]


def test_a_value_the_body_only_passes_on_is_taken_for_a_scalar() -> None:
    """What the rule cannot see: a value with no sign in the lane body."""
    body = ast.parse("kept = helper(lane)\nconsume(kept)").body
    assert _non_scalar_lane_value("kept", body) is None
    assert _non_scalar_lane_value("lane", body) is None


class _Slots(list):
    """Register slots or a shared buffer.  The content starts out as NaN."""

    def __init__(self, extent: int, kind: type) -> None:
        super().__init__([math.nan] * extent)
        self.kind = kind

    def __setitem__(self, index, value) -> None:
        assert type(value) is self.kind, f"{value!r} stored as {self.kind.__name__}"
        super().__setitem__(index, value)


class _Out(dict):
    """A tensor of zeros, with the elements that ``(out.iterator + lane).store(value)``
    writes or an atomic of ``(out.iterator + lane).llvm_ptr`` adds to."""

    @property
    def iterator(self) -> _Out:
        return self

    def __missing__(self, offset: int) -> float:
        return 0.0

    def __add__(self, offset: int) -> SimpleNamespace:
        return SimpleNamespace(
            load=lambda: self[offset],
            store=lambda value: self.update({offset: value}),
            llvm_ptr=(self, offset),
        )


class _BFloat16(float):
    """A type of its own to the slots."""


def _atomic_add(pointer: tuple[_Out, int], val: float, sem: str) -> float:
    tensor, offset = pointer
    found = tensor[offset]
    tensor[offset] = found + val
    return found


_DEVICE = {
    "cutlass": SimpleNamespace(
        BFloat16=_BFloat16, Float32=float, Int32=int, Int64=int, range=range
    ),
    "cute": SimpleNamespace(
        arch=SimpleNamespace(
            alloc_smem=lambda kind, extent: _Slots(extent, kind),
            atomic_add=_atomic_add,
            thread_idx=lambda: (0, 0, 0),
        ),
        make_rmem_tensor=_Slots,
        make_layout=lambda shape: shape,
        make_tensor=lambda buffer, layout: buffer,
    ),
    "thr_mma": SimpleNamespace(partition_C=lambda tensor: tensor),
    # 64 threads that all hold the same value.
    "_cute_grouped_reduce_shared_two_stage": lambda value, *_, **__: value * 64,
}
_SUM = "acc = cutlass.Float32(0.0)\n" + _K_LOOP.format("acc", "acc_1", "lane + 1")
_MORE = "more = cutlass.Float32(0.0)\n" + _K_LOOP.format("more", "more_1", "lane + 1")
_ATOMIC = (
    "{} = cute.arch.atomic_add((counts.iterator + lane).llvm_ptr, val={}, "
    "sem='relaxed')"
)
_STORE = "(out.iterator + lane).store({})"
_COUNT = "counts.iterator.store(cutlass.Float32(7.0))"
_MORE_HALF = "for step in range(1):\n    half = half + 1.0"
_AGAIN = _lane_reduce_marker_expr(
    "{}", "sum", "cutlass.Float32(0)", 1, owner_lane="lane"
)
_UPDATES = (
    "scale = cutlass.Float32(0.0)\n"
    + _K_LOOP.format("scale", "scale_1", "3")
    + "\n{}\n"
    + _K_LOOP.format("scale", "scale_2", "3").replace("scale_copy", "scale_copy_1")
)
_CHAIN = (
    _K_LOOP.format("scale", "scale_1", "3")
    + f"\nsecond = (row - scale) * reduced\nagain = {_AGAIN.format('second')}\n"
    + _STORE.format("row - again")
)

# What the lane computes ahead of the reduction, the value it reduces, the
# type of the total, what it does with it, and what is stored for ``row = lane
# + 1``.  The sum of all rows is 36.
_REGIONS = {
    # The sum is used before the next collective starts from its own zero.
    "scaled_between": (
        f"{_SUM}\nhalf = acc * 0.5\n{_MORE}\nboth = half + more",
        "both",
        "cutlass.Float32",
        _STORE.format("reduced - half"),
        lambda row: 192.0 * 36 - 64.0 * row,
    ),
    # The next collective goes on from the sum, and both states are read.
    "two_states": (
        f"{_SUM}\nhalf = acc * 0.5\n"
        + _K_LOOP.format("acc", "acc_2", "lane + 1")
        + "\nboth = half + acc",
        "both",
        "cutlass.Float32",
        _STORE.format("reduced - acc"),
        lambda row: 320.0 * 36 - 256.0 * row,
    ),
    # What the second loop adds is the same for every lane; the sum is not.
    "second_loop_invariant": (
        f"{_SUM}\n"
        + _K_LOOP.format("acc", "acc_2", "3").replace("acc_copy", "acc_copy_1"),
        "acc",
        "cutlass.Float32",
        _STORE.format("reduced - acc"),
        lambda row: 128.0 * 36 + 7 * 384.0 - 128.0 * row,
    ),
    # A product goes through a view into a buffer of the lane, as a universal
    # MMA's does, and is read back ahead of the next collective.  The buffer tells
    # that it is fp32: the total adds up integers.
    "shared_memory": (
        f"{_FILL}\nacc = tensor[lane]\n{_MORE}\nboth = cutlass.Int32(acc + more)",
        "both",
        "cutlass.Int64",
        _STORE.format("reduced - both"),
        lambda row: 192 * 36 - 192 * row,
    ),
    # The buffer goes by a second name where it is filled.
    "aliased_memory": (
        _FILL.replace("part = thr_mma.partition_C(tensor)", "alias = tensor")
        .replace("part[lane]", "alias[lane]")
        .strip()
        + f"\nacc = tensor[lane]\n{_MORE}\nboth = acc + more",
        "both",
        "cutlass.Float32",
        _STORE.format("reduced - both"),
        lambda row: 192.0 * 36 - 192.0 * row,
    ),
    # That product is fp32, whatever the accumulator started from.
    "narrow_seed": (
        (
            f"acc = cutlass.BFloat16(0.0)\n{_FILL}\nmma_result = tensor[lane]\n"
            f"{_MORE}\nboth = acc + more"
        ),
        "both",
        "cutlass.Float32",
        _STORE.format("reduced - acc"),
        lambda row: 192.0 * 36 - 64.0 * row,
    ),
    # The slot holds the fp32 sum, not the integer that the total adds up.
    "converted": (
        f"{_SUM}\nwhole = cutlass.Int32(acc)",
        "whole",
        "cutlass.Int64",
        _STORE.format("reduced - whole"),
        lambda row: 128 * 36 - 128 * row,
    ),
    # Each atomic runs once a lane: the one ahead of the second loop finds zero, and
    # the one behind it the first sum.
    "atomics": (
        (
            f"{_SUM}\n{_ATOMIC.format('found', 'acc')}\n{_MORE}\n"
            f"{_ATOMIC.format('left', 'more')}\nboth = found + left"
        ),
        "both",
        "cutlass.Float32",
        _STORE.format("reduced - left"),
        lambda row: 128.0 * 36 - 128.0 * row,
    ),
    # A second sum is the same for every lane, and only the region has it.
    "lane_invariant": (
        f"{_SUM}\nscale = cutlass.Float32(0.0)\n"
        + _K_LOOP.format("scale", "scale_1", "3")
        + "\nboth = acc * scale",
        "both",
        "cutlass.Float32",
        _STORE.format("reduced - acc"),
        lambda row: 128.0 * 384 * 36 - 128.0 * row,
    ),
    # The store behind the reduction rewrites the sum, in a loop or in a branch.
    "loop_behind": (
        _SUM,
        "acc",
        "cutlass.Float32",
        "for step in range(2):\n    acc_copy_1 = acc\n"
        "    acc_2 = acc_copy_1 * 0.5 + reduced\n    " + _STORE.format("acc_2"),
        lambda row: 1.5 * 128.0 * 36 + 32.0 * row,
    ),
    # Such a loop stands between two reductions.  The second reads the sum too, and the
    # last store what the loop's store overwrites.
    "loop_between": (
        f"found = (counts.iterator + lane).load()\n{_SUM}",
        "acc",
        "cutlass.Float32",
        "for step in range(2):\n    acc_copy_1 = acc\n"
        "    acc_2 = acc_copy_1 * 0.5 + reduced\n"
        "    (counts.iterator + lane).store(acc_2)\nagain = "
        + _lane_reduce_marker_expr(
            "acc", "sum", "cutlass.Float32(0)", 1, owner_lane="lane"
        )
        + "\n"
        + _STORE.format("again - acc + found"),
        lambda row: 32.0 * 36 + 10.5 * 128.0 * 36 - 32.0 * row,
    ),
    # That store may go through a pointer that has a name, and the reduction may have no
    # collective ahead of it.
    "store_ahead": (
        (
            "found = (counts.iterator + lane).load()\nacc = cutlass.Float32(lane + 1)\n"
            "pointer = counts.iterator + lane\npointer.store(acc)"
        ),
        "acc",
        "cutlass.Float32",
        _STORE.format("reduced - acc + found"),
        lambda row: 36.0 - row,
    ),
    "store_between": (
        f"found = (counts.iterator + lane).load()\n{_SUM}",
        "acc",
        "cutlass.Float32",
        "pointer = counts.iterator + lane\npointer.store(acc)\nagain = "
        + _lane_reduce_marker_expr(
            "acc", "sum", "cutlass.Float32(0)", 1, owner_lane="lane"
        )
        + "\n"
        + _STORE.format("reduced + again - acc + found"),
        lambda row: 2 * 128.0 * 36 - 128.0 * row,
    ),
    "branch_behind": (
        _SUM,
        "acc",
        "cutlass.Float32",
        "if lane < 8:\n    acc_2 = acc + 1.0\n    " + _STORE.format("reduced - acc_2"),
        lambda row: 128.0 * 36 - 128.0 * row - 1.0,
    ),
    # What a later sweep needs comes from a loop that also stores.  The store behind
    # that loop is the last one.
    "stores": (
        (
            "row = cutlass.Float32(lane + 1)\nhalf = row\nfor step in range(2):\n"
            "    half_copy = half\n    half_1 = half_copy * 0.5 + row\n"
            "    (counts.iterator + lane).store(half_1)\n"
            f"(counts.iterator + lane).store(row)\n{_SUM}"
        ),
        "half",
        "cutlass.Float32",
        _STORE.format("reduced - acc"),
        lambda row: 1.75 * 36 - 128.0 * row,
    ),
    # The input is updated in place ahead of the collective.
    "updated_input": (
        (
            "found = (counts.iterator + lane).load()\n"
            f"(counts.iterator + lane).store(found + lane + 1)\n{_SUM}\n"
            "both = acc + found"
        ),
        "both",
        "cutlass.Float32",
        _STORE.format("reduced - acc - found"),
        lambda row: 128.0 * 36 - 128.0 * row,
    ),
    # Or it is read by a subscript, of a second name for the tensor.
    "updated_element": (
        (
            "alias = counts\nfound = alias[lane]\n"
            f"(counts.iterator + lane).store(found + lane + 1)\n{_SUM}\n"
            "both = acc + found"
        ),
        "both",
        "cutlass.Float32",
        _STORE.format("reduced - acc - found"),
        lambda row: 128.0 * 36 - 128.0 * row,
    ),
    # A store ahead of the collective is there when a later sweep reads the element.
    "stored_element": (
        (
            "(counts.iterator + lane).store(cutlass.Float32(lane + 1))\n"
            f"found = counts[lane]\n{_SUM}\nboth = acc + found"
        ),
        "both",
        "cutlass.Float32",
        _STORE.format("reduced - both"),
        lambda row: 129.0 * 36 - 129.0 * row,
    ),
    # A store that cannot hit the element behind it.
    "other_tensor": (
        (
            f"{_SUM}\n(counts.iterator + lane).store(acc)\nfound = out[lane]\n"
            "both = acc + found"
        ),
        "both",
        "cutlass.Float32",
        _STORE.format("reduced - both"),
        lambda row: 128.0 * 36 - 128.0 * row,
    ),
    # A sum that is the same for every lane, in a loop that runs for each of them: it
    # also writes ``side``, as a branch does that asks for the lane.
    "invariant_sum": (
        (
            "row = cutlass.Float32(lane + 1)\nscale = cutlass.Float32(0.0)\n"
            + _K_LOOP.format("scale", "scale_1", "3")
            + "\n    side = scale_copy + 1.0"
        ),
        "row",
        "cutlass.Float32",
        "if lane < 3:\n    side_1 = row\n" + _STORE.format("reduced - scale"),
        lambda row: 36 - 384.0,
    ),
    # A chain of reductions.  The second reads a sum behind a collective, the first ahead
    # of it: by another name, or the sum itself.
    "chain": (
        (
            "row = cutlass.Float32(lane + 1)\nscale = cutlass.Float32(0.0)\n"
            "offset = scale + 1.0\nfirst = row - offset"
        ),
        "first",
        "cutlass.Float32",
        _CHAIN,
        lambda row: row - 28.0 * (36.0 - 8 * 384.0),
    ),
    "chain_of_a_sum": (
        "row = cutlass.Float32(lane + 1)\nscale = cutlass.Float32(1.0)",
        "scale",
        "cutlass.Float32",
        _CHAIN,
        lambda row: row - 8.0 * (36.0 - 8 * 385.0),
    ),
    # What is the same for every lane runs once between the reductions of a chain, also a
    # value between two updates of a sum: the last sweep reads it, or the next reduction.
    "between_updates": (
        _UPDATES.format(
            "one = cutlass.Float32(1.0)\nside = lane + one\nhalf = scale * 0.5 + one"
        ),
        "scale",
        "cutlass.Float32",
        f"again = {_AGAIN.format('reduced')}\n{_STORE.format('half - again')}",
        lambda row: 193.0 - 64 * 768.0,
    ),
    "between_and_reduced": (
        _UPDATES.format("half = scale * 0.5"),
        "scale",
        "cutlass.Float32",
        (
            f"more = reduced + half + {_COLLECTIVE.replace('lane + 1', '3')}\n"
            f"again = {_AGAIN.format('more')}\n{_STORE.format('again')}"
        ),
        lambda row: 8 * (8 * 768.0 + 192.0 + 192.0),
    ),
    # The value of a collective is the same for every lane, and its name is not.
    "one_name": (
        (
            "row = cutlass.Float32(lane + 1)\nside = row\nfor step in range(2):\n"
            f"    side = {_COLLECTIVE.replace('lane + 1', '3')}"
        ),
        "side",
        "cutlass.Float32",
        _STORE.format("reduced - side"),
        lambda row: 7 * 192.0,
    ),
    # A loop or a branch behind the reduction updates the total, which is one for all
    # lanes, or what a second reduction reads.
    "total_in_a_loop": (
        _SUM,
        "acc",
        "cutlass.Float32",
        "for step in range(2):\n    reduced_copy = reduced\n"
        "    reduced_1 = reduced_copy * 0.5 + acc\n" + _STORE.format("reduced"),
        lambda row: 32.0 * 36 + 192.0 * row,
    ),
    # The names that keep them apart may be taken.
    "total_in_a_branch": (
        "acc = cutlass.Float32(lane + 1)\nreduced_lane_total = cutlass.Float32(7.0)",
        "acc",
        "cutlass.Float32",
        "if lane < 8:\n    reduced_1 = reduced + acc\n"
        + _STORE.format("reduced + reduced_lane_total"),
        lambda row: 36.0 + row + 7.0,
    ),
    "input_in_a_loop": (
        "acc = cutlass.Float32(lane + 1)\nreduced_lane_input = cutlass.Float32(7.0)",
        "acc",
        "cutlass.Float32",
        "for step in range(2):\n    acc_copy_1 = acc\n"
        "    acc_2 = acc_copy_1 * 0.5 + 1.0\nagain = "
        + _lane_reduce_marker_expr(
            "acc", "sum", "cutlass.Float32(0)", 1, owner_lane="lane"
        )
        + "\n"
        + _STORE.format("reduced - again + acc + reduced_lane_input"),
        lambda row: 36.0 - (36.0 / 4 + 8 * 1.5) + row / 4 + 1.5 + 7.0,
    ),
}
# What the case leaves in ``counts``.
_COUNTS = {
    "atomics": lambda row: 256.0 * row,
    "loop_between": lambda row: 32.0 * row + 1.5 * 128.0 * 36,
    "other_tensor": lambda row: 128.0 * row,
    "store_ahead": lambda row: 1.0 * row,
    "store_between": lambda row: 128.0 * row,
    "stored_element": lambda row: 1.0 * row,
    "stores": lambda row: 1.0 * row,
    "updated_element": lambda row: 1.0 * row,
    "updated_input": lambda row: 1.0 * row,
}


@pytest.mark.parametrize("case", sorted(_REGIONS))
def test_later_sweeps_read_what_the_region_left(case: str) -> None:
    source, reduced, kind, behind, expected = _REGIONS[case]
    marker = _lane_reduce_marker_expr(
        reduced, "sum", f"{kind}(0)", 1, owner_lane="lane"
    )
    source += f"\nreduced = {marker}\n{behind}"
    merged = ("acc", "half", "more", "reduced", "scale", "side")
    renames = {"mma_result": "acc"} | {
        f"{name}{suffix}": name for name in merged for suffix in ("", "_1", "_2")
    }
    lowered = ast.Module(
        body=split_lane_loop_reductions(
            [_create_lane_loop("lane", 8, list(ast.parse(source).body))],
            proven_disjoint_tensor_pairs={frozenset(("out", "counts"))},
            rename_groups=renames,
        ),
        type_ignores=[],
    )
    code = ast.unparse(lowered)
    # The collectives run in the first sweep alone.
    assert code.count("_cute_grouped_reduce_shared_two_stage(") == source.count(
        "_cute_grouped_reduce_shared_two_stage("
    )
    out, counts = _Out(), _Out()
    exec(
        compile(ast.fix_missing_locations(ast_rename(lowered, renames)), case, "exec"),
        {**_DEVICE, "out": out, "counts": counts},
    )
    assert out == {lane: expected(lane + 1) for lane in range(8)}
    left = _COUNTS.get(case)
    assert counts == ({} if left is None else {i: left(i + 1) for i in range(8)})


@pytest.mark.parametrize(
    ("name", "element", "together", "ahead"),
    [
        ("", "counts[lane]", False, _SUM),
        ("", "counts[lane]", False, "acc = cutlass.Float32(lane)"),
        ("alias_1 = counts", "alias[lane]", True, _SUM),
        ("alias_1 = counts", "alias[lane]", True, "acc = cutlass.Float32(lane)"),
        ("alias = counts.view(8) if lane < 8 else None", "alias[lane]", True, _SUM),
        ("coord = None\nalias = counts[coord]", "alias[lane]", True, _SUM),
        ("pointer = counts.iterator + lane", "pointer[0]", True, _SUM),
    ],
)
def test_a_fold_does_not_read_ahead_of_a_store(
    name: str, element: str, together: bool, ahead: str
) -> None:
    """The store runs in the last sweep.  The fold would read the element from before."""
    marker = _lane_reduce_marker_expr(
        "found", "sum", "cutlass.Float32(0)", 1, owner_lane="lane"
    )
    store, read = "(counts.iterator + lane).store(acc)", f"found = {element}"
    behind = f"{store}\n{read}"
    if together:
        behind = f"for step in range(1):\n    {store}\n    {read}"
    source = (
        f"{name}\n{ahead}\n{behind}\nreduced = {marker}\n"
        f"{_STORE.format('acc - reduced')}"
    )
    with pytest.raises(
        helion.exc.BackendUnsupported, match="read an element ahead of its store"
    ):
        split_lane_loop_reductions(
            [_create_lane_loop("lane", 8, list(ast.parse(source).body))],
            proven_disjoint_tensor_pairs={frozenset(("out", "counts"))},
            rename_groups={**_RENAMES, "alias_1": "alias"},
        )


@pytest.mark.parametrize(
    ("half", "more", "stored"),
    [
        # ``half`` asks for the lane: a fold or the last sweep would compute it.
        ("half = scale * lane", "reduced + half", "again"),
        ("half = scale * lane", "reduced", "again + half"),
        # It needs a collective of its own.
        (
            f"half = scale * {_COLLECTIVE.replace('lane + 1', '3')}",
            f"reduced + half + {_COLLECTIVE.replace('lane + 1', '3')}",
            "again",
        ),
        # It reads what the last sweep stores ahead of it.
        (f"{_COUNT}\nhalf = scale + counts.iterator.load()", "reduced", "again + half"),
        (f"{_COUNT}\nhalf = scale + counts[0]", "reduced", "again + half"),
        # ``half`` runs once, and what follows it for each lane: the fold would go on
        # from the lane before, and so would a lane that does not take the branch.
        ("half = scale * 0.5\nhalf = half + counts[0]", "reduced + half", "again"),
        (
            "half = scale * 0.5",
            "reduced\nif lane < 3:\n    half = row",
            "again + half",
        ),
        # The last sweep would write ``half`` once more, for the store or for the code
        # behind the loop.
        ("half = cutlass.Float32(7.0)\nhalf = scale * 0.5", "reduced", "again + half"),
        ("half = cutlass.Float32(7.0)\nhalf = scale * 0.5", "reduced", "again"),
        (
            "for step in range(2):\n    half = 7.0\nhalf = scale * 0.5",
            "reduced",
            "again",
        ),
        (f"half = 7.0\nhalf = scale * 0.5\n{_MORE_HALF}", "reduced", "again"),
    ],
    ids=[
        "fold",
        "last_sweep",
        "collective",
        "load",
        "element",
        "in_place",
        "branch",
        "two_writes",
        "left_behind",
        "written_by_a_loop_first",
        "written_by_a_loop_last",
    ],
)
def test_a_chain_that_would_take_a_wrong_value_is_refused(
    half: str, more: str, stored: str
) -> None:
    """The updates of ``scale`` run once, ahead of the first reduction of the chain, and
    ``half`` stands between them."""
    source = (
        f"row = cutlass.Float32(lane + 1)\n{_UPDATES.format(half)}\n"
        f"reduced = {_AGAIN.format('scale')}\nmore = {more}\n"
        f"again = {_AGAIN.format('more')}\n{_STORE.format(stored)}"
    )
    renames = dict.fromkeys(("scale", "scale_1", "scale_2"), "scale")
    for renamed in ({}, {"half": "half"}):
        loop = _create_lane_loop("lane", 8, list(ast.parse(source).body))
        with pytest.raises(
            helion.exc.BackendUnsupported, match="no proved complete per-lane restore"
        ):
            _lower(loop, renames | renamed)


@pytest.mark.parametrize(
    ("name", "load", "store", "placed"),
    [
        # ``alias`` may stand for any tensor, and ``pointer`` leads to ``counts``.
        ("alias = counts", "alias[lane]", "(counts.iterator + 0)", True),
        ("alias_1 = counts", "alias_1[lane]", "(counts.iterator + 0)", True),
        ("pointer = counts.iterator + 0", "counts[lane]", "pointer", True),
        ("pointer_1 = counts.iterator + 0", "counts[lane]", "pointer", True),
        # A store that may go to ``out`` has no place beside the last sweep.
        ("alias = counts", "counts[lane]", "(alias.iterator + 0)", False),
        (
            "alias = counts\npointer = alias.iterator + 0",
            "counts[lane]",
            "pointer",
            False,
        ),
        (
            "pointer_1 = counts.iterator + 0\nif flag:\n    pointer = counts.iterator + 1",
            "counts[lane]",
            "pointer_1",
            False,
        ),
    ],
)
def test_a_shared_store_keeps_its_place_behind_a_load(
    monkeypatch: pytest.MonkeyPatch, name: str, load: str, store: str, placed: bool
) -> None:
    """What is the same for every lane runs once, ahead of the last sweep or behind it."""
    arguments = dict.fromkeys(("counts", "out"), "cutlass.Float32")
    monkeypatch.setattr(split, "_argument_types", lambda: arguments)
    renames = {"alias_1": "alias", "pointer_1": "pointer"}
    source = (
        f"row = cutlass.Float32(lane + 1)\nreduced = {_AGAIN.format('row')}\n"
        f"{name}\nfound = {load}\n{store}.store(cutlass.Float32(7.0))\n"
        f"{_STORE.format('reduced - row + found')}"
    )
    loop = _create_lane_loop("lane", 8, list(ast.parse(source).body))
    if not placed:
        with pytest.raises(helion.exc.BackendUnsupported, match="is ordered between"):
            _lower(loop, renames)
        return
    out, counts = _Out(), _Out()
    tree = ast_rename(ast.parse(_lower(loop, renames)), renames)
    exec(ast.unparse(tree), {**_DEVICE, "out": out, "counts": counts})
    assert out == {lane: 35.0 - lane for lane in range(8)}
    assert counts == {0: 7.0}


@pytest.mark.parametrize(
    ("body", "stored", "total"),
    [
        # A load that is the same for every lane waits for the stores of all lanes.
        (
            (
                "pointer = counts.iterator + 0\n(counts.iterator + lane).store(row)\n"
                "(totals.iterator + 0).store(pointer.load())"
            ),
            "reduced - row",
            {0: 1.0},
        ),
        # Two loads need no order, and shared memory is no tensor of the kernel.
        (
            "pointer = counts.iterator + lane\nfound = pointer.load()\nfirst = counts[0]",
            "reduced - row + found + first",
            {},
        ),
        (
            (
                "first = counts[0]\n(buffer + lane).store(row)\n"
                "(buffer + 8).store(first)\nfound = (buffer + lane).load()"
            ),
            "reduced - found",
            {},
        ),
    ],
)
def test_a_pointer_in_a_name_leads_to_its_tensor(
    monkeypatch: pytest.MonkeyPatch, body: str, stored: str, total: dict[int, float]
) -> None:
    names = ("counts", "out", "totals")
    monkeypatch.setattr(
        split, "_argument_types", lambda: dict.fromkeys(names, "cutlass.Float32")
    )
    source = (
        f"row = cutlass.Float32(lane + 1)\nreduced = {_AGAIN.format('row')}\n"
        f"{body}\n{_STORE.format(stored)}"
    )
    loop = _create_lane_loop("lane", 8, list(ast.parse(source).body))
    tensors = {name: _Out() for name in (*names, "buffer")}
    exec(_lower(loop), {**_DEVICE, **tensors})
    assert tensors["out"] == {lane: 35.0 - lane for lane in range(8)}
    assert tensors["totals"] == total


@pytest.mark.parametrize(
    ("half", "stored"),
    [
        ("other = half + 1.0\nhalf = scale * 0.5", 3.0),
        ("half = 7.0\nhalf = scale * 0.5\nother = half + 1.0\nhalf = 42.0", 193.0),
    ],
)
def test_a_value_does_not_move_ahead_of_another_of_its_name(
    half: str, stored: float
) -> None:
    """``half`` stands between two updates of ``scale``, of which the second adds nothing.
    Only the code behind the loop reads ``other``."""
    first, second = _UPDATES.split("\n{}\n")
    second = second.replace("cutlass.Float32(3)", "cutlass.Float32(0)")
    source = (
        f"{first}\n{half}\n{second}\n"
        f"reduced = {_AGAIN.format('scale')}\nagain = {_AGAIN.format('reduced')}\n"
        f"{_STORE.format('again')}"
    )
    ahead, behind = ast.parse("half = 2.0\n(out.iterator + 8).store(other)").body
    loop = _create_lane_loop("lane", 8, list(ast.parse(source).body))
    renames = dict.fromkeys(("scale", "scale_1", "scale_2"), "scale")
    lowered = split_lane_loop_reductions([ahead, loop, behind], rename_groups=renames)
    out = _Out()
    tree = ast_rename(ast.Module(body=lowered, type_ignores=[]), renames)
    exec(ast.unparse(tree), {**_DEVICE, "out": out})
    assert out == {**dict.fromkeys(range(8), 64 * 384.0), 8: stored}


@pytest.mark.parametrize(
    ("body", "sweeps", "kept"),
    [
        # A sweep leaves the value of its last lane, unless all lanes share it.
        ("x = lane\nstore(x)", [([0, 1], True)], True),
        ("x = lane\nstore(x)", [([0], True), ([1], True)], False),
        ("x = 1\nstore(x)", [([0], True), ([1], True)], True),
        # An update that runs again goes on from the lane before.
        ("x = 1\nx = x + 1\nstore(x)", [([0, 1], False), ([2], True)], True),
        ("x = 1\nx = x + 1\nstore(x)", [([0], False), ([1, 2], True)], False),
        # ``y`` would take the second ``x``, which matters where it is stored.
        ("x = 1\ny = x\nx = 2\nstore(x)", [([0, 2], False), ([1, 3], True)], True),
        ("x = 1\ny = x\nx = 2\nstore(y)", [([0, 2], False), ([1, 3], True)], False),
        # A reduction writes its result once every lane has added its input.
        ("x = 1\nx = reduce(x)", [([0], False), ([1], True), ([1], False)], True),
        # A branch may leave ``x`` as it was, and ``y`` does not depend on it.
        ("x = 1\nif lane:\n    x, y = 2, 3\nstore(y)", [([1, 2], True)], True),
        ("x = 1\nif lane:\n    x, y = 2, 3\nstore(x)", [([1, 2], True)], False),
        # The code behind the loop may read what is assigned twice, or renamed.
        ("x = 1\nx = 2", [([1], False), ([0], False)], False),
        ("for x in ():\n    pass\nx = 2", [([1], False), ([0], False)], False),
        ("x = 2\nfor x in ():\n    pass", [([1], False), ([0], False)], False),
        # Loops may share a variable.
        ("for x in a:\n    pass\nfor x in b:\n    pass", [([1, 0], False)], True),
        ("x = 1\ny = x\nx = 2", [([0, 2], False), ([1], False)], True),
        ("x = 1\nrenamed = x\nx = 2", [([0, 2], False), ([1], False)], False),
    ],
)
def test_sweeps_keep_the_values(
    body: str, sweeps: list[tuple[list[int], bool]], kept: bool
) -> None:
    source = body.replace("store(", "(out.iterator + lane).store(")
    stmts = [*ast.parse(source).body]
    assert kept == split._sweeps_keep_the_values(
        stmts,
        [([stmts[place] for place in places], lanes) for places, lanes in sweeps],
        reductions=[i for i, stmt in enumerate(stmts) if "reduce" in ast.unparse(stmt)],
        is_lane_varying=lambda stmt: "lane" in ast.unparse(stmt),
        rename_groups={"renamed": "renamed"},
    )


def test_a_slot_has_the_type_of_the_tensor_behind_a_name(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(split, "_argument_types", lambda: {"counts": "cutlass.Int64"})
    marker = _lane_reduce_marker_expr(
        "both", "sum", "cutlass.Float32(0)", 1, owner_lane="lane"
    )
    source = (
        "alias = counts\nfound = alias[lane]\n(alias.iterator + lane).store(found + 1)\n"
        f"{_SUM}\nboth = acc + cutlass.Float32(found)\nreduced = {marker}\n"
        f"{_STORE.format('reduced - both')}"
    )
    code = _lower(_create_lane_loop("lane", 8, list(ast.parse(source).body)))
    assert sorted(_slots(code)) == [("acc", "Float32"), ("found", "Int64")]


@pytest.mark.parametrize(
    ("fn", "kept"),
    [
        (scaled_first_half, ["first", "second"]),
        (running_product, ["product", "product"]),
        (whole_products, ["product"]),
    ],
)
def test_a_slot_has_the_type_of_the_product(fn: Callable, kept: list[str]) -> None:
    """Products of bf16 matrices are fp32: from a zero, from a sum that goes on and
    from a loaded value, and also where int64 adds them up as integers."""
    kernel = helion.kernel(
        fn, backend="cute", static_shapes=True, autotune_effort="none"
    )
    args = [
        torch.empty(shape, dtype=torch.bfloat16) for shape in ((64, 256), (256, 32))
    ]
    if fn is whole_products:
        args.append(torch.empty(64, 32))
    loops = len(kernel.bind(tuple(args)).config_spec.block_sizes)
    code = kernel.bind(tuple(args)).to_code(helion.Config(block_sizes=[16] * loops))
    assert sorted(_slots(code)) == [(name, "Float32") for name in kept]


def _b200_mma_support() -> SimpleNamespace:
    """A B200's atoms: the suite's default record has no tf32 one, and with
    it an fp32 product on static tiles is planned for tcgen05 and lowered by
    the universal MMA, as on the device."""
    support = default_cute_mma_support()
    support.tcgen05_tf32 = True
    return support


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _product_minus_its_row_sums(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    m, k = x.size()
    _, n = y.size()
    out = torch.empty([m, n], dtype=torch.float32, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], y[tile_k, tile_n])
        out[tile_m, tile_n] = acc.sum(1, keepdim=True) - acc
    return out


@pytest.mark.cpu_render(
    mma_support=_b200_mma_support(),
    fake_device_sm_count=148,
    reduction_smem_budget_bytes=232448,
)
def test_a_reduced_mma_product_is_refused_by_name() -> None:
    """The kernel of the report: with the default thread plan eight columns
    share a thread, the product is a universal MMA and the row sums reduce
    over those lanes.  The DSL raised ``ValueError: unsupported data type``
    at ``_lane_stash_0_acc_frag[lane_1] = acc_frag`` on a B200."""
    x = torch.randn([64, 64], dtype=torch.float32)
    y = torch.randn([64, 64], dtype=torch.float32)
    bound = _product_minus_its_row_sums.bind((x, y))
    with pytest.raises(
        helion.exc.BackendUnsupported,
        match="would keep 'acc_frag' for every lane: 'acc_frag' is the "
        "accumulator fragment of a matrix product",
    ):
        bound.to_code(helion.Config(block_sizes=[64, 64, 32]))
    # What the message advises: one thread per column, so that no lane loop
    # walks the reduced dimension.  The product is then a dot over K lanes.
    code = bound.to_code(
        helion.Config(block_sizes=[64, 64, 32], num_threads=[16, 64, 0])
    )
    assert re.search(r"_lane_stash_\d", code) is None
    assert "block=(16, 64, 1)" in code


@pytest.mark.cpu_render(
    mma_support=_b200_mma_support(),
    fake_device_sm_count=148,
    reduction_smem_budget_bytes=232448,
)
def test_a_product_in_shared_memory_is_read_back_once() -> None:
    """A universal MMA's product, and behind it a scalar one that ends the region.
    Every later sweep allocated a buffer of its own and read the product there."""
    kernel = helion.kernel(
        two_products_and_row_sums,
        backend="cute",
        static_shapes=True,
        autotune_effort="none",
    )
    x, y, z = (torch.randn([64, 64], dtype=torch.float32) for _ in range(3))
    code = kernel.bind((x, y, z)).to_code(
        helion.Config(block_sizes=[64, 64, 32, 32], num_threads=[0, 0, 0, 2])
    )
    assert "cute.gemm(" in code
    assert code.count("smem_c = cute.arch.alloc_smem(") == 1
    for name in ("acc", "more"):
        assert (
            len(re.findall(rf"_lane_stash_\d+_{name}\[lane_1\] = {name}\n", code)) == 1
        )
        # The fold of the row sums reads both, and the store the product again.
        assert (
            len(re.findall(rf" {name} = _lane_stash_\d+_{name}\[lane_1\]\n", code)) == 2
        )
