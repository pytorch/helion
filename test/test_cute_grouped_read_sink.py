"""The output of a grouped schedule of a matrix that the groups share must be
none of the kernel's reads (CPU codegen).

A kernel whose reach is proven is a grouped kernel only with the proof of a
fresh output. One whose reach is not proven keeps the plan it had, and what
is known against its output is asked once, by one judgment
(``cute_mma._grouped_sink_can_be_read``), and kept in the kernel's proof:
each lowering that runs a grouped schedule by the proof refuses the config it
compiles. The judgment asks the storages that the output can have, and has
one answer for host code that points a tensor at another storage, whichever
tensor: such a kernel does not know which storage its tensors have at a
launch. It has the same answer for host code that calls a Python function
once it holds a selection of tensors: such a call can change a storage and
put it back, unseen. The tables below bind every kind of output, every kind
of such host code and the calls, against every such lowering.

What no bind knows is asked at the launch: a grouped schedule into an output
that is not proved fresh carries the launcher's alias guard over the tensors
that the kernel loads and the output. A launch that hands the kernel an
output overlapping one of them is refused, and so is one that lays a tensor
out otherwise than the kernel addresses it: in elements of another type or by
another size than the trace's, or by another stride where the schedule
compiled the strides. What a TensorMap of the launch's layout addresses, of
the dense row union's two operands and of an output that it stores through
one, is no fact of the guard: the rule of the static TensorMaps asks it of
every launch, also into an output that is proved fresh, where the row union
has no plan of the guard.
"""

from __future__ import annotations

import ast
import contextlib
import dataclasses
import functools
from itertools import starmap
import re
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest
import torch
from torch._inductor.codecache import PyCodeCache
from torch.overrides import TorchFunctionMode

from test._cute_grouped_gemm_split_sizes import _selected_config

import helion
from helion._compiler.cute import cute_mma
from helion._compiler.cute import cute_warp_mma_gemm as family
from helion._compiler.cute.grouped_row_union import CONFIG_KEY as ROW_UNION_KEY
from helion._compiler.cute.grouped_row_union import PAIRED_CLC_SCHEDULE
from helion._compiler.cute.grouped_row_union import SCHEDULE_KEY
from helion._compiler.cute.grouped_row_union import TRANSPOSED_SCHEDULE
from helion._testing.cute_codegen import load_generated_module
from helion._testing.cute_codegen import tcgen05_mma_support
from helion._testing.cute_dense_tcgen05 import wrapper_plans
from helion._testing.cute_launcher import MARSHALLED_STEPS
from helion._testing.cute_launcher import marshalled_launch
from helion._testing.cute_launcher import mock_cute_launcher_runtime
from helion.exc import BackendUnsupported
from helion.exc import InvalidConfig
import helion.language as hl
from helion.runtime.cute import launcher
from helion.runtime.cute.arg_signature import TensorArgFact
from helion.runtime.cute.host_wrappers.mma_dag import MmaDagAliasGuard
from helion.runtime.cute.host_wrappers.mma_dag import mma_dag_alias_guard
from helion.runtime.cute.launch_descriptor import CuteLaunchDescriptor

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path
    from typing import Any

    from helion.runtime.kernel import BoundKernel

# The B200 model with tcgen05 MMA support, CUDA hidden and native compilation
# forbidden.
pytestmark = [
    pytest.mark.cpu_only,
    pytest.mark.cpu_render(mma_support=tcgen05_mma_support(), matmul_num_sm=148),
]

# A matrix that the groups share, in the masked form that the segmented
# normalization gives the jagged example (clipped group starts and extents).
# Written by hand it takes any output, where the example's own spelling asks
# for an allocation, and every grouped lowering takes it: the worklists, the
# dense row union and the register-MMA row union.
_SOURCE = """import functools

import torch
import helion.language as hl


def _clipped(
    a: torch.Tensor, b: torch.Tensor, offsets: torch.Tensor, select: int
) -> torch.Tensor:
    m, k = a.shape
    k2, n = b.shape
    assert k == k2
    OUTPUT
    for group_tile, row, column in hl.tile(
        [offsets.size(0) - 1, a.size(0), b.size(1)], block_size=[1, None, None]
    ):
        group = group_tile.index.sum()
        start = offsets[group]
        count = offsets[group + 1] - start
        clipped_start = torch.clamp_min(start, 0)
        clipped_count = torch.clamp_min(
            torch.clamp_min(count, 0) + torch.clamp_max(start, 0), 0
        )
        row_index = clipped_start + row.index
        valid = row.index < clipped_count
        acc = hl.zeros([row, column], dtype=torch.float32)
        for reduction in hl.tile(k):
            x = hl.load(LHS, [row_index, reduction], extra_mask=valid[:, None])
            y = b[reduction, column]
            acc = torch.addmm(acc, x, y)
        hl.store(out, [row_index, column], acc.to(out.dtype), extra_mask=valid[:, None])
    return out
"""
_ALLOCATION = "torch.zeros((m, n), dtype=a.dtype, device=a.device)"


def _within_the_key(source: str, given: bool) -> str:
    """``source`` written in what a bind's key holds
    (``host_values.unheld_host_value``): no argument but tensors. With
    ``given`` the output is one more argument, the caller's tensor, and the
    host code binds none."""
    old, new = "offsets: torch.Tensor, select: int\n", "offsets: torch.Tensor\n"
    assert source.count(old) == 1, old
    source = source.replace(old, new)
    if given:
        for old, new in (
            ("offsets: torch.Tensor\n", "offsets: torch.Tensor, out: torch.Tensor\n"),
            ("    OUTPUT\n", ""),
        ):
            assert source.count(old) == 1, old
            source = source.replace(old, new)
    return source


def _selection(first: str, second: str) -> str:
    return f"if select > 0:\n        out = {first}\n    else:\n        out = {second}\n"


# Two tensors computed on the host, of which the kernel loads a selection.
_LOADED_SELECTION = (
    "twice = a * 2\n    thrice = a * 3\n"
    "    if select > 0:\n        lhs = twice\n    else:\n        lhs = thrice\n    "
)
# Two allocations of the kernel's own.
_TWO = f"first = {_ALLOCATION}\n    second = {_ALLOCATION}\n    "


# The outputs: the host statements that bind ``out``, and the tensor that the
# kernel loads its packed rows from.
_SINKS = {
    # an allocation of the kernel's own
    "own": (f"out = {_ALLOCATION}\n", "a"),
    # one of two allocations of the kernel's own
    "either": (_selection(_ALLOCATION, _ALLOCATION), "a"),
    # a selection that can return the packed input
    "input": (_selection(_ALLOCATION, "a"), "a"),
    # a selection that can return a tensor computed on the host, which the
    # kernel loads
    "loaded": ("lhs = a * 2\n    " + _selection(_ALLOCATION, "lhs"), "lhs"),
    # a selection that can return one of two tensors computed on the host, of
    # which the kernel loads a selection: where the kernel loads the first it
    # writes an allocation, and where it loads the second it writes the first
    "chosen": (
        _LOADED_SELECTION + _selection(_ALLOCATION, "twice"),
        "lhs",
    ),
    # the same kernel writing, where it loads the second, the second
    "written": (
        _LOADED_SELECTION + _selection(_ALLOCATION, "thrice"),
        "lhs",
    ),
}

# Host code that points a tensor at another storage (``Tensor.set_``): the
# statements that bind ``out``. The kernel loads its packed rows from ``a``.
_CHANGES = {
    # one of two allocations, the second pointed at the packed input after
    # the selection
    "set": _TWO + _selection("first", "second") + "    second.set_(a)\n",
    # the second pointed at a third allocation: no launch gives the output
    # the storage of a read
    "reset": (
        _TWO
        + f"third = {_ALLOCATION}\n    "
        + _selection("first", "second")
        + "    second.set_(third)\n"
    ),
    # a selection that can return the packed input, viewed before ``set_``
    # points that input's alias at the allocation: the view keeps the storage
    # that the alias had when it was selected
    "moved": (
        f"first = {_ALLOCATION}\n    alias = a[:m]\n    "
        + _selection("first", "alias")
        + "    out = out[:m]\n    alias.set_(first)\n"
    ),
    # the selection itself pointed at the packed input, and the result stored
    # into the first allocation: where the selection is the first, the first
    # has the input's storage
    "selected": (
        _TWO + "if select > 0:\n        selected = first\n    else:\n"
        "        selected = second\n    selected.set_(a)\n    out = first\n"
    ),
    # a view of the selection, then the second pointed at the packed input:
    # the view keeps an allocation's storage, and no launch gives it the
    # storage of a read
    "viewed": (
        _TWO + _selection("first", "second") + "    out = out[:m]\n    second.set_(a)\n"
    ),
    # the second pointed at the packed input, a view of the selection, then
    # the second pointed at a third allocation: the view keeps the input's
    # storage, which the second has neither when it is selected nor at the
    # end
    "passed": (
        _TWO
        + f"third = {_ALLOCATION}\n    "
        + _selection("first", "second")
        + "    second.set_(a)\n    out = out[:m]\n    second.set_(third)\n"
    ),
    # no selection: an alias of the packed input, pointed at an allocation on
    # one branch. The trace runs the branch, a launch may not
    "branch": (
        f"first = {_ALLOCATION}\n    out = a[:m]\n"
        "    if select > 0:\n        out.set_(first)\n"
    ),
    # the same by a call that is not given the tensor: a callable holds it
    "held": (
        f"first = {_ALLOCATION}\n    out = a[:m]\n"
        "    if select > 0:\n"
        "        functools.partial(torch.Tensor.set_, out)(first)\n"
    ),
    # a selection of two layouts (the trace holds it as a tensor of its own),
    # pointed at the packed input by such a call, and the result stored into
    # the first allocation
    "layouts": (
        f"first = {_ALLOCATION}\n"
        "    second = torch.zeros((n, m), dtype=a.dtype, device=a.device).t()\n"
        "    if select > 0:\n        selected = first\n    else:\n"
        "        selected = second\n"
        "    functools.partial(torch.Tensor.set_, selected)(a)\n"
        "    out = first\n"
    ),
    # an output of the kernel's own beside two other allocations, one pointed
    # at the other: the kernel reads and writes neither
    "bystander": (
        f"out = {_ALLOCATION}\n    other = {_ALLOCATION}\n"
        f"    third = {_ALLOCATION}\n    other.set_(third)\n"
    ),
    # a tensor that a native call makes from one whose layout a branch changed
    # in place (the trace holds it as a tensor of its own, and the host code
    # selects nothing), pointed at the packed input by a callable that holds
    # it: the kernel reads and writes neither
    "relaid": (
        f"out = {_ALLOCATION}\n"
        "    other = torch.zeros((n, n), dtype=a.dtype, device=a.device)\n"
        "    if select > 0:\n        other.t_()\n"
        "    same = torch.as_strided(other, (n, n), (n, 1))\n"
        "    functools.partial(torch.Tensor.set_, same)(a)\n"
    ),
}

# Python functions of the host code: the trace runs each as one opaque call
# and compares the storages of the host code's tensors at the call's two
# ends.
_HELPERS = """

import operator


def _take_view(selected, second, a):
    saved = second.detach()
    second.set_(a)
    out = selected[:]
    second.set_(saved)
    return out


def _set_then_index(tensor, source, select):
    tensor.set_(source)
    return operator.index(select)


def _same(tensor):
    return tensor


_ARMED = []


def _point_once_armed(tensor, source):
    if _ARMED:
        tensor.set_(source)
"""

# Host code that calls such a function: the statements that bind ``out``,
# and those that follow the device loop. The kernel loads its packed rows
# from ``a``.
_CALLS = {
    # a view of a selection, taken by a function that points the second
    # allocation at the packed input before it and back after it: at the
    # call's two ends every tensor has the storage it had, and where the
    # launch selects the second the view has the input's storage
    "restored": (
        _TWO + "if select > 0:\n        selected = first\n    else:\n"
        "        selected = second\n    out = _take_view(selected, second, a)\n",
        "",
    ),
    # after a selection, a function that changes nothing
    "called": (_TWO + _selection("first", "second") + "    _same(a)\n", ""),
    # the same after a selection that stands inside a branch of the host code
    "nested": (
        _TWO + "out = first\n    if select > 1:\n        if select > 2:\n"
        "            out = first\n        else:\n            out = second\n"
        "    _same(a)\n",
        "",
    ),
    # the same after an allocation that a loop of the host code makes on each
    # of its iterations: the trace merges the allocation of the body's two
    # visits, and a launch has one tensor an iteration
    "looped": (
        f"for _ in range(2):\n        out = {_ALLOCATION}\n        _same(a)\n",
        "",
    ),
    # the same call before the selection: what it returns and what it leaves
    # are the tensors of every launch
    "first": (_TWO + "_same(a)\n    " + _selection("first", "second"), ""),
    # no selection, and the call after the device loop, which merges values
    # of its own (a tile's index with itself, on the second visit of its
    # body): no tensor of the host code is one of several
    "after": (f"out = {_ALLOCATION}\n", "    _same(a)\n"),
    # an owner of a selection pointed at the packed input by a call that
    # then asks for a number of the trace: the call is run again with the
    # number's value, and its second run starts from the changed storage
    "retried": (
        _TWO
        + _selection("first", "second")
        + "    functools.partial(_set_then_index, second, a)(select)\n",
        "",
    ),
    # the same call and no selection: an alias of the packed input pointed
    # at an allocation, on one branch
    "rerun": (
        (
            f"first = {_ALLOCATION}\n    out = a[:m]\n"
            "    if select > 0:\n"
            "        functools.partial(_set_then_index, out, first)(select)\n"
        ),
        "",
    ),
    # no selection, and a function that points the output at the packed
    # input once a state of its own is set, which no trace of the bind sees
    # and the launch's guard refuses (``_LAUNCHES``)
    "later": (f"out = {_ALLOCATION}\n    _point_once_armed(out, a)\n", ""),
}

# The binds: without static shapes no span is proven under 32-bit row
# indices, and with static shapes none of this kernel's is either: its host
# code takes a number of the caller's, asserts and subtracts, none of which
# is of the constructs that a bind's key holds (``_HELD`` has the kernel
# written within them); 64-bit row indices reach every element. Each bind
# names its index type and takes none from the environment
# (``HELION_INDEX_DTYPE``).
_BINDS = {
    "dynamic": {"static_shapes": False, "index_dtype": torch.int32},
    "static": {"static_shapes": True, "index_dtype": torch.int32},
    "wide": {"static_shapes": True, "index_dtype": torch.int64},
}

# What a config comes to: it compiles, with the launcher's alias guard over
# its output or without, it is no config of the bind (its family or its knob
# is not admitted), or the lowering refuses it: for an output that can have
# the storage of a read, in a kernel whose host code points a tensor at
# another storage or, ahead of both, for another reason.
_OK = "compiles"
_GUARDED = "compiles, and its launch refuses an output that overlaps a read"
_NOT = "not offered"
_READ = "this output can have the storage of a tensor that the kernel is given"
_CHANGED = "the host code points a tensor at another storage"
_PROOF = "rank3 grouped semantic proof failed"
_TMA = "rank3 RHS TMA pipeline was disabled"
_BF16 = "dense row-union requires the proved full-tile BF16 pipeline"
# (where the output is not proved apart from the layout, the worklist's
# rewrite takes no cast of a 32-bit layout to 64-bit row indices, and the
# dense row union then finds no tcgen05 plan: KNOWN_GAPS.md,
# grouped-worklist-refused-by-its-layout-type)
_LAYOUT = "segment scalar scaffold replacement failed"
_NO_PLAN = "requires the tcgen05 matmul plan"
_REFUSALS = (_READ, _CHANGED, _PROOF, _TMA, _BF16, _LAYOUT, _NO_PLAN)

# The grouped families that a bind has seeds of.
_BOTH = ("worklist", "warp")

# (output, bind) -> whether the reach is proven, whether the kernel has the
# grouped plan, the grouped families it has seeds of, and what its default,
# the N,M worklist, the dense row union and the register-MMA row union come
# to.
_TABLE = {
    # Nothing is known against an allocation of the kernel's own, or one of
    # two: every schedule compiles, with static shapes the promoted worklist
    # for a default. (Under 64-bit row indices a worklist reads the 32-bit
    # layout only where it stores into an allocation that is proved apart
    # from the layout. One of two allocations is not: that bind keeps the
    # seeds and the promoted default that it had, and each is refused where
    # it is compiled, the dense row union with them.)
    ("own", "dynamic"): (False, True, _BOTH, _OK, _OK, _OK, _OK),
    ("own", "static"): (False, True, _BOTH, _OK, _OK, _OK, _OK),
    ("own", "wide"): (True, True, _BOTH, _OK, _OK, _OK, _OK),
    ("either", "dynamic"): (False, True, _BOTH, _OK, _OK, _OK, _OK),
    ("either", "static"): (False, True, _BOTH, _OK, _OK, _OK, _OK),
    ("either", "wide"): (True, True, _BOTH, _LAYOUT, _LAYOUT, _NO_PLAN, _OK),
    # An output that can be a read. Where the reach is not proven the kernel
    # keeps its plan and its seeds, and each schedule is refused where it is
    # compiled (the tcgen05 pipeline refuses an operand that the host code
    # computes ahead of that). The default is none of the schedules and
    # compiles, with static shapes too: a bind whose grouped schedules are
    # all refused gets no promoted worklist. Where the reach is proven
    # the kernel has no proof of a fresh output and no grouped plan. The
    # judgment asks storages and not which branch gives which: the kernel
    # that writes an allocation where it loads the first tensor, and the
    # first where it loads the second, is refused as the one that writes the
    # tensor it loads.
    ("input", "dynamic"): (False, True, _BOTH, _OK, _READ, _READ, _READ),
    ("input", "static"): (False, True, _BOTH, _OK, _READ, _READ, _READ),
    ("input", "wide"): (True, False, (), _OK, _PROOF, _NOT, _NOT),
    ("loaded", "dynamic"): (False, True, _BOTH, _OK, _TMA, _BF16, _READ),
    ("loaded", "static"): (False, True, _BOTH, _OK, _TMA, _BF16, _READ),
    ("loaded", "wide"): (True, False, (), _OK, _PROOF, _NOT, _NOT),
    ("chosen", "dynamic"): (False, True, _BOTH, _OK, _TMA, _BF16, _READ),
    ("chosen", "static"): (False, True, _BOTH, _OK, _TMA, _BF16, _READ),
    ("chosen", "wide"): (True, False, (), _OK, _PROOF, _NOT, _NOT),
    ("written", "dynamic"): (False, True, _BOTH, _OK, _TMA, _BF16, _READ),
    ("written", "static"): (False, True, _BOTH, _OK, _TMA, _BF16, _READ),
    ("written", "wide"): (True, False, (), _OK, _PROOF, _NOT, _NOT),
}
# A view of an output reads as the output does, with one exception: the
# proof of a fresh output does not follow a view of a selection, so where the
# reach is proven a view of one of two allocations has no grouped plan, and
# where it is not, each grouped schedule of it is guarded at the launch, the
# promoted default of a kernel with static shapes among them.
_VIEWS = {
    ("either", "dynamic"): (False, True, _BOTH, _OK, _GUARDED, _GUARDED, _GUARDED),
    ("either", "static"): (False, True, _BOTH, _GUARDED, _GUARDED, _GUARDED, _GUARDED),
    ("either", "wide"): (True, False, (), _OK, _PROOF, _NOT, _NOT),
}

# What host code that points a tensor at another storage comes to. With
# static shapes under 32-bit row indices the reach is not proven, the kernel
# keeps the plan and its seeds, and every grouped schedule is refused. Its
# default is none of them and compiles, as without static shapes: no
# worklist is promoted for a bind that refuses each. The kernel is a tcgen05 kernel,
# with the seeds of the two families, by the layouts that ``set_`` leaves it,
# and each schedule that it is offered is refused. Under 64-bit row indices
# the reach is proven and the judgment is not asked: the kernel is a grouped
# kernel by the proof of a fresh output, which no tensor has that ``set_``
# touched.
_SEEDED = (False, True, _BOTH, _OK, _CHANGED, _CHANGED, _CHANGED)
# (static shapes: no worklist is promoted where each would be refused)
_REFUSED = _SEEDED
_UNSEEDED = (False, True, (), _OK, _NOT, _NOT, _NOT)
_UNFRESH = (True, False, (), _OK, _PROOF, _NOT, _NOT)

# (host code, bind) -> the same columns. The refusal is the same where a
# launch can give the output the storage of the packed input (by the tensor
# that a selection returns, by the storage that a view keeps, by a branch
# that the launch does not run) and where none can (the second allocation
# pointed at a third, the view taken before ``set_``, the two allocations
# beside the output).
_CHANGED_TABLE = {
    ("set", "dynamic"): _UNSEEDED,
    ("set", "static"): _REFUSED,
    ("set", "wide"): _UNFRESH,
    ("reset", "dynamic"): _SEEDED,
    ("reset", "static"): _REFUSED,
    ("reset", "wide"): _UNFRESH,
    ("moved", "dynamic"): _SEEDED,
    ("moved", "static"): _REFUSED,
    ("moved", "wide"): _UNFRESH,
    ("selected", "dynamic"): _UNSEEDED,
    ("selected", "static"): _REFUSED,
    ("selected", "wide"): _UNFRESH,
    ("viewed", "dynamic"): _SEEDED,
    ("viewed", "static"): _REFUSED,
    ("viewed", "wide"): _UNFRESH,
    ("passed", "dynamic"): _UNSEEDED,
    ("passed", "static"): _REFUSED,
    ("passed", "wide"): _UNFRESH,
    ("branch", "dynamic"): _UNSEEDED,
    ("branch", "static"): _REFUSED,
    ("branch", "wide"): _UNFRESH,
    ("held", "dynamic"): _SEEDED,
    ("held", "static"): _REFUSED,
    ("held", "wide"): _UNFRESH,
    ("layouts", "dynamic"): _SEEDED,
    ("layouts", "static"): _REFUSED,
    ("layouts", "wide"): _UNFRESH,
    # (the untouched output is proved fresh, as an allocation of the kernel's
    # own is)
    ("bystander", "dynamic"): _SEEDED,
    ("bystander", "static"): _REFUSED,
    ("bystander", "wide"): (True, True, _BOTH, _OK, _OK, _OK, _OK),
    ("relaid", "dynamic"): _SEEDED,
    ("relaid", "static"): _REFUSED,
    ("relaid", "wide"): _UNFRESH,
}

# What a call of a Python function comes to, and whether it sets the answer
# for a storage change. Made once the host code holds a selection, the call
# reads as a storage change does, whatever the function does and wherever
# the selection stands (in a branch of the host code; the allocations of a
# host loop's iterations). So does a call whose first run changed a storage,
# with a selection or without. Made before the selection, or with none, the
# call sets nothing: the kernel keeps its plan and every schedule compiles,
# also after the device loop and for the function that changes a storage at
# a later launch only. No tensor that the host code held at such a call has
# the proof of a fresh output: each grouped schedule is guarded at the
# launch, the promoted default of a kernel with static shapes among them,
# and under 64-bit row indices, where the reach is proven and the judgment
# is not asked, the kernel has no grouped plan.
_KEPT = {
    "dynamic": (False, True, _BOTH, _OK, _GUARDED, _GUARDED, _GUARDED),
    "static": (False, True, _BOTH, _GUARDED, _GUARDED, _GUARDED, _GUARDED),
}
_CALLS_TABLE = {
    ("restored", "dynamic"): (True, _SEEDED),
    ("restored", "static"): (True, _REFUSED),
    ("restored", "wide"): (True, _UNFRESH),
    ("called", "dynamic"): (True, _SEEDED),
    ("called", "static"): (True, _REFUSED),
    ("called", "wide"): (True, _UNFRESH),
    ("nested", "dynamic"): (True, _SEEDED),
    ("nested", "static"): (True, _REFUSED),
    ("nested", "wide"): (True, _UNFRESH),
    ("looped", "dynamic"): (True, _SEEDED),
    ("looped", "static"): (True, _REFUSED),
    ("looped", "wide"): (True, _UNFRESH),
    ("first", "dynamic"): (False, _KEPT["dynamic"]),
    ("first", "static"): (False, _KEPT["static"]),
    ("first", "wide"): (False, _UNFRESH),
    ("after", "dynamic"): (False, _KEPT["dynamic"]),
    ("after", "static"): (False, _KEPT["static"]),
    ("after", "wide"): (False, _UNFRESH),
    ("retried", "dynamic"): (True, _SEEDED),
    ("retried", "static"): (True, _REFUSED),
    ("retried", "wide"): (True, _UNFRESH),
    ("rerun", "dynamic"): (True, _SEEDED),
    ("rerun", "static"): (True, _REFUSED),
    ("rerun", "wide"): (True, _UNFRESH),
    ("later", "dynamic"): (False, _KEPT["dynamic"]),
    ("later", "static"): (False, _KEPT["static"]),
    ("later", "wide"): (False, _UNFRESH),
}


def _bound(
    statements: str | None,
    lhs: str,
    bind: str,
    helpers: str = "",
    after: str = "",
    *,
    within_the_key: bool = False,
    offsets: torch.Tensor | None = None,
) -> BoundKernel:
    """The kernel with ``statements`` binding its output and ``after``
    following its device loop, in a module that also holds ``helpers``.
    ``within_the_key`` binds the kernel in the form that a bind's key holds
    (``_within_the_key``); without ``statements`` its output is the caller's
    tensor, one more argument. ``offsets`` are bound in place of the four
    groups' contiguous ones."""
    source = _SOURCE
    if within_the_key:
        source = _within_the_key(source, given=statements is None)
    kernel = PyCodeCache.load(
        source.replace("OUTPUT\n", statements or "")
        .replace("LHS", lhs)
        .replace("    return out\n", after + "    return out\n")
        + helpers
    )._clipped
    rows = 640 if bind == "dynamic" else 256
    return helion.kernel(
        kernel,
        backend="cute",
        autotune_effort="none",
        cute_segmented_matmul_tiling=True,
        ignore_warnings=[helion.exc.TensorOperationInWrapper],
        **_BINDS[bind],
    ).bind(
        (
            torch.empty((rows, 128), dtype=torch.bfloat16),
            torch.empty((128, 128), dtype=torch.bfloat16),
            torch.arange(5, dtype=torch.int32) * (rows // 4)
            if offsets is None
            else offsets,
            *(
                [1]
                if not within_the_key
                else [torch.empty((rows, 128), dtype=torch.bfloat16)]
                if statements is None
                else []
            ),
        )
    )


def _stored(bound: BoundKernel) -> torch.Tensor:
    """The tensor that the kernel stores to."""
    assert bound.host_function is not None
    (output,) = (
        node.args[0].meta["val"]
        for graph in bound.host_function.device_ir.graphs
        for node in graph.graph.nodes
        if node.op == "call_function" and node.target is hl.store
    )
    return output


def _outcome(
    bound: BoundKernel,
    config: helion.Config,
    schedule: str | None,
    source: str | None = None,
) -> str:
    """What ``config`` comes to on ``bound``, in the table's words. A config
    that compiles runs the grouped schedule named (by its wrapper plans and,
    for the dense row union, the knob it keeps), or none where none is
    named. Its launch refuses an overlap where the guard's plan stores a
    tensor (the dense row union's plan into a fresh output stores none).
    ``source`` is the config's generated source where the module holds it
    already."""
    try:
        with bound.env:
            normalized = bound.config_spec.normalized_config(config)
    except InvalidConfig:
        return _NOT
    if source is None:
        try:
            source = bound.to_code(normalized)
        except BackendUnsupported as refusal:
            text = str(refusal)
            return next((word for word in _REFUSALS if word in text), text)
    plans = [
        plan
        for statement in ast.parse(source).body
        if isinstance(statement, ast.Assign)
        and isinstance(statement.targets[0], ast.Attribute)
        and statement.targets[0].attr == "_helion_cute_wrapper_plans"
        for plan in ast.literal_eval(statement.value)
    ]
    kinds = [plan["kind"] for plan in plans]
    runs = {
        "worklist": "tcgen05_grouped_static_persistent" in kinds,
        "union": bool(normalized.get(ROW_UNION_KEY)) and "tcgen05_ab_tma" in kinds,
        "warp": "helion_warp_mma_gemm" in kinds,
    }
    assert [name for name, ran in runs.items() if ran] == [schedule] * bool(schedule)
    guarded = any(
        plan["kind"] == "helion_mma_dag_alias" and any(plan["stored"]) for plan in plans
    )
    return _GUARDED if guarded else _OK


def _row(
    statements: str | None,
    lhs: str,
    bind: str,
    helpers: str = "",
    after: str = "",
    *,
    within_the_key: bool = False,
) -> tuple[bool, tuple[Any, ...]]:
    """What the judgment says of the kernel's output, and the table's
    columns."""
    bound = _bound(statements, lhs, bind, helpers, after, within_the_key=within_the_key)
    env = bound.env
    assert bound.host_function is not None
    device_ir = bound.host_function.device_ir
    analysis = cute_mma.analyze_tcgen05_grouped_worklist(
        env, device_ir, bound.config_spec.matmul_facts[0]
    )
    output = _stored(bound)
    with env, bound.host_function:
        proven = cute_mma._index_reach_proven(env)
        judgment = cute_mma._grouped_sink_can_be_read(
            cute_mma._MmaSearchGraphView(device_ir.graphs), env, output
        )
    seeds = bound.config_spec.compiler_seed_configs
    seeded = tuple(
        name
        for name, key, value in (
            ("worklist", "tcgen05_grouped_mode", "worklist_nm"),
            ("warp", family.WARP_MMA_FAMILY_KEY, family.MATMUL_FAMILY_WARP_MMA),
        )
        if any(seed.get(key) == value for seed in seeds)
    )
    default = bound.config_spec.default_config()
    promoted = default.get("tcgen05_grouped_mode") == "worklist_nm"
    # (a kernel with static shapes that has the worklist plan has the
    # promoted worklist for a default, under either index type, unless
    # something is known against its output: every grouped schedule of such
    # a bind is refused, and it keeps the default it has without the
    # worklist)
    refused = analysis is not None and analysis.sink_can_be_read
    assert promoted == (bind != "dynamic" and "worklist" in seeded and not refused)
    # (where the refusal takes the place of a default that would have been
    # promoted, the bind's kernels state the reach of 32-bit row indices
    # for the launcher; the binds without static shapes of this table had
    # no worklist for a default, and their launches are what they were)
    state = bound.config_spec.tcgen05
    displaced = refused and bind != "dynamic" and "worklist" in seeded
    assert state.grouped_worklist_default_displaced == displaced
    if not promoted:
        assert ("_helion_cute_index_reach" in bound.to_code(default)) == (
            displaced and bind == "static"
        )
    configs = (
        (default, "worklist" if promoted else None),
        (_selected_config(64), "worklist"),
        (
            helion.Config(
                block_sizes=[128, 64, 128],
                pid_type="persistent_interleaved",
                **{ROW_UNION_KEY: True},
            ),
            "union",
        ),
        (
            helion.Config(
                block_sizes=[32, 32, 64],
                **{
                    family.WARP_MMA_FAMILY_KEY: family.MATMUL_FAMILY_WARP_MMA,
                    family.WARP_MMA_WARPS_KEY: 4,
                },
            ),
            "warp",
        ),
    )
    # The module renders the two row unions of the kernel into an allocation
    # of its own, bound with static shapes, once (``_own_static_source``).
    kernel = (statements, lhs, bind, helpers, after, within_the_key)
    own_static = kernel == (*_SINKS["own"], "static", "", "", False)

    def rendered(config: helion.Config, schedule: str | None) -> str | None:
        if own_static and schedule is not None and config == _SCHEDULES[schedule]:
            return _own_static_source(schedule)
        return None

    return judgment, (
        proven,
        analysis is not None,
        seeded,
        *(
            _outcome(bound, config, schedule, rendered(config, schedule))
            for config, schedule in configs
        ),
    )


# The grid is the table: six kinds of output, each also through a view (the
# judgment asks storages, which a view shares), under the three binds (a
# proven reach asks the proof of a fresh output, an unproven one the
# judgment); each case holds the default and the three lowerings that run a
# grouped schedule.
@pytest.mark.parametrize("bind", list(_BINDS))
@pytest.mark.parametrize("view", [False, True], ids=["itself", "view"])
@pytest.mark.parametrize("sink", list(_SINKS))
def test_grouped_schedules_refuse_an_output_that_can_be_read(
    sink: str, view: bool, bind: str
) -> None:
    """Every lowering that runs a grouped schedule of a matrix that the
    groups share refuses an output that can be one of the kernel's reads,
    and a bind that only lacks facts keeps what it had."""
    statements, lhs = _SINKS[sink]
    if view:
        statements += "    out = out[:m]\n"
    expected = _TABLE[sink, bind]
    if view:
        expected = _VIEWS.get((sink, bind), expected)
    judgment, row = _row(statements, lhs, bind)
    # The judgment answers by storages, whatever the bind: for the packed
    # input and for a tensor that the host code computes and the kernel
    # loads.
    assert judgment == (sink not in ("own", "either"))
    assert row == expected


# The grid is the table: eleven host codes that point a tensor at another
# storage (the orders of a selection, a view and ``set_`` that tell the
# storage a tensor has at a launch from the one it has in the trace; a branch
# that a launch may not run; a call that is not given the tensor it changes;
# a tensor that the kernel neither reads nor writes, and one of those that
# the trace holds apart from the tensor it was made from), under the three
# binds; each case holds the default and the three lowerings that run a
# grouped schedule.
@pytest.mark.parametrize("bind", list(_BINDS))
@pytest.mark.parametrize("change", list(_CHANGES))
def test_grouped_schedules_refuse_host_code_that_changes_a_storage(
    change: str, bind: str
) -> None:
    """A kernel whose host code points a tensor at another storage does not
    know which storage its tensors have at a launch: where its reach is not
    proven, every lowering that runs a grouped schedule of a matrix that the
    groups share refuses it, whichever tensor the host code changes."""
    judgment, row = _row(_CHANGES[change], "a", bind)
    assert judgment
    assert row == _CHANGED_TABLE[change, bind]


# The grid is the table: nine host codes that call a Python function (one
# that changes a storage and puts it back around a view of a selection; one
# that changes nothing, after each kind of selection, before a selection and
# after the device loop, whose own merges are no selection; one whose first
# run changes a storage and that is run again, with a selection and without;
# one that changes a storage at a later launch only), under the three binds;
# each case holds the default and the three lowerings that run a grouped
# schedule.
@pytest.mark.parametrize("bind", list(_BINDS))
@pytest.mark.parametrize("call", list(_CALLS))
def test_grouped_schedules_refuse_a_call_that_can_change_a_storage_unseen(
    call: str, bind: str
) -> None:
    """The trace compares storages at the two ends of a call. A Python
    function can change a storage and put it back between them, which
    matters once the host code holds a selection: every lowering that runs a
    grouped schedule then refuses the kernel as it refuses a storage change.
    A call that raises and is run again is compared at its first run too."""
    statements, after = _CALLS[call]
    assert _row(statements, "a", bind, _HELPERS, after) == _CALLS_TABLE[call, bind]


# The kernel written within what a bind's key holds (``_within_the_key``),
# with static shapes: the bind is held and its reach is proven. The
# statements that bind ``out`` (None: the output is the caller's tensor),
# what the judgment says, and the table's columns.
_PROVEN = (True, True, _BOTH, _OK, _OK, _OK, _OK)
_HELD = {
    # an allocation of the kernel's own is proved fresh: the grouped kernel,
    # the promoted worklist for a default, and no guard
    "own": (f"out = {_ALLOCATION}\n", False, _PROVEN),
    # the caller's tensor is not: no grouped plan, no grouped seed, and the
    # default that the kernel has without the worklist
    "given": (None, True, (True, False, (), _OK, _PROOF, _NOT, _NOT)),
}


@pytest.mark.parametrize("output", list(_HELD))
def test_a_held_bind_is_a_grouped_kernel_only_into_a_fresh_output(output: str) -> None:
    """Where the reach is proven the proof of a fresh output decides, and
    the judgment is not asked: a held bind into an allocation of its own is
    a grouped kernel, and one into the caller's tensor, which no proof makes
    fresh, has no grouped plan."""
    statements, judgment, row = _HELD[output]
    bound = _bound(statements, "a", "static", within_the_key=True)
    assert bound.host_function is not None
    with bound.env, bound.host_function:
        assert cute_mma._held_bind_proven(bound.env)
    assert _row(statements, "a", "static", within_the_key=True) == (judgment, row)


# A method of a tensor called through a value: ``getattr(t, name)(...)``, a
# name that holds what ``getattr`` gave, the descriptor's ``__get__``. The
# value is not of the constructs that a bind's key holds, so such a bind is
# offered nothing that is added, and with 32-bit row indices its reach is
# not proven: the statements that bind ``out`` in the kernel written within
# the key, what the judgment says, and the table's columns with static
# shapes on 256 rows.
_BOUND = {
    # the sizes of a tensor are of the constructs that a bind's key holds:
    # the reach is proven
    "method": (
        f"rows = a.size(0)\n    out = {_ALLOCATION}\n",
        False,
        _PROVEN,
    ),
    # the same call through the value, in three spellings: the reach is not
    # proven, and the kernel keeps the plan it had
    "bound": (
        f"rows = getattr(a, 'size')(0)\n    out = {_ALLOCATION}\n",
        False,
        (False, True, _BOTH, _OK, _OK, _OK, _OK),
    ),
    "held": (
        f"size = getattr(a, 'size')\n    rows = size(0)\n    out = {_ALLOCATION}\n",
        False,
        (False, True, _BOTH, _OK, _OK, _OK, _OK),
    ),
    "descriptor": (
        f"rows = torch.Tensor.size.__get__(a)(0)\n    out = {_ALLOCATION}\n",
        False,
        (False, True, _BOTH, _OK, _OK, _OK, _OK),
    ),
    # a bound call that changes the output in place returns it, and an
    # output that such a call returns is not proved fresh: the launch asks
    "in place": (
        f"out = {_ALLOCATION}\n    getattr(out, 'zero_')()\n",
        False,
        _KEPT["static"],
    ),
}


@pytest.mark.parametrize("spelling", list(_BOUND))
def test_a_method_called_through_a_value_proves_nothing(spelling: str) -> None:
    """A bind's key holds a size that the host code asks of a tensor by the
    method's call, and not the same method called through a value, so with
    32-bit row indices the reach of a bind whose host code is written so is
    not proven, whatever the method: the bind keeps the plan it had, under
    the launch's guard where the call returned its output."""
    statements, judgment, row = _BOUND[spelling]
    assert _row(statements, "a", "static", within_the_key=True) == (judgment, row)


@pytest.mark.parametrize("spelling", ["bound", "held", "descriptor"])
def test_a_method_called_through_a_value_is_held_under_no_index_type(
    spelling: str,
) -> None:
    """Under 64-bit row indices the reach of every bind is proven, whatever
    its host code holds. What is added to a bind asks more, a bind that is
    held (``_held_bind_proven``): host code that the key holds, and a key
    that holds the caller, which it does under row indices with a limit
    alone. The bind that makes the method call is held under 32-bit row
    indices and not under 64-bit ones; the one that calls the method through
    a value is held under neither. So nothing is added to either bind under
    64-bit row indices, and the two have one row there."""
    for statements, held in ((_BOUND["method"][0], True), (_BOUND[spelling][0], False)):
        for bind, proven in (("wide", True), ("static", held)):
            bound = _bound(statements, "a", bind, within_the_key=True)
            assert bound.host_function is not None
            with bound.env, bound.host_function:
                assert cute_mma._index_reach_proven(bound.env) == proven
                assert cute_mma._held_bind_proven(bound.env) == (
                    held and bind == "static"
                )
    wide = _row(_BOUND[spelling][0], "a", "wide", within_the_key=True)
    assert wide == (False, _TABLE["own", "wide"])


# A call that changes nothing and can hand back its receiver's storage, with
# its result for the output: a view, the tensor itself where it is contiguous
# or has the element type asked, a detached alias, a slice, an expansion. The
# method call, and the same call through the value.
_ALIASES = {
    "view": ("a.view(m, n)", "getattr(a, 'view')(m, n)"),
    "contiguous": ("a.contiguous()", "getattr(a, 'contiguous')()"),
    "to": ("a.to(a.dtype)", "getattr(a, 'to')(a.dtype)"),
    "detach": ("a.detach()", "getattr(a, 'detach')()"),
    "slice": ("a[:, :]", "getattr(a, '__getitem__')((slice(None), slice(None)))"),
    "expand": ("a.expand(m, n)", "getattr(a, 'expand')(m, n)"),
}


# The grid: six calls that can return their receiver's storage, each in the
# two spellings, which must agree: the storage of a result is the trace's own
# reading, whichever way the call was spelled.
@pytest.mark.parametrize("bound", [False, True], ids=["method", "bound"])
@pytest.mark.parametrize("call", list(_ALIASES))
def test_a_result_with_its_receivers_storage_is_no_fresh_output(
    call: str, bound: bool
) -> None:
    """An output that a call of a method returns with the storage of the
    packed input is not proved fresh and can be read, through a value as by
    the method call: the proof and the judgment read the storages of the
    trace's tensors, not the name of a call. Through a value the bind is not
    proven either."""
    kernel = _bound(f"out = {_ALIASES[call][bound]}\n", "a", "static")
    env = kernel.env
    assert kernel.host_function is not None
    graphs = cute_mma._MmaSearchGraphView(kernel.host_function.device_ir.graphs)
    output = _stored(kernel)
    with env, kernel.host_function:
        assert not cute_mma._grouped_worklist_has_fresh_sink(graphs, env, output)
        assert cute_mma._grouped_sink_can_be_read(graphs, env, output)
        assert not (bound and cute_mma._index_reach_proven(env))


# Host code whose launch hands the kernel another output than its trace did,
# which no fact of a bind holds: the statements that bind ``out``, the
# storage offset of the packed input, the number of the second call, and
# whether the module's list is filled ahead of it. The function points the
# output at the packed input by a state of its own, by the value of a number
# (the trace takes the branch of the bind's value, and the kernel's key does
# not hold the number), or by a property of a tensor that the trace does not
# keep (with static shapes the packed input is traced at offset zero).
_LAUNCH_HELPERS = (
    _HELPERS
    + """

def _point_past_one(tensor, source, select):
    if select > 1:
        tensor.set_(source)


def _output_for(a):
    if a.storage_offset() != 0:
        return a
    return torch.empty_like(a)
"""
)
_LAUNCHES = {
    "later": (_CALLS["later"][0], 0, 1, True),
    "number": (
        f"out = {_ALLOCATION}\n    _point_past_one(out, a, select)\n",
        0,
        2,
        False,
    ),
    "offset": ("out = _output_for(a)\n", 16, 1, False),
}


@pytest.mark.parametrize("form", list(_LAUNCHES))
def test_the_launch_refuses_an_output_that_overlaps_a_read(
    form: str, tmp_path: Path
) -> None:
    """The bind keeps its promoted worklist and gives its wrapper the alias
    guard, which the launcher asks at every launch about the tensors that
    the generated host code hands it. Asked here as the launcher asks it,
    under a launcher that records: the call whose output is an allocation
    passes, and the call whose output has the storage of the packed input is
    refused, the first call of the kernel among them."""
    statements, offset, number, armed = _LAUNCHES[form]
    module = PyCodeCache.load(
        _SOURCE.replace("OUTPUT\n", statements).replace("LHS", "a") + _LAUNCH_HELPERS
    )
    kernel = helion.kernel(
        module._clipped,
        backend="cute",
        autotune_effort="none",
        cute_segmented_matmul_tiling=True,
        ignore_warnings=[helion.exc.TensorOperationInWrapper],
        static_shapes=True,
        index_dtype=torch.int32,
    )
    a = torch.zeros(offset + 256 * 128, dtype=torch.bfloat16)[offset:].view(256, 128)
    b = torch.zeros((128, 128), dtype=torch.bfloat16)
    offsets = torch.arange(5, dtype=torch.int32) * 64
    bound = kernel.bind((a, b, offsets, 1))
    assert kernel.bind((a, b, offsets, number)) is bound
    assert not bound.env.host_changed_tensor_storage
    default = bound.config_spec.default_config()
    assert default.get("tcgen05_grouped_mode") == "worklist_nm"
    path = tmp_path / "generated.py"
    path.write_text(bound.to_code(default))
    host = load_generated_module(path)._clipped
    verdicts: list[tuple[bool, bool]] = []

    def launch(
        device_kernel: object, grid: object, *tensors: object, **_: object
    ) -> None:
        if len(tensors) == 1:
            # (the kernel that zeroes an allocation of the host code)
            return
        guard = mma_dag_alias_guard(device_kernel, tensors)
        assert guard is not None
        assert guard.names == ("a", "b", "offsets", "out")
        output = guard.pick(tensors)[-1]
        shared = output.untyped_storage().data_ptr() == a.untyped_storage().data_ptr()
        try:
            guard.check(tensors)
        except BackendUnsupported as refusal:
            assert "'a' and 'out' alias" in str(refusal)
            verdicts.append((shared, False))
        else:
            verdicts.append((shared, True))

    try:
        host(a, b, offsets, 1, _launcher=launch)
        if armed:
            module._ARMED.append(1)
        host(a, b, offsets, number, _launcher=launch)
    finally:
        del module._ARMED[:]
    # (whether the output has the packed input's storage, whether the guard
    # passes the launch)
    first = (True, False) if offset else (False, True)
    assert verdicts == [first, (True, False)]


# Host code whose launch lays a tensor out otherwise than its trace did, by a
# property of a tensor that the trace does not keep (with static shapes the
# packed input is traced at offset zero). At a call whose packed input has a
# storage offset the function restrides the packed input in place to one row
# and returns an output right behind that row; returns an output of twice the
# row stride, behind the packed input; halves the packed input's rows and
# returns an output behind them; returns an output of bytes; returns an
# allocation with 64 rows more, with twice the columns, or with half the
# rows; or returns an allocation after it has moved the packed input one
# element on, two bytes off the boundary that it began on. In the trace each
# returns an allocation of the packed input's sizes.
_LAYOUT_HELPERS = """

def _restrided_input(a):
    if a.storage_offset() != 0:
        rows, columns = a.shape
        out = torch.as_strided(a, (rows, columns), (columns, 1), a.storage_offset() + columns)
        a.as_strided_((rows, columns), (0, 1), a.storage_offset())
        return out
    return torch.empty_like(a)


def _restrided_output(a):
    if a.storage_offset() != 0:
        rows, columns = a.shape
        return torch.as_strided(
            a, (rows, columns), (2 * columns, 1), a.storage_offset() + rows * columns
        )
    return torch.empty_like(a)


def _resized_input(a):
    if a.storage_offset() != 0:
        rows, columns = a.shape
        out = torch.as_strided(
            a, (rows, columns), (columns, 1), a.storage_offset() + (rows // 2) * columns
        )
        a.as_strided_((rows // 2, columns), (columns, 1), a.storage_offset())
        return out
    return torch.empty_like(a)


def _retyped_output(a):
    if a.storage_offset() != 0:
        return torch.empty(a.shape, dtype=torch.uint8)
    return torch.empty_like(a)


def _longer_output(a):
    if a.storage_offset() != 0:
        return torch.empty((a.shape[0] + 64, a.shape[1]), dtype=a.dtype)
    return torch.empty_like(a)


def _wider_output(a):
    if a.storage_offset() != 0:
        return torch.empty((a.shape[0], 2 * a.shape[1]), dtype=a.dtype)
    return torch.empty_like(a)


def _shorter_output(a):
    if a.storage_offset() != 0:
        return torch.empty((a.shape[0] // 2, a.shape[1]), dtype=a.dtype)
    return torch.empty_like(a)


def _moved_input(a):
    out = torch.empty(a.shape, dtype=a.dtype)
    if a.storage_offset() != 0:
        a.as_strided_(a.shape, a.stride(), a.storage_offset() + 1)
    return out


def _with_spare(a, b, spare):
    rows = a.shape[0] + (64 if spare > 1 else 0)
    return torch.empty((rows, b.shape[1]), dtype=a.dtype)


_SETTINGS = {"spare_rows": 0, "layout": None}


def _by_setting(a, b):
    rows = a.shape[0] + _SETTINGS["spare_rows"]
    out = torch.empty((rows, b.shape[1]), dtype=a.dtype)
    if _SETTINGS["layout"] is not None:
        _SETTINGS["layout"](a, b, out)
    return out
"""
# The table's three schedules on 256 rows with static shapes.
_SCHEDULES = {
    "worklist": None,
    "union": helion.Config(
        block_sizes=[128, 64, 128],
        pid_type="persistent_interleaved",
        **{ROW_UNION_KEY: True},
    ),
    "warp": helion.Config(
        block_sizes=[32, 32, 64],
        **{
            family.WARP_MMA_FAMILY_KEY: family.MATMUL_FAMILY_WARP_MMA,
            family.WARP_MMA_WARPS_KEY: 4,
        },
    ),
}
# The strides that the plan of each schedule's guard names: the worklist reads
# every tensor by the launch's strides; the dense row union stores through a
# view of the output with the strides of the trace, and reads the packed
# input and the shared matrix through TensorMaps that the launcher makes of
# the launch's sizes and strides; the register-MMA body takes every tensor
# from its pointer by the strides of the trace.
_COMPILED_STRIDES = {
    "worklist": None,
    "union": {"out": [128, 1]},
    "warp": {"a": [128, 1], "b": [128, 1], "offsets": [1], "out": [128, 1]},
}
# What the guard says of each launch under the three schedules, in their
# order: None where it passes (the schedule reads that tensor by the launch's
# layout, or the output has the elements that the kernel writes and more; and
# the launch's spans do not overlap), or the tensor, the fact, the launch's
# number or element type and the compiled one of its refusal. An output with
# more columns has another row stride, which two schedules compiled.
_LAYOUTS = {
    "restrided input": (
        "out = _restrided_input(a)\n",
        (None, None, ("a", "stride", 0, 128)),
    ),
    "restrided output": (
        "out = _restrided_output(a)\n",
        (None, ("out", "stride", 256, 128), ("out", "stride", 256, 128)),
    ),
    "resized input": (
        "out = _resized_input(a)\n",
        (("a", "size", 128, 256),) * 3,
    ),
    "retyped output": (
        "out = _retyped_output(a)\n",
        (("out", "element type", "torch.uint8", "torch.bfloat16"),) * 3,
    ),
    "longer output": ("out = _longer_output(a)\n", (None, None, None)),
    "wider output": (
        "out = _wider_output(a)\n",
        (None, ("out", "stride", 256, 128), ("out", "stride", 256, 128)),
    ),
    "shorter output": (
        "out = _shorter_output(a)\n",
        (("out", "size", 128, 256),) * 3,
    ),
}


@functools.cache
def _own_static_source(schedule: str) -> str:
    """The generated source of a row union of ``_SCHEDULES`` for the kernel
    into an allocation of its own, bound with static shapes: rendered once
    for the tests that read it."""
    statements, lhs = _SINKS["own"]
    config = _SCHEDULES[schedule]
    assert config is not None
    return _bound(statements, lhs, "static").to_code(config)


@functools.cache
def _guarded_sources(statements: str) -> tuple[Any, BoundKernel, dict[str, str]]:
    """The kernel whose output ``statements`` bind, bound with static shapes
    for a packed input at a storage offset, and the generated source of each
    of ``_SCHEDULES`` (the worklist is the bind's promoted default)."""
    module = PyCodeCache.load(
        _SOURCE.replace("OUTPUT\n", statements).replace("LHS", "a")
        + _LAUNCH_HELPERS
        + _LAYOUT_HELPERS
    )
    kernel = helion.kernel(
        module._clipped,
        backend="cute",
        autotune_effort="none",
        cute_segmented_matmul_tiling=True,
        ignore_warnings=[helion.exc.TensorOperationInWrapper],
        static_shapes=True,
        index_dtype=torch.int32,
    )
    bound = kernel.bind(_layout_operands())
    default = bound.config_spec.default_config()
    assert default.get("tcgen05_grouped_mode") == "worklist_nm"
    return (
        kernel,
        bound,
        {
            schedule: bound.to_code(default if config is None else config)
            for schedule, config in _SCHEDULES.items()
        },
    )


def _layout_operands(
    rows: int = 256,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """The packed input at a storage offset of 16 elements, in a storage
    that holds three times its rows, the shared matrix and the offsets."""
    backing = torch.zeros(16 + 3 * rows * 128, dtype=torch.bfloat16)
    return (
        backing[16 : 16 + rows * 128].view(rows, 128),
        torch.zeros((128, 128), dtype=torch.bfloat16),
        torch.arange(5, dtype=torch.int32) * (rows // 4),
        1,
    )


def _guard_refusal(text: str) -> tuple[str, str, int | str | None, int | str]:
    """The tensor, the fact, and the launch's and the compiled number or
    element type of a refusal of the guard."""
    retyped = re.search(
        r"argument '(\w+)' has the (element type) (torch\.\w+) at this "
        r"launch, and its kernel was compiled for (torch\.\w+),",
        text,
    )
    if retyped is not None:
        return (retyped[1], retyped[2], retyped[3], retyped[4])
    found = re.search(
        r"argument '(\w+)' has the (size|stride) (\d+) in dimension 0 at "
        r"this launch, (?:and its kernel was compiled for|fewer than) the "
        r"\2 (\d+) of its trace",
        text,
    )
    assert found is not None, text
    return (found[1], found[2], int(found[3]), int(found[4]))


def _guard_verdict(
    source: str,
    operands: tuple[Any, ...],
    tmp_path: Path,
    outputs: list[torch.Tensor] | None = None,
    launches: list[tuple[object, ...]] | None = None,
) -> tuple[str, str, int | str | None, int | str] | None:
    """What the kernel's alias guard says of the launch that the generated
    host code of ``source`` makes for ``operands``, asked as the launcher
    asks it: None where it passes, else its refusal (``_guard_refusal``).
    ``outputs`` takes what the host code returns, ``launches`` the tensors
    of the launch."""
    path = tmp_path / "generated.py"
    path.write_text(source)
    host = load_generated_module(path)._clipped
    verdicts: list[tuple[str, str, int | str | None, int | str] | None] = []

    def launch(
        device_kernel: object, grid: object, *tensors: object, **_: object
    ) -> None:
        if launches is not None:
            launches.append(tensors)
        try:
            guard = mma_dag_alias_guard(device_kernel, tensors)
            assert guard is not None
            guard.check(tensors)
        except BackendUnsupported as refusal:
            verdicts.append(_guard_refusal(str(refusal)))
        else:
            verdicts.append(None)

    output = host(*operands, _launcher=launch)
    if outputs is not None:
        outputs.append(output)
    (verdict,) = verdicts
    return verdict


@pytest.mark.parametrize("form", list(_LAYOUTS))
def test_the_launch_refuses_another_layout_than_the_kernel_compiled(
    form: str, tmp_path: Path
) -> None:
    """The guard measures the tensors of the launch, and a kernel addresses
    them by what it was compiled with: elements of the trace's type, the
    sizes of the trace, and the strides where its schedule compiled them.
    The plan names the three, and the launch that lays a tensor out
    otherwise is refused with the tensor, the dimension and the two numbers
    (or the two element types), whatever its spans say: here the output
    overlaps what the kernel would read of the packed input by its compiled
    layout, and not what the launch's layout holds of it; and an output of
    bytes has half the bytes that the kernel would write. An output with
    rows to spare is no other layout: the rows that the kernel was compiled
    for lie where it addresses them, under every schedule. One with columns
    to spare is one for the two schedules that compiled the output's row
    stride, and an output with fewer rows than the kernel writes is refused
    by all."""
    statements, expected = _LAYOUTS[form]
    _, _, sources = _guarded_sources(statements)
    assert expected == tuple(
        _guard_verdict(sources[schedule], _layout_operands(), tmp_path)
        for schedule in _SCHEDULES
    )


def _relaid(tensor: torch.Tensor, strides: tuple[int, int], moved: int = 0) -> None:
    """Point ``tensor`` in place at a storage of its own that holds it with
    ``strides``, ``moved`` elements past a 16-byte boundary."""
    rows, columns = tensor.shape
    elements = (rows - 1) * strides[0] + (columns - 1) * strides[1] + 1
    backing = torch.zeros(elements + moved + 8, dtype=tensor.dtype)
    first = -backing.data_ptr() % 16 // tensor.element_size() + moved
    tensor.set_(backing.untyped_storage(), first, (rows, columns), strides)


def _laid(name: str, strides: tuple[int, int], moved: int = 0) -> Callable[..., None]:
    """A layout setting of ``_by_setting`` that lays the tensor ``name`` of
    a launch out by ``_relaid``."""

    def change(a: torch.Tensor, b: torch.Tensor, out: torch.Tensor) -> None:
        _relaid({"a": a, "b": b, "out": out}[name], strides, moved)

    return change


# The rule of the static TensorMaps (``tcgen05_static_tensor_maps``): the
# wrapper of a dense tcgen05 plan builds each TensorMap from the tensor of
# the launch, and a launch whose tensor is laid out otherwise than a
# TensorMap in the compiled mode addresses is refused, where the wrapper of
# the plan is emitted or, for a key that keeps the layout a runtime value,
# while the launch is marshalled. Its refusal names the maps and what they
# require: a base on a 16-byte boundary, or the stored axis of the bind and
# row strides that are multiples of 16 bytes.
_TENSORMAP_RULE = re.compile(r"tcgen05 (A/B|output) TensorMaps require (.+)")
_ON_A_BOUNDARY = "16-byte-aligned bases"
_AS_BOUND = "the binding's contiguous axis and 16-byte-aligned outer strides"


def _marshalled(
    host: Callable[..., object],
    operands: tuple[Any, ...],
    monkeypatch: pytest.MonkeyPatch,
    launched: list[tuple[tuple[int, ...], int]],
) -> tuple[Any, ...] | None:
    """What the launcher says of the launch that the generated host function
    ``host`` makes for ``operands``, on CPU with host pointers for device
    ones: None where it marshals the launch's arguments and emits the
    wrapper of every plan for their key; the guard's refusal
    (``_guard_refusal``); or, where the rule of the static TensorMaps
    refuses the launch, the maps that the refusal names and what it
    requires of them. ``launched`` takes the strides of each tensor of the
    launch and the bytes that it begins past a 16-byte boundary."""
    mock_cute_launcher_runtime(
        monkeypatch,
        lambda dtype, address, space, *, assumed_align: address,
        constexpr=(False,) * 4,
    )
    verdicts: list[tuple[Any, ...] | None] = []

    def launch(device_kernel: Any, grid: Any, *tensors: Any, **_: object) -> None:
        if len(tensors) == 1:
            # (the kernel that zeroes an allocation of the host code)
            return
        launched.extend((tuple(t.stride()), t.data_ptr() % 16) for t in tensors)
        plans = device_kernel._helion_cute_wrapper_plans
        try:
            built = launcher._build_cute_schema_and_args(
                device_kernel, tensors, (*grid, *(1,) * (3 - len(grid)))
            )
            for plan in plans:
                launcher._append_cute_wrapper_plan(
                    [],
                    [],
                    plan,
                    num_sm=148,
                    schema_key=built.schema,
                    kernel_plans=plans,
                )
        except BackendUnsupported as refusal:
            rule = _TENSORMAP_RULE.search(str(refusal))
            verdicts.append(
                _guard_refusal(str(refusal)) if rule is None else (rule[1], rule[2])
            )
            return
        verdicts.append(None)

    host(*operands, _launcher=launch)
    (verdict,) = verdicts
    return verdict


# Layouts that the host code of one bind gives a tensor at the launch alone:
# its function (``_by_setting``) lays the launch's tensors out by a setting of
# its module, which no key holds, and leaves them as they are in the trace.
# Each with what the rule of the static TensorMaps requires where it refuses
# the launch of the dense row union, or None where the launcher marshals the
# launch and emits the wrapper of its key. The strides are in elements of two
# bytes.
_UNION_LAYOUTS: dict[str, tuple[Callable[..., None] | None, str | None]] = {
    "the trace's": (None, None),
    "matrix along K": (lambda a, b, out: b.t_(), _AS_BOUND),
    "matrix rows 512 bytes apart": (_laid("b", (256, 1)), None),
    "matrix 2 bytes on": (_laid("b", (128, 1), 1), _ON_A_BOUNDARY),
    "input rows 258 bytes apart": (_laid("a", (129, 1)), _AS_BOUND),
    "input 8 bytes on": (_laid("a", (128, 1), 4), _ON_A_BOUNDARY),
}


@pytest.mark.parametrize("output", ["guarded", "fresh"])
def test_the_dense_row_union_reaches_the_rule_of_its_tensormaps(
    output: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The dense row union reads the packed input and the shared matrix
    through TensorMaps that its wrapper builds of the launch's tensors, in
    the two modes that it compiled. No plan of the launcher's guard holds a
    launch to what those TensorMaps address: the rule of the static
    TensorMaps does, for a row union as for a plain dense GEMM. A row union
    into an output that the launch guards and one into the kernel's own
    allocation, which has no plan of the guard, both reach it, by the
    launcher's own marshalling of the launches of ``_UNION_LAYOUTS``: where
    an operand is laid out otherwise than its TensorMap addresses, the
    launch is refused in the rule's words, and where the rule takes the
    launch its arguments are marshalled and its wrappers emitted. Into the
    guarded output the host code lays the tensors out at the launch alone;
    into the fresh one the bind's generated host function is handed the
    operands so laid out. No device here offers this schedule."""
    if output == "guarded":
        kernel, _, sources = _guarded_sources("out = _by_setting(a, b)\n")
        source = sources["union"]
        settings = kernel.fn.__globals__["_SETTINGS"]
        kinds = ["helion_mma_dag_alias", "tcgen05_ab_tma"]
    else:
        source = _own_static_source("union")
        kinds = ["tcgen05_ab_tma"]
    assert [plan["kind"] for plan in wrapper_plans(source)] == kinds
    path = tmp_path / "generated.py"
    path.write_text(source)
    host = load_generated_module(path)._clipped
    for form, (change, required) in _UNION_LAYOUTS.items():
        a, b, offsets, select = _layout_operands()
        if output == "guarded":
            settings["layout"] = change
        elif change is not None:
            change(a, b, None)
        try:
            verdict = _marshalled(host, (a, b, offsets, select), monkeypatch, [])
        finally:
            if output == "guarded":
                settings["layout"] = None
        assert verdict == (None if required is None else ("A/B", required)), form


# 2,560 packed rows of 512 in eight groups and a shared matrix of 512 by 512:
# a bind that the dense row union's two physical schedules take. They store
# the whole tiles of the output through a TensorMap of the launch's layout,
# where the schedule of ``_SCHEDULES`` stores every tile through a view.
_STORED_THROUGH_A_TENSORMAP = (TRANSPOSED_SCHEDULE, PAIRED_CLC_SCHEDULE)


def _wide_operands() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    backing = torch.zeros(16 + 2560 * 512, dtype=torch.bfloat16)
    return (
        backing[16:].view(2560, 512),
        torch.zeros((512, 512), dtype=torch.bfloat16),
        torch.arange(9, dtype=torch.int32) * 320,
        1,
    )


def _wide_union(
    statements: str, monkeypatch: pytest.MonkeyPatch
) -> tuple[Any, dict[str, str]]:
    """The kernel whose output ``statements`` bind, bound with static shapes
    to ``_wide_operands``, and the generated source of the dense row union
    under each schedule of ``_STORED_THROUGH_A_TENSORMAP``. Their host code
    asks the driver how many clusters the device runs at once, which is
    answered here for the model's 148 SMs."""
    monkeypatch.setattr(
        helion.runtime,
        "get_max_active_clusters",
        lambda device, cluster_size, **_: 148 // cluster_size,
    )
    module = PyCodeCache.load(
        _SOURCE.replace("OUTPUT\n", statements).replace("LHS", "a")
        + _LAUNCH_HELPERS
        + _LAYOUT_HELPERS
    )
    kernel = helion.kernel(
        module._clipped,
        backend="cute",
        autotune_effort="none",
        cute_segmented_matmul_tiling=True,
        ignore_warnings=[helion.exc.TensorOperationInWrapper],
        static_shapes=True,
        index_dtype=torch.int32,
    )
    bound = kernel.bind(_wide_operands())
    return kernel, {
        schedule: bound.to_code(
            helion.Config(
                **{**_SCHEDULES["union"].config, SCHEDULE_KEY: schedule},
            )
        )
        for schedule in _STORED_THROUGH_A_TENSORMAP
    }


class _FactoryOffItsBoundary(TorchFunctionMode):
    """Hands the allocation of a matrix (``torch.empty``, which the generated
    host code calls for the kernel's ``torch.zeros`` ahead of its fill) back
    one element past a 16-byte boundary, in a storage of its own."""

    def __torch_function__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func is not torch.empty or len(args[0]) != 2:
            return func(*args, **kwargs)
        rows, columns = args[0]
        backing = torch.zeros(rows * columns + 9, dtype=kwargs["dtype"])
        first = -backing.data_ptr() % 16 // backing.element_size() + 1
        return backing[first : first + rows * columns].view(rows, columns)


@pytest.mark.parametrize("output", ["guarded", "fresh"])
def test_a_row_union_that_stores_through_a_tensormap_reaches_the_rule(
    output: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Where the dense row union stores the output through a TensorMap, the
    wrapper builds that TensorMap from the output of the launch, as it
    builds the operands', and the rule of the static TensorMaps holds the
    launch to what the three address, by the launcher's own marshalling.

    Into an output that is not proved fresh (a helper of the host code makes
    it) the guard's plan names the output's strides, which the kernel's
    other stores go by, and no axis. With one tensor laid out otherwise at
    the launch alone: an output or the shared matrix one element past its
    16-byte boundary, and the shared matrix stored along K, are refused in
    the rule's words; an output 16 bytes on is taken; and an output whose
    rows lie twice as far apart, which a TensorMap addresses, is refused by
    the guard, for the stride that the kernel compiled.

    Into an output that is proved fresh (the kernel's own allocation) the
    two schedules have no plan of the guard, and the plan of the operands
    names the offsets and their sizes, which the launcher holds a launch
    to. An allocation lies on its boundary, so the rule passes every launch
    of the host code as it is written; it refuses one whose allocation
    comes back off the boundary, here under a torch function mode of the
    caller's, which no key of the bind holds, and one whose shared matrix
    is handed to the bind's generated host function stored along K."""
    if output == "guarded":
        kernel, sources = _wide_union("out = _by_setting(a, b)\n", monkeypatch)
        settings = kernel.fn.__globals__["_SETTINGS"]
    else:
        _, sources = _wide_union(_SINKS["own"][0], monkeypatch)
    for schedule, source in sources.items():
        plans = wrapper_plans(source)
        path = tmp_path / f"{schedule}.py"
        path.write_text(source)
        host = load_generated_module(path)._clipped
        if output == "guarded":
            assert [plan["kind"] for plan in plans] == [
                "helion_mma_dag_alias",
                "tcgen05_ab_tma",
                "tcgen05_d_tma",
            ]
            assert plans[0]["compiled_strides"] == {"out": [512, 1]}
            assert CuteLaunchDescriptor.of(plans).held_layouts == ()
            for change, expected in (
                (_laid("out", (512, 1)), None),
                (_laid("out", (512, 1), 1), ("output", _ON_A_BOUNDARY)),
                (_laid("out", (512, 1), 8), None),
                (_laid("b", (512, 1), 1), ("A/B", _ON_A_BOUNDARY)),
                (lambda a, b, out: b.t_(), ("A/B", _AS_BOUND)),
                (_laid("out", (1024, 1)), ("out", "stride", 1024, 512)),
            ):
                settings["layout"] = change
                try:
                    verdict = _marshalled(host, _wide_operands(), monkeypatch, [])
                finally:
                    settings["layout"] = None
                assert verdict == expected, (schedule, expected)
            continue
        assert [plan["kind"] for plan in plans] == ["tcgen05_ab_tma", "tcgen05_d_tma"]
        held = CuteLaunchDescriptor.of(plans)
        assert held.held_layouts == ()
        assert held.held_offsets == ((0, (9,), None),)
        assert _marshalled(host, _wide_operands(), monkeypatch, []) is None
        launched: list[tuple[tuple[int, ...], int]] = []
        with _FactoryOffItsBoundary():
            verdict = _marshalled(host, _wide_operands(), monkeypatch, launched)
        assert verdict == ("output", _ON_A_BOUNDARY), schedule
        assert ((512, 1), 2) in launched
        a, b, offsets, select = _wide_operands()
        b.t_()
        verdict = _marshalled(host, (a, b, offsets, select), monkeypatch, [])
        assert verdict == ("A/B", _AS_BOUND), schedule


def test_the_register_mma_wrapper_refuses_a_base_off_its_boundary(
    tmp_path: Path,
) -> None:
    """The register-MMA body copies the packed input and the shared matrix
    sixteen bytes at a time, from bases that its bind proved on a 16-byte
    boundary. The launcher keys a wrapper by the alignment of every tensor's
    pointer, and the family's wrapper refuses a key that proves either
    operand under-aligned, as the wrappers of the other register-MMA
    programs do. The key here is the launcher's own, of the launch that the
    generated host code makes with the packed input 17 elements into its
    storage, two bytes off the boundary that it began on at the bind, 16
    elements in; the same key with the input on the boundary is taken. The
    offsets and the output, which the body moves by elements, may begin
    anywhere. The check asks the family's plan alone, so it holds for a
    bind without the guard as for this one, and for a plain dense GEMM."""
    _, _, sources = _guarded_sources("out = _moved_input(a)\n")
    path = tmp_path / "generated.py"
    path.write_text(sources["warp"])
    host = load_generated_module(path)._clipped
    launches: list[tuple[object, ...]] = []
    operands = _layout_operands()
    began = operands[0].data_ptr()
    assert (began % 16, operands[0].storage_offset()) == (0, 16)
    host(*operands, _launcher=lambda kernel, grid, *given, **_: launches.append(given))
    (given,) = launches
    facts = list(starmap(TensorArgFact.of, enumerate(given)))
    (plan,) = (
        plan
        for plan in wrapper_plans(sources["warp"])
        if plan["kind"] == family.WARP_MMA_PLAN_KIND
    )
    a, b = plan["lhs_idx"], plan["rhs_idx"]
    assert isinstance(a, int) and isinstance(b, int)
    assert (facts[a].data_ptr, facts[a].alignment) == (began + 2, 2)
    assert all(fact.alignment == 16 for fact in facts if fact is not facts[a])

    def emit(alignments: dict[int, int], plan: dict[str, object] = plan) -> list[str]:
        key = tuple(
            dataclasses.replace(fact, alignment=alignments.get(place, 16)).schema_entry(
                True
            )
            for place, fact in enumerate(facts)
        )
        body: list[str] = []
        launcher._append_cute_wrapper_plan(body, [], plan, schema_key=key)
        return body

    refused = pytest.raises(
        BackendUnsupported,
        match="the register-MMA GEMM requires 16-byte-aligned A and B bases",
    )
    assert emit({})
    with refused:
        emit({a: facts[a].alignment})
    with refused:
        emit({b: 8})
    others = {place: 2 for place in range(len(facts)) if place not in (a, b)}
    assert len(others) == 2
    assert emit(others) == emit({})
    # (what the wrapper of a kernel without a guard, grouped or not, holds)
    bare = {name: plan[name] for name in ("kind", "total_tiles", "lhs_idx", "rhs_idx")}
    assert emit({}, bare) == emit({})
    with refused:
        emit({a: 2}, bare)


def test_the_register_mma_wrapper_holds_a_paired_output_to_its_boundary() -> None:
    """The register-MMA body stores an output two elements at a time where
    the bind proved the output's base on that boundary (here the kernel's
    own allocation). The family's plan names such an argument with the bytes
    of its pair, and the wrapper refuses a key that proves the argument off
    that boundary, as it refuses A or B off theirs: a caller's output that
    the host code moves at the launch alone reaches the paired stores, and
    so does the compiled function handed another tensor. The launch that
    this kernel makes allocates its output on the boundary. A base on the
    boundary of a pair is taken wherever it lies in 16 bytes."""
    source = _own_static_source("warp")
    assert ".stg_b32(" in source and ".stg_bf16(" not in source
    (plan,) = wrapper_plans(source)
    assert plan["kind"] == family.WARP_MMA_PLAN_KIND
    stored = plan["out_idx"]
    assert (plan["pair_idx"], plan["pair_bytes"]) == ([stored], [4])
    names = plan["pair_names"]
    assert isinstance(names, list)
    (name,) = names

    def emit(alignment: int) -> list[str]:
        key = tuple(
            dataclasses.replace(
                TensorArgFact.of(place, torch.empty((8, 8), dtype=torch.bfloat16)),
                alignment=alignment if place == stored else 16,
            ).schema_entry(True)
            for place in range(4)
        )
        body: list[str] = []
        launcher._append_cute_wrapper_plan(body, [], plan, schema_key=key)
        return body

    assert emit(16)
    assert emit(8) == emit(4) == emit(16)
    for alignment in (2, 1):
        with pytest.raises(
            BackendUnsupported,
            match=f"requires the base of {name!r} on a 4-byte boundary",
        ):
            emit(alignment)


# The programs that hand one bound kernel an output with rows to spare
# through the kernel object: a function that allocates the output with a
# spare block where a number argument asks for one (the key holds the type of
# a number, and the trace takes the branch of the first call's value), and
# one that allocates by a setting of its module, which no key holds. Each
# with the number of the launch.
_SPARE = {
    "number": ("out = _with_spare(a, b, select)\n", 2),
    "setting": ("out = _by_setting(a, b)\n", 1),
}


@pytest.mark.parametrize("program", list(_SPARE))
def test_the_launch_takes_an_output_with_rows_to_spare(
    program: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A call of the kernel object whose host code hands the bound kernel an
    output with 64 rows more than its trace had is launched under every
    schedule: the rows that the kernel was compiled for lie where it
    addresses them, and the guard measures the whole output. So says the
    guard, and so does everything else that the launcher asks ahead of
    what it builds (its own path of a launch that no cache serves, with
    what that path builds and issues stubbed), under the two schedules
    whose launch needs no device layout here: the register-MMA GEMM's plan
    names the sizes of its bind, which are the least that the output of a
    launch has."""
    statements, number = _SPARE[program]
    kernel, bound, sources = _guarded_sources(statements)
    a, b, offsets, _ = _layout_operands()
    assert kernel.bind((a, b, offsets, number)) is bound
    settings = kernel.fn.__globals__["_SETTINGS"]
    outputs: list[torch.Tensor] = []
    launches: list[tuple[object, ...]] = []
    settings["spare_rows"] = 64
    try:
        verdicts = [
            _guard_verdict(
                sources[schedule],
                (a, b, offsets, number),
                tmp_path,
                outputs,
                launches,
            )
            for schedule in _SCHEDULES
        ]
    finally:
        settings["spare_rows"] = 0
    assert verdicts == [None, None, None]
    assert [tuple(output.shape) for output in outputs] == [(320, 128)] * 3
    launch = marshalled_launch(monkeypatch)
    for schedule, tensors in zip(_SCHEDULES, launches, strict=True):
        if schedule == "worklist":
            continue
        plans = wrapper_plans(sources[schedule])
        if schedule == "warp":
            (plan,) = (plan for plan in plans if "stride_idx" in plan)
            stored = plan["stride_idx"].index(plan["out_idx"])
            assert plan["held_sizes"][stored] == [256, 128]
            assert plan["held_stored"] == [
                place == plan["out_idx"] for place in plan["stride_idx"]
            ]
            assert tuple(tensors[plan["out_idx"]].shape) == (320, 128)
        assert launch(plans, tensors) == MARSHALLED_STEPS


@pytest.mark.parametrize("schedule", list(_SCHEDULES))
def test_the_guard_plan_names_the_layout_that_the_schedule_compiled(
    schedule: str,
) -> None:
    """The plan names the element type of every guarded tensor but one, and
    with static shapes every size is one of the trace's constants. The one
    is the layout of the device worklist, which this plan names no type
    for: the worklist here is one that the bind had and is launched on an
    int32 or an int64 layout, as it was (the launcher's own check of a
    worklist's layout takes the two), and a worklist that holds a launch
    to the type of its layout names it in its own plan
    (``device_layout_dtype``). The strides are named by the emitter that
    compiled them; and every device statement that takes a guarded tensor
    from its pointer either reads the launch's strides or belongs to a
    tensor whose strides the plan names. What a TensorMap of the launch's
    layout addresses of the dense row union's operands is no fact of this
    plan: the rule of the static TensorMaps asks it
    (``test_the_dense_row_union_reaches_the_rule_of_its_tensormaps``)."""
    _, _, sources = _guarded_sources("out = _output_for(a)\n")
    source = sources[schedule]
    (plan,) = (
        plan for plan in wrapper_plans(source) if plan["kind"] == "helion_mma_dag_alias"
    )
    assert not any("device_layout_dtype" in plan for plan in wrapper_plans(source))
    assert plan["compiled_dtypes"] == {
        "a": "torch.bfloat16",
        "b": "torch.bfloat16",
        **({} if schedule == "worklist" else {"offsets": "torch.int32"}),
        "out": "torch.bfloat16",
    }
    assert plan["compiled_sizes"] == {
        "a": [256, 128],
        "b": [128, 128],
        "offsets": [5],
        "out": [256, 128],
    }
    assert plan.get("compiled_strides") == _COMPILED_STRIDES[schedule]
    named = _COMPILED_STRIDES[schedule] or {}
    from_pointer = 0
    for name in plan["tensor_names"]:
        pointer = re.compile(rf"(?<![\w.]){name}\.iterator(?!\.alignment)")
        for line in source.splitlines():
            statement = line.split("# src[")[0]
            if pointer.search(statement):
                from_pointer += 1
                assert name in named or f"{name}.layout.stride" in statement, statement
    assert from_pointer


# The modes of the MMA's A and B operands in the wrapper that the launch
# compiles for the A/B TensorMap plan of the worklist, and the statements that
# take the two operands from the launch: the shared matrix is the MMA's A and
# both are tensors made of the launch's sizes and strides.
_WORKLIST_OPERAND_MODES = (
    "MN",
    "K",
    (
        "tma_atom_a_lhs_tma = cute.make_tensor(arg{b}.iterator, "
        "layout=cute.make_layout((arg{b}_shape1, arg{b}_shape0), "
        "stride=(arg{b}_stride1, arg{b}_stride0)))"
    ),
    (
        "tma_atom_b_rhs_tma = cute.make_tensor(arg{a}.iterator, "
        "layout=cute.make_layout((arg{a}_shape0, arg{a}_shape1), "
        "stride=(arg{a}_stride0, arg{a}_stride1)))"
    ),
)


def test_the_modes_of_the_operands_are_compiled_where_their_strides_are_read() -> None:
    """What the launcher's refusal of a worklist's shared matrix that is
    stored along its other axis rests on, read from the wrapper that the
    launch compiles: the TensorMaps of the two operands are made of the
    launch's tensors, with the launch's strides, and the tiled MMA takes the
    two modes from the plan, which the bind wrote for the layout of its
    trace."""
    _, _, sources = _guarded_sources("out = _output_for(a)\n")
    plans = wrapper_plans(sources["worklist"])
    (alias,) = (plan for plan in plans if plan["kind"] == "helion_mma_dag_alias")
    (over,) = (plan for plan in plans if plan["kind"] == "tcgen05_ab_tma")
    places = dict(zip(alias["tensor_names"], alias["tensor_idx"], strict=True))
    body: list[str] = []
    launcher._append_cute_wrapper_plan(body, [], over)
    wrapper = "\n".join(body)
    mode_a, mode_b, *taken = _WORKLIST_OPERAND_MODES
    assert (
        "make_trivial_tiled_mma(cutlass.BFloat16, cutlass.BFloat16, "
        f"cute.nvgpu.OperandMajorMode.{mode_a}, cute.nvgpu.OperandMajorMode.{mode_b}, "
    ) in wrapper
    for statement in taken:
        assert statement.format(a=places["a"], b=places["b"]) in wrapper


def test_the_emitters_find_the_plan_of_the_guard() -> None:
    """The emitters that tell the guard what they compiled find its plan
    among the kernel's: where the plan is not there (here it lacks the sizes
    that mark it), the kernel does not compile, instead of a guard that
    measures by the launch's layout without notice."""
    _, bound, _ = _guarded_sources("out = _output_for(a)\n")
    made = cute_mma.grouped_sink_alias_plan

    def unmarked(*args: Any, **more: Any) -> dict[str, object]:
        plan = made(*args, **more)
        del plan["compiled_sizes"]
        return plan

    # (the union's emitter, which names the strides of the output, runs
    # inside the lowering of a graph node, and the register-MMA one, which
    # names the packed input's first, inside the device function's; each
    # reports the failure as its own)
    for schedule, failure, tensor in (
        ("union", helion.exc.InductorLoweringError, "out"),
        ("warp", helion.exc.InternalError, "a"),
    ):
        with (
            patch.object(cute_mma, "grouped_sink_alias_plan", unmarked),
            pytest.raises(
                failure, match=f"no plan of the alias guard guards '{tensor}'"
            ),
        ):
            bound.to_code(_SCHEDULES[schedule])


def test_the_guard_plan_names_the_sizes_of_a_bind_without_static_shapes() -> None:
    """A grouped kernel without static shapes holds its sizes as numbers
    too: its plan reads them when the kernel is bound, and the kernel's key
    holds them. The guard's plan names them; a size that a bind holds as a
    symbol is left to the launch."""
    statements, lhs = _SINKS["either"]
    bound = _bound(statements + "    out = out[:m]\n", lhs, "dynamic")
    env = bound.env
    with env:
        sizes = [cute_mma._trace_constant(env, size) for size in _stored(bound).shape]
        symbol = cute_mma._trace_constant(env, env.create_unbacked_symint())
    assert (sizes, symbol) == ([640, 128], None)
    (plan,) = (
        plan
        for plan in wrapper_plans(bound.to_code(_SCHEDULES["union"]))
        if plan["kind"] == "helion_mma_dag_alias"
    )
    assert plan["compiled_sizes"] == {
        "a": [640, 128],
        "b": [128, 128],
        "offsets": [5],
        "out": [640, 128],
    }
    assert plan["compiled_strides"] == {"out": [128, 1]}


def test_the_row_union_refusal_says_which_output_it_needs() -> None:
    """The dense row union is kept for a bind whose output is not proved
    fresh, behind the launch's guard. An explicit config of such a bind
    that asks for the union with another pid type than its schedule's is
    refused, and the refusal says of the output what the union needs: one
    that is proved fresh or guarded at the launch."""
    _, bound, sources = _guarded_sources("out = _output_for(a)\n")
    assert "helion_mma_dag_alias" in sources["union"]
    config = helion.Config(
        block_sizes=[128, 64, 128], pid_type="flat", **{ROW_UNION_KEY: True}
    )
    with (
        bound.env,
        pytest.raises(
            InvalidConfig,
            match="a contiguous output that is proved fresh or guarded at the launch",
        ),
    ):
        bound.config_spec.normalized_config(config)


# Launches of the bound kernel with other tensors than its bind's: what is
# launched for the packed input, the shared matrix and the offsets of the
# bind, and the guard's verdict, the same under every schedule. A kernel
# reads the tensors that it loads by the sizes of its trace and computes with
# the element types of its operands, and it indexes by the offsets, whose
# elements every schedule loads by the launch's width, as signed numbers, and
# converts to the type of its trace: a narrower signed type is launched, and
# a wider one or an unsigned one is refused, whatever values the launch holds
# (the unsigned table here is read as 0, 64, -128, -64 and -1).
_OTHER_TENSORS = {
    "fewer rows": (
        lambda a, b, offsets: (a[:128], b, offsets),
        ("a", "size", 128, 256),
    ),
    "more rows": (
        lambda a, b, offsets: (torch.cat([a, a[:64]]), b, offsets),
        ("a", "size", 320, 256),
    ),
    "more offsets": (
        lambda a, b, offsets: (a, b, torch.cat([offsets, offsets[-1:]])),
        ("offsets", "size", 6, 5),
    ),
    "offsets of 64 bits": (
        lambda a, b, offsets: (a, b, offsets.to(torch.int64)),
        ("offsets", "element type", "torch.int64", "torch.int32"),
    ),
    "offsets of 32 unsigned bits": (
        lambda a, b, offsets: (a, b, offsets.to(torch.uint32)),
        ("offsets", "element type", "torch.uint32", "torch.int32"),
    ),
    "offsets of 16 bits": (lambda a, b, offsets: (a, b, offsets.to(torch.int16)), None),
    "offsets of 8 unsigned bits": (
        lambda a, b, offsets: (
            a,
            b,
            torch.tensor([0, 64, 128, 192, 255], dtype=torch.uint8),
        ),
        ("offsets", "element type", "torch.uint8", "torch.int32"),
    ),
    "offsets of floats": (
        lambda a, b, offsets: (a, b, offsets.to(torch.float32)),
        ("offsets", "element type", "torch.float32", "torch.int32"),
    ),
    "input of half floats": (
        lambda a, b, offsets: (a.to(torch.float16), b, offsets),
        ("a", "element type", "torch.float16", "torch.bfloat16"),
    ),
    "matrix of integers": (
        lambda a, b, offsets: (a, b.to(torch.int16), offsets),
        ("b", "element type", "torch.int16", "torch.bfloat16"),
    ),
}


# What the launcher says of the offsets of a device worklist where they have
# another element type than the bind's. The worklist of ``_SCHEDULES`` is one
# that the bind had: its plan names no type for its layout, so no launch is
# held to one, and the worklist's own check speaks alone, which takes 32-bit
# and 64-bit layouts. None: the launch goes on.
_WORKLIST_OFFSETS = {
    "offsets of 64 bits": None,
    "offsets of 32 unsigned bits": "layout must be int32 or int64",
    "offsets of 16 bits": "layout must be int32 or int64",
    "offsets of 8 unsigned bits": "layout must be int32 or int64",
    "offsets of floats": "layout must be int32 or int64",
}


class _OnDevice(torch.Tensor):
    """A host tensor that reports itself on a device."""

    @property
    def device(self) -> torch.device:  # type: ignore[override]
        return torch.device("cuda")


def _worklist_offsets_verdict(source: str, offsets: torch.Tensor) -> str | None:
    """The launcher's refusal of ``offsets`` for the device worklist of
    ``source``, by the worklist's own check, or None where it takes them.
    The plan names no type for the layout, and no launch is held to one."""
    plans = wrapper_plans(source)
    (plan,) = (
        plan for plan in plans if plan["kind"] == "tcgen05_grouped_static_persistent"
    )
    assert "device_layout_dtype" not in plan
    assert CuteLaunchDescriptor.of(plans).held_layouts == ()
    position = plan["layout_idx"]
    arguments: list[object] = [None] * (position + 1)
    arguments[position] = offsets.as_subclass(_OnDevice)
    try:
        launcher._tcgen05_grouped_static_layout_arg(plan, tuple(arguments))
    except BackendUnsupported as refusal:
        return str(refusal)
    return None


@pytest.mark.parametrize("other", list(_OTHER_TENSORS))
def test_the_launch_refuses_other_tensors_than_the_bind(
    other: str, tmp_path: Path
) -> None:
    """The bound kernel is launched with a tensor of other sizes or of
    another element type than it was bound for: the guard refuses the
    launch, where the kernel would read the elements that it was compiled
    for. Offsets are judged by the schedule. Under the two row unions the
    guard holds them to the bind's type or a narrower signed one, which the
    kernel's load and conversion read value by value: offsets of a wider
    type are refused although these hold the bind's values (the kernel
    would convert an entry that 32 bits do not hold to another number), and
    offsets of an unsigned type, of eight bits too (the kernel loads an
    entry as a signed number, 128 as -128). Under the worklist the guard's
    plan names no type for them: the worklist is one that the bind had,
    which no plan holds to the type of its bind (KNOWN_GAPS.md,
    ``cute-grouped-launch-reads-offsets-of-another-integer-type``), so
    64-bit offsets with the bind's values are launched, and the rest is
    refused by the worklist's own check of the type, which takes 32-bit
    and 64-bit layouts (``_WORKLIST_OFFSETS``). Through the kernel object
    no such call reaches that launch: with static shapes the kernel's key
    holds the sizes and the element types, and the other tensor is another
    bind."""
    kernel, bound, sources = _guarded_sources("out = _output_for(a)\n")
    a, b, offsets, select = _layout_operands()
    # (an input without a storage offset: the helper returns an allocation)
    a = a.clone()
    change, expected = _OTHER_TENSORS[other]
    operands = (*change(a, b, offsets), select)
    assert kernel.bind((a, b, offsets, select)) is bound
    assert kernel.specialization_key(operands) != kernel.specialization_key(
        (a, b, offsets, select)
    )
    for schedule in _SCHEDULES:
        verdict = _guard_verdict(sources[schedule], operands, tmp_path)
        if schedule != "worklist" or other not in _WORKLIST_OFFSETS:
            # (the guard holds a row union's offsets to a type and to
            # their size: no plan of these schedules names either for the
            # launcher's own hold)
            held = CuteLaunchDescriptor.of(wrapper_plans(sources[schedule]))
            assert held.held_layouts == () and held.held_offsets == ()
            assert verdict == expected, schedule
            continue
        assert verdict is None
        told = _worklist_offsets_verdict(sources[schedule], operands[2])
        refusal = _WORKLIST_OFFSETS[other]
        assert (told is None) if refusal is None else (refusal in str(told)), told


@pytest.mark.parametrize("schedule", ["union", "warp"])
def test_a_row_union_into_a_fresh_output_is_held_to_its_offsets(
    schedule: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A row union loads one entry of its offsets more than it has groups,
    a count that its text holds, whatever tensor a launch brings. The
    register-MMA row union reaches each entry by the stride of its bind's
    offsets as well, where the dense one reads the stride of the launch.
    Where the launch guards the output, the guard holds the offsets to the
    sizes of the trace
    (``test_the_launch_refuses_other_tensors_than_the_bind``). Into an
    output that is proved fresh there is no such guard, and the plan of
    each row union names the offsets and their sizes (the plan of the dense
    row union's operands; the register-MMA plan, which names their stride
    too): the launcher holds a launch to them ahead of everything it
    builds. Offsets with fewer entries, which the kernel would read past,
    with more, or of another rank are refused. Offsets whose entries lie
    two apart are refused under the register-MMA row union, which would
    load the elements between them, and launched under the dense one. The
    register-MMA plan names the strides of its operands and its output as
    well, which its body holds as literals, and a launch on a tensor of
    other strides is refused. No
    type is named: offsets of another integer type are launched as they
    were (KNOWN_GAPS.md,
    ``cute-grouped-launch-reads-offsets-of-another-integer-type``).

    The launch is the one that the bind's generated host function makes,
    handed to the launcher's own path of a launch that no cache serves,
    with what that path builds and issues stubbed: the two schedules are
    offered at device capability (10, 0) alone, and nothing is launched
    here."""
    source = _own_static_source(schedule)
    plans = wrapper_plans(source)
    assert [plan["kind"] for plan in plans] == {
        "union": ["tcgen05_ab_tma"],
        "warp": ["helion_warp_mma_gemm"],
    }[schedule]
    held = CuteLaunchDescriptor.of(plans)
    assert held.held_layouts == ()
    ((position, sizes, strides),) = held.held_offsets
    assert sizes == (5,)
    assert strides == {"union": None, "warp": (1,)}[schedule]
    path = tmp_path / "generated.py"
    path.write_text(source)
    host = load_generated_module(path)._clipped
    a, b, bound_offsets, select = _layout_operands()
    launches: list[tuple[Any, ...]] = []

    def record(device_kernel: Any, grid: Any, *tensors: Any, **_: object) -> None:
        if len(tensors) > 1:
            # (not the kernel that zeroes the host code's allocation)
            launches.append(tensors)

    host(a, b, bound_offsets, select, _launcher=record)
    (tensors,) = launches
    # The plan's position is the offsets' place in the launch.
    assert tensors[position] is bound_offsets
    launch = marshalled_launch(monkeypatch)

    def launched(offsets: torch.Tensor) -> list[str]:
        return launch(plans, (*tensors[:position], offsets, *tensors[position + 1 :]))

    assert launched(bound_offsets.clone()) == MARSHALLED_STEPS
    for retyped in (torch.int64, torch.int16):
        assert launched(bound_offsets.to(retyped)) == MARSHALLED_STEPS
    for resized in (
        bound_offsets[:4],
        torch.cat([bound_offsets, bound_offsets[-1:]]),
        bound_offsets.view(5, 1),
    ):
        with pytest.raises(
            BackendUnsupported,
            match=re.escape(
                f"argument {position} is {tuple(resized.shape)}, and the "
                "kernel was compiled for (5,)"
            ),
        ):
            launched(resized)
    apart = torch.zeros(9, dtype=torch.int32)[::2]
    assert tuple(apart.shape) == (5,) and apart.stride() == (2,)
    if schedule == "union":
        assert launched(apart) == MARSHALLED_STEPS
        return
    with pytest.raises(
        BackendUnsupported,
        match=re.escape(
            f"argument {position} has (2,), and the kernel was compiled for (1,)"
        ),
    ):
        launched(apart)
    # The body walks the tiles of the bind's extents and addresses its
    # operands and its output by the strides of the bind too, and the plan
    # names each with both: the square weights transposed (the same sizes,
    # base and alignment, the other order) are refused, where the kernel
    # would read them in the bind's order, and so is an A of half the rows
    # at the same
    # strides, where it would load the bind's rows past the tensor's end.
    (plan,) = plans
    named = {
        place: (tuple(sizes), tuple(strides))
        for place, sizes, strides in zip(
            plan["stride_idx"], plan["held_sizes"], plan["held_strides"], strict=True
        )
    }
    assert held.held_strides == tuple(
        (place, *layout, place == plan["out_idx"]) for place, layout in named.items()
    )
    assert plan["held_stored"] == [place == plan["out_idx"] for place in named]
    # The output of a launch has at least the bind's rows: one of fewer,
    # which the kernel would store past, is refused.
    out = plan["out_idx"]
    short = tensors[out][:128]
    assert short.stride() == tensors[out].stride()
    with pytest.raises(
        BackendUnsupported,
        match=re.escape(
            f"argument {out} is (128, 128), and the kernel was compiled for "
            "(256, 128), whose tiles it walks whatever the tensor of a launch "
            "holds (an output may hold more)"
        ),
    ):
        launch(plans, (*tensors[:out], short, *tensors[out + 1 :]))
    for key in ("lhs_idx", "rhs_idx", "out_idx"):
        tensor = tensors[plan[key]]
        assert named[plan[key]] == (tuple(tensor.shape), tensor.stride())
    packed = plan["lhs_idx"]
    assert tuple(tensors[packed].shape) == (256, 128)
    half = tensors[packed][:128]
    assert half.stride() == tensors[packed].stride()
    with pytest.raises(
        BackendUnsupported,
        match=re.escape(
            f"argument {packed} is (128, 128), and the kernel was compiled "
            "for (256, 128)"
        ),
    ):
        launch(plans, (*tensors[:packed], half, *tensors[packed + 1 :]))
    weights = plan["rhs_idx"]
    turned = tensors[weights].T
    assert turned.shape == tensors[weights].shape
    assert turned.data_ptr() == tensors[weights].data_ptr()
    assert turned.stride() == (1, 128) and tensors[weights].stride() == (128, 1)
    with pytest.raises(
        BackendUnsupported,
        match=re.escape(
            f"argument {weights} has (1, 128), and the kernel was compiled for (128, 1)"
        ),
    ):
        launch(plans, (*tensors[:weights], turned, *tensors[weights + 1 :]))
    # A bind whose offsets lie two apart compiles that stride: a launch on
    # a view whose entries lie side by side is refused, where the kernel
    # would load every second element of the view's storage.
    statements, lhs = _SINKS["own"]
    spaced = _bound(statements, lhs, "static", offsets=apart)
    spaced_plans = wrapper_plans(spaced.to_code(_SCHEDULES["warp"]))
    ((spaced_position, sizes, strides),) = CuteLaunchDescriptor.of(
        spaced_plans
    ).held_offsets
    assert (spaced_position, sizes, strides) == (position, (5,), (2,))
    beside = torch.zeros(9, dtype=torch.int64)[:5]
    with pytest.raises(
        BackendUnsupported,
        match=re.escape(
            f"argument {position} has (1,), and the kernel was compiled for (2,)"
        ),
    ):
        launch(spaced_plans, (*tensors[:position], beside, *tensors[position + 1 :]))
    assert (
        launch(spaced_plans, (*tensors[:position], apart, *tensors[position + 1 :]))
        == MARSHALLED_STEPS
    )


def test_a_stride_that_addresses_nothing_is_not_held() -> None:
    """The strides that a register-MMA GEMM's plan names are compared where
    they address an element: the stride of a dimension of fewer than two
    elements addresses nothing, so a bias row of one row that a launch
    brings expanded, or restrided along that dimension, is launched as the
    bind's is. Its other stride and its sizes are held. Stored, the row may
    be one of several rows of a launch (the kernel stores the bind's one),
    and the stride of that dimension is still not compared: the bind's
    extent has no second element."""
    kernel = SimpleNamespace(
        _helion_cute_wrapper_plans=[
            {
                "kind": "helion_warp_mma_gemm",
                "stride_idx": [0],
                "held_sizes": [[1, 8]],
                "held_strides": [[8, 1]],
                "held_stored": [False],
            }
        ]
    )
    stored = SimpleNamespace(
        _helion_cute_wrapper_plans=[
            {**kernel._helion_cute_wrapper_plans[0], "held_stored": [True]}
        ]
    )
    for more in (torch.zeros(2, 8), torch.zeros(2, 16)[:, :8]):
        launcher._validate_held_layouts(stored, (more,))
    with pytest.raises(BackendUnsupported, match=re.escape("is (1, 4)")):
        launcher._validate_held_layouts(stored, (torch.zeros(1, 4),))
    with pytest.raises(BackendUnsupported, match=re.escape("has (16, 2)")):
        launcher._validate_held_layouts(stored, (torch.zeros(2, 16)[:, ::2],))
    row = torch.zeros(1, 8)
    assert row.stride() == (8, 1)
    for same in (
        row,
        torch.zeros(8).expand(1, 8),
        row.as_strided((1, 8), (0, 1)),
    ):
        launcher._validate_held_layouts(kernel, (same,))
    with pytest.raises(BackendUnsupported, match=re.escape("has (16, 2)")):
        launcher._validate_held_layouts(kernel, (torch.zeros(1, 16)[:, ::2],))
    with pytest.raises(BackendUnsupported, match=re.escape("is (2, 8)")):
        launcher._validate_held_layouts(kernel, (torch.zeros(2, 8),))
    with pytest.raises(BackendUnsupported, match=re.escape("is (8,)")):
        launcher._validate_held_layouts(kernel, (torch.zeros(8),))


@pytest.mark.parametrize("shapes", ["static", "dynamic"])
def test_a_call_with_other_tensors_runs_another_bind(shapes: str) -> None:
    """No call launches a bind's code with other tensors than the bind's,
    with static shapes or without: the kernel object keys its binds by the
    tensors' element types, sizes and strides, and a bound kernel that is
    called asks the kernel for the bind of the call's tensors and runs
    that one. So the launches of ``_OTHER_TENSORS`` are made by nothing
    but a bind's generated host code that a caller of its own hands other
    tensors."""
    if shapes == "static":
        kernel, bound, _ = _guarded_sources("out = _output_for(a)\n")
        a, b, offsets, select = _layout_operands()
    else:
        statements, lhs = _SINKS["either"]
        bound = _bound(statements + "    out = out[:m]\n", lhs, "dynamic")
        kernel = bound.kernel
        a = torch.empty((640, 128), dtype=torch.bfloat16)
        b = torch.empty((128, 128), dtype=torch.bfloat16)
        offsets, select = torch.arange(5, dtype=torch.int32) * 160, 1
    assert kernel.bind((a, b, offsets, select)) is bound
    ran: list[str] = []
    with contextlib.ExitStack() as stack:
        stack.enter_context(
            patch.object(bound, "_run", lambda *_: ran.append("the bind"))
        )
        bound(a, b, offsets, select)
        for other in ("more rows", "offsets of 64 bits"):
            operands = (*_OTHER_TENSORS[other][0](a, b, offsets), select)
            another = kernel.bind(operands)
            assert another is not bound
            stack.enter_context(
                patch.object(another, "_run", lambda *_: ran.append("another bind"))
            )
            bound(*operands)
            kernel(*operands)
    assert ran == ["the bind", *["another bind"] * 4]


def test_the_layout_check_compares_what_addresses() -> None:
    """A stride that addresses nothing is not compared (that of a dimension
    of one element, every stride of a tensor without elements), a size of
    zero is a size like another, a size that the plan leaves to the launch
    is not compared, and the element type is compared where the plan names
    one, ahead of the sizes."""
    plan = {
        "kind": "helion_mma_dag_alias",
        "tensor_names": ["empty", "read", "out"],
        "stored": [False, False, True],
        "tensor_idx": [0, 1, 2],
        "compiled_dtypes": {"read": "torch.float32", "out": "torch.float32"},
        "compiled_sizes": {"empty": [0, 8], "read": [None, 1], "out": [4, 1]},
        "compiled_strides": {"empty": [8, 1], "read": [1, 1], "out": [1, 1]},
    }
    empty = torch.empty(0, 8).as_strided((0, 8), (3, 5))
    read = torch.zeros(6, 3)[:, :1]
    out = torch.zeros(4, 7)[:, 2:3]
    # (the read has six rows where the plan names none and a stride of three,
    # which is compared; the output's column stride is of one element)
    assert read.stride() == (3, 1) and out.stride() == (7, 1)
    with pytest.raises(BackendUnsupported, match="'read' has the stride 3 in dim"):
        MmaDagAliasGuard(plan, (empty, read, out))
    plan["compiled_strides"]["read"] = [3, 9]
    with pytest.raises(BackendUnsupported, match="'out' has the stride 7 in dim"):
        MmaDagAliasGuard(plan, (empty, read, out))
    plan["compiled_strides"]["out"] = [7, 9]
    guard = MmaDagAliasGuard(plan, (empty, read, out))
    assert guard.names == ("read", "out")
    guard.check((empty, read, out))
    with pytest.raises(BackendUnsupported, match="'empty' has the size 2 in dim"):
        MmaDagAliasGuard(plan, (torch.zeros(2, 8), read, out))
    with pytest.raises(BackendUnsupported, match="'read' has the size 2 in dim"):
        MmaDagAliasGuard(plan, (empty, torch.zeros(6, 6)[:, ::3], out))
    with pytest.raises(BackendUnsupported, match="'out' has 1 dimensions"):
        MmaDagAliasGuard(plan, (empty, read, torch.zeros(4)))
    # (the plan names no element type for the empty tensor; an output of
    # integers as wide as its elements is refused as one of another width
    # is, whose other size is not reached)
    MmaDagAliasGuard(plan, (empty.to(torch.int8), read, out))
    for other in (
        torch.zeros(4, 7, dtype=torch.int32)[:, 2:3],
        torch.zeros(2, 1, dtype=torch.float16),
    ):
        with pytest.raises(
            BackendUnsupported,
            match=rf"'out' has the element type {other.dtype} at this launch, and "
            r"its kernel was compiled for torch.float32",
        ):
            MmaDagAliasGuard(plan, (empty, read, other))


def test_the_layout_check_takes_spare_elements_and_reads_narrower_signed_values() -> (
    None
):
    """The stored tensor may have more elements than the compiled size in a
    dimension, and not fewer, where a loaded tensor has the compiled sizes.
    A loaded tensor of integers, which a kernel indexes by, may have a
    signed type that is narrower than its signed compiled type: the kernel
    reads each of its values right, and runs the source's arithmetic in the
    compiled type (the int16 offsets -32768 and 256 are taken, whose
    difference wraps in int16 and is 33024 in the kernel). A wider type, an
    unsigned type of any width other than the compiled one and a signed one
    under an unsigned compiled type are refused, whatever values the launch
    holds (here zeros), and a stored tensor has the compiled type."""
    plan = {
        "kind": "helion_mma_dag_alias",
        "tensor_names": ["index", "out"],
        "stored": [False, True],
        "tensor_idx": [0, 1],
        "compiled_dtypes": {"index": "torch.int32", "out": "torch.int32"},
        "compiled_sizes": {"index": [5], "out": [4, 8]},
    }
    index = torch.zeros(5, dtype=torch.int32)
    out = torch.zeros((4, 8), dtype=torch.int32)
    for rows, columns in ((6, 8), (4, 9), (6, 9)):
        more = torch.zeros((rows, columns), dtype=torch.int32)
        guard = MmaDagAliasGuard(plan, (index, more))
        # (the guard measures the whole output of the launch)
        assert guard.spans == (20, 4 * rows * columns)
    for rows, columns, dim in ((3, 8, 0), (6, 7, 1)):
        fewer = torch.zeros((rows, columns), dtype=torch.int32)
        with pytest.raises(
            BackendUnsupported,
            match=rf"'out' has the size {fewer.shape[dim]} in dimension {dim} at "
            rf"this launch, fewer than the size {plan['compiled_sizes']['out'][dim]} "
            "of its trace, which its kernel writes",
        ):
            MmaDagAliasGuard(plan, (index, fewer))
    for elements in (4, 6):
        with pytest.raises(BackendUnsupported, match="'index' has the size"):
            MmaDagAliasGuard(plan, (torch.zeros(elements, dtype=torch.int32), out))
    # The compiled type of the index, the launch's types that a kernel reads
    # every value of, and those that it does not.
    held = {
        torch.int32: (
            (torch.int16, torch.int8),
            (
                torch.int64,
                torch.uint8,
                torch.uint16,
                torch.uint32,
                torch.uint64,
                torch.float32,
                torch.bool,
            ),
        ),
        torch.int64: (
            (torch.int32, torch.int8),
            (torch.uint8, torch.uint32, torch.uint64, torch.float64),
        ),
        torch.uint16: (
            (),
            (torch.uint8, torch.int8, torch.int16, torch.uint32, torch.int32),
        ),
    }
    for compiled, (taken, refused) in held.items():
        plan["compiled_dtypes"]["index"] = str(compiled)
        for launched in taken:
            MmaDagAliasGuard(plan, (index.to(launched), out))
        for launched in refused:
            with pytest.raises(
                BackendUnsupported,
                match=rf"'index' has the element type {launched} at this launch, "
                rf"and its kernel was compiled for {compiled},",
            ):
                MmaDagAliasGuard(plan, (index.to(launched), out))
    plan["compiled_dtypes"]["index"] = "torch.int32"
    wrapping = torch.tensor([-32768, 256, 256, 256, 256], dtype=torch.int16)
    # The contract of a launch with a layout of another type: its entries
    # convert exactly and the arithmetic is the bind's. The first count of
    # these offsets is -32512 in their own type and 33024 in the bind's,
    # and the guard takes them unread.
    assert (wrapping[1] - wrapping[0]).item() == -32512
    as_bound = wrapping.to(torch.int32)
    assert (as_bound[1] - as_bound[0]).item() == 33024
    MmaDagAliasGuard(plan, (wrapping, out))
    with pytest.raises(
        BackendUnsupported, match="'out' has the element type torch.int16 at this"
    ):
        MmaDagAliasGuard(plan, (index, out.to(torch.int16)))


def test_a_changed_owner_of_a_selection_is_a_storage_change() -> None:
    """An owner of a selection that no longer has the storage recorded for
    it sets the answer where the trace looks at the selections' records,
    however the owner came by the other storage: here outside every call
    that the trace compares."""
    env = _bound(_SINKS["either"][0], "a", "static").env
    assert not env.host_changed_tensor_storage
    owner = next(
        tensor
        for owners in env._joined_tensor_storage_owners.values()
        for tensor, _recorded in owners
        if tensor.ndim == 2
    )
    packed = next(tensor for tensor in env.input_sources if tensor.shape == owner.shape)
    owner.set_(packed)
    env._invalidate_mutated_tensor_storage_joins()
    assert env.host_changed_tensor_storage
