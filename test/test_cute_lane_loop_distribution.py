"""GPU-free codegen coverage for CuTe lane-loop distribution.

``DeviceGridState.wrap_body`` used to nest every synthetic lane loop of a
root body around the whole body, so ``concat2d_dim1_simple``'s copy of ``x``
ran once per lane of ``y``'s slice (and vice versa).  Statements now live
inside only the lane loops whose coordinates they depend on.  When the
transform cannot place a statement, the full nest stays only if it is exact:
a nest that would repeat a lane-invariant memory access around per-lane
accesses of its tensor is rejected instead.  Whether an access repeats is
decided by the values it reads, not by the loops the structure places it in: a
partial tile's masks tie every access to every loop, and a device loop's lane
loops are built around its body before the body exists (that nest is checked
the same way, and redistributed like a root body when it is inexact).  A
placement is checked like the nest it
replaces: an inner loop nested inside an outer one (by its hoisted packets, or
because a statement needs both and each loop is materialized once) runs its
statements inside the outer loop whether or not their values change with it.
A ``tile.begin`` access carries no lane mask, so on a partial tile it is
placed as on a full one.  The nest is then checked across threads: two
accesses of one tensor that threads sharing a tile axis could reorder (a
``tile.begin`` read on every thread beside the owner's per-lane store) get a
block-wide barrier between them, or reject the config when that barrier
would sit in a branch.
"""

from __future__ import annotations

import ast
import collections
import contextlib
import copy
import dataclasses
import gc
import itertools
import logging
import math
import re
import textwrap
from typing import TYPE_CHECKING
from typing import cast
from unittest.mock import patch

import numpy as np
import pytest
import sympy
import torch

from test.test_cute_scan_lowering import _segment_args
from test.test_cute_scan_lowering import _segment_scan
from test.test_cute_scan_lowering import _segment_scan_reverse

import helion
from helion import exc
from helion._compiler.ast_read_writes import HELION_ACCESS_REGIONS_ATTR
from helion._compiler.ast_read_writes import HELION_ATOMIC_UNIFORM_LANES_ATTR
from helion._compiler.ast_read_writes import HELION_LANE_LOOP_VAR_ATTR
from helion._compiler.ast_read_writes import HELION_RAW_BARRIER_TENSORS_ATTR
from helion._compiler.ast_read_writes import HELION_UNORDERED_STORES_ATTR
from helion._compiler.ast_read_writes import HELION_VEC_LANE_OF_ATTR
from helion._compiler.ast_read_writes import ReadWrites
from helion._compiler.cute import cute_reshape
from helion._compiler.cute._ast_pass_utils import is_vloop
from helion._compiler.cute.address_maps import _FLOOR_DIVIDE
from helion._compiler.cute.address_maps import _MODULO
from helion._compiler.cute.address_maps import AddressMaps
from helion._compiler.cute.address_maps import _is_digit_of
from helion._compiler.cute.address_maps import _tighter
from helion._compiler.cute.address_maps import thread_symbol
from helion._compiler.cute.address_maps import uniform_symbol
from helion._compiler.cute.address_maps import whole_quantities
from helion._compiler.cute.block_uniform import block_uniform
from helion._compiler.cute.lane_loops import barriers as lane_barriers
from helion._compiler.cute.lane_loops import placement as lane_placement
from helion._compiler.cute.lane_loops import root_passes as lane_root_passes
from helion._compiler.cute.lane_loops import statements as lane_statements
from helion._compiler.cute.lane_loops.barriers import add_thread_barriers
from helion._compiler.cute.lane_loops.markers import HELION_LANE_KEPT_ATTR
from helion._compiler.cute.lane_loops.markers import _create_lane_loop
from helion._compiler.cute.lane_loops.markers import _lane_reduce_marker_expr
from helion._compiler.cute.lane_loops.placement import check_full_nest
from helion._compiler.cute.lane_loops.placement import place_kept_lane_loops
from helion._compiler.cute.lane_loops.placement import place_register_tile_accesses
from helion._compiler.cute.lane_loops.statements import LOGGER_NAME
from helion._compiler.cute.lane_loops.statements import LanePlacement
from helion._compiler.cute.lane_loops.statements import LaneScope
from helion._compiler.cute.lane_loops.statements import _access_addresses
from helion._compiler.cute.lane_loops.statements import _analyze
from helion._compiler.cute.lane_loops.statements import _assigns_a_collective_reduce
from helion._compiler.cute.lane_loops.statements import _is_packet_call
from helion._compiler.cute.lane_loops.statements import _packets
from helion._compiler.cute.lane_loops.statements import _tensor_mentions
from helion._compiler.cute.lane_loops.statements import read_placeholders
from helion._compiler.cute.split_exchange import _collect_definitions
from helion._compiler.cute.split_exchange import _IndexEvaluator
from helion._compiler.device_ir import ReductionLoopGraphInfo
from helion._testing import DEVICE
from helion._testing import code_and_output
from helion._testing import cpu_render_target
from helion._testing import default_cute_mma_support
from helion._testing import import_example
from helion._testing import patch_cute_mma_support
from helion._testing import skipIfNotCUDA
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import is_barrier
from helion._testing.cute_codegen import mock_cuda_unavailable
from helion._testing.cute_codegen import smem_allocations
from helion._testing.cute_thread_model import execute_thread_program
from helion._testing.cute_thread_simulator import execute_pointwise_thread_program
import helion.language as hl
from helion.language import _tracing_ops

concat2d_dim1_simple = import_example("concatenate").concat2d_dim1_simple

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Collection
    from collections.abc import Iterable
    from collections.abc import Sequence

pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["cute"])]

# How a thread converts a bool that it computed to the byte of its view.
_OWN_BYTE = "cutlass.Uint8(1) if "


def _generate(kernel: object, args: tuple[object, ...], **config: object) -> str:
    with mock_cuda_unavailable():
        bound = cpu_bind(kernel, args)
        return bound.to_code(helion.Config.from_dict(config))


def _kernel_function(code: str) -> ast.FunctionDef:
    for node in ast.walk(ast.parse(code)):
        if isinstance(node, ast.FunctionDef) and node.name.startswith("_helion_"):
            return node
    raise AssertionError(code)


def _loops(node: ast.AST, prefix: str) -> list[ast.For]:
    return [
        child
        for child in ast.walk(node)
        if isinstance(child, ast.For)
        and isinstance(child.target, ast.Name)
        and child.target.id.startswith(prefix)
    ]


def _pointer(tensor: str, *terms: str) -> str:
    """The codegen's pointer arithmetic for an element of ``tensor`` at ``terms``."""
    return (
        f"({tensor}.iterator + "
        + " + ".join(
            f"cutlass.Int32({term}) * cutlass.Int32({tensor}.layout.stride[{dim}])"
            for dim, term in enumerate(terms)
        )
        + ")"
    )


def _atomic_add(tensor: str, index: str) -> str:
    return (
        f"cute.arch.atomic_add(({tensor}.iterator + cute.crd2idx(({index},), "
        f"{tensor}.layout)).llvm_ptr, val=1.0, sem='relaxed')"
    )


def _accesses(node: ast.AST, tensor: str) -> bool:
    return any(
        isinstance(child, ast.Attribute)
        and child.attr == "iterator"
        and isinstance(child.value, ast.Name)
        and child.value.id == tensor
        for child in ast.walk(node)
    )


def _simple_kernel() -> object:
    return helion.kernel(
        concat2d_dim1_simple.fn,
        backend="cute",
        static_shapes=True,
        autotune_effort="none",
    )


def test_rolled_slice_copy_leaves_the_other_slices_lane_loop() -> None:
    # A study's winning config, but for packets of ``y``: ``x``'s 512-wide slice is a
    # rolled reduction (4 threads, chunk 256) and ``y``'s 768-wide slice a
    # persistent one (32 threads x 32 synthetic lanes).
    args = (torch.empty((2048, 512)), torch.empty((2048, 768)))
    code = _generate(
        _simple_kernel(),
        args,
        block_sizes=[1],
        num_threads=[0, 4, 32],
        reduction_loops=[256],
        cute_vector_widths=[4, 1, 8],
        cute_lane_layouts=["blocked", "blocked", "blocked"],
    )
    function = _kernel_function(code)
    (lane_loop,) = _loops(function, "synthetic_lane_2")
    (rolled_loop,) = _loops(function, "roffset_1")
    # The x copy is a top-level statement that precedes y's lane loop ...
    assert rolled_loop in function.body and lane_loop in function.body, code
    assert function.body.index(rolled_loop) < function.body.index(lane_loop)
    # ... and y's lane loop only touches y and out.
    assert not _accesses(lane_loop, "x"), ast.unparse(lane_loop)
    assert _accesses(lane_loop, "y") and _accesses(lane_loop, "out")


def test_two_persistent_slices_become_sibling_lane_loops() -> None:
    args = (torch.empty((2048, 512)), torch.empty((2048, 768)))
    code = _generate(
        _simple_kernel(),
        args,
        block_sizes=[1],
        num_threads=[0, 32, 32],
        reduction_loops=[None],
        cute_vector_widths=[1, 1, 1],
    )
    function = _kernel_function(code)
    (x_loop,) = _loops(function, "synthetic_lane_1")
    (y_loop,) = _loops(function, "synthetic_lane_2")
    assert x_loop in function.body and y_loop in function.body, code
    assert function.body.index(x_loop) < function.body.index(y_loop)
    assert _accesses(x_loop, "x") and not _accesses(x_loop, "y")
    assert _accesses(y_loop, "y") and not _accesses(y_loop, "x")
    assert not _loops(x_loop, "synthetic_lane_2") and not _loops(
        y_loop, "synthetic_lane_1"
    )


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _atomic_then_copy(
    x: torch.Tensor, y: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    acc = torch.zeros_like(x)
    out = torch.empty_like(y)
    for tile_m in hl.tile(x.size(0)):
        hl.atomic_add(acc, [tile_m, slice(None)], x[tile_m, :])
        out[tile_m, :] = y[tile_m, :]
    return acc, out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _atomic_into_the_copied_tensor(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.zeros(
        [x.size(0), x.size(1) + y.size(1)], dtype=x.dtype, device=x.device
    )
    n1 = x.size(1)
    for tile_m in hl.tile(x.size(0)):
        hl.atomic_add(out, [tile_m, slice(None, n1)], x[tile_m, :])
        out[tile_m, n1:] = y[tile_m, :]
    return out


_TWO_SLICE_CONFIG = {
    "block_sizes": [1],
    "num_threads": [0, 32, 32],
    "reduction_loops": [None],
    "cute_vector_widths": [1, 1, 1],
}


def test_per_lane_atomic_and_copy_become_sibling_lane_loops() -> None:
    # The atomic accumulates x's slice per lane of x's loop and reads nothing
    # of y's loop; placed like a store, it leaves the loop it does not depend
    # on instead of pinning the full nest, so neither statement repeats per
    # lane of the other's slice.
    args = (torch.empty((64, 512)), torch.empty((64, 768)))
    code = _generate(_atomic_then_copy, args, **_TWO_SLICE_CONFIG)
    function = _kernel_function(code)
    (x_loop,) = _loops(function, "synthetic_lane_1")
    (y_loop,) = _loops(function, "synthetic_lane_2")
    assert x_loop in function.body and y_loop in function.body, code
    assert function.body.index(x_loop) < function.body.index(y_loop)
    assert _accesses(x_loop, "acc") and not _accesses(y_loop, "acc")
    assert _accesses(y_loop, "out") and not _accesses(x_loop, "out")
    assert "atomic_add" in ast.unparse(x_loop)
    assert "atomic_add" not in ast.unparse(y_loop)


def test_per_lane_atomic_into_the_copied_tensor_keeps_the_copy_after_its_loop() -> None:
    # The atomic and the copy write disjoint slices of one tensor.  The
    # transform cannot tell the slices apart, so the copy keeps its place
    # after the atomic's loop; both still run once per lane of their own
    # slice.
    args = (torch.empty((64, 512)), torch.empty((64, 768)))
    code = _generate(_atomic_into_the_copied_tensor, args, **_TWO_SLICE_CONFIG)
    function = _kernel_function(code)
    (x_loop,) = _loops(function, "synthetic_lane_1")
    (y_loop,) = _loops(function, "synthetic_lane_2")
    assert x_loop in function.body and y_loop in function.body, code
    assert function.body.index(x_loop) < function.body.index(y_loop)
    assert _accesses(x_loop, "out") and _accesses(y_loop, "out")
    assert "atomic_add" in ast.unparse(x_loop)
    assert "atomic_add" not in ast.unparse(y_loop)


@pytest.mark.parametrize("vec_width", [1, 4])
def test_single_slice_body_is_unchanged(
    vec_width: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    # One lane loop that every statement depends on: nothing to distribute,
    # and the emitted code is exactly the code of the plain full nest.
    @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
    def multiply_rows(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        for tile_m in hl.tile(x.size(0)):
            out[tile_m, :] = x[tile_m, :] * y[tile_m, :]
        return out

    args = (torch.empty((64, 1024)), torch.empty((64, 1024)))
    config = {
        "block_sizes": [1],
        "num_threads": [0, 256],
        "reduction_loops": [None],
        "cute_vector_widths": [1, vec_width],
    }
    code = _generate(multiply_rows, args, **config)
    function = _kernel_function(code)
    (lane_loop,) = _loops(function, "synthetic_lane_1")
    assert _accesses(lane_loop, "x") and _accesses(lane_loop, "out"), code
    monkeypatch.setattr(
        lane_placement,
        "distribute_lane_loops",
        lambda body, scopes, **kwargs: None,
    )
    assert _generate(multiply_rows, args, **config) == code


def test_lane_invariant_constant_leaves_a_single_lane_loop() -> None:
    # A scalar the body binds without reading a lane coordinate is bound once,
    # before the loop, instead of once per lane.
    @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
    def scale_rows(x: torch.Tensor) -> torch.Tensor:
        out = torch.empty_like(x)
        for tile_m in hl.tile(x.size(0)):
            out[tile_m, :] = x[tile_m, :] * 2.0
        return out

    code = _generate(
        scale_rows,
        (torch.empty((64, 1024)),),
        block_sizes=[1],
        num_threads=[0, 256],
        reduction_loops=[None],
        cute_vector_widths=[1, 4],
    )
    function = _kernel_function(code)
    (lane_loop,) = _loops(function, "synthetic_lane_1")
    constants = [
        stmt
        for stmt in function.body[: function.body.index(lane_loop)]
        if isinstance(stmt, ast.Assign) and ast.unparse(stmt.value) == "2.0"
    ]
    assert len(constants) == 1, code
    assert "2.0" not in ast.unparse(lane_loop)
    assert _accesses(lane_loop, "x") and _accesses(lane_loop, "out"), code


def _defined_before_use(function: ast.FunctionDef) -> None:
    """Every locally assigned name is bound before each read, in an enclosing scope.

    The DSL lowers builtin ``range`` loops to region functions that only carry
    out names bound before the loop, so a name assigned inside such a loop is
    not visible after it.  A ``cutlass.range_constexpr`` loop stays a Python
    loop, whose bindings persist.
    """
    assigned = {
        node.id
        for node in ast.walk(function)
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store)
    }

    def reads(node: ast.AST) -> set[str]:
        return {
            child.id
            for child in ast.walk(node)
            if isinstance(child, ast.Name) and isinstance(child.ctx, ast.Load)
        }

    def writes(node: ast.AST) -> set[str]:
        return {
            child.id
            for child in ast.walk(node)
            if isinstance(child, ast.Name) and isinstance(child.ctx, ast.Store)
        }

    def check(body: list[ast.stmt], bound: set[str]) -> set[str]:
        for stmt in body:
            if isinstance(stmt, ast.For):
                unbound = (reads(stmt.iter) & assigned) - bound
                assert not unbound, (unbound, ast.unparse(stmt))
                inner = check(stmt.body, bound | writes(stmt.target))
                if isinstance(stmt.iter, ast.Call) and (
                    ast.unparse(stmt.iter.func) == "cutlass.range_constexpr"
                ):
                    bound = inner
            elif isinstance(stmt, ast.If):
                unbound = (reads(stmt.test) & assigned) - bound
                assert not unbound, (unbound, ast.unparse(stmt))
                bound = check(stmt.body, set(bound)) & check(stmt.orelse, set(bound))
            else:
                unbound = (reads(stmt) & assigned) - bound
                assert not unbound, (unbound, ast.unparse(stmt))
                bound = bound | writes(stmt)
        return bound

    check(function.body, {arg.arg for arg in function.args.args})


_ROW_CONFIG = {
    "block_sizes": [1, 1024],
    "num_threads": [0, 256],
    "cute_vector_widths": [1, 4],
}
# Four rows per thread around the vector lane loop: two live lane loops.
_NESTED_CONFIG = {
    "block_sizes": [4, 256],
    "num_threads": [1, 64],
    "cute_vector_widths": [1, 4],
}
# A thread-owned leading axis, a plain lane loop and the vector lane loop.
_NESTED_3D_CONFIG = {
    "block_sizes": [2, 4, 256],
    "num_threads": [2, 1, 64],
    "cute_vector_widths": [1, 1, 4],
}
_CONFIG_IDS = ["one_loop", "two_loops", "three_dims"]


def _vector_lane(function: ast.FunctionDef) -> tuple[ast.For, str]:
    """The lane loop holding the constexpr V-loop, and its axis suffix."""
    (vloop,) = _loops(function, "vec_lane_")
    (loop,) = [
        loop
        for loop in _loops(function, "lane_")
        if any(stmt is vloop for stmt in loop.body)
    ]
    assert isinstance(vloop.target, ast.Name)
    return loop, vloop.target.id.removeprefix("vec_lane_")


def _around(
    function: ast.FunctionDef, loop: ast.For
) -> tuple[list[ast.stmt], list[ast.stmt]]:
    """Statements emitted before and after ``loop`` at every enclosing level."""
    before: list[ast.stmt] = []
    after: list[ast.stmt] = []
    body: list[ast.stmt] = function.body
    while True:
        (position,) = [
            index
            for index, stmt in enumerate(body)
            if stmt is loop or any(node is loop for node in ast.walk(stmt))
        ]
        before.extend(body[:position])
        after.extend(body[position + 1 :])
        if body[position] is loop:
            return before, after
        parent = body[position]
        assert isinstance(parent, ast.For), ast.unparse(parent)
        body = parent.body


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _gather_and_echo(
    idx: torch.Tensor, w: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    out = torch.empty([idx.size(0), w.size(1)], dtype=w.dtype, device=w.device)
    echo = torch.empty([idx.size(0)], dtype=idx.dtype, device=idx.device)
    for tile0, tile1 in hl.tile(out.size()):
        rows = idx[tile0]
        echo[tile0] = rows
        out[tile0, tile1] = w[rows, tile1]
    return out, echo


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _gather_and_echo_3d(
    idx: torch.Tensor, w: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    out = torch.empty(
        [idx.size(0), w.size(1), w.size(2)], dtype=w.dtype, device=w.device
    )
    echo = torch.empty([idx.size(0)], dtype=idx.dtype, device=idx.device)
    for tile0, tile1, tile2 in hl.tile(out.size()):
        rows = idx[tile0]
        echo[tile0] = rows
        out[tile0, tile1, tile2] = w[rows, tile1, tile2]
    return out, echo


_GATHER_CASES = [
    (
        _gather_and_echo,
        (torch.zeros((8,), dtype=torch.int64), torch.empty((16, 1024))),
        _ROW_CONFIG,
    ),
    (
        _gather_and_echo,
        (torch.zeros((8,), dtype=torch.int64), torch.empty((16, 1024))),
        _NESTED_CONFIG,
    ),
    (
        _gather_and_echo_3d,
        (torch.zeros((4,), dtype=torch.int64), torch.empty((16, 4, 256))),
        _NESTED_3D_CONFIG,
    ),
]


@pytest.mark.parametrize(("kernel", "args", "config"), _GATHER_CASES, ids=_CONFIG_IDS)
def test_gathered_row_read_twice_is_bound_before_the_packet_loop(
    kernel: object, args: tuple[torch.Tensor, ...], config: dict[str, object]
) -> None:
    # The gathered row index feeds the packet load hoisted into the vector
    # lane loop and an echo store that does not depend on that lane.  Both
    # the index load and the echo run once, before the loop (inside the row
    # lane loop when there is one); the packet inside reads the index.
    code = _generate(kernel, args, **config)
    function = _kernel_function(code)
    _defined_before_use(function)
    lane_loop, axis = _vector_lane(function)
    prefix, _ = _around(function, lane_loop)
    assert any(_accesses(stmt, "idx") for stmt in prefix), code
    assert any(_accesses(stmt, "echo") for stmt in prefix), code
    assert not _accesses(lane_loop, "idx") and not _accesses(lane_loop, "echo")
    packet = f"_tile_unroll_vec_{axis}_0 = cute.arch.load(w.iterator"
    assert packet in ast.unparse(lane_loop), code


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _row_flag_and_count(
    x: torch.Tensor, flags: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    out = torch.empty_like(x)
    cnt = torch.empty_like(flags)
    for tile0, tile1 in hl.tile(out.size()):
        f = flags[tile0]
        out[tile0, tile1] = hl.load(x, [tile0, tile1], extra_mask=(f > 0)[:, None])
        cnt[tile0] = f + 1
    return out, cnt


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _row_flag_and_count_3d(
    x: torch.Tensor, flags: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    out = torch.empty_like(x)
    cnt = torch.empty_like(flags)
    for tile0, tile1, tile2 in hl.tile(out.size()):
        f = flags[tile0]
        out[tile0, tile1, tile2] = hl.load(
            x, [tile0, tile1, tile2], extra_mask=(f > 0)[:, None, None]
        )
        cnt[tile0] = f + 1
    return out, cnt


_FLAG_CASES = [
    (
        _row_flag_and_count,
        (torch.empty((8, 1024)), torch.zeros((8,), dtype=torch.int32)),
        _ROW_CONFIG,
    ),
    (
        _row_flag_and_count,
        (torch.empty((8, 1024)), torch.zeros((8,), dtype=torch.int32)),
        _NESTED_CONFIG,
    ),
    (
        _row_flag_and_count_3d,
        (torch.empty((4, 4, 256)), torch.zeros((4,), dtype=torch.int32)),
        _NESTED_3D_CONFIG,
    ),
]


@pytest.mark.parametrize(("kernel", "args", "config"), _FLAG_CASES, ids=_CONFIG_IDS)
def test_row_flag_guards_the_packet_and_is_reused_after_the_loop(
    kernel: object, args: tuple[torch.Tensor, ...], config: dict[str, object]
) -> None:
    # The flag guards the hoisted packet (so it is bound before the vector
    # lane loop) and feeds a lane-invariant store after it; both read the
    # same binding.
    code = _generate(kernel, args, **config)
    function = _kernel_function(code)
    _defined_before_use(function)
    lane_loop, axis = _vector_lane(function)
    prefix, suffix = _around(function, lane_loop)
    assert any(_accesses(stmt, "flags") for stmt in prefix), code
    assert any(_accesses(stmt, "cnt") for stmt in suffix), code
    packet = f"_tile_unroll_vec_{axis}_0 = cute.arch.load(x.iterator"
    assert packet in ast.unparse(lane_loop), code
    assert not _accesses(lane_loop, "flags") and not _accesses(lane_loop, "cnt")


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _read_then_zero(x: torch.Tensor) -> torch.Tensor:
    # ``x`` holds the rows to copy followed by as many spare rows.  Each tile
    # zeroes the spare row of its first row, which no tile reads, so the GPU
    # result does not depend on cross-thread timing; only the tensor name
    # relates the store to the packet loads.
    rows = x.size(0) // 2
    out = torch.empty([rows, x.size(1)], dtype=x.dtype, device=x.device)
    for tile0, tile1 in hl.tile(out.size()):
        v = x[tile0, tile1]
        x[tile0.begin + rows, 0] = 0.0
        out[tile0, tile1] = v
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _read_then_zero_3d(x: torch.Tensor) -> torch.Tensor:
    rows = x.size(1) // 2
    out = torch.empty([x.size(0), rows, x.size(2)], dtype=x.dtype, device=x.device)
    for tile0, tile1, tile2 in hl.tile(out.size()):
        v = x[tile0, tile1, tile2]
        x[tile0, tile1.begin + rows, 0] = 0.0
        out[tile0, tile1, tile2] = v
    return out


_ZERO_CASES = [
    (_read_then_zero, (torch.empty((16, 1024)),), _ROW_CONFIG),
    (_read_then_zero, (torch.empty((16, 256)),), _NESTED_CONFIG),
    (_read_then_zero_3d, (torch.empty((2, 8, 256)),), _NESTED_3D_CONFIG),
]


def _scalar_stores(function: ast.FunctionDef, tensor: str) -> list[ast.Call]:
    return [
        node
        for node in ast.walk(function)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "store"
        and f"{tensor}.iterator" in ast.unparse(node)
    ]


def _top_level_lane_loop(function: ast.FunctionDef) -> ast.For:
    (outermost,) = [
        stmt
        for stmt in function.body
        if isinstance(stmt, ast.For)
        and isinstance(stmt.target, ast.Name)
        and stmt.target.id.startswith("lane_")
    ]
    return outermost


@pytest.mark.parametrize(("kernel", "args", "config"), _ZERO_CASES, ids=_CONFIG_IDS)
def test_store_between_a_hoisted_load_and_its_use_follows_the_loop_nest(
    kernel: object, args: tuple[torch.Tensor, ...], config: dict[str, object]
) -> None:
    # The lane-invariant store writes the tensor the hoisted packet reads and
    # sits between the load site and the store site.  The packet load stands
    # for the load site, which precedes the store, so the store goes after the
    # loop, once, where program order holds for any number of lane iterations
    # (the nest would zero the element again after the next iteration's
    # packet load).  That holds when the packet's loop is itself nested in
    # lane loops the store does not depend on: the store is placed relative
    # to the outer loop and checked against the inner loop's packets.
    code = _generate(kernel, args, **config)
    function = _kernel_function(code)
    _defined_before_use(function)
    (store,) = _scalar_stores(function, "x")
    outermost = _top_level_lane_loop(function)
    assert not any(node is store for node in ast.walk(outermost)), code
    trailing = function.body[function.body.index(outermost) + 1 :]
    assert any(node is store for stmt in trailing for node in ast.walk(stmt)), code


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _convert_bytes_then_zero(packed: torch.Tensor) -> torch.Tensor:
    out = torch.empty(packed.shape, dtype=torch.bfloat16, device=packed.device)
    for tile0, tile1 in hl.tile(packed.shape):
        y = packed[tile0, tile1].to(torch.bfloat16)
        out[tile0.begin, 0] = 0.0
        out[tile0, tile1] = y
    return out


# One row per program; 32 threads own four bytes each per lane iteration.
_BYTE_CONFIG = {
    "block_sizes": [1, 128],
    "num_threads": [0, 32],
    "cute_vector_widths": [1, 4],
}
# The same threads run two lane iterations per row.
_BYTE_CONFIG_TWO_LANES = {**_BYTE_CONFIG, "block_sizes": [1, 256]}
_BYTE_CASES = [
    pytest.param(config, packet_flush, id=f"{lanes}-{protocol}")
    for lanes, config in (
        ("one_lane", _BYTE_CONFIG),
        ("two_lanes", _BYTE_CONFIG_TWO_LANES),
    )
    for protocol, packet_flush in (("values", False), ("packet", True))
]


@pytest.mark.parametrize(("config", "packet_flush"), _BYTE_CASES)
def test_store_between_a_byte_conversion_and_its_flush_precedes_the_loop(
    config: dict[str, object], packet_flush: bool
) -> None:
    # The lane-invariant store sits between the conversion and the store site
    # whose flush overwrites its element.  The flush stands for that site,
    # which follows the store, so the store goes before the loop, once: kept
    # in the nest it would zero the element again in the lane iteration after
    # the one whose flush wrote it.  With ``cute_signed_bitfield_bf16`` the
    # flush converts the whole byte packet after the V-loop and the site only
    # binds the packet under the flush operand's name; that binding is what
    # relates the flush to its place in the body.
    code = _generate(
        _convert_bytes_then_zero,
        (torch.empty((8, 256), dtype=torch.int8),),
        **config,
        cute_signed_bitfield_bf16=packet_flush,
    )
    function = _kernel_function(code)
    _defined_before_use(function)
    assert ("_cute_signed_bitfield_to_bf16_packed(" in code) is packet_flush, code
    assert not any(isinstance(node, ast.Pass) for node in ast.walk(function)), code
    loop, _axis = _vector_lane(function)
    (zeroing,) = _scalar_stores(function, "out")
    assert not any(node is zeroing for node in ast.walk(loop)), code
    before, after = _around(function, loop)
    assert any(node is zeroing for stmt in before for node in ast.walk(stmt)), code
    assert not any(_accesses(stmt, "out") for stmt in after), code
    (flush,) = [
        node
        for node in ast.walk(loop)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "_cute_store_u16_vec"
    ]
    if packet_flush:
        # The flush reads the packet under the name the site binds inside the
        # V-loop.
        operand = flush.args[1]
        assert isinstance(operand, ast.Call), code
        (packet, *_bits) = operand.args
        assert isinstance(packet, ast.Name), code
        (vloop,) = _loops(function, "vec_lane_")
        assert any(
            isinstance(stmt, ast.Assign)
            and ast.unparse(stmt).startswith(f"{packet.id} = _tile_unroll_vec_")
            for stmt in vloop.body
        ), code


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _copy_zero_copy(packed: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    out = torch.empty(packed.shape, dtype=torch.bfloat16, device=packed.device)
    out2 = torch.empty(packed.shape, dtype=torch.bfloat16, device=packed.device)
    for tile0, tile1 in hl.tile(packed.shape):
        y = packed[tile0, tile1].to(torch.bfloat16)
        out[tile0, tile1] = y
        out[tile0.begin, 255] = 0.0
        out2[tile0, tile1] = y
    return out, out2


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _copy_zero_copy_again(packed: torch.Tensor) -> torch.Tensor:
    out = torch.empty(packed.shape, dtype=torch.bfloat16, device=packed.device)
    for tile0, tile1 in hl.tile(packed.shape):
        y = packed[tile0, tile1].to(torch.bfloat16)
        out[tile0, tile1] = y
        out[tile0.begin, 0] = 0.0
        out[tile0, tile1] = y * 2
    return out


@pytest.mark.parametrize("packet_flush", [False, True], ids=["values", "packet"])
def test_store_after_a_per_lane_store_of_its_tensor_follows_the_loop(
    packet_flush: bool,
) -> None:
    # The zeroing store follows the flushed copy into ``out`` and precedes a
    # copy into another tensor, whose buffer site (an append, or the packet
    # binding) is register work it does not depend on: it goes after the
    # loop, where it overwrites the copy's element for any number of lane
    # iterations.
    code = _generate(
        _copy_zero_copy,
        (torch.empty((8, 256), dtype=torch.int8),),
        **_BYTE_CONFIG_TWO_LANES,
        cute_signed_bitfield_bf16=packet_flush,
    )
    function = _kernel_function(code)
    _defined_before_use(function)
    loop, _axis = _vector_lane(function)
    (zeroing,) = _scalar_stores(function, "out")
    assert not any(node is zeroing for node in ast.walk(loop)), code
    before, after = _around(function, loop)
    assert any(node is zeroing for stmt in after for node in ast.walk(stmt)), code
    assert not any(_accesses(stmt, "out") for stmt in before), code


@pytest.mark.parametrize(
    "config",
    [
        {**_BYTE_CONFIG_TWO_LANES, "cute_vector_widths": [1, 1]},
        _BYTE_CONFIG_TWO_LANES,
        {**_BYTE_CONFIG_TWO_LANES, "cute_signed_bitfield_bf16": True},
    ],
    ids=["scalar", "values", "packet"],
)
def test_store_between_two_per_lane_stores_of_its_tensor_rejects_the_config(
    config: dict[str, object],
) -> None:
    # The zeroing store must follow the first copy and precede the second;
    # neither side of the loop does, and the nest would zero the element
    # again after the second copy's next lane iteration wrote it.  The
    # config is rejected in the scalar lowering and in both store protocols.
    with pytest.raises(exc.BackendUnsupported, match="lane loop nest"):
        _generate(
            _copy_zero_copy_again, (torch.empty((8, 256), dtype=torch.int8),), **config
        )


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _chunked_recurrence(x: torch.Tensor, decay: torch.Tensor) -> torch.Tensor:
    rows, chunks, columns = x.shape
    out = torch.empty_like(x)
    for row, col in hl.tile([rows, columns], block_size=[1, None]):
        acc = hl.zeros([col], dtype=torch.float32)
        for chunk in hl.grid(chunks):
            out[row.begin, chunk, col] = acc.to(x.dtype)
            acc = acc * decay[row.begin, chunk] + x[row.begin, chunk, col].float()
    return out


def test_loop_carried_accumulator_keeps_its_per_lane_initialization() -> None:
    # The chunk loop rewrites ``acc`` per lane, but at distribution time its
    # update is still written under the loop-output name that a later pass
    # renames to ``acc``.  Read through the rename groups, the initialization
    # depends on the lane like the updates and stays inside the vector lane
    # loop; hoisting it would carry one lane's final value into the next.
    x = torch.zeros((2, 3, 1024), dtype=torch.bfloat16)
    decay = torch.ones((2, 3), dtype=torch.float32)
    code = _generate(
        _chunked_recurrence,
        (x, decay),
        block_sizes=[1024],
        num_threads=[128],
        cute_vector_widths=[1, 8],
    )
    function = _kernel_function(code)
    _defined_before_use(function)
    (vloop,) = _loops(function, "vec_lane_")
    inits = [
        node
        for node in ast.walk(function)
        if isinstance(node, ast.Assign)
        and ast.unparse(node.targets[0]) == "acc"
        and ast.unparse(node.value) == "cutlass.Float32(0.0)"
    ]
    assert len(inits) == 1, code
    assert any(node is inits[0] for node in ast.walk(vloop)), code
    assert any(_loops(stmt, "tile_offset_") for stmt in vloop.body), code


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _read_then_copy(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    out = torch.zeros_like(x)
    first = torch.empty([x.size(0)], dtype=x.dtype, device=x.device)
    for tile0, tile1 in hl.tile(x.size()):
        first[tile0] = out[tile0, 0]
        out[tile0, tile1] = x[tile0, tile1]
    return out, first


def test_read_before_a_flushed_store_precedes_the_loop() -> None:
    # The lane-invariant read of ``out`` precedes the copy whose packets are
    # flushed at the end of the lane loop; it conflicts with that flush and
    # is emitted before the loop, never after it.
    code = _generate(_read_then_copy, (torch.empty((8, 1024)),), **_ROW_CONFIG)
    function = _kernel_function(code)
    _defined_before_use(function)
    (lane_loop,) = _loops(function, "lane_1")
    position = function.body.index(lane_loop)
    assert "_cute_store_u32_vec(out.iterator" in ast.unparse(lane_loop), code
    assert any(_accesses(stmt, "first") for stmt in function.body[:position]), code
    assert not any(_accesses(stmt, "first") for stmt in function.body[position:])


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _first_row_then_update_all(x: torch.Tensor) -> torch.Tensor:
    for tile0, tile1 in hl.tile(x.shape):
        first = x[tile0.begin, tile1]
        x[tile0, tile1] = x[tile0, tile1] + first[None, :]
    return x


# ``_NESTED_CONFIG`` (above) with a scalar column lane loop.
_NESTED_SCALAR_CONFIG = {**_NESTED_CONFIG, "cute_vector_widths": [1, 1]}


@pytest.mark.parametrize(
    "config", [_NESTED_CONFIG, _NESTED_SCALAR_CONFIG], ids=["vector", "scalar"]
)
@pytest.mark.parametrize("shape", [(8, 256), (6, 250)], ids=["full", "partial"])
def test_tile_uniform_load_repeated_around_per_lane_stores_rejects_the_config(
    shape: tuple[int, int], config: dict[str, object]
) -> None:
    # The original nest is emitted as is: on the full tile the first row's
    # packet load belongs to the column loop, which the copy's packet nests
    # in the row loop (or the column loop would need two instances); on the
    # partial tile every access reads the row mask.  The first row's load
    # changes with neither the row lane nor its mask, so every row iteration
    # would re-issue it after the earlier rows' stores to the same tensor.
    with pytest.raises(
        exc.BackendUnsupported, match="lane-invariant load of x would repeat"
    ):
        _generate(_first_row_then_update_all, (torch.empty(shape),), **config)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _zero_first_row_then_copy(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    for tile0, tile1 in hl.tile(x.shape):
        out[tile0.begin, tile1] = 0.0
        out[tile0, tile1] = x[tile0, tile1]
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _copy_then_zero_first_row(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    for tile0, tile1 in hl.tile(x.shape):
        out[tile0, tile1] = x[tile0, tile1]
        out[tile0.begin, tile1] = 0.0
    return out


@pytest.mark.parametrize(
    "config", [_NESTED_CONFIG, _NESTED_SCALAR_CONFIG], ids=["vector", "scalar"]
)
def test_masked_tile_uniform_store_before_per_lane_stores_rejects_the_config(
    config: dict[str, object],
) -> None:
    # On a partial tile the zeroing store reads the row mask, which keeps it
    # inside the row loop; its address does not change with the row lane, so
    # the second row iteration would zero the first row again after the first
    # iteration's copy wrote it.
    args = (torch.empty((6, 250)), torch.empty((6, 250)))
    with pytest.raises(
        exc.BackendUnsupported, match="lane-invariant store to out would repeat"
    ):
        _generate(_zero_first_row_then_copy, args, **config)


@pytest.mark.parametrize(
    "config", [_NESTED_CONFIG, _NESTED_SCALAR_CONFIG], ids=["vector", "scalar"]
)
def test_masked_tile_uniform_store_after_per_lane_stores_keeps_the_nest(
    config: dict[str, object],
) -> None:
    # Repeated after every row's copy, the zeroing store leaves the first row
    # zero in every order: the nest is exact and kept, the store inside the
    # row loop.
    args = (torch.empty((6, 250)), torch.empty((6, 250)))
    code = _generate(_copy_then_zero_first_row, args, **config)
    function = _kernel_function(code)
    (row_loop,) = _loops(function, "lane_0")
    zero_stores = [
        call
        for call in ast.walk(row_loop)
        if isinstance(call, ast.Call)
        and isinstance(call.func, ast.Attribute)
        and call.func.attr == "store"
        and "tile_offset_0" in ast.unparse(call.func.value)
    ]
    assert zero_stores, code


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _zero_first_column_then_copy_in_inner_tile(
    x: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    for tile0 in hl.tile(x.size(0)):
        for tile1 in hl.tile(x.size(1)):
            out[tile0, tile1.begin] = 0.0
            out[tile0, tile1] = x[tile0, tile1]
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _copy_then_zero_first_column_in_inner_tile(
    x: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    for tile0 in hl.tile(x.size(0)):
        for tile1 in hl.tile(x.size(1)):
            out[tile0, tile1] = x[tile0, tile1]
            out[tile0, tile1.begin] = 0.0
    return out


# One row per program; the inner column loop walks 32 threads x 8 lanes.
_INNER_LANES_CONFIG = {
    "block_sizes": [1, 256],
    "num_threads": [0, 32],
    "cute_vector_widths": [1, 1],
}


def test_tile_uniform_store_in_an_inner_loops_lane_nest_is_placed() -> None:
    # A device loop's lane loops are built around its body before the body
    # exists.  The zeroing store ignores the column lane: before the copy it
    # would be re-applied after the first lane's copy of the same element, so
    # the inexact nest is redistributed: the store runs once, before the lane
    # loop, and a barrier orders it before the other threads' copies ...
    args = (torch.empty((8, 512)), torch.empty((8, 512)))
    code = _generate(
        _zero_first_column_then_copy_in_inner_tile, args, **_INNER_LANES_CONFIG
    )
    function = _kernel_function(code)
    (lane_loop,) = _loops(function, "lane_1")
    (tile_loop,) = _loops(function, "tile_offset_1")
    position = tile_loop.body.index(lane_loop)
    before = ast.unparse(tile_loop.body[:position])
    assert _accesses(tile_loop.body[0], "out"), code
    assert "cute.arch.sync_threads()" in before, code
    assert _accesses(lane_loop, "out") and _accesses(lane_loop, "x"), code
    # ... and after every lane's copy it is exact, inside the inner loop's
    # lane loop.
    code = _generate(
        _copy_then_zero_first_column_in_inner_tile, args, **_INNER_LANES_CONFIG
    )
    function = _kernel_function(code)
    (lane_loop,) = _loops(function, "lane_1")
    (tile_loop,) = _loops(function, "tile_offset_1")
    assert any(node is lane_loop for node in ast.walk(tile_loop)), code
    assert _accesses(lane_loop, "out") and _accesses(lane_loop, "x"), code


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _first_row_then_update_all_plus_one(x: torch.Tensor) -> torch.Tensor:
    for tile0, tile1 in hl.tile(x.shape):
        first = x[tile0.begin, tile1]
        x[tile0, tile1] = x[tile0, tile1] + first[None, :] + 1.0
    return x


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _zero_first_row_then_copy_plus_one(
    x: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    for tile0, tile1 in hl.tile(x.shape):
        out[tile0.begin, tile1] = 0.0
        out[tile0, tile1] = x[tile0, tile1] + 1.0
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _first_row_increment_beside_copy(
    x: torch.Tensor, y: torch.Tensor, out: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    for tile0, tile1 in hl.tile(x.shape):
        x[tile0.begin, tile1] = x[tile0.begin, tile1] + 1.0
        out[tile0, tile1] = y[tile0, tile1]
    return x, out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _first_row_scaled_beside_copy(
    x: torch.Tensor, out: torch.Tensor, y: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    for tile0, tile1 in hl.tile(x.shape):
        out[tile0.begin, tile1] = x[tile0.begin, tile1] * 2.0
        y[tile0, tile1] = x[tile0, tile1]
    return out, y


# A loop-invariant constant in the body leaves the lane loops, so these bodies
# are emitted as placements rather than as the original nest.
_PLACED_REPETITION_CASES = [
    pytest.param(_first_row_then_update_all_plus_one, 1, "load of x", id="update"),
    pytest.param(_zero_first_row_then_copy_plus_one, 2, "store to out", id="zero"),
    pytest.param(_first_row_increment_beside_copy, 3, "load of x", id="increment"),
]


@pytest.mark.parametrize(
    "config", [_NESTED_CONFIG, _NESTED_SCALAR_CONFIG], ids=["vector", "scalar"]
)
@pytest.mark.parametrize("shape", [(8, 256), (6, 250)], ids=["full", "partial"])
@pytest.mark.parametrize(("kernel", "arity", "access"), _PLACED_REPETITION_CASES)
def test_placed_nest_repeating_a_tile_uniform_access_rejects_the_config(
    kernel: object,
    arity: int,
    access: str,
    shape: tuple[int, int],
    config: dict[str, object],
) -> None:
    # The first row's access belongs to the column loop, which the copy's
    # packet (its per-lane index) nests inside the row loop: it runs once per
    # row iteration, after the earlier rows' stores to the same tensor, in
    # the placement exactly as in the original nest.
    args = tuple(torch.empty(shape) for _ in range(arity))
    with pytest.raises(
        exc.BackendUnsupported, match=f"lane-invariant {access} would repeat"
    ):
        _generate(kernel, args, **config)


@pytest.mark.parametrize("shape", [(8, 256), (6, 250)], ids=["full", "partial"])
def test_placed_nest_repeating_an_idempotent_store_keeps_the_placement(
    shape: tuple[int, int],
) -> None:
    # The scaled first row is stored again by every row iteration, over
    # itself, and its load only reads ``x``: the repetition is exact and the
    # placement stands, the constant bound before the row loop.  On the
    # partial tile the first row's accesses need the column loop only; the
    # copy needs both, so the column loop's one instance sits in the row
    # loop and the first row's accesses run there too.
    args = tuple(torch.empty(shape) for _ in range(3))
    code = _generate(_first_row_scaled_beside_copy, args, **_NESTED_CONFIG)
    function = _kernel_function(code)
    (row_loop,) = _loops(function, "lane_0")
    position = function.body.index(row_loop)
    assert any("2.0" in ast.unparse(s) for s in function.body[:position]), code
    assert _accesses(row_loop, "out") and _accesses(row_loop, "y"), code


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _first_row_to_vector(
    x: torch.Tensor, first: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    for tile0, tile1 in hl.tile(x.shape):
        first[tile1] = x[tile0.begin, tile1]
        out[tile0, tile1] = x[tile0, tile1]
    return out


def _guards(function: ast.FunctionDef, address: str) -> list[str]:
    """The conditions guarding the accesses whose address mentions ``address``."""
    guards = []
    for node in ast.walk(function):
        if isinstance(node, ast.IfExp):
            call, test = node.body, node.test
        elif isinstance(node, ast.If) and len(node.body) == 1:
            call, test = node.body[0], node.test
        else:
            continue
        if isinstance(call, ast.Expr):
            call = call.value
        if isinstance(call, ast.Call) and address in ast.unparse(call.func):
            guards.append(ast.unparse(test))
    return guards


@pytest.mark.parametrize(
    "config", [_NESTED_CONFIG, _NESTED_SCALAR_CONFIG], ids=["vector", "scalar"]
)
def test_tile_begin_access_carries_no_lane_mask(config: dict[str, object]) -> None:
    # A ``tile.begin`` component is one address for the whole tile, in range
    # whenever the tile is.  Guarded by the row mask as well, the first row's
    # load would be gated to zero in the lanes past the tile's last row, and
    # the store of ``first`` (a tensor without a row axis, guarded by the
    # column mask only) would write that zero.
    args = (torch.empty((6, 250)), torch.empty(250), torch.empty((6, 250)))
    function = _kernel_function(_generate(_first_row_to_vector, args, **config))
    first_row = _guards(function, "tile_offset_0")
    assert first_row and all("mask_0" not in guard for guard in first_row), first_row
    (store,) = _guards(function, "first.iterator")
    assert "mask_0" not in store and "mask_1" in store, store
    # The per-lane copy keeps both masks.
    copy = _guards(function, "indices_0")
    assert copy and all("mask_0" in guard for guard in copy), copy


# ---------------------------------------------------------------------------
# Block-wide barriers between accesses that threads sharing a tile axis could
# reorder (``add_thread_barriers``).


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _first_column_then_update_all(x: torch.Tensor) -> torch.Tensor:
    for tile0, tile1 in hl.tile(x.shape):
        first = x[tile0, tile1.begin]
        x[tile0, tile1] = x[tile0, tile1] + first[:, None] + 1.0
    return x


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _first_column_then_overwrite_beside_row_sums(
    x: torch.Tensor, out: torch.Tensor, sums: torch.Tensor
) -> torch.Tensor:
    for tile0, tile1 in hl.tile(x.shape):
        first = out[tile0, tile1.begin]
        sums[tile0] = x[tile0, tile1].sum(-1)
        out[tile0, tile1] = x[tile0, tile1] + first[:, None]
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _row_sum_then_normalized_overwrite(
    x: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    for tile0, tile1 in hl.tile(x.shape):
        v = x[tile0, tile1]
        s = v.sum(-1)
        out[tile0, tile1.begin] = s
        out[tile0, tile1] = v / s[:, None]
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _row_sum_stored_twice(
    x: torch.Tensor, out: torch.Tensor, sums: torch.Tensor
) -> torch.Tensor:
    for tile0, tile1 in hl.tile(x.shape):
        v = x[tile0, tile1]
        out[tile0, tile1] = v * 2.0
        sums[tile0] = v.sum(-1)
        sums[tile0] = v.sum(-1) * 2.0
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _first_column_then_update_all_3d(x: torch.Tensor) -> torch.Tensor:
    for tile0, tile1, tile2 in hl.tile(x.shape):
        first = x[tile0, tile1, tile2.begin]
        x[tile0, tile1, tile2] = x[tile0, tile1, tile2] + first[:, :, None] + 1.0
    return x


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _double_first_column_beside_copy(
    x: torch.Tensor, out: torch.Tensor, y: torch.Tensor
) -> torch.Tensor:
    for tile0, tile1 in hl.tile(x.shape):
        first = out[tile0, tile1.begin]
        out[tile0, tile1.begin] = first * 2.0
        y[tile0, tile1] = x[tile0, tile1]
    return y


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _zero_first_column_then_copy_plus_one(
    x: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    for tile0, tile1 in hl.tile(x.shape):
        out[tile0, tile1.begin] = 0.0
        out[tile0, tile1] = x[tile0, tile1] + 1.0
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _copy_then_zero_first_column(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    for tile0, tile1 in hl.tile(x.shape):
        out[tile0, tile1] = x[tile0, tile1]
        out[tile0, tile1.begin] = 0.0
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _zero_first_column_then_read(
    x: torch.Tensor, out: torch.Tensor, y: torch.Tensor
) -> torch.Tensor:
    for tile0, tile1 in hl.tile(x.shape):
        out[tile0, tile1.begin] = 0.0
        y[tile0, tile1] = out[tile0, tile1] + x[tile0, tile1]
    return y


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _inner_first_column_then_update_all(x: torch.Tensor) -> torch.Tensor:
    for tile0 in hl.tile(x.size(0)):
        for tile1 in hl.tile(x.size(1)):
            first = x[tile0, tile1.begin]
            x[tile0, tile1] = x[tile0, tile1] + first[:, None] + 1.0
    return x


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _flagged_inner_first_column_then_update_all(
    x: torch.Tensor, flags: torch.Tensor
) -> torch.Tensor:
    for tile0 in hl.tile(x.size(0)):
        if flags[tile0.begin] > 0:
            for tile1 in hl.tile(x.size(1)):
                first = x[tile0, tile1.begin]
                x[tile0, tile1] = x[tile0, tile1] + first[:, None] + 1.0
    return x


# Four threads own the four rows: the row axis has no lane loop.
_THREADED_ROWS_CONFIG = {
    "block_sizes": [4, 256],
    "num_threads": [4, 64],
    "cute_vector_widths": [1, 4],
}
_THREADED_ROWS_SCALAR_CONFIG = {**_THREADED_ROWS_CONFIG, "cute_vector_widths": [1, 1]}
# One thread walks the whole tile: no axis is shared.
_ONE_THREAD_CONFIG = {
    "block_sizes": [4, 256],
    "num_threads": [1, 1],
    "cute_vector_widths": [1, 1],
}
# Three lane loops; the last axis spans 32 threads (review 8's N3S / N3C).
_THREE_LOOPS_SCALAR_CONFIG = {
    "block_sizes": [2, 4, 128],
    "num_threads": [1, 2, 32],
    "cute_vector_widths": [1, 1, 1],
}
_THREE_LOOPS_CONFIG = {
    "block_sizes": [2, 4, 128],
    "num_threads": [1, 4, 32],
    "cute_vector_widths": [1, 1, 4],
}
# The last axis has one thread per element on the y thread axis (other warps).
_THREADED_PLANES_CONFIG = {
    "block_sizes": [2, 128, 8],
    "num_threads": [1, 32, 8],
    "cute_vector_widths": [1, 1, 1],
}
# Two rows per thread around an inner tile whose columns are one per y thread.
_INNER_THREADED_COLUMNS_CONFIG = {
    "block_sizes": [4, 64],
    "num_threads": [2, 64],
    "cute_vector_widths": [1, 1],
}


def _barriers(node: ast.AST) -> list[ast.Expr]:
    return [child for child in ast.walk(node) if is_barrier(child)]  # pyrefly: ignore [bad-return]


def _index_of(body: Sequence[ast.AST], text: str, *, after: int = -1) -> int:
    """The first statement of ``body`` past ``after`` whose source mentions ``text``."""
    return next(
        index
        for index, statement in enumerate(body)
        if index > after and text in ast.unparse(statement)
    )


def _one_barrier_between(body: Sequence[ast.AST], first: str, second: str) -> None:
    """``body`` holds one barrier, between the statements mentioning ``first`` and ``second``."""
    start = _index_of(body, first)
    end = _index_of(body, second, after=start)
    positions = [index for index, statement in enumerate(body) if is_barrier(statement)]
    assert positions and all(start < p < end for p in positions), (
        [ast.unparse(s)[:60] for s in body],
    )


@pytest.mark.parametrize(
    "config", [_NESTED_CONFIG, _NESTED_SCALAR_CONFIG], ids=["vector", "scalar"]
)
@pytest.mark.parametrize("shape", [(8, 256), (6, 250)], ids=["full", "partial"])
def test_uniform_read_before_per_lane_stores_on_a_shared_axis_gets_a_barrier(
    shape: tuple[int, int], config: dict[str, object]
) -> None:
    # The first column's load runs on every thread of the column axis and
    # reads the element thread 0 stores inside the column loop; the barrier
    # between the load and the loop keeps every thread's read ahead of any
    # thread's store.  Per thread the placement was already exact.
    code = _generate(_first_column_then_update_all, (torch.empty(shape),), **config)
    function = _kernel_function(code)
    (row_loop,) = _loops(function, "lane_0")
    (column_loop,) = _loops(row_loop, "lane_1")
    assert len(_barriers(function)) == 1, code
    load = _index_of(row_loop.body, "tile_offset_1")
    barrier = next(i for i, s in enumerate(row_loop.body) if is_barrier(s))
    assert load < barrier < row_loop.body.index(column_loop), code


@pytest.mark.parametrize(
    "config", [_NESTED_CONFIG, _NESTED_SCALAR_CONFIG], ids=["vector", "scalar"]
)
def test_racing_accesses_beside_a_lane_reduction_reject_the_config(
    config: dict[str, object],
) -> None:
    # As in ``_first_column_then_update_all``, every thread of the column axis
    # reads the first column that thread 0 overwrites in the column loop.  The
    # row sum's ``_helion_lane_reduce`` leaves the body to the reduction split,
    # which would carry no barrier between the read and the stores: the race
    # is refused instead of left open.
    args = (torch.empty((8, 256)), torch.empty((8, 256)), torch.empty(8))
    with pytest.raises(
        exc.BackendUnsupported,
        match=r"race on a tensor in a body a later pass rewrites "
        r"\(_helion_lane_reduce\)",
    ):
        _generate(_first_column_then_overwrite_beside_row_sums, args, **config)


def test_lane_reduction_without_a_shared_thread_axis_keeps_the_config() -> None:
    # One thread per row: no other thread reads the first column, nothing to
    # order.
    args = (torch.empty((8, 256)), torch.empty((8, 256)), torch.empty(8))
    code = _generate(
        _first_column_then_overwrite_beside_row_sums, args, **_ONE_THREAD_CONFIG
    )
    assert not _barriers(_kernel_function(code)), code


def test_reduced_stores_beside_a_lane_reduction_need_no_barrier() -> None:
    # Every thread of the column axis stores the row sum, which the split
    # combines over those threads before either store: each thread writes the
    # same two values in program order, so the last one stands whatever the
    # threads' order.
    args = (torch.empty((8, 256)), torch.empty((8, 256)), torch.empty(8))
    code = _generate(_row_sum_stored_twice, args, **_NESTED_SCALAR_CONFIG)
    assert not _barriers(_kernel_function(code)), code


def test_reduced_store_then_per_element_overwrite_rejects_the_config() -> None:
    # The first column's per-element value must replace the row sum every
    # thread of the column axis stores there first; a thread still storing
    # the sum after thread 0's overwrite leaves the wrong value, and the
    # barrier between the stores cannot sit in the body the split rewrites.
    args = (torch.empty((8, 256)), torch.empty((8, 256)))
    with pytest.raises(exc.BackendUnsupported, match="a body a later pass rewrites"):
        _generate(_row_sum_then_normalized_overwrite, args, **_NESTED_SCALAR_CONFIG)


def test_no_barrier_when_every_axis_has_one_thread() -> None:
    code = _generate(
        _first_column_then_update_all, (torch.empty((8, 256)),), **_ONE_THREAD_CONFIG
    )
    assert not _barriers(_kernel_function(code)), code


def test_uniform_read_on_a_thread_axis_without_a_lane_loop_gets_a_barrier() -> None:
    # Each thread owns one row: nothing distinguishes the first row's packet
    # from a per-thread one in the lane structure, only its address, which
    # ignores the row thread coordinate.  The packet is hoisted above the
    # V-loop and the update flushed after it: the barrier sits between the
    # V-loop and the flush.
    code = _generate(
        _first_row_then_update_all_plus_one,
        (torch.empty((8, 256)),),
        **_THREADED_ROWS_CONFIG,
    )
    function = _kernel_function(code)
    (column_loop,) = _loops(function, "lane_1")
    (vloop,) = _loops(column_loop, "vec_lane_1")
    assert len(_barriers(function)) == 1, code
    barrier = next(i for i, s in enumerate(column_loop.body) if is_barrier(s))
    flush = _index_of(column_loop.body, "_cute_store_u32_vec")
    assert column_loop.body.index(vloop) < barrier < flush, code
    # Scalar lanes: load and store are statements of the column loop's body.
    code = _generate(
        _first_row_then_update_all_plus_one,
        (torch.empty((8, 256)),),
        **_THREADED_ROWS_SCALAR_CONFIG,
    )
    (column_loop,) = _loops(_kernel_function(code), "lane_1")
    _one_barrier_between(column_loop.body, "tile_offset_0", ".store(")


def test_uniform_load_then_uniform_store_of_one_element_gets_a_barrier() -> None:
    # Every thread of the column axis doubles the same element: without the
    # barrier a thread reads a value another thread already doubled.
    args = tuple(torch.empty((8, 256)) for _ in range(3))
    code = _generate(_double_first_column_beside_copy, args, **_NESTED_CONFIG)
    function = _kernel_function(code)
    (row_loop,) = _loops(function, "lane_0")
    assert len(_barriers(function)) == 1, code
    _one_barrier_between(row_loop.body, ").load()", ".store(")


@pytest.mark.parametrize(
    "config", [_NESTED_CONFIG, _NESTED_SCALAR_CONFIG], ids=["vector", "scalar"]
)
def test_uniform_store_before_per_lane_stores_gets_a_barrier(
    config: dict[str, object],
) -> None:
    # Another thread's zero store may land after the owner's copy.
    args = (torch.empty((8, 256)), torch.empty((8, 256)))
    code = _generate(_zero_first_column_then_copy_plus_one, args, **config)
    function = _kernel_function(code)
    (row_loop,) = _loops(function, "lane_0")
    (column_loop,) = _loops(row_loop, "lane_1")
    assert len(_barriers(function)) == 1, code
    store = _index_of(row_loop.body, ".store(")
    barrier = next(i for i, s in enumerate(row_loop.body) if is_barrier(s))
    assert store < barrier < row_loop.body.index(column_loop), code


def test_idempotent_uniform_stores_need_no_barrier() -> None:
    # A uniform store after the per-lane copies: every thread's last write of
    # the element is the same zero.  Before a per-lane load: each thread's
    # own zero precedes its read (the load keeps the codegen's read-after-
    # write barrier, from ``mark_intra_loop_raw_barriers``, which
    # ``hoist_reload_barriers`` runs once a row, between the row's store and
    # the column loop that stores nothing of ``out``).
    args = (torch.empty((8, 256)), torch.empty((8, 256)))
    code = _generate(_copy_then_zero_first_column, args, **_NESTED_CONFIG)
    assert not _barriers(_kernel_function(code)), code
    args = (torch.empty((8, 256)), torch.empty((8, 256)), torch.empty((8, 256)))
    code = _generate(_zero_first_column_then_read, args, **_NESTED_CONFIG)
    function = _kernel_function(code)
    (row_loop,) = _loops(function, "lane_0")
    (column_loop,) = _loops(row_loop, "lane_1")
    assert len(_barriers(function)) == 1, code
    assert not _barriers(column_loop), code
    barrier = row_loop.body.index(column_loop) - 1
    assert is_barrier(row_loop.body[barrier]), code
    assert _index_of(row_loop.body, "out.iterator") < barrier, code


@pytest.mark.parametrize("gathered", [True, False])
def test_barrier_pass_untags_a_read_after_write_barrier_it_counts_on(
    gathered: bool,
) -> None:
    """A thread's store of ``c`` and another thread's gathered load of it need
    a barrier between them: a load's read-after-write barrier there counts,
    and it loses its tag (``HELION_RAW_BARRIER_TENSORS_ATTR``), since it now
    orders more than the stores of the tensor it names.  A load of another
    tensor needs none, and the barrier keeps its tag."""
    load = (
        "(c.iterator + cutlass.Int32(column)).load()"
        if gathered
        else "(d.iterator + indices_1).load()"
    )
    body: list = ast.parse(
        "(c.iterator + indices_1).store(v)\n"
        "column = (perm.iterator + indices_1).load()\n"
        "cute.arch.sync_threads()\n"
        f"g = {load}\n"
    ).body
    barrier = body[2]
    setattr(
        barrier, HELION_RAW_BARRIER_TENSORS_ATTR, frozenset({"c" if gathered else "d"})
    )
    add_thread_barriers(
        body,
        [],
        rename_groups={},
        axis_sizes={0: 64},
        definitions=ast.parse(
            "indices_1 = tile_offset_1 + cutlass.Int32(cute.arch.thread_idx()[0])"
        ).body,
        masks=frozenset(),
    )
    assert len(body) == 4, ast.unparse(ast.Module(body=body, type_ignores=[]))
    assert (getattr(barrier, HELION_RAW_BARRIER_TENSORS_ATTR, None) is None) is gathered


def test_barrier_pass_keeps_the_tag_if_its_own_barrier_orders_the_pair() -> None:
    """The stores of ``a`` get a barrier of their own, which orders them in the next
    iteration, too.  So the one ahead of the load keeps its tag, and a later pass can take
    it out of the loop (``hoist_reload_barriers``)."""
    body: list[ast.AST] = ast.parse(
        "cute.arch.sync_threads()\n"
        "g = (d.iterator + tile_offset_2).load()\n"
        "(a.iterator + 0).store(0)\n"
        "(a.iterator + indices_1).store(v)\n"
    ).body
    setattr(body[0], HELION_RAW_BARRIER_TENSORS_ATTR, frozenset({"d"}))
    add_thread_barriers(
        body,
        [],
        rename_groups={},
        axis_sizes={0: 64},
        definitions=ast.parse(
            "indices_1 = tile_offset_1 + cutlass.Int32(cute.arch.thread_idx()[0])"
        ).body,
        masks=frozenset(),
        loop_variables=frozenset({"tile_offset_2"}),
    )
    tags = [
        getattr(node, HELION_RAW_BARRIER_TENSORS_ATTR, None)
        for node in body
        if is_barrier(node)
    ]
    assert tags == [frozenset({"d"}), None], [ast.unparse(node) for node in body]


def test_last_barrier_round_asks_for_a_pair_across_iterations_behind_a_load() -> None:
    """The threads past the end of the tile over ``e`` store the 9.  The barrier of the load
    does not order it behind the 6 of the iteration before, as a later pass can take it out
    of the loop.  The one that the stores of ``out`` need would, so the nest gets none."""
    body: list[ast.AST] = ast.parse(
        "(out.iterator + 0).store(6)\n"
        "(out.iterator + c).store(7)\n"
        "cute.arch.sync_threads()\n"
        "v = (ids.iterator + e).load() if mask else 0\n"
        "if not v:\n"
        "    (a.iterator + 0).store(9)\n"
        "(a.iterator + tile_offset_2).store(6)\n"
    ).body
    setattr(body[2], HELION_RAW_BARRIER_TENSORS_ATTR, frozenset({"ids"}))
    text = [ast.unparse(node) for node in body]
    add_thread_barriers(
        body,
        [],
        rename_groups={},
        axis_sizes={0: 8, 1: 8},
        definitions=ast.parse(
            "c = tile_offset_1 + cutlass.Int32(cute.arch.thread_idx()[0])\n"
            "e = tile_offset_2 + cutlass.Int32(cute.arch.thread_idx()[1])\n"
            "mask = e < 13"
        ).body,
        masks=frozenset({"mask"}),
        loop_variables=frozenset({"tile_offset_2"}),
        outer_dims=True,
        tile_masks=frozenset({"mask"}),
    )
    assert [ast.unparse(node) for node in body] == text
    assert getattr(body[2], HELION_RAW_BARRIER_TENSORS_ATTR) == frozenset({"ids"})


@pytest.mark.parametrize(
    ("config", "loop"),
    [(_THREE_LOOPS_SCALAR_CONFIG, "lane_1"), (_THREE_LOOPS_CONFIG, "lane_0")],
    ids=["two_threads_per_plane", "threaded_planes"],
)
def test_uniform_read_hoisted_out_of_the_innermost_shared_loop_gets_a_barrier(
    config: dict[str, object], loop: str
) -> None:
    # Review 8's kernel: the first column's load is hoisted before the column
    # loop, whose axis spans 32 threads in two warps.  With four threads on
    # the plane axis that axis has no lane loop and the load sits in the row
    # loop's body instead.
    code = _generate(
        _first_column_then_update_all_3d, (torch.empty((4, 8, 256)),), **config
    )
    function = _kernel_function(code)
    (outer,) = _loops(function, loop)
    (column_loop,) = _loops(outer, "lane_2")
    assert len(_barriers(function)) == 1, code
    load = _index_of(outer.body, "tile_offset_2")
    barrier = next(i for i, s in enumerate(outer.body) if is_barrier(s))
    assert load < barrier < outer.body.index(column_loop), code


def test_uniform_read_on_a_second_thread_axis_gets_a_barrier() -> None:
    # The last axis has one thread per element on the y thread axis; the
    # first column's load and the update are statements of the middle lane
    # loop's body, the barrier between them.
    code = _generate(
        _first_column_then_update_all_3d,
        (torch.empty((4, 256, 16)),),
        **_THREADED_PLANES_CONFIG,
    )
    function = _kernel_function(code)
    (middle,) = _loops(function, "lane_1")
    assert len(_barriers(function)) == 1, code
    _one_barrier_between(middle.body, "tile_offset_2", ".store(")


def test_device_loop_body_gets_a_barrier_for_its_own_thread_axis() -> None:
    # The inner tile's columns are one per y thread without a lane loop; the
    # first column's load and the update are the device loop body's own
    # statements and the barrier separates them there.
    code = _generate(
        _inner_first_column_then_update_all,
        (torch.empty((8, 256)),),
        **_INNER_THREADED_COLUMNS_CONFIG,
    )
    function = _kernel_function(code)
    (device_loop,) = _loops(function, "tile_offset_1")
    assert len(_barriers(function)) == 1, code
    _one_barrier_between(device_loop.body, "tile_offset_1) *", ".store(")


def _flags_aliasing(x: torch.Tensor) -> torch.Tensor:
    """Flags that are a view of ``x``, which the kernels write in place."""
    return x.view(-1)[: x.size(0)]


def test_racing_accesses_inside_a_branch_reject_the_config() -> None:
    # A branch condition may vary per thread (here a flag the kernel itself
    # overwrites, passed aliased to ``x``), and a block-wide barrier inside a
    # branch some threads skip would deadlock: fail closed.
    x = torch.empty((8, 256))
    args = (x, _flags_aliasing(x))
    with pytest.raises(exc.BackendUnsupported, match="inside a branch"):
        _generate(
            _flagged_inner_first_column_then_update_all,
            args,
            **_INNER_THREADED_COLUMNS_CONFIG,
        )


def _threaded_column_scopes() -> list[LaneScope]:
    """A row lane loop on one thread and a column lane loop over 64 threads.

    Each column thread owns four consecutive columns, one per lane; the
    trip counts let the barrier pass prove that layout one thread's.
    """
    return [
        LaneScope(
            "lane_0",
            frozenset({"lane_0", "indices_0"}),
            frozenset(),
            (),
            frozenset({"lane_0"}),
            tuple(ast.parse("indices_0 = tile_offset_0 + cutlass.Int32(lane_0)").body),
            "lane_0 == 0",
            counts={"lane_0": 8},
        ),
        LaneScope(
            "lane_1",
            frozenset({"lane_1", "indices_1"}),
            frozenset(),
            (),
            frozenset({"lane_1"}),
            tuple(
                ast.parse(
                    "indices_1 = tile_offset_1 + cutlass.Int32(cute.arch.thread_idx()[0])"
                    " * 4 + cutlass.Int32(lane_1)"
                ).body
            ),
            "lane_1 == 0",
            counts={"lane_1": 4},
        ),
    ]


_UNIFORM_LOAD = f"v = {_pointer('x', 'indices_0', 'tile_offset_1')}.load()"
_UNIFORM_STORE = f"{_pointer('x', 'indices_0', 'tile_offset_1')}.store(c)"
_PER_LANE_LOAD = f"w = {_pointer('x', 'indices_0', 'indices_1')}.load()"
_PER_LANE_STORE = f"{_pointer('x', 'indices_0', 'indices_1')}.store(c)"


@pytest.mark.parametrize(
    ("outside", "inside", "barrier"),
    [
        pytest.param(_UNIFORM_LOAD, _PER_LANE_STORE, True, id="load_then_stores"),
        pytest.param(_UNIFORM_STORE, _PER_LANE_STORE, True, id="store_then_stores"),
        pytest.param(_UNIFORM_STORE, _PER_LANE_LOAD, False, id="store_then_loads"),
        pytest.param(_UNIFORM_LOAD, _PER_LANE_LOAD, False, id="loads_only"),
    ],
)
def test_thread_barrier_rules(outside: str, inside: str, barrier: bool) -> None:
    # Rule level: a statement outside the column loop (uniform along the 64
    # column threads) before a per-lane access of the same tensor inside it.
    # Only a uniform store before per-lane loads is safe as emitted: each
    # thread's own store precedes its read.
    scopes = _threaded_column_scopes()
    first, second = ast.parse(outside).body[0], ast.parse(inside).body[0]
    items: list[ast.AST | LanePlacement] = [
        LanePlacement("lane_0", [first, LanePlacement("lane_1", [second])])
    ]
    add_thread_barriers(
        items,
        scopes,
        rename_groups={},
        axis_sizes={0: 64},
        definitions=[statement for scope in scopes for statement in scope.setup],
        masks=frozenset(),
    )
    (row,) = items
    assert isinstance(row, LanePlacement)
    emitted = [
        "loop" if isinstance(item, LanePlacement) else ast.unparse(item)
        for item in row.items
    ]
    expected = (
        [outside, "cute.arch.sync_threads()", "loop"] if barrier else [outside, "loop"]
    )
    assert emitted == expected, emitted


def test_thread_barrier_rules_after_the_loop() -> None:
    # A uniform store after the per-lane stores needs none (every thread's
    # last write is the same store); a uniform load after them does.
    for statement, barrier in ((_UNIFORM_STORE, False), (_UNIFORM_LOAD, True)):
        scopes = _threaded_column_scopes()
        second, first = ast.parse(statement).body[0], ast.parse(_PER_LANE_STORE).body[0]
        items: list[ast.AST | LanePlacement] = [
            LanePlacement(
                "lane_0",
                [LanePlacement("lane_1", [first]), second],
            )
        ]
        add_thread_barriers(
            items,
            scopes,
            rename_groups={},
            axis_sizes={0: 64},
            definitions=[s for scope in scopes for s in scope.setup],
            masks=frozenset(),
        )
        (row,) = items
        assert isinstance(row, LanePlacement)
        assert [
            is_barrier(item) for item in row.items if isinstance(item, ast.AST)
        ] == ([True, False] if barrier else [False]), statement


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _flagged_first_column_then_update_all(
    x: torch.Tensor, flags: torch.Tensor
) -> torch.Tensor:
    for tile0, tile1 in hl.tile(x.shape):
        if flags[tile0.begin] > 0:
            first = x[tile0, tile1.begin]
            x[tile0, tile1] = x[tile0, tile1] + first[:, None] + 1.0
    return x


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _first_column_then_flagged_update_all(
    x: torch.Tensor, flags: torch.Tensor
) -> torch.Tensor:
    for tile0, tile1 in hl.tile(x.shape):
        first = x[tile0, tile1.begin]
        if flags[tile0.begin] > 0:
            x[tile0, tile1] = x[tile0, tile1] + first[:, None] + 1.0
    return x


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _update_all_or_first_column(x: torch.Tensor, flags: torch.Tensor) -> torch.Tensor:
    for tile0, tile1 in hl.tile(x.shape):
        if flags[tile0.begin] > 0:
            x[tile0, tile1] = x[tile0, tile1] + 1.0
        else:
            first = x[tile0, tile1.begin]
            x[tile0, tile1] = x[tile0, tile1] + first[:, None]
    return x


@pytest.mark.parametrize(
    "kernel",
    [_flagged_first_column_then_update_all, _update_all_or_first_column],
    ids=["inside_a_branch", "between_the_branches"],
)
def test_racing_accesses_in_a_grid_body_branch_reject_the_config(
    kernel: object,
) -> None:
    # A ``hl.if`` body is emitted inside the lane nest without passing
    # through it, so each lane's pass re-reads the first column the column
    # loop's lane 0 stored: the exactness check rejects the nest before the
    # barrier pass would find the branch divergent (the flag aliases ``x``,
    # which the kernel writes) and the threads' race unorderable.
    x = torch.empty((8, 256))
    with pytest.raises(
        exc.BackendUnsupported, match="lane-invariant load of x .* inside a branch"
    ):
        _generate(kernel, (x, _flags_aliasing(x)), **_NESTED_CONFIG)


def test_racing_access_before_a_branch_gets_a_barrier_before_the_branch() -> None:
    # The first column's load precedes the branch holding the per-lane
    # update: the barrier goes before the branch, which every thread reaches.
    args = (torch.empty((8, 256)), torch.empty(8))
    code = _generate(_first_column_then_flagged_update_all, args, **_NESTED_CONFIG)
    function = _kernel_function(code)
    (row_loop,) = _loops(function, "lane_0")
    (column_loop,) = _loops(row_loop, "lane_1")
    assert len(_barriers(function)) == 1, code
    load = _index_of(row_loop.body, "tile_offset_1")
    barrier = next(i for i, s in enumerate(row_loop.body) if is_barrier(s))
    assert load < barrier < row_loop.body.index(column_loop), code


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _bounded_first_column_then_update_all(x: torch.Tensor, rows: int) -> torch.Tensor:
    for tile0, tile1 in hl.tile(x.shape):
        if tile0.begin < rows:
            first = x[tile0, tile1.begin]
            x[tile0, tile1] = x[tile0, tile1] + first[:, None] + 1.0
    return x


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _bounded_update_all_or_first_column(x: torch.Tensor, rows: int) -> torch.Tensor:
    for tile0, tile1 in hl.tile(x.shape):
        if tile0.begin < rows:
            x[tile0, tile1] = x[tile0, tile1] + 1.0
        else:
            first = x[tile0, tile1.begin]
            x[tile0, tile1] = x[tile0, tile1] + first[:, None]
    return x


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _bounded_inner_first_column_then_update_all(
    x: torch.Tensor, rows: int
) -> torch.Tensor:
    for tile0 in hl.tile(x.size(0)):
        if tile0.begin < rows:
            for tile1 in hl.tile(x.size(1)):
                first = x[tile0, tile1.begin]
                x[tile0, tile1] = x[tile0, tile1] + first[:, None] + 1.0
    return x


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _bounded_then_flagged_first_column_then_update_all(
    x: torch.Tensor, flags: torch.Tensor, rows: int
) -> torch.Tensor:
    for tile0, tile1 in hl.tile(x.shape):
        if tile0.begin < rows:
            if flags[tile0.begin] > 0:
                first = x[tile0, tile1.begin]
                x[tile0, tile1] = x[tile0, tile1] + first[:, None] + 1.0
    return x


# One thread per element: the grid body has no lane loop.
_ELEMENTWISE_THREADS_CONFIG = {
    "block_sizes": [4, 64],
    "num_threads": [4, 64],
    "cute_vector_widths": [1, 1],
}


def _branches(node: ast.AST) -> list[ast.If]:
    return [child for child in ast.walk(node) if isinstance(child, ast.If)]


def test_racing_accesses_inside_a_uniform_branch_get_a_barrier_inside_it() -> None:
    # ``tile0.begin < rows`` is one value per CTA (a grid tile's begin and a
    # kernel argument), so every thread takes the branch or none does and the
    # barrier between the first column's load and the update goes inside it.
    code = _generate(
        _bounded_first_column_then_update_all,
        (torch.empty((8, 256)), 4),
        **_ELEMENTWISE_THREADS_CONFIG,
    )
    function = _kernel_function(code)
    (branch,) = _branches(function)
    assert len(_barriers(function)) == len(_barriers(branch)) == 1, code
    _one_barrier_between(branch.body, "tile_offset_1) *", ".store(")


def test_two_sides_of_a_uniform_branch_are_not_ordered_against_each_other() -> None:
    # The CTA runs one side of the branch, so only the ``else`` side's own
    # race needs a barrier; the plain update on the other side races with
    # nothing.
    code = _generate(
        _bounded_update_all_or_first_column,
        (torch.empty((8, 256)), 4),
        **_ELEMENTWISE_THREADS_CONFIG,
    )
    function = _kernel_function(code)
    (branch,) = _branches(function)
    assert len(_barriers(function)) == 1 and not _barriers(branch.body[0]), code
    _one_barrier_between(branch.orelse, "tile_offset_1) *", ".store(")


def test_device_loop_inside_a_uniform_branch_gets_its_barrier() -> None:
    # The device loop's own race is ordered inside its body, which every
    # thread runs the same number of times under a uniform branch.
    code = _generate(
        _bounded_inner_first_column_then_update_all,
        (torch.empty((8, 256)), 4),
        **_INNER_THREADED_COLUMNS_CONFIG,
    )
    function = _kernel_function(code)
    (device_loop,) = _loops(function, "tile_offset_1")
    assert len(_barriers(function)) == 1, code
    _one_barrier_between(device_loop.body, "tile_offset_1) *", ".store(")


# Four rows per thread around one column per thread: the row axis is a lane
# loop, the column axis is shared by the threads.
_ROWS_PER_THREAD_THREADED_COLUMNS_CONFIG = {
    "block_sizes": [4, 64],
    "num_threads": [1, 64],
    "cute_vector_widths": [1, 1],
}


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _flagged_first_column_update_of_a_fresh_output(
    x: torch.Tensor, flags: torch.Tensor
) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile0, tile1 in hl.tile(x.shape):
        out[tile0, tile1] = x[tile0, tile1]
        if flags[tile0.begin] > 0:
            first = out[tile0, tile1.begin]
            out[tile0, tile1] = out[tile0, tile1] + first[:, None] + 1.0
    return out


def test_racing_accesses_in_an_unwritten_flag_branch_get_a_barrier_inside_it() -> None:
    # Every thread loads ``flags`` at the tile's begin and nothing in the
    # kernel can write it (only the fresh ``out`` is written), so the flag is
    # one value per CTA and the first column's race gets its barrier in the
    # branch.
    code = _generate(
        _flagged_first_column_update_of_a_fresh_output,
        (torch.empty((8, 256)), torch.empty(8)),
        **_ELEMENTWISE_THREADS_CONFIG,
    )
    function = _kernel_function(code)
    (branch,) = _branches(function)
    assert len(_barriers(branch)) == 1, code
    _one_barrier_between(branch.body, "tile_offset_1) *", ".store(")


def test_argument_flag_proof_survives_the_bind_tensors_being_freed() -> None:
    # ``flags`` and the in-place ``x`` are both arguments: only the bound
    # kernel's cache-keyed storage-disjointness fact proves the flag
    # unwritten.  The bound kernel holds the bind's tensors weakly; a second
    # config compiled after they are freed must reach the decision the first
    # did, from the recorded fact.
    x = torch.empty((8, 256))
    flags = torch.empty(8)
    configs = (
        _ELEMENTWISE_THREADS_CONFIG,
        {**_ELEMENTWISE_THREADS_CONFIG, "block_sizes": [2, 64], "num_threads": [2, 64]},
    )
    with mock_cuda_unavailable():
        bound = cpu_bind(_flagged_first_column_then_update_all, (x, flags))
        first = bound.to_code(helion.Config.from_dict(configs[0]))
        del x, flags
        gc.collect()
        assert all(ref() is None for ref in bound._runtime_tensor_refs_by_name.values())
        second = bound.to_code(helion.Config.from_dict(configs[1]))
    for code in (first, second):
        (branch,) = _branches(_kernel_function(code))
        assert _barriers(branch), code


def test_uniform_branch_inside_a_lane_loop_gets_its_barrier() -> None:
    # Each row lane's pass runs the branch whole; the first column's load
    # reads the row lane, so it repeats nothing, and the column threads'
    # race in each pass is ordered by a barrier inside the branch.
    code = _generate(
        _bounded_first_column_then_update_all,
        (torch.empty((8, 256)), 4),
        **_ROWS_PER_THREAD_THREADED_COLUMNS_CONFIG,
    )
    function = _kernel_function(code)
    (row_loop,) = _loops(function, "lane_0")
    (branch,) = _branches(row_loop)
    assert len(_barriers(function)) == len(_barriers(branch)) == 1, code
    _one_barrier_between(branch.body, "tile_offset_1) *", ".store(")


def test_loaded_branch_inside_a_uniform_one_still_rejects_its_race() -> None:
    # A flag the kernel may overwrite (it aliases ``x``) is a per-thread value,
    # so its branch stays divergent inside a uniform one.
    x = torch.empty((8, 256))
    with pytest.raises(exc.BackendUnsupported, match="race on x inside a branch"):
        _generate(
            _bounded_then_flagged_first_column_then_update_all,
            (x, _flags_aliasing(x), 4),
            **_ELEMENTWISE_THREADS_CONFIG,
        )


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _flagged_update_all(x: torch.Tensor, flags: torch.Tensor) -> torch.Tensor:
    for tile0, tile1 in hl.tile(x.shape):
        if flags[tile0.begin] > 0:
            x[tile0, tile1] = x[tile0, tile1] * 2.0 + 1.0
    return x


# Each thread walks the 16 columns of its row in a lane loop.
_ROW_PER_THREAD_CONFIG = {
    "block_sizes": [4, 16],
    "num_threads": [4, 1],
    "cute_vector_widths": [1, 1],
}


def test_first_column_load_leaves_the_lane_loop_of_its_row() -> None:
    # The first column's load reads no lane: the placement runs it once,
    # before the loop and so before every lane's store.
    code = _generate(
        _first_column_then_update_all,
        (torch.empty((8, 64)),),
        **_ROW_PER_THREAD_CONFIG,
    )
    function = _kernel_function(code)
    (lane_loop,) = _loops(function, "lane_1")
    first = _index_of(function.body, "Int32(tile_offset_1) *")
    assert first < function.body.index(lane_loop), code
    assert "Int32(tile_offset_1) *" not in ast.unparse(lane_loop), code


@pytest.mark.parametrize(
    ("kernel", "args"),
    [
        pytest.param(
            _flagged_first_column_then_update_all,
            (torch.empty((8, 64)), torch.empty(8)),
            id="loaded_condition",
        ),
        pytest.param(
            _bounded_first_column_then_update_all,
            (torch.empty((8, 64)), 4),
            id="uniform_condition",
        ),
    ],
)
def test_first_column_load_in_a_branch_inside_a_lane_loop_rejects_the_config(
    kernel: object, args: tuple[object, ...]
) -> None:
    # A branch is emitted whole inside the lane loop, so each lane would
    # re-read the first column after lane 0 stored to it: no nest of the
    # branch is the tile program.
    with pytest.raises(
        exc.BackendUnsupported,
        match="lane-invariant load of x would repeat .* inside a branch",
    ):
        _generate(kernel, args, **_ROW_PER_THREAD_CONFIG)  # pyrefly: ignore [bad-argument-type]


def test_per_lane_branch_inside_a_lane_loop_keeps_the_config() -> None:
    # Every statement of the branch reads the lane: repeating the branch per
    # lane runs each lane's own update once.
    code = _generate(
        _flagged_update_all,
        (torch.empty((8, 64)), torch.empty(8)),
        **_ROW_PER_THREAD_CONFIG,
    )
    (lane_loop,) = _loops(_kernel_function(code), "lane_1")
    assert any(isinstance(node, ast.If) for node in ast.walk(lane_loop)), code


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _first_column_update_in_a_while_loop(x: torch.Tensor, iters: int) -> torch.Tensor:
    for tile0, tile1 in hl.tile(x.shape):
        steps = torch.zeros([], device=x.device, dtype=torch.int32)
        while steps < iters:
            first = x[tile0, tile1.begin]
            x[tile0, tile1] = x[tile0, tile1] + first[:, None] + 1.0
            steps = steps + 1
    return x


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _first_column_reads_in_a_device_loop(
    x: torch.Tensor, y: torch.Tensor, reps: int
) -> torch.Tensor:
    for tile0, tile1 in hl.tile(x.shape):
        for rep in hl.grid(reps):
            first = x[tile0, tile1.begin]
            y[tile0, tile1] = first[:, None] + rep
    return y


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _first_column_reads_in_a_device_loop_then_update_all(
    x: torch.Tensor, y: torch.Tensor, reps: int
) -> torch.Tensor:
    for tile0, tile1 in hl.tile(x.shape):
        for rep in hl.grid(reps):
            first = x[tile0, tile1.begin]
            y[tile0, tile1] = first[:, None] + rep
        x[tile0, tile1] = x[tile0, tile1] + 1.0
    return y


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _bounded_first_column_reads_in_a_device_loop_then_update_all(
    x: torch.Tensor, y: torch.Tensor, rows: int, reps: int
) -> torch.Tensor:
    for tile0, tile1 in hl.tile(x.shape):
        if tile0.begin < rows:
            for rep in hl.grid(reps):
                first = x[tile0, tile1.begin]
                y[tile0, tile1] = first[:, None] + rep
            x[tile0, tile1] = x[tile0, tile1] + 1.0
    return y


@pytest.mark.parametrize(
    ("kernel", "args", "reason"),
    [
        pytest.param(
            _first_column_update_in_a_while_loop,
            (torch.empty((8, 64)), 1),
            "lane-invariant load of x in a loop repeated whole once per lane_1 "
            "meets a per-lane store to it",
            id="while_loop",
        ),
        pytest.param(
            _first_column_reads_in_a_device_loop_then_update_all,
            (torch.empty((8, 64)), torch.empty((8, 64)), 2),
            "lane-invariant load of x would repeat .* from a loop repeated whole",
            id="device_loop_then_store",
        ),
        pytest.param(
            _bounded_first_column_reads_in_a_device_loop_then_update_all,
            (torch.empty((8, 64)), torch.empty((8, 64)), 4, 2),
            "lane-invariant load of x would repeat .* from a loop repeated whole",
            id="device_loop_then_store_in_a_branch",
        ),
    ],
)
def test_first_column_load_in_a_loop_inside_a_lane_loop_rejects_the_config(
    kernel: object, args: tuple[object, ...], reason: str
) -> None:
    # The loop runs whole once per lane of the row, so each lane's pass
    # would re-read the first column: after the store in the loop (a
    # ``while`` loop is a loop too) or after the update following the loop,
    # which lane 0 has already applied.
    with pytest.raises(exc.BackendUnsupported, match=reason):
        _generate(kernel, args, **_ROW_PER_THREAD_CONFIG)  # pyrefly: ignore [bad-argument-type]


def test_first_column_load_in_a_device_loop_alone_keeps_the_config() -> None:
    # Nothing stores to x: each lane's pass of the device loop re-reads the
    # same first column.
    code = _generate(
        _first_column_reads_in_a_device_loop,
        (torch.empty((8, 64)), torch.empty((8, 64)), 2),
        **_ROW_PER_THREAD_CONFIG,
    )
    (lane_loop,) = _loops(_kernel_function(code), "lane_1")
    (device_loop,) = _loops(lane_loop, "tile_offset_2")
    assert "Int32(tile_offset_1) *" in ast.unparse(device_loop), code


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _if_tile_id_and_end(x: torch.Tensor, skip: int) -> torch.Tensor:
    for tile0 in hl.tile(x.size(0)):
        if tile0.id != skip and tile0.end <= x.size(0):
            x[tile0, :] = x[tile0, :] + 1.0
    return x


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _if_loaded_flag(x: torch.Tensor, flags: torch.Tensor) -> torch.Tensor:
    for tile0 in hl.tile(x.size(0)):
        if flags[tile0.begin] > 0:
            x[tile0, :] = x[tile0, :] + 1.0
    return x


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _if_device_loop_tile(x: torch.Tensor) -> torch.Tensor:
    for tile0 in hl.tile(x.size(0)):
        for tile1 in hl.tile(x.size(1)):
            if tile1.begin == 0:
                x[tile0, tile1] = x[tile0, tile1] + 1.0
    return x


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _if_loaded_flag_into_fresh_output(
    x: torch.Tensor, flags: torch.Tensor
) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile0 in hl.tile(x.size(0)):
        if flags[tile0.begin] > 0:
            out[tile0, :] = x[tile0, :] + 1.0
    return out


@pytest.mark.parametrize(
    ("kernel", "args", "uniform"),
    [
        pytest.param(
            _if_tile_id_and_end, (torch.empty(8, 256), 1), True, id="grid_tile"
        ),
        pytest.param(
            _if_loaded_flag_into_fresh_output,
            (torch.empty(8, 256), torch.empty(8)),
            True,
            id="unwritten_loaded_value",
        ),
        pytest.param(
            _if_loaded_flag,
            (torch.empty(8, 256), torch.empty(8)),
            True,
            id="argument_flag_proven_apart_at_runtime",
        ),
        pytest.param(
            _if_loaded_flag,
            (_aliased := torch.empty(8, 256), _flags_aliasing(_aliased)),
            False,
            id="flag_aliasing_a_written_argument",
        ),
        pytest.param(
            _if_device_loop_tile, (torch.empty(8, 256),), False, id="device_loop_tile"
        ),
    ],
)
def test_block_uniform_proves_only_cta_uniform_conditions(
    kernel: object, args: tuple[object, ...], uniform: bool
) -> None:
    # A grid tile's id and end against a kernel argument and a tensor size
    # are one value per CTA, and so is a load of ``flags`` at the tile's
    # begin while the kernel writes only a fresh allocation, or writes the
    # argument ``x`` that this launch's storages (the bound kernel's
    # cache-keyed disjointness fact) keep apart from ``flags``.  Passed as a
    # view of ``x`` the flag may change under the threads; a device loop's
    # tile is outside the proof (it fails closed).
    with mock_cuda_unavailable():
        bound = cpu_bind(kernel, args)
    host_function = bound.host_function
    assert host_function is not None
    (condition,) = {
        node.args[0]
        for graph in host_function.device_ir.graphs
        # The rolled-reduction copy of a branch takes its condition as a
        # placeholder, which the proof never accepts.
        if not isinstance(graph, ReductionLoopGraphInfo)
        for node in graph.graph.nodes
        if node.target is _tracing_ops._if
    }
    with bound.env, host_function:
        assert block_uniform(condition) is uniform


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _matmul_with_bias(
    x: torch.Tensor, y: torch.Tensor, bias: torch.Tensor
) -> torch.Tensor:
    m, k = x.size()
    _, n = y.size()
    out = torch.empty(
        [m, n], dtype=torch.promote_types(x.dtype, y.dtype), device=x.device
    )
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], y[tile_k, tile_n])
        out[tile_m, tile_n] = acc + bias[tile_n]
    return out


@pytest.mark.parametrize("impl", ["universal", "warp"])
def test_universal_mma_single_thread_axis(
    impl: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HELION_CUTE_MMA_IMPL", impl)
    dtype = torch.float16 if impl == "warp" else torch.float32
    with patch_cute_mma_support(default_cute_mma_support()):
        code = _generate(
            _matmul_with_bias,
            (
                torch.ones(64, 128, dtype=dtype),
                torch.ones(128, 64, dtype=dtype),
                torch.ones(64, dtype=dtype),
            ),
            block_sizes=[16, 64, 16],
            num_threads=[1, 32, 0],
        )
    # The warp atom requires N=8. Even when warp is requested, this
    # wider output uses the universal atom with a serial row axis.
    assert "cute.nvgpu.MmaUniversalOp(" in code
    read = next(line for line in code.splitlines() if "= smem_c_t[" in line)
    assert "cutlass.Int32(lane_0)" in read


@pytest.mark.parametrize(
    ("tile", "threads", "axis", "prefetch"),
    [
        ([8, 32, 8], [1, 32, 0], 0, True),
        ([32, 8, 8], [32, 1, 0], 1, True),
        ([8, 16, 128], [8, 1, 0], 1, False),
    ],
)
def test_simt_gemm_single_thread_axis(
    tile: list[int], threads: list[int], axis: int, prefetch: bool
) -> None:
    code = _generate(
        helion.kernel(
            _matmul_with_bias.fn,
            backend="cute",
            static_shapes=True,
            dot_precision="ieee",
            autotune_effort="none",
        ),
        (torch.ones(64, 256), torch.ones(256, 64), torch.ones(64)),
        block_sizes=tile,
        num_threads=threads,
        cute_simt_mma=True,
    )
    # The GEMM runs once. Each lane adds the bias to its own result.
    assert code.index("cute.math.fma(") < code.index(f"for lane_{axis} in range(")
    read = next(line for line in code.splitlines() if "= simt_sC[" in line)
    assert f"cutlass.Int32(lane_{axis})" in read
    assert ("simt_stage_a" in code) == prefetch
    if not prefetch:
        assert "simt_sA[_simt_k, _simt_i] =" in code
        assert "simt_sB[_simt_k, _simt_i] =" in code


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _matmul_and_copy(
    a: torch.Tensor, b: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    m, k = a.size()
    n = b.size(1)
    out = torch.empty([m, n], device=a.device, dtype=torch.float32)
    copy = torch.empty_like(a)
    for i, j in hl.tile([m, n]):
        acc = hl.zeros([i, j], dtype=torch.float32)
        for r in hl.tile(k):
            acc = torch.addmm(acc, a[i, r], b[r, j])
        out[i, j] = acc + 1.0
    for i, j in hl.tile([m, k]):
        copy[i, j] = a[i, j]
    return out, copy


_MATMUL_AND_COPY: dict[str, object] = {
    "block_sizes": [32, 16, 16, 32, 32],
    "num_threads": [16, 16, 0, 32, 32],
    "epilogue_subtile": 2,
}


def test_split_exchange_uses_the_matmul_threads() -> None:
    # x >= 16 writes past the allocation. y >= 16 wraps onto a live writer.
    args = (torch.empty(32, 32, dtype=torch.bfloat16),) * 2
    code = _generate(_matmul_and_copy, args, **_MATMUL_AND_COPY)
    assert "block=(32, 32, 1)" in code
    assert (
        "tile_active = cutlass.Int32(cute.arch.thread_idx()[0]) < 16 and "
        "cutlass.Int32(cute.arch.thread_idx()[1]) < 16" in code
    )
    (lane,) = _loops(_kernel_function(code), "lane_0")
    barrier = _index_of(lane.body, "cute.arch.sync_threads()")
    stage = lane.body[barrier - 1]
    assert isinstance(stage, ast.If) and ast.unparse(stage.test) == "tile_active"
    for read in lane.body[barrier + 1 : barrier + 3]:
        assert isinstance(read, ast.Assign) and isinstance(read.value, ast.IfExp)
        assert ast.unparse(read.value.test) == "tile_active"

    # Check the emitted addresses of every participating lane against alloc_smem.
    ((_, nbytes, _),) = smem_allocations(code)
    assert nbytes == 512 * 4
    definitions = _collect_definitions([list(ast.walk(ast.parse(code)))])
    indices = _IndexEvaluator(
        definitions,
        {"tile_offset_0": 0, "tile_offset_1": 0},
        {0: np.arange(16)[:, None], 1: np.arange(16)[None, :]},
    )
    slots = [
        node.slice
        for node in ast.walk(lane)
        if isinstance(node, ast.Subscript) and ast.unparse(node.value) == "split_smem"
    ]
    assert len(slots) == 3
    assert isinstance(lane.iter, ast.Call)
    for step in range(ast.literal_eval(lane.iter.args[0])):
        indices.set_lanes({"lane_0": step})
        for slot in slots:
            values = indices.eval(slot)
            assert isinstance(values, np.ndarray)
            assert values.min() >= 0 and values.max() < nbytes // 4


@pytest.mark.cuda
@skipIfNotCUDA()
def test_split_exchange_beside_a_wider_copy_matches_eager() -> None:
    torch.manual_seed(0)
    a, b = (
        torch.randint(-4, 5, (32, 32), device=DEVICE, dtype=torch.bfloat16)
        for _ in range(2)
    )
    code, result = code_and_output(_matmul_and_copy, (a, b), **_MATMUL_AND_COPY)
    assert "split_smem" in code
    torch.testing.assert_close(result, (a.float() @ b.float() + 1.0, a), rtol=0, atol=0)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _full_rows(
    x: torch.Tensor, y: torch.Tensor, second: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    first = torch.empty_like(x)
    for r in hl.tile(x.size(0)):
        first[r, :] = x[r, :] * 2
    for s in hl.tile(y.size(0)):
        second[s, 4 : y.size(1) + 4] = y[s, :] * 2
    return first, second


@pytest.mark.parametrize(("trip", "threads"), [(None, 0), (8, 0), (None, 8)])
def test_narrow_full_row_preserves_both_margins(trip: int | None, threads: int) -> None:
    # In a two-trip row, thread 8 of the first trip aliases thread 0
    # of the next trip even where its column is inside the row.
    x = torch.randn(2, 32)
    y = torch.randn(3, 16)
    second = torch.full((3, 24), -99.0)
    expected = second.clone()
    expected[:, 4:-4] = y * 2
    args = (x, y, second)
    code = _generate(
        _full_rows,
        args,
        block_sizes=[1, 1],
        reduction_loops=[None, trip],
        num_threads=[0, 0, 32, threads],
    )
    if threads:
        assert "cutlass.Int32(synthetic_lane_3) * 8" in code
    assert "block=(32, 1, 1)" in code
    actual, _ = execute_pointwise_thread_program(
        code, args, expected_writes=x.numel() + y.numel()
    )
    torch.testing.assert_close(actual, (x * 2, expected))


def test_narrow_full_row_guards_hoisted_packets() -> None:
    # Even a whole packet inside the tensor can belong to another trip:
    # thread 16 of trip 0 would read and store the first pair of trip 1.
    code = _generate(
        _full_rows,
        tuple(
            torch.empty(*shape, dtype=torch.bfloat16)
            for shape in [(2, 64), (3, 128), (3, 136)]
        ),
        block_sizes=[1, 1],
        reduction_loops=[None, 32],
        num_threads=[0, 0, 64, 16],
        cute_vector_widths=[1, 2, 1, 1],
    )
    assert "block=(64, 1, 1)" in code
    guard = (
        "cutlass.Int32(cute.arch.thread_idx()[0]) < 16 and reduction_lane_base_3 < 128"
    )
    assert f"mask_3 = {guard}" in code
    assert re.search(
        r"_unroll_vec_0 = cute.arch.load\(y.iterator .*"
        + re.escape(f" if {guard} else y.iterator"),
        code,
    )
    assert re.search(
        r"if mask_3:\s+\(second\.iterator .*4 \+ rindex_3.*\.store\(", code
    )


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _ranks_beside_a_wider_row(
    x: torch.Tensor, y: torch.Tensor, ranks: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    first = torch.empty_like(x)
    for r in hl.tile(x.size(0)):
        first[r, :] = x[r, :] * 2
    for s in hl.tile(y.size(0)):
        values, _indices = torch.topk(y[s, :], ranks.size(1), -1)
        ranks[s, :] = values
    return first, ranks


_RANKS_CONFIG: dict[str, object] = {
    "block_sizes": [4, 1],
    "num_threads": [4, 0, 0, 0],
}


def test_ranks_stay_on_the_threads_of_the_sorted_row() -> None:
    # Rank 9 of 24 sits on thread 9 of the sorted row, while a row of 24
    # has 8 threads. The store must reach that thread.
    args = torch.empty(4, 32), torch.empty(1, 32), torch.empty(1, 24)
    code = _generate(_ranks_beside_a_wider_row, args, **_RANKS_CONFIG)
    assert "cutlass.Int32(synthetic_lane_3) * 8" in code
    assert "mask_3 = indices_3 < 24" in code


@pytest.mark.cuda
@skipIfNotCUDA()
def test_ranks_beside_a_wider_row_match_eager() -> None:
    torch.manual_seed(0)
    x, y = torch.randn(4, 32, device=DEVICE), torch.randn(1, 32, device=DEVICE)
    ranks = torch.full((1, 24), -99.0, device=DEVICE)
    _code, result = code_and_output(
        _ranks_beside_a_wider_row, (x, y, ranks), **_RANKS_CONFIG
    )
    torch.testing.assert_close(result, (x * 2, y.topk(24, -1)[0]), rtol=0, atol=0)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _flags_beside_ranks(
    x: torch.Tensor, y: torch.Tensor, z: torch.Tensor, ranks: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    first = torch.empty_like(x)
    flags = torch.empty_like(z, dtype=torch.uint8)
    for r in hl.tile(x.size(0)):
        first[r, :] = x[r, :] * 2
    for t in hl.tile(z.size(0)):
        flags[t, :] = (z[t, :] > 0).view(torch.uint8)
    for s in hl.tile(y.size(0)):
        values, _indices = torch.topk(y[s, :], ranks.size(1), -1)
        ranks[s, :] = values
    return first, flags, ranks


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _flags_and_ranks(
    x: torch.Tensor, y: torch.Tensor, z: torch.Tensor, ranks: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    first = torch.empty_like(x)
    flags = torch.empty_like(z, dtype=torch.uint8)
    for r in hl.tile(x.size(0)):
        first[r, :] = x[r, :] * 2
    for s in hl.tile(y.size(0)):
        values, _indices = torch.topk(y[s, :], ranks.size(1), -1)
        ranks[s, :] = values
        flags[s, :] = (z[s, :] > 0).view(torch.uint8)
    return first, flags, ranks


_FLAGS_CONFIG: dict[str, object] = {
    "block_sizes": [1, 1, 1],
    "num_threads": [0, 0, 0, 0, 8],
}


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _counts_and_ranks(
    x: torch.Tensor, y: torch.Tensor, z: torch.Tensor, ranks: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    first = torch.empty_like(x)
    counts = torch.zeros_like(z)
    for r in hl.tile(x.size(0)):
        first[r, :] = x[r, :] * 2
    for s in hl.tile(y.size(0)):
        values, _indices = torch.topk(y[s, :], ranks.size(1), -1)
        ranks[s, :] = values
        hl.atomic_add(counts, [s, slice(None)], z[s, :])
    return first, counts, ranks


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _prefix_and_ranks(
    x: torch.Tensor, y: torch.Tensor, z: torch.Tensor, ranks: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    first = torch.empty_like(x)
    prefix = torch.empty_like(z)
    for r in hl.tile(x.size(0)):
        first[r, :] = x[r, :] * 2
    for s in hl.tile(y.size(0)):
        values, _indices = torch.topk(y[s, :], ranks.size(1), -1)
        ranks[s, :] = values
        prefix[s, :] = torch.cumsum(z[s, :], -1)
    return first, prefix, ranks


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _shares_and_ranks(
    x: torch.Tensor, y: torch.Tensor, z: torch.Tensor, ranks: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    first = torch.empty_like(x)
    shares = torch.empty_like(z)
    for r in hl.tile(x.size(0)):
        first[r, :] = x[r, :] * 2
    for s in hl.tile(y.size(0)):
        values, _indices = torch.topk(y[s, :], ranks.size(1), -1)
        ranks[s, :] = values
        shares[s, :] = z[s, :] / z[s, :].sum(-1)[:, None]
    return first, shares, ranks


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _prefix_of_products_and_ranks(
    x: torch.Tensor, y: torch.Tensor, z: torch.Tensor, ranks: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    first = torch.empty_like(x)
    prefix = torch.empty_like(z)
    for r in hl.tile(x.size(0)):
        first[r, :] = x[r, :] * 2
    for s in hl.tile(y.size(0)):
        values, _indices = torch.topk(y[s, :], ranks.size(1), -1)
        ranks[s, :] = values
        prefix[s, :] = torch.cumsum(z[s, :] * 2, -1)
    return first, prefix, ranks


_SCAN_CONFIG: dict[str, object] = {"block_sizes": [1, 1], "num_threads": [0, 0, 0, 8]}


def test_a_row_of_ranks_stores_the_scan_of_its_own_threads() -> None:
    # Of 32 threads, 24 hold a rank of 24 and 8 a prefix of the row. Thread 8
    # adds up from z[s, 8] on, and must not store that over prefix[s, 8].
    args = tuple(torch.empty(64, n) for n in (32, 32, 24, 24))
    for kernel in (_prefix_and_ranks, _prefix_of_products_and_ranks):
        code = _generate(kernel, args, **_SCAN_CONFIG)
        guards = re.findall(r"if (.*):\n +\((ranks|prefix)\.iterator", code)
        assert guards == [
            ("mask_3 and indices_1 - 0 < 24", "ranks"),
            ("mask_3 and cutlass.Int32(cute.arch.thread_idx()[0]) < 8", "prefix"),
        ]
    with pytest.raises(exc.BackendUnsupported, match="spans 8 lanes"):
        _generate(_shares_and_ranks, args, **_SCAN_CONFIG)


@pytest.mark.cuda
@skipIfNotCUDA()
@pytest.mark.parametrize(
    ("kernel", "factor"), [(_prefix_and_ranks, 1), (_prefix_of_products_and_ranks, 2)]
)
def test_a_prefix_beside_ranks_matches_eager(kernel: object, factor: int) -> None:
    torch.manual_seed(0)
    x, y = torch.randn(10, 32, device=DEVICE), torch.randn(64, 32, device=DEVICE)
    z = torch.randint(1, 9, (64, 24), device=DEVICE).float()
    ranks = torch.empty(64, 24, device=DEVICE)
    _code, result = code_and_output(kernel, (x, y, z, ranks), **_SCAN_CONFIG)
    expected = x * 2, (z * factor).cumsum(-1), y.topk(24, -1)[0]
    torch.testing.assert_close(result, expected, rtol=0, atol=0)


def test_a_row_as_long_as_the_ranks_keeps_its_guard() -> None:
    # z has 24 columns, one for each rank of the top-k in the next loop. Its
    # loop has 8 threads, so thread 9 must not store flags[t, 9].
    args = tuple(torch.empty(4, n) for n in (32, 32, 24, 24))
    code = _generate(_flags_beside_ranks, args, **_FLAGS_CONFIG)
    row = "cutlass.Int32(cute.arch.thread_idx()[0]) < 8 and indices_3 < 24"
    assert re.findall(r"mask_3 = (.*)", code) == [row, "indices_3 < 24"]
    # In one loop the ranks need 24 threads and the atomic add 8.  (A flag
    # is its thread's own: _flags_and_ranks runs there.)
    with pytest.raises(exc.BackendUnsupported, match="the results of a top-k"):
        _generate(_counts_and_ranks, args, **_SCAN_CONFIG)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _ranks_and_ones(
    x: torch.Tensor, y: torch.Tensor, ranks: torch.Tensor, ones: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    first = torch.empty_like(x)
    for r in hl.tile(x.size(0)):
        first[r, :] = x[r, :] * 2
    for s in hl.tile(y.size(0)):
        values, _indices = torch.topk(y[s, :], ranks.size(1), -1)
        ranks[s, :] = values
        ones[s] = hl.zeros([s], dtype=torch.float32) + 1.0
    return first, ranks, ones


def test_ranks_as_long_as_a_block_hint_take_their_threads() -> None:
    # hl.zeros([s]) has the size of a block. Its hint is 64, but it is no row
    # of 64 ranks.
    args = torch.empty(4, 128), torch.empty(4, 128), torch.empty(4, 64), torch.empty(4)
    code = _generate(
        _ranks_and_ones, args, block_sizes=[1, 1], num_threads=[0, 0, 0, 16]
    )
    assert "mask_3 = indices_3 < 64" in code


@pytest.mark.cuda
@skipIfNotCUDA()
@pytest.mark.parametrize(
    ("kernel", "config"),
    [(_flags_beside_ranks, _FLAGS_CONFIG), (_flags_and_ranks, _SCAN_CONFIG)],
)
def test_flags_beside_ranks_match_eager(
    kernel: object, config: dict[str, object]
) -> None:
    torch.manual_seed(0)
    x, y = torch.randn(10, 32, device=DEVICE), torch.randn(64, 32, device=DEVICE)
    z = torch.randn(64, 24, device=DEVICE)
    ranks = torch.full((64, 24), -99.0, device=DEVICE)
    code, result = code_and_output(kernel, (x, y, z, ranks), **config)
    assert _OWN_BYTE in code
    expected = x * 2, (z > 0).view(torch.uint8), y.topk(24, -1)[0]
    torch.testing.assert_close(result, expected, rtol=0, atol=0)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _view_narrow_row(
    x: torch.Tensor, y: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    first = torch.empty_like(x)
    second = torch.empty_like(y, dtype=torch.uint8)
    for r in hl.tile(x.size(0)):
        first[r, :] = x[r, :] * 2
    for s in hl.tile(y.size(0)):
        second[s, :] = (y[s, :] > 0).view(torch.uint8)
    return first, second


@pytest.mark.cuda
@skipIfNotCUDA()
def test_narrow_full_row_view_matches_eager() -> None:
    # Idle threads must not overwrite the ones in the next row.
    x = torch.randn(10, 32, device=DEVICE)
    y = torch.ones(64, 16, device=DEVICE)
    code, result = code_and_output(_view_narrow_row, (x, y), block_sizes=[1, 1])
    assert _OWN_BYTE in code
    torch.testing.assert_close(result, (x * 2, (y > 0).view(torch.uint8)))


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _view_flags(y: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(y, dtype=torch.uint8)
    for s in hl.tile(y.size(0)):
        out[s, :] = (y[s, :] > 0).view(torch.uint8)
    return out


@pytest.mark.cuda
@skipIfNotCUDA()
def test_single_root_boolean_view_matches_eager() -> None:
    y = torch.randn(4, 16, device=DEVICE)
    code, result = code_and_output(_view_flags, (y,), block_sizes=[1])
    assert "tile_active" not in code
    assert _OWN_BYTE in code
    assert "alloc_smem" not in code
    torch.testing.assert_close(result, (y > 0).view(torch.uint8))


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _view_bool_storage(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    data = torch.empty_like(x, dtype=torch.uint8)
    mask = torch.empty_like(x, dtype=torch.int32)
    for t in hl.tile(x.size(0)):
        row = x[t, :]
        data[t, :] = row.view(torch.uint8)
        mask[t, :] = row.int()
    return data, mask


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _view_reshaped_bool(x: torch.Tensor) -> torch.Tensor:
    data = torch.empty_like(x, dtype=torch.uint8)
    for t in hl.tile(x.size(0)):
        row = x[t, :].clone().unsqueeze(1).view(torch.bool)
        data[t, :] = row.view(torch.uint8).squeeze(1)
    return data


@pytest.mark.parametrize("kernel", [_view_bool_storage, _view_reshaped_bool])
def test_boolean_view_uses_one_load(kernel: object) -> None:
    code = _generate(kernel, (torch.empty(17, 16, dtype=torch.bool),), block_sizes=[4])
    assert code.count(".load()") == 1
    assert "bool_byte != cutlass.Uint8(0)" in code
    assert "view_dtype_smem" not in code


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _view_bool_member(x: torch.Tensor, ptrs: torch.Tensor) -> torch.Tensor:
    data = torch.empty_like(x, dtype=torch.uint8)
    for t in hl.tile(x.size(0)):
        member = hl.stacktensor_like(x, ptrs[0].to(torch.uint64))
        data[t, :] = member[t, :].view(torch.uint8)
    return data


def test_boolean_view_reads_member_bytes() -> None:
    x = torch.empty(17, 16, dtype=torch.bool)
    ptrs = torch.empty(1, dtype=torch.int64)
    code = _generate(_view_bool_member, (x, ptrs), block_sizes=[4])
    read = next(line for line in code.splitlines() if "bool_byte = " in line)
    assert "cute.make_ptr(cutlass.Uint8," in read
    assert " if " in read and " else cutlass.Uint8(0)" in read
    assert "view_dtype_smem" not in code


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _view_uint8_via_bool(x: torch.Tensor) -> torch.Tensor:
    data = torch.empty_like(x)
    for t in hl.tile(x.size(0)):
        data[t, :] = x[t, :].view(torch.bool).view(torch.uint8)
    return data


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _view_bytes_twice(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    data = torch.empty_like(x)
    mask = torch.empty_like(x, dtype=torch.int32)
    for t in hl.tile(x.size(0)):
        signed = x[t, :].view(torch.bool).view(torch.int8)
        flags = signed.view(torch.bool)
        data[t, :] = flags.view(torch.uint8)
        mask[t, :] = flags.int()
    return data, mask


@pytest.mark.parametrize("kernel", [_view_uint8_via_bool, _view_bytes_twice])
def test_uint8_round_trip_uses_one_load(kernel: object) -> None:
    code = _generate(kernel, (torch.empty(17, 16, dtype=torch.uint8),), block_sizes=[4])
    assert code.count(".load()") == 1
    assert "view_dtype_smem" not in code


@pytest.mark.cuda
@skipIfNotCUDA()
def test_repeated_boolean_views_keep_bytes_and_predicates() -> None:
    raw = torch.tensor([0, 2, 128, 255], device=DEVICE, dtype=torch.uint8).repeat(17, 4)
    _, single = code_and_output(_view_uint8_via_bool, (raw,), block_sizes=[4])
    _, repeated = code_and_output(_view_bytes_twice, (raw,), block_sizes=[4])
    torch.testing.assert_close(single, raw)
    torch.testing.assert_close(repeated, (raw, (raw != 0).int()))


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _view_fp8_bytes(
    x: torch.Tensor, ptrs: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    plain = torch.empty_like(x, dtype=torch.uint8)
    table = torch.empty_like(plain)
    for t in hl.tile(x.size(0)):
        member = hl.stacktensor_like(x, ptrs[0].to(torch.uint64))
        plain[t, :] = x[t, :].view(torch.uint8)
        table[t, :] = member[t, :].view(torch.bool).view(torch.uint8)
    return plain, table


def test_fp8_views_bitcast_scalar_and_member_loads() -> None:
    x = torch.empty(16, 16, dtype=torch.float8_e4m3fn)
    ptrs = torch.empty(1, dtype=torch.int64)
    code = _generate(
        _view_fp8_bytes, (x, ptrs), block_sizes=[4], cute_vector_widths=[1, 1]
    )
    assert "cute.arch.load(x.iterator" in code
    assert "cute.make_ptr(cutlass.Float8E4M3FN," in code
    assert "cutlass.Float8E4M3FN(" not in code
    assert code.count(".bitcast(cutlass.Uint8)") == 2


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _joined_fp8_members(
    x: torch.Tensor, ptrs: torch.Tensor, mode: hl.constexpr
) -> torch.Tensor:
    last = 2 if mode == "carry" else 0
    out = torch.empty(
        (last + 1, x.size(0), x.size(1)), device=x.device, dtype=torch.uint8
    )
    for t in hl.tile(x.size(0)):
        first = hl.stacktensor_like(x, ptrs[0].to(torch.uint64))
        row = first[t, :]
        if mode == "carry":
            for j in hl.grid(2):
                out[j, t, :] = row.view(torch.uint8)
                member = hl.stacktensor_like(x, ptrs[j + 1].to(torch.uint64))
                row = member[t, :]
        elif t.begin == 0:
            if mode == "mixed":
                row = x[t, :]
            else:
                other = hl.stacktensor_like(x, ptrs[1].to(torch.uint64))
                row = other[t, :]
        out[last, t, :] = row.view(torch.uint8)
    return out


@pytest.mark.parametrize("mode", ["branch", "carry", "mixed"])
def test_joined_fp8_members(mode: str) -> None:
    # A table member loads Float8E4M3FN. Only the plain load brings a Uint8.
    x = torch.empty(16, 16, dtype=torch.float8_e4m3fn)
    ptrs = torch.empty(3, dtype=torch.int64)
    with mock_cuda_unavailable():
        bound = cpu_bind(_joined_fp8_members, (x, ptrs, mode))
        config = helion.Config(block_sizes=[4])
        if mode == "mixed":
            with pytest.raises(exc.BackendUnsupported, match="E4M3"):
                bound.to_code(config)
            return
        code = bound.to_code(config)
    assert "cute.make_ptr(cutlass.Float8E4M3FN," in code
    assert code.count(".bitcast(cutlass.Uint8)") == (2 if mode == "carry" else 1)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _captured_fp8_view(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty((2, x.size(0), x.size(1)), device=x.device, dtype=torch.uint8)
    for t in hl.tile(x.size(0)):
        row = x[t, :]
        for j in hl.grid(2):
            out[j, t, :] = row.view(torch.uint8)
    return out


def test_captured_fp8_view_keeps_raw_byte() -> None:
    x = torch.empty(17, 16, dtype=torch.float8_e4m3fn)
    code = _generate(_captured_fp8_view, (x,), block_sizes=[4])
    assert "cutlass.Float8E4M3FN(" not in code
    assert ".bitcast(cutlass.Uint8)" in code


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _view_carried_fp8_after(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x, dtype=torch.uint8)
    for t in hl.tile(x.size(0)):
        row = y[t, :].to(x.dtype)
        for _j in hl.grid(2):
            row = x[t, :]
        out[t, :] = row.view(torch.uint8)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _view_carried_fp8_inside(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty((2, x.size(0), x.size(1)), device=x.device, dtype=torch.uint8)
    for t in hl.tile(x.size(0)):
        row = x[t, :]
        for j in hl.grid(2):
            out[j, t, :] = row.view(torch.uint8)
            row = y[t, :].to(x.dtype)
    return out


@pytest.mark.parametrize("kernel", [_view_carried_fp8_inside, _view_carried_fp8_after])
def test_carried_fp8_view_needs_a_known_byte(kernel: object) -> None:
    x = torch.empty(17, 16, dtype=torch.float8_e4m3fn)
    y = torch.empty(17, 16, dtype=torch.float32)
    with pytest.raises(exc.BackendUnsupported, match="(?i)e4m3|fp8"):
        _generate(kernel, (x, y), block_sizes=[4])


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _fp8_rows_through_loops(
    x: torch.Tensor, y: torch.Tensor, mask: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    out = torch.empty((3, x.size(0), x.size(1)), device=x.device, dtype=x.dtype)
    selected = torch.empty((2, x.size(0), x.size(1)), device=x.device, dtype=x.dtype)
    for t in hl.tile(x.size(0)):
        row = x[t, :]
        for j in hl.grid(2):
            out[j, t, :] = row
            selected[j, t, :] = torch.where(mask[t, :], row, y[t, :])
        if t.begin == 0:
            row = y[t, :]
        out[2, t, :] = row
    return out, selected


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _fp8_pairs(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    joined = torch.empty_like(x)
    swapped = torch.empty_like(x)
    raw = torch.empty_like(x, dtype=torch.uint8)
    for t in hl.tile(x.size(0)):
        lo, hi = hl.split(x[t, :, :])
        swapped[t, :, 0] = hi
        swapped[t, :, 1] = lo
        raw[t, :, 0] = lo.view(torch.uint8)
        raw[t, :, 1] = hi.view(torch.uint8)
        joined[t, :, :] = hl.join(x[t, :, 0], x[t, :, 1])
    return joined, swapped, raw


def _fp8_row_inputs(device: str | torch.device) -> tuple[torch.Tensor, ...]:
    raw = torch.arange(17 * 16, device=device).to(torch.uint8).reshape(17, 16)
    mask = torch.arange(17 * 16, device=device).reshape(17, 16) % 3 == 0
    dtype = torch.float8_e4m3fn
    return raw.view(dtype), raw.flip(0).contiguous().view(dtype), mask


def test_fp8_rows_through_loops_keep_raw_bytes() -> None:
    # Each path holds the Uint8 of a load. Float8E4M3FN(row) would ask
    # for the number 1 of a stored 0x01.
    code = _generate(_fp8_rows_through_loops, _fp8_row_inputs("cpu"), block_sizes=[4])
    assert not re.search(r"cutlass\.Float8E4M3FN\((?:row|load)", code)
    byte = r"row\w*\.bitcast\(cutlass\.Float8E4M3FN\)"
    assert len(re.findall(rf"\.store\({byte}\)", code)) == 2
    assert len(re.findall(rf"where = {byte} if ", code)) == 1

    pairs = torch.empty(16, 8, 2, dtype=torch.float8_e4m3fn)
    code = _generate(_fp8_pairs, (pairs,), block_sizes=[4])
    assert not re.search(r"cutlass\.Float8E4M3FN\((?:split|join)", code)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _mixed_fp8_rows(
    x: torch.Tensor, y: torch.Tensor, select: hl.constexpr
) -> torch.Tensor:
    out = torch.empty_like(x)
    for t in hl.tile(x.size(0)):
        row = x[t, :]
        if t.begin == 0:
            row = y[t, :].to(x.dtype)
        out[t, :] = torch.where(y[t, :] > 0, row, x[t, :]) if select else row
    return out


@pytest.mark.parametrize("select", [False, True])
def test_a_mixed_fp8_row_is_declined(select: bool) -> None:
    x = torch.empty(17, 16, dtype=torch.float8_e4m3fn)
    with pytest.raises(exc.BackendUnsupported, match="on some paths only"):
        _generate(_mixed_fp8_rows, (x, torch.empty(17, 16), select), block_sizes=[4])


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _sorted_fp8_bytes(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x, dtype=torch.uint8)
    for t in hl.tile(x.size(0)):
        values, _ = torch.sort(x[t, :], -1)
        out[t, :] = values.view(torch.uint8)
    return out


def test_a_sorted_fp8_row_is_a_value() -> None:
    x = torch.empty(17, 16, dtype=torch.float8_e4m3fn)
    code = _generate(_sorted_fp8_bytes, (x,), block_sizes=[4])
    assert "cutlass.Float8E4M3FN(sorted_vals).bitcast(cutlass.Uint8)" in code


@pytest.mark.cuda
@skipIfNotCUDA()
def test_fp8_views_keep_storage_bytes() -> None:
    raw = torch.arange(256, device=DEVICE).to(torch.uint8).reshape(16, 16)
    x = raw.view(torch.float8_e4m3fn)
    ptrs = torch.tensor([x.data_ptr()], device=DEVICE, dtype=torch.int64)
    _, result = code_and_output(_view_fp8_bytes, (x, ptrs), block_sizes=[4])
    torch.testing.assert_close(result, (raw, raw))
    _, captured = code_and_output(_captured_fp8_view, (x,), block_sizes=[4])
    torch.testing.assert_close(captured, raw.expand(2, -1, -1))

    x, y, mask = _fp8_row_inputs(DEVICE)
    a, b = x.view(torch.uint8), y.view(torch.uint8)
    _, (rows, selected) = code_and_output(
        _fp8_rows_through_loops, (x, y, mask), block_sizes=[4]
    )
    last = torch.cat((b[:4], a[4:]))
    torch.testing.assert_close(rows.view(torch.uint8), torch.stack((a, a, last)))
    picked = torch.where(mask, a, b)
    torch.testing.assert_close(
        selected.view(torch.uint8), picked.expand(2, -1, -1).contiguous()
    )
    pairs = raw.reshape(16, 8, 2)
    _, (joined, swapped, split) = code_and_output(
        _fp8_pairs, (pairs.view(torch.float8_e4m3fn),), block_sizes=[4]
    )
    torch.testing.assert_close(joined.view(torch.uint8), pairs)
    torch.testing.assert_close(swapped.view(torch.uint8), pairs.flip(-1))
    torch.testing.assert_close(split, pairs)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _captured_bool_view(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty((2, x.size(0), x.size(1)), device=x.device, dtype=torch.uint8)
    for t in hl.tile(x.size(0)):
        flags = x[t, :].view(torch.bool)
        for j in hl.grid(2):
            out[j, t, :] = flags.view(torch.uint8)
    return out


@pytest.mark.parametrize("dtype", [torch.bool, torch.uint8])
def test_captured_bool_view_needs_its_byte(dtype: torch.dtype) -> None:
    with pytest.raises(exc.BackendUnsupported, match="captured bool"):
        _generate(
            _captured_bool_view, (torch.empty(17, 16, dtype=dtype),), block_sizes=[4]
        )


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _captured_predicate_view(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty((2, x.size(0), x.size(1)), device=x.device, dtype=torch.uint8)
    for t in hl.tile(x.size(0)):
        flags = (x[t, :] > 0) & (x[t, :] < 255)
        for j in hl.grid(2):
            out[j, t, :] = flags.view(torch.uint8)
    return out


def test_captured_predicate_view_keeps_canonical_bytes() -> None:
    code = _generate(
        _captured_predicate_view,
        (torch.empty(17, 16, dtype=torch.uint8),),
        block_sizes=[4],
    )
    assert _OWN_BYTE in code


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _view_carried_bool_inside(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    out = torch.empty((2, x.size(0), x.size(1)), device=x.device, dtype=torch.uint8)
    mask = torch.empty_like(x)
    for t in hl.tile(x.size(0)):
        flags = x[t, :] > 0
        for j in hl.grid(2):
            out[j, t, :] = flags.view(torch.uint8)
            flags = x[t, :].view(torch.bool)
        mask[t, :] = flags.to(torch.uint8)
    return out, mask


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _view_carried_bool_after(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for t in hl.tile(x.size(0)):
        flags = x[t, :] > 0
        for _j in hl.grid(2):
            flags = x[t, :].view(torch.bool)
        out[t, :] = flags.view(torch.uint8)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _computed_fp8_carry(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty((3, x.size(0), x.size(1)), device=x.device, dtype=torch.uint8)
    for t in hl.tile(x.size(0)):
        row = x[t, :].to(torch.float8_e4m3fn)
        for j in hl.grid(2):
            out[j, t, :] = row.view(torch.uint8)
            row = (row.float() * 0.5).to(torch.float8_e4m3fn)
        out[2, t, :] = row.view(torch.uint8)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _computed_fp8_branch(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x, dtype=torch.uint8)
    for t in hl.tile(x.size(0)):
        if t.begin == 0:
            row = x[t, :].to(torch.float8_e4m3fn)
        else:
            row = (-x[t, :]).to(torch.float8_e4m3fn)
        out[t, :] = row.view(torch.uint8)
    return out


@pytest.mark.parametrize(
    "kernel, views", [(_computed_fp8_carry, 2), (_computed_fp8_branch, 1)]
)
def test_computed_fp8_views_keep_the_conversion(kernel: object, views: int) -> None:
    code = _generate(kernel, (torch.ones(17, 16),), block_sizes=[4])
    casts = re.findall(r"cutlass\.Float8E4M3FN\(\w+\)\.bitcast\(cutlass\.Uint8\)", code)
    assert len(casts) == views


def _whole_row(x: torch.Tensor) -> torch.Tensor:
    # A helper's x[:, :] traces as aten.slice. Call it directly to keep
    # FakeTensor indexing from requiring a CUDA driver on the CPU lane.
    return torch.ops.aten.slice.Tensor(x, 0, 0, 2**63 - 1)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _fp8_slice_views(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty((3, x.size(0), x.size(1)), device=x.device, dtype=torch.uint8)
    for t in hl.tile(x.size(0)):
        row = x[t, :]
        out[0, t, :] = _whole_row(row).view(torch.uint8)
        for j in hl.grid(2):
            out[j + 1, t, :] = _whole_row(row).view(torch.uint8)
    return out


def test_full_fp8_slice_views_keep_raw_bytes() -> None:
    x = torch.empty(17, 16, dtype=torch.float8_e4m3fn)
    code = _generate(_fp8_slice_views, (x,), block_sizes=[4])
    assert "cutlass.Float8E4M3FN(" not in code
    assert code.count(".bitcast(cutlass.Uint8)") == 2


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _view_captured_bool_slice(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty((2, x.size(0), x.size(1)), device=x.device, dtype=torch.uint8)
    for t in hl.tile(x.size(0)):
        flags = _whole_row(x[t, :].view(torch.bool))
        for j in hl.grid(2):
            out[j, t, :] = flags.view(torch.uint8)
    return out


@pytest.mark.parametrize(
    "kernel",
    [_view_carried_bool_inside, _view_carried_bool_after, _view_captured_bool_slice],
)
def test_carried_bool_view_needs_the_update_byte(kernel: object) -> None:
    with pytest.raises(exc.BackendUnsupported, match="captured bool"):
        _generate(kernel, (torch.empty(17, 16, dtype=torch.uint8),), block_sizes=[4])


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _split_predicate_bytes(x: torch.Tensor) -> torch.Tensor:
    out = x.new_empty([x.size(0)], dtype=torch.uint8)
    for i, j in hl.tile(x.shape, block_size=[None, 2]):
        lo, hi = hl.split(x[i, j] > 0)
        out[i] = lo.view(torch.uint8) + hi.view(torch.uint8)
    return out


def test_split_predicate_view_keeps_canonical_bytes() -> None:
    code = _generate(_split_predicate_bytes, (torch.empty(16, 2),), block_sizes=[16])
    # The split stages the predicate with the same words: name the halves.
    for half in ("split_lo", "split_hi"):
        assert f"{_OWN_BYTE}{half} else cutlass.Uint8(0)" in code


def _combine_segment_flags(
    left: tuple[torch.Tensor, torch.Tensor],
    right: tuple[torch.Tensor, torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor]:
    both = torch.where(left[0], right[0], left[0])
    return torch.where(right[1], right[0], both), torch.where(
        left[1], left[1], right[1]
    )


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _scan_predicate_bytes(x: torch.Tensor, other: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x, dtype=torch.uint8)
    for t in hl.tile(x.size(0)):
        row = x[t, :]
        flags, _ = hl.associative_scan(
            _combine_segment_flags, (row > 0, other[t, :]), dim=1
        )
        out[t, :] = flags.view(torch.uint8)
    return out


def test_scan_predicate_view_keeps_canonical_bytes() -> None:
    code = _generate(
        _scan_predicate_bytes,
        (torch.empty(4, 16), torch.empty(4, 16, dtype=torch.bool)),
        block_sizes=[1],
    )
    assert _OWN_BYTE in code


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _carried_predicate_view(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for t in hl.tile(x.size(0)):
        flags = x[t, :].to(torch.bool)
        for _j in hl.grid(2):
            flags = flags | (x[t, :] < 255)
        out[t, :] = flags.view(torch.uint8)
    return out


def test_carried_predicate_view_keeps_canonical_bytes() -> None:
    code = _generate(
        _carried_predicate_view,
        (torch.empty(17, 16, dtype=torch.uint8),),
        block_sizes=[4],
    )
    assert _OWN_BYTE in code


@pytest.mark.cuda
@skipIfNotCUDA()
def test_boolean_view_through_singleton_axis() -> None:
    raw = torch.tensor([0, 1, 128, 255], device=DEVICE, dtype=torch.uint8).repeat(17, 4)
    x = raw.view(torch.bool)
    _, data = code_and_output(_view_reshaped_bool, (x,), block_sizes=[4])
    torch.testing.assert_close(data, x.view(torch.uint8))


@pytest.mark.cuda
@skipIfNotCUDA()
def test_boolean_view_keeps_storage_bytes() -> None:
    # A dtype view reads 0x80 unchanged. A numeric cast reads True as 1.
    raw = torch.tensor([0, 2, 128, 255], device=DEVICE, dtype=torch.uint8).repeat(17, 4)
    x = raw.view(torch.bool)
    _, result = code_and_output(_view_bool_storage, (x,), block_sizes=[4])
    torch.testing.assert_close(result, (raw, (raw != 0).int()))


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _split_flags(x: torch.Tensor) -> torch.Tensor:
    out = x.new_empty([x.size(0)], dtype=torch.bool)
    for i, j in hl.tile(x.shape, block_size=[None, 2]):
        lo, hi = hl.split(x[i, j] > 0)
        out[i] = lo | hi
    return out


def test_split_flags_stages_bytes() -> None:
    code = _generate(_split_flags, (torch.empty(16, 2),), block_sizes=[16])
    assert "cute.arch.alloc_smem(cutlass.Uint8, 32)" in code
    assert "split_lo = split_smem[" in code
    assert "split_hi = split_smem[" in code
    assert code.count("!= cutlass.Uint8(0)") == 2


@pytest.mark.cuda
@skipIfNotCUDA()
def test_split_flags_matches_eager() -> None:
    x = torch.tensor(
        [[1.0, -1.0], [-1.0, -1.0], [-1.0, 1.0], [1.0, 1.0]], device=DEVICE
    ).repeat(4, 1)
    _, result = code_and_output(_split_flags, (x,), block_sizes=[16])
    torch.testing.assert_close(result, (x > 0).any(-1))


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _split_narrow_row(
    x: torch.Tensor, y: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    first = torch.empty_like(x)
    second = y.new_empty([y.size(0), 8])
    for r in hl.tile(x.size(0)):
        first[r, :] = x[r, :] * 2
    for s in hl.tile(y.size(0)):
        row = y[s, :].reshape(s.block_size, 2, 8)
        _, right = hl.split(row.permute(0, 2, 1))
        second[s, :] = right
    return first, second


def test_narrow_full_row_split_store_uses_the_source_mask() -> None:
    args = (torch.empty(2, 32), torch.empty(3, 16))
    code = _generate(_split_narrow_row, args, block_sizes=[1, 1])
    assert "mask_3 = indices_3 < 16" in code
    # Store at x % 8, the source row's coordinate, on its live threads.
    assert re.search(r"if mask_3:\s+\(second.iterator .*\.store\(", code)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _split_and_ranks(
    x: torch.Tensor, y: torch.Tensor, z: torch.Tensor, ranks: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    first = torch.empty_like(x)
    second = z.new_empty([z.size(0), 8])
    for r in hl.tile(x.size(0)):
        first[r, :] = x[r, :] * 2
    for s in hl.tile(y.size(0)):
        values, _indices = torch.topk(y[s, :], ranks.size(1), -1)
        ranks[s, :] = values
        row = z[s, :].reshape(s.block_size, 2, 8)
        _, right = hl.split(row.permute(0, 2, 1))
        second[s, :] = right
    return first, second, ranks


def test_a_split_of_a_row_as_long_as_the_ranks_is_refused() -> None:
    # z has 16 columns, one for each rank of the top-k in its loop, and the
    # split exchanges them between the threads of the row.
    args = tuple(itertools.starmap(torch.empty, ((2, 32), (3, 32), (3, 16), (3, 16))))
    refusal = "an exchange between threads on a row that also holds the results"
    with pytest.raises(exc.BackendUnsupported, match=refusal):
        _generate(_split_and_ranks, args, block_sizes=[1, 1])


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _tile_argmax_and_flags(
    a: torch.Tensor, b: torch.Tensor, x: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    indices = torch.empty([16, 1], device=a.device, dtype=torch.int64)
    flags = torch.empty([16], device=a.device, dtype=torch.uint8)
    copy = torch.empty_like(x)
    for i in hl.tile(16):
        for j in hl.tile(16):
            acc = hl.zeros([i, j], dtype=torch.float32)
            for k in hl.tile(16):
                acc = hl.dot(a[i, k], b[k, j], acc=acc)
            indices[i, j.begin // 16] = torch.argmax(acc, dim=1)
            flags[j] = (b[0, j] > 0).view(torch.uint8)
    for i, j in hl.tile(x.shape):
        copy[i, j] = x[i, j]
    return indices, flags, copy


def test_shared_tile_guards_follow_the_address_axes() -> None:
    code = _generate(
        _tile_argmax_and_flags,
        (torch.empty(16, 16), torch.empty(16, 16), torch.empty(32, 32)),
        block_sizes=[16, 16, 16, 32, 32],
        num_threads=[16, 16, 1, 32, 32],
    )
    # Both axes index the argmax input. The scan produces one result per
    # row: a mask on the other axis would let a replica overwrite it with
    # the inactive thread's zero. The bit view is each thread's own.
    row = "cutlass.Int32(cute.arch.thread_idx()[0]) < 16"
    col = "cutlass.Int32(cute.arch.thread_idx()[1]) < 16"
    assert f"tile_active = {row} and {col}\n" in code
    assert re.search(
        r"if tile_active:\s+argreduce_smem\[.*\n\s+argreduce_valid_smem\[", code
    )
    assert f"tile_active_1 = {row}\n" in code
    assert re.search(r"if tile_active_1:\s+argmax_best_index =", code)
    assert "tile_active_2" not in code
    assert _OWN_BYTE in code


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _split_columns(
    a: torch.Tensor, x: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    out = torch.empty([a.size(0)], device=a.device)
    copy = torch.empty_like(x)
    for i, j in hl.tile(a.shape, block_size=[None, 2]):
        lo, hi = hl.split(a[i, j] * 2.0)
        out[i] = hi - lo
    for i, j in hl.tile(x.shape):
        copy[i, j] = x[i, j]
    return out, copy


def test_split_replicates_reads_across_the_pair_axis() -> None:
    code = _generate(
        _split_columns,
        (torch.empty(16, 2), torch.empty(32, 32)),
        block_sizes=[16, 16, 16],
        num_threads=[16, 16, 16],
    )
    # Only two threads stage each row. Every thread reads the same pair.
    assert "tile_active = cutlass.Int32(cute.arch.thread_idx()[1]) < 2\n" in code
    assert re.search(r"if tile_active:\s+split_smem\[", code)
    for name in ("split_lo", "split_hi"):
        assert f"{name} = split_smem[" in code


@helion.kernel(backend="cute", static_shapes=False, autotune_effort="none")
def _column_flags(x: torch.Tensor, bsz: int) -> torch.Tensor:
    out = torch.empty_like(x, dtype=torch.uint8)
    for i, j in hl.tile(x.shape, block_size=[bsz, 16]):
        out[i, j] = (x[0, j] > 0).view(torch.uint8)[None, :]
    return out


@helion.kernel(backend="cute", static_shapes=False, autotune_effort="none")
def _row_argmax(x: torch.Tensor, bsz: int) -> torch.Tensor:
    out = torch.empty([x.size(0)], device=x.device, dtype=torch.int64)
    for i, j in hl.tile(x.shape, block_size=[bsz, 16]):
        out[i] = torch.argmax(x[i, j], dim=1)
    return out


def test_tile_exchange_beside_an_argument_sized_axis() -> None:
    # A symbolic row count still reaches the launcher's normal rejection
    # of a shared-memory operation beside a dynamic axis.
    with mock_cuda_unavailable():
        bound = cpu_bind(_row_argmax, (torch.empty(32, 16), 8))
        with pytest.raises(exc.BackendUnsupported, match="body combines threads"):
            bound.to_code(helion.Config())
        # A flag is its thread's own: no operation of that kind.
        flags = cpu_bind(_column_flags, (torch.empty(32, 16), 8))
        assert _OWN_BYTE in flags.to_code(helion.Config())


@pytest.mark.cuda
@skipIfNotCUDA()
def test_flags_beside_an_argument_sized_axis_match_eager() -> None:
    x = torch.randn(32, 16, device=DEVICE)
    for bsz in (4, 8):
        expected = (x[0] > 0).view(torch.uint8).expand(32, 16)
        torch.testing.assert_close(_column_flags(x, bsz), expected)


def test_shared_reshape_beside_a_wider_copy() -> None:
    # Exercise the shared-memory fallback when a shape chain cannot be folded.
    args = (torch.empty(32, 32, dtype=torch.bfloat16),) * 2
    config = {**_MATMUL_AND_COPY, "block_sizes": [16, 16, 16, 32, 32]}
    with patch.object(cute_reshape, "_resolve_shape_chain_expr", return_value=None):
        code = _generate(_matmul_and_copy, args, **config)
    assert re.search(r"if tile_active:\s+reshape_smem\[", code)
    assert re.search(
        r"reshape_smem\[.*\) if tile_active else cutlass.Float32\(0\)", code
    )


def _statement_lists(function: ast.FunctionDef) -> list[list[ast.stmt]]:
    lists: list[list[ast.stmt]] = []
    for node in ast.walk(function):
        if isinstance(node, (ast.FunctionDef, ast.For, ast.If, ast.While)):
            lists.append(node.body)
        if isinstance(node, (ast.For, ast.If, ast.While)) and node.orelse:
            lists.append(node.orelse)
    return lists


@pytest.mark.parametrize("subtile", [2, 4])
def test_epilogue_subtile_staging_through_shared_memory_keeps_the_nest(
    subtile: int,
) -> None:
    # The epilogue subtile stages each value in a shared-memory view built in
    # the body (``split_smem[...] = value``, a barrier, two loads).  The
    # bias's staging reads the column lane only, so the row loop repeats it:
    # a plain store of the view, re-applied unchanged ahead of the loads
    # reading it, not a statement depending on its own result.
    args = (torch.empty(128, 128), torch.empty(128, 128), torch.empty(128))
    code = _generate(
        _matmul_with_bias, args, block_sizes=[64, 64, 64], epilogue_subtile=subtile
    )
    function = _kernel_function(code)
    _defined_before_use(function)
    assert "tile_active" not in code
    assert code.count(".store(") == subtile, code
    views = sorted(
        {
            node.value.id
            for node in ast.walk(function)
            if isinstance(node, ast.Subscript)
            and isinstance(node.value, ast.Name)
            and node.value.id.startswith("split_smem")
        }
    )
    assert views, code
    for view in views:
        (body,) = [
            statements
            for statements in _statement_lists(function)
            if any(ast.unparse(s).startswith(f"{view}[") for s in statements)
        ]
        store = _index_of(body, f"{view}[")
        barrier = _index_of(body, "cute.arch.sync_threads()", after=store)
        load = _index_of(body, f"= {view}[", after=store)
        assert store < barrier < load, (view, [ast.unparse(s)[:60] for s in body])


@pytest.mark.parametrize(
    ("statement", "read", "written", "defines"),
    [
        pytest.param("smem[indices_1] = v", set(), {"smem"}, False, id="store"),
        pytest.param("smem[indices_1] += v", {"smem"}, {"smem"}, False, id="update"),
        pytest.param("w = smem[indices_1]", {"smem"}, set(), False, id="load"),
        pytest.param(
            "if mask_1:\n    smem[indices_1] = v",
            set(),
            {"smem"},
            False,
            id="guarded_store",
        ),
        pytest.param(
            "smem = cute.make_tensor(smem_ptr, (64,))",
            set(),
            set(),
            True,
            id="definition",
        ),
    ],
)
def test_subscript_assignment_is_an_access_of_the_local_tensor(
    statement: str, read: set[str], written: set[str], defines: bool
) -> None:
    # The subscripted name stays a write (its stored values reach the later
    # loads of the tensor through it) but is set apart from a definition.
    analyzed = _analyze(0, ast.parse(statement).body[0], {})
    assert set(analyzed.tensors_read) == read
    assert set(analyzed.tensors_written) == written
    assert ("smem" in analyzed.writes) == (defines or bool(written))
    assert ("smem" in analyzed.subscripted) == (not defines and bool(written))
    assert ("smem" in analyzed.reads) == (not defines)


@pytest.mark.parametrize(
    ("statement", "read", "written"),
    [
        pytest.param(
            "v = tl.load(x + (indices_0 * 64 + indices_1 * 1), mask_0, other=0)",
            {"x"},
            set(),
            id="load",
        ),
        pytest.param(
            "tl.store(out + (tile_id * 40 + indices_1 * 1), v, mask_1)",
            set(),
            {"out"},
            id="store",
        ),
        pytest.param(
            "tl.store(out + indices_0, tl.load(out + indices_1, mask_0, other=0), mask_0)",
            {"out"},
            {"out"},
            id="store_of_a_load",
        ),
        pytest.param(
            "tl.atomic_add(out + indices_0, v, mask=mask_0, sem='relaxed')",
            {"out"},
            {"out"},
            id="atomic",
        ),
    ],
)
def test_pointer_strategy_access_addresses_its_base_tensor(
    statement: str, read: set[str], written: set[str]
) -> None:
    # The shared pointer indexing strategy's ``tl.load(x + offset, ...)`` and
    # ``tl.store(x + offset, value, mask)`` access ``x``, so a store and a
    # later load of one tensor keep their order when lane loops are placed.
    node = ast.parse(statement).body[0]
    analyzed = _analyze(0, node, {})
    assert set(analyzed.tensors_read) == read
    assert set(analyzed.tensors_written) == written
    # Every mention has one address.
    mentions = _tensor_mentions(node)
    addresses = _access_addresses(node)
    assert {name: len(found) for name, found in addresses.items()} == dict(mentions)


_STAGING = """\
smem_ptr = cute.arch.alloc_smem(cutlass.Float32, 64)
smem = cute.make_tensor(smem_ptr, (64,))
smem[indices_1] {op} c
cute.arch.sync_threads()
w = smem[indices_1 * 2]
(out.iterator + indices_0 * s0 + indices_1 * s1).store(w)
"""


@pytest.mark.parametrize(
    ("op", "accepted"), [("=", True), ("+=", False)], ids=["store", "update"]
)
def test_staging_repeated_by_the_row_loop_is_exact_only_as_a_plain_store(
    op: str, accepted: bool
) -> None:
    # Rule level: the staging of a column value in a shared-memory view built
    # in the body reads the column lane only, and the full nest repeats it
    # once per row lane.  A plain store re-applies the same value ahead of
    # the loads reading it; an augmented one accumulates once per row.
    body: list[ast.AST] = list(ast.parse(_STAGING.format(op=op)).body)
    scopes = _threaded_column_scopes()
    if accepted:
        check_full_nest(body, scopes, rename_groups={})
        return
    with pytest.raises(
        exc.BackendUnsupported,
        match="depends on its own result and would repeat once per lane_0",
    ):
        check_full_nest(body, scopes, rename_groups={})


@pytest.mark.parametrize(
    ("branch", "accepted"),
    [
        pytest.param(
            f"    loaded = {_pointer('scale', 'indices_1')}.load()\n"
            "    column_scale = loaded * 2.0\n",
            True,
            id="branch_temporary",
        ),
        pytest.param("    column_scale = column_scale * 2.0\n", False, id="carried"),
    ],
)
def test_repeated_if_depends_only_on_values_from_before_it(
    branch: str, accepted: bool
) -> None:
    # The full nest repeats the column-only if once per row lane.  A name a
    # branch assigns before reading it is a temporary of that run; reading
    # the value an earlier run assigned compounds once per row.
    body: list[ast.AST] = list(
        ast.parse(
            f"if flag:\n{branch}"
            f"{_pointer('out', 'indices_0', 'indices_1')}.store(column_scale)\n"
        ).body
    )
    scopes = _threaded_column_scopes()
    if accepted:
        check_full_nest(body, scopes, rename_groups={})
        return
    with pytest.raises(
        exc.BackendUnsupported,
        match="depends on its own result and would repeat once per lane_0",
    ):
        check_full_nest(body, scopes, rename_groups={})


_REPEATED_LOOP = """\
for tile_offset_2 in range(cutlass.Int32(0), cutlass.Int32(256), cutlass.Int32(_BLOCK_SIZE_2)):
    indices_2 = tile_offset_2 + cutlass.Int32(cute.arch.thread_idx()[0])
{body}
"""
_REPEATED = "in a loop repeated whole once per lane_0 meets"


@pytest.mark.parametrize(
    ("body", "rejected"),
    [
        pytest.param(
            f"v = {_pointer('x', 'tile_offset_0', 'tile_offset_2')}.load()\n"
            f"w = {_pointer('out', 'indices_0', 'indices_2')}.load()\n"
            f"{_pointer('out', 'indices_0', 'indices_2')}.store(w + v)\n"
            f"{_pointer('x', 'tile_offset_0', 'tile_offset_2')}.store(v + 1.0)\n",
            f"a lane-invariant load of x {_REPEATED} another store to it",
            id="invariant_read_modify_write",
        ),
        pytest.param(
            f"v = {_pointer('x', 'tile_offset_0', 'tile_offset_2')}.load()\n"
            f"{_pointer('x', 'indices_0', 'indices_2')}.store(v)\n",
            f"a lane-invariant load of x {_REPEATED} a per-lane store to it",
            id="invariant_read_then_per_lane_store",
        ),
        pytest.param(
            f"{_pointer('x', 'tile_offset_0', 'tile_offset_2')}.store(c)\n"
            f"w = {_pointer('x', 'indices_0', 'indices_2')}.load()\n"
            f"{_pointer('out', 'indices_0', 'indices_2')}.store(w)\n",
            f"a lane-invariant store to x {_REPEATED} a per-lane load of it",
            id="invariant_store_then_per_lane_load",
        ),
        pytest.param(
            f"{_pointer('x', 'tile_offset_0', 'tile_offset_2')}.store(c)\n"
            f"{_pointer('out', 'indices_0', 'indices_2')}.store(c)\n"
            f"{_pointer('x', 'tile_offset_0', 'tile_offset_2 + 1')}.store(c)\n",
            None,
            id="two_invariant_stores",
        ),
        pytest.param(
            f"v = {_pointer('x', 'tile_offset_0', 'tile_offset_2')}.load()\n"
            f"{_pointer('out', 'indices_0', 'indices_2')}.store(v)\n",
            None,
            id="invariant_read_of_a_tensor_never_stored",
        ),
        pytest.param(
            f"v = {_pointer('x', 'indices_0', 'tile_offset_2')}.load()\n"
            f"{_pointer('x', 'indices_0', 'indices_2')}.store(v)\n",
            None,
            id="per_lane_read_then_per_lane_store",
        ),
    ],
)
def test_device_loop_repeated_by_a_lane_loop_is_checked_inside(
    body: str, rejected: str | None
) -> None:
    # A device loop in the body of a row lane loop runs whole once per lane
    # (its per-lane accesses read the lane's row).  Its lane-invariant
    # accesses are repeated with every iteration of it between two
    # repetitions: the second pass's load of x reads what the first pass
    # stored, in this iteration or a later one, and its store lands on what
    # the first pass loaded per lane.  Stores re-applied unchanged, loads of a
    # tensor the loop never stores and per-lane accesses survive.
    (loop,) = ast.parse(_REPEATED_LOOP.format(body=textwrap.indent(body, "    "))).body
    scopes = [_threaded_column_scopes()[0]]
    if rejected is None:
        check_full_nest([loop], scopes, rename_groups={})
        return
    with pytest.raises(exc.BackendUnsupported, match=re.escape(rejected)):
        check_full_nest([loop], scopes, rename_groups={})


# ---------------------------------------------------------------------------
# Accesses of consecutive loop iterations, gathered addresses, slices apart.


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _inner_column_zero_then_update_all(x: torch.Tensor) -> torch.Tensor:
    # Column 0 is read in every iteration of the inner loop and updated by its
    # first: each iteration's read has to see the previous iteration's stores.
    for tile0 in hl.tile(x.size(0)):
        for tile1 in hl.tile(x.size(1)):
            first = x[tile0, 0]
            x[tile0, tile1] = x[tile0, tile1] + first[:, None] + 1.0
    return x


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _gather_then_zero(
    x: torch.Tensor, perm: torch.Tensor, y: torch.Tensor
) -> torch.Tensor:
    # The gathered read of another thread's element precedes every thread's
    # store to its own.
    for tile0, tile1 in hl.tile(x.shape):
        y[tile0, tile1] = x[tile0, perm[tile1]]
        x[tile0, tile1] = 0.0
    return y


def test_loop_invariant_read_in_a_device_loop_gets_a_barrier_closing_the_body() -> None:
    # Within an iteration the barrier before the store keeps every thread's
    # read of column 0 ahead of thread 0's store to it; the one closing the
    # body keeps that store ahead of the next iteration's reads.  A read of
    # the tile's own first column (``_inner_first_column_then_update_all``)
    # changes with the iteration and needs only the first.
    code = _generate(
        _inner_column_zero_then_update_all,
        (torch.empty((8, 256)),),
        **_INNER_THREADED_COLUMNS_CONFIG,
    )
    function = _kernel_function(code)
    (device_loop,) = _loops(function, "tile_offset_1")
    assert len(_barriers(function)) == 2, code
    positions = [i for i, s in enumerate(device_loop.body) if is_barrier(s)]
    load = _index_of(device_loop.body, "cutlass.Int32(0) *")
    store = _index_of(device_loop.body, ".store(")
    assert load < store, code
    assert positions == [store - 1, len(device_loop.body) - 1], code


_GATHER_ARGS = (
    torch.empty((8, 256)),
    torch.empty(256, dtype=torch.int64),
    torch.empty((8, 256)),
)
# One thread per element on both axes: no lane loop.
_THREADED_TILE_CONFIG = {
    "block_sizes": [2, 128],
    "num_threads": [2, 128],
    "cute_vector_widths": [1, 1],
}


def test_gathered_read_before_a_per_lane_store_gets_a_barrier() -> None:
    # A gathered address is any thread's element: the barrier between the
    # gather and the store keeps every thread's gather ahead of any thread's
    # store.  Without lane loops the body is emitted as it is, and gets the
    # barrier all the same.
    code = _generate(_gather_then_zero, _GATHER_ARGS, **_THREADED_TILE_CONFIG)
    function = _kernel_function(code)
    assert not _loops(function, "lane_"), code
    assert len(_barriers(function)) == 1, code
    _one_barrier_between(
        function.body, "cutlass.Int32(load)", ".store(cutlass.Float32(0.0))"
    )


@pytest.mark.parametrize(
    "config", [_NESTED_CONFIG, _NESTED_SCALAR_CONFIG], ids=["vector", "scalar"]
)
def test_gathered_read_in_a_lane_loop_with_a_per_lane_store_rejects_the_config(
    config: dict[str, object],
) -> None:
    # The program gathers every lane before it stores any; in one lane loop
    # the gather of lane i + 1 follows the store of lane i, which may have
    # zeroed the element it reads (the reversed column of another thread).
    # No barrier orders that, so the config fails closed.
    with pytest.raises(exc.BackendUnsupported, match="across the lanes"):
        _generate(_gather_then_zero, _GATHER_ARGS, **config)


# The study's two ``concat2d_dim1_simple`` configs (worst20, 2026-09-28).
_STUDY_SHAPE1_CONFIG = {
    "block_sizes": [1],
    "num_threads": [0, 4, 32],
    "reduction_loops": [256],
    "load_eviction_policies": ["last", "last", "l1_l2_first", "l2_last"],
    "cute_proven_bounds": True,
    "cute_independent_reduction": False,
    "cute_replicated_reduction": False,
    "cute_vector_packet_unroll": False,
    "cute_vector_widths": [4, 2, 8],
    "cute_lane_layouts": ["blocked", "blocked", "blocked"],
    "cute_reduction_reloads": ["gmem", "register"],
    "cute_cluster_n": 2,
    "cute_min_blocks_per_mp": 0,
}
_STUDY_SHAPE2_CONFIG = {
    "block_sizes": [1],
    "num_threads": [1, 4, 0],
    "reduction_loops": [512],
    "load_eviction_policies": ["streaming", "l1_l2_last", "l1_l2_last", "l1_l2_last"],
    "cute_proven_bounds": True,
    "cute_independent_reduction": False,
    "cute_replicated_reduction": False,
    "cute_vector_packet_unroll": False,
    "cute_vector_widths": [4, 8, 8],
    "cute_lane_layouts": ["strided", "blocked", "blocked"],
    "cute_reduction_reloads": ["register", "auto"],
    "cute_cluster_n": 2,
    "cute_min_blocks_per_mp": 1,
}


@pytest.mark.parametrize(
    ("shape", "config"),
    [
        ((2048, 512, 768), _STUDY_SHAPE1_CONFIG),
        ((8192, 1024, 2048), _STUDY_SHAPE2_CONFIG),
    ],
    ids=["shape1", "shape2"],
)
def test_concat_simple_study_configs_need_no_barrier(
    shape: tuple[int, int, int], config: dict[str, object]
) -> None:
    # The two copies store ``out[t, :n1]`` and ``out[t, n1:]``, each per-thread
    # along an axis the other ignores; the recorded regions of the two
    # slices are apart, so no order between them is observable.
    m, n1, n2 = shape
    code = _generate(
        _simple_kernel(), (torch.empty((m, n1)), torch.empty((m, n2))), **config
    )
    assert not _barriers(_kernel_function(code)), code


def _kinds(items: list[ast.AST | LanePlacement]) -> list[str]:
    return [
        "loop"
        if isinstance(item, LanePlacement)
        else "sync"
        if is_barrier(item)
        else "stmt"
        for item in items
    ]


def _lane_nest(
    body: str,
) -> tuple[list[ast.AST | LanePlacement], list[ast.AST]]:
    scopes = _threaded_column_scopes()
    column = LanePlacement("lane_1", list(ast.parse(body).body))
    items: list[ast.AST | LanePlacement] = [LanePlacement("lane_0", [column])]
    add_thread_barriers(
        items,
        scopes,
        rename_groups={},
        axis_sizes={0: 64},
        definitions=[statement for scope in scopes for statement in scope.setup],
        masks=frozenset(),
    )
    return items, column.items  # pyrefly: ignore [bad-return]


def _gather_body(column: str) -> str:
    body = (
        f"load = {_pointer('perm', 'indices_1')}.load()\n"
        "column = indices_1 * 1\n"
        f"w = {_pointer('x', 'indices_0', column)}.load()\n"
        f"{_pointer('x', 'indices_0', 'indices_1')}.store(w)\n"
    )
    if column == "column":
        return body.replace(f"load = {_pointer('perm', 'indices_1')}.load()\n", "")
    return body.replace("column = indices_1 * 1\n", "")


def test_gathered_address_rules() -> None:
    # A column index loaded from memory is any thread's; one computed from
    # the thread's own index is its own.  In a lane loop the gather of one
    # lane conflicts with the per-lane store of another and no barrier
    # orders them as the program does; without lane loops the barrier
    # between the gather and the store does.
    _items, emitted = _lane_nest(_gather_body("column"))
    assert _kinds(emitted) == ["stmt", "stmt", "stmt"], emitted  # pyrefly: ignore [bad-argument-type]
    with pytest.raises(exc.BackendUnsupported, match="across the lanes"):
        _lane_nest(_gather_body("cutlass.Int32(load)"))
    items: list[ast.AST | LanePlacement] = list(
        ast.parse(_gather_body("cutlass.Int32(load)")).body
    )
    add_thread_barriers(
        items,
        [],
        rename_groups={},
        axis_sizes={0: 64},
        definitions=ast.parse(
            "indices_1 = tile_offset_1 + cutlass.Int32(cute.arch.thread_idx()[0])"
        ).body,
        masks=frozenset(),
    )
    assert _kinds(items) == ["stmt", "stmt", "sync", "stmt"], items  # pyrefly: ignore [bad-argument-type]


def test_statement_facts_walk_each_statement_once() -> None:
    # The lane nests of a large kernel hold thousands of statements, so a
    # walk of a statement serves every fact drawn from it: its reads and
    # writes, tensor mentions and subscript assignments while it is
    # analyzed, and its accesses for the guards, terms and packets of the
    # barrier pass.
    calls: collections.Counter[tuple[str, int, int]] = collections.Counter()

    def counted(name: str, original: Callable[..., object]) -> Callable[..., object]:
        def wrapper(node: ast.AST, packets: object = None, **kwargs: object) -> object:
            calls[name, id(node), id(packets) if packets else 0] += 1
            if packets is None:
                return original(node, **kwargs)
            return original(node, packets, **kwargs)

        return wrapper

    statement = ast.parse(
        f"{_pointer('x', 'indices_0', 'indices_1')}.store(x_stage[indices_1])"
    ).body[0]
    with (
        patch.object(ReadWrites, "from_ast", counted("from_ast", ReadWrites.from_ast)),
        patch.object(
            lane_statements,
            "_tensor_mentions",
            counted("mentions", lane_statements._tensor_mentions),
        ),
        patch.object(
            lane_statements,
            "_subscript_assignments",
            counted("subscripts", lane_statements._subscript_assignments),
        ),
    ):
        _analyze(0, statement, {})
    assert {
        name: count for (name, node, _), count in calls.items() if node == id(statement)
    } == {"from_ast": 1, "mentions": 1, "subscripts": 1}
    calls.clear()
    with patch.object(
        lane_barriers,
        "_access_addresses",
        counted("addresses", lane_barriers._access_addresses),
    ):
        _lane_nest(_gather_body("column"))
    assert calls and max(calls.values()) == 1, calls


_ROW_DEFINITIONS = (
    "indices_0 = tile_offset_0 + cutlass.Int32(cute.arch.thread_idx()[1])\n"
    "indices_1 = cutlass.Int32(cute.arch.thread_idx()[0])\n"
)


@pytest.mark.parametrize(
    ("body", "loop_variable", "expected"),
    [
        pytest.param(
            f"v = {_pointer('x', 'indices_0', '0')}.load()\n"
            f"{_pointer('x', 'indices_0', 'indices_1')}.store(v)\n",
            "tile_offset_1",
            ["stmt", "sync", "stmt", "sync"],
            id="invariant_read_then_store",
        ),
        pytest.param(
            f"v = {_pointer('x', 'indices_0', 'tile_offset_1')}.load()\n"
            f"{_pointer('x', 'indices_0', 'indices_1')}.store(v)\n",
            "tile_offset_1",
            ["stmt", "sync", "stmt", "sync"],
            id="varying_read_then_store",
        ),
        pytest.param(
            f"{_pointer('x', 'indices_0', 'indices_1')}.store(c)\n"
            f"v = {_pointer('x', 'indices_0', '0')}.load()\n",
            "tile_offset_1",
            ["stmt", "sync", "stmt", "sync"],
            id="store_then_invariant_read",
        ),
        pytest.param(
            f"c = {_pointer('cols', '0')}.load()\n"
            f"{_pointer('x', 'indices_0', 'c')}.store(v)\n"
            f"w = {_pointer('x', 'indices_0', 'indices_1')}.load()\n",
            "tile_offset_0",
            ["stmt", "stmt", "stmt", "sync"],
            id="gathered_column_in_a_varying_row",
        ),
    ],
)
def test_device_loop_iteration_rules(
    body: str, loop_variable: str, expected: list[str]
) -> None:
    # The body of a device loop whose columns are one per x thread and rows
    # one per y thread.  A read whose address ignores the loop variable meets
    # the previous iteration's per-thread stores unless a barrier closes the
    # body.  Without recorded regions, so does a read whose address moves
    # with the iteration: ``tile_offset_1`` and ``tile_offset_1 - 1`` (the
    # previous tile's last column, which the previous iteration stored) look
    # alike to the pass; the regions decide (the next test).  The uniform
    # store of a gathered column beside per-thread loads is benign within an
    # iteration (each thread's own store precedes its load) but, without
    # regions, not across iterations.
    definitions = ast.parse(
        _ROW_DEFINITIONS
        + "indices_1 = tile_offset_1 + cutlass.Int32(cute.arch.thread_idx()[0])\n"
    ).body
    items: list[ast.AST | LanePlacement] = list(ast.parse(body).body)
    add_thread_barriers(
        items,
        [],
        rename_groups={},
        axis_sizes={0: 64, 1: 2},
        definitions=definitions,
        masks=frozenset(),
        loop_variables=frozenset({loop_variable}),
        loop_body=items,
    )
    assert _kinds(items) == expected, [ast.unparse(s)[:60] for s in items]  # pyrefly: ignore [bad-argument-type]


def _tagged(text: str, regions: tuple[object, ...]) -> ast.AST:
    """The statement ``text`` with ``regions`` recorded on its load or store call."""
    statement = ast.parse(text).body[0]
    call = next(
        node
        for node in ast.walk(statement)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr in ("load", "store")
    )
    setattr(call, HELION_ACCESS_REGIONS_ATTR, regions)
    return statement


_ROWS = sympy.Symbol("_helion_tile_begin_0", integer=True)
_ROW_BLOCK = sympy.Symbol("_BLOCK_SIZE_0", integer=True, positive=True)
_BEGIN = sympy.Symbol("_helion_tile_begin_1", integer=True)
_BLOCK = sympy.Symbol("_BLOCK_SIZE_1", integer=True, positive=True)


def _columns(begin: sympy.Expr, end: sympy.Expr) -> tuple[object, ...]:
    """The region of one tile of rows and the columns ``[begin, end)``."""
    return ((_ROWS, sympy.Add(_ROWS, _ROW_BLOCK)), (begin, end))


@pytest.mark.parametrize(
    ("load_columns", "shifts", "expected"),
    [
        pytest.param(
            (_BEGIN, sympy.Add(_BEGIN, 1)),
            {_BEGIN: _BLOCK},
            ["stmt", "sync", "stmt"],
            id="first_column",
        ),
        pytest.param(
            (sympy.Add(_BEGIN, -1), _BEGIN),
            {_BEGIN: _BLOCK},
            ["stmt", "stmt", "sync"],
            id="previous_column",
        ),
        pytest.param(
            (sympy.Add(_BEGIN, _BLOCK), sympy.Add(_BEGIN, _BLOCK, 1)),
            {_BEGIN: _BLOCK},
            ["stmt", "stmt", "sync"],
            id="next_tile_first_column",
        ),
        pytest.param(
            (_BEGIN, sympy.Add(_BEGIN, 1)),
            {_BEGIN: None},
            ["stmt", "sync", "stmt", "sync"],
            id="first_column_of_a_two_block_nest",
        ),
        pytest.param(
            (_BEGIN, sympy.Add(_BEGIN, 1)),
            None,
            ["stmt", "sync", "stmt", "sync"],
            id="first_column_of_an_unknown_loop",
        ),
    ],
)
def test_device_loop_iteration_regions(
    load_columns: tuple[sympy.Expr, sympy.Expr],
    shifts: dict[sympy.Symbol, sympy.Expr | None] | None,
    expected: list[str],
) -> None:
    # A uniform read then a per-thread store of one tile, with the regions
    # the codegen records.  The loop advances its begin by the block size:
    # the read of the tile's first column never meets a later iteration's
    # store (no closing barrier), the read of the previous tile's last column
    # is the previous iteration's store (a closing barrier, the within-
    # iteration one being unnecessary), and the read of the next tile's first
    # column is overwritten by the next iteration's store.  A nest over
    # several blocks, or a loop the pass is not told about, proves nothing.
    load = _tagged(
        f"v = {_pointer('x', 'indices_0', 'tile_offset_1')}.load()",
        _columns(*load_columns),
    )
    store = _tagged(
        f"{_pointer('x', 'indices_0', 'indices_1')}.store(v)",
        _columns(_BEGIN, sympy.Add(_BEGIN, _BLOCK)),
    )
    items: list[ast.AST | LanePlacement] = [load, store]
    add_thread_barriers(
        items,
        [],
        rename_groups={},
        axis_sizes={0: 64, 1: 2},
        definitions=ast.parse(
            _ROW_DEFINITIONS
            + "indices_1 = tile_offset_1 + cutlass.Int32(cute.arch.thread_idx()[0])\n"
        ).body,
        masks=frozenset(),
        loop_variables=frozenset({"tile_offset_1"}),
        loop_body=items,
        loop_shifts=shifts,
    )
    assert _kinds(items) == expected, [ast.unparse(s)[:60] for s in items]  # pyrefly: ignore [bad-argument-type]


def _first_row_columns(begin: sympy.Expr, end: sympy.Expr) -> tuple[object, ...]:
    """The region of the tile's first row and the columns ``[begin, end)``."""
    return ((_ROWS, sympy.Add(_ROWS, 1)), (begin, end))


# Accesses whose column moves back by a block per iteration: the uniform read
# of column 2100 - begin, the uniform store to column block + 2164 - begin
# (iteration j + 1 + 64 / block stores the column iteration j read), the
# per-thread store to column 2100 - begin and the uniform read two blocks
# ahead of it (iteration j + 2 reads the column iteration j stored).
_BACKWARDS_READ = (
    f"v = {_pointer('x', 'tile_offset_0', '2100 - tile_offset_1')}.load()",
    _first_row_columns(sympy.Add(2100, -_BEGIN), sympy.Add(2101, -_BEGIN)),
)
_BACKWARDS_STORE = (
    (
        f"{_pointer('x', 'tile_offset_0', '_BLOCK_SIZE_1 + 2164 - tile_offset_1')}"
        ".store(c)"
    ),
    _first_row_columns(
        sympy.Add(_BLOCK, 2164, -_BEGIN), sympy.Add(_BLOCK, 2165, -_BEGIN)
    ),
)
_BACKWARDS_PER_THREAD_STORE = (
    f"{_pointer('x', 'indices_0', '2100 - tile_offset_1')}.store(c)",
    _columns(sympy.Add(2100, -_BEGIN), sympy.Add(2101, -_BEGIN)),
)
_BACKWARDS_READ_AHEAD = (
    (
        f"v = {_pointer('x', 'tile_offset_0', '2 * _BLOCK_SIZE_1 + 2100 - tile_offset_1')}"
        ".load()"
    ),
    _first_row_columns(
        sympy.Add(sympy.Mul(2, _BLOCK), 2100, -_BEGIN),
        sympy.Add(sympy.Mul(2, _BLOCK), 2101, -_BEGIN),
    ),
)


@pytest.mark.parametrize(
    ("first", "second", "expected"),
    [
        pytest.param(
            _BACKWARDS_READ,
            _BACKWARDS_STORE,
            ["stmt", "stmt", "sync"],
            id="read_then_store",
        ),
        pytest.param(
            _BACKWARDS_STORE,
            _BACKWARDS_READ,
            ["stmt", "stmt", "sync"],
            id="store_then_read",
        ),
        pytest.param(
            _BACKWARDS_PER_THREAD_STORE,
            _BACKWARDS_READ_AHEAD,
            ["stmt", "stmt", "sync"],
            id="per_thread_store_then_read",
        ),
    ],
)
def test_device_loop_accesses_moving_backwards_close_the_body(
    first: tuple[str, tuple[object, ...]],
    second: tuple[str, tuple[object, ...]],
    expected: list[str],
) -> None:
    # The two regions are apart within an iteration (no barrier between the
    # statements) and the second access, advanced by one step, lies past the
    # first -- but its column comes back towards the first's by a block per
    # iteration, so one step proves nothing about the next: the read of
    # iteration j meets the store of a later one unless a barrier closes the
    # body.  With the store first the pair (store, later read) is benign
    # (each thread's own store precedes its read) and the pair (read, later
    # store) still closes the body; the per-thread store beside the uniform
    # read ahead of it likewise.
    items: list[ast.AST | LanePlacement] = [
        _tagged(*first),
        _tagged(*second),
    ]
    add_thread_barriers(
        items,
        [],
        rename_groups={},
        axis_sizes={0: 64, 1: 2},
        definitions=ast.parse(
            _ROW_DEFINITIONS
            + "indices_1 = tile_offset_1 + cutlass.Int32(cute.arch.thread_idx()[0])\n"
        ).body,
        masks=frozenset(),
        loop_variables=frozenset({"tile_offset_1"}),
        loop_body=items,
        loop_shifts={_BEGIN: _BLOCK},
    )
    assert _kinds(items) == expected, [ast.unparse(s)[:60] for s in items]  # pyrefly: ignore [bad-argument-type]


@pytest.mark.parametrize(
    ("stride", "expected"),
    [
        pytest.param(8, ["stmt"], id="side_by_side"),
        pytest.param(4, ["stmt", "sync"], id="overlapping"),
    ],
)
def test_vectors_masked_by_their_first_element_are_one_threads(
    stride: int, expected: list[str]
) -> None:
    # Each of four threads stores the eight elements from ``base`` on, under a
    # mask of ``base`` alone.  The bound of ``base``, 1000, tells nothing beside
    # the lane: another thread's base could lie one element further.  Its parts
    # do: the threads' vectors lie side by side when their stride is eight, and
    # the chunks when theirs is 32.  With a stride of four each thread stores in
    # its last four lanes what the next thread stores in its first four, and the
    # order of the lanes matters.
    headers = ast.parse(
        "for chunk in range(cutlass.Int32(0), cutlass.Int32(1000), cutlass.Int32(32)):\n"
        "    for lane in cutlass.range_constexpr(8):\n"
        "        pass"
    ).body
    assert isinstance(headers[0], ast.For)
    lanes = headers[0].body[0]
    assert isinstance(lanes, ast.For)
    items: list[ast.AST | LanePlacement] = [
        *ast.parse(f"if mask:\n    {_pointer('x', 'base + lane')}.store(c)").body
    ]
    add_thread_barriers(
        items,
        [],
        rename_groups={},
        axis_sizes={0: 4},
        definitions=ast.parse(
            f"base = chunk + cutlass.Int32(cute.arch.thread_idx()[0]) * {stride}\n"
            "mask = base < 1000\n"
        ).body,
        masks=frozenset({"mask"}),
        loop_variables=frozenset({"chunk", "lane", "base"}),
        loop_body=items,
        loop_headers=[headers[0], lanes],
        lane_variables=frozenset({"lane"}),
    )
    assert _kinds(items) == expected, [ast.unparse(s)[:60] for s in items]  # pyrefly: ignore [bad-argument-type]


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _split_rows(x: torch.Tensor, left: torch.Tensor, right: torch.Tensor) -> None:
    wide = left.size(1)
    for rows in hl.tile(x.size(0)):
        left[rows, :] = x[rows, :wide]
        right[rows, :] = x[rows, wide:]


def test_a_rolled_slice_of_vectors_runs_beside_the_lanes_of_another_one() -> None:
    """Without a barrier in its innermost loop, nothing holds the rolled slice inside
    the other slice's lane loop, which would store it once per lane."""
    x = torch.zeros(24, 1024, dtype=torch.int8)
    code = _generate(
        _split_rows,
        (x, x[:, :1000].clone(), x[:, 1000:].clone()),
        block_sizes=[1],
        num_threads=[0, 4, 4],
        reduction_loops=[256],
        cute_vector_widths=[8, 8, 1],
    )
    function = _kernel_function(code)
    assert not _barriers(function), code
    assert "mask_1 = reduction_lane_base_1 < 1000" in code
    (lanes,) = _loops(function, "synthetic_lane_2")
    assert _accesses(lanes, "right") and not _accesses(lanes, "left"), code
    assert _accesses(_loops(function, "roffset_1")[0], "left"), code


def _inner_loop(column: str) -> str:
    return textwrap.dedent(
        f"""
        for tile_offset_2 in range(cutlass.Int32(0), cutlass.Int32(64), cutlass.Int32(_BLOCK_SIZE_2)):
            indices_2 = tile_offset_2 + cutlass.Int32(cute.arch.thread_idx()[0])
            v = {_pointer("x", "indices_0", column)}.load()
            w = {_pointer("x", "indices_0", "indices_2")}.load()
            cute.arch.sync_threads()
            {_pointer("x", "indices_0", "indices_2")}.store(v + w)
        """
    )


@pytest.mark.parametrize(
    ("column", "block_size", "expected"),
    [
        pytest.param("tile_offset_2", 64, ["stmt", "sync"], id="uniform_read"),
        pytest.param("indices_2", 64, ["stmt"], id="per_thread_read"),
        pytest.param(
            "indices_2", 32, ["stmt", "sync"], id="per_thread_read_narrow_block"
        ),
    ],
)
def test_nested_loop_meets_itself_across_the_outer_iterations(
    column: str, block_size: int, expected: list[str]
) -> None:
    # An inner device loop is one statement of the outer loop's body.  Its
    # uniform read of a tile's first column in outer iteration j + 1 is the
    # column its per-thread store wrote in iteration j (the inner loop starts
    # over), so the outer body is closed by a barrier; the inner body's own
    # barrier orders only the accesses of one inner iteration.  Reads of the
    # thread's own elements need none: the inner loop steps its columns by
    # the block size, 64 like the thread count, so ``tile_offset_2 + tid``
    # names one thread's column in every inner iteration.  Stepping by 32,
    # iteration 1's thread 0 and iteration 0's thread 32 share a column,
    # and the outer body is closed too.
    (compound,) = ast.parse(_inner_loop(column)).body
    items: list[ast.AST | LanePlacement] = [compound]
    add_thread_barriers(
        items,
        [],
        rename_groups={},
        axis_sizes={0: 64, 1: 2},
        definitions=ast.parse(
            "indices_0 = tile_offset_0 + cutlass.Int32(cute.arch.thread_idx()[1])\n"
            "indices_1 = tile_offset_1\n"
        ).body,
        masks=frozenset(),
        loop_variables=frozenset({"tile_offset_1"}),
        loop_body=items,
        loop_shifts={
            sympy.Symbol("_helion_tile_begin_1", integer=True): sympy.Integer(1)
        },
        constants={"_BLOCK_SIZE_2": block_size},
    )
    assert _kinds(items) == expected, [ast.unparse(s)[:60] for s in items]  # pyrefly: ignore [bad-argument-type]
    assert len(_barriers(compound)) == 1


def _inner_loop_with_helper(read: str, store: str) -> str:
    return textwrap.dedent(
        f"""
        for tile_offset_2 in range(cutlass.Int32(0), cutlass.Int32(64), cutlass.Int32(_BLOCK_SIZE_2)):
            indices_2 = tile_offset_2 + cutlass.Int32(cute.arch.thread_idx()[0])
            {read}
            cute.arch.sync_threads()
            {store}
        """
    )


@pytest.mark.parametrize(
    ("read", "store", "expected"),
    [
        pytest.param(
            f"v = _cute_mystery_load({_pointer('x', 'indices_0', 'tile_offset_2')}, 4)",
            f"{_pointer('x', 'indices_0', 'indices_2')}.store(v)",
            ["stmt", "sync"],
            id="helper_read",
        ),
        pytest.param(
            f"v = {_pointer('x', 'indices_0', 'tile_offset_2')}.load()",
            f"_cute_mystery_store({_pointer('x', 'indices_0', 'indices_2')}, v)",
            ["stmt", "sync"],
            id="helper_store",
        ),
        pytest.param(
            f"v = _cute_mystery_load({_pointer('x', 'indices_0', 'tile_offset_2')}, 4)",
            f"_cute_mystery_store({_pointer('x', 'indices_0', 'indices_2')}, v)",
            ["stmt"],
            id="helper_only",
        ),
    ],
)
def test_nested_loop_meets_itself_through_a_helper_call(
    read: str, store: str, expected: list[str]
) -> None:
    # A call the pass cannot see through reads and writes the tensors it
    # names however it likes.  Beside a visible load or store of x in the
    # same inner loop it is one more access of x, and the loop meets itself
    # across the outer iterations like a loop of plain accesses (the closing
    # barrier); a tensor the loop touches through such calls only is the
    # call's own business against its next instance (an emitter's TMA copy
    # or MMA issue loop synchronizes its own pipeline).
    (compound,) = ast.parse(_inner_loop_with_helper(read, store)).body
    items: list[ast.AST | LanePlacement] = [compound]
    add_thread_barriers(
        items,
        [],
        rename_groups={},
        axis_sizes={0: 64, 1: 2},
        definitions=ast.parse(
            "indices_0 = tile_offset_0 + cutlass.Int32(cute.arch.thread_idx()[1])\n"
            "indices_1 = tile_offset_1\n"
        ).body,
        masks=frozenset(),
        loop_variables=frozenset({"tile_offset_1"}),
        loop_body=items,
        loop_shifts={
            sympy.Symbol("_helion_tile_begin_1", integer=True): sympy.Integer(1)
        },
    )
    assert _kinds(items) == expected, [ast.unparse(s)[:60] for s in items]  # pyrefly: ignore [bad-argument-type]


def _single_thread_column_scopes() -> list[LaneScope]:
    """A row lane loop and a column lane loop, both on one thread."""
    scopes = _threaded_column_scopes()
    return [
        scopes[0],
        dataclasses.replace(
            scopes[1],
            setup=tuple(
                ast.parse("indices_1 = tile_offset_1 + cutlass.Int32(lane_1)").body
            ),
        ),
    ]


def test_gathered_lane_conflict_on_a_single_thread_is_rejected() -> None:
    # The lanes of one lane loop run on one thread in loop order while the
    # program runs every lane of the gather before any lane's store: lane 1
    # gathers what lane 0 stored.  No thread count is involved, so the
    # rejection holds when the axis has a single thread (and no barrier is
    # placed anywhere: none is needed between threads).  A column computed
    # from the lane's own index conflicts with nothing.
    scopes = _single_thread_column_scopes()

    def nest(body: str) -> list[ast.AST]:
        column = LanePlacement("lane_1", list(ast.parse(body).body))
        items: list[ast.AST | LanePlacement] = [LanePlacement("lane_0", [column])]
        add_thread_barriers(
            items,
            scopes,
            rename_groups={},
            axis_sizes={0: 1},
            definitions=[statement for scope in scopes for statement in scope.setup],
            masks=frozenset(),
        )
        return column.items  # pyrefly: ignore [bad-return]

    assert _kinds(nest(_gather_body("column"))) == ["stmt", "stmt", "stmt"]  # pyrefly: ignore [bad-argument-type]
    with pytest.raises(exc.BackendUnsupported, match="across the lanes"):
        nest(_gather_body("cutlass.Int32(load)"))


def _vectorized_column_scope(*statements: str, vloop_index: int) -> LaneScope:
    """A vectorized column lane loop over 64 threads, four elements per thread.

    ``statements`` are the wrapper's own (the per-thread lane base first;
    the packet loads before the V-loop, the flushes after it).
    """
    return LaneScope(
        "lane_1",
        frozenset({"lane_1", "vec_lane_1", "lane_base_1", "indices_1"}),
        frozenset(),
        tuple(ast.parse("\n".join(statements)).body),
        frozenset({"lane_1", "vec_lane_1", "lane_base_1"}),
        tuple(ast.parse("indices_1 = lane_base_1 + cutlass.Int32(vec_lane_1)").body),
        "lane_1 == 0 and vec_lane_1 == 0",
        vloop_index=vloop_index,
        counts={"lane_1": 1, "vec_lane_1": 4},
    )


def _vectorized_nest(
    scope: LaneScope, body: str, axis_sizes: dict[int, int]
) -> tuple[list[int], list[str]]:
    """The wrapper's barrier positions and the V-loop body's kinds after the pass."""
    placement = LanePlacement(scope.lane_var, list(ast.parse(body).body))
    add_thread_barriers(
        [placement],
        [scope],
        rename_groups={},
        axis_sizes=axis_sizes,
        definitions=[*scope.attached, *scope.setup],
        masks=frozenset(),
    )
    return sorted(placement.barriers), _kinds(placement.items)


# One lane of four elements per thread (the lane variable ranges over one
# value, as the codegen spells it).
_LANE_BASE = (
    "lane_base_1 = cutlass.Int32(cute.arch.thread_idx()[0]) * 4"
    " + cutlass.Int32(lane_1) * 4"
)


@pytest.mark.parametrize("dtype", ["Int32", "Float32", "Uint32"])
def test_hinted_scalar_load_has_one_element_unless_packed(dtype: str) -> None:
    # A Uint32 carrier can hold several packed elements. An Int32 or
    # Float32 with a cache hint still reads one element of the row.
    source = f"cute.arch.load({_pointer('x', 'i')}, cutlass.{dtype}, cop='cs')"
    node = ast.parse(source)
    (general,) = _access_addresses(node)["x"]
    assert not general.element
    scalar_loads = lane_statements._hinted_scalar_loads(node)
    (access,) = _access_addresses(node, scalar_loads=scalar_loads)["x"]
    assert access.element == (dtype != "Uint32")


def test_masked_packet_load_fallback_pointer_is_no_access() -> None:
    # The codegen's masked packet load reads through the lane's pointer or,
    # past the tile's end, a fallback pointer at the row's start whose value
    # the select discards.  The fallback names no thread coordinate; taken
    # as an access of its own it would make the load uniform along the
    # threads and put a barrier before the thread's own stores.
    lane = _pointer("x", "tile_offset_0", "lane_base_1")
    fallback = _pointer("x", "tile_offset_0", "0")
    scope = _vectorized_column_scope(
        _LANE_BASE,
        f"packet = cute.arch.load({lane} if lane_base_1 < 1000 else {fallback},"
        " ir.VectorType.get([4], cutlass.Uint32.mlir_type))",
        vloop_index=2,
    )
    barriers, kinds = _vectorized_nest(
        scope, f"{_pointer('x', 'tile_offset_0', 'indices_1')}.store(v)\n", {0: 64}
    )
    assert (barriers, kinds) == ([], ["stmt"])


@pytest.mark.parametrize(
    ("read", "expected"),
    [
        # Element vl of the packet is the thread's own element vl.
        pytest.param("indices_1", ([], ["stmt", "stmt"]), id="own"),
        # Element 3 of the packet is the next thread's element -1 (the
        # flush's first element stands for none of the others): the barrier
        # goes before the flush, among the wrapper's statements.
        pytest.param("indices_1 - 1", ([2], ["stmt", "stmt"]), id="previous"),
        pytest.param("indices_1 + 4", ([2], ["stmt", "stmt"]), id="next"),
    ],
)
def test_packet_flush_is_every_element_of_the_packet(
    read: str, expected: tuple[list[int], list[str]]
) -> None:
    # A store flush after the V-loop writes four consecutive elements of the
    # thread; a read inside the V-loop of another thread's element among
    # them needs the barrier between the two, which the flush's first
    # element alone would not show.
    flush = f"_cute_store_u32_vec({_pointer('x', 'tile_offset_0', 'lane_base_1')}, a)"
    scope = _vectorized_column_scope(_LANE_BASE, flush, vloop_index=1)
    body = (
        f"w = {_pointer('x', 'tile_offset_0', read)}.load()\n"
        f"{_pointer('y', 'tile_offset_0', 'indices_1')}.store(w)\n"
    )
    barriers, kinds = _vectorized_nest(scope, body, {0: 64})
    assert (barriers, kinds) == expected


def test_packet_outside_a_wrapper_forces_nothing() -> None:
    # A vector load the pass cannot place in a wrapper covers elements it
    # cannot name: beside a store of the tensor it gets the barrier.
    lane = _pointer("x", "tile_offset_0", "lane_base_1")
    items: list[ast.AST | LanePlacement] = list(
        ast.parse(
            f"packet = cute.arch.load({lane},"
            " ir.VectorType.get([4], cutlass.Uint32.mlir_type))\n"
            f"{lane}.store(v)\n"
        ).body
    )
    add_thread_barriers(
        items,
        [],
        rename_groups={},
        axis_sizes={0: 64},
        definitions=ast.parse(_LANE_BASE).body,
        masks=frozenset(),
    )
    assert _kinds(items) == ["stmt", "sync", "stmt"]


def _root_items(
    body: str,
    definitions: str,
    axis_sizes: dict[int, int],
    loop_headers: Sequence[ast.For] = (),
    grid: dict[int, int] | None = None,
    rename_groups: dict[str, str] | None = None,
    outer_dims: bool = False,
) -> list[str]:
    items: list[ast.AST | LanePlacement] = list(ast.parse(body).body)
    add_thread_barriers(
        items,
        [],
        rename_groups=rename_groups or {},
        axis_sizes=axis_sizes,
        definitions=ast.parse(definitions).body,
        masks=frozenset(),
        loop_headers=loop_headers,
        grid=grid,
        outer_dims=outer_dims,
    )
    return _kinds(items)


def _loop_terms(
    header: str, *terms: str
) -> tuple[AddressMaps, list[sympy.Expr | None]]:
    """``terms`` in the body of a loop, each 64 threads', as the address maps have them."""
    loop = _loop_header(header)
    loop.body = ast.parse("\n".join(terms)).body
    maps = AddressMaps(
        axis_sizes={0: 64},
        loop_counts={},
        leaves=loop.body,
        definitions=[],
        renames={},
        loaded=(),
        constants={},
        outer_loops=[loop],
    )
    return maps, [maps.translate(term.value, term) for term in loop.body]


def _named_terms(definitions: str, *terms: str) -> list[sympy.Expr | None]:
    """``terms`` behind the ``definitions`` of 64 threads, translated one after another."""
    leaves = ast.parse("\n".join(terms)).body
    maps = AddressMaps(
        axis_sizes={0: 64},
        loop_counts={},
        leaves=leaves,
        definitions=ast.parse(definitions).body,
        renames={},
        loaded=(),
        constants={},
    )
    return [maps.translate(cast("ast.Expr", leaf).value, leaf) for leaf in leaves]


def test_a_name_is_translated_once_however_often_it_is_read() -> None:
    """Each name reads the one before it three times.  Translated anew for each of them, ten
    such names take 3**10 times as long as one."""
    definitions = ["value_0 = cute.arch.thread_idx()[0]"] + [
        f"value_{step + 1} = value_{step} + 2 - value_{step} + value_{step}"
        for step in range(10)
    ]
    with patch.object(
        AddressMaps, "_translate", autospec=True, side_effect=AddressMaps._translate
    ) as translate:
        (term,) = _named_terms("\n".join(definitions), "value_10")
    assert term == thread_symbol(0) + 20
    assert translate.call_count < 200


def test_names_that_read_each_other_are_translated_from_where_one_begins() -> None:
    """``first`` is unknown inside its own definition, and ``second`` inside its own: a value
    that one of them had within the other is not its value elsewhere."""
    definitions = "first = second + 1\nsecond = first + 3"
    forward = _named_terms(definitions, "first", "second")
    backward = _named_terms(definitions, "second", "first")[::-1]
    alone = [*_named_terms(definitions, "first"), *_named_terms(definitions, "second")]
    for terms in (forward, backward, alone):
        for term in terms:
            assert term is not None
            # (an unknown number of its own, and 4)
            assert term.as_coeff_Add()[0] == 4
    assert forward[0] != forward[1]
    assert backward[0] != backward[1]


@pytest.mark.parametrize(
    ("start", "header"),
    [
        ("64 * (k % 2)", "for c in range(start, 128, 64)"),
        ("k % 2", "for c in range(start, 2)"),
    ],
)
def test_the_trips_of_a_loop_do_not_rest_on_what_an_address_read_before(
    start: str, header: str
) -> None:
    """``k`` is odd behind its loop, and 0 behind the other statement: the loop runs twice,
    and not once.  An address has ``k`` as its loop leaves it, a header for any number."""
    chunks = _loop_header(header)
    (leaf,) = ast.parse("start").body
    maps = AddressMaps(
        axis_sizes={0: 64},
        loop_counts={},
        leaves=[leaf],
        definitions=ast.parse(
            f"for k in range(1, 4, 2): pass\nk = 0\nstart = {start}"
        ).body,
        renames={},
        loaded=(),
        constants={},
        outer_loops=[chunks],
    )
    assert maps.translate(cast("ast.Expr", leaf).value, leaf) is not None
    assert maps.trip_count(chunks) is None


def test_a_start_that_reads_its_own_loop_does_not_rest_on_an_earlier_address() -> None:
    """``x`` reads ``k``, which starts at ``2 * x`` of the iteration before the first.  Each
    iteration has ``k`` one further, whichever of the two an address read first."""
    for leaves in (("k",), ("x", "k"), ("k", "x")):
        terms = ast.parse("\n".join(leaves)).body
        maps = AddressMaps(
            axis_sizes={0: 64},
            loop_counts={},
            leaves=terms,
            definitions=ast.parse("tid = cute.arch.thread_idx()[0]\nx = k + tid").body,
            renames={},
            loaded=(),
            constants={},
            outer_loops=[_loop_header("for k in range(2 * x, 512)")],
            starts_differ=True,
        )
        for leaf, name in zip(terms, leaves, strict=True):
            term = maps.translate(cast("ast.Expr", leaf).value, leaf)
            assert term is not None
            assert term.coeff(uniform_symbol("k")) == 1, (leaves, name)
            assert term.coeff(thread_symbol(0)) == (2 if name == "k" else 1)


def test_a_loop_that_starts_at_what_it_defined_keeps_its_barrier() -> None:
    """Thread ``t`` loads ``x[66 + 2 * t]``, which thread ``t + 1`` stores, also where another
    address reads ``offset`` first."""
    accesses = (
        f"v = {_pointer('x', 'k + 3 * tid + 2')}.load()\n"
        f"{_pointer('x', 'k + 3 * tid')}.store(v)\n"
    )
    definitions = (
        "for k in range(32, 33):\n    pass\n"
        "offset = k\n"
        "tid = cutlass.Int32(cute.arch.thread_idx()[0])"
    )
    for before in ("", f"u = {_pointer('y', 'offset')}.load()\n"):
        assert "sync" in _root_items(
            before + accesses,
            definitions,
            {0: 64},
            [_loop_header("for k in range(2 * offset - tid, 2 * offset - tid + 1)")],
            outer_dims=True,
        )


def test_what_is_approximate_in_a_loaded_index_is_not_so_in_what_reads_it() -> None:
    """``shift`` is an argument, which the model has approximately, and ``row`` an unknown
    number whatever it is.  The digits of the threads tell their elements apart, also where
    another address reads ``row`` first."""
    accesses = (
        "if tid != 0:\n"
        f"    v = {_pointer('x', 'row', *_digits('tid'))}.load()\n"
        f"    {_pointer('x', 'row', *_digits('tid'))}.store(v + 1)\n"
    )
    definitions = (
        "tid = cutlass.Int32(cute.arch.thread_idx()[0])\n"
        f"r = {_pointer('rows', 'tid + shift')}.load()\n"
        "row = r + 1"
    )
    for before in ("", f"u = {_pointer('y', 'row + 1')}.load()\n"):
        assert "sync" not in _root_items(before + accesses, definitions, {0: 64})


@pytest.mark.parametrize(
    ("statement", "read", "barrier"),
    [
        # Offsets of -1 and less, which one access alone has.
        ("{}", "offset", True),
        ("{}", "(offset ^ 3)", True),
        ("{}", "offset % 8", True),
        ("{}", "7 * (_cute_python_mod(tid, -8) - tid % -8)", True),
        ("for k in range(2, -3, -1):\n    {}", "k", True),
        ("for k in range(n, 4):\n    {}", "k", True),
        ("for k in range(-1, 2):\n    {}\nfor k in range(3):\n    pass", "k", True),
        # And offsets that are not negative.
        ("{}", "(tid ^ 3)", False),
        ("if twice < 99:\n    {}", "(twice ^ 3)", False),
        ("{}", "(offset & 15)", False),
        ("{}", "_cute_python_mod(offset, 8)", False),
        ("{}", "(8 * offset) % 8", False),
        ("for k in range(4, -1, -1):\n    {}", "k", False),
        ("for k in range(tid, 64):\n    {}", "k", False),
    ],
)
def test_an_offset_counts_with_its_sign(
    statement: str, read: str, barrier: bool
) -> None:
    """Each of 64 threads loads an element behind those that the threads store, or,
    with a negative offset, one of them."""
    items = _root_items(
        statement.format(f"v = {_pointer('x', f'tid + 64 + {read}')}.load()")
        + f"\n{_pointer('x', 'tid')}.store(w)\n",
        "tid = cutlass.Int32(cute.arch.thread_idx()[0])\ntwice = 2 * tid + 1\n"
        f"offset = {_pointer('offsets', 'tid')}.load()\n",
        {0: 64},
    )
    assert ("sync" in items) == barrier, items


@pytest.mark.parametrize(
    ("finished", "around", "body", "barrier"),
    [
        # ``k`` is the variable of the loop around the body, not of a finished one.
        (
            "for k in range(3): pass",
            "for k in range(-1, 3)",
            "for j in range(k, 9):\n    {}",
            True,
        ),
        (
            "for k in range(-1, 3): pass",
            "for k in range(3)",
            "for j in range(k, 9):\n    {}",
            False,
        ),
        (
            "for j in range(k, 9): pass",
            "for k in range(3)",
            "for j in range(k, 9):\n    {}",
            False,
        ),
        ("", "for k in range(3)", "for j in range(k ^ 3, 9):\n    {}", False),
        # So it is for a loop that has finished inside that one: its sign, and its
        # start, which is -1 at the first ``k``.
        (
            "for k in range(3): pass\nfor j in range(k ^ 3, 9): pass",
            "for k in range(-1, 3)",
            "{}",
            True,
        ),
        (
            "for k in range(3): pass\nfor j in range((2 * k + 1) % 2, 2, 4): pass",
            "for k in range(-1, 3)",
            "{}",
            True,
        ),
        # The load is behind the body's own loop over the name, not in it.
        (
            "",
            "for j in range(-1, 3)",
            "for j in range(3): pass\n{}",
            True,
        ),
        # From the second iteration on ``k`` is what a later loop left, -1.
        (
            "for k in range(3): pass",
            "for i in range(3)",
            "for j in range(k, 9):\n    {}\nfor k in range(-3, 0): pass",
            True,
        ),
        (
            "for k in range(3): pass\nfor j in range(k, k + 1): pass",
            "for i in range(3)",
            "{}\nfor k in range(-3, 0): pass",
            True,
        ),
        # Another statement sets the name too: ``j`` starts at -1.
        (
            "k = 0",
            "for i in range(3)",
            "for j in range(k % 2 - 1, 2, 4):\n    {}\nfor k in range(1, 4, 2): pass",
            True,
        ),
        (
            "k = -1",
            "for i in range(3)",
            "for j in range(k, 9):\n    {}\nfor k in range(3): pass",
            True,
        ),
        (
            "for k in range(3): pass\nk = k - 3",
            "for i in range(3)",
            "for j in range(k, 9):\n    {}",
            True,
        ),
        (
            "",
            "for k in range(3)",
            "k = k - 3\nfor j in range(k, 9):\n    {}",
            True,
        ),
    ],
)
def test_a_loop_starts_at_the_variable_of_another_one(
    finished: str, around: str, body: str, barrier: bool
) -> None:
    items = _root_items(
        body.format(f"v = {_pointer('x', 'tid + 64 + j')}.load()")
        + f"\n{_pointer('x', 'tid')}.store(w)\n",
        f"{finished}\ntid = cutlass.Int32(cute.arch.thread_idx()[0])\n",
        {0: 64},
        [_loop_header(around)],
    )
    assert ("sync" in items) == barrier, items


@pytest.mark.parametrize(
    ("finished", "around", "body"),
    [
        ("", ["for k in range(1, 2)"], "k = k + 2"),
        ("for k in range(1, 2): pass", [], "k = k + 2"),
        ("", [], "for k in range(1, 2): pass\nk = k + 2"),
    ],
)
def test_an_address_reads_a_name_as_its_loop_leaves_it(
    finished: str, around: list[str], body: str
) -> None:
    # With ``k`` as any number, 99 * k + 1 is no multiple of 3.  But it is 298, whose
    # cast leaves 42: thread 14 stores what every thread loads.
    items = _root_items(
        f"{body}\nv = {_pointer('x', 'cutlass.Uint8(99 * k + 1)')}.load()\n"
        f"{_pointer('x', '3 * tid')}.store(w)\n",
        f"{finished}\ntid = cutlass.Int32(cute.arch.thread_idx()[0])\n",
        {0: 64},
        [_loop_header(header) for header in around],
    )
    assert "sync" in items, items


@pytest.mark.parametrize(("other", "trips"), [("", 1), ("k = 0", None)])
def test_the_trips_of_a_loop_that_starts_at_a_name_set_twice_are_unknown(
    other: str, trips: int | None
) -> None:
    # ``k`` is odd behind its loop, but not behind the other statement.
    chunks = _loop_header("for c in range(64 * (k % 2), 128, 64)")
    maps = AddressMaps(
        axis_sizes={0: 64},
        loop_counts={},
        leaves=[],
        definitions=ast.parse(f"for k in range(1, 4, 2): pass\n{other}").body,
        renames={},
        loaded=(),
        constants={},
        outer_loops=[chunks],
    )
    assert maps.trip_count(chunks) == trips


@pytest.mark.parametrize(
    ("row", "again", "closed"),
    [
        # Thread 0 loads what thread 1 stored at the same ``a`` and the ``k`` before.
        ("a", "k = k + 1", True),
        ("a", "for k in range(3): pass", True),
        # The threads meet within one iteration only.
        ("4 * a + k", "pass", False),
    ],
)
def test_a_barrier_closes_the_body_unless_all_its_variables_are_equal(
    row: str, again: str, closed: bool
) -> None:
    items: list[ast.AST | LanePlacement] = list(
        ast.parse(
            f"v = {_pointer('x', row, 'tid + 1')}.load()\n"
            f"{_pointer('x', row, 'tid')}.store(w)\n{again}\n"
        ).body
    )
    add_thread_barriers(
        items,
        [],
        rename_groups={},
        axis_sizes={0: 64},
        definitions=ast.parse("tid = cutlass.Int32(cute.arch.thread_idx()[0])").body,
        masks=frozenset(),
        loop_variables=frozenset({"a", "k"}),
        loop_body=items,
        loop_headers=[
            _loop_header("for a in range(8)"),
            _loop_header("for k in range(4)"),
        ],
    )
    assert _kinds(items) == ["stmt", "sync", "stmt", "stmt"] + ["sync"] * closed, items


@pytest.mark.parametrize("start", ["first", "j"])
def test_a_loop_around_the_body_starts_at_the_variable_of_a_finished_one(
    start: str,
) -> None:
    # ``k`` is -1 at first, so ``first`` is -4 and ``p`` may be negative as well.
    items = _root_items(
        f"for p in range(m, 9):\n    v = {_pointer('x', 'tid + 64 + p')}.load()\n"
        f"{_pointer('x', 'tid')}.store(w)\n",
        "for k in range(3): pass\nfirst = k ^ 3\nfor j in range(first, 9): pass\n"
        "tid = cutlass.Int32(cute.arch.thread_idx()[0])\n",
        {0: 64},
        [
            _loop_header("for k in range(-1, 3)"),
            _loop_header(f"for m in range({start}, 9)"),
        ],
    )
    assert "sync" in items, items


def test_a_loop_may_start_at_an_element_that_all_threads_load() -> None:
    # The loop's header asks for the value before ``k`` is known as one for all threads.
    pointer = _pointer("x", "first + tid")
    items = _root_items(
        f"for j in range(first, n):\n    v = {pointer}.load()\n{pointer}.store(v)\n",
        f"first = {_pointer('starts', 'k')}.load()\n"
        "tid = cutlass.Int32(cute.arch.thread_idx()[0])\n",
        {0: 64},
        [_loop_header("for k in range(3)")],
    )
    assert "sync" not in items, items


@pytest.mark.parametrize(
    ("nest", "load", "store", "rows"),
    [
        # A tile behind the stored one, where ``k`` starts below 0.
        (
            "for k in range(begin, 64, 64):\n    q = k + tid\n    if q < 64:\n        {}\n",
            "q + 64",
            "q",
            1,
        ),
        # Element -1 of a row is the last one of the row before.
        ("if q < n:\n    {}\n", "n * row + q", "n * row + q", 2),
        # The remainder is 1 where ``n`` is not negative, and then the mask bounds the
        # loaded index too.
        ("if tid + 1 < 64:\n    {}\n", "tid + (2 * n + 1) % 2 + 64", "tid + 1", 1),
        # The remainder may be -1, so the ends are 68 and 34: one row runs into the next.
        (
            "if 3 * tid < 67 - (2 * n + 1) % 2:\n    {}\n",
            "66 * row + 3 * tid",
            "66 * row + 3 * tid",
            2,
        ),
        (
            "if tid < 33 - (2 * n + 1) % 2:\n    {}\n",
            "32 * row + tid",
            "32 * row + tid",
            2,
        ),
    ],
)
def test_a_mask_does_not_bound_an_index_from_below(
    nest: str, load: str, store: str, rows: int
) -> None:
    items = _root_items(
        nest.format(f"v = {_pointer('x', load)}.load()")
        + nest.format(f"{_pointer('x', store)}.store(w)"),
        "tid = cutlass.Int32(cute.arch.thread_idx()[0])\n"
        "row = cutlass.Int32(cute.arch.thread_idx()[1])\n"
        "q = k + tid\n",
        {0: 64, 1: rows},
        [_loop_header("for k in range(begin, 64, 64)")],
    )
    assert "sync" in items, items


# ``r`` is ``q``, but for the sign of a remainder.
_SQUARED_SIGN = "m = (2 * n + 1) % 2\nr = tid + m * m\nq = tid + 1"
_FOUR_AND_TWO = "4 * tid + (4 * n + 2) % 4 * tid"
_BYTE = "cutlass.Uint8(q + 257)"


@pytest.mark.parametrize(
    ("threads", "names", "masks", "load", "store"),
    [
        # An index that a mask bounds, from a loop or a remainder of open sign.
        (256, "q = k + tid", ("q < 300",) * 2, _BYTE, "q"),
        (256, "q = (4 * k - 256) % 8 + tid", ("q < 300",) * 2, _BYTE, "q"),
        # The remainder stands in the masks alone, in one of them, or in the addresses.
        (256, _SQUARED_SIGN, ("r < 300",) * 2, _BYTE, "q"),
        (256, _SQUARED_SIGN, ("q < 300", "r < 300"), _BYTE, "q"),
        (256, _SQUARED_SIGN, ("q < 300",) * 2, "cutlass.Uint8(r + 257)", "r"),
        (
            100,
            f"r = ({_FOUR_AND_TWO}) // 4\nq = 6 * tid // 4",
            ("r < 300",) * 2,
            _BYTE,
            "q",
        ),
        (
            100,
            f"r = tid + _cute_python_mod({_FOUR_AND_TWO}, 4)\nq = tid + 6 * tid % 4",
            ("r < 300",) * 2,
            _BYTE,
            "q",
        ),
        # Beside a mask with a uniform end, or in the end itself.
        (256, _SQUARED_SIGN, ("q < n and r < 300",) * 2, _BYTE, "q"),
        (256, _SQUARED_SIGN, ("q < 299 + m * m",) * 2, _BYTE, "q"),
        (256, _SQUARED_SIGN, ("299 + m * m > q",) * 2, _BYTE, "q"),
        # And one that depends on ``n`` alone, but for its sign.
        (
            3,
            "q = tid",
            ("q < 300",) * 2,
            "cutlass.Uint8(q + 258) + 3 * ((n + 15 * tid) % 5)",
            "q",
        ),
    ],
)
def test_an_open_sign_shows_no_threads_apart(
    threads: int, names: str, masks: tuple[str, str], load: str, store: str
) -> None:
    # The 257 is a 1 in 8 bits, so a thread loads what another one stores.  The proof
    # takes the cast for its operand (KNOWN_GAPS.md,
    # cute-barrier-proof-takes-operations-approximately), so it may tell nothing by the
    # parts of these indices.
    items = _root_items(
        f"if {masks[0]}:\n    v = {_pointer('x', load)}.load()\n"
        f"if {masks[1]}:\n    {_pointer('x', store)}.store(v)\n",
        f"tid = cutlass.Int32(cute.arch.thread_idx()[0])\n{names}\n",
        {0: threads},
        [_loop_header("for k in range(n, 300, 256)")],
    )
    assert "sync" in items, items


def test_the_tighter_of_two_bounds_is_the_same_in_either_order() -> None:
    # The conjuncts of a mask have no order.
    begin, end = uniform_symbol("begin"), uniform_symbol("end")
    for bounds, tightest in (
        ((20, 300), 20),
        ((300, math.inf), 300),
        ((end, 300), 300),
        ((end, math.inf), math.inf),
        ((end, begin), begin),
    ):
        assert _tighter(*bounds) == _tighter(*reversed(bounds)) == tightest


@pytest.mark.parametrize(
    "terms",
    [
        ("(n + tid) % 64",),
        ("(n + tid) // 8", "(n + tid) % 8"),
        ("64 * ((8 * offset + 5) % 8) + tid",),
    ],
)
def test_equal_remainders_of_open_sign_are_one_threads(terms: tuple[str, ...]) -> None:
    pointer = _pointer("x", *terms)
    items = _root_items(
        f"v = {pointer}.load()\n{pointer}.store(v + 1)\n",
        "tid = cutlass.Int32(cute.arch.thread_idx()[0])\n"
        f"offset = {_pointer('offsets', 'tid')}.load()\n",
        {0: 64},
    )
    assert items == ["stmt", "stmt"]


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _add_to_both(x: torch.Tensor, y: torch.Tensor) -> None:
    for i, j in hl.tile(x.shape):
        x[i, j] += 1
    for i, j in hl.tile(y.shape):
        y[i, j] += 2


def test_an_update_in_a_second_loop_nest_has_no_barrier() -> None:
    # The program's number within the second nest is a difference, ``pid - 1``, and the
    # tile of the only one along a dimension is that number ``% 1``.
    code = _generate(
        _add_to_both,
        (torch.empty(5, 10), torch.empty(5, 10)),
        block_sizes=[[8, 16], [8, 16]],
        num_threads=[[8, 16], [8, 16]],
    )
    assert " % num_blocks_1" in code
    assert not _barriers(_kernel_function(code)), code


def test_the_ends_of_an_interval_are_not_rounded() -> None:
    # Thread 1 loads the element 0 that thread 0 stores.
    factor = 2**53 + 1
    items = _root_items(
        f"if tid == 1:\n    v = {_pointer('x', f'(tid - 1) * {factor}')}.load()\n"
        f"if tid == 0:\n    {_pointer('x', '0')}.store(w)\n",
        "tid = cutlass.Int32(cute.arch.thread_idx()[0])\n",
        {0: 2},
    )
    assert "sync" in items, items


@pytest.mark.parametrize(
    ("values", "apart"),
    [
        ("range(0, 9)", True),
        ("range(n, 9)", True),
        ("range(8, -1, -1)", False),
        ("range(0, 9, n)", False),
        ("(2, 1)", False),
    ],
)
def test_later_iterations_have_the_larger_index_only_in_an_ascending_loop(
    values: str, apart: bool
) -> None:
    """Where ``x[k + 3]`` is read, no earlier iteration has stored ``x[k]``."""
    maps, (stored, read) = _loop_terms(f"for k in {values}", "k", "k + 3")
    ranges = maps.pair_ranges({}, {})
    assert (
        maps.apart_in_later_iterations(
            [stored], [read], loops=["k"], ranges=ranges, varying=["k"]
        )
        == apart
    )


@pytest.mark.parametrize(
    ("values", "apart"),
    [("range(3)", True), ("range(-1, 3)", False), ("(2, 1)", False)],
)
def test_a_loop_over_anything_but_a_range_may_have_a_negative_variable(
    values: str, apart: bool
) -> None:
    """``x[tid + 64 + k]`` is behind what the 64 threads store, unless ``k`` is negative."""
    maps, (stored, read) = _loop_terms(
        f"for k in {values}",
        "cute.arch.thread_idx()[0]",
        "cute.arch.thread_idx()[0] + 64 + k",
    )
    ranges = maps.pair_ranges({}, {})
    proven = maps.same_thread([stored], [read], ranges=ranges, varying=["k"])
    assert bool(proven) == apart


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _reverse_columns(x: torch.Tensor, offsets: torch.Tensor) -> None:
    for row in hl.grid(x.size(0)):
        for tile in hl.tile(256):
            x[row, tile] = x[row, offsets[tile] + tile.index + 256]


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _reverse_columns_by_remainders(x: torch.Tensor, offsets: torch.Tensor) -> None:
    for row in hl.grid(x.size(0)):
        for tile in hl.tile(256):
            x[row, tile] = x[row, torch.fmod(offsets[tile], 512) + tile.index + 256]


_REVERSE_KERNELS = (_reverse_columns, _reverse_columns_by_remainders)
_REVERSE_CONFIG: dict[str, object] = {"block_sizes": [256], "num_threads": [256]}


@pytest.mark.parametrize("kernel", _REVERSE_KERNELS)
def test_loads_at_a_loaded_offset_are_ahead_of_the_stores(
    kernel: helion.Kernel,
) -> None:
    # The offset may be negative, as those of ``test_columns_reversed_in_place`` are:
    # a thread then loads what another one stores.
    code = _generate(
        kernel,
        (torch.empty(8, 264), torch.zeros(256, dtype=torch.int32)),
        **_REVERSE_CONFIG,
    )
    function = _kernel_function(code)
    (barrier,) = _barriers(function)
    load, store = (
        node.lineno
        for node in ast.walk(function)
        if isinstance(node, (ast.Assign, ast.Expr))
        and "x.iterator" in ast.unparse(node)
    )
    assert load < barrier.lineno < store, code


# 126 times this rounds down as a double.
_FAR = 2**53 + 33


@pytest.mark.parametrize(
    ("base", "below", "loop", "read", "stored", "meet"),
    [
        ("8 * tid", 500, "", "base + 500", "base", False),
        # Thread 63 reads element 0 in the second pair, which thread 0 stores.
        ("2 * tid", 127, "", f"(base - 128) * {_FAR}", f"base * {_FAR}", False),
        ("2 * tid", 127, "", f"(base - 126) * {_FAR}", f"base * {_FAR}", True),
        # Thread 62 stores element 496, which thread 0 reads where it loads -1, in the
        # last but one iteration of a descending loop, and for the remainder of -1,
        # which has the sign of the dividend.
        ("8 * tid", 500, "", "base + 497 + offsets_of_tid", "base", True),
        ("8 * tid", 500, "for k in range(2, -3, -1):", "base + 497 + k", "base", True),
        ("8 * tid", 500, "", "497 + (base - 1) % 8", "base", True),
        # -255 beside 1, for thread 1.
        (
            "256 + tid",
            300,
            "",
            "base + tid % -256 - _cute_python_mod(tid, -256) - 224",
            "base",
            True,
        ),
        # The 288 of thread 32 is 32 in eight bits, and so is 2**32 + 32 in 32 bits.
        (
            "256 + tid",
            300,
            "",
            "cutlass.Int32(cutlass.Uint8(base))",
            "base - 224",
            True,
        ),
        # The sum of two eight-bit numbers has eight bits: 32 again.
        (
            "256 + tid",
            300,
            "",
            "base + cutlass.Int32(cutlass.Uint8(255) + cutlass.Uint8(33))",
            "base",
            True,
        ),
        (
            f"cutlass.Int64(tid) + {2**32}",
            2**32 + 44,
            "",
            "cutlass.Int32(base)",
            f"base - {2**32 - 32}",
            True,
        ),
        # Thread 63 stores the 504 that thread 0 reads for a half: the sum of two is
        # one, also less twice the zero that one is.
        (
            "8 * tid",
            511,
            "",
            "base + 505 - cutlass.Int32(half + half)",
            "base - 2 * cutlass.Int32(half)",
            True,
        ),
        (
            "8 * tid",
            511,
            "",
            "base + 505 - cutlass.Int32(half + half - 2 * cutlass.Int32(half))",
            "base",
            True,
        ),
        # And in the second of the two iterations that a step of one makes, which is
        # 2**32 + 1 in 32 bits.
        (
            "8 * tid",
            511,
            f"for k in range(0, 2, cutlass.Int32(cutlass.Int64({2**32 + 1}))):",
            "base + 505 - k",
            "base",
            True,
        ),
        (
            "8 * tid",
            511,
            "for k in range(0, 2, cutlass.Int32(65536) * cutlass.Int32(65536) + 1):",
            "base + 505 - k",
            "base",
            True,
        ),
        # The same with a remainder and a quotient of numbers that wrap, and with a stop
        # that wrapped before it got 64 bits: -2 in the second iteration there.
        (
            "8 * tid",
            511,
            f"for k in range(0, 2, cutlass.Int32(cutlass.Int64({2**32 + 1})) % 3):",
            "base + 505 - k",
            "base",
            True,
        ),
        (
            "8 * tid",
            511,
            "for k in range(0, 2, (cutlass.Int32(65536) * cutlass.Int32(65536) + 4) // 4):",
            "base + 505 - k",
            "base",
            True,
        ),
        (
            "8 * tid",
            511,
            "for k in range(0, cutlass.Int64(cutlass.Uint32(-1)) + 2, 2147483647):",
            "base + 506 + cutlass.Int32(2 * cutlass.Int64(k))",
            "base",
            True,
        ),
        # A quotient of -2**31 for thread 32: it reads the 256 of thread 0.
        (
            "256 + tid",
            300,
            "",
            f"base + 96 + (tid * cutlass.Int32({2**26})) // cutlass.Int32({2**24})",
            "base",
            True,
        ),
    ],
)
def test_what_the_parts_of_a_bounded_index_prove(
    base: str, below: int, loop: str, read: str, stored: str, meet: bool
) -> None:
    """A thread stores what another one reads, or none does: 64 threads, each with
    a ``base`` of its own under the guard ``base < below``.  The addresses have 64
    bits."""
    address = _pointer("x", "AT").replace("Int32", "Int64")
    load = f"v = {address.replace('AT', read)}.load()"
    items = _root_items(
        f"if base < {below}:\n"
        f"    offsets_of_tid = {_pointer('offsets', 'tid')}.load()\n"
        + (f"    {loop}\n        {load}\n" if loop else f"    {load}\n")
        + f"if base < {below}:\n"
        f"    {address.replace('AT', stored)}.store(w)\n",
        f"tid = cutlass.Int32(cute.arch.thread_idx()[0])\nbase = {base}\n",
        {0: 64},
    )
    assert items == (["stmt", "sync", "stmt"] if meet else ["stmt", "stmt"])


@pytest.mark.parametrize(
    ("stored", "loaded", "address", "meet"),
    [
        # Rows of 90 in a view of rows of 96: a row and a column are one index.
        ("base + k", "base + k", "96 * (({e}) // 90) + ({e}) % 90", False),
        (
            "base + k",
            "base + k",
            "96 * (({e}) // 90) + _cute_python_mod({e}, 90)",
            False,
        ),
        # Thread 0 stores the element 8 that thread 1 loads.
        ("base + k + 1", "base + k", "96 * (({e}) // 90) + ({e}) % 90", True),
        # Element 90 has the column of element 0, and element 45 has its row too.
        ("base + k", "base + k", "({e}) % 90", True),
        ("base + k", "base + k", "96 * (({e}) // 90) + ({e}) % 45", True),
        # In eight bits thread 32 has the elements of thread 0, and in 32 bits so has
        # thread 32 after a product with 2**24.
        (
            "cutlass.Int32(cutlass.Uint8(base + k))",
            "cutlass.Int32(cutlass.Uint8(base + k))",
            "96 * (({e}) // 90) + ({e}) % 90",
            True,
        ),
        (
            f"(base + k) * cutlass.Int32({2**24})",
            f"(base + k) * cutlass.Int32({2**24})",
            "96 * (({e}) // 90) + ({e}) % 90",
            True,
        ),
        # The model has ``4 * tid`` for a quotient and ``base + k`` for the other one.  But
        # their dividends wrap: thread 32 has the elements 128 and up, as thread 11 has
        # from its 132 on, and those of thread 0.
        *(
            (index, index, "96 * (({e}) // 90) + ({e}) % 90", True)
            for index in (
                f"base + k + (tid * cutlass.Int32({2**26})) // cutlass.Int32({2**24})",
                f"((base + k) * cutlass.Uint32({2**24})) // cutlass.Uint32({2**24})",
            )
        ),
        # The model takes the multiple of 45 out of the dividend.  But in 32 bits it is
        # ``8 * pas``: thread 0 has the elements of thread 1 in its second pass.
        (
            "base + k + pas * cutlass.Int32(45) * cutlass.Int32(668106024)",
            "base + k + pas * cutlass.Int32(45) * cutlass.Int32(668106024)",
            "96 * (({e}) // 45) + ({e}) % 45",
            True,
        ),
        # The sum of two halves is one, and a half is zero as an integer: thread 0 stores
        # the element 8 that thread 1 loads.
        (
            "base + k + cutlass.Int32(half + half) - 2 * cutlass.Int32(half)",
            "base + k",
            "96 * (({e}) // 90) + ({e}) % 90",
            True,
        ),
    ],
)
def test_what_a_quotient_and_a_remainder_of_one_index_prove(
    stored: str, loaded: str, address: str, meet: bool
) -> None:
    """64 threads store packets of eight elements each, under a guard of the first one:
    ``base = 8 * tid`` is one quantity then, beside the ``k`` of a packet."""
    loops = "if base < 500:\n    for pas in range(2):\n        for k in range(8):\n"
    items = _root_items(
        f"{loops}            {_pointer('x', address.format(e=stored))}.store(w)\n"
        f"{loops}            v = {_pointer('x', address.format(e=loaded))}.load()\n",
        "tid = cutlass.Int32(cute.arch.thread_idx()[0])\nbase = 8 * tid\n",
        {0: 64},
    )
    assert items == (["stmt", "sync", "stmt"] if meet else ["stmt", "stmt"])


# 45 times this number is 8 in 32 bits.
_WRAPS_TO_8 = "cutlass.Int32(45) * cutlass.Int32(668106024)"


@pytest.mark.parametrize(
    ("stores_at", "loads_at", "address", "definition"),
    [
        # Thread 45 has the quotient 4: its product wraps to 0, and it loads what
        # thread 0 stores.
        pytest.param(
            "base < 8",
            "base < 500 and tid == 45",
            "cutlass.Int32(1073741824) * (({e}) // 90) + ({e}) % 90",
            "",
            id="product",
        ),
        # Thread 1 stores the element 8 (``e = 8``) that thread 11 loads (``e = 90``).
        pytest.param(
            "base < 500",
            "base < 500",
            f"{_WRAPS_TO_8} * (({{e}}) // 90) + ({{e}}) % 90",
            "",
            id="factor",
        ),
        # 264 is 8 in eight bits: thread 33 loads the element 3 of ``e = 270``, which
        # thread 0 stores for ``e = 1``.
        pytest.param(
            "cutlass.Int32(cutlass.Uint8(base)) < 200",
            "cutlass.Int32(cutlass.Uint8(base)) < 200",
            "({e}) // 90 + 3 * (({e}) % 90)",
            "",
            id="guard",
        ),
        # The sum of two halves is one, and a half is zero as an integer.
        *(
            pytest.param(
                "base < 500",
                "base < 500",
                "96 * (({e}) // 90) + ({e}) % 90",
                f"half = {value}\n",
                id=name,
            )
            for name, value in (("float", "0.5"), ("quotient", "cutlass.Int32(1) / 2"))
        ),
    ],
)
def test_a_quotient_and_a_remainder_prove_nothing_beside_an_inexact_number(
    stores_at: str, loads_at: str, address: str, definition: str
) -> None:
    """Thread and packet as above.  For the model the index is one thread's."""
    stored = loaded = "base + k"
    if definition:
        stored += " + cutlass.Int32(half + half) - 2 * cutlass.Int32(half)"
    accesses = (
        (stores_at, f"{_pointer('x', address.format(e=stored))}.store(w)"),
        (loads_at, f"v = {_pointer('x', address.format(e=loaded))}.load()"),
    )
    items = _root_items(
        "".join(
            f"if {guard}:\n    for k in range(8):\n        {access}\n"
            for guard, access in accesses
        ),
        "tid = cutlass.Int32(cute.arch.thread_idx()[0])\nbase = 8 * tid\n" + definition,
        {0: 64},
    )
    assert items == ["stmt", "sync", "stmt"]


@pytest.mark.parametrize("wraps", [True, False])
def test_a_guard_that_folds_gives_a_thread_no_range(wraps: bool) -> None:
    """The guard of the load is ``tid < 4`` for the model.  Thread 32 passes it too, as
    its product is ``-2**31``: it loads at ``k = 0`` what thread 0 stores at ``k = 1``."""
    guard = "tid < 4"
    if wraps:
        guard = f"(tid * cutlass.Int32({2**26})) // cutlass.Int32({2**24}) < 16"
    element = _pointer("x", *_digits("(tid + 32 * k)"))
    items = _root_items(
        f"for k in range(2):\n    if tid < 4:\n        {element}.store(w)\n"
        f"for k in range(2):\n    if {guard}:\n        v = {element}.load()\n",
        "tid = cutlass.Int32(cute.arch.thread_idx()[0])\n",
        {0: 64},
    )
    assert items == (["stmt", "sync", "stmt"] if wraps else ["stmt", "stmt"])


@pytest.mark.parametrize("end", [320, 340])
def test_the_halves_of_a_row_are_apart_below_its_end(end: int) -> None:
    """A row of 320 values stored as two halves of 16 x 10: the first half ends where the
    second one starts, but only for ``e < 320``.  The CTA has a row of its own."""
    element = _pointer("x", "row", "10 * (e // 20) + 160 * (e // 10 % 2) + e % 10")
    items = _root_items(
        f"if e < {end}:\n    {element}.store(w)\nif e < {end}:\n    v = {element}.load()\n",
        "row = cutlass.Int32(cute.arch.block_idx()[0]) * 4\n"
        "e = cutlass.Int32(cute.arch.thread_idx()[0])\n",
        {0: 512},
    )
    assert items == (["stmt", "stmt"] if end == 320 else ["stmt", "sync", "stmt"])


def test_a_guard_on_another_tensor_leaves_a_bound_as_it_is() -> None:
    """The guard around ``y`` compares ``e`` in eight bits, the one around ``x`` does not.
    Some threads skip the branch, so a barrier between its two accesses is refused."""
    element = _pointer("x", "row", "10 * (e // 20) + 160 * (e // 10 % 2) + e % 10")
    items = _root_items(
        f"if cutlass.Int32(cutlass.Uint8(e)) < 4:\n    u = {_pointer('y', 'e')}.load()\n"
        f"if e < 320:\n    {element}.store(w)\n    v = {element}.load()\n",
        "row = cutlass.Int32(cute.arch.block_idx()[0]) * 4\n"
        "e = cutlass.Int32(cute.arch.thread_idx()[0])\n",
        {0: 512},
    )
    assert items == ["stmt", "stmt"]


_IN_A_BLOCK = (
    "block = cutlass.Int32(cute.arch.block_idx()[0])\n"
    "tid = cutlass.Int32(cute.arch.thread_idx()[0])\n"
)


@pytest.mark.parametrize(
    ("at", "blocks", "barrier"),
    [
        ("block * 8 + tid", 5, False),
        ("(block * 8 + tid) * 4", 5, False),
        # Only the launch knows how many blocks there are, or ``n``.
        ("block * 8 + tid", None, True),
        ("block * n + tid", 5, True),
    ],
)
def test_the_digits_of_a_tile_index_name_a_thread(
    at: str, blocks: int | None, barrier: bool
) -> None:
    for indices in (_digits("at"), ("35 * (at // 35) + 7 * (at // 7 % 5) + at % 7",)):
        element = _pointer("x", *indices)
        items = _root_items(
            f"{element}.store(w)\nv = {element}.load()\n",
            _IN_A_BLOCK + f"at = {at}\n",
            {0: 8},
            grid=blocks and {0: blocks},
        )
        assert items == (["stmt", "sync", "stmt"] if barrier else ["stmt", "stmt"])


# The remainder's dividend leaves 32 bits in the middle of block 1.  2**32 % 105 is 46, so
# threads 0 and 46 have one remainder.
_WRAPS_IN_A_BLOCK = (
    "(_cute_python_mod(block * 64 + tid + cutlass.Int32(2147483552), 105))"
)


@pytest.mark.parametrize(
    ("threads", "stored", "loaded", "guard", "last"),
    [
        # Block 4: the product is 0, and thread 0 loads the element 32.
        pytest.param(
            64,
            "tid",
            f"(tid + 8 * block - (block * cutlass.Int32({2**30})) // cutlass.Int32({2**27}))",
            "",
            None,
            id="block",
        ),
        # Block 1: thread 0 has 96 at ``k = 0``, thread 16 at ``k = 1``.
        pytest.param(
            24,
            f"(((block * 24 + tid) * cutlass.Int32({2**26})) // cutlass.Int32({2**24}) + 192 * k)",
            None,
            "",
            None,
            id="tile",
        ),
        pytest.param(64, _WRAPS_IN_A_BLOCK, None, "", None, id="remainder"),
        # The lowest 16 bits of the index with their sign.  Block 4,096 has others.
        pytest.param(
            8,
            "((block * 8 + tid) % 105)",
            "(((block * 8 + tid) * cutlass.Int32(65536)) // cutlass.Int32(65536) % 105)",
            "",
            None,
            id="shifted",
        ),
        # The guard keeps the product whole, and the proof divides it.
        pytest.param(
            8,
            "((block * 8 + tid) % 105)",
            "(((block * 8 + tid) * cutlass.Int32(65536)) // cutlass.Int32(65536) % 105)",
            "((block * 8 + tid) * cutlass.Int32(65536)) < 1000000",
            None,
            id="shifted under a guard",
        ),
        # ``at < 4`` for the model, but all threads of block 1 pass it: thread 16 at
        # ``k = 0`` and thread 0 at ``k = 1`` have element 16.
        *(
            pytest.param(32, "(tid + 16 * k)", None, guard, 0, id=name)
            for name, guard in (
                (
                    "guard on a product",
                    f"((block * 32 + tid) * cutlass.Int32({2**26})) // cutlass.Int32({2**24}) < 16",
                ),
                (
                    "guard on a sum",
                    "block * 32 + tid + cutlass.Int32(2147483616) < 4",
                ),
            )
        ),
    ],
)
def test_a_number_with_the_blocks_index_can_wrap(
    threads: int, stored: str, loaded: str | None, guard: str, last: int | None
) -> None:
    """Its digits name a thread where the number stays in 32 bits in each block (``last``
    is the last such one), and not where only the launch knows how many blocks there are.
    Those of a remainder, or of a quotient that the proof has in another form, name none
    (``last`` is None)."""
    body = ""
    for index, access in ((stored, "{}.store(w)"), (loaded or stored, "v = {}.load()")):
        body += "for k in range(4):\n"
        body += f"    if {guard or 'True'}:\n"
        body += f"        {access.format(_pointer('x', *_digits(index)))}\n"
    for blocks in (None, 1, 2, 3, 5, 4096, 4097):
        proven = None not in (last, blocks) and blocks <= last + 1
        items = _root_items(
            body, _IN_A_BLOCK, {0: threads}, grid=blocks and {0: blocks}
        )
        assert items == (["stmt", "stmt"] if proven else ["stmt", "sync", "stmt"])


@pytest.mark.parametrize("wraps", [True, False])
def test_an_index_that_folds_in_the_proof_names_no_element(wraps: bool) -> None:
    """The store has a guard on the dividend of its index, which is ``base + k`` for the
    model.  But thread 32's product with 2**24 is 0 in 32 bits: it stores thread 0's
    element."""
    dividend, index = "base + k", "dividend"
    if wraps:
        dividend = f"cutlass.Uint32(base + k) * cutlass.Uint32({2**24})"
        index = f"(dividend // cutlass.Uint32({2**24}))"
    items = _root_items(
        "for k in range(8):\n"
        f"    dividend = {dividend}\n"
        "    if dividend < 1000:\n"
        f"        {_pointer('x', *_digits(index))}.store(w)\n"
        "if base < 500:\n"
        "    for k in range(8):\n"
        f"        v = {_pointer('x', *_digits('(base + k)'))}.load()\n",
        "tid = cutlass.Int32(cute.arch.thread_idx()[0])\nbase = 8 * tid\n",
        {0: 64},
    )
    assert items == (["stmt", "sync", "stmt"] if wraps else ["stmt", "stmt"])


_IN_16_BITS = "cutlass.Int32(cutlass.Uint16(2048 * (64 * k + tid)))"


@pytest.mark.parametrize(
    ("load", "store", "barrier"),
    [
        # Each of 64 threads updates eight packets of its own, one after the other.
        ("8 * (64 * k + tid)", "8 * (64 * k + tid)", False),
        # Two packets a trip, so that the second of one trip is no other trip's first.
        ("8 * (64 * k + tid) + 4", "8 * (64 * k + tid)", False),
        # The packet behind it, which the next thread stores.
        ("8 * (64 * k + tid) + 8", "8 * (64 * k + tid)", True),
        # 32 packets of 2,048 elements are 65,536: threads 0 and 32 have the same one.
        (_IN_16_BITS, _IN_16_BITS, True),
    ],
)
def test_the_packets_of_a_flat_tile_that_updates_a_tensor_need_no_barrier(
    load: str, store: str, barrier: bool
) -> None:
    """A flattened tile addresses a tensor by its start and one offset."""
    items = _root_items(
        f"v = (x.iterator + cutlass.Int32({load})).load()\n"
        f"(x.iterator + cutlass.Int32({store})).store(v)\n",
        "tid = cutlass.Int32(cute.arch.thread_idx()[0])\n",
        {0: 64},
        loop_headers=[_loop_header("for k in range(8)")],
    )
    assert ("sync" in items) == barrier, items


@pytest.mark.parametrize(
    "body",
    [
        # ``alias`` may start at any element of ``x``: at the 32nd, thread 0 stores what
        # thread 32 loads.
        """
v = (x.iterator + cutlass.Int32(tid)).load()
(alias.iterator + cutlass.Int32(tid)).store(w)
""",
        # Of these two loads the pass keeps the second.
        """
v = (alias.iterator + cutlass.Int32(tid + 32)).load() + (x.iterator + cutlass.Int32(tid)).load()
(x.iterator + cutlass.Int32(tid)).store(v)
""",
    ],
)
def test_flat_addresses_of_two_names_in_one_storage_prove_nothing(body: str) -> None:
    items = _root_items(
        body,
        "tid = cutlass.Int32(cute.arch.thread_idx()[0])\n",
        {0: 64},
        rename_groups={"alias": "x"},
    )
    assert "sync" in items, items


def _flat_load(offset: str) -> str:
    return f"v = (x.iterator + cutlass.Int32({offset})).load()\n"


def _flat_store(offset: str) -> str:
    return f"(x.iterator + cutlass.Int32({offset})).store(w)\n"


@pytest.mark.parametrize(
    ("definitions", "body"),
    [
        (
            "base = tid + 32\nsaved = base\nbase = tid\n",
            _flat_load("saved") + _flat_store("base"),
        ),
        (
            "base = tid\nif tid < 32:\n    base = tid + 32\n",
            "saved = base\nbase = tid\n" + _flat_load("saved") + _flat_store("base"),
        ),
        (
            "base = tid\nfor k in range(1):\n    base = tid + 32\n",
            _flat_load("base") + "base = tid\n" + _flat_store("base"),
        ),
        (
            "base = tid\nif tid >= 32:\n    base = tid - 32\n",
            (
                f"if base < 4:\n    {_flat_store('tid')}base = tid\n"
                f"if tid < 4:\n    {_flat_load('base + 32')}"
            ),
        ),
        (
            "base = tid\nif tid >= 32:\n    base = tid - 32\n",
            (
                "if tid != 32:\n    base = tid\n"
                f"if base < 4:\n    {_flat_store('tid')}"
                f"if tid < 4:\n    {_flat_load('tid + 32')}"
            ),
        ),
        (
            "mask = tid < 64\nsaved = mask\nmask = tid < 4\n",
            (
                f"if saved:\n    {_flat_store('tid')}"
                f"if tid < 4:\n    {_flat_load('tid + 32')}"
            ),
        ),
        (
            "mask = tid < 4\nif tid >= 32:\n    mask = tid < 36\n",
            (
                "if tid != 32:\n    mask = tid < 4\n"
                f"if mask:\n    {_flat_store('tid')}"
                f"if tid < 4:\n    {_flat_load('tid + 32')}"
            ),
        ),
    ],
    ids=[
        "read_before_another_value",
        "set_in_a_branch_and_read_in_the_body",
        "set_in_a_loop_and_read_as_the_offset",
        "tested_before_another_value",
        "set_by_all_threads_but_one",
        "test_read_before_another_value",
        "test_set_by_all_threads_but_one",
    ],
)
def test_a_flat_address_rests_on_no_name_with_several_values(
    definitions: str, body: str
) -> None:
    """Thread 0 loads the element that thread 32 stores.  Which value of ``base`` or of
    ``mask`` a statement or a test reads is not tracked."""
    tid = "tid = cutlass.Int32(cute.arch.thread_idx()[0])\n"
    items = _root_items(body, tid + definitions, {0: 64})
    assert "sync" in items, items


def test_a_flat_address_may_rest_on_a_name_that_gets_its_value_twice() -> None:
    items = _root_items(
        _flat_load("saved") + _flat_store("base"),
        "tid = cutlass.Int32(cute.arch.thread_idx()[0])\n"
        "base = tid + 32\nsaved = base\nbase = tid + 32\n",
        {0: 64},
    )
    assert "sync" not in items, items


@pytest.mark.parametrize(
    ("guard", "barrier"),
    [("tid < 4", False), ("cutlass.Int32(cutlass.Uint8(tid)) < 4", True)],
)
def test_a_guard_on_eight_bits_keeps_no_thread_from_a_flat_address(
    guard: str, barrier: bool
) -> None:
    """Thread 256 passes the second guard, and loads what thread 0 stores."""
    items = _root_items(
        "if tid < 4:\n"
        "    (x.iterator + cutlass.Int32(tid + 256)).store(w)\n"
        f"if {guard}:\n"
        "    v = (x.iterator + cutlass.Int32(tid)).load()\n",
        "tid = cutlass.Int32(cute.arch.thread_idx()[0])\n",
        {0: 512},
    )
    assert ("sync" in items) == barrier, items


@pytest.mark.parametrize("moved", [False, True])
def test_the_start_of_a_tensor_that_the_kernel_sets_is_no_uniform_one(
    moved: bool,
) -> None:
    """Behind ``x = rows[7 - tid]`` each thread has a tensor of its own."""
    items = _root_items(
        "v = (x.iterator + cutlass.Int32(tid)).load()\n"
        "(x.iterator + cutlass.Int32(tid)).store(w)\n",
        "tid = cutlass.Int32(cute.arch.thread_idx()[0])\n"
        + ("x = rows[7 - tid]\n" if moved else ""),
        {0: 64},
    )
    assert ("sync" in items) == moved, items


def _digits(index: str) -> tuple[str, str, str]:
    return f"{index} // 35", f"{index} // 7 % 5", f"{index} % 7"


def test_the_parts_of_an_index_do_not_rest_on_a_name_set_twice() -> None:
    # Behind its loop ``k`` is 0 or 1, less than the 8 between two threads.  But it is
    # 8: thread 0 reads what thread 1 stores.
    items = _root_items(
        f"if base < 500:\n    v = {_pointer('x', 'base + k')}.load()\n"
        f"if base < 500:\n    {_pointer('x', 'base')}.store(w)\n",
        "for k in range(2): pass\nk = 8\n"
        "tid = cutlass.Int32(cute.arch.thread_idx()[0])\nbase = 8 * tid\n",
        {0: 64},
    )
    assert "sync" in items, items


def test_a_proof_is_not_reused_for_another_spelling() -> None:
    """The model takes the value in eight bits for the value, 256 and up here."""
    (statement, *definitions) = ast.parse(
        "v = x[base]\ntid = cute.arch.thread_idx()[0]\nbase = 256 + tid\n"
    ).body
    maps = AddressMaps(
        axis_sizes={0: 8},
        loop_counts={},
        leaves=[statement],
        definitions=definitions,
        renames={},
        loaded=(),
        constants={},
    )
    bounds = maps.bounds(statement, ["base < 264"])
    quantities = whole_quantities(bounds)
    ranges = maps.pair_ranges(bounds, bounds)
    # The maps know an expression by the identity of its node: all of them live.
    texts = ("base", "base - 255", "cutlass.Int32(cutlass.Uint8(base))")
    base, behind, narrow = (ast.parse(text, mode="eval").body for text in texts)
    whole = maps.translate(base, statement, quantities)
    stored = maps.translate(behind, statement, quantities)
    assert maps.same_thread([whole], [stored], ranges=ranges)
    # Thread 1 has thread 0's element in eight bits.
    assert maps.translate(narrow, statement, quantities) == whole
    assert not maps.same_thread([whole], [stored], ranges=ranges)


def test_unknown_call_rules() -> None:
    # A device loop whose body calls a helper of unknown purity is pinned,
    # but its loads and stores are visible: two loops only reading ``x``
    # (``softmax_two_pass``'s passes) need no barrier, and a loop storing
    # each thread's own elements (its index defined from the thread's
    # coordinate inside the loop, its value from the helper) needs none
    # against a later per-thread load.  A tensor handed to the helper itself
    # may be read or written by it.
    pass_over_x = (
        "for tile_offset_3 in range(cutlass.Int32(0), cutlass.Int32(256), cutlass.Int32(64)):\n"
        "    indices_3 = tile_offset_3 + cutlass.Int32(cute.arch.thread_idx()[0])\n"
        f"    values = {_pointer('x', 'indices_0', 'indices_3')}.load()\n"
        "    total = _helper(values)\n"
    )
    store_out = (
        "for tile_offset_3 in range(cutlass.Int32(0), cutlass.Int32(256), cutlass.Int32(64)):\n"
        "    indices_3 = tile_offset_3 + cutlass.Int32(cute.arch.thread_idx()[0])\n"
        "    scaled = _helper(total)\n"
        f"    {_pointer('out', 'indices_0', 'indices_3')}.store(scaled)\n"
    )
    sizes = {0: 64, 1: 2}
    assert _root_items(pass_over_x * 2, _ROW_DEFINITIONS, sizes) == ["stmt", "stmt"]
    assert _root_items(
        store_out + f"w = {_pointer('out', 'indices_0', 'indices_1')}.load()\n",
        _ROW_DEFINITIONS,
        sizes,
    ) == ["stmt", "stmt"]
    assert _root_items(
        f"_helper({_pointer('x', 'indices_0', '0')})\n"
        f"w = {_pointer('x', 'indices_0', 'indices_1')}.load()\n",
        _ROW_DEFINITIONS,
        sizes,
    ) == ["stmt", "sync", "stmt"]


def _tagged_store(text: str, regions: tuple[object, ...]) -> ast.AST:
    statement = ast.parse(text).body[0]
    assert isinstance(statement, ast.Expr)
    setattr(statement.value, HELION_ACCESS_REGIONS_ATTR, regions)
    return statement


@pytest.mark.parametrize(
    ("second_slice", "expected"),
    [
        pytest.param((512, 1280), ["stmt", "stmt"], id="apart"),
        pytest.param((511, 1279), ["stmt", "sync", "stmt"], id="meeting"),
    ],
)
def test_stores_to_recorded_regions_apart_need_no_barrier(
    second_slice: tuple[int, int], expected: list[str]
) -> None:
    # ``concat2d_dim1_simple``'s two copies: a packet store per-thread along
    # x (the persistent slice's flush, whose packet covers more than its
    # first element) and a store per-thread along y, of one row's slices.
    # The regions the codegen records decide whether the slices meet.
    row = sympy.Symbol("_helion_tile_begin_0", integer=True)
    first = _tagged_store(
        f"_cute_store_u32_vec({_pointer('out', 'indices_0', 'rindex_1')}, a)",
        ((row, sympy.Add(row, 1)), (sympy.Integer(0), sympy.Integer(512))),
    )
    second = _tagged_store(
        f"{_pointer('out', 'indices_0', '512 + indices_2')}.store(b)",
        (
            (row, sympy.Add(row, 1)),
            tuple(sympy.Integer(bound) for bound in second_slice),
        ),
    )
    definitions = ast.parse(
        "rindex_1 = cutlass.Int32(cute.arch.thread_idx()[0]) * 4\n"
        "indices_2 = cutlass.Int32(cute.arch.thread_idx()[1])\n"
    ).body
    items: list[ast.AST | LanePlacement] = [first, second]
    add_thread_barriers(
        items,
        [],
        rename_groups={},
        axis_sizes={0: 4, 1: 32},
        definitions=definitions,
        masks=frozenset(),
    )
    assert _kinds(items) == expected, [ast.unparse(s)[:60] for s in items]  # pyrefly: ignore [bad-argument-type]


_STAGING_DEFINITIONS = (
    "mma_tidx = cutlass.Int32(cute.arch.thread_idx()[0])"
    " + cutlass.Int32(cute.arch.thread_idx()[1]) * cutlass.Int32(32)\n"
    "mma_copy_tidx = mma_tidx\n"
    "mma_active = cutlass.Int32(cute.arch.thread_idx()[1]) < cutlass.Int32(2)\n"
)


def _staging_loop(
    tensor: str, source: str, flat: str, elements: int, offset: str = ""
) -> str:
    """The tcgen05 emitter's copy loop staging a ``[rows, 16]`` tile of ``source``.

    ``flat`` is the copying thread's flattened coordinate; ``offset`` is
    added to the row of the element it loads.
    """
    swizzled = (
        f"(_row % cute.size({tensor}.shape[0][0]), "
        f"_col % cute.size({tensor}.shape[0][1])), "
        f"_row // cute.size({tensor}.shape[0][0]), "
        f"_col // cute.size({tensor}.shape[0][1])"
    )
    return (
        f"for _load_i in range(({elements} + 64 - 1) // 64):\n"
        f"    _flat = {flat} + cutlass.Int32(_load_i) * cutlass.Int32(64)\n"
        f"    if _flat < cutlass.Int32({elements}):\n"
        "        _row = _flat // cutlass.Int32(16)\n"
        "        _col = _flat % cutlass.Int32(16)\n"
        f"        _gm = tile_offset_0 + _row{offset}\n"
        "        _gk = tile_offset_2 + _col\n"
        f"        {tensor}[{swizzled}] = {source}[_gm, _gk]"
        " if _gm < cutlass.Int32(256) and _gk < cutlass.Int32(256)"
        " else cutlass.Float16(0.0)\n"
    )


def _staging_body(flat: str, offset: str = "") -> str:
    """One K iteration of the partial-TMA matmul (``test_cute_partial_tma``).

    ``x`` is staged into shared memory by the copy threads on both sides of
    the full-tile branch, ``y`` on the partial side only, each side closed
    by the emitter's own barrier.
    """
    guarded = "    if mma_active:\n"
    return (
        "if tcgen05_tma_full_tile:\n"
        + guarded
        + textwrap.indent(_staging_loop("sA_mma", "x", flat, 2048, offset), 8 * " ")
        + "    cute.arch.sync_threads()\n"
        "else:\n"
        + guarded
        + textwrap.indent(_staging_loop("sA_mma", "x", flat, 2048, offset), 8 * " ")
        + guarded
        + textwrap.indent(_staging_loop("sB_mma", "y", flat, 256, offset), 8 * " ")
        + "    cute.arch.sync_threads()\n"
    )


_LANE_COORDINATE = "cutlass.Int32(cute.arch.thread_idx()[0])"


@pytest.mark.parametrize(
    ("flat", "offset", "accepted"),
    [
        pytest.param("mma_copy_tidx", "", True, id="owned_by_both_axes"),
        pytest.param(_LANE_COORDINATE, "", True, id="duplicate_stores"),
        pytest.param(
            _LANE_COORDINATE,
            " + cutlass.Int32(cute.arch.thread_idx()[1])",
            False,
            id="value_varies_along_the_other_axis",
        ),
    ],
)
def test_staging_loops_owning_their_elements_need_no_barrier(
    flat: str, offset: str, accepted: bool
) -> None:
    # The copy loops are pinned statements on the two sides of a branch, so
    # a barrier ordering them could not be placed; none is needed when every
    # address term of their stores reads the thread's flattened coordinate,
    # defined inside the loop from both thread axes: no other thread of the
    # CTA touches those elements, and the emitter's barriers stay as they
    # are.  With a coordinate along one axis alone, the threads of the other
    # axis store the same values to the same elements, which is benign; a
    # value that varies along that axis is a race, and the branch is
    # rejected.
    items: list[ast.AST | LanePlacement] = list(
        ast.parse(_staging_body(flat, offset)).body
    )
    (branch,) = items
    assert isinstance(branch, ast.If)
    emitted = len(_barriers(branch))

    def run() -> None:
        add_thread_barriers(
            items,
            [],
            rename_groups={},
            axis_sizes={0: 32, 1: 6},
            definitions=ast.parse(_STAGING_DEFINITIONS).body,
            masks=frozenset(),
            loop_variables=frozenset({"tile_offset_2"}),
            loop_body=items,
        )

    if not accepted:
        with pytest.raises(exc.BackendUnsupported, match="inside a branch"):
            run()
        return
    run()
    assert _kinds(items) == ["stmt"], [ast.unparse(s)[:60] for s in items]  # pyrefly: ignore [bad-argument-type]
    assert len(_barriers(branch)) == emitted == 2


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _carry_previous_column(x: torch.Tensor) -> torch.Tensor:
    # Iteration j reads the last column of tile j - 1 (uniform along the
    # column threads), which iteration j - 1 stored per thread.
    m, padded = x.shape
    for tile0 in hl.tile(m):
        for tile1 in hl.tile(1, padded):
            carry = x[tile0, tile1.begin - 1]
            x[tile0, tile1] = x[tile0, tile1] + carry[:, None]
    return x


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _carry_around(x: torch.Tensor) -> torch.Tensor:
    # The first tile's carry has the index -1: the last column.
    m, n = x.shape
    for tile0 in hl.tile(m):
        for tile1 in hl.tile(n):
            carry = x[tile0, tile1.begin - 1]
            x[tile0, tile1] = x[tile0, tile1] + carry[:, None]
    return x


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _carry_around_by_the_end(x: torch.Tensor) -> torch.Tensor:
    m, n = x.shape
    for tile0 in hl.tile(m):
        for tile1 in hl.tile(n):
            carry = x[tile0, tile1.end - tile1.block_size - 1]
            x[tile0, tile1] = x[tile0, tile1] + carry[:, None]
    return x


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _carry_down_the_planes(
    x: torch.Tensor, first: hl.constexpr, end: hl.constexpr, step: hl.constexpr
) -> torch.Tensor:
    for rows, columns in hl.tile([x.size(0), x.size(2)]):
        for plane in hl.grid(first, end, step):
            carry = x[rows, plane, 63]
            x[rows, plane, columns] = x[rows, plane, columns] + carry[:, None]
    return x


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _carry_by_a_step(
    x: torch.Tensor, first: hl.constexpr, end: hl.constexpr, step: int
) -> torch.Tensor:
    # The step is known when the kernel runs, and its sign too.
    for rows, columns in hl.tile([x.size(0), x.size(2)]):
        for plane in hl.grid(first, end, step):
            carry = x[rows, plane, 63]
            x[rows, plane, columns] = x[rows, plane, columns] + carry[:, None]
    return x


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _carry_down_to_a_tile_end(
    x: torch.Tensor, first: hl.constexpr, end: hl.constexpr, step: hl.constexpr
) -> torch.Tensor:
    # The first tile starts at ``end``, below zero, and the planes of its
    # iteration go down past zero too.
    for rows, columns in hl.tile([x.size(0), x.size(2)]):
        for tile in hl.tile(end, -end, block_size=2):
            for plane in hl.grid(first, tile.end, step):
                carry = x[rows, plane, 63]
                x[rows, plane, columns] = x[rows, plane, columns] + carry[:, None]
    return x


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _carry_to_the_next_tile(x: torch.Tensor) -> torch.Tensor:
    # Iteration j reads the first column of tile j (uniform) and stores the
    # columns after it, the first column of tile j + 1 included.
    m, padded = x.shape
    n = padded - 1
    for tile0 in hl.tile(m):
        for tile1 in hl.tile(n):
            carry = x[tile0, tile1.begin]
            x[tile0, tile1.index + 1] = x[tile0, tile1.index + 1] + carry[:, None]
    return x


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _read_then_store_moving_backwards(
    x: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    # Iteration j reads column 2100 - begin_j and stores -1 at column
    # block + 2164 - begin_j, both uniform: the columns move back by a block
    # per iteration, and iteration j + 1 + 64 / block stores the column
    # iteration j read.
    m = x.size(0)
    for tile0 in hl.tile(m):
        for tile1 in hl.tile(2048):
            v = x[tile0.begin, 2100 - tile1.begin]
            out[tile0, tile1] = out[tile0, tile1] * 0.0 + v
            x[tile0.begin, tile1.block_size + 2164 - tile1.begin] = -1.0
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _store_then_read_moving_backwards(
    x: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    # The same accesses with the store first: iteration j's read still meets
    # the store of a later iteration.
    m = x.size(0)
    for tile0 in hl.tile(m):
        for tile1 in hl.tile(2048):
            x[tile0.begin, tile1.block_size + 2164 - tile1.begin] = -1.0
            v = x[tile0.begin, 2100 - tile1.begin]
            out[tile0, tile1] = out[tile0, tile1] * 0.0 + v
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _uniform_read_modify_write_in_a_device_loop(
    x: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    # Each iteration reads one element of x (uniform), spreads it over the
    # tile of out and increments the element.
    m, n = x.shape
    for tile0 in hl.tile(m):
        for tile1 in hl.tile(n):
            v = x[tile0.begin, tile1.begin]
            out[tile0, tile1] = out[tile0, tile1] * 0.0 + v
            x[tile0.begin, tile1.begin] = v + 1.0
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _repeat_first_column_update(x: torch.Tensor) -> torch.Tensor:
    # The outer loop repeats an inner loop whose iteration reads a tile's
    # first column (uniform) and stores the tile per thread: the next
    # repetition reads what the previous one stored.
    m, n = x.shape
    for tile0 in hl.tile(m):
        for _repeat in hl.tile(8):
            for tile1 in hl.tile(n):
                first = x[tile0, tile1.begin]
                x[tile0, tile1] = x[tile0, tile1] + first[:, None]
    return x


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _two_loops_over_one_block_size(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    # Two device loops over one registered block size: the second reads the
    # first column of the next tile (uniform), which the first loop updated
    # per thread.
    m, padded = x.shape
    n = padded - 64
    block = hl.register_block_size(n)
    for tile0 in hl.tile(m):
        for tile1 in hl.tile(n, block_size=block):
            x[tile0, tile1] = x[tile0, tile1] + 1.0
        for tile2 in hl.tile(n, block_size=block):
            first = x[tile0, tile2.begin + tile2.block_size]
            y[tile0, tile2] = first[:, None] + 0.0 * y[tile0, tile2]
    return y


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _two_loops_over_one_block_size_war(
    x: torch.Tensor, y: torch.Tensor
) -> torch.Tensor:
    # The mirror: the first loop reads the next tile's first column
    # (uniform), the second updates every column per thread.
    m, padded = x.shape
    n = padded - 64
    block = hl.register_block_size(n)
    for tile0 in hl.tile(m):
        for tile1 in hl.tile(n, block_size=block):
            first = x[tile0, tile1.begin + tile1.block_size]
            y[tile0, tile1] = first[:, None] + 0.0 * y[tile0, tile1]
        for tile2 in hl.tile(n, block_size=block):
            x[tile0, tile2] = x[tile0, tile2] + 1.0
    return y


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _six_loops_over_one_block_size(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    # Six device loops over one registered block size, each reading the
    # next tile's first column (uniform), which the previous loop updated
    # per thread.
    m, padded = x.shape
    n = padded - 64
    block = hl.register_block_size(n)
    for tile0 in hl.tile(m):
        for tile1 in hl.tile(n, block_size=block):
            x[tile0, tile1] = x[tile0, tile1] + 1.0
        for tile2 in hl.tile(n, block_size=block):
            first = x[tile0, tile2.begin + tile2.block_size]
            x[tile0, tile2] = x[tile0, tile2] + first[:, None]
        for tile3 in hl.tile(n, block_size=block):
            first = x[tile0, tile3.begin + tile3.block_size]
            x[tile0, tile3] = x[tile0, tile3] + first[:, None]
        for tile4 in hl.tile(n, block_size=block):
            first = x[tile0, tile4.begin + tile4.block_size]
            x[tile0, tile4] = x[tile0, tile4] + first[:, None]
        for tile5 in hl.tile(n, block_size=block):
            first = x[tile0, tile5.begin + tile5.block_size]
            x[tile0, tile5] = x[tile0, tile5] + first[:, None]
        for tile6 in hl.tile(n, block_size=block):
            first = x[tile0, tile6.begin + tile6.block_size]
            y[tile0, tile6] = first[:, None] + 0.0 * y[tile0, tile6]
    return y


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _gather_rows_then_zero(
    x: torch.Tensor, rows: torch.Tensor, y: torch.Tensor
) -> torch.Tensor:
    # The gather is along the rows (swapped pairwise within a tile).
    for tile0, tile1 in hl.tile(x.shape):
        y[tile0, tile1] = x[rows[tile0], tile1]
        x[tile0, tile1] = 0.0
    return y


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _update_to_a_data_dependent_end(x: torch.Tensor, end: torch.Tensor) -> torch.Tensor:
    # The loop's end is loaded; ``tile1.end - 1`` is the tile's last column.
    for tile0 in hl.tile(x.size(0)):
        for tile1 in hl.tile(0, end[0]):
            last = x[tile0, tile1.end - 1]
            x[tile0, tile1] = x[tile0, tile1] + last[:, None]
    return x


@helion.kernel(backend="cute", static_shapes=False, autotune_effort="none")
def _update_behind_a_size(
    x: torch.Tensor, skipped: torch.Tensor, end: torch.Tensor
) -> torch.Tensor:
    # The loop starts at no literal, but not below 0.
    for tile0 in hl.tile(x.size(0)):
        for tile1 in hl.tile(skipped.size(0), end[0]):
            last = x[tile0, tile1.end - 1]
            x[tile0, tile1] = x[tile0, tile1] + last[:, None]
    return x


# Rows over two threads and a lane loop of two, columns one per thread.
_DEVICE_LOOP_COLUMNS_CONFIG = {
    "block_sizes": [4, 64],
    "num_threads": [2, 64],
    "cute_vector_widths": [1, 1],
}
# Rows and columns one per thread: no lane loop repeats the device loop.
_DEVICE_LOOP_ROWS_PER_THREAD_CONFIG = {
    "block_sizes": [8, 32],
    "num_threads": [8, 32],
    "cute_vector_widths": [1, 1],
}
# Rows, the repetition loop (no threads), columns one per thread.
_REPEATED_INNER_LOOP_CONFIG = {
    "block_sizes": [4, 1, 64],
    "num_threads": [2, 0, 64],
    "cute_vector_widths": [1, 1, 1],
}
_REPEATED_INNER_LOOP_WIDE_CONFIG = {
    "block_sizes": [4, 1, 128],
    "num_threads": [1, 0, 128],
    "cute_vector_widths": [1, 1, 1],
}
# The registered block size is block 0 (one column per thread), the grid
# tile block 1 (rows over two threads and a lane loop of two).
_SHARED_BLOCK_SIZE_CONFIG = {
    "block_sizes": [64, 4],
    "num_threads": [64, 2],
    "cute_vector_widths": [1, 1],
}
# Rows: four lanes on one thread; columns: one per thread.
_ROW_LANES_ON_ONE_THREAD_CONFIG = {
    "block_sizes": [4, 256],
    "num_threads": [1, 64],
    "cute_vector_widths": [1, 1],
}
# Columns: 256 lanes on one thread; rows: one per thread.
_COLUMN_LANES_ON_ONE_THREAD_CONFIG = {
    "block_sizes": [4, 256],
    "num_threads": [4, 1],
    "cute_vector_widths": [1, 1],
}


def _barrier_positions(body: Sequence[ast.AST]) -> list[int]:
    return [index for index, statement in enumerate(body) if is_barrier(statement)]


def test_carry_from_the_previous_tile_closes_the_device_loop_body() -> None:
    # The read of column begin - 1 and the store of [begin, begin + block)
    # are apart within an iteration, so no barrier separates them; the next
    # iteration's read is this iteration's store, so one closes the body.
    code = _generate(
        _carry_previous_column, (torch.empty((8, 257)),), **_DEVICE_LOOP_COLUMNS_CONFIG
    )
    function = _kernel_function(code)
    (device_loop,) = _loops(function, "tile_offset_1")
    assert len(_barriers(function)) == 1, code
    assert _barrier_positions(device_loop.body) == [len(device_loop.body) - 1], code


@pytest.mark.parametrize("kernel", [_carry_around, _carry_around_by_the_end])
def test_carry_from_the_last_column_is_ahead_of_the_stores(
    kernel: helion.Kernel,
) -> None:
    # A row of one tile stores the column that its carry reads.  Only a loop that
    # starts above 0 (``_carry_previous_column``) has no such tile.
    code = _generate(kernel, (torch.empty((8, 64)),), **_DEVICE_LOOP_COLUMNS_CONFIG)
    (device_loop,) = _loops(_kernel_function(code), "tile_offset_1")
    first, last = _barrier_positions(device_loop.body)
    loads = [
        index
        for index, statement in enumerate(device_loop.body)
        if isinstance(statement, ast.Assign) and _accesses(statement.value, "x")
    ]
    assert loads[0] < first < last == len(device_loop.body) - 1, code


@pytest.mark.parametrize(
    ("kernel", "planes", "again"),
    [
        (_carry_down_the_planes, (1, -1, -1), False),
        (_carry_down_the_planes, (1, -2, -2), True),
        (_carry_by_a_step, (1, -2, -2), True),
        # The planes 1 and -1 of the tile [-4, -2).
        (_carry_down_to_a_tile_end, (1, -4, -2), True),
    ],
)
def test_a_carry_in_a_plane_from_the_end_closes_the_loop_body(
    kernel: helion.Kernel, planes: tuple[int, int, int], again: bool
) -> None:
    """Planes 1 and 0 are two, and planes 1 and -1 are one."""
    code = _generate(
        kernel, (torch.empty((8, 2, 64)), *planes), **_DEVICE_LOOP_COLUMNS_CONFIG
    )
    function = _kernel_function(code)
    device_loops = [
        node
        for node in ast.walk(function)
        if isinstance(node, ast.For)
        and ast.unparse(node.target).startswith("tile_offset")
    ]
    # The loop over the planes has no other one in it.
    (loop,) = (
        node
        for node in device_loops
        if sum(inner in device_loops for inner in ast.walk(node)) == 1
    )
    first, *last = _barrier_positions(loop.body)
    assert first < len(loop.body) - 1, code
    assert last == ([len(loop.body) - 1] if again else []), code


def test_carry_to_the_next_tile_closes_the_device_loop_body() -> None:
    # ``tile.index + 1`` carries no region, but the address mappings decide
    # the pair within an iteration: the read of column ``begin`` and the
    # store of ``begin + 1 + thread`` never meet, so no barrier separates
    # them.  Across iterations the store of the next tile's first column
    # meets the next iteration's read: one barrier closes the body.
    code = _generate(
        _carry_to_the_next_tile, (torch.empty((8, 257)),), **_DEVICE_LOOP_COLUMNS_CONFIG
    )
    function = _kernel_function(code)
    (device_loop,) = _loops(function, "tile_offset_1")
    assert len(_barriers(function)) == 1, code
    assert _barrier_positions(device_loop.body) == [len(device_loop.body) - 1], code


_BACKWARDS_KERNELS = [
    pytest.param(_read_then_store_moving_backwards, id="read_then_store"),
    pytest.param(_store_then_read_moving_backwards, id="store_then_read"),
]


@pytest.mark.parametrize(
    ("kernel", "barriers"),
    [
        pytest.param(_read_then_store_moving_backwards, 1, id="read_then_store"),
        pytest.param(_store_then_read_moving_backwards, 2, id="store_then_read"),
    ],
)
def test_accesses_moving_backwards_close_the_device_loop_body(
    kernel: object, barriers: int
) -> None:
    # The read and the store are apart within an iteration: the pass puts no
    # barrier between them (with the store first, the one between them is the
    # memory-op codegen's own read-after-write barrier).  Advanced by one
    # step the store lies past the read, but its column comes back towards
    # the read's by a block per iteration, so the one-step proof does not
    # extend to the later iterations, one of which stores the column read:
    # a barrier closes the body.
    code = _generate(
        kernel,
        (torch.empty((8, 4096)), torch.empty((8, 4096))),
        **_DEVICE_LOOP_ROWS_PER_THREAD_CONFIG,
    )
    function = _kernel_function(code)
    (device_loop,) = _loops(function, "tile_offset_1")
    assert len(_barriers(function)) == barriers, code
    assert _barrier_positions(device_loop.body)[-1] == len(device_loop.body) - 1, code


def test_uniform_read_modify_write_in_a_repeated_device_loop_rejects_the_config() -> (
    None
):
    # Rows over two threads and a lane loop of two: the grid's lane loop runs
    # the device loop whole once per lane, and the second pass reads the
    # elements the first pass incremented.
    with pytest.raises(
        exc.BackendUnsupported,
        match="a lane-invariant load of x in a loop repeated whole once per lane_0",
    ):
        _generate(
            _uniform_read_modify_write_in_a_device_loop,
            (torch.empty((8, 256)), torch.empty((8, 256))),
            **_DEVICE_LOOP_COLUMNS_CONFIG,
        )


def test_uniform_read_modify_write_in_a_device_loop_keeps_one_barrier() -> None:
    # One row per thread: no lane loop repeats the device loop, and the
    # barrier between the read and the store of the element orders the
    # threads.
    code = _generate(
        _uniform_read_modify_write_in_a_device_loop,
        (torch.empty((8, 256)), torch.empty((8, 256))),
        **_DEVICE_LOOP_ROWS_PER_THREAD_CONFIG,
    )
    assert len(_barriers(_kernel_function(code))) == 1, code


def test_repeated_inner_loop_closes_the_outer_body() -> None:
    # The inner loop's body keeps its one barrier (read, barrier, store); the
    # outer body, whose one statement is the inner loop, is closed by another.
    code = _generate(
        _repeat_first_column_update,
        (torch.empty((8, 64)),),
        **_REPEATED_INNER_LOOP_CONFIG,
    )
    function = _kernel_function(code)
    (outer,) = _loops(function, "tile_offset_1")
    (inner,) = _loops(outer, "tile_offset_2")
    assert len(_barriers(inner)) == 1, code
    assert _barrier_positions(outer.body) == [len(outer.body) - 1], code


@pytest.mark.parametrize(
    "kernel",
    [_two_loops_over_one_block_size, _two_loops_over_one_block_size_war],
    ids=["read_after_write", "write_after_read"],
)
def test_two_loops_over_one_block_size_get_a_barrier_between_them(
    kernel: object,
) -> None:
    # The two loops' tiles begin at unrelated columns at any point of the
    # program, so their recorded regions cannot prove the accesses apart
    # (the begin symbol names the loop instance): a barrier separates them.
    code = _generate(
        kernel,
        (torch.empty((8, 320)), torch.empty((8, 320))),
        **_SHARED_BLOCK_SIZE_CONFIG,
    )
    function = _kernel_function(code)
    (lane_loop,) = _loops(function, "lane_1")
    first, second = _loops(lane_loop, "tile_offset_2")
    start, end = lane_loop.body.index(first), lane_loop.body.index(second)
    assert any(start < p < end for p in _barrier_positions(lane_loop.body)), code


def test_six_loops_over_one_block_size_get_a_barrier_between_each_pair() -> None:
    # Each loop's state names its own begin symbol, by a serial no later
    # state reuses (the previous state is collected before the next loop is
    # emitted, and its address may come back): every pair of consecutive
    # loops is separated by a barrier.
    code = _generate(
        _six_loops_over_one_block_size,
        (torch.empty((8, 320)), torch.empty((8, 320))),
        **_SHARED_BLOCK_SIZE_CONFIG,
    )
    function = _kernel_function(code)
    (lane_loop,) = _loops(function, "lane_1")
    loops = _loops(lane_loop, "tile_offset_")
    assert len(loops) == 6, code
    positions = _barrier_positions(lane_loop.body)
    for first, second in itertools.pairwise(loops):
        start, end = lane_loop.body.index(first), lane_loop.body.index(second)
        assert any(start < p < end for p in positions), code


@pytest.mark.parametrize(
    ("kernel", "config"),
    [
        pytest.param(
            _gather_rows_then_zero, _ROW_LANES_ON_ONE_THREAD_CONFIG, id="rows"
        ),
        pytest.param(
            _gather_then_zero, _COLUMN_LANES_ON_ONE_THREAD_CONFIG, id="columns"
        ),
    ],
)
def test_gathered_store_conflict_on_a_single_thread_axis_rejects_the_config(
    kernel: object, config: dict[str, object]
) -> None:
    # The gathered axis is a lane loop on one thread: lane i + 1 gathers
    # after lane i stored.  No barrier can order lanes of one thread.
    x = torch.empty((8, 256))
    index = torch.zeros(
        8 if kernel is _gather_rows_then_zero else 256, dtype=torch.int64
    )
    with pytest.raises(exc.BackendUnsupported, match="across the lanes"):
        _generate(kernel, (x, index, torch.empty((8, 256))), **config)


@pytest.mark.parametrize(
    ("kernel", "skipped"),
    [(_update_to_a_data_dependent_end, ()), (_update_behind_a_size, (torch.empty(8),))],
)
def test_data_dependent_tile_end_keeps_one_barrier(
    kernel: helion.Kernel, skipped: tuple[torch.Tensor, ...]
) -> None:
    # ``tile.end - 1`` lies in the tile: the read and the per-thread store
    # meet within an iteration (one barrier) but a later iteration's tile
    # lies past this one's (no closing barrier), as for a static end.
    code = _generate(
        kernel,
        (torch.empty((8, 256)), *skipped, torch.tensor([200])),
        **_DEVICE_LOOP_COLUMNS_CONFIG,
    )
    function = _kernel_function(code)
    (device_loop,) = _loops(function, "tile_offset_1")
    positions = _barrier_positions(device_loop.body)
    assert len(_barriers(function)) == 1, code
    assert positions and positions[0] < len(device_loop.body) - 1, code


# -- the address mapping decides ownership (review of fixes10, finding 8) ----


_MAPPED_ROW_DEFINITIONS = (
    "indices_0 = tile_offset_0 + cutlass.Int32(cute.arch.thread_idx()[1])\n"
    "indices_1 = tile_offset_1 + cutlass.Int32(cute.arch.thread_idx()[0])\n"
    "n = 64\n"
)


@pytest.mark.parametrize(
    ("column", "stored", "barrier"),
    [
        pytest.param("indices_1", "indices_1", False, id="identity"),
        pytest.param("indices_1 + 1", "indices_1", True, id="next_column"),
        pytest.param("indices_1 - 1", "indices_1", True, id="previous_column"),
        pytest.param("n - 1 - indices_1", "indices_1", True, id="reversed"),
        pytest.param("(indices_1 + 1) % n", "indices_1", True, id="modular"),
        pytest.param("indices_1 * 2", "indices_1", True, id="scaled"),
        pytest.param("indices_1 // 2", "indices_1", True, id="halved"),
        pytest.param("indices_1 + 1", "indices_1 + 1", False, id="same_offset"),
        pytest.param(
            "cutlass.Int32(indices_1) + 1",
            "operator.add(indices_1, 1)",
            False,
            id="same_offset_spelled_differently",
        ),
    ],
)
def test_thread_mapped_address_rules(column: str, stored: str, barrier: bool) -> None:
    # Rule level: a per-thread load of ``x`` through another mapping of the
    # thread's column beside the thread's store.  Reading the coordinate is
    # not owning the element: the neighbour's column, the reversed one, the
    # modular wrap, a scaled or halved index are other threads' elements and
    # get the barrier.  Only the identity mapping, up to an offset the two
    # accesses share, is the thread's own.
    body = (
        f"w = {_pointer('x', 'indices_0', column)}.load()\n"
        f"{_pointer('x', 'indices_0', stored)}.store(w)\n"
    )
    items: list[ast.AST | LanePlacement] = list(ast.parse(body).body)
    add_thread_barriers(
        items,
        [],
        rename_groups={},
        axis_sizes={0: 64, 1: 2},
        definitions=ast.parse(_MAPPED_ROW_DEFINITIONS).body,
        masks=frozenset(),
    )
    expected = ["stmt", "sync", "stmt"] if barrier else ["stmt", "stmt"]
    assert _kinds(items) == expected, _kinds(items)


def test_transposed_address_is_another_threads_element() -> None:
    # Both terms read a coordinate, yet ``x[indices_1, indices_0]`` beside
    # ``x[indices_0, indices_1]`` names the element of the thread with the
    # swapped coordinates: a barrier separates the pair.
    body = (
        f"w = {_pointer('x', 'indices_1', 'indices_0')}.load()\n"
        f"{_pointer('x', 'indices_0', 'indices_1')}.store(w)\n"
    )
    items: list[ast.AST | LanePlacement] = list(ast.parse(body).body)
    add_thread_barriers(
        items,
        [],
        rename_groups={},
        axis_sizes={0: 8, 1: 8},
        definitions=ast.parse(
            "indices_0 = cutlass.Int32(cute.arch.thread_idx()[1])\n"
            "indices_1 = cutlass.Int32(cute.arch.thread_idx()[0])\n"
        ).body,
        masks=frozenset(),
    )
    assert _kinds(items) == ["stmt", "sync", "stmt"], _kinds(items)


@pytest.mark.parametrize(
    ("column", "rejected"),
    [
        pytest.param("indices_1", False, id="identity"),
        pytest.param("indices_1 + 1", True, id="next_column"),
        pytest.param(
            "tile_offset_1 + 255 - (indices_1 - tile_offset_1)", True, id="reversed"
        ),
        pytest.param("(indices_1 + 1) % 256", True, id="modular"),
    ],
)
def test_mapped_lane_conflict_is_rejected(column: str, rejected: bool) -> None:
    # The lanes of one thread run in loop order while the program runs every
    # lane of the load before any lane's store: a load through another
    # mapping of the lane's column meets the store of another lane (the
    # next column is the next lane's, or the next thread's first), which no
    # barrier orders.  The thread's own column conflicts with nothing.
    scopes = _threaded_column_scopes()
    body = (
        f"w = {_pointer('x', 'indices_0', column)}.load()\n"
        f"{_pointer('x', 'indices_0', 'indices_1')}.store(w)\n"
    )
    column_loop = LanePlacement("lane_1", list(ast.parse(body).body))
    items: list[ast.AST | LanePlacement] = [LanePlacement("lane_0", [column_loop])]

    def run() -> None:
        add_thread_barriers(
            items,
            scopes,
            rename_groups={},
            axis_sizes={0: 64},
            definitions=[statement for scope in scopes for statement in scope.setup],
            masks=frozenset(),
        )

    if rejected:
        with pytest.raises(exc.BackendUnsupported, match="across the lanes"):
            run()
        return
    run()
    assert _kinds(column_loop.items) == ["stmt", "stmt"]  # pyrefly: ignore [bad-argument-type]


# In 32 bits ``at + 15 * lane_1``, which is the fourth thread's after this one.
_WRAPPED = "(at + lane_1 * cutlass.Int32(35) * cutlass.Int32(613566757))"
# Not ``at + 4 * tid``: thread 32 has the offset 0 as thread 0.
_FOLDED = f"(at + tid * cutlass.Int32({2**26}) // cutlass.Int32({2**24}))"


@pytest.mark.parametrize(
    ("indices", "rejected"),
    [
        pytest.param(["at // 35", "at // 7 % 5", "at % 7"], False, id="three"),
        pytest.param(["at % 7", "at // 7 % 5", "at // 35"], False, id="reversed"),
        pytest.param(
            ["at // 315", "at // 63 % 5", "at // 9 % 7", "at % 9"], False, id="four"
        ),
        # The offsets 0 and 28, 5 and 33, or 0 and 35 name one element.
        pytest.param(["at // 35", "at // 7 % 4", "at % 7"], True, id="less"),
        pytest.param(["at // 35", "at // 6 % 5", "at % 7"], True, id="overlapping"),
        pytest.param(["at // 36", "at // 7 % 5", "at % 7"], True, id="more"),
        pytest.param(["at // 2 // 35", "at // 7 % 5", "at % 7"], True, id="other"),
        # ``n`` may be zero or less.
        pytest.param(["at // (7 * n)", "at // 7 % n", "at % 7"], True, id="unknown"),
        *(
            pytest.param(list(_digits(p)), True, id=name)
            for name, p in (("wrapped", _WRAPPED), ("folded", _FOLDED))
        ),
        # The offsets 8 and 35 are both element 8.
        pytest.param(
            [f"{_WRAPS_TO_8} * (at // 35) + 7 * (at // 7 % 5) + at % 7"],
            True,
            id="factor",
        ),
    ],
)
def test_the_indices_of_a_flat_offset_name_one_element(
    indices: list[str], rejected: bool
) -> None:
    # The lanes of a flattened tile over ``[3, 5, 7]`` update ``x`` in place.  Each has
    # an offset ``at`` and an element of its own if all of the indices together
    # determine the offset.
    element = _pointer("x", *indices)
    if rejected:
        with pytest.raises(exc.BackendUnsupported, match="across the lanes"):
            _lanes_of_a_flat_tile(element, element)
        return
    assert _lanes_of_a_flat_tile(element, element) == ["stmt", "stmt"]


def _lanes_of_a_flat_tile(
    load: str, store: str, offset: str = "", blocks: int | None = None
) -> list[str]:
    """The body of four lanes of 64 threads that load and store at ``at``, one after the
    other."""
    lanes = LanePlacement(
        "lane_1", list(ast.parse(f"w = {load}.load()\n{store}.store(w)\n").body)
    )
    setup = (
        "tid = cutlass.Int32(cute.arch.thread_idx()[0])\n"
        f"at = {offset}tid * 4 + cutlass.Int32(lane_1)\n"
    )
    scope = LaneScope(
        "lane_1",
        frozenset({"lane_1", "at"}),
        frozenset(),
        (),
        frozenset({"lane_1"}),
        tuple(ast.parse(setup).body),
        "lane_1 == 0",
        counts={"lane_1": 4},
    )
    add_thread_barriers(
        [lanes],
        [scope],
        rename_groups={},
        axis_sizes={0: 64},
        definitions=list(scope.setup),
        masks=frozenset(),
        grid=blocks and {0: blocks},
    )
    return _kinds(lanes.items)  # pyrefly: ignore [bad-argument-type]


@pytest.mark.parametrize(
    ("widened", "rejected"),
    [
        ("(cutlass.Int64(cutlass.Uint32(at - 4)) + 4)", True),
        # The other operand is unsigned, so ``at - 4`` becomes it too.
        ("((at - 4) + cutlass.Uint64(4))", True),
        ("(((at - 4) + cutlass.Uint64(4)) * 2 // 2)", True),
        ("(cutlass.Int64(cutlass.Int32(at - 4)) + 4)", False),
        ("cutlass.Uint32((at - 4) + 4)", False),
        ("cutlass.Uint32(at)", False),
    ],
)
def test_an_offset_that_is_widened_without_its_sign_is_another_one(
    widened: str, rejected: bool
) -> None:
    """``at - 4`` is ``2**32 - 1`` as an unsigned number for ``at = 3``: the remainder is
    0 then, and lane 3 loads what lane 0 has stored.  A signed one keeps its value."""
    load = _pointer("x", *_digits("at")[:2], f"{widened} % 7")
    store = _pointer("x", *_digits("at"))
    if rejected:
        with pytest.raises(exc.BackendUnsupported, match="across the lanes"):
            _lanes_of_a_flat_tile(load, store)
        return
    assert _lanes_of_a_flat_tile(load, store) == ["stmt", "stmt"]


@pytest.mark.parametrize(
    "indices",
    [_digits("at"), ("35 * (at // 35) + 7 * (at // 7 % 5) + at % 7",)],
    ids=["three", "flat"],
)
def test_the_lanes_of_a_later_block_have_elements_of_their_own(
    indices: tuple[str, ...],
) -> None:
    element = _pointer("x", *indices)
    for block in (
        "cutlass.Int32(cute.arch.block_idx()[0]) * 256 + ",
        "cutlass.Int64(cute.arch.block_idx()[0]) * 2097152 + ",
    ):
        assert _lanes_of_a_flat_tile(element, element, block, 2) == ["stmt", "stmt"]
        with pytest.raises(exc.BackendUnsupported, match="across the lanes"):
            _lanes_of_a_flat_tile(element, element, block)


_EIGHT_BITS = "cutlass.Int32(cutlass.Uint8(32 * row))"
_FOLDED_ROW = f"((row * cutlass.Int32({2**29})) // cutlass.Int32({2**27}))"
_WRAPPED_ROW = "_cute_python_mod(row + cutlass.Int32(2147483640), 17)"


@pytest.mark.parametrize(
    ("stored", "loaded", "guard"),
    [
        # Rows 0 and 8 are 0 in eight bits, and in 32 bits behind the product.
        pytest.param(_EIGHT_BITS, _EIGHT_BITS, "", id="eight bits"),
        pytest.param(_FOLDED_ROW, _FOLDED_ROW, "", id="product"),
        # The sum of row 8 wraps: rows 7 and 8 have the remainder 8.
        pytest.param(_WRAPPED_ROW, _WRAPPED_ROW, "", id="remainder"),
        # Row 8 passes the guard too: it has at ``k = 0`` what row 0 has at ``k = 4``.
        pytest.param("row + 2 * k", "row + 2 * k", f"{_EIGHT_BITS} < 64", id="guard"),
        # Block 4: the product is 0, and row 0 loads what row 4 stores.
        pytest.param(
            "row",
            f"row + block - (block * cutlass.Int32({2**30})) // cutlass.Int32({2**30})",
            "",
            id="block",
        ),
        # Row 0 loads what row 1 stores: ``2**32 % 17`` is 1.
        pytest.param(
            "row % 17", "((row - 4) + cutlass.Uint64(4)) * 2 // 2 % 17", "", id="sign"
        ),
    ],
)
def test_the_digits_of_a_thread_do_not_complete_an_inexact_proof(
    stored: str, loaded: str, guard: str
) -> None:
    """The threads along one axis have the digits, and those along the other one a row
    that the older steps of the proof take for their own.  Neither proves both."""
    body = ""
    for row, access in ((stored, "{}.store(w)"), (loaded, "v = {}.load()")):
        body += "for k in range(5):\n"
        body += f"    if {guard or 'True'}:\n"
        body += (
            f"        {access.format(_pointer('x', 'block', row, *_digits('tid')))}\n"
        )
    items = _root_items(
        body,
        _IN_A_BLOCK + "row = cutlass.Int32(cute.arch.thread_idx()[1])\n",
        {0: 64, 1: 16},
        grid={0: 5},
    )
    assert items == ["stmt", "sync", "stmt"]


_OTHER_ROW = "cutlass.Int32(cutlass.Uint8(block + 256))"
_SUMMED_LOADS = "{own}.store(w)\nv = {own}.load() + {other}.load()\n"
_SEPARATE_LOADS = "{own}.store(w)\nv = {own}.load()\nu = {other}.load()\n"
_GUARDED = (
    "if {guard}:\n    {own}.store(w)\nif {guard}:\n    v = {own}.load()\n"
    "u = {other}.load()\n"
)


@pytest.mark.parametrize(
    ("own", "other", "body", "kinds"),
    [
        pytest.param(
            ("cutlass.Int32(cutlass.Uint8(block))", *_digits("tid")),
            (_OTHER_ROW, *_digits("(tid + 1)")),
            _SUMMED_LOADS,
            ["stmt", "sync", "stmt"],
            id="eight bits",
        ),
        pytest.param(
            ("block", *_digits("tid")),
            (_OTHER_ROW, *_digits("(tid + 1)")),
            _SUMMED_LOADS,
            ["stmt", "sync", "stmt"],
            id="one statement",
        ),
        # A remainder of the thread is no plain sum, whose digits would name it.
        pytest.param(
            ("block", *_digits("(tid % 64)")),
            (_OTHER_ROW, *_digits("((tid + 1) % 64)")),
            _SEPARATE_LOADS,
            ["stmt", "sync", "stmt", "stmt"],
            id="remainder",
        ),
        # The guard keeps the quotient whole, and it is no digit then.
        pytest.param(
            ("block", *_digits("tid")),
            (_OTHER_ROW, *_digits("((tid + 1) % 64)")),
            _GUARDED.replace("{guard}", "cutlass.Int32(cutlass.Uint8(tid // 7)) < 10"),
            ["stmt", "sync", "stmt", "stmt"],
            id="guard on a quotient",
        ),
        # So does this one with ``base``, and the remainder names no thread then.
        pytest.param(
            ("block", "(base + k) % 520"),
            (_OTHER_ROW, "(base + k + 8) % 520"),
            "for k in range(8):\n    if {guard}:\n        {own}.store(w)\n"
            "for k in range(8):\n    if {guard}:\n        v = {own}.load()\n"
            "for k in range(8):\n    u = {other}.load()\n".replace(
                "{guard}", "cutlass.Int32(cutlass.Uint8(base)) < 600"
            ),
            ["stmt", "sync", "stmt", "stmt"],
            id="guard on the index",
        ),
        # The store has two bounds for ``tid % 2``, the load one, and the proof none.  In
        # block 2, thread 31 loads the element 64 of thread 32.
        pytest.param(
            ("block", "block * tid + tid % 2"),
            (_OTHER_ROW, "block * ((tid + 1) % 64) + (tid + 1) % 2"),
            "if {guard} and cutlass.Int32(cutlass.Uint8(tid % 2)) < 10:\n"
            "    {own}.store(w)\n"
            "if {guard}:\n    v = {own}.load()\n"
            "u = {other}.load()\n".replace("{guard}", "tid % 2 < block"),
            ["stmt", "sync", "stmt", "stmt"],
            id="two guards",
        ),
    ],
)
def test_the_digits_of_a_thread_do_not_hide_another_load(
    own: tuple[str, ...], other: tuple[str, ...], body: str, kinds: list[str]
) -> None:
    """The steps without digits take ``block + 256`` for another row.  In eight bits it is
    the same one: thread 31 loads what thread 32 stores.  The barrier of the thread's own
    element comes before that load too."""
    body = body.format(own=_pointer("x", *own), other=_pointer("x", *other))
    for grid in (None, {0: 5}):
        definitions = _IN_A_BLOCK + "base = 8 * tid\n"
        assert _root_items(body, definitions, {0: 64}, grid=grid) == kinds


def test_a_guard_by_the_block_does_not_hide_another_load() -> None:
    """The store has an odd column and the first load an even one.  With the bound
    ``block`` the proof sees equal parities of the threads only, and keeps the barrier.
    The second load needs it: in block 128, thread 31 loads the element 65 of thread 32."""
    even = "2 * block * (tid % 2)"
    guard = "cutlass.Int32(cutlass.Uint8(2 * tid + 1)) < block"
    stored = _pointer("x", "block", f"{even} + 2 * tid + 1")
    body = (
        f"if {guard}:\n    {stored}.store(w)\n"
        f"if {guard}:\n    v = {_pointer('x', 'block', even)}.load()\n"
        f"u = {_pointer('x', _OTHER_ROW, '65')}.load()\n"
    )
    for grid in (None, {0: 129}):
        items = _root_items(body, _IN_A_BLOCK, {0: 64}, grid=grid)
        assert items == ["stmt", "sync", "stmt", "stmt"]


@pytest.mark.parametrize(
    ("row", "rows"), [("block * 16 + row", 16), ("rows[block]", 1), ("half", 1)]
)
def test_the_digits_of_a_thread_beside_a_row_that_they_do_not_need(
    row: str, rows: int
) -> None:
    """Only the launch knows how many blocks there are, or the row that a block loads, and
    the proof nothing of ``half`` but that both accesses have it."""
    element = _pointer("x", row, *_digits("tid"))
    items = _root_items(
        f"{element}.store(w)\nv = {element}.load()\n",
        _IN_A_BLOCK
        + "row = cutlass.Int32(cute.arch.thread_idx()[1])\nhalf = tid & 1\n",
        {0: 64, 1: rows},
    )
    assert items == ["stmt", "stmt"]


def test_a_digit_of_one_offset_beside_that_of_another() -> None:
    p, q, n = sympy.symbols("p q n")
    floor, modulo = _FLOOR_DIVIDE, _MODULO
    whole = floor(p, sympy.Integer(35)), floor(q, sympy.Integer(35))

    def digit(value: sympy.Expr, divisor: object, modulus: object) -> sympy.Expr:
        return modulo(floor(value, sympy.sympify(divisor)), sympy.sympify(modulus))

    assert _is_digit_of(digit(p, 7, 5), digit(q, 7, 5), *whole)
    # ``p // 7 % 5 == q // 5 % 7`` says nothing of ``p // 7 == q // 5``.
    assert not _is_digit_of(digit(p, 7, 5), digit(q, 5, 7), *whole)
    assert not _is_digit_of(digit(p, 7, 5), digit(p, 7, 5), *whole)
    assert not _is_digit_of(digit(p, -7, -5), digit(q, -7, -5), *whole)
    symbolic = floor(p, 7 * n), floor(q, 7 * n)
    assert not _is_digit_of(digit(p, 7, n), digit(q, 7, n), *symbolic)


@pytest.mark.parametrize(
    "probe",
    [
        pytest.param(
            "sA_mma[(((mma_copy_tidx + 1) % cute.size(sA_mma.shape[0][0]), 0), 0, 0)]"
            " = cutlass.Float16(1.0)",
            id="store",
        ),
        pytest.param(
            "probe = sA_mma[(((mma_copy_tidx + 1) % cute.size(sA_mma.shape[0][0]), 0), 0, 0)]",
            id="load",
        ),
    ],
)
def test_staging_access_of_another_threads_element_is_rejected(probe: str) -> None:
    # After the copy loop, a per-thread store to (or load of) the element
    # of the thread flattened one further, through the modular wrap: the
    # coordinate is read, the element is another thread's, and the pair
    # sits in a branch where no barrier can order it.
    items: list[ast.AST | LanePlacement] = list(
        ast.parse(_staging_body("mma_copy_tidx")).body
    )
    (branch,) = items
    assert isinstance(branch, ast.If)
    fence = next(
        index for index, statement in enumerate(branch.orelse) if is_barrier(statement)
    )
    branch.orelse.insert(fence, ast.parse(probe).body[0])
    with pytest.raises(exc.BackendUnsupported, match="inside a branch"):
        add_thread_barriers(
            items,
            [],
            rename_groups={},
            axis_sizes={0: 32, 1: 8},
            definitions=ast.parse(_STAGING_DEFINITIONS).body,
            masks=frozenset(),
            loop_variables=frozenset({"tile_offset_2"}),
            loop_body=items,
        )


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _read_next_then_store(
    x: torch.Tensor, v: torch.Tensor, y: torch.Tensor
) -> torch.Tensor:
    # The neighbour's element beside the thread's own store.
    n = x.size(0)
    for tile in hl.tile(n):
        y[tile] = hl.load(x, [tile.index + 1], extra_mask=tile.index < n - 1)
        x[tile] = v[tile]
    return y


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _read_reversed_then_store(
    x: torch.Tensor, v: torch.Tensor, y: torch.Tensor
) -> torch.Tensor:
    # A permutation of the elements: the tile read back to front.
    n = x.size(0)
    for tile in hl.tile(n):
        y[tile] = x[n - 1 - tile.index]
        x[tile] = v[tile]
    return y


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _read_wrapped_then_store(
    x: torch.Tensor, v: torch.Tensor, y: torch.Tensor
) -> torch.Tensor:
    # The modular wrap: the next element, the first after the last.
    n = x.size(0)
    for tile in hl.tile(n):
        y[tile] = x[(tile.index + 1) % n]
        x[tile] = v[tile]
    return y


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _read_next_column_then_store(
    x: torch.Tensor, v: torch.Tensor, y: torch.Tensor
) -> torch.Tensor:
    # The stencil neighbour ``x[t0, t1.index + 1]`` beside ``x[t0, t1]``.
    m, n = x.shape
    for tile0, tile1 in hl.tile([m, n]):
        y[tile0, tile1] = hl.load(
            x, [tile0, tile1.index + 1], extra_mask=(tile1.index < n - 1)[None, :]
        )
        x[tile0, tile1] = v[tile0, tile1]
    return y


_MAPPED_KERNELS = [
    pytest.param(_read_next_then_store, id="next"),
    pytest.param(_read_reversed_then_store, id="reversed"),
    pytest.param(_read_wrapped_then_store, id="wrapped"),
]
# One element per thread: the mapped read is another thread's element.
_ONE_ELEMENT_PER_THREAD_CONFIG = {
    "block_sizes": [256],
    "num_threads": [256],
    "cute_vector_widths": [1],
}
# Eight consecutive elements per thread, a rolled lane loop.
_EIGHT_LANES_PER_THREAD_CONFIG = {
    "block_sizes": [256],
    "num_threads": [32],
    "cute_vector_widths": [1],
}
# Rows over two threads and a lane loop of two, one column per thread.
_ONE_COLUMN_PER_THREAD_CONFIG = {
    "block_sizes": [4, 64],
    "num_threads": [2, 64],
    "cute_vector_widths": [1, 1],
}
# Two columns per thread.
_TWO_COLUMNS_PER_THREAD_CONFIG = {
    "block_sizes": [4, 64],
    "num_threads": [2, 32],
    "cute_vector_widths": [1, 1],
}


def _mapped_args() -> tuple[torch.Tensor, ...]:
    return tuple(torch.empty(256) for _ in range(3))


@pytest.mark.parametrize("kernel", _MAPPED_KERNELS)
def test_mapped_read_beside_the_store_gets_a_barrier(kernel: object) -> None:
    # One element per thread: the read of another thread's element and the
    # store of the thread's own are ordered by one barrier between them.
    code = _generate(kernel, _mapped_args(), **_ONE_ELEMENT_PER_THREAD_CONFIG)
    function = _kernel_function(code)
    positions = _barrier_positions(function.body)
    load = _index_of(function.body, "x.iterator")
    store = _index_of(function.body, "x.iterator", after=load)
    assert len(positions) == 1 and load < positions[0] < store, code


@pytest.mark.parametrize("kernel", _MAPPED_KERNELS)
def test_mapped_read_in_a_lane_loop_rejects_the_config(kernel: object) -> None:
    # Eight lanes per thread: lane 7's read of the next element is the next
    # thread's first, which that thread stored in its lane 0 (the reversed
    # and wrapped reads meet other lanes likewise).  No barrier orders the
    # lanes of one thread as the program does.
    with pytest.raises(exc.BackendUnsupported, match="across the lanes"):
        _generate(kernel, _mapped_args(), **_EIGHT_LANES_PER_THREAD_CONFIG)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _store_through_rows_in_a_loop(
    x: torch.Tensor, rows: torch.Tensor, v: torch.Tensor
) -> None:
    # Where the rows are equal, the last iteration to reach a column stores it.
    for b in hl.tile(x.size(0) // 8):
        for i in hl.tile(0, 8, block_size=1):
            row = 8 * b.index[:, None] + rows[:][None, :]
            column = 32 * i.index[:, None] + hl.arange(1024)[None, :]
            x[row, column] = v[i, :].expand(b, 1024)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _store_at_an_offset_that_the_loop_carries(x: torch.Tensor, v: torch.Tensor) -> None:
    # The last iteration to reach a column stores it.
    for b, c in hl.tile([x.size(0), 1024], block_size=[1, 1024]):
        offset = hl.zeros([b, c], dtype=torch.int32)
        for i in hl.grid(8):
            x[b.index[:, None], offset + c.index[None, :]] = v[i].expand(b, c)
            offset = offset + 32


def test_a_store_at_a_carried_offset_ends_its_iteration_with_a_barrier() -> None:
    args = (torch.empty(16, 2048), torch.empty(8))
    code = _generate(_store_at_an_offset_that_the_loop_carries, args)
    (loop,) = _loops(_kernel_function(code), "tile_offset_2")
    assert _barrier_positions(loop.body) == [len(loop.body) - 1], code


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _store_beside_a_gather_near_the_int32_end(
    x: torch.Tensor,
    p: torch.Tensor,
    v: torch.Tensor,
    one: torch.Tensor,
    out: torch.Tensor,
    begin: int,
    end: int,
) -> None:
    # Each tile of ``t`` stores once to ``x``.  The gather gives the loop a wider
    # counter; each thread stores to an element of its own beside it.
    for row in hl.grid(2):
        for t in hl.tile(begin, end):
            for c in hl.tile(64):
                x[row, p[t.begin - begin, c]] = v[t.end - begin - 1, c]
            q = t.index - t.begin
            out[row, q] = torch.gather(one[:], 0, (q * 0).to(torch.int64))


def test_a_store_in_a_loop_with_a_wider_counter_is_ordered() -> None:
    begin = 2**31 - 9
    args = (
        torch.empty(2, 64),
        torch.empty(8, 64, dtype=torch.int32),
        torch.empty(8, 64),
        torch.empty(1, dtype=torch.int32),
        torch.empty(2, 8, dtype=torch.int32),
        begin,
        begin + 8,
    )
    code = _generate(
        _store_beside_a_gather_near_the_int32_end, args, block_sizes=[2, 64]
    )
    (loop,) = _loops(_kernel_function(code), "gather_counter")
    # Of this loop, not of the loop over the columns.
    assert any(map(is_barrier, loop.body)), code


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _store_at_an_offset_that_a_while_loop_carries(
    x: torch.Tensor, v: torch.Tensor, n: torch.Tensor
) -> None:
    # From the second pass of the ``while`` loop on, two iterations of ``i`` meet.
    for b, c in hl.tile([x.size(0), 64], block_size=[1, 64]):
        step = n[b.begin] * 0
        while step < n[b.begin]:
            for i in hl.grid(2):
                column = c.index + 32 * step * i
                x[b.index[:, None], column[None, :]] = v[i, c][None, :]
            step = step + 1


def test_a_store_at_an_offset_of_a_while_loop_rejects_the_config() -> None:
    # Before the loop the offset is zero.  No barrier can go into the ``while`` loop,
    # which some threads may leave earlier.
    args = (
        torch.empty(16, 128),
        torch.empty(2, 64),
        torch.empty(16, dtype=torch.int32),
    )
    with pytest.raises(exc.BackendUnsupported, match="inside a branch"):
        _generate(_store_at_an_offset_that_a_while_loop_carries, args)


def test_a_store_through_loaded_rows_ends_its_iteration_with_a_barrier() -> None:
    args = (
        torch.empty(16, 2048),
        torch.empty(1024, dtype=torch.int32),
        torch.empty(8, 1024),
    )
    code = _generate(
        _store_through_rows_in_a_loop, args, block_sizes=[1], num_threads=[1, 1024]
    )
    (loop,) = _loops(_kernel_function(code), "tile_offset_1")
    assert _barrier_positions(loop.body) == [len(loop.body) - 1], code
    # The second element of a thread runs all iterations after the first one's.
    with pytest.raises(exc.BackendUnsupported, match="lanes' passes interleave"):
        _generate(
            _store_through_rows_in_a_loop, args, block_sizes=[1], num_threads=[1, 32]
        )


def test_next_column_read_beside_the_store_gets_a_barrier() -> None:
    # The stencil neighbour along the column threads: one barrier between
    # the read and the store, none for the row lanes (the rows are each
    # thread's own in both accesses).
    args = tuple(torch.empty((8, 64)) for _ in range(3))
    code = _generate(
        _read_next_column_then_store, args, **_ONE_COLUMN_PER_THREAD_CONFIG
    )
    function = _kernel_function(code)
    (row_loop,) = _loops(function, "lane_0")
    positions = _barrier_positions(row_loop.body)
    load = _index_of(row_loop.body, "x.iterator")
    store = _index_of(row_loop.body, "x.iterator", after=load)
    assert len(_barriers(function)) == 1, code
    assert len(positions) == 1 and load < positions[0] < store, code
    with pytest.raises(exc.BackendUnsupported, match="across the lanes"):
        _generate(_read_next_column_then_store, args, **_TWO_COLUMNS_PER_THREAD_CONFIG)


@pytest.mark.parametrize(
    ("body", "step", "expected"),
    [
        pytest.param(
            f"v = {_pointer('x', 'indices_0', 'indices_1')}.load()\n"
            f"{_pointer('x', 'indices_0', 'indices_1')}.store(v)\n",
            64,
            ["stmt", "stmt"],
            id="own_columns",
        ),
        pytest.param(
            f"v = {_pointer('x', 'indices_0', 'indices_1')}.load()\n"
            f"{_pointer('x', 'indices_0', 'indices_1')}.store(v)\n",
            32,
            ["stmt", "stmt", "sync"],
            id="narrow_step",
        ),
        pytest.param(
            f"v = {_pointer('x', 'indices_0', 'tile_offset_1')}.load()\n"
            f"{_pointer('x', 'indices_0', 'indices_1')}.store(v)\n",
            64,
            ["stmt", "sync", "stmt"],
            id="first_column_read",
        ),
        # A store alone, its rows one per thread: no fold.
        pytest.param(
            f"{_pointer('x', 'indices_0', 'indices_1')}.store(v)\n",
            64,
            ["stmt"],
            id="store_alone",
        ),
        # A store alone into a flattened index: row r's iteration j + 1
        # and row r + 1's iteration j store one element, from two threads.
        pytest.param(
            f"{_pointer('x', 'indices_0 * 64 + indices_1')}.store(v)\n",
            64,
            ["stmt", "sync"],
            id="folding_store",
        ),
        # A flattened store whose column a tile mask bounds below the row
        # stride: the padded columns are never stored, so no fold.
        pytest.param(
            "mask_1 = cutlass.Int32(cute.arch.thread_idx()[0]) < 64 and indices_1 < 250\n"
            "if mask_1:\n"
            f"    {_pointer('x', 'indices_0 * 250 + indices_1')}.store(v)\n",
            64,
            ["stmt", "stmt"],
            id="masked_flattened_store",
        ),
        # The mask bounding the column past the row stride: row r's columns
        # 250 to 255 are row r + 1's first six.
        pytest.param(
            "mask_1 = cutlass.Int32(cute.arch.thread_idx()[0]) < 64 and indices_1 < 256\n"
            "if mask_1:\n"
            f"    {_pointer('x', 'indices_0 * 250 + indices_1')}.store(v)\n",
            64,
            ["stmt", "stmt", "sync"],
            id="masked_flattened_store_past_the_stride",
        ),
        # Without the mask the padded columns count.
        pytest.param(
            f"{_pointer('x', 'indices_0 * 250 + indices_1')}.store(v)\n",
            64,
            ["stmt", "sync"],
            id="unmasked_flattened_store",
        ),
    ],
)
def test_device_loop_header_models_the_iterations(
    body: str, step: int, expected: list[str]
) -> None:
    # Without recorded regions the loop's header decides the cross-iteration
    # pairs: stepping the columns by 64, one per thread, iteration j + 1's
    # thread t touches column 64 (j + 1) + t, never iteration j's
    # thread t' column 64 j + t', so per-thread accesses need no closing
    # barrier and neither does the uniform read of the tile's first column
    # (iteration j never stores column 64 (j + 1)).  Stepping by 32 with 64
    # threads, iteration j + 1's thread 0 and iteration j's thread 32 share
    # a column, and the body is closed.  A statement's stores alone meet
    # across the iterations when the thread-to-element map folds (the
    # row and the iteration summed into one index); the tile mask guarding
    # the store bounds the column it names, so the fold is judged over the
    # columns the program stores, not the tile's padding.
    definitions = ast.parse(
        _ROW_DEFINITIONS
        + "indices_1 = tile_offset_1 + cutlass.Int32(cute.arch.thread_idx()[0])\n"
    ).body
    (header,) = ast.parse(
        "for tile_offset_1 in range(cutlass.Int32(0), cutlass.Int32(1024),"
        f" cutlass.Int32({step})):\n    pass\n"
    ).body
    assert isinstance(header, ast.For)
    items: list[ast.AST | LanePlacement] = list(ast.parse(body).body)
    add_thread_barriers(
        items,
        [],
        rename_groups={},
        axis_sizes={0: 64, 1: 2},
        definitions=definitions,
        masks=frozenset(),
        loop_variables=frozenset({"tile_offset_1"}),
        loop_body=items,
        loop_headers=[header],
    )
    assert _kinds(items) == expected, _kinds(items)


def _column_loop_storing_rows(masked: bool) -> str:
    """An inner device loop over the columns storing ``x[K * row + column]``, under the column tile's mask when ``masked``."""
    store = f"{_pointer('x', 'indices_0 * K + indices_2')}.store(v)\n"
    if masked:
        store = (
            "mask_2 = cutlass.Int32(cute.arch.thread_idx()[0]) < 64 and indices_2 < K\n"
            f"if mask_2:\n    {store}"
        )
    return (
        "for tile_offset_2 in range(cutlass.Int32(0), cutlass.Int32(cutlass.Int32(K)),"
        " cutlass.Int32(64)):\n"
        "    indices_2 = tile_offset_2 + cutlass.Int32(cute.arch.thread_idx()[0])\n"
        + textwrap.indent(store, "    ")
    )


@pytest.mark.parametrize(
    ("masked", "expected"),
    [(True, ["stmt"]), (False, ["stmt", "sync"])],
    ids=["masked", "unmasked"],
)
def test_inner_loops_mask_bounds_its_store_across_the_outer_iterations(
    masked: bool, expected: list[str]
) -> None:
    # Two threads step the rows through the outer loop; an inner device loop
    # (one statement of the outer body) stores each row through the
    # flattened ``K * row + column`` with ``K`` a kernel argument.  The
    # column tile's mask inside the inner loop, around its only store,
    # bounds the column below ``K`` for the loop as a whole, so thread
    # t's iteration j + 1 and thread t''s iteration j store different
    # rows' elements and the outer body needs no closing barrier.
    # Unmasked, the padded columns of one row may be the next row's first.
    (header,) = ast.parse(
        "for tile_offset_1 in range(cutlass.Int32(0), cutlass.Int32(1024),"
        " cutlass.Int32(2)):\n    pass\n"
    ).body
    assert isinstance(header, ast.For)
    items: list[ast.AST | LanePlacement] = list(
        ast.parse(_column_loop_storing_rows(masked)).body
    )
    add_thread_barriers(
        items,
        [],
        rename_groups={},
        axis_sizes={0: 64, 1: 2},
        definitions=ast.parse(
            "indices_0 = tile_offset_1 + cutlass.Int32(cute.arch.thread_idx()[1])\n"
        ).body,
        masks=frozenset(),
        loop_variables=frozenset({"tile_offset_1"}),
        loop_body=items,
        loop_headers=[header],
    )
    assert _kinds(items) == expected, _kinds(items)


def _loop_header(text: str) -> ast.For:
    """``text``, a ``for`` statement's header, as a loop over ``pass``."""
    (header,) = ast.parse(f"{text}:\n    pass\n").body
    assert isinstance(header, ast.For)
    return header


def _rolled_lanes(
    body: str,
    *definitions: str,
    chunk_shifts: dict[sympy.Symbol, sympy.Expr | None] | None = None,
    chunks: int = 4,
    start: str | None = None,
) -> list[ast.AST | LanePlacement]:
    """``body`` as one element of a looped reduction's consume sweep: 1024
    columns a chunk, 64 threads, 16 lanes a thread (``rindex_1``).  The lane
    loop is a per-thread loop around the body, one of the device loop's;
    ``chunk_shifts`` makes the device loop's iterations ``chunks`` chunks,
    from 0 or from ``start``, a uniform value (a cluster split's slice)."""
    offset = "" if start is None else f"{start} + "
    headers = [
        _loop_header(
            f"for roffset_1 in range(cutlass.Int32({start or 0}),"
            f" cutlass.Int32({offset}{chunks * 1024}), cutlass.Int32(1024))"
        ),
        _loop_header("for reduction_lane_1 in range(16)"),
    ]
    items: list[ast.AST | LanePlacement] = list(ast.parse(body).body)
    add_thread_barriers(
        items,
        [],
        rename_groups={},
        axis_sizes={0: 64},
        definitions=ast.parse(
            "rindex_1 = roffset_1 + cutlass.Int32(cute.arch.thread_idx()[0])"
            " + cutlass.Int32(reduction_lane_1) * 64\n" + "".join(definitions)
        ).body,
        masks=frozenset(),
        loop_variables=frozenset({"roffset_1", "reduction_lane_1"}),
        loop_body=items,
        loop_headers=headers,
        lane_variables=frozenset({"reduction_lane_1"}),
        chunk_shifts=chunk_shifts,
    )
    return items


def test_rolled_lanes_reject_a_pair_meeting_in_two_lanes() -> None:
    # A lane's own element is never another lane's: the load and the store
    # need nothing.  A gathered load beside the store may read an element an
    # earlier lane of the same thread stored, which the program reads before
    # any store; no barrier orders a thread's own lanes.
    store = f"{_pointer('out', 'rindex_1')}.store(v + 1.0)\n"
    own = _rolled_lanes(f"v = {_pointer('out', 'rindex_1')}.load()\n" + store)
    assert _kinds(own) == ["stmt", "stmt"], _kinds(own)
    gather = (
        f"column = {_pointer('idx', 'rindex_1')}.load()\n"
        f"v = {_pointer('out', 'cutlass.Int32(column)')}.load()\n"
    )
    with pytest.raises(exc.BackendUnsupported, match="two lanes"):
        _rolled_lanes(gather + store)


def test_rolled_lanes_take_a_value_loaded_per_lane_as_the_lanes_own() -> None:
    # ``shift`` is loaded around the body at an address only the lane
    # variable names, which every thread loads alike: one value within a
    # lane, but another lane's may differ, so ``rindex_1 + shift`` of two
    # lanes may be one element and the read-modify-write meets itself
    # across them.  So may two stores through two such values: with
    # ``shift_a`` of lane 1 equal to ``shift_b`` of lane 0, lane 1's first
    # store overwrites lane 0's second, where the program's second store
    # comes last.
    address = "rindex_1 + cutlass.Int32(shift)"
    body = (
        f"v = {_pointer('out', address)}.load()\n"
        f"{_pointer('out', address)}.store(v + 1.0)\n"
    )
    with pytest.raises(exc.BackendUnsupported, match="two lanes"):
        _rolled_lanes(
            body, f"shift = {_pointer('shifts', 'reduction_lane_1')}.load()\n"
        )
    # Loaded at an address no lane variable names, ``shift`` is one value in
    # every lane, and the read-modify-write is the lane's own element.
    items = _rolled_lanes(body, f"shift = {_pointer('shifts', '0')}.load()\n")
    assert _kinds(items) == ["stmt", "stmt"], _kinds(items)
    stores = (
        f"{_pointer('out', 'cutlass.Int32(shift_a)')}.store(1.0)\n"
        f"{_pointer('out', 'cutlass.Int32(shift_b)')}.store(2.0)\n"
    )
    with pytest.raises(exc.BackendUnsupported, match="two lanes"):
        _rolled_lanes(
            stores,
            f"shift_a = {_pointer('shifts_a', 'reduction_lane_1')}.load()\n",
            f"shift_b = {_pointer('shifts_b', 'reduction_lane_1')}.load()\n",
        )


def test_rolled_lanes_keep_the_barrier_closing_the_body_across_chunks() -> None:
    # Thread t's second store writes the element thread t + 1's first store
    # writes, within a lane and, as neither address names the lane, from one
    # lane to the next: a barrier between the stores and one closing the
    # body.  The chunk rule, which only rejects, must leave both: the
    # barrier pass pairs the body's iterations by every loop variable, the
    # lanes' included, not only by the chunks the rule checks.
    tid = "cutlass.Int32(cute.arch.thread_idx()[0])"
    body = (
        f"{_pointer('out', f'roffset_1 + {tid}')}.store(1.0)\n"
        f"{_pointer('out', f'roffset_1 + ({tid} + 1) % 64')}.store(2.0)\n"
    )
    for chunk_shifts in (None, {}):
        items = _rolled_lanes(body, chunk_shifts=chunk_shifts)
        assert _kinds(items) == ["stmt", "sync", "stmt", "sync"], _kinds(items)


def _shifted(load: str, store: str) -> str:
    """A load of ``out`` at ``load`` and a store of it at ``store``."""
    return (
        f"v = {_pointer('out', load)}.load()\n{_pointer('out', store)}.store(v + 1.0)\n"
    )


def test_rolled_lanes_reject_a_pair_meeting_in_two_chunks_unless_one() -> None:
    # Chunk i stores ``out[rindex_1 + 1024]``, the element chunk i + 1 loads
    # at ``out[rindex_1]``, where the program loads every element before
    # storing any: no barrier orders chunks, whatever the addresses, from
    # chunk 0 or from a cluster slice's first.  A slice's walk of one chunk
    # (its start a uniform value the terms do not model) has no later chunk,
    # and the lanes of a chunk never meet (16 lanes of 64 columns); the
    # barrier closing the body orders the threads across lanes, as the
    # terms do not know the chunk.
    body = _shifted("rindex_1", "rindex_1 + 1024")
    for start in (None, "base"):
        with pytest.raises(exc.BackendUnsupported, match="two chunks"):
            _rolled_lanes(body, chunk_shifts={}, start=start)
    items = _rolled_lanes(body, chunk_shifts={}, chunks=1, start="base")
    assert _kinds(items) == ["stmt", "stmt", "sync"], _kinds(items)


def test_rolled_lanes_tell_which_chunk_reaches_the_other_first() -> None:
    # Loaded at ``out[rindex_1 + 1024]`` and stored at ``out[rindex_1]``,
    # an element is loaded one chunk before it is stored, as the program
    # orders the two.  Stored at ``out[rindex_1 + 1088]``, it is loaded in
    # the next chunk by the next lane: the chunks meet in two lanes, which
    # no chunk forces equal.
    items = _rolled_lanes(_shifted("rindex_1 + 1024", "rindex_1"), chunk_shifts={})
    assert _kinds(items) == ["stmt", "stmt"], _kinds(items)
    with pytest.raises(exc.BackendUnsupported, match="two chunks"):
        _rolled_lanes(_shifted("rindex_1", "rindex_1 + 1088"), chunk_shifts={})


_ENCLOSING_LOOP_HEADERS = (
    (
        "for tile_offset_5 in range(cutlass.Int32(0), cutlass.Int32(cutlass.Int32(M)),"
        " cutlass.Int32(512))"
    ),
    "for lane_5 in range(2)",
)


@pytest.mark.parametrize(
    ("enclosing", "expected"),
    [(True, ["stmt"]), (False, ["stmt", "sync"])],
    ids=["headers", "names"],
)
def test_mask_over_the_enclosing_loops_variables_bounds_the_column(
    enclosing: bool, expected: list[str]
) -> None:
    # An inner device loop steps the rows, two per iteration on two threads,
    # and stores each through the flattened ``M * row + column``.  The
    # column ``tile_offset_5 + tid + 256 lane_5`` reads the enclosing column
    # loop's offset and the enclosing lane loop's variable, one value each
    # throughout the inner body; the mask ``indices_5 < M`` bounds it below
    # the row stride once the headers of those loops say both names are
    # nonnegative, so the stores are one thread's and one iteration's and
    # the inner body needs no closing barrier.  Known as names alone
    # (uniform values of unknown sign), the column is left to its parts,
    # whose range the proof does not know.
    header = _loop_header(
        "for tile_offset_6 in range(cutlass.Int32(0), cutlass.Int32(cutlass.Int32(amax)),"
        " cutlass.Int32(2))"
    )
    outer = (
        [_loop_header(text) for text in _ENCLOSING_LOOP_HEADERS] if enclosing else []
    )
    items: list[ast.AST | LanePlacement] = list(
        ast.parse(
            f"if mask_5:\n    {_pointer('x', 'indices_6 * M + indices_5')}.store(v)\n"
        ).body
    )
    add_thread_barriers(
        items,
        [],
        rename_groups={},
        axis_sizes={0: 256, 1: 2},
        definitions=ast.parse(
            "indices_5 = tile_offset_5 + cutlass.Int32(cute.arch.thread_idx()[0])"
            " + cutlass.Int32(lane_5) * 256\n"
            "mask_5 = indices_5 < M\n"
            "indices_6 = tile_offset_6 + cutlass.Int32(cute.arch.thread_idx()[1])\n"
        ).body,
        masks=frozenset(),
        loop_variables=frozenset({"tile_offset_6"}),
        loop_body=items,
        loop_headers=[*outer, header],
    )
    assert _kinds(items) == expected, _kinds(items)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _short_loop_then_read_ahead_and_store(
    x: torch.Tensor, z: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    # A two-iteration loop over the registered block size precedes the loop
    # under test, whose iteration j + 2 stores (uniformly) the column
    # iteration j read (uniformly): the closing barrier keeps every thread's
    # read ahead of the store.  The first loop's variable is the second's.
    m, padded = x.shape
    n = padded - 256
    block = hl.register_block_size(n)
    for tile0 in hl.tile(m):
        for tile1 in hl.tile(128, block_size=block):
            z[tile0, tile1] = hl.zeros([tile0, tile1])
        for tile2 in hl.tile(n, block_size=block):
            value = x[tile0.begin, tile2.begin + 128]
            out[tile0, tile2] = out[tile0, tile2] * 0.0 + value
            x[tile0.begin, tile2.begin] = -1.0
    return out


# The registered (column) block is block 0: columns one per thread, rows one
# per thread.
_SHORT_SIBLING_LOOP_CONFIG = {
    "block_sizes": [64, 8],
    "num_threads": [64, 8],
    "cute_vector_widths": [1, 1],
}


def test_short_sibling_loop_over_one_block_size_keeps_the_closing_barrier() -> None:
    # The first loop runs two iterations, the second thirty-two: the loop
    # under test is modelled from its own header, not from the finished
    # sibling's (which proved the read and the store two blocks apart over a
    # range of two iterations and dropped the barrier).
    code = _generate(
        _short_loop_then_read_ahead_and_store,
        (torch.empty((8, 2304)), torch.empty((8, 2304)), torch.empty((8, 2304))),
        **_SHORT_SIBLING_LOOP_CONFIG,
    )
    function = _kernel_function(code)
    first, second = _loops(function, "tile_offset_")
    assert not _barriers(first), code
    assert _barrier_positions(second.body) == [len(second.body) - 1], code
    assert len(_barriers(function)) == 1, code


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _read_previous_then_store(
    x: torch.Tensor, v: torch.Tensor, y: torch.Tensor
) -> torch.Tensor:
    # The previous element beside the thread's own store: the first element
    # of a thread's packet reads the last element of the previous thread's.
    n = x.size(0)
    for tile in hl.tile(n):
        y[tile] = hl.load(x, [tile.index - 1], extra_mask=tile.index >= 1)
        x[tile] = v[tile]
    return y


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _read_fourth_next_then_store(
    x: torch.Tensor, v: torch.Tensor, y: torch.Tensor
) -> torch.Tensor:
    # Four elements ahead: the same vector lane of the next lane (or of the
    # next thread's first lane).
    n = x.size(0)
    for tile in hl.tile(n):
        y[tile] = hl.load(x, [tile.index + 4], extra_mask=tile.index + 4 < n)
        x[tile] = v[tile]
    return y


# Four consecutive elements per thread, one vector packet.
_ONE_PACKET_PER_THREAD_CONFIG = {
    "block_sizes": [256],
    "num_threads": [64],
    "cute_vector_widths": [4],
}
# Two lanes of four consecutive elements per thread.
_TWO_PACKETS_PER_THREAD_CONFIG = {
    "block_sizes": [256],
    "num_threads": [32],
    "cute_vector_widths": [4],
}


@pytest.mark.parametrize("shape", [(256,), (1024,)])
def test_packet_store_beside_the_previous_elements_read_gets_a_barrier(
    shape: tuple[int],
) -> None:
    # The flush stores the thread's four elements; the read of element
    # t - 1 in vector lane 0 is the previous thread's element 3, which the
    # packet's first element never shows.  One packet per thread: the
    # barrier between the read and the flush orders the threads.
    code = _generate(
        _read_previous_then_store,
        tuple(torch.empty(shape) for _ in range(3)),
        **_ONE_PACKET_PER_THREAD_CONFIG,
    )
    function = _kernel_function(code)
    assert len(_barriers(function)) == 1, code
    (lane_loop,) = _loops(function, "lane_0")
    flush = _index_of(lane_loop.body, "_cute_store_u32_vec(x.iterator")
    assert all(p < flush for p in _barrier_positions(lane_loop.body)), code


@pytest.mark.parametrize(
    ("kernel", "shape"),
    [
        # Lane 1's element 0 is lane 0's element 3 of the same thread, which
        # the rolled loop stored already.
        pytest.param(_read_previous_then_store, (256,), id="previous_full"),
        pytest.param(_read_previous_then_store, (1024,), id="previous_long"),
        # Lane 1's vector lane vl reads thread t + 1's lane 0 element vl:
        # the vector lane forced equal confines the pair to a vector lane,
        # not to a lane of the loop around it (masked tile: scalar stores).
        pytest.param(_read_fourth_next_then_store, (250,), id="fourth_masked"),
        pytest.param(_read_fourth_next_then_store, (256,), id="fourth_full"),
    ],
)
def test_mapped_read_across_the_packets_of_a_thread_rejects_the_config(
    kernel: object, shape: tuple[int]
) -> None:
    with pytest.raises(exc.BackendUnsupported, match="across the lanes"):
        _generate(
            kernel,
            tuple(torch.empty(shape) for _ in range(3)),
            **_TWO_PACKETS_PER_THREAD_CONFIG,
        )


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _read_previous_row_then_store_in_a_device_loop(
    x: torch.Tensor, v: torch.Tensor, y: torch.Tensor
) -> torch.Tensor:
    # A per-lane read of the previous row (another lane's) beside the
    # per-lane store of the row, inside a device loop.
    m, n = x.shape
    for tile0 in hl.tile(m):
        for tile1 in hl.tile(n):
            y[tile0, tile1] = hl.load(
                x,
                [tile0.index - 1, tile1],
                extra_mask=(tile0.index > tile0.begin)[:, None],
            )
            x[tile0, tile1] = v[tile0, tile1]
    return y


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _dressed_uniform_read_then_update_in_a_device_loop(
    x: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    # The uniform read of the tile's first row dressed as per-lane
    # (``tile0.index * 0``), beside the per-lane update of the tile.
    m, n = x.shape
    for tile0 in hl.tile(m):
        for tile1 in hl.tile(n):
            value = x[tile0.begin + tile0.index * 0, tile1.begin]
            out[tile0, tile1] = out[tile0, tile1] * 0.0 + value[:, None]
            x[tile0, tile1] = x[tile0, tile1] + 1.0
    return out


_REPEATED_DEVICE_LOOP_KERNELS = [
    pytest.param(
        _read_previous_row_then_store_in_a_device_loop,
        (torch.empty((8, 256)), torch.empty((8, 256)), torch.empty((8, 256))),
        id="previous_row",
    ),
    pytest.param(
        _dressed_uniform_read_then_update_in_a_device_loop,
        (torch.empty((8, 256)), torch.empty((8, 256))),
        id="dressed_uniform",
    ),
]


@pytest.mark.parametrize(("kernel", "args"), _REPEATED_DEVICE_LOOP_KERNELS)
def test_per_lane_accesses_mapped_differently_in_a_repeated_device_loop_reject_the_config(
    kernel: object, args: tuple[torch.Tensor, ...]
) -> None:
    # Rows over two threads and a lane loop of two: the grid's lane loop runs
    # the device loop whole once per lane, and lane 1's pass reads the rows
    # lane 0's pass stored (the previous row's, or the first row's under an
    # address that names the lane without depending on it).  Neither access
    # is lane-invariant by its names, so the address mappings decide.
    with pytest.raises(exc.BackendUnsupported, match="lanes' passes interleave"):
        _generate(kernel, args, **_DEVICE_LOOP_COLUMNS_CONFIG)


@pytest.mark.parametrize(("kernel", "args"), _REPEATED_DEVICE_LOOP_KERNELS)
def test_per_lane_accesses_mapped_differently_in_a_device_loop_per_thread_get_a_barrier(
    kernel: object, args: tuple[torch.Tensor, ...]
) -> None:
    # One row per thread: no lane loop repeats the device loop, and the
    # other row's element is another thread's, ordered by a barrier.
    code = _generate(kernel, args, **_DEVICE_LOOP_ROWS_PER_THREAD_CONFIG)
    function = _kernel_function(code)
    (device_loop,) = _loops(function, "tile_offset_")
    assert len(_barriers(device_loop)) == 1, code


def _repeated_loop_nest(
    body: str,
    regions: Sequence[tuple[int, tuple[object, ...]]] = (),
    constants: dict[str, int] | None = None,
    definitions: str = "",
    *,
    unordered: bool = False,
    axis_sizes: dict[int, int] | None = None,
) -> list[str]:
    """The kinds of the row lane loop's items after the pass, the device loop ``body`` among them.

    The row lane loop runs eight lanes on one thread
    (``_threaded_column_scopes``); the columns are one per thread
    (``axis_sizes``).
    ``regions`` are recorded on the first load or store call of the body
    statements at the given positions, ``constants`` are the block-size
    constants' values and ``definitions`` statements around the nest,
    before the lanes' own.  With ``unordered`` no device loop orders the
    stores to ``out`` (``cute/store_order.py``).
    """
    (loop,) = ast.parse(_REPEATED_LOOP.format(body=textwrap.indent(body, "    "))).body
    assert isinstance(loop, ast.For)
    for node in ast.walk(loop):
        if unordered and isinstance(node, ast.For):
            setattr(node, HELION_UNORDERED_STORES_ATTR, lambda: {"out"})
    for position, recorded in regions:
        call = next(
            node
            for node in ast.walk(loop.body[position + 1])
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr in ("load", "store")
        )
        setattr(call, HELION_ACCESS_REGIONS_ATTR, recorded)
    scope = _threaded_column_scopes()[0]
    placement = LanePlacement("lane_0", [loop])
    add_thread_barriers(
        [placement],
        [scope],
        rename_groups={},
        axis_sizes=axis_sizes or {0: 64},
        definitions=[*ast.parse(definitions).body, *scope.setup],
        masks=frozenset(),
        constants=constants,
    )
    return _kinds(placement.items)


@pytest.mark.parametrize(
    ("body", "accepted"),
    [
        pytest.param(
            f"v = {_pointer('x', 'indices_0', 'indices_2')}.load()\n"
            f"{_pointer('x', 'indices_0', 'indices_2')}.store(v)\n",
            True,
            id="same_mapping",
        ),
        pytest.param(
            f"v = {_pointer('x', 'indices_0', 'indices_2 + 1')}.load()\n"
            f"{_pointer('x', 'indices_0', 'indices_2')}.store(v)\n",
            True,
            id="next_column_of_the_lane",
        ),
        pytest.param(
            f"v = {_pointer('x', 'indices_0 - 1', 'indices_2')}.load()\n"
            f"{_pointer('y', 'indices_0', 'indices_2')}.store(v)\n"
            f"{_pointer('x', 'indices_0', 'indices_2')}.store(c)\n",
            False,
            id="previous_lane",
        ),
        pytest.param(
            f"v = {_pointer('x', 'indices_0 - 1', 'indices_2')}.load()\n"
            f"_cute_mystery_store({_pointer('x', 'indices_0', 'indices_2')}, v)\n",
            False,
            id="previous_lane_helper_store",
        ),
        pytest.param(
            f"v = {_pointer('x', 'tile_offset_0 + indices_0 * 0', 'indices_2')}.load()\n"
            f"{_pointer('x', 'indices_0', 'indices_2')}.store(v)\n",
            False,
            id="dressed_invariant",
        ),
        pytest.param(
            f"{_pointer('x', 'tile_offset_0', 'tile_offset_2')}.store(c)\n"
            f"{_pointer('y', 'indices_0', 'indices_2')}.store(c)\n"
            f"{_pointer('x', 'tile_offset_0', 'tile_offset_2 + 1')}.store(c)\n",
            True,
            id="two_invariant_stores",
        ),
        pytest.param(
            f"{_pointer('x', 'tile_offset_0', 'tile_offset_2')}.store(c)\n"
            f"{_pointer('x', 'indices_0', 'indices_2')}.store(c)\n",
            False,
            id="invariant_store_beside_a_per_lane_one",
        ),
        pytest.param(
            f"v = {_pointer('x', 'tile_offset_0', '5')}.load()\n"
            f"{_pointer('x', 'indices_0', '7')}.store(v)\n",
            True,
            id="constant_columns_apart",
        ),
        # A store alone, confined to its lane by the row.
        pytest.param(
            f"{_pointer('x', 'indices_0', 'indices_2')}.store(c)\n",
            True,
            id="per_lane_store_alone",
        ),
        # A store alone whose map folds between the iterations: lane l's
        # iteration j + 1 and lane l + 1's iteration j store one element,
        # and lane l + 1's pass lands last.
        pytest.param(
            f"{_pointer('x', 'indices_0 + tile_offset_2')}.store(c)\n",
            False,
            id="store_folding_with_the_iteration",
        ),
        # A store alone every lane shares: re-applied in program order.
        pytest.param(
            f"{_pointer('x', 'tile_offset_0 + tile_offset_2')}.store(c)\n",
            True,
            id="invariant_store_alone",
        ),
        # The guard picks another thread in another lane and iteration, and each
        # stores its own number.
        pytest.param(
            f"r = {_pointer('rows', 'cute.arch.thread_idx()[0]')}.load()\n"
            "if lane_0 * 64 + tile_offset_2 == 2 * cute.arch.thread_idx()[0]:\n"
            f"    {_pointer('out', 'r')}.store(cute.arch.thread_idx()[0])\n",
            False,
            id="guard_that_picks_the_thread",
        ),
        # The lane and the iteration pick a thread, each by a test of its own.
        pytest.param(
            "if cute.arch.thread_idx()[0] == 32 * lane_0 and"
            " 2 * cute.arch.thread_idx()[0] + tile_offset_2 == 64:\n"
            f"    {_pointer('out', '0')}.store(cute.arch.thread_idx()[0])\n",
            False,
            id="tests_of_the_lane_and_of_the_iteration",
        ),
        # Every thread that stores in one iteration does so in all of them.
        pytest.param(
            "if cute.arch.thread_idx()[0] == 32 * lane_0:\n"
            f"    {_pointer('out', '0')}.store(tile_offset_2)\n",
            True,
            id="test_of_the_lane_alone",
        ),
        # The next lane stores the two of the first iteration behind the one that the
        # first lane leaves in the last iteration.
        pytest.param(
            f"if lane_0 == 0: {_pointer('out', '0')}.store(1)\n"
            f"if tile_offset_2 == 0: {_pointer('out', '0')}.store(2)\n",
            False,
            id="test_of_the_lane_then_of_the_iteration",
        ),
        pytest.param(
            f"if lane_0 == 0: {_pointer('out', '0')}.store(1)\n"
            f"{_pointer('out', '0')}.store(2)\n",
            True,
            id="test_of_the_lane_then_a_store_of_all",
        ),
        # The next lane stores the two of the first iteration behind the one of the
        # last iteration, since the later iterations store their twos elsewhere.
        pytest.param(
            f"if lane_0 == 0: {_pointer('out', '0')}.store(1)\n"
            f"{_pointer('out', 'tile_offset_2')}.store(2)\n",
            False,
            id="test_of_the_lane_then_a_store_that_moves",
        ),
        # The thread that stores in the next lane has other elements.
        pytest.param(
            "if cute.arch.thread_idx()[0] == 32 * lane_0:\n"
            f"    {_pointer('out', '2 * cute.arch.thread_idx()[0] + tile_offset_2')}"
            ".store(tile_offset_2)\n",
            False,
            id="test_of_the_lane_and_an_address_of_the_thread",
        ),
    ],
)
def test_device_loop_repeated_per_lane_is_checked_through_its_address_mappings(
    body: str, accepted: bool
) -> None:
    # The device loop under the row lane loop runs whole once per lane; its
    # body's accesses of one tensor are paired through their address
    # mappings with the loop's iteration free on both sides: confined to a
    # lane (the same mapping; a column shift, which is the thread's
    # business), apart (constant columns), or two stores every lane shares
    # (re-applied in program order) are accepted; another lane's row, a
    # helper's store, an address dressed with the lane or shared by every
    # lane beside a per-lane store are not.  A statement's stores alone
    # are paired with each other too: confined to the lane or shared by
    # every lane they are accepted, folding between the iterations they
    # are not.
    if accepted:
        assert _repeated_loop_nest(body) == ["stmt"]
    else:
        with pytest.raises(exc.BackendUnsupported, match="lanes' passes interleave"):
            _repeated_loop_nest(body)


_EXCHANGE_AT_THE_NEXT_ROW = """\
step = 0
while step < 2:
    cute.arch.atomic_exch(
        (x.iterator + cute.crd2idx(((lane_0 + step) % 8,), x.layout)).llvm_ptr,
        val=step + 1,
        sem="relaxed",
    )
    step = step + 1
"""


@pytest.mark.parametrize(
    ("body", "size", "accepted"),
    [
        # Each element should end as the last round's 2.  Lane by lane the elements 1 to
        # 7 end as 1: the next lane's first round comes behind this lane's last one.
        pytest.param(_EXCHANGE_AT_THE_NEXT_ROW, 256, False, id="while_in_one_round"),
        pytest.param(_EXCHANGE_AT_THE_NEXT_ROW, 128, False, id="while_in_two_rounds"),
        # One exchange a lane, which the program orders no more than the lanes.
        pytest.param(
            "cute.arch.atomic_exch("
            "(x.iterator + cute.crd2idx((rows[lane_0],), x.layout)).llvm_ptr, "
            'val=lane_0, sem="relaxed")\n',
            256,
            True,
            id="one_round",
        ),
        pytest.param(
            "cute.arch.atomic_exch("
            "(x.iterator + cute.crd2idx((rows[lane_0],), x.layout)).llvm_ptr, "
            'val=lane_0, sem="relaxed")\n',
            128,
            False,
            id="two_rounds",
        ),
    ],
)
def test_lanes_keep_the_order_of_the_rounds_of_an_exchange(
    body: str, size: int, accepted: bool
) -> None:
    constants = {"_BLOCK_SIZE_2": size}
    if accepted:
        kinds = _repeated_loop_nest(body, constants=constants, axis_sizes={0: 1})
        assert kinds == ["stmt"]
        return
    with pytest.raises(exc.BackendUnsupported, match="lanes' passes interleave"):
        _repeated_loop_nest(body, constants=constants, axis_sizes={0: 1})


@pytest.mark.parametrize("rounds", [1, 2])
def test_a_while_loop_around_an_exchange_of_one_round_is_seen(rounds: int) -> None:
    # The same exchange, with the ``while`` loop around the ``for`` loop.
    exchange = _EXCHANGE_AT_THE_NEXT_ROW.splitlines()[2:7]
    lines = ["step = 0", "while step < 2:", f"    for k in range(0, {rounds}, 1):"]
    lines += [f"    {line}" for line in exchange]
    lines.append("    step = step + 1")
    scope = _threaded_column_scopes()[0]
    lanes = LanePlacement("lane_0", [*ast.parse("\n".join(lines)).body])
    with pytest.raises(exc.BackendUnsupported, match="lanes' passes interleave"):
        add_thread_barriers(
            [lanes],
            [scope],
            rename_groups={},
            axis_sizes={0: 1},
            definitions=[*scope.setup],
            masks=frozenset(),
        )


@pytest.mark.parametrize(("tie", "accepted"), [("tx == ty and ", False), ("", True)])
def test_a_test_can_tie_two_thread_axes_of_a_repeated_loop(
    tie: str, accepted: bool
) -> None:
    # Of 2 x 2 threads the lane picks the column and the iteration the row.  A thread
    # of the next lane can take the row of the last one, unless a test ties the two.
    body = (
        f"if tx == lane_0 and {tie}64 * ty + tile_offset_2 == 64:\n"
        f"    {_pointer('out', '0')}.store(ty)\n"
    )
    for axis, name in enumerate(("tx", "ty")):
        body = body.replace(name, f"cute.arch.thread_idx()[{axis}]")
    if accepted:
        assert _repeated_loop_nest(body, axis_sizes={0: 2, 1: 2}) == ["stmt"]
        return
    with pytest.raises(exc.BackendUnsupported, match="lanes' passes interleave"):
        _repeated_loop_nest(body, axis_sizes={0: 2, 1: 2})


def test_helper_call_in_a_device_loop_repeated_per_lane_rejects_the_config() -> None:
    # A call of unknown effects whose operands ignore the lane reads or
    # writes ``x`` again in every pass, between the per-lane stores of the
    # first pass's later iterations and the second's earlier ones.
    body = (
        f"v = _cute_mystery_load({_pointer('x', 'tile_offset_0', 'tile_offset_2')}, 4)\n"
        f"{_pointer('x', 'indices_0', 'indices_2')}.store(v)\n"
    )
    (loop,) = ast.parse(_REPEATED_LOOP.format(body=textwrap.indent(body, "    "))).body
    with pytest.raises(
        exc.BackendUnsupported,
        match="a call of unknown effects on x in a loop repeated whole once per lane_0",
    ):
        check_full_nest([loop], [_threaded_column_scopes()[0]], rename_groups={})


_SECOND_LOOP = """\
for tile_offset_3 in range(cutlass.Int32(0), cutlass.Int32(256), cutlass.Int32(_BLOCK_SIZE_3)):
    indices_3 = tile_offset_3 + cutlass.Int32(cute.arch.thread_idx()[0])
{body}
"""
_CROSS_THREAD_SUM = (
    "total = _cute_grouped_reduce_shared_two_stage(v_1 * w_1, 'sum', "
    "cutlass.Float32(0), dot_lane, dot_lane_in_group, dot_lane_mod_pre, "
    "pre=1, group_span=64, group_count=4)\n"
)
_REPEATS_AFTER_A_STORE = (
    "a lane-invariant load of x would repeat after a per-lane store to it "
    "once per lane_0 from a loop repeated whole"
)


@pytest.mark.parametrize(
    ("second", "reason"),
    [
        pytest.param(
            f"v_1 = {_pointer('x', 'tile_offset_0', 'tile_offset_3')}.load()\n"
            f"w_1 = {_pointer('y', 'indices_0', 'indices_3')}.load()\n"
            + _CROSS_THREAD_SUM
            + f"{_pointer('out', 'indices_0', 'indices_3')}.store(total)\n",
            None,
            id="loads_x",
        ),
        pytest.param(
            f"v_1 = {_pointer('x', 'tile_offset_0', 'tile_offset_3')}.load()\n"
            f"w_1 = {_pointer('y', 'indices_0', 'indices_3')}.load()\n"
            + _CROSS_THREAD_SUM
            + f"{_pointer('x', 'indices_0', 'indices_3')}.store(total)\n",
            _REPEATS_AFTER_A_STORE,
            id="stores_to_x",
        ),
        pytest.param(
            f"v_1 = {_pointer('x', 'tile_offset_0', 'tile_offset_3')}.load()\n"
            f"w_1 = {_pointer('y', 'indices_0', 'indices_3')}.load()\n"
            f"total = _helper({_pointer('x', 'indices_0', 'indices_3')}, w_1)\n"
            f"{_pointer('out', 'indices_0', 'indices_3')}.store(total)\n",
            _REPEATS_AFTER_A_STORE,
            id="hands_x_to_a_helper",
        ),
        pytest.param(
            f"v_1 = {_pointer('x', 'tile_offset_0', 'tile_offset_3')}.load()\n"
            f"total = _helper({_pointer('y', 'indices_0', 'indices_3')}, v_1)\n"
            f"{_pointer('out', 'indices_0', 'indices_3')}.store(total)\n",
            _REPEATS_AFTER_A_STORE,
            id="hands_y_to_a_helper",
        ),
        pytest.param(
            f"p_1 = {_pointer('x', 'indices_0', 'indices_3')}\n"
            f"v_1 = {_pointer('x', 'tile_offset_0', 'tile_offset_3')}.load()\n"
            f"w_1 = {_pointer('y', 'indices_0', 'indices_3')}.load()\n"
            + _CROSS_THREAD_SUM
            + "total = _helper(p_1, total)\n"
            + f"{_pointer('out', 'indices_0', 'indices_3')}.store(total)\n",
            _REPEATS_AFTER_A_STORE,
            id="sums_and_hands_a_kept_pointer_to_a_helper",
        ),
        pytest.param(
            f"v_1 = {_pointer('x', 'tile_offset_0', 'tile_offset_3')}.load()\n"
            "while v_1 > 0.0:\n"
            "    v_1 = v_1 - 1.0\n"
            f"{_pointer('out', 'indices_0', 'indices_3')}.store(v_1)\n",
            _REPEATS_AFTER_A_STORE,
            id="of_an_unknown_form",
        ),
    ],
)
def test_a_pinned_loop_beside_a_loop_repeated_whole_is_read_by_its_accesses(
    second: str, reason: str | None
) -> None:
    # The first loop runs whole in every pass of the row lane loop and loads
    # ``x`` at the tile's row, the same element in every pass.  The loop
    # after it is pinned: by a cross-thread sum, whose operands are register
    # values (the matmul contribution of the flex-attention example, whose
    # two key-value loops each load ``key``), by a helper of unknown purity,
    # or by a form the pass does not know.  A loop pinned only by such sums
    # has no access out of sight: one that only loads ``x`` leaves the
    # repeated load what it was, and one that stores to ``x`` is refused for
    # the store.  A loop pinned by anything else counts as reading and
    # writing every tensor it mentions, whatever the helper names: handed
    # ``x``, handed ``y`` beside a load of ``x``, handed a pointer to ``x``
    # that a register kept (beside a sum), or of an unknown form, it stays
    # refused.
    first = _REPEATED_LOOP.format(
        body=textwrap.indent(
            f"v = {_pointer('x', 'tile_offset_0', 'tile_offset_2')}.load()\n"
            f"{_pointer('out', 'indices_0', 'indices_2')}.store(v)\n",
            "    ",
        )
    )
    loops = ast.parse(
        first + _SECOND_LOOP.format(body=textwrap.indent(second, "    "))
    ).body
    scopes = [_threaded_column_scopes()[0]]
    if reason is None:
        check_full_nest(loops, scopes, rename_groups={})
        return
    with pytest.raises(exc.BackendUnsupported, match=reason):
        check_full_nest(loops, scopes, rename_groups={})


@pytest.mark.parametrize(
    ("read", "expected"),
    [
        # Vector lane vl of lane l + 1 (or of the next thread's lane 0): the
        # vector lane is forced equal, the lane is not.
        pytest.param("indices_1 + 4", None, id="next_lane"),
        # The next thread's element in the same lane and vector lane.
        pytest.param("indices_1 + 8", ([], ["stmt", "sync", "stmt"]), id="next_thread"),
    ],
)
def test_vector_lane_forced_equal_is_no_lane_confinement(
    read: str, expected: tuple[list[int], list[str]] | None
) -> None:
    # Two lanes of four elements per thread (``lane_base_1 = thread * 8 +
    # lane_1 * 4``): a pair confined to one vector lane may still cross the
    # lanes of the loop around it, which no barrier orders.
    scope = dataclasses.replace(
        _vectorized_column_scope(
            "lane_base_1 = cutlass.Int32(cute.arch.thread_idx()[0]) * 8"
            " + cutlass.Int32(lane_1) * 4",
            vloop_index=1,
        ),
        counts={"lane_1": 2, "vec_lane_1": 4},
    )
    body = (
        f"w = {_pointer('x', 'tile_offset_0', read)}.load()\n"
        f"{_pointer('x', 'tile_offset_0', 'indices_1')}.store(w)\n"
    )
    if expected is None:
        with pytest.raises(exc.BackendUnsupported, match="across the lanes"):
            _vectorized_nest(scope, body, {0: 64})
    else:
        assert _vectorized_nest(scope, body, {0: 64}) == expected


def test_leader_predicates_with_different_values_are_different_threads() -> None:
    # ``tid == 3`` is not the range ``[0, 1)``: thread 3's store of element
    # 0 and thread 0's load of it are two threads' accesses, ordered by a
    # barrier; the same branches with ``tid == 0`` on both sides are one
    # thread's.
    def nest(first: int, second: int) -> list[str]:
        thread = "cutlass.Int32(cute.arch.thread_idx()[0])"
        items: list[ast.AST | LanePlacement] = list(
            ast.parse(
                f"if {thread} == {first}:\n"
                f"    {_pointer('x', f'{thread} - {first}')}.store(v)\n"
                f"if {thread} == {second}:\n"
                f"    w = {_pointer('x', f'{thread} - {second}')}.load()\n"
            ).body
        )
        add_thread_barriers(
            items,
            [],
            rename_groups={},
            axis_sizes={0: 64},
            definitions=[],
            masks=frozenset(),
        )
        return _kinds(items)

    assert nest(0, 0) == ["stmt", "stmt"]
    assert nest(3, 0) == ["stmt", "sync", "stmt"]


@pytest.mark.parametrize(
    ("read", "expected"),
    [
        # The thread's own element: the loaded base is some integer, the
        # same or another between the two accesses, and the thread's offset
        # rides on it times the block size.
        pytest.param("indices_1", ["stmt", "stmt"], id="own"),
        # The next thread's element beside the store.
        pytest.param("indices_1 + 1", ["stmt", "sync", "stmt"], id="next"),
    ],
)
def test_unknown_values_leave_the_rest_of_the_term_to_the_proof(
    read: str, expected: list[str]
) -> None:
    # ``base`` is loaded, so its value is unknown; a term ``base * 32 +
    # thread`` still confines the pair to the thread, as ``32 (b - b') +
    # (t - t') == 0`` forces ``t == t'`` whatever integers the bases are.
    definitions = (
        f"base = {_pointer('starts', 'tile_offset_0')}.load()\n"
        "indices_1 = base * 32 + cutlass.Int32(cute.arch.thread_idx()[0])\n"
    )
    body = f"{_pointer('x', 'indices_1')}.store(v)\nw = {_pointer('x', read)}.load()\n"
    assert _root_items(body, definitions, {0: 32}) == expected


@pytest.mark.parametrize(
    ("column", "update", "accepted"),
    [
        # Eight lanes: ``8 * base + lane`` confines the update to its lane.
        pytest.param("base * 8 + indices_0", True, (True, True), id="scaled_update"),
        # ``base + lane`` may meet another lane's element (the base is any
        # integer): the load of one lane's pass beside the store of the
        # other's.
        pytest.param("base + indices_0", True, (False, False), id="unscaled_update"),
        pytest.param("base * 8 + indices_0", False, (True, True), id="scaled_store"),
        # The second lane's first tile stores over the first lane's last one,
        # which is wrong only if the program orders the two.
        pytest.param("base + indices_0", False, (False, True), id="unscaled_store"),
    ],
)
def test_loaded_base_in_a_repeated_device_loop_keeps_the_lane_term(
    column: str, update: bool, accepted: tuple[bool, bool]
) -> None:
    # The persistent grouped GEMM's worker loop: the tile's column base is
    # computed from loaded group offsets, and the lanes' columns ride on it
    # times the tile width.
    body = (
        f"base = {_pointer('starts', 'indices_2')}.load()\n"
        f"column = {column}\n"
        + (
            f"w = {_pointer('out', 'tile_offset_0', 'column')}.load()\n"
            if update
            else ""
        )
        + f"{_pointer('out', 'tile_offset_0', 'column')}.store(indices_2)\n"
    )
    for unordered in (False, True):
        if accepted[unordered]:
            assert _repeated_loop_nest(body, unordered=unordered) == ["stmt"]
        else:
            with pytest.raises(exc.BackendUnsupported, match="passes interleave"):
                _repeated_loop_nest(body, unordered=unordered)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _total_and_update_rows(
    x: torch.Tensor, y: torch.Tensor, out: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    # The threads that share a row's total all run its update.
    for i in hl.tile(x.size(0)):
        total = hl.zeros([i])
        for c in hl.tile(x.size(1)):
            total = total + y[i, c].sum(-1)
        out[i] = total
        x[i, :] = x[i, :] - y[i, :]
    return x, out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _total_and_swap_rows(
    x: torch.Tensor, y: torch.Tensor, out: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    for i in hl.tile(x.size(0)):
        total = hl.zeros([i])
        for c in hl.tile(x.size(1)):
            total = total + y[i, c].sum(-1)
        out[i] = total
        row = x[i, :]
        x[i, :] = y[i, :]
        y[i, :] = row
    return x, y, out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _total_and_copy_rows(
    x: torch.Tensor, y: torch.Tensor, out: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    for i in hl.tile(x.size(0)):
        total = hl.zeros([i])
        for c in hl.tile(x.size(1)):
            total = total + y[i, c].sum(-1)
        out[i] = total
        x[i, :] = y[i, :]
    return x, out


# Rolled rows in packets of two, run by 16 threads for the 64 rows of a tile and by
# each of the 64 threads that share the sum of a row.
_REPEATED_ROWS_CONFIG = {
    "block_sizes": [64, 128],
    "num_threads": [16, 64],
    "reduction_loops": [256],
    "cute_vector_widths": [2, 2, 2],
}


@pytest.mark.parametrize(
    ("kernel", "barriers"),
    [
        (_total_and_update_rows, 1),
        (_total_and_swap_rows, 1),
        # Threads that store one value in any order leave the same row.
        (_total_and_copy_rows, 0),
    ],
    ids=["update", "swap", "copy"],
)
def test_packets_of_a_row_that_threads_repeat_wait_for_every_load(
    kernel: helion.Kernel, barriers: int
) -> None:
    #     for lane in range(4):
    #         packet = cute.arch.load(x.iterator + ...)
    #         for v in cutlass.range_constexpr(2):
    #             values.append(packet[v] - 1)
    #         cute.arch.sync_threads()  # without it a thread loads what another one
    #         _cute_store_u32_vec(x.iterator + ..., values)  # has stored
    args = (torch.empty(33, 256), torch.empty(33, 256), torch.empty(33))
    # (The threads of the sum stage it in shared memory, which needs a target.)
    with cpu_render_target():
        code = cpu_bind(kernel, args).to_code(
            helion.Config.from_dict(_REPEATED_ROWS_CONFIG)
        )
    rows = [
        loop
        for loop in ast.walk(_kernel_function(code))
        if isinstance(loop, ast.For) and any(map(is_vloop, loop.body))
    ]
    loop = rows[-1]
    assert len(_barriers(loop)) == barriers, code
    if barriers:
        (at,) = _barrier_positions(loop.body)
        loads, stores = (
            [
                position
                for position, statement in enumerate(loop.body)
                if any(
                    isinstance(node, ast.Call)
                    and ast.unparse(node.func).startswith(name)
                    for node in ast.walk(statement)
                )
            ]
            for name in ("cute.arch.load", "_cute_store_")
        )
        assert loads and stores and max(loads) < at < min(stores), code


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _total_and_update_two_rows(
    x: torch.Tensor, y: torch.Tensor, out: torch.Tensor
) -> None:
    for i in hl.tile(x.size(0)):
        total = hl.zeros([i])
        for c in hl.tile(x.size(1)):
            total = total + y[i, c].sum(-1)
        out[i] = total
        for step in hl.grid(3):
            y[i, :] = y[i, :] + step
        x[i, :] = x[i, :] - y[i, :]


def test_packets_of_a_row_need_no_barrier_beside_one_in_the_vector_loop() -> None:
    #     for v in cutlass.range_constexpr(2):
    #         load = (x.iterator + ...).load()
    #         cute.arch.sync_threads()  # for y[i, :], and it orders x[i, :] too
    #         other = (y.iterator + ...).load()
    #         values.append(load - other)
    #     _cute_store_u32_vec(x.iterator + ..., values)
    args = (torch.empty(33, 256), torch.empty(33, 256), torch.empty(33))
    with cpu_render_target():
        code = cpu_bind(_total_and_update_two_rows, args).to_code(
            helion.Config.from_dict(_REPEATED_ROWS_CONFIG)
        )
    # (The innermost loop comes last.)
    row = [
        loop
        for loop in ast.walk(_kernel_function(code))
        if isinstance(loop, ast.For) and any(map(is_vloop, loop.body))
    ][-1]
    vloop = next(filter(is_vloop, row.body))
    assert isinstance(vloop, ast.For)
    assert "_cute_store_u32_vec(x.iterator" in ast.unparse(row), code
    load = next(
        position
        for position, statement in enumerate(vloop.body)
        if "x.iterator" in ast.unparse(statement)
    )
    assert max(_barrier_positions(vloop.body)) > load, code
    assert not _barrier_positions(row.body), code


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _update_rows_behind_a_lock(
    x: torch.Tensor, y: torch.Tensor, lock: torch.Tensor
) -> None:
    size = hl.register_block_size(64)
    for i, c in hl.tile([33, 256], block_size=[size, 256]):
        while hl.atomic_cas(lock, [i, c], 0, 1) == 1:
            pass
        hl.atomic_xchg(lock, [i, c], 0)
        x[i, :] = x[i, :] - y[i, :]


def test_packets_of_a_row_behind_a_lock_get_no_barrier() -> None:
    # One more barrier can hang such a kernel, so the race stays (KNOWN_GAPS.md,
    # cute-races-where-one-more-barrier-can-hang).
    x, y = torch.empty(33, 256), torch.empty(33, 256)
    lock = torch.empty(33, 256, dtype=torch.int32)
    code = cpu_bind(_update_rows_behind_a_lock, (x, y, lock)).to_code(
        helion.Config.from_dict(
            {
                "block_sizes": [64],
                "num_threads": [16, 64],
                "reduction_loops": [256],
                "cute_vector_widths": [4, 4, 4],
            }
        )
    )
    function = _kernel_function(code)
    assert "_cute_store_u32_vec(x.iterator" in ast.unparse(function), code
    assert not _barriers(function), code


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _total_and_flip_rows(
    x: torch.Tensor, y: torch.Tensor, out: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    for i in hl.tile(x.size(0)):
        total = hl.zeros([i])
        for c in hl.tile(x.size(1)):
            total = total + y[i, c].sum(-1)
        out[i] = total
        x[i, :] = torch.logical_not(x[i, :])
    return x, out


@pytest.mark.parametrize(
    ("width", "integer"),
    [(2, "cutlass.Uint16"), (4, "cutlass.Uint32"), (8, "cutlass.Uint64")],
)
def test_packets_of_flags_wait_for_every_load(width: int, integer: str) -> None:
    #     packet = cute.arch.load(x.iterator + ..., cutlass.Uint16)
    #     cute.arch.sync_threads()  # without it a thread loads what another one stored
    #     for v in cutlass.range_constexpr(2):
    #         load = cutlass.Uint8(packet >> 8 * v & 255) != 0
    #         (x.iterator + ...).store(cutlass.Boolean(load == 0))
    args = (
        torch.empty(33, 256, dtype=torch.bool),
        torch.empty(33, 256),
        torch.empty(33),
    )
    with cpu_render_target():
        code = cpu_bind(_total_and_flip_rows, args).to_code(
            helion.Config.from_dict(
                {
                    **_REPEATED_ROWS_CONFIG,
                    "cute_vector_widths": [width] * 3,
                    "cute_bool_byte_packets": True,
                }
            )
        )
    row = [
        loop
        for loop in ast.walk(_kernel_function(code))
        if isinstance(loop, ast.For) and any(map(is_vloop, loop.body))
    ][-1]
    (at,) = _barrier_positions(row.body)
    vloop = next(position for position, node in enumerate(row.body) if is_vloop(node))
    assert at < vloop, code
    ahead = "\n".join(map(ast.unparse, row.body[:at]))
    assert "cute.arch.load(x.iterator" in ahead and integer in ahead, code
    assert "x.iterator" in ast.unparse(row.body[vloop]), code


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _update_rows_in_a_while_loop(
    x: torch.Tensor, y: torch.Tensor, out: torch.Tensor
) -> None:
    for i in hl.tile(x.size(0)):
        total = hl.zeros([i])
        for c in hl.tile(x.size(1)):
            total = total + y[i, c].sum(-1)
        out[i] = total
        step = hl.zeros([], dtype=torch.int32)
        while step < 1:
            x[i, :] = x[i, :] - y[i, :]
            step = step + 1


def test_packets_of_a_row_in_a_while_loop_get_no_barrier() -> None:
    # Threads can leave the loop at different times, so none can stand in it, and the
    # race stays (KNOWN_GAPS.md, cute-packets-of-a-row-in-a-loop-that-threads-may-leave).
    # Elements are refused there.
    args = (torch.empty(33, 256), torch.empty(33, 256), torch.empty(33))
    with cpu_render_target():
        bound = cpu_bind(_update_rows_in_a_while_loop, args)
        code = bound.to_code(helion.Config.from_dict(_REPEATED_ROWS_CONFIG))
        with pytest.raises(exc.BackendUnsupported, match="race on x inside a branch"):
            bound.to_code(
                helion.Config.from_dict(
                    {**_REPEATED_ROWS_CONFIG, "cute_vector_widths": [1, 1, 1]}
                )
            )
    (loop,) = [
        node for node in ast.walk(_kernel_function(code)) if isinstance(node, ast.While)
    ]
    assert "_cute_store_u32_vec(x.iterator" in ast.unparse(loop), code
    assert not _barriers(loop), code


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _store_rows_behind_an_inner_sum(
    x: torch.Tensor, y: torch.Tensor, w: torch.Tensor, out: torch.Tensor
) -> None:
    for i in hl.tile(x.size(0)):
        total = hl.zeros([i])
        for c in hl.tile(x.size(1)):
            total = total + y[i, c].sum(-1)
        out[i] = total
        for j in hl.tile(w.size(0)):
            y[i, :] = y[i, :] + w[j, :].sum(0)
        x[i, :] = 1.0
        x[i, :] = 2.0


def test_packets_of_a_row_beside_a_sum_in_an_inner_loop() -> None:
    # The two packets of x, stored behind the loop with the sum, need no order: each
    # thread stores the ones and then the twos.
    args = (torch.empty(8, 64), torch.empty(8, 64), torch.empty(16, 64), torch.empty(8))
    with cpu_render_target():
        code = cpu_bind(_store_rows_behind_an_inner_sum, args).to_code(
            helion.Config.from_dict(
                {
                    "block_sizes": [4, 2, 4],
                    "num_threads": [1, 1, 1, 2],
                    "reduction_loops": [64],
                    "cute_vector_widths": [4, 4, 2, 2],
                }
            )
        )
    row = [
        loop
        for loop in ast.walk(_kernel_function(code))
        if isinstance(loop, ast.For)
        and any(map(is_vloop, loop.body))
        and any("_cute_store_u32_vec(x.iterator" in ast.unparse(s) for s in loop.body)
    ][-1]
    assert ast.unparse(row).count("_cute_store_u32_vec(x.iterator") == 2, code
    assert not _barrier_positions(row.body), code


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _add_to_rows(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    for i in hl.tile(x.size(0)):
        x[i, :] = x[i, :] + y[i, :]
    return x


def test_packets_of_a_row_get_no_barrier_where_each_thread_has_its_own() -> None:
    # Two blocks share a row, and each thread of a block has one packet of it.
    code = cpu_bind(_add_to_rows, (torch.empty(8, 512), torch.empty(8, 512))).to_code(
        helion.Config.from_dict(
            {
                "block_sizes": [1],
                "num_threads": [1, 64],
                "reduction_loops": [256],
                "cute_vector_widths": [4, 1],
                "cute_cluster_n": 2,
            }
        )
    )
    function = _kernel_function(code)
    assert "_cute_store_u32_vec(x.iterator" in ast.unparse(function), code
    assert not _barriers(function), code


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("kernel", [_total_and_update_rows, _total_and_swap_rows])
def test_packets_of_a_row_that_threads_repeat_match_eager(
    kernel: helion.Kernel,
) -> None:
    # Every y is above 0, so that a second update of an element shows.
    inputs = (
        _small_integers((33, 256)),
        _small_integers((33, 256)) + 1,
        torch.zeros(33, device=CUDA_DEVICE),
    )
    expected = tuple(tensor.clone() for tensor in inputs)
    x, y, out = expected
    out.copy_(y.sum(-1))
    if kernel is _total_and_update_rows:
        x -= y
    else:
        x[:], y[:] = y.clone(), x.clone()
    run = _compiled(kernel, inputs, **_REPEATED_ROWS_CONFIG)
    for _ in range(_RUNS):
        args = tuple(tensor.clone() for tensor in inputs)
        run(*args)
        for result, reference in zip(args, expected, strict=True):
            torch.testing.assert_close(result, reference, rtol=0, atol=0)


@pytest.mark.parametrize("around", [False, True])
def test_a_loop_beside_a_store_does_not_order_it(around: bool) -> None:
    # The program orders the iterations of the inner loop.  Behind that loop there
    # is one store for a tile of the outer loop.
    inner = "for tile_offset_3 in range(0, 64, 32):\n    acc = acc + tile_offset_3\n"
    store = f"{_pointer('out', 'tile_offset_0', 'base + indices_0')}.store(acc)\n"
    body = (
        f"base = {_pointer('starts', 'indices_2')}.load()\nacc = 0\n{inner}"
        + textwrap.indent(store, "    " * around)
    )
    (loop,) = ast.parse(_REPEATED_LOOP.format(body=textwrap.indent(body, "    "))).body
    setattr(loop, HELION_UNORDERED_STORES_ATTR, lambda: {"out"})
    scope = _threaded_column_scopes()[0]
    placement = LanePlacement("lane_0", [loop])
    refused = (
        pytest.raises(exc.BackendUnsupported, match="lanes' passes interleave")
        if around
        else contextlib.nullcontext()
    )
    with refused:
        add_thread_barriers(
            [placement],
            [scope],
            rename_groups={},
            axis_sizes={0: 64},
            definitions=scope.setup,
            masks=frozenset(),
        )
        assert _kinds(placement.items) == ["stmt"]


@pytest.mark.parametrize(
    ("load", "store", "value", "closed"),
    [
        # The rows of a jagged tile, 64 columns in each iteration.
        pytest.param("t0", "v + t0 + 64 * i", "t0", True, id="jagged_row"),
        pytest.param("t0", "v, t0 + 32 * i", "t0", True, id="shifted_columns"),
        # Two rows that are equal are stored on different threads.
        pytest.param("t0 + 64 * i", "v", "t0", True, id="scatter"),
        # The loop carries the value, or the offset, which starts at zero.
        pytest.param("t0", "v", "total", True, id="carried"),
        pytest.param("t0", "0, first + t0", "t0", True, id="carried_offset"),
        # Each thread stores one column.
        pytest.param("i", "v * 64 + t0", "t0", False, id="own_column"),
        pytest.param("t0 + 64 * i", "v, t0", "t0", False, id="scattered_rows"),
        # Two iterations never meet.
        pytest.param("t0", "v, t0 + 64 * i", "t0", False, id="every_column_once"),
    ],
)
def test_a_store_through_an_unknown_index_ends_its_iteration_with_a_barrier(
    load: str, store: str, value: str, closed: bool
) -> None:
    # Not if the program does not order the stores, nor if the loop runs once.  A
    # tensor that the kernel makes itself is filled by its lowering, which orders
    # that.
    source = (
        "total = first + 1\n"
        f"v = {_pointer('rows', load)}.load()\n"
        f"{_pointer('x', *store.split(', '))}.store({value})\n"
    )
    source = re.sub(r"\bi\b", "tile_offset_2", source)
    source = re.sub(r"\bt0\b", "cute.arch.thread_idx()[0]", source)
    for case in ("ordered", "unordered", "once", "made"):
        items: list[ast.AST | LanePlacement] = list(ast.parse(source).body)
        header = _loop_header(
            f"for tile_offset_2 in range({1 if case == 'once' else 8})"
        )
        unordered = {"x"} if case == "unordered" else set()
        setattr(header, HELION_UNORDERED_STORES_ATTR, lambda u=unordered: u)
        made = "x = cute.make_tensor(x_ptr, x_layout)\n" if case == "made" else ""
        add_thread_barriers(
            items,
            [],
            rename_groups={},
            axis_sizes={0: 64},
            definitions=ast.parse(f"{made}first = 0").body,
            masks=frozenset(),
            loop_variables=frozenset({"tile_offset_2"}),
            loop_body=items,
            loop_headers=[header],
            carries=ast.parse("first = total").body,
        )
        expected = ["stmt"] * 3 + ["sync"] * (closed and case == "ordered")
        assert _kinds(items) == expected, (case, _kinds(items))


@pytest.mark.parametrize(
    ("first", "second", "barrier"),
    [
        # Thread 40 stores a one, perhaps after thread 0 stored a two.
        pytest.param("x.store(1)", "if t0 < 32: x.store(2)", True, id="some"),
        pytest.param(
            "if t0 < 32: x.store(1)", "if t0 < 16: x.store(2)", True, id="fewer"
        ),
        # Every thread that stores a one stores a two after it.
        pytest.param("if t0 < 32: x.store(1)", "x.store(2)", False, id="all"),
        pytest.param(
            "if t0 < 32: x.store(1)", "if t0 < 32: x.store(2)", False, id="same"
        ),
        pytest.param("x.store(1)", "if flag: x.store(2)", False, id="uniform"),
        # Thread 40 reads what thread 0 has to store before.
        pytest.param("if t0 < 32: x.store(1)", "w = x.load()", True, id="read"),
        pytest.param(
            "if t0 < 32: x.store(1)", "w = x.load() if t0 < 32 else 0", False, id="own"
        ),
        # The mask has another value at the second store.
        pytest.param(
            "m = t0 < 32\nif m: x.store(1)",
            "m = t0 < 16\nif m: x.store(2)",
            True,
            id="mask",
        ),
        # A branch decides which value the mask has.
        pytest.param(
            "m = False\nif t0 < 32: m = True\nx.store(1)",
            "if m: x.store(2)",
            True,
            id="mask_of_a_branch",
        ),
        pytest.param(
            "m = False\nif flag: m = True\nx.store(1)",
            "if m: x.store(2)",
            False,
            id="mask_of_a_uniform_branch",
        ),
        # So does it which element a thread stores.
        pytest.param(
            f"j = 0\nif t0 < 32: j = 1\n{_pointer('x', 'j')}.store(1)",
            f"{_pointer('x', '1 - j')}.store(2)",
            True,
            id="address_of_a_branch",
        ),
        pytest.param(
            f"j = 0\nif flag: j = 1\n{_pointer('x', 'j')}.store(1)",
            f"{_pointer('x', '1 - j')}.store(2)",
            False,
            id="address_of_a_uniform_branch",
        ),
    ],
)
def test_a_store_that_some_threads_skip_gets_a_barrier(
    first: str, second: str, barrier: bool
) -> None:
    # Each case has tests of its own around the two accesses; none launches.
    source = re.sub(
        r"\bx(?=\.store|\.load)", _pointer("x", "0"), f"{first}\n{second}\n"
    )
    source = re.sub(r"\bt0\b", "cute.arch.thread_idx()[0]", source)
    items: list[ast.AST | LanePlacement] = list(ast.parse(source).body)
    count = len(items)
    add_thread_barriers(
        items,
        [],
        rename_groups={},
        axis_sizes={0: 64},
        definitions=[],
        masks=frozenset(),
    )
    assert _kinds(items).count("sync") == barrier, _kinds(items)
    assert len(items) == count + barrier


@pytest.mark.parametrize(
    ("test", "value", "barrier"),
    [
        # Another thread stores in each iteration.
        ("t0 == 32 * i", "i", True),
        ("t0 < 32 * i", "i", True),
        # The same threads store in all iterations.
        ("t0 < 32", "i", False),
        ("i > 2", "i", False),
        # All of them store one value, so any can be the last.
        ("t0 == 32 * i", "1", False),
        ("t0 == 32 * i", "LOAD(5)", False),
        ("t0 == 32 * i", "LOAD(i)", True),
        ("t0 == 32 * i", "t0", True),
    ],
)
def test_a_store_that_other_threads_make_in_the_next_iteration(
    test: str, value: str, barrier: bool
) -> None:
    source = f"if {test}:\n    {_pointer('x', '0')}.store({value})\n"
    source = re.sub(
        r"LOAD\((\w)\)", lambda match: f"{_pointer('w', match[1])}.load()", source
    )
    source = re.sub(r"\bi\b", "tile_offset_2", source)
    source = re.sub(r"\bt0\b", "cute.arch.thread_idx()[0]", source)
    items: list[ast.AST | LanePlacement] = list(ast.parse(source).body)
    add_thread_barriers(
        items,
        [],
        rename_groups={},
        axis_sizes={0: 64},
        definitions=[],
        masks=frozenset(),
        loop_variables=frozenset({"tile_offset_2"}),
        loop_body=items,
        loop_headers=[_loop_header("for tile_offset_2 in range(8)")],
    )
    assert _kinds(items) == ["stmt"] + ["sync"] * barrier, _kinds(items)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _shifted_stores_beside_a_sum(
    x: torch.Tensor, v: torch.Tensor, w: torch.Tensor, y: torch.Tensor
) -> None:
    # The last iteration of ``i`` to reach a column stores it.
    for b in hl.tile(v.size(1)):
        for q in hl.grid(4):
            y[b, q] = w[b, q, :].sum(-1)
        for i in hl.grid(8):
            x[b.begin, b.index - b.begin + 2 * i] = v[i, b]


def test_a_loop_beside_a_reduction_is_checked_across_its_lanes() -> None:
    # One thread walks eight elements, each through the whole loop over ``i``: its
    # second element would store over the first one's last store.  The lane split
    # of the sum does not order that.
    args = (
        torch.empty(64, 80),
        torch.empty(8, 64),
        torch.empty(64, 4, 64),
        torch.empty(64, 4),
    )
    with pytest.raises(exc.BackendUnsupported, match="lanes' passes interleave"):
        _generate(
            _shifted_stores_beside_a_sum,
            args,
            block_sizes=[8],
            num_threads=[1, 32],
            cute_lane_layouts=["strided"] * 4,
        )


@pytest.mark.parametrize(
    ("beside", "barrier"),
    [
        # The store is one of any loop, whatever the atomic of another tensor is.
        (("hits", "x"), True),
        (("hits",), False),
        # Two adds commute, but not with a store, and what they return tells the order.
        (("x_atomic",), False),
        (("x_atomic", "x"), True),
        (("x_ticket",), True),
    ],
)
def test_an_atomic_does_not_exempt_a_store_beside_it(
    beside: tuple[str, ...], barrier: bool
) -> None:
    # Two threads store one element of ``x`` in two iterations of the outer loop.
    lines = {
        "hits": _atomic_add("hits", "t0"),
        "x": f"{_pointer('x', 'r')}.store(tile_offset_2)",
        "x_atomic": _atomic_add("x", "r"),
        "x_ticket": f"old = {_atomic_add('x', 'r')}",
    }
    body = [f"r = {_pointer('rows', '64 * tile_offset_2 + t0')}.load()"]
    body += [lines[name] for name in beside]
    source = "for tile_offset_3 in range(0, 2, 1):\n" + textwrap.indent(
        "\n".join(body), "    "
    )
    source = re.sub(r"\bt0\b", "cute.arch.thread_idx()[0]", source)
    items: list[ast.AST | LanePlacement] = list(ast.parse(source).body)
    add_thread_barriers(
        items,
        [],
        rename_groups={},
        axis_sizes={0: 64},
        definitions=[],
        masks=frozenset(),
        loop_variables=frozenset({"tile_offset_2"}),
        loop_body=items,
        loop_headers=[_loop_header("for tile_offset_2 in range(2)")],
    )
    assert _kinds(items) == ["stmt"] + ["sync"] * barrier, _kinds(items)


@pytest.mark.parametrize(
    ("first", "second", "barrier"),
    [
        # Thread 32 adds before thread 0 exchanges: the one it added is gone.
        ("atomic_exch", "atomic_add", True),
        ("atomic_add", "atomic_max", True),
        ("atomic_add", "atomic_add", False),
        # The program fixes what they return: the second add comes behind all first ones.
        ("atomic_add", "old = atomic_add", True),
        ("old = atomic_xor", "atomic_xor", True),
        # Whoever comes last leaves the same value only if both store it.
        ("atomic_exch", "atomic_exch", False),
        ("atomic_exch", "atomic_exch of t0", True),
        ("atomic_cas of 1, cmp=0", "atomic_cas of 1, cmp=0", False),
        ("atomic_cas of 1, cmp=0", "atomic_cas of 2, cmp=1", True),
    ],
)
def test_two_atomics_of_one_element_are_ordered_unless_they_commute(
    first: str, second: str, barrier: bool
) -> None:
    # Each case is another operation, or another reason for an order.
    def call(text: str, index: str) -> str:
        operation, _of, value = text.removeprefix("old = ").partition(" of ")
        line = _atomic_add("x", index).replace("atomic_add", operation)
        if value:
            line = line.replace("val=1.0", f"val={value}")
        if text.startswith("old = "):
            line = f"old = {line}\n{_pointer('y', 't0')}.store(old)"
        return line

    source = f"{call(first, 't0')}\n{call(second, '(t0 + 32) % 64')}\n"
    source = re.sub(r"\bt0\b", "cute.arch.thread_idx()[0]", source)
    for waits in (False, True):
        items: list[ast.AST | LanePlacement] = list(ast.parse(source).body)
        add_thread_barriers(
            items,
            [],
            rename_groups={},
            axis_sizes={0: 64},
            definitions=[],
            masks=frozenset(),
            waits=waits,
        )
        # Threads that wait for one another would hang at the barrier.
        expected = 1 if barrier and not waits else 0
        assert _kinds(items).count("sync") == expected, (waits, _kinds(items))


_ROW, _COLUMN = "cute.arch.thread_idx()[0]", "cute.arch.thread_idx()[1]"
# Two accesses of ``a`` need a barrier by the older rules.  In all bodies but
# ``_STORE_BESIDE_AN_ATOMIC`` one of the newer rules stands between them, too.  With one
# tensor as ``a`` and ``b`` that one does not do: a store to ``b`` comes behind it.
_SKIPPED_STORE = f"""
flag = {_pointer("flags", _ROW)}.load()
{_pointer("a", _COLUMN)}.store(3)
{_pointer("b", _COLUMN)}.store(1)
if flag > 4:
    {_pointer("b", _COLUMN)}.store(5)
{_atomic_add("a", _COLUMN)}
"""
_SKIPPED_STORE_IN_ROUNDS = f"""
flag = {_pointer("flags", _ROW)}.load()
{_pointer("a", f"({_COLUMN} + k) % 4")}.store(k)
{_pointer("b", _COLUMN)}.store(1)
if flag > 4:
    {_pointer("b", _COLUMN)}.store(5)
"""
# The older rules take the loop for no plain store of a constant, as it holds an atomic.
_STORE_BESIDE_AN_ATOMIC = f"""
{_pointer("a", _COLUMN)}.store(3)
value = {_pointer("b", _COLUMN)}.load()
for r in range(2):
    {_pointer("a", "0")}.store(5)
    {_atomic_add("n", "0")}
"""
# One thread hands its value to all, which the older rules do not know.
_VALUE_FROM_SHARED_MEMORY = f"""
buffer = cute.make_tensor(cute.arch.alloc_smem(cutlass.Int32, 4), (4,))
if {_COLUMN} == 0:
    buffer[0] = {_pointer("flags", _COLUMN)}.load()
cute.arch.sync_threads()
shared = buffer[0]
{_pointer("a", "0")}.store(3)
{_pointer("b", "0")}.store(3)
if {_COLUMN} < 2:
    {_pointer("b", "0")}.store(5)
if {_COLUMN} >= 2:
    {_pointer("a", "0")}.store(shared)
"""
# Several rows may share each element of ``x``.
_ROWS_OF_THE_LAUNCH = f"""
{_pointer("a", _COLUMN)}.store(3)
value = {_pointer("x", _COLUMN)}.load()
{_pointer("x", _COLUMN)}.store(value + 1)
{_pointer("b", _COLUMN)}.store(5)
other = {_pointer("a", f"3 - {_COLUMN}")}.load()
"""


# The older rules order no two statements that hold atomics.  The loop is one also with
# the barriers that the newer rules place in it.
_ATOMICS_IN_A_LOOP = f"""
{_pointer("a", _COLUMN)}.store(3)
{_atomic_add("n", _COLUMN)}
for k in range(2):
    {_atomic_add("n", f"3 - {_COLUMN}")}
    {_atomic_add("n", _COLUMN).replace("atomic_add", "atomic_max")}
{_pointer("b", _COLUMN)}.store(5)
{_atomic_add("a", f"3 - {_COLUMN}")}
"""


def _barriers_of_threads(
    items: list[ast.AST | LanePlacement],
    axis_sizes: dict[int, int | None],
    *,
    loop: ast.For | None = None,
    waits: bool = False,
) -> str:
    """The pass over ``items``, or over the body of a device loop: a dot for each statement, a bar for each barrier, and the body of a loop in parentheses."""
    add_thread_barriers(
        items,
        [],
        rename_groups={},
        axis_sizes=axis_sizes,
        definitions=[],
        masks=frozenset(),
        loop_variables=frozenset([] if loop is None else [ast.unparse(loop.target)]),
        loop_body=None if loop is None else items,
        loop_headers=[] if loop is None else [loop],
        waits=waits,
    )

    def shape(nodes: Iterable[object]) -> str:
        return "".join(
            f"({shape(node.body)})"
            if isinstance(node, ast.For)
            else "|"
            if isinstance(node, ast.AST) and is_barrier(node)
            else "."
            for node in nodes
        )

    return shape(items)


@pytest.mark.parametrize(
    ("source", "rows", "in_loop", "older", "both"),
    [
        (_SKIPPED_STORE, 16, False, "....|.", "...|.|."),
        (_SKIPPED_STORE_IN_ROUNDS, 16, True, "....|", "...|.|"),
        (_STORE_BESIDE_AN_ATOMIC, 16, False, "..|(..)", "..|(..)"),
        (_VALUE_FROM_SHARED_MEMORY, 1, False, "..|....|.", "..|...|.|."),
        (_ROWS_OF_THE_LAUNCH, None, False, "....|.", "..|..|."),
        (_ATOMICS_IN_A_LOOP, 1, False, "..(..).|.", "..|(.|.|).|."),
    ],
    ids=["skipped", "rounds", "atomic", "shared_memory", "launch", "nested"],
)
def test_the_barriers_of_the_newer_rules_come_on_top_of_the_others(
    source: str, rows: int | None, in_loop: bool, older: str, both: str
) -> None:
    for waits, expected in ((True, older), (False, both)):
        items: list[ast.AST | LanePlacement] = list(ast.parse(source).body)
        around = ast.parse("for k in range(3): pass").body[0] if in_loop else None
        for loop in items:
            # A loop in the body has had its own barriers before.
            if isinstance(loop, ast.For):
                body = cast("list[ast.AST | LanePlacement]", loop.body)
                _barriers_of_threads(body, {0: rows, 1: 4}, loop=loop, waits=waits)
        assert isinstance(around, ast.For | None)
        kinds = _barriers_of_threads(items, {0: rows, 1: 4}, loop=around, waits=waits)
        assert kinds == expected, (waits, kinds)


@pytest.mark.parametrize("waits", [False, True])
def test_the_most_threads_of_an_axis_bound_an_address(waits: bool) -> None:
    # Only the launch knows how many of the at most 1,024 threads there are along the
    # first axis.  In no case do two threads have one element.
    items: list[ast.AST | LanePlacement] = list(
        ast.parse(
            f"""
index = {_ROW} + 1024 * {_COLUMN}
if {_pointer("flags", "index")}.load() > 0:
    value = {_pointer("x", "index")}.load()
    {_pointer("x", "index")}.store(value + 1)
"""
        ).body
    )
    assert _barriers_of_threads(items, {0: None, 1: 32}, waits=waits) == ".."


@helion.kernel(backend="cute", static_shapes=True)
def _add_behind_a_skipped_store(a: torch.Tensor, b: torch.Tensor, x: torch.Tensor):
    for i in hl.grid(a.size(0)):
        row = x[i, :].sum(-1)
        for c in hl.tile(a.size(1)):
            a[i, c] = 3
            b[i, c] = 1
            if row > 4:
                b[i, c] = 5
            hl.atomic_add(a, [i, c], 1)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_an_add_behind_a_skipped_store_through_another_argument() -> None:
    # Without the barrier behind the branch 100 of 100 launches were wrong on a GB300.
    a = torch.zeros(512, 16, dtype=torch.int32, device=CUDA_DEVICE)
    x = torch.ones(512, 64, dtype=torch.int32, device=CUDA_DEVICE)
    _run(_add_behind_a_skipped_store, (a, a, x), block_sizes=[8])
    assert (a == 6).all()


@pytest.mark.parametrize(
    ("dtype", "barrier"), [(torch.int32, True), (torch.float32, False)]
)
def test_adds_through_views_of_two_dtypes_are_ordered(
    dtype: torch.dtype, barrier: bool
) -> None:
    # An add to the bits of a one gives another number than an add to zero, then a one.
    source = f"{_atomic_add('words', 't0')}\n{_atomic_add('x', '(t0 + 32) % 64')}\n"
    source = re.sub(r"\bt0\b", "cute.arch.thread_idx()[0]", source)
    items: list[ast.AST | LanePlacement] = list(ast.parse(source).body)
    add_thread_barriers(
        items,
        [],
        rename_groups={"words": "x"},
        axis_sizes={0: 64},
        definitions=[],
        masks=frozenset(),
        tensor_dtypes={"x": torch.float32, "words": dtype},
    )
    assert _kinds(items).count("sync") == barrier, _kinds(items)


@pytest.mark.parametrize(
    ("first", "second", "accepted"),
    [
        # Two tickets for each lane.  All of them stay different.
        ("atomic_add", "atomic_add", True),
        # The largest value, read back, would miss the lanes behind.
        ("atomic_max", "atomic_max", False),
        # So would a count that an add of zero reads back.
        ("atomic_add", "atomic_add of 0", False),
    ],
)
def test_two_atomics_of_a_lane_that_return_a_value(
    first: str, second: str, accepted: bool
) -> None:
    def call(text: str, name: str) -> str:
        operation, _of, value = text.partition(" of ")
        line = _atomic_add("x", "k").replace("atomic_add", operation)
        return f"{name} = {line.replace('1.0', value or '1.0')}"

    scope = _threaded_column_scopes()[0]
    source = "\n".join(
        [
            f"k = {_pointer('keys', 'indices_0')}.load()",
            call(first, "a"),
            call(second, "b"),
            f"{_pointer('y', 'indices_0')}.store(a + b)",
        ]
    )
    lanes = LanePlacement("lane_0", [*ast.parse(source).body])

    def run() -> None:
        add_thread_barriers(
            [lanes],
            [scope],
            rename_groups={},
            axis_sizes={},
            definitions=[*scope.setup],
            masks=frozenset(),
        )

    if accepted:
        run()
        return
    with pytest.raises(exc.BackendUnsupported, match="across the lanes"):
        run()


@pytest.mark.parametrize(
    ("ahead", "index", "last", "behind", "accepted"),
    [
        ("pass", "k", "pass", "pass", True),
        # Lane 0 would take its second ticket from the counter of lane 7, ahead of it.
        ("pass", "k", "KEY.store(7 - k)", "pass", False),
        ("pass", "KEY.load()", "KEY.store(7 - k)", "pass", False),
        ("p = KEY", "p.load()", "KEY.store(7 - indices_0)", "pass", False),
        # The key stays the same in the loop.
        ("k = KEY.load()", "k", "pass", "KEY.store(7 - k)", True),
    ],
)
def test_a_lane_takes_a_ticket_in_each_iteration(
    ahead: str, index: str, last: str, behind: str, accepted: bool
) -> None:
    body = [
        "k = KEY.load()" if ahead == "pass" else "pass",
        f"ticket = {_atomic_add('x', index)}",
        f"{_pointer('out', 'indices_0', 'tile_offset_2')}.store(ticket)",
        last,
    ]
    lines = [ahead, "for tile_offset_2 in range(0, 2, 1):", *(f"    {b}" for b in body)]
    source = "\n".join([*lines, behind]).replace("KEY", _pointer("keys", "indices_0"))
    scope = _threaded_column_scopes()[0]
    lanes = LanePlacement("lane_0", [*ast.parse(source).body])

    def run() -> None:
        add_thread_barriers(
            [lanes],
            [scope],
            rename_groups={},
            axis_sizes={},
            definitions=[*scope.setup],
            masks=frozenset(),
        )

    if accepted:
        run()
        assert _kinds(lanes.items) == ["stmt"] * 3
        return
    with pytest.raises(exc.BackendUnsupported, match="accesses x in an order"):
        run()


@pytest.mark.parametrize(
    ("index", "accepted"),
    [
        # Lane 0 adds to the element of lane 7 before that lane loads it.
        ("7 - indices_0", False),
        ("indices_0", True),
    ],
)
def test_an_element_that_all_lanes_share_hides_no_other(
    index: str, accepted: bool
) -> None:
    lines = [
        f"old = {_pointer('x', 'indices_0')}.load()",
        f"{_pointer('out', 'indices_0')}.store(old)",
        "for tile_offset_2 in range(0, 2, 1):",
        f"    {_atomic_add('x', '8')}",
        f"    {_atomic_add('x', index)}",
    ]
    scope = _threaded_column_scopes()[0]
    lanes = LanePlacement("lane_0", [*ast.parse("\n".join(lines)).body])

    def run() -> None:
        add_thread_barriers(
            [lanes],
            [scope],
            rename_groups={},
            axis_sizes={},
            definitions=[*scope.setup],
            masks=frozenset(),
        )

    if accepted:
        run()
        assert _kinds(lanes.items) == ["stmt"] * 3
        return
    with pytest.raises(exc.BackendUnsupported, match="across the lanes"):
        run()


@pytest.mark.parametrize("waits", [False, True])
@pytest.mark.parametrize(
    ("first", "second", "accepted"),
    [
        # The next lane's exchange would take the sum of the lane before away, also in a
        # kernel that takes a lock somewhere else.
        ("atomic_exch(indices_0)", "atomic_add(1)", False),
        ("atomic_exch(indices_0)", "atomic_add(indices_0)", True),
        ("atomic_add(indices_0)", "atomic_add(1)", True),
        # The first lane's exchange comes ahead of all adds.
        ("if lane_0 == 0: atomic_exch(1)", "atomic_add(indices_0)", True),
        ("atomic_add(indices_0)", "if lane_0 == 0: atomic_exch(1)", False),
    ],
)
def test_two_atomics_of_a_lane_loop_are_refused_unless_they_commute(
    first: str, second: str, accepted: bool, waits: bool
) -> None:
    def call(text: str) -> str:
        *test, atomic = text.partition("atomic_")
        operation, index = atomic.removesuffix(")").split("(")
        call = _atomic_add("x", index).replace("atomic_add", f"atomic_{operation}")
        return f"{test[0]}{call}"

    scope = _threaded_column_scopes()[0]
    lanes = LanePlacement("lane_0", [*ast.parse(f"{call(first)}\n{call(second)}").body])

    def run() -> None:
        add_thread_barriers(
            [lanes],
            [scope],
            rename_groups={},
            axis_sizes={},
            definitions=[*scope.setup],
            masks=frozenset(),
            waits=waits,
        )

    if accepted:
        run()
        assert _kinds(lanes.items) == ["stmt", "stmt"]
        return
    with pytest.raises(exc.BackendUnsupported, match="across the lanes"):
        run()


@pytest.mark.parametrize("ahead", ["pass", "while flag: flag = lock.load()"])
def test_two_atomics_behind_a_loop_that_may_wait_run_in_the_order_of_the_lanes(
    ahead: str,
) -> None:
    # The thread may have taken a lock, which it releases and takes again in each lane.
    scope = _threaded_column_scopes()[0]
    calls = [_atomic_add("x", "1"), _atomic_add("x", "1").replace("_add", "_exch")]
    lanes = LanePlacement("lane_0", [*ast.parse("\n".join(calls)).body])

    def run() -> None:
        add_thread_barriers(
            [lanes],
            [scope],
            rename_groups={},
            axis_sizes={},
            definitions=[*scope.setup, *ast.parse(ahead).body],
            masks=frozenset(),
            waits=True,
        )

    if ahead != "pass":
        run()
        assert _kinds(lanes.items) == ["stmt", "stmt"]
        return
    with pytest.raises(exc.BackendUnsupported, match="across the lanes"):
        run()


@pytest.mark.parametrize("waits", [False, True])
@pytest.mark.parametrize(("flag", "accepted"), [("indices_0", False), ("flag", True)])
def test_a_branch_that_picks_the_element_of_a_lane(
    flag: str, accepted: bool, waits: bool
) -> None:
    # The first lane stores a one to x[1] and a two to x[0].  The second lane stores
    # its one over that two, also where the threads wait for one another.
    source = (
        f"j = 0\nif {flag} == 0: j = 1\n"
        f"{_pointer('x', 'j')}.store(1)\n{_pointer('x', '1 - j')}.store(2)\n"
    )
    scope = _threaded_column_scopes()[0]
    lanes = LanePlacement("lane_0", [*ast.parse(source).body])

    def run() -> None:
        add_thread_barriers(
            [lanes],
            [scope],
            rename_groups={},
            axis_sizes={},
            definitions=[*scope.setup],
            masks=frozenset(),
            waits=waits,
        )

    if accepted:
        run()
        return
    with pytest.raises(exc.BackendUnsupported, match="across the lanes"):
        run()


def _reduced(name: str, value: str, group: int) -> str:
    marker = _lane_reduce_marker_expr(value, "sum", "cutlass.Float32(0)", group)
    return f"{name} = cutlass.Float32({marker})\n"


# A sum is one value on all threads, whether its input is or not.  The fourteen cases
# take a few milliseconds each.
@pytest.mark.parametrize("value", ["1", "2 * t0 - 31"])
@pytest.mark.parametrize(
    ("first", "second", "refused"),
    [
        # Each store of the sum is the leader's.
        ("x[0].store(s + 1)", "x[0].store(s)", False),
        # Thread 31 has the first element of these, or is picked by the program.
        ("x[31 - t0].store(s + 1)", "x[0].store(s)", True),
        ("if t0 == 31: x[0].store(s + 1)", "x[0].store(s)", True),
        # So has it through another name of the tensor.
        ("alias[31 - t0].store(s + 1)", "alias[0].store(s)", True),
        # The leader alone makes a store at the sum, of a value computed from it, or
        # behind a branch on it.
        ("x[0].store(1)", "x[s].store(2)", True),
        ("k_1 = s + 1\nx[0].store(7)", "x[0].store(k_1)", True),
        ("k = 1\nif s > 5: k = 2\nx[0].store(7)", "x[0].store(k)", True),
    ],
)
def test_only_the_leader_stores_what_depends_on_a_reduction(
    first: str, second: str, refused: bool, value: str
) -> None:
    # The leader is thread 0.  As the reduction split has it, it alone makes a store
    # that depends on the sum, unless each thread has an element or a test of its own.
    source = re.sub(
        r"\b(x|alias)\[(.*?)\]",
        lambda match: _pointer(match[1], match[2]),
        f"{first}\n{second}",
    )
    source = f"v = {value}\n{_reduced('s', 'v', 32)}{source}"
    source = source.replace("t0", "cute.arch.thread_idx()[0]")
    items: list[ast.AST | LanePlacement] = list(ast.parse(source).body)

    def run() -> None:
        add_thread_barriers(
            items,
            [],
            # The last pass renames ``k_1``, but the split still sees it.
            rename_groups={"alias": "x", "k_1": "k"},
            axis_sizes={0: 32},
            definitions=[],
            masks=frozenset(),
        )

    if refused:
        with pytest.raises(exc.BackendUnsupported, match="cannot be placed"):
            run()
        return
    run()
    assert "sync" not in _kinds(items), _kinds(items)


@pytest.mark.parametrize(("start", "refused"), [("indices_0", True), ("flag", False)])
def test_a_renamed_index_beside_a_reduction_over_the_lanes(
    start: str, refused: bool
) -> None:
    # The loop leaves its last ``j_1`` in ``j``.  Where that is the lane, the second
    # lane stores its one over the two of the first.
    marker = _lane_reduce_marker_expr(
        "v", "sum", "cutlass.Float32(0)", 1, owner_lane="lane_0"
    )
    source = (
        "j = 0\n"
        f"for tile_offset_2 in range(0, 1, 1):\n    j_1 = j + {start}\n"
        f"v = 1\ns = cutlass.Float32({marker})\n"
        f"{_pointer('x', 'j')}.store(1)\n{_pointer('x', 'j + 1')}.store(2)\n"
    )
    scope = _threaded_column_scopes()[0]
    lanes = LanePlacement("lane_0", [*ast.parse(source).body])

    def run() -> None:
        add_thread_barriers(
            [lanes],
            [scope],
            rename_groups={"j_1": "j"},
            axis_sizes={},
            definitions=[*scope.setup],
            masks=frozenset(),
        )

    if not refused:
        run()
        return
    with pytest.raises(exc.BackendUnsupported, match="across the lanes"):
        run()


@pytest.mark.parametrize(
    ("first", "second", "refused"),
    [("total", "s", True), ("s", "total", False), ("total", "total + 1", False)],
)
def test_all_threads_store_the_sum_of_a_loop_behind_it(
    first: str, second: str, refused: bool
) -> None:
    # The loop reduces in lanes of its own, so behind it no leader guards ``total``.
    marker = _lane_reduce_marker_expr(
        "w", "sum", "cutlass.Float32(0)", 32, owner_lane="lane_2"
    )
    source = (
        "total = 0\n"
        "for tile_offset_2 in range(0, 16, 16):\n"
        "    for lane_2 in range(16):\n"
        "        w = 1\n"
        f"        part = cutlass.Float32({marker})\n"
        "    total = total + part\n"
        f"v = 1\n{_reduced('s', 'v', 32)}"
        f"{_pointer('x', '0')}.store({first})\n{_pointer('x', '0')}.store({second})\n"
    )
    items = _lane_reduce_body(source, {"lane_2": "lane_2"})

    def run() -> None:
        add_thread_barriers(
            items,  # pyrefly: ignore [bad-argument-type]
            [],
            rename_groups={},
            axis_sizes={0: 32},
            definitions=[],
            masks=frozenset(),
        )

    if refused:
        with pytest.raises(exc.BackendUnsupported, match="cannot be placed"):
            run()
        return
    run()
    assert not any(map(is_barrier, items))


@pytest.mark.parametrize(
    ("groups", "first", "refused"),
    [
        ((16, 32), "0", True),
        ((32, 16), "0", True),
        ((32, 32), "0", False),
        # Each thread has an element of its own, and thread 31 has the first one.
        ((32, 32), "31 - v", True),
    ],
)
def test_the_leaders_of_two_reductions_can_be_other_threads(
    groups: tuple[int, int], first: str, refused: bool
) -> None:
    # Thread 16 leads a group of 16 and none of 32.  The barrier that orders its
    # store has no place ahead of the reduction split.
    lines = ["v = cute.arch.thread_idx()[0]"]
    for name, group in zip("ab", groups, strict=True):
        lines.append(_reduced(name, "v", group))
    lines += [f"{_pointer('x', first)}.store(a)", f"{_pointer('x', '0')}.store(b)"]
    items: list[ast.AST | LanePlacement] = list(ast.parse("\n".join(lines)).body)

    def run() -> None:
        add_thread_barriers(
            items,
            [],
            rename_groups={},
            axis_sizes={0: 32},
            definitions=[],
            masks=frozenset(),
        )

    if refused:
        with pytest.raises(exc.BackendUnsupported, match="cannot be placed"):
            run()
        return
    run()
    assert "sync" not in _kinds(items), _kinds(items)


@pytest.mark.parametrize(
    ("test", "barrier"), [("t0 == 32", True), ("t0 >= 32", True), ("True", False)]
)
def test_a_thread_that_the_program_picks_is_no_leader(test: str, barrier: bool) -> None:
    # Each thread stores its own element, then some of them the first one.  Beside a
    # reduction the last store is thread 0's, but only if thread 0 makes it.
    source = (
        "for tile_offset_2 in range(0, 16, 16):\n"
        "    for lane_2 in range(16):\n"
        f"        v = {_pointer('w', 'lane_2')}.load()\n"
        f"        total = cutlass.Float32({_reduce_marker('lane_2')})\n"
    )
    stores = (
        f"{_pointer('x', 't0')}.store(1)\nif {test}:\n    {_pointer('x', '0')}.store(2)"
    )
    items: list[ast.AST | LanePlacement] = [
        *_lane_reduce_body(source, {"lane_2": "lane_2"}),
        *ast.parse(re.sub(r"\bt0\b", "cute.arch.thread_idx()[0]", stores)).body,
    ]
    add_thread_barriers(
        items,
        [],
        rename_groups={},
        axis_sizes={0: 64},
        definitions=[],
        masks=frozenset(),
    )
    assert _kinds(items) == ["stmt", "stmt"] + ["sync"] * barrier + ["stmt"]


def test_packets_include_the_hoisted_vector_load() -> None:
    # The packet load a wrapper hoists above its V-loop is
    # ``cute.arch.load(pointer, VectorType)``: its address is the call's
    # first argument, not the receiver of a ``.load()`` method, and it
    # covers the thread's four elements like the flush after the V-loop.
    lane = _pointer("x", "tile_offset_0", "lane_base_1")
    (wrapper,) = ast.parse(
        "for lane_1 in range(1):\n"
        f"    {_LANE_BASE}\n"
        f"    packet = cute.arch.load({lane},"
        " ir.VectorType.get([4], cutlass.Float32.mlir_type))\n"
        "    for vec_lane_1 in cutlass.range_constexpr(4):\n"
        "        pass\n"
        f"    _cute_store_u32_vec({lane}, packed)\n"
    ).body
    calls = [
        node
        for node in ast.walk(wrapper)
        if isinstance(node, ast.Call) and _is_packet_call(node)
    ]
    assert len(calls) == 2
    packets = _packets(wrapper)
    assert set(packets) == {id(call) for call in calls}
    assert set(packets.values()) == {("vec_lane_1", "lane_base_1")}


@pytest.mark.parametrize(
    ("row", "known"),
    [("lane_0", True), ("2 * lane_1", False), ("lane_base_1", False)],
)
def test_a_packet_beside_another_index_of_its_loop(row: str, known: bool) -> None:
    # The packet's loop defines the index of the row, too.  Of the two names, the
    # base is the one that moves with the loop.
    packet = _pointer("x", "indices_0", "lane_base_1")
    (wrapper,) = ast.parse(
        "for lane_1 in range(2):\n"
        "    lane_base_1 = tile_offset_1 + cutlass.Int32(lane_1) * 4\n"
        f"    indices_0 = tile_offset_0 + cutlass.Int32({row})\n"
        "    for vec_lane_1 in cutlass.range_constexpr(4):\n"
        "        pass\n"
        f"    _cute_store_u32_vec({packet}, packed)\n"
    ).body
    expected = [("vec_lane_1", "lane_base_1")] if known else []
    assert list(_packets(wrapper).values()) == expected


_REPEATED_ROWS = sympy.Symbol("_helion_tile_begin_0_0", integer=True)
_REPEATED_BEGIN = sympy.Symbol("_helion_tile_begin_2_1", integer=True)
_REPEATED_BLOCK = sympy.Symbol("_BLOCK_SIZE_2", integer=True, positive=True)


def test_regions_apart_within_an_iteration_do_not_exempt_a_repeated_loop() -> None:
    # The previous row's element at the next tile's first column beside the
    # tile's store: the recorded regions share the device loop's begin and
    # are apart within one iteration, but lane 1's pass reads in iteration
    # j what lane 0's pass stored in iteration j + 1.  Only literal bounds
    # count inside a loop the lanes repeat whole.
    body = (
        f"v = {_pointer('x', 'indices_0 - 1', 'tile_offset_2 + _BLOCK_SIZE_2')}.load()\n"
        f"{_pointer('y', 'indices_0', 'indices_2')}.store(v)\n"
        f"{_pointer('x', 'indices_0', 'indices_2')}.store(c)\n"
    )
    next_column = sympy.Add(_REPEATED_BEGIN, _REPEATED_BLOCK)
    regions = [
        (
            0,
            (
                (sympy.Add(_REPEATED_ROWS, -1), sympy.Add(_REPEATED_ROWS, 7)),
                (next_column, sympy.Add(next_column, 1)),
            ),
        ),
        (
            2,
            (
                (_REPEATED_ROWS, sympy.Add(_REPEATED_ROWS, 8)),
                (_REPEATED_BEGIN, next_column),
            ),
        ),
    ]
    with pytest.raises(exc.BackendUnsupported, match="lanes' passes interleave"):
        _repeated_loop_nest(body, regions)


def test_literal_regions_apart_exempt_a_pair_in_a_repeated_loop() -> None:
    # A gathered row read at a column the proof does not know beside the
    # per-lane store of the row's upper half: the terms prove nothing, the
    # recorded literal bounds show the two apart in every iteration of
    # either pass.
    body = (
        f"idx = {_pointer('rows', 'indices_0')}.load()\n"
        f"v = {_pointer('x', 'idx', 'column')}.load()\n"
        f"{_pointer('x', 'indices_0', '64 + indices_2')}.store(v)\n"
    )
    with pytest.raises(exc.BackendUnsupported, match="lanes' passes interleave"):
        _repeated_loop_nest(body)
    regions = [
        (1, (None, (sympy.Integer(0), sympy.Integer(64)))),
        (
            2,
            (
                (_REPEATED_ROWS, sympy.Add(_REPEATED_ROWS, 8)),
                (sympy.Integer(64), sympy.Integer(128)),
            ),
        ),
    ]
    assert _repeated_loop_nest(body, regions) == ["stmt"]


def test_store_confined_to_an_iteration_of_the_repeated_loop_is_accepted() -> None:
    # Two lanes store one row within an iteration (the tile statement's
    # own duplicate, whichever wins), never across iterations once the
    # loop's step is known: the columns force the iteration equal.
    body = f"{_pointer('x', 'indices_0 // 2', 'indices_2')}.store(c)\n"
    with pytest.raises(exc.BackendUnsupported, match="lanes' passes interleave"):
        _repeated_loop_nest(body)
    assert _repeated_loop_nest(body, constants={"_BLOCK_SIZE_2": 64}) == ["stmt"]


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _read_previous_row_at_the_next_tiles_column_then_store(
    x: torch.Tensor, v: torch.Tensor, y: torch.Tensor
) -> torch.Tensor:
    # A per-lane read of the previous row (another lane's) at the next
    # tile's first column beside the per-lane store of the tile: apart
    # within one iteration, while lane 1's pass reads in iteration j the
    # column lane 0's pass stored in iteration j + 1.
    m, padded = x.shape
    n = padded - 64
    for tile0 in hl.tile(m):
        for tile1 in hl.tile(n):
            column = tile1.begin + tile1.block_size
            value = hl.load(x, [tile0.index - 1, column], extra_mask=tile0.index >= 1)
            y[tile0, tile1] = hl.zeros([tile0, tile1]) + value[:, None]
            x[tile0, tile1] = v[tile0, tile1]
    return y


def test_previous_row_read_at_the_next_tiles_column_rejects_the_config() -> None:
    code_args = tuple(torch.empty((8, 320)) for _ in range(3))
    with pytest.raises(exc.BackendUnsupported, match="lanes' passes interleave"):
        _generate(
            _read_previous_row_at_the_next_tiles_column_then_store,
            code_args,
            **_DEVICE_LOOP_COLUMNS_CONFIG,
        )


def test_previous_row_read_at_the_next_tiles_column_per_thread_gets_a_barrier() -> None:
    # One row per thread: the previous row is another thread's, and the
    # barrier closing the body keeps iteration j's read ahead of iteration
    # j + 1's stores.
    code = _generate(
        _read_previous_row_at_the_next_tiles_column_then_store,
        tuple(torch.empty((8, 320)) for _ in range(3)),
        **_DEVICE_LOOP_ROWS_PER_THREAD_CONFIG,
    )
    function = _kernel_function(code)
    (device_loop,) = _loops(function, "tile_offset_")
    assert _barrier_positions(device_loop.body) == [len(device_loop.body) - 1], code


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _read_modify_write_in_a_device_loop(
    x: torch.Tensor, v: torch.Tensor, y: torch.Tensor
) -> torch.Tensor:
    # Every access the lane's own row and the thread's own columns.
    m, n = x.shape
    for tile0 in hl.tile(m):
        for tile1 in hl.tile(n):
            y[tile0, tile1] = x[tile0, tile1] + 1.0
            x[tile0, tile1] = v[tile0, tile1]
    return y


# Rows over two threads and a lane loop of two; columns four per thread, one
# vector packet each.
_VECTORIZED_DEVICE_LOOP_COLUMNS_CONFIG = {
    "block_sizes": [4, 64],
    "num_threads": [2, 16],
    "cute_vector_widths": [1, 4],
}


def test_packets_inside_a_repeated_device_loop_are_recognized() -> None:
    # The packet load hoisted above the V-loop and the flush after it, both
    # inside the device loop the row lanes repeat, cover the thread's own
    # four columns of the lane's row: confined to the lane, no barrier and
    # no rejection.
    code = _generate(
        _read_modify_write_in_a_device_loop,
        tuple(torch.empty((8, 256)) for _ in range(3)),
        **_VECTORIZED_DEVICE_LOOP_COLUMNS_CONFIG,
    )
    assert (
        "cute.arch.load(x.iterator" in code and "_cute_store_u32_vec(x.iterator" in code
    ), code
    assert not _barriers(_kernel_function(code)), code


def test_mapped_read_in_a_vectorized_repeated_device_loop_rejects_the_config() -> None:
    # The previous row's packet beside the row's flush is another lane's.
    with pytest.raises(exc.BackendUnsupported, match="lanes' passes interleave"):
        _generate(
            _read_previous_row_then_store_in_a_device_loop,
            tuple(torch.empty((8, 256)) for _ in range(3)),
            **_VECTORIZED_DEVICE_LOOP_COLUMNS_CONFIG,
        )


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _update_under_a_loop_indexed_by_its_begin(
    x: torch.Tensor, z: torch.Tensor
) -> torch.Tensor:
    # An earlier loop over the short block indexes its tile, which gives the
    # block a lane loop; the later loop over it reads ``tile2.begin`` only,
    # and the update nested in it runs once per iteration of that loop.
    m, n = x.shape
    block = hl.register_block_size(n)
    short = hl.register_block_size(128)
    for tile0 in hl.tile(m):
        for tile1 in hl.tile(64, block_size=short):
            z[tile0, tile1] = hl.zeros([tile0, tile1])
        for tile2 in hl.tile(128, block_size=short):
            for tile3 in hl.tile(n, block_size=block):
                x[tile0, tile3] = x[tile0, tile3] + 1.0 + tile2.begin * 0.0
    return x


# The columns (block 0) one per thread, the short block (block 1) 64 elements
# on one thread, the rows (block 2) one per thread.
_SHORT_BLOCK_ON_ONE_THREAD_CONFIG = {
    "block_sizes": [64, 64, 8],
    "num_threads": [64, 1, 8],
    "cute_vector_widths": [1, 1, 1],
}


def test_dead_lane_loop_of_a_later_loop_over_the_block_is_spliced() -> None:
    # The nest around a device loop's body is built before the body: the
    # later loop carries the block's lane loop of 64 although its body reads
    # none of the lane's names.  The loop is spliced away with its index
    # setup, as the checks described the nest (without it the nested
    # update ran 64 times per iteration).
    code = _generate(
        _update_under_a_loop_indexed_by_its_begin,
        (torch.empty((8, 2048)), torch.empty((8, 64))),
        **_SHORT_BLOCK_ON_ONE_THREAD_CONFIG,
    )
    function = _kernel_function(code)
    (lane_loop,) = _loops(function, "lane_")
    assert "z.iterator" in ast.unparse(lane_loop), code
    assert "x.iterator" not in ast.unparse(lane_loop), code
    assert not _barriers(function), code


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _store_rows_shifted_by_the_iteration(
    v: torch.Tensor, x: torch.Tensor
) -> torch.Tensor:
    # Iteration j stores row r to element r + j: rows r and r + 1 store one
    # element in iterations j + 1 and j, and the program's value is
    # iteration j + 1's.
    m, n = v.shape
    for tile0 in hl.tile(m):
        for tile1 in hl.tile(n, block_size=1):
            x[tile0.index + tile1.begin] = v[tile0, tile1.begin]
    return x


_ROWS_ON_TWO_LANES_CONFIG = {
    "block_sizes": [4],
    "num_threads": [2],
    "cute_vector_widths": [1],
}
_ROWS_ONE_PER_THREAD_CONFIG = {
    "block_sizes": [8],
    "num_threads": [8],
    "cute_vector_widths": [1],
}


def test_folding_store_in_a_repeated_device_loop_rejects_the_config() -> None:
    # Rows over two threads and a lane loop of two: lane 1's pass stores
    # iteration j's value over lane 0's iteration j + 1's, which the program
    # ordered the other way and no barrier restores.
    with pytest.raises(exc.BackendUnsupported, match="lanes' passes interleave"):
        _generate(
            _store_rows_shifted_by_the_iteration,
            (torch.empty((8, 256)), torch.empty((264,))),
            **_ROWS_ON_TWO_LANES_CONFIG,
        )


def test_folding_store_per_thread_closes_the_device_loop_body() -> None:
    # One row per thread: thread r + 1's iteration j and thread r's
    # iteration j + 1 store one element, ordered by the barrier closing the
    # body.
    code = _generate(
        _store_rows_shifted_by_the_iteration,
        (torch.empty((8, 256)), torch.empty((264,))),
        **_ROWS_ONE_PER_THREAD_CONFIG,
    )
    function = _kernel_function(code)
    (device_loop,) = _loops(function, "tile_offset_")
    assert _barrier_positions(device_loop.body) == [len(device_loop.body) - 1], code


def _flattened_store(stride: int | str, end: int | str | None) -> str:
    """A store of ``x[indices_0 * stride + indices_2]``, under the column tile's mask ``indices_2 < end`` unless ``end`` is None.

    ``stride`` and ``end`` are literals or expressions over kernel
    arguments (``K``, a dynamic shape's size).
    """
    store = f"{_pointer('x', f'indices_0 * {stride} + indices_2')}.store(c)\n"
    if end is None:
        return store
    return (
        f"mask_2 = cutlass.Int32(cute.arch.thread_idx()[0]) < 64 and indices_2 < {end}\n"
        f"if mask_2:\n    {store}"
    )


@pytest.mark.parametrize(
    ("stride", "end", "constants", "accepted"),
    [
        pytest.param(250, 250, None, True, id="masked_below_the_stride"),
        pytest.param(
            250,
            250,
            {"_BLOCK_SIZE_2": 64},
            True,
            id="masked_below_the_stride_known_step",
        ),
        pytest.param(
            250, 256, {"_BLOCK_SIZE_2": 64}, False, id="masked_past_the_stride"
        ),
        pytest.param(250, None, {"_BLOCK_SIZE_2": 64}, False, id="unmasked"),
        pytest.param(
            256, None, {"_BLOCK_SIZE_2": 64}, True, id="unmasked_exact_stride"
        ),
    ],
)
def test_flattened_store_in_a_repeated_device_loop_is_bounded_by_its_mask(
    stride: int, end: int | None, constants: dict[str, int] | None, accepted: bool
) -> None:
    # A flattened store ``x[stride * row + column]`` alone in the device loop
    # under the row lanes folds between the iterations when the column
    # term's range reaches the row stride.  The column tile's mask guarding
    # the store bounds the column it names (whatever the loop's step, known
    # or not): bounded below the stride the store is one lane's, bounded
    # past it or not at all the padded columns of one row are the next
    # row's first, unless the stride is exactly the columns' padded range.
    if accepted:
        assert _repeated_loop_nest(_flattened_store(stride, end), (), constants) == [
            "stmt"
        ]
    else:
        with pytest.raises(exc.BackendUnsupported, match="lanes' passes interleave"):
            _repeated_loop_nest(_flattened_store(stride, end), (), constants)


_NEXT_COLUMN_READ_THEN_FLATTENED_STORE = (
    "mask_2 = cutlass.Int32(cute.arch.thread_idx()[0]) < 64 and indices_2 < K\n"
    "if mask_2:\n"
    f"    v = {_pointer('x', 'indices_0 * K + indices_2 + 1')}.load()\n"
    f"    {_pointer('x', 'indices_0 * K + indices_2')}.store(v)\n"
)


@pytest.mark.parametrize(
    ("body", "accepted"),
    [
        pytest.param(_flattened_store("K", "K"), True, id="masked_by_the_stride"),
        pytest.param(
            _flattened_store("2 * K", "K"), True, id="masked_below_twice_the_stride"
        ),
        pytest.param(_flattened_store("K", None), False, id="unmasked"),
        pytest.param(_flattened_store("K", "D"), False, id="masked_by_another_size"),
        pytest.param(_flattened_store(250, "K"), False, id="literal_stride"),
        pytest.param(
            _flattened_store("(K - 8)", "K"), False, id="stride_short_of_the_end"
        ),
        pytest.param(
            _NEXT_COLUMN_READ_THEN_FLATTENED_STORE,
            False,
            id="next_column_read_beside_the_store",
        ),
    ],
)
def test_flattened_store_with_a_dynamic_stride_is_bounded_by_its_mask(
    body: str, accepted: bool
) -> None:
    # The stride and the mask's end are a kernel argument ``K`` (a dynamic
    # shape's size): the column tile's mask bounds the column below ``K``,
    # which the proof takes as a radix, so ``K * row + column`` (``2 K * row
    # + column`` too) is one lane's row whatever value ``K`` has.  Without
    # the mask, or bounded by another size, the padded columns of one
    # lane's row may be the next lane's row's first.  A literal stride
    # under the symbolic bound has no bound the argument can use, and the
    # column tile's 256 columns reach past 250; a stride short of the end
    # (``K - 8``) and a read of the next column (row r's column ``K`` is
    # row r + 1's first) leave a part of the difference the bound does not
    # cover, and the argument knows no range for the column.
    if accepted:
        assert _repeated_loop_nest(body, (), {"_BLOCK_SIZE_2": 64}) == ["stmt"]
    else:
        with pytest.raises(exc.BackendUnsupported, match="lanes' passes interleave"):
            _repeated_loop_nest(body, (), {"_BLOCK_SIZE_2": 64})


def _guarded_loop_nest(test: str, body: str, definitions: str) -> list[str]:
    """The kinds of the row lane loop's items after the pass, a device loop under ``if test:`` among them.

    The loop runs ``body`` once per column tile; ``definitions`` are
    statements around the nest, before the lanes' own.
    """
    (branch,) = ast.parse(
        f"if {test}:\n"
        "    for tile_offset_2 in range(cutlass.Int32(0), cutlass.Int32(256),"
        " cutlass.Int32(_BLOCK_SIZE_2)):\n" + textwrap.indent(body, "        ")
    ).body
    scope = _threaded_column_scopes()[0]
    placement = LanePlacement("lane_0", [branch])
    add_thread_barriers(
        [placement],
        [scope],
        rename_groups={},
        axis_sizes={0: 64},
        definitions=[*ast.parse(definitions).body, *scope.setup],
        masks=frozenset(),
        constants={"_BLOCK_SIZE_2": 64},
    )
    return _kinds(placement.items)


_FLATTENED_STORE = f"{_pointer('x', 'indices_0 * 250 + indices_2')}.store(c)\n"


@pytest.mark.parametrize(
    "index",
    [
        pytest.param(f"tile_offset_2 + {_LANE_COORDINATE} + 6", id="shifted"),
        pytest.param(f"tile_offset_2 + {_LANE_COORDINATE}", id="exact"),
    ],
)
def test_branch_around_a_device_loop_bounds_none_of_the_loops_own_indices(
    index: str,
) -> None:
    # ``if indices_2 < 250:`` around the device loop tests the ``indices_2``
    # defined before it (the thread's coordinate: the branch always runs).
    # The loop defines ``indices_2`` again, one column tile's per iteration
    # (256 or 262 columns per row), so the flattened stores of two lanes'
    # rows fold across the row stride 250 in an order the lanes' passes
    # interleave: the branch's bound is not the loop's index's.
    with pytest.raises(exc.BackendUnsupported, match="lanes' passes interleave"):
        _guarded_loop_nest(
            "indices_2 < 250",
            f"indices_2 = {index}\n{_FLATTENED_STORE}",
            f"indices_2 = {_LANE_COORDINATE}\n",
        )


def test_branch_around_a_device_loop_bounds_the_index_it_tests() -> None:
    # The same branch around a loop storing through the ``indices_2`` the
    # branch tested (five columns per thread, 0 to 315, defined before
    # both) bounds it below the row stride: each store is one lane's row,
    # however often the loop repeats it.
    assert _guarded_loop_nest(
        "indices_2 < 250", _FLATTENED_STORE, f"indices_2 = 5 * {_LANE_COORDINATE}\n"
    ) == ["stmt"]


def test_unbounded_columns_past_the_stride_reject_the_config() -> None:
    # Without the bound, the columns 250 to 315 of one lane's row are the
    # next lane's row's first.
    with pytest.raises(exc.BackendUnsupported, match="lanes' passes interleave"):
        _guarded_loop_nest(
            "indices_0 < 8", _FLATTENED_STORE, f"indices_2 = 5 * {_LANE_COORDINATE}\n"
        )


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _store_flattened_rows(v: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    # Row r's iteration j stores its columns 64 j onwards to out[n r + column]:
    # one row's elements, the column tile's padding past n masked.
    m, n = v.shape
    for tile0 in hl.tile(m):
        for tile1 in hl.tile(n):
            out[tile0.index[:, None] * n + tile1.index[None, :]] = v[tile0, tile1]
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _store_flattened_rows_overlapping(
    v: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    # A row stride eight short of the columns: row r's last eight columns
    # (a late iteration) are row r + 1's first eight (iteration 0), and the
    # program's value is the late iteration's.
    m, n = v.shape
    for tile0 in hl.tile(m):
        for tile1 in hl.tile(n):
            out[tile0.index[:, None] * (n - 8) + tile1.index[None, :]] = v[tile0, tile1]
    return out


@pytest.mark.parametrize(
    "config",
    [_DEVICE_LOOP_COLUMNS_CONFIG, _DEVICE_LOOP_ROWS_PER_THREAD_CONFIG],
    ids=["lanes", "threads"],
)
@pytest.mark.parametrize("shape", [(8, 256), (6, 250)], ids=["full", "partial"])
def test_flattened_store_with_a_masked_tail_needs_no_barrier(
    shape: tuple[int, int], config: dict[str, object]
) -> None:
    # The column tile's mask bounds the flattened address's column term
    # below the row stride: the store's instances are one row's each, on
    # the lanes as across the iterations, and the padded columns of a
    # partial tile (250 of 256) never alias the next row.
    m, n = shape
    code = _generate(
        _store_flattened_rows, (torch.empty(shape), torch.empty((m * n,))), **config
    )
    assert not _barriers(_kernel_function(code)), code


def test_overlapping_flattened_store_rejects_the_config() -> None:
    # Rows over two threads and a lane loop of two: lane 1's pass stores
    # its row's first eight columns over lane 0's row's last eight, stored
    # in lane 0's last iteration, which the program ordered the other way.
    with pytest.raises(exc.BackendUnsupported, match="lanes' passes interleave"):
        _generate(
            _store_flattened_rows_overlapping,
            (torch.empty((6, 250)), torch.empty((6 * 250,))),
            **_DEVICE_LOOP_COLUMNS_CONFIG,
        )


def test_overlapping_flattened_store_per_thread_closes_the_device_loop_body() -> None:
    # One row per thread: thread r + 1's iteration 0 and thread r's last
    # iteration store one element, ordered by the barrier closing the body.
    code = _generate(
        _store_flattened_rows_overlapping,
        (torch.empty((6, 250)), torch.empty((6 * 250,))),
        **_DEVICE_LOOP_ROWS_PER_THREAD_CONFIG,
    )
    function = _kernel_function(code)
    (device_loop,) = _loops(function, "tile_offset_")
    assert _barrier_positions(device_loop.body) == [len(device_loop.body) - 1], code


@helion.kernel(backend="cute", static_shapes=False, autotune_effort="none")
def _store_flattened_rows_overlapping_dynamic(
    v: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    # The overlapping store with dynamic shapes: the stride is a size the
    # host unpacked and passed to the kernel.
    m, n = v.shape
    for tile0 in hl.tile(m):
        for tile1 in hl.tile(n):
            out[tile0.index[:, None] * (n - 8) + tile1.index[None, :]] = v[tile0, tile1]
    return out


def test_dynamic_overlapping_flattened_store_rejects_the_config() -> None:
    # The stride is a kernel argument, one uniform value (the host's
    # unpacking of the shape defines nothing the body reads), so the store
    # is paired with itself and the fold found, rather than left unmodelled
    # behind an unknown value and accepted.
    with pytest.raises(exc.BackendUnsupported, match="lanes' passes interleave"):
        _generate(
            _store_flattened_rows_overlapping_dynamic,
            (torch.empty((6, 250)), torch.empty((6 * 250,))),
            **_DEVICE_LOOP_COLUMNS_CONFIG,
        )


def test_dynamic_overlapping_flattened_store_per_thread_closes_the_device_loop_body() -> (
    None
):
    code = _generate(
        _store_flattened_rows_overlapping_dynamic,
        (torch.empty((6, 250)), torch.empty((6 * 250,))),
        **_DEVICE_LOOP_ROWS_PER_THREAD_CONFIG,
    )
    function = _kernel_function(code)
    (device_loop,) = _loops(function, "tile_offset_")
    assert _barrier_positions(device_loop.body) == [len(device_loop.body) - 1], code


def _root_body_kinds(body: str) -> list[str]:
    """The kinds of a root body's statements after the pass: no lane loops, 128 threads."""
    items: list[ast.AST | LanePlacement] = list(ast.parse(body).body)
    add_thread_barriers(
        items,
        [],
        rename_groups={},
        axis_sizes={0: 128},
        definitions=[],
        masks=frozenset(),
    )
    return _kinds(items)


_EPILOGUE_FRAGMENT_SIZING = """\
if True:
    view = cute.group_modes(partition, 3, cute.rank(partition))
    fragment = cute.make_rmem_tensor(view[None, None, None, 0].shape, cutlass.Float32)
    common = cute.max_common_layout(fragment.layout, view[None, None, None, 0].layout)
    bits = min(view.iterator.alignment * 8, cute.size(common) * 16, 256)
    for subtile in cutlass.range(4, unroll_full=True):
        if active:
            piece = view[None, None, None, cutlass.Int32(subtile)]
            cute.copy(atom, fragment, piece)
"""


def test_metadata_queries_of_a_tensor_view_are_no_accesses() -> None:
    # A tcgen05 epilogue sizes its register fragment and its copy atom from
    # a slice of the per-thread output partition: ``view[...].shape``,
    # ``view[...].layout`` and ``view.iterator.alignment`` read no element,
    # so the calls around them, unknown to the pass, touch no tensor and the
    # branch holds no pair to order.
    assert _root_body_kinds(_EPILOGUE_FRAGMENT_SIZING) == ["stmt"]


@pytest.mark.parametrize(
    "array",
    ["make_rmem_tensor_like(part)", "make_fragment_like(part, cutlass.Float32)"],
)
def test_a_register_array_shaped_like_a_tensor_is_the_threads_own(array: str) -> None:
    # An MMA copies its operand to registers under a test of the thread.
    body = """\
if cutlass.Int32(cute.arch.thread_idx()[0]) < 2:
    regs = cute.ARRAY
    for _i in range(cute.size(regs)):
        regs[_i] = part[_i]
    total = regs[0] + regs[1]
"""
    assert _root_body_kinds(body.replace("ARRAY", array)) == ["stmt"]


def test_pointer_inside_an_unknown_call_in_a_branch_rejects_the_config() -> None:
    # The tensor's pointer handed to such a call is an access of unknown
    # effects, racing the per-thread load beside it where no barrier can be
    # placed.
    with pytest.raises(exc.BackendUnsupported, match="inside a branch"):
        _root_body_kinds(
            "if True:\n"
            "    v = view[cutlass.Int32(cute.arch.thread_idx()[0])]\n"
            "    bits = min(view.iterator.toint(), 8)\n"
        )


_GATHERED_ROWS = (
    "row = start + cutlass.Int64(indices_0)\n"
    f"v = {_pointer('x', 'row * 256 + indices_2')}.load()\n"
    f"{_pointer('x', 'row * 256 + indices_2')}.store(v + 1.0)\n"
)
_BLOCK_INDEX = "pid = cutlass.Int32(cute.arch.block_idx()[0])\n"
_UNIFORM_START = _BLOCK_INDEX + f"start = {_pointer('offsets', 'pid')}.load()\n"


@pytest.mark.parametrize(
    ("definitions", "accepted"),
    [
        pytest.param(_UNIFORM_START, True, id="block_index"),
        pytest.param(
            _BLOCK_INDEX + f"start = {_pointer('offsets', 'pid')}.load() "
            "if cutlass.Int32(pid) < 4 else cutlass.Int64(0)\n",
            True,
            id="masked_by_the_block_index",
        ),
        pytest.param(
            _BLOCK_INDEX
            + f"start = {_pointer('offsets', 'pid + cutlass.Int32(cute.arch.thread_idx()[0])')}.load()\n",
            False,
            id="per_thread_address",
        ),
        pytest.param(
            _BLOCK_INDEX + f"start = {_pointer('offsets', 'pid')}.load() "
            "if cutlass.Int32(cute.arch.thread_idx()[0]) < 4 else cutlass.Int64(0)\n",
            False,
            id="masked_per_thread",
        ),
        pytest.param(
            _UNIFORM_START + f"{_pointer('offsets', 'pid')}.store(c)\n",
            False,
            id="written_tensor",
        ),
        pytest.param(
            _BLOCK_INDEX
            + "carry = cute.make_rmem_tensor(cute.make_layout((4,)), cutlass.Int64)\n"
            + f"start = {_pointer('carry', '0')}.load()\n",
            False,
            id="register_tensor",
        ),
        pytest.param(
            _BLOCK_INDEX + "shared = cute.make_tensor("
            "cute.arch.alloc_smem(cutlass.Int64, 4), cute.make_layout((4,)))\n"
            + f"start = {_pointer('shared', '0')}.load()\n",
            False,
            id="tensor_made_in_view",
        ),
    ],
)
def test_uniform_load_around_the_nest_is_one_value_for_the_lanes(
    definitions: str, accepted: bool
) -> None:
    # Rows gathered through a segment's start (a jagged batch): the device
    # loop's load and store of ``x[256 (start + row) + column]`` under the
    # row lanes are one lane's, the column staying below the row stride,
    # when the start is one value for every lane and thread, which it is
    # when the block's index loads it from a kernel argument nothing in
    # view writes (under a uniform mask or none).  Loaded per thread, masked
    # per thread, from a tensor the kernel also stores to, from a thread's
    # own register tensor or from a tensor made in view (some thread's
    # fill), the start may be any row's and the lanes' passes interleave.
    if accepted:
        assert _repeated_loop_nest(
            _GATHERED_ROWS, (), {"_BLOCK_SIZE_2": 64}, definitions
        ) == ["stmt"]
    else:
        with pytest.raises(exc.BackendUnsupported, match="lanes' passes interleave"):
            _repeated_loop_nest(_GATHERED_ROWS, (), {"_BLOCK_SIZE_2": 64}, definitions)


_GATHERED_ROWS_DYNAMIC = (
    "row = start + cutlass.Int64(indices_0)\n"
    "mask_2 = cutlass.Int32(cute.arch.thread_idx()[0]) < 64 and indices_2 < K\n"
    "if mask_2:\n"
    f"    v = {_pointer('x', 'row * K + indices_2')}.load()\n"
    f"    {_pointer('x', 'row * K + indices_2')}.store(v + 1.0)\n"
)


def test_uniform_start_rows_with_a_dynamic_stride_are_one_lanes() -> None:
    # The jagged batch with dynamic shapes: the row stride ``K`` is a kernel
    # argument, the column tile's mask bounds the column below it and the
    # segment's start is one value for every lane and thread, so ``K *
    # (start + row) + column`` is one lane's row and the loop needs no
    # split.  Loaded per thread, the start may be any row's.
    assert _repeated_loop_nest(
        _GATHERED_ROWS_DYNAMIC, (), {"_BLOCK_SIZE_2": 64}, _UNIFORM_START
    ) == ["stmt"]
    per_thread = _BLOCK_INDEX + (
        f"start = {_pointer('offsets', 'pid + cutlass.Int32(cute.arch.thread_idx()[0])')}"
        ".load()\n"
    )
    with pytest.raises(exc.BackendUnsupported, match="lanes' passes interleave"):
        _repeated_loop_nest(
            _GATHERED_ROWS_DYNAMIC, (), {"_BLOCK_SIZE_2": 64}, per_thread
        )


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _increment_segment_rows(
    offsets: torch.Tensor, v: torch.Tensor, x: torch.Tensor
) -> torch.Tensor:
    # Block b's rows begin at offsets[b], one value every thread and lane of
    # the block loads alike; its rows are updated in place through the
    # flattened address, one lane's row each.
    rows, n = v.shape
    for b in hl.grid(offsets.size(0)):
        start = offsets[b]
        for tile_r in hl.tile(rows):
            for tile_c in hl.tile(n):
                index = (start + tile_r.index)[:, None] * n + tile_c.index[None, :]
                x[index] = x[index] + v[tile_r, tile_c]
    return x


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _increment_gathered_rows(
    offsets: torch.Tensor, v: torch.Tensor, x: torch.Tensor
) -> torch.Tensor:
    # Each row's place is gathered per row: two lanes' rows may be one.
    rows, n = v.shape
    for tile_r in hl.tile(rows):
        places = offsets[tile_r]
        for tile_c in hl.tile(n):
            index = places[:, None] * n + tile_c.index[None, :]
            x[index] = x[index] + v[tile_r, tile_c]
    return x


_SEGMENT_ARGS = (
    torch.zeros(3, dtype=torch.int32),
    torch.empty((8, 128)),
    torch.empty((24 * 128,)),
)


def test_segment_rows_through_a_uniform_start_need_no_barrier() -> None:
    # The segment's start is loaded by the block's index from a tensor the
    # kernel never writes: one value for every lane and thread, so the rows
    # ``start + r`` are one lane's each and the in-place update through the
    # flattened address needs neither a barrier nor a split of the loop.
    code = _generate(
        _increment_segment_rows, _SEGMENT_ARGS, **_DEVICE_LOOP_COLUMNS_CONFIG
    )
    assert not _barriers(_kernel_function(code)), code


@helion.kernel(backend="cute", static_shapes=False, autotune_effort="none")
def _store_segment_rows_dynamic(
    offsets: torch.Tensor, v: torch.Tensor, x: torch.Tensor
) -> torch.Tensor:
    # The jagged kernels' form with dynamic shapes: the row stride is a size
    # the host unpacked and passed to the kernel, one uniform value, and
    # the rows are stored through the flattened address.
    rows, n = v.shape
    for b in hl.grid(offsets.size(0)):
        start = offsets[b]
        for tile_r in hl.tile(rows):
            for tile_c in hl.tile(n):
                index = (start + tile_r.index)[:, None] * n + tile_c.index[None, :]
                x[index] = v[tile_r, tile_c]
    return x


def test_segment_rows_with_a_dynamic_stride_need_no_barrier() -> None:
    # The column tile's mask bounds the column below the row stride ``n``,
    # a kernel argument the proof takes as a radix, so the rows ``start +
    # r`` are one lane's each whatever value ``n`` has: no barrier and no
    # split of the column loop.
    code = _generate(
        _store_segment_rows_dynamic, _SEGMENT_ARGS, **_DEVICE_LOOP_COLUMNS_CONFIG
    )
    assert not _barriers(_kernel_function(code)), code


@helion.kernel(backend="cute", static_shapes=False, autotune_effort="none")
def _store_segment_rows_under_the_column_loop(
    offsets: torch.Tensor, v: torch.Tensor, x: torch.Tensor
) -> torch.Tensor:
    # The jagged layer norm's form: the columns are the outer loop (lanes
    # over threads), the segment's rows the inner device loop, and the
    # column tile's mask reads the outer loop's offset and lane.
    rows, n = v.shape
    for b in hl.grid(offsets.size(0)):
        start = offsets[b]
        for tile_c in hl.tile(n):
            for tile_r in hl.tile(rows):
                index = (start + tile_r.index)[:, None] * n + tile_c.index[None, :]
                x[index] = v[tile_r, tile_c]
    return x


# The columns (block 0) two lanes over 64 threads, the rows (block 1) two
# lanes over two threads.
_COLUMN_LOOP_OUTSIDE_CONFIG = {
    "block_sizes": [128, 4],
    "num_threads": [64, 2],
    "cute_vector_widths": [1, 1],
}


def test_segment_rows_under_the_column_loop_need_no_barrier() -> None:
    # The inner row loop's store is bounded by the outer column tile's mask,
    # which reads the outer loop's offset and lane variable: the barrier
    # pass of the inner body knows them as the loops around it (nonnegative,
    # one value each throughout the body), so the mask bounds the column
    # below the stride ``n`` and the inner body needs no closing barrier.
    code = _generate(
        _store_segment_rows_under_the_column_loop,
        _SEGMENT_ARGS,
        **_COLUMN_LOOP_OUTSIDE_CONFIG,
    )
    assert not _barriers(_kernel_function(code)), code


def test_gathered_rows_in_a_repeated_device_loop_reject_the_config() -> None:
    # Gathered per row, two lanes' rows may be one element's, in an order
    # the lanes' passes over the column loop interleave.
    with pytest.raises(exc.BackendUnsupported, match="lanes' passes interleave"):
        _generate(
            _increment_gathered_rows,
            (torch.zeros(8, dtype=torch.int64), *_SEGMENT_ARGS[1:]),
            **_DEVICE_LOOP_COLUMNS_CONFIG,
        )


_OUTER_COLUMN = "indices_2 = cutlass.Int32(cute.arch.thread_idx()[0])\n"
_STRIDE_250_STORE = (
    f"if mask_2:\n    {_pointer('x', 'indices_0 * 250 + indices_2')}.store(c)\n"
)


@pytest.mark.parametrize(
    ("definitions", "body", "accepted"),
    [
        pytest.param(
            "", f"mask_2 = indices_2 < 250\n{_STRIDE_250_STORE}", True, id="own_mask"
        ),
        pytest.param(
            f"{_OUTER_COLUMN}mask_2 = indices_2 < 250\n",
            _STRIDE_250_STORE,
            False,
            id="outer_mask",
        ),
        pytest.param(
            f"{_OUTER_COLUMN}outer_column = indices_2\nmask_2 = outer_column < 250\n",
            _STRIDE_250_STORE,
            False,
            id="outer_mask_through_a_chain",
        ),
    ],
)
def test_a_mask_the_nest_defines_bounds_the_outer_index_not_the_loops(
    definitions: str, body: str, accepted: bool
) -> None:
    # ``mask_2 = indices_2 < 250`` around the loop reads the outer ``indices_2
    # = tid`` (always true there); the loop's own ``indices_2 = tile_offset_2
    # + tid`` runs to 256, so the flattened store with stride 250 reaches the
    # next row's first columns.  The conjunct is read as its definitions
    # left it and bounds nothing of the loop's index: the loop is rejected
    # like an unmasked one.  Its own mask over its own index bounds the
    # store to one row.
    if accepted:
        assert _repeated_loop_nest(body, (), {"_BLOCK_SIZE_2": 64}, definitions) == [
            "stmt"
        ]
    else:
        with pytest.raises(
            helion.exc.BackendUnsupported, match="repeated whole once per lane_0"
        ):
            _repeated_loop_nest(body, (), {"_BLOCK_SIZE_2": 64}, definitions)


@pytest.mark.parametrize(
    ("inner_mask", "expected"),
    [(True, ["stmt"]), (False, ["stmt", "sync"])],
    ids=["own_mask", "outer_mask"],
)
def test_a_mask_the_nest_defines_bounds_nothing_across_the_outer_iterations(
    inner_mask: bool, expected: list[str]
) -> None:
    # The same mask over an outer ``indices_2``, read inside an inner device
    # loop that redefines the name, checked across the iterations of the
    # enclosing row loop (two rows per iteration on two threads): the
    # flattened stores of stride 250 reach the next row, so the inner body
    # closes with a barrier unless the mask is the inner loop's own.
    header = _loop_header(
        "for tile_offset_1 in range(cutlass.Int32(0), cutlass.Int32(1024), cutlass.Int32(2))"
    )
    mask = "    mask_2 = indices_2 < 250\n" if inner_mask else ""
    items: list[ast.AST | LanePlacement] = list(
        ast.parse(
            "for tile_offset_2 in range(cutlass.Int32(0), cutlass.Int32(256), cutlass.Int32(64)):\n"
            "    indices_2 = tile_offset_2 + cutlass.Int32(cute.arch.thread_idx()[0])\n"
            f"{mask}"
            f"    if mask_2:\n        {_pointer('x', 'indices_0 * 250 + indices_2')}.store(v)\n"
        ).body
    )
    add_thread_barriers(
        items,
        [],
        rename_groups={},
        axis_sizes={0: 64, 1: 2},
        definitions=ast.parse(
            "indices_0 = tile_offset_1 + cutlass.Int32(cute.arch.thread_idx()[1])\n"
            f"{_OUTER_COLUMN}mask_2 = indices_2 < 250\n"
        ).body,
        masks=frozenset(),
        loop_variables=frozenset({"tile_offset_1"}),
        loop_body=items,
        loop_headers=[header],
    )
    assert _kinds(items) == expected, _kinds(items)


_NEXT_COLUMN_LOAD = f"{_pointer('x', 'indices_0 * 250 + indices_2 + 1')}.load()"


@pytest.mark.parametrize(
    "body",
    [
        pytest.param(
            f"mask_2 = indices_2 < 250\nif mask_2 and {_NEXT_COLUMN_LOAD} > 0.0:\n"
            f"    {_pointer('x', 'indices_0 * 250 + indices_2')}.store(c)\n",
            id="branch_test",
        ),
        pytest.param(
            f"mask_2 = indices_2 < 250\nwhile {_NEXT_COLUMN_LOAD} > 0.0:\n"
            + textwrap.indent(_STRIDE_250_STORE, "    "),
            id="while_test",
        ),
        pytest.param(
            f"mask_2 = indices_2 < 250\nfor q in range(cutlass.Int32({_NEXT_COLUMN_LOAD})):\n"
            + textwrap.indent(_STRIDE_250_STORE, "    "),
            id="loop_header",
        ),
    ],
)
def test_a_load_in_a_test_or_header_beside_a_store_of_its_tensor_is_rejected(
    body: str,
) -> None:
    # The next column's element, which the next lane stores, read in a
    # branch's test, a while's test or a loop's header: no body statement
    # holds the load, so the pairs over the body never see it; the loop is
    # rejected like one reading it in a statement.
    with pytest.raises(
        helion.exc.BackendUnsupported, match="in a branch test or a loop header"
    ):
        _repeated_loop_nest(body, (), {"_BLOCK_SIZE_2": 64})


def test_a_load_of_another_tensor_in_the_test_leaves_the_store_alone() -> None:
    body = (
        f"mask_2 = indices_2 < 250\n"
        f"if mask_2 and {_pointer('y', 'indices_0 * 250 + indices_2 + 1')}.load() > 0.0:\n"
        f"    {_pointer('x', 'indices_0 * 250 + indices_2')}.store(c)\n"
    )
    assert _repeated_loop_nest(body, (), {"_BLOCK_SIZE_2": 64}) == ["stmt"]


# --------------------------------------------------------------------------
# A full-slice store beside a reduction over the row
# --------------------------------------------------------------------------


def _row_sum_then_zero_rows_fn(
    o: torch.Tensor, do: torch.Tensor, dq: torch.Tensor
) -> torch.Tensor:
    """The attention backward's preprocess shape: ``delta = sum(o * do)`` over
    the value head dim beside a full-slice zero of the query gradient's rows
    (another head dim, or the same one)."""
    B, H, M, _ = o.size()
    D = dq.size(-1)
    delta = torch.empty((B, H, M), dtype=torch.float32, device=o.device)
    for tile_b, tile_h, tile_m in hl.tile([B, H, M]):
        o_rows = o[tile_b, tile_h, tile_m, :].to(torch.float32)
        do_rows = do[tile_b, tile_h, tile_m, :].to(torch.float32)
        delta[tile_b, tile_h, tile_m] = torch.sum(o_rows * do_rows, dim=-1)
        dq[tile_b, tile_h, tile_m, :] = hl.zeros(
            [tile_b, tile_h, tile_m, D], dtype=dq.dtype
        )
    return delta


def _row_sum_then_fill_rows_fn(
    o: torch.Tensor, do: torch.Tensor, dq: torch.Tensor
) -> torch.Tensor:
    B, H, M, _ = o.size()
    D = dq.size(-1)
    delta = torch.empty((B, H, M), dtype=torch.float32, device=o.device)
    for tile_b, tile_h, tile_m in hl.tile([B, H, M]):
        o_rows = o[tile_b, tile_h, tile_m, :].to(torch.float32)
        do_rows = do[tile_b, tile_h, tile_m, :].to(torch.float32)
        delta[tile_b, tile_h, tile_m] = torch.sum(o_rows * do_rows, dim=-1)
        dq[tile_b, tile_h, tile_m, :] = hl.full(
            [tile_b, tile_h, tile_m, D], 1.0, dtype=dq.dtype
        )
    return delta


def _row_sum_then_scalar_rows_fn(
    o: torch.Tensor, do: torch.Tensor, dq: torch.Tensor
) -> torch.Tensor:
    B, H, M, _ = o.size()
    delta = torch.empty((B, H, M), dtype=torch.float32, device=o.device)
    for tile_b, tile_h, tile_m in hl.tile([B, H, M]):
        o_rows = o[tile_b, tile_h, tile_m, :].to(torch.float32)
        do_rows = do[tile_b, tile_h, tile_m, :].to(torch.float32)
        delta[tile_b, tile_h, tile_m] = torch.sum(o_rows * do_rows, dim=-1)
        dq[tile_b, tile_h, tile_m, :] = 0.0
    return delta


def _row_sum_then_rowvec_rows_fn(
    o: torch.Tensor, do: torch.Tensor, row: torch.Tensor, dq: torch.Tensor
) -> torch.Tensor:
    B, H, M, _ = o.size()
    D = dq.size(-1)
    delta = torch.empty((B, H, M), dtype=torch.float32, device=o.device)
    for tile_b, tile_h, tile_m in hl.tile([B, H, M]):
        o_rows = o[tile_b, tile_h, tile_m, :].to(torch.float32)
        do_rows = do[tile_b, tile_h, tile_m, :].to(torch.float32)
        delta[tile_b, tile_h, tile_m] = torch.sum(o_rows * do_rows, dim=-1)
        dq[tile_b, tile_h, tile_m, :] = row[None, None, None, :] + hl.zeros(
            [tile_b, tile_h, tile_m, D], dtype=dq.dtype
        )
    return delta


def _row_sum_then_zero_flagged_rows_fn(
    o: torch.Tensor, do: torch.Tensor, flag: torch.Tensor, dq: torch.Tensor
) -> torch.Tensor:
    """The masked form: only the rows ``flag`` marks are zeroed (the rows no
    KV block adds into, in the backward preprocess)."""
    B, H, M, _ = o.size()
    D = dq.size(-1)
    delta = torch.empty((B, H, M), dtype=torch.float32, device=o.device)
    for tile_b, tile_h, tile_m in hl.tile([B, H, M]):
        o_rows = o[tile_b, tile_h, tile_m, :].to(torch.float32)
        do_rows = do[tile_b, tile_h, tile_m, :].to(torch.float32)
        delta[tile_b, tile_h, tile_m] = torch.sum(o_rows * do_rows, dim=-1)
        absent = flag[tile_b, tile_h, tile_m] != 0
        hl.store(
            dq,
            [tile_b, tile_h, tile_m, slice(None)],
            hl.zeros([tile_b, tile_h, tile_m, D], dtype=dq.dtype),
            extra_mask=absent[:, :, :, None],
        )
    return delta


_ROW_SUM_STORE_FNS = {
    "zeros": _row_sum_then_zero_rows_fn,
    "ones": _row_sum_then_fill_rows_fn,
    "scalar": _row_sum_then_scalar_rows_fn,
    "rowvec": _row_sum_then_rowvec_rows_fn,
    "masked": _row_sum_then_zero_flagged_rows_fn,
}
_ROW_SUM_SHAPE = (2, 2, 256)


def _row_sum_store_kernel(variant: str, backend: str = "cute") -> object:
    return helion.kernel(
        _ROW_SUM_STORE_FNS[variant],
        backend=backend,
        static_shapes=True,
        autotune_effort="none",
    )


def _row_sum_store_args(
    variant: str,
    d: int,
    dv: int,
    device: str = "cpu",
    shape: tuple[int, int, int] = _ROW_SUM_SHAPE,
) -> tuple[torch.Tensor, ...]:
    """``(o, do, [row | flag], dq)`` for one variant (``dq`` in the returned
    tuple's last slot); ``shape`` is ``(B, H, M)``."""
    b, h, m = shape
    o = torch.empty((b, h, m, dv), dtype=torch.bfloat16, device=device)
    do = torch.empty((b, h, m, dv), dtype=torch.bfloat16, device=device)
    dq = torch.empty((b, h, m, d), dtype=torch.float32, device=device)
    if variant == "rowvec":
        return (o, do, torch.empty((d,), dtype=torch.float32, device=device), dq)
    if variant == "masked":
        return (o, do, torch.empty((b, h, m), dtype=torch.int32, device=device), dq)
    return (o, do, dq)


def _row_sum_store_config(
    bound: object, *, rolled: int | None = None, pid_type: str | None = None
) -> dict[str, object]:
    """The default config, its reduction loops rolled to ``rolled``-lane chunks
    when given (64 is the resolver's own choice at head dim 128), under the
    persistent grid ``pid_type`` when given."""
    config = dict(bound.config_spec.default_config().config)  # pyrefly: ignore [missing-attribute]
    if rolled is not None:
        loops = config.get("reduction_loops")
        if isinstance(loops, list) and loops:
            config["reduction_loops"] = [rolled] * len(loops)
    if pid_type is not None:
        config["pid_type"] = pid_type
    return config


def _row_sum_render(
    variant: str,
    d: int,
    dv: int,
    *,
    rolled: int | None = None,
    shape: tuple[int, int, int] = _ROW_SUM_SHAPE,
    pid_type: str | None = None,
) -> str:
    args = _row_sum_store_args(variant, d, dv, shape=shape)
    with mock_cuda_unavailable():
        bound = cpu_bind(_row_sum_store_kernel(variant), args)
        config = _row_sum_store_config(bound, rolled=rolled, pid_type=pid_type)
        return bound.to_code(helion.Config(**config))


def _enclosing_body(function: ast.FunctionDef, loop: ast.For) -> list[ast.AST]:
    for node in ast.walk(function):
        body = getattr(node, "body", None)
        if isinstance(body, list) and loop in body:
            return body
    raise AssertionError(ast.unparse(loop))


@pytest.mark.parametrize("variant", ["zeros", "ones", "masked"])
@pytest.mark.parametrize(("extent", "chunk"), [(128, 64), (128, 32), (64, 32)])
def test_full_slice_store_over_a_rolled_reductions_extent_takes_a_chunk_lane_loop(
    variant: str, extent: int, chunk: int
) -> None:
    """``dq[..., :] = zeros`` beside ``sum(o * do)`` at the same head dim: the
    slice's block is the reduction's, which the rolled strategy walks in
    chunks inside ``for roffset``.  For these power-of-two extents the store
    is neither emitted inside that loop nor given a replay of it, so outside
    it the block had no coordinate ("indexing dimension is not active in
    this scope"); a chunk lane loop with the reduction's thread geometry now
    stands in for it, and the distribution places only the store (and what
    it reads) inside it, the reduction's loop once outside."""
    code = _row_sum_render(variant, extent, extent, rolled=chunk)
    function = _kernel_function(code)
    (rolled,) = _loops(function, "roffset_")
    (replica,) = _loops(function, "synthetic_lane_")
    match = re.search(
        r"rindex_lane_(\d+) = cutlass\.Int32\(cute\.arch\.thread_idx\(\)\[0\]\)"
        r" \+ cutlass\.Int32\(synthetic_lane_(\d+)\) \* (\d+)",
        code,
    )
    assert match is not None, code
    assert match.group(1) == match.group(2)
    threads = int(match.group(3))
    assert extent % threads == 0 and "rmask_lane_" not in code
    assert f"range({extent // threads})" in ast.unparse(replica.iter)
    assert f"rindex_lane_{match.group(1)}" in ast.unparse(replica)
    assert _accesses(rolled, "o") and not _accesses(rolled, "dq")
    assert _accesses(replica, "dq") and not _accesses(replica, "o")
    assert not _loops(replica, "roffset_") and not _loops(rolled, "synthetic_lane_")
    body = _enclosing_body(function, rolled)
    assert replica in body and body.index(rolled) < body.index(replica)


@pytest.mark.parametrize("variant", sorted(_ROW_SUM_STORE_FNS))
@pytest.mark.parametrize("extent", [80, 96, 128, 192])
def test_full_slice_store_over_a_rolled_reductions_extent_never_repeats_the_sum(
    variant: str, extent: int
) -> None:
    """Whichever form the store takes beside the rolled reduction of its own
    extent (inside the reduction's loop, a replay of that loop, or the chunk
    lane loop above), the accumulation runs once: no ``for roffset`` loop
    that accumulates sits inside a synthetic lane loop."""
    code = _row_sum_render(variant, extent, extent, rolled=64)
    function = _kernel_function(code)
    for lane in _loops(function, "synthetic_lane_"):
        for rolled in _loops(lane, "roffset_"):
            assert "sum_1_acc = sum_1_acc" not in ast.unparse(rolled), code
    assert any(_accesses(loop, "dq") for loop in _loops(function, "")), code


@pytest.mark.parametrize("variant", sorted(_ROW_SUM_STORE_FNS))
@pytest.mark.parametrize(("d", "dv"), [(16, 128), (64, 128), (192, 128)])
def test_full_slice_store_beside_a_rolled_reduction_of_another_extent_shares_its_threads(
    variant: str, d: int, dv: int
) -> None:
    """A store over D next to a rolled reduction over Dv: the store's block
    indexes the reduction's 64-thread axis (``plan_axis_partner``) instead of
    being repeated by each of those threads, masked past D, a D wider than
    the threads walked in synthetic lanes; the reduction's ``for roffset``
    loop runs once outside them.  The masked form used to abandon the
    placement: the mask's flag load was ordered after the shared-memory
    reduce helper (pinned, so inside the lanes) yet needed by the store
    inside.  The helper is placed by its operands now, so the flag is loaded
    once, before the store's lanes."""
    code = _row_sum_render(variant, d, dv)
    function = _kernel_function(code)
    (rolled,) = _loops(function, "roffset_")
    assert "rindex_3 = roffset_3 + cutlass.Int32(cute.arch.thread_idx()[0])" in code
    assert "block=(64, 2, 2)" in code
    lanes = _loops(function, "synthetic_lane_")
    assert all(not _loops(lane, "roffset_") for lane in lanes)
    assert not _loops(rolled, "synthetic_lane_") and not _accesses(rolled, "dq")
    index = "indices_4 = cutlass.Int32(cute.arch.thread_idx()[0])"
    if d > 64:
        (lane,) = lanes
        assert f"{index} + cutlass.Int32(synthetic_lane_4) * 64\n" in code
        assert _accesses(lane, "dq") and not _accesses(lane, "flag"), code
        # A block indexing its partner's axis walks D's live lanes on the
        # partner's threads (192 / 64), its padded fourth dropped
        # (``plan_synthetic_lanes``).
        assert ast.unparse(lane.iter) == "range(3)", code
    else:
        assert not lanes and f"{index}\n" in code, code
    # The mask comes from D's power-of-two padding: only D = 64, which the 64
    # threads cover without padding, drops it (D = 192's 3 lanes keep it).
    assert ("mask_4 = indices_4 < " in code) == (d != 64)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _rms_norm_rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Gemma 3 / Qwen 3 QK-norm before RoPE: RMSNorm over the row, then
    rotate_half's two half rows, a full slice no reduction reduces."""
    m, d = x.shape
    half = d // 2
    out = torch.empty_like(x)
    for tile_m in hl.tile(m):
        row = x[tile_m, :].to(torch.float32)
        rstd = torch.rsqrt(torch.mean(row * row, dim=-1, keepdim=True) + 1e-6)
        lo = x[tile_m, :half].to(torch.float32) * rstd
        hi = x[tile_m, half:].to(torch.float32) * rstd
        out[tile_m, :half] = (-hi).to(out.dtype)
        out[tile_m, half:] = lo.to(out.dtype)
    return out


def _rotate_half_reference(x: torch.Tensor) -> torch.Tensor:
    rows = x.float()
    normed = rows * torch.rsqrt(rows.pow(2).mean(-1, keepdim=True) + 1e-6)
    half = x.size(1) // 2
    return torch.cat([-normed[:, half:], normed[:, :half]], dim=-1).to(x.dtype)


_HALF_ROW_CONFIGS = [
    # A rolled row on 64 threads: two half-row lanes per thread.
    ({"block_sizes": [16], "reduction_loops": [64]}, (64, 16, 1), 2),
    # A persistent row on 256 threads: the upper 128 skip the half rows.
    ({"block_sizes": [1], "reduction_loops": [None]}, (256, 1, 1), 0),
]


@pytest.mark.parametrize(("config", "block", "half_lanes"), _HALF_ROW_CONFIGS)
def test_half_rows_beside_a_row_reduction_run_once_on_its_threads(
    config: dict[str, object], block: tuple[int, int, int], half_lanes: int
) -> None:
    """The half dim (block 2) claimed a thread axis of its own, or none once
    the row and the tile filled the CTA: each thread of the row reduction's
    axis repeated every load and store of rotate_half, in a lane loop that
    also held the row's shared-memory reduce (pinned there), which ran once
    per lane.  The half rows now index the reduction's thread axis
    (``plan_axis_partner``) and the reduce, whose operand reads no lane, runs
    once before them.  There are as many rows as half-row elements: the
    argument ``x`` is no tile value holding both the half rows and the row
    (its extents matched theirs and kept the old layout)."""
    code = _generate(
        _rms_norm_rotate_half,
        (torch.empty((128, 256), dtype=torch.bfloat16),),
        **config,
    )
    function = _kernel_function(code)
    assert f"block={block}" in code
    (reduce,) = [
        stmt
        for stmt in ast.walk(function)
        if isinstance(stmt, ast.Assign)
        and "_cute_grouped_reduce_shared_two_stage(" in ast.unparse(stmt.value)
    ]
    assert reduce in function.body, code
    index = "indices_2 = cutlass.Int32(cute.arch.thread_idx()[0])"
    if half_lanes:
        (lane,) = _loops(function, "synthetic_lane_2")
        assert ast.unparse(lane.iter) == f"range({half_lanes})"
        assert f"{index} + cutlass.Int32(synthetic_lane_2) * 64\n" in code
        assert function.body.index(reduce) < function.body.index(lane)
        assert "mask_2" not in code
    else:
        assert not _loops(function, "synthetic_lane_")
        assert f"{index}\n    mask_2 = indices_2 < 128\n" in code, code


@pytest.mark.cuda
@skipIfNotCUDA()
@pytest.mark.parametrize(("config", "block", "half_lanes"), _HALF_ROW_CONFIGS)
def test_half_rows_beside_a_row_reduction_match_the_reference(
    config: dict[str, object], block: tuple[int, int, int], half_lanes: int
) -> None:
    torch.manual_seed(0)
    x = torch.randn(128, 256, dtype=torch.bfloat16, device=DEVICE)
    code, out = code_and_output(_rms_norm_rotate_half, (x,), **config)
    assert f"block={block}" in code
    torch.testing.assert_close(out, _rotate_half_reference(x), rtol=1e-2, atol=1e-2)


_rms_norm_rotate_half_dynamic = helion.kernel(
    _rms_norm_rotate_half.fn,
    backend="cute",
    static_shapes=False,
    autotune_effort="none",
)


def test_half_rows_of_a_dynamic_row_index_the_reduction_threads() -> None:
    """``:half`` of a dynamic ``d`` holds its bound as a graph node, which
    the planning reads through the node's value (subtracting the node itself
    raised a ``TypeError``): the half rows take the rolled row's 64 threads,
    masked past ``d // 2``."""
    code = _generate(
        _rms_norm_rotate_half_dynamic,
        (torch.empty((64, 256), dtype=torch.bfloat16),),
        block_sizes=[16],
        reduction_loops=[64],
    )
    assert "block=(64, 16, 1)" in code
    assert (
        "indices_2 = cutlass.Int32(cute.arch.thread_idx()[0]) + "
        "cutlass.Int32(synthetic_lane_2) * 64"
    ) in code, code
    # Masked at the half extent, ``min(d, d // 2)`` spelled branch-free.
    assert "mask_2 = indices_2 < d * (d <= d // 2) + d // 2 * (d // 2 < d)" in code


@pytest.mark.cuda
@skipIfNotCUDA()
def test_half_rows_of_a_dynamic_row_match_the_reference() -> None:
    torch.manual_seed(0)
    x = torch.randn(37, 192, dtype=torch.bfloat16, device=DEVICE)
    _code, out = code_and_output(
        _rms_norm_rotate_half_dynamic, (x,), block_sizes=[16], reduction_loops=[64]
    )
    torch.testing.assert_close(out, _rotate_half_reference(x), rtol=1e-2, atol=1e-2)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _rms_norm_rotate_half_then_double(
    x: torch.Tensor, y: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """``_rms_norm_rotate_half`` and a second root loop."""
    m, d = x.shape
    half = d // 2
    out = torch.empty_like(x)
    doubled = torch.empty_like(y)
    for tile_m in hl.tile(m):
        row = x[tile_m, :].to(torch.float32)
        rstd = torch.rsqrt(torch.mean(row * row, dim=-1, keepdim=True) + 1e-6)
        lo = x[tile_m, :half].to(torch.float32) * rstd
        hi = x[tile_m, half:].to(torch.float32) * rstd
        out[tile_m, :half] = (-hi).to(out.dtype)
        out[tile_m, half:] = lo.to(out.dtype)
    for tile_n in hl.tile(y.size(0)):
        doubled[tile_n] = y[tile_n] * 2
    return out, doubled


_UNSHARED_HALF_ROWS = [
    # The config spells 32 threads for the half rows, the rolled row has 64.
    pytest.param(
        _rms_norm_rotate_half,
        {"block_sizes": [16], "reduction_loops": [64], "num_threads": [0, 0, 32]},
        id="other_thread_count",
    ),
    # The second root loop is a section of the launch the row never runs in.
    # The row is rolled in chunks of 32: tile_n's 32 threads lower the
    # persistent threshold, so ``[None]`` normalizes to this too.
    pytest.param(
        _rms_norm_rotate_half_then_double,
        {"block_sizes": [1, 32], "reduction_loops": [32]},
        id="two_root_loops",
    ),
]


@pytest.mark.parametrize(("kernel", "config"), _UNSHARED_HALF_ROWS)
def test_half_rows_keep_their_own_threads_beside_a_row_they_may_not_share(
    kernel: object, config: dict[str, object]
) -> None:
    """The half rows index no thread axis of the row reduction where the
    config asks another thread count for them, or where another root loop
    shares the launch (``_reduction_axis_partner``)."""
    args: tuple[torch.Tensor, ...] = (torch.empty((64, 256), dtype=torch.bfloat16),)
    if kernel is _rms_norm_rotate_half_then_double:
        args = (*args, torch.empty(64))
    code = _generate(kernel, args, **config)
    assert "rindex_1 = roffset_1 + cutlass.Int32(cute.arch.thread_idx()[0])" in code
    assert "indices_2 = cutlass.Int32(cute.arch.thread_idx()[0])" not in code, code


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _rms_norm(x: torch.Tensor) -> torch.Tensor:
    m, _ = x.shape
    out = torch.empty_like(x)
    for tile_m in hl.tile(m):
        row = x[tile_m, :].to(torch.float32)
        rstd = torch.rsqrt(torch.mean(row * row, dim=-1, keepdim=True) + 1e-6)
        out[tile_m, :] = (row * rstd).to(out.dtype)
    return out


def _rms_norm_reference(x: torch.Tensor) -> torch.Tensor:
    rows = x.float()
    return (rows * torch.rsqrt(rows.pow(2).mean(-1, keepdim=True) + 1e-6)).to(x.dtype)


# A tile of 8 rows on one thread (num_threads 1), each row rolled over 64
# threads, and a cluster of 16.
_ROWS_PER_THREAD_CLUSTER = {
    "block_sizes": [8],
    "reduction_loops": [64],
    "cute_cluster_n": 16,
}
_ROWS_PER_THREAD_KERNELS = [
    pytest.param(
        _rms_norm_rotate_half,
        [1, 128, 0],
        _rotate_half_reference,
        id="rotate_half",
    ),
    pytest.param(_rms_norm, [1, 128], _rms_norm_reference, id="rms_norm"),
]


@pytest.mark.parametrize(
    ("kernel", "num_threads", "reference"), _ROWS_PER_THREAD_KERNELS
)
def test_rows_walked_by_one_thread_keep_the_cta_reduce_under_a_cluster(
    kernel: object, num_threads: list[int], reference: object
) -> None:
    """Each thread walks the 8 rows of its tile in a per-thread lane loop,
    which repeats the rolled row's finalize, while a cluster exchange's
    single-phase mbarrier admits one round per kernel: the row keeps its
    CTA reduce under ``cute_cluster_n`` (``_maybe_apply_cute_rolled_cluster``)
    instead of a split that left the exchange in that loop, refused ("requires
    the cluster reduce to run exactly once per kernel").  With the half rows
    on the row's axis no sibling thread axis declined the split any more,
    and a plain RMSNorm had no such axis to begin with."""
    code = _generate(
        kernel,
        (torch.empty((256, 256), dtype=torch.bfloat16),),
        num_threads=num_threads,
        **_ROWS_PER_THREAD_CLUSTER,
    )
    function = _kernel_function(code)
    assert "block=(64, 1, 1)" in code
    assert "_cute_grouped_reduce_cluster" not in code
    (rows,) = _loops(function, "lane_0")
    reduces = [
        stmt
        for stmt in rows.body
        if isinstance(stmt, ast.Assign)
        and "_cute_grouped_reduce_shared_two_stage(" in ast.unparse(stmt.value)
    ]
    assert len(reduces) == 1, code
    if kernel is _rms_norm_rotate_half:
        assert (
            "indices_2 = cutlass.Int32(cute.arch.thread_idx()[0]) + "
            "cutlass.Int32(synthetic_lane_2) * 64"
        ) in code, code


@pytest.mark.cuda
@skipIfNotCUDA()
@pytest.mark.parametrize(
    ("kernel", "num_threads", "reference"), _ROWS_PER_THREAD_KERNELS
)
def test_rows_walked_by_one_thread_under_a_cluster_match_the_reference(
    kernel: object, num_threads: list[int], reference: Callable[..., torch.Tensor]
) -> None:
    torch.manual_seed(0)
    x = torch.randn(256, 256, dtype=torch.bfloat16, device=DEVICE)
    _code, out = code_and_output(
        kernel,  # pyrefly: ignore [bad-argument-type]
        (x,),
        num_threads=num_threads,
        **_ROWS_PER_THREAD_CLUSTER,
    )
    torch.testing.assert_close(out, reference(x), rtol=1e-2, atol=1e-2)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _row_gate(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """A wide row of ``y`` scaled by a gate summed over a narrow row of ``x``."""
    out = torch.empty_like(y)
    for tile_m in hl.tile(x.size(0)):
        gate = torch.sigmoid(x[tile_m, :].to(torch.float32).sum(-1, keepdim=True))
        out[tile_m, :] = (y[tile_m, :].to(torch.float32) * gate).to(out.dtype)
    return out


@pytest.mark.parametrize(
    ("width", "axis", "block"), [(4, 1, (4, 8, 32)), (8, 0, (8, 32, 1))]
)
def test_wide_row_takes_a_narrow_reductions_threads_only_when_not_fewer(
    width: int, axis: int, block: tuple[int, int, int]
) -> None:
    """Beside 32 rows of a sum over ``width`` elements, the 4096-wide row of
    ``y`` would take 8 threads of its own.  It indexes the sum's thread axis
    when that has as many (``_reduction_axis_partner``), not the sum's 4:
    a quarter of the CTA's threads ran 1.6x slower, saving only repeats by
    4 adjacent threads that share each load."""
    args = (
        torch.empty((256, width), dtype=torch.bfloat16),
        torch.empty((256, 4096), dtype=torch.bfloat16),
    )
    code = _generate(_row_gate, args, block_sizes=[32])
    assert f"block={block}" in code
    assert (
        f"indices_2 = cutlass.Int32(cute.arch.thread_idx()[{axis}]) + "
        "cutlass.Int32(synthetic_lane_2) * 8\n"
    ) in code, code


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _rms_norm_outer(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Two unreduced slices beside a row reduction, meeting in one value."""
    m, _ = x.shape
    out = torch.empty([m, 64, 32], dtype=torch.float32, device=x.device)
    for tile_m in hl.tile(m):
        row = x[tile_m, :].to(torch.float32)
        rstd = torch.rsqrt(torch.mean(row * row, dim=-1, keepdim=True) + 1e-6)
        a = x[tile_m, :64].to(torch.float32) * rstd
        b = y[tile_m, :32].to(torch.float32)
        out[tile_m, :, :] = a[:, :, None] * b[:, None, :]
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _rms_norm_then_clear(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """Two unreduced slices beside a row reduction, meeting only in a store's
    subscript: the stored value is a scalar."""
    m, _ = x.shape
    rstd = torch.empty([m], dtype=torch.float32, device=x.device)
    for tile_m in hl.tile(m):
        row = x[tile_m, :].to(torch.float32)
        rstd[tile_m] = torch.rsqrt(torch.mean(row * row, dim=-1) + 1e-6)
        out[tile_m, :16, :8] = 0
    return rstd


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _rms_norm_then_clear_buffers(
    x: torch.Tensor, template: torch.Tensor, pointers: torch.Tensor
) -> torch.Tensor:
    """Two unreduced slices beside a row reduction, meeting only in a stack
    tensor store: it spans the pointers' dims, then the subscript's."""
    m, _ = x.shape
    rstd = torch.empty([m], dtype=torch.float32, device=x.device)
    for tile_m in hl.tile(m):
        row = x[tile_m, :].to(torch.float32)
        rstd[tile_m] = torch.rsqrt(torch.mean(row * row, dim=-1) + 1e-6)
        buffers = hl.stacktensor_like(template, pointers[:])
        buffers[:] = 0
    return rstd


def _outer_args(device: str = "cpu") -> tuple[torch.Tensor, ...]:
    return (
        torch.randn((48, 256), dtype=torch.bfloat16, device=device),
        torch.randn((48, 128), dtype=torch.bfloat16, device=device),
    )


def _clear_args(device: str = "cpu") -> tuple[torch.Tensor, ...]:
    return (
        torch.randn((48, 256), dtype=torch.bfloat16, device=device),
        torch.ones((48, 64, 64), device=device),
    )


def _clear_buffers_args(
    buffers: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``_rms_norm_then_clear_buffers``'s arguments clearing each row of
    ``buffers``."""
    pointers = [row.data_ptr() for row in buffers]
    return (
        torch.randn((48, 256), dtype=torch.bfloat16, device=buffers.device),
        torch.empty(buffers.size(1), device=buffers.device),
        torch.tensor(pointers, dtype=torch.uint64, device=buffers.device),
    )


_MEETING_SLICES = [
    pytest.param(_rms_norm_outer, _outer_args, id="value"),
    pytest.param(_rms_norm_then_clear, _clear_args, id="store_subscript"),
]


@pytest.mark.parametrize(
    ("kernel", "make_args"),
    [
        *_MEETING_SLICES,
        pytest.param(
            _rms_norm_then_clear_buffers,
            lambda: _clear_buffers_args(torch.ones(8, 16)),
            id="stack_store",
        ),
    ],
)
def test_slices_meeting_in_a_value_do_not_share_the_reduction_axis(
    kernel: object, make_args: Callable[..., tuple[torch.Tensor, ...]]
) -> None:
    """``a[:, :, None] * b[:, None, :]``, a scalar stored into
    ``out[tile, :16, :8]``, or one stored into a stack tensor's buffers (the
    store spans the 8 pointers and the 16 elements of each) needs every
    coordinate pair of the two slices: the first takes the row reduction's
    thread axis, the second keeps an axis of its own instead of indexing
    the same threads (the stores only cleared their diagonal)."""
    code = _generate(kernel, make_args(), block_sizes=[1], reduction_loops=[None])
    assert "indices_2 = cutlass.Int32(cute.arch.thread_idx()[0])\n" in code, code
    assert (
        "indices_3 = cutlass.Int32(cute.arch.thread_idx()[1]) + "
        "cutlass.Int32(synthetic_lane_3) * 4\n"
    ) in code
    assert "block=(256, 4, 1)" in code


@pytest.mark.cuda
@skipIfNotCUDA()
@pytest.mark.parametrize(("kernel", "make_args"), _MEETING_SLICES)
def test_slices_meeting_in_a_value_match_the_reference(
    kernel: object, make_args: Callable[..., tuple[torch.Tensor, ...]]
) -> None:
    torch.manual_seed(0)
    args = make_args(DEVICE)
    expected_out = args[1].clone()
    _code, out = code_and_output(
        kernel,  # pyrefly: ignore [bad-argument-type]
        args,
        block_sizes=[1],
        reduction_loops=[None],
    )
    rows = args[0].float()
    rstd = torch.rsqrt(rows.pow(2).mean(-1, keepdim=True) + 1e-6)
    if kernel is _rms_norm_outer:
        expected = (rows[:, :64] * rstd)[:, :, None] * args[1][:, :32].float()[:, None]
        torch.testing.assert_close(out, expected, rtol=1e-2, atol=1e-2)
    else:
        torch.testing.assert_close(out, rstd[:, 0], rtol=1e-2, atol=1e-2)
        expected_out[:, :16, :8] = 0
        torch.testing.assert_close(args[1], expected_out)


@pytest.mark.cuda
@skipIfNotCUDA()
def test_stack_store_beside_a_row_reduction_clears_every_buffer() -> None:
    torch.manual_seed(0)
    buffers = torch.ones(8, 16, device=DEVICE)
    args = _clear_buffers_args(buffers)
    _code, rstd = code_and_output(
        _rms_norm_then_clear_buffers, args, block_sizes=[1], reduction_loops=[None]
    )
    rows = args[0].float()
    expected = torch.rsqrt(rows.pow(2).mean(-1) + 1e-6)
    torch.testing.assert_close(rstd, expected, rtol=1e-2, atol=1e-2)
    torch.testing.assert_close(buffers, torch.zeros_like(buffers))


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _rms_norm_scatter_add(
    x: torch.Tensor, indices: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    """Each element of the normalized row added at 16 gathered columns: the
    atomic's subscript spans the indices and its update the row, which meet
    in no other value."""
    m, _ = x.shape
    for tile_m in hl.tile(m):
        row = x[tile_m, :].to(torch.float32)
        rstd = torch.rsqrt(torch.mean(row * row, dim=-1, keepdim=True) + 1e-6)
        hl.atomic_add(out, [tile_m, indices[:]], (row * rstd)[:, :, None])
    return out


def _scatter_add_args(device: str = "cpu") -> tuple[torch.Tensor, ...]:
    return (
        torch.randn((48, 256), dtype=torch.bfloat16, device=device),
        torch.arange(16, device=device) // 2,
        torch.zeros((48, 16), device=device),
    )


def test_an_atomic_update_spanning_the_row_keeps_the_indices_off_its_axis() -> None:
    """Every pair of a row element and a gathered index adds, so the 16
    indices keep an axis of their own: on the row's threads, masked to the
    first 16, the atomic added only the diagonal pairs."""
    code = _generate(
        _rms_norm_scatter_add,
        _scatter_add_args(),
        block_sizes=[1],
        reduction_loops=[None],
    )
    assert "indices_1 = cutlass.Int32(cute.arch.thread_idx()[0])\n" in code, code
    assert (
        "indices_2 = cutlass.Int32(cute.arch.thread_idx()[1]) + "
        "cutlass.Int32(synthetic_lane_2) * 4\n"
    ) in code
    assert "block=(256, 4, 1)" in code


@pytest.mark.cuda
@skipIfNotCUDA()
def test_an_atomic_update_spanning_the_row_matches_the_reference() -> None:
    torch.manual_seed(0)
    x, indices, out = _scatter_add_args(DEVICE)
    _code, result = code_and_output(
        _rms_norm_scatter_add,
        (x, indices, out),
        block_sizes=[1],
        reduction_loops=[None],
    )
    rows = x.float()
    totals = (rows * torch.rsqrt(rows.pow(2).mean(-1, keepdim=True) + 1e-6)).sum(-1)
    counts = torch.bincount(indices, minlength=16).float()
    torch.testing.assert_close(result, totals[:, None] * counts, rtol=1e-2, atol=1e-2)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _rms_norm_atomic_halves(
    x: torch.Tensor, row_out: torch.Tensor, half_out: torch.Tensor
) -> torch.Tensor:
    """Atomics over the normalized row and over its first half."""
    m, d = x.shape
    half = d // 2
    for tile_m in hl.tile(m):
        row = x[tile_m, :].to(torch.float32)
        rstd = torch.rsqrt(torch.mean(row * row, dim=-1, keepdim=True) + 1e-6)
        hl.atomic_add(row_out, [tile_m, slice(None)], row * rstd)
        lo = x[tile_m, :half].to(torch.float32) * rstd
        hl.atomic_add(half_out, [tile_m, slice(None, half)], lo)
    return half_out


_ATOMIC_HALVES_CONFIGS = [
    # A persistent row on 256 threads, combined in shared memory: the upper
    # 128 threads skip the half rows.
    pytest.param(
        [None], (256, 1, 1), "_cute_grouped_reduce_shared_two_stage(", 0, id="shared"
    ),
    # A row rolled over 32 threads, combined by the DSL's warp reduction: the
    # half rows walk 4 lanes of those threads.  The warp reduction stayed
    # pinned in that lane loop, and the nest was refused ("a lane-invariant
    # atomic on row_out issued at the first synthetic_lane_2 would run beside
    # a repeated load of it").
    pytest.param([32], (32, 1, 1), "cute.arch.warp_reduction_sum(", 4, id="warp"),
]


@pytest.mark.parametrize(
    ("reduction_loops", "block", "combine", "half_lanes"), _ATOMIC_HALVES_CONFIGS
)
def test_atomics_on_a_shared_reduction_axis_run_on_every_thread(
    reduction_loops: list[int | None],
    block: tuple[int, int, int],
    combine: str,
    half_lanes: int,
) -> None:
    """The half rows index the row reduction's thread axis, so an atomic over
    either block varies along that axis: neither is issued by the axis's
    leader thread alone, as an atomic over the half rows was (one column per
    row updated), and the one over the row is no longer refused.  The row's
    combine (a shared-memory reduce, or the warp reduction of a row rolled
    over 32 threads) runs once, outside the half rows' lanes."""
    args = (
        torch.empty((48, 256), dtype=torch.bfloat16),
        torch.empty((48, 256)),
        torch.empty((48, 256)),
    )
    code = _generate(
        _rms_norm_atomic_halves,
        args,
        block_sizes=[1],
        reduction_loops=reduction_loops,
    )
    function = _kernel_function(code)
    assert f"block={block}" in code
    assert code.count("cute.arch.atomic_add(") == 2
    assert "thread_idx()[0] == 0" not in code, code
    (reduce,) = [
        stmt
        for stmt in function.body
        if isinstance(stmt, ast.Assign) and combine in ast.unparse(stmt.value)
    ]
    lanes = _loops(function, "synthetic_lane_2")
    if half_lanes:
        (lane,) = lanes
        assert ast.unparse(lane.iter) == f"range({half_lanes})"
        assert function.body.index(reduce) < function.body.index(lane)
    else:
        assert not lanes, code


@pytest.mark.cuda
@skipIfNotCUDA()
@pytest.mark.parametrize(
    ("reduction_loops", "block", "combine", "half_lanes"), _ATOMIC_HALVES_CONFIGS
)
def test_atomics_on_a_shared_reduction_axis_match_the_reference(
    reduction_loops: list[int | None],
    block: tuple[int, int, int],
    combine: str,
    half_lanes: int,
) -> None:
    torch.manual_seed(0)
    x = torch.randn(48, 256, dtype=torch.bfloat16, device=DEVICE)
    row_out = torch.zeros(48, 256, device=DEVICE)
    half_out = torch.zeros(48, 256, device=DEVICE)
    code, _ = code_and_output(
        _rms_norm_atomic_halves,
        (x, row_out, half_out),
        block_sizes=[1],
        reduction_loops=reduction_loops,
    )
    assert f"block={block}" in code and combine in code
    rows = x.float()
    normed = rows * torch.rsqrt(rows.pow(2).mean(-1, keepdim=True) + 1e-6)
    torch.testing.assert_close(row_out, normed, rtol=1e-2, atol=1e-2)
    expected_half = torch.zeros_like(half_out)
    expected_half[:, :128] = normed[:, :128]
    torch.testing.assert_close(half_out, expected_half, rtol=1e-2, atol=1e-2)


@pytest.mark.parametrize(
    ("source", "binds"),
    [
        ("total = _cute_grouped_reduce_shared_two_stage(v, 'sum', 0.0, lane)", True),
        ("total = cute.arch.warp_reduction_sum(v)", True),
        ("total = _cute_grouped_reduce_cluster(v, 'sum', 0.0, lane, buf, bar)", True),
        ("total = v + w", False),
        ("total = _cute_grouped_reduce_warp(opaque(v), 'sum', 0.0, lane)", False),
    ],
)
def test_a_collective_reduce_statement_binds_a_reduce_whose_operands_are_seen(
    source: str, binds: bool
) -> None:
    """The lane-loop placement places such a statement by its operands: a
    CTA reduce helper, the DSL's warp reduction or a cluster exchange over
    register values, not a plain computation or a reduce of an opaque
    call."""
    assert _assigns_a_collective_reduce(ast.parse(source).body[0]) is binds


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _rms_norm_matmul(x: torch.Tensor, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    m, _ = x.shape
    out = torch.empty([m, b.size(1)], dtype=torch.float32, device=x.device)
    for tile_m in hl.tile(m):
        row = x[tile_m, :]
        rstd = torch.rsqrt(torch.mean(row * row, dim=-1, keepdim=True) + 1e-6)
        out[tile_m, :] = (a[tile_m, :] @ b[:, :]) * rstd
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _row_sum_and_max(
    x: torch.Tensor, y: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    m, _ = x.shape
    sums = torch.empty([m], dtype=torch.float32, device=x.device)
    maxes = torch.empty([m], dtype=torch.float32, device=x.device)
    for tile_m in hl.tile(m):
        sums[tile_m] = x[tile_m, :].sum(-1)
        maxes[tile_m] = hl.reduce(torch.maximum, y[tile_m, :], dim=1)
    return sums, maxes


@pytest.mark.cuda
@skipIfNotCUDA()
def test_dims_combined_beyond_torch_reductions_match_the_reference() -> None:
    """A matmul contraction and an ``hl.reduce`` combine their dims across
    threads outside the reductions the partner planning knows: beside a row
    reduction neither dim takes its thread axis (the contraction lost its
    sum over K, the masked threads' zeros won an all-negative max)."""
    torch.manual_seed(0)
    x = torch.randn(48, 256, device=DEVICE)
    a = torch.randn(48, 64, device=DEVICE)
    b = torch.randn(64, 32, device=DEVICE)
    _code, out = code_and_output(
        _rms_norm_matmul, (x, a, b), block_sizes=[1], reduction_loops=[None]
    )
    rstd = torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6)
    torch.testing.assert_close(out, (a @ b) * rstd, rtol=1e-2, atol=1e-2)
    y = -torch.rand(48, 128, device=DEVICE) - 0.5
    _code, (sums, maxes) = code_and_output(_row_sum_and_max, (x, y), block_sizes=[4])
    torch.testing.assert_close(sums, x.sum(-1), rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(maxes, y.amax(-1))


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _rms_norm_and_cumsum(
    x: torch.Tensor, y: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    m, _ = x.shape
    rstd = torch.empty([m], dtype=torch.float32, device=x.device)
    sums = torch.empty(y.shape, dtype=torch.float32, device=y.device)
    for tile_m in hl.tile(m):
        row = x[tile_m, :].to(torch.float32)
        rstd[tile_m] = torch.rsqrt(torch.mean(row * row, dim=-1) + 1e-6)
        sums[tile_m, :] = torch.cumsum(y[tile_m, :].to(torch.float32), dim=-1)
    return rstd, sums


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _either_rms_norm_rotate_half(
    x: torch.Tensor, y: torch.Tensor, flags: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """rotate_half's half rows of ``x`` beside the statistics of ``y``'s row
    or ``x``'s, chosen under a dynamic branch."""
    m, d = x.shape
    half = d // 2
    rstd = torch.empty([m], dtype=torch.float32, device=x.device)
    out = torch.empty_like(x)
    for tile_m in hl.tile(m):
        if flags[tile_m.begin] > 0:
            narrow = y[tile_m, :].to(torch.float32)
            rstd[tile_m] = torch.rsqrt(torch.mean(narrow * narrow, dim=-1) + 1e-6)
        else:
            row = x[tile_m, :].to(torch.float32)
            rstd[tile_m] = torch.rsqrt(torch.mean(row * row, dim=-1) + 1e-6)
        out[tile_m, :half] = -x[tile_m, half:]
        out[tile_m, half:] = x[tile_m, :half]
    return rstd, out


def _bf16(*shape: int) -> torch.Tensor:
    return torch.empty(shape, dtype=torch.bfloat16)


_PERSISTENT_ROWS = {"block_sizes": [1], "reduction_loops": [None]}
_UNPARTNERED_DIMS = [
    # On the row's axis the contraction lost its sum over K (the GPU test
    # above); a kernel with a matmul keeps its layout, output columns included.
    pytest.param(
        _rms_norm_matmul,
        lambda: (torch.empty(48, 256), torch.empty(48, 64), torch.empty(64, 32)),
        _PERSISTENT_ROWS,
        (2, 3),
        id="matmul",
    ),
    # On it the masked threads' zeros won an all-negative max (the GPU test
    # above).
    pytest.param(
        _row_sum_and_max,
        lambda: (torch.empty(48, 256), torch.empty(48, 128)),
        {"block_sizes": [4]},
        (2,),
        id="hl_reduce",
    ),
    # On it the cumsum's serial lanes became a scan across the row's 256
    # threads, the upper 128 masked.
    pytest.param(
        _rms_norm_and_cumsum,
        lambda: (_bf16(48, 256), _bf16(48, 128)),
        {"block_sizes": [1]},
        (2,),
        id="scan",
    ),
    # ``y``'s 64-wide row and ``x``'s 256-wide row reduce in exclusive
    # branches, which share thread axis 0, launched with 256 threads: on
    # y's 64 threads the half rows were refused ("the surplus lanes would
    # corrupt the cross-lane reduction").
    pytest.param(
        _either_rms_norm_rotate_half,
        lambda: (_bf16(48, 256), _bf16(48, 64), torch.empty(48)),
        _PERSISTENT_ROWS,
        (3,),
        id="branch",
    ),
]


@pytest.mark.parametrize(("kernel", "make_args", "config", "blocks"), _UNPARTNERED_DIMS)
def test_dims_the_partner_planning_does_not_model_keep_off_the_reduction_axis(
    kernel: object,
    make_args: Callable[[], tuple[torch.Tensor, ...]],
    config: dict[str, object],
    blocks: tuple[int, ...],
) -> None:
    """Only the combines of torch reductions that run beside every other
    reduction are modeled (``_reduction_axis_partner``): beside a row
    reduction, a dim that a matmul, an ``hl.reduce`` or a scan combines, and
    the half rows beside rows reduced under a dynamic branch keep their own
    threads or lanes."""
    code = _generate(kernel, make_args(), **config)
    for block in blocks:
        index = f"indices_{block} = "
        assert index in code, code
        assert f"{index}cutlass.Int32(cute.arch.thread_idx()[0])" not in code, code


def _dq_store_terms(code: str) -> list[list[str]]:
    """The index terms (one per tensor dim) of every store into ``dq``."""
    terms = []
    for line in code.splitlines():
        if "dq.iterator" not in line or ".store(" not in line:
            continue
        address = line.split("dq.iterator + ", 1)[1].split(").store(", 1)[0]
        terms.append(
            [
                part.split(" * cutlass.Int32(dq.layout.stride[")[0]
                for part in address.split(" + ")
            ]
        )
    return terms


@pytest.mark.parametrize("variant", ["zeros", "masked", "ones"])
@pytest.mark.parametrize(
    ("shape", "extent", "chunk"), [((64, 2, 256), 64, 16), ((128, 2, 256), 128, 32)]
)
def test_full_slice_store_at_a_batch_extent_equal_to_the_head_dim_never_takes_the_batch_index(
    variant: str, shape: tuple[int, int, int], extent: int, chunk: int
) -> None:
    """The slice resolver matches blocks by extent.  With the batch extent
    equal to the head dim (static shapes) and the slice's own block a rolled
    reduction whose index lives only inside its loop, the resolver fell
    back to the batch tile's block although the subscript's first position
    already indexes it: the store took ``indices_0`` as its column and wrote
    one element per row (the column equal to the batch index), silently,
    delta correct (headdims' b64 h12 s512 d64 preprocess).  A block another
    position indexes is never a slice's now; the slice takes the rolled
    block's chunk lane loop."""
    code = _row_sum_render(variant, extent, extent, rolled=chunk, shape=shape)
    stores = _dq_store_terms(code)
    assert stores, code
    for terms in stores:
        assert len(terms) == 4, terms
        assert terms[3] != terms[0], terms
        assert terms[3].startswith("cutlass.Int32(rindex_lane_"), terms
    function = _kernel_function(code)
    (replica,) = _loops(function, "synthetic_lane_")
    assert _accesses(replica, "dq")


# --------------------------------------------------------------------------
# Every definition a lane placement moves stays in scope of its readers
# --------------------------------------------------------------------------


def _escaping_names(function: ast.FunctionDef) -> set[str]:
    """The names ``function`` reads where no definition is in scope: assigned
    only inside a loop closed before the read.  The DSL compiles such a
    kernel to a ``NameError``; a loop-carried name is assigned before its
    loop as well, so it never appears here.  ``if`` / ``with`` bodies share
    their enclosing scope."""
    assigned = {
        node.id
        for node in ast.walk(function)
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store)
    }
    escaped: set[str] = set()

    def reads(node: ast.AST, visible: set[str]) -> None:
        for child in ast.walk(node):
            if (
                isinstance(child, ast.Name)
                and isinstance(child.ctx, ast.Load)
                and child.id in assigned
                and child.id not in visible
            ):
                escaped.add(child.id)

    def stores(node: ast.AST) -> set[str]:
        return {
            child.id
            for child in ast.walk(node)
            if isinstance(child, ast.Name) and isinstance(child.ctx, ast.Store)
        }

    def walk(body: list[ast.stmt], visible: set[str]) -> None:
        for stmt in body:
            if isinstance(stmt, ast.For):
                reads(stmt.iter, visible)
                walk(stmt.body, visible | stores(stmt.target))
                walk(stmt.orelse, visible)
            elif isinstance(stmt, ast.While):
                reads(stmt.test, visible)
                walk(stmt.body, set(visible))
                walk(stmt.orelse, visible)
            elif isinstance(stmt, ast.If):
                reads(stmt.test, visible)
                walk(stmt.body, visible)
                walk(stmt.orelse, visible)
            elif isinstance(stmt, ast.With):
                for item in stmt.items:
                    reads(item.context_expr, visible)
                walk(stmt.body, visible)
            else:
                reads(stmt, visible)
                visible |= stores(stmt)

    walk(function.body, {argument.arg for argument in function.args.args})
    return escaped


_SCAN_THREAD_SPLITS = {
    "warp": {"block_sizes": [32, 128], "num_threads": [32, 4]},
    "strided": {
        "block_sizes": [32, 128],
        "num_threads": [4, 32],
        "cute_lane_layouts": ["strided", "blocked"],
    },
}


@pytest.mark.parametrize("split", sorted(_SCAN_THREAD_SPLITS))
@pytest.mark.parametrize(
    "fn", [_segment_scan, _segment_scan_reverse], ids=["forward", "reverse"]
)
def test_a_definition_the_placement_would_move_into_a_lane_loop_keeps_its_outside_readers(
    fn: object, split: str
) -> None:
    """A warp-scan step (a pinned shuffle inside the lanes) orders a register
    computation after itself while a statement outside the lanes reads it
    too: moving the computation inside left the reader after the loop with
    an undefined name, and the DSL compiled a ``NameError`` (``scan_out_7``)
    where the original nest was right.  The move is refused when any
    statement left outside the loop reads a moved definition; every name is
    read where a definition is in scope."""
    kernel = helion.kernel(
        fn,  # pyrefly: ignore [bad-argument-type]
        backend="cute",
        static_shapes=True,
        autotune_effort="none",
    )
    with mock_cuda_unavailable():
        bound = cpu_bind(kernel, _segment_args())
        config = {
            **bound.config_spec.default_config().config,
            **_SCAN_THREAD_SPLITS[split],
        }
        code = bound.to_code(helion.Config(**config))
    assert not _escaping_names(_kernel_function(code)), code


@pytest.mark.parametrize("variant", sorted(_ROW_SUM_STORE_FNS))
@pytest.mark.parametrize(("d", "chunk"), [(128, 64), (128, 32), (64, 16)])
def test_full_slice_store_renders_read_only_names_in_scope(
    variant: str, d: int, chunk: int
) -> None:
    code = _row_sum_render(variant, d, d, rolled=chunk)
    assert not _escaping_names(_kernel_function(code)), code


def _row_sum_then_zero_flagged_rows_reporting_fn(
    o: torch.Tensor,
    do: torch.Tensor,
    flag: torch.Tensor,
    dq: torch.Tensor,
    flag_out: torch.Tensor,
) -> torch.Tensor:
    """The masked form with the mask read again after the store."""
    B, H, M, _ = o.size()
    D = dq.size(-1)
    delta = torch.empty((B, H, M), dtype=torch.float32, device=o.device)
    for tile_b, tile_h, tile_m in hl.tile([B, H, M]):
        o_rows = o[tile_b, tile_h, tile_m, :].to(torch.float32)
        do_rows = do[tile_b, tile_h, tile_m, :].to(torch.float32)
        delta[tile_b, tile_h, tile_m] = torch.sum(o_rows * do_rows, dim=-1)
        absent = flag[tile_b, tile_h, tile_m] != 0
        hl.store(
            dq,
            [tile_b, tile_h, tile_m, slice(None)],
            hl.zeros([tile_b, tile_h, tile_m, D], dtype=dq.dtype),
            extra_mask=absent[:, :, :, None],
        )
        flag_out[tile_b, tile_h, tile_m] = absent.to(torch.int32)
    return delta


def _row_sum_then_zero_flagged_rows_clearing_fn(
    o: torch.Tensor, do: torch.Tensor, flag: torch.Tensor, dq: torch.Tensor
) -> torch.Tensor:
    """The masked form with the flag tensor rewritten after the store."""
    B, H, M, _ = o.size()
    D = dq.size(-1)
    delta = torch.empty((B, H, M), dtype=torch.float32, device=o.device)
    for tile_b, tile_h, tile_m in hl.tile([B, H, M]):
        o_rows = o[tile_b, tile_h, tile_m, :].to(torch.float32)
        do_rows = do[tile_b, tile_h, tile_m, :].to(torch.float32)
        delta[tile_b, tile_h, tile_m] = torch.sum(o_rows * do_rows, dim=-1)
        absent = flag[tile_b, tile_h, tile_m] != 0
        hl.store(
            dq,
            [tile_b, tile_h, tile_m, slice(None)],
            hl.zeros([tile_b, tile_h, tile_m, D], dtype=dq.dtype),
            extra_mask=absent[:, :, :, None],
        )
        flag[tile_b, tile_h, tile_m] = torch.zeros_like(flag[tile_b, tile_h, tile_m])
    return delta


@pytest.mark.parametrize(
    "fn",
    [
        _row_sum_then_zero_flagged_rows_reporting_fn,
        _row_sum_then_zero_flagged_rows_clearing_fn,
    ],
    ids=["mask_read_after", "flag_written_after"],
)
def test_masked_full_slice_store_whose_mask_the_body_reads_or_rewrites_after_it_loads_the_mask_once(
    fn: object,
) -> None:
    """The mask is needed before the store inside the chunk lane loop and
    read again after it, or its tensor is rewritten by a later store.  While
    the shared-memory reduce helper was pinned inside the lanes, so was the
    mask's load, and neither form was the tile program there (the first left
    the outside reader with no definition and, before it was refused,
    compiled to a ``NameError``; the second repeated a load of a written
    tensor).  The helper is placed by its operands now: the mask is loaded
    once, before the lanes, and both forms render with every name in
    scope."""
    b, h, m = _ROW_SUM_SHAPE
    o = torch.empty((b, h, m, 128), dtype=torch.bfloat16)
    flag = torch.empty((b, h, m), dtype=torch.int32)
    dq = torch.empty((b, h, m, 128), dtype=torch.float32)
    args: tuple[torch.Tensor, ...] = (o, o.clone(), flag, dq)
    if fn is _row_sum_then_zero_flagged_rows_reporting_fn:
        args = (*args, torch.empty((b, h, m), dtype=torch.int32))
    kernel = helion.kernel(
        fn,  # pyrefly: ignore [bad-argument-type]
        backend="cute",
        static_shapes=True,
        autotune_effort="none",
    )
    with mock_cuda_unavailable():
        bound = cpu_bind(kernel, args)
        config = _row_sum_store_config(bound, rolled=64)
        code = bound.to_code(helion.Config(**config))
    function = _kernel_function(code)
    assert not _escaping_names(function), code
    (replica,) = _loops(function, "synthetic_lane_")
    assert _accesses(replica, "dq") and not _accesses(replica, "flag"), code
    assert code.count("(flag.iterator + ") == (
        1 if fn is _row_sum_then_zero_flagged_rows_reporting_fn else 2
    )


@pytest.mark.cuda
@skipIfNotCUDA()
@pytest.mark.parametrize(
    "fn",
    [
        _row_sum_then_zero_flagged_rows_reporting_fn,
        _row_sum_then_zero_flagged_rows_clearing_fn,
    ],
    ids=["mask_read_after", "flag_written_after"],
)
def test_masked_full_slice_store_whose_mask_the_body_reads_or_rewrites_after_it_matches_torch(
    fn: object,
) -> None:
    torch.manual_seed(0)
    b, h, m = _ROW_SUM_SHAPE
    o = torch.randn((b, h, m, 128), dtype=torch.bfloat16, device=DEVICE)
    do = torch.randn_like(o)
    flag = (torch.rand((b, h, m), device=DEVICE) < 0.4).to(torch.int32)
    dq = torch.full((b, h, m, 128), 7.0, dtype=torch.float32, device=DEVICE)
    args: tuple[torch.Tensor, ...] = (o, do, flag.clone(), dq)
    reporting = fn is _row_sum_then_zero_flagged_rows_reporting_fn
    if reporting:
        args = (*args, torch.full((b, h, m), -1, dtype=torch.int32, device=DEVICE))
    kernel = helion.kernel(
        fn,  # pyrefly: ignore [bad-argument-type]
        backend="cute",
        static_shapes=True,
        autotune_effort="none",
    )
    bound = kernel.bind(args)
    config = _row_sum_store_config(bound, rolled=64)
    delta = bound.compile_config(helion.Config(**config))(*args)
    expected = (o.float() * do.float()).sum(-1)
    torch.testing.assert_close(delta, expected, rtol=1e-3, atol=1e-2)
    absent = (flag != 0)[..., None].expand_as(dq)
    assert torch.all(dq[absent] == 0) and torch.all(dq[~absent] == 7.0)
    if reporting:
        assert torch.equal(args[4], (flag != 0).to(torch.int32))
    else:
        assert torch.all(args[2] == 0)


def _row_sum_through_opaque_asm_then_zero_flagged_rows_reporting_fn(
    o: torch.Tensor,
    do: torch.Tensor,
    flag: torch.Tensor,
    dq: torch.Tensor,
    flag_out: torch.Tensor,
) -> torch.Tensor:
    """``_row_sum_then_zero_flagged_rows_reporting_fn`` with the row sum
    passed through an asm the lane placement cannot see through."""
    B, H, M, _ = o.size()
    D = dq.size(-1)
    delta = torch.empty((B, H, M), dtype=torch.float32, device=o.device)
    for tile_b, tile_h, tile_m in hl.tile([B, H, M]):
        o_rows = o[tile_b, tile_h, tile_m, :].to(torch.float32)
        do_rows = do[tile_b, tile_h, tile_m, :].to(torch.float32)
        delta[tile_b, tile_h, tile_m] = hl.inline_asm_elementwise(
            "mov.f32 $0, $1;",
            "=f,f",
            [torch.sum(o_rows * do_rows, dim=-1)],
            dtype=torch.float32,
            is_pure=False,
            pack=1,
        )
        absent = flag[tile_b, tile_h, tile_m] != 0
        hl.store(
            dq,
            [tile_b, tile_h, tile_m, slice(None)],
            hl.zeros([tile_b, tile_h, tile_m, D], dtype=dq.dtype),
            extra_mask=absent[:, :, :, None],
        )
        flag_out[tile_b, tile_h, tile_m] = absent.to(torch.int32)
    return delta


def test_masked_full_slice_store_after_an_opaque_call_whose_mask_the_body_reads_after_it_stays_rejected(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The asm (``is_pure=False``) is pinned inside the store's chunk lane
    loop, and the mask's flag load, ordered after it, with it, while the
    mask is read again after the loop: the placement cannot move the mask's
    definition into the loop and is abandoned.  The full nest would repeat
    the rolled accumulation once per lane, so the body is rejected with its
    verdict instead of emitting either nest (the abandoned placement leaves
    the reader after the loop with no definition, which compiled to a
    ``NameError`` before the refusal)."""
    b, h, m = _ROW_SUM_SHAPE
    o = torch.empty((b, h, m, 128), dtype=torch.bfloat16)
    flag = torch.empty((b, h, m), dtype=torch.int32)
    args = (
        o,
        o.clone(),
        flag,
        torch.empty((b, h, m, 128), dtype=torch.float32),
        torch.empty_like(flag),
    )
    kernel = helion.kernel(
        _row_sum_through_opaque_asm_then_zero_flagged_rows_reporting_fn,
        backend="cute",
        static_shapes=True,
        autotune_effort="none",
    )
    caplog.set_level(logging.DEBUG, logger=LOGGER_NAME)
    with mock_cuda_unavailable():
        bound = cpu_bind(kernel, args)
        config = _row_sum_store_config(bound, rolled=64)
        with pytest.raises(
            exc.BackendUnsupported,
            match="(?s)not the tile program.*would repeat once per synthetic_lane_",
        ):
            bound.to_code(helion.Config(**config))
    assert any(
        "lane placement abandoned" in record.getMessage()
        and "outside the loop the definition would move into" in record.getMessage()
        for record in caplog.records
    ), caplog.text


# --------------------------------------------------------------------------
# One replica per grid: two root loops sharing the rolled block
# --------------------------------------------------------------------------


def _two_row_sums_then_zero_rows_fn(
    o: torch.Tensor, do: torch.Tensor, dq: torch.Tensor, dq2: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Two root loops, each the preprocess body over the same head dim: the
    reduction dimension is one block for both (deduplicated by size)."""
    B, H, M, _ = o.size()
    D = dq.size(-1)
    delta = torch.empty((B, H, M), dtype=torch.float32, device=o.device)
    delta2 = torch.empty((B, H, M), dtype=torch.float32, device=o.device)
    for tile_b, tile_h, tile_m in hl.tile([B, H, M]):
        o_rows = o[tile_b, tile_h, tile_m, :].to(torch.float32)
        do_rows = do[tile_b, tile_h, tile_m, :].to(torch.float32)
        delta[tile_b, tile_h, tile_m] = torch.sum(o_rows * do_rows, dim=-1)
        dq[tile_b, tile_h, tile_m, :] = hl.zeros(
            [tile_b, tile_h, tile_m, D], dtype=dq.dtype
        )
    for tile_b, tile_h, tile_m in hl.tile([B, H, M]):
        o_rows = o[tile_b, tile_h, tile_m, :].to(torch.float32)
        delta2[tile_b, tile_h, tile_m] = torch.sum(o_rows * o_rows, dim=-1)
        dq2[tile_b, tile_h, tile_m, :] = hl.zeros(
            [tile_b, tile_h, tile_m, D], dtype=dq2.dtype
        )
    return delta, delta2


def _two_root_kernel(backend: str = "cute") -> object:
    return helion.kernel(
        _two_row_sums_then_zero_rows_fn,
        backend=backend,
        static_shapes=True,
        autotune_effort="none",
    )


def _two_root_args(d: int, device: str = "cpu") -> tuple[torch.Tensor, ...]:
    b, h, m = _ROW_SUM_SHAPE
    o = torch.empty((b, h, m, d), dtype=torch.bfloat16, device=device)
    return (
        o,
        torch.empty_like(o),
        torch.empty((b, h, m, d), dtype=torch.float32, device=device),
        torch.empty((b, h, m, d), dtype=torch.float32, device=device),
    )


@pytest.mark.parametrize(("d", "chunk"), [(128, 64), (64, 16)])
def test_full_slice_stores_in_two_root_loops_take_a_replica_each(
    d: int, chunk: int
) -> None:
    """The replica is registered on the grid whose lane loop it is; a second
    root loop sharing the rolled block registers its own.  Keyed per device
    function, the second root reused the first's ``rindex_lane`` with no lane
    loop of its own: a ``NameError`` in the DSL."""
    with mock_cuda_unavailable():
        bound = cpu_bind(_two_root_kernel(), _two_root_args(d))
        config = _row_sum_store_config(bound, rolled=chunk)
        code = bound.to_code(helion.Config(**config))
    function = _kernel_function(code)
    assert not _escaping_names(function), code
    replicas = _loops(function, "synthetic_lane_")
    assert len(replicas) == 2, code
    assert _accesses(replicas[0], "dq") and not _accesses(replicas[0], "dq2")
    assert _accesses(replicas[1], "dq2") and not _accesses(replicas[1], "dq")
    assigned = [
        {
            node.id
            for node in ast.walk(replica)
            if isinstance(node, ast.Name)
            and isinstance(node.ctx, ast.Store)
            and node.id.startswith("rindex_lane_")
        }
        for replica in replicas
    ]
    assert all(assigned), code
    assert not (assigned[0] & assigned[1]), code


# --------------------------------------------------------------------------
# The replica under a persistent grid
# --------------------------------------------------------------------------


@pytest.mark.parametrize("variant", ["zeros", "masked"])
@pytest.mark.parametrize("pid_type", ["persistent_blocked", "persistent_interleaved"])
def test_full_slice_store_over_a_rolled_reductions_extent_under_a_persistent_grid(
    variant: str, pid_type: str
) -> None:
    code = _row_sum_render(variant, 128, 128, rolled=64, pid_type=pid_type)
    function = _kernel_function(code)
    assert not _escaping_names(function), code
    (replica,) = _loops(function, "synthetic_lane_")
    assert _accesses(replica, "dq"), code
    assert all(
        terms[3].startswith("cutlass.Int32(rindex_lane_")
        for terms in _dq_store_terms(code)
    ), code


@pytest.mark.parametrize("variant", ["zeros", "masked"])
@pytest.mark.parametrize(("extent", "chunk"), [(48, 32), (80, 16), (96, 32), (160, 64)])
def test_full_slice_store_over_an_extent_the_chunks_do_not_divide_replays_the_rolled_loop(
    variant: str, extent: int, chunk: int
) -> None:
    """The device IR attaches the store of a value over an extent that the
    reduction's thread count does not divide to a replay of the rolled loop
    (a second ``for roffset`` around it), which walks the tail chunk with the
    loop's own bound.  It needs no replica, which only the store of a value
    without the dim takes there (``test_cute_full_slice_store.py``)."""
    code = _row_sum_render(variant, extent, extent, rolled=chunk)
    function = _kernel_function(code)
    assert not _escaping_names(function), code
    assert "rindex_lane_" not in code and "rmask_lane_" not in code, code
    rolled = _loops(function, "roffset_")
    assert len(rolled) == 2, code
    assert _accesses(rolled[1], "dq") and not _accesses(rolled[0], "dq"), code


# GPU numerics for CuTe lane-loop distribution (the codegen coverage is above).


CUDA_DEVICE = "cuda"


def _run(kernel: object, args: tuple[object, ...], **config: object) -> torch.Tensor:
    bound = kernel.bind(args)  # pyrefly: ignore [missing-attribute]
    return bound.compile_config(helion.Config.from_dict(config))(*args)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    ("shape", "config"),
    [
        # Rolled x slice next to a persistent y slice (the study winner).
        (
            (2048, 512, 768),
            {
                "block_sizes": [1],
                "num_threads": [0, 4, 32],
                "reduction_loops": [256],
                "cute_vector_widths": [4, 2, 8],
                "cute_lane_layouts": ["blocked", "blocked", "blocked"],
            },
        ),
        # Two persistent slices with synthetic lanes each.
        (
            (256, 128, 256),
            {
                "block_sizes": [1],
                "num_threads": [0, 32, 32],
                "reduction_loops": [None],
                "cute_vector_widths": [1, 1, 1],
            },
        ),
        # Several rows per CTA, x slice fully threaded, y slice lane looped.
        (
            (256, 128, 256),
            {
                "block_sizes": [4],
                "num_threads": [4, 128, 2],
                "reduction_loops": [None],
                "cute_vector_widths": [1, 1, 1],
            },
        ),
        # The default config at the study's shape 0.
        (
            (256, 128, 256),
            {
                "block_sizes": [32],
                "num_threads": [0, 0, 0],
                "reduction_loops": [32],
                "cute_vector_widths": [1, 1, 1],
            },
        ),
    ],
)
def test_concat_simple_matches_torch_cat(
    shape: tuple[int, int, int], config: dict[str, object]
) -> None:
    m, n1, n2 = shape
    kernel = helion.kernel(
        concat2d_dim1_simple.fn,
        backend="cute",
        static_shapes=True,
        autotune_effort="none",
    )
    x = torch.randn((m, n1), device=CUDA_DEVICE)
    y = torch.randn((m, n2), device=CUDA_DEVICE)
    out = _run(kernel, (x, y), **config)
    torch.testing.assert_close(out, torch.cat([x, y], dim=1), rtol=0, atol=0)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    ("kernel", "shapes", "config"),
    [
        (_gather_and_echo, ((8,), (16, 1024)), _ROW_CONFIG),
        (_gather_and_echo, ((8,), (16, 1024)), _NESTED_CONFIG),
        (_gather_and_echo_3d, ((4,), (16, 4, 256)), _NESTED_3D_CONFIG),
    ],
    ids=_CONFIG_IDS,
)
def test_gathered_row_read_twice_matches_reference(
    kernel: object,
    shapes: tuple[tuple[int, ...], tuple[int, ...]],
    config: dict[str, object],
) -> None:
    idx_shape, w_shape = shapes
    idx = torch.randint(0, w_shape[0], idx_shape, device=CUDA_DEVICE)
    w = torch.randn(w_shape, device=CUDA_DEVICE)
    out, echo = _run(kernel, (idx, w), **config)
    torch.testing.assert_close(out, w[idx], rtol=0, atol=0)
    torch.testing.assert_close(echo, idx, rtol=0, atol=0)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    ("kernel", "shape", "config"),
    [
        (_row_flag_and_count, (8, 1024), _ROW_CONFIG),
        (_row_flag_and_count, (8, 1024), _NESTED_CONFIG),
        (_row_flag_and_count_3d, (4, 4, 256), _NESTED_3D_CONFIG),
    ],
    ids=_CONFIG_IDS,
)
def test_row_flag_reused_after_the_masked_load_matches_reference(
    kernel: object, shape: tuple[int, ...], config: dict[str, object]
) -> None:
    x = torch.randn(shape, device=CUDA_DEVICE)
    flags = torch.randint(-1, 2, shape[:1], dtype=torch.int32, device=CUDA_DEVICE)
    out, cnt = _run(kernel, (x, flags), **config)
    keep = (flags > 0).reshape(-1, *([1] * (len(shape) - 1)))
    torch.testing.assert_close(out, torch.where(keep, x, 0.0), rtol=0, atol=0)
    torch.testing.assert_close(cnt, flags + 1, rtol=0, atol=0)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    ("kernel", "shape", "axis", "config"),
    [
        (_read_then_zero, (16, 1024), 0, _ROW_CONFIG),
        (_read_then_zero, (16, 256), 0, _NESTED_CONFIG),
        (_read_then_zero_3d, (2, 8, 256), 1, _NESTED_3D_CONFIG),
    ],
    ids=_CONFIG_IDS,
)
def test_store_between_a_hoisted_load_and_its_use_matches_reference(
    kernel: object, shape: tuple[int, ...], axis: int, config: dict[str, list[int]]
) -> None:
    # The store into ``x`` follows the packet loop nest (see the codegen
    # tests above); the copied rows and the zeroed spare rows must both match.
    x = torch.randn(shape, device=CUDA_DEVICE)
    original = x.clone()
    out = _run(kernel, (x,), **config)
    rows = shape[axis] // 2
    torch.testing.assert_close(out, original.narrow(axis, 0, rows), rtol=0, atol=0)
    expected = original.clone()
    block = config["block_sizes"][axis]
    for begin in range(0, rows, block):
        expected.select(axis, rows + begin)[..., 0] = 0.0
    torch.testing.assert_close(x, expected, rtol=0, atol=0)


# One row per program; 32 threads own four bytes each per lane iteration, so
# a 256-wide row takes two lane iterations per thread.
_BYTE_DEVICE_CASES = [
    pytest.param(columns, packet_flush, id=f"{lanes}-{protocol}")
    for lanes, columns in (("one_lane", 128), ("two_lanes", 256))
    for protocol, packet_flush in (("values", False), ("packet", True))
]


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(("columns", "packet_flush"), _BYTE_DEVICE_CASES)
def test_store_between_a_byte_conversion_and_its_flush_matches_reference(
    columns: int, packet_flush: bool
) -> None:
    if packet_flush and torch.cuda.get_device_capability() not in ((10, 0), (10, 7)):
        pytest.skip("signed-byte BF16 packets are restricted to sm_100a and sm_107a")
    # The zeroing store precedes the lane loop (see the codegen tests above),
    # so the flush overwrites the zero.  Kept in the nest, the second lane
    # iteration zeroed the element again after the first iteration's flush.
    packed = torch.randint(
        -128, 128, (8, columns), dtype=torch.int8, device=CUDA_DEVICE
    )
    packed[:, 0] = -3  # The zeroed element must differ from its value.
    config = helion.Config(
        block_sizes=[1, columns],
        num_threads=[0, 32],
        cute_vector_widths=[1, 4],
        cute_signed_bitfield_bf16=packet_flush,
    )
    bound = _convert_bytes_then_zero.bind((packed,))
    code = bound.to_code(config)
    assert ("_cute_signed_bitfield_to_bf16_packed(" in code) is packet_flush, code
    out = bound.compile_config(config)(packed)
    torch.testing.assert_close(out, packed.to(torch.bfloat16), rtol=0, atol=0)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("packet_flush", [False, True], ids=["values", "packet"])
def test_store_after_a_per_lane_store_of_its_tensor_matches_reference(
    packet_flush: bool,
) -> None:
    if packet_flush and torch.cuda.get_device_capability() not in ((10, 0), (10, 7)):
        pytest.skip("signed-byte BF16 packets are restricted to sm_100a and sm_107a")
    # The zeroing store follows the loop (see the codegen tests above): the
    # copy's last element is zero and the second copy is untouched, over two
    # lane iterations per thread.
    packed = torch.randint(-128, 128, (8, 256), dtype=torch.int8, device=CUDA_DEVICE)
    packed[:, 255] = -3
    config = helion.Config(
        block_sizes=[1, 256],
        num_threads=[0, 32],
        cute_vector_widths=[1, 4],
        cute_signed_bitfield_bf16=packet_flush,
    )
    out, out2 = _copy_zero_copy.bind((packed,)).compile_config(config)(packed)
    expected = packed.to(torch.bfloat16)
    torch.testing.assert_close(out2, expected, rtol=0, atol=0)
    expected[:, 255] = 0.0
    torch.testing.assert_close(out, expected, rtol=0, atol=0)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_read_before_a_flushed_store_matches_reference() -> None:
    # ``first`` reads the zero-initialized output before the copy overwrites
    # it; a read emitted after the flushed copy would see ``x`` instead.
    x = torch.randn((8, 1024), device=CUDA_DEVICE)
    bound = _read_then_copy.bind((x,))
    out, first = bound.compile_config(helion.Config.from_dict(_ROW_CONFIG))(x)
    torch.testing.assert_close(out, x, rtol=0, atol=0)
    torch.testing.assert_close(first, torch.zeros_like(first), rtol=0, atol=0)


def _small_integers(shape: tuple[int, ...]) -> torch.Tensor:
    return torch.randint(0, 5, shape, device=CUDA_DEVICE).float()


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    "config", [_NESTED_CONFIG, _NESTED_SCALAR_CONFIG], ids=["vector", "scalar"]
)
def test_masked_tile_uniform_accesses_around_per_lane_stores_reject_the_config(
    config: dict[str, object],
) -> None:
    # On a partial tile the first row's load and the zeroing store read the
    # row mask and stay inside the row loop, where they would repeat around
    # the other rows' stores (see the codegen tests above).
    x = _small_integers((6, 250))
    with pytest.raises(
        exc.BackendUnsupported, match="lane-invariant load of x would repeat"
    ):
        _run(_first_row_then_update_all, (x,), **config)
    out = torch.full((6, 250), -7.0, device=CUDA_DEVICE)
    with pytest.raises(
        exc.BackendUnsupported, match="lane-invariant store to out would repeat"
    ):
        _run(_zero_first_row_then_copy, (x, out), **config)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    "config", [_NESTED_CONFIG, _NESTED_SCALAR_CONFIG], ids=["vector", "scalar"]
)
def test_masked_tile_uniform_store_after_per_lane_stores_matches_reference(
    config: dict[str, object],
) -> None:
    x = _small_integers((6, 250))
    out = torch.full((6, 250), -7.0, device=CUDA_DEVICE)
    result = _run(_copy_then_zero_first_row, (x, out), **config)
    expected = x.clone()
    expected[::4] = 0.0
    torch.testing.assert_close(result, expected, rtol=0, atol=0)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_tile_uniform_store_in_an_inner_tile_loop_matches_reference() -> None:
    x = _small_integers((8, 512))
    out = torch.full((8, 512), -7.0, device=CUDA_DEVICE)
    # The zeroing store leaves the lane loop the device loop built around
    # the body (see the codegen tests above); the copy then overwrites it.
    result = _run(
        _zero_first_column_then_copy_in_inner_tile, (x, out), **_INNER_LANES_CONFIG
    )
    torch.testing.assert_close(result, x, rtol=0, atol=0)
    out = torch.full((8, 512), -7.0, device=CUDA_DEVICE)
    result = _run(
        _copy_then_zero_first_column_in_inner_tile, (x, out), **_INNER_LANES_CONFIG
    )
    expected = x.clone()
    expected[:, ::256] = 0.0
    torch.testing.assert_close(result, expected, rtol=0, atol=0)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("shape", [(8, 256), (6, 250)], ids=["full", "partial"])
def test_placed_nest_repeating_a_tile_uniform_access_rejects_the_config_on_device(
    shape: tuple[int, int],
) -> None:
    # A loop-invariant constant leaves the lane loops, so these bodies are
    # emitted as placements; the first row's access still runs once per row
    # iteration of the loop the copy's packet nests it in (see the codegen
    # tests above).
    x = _small_integers(shape)
    with pytest.raises(
        exc.BackendUnsupported, match="lane-invariant load of x would repeat"
    ):
        _run(_first_row_then_update_all_plus_one, (x,), **_NESTED_CONFIG)
    out = torch.full(shape, -7.0, device=CUDA_DEVICE)
    with pytest.raises(
        exc.BackendUnsupported, match="lane-invariant store to out would repeat"
    ):
        _run(_zero_first_row_then_copy_plus_one, (x, out), **_NESTED_CONFIG)
    with pytest.raises(
        exc.BackendUnsupported, match="lane-invariant load of x would repeat"
    ):
        args = (x, _small_integers(shape), out)
        _run(_first_row_increment_beside_copy, args, **_NESTED_CONFIG)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("shape", [(8, 256), (6, 250)], ids=["full", "partial"])
def test_scaled_first_row_beside_a_copy_matches_reference(
    shape: tuple[int, int],
) -> None:
    x = _small_integers(shape)
    out = torch.full(shape, -7.0, device=CUDA_DEVICE)
    y = torch.full(shape, -7.0, device=CUDA_DEVICE)
    _run(_first_row_scaled_beside_copy, (x, out, y), **_NESTED_CONFIG)
    expected = torch.full(shape, -7.0, device=CUDA_DEVICE)
    expected[::4] = 2 * x[::4]
    torch.testing.assert_close(out, expected, rtol=0, atol=0)
    torch.testing.assert_close(y, x, rtol=0, atol=0)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    "config",
    [
        _NESTED_CONFIG,
        _NESTED_SCALAR_CONFIG,
        {**_NESTED_SCALAR_CONFIG, "num_threads": [2, 64]},
        {
            **_NESTED_CONFIG,
            "num_threads": [2, 64],
            "cute_lane_layouts": ["strided", "strided"],
        },
    ],
    ids=["vector", "scalar", "two_row_threads", "strided"],
)
def test_first_row_to_vector_stores_a_first_row_value_in_every_column(
    config: dict[str, object],
) -> None:
    # Guarded by the row mask as well, the first row's load was zero in the
    # lanes past the last row, and the store of ``first`` (guarded by the
    # column mask only) raced that zero in.
    x = torch.randint(1, 6, (6, 250), device=CUDA_DEVICE).float()
    first = torch.full((250,), -7.0, device=CUDA_DEVICE)
    out = torch.full((6, 250), -7.0, device=CUDA_DEVICE)
    result = _run(_first_row_to_vector, (x, first, out), **config)
    torch.testing.assert_close(result, x, rtol=0, atol=0)
    assert bool(((first == x[0]) | (first == x[4])).all()), first


# ---------------------------------------------------------------------------
# Accesses that threads sharing a tile axis could reorder are separated by a
# block-wide barrier (see the codegen tests above).  These races surfaced as
# wrong values before the barriers; the ones on a full tile depend on timing.


def _first_of_each_tile(extent: int, block: int) -> torch.Tensor:
    return (torch.arange(extent, device=CUDA_DEVICE) // block) * block


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    "config",
    [
        _NESTED_CONFIG,
        _NESTED_SCALAR_CONFIG,
        {**_NESTED_CONFIG, "num_threads": [2, 64]},
        {
            **_NESTED_CONFIG,
            "num_threads": [2, 64],
            "cute_lane_layouts": ["strided", "strided"],
        },
    ],
    ids=["vector", "scalar", "two_row_threads", "strided"],
)
@pytest.mark.parametrize("shape", [(8, 256), (6, 250)], ids=["full", "partial"])
def test_uniform_read_before_per_lane_stores_on_a_shared_axis_matches_reference(
    shape: tuple[int, int], config: dict[str, object]
) -> None:
    x = _small_integers(shape)
    expected = x + x[:, _first_of_each_tile(shape[1], 256)] + 1.0
    result = _run(_first_column_then_update_all, (x,), **config)
    torch.testing.assert_close(result, expected, rtol=0, atol=0)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    "config",
    [_THREADED_ROWS_CONFIG, _THREADED_ROWS_SCALAR_CONFIG],
    ids=["vector", "scalar"],
)
@pytest.mark.parametrize("shape", [(8, 256), (6, 250)], ids=["full", "partial"])
def test_uniform_read_on_a_thread_axis_without_a_lane_loop_matches_reference(
    shape: tuple[int, int], config: dict[str, object]
) -> None:
    x = _small_integers(shape)
    expected = x + x[_first_of_each_tile(shape[0], 4)] + 1.0
    result = _run(_first_row_then_update_all_plus_one, (x,), **config)
    torch.testing.assert_close(result, expected, rtol=0, atol=0)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    ("config", "block", "shapes"),
    [
        (_THREE_LOOPS_SCALAR_CONFIG, 128, [(4, 8, 256), (3, 6, 250)]),
        (_THREE_LOOPS_CONFIG, 128, [(4, 8, 256), (3, 6, 250)]),
        (_THREADED_PLANES_CONFIG, 8, [(4, 256, 16), (3, 250, 13)]),
    ],
    ids=["two_threads_per_plane", "threaded_planes", "planes_on_y_threads"],
)
def test_uniform_read_hoisted_out_of_the_innermost_shared_loop_matches_reference(
    config: dict[str, object], block: int, shapes: list[tuple[int, int, int]]
) -> None:
    # Review 8's kernel: wrong under every one of these configs without the
    # barrier (the column axis spans several warps).
    for shape in shapes:
        x = _small_integers(shape)
        expected = x + x[:, :, _first_of_each_tile(shape[2], block)] + 1.0
        result = _run(_first_column_then_update_all_3d, (x,), **config)
        torch.testing.assert_close(result, expected, rtol=0, atol=0)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    "config", [_NESTED_CONFIG, _NESTED_SCALAR_CONFIG], ids=["vector", "scalar"]
)
@pytest.mark.parametrize("shape", [(8, 256), (6, 250)], ids=["full", "partial"])
def test_uniform_load_then_uniform_store_of_one_element_matches_reference(
    shape: tuple[int, int], config: dict[str, object]
) -> None:
    # Every column thread doubles the first column's element once.
    x = _small_integers(shape)
    out = torch.randint(1, 6, shape, device=CUDA_DEVICE).float()
    y = torch.full(shape, -7.0, device=CUDA_DEVICE)
    expected = out.clone()
    expected[:, ::256] *= 2.0
    result = _run(_double_first_column_beside_copy, (x, out, y), **config)
    torch.testing.assert_close(out, expected, rtol=0, atol=0)
    torch.testing.assert_close(result, x, rtol=0, atol=0)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    "config", [_NESTED_CONFIG, _NESTED_SCALAR_CONFIG], ids=["vector", "scalar"]
)
@pytest.mark.parametrize("shape", [(8, 256), (6, 250)], ids=["full", "partial"])
def test_uniform_store_before_per_lane_stores_matches_reference(
    shape: tuple[int, int], config: dict[str, object]
) -> None:
    x = _small_integers(shape)
    out = torch.full(shape, -7.0, device=CUDA_DEVICE)
    result = _run(_zero_first_column_then_copy_plus_one, (x, out), **config)
    torch.testing.assert_close(result, x + 1.0, rtol=0, atol=0)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("shape", [(8, 256), (6, 250)], ids=["full", "partial"])
def test_idempotent_uniform_stores_match_reference(shape: tuple[int, int]) -> None:
    x = _small_integers(shape)
    out = torch.full(shape, -7.0, device=CUDA_DEVICE)
    result = _run(_copy_then_zero_first_column, (x, out), **_NESTED_CONFIG)
    expected = x.clone()
    expected[:, ::256] = 0.0
    torch.testing.assert_close(result, expected, rtol=0, atol=0)
    out = torch.randint(1, 6, shape, device=CUDA_DEVICE).float()
    y = torch.full(shape, -7.0, device=CUDA_DEVICE)
    result = _run(_zero_first_column_then_read, (x, out, y), **_NESTED_CONFIG)
    expected = out.clone()
    expected[:, ::256] = 0.0
    torch.testing.assert_close(result, expected + x, rtol=0, atol=0)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("shape", [(8, 256), (6, 250)], ids=["full", "partial"])
def test_device_loop_body_with_a_thread_axis_matches_reference(
    shape: tuple[int, int],
) -> None:
    x = _small_integers(shape)
    expected = x + x[:, _first_of_each_tile(shape[1], 64)] + 1.0
    result = _run(
        _inner_first_column_then_update_all, (x,), **_INNER_THREADED_COLUMNS_CONFIG
    )
    torch.testing.assert_close(result, expected, rtol=0, atol=0)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("shape", [(8, 256), (6, 250)], ids=["full", "partial"])
def test_loop_invariant_read_in_a_device_loop_matches_reference(
    shape: tuple[int, int],
) -> None:
    # Iteration j + 1's read of column 0 sees iteration 0's update of it.
    x = _small_integers(shape)
    expected = x.clone()
    for start in range(0, shape[1], 64):
        first = expected[:, 0].clone()
        expected[:, start : start + 64] += first[:, None] + 1.0
    result = _run(
        _inner_column_zero_then_update_all, (x,), **_INNER_THREADED_COLUMNS_CONFIG
    )
    torch.testing.assert_close(result, expected, rtol=0, atol=0)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("shape", [(8, 256), (6, 250)], ids=["full", "partial"])
def test_gathered_read_before_a_per_lane_store_matches_reference(
    shape: tuple[int, int],
) -> None:
    # One thread per element: every thread's gather of the reversed column
    # precedes every thread's store to its own column.  (With lane loops the
    # config is rejected: the CPU test.)  The columns are reversed within
    # each tile: the barrier orders the threads of one block, and a gather
    # from another block's columns would race with that block's stores.
    x = _small_integers(shape)
    width = _THREADED_TILE_CONFIG["block_sizes"][1]
    perm = torch.cat(
        [
            torch.arange(
                min(start + width, shape[1]) - 1, start - 1, -1, device=CUDA_DEVICE
            )
            for start in range(0, shape[1], width)
        ]
    )
    y = torch.full(shape, -7.0, device=CUDA_DEVICE)
    expected = x[:, perm]
    result = _run(_gather_then_zero, (x, perm, y), **_THREADED_TILE_CONFIG)
    torch.testing.assert_close(result, expected, rtol=0, atol=0)
    assert not x.any()


def _compiled(kernel: object, args: tuple[object, ...], **config: object) -> object:
    bound = kernel.bind(args)  # pyrefly: ignore [missing-attribute]
    return bound.compile_config(helion.Config.from_dict(config))


_RUNS = 5


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("shape", [(8, 257), (6, 251), (16, 1025)])
def test_carry_from_the_previous_tile_matches_reference(
    shape: tuple[int, int],
) -> None:
    # Iteration j's uniform read of column begin - 1 is iteration j - 1's
    # per-thread store of it: the barrier closing the body orders them.
    # Several runs: without it the outcome depends on the warps' timing.
    run = _compiled(
        _carry_previous_column, (_small_integers(shape),), **_DEVICE_LOOP_COLUMNS_CONFIG
    )
    for _ in range(_RUNS):
        x = _small_integers(shape)
        expected = x.clone()
        for start in range(1, shape[1], 64):
            carry = expected[:, start - 1].clone()
            expected[:, start : start + 64] += carry[:, None]
        torch.testing.assert_close(run(x), expected, rtol=0, atol=0)  # pyrefly: ignore [not-callable]


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("shape", [(8, 257), (6, 251), (16, 1025)])
def test_carry_to_the_next_tile_matches_reference(shape: tuple[int, int]) -> None:
    # Iteration j stores the first column of tile j + 1 per thread, which
    # iteration j + 1 reads uniformly.
    run = _compiled(
        _carry_to_the_next_tile,
        (_small_integers(shape),),
        **_DEVICE_LOOP_COLUMNS_CONFIG,
    )
    n = shape[1] - 1
    for _ in range(_RUNS):
        x = _small_integers(shape)
        expected = x.clone()
        for start in range(0, n, 64):
            carry = expected[:, start].clone()
            expected[:, start + 1 : min(start + 64, n) + 1] += carry[:, None]
        torch.testing.assert_close(run(x), expected, rtol=0, atol=0)  # pyrefly: ignore [not-callable]


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    "config",
    [_REPEATED_INNER_LOOP_CONFIG, _REPEATED_INNER_LOOP_WIDE_CONFIG],
    ids=["two_row_threads", "one_row_thread"],
)
@pytest.mark.parametrize("shape", [(8, 64), (6, 60), (8, 128)])
def test_repeated_inner_loop_matches_reference(
    shape: tuple[int, int], config: dict[str, object]
) -> None:
    # Outer iteration j + 1's inner loop reads column 0, which outer
    # iteration j's inner loop stored from one thread: the barrier closing the
    # outer body orders them (with one inner iteration nothing else does).
    block = config["block_sizes"][2]  # pyrefly: ignore [bad-index, unsupported-operation]
    run = _compiled(_repeat_first_column_update, (_small_integers(shape),), **config)
    for _ in range(_RUNS):
        x = _small_integers(shape)
        expected = x.clone()
        for _repeat in range(8):
            for start in range(0, shape[1], block):
                first = expected[:, start].clone()
                expected[:, start : start + block] += first[:, None]
        torch.testing.assert_close(run(x), expected, rtol=0, atol=0)  # pyrefly: ignore [not-callable]


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("shape", [(8, 320), (6, 314), (16, 1088)])
def test_two_loops_over_one_block_size_match_reference(shape: tuple[int, int]) -> None:
    # Loop 2's uniform read of the next tile's first column is loop 1's
    # per-thread update of it (and the mirror: loop 2's per-thread update
    # must not overtake loop 1's read): the barrier between the loops.
    n = shape[1] - 64
    columns = torch.arange(n, device=CUDA_DEVICE)
    source = (columns // 64) * 64 + 64
    run = _compiled(
        _two_loops_over_one_block_size,
        (_small_integers(shape), _small_integers(shape)),
        **_SHARED_BLOCK_SIZE_CONFIG,
    )
    mirror = _compiled(
        _two_loops_over_one_block_size_war,
        (_small_integers(shape), _small_integers(shape)),
        **_SHARED_BLOCK_SIZE_CONFIG,
    )
    for _ in range(_RUNS):
        x = _small_integers(shape)
        y = torch.full(shape, -7.0, device=CUDA_DEVICE)
        updated = x.clone()
        updated[:, :n] += 1.0
        expected = y.clone()
        expected[:, :n] = updated[:, source]
        torch.testing.assert_close(run(x, y), expected, rtol=0, atol=0)  # pyrefly: ignore [not-callable]
        torch.testing.assert_close(x, updated, rtol=0, atol=0)
        x = _small_integers(shape)
        y = torch.full(shape, -7.0, device=CUDA_DEVICE)
        expected = y.clone()
        expected[:, :n] = x[:, source]
        updated = x.clone()
        updated[:, :n] += 1.0
        torch.testing.assert_close(mirror(x, y), expected, rtol=0, atol=0)  # pyrefly: ignore [not-callable]
        torch.testing.assert_close(x, updated, rtol=0, atol=0)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("shape", [(8, 320), (6, 314)])
def test_six_loops_over_one_block_size_match_reference(shape: tuple[int, int]) -> None:
    # Loop k + 1's uniform read of the next tile's first column is loop k's
    # per-thread update of it: the barrier between each pair of loops.
    n = shape[1] - 64
    columns = torch.arange(n, device=CUDA_DEVICE)
    source = (columns // 64) * 64 + 64
    run = _compiled(
        _six_loops_over_one_block_size,
        (_small_integers(shape), _small_integers(shape)),
        **_SHARED_BLOCK_SIZE_CONFIG,
    )
    for _ in range(_RUNS):
        x = _small_integers(shape)
        y = torch.full(shape, -7.0, device=CUDA_DEVICE)
        updated = x.clone()
        updated[:, :n] += 1.0
        for _loop in range(4):
            updated[:, :n] = updated[:, :n] + updated[:, source]
        expected = y.clone()
        expected[:, :n] = updated[:, source]
        torch.testing.assert_close(run(x, y), expected, rtol=0, atol=0)  # pyrefly: ignore [not-callable]
        torch.testing.assert_close(x, updated, rtol=0, atol=0)


def _backwards_reference(
    kernel: object, x: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    """``out`` after the program, its device loop iterated in order (blocks of 32 columns)."""
    x = x.clone()
    out = out.clone()
    for start in range(0, x.shape[0], 8):
        rows = slice(start, start + 8)
        for begin in range(0, 2048, 32):
            if kernel is _store_then_read_moving_backwards:
                x[start, 32 + 2164 - begin] = -1.0
            value = x[start, 2100 - begin].clone()
            out[rows, begin : begin + 32] = out[rows, begin : begin + 32] * 0.0 + value
            if kernel is not _store_then_read_moving_backwards:
                x[start, 32 + 2164 - begin] = -1.0
    return out


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("kernel", _BACKWARDS_KERNELS)
@pytest.mark.parametrize("shape", [(8, 4096), (16, 4096)])
def test_accesses_moving_backwards_match_reference(
    kernel: object, shape: tuple[int, int]
) -> None:
    # Iteration j + 3's uniform store lands on the column iteration j read
    # uniformly: the barrier closing the body keeps every thread's read of
    # iteration j ahead of any thread's store of iteration j + 3 (without it
    # a warp three iterations ahead overwrote the column in every run).
    run = _compiled(
        kernel,
        (_small_integers(shape), _small_integers(shape)),
        **_DEVICE_LOOP_ROWS_PER_THREAD_CONFIG,
    )
    for _ in range(_RUNS):
        x = _small_integers(shape)
        out = torch.full(shape, -7.0, device=CUDA_DEVICE)
        expected = _backwards_reference(kernel, x, out)
        torch.testing.assert_close(run(x, out), expected, rtol=0, atol=0)  # pyrefly: ignore [not-callable]


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("shape", [(8, 256), (6, 250)], ids=["full", "partial"])
def test_uniform_read_modify_write_in_a_device_loop_matches_reference(
    shape: tuple[int, int],
) -> None:
    # One row per thread: the barrier between the uniform read and the
    # uniform store of the element orders the threads.
    run = _compiled(
        _uniform_read_modify_write_in_a_device_loop,
        (_small_integers(shape), _small_integers(shape)),
        **_DEVICE_LOOP_ROWS_PER_THREAD_CONFIG,
    )
    for _ in range(_RUNS):
        x = _small_integers(shape)
        out = torch.full(shape, -7.0, device=CUDA_DEVICE)
        expected_x = x.clone()
        expected = out.clone()
        for start in range(0, shape[0], 8):
            rows = slice(start, min(start + 8, shape[0]))
            for begin in range(0, shape[1], 32):
                value = expected_x[start, begin].clone()
                expected[rows, begin : begin + 32] = (
                    expected[rows, begin : begin + 32] * 0.0 + value
                )
                expected_x[start, begin] = value + 1.0
        torch.testing.assert_close(run(x, out), expected, rtol=0, atol=0)  # pyrefly: ignore [not-callable]
        torch.testing.assert_close(x, expected_x, rtol=0, atol=0)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_uniform_read_modify_write_in_a_repeated_device_loop_rejects_the_config_on_device() -> (
    None
):
    # Rows over two threads and a lane loop of two: the grid's lane loop runs
    # the device loop whole once per lane, and the second pass would read the
    # elements the first pass incremented (accepted, it doubled every
    # increment in every run).
    shape = (8, 256)
    with pytest.raises(exc.BackendUnsupported, match="repeated whole once per"):
        _run(
            _uniform_read_modify_write_in_a_device_loop,
            (_small_integers(shape), _small_integers(shape)),
            **_DEVICE_LOOP_COLUMNS_CONFIG,
        )


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    ("kernel", "config"),
    [
        pytest.param(
            _gather_rows_then_zero, _ROW_LANES_ON_ONE_THREAD_CONFIG, id="rows"
        ),
        pytest.param(
            _gather_then_zero, _COLUMN_LANES_ON_ONE_THREAD_CONFIG, id="columns"
        ),
    ],
)
def test_gathered_store_conflict_on_a_single_thread_axis_rejects_the_config_on_device(
    kernel: object, config: dict[str, object]
) -> None:
    # The lanes of the gathered axis run on one thread: no barrier orders
    # them as the program does, so the config is rejected (accepted, it ran
    # every lane past the middle on the zeroed elements).
    shape = (8, 256)
    x = _small_integers(shape)
    if kernel is _gather_rows_then_zero:
        i = torch.arange(shape[0], device=CUDA_DEVICE)
        index = (i // 2) * 2 + (1 - i % 2)
    else:
        index = torch.arange(shape[1] - 1, -1, -1, device=CUDA_DEVICE)
    y = torch.full(shape, -7.0, device=CUDA_DEVICE)
    with pytest.raises(exc.BackendUnsupported, match="across the lanes"):
        _run(kernel, (x, index, y), **config)


def _mapped_reference(
    kernel: object, x: torch.Tensor, v: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """``y`` and ``x`` after the program: the mapped read of ``x``, then ``x = v``."""
    if kernel is _read_next_then_store:
        y = torch.cat([x[1:], torch.zeros_like(x[:1])])
    elif kernel is _read_reversed_then_store:
        y = x.flip(0)
    elif kernel is _read_wrapped_then_store:
        y = x.roll(-1, 0)
    else:
        y = torch.cat([x[:, 1:], torch.zeros_like(x[:, :1])], dim=1)
    return y, v.clone()


_MAPPED_KERNELS_1D = [
    pytest.param(_read_next_then_store, id="next"),
    pytest.param(_read_reversed_then_store, id="reversed"),
    pytest.param(_read_wrapped_then_store, id="wrapped"),
]


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("kernel", _MAPPED_KERNELS_1D)
def test_mapped_read_beside_the_store_matches_reference(kernel: object) -> None:
    # One element per thread: the neighbour's, the reversed or the wrapped
    # element is another thread's, and the barrier between the read and the
    # store keeps the read ahead of that thread's store.  Several runs: the
    # outcome without it depends on the warps' timing.
    shape = (256,)
    run = _compiled(
        kernel,
        tuple(_small_integers(shape) for _ in range(3)),
        **_ONE_ELEMENT_PER_THREAD_CONFIG,
    )
    for _ in range(_RUNS):
        x = _small_integers(shape)
        v = _small_integers(shape)
        y = torch.full(shape, -7.0, device=CUDA_DEVICE)
        expected_y, expected_x = _mapped_reference(kernel, x, v)
        run(x, v, y)  # pyrefly: ignore [not-callable]
        torch.testing.assert_close(y, expected_y, rtol=0, atol=0)
        torch.testing.assert_close(x, expected_x, rtol=0, atol=0)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("kernel", _MAPPED_KERNELS_1D)
def test_mapped_read_in_a_lane_loop_rejects_the_config_on_device(
    kernel: object,
) -> None:
    # Eight lanes per thread in one rolled loop: lane 7 reads the next
    # thread's first element after that thread's lane 0 stored it (the
    # reversed and wrapped reads meet other lanes likewise), which no
    # barrier orders; the config is rejected (accepted, it was wrong in
    # every run).
    shape = (256,)
    with pytest.raises(exc.BackendUnsupported, match="across the lanes"):
        _run(
            kernel,
            tuple(_small_integers(shape) for _ in range(3)),
            **_EIGHT_LANES_PER_THREAD_CONFIG,
        )


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_a_store_through_loaded_rows_matches_reference() -> None:
    # Without the barrier every launch was wrong.
    v = torch.arange(8.0, device=CUDA_DEVICE)[:, None].expand(8, 1024).contiguous()
    rows = torch.zeros(1024, dtype=torch.int32, device=CUDA_DEVICE)
    x = torch.full((512, 2048), -1.0, device=CUDA_DEVICE)
    expected = x.clone()
    for i in range(8):
        expected[::8, 32 * i : 32 * i + 1024] = i
    run = _compiled(
        _store_through_rows_in_a_loop,
        (x, rows, v),
        block_sizes=[1],
        num_threads=[1, 1024],
    )
    run(x, rows, v)  # pyrefly: ignore [not-callable]
    torch.testing.assert_close(x, expected, rtol=0, atol=0)


@pytest.mark.parametrize(
    ("leader", "slot", "barriers"),
    [
        # The first thread of each row hands the row its own value, by which some rows
        # make the second store and others do not.
        ("cute.arch.thread_idx()[0] == 0", "cute.arch.thread_idx()[1]", 2),
        # One thread hands its value to all.
        (
            "cute.arch.thread_idx()[0] == 0 and cute.arch.thread_idx()[1] == 0",
            "cutlass.Int32(0)",
            1,
        ),
    ],
    ids=["row", "all"],
)
def test_a_value_from_shared_memory_varies_along_the_axes_of_its_slot(
    leader: str, slot: str, barriers: int
) -> None:
    source = f"""
buffer = cute.make_tensor(cute.arch.alloc_smem(cutlass.Int32, 4), (4,))
if {leader}:
    buffer[{slot}] = {_pointer("flags", "cute.arch.thread_idx()[1]")}.load()
cute.arch.sync_threads()
shared = buffer[{slot}]
{_pointer("x", "0")}.store(1)
if shared > 0:
    {_pointer("x", "0")}.store(2)
"""
    items: list[ast.AST | LanePlacement] = list(ast.parse(source).body)
    add_thread_barriers(
        items,
        [],
        rename_groups={},
        axis_sizes={0: 16, 1: 4},
        definitions=[],
        masks=frozenset(),
    )
    assert _kinds(items).count("sync") == barriers, _kinds(items)


@pytest.mark.parametrize("body", ["own", "any", "row"])
def test_the_stores_between_a_store_and_a_load_are_looked_up_once(body: str) -> None:
    """32 stores of the same elements on all threads, then 32 loads.

    - "own": each load reads the element of one store.
    - "any": each load can read all of them (``x[(t + k) % 32]``).
    - "row": 32 stores of row 0 stand in between.  They can meet the first ones, whose
      row only the launch knows, but not the loads of row 1.

    To ask for each pair of a store and a load which stores meet both took 17,000
    comparisons for "any" and 85,000 for "row".
    """
    count = 32
    bounds = [sympy.Integer(k) for k in range(count + 1)]
    cells = [(bounds[k], bounds[k + 1]) for k in range(count)]
    whole = (bounds[0], bounds[count])
    lines: list[tuple[str, tuple[object, ...]]] = []
    if body == "row":
        for k in range(count):
            lines.append((f"{_pointer('x', 'r', str(k))}.store(1)", (None, cells[k])))
        for k in range(count):
            between = _pointer("x", "0", f"(cute.arch.thread_idx()[0] + {k}) % 32")
            lines.append((f"{between}.store(2)", (cells[0], whole)))
        for k in range(count):
            load = _pointer("x", "1", f"(cute.arch.thread_idx()[0] + {k}) % 32")
            lines.append((f"value_{k} = {load}.load()", (cells[1], whole)))
    else:
        for k in range(count):
            lines.append((f"{_pointer('x', str(k))}.store(1)", (cells[k],)))
        for k in range(count):
            term = (
                str(k) if body == "own" else f"(cute.arch.thread_idx()[0] + {k}) % 32"
            )
            region = cells[k] if body == "own" else whole
            lines.append((f"value_{k} = {_pointer('x', term)}.load()", (region,)))
    items: list[ast.AST | LanePlacement] = list(itertools.starmap(_tagged, lines))
    with patch.object(
        lane_barriers, "_disjoint", wraps=lane_barriers._disjoint
    ) as compared:
        add_thread_barriers(
            items,
            [],
            rename_groups={},
            axis_sizes={0: 32},
            definitions=[],
            masks=frozenset(),
        )
    pairs = len(lines) * (len(lines) - 1) // 2
    assert 0 < compared.call_count < 4 * pairs


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _store_again_on_some_threads(x: torch.Tensor) -> None:
    for b, c in hl.tile([x.size(0), 1024], block_size=[1, 1024]):
        x[b, 0] = 1.0
        value = torch.full([b, c], 2.0, dtype=x.dtype, device=x.device)
        some = c.index[None, :] < 32
        hl.store(x, [b.index[:, None], 0], value, extra_mask=some)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _store_on_other_threads_in_each_iteration(x: torch.Tensor) -> None:
    # The upper half of the threads stores a one, then the lower half a two.
    for b, c in hl.tile([x.size(0), 1024], block_size=[1, 1024]):
        for i in hl.grid(2):
            one = torch.full([b, c], 1.0, dtype=x.dtype, device=x.device)
            half = ((c.index + 512 * i) % 1024)[None, :] >= 512
            hl.store(x, [b.index[:, None], 0], one * (i + 1), extra_mask=half)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _load_behind_two_stores(x: torch.Tensor, y: torch.Tensor) -> None:
    for r, c in hl.tile([x.size(0), 2048], block_size=[1, 2048]):
        x[r, 0] = 1.0
        x[r, 0] = 2.0
        y[r, c] = x[r, 0][:, None].expand(r, c)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _load_behind_a_store(x: torch.Tensor, y: torch.Tensor) -> None:
    for r, c in hl.tile([x.size(0), 2048], block_size=[1, 2048]):
        x[r, 0] = 2.0
        x[r, 1] = 1.0
        y[r, c] = x[r, 0][:, None].expand(r, c)


_TWO_STORES = "x[0].store(1)\nx[0].store(2)\n"


@pytest.mark.parametrize(
    ("body", "expected"),
    [
        # The one of another thread can come behind this thread's own two.
        (f"{_TWO_STORES}w = x[0].load()", "stmt stmt sync stmt"),
        (f"{_TWO_STORES}if t0 < 32: w = x[0].load()", "stmt stmt sync if"),
        (
            "x[0].store(1)\nif t0 > 5: x[0].store(2)\nw = x[0].load()",
            "stmt sync if sync stmt",
        ),
        # Each store has the value that the load finds.
        ("x[0].store(1)\nw = x[0].load()", "stmt stmt"),
        (
            "x[0].store(1)\nx[1].store(2)\nw = x[0].load()\ny[t0].store(w)",
            "stmt stmt stmt stmt",
        ),
        # A thread that has its own element loads what it has stored.
        ("x[t0].store(1)\nx[t0].store(2)\nw = x[t0].load()", "stmt stmt stmt"),
    ],
)
def test_a_load_behind_two_stores_gets_a_barrier(body: str, expected: str) -> None:
    source = re.sub(
        r"\b([xy])\[(.*?)\]", lambda match: _pointer(match[1], match[2]), body
    )
    source = source.replace("t0", "cute.arch.thread_idx()[0]")
    items: list[ast.AST | LanePlacement] = list(ast.parse(source).body)
    add_thread_barriers(
        items,
        [],
        rename_groups={},
        axis_sizes={0: 64},
        definitions=[],
        masks=frozenset(),
    )
    kinds = zip(_kinds(items), items, strict=True)
    found = ["if" if isinstance(item, ast.If) else kind for kind, item in kinds]
    assert " ".join(found) == expected


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _load_in_a_branch_behind_two_stores(
    x: torch.Tensor, y: torch.Tensor, flag: torch.Tensor
) -> None:
    for r, c in hl.tile([x.size(0), 1024], block_size=[1, 1024]):
        x[r, 0] = 1.0
        x[r, 0] = 2.0
        if flag[0] > 0:
            y[r, c] = x[r, 0][:, None].expand(r, c)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _load_of_the_iteration_before(
    x: torch.Tensor, y: torch.Tensor, flag: torch.Tensor
) -> None:
    for r, c in hl.tile([x.size(0), 1024], block_size=[1, 1024]):
        for _i in hl.grid(3):
            if flag[0] > 0:
                y[r, c] = x[r, 0][:, None].expand(r, c)
            x[r, 0] = 1.0
            x[r, 0] = 2.0


@pytest.mark.parametrize(
    ("kernel", "barriers"),
    [(_load_in_a_branch_behind_two_stores, 1), (_load_of_the_iteration_before, 2)],
)
def test_a_load_in_a_branch_waits_for_the_stores_ahead_of_it(
    kernel: helion.Kernel, barriers: int
) -> None:
    args = (torch.empty(16, 2), torch.empty(16, 1024), torch.empty(2))
    code = _generate(kernel, args)
    function = _kernel_function(code)
    assert len(_barriers(function)) == barriers, code


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    "kernel", [_load_in_a_branch_behind_two_stores, _load_of_the_iteration_before]
)
def test_a_load_in_a_branch_behind_two_stores_matches_reference(
    kernel: helion.Kernel,
) -> None:
    flag = torch.ones(2, device=CUDA_DEVICE)
    for _ in range(_RUNS):
        x = torch.full((512, 2), 2.0, device=CUDA_DEVICE)
        y = torch.zeros(512, 1024, device=CUDA_DEVICE)
        kernel(x, y, flag)
        assert torch.equal(y, torch.full_like(y, 2.0))


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _load_behind_two_stores_beside_sums(
    x: torch.Tensor, y: torch.Tensor, w: torch.Tensor
) -> None:
    for r, c in hl.tile([x.size(0), 2048], block_size=[1, 2048]):
        for k in hl.tile(w.size(1), block_size=64):
            x[r, 1] = w[r, k].sum(-1)
        x[r, 0] = 1.0
        x[r, 0] = 2.0
        y[r, c] = x[r, 0][:, None].expand(r, c)


@pytest.mark.parametrize(
    ("kernel", "ends"),
    [
        (_load_behind_two_stores, True),
        (_load_behind_a_store, False),
        (_load_behind_two_stores_beside_sums, True),
    ],
)
def test_a_lane_waits_before_it_stores_an_older_value_again(
    kernel: helion.Kernel, ends: bool
) -> None:
    args = (torch.empty(16, 2), torch.empty(16, 2048), torch.empty(16, 128))
    code = _generate(
        kernel, args[: 2 + (kernel is _load_behind_two_stores_beside_sums)]
    )
    (lanes,) = _loops(_kernel_function(code), "lane_1")
    assert sum(map(is_barrier, lanes.body)) == 1 + ends, code
    assert is_barrier(lanes.body[-1]) == ends, code


@helion.kernel(
    backend="cute",
    static_shapes=True,
    autotune_effort="none",
    cute_region_fission=False,
)
def _product_of_a_product(
    x: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    out: torch.Tensor,
) -> None:
    for r in hl.tile(x.size(0), block_size=16):
        for k in hl.tile(a.size(1), block_size=16):
            c[r, k] = x[r, :] @ a[:, k]
        for n in hl.tile(b.size(1), block_size=16):
            total = hl.zeros([r, n])
            for k in hl.tile(b.size(0), block_size=16):
                total = torch.addmm(total, c[r, k], b[k, n])
            out[r, n] = total


def test_a_lane_with_a_row_of_its_own_waits_for_no_other_lane() -> None:
    # Each lane is a row.  All threads store the row of ``c`` in a loop, and then load
    # it.  The next lane stores another row, so none waits at the end of a lane.
    args = tuple(torch.empty(128, 128) for _ in range(5))
    code = _generate(_product_of_a_product, args)
    (rows,) = _loops(_kernel_function(code), "lane_0")
    assert any(map(is_barrier, rows.body)), code
    assert not is_barrier(rows.body[-1]), code


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _store_on_other_lanes_in_each_iteration(x: torch.Tensor) -> None:
    for b, c in hl.tile([x.size(0), 2048], block_size=[1, 2048]):
        for i in hl.grid(2):
            one = torch.full([b, c], 1.0, dtype=x.dtype, device=x.device)
            half = ((c.index + 1024 * i) % 2048)[None, :] >= 1024
            hl.store(x, [b.index[:, None], 0], one * (i + 1), extra_mask=half)


def test_a_lane_that_skips_the_last_store_of_a_loop_is_rejected() -> None:
    # Of the two columns of a thread one stores in the first iteration and the other
    # in the second.  Each lane runs both, so the first store can come last.
    with pytest.raises(exc.BackendUnsupported, match="lanes' passes interleave"):
        _generate(_store_on_other_lanes_in_each_iteration, (torch.empty(16, 16),))


_TILE_SIZE = 1024


@helion.kernel(backend="cute", static_shapes=False, autotune_effort="none")
def _two_stores_with_a_constant_size(x: torch.Tensor, columns: torch.Tensor) -> None:
    for row, tile in hl.tile([x.size(0), 1024], block_size=[1, _TILE_SIZE]):
        zero = tile.index[None, :].to(x.dtype) * 0
        x[row.index[:, None], columns[0, tile][None, :]] = zero
        x[row.index[:, None], columns[1, tile][None, :]] = zero + 1


@helion.kernel(backend="cute", static_shapes=False, autotune_effort="none")
def _two_stores_with_an_argument_for_the_size(
    x: torch.Tensor, columns: torch.Tensor, size: int
) -> None:
    for row, tile in hl.tile([x.size(0), 1024], block_size=[1, size]):
        zero = tile.index[None, :].to(x.dtype) * 0
        x[row.index[:, None], columns[0, tile][None, :]] = zero
        x[row.index[:, None], columns[1, tile][None, :]] = zero + 1


@pytest.mark.parametrize(
    ("kernel", "size"),
    [
        (_two_stores_with_a_constant_size, ()),
        (_two_stores_with_an_argument_for_the_size, (1024,)),
    ],
)
def test_the_threads_of_an_axis_that_only_the_launch_sizes_are_ordered(
    kernel: helion.Kernel, size: tuple[int, ...]
) -> None:
    args = (torch.empty(16, 1024), torch.empty(2, 1024, dtype=torch.int32), *size)
    with mock_cuda_unavailable():
        bound = cpu_bind(kernel, args)
        code = bound.to_code(bound.config_spec.default_config())
    first, second = (match.start() for match in re.finditer(r"\.store\(", code))
    assert first < code.index("cute.arch.sync_threads()") < second, code
    assert "block=_cute_checked_block_dims((_BLOCK_SIZE_1, 1, 1))" in code


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    ("kernel", "size"),
    [
        (_two_stores_with_a_constant_size, ()),
        (_two_stores_with_an_argument_for_the_size, (1024,)),
    ],
)
def test_the_last_store_wins_on_an_axis_that_only_the_launch_sizes(
    kernel: helion.Kernel, size: tuple[int, ...]
) -> None:
    column = torch.arange(1024, device=CUDA_DEVICE, dtype=torch.int32)
    x = torch.full((512, 1024), -1.0, device=CUDA_DEVICE)
    kernel(x, torch.stack([column, column ^ 512]), *size)
    assert torch.equal(x, torch.ones_like(x))


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _grid_that_counts_down_in_the_second_loop(x: torch.Tensor, y: torch.Tensor) -> None:
    for row in hl.tile(8):
        for column in hl.tile(8):
            for part in hl.tile(0, 4, block_size=2):
                y[row, column] = x[row, column] + part.begin
            for part in hl.tile(0, 4, block_size=2):
                for step in hl.grid(2, -1, -1):
                    y[row, column] = x[row, column] + part.begin + step


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _grid_with_an_argument_for_the_step(
    x: torch.Tensor, y: torch.Tensor, size: int
) -> None:
    for row, column in hl.tile([8, 64]):
        for step in hl.grid(0, 8, size):
            if x[row, column] > step:
                y[row, column] = y[row, column] - 1


def test_the_step_of_a_grid_is_no_number_of_threads() -> None:
    # No other thread has the element, and no barrier could stand in the branch.
    code = _generate(
        _grid_with_an_argument_for_the_step,
        (torch.empty(8, 64), torch.empty(8, 64), 2),
        block_sizes=[8, 32],
    )
    assert "block=(8, 32, 1)" in code, code
    assert "cute.arch.sync_threads()" not in code, code


def test_a_grid_that_counts_down_behind_three_tiles_has_one_thread() -> None:
    # Each tile has an axis of the launch.  The grid would be the fourth, and its step
    # of -1 stands where another loop has the number of its threads.
    code = _generate(
        _grid_that_counts_down_in_the_second_loop,
        (torch.empty(8, 8), torch.empty(8, 8)),
        block_sizes=[8, 8],
    )
    assert "block=(8, 8, 1)" in code, code


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _atomics_under_a_lock(
    x: torch.Tensor, lock: torch.Tensor, rows: torch.Tensor
) -> None:
    for i in hl.tile(rows.size(0), block_size=64):
        row = rows[i]
        while hl.atomic_cas(lock, [row], 0, 1) == 1:
            pass
        hl.atomic_xchg(x, [row], 1)
        hl.atomic_add(x, [row], 1)
        hl.atomic_xchg(lock, [row], 0)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _atomics_under_a_lock_in_two_lanes(
    x: torch.Tensor, lock: torch.Tensor, rows: torch.Tensor
) -> None:
    for i in hl.tile(rows.size(0), block_size=2048):
        row = rows[i]
        while hl.atomic_cas(lock, [row], 0, 1) == 1:
            pass
        hl.atomic_xchg(x, [row], 1)
        hl.atomic_add(x, [row], 1)
        hl.atomic_xchg(lock, [row], 0)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _masked_store_under_a_lock(
    x: torch.Tensor, lock: torch.Tensor, rows: torch.Tensor
) -> None:
    for i in hl.tile(rows.size(0), block_size=64):
        row = rows[i]
        while hl.atomic_cas(lock, [row], 0, 1) == 1:
            pass
        x[0] = 1
        hl.store(x, [0], 2, extra_mask=i.index < 32)
        hl.atomic_xchg(lock, [row], 0)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _loops_with_an_atomic_under_a_lock(
    x: torch.Tensor, lock: torch.Tensor, rows: torch.Tensor
) -> None:
    for i in hl.tile(rows.size(0), block_size=64):
        row = rows[i]
        while hl.atomic_cas(lock, [row], 0, 1) == 1:
            pass
        for _ in hl.grid(2):
            x[row] = 1
            hl.atomic_add(rows, [i], 1)
        for _ in hl.grid(2):
            x[row] = 2
            hl.atomic_add(rows, [i], 1)
        hl.atomic_xchg(lock, [row], 0)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _update_under_a_lock_with_a_constant_size(
    x: torch.Tensor, lock: torch.Tensor, rows: torch.Tensor
) -> None:
    for i in hl.tile(rows.size(0), block_size=_TILE_SIZE):
        row = rows[i]
        while hl.atomic_cas(lock, [row], 0, 1) == 1:
            pass
        x[row] = x[row] + 1
        hl.atomic_xchg(lock, [row], 0)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _atomics_in_turn(x: torch.Tensor, lock: torch.Tensor, rows: torch.Tensor) -> None:
    # The first 32 threads go first, and tell the others through ``rows``.
    for i in hl.tile(64, block_size=64):
        row = i.index % 32
        while lock[row] != i.index // 32:
            pass
        hl.atomic_xchg(x, [row], 1)
        hl.atomic_add(x, [row], 1)
        hl.atomic_xchg(rows, [row], i.index // 32 + 1)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _atomics_in_turn_after_a_load(
    x: torch.Tensor, lock: torch.Tensor, rows: torch.Tensor
) -> None:
    # The body of the loop loads again what the condition tests.
    for i in hl.tile(64, block_size=64):
        row = i.index % 32
        seen = lock[row]
        while seen != i.index // 32:
            seen = lock[row]
        hl.atomic_xchg(x, [row], 1)
        hl.atomic_add(x, [row], 1)
        hl.atomic_xchg(rows, [row], i.index // 32 + 1)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _atomics_behind_a_counted_loop(
    x: torch.Tensor, lock: torch.Tensor, rows: torch.Tensor
) -> None:
    for i in hl.tile(64, block_size=64):
        step = hl.zeros([], dtype=torch.int32)
        while step < rows[1]:
            hl.atomic_add(lock, [i], 1)
            step = step + 1
        hl.atomic_xchg(x, [i], 1)
        hl.atomic_add(x, [i.index ^ 32], 1)


@pytest.mark.parametrize(
    ("kernel", "barriers"),
    [
        (_atomics_under_a_lock, 0),
        (_atomics_under_a_lock_in_two_lanes, 0),
        (_masked_store_under_a_lock, 0),
        (_loops_with_an_atomic_under_a_lock, 0),
        (_update_under_a_lock_with_a_constant_size, 0),
        (_atomics_in_turn, 0),
        (_atomics_in_turn_after_a_load, 0),
        # This loop waits for no thread, although an atomic is in it.
        (_atomics_behind_a_counted_loop, 1),
    ],
)
def test_threads_that_wait_for_one_another_get_no_new_barrier(
    kernel: helion.Kernel, barriers: int
) -> None:
    # The thread that holds the lock would wait at the barrier for the threads that
    # wait for the lock.  ``lock`` and ``rows`` can share a storage only as two views of
    # one tensor.
    x, buffer, rows = (torch.empty(size, dtype=torch.int32) for size in (64, 64, 4096))
    shared = kernel in (_atomics_in_turn, _atomics_in_turn_after_a_load)
    args = (x, buffer[:], buffer[:] if shared else rows)
    with mock_cuda_unavailable():
        bound = cpu_bind(kernel, args)
        code = bound.to_code(bound.config_spec.default_config())
    assert len(_barriers(_kernel_function(code))) == barriers, code


@pytest.mark.parametrize("waits", [False, True])
@pytest.mark.parametrize(
    "body",
    [
        "j = 0\nif t0 < 32: j = 1\nx[j].store(1)\nx[1 - j].store(2)",
        "x[0].store(1)\nif t0 < 32: x[0].store(2)",
        "x[0].store(1)\nx[0].store(2)\nif t0 < 32: w = x[0].load()",
    ],
)
def test_no_store_gets_a_new_barrier_where_threads_wait(body: str, waits: bool) -> None:
    source = re.sub(r"\bx\[(.*?)\]", lambda match: _pointer("x", match[1]), body)
    source = source.replace("t0", "cute.arch.thread_idx()[0]")
    items: list[ast.AST | LanePlacement] = list(ast.parse(source).body)
    add_thread_barriers(
        items,
        [],
        rename_groups={},
        axis_sizes={0: 64},
        definitions=[],
        masks=frozenset(),
        waits=waits,
    )
    assert _kinds(items).count("sync") == (not waits), _kinds(items)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _update_under_a_lock_on_two_axes(
    x: torch.Tensor, lock: torch.Tensor, rows: torch.Tensor
) -> None:
    for i, j in hl.tile([rows.size(0), 8], block_size=[_TILE_SIZE, 8]):
        spot = (i.index[:, None] & 7) * 8 + j.index[None, :]
        while hl.atomic_cas(lock, [spot], 0, 1) == 1:
            pass
        x[i, 0] = x[i, 0] + 1
        hl.atomic_xchg(lock, [spot], 0)


def test_a_lock_beside_a_race_on_an_axis_that_only_the_launch_sizes_is_rejected() -> (
    None
):
    # The eight threads of the second axis race on ``x`` and get a barrier.  The other
    # axis brings more threads to it, which may wait for the lock.
    args = (
        torch.empty(4096, 2, dtype=torch.int32),
        torch.empty(64, dtype=torch.int32),
        torch.empty(4096, dtype=torch.int32),
    )
    with mock_cuda_unavailable():
        bound = cpu_bind(_update_under_a_lock_on_two_axes, args)
        with pytest.raises(exc.BackendUnsupported, match="the body combines threads"):
            bound.to_code(bound.config_spec.default_config())


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _exchange_then_add(x: torch.Tensor) -> None:
    for r, c in hl.tile([x.size(0), 1024], block_size=[1, 1024]):
        hl.atomic_xchg(x, [r.index[:, None], c.index[None, :]], 1)
        beside = (c.index + 512) % 1024
        hl.atomic_add(x, [r.index[:, None], beside[None, :]], 1)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _largest_of_a_tile_read_back(
    x: torch.Tensor, y: torch.Tensor, v: torch.Tensor
) -> None:
    for i in hl.tile(v.size(0), block_size=64):
        hl.atomic_max(x, [i.begin], v[i])
        y[i] = hl.atomic_max(x, [i.begin], v[i])


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _bits_then_a_one(x: torch.Tensor) -> None:
    # The bits make 2**-126 of each zero, which the one swallows.
    words = x.view(torch.int32)
    for i in hl.tile(x.size(0), block_size=64):
        hl.atomic_add(words, [i], 1 << 23)
        hl.atomic_add(x, [i.begin + (i.index - i.begin + 32) % 64], 1.0)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_atomics_wait_for_those_of_the_whole_tile() -> None:
    v = torch.arange(65536, device=CUDA_DEVICE, dtype=torch.int32)
    x, y = torch.zeros(2, 65536, device=CUDA_DEVICE, dtype=torch.int32)
    _largest_of_a_tile_read_back(x, y, v)
    assert torch.equal(y, v | 63)
    ones = torch.zeros(65536, device=CUDA_DEVICE)
    _bits_then_a_one(ones)
    assert torch.equal(ones, torch.ones_like(ones))


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_an_add_stays_behind_the_exchange_of_its_element() -> None:
    x = torch.zeros(512, 1024, device=CUDA_DEVICE, dtype=torch.int32)
    _exchange_then_add(x)
    assert torch.equal(x, torch.full_like(x, 2))


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _store_beside_an_atomic(
    x: torch.Tensor, p: torch.Tensor, v: torch.Tensor, hits: torch.Tensor
) -> None:
    for r, c in hl.tile([x.size(0), 1024], block_size=[1, 1024]):
        for i in hl.grid(2):
            for k in hl.grid(2):
                x[r.index[:, None], k, p[i, c][None, :]] = v[i, c][None, :]
                hl.atomic_add(hits, [c], 1)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_a_store_beside_an_atomic_matches_reference() -> None:
    column = torch.arange(1024, device=CUDA_DEVICE, dtype=torch.int32)
    x = torch.full((256, 2, 1024), -1.0, device=CUDA_DEVICE)
    hits = torch.zeros(1024, device=CUDA_DEVICE, dtype=torch.int32)
    v = torch.arange(2.0, device=CUDA_DEVICE)[:, None].expand(2, 1024).contiguous()
    _store_beside_an_atomic(x, torch.stack([column, column ^ 512]), v, hits)
    assert torch.equal(x, torch.ones_like(x))
    assert torch.equal(hits, torch.full_like(hits, 4 * 256))


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _store_two_sums(x: torch.Tensor, n: torch.Tensor) -> None:
    # The threads of a row take both sums, and store the first before the second.
    for i in hl.tile(16):
        x[i] = n[i, 0][:, None].expand(-1, 16).sum(-1)
        x[i] = n[i, 0][:, None].expand(-1, 8).sum(-1)


def _stores_of_two_sums(**config: object) -> list[ast.stmt]:
    """The two stores, between which there is a barrier."""
    args = (torch.empty(16, dtype=torch.int64), torch.empty(16, 1, dtype=torch.int32))
    code = _generate(_store_two_sums, args, block_sizes=[16], **config)
    function = _kernel_function(code)
    stores = [
        index
        for index, statement in enumerate(function.body)
        if ".store(" in ast.unparse(statement)
    ]
    assert len(stores) == 2, ast.unparse(function)
    between = function.body[stores[0] : stores[1]]
    assert any(map(is_barrier, between)), ast.unparse(function)
    return [function.body[index] for index in stores]


def test_the_second_of_two_sums_is_stored_behind_a_barrier() -> None:
    _stores_of_two_sums()


def test_the_leader_of_a_reduction_stores_after_the_other_threads() -> None:
    # A thread count of its own gives the second sum an axis of its own: one thread of
    # four warps leads it, and one of each warp the first.
    stores = _stores_of_two_sums(num_threads=[0, 0, 8])
    assert all(isinstance(store, ast.If) for store in stores)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_the_second_of_two_sums_stays() -> None:
    n = torch.arange(1, 17, device=CUDA_DEVICE, dtype=torch.int32)[:, None]
    # (on the threads of the first sum, and on an axis of its own)
    for threads in ({}, {"num_threads": [0, 0, 8]}):
        x = torch.zeros(16, device=CUDA_DEVICE, dtype=torch.int64)
        run = _compiled(_store_two_sums, (x, n), block_sizes=[16], **threads)
        run(x, n)  # pyrefly: ignore [not-callable]
        assert torch.equal(x, 8 * n[:, 0].to(torch.int64))


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    "kernel",
    [_store_again_on_some_threads, _store_on_other_threads_in_each_iteration],
    ids=lambda kernel: kernel.name,
)
def test_the_last_store_of_some_threads_matches_reference(
    kernel: helion.Kernel,
) -> None:
    # Without the barrier every launch was wrong.
    x = torch.zeros(512, 16, device=CUDA_DEVICE)
    expected = x.clone()
    expected[:, 0] = 2.0
    kernel(x)
    torch.testing.assert_close(x, expected, rtol=0, atol=0)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_a_store_at_a_carried_offset_matches_reference() -> None:
    # Without the barrier every launch was wrong.
    v = torch.arange(8.0, device=CUDA_DEVICE)
    x = torch.full((512, 2048), -1.0, device=CUDA_DEVICE)
    expected = x.clone()
    for i in range(8):
        expected[:, 32 * i : 32 * i + 1024] = i
    run = _compiled(_store_at_an_offset_that_the_loop_carries, (x, v))
    run(x, v)  # pyrefly: ignore [not-callable]
    torch.testing.assert_close(x, expected, rtol=0, atol=0)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("shape", [(8, 64), (6, 60), (8, 128)])
def test_next_column_read_beside_the_store_matches_reference(
    shape: tuple[int, int],
) -> None:
    # The stencil neighbour along the column threads, rows over two threads
    # and two lanes: the barrier between the read and the store orders the
    # neighbour thread's store after the read.  Each column tile is its own
    # CTA, and nothing orders two CTAs: the last column of every tile but the
    # last may read the next tile's first column before or after its store.
    run = _compiled(
        _read_next_column_then_store,
        tuple(_small_integers(shape) for _ in range(3)),
        **_ONE_COLUMN_PER_THREAD_CONFIG,
    )
    block = _ONE_COLUMN_PER_THREAD_CONFIG["block_sizes"][1]
    tile_ends = torch.arange(
        block - 1, max(block, shape[1]) - 1, block, device=CUDA_DEVICE
    )
    for _ in range(_RUNS):
        x = _small_integers(shape)
        v = _small_integers(shape)
        y = torch.full(shape, -7.0, device=CUDA_DEVICE)
        expected_y, expected_x = _mapped_reference(_read_next_column_then_store, x, v)
        run(x, v, y)  # pyrefly: ignore [not-callable]
        stored = v[:, tile_ends + 1]
        expected_y[:, tile_ends] = torch.where(
            y[:, tile_ends] == stored, stored, expected_y[:, tile_ends]
        )
        torch.testing.assert_close(y, expected_y, rtol=0, atol=0)
        torch.testing.assert_close(x, expected_x, rtol=0, atol=0)
    with pytest.raises(exc.BackendUnsupported, match="across the lanes"):
        _run(
            _read_next_column_then_store,
            tuple(_small_integers(shape) for _ in range(3)),
            **_TWO_COLUMNS_PER_THREAD_CONFIG,
        )


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("shape", [(8, 2304), (32, 2304)])
def test_short_sibling_loop_over_one_block_size_matches_reference(
    shape: tuple[int, int],
) -> None:
    # Iteration j + 2's uniform store lands on the column iteration j read
    # uniformly: the barrier closing the body keeps every thread's read of
    # iteration j ahead of any thread's store of iteration j + 2 (without it
    # a warp two iterations ahead overwrote the column in every run).
    n = shape[1] - 256
    run = _compiled(
        _short_loop_then_read_ahead_and_store,
        tuple(_small_integers(shape) for _ in range(3)),
        **_SHORT_SIBLING_LOOP_CONFIG,
    )
    for _ in range(_RUNS):
        x = _small_integers(shape)
        z = torch.ones(shape, device=CUDA_DEVICE)
        out = torch.full(shape, -7.0, device=CUDA_DEVICE)
        expected_x = x.clone()
        expected = out.clone()
        for start in range(0, shape[0], 8):
            rows = slice(start, start + 8)
            for begin in range(0, n, 64):
                value = expected_x[start, begin + 128].clone()
                expected[rows, begin : begin + 64] = (
                    expected[rows, begin : begin + 64] * 0.0 + value
                )
                expected_x[start, begin] = -1.0
        torch.testing.assert_close(run(x, z, out), expected, rtol=0, atol=0)  # pyrefly: ignore [not-callable]
        torch.testing.assert_close(x, expected_x, rtol=0, atol=0)
        assert not z[:, :128].any()


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("shape", [(256,), (1024,)])
def test_packet_store_beside_the_previous_elements_read_matches_reference(
    shape: tuple[int],
) -> None:
    # One packet of four per thread: vector lane 0 reads the previous
    # thread's element 3, which that thread's flush stores; the barrier
    # between the read and the flush orders the threads.  Each tile is its
    # own CTA, and nothing orders two CTAs: the first element of every later
    # tile may read the previous tile's element before or after its store.
    run = _compiled(
        _read_previous_then_store,
        tuple(_small_integers(shape) for _ in range(3)),
        **_ONE_PACKET_PER_THREAD_CONFIG,
    )
    block = _ONE_PACKET_PER_THREAD_CONFIG["block_sizes"][0]
    tile_begins = torch.arange(block, shape[0], block, device=CUDA_DEVICE)
    for _ in range(_RUNS):
        x = _small_integers(shape)
        v = _small_integers(shape)
        y = torch.full(shape, -7.0, device=CUDA_DEVICE)
        expected_y = torch.cat([torch.zeros_like(x[:1]), x[:-1]])
        run(x, v, y)  # pyrefly: ignore [not-callable]
        stored = v[tile_begins - 1]
        expected_y[tile_begins] = torch.where(
            y[tile_begins] == stored, stored, expected_y[tile_begins]
        )
        torch.testing.assert_close(y, expected_y, rtol=0, atol=0)
        torch.testing.assert_close(x, v, rtol=0, atol=0)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    ("kernel", "shape"),
    [
        pytest.param(_read_previous_then_store, (256,), id="previous"),
        pytest.param(_read_fourth_next_then_store, (250,), id="fourth_masked"),
    ],
)
def test_mapped_read_across_the_packets_of_a_thread_rejects_the_config_on_device(
    kernel: object, shape: tuple[int]
) -> None:
    # Two packets per thread, rolled: lane 1 reads lane 0's element 3 of
    # its own thread (stored already), or thread t + 1's lane 0 element in
    # its own vector lane; no barrier orders the lanes (accepted, both were
    # wrong in every run).
    with pytest.raises(exc.BackendUnsupported, match="across the lanes"):
        _run(
            kernel,
            tuple(_small_integers(shape) for _ in range(3)),
            **_TWO_PACKETS_PER_THREAD_CONFIG,
        )


def _repeated_device_loop_reference(
    kernel: object, args: tuple[torch.Tensor, ...], block: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(the result, x)`` after the program: rows in tiles of ``block``, columns in tiles of 32."""
    if kernel is _read_previous_row_then_store_in_a_device_loop:
        x, v, y = (a.clone() for a in args)
        m, n = x.shape
        x0 = x.clone()
        for start in range(0, m, block):
            end = min(start + block, m)
            for begin in range(0, n, 32):
                columns = slice(begin, min(begin + 32, n))
                y[start, columns] = 0.0
                y[start + 1 : end, columns] = x0[start : end - 1, columns]
                x[start:end, columns] = v[start:end, columns]
        return y, x
    x, out = (a.clone() for a in args)
    m, n = x.shape
    for start in range(0, m, block):
        end = min(start + block, m)
        for begin in range(0, n, 32):
            columns = slice(begin, min(begin + 32, n))
            value = x[start, begin].clone()
            out[start:end, columns] = value
            x[start:end, columns] += 1.0
    return out, x


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(("kernel", "args"), _REPEATED_DEVICE_LOOP_KERNELS)
@pytest.mark.parametrize("shape", [(8, 256), (6, 250)], ids=["full", "partial"])
def test_per_lane_accesses_mapped_differently_in_a_device_loop_match_reference(
    kernel: object, args: tuple[torch.Tensor, ...], shape: tuple[int, int]
) -> None:
    # One row per thread: the other row's element is another thread's, and
    # the barrier between the read and the store orders the threads.
    run = _compiled(
        kernel,
        tuple(_small_integers(shape) for _ in args),
        **_DEVICE_LOOP_ROWS_PER_THREAD_CONFIG,
    )
    for _ in range(_RUNS):
        inputs = tuple(_small_integers(shape) for _ in args)
        expected, expected_x = _repeated_device_loop_reference(kernel, inputs, 8)
        result = run(*inputs)  # pyrefly: ignore [not-callable]
        torch.testing.assert_close(result, expected, rtol=0, atol=0)
        torch.testing.assert_close(inputs[0], expected_x, rtol=0, atol=0)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(("kernel", "args"), _REPEATED_DEVICE_LOOP_KERNELS)
def test_per_lane_accesses_mapped_differently_in_a_repeated_device_loop_reject_the_config_on_device(
    kernel: object, args: tuple[torch.Tensor, ...]
) -> None:
    # Rows over two threads and a lane loop of two: lane 1's pass reads the
    # rows lane 0's pass stored, in every iteration (accepted, both kernels
    # were wrong in every run).
    shape = (8, 256)
    with pytest.raises(exc.BackendUnsupported, match="lanes' passes interleave"):
        _run(
            kernel,
            tuple(_small_integers(shape) for _ in args),
            **_DEVICE_LOOP_COLUMNS_CONFIG,
        )


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_previous_row_read_at_the_next_tiles_column_rejects_the_config_on_device() -> (
    None
):
    # Rows over two threads and a lane loop of two: within one iteration the
    # read (the previous row at the next tile's first column) and the store
    # are apart, but lane 1's pass reads in iteration j what lane 0's pass
    # stored in iteration j + 1 (accepted, wrong in every run).
    with pytest.raises(exc.BackendUnsupported, match="lanes' passes interleave"):
        _run(
            _read_previous_row_at_the_next_tiles_column_then_store,
            tuple(_small_integers((8, 320)) for _ in range(3)),
            **_DEVICE_LOOP_COLUMNS_CONFIG,
        )


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("shape", [(8, 320), (6, 314)], ids=["full", "partial"])
def test_previous_row_read_at_the_next_tiles_column_matches_reference(
    shape: tuple[int, int],
) -> None:
    # One row per thread: the previous row is another thread's, and the
    # barrier closing the body keeps iteration j's read ahead of iteration
    # j + 1's stores.
    n = shape[1] - 64
    run = _compiled(
        _read_previous_row_at_the_next_tiles_column_then_store,
        tuple(_small_integers(shape) for _ in range(3)),
        **_DEVICE_LOOP_ROWS_PER_THREAD_CONFIG,
    )
    for _ in range(_RUNS):
        x, v, y = (_small_integers(shape) for _ in range(3))
        expected_x = x.clone()
        expected_y = y.clone()
        for start in range(0, shape[0], 8):
            end = min(start + 8, shape[0])
            for begin in range(0, n, 32):
                columns = slice(begin, min(begin + 32, n))
                value = torch.zeros(end - start, device=CUDA_DEVICE)
                value[1:] = expected_x[start : end - 1, begin + 32]
                if start > 0:
                    value[0] = expected_x[start - 1, begin + 32]
                expected_y[start:end, columns] = value[:, None]
                expected_x[start:end, columns] = v[start:end, columns]
        torch.testing.assert_close(run(x, v, y), expected_y, rtol=0, atol=0)  # pyrefly: ignore [not-callable]
        torch.testing.assert_close(x, expected_x, rtol=0, atol=0)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("shape", [(8, 256), (6, 250)], ids=["full", "partial"])
def test_read_modify_write_in_a_vectorized_device_loop_matches_reference(
    shape: tuple[int, int],
) -> None:
    # Rows on two lanes, the columns one packet of four per thread: the
    # packet load and the flush inside the repeated device loop are the
    # lane's own row, accepted without a barrier.
    run = _compiled(
        _read_modify_write_in_a_device_loop,
        tuple(_small_integers(shape) for _ in range(3)),
        **_VECTORIZED_DEVICE_LOOP_COLUMNS_CONFIG,
    )
    for _ in range(_RUNS):
        x, v, y = (_small_integers(shape) for _ in range(3))
        expected_y = x + 1.0
        torch.testing.assert_close(run(x, v, y), expected_y, rtol=0, atol=0)  # pyrefly: ignore [not-callable]
        torch.testing.assert_close(x, v, rtol=0, atol=0)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("shape", [(8, 2048), (32, 2048)])
def test_update_under_a_loop_indexed_by_its_begin_matches_reference(
    shape: tuple[int, int],
) -> None:
    # The later loop over the short block runs two iterations; its nested
    # update adds two to every element (with the block's dead lane loop of
    # 64 around it, accepted before, it added 128).
    run = _compiled(
        _update_under_a_loop_indexed_by_its_begin,
        (_small_integers(shape), _small_integers((shape[0], 64))),
        **_SHORT_BLOCK_ON_ONE_THREAD_CONFIG,
    )
    for _ in range(_RUNS):
        x = _small_integers(shape)
        z = _small_integers((shape[0], 64))
        expected = x + 2.0
        torch.testing.assert_close(run(x, z), expected, rtol=0, atol=0)  # pyrefly: ignore [not-callable]
        assert not z.any()


def _shifted_rows_reference(
    v: torch.Tensor, x: torch.Tensor, block: int
) -> torch.Tensor:
    expected = x.clone()
    m, n = v.shape
    for start in range(0, m, block):
        end = min(start + block, m)
        for j in range(n):
            expected[start + j : end + j] = v[start:end, j]
    return expected


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_folding_store_in_a_repeated_device_loop_rejects_the_config_on_device() -> None:
    # Rows over two threads and a lane loop of two: lane 1's pass stores
    # iteration j's value over lane 0's iteration j + 1's (accepted, wrong
    # in every run).
    with pytest.raises(exc.BackendUnsupported, match="lanes' passes interleave"):
        _run(
            _store_rows_shifted_by_the_iteration,
            (_small_integers((8, 256)), _small_integers((264,))),
            **_ROWS_ON_TWO_LANES_CONFIG,
        )


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("shape", [(8, 256), (6, 250)], ids=["full", "partial"])
def test_folding_store_per_thread_matches_reference(shape: tuple[int, int]) -> None:
    # One row per thread: thread r + 1's iteration j and thread r's
    # iteration j + 1 store one element, ordered by the barrier closing the
    # body.
    m, n = shape
    run = _compiled(
        _store_rows_shifted_by_the_iteration,
        (_small_integers(shape), _small_integers((m + n,))),
        **_ROWS_ONE_PER_THREAD_CONFIG,
    )
    for _ in range(_RUNS):
        v = _small_integers(shape)
        x = torch.full((m + n,), -7.0, device=CUDA_DEVICE)
        expected = _shifted_rows_reference(v, x, 8)
        torch.testing.assert_close(run(v, x), expected, rtol=0, atol=0)  # pyrefly: ignore [not-callable]


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    "config",
    [_DEVICE_LOOP_COLUMNS_CONFIG, _DEVICE_LOOP_ROWS_PER_THREAD_CONFIG],
    ids=["lanes", "threads"],
)
@pytest.mark.parametrize("shape", [(8, 256), (6, 250)], ids=["full", "partial"])
def test_flattened_store_with_a_masked_tail_matches_reference(
    shape: tuple[int, int], config: dict[str, object]
) -> None:
    # The column tile's mask bounds the flattened address below the row
    # stride: accepted without a barrier on the lanes and across the
    # threads' iterations, and right (the padded columns of a partial tile
    # are never stored).
    m, n = shape
    run = _compiled(
        _store_flattened_rows,
        (_small_integers(shape), _small_integers((m * n,))),
        **config,
    )
    for _ in range(_RUNS):
        v = _small_integers(shape)
        out = torch.full((m * n,), -7.0, device=CUDA_DEVICE)
        torch.testing.assert_close(run(v, out), v.reshape(-1), rtol=0, atol=0)  # pyrefly: ignore [not-callable]


def _overlapping_rows_reference(
    v: torch.Tensor, out: torch.Tensor, rows: int, columns: int
) -> torch.Tensor:
    expected = out.clone()
    m, n = v.shape
    stride = n - 8
    for start in range(0, m, rows):
        end = min(start + rows, m)
        for first in range(0, n, columns):
            last = min(first + columns, n)
            for r in range(start, end):
                expected[stride * r + first : stride * r + last] = v[r, first:last]
    return expected


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_overlapping_flattened_store_rejects_the_config_on_device() -> None:
    # Rows over two threads and a lane loop of two: lane 1's pass stores
    # its row's first eight columns over lane 0's row's last eight, which
    # the program ordered the other way (accepted, wrong in every run).
    with pytest.raises(exc.BackendUnsupported, match="lanes' passes interleave"):
        _run(
            _store_flattened_rows_overlapping,
            (_small_integers((6, 250)), _small_integers((6 * 250,))),
            **_DEVICE_LOOP_COLUMNS_CONFIG,
        )


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("shape", [(8, 256), (6, 250)], ids=["full", "partial"])
def test_overlapping_flattened_store_per_thread_matches_reference(
    shape: tuple[int, int],
) -> None:
    # One row per thread: thread r + 1's iteration 0 and thread r's last
    # iteration store one element, ordered by the barrier closing the body.
    m, n = shape
    run = _compiled(
        _store_flattened_rows_overlapping,
        (_small_integers(shape), _small_integers((m * n,))),
        **_DEVICE_LOOP_ROWS_PER_THREAD_CONFIG,
    )
    for _ in range(_RUNS):
        v = _small_integers(shape)
        out = torch.full((m * n,), -7.0, device=CUDA_DEVICE)
        expected = _overlapping_rows_reference(v, out, 8, 32)
        torch.testing.assert_close(run(v, out), expected, rtol=0, atol=0)  # pyrefly: ignore [not-callable]


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_dynamic_overlapping_flattened_store_rejects_the_config_on_device() -> None:
    # The stride is a size argument: paired through it as a uniform value,
    # the fold is found (accepted and wrong in every run when the host's
    # unpacking of the shape left the size an unknown).
    with pytest.raises(exc.BackendUnsupported, match="lanes' passes interleave"):
        _run(
            _store_flattened_rows_overlapping_dynamic,
            (_small_integers((6, 250)), _small_integers((6 * 250,))),
            **_DEVICE_LOOP_COLUMNS_CONFIG,
        )


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("shape", [(8, 256), (6, 250)], ids=["full", "partial"])
def test_dynamic_overlapping_flattened_store_per_thread_matches_reference(
    shape: tuple[int, int],
) -> None:
    m, n = shape
    run = _compiled(
        _store_flattened_rows_overlapping_dynamic,
        (_small_integers(shape), _small_integers((m * n,))),
        **_DEVICE_LOOP_ROWS_PER_THREAD_CONFIG,
    )
    for _ in range(_RUNS):
        v = _small_integers(shape)
        out = torch.full((m * n,), -7.0, device=CUDA_DEVICE)
        expected = _overlapping_rows_reference(v, out, 8, 32)
        torch.testing.assert_close(run(v, out), expected, rtol=0, atol=0)  # pyrefly: ignore [not-callable]


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_segment_rows_through_a_uniform_start_match_reference() -> None:
    # Three segments of eight rows, each updated in place by its block with
    # the rows on two threads and two lanes: the start every lane shares
    # makes the rows one lane's, so the config is accepted and right.
    offsets = torch.tensor([0, 8, 16], dtype=torch.int32, device=CUDA_DEVICE)
    run = _compiled(
        _increment_segment_rows,
        (offsets, _small_integers((8, 128)), _small_integers((24 * 128,))),
        **_DEVICE_LOOP_COLUMNS_CONFIG,
    )
    for _ in range(_RUNS):
        v = _small_integers((8, 128))
        x = _small_integers((24 * 128,))
        expected = (x.reshape(24, 128) + v.repeat(3, 1)).reshape(-1)
        torch.testing.assert_close(run(offsets, v, x.clone()), expected, rtol=0, atol=0)  # pyrefly: ignore [not-callable]


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
# The full product: the store forms lower through different value paths (a
# constant fill, a scalar argument, a loaded row vector, a select under a
# per-row mask), and the placements below broke different forms (at d != dv
# only the masked one).
@pytest.mark.parametrize("variant", ["zeros", "ones", "scalar", "rowvec", "masked"])
@pytest.mark.parametrize(
    ("shape", "d", "dv", "rolled"),
    [
        (_ROW_SUM_SHAPE, 64, 64, None),
        (_ROW_SUM_SHAPE, 128, 128, None),
        (_ROW_SUM_SHAPE, 128, 128, 64),
        (_ROW_SUM_SHAPE, 128, 128, 32),
        (_ROW_SUM_SHAPE, 64, 64, 32),
        (_ROW_SUM_SHAPE, 64, 128, None),
        (_ROW_SUM_SHAPE, 128, 64, None),
        (_ROW_SUM_SHAPE, 192, 128, None),
        (_ROW_SUM_SHAPE, 80, 80, 64),
        # The batch extent equal to the head dim (the silent one-element-
        # per-row store): headdims' cell at a smaller head count, and 128.
        ((64, 2, 256), 64, 64, None),
        ((64, 2, 256), 64, 64, 16),
        ((128, 2, 256), 128, 128, None),
        ((128, 2, 256), 128, 128, 32),
    ],
)
def test_full_slice_store_beside_a_row_reduction_matches_torch_and_triton(
    variant: str, shape: tuple[int, int, int], d: int, dv: int, rolled: int | None
) -> None:
    """The attention backward's preprocess shape on the generic lowering: a
    full-slice store of a broadcast value (zeros, ones, a scalar, a row
    vector, zeros under a per-row mask) over head dim ``d`` beside
    ``sum(o * do)`` over head dim ``dv`` in one ``hl.tile`` body.  At
    ``d == dv`` the two share the block and a rolled reduction (the
    resolver's choice at 128, forced by ``rolled``) left the store with no
    coordinate outside its loop; at ``d != dv`` the masked form was placed
    into the reduction's nest and rejected; with the batch extent equal to
    the head dim the slice took the batch tile's index and wrote one element
    per row, silently.  Every variant now stores every element, matching
    torch and the Triton backend bitwise."""
    torch.manual_seed(0)
    b, h, m = shape
    o = torch.randn((b, h, m, dv), dtype=torch.bfloat16, device=CUDA_DEVICE)
    do = torch.randn_like(o)
    row = torch.randn((d,), dtype=torch.float32, device=CUDA_DEVICE)
    flag = (torch.rand((b, h, m), device=CUDA_DEVICE) < 0.4).to(torch.int32)
    expected_delta = (o.float() * do.float()).sum(-1)
    outputs: dict[str, torch.Tensor] = {}
    for backend in ("cute", "triton"):
        fill = 7.0 if variant == "masked" else float("nan")
        dq = torch.full((b, h, m, d), fill, dtype=torch.float32, device=CUDA_DEVICE)
        extra: tuple[torch.Tensor, ...] = {"rowvec": (row,), "masked": (flag,)}.get(
            variant, ()
        )
        args = (o, do, *extra, dq)
        bound = _row_sum_store_kernel(variant, backend).bind(args)  # pyrefly: ignore [missing-attribute]
        config = _row_sum_store_config(
            bound, rolled=rolled if backend == "cute" else None
        )
        delta = bound.compile_config(helion.Config(**config))(*args)
        torch.cuda.synchronize()
        torch.testing.assert_close(delta, expected_delta, rtol=1e-3, atol=1e-2)
        if variant == "masked":
            absent = (flag != 0)[..., None].expand_as(dq)
            assert torch.all(dq[absent] == 0), backend
            assert torch.all(dq[~absent] == 7.0), backend
        else:
            assert not torch.isnan(dq).any(), backend
            if variant == "rowvec":
                assert torch.equal(dq, row.expand_as(dq)), backend
            else:
                assert torch.all(dq == (1.0 if variant == "ones" else 0.0)), backend
        outputs[backend] = dq
    assert torch.equal(outputs["cute"], outputs["triton"])


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("variant", ["zeros", "masked"])
@pytest.mark.parametrize("pid_type", ["persistent_blocked", "persistent_interleaved"])
def test_full_slice_store_beside_a_row_reduction_under_a_persistent_grid(
    variant: str, pid_type: str
) -> None:
    """The replica's lane loop under a persistent grid (the tile loop walks
    several tiles per CTA): every element stored on both backends."""
    torch.manual_seed(0)
    b, h, m = _ROW_SUM_SHAPE
    d = 128
    o = torch.randn((b, h, m, d), dtype=torch.bfloat16, device=CUDA_DEVICE)
    do = torch.randn_like(o)
    flag = (torch.rand((b, h, m), device=CUDA_DEVICE) < 0.4).to(torch.int32)
    expected_delta = (o.float() * do.float()).sum(-1)
    outputs = {}
    for backend in ("cute", "triton"):
        fill = 7.0 if variant == "masked" else float("nan")
        dq = torch.full((b, h, m, d), fill, dtype=torch.float32, device=CUDA_DEVICE)
        args = (o, do, flag, dq) if variant == "masked" else (o, do, dq)
        bound = _row_sum_store_kernel(variant, backend).bind(args)  # pyrefly: ignore [missing-attribute]
        config = _row_sum_store_config(
            bound,
            rolled=64 if backend == "cute" else None,
            pid_type=pid_type if backend == "cute" else None,
        )
        delta = bound.compile_config(helion.Config(**config))(*args)
        torch.cuda.synchronize()
        torch.testing.assert_close(delta, expected_delta, rtol=1e-3, atol=1e-2)
        if variant == "masked":
            absent = (flag != 0)[..., None].expand_as(dq)
            assert torch.all(dq[absent] == 0), backend
            assert torch.all(dq[~absent] == 7.0), backend
        else:
            assert torch.all(dq == 0), backend
        outputs[backend] = dq.clone()
    assert torch.equal(outputs["cute"], outputs["triton"])


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(("d", "chunk"), [(128, 64), (64, 16)])
def test_full_slice_stores_in_two_root_loops_match_torch_and_triton(
    d: int, chunk: int
) -> None:
    """Two root loops sharing the rolled block each store every element of
    their own output (one replica per grid)."""
    torch.manual_seed(0)
    b, h, m = _ROW_SUM_SHAPE
    o = torch.randn((b, h, m, d), dtype=torch.bfloat16, device=CUDA_DEVICE)
    do = torch.randn_like(o)
    expected = ((o.float() * do.float()).sum(-1), (o.float() * o.float()).sum(-1))
    for backend in ("cute", "triton"):
        dq = torch.full(
            (b, h, m, d), float("nan"), dtype=torch.float32, device=CUDA_DEVICE
        )
        dq2 = dq.clone()
        args = (o, do, dq, dq2)
        bound = _two_root_kernel(backend).bind(args)  # pyrefly: ignore [missing-attribute]
        config = _row_sum_store_config(
            bound, rolled=chunk if backend == "cute" else None
        )
        delta, delta2 = bound.compile_config(helion.Config(**config))(*args)
        torch.cuda.synchronize()
        torch.testing.assert_close(delta, expected[0], rtol=1e-3, atol=1e-2)
        torch.testing.assert_close(delta2, expected[1], rtol=1e-3, atol=1e-2)
        assert torch.all(dq == 0), backend
        assert torch.all(dq2 == 0), backend


# ---------------------------------------------------------------------------
# Statements of a tile loop that are per tile, not per lane
# ---------------------------------------------------------------------------
#
# A tile's lane loops are built around the whole body, and the check that
# moves the per-tile statements out of them, or rejects the nest, let three
# kinds of nests through:
#
# - A body that held a ``_helion_lane_reduce`` placeholder was neither
#   checked nor redistributed.  The reduction of a nested device loop over
#   that loop's own tile is such a placeholder until the root exit, so a
#   statement beside the nested loop ran once per lane of its tile whatever
#   it read: a carried update advanced once per element.
# - The check read a loop or branch of the body as one statement: every name
#   it assigned counted as per lane when anything in it read the lane, and a
#   carried update fed by its per-tile result passed as a per-lane one.
# - A lane loop that the lane split keeps whole was checked for the readers
#   of its reduction only.


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _tiles_counted_after_the_sums(x: torch.Tensor) -> torch.Tensor:
    """Each element's sum of products with its row, times the number of
    column tiles up to its own: the count advances after the nested loop."""
    m, n = x.size()
    out = torch.empty_like(x)
    for tile_m in hl.tile(m):
        run = hl.zeros([tile_m], dtype=torch.float32)
        for tile_a in hl.tile(n):
            va = x[tile_m, tile_a]
            acc = hl.zeros([tile_m, tile_a], dtype=torch.float32)
            for tile_b in hl.tile(n):
                vb = x[tile_m, tile_b]
                acc = acc + (va[:, :, None] * vb[:, None, :]).sum(-1)
            run = run + 1.0
            out[tile_m, tile_a] = acc * run[:, None]
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _tiles_counted_ahead_of_the_sums(x: torch.Tensor) -> torch.Tensor:
    """The same values from a count that advances ahead of the nested loop,
    which reads it."""
    m, n = x.size()
    out = torch.empty_like(x)
    for tile_m in hl.tile(m):
        run = hl.zeros([tile_m], dtype=torch.float32)
        for tile_a in hl.tile(n):
            run = run + 1.0
            va = x[tile_m, tile_a]
            acc = hl.zeros([tile_m, tile_a], dtype=torch.float32)
            for tile_b in hl.tile(n):
                vb = x[tile_m, tile_b] * run[:, None]
                acc = acc + (va[:, :, None] * vb[:, None, :]).sum(-1)
            out[tile_m, tile_a] = acc
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _row_sums_added_up(x: torch.Tensor) -> torch.Tensor:
    """The same values again: the carry adds up the row's sum, which the
    nested loop computes once per column tile without reading the tile."""
    m, n = x.size()
    out = torch.empty_like(x)
    for tile_m in hl.tile(m):
        run = hl.zeros([tile_m], dtype=torch.float32)
        for tile_a in hl.tile(n):
            total = hl.zeros([tile_m], dtype=torch.float32)
            for tile_b in hl.tile(n):
                total = total + x[tile_m, tile_b].sum(-1)
            run = run + total
            out[tile_m, tile_a] = x[tile_m, tile_a] * run[:, None]
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _row_sum_carried_by_the_outer_loop(x: torch.Tensor) -> torch.Tensor:
    """And again: the nested loop's running sum is the outer loop's carry."""
    m, n = x.size()
    out = torch.empty_like(x)
    for tile_m in hl.tile(m):
        run = hl.zeros([tile_m], dtype=torch.float32)
        for tile_a in hl.tile(n):
            for tile_b in hl.tile(n):
                run = run + x[tile_m, tile_b].sum(-1)
            out[tile_m, tile_a] = x[tile_m, tile_a] * run[:, None]
    return out


def _counted_pair_sums(x: torch.Tensor, block: int) -> torch.Tensor:
    """What the four kernels above store with column tiles of ``block``."""
    expected = x * x.sum(-1, keepdim=True)
    for count, start in enumerate(range(0, x.size(1), block), start=1):
        expected[:, start : start + block] *= count
    return expected


def _nested_reduction_code(
    kernel: object, args: tuple[object, ...], **config: object
) -> tuple[str, helion.Config]:
    """``kernel`` at its default config with ``config`` over it."""
    with cpu_render_target():
        bound = cpu_bind(kernel, args)
        chosen = bound.config_spec.default_config()
        chosen.config.update(config)
        return bound.to_code(chosen), chosen


def _assignments(node: ast.AST, name: str) -> list[ast.Assign]:
    return [
        child
        for child in ast.walk(node)
        if isinstance(child, ast.Assign)
        and any(ast.unparse(target) == name for target in child.targets)
    ]


def _pair_sum_input(shape: tuple[int, int]) -> torch.Tensor:
    # Small integers: every sum is exact in fp32 and in the interpreter's
    # doubles.
    generator = torch.Generator().manual_seed(shape[1])
    return torch.randint(-3, 4, shape, generator=generator).float()


# Each kernel is another dependence between the carry and the nested loop
# (update after it, update ahead of it and read by it, update from its
# result, update inside it); each config another nest: the default of a
# 16 x 16 input (one tile of 16 lanes per loop on the row's thread) and
# three tiles of four lanes.
@pytest.mark.parametrize(
    "kernel",
    [
        _tiles_counted_after_the_sums,
        _tiles_counted_ahead_of_the_sums,
        _row_sums_added_up,
        _row_sum_carried_by_the_outer_loop,
    ],
    ids=["after", "ahead", "from_the_sum", "inside"],
)
@pytest.mark.parametrize(
    ("shape", "config"),
    [
        ((16, 16), {}),
        ((4, 12), {"block_sizes": [4, 4, 4], "num_threads": [4, 1, 1]}),
    ],
    ids=["default", "three_tiles"],
)
def test_carried_update_beside_a_nested_reduction_runs_once_per_tile(
    kernel: object, shape: tuple[int, int], config: dict[str, object]
) -> None:
    x = _pair_sum_input(shape)
    code, chosen = _nested_reduction_code(kernel, (x,), **config)
    assert chosen.config["block_sizes"] == config.get("block_sizes", [16, 16, 16])
    function = _kernel_function(code)
    _defined_before_use(function)
    # The column tile's elements are lanes of one thread, and the carry is
    # assigned outside them.
    (lane_loop,) = _loops(function, "lane_1")
    assert not _assignments(lane_loop, "run"), code
    actual, launches = execute_pointwise_thread_program(code, (x,))
    assert launches == [(shape[0], 1, 1)]
    expected = _counted_pair_sums(x, chosen.config["block_sizes"][1])
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_nested_reduction_that_reads_no_lane_leaves_the_lane_loop() -> None:
    # The row's sum does not change with the column: the nested loop runs
    # once per column tile, ahead of the tile's lanes, and the carry's
    # update follows it there.
    code, _ = _nested_reduction_code(_row_sums_added_up, (torch.empty(16, 16),))
    function = _kernel_function(code)
    (lane_loop,) = _loops(function, "lane_1")
    (nested,) = _loops(function, "tile_offset_2")
    assert not _loops(lane_loop, "tile_offset_2"), code
    (outer,) = _loops(function, "tile_offset_1")
    assert outer.body.index(nested) < outer.body.index(lane_loop), code


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _highest_tile_sum_so_far(x: torch.Tensor) -> torch.Tensor:
    """A carried maximum of a value of each column tile: repeated once per
    lane it was the same value."""
    m, n = x.size()
    out = torch.empty_like(x)
    for tile_m in hl.tile(m):
        top = hl.full([tile_m], float("-inf"), dtype=torch.float32)
        for tile_a in hl.tile(n):
            total = hl.zeros([tile_m], dtype=torch.float32)
            for tile_b in hl.tile(n):
                total = total + x[tile_m, tile_b].sum(-1)
            top = torch.maximum(top, total * (tile_a.begin - 4))
            out[tile_m, tile_a] = x[tile_m, tile_a] * top[:, None]
    return out


def test_carried_maximum_beside_a_nested_reduction_leaves_the_lane_loop() -> None:
    # The check does not know a maximum from a sum: the update is a carried
    # one, and it leaves the lane loop like the others.
    code, _ = _nested_reduction_code(_highest_tile_sum_so_far, (torch.empty(16, 16),))
    function = _kernel_function(code)
    _defined_before_use(function)
    (lane_loop,) = _loops(function, "lane_1")
    assert len(_assignments(function, "top")) == 2, code
    assert not _assignments(lane_loop, "top"), code


def test_carried_update_leaves_a_vector_lane_loop_beside_a_nested_reduction() -> None:
    # Four columns per packet: the lanes are the iterations of the packet's
    # trace-time loop, and the update stands ahead of the thread's packets.
    code, _ = _nested_reduction_code(
        _tiles_counted_after_the_sums,
        (torch.empty(4, 16),),
        block_sizes=[4, 8, 8],
        num_threads=[1, 2, 1],
        cute_vector_widths=[1, 4, 1],
    )
    function = _kernel_function(code)
    _defined_before_use(function)
    (vloop,) = _loops(function, "vec_lane_1")
    (lane_loop,) = _loops(function, "lane_1")
    assert any(node is vloop for node in ast.walk(lane_loop))
    assert _loops(vloop, "tile_offset_2"), code
    assert not _assignments(lane_loop, "run"), code


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _row_sums_over_the_first_output(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """``out[r] = sum(x[r]) + out[0]``, the first element as it was before
    the row tile stored anything."""
    m, n = x.size()
    for tile_m in hl.tile(m):
        total = hl.zeros([tile_m], dtype=torch.float32)
        for tile_n in hl.tile(n):
            total = total + x[tile_m, tile_n].sum(-1)
        first = out[0]
        out[tile_m] = total + first
    return out


def test_root_body_beside_a_nested_reduction_is_redistributed_when_inexact() -> None:
    # One thread walks the four rows: left in their lane loop, the load of
    # ``out[0]`` read in the second row what the first row stored.
    x = _pair_sum_input((4, 16))
    out = torch.arange(4, dtype=torch.float32) + 1
    code, _ = _nested_reduction_code(
        _row_sums_over_the_first_output,
        (x, out),
        block_sizes=[4, 16],
        num_threads=[1, 1],
    )
    function = _kernel_function(code)
    _defined_before_use(function)
    (lane_loop,) = _loops(function, "lane_0")
    (first,) = _assignments(function, "first")
    assert not _assignments(lane_loop, "first"), code
    assert function.body.index(first) < function.body.index(lane_loop)
    actual, _launches = execute_pointwise_thread_program(code, (x, out.clone()))
    torch.testing.assert_close(actual, x.sum(-1) + out[0], rtol=0, atol=0)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _pair_sums_halved(x: torch.Tensor) -> torch.Tensor:
    """No carry: the constant the store multiplies by reads no lane, and
    repeats without harm."""
    m, n = x.size()
    out = torch.empty_like(x)
    for tile_m in hl.tile(m):
        for tile_a in hl.tile(n):
            va = x[tile_m, tile_a]
            acc = hl.zeros([tile_m, tile_a], dtype=torch.float32)
            for tile_b in hl.tile(n):
                vb = x[tile_m, tile_b]
                acc = acc + (va[:, :, None] * vb[:, None, :]).sum(-1)
            out[tile_m, tile_a] = acc * 0.5
    return out


def test_exact_nest_beside_a_nested_reduction_stays_whole() -> None:
    # A nest that is the tile program is emitted as it always was, every
    # statement in every lane loop: the generated code of the kernels that
    # were right does not change.
    code, _ = _nested_reduction_code(_pair_sums_halved, (torch.empty(16, 16),))
    function = _kernel_function(code)
    (outer,) = _loops(function, "tile_offset_1")
    (lane_loop,) = outer.body
    assert lane_loop in _loops(function, "lane_1")
    assert any(
        isinstance(node, ast.Assign)
        and isinstance(node.value, ast.Constant)
        and node.value.value == 0.5
        for node in lane_loop.body
    ), code


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _tiles_and_elements_counted_in_a_branch(
    x: torch.Tensor, hits: torch.Tensor, flag: int
) -> torch.Tensor:
    """``_tiles_counted_after_the_sums`` with the count under a host-scalar
    branch that also counts every element once, atomically."""
    m, n = x.size()
    out = torch.empty_like(x)
    for tile_m in hl.tile(m):
        run = hl.zeros([tile_m], dtype=torch.float32)
        for tile_a in hl.tile(n):
            va = x[tile_m, tile_a]
            acc = hl.zeros([tile_m, tile_a], dtype=torch.float32)
            for tile_b in hl.tile(n):
                vb = x[tile_m, tile_b]
                acc = acc + (va[:, :, None] * vb[:, None, :]).sum(-1)
            if flag > 0:
                run = run + 1.0
                hl.atomic_add(hits, [tile_m, tile_a], 1.0)
            out[tile_m, tile_a] = acc * run[:, None]
    return out


def test_carried_update_in_a_branch_with_a_per_lane_atomic_runs_once_per_tile() -> None:
    # The branch holds an atomic per element, so it stays in the lane loop,
    # and the lane split is the one to judge that atomic.  What else the
    # branch does is the check's: the count beside the atomic advanced once
    # per element while the whole statement was left out of the check.
    x = _pair_sum_input((4, 12))
    hits = torch.zeros(4, 12)
    code, _ = _nested_reduction_code(
        _tiles_and_elements_counted_in_a_branch,
        (x, hits, 1),
        block_sizes=[4, 4, 4],
        num_threads=[4, 1, 1],
    )
    function = _kernel_function(code)
    _defined_before_use(function)
    actual, launches = execute_pointwise_thread_program(code, (x, hits, 1))
    assert launches == [(4, 1, 1)]
    torch.testing.assert_close(actual, _counted_pair_sums(x, 4), rtol=0, atol=0)
    torch.testing.assert_close(hits, torch.ones(4, 12), rtol=0, atol=0)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _pair_sums_over_the_count_before(
    x: torch.Tensor, count: torch.Tensor
) -> torch.Tensor:
    """Each element's sum of products with its row, times one more than the
    count its column tile's first element had before the tile counted its
    elements."""
    m, n = x.size()
    out = torch.empty_like(x)
    for tile_m in hl.tile(m):
        for tile_a in hl.tile(n):
            first = count[tile_m, tile_a.begin]
            hl.atomic_add(count, [tile_m, tile_a], 1.0)
            va = x[tile_m, tile_a]
            acc = hl.zeros([tile_m, tile_a], dtype=torch.float32)
            for tile_b in hl.tile(n):
                vb = x[tile_m, tile_b]
                acc = acc + (va[:, :, None] * vb[:, None, :]).sum(-1)
            out[tile_m, tile_a] = acc * (first[:, None] + 1.0)
    return out


def test_load_ahead_of_a_per_lane_atomic_on_its_tensor_leaves_the_lane_loop() -> None:
    # The atomic is per element and the lane split's to judge; the load
    # ahead of it is not.  Repeated in the lane loop it read, from the
    # second lane on, what the first lane's atomic had added.
    x = _pair_sum_input((4, 16))
    count = torch.zeros(4, 16)
    code, _ = _nested_reduction_code(
        _pair_sums_over_the_count_before,
        (x, count),
        block_sizes=[4, 4, 4],
        num_threads=[4, 1, 1],
    )
    function = _kernel_function(code)
    _defined_before_use(function)
    actual, _ = execute_pointwise_thread_program(code, (x, count))
    torch.testing.assert_close(actual, x * x.sum(-1, keepdim=True), rtol=0, atol=0)
    torch.testing.assert_close(count, torch.ones(4, 16), rtol=0, atol=0)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _pair_sums_over_the_first_column(x: torch.Tensor) -> torch.Tensor:
    """Each element's sum of products with its row, times the row's first
    element."""
    m, n = x.size()
    out = torch.empty_like(x)
    for tile_m in hl.tile(m):
        for tile_a in hl.tile(n):
            va = x[tile_m, tile_a]
            first = x[tile_m, 0]
            acc = hl.zeros([tile_m, tile_a], dtype=torch.float32)
            for tile_b in hl.tile(n):
                vb = x[tile_m, tile_b]
                acc = acc + (va[:, :, None] * vb[:, None, :]).sum(-1)
            out[tile_m, tile_a] = acc * first[:, None]
    return out


def test_load_of_a_tensor_the_nested_reduction_only_loads_stays_in_the_nest() -> None:
    # The first column's load is the same in every lane, and so is a load
    # repeated beside loads: the nest is the tile program and stays as it
    # was built.  Read as a statement of unknown effects, the nested loop
    # counted as storing to ``x``, and the load was moved out for nothing.
    x = _pair_sum_input((16, 16))
    code, _ = _nested_reduction_code(_pair_sums_over_the_first_column, (x,))
    function = _kernel_function(code)
    _defined_before_use(function)
    (tile_loop,) = _loops(function, "tile_offset_1")
    (lane_loop,) = tile_loop.body
    assert isinstance(lane_loop, ast.For) and ast.unparse(lane_loop.target) == "lane_1"
    actual, _ = execute_pointwise_thread_program(code, (x,))
    expected = x * x.sum(-1, keepdim=True) * x[:, :1]
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _pair_sums_in_place(x: torch.Tensor) -> torch.Tensor:
    """The tile's store goes to the tensor the nested loop reduces."""
    m, n = x.size()
    for tile_m in hl.tile(m):
        for tile_a in hl.tile(n):
            va = x[tile_m, tile_a]
            acc = hl.zeros([tile_m, tile_a], dtype=torch.float32)
            for tile_b in hl.tile(n):
                vb = x[tile_m, tile_b]
                acc = acc + (va[:, :, None] * vb[:, None, :]).sum(-1)
            x[tile_m, tile_a] = acc * 0.5
    return x


def test_store_into_the_tensor_a_nested_reduction_loads_rejects_the_config() -> None:
    # The program loads the whole row for every element of the tile before
    # it stores any; one thread walking the tile's elements stores the first
    # before the second one's nested loop loads it.  No placement of whole
    # statements orders that: the config is rejected, as it was with
    # ``hl.grid`` for the nested loop, instead of compiled to the full nest.
    with pytest.raises(
        exc.BackendUnsupported,
        match="(?s)not the tile program: a lane-invariant load of x would repeat "
        "after a per-lane store to it once per lane_1 from a loop repeated whole"
        ".*does not give the tile program either",
    ):
        _nested_reduction_code(_pair_sums_in_place, (torch.empty(16, 16),))


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _row_sums_added_up_beside_pair_sums(x: torch.Tensor) -> torch.Tensor:
    """The nested loop computes the row's sum, which the carry adds up,
    beside each element's sum of products."""
    m, n = x.size()
    out = torch.empty_like(x)
    for tile_m in hl.tile(m):
        run = hl.zeros([tile_m], dtype=torch.float32)
        for tile_a in hl.tile(n):
            va = x[tile_m, tile_a]
            acc = hl.zeros([tile_m, tile_a], dtype=torch.float32)
            total = hl.zeros([tile_m], dtype=torch.float32)
            for tile_b in hl.tile(n):
                vb = x[tile_m, tile_b]
                acc = acc + (va[:, :, None] * vb[:, None, :]).sum(-1)
                total = total + vb.sum(-1)
            run = run + total
            out[tile_m, tile_a] = acc * run[:, None]
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _row_sums_added_up_beside_products(x: torch.Tensor) -> torch.Tensor:
    """The same values without a reduction: an ``hl.grid`` loop adds up the
    row's elements beside each element's products with them."""
    m, n = x.size()
    out = torch.empty_like(x)
    for tile_m in hl.tile(m):
        run = hl.zeros([tile_m], dtype=torch.float32)
        for tile_a in hl.tile(n):
            va = x[tile_m, tile_a]
            acc = hl.zeros([tile_m, tile_a], dtype=torch.float32)
            total = hl.zeros([tile_m], dtype=torch.float32)
            for b in hl.grid(n):
                vb = x[tile_m, b]
                acc = acc + va * vb[:, None]
                total = total + vb
            run = run + total
            out[tile_m, tile_a] = acc * run[:, None]
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _row_sums_added_up_in_a_branch_beside_pair_sums(
    x: torch.Tensor, flag: int
) -> torch.Tensor:
    """``_row_sums_added_up_beside_pair_sums`` with the nested loop and the
    carry's update under a host-scalar branch."""
    m, n = x.size()
    out = torch.empty_like(x)
    for tile_m in hl.tile(m):
        run = hl.zeros([tile_m], dtype=torch.float32)
        for tile_a in hl.tile(n):
            va = x[tile_m, tile_a]
            acc = hl.zeros([tile_m, tile_a], dtype=torch.float32)
            total = hl.zeros([tile_m], dtype=torch.float32)
            if flag > 0:
                for tile_b in hl.tile(n):
                    vb = x[tile_m, tile_b]
                    acc = acc + (va[:, :, None] * vb[:, None, :]).sum(-1)
                    total = total + vb.sum(-1)
                run = run + total
            out[tile_m, tile_a] = acc * run[:, None]
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _first_column_added_up_in_a_branch(x: torch.Tensor, flag: int) -> torch.Tensor:
    """No nested loop: a host-scalar branch doubles the tile's elements and
    advances the carry by the row's first element."""
    m, n = x.size()
    out = torch.empty_like(x)
    for tile_m in hl.tile(m):
        run = hl.zeros([tile_m], dtype=torch.float32)
        for tile_a in hl.tile(n):
            va = x[tile_m, tile_a]
            if flag > 0:
                acc = va * 2.0
                run = run + x[tile_m, 0]
            else:
                acc = va
            out[tile_m, tile_a] = acc * run[:, None]
    return out


def _counted_first_column_products(x: torch.Tensor, block: int) -> torch.Tensor:
    expected = 2.0 * x * x[:, :1]
    for count, start in enumerate(range(0, x.size(1), block), start=1):
        expected[:, start : start + block] *= count
    return expected


@pytest.mark.parametrize(
    ("kernel", "extra", "config", "reference"),
    [
        (
            _row_sums_added_up_beside_pair_sums,
            (),
            {"block_sizes": [4, 4, 4], "num_threads": [4, 1, 1]},
            lambda x: _counted_pair_sums(x, 4) * x.sum(-1, keepdim=True),
        ),
        (
            _row_sums_added_up_beside_products,
            (),
            {"block_sizes": [4, 4], "num_threads": [4, 1]},
            lambda x: _counted_pair_sums(x, 4) * x.sum(-1, keepdim=True),
        ),
        (
            _first_column_added_up_in_a_branch,
            (1,),
            {"block_sizes": [4, 4], "num_threads": [4, 1]},
            lambda x: _counted_first_column_products(x, 4),
        ),
        # The loop is one statement of the branch, and its per-tile result
        # is still told from its per-lane one.
        (
            _row_sums_added_up_in_a_branch_beside_pair_sums,
            (1,),
            {"block_sizes": [4, 4, 4], "num_threads": [4, 1, 1]},
            lambda x: _counted_pair_sums(x, 4) * x.sum(-1, keepdim=True),
        ),
    ],
    ids=["nested_reduction", "nested_grid_loop", "branch", "nested_loop_in_a_branch"],
)
def test_carried_update_fed_by_a_statement_with_per_lane_results_is_per_tile(
    kernel: object,
    extra: tuple[int, ...],
    config: dict[str, object],
    reference: Callable[[torch.Tensor], torch.Tensor],
) -> None:
    # The loop or branch reads the lane, so it stays in the lane loop and
    # the update that reads its per-tile result with it.  The value the
    # carry had before the tile is taken ahead of the lanes: every lane
    # then assigns the tile's value, where it advanced once per lane before.
    x = _pair_sum_input((4, 12))
    code, _ = _nested_reduction_code(kernel, (x, *extra), **config)
    function = _kernel_function(code)
    _defined_before_use(function)
    (lane_loop,) = _loops(function, "lane_1")
    (outer,) = _loops(function, "tile_offset_1")
    (entry,) = [
        node
        for node in _assignments(outer, "run_copy_0") + _assignments(outer, "run_copy")
        if ast.unparse(node.value) == "run"
    ]
    assert entry in outer.body, code
    assert outer.body.index(entry) < outer.body.index(lane_loop)
    actual, launches = execute_pointwise_thread_program(code, (x, *extra))
    assert launches == [(4, 1, 1)]
    torch.testing.assert_close(actual, reference(x), rtol=0, atol=0)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _tiles_counted_beside_weighted_sums(x: torch.Tensor) -> torch.Tensor:
    """Three tile loops deep: the middle loop counts its tiles, weights the
    innermost loop's sums by the count and reduces them over its own tile."""
    m, n = x.size()
    out = torch.empty_like(x)
    for tile_m in hl.tile(m):
        for tile_a in hl.tile(n):
            va = x[tile_m, tile_a]
            acc = hl.zeros([tile_m, tile_a], dtype=torch.float32)
            run = hl.zeros([tile_m], dtype=torch.float32)
            for tile_b in hl.tile(n):
                vb = x[tile_m, tile_b]
                part = hl.zeros([tile_m, tile_a, tile_b], dtype=torch.float32)
                for tile_c in hl.tile(n):
                    vc = x[tile_m, tile_c]
                    part = part + (
                        va[:, :, None, None]
                        * vb[:, None, :, None]
                        * vc[:, None, None, :]
                    ).sum(-1)
                run = run + 1.0
                acc = acc + (part * run[:, None, None]).sum(-1)
            out[tile_m, tile_a] = acc
    return out


def _weighted_triple_sums(x: torch.Tensor, block: int) -> torch.Tensor:
    """``_tiles_counted_beside_weighted_sums`` with middle tiles of ``block``."""
    total = x.sum(-1, keepdim=True)
    weighted = torch.zeros_like(total)
    for count, start in enumerate(range(0, x.size(1), block), start=1):
        weighted += count * x[:, start : start + block].sum(-1, keepdim=True)
    return x * total * weighted


_KEPT_LANE_LOOP_CONFIG = {"block_sizes": [4, 8, 8, 8], "num_threads": [1, 4, 4, 4]}


def test_per_tile_update_leaves_a_lane_loop_the_lane_split_keeps_whole() -> None:
    # The middle loop reduces over its own tile, so its nest is the lane
    # split's.  The innermost loop's sum is a cross-thread one here, which
    # the split cannot run twice: it keeps the lane loop whole, each lane
    # adding its share to ``acc``, and looked only at the readers of that
    # share.  The count beside it is now moved ahead of the kept loop.
    code, _ = _nested_reduction_code(
        _tiles_counted_beside_weighted_sums,
        (torch.empty(4, 16),),
        **_KEPT_LANE_LOOP_CONFIG,
    )
    function = _kernel_function(code)
    _defined_before_use(function)
    (lane_loop,) = _loops(function, "lane_2")
    assert _loops(lane_loop, "tile_offset_3"), code
    assert not _assignments(lane_loop, "run"), code
    # ... and the lanes still add up their shares inside it.
    assert _assignments(lane_loop, "acc"), code


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _tile_sums_added_up_beside_pair_sums(x: torch.Tensor) -> torch.Tensor:
    """The carry adds up the sums of the column tiles themselves."""
    m, n = x.size()
    out = torch.empty_like(x)
    for tile_m in hl.tile(m):
        run = hl.zeros([tile_m], dtype=torch.float32)
        for tile_a in hl.tile(n):
            va = x[tile_m, tile_a]
            acc = hl.zeros([tile_m, tile_a], dtype=torch.float32)
            for tile_b in hl.tile(n):
                vb = x[tile_m, tile_b]
                acc = acc + (va[:, :, None] * vb[:, None, :]).sum(-1)
            run = run + va.sum(-1)
            out[tile_m, tile_a] = acc * run[:, None]
    return out


def test_own_block_partial_in_a_vector_lane_loop_that_keeps_its_lanes_is_rejected() -> (
    None
):
    # The vector lane loop holds the nested loop's reduction, one result per
    # lane, so its lanes are not folded; the reduction over the loop's own
    # block then combines one lane of every thread, and the store read that
    # partial.  The fold skipped such a loop altogether.
    with pytest.raises(
        exc.BackendUnsupported,
        match="reduction over a vector lane loop's own block left in the "
        "loop, which reduces another block as well and keeps its lanes",
    ):
        _nested_reduction_code(
            _tile_sums_added_up_beside_pair_sums,
            (torch.empty(4, 16),),
            block_sizes=[4, 8, 8],
            num_threads=[1, 2, 1],
            cute_vector_widths=[1, 4, 1],
        )


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _tiles_counted_twice(
    x: torch.Tensor, tiles: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """``_tiles_counted_after_the_sums`` with an atomic count of the row's
    column tiles."""
    m, n = x.size()
    out = torch.empty_like(x)
    for tile_m in hl.tile(m):
        run = hl.zeros([tile_m], dtype=torch.float32)
        for tile_a in hl.tile(n):
            va = x[tile_m, tile_a]
            acc = hl.zeros([tile_m, tile_a], dtype=torch.float32)
            for tile_b in hl.tile(n):
                vb = x[tile_m, tile_b]
                acc = acc + (va[:, :, None] * vb[:, None, :]).sum(-1)
            run = run + 1.0
            hl.atomic_add(tiles, [tile_m], 1.0)
            out[tile_m, tile_a] = acc * run[:, None]
    return out, tiles


def _atomic_statements(node: ast.AST) -> list[ast.AST]:
    return [
        child
        for child in ast.walk(node)
        if isinstance(child, ast.Call) and "atomic_add" in ast.unparse(child.func)
    ]


def test_atomic_beside_the_carried_update_runs_once_per_tile_outside_the_lanes() -> (
    None
):
    code, _ = _nested_reduction_code(
        _tiles_counted_twice, (torch.empty(16, 16), torch.empty(16))
    )
    function = _kernel_function(code)
    _defined_before_use(function)
    (lane_loop,) = _loops(function, "lane_1")
    assert not _assignments(lane_loop, "run"), code
    # The placement leaves the atomic outside the loop its values ignore:
    # no first-lane guard is needed.
    assert len(_atomic_statements(function)) == 1
    assert not _atomic_statements(lane_loop), code
    assert "lane_1 == 0" not in code


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _tiles_counted_atomically(
    x: torch.Tensor, tiles: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """The atomic count without the carry."""
    m, n = x.size()
    out = torch.empty_like(x)
    for tile_m in hl.tile(m):
        for tile_a in hl.tile(n):
            va = x[tile_m, tile_a]
            acc = hl.zeros([tile_m, tile_a], dtype=torch.float32)
            for tile_b in hl.tile(n):
                vb = x[tile_m, tile_b]
                acc = acc + (va[:, :, None] * vb[:, None, :]).sum(-1)
            hl.atomic_add(tiles, [tile_m], 1.0)
            out[tile_m, tile_a] = acc
    return out, tiles


def test_atomic_alone_beside_a_nested_reduction_stays_the_lane_splits() -> None:
    # Nothing else of the nest repeats with an effect: the nest stays whole
    # and the split issues the atomic at the first lane, as it did.
    code, _ = _nested_reduction_code(
        _tiles_counted_atomically, (torch.empty(16, 16), torch.empty(16))
    )
    function = _kernel_function(code)
    (lane_loop,) = _loops(function, "lane_1")
    (guard,) = [
        node
        for node in lane_loop.body
        if isinstance(node, ast.If) and ast.unparse(node.test) == "lane_1 == 0"
    ]
    assert len(_atomic_statements(guard)) == 1, code


def _lane_reduce_body(source: str, lanes: dict[str, str]) -> list[ast.AST]:
    """``source`` parsed, each ``for`` over a name of ``lanes`` marked as the
    lane loop of that entry's lane variable."""
    body = cast("list[ast.AST]", ast.parse(textwrap.dedent(source)).body)
    for statement in body:
        for node in ast.walk(statement):
            if isinstance(node, ast.For) and ast.unparse(node.target) in lanes:
                setattr(
                    node, HELION_LANE_LOOP_VAR_ATTR, lanes[ast.unparse(node.target)]
                )
    return body


def _reduce_marker(owner: str | None) -> str:
    return _lane_reduce_marker_expr(
        "v", "sum", "cutlass.Float32(0)", 1, owner_lane=owner
    )


def test_placeholders_read_are_nested_reductions_and_uniform_comparisons() -> None:
    nested = f"""
        acc = cutlass.Float32(0.0)
        for tile_offset_2 in range(0, 16, 16):
            for lane_2 in range(16):
                v = x.load()
                total = cutlass.Float32({_reduce_marker("lane_2")})
                acc = acc + total
        """

    def calls(body: list[ast.AST], name: str) -> frozenset[int]:
        return frozenset(
            id(node)
            for statement in body
            for node in ast.walk(statement)
            if isinstance(node, ast.Call) and ast.unparse(node.func) == name
        )

    body = _lane_reduce_body(nested, {"lane_2": "lane_2"})
    reductions = calls(body, "_helion_lane_reduce")
    assert len(reductions) == 1
    assert read_placeholders(body) == reductions
    # Read as a register computation, the nested loop is a statement the
    # placement may move; as a placeholder it is one of unknown effects.
    assert _analyze(1, body[1], {}).pinned
    assert not _analyze(1, body[1], {}, reduces=reductions).pinned
    # A reduction over a lane loop around the body (the split rebuilds that
    # loop's whole nest), an unowned one, one in the vector lane of a loop
    # around the body, and any other placeholder keep the body as it was.
    assert read_placeholders(_lane_reduce_body(nested, {})) is None
    for source in (
        f"total = cutlass.Float32({_reduce_marker('lane_1')})",
        nested.replace("owner_lane='lane_2'", "owner_lane='lane_1'"),
        nested.replace(", owner_lane='lane_2'", ""),
        nested + "packet = _helion_pending_collective_mma(acc)\n",
    ):
        assert read_placeholders(_lane_reduce_body(source, {"lane_2": "lane_2"})) is (
            None
        ), source
    # The comparison of an ``hl.rand`` draw, under the name the device
    # function gave its placeholder, is the comparison of its operands
    # wherever it stands; read as that, its statement is a register
    # computation the placement may move.  Without that name the call is
    # some other placeholder.
    drawn = "keep = _helion_uniform_gt(word, uniform, 0.1)\n"
    both = _lane_reduce_body(nested + drawn, {"lane_2": "lane_2"})
    comparisons = calls(both, "_helion_uniform_gt")
    assert len(comparisons) == 1
    assert read_placeholders(both) is None
    assert read_placeholders(both, "_helion_uniform_gt_1") is None
    assert read_placeholders(both, "_helion_uniform_gt") == (
        calls(both, "_helion_lane_reduce") | comparisons
    )
    assert _analyze(2, both[2], {}).pinned
    comparison = _analyze(2, both[2], {}, reduces=comparisons)
    assert not comparison.pinned and comparison.register_only
    assert {"word", "uniform"} <= comparison.reads
    # No placeholder at all: nothing to read.
    assert read_placeholders(_lane_reduce_body("v = x.load()", {})) == frozenset()


def _row_lane_scope(*, masked: bool = False) -> LaneScope:
    """One row lane loop of eight lanes on a thread, with its tile mask when
    ``masked``."""
    scope = _threaded_column_scopes()[0]
    if not masked:
        return scope
    return dataclasses.replace(
        scope,
        names=scope.names | {"mask_0"},
        setup=(*scope.setup, *ast.parse("mask_0 = indices_0 < 10").body),
        masks=frozenset({"mask_0"}),
    )


def _placed(placement: list[ast.AST | LanePlacement] | None) -> list[object]:
    """The statements of a placement as text, a lane loop as the list of its own."""
    assert placement is not None
    return [
        _placed(item.items) if isinstance(item, LanePlacement) else ast.unparse(item)
        for item in placement
    ]


_PER_LANE_STORE_OF_A_TIMES_C = f"{_pointer('out', 'indices_0')}.store(a * c)"
# A device loop that adds up one value per lane (``a``) and one per tile
# (``t``), and an update of the carried ``c`` by the second.
_LOOP_WITH_BOTH_RESULTS = f"""\
c_copy = c
a = cutlass.Float32(0.0)
t = cutlass.Float32(0.0)
for tile_offset_2 in range(cutlass.Int32(0), cutlass.Int32(4)):
    a_copy = a
    t_copy = t
    v = {_pointer("x", "indices_0", "tile_offset_2")}.load()
    w = {_pointer("y", "tile_offset_2")}.load()
    a = a_copy + v
    t = t_copy + w
c = c_copy + t
{_PER_LANE_STORE_OF_A_TIMES_C}
"""
# A branch that assigns a per-lane value and updates the carried ``c``.
_BRANCH_WITH_BOTH_RESULTS = f"""\
c_copy = c
v = {_pointer("x", "indices_0")}.load()
if flag:
    a = v * 2.0
    c = c_copy + s
else:
    a = v
{_PER_LANE_STORE_OF_A_TIMES_C}
"""
# The loop under a branch, which holds the update too.
_LOOP_WITH_BOTH_RESULTS_IN_A_BRANCH = f"""\
c_copy = c
a = cutlass.Float32(0.0)
t = cutlass.Float32(0.0)
if flag:
    for tile_offset_2 in range(cutlass.Int32(0), cutlass.Int32(4)):
        a_copy = a
        t_copy = t
        v = {_pointer("x", "indices_0", "tile_offset_2")}.load()
        w = {_pointer("y", "tile_offset_2")}.load()
        a = a_copy + v
        t = t_copy + w
    c = c_copy + t
{_PER_LANE_STORE_OF_A_TIMES_C}
"""


@pytest.mark.parametrize(
    ("source", "update"),
    [
        (_LOOP_WITH_BOTH_RESULTS, "c = c_copy \\+ t updates the loop-carried c"),
        (
            _BRANCH_WITH_BOTH_RESULTS,
            "c = c_copy \\+ s updates the loop-carried c .* inside a branch",
        ),
        (
            _LOOP_WITH_BOTH_RESULTS_IN_A_BRANCH,
            "c = c_copy \\+ t updates the loop-carried c .* inside a branch",
        ),
    ],
    ids=["loop", "branch", "loop_in_a_branch"],
)
def test_per_tile_result_of_a_statement_with_per_lane_results_is_no_per_lane_value(
    source: str, update: str
) -> None:
    # Rule level.  The loop or branch reads the lane, and every name it
    # assigned counted as changing with the lane: the update of the carry
    # by its per-tile result passed as a per-lane one, and the full nest as
    # the tile program.  It repeats once per lane ...
    body: list[ast.AST] = list(ast.parse(source).body)
    scope = _row_lane_scope()
    with pytest.raises(exc.BackendUnsupported, match=f"not the tile program: {update}"):
        check_full_nest(body, [scope], rename_groups={})
    # ... unless the carry's value from before the tile is taken ahead of
    # the lanes, as the placement does: the update, which cannot leave the
    # loop (it reads what the loop computes), then assigns the same value
    # in every lane.
    placement = lane_placement.distribute_lane_loops(body, [scope], rename_groups={})
    assert _placed(placement)[0] == "c_copy = c"
    (inside,) = _placed(placement)[1:]
    assert isinstance(inside, list) and _PER_LANE_STORE_OF_A_TIMES_C in inside


def test_loop_in_a_branch_changes_with_the_lane_when_one_of_its_statements_does() -> (
    None
):
    # Rule level.  Nothing is carried here: the loop under the branch adds
    # up a value per lane and a value per tile from zero in every lane, so
    # the full nest is the tile program.  The loop changes with the lane
    # because one of its statements does; judged by its per-tile statement
    # it would be a lane-invariant statement that depends on its own
    # result, and the nest would be taken apart for nothing.
    source = _LOOP_WITH_BOTH_RESULTS_IN_A_BRANCH.replace("c_copy = c\n", "").replace(
        "    c = c_copy + t\n", ""
    )
    assert "c_copy" not in source
    body: list[ast.AST] = list(ast.parse(source).body)
    scope = _row_lane_scope()
    assert lane_placement.full_nest_inexactness(body, [scope], rename_groups={}) is None


def test_statement_of_a_branch_that_reads_only_the_tile_mask_repeats() -> None:
    # Rule level.  The tile mask skips a statement in the lanes past the
    # tile's end and changes nothing in the others, so under a branch too a
    # load that reads nothing else of the lane is the same load in every
    # lane: from the second lane on it reads the element the first lane's
    # pass stored.
    source = f"""\
if flag:
    s = {_pointer("x", "tile_offset_1")}.load() if mask_0 else cutlass.Float32(0.0)
    {_pointer("x", "indices_0")}.store(s)
"""
    body: list[ast.AST] = list(ast.parse(source).body)
    reason = lane_placement.full_nest_inexactness(
        body, [_row_lane_scope(masked=True)], rename_groups={}
    )
    assert reason is not None
    assert "lane-invariant load of x" in reason and "inside a branch" in reason


def test_nest_that_is_exact_with_its_nested_reduction_read_is_kept() -> None:
    # Rule level.  ``s`` starts from a load that is the same in every lane
    # and takes a per-lane term under a branch, so its load cannot leave the
    # loop; the nested loop reduces over ``x`` and reads no lane.  Repeated
    # per lane, the load reads what it read and the nested loop adds up
    # what it added up: the nest is the tile program.  With the nested loop
    # taken for a statement that may store to ``x``, the load counted as
    # repeating after a store, and the body, which has no other nest, was
    # rejected.
    source = f"""
        s = {_pointer("x", "tile_offset_1")}.load()
        acc = cutlass.Float32(0.0)
        for tile_offset_2 in range(0, 16, 16):
            for lane_2 in range(16):
                v = {_pointer("x", "lane_2")}.load()
                total = cutlass.Float32({_reduce_marker("lane_2")})
                acc = acc + total
        if flag:
            s = s + {_pointer("y", "indices_0")}.load()
        {_pointer("out", "indices_0")}.store(acc * s)
        """
    body = _lane_reduce_body(source, {"lane_2": "lane_2"})
    scope = _row_lane_scope()
    assert lane_placement.full_nest_inexactness(body, [scope], rename_groups={}) is None
    assert lane_placement.distribute_lane_loops(body, [scope], rename_groups={}) is None


def test_update_beside_an_atomic_left_to_the_lane_split_is_checked() -> None:
    # Rule level: beside a nested reduction, a branch that counts its row
    # once (an atomic uniform along the row's lanes, which the lane split
    # issues at their first lane) and advances the tile loop's carry.  The
    # atomic's repetition is the split's to judge; the update's is not.
    source = f"""
        c_copy = c
        acc = cutlass.Float32(0.0)
        for tile_offset_2 in range(0, 16, 16):
            for lane_2 in range(16):
                v = {_pointer("x", "lane_2")}.load()
                total = cutlass.Float32({_reduce_marker("lane_2")})
                acc = acc + total
        if flag:
            c = c_copy + 1.0
            cute.arch.atomic_add((counts.iterator + cute.crd2idx((tile_offset_1,), counts.layout)).llvm_ptr, val=1, sem='relaxed')
        {_pointer("out", "indices_0")}.store(acc * c)
        """
    scope = _row_lane_scope()

    def body(branch: str = "") -> list[ast.AST]:
        statements = _lane_reduce_body(
            source.replace("            c = c_copy + 1.0\n", branch),
            {"lane_2": "lane_2"},
        )
        for statement in statements:
            for node in ast.walk(statement):
                if isinstance(node, ast.Call) and ast.unparse(node.func).endswith(
                    "atomic_add"
                ):
                    setattr(
                        node, HELION_ATOMIC_UNIFORM_LANES_ATTR, frozenset({"lane_0"})
                    )
        return statements

    reason = lane_placement.full_nest_inexactness(
        body("            c = c_copy + 1.0\n"), [scope], rename_groups={}
    )
    assert reason is not None and "would repeat once per lane_0" in reason
    # The count alone is left to the split, as it was.
    assert (
        lane_placement.full_nest_inexactness(body(), [scope], rename_groups={}) is None
    )


# A store through a pointer of unknown origin (a stack tensor's member).
_MAKE_PTR_STORE = (
    "(cute.make_ptr(cutlass.Float32, cutlass.Int64(addr), cute.AddressSpace.gmem)"
    " + cutlass.Int32(indices_0)).store(acc)"
)


# The table of the load exemption (KNOWN_GAPS.md,
# cute-load-behind-per-lane-atomics-reads-early-lanes): a per-lane branch that
# writes ``buf`` (rows), then a lane-invariant load of one element of ``buf``.
# The rule: the load is exempt only when every write to ``buf`` in the branch
# is an atomic call; a plain store to ``buf`` beside them keeps the conflict,
# whichever element either addresses, in either spelling of a store (the
# pointer's method, the free ``cute.arch.store``, through a pointer the
# branch binds from the tensor's iterator, at any offset), and a store whose
# tensor no name tells (``cute.make_ptr`` of an address) keeps it for every
# tensor.
_EXEMPTION_WRITES = {
    "atomic": [_atomic_add("buf", "indices_0")],
    "atomic_and_store_same": [
        _atomic_add("buf", "indices_0"),
        f"{_pointer('buf', 'indices_0')}.store(acc)",
    ],
    "atomic_and_store_other": [
        _atomic_add("buf", "indices_0 + 8"),
        f"{_pointer('buf', 'indices_0')}.store(acc)",
    ],
    "store": [f"{_pointer('buf', 'indices_0')}.store(acc)"],
    "two_atomics": [
        _atomic_add("buf", "indices_0"),
        _atomic_add("buf", "indices_0 + 8"),
    ],
    "atomic_elsewhere_and_store": [
        _atomic_add("hits", "indices_0"),
        f"{_pointer('buf', 'indices_0')}.store(acc)",
    ],
    "atomic_and_arch_store": [
        _atomic_add("buf", "indices_0 + 8"),
        f"cute.arch.store({_pointer('buf', 'indices_0')}, acc)",
    ],
    "atomic_and_unnamed_store": [
        _atomic_add("buf", "indices_0 + 8"),
        f"ptr = {_pointer('buf', 'indices_0')}",
        "ptr.store(acc)",
    ],
    # The offset names a tensor (`offsets`), the base does not.
    "atomic_and_store_at_a_named_offset": [
        _atomic_add("buf", "indices_0 + 8"),
        f"ptr = {_pointer('buf', 'indices_0')}",
        "(ptr + offsets[0]).store(acc)",
    ],
    # A pointer of unknown origin (a stack tensor's member pointer).
    "atomic_and_store_through_make_ptr": [
        _atomic_add("buf", "indices_0 + 8"),
        _MAKE_PTR_STORE.replace("cutlass.Int32(indices_0)", "offsets[0]"),
    ],
}
_EXEMPT_WRITES = {"atomic", "two_atomics"}


@pytest.mark.parametrize("loaded", ["tile_offset_0", "tile_offset_0 + 1"])
@pytest.mark.parametrize("writes", list(_EXEMPTION_WRITES))
def test_load_behind_atomics_is_exempt_only_where_atomics_alone_write(
    writes: str, loaded: str
) -> None:
    # Rule level, beside a nested reduction.  The element loaded (the first
    # lane's, which only the first lane writes, or the second lane's) does not
    # decide: the check cannot tell them apart, and the exemption covers both
    # (the entry lists the second).
    branch = "\n".join(f"    {line}" for line in _EXEMPTION_WRITES[writes])
    source = (
        "acc = cutlass.Float32(0.0)\n"
        "for tile_offset_2 in range(0, 16, 16):\n"
        "    for lane_2 in range(16):\n"
        f"        v = {_pointer('x', 'lane_2')}.load()\n"
        f"        total = cutlass.Float32({_reduce_marker('lane_2')})\n"
        "        acc = acc + total\n"
        f"if flag:\n{branch}\n"
        f"w = {_pointer('buf', loaded)}.load()\n"
        f"{_pointer('out', 'indices_0')}.store(acc * w)\n"
    )
    body = _lane_reduce_body(source, {"lane_2": "lane_2"})
    reason = lane_placement.full_nest_inexactness(
        body, [_row_lane_scope()], rename_groups={}
    )
    if writes in _EXEMPT_WRITES:
        assert reason is None, reason
    elif writes == "atomic_and_store_through_make_ptr":
        # Behind the placeholder the store writes every tensor: the first
        # conflict found is the nested reduction's load of ``x``.
        assert reason is not None and "lane-invariant load of x" in reason, reason
    else:
        assert reason is not None and "lane-invariant load of buf" in reason, reason


# A store through a pointer held in a name writes the tensor whose iterator
# the body binds the name from (``_held_pointer_tensors``), in the store's
# branch or in another statement ahead of it, so a lane-invariant load of
# that tensor after the per-lane stores is refused as it is behind a store
# spelled through the tensor's name.  A pointer of another origin
# (``cute.make_ptr`` of an address: a stack tensor's member) names no tensor
# and is read as on origin/main in a root body (KNOWN_GAPS.md,
# cute-held-pointer-store-touches-no-tensor).
_HELD_POINTER_STORES = {
    "named": ["if flag:", f"    {_pointer('buf', 'indices_0')}.store(acc)"],
    "iterator_in_the_branch": [
        "if flag:",
        f"    ptr = {_pointer('buf', 'indices_0')}",
        "    ptr.store(acc)",
    ],
    "iterator_in_another_statement": [
        f"ptr = {_pointer('buf', 'indices_0')}",
        "if flag:",
        "    ptr.store(acc)",
    ],
    "iterator_at_a_named_offset": [
        "if flag:",
        f"    ptr = {_pointer('buf', 'tile_offset_0')}",
        "    (ptr + lane_offsets[lane_0]).store(acc)",
    ],
    "make_ptr": ["if flag:", f"    {_MAKE_PTR_STORE}"],
}


@pytest.mark.parametrize("store", list(_HELD_POINTER_STORES))
def test_a_store_through_a_pointer_bound_from_a_tensor_writes_that_tensor(
    store: str,
) -> None:
    source = "\n".join(
        [
            "acc = cutlass.Float32(7.0)",
            *_HELD_POINTER_STORES[store],
            f"w = {_pointer('buf', 'tile_offset_0 + 1')}.load()",
            f"{_pointer('out', 'indices_0')}.store(acc * w)",
        ]
    )
    body: list[ast.AST] = list(ast.parse(source).body)
    if store == "make_ptr":
        lane_placement.distribute_lane_loops(
            body, [_row_lane_scope()], rename_groups={}
        )
        return
    with pytest.raises(
        exc.BackendUnsupported, match="lane-invariant load of buf would repeat"
    ):
        lane_placement.distribute_lane_loops(
            body, [_row_lane_scope()], rename_groups={}
        )


# In a body that origin/main leaves whole (here behind the placeholder of a
# nested reduction, which the distribution reads; also a lane loop the lane
# split keeps whole and a root body whose lane loop a reverse scan reversed)
# a store whose tensor no name tells writes every tensor of the body, so no
# placement there relies on what it does not write.  Without the nested
# reduction the body is a root body, read as on origin/main.
@pytest.mark.parametrize("nested", [True, False], ids=["behind_a_placeholder", "root"])
def test_a_store_of_unknown_origin_writes_every_tensor_where_origin_main_kept_the_nest(
    nested: bool,
) -> None:
    reduction = (
        "for tile_offset_2 in range(0, 16, 16):\n"
        "    for lane_2 in range(16):\n"
        f"        v = {_pointer('x', 'lane_2')}.load()\n"
        f"        total = cutlass.Float32({_reduce_marker('lane_2')})\n"
        "        acc = acc + total\n"
        if nested
        else ""
    )
    source = (
        "acc = cutlass.Float32(0.0)\n"
        f"{reduction}"
        f"if flag:\n    {_MAKE_PTR_STORE}\n"
        f"w = {_pointer('buf', 'tile_offset_0 + 1')}.load()\n"
        f"{_pointer('out', 'indices_0')}.store(acc * w)\n"
    )
    body = _lane_reduce_body(source, {"lane_2": "lane_2"})
    reason = lane_placement.full_nest_inexactness(
        body, [_row_lane_scope()], rename_groups={}
    )
    if nested:
        # Every tensor: the nested reduction's load of ``x`` conflicts first.
        assert reason is not None and "lane-invariant load of x" in reason, reason
    else:
        assert reason is None, reason


def test_a_kept_lane_loop_reads_a_store_of_unknown_origin_as_writing_every_tensor() -> (
    None
):
    # The kept loop's own per-tile load of ``buf`` after a store through a
    # pointer of unknown origin is refused, not placed ahead of the stores.
    loop = _kept_lane_loop(
        "index = base + cutlass.Int32(lane)\n"
        "acc_copy = acc\n"
        f"v = {_pointer('x', 'index')}.load()\n"
        "ptr = cute.make_ptr(cutlass.Float32, cutlass.Int64(addr), cute.AddressSpace.gmem)\n"
        "(ptr + cutlass.Int32(index)).store(v)\n"
        f"w = {_pointer('buf', 'base + 1')}.load()\n"
        f"{_SHARE.format(value='v * w')}\n"
        "acc = acc_copy + share\n"
    )
    with pytest.raises(exc.BackendUnsupported, match="buf"):
        place_kept_lane_loops([loop], rename_groups={}, masks=())


def test_entry_copy_of_a_carry_selected_by_the_lanes_mask_stays_in_the_loop() -> None:
    # The update's value is zero in the lanes past the tile's end: it is not
    # the same in every lane, so the copy of the carry is no per-tile
    # statement and the nest is rejected, as before.
    body: list[ast.AST] = list(
        ast.parse(
            "c_copy = c\n"
            "t = w if mask_0 else cutlass.Float32(0)\n"
            "c = c_copy + t\n"
            f"{_pointer('out', 'indices_0')}.store(c)\n"
        ).body
    )
    with pytest.raises(
        exc.BackendUnsupported, match="c = c_copy \\+ t updates the loop-carried c"
    ):
        lane_placement.distribute_lane_loops(
            body, [_row_lane_scope(masked=True)], rename_groups={}
        )


_REDEFINED_IN_A_BRANCH = f"""\
s = {_pointer("scale", "tile_offset_1")}.load()
if flag:
    s = s * 2.0
{_pointer("out", "indices_0")}.store(s)
"""
_SUMMED_AFRESH = f"""\
t = cutlass.Float32(0.0)
for tile_offset_2 in range(cutlass.Int32(0), cutlass.Int32(4)):
    t_copy = t
    w = {_pointer("y", "tile_offset_2")}.load()
    t = t_copy + w
{_pointer("out", "indices_0")}.store(t)
"""


@pytest.mark.parametrize(
    "source", [_REDEFINED_IN_A_BRANCH, _SUMMED_AFRESH], ids=["branch", "loop"]
)
def test_statement_reading_a_name_its_own_pass_defined_repeats_without_effect(
    source: str,
) -> None:
    # Rule level.  ``s = s * 2.0`` and ``t = t_copy + w`` read a value the
    # same lane's pass assigned just before: every lane starts afresh.
    # Both nests were rejected as depending on their own result, which they
    # do only when the value comes from before the pass (the "carried" case
    # of ``test_repeated_if_depends_only_on_values_from_before_it``).
    body: list[ast.AST] = list(ast.parse(source).body)
    check_full_nest(body, [_row_lane_scope()], rename_groups={})


_SHARE = (
    "share = cutlass.Float32(_cute_grouped_reduce_warp({value}, 'sum', "
    "cutlass.Float32(0), tid, pre=1, group_span=4))"
)


def _kept_lane_loop(source: str, *, owns_reduction: bool = True) -> ast.For:
    """A loop the split kept whole, with its own per-lane share or around
    a nested reduction."""
    loop = _create_lane_loop("lane", 4, list(ast.parse(source).body))
    shares = frozenset({"share"}) if owns_reduction else frozenset()
    setattr(loop, HELION_LANE_KEPT_ATTR, shares)
    return loop


@pytest.mark.parametrize("own", [True, False], ids=["own", "nested"])
def test_kept_lane_loop_gives_up_its_per_tile_statements(own: bool) -> None:
    # The reduction can be the loop's own or a nested one varying with its
    # index. Either way the counter advances once per tile.
    loop = _kept_lane_loop(
        "index = base + cutlass.Int32(lane)\n"
        "n_copy = n\n"
        "acc_copy = acc\n"
        f"v = {_pointer('x', 'index')}.load()\n"
        "n = n_copy + 1.0\n"
        f"{_SHARE.format(value='v * n')}\n"
        "acc = acc_copy + share\n",
        owns_reduction=own,
    )
    result = place_kept_lane_loops([loop], rename_groups={}, masks=())
    assert [ast.unparse(node) for node in result[:-1]] == [
        "n_copy = n",
        "n = n_copy + 1.0",
    ]
    assert result[-1] is loop
    assert not hasattr(loop, HELION_LANE_KEPT_ATTR)
    assert not _assignments(loop, "n") and len(_assignments(loop, "acc")) == 1


def test_kept_lane_loop_adds_up_a_share_that_is_the_same_in_every_lane() -> None:
    # A lane's share is added once per lane whatever it is computed from:
    # ``acc`` is no per-tile update although nothing it reads reads the lane.
    loop = _kept_lane_loop(
        f"acc_copy = acc\n{_SHARE.format(value='w')}\nacc = acc_copy + share\n"
    )
    body = list(loop.body)
    assert place_kept_lane_loops([loop], rename_groups={}, masks=()) == [loop]
    assert loop.body == body


def test_kept_lane_loop_without_an_exact_placement_is_rejected() -> None:
    # The program stores every lane's element of ``x``, loads the first one
    # and stores it to every lane's element of ``out``: the load belongs
    # after the lanes' stores to ``x`` and ahead of their stores to ``out``.
    loop = _kept_lane_loop(
        "index = base + cutlass.Int32(lane)\n"
        "acc_copy = acc\n"
        f"v = {_pointer('y', 'index')}.load()\n"
        f"{_SHARE.format(value='v')}\n"
        "acc = acc_copy + share\n"
        f"{_pointer('x', 'index')}.store(v)\n"
        f"first = {_pointer('x', 'base')}.load()\n"
        f"{_pointer('out', 'index')}.store(first)\n"
    )
    with pytest.raises(
        exc.BackendUnsupported,
        match="a lane-invariant load of x would repeat .* a per-lane store to it",
    ):
        place_kept_lane_loops([loop], rename_groups={}, masks=())


def _readback_loop() -> ast.For:
    return _kept_lane_loop(
        "index = base + cutlass.Int32(lane)\n"
        f"{_pointer('out', 'base')}.store(total)\n"
        f"v = {_pointer('x', 'index')}.load()\n"
        "cute.arch.sync_threads()\n"
        f"first = {_pointer('out', 'base')}.load()\n"
        f"{_pointer('out', 'index')}.store(v + first)\n",
        owns_reduction=False,
    )


@pytest.mark.parametrize("tagged", [False, True], ids=["general", "may_alias"])
def test_enclosing_loop_saves_inputs_across_a_barrier_it_cannot_move(
    tagged: bool,
) -> None:
    # The barrier has to stay after the per-lane load. Keep that load's
    # values for a second pass so the first store and readback run once.
    loop = _readback_loop()
    if tagged:
        setattr(loop.body[3], HELION_RAW_BARRIER_TENSORS_ATTR, frozenset({"out"}))
    result = place_kept_lane_loops(
        [loop],
        rename_groups={},
        masks=(),
        proven_disjoint_tensor_pairs=() if tagged else {frozenset({"x", "out"})},
    )
    reads, writes = [s for s in result if isinstance(s, ast.For)]
    assert _accesses(reads, "x") and not _accesses(reads, "out")
    assert _accesses(writes, "out") and not _accesses(writes, "x")
    _one_barrier_between(result, "x.iterator", "first =")
    assert _index_of(result, ".store(") < result.index(reads)
    assert _index_of(result, "first =") < result.index(writes)


def test_enclosing_loop_starts_a_fresh_list_of_saved_inputs_per_row() -> None:
    # An update of total forces placement of the row loop after the column
    # loop splits. Each row must read back its own saved inputs.
    rows = _create_lane_loop(
        "row",
        2,
        [*ast.parse("total = total + 1\nbase = 4 * row").body, _readback_loop()],
        constexpr=True,
    )
    setattr(rows, HELION_LANE_KEPT_ATTR, frozenset())
    placed = place_kept_lane_loops(
        [rows],
        rename_groups={},
        masks=(),
        proven_disjoint_tensor_pairs={frozenset({"x", "out"})},
    )
    body = textwrap.indent("\n".join(map(ast.unparse, placed)), "    ")
    code = f"""\
def kernel(x, out):
    total = 9
{body}
def wrapper(x, out):
    _default_cute_launcher(kernel, (1,), x, out, block=(1,))
    return out
"""
    x = torch.arange(8.0)
    run = execute_thread_program(code, (x, torch.empty_like(x)))
    torch.testing.assert_close(run.result, x + 10, rtol=0, atol=0, msg=code)


def test_kept_lane_loop_check_orders_a_load_through_another_view() -> None:
    # Rule level.  Every lane stores its share through ``a``; the tile's
    # first element is loaded through ``b`` and stored, times the count of
    # the tiles, to every lane's element of ``out``.  When ``b`` views the
    # storage of ``a`` the load reads, from the second lane on, what the
    # first lane stored, and no placement of whole statements helps.  The
    # check sees that through its groups alone: as two tensors the load
    # leaves the loop with the count.
    source = (
        "index = base + cutlass.Int32(lane)\n"
        "run_copy = run\n"
        "acc_copy = acc\n"
        f"v = {_pointer('y', 'index')}.load()\n"
        f"{_SHARE.format(value='v')}\n"
        "acc = acc_copy + share\n"
        f"{_pointer('a', 'index')}.store(share)\n"
        f"first = {_pointer('b', 'base')}.load()\n"
        "run = run_copy + 1.0\n"
        f"{_pointer('out', 'index')}.store(first * run)\n"
    )
    loop = _kept_lane_loop(source)
    result = place_kept_lane_loops([loop], rename_groups={}, masks=())
    assert result[-1] is loop
    assert f"first = {_pointer('b', 'base')}.load()" in [
        ast.unparse(node) for node in result[:-1]
    ]
    with pytest.raises(
        exc.BackendUnsupported,
        match="a lane-invariant load of a would repeat .* a per-lane store to it",
    ):
        place_kept_lane_loops(
            [_kept_lane_loop(source)], rename_groups={"b": "a"}, masks=()
        )


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _tiles_counted_beside_weighted_sums_of_a_view(x: torch.Tensor) -> torch.Tensor:
    """``_tiles_counted_beside_weighted_sums`` with the innermost loop
    reading its row through a view the host takes of ``x``: a second
    argument of the device function on the same storage."""
    m, n = x.size()
    view = x.view(m, n)
    out = torch.empty_like(x)
    for tile_m in hl.tile(m):
        for tile_a in hl.tile(n):
            va = x[tile_m, tile_a]
            acc = hl.zeros([tile_m, tile_a], dtype=torch.float32)
            run = hl.zeros([tile_m], dtype=torch.float32)
            for tile_b in hl.tile(n):
                vb = x[tile_m, tile_b]
                part = hl.zeros([tile_m, tile_a, tile_b], dtype=torch.float32)
                for tile_c in hl.tile(n):
                    vc = view[tile_m, tile_c]
                    part = part + (
                        va[:, :, None, None]
                        * vb[:, None, :, None]
                        * vc[:, None, None, :]
                    ).sum(-1)
                run = run + 1.0
                acc = acc + (part * run[:, None, None]).sum(-1)
            out[tile_m, tile_a] = acc
    return out


def test_kept_lane_loop_check_gets_the_arguments_that_share_storage(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The check of a lane loop that the lane split keeps whole runs on the
    # finished body, from the root passes.  It gets the groups the nest
    # check of a body under construction gets: an argument that views
    # another's storage counts as that argument.
    args = (torch.empty(4, 16),)
    # Bound once before the patch: the first bind reloads modules.
    _nested_reduction_code(
        _tiles_counted_beside_weighted_sums_of_a_view, args, **_KEPT_LANE_LOOP_CONFIG
    )
    seen: list[dict[str, str]] = []
    checked = lane_root_passes.place_kept_lane_loops

    def recording(
        body: list[ast.AST],
        *,
        rename_groups: dict[str, str],
        masks: frozenset[str],
        proven_disjoint_tensor_pairs: Collection[frozenset[str]] = (),
    ) -> list[ast.AST]:
        seen.append(dict(rename_groups))
        return checked(
            body,
            rename_groups=rename_groups,
            masks=masks,
            proven_disjoint_tensor_pairs=proven_disjoint_tensor_pairs,
        )

    monkeypatch.setattr(lane_root_passes, "place_kept_lane_loops", recording)
    code, _ = _nested_reduction_code(
        _tiles_counted_beside_weighted_sums_of_a_view, args, **_KEPT_LANE_LOOP_CONFIG
    )
    # Both calls, around the lane split, and the split kept a loop for them.
    assert len(seen) == 2, code
    assert all(groups.get("view") == "x" for groups in seen), seen
    (lane_loop,) = _loops(_kernel_function(code), "lane_2")
    assert _assignments(lane_loop, "acc"), code


@helion.kernel(backend="cute", static_shapes=True)
def _row_over_its_first_column(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """A sum over a range in the first column, and then the whole row."""
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile, 0] = y[tile, hl.arange(2)].sum(-1)
        out[tile, :] = x[tile, :] + 1
    return out


# One row or several per thread, including a partial tile and a slice
# whose extent equals the tile size.
@pytest.mark.parametrize(
    ("rows", "cols", "threads", "layout"),
    [(4, 16, 4, "blocked"), (4, 16, 1, "blocked"), (7, 4, 2, "strided")],
)
def test_a_slices_lane_loop_stores_its_first_column_once(
    rows: int, cols: int, threads: int, layout: str
) -> None:
    # The sum has lanes of its own inside the lane loop of the row, which
    # repeated the store of the sum: from the second lane on, over the element
    # that the first lane of the row had stored.
    x = _pair_sum_input((rows, cols + 3))[:, :cols]
    arguments = (x, _pair_sum_input((rows, 2)) + 100)
    code = _generate(
        _row_over_its_first_column,
        arguments,
        block_sizes=[4],
        num_threads=[threads, 1, 1],
        cute_lane_layouts=[layout] * 3,
    )
    result = execute_thread_program(code, arguments).result
    torch.testing.assert_close(result, x + 1, rtol=0, atol=0, msg=code)


@helion.kernel(backend="cute", static_shapes=True)
def _tile_over_its_first_element(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile.begin] = y[tile.begin, :].sum(-1)
        out[tile] = x[tile] + 1
    return out


def test_a_tiles_lane_loop_stores_its_first_element_once() -> None:
    x = torch.arange(4.0)
    arguments = (x, torch.ones(4, 16))
    code = _generate(
        _tile_over_its_first_element, arguments, block_sizes=[4], num_threads=[1, 1]
    )
    run = execute_thread_program(code, arguments)
    torch.testing.assert_close(run.result, x + 1, rtol=0, atol=0)
    assert sum(map(len, run.stored.values())) == x.numel() + 1, code


def test_a_vector_tiles_lane_loop_stores_its_first_element_once() -> None:
    code = _generate(
        _tile_over_its_first_element,
        (torch.arange(8.0), torch.ones(8, 16)),
        block_sizes=[8],
        num_threads=[1, 1],
        cute_vector_widths=[1, 4],
    )
    function = _kernel_function(code)
    (lane_loop,) = _loops(function, "lane_0")
    assert _loops(lane_loop, "vec_lane_0"), code
    assert not _accesses(lane_loop, "y"), code
    (store,) = _scalar_stores(function, "out")
    assert any(
        isinstance(stmt, ast.Expr) and stmt.value is store
        for stmt in function.body[: function.body.index(lane_loop)]
    ), code


@helion.kernel(backend="cute", static_shapes=True)
def _add_stored_sum(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile.begin] = y[tile.begin, :].sum(-1)
        out[tile] = x[tile] + out[tile.begin]
    return out


def test_tile_reads_its_stored_sum_once_after_the_barrier() -> None:
    # A per-lane load from x precedes the barrier. The store, barrier and
    # readback of the sum must all precede the per-lane stores.
    x = torch.arange(1.0, 12.0)
    y = _pair_sum_input((11, 10))[:, :7]
    code = _generate(_add_stored_sum, (x, y), block_sizes=[4], num_threads=[1, 1])
    _one_barrier_between(_kernel_function(code).body, ".store(", "out.iterator")
    result = execute_thread_program(code, (x, y)).result
    sums = y[::4].sum(-1).repeat_interleave(4)[: x.numel()]
    torch.testing.assert_close(result, x + sums, rtol=0, atol=0, msg=code)


@helion.kernel(backend="cute", static_shapes=True)
def _write_through_overlapping_arguments(
    x: torch.Tensor, y: torch.Tensor, a: torch.Tensor, b: torch.Tensor
) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        s = y[tile.begin, :].sum(-1)
        a[tile] = x[tile]
        b[tile.begin] = s
        out[3] = s
        out[tile] = x[tile] + 1
    return out


def test_enclosing_loop_preserves_stores_through_overlapping_arguments() -> None:
    # Static shapes give a and b different fake storages. Moving the store
    # through b ahead of the loop let the first store through a erase it.
    x = torch.arange(4.0)
    y = torch.ones(4, 16)
    a = torch.full_like(x, -1)
    args = (x, y, a, a.view_as(a))
    code = _generate(
        _write_through_overlapping_arguments, args, block_sizes=[4], num_threads=[1, 1]
    )
    run = execute_thread_program(code, args)
    expected = x.clone()
    expected[0] = y[0].sum()
    torch.testing.assert_close(a, expected, rtol=0, atol=0, msg=code)
    torch.testing.assert_close(run.result, x + 1, rtol=0, atol=0, msg=code)
    assert sum(map(len, run.stored.values())) == 2 * (x.numel() + 1), code


@helion.kernel(backend="cute", static_shapes=True)
def _overwrite_first_through_an_alias(
    x: torch.Tensor, y: torch.Tensor, a: torch.Tensor, b: torch.Tensor
) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        a[tile.begin] = y[tile.begin, :].sum(-1)
        b[tile] = x[tile] + 1
    return b


def test_overlapping_arguments_alone_require_placement() -> None:
    x = torch.arange(4.0)
    a = torch.full_like(x, -1)
    args = (x, torch.ones(4, 16), a, a.view_as(a))
    code = _generate(
        _overwrite_first_through_an_alias, args, block_sizes=[4], num_threads=[1, 1]
    )
    run = execute_thread_program(code, args)
    torch.testing.assert_close(a, x + 1, rtol=0, atol=0, msg=code)
    assert sum(map(len, run.stored.values())) == x.numel() + 1, code


@helion.kernel(backend="cute", static_shapes=True)
def _read_sum_from_an_argument(
    x: torch.Tensor, y: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        out[tile.begin] = y[tile.begin, :].sum(-1)
        out[tile] = x[tile] + out[tile.begin]
    return out


@pytest.mark.parametrize("offset", [4, 1], ids=["apart", "overlapping"])
def test_enclosing_loop_reads_the_sum_through_shared_storage(offset: int) -> None:
    buf = torch.arange(1.0, 9.0)
    x, out = buf[:4], buf[offset : offset + 4]
    y = torch.ones(4, 16)
    args = (x, y, out)
    expected = buf.clone()
    expected[offset] = y[0].sum()
    expected[offset : offset + 4] = expected[:4] + expected[offset]
    code = _generate(
        _read_sum_from_an_argument, args, block_sizes=[4], num_threads=[1, 1]
    )
    execute_thread_program(code, args)
    torch.testing.assert_close(buf, expected, rtol=0, atol=0, msg=code)


def test_wide_readback_of_views_that_share_no_element() -> None:
    # The loads of x wait for no store: the sum is stored ahead of the lanes.
    buf = torch.arange(1.0, 257.0)
    x, out = buf[:128], buf[128:]
    y = torch.ones(128, 16)
    expected = x + y[0].sum()
    args = (x, y, out)
    code = _generate(
        _read_sum_from_an_argument, args, block_sizes=[128], num_threads=[1, 1]
    )
    result = execute_thread_program(code, args).result
    torch.testing.assert_close(result, expected, rtol=0, atol=0, msg=code)


@helion.kernel(backend="cute", static_shapes=True)
def _read_sum_beside_a_longer_view(
    x: torch.Tensor, y: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    view = x.as_strided((4,), (1,))
    for tile in hl.tile(4):
        out[tile.begin] = x[tile.begin] + y[tile.begin, :].sum(-1)
        out[tile] = view[tile] + out[tile.begin]
    return out


@helion.kernel(backend="cute", static_shapes=True)
def _read_sum_of_a_moved_argument(
    x: torch.Tensor, y: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    x.as_strided_((4,), (1,), 0)
    for tile in hl.tile(4):
        out[tile.begin] = x[tile.begin] + y[tile.begin, :].sum(-1)
        out[tile] = x[tile] + out[tile.begin]
    return out


@pytest.mark.parametrize(
    ("kernel", "x_at"),
    [
        # x and out share no element, but the view of x has some of out's.
        (_read_sum_beside_a_longer_view, slice(0, 8, 2)),
        # x lies behind out until the wrapper moves it.  A trace with static
        # shapes has each argument at offset 0 and does not show that.
        (_read_sum_of_a_moved_argument, slice(8, 12)),
    ],
    ids=["a_view_of_x", "x_moved"],
)
def test_arguments_apart_at_the_call_can_meet_in_the_wrapper(
    kernel: helion.Kernel, x_at: slice
) -> None:
    buf = torch.arange(1.0, 13.0)
    # Every program reads buf[:4] and stores to buf[1:8:2].
    x, out = buf[x_at], buf[1:8:2]
    y = torch.ones(4, 16)
    expected = buf.clone()
    expected[1] = 1 + y[0].sum()
    expected[1:8:2] = expected[:4] + expected[1]
    args = (x, y, out)
    code = _generate(kernel, args, block_sizes=[4], num_threads=[1, 1])
    execute_thread_program(code, args)
    torch.testing.assert_close(buf, expected, rtol=0, atol=0, msg=code)


@helion.kernel(backend="cute", static_shapes=False)
def _read_sum_of_two_views(
    x: torch.Tensor, view: torch.Tensor, y: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        out[tile.begin] = x[tile.begin] + y[tile.begin, :].sum(-1)
        out[tile] = view[tile] + out[tile.begin]
    return out


def test_arguments_of_one_storage_have_no_proof_of_their_own() -> None:
    # With dynamic shapes x and view have one storage in the trace, and the lane
    # loops take both for one tensor. out, which has another one, shares elements
    # with view alone.
    buf = torch.arange(1.0, 9.0)
    x, view, out = buf[::2], buf[:4], torch.from_dlpack(buf)[1::2]
    y = torch.ones(4, 16)
    expected = buf.clone()
    expected[1] = 1 + y[0].sum()
    expected[1::2] = expected[:4] + expected[1]
    args = (x, view, y, out)
    code = _generate(_read_sum_of_two_views, args, block_sizes=[4], num_threads=[1, 1])
    execute_thread_program(code, args)
    torch.testing.assert_close(buf, expected, rtol=0, atol=0, msg=code)


@helion.kernel(backend="cute", static_shapes=True)
def _two_rows_from_others(
    a: torch.Tensor, b: torch.Tensor, c: torch.Tensor, d: torch.Tensor
) -> None:
    for row in hl.tile(a.size(0)):
        b[row, :24] = d[row, 24:]
        a[row, :] = c[row, :]


@helion.kernel(backend="cute", static_shapes=True)
def _largest_beside_a_copy(
    a: torch.Tensor, b: torch.Tensor, c: torch.Tensor, out: torch.Tensor
) -> None:
    for row in hl.tile(a.size(0)):
        out[row] = a[row, :].amax(-1)
        c[row, :] = b[row, :] + 1


@pytest.mark.parametrize(
    ("kernel", "starts", "config"),
    [
        # The last column of a is the first one of b, and c and d lie behind them.
        (
            _two_rows_from_others,
            (0, 47, 95, 143),
            {
                "block_sizes": [8],
                "num_threads": [1, 8, 32],
                "reduction_loops": [16],
                "cute_vector_widths": [16, 8, 4],
                "cute_store_policy": "l2_evict_last",
            },
        ),
        # The last column of b is the first one of c, and a lies ahead of them.
        (
            _largest_beside_a_copy,
            (0, 48, 95),
            {
                "block_sizes": [16],
                "num_threads": [2, 2],
                "reduction_loops": [None],
                "cute_vector_widths": [1, 8],
            },
        ),
    ],
    ids=["two_stores", "a_load_and_a_store"],
)
def test_a_write_that_may_meet_another_argument_ends_the_proof(
    kernel: helion.Kernel, starts: tuple[int, ...], config: dict[str, object]
) -> None:
    # Neither order is kept (KNOWN_GAPS.md,
    # cute-lane-loop-runs-accesses-lane-by-lane): two threads store the element that
    # a and b share, and c is stored lane by lane while b is still loaded. With the
    # other views proven apart, a went in packets, and now and then a launch left the
    # wrong value there; the second config compiled, and was wrong in every launch.
    # Rows of 192 start at a packet.
    buf = torch.empty(16, 192)
    out = (torch.empty(16),) if kernel is _largest_beside_a_copy else ()

    def code(*starts: int) -> str:
        args = (*(buf[:, at : at + 48] for at in starts), *out)
        return _generate(kernel, args, **config)

    apart = code(*(at * 48 for at in range(len(starts))))
    # Views that all share an element have no proof at all.
    if kernel is _two_rows_from_others:
        without = code(*range(len(starts)))
        assert code(*starts) == without
        assert apart != without, "no proof"
    else:
        for views in (starts, range(len(starts))):
            with pytest.raises(exc.BackendUnsupported):
                code(*views)


_MODULE_ROWS = torch.empty(16, 192)


@helion.kernel(backend="cute", static_shapes=True)
def _largest_of_a_view_past_its_argument(
    a: torch.Tensor, rest: torch.Tensor, c: torch.Tensor, out: torch.Tensor
) -> None:
    b = rest.as_strided((16, 48), (192, 1), 47)
    for row in hl.tile(a.size(0)):
        out[row] = b[row, :].amax(-1)
        a[row, :] = c[row, :] + 1


@helion.kernel(backend="cute", static_shapes=True)
def _largest_of_a_tensor_of_the_module(
    a: torch.Tensor, rest: torch.Tensor, c: torch.Tensor, out: torch.Tensor
) -> None:
    b = _MODULE_ROWS[:, 47:95]
    for row in hl.tile(a.size(0)):
        out[row] = b[row, :].amax(-1)
        a[row, :] = c[row, :] + 1


@helion.kernel(backend="cute", static_shapes=True)
def _shift_an_argument_beside_a_copy(
    a: torch.Tensor, rest: torch.Tensor, c: torch.Tensor, out: torch.Tensor
) -> None:
    b = rest.as_strided((16, 47), (48, 1), 1)
    for row in hl.tile(a.size(0)):
        out[row] = c[row, :].amax(-1)
        a[row, :] = c[row, :] + 1
        rest[row, :47] = b[row, :]


@pytest.mark.parametrize(
    ("kernel", "options"),
    [
        # The first column of b is the last one of a.
        (
            _largest_of_a_view_past_its_argument,
            {
                "reduction_loops": [64],
                "cute_early_sweep_loads": True,
                "cute_reduction_reloads": ["register_prefetch"],
            },
        ),
        (
            _largest_of_a_tensor_of_the_module,
            {
                "reduction_loops": [64],
                "cute_early_sweep_loads": True,
                "cute_reduction_reloads": ["register_prefetch"],
            },
        ),
        # b is a view of an argument that is written and has a buffer of its own.
        (
            _shift_an_argument_beside_a_copy,
            {
                "reduction_loops": [8],
                "cute_reduction_reloads": ["register", "gmem"],
            },
        ),
    ],
    ids=["view", "module", "view_of_the_target"],
)
def test_a_write_that_may_meet_no_argument_ends_the_proof(
    kernel: helion.Kernel, options: dict[str, object]
) -> None:
    # b is no argument, so no pair of arguments tells that it meets a store. With a
    # and c proven apart, the row of c would be kept in registers across the stores.
    rows = _MODULE_ROWS
    shifted = kernel is _shift_an_argument_beside_a_copy
    rest = torch.empty(16, 48) if shifted else rows[:, 144:]

    def code(a: int, c: int) -> str:
        args = (rows[:, a : a + 48], rest, rows[:, c : c + 48], torch.empty(16))
        return _generate(kernel, args, block_sizes=[8], **options)

    # Views a and c that share an element have no proof at all.
    assert code(0, 95) == code(0, 1)


@helion.kernel(backend="cute", static_shapes=True)
def _copy_a_row_behind_a_pointer(
    a: torch.Tensor,
    pointers: torch.Tensor,
    c: torch.Tensor,
    d: torch.Tensor,
    out: torch.Tensor,
) -> None:
    for row in hl.tile(a.size(0)):
        b = hl.stacktensor_like(c, pointers[0].to(torch.uint64))
        out[row] = c[row, :].amax(-1)
        a[row, :] = c[row, :] + 1
        d[row, :] = b[row, :]


def test_a_load_through_a_device_pointer_ends_the_proof() -> None:
    # The rows behind the pointer may be those of a or d, which are stored lane by
    # lane while c and b are still loaded.
    rows = torch.empty(16, 192)
    a, c, d = rows[:, :48], rows[:, 48:96], rows[:, 96:144]
    args = (a, torch.empty(1, dtype=torch.int64), c, d, torch.empty(16))
    with pytest.raises(exc.BackendUnsupported, match="potentially aliasing write"):
        _generate(
            _copy_a_row_behind_a_pointer, args, block_sizes=[8], num_threads=[2, 4]
        )


@pytest.mark.parametrize("released", ["storage_facts", "unversioned_aot_owner"])
def test_an_export_that_asks_no_call_for_aliases_keeps_the_order(released: str) -> None:
    buf = torch.arange(1.0, 9.0)
    y = torch.ones(4, 16)
    with mock_cuda_unavailable():
        bound = cpu_bind(_read_sum_from_an_argument, (buf[:4], y, buf[4:]))
        if released == "unversioned_aot_owner":
            bound.config_spec.unversioned_aot_owner = True
            released_facts = contextlib.nullcontext()
        else:
            released_facts = bound.env.without_storage_facts()
        with released_facts:
            code = bound.to_code(helion.Config(block_sizes=[4], num_threads=[1, 1]))
    # Such an export runs this code for all views of these shapes and strides.
    expected = buf.clone()
    expected[1] = y[0].sum()
    expected[1:5] = expected[:4] + expected[1]
    execute_thread_program(code, (buf[:4], y, buf[1:5]))
    torch.testing.assert_close(buf, expected, rtol=0, atol=0, msg=code)


def test_wide_readback_keeps_a_working_config() -> None:
    # Past the unroll bound the original loop can still repeat the store
    # (KNOWN_GAPS.md, cute-enclosing-lane-loop-repeats-accesses). With zero
    # at the start of x the result is correct and must still compile. The two
    # views share an element, x[127], which reads the sum.
    buf = torch.arange(255.0)
    x, out = buf[:128], buf[127:]
    y = torch.ones(128, 16)
    expected = x + y[0].sum()
    expected[127] = 2 * y[0].sum()
    args = (x, y, out)
    code = _generate(
        _read_sum_from_an_argument, args, block_sizes=[128], num_threads=[1, 1]
    )
    result = execute_thread_program(code, args).result
    torch.testing.assert_close(result, expected, rtol=0, atol=0, msg=code)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("width", [1, 4], ids=["scalar", "two_packets"])
def test_enclosing_loop_loads_every_lane_before_overwriting_a_view(width: int) -> None:
    # The first store changes x[1]. Read every element of that tile before
    # the final update can change any of the other inputs.
    buf = _pair_sum_input((1, 8)).flatten().to(CUDA_DEVICE)
    y = _pair_sum_input((7, 13)).to(CUDA_DEVICE)
    expected = buf.clone()
    expected[1] = y[0].sum()
    expected[1:] = expected[:-1] + expected[1]
    code, _ = code_and_output(
        _read_sum_from_an_argument,
        (buf[:-1], y, buf[1:]),
        block_sizes=[8],
        num_threads=[1, 1],
        cute_vector_widths=[1, width],
    )
    torch.testing.assert_close(buf, expected, rtol=0, atol=0, msg=code)


@helion.kernel(backend="cute", static_shapes=True)
def _sum_between_tile_stores(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        s = y[tile.begin, :].sum(-1)
        out[tile] = x[tile] * 2
        out[tile.begin] = s
        out[tile] = x[tile] + 1
    return out


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_enclosing_loop_stores_a_sum_between_two_tile_updates() -> None:
    x = torch.arange(1.0, 12.0, device=CUDA_DEVICE)
    y = torch.ones(11, 16, device=CUDA_DEVICE)
    code, result = code_and_output(
        _sum_between_tile_stores,
        (x, y),
        block_sizes=[16],
        num_threads=[1, 1],
        cute_vector_widths=[1, 2],
    )
    torch.testing.assert_close(result, x + 1, rtol=0, atol=0, msg=code)


@helion.kernel(backend="cute", static_shapes=True)
def _scaled_sum_between_stores(
    x: torch.Tensor, y: torch.Tensor, z: torch.Tensor
) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        s = y[tile.begin, :].sum(-1)
        v = x[tile]
        t = s * 3
        out[tile] = v * 2
        out[tile.begin] = t
        out[tile] = z[tile] + 1
    return out


def test_middle_store_reads_a_value_defined_outside_the_first_sweep() -> None:
    args = (torch.arange(4.0), torch.ones(4, 16), torch.arange(5.0, 9.0))
    code = _generate(
        _scaled_sum_between_stores, args, block_sizes=[4], num_threads=[1, 1]
    )
    function = _kernel_function(code)
    assert len(_loops(function, "lane_0")) == 2, code
    assert not _escaping_names(function), code


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_middle_store_compiles_between_two_rolled_loops() -> None:
    x = torch.arange(4.0, device=CUDA_DEVICE)
    y = torch.ones(4, 16, device=CUDA_DEVICE)
    z = x + 10
    code, result = code_and_output(
        _scaled_sum_between_stores, (x, y, z), block_sizes=[4], num_threads=[1, 1]
    )
    torch.testing.assert_close(result, z + 1, rtol=0, atol=0, msg=code)


@helion.kernel(backend="cute", static_shapes=True)
def _increment_after_first_sum(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    for tile in hl.tile(x.size(0)):
        x[tile.begin] = y[tile.begin, :].sum(-1)
        x[tile] = x[tile] + 1
    return x


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    ("rows", "cols", "threads", "width", "layout"),
    [(8, 8, 1, 4, "blocked"), (11, 7, 2, 1, "strided"), (13, 16, 1, 4, "strided")],
)
def test_first_sum_and_increment_match_reference(
    rows: int, cols: int, threads: int, width: int, layout: str
) -> None:
    x = _pair_sum_input((1, rows)).flatten().to(CUDA_DEVICE)
    y = _pair_sum_input((rows, cols + 3)).to(CUDA_DEVICE)[:, :cols]
    expected = x.clone()
    expected[::8] = y[::8].sum(-1)
    code, result = code_and_output(
        _increment_after_first_sum,
        (x, y),
        block_sizes=[8],
        num_threads=[threads, 1],
        cute_vector_widths=[1, width],
        cute_lane_layouts=[layout, layout],
    )
    torch.testing.assert_close(result, expected + 1, rtol=0, atol=0, msg=code)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
class TestSliceLaneOrder:
    def test_rolled_products_share_indices_but_not_columns(self) -> None:
        @helion.kernel(backend="cute", static_shapes=False)
        def kernel(
            y: torch.Tensor, z: torch.Tensor, x: torch.Tensor, out: torch.Tensor
        ) -> torch.Tensor:
            total = torch.empty_like(x[:, 0])
            for t in hl.tile(x.size(0)):
                out[t, 0] = (y[t, :] * z[:, 1][None, :]).sum(-1)
                total[t] = x[t, :].amax(-1) + 1
                out[t, :] = (y[t, :][:, :, None] * z[None, :, :]).sum(1)
            return total

        y = _pair_sum_input((32, 32)).to(CUDA_DEVICE)
        z = _pair_sum_input((32, 8)).to(CUDA_DEVICE)
        x = _pair_sum_input((32, 11)).to(CUDA_DEVICE)[:, :8]
        out = torch.empty_like(x)
        total = _run(
            kernel,
            (y, z, x, out),
            block_sizes=[4],
            num_threads=[4, 8, 1],
            reduction_loops=[32],
            cute_vector_widths=[16, 1, 1],
            cute_lane_layouts=["strided", "blocked", "strided"],
        )
        torch.testing.assert_close(total, x.amax(-1) + 1, rtol=0, atol=0)
        torch.testing.assert_close(out, y @ z, rtol=0, atol=0)

    def test_tile_store_can_pass_an_unrelated_barrier(self) -> None:
        @helion.kernel(backend="cute", static_shapes=False)
        def kernel(
            out: torch.Tensor,
            second: torch.Tensor,
            total: torch.Tensor,
            x: torch.Tensor,
            w: torch.Tensor,
        ) -> torch.Tensor:
            for t in hl.tile(x.size(0)):
                out[t, 0] = (x[t, hl.arange(2)] + w[t][:, None]).sum(-1) + 1
                second[t, :] = out[t, :] + 1
                total[t.begin] = w[t.begin] + 2
                total[t] = second[t, :].sum(-1) + 1
            return total

        x = _pair_sum_input((32, 16)).to(CUDA_DEVICE)
        w = torch.arange(32.0, device=CUDA_DEVICE)
        out = x.clone()
        total = _run(
            kernel,
            (out, torch.empty_like(x), torch.empty_like(w), x, w),
            block_sizes=[4],
            num_threads=[1, 0, 1],
            cute_vector_widths=[4, 1, 1],
        )
        expected = x.clone()
        expected[:, 0] = (x[:, :2] + w[:, None]).sum(-1) + 1
        torch.testing.assert_close(total, (expected + 1).sum(-1) + 1, rtol=0, atol=0)

    def test_first_column_readback_between_row_updates(self) -> None:
        @helion.kernel(backend="cute", static_shapes=False)
        def kernel(
            out: torch.Tensor,
            second: torch.Tensor,
            x: torch.Tensor,
            y: torch.Tensor,
            w: torch.Tensor,
        ) -> torch.Tensor:
            for t in hl.tile(x.size(0)):
                s = (y[t, hl.arange(4, 6)] + w[t][:, None]).sum(-1)
                out[t, :] = x[t, :] + s[:, None]
                second[t, :] = out[t, :] * 3
                out[t, 0] = second[t, 0] + 1
                out[t, :] = x[t, :] + out[t, 0][:, None]
            return out

        x = _pair_sum_input((32, 16)).to(CUDA_DEVICE)
        y = _pair_sum_input((32, 8)).to(CUDA_DEVICE)
        w = torch.arange(32.0, device=CUDA_DEVICE)
        second = torch.empty_like(x)
        result = _run(
            kernel,
            (torch.empty_like(x), second, x, y, w),
            block_sizes=[4],
            num_threads=[4, 1, 1],
            cute_vector_widths=[8, 1, 8],
            cute_lane_layouts=["blocked", "blocked", "strided"],
        )
        expected = (x + (y[:, 4:6] + w[:, None]).sum(-1)[:, None]) * 3
        torch.testing.assert_close(second, expected, rtol=0, atol=0)
        torch.testing.assert_close(result, x + (expected[:, :1] + 1), rtol=0, atol=0)

    def test_column_stores_around_a_vectorized_row(self) -> None:
        @helion.kernel(backend="cute", static_shapes=True)
        def kernel(out: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
            for t in hl.tile(x.size(0)):
                out[t, 1] = out[t, 0]
                out[t, :] = x[t, :] + 1
                out[t.begin, 1] = 4
                out[t, 0] = (x[t, hl.arange(1, 3)] * 2).sum(-1) * 3
            return out

        x = _pair_sum_input((8, 16)).to(CUDA_DEVICE)
        out = _run(
            kernel,
            (torch.zeros_like(x), x),
            block_sizes=[4],
            num_threads=[2, 2, 1],
            cute_vector_widths=[4, 4, 2],
        )
        expected = x + 1
        expected[::4, 1] = 4
        expected[:, 0] = (x[:, 1:3] * 2).sum(-1) * 3
        torch.testing.assert_close(out, expected, rtol=0, atol=0)

    @pytest.mark.parametrize("hint", ["", "streaming"], ids=["plain", "hinted"])
    def test_tile_readback_between_two_visits_to_vectorized_rows(
        self, hint: str
    ) -> None:
        @helion.kernel(backend="cute", static_shapes=True)
        def kernel(
            out: torch.Tensor, second: torch.Tensor, x: torch.Tensor
        ) -> torch.Tensor:
            for t in hl.tile(x.size(0)):
                out[t, :] = out[t, :] + 1
                second[t, :] = out[t, :] + 1
                first = out[t.begin, 0]
                out[t, :] = x[t, :] + first
            return out

        x = _pair_sum_input((16, 16)).to(CUDA_DEVICE)
        out = torch.arange(256.0, device=CUDA_DEVICE).reshape(16, 16)
        second = torch.empty_like(x)
        expected = out + 1
        result = _run(
            kernel,
            (out, second, x),
            block_sizes=[8],
            num_threads=[2, 4],
            cute_vector_widths=[16, 4],
            load_eviction_policies=[hint] * 7,
        )
        torch.testing.assert_close(second, expected + 1, rtol=0, atol=0)
        first = expected[::8, :1].repeat_interleave(8, dim=0)
        torch.testing.assert_close(result, x + first, rtol=0, atol=0)

    def test_tile_readback_after_a_row_exchange(self) -> None:
        @helion.kernel(backend="cute", static_shapes=True)
        def kernel(
            out: torch.Tensor, second: torch.Tensor, x: torch.Tensor
        ) -> torch.Tensor:
            for t in hl.tile(x.size(0)):
                out[t, :] = out[t.index ^ 1, :] + 1
                second[t, :] = out[t, :] + 1
                first = out[t.begin, 0]
                out[t, :] = x[t, :] + first
            return out

        # On the first tile the last store restores every element. An
        # unchecked split made row 1 read row 0 before it was restored.
        # On the second tile even the original nest read overwritten rows.
        original = torch.arange(256.0, device=CUDA_DEVICE).reshape(16, 16)
        original[:8] = 0
        original[0, 0] = 1
        x = torch.zeros_like(original)
        x[:8] = original[:8] - 1
        second = torch.empty_like(original)
        result = _run(
            kernel,
            (original.clone(), second, x),
            block_sizes=[8],
            num_threads=[2, 4],
            cute_vector_widths=[16, 4],
        )
        exchange = original[torch.arange(16, device=CUDA_DEVICE) ^ 1]
        torch.testing.assert_close(second, exchange + 2, rtol=0, atol=0)
        first = (exchange[::8, :1] + 1).repeat_interleave(8, dim=0)
        torch.testing.assert_close(result, x + first, rtol=0, atol=0)

    def test_gathered_rows_are_loaded_before_a_store(self) -> None:
        """A packet of ``rows`` stands between the loop over the columns and the one over
        the vector of rows.  Both passes load it: the one that keeps ``out[rows[t], :]``
        for the whole tile, and the one that stores."""

        @helion.kernel(backend="cute", static_shapes=True)
        def kernel(out: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
            for t in hl.tile(out.size(0)):
                out[t, :] = out[rows[t], :] + 1
            return out

        out = torch.arange(128.0, device=CUDA_DEVICE).reshape(8, 16)
        rows = torch.arange(8, device=CUDA_DEVICE, dtype=torch.int32) ^ 1
        expected = out[rows] + 1
        for threads in ([1, 1], [1, 2], [2, 2]):
            result = _run(
                kernel,
                (out.clone(), rows),
                block_sizes=[4 * threads[0]],
                num_threads=threads,
                cute_vector_widths=[1, 4],
            )
            torch.testing.assert_close(result, expected, rtol=0, atol=0)


# Twelve cases.  Each kernel is placed another way (the update moved out
# alone; moved out ahead of a nested loop that reads it; the nested loop
# moved out with the update; the nested loop's own carry), and each config
# is another kind of lane loop to leave (serial lanes, lanes beside threads
# with a cross-thread reduction inside, the lanes of a packet).
@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    "kernel",
    [
        _tiles_counted_after_the_sums,
        _tiles_counted_ahead_of_the_sums,
        _row_sums_added_up,
        _row_sum_carried_by_the_outer_loop,
    ],
    ids=["after", "ahead", "from_the_sum", "inside"],
)
@pytest.mark.parametrize(
    ("shape", "config"),
    [
        # The default config: serial lanes on the row's thread.
        ((16, 16), {}),
        # Two lanes per thread, the nested reduction across threads.
        ((4, 250), {"block_sizes": [4, 8, 8], "num_threads": [1, 4, 4]}),
        # Four columns per packet.
        (
            (4, 250),
            {
                "block_sizes": [4, 128, 128],
                "num_threads": [1, 32, 32],
                "cute_vector_widths": [1, 4, 1],
            },
        ),
    ],
    ids=["default", "threads", "vector"],
)
def test_carried_update_beside_a_nested_reduction_matches_reference(
    kernel: object, shape: tuple[int, int], config: dict[str, object]
) -> None:
    x = torch.randint(-3, 4, shape, device=CUDA_DEVICE).float()
    bound = kernel.bind((x,))  # pyrefly: ignore [missing-attribute]
    chosen = bound.config_spec.default_config()
    chosen.config.update(config)
    actual = bound.compile_config(chosen)(x)
    expected = _counted_pair_sums(x, chosen.config["block_sizes"][1])
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize(
    ("kernel", "extra", "shape", "config", "reference"),
    [
        # The nested loop's two sums at the default config: serial lanes.
        (
            _row_sums_added_up_beside_pair_sums,
            (),
            (16, 16),
            {},
            lambda x: _counted_pair_sums(x, 16) * x.sum(-1, keepdim=True),
        ),
        # ... and with threads along both column tiles.
        (
            _row_sums_added_up_beside_pair_sums,
            (),
            (4, 40),
            {"block_sizes": [4, 8, 8], "num_threads": [1, 4, 4]},
            lambda x: _counted_pair_sums(x, 8) * x.sum(-1, keepdim=True),
        ),
        (
            _row_sums_added_up_beside_products,
            (),
            (4, 40),
            {"block_sizes": [4, 8], "num_threads": [1, 4]},
            lambda x: _counted_pair_sums(x, 8) * x.sum(-1, keepdim=True),
        ),
        # The branch in a vector lane loop.
        (
            _first_column_added_up_in_a_branch,
            (1,),
            (4, 250),
            {
                "block_sizes": [4, 128],
                "num_threads": [1, 32],
                "cute_vector_widths": [1, 4],
            },
            lambda x: _counted_first_column_products(x, 128),
        ),
        # The lane loop the lane split keeps whole.
        (
            _tiles_counted_beside_weighted_sums,
            (),
            (4, 16),
            _KEPT_LANE_LOOP_CONFIG,
            lambda x: _weighted_triple_sums(x, 8),
        ),
    ],
    ids=[
        "nested_reduction_default",
        "nested_reduction_threads",
        "nested_grid_loop",
        "branch_vector",
        "kept_lane_loop",
    ],
)
def test_per_tile_update_that_stays_in_or_beside_the_lane_loop_matches_reference(
    kernel: object,
    extra: tuple[int, ...],
    shape: tuple[int, int],
    config: dict[str, object],
    reference: Callable[[torch.Tensor], torch.Tensor],
) -> None:
    x = _pair_sum_input(shape).to(CUDA_DEVICE)
    bound = kernel.bind((x, *extra))  # pyrefly: ignore [missing-attribute]
    chosen = bound.config_spec.default_config()
    chosen.config.update(config)
    actual = bound.compile_config(chosen)(x, *extra)
    torch.testing.assert_close(actual, reference(x), rtol=0, atol=0)


# --- A body holding the comparison of an ``hl.rand`` draw -------------------
#
# ``hl.rand(...) > p`` stays a placeholder call until the scope of ``p`` is
# known; a body holding one used to keep its lane nest unchecked.


@helion.kernel(
    backend="cute",
    static_shapes=True,
    autotune_effort="none",
    cute_rng_stream="word0",
)
def _tiles_counted_beside_a_dropout_mask(
    x: torch.Tensor, seeds: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """``out[r, c] = x[r, c] * k`` in the ``k``-th column tile where the mask
    keeps the element, 0 elsewhere; ``cnt[r]`` the number of column tiles."""
    m, n = x.size()
    out = torch.empty_like(x)
    cnt = torch.empty([m], dtype=torch.float32, device=x.device)
    for tile_m in hl.tile(m):
        run = hl.zeros([tile_m], dtype=torch.float32)
        for tile_n in hl.tile(n):
            keep = hl.rand([tile_m, tile_n], seed=seeds[0]) > 0.1
            run = run + 1.0
            out[tile_m, tile_n] = (
                keep.to(torch.float32) * x[tile_m, tile_n] * run[:, None]
            )
        cnt[tile_m] = run
    return out, cnt


@helion.kernel(
    backend="cute",
    static_shapes=True,
    autotune_effort="none",
    cute_rng_stream="word0",
)
def _tiles_counted_beside_a_dropout_mask_in_a_branch(
    x: torch.Tensor, seeds: torch.Tensor, flag: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """``_tiles_counted_beside_a_dropout_mask`` under a host-scalar branch."""
    m, n = x.size()
    out = torch.zeros_like(x)
    cnt = torch.empty([m], dtype=torch.float32, device=x.device)
    for tile_m in hl.tile(m):
        run = hl.zeros([tile_m], dtype=torch.float32)
        for tile_n in hl.tile(n):
            if flag > 0:
                keep = hl.rand([tile_m, tile_n], seed=seeds[0]) > 0.1
                run = run + 1.0
                out[tile_m, tile_n] = (
                    keep.to(torch.float32) * x[tile_m, tile_n] * run[:, None]
                )
        cnt[tile_m] = run
    return out, cnt


_DROPOUT_SEEDS = torch.tensor([123456789, 987654321], dtype=torch.int64)
_DROPOUT_CONFIGS = [
    {"block_sizes": [4, 128], "num_threads": [4, 32]},
    {"block_sizes": [4, 64], "num_threads": [4, 8], "cute_vector_widths": [1, 4]},
]


@pytest.mark.parametrize("config", _DROPOUT_CONFIGS, ids=["lanes", "vector_lanes"])
def test_carried_update_beside_a_dropout_mask_leaves_the_lane_loop(
    config: dict[str, object],
) -> None:
    code, _ = _nested_reduction_code(
        _tiles_counted_beside_a_dropout_mask,
        (torch.empty(8, 250), _DROPOUT_SEEDS),
        **config,
    )
    # The kernel, not the cutoff helper the comparison's lowering defines.
    (function,) = [
        node
        for node in ast.parse(code).body
        if isinstance(node, ast.FunctionDef)
        and [ast.unparse(decorator) for decorator in node.decorator_list]
        == ["cute.kernel"]
    ]
    _defined_before_use(function)
    (lane_loop,) = _loops(function, "lane_1")
    # The draw and its comparison are per element; the counter is per tile.
    assert "_helion_uniform_span" in ast.unparse(lane_loop), code
    assert not _assignments(lane_loop, "run"), code
    (tile_loop,) = _loops(function, "tile_offset_1")
    assert len(_assignments(tile_loop, "run")) == 1, code


@helion.kernel(
    backend="cute",
    static_shapes=True,
    autotune_effort="none",
    cute_rng_stream="word0",
)
def _first_element_added_beside_a_dropout_mask(
    x: torch.Tensor, seeds: torch.Tensor
) -> torch.Tensor:
    """Adds the first element of each tile to the tile's elements in place;
    ``out`` is the result where the mask keeps the element, 0 elsewhere."""
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        keep = hl.rand([tile], seed=seeds[0]) > 0.1
        first = x[tile.begin]
        x[tile] = x[tile] + first
        out[tile] = keep.to(torch.float32) * x[tile]
    return out


def test_tile_uniform_load_beside_a_dropout_mask_leaves_a_root_lane_loop() -> None:
    # A root body, with one thread walking the eight elements of the tile.
    # The comparison of the draw is a placeholder until its pass runs; the
    # body is checked all the same, and the load of the tile's first
    # element, which the per-element stores overwrite, stands ahead of the
    # lane loop.  Left in the loop it read, from the second lane on, what
    # the first lane had stored.
    code, _ = _nested_reduction_code(
        _first_element_added_beside_a_dropout_mask,
        (torch.empty(256), _DROPOUT_SEEDS),
        block_sizes=[8],
        num_threads=[1],
    )
    (function,) = [
        node
        for node in ast.parse(code).body
        if isinstance(node, ast.FunctionDef)
        and [ast.unparse(decorator) for decorator in node.decorator_list]
        == ["cute.kernel"]
    ]
    _defined_before_use(function)
    (lane_loop,) = _loops(function, "lane_0")
    assert "_helion_uniform_span" in ast.unparse(lane_loop), code
    assert len(_assignments(function, "first")) == 1, code
    assert not _assignments(lane_loop, "first"), code


@pytest.mark.cuda
@skipIfNotCUDA()
@pytest.mark.parametrize(
    ("kernel", "extra"),
    [
        (_tiles_counted_beside_a_dropout_mask, ()),
        (_tiles_counted_beside_a_dropout_mask_in_a_branch, (1,)),
    ],
    ids=["plain", "branch"],
)
@pytest.mark.parametrize("config", _DROPOUT_CONFIGS, ids=["lanes", "vector_lanes"])
def test_carried_update_beside_a_dropout_mask_counts_the_tiles(
    kernel: object, extra: tuple[int, ...], config: dict[str, object]
) -> None:
    generator = torch.Generator().manual_seed(0)
    x = (torch.rand(8, 250, generator=generator) + 0.5).to(CUDA_DEVICE)
    arguments = (x, _DROPOUT_SEEDS.to(CUDA_DEVICE), *extra)
    bound = kernel.bind(arguments)  # pyrefly: ignore [missing-attribute]
    chosen = bound.config_spec.default_config()
    chosen.config.update(config)
    out, cnt = bound.compile_config(chosen)(*arguments)
    block = cast("list[int]", config["block_sizes"])[1]
    tile = (torch.arange(250, device=CUDA_DEVICE) // block + 1).float()
    kept = out == x * tile
    assert bool((kept | (out == 0)).all())
    assert 0.85 < float(kept.float().mean()) < 0.95
    torch.testing.assert_close(cnt, torch.full_like(cnt, float(tile[-1])))


@pytest.mark.cuda
@skipIfNotCUDA()
@pytest.mark.parametrize("kernel", _REVERSE_KERNELS)
def test_columns_reversed_in_place(kernel: helion.Kernel) -> None:
    x = torch.arange(4096.0 * 264, device=CUDA_DEVICE).view(4096, 264)
    expected = torch.cat([x[:, :256].flip(1), x[:, 256:]], 1)
    offsets = -1 - 2 * torch.arange(256, device=CUDA_DEVICE, dtype=torch.int32)
    bound = kernel.bind((x, offsets))
    bound.compile_config(helion.Config.from_dict(_REVERSE_CONFIG))(x, offsets)
    assert torch.equal(x, expected)


@pytest.mark.parametrize("waits", [False, True])
def test_the_lanes_of_a_slice_get_no_new_barrier_in_a_kernel_that_can_hang(
    waits: bool,
) -> None:
    """``x[t, 0] = 1; x[t, 0] = 2; x[t, :] = x[t, 0][:, None]`` for a vector of rows ``t``.

    The slice's lane loop goes inside the rows (``place_register_tile_accesses``), where
    the threads need a barrier between the load and the store of the row.  The one of
    another thread can also come behind this thread's two, ahead of the load, so there is
    another barrier.  A kernel that could hang with it does without (``waits``).
    """
    pointer = (
        "x.iterator + cutlass.Int32(row) * cutlass.Int32(x.layout.stride[0]) + "
        "cutlass.Int32({}) * cutlass.Int32(x.layout.stride[1])"
    )
    first, cell = pointer.format("0"), pointer.format("column")
    (loop,) = ast.parse(
        f"""
for column_lane in cutlass.range_constexpr(8):
    column = cutlass.Int32(cute.arch.thread_idx()[0]) + cutlass.Int32(column_lane) * 4
    for row_lane in cutlass.range_constexpr(1):
        base = first_row + cutlass.Int32(row_lane) * 8
        for vector_lane in cutlass.range_constexpr(8):
            row = base + cutlass.Int32(vector_lane)
            ({first}).store(cutlass.Float32(1))
            ({first}).store(cutlass.Float32(2))
            value = ({first}).load()
            ({cell}).store(cutlass.Float32(value))
"""
    ).body
    assert isinstance(loop, ast.For)
    rows = loop.body[1]
    assert isinstance(rows, ast.For)
    setattr(loop, HELION_LANE_LOOP_VAR_ATTR, "column_lane")
    setattr(rows, HELION_LANE_LOOP_VAR_ATTR, "row_lane")
    setattr(rows.body[1], HELION_VEC_LANE_OF_ATTR, "row_lane")
    (placed,) = place_register_tile_accesses(
        [loop], ["column_lane"], {}, [], {0: 4}, waits=waits
    )
    assert isinstance(placed, ast.For)
    assert isinstance(placed.target, ast.Name)
    assert placed.target.id == "row_lane"
    assert sum(map(is_barrier, ast.walk(placed))) == 2 - waits, ast.unparse(placed)


@pytest.mark.parametrize("tensor", ["rows", "view"])
def test_a_packet_that_the_nest_changes_is_not_loaded_again(tensor: str) -> None:
    """``x[t, :] = x[packet[t], :]``, with ``packet`` loaded from ``rows`` or from column 0
    of the stored tensor.  All rows have to be loaded before the first store, and both
    passes load the packet: the second one would read stored values from ``view``, whose
    canonical name is another one (``renames``)."""
    pointer = (
        "{0}.iterator + cutlass.Int32({1}) * cutlass.Int32({0}.layout.stride[0]) + "
        "cutlass.Int32({2}) * cutlass.Int32({0}.layout.stride[1])"
    )
    packet = pointer.format(tensor, "base", "0")
    (loop,) = ast.parse(
        f"""
for column_lane in cutlass.range_constexpr(8):
    column = cutlass.Int32(column_lane)
    for row_lane in cutlass.range_constexpr(1):
        base = first_row + cutlass.Int32(row_lane) * 4
        packet = cute.arch.load({packet}, ir.VectorType.get([4], cutlass.Int32.mlir_type))
        for vector_lane in cutlass.range_constexpr(4):
            row = base + cutlass.Int32(vector_lane)
            source = cutlass.Int32(packet[vector_lane])
            value = ({pointer.format("view", "source", "column")}).load()
            ({pointer.format("view", "row", "column")}).store(cutlass.Int32(value))
"""
    ).body
    assert isinstance(loop, ast.For)
    rows = loop.body[1]
    assert isinstance(rows, ast.For)
    setattr(loop, HELION_LANE_LOOP_VAR_ATTR, "column_lane")
    setattr(rows, HELION_LANE_LOOP_VAR_ATTR, "row_lane")
    setattr(rows.body[-1], HELION_VEC_LANE_OF_ATTR, "row_lane")
    placed = place_register_tile_accesses(
        [loop],
        ["column_lane"],
        {"view": "x"},
        [frozenset({"rows", "view"})],
        {0: 1},
        waits=False,
    )
    # The list of the tile's values, their loads, a barrier, the stores.
    assert len(placed) == (4 if tensor == "rows" else 1), ast.unparse(placed[0])


def _a_front_and_the_row(x: torch.Tensor, y: torch.Tensor, out: torch.Tensor) -> None:
    for row in hl.tile(x.size(0)):
        out[row, 0:4] = x[row, 0:1] + 1
        out[row, :] = y[row, :]


def _the_row_and_a_front(x: torch.Tensor, y: torch.Tensor, out: torch.Tensor) -> None:
    for row in hl.tile(x.size(0)):
        out[row, :] = y[row, :]
        out[row, 0:4] = x[row, 0:1] + 1


def _two_fronts(x: torch.Tensor, y: torch.Tensor, out: torch.Tensor) -> None:
    for row in hl.tile(x.size(0)):
        out[row, 0:4] = x[row, 0:1] + 1
        out[row, 1:4] = x[row, 1:2] + 2


def _a_front_from_its_row(x: torch.Tensor, y: torch.Tensor, out: torch.Tensor) -> None:
    for row in hl.tile(x.size(0)):
        out[row, :4] = out[row, 1:2]
        y[row, :7] = out[row, 2:3]


def _two_names_of_one_tensor(
    x: torch.Tensor, y: torch.Tensor, out: torch.Tensor, alias: torch.Tensor
) -> None:
    for row in hl.tile(x.size(0)):
        value = x[row, :]
        y[row, :] = value
        alias[row.begin, 0] = 42.0
        out[row, :] = value + 1


def _two_shapes_of_one_tensor(a: torch.Tensor) -> None:
    b = a.view(8, 4)  # b[2, :2] is a[1, :2]
    for row in hl.tile(4):
        a[row.begin + 1, 0] = 0.0
        a[row.begin + 1, 1] = 0.0
        a[row, :2] = b[row, :2] + 1
        a[row.begin + 1, 0] = 0.0
        a[row.begin + 1, 1] = 0.0


def _rows_trade_places(x: torch.Tensor, y: torch.Tensor) -> None:
    for row in hl.tile(x.size(0)):
        x[row, :] = y[row, :] + x[row.index ^ 1, :]


def _two_other_rows(x: torch.Tensor, y: torch.Tensor) -> None:
    for row in hl.tile(x.size(0)):
        x[row, :] = x[row.index ^ 1, :] - x[row.index ^ 2, :] * y[row, :]


def _a_product_before_the_second_load(x: torch.Tensor, y: torch.Tensor) -> None:
    for row in hl.tile(x.size(0)):
        product = x[row.index ^ 1, :] * 2
        x[row, :] = product - x[row.index ^ 2, :] + y[row, :]


def _rows_apart(x: torch.Tensor, y: torch.Tensor) -> None:
    for row in hl.tile(x.size(0) // 2):
        x[row, :] = (x[row, :] + 1) * x[row.index + y.size(1) // 2, :]


# Threads for the first slice and for the second one.  With (1, 1) both have a lane loop, and
# the nest needs the placement.  With (1, 2) it needs a barrier too, and with (1, 8) that
# alone.  With (2, 8) there are threads along both slices.  The kernels store a part ahead of
# the row, behind it, two parts that overlap, and a part that is loaded again.
@pytest.mark.parametrize("threads", [(1, 1), (1, 2), (1, 8), (2, 8)])
@pytest.mark.parametrize(
    "kernel",
    [_a_front_and_the_row, _the_row_and_a_front, _two_fronts, _a_front_from_its_row],
)
def test_a_register_tile_without_a_reduction_keeps_its_stores_in_order(
    kernel: Callable[..., None], threads: tuple[int, int]
) -> None:
    """A thread holds one vector of four rows, inside of the lanes of ``out[row, 0:4]``.

    No pass rewrites that nest, so it needs its barrier where it is built::

        for synthetic_lane_1 in cutlass.range_constexpr(4):
            for vec_lane_0 in cutlass.range_constexpr(4):
                (out.iterator + ...).store(v_1)  # out[row, 0:4] = x[row, 0:1] + 1
                cute.arch.sync_threads()  # was missing
                (out.iterator + ...).store(load_1)  # out[row, :] = y[row, :]

    In ``_two_fronts`` the first store leaves the loop over the second slice, whose lane it
    does not read.  The last kernel has no order that ``wrap_body`` finds.  Its nest stays
    as it was, and its values are right.
    """
    x = torch.arange(32.0).view(4, 8)
    _run_register_tile(kernel, (x, x + 100, x - 50), [1, *threads], [1, 1, 4])


@pytest.mark.parametrize(
    "kernel", [_two_names_of_one_tensor, _two_shapes_of_one_tensor]
)
def test_a_register_tile_keeps_the_order_of_two_names_of_one_tensor(
    kernel: Callable[..., None],
) -> None:
    """The stores to single elements read no lane of the slice.  Out of its loop, which
    the names and subscripts alone would allow, they would trade places with the access
    of the same element by the other name."""
    x = torch.arange(32.0).view(4, 8)
    y = x + 100
    args = (x, y, x - 50, y.view_as(y))
    if kernel is _two_shapes_of_one_tensor:
        args = (torch.zeros(4, 8),)
    _run_register_tile(kernel, args, [1, 1], [1, 4])


@pytest.mark.parametrize("threads", [1, 2])
@pytest.mark.parametrize(
    "kernel",
    [
        _rows_trade_places,
        _two_other_rows,
        _a_product_before_the_second_load,
        _rows_apart,
    ],
)
def test_a_register_tile_loads_all_rows_before_it_stores_one(
    kernel: Callable[..., None], threads: int
) -> None:
    """No loop repeats an access here, but a lane stores a row that a later one loads::

        tile_values_0 = [None] * 32
        for synthetic_lane_1 in cutlass.range_constexpr(8):
            for vec_lane_0 in cutlass.range_constexpr(4):
                tile_values_0[...] = (x.iterator + ...).load()  # x[row ^ 1, :]
        cute.arch.sync_threads()
        for synthetic_lane_1 in cutlass.range_constexpr(8):
            for vec_lane_0 in cutlass.range_constexpr(4):
                (x.iterator + ...).store(...)  # x[row, :]

    In one loop the second row of each pair would load the first one's new value.  A
    product of one of two such loads has to stay behind it, in the second loop."""
    x = torch.arange(64.0).view(8, 8) % 13
    if kernel is not _rows_apart:
        x = x[:4]
    _run_register_tile(kernel, (x, x * 3 + 1), [1, threads], [1, 4])


def _top_1_ahead_of_a_shifted_row(
    x: torch.Tensor, y: torch.Tensor, out: torch.Tensor
) -> None:
    for row in hl.tile(x.size(0)):
        value, _ = torch.topk(x[row, :], 1, dim=-1)
        out[row, :8] = value
        out[row, 1:] = y[row, :]


def test_a_register_tile_keeps_a_top_1_behind_a_shifted_row_in_one_column() -> None:
    """If each lane stored the top-1, one lane would store it over what the lane ahead of
    it has stored from ``y``.  The passes over the lanes refuse that order, but the nest of
    a register tile stays as it was then."""
    x = torch.randperm(64, generator=torch.Generator().manual_seed(0)).view(4, 16)
    args = (x.float(), x[:, :8] + 100.0, torch.zeros(4, 9))
    _run_register_tile(_top_1_ahead_of_a_shifted_row, args, [1, 16, 1], [1, 1, 4])


def _run_register_tile(
    kernel: Callable[..., None],
    args: tuple[torch.Tensor, ...],
    num_threads: list[int],
    vector_widths: list[int],
) -> None:
    """Compare a tile of four rows in one vector with eager mode, in the CPU thread model."""
    expected = copy.deepcopy(args)  # keeps two names of one tensor together
    helion.kernel(kernel, ref_mode=helion.RefMode.EAGER)(*expected)
    with cpu_render_target():
        bound = cpu_bind(
            helion.kernel(kernel, backend="cute", static_shapes=True), args
        )
        config = bound.config_spec.default_config()
        config.config.update(
            block_sizes=[4], num_threads=num_threads, cute_vector_widths=vector_widths
        )
        code = bound.to_code(config)
    execute_thread_program(code, args)
    for value, reference in zip(args, expected, strict=True):
        assert torch.equal(value, reference), code
