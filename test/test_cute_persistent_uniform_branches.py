"""A branch on a tile coordinate around lane reductions, at persistent pid types.

``for lt, st, rbt in hl.tile([rows, 2, nr], block_size=[rows, 1, brb])``
followed by ``if st.begin == 0: ... else: ...`` picks one of two sources per
program and reduces a row of it in each branch.  At ``pid_type="flat"`` the
guard reads the block's index, which the lane passes prove the same on every
thread of the block, and each branch gets its own reduction lane loop.  The
persistent pid types compute the tile coordinates from the target of the grid
loop (``virtual_pid``), whose bounds the preamble computes (``total_pids``,
``start_pid``, ``end_pid``, the end clamped in a branch): the lane passes
proved neither uniform, the guard stayed inside the lane loop of the
reduction, and the kernel was refused: "a statement that cannot move between
passes: if eq" from the register-tile lowering of a trace-time lane loop, in
the retry without register tiles too, and "thread uniformity cannot be
proven" for rolled lanes.  The lane passes now prove
the preamble's scalars and the target of a loop every thread steps through
alike uniform (``lane_loops/owner_guards.py``), so the branch leads the
persistent body as it leads the flat one.  The same proof lets the hardware
reduction of a reshape that merges two tile axes inside a device loop finish
in the persistent grid loop, which it refused as well ("reduction marker is
nested in a different lane owner").

The proof stays sound: the AST tests hold that a loop over per-thread values
or over anything but a ``range``, a thread's own value that reads no
thread coordinate (an atomic's old value, an element of a register
fragment), a lane loop, a loop that threads may leave early, a name that a
later iteration or lane rebinds, a guard whose slice reads a name before it
rebinds it and a preamble value that is not a block-uniform scalar prove
nothing, and that a guard is lifted out of its lane loop only when what it
reads is closed: values the lift sees through, and storage that nothing left
in the lane loop may write under any name; a load through the persistent
branch vectorizer's marker writes nothing, so the state-slot guard of a
branch that loads through it leads that branch at flat, as on the parent,
and inside the persistent grid loop.  The kernels render on CPU; the
``cuda`` tests run them against eager PyTorch at every pid type (bit for bit,
and the state-slot rows exactly where the guard stores zero and within bf16
rounding elsewhere), on inputs that take each CTA of the persistent grid
through several iterations of its grid loop.
"""

from __future__ import annotations

import ast
import functools
import logging
import math
from typing import Any
from unittest.mock import patch

import pytest
import torch

import helion
from helion import exc
from helion._compiler.ast_extension import statement_from_string
from helion._compiler.cute import nested_lane_reductions
from helion._compiler.cute.lane_loops import root_passes
from helion._compiler.cute.lane_loops.markers import _create_lane_loop
from helion._compiler.cute.lane_loops.markers import _find_lane_reduce_call
from helion._compiler.cute.lane_loops.markers import _lane_reduce_marker_expr
from helion._compiler.cute.lane_loops.owner_guards import _scalar_uniform_names
from helion._compiler.cute.lane_loops.owner_guards import _uniform_loop_target
from helion._compiler.cute.lane_loops.owner_guards import _uniform_names_within
from helion._compiler.cute.lane_loops.owner_guards import _update_proven_uniform_names
from helion._compiler.cute.lane_loops.split import _lift_lane_invariant_if
from helion._compiler.cute.lane_loops.split import sink_lane_loops_into_uniform_branches
from helion._compiler.cute.lane_loops.split import split_lane_loop_reductions
from helion._compiler.cute.nested_lane_reductions import (
    normalize_nested_lane_reductions,
)
from helion._compiler.cute.nested_lane_reductions import resolve_pruned_lane_owners
from helion._compiler.cute.register_tile_admission import RegisterTileUnsupported
from helion._testing import DEVICE
from helion._testing import skipIfNotCUDA
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import forbid_native_compile
from helion._testing.cute_codegen import mock_cuda_unavailable
import helion.language as hl

pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["cute"])]

NR, ROWS, N = 64, 8, 32
# The cuda tests take this many row blocks, at least 2048 programs: a CTA of
# the persistent grid then runs its grid loop several times on any GPU of up
# to a few hundred SMs, across the loop's back edge.
CUDA_NR = 2048
PERSISTENT = ("persistent_blocked", "persistent_interleaved")
RETRY_LOG = "regenerating with the rolled reduction lane"


def source_branch_rows(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    nr, rows, _n = a.size()
    # One program covers the rows of its row block, under dynamic shapes too.
    rows = hl.specialize(rows)
    out = torch.empty([2, nr, rows], dtype=torch.float32, device=a.device)
    brb = hl.register_block_size(1, 8)
    for lt, st, rbt in hl.tile([rows, 2, nr], block_size=[rows, 1, brb]):
        if st.begin == 0:
            out[st, rbt, lt] = a[rbt, lt, :].float().abs().amax(-1)[None, :, :]
        else:
            out[st, rbt, lt] = b[rbt, lt, :].float().amin(-1)[None, :, :]
    return out


def _kernel(static_shapes: bool) -> helion.Kernel:
    return helion.kernel(
        source_branch_rows,
        backend="cute",
        static_shapes=static_shapes,
        autotune_effort="none",
    )


_static_kernel = _kernel(True)
_dynamic_kernel = _kernel(False)

# The block size of the tile's row-block axis, the threads of that axis and
# of the reduced row, and the vector width of the row.  "vector_row": a
# program takes one row block, two threads each reduce a 16-wide register
# vector of the row (a trace-time lane loop, which the register-tile
# lowering refused around the branch); "vector_row_lane_loop": two row
# blocks, one after the other in a lane loop; "rolled_row_lane_loop": two
# row blocks in a lane loop, eight threads walking each row in four rolled
# lanes.
CONFIGS: dict[str, dict[str, Any]] = {
    "vector_row": {"brb": 1, "threads": (0, 2), "vector": 16},
    "vector_row_lane_loop": {"brb": 2, "threads": (1, 2), "vector": 16},
    "rolled_row_lane_loop": {"brb": 2, "threads": (1, 8), "vector": 1},
}


def _arguments(
    device: torch.device | str = "cpu", nr: int = NR
) -> tuple[torch.Tensor, ...]:
    generator = torch.Generator().manual_seed(0)
    return tuple(
        torch.randn((nr, ROWS, N), generator=generator).to(device) for _ in range(2)
    )


def _config(bound: Any, name: str, pid_type: str) -> helion.Config:
    knobs = CONFIGS[name]
    spec = bound.config_spec
    (reduction,) = [b.block_id for b in bound.env.block_sizes if b.reduction]
    (rows,) = spec.block_sizes.valid_block_ids()
    threads = dict(zip((rows, reduction), knobs["threads"], strict=True))
    return spec.normalized_config(
        helion.Config(
            block_sizes=[knobs["brb"]],
            num_threads=[threads.get(b, 0) for b in spec.num_threads.valid_block_ids()],
            cute_vector_widths=[
                knobs["vector"] if b == reduction else 1
                for b in spec.cute_vector_widths.valid_block_ids()
            ],
            pid_type=pid_type,
        )
    )


@functools.cache
def _bind(static_shapes: bool) -> Any:
    kernel = _static_kernel if static_shapes else _dynamic_kernel
    with mock_cuda_unavailable(), forbid_native_compile():
        return cpu_bind(kernel, _arguments())


def _render_once(name: str, pid_type: str, static_shapes: bool = True) -> str:
    bound = _bind(static_shapes)
    with mock_cuda_unavailable(), forbid_native_compile():
        return bound.to_code(_config(bound, name, pid_type))


# Each configuration renders once per module.
_render = functools.cache(_render_once)


def _kernel_body(code: str) -> list[ast.stmt]:
    (kernel,) = [
        node
        for node in ast.parse(code).body
        if isinstance(node, ast.FunctionDef) and node.name.startswith("_helion_")
    ]
    return kernel.body


def _is_lane_loop(node: ast.AST) -> bool:
    """A synthetic lane loop, rendered (``synthetic_lane_3``, ``lane_0``) or
    built by a test (``lane``)."""
    return (
        isinstance(node, ast.For)
        and isinstance(node.target, ast.Name)
        and (node.target.id == "lane" or "lane_" in node.target.id)
    )


def _source_branch(statements: list[ast.stmt]) -> ast.If:
    """The ``if eq:`` among ``statements``, which must not sit in a loop."""
    (branch,) = [
        stmt
        for stmt in statements
        if isinstance(stmt, ast.If) and ast.unparse(stmt.test) == "eq"
    ]
    return branch


def _grid_loop(code: str) -> ast.For:
    """The persistent grid loop, the kernel's one top-level ``for``."""
    (loop,) = [stmt for stmt in _kernel_body(code) if isinstance(stmt, ast.For)]
    return loop


def _assert_branch_leads_lane_loops(branch: ast.If, code: str) -> None:
    """Each side of ``branch`` holds its own lane loops and the warp combine
    of its reduction (the maximum of ``a``, the minimum of ``b``)."""
    for side, combine in (
        (branch.body, "_cute_nan_max"),
        (branch.orelse, "_cute_nan_min"),
    ):
        text = "\n".join(ast.unparse(stmt) for stmt in side)
        assert any(_is_lane_loop(node) for stmt in side for node in ast.walk(stmt)), (
            code
        )
        assert "cute.arch.warp_reduction" in text and combine in text, code
        assert "_helion_lane_reduce" not in text, code


@pytest.mark.parametrize("name", list(CONFIGS))
@pytest.mark.parametrize("pid_type", PERSISTENT)
def test_the_source_branch_leads_the_persistent_body(
    name: str, pid_type: str, caplog: pytest.LogCaptureFixture
) -> None:
    caplog.set_level(logging.DEBUG, logger="helion._compiler.cute.kernel_generators")
    code = _render_once(name, pid_type)
    loop = _grid_loop(code)
    # The guard reads the grid loop's target through the tile coordinate.
    assert ast.unparse(loop.target) == "virtual_pid", code
    body_text = "\n".join(ast.unparse(stmt) for stmt in loop.body)
    assert "eq = tile_offset_2 == 0" in body_text, code
    branch = _source_branch(loop.body)
    _assert_branch_leads_lane_loops(branch, code)
    # No lane loop of the grid body holds the branch, and its two sides are
    # the flat kernel's, lane loops and owner guards included.
    flat = _source_branch(_kernel_body(_render(name, "flat")))
    assert ast.unparse(branch) == ast.unparse(flat), code
    # The first attempt renders it, as at flat: no regeneration.
    assert RETRY_LOG not in caplog.text


@pytest.mark.parametrize("name", list(CONFIGS))
def test_the_flat_kernel_keeps_its_source_branch(name: str) -> None:
    body = _kernel_body(_render(name, "flat"))
    assert not any(isinstance(stmt, ast.For) for stmt in body)
    _assert_branch_leads_lane_loops(_source_branch(body), _render(name, "flat"))


@pytest.mark.parametrize("pid_type", PERSISTENT)
def test_dynamic_shapes_prove_the_wide_grid_bounds(pid_type: str) -> None:
    # Dynamic shapes count programs in 64 bits: the blocked bounds take
    # ``min`` instead of the clamp, and the grid loop may count iterations
    # from which a statement of its body rebuilds ``virtual_pid``.
    code = _render("rolled_row_lane_loop", pid_type, False)
    loop = _grid_loop(code)
    branch = _source_branch(loop.body)
    _assert_branch_leads_lane_loops(branch, code)
    flat = _source_branch(_kernel_body(_render("rolled_row_lane_loop", "flat", False)))
    assert ast.unparse(branch) == ast.unparse(flat), code


def test_the_retry_without_register_tiles_also_moves_the_branch(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # A lane split that the register-tile lowering refuses is generated again
    # without register tiles (``CuteRegeneration``), as the trace-time lane
    # loops of these kernels were before the guard moved.  That render proves
    # the branch uniform the same way.
    caplog.set_level(logging.DEBUG, logger="helion._compiler.cute.kernel_generators")
    split = root_passes.split_lane_loop_reductions
    refused: list[bool] = []

    def refuse_once(*args: object, **kwargs: object) -> object:
        if not refused:
            refused.append(True)
            raise RegisterTileUnsupported("refused once by the test")
        return split(*args, **kwargs)

    with patch.object(root_passes, "split_lane_loop_reductions", refuse_once):
        code = _render_once("vector_row_lane_loop", "persistent_interleaved")
    assert refused
    assert RETRY_LOG in caplog.text
    loop = _grid_loop(code)
    assert ast.unparse(loop.target) == "virtual_pid", code
    _assert_branch_leads_lane_loops(_source_branch(loop.body), code)


def test_the_barrier_proof_still_starts_from_the_arguments() -> None:
    # The preamble's scalars prove a guard uniform; the proof that every
    # thread reaches a barrier between the passes of a lane split does not
    # follow the persistent grid loops (``_every_thread_scope``) and keeps
    # starting from the kernel's arguments.
    split = root_passes.split_lane_loop_reductions
    seen: list[dict[str, Any]] = []

    def record(body: list[ast.AST], **kwargs: Any) -> list[ast.AST]:
        seen.append(kwargs)
        return split(body, **kwargs)

    with patch.object(root_passes, "split_lane_loop_reductions", record):
        _render_once("rolled_row_lane_loop", "persistent_blocked")
    (kwargs,) = seen
    assert {"total_pids", "start_pid", "end_pid"} <= kwargs["uniform_names"]
    assert not {"total_pids", "start_pid", "end_pid"} & kwargs["every_thread_names"]
    assert {"a", "b", "out"} <= kwargs["every_thread_names"]


# --- The proof, on hand-written bodies -------------------------------------

_GRID = "for virtual_pid in range({iterator}):\n    pass"
_INTERLEAVED = (
    "cutlass.Int32(cutlass.Int32(cute.arch.block_idx()[0])), "
    "cutlass.Int32(total_pids), cutlass.Int32(min(_NUM_SM, 4))"
)
_BLOCKED_PREAMBLE = """\
total_pids = 4
block_size = (total_pids + _NUM_SM - 1) // _NUM_SM
start_pid = cutlass.Int32(cute.arch.block_idx()[0]) * block_size
end_pid = start_pid + block_size
if end_pid > total_pids:
    end_pid = total_pids
"""
_ARGUMENTS = {"x", "out", "_NUM_SM", "cutlass", "cute", "min", "range"}


def _loop(source: str) -> ast.For:
    (loop,) = ast.parse(source).body
    assert isinstance(loop, ast.For)
    return loop


def test_the_preamble_proves_the_grid_bounds() -> None:
    names = _scalar_uniform_names(ast.parse(_BLOCKED_PREAMBLE).body, _ARGUMENTS, {})
    assert {"total_pids", "block_size", "start_pid", "end_pid"} <= names
    loop = _loop(
        _GRID.format(iterator="cutlass.Int32(start_pid), cutlass.Int32(end_pid)")
    )
    assert _uniform_loop_target(loop, names) == "virtual_pid"
    loop = _loop(_GRID.format(iterator=_INTERLEAVED))
    assert _uniform_loop_target(loop, names) == "virtual_pid"
    assert "virtual_pid" in _uniform_names_within(loop, "body", names, {})
    assert "virtual_pid" not in _uniform_names_within(loop, "orelse", names, {})
    # Both sides of a branch on a uniform test bind it to uniform scalars.
    branch = "if _NUM_SM > 3:\n    e = 4\nelse:\n    e = _NUM_SM"
    assert "e" in _scalar_uniform_names(ast.parse(branch).body, _ARGUMENTS, {})


@pytest.mark.parametrize(
    ("statements", "unproven"),
    [
        # A clamp under a per-thread test differs between the threads.
        (
            (
                "end_pid = 4\n"
                "if cutlass.Int32(cute.arch.thread_idx()[0]) > 3:\n"
                "    end_pid = 0"
            ),
            "end_pid",
        ),
        # Thread, lane and warp coordinates.
        ("start = cutlass.Int32(cute.arch.thread_idx()[0]) * 2", "start"),
        ("start = cutlass.Int32(cute.arch.lane_idx())", "start"),
        ("start = cutlass.Int32(cute.arch.warp_idx())", "start"),
        # A register allocation, a load and an unknown call.
        ("cache = cute.make_rmem_tensor(16, cutlass.Float32)", "cache"),
        ("first = x[0]", "first"),
        ("total = opaque(4)", "total"),
        # Proven, then rebound per thread under another spelling.
        (
            "total = 4\ntotal_1 = cutlass.Int32(cute.arch.thread_idx()[0])",
            "total",
        ),
        # A branch on a uniform test whose else, or whose body, binds the
        # name per thread: every thread takes the same side, but on that
        # side the value differs between the threads.
        (
            (
                "total_pids = 4\n"
                "if total_pids > 3:\n"
                "    e = 4\n"
                "else:\n"
                "    e = cutlass.Int32(cute.arch.thread_idx()[0])"
            ),
            "e",
        ),
        (
            (
                "total_pids = 4\n"
                "if total_pids > 3:\n"
                "    e = cutlass.Int32(cute.arch.thread_idx()[0])\n"
                "else:\n"
                "    e = 4"
            ),
            "e",
        ),
    ],
)
def test_the_preamble_proves_only_block_uniform_scalars(
    statements: str, unproven: str
) -> None:
    names = _scalar_uniform_names(
        ast.parse(statements).body, _ARGUMENTS, {"total_1": "total"}
    )
    assert unproven not in names


@pytest.mark.parametrize(
    "source",
    [
        # Per-thread, per-lane and per-warp ranges.
        "for i in range(cutlass.Int32(cute.arch.thread_idx()[0]), 64, 32):\n    pass",
        "for i in range(cute.arch.lane_idx(), 64, 32):\n    pass",
        "for i in range(cutlass.Int32(cute.arch.warp_idx()), 8):\n    pass",
        # Bounds not proven uniform.
        "for i in range(start, 8):\n    pass",
        # An iterator outside the scalar calls, or with options.
        "for i in cutlass.range(0, 8, unroll=2):\n    pass",
        "for i in opaque(8):\n    pass",
        # Any iterator but a call of ``range``, even one that reads only
        # uniform names: a container's elements need not be what its handle
        # is, the same on every thread.  A bare name, an attribute, and a
        # call of another function (one the scalar proof accepts).
        "for i in x:\n    pass",
        "for i in x.shape:\n    pass",
        "for i in min(_NUM_SM, 8):\n    pass",
        # A target that is not one name, even over a uniform range.
        "for i, j in range(8):\n    pass",
        # Threads that take a ``continue`` or a ``break`` of the loop itself
        # fall out of step with the rest of the block.
        "for i in range(8):\n    if x[i] > 0:\n        continue",
        "for i in range(8):\n    while x[i] > 0:\n        pass\n    else:\n        break",
    ],
)
def test_a_loop_target_that_may_vary_is_not_proven(source: str) -> None:
    loop = _loop(source)
    assert _uniform_loop_target(loop, _ARGUMENTS) is None
    assert not {"i", "j"} & _uniform_names_within(loop, "body", _ARGUMENTS, {})


def test_a_loop_over_a_uniform_handle_proves_no_element() -> None:
    # A shared tensor's handle reads only globals, so the assignment rule
    # takes it for uniform, but its elements need not be alike: a loop over
    # the handle proves none of them.
    uniform = set(_ARGUMENTS)
    allocation, loop = ast.parse(
        "smem = cute.make_tensor(cute.arch.alloc_smem(cutlass.Float32, 16), (16,))\n"
        "for v in smem:\n    pass"
    ).body
    _update_proven_uniform_names(allocation, uniform, {})
    assert "smem" in uniform
    assert isinstance(loop, ast.For)
    assert _uniform_loop_target(loop, uniform) is None
    assert "v" not in _uniform_names_within(loop, "body", uniform, {})


# Code generation's atomic helpers, called by bare name.  The passes do not
# take a helper's name for uniform; the test does, to see that the call
# itself is refused.
_ATOMIC_HELPER_NAMES = {
    "_cute_atomic_warp_fetch_add_int32",
    "_cute_atomic_max_float32",
    "_cute_atom_add_acq_rel_gpu_u32",
}


@pytest.mark.parametrize(
    "source",
    [
        # Each thread's own old value, a warp's election, and a register
        # tensor's handle, none of which reads a thread coordinate.
        "value = cute.arch.atomic_add(x.iterator, cutlass.Int32(1))",
        "value = cutlass.Int32(cute.arch.atomic_max(x.iterator, cutlass.Int32(1)))",
        "value = _cute_atomic_warp_fetch_add_int32(x.iterator, cutlass.Int32(1))",
        "value = _cute_atomic_max_float32(x.iterator, cutlass.Float32(1))",
        "value = _cute_atom_add_acq_rel_gpu_u32(x.iterator, cutlass.Uint32(1))",
        "value = cute.arch.elect_one()",
        "value = cute.make_rmem_tensor(4, cutlass.Int32)",
        "value = cute.make_fragment_like(x)",
    ],
)
def test_the_assignment_rule_proves_no_thread_private_value(source: str) -> None:
    uniform = {*_ARGUMENTS, *_ATOMIC_HELPER_NAMES}
    _update_proven_uniform_names(ast.parse(source).body[0], uniform, {})
    assert "value" not in uniform


def test_a_register_tensor_element_is_not_proven() -> None:
    uniform = set(_ARGUMENTS)
    for statement in ast.parse(
        "frag = cute.make_rmem_tensor(4, cutlass.Int32)\nvalue = frag[0]"
    ).body:
        _update_proven_uniform_names(statement, uniform, {})
    assert not {"frag", "value"} & uniform


def test_a_value_read_back_from_a_leader_broadcast_is_not_proven() -> None:
    # Code generation issues an atomic whose old value is used from one
    # leader thread and broadcasts the value through shared memory.  The
    # leader's store writes the buffer under a branch on the thread index,
    # which leaves the buffer, and so the value read back, unproven: a guard
    # on it stays where it is, as on the parent.
    uniform = set(_ARGUMENTS)
    statements = ast.parse(
        "buf = cute.make_tensor(cute.arch.alloc_smem(cutlass.Int32, 1), (1,))\n"
        "if cute.arch.thread_idx()[0] == 0:\n"
        "    buf[cutlass.Int32(0)] = cutlass.Int32(1)\n"
        "cute.arch.sync_threads()\n"
        "value = buf[cutlass.Int32(0)]"
    ).body
    _update_proven_uniform_names(statements[0], uniform, {})
    assert "buf" in uniform
    for statement in statements[1:]:
        _update_proven_uniform_names(statement, uniform, {})
    assert not {"buf", "value"} & uniform


def test_a_nested_loop_break_keeps_the_target() -> None:
    loop = _loop("for i in range(8):\n    for k in range(4):\n        break")
    assert _uniform_loop_target(loop, _ARGUMENTS) == "i"


def test_a_lane_loop_target_is_not_proven() -> None:
    loop = _create_lane_loop("lane", 4, [ast.Pass()])
    assert _uniform_loop_target(loop, _ARGUMENTS) is None
    loop = _create_lane_loop("lane", 4, [ast.Pass()], constexpr=True)
    assert _uniform_loop_target(loop, _ARGUMENTS) is None


def test_names_a_loop_rebinds_are_not_proven_at_its_top() -> None:
    # ``flag`` is uniform ahead of the loop, but a later iteration reads what
    # the iteration before bound per thread; ``flag_1`` is another spelling
    # of it.  The target is bound afresh by every iteration, so its own
    # rebinding in the body does not matter at the top.
    uniform = {*_ARGUMENTS, "flag", "other"}
    for loop in (
        _loop(
            "for i in range(8):\n"
            "    y = flag\n"
            "    flag_1 = cutlass.Int32(cute.arch.thread_idx()[0]) > i\n"
            "    i = cutlass.Int32(cute.arch.thread_idx()[0])"
        ),
        ast.parse(
            "while x[0] > 0:\n    flag_1 = cutlass.Int32(cute.arch.thread_idx()[0])"
        ).body[0],
    ):
        names = _uniform_names_within(loop, "body", uniform, {"flag_1": "flag"})
        assert "flag" not in names
        assert "other" in names
        assert ("i" in names) is isinstance(loop, ast.For)
        assert "flag" not in _uniform_names_within(
            loop, "orelse", uniform, {"flag_1": "flag"}
        )


def test_the_target_is_not_proven_behind_its_loop() -> None:
    # ``i`` was uniform ahead of a loop over per-thread values that rebinds it.
    # A generated loop target may carry no Store context.
    uniform = {*_ARGUMENTS, "i"}
    loop = _loop(
        "for i in range(cutlass.Int32(cute.arch.thread_idx()[0]), 64, 32):\n    pass"
    )
    loop.target = ast.Name(id="i", ctx=ast.Load())
    _update_proven_uniform_names(loop, uniform, {})
    assert "i" not in uniform


def _persistent_body(iterator: str, guard: str = "eq") -> list[ast.AST]:
    """A grid loop around a lane loop whose last statement is a guard over
    two reductions, as the lane passes receive a persistent kernel."""
    lane_body = ast.parse(
        "value = cutlass.Float32(lane)\n"
        f"if {guard}:\n"
        "    total = _helion_lane_reduce(value, 'sum', cutlass.Float32(0), "
        "threads_in_group=32)\n"
        "else:\n"
        "    total = _helion_lane_reduce(value, 'max', cutlass.Float32(0), "
        "threads_in_group=32)"
    ).body
    loop = _loop(f"for virtual_pid in range({iterator}):\n    pass")
    loop.body = [
        *ast.parse("tile = virtual_pid % 2\neq = tile == 0").body,
        _create_lane_loop("lane", 4, lane_body),
    ]
    return [loop]


def test_the_sink_moves_a_grid_loop_guard_ahead_of_the_lane_loop() -> None:
    body = sink_lane_loops_into_uniform_branches(
        _persistent_body(_INTERLEAVED),
        uniform_names={*_ARGUMENTS, "total_pids"},
        rename_groups={},
    )
    (loop,) = body
    assert isinstance(loop, ast.For)
    branch = loop.body[-1]
    assert isinstance(branch, ast.If)
    assert ast.unparse(branch.test) == "eq"
    assert all(_is_lane_loop(side[0]) for side in (branch.body, branch.orelse))


def test_the_split_lifts_a_grid_loop_guard_itself() -> None:
    # The lane split proves the guard on its own when it meets it inside the
    # lane loop (``_split_one_lane_loop`` lifts it), and splits each branch.
    body = split_lane_loop_reductions(
        _persistent_body(_INTERLEAVED), uniform_names={*_ARGUMENTS, "total_pids"}
    )
    (loop,) = body
    assert isinstance(loop, ast.For)
    branch = loop.body[-1]
    assert isinstance(branch, ast.If)
    assert ast.unparse(branch.test) == "eq"
    text = ast.unparse(branch)
    assert "_helion_lane_reduce" not in text
    assert "warp_reduction" in text


def test_a_physical_reduction_in_a_grid_loop_finishes_at_its_site() -> None:
    # A reshape's hardware-only reduction finishes where every thread of the
    # block reaches it: inside a grid loop whose bounds are proven.
    for uniform, finished in ((_ARGUMENTS, False), ({*_ARGUMENTS, "total_pids"}, True)):
        marker = _lane_reduce_marker_expr(
            "value",
            "sum",
            "cutlass.Float32(0)",
            32,
            group_pre=1,
            group_span=8,
            group_lane_expr="lane_index",
            owner_lane="synthetic",
        )
        (statement,) = ast.parse(f"reduced = cutlass.Float32({marker})").body
        loop = _loop(_GRID.format(iterator=_INTERLEAVED))
        loop.body = [statement]
        resolve_pruned_lane_owners(
            [loop],
            {},
            physical_fallbacks={"synthetic": (1, 8, "lane_index")},
            uniform_names=set(uniform),
        )
        assert (_find_lane_reduce_call(statement) is None) is finished


def _normalized_uniform_sets(body: list[ast.AST], uniform: set[str]) -> list[set[str]]:
    """The names the nested-reduction normalization proves at each lane loop."""
    seen: list[set[str]] = []

    def record(
        loop: ast.For, lane: str, parent: object, uniform: set[str], *rest: object
    ) -> list[ast.AST]:
        seen.append(set(uniform))
        return [loop]

    with patch.object(nested_lane_reductions, "_normalize_one", record):
        normalize_nested_lane_reductions(
            body,
            uniform_names=uniform,
            proven_disjoint_tensor_pairs=set(),
            proven_tensor_stride_values={},
            rename_groups={},
        )
    return seen


def test_the_nested_reduction_normalization_sees_the_grid_loop_target() -> None:
    (uniform,) = _normalized_uniform_sets(
        _persistent_body(_INTERLEAVED), {*_ARGUMENTS, "total_pids"}
    )
    assert {"virtual_pid", "tile", "eq"} <= uniform


@pytest.mark.parametrize(
    ("iterator", "guard", "uniform"),
    [
        # Bounds that are not proven: the grid loop of a kernel whose preamble
        # the passes did not see.
        (_INTERLEAVED, "eq", _ARGUMENTS),
        # A loop over per-thread values.
        ("cutlass.Int32(cute.arch.thread_idx()[0]), 64, 32", "eq", _ARGUMENTS),
        # A guard on a lane value, and on a thread value.
        (_INTERLEAVED, "value > 0", {*_ARGUMENTS, "total_pids"}),
        (
            _INTERLEAVED,
            "cutlass.Int32(cute.arch.thread_idx()[0]) == 0",
            {*_ARGUMENTS, "total_pids"},
        ),
    ],
)
def test_a_guard_that_may_vary_stays_in_the_lane_loop(
    iterator: str, guard: str, uniform: set[str]
) -> None:
    body = sink_lane_loops_into_uniform_branches(
        _persistent_body(iterator, guard), uniform_names=uniform, rename_groups={}
    )
    (loop,) = body
    assert isinstance(loop, ast.For)
    assert _is_lane_loop(loop.body[-1])
    with pytest.raises(exc.BackendUnsupported, match="thread uniformity"):
        split_lane_loop_reductions(body, uniform_names=uniform)


def _as_for(node: ast.AST) -> ast.For:
    assert isinstance(node, ast.For)
    return node


# Values that read no thread coordinate and still differ between the
# threads: an atomic's old value, and an element of a register fragment.
_THREAD_PRIVATE_VALUES = [
    "start = cute.arch.atomic_add(x.iterator, cutlass.Int32(1))",
    "frag = cute.make_rmem_tensor(4, cutlass.Int32)\nstart = frag[0]",
]


@pytest.mark.parametrize("setup", _THREAD_PRIVATE_VALUES)
@pytest.mark.parametrize(
    ("iterator", "guard"),
    [
        # The grid loop's bounds read the value.
        ("start, 32", "eq"),
        # The guard reads it beside the grid loop's target, which the
        # preamble's bounds prove.
        (_INTERLEAVED, "start == virtual_pid"),
    ],
)
def test_a_guard_on_a_thread_private_value_stays_in_the_lane_loop(
    setup: str, iterator: str, guard: str
) -> None:
    def body() -> list[ast.AST]:
        return [*ast.parse(setup).body, *_persistent_body(iterator, guard)]

    uniform = {*_ARGUMENTS, "total_pids"}
    *statements, loop = body()
    loose = set(uniform)
    for statement in statements:
        _update_proven_uniform_names(statement, loose, {})
    assert "start" not in loose
    assert "start" not in _scalar_uniform_names(statements, uniform, {})
    sunk = sink_lane_loops_into_uniform_branches(
        body(), uniform_names=uniform, rename_groups={}
    )
    assert _is_lane_loop(_as_for(sunk[-1]).body[-1])
    with pytest.raises(exc.BackendUnsupported, match="thread uniformity"):
        split_lane_loop_reductions(body(), uniform_names=uniform)
    (normalized,) = _normalized_uniform_sets(body(), uniform)
    assert "start" not in normalized
    assert ("virtual_pid" in normalized) is (iterator == _INTERLEAVED)


def test_a_bound_only_the_assignment_rule_proves_proves_no_target() -> None:
    # The assignment rule trusts every call but a thread's own values, a
    # load among them; the range proof trusts only the scalar rule's calls
    # (casts, min, max and the block's index), so a loop over a loaded
    # bound proves no target and the guard on it stays in the lane loop.
    def body() -> list[ast.AST]:
        return [
            *ast.parse("start = (x.iterator + cutlass.Int32(0)).load()").body,
            *_persistent_body("start, 32"),
        ]

    uniform = {*_ARGUMENTS, "total_pids"}
    *statements, loop = body()
    loose = set(uniform)
    for statement in statements:
        _update_proven_uniform_names(statement, loose, {})
    assert "start" in loose
    assert "start" not in _scalar_uniform_names(statements, uniform, {})
    assert "virtual_pid" not in _uniform_names_within(
        loop, "body", loose, {}, scalar_names=uniform
    )
    sunk = sink_lane_loops_into_uniform_branches(
        body(), uniform_names=uniform, rename_groups={}
    )
    assert _is_lane_loop(_as_for(sunk[-1]).body[-1])
    with pytest.raises(exc.BackendUnsupported, match="thread uniformity"):
        split_lane_loop_reductions(body(), uniform_names=uniform)
    (normalized,) = _normalized_uniform_sets(body(), uniform)
    assert not {"virtual_pid", "tile", "eq"} & normalized


def test_a_loop_over_a_block_uniform_scalar_proves_its_target() -> None:
    # Each pass proves ``start`` by the scalar rule in the body ahead of the
    # grid loop, and so the loop's target.
    def body() -> list[ast.AST]:
        return [
            *ast.parse("start = cutlass.Int32(cute.arch.block_idx()[0]) * 2").body,
            *_persistent_body("start, 32"),
        ]

    uniform = {*_ARGUMENTS, "total_pids"}
    sunk = sink_lane_loops_into_uniform_branches(
        body(), uniform_names=uniform, rename_groups={}
    )
    branch = _as_for(sunk[-1]).body[-1]
    assert isinstance(branch, ast.If)
    assert ast.unparse(branch.test) == "eq"
    split = split_lane_loop_reductions(body(), uniform_names=uniform)
    branch = _as_for(split[-1]).body[-1]
    assert isinstance(branch, ast.If)
    assert ast.unparse(branch.test) == "eq"
    assert "warp_reduction" in ast.unparse(branch)
    (normalized,) = _normalized_uniform_sets(body(), uniform)
    assert {"virtual_pid", "tile", "eq"} <= normalized


def test_a_guard_on_a_value_the_lane_loop_rebinds_is_not_lifted() -> None:
    # ``flag`` is uniform ahead of the lane loop, but each lane reads the
    # value the lane before it bound in the branch.
    lane_body = ast.parse(
        "value = cutlass.Float32(lane)\n"
        "if flag:\n"
        "    total = _helion_lane_reduce(value, 'sum', cutlass.Float32(0), "
        "threads_in_group=32)\n"
        "    flag = total > 0"
    ).body
    loop = _create_lane_loop("lane", 4, lane_body)
    assert _lift_lane_invariant_if(loop, "lane", {*_ARGUMENTS, "flag"}) is None


def _guarded_lane_loop(
    slice_source: str, guard: str, branch_source: str = "", *, generated: bool = False
) -> ast.For:
    """A lane loop whose guard over a reduction reads ``slice_source``; the
    branch ends in ``branch_source``.  ``generated`` builds the statements
    as code generation does (``statement_from_string``), whose nodes,
    operators included, are ``ExtendedAST`` subclasses."""
    branch = "".join(f"    {line}\n" for line in branch_source.splitlines())
    body = ast.parse(
        f"value = cutlass.Float32(lane)\n{slice_source}\nif {guard}:\n"
        "    total = _helion_lane_reduce(value, 'sum', cutlass.Float32(0), "
        f"threads_in_group=32)\n{branch}"
    ).body
    if generated:
        body = [statement_from_string(ast.unparse(stmt)) for stmt in body]
    return _create_lane_loop("lane", 4, body)


@pytest.mark.parametrize(
    ("slice_source", "guard", "uniform"),
    [
        # ``count`` is uniform ahead of the lane loop, but the guard's slice
        # reads it before it rebinds it: each lane adds to what the lane
        # before it bound, and run once the slice would add once.
        ("count = count + 1", "count > 2", {*_ARGUMENTS, "count"}),
        # ``flag`` holds each thread's own value ahead of the lane loop; the
        # slice adds a uniform name to it.
        ("flag = flag + _NUM_SM", "flag == 0", set(_ARGUMENTS)),
    ],
)
def test_a_guard_on_a_value_its_slice_reads_before_binding_is_not_lifted(
    slice_source: str, guard: str, uniform: set[str]
) -> None:
    loop = _guarded_lane_loop(slice_source, guard)
    assert _lift_lane_invariant_if(loop, "lane", uniform) is None


def test_a_slice_that_binds_a_name_before_reading_it_is_lifted() -> None:
    loop = _guarded_lane_loop("c = _NUM_SM + 1\nc = c * 2", "c > 2")
    lifted = _lift_lane_invariant_if(loop, "lane", set(_ARGUMENTS))
    assert lifted is not None
    *condition, branch = lifted
    assert [ast.unparse(stmt) for stmt in condition] == [
        "c = _NUM_SM + 1",
        "c = c * 2",
    ]
    assert isinstance(branch, ast.If)
    assert ast.unparse(branch.test) == "c > 2"
    assert _is_lane_loop(branch.body[0])


@pytest.mark.parametrize(
    ("guard", "uniform"),
    [
        (
            "cute.arch.atomic_add(x.iterator, cutlass.Int32(1)) == _NUM_SM",
            set(_ARGUMENTS),
        ),
        (
            "_cute_atomic_warp_fetch_add_int32(x.iterator, cutlass.Int32(1)) > 0",
            {*_ARGUMENTS, *_ATOMIC_HELPER_NAMES},
        ),
        ("cute.make_rmem_tensor(4, cutlass.Int32)[0] > 0", set(_ARGUMENTS)),
    ],
)
def test_a_guard_whose_test_calls_a_thread_private_value_is_not_lifted(
    guard: str, uniform: set[str]
) -> None:
    # Lifted, the call in the test would run once instead of once per lane,
    # and its outcome could differ between the threads.
    assert (
        _lift_lane_invariant_if(_guarded_lane_loop("", guard), "lane", uniform) is None
    )


_SHARED_BUFFER = "buf = cute.make_tensor(cute.arch.alloc_smem(cutlass.Int32, 1), (1,))"


@pytest.mark.parametrize(
    ("slice_source", "guard", "branch_source"),
    [
        # A register tensor allocated by the slice holds each thread's own
        # elements.
        ("buf = cute.make_rmem_tensor(4, cutlass.Int32)", "buf[0] == virtual_pid", ""),
        # An allocation is no value the lift sees through, filled in place
        # by a statement left in the lane loop or not.
        (_SHARED_BUFFER, "buf[0] == virtual_pid", ""),
        (f"{_SHARED_BUFFER}\nbuf.fill(1)", "buf[0] == virtual_pid", ""),
        # A store: run once, it would add once.
        ("buf[0] = buf[0] + 1", "buf[0] == virtual_pid", ""),
        # A store beside the guard's value: run once, ahead of the lane
        # loop, it would no longer follow the store ahead of it, and the
        # branch would read that store's value.
        ("obj.n = 5\nc, obj.n = _NUM_SM, 7", "c > 2", "seen = obj.n"),
    ],
)
def test_a_slice_that_allocates_or_stores_is_not_lifted(
    slice_source: str, guard: str, branch_source: str
) -> None:
    loop = _guarded_lane_loop(slice_source, guard, branch_source)
    uniform = {*_ARGUMENTS, "buf", "obj", "virtual_pid"}
    assert _lift_lane_invariant_if(loop, "lane", uniform) is None


@pytest.mark.parametrize(
    "guard",
    [
        # An attribute other than a value of the handle (a pointer, a
        # layout), a slice of a buffer, a call of an unknown function and a
        # load at an address that reaches no name (a pointer cast to an
        # integer) are more than the lift sees through, whatever the lane
        # loop writes.
        "obj.count == virtual_pid",
        "buf[0:1] == virtual_pid",
        "_cute_peek(buf) == virtual_pid",
        "(cutlass.Int64(ptr) + 4).load() == virtual_pid",
        # The sum of two pointers is no address.
        "(buf.iterator + view.iterator).load() == virtual_pid",
    ],
)
def test_a_guard_the_lift_does_not_see_through_is_not_lifted(guard: str) -> None:
    loop = _guarded_lane_loop("", guard)
    uniform = {*_ARGUMENTS, "buf", "view", "obj", "ptr", "_cute_peek", "virtual_pid"}
    assert _lift_lane_invariant_if(loop, "lane", uniform) is None


# The guard reads a buffer bound ahead of the lane loop (``buf``, proven
# uniform there): through a subscript of its name, a load, a subscript of
# its pointer (a load at the address, plain or offset, the offset written
# with ``+`` or ``operator.add``) or ``operator.getitem``.  A statement
# left in the lane loop may change it: lifted, the guard would read the
# buffer before that statement ran.  Statements ahead of the guard, then in
# its branch.
_BUFFER_GUARDS = {
    "subscript": "buf[0] == virtual_pid",
    "load": "(buf.iterator + cutlass.Int32(0)).load() == virtual_pid",
    "pointer_subscript": "buf.iterator[0] == virtual_pid",
    "offset_pointer_subscript": "(buf.iterator + cutlass.Int32(1))[0] == virtual_pid",
    "operator_add_subscript": "operator.add(buf.iterator, 1)[0] == virtual_pid",
    "getitem": "operator.getitem(buf, 0) == virtual_pid",
}
_LANE_WRITES = {
    # A leader fills it and a barrier orders the fill before every thread's
    # read.
    "leader_fill": (
        "if cute.arch.thread_idx()[0] == 0:\n    buf.fill(1)\ncute.arch.sync_threads()",
        "",
    ),
    "fill": ("buf.fill(1)", ""),
    "copy": ("cute.copy(atom, x, buf)", ""),
    "autovec_copy": ("cute.autovec_copy(x, buf)", ""),
    "store_helper": ("_cute_store_u64_vec(buf.iterator, values)", ""),
    "subscript_store": ("buf[0] = 1", ""),
    "pointer_subscript_store": ("buf.iterator[0] = cutlass.Int32(1)", ""),
    "pointer_store": ("(buf.iterator + cutlass.Int32(1)).store(value)", ""),
    # A store through a pointer to it bound ahead of the lane loop.
    "pointer_name_store": ("(ptr + cutlass.Int32(1)).store(value)", ""),
    "attribute_store": ("buf.data = 1", ""),
    # Another name for the same storage.
    "view_fill": ("view.fill(1)", ""),
    "view_store": ("(view.iterator + cutlass.Int32(0)).store(value)", ""),
    "view_subscript_store": ("view[0] = 1", ""),
    # Another thread's write ahead of the lane loop, ordered before the
    # first lane's read: a barrier, and the one of a shared-memory
    # reduction ahead of the guard.
    "barrier": ("cute.arch.sync_threads()", ""),
    "reduce_ahead": ("partial = _cute_grouped_reduce_shared_two_stage(value)", ""),
    # Each lane after the first reads what the lane before it wrote.
    "branch_store": ("", "buf[0] = cutlass.Int32(total)"),
    "branch_pointer_store": ("", "buf.iterator[0] = cutlass.Int32(total)"),
    "branch_atomic": ("", "cute.arch.atomic_add(buf.iterator, cutlass.Int32(1))"),
    "branch_fill": ("", "buf.fill(1)"),
}


# Each writer, against each form through which a guard reads storage: the
# roots of a subscript of a name, of a load's address and of a subscript of a
# pointer are found apart, and a writer that names its storage is compared
# with them while one that does not refuses on its own.
@pytest.mark.parametrize(
    "guard", list(_BUFFER_GUARDS.values()), ids=list(_BUFFER_GUARDS)
)
@pytest.mark.parametrize(
    ("lane_source", "branch_source"),
    list(_LANE_WRITES.values()),
    ids=list(_LANE_WRITES),
)
def test_a_guard_on_storage_the_lane_loop_may_change_is_not_lifted(
    guard: str, lane_source: str, branch_source: str
) -> None:
    loop = _guarded_lane_loop(lane_source, guard, branch_source)
    uniform = {*_ARGUMENTS, "buf", "view", "ptr", "atom", "values", "virtual_pid"}
    uniform.add("operator")
    assert _lift_lane_invariant_if(loop, "lane", uniform) is None


@pytest.mark.parametrize(
    "guard", list(_BUFFER_GUARDS.values()), ids=list(_BUFFER_GUARDS)
)
def test_a_guard_on_storage_nothing_in_the_lane_loop_writes_is_lifted(
    guard: str,
) -> None:
    loop = _guarded_lane_loop("", guard, "seen = (buf.iterator).load() + total")
    uniform = {*_ARGUMENTS, "buf", "operator", "virtual_pid"}
    assert _lift_lane_invariant_if(loop, "lane", uniform) is not None


# The state-slot guard of a packed recurrence: a flag loaded from one tensor
# argument, the reductions' results stored into another.
_FLAG = "flag = (x.iterator + cutlass.Int32(0)).load()"
_OUT_STORE = "(out.iterator + cutlass.Int32(lane)).store(total)"
_APART = {frozenset({"x", "out"})}


@pytest.mark.parametrize(
    ("lane_source", "branch_source", "pairs", "lifted"),
    [
        (_FLAG, _OUT_STORE, set(), False),
        (_FLAG, _OUT_STORE, _APART, True),
        # An atomic orders before the read what another CTA wrote ahead of
        # it, into ``x`` as well.
        (
            f"cute.arch.atomic_add(out.iterator, cutlass.Int32(1))\n{_FLAG}",
            "",
            _APART,
            False,
        ),
        # The flag read through a pointer bound ahead of the lane loop, at an
        # offset loaded from ``x``: the pointer may point into ``out``.
        ("flag = (ptr + x.iterator.load()).load()", _OUT_STORE, _APART, False),
        # Offsets that are names: beside ``x.iterator`` or ``out.iterator`` a
        # name is an offset, while either name of ``ptr + offset`` may be the
        # pointer.
        (
            "flag = (x.iterator + offset).load()",
            "(out.iterator + i).store(total)",
            _APART,
            True,
        ),
        ("flag = (ptr + offset).load()", _OUT_STORE, _APART, False),
        # Loops of stores into ``out``, in the branch and ahead of the guard:
        # a loop is no write.
        (
            _FLAG,
            "for j in range(2):\n    (out.iterator + j).store(total)",
            _APART,
            True,
        ),
        (
            (
                f"{_FLAG}\nfor j in cutlass.range_constexpr(2):\n"
                "    (out.iterator + cutlass.Int32(j)).store(value)"
            ),
            "",
            _APART,
            True,
        ),
    ],
)
def test_a_lane_loop_write_needs_its_tensor_proven_apart_from_the_guard(
    lane_source: str, branch_source: str, pairs: set[frozenset[str]], lifted: bool
) -> None:
    loop = _guarded_lane_loop(lane_source, "flag == 0", branch_source)
    result = _lift_lane_invariant_if(
        loop, "lane", {*_ARGUMENTS, "ptr", "offset"}, proven_disjoint_tensor_pairs=pairs
    )
    assert (result is not None) is lifted


# Addresses whose base the offsets could hide, on parsed and on generated
# trees (whose operators are subclasses of ``ast.Add`` and ``ast.Sub``): with
# the flag's tensor proven apart from ``out``, the guard is lifted over the
# branch's store into ``out`` exactly when the flag's address is rooted at
# ``x`` alone.
_ADDRESSES = [
    ("flag = (x.iterator + cutlass.Int32(0)).load()", True),
    # A name subtracted from a pointer is an offset, and so is a conditional
    # beside a pointer, plain or cast.
    ("flag = (x.iterator - offset).load()", True),
    ("flag = (x.iterator + (offset if _NUM_SM > 0 else 0)).load()", True),
    ("flag = (x.iterator + cutlass.Int32(offset if _NUM_SM > 0 else 0)).load()", True),
    # A difference of pointers, or a pointer cast to an integer, in an
    # offset may carry the address to ``out``.
    ("flag = (q + (ptr - x.iterator)).load()", False),
    ("flag = (x.iterator + (ptr - out.iterator)).load()", False),
    ("flag = (x.iterator + (out.iterator - x.iterator)).load()", False),
    (
        (
            "flag = (x.iterator + (cutlass.Int64(out.iterator)"
            " - cutlass.Int64(x.iterator))).load()"
        ),
        False,
    ),
    # A conditional that may hold the base, between a pointer and a value
    # that names none.
    ("flag = ((out.iterator,)[0] if _NUM_SM > 0 else x.iterator).load()", False),
]


@pytest.mark.parametrize("generated", [False, True], ids=["parsed", "generated"])
@pytest.mark.parametrize(("slice_source", "lifted"), _ADDRESSES)
def test_an_address_is_rooted_at_its_base_alone(
    slice_source: str, lifted: bool, generated: bool
) -> None:
    loop = _guarded_lane_loop(
        slice_source, "flag == 0", _OUT_STORE, generated=generated
    )
    result = _lift_lane_invariant_if(
        loop,
        "lane",
        {*_ARGUMENTS, "ptr", "q", "offset"},
        proven_disjoint_tensor_pairs=_APART,
    )
    assert (result is not None) is lifted


# The persistent branch vectorizer's load marker reads its pointer and writes
# nothing: beside the flag's load it is no write, ahead of the guard or in its
# branch, while the branch's store into ``out`` still needs ``out`` proven
# apart from the flag's ``x``.
_VECTOR_LOAD = (
    "row = _helion_persistent_branch_vec_load(2, 8, 'cutlass.BFloat16', '', "
    "y.iterator + cutlass.Int32(lane), (y.iterator + cutlass.Int32(lane)).load())"
)


@pytest.mark.parametrize(
    ("lane_source", "branch_source", "pairs", "lifted"),
    [
        (f"{_FLAG}\n{_VECTOR_LOAD}", _OUT_STORE, _APART, True),
        (_FLAG, f"{_VECTOR_LOAD}\n{_OUT_STORE}", _APART, True),
        (_FLAG, f"{_VECTOR_LOAD}\n{_OUT_STORE}", set(), False),
    ],
    ids=["ahead_of_the_guard", "in_the_branch", "in_the_branch_beside_an_alias"],
)
def test_a_vectorized_load_beside_the_guard_writes_nothing(
    lane_source: str, branch_source: str, pairs: set[frozenset[str]], lifted: bool
) -> None:
    loop = _guarded_lane_loop(lane_source, "flag == 0", branch_source)
    result = _lift_lane_invariant_if(
        loop, "lane", {*_ARGUMENTS, "y"}, proven_disjoint_tensor_pairs=pairs
    )
    assert (result is not None) is lifted


def state_slot_rows(
    state_indices: torch.Tensor, state: torch.Tensor, packed: torch.Tensor
) -> torch.Tensor:
    batch = state_indices.size(0)
    rows = hl.specialize(state.size(1))
    width = hl.specialize(state.size(2))
    out = torch.empty([batch, rows], dtype=state.dtype, device=state.device)
    for tile_batch, tile_row in hl.tile([batch, rows], block_size=[1, None]):
        batch_index = tile_batch.id
        state_index = state_indices[batch_index]
        if state_index < 0:
            out[batch_index, tile_row] = 0
        else:
            cols = hl.arange(width)
            packed_values = packed[batch_index, cols].float()
            packed_values = packed_values * torch.rsqrt(
                (packed_values * packed_values).sum() + 1e-6
            )
            state_values = state[state_index, tile_row, cols].float()
            updated = state_values + packed_values[None, :]
            out[batch_index, tile_row] = (
                (updated * packed_values[None, :]).sum(-1).to(state.dtype)
            )
    return out


_state_slot_kernel = helion.kernel(
    state_slot_rows, backend="cute", static_shapes=False, autotune_effort="none"
)


def _state_slot_arguments(
    slots: torch.Tensor, device: torch.device | str = "cpu"
) -> tuple[torch.Tensor, ...]:
    generator = torch.Generator().manual_seed(0)
    return (
        slots.to(device),
        torch.randn(4, 16, 128, generator=generator).to(torch.bfloat16).to(device),
        torch.randn(slots.numel(), 128, generator=generator)
        .to(torch.bfloat16)
        .to(device),
    )


def _state_slot_config(bound: Any, pid_type: str) -> helion.Config:
    """Rows of 16 in a block, 8 threads over them and 16 over the row of 128,
    each reducing an 8-wide register vector: the branch then loads ``packed``
    and ``state`` through the persistent branch vectorizer's markers."""
    env = bound.env
    spec = env.config_spec
    (reduced,) = [i for i, block in enumerate(env.block_sizes) if block.reduction]
    row = spec.block_sizes.valid_block_ids()[0]

    def per_block(field: Any, values: dict[int, object], default: object) -> list:
        return [values.get(i, default) for i in field.valid_block_ids()]

    return helion.Config(
        block_sizes=per_block(spec.block_sizes, {row: 16}, 16),
        num_threads=per_block(spec.num_threads, {row: 8, reduced: 16}, 0),
        cute_vector_widths=per_block(spec.cute_vector_widths, {reduced: 8}, 1),
        cute_lane_layouts=per_block(spec.cute_lane_layouts, {}, "blocked"),
        cute_reduction_reloads=per_block(
            spec.cute_reduction_reloads, {reduced: "register"}, "auto"
        ),
        num_warps=4,
        num_stages=1,
        pid_type=pid_type,
    )


@pytest.mark.parametrize("pid_type", ["flat", *PERSISTENT])
def test_a_state_slot_guard_leads_the_vectorized_branch(pid_type: str) -> None:
    # The guard loads the slot from ``state_indices``; its branch loads
    # ``packed`` and ``state`` through the persistent branch vectorizer's
    # markers and stores into ``out``, which the bound kernel proves apart
    # from ``state_indices``.  The lift moves the guard ahead of the lane
    # loops, where each branch gets its own, at flat (as on the parent) and
    # inside the persistent grid loop.  A write check that took the marker
    # for an unknown call kept the guard in the lane loop, and the
    # register-tile lowering refused the kernel ("a statement that cannot
    # move between passes: if v_1").
    with mock_cuda_unavailable(), forbid_native_compile():
        bound = cpu_bind(_state_slot_kernel, _state_slot_arguments(torch.tensor([1])))
        code = bound.to_code(_state_slot_config(bound, pid_type))
    assert code.count("cute.arch.load(state.iterator") == 1, code
    assert "_helion_persistent_branch_vec_" not in code
    body = _kernel_body(code) if pid_type == "flat" else _grid_loop(code).body
    (branch,) = [node for node in body if isinstance(node, ast.If)]
    for side in (branch.body, branch.orelse):
        assert any(_is_lane_loop(node) for stmt in side for node in ast.walk(stmt))


@pytest.mark.parametrize(("pairs", "lifted"), [(set(), False), (_APART, True)])
def test_the_sink_and_the_split_hand_their_disjoint_tensors_to_the_lift(
    pairs: set[frozenset[str]], lifted: bool
) -> None:
    def loop() -> ast.For:
        return _guarded_lane_loop(_FLAG, "flag == 0", _OUT_STORE)

    sunk = sink_lane_loops_into_uniform_branches(
        [loop()],
        uniform_names=set(_ARGUMENTS),
        rename_groups={},
        proven_disjoint_tensor_pairs=pairs,
    )
    assert isinstance(sunk[-1], ast.If) is lifted
    if not lifted:
        with pytest.raises(exc.BackendUnsupported, match="thread uniformity"):
            split_lane_loop_reductions(
                [loop()],
                uniform_names=set(_ARGUMENTS),
                proven_disjoint_tensor_pairs=pairs,
            )
        return
    split = split_lane_loop_reductions(
        [loop()], uniform_names=set(_ARGUMENTS), proven_disjoint_tensor_pairs=pairs
    )
    assert isinstance(split[-1], ast.If)
    assert "_helion_lane_reduce" not in ast.unparse(split[-1])


@pytest.mark.parametrize(
    ("slice_source", "branch_source"),
    [
        # The branch rebinds the slice's name: the next lane would read what
        # the branch bound instead of the slice's value.
        ("c = _NUM_SM + 1", "c = total"),
        # A statement ahead of the slice reads the slice's name: the first
        # lane would read the lifted value instead of the one bound ahead of
        # the lane loop.
        ("seen = c\nc = _NUM_SM + 1", ""),
    ],
)
def test_a_slice_name_the_lane_loop_rebinds_or_reads_first_is_not_lifted(
    slice_source: str, branch_source: str
) -> None:
    loop = _guarded_lane_loop(slice_source, "c > 2", branch_source)
    assert _lift_lane_invariant_if(loop, "lane", set(_ARGUMENTS)) is None


def flagged_row_sums(x: torch.Tensor, flag: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(0)], dtype=torch.float32, device=x.device)
    for tile in hl.tile(x.size(0)):
        if flag[0] == 0:
            out[tile] = 0.0
        else:
            out[tile] = x[tile, :].sum(-1)
    return out


def test_a_flag_guard_leads_where_the_branches_store_into_other_tensors() -> None:
    # The guard loads ``flag`` and the branches store into ``out``, which
    # the bound kernel proves apart from ``flag`` (a tensor the host code
    # allocates), so the sink lifts the guard ahead of the row's four lanes
    # and stores the zero row once, outside a lane loop.
    kernel = helion.kernel(
        flagged_row_sums, backend="cute", static_shapes=True, autotune_effort="none"
    )
    with mock_cuda_unavailable(), forbid_native_compile():
        bound = cpu_bind(
            kernel, (torch.randn(64, 128), torch.zeros(1, dtype=torch.int32))
        )
        code = bound.to_code(
            bound.config_spec.normalized_config(
                helion.Config(block_sizes=[32], num_warps=1, indexing="pointer")
            )
        )
    assert "_helion_lane_reduce" not in code
    (branch,) = [
        node
        for node in _kernel_body(code)
        if isinstance(node, ast.If) and any(_is_lane_loop(n) for n in ast.walk(node))
    ]
    assert not any(
        _is_lane_loop(node) for stmt in branch.body for node in ast.walk(stmt)
    )
    assert any(_is_lane_loop(node) for stmt in branch.orelse for node in ast.walk(stmt))


def test_a_slice_name_read_after_the_slice_is_lifted() -> None:
    loop = _guarded_lane_loop("c = _NUM_SM + 1\nd = c * 2", "c > 2", "e = d + c")
    lifted = _lift_lane_invariant_if(loop, "lane", set(_ARGUMENTS))
    assert lifted is not None
    *condition, branch = lifted
    assert [ast.unparse(stmt) for stmt in condition] == ["c = _NUM_SM + 1"]
    assert isinstance(branch, ast.If)
    assert "d = c * 2" in ast.unparse(branch.body[0])


# --- A reshape-merged reduction in a device loop ----------------------------


def merged_sum(x: torch.Tensor) -> torch.Tensor:
    out = x.new_empty([x.size(0)])
    for row in hl.tile(x.size(0)):
        acc = hl.zeros([row], dtype=x.dtype)
        for first, second in hl.tile([x.size(1), x.size(2)]):
            acc += x[row, first, second].reshape(row, -1).sum(-1)
        out[row] = acc
    return out


_merged_kernel = helion.kernel(
    merged_sum, backend="cute", static_shapes=True, autotune_effort="none"
)
MERGED_SHAPE = (5, 9, 13)
# The rows of the cuda test: 1000 programs, several grid iterations per CTA.
CUDA_MERGED_ROWS = 1000
# The block sizes of the rows and of the two merged axes: a program takes one
# row and merges a 4 x 8 tile of two thread axes, or an 8-wide tile of one,
# into one hardware reduction (``_cute_grouped_reduce_warp``).
MERGED_BLOCKS = ((1, 4, 8), (1, 1, 8))
MERGED_IDS = ["x".join(map(str, blocks)) for blocks in MERGED_BLOCKS]


def _merged_input(
    device: torch.device | str = "cpu", rows: int = MERGED_SHAPE[0]
) -> torch.Tensor:
    # Small integers: every order of the adds gives the exact sum.
    shape = (rows, *MERGED_SHAPE[1:])
    values = torch.arange(math.prod(shape), dtype=torch.float32) % 17 - 8
    return values.reshape(shape).to(device)


def _merged_config(bound: Any, blocks: tuple[int, ...], pid_type: str) -> helion.Config:
    return bound.config_spec.normalized_config(
        helion.Config(block_sizes=list(blocks), pid_type=pid_type)
    )


@functools.cache
def _bind_merged() -> Any:
    with mock_cuda_unavailable(), forbid_native_compile():
        return cpu_bind(_merged_kernel, (_merged_input(),))


@functools.cache
def _render_merged(blocks: tuple[int, ...], pid_type: str) -> str:
    bound = _bind_merged()
    with mock_cuda_unavailable(), forbid_native_compile():
        return bound.to_code(_merged_config(bound, blocks, pid_type))


@pytest.mark.parametrize("blocks", MERGED_BLOCKS, ids=MERGED_IDS)
@pytest.mark.parametrize("pid_type", PERSISTENT)
def test_a_merged_reduction_finishes_in_the_persistent_device_loop(
    blocks: tuple[int, ...], pid_type: str
) -> None:
    # The hardware reduction of a reshape that merges two tile axes finishes
    # where every thread of the block reaches it (``resolve_pruned_lane_owners``):
    # in a device loop inside a grid loop whose bounds the preamble proves.
    # The lane passes refused it at both persistent pid types ("reduction
    # marker is nested in a different lane owner"); the device loop is now
    # the flat kernel's.
    code = _render_merged(blocks, pid_type)
    assert "_helion_lane_reduce" not in code
    loop = _grid_loop(code)
    assert ast.unparse(loop.target) == "virtual_pid", code
    (device_loop,) = [stmt for stmt in loop.body if isinstance(stmt, ast.For)]
    assert "_cute_grouped_reduce_warp" in ast.unparse(device_loop), code
    flat = _render_merged(blocks, "flat")
    (flat_loop,) = [stmt for stmt in _kernel_body(flat) if isinstance(stmt, ast.For)]
    assert ast.unparse(device_loop) == ast.unparse(flat_loop), code


@functools.cache
def _outputs(name: str, pid_type: str) -> torch.Tensor:
    arguments = _arguments(DEVICE, CUDA_NR)
    bound = _static_kernel.bind(arguments)
    return bound.compile_config(_config(bound, name, pid_type))(*arguments)


@pytest.mark.cuda
@skipIfNotCUDA()
@pytest.mark.parametrize("name", list(CONFIGS))
def test_cuda_every_pid_type_matches_eager_bit_for_bit(name: str) -> None:
    a, b = _arguments(DEVICE, CUDA_NR)
    expected = torch.stack([a.abs().amax(-1), b.amin(-1)])
    for pid_type in ("flat", *PERSISTENT):
        out = _outputs(name, pid_type)
        assert torch.equal(out, expected), (name, pid_type)


@pytest.mark.cuda
@skipIfNotCUDA()
@pytest.mark.parametrize("blocks", MERGED_BLOCKS, ids=MERGED_IDS)
def test_cuda_merged_reduction_matches_eager_at_every_pid_type(
    blocks: tuple[int, ...],
) -> None:
    x = _merged_input(DEVICE, CUDA_MERGED_ROWS)
    expected = x.sum((1, 2))
    bound = _merged_kernel.bind((x,))
    for pid_type in ("flat", *PERSISTENT):
        out = bound.compile_config(_merged_config(bound, blocks, pid_type))(x)
        assert torch.equal(out, expected), (blocks, pid_type)


@pytest.mark.cuda
@skipIfNotCUDA()
def test_cuda_state_slot_rows_match_eager_at_every_pid_type() -> None:
    # 2048 programs, a fifth of them on the negative slot: a CTA of the
    # persistent grid runs several iterations of its grid loop, on both sides
    # of the guard.  The zero rows are exact; the others are bf16 sums of
    # products, close to eager's.
    generator = torch.Generator().manual_seed(1)
    slots = torch.randint(-1, 4, (CUDA_NR,), generator=generator)
    state_indices, state, packed = _state_slot_arguments(slots, DEVICE)
    unit = packed.float()
    unit = unit * torch.rsqrt((unit * unit).sum(-1, keepdim=True) + 1e-6)
    rows = state[state_indices.clamp(min=0)].float() + unit[:, None, :]
    expected = (rows * unit[:, None, :]).sum(-1).to(state.dtype)
    negative = state_indices < 0
    expected[negative] = 0
    bound = _state_slot_kernel.bind((state_indices, state, packed))
    for pid_type in ("flat", *PERSISTENT):
        compiled = bound.compile_config(_state_slot_config(bound, pid_type))
        out = compiled(state_indices, state, packed)
        assert torch.equal(out[negative], expected[negative]), pid_type
        torch.testing.assert_close(out, expected, rtol=2e-2, atol=2e-2, msg=pid_type)
