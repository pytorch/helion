"""Choose signed Metal loop counters, including the final increment."""

from __future__ import annotations

import ast
from typing import TYPE_CHECKING

import torch

from .msl_expr import _is_cast

if TYPE_CHECKING:
    from collections.abc import Mapping

    from ..device_function import DeviceFunction
    from ..device_ir import DeviceIR
    from ..program_id import ProgramIDs

_COUNTER_LIMIT = 2**31
# The pass constructing a loop can know bounds the printer no longer
# sees, such as a worker's clipped range of program IDs.
NARROW_RANGE = "_metal_narrow_range"
_PID_COUNT = "_metal_pid_count"
COUNTER_STOPS_PREFIX = "_METAL_COUNTER_STOPS_"
# Reserve half the positive range for the final step. One launch guard
# then covers every supported stride up to that size, including a stride
# changed by a later loop transformation.
SMALL_STOP = _COUNTER_LIMIT // 2


def _stop_name(stop: ast.expr) -> str | None:
    if isinstance(stop, ast.Call) and _is_cast(stop, "long"):
        stop = stop.args[1]
    return stop.id if isinstance(stop, ast.Name) else None


def record_counter_stops(fn: DeviceFunction, fn_def: ast.FunctionDef) -> None:
    """Record direct scalar loop stops for native launch plans. Keep wide
    indexing kernels wide even at small stops, since the offset may take
    part in a wide address calculation."""
    from ..ast_extension import statement_from_string
    from ..compile_environment import CompileEnvironment
    from ..device_function import SymbolArgument

    if CompileEnvironment.current().index_dtype != torch.int32:
        return
    symbols = {a.name for a in fn.arguments if isinstance(a, SymbolArgument)}
    if not symbols:
        return
    stops = {
        _stop_name(args[0 if len(args) == 1 else 1])
        for node in ast.walk(fn_def)
        if isinstance(node, ast.For)
        and isinstance(node.iter, ast.Call)
        and (args := node.iter.args)
        and ast.unparse(node.iter.func) in ("tl.range", "range")
    }
    positions = tuple(
        i for i, a in enumerate(fn_def.args.args) if a.arg in symbols and a.arg in stops
    )
    if positions:
        fn.codegen.module_statements.append(
            statement_from_string(
                f"{COUNTER_STOPS_PREFIX}{fn_def.name} = {positions!r}"
            )
        )


def mark_persistent_range(pid: ProgramIDs | None, fn: ast.FunctionDef) -> None:
    """Save a static virtual grid size for the printer. Only at launch
    do we know the physical grid's actual stride, including on export."""
    from ..program_id import PersistentProgramIDs

    if not isinstance(pid, PersistentProgramIDs):
        return
    for stmt in fn.body:
        if (
            isinstance(stmt, ast.Assign)
            and isinstance(stmt.targets[0], ast.Name)
            and stmt.targets[0].id == pid.total_pids_var
        ):
            total = stmt.value
            # With wide tensor indices, program_id still casts a small
            # static count to the backend's uint program ID type.
            if isinstance(total, ast.Call) and _is_cast(total, "uint"):
                total = total.args[1]
            if (
                isinstance(total, ast.Constant)
                and type(total.value) is int
                and 0 <= total.value < _COUNTER_LIMIT
            ):
                break
            return
    else:
        return
    for loop in fn.body:
        if (
            isinstance(loop, ast.For)
            and isinstance(loop.target, ast.Name)
            and loop.target.id == pid.virtual_pid_var
            and isinstance(loop.iter, ast.Call)
            and len(loop.iter.args) == (2 if pid.is_blocked else 3)
        ):
            loop.iter.keywords.append(
                ast.keyword(_PID_COUNT, ast.Constant(total.value))
            )


def _constant(expr: ast.expr, sizes: Mapping[str, int]) -> int | None:
    """A literal, a fixed block size or a folded scan's multiple of one."""
    if isinstance(expr, ast.Constant) and type(expr.value) is int:
        return expr.value
    if isinstance(expr, ast.Name):
        return sizes.get(expr.id)
    if isinstance(expr, ast.UnaryOp) and isinstance(expr.op, ast.USub):
        n = _constant(expr.operand, sizes)
        return None if n is None else -n
    if isinstance(expr, ast.BinOp) and isinstance(expr.op, ast.Mult):
        a, b = _constant(expr.left, sizes), _constant(expr.right, sizes)
        if a is not None and b is not None:
            return a * b
    return None


def _thread_index(expr: ast.expr) -> bool:
    """A lane loop dealt across a threadgroup starts at tid or int(tid)."""
    if (
        isinstance(expr, ast.Call)
        and isinstance(expr.func, ast.Name)
        and expr.func.id == "int"
        and len(expr.args) == 1
    ):
        expr = expr.args[0]
    return (
        isinstance(expr, ast.Subscript)
        and isinstance(expr.value, ast.Name)
        and expr.value.id == "tid"
    )


def _fits(begin: int, end: int, step: int, split: int = 1) -> bool:
    """The counter visits the range and then the first value beyond it.
    With a split each SIMD group visits every ``split``-th value. Their final
    values are the next ``split`` values, including groups with no trips."""
    trips = max(0, -(-(end - begin) // step))
    last = begin + (trips + split - 1) * step
    return all(
        -_COUNTER_LIMIT <= n < _COUNTER_LIMIT for n in (begin, end, step * split, last)
    )


def counter_type(
    args: list[ast.expr],
    sizes: Mapping[str, int],
    split: int,
    baked: frozenset[str] = frozenset(),
    keywords: list[ast.keyword] | None = None,
    small_stops: frozenset[str] = frozenset(),
) -> tuple[str, bool]:
    """Counter type and whether to saturate the last step. Sizes baked
    into the shader are signed ints, but can vary at run time in an MLX
    export. With such a stop a narrow saturating addition reaches the
    stop even if a regular addition would overflow. Native launch plans
    bound each of ``small_stops`` to [0, SMALL_STOP]."""
    step = 1 if len(args) < 3 else _constant(args[2], sizes)
    for keyword in keywords or ():
        if keyword.arg == NARROW_RANGE:
            return "int", False
        if keyword.arg == _PID_COUNT:
            total = ast.literal_eval(keyword.value)
            if len(args) == 2:
                # Blocked workers start below twice the total, or at
                # their own ID if there are more workers than tiles.
                # The stop is clipped to total.
                return ("int" if total <= _COUNTER_LIMIT // 2 else "long"), False
            if step is not None and 0 < step < _COUNTER_LIMIT:
                # An interleaved worker starts at its physical ID and
                # advances at most from total - 1 by one physical grid.
                return ("int" if total + step <= _COUNTER_LIMIT else "long"), False
    begin = 0 if len(args) == 1 else _constant(args[0], sizes)
    stop = args[0 if len(args) == 1 else 1]
    end = _constant(stop, sizes)
    if (
        small_stops
        and _stop_name(stop) in small_stops
        and (begin == 0 or _thread_index(args[0]))
        and split == 1
        and step is not None
        and 0 < step <= _COUNTER_LIMIT - SMALL_STOP
    ):
        return "int", False
    if (
        begin is None
        and split == 1
        and end is not None
        and end >= 0
        and step is not None
        and 0 < step < _COUNTER_LIMIT
        and end + step <= _COUNTER_LIMIT
        and _thread_index(args[0])
    ):
        return "int", False
    if begin is not None and step:
        if end is not None and _fits(begin, end, step, split):
            return "int", False
        if (
            isinstance(stop, ast.Name)
            and stop.id in baked
            and split == 1
            and _fits(begin, begin, step)
        ):
            return "int", abs(step) != 1
    # A whole extra tile beyond a 32-bit bound still fits in a long.
    if (
        (_is_cast(stop, "uint") or _is_cast(stop, "int"))
        and step is not None
        and abs(step) * split < _COUNTER_LIMIT
    ):
        return "long", False
    # Unbounded 64-bit scalar arguments can reach either signed limit.
    if step is not None and (
        abs(step) * split == 1
        or (end is not None and abs(end) + abs(step) * split < 2**63)
    ):
        return "long", False
    return "long", True


def steps_fit_int(device_ir: DeviceIR, steps: Mapping[int, int]) -> bool:
    """Whether every device loop over a block of ``steps``, stepping by its
    width there, ends at a counter value an ``int`` holds for every call the
    binding serves: the counter takes ``begin + ceil((end - begin) / step) *
    step`` after its last increment.  Only bounds the trace gives as plain
    integers prove it; a symbolic bound (an ``int`` argument, a dynamic
    size), whose binding serves every value, or a loop whose bounds the trace
    does not record, fails."""
    # ``device_ir`` imports ``helion.Config``, which is not yet defined when
    # ``runtime.kernel`` imports the heuristic registry that reaches here.
    from ..device_ir import ForLoopGraphInfo
    from ..device_ir import control_flow_parent_entries
    from ..device_ir import device_loop_bounds

    parents = {
        child: entry[0]
        for child, entry in control_flow_parent_entries(device_ir.graphs).items()
    }
    for info in device_ir.graphs:
        if not isinstance(info, ForLoopGraphInfo):
            continue
        for block in info.block_ids:
            step = steps.get(block)
            if step is None:
                continue
            bounds = device_loop_bounds(info, parents, block)
            if bounds is None:
                return False
            begin, end = bounds
            if not isinstance(begin, int) or not isinstance(end, int):
                return False
            if not _fits(begin, end, step):
                return False
    return True
