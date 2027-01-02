"""Loop-carried values of a CuTe device loop.

``prepare_device_loop`` runs before the body of a device loop is rendered
(``CuteBackend.prepare_device_loop``): the lane-merged carry check, the
integer-reduction hoist and the carried fold of an ``hl.reduce`` with a
combine function of the user's own (``carried_fold_lowering``).
``finish_device_loop_body`` runs after it
(``CuteBackend.finish_device_loop_body``): the hoist's and the fold's
finalization and the ``_cute_join_cast`` of every carried value whose DSL
type may differ from its FX dtype (``carried_type_joins``).
``finish_while_loop_body`` casts the floats that a ``while`` loop carries
(``CuteBackend.finish_while_loop_body``), and ``while_loop_condition`` keeps
the threads past the end of a tile out of it
(``CuteBackend.while_loop_condition``).
"""

from __future__ import annotations

import ast
from itertools import starmap
import operator
from typing import TYPE_CHECKING
from typing import cast

import torch

from ... import exc
from ..ast_extension import expr_from_string
from ..ast_extension import statement_from_string
from ..compile_environment import CompileEnvironment
from ..tile_strategy import NDTileStrategy
from .device_range import INT32_RANGE_MESSAGE
from .device_range import int32_range_guard
from .device_range import needs_wide_increment
from .emitters.memory_access import cute_mask_beside_dims
from .lane_merged_carries import check_lane_merged_carries
from .state import cute_codegen_state
from .store_order import mark_unordered_stores

if TYPE_CHECKING:
    from ..device_ir import ForLoopGraphInfo
    from ..generate_ast import GenerateAST
    from ..inductor_lowering import CodegenState
    from ..tile_strategy import DeviceLoopState

_INT32_END = 2**31


def _check_device_range(state: CodegenState, loop: DeviceLoopState) -> None:
    """CuTe's absolute ND loop uses range(Int32(begin), Int32(end), Int32(step))."""
    if not isinstance(loop.strategy, NDTileStrategy):
        return
    operands = []
    for arg in (1, 2, 4):  # begin, exclusive end, optional explicit step
        if arg >= len(state.proxy_args) or state.proxy_arg(arg) is None:
            continue
        bounds, expressions = state.proxy_arg(arg), state.ast_args[arg]
        assert isinstance(bounds, (tuple, list)) and isinstance(
            expressions, (tuple, list)
        )
        for bound, expr in zip(bounds, expressions, strict=True):
            if bound is not None:
                value = ast.unparse(expr) if isinstance(expr, ast.AST) else str(expr)
                operands.append((bound, value, arg == 4))
    guard = int32_range_guard(operands, state.device_function)
    begins, ends = state.proxy_arg(1), state.proxy_arg(2)
    explicit = state.proxy_arg(4) if len(state.proxy_args) > 4 else None
    assert isinstance(begins, (list, tuple)) and isinstance(ends, (list, tuple))
    wide: dict[str, int | None] = {}
    env = CompileEnvironment.current()
    config = state.device_function.config
    known: dict[str, tuple[int | None, int | None, int | None]] = {}
    for index, block in enumerate(loop.strategy.block_ids):
        begin, end = begins[index], ends[index]
        step = explicit[index] if isinstance(explicit, (list, tuple)) else None
        if implicit := step is None:
            step = state.device_function.resolved_block_size(block)
        offset = loop.strategy.offset_var(block)
        if needs_wide_increment(begin, end, step):
            wide[offset] = step if isinstance(step, int) else None
        # What is known here: a literal, and what the config sets (a
        # tunable, a block size).  The DSL has each as a constant.
        lo, hi, stride = (
            env.config_value(int(v) if isinstance(v, bool) else v, config)
            for v in (begin, end, step)
        )
        # What ``int32_range_guard`` refuses a literal for.  A block size
        # past Int32 that is a plain integer waits for the rendered body
        # (``_check_unwidened_range``): a gather counts over it in Int64.
        # One that is an expression of the config does not: a gather
        # narrows it like the range does.
        if (
            any(v is not None and not -_INT32_END <= v < _INT32_END for v in (lo, hi))
            or stride == 0
            or (
                stride is not None
                and abs(stride) >= _INT32_END
                and not (implicit and isinstance(step, int))
            )
        ):
            raise exc.BackendUnsupported("cute", INT32_RANGE_MESSAGE)
        known[offset] = lo, hi, stride
    codegen_state = cute_codegen_state(state.codegen)
    if guard is not None or wide:
        codegen_state.gather_device_range_guards[loop.region_instance] = guard, wide
    codegen_state.known_device_ranges[loop.region_instance] = known


def _no_iteration(begin: int | None, end: int | None, step: int | None) -> bool:
    """Whether a range is known to have no iteration, as written and as the
    DSL runs it: a step past Int32 is another step to the DSL."""
    if begin is None or end is None:
        return False
    return begin == end or (
        step is not None and abs(step) < _INT32_END and not range(begin, end, step)
    )


def _check_unwidened_range(state: CodegenState, loop: DeviceLoopState) -> None:
    """Refuse a range that its Int32 counter cannot run.

    The counter of ``range(Int32(begin), Int32(end), Int32(step))`` takes
    one more step after the last iteration, to the first value at or past
    the stop, and the loop ends on that comparison.  A value past Int32
    wraps below the stop instead: the loop does not end there, and what it
    goes on with are wrapped coordinates.  A block size past Int32 is
    another step once it is narrowed: ``Int32(2**31)`` walks the range
    downwards, and skips the tiles it should run.  Both are decided here
    for the operands that are known at compile time; a range with a runtime
    operand is not (KNOWN_GAPS.md, cute-nested-loop-narrows-runtime-bounds).

    Called once the body is rendered: a gather in it has widened the
    counters that needed it and renamed them (``prepare_gather_range``).
    Left alone are the ranges that are known to step no counter.  The DSL
    compiles a range of one iteration to its body, without a loop, and
    drops a loop of no iteration with what is in it; the launcher starts no
    CTA for a root of no elements.  A root is known to have none when its
    count resolves to zero under the config, which a count that the host
    computes (``grid_length``) does not.
    """
    ranges = cute_codegen_state(state.codegen).known_device_ranges
    known = ranges.get(loop.region_instance)
    if known is None:
        return
    env = CompileEnvironment.current()
    config = state.device_function.config
    for active in state.codegen.active_device_loops.values():
        for outer in active:
            if outer is not loop and (
                any(
                    info.root_axis is not None
                    and env.config_value(info.root_axis.numel, config) == 0
                    for info in outer.block_id_to_info.values()
                )
                or any(
                    starmap(
                        _no_iteration, ranges.get(outer.region_instance, {}).values()
                    )
                )
            ):
                return
    for header in loop.loop_headers():  # Outermost first.
        if not isinstance(header.target, ast.Name) or header.target.id not in known:
            continue
        begin, end, step = known[header.target.id]
        if _no_iteration(begin, end, step):
            return
        if step is not None and abs(step) >= _INT32_END:
            raise exc.BackendUnsupported("cute", INT32_RANGE_MESSAGE)
        if (
            begin is not None
            and end is not None
            and step is not None
            and needs_wide_increment(begin, end, step)
            and len(range(begin, end, step)) > 1
        ):
            raise exc.BackendUnsupported(
                "cute",
                f"nested CuTe tile range({begin}, {end}, {step}): the counter's "
                "increment after its last iteration must fit signed Int32",
            )


def prepare_gather_range(loop: DeviceLoopState, cg: GenerateAST) -> None:
    ranges = cute_codegen_state(cg).gather_device_range_guards
    if (plan := ranges.pop(loop.region_instance, None)) is None:
        return
    guard, wide = plan
    if guard is not None:
        loop.outer_prefix.append(guard)
    for header in loop.loop_headers():
        if isinstance(header.target, ast.Name) and header.target.id in wide:
            # Keep each live coordinate Int32; only the final SDK increment
            # can exceed its range, including in a reflected descending loop.
            assert isinstance(header.iter, ast.Call)
            begin, end, delta = header.iter.args
            original = header.target.id
            counter = cg.device_function.new_var("gather_counter")
            if (stride := wide[original]) is not None and stride > 0:
                # A literal positive step bypasses CuTe's reflection and does
                # not need a division to calculate the iteration count.
                iteration = expr_from_string(
                    f"range(cutlass.Int64({{begin}}), cutlass.Int64({{end}}), {stride})",
                    begin=begin,
                    end=end,
                )
                coordinate = counter
            else:
                start, stop, step = (
                    cg.device_function.new_var(f"gather_{name}")
                    for name in ("start", "stop", "step")
                )
                for name, arg in zip(
                    (start, stop, step), (begin, end, delta), strict=True
                ):
                    loop.outer_prefix.append(
                        statement_from_string(
                            f"{name} = cutlass.Int64({{arg}})", arg=arg
                        )
                    )
                distance = f"({stop} - {start} if {step} > 0 else {start} - {stop})"
                magnitude = f"max({step}, -{step})"
                iteration = expr_from_string(
                    f"range(cutlass.Int64(0), ({distance} + {magnitude} - 1) // {magnitude}, 1)"
                )
                coordinate = f"{start} + {counter} * {step}"
            assert isinstance(iteration, ast.Call)
            header.iter = iteration
            header.target.id = counter
            offset = statement_from_string(f"{original} = cutlass.Int32({coordinate})")
            header.body.insert(0, offset)
            if header.body is loop.inner_statements:
                # The lane scheduler moves registered setup before other
                # statements. Keep this definition ahead of its indices and mask.
                loop.lane_setup_statements.insert(0, offset)


def prepare_device_loop(
    graph_info: ForLoopGraphInfo, state: CodegenState, device_loop: DeviceLoopState
) -> None:
    """Check the lane-merged carries, plan the integer-reduction hoist or the
    carried fold and mark the stores that need no order."""
    from . import carried_fold_lowering
    from .integer_loop_reduction import prepare

    mark_unordered_stores(graph_info, state, device_loop)
    _check_device_range(state, device_loop)
    check_lane_merged_carries(state, graph_info, device_loop)
    device_loop.integer_reduction_hoist = prepare(graph_info, state, device_loop)
    carried_fold_lowering.plan(graph_info, state, device_loop)


def carried_type_joins(
    state: CodegenState, initials: dict[int, str], tensors: bool = True
) -> dict[int, tuple[str, bool]]:
    """The initial variable of each carried value CuTe DSL may retype.

    CuTe DSL requires a loop-carried variable to keep the type it had
    before the loop, but a value's DSL type can differ from its FX dtype:
    a 16-bit value combined with a Python float becomes Float32, int32
    index math on Int64 shape arguments becomes Int64, and a float with an
    int mixed in becomes Float64 (``k + 0.0``).  The end of the body casts
    such a value to the type of an alias of its initial value, which only
    tracing knows (``_cute_join_cast``, as for a value one branch of a
    dynamic if reassigns).  fp32/fp64 tensors keep their DSL type, so their
    loops (accumulators) stay as emitted.  Returns per loop output the
    initial variable and whether the value is a float, whose cast is exact:
    of the floats, and with ``tensors`` of the tensors.
    """
    if state.fx_node is None:
        return {}
    joins: dict[int, tuple[str, bool]] = {}
    for user in state.fx_node.users:
        if user.target is not operator.getitem:
            continue
        val = user.meta.get("val")
        if isinstance(val, torch.Tensor):
            if not tensors or val.dtype in (torch.float32, torch.float64):
                continue
        elif not isinstance(val, torch.SymFloat):
            continue
        index = cast("int", user.args[1])
        if index in initials:
            joins[index] = (initials[index], isinstance(val, torch.SymFloat))
    return joins


def finish_device_loop_body(
    state: CodegenState,
    device_loop: DeviceLoopState,
    outputs: list[object],
    initials: dict[int, str],
) -> None:
    """Finalize the hoisted reduction or the carried fold and cast the
    retyped carries in ``outputs``."""
    from . import carried_fold_lowering

    _check_unwidened_range(state, device_loop)
    joins = carried_type_joins(state, initials)
    fold = carried_fold_lowering.loop_plan(state.codegen, device_loop)
    if fold is not None:
        # The fold assigns the carried names behind the loop, each in its
        # dtype: the body carries none of them.
        carried_fold_lowering.finish(fold, state, outputs, initials)
        joins = {}
    hoist = device_loop.integer_reduction_hoist
    if hoist is not None and hoist.final_call is not None:
        # The CTA collective after the loop finalizes the carry
        # from the per-thread partial the body carries, which
        # keeps its type.
        hoist.finish(outputs)
        joins = {}
    _cast_carries(state, outputs, joins)


def finish_while_loop_body(
    state: CodegenState, outputs: list[object], initials: dict[int, str]
) -> None:
    """Cast the floats a ``while`` loop carries in ``outputs``; the tensors
    it carries stay as emitted."""
    _cast_carries(state, outputs, carried_type_joins(state, initials, tensors=False))


def while_loop_condition(state: CodegenState, condition: ast.expr) -> ast.expr:
    """``condition`` under the masks of the tiles whose elements decide on the loop, or on
    what is around it, if no thread without an element is needed (``elements_beside_dims``).

    A thread past the end of a tile loads a zero, and may never leave a loop on it::

        for c in hl.tile(13, block_size=16):
            n = lengths[c]
            while n != 1:  # while_cond = mask_1 and n != 1
                n = torch.where(n % 2 == 0, n // 2, 3 * n + 1)
    """
    mask = cute_mask_beside_dims(state)
    if mask is None:
        return condition
    test = expr_from_string(f"{mask} and ({{condition}})", condition=condition)
    return cast("ast.expr", test)


def _cast_carries(
    state: CodegenState, outputs: list[object], joins: dict[int, tuple[str, bool]]
) -> None:
    """Cast each output of ``joins`` to the type of its initial variable.  A
    float's cast is exact: a Float64 that the body binds to a float which is
    a Float32 ahead of the loop is refused while the DSL traces the kernel
    (``join_cast``)."""
    device_function = state.device_function
    for index, (initial, is_float) in joins.items():
        value = cast("ast.AST", outputs[index])
        if isinstance(value, ast.Name) and (
            device_function.cute_state.get_tcgen05_store_value(
                device_function.variable_aliases(value.id)
            )
            or not device_function.cute_state.mma_result_vars.isdisjoint(
                device_function.variable_aliases(value.id)
            )
        ):
            # An MMA accumulator: the MMA lowering owns its type.
            continue
        # The loop statement follows the enclosing statements
        # once its body is complete.
        before = device_function.new_var(f"{initial}_before_loop")
        state.codegen.statements_stack[-2].append(
            statement_from_string(f"{before} = {initial}")
        )
        joined = device_function.new_var(f"{before}_join")
        exact = ", exact=True" if is_float else ""
        state.codegen.add_statement(
            statement_from_string(
                f"{joined} = _cute_join_cast({{value}}, {before}{exact})",
                value=value,
            )
        )
        outputs[index] = expr_from_string(joined)
