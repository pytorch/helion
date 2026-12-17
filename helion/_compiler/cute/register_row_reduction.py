"""Complete FP32 register rows for a proved successive max/exp/sum pair."""

from __future__ import annotations

import ast
import math
from typing import TYPE_CHECKING
from typing import cast

from . import cluster_online_pair as pair
from ._ast_pass_utils import is_name_assign
from .analysis.online_pair import OnlinePairMatcher
from .analysis.online_pair import _assigned_name
from .analysis.online_pair import _exponential_src
from .analysis.online_pair import _Variables
from .analysis.online_pair import _wrap_sites
from .analysis.online_pair import rolled_pair_gate
from .hoist_warp_reduce import _static_trip_count

if TYPE_CHECKING:
    from collections.abc import Mapping

    from .register_row_tensor_copy import TensorCopyContext


def _trip_count(loop: ast.For, constants: dict[str, int] | None) -> int | None:
    from .fuse_two_pass_loads import _range_bounds
    from .fuse_two_pass_loads import _trip_count_for

    result = _static_trip_count(loop, constants)
    if result is not None:
        return result
    bounds = _range_bounds(loop.iter)
    return (
        _trip_count_for(*bounds, constants or {}, allow_dynamic_base=True)
        if bounds is not None
        else None
    )


def lower_register_row_reduction(
    body: list[ast.stmt],
    constants: dict[str, int] | None,
    *,
    rename_groups: Mapping[str, str] | None,
    tensor_copy_context: TensorCopyContext | None = None,
) -> list[ast.stmt]:
    """``rename_groups``: the names ``ast_rename`` will merge, each mapped to
    its group's name; the pair's proof asks its questions of variables."""
    from .fuse_two_pass_loads import _range_bounds

    working, owners = _wrap_sites(body)
    matcher = OnlinePairMatcher(working, rolled_pair_gate(owners))
    if matcher.sites is None:
        return body
    variables = _Variables(rename_groups)
    for match in matcher.proved(variables):
        site_a, site_b, maximum, scale = (
            match.site_a,
            match.site_b,
            match.maximum,
            match.scale,
        )
        caches = {
            _assigned_name(statement)
            for statement in working
            if is_name_assign(statement)
            and isinstance(statement.value, ast.Call)
            and ast.unparse(statement.value.func) == "cute.make_rmem_tensor"
        }
        if any(
            name in caches
            for statement in working
            if statement is not site_a.for_node
            and statement is not site_b.for_node
            and not (is_name_assign(statement) and _assigned_name(statement) in caches)
            for name in pair._loads(statement)
        ):
            continue
        reduced = pair._reduced_values(working, site_a, site_b, variables, caches)
        if reduced is None:
            continue
        _elements, chain, _values = reduced
        loops = [loop for loop, _holder in chain if loop is not site_a.for_node]
        trips = [_trip_count(loop, constants) for loop in loops]
        if not trips or any(trip is None or trip <= 0 for trip in trips):
            continue
        valid_trips = [trip for trip in trips if trip is not None]
        elements = math.prod(valid_trips)
        if not 2 <= elements <= 128:
            continue
        acc = site_a.call.args[0]
        if not isinstance(acc, ast.Name):
            continue
        # The fold and its element are found as the proof finds them
        # (``_reduced_values``), by the accumulator's variable: ahead of the
        # rename the fold may read the accumulator under another of its names,
        # and that operand is not the element.
        acc_variable = variables.of(acc.id)
        folds = [
            node
            for statement in site_a.for_node.body[: site_a.stmt_idx]
            for node in ast.walk(statement)
            if isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and variables.of(_assigned_name(node)) == acc_variable
            and isinstance(node.value, ast.Call)
            and ast.unparse(node.value.func)
            in ("cute.arch.fmax", "cute.math.max", "_cute_nan_max")
        ]
        if len(folds) != 1:
            continue
        fold = folds[0]
        first, second = cast("ast.Call", fold.value).args
        value = (
            second
            if isinstance(first, ast.Name) and variables.of(first.id) == acc_variable
            else first
        )
        sum_acc = site_b.call.args[0]
        if not isinstance(sum_acc, ast.Name):
            continue
        # Of sweep B the rewrite keeps the lane assignments, which it runs
        # first, and what stands behind the sum's reduce; every other
        # statement ahead of the reduce goes, and the new statements take the
        # lane, the buffer and the barrier from the reduce's call.  A variable
        # that a dropped statement binds, under any of its names, must not be
        # read by what stays: the read would get a binding from ahead of the
        # sweep, or none.  That holds of the sum's variable too.  The rewrite
        # binds it anew, but to the sum in the frame of the warp's own
        # maximum, and only the pair's call rescales what it returns: a
        # statement that reads the accumulator, ahead of the new sum (a lane
        # assignment) or behind the reduce, would get another value than the
        # fold's.  (The proof asks this of the variables that depend on the
        # maximum, and leaves the accumulator out.)
        lane = ast.unparse(site_b.call.args[3])
        ahead_b = site_b.for_node.body[: site_b.stmt_idx]
        lane_assignments = [
            statement
            for statement in ahead_b
            if is_name_assign(statement) and _assigned_name(statement) == lane
        ]
        dropped = variables.bound(
            statement
            for statement in ahead_b
            if not any(statement is kept for kept in lane_assignments)
        )
        if any(
            variables.read(node) & dropped.keys()
            for node in (
                *lane_assignments,
                *site_b.call.args[3:],
                *site_b.for_node.body[site_b.stmt_idx + 1 :],
                *working[site_b.top_idx + 1 :],
            )
        ):
            continue
        row = pair._unique_name(working, variables.of, "_register_row")
        values = pair._unique_name(working, variables.of, "_register_values")
        local_max = pair._unique_name(working, variables.of, "_register_max")
        frame = pair._unique_name(working, variables.of, "_register_frame")
        exponents = pair._unique_name(working, variables.of, "_register_exponents")
        global_max = pair._unique_name(working, variables.of, "_register_global_max")
        path: list[tuple[str, int]] = []
        # The statements of sweep A that the rewritten sweep does not run.
        dropped_a: list[ast.stmt] = []

        def load_statements(
            statements: list[ast.stmt],
            *,
            _path: list[tuple[str, int]] = path,
            _fold: ast.Assign = fold,
            _row: str = row,
            _value: ast.expr = value,
            _caches: set[str] = caches,
            _acc_variable: str = acc_variable,
            _working: list[ast.stmt] = working,
            _dropped: list[ast.stmt] = dropped_a,
        ) -> list[ast.stmt]:
            result: list[ast.stmt] = []
            for statement in statements:
                if isinstance(statement, ast.For):
                    bounds = _range_bounds(statement.iter)
                    trip = _trip_count(statement, constants)
                    if (
                        bounds is None
                        or trip is None
                        or not isinstance(statement.target, ast.Name)
                    ):
                        raise AssertionError(
                            "proved register-row loop lost its static bound"
                        )
                    index = pair._unique_name(
                        _working, variables.of, f"_register_index_{len(_path)}"
                    )
                    _path.append((index, trip))
                    iterator = pair._stmt(
                        f"for {index} in cutlass.range_constexpr({trip}):\n    pass"
                    )
                    assert isinstance(iterator, ast.For)
                    begin, _end, step = bounds
                    iterator.body = [
                        pair._stmt(
                            f"{statement.target.id} = {ast.unparse(begin)} + "
                            f"cutlass.Int32({index}) * {ast.unparse(step)}"
                        ),
                        *load_statements(statement.body),
                    ]
                    _path.pop()
                    result.append(iterator)
                elif statement is _fold:
                    position = "0"
                    for index, trip in _path:
                        position = f"({position}) * {trip} + {index}"
                    result.append(
                        pair._stmt(f"{_row}[{position}] = {ast.unparse(_value)}")
                    )
                    _dropped.append(statement)
                elif (
                    isinstance(statement, ast.Assign)
                    and len(statement.targets) == 1
                    and isinstance(statement.targets[0], ast.Subscript)
                    and isinstance(statement.targets[0].value, ast.Name)
                    and statement.targets[0].value.id in _caches
                ) or (
                    is_name_assign(statement)
                    and variables.of(_assigned_name(statement)) == _acc_variable
                ):
                    _dropped.append(statement)
                else:
                    result.append(statement)
            return result

        copy_plan = None
        if tensor_copy_context is not None:
            from .register_row_tensor_copy import prove_tensor_copy

            copy_plan = prove_tensor_copy(
                working,
                site_a,
                site_b,
                fold,
                caches,
                chain,
                _values,
                valid_trips,
                constants or {},
                tensor_copy_context,
            )
        ahead_a = site_a.for_node.body[: site_a.stmt_idx]
        if copy_plan is not None:
            kept_a = [
                statement
                for statement in ahead_a
                if is_name_assign(statement) and statement is not fold
            ]
            dropped_a.extend(
                statement
                for statement in ahead_a
                if not any(statement is kept for kept in kept_a)
            )
            load_body = [copy_plan.assignment(values), *kept_a]
        else:
            load_body = [
                pair._stmt(
                    f"{row} = cute.make_rmem_tensor({elements}, cutlass.Float32)"
                ),
                *load_statements(ahead_a),
                pair._stmt(f"{values} = {row}.load()"),
            ]
        new_a = [
            *load_body,
            pair._stmt(
                f"{local_max} = cutlass.Float32({values}.reduce(cute.ReductionOp.MAX, "
                "init_val=-cutlass.Float32.inf, reduction_profile=0))"
            ),
            pair._stmt(
                f"{maximum} = _cute_grouped_reduce_warp({local_max}, 'max', "
                f"cutlass.Float32(float('-inf')), {ast.unparse(site_a.call.args[3])}, "
                "pre=1, group_span=32)"
            ),
            pair._stmt(
                f"{frame} = cutlass.Float32(0) if {maximum} == "
                f"cutlass.Float32(float('-inf')) else {maximum}"
            ),
        ]
        sum_tail = site_b.for_node.body[site_b.stmt_idx + 1 :]
        # Only the sum (at least one in the warp's frame) reads these, so an
        # exp2 drops its denormal fixup.
        new_b = [
            *lane_assignments,
            pair._stmt(
                f"{exponents} = "
                + _exponential_src(f"{values} - {frame}", scale, ftz=True)
            ),
            pair._stmt(
                f"{sum_acc.id} = cutlass.Float32({exponents}.reduce(cute.ReductionOp.ADD, "
                "init_val=cutlass.Float32(0), reduction_profile=0))"
            ),
            pair._stmt(
                f"{global_max}, {site_b.target} = _cute_grouped_reduce_cluster_warp_online_pair("
                f"{sum_acc.id}, {maximum}, {ast.unparse(site_b.call.args[3])}, "
                f"{site_b.buf_name}, {site_b.mbar_name}, group_span={site_b.group_span}, "
                f"cluster_n={site_b.cluster_n}, scale={scale!r}, fastmath=False)"
            ),
            pair._stmt(f"{maximum} = {global_max}"),
            *sum_tail,
        ]
        # Of sweep A the rewrite keeps what ``load_statements`` keeps of the
        # statements ahead of the max's reduce (with a tensor copy: their
        # name assignments), and binds the maximum where the reduce's cast
        # bound it.  The fold, the accumulator's other assignments, the
        # reduce and its target go, with a tensor copy the loops as well,
        # and the register caches go with their definitions.  Nothing that
        # runs from sweep A on may read a variable that one of those bound:
        # not a statement the rewrite keeps, not one it adds (the maximum's
        # lane is the reduce's argument).
        gone = variables.bound([*dropped_a, *site_a.for_node.body[site_a.stmt_idx :]])
        del gone[variables.of(maximum)]
        gone.update(variables.of(name) for name in caches)
        if any(
            variables.read(statement) & gone.keys()
            for statement in (
                *new_a,
                *working[site_a.top_idx + 1 : site_b.top_idx],
                *new_b,
                *working[site_b.top_idx + 1 :],
            )
        ):
            continue
        site_a.for_node.body = new_a
        site_b.for_node.body = new_b
        pair._rebuffer_pair(working, site_a, site_b)
        for statement in working:
            if (
                is_name_assign(statement)
                and _assigned_name(statement) == site_b.buf_name
            ):
                statement.value = cast(
                    "ast.Assign",
                    pair._stmt(
                        f"_x = cute.arch.alloc_smem(cutlass.Int64, {cast('int', site_b.group_span) // 32 * cast('int', site_b.cluster_n)})"
                    ),
                ).value
        working = [
            statement
            for statement in working
            if not (is_name_assign(statement) and _assigned_name(statement) in caches)
        ]
        break
    result: list[ast.stmt] = []
    for statement in working:
        result.extend(
            cast("ast.For", statement).body if id(statement) in owners else [statement]
        )
    return result
