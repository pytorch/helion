"""Memory-effect proofs for Metal lane loops and masked loads."""

from __future__ import annotations

import ast
from typing import TYPE_CHECKING
from typing import cast

from ... import exc
from ..ast_extension import statement_from_string
from ..device_function import TensorArg
from .lane_alias import lane_argument_pair_overlaps
from .lane_fold import is_lane_loop
from .lane_fold import load_mask_other
from .lane_fold import pointer_base
from .lane_fold import subscript_read
from .lane_fold import tl_load
from .lane_fold import tl_store
from .lane_reduction import INDEPENDENT_BUFFERS_PREFIX
from .lane_reduction import add_alias_check
from .msl_expr import PHILOX_UNIFORM

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Mapping

    from ..device_function import DeviceFunction
    from .lane_reduction import AliasChecks


_SCALAR_CALLS = frozenset(
    (
        "bfloat",
        "bool",
        "decltype",
        "float",
        "int",
        "metal.precise.exp",
        "static_cast",
        "tl.where",
        PHILOX_UNIFORM,
    )
)


def inspect_pinned_for(
    node: ast.AST, tensors: Mapping[str, str]
) -> tuple[set[str], set[str]] | None:
    """Inspect only generated scalar range loops, never a foreign helper.

    The only device accesses are direct ``tl.load/store(arg + offset, ...)``.
    Lane arrays are private, defined in the subtree, and cannot escape or be
    rebound. No atomics, barriers, external scratch, nonlocal writes, or
    unclassified expression syntax can participate in this proof.
    """
    if not isinstance(node, ast.For):
        return None
    reads: set[str] = set()
    writes: set[str] = set()
    arrays = {
        target.id
        for child in ast.walk(node)
        if isinstance(child, ast.Assign)
        and isinstance(child.value, ast.Call)
        and isinstance(child.value.func, ast.Name)
        and child.value.func.id == "_metal_lane_array"
        for target in child.targets
        if isinstance(target, ast.Name)
    }

    def address(pointer: ast.AST, local: set[str]) -> str | None:
        while isinstance(pointer, ast.BinOp) and isinstance(pointer.op, ast.Add):
            if not scalar(pointer.right, local):
                return None
            pointer = pointer.left
        return tensors.get(pointer.id) if isinstance(pointer, ast.Name) else None

    def scalar(expr: ast.AST, local: set[str]) -> bool:
        if isinstance(expr, ast.Name):
            return expr.id not in tensors and expr.id not in arrays
        if isinstance(expr, ast.Constant):
            return expr.value is None or isinstance(expr.value, (bool, int, float))
        if isinstance(expr, ast.BinOp):
            return scalar(expr.left, local) and scalar(expr.right, local)
        if isinstance(expr, ast.UnaryOp):
            return scalar(expr.operand, local)
        if isinstance(expr, ast.Compare):
            return all(scalar(x, local) for x in (expr.left, *expr.comparators))
        if isinstance(expr, ast.BoolOp):
            return all(scalar(x, local) for x in expr.values)
        if isinstance(expr, ast.IfExp):
            return all(scalar(x, local) for x in (expr.test, expr.body, expr.orelse))
        if not isinstance(expr, ast.Call) or expr.keywords:
            return False
        name = ast.unparse(expr.func)
        if name == "tl.load" and len(expr.args) == 2:
            tensor = address(expr.args[0], local)
            if tensor is not None and scalar(expr.args[1], local):
                reads.add(tensor)
                return True
        if name == "_metal_lane_get" and len(expr.args) == 2:
            return array_access(expr.args, local)
        return name in _SCALAR_CALLS and all(scalar(x, local) for x in expr.args)

    def array_access(args: list[ast.expr], local: set[str]) -> bool:
        return (
            isinstance(args[0], ast.Name)
            and args[0].id in local
            and all(scalar(x, local) for x in args[1:])
        )

    def block(body: list[ast.stmt], inherited: set[str]) -> bool:
        local = set(inherited)
        for child in body:
            if isinstance(child, ast.For):
                if (
                    child.orelse
                    or not isinstance(child.target, ast.Name)
                    or child.target.id in tensors
                    or child.target.id in arrays
                    or not isinstance(child.iter, ast.Call)
                    or ast.unparse(child.iter.func) not in ("range", "tl.range")
                    or child.iter.keywords
                    or not all(scalar(x, local) for x in child.iter.args)
                    or not block(child.body, local)
                ):
                    return False
            elif isinstance(child, ast.If):
                if not (
                    scalar(child.test, local)
                    and block(child.body, local)
                    and block(child.orelse, local)
                ):
                    return False
            elif isinstance(child, ast.Assign) and len(child.targets) == 1:
                target = child.targets[0]
                if not isinstance(target, ast.Name) or target.id in tensors:
                    return False
                if target.id in arrays:
                    value = child.value
                    if (
                        target.id in local
                        or not isinstance(value, ast.Call)
                        or not isinstance(value.func, ast.Name)
                        or value.func.id != "_metal_lane_array"
                        or value.keywords
                        or len(value.args) != 2
                        or not all(isinstance(x, ast.Constant) for x in value.args)
                    ):
                        return False
                    local.add(target.id)
                elif not scalar(child.value, local):
                    return False
            elif isinstance(child, ast.Expr) and isinstance(child.value, ast.Call):
                call = child.value
                name = ast.unparse(call.func)
                if call.keywords or len(call.args) != 3:
                    return False
                if name == "_metal_lane_put" and array_access(call.args, local):
                    continue
                if name != "tl.store" or not all(
                    scalar(x, local) for x in call.args[1:]
                ):
                    return False
                tensor = address(call.args[0], local)
                if tensor is None:
                    return False
                writes.add(tensor)
            elif not isinstance(child, ast.Pass):
                return False
        return True

    return (reads, writes) if block([node], set()) else None


def prove_repeated_read_peer(
    fn: DeviceFunction,
    renames: Mapping[str, str],
    node: ast.AST,
    reads: frozenset[str],
    writes: frozenset[str],
    addressed: frozenset[str],
) -> bool:
    """Only refine an inspectable pinned peer with one genuine tensor writer."""
    if len(writes) != 1:
        return False
    names = {
        arg.name: renames.get(arg.name, arg.name)
        for arg in fn.arguments
        if isinstance(arg, TensorArg)
    }
    args = {
        names[arg.name]: arg.fake_value
        for arg in fn.arguments
        if isinstance(arg, TensorArg)
    }
    if len(names) != len(args) or not (addressed | reads | writes) <= args.keys():
        return False
    if inspect_pinned_for(node, names) != (reads, writes):
        return False
    (writer,) = writes
    others = sorted(args.keys() - writes)
    # This loop stays pinned; each trip's true write may now be interleaved
    # with either stage's memory accesses on different names. Include every
    # direct tensor parameter, even a peer access not spelled as tl.load.
    for other in others:
        overlaps = lane_argument_pair_overlaps(args[writer], args[other])
        if overlaps is None:
            return False
        if overlaps:
            raise exc.InvalidConfig(
                f"repeated lane loop: {writer} overlaps {other} in memory; "
                "select a configuration without this lane split"
            )
    checks = cast("AliasChecks", fn.backend_state)
    for other in others:
        add_alias_check(checks, writer, other, strict=True)
    return True


def register_independent_buffers(
    fn: DeviceFunction, fn_def: ast.FunctionDef, disjoint: set[frozenset[str]]
) -> None:
    """A selected load can read a masked-off element. Preserve the wrapper's
    allocation proof at launch, including on Torch versions that cannot
    identify their allocator's buffers. A pointwise kernel writing a fresh
    output then needs no new launch guard."""
    if not disjoint or not any(
        (load := tl_load(node)) is not None and load_mask_other(load) is not None
        for node in ast.walk(fn_def)
    ):
        return
    renames = fn.variable_renames()
    tensors = {arg.name for arg in fn.arguments if isinstance(arg, TensorArg)}
    names = {renames.get(name, name): name for name in tensors}
    if len(names) != len(tensors):
        return
    independent = tuple(
        sorted(
            name
            for name, original in names.items()
            if all(
                frozenset((original, other)) in disjoint
                for other in tensors
                if other != original
            )
        )
    )
    if independent:
        fn.codegen.module_statements.append(
            statement_from_string(
                f"{INDEPENDENT_BUFFERS_PREFIX}{fn_def.name} = {independent!r}"
            )
        )


def register_repeated_stores(
    fn: DeviceFunction, fn_def: ast.FunctionDef, disjoint: set[frozenset[str]]
) -> None:
    """Check, at launch, each caller buffer that a device loop stores to
    inside a lane loop against the lane loop's other buffers.

    Lane placement may repeat a device loop whole once per lane, so one
    lane's stores come before the next lane's loads, where the tile program
    loads before it stores; the reorder holds only while those buffers do
    not overlap.  A binding whose overlap facts show a pair overlapping
    refuses the config, so a search over it picks another.  Placement
    emitted such loops unchecked, so the launch refuses a shown overlap
    and asks ``lane_fold.jam_lanes_into_loops`` to run the lanes in tile
    order on storage the allocator does not vouch for. Reads through
    the writer's own name are visible to the jam without a launch check
    (``lane_fold._needs_store_order``). See KNOWN_GAPS.md,
    ``metal-repeated-store-loop-unproven-storage``, for loops it cannot jam."""
    renames = fn.variable_renames()
    tensors = {
        arg.name: arg.fake_value for arg in fn.arguments if isinstance(arg, TensorArg)
    }
    names = {renames.get(name, name): name for name in tensors}
    checks = cast("AliasChecks", fn.backend_state)

    def bases(node: ast.AST, access: Callable[[ast.AST], ast.Call | None]) -> set[str]:
        found = set()
        for child in ast.walk(node):
            if (
                (call := access(child)) is not None
                and (base := pointer_base(call.args[0])) is not None
                and base in names
            ):
                found.add(names[base])
        return found

    def elements(node: ast.AST) -> set[str]:
        """The scalar tensors whose element ``node`` reads (``idx[0]``)."""
        return {
            names[base]
            for child in ast.walk(node)
            if (base := subscript_read(child)) is not None and base in names
        }

    for lane in ast.walk(fn_def):
        if not (isinstance(lane, ast.For) and is_lane_loop(lane)):
            continue
        stored = set().union(
            *(
                bases(loop, tl_store)
                for loop in ast.walk(lane)
                if isinstance(loop, (ast.For, ast.While)) and not is_lane_loop(loop)
            )
        )
        touched = bases(lane, tl_store) | bases(lane, tl_load) | elements(lane)
        for writer in sorted(stored):
            for other in sorted(touched - {writer}):
                if frozenset((writer, other)) in disjoint:
                    continue
                if lane_argument_pair_overlaps(tensors[writer], tensors[other]):
                    raise exc.InvalidConfig(
                        f"repeated lane loop: {writer} overlaps {other} in memory; "
                        "select a configuration that does not repeat this loop "
                        "once per lane"
                    )
                add_alias_check(checks, writer, other, strict=False)
