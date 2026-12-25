"""Independent vector-lane sums and single-use replicated CTA reductions.

These are selectable source transformations, after vector reduction hoisting.
They preserve the per-element expression and its casts, but reassociate sums.
``_PacketReductions`` owns the one lane-splitting emitter (per-lane partials,
expanded traversal, butterfly join); its three matchers admit a packet loop
(``split``), a carried-cache packet nest (``split_carried``) or, late in the
pipeline, a cached rolled traversal (``split_rolled``, driven by
:func:`split_rolled_vector_sums` under the ``_cute_rolled_*`` name prefix).
"""

from __future__ import annotations

import ast
from collections import Counter
from functools import cached_property
from typing import TYPE_CHECKING
from typing import TypeVar
from typing import cast

from ..ast_extension import ExtendedAST
from ..ast_extension import statement_from_string
from ..ast_read_writes import ReadWrites
from ._ast_pass_utils import _is_proven_relocatable_assignment
from ._ast_pass_utils import assigned_name
from ._ast_pass_utils import deep_clone
from ._ast_pass_utils import names_read
from ._ast_pass_utils import names_written
from ._ast_pass_utils import substitute_names
from .cache_policy_loads import _CUTE_CACHE_LOAD_HELPER_NAMES
from .packet_access import match_packet_access
from .prefetch_reduction_packets import _index_expression
from .reduce_call import ReduceScope

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Iterator
    from collections.abc import Mapping


_AST = TypeVar("_AST", bound=ast.AST)


def _clone(node: _AST) -> _AST:
    fields: dict[str, object] = {}
    for name, value in ast.iter_fields(node):
        if isinstance(value, ast.AST):
            fields[name] = _clone(value)
        elif isinstance(value, list):
            fields[name] = [
                _clone(item) if isinstance(item, ast.AST) else item for item in value
            ]
        else:
            fields[name] = value
    result = node.new(fields) if isinstance(node, ExtendedAST) else type(node)(**fields)
    assert isinstance(result, ast.AST)
    # Compiler annotations are outside Python's AST fields. Keep their identity,
    # including lane-loop markers consumed by later reduction passes.
    result.__dict__.update(
        {name: value for name, value in node.__dict__.items() if name not in fields}
    )
    return cast("_AST", ast.copy_location(result, node))


def _integer(node: ast.expr, constants: Mapping[str, object]) -> int | None:
    if isinstance(node, ast.Constant) and type(node.value) is int:
        return node.value
    if isinstance(node, ast.Name):
        value = constants.get(node.id)
        return value if type(value) is int else None
    if (
        isinstance(node, ast.Call)
        and ast.unparse(node.func) in ("cutlass.Int32", "cutlass.Int64")
        and len(node.args) == 1
        and not node.keywords
    ):
        return _integer(node.args[0], constants)
    return None


def _range_size(loop: ast.For, constants: Mapping[str, object]) -> int | None:
    call = loop.iter
    if not (
        isinstance(call, ast.Call)
        and ast.unparse(call.func) in ("range", "cutlass.range_constexpr")
        and 1 <= len(call.args) <= 3
        and not call.keywords
        and not loop.orelse
    ):
        return None
    args = [_integer(value, constants) for value in call.args]
    if any(value is None for value in args):
        return None
    start, stop, step = 0, args[0], 1
    if len(args) > 1:
        start, stop = args[:2]
    if len(args) > 2:
        step = args[2]
    assert start is not None and stop is not None and step is not None
    if step == 0:
        return None
    return len(range(start, stop, step))


def _float_zero(node: ast.expr) -> bool:
    return (
        isinstance(node, ast.Call)
        and ast.unparse(node.func) == "cutlass.Float32"
        and len(node.args) == 1
        and isinstance(node.args[0], ast.Constant)
        and type(node.args[0].value) in (int, float)
        and node.args[0].value == 0
        and not node.keywords
        and not ast.unparse(node.args[0]).startswith("-")
    )


_SCALAR_TYPES = frozenset(
    f"cutlass.{name}"
    for name in (
        "Float16",
        "BFloat16",
        "Float32",
        "Int32",
        "Uint16",
        "Uint32",
    )
)
_VECTOR_LOADS = frozenset({"cute.arch.load", *_CUTE_CACHE_LOAD_HELPER_NAMES})


def _pure_scalar(node: ast.expr, scalars: set[str], vectors: set[str]) -> bool:
    """Closed scalar grammar; vector roots are actual register-load results."""
    if isinstance(node, ast.Name):
        return node.id in scalars
    if isinstance(node, ast.Constant):
        return type(node.value) in (int, float)
    if isinstance(node, ast.BinOp):
        return (
            isinstance(
                node.op,
                (
                    ast.Add,
                    ast.Sub,
                    ast.Mult,
                    ast.Div,
                    ast.FloorDiv,
                    ast.Mod,
                    ast.BitAnd,
                    ast.BitOr,
                    ast.BitXor,
                    ast.LShift,
                    ast.RShift,
                ),
            )
            and _pure_scalar(node.left, scalars, vectors)
            and _pure_scalar(node.right, scalars, vectors)
        )
    if isinstance(node, ast.UnaryOp):
        return isinstance(node.op, (ast.UAdd, ast.USub, ast.Invert)) and _pure_scalar(
            node.operand, scalars, vectors
        )
    if isinstance(node, ast.Subscript):
        return (
            isinstance(node.value, ast.Name)
            and node.value.id in vectors
            and _pure_scalar(node.slice, scalars, set())
        )
    if not isinstance(node, ast.Call) or len(node.args) != 1 or node.keywords:
        return False
    if ast.unparse(node.func) in _SCALAR_TYPES:
        return _pure_scalar(node.args[0], scalars, vectors)
    return (
        isinstance(node.func, ast.Attribute)
        and node.func.attr == "bitcast"
        and ast.unparse(node.args[0]) in _SCALAR_TYPES
        and _pure_scalar(node.func.value, scalars, vectors)
    )


def _bounded_count(loop: ast.For, constants: Mapping[str, object]) -> int | None:
    """Exact nonnegative ranges whose induction arithmetic fits signed Int32."""
    call = loop.iter
    if not isinstance(call, ast.Call):
        return None
    values = [_integer(arg, constants) for arg in call.args]
    if any(value is None or not 0 <= value <= 2**31 - 1 for value in values):
        return None
    count = _range_size(loop, constants)
    if count is None:
        return None
    start = values[0] if len(values) > 1 else 0
    step = values[2] if len(values) == 3 else 1
    assert start is not None and step is not None
    return count if step > 0 and start + count * step <= 2**31 - 1 else None


def _private_raw_caches(
    body: list[ast.stmt], constants: Mapping[str, object]
) -> set[str]:
    module = ast.Module(body=body, type_ignores=[])
    parents = {
        child: parent
        for parent in ast.walk(module)
        for child in ast.iter_child_nodes(parent)
    }
    result: set[str] = set()
    for stmt in body:
        name = assigned_name(stmt)
        if name is None or not isinstance(stmt, ast.Assign):
            continue
        value = stmt.value
        if not (
            isinstance(value, ast.Call)
            and ast.unparse(value.func) == "cute.make_rmem_tensor"
            and len(value.args) == 2
            and not value.keywords
            and ast.unparse(value.args[1]) in {"cutlass.Uint16", "cutlass.Uint32"}
        ):
            continue
        size = _integer(value.args[0], constants)
        if size is None or not 1 <= size <= 128:
            continue
        # Direct register-root subscriptions only: no alias assignment, escape,
        # pointer extraction, rebinding, or hidden mutation through a helper.
        if all(
            (n is stmt.targets[0])
            or (
                isinstance(parents[n], ast.Subscript)
                and cast("ast.Subscript", parents[n]).value is n
            )
            for n in ast.walk(module)
            if isinstance(n, ast.Name) and n.id == name
        ):
            result.add(name)
    return result


def _packet_load(node: ast.expr, width: int, tensors: set[str]) -> bool:
    """An unhinted-keyword plain or L2-helper packet of ``width`` ``Uint16`` /
    ``Uint32`` lanes whose pointer is an index expression over ``tensors``."""
    access = match_packet_access(node)
    return (
        access is not None
        and access.kind in ("packet", "hinted_packet")
        and not access.keywords
        and _index_expression(access.pointer, tensors)
        and access.width == width
        and access.carrier in ("cutlass.Uint16", "cutlass.Uint32")
    )


def _boolean(node: ast.expr, booleans: set[str], scalars: set[str]) -> bool:
    if isinstance(node, ast.Name):
        return node.id in booleans
    if isinstance(node, ast.Compare):
        return all(
            isinstance(op, (ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.Eq, ast.NotEq))
            for op in node.ops
        ) and all(
            _pure_scalar(x, scalars, set()) for x in (node.left, *node.comparators)
        )
    if isinstance(node, ast.BoolOp):
        return isinstance(node.op, (ast.And, ast.Or)) and all(
            _boolean(x, booleans, scalars) for x in node.values
        )
    return (
        isinstance(node, ast.UnaryOp)
        and isinstance(node.op, ast.Not)
        and _boolean(node.operand, booleans, scalars)
    )


def _packet_scalar(
    node: ast.expr, scalars: set[str], vectors: set[str], booleans: set[str]
) -> bool:
    if _pure_scalar(node, scalars, vectors):
        return True
    if not (
        isinstance(node, ast.IfExp)
        and _boolean(node.test, booleans, scalars)
        and _pure_scalar(node.body, scalars, vectors)
    ):
        return False
    zero = node.orelse
    if not (
        isinstance(zero, ast.Call)
        and ast.unparse(zero.func)
        in {"cutlass.Float16", "cutlass.BFloat16", "cutlass.Float32"}
        and len(zero.args) == 1
        and not zero.keywords
        and isinstance(zero.args[0], ast.Constant)
        and type(zero.args[0].value) in (int, float)
        and zero.args[0].value == 0
        and not ast.unparse(zero.args[0]).startswith("-")
    ):
        return False
    # Keep the existing typed-zero selection. Do not speculate the register
    # conversion, erase a mask, or reinterpret padded raw-cache contents.
    body = node.body
    return isinstance(body, ast.Call) and (
        (
            ast.dump(body.func) == ast.dump(zero.func)
            and len(body.args) == 1
            and not body.keywords
        )
        or (
            isinstance(body.func, ast.Attribute)
            and body.func.attr == "bitcast"
            and len(body.args) == 1
            and not body.keywords
            and ast.dump(body.args[0]) == ast.dump(zero.func)
        )
    )


def _parsed_statement(source: str) -> ast.stmt:
    return ast.parse(source).body[0]


class _PacketReductions:
    def __init__(
        self,
        body: list[ast.stmt],
        constants: Mapping[str, object],
        thread_block_dims: tuple[int, int, int] | None,
        *,
        prefix: str = "_helion_packet",
        statement: Callable[[str], ast.stmt] = statement_from_string,
    ) -> None:
        self.body = body
        self.constants = constants
        self.thread_block_dims = thread_block_dims
        self.prefix = prefix
        self.statement = statement
        self.names = {
            node.id
            for stmt in body
            for node in ast.walk(stmt)
            if isinstance(node, ast.Name)
        }
        self.counter = 0
        self.read_counts = Counter(
            node.id
            for stmt in body
            for node in ast.walk(stmt)
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)
        )

    @cached_property
    def rolled_reads(self) -> Mapping[str, int]:
        """``ReadWrites`` read counts of the body as the rolled matcher saw it."""
        return ReadWrites.from_ast(ast.Module(body=self.body, type_ignores=[])).reads

    def fresh(self, suffix: str) -> str:
        while True:
            value = f"{self.prefix}_{suffix}_{self.counter}"
            self.counter += 1
            if value not in self.names:
                self.names.add(value)
                return value

    def lanes(
        self,
        leaf: list[ast.stmt],
        lane: str,
        accumulator: str,
        partials: list[str],
    ) -> list[ast.stmt]:
        """One clone of the leaf body per lane: the lane index becomes that
        constant and the accumulator the lane's own partial."""
        result: list[ast.stmt] = []
        for index, name in enumerate(partials):
            replacements: dict[str, ast.expr] = {
                lane: ast.Constant(index),
                accumulator: ast.Name(id=name, ctx=ast.Load()),
            }
            result.extend(
                substitute_names(
                    _clone(stmt),
                    replacements,
                    clone=_clone,
                    loads_only=False,
                    keep_ctx=True,
                )
                for stmt in leaf
            )
        return result

    def combine(
        self, accumulator: str, partials: list[str], traversal: ast.stmt
    ) -> list[ast.stmt]:
        """Zeroed partials, the expanded traversal, a butterfly join of the
        partials and the final assignment back to the accumulator."""
        result = [self.statement(f"{name} = cutlass.Float32(0)") for name in partials]
        result.append(traversal)
        # Butterfly halves give (0+2)+(1+3) for a four-lane vector.
        while len(partials) > 1:
            half = len(partials) // 2
            combined = []
            for index in range(half):
                name = self.fresh("join")
                result.append(
                    self.statement(
                        f"{name} = {partials[index]} + {partials[index + half]}"
                    )
                )
                combined.append(name)
            partials = combined
        result.append(self.statement(f"{accumulator} = {partials[0]}"))
        return result

    def split(self, init: ast.stmt, outer: ast.For) -> list[ast.stmt] | None:
        accumulator = assigned_name(init)
        if not (
            accumulator is not None
            and isinstance(init, ast.Assign)
            and _float_zero(init.value)
            and outer.body
            and isinstance(outer.body[-1], ast.For)
        ):
            return None
        inner = outer.body[-1]
        if not isinstance(inner.target, ast.Name) or not isinstance(
            outer.target, ast.Name
        ):
            return None
        if accumulator in (inner.target.id, outer.target.id):
            return None
        inner_reads = sum(
            isinstance(node, ast.Name)
            and isinstance(node.ctx, ast.Load)
            and node.id == inner.target.id
            for node in ast.walk(inner)
        )
        if self.read_counts[inner.target.id] != inner_reads:
            return None
        width = _range_size(inner, self.constants)
        outer_size = _range_size(outer, self.constants)
        if width not in (2, 4, 8) or outer_size is None or not 1 <= outer_size <= 16:
            return None
        if not (
            isinstance(inner.iter, ast.Call)
            and ast.unparse(inner.iter.func) == "cutlass.range_constexpr"
            and len(inner.iter.args) == 1
            and isinstance(outer.iter, ast.Call)
            and len(outer.iter.args) == 1
            and isinstance(outer.iter.args[0], ast.Constant)
            and all(assigned_name(stmt) is not None for stmt in outer.body[:-1])
        ):
            return None
        prefix = ast.Module(body=outer.body[:-1], type_ignores=[])
        vectors: set[str] = set()
        for stmt in outer.body[:-1]:
            name = assigned_name(stmt)
            assert name is not None and isinstance(stmt, ast.Assign)
            vectors.discard(name)
            if (
                isinstance(stmt.value, ast.Call)
                and ast.unparse(stmt.value.func) in _VECTOR_LOADS
            ):
                vectors.add(name)
        scalars = {accumulator, inner.target.id, outer.target.id}
        for stmt in inner.body:
            name = assigned_name(stmt)
            if (
                name is None
                or not isinstance(stmt, ast.Assign)
                or not _pure_scalar(stmt.value, scalars, vectors)
            ):
                return None
            scalars.add(name)
            vectors.discard(name)
        if any(
            isinstance(node, ast.Name) and node.id == accumulator
            for node in ast.walk(prefix)
        ):
            return None
        writes = [stmt for stmt in inner.body if assigned_name(stmt) == accumulator]
        if len(writes) != 1 or writes[0] is not inner.body[-1]:
            return None
        update = writes[0]
        assert isinstance(update, ast.Assign)
        rhs = update.value
        if not (
            isinstance(rhs, ast.BinOp)
            and isinstance(rhs.op, ast.Add)
            and isinstance(rhs.left, ast.Name)
            and rhs.left.id == accumulator
            and accumulator not in names_read(rhs.right)
            and all(accumulator not in names_read(stmt) for stmt in inner.body[:-1])
        ):
            return None
        # No other loop-carried value may depend on the inner traversal order.
        local_names = {assigned_name(stmt) for stmt in inner.body[:-1]}
        if names_read(prefix) & (local_names | {inner.target.id}):
            return None
        if any(assigned_name(stmt) == inner.target.id for stmt in outer.body[:-1]):
            return None
        if inner.target.id in local_names or (
            isinstance(outer.target, ast.Name) and outer.target.id in local_names
        ):
            return None
        assigned: set[str] = set()
        for stmt in inner.body[:-1]:
            name = assigned_name(stmt)
            assert name is not None
            if (names_read(stmt) & local_names) - assigned:
                return None
            assigned.add(name)
        if (names_read(rhs.right) & local_names) - assigned:
            return None
        partials = [self.fresh("sum") for _ in range(width)]
        transformed = _clone(outer)
        transformed.iter = _clone(outer.iter)
        assert isinstance(transformed.iter, ast.Call)
        transformed.iter.func = ast.parse("cutlass.range_constexpr", mode="eval").body
        transformed.body = [
            *(_clone(stmt) for stmt in outer.body[:-1]),
            *self.lanes(inner.body, inner.target.id, accumulator, partials),
        ]
        return self.combine(accumulator, partials, transformed)

    def split_carried(self, init: ast.stmt, outer: ast.For) -> list[ast.stmt] | None:
        """Split only the scalar packet traversal; preserve carried-cache order.

        This deliberately leaves serial/packet headers and all memory operations
        in place. Only the opted-in FP32 summation tree changes. At most eight
        new FP32 register slots are used, independently of the retained cache.
        """
        accumulator = assigned_name(init)
        if not (
            accumulator and isinstance(init, ast.Assign) and _float_zero(init.value)
        ):
            return None
        module = ast.Module(body=self.body, type_ignores=[])
        writes = Counter(
            n.id
            for n in ast.walk(module)
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)
        )
        if set(writes) & ({"cute", "cutlass", "ir", "range"} | set(_VECTOR_LOADS)):
            return None
        constants = {k: v for k, v in self.constants.items() if not writes[k]}
        wrappers: list[ast.For] = []
        loop = outer
        packets = 1
        while not (
            isinstance(loop.iter, ast.Call)
            and ast.unparse(loop.iter.func) == "cutlass.range_constexpr"
        ):
            count = _bounded_count(loop, constants)
            if count is None or not 1 <= count <= 16 or len(wrappers) == 2:
                return None
            packets *= count
            if packets > 64 or not loop.body or not isinstance(loop.body[-1], ast.For):
                return None
            wrappers.append(loop)
            loop = loop.body[-1]
        inner = loop
        width = _bounded_count(inner, constants)
        if not (
            wrappers
            and width in (2, 4, 8)
            and isinstance(inner.iter, ast.Call)
            and len(inner.iter.args) == 1
        ):
            return None
        loops = [*wrappers, inner]
        if not all(isinstance(x.target, ast.Name) for x in loops):
            return None
        coordinates = [cast("ast.Name", x.target).id for x in loops]
        if len(set(coordinates)) != len(coordinates) or accumulator in coordinates:
            return None
        # The expanded traversal no longer assigns its induction variable.
        lane = coordinates[-1]
        reads = Counter(
            n.id
            for n in ast.walk(inner)
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)
        )
        if reads[lane] != self.read_counts[lane]:
            return None
        prefixes = [stmt for wrapper in wrappers for stmt in wrapper.body[:-1]]
        if any(accumulator in names_read(stmt) for stmt in prefixes):
            return None
        cache_roots = _private_raw_caches(self.body, constants)
        tensors = {
            n.value.id
            for n in ast.walk(outer)
            if isinstance(n, ast.Attribute)
            and n.attr == "iterator"
            and isinstance(n.value, ast.Name)
        }
        prefix_names = {
            name for stmt in prefixes if (name := assigned_name(stmt)) is not None
        }
        if accumulator in prefix_names:
            return None
        leaf_names = {
            name for stmt in inner.body if (name := assigned_name(stmt)) is not None
        }
        locals_ = leaf_names - {accumulator}
        if locals_ & (prefix_names | set(coordinates)) or prefix_names & set(
            coordinates
        ):
            return None
        if any(self.read_counts[name] != reads[name] for name in locals_):
            return None
        scalars = set(coordinates)
        booleans: set[str] = set()
        vectors: set[str] = set()
        assigned: set[str] = set()
        for stmt in prefixes:
            if not isinstance(stmt, ast.Assign) or len(stmt.targets) != 1:
                return None
            if (names_read(stmt.value) & (prefix_names | locals_)) - assigned:
                return None
            name = assigned_name(stmt)
            if name is None:
                target = stmt.targets[0]
                if not (
                    isinstance(target, ast.Subscript)
                    and isinstance(target.value, ast.Name)
                    and target.value.id in cache_roots
                    and not (
                        (names_read(target.slice) & (prefix_names | locals_)) - assigned
                    )
                    and _index_expression(target.slice, set())
                    and _pure_scalar(stmt.value, scalars, vectors)
                ):
                    return None
                continue
            vectors.discard(name)
            booleans.discard(name)
            scalars.discard(name)
            if _packet_load(stmt.value, width, tensors):
                vectors.add(name)
            elif _index_expression(stmt.value, tensors):
                if _boolean(stmt.value, booleans, scalars):
                    booleans.add(name)
                scalars.add(name)
            else:
                return None
            assigned.add(name)
        if not inner.body or any(
            not isinstance(stmt, ast.Assign) or assigned_name(stmt) is None
            for stmt in inner.body
        ):
            return None
        updates = [stmt for stmt in inner.body if assigned_name(stmt) == accumulator]
        if len(updates) != 1 or updates[0] is not inner.body[-1]:
            return None
        update = cast("ast.Assign", updates[0])
        rhs = update.value
        if not (
            isinstance(rhs, ast.BinOp)
            and isinstance(rhs.op, ast.Add)
            and isinstance(rhs.left, ast.Name)
            and rhs.left.id == accumulator
            and isinstance(rhs.right, ast.Call)
            and ast.unparse(rhs.right.func) == "cutlass.Float32"
            and len(rhs.right.args) == 1
            and not rhs.right.keywords
        ):
            return None
        assigned.clear()
        for stmt in inner.body[:-1]:
            assert isinstance(stmt, ast.Assign)
            name = assigned_name(stmt)
            assert name is not None
            if (
                accumulator in names_read(stmt)
                or ((names_read(stmt.value) & locals_) - assigned)
                or not _packet_scalar(stmt.value, scalars, vectors, booleans)
            ):
                return None
            scalars.add(name)
            assigned.add(name)
        if (
            accumulator in names_read(rhs.right)
            or ((names_read(rhs.right) & locals_) - assigned)
            or not _packet_scalar(rhs.right, scalars, vectors, booleans)
        ):
            return None
        partials = [self.fresh("sum") for _ in range(width)]
        transformed = _clone(outer)
        packet = transformed
        for _ in wrappers[1:]:
            packet = cast("ast.For", packet.body[-1])
        packet.body.pop()
        packet.body.extend(self.lanes(inner.body, lane, accumulator, partials))
        return self.combine(accumulator, partials, transformed)

    def split_rolled(self, init: ast.stmt, outer: ast.For) -> list[ast.stmt] | None:
        """Split the innermost ``range_constexpr`` traversal of a rolled nest.

        Unlike ``split`` this admits any wrapper depth and only proven
        relocatable assignments (loads included) around the one accumulator
        fold; the outer loops keep their iterators and the rolled statements
        their nodes (the innermost traversal is replaced in place).
        """
        if not (
            isinstance(init, ast.Assign)
            and len(init.targets) == 1
            and isinstance(init.targets[0], ast.Name)
            and _float_zero(init.value)
            and not outer.orelse
        ):
            return None
        accumulator = init.targets[0].id
        updates: list[ast.Assign] = []
        leaves: list[ast.For] = []

        def visit(statements: list[ast.stmt], owner: ast.For) -> bool:
            for statement in statements:
                if isinstance(statement, ast.For):
                    if statement.orelse or not visit(statement.body, statement):
                        return False
                elif (
                    isinstance(statement, ast.Assign)
                    and len(statement.targets) == 1
                    and isinstance(statement.targets[0], ast.Name)
                    and _is_proven_relocatable_assignment(statement, allow_load=True)
                ):
                    if statement.targets[0].id == accumulator:
                        value = statement.value
                        if not (
                            isinstance(value, ast.BinOp)
                            and isinstance(value.op, ast.Add)
                            and isinstance(value.left, ast.Name)
                            and value.left.id == accumulator
                            and accumulator
                            not in ReadWrites.from_ast(value.right).reads
                            and statement is owner.body[-1]
                        ):
                            return False
                        updates.append(statement)
                        leaves.append(owner)
                    elif (
                        statement.targets[0].id
                        in ReadWrites.from_ast(statement.value).reads
                    ):
                        return False
                elif not isinstance(statement, ast.Pass):
                    return False
            return True

        if not visit(outer.body, outer) or len(updates) != 1:
            return None
        inner = leaves[0]
        iterator = inner.iter
        if not (
            inner is not outer
            and isinstance(inner.target, ast.Name)
            and isinstance(iterator, ast.Call)
            and ast.unparse(iterator.func) == "cutlass.range_constexpr"
            and len(iterator.args) == 1
            and isinstance(iterator.args[0], ast.Constant)
            and iterator.args[0].value in (2, 4, 8, 16)
        ):
            return None
        width = iterator.args[0].value
        inner_reads = ReadWrites.from_ast(inner).reads[inner.target.id]
        if self.rolled_reads[inner.target.id] != inner_reads:
            return None
        if ReadWrites.from_ast(outer).reads[accumulator] != 1:
            return None
        locals_ = {
            statement.targets[0].id
            for statement in inner.body
            if isinstance(statement, ast.Assign)
            and len(statement.targets) == 1
            and isinstance(statement.targets[0], ast.Name)
            and statement.targets[0].id != accumulator
        }
        assigned: set[str] = set()
        for statement in inner.body:
            if not isinstance(statement, ast.Assign):
                return None
            if (set(ReadWrites.from_ast(statement.value).reads) & locals_) - assigned:
                return None
            assigned.update(
                target.id
                for target in statement.targets
                if isinstance(target, ast.Name)
            )
        outside = [
            node
            for node in ast.walk(outer)
            if isinstance(node, ast.Name)
            and isinstance(node.ctx, ast.Load)
            and node.id in locals_
        ]
        internal = {
            id(node)
            for node in ast.walk(inner)
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)
        }
        if any(id(node) not in internal for node in outside):
            return None
        partials = [self.fresh("sum") for _ in range(width)]
        replacement = self.lanes(inner.body, inner.target.id, accumulator, partials)

        class Replace(ast.NodeTransformer):
            def visit_For(self, node: ast.For) -> ast.AST | list[ast.stmt]:
                if node is inner:
                    return replacement
                return self.generic_visit(node)

        # Replacements are built from clones; the source loop owns the same
        # nodes until this successful proof replaces the innermost traversal.
        changed = Replace().visit(outer)
        assert isinstance(changed, ast.For)
        return self.combine(accumulator, partials, changed)

    def replicate(
        self, stmt: ast.stmt, prefix: list[ast.stmt]
    ) -> list[ast.stmt] | None:
        target = assigned_name(stmt)
        if target is None or not isinstance(stmt, ast.Assign):
            return None
        call = stmt.value
        if not (
            isinstance(call, ast.Call)
            and isinstance(call.func, ast.Name)
            and call.func.id == ReduceScope.SHARED_TWO_STAGE.value
            and len(call.args) == 6
            and isinstance(call.args[1], ast.Constant)
            and call.args[1].value == "sum"
            and _float_zero(call.args[2])
            and self.thread_block_dims is not None
            and len(call.keywords) == 3
        ):
            return None
        kwargs = {kw.arg: _integer(kw.value, self.constants) for kw in call.keywords}
        span = kwargs.get("group_span")
        if not (
            set(kwargs) == {"pre", "group_span", "group_count"}
            and kwargs["pre"] == kwargs["group_count"] == 1
            and span in (64, 128, 256, 512, 1024)
            and self.thread_block_dims == (span, 1, 1)
        ):
            return None
        # The subgroup shuffle is over physical lanes. The old helper also
        # accepts logical lane coordinates, which need not preserve its new
        # subgroup partitions. Require the canonical, dominating full-CTA
        # coordinate assignments emitted by the reduction lowering.
        coordinates = call.args[3:]
        if len(prefix) < 3 or not all(isinstance(arg, ast.Name) for arg in coordinates):
            return None
        names = [ast.unparse(arg) for arg in coordinates]
        if len(set(names)) != 3:
            return None
        expected = ast.parse(
            f"{names[0]} = cutlass.Int32(cute.arch.thread_idx()[0])\n"
            f"{names[1]} = {names[0]} % {span}\n"
            f"{names[2]} = {names[1]} % 1\n"
        ).body
        if any(
            ast.dump(old) != ast.dump(new)
            for old, new in zip(prefix[-3:], expected, strict=True)
        ):
            return None
        warps = span // 32
        lane = ast.unparse(call.args[3])
        value = ast.unparse(call.args[0])
        partial, pointer, shared, reloaded = [
            self.fresh(s) for s in ("warp", "ptr", "smem", "reload")
        ]
        return ast.parse(
            f"{partial} = cute.arch.warp_reduction_sum({value}, threads_in_group=32)\n"
            f"{pointer} = cute.arch.alloc_smem(cutlass.Float32, {warps})\n"
            f"{shared} = cute.make_tensor({pointer}, ({warps},))\n"
            f"if ({lane}) % 32 == 0:\n"
            f"    {shared}[({lane}) // 32] = {partial}\n"
            "cute.arch.sync_threads()\n"
            f"{reloaded} = {shared}[({lane}) % {warps}]\n"
            f"{target} = cute.arch.warp_reduction_sum({reloaded}, threads_in_group={warps})\n"
        ).body

    def unroll(self, loop: ast.For) -> None:
        size = _range_size(loop, self.constants)
        if (
            size is None
            or not 1 <= size <= 16
            or not isinstance(loop.iter, ast.Call)
            or ast.unparse(loop.iter.func) != "range"
        ):
            return
        if not any(
            isinstance(stmt, ast.For)
            and isinstance(stmt.iter, ast.Call)
            and ast.unparse(stmt.iter.func) == "cutlass.range_constexpr"
            for stmt in loop.body
        ):
            return
        # Only straight-line vector load/compute/store packet loops. In
        # particular, do not unroll scalar MMA or synchronization protocols.
        calls = (
            _VECTOR_LOADS
            | _SCALAR_TYPES
            | {
                "ir.VectorType.get",
                "cute.arch.thread_idx",
                "cutlass.range_constexpr",
                "_cute_store_u8_vec",
                "_cute_store_u16_vec",
                "_cute_store_u32_vec",
                "_cute_store_u64_vec",
                "_cute_store_fp8e4m3fn_vec",
                "_cute_store_fp8e5m2_vec",
            }
        )
        for stmt in loop.body:
            for node in ast.walk(stmt):
                if isinstance(
                    node, (ast.If, ast.While, ast.Break, ast.Continue, ast.Return)
                ):
                    return
                if isinstance(node, ast.Call) and ast.unparse(node.func) not in calls:
                    if not isinstance(
                        node.func, ast.Attribute
                    ) or node.func.attr not in ("bitcast", "append"):
                        return
        loop.iter.func = ast.parse("cutlass.range_constexpr", mode="eval").body

    def block(
        self,
        body: list[ast.stmt],
        *,
        once: bool,
        split: bool,
        replicate: bool,
        unroll: bool,
    ) -> list[ast.stmt]:
        result: list[ast.stmt] = []
        for original in body:
            stmt = _clone(original)
            if isinstance(stmt, ast.For):
                if split and result:
                    changed = self.split(result[-1], stmt)
                    if changed is None:
                        changed = self.split_carried(result[-1], stmt)
                    if changed is not None:
                        result.pop()
                        result.extend(changed)
                        continue
                stmt.body = self.block(
                    stmt.body,
                    once=once and _range_size(stmt, self.constants) == 1,
                    split=split,
                    replicate=replicate,
                    unroll=unroll,
                )
                if unroll:
                    self.unroll(stmt)
            # Branches/while loops are deliberately not entered. A new CTA
            # barrier needs convergence and a proof of no shared-slot reuse.
            if once and replicate:
                changed = self.replicate(stmt, result)
                if changed is not None:
                    result.extend(changed)
                    continue
            result.append(stmt)
        return result


def _rolled_sums(body: list[ast.stmt]) -> _PacketReductions:
    """The splitter ``split_rolled_vector_sums`` runs over ``body``, which
    ``splits_rolled_sum`` asks the same way."""
    return _PacketReductions(
        body, {}, None, prefix="_cute_rolled", statement=_parsed_statement
    )


def splits_rolled_sum(previous: ast.stmt | None, loop: ast.For) -> bool:
    """Whether ``split_rolled_vector_sums`` may split the rolled sum ``loop``
    accumulates after ``previous``, as the two statements stand (tried on
    copies; the reads it counts are those two statements' alone, so this may
    say yes where the whole body then says no, never the other way around)."""
    if previous is None:
        return False
    init, outer = deep_clone(previous), deep_clone(loop)
    return _rolled_sums([init, outer]).split_rolled(init, outer) is not None


def rolled_sums_split_after(
    body: list[ast.stmt], prove: Callable[[list[ast.stmt]], list[ast.stmt]]
) -> Callable[[ast.stmt | None, ast.For], bool]:
    """Whether ``split_rolled_vector_sums`` may split a loop of ``body``, at
    any depth, once ``prove`` has rewritten ``body`` as the bounds proofs
    will before the split runs: a guard or select they remove can make a
    sum splittable (the matcher refuses an ``if``), and a guard they inline
    can lift a sum to the top level.  Asked of a copy of ``body``."""
    copies = [deep_clone(statement) for statement in body]
    # The proofs rewrite loops in place, so each copy stays its loop's.
    originals = {
        id(copy): original
        for original, copy in zip(_walk(body), _walk(copies), strict=True)
        if isinstance(original, ast.For)
    }
    proven = prove(copies)
    split = {
        id(originals[id(loop)])
        for zero, loop in _rolled_sum_candidates(proven)
        if id(loop) in originals and splits_rolled_sum(zero, loop)
    }
    return lambda previous, loop: id(loop) in split


def _walk(body: list[ast.stmt]) -> Iterator[ast.AST]:
    return ast.walk(ast.Module(body=body, type_ignores=[]))


def _zero_before_loop(statements: list[ast.stmt]) -> int | None:
    """The index of the zero that a loop behind ``statements`` adds to.

    ``pipeline_inner_loads`` puts the first load of the loop between the two::

        acc = cutlass.Float32(0)
        _pipe_load_0 = cute.arch.load(...)
        for roffset in range(...):
            values = _pipe_load_0
            _pipe_load_0 = cute.arch.load(...)
            for lane in cutlass.range_constexpr(8):
                acc = acc + cutlass.Float32(values[lane])
    """
    touched: set[str] = set()
    for index in reversed(range(len(statements))):
        statement = statements[index]
        if not _is_proven_relocatable_assignment(statement, allow_load=True):
            return None
        assert isinstance(statement, ast.Assign)
        if _float_zero(statement.value):
            return None if assigned_name(statement) in touched else index
        touched.update(names_read(statement), names_written(statement))
    return None


def _rolled_sum_candidates(
    body: list[ast.stmt],
) -> Iterator[tuple[ast.stmt, ast.For]]:
    """Each loop of ``body`` behind the zero of an accumulator, with that zero,
    also inside a loop over the rows of a tile."""
    for index, statement in enumerate(body):
        if isinstance(statement, ast.For):
            zero = _zero_before_loop(body[:index])
            if zero is not None:
                yield body[zero], statement
            yield from _rolled_sum_candidates(statement.body)


def split_rolled_vector_sums(body: list[ast.stmt]) -> list[ast.stmt]:
    """Independent FP32 sums across a cached rolled vector traversal.

    Each loop nest behind the zero of its accumulator
    (``_rolled_sum_candidates``) is offered to
    ``_PacketReductions.split_rolled``.  Fresh names use the
    ``_cute_rolled_*`` prefix and plain parsed statements.
    """
    reductions = _rolled_sums(body)

    def split(statements: list[ast.stmt]) -> list[ast.stmt]:
        result: list[ast.stmt] = []
        for statement in statements:
            if isinstance(statement, ast.For):
                zero = _zero_before_loop(result)
                if zero is not None:
                    replacement = reductions.split_rolled(result[zero], statement)
                    if replacement is not None:
                        del result[zero]
                        result.extend(replacement)
                        continue
                statement.body = split(statement.body)
            result.append(statement)
        return result

    return split(body)


def optimize_vector_reductions(
    body: list[ast.stmt],
    constants: Mapping[str, object],
    *,
    thread_block_dims: tuple[int, int, int] | None,
    independent_accumulators: bool,
    replicated_single_use: bool,
    unroll_packets: bool = False,
) -> list[ast.stmt]:
    if (
        not independent_accumulators
        and not replicated_single_use
        and not unroll_packets
    ):
        return body
    result = _PacketReductions(body, constants, thread_block_dims).block(
        body,
        once=True,
        split=independent_accumulators,
        replicate=replicated_single_use,
        unroll=unroll_packets,
    )
    for stmt in result:
        ast.fix_missing_locations(stmt)
    return result
