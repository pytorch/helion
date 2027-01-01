from __future__ import annotations

import ast
import builtins
from collections import Counter
import contextlib
import copy
import dataclasses
import functools
import inspect
import itertools
import sys
import types
from typing import TYPE_CHECKING
from typing import Literal
from typing import NoReturn
from typing import Protocol
from typing import cast

import sympy
import torch
from torch._dispatch.python import enable_python_dispatcher
from torch._dynamo.convert_frame import compile_lock
from torch._dynamo.source import TensorProperty
from torch._dynamo.source import TensorPropertySource
from torch.utils._pytree import tree_leaves

from .. import exc
from .. import language as language_module
from ..autotuner.config_fragment import _BUILTIN_TUNABLE_FRAGMENTS
from ..language._decorators import get_device_func_replacement
from ..language._decorators import is_api_func
from ..language.tile_proxy import Tile
from ..runtime.kernel import Kernel
from ..runtime.kernel import _endless_argument_error
from .ast_extension import ExtendedAST
from .ast_extension import LoopType
from .ast_extension import checked_call_keyword
from .ast_extension import create
from .ast_read_writes import _TENSOR_METADATA_ATTRIBUTES
from .ast_read_writes import _carries_a_value
from .ast_read_writes import _ReadWriteVisitor
from .ast_read_writes import binding_names
from .ast_read_writes import target_names
from .compile_environment import CompileEnvironment
from .compile_environment import FixedBlockSizeSource
from .compile_environment import _symint_free_symbols
from .compile_environment import shape_env_var_hints
from .compile_environment import warning
from .fragment_comparison import guard_fragment_comparison
from .fragment_comparison import guard_fragment_sequence_equality
from .fragment_membership import guard_fragment_membership
from .host_range import materialize_host_reads
from .host_range import observe_shape_only_arange
from .host_range import range_scalar_needs_observation
from .host_range import shape_only_range_calls
from .output_header import library_imports
from .scalar_expressions import preserve_float_operations
from .source_location import current_location
from .static_loop_unroller import StaticLoopUnroller
from .static_loop_unroller import copy_static_tree
from .static_loop_unroller import prepare_counted_while_steps
from .static_loop_unroller import prepare_static_steps
from .static_loop_unroller import static_step
from .tensor_utils import patch_tensor_factories
from .type_info import BarrierResultType
from .type_info import BlockSizeType
from .type_info import CallableType
from .type_info import CollectionType
from .type_info import DictType
from .type_info import GeneratorType
from .type_info import IterType
from .type_info import LiteralType
from .type_info import NestedFunctionType
from .type_info import NoType
from .type_info import NumericType
from .type_info import PdlResultType
from .type_info import SequenceType
from .type_info import SliceType
from .type_info import StackTensorType
from .type_info import StringType
from .type_info import SymBoolType
from .type_info import SymFloatType
from .type_info import SymIntType
from .type_info import TensorAttributeType
from .type_info import TensorType
from .type_info import TileIndexType
from .type_info import TypeInfo
from .type_info import _eval_binary
from .type_info import _eval_compare
from .type_info import _guard_host_membership_protocol
from .type_info import _has_untraced_host_protocol
from .type_info import _is_discarded_host_result
from .type_info import _is_known_host_format_value
from .type_info import _is_size_backed_float
from .type_info import _register_host_operator_allocation
from .type_info import _reject_untraced_host_protocol
from .type_info import _TensorWrites
from .type_info import _track_host_storage_effects
from .type_info import specialize_quotient
from .type_info import storage_offset_receiver
from .variable_origin import ArgumentOrigin
from .variable_origin import AttributeOrigin
from .variable_origin import BuiltinOrigin
from .variable_origin import CollectionLengthOrigin
from .variable_origin import DeviceOrigin
from .variable_origin import GetItemOrigin
from .variable_origin import GlobalOrigin
from .variable_origin import NameOrigin
from .variable_origin import Origin
from .variable_origin import SourceOrigin
from .variable_origin import TensorStorageOffsetOrigin

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Iterable
    from collections.abc import Iterator

    from ..language._decorators import APIFunc
    from .host_function import HostFunction

    class _VisitMethod(Protocol):
        @staticmethod
        def __call__(self: object, node: ast.AST) -> TypeInfo: ...


class Scope:
    def get(self, name: str) -> TypeInfo:
        raise NotImplementedError

    def set(self, name: str, type_info: TypeInfo) -> NoReturn:
        raise NotImplementedError


@dataclasses.dataclass
class GlobalScope(Scope):
    function: HostFunction
    cache: dict[str, TypeInfo] = dataclasses.field(default_factory=dict)

    def get(self, name: str) -> TypeInfo:
        if name not in self.cache:
            self.cache[name] = self._get(name)
        return self.cache[name]

    def _get(self, name: str) -> TypeInfo:
        try:
            # pyrefly: ignore [missing-attribute]
            value = self.function.fn.__globals__[name]
        except KeyError:
            if hasattr(builtins, name):
                value = getattr(builtins, name)
                origin = BuiltinOrigin(name=name, function=self.function)
            else:
                raise exc.UndefinedVariable(name) from None
        else:
            if value is language_module:
                origin = GlobalOrigin(name="hl", function=self.function)
                return TypeInfo.from_example(value, origin)
            if name in library_imports:
                origin = GlobalOrigin(name=name, function=self.function)
                return TypeInfo.from_example(value, origin)

            origin = self.function.global_scope_origin(name)
            if isinstance(value, Kernel):
                return TypeInfo.from_example(value, origin)
            if not isinstance(
                value,
                (types.ModuleType, types.FunctionType, types.BuiltinFunctionType),
            ):
                value = self.function.register_fake(value, origin)
        return TypeInfo.from_example(value, origin)

    def set(self, name: str, type_info: TypeInfo) -> NoReturn:
        raise AssertionError("Cannot set in global scope")


@dataclasses.dataclass
class LocalScope(Scope):
    parent: Scope
    variables: dict[str, TypeInfo] = dataclasses.field(default_factory=dict)
    # Functions and comprehension targets hide outer bindings.
    local_names: frozenset[str] = frozenset()

    def get(self, name: str) -> TypeInfo:
        if name in self.variables:
            return self.variables[name]
        if name in self.local_names:
            raise exc.UndefinedVariable(name)
        return self.parent.get(name)

    def maybe_get(self, name: str) -> TypeInfo | None:
        if name in self.local_names:
            # A fresh comprehension target has no previous value. Avoid
            # formatting an UndefinedVariable for each element.
            return self.variables.get(name)
        try:
            return self.get(name)
        except exc.UndefinedVariable:
            return None

    # pyrefly: ignore [bad-override]
    def set(self, name: str, type_info: TypeInfo) -> None:
        self.variables[name] = type_info

    def merge(self, other: LocalScope | dict[str, TypeInfo]) -> LocalScope:
        if isinstance(other, LocalScope):
            other = other.variables
        for k, v in other.items():
            if k in self.variables:
                existing = self.variables[k]
                merged = existing.merge(v, var_name=k)
                self.variables[k] = merged
            else:
                self.variables[k] = v
        return self

    def merge_if_else(
        self, true_scope: LocalScope, false_scope: LocalScope
    ) -> LocalScope:
        true = {**true_scope.variables}
        false = {**false_scope.variables}
        both = {}
        for k in [*false]:
            if k in true:
                lhs = true.pop(k)
                rhs = false.pop(k)
                both[k] = lhs.merge(rhs, var_name=k)
        self.merge(true)
        self.merge(false)
        # variables defined in both sides of branch overwrite existing values
        self.variables.update(both)
        return self

    def overwrite(self, other: LocalScope) -> None:
        self.variables.update(other.variables)

    def clone(self) -> LocalScope:
        return LocalScope(self.parent, dict(self.variables), self.local_names)

    def extract_locals(self) -> dict[str, TypeInfo]:
        if isinstance(self.parent, LocalScope):
            return {**self.parent.extract_locals(), **self.variables}
        return {**self.variables}


CMP_IS = (
    ast.Is,
    ast.IsNot,
)
CMP_IN = (
    ast.In,
    ast.NotIn,
)
CMP_ALWAYS_BOOL: tuple[type[ast.AST], ...] = (
    *CMP_IS,
    *CMP_IN,
)


def _unsupported(
    python_type: type[object],
) -> Callable[[TypePropagation, ast.AST], NoReturn]:
    def visit(self: TypePropagation, node: ast.AST) -> NoReturn:
        super(TypePropagation, self).generic_visit(node)
        raise exc.UnsupportedPythonType(python_type.__name__)

    return visit


class _MetadataReadStripper(ast.NodeTransformer):
    """Replace ``x.dtype``/``x.shape``-style metadata reads with constants.

    Reading tensor metadata is not reading the tensor's value: a kernel that
    writes ``out[...]`` and reads ``out.dtype`` (e.g. ``acc.to(out.dtype)``)
    carries nothing between iterations, and the liveness analysis must not
    count that as a read-before-write.  Matching is by attribute name on any
    base expression (the re-parsed copy carries no type info); a non-tensor
    value read through a colliding attribute name is then also stripped,
    which can only miss a carry - the conservative direction for an advisory
    warning, risking one extra warning rather than silencing one.
    """

    def visit_Attribute(self, node: ast.Attribute) -> ast.AST:
        self.generic_visit(node)
        if node.attr in _TENSOR_METADATA_ATTRIBUTES:
            return ast.Constant(value=None)
        return node


def _device_loop_has_carried_state(node: ast.For) -> bool:
    """True if a device loop's body feeds a value from one iteration to the next.

    A name the body writes (a register rebinding or a ``buf[i] += v`` element
    update) but reads before defining it in the same iteration is a
    loop-carried accumulator (e.g. the ``acc`` of a tiled-K matmul reduction).
    Such loops are sequentially dependent by design, so lowering them to
    in-kernel loops is expected and they must not be flagged as lost launch
    parallelism.  Reuses the rename-pass liveness analysis, which walks the
    body with If/For scoping.

    The analysis sees per-iteration name flow only.  Buffer flow through a
    call - a sibling loop stage that writes ``stats`` via ``hl.store`` and
    another that reads it back, or an ``hl.atomic_add`` accumulator - is
    invisible to it, so staged kernels under ``hl.grid`` can draw one extra
    warning; silence those with ``ignore_warnings``.  The body is analyzed
    through an unparsed copy so metadata reads (``out.dtype``) do not
    masquerade as value reads on a store target; if the round-trip fails,
    the statements are deep-copied instead, so the live kernel AST is never
    rewritten.
    """
    try:
        source = "\n".join(ast.unparse(stmt) for stmt in node.body)
        body: list[ast.stmt] = ast.parse(source).body
    except (SyntaxError, ValueError, TypeError):
        body = [copy.deepcopy(stmt) for stmt in node.body]
    body = [_MetadataReadStripper().visit(stmt) for stmt in body]
    return _carries_a_value(cast("list[ast.stmt]", body), {})


def _device_loop_function(call: ast.expr) -> APIFunc | None:
    if (
        isinstance(call, ast.Call)
        and isinstance(call.func, ExtendedAST)
        and isinstance(fn_type := call.func._type_info, CallableType)
        and is_api_func(fn := fn_type.value)
        and fn._is_device_loop
    ):
        return fn
    return None


def _grid_is_literal_one(call_node: object, fn: object) -> bool:
    """True for a literal ``hl.grid(1)``: a single-program grid the author
    asked for on purpose (Pallas-style sequential stages, test fixtures).
    Nested tile work under such a grid is the documented way to run one
    program, so it is exempt from the collapse warning."""
    if fn is not language_module.grid or not isinstance(call_node, ast.Call):
        return False
    args = [a for a in call_node.args if not isinstance(a, ast.Starred)]
    return len(args) == 1 and isinstance(args[0], ast.Constant) and args[0].value == 1


class _LocalRead(NameOrigin):
    """A last resort so a missing outer origin gets a useful diagnostic."""

    def depth(self) -> int:
        # Prefer the key of the materialized collection, regardless
        # of how many nested containers surround the field.
        return sys.maxsize


class _IterationInputs(_ReadWriteVisitor):
    """Outer names supplying tensors to an iterable, including nested steps."""

    def __init__(self) -> None:
        super().__init__()
        self.names: dict[torch.Tensor, dict[str, None]] = {}

    def visit_Name(self, node: ast.Name) -> None:
        if (
            isinstance(node.ctx, ast.Load)
            and node.id not in self._private
            and isinstance(node, ExtendedAST)
            and isinstance(value := node._type_info, TensorType)
            and value.origin.is_device()
        ):
            self.names.setdefault(value.fake_value, {})[node.id] = None


class _DeclarationScope(LocalScope):
    """Read a skipped local or helper argument only if a declaration needs it."""

    def __init__(self, parent: LocalScope, prop: TypePropagation) -> None:
        super().__init__(parent)
        self.prop = prop
        self.pending: dict[str, ast.stmt | ast.NamedExpr] = {}
        self.arguments: dict[str, ast.expr] = {}

    def bind(self, stmt: ast.stmt | ast.NamedExpr) -> None:
        # An assignment expression can be nested inside any statement.
        # Replay the whole statement only if one of its bindings matters.
        self.pending.update(dict.fromkeys(binding_names(stmt), stmt))

    def get(self, name: str) -> TypeInfo:
        if name not in self.variables:
            if name in self.arguments:
                assert isinstance(self.parent, LocalScope)
                with self.prop.swap_scope(self.parent):
                    self.set(
                        name, self.prop.visit(copy_static_tree(self.arguments[name]))
                    )
            elif name in self.pending:
                with self.prop.swap_scope(LocalScope(self.parent)):
                    self.prop.visit(copy_static_tree(self.pending[name]))
                    self.variables.update(self.prop.scope.variables)
        return super().get(name)


class _ConfigDeclarations(ast.NodeVisitor):
    """Reserve config slots without typing a skipped operand or statement.

    A saved config addresses blocks and ranges by position, including sites
    that emit no code. Visit those sites in source order. Only the declaration
    and the expressions supplying it need types. Use private copies so this
    cannot specialize the live AST or annotate a skipped helper's definition.
    """

    def __init__(self, prop: TypePropagation) -> None:
        self.prop = prop
        self.helpers: set[ast.FunctionDef] = set()

    def _type(self, expr: ast.expr) -> TypeInfo:
        return self.prop.visit(copy_static_tree(expr))

    def visit(self, node: ast.AST) -> None:
        # Speculation can fail anywhere, e.g. in an iterable or a
        # helper's unpacked argument. Skip that subtree and keep
        # reserving declarations in its siblings. A reached step
        # still validates the entire expression.
        with contextlib.suppress(exc.Base):
            super().visit(node)

    def may_declare(self, node: ast.AST) -> bool:
        # A declaration can arrive through a parameter, a nested
        # binding or a computed container. Let normal type propagation
        # resolve the callee, whatever its syntax or spelling.
        return any(isinstance(child, ast.Call) for child in ast.walk(node))

    def visit_Call(self, node: ast.Call) -> None:
        try:
            func = self._type(node.func)
        except exc.Base:
            # This operand was skipped. Its callee (e.g. a subscript
            # into an empty tuple) need not even exist. A reached step
            # still types and validates the full call normally.
            func = None
        if isinstance(func, CallableType) and (
            func.value is language_module.register_block_size
            or func.value is language_module.register_tunable
        ):
            # The former representative may not supply a valid domain
            # (e.g. a symbolic default). Continue with later declarations.
            with contextlib.suppress(exc.TunableTypeNotSupported):
                self._type(node)
            return
        self.generic_visit(node)
        if not isinstance(func, NestedFunctionType):
            return
        helper = func.func_node
        if helper in self.helpers:
            return
        self.helpers.add(helper)
        try:
            with self.prop.swap_scope(self._arguments(helper, node)):
                self._body(helper.body)
        finally:
            self.helpers.remove(helper)

    def _arguments(self, helper: ast.FunctionDef, node: ast.Call) -> LocalScope:
        scope = _DeclarationScope(self.prop.scope, self.prop)
        args: list[ast.expr | TypeInfo] = []
        for arg in node.args:
            if isinstance(arg, ast.Starred):
                if isinstance(arg.value, (ast.Tuple, ast.List)):
                    args.extend(arg.value.elts)
                else:
                    args.extend(self._type(arg.value).unpack())
            else:
                args.append(arg)
        for param, value in zip(helper.args.args, args, strict=False):
            if isinstance(value, TypeInfo):
                scope.set(param.arg, value)
            else:
                scope.arguments[param.arg] = value
        return scope

    def _common_scope(self) -> bool:
        # A statement skipped by a constexpr condition never had config
        # slots. A test of a static induction variable, on the other hand,
        # used to be typed with the common element type. Restore this scope
        # just for declarations. Literal displays already unrolled in source.
        # A static result can escape through a helper called from an
        # earlier statement or even from the test itself. Replay the
        # bindings the declaration needs once such a loop was typed.
        symbolic = self.prop._saw_step_loop
        for parent, child in itertools.pairwise(ExtendedAST.current()):
            # Lists and generators used to type their element once
            # with the common target, even for a literal display.
            # Dict comprehensions already typed each entry separately.
            loop: ast.For | ast.comprehension | None = None
            if parent._static_steps is not None:
                if isinstance(parent, ast.For) and not isinstance(
                    parent.iter, (ast.List, ast.Tuple)
                ):
                    loop = parent
                elif isinstance(parent, (ast.ListComp, ast.GeneratorExp)):
                    loop = parent.generators[0]
            if (
                isinstance(parent, ast.While)
                and parent._counted_while_trips is not None
                and isinstance(parent.test, ast.Compare)
                and isinstance(counter := parent.test.left, ast.Name)
                and isinstance(counter, ExtendedAST)
                and (counter.id, counter._type_info) in self.prop._joined_counters
            ):
                # The first trip used to see the join of the integer
                # before a static branch and the one the branch assigned.
                self.prop.scope.set(
                    counter.id, SymIntType.new_unbacked(self.prop.origin())
                )
                symbolic = True
            if (
                loop is not None
                and child is not loop.iter
                # Type the iterable in the scope just reconstructed.
                # In a nested loop its live annotation may already have
                # selected a single element of the outer sequence.
                and isinstance(iterator := self._type(loop.iter), SequenceType)
            ):
                common = iterator.propagate_iter(self.prop.origin())
                self.prop._assign(copy_static_tree(loop.target), common)
                symbolic = True
            if isinstance(parent, (ast.For, ast.If, ast.While)):
                # A later iteration has a private copy of the body. Use
                # the original statements to replay its preceding bindings.
                if child._static_source is not None:
                    child = child._static_source
                    parent = parent._static_source or parent
                    assert isinstance(parent, (ast.For, ast.If, ast.While))
                if child not in parent.body and child not in parent.orelse:
                    continue
                for stmt in parent.body if child in parent.body else parent.orelse:
                    if stmt is child:
                        break
                    if symbolic:
                        self._defer_assignment(stmt)
            if (
                symbolic
                and isinstance(parent, ast.Call)
                and isinstance(parent.func, ExtendedAST)
            ):
                func = parent.func._type_info
                if isinstance(func, NestedFunctionType):
                    helper = func.func_node
                    # The argument and callee still see the caller's
                    # scope. Switch only on entering a body statement
                    # or a directly visited return expression.
                    for index, stmt in enumerate(helper.body):
                        if stmt is child or (
                            isinstance(stmt, ast.Return) and stmt.value is child
                        ):
                            self.prop.scope = self._arguments(helper, parent)
                            for previous in helper.body[:index]:
                                self._defer_assignment(previous)
                            break
        return symbolic

    def reserve(
        self,
        node: ast.expr | ast.If | ast.For,
        skipped: list[ast.stmt] | list[ast.expr],
    ) -> None:
        if not any(self.may_declare(stmt) for stmt in skipped):
            return
        with self._replay():
            self._reserve(node, skipped)

    def check_generator(self, node: ast.GeneratorExp | ast.For | ast.ListComp) -> None:
        # Until generators have a lazy cursor, keep the common-type check
        # on the enclosing loop too. A helper or an earlier statement can
        # make the generator reachable only with per-step types.
        with self._replay():
            if not isinstance(node, ast.GeneratorExp) or self._common_scope():
                self.prop.visit(copy_static_tree(node))

    @contextlib.contextmanager
    def _replay(self) -> Iterator[None]:
        # Keep speculative bindings and annotations private. Block and
        # loop identities, on the other hand, belong to the source site.
        self.prop = copy.copy(self.prop)
        self.prop.scope = LocalScope(self.prop.scope)
        self.prop.device_names = self.prop.device_names.copy()
        self.prop._reserving = True
        env = CompileEnvironment.current()
        prior = env.reserving_config
        env.reserving_config = True
        try:
            yield
        finally:
            env.reserving_config = prior

    @staticmethod
    def activate_fixed_blocks(iterator: IterType, block: TypeInfo) -> None:
        env = CompileEnvironment.current()
        if not env.reserved_fixed_blocks:
            return
        axes = iterator.inner
        tiles = axes.unpack() if isinstance(axes, SequenceType) else [axes]
        sizes = Tile._tiles_to_sizes(block.proxy())
        sizes = sizes if isinstance(sizes, (list, tuple)) else [sizes]
        for tile, size in zip(tiles, sizes, strict=False):
            if (
                isinstance(tile, TileIndexType)
                and tile.block_id in env.reserved_fixed_blocks
                and isinstance(size, (int, torch.SymInt))
            ):
                env.reserved_fixed_blocks.remove(tile.block_id)
                info = env.block_sizes[tile.block_id]
                source = info.block_size_source
                assert isinstance(source, FixedBlockSizeSource)
                source.value = size
                env.constrain_fixed_block(info, source)

    def _reserve(
        self,
        node: ast.expr | ast.If | ast.For,
        skipped: list[ast.stmt] | list[ast.expr],
    ) -> None:
        symbolic = self._common_scope()
        if isinstance(node, ast.If):
            if not symbolic:
                return
            try:
                truth = self._type(node.test).truth_value()
            except (NotImplementedError, exc.Base):
                pass
            else:
                if (node.body if truth else node.orelse) is not skipped:
                    return
        self._body(skipped)

    def _body(self, body: list[ast.stmt] | list[ast.expr]) -> None:
        for stmt in body:
            self.visit(stmt)
            if isinstance(stmt, ast.Return):
                break

    def visit_Assign(self, node: ast.Assign | ast.AnnAssign | ast.NamedExpr) -> None:
        if node.value is not None:
            self.visit(node.value)
        self._defer_assignment(node)

    visit_AnnAssign = visit_NamedExpr = visit_Assign

    def visit_AugAssign(self, node: ast.AugAssign) -> None:
        self.visit(node.value)
        self._defer_assignment(node)

    def _defer_assignment(self, node: ast.stmt | ast.NamedExpr) -> None:
        # Snapshot the input bindings. A later assignment must not change
        # what this expression reads when a declaration finally uses it.
        scope = _DeclarationScope(self.prop.scope, self.prop)
        scope.bind(node)
        self.prop.scope = scope

    def visit_If(self, node: ast.If) -> None:
        if not self.may_declare(node):
            self._defer_assignment(node)
            return
        try:
            truth = self._type(node.test).truth_value()
        except (NotImplementedError, exc.Base):
            with self.prop.swap_scope(self.prop.scope):
                self._body(node.body)
            self._body(node.orelse)
        else:
            self._body(node.body if truth else node.orelse)

    def _bind_iteration(self, target: ast.expr, iterable: ast.expr) -> bool:
        # A skipped iterable can fail even though the body contains
        # valid declarations. Leave the target unbound in that case,
        # hiding any shadowed name, and still visit the body. Only an
        # iterable known to be empty rules out the whole body.
        try:
            iterator = self._type(iterable)
            if iterator.iterates_nothing():
                return False
            self.prop._assign(
                copy_static_tree(target), iterator.propagate_iter(self.prop.origin())
            )
        except exc.Base:
            pass
        self.prop.scope.local_names |= frozenset(target_names(target))
        return True

    def visit_For(self, node: ast.For) -> None:
        assert isinstance(node, ExtendedAST)
        if (
            isinstance(node.iter, (ast.List, ast.Tuple))
            and len(node.iter.elts) > 1
            and any(self.may_declare(stmt) for stmt in node.body)
        ):
            # The shared reads became symbolic as their values changed.
            # For unpacked targets, different fields can change on different
            # steps. Visit each prefix before the common binding below.
            with node, contextlib.suppress(exc.Base):
                common = None
                for item in node.iter.elts[:-1]:
                    element = self._type(item)
                    common = element if common is None else common.merge(element)
                    with self.prop.swap_scope(LocalScope(self.prop.scope)):
                        self.prop._assign(copy_static_tree(node.target), common)
                        self._body(node.body)
        with node, self.prop.swap_scope(LocalScope(self.prop.scope)):
            if self._bind_iteration(node.target, node.iter):
                self._body(node.body)
            self._body(node.orelse)
        if isinstance(node.iter, (ast.List, ast.Tuple)):
            # The target of a display remains bound after the loop, even
            # when we are reconstructing the body of a skipped branch.
            self._defer_assignment(node)

    def visit_ListComp(
        self, node: ast.ListComp | ast.GeneratorExp | ast.DictComp
    ) -> None:
        # A declaration in a comprehension can read the private target.
        # Avoid typing the rest of its element, just as in a skipped call.
        if not self.may_declare(node):
            return
        with self.prop.swap_scope(LocalScope(self.prop.scope)):
            for generator in node.generators:
                if not self._bind_iteration(generator.target, generator.iter):
                    return
                self._body(generator.ifs)
            if isinstance(node, ast.DictComp):
                self.visit(node.key)
                self.visit(node.value)
            else:
                self.visit(node.elt)

    visit_DictComp = visit_GeneratorExp = visit_ListComp


class TypePropagation(ast.NodeVisitor):
    def __init__(self, func: HostFunction, scope: LocalScope) -> None:
        super().__init__()
        self.func = func
        self.scope = scope
        scope.local_names = func.definition.function_locals.get(
            (func.name, func.location.lineno or 0), frozenset()
        )
        self.device_loop_depth = 0
        # A tensor store has already evaluated its base. The region's
        # shape is compared with the value only if it is a tensor.
        self._store_target: tuple[ast.Subscript, TypeInfo, bool] | None = None
        self.device_loop_count = 0
        self.range_sites: dict[ast.AST, str] = {}
        self.observed_range_sites: set[ast.AST] = set()
        self.layout_bounds: set[ast.expr] = set()
        self.range_results: dict[int, TypeInfo] = {}
        self.range_shapes: dict[int, SequenceType] = {}
        self.range_symbols: set[sympy.Basic] = set()
        self.host_reads: dict[ast.AST, tuple[str, int | None]] = {}
        self.host_read_names: set[str] = set()
        self._tracked_selected_results: set[torch.Tensor] = set()
        self.untraced_host_unpack = False
        # Stack of (is_hl_grid, ast id, literal-one-extent) for enclosing
        # device loops, used by the nested-loop collapse diagnostic below.
        self.device_loop_stack: list[tuple[bool, int, bool]] = []
        self._recorded_collapse_loops: set[int] = set()
        # Loops whose carry check already suppressed the warning (the
        # fixed-point second pass must not redo the analysis).
        self._collapse_carried_loops: set[int] = set()
        # Names bound inside device code; they never exist on the host.
        self.device_names: set[str] = set()
        self._declarations: dict[ExtendedAST, TypeInfo] = {}
        self._reserving = False
        self._saw_step_loop = False
        self._saw_generator = False
        self._generator_loops: set[ast.For | ast.ListComp] = set()
        self._joined_counters: set[tuple[str, LiteralType]] = set()
        self._reserved_paths: set[ExtendedAST] = set()
        self._static_storages: set[torch.UntypedStorage] = set()
        self._iter_inputs: dict[ast.expr, _IterationInputs] = {}
        self._device_calls: dict[
            ast.FunctionDef, tuple[ast.FunctionDef, dict[ast.Call, NestedFunctionType]]
        ] = {}

    def push_scope(self) -> None:
        self.scope = LocalScope(parent=self.scope)

    def pop_scope_merge(self) -> None:
        parent = self.scope.parent
        assert isinstance(parent, LocalScope)
        parent.merge(self.scope)
        self.scope = parent

    def pop_scope_overwrite(self) -> None:
        parent = self.scope.parent
        assert isinstance(parent, LocalScope)
        parent.overwrite(self.scope)
        self.scope = parent

    def pop_scope(self) -> LocalScope:
        current = self.scope
        parent = current.parent
        assert isinstance(parent, LocalScope)
        self.scope = parent
        return current

    @contextlib.contextmanager
    def swap_scope(self, new_scope: LocalScope) -> Iterator[None]:
        prior = self.scope
        self.scope = new_scope
        try:
            yield
        finally:
            self.scope = prior

    def visit(self, node: ast.AST, *, callee_of: ast.Call | None = None) -> TypeInfo:
        assert isinstance(node, ExtendedAST)
        with node:
            try:
                visitor = getattr(
                    self,
                    f"visit_{node.__class__.__name__}",
                    self.generic_visit,
                )
                type_info = visitor(node)
                assert isinstance(type_info, TypeInfo), (
                    f"expected TypeInfo, got {type_info!r} from {visitor!r}"
                )
                # An ordinary Python helper can consume a generator from
                # anywhere in an argument without another AST visit. Check
                # the container itself, including for *args and **kwargs.
                if isinstance(type_info, GeneratorType):
                    self._saw_generator = True
                if (
                    self._saw_generator
                    and isinstance(type_info, CollectionType)
                    and type_info.contains_generator()
                ):
                    self._check_generator_context(node)
                if (
                    callee_of is not None
                    and self.device_loop_depth
                    and isinstance(type_info, NestedFunctionType)
                ):
                    # Specialize the resolved callee, including a subscript
                    # or conditional, before joining with the preceding pass.
                    type_info = self._device_callee(callee_of, type_info)
                    if self._reserving:
                        # The private declaration walk has its own helper
                        # definition. Never join it with the live site's.
                        node._type_info = None
                if (
                    self.device_loop_depth
                    and isinstance(type_info, SequenceType)
                    and type_info.python_type is list
                    and type_info.contents_exact
                    and type_info.origin.is_device()
                ):
                    # A later item assignment updates the live list through
                    # all its aliases. Keep the AST's type at this point in
                    # the loop for the next pass over the same initializer.
                    snapshot = copy.copy(type_info)
                    snapshot.element_types = list(type_info.element_types)
                    node.update_type_info(snapshot)
                    result = type_info
                else:
                    result = node.update_type_info(type_info)
                if not self.device_loop_depth and (
                    node._reads_storage_offset or isinstance(result, NumericType)
                ):
                    result = self._observe_layout_bound(node, result)
                    node._type_info = result
                if (
                    self.range_symbols
                    and not self.device_loop_depth
                    and isinstance(result, NumericType)
                    and isinstance(
                        node, (ast.BinOp, ast.UnaryOp, ast.Compare, ast.BoolOp)
                    )
                    and any(
                        isinstance(child, ExtendedAST)
                        and isinstance(child._type_info, NumericType)
                        and self._contains_range_observation(child._type_info)
                        for child in ast.iter_child_nodes(node)
                    )
                ):
                    # Preserved Python arithmetic can acquire a fresh symbol.
                    # Carry the operand's observation on the result object.
                    self.range_results[id(result)] = result
                if node in self.layout_bounds:
                    assert isinstance(node, ast.expr)
                    if isinstance(result, SequenceType) and result.contents_exact:
                        result = self._runtime_range_sequence(node, result)
                    else:
                        result = self._runtime_range_dimension(node, result, None)
                    node._type_info = result
                elif node in self.observed_range_sites:
                    if isinstance(result, TensorType):
                        self.range_results[id(result)] = result
                    elif (
                        isinstance(result, SymIntType)
                        or isinstance(result, LiteralType)
                        and type(result.value) is int
                    ):
                        assert isinstance(node, ast.expr)
                        result = self._runtime_range_dimension(node, result, None)
                        node._type_info = result
                if (
                    not self.device_loop_depth
                    and isinstance(node, ast.Subscript)
                    and isinstance(node.value, ExtendedAST)
                    and id(node.value._type_info) in self.range_shapes
                ):
                    result = self._runtime_range_dimension(node, result, None)
                    node._type_info = result
                return result
            except exc.Base:
                raise
            except Exception as e:
                raise exc.InternalError(e) from e

    def origin(self) -> Origin:
        if self.device_loop_depth == 0:
            return SourceOrigin(current_location())
        return DeviceOrigin(current_location())

    def generic_visit(self, node: ast.AST) -> TypeInfo:
        super().generic_visit(node)
        raise exc.UnsupportedPythonType(f"ast.{node.__class__.__name__}")

    @staticmethod
    def _contains_matmul(node: ast.AST | None) -> bool:
        if node is None:
            return False

        matmul_functions = ["torch.matmul", "torch.mm", "torch.bmm", "hl.dot"]

        for sub_node in ast.walk(node):
            # Check for @ operator
            if isinstance(sub_node, ast.BinOp) and isinstance(sub_node.op, ast.MatMult):
                return True

            # Check for function calls
            if not isinstance(sub_node, ast.Call):
                continue

            func = sub_node.func

            # Check for matmul function calls
            if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name):
                qualified_name = f"{func.value.id}.{func.attr}"
                if qualified_name in matmul_functions:
                    return True

        return False

    def _bool_op(self, op: ast.boolop, left: TypeInfo, right: TypeInfo) -> TypeInfo:
        try:
            val = left.truth_value()
            if isinstance(op, ast.Or):
                return left if val is True else right
            if isinstance(op, ast.And):
                return right if val is True else left
        except NotImplementedError:
            pass
        if isinstance(left, SymBoolType) and isinstance(right, SymBoolType):
            # Preserve the symbolic conjunction/disjunction (e.g.
            # ``block_m < 64 and block_n >= 64``) instead of minting a fresh
            # unbacked bool, so a block-size-only condition stays resolvable
            # per-config at codegen.  ``&``/``|`` on SymBool build the combined
            # symbolic expression without forcing a guard.
            combined = (
                left.value | right.value
                if isinstance(op, ast.Or)
                else left.value & right.value
            )
            if isinstance(combined, torch.SymBool):
                return SymBoolType(self.origin(), combined)
        if (
            isinstance(left, (NumericType, LiteralType))
            and isinstance(right, (NumericType, LiteralType))
            and left.python_type == right.python_type
            and (pt := left.python_type) in (int, float, bool)
        ):
            # pyrefly: ignore [bad-argument-type]
            return NumericType.subtype(pt).new_unbacked(self.origin())
        raise exc.TypeInferenceError(
            f"{type(op).__name__} not supported on {left!s} and {right!s}"
        )

    def _compare_values(self, op: ast.cmpop, left: object, right: object) -> object:
        device = self.origin().is_device()
        if isinstance(op, (ast.Is, ast.IsNot)):
            return _eval_compare(op, left, right, device=device)
        with _track_host_storage_effects((left, right), self.origin()):
            result = _eval_compare(op, left, right, device=device)
        if self.origin().is_host():
            _register_host_operator_allocation((left, right), result)
        return result

    def _compare(self, op: ast.cmpop, left: TypeInfo, right: TypeInfo) -> TypeInfo:
        if isinstance(left, GeneratorType) or isinstance(right, GeneratorType):
            if isinstance(op, (ast.Eq, ast.NotEq, ast.Is, ast.IsNot)):
                same = (
                    isinstance(left, GeneratorType)
                    and isinstance(right, GeneratorType)
                    and left.identity is right.identity
                )
                return LiteralType(
                    self.origin(), same == isinstance(op, (ast.Eq, ast.Is))
                )
            if isinstance(op, CMP_IN):
                return LiteralType(
                    self.origin(), self._compare_values(op, left.proxy(), right.proxy())
                )
        if isinstance(op, CMP_IN):
            guard_fragment_membership(left, right)
            if self.origin().is_host():
                _guard_host_membership_protocol(left, right)
        # A tensor or a known sequence cannot be None.
        if isinstance(op, (ast.Is, ast.IsNot)):
            left_is_none = isinstance(left, LiteralType) and left.value is None
            right_is_none = isinstance(right, LiteralType) and right.value is None
            if (isinstance(left, (TensorType, SequenceType)) and right_is_none) or (
                isinstance(right, (TensorType, SequenceType)) and left_is_none
            ):
                result = isinstance(op, ast.IsNot)
                return LiteralType(origin=self.origin(), value=result)
            # None is None -> True, None is not None -> False
            if left_is_none and right_is_none:
                result = isinstance(op, ast.Is)
                return LiteralType(origin=self.origin(), value=result)
        if isinstance(left, LiteralType) and isinstance(right, LiteralType):
            result = self._compare_values(op, left.value, right.value)
            guard_fragment_comparison(op, left, right, result)
            return LiteralType(
                origin=self.origin(),
                value=result,
            )
        if (
            isinstance(left, LiteralType)
            and isinstance(right, CollectionType)
            and isinstance(op, CMP_IN)
        ):
            try:
                values = right.membership_container()
            except NotImplementedError:
                # Representative or nonliteral elements do not prove absence.
                pass
            else:
                return LiteralType(
                    origin=self.origin(),
                    value=self._compare_values(op, left.value, values),
                )
        if isinstance(left, (NumericType, LiteralType)) and isinstance(
            right,
            (NumericType, LiteralType),
        ):
            # Preserve the symbolic comparison expression (e.g. ``block_m < 64``)
            # rather than minting a fresh unbacked bool.  This keeps the block-size
            # dependency intact so a block-size-only condition can be resolved
            # per-config at codegen (see IfGraphInfo.codegen), which is what makes
            # block-size-dependent control flow work on the host.
            if not isinstance(op, CMP_ALWAYS_BOOL):
                try:
                    result = self._compare_values(op, left.proxy(), right.proxy())
                except NotImplementedError:
                    result = None
                if isinstance(result, torch.SymBool):
                    return SymBoolType(self.origin(), result)
            return SymBoolType.new_unbacked(self.origin())
        if isinstance(op, CMP_ALWAYS_BOOL):
            return SymBoolType.new_unbacked(self.origin())
        if isinstance(left, TensorType) or isinstance(right, TensorType):
            try:
                left_example = left.proxy()
                right_example = right.proxy()
            except NotImplementedError:
                pass
            else:
                try:
                    example = self._compare_values(op, left_example, right_example)
                    if self.device_loop_depth == 0:
                        CompileEnvironment.current().propagate_runtime_tensor_layout(
                            (left_example, right_example), example
                        )
                    return TypeInfo.from_example(example, self.origin())
                except exc.Base:
                    raise
                except Exception as e:
                    raise exc.TorchOpTracingError(e) from e
        if (
            isinstance(left, SequenceType)
            and isinstance(right, SequenceType)
            and (
                isinstance(op, ast.Eq)
                or self.device_loop_depth
                and isinstance(op, ast.NotEq)
            )
        ):
            negative = isinstance(op, ast.NotEq)
            if left.python_type is not right.python_type and self.device_loop_depth:
                return LiteralType(self.origin(), negative)
            guard_fragment_sequence_equality(left, right)
            if self.origin().is_host() and any(
                _has_untraced_host_protocol(value, nested=False)
                for value in (left, right)
            ):
                _reject_untraced_host_protocol()
            approximate = (
                left.contains_approximate_contents()
                or right.contains_approximate_contents()
            )
            if not approximate and len(left.element_types) != len(right.element_types):
                return LiteralType(origin=self.origin(), value=negative)
            if self.origin().is_host() and any(
                _has_untraced_host_protocol(value) for value in (left, right)
            ):
                _reject_untraced_host_protocol()
            if approximate:
                return SymBoolType.new_unbacked(self.origin())

            can_determine_statically = True
            all_elements_equal = True
            for left_elem, right_elem in zip(
                left.element_types, right.element_types, strict=False
            ):
                if isinstance(left_elem, LiteralType) and isinstance(
                    right_elem, LiteralType
                ):
                    if self._compare_values(
                        ast.NotEq(), left_elem.value, right_elem.value
                    ):
                        all_elements_equal = False
                        break
                elif isinstance(left_elem, (NumericType, LiteralType)) and isinstance(
                    right_elem, (NumericType, LiteralType)
                ):
                    if NumericType.known_equal(left_elem.value, right_elem.value):
                        continue
                    can_determine_statically = False
                    break
                else:
                    can_determine_statically = False
                    break

            if can_determine_statically:
                return LiteralType(
                    origin=self.origin(), value=all_elements_equal != negative
                )
            return SymBoolType.new_unbacked(self.origin())
        raise exc.TypeInferenceError(
            f"{type(op).__name__} not supported on {left!s} and {right!s}"
        )

    def _preserve_host_float(
        self, value: TypeInfo, operands: tuple[object, ...] | None = None
    ) -> TypeInfo:
        if (
            self.device_loop_depth == 0
            and isinstance(value, SymFloatType)
            and not isinstance(value.to_sympy(), sympy.Symbol)
            and not _is_size_backed_float(value.value)
        ):
            # Preserve each host operation before a parent can algebraically
            # cancel its dependencies. Codegen still evaluates the original
            # Python expression in order; the fresh symbol describes its value.
            env = CompileEnvironment.current()
            previous = value.value
            observed = self._contains_range_observation(value)
            captured = env.resolve_fragment_global(previous)
            value = value.new_unbacked(value.origin)
            if observed:
                self.range_symbols.update(value.to_sympy().free_symbols)
                self.range_results[id(value)] = value
            env.preserve_tunable_float_provenance(
                value.value, operands if operands is not None else (previous,)
            )
            if captured is not None:
                env.fragment_global_literals[id(value.value)] = (value.value, captured)
        return value

    def _assign(
        self, lhs: ast.AST, rhs: TypeInfo, *, loaded: ast.Subscript | None = None
    ) -> None:
        if isinstance(lhs, ast.Name):
            if self.device_loop_depth:
                binds_host_tensor = isinstance(rhs, TensorType) and (
                    rhs.origin.is_host()
                    or CompileEnvironment.current().host_holds_tensor(rhs.fake_value)
                )
                # The same AST node can be visited repeatedly during unrolling.
                self.func.device_host_bindings[lhs] = (
                    self.func.device_host_bindings.get(lhs, False) or binds_host_tensor
                )
            # Check if we're trying to modify a host variable inside a device loop
            if (
                (existing_type := self.scope.maybe_get(lhs.id)) is not None
                and existing_type.origin.is_host()
                and rhs.origin.is_device()
            ):
                raise exc.CannotModifyHostVariableOnDevice(lhs.id) from None
            rhs = self._preserve_host_float(rhs)
            if isinstance(rhs, TileIndexType):
                CompileEnvironment.current().block_sizes[rhs.block_id].add_debug_name(
                    lhs.id
                )
            if isinstance(rhs, TensorType):
                env = CompileEnvironment.current()
                shape_id = [
                    env.resolve_block_id(size) for size in list(rhs.fake_value.shape)
                ]
                jagged_tile_info = env.jagged_tile_parent_ids
                for jagged_tile_id, parent_block_ids in jagged_tile_info.items():
                    include_jagged = jagged_tile_id in shape_id
                    # A parent tile fixed to one element loses its block-id
                    # symbol when tensor broadcasting simplifies the shape.
                    include_parents = all(
                        p in shape_id or env.known_equal(env.block_sizes[p].var, 1)
                        for p in parent_block_ids
                    )
                    if include_jagged and not include_parents:
                        raise exc.InvalidJaggedTileUsage(
                            f"jagged_tile alone cannot be used without its parent in assignment {lhs.id}"
                        )

            if self.device_loop_depth > 0 and lhs.id not in self.scope.local_names:
                self.device_names.add(lhs.id)
            return self.scope.set(lhs.id, rhs)
        if isinstance(lhs, ast.Starred):
            try:
                unpacked = SequenceType(
                    self.origin(),
                    self._unpack(rhs),
                    contents_exact=not isinstance(rhs, CollectionType)
                    or rhs.contents_exact,
                )
            except NotImplementedError:
                raise exc.TypeInferenceError(
                    f"Failed to unpack starred assignment: {rhs!s}"
                ) from None
            return self._assign(lhs.value, unpacked)
        if isinstance(lhs, (ast.Tuple, ast.List)):
            if isinstance(rhs, SequenceType) and rhs.record_choices:
                targets = lhs.elts
                star = next(
                    (
                        i
                        for i, elt in enumerate(targets)
                        if isinstance(elt, ast.Starred)
                    ),
                    None,
                )
                fields = rhs.unpack_record(len(targets), star, self.origin())
                for target, field in zip(targets, fields, strict=True):
                    if isinstance(target, ast.Starred):
                        target = target.value
                    if isinstance(target, ast.Name):
                        field.populate_symbol_origins(NameOrigin(target.id))
                    self._assign(target, field)
                return None
            # pyrefly: ignore [bad-assignment]
            lhs = lhs.elts
            elements: list[TypeInfo]
            try:
                elements = self._unpack(rhs)
            except NotImplementedError:
                if isinstance(rhs, TileIndexType):
                    raise exc.FailedToUnpackTile from None
                # pyrefly: ignore [bad-argument-type]
                raise exc.FailedToUnpackTupleAssign(len(lhs), rhs) from None
            # pyrefly: ignore [not-iterable]
            starred = sum(isinstance(elt, ast.Starred) for elt in lhs)
            # pyrefly: ignore [bad-argument-type]
            names = len(lhs) - starred
            if len(elements) < names or (len(elements) > names and not starred):
                # Python's "not enough values to unpack" or "too many values
                # to unpack", for the number of items that the typing holds.
                if isinstance(rhs, CollectionType) and not rhs.contents_exact:
                    # The result of a filtered comprehension, an element of
                    # one, what is built from them: held with the items of
                    # the typing, which are not the run's.
                    raise exc.TypeInferenceError(
                        f"Cannot unpack into {names} names a collection whose "
                        "contents are known only when the kernel runs. Its "
                        f"typing holds {len(elements)}, which may not be the "
                        f"number of its items when it runs: {rhs!s}."
                    )
                raise exc.FailedToUnpackTupleAssign(
                    f"at least {names}" if starred else names, rhs
                )
            used_star = False
            idx = 0
            # pyrefly: ignore [not-iterable]
            for elt in lhs:
                if isinstance(elt, ast.Starred):
                    assert not used_star, "multiple `*` in assignment"
                    used_star = True
                    # pyrefly: ignore [bad-argument-type]
                    star_len = len(elements) - len(lhs) + 1
                    self._assign(
                        elt.value,
                        SequenceType(
                            self.origin(),
                            elements[idx : idx + star_len],
                            contents_exact=not isinstance(rhs, CollectionType)
                            or rhs.contents_exact,
                        ),
                    )
                    idx += star_len
                else:
                    self._assign(elt, elements[idx])
                    idx += 1
            return None
        if isinstance(lhs, ast.Subscript):
            # TODO(jansel): test different types of subscript
            if loaded is None:
                lhs_base_type = self.visit(lhs.value)
            else:
                assert isinstance(loaded.value, ExtendedAST)
                lhs_base_type = loaded.value._type_info
                assert lhs_base_type is not None
                lhs.slice = loaded.slice
            if not self.device_loop_depth and isinstance(lhs_base_type, TensorType):
                CompileEnvironment.current().host_written_tensors.add(
                    lhs_base_type.fake_value
                )
            # An assignment of a number gives the region's shape to no result
            # and compares it with no value: the checks of that shape at bind
            # leave its subscript to the lowering (``CompileEnvironment.
            # subscript_that_nothing_compares``).
            compared = isinstance(rhs, TensorType) or not isinstance(
                lhs_base_type, TensorType
            )
            if isinstance(lhs_base_type, (TensorType, StackTensorType)):
                if loaded is None:
                    previous = self._store_target
                    self._store_target = (lhs, lhs_base_type, compared)
                    try:
                        self.visit(lhs)  # need to populate shape info
                    finally:
                        self._store_target = previous
                else:
                    assert isinstance(lhs, ExtendedAST)
                    assert isinstance(loaded, ExtendedAST)
                    lhs._type_info = loaded._type_info
                assert isinstance(lhs.slice, ExtendedAST)
                slice_type = lhs.slice._type_info
                assert slice_type is not None
            else:
                slice_type = self._subscript_key(lhs_base_type, lhs.slice)
            if compared:
                updated_type = lhs_base_type.propagate_setitem(
                    slice_type, rhs, self.origin()
                )
            else:
                with CompileEnvironment.current().subscript_that_nothing_compares():
                    updated_type = lhs_base_type.propagate_setitem(
                        slice_type, rhs, self.origin()
                    )
            if (
                isinstance(lhs.value, ast.Attribute)
                and isinstance(lhs_base_type, (TensorType, StackTensorType))
                and updated_type is lhs_base_type
            ):
                # Tensor storage changed, not the record field or its type.
                # Keep the indexing/RHS validation above without assigning the
                # attribute itself (which is not a supported assignment target).
                return None
            # update the stored type for the container
            return self._assign(lhs.value, updated_type)
        raise AssertionError(f"unhandled lhs in assignment {type(lhs).__name__}")

    ################################################################
    # Expressions
    ################################################################

    def visit_Constant(self, node: ast.Constant) -> TypeInfo:
        return LiteralType(value=node.value, origin=self.origin())

    def visit_FormattedValue(self, node: ast.FormattedValue) -> TypeInfo:
        value_type = self.visit(node.value)
        # Visit the format spec if present
        if node.format_spec is not None:
            self.visit(node.format_spec)
        if self.origin().is_host() and not _is_known_host_format_value(value_type):
            # Formatting executes only in the generated wrapper. Its hooks can
            # change captured tensors' rank as well as storage/layout. Dropping
            # alias proofs alone cannot make those untraced metadata changes
            # safe. This applies equally to !s, !r and !a conversions.
            raise exc.TypeInferenceError(
                "Host formatting with custom protocols is unsupported because "
                "formatting may mutate tensor storage or metadata; "
                "pass declared fields explicitly"
            )
        # Return StringType for unknown strings
        return StringType(origin=self.origin())

    def visit_JoinedStr(self, node: ast.JoinedStr) -> TypeInfo:
        # Visit all values for type checking
        for value in node.values:
            self.visit(value)
        # Check if all values are string constants
        all_constants = True
        constant_parts = []
        for value in node.values:
            if isinstance(value, ast.Constant) and isinstance(value.value, str):
                constant_parts.append(value.value)
            elif isinstance(value, ast.FormattedValue):
                all_constants = False
                break
            else:
                all_constants = False
                break

        if all_constants:
            # If all parts are string constants, return a LiteralType
            return LiteralType(value="".join(constant_parts), origin=self.origin())
        # Otherwise, return StringType for unknown strings
        return StringType(origin=self.origin())

    def _unpack(self, value: TypeInfo) -> list[TypeInfo]:
        if not self.device_loop_depth and _has_untraced_host_protocol(
            value, nested=False
        ):
            self.untraced_host_unpack = True
        return value.unpack()

    def _list_or_tuple(self, node: ast.List | ast.Tuple) -> TypeInfo:
        elements = []
        contents_exact = True
        for elt in node.elts:
            if isinstance(elt, ast.Starred):
                to_unpack = self.visit(elt.value)
                if isinstance(to_unpack, CollectionType):
                    contents_exact &= to_unpack.contents_exact
                try:
                    elements.extend(self._unpack(to_unpack))
                except NotImplementedError:
                    raise exc.TypeInferenceError(
                        f"Failed to unpack starred assignment: {to_unpack!s}"
                    ) from None
            else:
                elements.append(self.visit(elt))
        cls = list if isinstance(node, ast.List) else tuple
        return SequenceType(
            self.origin(),
            cls(elements),
            contents_exact=contents_exact,
        )

    # pyrefly: ignore [bad-assignment, bad-param-name-override, bad-override-mutable-attribute]
    visit_List: _VisitMethod = _list_or_tuple
    # pyrefly: ignore [bad-assignment, bad-param-name-override, bad-override-mutable-attribute]
    visit_Tuple: _VisitMethod = _list_or_tuple
    # pyrefly: ignore [bad-assignment, bad-param-name-override, bad-override-mutable-attribute]
    visit_Set: _VisitMethod = _unsupported(set)

    def visit_Dict(self, node: ast.Dict) -> TypeInfo:
        assert len(node.keys) == len(node.values)
        element_types: dict[int | str, TypeInfo] = {}
        contents_exact = True
        for key_node, value_node in zip(node.keys, node.values, strict=True):
            # The key before the value, as Python evaluates an entry.
            key = None if key_node is None else self.visit(key_node)
            value = self.visit(value_node)
            if key is not None:
                if not (
                    isinstance(key, LiteralType) and isinstance(key.value, (str, int))
                ):
                    raise exc.TypeInferenceError(
                        f"Only string/int literals are supported as dict keys, got {key!s}"
                    )
                element_types[key.value] = value
            else:
                if not (isinstance(value, DictType)):
                    raise exc.TypeInferenceError(
                        f"Only collection types are supported as dict** values, got {value!s}"
                    )
                element_types.update(value.element_types)
                contents_exact &= value.contents_exact
        return DictType(
            element_types=element_types,
            origin=self.origin(),
            contents_exact=contents_exact,
        )

    def visit_Name(self, node: ast.Name) -> TypeInfo:
        result = self.scope.get(node.id)
        if self.device_loop_depth == 0 and result.origin.is_device():
            raise exc.CannotReadDeviceVariableOnHost(node.id)
        return result

    def _device_callee(
        self, call: ast.Call, func: NestedFunctionType
    ) -> NestedFunctionType:
        # Different sites may have different ranks or static loop lengths.
        # Save the body before subscript padding. Type the original for the
        # wrapper's checks (in particular the nested grid loop diagnostic).
        definition = func.func_node
        if self._reserving:
            return NestedFunctionType(func.origin, copy_static_tree(definition))
        if any(
            isinstance(parent, ast.GeneratorExp) for parent in ExtendedAST.current()
        ):
            # Until a device generator owns a lazy cursor, retain the
            # common helper body and loop types that constrained its uses.
            return func
        if definition not in self._device_calls:
            self._device_calls[definition] = (
                copy_static_tree(definition),
                {call: func},
            )
        template, calls = self._device_calls[definition]
        if call not in calls:
            calls[call] = NestedFunctionType(func.origin, copy_static_tree(template))
        return calls[call]

    # pyrefly: ignore [bad-assignment, bad-param-name-override, bad-override-mutable-attribute]
    visit_Starred: _VisitMethod = generic_visit

    def visit_Expr(self, node: ast.Expr) -> TypeInfo:
        return self.visit(node.value)

    def visit_UnaryOp(self, node: ast.UnaryOp) -> TypeInfo:
        operand = self.visit(node.operand)
        active_nodes = ExtendedAST.current()
        if (
            isinstance(node.op, ast.Not)
            and self.device_loop_depth > 0
            and isinstance(operand, TensorType)
            and len(active_nodes) >= 2
            and isinstance(parent := active_nodes[-2], ast.If)
            and parent.test is node
        ):
            # ``if not t:`` is ``if t:`` with the branches swapped
            # (WalkDeviceAST.visit_If), also for a tensor of many elements.
            return SymBoolType.new_unbacked(self.origin())
        return operand.propagate_unary(node.op, self.origin())

    def visit_BinOp(self, node: ast.BinOp) -> TypeInfo:
        left = self.visit(node.left)
        right = self.visit(node.right)
        if self.origin().is_host() and any(
            _has_untraced_host_protocol(operand, nested=False)
            for operand in (left, right)
        ):
            _reject_untraced_host_protocol()
        if (
            self.origin().is_host()
            and isinstance(node.op, ast.Mod)
            and (
                isinstance(left, StringType)
                or (isinstance(left, LiteralType) and type(left.value) in (str, bytes))
            )
            and not _is_known_host_format_value(right)
        ):
            _reject_untraced_host_protocol()
        if (
            isinstance(left, TensorType) or isinstance(right, TensorType)
        ) and self.device_loop_depth == 0:
            warning(exc.TensorOperationInWrapper)

        try:
            # Collection arithmetic propagates representative element types;
            # the result below retains their uncertain-content marker.
            left_example = left.tree_map(lambda item: item.proxy())
            right_example = right.tree_map(lambda item: item.proxy())
        except NotImplementedError:
            pass
        else:
            try:
                # Special case: if this is Tile + offset pattern, expand to tile.index + offset
                if (
                    isinstance(node.op, ast.Add)
                    and isinstance(left, TileIndexType)
                    and isinstance(right, (SymIntType, LiteralType, NumericType))
                ):
                    # Expand tile + offset to tile.index + offset
                    tile_index = left.propagate_attribute(
                        "index", AttributeOrigin(self.origin(), "index")
                    )
                    return TypeInfo.from_example(
                        _eval_binary(node.op, tile_index.proxy(), right.proxy()),
                        self.origin(),
                    )

                with _track_host_storage_effects(
                    (left_example, right_example), self.origin()
                ):
                    example = _eval_binary(
                        node.op,
                        left_example,
                        right_example,
                        device=self.device_loop_depth > 0,
                    )
                if self.device_loop_depth == 0:
                    env = CompileEnvironment.current()
                    env.propagate_runtime_tensor_layout(
                        (left_example, right_example), example
                    )
                    active_nodes = ExtendedAST.current()
                    if not (
                        len(active_nodes) > 1
                        and isinstance(active_nodes[-2], ast.AugAssign)
                    ):
                        # AugAssign probes a synthetic BinOp, but Tensor +=
                        # retains its runtime storage. Its probe allocation
                        # cannot establish disjointness.
                        _register_host_operator_allocation(
                            (left_example, right_example), example
                        )
                result = self._preserve_host_float(
                    TypeInfo.from_example(example, self.origin()),
                    (left_example, right_example),
                )
                if isinstance(result, CollectionType) and any(
                    isinstance(operand, CollectionType)
                    and operand.contains_approximate_contents()
                    for operand in (left, right)
                ):
                    result.mark_approximate_contents(
                        length_projection_safe=all(
                            operand.length_projection_safe
                            for operand in (left, right)
                            if isinstance(operand, CollectionType)
                        )
                    )
                return result
            except exc.Base:
                raise
            except TypeError as e:
                # Re-raise as TorchOpTracingError for proper error handling in visit_AugAssign
                raise exc.TorchOpTracingError(e) from e
            except RuntimeError as e:
                # Re-raise as TorchOpTracingError for proper error handling in visit_AugAssign
                raise exc.TorchOpTracingError(e) from e

        raise exc.TypeInferenceError(
            f"{type(node.op).__name__} not supported on {left!s} and {right!s}"
        )

    def _reserve_declarations(
        self,
        node: ast.expr | ast.If | ast.For,
        *,
        skipped: list[ast.stmt] | list[ast.expr],
    ) -> None:
        assert isinstance(node, ExtendedAST)
        if self._reserving and isinstance(node, ast.If):
            return
        source = node._static_source or node
        if source in self._reserved_paths or source._type_info is not None:
            return
        self._reserved_paths.add(source)
        # Unreachable metadata can itself be invalid, for instance a
        # subscript into an empty tuple. Only a reached call must validate.
        with contextlib.suppress(exc.Base):
            _ConfigDeclarations(self).reserve(node, skipped)

    def _shared_static_body(self) -> bool:
        # An arm skipped by the representative step can be reached by
        # another step that uses these very same annotations.
        return any(
            isinstance(parent, ast.For)
            and parent._static_steps is None
            and isinstance(parent.iter, ExtendedAST)
            and isinstance(parent.iter._type_info, SequenceType)
            for parent in ExtendedAST.current()
        )

    def _type_skipped_expression(self, node: ast.expr) -> None:
        if self.device_loop_depth and not self._shared_static_body():
            self._reserve_declarations(node, skipped=[node])
            return
        # A reused host wrapper can take another path. Keep annotations
        # without leaking a walrus or an unbound read.
        with (
            self.swap_scope(self.scope.clone()),
            contextlib.suppress(exc.UndefinedVariable),
        ):
            self.visit(node)

    def visit_BoolOp(self, node: ast.BoolOp) -> TypeInfo:
        values = [self.visit(node.values[0])]
        for i, value in enumerate(node.values[1:], 1):
            try:
                stop = values[-1].truth_value() == isinstance(node.op, ast.Or)
            except NotImplementedError:
                stop = False
            if stop:
                # A skipped operand need not even be valid on this step.
                if self.device_loop_depth and not self._shared_static_body():
                    self._reserve_declarations(node, skipped=node.values[i:])
                    break
                # Keep the normal per-operand joins in the copy: if a
                # mutable global changes, any operand may be the last
                # one executed, even when two writes cancel each other.
                skipped = self.scope.clone()
                with (
                    self.swap_scope(skipped),
                    contextlib.suppress(exc.UndefinedVariable),
                ):
                    for tail in node.values[i:]:
                        self.push_scope()
                        self.visit(tail)
                        self.pop_scope_merge()
                # Only bindings that already existed can reach the host
                # via this skipped path, including enclosing block locals.
                prior = self.scope.extract_locals()
                for name, info in skipped.variables.items():
                    if name in prior and self.scope.maybe_get(name) is not None:
                        self.scope.set(name, info)
                break
            self.push_scope()
            values.append(self.visit(value))
            self.pop_scope_merge()

        result = values[0]
        for value in values[1:]:
            result = self._bool_op(node.op, result, value)
        return result

    def visit_Compare(self, node: ast.Compare) -> TypeInfo:
        if (
            self.device_loop_depth
            and len(node.ops) > 1
            and not self._shared_static_body()
        ):
            left = self.visit(node.left)
            result = None
            for index, (op, operand) in enumerate(
                zip(node.ops, node.comparators, strict=True)
            ):
                right = self.visit(operand)
                part = self._compare(op, left, right)
                result = (
                    part if result is None else self._bool_op(ast.And(), result, part)
                )
                if isinstance(part, LiteralType) and not part.truth_value():
                    self._reserve_declarations(
                        node, skipped=node.comparators[index + 1 :]
                    )
                    break
                left = right
            assert result is not None
            return result
        comparators = [
            self.visit(node.left),
            *[self.visit(comparator) for comparator in node.comparators],
        ]
        if self.device_loop_depth == 0 and any(
            not isinstance(op, CMP_IS)
            and (isinstance(left, TensorType) or isinstance(right, TensorType))
            for op, (left, right) in zip(
                node.ops, itertools.pairwise(comparators), strict=True
            )
        ):
            warning(exc.TensorOperationInWrapper)
        result = self._compare(node.ops[0], comparators[0], comparators[1])
        for i in range(2, len(comparators)):
            new_result = self._compare(
                node.ops[i - 1],
                comparators[i - 1],
                comparators[i],
            )
            result = self._bool_op(ast.And(), result, new_result)
        active_nodes = ExtendedAST.current()
        if (
            # Only the asserted test itself, at function scope and before the
            # first kernel launch, is guaranteed to dominate that launch.
            self.device_loop_count == 0
            and len(active_nodes) == 2
            and isinstance(active_nodes[0], ast.Assert)
            and active_nodes[0].test is node
            and all(isinstance(op, ast.Eq) for op in node.ops)
        ):
            for left, right in itertools.pairwise(comparators):
                self.constrain_assert_equal(left, right)
        return result

    def constrain_assert_equal(self, left: TypeInfo, right: TypeInfo) -> None:
        if isinstance(left, SymIntType) and isinstance(right, SymIntType):
            left_symbol = left.to_sympy()
            right_symbol = right.to_sympy()
            if isinstance(left_symbol, sympy.Symbol) and isinstance(
                right_symbol, sympy.Symbol
            ):
                # A later tile can read both sizes before any range changes.
                # Invalidate cached resolutions when the assertion unifies them.
                shape_env = CompileEnvironment.current().shape_env
                shape_env._set_replacement(
                    right_symbol, shape_env.replace(left_symbol), "assert"
                )
        elif isinstance(left, SequenceType) and isinstance(right, SequenceType):
            # Two filtered lists may both be empty. Their representative
            # elements need never have been compared at runtime.
            if (
                left.contains_approximate_contents()
                or right.contains_approximate_contents()
            ):
                return
            if len(left.element_types) == len(right.element_types):
                for left_element, right_element in zip(
                    left.unpack(), right.unpack(), strict=True
                ):
                    self.constrain_assert_equal(left_element, right_element)

    def _contains_range_observation(self, value: TypeInfo | None) -> bool:
        if id(value) in self.range_results or id(value) in self.range_shapes:
            return True
        if not self.range_symbols:
            return False
        if isinstance(value, NumericType):
            return not self.range_symbols.isdisjoint(value.to_sympy().free_symbols)
        if isinstance(value, TensorType):
            tensor = value.fake_value
            return (
                tensor.layout == torch.strided
                and not tensor.is_nested
                and any(
                    isinstance(word, torch.SymInt)
                    and not self.range_symbols.isdisjoint(word._sympy_().free_symbols)
                    for word in (*tensor.size(), *tensor.stride())
                )
            )
        if isinstance(value, SequenceType):
            return any(self._contains_range_observation(v) for v in value.element_types)
        if isinstance(value, DictType):
            return any(
                self._contains_range_observation(v)
                for v in value.element_types.values()
            )
        return False

    def _capture_host_read(
        self, node: ast.expr, *, rank: int | None = None
    ) -> NameOrigin:
        if node not in self.host_reads:
            if not self.host_read_names:
                code = self.func.fn.__code__
                self.host_read_names.update(
                    (
                        *code.co_names,
                        *code.co_varnames,
                        *code.co_freevars,
                        *code.co_cellvars,
                    )
                )
            name = f"_helion_range_value_{len(self.host_reads)}"
            while name in self.host_read_names:
                name += "_"
            self.host_read_names.add(name)
            # The value's rank at this statement can differ from its
            # final rank after subsequent host metadata mutations.
            self.host_reads[node] = (name, rank)
        name, first_rank = self.host_reads[node]
        if rank is not None and first_rank is not None and rank != first_rank:
            raise exc.TracedArgNotSupported(
                "a computed host expression with different ranks at the same source location"
            )
        if any(
            isinstance(scope, (ast.DictComp, ast.ListComp, ast.GeneratorExp))
            for scope in ExtendedAST.current()
        ):
            return _LocalRead(name)
        return NameOrigin(name)

    def _runtime_range_dimension(
        self, node: ast.expr, result: TypeInfo, element: int | None
    ) -> TypeInfo:
        if not (
            isinstance(result, SymIntType)
            or isinstance(result, LiteralType)
            and type(result.value) is int
        ):
            return result
        raw = result.proxy()
        assert isinstance(raw, (int, torch.SymInt))
        base = self._capture_host_read(node)
        origin = base if element is None else GetItemOrigin(base, element)
        env = CompileEnvironment.current()
        if node in self.layout_bounds and isinstance(raw, torch.SymInt):
            # Arithmetic over the trace-only reads is unbacked, but its
            # operands have real hints. Keep that extent for autotuning.
            hinted = raw.node.expr.xreplace(shape_env_var_hints(env.shape_env))
            if isinstance(hinted, sympy.Integer):
                raw = int(hinted)
        scalar = SymIntType(origin, env.create_unbacked_symint(env.size_hint(raw)))
        scalar.populate_symbol_origins(origin)
        self.range_symbols.update(scalar.value._sympy_().free_symbols)
        return scalar

    def _runtime_range_sequence(
        self, node: ast.expr, sample: SequenceType
    ) -> SequenceType:
        # A computed record can supply the whole grid. Read its fields
        # from the same host result, after checking the rank.
        self._capture_host_read(node, rank=len(sample.element_types))
        return SequenceType(
            self.origin(),
            tuple(
                self._runtime_range_dimension(node, item, dim)
                for dim, item in enumerate(sample.element_types)
            ),
        )

    def _record_iteration_update(self, receiver: torch.Tensor) -> None:
        if self._reserving:
            return
        # A private target can mutate a tensor read from the outer scope.
        # Record the actual receiver while the first pass still has that
        # tensor. A later type join can replace it with a fresh fake.
        for owner, child in itertools.pairwise(ExtendedAST.current()):
            if owner._static_steps is None or isinstance(owner, ast.While):
                continue
            if isinstance(owner, ast.For):
                iterable = owner.iter
            else:
                assert isinstance(owner, (ast.ListComp, ast.GeneratorExp, ast.DictComp))
                iterable = owner.generators[0].iter
            if child is iterable:
                continue
            if iterable not in self._iter_inputs:
                # Build this index only for loops with in-place updates,
                # once per display even when every step updates a tensor.
                inputs = _IterationInputs()
                inputs.visit(iterable)
                self._iter_inputs[iterable] = inputs
            names = self._iter_inputs[iterable].names.get(receiver)
            if names:
                if owner._iteration_updates is None:
                    owner._iteration_updates = {}
                owner._iteration_updates.update(names)

    def visit_Call(self, node: ast.Call) -> TypeInfo:
        func = self.visit(node.func, callee_of=node)
        if (
            self.device_loop_depth
            and isinstance(func, TensorAttributeType)
            and func.attr().endswith("_")
            and not func.attr().endswith("__")
        ):
            self._record_iteration_update(func.tensor.fake_value)

        # Check for calling a Helion kernel from within another Helion kernel
        if isinstance(func, CallableType) and isinstance(func.value, Kernel):
            raise exc.NestedKernelCallsNotSupported

        if (
            self.device_loop_depth == 0
            and isinstance(func, CallableType)
            and is_api_func(func.value)
            and any(keyword.arg is None for keyword in node.keywords)
        ):
            # Host code generation binds an API call's keywords by name; device
            # code (WalkDeviceAST.visit_Call) expands ``**`` itself.
            raise exc.InvalidAPIUsage(
                f"hl.{func.value.__name__}() does not accept ** keyword unpacking "
                "in host code: pass its arguments directly in the call instead."
            )

        unhandled = []
        args = []
        kwargs: dict[int | str, TypeInfo] = {}
        exact_keywords: set[str] = set()
        signature = None
        if (
            self.device_loop_depth
            and isinstance(func, CallableType)
            and any(k.arg is None for k in node.keywords)
        ):
            target = get_device_func_replacement(func.value) or func.value
            if is_api_func(target):
                signature = target._signature
        approximate_expansion = False
        for arg in node.args:
            if isinstance(arg, ast.Starred):
                arg_type = self.visit(arg.value)
                if isinstance(arg_type, SequenceType):
                    approximate_expansion |= arg_type.contains_approximate_contents()
                    args.extend(arg_type.element_types)
                else:
                    unhandled.append(arg_type)
            else:
                args.append(self.visit(arg))
        declared_keywords = None
        occupied: set[str] = set()
        if signature is not None:
            params = signature.parameters.values()
            positional = [
                p
                for p in params
                if p.kind
                in (
                    inspect.Parameter.POSITIONAL_ONLY,
                    inspect.Parameter.POSITIONAL_OR_KEYWORD,
                )
            ]
            occupied = {
                p.name
                for p in positional[: len(args)]
                if p.kind == inspect.Parameter.POSITIONAL_OR_KEYWORD
            }
            if all(p.kind != inspect.Parameter.VAR_KEYWORD for p in params):
                declared_keywords = {
                    p.name
                    for p in params
                    if p.kind
                    in (
                        inspect.Parameter.POSITIONAL_OR_KEYWORD,
                        inspect.Parameter.KEYWORD_ONLY,
                    )
                }
        for kwarg in node.keywords:
            if kwarg.arg is None:
                kwarg_type = self.visit(kwarg.value)
                if isinstance(kwarg_type, DictType):
                    approximate_expansion |= kwarg_type.contains_approximate_contents()
                    # A symbolic index in a static loop can select a different
                    # dict on every iteration, even when its representative
                    # DictType is marked exact. Only a literal here establishes
                    # its keys. The device walk checks evaluated mappings.
                    literal_keys = set()
                    if self.device_loop_depth and isinstance(kwarg.value, ast.Dict):
                        literal_keys = {
                            key.value
                            for key in kwarg.value.keys
                            if isinstance(key, ast.Constant)
                        }
                        exact_keywords.update(
                            checked_call_keyword(name, exact_keywords)
                            for name in literal_keys
                        )
                    if self.device_loop_depth:
                        # Other mappings may be represented by a different
                        # static iteration. Python cannot pass a non-string
                        # name during typing; the walk checks the actual keys.
                        kwargs.update(
                            (k, v)
                            for k, v in kwarg_type.element_types.items()
                            if isinstance(k, str)
                            and (
                                k in literal_keys
                                or (
                                    k not in exact_keywords
                                    and k not in occupied
                                    and (
                                        declared_keywords is None
                                        or k in declared_keywords
                                    )
                                )
                            )
                        )
                    else:
                        kwargs.update(kwarg_type.element_types)
                else:
                    unhandled.append(kwarg_type)
            else:
                kwargs[kwarg.arg] = self.visit(kwarg.value)
                if self.device_loop_depth:
                    exact_keywords.add(checked_call_keyword(kwarg.arg, exact_keywords))
        if unhandled:
            raise exc.TypeInferenceError(
                "Failed to unpack */** args to function, got: "
                + ", ".join(map(str, unhandled))
            )
        if (
            isinstance(func, CallableType)
            and self.origin().is_device()
            and (replacement := get_device_func_replacement(func.value))
        ):
            if func.value is print and "prefix" in kwargs:
                raise exc.TypeInferenceError(
                    "'prefix' is an invalid keyword argument for print()"
                )
            func = CallableType(func.origin, replacement)

        if node in self.range_sites and any(
            isinstance(item, LiteralType) and range_scalar_needs_observation(item.value)
            for item in (*args, *kwargs.values())
        ):
            self.observed_range_sites.add(node)
        # A comparison can choose a different shape on the next call.
        # Only tensor results can use an example here: their rank is
        # checked and the launch observes the actual layout below.
        selected_shape = False
        reshape_input: torch.Tensor | None = None
        if (
            not self.device_loop_depth
            and "out" not in kwargs
            and any(
                isinstance(arg, SequenceType) and not arg.contents_exact
                for arg in (*args, *kwargs.values())
            )
        ):
            methods = (
                "new_tensor",
                "new_empty",
                "new_zeros",
                "new_ones",
                "new_full",
                "view",
                "reshape",
                "expand",
                "repeat",
                "permute",
            )
            position = None
            if isinstance(func, TensorAttributeType) and func.attr() in methods:
                position = 0
                if func.attr() == "reshape":
                    reshape_input = func.tensor.fake_value
            elif isinstance(func, CallableType):
                fn = func.value
                if any(
                    fn is factory
                    for factory in (
                        torch.empty,
                        torch.zeros,
                        torch.ones,
                        torch.full,
                        torch.rand,
                        torch.randn,
                        torch.empty_strided,
                    )
                ):
                    position = 0
                elif (
                    fn is torch.reshape
                    or fn is torch.permute
                    or any(fn is getattr(torch.Tensor, name) for name in methods)
                ):
                    position = 1
                    if fn is torch.reshape or fn is torch.Tensor.reshape:
                        receiver = (
                            args[0]
                            if args
                            else next(
                                (
                                    kwargs[name]
                                    for name in ("input", "x", "x1", "a")
                                    if name in kwargs
                                ),
                                None,
                            )
                        )
                        if isinstance(receiver, TensorType):
                            reshape_input = receiver.fake_value
                elif (
                    isinstance(fn, types.BuiltinFunctionType)
                    and isinstance(fn.__self__, torch.Tensor)
                    and fn.__name__ in methods
                ):
                    position = 0
                    if fn.__name__ == "reshape":
                        reshape_input = fn.__self__
            if isinstance(func, CallableType) and (
                func.value is language_module.tile or func.value is language_module.grid
            ):
                # The grid consumes each coordinate separately. Observe the
                # selected record once, before reading any of its fields.
                def observe(site: ast.expr, arg: SequenceType) -> SequenceType:
                    sample = arg.shape_sample
                    if sample is None:
                        raise exc.TracedArgNotSupported(
                            "a runtime-selected grid without a fixed rank"
                        )
                    observed = self._runtime_range_sequence(site, sample)
                    # The grid validator and code generator read the AST
                    # argument's metadata independently of this call.
                    assert isinstance(site, ExtendedAST)
                    site._type_info = observed
                    return observed

                for pos, arg in enumerate(args):
                    if isinstance(arg, SequenceType) and arg.record_choices:
                        if len(args) != len(node.args):
                            raise exc.TracedArgNotSupported(
                                "a runtime-selected grid without a fixed rank"
                            )
                        args[pos] = observe(node.args[pos], arg)
                for kw in node.keywords:
                    if kw.arg in ("step", "block_size"):
                        step = kwargs[kw.arg]
                        if isinstance(step, SequenceType) and step.record_choices:
                            kwargs[kw.arg] = observe(kw.value, step)
            if position is not None:
                key = next(
                    (
                        name
                        for name in ("shape", "dims", "repeats", "data")
                        if name in kwargs
                    ),
                    "size",
                )
                shape = args[position] if len(args) > position else kwargs.get(key)
                if isinstance(shape, SequenceType) and not shape.contents_exact:
                    # Slicing, sorting or iterating a selected record can
                    # erase its alternatives. The fields then give only
                    # a sample. Read the result's actual geometry below.
                    sample = shape.shape_sample
                    if sample is None and not shape.record_choices:
                        sample = SequenceType(self.origin(), shape.element_types)
                    if sample is not None:
                        selected_shape = True
                        if len(args) > position:
                            args[position] = sample
                        else:
                            kwargs[key] = sample
        # Keep one config slot per loop or block declaration. A fragment
        # is a value: two steps may register different tunables. Only
        # expanded metadata has the additional replay check in the walk.
        assert isinstance(node, ExtendedAST)
        shared = (
            (node._static_source is not None or node in self._declarations)
            and self.device_loop_depth
            and isinstance(func, CallableType)
            and (
                is_api_func(func.value)
                and (
                    func.value._is_device_loop
                    or func.value is language_module.register_block_size
                )
                or any(func.value is cls for cls in _BUILTIN_TUNABLE_FRAGMENTS)
                and (
                    any(kw.arg is None for kw in node.keywords)
                    or any(isinstance(arg, ast.Starred) for arg in node.args)
                )
            )
        )
        if shared:
            source = node._static_source or node
            first = source._type_info or self._declarations.get(source)
            if first is not None:
                if (
                    isinstance(first, IterType)
                    and not self._reserving
                    and isinstance(func, CallableType)
                    and func.value is language_module.tile
                ):
                    block = args[2] if len(args) > 2 else kwargs.get("block_size")
                    if block is not None:
                        _ConfigDeclarations.activate_fixed_blocks(first, block)
                return first
        call_kwargs = cast("dict[str, TypeInfo]", kwargs)
        if isinstance(func, NestedFunctionType):
            result = self._call_nested_function(func, args, call_kwargs)
        elif (
            self.device_loop_depth
            and isinstance(func, CallableType)
            and any(owner._static_steps is not None for owner in ExtendedAST.current())
            and any(item.contains_tensor() for item in (*args, *call_kwargs.values()))
        ):
            # A free function or an unbound Tensor method takes the receiver
            # as an argument. Observe actual writes, including wrappers and
            # overloaded ATen calls. Inference tensors have no version counter.
            written: set[torch.Tensor] = set()
            with _TensorWrites(written, set()):
                result = func.propagate_call(tuple(args), call_kwargs, self.origin())
            for receiver in written:
                self._record_iteration_update(receiver)
        else:
            result = func.propagate_call(tuple(args), call_kwargs, self.origin())
        if shared and result is not None:
            source = node._static_source or node
            if not self._reserving or isinstance(result, IterType):
                self._declarations[source] = result
            elif (
                isinstance(result, BlockSizeType) and result.registration_key[2] is None
            ):
                # Reserve the new slot, not the symbolic bounds. The first
                # selected step fixes them and later steps must still agree.
                source._reserved_block_id = result.block_id
        if isinstance(result, (SymIntType, SequenceType)) and (
            isinstance(func, TensorAttributeType)
            and not func.tensor.origin.is_argument()
            or isinstance(func, CallableType)
            and any(
                isinstance(arg, TensorType) and not arg.origin.is_argument()
                for arg in (*args, *kwargs.values())
            )
        ):
            self._note_layout_result(result)
        if (
            not self.device_loop_depth
            and isinstance(result, SymIntType)
            and (
                isinstance(func, TensorAttributeType)
                and func.attr() == "storage_offset"
                or isinstance(func, CallableType)
                and isinstance(
                    storage_offset_receiver(func.value, args, kwargs), TensorType
                )
            )
        ):
            assert isinstance(node, ExtendedAST)
            node._reads_storage_offset = True
        if not self.device_loop_depth and isinstance(result, TensorType):
            kind, native = self._host_callee_kind(node.func)
            owners = self._selected_call_owners(node, kind)
            if (
                owners is None
                and isinstance(func, NestedFunctionType)
                and isinstance(result.origin, NameOrigin)
                and result.origin.name in self.func.compiler_state.selected_results
            ):
                # Observe the nested result in the caller's scope. Its
                # storage already links to the inner call's operands.
                native = result.fake_value in self._tracked_selected_results
                owners = []
            if owners is not None:
                result = self._runtime_tensor_result(
                    node, result, base=None, selected_owners=owners
                )
            elif selected_shape:
                # A reshape that copied for the sample shape may be a view at
                # launch. The other supported calls always allocate or always
                # alias, so their sample already identifies the storage owner.
                result = self._runtime_tensor_result(node, result, base=reshape_input)
            if native:
                env = CompileEnvironment.current()
                if owners is not None:
                    self._tracked_selected_results.add(result.fake_value)
                if owners is not None or env.tensor_storage_is_compiler_allocated(
                    result.fake_value
                ):
                    env.tracked_host_calls.add(node)
        if (
            approximate_expansion
            and not isinstance(result, CollectionType)
            and not _is_discarded_host_result(self.origin())
        ):
            raise exc.TracedArgNotSupported(
                "a non-collection result from representative argument expansion"
            )
        if approximate_expansion and isinstance(result, CollectionType):
            # */** expansion removes the collection wrapper before the call,
            # but its representative argument list still cannot prove contents.
            # A nested function may return another variable's type object.
            result = result.with_approximate_contents(length_projection_safe=False)
            if isinstance(func, CallableType) and any(
                func.value is builtin for builtin in (list, tuple, dict)
            ):
                result.length_projection_safe = True
        if (
            self.device_loop_depth == 0
            and isinstance(func, CallableType)
            and func.value is len
            and len(node.args) == 1
            and not kwargs
            and isinstance(args[0], CollectionType)
            and args[0].length_projection_safe
            and not args[0].contents_exact
            and isinstance(result, SymIntType)
        ):
            # A loop bound can consume len(vals) before any local assignment
            # gives its fresh symbol a name. Read the existing host collection;
            # never rerun its comprehension or producing helper.
            collection_origin = self._host_collection_origin(node.args[0])
            if collection_origin is not None:
                result.populate_symbol_origins(
                    CollectionLengthOrigin(collection_origin)
                )
            elif isinstance(args[0], SequenceType) and args[0].record_choices:
                result.populate_symbol_origins(self._capture_host_read(node))
        if (
            self.range_shapes
            and not self.device_loop_depth
            and isinstance(result, TensorType)
            and isinstance(func, CallableType)
            and any(
                func.value is fn
                for fn in (torch.empty, torch.zeros, torch.ones, torch.full)
            )
            and any(id(arg) in self.range_shapes for arg in (*args, *kwargs.values()))
        ):
            # The allocation inherits the executed whole shape, including its rank.
            self.range_results[id(result)] = result
        if (
            not self.device_loop_depth
            and isinstance(result, TypeInfo)
            and isinstance(func, TensorAttributeType)
            and id(func.tensor) in self.range_results
            and isinstance(node.func, ast.Attribute)
        ):
            if func.attr() == "numel" and not args and not kwargs:
                result = self._runtime_range_dimension(node, result, None)
            elif func.attr() == "size":
                if not args and not kwargs and isinstance(result, SequenceType):
                    result = SequenceType(
                        result.origin,
                        tuple(
                            self._runtime_range_dimension(node, item, dim)
                            for dim, item in enumerate(result.element_types)
                        ),
                    )
                    self.range_shapes[id(result)] = result
                elif (
                    isinstance(
                        dim := args[0] if len(args) == 1 else kwargs.get("dim"),
                        LiteralType,
                    )
                    and type(dim.value) is int
                ):
                    result = self._runtime_range_dimension(node, result, None)
        return result  # pyrefly: ignore [bad-return]

    @staticmethod
    def _note_layout_result(result: TypeInfo) -> None:
        # A helper can return a captured tensor for the caller to
        # inspect. The read then happens outside the helper's mode.
        env = CompileEnvironment.current()
        if env.has_closure_aliases:
            items = (
                result.element_types if isinstance(result, SequenceType) else (result,)
            )
            for item in items:
                if isinstance(item, SymIntType):
                    env.helper_layout_reads.update(
                        _symint_free_symbols(item.value, original=True)
                    )

    def _observe_layout_bound(self, node: ExtendedAST, result: TypeInfo) -> TypeInfo:
        active = ExtendedAST.current()
        root = active[0]
        if not isinstance(root, ast.For) or _device_loop_function(root.iter) is None:
            return result
        env = CompileEnvironment.current()
        if not node._reads_storage_offset:
            # An earlier host statement may have read the offset. Its
            # symbol still identifies the input up to the Python decision.
            if not isinstance(result, NumericType) or not any(
                isinstance(source, TensorPropertySource)
                and source.prop is TensorProperty.STORAGE_OFFSET
                for symbol in result.to_sympy().free_symbols
                if isinstance(symbol, sympy.Symbol)
                for source in env.shape_env.var_to_sources.get(symbol, ())
            ):
                return result
        # Name the complete coordinate, evaluated once by the host, even
        # when int() folded a decision or one arm was skipped.
        for site in active[2:]:  # past the for statement and its loop call
            if isinstance(site, ast.expr) and not isinstance(
                site, (ast.Tuple, ast.List)
            ):
                self.layout_bounds.add(site)
                if node is not site and isinstance(result, SymIntType):
                    # A conversion in the header must not specialize the
                    # offset of a later device read to the trace's value.
                    sample = env.create_unbacked_symint(env.size_hint(result.value))
                    symbol = sample.node.expr
                    assert isinstance(symbol, sympy.Symbol)
                    env.layout_read_exprs[symbol] = result.to_sympy()
                    return SymIntType(result.origin, sample)
                break
        return result

    def _call_nested_function(
        self,
        func: NestedFunctionType,
        args: list[TypeInfo],
        kwargs: dict[str, TypeInfo],
    ) -> TypeInfo:
        func_node = func.func_node
        params = func_node.args
        if kwargs:
            raise exc.StatementNotSupported(
                f"Keyword arguments are not supported when calling nested "
                f"function '{func_node.name}'"
            )
        if len(args) != len(params.args):
            raise exc.TypeInferenceError(
                f"Function '{func_node.name}' expects "
                f"{len(params.args)} arguments, got {len(args)}"
            )
        effective_return = func.find_effective_return()
        caller = self.scope
        self.push_scope()
        assert isinstance(func_node, ExtendedAST)
        self.scope.local_names = self.func.definition.function_locals.get(
            (func_node.name, func_node._location.lineno or 0), frozenset()
        )
        for param, arg_type in zip(params.args, args, strict=True):
            self.scope.set(param.arg, arg_type)
        try:
            result: TypeInfo = NoType(origin=self.origin())
            for stmt in self._statements(func_node.body):
                if isinstance(stmt, ast.Return):
                    result = (
                        self.visit(stmt.value)
                        if stmt.value is not None
                        else NoType(origin=self.origin())
                    )
                    break
                result = self.visit(stmt)
        finally:
            if self.device_loop_depth:
                # A helper's loops may have left local scopes open.
                self.scope = caller
            else:
                self.pop_scope()
        if effective_return is None or effective_return.value is None:
            return NoType(origin=self.origin())
        return result

    def visit_IfExp(self, node: ast.IfExp) -> TypeInfo:
        test = self.visit(node.test)
        try:
            truth = test.truth_value()
        except NotImplementedError:
            body = self.visit(node.body)
            other = self.visit(node.orelse)
            result = body.merge(other)
            if (
                not self.device_loop_depth
                and isinstance(result, SymIntType)
                and isinstance(test, NumericType)
                and any(site in self.layout_bounds for site in ExtendedAST.current())
            ):
                # The host supplies the actual bound. Use the selected arm
                # as its sample instead of the merge's placeholder hint.
                hints = shape_env_var_hints(CompileEnvironment.current().shape_env)
                hint = test.to_sympy().xreplace(hints)
                if not hint.free_symbols:
                    return body if bool(hint) else other
            return result
        # Registration order determines the positions in saved configs.
        if truth:
            body = self.visit(node.body)
            self._type_skipped_expression(node.orelse)
            return body
        self._type_skipped_expression(node.body)
        return self.visit(node.orelse)

    def visit_Attribute(self, node: ast.Attribute) -> TypeInfo:
        value = self.visit(node.value)
        origin = AttributeOrigin(value.origin, node.attr)
        result = value.propagate_attribute(node.attr, origin)
        if (
            node.attr == "shape"
            and isinstance(value, TensorType)
            and not value.origin.is_argument()
        ):
            self._note_layout_result(result)
        if (
            not self.device_loop_depth
            and node.attr == "shape"
            and id(value) in self.range_results
            and isinstance(result, SequenceType)
        ):
            result = SequenceType(
                origin,
                tuple(
                    self._runtime_range_dimension(node, item, dim)
                    for dim, item in enumerate(result.element_types)
                ),
            )
            self.range_shapes[id(result)] = result
        return result

    def visit_NamedExpr(self, node: ast.NamedExpr) -> TypeInfo:
        # x := y
        type_info = self.visit(node.value)
        self._assign(node.target, type_info)
        return type_info

    def _host_collection_origin(self, node: ast.AST) -> Origin | None:
        if isinstance(node, ast.Name):
            info = self.scope.get(node.id)
            if (
                type(info) in (SequenceType, DictType)
                and isinstance(info, CollectionType)
                and info.origin.is_host()
                and info.length_projection_safe
            ):
                return NameOrigin(node.id)
        elif isinstance(node, ast.Subscript):
            base = self._host_collection_origin(node.value)
            assert isinstance(node.slice, ExtendedAST)
            key = node.slice._type_info
            if (
                base is not None
                and isinstance(key, LiteralType)
                and isinstance(key.value, (int, str))
            ):
                return GetItemOrigin(base, key.value)
        return None

    @functools.cached_property
    def _host_index_bindings(
        self,
    ) -> tuple[set[str], dict[str, ast.expr], dict[str, ast.expr | ast.arg | None]]:
        return self._host_bindings()

    def _host_bindings(
        self, *, prune_constexpr: bool = False
    ) -> tuple[set[str], dict[str, ast.expr], dict[str, ast.expr | ast.arg | None]]:
        # A traced representative of a branch, comparison or mutable list
        # does not determine whether Python will index by an int, bool, tuple
        # or sequence on the next call. Inspect immutable source bindings.
        stores: Counter[str] = Counter()
        assignments: list[ast.Assign] = []
        axis_sources: dict[str, ast.expr | ast.arg | None] = {}
        pending: list[ast.AST] = list(self.func.body)
        while pending:
            node = pending.pop()
            if prune_constexpr and isinstance(node, ast.If):
                truth = self._fixed_host_test(node.test)
                if truth is not None:
                    pending.extend(node.body if truth else node.orelse)
                    continue
            if isinstance(node, ast.Assign):
                assignments.append(node)
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        axis_sources[target.id] = node.value
            elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                if node.value is None:
                    # A local declaration, including one of a parameter, does
                    # not assign the name or evaluate its annotation.
                    continue
                axis_sources[node.target.id] = node.value
            pending.extend(ast.iter_child_nodes(node))
            if isinstance(node, ast.Name) and isinstance(
                node.ctx, (ast.Store, ast.Del)
            ):
                stores[node.id] += 1
            elif isinstance(node, ast.arg):
                # An inlined nested function can shadow the outer name.
                stores[node.arg] += 1
                axis_sources[node.arg] = node
            elif isinstance(node, (ast.FunctionDef, ast.ClassDef, ast.ExceptHandler)):
                if (bound_name := node.name) is not None:
                    stores[bound_name] += 1
            elif isinstance(node, ast.alias):
                stores[node.asname or node.name.split(".", 1)[0]] += 1
        parameters = {
            node.arg for node in ast.walk(self.func.args) if isinstance(node, ast.arg)
        }
        definitions = {
            target.id: stmt.value
            for stmt in self.func.body
            if isinstance(stmt, ast.Assign)
            and len(stmt.targets) == 1
            and isinstance(target := stmt.targets[0], ast.Name)
            and stores[target.id] == 1
            and target.id not in parameters
        }
        # Keep simple parallel assignments of size expressions, e.g.
        # batch, n = x.size(0), x.size(1). Unpacked shape entries
        # are individual integer dimensions as well.
        for stmt in assignments:
            if not (
                len(stmt.targets) == 1
                and isinstance(stmt.targets[0], (ast.Tuple, ast.List))
            ):
                continue
            targets = stmt.targets[0].elts
            if any(isinstance(t, ast.Starred) for t in targets):
                continue
            rhs = stmt.value
            if isinstance(rhs, (ast.Tuple, ast.List)) and len(rhs.elts) == len(targets):
                values = rhs.elts
            elif isinstance(rhs, ast.Attribute) and rhs.attr == "shape":
                values = [
                    ast.Subscript(
                        value=rhs, slice=ast.Constant(value=i), ctx=ast.Load()
                    )
                    for i in range(len(targets))
                ]
            else:
                continue
            # Starred operands can shift the position of an axis literal.
            positional = not any(isinstance(item, ast.Starred) for item in values)
            for name, expr in zip(targets, values, strict=True):
                if (
                    isinstance(name, ast.Name)
                    and stores[name.id] == 1
                    and name.id not in parameters
                ):
                    definitions[name.id] = expr
                    if positional:
                        axis_sources[name.id] = expr
        # An axis literal can come from inside a nested helper too. Only
        # follow a name if no other binding can have supplied its value.
        for name, count in stores.items():
            if count != 1 or name in parameters or name not in axis_sources:
                axis_sources[name] = None
        return parameters.difference(stores), definitions, axis_sources

    @staticmethod
    def _nested_argument(param: ast.arg) -> ast.expr | None:
        for call in reversed(ExtendedAST.current()):
            if (
                isinstance(call, ast.Call)
                and isinstance(call.func, ExtendedAST)
                and isinstance(fn := call.func._type_info, NestedFunctionType)
                and param in (params := fn.func_node.args.args)
                and len(call.args) == len(params)
                and not any(isinstance(arg, ast.Starred) for arg in call.args)
            ):
                return call.args[params.index(param)]
        return None

    @staticmethod
    def _signed_index_literal(expr: ast.expr) -> int | None:
        sign = 1
        if isinstance(expr, ast.UnaryOp) and isinstance(expr.op, (ast.USub, ast.UAdd)):
            sign = -1 if isinstance(expr.op, ast.USub) else 1
            expr = expr.operand
        return (
            sign * expr.value
            if isinstance(expr, ast.Constant) and type(expr.value) is int
            else None
        )

    def _literal_integer_choice(self, index: ast.expr) -> bool:
        if isinstance(index, ast.Name):
            index = self._host_index_bindings[1].get(index.id, index)
        if not isinstance(index, ast.IfExp):
            return False
        left, right = index.body, index.orelse
        if isinstance(left, ast.Tuple) and isinstance(right, ast.Tuple):
            if len(left.elts) != len(right.elts):
                return False
            entries = [*left.elts, *right.elts]
        else:
            entries = [left, right]
        return all(self._signed_index_literal(entry) is not None for entry in entries)

    def _basic_host_subscript(self, index: ast.expr) -> bool:
        if isinstance(index, ast.Constant) and type(index.value) is bool:
            return True

        def argument(expr: ast.expr) -> TypeInfo | None:
            if isinstance(expr, ast.Name) and expr.id in self._host_index_bindings[0]:
                return self.scope.get(expr.id)
            return None

        def int_value(value: TypeInfo | None) -> bool:
            return isinstance(value, SymIntType) or (
                isinstance(value, LiteralType) and type(value.value) is int
            )

        def stable_tensor(value: TypeInfo | None) -> bool:
            env = CompileEnvironment.current()
            return (
                isinstance(value, TensorType)
                and not env.host_changed_tensor_storage
                and not env.tensor_has_runtime_layout(value.fake_value)
                and env.tensor_storage_provenance(value.fake_value) is not None
            )

        def integer_tensor(value: TensorType) -> bool:
            # Even a no-op squeeze_ on the sample can change rank on reuse.
            # Unpacking a structural proxy can also hide a user __iter__.
            tensor = value.fake_value
            return (
                stable_tensor(value)
                and not self.untraced_host_unpack
                and not CompileEnvironment.current().tensor_may_have_host_write(tensor)
                and tensor.ndim > 0
                and tensor.dtype in (torch.int32, torch.int64)
            )

        resolving: set[str] = set()

        def integer(expr: ast.expr) -> bool:
            if isinstance(expr, ast.Constant):
                return type(expr.value) is int
            if isinstance(expr, ast.Name):
                definition = self._host_index_bindings[1].get(expr.id)
                if definition is None:
                    return int_value(argument(expr))
                if expr.id in resolving:
                    return False
                resolving.add(expr.id)
                try:
                    return integer(definition)
                finally:
                    resolving.remove(expr.id)
            if isinstance(expr, ast.UnaryOp) and isinstance(
                expr.op, (ast.UAdd, ast.USub)
            ):
                return integer(expr.operand)
            if isinstance(expr, ast.BinOp) and isinstance(
                expr.op, (ast.Add, ast.Sub, ast.Mult, ast.FloorDiv, ast.Mod)
            ):
                return integer(expr.left) and integer(expr.right)
            if isinstance(expr, ast.Call) and not expr.keywords:
                if (
                    isinstance(expr.func, ExtendedAST)
                    and isinstance(expr.func._type_info, CallableType)
                    and expr.func._type_info.value is len
                    and len(expr.args) == 1
                ):
                    return stable_tensor(argument(expr.args[0]))
                if isinstance(expr.func, ast.Attribute) and stable_tensor(
                    argument(expr.func.value)
                ):
                    if expr.func.attr == "numel":
                        return not expr.args
                    if expr.func.attr == "size" and len(expr.args) == 1:
                        return self._signed_index_literal(expr.args[0]) is not None
            if (
                isinstance(expr, ast.Subscript)
                and (position := self._signed_index_literal(expr.slice)) is not None
            ):
                if isinstance(expr.value, ast.Attribute) and expr.value.attr == "shape":
                    tensor = argument(expr.value.value)
                    return (
                        isinstance(tensor, TensorType)
                        and stable_tensor(tensor)
                        and -tensor.fake_value.ndim <= position < tensor.fake_value.ndim
                    )
                sequence = argument(expr.value)
                return (
                    type(sequence) is SequenceType
                    and sequence.python_type is tuple
                    and sequence.contents_exact
                    and sequence.length_projection_safe
                    and -len(sequence.element_types)
                    <= position
                    < len(sequence.element_types)
                    and int_value(sequence.element_types[position])
                )
            return False

        def axis_source(expr: ast.expr | None) -> ast.expr | None:
            sources = self._host_index_bindings[2]
            seen: set[str] = set()
            while isinstance(expr, ast.Name) and expr.id in sources:
                if expr.id in seen:
                    return None
                seen.add(expr.id)
                source = sources[expr.id]
                expr = (
                    self._nested_argument(source)
                    if isinstance(source, ast.arg)
                    else source
                )
            return expr

        def fixed_axis(expr: ast.expr) -> bool:
            # A helper or lookup can produce None for just the sample. Follow
            # aliases back to a literal, a kernel argument or torch.newaxis.
            if not (
                isinstance(expr, ExtendedAST)
                and isinstance(info := expr._type_info, LiteralType)
                and (info.value is None or info.value is ...)
            ):
                return False
            source = axis_source(expr)
            if isinstance(source, ast.Attribute) and source.attr == "newaxis":
                base = axis_source(source.value)
                return (
                    isinstance(base, ast.Name)
                    and isinstance(base, ExtendedAST)
                    and isinstance(module := base._type_info, LiteralType)
                    and module.value is torch
                    and module.origin.is_global()
                )
            return (
                isinstance(source, ast.Constant)
                and source.value is info.value
                or isinstance(source, ast.Name)
                and argument(source) is not None
            )

        def scalar(expr: ast.expr) -> bool:
            return (
                integer(expr)
                or isinstance(expr, ast.Constant)
                and (expr.value is None or expr.value is ...)
            )

        if isinstance(index, ast.Name):
            # A local tuple of basic indices is immutable. A local list can
            # change even without a second assignment to its name.
            definition = self._host_index_bindings[1].get(index.id)
            if definition is not None:
                index = definition
                if isinstance(index, ast.List):
                    return False
            else:
                member = argument(index)
                if isinstance(member, TensorType):
                    return integer_tensor(member)
        if (
            isinstance(index, ast.Call)
            and isinstance(index.func, ExtendedAST)
            and isinstance(index.func._type_info, CallableType)
            and index.func._type_info.value is slice
        ):
            # A builtin slice of known integer bounds has the same
            # geometry as its colon spelling, including symbolic bounds.
            return not index.keywords and all(
                integer(arg) or isinstance(arg, ast.Constant) and arg.value is None
                for arg in index.args
            )
        if isinstance(index, ast.Tuple):

            def fixed_entry(part: ast.expr) -> bool:
                if isinstance(part, ast.Slice):
                    return True
                if isinstance(part, ast.List):
                    return all(integer(item) for item in part.elts)
                if isinstance(part, ast.Call):
                    return self._basic_host_subscript(part)
                info = argument(part)
                if isinstance(info, TensorType):
                    return integer_tensor(info)
                return scalar(part)

            unknown = [part for part in index.elts if not fixed_entry(part)]
            if not unknown:
                return True
            # Keep observing the view if a slice next to a fixed axis
            # can change independently, e.g. x[:helper(n), torch.newaxis].
            return all(fixed_axis(part) for part in unknown) and all(
                bound is None or scalar(bound) or fixed_axis(bound)
                for part in index.elts
                if isinstance(part, ast.Slice)
                for bound in (part.lower, part.upper, part.step)
            )
        if isinstance(index, ast.List):
            return all(integer(part) for part in index.elts)
        return scalar(index)

    def _subscript_key(self, container: TypeInfo, key: ast.expr) -> TypeInfo:
        """A compile-time sequence index selects the same item on a read or write."""
        index_type = self.visit(key)
        if (
            self.device_loop_depth
            and isinstance(container, (SequenceType, DictType))
            and not isinstance(container, StackTensorType)
            and isinstance(index_type, SymIntType)
            and isinstance(index := specialize_quotient(index_type.proxy()), int)
        ):
            return LiteralType(index_type.origin, index)
        return index_type

    def visit_Subscript(self, node: ast.Subscript) -> TypeInfo:
        if self._store_target is not None and node is self._store_target[0]:
            _, value_type, compared = self._store_target
        else:
            value_type = self.visit(node.value)
            compared = True
        # Only the device lowering needs one entry per input dimension.
        # Host passes also count written tuples of literal indices. Keep
        # every other host key intact: adding a slice to a computed tuple
        # nests it, changing a basic selection into advanced indexing.
        if isinstance(value_type, TensorType) and (
            self.device_loop_depth
            or isinstance(node.slice, ast.Tuple)
            and _literal_index(node.slice)
        ):
            if isinstance(node.slice, ast.Tuple) and any(
                isinstance(entry, ast.Starred) for entry in node.slice.elts
            ):
                # Only a device subscript gets here with a starred entry.
                # The lowering takes none, and the count below would take
                # it for the index of one dim.
                raise exc.StatementNotSupported("Starred")
            ndim = value_type.fake_value.ndim
            if isinstance(node.slice, ast.Tuple):
                slice_type = self._visit_tensor_index_tuple(node.slice, ndim)
            else:
                slice_type = self._pad_trailing_dims(node, ndim)
        else:
            slice_type = self._subscript_key(value_type, node.slice)
        with (
            CompileEnvironment.current().subscript_that_nothing_compares()
            if not compared
            else contextlib.nullcontext()
        ):
            if (
                not self.device_loop_depth
                and isinstance(value_type, TensorType)
                and not isinstance(node.slice, ast.Slice)
                and (
                    not isinstance(node.slice, ast.Tuple)
                    or not _literal_index(node.slice)
                )
            ):
                choice = self._literal_integer_choice(node.slice)
                if (
                    choice
                    and isinstance(node.slice, ast.IfExp)
                    and (
                        isinstance(slice_type, SymIntType)
                        or isinstance(slice_type, SequenceType)
                        and any(
                            isinstance(item, SymIntType)
                            for item in slice_type.element_types
                        )
                    )
                ):
                    # A view's storage offset can reach a root header
                    # without any assignment giving the choice a name.
                    slice_type.populate_symbol_origins(
                        self._capture_host_read(node.slice)
                    )
                computed = not choice and not self._basic_host_subscript(node.slice)
                # Observe computed results even when the example consumes
                # all dimensions. Preserve PyTorch's check of a full-rank
                # scalar key, including the data-dependent item() diagnostic.
                sample = choice or (
                    computed
                    and (
                        isinstance(slice_type, SequenceType)
                        or isinstance(slice_type, SymIntType)
                        and any(
                            isinstance(
                                scope, (ast.DictComp, ast.ListComp, ast.GeneratorExp)
                            )
                            for scope in ExtendedAST.current()
                        )
                        or self._index_dimensions(slice_type, host=True)
                        < value_type.fake_value.ndim
                    )
                )
                result = value_type.propagate_getitem(
                    slice_type, self.origin(), sample_index=sample
                )
                if computed and isinstance(node.ctx, ast.Load):
                    assert isinstance(result, TensorType)
                    # An advanced-indexing copy in the sample can be a
                    # basic-indexing view of the same tensor at launch.
                    result = self._runtime_tensor_result(
                        node, result, base=value_type.fake_value
                    )
            else:
                result = value_type.propagate_getitem(slice_type, self.origin())
        if (
            self.device_loop_depth == 0
            and isinstance(value_type, CollectionType)
            and not value_type.contents_exact
            and isinstance(slice_type, LiteralType)
            and isinstance(slice_type.value, (int, str))
        ):
            collection_origin = self._host_collection_origin(node.value)
            if collection_origin is not None:
                result.populate_symbol_origins(
                    GetItemOrigin(collection_origin, slice_type.value)
                )
            elif isinstance(value_type, SequenceType) and value_type.record_choices:
                result.populate_symbol_origins(self._capture_host_read(node))
        return result

    def _fixed_host_literal(self, expr: ast.expr) -> LiteralType | None:
        # A literal type alone does not suffice: storage_offset() and mutable
        # module attributes can also have a concrete value during binding.
        if not (
            isinstance(expr, ExtendedAST)
            and isinstance(info := expr._type_info, LiteralType)
            and type(info.value) in (bool, int, float, str, type(None))
        ):
            return None
        # Follow only unconditional facts here. Pruning branches using a
        # predicate cannot be part of proving that same predicate fixed.
        parameters, _, sources = self._host_index_bindings
        pending: list[ast.AST] = [expr]
        visited = set()
        while pending:
            node = pending.pop()
            if node in visited or not isinstance(node, ast.expr):
                continue
            visited.add(node)
            if isinstance(node, ast.Name):
                if (
                    node.id in parameters
                    and node.id in self.func.constexpr_args
                    and type(self.func.constexpr_args[node.id])
                    in (bool, int, float, str, type(None))
                ):
                    continue
                source = sources.get(node.id)
                if isinstance(source, ast.arg):
                    source = self._nested_argument(source)
                if source is None:
                    return None
                pending.append(source)
            elif isinstance(
                node,
                (
                    ast.Constant,
                    ast.UnaryOp,
                    ast.BinOp,
                    ast.Compare,
                    ast.BoolOp,
                    ast.IfExp,
                ),
            ):
                pending.extend(ast.iter_child_nodes(node))
            else:
                return None
        return info

    def _fixed_host_test(self, test: ast.expr) -> bool | None:
        literal = self._fixed_host_literal(test)
        return None if literal is None else bool(literal.value)

    def _fixed_host_item(self, node: ast.Subscript) -> ast.expr | None:
        key = self._fixed_host_literal(node.slice)
        if key is None:
            return None
        container = node.value
        if isinstance(container, ast.Name):
            # A saved list or dict can change without rebinding its name.
            source = self._host_index_bindings[2].get(container.id)
            if not isinstance(source, ast.Tuple):
                return None
            container = source
        if isinstance(container, (ast.Tuple, ast.List)):
            if (
                isinstance(key.value, int)
                and not any(isinstance(item, ast.Starred) for item in container.elts)
                and -len(container.elts) <= key.value < len(container.elts)
            ):
                return container.elts[key.value]
        elif isinstance(container, ast.Dict):
            # A later entry wins. A computed key or ** expansion could
            # overwrite an otherwise fixed entry on the next launch.
            for field, value in zip(
                reversed(container.keys), reversed(container.values), strict=True
            ):
                if field is None or (name := self._fixed_host_literal(field)) is None:
                    return None
                if name.value == key.value:
                    return value
        return None

    def _host_call_source(self, name: str) -> ast.expr | None:
        source = self._host_index_bindings[2][name]
        if source is None:
            # Both arms of an if statement can assign to the same name.
            # Only now are the enclosing tests typed.
            source = self._host_bindings(prune_constexpr=True)[2].get(name)
        return self._nested_argument(source) if isinstance(source, ast.arg) else source

    def _host_callee_kind(
        self, callee: ast.expr
    ) -> tuple[Literal["direct", "lookup", "selected"], bool]:
        """Follow local aliases and constexpr choices to the runtime callee.

        Also keep whether an indirect call resolves to native operations
        whose possible storage owners typing can account for. A user
        function can return a captured tensor outside its operands.
        """
        lookup = False
        seen: set[str] = set()
        while True:
            if isinstance(callee, ast.Attribute):
                # Direct tensor methods propagate their receiver's layout.
                # A saved method can itself capture a selected receiver.
                if (
                    not seen
                    and not lookup
                    and isinstance(callee.value, ExtendedAST)
                    and isinstance(callee.value._type_info, TensorType)
                ):
                    return "direct", False
                callee = callee.value
            elif isinstance(callee, ast.Name):
                assert isinstance(callee, ExtendedAST)
                info = callee._type_info
                if (
                    isinstance(info, NestedFunctionType)
                    and info.func_node.name == callee.id
                ):
                    return "direct", False
                if callee.id not in self._host_index_bindings[2]:
                    # A local alias of a user module attribute reads it again
                    # at launch. Framework imports have a fixed GlobalOrigin.
                    if (
                        (seen or lookup)
                        and info is not None
                        and isinstance(info.origin, AttributeOrigin)
                    ):
                        return "selected", False
                    return ("lookup" if lookup else "direct"), (
                        (bool(seen) or lookup) and self._native_host_receiver(callee)
                    )
                source = self._host_call_source(callee.id)
                if source is None or callee.id in seen:
                    return "selected", False
                seen.add(callee.id)
                callee = source
            elif isinstance(callee, ast.IfExp):
                truth = self._fixed_host_test(callee.test)
                if truth is None:
                    return "selected", all(
                        isinstance(arm, ast.Attribute)
                        and self._native_host_receiver(arm.value)
                        for arm in (callee.body, callee.orelse)
                    )
                callee = callee.body if truth else callee.orelse
            elif isinstance(callee, ast.Subscript):
                item = self._fixed_host_item(callee)
                if item is None:
                    return "selected", False
                lookup = True
                callee = item
            elif (
                isinstance(callee, ast.Call)
                and isinstance(callee.func, ast.Name)
                and callee.func.id not in self._host_index_bindings[2]
                and isinstance(callee.func, ExtendedAST)
                and isinstance(fn := callee.func._type_info, CallableType)
                and isinstance(fn.origin, BuiltinOrigin)
                and fn.value is getattr
                and len(callee.args) == 2
                and (field := self._fixed_host_literal(callee.args[1])) is not None
                and isinstance(field.value, str)
            ):
                lookup = True
                callee = callee.args[0]
            else:
                return "selected", False

    @staticmethod
    def _native_host_receiver(node: ast.expr) -> bool:
        # A module attribute can supply a different bound receiver on reuse.
        if not isinstance(node, ast.Name) or not isinstance(node, ExtendedAST):
            return False
        info = node._type_info
        if isinstance(info, TensorType):
            return isinstance(info.origin, ArgumentOrigin)
        return (
            isinstance(info, LiteralType)
            and info.value is torch
            and isinstance(info.origin, GlobalOrigin)
            and info.origin.name == "torch"
        )

    @staticmethod
    def _host_operand_tensors(node: ast.AST) -> list[torch.Tensor]:
        owners: list[torch.Tensor] = []

        def note(item: TypeInfo) -> None:
            if isinstance(item, TensorType):
                owners.append(item.fake_value)
            elif isinstance(item, TensorAttributeType):
                owners.append(item.tensor.fake_value)
            elif (
                isinstance(item, CallableType)
                and isinstance(
                    item.value,
                    (
                        types.BuiltinMethodType,
                        types.MethodType,
                        types.MethodWrapperType,
                    ),
                )
                and isinstance(item.value.__self__, torch.Tensor)
            ):
                owners.append(item.value.__self__)

        if isinstance(node, ExtendedAST) and node._type_info is not None:
            node._type_info.tree_map(note)
        return owners

    @staticmethod
    def _numeric_literal(arm: ast.expr) -> bool:
        while isinstance(arm, ast.UnaryOp) and isinstance(arm.op, (ast.USub, ast.UAdd)):
            arm = arm.operand
        return isinstance(arm, ast.Constant) and type(arm.value) in (int, float, bool)

    def _selected_call_owners(
        self, call: ast.Call, kind: Literal["direct", "lookup", "selected"]
    ) -> list[torch.Tensor] | None:
        """Collect tensor operands and bound receivers without replaying the call."""
        if kind == "direct":
            return None
        # Even a fixed lookup can apply a view to a runtime choice of inputs.
        selected = kind == "selected"
        env = CompileEnvironment.current()
        owners: list[torch.Tensor] = []
        # Follow the same choices in operands and receivers. A test can
        # choose a destination without itself supplying storage.
        pending: list[ast.AST] = [call.func, *call.args, *call.keywords]
        visited = set()
        while pending:
            node = pending.pop()
            if node in visited:
                continue
            visited.add(node)
            info = node._type_info if isinstance(node, ExtendedAST) else None
            if isinstance(node, ast.IfExp):
                # A sampled scalar can hide a tensor in a skipped arm.
                # Only skip the walk for two literal fill values.
                if self._numeric_literal(node.body) and self._numeric_literal(
                    node.orelse
                ):
                    continue
                truth = self._fixed_host_test(node.test)
                if truth is None:
                    selected = True
                if truth is not False:
                    pending.append(node.body)
                if truth is not True:
                    pending.append(node.orelse)
                continue
            results = self._host_operand_tensors(node)
            owners.extend(results)
            if isinstance(node, ast.Name) and node.id in self._host_index_bindings[2]:
                source = self._host_call_source(node.id)
                if source is None:
                    # An untyped assignment can hide a bound method.
                    selected = True
                    owners.extend(env.input_sources)
                else:
                    pending.append(source)
            elif (
                isinstance(node, (ast.Attribute, ast.Subscript))
                and isinstance(info, TensorType)
                and isinstance(node.value, ExtendedAST)
                and isinstance(node.value._type_info, TensorType)
            ):
                # Tensor views already propagate the receiver's layout.
                pending.append(node.value)
            elif isinstance(node, ast.Subscript):
                item = self._fixed_host_item(node)
                if item is None and isinstance(info, TensorType):
                    selected = True
                pending.append(item or node.value)
            elif isinstance(node, ast.Call) and results:
                # A call can return several views (e.g. split). Follow
                # operands sharing any result storage, stopping only at
                # proven fresh allocations.
                fresh = all(
                    env.tensor_storage_is_compiler_allocated(t) for t in results
                )
                storages = {t.untyped_storage() for t in results}
                for child in ast.iter_child_nodes(node):
                    if isinstance(child, (ast.Starred, ast.keyword)):
                        child = child.value
                    if not fresh or any(
                        t.untyped_storage() in storages
                        for t in self._host_operand_tensors(child)
                    ):
                        pending.append(child)
            elif isinstance(info, (CallableType, TensorAttributeType)) or isinstance(
                node, (ast.Starred, ast.keyword, ast.Tuple, ast.List, ast.Dict)
            ):
                pending.extend(ast.iter_child_nodes(node))
        return owners if selected else None

    def _runtime_tensor_result(
        self,
        node: ast.expr,
        result: TensorType,
        *,
        base: torch.Tensor | None,
        selected_owners: list[torch.Tensor] | None = None,
    ) -> TensorType:
        # A helper, container or mutation can change which axes an index
        # consumes, even with static input shapes. Observe the actual view
        # or copy once, including in a root header. The wrapper checks its
        # rank before using any of this binding's metadata.
        env = CompileEnvironment.current()
        tensor = result.fake_value
        origin = self._capture_host_read(node, rank=tensor.ndim)
        if selected_owners is not None:
            self.func.compiler_state.selected_results.add(origin.name)
        selected = env.host_subscript_tensor(
            node,
            tensor,
            base=tensor if base is None else base,
            selected_owners=selected_owners,
            repeated=isinstance(origin, _LocalRead),
        )
        offset = selected.storage_offset()
        assert isinstance(offset, torch.SymInt)
        SymIntType(origin, offset).populate_symbol_origins(
            TensorStorageOffsetOrigin(origin)
        )
        runtime = TensorType(origin, selected)
        runtime.populate_symbol_origins(origin)
        return runtime

    @staticmethod
    def _index_dimensions(key: TypeInfo, *, host: bool = False) -> int:
        # A Python list of integers selects rows along one axis. Device
        # lowering instead handles a list as a sequence of coordinates.
        if host and isinstance(key, SequenceType) and key.python_type is list:
            return 1
        entries = key.element_types if isinstance(key, SequenceType) else [key]
        return sum(
            not (
                isinstance(entry, LiteralType)
                and entry.value is None
                or host
                and (
                    isinstance(entry, SymBoolType)
                    or isinstance(entry, LiteralType)
                    and (entry.value is Ellipsis or type(entry.value) is bool)
                )
            )
            for entry in entries
        )

    def _visit_tensor_index_tuple(self, sl: ast.Tuple, ndim: int) -> TypeInfo:
        """Type each entry once, then fill the ellipsis or implicit suffix.

        A device key like torch.newaxis (or a local alias of None) consumes
        no input dim. Host tuples get here only for literal indices, where
        a bool also inserts a dim. Device indexing rejects bools separately.
        """
        assert isinstance(sl, ExtendedAST)
        ellipses = [
            i
            for i, elt in enumerate(sl.elts)
            if isinstance(elt, ast.Constant) and elt.value is ...
        ]
        if len(ellipses) > 1:
            raise exc.TypeInferenceError(
                "an index can only have a single ellipsis (...)"
            )
        with sl:
            entries = [self.visit(elt) for elt in sl.elts]
            consumed = sum(
                1
                for entry in entries
                if not (
                    isinstance(entry, LiteralType)
                    and (
                        entry.value is None
                        or entry.value is ...
                        or (
                            not self.device_loop_depth and isinstance(entry.value, bool)
                        )
                    )
                )
            )
            missing = ndim - consumed
            if ellipses and missing < 0:
                raise exc.TypeInferenceError(
                    f"too many indices for tensor of dimension {ndim}"
                )
            if ellipses or missing > 0:
                start = ellipses[0] if ellipses else len(entries)
                stop = start + len(ellipses)
                slices = [
                    create(ast.Slice, lower=None, upper=None, step=None)
                    for _ in range(missing)
                ]
                sl.elts[start:stop] = slices
                entries[start:stop] = [self.visit(elt) for elt in slices]
            return sl.update_type_info(SequenceType(self.origin(), tuple(entries)))

    def _pad_trailing_dims(self, node: ast.Subscript, ndim: int) -> TypeInfo:
        """Type the index once, including when padding creates a new tuple."""
        sl = node.slice
        if isinstance(sl, ast.Slice):
            return self.visit(sl)
        if isinstance(sl, ast.Constant) and sl.value is ...:
            elts: list[ast.expr] = []
            entries: list[TypeInfo] = []
            missing = ndim
        else:
            slice_type = self.visit(sl)
            missing = ndim - self._index_dimensions(slice_type)
            if missing <= 0:
                return slice_type
            elts = [sl]
            entries = [slice_type]
        for _ in range(missing):
            extra = create(ast.Slice, lower=None, upper=None, step=None)
            elts.append(extra)
            entries.append(self.visit(extra))
        node.slice = create(ast.Tuple, elts=elts, ctx=create(ast.Load))
        assert isinstance(node.slice, ExtendedAST)
        return node.slice.update_type_info(SequenceType(self.origin(), tuple(entries)))

    def visit_Slice(self, node: ast.Slice) -> TypeInfo:
        lower = (
            self.visit(node.lower)
            if node.lower is not None
            else LiteralType(self.origin(), None)
        )
        upper = (
            self.visit(node.upper)
            if node.upper is not None
            else LiteralType(self.origin(), None)
        )
        step = (
            self.visit(node.step)
            if node.step is not None
            else LiteralType(self.origin(), None)
        )
        if self.device_loop_depth > 0:
            for bound in (lower, upper, step):
                if isinstance(bound, TensorType):
                    # A loaded value is data dependent: no slice extent exists.
                    raise exc.TensorSliceBound(bound)
        return SliceType(self.origin(), slice(lower, upper, step))

    ################################################################
    # Statements
    ################################################################

    def generic_statement(self, node: ast.AST) -> TypeInfo:
        self.generic_visit(node)
        return NoType(origin=self.origin())

    def visit_Assign(self, node: ast.Assign) -> TypeInfo:
        type_info = self.visit(node.value)
        for target in node.targets:
            self._assign(target, type_info)
        return NoType(origin=self.origin())

    def visit_AnnAssign(self, node: ast.AnnAssign) -> TypeInfo:
        # TODO(jansel): handle constexpr in annotation
        if node.value is not None:
            type_info = self.visit(node.value)
            self._assign(node.target, type_info)
        return NoType(origin=self.origin())

    def visit_AugAssign(self, node: ast.AugAssign) -> TypeInfo:
        assert isinstance(node, ExtendedAST)
        assert isinstance(node.target, ExtendedAST)
        if (
            self.device_loop_depth > 0
            and isinstance(node.op, ast.Add)
            and self._contains_matmul(node.value)
        ):
            warning(exc.TiledKMatmulAccumulationWarning)
        receiver = node.target.copy(ctx=ast.Load())
        try:
            type_info = self.visit(
                create(ast.BinOp, left=receiver, op=node.op, right=node.value)
            )
            if self.device_loop_depth == 0 and isinstance(
                receiver._type_info, TensorType
            ):
                CompileEnvironment.current().host_written_tensors.add(
                    receiver._type_info.fake_value
                )
        except exc.TorchOpTracingError as e:
            # Check if this is a shape mismatch when modifying a host variable in device loop
            if (
                isinstance(node.target, ast.Name)
                and (existing_type := self.scope.maybe_get(node.target.id)) is not None
                and existing_type.origin.is_host()
                and self.device_loop_depth > 0
            ):
                raise exc.CannotModifyHostVariableOnDevice(node.target.id) from e
            raise
        if (
            self.device_loop_depth
            and isinstance(node.target, ast.Name)
            and isinstance(original := receiver._type_info, TensorType)
            and isinstance(type_info, TensorType)
            and (
                self._static_storages
                and original.fake_value.untyped_storage() in self._static_storages
                or node._updates_static_element
            )
        ):
            # The functional result is copied back to the receiver. copy_
            # alone would allow narrowing casts that += rejects in PyTorch.
            dst, src = original.fake_value, type_info.fake_value
            if not torch.can_cast(src.dtype, dst.dtype):
                raise exc.TypeInferenceError(
                    f"Cannot cast an in-place result of type {src.dtype} to {dst.dtype}"
                )
            if src.shape != dst.shape:
                raise exc.TypeInferenceError(
                    f"Cannot update shape {dst.shape} in place with shape {src.shape}"
                )
            type_info = original
            node._updates_static_element = True
            self._record_iteration_update(original.fake_value)
        self._assign(
            node.target,
            type_info,
            loaded=receiver
            if self.device_loop_depth and isinstance(receiver, ast.Subscript)
            else None,
        )
        return NoType(origin=self.origin())

    def visit_Assert(self, node: ast.Assert) -> TypeInfo:
        # Visit the test expression for type checking, but ignore the result
        self.visit(node.test)
        if node.msg is None:
            return NoType(origin=self.origin())
        # Python evaluates the message only where the test fails, and then a launch
        # follows only where a ``try`` catches the error.  With a name that the message
        # assigns again, as in
        #     assert n > 2, (rows := x)
        # a kernel that stores into ``rows`` would store into ``x``.
        # (Behind the message ``self.scope`` can be another one: a nested function with
        # a host loop leaves its own open.)
        scope = self.scope
        before = dict(scope.variables)
        self.visit(node.msg)
        if not any(
            type(outer).__name__ in ("Try", "TryStar")
            for outer in ExtendedAST.current()
        ):
            assigned, scope.variables = scope.variables, before
            for name, info in assigned.items():
                if scope.maybe_get(name) is None:
                    # A later message may read it.
                    scope.set(name, info)
        return NoType(origin=self.origin())

    # pyrefly: ignore [bad-assignment, bad-param-name-override, bad-override-mutable-attribute]
    visit_Raise: _VisitMethod = generic_statement
    # pyrefly: ignore [bad-assignment, bad-param-name-override, bad-override-mutable-attribute]
    visit_Delete: _VisitMethod = generic_statement

    def visit_Pass(self, node: ast.Pass) -> TypeInfo:
        return NoType(origin=self.origin())

    # pyrefly: ignore [bad-assignment]
    visit_TypeAlias: _VisitMethod = generic_statement
    # pyrefly: ignore [bad-assignment, bad-param-name-override, bad-override-mutable-attribute]
    visit_Import: _VisitMethod = generic_statement
    # pyrefly: ignore [bad-assignment, bad-param-name-override, bad-override-mutable-attribute]
    visit_ImportFrom: _VisitMethod = generic_statement

    def visit_Global(self, node: ast.Global) -> TypeInfo:
        # Global statements don't need child visiting since they only declare names
        return NoType(origin=self.origin())

    # TODO(jansel): support lambda
    # pyrefly: ignore [bad-assignment, bad-param-name-override, bad-override-mutable-attribute]
    visit_Lambda: _VisitMethod = generic_visit

    ################################################################
    # Control flow
    ################################################################

    def visit_If(self, node: ast.If) -> TypeInfo:
        test = self.visit(node.test)
        try:
            truth_val = test.truth_value()
            has_truth_val = True
        except NotImplementedError:
            truth_val = None
            has_truth_val = False
        if has_truth_val:
            if self.device_loop_depth and not truth_val:
                self._reserve_declarations(node, skipped=node.body)
            selected = self._body(node.body if truth_val else node.orelse)
            if self.device_loop_depth and truth_val and node.orelse:
                self._reserve_declarations(node, skipped=node.orelse)
            if self.device_loop_depth:
                # A known static condition has only one reaching definition.
                # Remember a formerly symbolic integer for config replay.
                for name, value in selected.variables.items():
                    if (
                        not self._reserving
                        and isinstance(value, LiteralType)
                        and type(value.value) is int
                        and isinstance(
                            before := self.scope.variables.get(name), LiteralType
                        )
                        and type(before.value) is int
                        and before.value != value.value
                    ):
                        self._joined_counters.add((name, value))
                self.scope.overwrite(selected)
            elif self.range_results or self.range_symbols:
                for name, value in selected.variables.items():
                    if self._contains_range_observation(
                        value
                    ) or self._contains_range_observation(
                        self.scope.variables.get(name)
                    ):
                        # Only one arm executed, so retain its actual tensor, shape or scalar.
                        self.scope.set(name, value)
                    else:
                        self.scope.merge({name: value})
            else:
                self.scope.merge(selected)
        else:
            self.scope.merge_if_else(self._body(node.body), self._body(node.orelse))
        return NoType(origin=self.origin())

    def _statements(self, stmts: list[ast.stmt]) -> Iterable[ast.stmt]:
        if self.device_loop_depth and any(isinstance(s, ast.While) for s in stmts):
            return StaticLoopUnroller(self.func).typed_statements(stmts)
        return stmts

    def _body(self, stmts: list[ast.stmt]) -> LocalScope:
        self.push_scope()
        for stmt in self._statements(stmts):
            self.visit(stmt)
        return self.pop_scope()

    def _loop_body(self, stmts: list[ast.stmt]) -> LocalScope:
        self.push_scope()
        exit_scopes = [self.scope]
        for stmt in self._statements(stmts):
            self.visit(stmt)
            if isinstance(stmt, (ast.Break, ast.Continue)):
                exit_scopes.append(self.scope.clone())
        self.pop_scope()
        return functools.reduce(lambda x, y: x.merge(y), exit_scopes)

    def _type_loop_lengths(self, node: ast.For | ast.While, body: LocalScope) -> bool:
        """Join changing padded sizes and report any newly varying axes."""
        env = CompileEnvironment.current()
        shapes = env.logical_factory_shapes
        if not shapes or self.device_loop_depth == 0:
            return False
        added = False
        outer = self.scope.extract_locals()
        for name, after in body.variables.items():
            if not isinstance(after, TensorType):
                continue
            before = outer.get(name)
            if not isinstance(before, TensorType):
                continue
            a, b = before.fake_value, after.fake_value
            if (a not in shapes and b not in shapes) or a.ndim != b.ndim:
                continue
            left, right = shapes.get(a, a.shape), shapes.get(b, b.shape)
            changed = {
                i
                for i, width in enumerate(a.shape)
                if isinstance(width, int)
                and width > 1
                and env.known_equal(width, b.size(i))
                and not env.known_equal(left[i], right[i])
            }
            if changed:
                axes = env.loop_length_axes.setdefault(node, {}).setdefault(name, set())
                if not changed.issubset(axes):
                    added = True
                    axes.update(changed)
                body.variables[name] = before.merge(after, var_name=name)
        return added

    def _type_loop_body(self, node: ast.For | ast.While, *, device: bool) -> LocalScope:
        body = self._loop_body(node.body)
        if device:
            self._type_loop_lengths(node, body)
        # A chain of assignments like a = b; b = c can take more than
        # two trips to propagate a width. Only repeat the ordinary
        # second pass when another carried axis became variable.
        while True:
            with self.swap_scope(body):
                if isinstance(node, ast.While):
                    self.visit(node.test)
                body.merge(self._loop_body(node.body))
            if not device or not self._type_loop_lengths(node, body):
                return body

    def _loop_without_steps(self, node: ast.For) -> TypeInfo:
        """A loop over a sequence known to have no element
        (``hl.static_range(0)``, ``()``) takes no step: its body is never
        reached, and has no element to type its target with.  The body stays
        untyped, as the branch that a constant condition skips does; the
        unrolling of such a loop, in device code, has no element to reach it
        with either.

        The loop's scope, which holds what the sequence's expression bound,
        closes into the enclosing one, and the ``else`` block runs there as
        the statements after the loop do.  (A loop that takes steps leaves
        its scope open: KNOWN_GAPS.md, host-control-flow-binds-as-if-it-ran.
        Nothing of this loop's body needs joining with what came before.)"""
        assert isinstance(node, ExtendedAST)
        node._loop_type = (
            LoopType.HOST if self.device_loop_depth == 0 else LoopType.DEVICE
        )
        self.pop_scope_overwrite()
        for stmt in node.orelse:
            self.visit(stmt)
        return NoType(origin=self.origin())

    def visit_For(self, node: ast.For) -> TypeInfo:
        parent_scope = self.scope
        self.push_scope()
        iter_type = self.visit(node.iter)
        if self.device_loop_depth == 0:
            assert isinstance(node, ExtendedAST)
            node._host_iteration = True
        if iter_type.iterates_nothing():
            return self._loop_without_steps(node)
        if (
            self._reserving
            and isinstance(node.iter, (ast.List, ast.Tuple))
            and isinstance(iter_type, SequenceType)
            and iter_type.contents_exact
        ):
            # Source unrolling assigned the actual elements in order, but
            # reused the body. Thus the target keeps the final element while
            # reads in the body join across steps. Preserve both facts when
            # reconstructing the condition of a skipped declaration.
            self.scope.local_names = frozenset(target_names(node.target))
            for element in iter_type.element_types:
                self._assign(node.target, element)
                for stmt in node.body:
                    self.visit(stmt)
            return NoType(self.origin())
        if (
            self.device_loop_depth
            and isinstance(iter_type, SequenceType)
            and iter_type.contents_exact
            and iter_type.element_types
            and not self._reserving
            and not any(
                isinstance(parent, ast.GeneratorExp) for parent in ExtendedAST.current()
            )
        ):
            # This loop executes in the compiler. Thread assignments through
            # the steps in order, without joining unrelated intermediate
            # values or inventing an index for a representative iteration.
            assert isinstance(node, ExtendedAST)
            node._loop_type = LoopType.DEVICE
            prepare_static_steps(node, len(iter_type.element_types))
            self._saw_step_loop = True
            if (
                node._type_info is None
                and node._static_steps
                and isinstance(node.iter, (ast.List, ast.Tuple))
                and any(isinstance(stmt, ast.If) for stmt in ast.walk(node))
            ):
                # Preserve the declaration order of the shared display body.
                self._reserve_declarations(node, skipped=[node])
            # A display keeps references, including views. Restrict in-place
            # augmented assignment to that lifetime. Step annotations survive
            # the enclosing loop's second pass, where a type join can have
            # replaced a fake tensor by one with fresh storage.
            outer = self._static_storages
            self._static_storages = outer.copy()

            def hold(value: TypeInfo) -> None:
                if isinstance(value, TensorType) and value.origin.is_device():
                    self._static_storages.add(value.fake_value.untyped_storage())

            try:
                iter_type.tree_map(hold)
                for index, element in enumerate(iter_type.element_types):
                    step = static_step(node, index)
                    self._assign(step.target, element)
                    for stmt in self._statements(step.body):
                        self.visit(stmt)
            finally:
                self._static_storages = outer
            # Leave the loop scope open, as for the other forms of
            # visit_For. A nested induction variable can shadow a name
            # from a preceding loop. Do not merge those grid axes in
            # the fixed-point pass of an enclosing loop.
            while self.scope.parent is not parent_scope:
                self.pop_scope_overwrite()
            if node in self._generator_loops and node._type_info is None:
                with self.swap_scope(parent_scope):
                    _ConfigDeclarations(self).check_generator(node)
            return NoType(self.origin())
        self._assign(node.target, iter_type.propagate_iter(self.origin()))
        call_node = node.iter
        fn = _device_loop_function(call_node)
        device_loop = fn is not None

        assert isinstance(node, ExtendedAST)
        if (
            not self.device_loop_depth
            and not device_loop
            and node._loop_type == LoopType.UNSET
        ):
            # Source unrolling deferred displays under an unknown loop.
            # It is a host loop, so its nested displays need the same
            # one-time evaluation as displays outside the loop.
            unroller = StaticLoopUnroller(self.func)
            node.body = unroller.unroll_counted_whiles(node.body)
            node.orelse = unroller.unroll_counted_whiles(node.orelse)
        node._loop_type = (
            LoopType.HOST if self.device_loop_depth == 0 else LoopType.DEVICE
        )
        if fn is not None:
            if node.orelse:
                raise exc.DeviceLoopElseBlock(fn.__qualname__)

            if self.device_loop_depth == 0:
                # A one-element list's loop variable leaked from an earlier root
                # keeps that element's host origin; it is still not a host name.
                self.func.set_local_types(
                    {
                        name: type_info
                        for name, type_info in parent_scope.extract_locals().items()
                        if name not in self.device_names
                    }
                )
                node._loop_type = LoopType.GRID
                node._root_id = self.device_loop_count
                self.device_loop_count += 1
                if len(ExtendedAST.current()) != 1:
                    raise exc.NestedGridLoop
                assert isinstance(call_node, ast.Call)
                self._check_root_tensor_bounds(call_node, fn.__name__)

        env = CompileEnvironment.current()
        outer_root_id = env.typing_root_id
        if device_loop and self.device_loop_depth == 0:
            env.typing_root_id = node._root_id
        if device_loop and self.device_loop_depth > 0:
            self._check_device_loop_collapse(node, fn, iter_type)
        self.device_loop_depth += device_loop
        if device_loop:
            self.device_loop_stack.append(
                (
                    fn is language_module.grid,
                    id(node._static_source or node),
                    _grid_is_literal_one(call_node, fn),
                )
            )
        try:
            _maybe_patch_tensor_factories = (
                patch_tensor_factories
                if (
                    self.device_loop_depth > 0
                    and CompileEnvironment.current().backend.pad_factory_tensors_to_power_of_2
                )
                else contextlib.nullcontext
            )
            with _maybe_patch_tensor_factories():
                body = self._type_loop_body(
                    node, device=node._loop_type == LoopType.DEVICE
                )
                orelse = self._body(node.orelse)
                self.scope.merge_if_else(body, orelse)
        finally:
            self.device_loop_depth -= device_loop
            env.typing_root_id = outer_root_id
            if device_loop:
                self.device_loop_stack.pop()
        return NoType(origin=self.origin())

    def _check_root_tensor_bounds(self, call: ast.Call, api_name: str) -> None:
        """Refuse a tensor in a root loop's range that no host name holds.

        The kernel loads a root loop's tensor bound (or ``hl.grid`` step) from
        a kernel argument, which the launch passes by the host name that holds
        the tensor: a kernel argument, a global, a host variable or an element
        of one.  Call this once ``set_local_types`` has named the host
        variables.  A tensor computed inside the loop call, as in
        ``hl.tile(b[0])``, has no such name, and code generation would fail.
        """
        tensor_to_origin = self.func.tensor_to_origin
        for arg in [*call.args, *(keyword.value for keyword in call.keywords)]:
            if isinstance(arg, ast.Starred):
                arg = arg.value
            assert isinstance(arg, ExtendedAST) and arg._type_info is not None
            for value in tree_leaves(arg._type_info.proxy()):
                if not isinstance(value, torch.Tensor) or value in tensor_to_origin:
                    continue
                source = next(
                    (
                        node
                        for node in ast.walk(arg)
                        if isinstance(node, ExtendedAST)
                        and isinstance(node._type_info, TensorType)
                        and node._type_info.fake_value is value
                    ),
                    arg,
                )
                kind = "grid bound or step" if api_name == "grid" else "tile bound"
                raise exc.InvalidAPIUsage(
                    f"hl.{api_name} argument `{ast.unparse(source)}` is a tensor "
                    f"computed in host code, inside the loop call. A {kind} must be "
                    "an int, a SymInt or a 0-dim tensor argument (or a host "
                    "variable that holds one): pass it to the kernel as a 0-dim "
                    "tensor argument."
                )

    def _check_device_loop_collapse(
        self, node: ast.For, fn: object, iter_type: TypeInfo
    ) -> None:
        """Record a tile loop that collapses under a root ``hl.grid`` loop.

        A tile loop nested under a root-level ``hl.grid`` loop runs every
        tile sequentially inside each grid program.  When the tile
        iterations are independent (no loop-carried accumulator), that is
        pure lost launch parallelism and can be recovered by flattening the
        iteration space.  The carry test is conservative: a loop reading
        and writing the same buffer (``buf[tile] = buf[tile] + ...``) is
        treated as carried even when the read is only the previous root
        graph's output, so such loops stay quiet rather than risk a false
        positive.  A loop whose enclosing device loops start with a
        tile root is not checked (those routinely consume a preceding
        in-kernel stage -- softmax two-pass, welford -- cannot be flattened
        to the grid, and the launch grid is not the ``hl.grid``'s), and a
        nested ``hl.grid`` itself is not checked (the documented sequential
        scalar loop).  Grids whose levels are all literal ``1`` extents are
        exempt: a single program is what the author asked for there.

        The warning is not emitted here: a backend pass may move the tile's
        blocks into the launch grid after lowering (CuTe's
        ``promote_partitioned_output_axis``), which would make the
        warning's claim about the launch grid false.  The candidate loop,
        its block ids and the root graph it lives under are recorded on the
        host function; ``KernelCompiler.emit_collapse_warnings`` emits once
        device IR lowering is done and ``grid_block_ids`` is final.
        """
        if fn is not language_module.tile:
            return
        if getattr(node, "_compiler_inserted", False):
            return
        if not self.device_loop_stack or not self.device_loop_stack[0][0]:
            # Not under a ROOT hl.grid: the outermost device loop is a tile
            # root, so the launch grid is not the hl.grid's and the warning
            # would describe a launch grid this kernel does not have.
            return
        grid_levels = [
            lit_one for is_grid, _, lit_one in self.device_loop_stack if is_grid
        ]
        if all(grid_levels):
            # Every enclosing grid is a literal ``hl.grid(1)``.
            return
        assert isinstance(node, ExtendedAST)
        site = id(node._static_source or node)
        if site in self._recorded_collapse_loops or any(
            loop_id in self._recorded_collapse_loops
            for _, loop_id, _ in self.device_loop_stack
        ):
            # Type propagation visits each loop body twice for its fixed
            # point, and an enclosing loop that already warned covers the
            # nesting under it.  If that enclosing candidate is later
            # skipped at emit (its blocks were promoted to the launch
            # grid), the deeper loops stay quiet by the same rule: one
            # record per collapsed nest.
            return
        if site in self._collapse_carried_loops:
            return
        if _device_loop_has_carried_state(node):
            self._collapse_carried_loops.add(site)
            return
        self._recorded_collapse_loops.add(site)
        root_id = CompileEnvironment.current().typing_root_id
        if root_id is None:
            return
        assert isinstance(iter_type, IterType)
        inner = iter_type.inner  # TypeInfo of the hl.tile() call variable
        if isinstance(inner, SequenceType):
            block_ids = frozenset(
                x.block_id for x in inner.unpack() if isinstance(x, TileIndexType)
            )
        else:
            assert isinstance(inner, TileIndexType)
            block_ids = frozenset({inner.block_id})
        if not block_ids:
            return
        from .host_function import CollapseCandidate
        from .host_function import HostFunction

        HostFunction.current().collapse_candidates.append(
            CollapseCandidate(node=node, root_id=root_id, block_ids=block_ids)
        )

    def visit_While(self, node: ast.While) -> TypeInfo:
        assert isinstance(node, ExtendedAST)
        node._counted_while_trips = None
        self.visit(node.test)
        # A retained loop or branch may have assigned the counter. Its final
        # value can become known only now, after typing the individual steps.
        if (
            self.device_loop_depth
            and isinstance(node.test, ast.Compare)
            and isinstance(node.test.left, ast.Name)
        ):
            name = node.test.left.id
            counter = self.scope.get(name)
            unroller = StaticLoopUnroller(self.func)
            start = None
            if isinstance(counter, LiteralType) and type(counter.value) is int:
                start = counter.value
            elif isinstance(counter, TensorType) and node._counter_start is not None:
                start = unroller.typed_counter_start(
                    node, self.scope.extract_locals().get
                )
            if start is not None:
                node._counted_while_trips = unroller.counted_while_trips(
                    node, {name: start}
                )
            if node._counted_while_trips is not None:
                prepare_counted_while_steps(node, node._counted_while_trips)
                for index in range(node._counted_while_trips):
                    for stmt in self._statements(static_step(node, index).body):
                        self.visit(stmt)
                return NoType(self.origin())
        body = self._type_loop_body(node, device=self.device_loop_depth > 0)
        orelse = self._body(node.orelse)
        self.scope.merge_if_else(body, orelse)
        return NoType(origin=self.origin())

    # pyrefly: ignore [bad-assignment, bad-param-name-override, bad-override-mutable-attribute]
    visit_Break: _VisitMethod = generic_statement
    # pyrefly: ignore [bad-assignment, bad-param-name-override, bad-override-mutable-attribute]
    visit_Continue: _VisitMethod = generic_statement

    def visit_Try(self, node: ast.Try) -> TypeInfo:
        self.scope.merge(self._body(node.body))
        for handler in node.handlers:
            self.push_scope()
            self.visit(handler)
            self.pop_scope_merge()
        self.scope.merge(self._body(node.orelse))
        self.scope.overwrite(self._body(node.finalbody))
        return NoType(origin=self.origin())

    # pyrefly: ignore [bad-assignment]
    visit_TryStar: _VisitMethod = visit_Try

    def _not_on_device_statement(self, node: ast.AST) -> TypeInfo:
        if self.device_loop_depth:
            raise exc.NotAllowedOnDevice(type(node).__name__)
        for child_node in ast.iter_child_nodes(node):
            self.visit(child_node)
        return NoType(origin=self.origin())

    # pyrefly: ignore [bad-assignment, bad-param-name-override, bad-override-mutable-attribute]
    visit_ExceptHandler: _VisitMethod = _not_on_device_statement
    # pyrefly: ignore [bad-assignment, bad-param-name-override, bad-override-mutable-attribute]
    visit_With: _VisitMethod = _not_on_device_statement
    # pyrefly: ignore [bad-assignment, bad-param-name-override, bad-override-mutable-attribute]
    visit_Return: _VisitMethod = _not_on_device_statement

    def _not_supported(self, node: ast.AST) -> TypeInfo:
        raise exc.StatementNotSupported(type(node).__name__)

    @contextlib.contextmanager
    def _comprehension_scope(
        self, target: ast.expr, element: TypeInfo
    ) -> Iterator[None]:
        # Only the iteration target is private. An assignment expression
        # binds in the enclosing function, including in nested comprehensions.
        outer = self.scope
        self.push_scope()
        private = frozenset(target_names(target))
        self.scope.local_names = private
        # A materialized device generator can be consumed more than once.
        # Keep the original host-binding check for its target until it
        # supports lazy iteration, just as we keep the common type check.
        if self.device_loop_depth and any(
            isinstance(parent, ast.GeneratorExp) for parent in ExtendedAST.current()
        ):
            for name in private:
                if (
                    existing := outer.maybe_get(name)
                ) is not None and existing.origin.is_host():
                    self.scope.set(name, existing)
        try:
            self._assign(target, element)
            yield
        finally:
            step = self.pop_scope()
        if not self.device_loop_depth:
            return
        for name, value in step.variables.items():
            if name not in step.local_names:
                self.scope.set(name, value)

    def _evaluate_comprehension(
        self,
        node: ast.ListComp | ast.GeneratorExp,
    ) -> TypeInfo:
        """Helper method to evaluate comprehension type propagation."""
        generator = node.generators[0]
        expression = node.elt
        iter_type = self.visit(generator.iter)
        if (
            self.device_loop_depth
            and not generator.ifs
            and isinstance(iter_type, SequenceType)
            and iter_type.contents_exact
            and (
                iter_type.element_types
                or iter_type.iterates_nothing()
                or isinstance(generator.iter, ast.List)
            )
        ):
            prepare_static_steps(node, len(iter_type.element_types))
            if len(iter_type.element_types) > 1 and (
                self._reserving
                or any(
                    isinstance(parent, ast.GeneratorExp)
                    for parent in ExtendedAST.current()
                )
            ):
                # A materialized generator still requires a common target
                # type and a body that works with it. Otherwise repeated
                # consumption would give wrong answers in newly admitted
                # kernels. Keep this check separate from the actual steps,
                # where each condition can select a different operand.
                common = iter_type.propagate_iter(self.origin())
                with self._comprehension_scope(generator.target, common):
                    self.visit(expression)
            results = []
            for index, element in enumerate(iter_type.element_types):
                step = static_step(node, index)
                with self._comprehension_scope(step.generators[0].target, element):
                    results.append(self.visit(step.elt))
            if isinstance(node, ast.GeneratorExp):
                return GeneratorType(self.origin(), tuple(results))
            return SequenceType(self.origin(), results)
        if iter_type.iterates_nothing():
            if isinstance(node, ast.GeneratorExp):
                # A generator is typed as the sequence of its elements, which
                # is false without any, where a generator object is true.
                raise exc.TypeInferenceError(
                    f"Iteration over {iter_type!s} in a generator expression "
                    "is not supported: it has no elements, and a generator "
                    "without elements would be typed as an empty sequence, "
                    "which is false where a generator is true (a list "
                    "comprehension over it is an empty list)"
                )
            # No element: the filters and the element are never reached and
            # stay untyped; the result has no element either.
            return SequenceType(self.origin(), [], contents_exact=True)

        # Get element type and evaluate expression in scope
        element_type = iter_type.propagate_iter(self.origin())
        with self._comprehension_scope(generator.target, element_type):
            # Process conditional filters (basic validation)
            for if_clause in generator.ifs:
                self.visit(if_clause)

            element_result_type = self.visit(expression)

        # Try to determine exact result by unpacking iterable
        try:
            iterable_elements = self._unpack(iter_type)
            result_elements = []

            for element_type in iterable_elements:
                with self._comprehension_scope(generator.target, element_type):
                    # For now, assume all conditions pass
                    for if_clause in generator.ifs:
                        self.visit(if_clause)
                    result_elements.append(self.visit(expression))

            # If there are conditions, we can't determine exact length
            if generator.ifs and result_elements:
                result_elements = [result_elements[0]]

            return SequenceType(
                self.origin(),
                result_elements,
                contents_exact=not generator.ifs
                and (
                    not isinstance(iter_type, CollectionType)
                    or iter_type.contents_exact
                ),
            )

        except NotImplementedError:
            # Fallback to generic list type
            return SequenceType(
                self.origin(), [element_result_type], contents_exact=False
            )

    def _visit_comprehension(
        self, node: ast.ListComp | ast.GeneratorExp, name: str
    ) -> TypeInfo:
        """Type propagation for list comprehensions and generator expressions."""
        if len(node.generators) != 1:
            raise exc.StatementNotSupported(
                f"{name.capitalize()}s with multiple generators are not supported"
            )
        return self._evaluate_comprehension(node)

    def visit_ListComp(self, node: ast.ListComp) -> TypeInfo:
        result = self._visit_comprehension(node, "list comprehension")
        assert isinstance(node, ExtendedAST)
        if node in self._generator_loops and node._type_info is None:
            _ConfigDeclarations(self).check_generator(node)
        return result

    def _check_generator_context(self, node: ast.AST) -> None:
        assert isinstance(node, ExtendedAST)
        if not self.device_loop_depth or self._reserving or node._type_info is not None:
            return
        parents = ExtendedAST.current()
        # Direct construction and full consumption leave no generator
        # that another step can read. A name or a helper result can escape.
        if (
            isinstance(node, ast.GeneratorExp)
            and isinstance(call := parents[-2], ast.Call)
            and call.args == [node]
            and not call.keywords
            and isinstance(call.func, ExtendedAST)
            and isinstance(fn := call.func._type_info, CallableType)
            and any(fn.value is consume for consume in (sum, tuple, list))
        ):
            return
        # Check both the loop that constructs a generator and a loop that
        # reads one from the surrounding scope, including through a helper.
        for parent in parents:
            if (
                isinstance(parent, (ast.ListComp, ast.For))
                and parent._static_steps is not None
            ):
                self._generator_loops.add(parent)
                return
        if isinstance(node, ast.GeneratorExp) and self._saw_step_loop:
            _ConfigDeclarations(self).check_generator(node)

    def visit_GeneratorExp(self, node: ast.GeneratorExp) -> TypeInfo:
        result = self._visit_comprehension(node, "generator expression")
        if isinstance(result, CollectionType):
            result.length_projection_safe = False
        return result

    def visit_DictComp(self, node: ast.DictComp) -> TypeInfo:
        """Type propagation for dict comprehensions."""
        if len(node.generators) != 1:
            raise exc.StatementNotSupported(
                "Dict comprehensions with multiple generators are not supported"
            )

        generator = node.generators[0]
        iter_type = self.visit(generator.iter)

        try:
            iterable_elements = self._unpack(iter_type)
            if self.device_loop_depth:
                prepare_static_steps(node, len(iterable_elements))
        except NotImplementedError:
            raise exc.StatementNotSupported(
                "Dict comprehensions over non-unpackable iterables are not supported"
            ) from None

        result_elements: dict[str | int, TypeInfo] = {}

        def clear_type_info(n: ast.AST) -> None:
            """Clear _type_info on AST nodes to allow re-visiting with different values."""
            if isinstance(n, ExtendedAST):
                n._type_info = None
            for child in ast.iter_child_nodes(n):
                clear_type_info(child)

        for index, element_type in enumerate(iterable_elements):
            step = static_step(node, index)
            with self._comprehension_scope(step.generators[0].target, element_type):
                for if_clause in step.generators[0].ifs:
                    self.visit(if_clause)
                if not self.device_loop_depth:
                    clear_type_info(node.key)
                    clear_type_info(node.value)
                key_type = self.visit(step.key)
                value_type = self.visit(step.value)
                # Get the literal key value by evaluating with proxy
                try:
                    key = key_type.proxy()
                except (NotImplementedError, TypeError):
                    raise exc.StatementNotSupported(
                        "Dict comprehension keys must evaluate to literals"
                    ) from None
                if not isinstance(key, (str, int)):
                    raise exc.StatementNotSupported(
                        f"Dict comprehension keys must be str or int, got {type(key).__name__}"
                    )
                previous = result_elements.get(key)
                if (
                    generator.ifs
                    or isinstance(iter_type, CollectionType)
                    and not iter_type.contents_exact
                ) and (
                    isinstance(previous, TensorType)
                    and isinstance(value_type, TensorType)
                    or isinstance(previous, (LiteralType, NumericType))
                    and isinstance(value_type, (LiteralType, NumericType))
                    and previous.python_type is value_type.python_type
                    and previous.python_type in (int, float, bool)
                ):
                    # A skipped assignment can leave an earlier value. Join
                    # every possible scalar/tensor instead of baking the last
                    # representative tensor into a later device argument.
                    result_elements[key] = previous.merge(value_type)
                else:
                    result_elements[key] = value_type

        return DictType(
            self.origin(),
            result_elements,
            contents_exact=not generator.ifs
            and (not isinstance(iter_type, CollectionType) or iter_type.contents_exact),
        )

    # TODO(jansel): need to implement these
    # pyrefly: ignore [bad-assignment, bad-param-name-override, bad-override-mutable-attribute]
    visit_SetComp: _VisitMethod = _not_supported

    # pyrefly: ignore [bad-assignment, bad-param-name-override, bad-override-mutable-attribute]
    def visit_FunctionDef(self, node: ast.FunctionDef) -> TypeInfo:
        args = node.args
        if args.vararg:
            raise exc.StatementNotSupported(
                f"*args not supported in nested function '{node.name}'"
            )
        if args.kwarg:
            raise exc.StatementNotSupported(
                f"**kwargs not supported in nested function '{node.name}'"
            )
        if args.posonlyargs:
            raise exc.StatementNotSupported(
                f"Positional-only arguments not supported in nested function '{node.name}'"
            )
        if args.kwonlyargs:
            raise exc.StatementNotSupported(
                f"Keyword-only arguments not supported in nested function '{node.name}'"
            )
        if args.defaults or args.kw_defaults:
            raise exc.StatementNotSupported(
                f"Default arguments not supported in nested function '{node.name}'"
            )
        for stmt in ast.walk(node):
            if isinstance(stmt, (ast.Global, ast.Nonlocal)):
                raise exc.StatementNotSupported(
                    f"'global'/'nonlocal' not supported in nested function "
                    f"'{node.name}'"
                )
        # direct recursion only; mutual recursion is not detected
        for descendant in ast.walk(node):
            if (
                isinstance(descendant, ast.Call)
                and isinstance(descendant.func, ast.Name)
                and descendant.func.id == node.name
            ):
                raise exc.StatementNotSupported(
                    f"Recursive nested function '{node.name}' is not supported"
                )
        # nested defs are inlined using the caller's scope (dynamic scoping).
        func_type = NestedFunctionType(origin=self.origin(), func_node=node)
        self.scope.set(node.name, func_type)
        return func_type

    # pyrefly: ignore [bad-assignment, bad-param-name-override, bad-override-mutable-attribute]
    visit_ClassDef: _VisitMethod = _not_supported
    # pyrefly: ignore [bad-assignment, bad-param-name-override, bad-override-mutable-attribute]
    visit_Yield: _VisitMethod = _not_supported
    # pyrefly: ignore [bad-assignment, bad-param-name-override, bad-override-mutable-attribute]
    visit_YieldFrom: _VisitMethod = _not_supported
    # pyrefly: ignore [bad-assignment, bad-param-name-override, bad-override-mutable-attribute]
    visit_AsyncFunctionDef: _VisitMethod = _not_supported
    # pyrefly: ignore [bad-assignment, bad-param-name-override, bad-override-mutable-attribute]
    visit_AsyncFor: _VisitMethod = _not_supported
    # pyrefly: ignore [bad-assignment, bad-param-name-override, bad-override-mutable-attribute]
    visit_AsyncWith: _VisitMethod = _not_supported
    # pyrefly: ignore [bad-assignment, bad-param-name-override, bad-override-mutable-attribute]
    visit_Await: _VisitMethod = _not_supported
    # pyrefly: ignore [bad-assignment, bad-param-name-override, bad-override-mutable-attribute]
    visit_Match: _VisitMethod = _not_supported
    # pyrefly: ignore [bad-assignment, bad-param-name-override, bad-override-mutable-attribute]
    visit_MatchValue: _VisitMethod = _not_supported
    # pyrefly: ignore [bad-assignment, bad-param-name-override, bad-override-mutable-attribute]
    visit_MatchSingleton: _VisitMethod = _not_supported
    # pyrefly: ignore [bad-assignment, bad-param-name-override, bad-override-mutable-attribute]
    visit_MatchSequence: _VisitMethod = _not_supported
    # pyrefly: ignore [bad-assignment, bad-param-name-override, bad-override-mutable-attribute]
    visit_MatchStar: _VisitMethod = _not_supported
    # pyrefly: ignore [bad-assignment, bad-param-name-override, bad-override-mutable-attribute]
    visit_MatchMapping: _VisitMethod = _not_supported
    # pyrefly: ignore [bad-assignment, bad-param-name-override, bad-override-mutable-attribute]
    visit_MatchClass: _VisitMethod = _not_supported
    # pyrefly: ignore [bad-assignment, bad-param-name-override, bad-override-mutable-attribute]
    visit_MatchAs: _VisitMethod = _not_supported
    # pyrefly: ignore [bad-assignment, bad-param-name-override, bad-override-mutable-attribute]
    visit_MatchOr: _VisitMethod = _not_supported


def _literal_index(index: ast.Tuple) -> bool:
    """Whether the syntax of a tuple index says which dims its entries
    index: every entry is a slice, ``...``, ``None``, a bool or an integer,
    written out."""

    def literal(entry: ast.expr) -> bool:
        if isinstance(entry, ast.Slice):
            return True
        if isinstance(entry, ast.UnaryOp) and isinstance(entry.op, ast.USub):
            entry = entry.operand
            return isinstance(entry, ast.Constant) and type(entry.value) is int
        return isinstance(entry, ast.Constant) and (
            entry.value is ...
            or entry.value is None
            or type(entry.value) in (bool, int)
        )

    return all(literal(entry) for entry in index.elts)


def _is_op_stmt(statement: ast.stmt, result_types: tuple[type[TypeInfo], ...]) -> bool:
    """Whether ``statement`` is a bare call of an op returning one of
    ``result_types`` (e.g. ``hl.barrier()``)."""
    if isinstance(statement, ast.Expr):
        value = statement.value
        type_info = getattr(value, "_type_info", None)
        return isinstance(type_info, result_types)
    return False


def _create_type_propagation(func: HostFunction) -> TypePropagation:
    global_scope = GlobalScope(function=func)
    local_scope = LocalScope(parent=global_scope)
    for name, value in func.params.arguments.items():
        # TODO(jansel): handle specializations/constexpr
        try:
            type_info = TypeInfo.from_example(
                value,
                ArgumentOrigin(name=name, function=func),
            )
        except RecursionError as error:
            # The typing reads an argument's items and fields level by
            # level, as its key does.  An argument that has a key and holds
            # itself gets here: a constexpr dataclass hashed by identity, or
            # one that the bind of a capture does not hash.
            raise _endless_argument_error(func.name, name) from error
        local_scope.set(name, type_info)
    assert not func.fn.__closure__
    return TypePropagation(func, local_scope)


def _check_no_stmts_between_loops(body: list[ast.stmt]) -> None:
    """Raise if host statements other than barriers and PDL ops (which
    ``_place_pdl_ops`` places) appear between top-level for-loops."""
    seen_loop = False
    host_stmt_after_loop = False
    for stmt in body:
        if isinstance(stmt, ast.For):
            if host_stmt_after_loop:
                # TODO(oulgen): This check is too coarse, refine it.
                raise exc.TopLevelStatementBetweenLoops
            seen_loop = True
        elif seen_loop and not _is_op_stmt(stmt, (BarrierResultType, PdlResultType)):
            host_stmt_after_loop = True


def _is_pdl_wait(statement: ast.stmt) -> bool:
    """Whether ``statement`` is a bare ``hl.pdl_wait()``."""
    if not isinstance(statement, ast.Expr):
        return False
    op = getattr(statement.value, "_type_info", None)
    return isinstance(op, PdlResultType) and op.value == "wait"


def _has_tensor_bound(loop: ast.stmt) -> bool:
    """Whether a top-level loop's ``hl.tile`` / ``hl.grid`` takes a tensor as a
    bound (its value is loaded at run time)."""
    call = loop.iter if isinstance(loop, ast.For) else None
    if not isinstance(call, ast.Call):
        return False
    values: list[ast.expr] = []
    for value in [*call.args, *(keyword.value for keyword in call.keywords)]:
        elements = value.elts if isinstance(value, (ast.List, ast.Tuple)) else [value]
        values.extend(elements)
    return any(
        isinstance(getattr(value, "_type_info", None), TensorType) for value in values
    )


def _place_pdl_ops(body: list[ast.stmt]) -> None:
    """Run top level hl.pdl_* ops at entry if they precede the loops, else at
    exit; hl.prefetch_code() prefetches at entry before the first grid loop, or,
    after one, where the kernel reaches the next grid loop (root).  A trigger
    between grid loops also records the root of the next one
    (``pdl_trigger_root``), where a persistent megakernel places it instead of at
    exit."""
    env = CompileEnvironment.current()
    roots = [
        (index, stmt._root_id)
        for index, stmt in enumerate(body)
        if isinstance(stmt, ExtendedAST) and stmt._loop_type == LoopType.GRID
    ]
    # Grid loops ahead of the entry wait are pre-wait loops: they run at entry,
    # before the wait (prefetch only: ``check_pre_wait_loops`` on the device
    # IR), so they are no loop the PDL ops follow.
    wait_at = next(
        (index for index, stmt in enumerate(body) if _is_pdl_wait(stmt)), None
    )
    pre_wait = {at for at, _ in roots if wait_at is not None and at < wait_at}
    if pre_wait:
        assert wait_at is not None
        if not any(at > wait_at for at, _ in roots):
            raise exc.PdlPlacement
        for at in range(wait_at):
            stmt = body[at]
            if _is_op_stmt(stmt, (BarrierResultType,)):
                raise exc.PdlPreWaitLoop("hl.barrier() before hl.pdl_wait()")
            if at in pre_wait and _has_tensor_bound(stmt):
                # Its trip count would be a load before the wait.
                raise exc.PdlPreWaitLoop("a loop bound is a tensor")
        env.pdl_pre_wait_loops = len(pre_wait)
    seen_loop = False
    trigger_root = None
    for index, stmt in enumerate(body):
        ops = [
            node
            for node in ast.walk(stmt)
            if isinstance(node, ast.Call)
            and isinstance(node, ExtendedAST)
            and isinstance(node._type_info, PdlResultType)
        ]
        # A nested op (under a host if or inside a loop) would silently not run.
        if ops and (not isinstance(stmt, ast.Expr) or ops != [stmt.value]):
            raise exc.PdlPlacement
        if isinstance(stmt, ast.For):
            # A host loop is no root: an op after it still runs at entry.
            seen_loop = seen_loop or any(
                at == index and at not in pre_wait for at, _ in roots
            )
            continue
        if not ops:
            continue
        op = ops[0]._type_info
        assert isinstance(op, PdlResultType) and isinstance(op.value, str)
        if seen_loop and op.value == "wait":
            raise exc.PdlPlacement
        later = next((root for at, root in roots if at > index), None)
        between = op.value == "launch_dependents" and seen_loop and later is not None
        if between:
            # Checked on every target: what compiles here compiles anywhere.
            if trigger_root is not None:
                raise exc.PdlPlacement
            trigger_root = later
        if op.value == "prefetch_code":
            if seen_loop and later is None:
                # No code left to prefetch.
                raise exc.PdlPlacement
            # The cubin pass resolves sm_90+ relocations (``.rela.nv.global.init``;
            # older targets emit ``.rel``) of kernels Triton compiles: elsewhere
            # the call does nothing.
            capability = env.ptx_capability
            site = later if seen_loop else None
            if (
                capability is not None
                and capability >= (9, 0)
                and env.backend.uses_triton_compiler
                and site not in env.prefetch_code_sites
            ):
                env.prefetch_code_sites.append(site)
            continue
        # griddepcontrol needs sm_90; older targets run in plain stream order.
        capability = env.backend.pdl_capability(env)
        if capability is not None and capability >= (9, 0):
            (env.pdl_exit if seen_loop else env.pdl_entry).append(op.value)
            env.config_spec.has_explicit_pdl = True
            if between:
                env.pdl_trigger_root = trigger_root
            if index == wait_at and pre_wait and env.backend.uses_triton_compiler:
                # The pre-wait loops run at entry, just before this wait;
                # elsewhere they stay ordinary roots (after the wait).
                env.pdl_pre_wait_roots = len(pre_wait)
                env.pdl_pre_wait_at = len(env.pdl_entry) - 1


def propagate_types(func: HostFunction) -> None:
    # It replaces functions of PyTorch for its time, which two threads cannot do at once.
    with compile_lock, func, enable_python_dispatcher():
        prop = _create_type_propagation(func)
        env = CompileEnvironment.current()
        sites = shape_only_range_calls(func, prop.observed_range_sites)
        prop.observed_range_sites.intersection_update(sites)
        prop.range_sites = sites

        def note_count(count: int) -> None:
            active = ExtendedAST.current()
            if active and isinstance(active[-1], ast.AST):
                prop.observed_range_sites.add(active[-1])

        with (
            preserve_float_operations(env),
            observe_shape_only_arange(
                env.fake_mode,
                lambda: (
                    prop.device_loop_depth == 0
                    and bool(ExtendedAST.current())
                    and ExtendedAST.current()[-1] in sites
                ),
                note_count,
            )
            if sites
            else contextlib.nullcontext(),
        ):
            for stmt in func.body:
                prop.visit(stmt)
        env.inline_config_symbols = frozenset(
            symbol
            for symbol in env.config_value_expressions
            if isinstance(symbol, sympy.Symbol) and symbol not in func.expr_to_origin
        )
        for info in env.block_sizes:
            source = info.block_size_source
            if isinstance(source, FixedBlockSizeSource) and isinstance(
                source.value, torch.SymInt
            ):
                source.varies_with_config = bool(
                    source.value._sympy_().free_symbols & env.inline_config_symbols
                )
        _check_no_stmts_between_loops(func.body)
        _place_pdl_ops(func.body)
        if prop.host_reads:
            materialize_host_reads(func, prop.host_reads, prop.host_read_names)
