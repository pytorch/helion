"""Small, side-effect-free helpers for exact CuTe FX graph matchers."""

from __future__ import annotations

import ast
import dataclasses
from itertools import starmap
import re
import textwrap
from typing import TYPE_CHECKING
from typing import cast

import torch

from ...language import _tracing_ops
from .analysis.match_common import MatchFailure
from .analysis.match_common import match_args

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Sequence

    from ..device_function import DeviceFunction
    from ..device_ir import DeviceIR
    from ..generate_ast import GenerateAST


@dataclasses.dataclass(frozen=True)
class _TensorRef:
    fake: torch.Tensor
    name: str


def through(value: object) -> object:
    """``value`` past the no-op nodes a traced computation carries: aliases, and masking (``_mask_to``, whatever its
    fill).  A matcher that skips masking must say why no masked lane reaches a value its plan computes."""
    while (
        isinstance(value, torch.fx.Node)
        and value.op == "call_function"
        and value.target in (_tracing_ops._mask_to, torch.ops.aten.alias.default)
    ):
        value = value.args[0]
    return value


def node_calling(value: object, target: object, nargs: int, what: str) -> torch.fx.Node:
    """The node computing ``value``, past no-op nodes (``through``), when it calls ``target`` with ``nargs``
    positional arguments and no keywords (``match_common.match_args``); else ``MatchFailure`` naming ``what``, the
    value that differs."""
    node = through(value)
    try:
        match_args(node, target, nargs)
    except MatchFailure:
        raise MatchFailure(what) from None
    return cast("torch.fx.Node", node)


def operand(value: object, target: object, what: str, *constants: object) -> object:
    """``x`` of ``value = target(x, *constants)``, each constant of the same type and value as in the source (a
    bind-time number: a symbolic one, from a module global or a scalar argument, never matches)."""
    node = node_calling(value, target, 1 + len(constants), what)
    if not all(starmap(same_constant, zip(node.args[1:], constants, strict=True))):
        raise MatchFailure(what)
    return through(node.args[0])


def same_constant(arg: object, constant: object) -> bool:
    """``arg`` is ``constant``: a list (FX keeps an ``immutable_list``) of the same items, or a number / dtype of the
    same type and value (so a ``bool`` is not an ``int`` and a symbolic number matches nothing)."""
    if isinstance(constant, list):
        return isinstance(arg, list) and list(arg) == constant
    return type(arg) is type(constant) and arg == constant


def require_same(value: object, expected: object, what: str) -> None:
    """``value`` and ``expected`` are one node, past no-op nodes; else ``MatchFailure`` naming ``what``."""
    if through(value) is not through(expected):
        raise MatchFailure(what)


def _same_ref(lhs: _TensorRef | None, rhs: _TensorRef | None) -> bool:
    return (
        lhs is not None
        and rhs is not None
        and lhs.name == rhs.name
        and lhs.fake is rhs.fake
    )


def _is_call(node: object, target: object) -> bool:
    return (
        isinstance(node, torch.fx.Node)
        and node.op == "call_function"
        and node.target is target
    )


def call_node(node: object, target: object, nargs: int) -> torch.fx.Node | None:
    """``node`` when it calls ``target`` with ``nargs`` positional arguments and no keywords, else None."""
    if (
        isinstance(node, torch.fx.Node)
        and node.target is target
        and len(node.args) == nargs
        and not node.kwargs
    ):
        return node
    return None


def _binary_args(
    node: object, targets: tuple[object, ...], *, exact_arity: bool = True
) -> tuple[object, object] | None:
    """The two operands of a binary ``call_function`` whose target is in ``targets``.

    ``exact_arity=False`` admits calls carrying further positional arguments
    (the chunk-prepare matcher's grammar); the default requires exactly two.
    """
    if (
        not isinstance(node, torch.fx.Node)
        or node.op != "call_function"
        or node.target not in targets
        or (len(node.args) != 2 if exact_arity else len(node.args) < 2)
    ):
        return None
    return node.args[0], node.args[1]


def _is_convert(node: object, source: object, dtype: torch.dtype) -> bool:
    """``convert_element_type(source, dtype)`` with exactly those two arguments."""
    return bool(
        isinstance(node, torch.fx.Node)
        and _is_call(node, torch.ops.prims.convert_element_type.default)
        and node.args == (source, dtype)
    )


def _ancestors(node: object) -> set[torch.fx.Node]:
    """Every node reachable through ``all_input_nodes`` from ``node`` (inclusive).

    A list or tuple of nodes is walked element-wise; any other non-node
    value has no ancestors.
    """
    pending = [node]
    seen: set[torch.fx.Node] = set()
    while pending:
        current = pending.pop()
        if isinstance(current, (list, tuple)):
            pending.extend(current)
            continue
        if not isinstance(current, torch.fx.Node):
            continue
        if current in seen:
            continue
        seen.add(current)
        pending.extend(current.all_input_nodes)
    return seen


def _strip_value_casts(node: object, *, depth: int = 8) -> torch.fx.Node | None:
    """The producer under at most ``depth`` clone / detach / dtype-cast nodes."""
    if not isinstance(node, torch.fx.Node):
        return None
    current = node
    cast_targets = {
        torch.ops.aten.clone.default,
        torch.ops.aten.detach.default,
        torch.ops.prims.convert_element_type.default,
    }
    for _ in range(depth):
        if current.op != "call_function" or current.target not in cast_targets:
            return current
        if not current.args or not isinstance(current.args[0], torch.fx.Node):
            return None
        current = current.args[0]
    return None


def _is_matrix_transpose_of(node: object, source: torch.fx.Node) -> bool:
    current = _strip_value_casts(node)
    if not isinstance(current, torch.fx.Node) or current.op != "call_function":
        return False
    if current.target is torch.ops.aten.t.default:
        return bool(current.args and current.args[0] is source)
    if current.target is torch.ops.aten.permute.default:
        permutation = current.args[1] if len(current.args) >= 2 else None
        return (
            isinstance(permutation, (list, tuple))
            and current.args[0] is source
            and tuple(permutation) == (1, 0)
        )
    if current.target is torch.ops.aten.transpose.int:
        first_dim = current.args[1] if len(current.args) >= 2 else None
        second_dim = current.args[2] if len(current.args) >= 3 else None
        return (
            isinstance(first_dim, int)
            and isinstance(second_dim, int)
            and current.args[0] is source
            and {first_dim, second_dim} in ({0, 1}, {-2, -1})
        )
    return False


def _host_tensor_ref(node: object) -> _TensorRef | None:
    from ...language._tracing_ops import _host_tensor

    if (
        not isinstance(node, torch.fx.Node)
        or node.op != "call_function"
        or node.target is not _host_tensor
        or not node.args
        or not isinstance(node.args[0], str)
    ):
        return None
    value = node.meta.get("val")
    if not isinstance(value, torch.Tensor):
        return None
    return _TensorRef(value, node.args[0])


def _load_ref(node: object) -> _TensorRef | None:
    from ...language import memory_ops

    if not _is_call(node, memory_ops.load):
        return None
    assert isinstance(node, torch.fx.Node)
    return _host_tensor_ref(node.args[0] if node.args else None)


def _store_ref(node: object) -> _TensorRef | None:
    from ...language import memory_ops

    if not _is_call(node, memory_ops.store):
        return None
    assert isinstance(node, torch.fx.Node)
    return _host_tensor_ref(node.args[0] if node.args else None)


def _memory_indices(node: torch.fx.Node) -> tuple[object, ...] | None:
    if len(node.args) < 2 or not isinstance(node.args[1], (list, tuple)):
        return None
    return tuple(node.args[1])


def _tensor_arg(cg: GenerateAST, ref: _TensorRef) -> str:
    """Kernel argument name of a matched host tensor (``ref.name`` preferred)."""
    return cg.device_function.tensor_arg(ref.fake, prefer_name=ref.name).name


def _linear_offsets_fit_i32(
    work_items: int,
    tensor_numels: Sequence[int],
) -> bool:
    """Prove a flattened launch and all emitted signed offsets fit Int32."""

    max_i32 = torch.iinfo(torch.int32).max
    return 0 < work_items <= max_i32 and all(
        numel > 0 and numel - 1 <= max_i32 for numel in tensor_numels
    )


def _xyz_grid_fits(extents: Sequence[int]) -> bool:
    """Prove one physical CUDA XYZ launch fits each architectural dimension."""

    from torch._inductor.runtime.triton_heuristics import (  # type: ignore[import-untyped]
        get_max_y_grid,
    )

    if len(extents) != 3:
        return False
    max_i32 = torch.iinfo(torch.int32).max
    max_yz = get_max_y_grid()
    return (
        0 < extents[0] <= max_i32
        and 0 < extents[1] < max_yz
        and 0 < extents[2] < max_yz
    )


class _GeneratedCodeTemplate:
    """Render raw generated locals without colliding with kernel arguments."""

    def __init__(
        self,
        prefix: str,
        occupied_names: Sequence[str],
        new_var: Callable[[str], str],
    ) -> None:
        self._local_pattern = re.compile(
            rf"(?<![A-Za-z0-9_]){re.escape(prefix)}_[A-Za-z0-9_]+"
        )
        self._occupied_names = frozenset(occupied_names)
        self._new_var = new_var
        self._local_names: dict[str, str] = {}
        self._values: list[tuple[str, str]] = []

    @classmethod
    def for_device_function(
        cls, cg: GenerateAST, prefix: str
    ) -> _GeneratedCodeTemplate:
        """Template whose occupied names are the kernel's current arguments
        and ``cg._extra_params``."""

        df = cg.device_function
        return cls(
            prefix,
            (*(argument.name for argument in df.arguments), *cg._extra_params),
            df.new_var,
        )

    def protect(self, value: str) -> str:
        """Return an invalid-Python sentinel replaced after local renaming."""

        token = f"<HELION_EXACT_VALUE_{len(self._values)}>"
        self._values.append((token, value))
        return token

    def protect_many(self, values: Sequence[str]) -> tuple[str, ...]:
        """``protect`` every value, in order."""

        return tuple(self.protect(value) for value in values)

    def render(self, source: str) -> str:
        def replacement(match: re.Match[str]) -> str:
            name = match.group(0)
            if name not in self._local_names:
                generated = self._new_var(name)
                while generated in self._occupied_names:
                    generated = self._new_var(name)
                self._local_names[name] = generated
            return self._local_names[name]

        source = self._local_pattern.sub(replacement, source)
        for token, value in self._values:
            source = source.replace(token, value)
        return source


@dataclasses.dataclass(frozen=True)
class _ProtectedArguments:
    """A plan's kernel arguments, registered and protected for one generated body."""

    template: _GeneratedCodeTemplate
    placeholder_args: set[str]
    tensors: tuple[str, ...]
    scalars: tuple[str, ...]

    def install(self, df: DeviceFunction, preamble: str, body: str) -> None:
        """Replace the device function's preamble and body with the rendered sources."""

        df.preamble = cast(
            "list[ast.AST]",
            ast.parse(textwrap.dedent(self.template.render(preamble))).body,
        )
        df.body = cast(
            "list[ast.AST]",
            ast.parse(textwrap.dedent(self.template.render(body))).body,
        )
        df.placeholder_args.update(self.placeholder_args)


def _protected_arguments(
    cg: GenerateAST,
    prefix: str,
    tensors: Sequence[_TensorRef],
    scalars: Sequence[object],
) -> _ProtectedArguments:
    """Register ``tensors`` (in order) and ``scalars`` as kernel arguments.

    The template is built after registration so the new argument names count
    as occupied when the generated ``prefix`` locals are renamed.
    """

    df = cg.device_function
    tensor_names = [_tensor_arg(cg, ref) for ref in tensors]
    scalar_names = [df.literal_expr(value) for value in scalars]
    template = _GeneratedCodeTemplate.for_device_function(cg, prefix)
    return _ProtectedArguments(
        template,
        set(tensor_names),
        template.protect_many(tensor_names),
        template.protect_many(scalar_names),
    )


def _canonical_root_axis_ids(
    device_ir: DeviceIR,
    *,
    root_phase_index: int,
    coordinates: Sequence[torch.fx.Node | None],
    expected_extents: Sequence[object],
) -> tuple[int, ...] | None:
    """Prove one whole-root replacement owns its exact logical task domain.

    Whole-root schedules synthesize their launch grid independently of the
    carrier.  Matching the body alone is therefore insufficient: a carrier
    with reordered coordinates, a non-zero start, or a truncated extent would
    otherwise be replaced by a kernel that executes a different task set.
    ``None`` coordinates intentionally leave one axis identified by its
    position only, while still checking its extent and canonical origin.
    """

    import sympy

    from ..compile_environment import CompileEnvironment
    from ..host_function import HostFunction
    from ..indexing_strategy import block_scalar_origin
    from ..indexing_strategy import unit_tile_scalar_origin
    from ..variable_origin import AttributeOrigin
    from ..variable_origin import GlobalOrigin

    if (
        root_phase_index != 0
        or len(device_ir.grid_block_ids) != 1
        or len(device_ir.task_families) != 1
    ):
        return None
    root_grid_ids = tuple(device_ir.grid_block_ids[0])
    task_family = device_ir.task_families[0]
    if (
        len(root_grid_ids) != len(coordinates)
        or len(coordinates) != len(expected_extents)
        or task_family.logical_axis_order != root_grid_ids
    ):
        return None

    env = CompileEnvironment.current()

    def extent_expr(value: object) -> sympy.Expr | None:
        if isinstance(value, torch.SymInt):
            value = value._sympy_()
        if not isinstance(value, (int, sympy.Expr)):
            return None
        result = env.specialize_expr(sympy.sympify(value))
        replacements: dict[sympy.Basic, int] = {}
        for symbol in result.free_symbols:
            origin_info = HostFunction.current().expr_to_origin.get(symbol)
            if origin_info is None:
                continue
            origin = origin_info.origin
            if isinstance(origin, AttributeOrigin) and isinstance(
                origin.value, GlobalOrigin
            ):
                constant = HostFunction.current().fn.__globals__.get(origin.key)
                if type(constant) is int:
                    replacements[symbol] = constant
        if replacements:
            result = env.specialize_expr(result.xreplace(replacements))
        return sympy.simplify(result)

    for block_id, coordinate, expected_extent in zip(
        root_grid_ids,
        coordinates,
        expected_extents,
        strict=True,
    ):
        axis = task_family.axis(block_id)
        axis_extent = extent_expr(axis.extent) if axis is not None else None
        expected_extent_expr = extent_expr(expected_extent)
        if (
            axis is None
            or not axis.canonical_origin
            or axis_extent is None
            or expected_extent_expr is None
            or axis_extent != expected_extent_expr
        ):
            return None
        if coordinate is not None:
            coordinate_value = coordinate.meta.get("val")
            if env.resolve_block_id(coordinate_value) != block_id:
                return None
            # The block is the axis's; which value of the axis the node is, is
            # another question (``block_scalar_origin``).  The replacement
            # reads the task off the launch grid: the tile, or a scalar that
            # is the tile's first element (the callers ask for a block size
            # of one where they take it for the coordinate).  ``tile.end``
            # and ``tile.count`` name the same block and other values.
            if (
                block_scalar_origin(coordinate_value) is not None
                and unit_tile_scalar_origin(coordinate_value) is None
            ):
                return None
    return root_grid_ids
