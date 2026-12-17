"""Sink a host constant fill of a kernel output's unwritten remainder into the kernel.

``grad = torch.empty_like(logits); <device loops store grad[tile_b, tile_l,
tile_v] for tile_l over L = L_ADD_1 - 1 rows>; grad[:, -1, :] = 0`` launches
ATen's fill kernel after the Helion kernel: one more graph node (about 0.7
us per call at the smallest catalogue shapes) for a few kilobytes. When the
kernel's stores provably cover everything but that remainder and the kernel
never reads the tensor, the fill commutes with the kernel's own work, so the
kernel writes it: every thread of every CTA stores its share of the region
at the end of the body (:func:`_cute_remainder_fill`) and the host statement
is dropped. The value is exact (a finite constant representable in the
dtype), so numerics are unchanged.

Admission (built on the zero-fill coverage proof): a host statement after
the last device loop ``name[...] = <int or float constant>`` whose slices are
the ``_remainder_fill`` shape (full ranges except one ``-r`` / ``-r:``
dimension); every device access to the tensor is a complete tile store with
that remainder (no loads, no masked, conditional, atomic or view stores), no
other host tensor of the kernel may alias it and the kernel holds no opaque
inline assembly; the tensor has static sizes and strides and is contiguous
in every call; the fill is
the statement that directly follows the launch; every grid of the kernel
launches a program in every call
(:meth:`HostFillElision.every_grid_launches`); the
tensor is a kernel argument of rank <= 4; the kernel body has no early return
and no grid barrier.  The host body is read through the constexpr branches
the specialization fixes (:attr:`HostFillElision.body`): a fill under ``if
True:`` or under a constexpr argument is a top-level statement of this
variant, so the proof admits it and the lowering drops it from the generated
``if``'s branch.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
import math
from typing import TYPE_CHECKING

import torch

from ..ast_extension import ExtendedAST
from ..ast_extension import statement_from_string
from ..device_function import TensorArg
from ..device_ir import ReductionLoopGraphInfo
from ..type_info import TensorType
from ._ast_pass_utils import body_end_follows_all_tiles
from .host_zero_fills import HostFillElision
from .host_zero_fills import _combine_coverages
from .host_zero_fills import _is_load
from .host_zero_fills import _Range
from .host_zero_fills import _remainder_fill
from .host_zero_fills import walk_proven_fills
from .register_loads import has_opaque_inline_asm
from .register_loads import host_storage_is_exclusive
from .register_loads import host_storages_may_alias

if TYPE_CHECKING:
    from collections.abc import Sequence

    from torch.fx import Node

    from ...runtime.config import Config
    from ..compile_environment import CompileEnvironment
    from ..generate_ast import GenerateAST
    from ..host_function import HostFunction
    from ..source_location import SourceLocation

FILL_HELPER = "_cute_remainder_fill"
# The helper (remainder_fill_runtime, imported by the generated module only:
# it needs the DSL) writes its coordinate decomposition out per rank.
MAX_RANK = 4
_DTYPES = (
    torch.float32,
    torch.float16,
    torch.bfloat16,
    torch.int32,
    torch.int64,
)


@dataclass(frozen=True)
class RemainderFill:
    location: SourceLocation
    statement: str
    name: str
    fake: torch.Tensor
    dim: int
    remainder: int
    value: int | float


def _constant_fill(statement: ast.AST) -> tuple[str, int | float] | None:
    """``name[...] = <int or float constant>`` (no bool, no expression)."""
    if not (
        isinstance(statement, ast.Assign)
        and len(statement.targets) == 1
        and isinstance(target := statement.targets[0], ast.Subscript)
        and isinstance(target.value, ast.Name)
        and isinstance(statement.value, ast.Constant)
    ):
        return None
    value = statement.value.value
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return target.value.id, value


def _exact_in_dtype(value: float, dtype: torch.dtype) -> bool:
    if dtype not in _DTYPES:
        return False
    if not dtype.is_floating_point and type(value) is not int:
        return False
    if isinstance(value, float) and not math.isfinite(value):
        # ``1e309`` is infinity, which the device call's ``value=`` cannot
        # spell: its literal reads ``inf``, a name of nothing.
        return False
    try:
        converted = torch.tensor(value, dtype=dtype).item()
    except (RuntimeError, OverflowError):
        return False
    return converted == value and (dtype.is_floating_point or -(2**31) <= value < 2**31)


def prove_host_remainder_fills(
    host: HostFunction, env: CompileEnvironment, config: Config
) -> list[RemainderFill]:
    analysis = HostFillElision.analyze(host, env, config)
    if analysis is None:
        return []
    nodes = list(ast.walk(ast.Module(body=host.body, type_ignores=[])))
    if any(
        isinstance(node, (ast.Delete, ast.Try, ast.Global, ast.Nonlocal))
        for node in nodes
    ) or any(isinstance(node, ast.Name) and node.id == FILL_HELPER for node in nodes):
        return []
    # A launch without programs runs no thread, so no fill.
    if not analysis.every_grid_launches():
        return []
    last_device_loop = analysis.last_device_loop
    result: list[RemainderFill] = []
    seen: set[str] = set()
    for position in analysis.host_statements_after_device_loops():
        statement = analysis.body[position]
        found = _constant_fill(statement)
        if found is None:
            continue
        name, value = found
        # Only the statement that directly follows the launch: anything in
        # between could read the row through another name, store to it, or
        # leave the function before the fill.
        if position != last_device_loop + 1:
            continue
        if name in seen:
            continue
        seen.add(name)
        assert isinstance(statement, ast.Assign)
        target = statement.targets[0]
        assert isinstance(target, ast.Subscript)
        tensor_type = (
            target.value._type_info if isinstance(target.value, ExtendedAST) else None
        )
        if not isinstance(tensor_type, TensorType) or not isinstance(
            statement, ExtendedAST
        ):
            continue
        fake = tensor_type.fake_value
        if fake.ndim > MAX_RANK or not _exact_in_dtype(value, fake.dtype):
            continue
        tensors = analysis.host_tensors.get(fake, [])
        if not tensors:
            continue
        coverages: list[tuple[int | _Range, ...] | None] = []
        stores: list[Node] = []
        admitted = True
        for tensor in tensors:
            for user in tensor.users:
                top = analysis.top_graph(user)
                if top.graph not in analysis.roots:
                    if isinstance(top, ReductionLoopGraphInfo):
                        continue
                    admitted = False
                    break
                if _is_load(user, tensor):
                    admitted = False
                    break
                coverages.append(analysis.store_coverage(user, tensor, fake))
                stores.append(user)
            if not admitted:
                break
        if not admitted or not coverages or None in coverages:
            continue
        remainders = _combine_coverages(
            [coverage for coverage in coverages if coverage is not None], fake.shape
        )
        if remainders is None or sum(1 for remainder in remainders if remainder) != 1:
            continue
        if not _remainder_fill(statement, name, remainders):
            continue
        # Nothing else in the kernel may touch the output's storage: a view
        # of the unwritten rows read in the loop would see the fill early.
        # Whatever the access (a load, a packed load, a call), no other host
        # tensor of the kernel may alias the output, and assembly could hide
        # one more.
        if (
            any(
                other is not fake and host_storages_may_alias(env, other, fake)
                for other in analysis.host_tensors
            )
            or has_opaque_inline_asm(analysis.graphs)
            or not host_storage_is_exclusive(fake, stores, env, analysis.graphs)
        ):
            continue
        # The proof takes the fill's elements to be none of the stores': a
        # dense layout, in every call.  A tensor a host branch picks has the
        # layout of the run, not of its fake.
        if (
            env.tensor_has_runtime_layout(fake)
            or not env.traced_strides_hold(fake)
            or not all(isinstance(size, int) for size in fake.shape)
            or not all(isinstance(stride, int) for stride in fake.stride())
            or not fake.is_contiguous()
        ):
            continue
        dim = next(index for index, remainder in enumerate(remainders) if remainder)
        result.append(
            RemainderFill(
                statement._location,
                ast.unparse(statement),
                name,
                fake,
                dim,
                remainders[dim],
                value,
            )
        )
    return result


def append_device_remainder_fills(
    codegen: GenerateAST, host: HostFunction, config: Config
) -> list[RemainderFill]:
    """After the kernel body is complete, append one device fill per proven site.

    Returns the sites whose host statements must be dropped; a kernel the
    device side cannot host (early returns, a grid barrier, a tensor that is
    not an argument) keeps every host fill.
    """
    from ..compile_environment import CompileEnvironment

    env = CompileEnvironment.current()
    fn = codegen.device_function
    fills = prove_host_remainder_fills(host, env, config)
    if not fills or not body_end_follows_all_tiles(
        [*fn.preamble, *fn.body], host.device_ir
    ):
        return []
    arguments = {
        id(argument.fake_value): argument
        for argument in fn.arguments
        if type(argument) is TensorArg
    }
    accepted: list[RemainderFill] = []
    for fill in fills:
        argument = arguments.get(id(fill.fake))
        if argument is None:
            continue
        # The device statement carries the host fill's own source location.
        with fill.location:
            fn.body.append(
                statement_from_string(
                    f"{FILL_HELPER}({argument.name}, dim={fill.dim}, "
                    f"remainder={fill.remainder}, value={fill.value!r}, "
                    f"is_float={fill.fake.dtype.is_floating_point!r})"
                )
            )
        accepted.append(fill)
    return accepted


def lower_host_remainder_fills(
    body: list[ast.AST], fills: list[RemainderFill]
) -> list[ast.AST]:
    """Drop the host fills the kernel now performs.

    The proof read the host body through its constexpr branches
    (:attr:`HostFillElision.body`), so a proven fill may sit in a branch of a
    generated ``if``: the branches are rewritten in place, matching the fill
    by its own location and text, and a body left empty keeps a ``pass``.
    """
    if not fills:
        return body
    sites = {fill.location: fill for fill in fills}
    result = _drop_fills(body, sites)
    assert not sites, "remainder fill statement missing"
    return result


def _drop_fills(
    body: Sequence[ast.AST], sites: dict[SourceLocation, RemainderFill]
) -> list[ast.AST]:
    """``body`` without the proven fills (``sites`` loses each one it drops)."""

    def drop(_statement: ast.AST, fill: RemainderFill) -> list[ast.AST]:
        del sites[fill.location]
        return []

    return walk_proven_fills(body, sites, drop)
