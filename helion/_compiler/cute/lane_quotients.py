"""Take two fp64 quotients of a reduction's thread group by one division
(``cute_lane_quotients``).

A statistics kernel that wants more than fp32 folds its fp64 sums across a
thread group and divides twice behind the folds, for the mean and for the
variance::

    total = cutlass.Float64(cute.arch.warp_reduction_sum(total_acc, threads_in_group=8))
    sums = cutlass.Float64(cute.arch.warp_reduction_sum(sums_acc, threads_in_group=8))
    mean = sums / total
    ...
    m2 = cutlass.Float64(cute.arch.warp_reduction_sum(m2_acc, threads_in_group=8))
    v_1 = m2 * total
    v_2 = total * total
    var = v_1 / v_2

Behind a fold every thread of the group holds the same sum, so each of the
group's lanes takes the same quotients, and a warp instruction costs the SM
what it costs whatever the number of lanes that need its result.  On a GPU
whose fp64 unit runs one warp instruction at a time (a GB300: 9.2 ns an add
or a multiply for every warp of the SM, about 66 ns a division, which is
also a chain of dependent instructions and a branch to its slow path), a
kernel's second division is a tenth of what the fp64 unit does for it.

The lanes are free: the lower half of the group's lanes divides the first
pair of operands, the upper half the second pair, and one shuffle across
the halves hands every lane the other quotient
(``lane_quotients_runtime.lane_quotients``).  Each quotient is the division
the kernel wrote, of the same operands, so the results are the same bits.

The pass is structural, over one statement list at a time (the kernel's
body, a loop's, a branch's), each on its own:

- A name is *group-uniform* with group size ``T`` when its one binding is,
  in that list, ``cutlass.Float64(cute.arch.warp_reduction_sum(x,
  threads_in_group=T))`` (the whole warp without the keyword), or an fp64
  expression of such names and Python numbers by ``+``, ``-``, ``*``, ``/``
  and ``cutlass.Float64``: the lanes of a group of the smallest ``T`` among
  its operands hold one value.  The sum's fold is the one whose lanes agree
  to the bit (an fp add commutes; a NaN's payload aside).  The fold is also
  what says that the group's lanes run the list together, which the shuffle
  needs: a value folded elsewhere is not taken (a loop or a branch between
  the fold and the quotient may hold some of the lanes back).
- A site is ``q = a / b`` among the list's statements with a group-uniform
  result and ``T >= 2``.
- Two sites pair, ``q0, q1 = _cute_lane_quotients(a0, b0, a1, b1, T)`` with
  the smaller ``T``, when one can join the other.  The first waits for the
  second when every statement between them that reads the first quotient,
  directly or through such a statement, is the one binding of its name to
  a pure expression (names, numbers, arithmetic, ``cutlass`` scalar casts):
  these move behind the pair with it, in order, and no statement between
  binds a name that the first site or one of them reads (so each still
  holds its value there).  Otherwise the second comes forward to the first
  when the statements between them that its operands are made of are such
  bindings and read nothing that a statement which stays binds: these move
  ahead of the pair.  (A store of the first quotient between the sites
  keeps the first where it is; a fold between them keeps the second.)

A kernel without two such sites renders the same either way.
"""

from __future__ import annotations

import ast
import dataclasses
from typing import TYPE_CHECKING

import torch

from ..ast_extension import statement_from_string
from ._ast_pass_utils import call_path_str
from ._ast_pass_utils import name_assignment
from ._ast_pass_utils import names_read
from .scalar_ast import SCALAR_CAST_CALLS

if TYPE_CHECKING:
    from ..device_ir import DeviceIR

_FP64 = "cutlass.Float64"
_SUM_FOLD = "cute.arch.warp_reduction_sum"
_WARP = 32
# A Python number: uniform over every group, and of the type of the fp64
# value it meets.
_ANY = _WARP * 2

HELPER = "_cute_lane_quotients"
HELPER_IMPORTS = {
    HELPER: (
        "from helion._compiler.cute.lane_quotients_runtime import "
        f"lane_quotients as {HELPER}"
    ),
}

_DIVISIONS = frozenset(
    {
        torch.ops.aten.div.Tensor,
        torch.ops.aten.div.Scalar,
        torch.ops.aten.true_divide.Tensor,
        torch.ops.aten.true_divide.Scalar,
    }
)


def has_lane_quotient_sites(device_ir: DeviceIR) -> bool:
    """Whether the kernel traces two fp64 divisions: what offers
    ``cute_lane_quotients`` to the autotuner.  Structure only; the pass
    proves each pair on the generated code, and a kernel with none renders
    the same either way."""
    count = 0
    for info in device_ir.graphs:
        for node in info.graph.nodes:
            value = node.meta.get("val")
            if (
                isinstance(value, torch.Tensor)
                and value.dtype is torch.float64
                and node.op == "call_function"
                and node.target in _DIVISIONS
            ):
                count += 1
    return count >= 2


@dataclasses.dataclass(eq=False)
class _Site:
    """``target = numerator / denominator`` at ``body[index]``, uniform over
    groups of ``group`` lanes."""

    index: int
    target: str
    numerator: ast.expr
    denominator: ast.expr
    group: int


def _fold_group(node: ast.expr) -> int | None:
    """``T`` of ``cutlass.Float64(cute.arch.warp_reduction_sum(x,
    threads_in_group=T))``."""
    if not (
        isinstance(node, ast.Call)
        and call_path_str(node.func) == _FP64
        and len(node.args) == 1
        and not node.keywords
    ):
        return None
    fold = node.args[0]
    if not (
        isinstance(fold, ast.Call)
        and call_path_str(fold.func) == _SUM_FOLD
        and len(fold.args) == 1
    ):
        return None
    group = _WARP
    for keyword in fold.keywords:
        if keyword.arg != "threads_in_group":
            return None
        value = keyword.value
        if not (isinstance(value, ast.Constant) and type(value.value) is int):
            return None
        group = value.value
    if not 2 <= group <= _WARP or group & (group - 1):
        return None
    return group


def _helper_group(statement: ast.stmt) -> tuple[list[str], int] | None:
    """The targets and group of a pair this pass left."""
    if not (
        isinstance(statement, ast.Assign)
        and len(statement.targets) == 1
        and isinstance(targets := statement.targets[0], ast.Tuple)
        and all(isinstance(target, ast.Name) for target in targets.elts)
        and isinstance(call := statement.value, ast.Call)
        and call_path_str(call.func) == HELPER
        and len(call.args) == 5
        and isinstance(group := call.args[4], ast.Constant)
        and type(group.value) is int
    ):
        return None
    return [target.id for target in targets.elts], group.value  # type: ignore[attr-defined]


def _store_counts(body: list[ast.stmt]) -> dict[str, int]:
    """How many bindings each name has anywhere in the kernel; a loop's
    target counts as several."""
    stores: dict[str, int] = {}
    for statement in body:
        for node in ast.walk(statement):
            if isinstance(node, ast.Name) and not isinstance(node.ctx, ast.Load):
                stores[node.id] = stores.get(node.id, 0) + 1
            elif isinstance(node, ast.For):
                # A generated loop target may carry no Store context.
                for target in ast.walk(node.target):
                    if isinstance(target, ast.Name):
                        stores[target.id] = stores.get(target.id, 0) + 2
    return stores


def _numbers(body: list[ast.stmt], stores: dict[str, int]) -> dict[str, int]:
    """The names whose one binding, anywhere in the kernel, is a Python
    number."""
    numbers: dict[str, int] = {}
    for statement in body:
        for node in ast.walk(statement):
            bound = name_assignment(node)
            if (
                bound is not None
                and stores.get(bound[0]) == 1
                and isinstance(bound[1], ast.Constant)
                and type(bound[1].value) in (int, float)
            ):
                numbers[bound[0]] = _ANY
    return numbers


class _Uniform:
    """The group-uniform fp64 names of one statement list."""

    def __init__(
        self, block: list[ast.stmt], stores: dict[str, int], numbers: dict[str, int]
    ) -> None:
        self.stores = stores
        self.groups = dict(numbers)
        self.sites: list[_Site] = []
        for index, statement in enumerate(block):
            if (pair := _helper_group(statement)) is not None:
                names, group = pair
                for name in names:
                    if self.stores.get(name) == 1:
                        self.groups[name] = group
                continue
            bound = name_assignment(statement)
            if bound is None or self.stores.get(bound[0]) != 1:
                continue
            name, value = bound
            group = _fold_group(value)
            if group is None:
                group = self.group(value)
                if group is None:
                    continue
                if (
                    group != _ANY
                    and isinstance(value, ast.BinOp)
                    and isinstance(value.op, ast.Div)
                ):
                    self.sites.append(
                        _Site(index, name, value.left, value.right, group)
                    )
            self.groups[name] = group

    def group(self, node: ast.expr) -> int | None:
        """The group size over which ``node`` is one fp64 value (``_ANY``
        for an expression of Python numbers alone), None when unknown."""
        if isinstance(node, ast.Name):
            return self.groups.get(node.id)
        if isinstance(node, ast.Constant):
            return _ANY if type(node.value) in (int, float) else None
        if isinstance(node, ast.BinOp) and isinstance(
            node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)
        ):
            left = self.group(node.left)
            right = self.group(node.right)
            if left is None or right is None:
                return None
            return min(left, right)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return self.group(node.operand)
        if (
            isinstance(node, ast.Call)
            and call_path_str(node.func) == _FP64
            and len(node.args) == 1
            and not node.keywords
        ):
            return self.group(node.args[0])
        return None


def _pure(node: ast.expr) -> bool:
    """Names, numbers, arithmetic and ``cutlass`` scalar casts: no other
    call (a ``cutlass`` function may load or store)."""
    if isinstance(node, (ast.Name, ast.Constant)):
        return True
    if isinstance(node, ast.BinOp):
        return _pure(node.left) and _pure(node.right)
    if isinstance(node, ast.UnaryOp):
        return _pure(node.operand)
    if isinstance(node, ast.Call):
        return (
            call_path_str(node.func) in SCALAR_CAST_CALLS
            and not node.keywords
            and all(_pure(arg) for arg in node.args)
        )
    return False


def _stored(statements: list[ast.stmt]) -> set[str]:
    """The names ``statements`` bind, at any depth."""
    names: set[str] = set()
    for statement in statements:
        for node in ast.walk(statement):
            if isinstance(node, ast.Name) and not isinstance(node.ctx, ast.Load):
                names.add(node.id)
            elif isinstance(node, ast.For):
                names.update(
                    target.id
                    for target in ast.walk(node.target)
                    if isinstance(target, ast.Name)
                )
    return names


def _followers(
    body: list[ast.stmt], uniform: _Uniform, first: _Site, second: _Site
) -> list[ast.stmt] | None:
    """The statements between the two sites that read the first quotient,
    directly or through one another, when all of them can move behind the
    second site with it; None when one cannot, or the second site reads the
    first quotient too."""
    moved: list[ast.stmt] = []
    tainted = {first.target}
    for index in range(first.index, second.index):
        statement = body[index]
        if index > first.index:
            if not names_read(statement) & tainted:
                continue
            bound = name_assignment(statement)
            if (
                bound is None
                or uniform.stores.get(bound[0]) != 1
                or not _pure(bound[1])
            ):
                return None
            moved.append(statement)
            tainted.add(bound[0])
        # What the statement reads still holds its value behind the second
        # site: nothing between binds it.
        if names_read(statement) & _stored(body[index + 1 : second.index + 1]):
            return None
    if names_read(body[second.index]) & tainted:
        return None
    return moved


def _leaders(
    body: list[ast.stmt], uniform: _Uniform, first: _Site, second: _Site
) -> list[ast.stmt] | None:
    """The statements between the two sites that the second site's operands
    are made of, when all of them can move ahead of the first site; None
    when one cannot, or the second site reads the first quotient."""
    needed = names_read(second.numerator) | names_read(second.denominator)
    moved: list[ast.stmt] = []
    for index in range(second.index - 1, first.index, -1):
        statement = body[index]
        if not _stored([statement]) & needed:
            continue
        bound = name_assignment(statement)
        if bound is None or uniform.stores.get(bound[0]) != 1 or not _pure(bound[1]):
            return None
        moved.append(statement)
        needed |= names_read(bound[1])
    moved.reverse()
    # What these read is bound ahead of the first site: no statement that
    # stays, the first site among them, binds it.
    gone = {id(statement) for statement in moved}
    stay = [
        statement
        for statement in body[first.index : second.index]
        if id(statement) not in gone
    ]
    if needed & _stored(stay):
        return None
    return moved


def _pair(
    body: list[ast.stmt], stores: dict[str, int], numbers: dict[str, int]
) -> bool:
    uniform = _Uniform(body, stores, numbers)
    sites = uniform.sites
    for position, first in enumerate(sites):
        for second in sites[position + 1 :]:
            group = min(first.group, second.group)
            packed = statement_from_string(
                f"{first.target}, {second.target} = {HELPER}"
                f"({{n0}}, {{d0}}, {{n1}}, {{d1}}, {group})",
                n0=first.numerator,
                d0=first.denominator,
                n1=second.numerator,
                d1=second.denominator,
            )
            between = body[first.index + 1 : second.index]
            # The first site waits for the second, with what reads it ...
            moved = _followers(body, uniform, first, second)
            if moved is not None:
                gone = {id(statement) for statement in moved}
                stay = [s for s in between if id(s) not in gone]
                body[first.index : second.index + 1] = [*stay, packed, *moved]
                return True
            # ... or the second site comes forward, with what it is made of.
            moved = _leaders(body, uniform, first, second)
            if moved is not None:
                gone = {id(statement) for statement in moved}
                stay = [s for s in between if id(s) not in gone]
                body[first.index : second.index + 1] = [*moved, packed, *stay]
                return True
    return False


def _blocks(body: list[ast.stmt]) -> list[list[ast.stmt]]:
    """``body`` and every statement list under it."""
    blocks = [body]
    for statement in body:
        for field in ("body", "orelse", "finalbody"):
            nested = getattr(statement, field, None)
            if isinstance(nested, list) and not isinstance(
                statement, (ast.FunctionDef, ast.ClassDef)
            ):
                blocks.extend(_blocks(nested))
    return blocks


def lane_quotients(body: list[ast.stmt]) -> list[ast.stmt]:
    """Pair the fp64 quotients of group-uniform values in each statement
    list of ``body`` (module docstring); ``body`` is rewritten in place and
    returned."""
    stores = _store_counts(body)
    numbers = _numbers(body, stores)
    for block in _blocks(body):
        while _pair(block, stores, numbers):
            # The pair's targets are bound by one statement now, as before.
            pass
    return body
