"""Stage independent pointwise lanes between vector loads and vector stores.

Keep the scalar program and its lane order unchanged. Only ordinary reads and
one store of elements that no other lane reads move across lanes. The existing
affine vectorizer owns address reconstruction and its full-fragment/scalar-fallback
selection.
"""

from __future__ import annotations

import ast
from collections import Counter
import re
from typing import TYPE_CHECKING

from .affine_vector_io import _Access
from .affine_vector_io import _accesses
from .affine_vector_io import _calls_lane_assembly
from .affine_vector_io import _Decline
from .affine_vector_io import _Vectorizer
from .persistent_branch_vec import _binding_write_roots
from .persistent_branch_vec import _expand
from .persistent_branch_vec import _lane_scale_value
from .persistent_branch_vec import _range_extent
from .scalar_integer import _INTEGER_CASTS
from .scalar_integer import _integer_expression
from .scalar_recipe import _GLOBALS
from .scalar_recipe import _OPERATOR_CALLS
from .scalar_recipe import _NotRecipe
from .scalar_recipe import _PureExpression
from .scalar_recipe import _read_names

if TYPE_CHECKING:
    from collections.abc import Collection
    from collections.abc import Mapping
    from collections.abc import Set as AbstractSet

    from .cache_policy_loads import CachePolicy
    from .lane_memory_order import MemoryFacts
    from .state import UnevenTile

_PACKET_GLOBALS = _GLOBALS | {"ir"}
_PTX_ARITHMETIC = frozenset(
    [
        "abs",
        "add",
        "and",
        "bfe",
        "bfi",
        "brev",
        "clz",
        "cos",
        "cvt",
        "div",
        "ex2",
        "fma",
        "lg2",
        "mad",
        "max",
        "min",
        "mov",
        "mul",
        "neg",
        "not",
        "or",
        "popc",
        "rcp",
        "rem",
        "rsqrt",
        "selp",
        "set",
        "setp",
        "shl",
        "shr",
        "sin",
        "sqrt",
        "sub",
        "xor",
    ]
)
# With those that the lane passes do not take, all instructions that compute their result
# from their operands alone, and not from the other threads of a warp as ``movmatrix``.
_PTX_OF_OPERANDS = _PTX_ARITHMETIC | {
    "bfind",
    "bmsk",
    "cnot",
    "copysign",
    "fns",
    "lop3",
    "prmt",
    "sad",
    "shf",
    "slct",
    "szext",
    "tanh",
    "testp",
}
_OPERATORS = frozenset(f"operator.{operation}" for operation in _OPERATOR_CALLS)


def _pure_packet_call(call: ast.Call) -> bool:
    """A call the packet pass may stage: an operator or an unpacked
    ``_cute_inline_asm_elementwise`` over pure scalar arithmetic.  Packed
    calls (``pack`` keyword) stay out: the per-lane lowering replays their asm
    once per element, which the packet staging does not model."""
    if ast.unparse(call.func) in _OPERATORS:
        return True
    return not any(
        keyword.arg == "pack" for keyword in call.keywords
    ) and is_pure_inline_asm_call(call)


def inline_asm_operands(call: ast.Call) -> tuple[object, object, object] | None:
    """``(asm, constraints, is_pure)`` of a ``_cute_inline_asm_elementwise``
    call over one operand tuple whose keywords are those constants, a
    ``dtype`` and an optional integer ``pack``; None for any other call."""
    if not (
        isinstance(call.func, ast.Name)
        and call.func.id == "_cute_inline_asm_elementwise"
        and len(call.args) == 1
    ):
        return None
    keywords = {keyword.arg: keyword.value for keyword in call.keywords}
    pack = keywords.pop("pack", None)
    if pack is not None and not (
        isinstance(pack, ast.Constant) and type(pack.value) is int
    ):
        return None
    if set(keywords) != {"asm", "constraints", "dtype", "is_pure"}:
        return None
    asm, constraints, pure = (
        keywords["asm"],
        keywords["constraints"],
        keywords["is_pure"],
    )
    if not (
        isinstance(asm, ast.Constant)
        and isinstance(constraints, ast.Constant)
        and isinstance(pure, ast.Constant)
    ):
        return None
    return asm.value, constraints.value, pure.value


def is_pure_inline_asm_call(call: ast.Call) -> bool:
    """Whether ``call`` is ``_cute_inline_asm_elementwise`` over pure scalar
    arithmetic (:func:`is_pure_scalar_assembly`), packed or not.

    The lane passes relocate and duplicate such a call like any other
    arithmetic: with ``is_pure`` the lowering (``inline_asm_helpers``) runs
    the same effect-free asm once per element whatever the pack, so the pack
    width changes the register ABI, not the purity.
    """
    operands = inline_asm_operands(call)
    return operands is not None and is_lane_assembly(*operands)


def is_lane_assembly(asm: object, constraints: object, is_pure: object) -> bool:
    """Whether the lane passes may relocate and duplicate an inline assembly
    with these constants: pure scalar arithmetic
    (:func:`is_pure_scalar_assembly`) other than the compiler's own uniform
    stream.  The one answer for a rendered call
    (:func:`is_pure_inline_asm_call`) and for the kernel's graph
    (``asm_packets.has_scalar_arithmetic_assembly``), so that a search opens
    ``cute_asm_packets`` only where the pass has a call to take."""
    from .philox_stream import SCALAR_ASM

    if asm == SCALAR_ASM:
        # The compiler's own uniform stream.  Its lane loop belongs to
        # ``lower_philox_packets``, which shares one Philox evaluation across
        # the lanes and then vectorizes the fast path's memory itself (through
        # this same machinery): packing the memory first would leave the
        # per-lane RNG loop inside the vector path, where the packet guard's
        # branches disagree on the collected store list.
        return False
    return is_pure_scalar_assembly(asm, constraints, is_pure)


def computes_from_its_operands(
    asm: object, constraints: object, is_pure: object
) -> bool:
    """Whether threads that give an inline assembly the same operands get the same result: it
    names no special register, as ``mov.u32 $0, %tid.y;`` does, and no memory."""
    return is_pure_scalar_assembly(asm, constraints, is_pure, _PTX_OF_OPERANDS)


def is_pure_scalar_assembly(
    asm: object,
    constraints: object,
    is_pure: object,
    instructions: Collection[str] = _PTX_ARITHMETIC,
) -> bool:
    if not (
        is_pure is True
        and isinstance(asm, str)
        and isinstance(constraints, str)
        and re.fullmatch(r"[=+&rlhfdn, ]+", constraints)
        and len(asm) <= 16384
    ):
        return False
    from .philox_stream import SCALAR_ASM
    from .philox_stream import SCALAR_CONSTRAINTS

    if asm == SCALAR_ASM and constraints == SCALAR_CONSTRAINTS:
        return True
    # A declared-pure asm can still describe a memory read. Accept only scalar
    # arithmetic instructions; no pointers, special registers, branches,
    # barriers, memory clobbers, or opaque instructions enter this envelope.
    # Braces only group: a nested ``{ ... }`` scope around register
    # declarations, or the vector operand ``{ $2, $3 }`` that packs two
    # registers into one (``mov.b64 ra, { $2, $3 }`` around ``mul.f32x2``);
    # neither adds an effect, and the opcode allowlist still gates every
    # instruction inside.
    text = asm.strip().removeprefix("{").removesuffix("}").strip()
    # Double-colon opcode qualifiers do not add effects. Single colons remain
    # excluded, so labels are not admitted by this scalar arithmetic proof.
    if not re.fullmatch(r"(?:[A-Za-z0-9_$.,+;{}\s-]|::)*", text):
        return False
    for instruction in text.split(";"):
        instruction = instruction.strip().lstrip("{").strip()
        if not instruction or instruction == "}":
            continue
        if instruction.startswith(".reg "):
            if re.fullmatch(
                r"\.reg\s+\.(?:[busf](?:8|16|32|64)|pred)\s+[A-Za-z_][\w, ]*",
                instruction,
            ):
                continue
            return False
        if instruction.split(maxsplit=1)[0].split(".")[0] not in instructions:
            return False
    return True


class _PacketExpression(_PureExpression):
    def visit_Call(self, node: ast.Call) -> None:
        if _pure_packet_call(node):
            for argument in node.args:
                self.visit(argument)
            for keyword in node.keywords:
                self.visit(keyword.value)
            return
        super().visit_Call(node)


def _scalar_leaf(node: ast.expr) -> bool:
    return isinstance(node, (ast.Name, ast.Constant)) or (
        isinstance(node, ast.UnaryOp)
        and isinstance(node.op, (ast.UAdd, ast.USub))
        and isinstance(node.operand, (ast.Name, ast.Constant))
    )


def _safe_inactive_pointer(node: ast.expr, integer_names: AbstractSet[str]) -> bool:
    """Do not speculate operations undefined for an inactive lane's inputs.

    Keep the packet proof's conservative envelope of modular arithmetic,
    even though the shared vectorizer now checks memory predicates before
    alignment. Integer kind alone does not prove defined division, remainder,
    or shifts for arbitrary inactive inputs.
    """
    for child in ast.walk(node):
        if isinstance(child, ast.BinOp) and not isinstance(
            child.op, (ast.Add, ast.Sub, ast.Mult, ast.BitAnd, ast.BitOr, ast.BitXor)
        ):
            return False
        if (
            isinstance(child, ast.Call)
            and ast.unparse(child.func) in _INTEGER_CASTS
            and len(child.args) == 1
            and isinstance(child.args[0], ast.Name)
            and child.args[0].id not in integer_names
        ):
            # A direct conversion proves the resulting type, but speculating
            # a float input could newly evaluate a NaN/out-of-range cast.
            return False
    return True


def _exact_predicate(node: ast.expr, lane: str, known: AbstractSet[str]) -> bool:
    """Replay only scalar leaves, comparisons, and proved integer arithmetic.

    Expanding floating assignments into a predicate could introduce an FMA
    absent from the original predicate. A captured scalar itself retains its
    value; keep those simple comparisons without replaying float arithmetic.
    """
    if _scalar_leaf(node):
        return True
    if isinstance(node, ast.Compare):
        return all(
            _exact_predicate(value, lane, known)
            for value in (node.left, *node.comparators)
        )
    if isinstance(node, ast.BoolOp):
        return all(_exact_predicate(value, lane, known) for value in node.values)
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        return _exact_predicate(node.operand, lane, known)
    if isinstance(node, ast.Call) and not node.keywords:
        name = ast.unparse(node.func)
        if name == "cutlass.Boolean" and len(node.args) == 1:
            return _exact_predicate(node.args[0], lane, known)
        if (
            name in {"cutlass.Float32", "cutlass.Float16", "cutlass.BFloat16"}
            and len(node.args) == 1
        ):
            return _scalar_leaf(node.args[0])
    return _integer_expression(node, lane, known)


class _PacketVectorizer(_Vectorizer):
    def __init__(
        self,
        body: list[ast.stmt],
        *,
        strides: dict[tuple[str, int], int],
        alignments: dict[str, int],
        dtypes: dict[str, str],
        disjoint: set[frozenset[str]],
        constexpr: dict[str, int],
        non_integer_constexprs: frozenset[str] = frozenset(),
        parameter_names: frozenset[str] = frozenset(),
        comparison_literals: frozenset[str] = frozenset(),
        float_names: frozenset[str] = frozenset(),
        nonboolean_parameters: frozenset[str] = frozenset(),
        integer_locals: frozenset[str] = frozenset(),
        numeric_scope: list[ast.stmt] | None = None,
        tensor_ranks: Mapping[str, int] | None = None,
        packet_policies: Mapping[str, CachePolicy | None] | None = None,
        renames: Mapping[str, str] | None = None,
        fixed_bases: bool = False,
        uneven_tiles: Mapping[str, UnevenTile] | None = None,
        extents: dict[str, int] | None = None,
        memory: MemoryFacts | None = None,
        moved: frozenset[str] = frozenset(),
        resized: frozenset[str] = frozenset(),
    ) -> None:
        super().__init__(
            body,
            strides=strides,
            alignments=alignments,
            dtypes=dtypes,
            disjoint=disjoint,
            constexpr=constexpr,
            non_integer_constexprs=non_integer_constexprs,
            parameter_names=parameter_names,
            comparison_literals=comparison_literals,
            float_names=float_names,
            nonboolean_parameters=nonboolean_parameters,
            integer_locals=integer_locals,
            numeric_scope=numeric_scope,
            tensor_ranks=tensor_ranks,
            packet_policies=packet_policies,
            renames=renames,
            fixed_bases=fixed_bases,
            uneven_tiles=uneven_tiles,
            extents=extents,
            memory=memory,
            moved=moved,
            resized=resized,
        )
        self.read_counts = Counter(
            node.id
            for statement in body
            for node in ast.walk(statement)
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)
        )
        self.shadowed = bool(self.dtypes.keys() & _PACKET_GLOBALS) or any(
            _binding_write_roots(statement) & (_PACKET_GLOBALS | self.dtypes.keys())
            for statement in body
        )

    def accesses(self, body: list[ast.stmt], lane: str) -> list[_Access]:
        return _accesses(body, _pure_packet_call)

    def memory_width(self, width: int, itemsize: int) -> int:
        return min(width, 16 // itemsize)

    def divisible(
        self,
        node: ast.expr,
        width: int,
        definitions: dict[str, ast.expr],
        multiples: dict[str, int],
        active: frozenset[str] = frozenset(),
    ) -> bool:
        value = _lane_scale_value(node, self.strides)
        # Dynamic alignment is checked on the exact original offset. Do not
        # infer divisibility through a potentially floating intermediate.
        return value is not None and value % width == 0

    def specialize_mask(
        self, loop: ast.For, predicate: ast.expr, lane: str, value: bool
    ) -> ast.For:
        # Keep every arithmetic use and live value of numeric predicates.
        # Memory operations themselves have already been replaced/guarded.
        return loop

    def guard(
        self,
        mask: ast.expr | None,
        local: dict[str, ast.expr],
        outer: dict[str, ast.expr],
        multiples: dict[str, int],
        lane: str,
        width: int,
        writes: set[str],
        int32_names: frozenset[str],
        own: list[ast.expr] | None = None,
    ) -> tuple[list[ast.expr], bool]:
        # ``own`` (``cute_masked_packets``) takes nothing here: every term of
        # a mask is a predicate of each lane and stays with the arm's guards.
        if mask is None:
            return [], False
        expression = _expand(mask, local, lane)
        if not _exact_predicate(
            _expand(expression, outer, lane), lane, int32_names | self.constexpr.keys()
        ):
            raise _Decline
        guards = []
        for value in range(width):
            guard = _expand(expression, {}, lane, ast.Constant(value))
            if _read_names(guard) & writes:
                raise _Decline
            try:
                pure = _PacketExpression()
                pure.visit(guard)
                if pure.reads_memory:
                    raise _Decline
            except _NotRecipe:
                raise _Decline from None
            guards.append(guard)
        return guards, False

    def candidate_loop(self, loop: ast.For) -> bool:
        return (
            not self.shadowed
            and isinstance(loop.target, ast.Name)
            and _range_extent(loop) in (4, 8, 16)
            and not loop.orelse
        )

    def loop(
        self,
        original: ast.For,
        outer: dict[str, ast.expr],
        multiples: dict[str, int],
        int32_names: frozenset[str],
    ) -> list[ast.stmt] | None:
        if not self.candidate_loop(original):
            return None
        assert isinstance(original.target, ast.Name)
        if original.target.id in self.uneven_tiles and not _calls_lane_assembly(
            original
        ):
            # The affine vectorizer packs this loop alone.  This class checks an
            # alignment that the other one proves, and the other one would then pack the
            # element loop behind the check again, for a branch that nothing reaches:
            #     if base + 3 < 1023 and base % 4 == 0:  packets
            #     elif base + 3 < 1023:  packets
            #     else:  elements
            # A loop with ``hl.inline_asm_elementwise`` stays with this class: without
            # ``cute_asm_packets`` the other one takes no assembly but rounded products
            # such as ``mul.rn.bf16``.
            return None
        writes = _binding_write_roots(original)
        inside = Counter(
            node.id
            for node in ast.walk(original)
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)
        )
        if any(self.read_counts[name] > inside[name] for name in writes):
            return None
        available = {original.target.id}
        try:
            sites = self.accesses(original.body, original.target.id)
            if sum(site.store for site in sites) != 1:
                return None
            for statement in original.body:
                if _read_names(statement) & (writes - available):
                    return None
                if isinstance(statement, ast.Assign):
                    if len(statement.targets) != 1 or not isinstance(
                        statement.targets[0], ast.Name
                    ):
                        return None
                    target = statement.targets[0].id
                    if target in available:
                        return None
                    _PacketExpression().visit(statement.value)
                    available.add(target)
                elif isinstance(statement, (ast.If, ast.Expr)):
                    # _accesses validates the sole conditional store's shape.
                    if statement is not original.body[-1]:
                        return None
                elif not isinstance(statement, ast.Pass):
                    return None
            snapshots = self.snapshots(original.body)
            if snapshots is None:
                return None
            for site in sites:
                if site.store:
                    _PacketExpression().visit(site.call.args[0])
                pointer = _expand(
                    site.pointer, snapshots[site.statement], original.target.id
                )
                pointer = _expand(pointer, outer, original.target.id)
                if not (
                    isinstance(pointer, ast.BinOp)
                    and isinstance(pointer.op, ast.Add)
                    and _safe_inactive_pointer(
                        pointer.right,
                        int32_names | self.constexpr.keys() | {original.target.id},
                    )
                    and _integer_expression(
                        pointer.right,
                        original.target.id,
                        int32_names | self.constexpr.keys(),
                    )
                ):
                    return None
        except (_Decline, _NotRecipe):
            return None
        return super().loop(original, outer, multiples, int32_names)
