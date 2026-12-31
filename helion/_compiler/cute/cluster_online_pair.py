# pyrefly: ignore-errors
"""Fuse the two DSM cluster exchanges of an online-softmax reduction pair
into ONE packed ``(max, sum)`` exchange.

After the lane-reduce collapse, a cluster-split online-softmax row does:

    sweep A:  acc0 = fold(max, x)      ; m  = _cute_grouped_reduce_cluster(acc0, 'max', ...)
    sweep B:  acc1 = fold(+, exp2((x - m)*C)) ; s = _cute_grouped_reduce_cluster(acc1, 'sum', ...)
    sweep C:  out  = exp2((x - m)*C) * g(s)

i.e. TWO cluster-wide mbarrier round-trips per row, and sweep B stalls on
the cross-cluster max before it can start.  Quack's hand kernel does the
standard online-softmax combine instead: each CTA reduces its slice
locally, exchanges the ``(local_max, local_sum)`` pair ONCE, and folds
with the rescale ``s += s_r * exp2((m_r - m) * C)``.  On a B200 this is
worth +5..9% at cluster_n 2..16 (one fewer cluster round-trip, and a
``cluster_n``-slot fold instead of ``warps * cluster_n``).

This pass rewrites the emitted AST into that shape when it can prove the
pattern:

  * site A becomes a CTA-local block reduce (``_cute_grouped_reduce_block``),
    so ``m`` holds the CTA-slice max and sweep B starts without waiting on
    the cluster,
  * sweep B's ``exp2`` values are cached in a new register fragment (they
    give sweep C's ``out_i = e_i * exp2((m_local - m_global)*C) * g(s)``,
    softmax being shift-invariant),
  * site B becomes ``_cute_grouped_reduce_cluster_online_pair`` which
    block-reduces the local sum, exchanges the packed pair once, folds
    with the rescale, and returns the GLOBAL ``(max, sum)``; the max
    variable is reassigned so every later read sees the global value,
  * sweep C's ``exp2`` recompute is replaced by the cached value times the
    (CTA-uniform) rescale factor.

The cached and rescaled exponentials round each output differently, so
that form needs the ``fast_math`` setting.  It asks what the exact form
asks of the sum: each term has to be the exponential of the very element
site A max-reduced, less the (scaled) maximum, or the CTA's own maximum
would not bound it.  Without ``fast_math`` the rewrite keeps
every exponential exact: only sweep B moves into the frame of the CTA's own
maximum (``_try_rewrite_pair_exact``, which also takes the natural ``exp``
that ``torch.exp`` lowers to without ``fast_math``), and sweep C recomputes
its exponentials from the global maximum.

The scale hoist keeps exponentials centered. The cached path also
recognizes an already distributed product or FMA only for the identity
scale, where scaling cannot overflow or round the maximum.

Every rewrite condition fails closed: if any structural check does not
match, the kernel keeps the two-exchange form.

The pass runs ahead of ``ast_rename``, where a value that a loop carries or
a branch joins has several names, so its questions are about variables
(``analysis.online_pair._Variables``): a statement is dead only if nothing
reads its variable, a definition stands for its name only where it still
holds, and two expressions of the same text are one value only if nothing
binds a name of them in between.
"""

from __future__ import annotations

import ast
import copy
import dataclasses
import math
from typing import TYPE_CHECKING
from typing import Callable

from ..ast_read_writes import target_names
from ._ast_pass_utils import is_name_assign
from ._ast_pass_utils import reparse_expr
from .analysis.online_pair import _BLOCK_REDUCE
from .analysis.online_pair import _PAIR_REDUCE
from .analysis.online_pair import OnlinePairMatcher
from .analysis.online_pair import _exponent
from .analysis.online_pair import _float32
from .analysis.online_pair import _Inliner
from .analysis.online_pair import _is_exp2
from .analysis.online_pair import _is_nan_max
from .analysis.online_pair import _is_pure_index
from .analysis.online_pair import _literal
from .analysis.online_pair import _loads
from .analysis.online_pair import _loop_chain
from .analysis.online_pair import _reaching_definitions
from .analysis.online_pair import _reduced_values
from .analysis.online_pair import _same_loop_ranges
from .analysis.online_pair import _Site
from .analysis.online_pair import _stmt
from .analysis.online_pair import _strip_maximum_casts
from .analysis.online_pair import _terms_follow_the_maximum
from .analysis.online_pair import _Variables

if TYPE_CHECKING:
    from collections.abc import Collection
    from collections.abc import Iterator

    from .analysis.online_pair import _ElementValues

    _ReducedValues = tuple[_ElementValues, list[tuple[ast.For, ast.stmt]], list[str]]

# Module aliases / builtins that appear as Name loads in emitted code but
# are not kernel-local values.
_IGNORED_NAMES = frozenset(
    {
        "cutlass",
        "cute",
        "ir",
        "math",
        "mlir_math",
        "operator",
        "torch",
        "hl",
        "helion",
        "float",
        "int",
        "bool",
        "min",
        "max",
        "range",
    }
)


def _local_loads(node: ast.AST) -> list[str]:
    return [
        n
        for n in _loads(node)
        if n not in _IGNORED_NAMES and not n.startswith("_cute_")
    ]


def _inline_locals(
    expr: ast.expr, block: list[ast.stmt], upto: ast.stmt, variables: _Variables
) -> ast.expr:
    """``expr`` (read at ``upto``) with the block's earlier definitions that
    still hold there in place of their names."""
    position = next(index for index, stmt in enumerate(block) if stmt is upto)
    defs = _reaching_definitions(block[:position], (), variables)
    inlined = _Inliner(defs).visit(reparse_expr(expr))
    ast.fix_missing_locations(inlined)
    return inlined


def _canonical_src(
    expr: ast.expr, vec_var: str, scaled: str, variables: _Variables
) -> str:
    """``expr`` with placeholders for the vec loop's index and for the names
    of the scaled maximum (the variable ``scaled``)."""
    node = reparse_expr(expr)
    for sub in ast.walk(node):
        if isinstance(sub, ast.Name):
            if sub.id == vec_var:
                sub.id = "_V_"
            elif variables.of(sub.id) == scaled:
                sub.id = "_S_"
    return ast.unparse(node)


def _is_pure(expr: ast.AST) -> bool:
    for node in ast.walk(expr):
        if isinstance(
            node,
            (
                ast.Name,
                ast.Constant,
                ast.Load,
                ast.BinOp,
                ast.UnaryOp,
                ast.Subscript,
                ast.Attribute,
                ast.Tuple,
                ast.operator,
                ast.unaryop,
                ast.expr_context,
            ),
        ):
            continue
        if isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Attribute) and func.attr == "bitcast":
                continue
            if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name):
                if func.value.id in ("cutlass", "cute"):
                    continue
            if isinstance(func, ast.Name):
                continue
            return False
        if isinstance(node, ast.keyword):
            continue
        return False
    return True


def _prune_dead_assigns(
    block: list[ast.stmt], external_readers: list[ast.AST], variables: _Variables
) -> None:
    """Remove pure single-Name assignments in ``block`` whose variable is
    never read again (in the block or by any of ``external_readers``),
    under any of its names: a statement that binds a name of a carried
    variable is read through the variable's other names."""
    changed = True
    while changed:
        changed = False
        for idx in range(len(block) - 1, -1, -1):
            stmt = block[idx]
            if not (is_name_assign(stmt) and _is_pure(stmt.value)):
                continue
            variable = variables.of(stmt.targets[0].id)  # type: ignore[attr-defined]
            read = False
            for other in block:
                node = other.value if other is stmt else other
                if variable in variables.read(node):
                    read = True
                    break
            if not read:
                for reader in external_readers:
                    if variable in variables.read(reader):
                        read = True
                        break
            if not read:
                del block[idx]
                changed = True


@dataclasses.dataclass
class _VecExpMatch:
    vec_for: ast.For
    exp_stmt: ast.stmt
    exp_call: ast.Call
    # The variable of the scaled maximum the exponent subtracts.
    scaled: str
    # The register cache the exponent reads, and the slot it reads.
    cache: str
    slot: ast.expr
    canonical: str
    # The variables ``canonical`` names besides the scaled maximum and the
    # indices of the loops around the exponent.
    free: frozenset[str]


def _scaled_exp_subtrahend(
    argument: ast.expr, scaled_values: dict[str, float | None], variables: _Variables
) -> str | None:
    """The scaled maximum (a variable of ``scaled_values``) that an
    exponent subtracts."""
    if isinstance(argument, ast.BinOp) and isinstance(argument.op, ast.Sub):
        subtrahend = argument.right
    elif (
        isinstance(argument, ast.Call)
        and ast.unparse(argument.func) == "cute.math.fma"
        and len(argument.args) == 3
        and not argument.keywords
        and isinstance(argument.args[1], ast.Constant)
        and type(argument.args[1].value) is float
        and math.isfinite(argument.args[1].value)
        and argument.args[1].value > 0
        and isinstance(argument.args[2], ast.UnaryOp)
        and isinstance(argument.args[2].op, ast.USub)
    ):
        # The distributed-scale contraction makes the existing FP32
        # ``value * C - scaled_max`` explicit. Recognize its subtractive
        # addend without expanding the FMA back into rounded operations.
        subtrahend = argument.args[2].operand
        if not (
            isinstance(subtrahend, ast.Name)
            and scaled_values.get(variables.of(subtrahend.id)) == argument.args[1].value
        ):
            return None
    else:
        return None
    if (
        isinstance(subtrahend, ast.Name)
        and scaled_values.get(variables.of(subtrahend.id)) is not None
    ):
        return variables.of(subtrahend.id)
    return None


def _centered_exponent(call: ast.Call) -> tuple[ast.BinOp, float] | None:
    """The difference and scale of ``exp2(Float32(x - frame) * C)``."""
    exponent = _exponent(call)
    if exponent is None:
        return None
    shift, scale = exponent
    if _float32(shift):
        shift = shift.args[0]
    if (
        scale is not None
        and isinstance(shift, ast.BinOp)
        and isinstance(shift.op, ast.Sub)
        and isinstance(shift.right, ast.Name)
    ):
        return shift, scale
    return None


def _is_fp32_cache_read(value: ast.expr, cache_names: set[str]) -> bool:
    if _float32(value):
        value = value.args[0]
    elif not (
        isinstance(value, ast.Call)
        and isinstance(value.func, ast.Attribute)
        and value.func.attr == "bitcast"
        and [ast.unparse(arg) for arg in value.args] == ["cutlass.Float32"]
        and not value.keywords
    ):
        return False
    # Register caches can contain FP32 values, half values, or their raw
    # Uint32 or Uint16 bits. Admit only those reads and typed conversions, not a
    # second scaled-max dependency or an opaque/effectful value recipe.
    while isinstance(value, ast.Call) and len(value.args) == 1 and not value.keywords:
        if ast.unparse(value.func) in {
            "cutlass.Float32",
            "cutlass.Float16",
            "cutlass.BFloat16",
            "cutlass.Uint16",
            "cutlass.Uint32",
        }:
            value = value.args[0]
        elif (
            isinstance(value.func, ast.Attribute)
            and value.func.attr == "bitcast"
            and ast.unparse(value.args[0])
            in {"cutlass.Float32", "cutlass.Float16", "cutlass.BFloat16"}
        ):
            value = value.func.value
        else:
            return False
    return (
        isinstance(value, ast.Subscript)
        and isinstance(value.value, ast.Name)
        and value.value.id in cache_names
        and _is_pure_index(value.slice)
    )


def _loops_under(
    node: ast.AST, around: frozenset[str] = frozenset()
) -> Iterator[tuple[ast.For, frozenset[str]]]:
    """Every ``for`` at or under ``node``, with the indices of the loops
    around its body (its own included)."""
    if isinstance(node, ast.For):
        around = around | {
            target.id
            for target in ast.walk(node.target)
            if isinstance(target, ast.Name)
        }
        yield node, around
    for child in ast.iter_child_nodes(node):
        yield from _loops_under(child, around)


def _find_vec_exp(
    root: ast.stmt,
    stop_at: ast.stmt | None,
    scaled_values: dict[str, float | None],
    cache_names: set[str],
    variables: _Variables,
) -> _VecExpMatch | None:
    """Find the (unique) constexpr vec loop under ``root`` (searching
    statements before ``stop_at`` only) whose body computes
    ``exp2(Float32(x - frame) * C)``, ``exp2(x * C - scaled)`` or its FMA form,
    reading exactly one fuse-cache slot; return its canonical form. The
    canonical form retains the operation and rounding choice, so a fused
    sum expression never matches an unfused output expression.
    ``scaled_values`` maps the variables of the scaled maxima to their
    scales, or an unscaled frame to None."""
    matches: list[_VecExpMatch] = []
    for node, indices in _loops_under(root):
        if node is stop_at:
            continue
        it = node.iter
        if not (
            isinstance(it, ast.Call)
            and isinstance(it.func, ast.Attribute)
            and it.func.attr == "range_constexpr"
        ):
            continue
        if not isinstance(node.target, ast.Name):
            continue
        vec_var = node.target.id
        for stmt in node.body:
            for sub in ast.walk(stmt):
                if not _is_exp2(sub):
                    continue
                arg = sub.args[0]
                centered = _centered_exponent(sub)
                if centered is not None:
                    scaled = variables.of(centered[0].right.id)
                    if scaled not in scaled_values or scaled_values[scaled] is not None:
                        continue
                else:
                    scaled = _scaled_exp_subtrahend(arg, scaled_values, variables)
                if scaled is None:
                    continue
                inlined = _inline_locals(arg, node.body, stmt, variables)
                if centered is not None or isinstance(inlined, ast.Call):
                    # The centered and contracted forms both need a single
                    # FP32 cache read. The frame cannot enter its index.
                    if centered is not None:
                        assert isinstance(inlined, ast.BinOp)
                        shift = inlined.left
                        if _float32(shift):
                            shift = shift.args[0]
                        if not isinstance(shift, ast.BinOp):
                            continue
                        element = shift.left
                    else:
                        element = inlined.args[0]
                    if not (
                        _is_fp32_cache_read(element, cache_names)
                        and sum(
                            variables.of(name) == scaled for name in _loads(inlined)
                        )
                        == 1
                    ):
                        continue
                cache_slots = [
                    s
                    for s in ast.walk(inlined)
                    if isinstance(s, ast.Subscript)
                    and isinstance(s.value, ast.Name)
                    and s.value.id in cache_names
                ]
                # The pair caches each lane's exponential at the slot its
                # exponent reads: a slot every lane shares (a single-slot
                # value of fuse_two_pass_loads) would keep the last lane's.
                if len(cache_slots) != 1 or not any(
                    isinstance(name, ast.Name) and name.id == vec_var
                    for name in ast.walk(cache_slots[0].slice)
                ):
                    continue
                matches.append(
                    _VecExpMatch(
                        node,
                        stmt,
                        sub,
                        scaled,
                        cache_slots[0].value.id,  # type: ignore[attr-defined]
                        copy.deepcopy(cache_slots[0].slice),
                        _canonical_src(inlined, vec_var, scaled, variables),
                        frozenset(
                            variables.of(name)
                            for name in _local_loads(inlined)
                            if name not in indices
                        )
                        - {scaled},
                    )
                )
    # Multiple textual exp2 sites are fine when they are the SAME
    # computation (the emitter duplicates the exp2 into the accumulator
    # update); they must agree on the vec loop, canonical form, and scaled
    # var.  Prefer the standalone ``name = exp2(...)`` match.
    if not matches:
        return None
    first = matches[0]
    for m in matches:
        if (
            m.vec_for is not first.vec_for
            or m.canonical != first.canonical
            or m.scaled != first.scaled
        ):
            return None
    for m in matches:
        if is_name_assign(m.exp_stmt) and m.exp_stmt.value is m.exp_call:
            return m
    return first


def _cache_loops_match(
    sum_chain: list[tuple[ast.For, ast.stmt]],
    sweep_c: ast.For,
    match_c: _VecExpMatch,
    variables: _Variables,
    changing: Collection[str],
) -> bool:
    """Prove that sweep B fills every slot that sweep C reads.

    The exponent and slot expressions have matched, up to the vector
    index. The loop ranges must also match, and the indices must keep
    their values within each sweep.
    """
    parents = {
        id(child): node
        for node in ast.walk(sweep_c)
        for child in ast.iter_child_nodes(node)
    }
    output_chain = _loop_chain(match_c.exp_stmt, parents, sweep_c)
    if output_chain is None:
        return False
    # Rolled reductions wrap B alone in a one-trip owner. Its target
    # cannot participate in the slot address.
    if len(sum_chain) == len(output_chain) + 1:
        owner = sum_chain[0][0]
        if not isinstance(owner.target, ast.Name) or any(
            variables.of(owner.target.id) in variables.read(stmt) for stmt in owner.body
        ):
            return False
        sum_chain = sum_chain[1:]
    if not _same_loop_ranges(sum_chain, output_chain, variables, changing):
        return False
    # Only the innermost index was normalized in the matched expression.
    # Any outer index in the slot must still name the same loop level.
    slot_names = variables.read(match_c.slot)
    for (left, _), (right, _) in zip(sum_chain[:-1], output_chain[:-1], strict=True):
        if (
            isinstance(right.target, ast.Name)
            and variables.of(right.target.id) in slot_names
            and ast.unparse(left.target) != right.target.id
        ):
            return False
    for chain in (sum_chain, output_chain):
        bindings = variables.bound([chain[0][0]])
        for loop, _ in chain:
            if (
                not isinstance(loop.target, ast.Name)
                or bindings[variables.of(loop.target.id)] != 1
            ):
                return False
    return True


def fuse_cluster_online_pair(
    body: list[ast.stmt],
    constexpr_values: dict[str, int] | None,
    rename_groups: dict[str, str] | None = None,
    fast_math: bool = False,
) -> list[ast.stmt]:
    variables = _Variables(rename_groups)
    matcher = OnlinePairMatcher(body)

    # Top-level register-fragment caches (fuse_two_pass_loads output).
    caches: dict[str, tuple[int, int, str]] = {}
    for i, top in enumerate(body):
        if not (is_name_assign(top) and isinstance(top.value, ast.Call)):
            continue
        call = top.value
        if (
            isinstance(call.func, ast.Attribute)
            and call.func.attr == "make_rmem_tensor"
            and len(call.args) == 2
            and isinstance(call.args[0], ast.Constant)
            and isinstance(call.args[0].value, int)
        ):
            caches[top.targets[0].id] = (  # type: ignore[attr-defined]
                call.args[0].value,
                i,
                ast.unparse(call.args[1]),
            )

    for candidate in matcher.candidates():
        pair_idx, site_a, site_b = candidate.index, candidate.site_a, candidate.site_b
        reduced = _reduced_values(body, site_a, site_b, variables, set(caches))
        if reduced is None:
            continue
        mi_name = _max_variable(
            body, site_a, site_b, constexpr_values, variables, reduced
        )
        if mi_name is None:
            continue
        if (
            fast_math
            and _try_rewrite_pair(
                body, site_a, site_b, caches, mi_name, reduced, variables, pair_idx
            )
        ) or _try_rewrite_pair_exact(
            body,
            site_a,
            site_b,
            set(caches),
            mi_name,
            reduced,
            variables,
            pair_idx,
            fast_math,
        ):
            # Sites list is stale after a rewrite; one online pair per
            # kernel is the supported shape (softmax/logsumexp).
            break
    return body


def _try_rewrite_pair_exact(
    body: list[ast.stmt],
    site_a: _Site,
    site_b: _Site,
    caches: set[str],
    mi_name: str,
    reduced: _ReducedValues,
    variables: _Variables,
    k: int,
    fast_math: bool,
) -> bool:
    """Pair the exchanges while every exponential stays as written.

    ``_try_rewrite_pair`` caches sweep B's exponentials and rescales them in
    sweep C, which rounds each output differently; it needs fast_math.  This one
    only moves sweep B's ``exp2((x - mi) * C)`` (or natural ``exp(x - mi)``,
    see ``_exponent``) into the frame of the CTA's own maximum: the packed
    exchange folds the CTA sums with ``sum += s_r * exp2((m_r - m) * C)``
    (``exp(m_r - m)``), the reassociation the kernel's online recurrence
    already applies between tiles, and sweep C still computes its
    exponentials from the global maximum.

    Every read of ``mi`` (or a copy of it) between the sweeps must be the
    subtrahend of such an exponent, and site B must reduce exactly their
    sum.  Each exponent's minuend must be the very element site A
    max-reduced (``x - max(x)``): only then is it at most the CTA maximum,
    so the CTA frame cannot overflow, and an all--inf slice contributes
    nothing.
    """
    canon = variables.of
    acc = site_b.call.args[0]
    if not isinstance(acc, ast.Name):
        return False
    acc_name = canon(acc.id)
    between = body[site_a.top_idx + 1 : site_b.top_idx]
    region = [*between, *site_b.for_node.body[: site_b.stmt_idx]]
    if any(
        isinstance(node, (ast.AugAssign, ast.AnnAssign))
        for statement in region
        for node in ast.walk(statement)
    ):
        return False
    assigns = [
        node
        for statement in region
        for node in ast.walk(statement)
        if isinstance(node, ast.Assign)
    ]
    if any(not is_name_assign(node) for node in assigns):
        return False

    def target(node: ast.Assign) -> str:
        return canon(node.targets[0].id)  # type: ignore[attr-defined]

    # The emitter takes direct snapshots of mi between the sweeps or
    # inside the lane loop before the vector loop.
    copies = {
        target(node): node
        for node in assigns
        if isinstance(node.value, ast.Name) and canon(node.value.id) == mi_name
    }
    frames = {mi_name, *copies}

    def frame_subtraction(node: ast.AST) -> ast.BinOp | None:
        """``a - frame`` with no frame value in ``a``."""
        if (
            isinstance(node, ast.BinOp)
            and isinstance(node.op, ast.Sub)
            and isinstance(node.right, ast.Name)
            and canon(node.right.id) in frames
            and not any(canon(name) in frames for name in _loads(node.left))
        ):
            return node
        return None

    shifted = {
        target(node): node.value for node in assigns if frame_subtraction(node.value)
    }
    bindings = variables.bound(region)
    bindings.update(map(canon, target_names(site_b.for_node.target)))
    if any(
        bindings[name] != 1 or name == acc_name
        for name in shifted.keys() | copies.keys()
    ):
        return False

    # ``exp2(Float32(shift) * C)`` or ``exp(Float32(shift))`` with ``shift``
    # a frame subtraction.
    exponents: dict[int, float | None] = {}
    allowed: set[int] = set()
    subtractions: list[ast.BinOp] = [
        value for value in shifted.values() if isinstance(value, ast.BinOp)
    ]
    for statement in region:
        for node in ast.walk(statement):
            if not isinstance(node, ast.Call) or node.keywords:
                continue
            exponent = _exponent(node)
            if exponent is None:
                continue
            shift, scale = exponent
            if (
                isinstance(shift, ast.Call)
                and ast.unparse(shift.func) == "cutlass.Float32"
                and len(shift.args) == 1
                and not shift.keywords
            ):
                shift = shift.args[0]
            if isinstance(shift, ast.Name) and canon(shift.id) in shifted:
                allowed.add(id(shift))
            elif (subtraction := frame_subtraction(shift)) is not None:
                allowed.add(id(subtraction.right))
                subtractions.append(subtraction)
            else:
                continue
            exponents[id(node)] = scale
    scales = set(exponents.values())
    if len(scales) != 1:
        return False
    (scale,) = scales
    subtrahends = [
        value.right
        for value in shifted.values()
        if isinstance(value, ast.BinOp) and isinstance(value.right, ast.Name)
    ]
    allowed.update(id(node) for node in subtrahends)
    allowed.update(id(node.value) for node in copies.values())

    # Each exponential is named only to be accumulated (or not at all).
    named = {
        target(node)
        for node in assigns
        if id(node.value) in exponents and target(node) != acc_name
    }
    # A second binding could feed a different term to the update. It
    # would be rescaled as though it were the matched exponential.
    if any(bindings[name] != 1 for name in named):
        return False
    consumed = {
        id(node.value)
        for node in assigns
        if id(node.value) in exponents and target(node) in named
    }

    def accumulated(value: ast.expr) -> bool:
        """``acc + term`` with ``term`` an exponential or its name."""
        if not (
            isinstance(value, ast.BinOp)
            and isinstance(value.op, ast.Add)
            and isinstance(value.left, ast.Name)
            and canon(value.left.id) == acc_name
        ):
            return False
        term = value.right
        if (
            isinstance(term, ast.Call)
            and ast.unparse(term.func) == "cutlass.Float32"
            and len(term.args) == 1
            and not term.keywords
        ):
            term = term.args[0]
        if id(term) in exponents:
            consumed.add(id(term))
            return True
        if isinstance(term, ast.Name) and canon(term.id) in named:
            allowed.add(id(term))
            return True
        return False

    updates = 0
    for node in assigns:
        if target(node) != acc_name:
            continue
        value = node.value
        if accumulated(value):
            updates += 1
            allowed.add(id(value.left))  # type: ignore[union-attr]
        elif ast.unparse(value) not in {"cutlass.Float32(0)", "cutlass.Float32(0.0)"}:
            return False
    # A start ahead of these statements is not among the assignments above.
    if (
        updates == 0
        or bindings[acc_name] != sum(target(stmt) == acc_name for stmt in assigns)
        or set(exponents) - consumed
        or variables.bound(body[: site_a.top_idx + 1])[acc_name]
    ):
        return False
    parents = {
        id(child): node
        for node in ast.walk(site_b.for_node)
        for child in ast.iter_child_nodes(node)
    }
    # A top-level snapshot between the sweeps precedes every subtraction
    # in B. A snapshot inside B, like a shift or a named exponential,
    # must precede its use on every iteration of the enclosing loops.
    locals_b = {
        target(node): node
        for node in assigns
        if target(node) in shifted
        or target(node) in named
        or (target(node) in copies and node not in between)
    }
    tracked = frames | locals_b.keys() | {acc_name}
    for statement in region:
        for node in ast.walk(statement):
            if not (isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)):
                continue
            name = canon(node.id)
            if name in tracked and id(node) not in allowed:
                return False
            if name in locals_b:
                chain = _loop_chain(node, parents, site_b.for_node)
                if not chain or not any(
                    locals_b[name] in loop.body[: loop.body.index(holder)]
                    for loop, holder in chain
                ):
                    return False

    # Each minuend is the element site A max-reduced, at the same loop
    # positions.
    elements, reduced_chain, reduced_values = reduced
    for subtraction in subtractions:
        chain = _loop_chain(subtraction, parents, site_b.for_node)
        if (
            chain is None
            or not _same_loop_ranges(chain, reduced_chain, variables, elements.changing)
            or elements.values(subtraction.left, chain, caches) != reduced_values
        ):
            return False

    # The region's frame-dependent values stay in it: after site B only the
    # global ``mi`` (and site B's own reduce input) is read.
    local_values = (frames - {mi_name}) | locals_b.keys()
    for statement in [
        *site_b.for_node.body[site_b.stmt_idx :],
        *body[site_b.top_idx + 1 :],
    ]:
        for node in ast.walk(statement):
            if not (isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)):
                continue
            name = canon(node.id)
            if name in local_values or (name == acc_name and node is not acc):
                return False

    # --- everything matched; apply the rewrite. -------------------------
    negative_inf = _unique_name(body, canon, f"_pair_negative_inf_{k}")
    frame = _unique_name(body, canon, f"_pair_frame_{k}")
    _localize_site_a(site_a)
    # An all--inf CTA slice has the zero frame, so its exponentials of
    # -inf - -inf do not poison its sum; the packed exchange keeps the true
    # local maximum, so a globally all--inf row still produces NaN.
    after_a = body.index(site_a.for_node) + 1
    body[after_a:after_a] = [
        _stmt(f"{negative_inf} = {mi_name} == cutlass.Float32(float('-inf'))"),
        _stmt(f"{frame} = cutlass.Float32(0) if {negative_inf} else {mi_name}"),
    ]
    for statement in region:
        for node in ast.walk(statement):
            if (
                isinstance(node, ast.BinOp)
                and isinstance(node.right, ast.Name)
                and id(node.right) in allowed
                and frame_subtraction(node) is not None
            ):
                node.right = ast.Name(id=frame, ctx=ast.Load())
    _pair_site_b(
        site_b, mi_name, scale, fast_math, _unique_name(body, canon, f"_pair_gmax_{k}")
    )
    _rebuffer_pair(body, site_a, site_b)
    for statement in body:
        ast.fix_missing_locations(statement)
    return True


def _max_variable(
    body: list[ast.stmt],
    site_a: _Site,
    site_b: _Site,
    constexpr_values: dict[str, int] | None,
    variables: _Variables,
    reduced: _ReducedValues,
) -> str | None:
    """The (canonical) max variable ``mi`` that site A's result feeds, when
    both sites run once and site A's result reaches only ``mi``."""
    from .hoist_warp_reduce import _static_trip_count

    if _static_trip_count(site_a.for_node, constexpr_values) != 1:
        return None
    if _static_trip_count(site_b.for_node, constexpr_values) != 1:
        return None
    # Matching ranges do not prove coverage if a sweep can skip a max
    # update or leave a cache slot unwritten.
    if any(
        isinstance(node, (ast.Break, ast.Continue))
        for site in (site_a, site_b)
        for node in ast.walk(site.for_node)
    ):
        return None

    canon = variables.of
    # The fold must reach the reduction intact. Its one identity start
    # precedes the fold, outside the one-trip wrapper for rolled sweeps.
    _, max_chain, max_values = reduced
    acc = site_a.call.args[0]
    assert isinstance(acc, ast.Name)
    acc_name = canon(acc.id)
    before = body[: site_a.top_idx]
    prefix = site_a.for_node.body[: site_a.stmt_idx]
    outer_fold = prefix.index(max_chain[0][1])
    if variables.bound([*before, *prefix])[acc_name] != 2 or not any(
        is_name_assign(stmt)
        and canon(stmt.targets[0].id) == acc_name
        and _literal(stmt.value) == -math.inf
        for stmt in [*before, *prefix[:outer_fold]]
    ):
        return None
    tail = site_a.for_node.body[site_a.stmt_idx + 1 :]
    if not tail or not all(is_name_assign(s) for s in tail):
        return None
    chain_targets = [s.targets[0].id for s in tail]  # type: ignore[attr-defined]
    mi_name = canon(chain_targets[-1])
    # Neither loop index may overwrite the carried maximum. The packed
    # exchange also restores it after writing the sum.
    if canon(site_b.target) == mi_name or any(
        canon(name) == mi_name
        for site in (site_a, site_b)
        for name in target_names(site.for_node.target)
    ):
        return None
    # Sweep B must see the actual maximum. For example, local_max +
    # local_max reads only the expected name but can lie far below it.
    # Track copies of the max (True) and its -inf identity (False) in
    # statement order, including aliases of a carried variable.
    carriers = {canon(site_a.target): True}
    if initializers := variables.bound(before)[mi_name]:
        if initializers != 1 or not any(
            is_name_assign(top)
            and canon(top.targets[0].id) == mi_name
            and _literal(top.value) == -math.inf
            for top in before
        ):
            return None
        carriers[mi_name] = False
    if variables.bound(
        [
            *prefix,
            *body[site_a.top_idx + 1 : site_b.top_idx],
            *site_b.for_node.body[: site_b.stmt_idx],
        ]
    )[mi_name]:
        return None

    def carries_maximum(expr: ast.expr) -> bool | None:
        expr = _strip_maximum_casts(expr, max_values)
        if isinstance(expr, ast.Name):
            return carriers.get(canon(expr.id))
        if _literal(expr) == -math.inf:
            return False
        if _is_nan_max(expr):
            left, right = map(carries_maximum, expr.args)
            if left is not None and right is not None:
                return left or right
        return None

    for stmt, name in zip(tail, chain_targets, strict=True):
        value = carries_maximum(stmt.value)
        if value is None:
            return None
        carriers[canon(name)] = value
    if not carriers[mi_name]:
        return None

    # No escape of the local-valued intermediates past sweep A.
    intermediates = carriers.keys() - {mi_name}
    for top in body[site_a.top_idx + 1 :]:
        for name in _loads(top):
            if canon(name) in intermediates:
                return None
    return mi_name


def _unique_name(body: list[ast.stmt], canon: Callable[[str], str], name: str) -> str:
    used_names = {
        node.id
        for statement in body
        for node in ast.walk(statement)
        if isinstance(node, ast.Name)
    }
    used_names.update(canon(used) for used in tuple(used_names))
    while name in used_names or canon(name) != name:
        name += "_"
    return name


def _localize_site_a(site_a: _Site) -> None:
    """Site A becomes a CTA-local block reduce (drop the buf/mbar args)."""
    block_args = ", ".join(ast.unparse(a) for a in site_a.call.args[:4])
    site_a.assign.value = _stmt(
        f"_x = {_BLOCK_REDUCE}({block_args}, group_span={site_a.group_span})"
    ).value
    ast.fix_missing_locations(site_a.assign)


def _pair_site_b(
    site_b: _Site, mi_name: str, scale: float | None, fast_math: bool, gmax: str
) -> None:
    """Site B exchanges the ``(local_max, local_sum)`` pair once and every
    later read of ``mi`` sees the global maximum."""
    pair_call_src = (
        f"{gmax}, {site_b.target} = {_PAIR_REDUCE}("
        f"{ast.unparse(site_b.call.args[0])}, {mi_name}, "
        f"{ast.unparse(site_b.call.args[3])}, {site_b.buf_name}, "
        f"{site_b.mbar_name}, group_span={site_b.group_span}, "
        f"cluster_n={site_b.cluster_n}, scale={scale!r}, "
        f"fastmath={fast_math})"
    )
    site_b.for_node.body[site_b.stmt_idx : site_b.stmt_idx + 1] = [
        _stmt(pair_call_src),
        _stmt(f"{mi_name} = {gmax}"),
    ]


def _try_rewrite_pair(
    body: list[ast.stmt],
    site_a: _Site,
    site_b: _Site,
    caches: dict[str, tuple[int, int, str]],
    mi_name: str,
    reduced: _ReducedValues,
    variables: _Variables,
    k: int,
) -> bool:
    canon = variables.of
    bindings = variables.bound(body)

    def frame_binding(stmt: ast.stmt) -> tuple[str, float | None] | None:
        """A single binding of a frame to the unscaled maximum.

        The scale hoist snapshots an exponential's unscaled maximum in
        each sweep. The scale then belongs to the difference. For a
        distributed product or FMA only the identity scale is guaranteed
        to preserve every FP32 maximum. Even with a finite global frame,
        a local maximum times the scale can overflow or round below the
        exact product that the FMA subtracts it from.
        """
        if not is_name_assign(stmt):
            return None
        name = canon(stmt.targets[0].id)
        if bindings[name] != 1:
            return None
        value = stmt.value
        if isinstance(value, ast.Name) and canon(value.id) == mi_name:
            return name, None
        if (
            isinstance(value, ast.BinOp)
            and isinstance(value.op, ast.Mult)
            and isinstance(value.left, ast.Name)
            and canon(value.left.id) == mi_name
            and isinstance(value.right, ast.Constant)
            and type(value.right.value) is float
            and value.right.value == 1.0
        ):
            return name, value.right.value
        return None

    # Every live read of mi between the sweeps binds a candidate frame.
    scaled_before: dict[str, float | None] = {}
    region: list[tuple[ast.stmt, bool]] = [
        (stmt, False) for stmt in body[site_a.top_idx + 1 : site_b.top_idx]
    ]
    region.extend((stmt, True) for stmt in site_b.for_node.body[: site_b.stmt_idx])

    def _read_anywhere(name: str) -> bool:
        target_canon = canon(name)
        for top in body:
            for other in ast.walk(top):
                if (
                    isinstance(other, ast.Name)
                    and isinstance(other.ctx, ast.Load)
                    and canon(other.id) == target_canon
                ):
                    return True
        return False

    for stmt, _in_sweep_b in region:
        for sub_stmt in ast.walk(stmt):
            if not isinstance(sub_stmt, ast.Assign):
                continue
            if not any(canon(n) == mi_name for n in _loads(sub_stmt.value)):
                continue
            if (binding := frame_binding(sub_stmt)) is not None:
                name, scale = binding
                scaled_before[name] = scale
                continue
            # Dead alias copies (e.g. ``mi_copy = mi``) are harmless.
            if is_name_assign(sub_stmt) and not _read_anywhere(
                sub_stmt.targets[0].id  # type: ignore[attr-defined]
            ):
                continue
            return False
        # Statements that read mi outside any Assign (calls, stores)?
        assign_reads = set()
        for sub_stmt in ast.walk(stmt):
            if isinstance(sub_stmt, ast.Assign):
                assign_reads.update(id(n) for n in ast.walk(sub_stmt.value))
                for tgt in sub_stmt.targets:
                    assign_reads.update(id(n) for n in ast.walk(tgt))
        for node in ast.walk(stmt):
            if (
                isinstance(node, ast.Name)
                and isinstance(node.ctx, ast.Load)
                and canon(node.id) == mi_name
                and id(node) not in assign_reads
            ):
                return False
    if not scaled_before:
        return False

    # --- sweep B: the vec-loop exp2 keyed by one of the scaled vars.
    match_b = _find_vec_exp(
        site_b.for_node, site_b.assign, scaled_before, set(caches), variables
    )
    if match_b is None:
        return False
    scaled0 = match_b.scaled
    scale_const = scaled_before[scaled0]
    centered = scale_const is None
    if centered:
        shift = _centered_exponent(match_b.exp_call)
        assert shift is not None
        scale_const = shift[1]
    # No OTHER scaled candidate may feed anything (they'd keep local-max
    # values alive with unknown consumers).
    for name in scaled_before:
        if name != scaled0 and _read_anywhere(name):
            return False

    # The explicit emitter duplicates the exp2 in the next statement.
    # The rolled emitter adds its name there. Require adjacency so no
    # intervening statement can change an operand of the duplicate.
    acc = site_b.call.args[0]
    if not isinstance(acc, ast.Name) or not is_name_assign(match_b.exp_stmt):
        return False
    acc_variable = canon(acc.id)
    vec_body = match_b.vec_for.body
    acc_stmt = match_b.exp_stmt
    exp_assign = None
    exp_variable = None
    if acc_stmt.value is match_b.exp_call:
        exp_assign = acc_stmt
        exp_variable = canon(exp_assign.targets[0].id)
        index = vec_body.index(exp_assign) + 1
        if index == len(vec_body):
            return False
        acc_stmt = vec_body[index]
    if not is_name_assign(acc_stmt) or canon(acc_stmt.targets[0].id) != acc_variable:
        return False
    update = acc_stmt.value
    if not (
        isinstance(update, ast.BinOp)
        and isinstance(update.op, ast.Add)
        and isinstance(update.left, ast.Name)
        and canon(update.left.id) == acc_variable
    ):
        return False
    term = update.right.args[0] if _float32(update.right) else update.right
    if exp_assign is None:
        # The only exponential is already the term of the update.
        if term is not match_b.exp_call:
            return False
    elif isinstance(term, ast.Name):
        if canon(term.id) != exp_variable:
            return False
    elif not _is_exp2(term) or ast.unparse(term) != ast.unparse(match_b.exp_call):
        return False

    # --- the frame: sweep B's sum moves into the frame of the CTA's own
    # maximum, which bounds its exponents only if every term the update adds
    # is the exponential of the very element site A max-reduced (at the same
    # loop positions, with no mask on either), less the scaled maximum.
    elements, max_chain, max_values = reduced
    parents = {
        id(child): node
        for node in ast.walk(site_b.for_node)
        for child in ast.iter_child_nodes(node)
    }
    sum_chain = _loop_chain(acc_stmt, parents, site_b.for_node)
    if sum_chain is None or not _same_loop_ranges(
        max_chain, sum_chain, variables, elements.changing
    ):
        return False
    # Only an unconditional snapshot before the sum loop can stand for
    # its frame, both inside the loop and in the later rescale.
    sweep_b = site_b.for_node
    frame_setup = [
        *body[site_a.top_idx + 1 : site_b.top_idx],
        *sweep_b.body[: sweep_b.body.index(sum_chain[0][1])],
    ]
    scale_assignment = next(
        (
            stmt
            for stmt in frame_setup
            if is_name_assign(stmt) and canon(stmt.targets[0].id) == scaled0
        ),
        None,
    )
    if scale_assignment is None:
        return False

    def minuend(exponential: ast.Call) -> ast.expr | None:
        """The value the exponential centers on the matched maximum."""
        if not _is_exp2(exponential):
            return None
        if centered:
            shift = _centered_exponent(exponential)
            if (
                shift is None
                or shift[1] != scale_const
                or canon(shift[0].right.id) != scaled0
            ):
                return None
            return shift[0].left
        argument = exponential.args[0]
        if _scaled_exp_subtrahend(argument, {scaled0: scale_const}, variables) is None:
            return None
        if isinstance(argument, ast.Call):
            return argument.args[0]
        assert isinstance(argument, ast.BinOp)
        product = argument.left
        if (
            isinstance(product, ast.BinOp)
            and isinstance(product.op, ast.Mult)
            and isinstance(product.right, ast.Constant)
            and product.right.value == scale_const
        ):
            return product.left
        return None

    # The terms name the scaled maximum, bound between the sweeps or at the
    # head of sweep B: it is the one binding of its variable (above).
    # Unmasked sums only: the write sweep's elements get the cached
    # exponentials whatever mask the max and the sum are under.
    terms = elements.values(update.right, sum_chain, set(caches), given={scaled0})
    if not _terms_follow_the_maximum(max_values, terms, minuend, masked=False):
        return False

    # --- sweep C: a later top-level loop recomputing the same exp2 with a
    # different (post-exchange) scaled variable, again bound only there.
    scaled_after: dict[str, tuple[float | None, int]] = {}
    for i in range(site_b.top_idx + 1, len(body)):
        binding = frame_binding(body[i])
        if binding is not None and binding[1] == scaled_before[scaled0]:
            name, scale = binding
            scaled_after[name] = (scale, i)
    if not scaled_after:
        return False
    match_c = None
    sweep_c_top_idx = None
    for i in range(site_b.top_idx + 1, len(body)):
        top = body[i]
        if not isinstance(top, ast.For):
            continue
        found = _find_vec_exp(
            top,
            None,
            {name: value for name, (value, _) in scaled_after.items()},
            set(caches),
            variables,
        )
        if found is not None:
            if match_c is not None:
                return False
            match_c = found
            sweep_c_top_idx = i
    if match_c is None or match_c.canonical != match_b.canonical:
        return False
    scaled1 = match_c.scaled
    if scaled1 == scaled0:
        return False
    assert sweep_c_top_idx is not None
    scaled1_idx = scaled_after[scaled1][1]
    if (
        scaled1_idx >= sweep_c_top_idx
        or variables.bound(
            [
                *site_b.for_node.body[site_b.stmt_idx + 1 :],
                *body[site_b.top_idx + 1 : scaled1_idx],
            ]
        )[mi_name]
    ):
        return False

    sweep_c = body[sweep_c_top_idx]
    assert isinstance(sweep_c, ast.For)
    between = variables.bound(body[site_b.top_idx : sweep_c_top_idx + 1])
    if between.keys() & (match_b.free | match_c.free):
        return False
    if not _cache_loops_match(sum_chain, sweep_c, match_c, variables, between.keys()):
        return False
    # The sweep-C exp2 must be the whole RHS of a Name assignment so the
    # cached value can substitute for it.
    if not (
        is_name_assign(match_c.exp_stmt) and match_c.exp_stmt.value is match_c.exp_call
    ):
        return False

    # --- the values the rewrite puts into the CTA's frame have no other
    # use.  Up to site B the accumulator is bound only by zero starts
    # between the sweeps or in sweep B and by that one update (anything else
    # added to it would be rescaled with the sum), and read only by the
    # update and site B.  The scaled maximum is read only by the update's
    # exponential and by the statements that name that exponential; those
    # names are read only by the update, until sweep C binds them anew.
    frame_region = [stmt for stmt, _in_sweep_b in region]
    frame_bindings = variables.bound(frame_region)
    frame_bindings.update(map(canon, target_names(site_b.for_node.target)))
    acc_bindings = [
        node
        for stmt in frame_region
        for node in ast.walk(stmt)
        if is_name_assign(node) and canon(node.targets[0].id) == acc_variable  # type: ignore[attr-defined]
    ]
    if (
        variables.bound(body[: site_a.top_idx + 1])[acc_variable]
        or frame_bindings[acc_variable] != len(acc_bindings)
        or any(
            node is not acc_stmt and _literal(node.value) != 0.0  # type: ignore[attr-defined]
            for node in acc_bindings
        )
    ):
        return False
    # Reusing the standalone exponential in the update is safe only
    # while its name still holds that value. Sweep C may bind it anew.
    if exp_variable is not None and frame_bindings[exp_variable] != 1:
        return False
    read_as_matched = {id(update.left), id(acc)}
    for expression in (match_b.exp_call, term):
        read_as_matched.update(id(node) for node in ast.walk(expression))
    # Where a read of a name of the exponential is the update's, or of sweep
    # C's binding of the same name.
    exponential_read = {id(term)}
    if canon(match_c.exp_stmt.targets[0].id) == exp_variable:  # type: ignore[attr-defined]
        vec_c = match_c.vec_for.body
        rebound = next(i for i, stmt in enumerate(vec_c) if stmt is match_c.exp_stmt)
        for stmt in [*vec_c[rebound + 1 :], *body[sweep_c_top_idx + 1 :]]:
            exponential_read.update(id(name) for name in ast.walk(stmt))
    for position, top in enumerate(body):
        for node in ast.walk(top):
            if not (isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)):
                continue
            variable = canon(node.id)
            if variable in (acc_variable, scaled0) and id(node) not in read_as_matched:
                return False
            if (
                variable == exp_variable
                and position >= site_b.top_idx
                and id(node) not in exponential_read
            ):
                return False

    # --- everything matched; apply the rewrite. -------------------------
    cache_size, cache_alloc_idx = caches[match_b.cache][:2]

    exp_cache = _unique_name(body, canon, f"_pair_exp_cache_{k}")
    rescale = _unique_name(body, canon, f"_pair_rescale_{k}")
    negative_inf = _unique_name(body, canon, f"_pair_negative_inf_{k}")
    # 1) site A -> CTA-local block reduce (drop buf/mbar args).
    _localize_site_a(site_a)

    # An all--inf CTA slice contributes zero when another CTA has a finite
    # maximum. Normalize that slice in the zero frame so exp(-inf - -inf)
    # does not poison the local sum. Keep the true local maximum in the
    # packed exchange: a globally all--inf row must still produce NaN, and
    # NaN input elements continue to poison their local exponential/sum.
    local_frame = f"(cutlass.Float32(0) if {negative_inf} else {mi_name})"
    if not centered:
        local_frame += f" * {scale_const!r}"
    scale_assignment.value = _stmt(f"_x = {local_frame}").value

    # 2) sweep B: name the exp2 (reuse an existing ``v = exp2(...)`` if the
    # emitter already produced one), cache it, and reference it in the
    # accumulator update.
    if exp_assign is not None:
        exp_name = exp_assign.targets[0].id
    else:
        exp_name = _unique_name(body, canon, f"_pair_e_{k}")
        exp_assign = _stmt(f"{exp_name} = {ast.unparse(match_b.exp_call)}")
        vec_body.insert(vec_body.index(acc_stmt), exp_assign)
    store = _stmt(f"{exp_cache}[{ast.unparse(match_b.slot)}] = {exp_name}")
    vec_body.insert(vec_body.index(exp_assign) + 1, store)

    replacement = ast.Name(id=exp_name, ctx=ast.Load())
    if _float32(update.right):
        update.right.args[0] = replacement
    else:
        update.right = replacement
    ast.fix_missing_locations(acc_stmt)

    # 3) site B -> single packed pair exchange + global-max reassignment.
    _pair_site_b(
        site_b,
        mi_name,
        scale_const,
        fast_math=True,
        gmax=_unique_name(body, canon, f"_pair_gmax_{k}"),
    )

    # 4) sweep C: the cached exp replaces the recompute.  When the exp
    # feeds exactly one multiply by a scalar that is only read inside this
    # sweep (the hoisted ``1/denom``), fold the CTA-uniform rescale into
    # that scalar instead of paying a per-element multiply.  The exp and
    # the scalar are variables: from sweep C on the exp has this one binding
    # and that one read, and the scalar has its one binding ahead of the
    # rescale and that multiply as its one read, under any of its names
    # (another reader, in the sweep or elsewhere, would see it rescaled).
    exp_target = canon(match_c.exp_stmt.targets[0].id)  # type: ignore[attr-defined]
    fold_scalar = None
    exp_reads = sum(
        canon(n) == exp_target for top in body[sweep_c_top_idx:] for n in _loads(top)
    )
    if exp_reads == 1 and variables.bound(body[sweep_c_top_idx:])[exp_target] == 1:
        for stmt in match_c.vec_for.body:
            if not (is_name_assign(stmt) and isinstance(stmt.value, ast.BinOp)):
                continue
            value = stmt.value
            if not isinstance(value.op, ast.Mult):
                continue
            names = [o.id for o in (value.left, value.right) if isinstance(o, ast.Name)]
            if exp_target in map(canon, names) and len(names) == 2:
                other = next(n for n in names if canon(n) != exp_target)
                read_elsewhere = (
                    sum(canon(n) == canon(other) for top in body for n in _loads(top))
                    != 1
                )
                defined_before = (
                    bindings[canon(other)] == 1
                    and any(
                        is_name_assign(top) and canon(top.targets[0].id) == canon(other)  # type: ignore[attr-defined]
                        for top in body[: scaled1_idx + 1]
                    )
                )
                if not read_elsewhere and defined_before:
                    fold_scalar = other
                break
    if fold_scalar is not None:
        match_c.exp_stmt.value = _stmt(
            f"_x = {exp_cache}[{ast.unparse(match_c.slot)}]"
        ).value
    else:
        match_c.exp_stmt.value = _stmt(
            f"_x = {exp_cache}[{ast.unparse(match_c.slot)}] * {rescale}"
        ).value
    ast.fix_missing_locations(match_c.exp_stmt)
    _prune_dead_assigns(
        match_c.vec_for.body,
        [body[sweep_c_top_idx], *body[sweep_c_top_idx + 1 :]],
        variables,
    )

    # 5) top-level declarations: the f32 exp cache next to the load cache,
    # and the rescale factor after the post-exchange scaled var.
    # Restore the true -inf for the rescale. Subtracting a finite global
    # maximum gives a zero factor, even far below zero. Subtracting -inf
    # gives NaN for *every* reader, including an unnormalized numerator.
    local = f"(cutlass.Float32(float('-inf')) if {negative_inf} else {scaled0})"
    difference = f"{local} - {scaled1}"
    if centered:
        difference = f"({difference}) * {scale_const!r}"
    rescale_stmts = [_stmt(f"{rescale} = cute.math.exp2({difference})")]
    if fold_scalar is not None:
        rescale_stmts.append(_stmt(f"{fold_scalar} = {fold_scalar} * {rescale}"))
    body[scaled1_idx + 1 : scaled1_idx + 1] = rescale_stmts
    body.insert(
        cache_alloc_idx + 1,
        _stmt(f"{exp_cache} = cute.make_rmem_tensor({cache_size}, cutlass.Float32)"),
    )
    body.insert(
        body.index(site_a.for_node) + 1,
        _stmt(f"{negative_inf} = {mi_name} == cutlass.Float32(float('-inf'))"),
    )

    _rebuffer_pair(body, site_a, site_b)
    return True


def _rebuffer_pair(body: list[ast.stmt], site_a: _Site, site_b: _Site) -> None:
    """Site B's receive buffer becomes ``cluster_n`` Int64 pair slots, and
    site A's buffer/mbarrier (now unused) are removed."""
    for top in body:
        if is_name_assign(top) and top.targets[0].id == site_b.buf_name:  # type: ignore[attr-defined]
            top.value = _stmt(
                f"_x = cute.arch.alloc_smem(cutlass.Int64, {site_b.cluster_n})"
            ).value
            ast.fix_missing_locations(top)
    removable: list[int] = []
    for i, top in enumerate(body):
        if (
            is_name_assign(top)
            and top.targets[0].id
            in (  # type: ignore[attr-defined]
                site_a.buf_name,
                site_a.mbar_name,
            )
            or isinstance(top, ast.If)
            and site_a.mbar_name in _loads(top)
        ):
            removable.append(i)
    kept = [top for i, top in enumerate(body) if i not in removable]
    leftover_reads = [
        name
        for top in kept
        for name in _loads(top)
        if name in (site_a.buf_name, site_a.mbar_name)
    ]
    if not leftover_reads:
        for i in reversed(removable):
            del body[i]
