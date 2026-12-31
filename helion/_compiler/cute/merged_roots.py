"""Merge the per-root launches of independent GEMM roots into one launch.

A kernel whose top-level ``hl.tile`` loops are independent GEMMs
(``ordered_phases.independent_roots``) lowers as one tcgen05 launch per root
(``generate_ordered_phases``).  Under ``tcgen05_merge_roots`` every root renders
the same persistent region pipeline, two-CTA or one-CTA
(``repair._normalize_region_merge`` ties the tiles, ring depths, pid type and
schedule), so the per-root kernels differ only in
their operands, extents and epilogues.  ``merge_stage_launches`` replaces them
with one persistent kernel over the concatenated tile list:

* the setup (tiled MMA, SMEM rings, TMEM, pipelines and their states) is the
  roots' common one, emitted once;
* each warp role keeps its static persistent scheduler, now over the tiles of
  every root, and runs each tile with the body of the root that owns it::

      while tcgen05_role_local_0_work_tile.is_valid_tile:
          tcgen05_merged_tile = tcgen05_role_local_0_work_tile.tile_idx[0] >> 1
          if tcgen05_merged_tile < 512:
              virtual_pid = tcgen05_merged_tile
              ...  # root 0's TMA-load body
          else:
              virtual_pid = tcgen05_merged_tile - 512
              ...  # root 1's TMA-load body
          tcgen05_role_local_0_tile_sched.advance_to_next_work()
          ...

  The pipeline states advance across roots, so the tiles of all roots stream
  through one AB ring and one accumulator ring, and the epilogue of one
  root's tile overlaps the mainloop of the next root's.  Roots that run the
  same code but for the ends of their tiles and their TMA descriptors have
  one copy of it (``shared_tile_body``).  The roots' tiles
  come longest K first (a linear layer's wgrad, K = tokens, before its
  dgrad): the schedulers deal the tiles round-robin, and the last, partial
  wave then holds the cheapest ones.  On the CLC region schedule
  (``persistent_clc``) each role reads the unit from the mailbox its
  scheduler warp fills (``tcgen05_role_local_0_mailbox[0] >> 1``) and the
  hardware tile scheduler hands each CTA pair the next unit as it frees up,
  greedy over the same order (``_merge_clc_role_block``);
* each root keeps its own TMA atoms (renamed ``<name>_r<root>``): the host
  wrapper builds every root's atoms for the one launch from the concatenated
  wrapper plans, their tensor indices remapped to the merged arguments;
* a root split ``S`` ways (``tcgen05_region_split_k``, the persistent
  split-K of its own launch) runs ``S`` units a tile, split by split, its
  units costed ``ceil(K / S)`` in the longest-first order (so where its
  per-unit K still exceeds the short-K roots' they deal ahead of them, and
  those tiles overlap its partial exchange).  Its own launch reads a unit's
  split from the work tile's dim 2, which the merged problem has not: the
  merged body reads it from the unit (``_split_unit_decode``)::

      if tcgen05_merged_tile < 64:
          virtual_pid = tcgen05_merged_tile
          tcgen05_split_k_idx = virtual_pid // 32
          virtual_pid = virtual_pid - tcgen05_split_k_idx * 32
          ...  # root 1's body: dW's 32 tiles, two splits
      else:
          virtual_pid = tcgen05_merged_tile - 64
          ...  # root 0's body

  Its split workspace stays the root's (``tcgen05_split_k_workspace_r1``);
  the launcher holds one a launch, so one root splits at most.

Without the merge the same kernel launches once per root, each launch with its
own grid and a pipeline that drains between roots::

    seg2__region_0(x, w0, w1, _launcher=_launcher, y0=y0, y1=y1)
    seg2__region_1(x, w0, w1, _launcher=_launcher, y0=y0, y1=y1)

A statement that differs between the roots is kept only where that is safe: a
pure assignment (an extent, a view of a root's operand) is emitted once per
root under renamed targets, and a cache warm-up (descriptor or L2 prefetches)
once per root.  A statement that differs only through the roots' operand
layouts, which a tile shape and dtype make one size (the SMEM rings and the
pipelines sized from them, the cluster-wide barrier arrive), is emitted once,
from the first root's layouts; an expression statement that calls a method of
a root's own layout object (``tiled_mma.set(...)``) runs once per root
instead, and an assignment that does refuses the merge.  A value derived from
the roots' tensors (a view of a root's output, its TMA tiles, a view of an
input every root reads) is never shared this way.  Anything else with effects
refuses the merge, as do roots whose host functions differ in a statement
besides the launch and a root kernel without the role-local persistent
structure (``InvalidConfig``).
"""

from __future__ import annotations

import ast
import collections
import copy
import dataclasses
import hashlib
import re
from typing import TYPE_CHECKING
from typing import cast

from ... import exc
from ..compile_environment import CompileEnvironment
from .materialized_fission_codegen import drop_launch_count
from .shared_tile_body import TileRoot
from .shared_tile_body import shared_bodies
from .tcgen05.merged_phase_sync import MERGED_SYNC_PLAN_KIND
from .tcgen05.merged_phase_sync import resolved_sync_constants
from .tcgen05.merged_phase_sync import validate_phase_deps
from .tcgen05_prologue import PROLOGUE_RUNTIME_MODULE

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Sequence

    from ..host_function import HostFunction

_ROLE_SCHED_PARAMS = re.compile(r"^tcgen05_role_local_(\d+)_tile_sched_params$")
# A CLC role (``tcgen05_persistence_model="clc_persistent"``) walks the work
# tiles its CTA's mailbox receives from the scheduler warp.
_ROLE_MAILBOX = re.compile(r"^tcgen05_role_local_(\d+)_mailbox$")
# The CLC scheduler warp's block: the role index ``_role_index`` gives it.
_CLC_SCHEDULER = -1
_CLC_SCHED_PARAMS = "tcgen05_clc_initial_sched_params"
_BLOCK_SIZE = re.compile(r"^_BLOCK_SIZE_(\d+)$")
_STAGE_MODULE = re.compile(r"^_helion_cute_region_\d+_module_*$")
_MERGED_TILE = "tcgen05_merged_tile"
# Wrapper-plan kinds of a plain tcgen05 GEMM, and the keys holding indices into
# the kernel's tensor arguments.
# A root's persistent ``tcgen05_split_k`` (``tcgen05_region_split_k``): its
# workspace pointer is a wrapper-only kernel parameter (the plan's ``param``),
# and the launcher holds one such workspace per launch.
_SPLIT_K_PLAN = "helion_tcgen05_split_k"
_PLAN_KINDS = frozenset(
    {
        "tcgen05_ab_tma",
        "tcgen05_d_tma",
        "tcgen05_aux_tma",
        _SPLIT_K_PLAN,
        MERGED_SYNC_PLAN_KIND,
    }
)
_PLAN_INDEX_KEYS = ("lhs_idx", "rhs_idx", "d_idx", "c_idx")
_PLAN_INDEX_LIST_KEYS = ("lhs_member_idxs", "rhs_member_idxs")
# Calls (by their last name) a statement may make and still be emitted once per
# root: value conversions and view constructions without effects.
_PURE_CALLS = frozenset(
    {
        "Int32",
        "Int64",
        "Float32",
        "Boolean",
        "min",
        "max",
        "int",
        "local_tile",
        "partition_A",
        "partition_B",
        "partition_C",
        "tma_partition",
        "group_modes",
        "rank",
        "make_layout",
        "make_tensor",
        "slice_",
        "flat_divide",
        "append",
        "transform_partitioned_tensor_layout",
        "size",
        "floordiv_nonneg",
        "mod_nonneg",
        "get_slice",
        "tiled_divide",
        "cosize",
        "recast_ptr",
        "make_identity_tensor",
        "get_flat_coord",
        "make_trivial_tiled_mma",
        "make_smem_layout_a",
        "make_smem_layout_b",
        "make_fragment_A",
        "make_fragment_B",
        "make_fragment_C",
        "partition_shape_C",
        "size_in_bytes",
    }
)
# The calls that build a root's operand layouts: the tiled MMA (its operand
# major modes) and the A/B SMEM layouts.  Roots on one tile shape and dtype
# that differ only there (a K-major and an MN-major operand) have layouts of
# one size, so a statement that sizes a shared resource from them (the SMEM
# rings, the AB pipeline's transaction bytes, the TMEM columns) is emitted
# once, from the first root's layouts.
_LAYOUT_CALLS = frozenset(
    {"make_trivial_tiled_mma", "make_smem_layout_a", "make_smem_layout_b"}
)
# Calls of a statement that only warms caches: TMA descriptor and L2 line
# prefetches, and the non-blocking mbarrier probe an L2 warm-up polls.
_WARM_CALLS = frozenset(
    {"prefetch_descriptor", "prefetch", "mbarrier_test_wait", "range_constexpr"}
)


class _Refused(Exception):
    """The per-root kernels cannot share one launch."""


class _Renames(list[dict[str, str]]):
    """The per-root rename maps, the original names whose per-root values are
    operand layouts (``_LAYOUT_CALLS`` and what derives from them), and those
    whose per-root values derive from a root's own tensors (its tensor and
    wrapper-plan parameters), which no root shares."""

    def __init__(self, maps: list[dict[str, str]], taken: set[str]) -> None:
        super().__init__(maps)
        self.layout: set[str] = set()
        self.tensor: set[str] = set()
        # Every name the stage modules use, and every name made here.
        self.taken = taken
        # Each root's per-root copy of a name it assigns differently from the
        # other roots: one copy for all of that root's assignments, so the
        # branches of an ``if`` rebind the same name.
        self.split: list[dict[str, str]] = [{} for _ in maps]
        # Each root's names whose per-root copy a merged compound statement
        # made (an untaken branch, a non-elected thread, a loop iteration may
        # skip it): until a plain assignment binds the name again, no later
        # statement may read it.
        self.poisoned: list[set[str]] = [set() for _ in maps]

    def fresh(self, base: str) -> str:
        """``base``, or ``base_<n>``: a name no stage module uses yet."""
        name, suffix = base, 0
        while name in self.taken:
            suffix += 1
            name = f"{base}_{suffix}"
        self.taken.add(name)
        return name

    def differing(self, stmt: ast.AST) -> set[str]:
        """The names ``stmt`` reads or writes that roots rename differently."""
        return {
            node.id
            for node in ast.walk(stmt)
            if isinstance(node, ast.Name)
            and len({maps.get(node.id, node.id) for maps in self}) > 1
        }


@dataclasses.dataclass
class _Stage:
    """One per-root stage module, parsed."""

    module: ast.Module
    kernel: ast.FunctionDef
    host: ast.FunctionDef
    launch: ast.Call
    constants: dict[str, int]
    kernel_attrs: dict[str, ast.expr]
    tensor_params: list[str]
    plan_params: list[str]
    plans: list[dict[str, object]]


def _call_name(node: ast.Call) -> str:
    return ast.unparse(node.func).rsplit(".", 1)[-1]


def _calls_only(node: ast.AST, allowed: frozenset[str]) -> bool:
    return all(
        not isinstance(sub, ast.Call) or _call_name(sub) in allowed
        for sub in ast.walk(node)
    )


class _Renamer(ast.NodeTransformer):
    def __init__(self, names: dict[str, str]) -> None:
        self.names = names

    def visit_Name(self, node: ast.Name) -> ast.Name:
        new = self.names.get(node.id)
        if new is None:
            return node
        return ast.copy_location(ast.Name(id=new, ctx=node.ctx), node)


def _renamed(node: ast.AST, names: dict[str, str]) -> ast.AST:
    return _Renamer(names).visit(copy.deepcopy(node))


def _launches(host: ast.FunctionDef) -> list[ast.Call]:
    return [
        node
        for node in ast.walk(host)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "_launcher"
    ]


class _LaunchMask(ast.NodeTransformer):
    """Replace a stage host's launch call with one placeholder."""

    def visit_Call(self, node: ast.Call) -> ast.AST:
        if isinstance(node.func, ast.Name) and node.func.id == "_launcher":
            return ast.copy_location(ast.Name(id="_launcher", ctx=ast.Load()), node)
        return self.generic_visit(node)


def _host_statements(stage: _Stage, names: dict[str, str]) -> list[str]:
    """A stage host's signature and statements, its launch masked and its
    names renamed by ``names``, for comparing the roots' hosts."""
    host = _LaunchMask().visit(_renamed(stage.host, names))
    assert isinstance(host, ast.FunctionDef)
    return [ast.dump(host.args), *(ast.dump(stmt) for stmt in host.body)]


def _parse_stage(source: str, kernel_name: str, host_name: str) -> _Stage:
    module = ast.parse(source)
    kernel = host = None
    constants: dict[str, int] = {}
    kernel_attrs: dict[str, ast.expr] = {}
    for stmt in module.body:
        if isinstance(stmt, ast.FunctionDef) and stmt.name == kernel_name:
            kernel = stmt
        elif isinstance(stmt, ast.FunctionDef) and stmt.name == host_name:
            host = stmt
        elif isinstance(stmt, ast.FunctionDef):
            raise _Refused(f"stage module defines {stmt.name}")
        elif isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
            target = stmt.targets[0]
            if isinstance(target, ast.Name) and _BLOCK_SIZE.match(target.id):
                value = stmt.value
                if not (isinstance(value, ast.Constant) and type(value.value) is int):
                    raise _Refused(f"non-constant {target.id}")
                constants[target.id] = value.value
            elif (
                isinstance(target, ast.Attribute)
                and isinstance(target.value, ast.Name)
                and target.value.id == kernel_name
            ):
                kernel_attrs[target.attr] = stmt.value
            else:
                raise _Refused(f"stage module assigns {ast.unparse(target)}")
        elif not isinstance(stmt, (ast.Import, ast.ImportFrom)):
            raise _Refused(f"stage module statement {ast.unparse(stmt)[:80]}")
    if kernel is None or host is None:
        raise _Refused("stage module without its kernel or host function")
    launches = _launches(host)
    if len(launches) != 1:
        raise _Refused("stage host without exactly one launch")
    launch = launches[0]
    if (
        len(launch.args) < 3
        or not isinstance(launch.args[0], ast.Name)
        or launch.args[0].id != kernel_name
        or not all(isinstance(arg, ast.Name) for arg in launch.args[2:])
    ):
        raise _Refused("stage launch arguments are not plain tensors")
    tensor_count = len(launch.args) - 2
    params = [arg.arg for arg in kernel.args.args]
    tensor_params = params[:tensor_count]
    if tensor_params != [cast("ast.Name", arg).id for arg in launch.args[2:]]:
        raise _Refused("stage kernel tensor parameters differ from its launch")
    plans_expr = kernel_attrs.pop("_helion_cute_wrapper_plans", None)
    if plans_expr is None:
        raise _Refused("stage kernel without wrapper plans")
    plans = cast("list[dict[str, object]]", ast.literal_eval(plans_expr))
    for plan in plans:
        if plan["kind"] not in _PLAN_KINDS:
            raise _Refused(f"wrapper plan kind {plan['kind']!r}")
    plan_params = [arg for plan in plans for arg in _plan_args(plan)]
    if params[tensor_count:] != plan_params:
        raise _Refused("stage kernel parameters differ from its wrapper plans")
    return _Stage(
        module=module,
        kernel=kernel,
        host=host,
        launch=launch,
        constants=constants,
        kernel_attrs=kernel_attrs,
        tensor_params=tensor_params,
        plan_params=plan_params,
        plans=plans,
    )


def _plan_args(plan: dict[str, object]) -> list[str]:
    """The kernel parameters a wrapper plan passes, in order: its
    ``kernel_args``, or a workspace pointer (``param``)."""
    if plan["kind"] in (_SPLIT_K_PLAN, MERGED_SYNC_PLAN_KIND):
        return [str(plan["param"])]
    return [str(arg) for arg in cast("list[object]", plan["kernel_args"])]


def _per_root_assignment(stmt: ast.stmt) -> bool:
    """An assignment of plain names from a pure value (an extent, a view)."""
    return (
        isinstance(stmt, ast.Assign)
        and all(
            isinstance(target, ast.Name)
            or (
                isinstance(target, ast.Tuple)
                and all(isinstance(elt, ast.Name) for elt in target.elts)
            )
            for target in stmt.targets
        )
        and _calls_only(stmt.value, _PURE_CALLS)
    )


def _warm_up_only(stmt: ast.stmt) -> bool:
    """A statement that only warms caches: at least one prefetch, with pure
    control flow and local names assigned from pure values around it."""
    return _warm_up_part(stmt) and any(
        isinstance(node, ast.Call)
        and _call_name(node) in _WARM_CALLS - {"range_constexpr"}
        for node in ast.walk(stmt)
    )


def _warm_up_part(stmt: ast.stmt) -> bool:
    warm = _PURE_CALLS | _WARM_CALLS
    if isinstance(stmt, ast.Expr):
        return (
            isinstance(stmt.value, ast.Call)
            and _call_name(stmt.value) in _WARM_CALLS
            and _calls_only(stmt.value, warm)
        )
    if isinstance(stmt, ast.Assign):
        return _per_root_assignment(stmt)
    if isinstance(stmt, ast.If):
        return (
            _calls_only(stmt.test, warm)
            and all(_warm_up_part(inner) for inner in stmt.body)
            and all(_warm_up_part(inner) for inner in stmt.orelse)
        )
    if isinstance(stmt, ast.For):
        return (
            isinstance(stmt.target, ast.Name)
            and _calls_only(stmt.iter, warm)
            and not stmt.orelse
            and all(_warm_up_part(inner) for inner in stmt.body)
        )
    return False


def _assigned_names(stmt: ast.AST) -> list[str]:
    return [
        node.id
        for node in ast.walk(stmt)
        if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store)
    ]


def _calls_a_method_of(stmt: ast.stmt, names: set[str]) -> bool:
    """Whether ``stmt`` calls a method of one of ``names``."""
    return any(
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and isinstance(node.func.value, ast.Name)
        and node.func.value.id in names
        for node in ast.walk(stmt)
    )


def _read_before_assigned(stmts: Sequence[ast.stmt], assigned: set[str]) -> set[str]:
    """The names ``stmts`` may read before they assign them, ``assigned``
    bound on entry: on some path through them, a read that no assignment
    before it binds.  A loop body counts as running more than once, so a
    name it reads before assigning it is such a read too."""
    early: set[str] = set()
    for stmt in stmts:
        if isinstance(stmt, ast.Assign):
            early |= set(_reads(stmt.value)) - assigned
            assigned = assigned | set(_assigned_names(stmt))
        elif isinstance(stmt, ast.If):
            early |= set(_reads(stmt.test)) - assigned
            early |= _read_before_assigned(stmt.body, set(assigned))
            early |= _read_before_assigned(stmt.orelse, set(assigned))
            assigned = assigned | _definite_assignments(stmt)
        elif isinstance(stmt, ast.For) and not stmt.orelse:
            early |= set(_reads(stmt.iter)) - assigned
            early |= _read_before_assigned(
                stmt.body, assigned | set(_assigned_names(stmt.target))
            )
        else:
            early |= set(_reads(stmt)) - assigned
            assigned = assigned | set(_assigned_names(stmt))
    return early


def _per_root_copy(
    root: int,
    stmt: ast.stmt,
    renames: _Renames,
    loop_reads: frozenset[str],
    *,
    scope_compound: bool = False,
) -> ast.stmt:
    """Emit one root's copy of ``stmt`` with its assigned names renamed per
    root (``<name>_r<root>``).  Checks loop-carried and read-before-assigned
    hazards.  When ``scope_compound`` is True (independent single-root drain),
    updates ``renames.tensor`` / ``renames.layout``, clears assignment poison,
    and scopes compound warm-up locals out of ``renames[root]``."""
    targets = _assigned_names(stmt)
    if loop_reads.intersection(targets):
        raise _Refused(
            "a per-root value carried across a merged loop's iterations: "
            + ", ".join(sorted(loop_reads.intersection(targets)))
        )
    if not isinstance(stmt, ast.Assign) and (
        early := set(targets) & _read_before_assigned([stmt], set())
    ):
        # Renamed as a whole, the block would read the root's copy of
        # such a name before anything binds it.
        raise _Refused(
            "a warm-up block reads a name before it assigns it: "
            + ", ".join(sorted(early))
        )
    if scope_compound and isinstance(stmt, ast.Assign):
        reads = set(_reads(stmt))
        if reads & renames.tensor:
            renames.tensor.update(targets)
        elif reads & renames.layout or any(
            isinstance(node, ast.Call) and _call_name(node) in _LAYOUT_CALLS
            for node in ast.walk(stmt)
        ):
            renames.layout.update(targets)
    incoming = dict(renames[root]) if scope_compound else None
    for name in targets:
        if name not in renames.split[root]:
            renames.split[root][name] = renames.fresh(f"{name}_r{root}")
    fresh = {name: renames.split[root][name] for name in targets}
    if isinstance(stmt, ast.Assign):
        value = cast("ast.expr", _renamed(stmt.value, renames[root]))
        renamed_targets = [cast("ast.expr", _renamed(t, fresh)) for t in stmt.targets]
        renames[root].update(fresh)
        if scope_compound:
            renames.poisoned[root].difference_update(targets)
        return ast.copy_location(
            ast.Assign(targets=renamed_targets, value=value, type_comment=None), stmt
        )
    renames[root].update(fresh)
    emitted = cast("ast.stmt", _renamed(stmt, renames[root]))
    if scope_compound and not isinstance(stmt, ast.Expr):
        assert incoming is not None
        for name in set(renames[root]) - set(incoming):
            renames[root].pop(name, None)
            renames.poisoned[root].add(name)
    return emitted


def _per_root_copies(
    originals: Sequence[ast.stmt], renames: _Renames, loop_reads: frozenset[str]
) -> list[ast.stmt]:
    """One copy of the statement per root, the names it assigns renamed per
    root (``<name>_r<root>``, unique in the merged module, one copy per name
    and root), so later statements read the root's own copy."""
    return [
        _per_root_copy(root, stmt, renames, loop_reads)
        for root, stmt in enumerate(originals)
    ]


def _merge_blocks(
    blocks: Sequence[Sequence[ast.stmt]],
    renames: _Renames,
    loop_reads: frozenset[str] = frozenset(),
) -> list[ast.stmt]:
    """Align the roots' statement lists: a statement every root renders alike
    is emitted once; one that differs is emitted per root when that is safe.
    When roots have different counts of pure per-root assignments or cache
    warm-ups (e.g. a K-parts root partitioning ``P`` operand pairs beside a
    single-K GEMM root), those safe per-root statements drain independently
    while shared or effectful statements remain aligned across all roots.
    ``loop_reads``: the names the enclosing merged loops carry from one
    iteration into the next (``_live_in``)."""
    num_roots = len(blocks)
    cursors = [0] * num_roots
    out: list[ast.stmt] = []
    while any(cursors[r] < len(blocks[r]) for r in range(num_roots)):
        all_active = all(cursors[r] < len(blocks[r]) for r in range(num_roots))
        if all_active:
            originals = [blocks[r][cursors[r]] for r in range(num_roots)]
            for root, stmt in enumerate(originals):
                _refuse_poisoned_reads(stmt, renames, root)
            versions = [
                cast("ast.stmt", _renamed(stmt, renames[root]))
                for root, stmt in enumerate(originals)
            ]
            same_remaining = (
                len({len(blocks[r]) - cursors[r] for r in range(num_roots)}) == 1
            )
            aligned = True
            if len({ast.dump(version) for version in versions}) == 1:
                if set(_reads(originals[0])) & renames.tensor:
                    renames.tensor.update(_assigned_names(originals[0]))
                out.append(versions[0])
            elif same_remaining and all(
                _per_root_assignment(version) for version in versions
            ):
                reads = {name for stmt in originals for name in _reads(stmt)}
                assigned = [
                    name for stmt in originals for name in _assigned_names(stmt)
                ]
                if reads & renames.tensor:
                    renames.tensor.update(assigned)
                elif reads & renames.layout or any(
                    isinstance(node, ast.Call) and _call_name(node) in _LAYOUT_CALLS
                    for stmt in originals
                    for node in ast.walk(stmt)
                ):
                    renames.layout.update(assigned)
                out.extend(_per_root_copies(originals, renames, loop_reads))
            elif (
                merged := _merge_compound(originals, versions, renames, loop_reads)
            ) is not None:
                out.extend(merged)
            elif (
                isinstance(originals[0], (ast.Assign, ast.Expr))
                and len({ast.dump(stmt) for stmt in originals}) == 1
                and (differing := renames.differing(originals[0]))
                and differing <= renames.layout
                and not set(_reads(originals[0])) & renames.tensor
                and (
                    isinstance(originals[0], ast.Expr)
                    or not _calls_a_method_of(originals[0], differing)
                )
            ):
                if _calls_a_method_of(originals[0], differing):
                    out.extend(versions)
                else:
                    out.append(versions[0])
            elif same_remaining and all(_warm_up_only(version) for version in versions):
                incoming = [dict(maps) for maps in renames]
                out.extend(_per_root_copies(originals, renames, loop_reads))
                if not isinstance(originals[0], ast.Expr):
                    _compound_locals(incoming, renames)
            else:
                aligned = False
            if aligned:
                for root, stmt in enumerate(originals):
                    if isinstance(stmt, ast.Assign):
                        renames.poisoned[root].difference_update(_assigned_names(stmt))
                    cursors[root] += 1
                continue
        remaining = [len(blocks[r]) - cursors[r] for r in range(num_roots)]
        min_rem = min(remaining)
        drainable: list[int] = []
        for root in range(num_roots):
            if remaining[root] <= 0:
                continue
            stmt = blocks[root][cursors[root]]
            _refuse_poisoned_reads(stmt, renames, root)
            version = cast("ast.stmt", _renamed(stmt, renames[root]))
            if _per_root_assignment(version) or _warm_up_only(version):
                drainable.append(root)
        longer = [r for r in drainable if remaining[r] > min_rem]
        to_drain = longer or drainable
        if not to_drain:
            if all_active:
                first_v = cast("ast.stmt", _renamed(blocks[0][cursors[0]], renames[0]))
                raise _Refused(
                    "the roots differ in a statement with effects: "
                    + ast.unparse(first_v).splitlines()[0][:120]
                )
            raise _Refused("the roots differ in statement structure")
        for root in to_drain:
            stmt = blocks[root][cursors[root]]
            out.append(
                _per_root_copy(root, stmt, renames, loop_reads, scope_compound=True)
            )
            cursors[root] += 1
    return out


def _merge_compound(
    originals: Sequence[ast.stmt],
    versions: Sequence[ast.stmt],
    renames: _Renames,
    loop_reads: frozenset[str],
) -> list[ast.stmt] | None:
    """An ``if`` / ``with`` / ``for`` whose header every root renders alike,
    its bodies merged statement by statement; None when the headers differ.

    Its bodies may not run (an untaken branch, a non-elected thread, a loop
    whose last iteration skips a statement), so a per-root copy it makes of
    a shared name stays local to it: no statement after it reads the name
    before binding it again (``_compound_locals``), and each branch of an
    ``if`` reads the names as they stood before the ``if``."""
    first = versions[0]
    if not all(type(version) is type(first) for version in versions):
        return None
    incoming = [dict(maps) for maps in renames]
    merged: ast.stmt
    if isinstance(first, ast.If):
        if len({ast.dump(cast("ast.If", v).test) for v in versions}) != 1:
            return None
        ifs = cast("Sequence[ast.If]", originals)
        poisoned = [set(names) for names in renames.poisoned]
        body = _merge_blocks([item.body for item in ifs], renames, loop_reads)
        _compound_locals(incoming, renames)
        after_body = [set(names) for names in renames.poisoned]
        # The else branch starts from the state before the if.
        for root, names in enumerate(renames.poisoned):
            names.clear()
            names.update(poisoned[root])
        orelse = _merge_blocks([item.orelse for item in ifs], renames, loop_reads)
        for root, names in enumerate(renames.poisoned):
            names.update(after_body[root])
        merged = ast.If(test=first.test, body=body, orelse=orelse)
    elif isinstance(first, ast.With):
        headers = {
            ast.dump(ast.Tuple(elts=[i.context_expr for i in v.items], ctx=ast.Load()))
            for v in cast("Sequence[ast.With]", versions)
        }
        if len(headers) != 1 or any(i.optional_vars for i in first.items):
            return None
        with_stmts = cast("Sequence[ast.With]", originals)
        poisoned = [set(names) for names in renames.poisoned]
        merged = ast.With(
            items=first.items,
            body=_merge_blocks([item.body for item in with_stmts], renames, loop_reads),
        )
        # The body may not run: an assignment in it binds no name for sure.
        for root, names in enumerate(renames.poisoned):
            names.update(poisoned[root])
    elif isinstance(first, ast.For):
        fors = cast("Sequence[ast.For]", originals)
        headers = {
            ast.dump(ast.Tuple(elts=[v.target, v.iter], ctx=ast.Load()))
            for v in cast("Sequence[ast.For]", versions)
        }
        if len(headers) != 1 or any(item.orelse for item in fors):
            return None
        reads = loop_reads.union(
            *(_live_in(item.body, _assigned_names(item.target)) for item in fors)
        )
        poisoned = [set(names) for names in renames.poisoned]
        merged = ast.For(
            target=first.target,
            iter=first.iter,
            body=_merge_blocks([item.body for item in fors], renames, reads),
            orelse=[],
        )
        for root, names in enumerate(renames.poisoned):
            names.update(poisoned[root])
    else:
        return None
    _compound_locals(incoming, renames)
    return [ast.copy_location(merged, first)]


def _refuse_poisoned_reads(node: ast.AST, renames: _Renames, root: int) -> None:
    """Refuse the merge when ``node`` reads a name of ``root`` that a merged
    compound statement poisoned (``_compound_locals``)."""
    if read := renames.poisoned[root] & set(_reads(node)):
        raise _Refused(
            "a per-root copy made under a condition is read after it: "
            + ", ".join(sorted(read))
        )


def _compound_locals(incoming: Sequence[dict[str, str]], renames: _Renames) -> None:
    """Return the names a merged compound statement gave per-root copies to
    their state before it, and poison them: a path that skipped the copy's
    assignment would read it unset after the statement."""
    for root, maps in enumerate(renames):
        for name, value in list(maps.items()):
            if incoming[root].get(name, name) == value:
                continue
            if name in incoming[root]:
                maps[name] = incoming[root][name]
            else:
                del maps[name]
            renames.poisoned[root].add(name)


def _reads(node: ast.AST) -> collections.Counter[str]:
    """How often ``node`` reads each name (an augmented assignment reads its
    target too)."""
    return collections.Counter(
        sub.id
        for sub in ast.walk(node)
        if isinstance(sub, ast.Name) and isinstance(sub.ctx, ast.Load)
    ) + collections.Counter(
        sub.target.id
        for sub in ast.walk(node)
        if isinstance(sub, ast.AugAssign) and isinstance(sub.target, ast.Name)
    )


def _live_in(body: Sequence[ast.stmt], defined: Sequence[str]) -> set[str]:
    """The names a loop body may read before an iteration assigns them: the
    values one iteration carries into the next.  A compound statement counts
    every name it reads as read at its start, and assigns a name for sure
    only when it is an ``if`` both of whose branches do."""
    assigned = set(defined)
    live: set[str] = set()
    for stmt in body:
        reads_from = stmt.value if isinstance(stmt, ast.Assign) else stmt
        live |= set(_reads(reads_from)) - assigned
        assigned |= _definite_assignments(stmt)
    return live


def _definite_assignments(stmt: ast.stmt) -> set[str]:
    """The names ``stmt`` assigns on every path through it."""
    if isinstance(stmt, ast.If):
        body: set[str] = set()
        for inner in stmt.body:
            body |= _definite_assignments(inner)
        orelse: set[str] = set()
        for inner in stmt.orelse:
            orelse |= _definite_assignments(inner)
        return body & orelse
    if isinstance(
        stmt, (ast.For, ast.While, ast.With, ast.AsyncFor, ast.AsyncWith, ast.Try)
    ):
        return set()
    return set(_assigned_names(stmt))


def _role_index(stmt: ast.stmt) -> int | None:
    """The role-local scheduler a top-level role block owns, if it is one:
    its static scheduler's or CLC mailbox's role index, or ``_CLC_SCHEDULER``
    for the CLC scheduler warp's block."""
    if not isinstance(stmt, ast.If):
        return None
    for inner in stmt.body:
        if (
            isinstance(inner, ast.Assign)
            and len(inner.targets) == 1
            and isinstance(inner.targets[0], ast.Name)
        ):
            name = inner.targets[0].id
            if match := _ROLE_SCHED_PARAMS.match(name) or _ROLE_MAILBOX.match(name):
                return int(match.group(1))
            if name == _CLC_SCHED_PARAMS:
                return _CLC_SCHEDULER
    return None


def _static_int(expr: ast.expr, constants: dict[str, int]) -> int:
    """Evaluate a scheduler extent: integer arithmetic over the block sizes."""
    allowed = (
        ast.Expression,
        ast.BinOp,
        ast.UnaryOp,
        ast.Constant,
        ast.Name,
        ast.Load,
        ast.operator,
        ast.unaryop,
    )
    for node in ast.walk(expr):
        if not isinstance(node, allowed) or (
            isinstance(node, ast.Name) and node.id not in constants
        ):
            raise _Refused(f"non-static scheduler extent {ast.unparse(expr)}")
        if isinstance(node, ast.Constant) and type(node.value) is not int:
            raise _Refused(f"non-integer scheduler extent {ast.unparse(expr)}")
    value = eval(
        compile(ast.Expression(body=expr), "<extent>", "eval"),
        {"__builtins__": {}},
        dict(constants),
    )
    assert type(value) is int
    return value


def _tile_counts(
    params: Sequence[ast.stmt],
    constants: Sequence[dict[str, int]],
    planes: list[int] | None = None,
) -> tuple[list[int], int, ast.expr]:
    """The tiles of each root's scheduler problem ``(tiles_m * cluster_m,
    tiles_n, l)``, the cluster's M extent and its shape expression;
    ``planes`` receives each root's ``tiles_m * tiles_n`` (one plane of its
    ``l`` axis: a batch, or a persistent split, ``_split_unit_decode``)."""
    counts = []
    cluster_dump = None
    cluster_m = 0
    cluster_expr: ast.expr | None = None
    for root, stmt in enumerate(params):
        call = cast("ast.Assign", stmt).value
        if not (
            isinstance(call, ast.Call)
            and ast.unparse(call.func) == "cutlass.utils.PersistentTileSchedulerParams"
            and len(call.args) == 2
            and not call.keywords
            and isinstance(call.args[0], ast.Tuple)
            and isinstance(call.args[1], ast.Tuple)
        ):
            raise _Refused("role scheduler without a static problem shape")
        shape = [_static_int(dim, constants[root]) for dim in call.args[0].elts]
        cluster = [_static_int(dim, {}) for dim in call.args[1].elts]
        if len(shape) != 3 or len(cluster) != 3 or cluster[1:] != [1, 1]:
            raise _Refused("a merged launch clusters along M only")
        cluster_m = cluster[0]
        if cluster_m & (cluster_m - 1) or shape[0] % cluster_m:
            raise _Refused("scheduler M extent is not whole clusters")
        counts.append(shape[0] // cluster_m * shape[1] * shape[2])
        if planes is not None:
            planes.append(shape[0] // cluster_m * shape[1])
        dump = ast.dump(call.args[1])
        if cluster_dump is not None and dump != cluster_dump:
            raise _Refused("the roots differ in cluster shape")
        cluster_dump = dump
        cluster_expr = call.args[1]
    assert cluster_expr is not None
    return counts, cluster_m, cluster_expr


def _merge_role_block(
    blocks: Sequence[ast.If],
    renames: _Renames,
    constants: Sequence[dict[str, int]],
    role: int,
    order: Sequence[int],
    merged_tile: str,
    stages: Sequence[_Stage],
) -> tuple[ast.If, list[int], int]:
    params_name = f"tcgen05_role_local_{role}_tile_sched_params"
    sched_name = f"tcgen05_role_local_{role}_tile_sched"
    work_name = f"tcgen05_role_local_{role}_work_tile"
    for root, block in enumerate(blocks):
        _refuse_poisoned_reads(block.test, renames, root)
    if len({ast.dump(_renamed(b.test, renames[r])) for r, b in enumerate(blocks)}) != 1:
        raise _Refused("the roots differ in a role predicate")
    if any(block.orelse for block in blocks):
        raise _Refused("role block with an else branch")
    bodies = [block.body for block in blocks]
    params_positions: list[int] = []
    loop_positions: list[int] = []
    for body in bodies:
        params_at = [
            i
            for i, stmt in enumerate(body)
            if isinstance(stmt, ast.Assign) and _assigned_names(stmt) == [params_name]
        ]
        loops = [
            i
            for i, stmt in enumerate(body)
            if isinstance(stmt, ast.While)
            and ast.unparse(stmt.test) == f"{work_name}.is_valid_tile"
        ]
        if len(params_at) != 1 or len(loops) != 1 or loops[0] < params_at[0]:
            raise _Refused("role block without one persistent work-tile loop")
        params_positions.append(params_at[0])
        loop_positions.append(loops[0])
    planes: list[int] = []
    counts, cluster_m, cluster = _tile_counts(
        [body[params_positions[r]] for r, body in enumerate(bodies)],
        constants,
        planes,
    )
    merged = _merge_blocks(
        [body[: params_positions[r]] for r, body in enumerate(bodies)], renames
    )
    merged.append(
        ast.parse(
            f"{params_name} = cutlass.utils.PersistentTileSchedulerParams("
            f"({sum(counts) * cluster_m}, 1, 1), {ast.unparse(cluster)})"
        ).body[0]
    )
    merged.extend(
        _merge_blocks(
            [
                body[params_positions[r] + 1 : loop_positions[r]]
                for r, body in enumerate(bodies)
            ],
            renames,
        )
    )
    advance = [
        f"{sched_name}.advance_to_next_work()",
        f"{work_name} = {sched_name}.get_current_work()",
    ]
    root_bodies = []
    for root, body in enumerate(bodies):
        loop_at = loop_positions[root]
        _refuse_poisoned_reads(body[loop_at], renames, root)
        inner = cast("ast.While", body[loop_at]).body
        if not (
            len(inner) > 3
            and isinstance(inner[0], ast.Assign)
            and _assigned_names(inner[0]) == ["virtual_pid"]
            and work_name in ast.unparse(inner[0].value)
            and [ast.unparse(stmt) for stmt in inner[-2:]] == advance
        ):
            raise _Refused("role loop is not a scheduler walk over virtual_pid")
        virtual_pid = cast("ast.Assign", inner[0]).value
        root_bodies.append(
            [
                cast("ast.stmt", _renamed(stmt, renames[root]))
                for stmt in _split_unit_decode(
                    inner[1:-2], f"{work_name}.tile_idx[2]", planes[root]
                )
            ]
        )
    loop: list[ast.stmt] = [
        _unit_from(merged_tile, f"{work_name}.tile_idx[0]", cluster_m, virtual_pid),
        *_unit_decode(
            merged_tile,
            order,
            counts,
            root_bodies,
            _tile_roots(stages, renames, counts, planes, virtual_pid),
            renames.fresh,
            _runtime_name(stages),
        ),
    ]
    loop.extend(ast.parse("\n".join(advance)).body)
    merged.append(
        ast.While(
            test=cast("ast.While", bodies[0][loop_positions[0]]).test,
            body=loop,
            orelse=[],
        )
    )
    merged.extend(
        _merge_blocks(
            [body[loop_positions[r] + 1 :] for r, body in enumerate(bodies)], renames
        )
    )
    return ast.If(test=blocks[0].test, body=merged, orelse=[]), counts, cluster_m


def _tile_roots(
    stages: Sequence[_Stage],
    renames: _Renames,
    counts: Sequence[int],
    planes: Sequence[int],
    virtual_pid: ast.expr,
) -> list[TileRoot] | None:
    """What the code of each root's tiles follows from beside its statements, or None if
    a plan does not tell it, or a tile counts in Int64."""
    if "cutlass.Int64(" in ast.unparse(virtual_pid) or not _runtime_name(stages):
        return None
    sizes = ("m_size", "n_size", "k_total_size")
    apart = {*sizes, "kernel_args", *_PLAN_INDEX_KEYS, *_PLAN_INDEX_LIST_KEYS}
    roots = []
    for root, stage in enumerate(stages):
        matmuls = [plan for plan in stage.plans if plan["kind"] == "tcgen05_ab_tma"]
        if len(matmuls) != 1:
            return None
        m, n, k, bm, bn, bk = (
            matmuls[0].get(key) for key in (*sizes, "bm", "bn", "bk")
        )
        if not all(type(value) is int for value in (m, n, k, bm, bn, bk)):
            return None
        roots.append(
            TileRoot(
                # Not the block sizes: every root has the same, by names of its own.
                own={
                    name: common
                    for common, name in renames[root].items()
                    if not _BLOCK_SIZE.match(common)
                },
                extents=cast(
                    "tuple[int, int, int, int]", (m, n, k, counts[root] // planes[root])
                ),
                tile=cast("tuple[int, int, int, int]", (bm, bn, bk, 1)),
                plans=repr(
                    [
                        sorted((k, v) for k, v in plan.items() if k not in apart)
                        for plan in stage.plans
                    ]
                ),
            )
        )
    return roots


def _runtime_name(stages: Sequence[_Stage]) -> str:
    """What the stage modules call ``_tcgen05_prologue_runtime``, which they import to
    decode a tile, or ``""``."""
    names = {
        alias.asname or ""
        for stage in stages
        for stmt in stage.module.body
        if isinstance(stmt, ast.Import)
        for alias in stmt.names
        if alias.name == PROLOGUE_RUNTIME_MODULE
    }
    return names.pop() if len(names) == 1 else ""


def _split_unit_decode(
    body: Sequence[ast.stmt], split_coord: str, plane: int
) -> list[ast.stmt]:
    """A root body of a merged launch, its persistent split's unit read from
    ``virtual_pid`` instead of the work tile.

    A split root's own launch carries its splits on the scheduler's dim 2
    (``split_k_exchange.render_split_k_prologue_persistent``; ``split_coord``
    reads it: the static scheduler's ``work_tile.tile_idx[2]``, a CLC role's
    mailbox slot 2), which the merged problem ``(units * cluster_m, 1, 1)``
    does not have: there the
    root's units run ``virtual_pid`` over ``plane`` tiles a split, split by
    split, so each role (TMA load, MMA and epilogue alike) takes the split
    from it and the tile from what remains.  A 1024 x 1024 wgrad on 128 x 256
    pair tiles (32 tiles) in two splits::

        tcgen05_split_k_idx = cutlass.Int32(tcgen05_role_local_0_work_tile.tile_idx[2])

    becomes::

        tcgen05_split_k_idx = virtual_pid // cutlass.Int32(32)
        virtual_pid = virtual_pid - tcgen05_split_k_idx * cutlass.Int32(32)
    """
    out: list[ast.stmt] = []
    for stmt in body:
        if (
            isinstance(stmt, ast.Assign)
            and len(stmt.targets) == 1
            and isinstance(stmt.targets[0], ast.Name)
            and ast.unparse(stmt.value) == f"cutlass.Int32({split_coord})"
        ):
            idx = stmt.targets[0].id
            out.extend(
                ast.parse(
                    f"{idx} = virtual_pid // cutlass.Int32({plane})\n"
                    f"virtual_pid = virtual_pid - {idx} * cutlass.Int32({plane})"
                ).body
            )
            continue
        if split_coord in ast.unparse(stmt):
            raise _Refused("a root body reads its work tile's dim 2")
        out.append(stmt)
    return out


def _unit_from(
    unit: str, coordinate: str, cluster_m: int, virtual_pid: ast.expr
) -> ast.stmt:
    """``unit = <scheduler M coordinate> >> log2(cluster_m)``: the merged work
    unit a role's tile scheduler (``tile_idx[0]``) or CLC mailbox (word 0)
    names, over the merged problem ``(units * cluster_m, 1, 1)``. It is as wide as
    ``virtual_pid``, which a root's own launch makes of the scheduler's coordinates."""
    if "cutlass.Int64(" in ast.unparse(virtual_pid):
        coordinate = f"cutlass.Int64({coordinate})"
    shift = cluster_m.bit_length() - 1
    return ast.parse(
        f"{unit} = {coordinate}" + (f" >> cutlass.Int32({shift})" if shift else "")
    ).body[0]


def _unit_decode(
    unit: str,
    order: Sequence[int],
    counts: Sequence[int],
    root_bodies: Sequence[Sequence[ast.stmt]],
    roots: Sequence[TileRoot] | None,
    fresh: Callable[[str], str],
    runtime: str,
) -> list[ast.stmt]:
    """Run merged work unit ``unit`` with the body of the root that owns it.

    The roots' units follow one another in ``order`` (``counts[root]`` each);
    each root's first unit is its ``virtual_pid`` 0, which its body decodes
    into its own tile coordinates, as its own launch did. The static
    schedulers (``tile_idx[0]``) and the CLC mailboxes deal the same units::

        if unit < 512:
            virtual_pid = unit
            ...  # root 0's body
        else:
            virtual_pid = unit - 512
            ...  # root 1's body

    Roots whose bodies are the same but for the ends of their tiles and their TMA
    descriptors run one (``shared_bodies``, with its ``fresh`` and ``runtime``), if
    ``roots`` tells what they are.
    """
    starts = [0] * len(order)
    for position, root in enumerate(order[1:], start=1):
        starts[root] = starts[order[position - 1]] + counts[order[position - 1]]
    ends = [start + count for start, count in zip(starts, counts, strict=True)]
    offsets = [f" - cutlass.Int32({start})" if start else "" for start in starts]
    codes: dict[tuple[int, ...], list[ast.stmt]] = {}
    if roots is not None:
        reads = [_read_before_assigned(body, {"virtual_pid"}) for body in root_bodies]
        carried = set().union(*reads)
        codes = shared_bodies(unit, starts, root_bodies, roots, carried, fresh, runtime)
    shared = {root for group in codes for root in group}
    codes |= {
        (root,): [
            ast.parse(f"virtual_pid = {unit}{offsets[root]}").body[0],
            *root_bodies[root],
        ]
        for root in order
        if root not in shared
    }
    groups = sorted(codes, key=lambda group: min(starts[root] for root in group))
    chain: list[ast.stmt] = codes[groups[-1]]
    for at in reversed(range(len(groups) - 1)):
        group = groups[at]
        end = max(ends[root] for root in group)
        test = f"{unit} < cutlass.Int32({end})"
        if any(starts[root] < end for other in groups[at + 1 :] for root in other):
            # The tiles of another root lie between those of this group.
            test = " or ".join(
                f"({unit} >= cutlass.Int32({starts[root]}) "
                f"and {unit} < cutlass.Int32({ends[root]}))"
                for root in group
            )
        chain = [
            ast.If(
                test=ast.parse(test, mode="eval").body, body=codes[group], orelse=chain
            )
        ]
    return chain


def _clc_counts(
    bodies: Sequence[Sequence[ast.stmt]],
    constants: Sequence[dict[str, int]],
    planes: list[int] | None = None,
) -> tuple[list[int], int, ast.expr] | None:
    """The tiles of each root's CLC scheduler problem, read from its scheduler
    warp's ``tcgen05_clc_initial_sched_params`` (``_tile_counts``, which
    fills ``planes``), or ``None`` for roots on static schedulers."""
    params = []
    for body in bodies:
        found = [
            inner
            for stmt in body
            if _role_index(stmt) == _CLC_SCHEDULER
            for inner in cast("ast.If", stmt).body
            if isinstance(inner, ast.Assign)
            and _assigned_names(inner) == [_CLC_SCHED_PARAMS]
        ]
        if len(found) > 1:
            raise _Refused("CLC scheduler block with two problem shapes")
        params.append(found[0] if found else None)
    if all(stmt is None for stmt in params):
        return None
    if any(stmt is None for stmt in params):
        raise _Refused("the roots differ in scheduler family")
    return _tile_counts(cast("list[ast.stmt]", params), constants, planes)


def _common_ends(bodies: Sequence[Sequence[ast.stmt]], reads: str) -> tuple[int, int]:
    """How many leading and trailing statements every body shares, dumped as
    written, to run once around the chain of the bodies.

    The trailing ones run after the chain, where a name first assigned
    inside one of its branches is undefined: none of them reads ``reads``
    or a name the bodies assign before them. The leading ones run before
    the chain: none reads ``reads``, and they stop short of the trailing
    ones.
    """
    dumps = [[ast.dump(stmt) for stmt in body] for body in bodies]
    shortest = min(len(body) for body in dumps)
    tail = 0
    while tail < shortest and len({body[len(body) - 1 - tail] for body in dumps}) == 1:
        tail += 1
    while tail:
        start = len(bodies[0]) - tail
        before = {
            node.id
            for body in bodies
            for stmt in body[: len(body) - tail]
            for node in ast.walk(stmt)
            if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store)
        }
        if not any(
            reads in _reads(stmt) or before.intersection(_reads(stmt))
            for stmt in bodies[0][start:]
        ):
            break
        tail -= 1
    lead = 0
    while (
        lead < shortest - tail
        and len({body[lead] for body in dumps}) == 1
        and reads not in _reads(bodies[0][lead])
    ):
        lead += 1
    return lead, tail


def _merge_clc_role_block(
    blocks: Sequence[ast.If],
    renames: _Renames,
    role: int,
    order: Sequence[int],
    counts: Sequence[int],
    cluster_m: int,
    merged_tile: str,
    planes: Sequence[int],
    stages: Sequence[_Stage],
) -> ast.If:
    """A CLC role block over every root's units.

    Each root's role walks the work tiles its mailbox receives
    (``while tcgen05_role_local_<role>_valid:``, its first statement the
    tile's ``virtual_pid``); the merged role reads the unit the mailbox
    names and runs the owning root's body (``_unit_decode``). The pipeline
    protocol around the body (the mailbox release before it, the next
    mailbox read after it) is every root's and is emitted once::

        while tcgen05_role_local_0_valid:
            tcgen05_merged_tile = tcgen05_role_local_0_mailbox[0] >> cutlass.Int32(1)
            tcgen05_sched_pipeline.consumer_release(...)
            ...
            if tcgen05_merged_tile < 512:
                virtual_pid = tcgen05_merged_tile
                ...  # root 0's body
            else:
                ...
            tcgen05_role_local_0_mailbox = tcgen05_work_tile_smem.load()
            tcgen05_role_local_0_valid = tcgen05_role_local_0_mailbox[
                3
            ] != cutlass.Int32(0)
    """
    mailbox = f"tcgen05_role_local_{role}_mailbox"
    valid = f"tcgen05_role_local_{role}_valid"
    for root, block in enumerate(blocks):
        _refuse_poisoned_reads(block.test, renames, root)
    if len({ast.dump(_renamed(b.test, renames[r])) for r, b in enumerate(blocks)}) != 1:
        raise _Refused("the roots differ in a role predicate")
    if any(block.orelse for block in blocks):
        raise _Refused("role block with an else branch")
    bodies = [block.body for block in blocks]
    loop_positions: list[int] = []
    for body in bodies:
        loops = [
            i
            for i, stmt in enumerate(body)
            if isinstance(stmt, ast.While) and ast.unparse(stmt.test) == valid
        ]
        if len(loops) != 1:
            raise _Refused("CLC role block without one mailbox work-tile loop")
        loop_positions.append(loops[0])
    merged = _merge_blocks(
        [body[: loop_positions[r]] for r, body in enumerate(bodies)], renames
    )
    inners = []
    for root, body in enumerate(bodies):
        loop_at = loop_positions[root]
        _refuse_poisoned_reads(body[loop_at], renames, root)
        inner = cast("ast.While", body[loop_at]).body
        if not (
            len(inner) > 1
            and isinstance(inner[0], ast.Assign)
            and _assigned_names(inner[0]) == ["virtual_pid"]
            and mailbox in ast.unparse(inner[0].value)
        ):
            raise _Refused("CLC role loop is not a mailbox walk over virtual_pid")
        virtual_pid = cast("ast.Assign", inner[0]).value
        inners.append(
            [
                cast("ast.stmt", _renamed(stmt, renames[root]))
                for stmt in _split_unit_decode(inner[1:], f"{mailbox}[2]", planes[root])
            ]
        )
    lead, tail = _common_ends(inners, "virtual_pid")
    if tail < 2 or _assigned_names(inners[0][-1]) != [valid]:
        raise _Refused("CLC role loop does not end with the next mailbox read")
    loop: list[ast.stmt] = [
        _unit_from(merged_tile, f"{mailbox}[0]", cluster_m, virtual_pid),
        *inners[0][:lead],
        *_unit_decode(
            merged_tile,
            order,
            counts,
            [inner[lead : len(inner) - tail] for inner in inners],
            _tile_roots(stages, renames, counts, planes, virtual_pid),
            renames.fresh,
            _runtime_name(stages),
        ),
        *inners[0][len(inners[0]) - tail :],
    ]
    merged.append(
        ast.While(
            test=cast("ast.While", bodies[0][loop_positions[0]]).test,
            body=loop,
            orelse=[],
        )
    )
    merged.extend(
        _merge_blocks(
            [body[loop_positions[r] + 1 :] for r, body in enumerate(bodies)], renames
        )
    )
    return ast.If(test=blocks[0].test, body=merged, orelse=[])


def _merge_clc_scheduler_block(
    blocks: Sequence[ast.If],
    renames: _Renames,
    counts: Sequence[int],
    cluster_m: int,
    cluster: ast.expr,
) -> list[ast.stmt]:
    """The CLC scheduler warp's block over every root's units: the roots'
    blocks differ only in their scheduler problem, which becomes the merged
    one, ``(units * cluster_m, 1, 1)``; the CLC queries then hand out the
    merged units in launch order (the order ``_unit_decode`` deals)."""
    merged_params = ast.parse(
        f"{_CLC_SCHED_PARAMS} = cutlass.utils.PersistentTileSchedulerParams("
        f"({sum(counts) * cluster_m}, 1, 1), {ast.unparse(cluster)})"
    ).body[0]
    rewritten = []
    for block in blocks:
        block = copy.deepcopy(block)
        block.body = [
            merged_params
            if isinstance(stmt, ast.Assign)
            and _assigned_names(stmt) == [_CLC_SCHED_PARAMS]
            else stmt
            for stmt in block.body
        ]
        rewritten.append([block])
    return _merge_blocks(rewritten, renames)


def merge_stage_sources(
    sources: Sequence[str],
    stage_names: Sequence[str],
    *,
    merged_name: str,
    tile_costs: Sequence[int] | None = None,
    phase_deps: Sequence[tuple[int, int, int]] = (),
) -> tuple[str, list[dict[str, object]]]:
    """One stage module whose kernel ``_helion_<merged_name>`` runs the tiles of
    every given stage (stage ``name``: kernel ``_helion_<name>``, host
    ``<name>``), and its wrapper plans.

    The static schedulers hand out the tiles round-robin over the CTA pairs,
    the stages' tiles in descending order of ``tile_costs`` (the time of one
    tile of each stage; program order without them, and among equal costs):
    longest processing time first, so a CTA pair's last tiles, which the
    last wave may give only to some pairs, are the cheapest.  The CLC
    schedule's hardware scheduler deals the same order greedily.
    """
    stages = [
        _parse_stage(source, f"_helion_{name}", name)
        for source, name in zip(sources, stage_names, strict=True)
    ]
    first = stages[0]

    def used_block_ids(stage: _Stage) -> list[str]:
        referenced = {
            node.id
            for fn in (stage.kernel, stage.host)
            for node in ast.walk(fn)
            if isinstance(node, ast.Name) and node.id in stage.constants
        }
        return sorted(referenced, key=lambda name: int(name.rsplit("_", 1)[1]))

    def stage_bk(stage: _Stage) -> int | None:
        for plan in stage.plans:
            if plan.get("kind") == "tcgen05_ab_tma" and type(plan.get("bk")) is int:
                return cast("int", plan["bk"])
        return None

    # Each root's referenced block sizes map onto the canonical stage's, which
    # they equal under the tied config. A K-parts root inlines literal ``bk``
    # so it may carry only ``(bm, bn)`` while single-K roots carry ``(bm, bn, bk)``.
    base_stage = max(stages, key=lambda stage: len(used_block_ids(stage)))
    base = used_block_ids(base_stage)
    base_vals = [base_stage.constants[n] for n in base]
    base_bk = stage_bk(base_stage)
    maps: list[dict[str, str]] = []
    for stage in stages:
        mine = used_block_ids(stage)
        mine_vals = [stage.constants[n] for n in mine]
        my_bk = stage_bk(stage)
        if base_bk is not None and my_bk is not None and my_bk != base_bk:
            raise _Refused("the roots differ in tile sizes")
        if mine_vals == base_vals:
            maps.append(dict(zip(mine, base, strict=True)))
        elif (
            any(plan.get("k_parts") for plan in stage.plans)
            and len(mine_vals) + 1 == len(base_vals)
            and mine_vals == base_vals[:-1]
            and my_bk == base_vals[-1]
        ):
            maps.append(dict(zip(mine, base[:-1], strict=True)))
        else:
            raise _Refused("the roots differ in tile sizes")
    taken = {
        name
        for stage in stages
        for node in ast.walk(stage.module)
        for name in (
            [node.id]
            if isinstance(node, ast.Name)
            else [node.arg]
            if isinstance(node, ast.arg)
            else [node.name]
            if isinstance(node, ast.FunctionDef)
            else []
        )
    }
    # The hosts are compared under the block-size maps alone, before the
    # merge adds the kernels' per-root names to the maps.
    block_maps = [dict(names) for names in maps]
    renames = _Renames(maps, taken)
    shared_sync_params = {
        str(plan["param"])
        for stage in stages
        for plan in stage.plans
        if plan["kind"] == MERGED_SYNC_PLAN_KIND
    }
    for root, stage in enumerate(stages):
        renames[root].update(
            {
                name: (
                    name
                    if name in shared_sync_params
                    else renames.fresh(f"{name}_r{root}")
                )
                for name in stage.plan_params
            }
        )
        renames.tensor.update(stage.tensor_params, stage.plan_params)
    merged_tile = renames.fresh(_MERGED_TILE)
    bodies = [stage.kernel.body for stage in stages]
    if phase_deps:
        try:
            validate_phase_deps(len(stages), phase_deps)
        except exc.InvalidConfig as error:
            raise _Refused(str(error).removeprefix("tcgen05_merge_roots: ")) from None
        if any(
            plan.get("kind") == _SPLIT_K_PLAN
            for stage in stages
            for plan in stage.plans
        ):
            raise _Refused("inter-phase sync does not support region split-K")
        # Keep strict topological phase order so every producer tile launches
        # ahead of dependent consumer tiles on the co-resident persistent grid.
        order = list(range(len(stages)))
    else:
        costs = list(tile_costs) if tile_costs is not None else [0] * len(stages)
        order = sorted(range(len(stages)), key=lambda root: -costs[root])
    merged_body: list[ast.stmt] = []
    tile_counts: list[int] | None = None
    role_cluster_m = 1
    # A CLC launch's roles read their tiles from mailboxes the scheduler warp
    # fills; the scheduler's problem (and so every root's tile count) is in
    # its block, after the role blocks.
    clc_planes: list[int] = []
    clc = _clc_counts(bodies, [stage.constants for stage in stages], clc_planes)
    if phase_deps and clc is not None:
        raise _Refused("inter-phase sync requires static persistent scheduling")
    # Partition each root's kernel body at its role blocks so roots with
    # different counts of pure setup / TMA-partition statements (e.g. a K-parts
    # root beside a single-K GEMM root) align at every role boundary.
    role_positions = [
        [
            (i, role)
            for i, stmt in enumerate(body)
            if (role := _role_index(stmt)) is not None
        ]
        for body in bodies
    ]
    role_seqs = [[role for _, role in pos] for pos in role_positions]
    if len({tuple(seq) for seq in role_seqs}) != 1:
        raise _Refused("the roots differ in role blocks")
    prev = [0] * len(stages)
    for slot, role in enumerate(role_seqs[0]):
        pending = [
            bodies[r][prev[r] : role_positions[r][slot][0]] for r in range(len(stages))
        ]
        merged_body.extend(_merge_blocks(pending, renames))
        incoming = [dict(maps) for maps in renames]
        poisoned = [set(names) for names in renames.poisoned]
        role_blocks = [
            cast("ast.If", bodies[r][role_positions[r][slot][0]])
            for r in range(len(stages))
        ]
        for r in range(len(stages)):
            prev[r] = role_positions[r][slot][0] + 1
        if clc is not None:
            counts, cluster_m_clc, cluster_clc = clc
            if role == _CLC_SCHEDULER:
                merged_body.extend(
                    _merge_clc_scheduler_block(
                        role_blocks, renames, counts, cluster_m_clc, cluster_clc
                    )
                )
                for root, names in enumerate(renames.poisoned):
                    names.update(poisoned[root])
                _compound_locals(incoming, renames)
                tile_counts = counts
                continue
            block = _merge_clc_role_block(
                role_blocks,
                renames,
                role,
                order,
                counts,
                cluster_m_clc,
                merged_tile,
                clc_planes,
                stages,
            )
        else:
            block, counts, role_cluster_m = _merge_role_block(
                role_blocks,
                renames,
                [stage.constants for stage in stages],
                role,
                order,
                merged_tile,
                stages,
            )
        # A role block runs on its warps only, like the body of an if: its
        # per-root copies stay local to it, and its assignments clear no
        # poison.
        for root, names in enumerate(renames.poisoned):
            names.update(poisoned[root])
        _compound_locals(incoming, renames)
        if tile_counts is not None and counts != tile_counts:
            raise _Refused("the roles disagree on the tiles of a root")
        tile_counts = counts
        merged_body.append(block)
    pending = [bodies[r][prev[r] :] for r in range(len(stages))]
    merged_body.extend(_merge_blocks(pending, renames))
    if tile_counts is None:
        raise _Refused("no role-local persistent scheduler")
    # Signature: the tensors in order of first use, then every root's atoms.
    tensors: list[str] = []
    for stage in stages:
        tensors.extend(name for name in stage.tensor_params if name not in tensors)
    plans: list[dict[str, object]] = []
    for root, stage in enumerate(stages):
        for plan in stage.plans:
            plan = copy.deepcopy(plan)
            if plan["kind"] == MERGED_SYNC_PLAN_KIND:
                if not any(other["kind"] == MERGED_SYNC_PLAN_KIND for other in plans):
                    plans.append(plan)
                continue
            if plan["kind"] == _SPLIT_K_PLAN:
                if any(other["kind"] == _SPLIT_K_PLAN for other in plans):
                    # (the launcher holds one split workspace per launch)
                    raise _Refused("more than one root splits its K")
                plan["param"] = renames[root][str(plan["param"])]
                plans.append(plan)
                continue
            plan["kernel_args"] = [
                renames[root][str(arg)]
                for arg in cast("list[object]", plan["kernel_args"])
            ]
            for key in _PLAN_INDEX_KEYS:
                if key in plan:
                    position = cast("int", plan[key])
                    plan[key] = tensors.index(stage.tensor_params[position])
            for key in _PLAN_INDEX_LIST_KEYS:
                if key in plan:
                    plan[key] = [
                        tensors.index(stage.tensor_params[cast("int", pos)])
                        for pos in cast("list[object]", plan[key])
                    ]
            plans.append(plan)
    plan_params = [arg for plan in plans for arg in _plan_args(plan)]
    kernel_name = f"_helion_{merged_name}"
    kernel = copy.deepcopy(first.kernel)
    kernel.name = kernel_name
    kernel.args.args = [ast.arg(arg=name) for name in (*tensors, *plan_params)]
    kernel.body = merged_body
    for stage in stages[1:]:
        if {k: ast.dump(v) for k, v in stage.kernel_attrs.items()} != {
            k: ast.dump(v) for k, v in first.kernel_attrs.items()
        }:
            raise _Refused("the roots differ in kernel attributes")
    # Host: the first root's prologue, one launch over every root's tiles.
    # Every root's host runs the same statements around its launch (its
    # block sizes named as the first root's).
    host = cast("ast.FunctionDef", _renamed(first.host, block_maps[0]))
    host.name = merged_name
    (launch,) = _launches(host)
    first_host = _host_statements(first, block_maps[0])
    for root, stage in enumerate(stages[1:], start=1):
        keywords = [(kw.arg, ast.dump(kw.value)) for kw in stage.launch.keywords]
        if keywords != [(kw.arg, ast.dump(kw.value)) for kw in first.launch.keywords]:
            raise _Refused("the roots differ in launch options")
        if _host_statements(stage, block_maps[root]) != first_host:
            raise _Refused("the roots differ in a host statement")
    grid = launch.args[1]
    if not (isinstance(grid, ast.Tuple) and grid.elts):
        raise _Refused("stage launch grid is not a tuple")
    if clc is not None:
        # A CLC launch starts one cluster per tile, ``(cluster_m, 1,
        # <clusters>)``, and lets the hardware scheduler re-deal the ones not
        # yet started; the merged launch starts every root's.
        if not (
            len(grid.elts) == 3
            and ast.unparse(grid.elts[0]) == str(clc[1])
            and ast.unparse(grid.elts[1]) == "1"
            and _static_int(grid.elts[2], base_stage.constants) == tile_counts[0]
        ):
            raise _Refused("stage launch grid is not one CLC cluster per tile")
        grid.elts[-1] = ast.Constant(value=sum(tile_counts))
    else:
        # ``min(<clusters of this root>, max(1, _NUM_SM // cluster_m))``
        capped = grid.elts[-1]
        if not (
            isinstance(capped, ast.Call)
            and ast.unparse(capped.func) == "min"
            and len(capped.args) == 2
        ):
            raise _Refused("stage launch grid is not a capped persistent grid")
        capped.args[0] = ast.Constant(value=sum(tile_counts))
    launch.args[0] = ast.Name(id=kernel_name, ctx=ast.Load())
    launch.args[2:] = [ast.Name(id=name, ctx=ast.Load()) for name in tensors]
    # The imports of every stage (each imports what its own code reads), then
    # the first stage's block-size constants, which the tied roots share.
    imports: dict[str, ast.stmt] = {}
    for stage in stages:
        for stmt in stage.module.body:
            if isinstance(stmt, (ast.Import, ast.ImportFrom)):
                imports.setdefault(ast.dump(stmt), stmt)
    sync_const_stmts: list[ast.stmt] = []
    if phase_deps:
        for const_name, const_val in resolved_sync_constants(
            phase_deps, tile_counts, role_cluster_m
        ):
            sync_const_stmts.append(ast.parse(f"{const_name} = {const_val}").body[0])
    base_set = set(base)
    body: list[ast.stmt] = [
        *imports.values(),
        *(
            stmt
            for stmt in base_stage.module.body
            if isinstance(stmt, ast.Assign)
            and isinstance(stmt.targets[0], ast.Name)
            and stmt.targets[0].id in base_set
        ),
        *sync_const_stmts,
    ]
    body.append(kernel)
    body.extend(
        ast.parse(f"{kernel_name}.{attr} = {ast.unparse(value)}").body[0]
        for attr, value in (
            ("_helion_cute_wrapper_plans", ast.parse(repr(plans), mode="eval").body),
            *first.kernel_attrs.items(),
        )
    )
    body.append(host)
    module = ast.fix_missing_locations(ast.Module(body=body, type_ignores=[]))
    return ast.unparse(module), plans


def merge_stage_launches(
    module: ast.Module,
    func: HostFunction,
    *,
    splits: Sequence[int] | None = None,
    phase_deps: Sequence[tuple[int, int, int]] = (),
) -> tuple[ast.Module, list[dict[str, object]]]:
    """Replace the per-root stage launches of ``generate_ordered_phases``'s
    ``module`` with one merged launch; returns the module and the merged
    kernel's wrapper plans.  Raises ``InvalidConfig`` when the per-root
    kernels cannot share one launch."""
    loads: dict[str, str] = {}
    for stmt in module.body:
        if (
            isinstance(stmt, ast.Assign)
            and isinstance(stmt.targets[0], ast.Name)
            and _STAGE_MODULE.match(stmt.targets[0].id)
            and isinstance(stmt.value, ast.Call)
            and ast.unparse(stmt.value.func) == "PyCodeCache.load"
        ):
            source = stmt.value.args[0]
            assert isinstance(source, ast.Constant) and isinstance(source.value, str)
            loads[stmt.targets[0].id] = source.value
    host = next(
        stmt
        for stmt in module.body
        if isinstance(stmt, ast.FunctionDef) and stmt.name == func.name
    )
    calls = [
        stmt
        for stmt in host.body
        if isinstance(stmt, ast.Expr)
        and isinstance(stmt.value, ast.Call)
        and isinstance(stmt.value.func, ast.Attribute)
        and isinstance(stmt.value.func.value, ast.Name)
        and stmt.value.func.value.id in loads
    ]
    if len(calls) < 2 or len(calls) != len(loads):
        raise exc.InvalidConfig(
            "tcgen05_merge_roots: the kernel does not launch one stage per root"
        )
    stage_calls = [cast("ast.Call", stmt.value) for stmt in calls]
    stage_names = [cast("ast.Attribute", call.func).attr for call in stage_calls]
    modules = [
        cast("ast.Name", cast("ast.Attribute", call.func).value).id
        for call in stage_calls
    ]
    merged_name = f"{func.name}__merged"
    # A unit's time grows with its root's K, split over the root's
    # ``tcgen05_region_split_k`` units: every root runs the same tile.  The
    # longest units go first; where a split root's per-unit K still exceeds
    # the short-K roots', its units deal ahead of them and their tiles
    # overlap its partial exchange.
    state = CompileEnvironment.current().config_spec._cute_tcgen05_config
    shapes = state.materialized_matmul_shapes
    k_totals = state.materialized_matmul_k_totals
    if splits is None or len(splits) != len(shapes):
        splits = [1] * len(shapes)
    try:
        source, plans = merge_stage_sources(
            [loads[name] for name in modules],
            stage_names,
            merged_name=merged_name,
            tile_costs=[
                -(-(k_totals[i] if i < len(k_totals) else k) // split)
                for i, ((_m, _n, k), split) in enumerate(
                    zip(shapes, splits, strict=True)
                )
            ]
            if len(shapes) == len(modules)
            else None,
            phase_deps=phase_deps,
        )
    except _Refused as error:
        raise exc.InvalidConfig(f"tcgen05_merge_roots: {error}") from None
    used = {node.id for node in ast.walk(module) if isinstance(node, ast.Name)}
    module_name = "_helion_cute_merged_module"
    while module_name in used:
        module_name += "_"
    kernel = f"{module_name}._helion_{merged_name}"
    # The first stage call becomes the merged call (every stage host takes
    # the same arguments); the others go.
    merged_call = calls[0]
    cast("ast.Attribute", stage_calls[0].func).value = ast.Name(
        id=module_name, ctx=ast.Load()
    )
    cast("ast.Attribute", stage_calls[0].func).attr = merged_name
    host.body = [stmt for stmt in host.body if stmt is merged_call or stmt not in calls]
    digest = hashlib.sha256(source.encode()).hexdigest()
    replacement = ast.parse(
        f"{module_name} = PyCodeCache.load({source!r})\n"
        f"{kernel}._helion_cute_source_hash = {digest!r}\n"
        f"{func.name}._helion_cute_kernels = ({kernel},)\n"
    ).body
    body: list[ast.stmt] = []
    for stmt in module.body:
        target = stmt.targets[0] if isinstance(stmt, ast.Assign) else None
        if isinstance(target, ast.Name) and target.id in loads:
            if target.id == modules[0]:
                body.extend(replacement[:2])
            continue
        if (
            isinstance(target, ast.Attribute)
            and isinstance(target.value, ast.Attribute)
            and isinstance(target.value.value, ast.Name)
            and target.value.value.id in loads
        ):
            continue
        if (
            isinstance(target, ast.Attribute)
            and isinstance(target.value, ast.Name)
            and target.value.id == func.name
            and target.attr == "_helion_cute_kernels"
        ):
            body.append(replacement[2])
            continue
        body.append(stmt)
    module.body = body
    drop_launch_count(module, func.name)
    return ast.fix_missing_locations(module), plans
