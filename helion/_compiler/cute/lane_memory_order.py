"""What generated lane statements read from and store to memory.

``hoist_warp_reduce`` and ``fold_lane_reductions`` move the statements that
store lane values behind a loop's reductions into a loop of their own, which
runs after statements that ran before it and re-runs the lane values the
stores read.  Behind that loop the reductions no longer stand between a
thread's other accesses and the stores where the lane-reduce collapse moves
them behind the lane loop, and on several warps a reduction is the barrier
that every thread's earlier accesses passed before a thread stored.  Under
``static_shapes`` nothing orders two arguments that may share storage: the
barrier walk (``loop_dependency_checker.mark_intra_loop_raw_barriers``) and
the thread barriers (``lane_loops.barriers.add_thread_barriers``), which
run ahead of these passes while the nest is lowered, pair the accesses of
one tensor name (they read the subscripts of one argument).

So a transformation that changes the order of accesses between threads
asks one question of ``MemoryFacts``, and where the answer is no it leaves
the code as it was (``MemoryFacts.proven_apart``): is every tensor that
the kernel may store through proven disjoint from every other tensor the
device function can reach?  The tensors it may store through are a fact
of the kernel's device IR (``written``: the tensor arguments that a store
or an atomic of the kernel may reach, ``pdl_defer_wait.
written_tensor_arguments``), and the other tensors are all the device
function's tensor arguments, whatever the kernel does with one (loads it,
names its shape, hands it on): a tensor the kernel captures and a view it
makes in its host part are arguments too.  The question is of every
stored tensor of the kernel and not only of the ones the transformation
moves a store of: it moves loads as well (the loop of its own runs a
lane's loads again behind the reductions, and the folds run every lane's
loads ahead of them), and a moved load must not meet a store that another
statement makes through another name of the loaded tensor, any more than
a moved store may meet another statement's load.  With every stored
tensor proven apart from all the others, no store can be seen through
another name; two tensors that nothing stores through may share memory,
since two loads do not tell their order.  The answer does not rest on the
generated statements, so no spelling of a load or a store and no place of
one escapes it.  It is no where the kernel reaches memory that is no
argument's (``written`` is None: a stack tensor's members, through
addresses read on the device; a tensor the device function takes under a
name that is no tensor argument, as a host wrapper plan's parameters and
the tensor descriptors are, ``pdl_defer_wait.tensors_are_arguments``; a
kernel whose statements hold a kind of statement the emitters do not
write into a lane loop, or may change what a tensor argument's name, a
module's or a helper's stands for, ``MemoryFacts.of``), and for a moved
store whose address names no tensor argument.  The trailing
loops (``hoist_warp_reduce``, ``fold_lane_reductions``), the realigned
packets and the unswitched lane loops (``affine_vector_io``) and the
shared register cache of jammed grid lanes (``jam_grid_lanes``) ask it, of
the facts one function reads off the device function when a pass asks
(``device_memory_facts``).  A pass that runs a barrier once for all lanes of
a packet (``split_lanes_at_barriers``) asks more: that no stored tensor
overlaps itself, either (``MemoryFacts.elements_proven_apart``).

Proven means proven for the calls that the code being generated serves.
Two tensors a caller hands the kernel are proven disjoint by the storage
spans in the binding's key, which dispatch holds every call of the bound
kernel to.  Code for other callers is generated from the same binding:
the ahead-of-time cache's standalone module without a structural policy
asks no call which of its tensors share memory, and a graph that Inductor
compiles runs the code on its own buffers.  There the key proves nothing,
and only what holds at any call counts: a tensor the kernel allocates is
apart from every other (``pairs_proven_for_the_calls``).  The calls are
those of the kernel whose code this is: a stage that is bound as a kernel
of its own and rendered inside that kernel's render (a root of the
companion pipeline) serves that kernel's calls, and is asked what that
kernel's environment says of them (``environments_of_the_code``).

The device function is one launch.  A kernel compiled as several launches
(top-level loops with ``hl.barrier()`` between them at ``pid_type="flat"``,
a fissioned root) has a device function a launch, and the rule holds a
launch's stores against that launch's tensors: a tensor that only another
launch reaches is not accessed while this one runs.  The launches
themselves run in order, on the stream or behind the dependency wait of
``cute_pdl``, and where that wait is deferred or a captured launch is
detached (``pdl_defer_wait``) the launcher has compared the storages of
the tensors that the two launches were given.

One tensor used in place, through one name, is not a pair.  What the rule
leaves to the caller there is the reads of the statements it re-runs or
moves (``MemoryFacts.reads_a_stored_tensor``): a lane's load through the
stored argument that the loop of its own would run again after the lanes
before it stored.  (The statements that the lane-reduce collapse takes
behind a lane loop are held to more: they read no memory,
``hoist_warp_reduce._is_register_work``.)  The other accesses of that name
were ordered before
these passes ran: where threads could race on two of them, the barrier
walk and the thread barriers put a ``cute.arch.sync_threads()`` between
the two, and they count no reduction as a barrier
(``lane_loops.barriers.is_barrier``), so that order does not rest on the
reductions these passes move.  The passes leave those barriers where they
stand among the accesses.  A V-loop that needs a loop of its own behind
its reductions stays as it is around a barrier (it is no register work).
Any other V-loop whose reductions are hoisted keeps a barrier that its
lanes' accesses need at its place, and where only what follows the loop
needs one, gets one behind the loop
(``hoist_warp_reduce._barriers_of_the_lanes``).  A barrier behind a store
of a folded lane body, which would run ahead of the store, rejects the
config.  A packet store stands behind the loop that collects its lanes in
a trace-time list (``stores_by_lane_list``): the moved statements are then
the appends, and the stores asked about are the ones that take the lists.

A read is a ``.load()`` / ``cute.arch.load(...)`` call, a realigned packet
load (``affine_vector_io``) or a subscript, but for the subscripts proven to
read registers or metadata:

- a name that only ever holds registers (``register_names``): a register
  cache, a loaded packet, a trace-time list every element of which is one of
  those or a scalar converted to its carrier (the lanes of a packet store),
  or an element of such a list;
- ``x.shape[k]``, ``x.layout.shape[k]`` and ``x.layout.stride[k]``;
- the components of ``cute.arch.thread_idx()``, ``block_idx()``,
  ``block_dim()`` and ``grid_dim()``.

A subscript of a tensor argument reads that tensor, and one of a pointer
(``x.iterator[k]``, CuTe's ``(pointer + k).load()``) the tensors its address
names.
"""

from __future__ import annotations

import ast
import dataclasses
import re
from typing import TYPE_CHECKING

import torch

from ._ast_pass_utils import _is_proven_relocatable_call
from ._ast_pass_utils import call_path_str
from ._ast_pass_utils import loop_target_names
from ._ast_pass_utils import names_written
from .lane_statements import emitted_forms_only
from .packet_access import is_store_call
from .packet_access import match_packet_access
from .packet_access import store_pointer

if TYPE_CHECKING:
    from collections.abc import Collection
    from collections.abc import Iterable
    from collections.abc import Mapping
    from collections.abc import Sequence

    from ...autotuner.config_spec import ConfigSpec
    from ..compile_environment import CompileEnvironment
    from ..device_function import DeviceFunction
    from ..device_ir import GraphInfo

_PACKET_LOAD = "cute.arch.load"
# The generated code's name of ``realigned_packet_load``
# (``cute_realign_packet_loads``).
REALIGNED_PACKET_LOAD = "_cute_realigned_packet_load"
_REGISTER_CACHE = "cute.make_rmem_tensor"
_METADATA_ATTRIBUTES = frozenset({"shape", "stride"})
# The scalar dtype constructors (``cutlass.Float32``, ``cutlass.Uint16``,
# ``cutlass.BFloat16``, ``cutlass.Float8E4M3FN``, ``cutlass.Boolean``).
_SCALAR_DTYPE = re.compile(r"cutlass\.(?:(?:B?Float|Int|Uint)\d+\w*|Boolean)")
# The device's indices, whose components are read with a subscript.
INDEX_CALLS = frozenset(
    {
        "cute.arch.thread_idx",
        "cute.arch.block_idx",
        "cute.arch.block_dim",
        "cute.arch.grid_dim",
    }
)


def register_names(
    statements: Collection[ast.stmt], tensors: Collection[str] = ()
) -> frozenset[str]:
    """Names that only ever hold registers in ``statements`` (a kernel's):
    bound, at every binding, to a register cache, a loaded packet, an
    element of a list of those, or to an empty list that only such values
    and converted scalars are appended to; and never written by index nor
    (a list) used other than as the receiver of ``append``, the base of a
    subscript or the lanes of a packet store.  None of ``tensors``, the
    kernel's tensor arguments, is one, whatever the statements bind it
    to.  The bindings are read off assignments and ``for`` targets, which
    is every binding of statements that hold only what the emitters write
    (``lane_statements.emitted_forms_only``), and a register's producer
    is told by its call's path and, for a packet, by its vector type: the
    load of one has it, by ``cute.arch.load`` or by a helper with a cache hint
    or a mask, and the scalar load with a cache hint, which has the path of
    ``cute.arch.load`` too, binds a value
    (``packet_access.match_packet_access``).
    The path is that producer's where the statements leave the path's
    names alone (``_respelled``): other statements have no such names."""
    if not emitted_forms_only(statements) or _respelled(statements, {}):
        return frozenset()
    return _register_names(statements, tensors)


def _register_names(
    statements: Collection[ast.stmt], tensors: Collection[str]
) -> frozenset[str]:
    """``register_names`` of statements that hold only what the emitters
    write."""
    bindings: dict[str, list[ast.expr | None]] = {}
    appends: dict[str, list[ast.expr | None]] = {}
    for stmt in statements:
        for name in loop_target_names(stmt):
            bindings.setdefault(name.id, []).append(None)
        for node in ast.walk(stmt):
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if isinstance(target, ast.Name):
                        bindings.setdefault(target.id, []).append(node.value)
                    else:
                        for name in names_written(target):
                            bindings.setdefault(name, []).append(None)
            elif (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name)
            ):
                # ``name.append(value)`` fills a list; any other method call
                # on a name may hand it anything.
                appended = (
                    node.args[0]
                    if node.func.attr == "append"
                    and len(node.args) == 1
                    and not node.keywords
                    else None
                )
                appends.setdefault(node.func.value.id, []).append(appended)

    # A list is known by its uses: filled by ``name.append``, read by
    # subscript, or handed whole to a packet store as its lanes.  Any other
    # appearance (inside another container, as an argument, under another
    # name) may fill or alias it in ways this scan does not follow.
    escaped: set[str] = set()

    def scan(node: ast.AST, plain: bool = False) -> None:
        """Collect the names that appear other than in a plain use (by
        position: one node object may sit at several places of the tree)."""
        if isinstance(node, ast.Name):
            if isinstance(node.ctx, ast.Load) and not plain:
                escaped.add(node.id)
            return
        if isinstance(node, ast.Subscript):
            scan(node.value, plain=True)
            scan(node.slice)
            return
        if isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Attribute) and func.attr == "append":
                scan(func.value, plain=True)
            elif (
                isinstance(func, ast.Name)
                and func.id.startswith("_cute_store_")
                and func.id.endswith("_vec")
                and len(node.args) == 2
                and not node.keywords
            ):
                scan(node.args[0])
                scan(node.args[1], plain=True)
                return
            else:
                scan(func)
            for argument in (*node.args, *node.keywords):
                scan(argument)
            return
        for child in ast.iter_child_nodes(node):
            scan(child)

    for stmt in statements:
        scan(stmt)

    def is_register(value: ast.expr | None, known: frozenset[str]) -> bool:
        if isinstance(value, ast.Name):
            return value.id in known
        if isinstance(value, ast.Call):
            # The packet, loaded with a cache hint or under a mask too.  A scalar
            # load with a cache hint has the plain packet's path (``packet_access``:
            # ``arch_load``) and binds a value.
            access = match_packet_access(value)
            if access is not None:
                return access.is_vector
            return ast.unparse(value.func) == _REGISTER_CACHE
        return (
            isinstance(value, ast.Subscript)
            and isinstance(value.value, ast.Name)
            and value.value.id in known
        )

    def is_lane(value: ast.expr | None, known: frozenset[str]) -> bool:
        """A value a packet store collects: a register, or a scalar
        converted to its carrier (``cutlass.BFloat16(v).bitcast(
        cutlass.Uint16)``, ``cutlass.Uint32(v)``)."""
        if is_register(value, known):
            return True
        if isinstance(value, ast.Call) and isinstance(value.func, ast.Attribute):
            if value.func.attr == "bitcast":
                value = value.func.value
            return (
                isinstance(value, ast.Call)
                and _SCALAR_DTYPE.fullmatch(ast.unparse(value.func)) is not None
            )
        return False

    # A list bound to a second name (``alias = views``, ``views = alias =
    # []``) can be filled through that name, and a
    # name written by index holds whatever was written (a register cache
    # filled by one statement and read by another is no fixed register).
    aliased = {
        value.id
        for values in bindings.values()
        for value in values
        if isinstance(value, ast.Name)
    }
    aliased |= {
        name
        for stmt in statements
        for node in ast.walk(stmt)
        if isinstance(node, ast.Assign) and len(node.targets) > 1
        for target in node.targets
        for name in names_written(target)
    }
    indexed = {
        node.value.id
        for stmt in statements
        for node in ast.walk(stmt)
        if isinstance(node, ast.Subscript)
        and isinstance(node.ctx, ast.Store)
        and isinstance(node.value, ast.Name)
    }

    def holds_registers(name: str, known: frozenset[str]) -> bool:
        if name in indexed:
            return False
        values = bindings[name]
        if all(isinstance(value, ast.List) and not value.elts for value in values):
            return (
                name not in aliased
                and name not in escaped
                and all(is_lane(value, known) for value in appends.get(name, []))
            )
        return name not in appends and all(
            not isinstance(value, ast.List) and is_register(value, known)
            for value in values
        )

    # The largest set that is consistent with itself: start from every bound
    # name and drop those some binding or append disqualifies.  A tensor
    # argument is none of them: it holds its tensor at entry, which no
    # binding shows (``p = x; x = p`` would vouch for each other).
    known = frozenset(bindings) - frozenset(tensors)
    while True:
        kept = frozenset(name for name in known if holds_registers(name, known))
        if kept == known:
            return known
        known = kept


# The modules of the generated code whose calls are told by their paths
# (``cute.arch.load``, ``cutlass.Float32``, ``operator.getitem``,
# ``ir.VectorType.get``, ``math.sqrt``).
_SPELLED_MODULES = frozenset({"cute", "cutlass", "ir", "math", "operator"})


def _respelled(statements: Iterable[ast.AST], renames: Mapping[str, str]) -> bool:
    """Whether a statement of ``statements`` (a kernel's, of the emitters'
    forms) may change what a spelling stands for without binding a tensor
    argument's name.  The facts are read by spelling: ``x.iterator + k`` is
    an address in the tensor argument ``x``, ``cute.make_rmem_tensor(...)``
    makes a register, ``_cute_store_u16_vec(...)`` is a packet store.
    Statements leave the spellings alone where they

    - bind none of ``_SPELLED_MODULES`` and no name that a statement calls
      (``cute = shadow``, ``_cute_store_u16_vec = other``): a called name
      is then the generated module's, as its text says, and no local.
      Names compare as ``renames`` (a name -> the name the final rename
      gives it) spells them;
    - store to names and to elements of names and nothing else (``c[k] =
      v``, ``out[i, j] = v``): no attribute is stored to, of a tensor
      (``x._iterator = out.iterator``, the field behind ``x.iterator``), of
      a module or of any other object, which may be either under another
      name, and no element behind an attribute
      (``x.__dict__["_iterator"] = ...``).  A tensor-core kernel's
      scheduler state is stored that way; such a kernel has no facts;
    - do not name ``__dict__``, the mapping behind an object's attributes,
      through which an attribute is stored to as an element of a name
      (``d = x.__dict__; d["_iterator"] = ...``).

    What a call does to an object it is handed is not read, here or by any
    pass: a call is taken by its path (``setattr(x, "_iterator", ...)`` is
    a call of no known effect)."""
    bound: set[str] = set()
    called: set[str] = set()
    for stmt in statements:
        bound |= names_written(stmt)
        for node in ast.walk(stmt):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                called.add(node.func.id)
            elif isinstance(node, ast.Attribute):
                if node.attr == "__dict__" or isinstance(node.ctx, ast.Store):
                    return True
            elif isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Store):
                base = node.value
                while isinstance(base, ast.Subscript):
                    base = base.value
                if not isinstance(base, ast.Name):
                    return True
    spelled = {renames.get(name, name) for name in _SPELLED_MODULES | called}
    return any(renames.get(name, name) in spelled for name in bound)


def stores_by_lane_list(statements: Iterable[ast.AST]) -> dict[str, list[ast.Call]]:
    """The generated stores of ``statements`` (a kernel's) by the names
    their values read: for a trace-time list that collects the lanes of a
    packet, the packet store that takes it whole
    (``_cute_store_u16_vec(pointer, lanes)``, behind the loop whose
    statements append the lanes) and any store of one of its elements."""
    found: dict[str, list[ast.Call]] = {}
    for stmt in statements:
        for node in ast.walk(stmt):
            if not (isinstance(node, ast.Call) and is_store_call(node)):
                continue
            pointer = store_pointer(node)
            values = {
                name.id
                for argument in (*node.args, *node.keywords)
                if argument is not pointer
                for name in ast.walk(argument)
                if isinstance(name, ast.Name)
            }
            for name in sorted(values):
                found.setdefault(name, []).append(node)
    return found


def environments_of_the_code(
    env: CompileEnvironment,
) -> tuple[CompileEnvironment, ...]:
    """``env``, the current environment, and the environments that were
    left for it (``CompileEnvironment.owners``): the code being generated
    serves the calls of each.

    A root of the companion pipeline is bound as a kernel of its own, with
    the kernel's arguments, and rendered in its own environment while the
    kernel's render waits (``companion_codegen.
    generate_companion_pipeline``), and so are the stages of a split-K and
    a ragged-K GEMM.  No call is dispatched to such a binding: what is
    said of the calls that its code serves is said on the kernel's
    environment (an Inductor graph's buffers, a module that asks no call
    for its storage facts) and on the kernel's config spec (an unversioned
    bundle that holds the binding), which the stage's own do not repeat."""
    from ..compile_environment import CompileEnvironment

    return (env, *CompileEnvironment.owners())


def unversioned_aot_holds_the_code(env: CompileEnvironment) -> bool:
    """Whether the code being generated is that of a binding whose code an
    unversioned AOT bundle may hold (``ConfigSpec.unversioned_aot_code``):
    ``env``'s binding, or a kernel whose stage that binding is
    (``environments_of_the_code``).  A rule that keeps such a kernel's code
    as it was (no packet that rests on a caller's base residue, no helper
    import beyond the export's set) asks this of a stage too: the stage's
    code is part of the kernel's.

    A stage's own config spec need not say it.  A companion root is bound
    with the kernel's settings and has the flag where the kernel's cache
    gave it at the bind (``unversioned_aot_bundle``), but not where a
    cache took the kernel's binding afterwards
    (``AOTAutotuneCache._hold_to_exported_code`` sets
    ``unversioned_aot_owner`` on that binding alone); the stages of a
    split-K and a ragged-K GEMM do not have it.  The bundle's own export
    joins no companion roots (``validate_aot_bundle_config`` refuses the
    companion pipeline): what this decides for them is the code of such a
    held binding rendered in process."""
    return unversioned_aot_holds_the_code_of(env.config_spec)


def unversioned_aot_holds_the_code_of(config_spec: ConfigSpec) -> bool:
    """``unversioned_aot_holds_the_code`` for a plan that is asked with the
    current binding's config spec and no environment (the emitter, the
    seeds and the config normalization ask alike)."""
    from ..compile_environment import CompileEnvironment

    return config_spec.unversioned_aot_code or any(
        owner.config_spec.unversioned_aot_code for owner in CompileEnvironment.owners()
    )


def calls_are_held_to_the_storage_facts(env: CompileEnvironment) -> bool:
    """Whether what the bind proves of the caller's tensors, that two share no element,
    holds for every call that the code being generated serves
    (``pairs_proven_for_the_calls`` names those of which it says nothing)."""
    return all(
        owner.storage_facts_enforced
        and not owner.config_spec.unversioned_aot_code
        and not owner.inputs_are_graph_buffers
        and (owner is env or _keys_the_storage_facts_of(owner, env))
        for owner in environments_of_the_code(env)
    )


def stores_keep_apart_in_every_call(
    env: CompileEnvironment, stored: Collection[torch.Tensor]
) -> bool:
    """Whether the stores into the tensors ``stored`` may change their order, for what
    the bind proves of these tensors.

    A bundle or a graph may run the code as ``f(x, out, out)``.  There several outputs
    count only if the kernel has allocated all of them.  (For one output such code takes
    the bind's proof, as it always did: KNOWN_GAPS.md,
    ``aot-export-serves-other-input-classes``.)"""
    return (
        len(stored) < 2
        or calls_are_held_to_the_storage_facts(env)
        or all(map(env.tensor_storage_is_compiler_allocated, stored))
    )


def _keys_the_storage_facts_of(
    owner: CompileEnvironment, env: CompileEnvironment
) -> bool:
    """Whether the dispatch of ``owner``'s binding holds its calls to the
    storage facts that ``env``'s binding recorded: both key the storage
    spans of the same arguments (``register_tensor_alias_specializations``)
    and recorded the same facts of them.  A stage that is bound with other
    tensors than its owner's arguments (a GEMM's stand-ins), or whose owner
    does not key their storages, has a key of its own that no call is held
    to."""
    from ..runtime_tensor_guards import _TENSOR_DISJOINT_MATRIX_SPECIALIZATION_KEY

    key = _TENSOR_DISJOINT_MATRIX_SPECIALIZATION_KEY
    mine = env.runtime_input_specializations.get(key)
    theirs = owner.runtime_input_specializations.get(key)
    return (
        mine is not None
        and theirs is not None
        and mine.classifier_identity == theirs.classifier_identity
        and key in env.bound_runtime_input_specialization_results
        and owner.runtime_input_specialization_matches_bound(
            key, env.bound_runtime_input_specialization_results[key]
        )
    )


def pairs_proven_for_the_calls(
    env: CompileEnvironment,
    tensors: Mapping[str, torch.Tensor],
    disjoint: Collection[frozenset[str]],
) -> Collection[frozenset[str]]:
    """The pairs of ``disjoint`` (the bind's proof of ``tensors``, a device
    function's tensor arguments by name:
    ``DeviceFunction.proven_disjoint_tensor_pairs``) that are proven for
    every call the code being generated serves.

    The bind proves two tensors of the caller apart by the storage spans
    in its key.  That holds for the bound kernel's own launches, which
    dispatch holds to the key, and for a module that checks the same facts
    at every call.  It says nothing of the calls of

    - a module that asks no call which of its tensors share memory
      (``CompileEnvironment.storage_facts_enforced``: the ahead-of-time
      cache's standalone module without a structural policy, whose static
      variants select by a key in which two views of one memory are two
      tensors);
    - a binding whose code such a module may hold
      (``ConfigSpec.unversioned_aot_code``): the cache times, and runs in
      process, the code that it exports, so the binding generates one code
      for all three;
    - a graph that runs the code on its own buffers
      (``CompileEnvironment.inputs_are_graph_buffers``): Inductor binds the
      kernel to example tensors, an allocation each.  A copy that the
      graph makes of an input for the call has memory of its own
      (``graph_gives_own_memory``), but the caches of tuned configs do not
      key by the copies, and a rule that leaves or refuses a config may
      not differ by them: a graph's code is the same with and without.

    There a pair counts only if it is proven without the key: one of the
    two is an allocation of the kernel's, which no call can hand it under
    another name (``tensors_have_proven_disjoint_storage`` with
    ``view_ops.no_call_is_asked``, as the storage proofs of ``cute_mma``
    and ``view_ops`` ask it).

    ``env`` is the current environment.  The three are asked of it and of
    every environment whose code this is a stage of
    (``environments_of_the_code``), and the key that holds a stage's calls
    is its owner's: the bind's proof counts in a stage only where that
    key holds the same storage facts (``_keys_the_storage_facts_of``)."""
    from ..runtime_tensor_guards import tensors_have_proven_disjoint_storage
    from .view_ops import no_call_is_asked

    if calls_are_held_to_the_storage_facts(env):
        return disjoint
    return [
        pair
        for pair in disjoint
        if len(pair) == 2
        and pair <= tensors.keys()
        and tensors_have_proven_disjoint_storage(
            env,
            *(tensors[name] for name in sorted(pair)),
            runtime_proof=no_call_is_asked,
        )
    ]


def device_memory_facts(
    fn: DeviceFunction,
    disjoint: Collection[frozenset[str]],
    statements: Collection[ast.stmt],
) -> MemoryFacts:
    """The facts of ``fn``'s device function, for every transformation that
    asks ``MemoryFacts.proven_apart``, read when it asks: all its tensor
    arguments (a lowering may have added one, which then has no proven
    pair), the pairs of ``disjoint``
    (``DeviceFunction.proven_disjoint_tensor_pairs``) that are proven for
    the calls of the code being generated
    (``pairs_proven_for_the_calls``), the registers of ``statements`` (the
    kernel's body) and the tensor arguments its device IR may store
    through.  Those are not known (None) where the device function takes a
    tensor under a name that is no tensor argument, which the proof would
    not be about (``pdl_defer_wait.tensors_are_arguments``), or where
    ``statements`` do not say which tensor a name is (``MemoryFacts.of``,
    which reads them with the names the final rename folds together,
    ``DeviceFunction.variable_renames``).  Of these tensors it says which
    overlap themselves in no call.  What the bind saw of an argument's strides
    (``CompileEnvironment.rows_lie_apart``) counts for the calls that come
    through its key, and not for an exported module or a graph, which have
    none: there the strides have to be known.  Both say it of the trace's tensor,
    so it counts only where every launch has that one
    (``promote_output_axis.traced_tensor_test``): for an argument, or a tensor
    that the wrapper makes by what the key holds.  In ``x.unfold(1, 128, step)``
    the trace has the literal 128 for the ``step``, the key does not hold it, and
    the windows of a later call with 127 overlap.  A helper of the host code may
    do the same, and a module may replace its tensor between two calls.  It says
    so of none in a stage, which its kernel launches, nor in code that an
    unversioned AOT bundle may hold."""
    from ..compile_environment import CompileEnvironment
    from ..device_function import TensorArg
    from .pdl_defer_wait import tensors_are_arguments
    from .pdl_defer_wait import written_tensor_arguments
    from .promote_output_axis import traced_tensor_test

    codegen = fn.codegen
    tensors = {
        arg.name: arg.fake_value for arg in fn.arguments if isinstance(arg, TensorArg)
    }
    env = CompileEnvironment.current()
    facts = MemoryFacts.of(
        statements,
        frozenset(tensors),
        pairs_proven_for_the_calls(env, tensors, disjoint),
        written_tensor_arguments(fn, codegen.codegen_graphs)
        if tensors_are_arguments(codegen)
        else None,
        fn.variable_renames(),
    )
    if not facts.written or environments_of_the_code(env) != (env,):
        return facts
    is_traced = traced_tensor_test()
    lie_apart = (
        env.rows_lie_apart
        if env.per_call_facts_enforced
        else env.layout_is_non_overlapping
    )
    return dataclasses.replace(
        facts,
        rows_apart=frozenset(
            name
            for name in tensors.keys() & facts.written
            if is_traced(tensors[name]) and lie_apart(tensors[name])
        ),
    )


def device_ir_stores_stand_alone(graphs: Sequence[GraphInfo]) -> bool:
    """For an emitter that would give a loop the packets' order of accesses
    (every load of a chunk ahead of its stores, a packet store behind its
    lanes) and decides before the kernel's statements are written and
    before the device function has every argument: whether no access of
    ``graphs`` (the kernel's device IR) can tell that order from the
    program's.

    Each host tensor that a store or an atomic of the kernel may reach is
    proven disjoint, for the calls of the code being generated
    (``pairs_proven_for_the_calls``), from every other host tensor that the
    kernel names, whatever it does with it, as ``MemoryFacts.proven_apart``
    asks of every tensor argument of the finished kernel: loads it, stores
    through it, names its shape, or takes it as a subscript's coordinate (a
    rank-zero tensor, which the lanes load in a statement that no
    ``hl.load`` of the device IR names: ``implicit_index_reads``).  The
    pairs are the bind's, by the rule the device function's are
    (``tensor_pairs_with_proven_disjoint_storage``).  And each stored
    tensor is reached at one address: every load and store of it in the
    kernel has the same subscript, no atomic reaches it and no subscript
    takes it as a coordinate.  One tensor used in place
    at one subscript is the lane's own element.  A second subscript of a
    stored tensor (two planes of one output, a load of another row) is an
    access that a packet store may not flush behind and that keeps a
    rolled loop's stores from returning to their lanes
    (``memory_ops.demote_reordered_tile_vec_stores``).  No where an access
    names no host tensor (a stack tensor's members) or inline assembly
    outside the scalar envelope could hide a store."""
    from ...language import _tracing_ops
    from ...language import memory_ops
    from ..compile_environment import CompileEnvironment
    from ..device_ir import find_calls
    from ..host_function import HostFunction
    from ..loop_dependency_checker import implicit_index_reads
    from ..runtime_tensor_guards import tensor_pairs_with_proven_disjoint_storage
    from .pdl_defer_wait import _graphs_read
    from .register_loads import _host_memory_effects
    from .register_loads import has_opaque_inline_asm

    reachable = _graphs_read(graphs)
    if has_opaque_inline_asm(reachable):
        return False
    host = HostFunction.current()
    names: dict[int, str] = {}
    tensors: dict[str, torch.Tensor] = {}
    subscripts: dict[str, list[object]] = {}
    written: set[str] = set()

    def named(tensor: torch.Tensor) -> str:
        name = names.setdefault(id(tensor), str(len(names)))
        tensors[name] = tensor
        return name

    def reached(tensor: torch.Tensor, subscript: object) -> str:
        name = named(tensor)
        subscripts.setdefault(name, []).append(subscript)
        return name

    for info in reachable:
        for node in find_calls(info.graph, (_tracing_ops._host_tensor,)):
            value = node.meta.get("val")
            if isinstance(value, torch.Tensor):
                named(value)
    for effect, tensor in _host_memory_effects(reachable, loads=True):
        if tensor is None:
            return False
        plain = effect.target in (memory_ops.load, memory_ops.store)
        subscript = effect.args[1] if plain and len(effect.args) > 1 else None
        name = reached(
            tensor, tuple(subscript) if isinstance(subscript, (list, tuple)) else None
        )
        if effect.target is not memory_ops.load:
            written.add(name)
        for coordinate in implicit_index_reads(effect, host):
            # (no subscript of its own: a stored tensor that is also read
            # as a coordinate is not reached at one)
            reached(coordinate, None)
    if any(
        subscript is None or subscript != subscripts[name][0]
        for name in written
        for subscript in subscripts[name]
    ):
        return False
    env = CompileEnvironment.current()
    return MemoryFacts(
        frozenset(tensors),
        pairs_proven_for_the_calls(
            env, tensors, tensor_pairs_with_proven_disjoint_storage(env, tensors)
        ),
        written=frozenset(written),
    ).proven_apart()


@dataclasses.dataclass(frozen=True)
class MemoryFacts:
    """``tensors``: every tensor argument of the device function, whatever
    the kernel does with it (a captured tensor and a view the kernel makes
    in its host part are arguments too); ``disjoint``: the pairs of them
    proven not to share memory at any call of the code being generated
    (``pairs_proven_for_the_calls``); ``registers``:
    ``register_names`` of the kernel; ``written``: the tensor arguments
    that a store or an atomic of the kernel may reach, by its device IR
    (``pdl_defer_wait.written_tensor_arguments``), None where that is not
    known: an access cannot be named by a tensor argument (a stack
    tensor's members), the device function takes a tensor that is no
    tensor argument, or the kernel's statements do not say which tensor a
    name is (``of``).  Facts that are not given ``written`` prove nothing.
    ``rows_apart``: those of ``written`` no two indices of which name one
    element, at any call of the code being generated
    (``device_memory_facts``)."""

    tensors: frozenset[str] = frozenset()
    disjoint: Collection[frozenset[str]] = ()
    registers: frozenset[str] = frozenset()
    written: frozenset[str] | None = None
    rows_apart: frozenset[str] = frozenset()

    @staticmethod
    def of(
        statements: Collection[ast.stmt],
        tensors: frozenset[str] = frozenset(),
        disjoint: Collection[frozenset[str]] = (),
        written: frozenset[str] | None = None,
        renames: Mapping[str, str] | None = None,
    ) -> MemoryFacts:
        """The facts of a kernel whose body is ``statements``.  They are
        read off the statements: a register by the bindings of its name
        (``register_names``), the tensor of an address by the tensor
        argument's name that it spells (``_bases``).  So they are of a
        kernel that holds nothing but what the emitters write
        (``lane_statements.emitted_forms_only``), that binds no tensor
        argument's name (``x = out``: a load through ``x`` behind it is a
        load of ``out``), neither as written nor as the final rename spells
        it (``renames``: a name -> the name that rename gives it, which
        folds ``next_x = out`` into a binding of ``x``), and whose
        statements leave what the other spellings stand for alone
        (``_respelled``: no module's and no called name bound, no attribute
        stored to).  Any other kernel
        has no register names and no known stores.  A call is taken by its
        path: what a call that no emitter writes does to an object it is
        handed (``setattr(x, "_iterator", ...)``) is outside what the facts
        read.  The register names
        are read off the names as written: where the rename folds one of
        them together with another spelling in the statements
        (``next_c = out.iterator`` into a binding of the cache ``c``), the
        kernel has no register names."""
        renames = renames or {}

        def final(names: Iterable[str]) -> set[str]:
            return {renames.get(name, name) for name in names}

        spelled = final(tensors)
        if (
            not emitted_forms_only(statements)
            or len(spelled) != len(tensors)
            or any(spelled & final(names_written(stmt)) for stmt in statements)
            or _respelled(statements, renames)
        ):
            return MemoryFacts(tensors, disjoint)
        registers = _register_names(statements, tensors)
        if renames and registers:
            spellings: dict[str, set[str]] = {}
            for stmt in statements:
                for node in ast.walk(stmt):
                    if isinstance(node, ast.Name):
                        spelled_as = renames.get(node.id, node.id)
                        spellings.setdefault(spelled_as, set()).add(node.id)
            if any(len(spellings[renames.get(name, name)]) > 1 for name in registers):
                registers = frozenset()
        return MemoryFacts(tensors, disjoint, registers, written)

    def proven_apart(self, stored: Iterable[str | None] = ()) -> bool:
        """Whether every tensor the kernel may store through is proven
        disjoint from every other tensor the device function can reach:
        the stored tensors are known (``written`` is not None), each of
        them and each tensor of ``stored`` (the tensor argument a moved
        store's address points into; None for an address that names none)
        is a tensor argument, and the pair it makes with every other
        tensor argument is among ``disjoint``.  The other tensors are not
        asked what the kernel does with them.  A tensor is not held
        against itself: the accesses of one name were given their barriers
        before the caller ran, which it keeps in place (see the module
        docstring)."""
        if self.written is None:
            return False
        names = [*stored, *sorted(self.written)]
        return all(
            name is not None
            and name in self.tensors
            and all(
                other == name or frozenset((name, other)) in self.disjoint
                for other in self.tensors
            )
            for name in names
        )

    def elements_proven_apart(self) -> bool:
        """Whether an element that the kernel may store to has one name and one
        index: ``proven_apart``, and no stored tensor overlaps itself.  For a
        caller that does not keep the barriers of one tensor's accesses in every
        lane: they are placed by the subscripts, which take two rows that overlap
        for apart."""
        return self.proven_apart() and self.written == self.rows_apart

    def _bases(self, address: ast.expr) -> list[str | None]:
        """The tensor argument each alternative of ``address`` points
        into, None for one that may point anywhere.  The address is a
        tensor argument or its ``.iterator`` plus offsets, or a choice
        between two such: a name an offset spells (the tensor a gathered
        index is loaded from) is not where the address points.  An atomic
        takes the raw pointer of one (``(x.iterator + i).llvm_ptr``)."""
        if isinstance(address, ast.IfExp):
            return [*self._bases(address.body), *self._bases(address.orelse)]
        base = address
        if isinstance(base, ast.Attribute) and base.attr == "llvm_ptr":
            base = base.value
        while isinstance(base, ast.BinOp) and isinstance(base.op, ast.Add):
            base = base.left
        if isinstance(base, ast.Attribute) and base.attr == "iterator":
            base = base.value
        if isinstance(base, ast.Name) and base.id in self.tensors:
            return [base.id]
        return [None]

    def _roots(self, address: ast.expr) -> frozenset[str] | None:
        """The tensor arguments ``address`` points into; None when it may
        point anywhere."""
        bases = self._bases(address)
        return None if None in bases else frozenset(filter(None, bases))

    def _reads_registers(self, value: ast.expr) -> bool:
        """Whether subscripting ``value`` is proven to read no memory."""
        if isinstance(value, ast.Name):
            return value.id in self.registers
        if isinstance(value, ast.Subscript):
            # An element of a list of registers is a register itself.
            return self._reads_registers(value.value)
        if isinstance(value, ast.Attribute):
            return value.attr in _METADATA_ATTRIBUTES
        return isinstance(value, ast.Call) and ast.unparse(value.func) in INDEX_CALLS

    def reads(self, stmt: ast.AST) -> list[frozenset[str] | None]:
        """The tensor arguments of every memory read in ``stmt`` (None for a
        read that may be of any memory): the loads, the realigned packet
        loads, every call the relocation proof accepts only as a load (the
        cache-policy and masked packet load helpers), ``operator.getitem``
        and the subscripts not proven to read registers or metadata."""
        found: list[frozenset[str] | None] = []
        for node in ast.walk(stmt):
            if isinstance(node, ast.Call):
                path = call_path_str(node.func)
                if isinstance(node.func, ast.Attribute) and node.func.attr == "load":
                    if path == _PACKET_LOAD:
                        found.append(self._roots(node.args[0]) if node.args else None)
                    else:
                        found.append(self._roots(node.func.value))
                elif path == REALIGNED_PACKET_LOAD:
                    found.append(self._roots(node.args[0]) if node.args else None)
                elif path == "operator.getitem" or (
                    _is_proven_relocatable_call(node, allow_load=True)
                    and not _is_proven_relocatable_call(node, allow_load=False)
                ):
                    found.append(None)
            elif (
                isinstance(node, ast.Subscript)
                and isinstance(node.ctx, ast.Load)
                and not self._reads_registers(node.value)
            ):
                found.append(self._roots(node.value))
        return found

    def stores(self, stmt: ast.AST) -> list[frozenset[str] | None]:
        """The tensor arguments of every memory write in ``stmt`` (None for
        a write that may be to any memory, a register cache's included): the
        generated store calls and the subscript targets of assignments."""
        found: list[frozenset[str] | None] = []
        for node in ast.walk(stmt):
            if isinstance(node, ast.Call) and is_store_call(node):
                address = store_pointer(node)
                found.append(None if address is None else self._roots(address))
            elif isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Store):
                found.append(self._roots(node.value))
        return found

    def stores_proven_apart(self, writers: Iterable[ast.AST]) -> bool:
        """``proven_apart``, asked for the stores of ``writers``."""
        return self.proven_apart(
            name
            for stmt in writers
            for roots in self.stores(stmt)
            for name in ((None,) if roots is None else sorted(roots))
        )

    def reads_a_stored_tensor(
        self, readers: Iterable[ast.AST], writers: Iterable[ast.AST]
    ) -> bool:
        """Whether a memory read of ``readers`` goes through a tensor
        argument that a store of ``writers`` goes through, or through an
        address that names no tensor argument: one tensor used in place.
        Where the stored tensors are ``proven_apart`` no other read of
        ``readers`` can see those stores."""
        stores = [roots for stmt in writers for roots in self.stores(stmt)]
        stored = {name for roots in stores for name in roots or ()}
        return bool(stores) and any(
            read is None or not stored.isdisjoint(read)
            for stmt in readers
            for read in self.reads(stmt)
        )
