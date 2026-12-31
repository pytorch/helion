"""``cute_pdl_defer_wait``: a ``cute_pdl`` kernel that can run ahead of its
dependency wait.

A kernel launched as a programmatic dependent (``cute_pdl``) waits at entry
for the kernel before it, so two kernels of a sequence never run at the same
time, also where the second reads nothing the first writes. A split
BatchNorm forward launches statistics, combine, statistics, combine and
then the normalization: the second statistics kernel reads only its own
activation, and it waits for a combine kernel that an fp64 unit keeps busy
for microseconds on a few warps per SM.

With the knob the kernel takes one more argument, its wait mode, and waits
in one of two places:

- mode 0, the value every launch passes: at entry, the ``cute_pdl`` wait;
- any other mode: ahead of the first top-level statement that names a tensor
  the kernel may write, or that may end a block which would store nothing
  (``cute_end_idle_blocks``). What precedes it reads the kernel's other
  tensors and computes, while the kernel before this one still runs.

The second place is safe exactly when no kernel that may still be running
writes a storage this kernel reads ahead of its wait. Only a launch that is
captured into a CUDA graph can know that: the launcher inspects the node the
launch added, and when its one dependency is a kernel it has recorded (one
with this contract or a paired attention kernel, which enter the same guard:
either way a launch whose writes it knows) and neither that kernel nor one
still pending behind it writes a storage this kernel's read-only tensors
lie in, it sets the node's mode argument
(``helion.runtime.cute.capture_pdl``, the proof of the paired attention
kernels' ``cute_pdl_capture_overlap``; ``capture_pdl_launch`` builds this
kernel's effects from the contract below). Everything else keeps mode 0:
eager launches, a kernel ahead that the guard has no record of, several or
unknown predecessors, a tensor layout the launcher does not pass as one
pointer.

Either way every write of the kernel follows the completion of every kernel
launched before it, and the kernel completes after them, so results are
those of the wait at entry and a kernel behind this one may rely on its own
wait as before. A block that ends at once waits first for that reason: a
launch whose blocks have all ended is complete.

The body is the ``cute_pdl`` kernel's: ``reserve`` only adds the argument
(before the launch call is rendered), and ``finalize`` rewrites the entry
wait and places the second one on the finished kernel definition, after
every pass has run on the plain form; ``contract_statements`` then renders
the contract against the launch arguments as they finally are. The kernel
keeps its release where
``cute_pdl_release`` put it; in the deferred mode it precedes the wait, and
the launcher's record of a deferred launch therefore holds the writes of
every kernel it overlapped as well. ``launch`` is the exception: a kernel
with the wait mode takes ``entry`` for it
(``passes.pdl._pdl_release_placement``), since in mode 0 its release must
follow its wait for the guard's proof.

The contract is the kernel attribute ``DEFER_WAIT_ATTRIBUTE``
(``pdl_release``): the name of the mode parameter, its position among the
launch arguments, and the positions of the tensor arguments with whether the
kernel may write each.
``cute_pdl_detach`` goes one step further with the same contract. The
deferred wait only lets a kernel read ahead: it is still launched by the
kernel before it and completes behind it, so a kernel that follows two small
ones it has nothing to do with starts two launches late. With the knob the
contract says ``detach``, and the launcher makes a captured launch depend,
in the graph, on the nearest launches that it is not independent of (one
writes a storage the other reads or writes) instead of on the launch
ahead of it, which it leaves beside it
(``helion.runtime.cute.capture_pdl``: ``CaptureGuard.detach_plan``). The
kernel's code is the same either way.

Two launches that leave each other write in an order the stream did not
give them. No kernel of the graph can tell (whatever writes a storage of
either, or reads one that either writes, is ordered with it), but a kernel
that does more than
load and store can make the order visible outside the graph: an atomic
with a release ordering publishes what the kernels before it wrote, and a
remote barrier or copy acts on another device. The contract therefore says
``plain`` for a kernel whose effects are loads and stores of its tensor
arguments alone (``only_loads_and_stores``, and no atomic or print in the
finished kernel: ``calls_more_than_memory``), and only such a launch
leaves another or is left. A launch of a kernel without it is also one
that the launch behind it waits for at entry: an atomic that acquires
what another stream releases orders the kernels behind it by more than
the storages it writes.
"""

from __future__ import annotations

import ast
import dataclasses
from typing import TYPE_CHECKING

import torch

from ...language import atomic_ops
from ...language import distributed_ops
from ...language import memory_ops
from ...language.device_print import device_print
from ..ast_extension import statement_from_string
from ..device_function import ConstExprArg
from ..device_function import SymbolArgument
from ..device_function import TensorArg
from ..device_function import _is_literal_constexpr
from ..device_ir import HelperFunctionGraphInfo
from ..device_ir import reachable_graphs
from ..source_location import SyntheticLocation
from .idle_blocks import END_BLOCK
from .passes.pdl import _late_pdl_wait_names
from .passes.pdl import pdl_applies
from .pdl_release import CUTE_PDL_DEFER_WAIT_KEY
from .pdl_release import CUTE_PDL_DETACH_KEY
from .pdl_release import DEFER_WAIT_ATTRIBUTE
from .register_loads import _host_memory_effects
from .register_loads import has_opaque_inline_asm
from .state import cute_codegen_state

if TYPE_CHECKING:
    from collections.abc import Sequence

    from ..device_function import DeviceFunction
    from ..device_ir import GraphInfo
    from ..generate_ast import GenerateAST

_WAIT = "cute.arch.griddepcontrol_wait()"
_RELEASE = "cute.arch.griddepcontrol_launch_dependents()"


@dataclasses.dataclass(frozen=True)
class DeferredWait:
    """A kernel that ``reserve`` gave a wait-mode argument: the argument's
    name and the kernel-argument names of the tensors it may write.
    ``granted`` once ``finalize`` placed the two waits: the kernel then gets
    its contract (``contract_statements``)."""

    mode: str
    written: frozenset[str]
    # Whether the kernel's effects are loads and stores alone
    # (``only_loads_and_stores``; once ``finalize`` granted the contract,
    # also of the finished kernel: ``calls_more_than_memory``).
    plain: bool = False
    granted: bool = False


def _graphs_read(graphs: Sequence[GraphInfo]) -> list[GraphInfo]:
    """The graphs whose effects are the kernel's: those the roots reach
    through control flow and every helper graph the kernel holds.  A combine
    function's statements are inlined where its ``hl.reduce`` is lowered
    (``reduce_ops._inline_combine``), and no control-flow edge leads to
    them."""
    return [
        *reachable_graphs(list(graphs)),
        *(info for info in graphs if isinstance(info, HelperFunctionGraphInfo)),
    ]


def written_tensor_arguments(
    fn: DeviceFunction, graphs: Sequence[GraphInfo]
) -> frozenset[str] | None:
    """The kernel-argument names of every tensor a store or an atomic of the
    kernel may reach: the arguments whose fake tensors share a storage with
    a written one (a host view, an alias). None when an access to global
    memory cannot be named by a tensor argument (a store or a load through
    a stack tensor's pointers: the launcher sees the pointer table, never
    the buffers it points to) or inline assembly outside the scalar envelope
    could hide one.  The graphs read are ``_graphs_read``'s."""
    reachable = _graphs_read(graphs)
    if has_opaque_inline_asm(reachable):
        return None
    storages = set()
    for effect, target in _host_memory_effects(reachable, loads=True):
        if effect.target is memory_ops.load:
            # A load ahead of the deferred wait reads what the launcher took
            # for the launch's reads, the storages of its tensor arguments.
            # A stack tensor's first argument is its pointer tuple.
            if not isinstance(effect.args[0], torch.fx.Node):
                return None
            continue
        if target is None:
            return None
        storages.add(target.untyped_storage())
    return frozenset(
        argument.name
        for argument in fn._tensor_args.values()
        if argument.fake_value.untyped_storage() in storages
    )


def only_loads_and_stores(graphs: Sequence[GraphInfo]) -> bool:
    """Whether the kernel's effects are loads and stores of global memory
    alone: no atomic, no distributed operation (a remote barrier, an
    asynchronous remote copy) and no device print.

    The order in which two such kernels that are independent write can be
    told by nothing that is ordered behind them. An atomic with a release
    ordering publishes the writes of the kernels launched before it to a
    reader that is not ordered at all (another stream's kernel that spins
    on it, another device, the host), and one that acquires waits for such
    a release; a distributed operation acts on another device; a print
    shows its place among the other kernels' prints. A kernel with any of
    them keeps its place in the stream (``cute_pdl_detach``), and the
    kernel behind it waits for it at entry. The graphs read are
    ``_graphs_read``'s."""
    return not any(
        node.op == "call_function"
        and (
            node.target in atomic_ops.ATOMIC_OPS
            or node.target is device_print
            or getattr(node.target, "__module__", None) == distributed_ops.__name__
        )
        for info in _graphs_read(graphs)
        for node in info.graph.nodes
    )


def calls_more_than_memory(definition: ast.AST) -> bool:
    """Whether the finished kernel calls an atomic operation or prints:
    what the kernel's source calls (``only_loads_and_stores`` sees those in
    the graphs), or what a lowering made of a store. Such a kernel is not
    one of loads and stores alone either. Told by the names of the
    functions it calls (``cute.arch.atomic_add``, the ``_cute_atomic_*``
    helpers, ``cute.printf``)."""
    for node in ast.walk(definition):
        if not isinstance(node, ast.Call):
            continue
        function = node.func
        name = (
            function.attr
            if isinstance(function, ast.Attribute)
            else function.id
            if isinstance(function, ast.Name)
            else ""
        ).lower()
        if "atomic" in name or name == "printf":
            return True
    return False


def tensors_are_arguments(codegen: GenerateAST) -> bool:
    """Whether the kernel reaches the caller's memory through the tensor
    arguments its graphs name alone: no host wrapper plan or wrapper-only
    parameter, no extra or prologue parameter, no scratch argument, no
    tensor descriptor, no output that a generated epilogue writes (the
    partial sums of ``cute_host_paired_sum="epilogue"``, whose stores no
    graph holds) and no tensor argument that a lowering added on its own
    (the semaphore of a persistent kernel's grid barrier, which
    ``program_id`` appends and ``grid_barrier`` adds into with no graph
    node).  Each of those is a tensor the device function takes under a
    name that is no ``TensorArg``, or a store ``written_tensor_arguments``
    does not see: it speaks of the tensors the graphs name,
    ``DeviceFunction.tensor_arg``'s, and of no other.  The seed buffer of a
    random number stream is none: the generated wrapper allocates it for
    the call and the kernel only loads it."""
    fn = codegen.device_function
    traced = {id(argument) for argument in fn._tensor_args.values()}
    return not (
        any(
            isinstance(argument, TensorArg) and id(argument) not in traced
            for argument in fn.arguments
        )
        or cute_codegen_state(codegen).wrapper_plans
        or fn.wrapper_only_params
        or codegen._extra_params
        or fn.sourceless_prologue_params
        or fn._scratch_args
        or fn._tensor_descriptor_args
        or cute_codegen_state(codegen).partial_sums
    )


def _plain_arguments(codegen: GenerateAST) -> bool:
    """Whether the kernel's arguments are its tensors and plain scalars
    (``tensors_are_arguments``), with no random number stream, and not the
    tcgen05 entry-wait path.

    ``reserve`` asks ahead of the launch call and ``finalize`` asks again on
    the finished kernel: the device-body passes run between the two, and a
    lowering of theirs can give the kernel a wrapper plan and parameters of
    its own (the gathered pipeline's TMA descriptors, which
    ``passes.pipeline`` appends to the signature, behind the mode)."""
    fn = codegen.device_function
    return (
        tensors_are_arguments(codegen)
        and not fn.cute_state.tcgen05.pdl_entry_wait
        and not fn.has_rng_ops()
    )


def reserve(codegen: GenerateAST) -> None:
    """Ahead of the launch call: give a kernel the knob can shape its
    wait-mode argument, which the launch passes as 0.

    The knob shapes a kernel on the generic ``cute_pdl`` path whose
    arguments are its tensors and plain scalars (``_plain_arguments``), so
    that the mode is its last device parameter and every access to global
    memory goes through a named tensor argument, with no host zero fill that
    launches as a fill kernel (whose wait ``passes.pdl`` places itself) and
    accesses that can all be named (``written_tensor_arguments``).
    ``finalize`` holds the finished kernel to the same."""

    fn = codegen.device_function
    if fn.config.config.get(CUTE_PDL_DEFER_WAIT_KEY) is not True:
        return
    if not pdl_applies(fn) or not _plain_arguments(codegen) or _late_pdl_wait_names(fn):
        return
    written = written_tensor_arguments(fn, codegen.codegen_graphs)
    if written is None:
        return
    mode = fn.new_var("pdl_wait_mode")
    fn.arguments.append(SymbolArgument(mode, "0"))
    # Only ``finalize`` names it in the body.
    fn.placeholder_args.add(mode)
    fn.cute_state.lanes.pdl_deferred_wait = DeferredWait(
        mode, written, only_loads_and_stores(codegen.codegen_graphs)
    )


def _mentions(statement: ast.AST, names: frozenset[str]) -> bool:
    return any(
        isinstance(node, ast.Name) and node.id in names for node in ast.walk(statement)
    )


def _may_end_the_block(statement: ast.AST) -> bool:
    """Whether ``statement`` holds the test of ``idle_blocks`` that ends a
    block which would store nothing."""
    return any(
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == END_BLOCK
        for node in ast.walk(statement)
    )


def _launch_positions(fn: DeviceFunction) -> dict[str, int]:
    """Kernel-argument name -> its position among the arguments of the
    launch call (``DeviceFunction.codegen_function_call``: the sorted
    arguments without the constexprs inlined at module level)."""

    return {
        argument.name: index
        for index, argument in enumerate(
            argument
            for argument in fn.sorted_args()
            if not (
                isinstance(argument, ConstExprArg) and _is_literal_constexpr(argument)
            )
        )
    }


def finalize(fn: DeviceFunction, definition: ast.FunctionDef) -> None:
    """On the finished kernel definition: make the entry wait the mode-0
    wait and place the deferred one ahead of the first top-level statement
    behind it that names a written tensor or may end the block (after the
    last statement when none does). The kernel is then ``granted`` its contract, which
    ``contract_statements`` renders once the launch arguments are final.

    Nothing changes, and the kernel has no contract, unless the definition
    holds exactly one wait and it is a top-level statement (the form
    ``passes.pdl.prepare_device_body`` gives a kernel on the generic path),
    no release of the dependents ahead of that wait,
    the kernel's arguments are still plain (``_plain_arguments``: a
    device-body pass behind ``reserve`` may have added a wrapper plan or
    parameters) and only Constexpr parameters, which the wrapper bakes,
    follow the mode in the definition: the launcher patches the mode as
    the last device parameter of the launch it was given
    (``capture_pdl_launch._prepare_deferred_wait_launch``). The mode
    argument is then unused and the kernel waits at entry."""

    deferred = fn.cute_state.lanes.pdl_deferred_wait
    if deferred is None or not _plain_arguments(fn.codegen):
        return
    body = definition.body
    waits = [
        index for index, statement in enumerate(body) if ast.unparse(statement) == _WAIT
    ]
    nested = sum(
        isinstance(node, ast.Call) and ast.unparse(node) == _WAIT
        for node in ast.walk(definition)
    )
    if len(waits) != 1 or nested != 1:
        return
    if any(
        isinstance(node, ast.Call) and ast.unparse(node) == _RELEASE
        for statement in body[: waits[0]]
        for node in ast.walk(statement)
    ):
        # A release ahead of the entry wait (``cute_pdl_release: launch``,
        # which ``passes.pdl._pdl_release_placement`` gives no kernel that
        # ``reserve`` shaped): the capture guard takes a kernel with the
        # contract for an anchor because its CTAs release after waiting.
        return
    renames = fn.variable_renames()
    mode = renames.get(deferred.mode, deferred.mode)
    positions = _launch_positions(fn)
    tensors = [
        argument
        for argument in fn.sorted_args()
        if isinstance(argument, TensorArg) and argument.name in positions
    ]
    # (the definition's names are the renamed ones)
    names = [argument.arg for argument in definition.args.args]
    parameters = set(names)
    if (
        deferred.mode not in positions
        or mode not in parameters
        or any(
            renames.get(argument.name, argument.name) not in parameters
            for argument in tensors
        )
        or any(
            argument.annotation is None
            or ast.unparse(argument.annotation) != "cutlass.Constexpr"
            for argument in definition.args.args[names.index(mode) + 1 :]
        )
    ):
        return
    written = frozenset(renames.get(name, name) for name in deferred.written)
    entry = waits[0]
    first = next(
        (
            index
            for index in range(entry + 1, len(body))
            if _mentions(body[index], written) or _may_end_the_block(body[index])
        ),
        len(body),
    )
    with SyntheticLocation():
        body.insert(first, statement_from_string(f"if {mode} != 0:\n    {_WAIT}"))
        body[entry] = statement_from_string(f"if {mode} == 0:\n    {_WAIT}")
    fn.cute_state.lanes.pdl_deferred_wait = dataclasses.replace(
        deferred,
        granted=True,
        # (of the finished definition, which ``contract_statements`` is not
        # given)
        plain=deferred.plain and not calls_more_than_memory(definition),
    )


def contract_statements(fn: DeviceFunction) -> list[ast.stmt]:
    """The module statement that sets the contract of a kernel ``finalize``
    gave its two waits; none for any other kernel.

    Rendered with the kernel's other host-side metadata
    (``CuteBackend.finalize_host_statements``), behind
    ``scratch_tensors.drop_unused_scratch_arguments``: a scratch tensor the
    finished kernel no longer reads loses its parameter and its launch
    argument there, and every later argument of the launch moves up, so
    the positions are those of the launch as it is called."""

    deferred = fn.cute_state.lanes.pdl_deferred_wait
    if deferred is None or not deferred.granted:
        return []
    renames = fn.variable_renames()
    positions = _launch_positions(fn)
    tensors = [
        argument
        for argument in fn.sorted_args()
        if isinstance(argument, TensorArg) and argument.name in positions
    ]
    contract = {
        "mode_param": renames.get(deferred.mode, deferred.mode),
        "mode_idx": positions[deferred.mode],
        "tensor_idx": [positions[argument.name] for argument in tensors],
        "stored": [argument.name in deferred.written for argument in tensors],
    }
    if deferred.plain:
        contract["plain"] = True
        if fn.config.config.get(CUTE_PDL_DETACH_KEY) is True:
            contract["detach"] = True
    with SyntheticLocation():
        return [
            statement_from_string(f"{fn.name}.{DEFER_WAIT_ATTRIBUTE} = {contract!r}")
        ]
