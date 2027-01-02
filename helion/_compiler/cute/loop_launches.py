"""Each top-level loop of a kernel as a kernel of its own, launched in turn.

::

    for i, j in hl.tile([m, n]):
        scaled[i, j] = x[i, j] * 2
    hl.barrier()
    for i in hl.tile(m):
        out[i, :] = torch.softmax(scaled[i, :], -1)

In one launch the loops share a block: its threads are the product of what the tiles of
both loops and the reduction of the second one take, and they share every knob that a
kernel has once.  As two launches each loop is the kernel that holds it alone.  It has
the default, the seeds and the search of that kernel, and runs its code.

It is what such a kernel runs with untuned, and a search tunes each loop alone and then, if
it is not far behind, one launch for all loops (``LoopSearch``).  GB300, FP32, in us, with
one launch and with one a loop, untuned:

    the product of two 1024 x 1024 matrices, then its softmax        1047    11.3
    ... then the product less the mean of its columns                1552     7.9
    ... then twice the product                                       20.5     8.6
    two products of 1024 x 1024 x 1024 that do not depend on
    each other                                                       8425    12.3

One launch more costs about one microsecond.  Small loops that do not wait for each other,
none of them a matrix product, start from one launch: three kernels of two such loops, over
128 rows by up to 256 columns, take 8.2 us in all that way and 11.3 us with six launches.

``cute_loop_configs`` holds one config a loop (``loop_launch_config.py``).  A *slice* of
the user's function is one loop with the host statements that it reads, at their lines.
What the host statements allocate (``scaled``, ``out``) is a parameter of every slice that
uses it: the joined host function allocates once, calls the host functions of the slices
in the order of the loops and returns what the user's function returns.

The launches of one stream run in order, which is what a barrier, a dependency between
loops or the order of independent loops asks for.

A slice is bound with the arguments of the kernel's own bind and with stand-ins for the
allocations.  No call is dispatched to it, so the key of the kernel has to fix whatever its
code rests on (``_key_holds``): shapes and strides (``static_shapes``), the alignment of
the arguments and which of them share memory.  An allocation is aligned and apart from
every argument on each call as it was on the first.
"""

from __future__ import annotations

import ast
import dataclasses
import functools
import hashlib
import inspect
import itertools
import linecache
import logging
import math
import os
import re
import textwrap
import types
from typing import TYPE_CHECKING
from typing import Any
from typing import TypeGuard
from typing import cast

import torch
from torch._inductor.codecache import PyCodeCache

from ... import exc
from ...runtime.kernel import Kernel
from ...runtime.settings import default_autotuner_fn
from ..ast_extension import ExtendedAST
from ..ast_extension import LoopType
from ..ast_extension import statement_from_string
from ..compile_environment import CompileEnvironment
from ..device_ir import RootGraphInfo
from ..device_ir import reachable_graphs
from ..matmul_utils import matmul_operand_indices
from ..runtime_tensor_guards import _TENSOR_DISJOINT_MATRIX_SPECIALIZATION_KEY
from ..runtime_tensor_guards import register_tensor_alias_specializations
from ..type_info import BlockSizeType
from ..type_info import TensorType
from ..zero_fill_kernels import helper_kernel_names
from .autotune.heuristics.cute_launch_bounds import elements_keep_places
from .companion_pipeline import _registers_a_block_size
from .companion_pipeline import entered
from .host_metadata import parameter_names
from .loop_launch_config import CONFIGS_KEY
from .loop_launch_config import LoopLaunches
from .loop_launch_config import compiled_defaults
from .loop_launch_config import loop_launches_of
from .loop_launch_config import one_launch_config
from .loop_launch_config import runs_over_all_axes
from .memory_ops import _PERSISTENT_VEC_ALIGNMENT_SPECIALIZATION_KEY
from .memory_order_tiles import is_written_as
from .memory_order_tiles import over_tiles_in_memory_order
from .ordered_phases import _capture_phase_bundle
from .promote_output_axis import _fresh_tensors
from .promote_output_axis import _made_tensors
from .scalar_fragment_assertion import requires_assertion_owner
from .state import cute_env_state

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Iterable
    from collections.abc import Iterator
    from collections.abc import Mapping
    from collections.abc import Sequence

    from ...runtime.config import Config
    from ...runtime.kernel import BoundKernel
    from ...runtime.settings import Settings
    from ..device_ir import DeviceIR
    from ..device_ir import GraphInfo
    from ..host_function import HostFunction

log: logging.Logger = logging.getLogger(__name__)


# The start of the file name of a loop's source.
_SLICE_FILE = "<helion loop "


@dataclasses.dataclass(frozen=True)
class Allocation:
    """What a statement of the host function allocates."""

    shape: tuple[int, ...]
    strides: tuple[int, ...]
    dtype: torch.dtype

    def stand_in(self, like: torch.Tensor) -> torch.Tensor:
        """A tensor that a loop is bound with in its place."""
        return like.new_empty_strided(
            self.shape, self.strides, dtype=self.dtype, device=like.device
        )


@dataclasses.dataclass(frozen=True)
class LoopSlice:
    """One loop of the kernel: the source of its function, and the allocations of the
    host function that are parameters of it, ahead of the kernel's own."""

    name: str
    source: str
    allocations: Mapping[str, Allocation]
    # The same over tiles of the axes that the loop takes whole, if that computes the same.
    tiled: str | None = None


def _names(node: ast.AST, ctx: type[ast.expr_context]) -> set[str]:
    return {
        item.id
        for item in ast.walk(node)
        if isinstance(item, ast.Name) and isinstance(item.ctx, ctx)
    }


def _is_loop(statement: ast.stmt) -> TypeGuard[ast.For]:
    return (
        isinstance(statement, ast.For)
        and isinstance(statement, ExtendedAST)
        and statement._loop_type is LoopType.GRID
    )


def _allocations(
    env: CompileEnvironment, host: HostFunction, prelude: Sequence[ast.stmt]
) -> dict[str, Allocation] | None:
    """What statements of ``prelude`` allocate, by name, or None where a size depends on the
    config (on ``hl.register_block_size``), where the key of the kernel does not hold one
    (``64 + (n > 64)``: a call with another ``n`` runs the same code), or where a name holds
    a part of an allocation that does not start with it (``torch.empty(n + 1)[1:]``): the
    stand-in would be aligned better.  A view of an allocation is a statement of every slice
    that reads it."""
    fresh = _fresh_tensors(host, integer_metadata_calls=True)
    made = _made_tensors(host) or ()
    found = {}
    storages = set()
    for statement in prelude:
        if (
            isinstance(statement, ast.Assign)
            and isinstance(value := statement.value, ExtendedAST)
            and isinstance(info := value._type_info, TensorType)
            and (tensor := info.proxy()) in fresh
            and (storage := tensor.untyped_storage()._cdata) not in storages
        ):
            (target,) = statement.targets
            storages.add(storage)
            # (``int(size)`` would tie what the size depends on to its value here.)
            sizes = [*map(env.static_kernel_tensor_extent, tensor.shape)]
            strides = [*map(env.static_kernel_tensor_extent, tensor.stride())]
            offset = env.static_kernel_tensor_extent(tensor.storage_offset())
            # (The placement of an allocation tells nothing of its first extent.)
            held = (
                env.tensor_placement_is_known(tensor)
                and tensor not in cute_env_state(env).variable_extents
            ) or any(tensor is other for other in made)
            if not held or None in sizes or None in strides or offset != 0:
                return None
            found[cast("ast.Name", target).id] = Allocation(
                cast("tuple[int, ...]", tuple(sizes)),
                cast("tuple[int, ...]", tuple(strides)),
                tensor.dtype,
            )
    return found


def _source_lines(fn: types.FunctionType) -> tuple[list[str], int] | None:
    try:
        lines, first_line = inspect.getsourcelines(fn)
    except (OSError, TypeError):
        return None
    return textwrap.dedent("".join(lines)).splitlines(keepends=True), first_line


def loop_slices(env: CompileEnvironment, host: HostFunction) -> list[LoopSlice] | None:
    """The slices of ``host``'s kernel, or None where its loops have to share a launch."""
    ir = host.device_ir
    fn = host.definition.fn
    roots = [statement for statement in host.body if _is_loop(statement)]
    if (
        not roots
        or len(roots) != len(ir.root_ids)
        or not env.settings.static_shapes
        # A barrier of a process group orders the loops of every rank.
        or env.process_group_name is not None
        # Each loop would have a value of its own.
        or env.config_spec.user_defined_tunables
        or not isinstance(fn, types.FunctionType)
        # It is a loop of such a kernel itself.
        or fn.__code__.co_filename.startswith(_SLICE_FILE)
        or fn.__code__.co_freevars
        or (found := _source_lines(fn)) is None
    ):
        return None
    # (Whether other tiles compute the same is asked of the kernels that have them.)
    tiles = [
        over_tiles_in_memory_order(env, root)
        if elements_keep_places(env, _graphs_of(ir, index), turned=True)
        else None
        for index, root in enumerate(roots)
    ]
    if len(roots) == 1 and tiles == [None]:
        return None
    try:
        bundle, _plan = _capture_phase_bundle(
            host, ir, roots, dtype_views=True, may_return_nothing=True
        )
    except exc.BackendUnsupported:
        return None
    lines, _first_line = found
    (definition,) = ast.parse("".join(lines)).body
    if not isinstance(definition, ast.FunctionDef):
        return None
    parameters = [*definition.args.posonlyargs, *definition.args.args]
    spans = [(definition.lineno, definition.body[0].lineno - 1)]
    spans += [
        (statement.lineno, statement.end_lineno or statement.lineno)
        for statement in definition.body
    ]
    if (
        not parameters
        or len(definition.body) != len(host.body)
        or any(
            getattr(statement, "lineno", None) != written.lineno
            for statement, written in zip(host.body, definition.body, strict=True)
        )
        # Statements that share a line.
        or any(before[1] >= after[0] for before, after in itertools.pairwise(spans[1:]))
        or definition.body[0].lineno == definition.lineno
    ):
        return None

    prelude = host.body[: host.body.index(roots[0])]
    allocated = _allocations(env, bundle, prelude)
    if (
        allocated is None
        # (``bundle`` has what a constexpr chooses in the place of an ``if``.)
        or any(isinstance(statement, ast.If) for statement in prelude)
        or not _block_sizes_belong_to_loops(host, prelude, roots)
    ):
        return None
    slices = []
    for index, root in enumerate(roots):
        live = _names(root, ast.Load)
        kept: list[ast.stmt] = [root]
        for statement in reversed(prelude):
            if (
                not isinstance(statement, ast.Assign)
                or not (stored := _names(statement, ast.Store)) & live
                or stored & allocated.keys()
            ):
                continue
            kept.append(statement)
            live |= _names(statement, ast.Load)
        name = f"{fn.__name__}__loop_{index}"
        taken = {key: value for key, value in allocated.items() if key in live}
        pairs = [*zip(host.body, definition.body, strict=True)]
        source = _slice_source(
            lines,
            definition,
            [written for statement, written in pairs if statement not in kept],
            name,
            taken,
        )
        tiled = None
        if (loop := tiles[index]) is not None:
            (written,) = (w for statement, w in pairs if statement is root)
            # (A pass may have rewritten the loop since.)
            if is_written_as(root, written):
                tiled = _with_loop(source, written, loop)
        slices.append(LoopSlice(name, source, taken, tiled))
    return slices


def _block_sizes_belong_to_loops(
    host: HostFunction, prelude: Sequence[ast.stmt], roots: Sequence[ast.For]
) -> bool:
    """Whether one loop alone reads each ``name = hl.register_block_size(...)``, whose
    value is that loop's: another loop has a config of its own, and the host function has
    none."""
    names = set()
    beside = [statement for statement in host.body if statement not in roots]
    for statement in beside:
        if any(map(_registers_a_block_size, ast.walk(statement))):
            value = statement.value if isinstance(statement, ast.Assign) else None
            if (
                statement not in prelude
                or not isinstance(value, ExtendedAST)
                or not isinstance(value._type_info, BlockSizeType)
            ):
                # ``rows, columns = hl.register_block_size(4), hl.register_block_size(8)``,
                # or ``return out, hl.register_block_size(4)``
                return False
            names |= _names(statement, ast.Store)
    if any(names & _names(statement, ast.Load) for statement in beside):
        return False
    read = [names & _names(root, ast.Load) for root in roots]
    return sum(map(len, read)) == len(set().union(*read))


def _graphs_of(ir: DeviceIR, index: int) -> list[GraphInfo]:
    """The graphs of the loop ``index``: its own, and those of the loops in it."""
    root = ir.root_ids[index]
    return reachable_graphs(
        [
            info
            for info in ir.graphs
            if info.graph_id == root or not isinstance(info, RootGraphInfo)
        ]
    )


def _with_loop(source: str, written: ast.stmt, loop: ast.For) -> str:
    """``source`` with ``loop`` in the place of its statement ``written``."""
    lines = source.splitlines(keepends=True)
    first, end = written.lineno - 1, written.end_lineno or written.lineno
    text = textwrap.indent(ast.unparse(loop), lines[first][: written.col_offset])
    return "".join([*lines[:first], text, "\n", *lines[end:]])


def _slice_source(
    lines: list[str],
    definition: ast.FunctionDef,
    dropped: Sequence[ast.stmt],
    name: str,
    allocations: Iterable[str],
) -> str:
    """``lines`` under the name ``name``, without the decorators and the ``dropped``
    statements, whose lines stay empty, and with ``allocations`` as first parameters."""
    kept = list(lines)
    for index in range(definition.lineno - 1):
        kept[index] = "\n"
    for statement in dropped:
        for index in range(statement.lineno - 1, statement.end_lineno or 0):
            kept[index] = "\n"
    first = [*definition.args.posonlyargs, *definition.args.args][0]
    line = kept[first.lineno - 1].encode()
    added = "".join(f"{item}, " for item in allocations).encode()
    line = line[: first.col_offset] + added + line[first.col_offset :]
    kept[first.lineno - 1] = line.decode()
    header = kept[definition.lineno - 1]
    kept[definition.lineno - 1] = re.sub(
        rf"\bdef\s+{re.escape(definition.name)}\b", f"def {name}", header, count=1
    )
    return "".join(kept)


def _slice_function(
    fn: types.FunctionType, name: str, source: str, first_line: int
) -> types.FunctionType:
    """The function ``name`` of a slice, whose text is ``source`` and begins at
    ``first_line``: the globals, defaults and annotations of ``fn``, and a file name of its
    own whose end is the original's."""
    original = inspect.getsourcefile(fn) or fn.__code__.co_filename
    text = "\n" * (first_line - 1) + source
    digest = hashlib.sha256(text.encode()).hexdigest()[:16]
    filename = os.path.join(f"{_SLICE_FILE}{digest}>", original.lstrip(os.sep))
    lines = text.splitlines(keepends=True)
    linecache.cache[filename] = (len(text), None, lines, filename)
    module = compile(text, filename, "exec", dont_inherit=True)
    (code,) = (
        const
        for const in module.co_consts
        if isinstance(const, types.CodeType) and const.co_name == name
    )
    result = types.FunctionType(code, fn.__globals__, name, fn.__defaults__)
    result.__annotations__ = dict(fn.__annotations__)
    result.__module__ = fn.__module__
    result.__qualname__ = name
    return result


def bind_loops(
    env: CompileEnvironment, host: HostFunction, slices: Sequence[LoopSlice]
) -> LoopLaunches | None:
    """The slices as kernels bound with the arguments that ``env`` is being bound with,
    or None where the key of the kernel does not hold what their code rests on."""
    fn = cast("types.FunctionType", host.definition.fn)
    values = env.runtime_arg_values_by_name
    parameters = list(inspect.signature(fn).parameters)
    like = next((v for v in values.values() if isinstance(v, torch.Tensor)), None)
    found = _source_lines(fn)
    if like is None or found is None or any(p not in values for p in parameters):
        return None
    args = tuple(values[name] for name in parameters)
    loops: list[BoundKernel[Any]] = []
    # What the user says about the configs, the outputs or the log of the kernel does not
    # hold for a loop of it.
    settings = dataclasses.replace(
        env.settings,
        autotune_seed_configs=None,
        autotune_config_filter=None,
        autotune_baseline_fn=None,
        autotune_baseline_accuracy_check_fn=None,
        autotune_benchmark_fn=None,
        autotuner_fn=default_autotuner_fn,
        # (Each trial of the kernel tunes every loop once.)
        autotune_best_of_k=1,
        autotune_handoff=False,
        autotune_log=None,
        autotune_log_search_space_path=None,
    )
    with env.suspend(owned=False):
        for piece in slices:
            stand_ins = [item.stand_in(like) for item in piece.allocations.values()]
            bound = functools.partial(
                _bind_slice, fn, piece.name, found[1], settings, (*stand_ins, *args)
            )
            tiled = _tiled(piece, bound)
            if len(slices) == 1:
                # One loop as the user wrote it is the kernel itself, which has both forms.
                if tiled is None:
                    return None
                loops.append(tiled)
                continue
            loop = bound(piece.source)
            if tiled is not None and runs_over_all_axes(loop, tiled):
                loop = tiled
            loops.append(loop)
        defaults = [dict(loop._unsearched_default_config().config) for loop in loops]
    if not all(_key_holds(env, loop.env) for loop in loops):
        return None
    return LoopLaunches(loops=loops, defaults=defaults)


def _bind_slice(
    fn: types.FunctionType,
    name: str,
    first_line: int,
    settings: Settings,
    args: tuple[object, ...],
    source: str,
) -> BoundKernel[Any]:
    kernel = Kernel(_slice_function(fn, name, source, first_line), settings=settings)
    return kernel._bind_isolated(args)


def _tiled(
    piece: LoopSlice, bound: Callable[[str], BoundKernel[Any]]
) -> BoundKernel[Any] | None:
    """The kernel of ``piece`` over tiles of all axes, if it computes the same."""
    if piece.tiled is None:
        return None
    from .autotune.heuristics.cute import CutePointwiseVecHeuristic

    try:
        loop = bound(piece.tiled)
        loop._unsearched_default_config()
    except exc.Base:
        return None
    assert loop.host_function is not None
    free = CutePointwiseVecHeuristic.tiles_are_free(
        loop.env, loop.host_function.device_ir, turned=True
    )
    return loop if free else None


def _key_holds(env: CompileEnvironment, loop: CompileEnvironment) -> bool:
    """Whether every call of the kernel bound in ``env`` has the facts about its arguments
    that the code of ``loop`` rests on."""
    if loop.requires_fresh_binding:
        return False
    for key, asked in loop.runtime_input_specializations.items():
        if key == _TENSOR_DISJOINT_MATRIX_SPECIALIZATION_KEY:
            register_tensor_alias_specializations(env)
        elif key == _PERSISTENT_VEC_ALIGNMENT_SPECIALIZATION_KEY:
            # Of every argument that packets may load or store (the kernel's own
            # binding registers it ahead of all seeds).
            continue
        elif (own := env.runtime_input_specializations.get(key)) is None or (
            own.classifier_identity != asked.classifier_identity
        ):
            return False
    return True


def _calls_are_held(env: CompileEnvironment) -> bool:
    """Whether the calls of the code being generated go through the dispatch of the
    kernel's binding, whose key the code of the loops rests on.  Those of an export or of
    a ``torch.compile`` graph do not: their loops share a launch."""
    return (
        env.dispatch_guards_enforced
        and env.guard_facts_enforced
        and env.input_dtypes_enforced
        and env.per_call_facts_enforced
        and env.storage_facts_enforced
    )


# (The block that two loops share can also cost far more than a launch: 26 us for a
# cumulative sum and a sigmoid over 4 x 2048 x 16 elements each.)
_FEW_ELEMENTS = 1 << 18


def _can_be_one(ir: DeviceIR) -> bool:
    """Whether the loops of a kernel share a launch where they have little to do: none of
    them waits for another, and none is a matrix product, which wants the block to
    itself."""
    products = matmul_operand_indices()
    return len(ir.phases) == 1 and not any(
        node.target in products for info in ir.graphs for node in info.graph.nodes
    )


def _elements(env: CompileEnvironment, ir: DeviceIR) -> int:
    """The elements of the largest value that each loop computes, over its whole grid and
    added up over the loops."""
    shapes = [
        ([env.resolve_block_id(size) for size in value.shape], value.shape)
        for info in ir.graphs
        for node in info.graph.nodes
        if isinstance(value := node.meta.get("val"), torch.Tensor)
    ]
    extents = {
        # (The launch alone knows the length of some tiles.)
        block: info.size_hint() if isinstance(info.size, (int, torch.SymInt)) else 1
        for block, info in enumerate(env.block_sizes)
    }
    return sum(
        max(
            (
                math.prod(
                    env.size_hint(size) if block is None else extents[block]
                    for block, size in zip(blocks, shape, strict=True)
                )
                * math.prod(extents[block] for block in {*grid} - {*blocks})
                for blocks, shape in shapes
                if not {*grid}.isdisjoint(blocks)
            ),
            default=0,
        )
        for grid in ir.grid_block_ids
    )


def offer_loop_launches(env: CompileEnvironment, ir: DeviceIR) -> None:
    """Bind the loops of a kernel that can launch in turn (``ConfigSpec.cute_loop_launches``)."""
    spec, host = env.config_spec, ir.host_function
    spec.cute_loop_launches = None
    pipeline = spec.cross_loop_pipeline
    if (
        host is None
        # A megakernel, or movers beside a worklist: one launch joins the loops.
        or (pipeline is not None and tuple(pipeline.choices) != ("barrier",))
        # Its loops launch in turn already, as the phases of one config.
        or cute_env_state(env).dependent_phase_plan is not None
        # No generator of whole kernels takes these (``guard_kernel_generators``).
        or spec.has_explicit_pdl
        or requires_assertion_owner(spec)
        # They name knobs of the shared launch.
        or env.settings.autotune_config_overrides
        # Its modules import no others, and no call of one is held to the key that the
        # loops rest on.
        or env.settings.autotune_cache == "AOTAutotuneCache"
        or spec.unversioned_aot_bundle
        or env._binds_outer_trace_inputs
        or env._binds_inductor_lowering
    ):
        return
    with entered(env):
        try:
            with host:
                slices = loop_slices(env, host)
            state = None if slices is None else bind_loops(env, host, slices)
        except Exception:
            # The kernel compiles without this choice, whatever a loop fails with alone.
            log.debug("the loops of %s share a launch", host.name, exc_info=True)
            return
    if state is not None:
        # (The only loop of a kernel has no launch to share.)
        state.few_elements = len(state.loops) > 1 and _elements(env, ir) < _FEW_ELEMENTS
        state.starts_apart = not (state.few_elements and _can_be_one(ir))
        spec.cute_loop_launches = state


class LoopsInTurn:
    """``Backend.separate_loops`` of a kernel whose loops can launch in turn."""

    def __init__(self, bound: BoundKernel[Any]) -> None:
        self._bound = bound
        state = loop_launches_of(bound.config_spec)
        assert state is not None
        self._state: LoopLaunches = state

    @property
    def loops(self) -> Sequence[BoundKernel[Any]]:
        return self._state.loops

    @property
    def defaults(self) -> list[Config]:
        from_dict = type(self._bound.config_spec.default_config()).from_dict
        return [from_dict(config) for config in compiled_defaults(self._state)]

    def joined(self, configs: Sequence[Config]) -> Config:
        return self._bound.config_spec.normalized_config(
            {CONFIGS_KEY: [dict(config.config) for config in configs]}
        )

    def shared(self) -> Config | None:
        return one_launch_config(self._bound.config_spec)

    @property
    def few_elements(self) -> bool:
        return self._state.few_elements

    @property
    def one_launch(self) -> Mapping[str, object]:
        return {CONFIGS_KEY: None}

    def arguments(
        self, configs: Sequence[Config], index: int, args: Sequence[object]
    ) -> tuple[object, ...]:
        bound, host = self._bound, self._bound.host_function
        assert host is not None
        with bound.env, host:
            module = generate_loop_launches(
                host, self.joined(configs), False, arguments_of=index
            )
            source = ast.unparse(ast.fix_missing_locations(module))
        run = getattr(PyCodeCache.load(source), host.name)
        return cast("tuple[object, ...]", run(*args))


def generate_loop_launches(
    func: HostFunction,
    config: Config,
    emit_repro_caller: bool,
    *,
    arguments_of: int | None = None,
) -> ast.Module:
    """The module of a config with ``cute_loop_configs``: the modules of the loops and the
    host function that calls theirs.  With ``arguments_of`` its host function stops ahead
    of that loop and returns what the loop's would be called with."""
    from ..generate_ast import GenerateAST
    from ..generate_ast import emit_main_def
    from ..generate_ast import generate_ast
    from .host_zero_fills import lower_host_zero_fills
    from .materialized_fission_codegen import prepend_missing_imports

    env = CompileEnvironment.current()
    state = loop_launches_of(env.config_spec)
    if state is None:
        raise exc.BackendUnsupported(
            "cute", f"{CONFIGS_KEY}: the loops of this kernel share a launch"
        )
    configs = cast("list[dict[str, object]]", config.config[CONFIGS_KEY])
    one_launch = one_launch_config(env.config_spec)
    if not _calls_are_held(env):
        if one_launch is None:
            raise exc.BackendUnsupported(
                "cute", f"{CONFIGS_KEY}: the calls of this module are not the binding's"
            )
        return generate_ast(func, one_launch, emit_repro_caller)
    plans: list[dict[str, object]] = []
    sources = []
    with env.suspend(owned=False):
        for loop, item in itertools.islice(
            zip(state.loops, configs, strict=True), arguments_of
        ):
            sources.append(loop.to_code(type(config).from_dict(item)))
            plans += _plans_of_the_call(loop, func)
    tiles = [
        size
        for item in configs
        for size in cast("list[int]", item.get("block_sizes", []))
    ]
    in_order = len(tiles) == len(env.config_spec.block_sizes) and not any(
        block.registered_bounds for block in env.config_spec.block_sizes
    )
    if not in_order:
        # (The tiles of ``hl.register_block_size`` are ahead of all loops in the kernel's
        # own config.  No statement beside the loops reads one.)
        tiles = [1] * len(env.config_spec.block_sizes)
    one_config = type(config)(block_sizes=tiles)
    codegen = GenerateAST(func, one_config)
    with codegen.device_function:
        for statement in func.body:
            if not _is_loop(statement) and not _is_barrier(statement):
                codegen.add_statement(codegen.visit(statement))
    host = list(codegen.host_statements)
    returned = [host.pop()] if host and isinstance(host[-1], ast.Return) else []
    if in_order:
        # (The proof that the loops overwrite what ``torch.zeros`` fills reads their tiles.)
        host = lower_host_zero_fills(func, host, env, one_config)

    taken = {
        node.id for s in func.body for node in ast.walk(s) if isinstance(node, ast.Name)
    }
    taken |= {*parameter_names(func)}
    loads: list[ast.stmt] = []
    calls: list[ast.AST] = []
    kernels, launches = [], []
    for loop, source in zip(state.loops, sources, strict=False):
        name = loop.kernel.name
        module = f"_{name}"
        while module in taken:
            module += "_"
        loads.append(statement_from_string(f"{module} = PyCodeCache.load({source!r})"))
        own, listed = _device_kernels(source, module, name)
        if not listed:
            digest = hashlib.sha256(source.encode()).hexdigest()
            loads += [
                statement_from_string(f"{kernel}._helion_cute_source_hash = {digest!r}")
                for kernel in own
            ]
        arguments = ", ".join(parameter_names(_host_function(loop)))
        calls.append(
            statement_from_string(f"{module}.{name}({arguments}, _launcher=_launcher)")
        )
        kernels += own
        launches.append(f"getattr({module}.{name}, '_helion_cute_launches', 1)")
    if arguments_of is not None:
        arguments = ", ".join(
            parameter_names(_host_function(state.loops[arguments_of]))
        )
        returned = [statement_from_string(f"return ({arguments},)")]
    result = ast.Module(
        body=[
            *func.codegen_imports(),
            statement_from_string("from torch._inductor.codecache import PyCodeCache"),
            *loads,
            func.codegen_function_def([*host, *calls, *returned]),
            statement_from_string(
                f"{func.name}._helion_cute_kernels = ({''.join(f'{k}, ' for k in kernels)})"
            ),
            statement_from_string(
                f"{func.name}._helion_cute_launches = {' + '.join(launches) or 0}"
            ),
            *(
                [func.codegen_call_function(), emit_main_def()]
                if emit_repro_caller
                else []
            ),
        ],
        type_ignores=[],
    )
    prepend_missing_imports(result)
    cute_env_state(env).resolved_wrapper_plans = plans
    return result


def _host_function(bound: BoundKernel[Any]) -> HostFunction:
    host = bound.host_function
    assert host is not None
    return host


def _plans_of_the_call(
    loop: BoundKernel[Any], func: HostFunction
) -> Iterator[dict[str, object]]:
    """The wrapper plans of the loop's code.  Two of their fields count the arguments of a
    call, for the key of its binding (``grouped_static_tail``): the calls are those of
    ``func``, which has none of the allocations."""
    own, outer = parameter_names(_host_function(loop)), parameter_names(func)
    for plan in cute_env_state(loop.env).resolved_wrapper_plans:
        moved = dict(plan)
        for key in ("layout_bind_idx", "n_sizes_bind_idx"):
            if key in moved:
                name = own[cast("int", moved.pop(key))]
                if name in outer:
                    moved[key] = outer.index(name)
        yield moved


def _device_kernels(source: str, module: str, name: str) -> tuple[list[str], bool]:
    """The device kernels of the generated module ``source``, loaded as ``module``, and
    whether the module lists them itself: it gives each the hash of its source then."""
    listed = f"{name}._helion_cute_kernels"
    found: dict[str, object] = {}
    for statement in ast.parse(source).body:
        if isinstance(statement, ast.Assign):
            if ast.unparse(statement.targets[0]) == listed:
                return [f"*{module}.{listed}"], True
            found |= dict.fromkeys(_names(statement, ast.Store))
        elif isinstance(statement, (ast.ClassDef, ast.FunctionDef)):
            found[statement.name] = None
    own = [f"_helion_{name}", *helper_kernel_names(found, name)]
    return [f"{module}.{kernel}" for kernel in own], False


def _is_barrier(statement: ast.stmt) -> bool:
    from ..type_info import BarrierResultType

    return (
        isinstance(statement, ast.Expr)
        and isinstance(value := statement.value, ExtendedAST)
        and isinstance(value._type_info, BarrierResultType)
    )
