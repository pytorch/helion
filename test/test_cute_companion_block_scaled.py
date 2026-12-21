"""``cross_loop_pipeline="companion"`` over the native block-scaled GEMM: a row
mover on companion warps of the CTAs of a batched MXFP8 contraction.

The contraction's device root is a stub under a wrapper plan, so the join is
a plan entry and three device functions the template calls
(``helion._compiler.cute.companion_block_scaled``).  These tests read the
facts, the joined module and the wrapper's own checks on CPU;
``test_cute_batched_mxfp8_cuda`` runs the launch.
"""

from __future__ import annotations

import ast
import functools
import sys
from types import SimpleNamespace
from typing import TYPE_CHECKING
from typing import Any
from typing import cast

import pytest
import torch
from torch._dynamo.source import AttrSource
from torch._dynamo.source import GetItemSource
from torch._dynamo.source import LocalSource

import helion
from helion import exc
from helion._compiler.cute import companion_block_scaled
from helion._compiler.cute import companion_config
from helion._compiler.cute import companion_device
from helion._compiler.cute.block_scaled_prepare import make_block_scaled_entry
from helion._compiler.cute.block_scaled_prepare import preparation_source
from helion._compiler.cute.companion_codegen import ENTRY
from helion._compiler.cute.companion_config import CHUNK_KEY
from helion._compiler.cute.companion_config import WARPS_KEY
from helion._compiler.cute.companion_config import companion_offered
from helion._compiler.cute.companion_config import companion_search_fields
from helion._compiler.cute.companion_config import companion_state_of
from helion._compiler.cute.companion_pipeline import CompanionRows
from helion._compiler.cute.companion_pipeline import CompanionShared
from helion._compiler.cute.companion_pipeline import _argument_path
from helion._compiler.cute.companion_pipeline import _unplaced
from helion._testing import default_cute_mma_support
from helion._testing.cute_batched_block_scaled import _offset
from helion._testing.cute_batched_mxfp8 import atom_bytes
from helion._testing.cute_batched_mxfp8 import gathered_mxfp8
from helion._testing.cute_batched_mxfp8 import gathered_mxfp8_config
from helion._testing.cute_batched_mxfp8 import gathered_mxfp8_gate
from helion._testing.cute_batched_mxfp8 import gathered_mxfp8_operands
from helion._testing.cute_batched_mxfp8 import moved_mxfp8
from helion._testing.cute_batched_mxfp8 import moved_mxfp8_config
from helion._testing.cute_batched_mxfp8 import moved_mxfp8_operands
from helion._testing.cute_codegen import stage_sources
from helion._testing.cute_dense_tcgen05 import wrapper_plans
from helion.autotuner import config_spec
import helion.language as hl
from helion.runtime.cute.companion_launch import argument_leaf
from helion.runtime.cute.companion_launch import companion_launch
from helion.runtime.cute.host_wrappers.block_scaled import block_scaled_host_call
from helion.runtime.cute.host_wrappers.block_scaled import emit_block_scaled
from helion.runtime.cute.host_wrappers.context import HostWrapperContext
from helion.runtime.cute.host_wrappers.mma_dag import mma_dag_alias_guard
from helion.runtime.cute.launch_descriptor import CuteLaunchDescriptor
from helion.runtime.cute.launcher import _cute_stage_under_aligned_operands

if TYPE_CHECKING:
    from helion.runtime.kernel import BoundKernel
    from helion.runtime.kernel import Kernel

pytestmark = pytest.mark.cpu_only

# The B200 model as a CUDA device, as in ``test_cute_companion_pipeline``.
_TARGET: dict[str, Any] = {
    "mma_support": default_cute_mma_support(),
    "fake_device_sm_count": 152,
    "matmul_num_sm": 152,
    "smem_budget_bytes": 232448,
    "reduction_smem_budget_bytes": 232448,
}
cpu_render = pytest.mark.cpu_render(**_TARGET)
# The same target for the test that hands what it renders to the SDK's compiler.
cpu_render_native = pytest.mark.cpu_render(**_TARGET, forbid_native=False)

E, M, K, COLUMNS = 3, 137, 512, 128
TASKS = E * M
_GATE = {"block_sizes": [64, 64]}


def _narrow(kernel: Kernel[Any]) -> Kernel[Any]:
    """``kernel`` with 32-bit row indices named, the type its operands get
    when none is set.  Under 64-bit ones the template takes no gate (its
    columns are matched as the 32-bit ``hl.arange``;
    ``test_cute_batched_mxfp8.py`` holds that) and the mover's task is
    another text, so the fixtures name the type and their cases hold under
    either setting of HELION_INDEX_DTYPE."""
    return helion.kernel(
        kernel.fn,
        backend="cute",
        static_shapes=True,
        autotune_effort="none",
        fast_math=False,
        cute_exact_division=True,
        index_dtype=torch.int32,
    )


_KERNELS = {"plain": _narrow(gathered_mxfp8), "gate": _narrow(gathered_mxfp8_gate)}


def test_capability_marker_keeps_its_module_name_and_value() -> None:
    """Kernels outside the repository probe the marker by module and name and
    write a mover ahead of a batched contraction only where it reads 1."""
    assert vars(companion_block_scaled)["BLOCK_SCALED_COMPANION_ABI"] == 1
    # A slab of row prefixes relies on the role passing the rows past them.
    assert vars(companion_block_scaled)["BLOCK_SCALED_COMPANION_IDLE_TAILS_ABI"] == 1
    # A kernel declared as the pipeline alone relies on the roots a process
    # of several ranks binds (test_a_process_of_two_ranks_keeps_a_row_one_task).
    assert vars(companion_block_scaled)["BLOCK_SCALED_COMPANION_BOUND_ROOTS_ABI"] == 1


def _args() -> tuple[torch.Tensor, ...]:
    return gathered_mxfp8_operands("cpu", e=E, m=M, k=K, columns=COLUMNS)[:-1]


def _bind(kernel: Kernel[Any]) -> BoundKernel[Any]:
    return kernel._bind_isolated(_args())


@functools.cache
def _joined(
    form: str = "plain", knobs: tuple[tuple[str, object], ...] = ()
) -> tuple[str, dict[str, Any]]:
    """The joined kernel module of a fixture and its one wrapper plan."""
    overrides = _GATE if form == "gate" else {}
    code = _bind(_KERNELS[form]).to_code(
        gathered_mxfp8_config(K // 4, **dict(knobs), **overrides)
    )
    (joined,) = stage_sources(code)
    (plan,) = wrapper_plans(joined)
    return joined, plan


def _functions(source: str) -> dict[str, ast.FunctionDef]:
    return {
        node.name: node
        for node in ast.parse(source).body
        if isinstance(node, ast.FunctionDef)
    }


@cpu_render
@pytest.mark.parametrize("form", ["plain", "gate"])
def test_mover_and_batched_contraction_offer_the_pipeline(form: str) -> None:
    bound = _bind(_KERNELS[form])
    state = companion_state_of(bound.config_spec)
    assert state is not None and state.roots is not None and state.declined is None
    facts = state.facts
    # A task per row of the whole batch, through the words of the operand.
    (producer,) = facts.producers
    assert producer.shared == (CompanionShared("flat", by_row=True),)
    assert facts.tasks == TASKS
    assert facts.rows == (
        CompanionRows("flat", row_bytes=K, row_offset=0, readers=(("a", 0),)),
    )
    # What the template leaves of the knobs.
    assert state.warps_max == companion_block_scaled.WARPS_MAX == 2
    fragment = bound.config_spec.cross_loop_pipeline
    assert fragment is not None and "companion" in fragment.choices


@cpu_render
@pytest.mark.parametrize("form", ["plain", "gate"])
def test_plan_joins_the_mover(form: str) -> None:
    joined, plan = _joined(form)
    assert plan["kind"] == "block_scaled_mma" and plan["format"] == "mxfp8"
    companion = plan["companion"]
    # The consumer's own arguments, then the mover's three and the state.
    operands = 7 + (form == "gate")
    assert {key: value for key, value in companion.items() if key != "module"} == {
        "warps": 2,
        "chunk": 4,
        "tasks": TASKS,
        "reset": "epoch",
        "args": (operands, operands + 1, operands + 2),
        "state": operands + 3,
    }
    assert isinstance(companion["module"], str)
    functions = _functions(joined)
    stub = functions[f"_helion_{_KERNELS[form].name}"]
    names = [argument.arg for argument in stub.args.args]
    assert names[operands:] == [
        "companion_arg_0",
        "companion_arg_1",
        "companion_arg_2",
        companion_device.STATE,
    ]
    assert ast.unparse(stub.body[0]) == "pass"
    # The launch keeps the block that marks a block-scaled root: the template
    # adds the companion warps to its own threads.
    host = ast.unparse(functions[_KERNELS[form].name])
    assert "block=(192, 1, 1)" in host
    entry = ast.unparse(functions[ENTRY])
    # One producer's host wrapper, then the consumer's.
    assert f"({companion_device.PRODUCER_MODULE}.{_KERNELS[form].name},)" in entry
    assert "warps=0" in entry and f"tasks={TASKS}" in entry
    assert f"state_bytes={companion_device.state_bytes(TASKS, 4)}" in entry


@cpu_render
def test_device_functions_are_the_protocols() -> None:
    _, plan = _joined()
    functions = _functions(plan["companion"]["module"])
    assert list(functions) == ["arrive", "role", "wait"]
    parameters = {
        name: [argument.arg for argument in function.args.args]
        for name, function in functions.items()
    }
    state = companion_device.STATE
    assert parameters == {
        "arrive": [state],
        "role": [state, "companion_arg_0", "companion_arg_1", "companion_arg_2"],
        "wait": [state, "companion_rows_first", "companion_rows_end"],
    }
    role = ast.unparse(functions["role"])
    task = f"{companion_device.PRODUCER_MODULE}.{companion_device.PRODUCER_TASK}"
    assert (
        f"{task}(companion_task, companion_addr, companion_arg_0, companion_arg_1, "
        "companion_arg_2)" in role
    )
    # One launch draws its tickets and one failed claim per companion warp.
    tickets = companion_device.tickets(TASKS, 4)
    assert f"cutlass.Int64({tickets}) + companion_ctas * cutlass.Int64(2)" in role
    wait = ast.unparse(functions["wait"])
    assert f"min(companion_rows_end, cutlass.Int32({TASKS}))" in wait
    # The mover's task: a warp per row, in sixteen-byte packets.
    (producer,) = stage_sources(
        plan["companion"]["module"].replace(
            "_helion_companion_code_cache.load", "PyCodeCache.load"
        )
    )
    assert "ir.VectorType.get([4], cutlass.Uint32.mlir_type)" in producer
    assert "cute.arch.sync_threads" not in producer
    # A companion warp sits behind the template's own warps in a
    # one-dimensional block: the task's lane is the warp's, never the
    # thread's index in the block.
    assert "thread_idx" not in producer
    assert "cutlass.Int32(cute.arch.lane_idx())" in producer


@cpu_render
def test_rows_of_a_ticket_in_flight_reach_the_role() -> None:
    """With ``cute_companion_rows`` the role calls the mover's task once per
    group of rows, and the task takes the group: its bounds are proved from
    the launch, so a row past the count runs no lane."""
    _, plan = _joined("gate", (("chunk", 6), ("rows", 3)))
    companion = plan["companion"]
    assert (companion["chunk"], companion["tasks"]) == (6, TASKS)
    role = ast.unparse(_functions(companion["module"])["role"])
    assert (
        "companion_task = companion_first + companion_group * cutlass.Int32(3)" in role
    )
    (producer,) = stage_sources(
        companion["module"].replace(
            "_helion_companion_code_cache.load", "PyCodeCache.load"
        )
    )
    # The task's row is the ticket's first row plus the row's place in its
    # group.  The pin reads that sum in the row's coordinate, not the
    # spelling of the other coordinate, which is zero for every task.
    task = ast.unparse(_functions(producer)[f"_helion_{_KERNELS['gate'].name}"])
    (row,) = (
        line for line in task.splitlines() if line.lstrip().startswith("pid_0 = ")
    )
    assert "_helion_companion_pid + _helion_companion_row" in row
    # One row at a time keeps the task of a single row.
    _, single = _joined("gate")
    assert "companion_group" not in single["companion"]["module"]


@cpu_render
def test_the_role_passes_the_tickets_of_rows_no_product_has() -> None:
    """The mover stores a row only below its product's count, so the rows past
    it are a tail of its plane: the task module says where the tail ends
    (``companion_codegen.idle_tails``) and a companion warp that draws a
    ticket inside raises the launch's ticket to that end.  The ticket and the
    count words end as if every ticket had run, so the wait is the same."""
    _, plan = _joined()
    module = plan["companion"]["module"]
    functions = _functions(module)
    role = ast.unparse(functions["role"])
    end = f"{companion_device.PRODUCER_MODULE}.{companion_device.PRODUCER_IDLE_END}"
    assert (
        f"companion_idle = {end}(companion_first, companion_addr, companion_arg_0, "
        "companion_arg_1, companion_arg_2)" in role
    )
    # A tail that ends with the tasks ends with the tickets.
    tickets = companion_device.tickets(TASKS, 4)
    assert (
        f"companion_skip = cutlass.Int32({tickets}) if companion_idle >= "
        f"cutlass.Int32({TASKS}) else companion_idle // cutlass.Int32(4)" in role
    )
    assert "cute.arch.atomic_max(companion_ticket_ptr, companion_base + " in role
    (producer,) = stage_sources(
        module.replace("_helion_companion_code_cache.load", "PyCodeCache.load")
    )
    # A row below the count is its own end; any other, its plane's.
    assert f"def {companion_device.PRODUCER_IDLE_END}(" in producer
    assert (
        f"// cutlass.Int32({M}) + cutlass.Int32(1)) * cutlass.Int32({M}), "
        f"cutlass.Int32({TASKS}))" in producer
    )
    assert "idle" not in ast.unparse(functions["wait"])


@cpu_render
def test_a_process_of_two_ranks_keeps_a_row_one_task(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A block's largest size follows the ranks of the process
    (``BlockSizeSpec`` under torch.distributed), and a companion task is a
    whole row in every process: the mover's form names the block that holds
    the row, so a config that names the pipeline alone renders in a process
    of two ranks as it does in a search's own."""

    class TwoRanks:
        """What a block size asks of torch.distributed."""

        @staticmethod
        def is_initialized() -> bool:
            return True

        @staticmethod
        def get_world_size(*args: object, **kwargs: object) -> int:
            return 2

    def form_of(bound: BoundKernel[Any]) -> tuple[int, dict[str, object]]:
        state = companion_state_of(bound.config_spec)
        assert state is not None and state.roots is not None
        (producer,) = state.roots.producers
        spec = producer.config_spec
        (item,) = spec.block_sizes
        default = spec.default_config().config
        return item.dim_max_size, companion_config._producer_form(producer, default)

    words = K // 4
    largest, form = form_of(_bind(_KERNELS["plain"]))
    assert (largest, form["block_sizes"]) == (words, [words])
    monkeypatch.setattr(config_spec, "dist", TwoRanks)
    bound = _bind(_KERNELS["plain"])
    largest, form = form_of(bound)
    assert (largest, form["block_sizes"]) == (words // 2, [words])
    alone = helion.Config(cross_loop_pipeline="companion")
    (joined,) = stage_sources(bound.to_code(alone))
    (plan,) = wrapper_plans(joined)
    assert plan["companion"]["tasks"] == TASKS


@cpu_render
@pytest.mark.parametrize("form", ["plain", "gate"])
def test_entry_takes_the_state_and_the_movers_arguments(form: str) -> None:
    _, plan = _joined(form)
    source = preparation_source(plan)
    assert "companion: tuple):" in source
    assert "companion=companion)" in source
    body: list[str] = []
    block_scaled_host_call(body, plan)
    (call,) = body
    first = 7 + (form == "gate")
    state_and_producer = ", ".join(
        f"arg{index}" for index in (first + 3, first, first + 1, first + 2)
    )
    assert call.endswith(f"({state_and_producer}, ))")


@cpu_render
def test_a_joined_launch_holds_the_row_operand_as_a_tensor_it_writes() -> None:
    """The producers write the row operand while the tiles read the other
    tensors: the launch's alias guard holds it apart from every other
    tensor, as it holds a stored one, and the launcher knows it as an input
    that an aligned copy must not stand in for."""
    _, plan = _joined()

    def stored(descriptor: CuteLaunchDescriptor) -> set[object]:
        guard = descriptor.alias_plan
        assert guard is not None
        names = cast("list[object]", guard["tensor_names"])
        flags = cast("list[object]", guard["stored"])
        return {name for name, flag in zip(names, flags, strict=True) if flag}

    joined = CuteLaunchDescriptor.of([plan])
    alone = CuteLaunchDescriptor.of(
        [{key: value for key, value in plan.items() if key != "companion"}]
    )
    assert stored(joined) == stored(alone) | {"lhs"}
    assert "lhs" not in stored(alone)
    assert joined.launch_written_inputs == {plan["lhs_idx"]}
    assert alone.launch_written_inputs == frozenset()
    # The row operand is among the operands a launch stages when it is
    # under-aligned: the joined launch refuses that one instead.
    assert (plan["lhs_idx"], False) in joined.staged_operands


@cpu_render
def test_a_joined_launch_refuses_before_it_launches_what_its_movers_would_race() -> (
    None
):
    """The two launches the join cannot serve, at the launcher's own checks
    and with host tensors, so nothing is launched: a row operand off a
    16-byte boundary (the kernel would be handed an aligned copy that the
    movers do not write) and the row operand passed as the other operand too
    (its tiles load that side without waiting for the movers). The same plan
    without the join stages the first and passes the second."""
    _, plan = _joined()
    alone = {key: value for key, value in plan.items() if key != "companion"}
    count = 1 + max(
        value
        for key, value in plan.items()
        if key.endswith("_idx") and type(value) is int
    )

    def launch(lhs: torch.Tensor | None = None, rhs: torch.Tensor | None = None):
        args = [torch.zeros(64, dtype=torch.uint8) for _ in range(count)]
        assert all(tensor.data_ptr() % 16 == 0 for tensor in args)
        if lhs is not None:
            args[plan["lhs_idx"]] = lhs
        if rhs is not None:
            args[plan["rhs_idx"]] = rhs
        return tuple(args)

    def kernel(wrapper_plan: dict[str, Any]) -> SimpleNamespace:
        return SimpleNamespace(_helion_cute_wrapper_plans=[wrapper_plan])

    late = torch.zeros(4 + 64, dtype=torch.uint8)[4:]
    assert late.data_ptr() % 16 == 4
    with pytest.raises(
        exc.BackendUnsupported,
        match="writes the row operand in the launch that reads it: the operand "
        "must be 16-byte aligned",
    ):
        _cute_stage_under_aligned_operands(kernel(plan), launch(lhs=late))
    assert _cute_stage_under_aligned_operands(kernel(plan), launch()) is None
    staged = _cute_stage_under_aligned_operands(kernel(alone), launch(lhs=late))
    assert staged is not None and staged[0][plan["lhs_idx"]] is not late

    both = torch.zeros(64, dtype=torch.uint8)
    twice = launch(lhs=both, rhs=both)
    guard = mma_dag_alias_guard(kernel(plan), twice)
    assert guard is not None
    with pytest.raises(
        exc.BackendUnsupported,
        match="block-scaled contraction arguments 'lhs' and 'rhs' alias",
    ):
        guard.check(twice)
    guard.check(launch())
    unjoined = mma_dag_alias_guard(kernel(alone), twice)
    assert unjoined is not None
    unjoined.check(twice)


_NO_TENSOR = (
    "the call has no tensor where the joined launch was compiled for one "
    "whose storage lies apart from another argument's"
)


class _Reached(Exception):
    """A root's host wrapper ran."""


# The pairs of arguments whose storages the roots' orders rest on: what a
# mover stores (``a``; the second mover's ``saved``) against what another
# root loads or stores.  ``ptrs`` and ``source`` are loaded by the mover
# that stores ``a``, which is that root's own order, and ``row_like`` is
# passed for its shape.
_APART = tuple(((0,), (index,)) for index in (1, 2, 3, 4))
_APART_MOVERS = (
    *(((0,), (index,)) for index in (1, 2, 3, 4, 6, 7)),
    *(((index,), (7,)) for index in (1, 2, 3, 4, 5)),
)


@cpu_render
def test_a_joined_launch_refuses_a_call_whose_tensors_share_memory() -> None:
    """The join's proofs are those of a binding whose storage facts hold a
    mover's stores apart from what the other roots reach, and the compiled
    kernel called directly is under no key: its entry hands the launch the
    pairs of arguments those facts were asked for (one mover and two), and
    the launch refuses a call in which the storages of a pair overlap before
    any root's host wrapper runs. The reviewers' call: the second mover's
    destination as a view of the other operand. Arguments outside the pairs
    may share memory, as they may under the key."""
    joined, _ = _joined()
    state = companion_state_of(_bind(_KERNELS["plain"]).config_spec)
    assert state is not None and state.facts.apart == _APART
    assert f"        apart={_APART!r},\n" in joined
    bound, args, config = _movers()
    state = companion_state_of(bound.config_spec)
    assert state is not None and state.facts.apart == _APART_MOVERS
    (two,) = stage_sources(bound.to_code(config))
    assert f"        apart={_APART_MOVERS!r},\n" in two

    def host(*args: object, _launcher: object) -> None:
        raise _Reached

    def launch(
        call: tuple[object, ...],
        apart: tuple[tuple[tuple[object, ...], ...], ...] | None = _APART_MOVERS,
    ) -> None:
        companion_launch(
            host, [host], host, call, warps=1, tasks=1, state_bytes=64, apart=apart
        )

    a, b = args[:2]
    saved = len(args) - 1
    view = b.view(torch.int32).view(-1, args[saved].size(1))
    shared = (*args[:saved], view[: args[saved].size(0)], *args[saved + 1 :])
    assert shared[saved].shape == args[saved].shape
    twice = (a, a, *args[2:])
    # The same bytes behind another storage object, and two arguments of one
    # storage whose own bytes lie apart.
    imported = torch.from_dlpack(shared[saved])
    assert imported.untyped_storage()._cdata != b.untyped_storage()._cdata
    assert imported.data_ptr() == b.data_ptr()
    foreign = (*args[:saved], imported, *args[saved + 1 :])
    whole = torch.empty(2 * a.numel(), dtype=a.dtype)
    halves = (whole[: a.numel()].view(a.shape), whole[a.numel() :].view(a.shape))
    assert halves[0].data_ptr() + a.numel() == halves[1].data_ptr()
    neighbours = (*halves, *args[2:])
    # The destination in the second half of a buffer imported whole, whose
    # first half the other operand is: two storage objects and bytes that
    # lie apart, and a mover's view at an absolute offset of the imported
    # storage reaches the operand.
    buffer = torch.empty(2 * b.numel(), dtype=b.dtype)
    behind = torch.from_dlpack(buffer)[b.numel() :].view(torch.int32)
    behind = behind[: args[saved].numel()].view(args[saved].shape)
    assert behind.untyped_storage()._cdata != buffer.untyped_storage()._cdata
    assert behind.data_ptr() >= buffer.data_ptr() + b.numel()
    offset = (a, buffer[: b.numel()].view(b.shape), *args[2:saved], behind)
    for call in (shared, twice, foreign, neighbours, offset):
        with pytest.raises(
            exc.BackendUnsupported,
            match="two tensor arguments of the call share memory",
        ):
            launch(call)
        # The joins that do not ask (a grouped worklist's) run their roots.
        with pytest.raises(_Reached):
            launch(call, apart=None)
    # No tensor where a pair has one: refused by a text of its own.
    with pytest.raises(exc.BackendUnsupported, match=_NO_TENSOR):
        launch((*args[:saved], None))
    with pytest.raises(_Reached):
        launch(args)
    # The launch reads each argument once: eleven pairs over eight paths.
    resolved = []

    def counted(call: tuple[object, ...], path: tuple[object, ...]) -> object:
        resolved.append(path)
        return argument_leaf(call, path)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(
            sys.modules[companion_launch.__module__], "argument_leaf", counted
        )
        with pytest.raises(_Reached):
            launch(args)
    assert len(_APART_MOVERS) == 11
    assert len(resolved) == len(set(resolved)) == 8
    # Shared memory no pair names: one tensor as both scale arguments, the
    # column operand's scales and the bounds cut from one buffer, and (the one
    # mover's call) the argument passed for its shape inside the storage
    # the mover writes.
    sa, sb, edges = args[2:5]
    with pytest.raises(_Reached):
        launch((a, b, sa, sa, *args[4:]))
    pool = torch.empty(sb.numel() + 8 * edges.numel(), dtype=torch.uint8)
    cut = (
        pool[: sb.numel()].view(sb.shape),
        pool[sb.numel() :].view(torch.int64).view(edges.shape),
    )
    assert cut[0].untyped_storage()._cdata == cut[1].untyped_storage()._cdata
    with pytest.raises(_Reached):
        launch((a, b, sa, *cut, *args[5:]))
    one = _args()
    with pytest.raises(_Reached):
        launch((*one[:6], one[0].view(torch.int32)[0, 0]), apart=_APART)
    with pytest.raises(exc.BackendUnsupported, match="share memory"):
        launch((one[0], one[0], *one[2:]), apart=_APART)
    # What the launch still refuses, the binding refuses too: with the two
    # operands in one storage, their bytes apart, the key's fact for the
    # pair does not hold and the kernel has no pipeline.
    row, column = one[:2]
    both = torch.empty(row.numel() + column.numel(), dtype=row.dtype)
    cut = (
        both[: row.numel()].view(row.shape),
        both[row.numel() :].view(column.shape),
    )
    with pytest.raises(exc.BackendUnsupported, match="share memory"):
        launch((*cut, *one[2:]), apart=_APART)
    bound = _KERNELS["plain"]._bind_isolated((*cut, *one[2:]))
    assert companion_state_of(bound.config_spec) is None
    assert not companion_offered(bound.config_spec)


def _packed_scales_fn(
    a: torch.Tensor,
    b: torch.Tensor,
    scales: tuple[torch.Tensor, torch.Tensor],
    edges: torch.Tensor,
    ptrs: torch.Tensor,
    row_like: torch.Tensor,
) -> torch.Tensor:
    """``gathered_mxfp8`` with its two scale tensors in one tuple."""
    batches, rows, k = a.shape
    groups = k // 32
    out = torch.empty((batches, rows, b.size(1)), dtype=torch.bfloat16, device=a.device)
    words = a.view(torch.int32)
    flat = words.view(batches * rows, k // 4)
    for r, lane in hl.tile([batches * rows, k // 4], block_size=[1, None]):
        row = r.begin
        source_batch = row // rows
        moved = row % rows < edges[source_batch + 1] - edges[source_batch]
        address = hl.load(ptrs, [row], extra_mask=moved)
        source = hl.stacktensor_like(row_like, address.to(torch.uint64))
        word = hl.load(source, [lane], extra_mask=moved & (address != 0))
        hl.store(flat, [row, lane], word, extra_mask=moved)
    hl.barrier()
    for batch, m, n in hl.tile((batches, rows, b.size(1)), block_size=(1, None, None)):
        e = batch.begin
        g = hl.arange(groups)
        left = scales[0][e, _offset(m.index[:, None], g[None, :], groups)]
        right = scales[1][e, _offset(n.index[:, None], g[None, :], groups)]
        acc = hl.dot_scaled(a[e, m, :], left, "e4m3", b[e, n, :].T, right, "e4m3")
        live = (m.index < edges[e + 1] - edges[e])[:, None]
        hl.store(out, [e, m, n], acc.to(torch.bfloat16), extra_mask=live)
    return out


@cpu_render
def test_a_joined_launch_holds_a_tensor_of_a_tuple_apart() -> None:
    """A kernel whose scale tensors arrive in a tuple is offered the
    pipeline: the binding's key reads them through the tuple, the facts name
    them by the same steps, and the launch of the compiled kernel follows
    the steps in a call. A scale tensor in the storage the mover writes is
    refused, where a check of the call's top-level tensors saw none."""
    a, b, sa, sb, *rest = _args()
    kernel = _narrow(helion.kernel(_packed_scales_fn, backend="cute"))
    bound = kernel._bind_isolated((a, b, (sa, sb), *rest))
    state = companion_state_of(bound.config_spec)
    assert state is not None and state.roots is not None
    pairs = (
        ((0,), (1,)),
        ((0,), (2, ("item", 0))),
        ((0,), (2, ("item", 1))),
        ((0,), (3,)),
    )
    assert state.facts.apart == pairs
    (joined,) = stage_sources(bound.to_code(gathered_mxfp8_config(K // 4)))
    assert f"        apart={pairs!r},\n" in joined

    def host(*args: object, _launcher: object) -> None:
        raise _Reached

    def launch(call: tuple[object, ...]) -> None:
        companion_launch(
            host, [host], host, call, warps=1, tasks=1, state_bytes=64, apart=pairs
        )

    with pytest.raises(_Reached):
        launch((a, b, (sa, sb), *rest))
    # One tensor as both scales is no pair's.
    with pytest.raises(_Reached):
        launch((a, b, (sa, sa), *rest))
    inside = a.view(torch.uint8).view(-1)[: sb.numel()].view(sb.shape)
    with pytest.raises(exc.BackendUnsupported, match="share memory"):
        launch((a, b, (sa, inside), *rest))


def test_a_pair_names_a_tensor_inside_a_structured_argument() -> None:
    """The key reads a tensor of a tuple, a dict or a dataclass through the
    source of its place, and a pair names it by the same steps: the launch
    follows them in the call, so a destination inside a tuple is held apart
    like one passed by itself, and a call without a tensor at a path is
    refused."""
    local = LocalSource("pack")
    parameters = ["x", "pack"]
    item = GetItemSource(local, 1)
    assert _argument_path(local, parameters) == (1,)
    assert _argument_path(item, parameters) == (1, ("item", 1))
    assert _argument_path(
        GetItemSource(AttrSource(local, "inner"), "w"), parameters
    ) == (
        1,
        ("attr", "inner"),
        ("item", "w"),
    )
    left, right = torch.empty(8), torch.empty(8)
    pack = SimpleNamespace(inner={"w": right})
    assert argument_leaf((left, (0, right)), (1, ("item", 1))) is right
    assert argument_leaf((left, pack), (1, ("attr", "inner"), ("item", "w"))) is right
    for missing in ((2,), (1, ("item", 5)), (1, ("attr", "other")), (0, ("item", 0))):
        assert argument_leaf((left, (0, right)), missing) is None
    assert argument_leaf((left, {"w": right}), (1, ("item", "v"))) is None

    class Redirected(dict):
        """A mapping whose subscript answers with another tensor than its
        ``get``: the roots' wrappers subscript."""

        def __getitem__(self, key: object) -> object:
            return left[4:]

    redirected = Redirected(w=right)
    assert redirected.get("w") is right
    seen = argument_leaf((left, redirected), (1, ("item", "w")))
    assert isinstance(seen, torch.Tensor) and seen.data_ptr() == left[4:].data_ptr()

    def host(*args: object, _launcher: object) -> None:
        raise _Reached

    def launch(call: tuple[object, ...]) -> None:
        pairs = (((0,), (1, ("item", 1))),)
        companion_launch(
            host, [host], host, call, warps=1, tasks=1, state_bytes=64, apart=pairs
        )

    with pytest.raises(_Reached):
        launch((left, (0, right)))
    # The pair is checked on what the subscript gives, a view of ``left``.
    with pytest.raises(exc.BackendUnsupported, match="share memory"):
        companion_launch(
            host,
            [host],
            host,
            (left, redirected),
            warps=1,
            tasks=1,
            state_bytes=64,
            apart=(((0,), (1, ("item", "w"))),),
        )
    with pytest.raises(exc.BackendUnsupported, match="share memory"):
        launch((left, (0, left[4:])))
    for call in ((left, (0,)), (left, right)):
        with pytest.raises(exc.BackendUnsupported, match=_NO_TENSOR):
            launch(call)


def _schema(plan: dict[str, Any], form: str) -> list[tuple[object, ...]]:
    a, b, sa, sb, edges, ptrs, _ = _args()
    roles = {
        "lhs": a,
        "rhs": b,
        "lhs_scale": sa,
        "rhs_scale": sb,
        "row_prefix": edges,
        "out": torch.empty(E, M, COLUMNS, dtype=torch.bfloat16),
    }
    if form == "gate":
        roles["out"] = torch.empty(E, M, COLUMNS // 2, dtype=torch.float8_e4m3fn)
        roles["window_codes"] = torch.empty(
            E, atom_bytes(M, COLUMNS // 64), dtype=torch.uint8
        )
    flat = a.view(torch.int32).view(TASKS, K // 4)
    return _schema_of(plan, roles, (edges, ptrs, flat))


def _schema_of(
    plan: dict[str, Any],
    roles: dict[str, torch.Tensor],
    movers: tuple[torch.Tensor, ...],
) -> list[tuple[object, ...]]:
    """The launch's argument schema: the contraction's operands by their
    roles in ``plan``, the movers' arguments in launch order, the state."""
    companion = plan["companion"]
    schema: list[tuple[object, ...]] = [()] * (companion["state"] + 1)

    def entry(tensor: torch.Tensor) -> tuple[object, ...]:
        return (
            "tensor",
            str(tensor.dtype),
            tensor.ndim,
            tuple(tensor.shape),
            tensor.stride(),
            16,
        )

    for role, tensor in roles.items():
        schema[plan[role + "_idx"]] = entry(tensor)
    for index, tensor in zip(companion["args"], movers, strict=True):
        schema[index] = entry(tensor)
    words = companion_device.state_bytes(companion["tasks"], companion["chunk"]) // 4
    schema[companion["state"]] = entry(torch.empty(words, dtype=torch.int32))
    return schema


def _emit(plan: dict[str, Any], schema: list[tuple[object, ...]]) -> None:
    emit_block_scaled(HostWrapperContext([], [], plan, None, schema, None, None), plan)


@cpu_render
@pytest.mark.parametrize("form", ["plain", "gate"])
def test_host_wrapper_proves_the_join_again(form: str) -> None:
    _, plan = _joined(form)
    schema = _schema(plan, form)
    _emit(plan, schema)
    companion = plan["companion"]
    for changes in (
        {"warps": 3},
        {"tasks": TASKS - 1},
        {"chunk": 0},
        {"reset": "barrier"},
        {"module": None},
        {"args": [*companion["args"]]},
    ):
        with pytest.raises(
            exc.BackendUnsupported, match="invalid companion pipeline plan"
        ):
            _emit({**plan, "companion": companion | changes}, schema)
    # The launch state: one flag per ticket behind its header, as words.
    short = list(schema)
    short[companion["state"]] = (*schema[companion["state"]][:3], (16,), (1,), 16)
    for altered_plan, altered_schema in (
        (plan, short),
        # Arguments that are not the last of the launch.
        (plan, [*schema, schema[companion["state"]]]),
        ({**plan, "companion": companion | {"args": (0, 1, 2)}}, schema),
    ):
        with pytest.raises(
            exc.BackendUnsupported, match="arguments do not match the launch"
        ):
            _emit(altered_plan, altered_schema)
    unbatched = {
        key: value
        for key, value in plan.items()
        if key not in ("block_scaled_batch_size", "batch_operand_layouts")
    }
    with pytest.raises(exc.BackendUnsupported):
        _emit(unbatched, schema)


@cpu_render
def test_companion_search_clears_a_standalone_consumers_launch() -> None:
    bound = _bind(_KERNELS["plain"])
    config = dict(gathered_mxfp8_config(K // 4, cute_pdl=True).config)
    bound.config_spec.normalize(config, _fix_invalid=True)
    (source,) = stage_sources(bound.to_code(helion.Config(**config)))
    (plan,) = wrapper_plans(source)
    assert plan["pdl"] is False


@cpu_render
def test_knobs_stay_inside_the_consumers_form() -> None:
    bound = _bind(_KERNELS["plain"])
    state = companion_state_of(bound.config_spec)
    assert state is not None
    fields = companion_search_fields(state)
    if fields:
        assert fields[WARPS_KEY].high == 2
    config = dict(gathered_mxfp8_config(K // 4).config) | {WARPS_KEY: 3}
    with pytest.raises(exc.InvalidConfig, match=WARPS_KEY):
        bound.config_spec.normalized_config(config)
    one = dict(gathered_mxfp8_config(K // 4, warps=1, chunk=32).config)
    _, plan = _joined(knobs=(("warps", 1),))
    assert bound.config_spec.normalized_config(one).config[CHUNK_KEY] == 32
    assert plan["companion"]["warps"] == 1
    with pytest.raises(exc.BackendUnsupported, match="requires cute_pdl=False"):
        bound.to_code(gathered_mxfp8_config(K // 4, cute_pdl=True))


@helion.kernel(
    backend="cute",
    static_shapes=True,
    autotune_effort="none",
    index_dtype=torch.int32,
    autotune_config_overrides={"cross_loop_pipeline": "companion"},
)
def _move_and_place_mxfp8(
    a: torch.Tensor,
    b: torch.Tensor,
    sa: torch.Tensor,
    sb: torch.Tensor,
    edges: torch.Tensor,
    source: torch.Tensor,
    routes: torch.Tensor,
    owners: torch.Tensor,
    out: torch.Tensor,
    other: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    batches, rows, k = a.shape
    groups = k // 32
    flat = a.view(torch.int32).view(batches * rows, k // 4)
    for r, lane in hl.tile([batches * rows, k // 4], block_size=[1, None]):
        row = r.begin
        hl.store(flat, [row, lane], hl.load(source, [row, lane]))
    hl.barrier()
    for batch, m, n in hl.tile((batches, rows, b.size(1)), block_size=(1, None, None)):
        e = batch.begin
        g = hl.arange(groups)
        left = sa[e, _offset(m.index[:, None], g[None, :], groups)]
        right = sb[e, _offset(n.index[:, None], g[None, :], groups)]
        value = hl.dot_scaled(a[e, m, :], left, "e4m3", b[e, n, :].T, right, "e4m3").to(
            torch.bfloat16
        )
        live = (m.index < edges[e + 1] - edges[e])[:, None]
        code = routes[e, m]
        slots = out.size(0)
        offset = code % slots
        tag = e * a.size(1) + m.index
        for peer in hl.static_range(2):
            target = out if peer == 0 else other
            match = (code // slots == peer) & (owners[peer, offset] == tag)
            hl.store(target, [offset, n], value, extra_mask=live & match[:, None])
    return out, other


@cpu_render
def test_companion_seeds_drop_the_standalone_placement_dependency() -> None:
    # All tiles of this placement fit in one wave, so a standalone
    # search starts with a dependent launch among its candidates.
    e, m, k, n = 4, 256, 2048, 1024
    inputs = moved_mxfp8_operands("cpu", e=e, m=m, k=k, columns=n)[:6]
    routes = inputs[0].new_empty((e, m), dtype=torch.int32)
    owners = inputs[0].new_empty((2, m), dtype=torch.int32)
    out = inputs[0].new_empty((m, n), dtype=torch.bfloat16)
    bound = _move_and_place_mxfp8._bind_isolated(
        (*inputs, routes, owners, out, torch.empty_like(out))
    )
    state = companion_state_of(bound.config_spec)
    assert state is not None and state.roots is not None
    consumer = state.roots.consumer
    (standalone,) = (
        seed for seed in companion_config._searched(consumer) if seed.get("cute_pdl")
    )
    # The same tile and epilogue must reach the joined grid without PDL.
    expected = consumer.config_spec.normalized_config(standalone | {"cute_pdl": False})
    seeds = [
        seed
        for seed in bound.config_spec.compiler_seed_configs
        if seed.config.get("cross_loop_pipeline") == "companion"
    ]
    key = companion_config.CONFIGS_KEY
    assert all(not seed.config[key][-1].get("cute_pdl") for seed in seeds)
    selected = next(seed for seed in seeds if seed.config[key][-1] == expected.config)
    (source,) = stage_sources(bound.to_code(selected))
    (plan,) = wrapper_plans(source)
    assert plan["pdl"] is False and "companion" in plan


def _unaligned_fn(
    a: torch.Tensor,
    b: torch.Tensor,
    sa: torch.Tensor,
    sb: torch.Tensor,
    edges: torch.Tensor,
    ptrs: torch.Tensor,
    row_like: torch.Tensor,
) -> torch.Tensor:
    """``gathered_mxfp8`` with a mover that writes two rows of the operand
    per task: half as many tasks as the contraction has rows."""
    batches, rows, k = a.shape
    groups = k // 32
    out = torch.empty((batches, rows, b.size(1)), dtype=torch.bfloat16, device=a.device)
    words = a.view(torch.int32)
    flat = words.view(batches * rows // 2, k // 2)
    for r, lane in hl.tile([batches * rows // 2, k // 2], block_size=[1, None]):
        row = r.begin
        address = hl.load(ptrs, [row])
        source = hl.stacktensor_like(row_like, address.to(torch.uint64))
        word = hl.load(source, [lane], extra_mask=address != 0)
        hl.store(flat, [row, lane], word)
    hl.barrier()
    for batch, m, n in hl.tile((batches, rows, b.size(1)), block_size=(1, None, None)):
        e = batch.begin
        g = hl.arange(groups)
        left = sa[e, _offset(m.index[:, None], g[None, :], groups)]
        right = sb[e, _offset(n.index[:, None], g[None, :], groups)]
        acc = hl.dot_scaled(a[e, m, :], left, "e4m3", b[e, n, :].T, right, "e4m3")
        live = (m.index < edges[e + 1] - edges[e])[:, None]
        hl.store(out, [e, m, n], acc.to(torch.bfloat16), extra_mask=live)
    return out


@cpu_render
def test_tasks_that_are_not_the_operands_rows_are_refused() -> None:
    """The wait counts rows of the operand as tasks: a mover whose task is
    not a row of the contraction's operand cannot share its launch."""
    a, b, sa, sb, edges, _, _ = gathered_mxfp8_operands("cpu", e=2, m=128, k=K)[:-1]
    args = (
        a,
        b,
        sa,
        sb,
        edges,
        torch.empty(128, dtype=torch.int64),
        torch.empty(K // 2, dtype=torch.int32),
    )
    kernel = helion.kernel(
        _unaligned_fn, backend="cute", static_shapes=True, autotune_effort="none"
    )
    bound = kernel._bind_isolated(args)
    state = companion_state_of(bound.config_spec)
    assert state is not None
    (rows,) = state.facts.rows
    assert (state.facts.tasks, rows.row_bytes) == (128, 2 * K)
    # The binding shows it without a config: no choice, no seeds.
    assert state.roots is None and not companion_offered(bound.config_spec)
    assert state.declined is not None
    assert "row operand does not read 'flat' one producer task per row" in (
        state.declined
    )


def _k_prefix_fn(
    a: torch.Tensor,
    b: torch.Tensor,
    sa: torch.Tensor,
    sb: torch.Tensor,
    edges: torch.Tensor,
    ptrs: torch.Tensor,
    row_like: torch.Tensor,
    k_bounds: torch.Tensor,
) -> torch.Tensor:
    """``gathered_mxfp8`` whose contraction takes the whole 128-element K
    blocks that begin before a batch's bound (``batched_mxfp8``'s "k_prefix"
    form)."""
    batches, rows, k = a.shape
    groups = k // 32
    out = torch.empty((batches, rows, b.size(1)), dtype=torch.bfloat16, device=a.device)
    words = a.view(torch.int32)
    flat = words.view(batches * rows, k // 4)
    for r, lane in hl.tile([batches * rows, k // 4], block_size=[1, None]):
        row = r.begin
        address = hl.load(ptrs, [row])
        source = hl.stacktensor_like(row_like, address.to(torch.uint64))
        word = hl.load(source, [lane], extra_mask=address != 0)
        hl.store(flat, [row, lane], word)
    hl.barrier()
    for batch, m, n in hl.tile((batches, rows, b.size(1)), block_size=(1, None, None)):
        e = batch.begin
        g = hl.arange(groups)
        span_k = k_bounds[e + 1] - k_bounds[e]
        keep = hl.arange(k) // 128 * 128 < span_k
        kept = (g // 4 * 128 < span_k)[None, :]
        left_at = _offset(m.index[:, None], g[None, :], groups)
        right_at = _offset(n.index[:, None], g[None, :], groups)
        left = hl.load(sa, [e, left_at], extra_mask=kept)
        right = hl.load(sb, [e, right_at], extra_mask=kept)
        lhs = hl.load(a, [e, m, slice(None)], extra_mask=keep[None, :])
        rhs = hl.load(b, [e, n, slice(None)], extra_mask=keep[None, :]).T
        acc = hl.dot_scaled(lhs, left, "e4m3", rhs, right, "e4m3")
        live = (m.index < edges[e + 1] - edges[e])[:, None]
        hl.store(out, [e, m, n], acc.to(torch.bfloat16), extra_mask=live)
    return out


def _row_base_fn(
    a: torch.Tensor,
    b: torch.Tensor,
    sa: torch.Tensor,
    sb: torch.Tensor,
    edges: torch.Tensor,
    ptrs: torch.Tensor,
    row_like: torch.Tensor,
    base: torch.Tensor,
) -> torch.Tensor:
    """``gathered_mxfp8`` whose contraction stores the live rows of every
    batch one behind the other from an element the launch reads
    (``batched_mxfp8``'s "flat" form)."""
    batches, rows, k = a.shape
    groups = k // 32
    width = b.size(1)
    out = torch.empty(
        batches * rows * width + 64, dtype=torch.bfloat16, device=a.device
    )
    words = a.view(torch.int32)
    flat = words.view(batches * rows, k // 4)
    for r, lane in hl.tile([batches * rows, k // 4], block_size=[1, None]):
        row = r.begin
        address = hl.load(ptrs, [row])
        source = hl.stacktensor_like(row_like, address.to(torch.uint64))
        word = hl.load(source, [lane], extra_mask=address != 0)
        hl.store(flat, [row, lane], word)
    hl.barrier()
    for batch, m, n in hl.tile((batches, rows, width), block_size=(1, None, None)):
        e = batch.begin
        g = hl.arange(groups)
        left = sa[e, _offset(m.index[:, None], g[None, :], groups)]
        right = sb[e, _offset(n.index[:, None], g[None, :], groups)]
        acc = hl.dot_scaled(a[e, m, :], left, "e4m3", b[e, n, :].T, right, "e4m3")
        live = (m.index < edges[e + 1] - edges[e])[:, None]
        first = base[1].to(torch.int64) // 2 + edges[e].to(torch.int64) * width
        at = first + m.index[:, None].to(torch.int64) * width + n.index[None, :]
        hl.store(out, [at], acc.to(torch.bfloat16), extra_mask=live)
    return out


def _settings(fn: Any) -> Kernel[Any]:
    return helion.kernel(fn, backend="cute", static_shapes=True, autotune_effort="none")


@cpu_render
def test_a_consumer_with_a_k_prefix_is_not_offered_the_pipeline() -> None:
    """The joined entry launches the forms without a K prefix.  The prefix
    shows when the consumer is bound, so the kernel gets no choice and no
    seeds: a search has no start that cannot compile."""
    bound = _settings(_k_prefix_fn)._bind_isolated(
        (*_args(), torch.empty(E + 1, dtype=torch.int64))
    )
    state = companion_state_of(bound.config_spec)
    assert state is not None and state.roots is None
    assert state.declined is not None and "contracts a K prefix" in state.declined
    assert not companion_offered(bound.config_spec)


@cpu_render
def test_a_batch_whose_extents_do_not_resolve_is_not_offered_the_pipeline() -> None:
    """A task per row of the operand is read on the batch's extents. A
    column extent that is not a multiple of 128 leaves them unresolved when
    the kernel is bound: no choice and no seeds, as for the forms above."""
    bound = _KERNELS["plain"]._bind_isolated(
        gathered_mxfp8_operands("cpu", e=E, m=M, k=K, columns=64)[:-1]
    )
    state = companion_state_of(bound.config_spec)
    assert state is not None and state.roots is None
    assert state.declined == companion_block_scaled.UNRESOLVED_SHAPE
    assert not companion_offered(bound.config_spec)
    assert bound.config_spec.cross_loop_pipeline is None


@cpu_render
@pytest.mark.parametrize("first", ["aligned", "late"])
def test_a_row_operand_off_a_16_byte_boundary_is_not_offered_the_pipeline(
    first: str,
) -> None:
    """The contraction reads the row operand through a TMA descriptor, and
    a joined launch cannot read an aligned copy in its place. The key of a
    binding holds the operand's pointer residue: a call whose row operand
    starts four bytes into its storage gets another binding than an aligned
    call, whichever is bound first, and that binding has no choice and no
    seeds; the aligned one keeps the offer, and a second aligned call is
    served by it."""
    aligned = _args()
    a = aligned[0]
    late = torch.empty(4 + a.numel(), dtype=a.dtype)[4:].view(a.shape)
    assert late.data_ptr() % 16 == 4 and a.data_ptr() % 16 == 0
    kernel = _narrow(gathered_mxfp8)
    calls = {"aligned": aligned, "late": (late, *aligned[1:])}
    order = [first, "late" if first == "aligned" else "aligned"]
    bound = {name: kernel.bind(calls[name]) for name in order}
    assert bound["aligned"] is not bound["late"]
    again = torch.empty_like(a)
    assert again.data_ptr() % 16 == 0
    assert kernel.bind((again, *aligned[1:])) is bound["aligned"]
    state = companion_state_of(bound["late"].config_spec)
    assert state is not None and state.roots is None
    assert state.declined == companion_block_scaled.UNALIGNED_ROWS
    assert not companion_offered(bound["late"].config_spec)
    assert bound["late"].config_spec.cross_loop_pipeline is None
    assert companion_offered(bound["aligned"].config_spec)


@cpu_render
def test_a_consumer_with_a_row_base_is_not_offered_the_pipeline() -> None:
    """Nor the form that stores its rows from a row base.  The flat
    destination shows when the consumer is bound, as the K prefix does, so
    the kernel gets no choice and no seeds."""
    bound = _settings(_row_base_fn)._bind_isolated(
        (*_args(), torch.empty(2, dtype=torch.int64))
    )
    state = companion_state_of(bound.config_spec)
    assert state is not None and state.roots is None
    assert state.declined is not None
    assert "stores its rows from a row base" in state.declined
    assert not companion_offered(bound.config_spec)


@cpu_render
def test_the_join_refuses_a_row_base_of_the_consumers_plan(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The join asks the consumer's plan for the row base again.  With the
    offer's rule taken away the kernel is offered the pipeline, and the join
    refuses the config that names it by name, where the template would
    assert on a device."""
    monkeypatch.setattr(
        companion_block_scaled,
        "block_scaled_refusal",
        lambda *_positional, **_named: None,
    )
    bound = _settings(_row_base_fn)._bind_isolated(
        (*_args(), torch.empty(2, dtype=torch.int64))
    )
    assert companion_offered(bound.config_spec)
    with pytest.raises(
        exc.BackendUnsupported, match="contracts a K prefix or stores its rows"
    ):
        bound.to_code(gathered_mxfp8_config(K // 4))


def _caller_out_fn(
    a: torch.Tensor,
    b: torch.Tensor,
    sa: torch.Tensor,
    sb: torch.Tensor,
    edges: torch.Tensor,
    ptrs: torch.Tensor,
    row_like: torch.Tensor,
    out: torch.Tensor,
) -> torch.Tensor:
    """``gathered_mxfp8`` storing its products into the caller's tensor: an
    address of ``ptrs`` may name rows of it."""
    batches, rows, k = a.shape
    groups = k // 32
    words = a.view(torch.int32)
    flat = words.view(batches * rows, k // 4)
    for r, lane in hl.tile([batches * rows, k // 4], block_size=[1, None]):
        row = r.begin
        address = hl.load(ptrs, [row])
        source = hl.stacktensor_like(row_like, address.to(torch.uint64))
        word = hl.load(source, [lane], extra_mask=address != 0)
        hl.store(flat, [row, lane], word)
    hl.barrier()
    for batch, m, n in hl.tile((batches, rows, b.size(1)), block_size=(1, None, None)):
        e = batch.begin
        g = hl.arange(groups)
        left = sa[e, _offset(m.index[:, None], g[None, :], groups)]
        right = sb[e, _offset(n.index[:, None], g[None, :], groups)]
        acc = hl.dot_scaled(a[e, m, :], left, "e4m3", b[e, n, :].T, right, "e4m3")
        live = (m.index < edges[e + 1] - edges[e])[:, None]
        hl.store(out, [e, m, n], acc.to(torch.bfloat16), extra_mask=live)
    return out


@cpu_render
def test_a_launch_that_needs_the_alias_guard_is_not_offered_the_pipeline() -> None:
    """The mover reads at addresses it loads and the contraction stores into
    the caller's storage: the source order has the mover read first, which a
    launch of both keeps only behind the alias guard.  The guard's barriers
    need a grid that is resident at once; this template does not promise
    one, so the kernel keeps its two launches."""
    out = torch.empty(E, M, COLUMNS, dtype=torch.bfloat16)
    bound = _settings(_caller_out_fn)._bind_isolated((*_args(), out))
    state = companion_state_of(bound.config_spec)
    assert state is not None
    (guard,) = state.facts.addresses
    assert (guard.table, guard.stored) == ("ptrs", ((1, "out", out.numel() * 2),))
    assert state.roots is None and not companion_offered(bound.config_spec)
    assert state.declined is not None and "alias guard" in state.declined


def _both_operands_fn(
    a: torch.Tensor,
    sa: torch.Tensor,
    edges: torch.Tensor,
    ptrs: torch.Tensor,
    row_like: torch.Tensor,
) -> torch.Tensor:
    """The rows of ``a`` contracted with themselves behind their mover."""
    batches, rows, k = a.shape
    groups = k // 32
    out = torch.empty((batches, rows, rows), dtype=torch.bfloat16, device=a.device)
    words = a.view(torch.int32)
    flat = words.view(batches * rows, k // 4)
    for r, lane in hl.tile([batches * rows, k // 4], block_size=[1, None]):
        row = r.begin
        address = hl.load(ptrs, [row])
        source = hl.stacktensor_like(row_like, address.to(torch.uint64))
        word = hl.load(source, [lane], extra_mask=address != 0)
        hl.store(flat, [row, lane], word)
    hl.barrier()
    for batch, m, n in hl.tile((batches, rows, rows), block_size=(1, None, None)):
        e = batch.begin
        g = hl.arange(groups)
        left = sa[e, _offset(m.index[:, None], g[None, :], groups)]
        right = sa[e, _offset(n.index[:, None], g[None, :], groups)]
        acc = hl.dot_scaled(a[e, m, :], left, "e4m3", a[e, n, :].T, right, "e4m3")
        live = (m.index < edges[e + 1] - edges[e])[:, None]
        hl.store(out, [e, m, n], acc.to(torch.bfloat16), extra_mask=live)
    return out


@cpu_render
def test_the_moved_tensor_as_both_operands_is_not_offered_the_pipeline() -> None:
    """``a`` against itself is one tensor that reads the moved allocation, at
    two loads.  A tile off the diagonal would wait for its rows of the row
    operand while the load warp reads other rows as the column operand."""
    a, _, sa, _, edges, _, row_like = gathered_mxfp8_operands("cpu", e=2, m=128, k=K)[
        :-1
    ]
    args = (a, sa, edges, torch.empty(2 * 128, dtype=torch.int64), row_like)
    bound = _settings(_both_operands_fn)._bind_isolated(args)
    state = companion_state_of(bound.config_spec)
    assert state is not None
    (rows,) = state.facts.rows
    assert (rows.readers, rows.loads) == ((("a", 0),), 2)
    assert state.roots is None and not companion_offered(bound.config_spec)
    assert state.declined is not None
    assert "2 loads of the tensor the producers store as 'flat'" in state.declined


def _borrowed_names_fn(
    a: torch.Tensor,
    companion_arg_0: torch.Tensor,
    sa: torch.Tensor,
    sb: torch.Tensor,
    companion_state: torch.Tensor,
    ptrs: torch.Tensor,
    row_like: torch.Tensor,
) -> torch.Tensor:
    """``gathered_mxfp8`` whose column operand and edges bear the names the
    join gives the parameters it appends."""
    batches, rows, k = a.shape
    groups = k // 32
    columns = companion_arg_0.size(1)
    out = torch.empty((batches, rows, columns), dtype=torch.bfloat16, device=a.device)
    words = a.view(torch.int32)
    flat = words.view(batches * rows, k // 4)
    for r, lane in hl.tile([batches * rows, k // 4], block_size=[1, None]):
        row = r.begin
        address = hl.load(ptrs, [row])
        source = hl.stacktensor_like(row_like, address.to(torch.uint64))
        word = hl.load(source, [lane], extra_mask=address != 0)
        hl.store(flat, [row, lane], word)
    hl.barrier()
    for batch, m, n in hl.tile((batches, rows, columns), block_size=(1, None, None)):
        e = batch.begin
        g = hl.arange(groups)
        left = sa[e, _offset(m.index[:, None], g[None, :], groups)]
        right = sb[e, _offset(n.index[:, None], g[None, :], groups)]
        rhs = companion_arg_0[e, n, :].T
        acc = hl.dot_scaled(a[e, m, :], left, "e4m3", rhs, right, "e4m3")
        live = (m.index < companion_state[e + 1] - companion_state[e])[:, None]
        hl.store(out, [e, m, n], acc.to(torch.bfloat16), extra_mask=live)
    return out


@cpu_render
def test_a_kernel_with_names_of_the_join_is_not_offered_the_pipeline() -> None:
    """The stub takes the mover's arguments and the launch state behind the
    consumer's own parameters, as ``companion_arg_N`` and ``companion_state``:
    with a parameter of the kernel under one of those names the joined module
    was a ``SyntaxError`` (duplicate argument) when it was loaded.  The facts
    decline a kernel that has a name of the join's
    (``companion_device.OWN_NAMES``), whatever the consumer."""
    bound = _settings(_borrowed_names_fn)._bind_isolated(_args())
    assert companion_state_of(bound.config_spec) is None
    assert not companion_offered(bound.config_spec)


def _own_operand_fn(
    b: torch.Tensor,
    sa: torch.Tensor,
    sb: torch.Tensor,
    edges: torch.Tensor,
    ptrs: torch.Tensor,
    row_like: torch.Tensor,
) -> torch.Tensor:
    """``gathered_mxfp8`` whose row operand is the kernel's own: the mover
    fills it through a view of other elements and the contraction loads the
    allocation."""
    batches, columns, k = b.shape
    rows = ptrs.size(0) // batches
    groups = k // 32
    a = torch.empty((batches, rows, k), dtype=torch.float8_e4m3fn, device=b.device)
    out = torch.empty((batches, rows, columns), dtype=torch.bfloat16, device=b.device)
    words = a.view(torch.int32)
    flat = words.view(batches * rows, k // 4)
    for r, lane in hl.tile([batches * rows, k // 4], block_size=[1, None]):
        row = r.begin
        address = hl.load(ptrs, [row])
        source = hl.stacktensor_like(row_like, address.to(torch.uint64))
        word = hl.load(source, [lane], extra_mask=address != 0)
        hl.store(flat, [row, lane], word)
    hl.barrier()
    for batch, m, n in hl.tile((batches, rows, columns), block_size=(1, None, None)):
        e = batch.begin
        g = hl.arange(groups)
        left = sa[e, _offset(m.index[:, None], g[None, :], groups)]
        right = sb[e, _offset(n.index[:, None], g[None, :], groups)]
        acc = hl.dot_scaled(a[e, m, :], left, "e4m3", b[e, n, :].T, right, "e4m3")
        live = (m.index < edges[e + 1] - edges[e])[:, None]
        hl.store(out, [e, m, n], acc.to(torch.bfloat16), extra_mask=live)
    return out


@cpu_render
def test_an_operand_the_kernel_allocates_is_not_offered_the_pipeline() -> None:
    """Each root is launched from a slice of the kernel that runs the prelude
    statements it reads.  The mover reaches the kernel's own ``a`` through
    ``flat`` and the contraction by its name: two slices, two allocations,
    and the contraction would read rows nothing wrote.  The facts own a
    prelude allocation by its storage, so this kernel has no pipeline."""
    _, b, sa, sb, edges, ptrs, row_like = _args()
    bound = _settings(_own_operand_fn)._bind_isolated(
        (b, sa, sb, edges, ptrs, row_like)
    )
    assert companion_state_of(bound.config_spec) is None
    assert not companion_offered(bound.config_spec)


def _overlapping_rows_fn(
    a: torch.Tensor,
    b: torch.Tensor,
    sa: torch.Tensor,
    sb: torch.Tensor,
    edges: torch.Tensor,
    ptrs: torch.Tensor,
    row_like: torch.Tensor,
) -> torch.Tensor:
    """``gathered_mxfp8`` whose mover stores through a view of overlapping
    rows, each one row of the operand and the next: task ``r`` writes the
    second half of its row, which is the operand's row ``r + 1``."""
    batches, rows, k = a.shape
    groups = k // 32
    out = torch.empty((batches, rows, b.size(1)), dtype=torch.bfloat16, device=a.device)
    words = a.view(torch.int32)
    flat = words.view(batches * rows, k // 4)
    pairs = flat.as_strided((batches * rows - 1, 2, k // 4), (k // 4, k // 4, 1))
    for r, lane in hl.tile([batches * rows - 1, k // 4], block_size=[1, None]):
        row = r.begin
        address = hl.load(ptrs, [row])
        source = hl.stacktensor_like(row_like, address.to(torch.uint64))
        word = hl.load(source, [lane], extra_mask=address != 0)
        hl.store(pairs, [row, 1, lane], word)
    hl.barrier()
    for batch, m, n in hl.tile((batches, rows, b.size(1)), block_size=(1, None, None)):
        e = batch.begin
        g = hl.arange(groups)
        left = sa[e, _offset(m.index[:, None], g[None, :], groups)]
        right = sb[e, _offset(n.index[:, None], g[None, :], groups)]
        acc = hl.dot_scaled(a[e, m, :], left, "e4m3", b[e, n, :].T, right, "e4m3")
        live = (m.index < edges[e + 1] - edges[e])[:, None]
        hl.store(out, [e, m, n], acc.to(torch.bfloat16), extra_mask=live)
    return out


@cpu_render
def test_a_mover_of_overlapping_rows_is_not_offered_the_pipeline() -> None:
    """A wait counts the tasks below a row.  The stores take their leading
    coordinate from the task, and the leading stride is a row of the operand,
    but a row of this view spans two: the tickets say nothing about the row a
    tile reads.  The facts call the tensor written by row only where its rows
    share no byte."""
    bound = _settings(_overlapping_rows_fn)._bind_isolated(_args())
    state = companion_state_of(bound.config_spec)
    assert state is not None
    ((shared,),) = (producer.shared for producer in state.facts.producers)
    (rows,) = state.facts.rows
    assert (shared.name, shared.by_row, rows.row_bytes) == ("pairs", False, K)
    assert state.roots is None and not companion_offered(bound.config_spec)
    assert state.declined is not None
    assert "does not write one row of 'pairs'" in state.declined


def _column_mover_fn(
    a: torch.Tensor,
    b: torch.Tensor,
    sa: torch.Tensor,
    sb: torch.Tensor,
    edges: torch.Tensor,
    ptrs: torch.Tensor,
    row_like: torch.Tensor,
) -> torch.Tensor:
    """``gathered_mxfp8`` whose mover writes the rows of the column operand."""
    batches, rows, k = a.shape
    columns = b.size(1)
    groups = k // 32
    out = torch.empty((batches, rows, columns), dtype=torch.bfloat16, device=a.device)
    words = b.view(torch.int32)
    flat = words.view(batches * columns, k // 4)
    for r, lane in hl.tile([batches * columns, k // 4], block_size=[1, None]):
        row = r.begin
        address = hl.load(ptrs, [row])
        source = hl.stacktensor_like(row_like, address.to(torch.uint64))
        word = hl.load(source, [lane], extra_mask=address != 0)
        hl.store(flat, [row, lane], word)
    hl.barrier()
    for batch, m, n in hl.tile((batches, rows, columns), block_size=(1, None, None)):
        e = batch.begin
        g = hl.arange(groups)
        left = sa[e, _offset(m.index[:, None], g[None, :], groups)]
        right = sb[e, _offset(n.index[:, None], g[None, :], groups)]
        acc = hl.dot_scaled(a[e, m, :], left, "e4m3", b[e, n, :].T, right, "e4m3")
        live = (m.index < edges[e + 1] - edges[e])[:, None]
        hl.store(out, [e, m, n], acc.to(torch.bfloat16), extra_mask=live)
    return out


@cpu_render
def test_a_mover_of_the_column_operand_is_not_offered_the_pipeline() -> None:
    """A tile waits for the rows of its row operand.  With as many columns
    as rows the mover's tasks count like the operand's rows and one tensor
    reads the allocation at one load; which operand it is shows in the
    binding too, so the kernel gets no choice and no seeds."""
    a, b, sa, sb, edges, _, row_like = gathered_mxfp8_operands(
        "cpu", e=E, m=COLUMNS, k=K, columns=COLUMNS
    )[:-1]
    args = (a, b, sa, sb, edges, torch.empty(E * COLUMNS, dtype=torch.int64), row_like)
    bound = _settings(_column_mover_fn)._bind_isolated(args)
    state = companion_state_of(bound.config_spec)
    assert state is not None and state.facts.tasks == E * COLUMNS
    assert state.facts.rows == (
        CompanionRows("flat", row_bytes=K, row_offset=0, readers=(("b", 0),)),
    )
    assert state.roots is None and not companion_offered(bound.config_spec)
    assert state.declined is not None
    assert "row operand does not read 'flat' one producer task" in state.declined


def _storage_offset_fn(
    a: torch.Tensor,
    b: torch.Tensor,
    sa: torch.Tensor,
    sb: torch.Tensor,
    edges: torch.Tensor,
    ptrs: torch.Tensor,
    row_like: torch.Tensor,
) -> torch.Tensor:
    """``gathered_mxfp8`` whose mover stores through a view placed at the
    start of the operand's storage."""
    batches, rows, k = a.shape
    groups = k // 32
    out = torch.empty((batches, rows, b.size(1)), dtype=torch.bfloat16, device=a.device)
    words = a.view(torch.int32)
    flat = words.as_strided((batches * rows, k // 4), (k // 4, 1), storage_offset=0)
    for r, lane in hl.tile([batches * rows, k // 4], block_size=[1, None]):
        row = r.begin
        address = hl.load(ptrs, [row])
        source = hl.stacktensor_like(row_like, address.to(torch.uint64))
        word = hl.load(source, [lane], extra_mask=address != 0)
        hl.store(flat, [row, lane], word)
    hl.barrier()
    for batch, m, n in hl.tile((batches, rows, b.size(1)), block_size=(1, None, None)):
        e = batch.begin
        g = hl.arange(groups)
        left = sa[e, _offset(m.index[:, None], g[None, :], groups)]
        right = sb[e, _offset(n.index[:, None], g[None, :], groups)]
        acc = hl.dot_scaled(a[e, m, :], left, "e4m3", b[e, n, :].T, right, "e4m3")
        live = (m.index < edges[e + 1] - edges[e])[:, None]
        hl.store(out, [e, m, n], acc.to(torch.bfloat16), extra_mask=live)
    return out


def _strided_fn(
    a: torch.Tensor,
    b: torch.Tensor,
    sa: torch.Tensor,
    sb: torch.Tensor,
    edges: torch.Tensor,
    ptrs: torch.Tensor,
    row_like: torch.Tensor,
) -> torch.Tensor:
    """``_storage_offset_fn`` without the offset: the view starts where the
    operand does."""
    batches, rows, k = a.shape
    groups = k // 32
    out = torch.empty((batches, rows, b.size(1)), dtype=torch.bfloat16, device=a.device)
    words = a.view(torch.int32)
    flat = words.as_strided((batches * rows, k // 4), (k // 4, 1))
    for r, lane in hl.tile([batches * rows, k // 4], block_size=[1, None]):
        row = r.begin
        address = hl.load(ptrs, [row])
        source = hl.stacktensor_like(row_like, address.to(torch.uint64))
        word = hl.load(source, [lane], extra_mask=address != 0)
        hl.store(flat, [row, lane], word)
    hl.barrier()
    for batch, m, n in hl.tile((batches, rows, b.size(1)), block_size=(1, None, None)):
        e = batch.begin
        g = hl.arange(groups)
        left = sa[e, _offset(m.index[:, None], g[None, :], groups)]
        right = sb[e, _offset(n.index[:, None], g[None, :], groups)]
        acc = hl.dot_scaled(a[e, m, :], left, "e4m3", b[e, n, :].T, right, "e4m3")
        live = (m.index < edges[e + 1] - edges[e])[:, None]
        hl.store(out, [e, m, n], acc.to(torch.bfloat16), extra_mask=live)
    return out


@cpu_render
def test_a_mover_placed_by_a_storage_offset_is_not_offered_the_pipeline() -> None:
    """The mover stores words, the contraction reads bytes: two tensors of
    one allocation, and row ``r`` of one is row ``r`` of the other where both
    start at one byte.  A view starts with the argument it views in every
    launch.  ``as_strided`` with a storage offset names a place in the
    storage instead, and the binding's key holds no argument's storage
    offset (the trace's argument starts at zero): with the operand 128 rows
    inside its storage, row ``i`` of the operand would be task ``i + 128``.
    The facts give such a tensor no offset and the kernel keeps its two
    launches; without the offset the view is as good as ``view``."""
    bound = _settings(_storage_offset_fn)._bind_isolated(_args())
    state = companion_state_of(bound.config_spec)
    assert state is not None
    assert state.facts.rows == (
        CompanionRows("flat", row_bytes=K, row_offset=None, readers=(("a", 0),)),
    )
    assert state.roots is None and not companion_offered(bound.config_spec)
    assert state.declined is not None
    assert "is not proven to start where the producers' rows of 'flat'" in (
        state.declined
    )

    bound = _settings(_strided_fn)._bind_isolated(_args())
    state = companion_state_of(bound.config_spec)
    assert state is not None and state.declined is None
    assert state.facts.rows == (
        CompanionRows("flat", row_bytes=K, row_offset=0, readers=(("a", 0),)),
    )
    assert state.roots is not None and companion_offered(bound.config_spec)


@pytest.mark.parametrize(
    ("view", "placed"),
    [
        ("words.view(tasks, width)", True),
        ("words.as_strided((tasks, width), (width, 1))", True),
        ("words.as_strided((tasks, width), (width, 1), 0)", False),
        ("words.as_strided((tasks, width), (width, 1), storage_offset=0)", False),
        ("words.as_strided(*layout)", False),
        ("words.as_strided((tasks, width), (width, 1), **place)", False),
    ],
)
def test_a_storage_offset_in_any_spelling_leaves_a_tensor_unplaced(
    view: str, placed: bool
) -> None:
    """What the facts read of the prelude: an ``as_strided`` that may take a
    storage offset, however it is passed, and every view of its result."""
    prelude = ast.parse(
        f"words = a.view(torch.int32)\nflat = {view}\nrows = flat.view(tasks, width)"
    ).body
    assert _unplaced(prelude) == (set() if placed else {"flat", "rows"})


def _scale_mover_fn(
    a: torch.Tensor,
    b: torch.Tensor,
    sa: torch.Tensor,
    sb: torch.Tensor,
    edges: torch.Tensor,
    source: torch.Tensor,
    codes: torch.Tensor,
) -> torch.Tensor:
    """``moved_mxfp8`` whose second mover writes the scales of the
    contraction's row operand: a second tensor the contraction reads."""
    batches, rows, k = a.shape
    groups = k // 32
    out = torch.empty((batches, rows, b.size(1)), dtype=torch.bfloat16, device=a.device)
    words = a.view(torch.int32)
    flat = words.view(batches * rows, k // 4)
    atoms = sa.view(batches * rows, sa.size(1) // rows)
    for r, lane in hl.tile([batches * rows, k // 4], block_size=[1, None]):
        row = r.begin
        hl.store(flat, [row, lane], hl.load(source, [row, lane]))
    for r, lane in hl.tile([batches * rows, atoms.size(1)], block_size=[1, None]):
        row = r.begin
        hl.store(atoms, [row, lane], hl.load(codes, [row, lane]))
    hl.barrier()
    for batch, m, n in hl.tile((batches, rows, b.size(1)), block_size=(1, None, None)):
        e = batch.begin
        g = hl.arange(groups)
        left = sa[e, _offset(m.index[:, None], g[None, :], groups)]
        right = sb[e, _offset(n.index[:, None], g[None, :], groups)]
        acc = hl.dot_scaled(a[e, m, :], left, "e4m3", b[e, n, :].T, right, "e4m3")
        live = (m.index < edges[e + 1] - edges[e])[:, None]
        hl.store(out, [e, m, n], acc.to(torch.bfloat16), extra_mask=live)
    return out


# Whole atoms of rows: the scale mover's view of the atoms by row is dense.
_ROWS = 128


def _movers() -> tuple[BoundKernel[Any], tuple[torch.Tensor, ...], helion.Config]:
    """``moved_mxfp8`` bound, its arguments and its config as one launch."""
    args = moved_mxfp8_operands("cpu", e=E, m=_ROWS, k=K)
    return moved_mxfp8._bind_isolated(args), args, moved_mxfp8_config(K // 4, 32)


@cpu_render
def test_a_second_mover_shares_the_tickets() -> None:
    """Two movers on the template's companion warps: a warp runs each
    mover's task of a row it claims, the contraction waits for its operand's
    rows and reads nothing of the second mover."""
    bound, _, config = _movers()
    state = companion_state_of(bound.config_spec)
    assert state is not None and state.roots is not None and state.declined is None
    assert [mover.shared for mover in state.facts.producers] == [
        (CompanionShared("flat", by_row=True),),
        (),
    ]
    assert state.facts.rows == (
        CompanionRows("flat", row_bytes=K, row_offset=0, readers=(("a", 0),)),
    )
    (joined,) = stage_sources(bound.to_code(config))
    (plan,) = wrapper_plans(joined)
    companion = plan["companion"]
    # The contraction's seven operands, each mover's two, the state.
    assert (companion["args"], companion["state"]) == ((7, 8, 9, 10), 11)
    functions = _functions(companion["module"])
    role = ast.unparse(functions["role"])
    task = companion_device.PRODUCER_TASK
    first, second = (companion_device.producer_module(index) for index in range(2))
    calls = [
        f"{module}.{task}(companion_task, companion_addr, {arguments})"
        for module, arguments in (
            (first, "companion_arg_0, companion_arg_1"),
            (second, "companion_arg_2, companion_arg_3"),
        )
    ]
    # Both tasks of a row, the operand's first, ahead of the count the
    # ticket's rows are published by (the claim is an add too, in front).
    assert role.index("atomic_add") < role.index(calls[0]) < role.index(calls[1])
    assert role.index(calls[1]) < role.rindex("atomic_add")
    entry = ast.unparse(_functions(joined)[ENTRY])
    name = moved_mxfp8.name
    assert f"({first}.{name}, {second}.{name})" in entry


@cpu_render
def test_a_second_tensor_of_the_movers_is_refused() -> None:
    """The contraction waits for the rows of its row operand: a mover of
    another tensor it reads has no wait, and the pipeline is not offered."""
    a, b, sa, sb, edges, _, _ = gathered_mxfp8_operands("cpu", e=E, m=_ROWS, k=K)[:-1]
    width = sa.size(1) // _ROWS
    args = (
        a,
        b,
        sa,
        sb,
        edges,
        torch.empty(E * _ROWS, K // 4, dtype=torch.int32),
        torch.empty(E * _ROWS, width, dtype=sa.dtype),
    )
    kernel = helion.kernel(
        _scale_mover_fn, backend="cute", static_shapes=True, autotune_effort="none"
    )
    bound = kernel._bind_isolated(args)
    state = companion_state_of(bound.config_spec)
    assert state is not None and state.roots is None
    assert state.declined == (
        "a batched block-scaled contraction waits for the rows of one tensor, "
        "and this one reads 2 the producers write"
    )
    fragment = bound.config_spec.cross_loop_pipeline
    assert fragment is None or "companion" not in fragment.choices


@cpu_render
@pytest.mark.parametrize(
    ("teams", "warps"), [(1, 1), (1, 2), (2, 2), (3, 2), (4, 2)], ids=str
)
def test_template_adds_the_companion_warps_behind_its_teams(
    teams: int, warps: int
) -> None:
    pytest.importorskip("cutlass")
    from helion._compiler.cute.block_scaled_runtime import Sm100BlockScaledGemm

    def consumer(companion: tuple[int, object] | None) -> Any:
        import cutlass

        return Sm100BlockScaledGemm(
            M,
            256,
            K,
            256,
            128,
            2,
            1,
            True,
            148,
            (cutlass.BFloat16,),
            operand_format="mxfp8",
            block_scaled_batch_size=E,
            row_prefix_indices=(1, 0),
            fused=dict.fromkeys(("lhs", "rhs"), ("direct", K)),
            epilogue_teams=teams,
            companion=companion,
        )

    alone, joined = consumer(None), consumer((warps, object()))
    assert alone.threads == alone.consumer_threads == 192 + 128 * (teams - 1)
    assert joined.consumer_threads == alone.threads
    assert joined.threads == alone.threads + 32 * warps
    # Whole 128-thread groups of registers: the consumer's share is unchanged.
    assert -(-joined.threads // 128) == -(-alone.threads // 128)


@pytest.mark.slow
@cpu_render_native
@pytest.mark.parametrize(
    ("form", "overrides"),
    [
        ("plain", {}),
        (
            "gate",
            {
                "cute_scaled_tile_n": 128,
                "cute_scaled_epilogue_teams": 2,
                "cute_scaled_persistent": "pooled",
            },
        ),
    ],
    ids=["plain", "gate-teams-pooled"],
)
def test_joined_entry_compiles_for_the_device(
    form: str, overrides: dict[str, object]
) -> None:
    """The template with the companion warps, the wait and the mover's task
    through the SDK's compiler for SM103, without a device."""
    code = _bind(_KERNELS[form]).to_code(
        gathered_mxfp8_config(K // 4, **(_GATE if form == "gate" else {}), **overrides)
    )
    (plan,) = wrapper_plans(stage_sources(code)[0])
    assert "tcgen05" in _device_ir(plan, _schema(plan, form))


@pytest.mark.slow
@cpu_render_native
def test_joined_entry_of_two_movers_compiles_for_the_device() -> None:
    """The companion role that runs two movers' tasks of a row, through the
    SDK's compiler."""
    bound, args, config = _movers()
    (plan,) = wrapper_plans(stage_sources(bound.to_code(config))[0])
    a, b, sa, sb, edges, source, extra, saved = args
    roles = {
        "lhs": a,
        "rhs": b,
        "lhs_scale": sa,
        "rhs_scale": sb,
        "row_prefix": edges,
        "out": torch.empty(E, _ROWS, COLUMNS, dtype=torch.bfloat16),
    }
    # Each mover's two tensors have one shape: their order does not show.
    movers = (source, source, extra, saved)
    assert "tcgen05" in _device_ir(plan, _schema_of(plan, roles, movers))


def _device_ir(plan: dict[str, Any], schema: list[tuple[object, ...]]) -> str:
    """The joined entry of ``plan`` compiled for SM103 with fake operands of
    ``schema``: its IR."""
    cutlass = pytest.importorskip("cutlass")
    cute = pytest.importorskip("cutlass.cute")
    dsl = pytest.importorskip("cutlass.cutlass_dsl")
    driver = pytest.importorskip("cuda.bindings.driver")
    dtypes = {
        "torch.bfloat16": cutlass.BFloat16,
        "torch.uint8": cutlass.Uint8,
        "torch.int32": cutlass.Int32,
        "torch.int64": cutlass.Int64,
        "torch.float8_e4m3fn": cutlass.Float8E4M3FN,
    }

    def fake(index: int) -> object:
        _, dtype, _, shape, strides, _ = schema[index]
        return cute.runtime.make_fake_tensor(
            dtypes[dtype], shape, strides, assumed_align=16
        )

    roles = ["lhs", "rhs", "lhs_scale", "rhs_scale"]
    operands = [fake(plan[role + "_idx"]) for role in roles]
    operands += [
        cute.runtime.make_fake_tensor(cutlass.Uint8, (1,), (1,), assumed_align=16),
        fake(plan["out_idx"]),
        cutlass.Float32(1.0),
        driver.CUstream(0),
        fake(plan["row_prefix_idx"]),
    ]
    if "window_codes_idx" in plan:
        operands.append(fake(plan["window_codes_idx"]))
    companion = plan["companion"]
    operands.append(tuple(fake(i) for i in (companion["state"], *companion["args"])))
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("CUTE_DSL_ARCH", "sm_103a")
        # The DSL read CUTE_DSL_ARCH when it was imported: set afterwards, the
        # variable leaves the architecture to a getter that asks the CUDA
        # driver, over a minute without a device on a busy machine.  Set the
        # getter's backing field as well.
        patch.setattr(dsl.CuTeDSL._get_dsl().envar, "_arch", "sm_103a")
        compiled = cute.compile(
            make_block_scaled_entry(plan), *operands, no_jit_engine=True, no_cache=True
        )
    return str(compiled.ir_module)
