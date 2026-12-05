"""What CuTe compiles for an output argument that lies in the memory of an
operand.

One tile of the kernel below holds every row and column of the only group
that has rows, so every load and store that share bytes belong to that tile
and the call has one answer: the tile contracts the weights it found.  A
grouped worklist runs that tile as several work items, each with a store of
its own; these tests hold, without a device, what its bind and its launch do
about an output in the weights' memory."""

from __future__ import annotations

import functools
from types import SimpleNamespace
from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest
import torch

import helion
from helion import exc
from helion._compat import supports_torch_compile_template_lowering
from helion._compiler.runtime_tensor_guards import tensors_have_proven_disjoint_storage
from helion._testing.cute_codegen import cpu_target
from helion._testing.cute_codegen import require_cute_codegen
from helion._testing.cute_dense_tcgen05 import wrapper_plans
import helion.language as hl
from helion.runtime.cute.host_wrappers.mma_dag import mma_dag_alias_guard

if TYPE_CHECKING:
    from helion.runtime.kernel import BoundKernel

pytestmark = pytest.mark.cpu_only

ROWS, COLUMNS, REDUCTION = 256, 128, 2048
ARGUMENTS = ("a", "weight", "offsets", "out")
# The tensor arguments of the device kernel, in the order of a launch.
LAUNCH_ORDER = ("offsets", "a", "weight", "out")
# The wrapper plans of a grouped worklist without the launch guard, by kind,
# and the guard's plan over the four arguments, the output the stored one.
WORKLIST_PLANS = [
    "tcgen05_grouped_static_persistent",
    "tcgen05_ab_tma",
    "tcgen05_d_tma",
]
ALIAS_PLAN: dict[str, object] = {
    "kind": "helion_mma_dag_alias",
    "family": "grouped worklist",
    "tensor_names": list(ARGUMENTS),
    "stored": [False, False, False, True],
    "tensor_idx": [LAUNCH_ORDER.index(name) for name in ARGUMENTS],
}
REFUSAL = "grouped worklist arguments 'weight' and 'out' alias"


# The kernel states its index type and that its heuristics run, so that
# neither ``HELION_INDEX_DTYPE`` nor ``HELION_DISABLE_AUTOTUNER_HEURISTICS``
# chooses another default config for it.
@helion.kernel(
    backend="cute",
    static_shapes=True,
    fast_math=False,
    index_dtype=torch.int32,
    disable_autotuner_heuristics=False,
)
def _contract(
    a: torch.Tensor, weight: torch.Tensor, offsets: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    """out[offsets[g] + m] = a[offsets[g] + m] @ weight[g].T, rounded: one
    256-row tile of the source for a group of 256 rows, which reads its
    operands ahead of its store."""
    groups, width, reduction = weight.shape
    bm = hl.register_block_size(256)
    bn = hl.register_block_size(128)
    bk = hl.register_block_size(64)
    for group, tm, tn in hl.tile([groups, a.size(0), width], block_size=[1, bm, bn]):
        index = group.index.sum()
        start = offsets[index]
        size = offsets[index + 1] - start
        row = start + tm.index
        active = tm.index < size
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(reduction, block_size=bk):
            x = hl.load(a, [row, tk], extra_mask=active[:, None])
            acc = torch.addmm(acc, x, weight[index, tn, tk].T)
        hl.store(out, [row, tn], acc.to(out.dtype), extra_mask=active[:, None])
    return out


@helion.kernel(
    backend="cute",
    static_shapes=True,
    fast_math=False,
    index_dtype=torch.int32,
    disable_autotuner_heuristics=False,
)
def _contract_into_a_view(
    a: torch.Tensor, weight: torch.Tensor, offsets: torch.Tensor, table: torch.Tensor
) -> torch.Tensor:
    """``_contract`` with its output a host view of an argument, the first
    256 rows of ``table``."""
    out = table[:256]
    groups, width, reduction = weight.shape
    bm = hl.register_block_size(256)
    bn = hl.register_block_size(128)
    bk = hl.register_block_size(64)
    for group, tm, tn in hl.tile([groups, a.size(0), width], block_size=[1, bm, bn]):
        index = group.index.sum()
        start = offsets[index]
        size = offsets[index + 1] - start
        row = start + tm.index
        active = tm.index < size
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(reduction, block_size=bk):
            x = hl.load(a, [row, tk], extra_mask=active[:, None])
            acc = torch.addmm(acc, x, weight[index, tn, tk].T)
        hl.store(out, [row, tn], acc.to(out.dtype), extra_mask=active[:, None])
    return out


@helion.kernel(
    backend="cute",
    static_shapes=True,
    fast_math=False,
    index_dtype=torch.int32,
    disable_autotuner_heuristics=False,
)
def _contract_in_place(
    a: torch.Tensor, weight: torch.Tensor, offsets: torch.Tensor
) -> torch.Tensor:
    """``_contract`` with its left operand as its output: one tensor that the
    kernel loads and stores."""
    groups, width, reduction = weight.shape
    bm = hl.register_block_size(256)
    bn = hl.register_block_size(128)
    bk = hl.register_block_size(64)
    for group, tm, tn in hl.tile([groups, a.size(0), width], block_size=[1, bm, bn]):
        index = group.index.sum()
        start = offsets[index]
        size = offsets[index + 1] - start
        row = start + tm.index
        active = tm.index < size
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(reduction, block_size=bk):
            x = hl.load(a, [row, tk], extra_mask=active[:, None])
            acc = torch.addmm(acc, x, weight[index, tn, tk].T)
        hl.store(a, [row, tn], acc.to(a.dtype), extra_mask=active[:, None])
    return a


@helion.kernel(
    backend="cute",
    static_shapes=True,
    fast_math=False,
    index_dtype=torch.int32,
    disable_autotuner_heuristics=False,
)
def _caller_worklist(
    a_packed: torch.Tensor,
    b_grouped: torch.Tensor,
    worklist: torch.Tensor,
    seen: torch.Tensor,
    lookup: torch.Tensor,
    position: torch.Tensor,
    form: hl.constexpr,
) -> torch.Tensor:
    """The caller-built worklist kernel of
    test/test_cute_grouped_worklist_runtime.py, a record of rows a group,
    in the ``form`` asked for: its product alone, or with one more access
    of a tensor that its tile loads."""
    m_total, k = a_packed.shape
    _groups, n, _k = b_grouped.shape
    block_m = hl.register_block_size(256)
    block_n = hl.register_block_size(128)
    block_k = hl.register_block_size(64, 128)
    if form in ("in place", "a row read ahead"):
        out = a_packed
    else:
        out = torch.empty([m_total, n], dtype=a_packed.dtype, device=a_packed.device)
    for work_tile, tile_m, tile_n in hl.tile(
        [worklist.size(0), 256, n], block_size=[1, block_m, block_n]
    ):
        work_id = work_tile.begin
        group_id = worklist[work_id, 0]
        start = worklist[work_id, 1]
        valid_m = worklist[work_id, 2]
        store_m = worklist[work_id, 3]
        local_m = tile_m.index
        row = start + local_m
        if form == "a row read ahead":
            seen[work_tile.id] = a_packed[256 * work_tile.id, 0]
        if form == "an index stored into":
            seen[work_tile.id] = lookup[position]
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k, block_size=block_k):
            a_block = hl.load(
                a_packed,
                [row, tile_k],
                extra_mask=(local_m < valid_m)[:, None],  # pyrefly: ignore[bad-index]
            )
            acc = torch.addmm(acc, a_block, b_grouped[group_id, tile_n, tile_k].T)
        hl.store(
            out,
            [row, tile_n],
            acc.to(out.dtype),
            extra_mask=(local_m < store_m)[:, None],  # pyrefly: ignore[bad-index]
        )
        if form == "a side store":
            b_grouped[work_tile.id, 0, 0] = 0
        if form == "a store under a second name":
            weights = b_grouped
            weights[work_tile.id, 0, 0] = 0
        if form == "an atomic update":
            hl.atomic_add(b_grouped, [work_tile.id, 0, 0], 1.0)
        if form == "an index stored into":
            position[()] = 1
    return out


@helion.kernel(
    backend="cute",
    static_shapes=True,
    fast_math=False,
    index_dtype=torch.int32,
    disable_autotuner_heuristics=False,
)
def _contract_into_a_branch(
    a: torch.Tensor,
    weight: torch.Tensor,
    offsets: torch.Tensor,
    given: torch.Tensor,
    fresh: bool,
) -> torch.Tensor:
    """``_contract`` with its output picked on the host: a tensor that the
    kernel allocates, or the argument ``given``."""
    out = torch.empty_like(given) if fresh else given
    groups, width, reduction = weight.shape
    bm = hl.register_block_size(256)
    bn = hl.register_block_size(128)
    bk = hl.register_block_size(64)
    for group, tm, tn in hl.tile([groups, a.size(0), width], block_size=[1, bm, bn]):
        index = group.index.sum()
        start = offsets[index]
        size = offsets[index + 1] - start
        row = start + tm.index
        active = tm.index < size
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(reduction, block_size=bk):
            x = hl.load(a, [row, tk], extra_mask=active[:, None])
            acc = torch.addmm(acc, x, weight[index, tn, tk].T)
        hl.store(out, [row, tn], acc.to(out.dtype), extra_mask=active[:, None])
    return out


def _host_call() -> None:
    """A function of the host code that the compiler does not know."""


@helion.kernel(
    backend="cute",
    static_shapes=True,
    fast_math=False,
    index_dtype=torch.int32,
    disable_autotuner_heuristics=False,
)
def _contract_behind_a_call(
    a: torch.Tensor, weight: torch.Tensor, offsets: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    """``_contract`` with a call of the host code ahead of the loop, which
    for all the compiler knows moves each of the four tensors."""
    _host_call()
    groups, width, reduction = weight.shape
    bm = hl.register_block_size(256)
    bn = hl.register_block_size(128)
    bk = hl.register_block_size(64)
    for group, tm, tn in hl.tile([groups, a.size(0), width], block_size=[1, bm, bn]):
        index = group.index.sum()
        start = offsets[index]
        size = offsets[index + 1] - start
        row = start + tm.index
        active = tm.index < size
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(reduction, block_size=bk):
            x = hl.load(a, [row, tk], extra_mask=active[:, None])
            acc = torch.addmm(acc, x, weight[index, tn, tk].T)
        hl.store(out, [row, tn], acc.to(out.dtype), extra_mask=active[:, None])
    return out


def _operands(output: str) -> tuple[torch.Tensor, ...]:
    """(a [256, K], weight [4, 128, K], offsets, out [256, 128]) with the
    first group holding all 256 rows.  The output is

    - ``"own"``: an allocation of its own;
    - ``"inside"``: the first 256 * 128 elements of the first group's
      weights, which the tile loads;
    - ``"unloaded"``: the first 256 * 128 elements of the second group's
      weights, a group without rows, which no tile loads;
    - ``"beside"``: the part of the weights' allocation behind the weights,
      whose bytes begin where theirs end."""
    bf16 = torch.bfloat16
    a = torch.empty([ROWS, REDUCTION], dtype=bf16)
    offsets = torch.tensor([0, ROWS, ROWS, ROWS, ROWS], dtype=torch.int64)
    elements = 4 * COLUMNS * REDUCTION
    if output == "beside":
        whole = torch.empty([elements + ROWS * COLUMNS], dtype=bf16)
        weight = whole[:elements].view(4, COLUMNS, REDUCTION)
        return a, weight, offsets, whole[elements:].view(ROWS, COLUMNS)
    weight = torch.empty([4, COLUMNS, REDUCTION], dtype=bf16)
    if output == "own":
        out = torch.empty([ROWS, COLUMNS], dtype=bf16)
    else:
        group = {"inside": 0, "unloaded": 1}[output]
        out = weight[group].flatten()[: ROWS * COLUMNS].view(ROWS, COLUMNS)
    return a, weight, offsets, out


def _launch(output: str) -> tuple[torch.Tensor, ...]:
    """The tensor arguments of a launch on ``_operands(output)``."""
    by_name = dict(zip(ARGUMENTS, _operands(output), strict=True))
    return tuple(by_name[name] for name in LAUNCH_ORDER)


@functools.cache
def _bound(output: str) -> BoundKernel:
    """``_contract`` bound on ``_operands(output)`` under the CPU target: one
    bind of each output for the module."""
    require_cute_codegen()
    with cpu_target():
        return _contract._bind_isolated(_operands(output))


@functools.cache
def _default_code(output: str) -> str:
    """The default config's code of ``_bound(output)``, rendered once."""
    bound = _bound(output)
    with cpu_target():
        return bound.to_code(
            bound.config_spec.default_config(), output_origin_lines=False
        )


def test_an_output_argument_in_the_weights_memory_carries_the_launch_guard() -> None:
    """The grouped worklist, as far as a process without a device sees it.

    A worklist runs the tile of the source as several work items (224 of the
    block's 256 rows, then the other 32): with the output in the weights'
    memory the second item would contract what the first stored.  The storage
    facts a binding is keyed with prove an output of its own apart from every
    argument the kernel loads, and that bind's code names no guard.  They do
    not prove an output in the weights' allocation apart from the weights,
    whichever of its bytes the output has: such a bind takes the worklist all
    the same, and its wrapper plans gain the launcher's alias guard over the
    four arguments, the output the stored one.  No other line differs."""
    apart = {}
    for output in ("own", "inside", "beside"):
        bound = _bound(output)
        a, weights, offsets, out = bound.fake_args
        with cpu_target(), bound.env, bound.host_function:
            apart[output] = [
                tensors_have_proven_disjoint_storage(bound.env, out, loaded)
                for loaded in (a, weights, offsets)
            ]
        config = bound.config_spec.default_config()
        assert config.config["tcgen05_grouped_mode"] == "worklist_nm"
        assert config.config["tcgen05_grouped_worklist_source_m_tile"] == 224
    assert apart["own"] == [True, True, True]
    assert apart["inside"] == apart["beside"] == [True, False, True]

    own = wrapper_plans(_default_code("own"))
    assert [plan["kind"] for plan in own] == WORKLIST_PLANS
    worklist, _, store = own
    assert worklist["worklist_metadata"] is True
    assert (worklist["m_size"], worklist["source_m_tile"]) == (ROWS, 224)
    # The device kernel's arguments are (offsets, a, weight, out).
    assert (worklist["lhs_idx"], worklist["rhs_idx"]) == (1, 2)
    assert store["d_idx"] == 3

    guarded = wrapper_plans(_default_code("inside"))
    assert guarded[0] == ALIAS_PLAN
    assert guarded[1:] == own
    assert _default_code("beside") == _default_code("inside")
    differing = [
        guarded_line
        for own_line, guarded_line in zip(
            _default_code("own").splitlines(),
            _default_code("inside").splitlines(),
            strict=True,
        )
        if own_line != guarded_line
    ]
    assert len(differing) == 1
    assert "._helion_cute_wrapper_plans = " in differing[0]


def test_the_launch_guard_refuses_an_output_that_shares_bytes_with_the_weights() -> (
    None
):
    """The guard that the launcher finds for those plans
    (``mma_dag_alias_guard``), on CPU tensors: the arguments' pointers are
    all that a launch adds to it.

    A call whose output shares bytes with the weights is refused, in the
    guard's words.  That includes an output in the weights of a group
    without rows, which no work item loads: the guard compares the
    arguments' spans, not the elements that a schedule reads.  An output of
    its own passes, and so does the part of the weights' allocation behind
    the weights, which the bind could not tell from the weights.  For the
    plans of the bind that proved its output apart the launcher finds no
    guard."""
    plans = wrapper_plans(_default_code("inside"))
    unguarded = SimpleNamespace(
        _helion_cute_wrapper_plans=wrapper_plans(_default_code("own"))
    )
    assert mma_dag_alias_guard(unguarded, _launch("own")) is None
    guard = mma_dag_alias_guard(
        SimpleNamespace(_helion_cute_wrapper_plans=plans), _launch("own")
    )
    assert guard is not None
    guard.check(_launch("own"))
    guard.check(_launch("beside"))
    for output in ("inside", "unloaded"):
        with pytest.raises(exc.BackendUnsupported, match=REFUSAL):
            guard.check(_launch(output))
    # The refusal names the kernel family that the plan states; a plan that
    # states none is one of the MMA DAG family, whose guard this is.
    unnamed = [{key: plan[key] for key in plan if key != "family"} for plan in plans]
    guard = mma_dag_alias_guard(
        SimpleNamespace(_helion_cute_wrapper_plans=unnamed), _launch("own")
    )
    assert guard is not None
    with pytest.raises(exc.BackendUnsupported, match="cute_mma_dag arguments"):
        guard.check(_launch("inside"))


def test_an_output_that_is_a_host_view_of_an_argument_carries_the_guard_too() -> None:
    """The stored tensor need not be an argument itself.

    A host view of an argument lies in the caller's memory as the argument
    does, and the launch receives the view: where the bind does not prove it
    apart from the weights, the plan names it as the stored argument.  Over
    a table of its own the same kernel's plans name no guard."""
    require_cute_codegen()
    a, weight, offsets, _ = _operands("own")
    tables = {
        "own": torch.empty([2 * ROWS, COLUMNS], dtype=a.dtype),
        "inside": weight[0].flatten()[: 2 * ROWS * COLUMNS].view(2 * ROWS, COLUMNS),
    }
    plans = {}
    for output, table in tables.items():
        with cpu_target():
            bound = _contract_into_a_view._bind_isolated((a, weight, offsets, table))
            code = bound.to_code(
                bound.config_spec.default_config(), output_origin_lines=False
            )
        plans[output] = wrapper_plans(code)
    assert [plan["kind"] for plan in plans["own"]] == WORKLIST_PLANS
    # The device kernel's arguments are (offsets, a, weight, out): the view,
    # not the table it is taken from.
    assert plans["inside"][0] == ALIAS_PLAN
    assert plans["inside"][1:] == plans["own"]


def test_an_output_that_a_host_branch_picks_carries_the_guard() -> None:
    """The stored tensor may be one of several that the host picks at a call.

    A bind does not know which: the tensor has the origins of every branch,
    here a tensor that the kernel allocates and the argument.  With the
    argument in the weights' memory it is not proved apart from the weights,
    and the plans name it as the stored argument: the launch that receives a
    tensor with memory of its own passes the guard, the launch that receives
    the argument is refused.  With an argument of its own every origin is
    proved apart, and the bind's plans name no guard."""
    require_cute_codegen()
    plans = {}
    for output in ("own", "inside"):
        with cpu_target():
            bound = _contract_into_a_branch._bind_isolated((*_operands(output), False))
            code = bound.to_code(
                bound.config_spec.default_config(), output_origin_lines=False
            )
        plans[output] = wrapper_plans(code)
    assert [plan["kind"] for plan in plans["own"]] == WORKLIST_PLANS
    assert plans["inside"][0] == ALIAS_PLAN
    assert plans["inside"][1:] == plans["own"]
    guard = mma_dag_alias_guard(
        SimpleNamespace(_helion_cute_wrapper_plans=plans["inside"]), _launch("own")
    )
    assert guard is not None
    guard.check(_launch("own"))
    with pytest.raises(exc.BackendUnsupported, match=REFUSAL):
        guard.check(_launch("inside"))


def test_an_output_behind_a_host_call_the_compiler_does_not_know_carries_the_guard() -> (
    None
):
    """What a bind proves of its arguments, a host call that the compiler
    does not know takes away.

    For all the bind knows the call moved the tensors, so an output with an
    allocation of its own is no longer proved apart from the weights: the
    plans name the guard, and the launch decides.  It passes the output of
    its own and refuses the one in the weights' memory."""
    require_cute_codegen()
    with cpu_target():
        bound = _contract_behind_a_call._bind_isolated(_operands("own"))
        a, weights, offsets, out = bound.fake_args
        with bound.env, bound.host_function:
            apart = [
                tensors_have_proven_disjoint_storage(bound.env, out, loaded)
                for loaded in (a, weights, offsets)
            ]
        code = bound.to_code(
            bound.config_spec.default_config(), output_origin_lines=False
        )
    assert apart == [False, False, False]
    plans = wrapper_plans(code)
    assert plans[0] == ALIAS_PLAN
    assert plans[1:] == wrapper_plans(_default_code("own"))
    guard = mma_dag_alias_guard(
        SimpleNamespace(_helion_cute_wrapper_plans=plans), _launch("own")
    )
    assert guard is not None
    guard.check(_launch("own"))
    with pytest.raises(exc.BackendUnsupported, match=REFUSAL):
        guard.check(_launch("inside"))


def _inductor_plans(
    bound: BoundKernel, config: helion.Config, cloned: list[str]
) -> list[list[dict[str, object]]]:
    """The wrapper plans of Inductor's renders of ``bound``, for static and
    for symbolic input layouts, in a graph that copies the inputs in
    ``cloned`` for the call."""
    # Their modules need a PyTorch with the template lowering.
    from helion._compiler._inductor.template_buffer import render_inductor_ast
    from helion._compiler.ast_extension import unparse

    return [
        wrapper_plans(
            unparse(
                render_inductor_ast(
                    bound,
                    config,
                    symbolic_input_layouts=symbolic,
                    cloned_inputs=cloned,
                )
            )
        )
        for symbolic in (False, True)
    ]


@pytest.mark.skipif(
    not supports_torch_compile_template_lowering(),
    reason="Inductor renders a kernel only with PyTorch's template lowering",
)
def test_inductors_render_of_an_output_that_a_host_branch_picks_carries_the_guard() -> (
    None
):
    """Inductor binds a kernel to example tensors, each in an allocation of
    its own, and runs the code on the buffers of its graph, so its render
    takes a stored tensor for apart only where the graph gives it memory of
    its own.

    ``torch.compile`` copies the arguments that its capture names as mutated
    (``lower_helion_kernel_functional`` clones them and names them to the
    render), so a kernel that stores into an argument, or through a host
    view of one, stores into memory of its own there, and Inductor's renders
    of it name no guard.  The capture names no argument for a store into a
    branch's pick (KNOWN_GAPS.md,
    torch-compile-names-no-argument-for-a-host-branchs-pick), so the pick
    reaches the kernel as the graph has it: Inductor's renders, for static
    and for symbolic input layouts, name the guard, where the bind's own
    code names none for the same tensors.  So do the renders of a kernel
    that stores into an argument for a caller that copies nothing (a
    lowering that calls ``lower_helion_kernel`` itself).  A graph that
    copies the argument that the branch may pick gives the pick memory of
    its own, the copy's or the kernel's allocation: its renders name no
    guard."""
    # Its module needs a PyTorch with the template lowering.
    from helion._compiler._dynamo.variables import infer_output_spec

    require_cute_codegen()
    a, weight, offsets, out = _operands("own")
    table = torch.empty([2 * ROWS, COLUMNS], dtype=a.dtype)
    mutated = {}
    bounds = {}
    own = {}
    copied = {}
    with cpu_target():
        for name, kernel, args in (
            ("argument", _contract, (a, weight, offsets, out)),
            ("view", _contract_into_a_view, (a, weight, offsets, table)),
            ("pick", _contract_into_a_branch, (a, weight, offsets, out, False)),
        ):
            # The inputs that ``lower_helion_kernel_functional`` clones.
            mutated[name] = infer_output_spec(kernel, args)["mutated_inputs"]
            bound = kernel._bind_isolated(args)
            config = bound.config_spec.default_config()
            bounds[name] = (bound, config)
            own[name] = wrapper_plans(bound.to_code(config, output_origin_lines=False))
            copied[name] = _inductor_plans(bound, config, mutated[name])
        nothing_copied = _inductor_plans(*bounds["argument"], [])
        picked_copy = _inductor_plans(*bounds["pick"], ["given"])

    def kinds(plans: list[dict[str, object]]) -> list[object]:
        return [plan["kind"] for plan in plans]

    assert mutated == {"argument": ["out"], "view": ["table"], "pick": []}
    for name in mutated:
        assert kinds(own[name]) == WORKLIST_PLANS
    for rendered in (*copied["argument"], *copied["view"], *picked_copy):
        assert kinds(rendered) == WORKLIST_PLANS
    for rendered in (*copied["pick"], *nothing_copied):
        assert rendered[0] == ALIAS_PLAN
        assert kinds(rendered[1:]) == WORKLIST_PLANS


def test_one_tensor_that_the_kernel_loads_and_stores_carries_no_guard() -> None:
    """A kernel that stores into its left operand names one tensor.

    The bind sees that tensor as one and the launch has one argument for
    it, which leaves a guard over arguments nothing to compare: the bind's
    plans are the three of a kernel with an output of its own, the stored
    argument the left operand.  One work item of that worklist holds every
    column of the product (256 against its 128), so the items split rows,
    and a row of the product loads that row of the operand alone."""
    require_cute_codegen()
    a = torch.empty([ROWS, COLUMNS], dtype=torch.bfloat16)
    weight = torch.empty([4, COLUMNS, COLUMNS], dtype=torch.bfloat16)
    offsets = torch.tensor([0, ROWS, ROWS, ROWS, ROWS], dtype=torch.int64)
    with cpu_target():
        bound = _contract_in_place._bind_isolated((a, weight, offsets))
        config = bound.config_spec.default_config()
        code = bound.to_code(config, output_origin_lines=False)
    assert config.config["tcgen05_grouped_mode"] == "worklist_nm"
    plans = wrapper_plans(code)
    assert [plan["kind"] for plan in plans] == WORKLIST_PLANS
    worklist, _, store = plans
    # The device kernel's arguments are (offsets, a, weight).
    assert worklist["lhs_idx"] == store["d_idx"] == 1
    # Under the "nm" orientation the plan's ``bm`` counts columns of the
    # product and its ``bn`` rows.
    assert worklist["orientation"] == "nm"
    assert (worklist["n_size"], worklist["bm"]) == (COLUMNS, 256)
    assert (worklist["m_size"], worklist["bn"]) == (ROWS, 224)


def test_a_store_into_a_tensor_that_the_tile_loads_has_no_worklist() -> None:
    """A worklist runs one tile of the program as several work items with no
    order between them.  A kernel that stores into a tensor that its tile
    loads would have a later work item load what an earlier one stored, and
    the launch guard has one argument for that tensor and nothing to
    compare it with.  Such a kernel has no worklist: a side store into the
    weights, the same under a second name for the weights, an atomic update
    of them, the product stored into a left operand of which the tile reads
    a row ahead of it, and a store into a tensor of no dimension that an
    access of the tile takes for an index.  Each takes the worklist with the proof's
    decline switched off, so the decline is what refuses it, and the
    worklist's config is then refused.  The product stored into a left
    operand that the product alone loads keeps its worklist
    (``test_one_tensor_that_the_kernel_loads_and_stores_carries_no_guard``)."""
    require_cute_codegen()
    extent = 256

    def bound_default(form: str) -> tuple[BoundKernel, helion.Config]:
        # One record for the index that the tile stores into: with more,
        # the source tiles of the program already race on it.
        groups = 1 if form == "an index stored into" else 6
        records = [[group, group * extent, extent, extent] for group in range(groups)]
        bound = _caller_worklist._bind_isolated(
            (
                torch.empty([groups * extent, 128], dtype=torch.bfloat16),
                torch.empty([groups, 128, 128], dtype=torch.bfloat16),
                torch.tensor(records, dtype=torch.int32),
                torch.zeros(groups, dtype=torch.bfloat16),
                torch.zeros(groups, dtype=torch.bfloat16),
                torch.zeros((), dtype=torch.int32),
                form,
            )
        )
        return bound, bound.config_spec.default_config()

    def takes_the_worklist(config: helion.Config) -> bool:
        return config.config.get("tcgen05_grouped_mode") == "worklist_nm"

    decline = "helion._compiler.cute.cute_mma._worklist_stores_into_a_loaded_tensor"
    with cpu_target():
        for form in ("the product", "in place"):
            bound, config = bound_default(form)
            assert takes_the_worklist(config), form
            assert wrapper_plans(bound.to_code(config))
        for form in (
            "a side store",
            "a store under a second name",
            "an atomic update",
            "a row read ahead",
            "an index stored into",
        ):
            bound, config = bound_default(form)
            assert not takes_the_worklist(config), form
            # (A kernel with an atomic update is planned no worklist by a
            # second line, which the atomic form's control takes out as well;
            # no other form has such an update.)
            with (
                patch(decline, return_value=False),
                patch(
                    "helion._compiler.device_ir.DeviceIR.has_atomic_ops",
                    return_value=False,
                ),
            ):
                _undeclined, worklist = bound_default(form)
            assert takes_the_worklist(worklist), form
            with pytest.raises(exc.BackendUnsupported, match="worklist"):
                bound.to_code(worklist)
        # The side store's kernel compiles without a worklist.
        bound, config = bound_default("a side store")
        code = bound.to_code(config)
        assert "_helion_cute_wrapper_plans" not in code and "tcgen05" not in code


def test_a_module_whose_calls_are_not_asked_for_storage_facts_carries_the_guard() -> (
    None
):
    """The ahead-of-time cache's standalone module without a structural
    policy asks no call which of its arguments share memory
    (``CompileEnvironment.without_storage_facts``), so what the bind proves
    of an output of its own says nothing of that module's calls: the code
    generated for it carries the guard."""
    bound = _bound("own")
    with cpu_target(), bound.env.without_storage_facts():
        code = bound.to_code(
            bound.config_spec.default_config(), output_origin_lines=False
        )
    plans = wrapper_plans(code)
    assert plans[0] == ALIAS_PLAN
    assert plans[1:] == wrapper_plans(_default_code("own"))


@helion.kernel(backend="cute")
def _first_row(x: torch.Tensor) -> torch.Tensor:
    """A host subscript with fewer positions than its tensor has
    dimensions."""
    first = x[0]
    out = torch.empty_like(first)
    for tile in hl.tile(out.size(0)):
        out[tile] = first[tile] + 1
    return out


def test_a_host_subscript_short_of_the_tensors_rank_is_an_internal_error() -> None:
    """A store into ``w[0].flatten()[:n].view(...)`` of a host clone ``w`` of
    the weights never reaches CuTe: the trace of ``w[0]`` ends in an internal
    error (KNOWN_GAPS.md,
    host-subscript-short-of-the-tensors-rank-is-an-internal-error).  This
    test holds the error for the smallest such kernel; the fix of the gap
    removes it with the entry."""
    require_cute_codegen()
    with cpu_target(), pytest.raises(exc.InternalError, match="AssertionError"):
        _first_row._bind_isolated((torch.empty([4, 8]),))
