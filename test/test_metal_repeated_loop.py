"""CPU source/launch proofs of the memory effects of Metal lane schedules."""

from __future__ import annotations

import ast
import functools
import itertools
import re
import textwrap
from typing import TYPE_CHECKING
from unittest.mock import Mock

import pytest
import torch

import helion
from helion._compiler.compile_environment import CompileEnvironment
from helion._compiler.metal import metal_jit
from helion._compiler.metal.lane_fold import is_store
from helion._compiler.metal.lane_fold import jam_lanes_into_loops
from helion._compiler.metal.repeated_loop import inspect_pinned_for
from helion._compiler.metal.store_disjoint import StoreOffsets
from helion._compiler.tile_strategy import DeviceGridState
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import forbid_cuda_work
from helion._testing.metal import msl_renderer
import helion.language as hl

if TYPE_CHECKING:
    from collections.abc import Callable

pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["metal"])]


def test_live_lane_placement_without_device_function() -> None:
    strategy = Mock(block_ids=[0])
    strategy.offset_var.return_value = "offset_0"
    strategy.index_var.return_value = "indices_0"
    strategy.mask_var.return_value = None
    grid = DeviceGridState(strategy=strategy, block_id_to_info={})
    grid.add_lane_loop(0, "synthetic_lane_0", 4)
    with CompileEnvironment(torch.device("cpu"), helion.Settings(backend="metal")):
        body = grid.wrap_body(ast.parse("out = synthetic_lane_0").body)
    code = ast.unparse(ast.Module(body=body, type_ignores=[]))
    assert "for synthetic_lane_0 in range(4)" in code
    assert "out = synthetic_lane_0" in code


def _alias_checks(host: str) -> dict[frozenset[str], bool]:
    """The launch's alias checks, each pair mapped to whether the call has to
    prove it apart (``lane_reduction.record_alias_checks``)."""
    (checks,) = re.findall(r"_METAL_LANE_ALIAS_CHECKS_\w+ = (.*)", host)
    return {frozenset((a, b)): strict for a, b, strict in ast.literal_eval(checks)}


@helion.kernel(backend="metal", static_shapes=True, autotune_effort="none")
def _two_pass(
    a: torch.Tensor,
    bias: torch.Tensor,
    out0: torch.Tensor,
    out1: torch.Tensor,
    poison: hl.constexpr = False,
) -> None:
    for z, y, x in hl.tile([8, 8, 16]):
        acc = hl.zeros([z, y, x], dtype=torch.float32)
        for r in hl.tile(64):
            w = bias[y, x, r].reshape([1, y, x, r])
            v = (a[z, y, x, r] + w).exp()
            out0[z, y, x, r] = v
            acc = acc + v.sum(dim=-1)
        for r in hl.tile(64):
            b = bias[y, x, r]
            p = b.reshape([1, y, x, r]).exp()
            acc4 = acc.reshape([z, y, x, 1])
            out1[z, y, x, r] = out0[z, y, x, r] - p * acc4
            if poison:
                bias[y, x, r] = b + 1.0


def _fixture():
    shape = (8, 8, 16, 64)
    a = torch.empty(shape)
    bias = torch.empty_strided((8, 16, 64), (1, 512, 8))
    count = a.numel()
    storage = torch.empty(2 * count)
    out0, out1 = storage.view(2, *shape).unbind()
    config = helion.Config(
        block_sizes=[8, 8, 16, 16, 16],
        num_warps=4,
        loop_orders=[[0, 1, 2]],
        pid_type="flat",
    )
    return (a, bias, out0, out1), config


@functools.cache
def _two_pass_renderer() -> tuple[str, Callable[[tuple[object, ...]], str]]:
    """``_two_pass``'s module at the fixture's config, generated once, and
    the MSL each call renders (``msl_renderer``)."""
    return msl_renderer(_two_pass, *_fixture())


@forbid_cuda_work()
def test_pinned_peer_keeps_both_passes_and_guarded_writes(monkeypatch):
    args, config = _fixture()
    host, render = _two_pass_renderer()
    msl = render(args)
    # Each store loop is checked against the other buffers it runs beside:
    # the lane split's store needs its loads proven apart; the loops that
    # placement repeats per lane, which ran unchecked before, refuse only a
    # call that shows an overlap.
    checks = _alias_checks(host)
    assert checks[frozenset(("out0", "a"))] and checks[frozenset(("out0", "bias"))]
    assert not checks[frozenset(("out1", "out0"))]
    assert not checks[frozenset(("out1", "bias"))]
    assert msl.count("for (int offset_") == 2

    # A distinct view of the same allocation is legal; move it in place so
    # the shape, dtype, storage group and passed object all stay unchanged.
    compiled = _two_pass.bind(args).compile_config(config)
    compiler = Mock()
    monkeypatch.setattr(torch.mps, "compile_shader", compiler)
    compiled(*args, False)
    compiled(*args, False)
    compiler.assert_called_once()
    assert len(compiler.return_value.mock_calls) == 2
    out0, out1 = args[2:]
    out1.set_(out0.untyped_storage(), 1, out1.size(), out1.stride())
    with pytest.raises(
        helion.exc.BackendUnsupported, match="overlaps out[01] in memory"
    ):
        compiled(*args, False)
    compiler.assert_called_once()
    assert len(compiler.return_value.mock_calls) == 2


@forbid_cuda_work()
def test_pinned_peer_rejects_late_input_alias():
    a, bias, out0, out1 = _fixture()[0]
    alias = torch.empty(0).set_(
        out1.untyped_storage(), out1.storage_offset() + 8, bias.size(), bias.stride()
    )
    _, render = _two_pass_renderer()
    with pytest.raises(helion.exc.BackendUnsupported, match="overlaps bias in memory"):
        render((a, alias, out0, out1))


@forbid_cuda_work()
def test_pinned_peer_rejects_same_tensor_poisoning():
    args, config = _fixture()
    with pytest.raises(
        helion.exc.BackendUnsupported, match="lane loop nest is not the tile program"
    ):
        _two_pass.bind((*args, True)).to_code(config)


@pytest.mark.parametrize(
    "statement",
    [
        "hidden(a)",
        "tl.atomic_add(a + r, v, None)",
        "tl.store(alias + r, v, None)",
        "tl.store(out + r, _metal_lane_get(already_defined, r), None)",
        "tl.store(out + r, v, None); shadow = a",
    ],
)
def test_pinned_peer_must_be_fully_inspectable(statement):
    src = f"""
    for r in tl.range(0, 1024, BLOCK):
        v = tl.load(a + r, None)
        {statement}
    """
    (loop,) = ast.parse(textwrap.dedent(src)).body
    assert inspect_pinned_for(loop, {"a": "a", "out": "out"}) is None


@helion.kernel(backend="metal", static_shapes=True)
def _row_copy(x: torch.Tensor, out: torch.Tensor) -> None:
    # No reduction: the binding carries no overlap facts.
    for rows in hl.tile(x.size(0)):
        for cols in hl.tile(x.size(1)):
            out[rows, cols] = x[rows, cols]


@functools.cache
def _row_copy_renderer() -> tuple[str, Callable[[tuple[object, ...]], str]]:
    """``_row_copy`` with its rows on lanes, generated once."""
    config = helion.Config(block_sizes=[4, 16], num_threads=[1, 16])
    return msl_renderer(_row_copy, (torch.empty(4, 32), torch.empty(4, 32)), config)


@pytest.mark.parametrize("reverse", [True, False])
@forbid_cuda_work()
def test_in_place_permutation_reads_the_tile_before_storing(reverse: bool) -> None:
    @helion.kernel(backend="metal", static_shapes=True)
    def update(x: torch.Tensor, reverse: hl.constexpr) -> None:
        for rows in hl.tile(x.size(0)):
            for cols in hl.tile(x.size(1)):
                if reverse:
                    x[rows, cols] = x[3 - rows.index, cols]
                else:
                    x[rows, cols] = x[rows, cols] + 1

    args = (torch.empty(4, 32), reverse)
    config = helion.Config(block_sizes=[4, 16], num_threads=[1, 16])
    host, render = msl_renderer(update, args, config)
    assert "_METAL_LANE_ALIAS_CHECKS_" not in host
    msl = render(args)
    if not reverse:
        # Pointwise updates can keep the original loop.
        assert "for (int lane_0" in msl
        return
    assert "for (int lane_0" not in msl
    loop = msl[msl.index("for (int offset_1") :]
    accesses = [line.strip() for line in loop.splitlines() if "x[" in line]
    assert len(accesses) == 8
    assert all(" = x[" in line for line in accesses[:4])
    assert all(line.startswith("x[") for line in accesses[4:])


@pytest.mark.parametrize("reverse", [True, False])
@forbid_cuda_work()
def test_repeated_stores_preserve_the_last_writer(reverse: bool) -> None:
    @helion.kernel(backend="metal", static_shapes=True)
    def overwrite(x: torch.Tensor, reverse: hl.constexpr) -> None:
        for rows in hl.tile(x.size(0)):
            for cols in hl.tile(x.size(1)):
                x[rows, cols] = 1.0
                if reverse:
                    x[3 - rows.index, cols] = 2.0
                else:
                    x[rows, cols] = 2.0

    args = (torch.empty(4, 32), reverse)
    config = helion.Config(block_sizes=[4, 16], num_threads=[1, 16])
    host, render = msl_renderer(overwrite, args, config)
    assert "_METAL_LANE_ALIAS_CHECKS_" not in host
    msl = render(args)
    # Each column belongs to one thread. Writing both values per lane
    # leaves rows 2 and 3 at 1 when the second store reverses the rows.
    assert ("for (int lane_0" in msl) == (not reverse)
    loop = msl[msl.index("for (int offset_1") :]
    stores = re.findall(r"x\[.*?\] = (.*?);", loop)
    copies = 4 if reverse else 1
    assert stores == ["1.0"] * copies + ["2.0"] * copies


@pytest.mark.parametrize(
    "second, rolled",
    [
        ("start + 4", True),  # Adjacent intervals.
        ("start + 3", False),  # Lane 3 would overwrite lane 0's second store.
        (f"start + {2**32 + 3}", False),  # Possible 32-bit wrap.
        ("2 * start - 4", False),  # Different coefficients of the same base.
        ("other + 4", False),  # No known separation between the two bases.
    ],
)
def test_lane_store_intervals(second: str, rolled: bool) -> None:
    src = f"""
    start = pid * block_size + tid[0] * 8
    first_col = start + 0
    second_col = {second}
    for lane_0 in range(4):
        tl.store(out + (first_col + lane_0), 1.0, None)
        tl.store(out + (second_col + lane_0), 2.0, None)
    """
    body = jam_lanes_into_loops(ast.parse(textwrap.dedent(src)).body)
    assert isinstance(body[-1], ast.For) == rolled
    if not rolled:
        values = [
            ast.literal_eval(stmt.value.args[1])
            for stmt in body
            if isinstance(stmt, ast.Expr) and is_store(stmt.value)
        ]
        assert values == [1.0] * 4 + [2.0] * 4


@pytest.mark.parametrize("step, twice", [(1, True), (3, False), (4, False)])
def test_nested_store_must_keep_the_last_writer(step: int, twice: bool) -> None:
    src = f"""
    for lane_0 in range(4):
        i = tid[0] * 4 + lane_0
        for k in tl.range(0, 2):
            j = i + k * {step}
            {"tl.store(out + j, 9, None)" if twice else ""}
            tl.store(out + j, lane_0, None)
    """
    body = jam_lanes_into_loops(ast.parse(textwrap.dedent(src)).body)
    # Only a step of four keeps every lane's writes disjoint.
    (outer,) = [stmt for stmt in body if isinstance(stmt, ast.For)]
    assert ast.unparse(outer.target) == ("lane_0" if step == 4 else "k")


def test_store_proof_keeps_threads_and_nested_iterations_distinct() -> None:
    src = """
    for lane_0 in range(4):
        i = tid[0] * 4 + lane_0
        for k in tl.range(0, 2):
            tl.store(out + i, 1.0, None)
            tl.store(out + i + 4, 2.0, None)
            tl.store(out + i + k * 3, 3.0, None)
    """
    body = ast.parse(textwrap.dedent(src)).body
    (loop,) = body
    assert isinstance(loop, ast.For)
    first, second, third = [n for n in ast.walk(loop) if is_store(n)]
    # The next thread's first store hits this thread's second. Within a
    # thread only k = 1 can make the third store hit the second.
    frame = (2, 1, 1)
    assert not StoreOffsets(body, {}, frame).disjoint(first, second)
    lanes = StoreOffsets(body, {}, frame, within=loop)
    assert lanes.disjoint(first, second)
    assert not lanes.disjoint(second, third)


@forbid_cuda_work()
def test_store_loop_repeated_per_lane_is_checked_without_overlap_facts():
    host, render = _row_copy_renderer()
    # The rows' lane loop holds the column loop, which stores to out.
    assert host.index("for lane_") < host.index("for offset_") < host.index("tl.store")
    assert _alias_checks(host) == {frozenset(("out", "x")): False}
    rows = torch.empty(5, 32)
    with pytest.raises(helion.exc.BackendUnsupported, match="out overlaps x in memory"):
        render((rows[1:], rows[:4]))


@helion.kernel(backend="metal", static_shapes=True)
def _row_copy_and_sums(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    # The reduction registers the binding's overlap facts.
    sums = torch.empty([x.size(0)], dtype=torch.float32, device=x.device)
    for rows in hl.tile(x.size(0)):
        acc = hl.zeros([rows], dtype=torch.float32)
        for cols in hl.tile(x.size(1)):
            out[rows, cols] = x[rows, cols] * 2.0
            acc = acc + x[rows, cols].sum(-1)
        sums[rows] = acc
    return sums


@forbid_cuda_work()
def test_store_loop_repeated_per_lane_refuses_a_binding_that_overlaps():
    # A search over the overlapping binding picks another config without
    # launching this one, whatever its clones share.
    x = torch.empty(4, 32)
    config = helion.Config(block_sizes=[4, 16], num_threads=[1, 16])
    host = _row_copy_and_sums.bind((x, torch.empty_like(x))).to_code(config)
    assert _alias_checks(host) == {frozenset(("out", "x")): False}
    with pytest.raises(helion.exc.InvalidConfig, match="out overlaps x in memory"):
        _row_copy_and_sums.bind((x, x.view_as(x))).to_code(config)


@forbid_cuda_work()
def test_launch_refuses_unproven_pairs_only_where_the_schedule_needs_them_apart(
    monkeypatch,
):
    args = torch.empty(4, 32), torch.empty(4, 32)
    _, render = _row_copy_renderer()
    assert "for (int lane_0" in render(args)
    _, sums = msl_renderer(
        _row_copy_and_sums,
        args,
        helion.Config(block_sizes=[4, 16], num_threads=[1, 16]),
    )
    # Treat every pair as MPS storage the allocator does not vouch for: a
    # Torch without the ownership check, or a foreign buffer.
    monkeypatch.setattr(
        metal_jit,
        "lane_arg_relations",
        lambda args: tuple(
            (i, j, False)
            for i, j in itertools.combinations(
                [i for i, a in enumerate(args) if isinstance(a, torch.Tensor)], 2
            )
        ),
    )
    for source in (render(args), sums(args)):
        # The first store cannot overwrite a later lane's first load. In
        # the reduction variant the second load of each row follows the
        # store, as in the tile program.
        loop = source[source.index("for (int offset_1") :]
        assert "for (int lane_0" not in source
        assert loop.count("out[") == 4
        first, *rest = loop.split("out[")
        assert first.count(" = x[") == 4
        assert all(" = x[" not in s for s in rest[:-1])
        assert rest[-1].count(" = x[") == (4 if "sums[" in loop else 0)
    with pytest.raises(
        helion.exc.BackendUnsupported, match="out0 may share memory with a"
    ):
        _two_pass_renderer()[1](_fixture()[0])


@forbid_cuda_work()
def test_repeated_loop_rechecks_ownership_on_a_warm_launch(monkeypatch):
    args = torch.empty(4, 32), torch.empty(4, 32)
    config = helion.Config(block_sizes=[4, 16], num_threads=[1, 16])
    compiled = _row_copy.bind(args).compile_config(config)
    compiler = Mock()
    monkeypatch.setattr(torch.mps, "compile_shader", compiler)
    compiled(*args)
    with monkeypatch.context() as unowned:
        unowned.setattr(metal_jit, "lane_arg_relations", lambda args: ((0, 1, False),))
        compiled(*args)
        compiled(*args)
    compiled(*args)
    assert compiler.call_count == 2
    fast, ordered = [call.args[0] for call in compiler.call_args_list]
    assert "for (int lane_0" in fast
    assert "for (int lane_0" not in ordered
    assert ordered.index("load__lane3 = x[") < ordered.index("out[")


@helion.kernel(backend="metal", static_shapes=True)
def _lane_store_beside_index(
    x: torch.Tensor, idx: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    m, n, _ = x.size()
    sums = torch.empty([m], dtype=torch.float32, device=x.device)
    for tile_m in hl.tile(m):
        acc = hl.zeros([tile_m], dtype=torch.float32)
        for tile_n in hl.tile(n):
            out[tile_m, tile_n] = hl.full([tile_m, tile_n], 1, dtype=out.dtype)
            acc = acc + x[tile_m, tile_n, idx].sum(-1)
        sums[tile_m] = acc
    return sums


@forbid_cuda_work()
def test_lane_split_checks_a_scalar_index_read():
    # The split's fold pass reads idx[0] before the final pass stores out.
    x = torch.empty(32, 40, 4)
    out = torch.zeros(32, 40, dtype=torch.int64)
    args = (x, torch.zeros((), dtype=torch.int64), out)
    config = helion.Config(block_sizes=[16, 16], num_threads=[16, 1])
    host, render = msl_renderer(_lane_store_beside_index, args, config)
    assert _alias_checks(host)[frozenset(("out", "idx"))]
    with pytest.raises(
        helion.exc.BackendUnsupported, match="out overlaps idx in memory"
    ):
        render((x, out[0, 0], out))
