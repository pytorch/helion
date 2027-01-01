from __future__ import annotations

import ast
import json
from types import SimpleNamespace
from typing import TYPE_CHECKING
from typing import Any
from typing import cast
from unittest.mock import patch

import pytest
import torch

import helion
from helion._compiler.compile_environment import CompileEnvironment
from helion._compiler.device_ir import DeviceIR
from helion._compiler.device_ir import ForLoopGraphInfo
from helion._compiler.device_ir import GraphInfo
from helion._compiler.device_ir import IfGraphInfo
from helion._compiler.device_ir import ReductionLoopGraphInfo
from helion._compiler.device_ir import RolledReductionInfo
from helion._compiler.device_ir import RootGraphInfo
from helion._compiler.device_ir import control_flow_child_graph_ids
from helion._compiler.roll_reduction import ReductionRoller
from helion._testing import cpu_render_target
from helion._testing import onlyBackends
from helion._testing import skipIfRefEager
from helion._testing import skipIfRefEagerMark
from helion._testing import skipUnlessBackends
from helion._testing.cpu_generated_code import eager_reference
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_fragment_simulator import simulate_independent_fragment
from helion._testing.cute_thread_model import execute_thread_program
from helion._testing.rolled_control_flow import carried_reduction
from helion._testing.rolled_control_flow import else_only_carried_reduction
from helion._testing.rolled_control_flow import two_axis_carried_reductions
from helion._testing.triton_codegen import interpret_triton_selection
import helion.language as hl
from helion.language import _tracing_ops
from helion.runtime.settings import _get_backend

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

pytestmark = pytest.mark.cpu_only


def _reachable(
    graphs: list[GraphInfo], graph_id: int, active: frozenset[int] = frozenset()
) -> list[tuple[int, frozenset[int]]]:
    graph = graphs[graph_id]
    if isinstance(graph, ReductionLoopGraphInfo):
        # Each axis must have exactly one owner on a call path, including
        # through a branch or ordinary device loop.
        assert active.isdisjoint(graph.block_ids)
        active = active.union(graph.block_ids)
    result = [(graph_id, active)]
    for node in graph.graph.nodes:
        if node.target is _tracing_ops._if:
            branch = graphs[node.args[1]]
            assert isinstance(branch, IfGraphInfo)
            assert branch.else_branch is not None
            assert branch.else_branch == node.args[2]
        for child_id in control_flow_child_graph_ids(node):
            result.extend(_reachable(graphs, child_id, active))
    return result


@onlyBackends(["triton", "cute"])
@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_else_only_sweep_keeps_both_branch_edges_consistent(tmp_path, record_property):
    with cpu_render_target():
        bound = cpu_bind(else_only_carried_reduction, (torch.empty(2, 2, 128),))
        assert len(bound.config_spec.reduction_loops) == 1
        config = bound.config_spec.default_config()
        config.config["reduction_loops"] = [32]
        ir = bound.host_function.device_ir
        original = ir.semantic_debug_str()
        original_count = len(ir.graphs)
        rebindings = []
        bind_original = DeviceIR._bind_caller_rolled_graphs

        def inspect_rebinding(current, caller_bodies, inner_graph_ids):
            def standalone():
                return [
                    (
                        info.graph_id,
                        str(info.graph),
                        info.else_branch if isinstance(info, IfGraphInfo) else None,
                    )
                    for info in current.graphs[:original_count]
                ]

            before = standalone()
            bind_original(current, caller_bodies, inner_graph_ids)
            assert standalone() == before
            rebindings.append(sorted(caller_bodies))

        with (
            bound.env,
            bound.host_function,
            patch.object(DeviceIR, "_bind_caller_rolled_graphs", inspect_rebinding),
        ):
            graphs = ir.build_codegen_graphs(config)
        assert rebindings
        for root in ir.root_ids:
            _reachable(graphs, root)
        branches = [
            (info.graph_id, info.else_branch)
            for info in graphs
            if isinstance(info, IfGraphInfo)
        ]
        assert any(index >= original_count for index, _ in branches)
        proof = tmp_path / "branch-edges.json"
        proof.write_text(
            json.dumps({"branches": branches, "caller_bodies": rebindings})
        )
        record_property("branch_edges", str(proof))
        ast.parse(bound.to_code(config))
        assert ir.semantic_debug_str() == original


@onlyBackends(["triton", "cute"])
@pytest.mark.parametrize("conditional", (False, True))
@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_rolled_child_uses_caller_sweep_and_keeps_standalone_entry(conditional):
    with cpu_render_target():
        bound = cpu_bind(carried_reduction, (torch.empty(2, 2, 128), conditional))
        ir = bound.host_function.device_ir
        original = ir.semantic_debug_str()
        config = bound.config_spec.default_config()
        config.config["reduction_loops"] = [32]
        assert bound._normalized_config_copy(config).config["reduction_loops"] == [32]
        with bound.env, bound.host_function:
            graphs = ir.build_codegen_graphs(config)
        assert ir.semantic_debug_str() == original
        paths = [item for root in ir.root_ids for item in _reachable(graphs, root)]
        child_ids = {
            info.original_graph_id
            for info in ir.rolled_reductions
            if info.can_be_rolled_by_caller
            and isinstance(ir.graphs[info.original_graph_id], ForLoopGraphInfo)
        }
        assert child_ids
        for child_id in child_ids:
            # This entry still works for a caller outside a reduction sweep.
            standalone = _reachable(graphs, child_id)
            assert any(active for _, active in standalone)
            # Inside the parent's sweep, that same child's body is reached
            # through a distinct entry, with no second reduction loop.
            child = ir.graphs[child_id]
            assert isinstance(child, ForLoopGraphInfo)
            owned = [
                entry_id
                for entry_id, active in paths
                if active
                and isinstance(entry := graphs[entry_id], ForLoopGraphInfo)
                and not isinstance(entry, ReductionLoopGraphInfo)
                and entry.block_ids == child.block_ids
            ]
            assert owned and child_id not in owned
        ast.parse(bound.to_code(config))
        assert ir.semantic_debug_str() == original


@onlyBackends(["triton", "cute"])
@skipIfRefEager("reads compiler state, which ref mode does not build")
def test_independent_rolled_axes_keep_separate_child_contexts():
    with cpu_render_target():
        bound = cpu_bind(
            two_axis_carried_reductions, (torch.empty(2, 2, 128), torch.empty(2, 2, 96))
        )
        config = bound.config_spec.default_config()
        config.config["reduction_loops"] = [32, 32]
        assert bound._normalized_config_copy(config).config["reduction_loops"] == [
            32,
            32,
        ]
        ir = bound.host_function.device_ir
        original = ir.semantic_debug_str()
        with bound.env, bound.host_function:
            graphs = ir.build_codegen_graphs(config)
        paths = [item for root in ir.root_ids for item in _reachable(graphs, root)]
        assert len({axis for _, active in paths for axis in active}) == 2
        ast.parse(bound.to_code(config))
        assert ir.semantic_debug_str() == original


@onlyBackends(["triton", "cute"])
def test_apply_rolling_preserves_root_phase_metadata() -> None:
    class _FakeReductionLoopSpecs(list[object]):
        def config_get(
            self, values: list[int | None], block_id: int, default: object
        ) -> object:
            for idx, spec in enumerate(self):
                spec_obj = cast("SimpleNamespace", spec)
                if spec_obj.block_id == block_id:
                    return values[idx]
            return default

    class _FakeReductionRoller:
        def __init__(self, *args: object, **kwargs: object) -> None:
            self.graphs_added: list[int] = []

        def process(self, graph: torch.fx.Graph) -> torch.fx.Graph:
            return graph

    device_ir = DeviceIR()
    graph0 = torch.fx.Graph()
    graph0.output(())
    graph1 = torch.fx.Graph()
    graph1.output(())
    device_ir.add_root_graph(graph0)
    device_ir.add_root_graph(graph1)

    root0 = cast("RootGraphInfo", device_ir.graphs[device_ir.root_ids[0]])
    root1 = cast("RootGraphInfo", device_ir.graphs[device_ir.root_ids[1]])
    root0.phase_index = 0
    root1.phase_index = 1

    block_id = 7
    device_ir.rolled_reductions = [
        RolledReductionInfo(
            rolled_block_ids=[block_id],
            original_graph_id=1,
            used_rdim=True,
            can_be_rolled_by_caller=True,
        )
    ]

    reduction_specs = _FakeReductionLoopSpecs(
        [SimpleNamespace(block_id=block_id, persistent_reason=None)]
    )
    fake_env = SimpleNamespace(
        block_sizes=[SimpleNamespace(block_id=block_id, reduction=True)],
        config_spec=SimpleNamespace(reduction_loops=reduction_specs),
        backend=SimpleNamespace(gives_rolled_stores_loops=lambda: False),
    )

    with (
        patch(
            "helion._compiler.device_ir.CompileEnvironment.current",
            return_value=fake_env,
        ),
        patch("helion._compiler.device_ir.ReductionRoller", _FakeReductionRoller),
    ):
        device_ir._apply_rolling(helion.Config(reduction_loops=[16]))

    rolled_root1 = cast("RootGraphInfo", device_ir.graphs[device_ir.root_ids[1]])
    assert rolled_root1 is root1
    assert rolled_root1.phase_index == 1
    assert device_ir.graphs[device_ir.root_ids[0]] is root0
    assert root0.phase_index == 0


@pytest.mark.parametrize("rolls_topk", [False, True])
def test_topk_rolls_where_the_backend_merges_chunks(rolls_topk: bool) -> None:
    """A backend whose top-k merges across a reduction loop's chunks
    (``Backend.rolls_topk``) rolls the top-k's dim like a reduction's; a sort
    never rolls its dim, nor a top-k whose results span the dim again, nor a
    top-k on any other backend."""
    graph = torch.fx.Graph()
    source = graph.placeholder("source")
    source.meta["val"] = torch.empty(5, 9)
    topk = graph.call_function(torch.ops.aten.topk.default, (source, 3, -1))
    whole = graph.call_function(torch.ops.aten.topk.default, (source, 9, -1))
    sort = graph.call_function(torch.ops.aten.sort.default, (source, -1))
    env = SimpleNamespace(
        get_block_id=lambda size: {5: 0, 9: 1}.get(size),
        # A literal extent resolves to the reduction block of that extent.
        resolve_block_id=lambda size: {9: 1}.get(size),
        backend=SimpleNamespace(rolls_topk=lambda: rolls_topk),
    )
    roller = ReductionRoller(
        cast("DeviceIR", None), cast("Any", SimpleNamespace(block_id=1, size=9)), {}
    )
    # Under dynamic shapes the rolled dim's size is symbolic: the results'
    # literal extent still resolves to its block.
    symbolic = ReductionRoller(
        cast("DeviceIR", None),
        cast("Any", SimpleNamespace(block_id=1, size=object())),
        {},
    )
    with patch.object(CompileEnvironment, "current", return_value=env):
        assert roller.is_reduction(topk) is rolls_topk
        assert symbolic.is_reduction(topk) is rolls_topk
        assert not symbolic.is_reduction(whole)
        if rolls_topk:
            assert roller.should_go_in_inner_graph(topk)
        else:
            with pytest.raises(NotImplementedError, match="selection axes"):
                roller.should_go_in_inner_graph(topk)
        for node in (whole, sort):
            assert not roller.is_reduction(node)
            with pytest.raises(NotImplementedError, match="selection axes"):
                roller.should_go_in_inner_graph(node)


def _for_loop_binds_a_reduction(x: torch.Tensor) -> torch.Tensor:
    out = torch.zeros([x.shape[0]], dtype=x.dtype, device=x.device)
    for rows in hl.tile(x.shape[0]):
        last = hl.zeros([rows], dtype=x.dtype)
        for step in hl.grid(x.shape[1]):
            last = x[rows, step, :].amax(-1)
        out[rows] = last
    return out


def _while_binding(x: torch.Tensor, n: int, op: hl.constexpr) -> torch.Tensor:
    dtype = torch.int64 if op == "argmax" else x.dtype
    out = torch.empty([x.shape[0]], dtype=dtype, device=x.device)
    for rows in hl.tile(x.shape[0]):
        last = hl.zeros([rows], dtype=dtype)
        steps = hl.full([], 0, dtype=torch.int32)
        while steps < n:
            if op == "argmax":
                last = torch.argmax(x[rows, 1, :], -1)
            elif op == "amax":
                last = x[rows, 1, :].amax(-1)
            else:
                last = x[rows, 1, :].sum(-1)
            steps = steps + 1
        out[rows] = last
    return out


def _branch_binding(x: torch.Tensor, take: int) -> torch.Tensor:
    out = torch.empty([x.shape[0]], dtype=x.dtype, device=x.device)
    for rows in hl.tile(x.shape[0]):
        last = hl.zeros([rows], dtype=x.dtype)
        if take > 0:
            last = x[rows, 1, :].sum(-1)
        out[rows] = last
    return out


def _captured_row(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.shape[0]], dtype=x.dtype, device=x.device)
    for rows in hl.tile(x.shape[0]):
        value = x[rows, 1, :]
        row = value - value.amax(-1, keepdim=True)
        last = hl.zeros([rows], dtype=x.dtype)
        if rows.block_size > 2:
            last = row.sum(-1)
        out[rows] = last
    return out


def _saved_view(
    x: torch.Tensor, n: int, kind: hl.constexpr, update: hl.constexpr
) -> torch.Tensor:
    out = torch.empty([x.shape[0]], dtype=x.dtype, device=x.device)
    for rows in hl.tile(x.shape[0]):
        other = x[rows, 0, 1] * 0
        other += 1
        last = x[rows, 0, 0] + 0
        saved = last.detach()
        if kind == "while":
            step = hl.full([], 0, dtype=torch.int32)
            while step < n:
                last = x[rows, 1, :].sum(-1)
                step = step + 1
        elif kind == "for":
            for _ in hl.grid(n):
                last = x[rows, 1, :].sum(-1)
        elif kind == "captured":
            row = x[rows, 1, :]
            if n > 0:
                last = row.sum(-1)
        else:
            if n > 0:
                last = x[rows, 1, :].sum(-1)
        if update == "last":
            for _ in range(2):
                last += 1
        elif update == "saved":
            for _ in range(2):
                saved += 1
        elif update == "assign":
            for _ in range(2):
                last = last + 1
        elif update == "direct":
            last += 2
        elif update == "method":
            for _ in range(2):
                last.add_(1.0)
        elif update == "clone":
            for _ in range(2):
                last = last.clone()
                last += 1
        elif update == "only_view":
            last += 2
        elif update == "only_last":
            saved += 2
        if update == "only_view":
            out[rows] = saved
        elif update == "only_last":
            out[rows] = last
        else:
            out[rows] = last + saved * 2 + other
    return out


def _capture_before_loop(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.shape[0]], dtype=x.dtype, device=x.device)
    for r in hl.grid(x.size(0)):
        last = x[r, 0]
        row = x[r, :] + last
        for _ in range(2):
            last = row.sum(-1)
        out[r] = last
    return out


def _shared_load(x: torch.Tensor, a: int, b: int) -> torch.Tensor:
    out = torch.empty([x.shape[0]], dtype=x.dtype, device=x.device)
    for r in hl.tile(x.size(0)):
        row = x[r, :]
        if a > 0:
            first = row.sum(-1)
        else:
            first = row.amax(-1)
        if b > 0:
            second = row.sum(-1)
        else:
            second = row.amax(-1)
        out[r] = first + second
    return out


def _atomic_arm(x: torch.Tensor, y: torch.Tensor, p: torch.Tensor) -> None:
    for r in hl.tile(y.size(0), block_size=1):
        if x[0, 0] < 0:
            y[r, :] = y[r, :] * 2
        else:
            hl.atomic_add(p, [0, 1], 1.0)


def _carry_row(x: torch.Tensor, y: torch.Tensor, p: torch.Tensor) -> None:
    for r in hl.tile(y.size(0), block_size=1):
        value = y[r, :]
        if x[0, 0] > 0:
            hl.atomic_add(p, [0, 1], 1.0)
        else:
            value = value * 2
        y[r, :] = value


def _carry_row_else(x: torch.Tensor, y: torch.Tensor, p: torch.Tensor) -> None:
    for r in hl.tile(y.size(0), block_size=1):
        value = y[r, :]
        if x[0, 0] < 0:
            value = value * 2
        else:
            hl.atomic_add(p, [0, 1], 1.0)
        y[r, :] = value


def _load_arm(x: torch.Tensor, y: torch.Tensor, p: torch.Tensor) -> None:
    for r in hl.tile(y.size(0), block_size=1):
        if x[0, 0] > 0:
            p[r, 0] = y[r, 3]
        else:
            y[r, :] = y[r, :] * 2
        y[r, :] = y[r, :] + 1


def _codes(
    fn: Callable[..., object], args: tuple[object, ...], *configs: dict[str, Any]
) -> list[str]:
    with cpu_render_target():
        bound = cpu_bind(
            helion.kernel(fn, static_shapes=True, autotune_effort="none"), args
        )
        result = []
        for settings in configs:
            config = bound.config_spec.default_config()
            config.config.update(settings)
            result.append(bound.to_code(config))
            if settings.get("reduction_loops"):
                assert (
                    bound._normalized_config_copy(config).reduction_loops
                    == settings["reduction_loops"]
                )
    return result


_ROLLED = {"block_sizes": [4], "reduction_loops": [16]}


def _run(code: str, args: tuple[object, ...], tmp_path: Path) -> object:
    if _get_backend() == "cute":
        return execute_thread_program(code, args).result
    with pytest.MonkeyPatch.context() as patcher:
        return interpret_triton_selection(code, args, tmp_path / "kernel.py", patcher)


def _input() -> torch.Tensor:
    # The first step's maximum exceeds the last step's. The argmax is in
    # the last chunk. Integer values keep all the sums exact.
    return torch.arange(8 * 3 * 64, dtype=torch.float32).view(8, 3, 64).flip(1)


@skipUnlessBackends(["triton", "cute"])
@skipIfRefEagerMark("runs the generated code")
class TestReductionBindings:
    def test_last_step_maximum(self, tmp_path: Path) -> None:
        x = _input()
        for code in _codes(_for_loop_binds_a_reduction, (x,), {}, _ROLLED):
            actual = _run(code, (x,), tmp_path)
            torch.testing.assert_close(actual, x[:, -1, :].amax(-1))

    @pytest.mark.parametrize("op", ["amax", "sum", "argmax"])
    def test_while_result(self, op: str, tmp_path: Path) -> None:
        x = _input()
        want = getattr(x[:, 1, :], op)(-1)
        args = (x, 3, op)
        configs = [_ROLLED]
        if op == "argmax" and _get_backend() == "cute":
            configs.append({})
        for code in _codes(_while_binding, args, *configs):
            torch.testing.assert_close(_run(code, args, tmp_path), want)
            torch.testing.assert_close(
                _run(code, (x, 0, op), tmp_path), torch.zeros_like(want)
            )

    def test_runtime_branch(self, tmp_path: Path) -> None:
        x = _input()
        for code in _codes(_branch_binding, (x, 1), {}, _ROLLED):
            for take in (1, 0):
                want = x[:, 1, :].sum(-1) if take else torch.zeros(8)
                torch.testing.assert_close(_run(code, (x, take), tmp_path), want)

    def test_both_arms_reduce_before_a_single_store(self, tmp_path: Path) -> None:
        def kernel(x: torch.Tensor, take: int) -> torch.Tensor:
            out = torch.empty([x.size(0)], dtype=x.dtype, device=x.device)
            for rows in hl.tile(x.size(0)):
                if take > 0:
                    last = x[rows, 1, :].amax(-1)
                else:
                    last = x[rows, 1, :].sum(-1)
                out[rows] = last
            return out

        x = _input()
        for code in _codes(kernel, (x, 1), {}, _ROLLED):
            for take in (1, 0):
                row = x[:, 1, :]
                want = row.amax(-1) if take else row.sum(-1)
                torch.testing.assert_close(_run(code, (x, take), tmp_path), want)

    def test_config_branch(self, tmp_path: Path) -> None:
        x = _input()
        value = x[:, 1, :]
        centered = value - value.amax(-1, keepdim=True)
        codes = _codes(_captured_row, (x,), {**_ROLLED, "block_sizes": [2]}, _ROLLED)
        for size, code in zip((2, 4), codes, strict=True):
            want = centered.sum(-1) if size > 2 else torch.zeros(8)
            # The first sweep completes the maximum outside the branch.
            # CuTe omits the dead branch entirely.
            assert code.count("for roffset_") == (
                1 if size == 2 and _get_backend() == "cute" else 2
            )
            torch.testing.assert_close(_run(code, (x,), tmp_path), want)

    # Each control-flow form can skip the rebind. Also cover a write
    # through the old view, direct and method updates, fresh tensors
    # and an update that only the view observes.
    @pytest.mark.parametrize(
        ("kind", "update"),
        [
            (kind, update)
            for kind in ("while", "for", "if")
            for update in ("none", "last")
        ]
        + [
            ("if", "saved"),
            ("if", "direct"),
            ("if", "assign"),
            ("if", "method"),
            ("if", "clone"),
            ("if", "only_view"),
            # Moving the row into the branch runs dead code elimination
            # again. Only the other holder observes the write.
            ("captured", "only_view"),
            ("captured", "only_last"),
        ],
    )
    def test_saved_view(self, kind: str, update: str, tmp_path: Path) -> None:
        x = _input()
        for code in _codes(_saved_view, (x, 3, kind, update), {}, _ROLLED):
            for n in (3, 0):
                saved = x[:, 0, 0].clone()
                last = x[:, 1, :].sum(-1) if n else saved
                if update in ("last", "direct", "method", "only_view"):
                    last += 2
                elif update in ("saved", "only_last"):
                    saved += 2
                elif update in ("assign", "clone"):
                    last = last + 2
                expected = saved if update == "only_view" else last + saved * 2 + 1
                if update == "only_last":
                    expected = last
                torch.testing.assert_close(
                    _run(code, (x, n, kind, update), tmp_path), expected
                )

    @pytest.mark.parametrize(
        "read",
        [
            "view",
            "last",
            "both",
            "twice",
            "other_input",
            "write_through",
            "only_write",
            # Splitting the updated operand uses shared memory on CuTe,
            # which the CPU thread model doesn't simulate for hl.split.
            pytest.param("operand", marks=skipUnlessBackends(["triton"])),
        ],
    )
    def test_saved_view_beside_split_store(self, read: str, tmp_path: Path) -> None:
        def kernel(x: torch.Tensor, take: int, mode: hl.constexpr) -> torch.Tensor:
            out = torch.empty([2, x.size(0)], dtype=x.dtype, device=x.device)
            for r in hl.tile(x.size(0)):
                last = x[r, 0] + 0
                saved = last.detach()
                if take > 0:
                    last = x[r, :].sum(-1)
                if mode == "last":
                    saved += 2
                    out[0, r] = last
                elif mode == "write_through" or mode == "only_write":
                    # The first += has one direct user. The second
                    # write reaches that user only on the skipped path.
                    last += 1
                    saved += 2
                    out[0, r] = last * 3
                elif mode == "twice" or mode == "other_input":
                    # Reusing one split would conflate two reads. Exercise
                    # both the chain boundary and a secondary operand.
                    if mode == "twice":
                        early = saved * 2
                    else:
                        early = x[r, 1] + saved
                    last += 2
                    out[0, r] = early + saved
                else:
                    last += 2
                    if mode == "both":
                        out[0, r] = saved * 2 + last
                    else:
                        out[0, r] = saved
                if mode == "write_through":
                    out[1, r] = saved
                elif mode == "operand":
                    # The reshapes of last must not repeat its write.
                    out[1, r] = x[r, 1] + last
                else:
                    # An independent split also runs dead code elimination.
                    out[1, r] = x[r, 1] * 3
            return out

        x = torch.arange(8 * 64, dtype=torch.float32).view(8, 64)
        (code,) = _codes(kernel, (x, 3, read), {**_ROLLED, "epilogue_subtile": 2})
        stores = code.count("tl.store(" if _get_backend() == "triton" else ".store(")
        assert stores == (2 if read == "write_through" else 3)
        for take in (0, 3):
            args = (x, take, read)
            torch.testing.assert_close(
                _run(code, args, tmp_path), eager_reference(kernel, args)
            )

    def test_private_updates_keep_epilogue_split(self) -> None:
        def kernel(
            x: torch.Tensor, y: torch.Tensor, bias: torch.Tensor
        ) -> torch.Tensor:
            out = torch.empty_like(x)
            for m, n in hl.tile([x.size(0), y.size(1)]):
                acc = hl.zeros([m, n], dtype=torch.float32)
                for k in hl.tile(x.size(1)):
                    acc = torch.addmm(acc, x[m, k], y[k, n])
                scaled = acc * 2.0
                scaled += bias[n]
                scaled *= 3
                out[m, n] = scaled
            return out

        args = torch.ones(128, 128), torch.eye(128), torch.ones(128)
        (code,) = _codes(kernel, args, {"block_sizes": [64] * 3, "epilogue_subtile": 4})
        assert code.count("tl.store(" if _get_backend() == "triton" else ".store(") == 4

    @pytest.mark.parametrize("second", ["reduction", "add", "nested", "local_view"])
    def test_saved_view_after_two_conditional_bindings(
        self, second: str, tmp_path: Path
    ) -> None:
        def kernel(x: torch.Tensor, a: int, b: int, kind: hl.constexpr) -> torch.Tensor:
            out = torch.empty([x.size(0)], dtype=x.dtype, device=x.device)
            for r in hl.tile(x.size(0)):
                last = x[r, 0, 0] + 0
                saved = last.detach()
                if a > 0:
                    last = x[r, 1, :].sum(-1)
                if kind == "reduction":
                    if b > 0:
                        last = x[r, 2, :].amax(-1)
                elif kind == "add":
                    if b > 0:
                        last = last + 1
                elif kind == "local_view":
                    if b > 0:
                        # This view has no name outside the branch.
                        view = saved.unsqueeze(1)
                        last = last + view.squeeze(1)
                total = hl.zeros([r], dtype=x.dtype)
                for _ in range(2):
                    if kind == "nested":
                        if b > 0:
                            last = last + 1
                    last += 1
                    total = total + saved
                out[r] = last + total
            return out

        x = _input()
        (code,) = _codes(kernel, (x, 2, 3, second), _ROLLED)
        for a, b in ((0, 0), (2, 0), (0, 3), (2, 3)):
            saved = x[:, 0, 0].clone()
            last = x[:, 1, :].sum(-1) if a else saved
            if b and second == "local_view":
                last = last + saved
            elif b and second != "nested":
                last = x[:, 2, :].amax(-1) if second == "reduction" else last + 1
            total = torch.zeros_like(last)
            for _ in range(2):
                if b and second == "nested":
                    last = last + 1
                last += 1
                total += saved
            torch.testing.assert_close(
                _run(code, (x, a, b, second), tmp_path), last + total
            )

    @pytest.mark.parametrize("kind", ["both", "mixed", "after", "reverse"])
    def test_saved_view_when_both_arms_assign(self, kind: str, tmp_path: Path) -> None:
        def kernel(x: torch.Tensor, a: int, b: int, mode: hl.constexpr) -> torch.Tensor:
            out = torch.empty([x.size(0)], dtype=x.dtype, device=x.device)
            for r in hl.tile(x.size(0)):
                last = x[r, 0, 0] + 0
                saved = last.detach()
                if a > 0:
                    last = x[r, 1, :].sum(-1)
                elif mode == "mixed":
                    last += 3
                if mode == "both" or mode == "mixed":
                    for _ in range(2):
                        if b > 0:
                            last += 1
                        elif mode == "mixed":
                            last = last + 2
                        else:
                            last += 2
                        if mode == "mixed":
                            # Each update must see the other holder's
                            # latest local value on the aliased path.
                            saved += 3
                            last += 4
                    if mode == "mixed":
                        out[r] = last + saved
                    else:
                        out[r] = saved
                else:
                    if b > 0:
                        last += 1
                    else:
                        last += 2
                    # Only the other holder observes this final write.
                    if mode == "after":
                        last += 4
                        out[r] = saved
                    else:
                        saved += 4
                        out[r] = last
            return out

        x = _input()
        (code,) = _codes(kernel, (x, 2, 3, kind), _ROLLED)
        for a, b in ((0, 0), (2, 0), (0, 3), (2, 3)):
            args = (x, a, b, kind)
            torch.testing.assert_close(
                _run(code, args, tmp_path), eager_reference(kernel, args)
            )

    @pytest.mark.parametrize("kind", ["copy", "alias", "replace"])
    def test_saved_view_across_elif(self, kind: str, tmp_path: Path) -> None:
        def kernel(x: torch.Tensor, a: int, b: int, mode: hl.constexpr) -> torch.Tensor:
            out = torch.empty([x.size(0)], dtype=x.dtype, device=x.device)
            for r in hl.tile(x.size(0)):
                original = x[r, 0, 0] + 0
                last = original
                if mode == "copy":
                    last = original.clone()
                    last += 1
                other = x[r, 2, 0] + 0
                saved = last.detach()
                if a > 0:
                    last = x[r, 1, :].sum(-1)
                elif b > 0:
                    if mode == "replace":
                        last = other
                    else:
                        last = last + 1
                last += 4
                out[r] = original + saved + last
            return out

        x = _input()
        (code,) = _codes(kernel, (x, 2, 3, kind), _ROLLED)
        for a, b in ((0, 0), (2, 0), (0, 3), (2, 3)):
            args = (x, a, b, kind)
            torch.testing.assert_close(
                _run(code, args, tmp_path), eager_reference(kernel, args)
            )

    @pytest.mark.parametrize("kind", ["name", "view", "method", "conditional"])
    def test_write_before_assigning_a_branch_input(
        self, kind: str, tmp_path: Path
    ) -> None:
        def kernel(x: torch.Tensor, a: int, b: int, mode: hl.constexpr) -> torch.Tensor:
            out = torch.zeros([x.size(0), 3], dtype=x.dtype, device=x.device)
            for r in hl.tile(x.size(0)):
                last = x[r, 0, 0] + 0
                saved = last.detach()
                other = x[r, 2, 0] + 0
                if a > 0:
                    last = x[r, 1, :].sum(-1)
                if b > 0:
                    if mode == "method":
                        last.add_(1.0)
                    else:
                        last += 1
                    out[r, 0] = last
                    if mode == "name":
                        last = other
                    else:
                        last = other.detach() if mode == "view" else other
                out[r, 1] = saved
                out[r, 2] = last
            return out

        x = _input()
        (code,) = _codes(kernel, (x, 2, 3, kind), _ROLLED)
        for a, b in ((0, 0), (2, 0), (0, 3), (2, 3)):
            args = (x, a, b, kind)
            torch.testing.assert_close(
                _run(code, args, tmp_path), eager_reference(kernel, args)
            )

    def test_assignment_without_reduction_preserves_identity(
        self, tmp_path: Path
    ) -> None:
        def kernel(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty_like(x)
            for r in hl.tile(x.size(0)):
                e = x[r, 0] + 0.0
                c = x[r, 1] + 0.0
                c += 1
                out[r, 0] = c
                (c,) = (e,)
                out[r, 1] = c if c is e else -c
                e.add_(1.0)
                out[r, 2] = c
            return out

        x = torch.ones(8, 3)
        (code,) = _codes(kernel, (x,), {"block_sizes": [4]})
        torch.testing.assert_close(
            _run(code, (x,), tmp_path), eager_reference(kernel, (x,))
        )

    @pytest.mark.parametrize("loop", [False, True])
    def test_write_through_saved_after_returning_an_input(
        self, loop: bool, tmp_path: Path
    ) -> None:
        def kernel(
            x: torch.Tensor, a: int, n: int, repeat: hl.constexpr
        ) -> torch.Tensor:
            out = torch.empty([x.size(0), 2], dtype=x.dtype, device=x.device)
            for r in hl.tile(x.size(0)):
                last = x[r, 0, 0] + 0
                saved = last.detach()
                other = x[r, 2, 0] + 0
                if a > 0:
                    last = x[r, 1, :].sum(-1)
                if repeat:
                    for _ in hl.grid(n):
                        (last,) = (other,)
                        saved += 1
                elif n > 0:
                    (last,) = (other,)
                    saved += 1
                out[r, 0] = saved
                out[r, 1] = last
            return out

        x = _input()
        (code,) = _codes(kernel, (x, 2, 3, loop), _ROLLED)
        for a, n in ((0, 0), (2, 0), (0, 1), (0, 3), (2, 3)):
            args = (x, a, n, loop)
            torch.testing.assert_close(
                _run(code, args, tmp_path), eager_reference(kernel, args)
            )

    def test_row_capture_is_a_snapshot(self, tmp_path: Path) -> None:
        def kernel(x: torch.Tensor, a: int, b: int) -> torch.Tensor:
            out = torch.empty([x.size(0)], dtype=x.dtype, device=x.device)
            for r in hl.grid(x.size(0)):
                last = x[r, 0]
                row = x[r, :] + last
                if a > 0:
                    last = x[r, :].sum(-1)
                last += 1
                total = hl.full([], 0.0, dtype=x.dtype)
                if b > 0:
                    total = row.sum(-1)
                out[r] = total + last
            return out

        x = torch.ones(8, 64)
        (code,) = _codes(kernel, (x, 2, 3), {"reduction_loops": [16]})
        for a, b in ((0, 0), (2, 0), (0, 3), (2, 3)):
            expected = (65 if a else 2) + (128 if b else 0)
            torch.testing.assert_close(
                _run(code, (x, a, b), tmp_path), torch.full((8,), float(expected))
            )

    @pytest.mark.parametrize("nested", [False, True])
    def test_while_reads_updated_view_in_same_iteration(
        self, nested: bool, tmp_path: Path
    ) -> None:
        def kernel(x: torch.Tensor, a: int, branch: hl.constexpr) -> torch.Tensor:
            out = torch.empty([x.size(0)], dtype=x.dtype, device=x.device)
            for r in hl.tile(x.size(0)):
                last = x[r, 0, 0] + 0
                saved = last.detach()
                if a > 0:
                    last = x[r, 1, :].sum(-1)
                total = hl.zeros([r], dtype=x.dtype)
                step = hl.full([], 0, dtype=torch.int32)
                while step < 2:
                    if branch:
                        if step > 0:
                            last += 1
                    else:
                        last += 1
                    total = total + saved
                    step = step + 1
                out[r] = total
            return out

        x = _input()
        (code,) = _codes(kernel, (x, 3, nested), _ROLLED)
        for a in (0, 3):
            expected = 2 * x[:, 0, 0]
            if not a:
                expected += 1 if nested else 3
            torch.testing.assert_close(_run(code, (x, a, nested), tmp_path), expected)

    @pytest.mark.parametrize("update", ["view", "base", "expand"])
    def test_singleton_view(self, update: str, tmp_path: Path) -> None:
        def kernel(x: torch.Tensor, a: int, kind: hl.constexpr) -> torch.Tensor:
            out = torch.empty([x.size(0)], dtype=x.dtype, device=x.device)
            for r in hl.tile(x.size(0)):
                last = x[r, 0, 0] + 0
                if kind == "expand":
                    # Squeezing a nonsingleton changes nothing. Expanding
                    # by a leading singleton keeps the view writable.
                    saved = last.squeeze(0).expand(1, -1)
                else:
                    saved = last.unsqueeze(1)
                if a > 0:
                    last = x[r, 1, :].sum(-1)
                if kind == "base":
                    last += 2
                else:
                    saved += 2
                if kind == "expand":
                    out[r] = last + saved.squeeze(0)
                else:
                    out[r] = last + saved.squeeze(1)
            return out

        x = _input()
        (code,) = _codes(kernel, (x, 3, update), _ROLLED)
        for a in (0, 3):
            original = x[:, 0, 0]
            expected = original + x[:, 1, :].sum(-1) + 2 if a else 2 * (original + 2)
            torch.testing.assert_close(_run(code, (x, a, update), tmp_path), expected)

    @pytest.mark.parametrize("kind", ["view", "base", "before", "method"])
    def test_squeezed_view(self, kind: str, tmp_path: Path) -> None:
        def kernel(x: torch.Tensor, a: int, mode: hl.constexpr) -> torch.Tensor:
            out = torch.empty([x.size(0)], dtype=x.dtype, device=x.device)
            for r in hl.tile(x.size(0)):
                last = (x[r, 0, 0] + 0).unsqueeze(1)
                if mode == "base":
                    saved = last.squeeze((1,))
                else:
                    saved = last.squeeze()
                if mode == "before":
                    last += 1
                elif mode == "method":
                    last.add_(1.0)
                if a > 0:
                    last = x[r, 1, :].sum(-1, keepdim=True)
                if mode == "base":
                    last += 2
                else:
                    saved += 2
                out[r] = last.squeeze(1) + saved
            return out

        x = _input()
        (code,) = _codes(kernel, (x, 3, kind), _ROLLED)
        for a in (0, 3):
            original = x[:, 0, 0] + int(kind in ("before", "method"))
            expected = original + x[:, 1, :].sum(-1) + 2 if a else 2 * (original + 2)
            torch.testing.assert_close(_run(code, (x, a, kind), tmp_path), expected)

    @pytest.mark.parametrize("write_view", [True, False])
    def test_transposed_view(self, write_view: bool, tmp_path: Path) -> None:
        def kernel(x: torch.Tensor, a: int, update_saved: hl.constexpr) -> torch.Tensor:
            out = torch.empty([x.size(0), x.size(1)], dtype=x.dtype, device=x.device)
            for r, c in hl.tile([x.size(0), x.size(1)]):
                last = x[r, c, 0] + 0
                saved = last.transpose(0, 1)
                if a > 0:
                    last = x[r, c, :].sum(-1)
                for _ in range(2):
                    if update_saved:
                        saved += 1
                    else:
                        last += 1
                out[r, c] = last + saved.transpose(0, 1)
            return out

        # Unequal dimensions catch an accidental broadcast. Distinct
        # elements distinguish an inverse permutation from a reshape.
        x = torch.arange(8 * 4 * 64, dtype=torch.float32).view(8, 4, 64)
        (code,) = _codes(kernel, (x, 3, write_view), {**_ROLLED, "block_sizes": [4, 2]})
        for a in (0, 3):
            original = x[:, :, 0]
            expected = original + x.sum(-1) + 2 if a else 2 * (original + 2)
            torch.testing.assert_close(
                _run(code, (x, a, write_view), tmp_path), expected
            )

    def test_row_uses_the_initial_value_on_every_trip(self, tmp_path: Path) -> None:
        x = torch.ones(8, 64)
        (code,) = _codes(_capture_before_loop, (x,), {"reduction_loops": [16]})
        if _get_backend() == "cute":
            actual = torch.empty(8)
            simulate_independent_fragment(code, {"x": x}, {"out": actual}, 8)
        else:
            actual = _run(code, (x,), tmp_path)
        torch.testing.assert_close(actual, torch.full((8,), 128.0))

    def test_shared_row_keeps_the_load_slots(self, tmp_path: Path) -> None:
        x = _input()[:, 1, :].contiguous()
        with cpu_render_target():
            bound = cpu_bind(
                helion.kernel(_shared_load, static_shapes=True, autotune_effort="none"),
                (x, 1, 0),
            )
            config = bound.config_spec.default_config()
            config.config.update(_ROLLED)
            if _get_backend() == "triton":
                # The complete lists saved for this program before the move.
                config.config.update(
                    indexing=["pointer"] * 4, load_eviction_policies=["first", "", ""]
                )
            code = bound.to_code(config)
            if _get_backend() == "triton":
                assert code.count("evict_first") == 4
            with bound.env, bound.host_function:
                facts = bound.host_function.device_ir.config_memory_op_facts(config)
                assert [(f.kind, f.indexing_index) for f in facts] == [
                    ("load", 0),
                    ("store", 1),
                ]
        for a, b in ((1, 0), (0, 1), (1, 1), (0, 0)):
            want = x.sum(-1) * (a + b) + x.amax(-1) * (2 - a - b)
            torch.testing.assert_close(_run(code, (x, a, b), tmp_path), want)

    @pytest.mark.parametrize(
        "fn", [_atomic_arm, _load_arm, _carry_row, _carry_row_else]
    )
    def test_effect_in_other_arm(self, fn: Callable[..., None], tmp_path: Path) -> None:
        x = torch.ones(1, 1)
        initial = torch.arange(5 * 24, dtype=torch.float32).reshape(5, 24)
        p = torch.zeros(5, 2)
        (code,) = _codes(fn, (x, initial, p), {"reduction_loops": [8]})
        assert "for roffset_" in code
        for sign in (1, -1):
            y = initial.clone()
            p.zero_()
            _run(code, (x * sign, y, p), tmp_path)
            expected = torch.zeros_like(p)
            if sign == 1:
                if fn is not _load_arm:
                    expected[0, 1] = 5
                else:
                    expected[:, 0] = initial[:, 3]
            torch.testing.assert_close(p, expected)
            torch.testing.assert_close(
                y, initial * (2 if sign < 0 else 1) + int(fn is _load_arm)
            )

    def test_long_row_keeps_its_sweep(self) -> None:
        # Too large for a single Triton block.
        args = torch.ones(1, 1), torch.empty(1, 2**20 + 1), torch.zeros(1, 2)
        (code,) = _codes(_atomic_arm, args, {"reduction_loops": [128]})
        assert "for roffset_" in code
        for loop in (n for n in ast.walk(ast.parse(code)) if isinstance(n, ast.For)):
            assert "atomic_add" not in ast.unparse(loop)

    @onlyBackends(["triton"])
    @pytest.mark.parametrize("carry", [True, False])
    def test_nested_branch_keeps_legacy_slot(self, carry: bool, tmp_path: Path) -> None:
        @helion.kernel(static_shapes=True, autotune_effort="none")
        def kernel(
            take: int,
            y: torch.Tensor,
            p: torch.Tensor,
            z: torch.Tensor,
            other: torch.Tensor,
            carried: hl.constexpr,
        ) -> torch.Tensor:
            out = torch.empty([other.size(0)], device=y.device, dtype=y.dtype)
            for r in hl.tile(y.size(0), block_size=1):
                # A host predicate leaves no scalar tensor copy in the loop.
                # That copy alone would have ruled out the old caller sweep.
                flag = take > 0
                if carried:
                    value = y[r, :]
                    for _ in range(2):
                        if flag:
                            hl.atomic_add(p, [0, 1], 1.0)
                        else:
                            value = value * 2
                    y[r, :] = value
                else:
                    for _ in range(2):
                        if flag:
                            y[r, :] = y[r, :] * 2
                        else:
                            p[r, 0] = 1.0
                        z[r, :] = z[r, :] + 1
            for r in hl.tile(other.size(0), block_size=1):
                out[r] = other[r, :].sum(-1)
            return out

        y, p, z = torch.ones(5, 24), torch.zeros(5, 2), torch.ones(5, 24)
        other = torch.ones(5, 64)
        args = (2, y, p, z, other, carry)
        with cpu_render_target():
            bound = cpu_bind(kernel, args)
            slots = bound.config_spec.reduction_loops
            assert [(s.size_hint, s.pinned) for s in slots] == [
                (24, carry),
                (64, False),
            ]
            config = helion.Config(reduction_loops=[8, 16])
            assert bound._normalized_config_copy(config).reduction_loops == [
                None if carry else 8,
                16,
            ]
            code = bound.to_code(config)
        torch.testing.assert_close(_run(code, args, tmp_path), other.sum(-1))
        assert p[0, 1] == (10 if carry else 0)
        torch.testing.assert_close(y, torch.full_like(y, 1 if carry else 4))
        torch.testing.assert_close(z, torch.full_like(z, 1 if carry else 3))

    def test_row_and_its_reduction_carried_together(self, tmp_path: Path) -> None:
        @helion.kernel(static_shapes=True, autotune_effort="none")
        def kernel(x: torch.Tensor) -> torch.Tensor:
            out = torch.empty([x.shape[0]], dtype=x.dtype, device=x.device)
            for rows in hl.tile(x.shape[0]):
                row = x[rows, 0, :]
                last = hl.zeros([rows], dtype=x.dtype)
                for _ in range(3):
                    last = row.sum(-1)
                    row = row + 1
                out[rows] = last + row.amax(-1)
            return out

        x = _input()
        with cpu_render_target():
            bound = cpu_bind(kernel, (x,))
            config = helion.Config(block_sizes=[4], reduction_loops=[16])
            assert [s.pinned for s in bound.config_spec.reduction_loops] == [True]
            code = bound.to_code(config)
        if _get_backend() == "cute":
            actual = torch.empty(8)
            simulate_independent_fragment(code, {"x": x}, {"out": actual}, 2)
        else:
            actual = _run(code, (x,), tmp_path)
        row = x[:, 0, :]
        torch.testing.assert_close(actual, (row + 2).sum(-1) + (row + 3).amax(-1))

    @pytest.mark.parametrize("nested", [False, True])
    def test_saved_config_keeps_the_next_axis(self, nested: bool) -> None:
        @helion.kernel(static_shapes=True, autotune_effort="none")
        def kernel(
            x: torch.Tensor,
            y: torch.Tensor,
            z: torch.Tensor,
            take: int,
            in_loop: hl.constexpr,
        ) -> torch.Tensor:
            out = torch.empty([3, x.shape[0]], dtype=x.dtype, device=x.device)
            for rows in hl.tile(x.shape[0]):
                last = hl.zeros([rows], dtype=x.dtype)
                if in_loop:
                    for step in hl.grid(3):
                        if take > 0:
                            last = x[rows, step, :].sum(-1)
                elif take > 0:
                    last = x[rows, 1, :].sum(-1)
                out[0, rows] = last
                out[1, rows] = y[rows, :].sum(-1)
            for rows in hl.tile(x.shape[0]):
                out[2, rows] = z[rows, :].sum(-1)
            return out

        # The 64-column sweep used to enclose the if, sharing its graph
        # with the 45-column reduction. Nested, it could not roll at all,
        # so its new slot must follow the old ones.
        with cpu_render_target():
            bound = cpu_bind(
                kernel, (_input(), torch.zeros(8, 45), torch.zeros(8, 33), 1, nested)
            )
            sizes = [s.size_hint for s in bound.config_spec.reduction_loops]
            assert sizes == ([45, 33, 64] if nested else [64, 33])
            config = helion.Config(block_sizes=[4, 4], reduction_loops=[16, 8])
            assert bound._normalized_config_copy(config).reduction_loops[:2] == [16, 8]
