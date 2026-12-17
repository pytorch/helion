from __future__ import annotations

import ast
import copy
import dataclasses
import itertools
import re
from types import SimpleNamespace
from typing import Any
from typing import Callable
from typing import Literal
from typing import cast
from unittest import mock

import pytest
import sympy
import torch
from torch.utils._sympy.functions import FloorDiv
from torch.utils._sympy.functions import PythonMod

import helion
from helion import exc
from helion._compiler import cross_loop_codegen
from helion._compiler import cross_loop_scheduler
from helion._compiler import tile_dependency
from helion._compiler.cross_loop_scheduler import ReadinessConsumer
from helion._compiler.cross_loop_scheduler import ReadinessCounterPlan
from helion._compiler.cross_loop_scheduler import ReadinessEvent
from helion._compiler.cross_loop_scheduler import ReadinessGraph
from helion._compiler.cross_loop_scheduler import ReadinessProducer
from helion._compiler.cross_loop_scheduler import StaticPipelinePlan
from helion._compiler.cross_loop_scheduler import _barrier_reasons
from helion._compiler.cross_loop_scheduler import _segmented_nested_loop_counter
from helion._compiler.cross_loop_scheduler import _select_root_barrier_edges
from helion._compiler.cross_loop_scheduler import _unordered_reuse_roots
from helion._compiler.cross_loop_scheduler import _WaitPlacement
from helion._compiler.cross_loop_scheduler import build_static_pipeline_plan
from helion._compiler.cross_loop_scheduler import choose_final_arrival_continuations
from helion._compiler.cross_loop_scheduler import choose_readiness_counters
from helion._compiler.cross_loop_scheduler import derive_final_arrival_continuations
from helion._compiler.program_id import PIDInfo
from helion._compiler.tile_dependency import CoordinateDomain
from helion._compiler.tile_dependency import CoordinateRelation
from helion._compiler.tile_dependency import DenseTaskOrder
from helion._compiler.tile_dependency import DependencyObligation
from helion._compiler.tile_dependency import Incidence
from helion._compiler.tile_dependency import KeyPartition
from helion._compiler.tile_dependency import Span
from helion._compiler.tile_dependency import TileAccess
from helion._compiler.tile_dependency import TileDependencyGraph
from helion._compiler.tile_dependency import _CoordinateRelationPiece
from helion._compiler.tile_dependency import block_symbol
from helion._compiler.tile_dependency import build_tile_dependency_graph
from helion._compiler.tile_dependency import coordinate_axis_symbol
from helion._compiler.tile_dependency import instantiate_coordinate_domains
from helion._compiler.triton.backend import TritonBackend
from helion._testing import TestCase
from helion._testing import skipIfRefEager
from helion._testing import skipIfTileIR
from helion._testing import skipUnlessBackends
from helion._testing import skipUnlessCudaBuilt
from helion._testing.cute_codegen import cuda_metadata_trace
from helion._testing.distributed_kernels import fake_group as fake_group
from helion._testing.distributed_kernels import scatter_after_local_kernel
import helion.language as hl

pytestmark = pytest.mark.cpu_only


def test_integer_fill_task_bound_preserves_hoisted_execution() -> None:
    fill = TritonBackend().full_expr(["4"], "3.75", torch.int32)
    source = (
        "pid_0 = virtual_pid\n"
        "offset_0 = pid_0\n"
        f"values = {fill}\n"
        "bound = tl.sum(values, 0)\n"
        "predicate = bound > offset_0\n"
        "if predicate:\n"
        "    out[offset_0] = int(bound)\n"
    )

    def extent(body: list[ast.stmt]) -> cross_loop_codegen._GuardedExtent | None:
        return cross_loop_codegen._guarded_extent(
            body,
            slowest=PIDInfo("pid_0", "1", "16", 0),
            block_size=1,
            inner_tasks=1,
            variant_names=frozenset({"virtual_pid"}),
            read_only=frozenset(),
            allocations={},
        )

    result = extent(ast.parse(source).body)
    assert result is not None
    assert result.live_tasks == "bound"

    def integer_full(
        shape: list[int], value: float, dtype: torch.dtype
    ) -> torch.Tensor:
        return torch.full(shape, int(value), dtype=dtype)

    def namespace() -> dict[str, Any]:
        return {
            "out": [None] * 16,
            "tl": SimpleNamespace(int32=torch.int32, sum=torch.sum),
            "helion_triton_helpers": SimpleNamespace(integer_full=integer_full),
        }

    original = namespace()
    for pid in range(16):
        exec(
            compile(source, "<original-task-bound>", "exec"),
            original | {"virtual_pid": pid},
        )
    transformed = namespace()
    hoisted = ast.fix_missing_locations(ast.Module(result.hoisted, type_ignores=[]))
    task = ast.fix_missing_locations(ast.Module(result.body, type_ignores=[]))
    exec(compile(hoisted, "<hoisted-task-bound>", "exec"), transformed)
    for pid in range(int(transformed[result.live_tasks])):
        exec(
            compile(task, "<hoisted-task>", "exec"), transformed | {"virtual_pid": pid}
        )
    assert original["out"] == transformed["out"] == [12] * 12 + [None] * 4

    # Other compiler helpers can poll or publish; naming that module is not proof.
    for name in ("triton_wait_signal", "unknown_helper"):
        assert extent(ast.parse(source.replace("integer_full", name)).body) is None


def test_integer_fill_dry_pass_keeps_the_bound_available() -> None:
    fill = TritonBackend().full_expr(["4"], "3.75", torch.int32)
    source = f"values = {fill}\nbound = tl.sum(values, 0)\ntl.store(out, bound)\n"
    guards: list[ast.If] = []
    result = cross_loop_codegen._dry_pass_rewrite(
        ast.parse(source).body, "live", frozenset(), guards
    )
    assert cross_loop_codegen._dry_pass_binds(result, guards, set())
    for name in ("triton_wait_signal", "unknown_helper"):
        guards = []
        result = cross_loop_codegen._dry_pass_rewrite(
            ast.parse(source.replace("integer_full", name)).body,
            "live",
            frozenset(),
            guards,
        )
        assert not cross_loop_codegen._dry_pass_binds(result, guards, set())


@skipUnlessBackends(["triton"])
@skipIfTileIR("TileIR does not support barrier operations")
@skipIfRefEager("tile dependencies are built only in compiled mode")
def test_hold_waits_before_the_first_scatter(fake_group: str) -> None:
    """The in-band scatter hold runs where the first scatter store's block
    starts: the roots before it write no scatter row, so their loads issue
    without it.  The launch is announced and the hold flag read before the
    first root's tasks."""
    args = (
        torch.zeros(32, 64, dtype=torch.bfloat16),
        torch.zeros(4, 8, 64, dtype=torch.bfloat16),
        torch.zeros(4, 8, dtype=torch.int32),
        torch.zeros(1, dtype=torch.int32),
        fake_group,
    )
    scatter_after_local_kernel.reset()
    with cuda_metadata_trace():
        code = scatter_after_local_kernel.bind(args).to_triton_code()
    assert code.count("_hold_after_fallback(") == 1
    body = code[code.index("def _helion_scatter_after_local_kernel(") :]
    # The task loops of roots 0 (local) and 1 (the scatter), in order.
    local, scatter = (
        m.start() for m in itertools.islice(re.finditer("for virtual_pid in", body), 2)
    )
    assert body.index("tile_dependency_peer_held = ") < local
    announce = re.search(r"tile_dependency_every_rank(_\d+)? = ", body)
    assert announce is not None
    assert announce.start() < local
    hold = body.index("_hold_after_fallback(tile_dependency_peer_state")
    assert local < hold < scatter


def _grid_then_tile(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    res = torch.empty_like(x)
    for i in hl.grid(8):
        span = hl.arange(16) + i * 16
        out[span] = x[span] + 1
    for tile in hl.tile(128, block_size=32):
        res[tile] = out[tile] * 2
    return res


@skipUnlessBackends(["triton"])
@skipIfTileIR("TileIR does not support barrier operations")
@skipIfRefEager("tile dependencies are built only in compiled mode")
def test_a_grid_index_span_keys_its_readers() -> None:
    """A grid index is the begin of a tile of its step
    (``_subscript_dense_span``): each tile of 32 continues after the pair of
    grid tasks that store it, with no root barrier."""
    config = helion.Config(pid_type="persistent_blocked", cross_loop_pipeline="static")
    with cuda_metadata_trace():
        kernel = helion.kernel(_grid_then_tile, static_shapes=True)
        code = kernel.bind((torch.empty(128),)).to_triton_code(config)
    assert "tile_dependency_root_barrier" not in code, code
    assert re.search(r"tile_dependency_continuation_task = .* // 2\n", code), code


def _reads_int16_elements_as_int8(x: torch.Tensor) -> torch.Tensor:
    (n,) = x.size()
    tmp = torch.empty_like(x)
    raw = tmp.view(torch.int8)[:n]
    out = torch.empty((n,), dtype=torch.int8, device=x.device)
    for tile in hl.tile(n):
        tmp[tile] = x[tile] + 1
    for tile in hl.tile(n):
        out[tile] = raw[tile]
    return out


def _reads_the_upper_bytes_of_the_written_half(x: torch.Tensor) -> torch.Tensor:
    (n,) = x.size()
    tmp = torch.empty_like(x)
    upper = tmp.view(torch.int8)[n // 2 : n]
    out = torch.empty((n // 2,), dtype=torch.int8, device=x.device)
    for tile in hl.tile(n // 2):
        tmp[tile] = x[tile] + 1
    for tile in hl.tile(n // 2):
        out[tile] = upper[tile]
    return out


@skipUnlessCudaBuilt()
@skipUnlessBackends(["triton"])
@skipIfTileIR("TileIR does not support barrier operations")
@skipIfRefEager("tile dependencies are built only in compiled mode")
def test_views_with_another_element_size_order_their_roots() -> None:
    """Views of other element sizes meet on bytes. An int8 view's task c
    reads the bytes the int16 task c // 2 writes, not task c's, so the pair
    waits on a readiness counter, not a continuation (a producer feeds two
    consumer tasks); and int8 bytes n/2..n-1 lie in int16 elements 0..n/2-1,
    so the second kernel's roots are ordered although their element ranges
    are apart."""
    args = (torch.zeros(256, dtype=torch.int16),)
    config = helion.Config(
        block_sizes=[16, 16],
        pid_type="persistent_blocked",
        cross_loop_pipeline="static",
    )
    with cuda_metadata_trace():
        kernel = helion.kernel(_reads_int16_elements_as_int8, static_shapes=True)
        code = kernel.bind(args).to_triton_code(config)
    assert "tile_dependency_readiness_wait" in code, code
    assert "tile_dependency_continuation_task" not in code, code
    with cuda_metadata_trace():
        kernel = helion.kernel(
            _reads_the_upper_bytes_of_the_written_half, static_shapes=True
        )
        bound = kernel.bind(args)
        code = bound.to_triton_code(bound.config_spec.default_config())
    assert "grid_barrier(" in code, code


def _slabs_and_rows_apart(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    tokens, slabs, width = x.size()
    wide = torch.empty_like(x)
    view = wide.view(tokens, 2, 16, 4)
    narrow = torch.empty_like(y)
    out = torch.empty([tokens, 16, 4], dtype=x.dtype, device=x.device)
    for r_t, r_s in hl.tile([tokens, slabs], block_size=[1, 1]):
        wide[r_t.begin, r_s.begin, :] = x[r_t.begin, r_s.begin, :] * 2
    for n_b in hl.tile(16, block_size=1):
        narrow[n_b.begin, :] = y[n_b.begin, :] + 1
    for c_t, c_b in hl.tile([tokens, 16], block_size=[tokens, 1]):
        out[c_t, c_b.begin, :] = view[c_t, 0, c_b.begin, :] + narrow[c_b.begin, :]
    return out


def _slabs_and_rows_together(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    tokens, slabs, width = x.size()
    wide = torch.empty([tokens + 1, slabs, width], dtype=x.dtype, device=x.device)
    view = wide.view(tokens + 1, 2, 16, 4)
    out = torch.empty([tokens, 16, 4], dtype=x.dtype, device=x.device)
    for r_t, r_s in hl.tile([tokens, slabs], block_size=[1, 1]):
        wide[r_t.begin, r_s.begin, :] = x[r_t.begin, r_s.begin, :] * 2
    for n_b in hl.tile(16, block_size=1):
        view[tokens, 0, n_b.begin, :] = y[n_b.begin, :] + 1
    for c_t, c_b in hl.tile([tokens, 16], block_size=[tokens, 1]):
        out[c_t, c_b.begin, :] = (
            view[c_t, 0, c_b.begin, :] + view[tokens, 0, c_b.begin, :]
        )
    return out


@skipUnlessBackends(["triton"])
@skipIfTileIR("TileIR does not support barrier operations")
@skipIfRefEager("tile dependencies are built only in compiled mode")
def test_splitting_by_covers_keeps_each_producers_keys() -> None:
    """The two kernels differ only in whether the consumer's two reads share
    an allocation, so only in the cover sets that split the consumer's event.
    The slab producer's tasks each feed several consumer keys, so it keeps
    keys of its own; splitting it from the row producer must not re-key it on
    its own reads (one key for all 16 slabs it feeds)."""

    def counter_keys(
        fn: Callable[..., torch.Tensor],
    ) -> list[tuple[tuple[int, ...], int, int | None]]:
        plans: list[StaticPipelinePlan] = []

        def plan(**kwargs: Any) -> StaticPipelinePlan:
            plans.append(build_static_pipeline_plan(**kwargs))
            return plans[-1]

        config = helion.Config(
            pid_type="persistent_blocked", cross_loop_pipeline="static"
        )
        with (
            mock.patch.object(cross_loop_codegen, "build_static_pipeline_plan", plan),
            cuda_metadata_trace(),
        ):
            kernel = helion.kernel(fn, static_shapes=True)
            kernel.bind((torch.empty(8, 4, 32), torch.empty(16, 4))).to_triton_code(
                config
            )
        return sorted(
            (
                tuple(producer.producer_root for producer in counter.producers),
                counter.readiness_key_domain.size,
                counter.uniform_arrival_count(),
            )
            for counter in plans[0].readiness_counters
        )

    together = counter_keys(_slabs_and_rows_together)
    assert together == counter_keys(_slabs_and_rows_apart), together


def _nested_site_join(x: torch.Tensor) -> torch.Tensor:
    rows, cols = x.size()
    left = torch.empty_like(x)
    right = torch.empty_like(x)
    out = torch.empty([rows], dtype=x.dtype, device=x.device)
    for tile_lc in hl.tile(cols, block_size=16):
        left[:, tile_lc] = x[:, tile_lc] + 1
    for tile_rc in hl.tile(cols, block_size=16):
        right[:, tile_rc] = x[:, tile_rc] * 2
    for tile_r in hl.tile(rows, block_size=16):
        acc = hl.zeros([tile_r], dtype=torch.float32)
        for tile_k in hl.tile(cols, block_size=16):
            acc = acc + torch.sum(left[tile_r, tile_k] + right[tile_r, tile_k], dim=1)
        out[tile_r] = acc
    return out


@skipUnlessBackends(["triton"])
@skipIfTileIR("TileIR does not support barrier operations")
@skipIfRefEager("tile dependencies are built only in compiled mode")
def test_a_nested_site_join_keeps_one_wait() -> None:
    """The consumer's inner loop reads both producers' allocations: its wait
    is placed by its site, not by what it covers, so the two producers keep
    one counter and the loop one wait."""
    plans: list[StaticPipelinePlan] = []

    def plan(**kwargs: Any) -> StaticPipelinePlan:
        plans.append(build_static_pipeline_plan(**kwargs))
        return plans[-1]

    config = helion.Config(pid_type="persistent_blocked", cross_loop_pipeline="static")
    with (
        mock.patch.object(cross_loop_codegen, "build_static_pipeline_plan", plan),
        cuda_metadata_trace(),
    ):
        kernel = helion.kernel(_nested_site_join, static_shapes=True)
        code = kernel.bind((torch.empty(64, 64),)).to_triton_code(config)
    (counter,) = plans[0].readiness_counters
    assert [p.producer_root for p in counter.producers] == [0, 1], counter
    assert all(c.consumer_site_id is not None for c in counter.consumers), counter
    assert code.count("while tile_dependency_nested_loop_wait") == 1, code


def _chunked_down(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    batch, k = x.size()
    n = w.size(0)
    act = torch.empty_like(x)
    out = torch.empty([n, batch], dtype=torch.float32, device=x.device)
    for tile_c in hl.tile(k, block_size=64):
        act[:, tile_c] = x[:, tile_c] * 2
    for tile_n in hl.tile(n, block_size=64):
        acc = hl.zeros([tile_n, batch], dtype=torch.float32)
        for tile_k in hl.tile(k, block_size=128):
            acc = hl.dot(w[tile_n, tile_k], act[:, tile_k].T, acc=acc)
        out[tile_n, :] = acc
    return out


@skipUnlessBackends(["triton"])
@skipIfTileIR("TileIR does not support barrier operations")
@skipIfRefEager("tile dependencies are built only in compiled mode")
def test_a_rebuilt_counter_keeps_its_root_entry_wait() -> None:
    """Finalization rebuilds the counters it keeps once it drops a producer or
    a wait: a new producer tuple (a subset, here all of them; the counter then
    carries order) and new consumers (their obligations may grow), here with
    equal copies of their relations.  The K loop's exact counter still reduces
    to the root-entry wait before the loop, keyed by no K step, and still
    carries order."""
    finalize = cross_loop_scheduler._without_counter_ordered_waits

    def rebuilt(counters: Any, *args: Any) -> Any:
        return tuple(
            dataclasses.replace(
                plan,
                producers=tuple(
                    dataclasses.replace(p, incidence=copy.copy(p.incidence))
                    for p in plan.producers
                ),
                consumers=tuple(
                    dataclasses.replace(c, incidence=copy.copy(c.incidence))
                    for c in plan.consumers
                ),
                carries_ordered_roots=True,
            )
            for plan in finalize(counters, *args)
        )

    plans: list[StaticPipelinePlan] = []

    def plan(**kwargs: Any) -> StaticPipelinePlan:
        plans.append(build_static_pipeline_plan(**kwargs))
        return plans[-1]

    config = helion.Config(pid_type="persistent_blocked", cross_loop_pipeline="static")
    with (
        mock.patch.object(
            cross_loop_scheduler, "_without_counter_ordered_waits", rebuilt
        ),
        mock.patch.object(cross_loop_codegen, "build_static_pipeline_plan", plan),
        cuda_metadata_trace(),
    ):
        kernel = helion.kernel(_chunked_down, static_shapes=True)
        args = (
            torch.empty(16, 1024, dtype=torch.bfloat16),
            torch.empty(512, 1024, dtype=torch.bfloat16),
        )
        code = kernel.bind(args).to_triton_code(config)
    waits = re.findall(r"tile_dependency_nested_loop_wait = .*", code)
    assert waits, code
    assert not any("offset_" in wait for wait in waits), code
    (nested,) = [
        counter
        for counter in plans[0].readiness_counters
        if counter.consumers[0].consumer_site_id is not None
    ]
    assert nested.carries_ordered_roots, nested


def _group_keyed_beside_per_token(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    tokens, hidden = x.size()
    chunks = 4
    scaled = torch.empty_like(x)
    parts = torch.empty([tokens, chunks, hidden], dtype=x.dtype, device=x.device)
    out = torch.empty_like(x)
    for tile_t, tile_h in hl.tile([tokens, hidden], block_size=[1, 64]):
        scaled[tile_t, tile_h] = x[tile_t, tile_h] * 2
    for tile_m, tile_c, tile_n in hl.tile(
        [tokens, chunks, hidden], block_size=[None, 1, 16]
    ):
        parts[tile_m, tile_c, tile_n] = (
            x[tile_m, tile_n] * w[tile_c.begin, tile_n][None, :]
        )[:, None, :]
    for tile_t, tile_h in hl.tile([tokens, hidden], block_size=[1, 64]):
        out[tile_t, tile_h] = scaled[tile_t, tile_h] + torch.sum(
            parts[tile_t, :, tile_h], dim=1
        )
    return out


@skipUnlessBackends(["triton"])
@skipIfTileIR("TileIR does not support barrier operations")
@skipIfRefEager("tile dependencies are built only in compiled mode")
def test_a_group_keyed_producer_beside_per_token_keys_its_groups() -> None:
    """Root 2's tasks are (token, group); root 0's relation keys both, root
    1's (whose task covers every token) only the group, so in their joint keys
    each root-1 task feeds every token's key.  Its event's keys coarsen to one,
    which is no all-to-all relation: the ladder plans root 1 apart, keyed by
    group (16 of its 128 tasks a key), and no root barrier orders the pair."""
    plans: list[StaticPipelinePlan] = []

    def plan(**kwargs: Any) -> StaticPipelinePlan:
        plans.append(build_static_pipeline_plan(**kwargs))
        return plans[-1]

    config = helion.Config(
        block_sizes=[4], pid_type="persistent_blocked", cross_loop_pipeline="static"
    )
    with (
        mock.patch.object(cross_loop_codegen, "build_static_pipeline_plan", plan),
        cuda_metadata_trace(),
    ):
        kernel = helion.kernel(_group_keyed_beside_per_token, static_shapes=True)
        kernel.bind((torch.empty(4, 512), torch.empty(4, 512))).to_triton_code(config)
    assert not plans[0].root_barrier_edges, plans[0]
    assert [
        (counter.readiness_key_domain.size, counter.uniform_arrival_count())
        for counter in plans[0].readiness_counters
        if [p.producer_root for p in counter.producers] == [1]
    ] == [(8, 16)], plans[0]


def _barrier_chain_read_first(x: torch.Tensor) -> torch.Tensor:
    rows, width = x.size()
    head = torch.empty_like(x)
    total = torch.empty_like(x)
    out = torch.empty_like(x)
    for h_r in hl.tile(rows, block_size=1):
        head[h_r.begin, :] = x[h_r.begin, :] + 1
    for t_r in hl.tile(rows, block_size=1):
        total[t_r.begin, :] = torch.sum(head[:, :], dim=0) + x[t_r.begin, :]
    for o_r in hl.tile(rows, block_size=1):
        early = torch.sum(head[:, :], dim=0)
        out[o_r.begin, :] = early + torch.sum(total[:, :], dim=0)
    return out


def _barrier_chain_read_last(x: torch.Tensor) -> torch.Tensor:
    rows, width = x.size()
    head = torch.empty_like(x)
    total = torch.empty_like(x)
    out = torch.empty_like(x)
    for h_r in hl.tile(rows, block_size=1):
        head[h_r.begin, :] = x[h_r.begin, :] + 1
    for t_r in hl.tile(rows, block_size=1):
        total[t_r.begin, :] = torch.sum(head[:, :], dim=0) + x[t_r.begin, :]
    for o_r in hl.tile(rows, block_size=1):
        late = torch.sum(total[:, :], dim=0)
        out[o_r.begin, :] = late + torch.sum(head[:, :], dim=0)
    return out


@skipUnlessBackends(["triton"])
@skipIfTileIR("TileIR does not support barrier operations")
@skipIfRefEager("tile dependencies are built only in compiled mode")
def test_a_transitive_barrier_elides_only_a_later_read() -> None:
    """Every task of root 2 reads all of roots 0 and 1, and root 1 all of root
    0: three all-to-all pairs, and 0 -> 1 -> 2 orders 0 before 2.  Root 2's
    wait on root 1 sits at its first read of root 1's data, so it stands in
    for the 0 -> 2 barrier only if that read comes first; read root 0's data
    first and 0 -> 2 keeps its own barrier, at that read."""

    def plan_of(fn: Callable[..., torch.Tensor]) -> tuple[StaticPipelinePlan, str]:
        plans: list[StaticPipelinePlan] = []

        def plan(**kwargs: Any) -> StaticPipelinePlan:
            plans.append(build_static_pipeline_plan(**kwargs))
            return plans[-1]

        config = helion.Config(
            pid_type="persistent_blocked", cross_loop_pipeline="static"
        )
        with (
            mock.patch.object(cross_loop_codegen, "build_static_pipeline_plan", plan),
            cuda_metadata_trace(),
        ):
            kernel = helion.kernel(fn, static_shapes=True)
            code = kernel.bind((torch.empty(8, 16),)).to_triton_code(config)
        return plans[0], code

    def spins(code: str) -> tuple[str, dict[int, int]]:
        """Root 2's body, and where in it it spins on each producer's barrier
        (roots 0 and 1 arrive in program order)."""
        main = code[code.index("def _helion_") :]
        slots = re.findall(
            r"tl\.atomic_add\((tile_dependency_state[^,]*), 1, sem='release'", main
        )
        body = code[code.index("def tile_dependency_root_2(") : code.index(main)]
        at = {}
        for producer, slot in enumerate(slots[:2]):
            wait = re.search(
                r"(tile_dependency_root_barrier_wait\w*) = tl\.inline_asm_elementwise"
                r"\(asm='ld\.acquire[^']*', constraints='=r,l', args=\["
                + re.escape(slot)
                + r"\]",
                body,
            )
            if wait is not None:
                at[producer] = body.index(f"while {wait.group(1)} ")
        return body, at

    first, code = plan_of(_barrier_chain_read_first)
    assert first.root_barrier_edges == {(0, 1), (0, 2), (1, 2)}, first
    body, at = spins(code)
    # Root 0's own barrier, waited at the read of its data.
    assert at.keys() == {0, 1}, body
    assert at[0] < body.index("tl.load(head") < at[1] < body.index("tl.load(total"), (
        body
    )
    last, code = plan_of(_barrier_chain_read_last)
    assert last.root_barrier_edges == {(0, 1), (1, 2)}, last
    body, at = spins(code)
    # Root 1's wait, at the first read, covers root 0's data too.
    assert at.keys() == {1}, body
    assert at[1] < body.index("tl.load(total") < body.index("tl.load(head"), body


def _writes_the_two_halves(x: torch.Tensor) -> torch.Tensor:
    (n,) = x.size()
    out = torch.empty_like(x)
    for tile in hl.tile(n // 32, block_size=1):
        lower = tile.begin * 32 + hl.arange(16)
        out[lower] = hl.load(x, [lower]) + 1
    for tile in hl.tile(n // 32, block_size=1):
        upper = tile.begin * 32 + 16 + hl.arange(16)
        out[upper] = hl.load(x, [upper]) * 2
    return out


@skipUnlessBackends(["triton"])
@skipIfTileIR("TileIR does not support barrier operations")
@skipIfRefEager("tile dependencies are built only in compiled mode")
def test_a_dependency_with_an_empty_relation_orders_nothing() -> None:
    """The loops write the two halves of each 32-element block of ``out``:
    the roots' regions overlap, but their write-after-write dependency's
    relation is empty, so neither waits on the other."""
    config = helion.Config(pid_type="persistent_blocked", cross_loop_pipeline="static")
    with cuda_metadata_trace():
        kernel = helion.kernel(_writes_the_two_halves, static_shapes=True)
        code = kernel.bind((torch.zeros(256),)).to_triton_code(config)
    assert "grid_barrier(" not in code, code
    assert "tile_dependency_root_barrier_wait" not in code, code
    assert "tile_dependency_readiness_wait" not in code, code


def _nested_window(x: torch.Tensor) -> torch.Tensor:
    (n,) = x.size()
    tmp = torch.empty_like(x)
    out = torch.empty_like(x)
    for t in hl.tile(n, block_size=16):
        tmp[t] = x[t] + 1
    for g in hl.tile(n // 64, block_size=1):
        for k in hl.tile(4, block_size=1):
            base = g.begin * 64 + k.begin * 16
            out[base + hl.arange(16)] = hl.load(tmp, [base + hl.arange(16)]) * 2
    return out


def _root_window(x: torch.Tensor) -> torch.Tensor:
    (n,) = x.size()
    tmp = torch.empty_like(x)
    out = torch.empty_like(x)
    for t in hl.tile(n, block_size=16):
        tmp[t] = x[t] + 1
    for c in hl.tile(n // 64, block_size=1):
        base = c.begin * 64
        out[base + hl.arange(64)] = hl.load(tmp, [base + hl.arange(64)]) * 2
    return out


def _plan_class(
    fn: Callable[[torch.Tensor], torch.Tensor],
    relation: Callable[..., list[tuple[sympy.Expr, sympy.Expr, int]]],
) -> int:
    """How ``fn``'s read of the 16 producer tasks waits when its relation's
    pieces are ``relation(*consumer coordinates)``: 0 keyed counter, 1 single
    key over some producers, 2 every producer task before every consumer task
    (a whole-root counter or a root barrier: the same task pairs)."""
    original = cross_loop_scheduler.instantiate_symbolic_dependencies
    plans = []

    def relations(graph: TileDependencyGraph, **kwargs: Any) -> Any:
        result = []
        for dependency in original(graph, **kwargs):
            assert dependency.incidence is not None
            items = dependency.incidence.items_by_key
            coordinates = [
                coordinate_axis_symbol(a) for a in items.source_domain.axis_order
            ]
            (axis,) = items.target_domain.axis_order
            full = tuple((a, 0, c, 1) for a, c in items.source_domain.axis_counts_items)
            pieces = tuple(
                _CoordinateRelationPiece(full, ((axis, begin, end, step),))
                for begin, end, step in relation(*coordinates)
            )
            incidence = Incidence.from_fibers(
                CoordinateRelation(items.source_domain, items.target_domain, pieces)
            )
            result.append(dataclasses.replace(dependency, incidence=incidence))
        return tuple(result)

    def plan(**kwargs: Any) -> StaticPipelinePlan:
        plans.append(build_static_pipeline_plan(**kwargs))
        return plans[-1]

    config = helion.Config(pid_type="persistent_blocked", cross_loop_pipeline="static")
    with (
        mock.patch.object(
            cross_loop_scheduler, "instantiate_symbolic_dependencies", relations
        ),
        mock.patch.object(cross_loop_codegen, "build_static_pipeline_plan", plan),
        cuda_metadata_trace(),
    ):
        kernel = helion.kernel(fn, static_shapes=True)
        kernel.bind((torch.empty(256),)).to_triton_code(config)
    (counter,) = plans[0].readiness_counters or (None,)
    if counter is None or counter.uniform_arrival_count() == 16:
        return 2
    return 0 if counter.readiness_key_domain.size > 1 else 1


@skipUnlessBackends(["triton"])
@skipIfTileIR("TileIR does not support barrier operations")
@skipIfRefEager("tile dependencies are built only in compiled mode")
def test_a_finer_relation_never_takes_a_weaker_plan() -> None:
    """Refining a relation never weakens its plan (keyed < single key < every
    producer before every consumer): a relation the scheduler cannot key steps
    down its ladder (one box per consumer task: the hull over a nested loop,
    over a source box's pieces and steps, its aligned blocks; then one key
    over everything) before a root barrier.  Producer task p of 16 writes
    tmp[16p:16p+16].  Nested task (g, k) of 4 x 4 reads tmp[64g+16k:+16],
    producer 4g+k; root task c of 4 reads tmp[64c:+64], producers 4c..4c+3."""
    nested = {
        "point": lambda g, k: [(4 * g + k, 4 * g + k + 1, 1)],
        "floor_point": lambda g, k: [
            (4 * g + 2 * FloorDiv(k, 2), 4 * g + 2 * FloorDiv(k, 2) + 1, 1)
        ],
        # The same set as point (no wrap for g, k < 4), with no monotone hull.
        "wrapped": lambda g, k: [
            (PythonMod(4 * g + k, 16), PythonMod(4 * g + k, 16) + 1, 1)
        ],
        "block": lambda g, k: [(4 * g, 4 * g + 4, 1)],
        "everything": lambda g, k: [(sympy.Integer(0), sympy.Integer(16), 1)],
    }
    root = {
        "strided_pair": lambda c: [(4 * c, 4 * c + 4, 2)],
        "two_points": lambda c: [(4 * c, 4 * c + 1, 1), (4 * c + 2, 4 * c + 3, 1)],
        "first_three": lambda c: [(4 * c, 4 * c + 3, 1)],
        "block": lambda c: [(4 * c, 4 * c + 4, 1)],
        "everything": lambda c: [(sympy.Integer(0), sympy.Integer(16), 1)],
        # Every consumer task reads producers 0..9: a constant partial box.
        "first_ten": lambda c: [(sympy.Integer(0), sympy.Integer(10), 1)],
        "first_ten_and_window": lambda c: [
            (sympy.Integer(0), sympy.Integer(10), 1),
            (2 * c, 2 * c + 5, 1),
        ],
    }
    classes = {
        **{f"nested {n}": _plan_class(_nested_window, r) for n, r in nested.items()},
        **{f"root {n}": _plan_class(_root_window, r) for n, r in root.items()},
    }
    for fine, coarse in (
        ("nested point", "nested block"),
        ("nested floor_point", "nested block"),
        ("nested block", "nested everything"),
        ("nested wrapped", "nested everything"),
        # The same set: a remainder that never wraps is its dividend.
        ("nested wrapped", "nested point"),
        ("root strided_pair", "root block"),
        ("root two_points", "root block"),
        ("root first_three", "root block"),
        ("root block", "root everything"),
        ("root first_ten", "root first_ten_and_window"),
        ("root first_ten_and_window", "root everything"),
    ):
        assert classes[fine] <= classes[coarse], classes
    assert classes == {
        "nested point": 0,
        "nested floor_point": 0,
        "nested wrapped": 0,
        "nested block": 0,
        "nested everything": 2,
        "root strided_pair": 0,
        "root two_points": 0,
        "root first_three": 0,
        "root block": 0,
        "root everything": 2,
        "root first_ten": 1,
        "root first_ten_and_window": 1,
    }, classes


def _window_and_scale(x: torch.Tensor) -> torch.Tensor:
    (n,) = x.size()
    tmp = torch.empty_like(x)
    scale = torch.empty_like(x)
    out = torch.empty_like(x)
    for t in hl.tile(n, block_size=16):
        tmp[t] = x[t] + 1
    for t in hl.tile(16, block_size=16):
        scale[t] = x[t] * 3
    for c in hl.tile(n // 64, block_size=1):
        base = c.begin * 64
        window = hl.load(tmp, [base + hl.arange(64)])
        out[base + hl.arange(64)] = window * hl.load(scale, [hl.arange(16)]).sum()
    return out


@skipUnlessBackends(["triton"])
@skipIfTileIR("TileIR does not support barrier operations")
@skipIfRefEager("tile dependencies are built only in compiled mode")
def test_a_coarsened_relation_keeps_its_own_wait() -> None:
    """Root task c of 4 reads tmp[64c:+64] (here a wrapped relation with no
    counter, which the ladder coarsens to every producer task) and all of the
    one-task root's scale.  Joined into one counter, the two would wait
    together at the first read of either; apart, each is its producer's root
    barrier, waited for at its own reads."""
    original = cross_loop_scheduler.instantiate_symbolic_dependencies
    plans = []

    def relations(graph: TileDependencyGraph, **kwargs: Any) -> Any:
        result = []
        for dependency in original(graph, **kwargs):
            assert dependency.incidence is not None
            items = dependency.incidence.items_by_key
            if dependency.producer_root == 0:
                (c,) = items.source_domain.axis_order
                (axis,) = items.target_domain.axis_order
                begin = PythonMod(4 * coordinate_axis_symbol(c) + 4, 16)
                wrapped = _CoordinateRelationPiece(
                    ((c, 0, 4, 1),), ((axis, begin, begin + 4, 1),)
                )
                incidence = Incidence.from_fibers(
                    CoordinateRelation(
                        items.source_domain, items.target_domain, (wrapped,)
                    )
                )
                dependency = dataclasses.replace(dependency, incidence=incidence)
            result.append(dependency)
        return tuple(result)

    def plan(**kwargs: Any) -> StaticPipelinePlan:
        plans.append(build_static_pipeline_plan(**kwargs))
        return plans[-1]

    config = helion.Config(pid_type="persistent_blocked", cross_loop_pipeline="static")
    with (
        mock.patch.object(
            cross_loop_scheduler, "instantiate_symbolic_dependencies", relations
        ),
        mock.patch.object(cross_loop_codegen, "build_static_pipeline_plan", plan),
        cuda_metadata_trace(),
    ):
        kernel = helion.kernel(_window_and_scale, static_shapes=True)
        kernel.bind((torch.empty(256),)).to_triton_code(config)
    assert plans[0].root_barrier_edges == {(0, 2), (1, 2)}, plans[0]
    assert not plans[0].readiness_counters, plans[0]


def _three_reads(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    (n,) = x.size()
    tmp, tmp2, tmp3 = torch.empty_like(x), torch.empty_like(x), torch.empty_like(x)
    out, out2, out3 = torch.empty_like(x), torch.empty_like(x), torch.empty_like(x)
    for t in hl.tile(n, block_size=16):
        tmp[t] = x[t] + 1
        tmp2[t] = x[t] + 2
        tmp3[t] = x[t] + 3
    for g in hl.tile(n // 64, block_size=1):
        base = g.begin * 64
        out2[base + hl.arange(64)] = hl.load(tmp2, [base + hl.arange(64)]) * 3
        for k in hl.tile(4, block_size=1):
            inner = base + k.begin * 16
            out[inner + hl.arange(16)] = hl.load(tmp, [inner + hl.arange(16)]) * 2
    for c in hl.tile(n // 64, block_size=1):
        base = c.begin * 64
        out3[base + hl.arange(64)] = hl.load(tmp3, [base + hl.arange(64)]) * 4
    return out, out2, out3


def _three_reads_plan(
    wrapped_third: bool = False, third_yields_to_nested: bool = False
) -> StaticPipelinePlan:
    """_three_reads' plan, root 1's nested read of tmp at producer
    4 g + 2 (k // 2): no counter of its own, a keyed one a rung up (rung 1 joins
    each g's four tasks), beside root 1's exact read of tmp2 in the same root
    pair.  ``wrapped_third``: root 2's read of tmp3 at a wrapped relation (no
    counter, and only the all-to-all a rung up); ``third_yields_to_nested``:
    a plan with a counter at root 1's nested site loses root 2's counter."""
    original = cross_loop_scheduler.instantiate_symbolic_dependencies
    finalize = cross_loop_scheduler._finalize_emitted_synchronization
    plans = []

    def piece(items: CoordinateRelation, begin: object, width: int) -> Incidence:
        (axis,) = items.target_domain.axis_order
        bounds = tuple((a, 0, n, 1) for a, n in items.source_domain.axis_counts_items)
        return Incidence.from_fibers(
            CoordinateRelation(
                items.source_domain,
                items.target_domain,
                (_CoordinateRelationPiece(bounds, ((axis, begin, begin + width, 1),)),),
            )
        )

    def relations(graph: TileDependencyGraph, **kwargs: Any) -> Any:
        result = []
        for dependency in original(graph, **kwargs):
            assert dependency.incidence is not None
            items = dependency.incidence.items_by_key
            coordinates = [
                coordinate_axis_symbol(a) for a in items.source_domain.axis_order
            ]
            if len(coordinates) == 2:
                g, k = coordinates
                incidence = piece(items, 4 * g + 2 * FloorDiv(k, 2), 1)
                dependency = dataclasses.replace(dependency, incidence=incidence)
            elif dependency.consumer_root == 2 and wrapped_third:
                incidence = piece(items, PythonMod(4 * coordinates[0] + 4, 16), 4)
                dependency = dataclasses.replace(dependency, incidence=incidence)
            result.append(dependency)
        return tuple(result)

    def finalize_with_yield(**kwargs: Any) -> Any:
        counters = kwargs["readiness_counters"]
        if third_yields_to_nested and any(
            consumer.consumer_site_id is not None
            for counter in counters
            for consumer in counter.consumers
        ):
            kwargs["readiness_counters"] = tuple(
                counter
                for counter in counters
                if all(consumer.consumer_root != 2 for consumer in counter.consumers)
            )
        return finalize(**kwargs)

    def plan(**kwargs: Any) -> StaticPipelinePlan:
        plans.append(build_static_pipeline_plan(**kwargs))
        return plans[-1]

    config = helion.Config(pid_type="persistent_blocked", cross_loop_pipeline="static")
    with (
        mock.patch.object(
            cross_loop_scheduler, "instantiate_symbolic_dependencies", relations
        ),
        mock.patch.object(
            cross_loop_scheduler,
            "_finalize_emitted_synchronization",
            finalize_with_yield,
        ),
        mock.patch.object(cross_loop_codegen, "build_static_pipeline_plan", plan),
        cuda_metadata_trace(),
    ):
        kernel = helion.kernel(_three_reads, static_shapes=True)
        kernel.bind((torch.empty(256),)).to_triton_code(config)
    return plans[0]


@skipUnlessBackends(["triton"])
@skipIfTileIR("TileIR does not support barrier operations")
@skipIfRefEager("tile dependencies are built only in compiled mode")
def test_a_bystander_lets_its_pair_retry() -> None:
    """Root 1's exact read of tmp2 loses its counter only to the (0, 1) barrier
    the nested read's failure puts there: no cause of its own, it is not a
    reason to give up the pair.  The nested read retries a rung up and both
    keep keyed counters."""
    plan = _three_reads_plan()
    assert not plan.root_barrier_edges, plan
    assert sorted(
        (consumer.consumer_root, consumer.consumer_site_id is not None)
        for counter in plan.readiness_counters
        for consumer in counter.consumers
    ) == [(1, False), (1, True), (2, False)], plan


@skipUnlessBackends(["triton"])
@skipIfTileIR("TileIR does not support barrier operations")
@skipIfRefEager("tile dependencies are built only in compiled mode")
def test_a_trial_that_costs_a_counter_is_declined() -> None:
    """A rung that gives root 1's nested read a counter but costs root 2's read
    its counter trades one barrier for another: the ladder keeps the plan it
    had."""
    plan = _three_reads_plan(third_yields_to_nested=True)
    assert plan.root_barrier_edges == {(0, 1)}, plan
    assert [
        consumer.consumer_root
        for counter in plan.readiness_counters
        for consumer in counter.consumers
    ] == [2], plan


@skipUnlessBackends(["triton"])
@skipIfTileIR("TileIR does not support barrier operations")
@skipIfRefEager("tile dependencies are built only in compiled mode")
def test_a_rung_that_buys_nothing_is_reverted() -> None:
    """Root 2's wrapped read gains nothing a rung up (the all-to-all is its
    root barrier) while root 1's nested read gains a counter: the trial keeps
    only the coarsening it covers, so root 2's barrier reports its own
    relation's failure, not the rung's."""
    plan = _three_reads_plan(wrapped_third=True)
    assert plan.root_barrier_edges == {(0, 2)}, plan
    assert list(plan.barrier_reasons.values()) == [
        "the readiness keys do not invert to the producer's tasks"
    ], plan.barrier_reasons


def _window_and_prefix(x: torch.Tensor) -> torch.Tensor:
    (n,) = x.size()
    tmp, tmp2, out = torch.empty_like(x), torch.empty_like(x), torch.empty_like(x)
    for t in hl.tile(n, block_size=16):
        tmp[t] = x[t] + 1
    for t in hl.tile(n, block_size=16):
        tmp2[t] = x[t] + 2
    for c in hl.tile(n // 64, block_size=1):
        base = c.begin * 64
        window = hl.load(tmp, [base + hl.arange(64)])
        out[base + hl.arange(64)] = window + hl.load(tmp2, [base + hl.arange(64)])
    return out


@skipUnlessBackends(["triton"])
@skipIfTileIR("TileIR does not support barrier operations")
@skipIfRefEager("tile dependencies are built only in compiled mode")
def test_a_relation_apart_from_a_failing_one_keeps_its_counter() -> None:
    """Root task c of 4 reads root 0's tasks 4c..4c+3 (keyed) and, here, root
    1's tasks 0..4c+3: a prefix, whose producer tasks publish to no fixed
    number of keys.  Joined in one consumer quotient, the prefix fails both;
    planned apart, root 0's relation keeps its keyed counter and only root 1's
    pair takes a barrier."""
    original = cross_loop_scheduler.instantiate_symbolic_dependencies
    plans = []

    def relations(graph: TileDependencyGraph, **kwargs: Any) -> Any:
        result = []
        for dependency in original(graph, **kwargs):
            assert dependency.incidence is not None
            items = dependency.incidence.items_by_key
            (c,) = (coordinate_axis_symbol(a) for a in items.source_domain.axis_order)
            (axis,) = items.target_domain.axis_order
            begin = 4 * c if dependency.producer_root == 0 else sympy.Integer(0)
            bounds = tuple(
                (a, 0, n, 1) for a, n in items.source_domain.axis_counts_items
            )
            relation = CoordinateRelation(
                items.source_domain,
                items.target_domain,
                (_CoordinateRelationPiece(bounds, ((axis, begin, 4 * c + 4, 1),)),),
            )
            result.append(
                dataclasses.replace(
                    dependency, incidence=Incidence.from_fibers(relation)
                )
            )
        return tuple(result)

    def plan(**kwargs: Any) -> StaticPipelinePlan:
        plans.append(build_static_pipeline_plan(**kwargs))
        return plans[-1]

    config = helion.Config(pid_type="persistent_blocked", cross_loop_pipeline="static")
    with (
        mock.patch.object(
            cross_loop_scheduler, "instantiate_symbolic_dependencies", relations
        ),
        mock.patch.object(cross_loop_codegen, "build_static_pipeline_plan", plan),
        cuda_metadata_trace(),
    ):
        kernel = helion.kernel(_window_and_prefix, static_shapes=True)
        kernel.bind((torch.empty(256),)).to_triton_code(config)
    assert plans[0].root_barrier_edges == {(1, 2)}, plans[0]
    ((producer,),) = [counter.producers for counter in plans[0].readiness_counters]
    assert producer.producer_root == 0, plans[0]
    assert plans[0].readiness_counters[0].readiness_key_domain.size == 4, plans[0]


def _merge_then_gemv(
    att: torch.Tensor, o: torch.Tensor, w: torch.Tensor
) -> torch.Tensor:
    out = torch.empty([o.size(0), w.size(0)], dtype=torch.float32, device=o.device)
    heads = o.view(o.size(0), att.size(0), att.size(2), att.size(3))
    for tile_g, tile_t in hl.tile([att.size(0), att.size(1)], block_size=[1, 1]):
        heads[tile_t.begin, tile_g.begin, :, :] = att[tile_g.begin, tile_t.begin].to(
            o.dtype
        )
    for tile_n in hl.tile(w.size(0), block_size=64):
        acc = hl.zeros([tile_n, o.size(0)], dtype=torch.float32)
        for tile_k in hl.tile(o.size(1), block_size=128):
            acc = hl.dot(w[tile_n, tile_k], o[:, tile_k].permute(1, 0), acc=acc)
        out[:, tile_n] = acc.permute(1, 0)
    return out


@skipUnlessBackends(["triton"])
@skipIfTileIR("TileIR does not support barrier operations")
@skipIfRefEager("tile dependencies are built only in compiled mode")
def test_a_mixed_radix_needs_a_chain_of_divisors() -> None:
    """A coordinate divided by d_1 | d_2 | ... becomes one digit per place;
    divisors that do not nest (4 and 6) leave it whole."""
    domain = _domain((0, 96))
    x = coordinate_axis_symbol(0)

    def unknowns(*indices: sympy.Expr) -> Any:
        return tile_dependency._Unknowns.of(
            domain, tuple(tile_dependency.Range(i, i + 1) for i in indices)
        )

    chain = unknowns(FloorDiv(x, 24), PythonMod(x, 8), PythonMod(x, 4))
    places, digits = chain.splits[x]
    assert places == (1, 4, 8, 24)
    assert [chain.counts[u] for u in digits] == [4, 2, 3, 4]
    loose = unknowns(FloorDiv(x, 4), FloorDiv(x, 6))
    assert x not in loose.splits
    assert loose.counts[x] == 96


def test_counters_of_one_key_space_merge() -> None:
    """Two counters whose producers arrive on the same keys (one spelled with a
    size-1 key axis, another event's numbering) are one counter: its consumer
    waits once, for both obligations.  A counter of other arrivals stays."""
    producer_root = _domain((10, 4), identity=0)
    consumer_root = _domain((20, 4), identity=1)
    pairs = tuple((key, key) for key in range(4))
    spelled = _domain((0, 4), (1, 1), kind="event", identity=0)
    plain = _domain((0, 4), kind="event", identity=1)
    other = _domain((0, 4), kind="event", identity=2)

    def counter(
        keys: CoordinateDomain,
        obligation: int,
        arrivals: tuple[tuple[int, int], ...] = pairs,
    ) -> ReadinessCounterPlan:
        return ReadinessCounterPlan(
            (_producer(0, _point_relation(keys, producer_root, arrivals)),),
            (
                _consumer(
                    1,
                    _point_relation(consumer_root, keys, pairs),
                    obligations=frozenset({(obligation, None, None)}),
                ),
            ),
        )

    shifted = tuple((key, (key + 1) % 4) for key in range(4))
    merged = cross_loop_scheduler._merged_identical_counters(
        (counter(spelled, 0), counter(plain, 1), counter(other, 2, shifted)),
        lambda _work: True,
    )
    assert len(merged) == 2
    (consumer,) = merged[0].consumers
    assert consumer.covered_obligations == {(0, None, None), (1, None, None)}
    assert merged[0].readiness_key_domain.axis_counts_items == ((0, 4),)
    assert merged[1].consumers[0].covered_obligations == {(2, None, None)}


def test_last_ordinal_by_source_is_the_enumerated_maximum() -> None:
    """A key's last position in a task order, derived symbolically, is the
    largest ordinal of its tasks (enumeration is the oracle): block keys in
    either PID order, strided ranges, overlapping pieces (the larger corner),
    a range clipped at the domain's end and a range entered through a quotient
    of the key.  An L2-grouped order has no closed form."""
    from helion._testing import tile_dependency_oracle as oracle

    tasks = _domain((10, 56), (11, 8), identity=0)
    keys = _domain((0, 14), kind="event", identity=0)
    k = coordinate_axis_symbol(0)

    def items(*pieces: tuple[tuple[int, int], tuple[Any, ...], tuple[Any, ...]]):
        return CoordinateRelation(
            keys,
            tasks,
            tuple(
                _CoordinateRelationPiece(((0, *box, 1),), (n, m))
                for box, n, m in pieces
            ),
        )

    block = items(((0, 14), (10, 4 * k, 4 * k + 4, 1), (11, 0, 8, 1)))
    quotient = 8 * FloorDiv(k, 2)
    cases = [
        block,
        items(((0, 14), (10, k, k + 43, 14), (11, 0, 8, 1))),
        items(
            ((0, 14), (10, 4 * k, 4 * k + 4, 1), (11, 0, 1, 1)),
            ((0, 7), (10, 4 * k, 4 * k + 1, 1), (11, 7, 8, 1)),
        ),
        items(((0, 14), (10, 4 * k, sympy.Min(4 * k + 6, 56), 1), (11, 2, 5, 1))),
        items(((0, 14), (10, quotient, quotient + 8, 1), (11, 0, 8, 1))),
    ]
    key_points, task_points = oracle.Points.of(keys, {}), oracle.Points.of(tasks, {})
    for pid_order in ((10, 11), (11, 10)):
        order = DenseTaskOrder.from_pid(tasks, pid_order)
        assert order is not None
        ordinals = order.ordinal_by_task.target_domain
        ordinal_points = oracle.Points.of(ordinals, {})
        values = ordinal_points.coordinates[ordinals.axis_order[0]]
        ordinal = values[
            oracle.relation_matrix(
                order.ordinal_by_task, task_points, ordinal_points, {}
            ).argmax(axis=1)
        ]
        for relation in cases:
            last = relation.last_ordinal_by_source(order.ordinal_by_task)
            assert last is not None, relation
            held = oracle.relation_matrix(relation, key_points, task_points, {})
            derived = oracle.relation_matrix(last, key_points, ordinal_points, {})
            for key in range(14):
                assert derived[key].sum() == 1, (relation, key)
                assert values[derived[key].argmax()] == ordinal[held[key]].max(), (
                    relation,
                    pid_order,
                    key,
                )
    grouped = DenseTaskOrder.from_pid(tasks, (10, 11), l2_group_size=4)
    assert grouped is not None
    assert block.last_ordinal_by_source(grouped.ordinal_by_task) is None


def test_a_counter_wait_orders_what_its_producer_waited_for() -> None:
    """Root 1 waits on root 0's barrier before its arrivals on a counter root 2
    waits on in every task: root 2's own wait on root 0's counter is redundant
    (dropped, its obligation joining the carrying wait), as are root 0's
    arrivals on a counter root 1 also arrives on.  Not without the barrier
    order, nor when the carrying wait skips tasks.  The plan records that it
    carries (its producers' arrivals must release)."""
    roots = [_domain((10 + root, 4), identity=root) for root in range(3)]
    keys = _domain((0, 4), kind="event", identity=0)
    pairs = tuple((key, key) for key in range(4))
    first, carried = (0, None, None), (1, None, None)

    def counter(
        producer: int, obligation: DependencyObligation, waits=pairs
    ) -> ReadinessCounterPlan:
        return ReadinessCounterPlan(
            (_producer(producer, _point_relation(keys, roots[producer], pairs)),),
            (
                _consumer(
                    2,
                    _point_relation(roots[2], keys, waits),
                    obligations=frozenset({obligation}),
                ),
            ),
        )

    pair_obligations = {(0, 2): frozenset({first}), (1, 2): frozenset({carried})}
    counters = (counter(0, first), counter(1, carried))
    (kept,) = cross_loop_scheduler._without_counter_ordered_waits(
        counters, {(0, 1)}, pair_obligations, _WaitPlacement()
    )
    assert kept.producers[0].producer_root == 1
    assert kept.consumers[0].covered_obligations == {first, carried}
    assert kept.carries_ordered_roots
    unordered = cross_loop_scheduler._without_counter_ordered_waits(
        counters, set(), pair_obligations, _WaitPlacement()
    )
    assert unordered == counters
    partial = (counter(0, first), counter(1, carried, pairs[:3]))
    assert (
        cross_loop_scheduler._without_counter_ordered_waits(
            partial, {(0, 1)}, pair_obligations, _WaitPlacement()
        )
        == partial
    )
    # One counter both roots arrive on: root 0's arrivals go.
    join = dataclasses.replace(
        counters[1],
        producers=(counters[0].producers[0], counters[1].producers[0]),
        consumers=(
            dataclasses.replace(
                counters[1].consumers[0],
                covered_obligations=frozenset({first, carried}),
            ),
        ),
    )
    (single,) = cross_loop_scheduler._without_counter_ordered_waits(
        (join,), {(0, 1)}, pair_obligations, _WaitPlacement()
    )
    assert [producer.producer_root for producer in single.producers] == [1]
    assert single.consumers == join.consumers
    assert single.carries_ordered_roots


@skipUnlessBackends(["triton"])
@skipIfTileIR("TileIR does not support barrier operations")
@skipIfRefEager("tile dependencies are built only in compiled mode")
def test_a_one_key_counter_keeps_its_producer_inline() -> None:
    """The K loop reads every head the merge writes: its wait is one counter of
    all 16 merge tasks. Publishing it is one address, like a root arrival, so
    the merge's single-trip task stays inline (a noinline call costs the whole
    kernel registers)."""
    args = (
        torch.empty(2, 8, 8, 128),
        torch.empty(8, 2048, dtype=torch.bfloat16),
        torch.empty(1024, 2048, dtype=torch.bfloat16),
    )
    for pipeline in ("static", "dynamic"):
        config = helion.Config(
            pid_type="persistent_blocked", cross_loop_pipeline=pipeline
        )
        with cuda_metadata_trace():
            kernel = helion.kernel(_merge_then_gemv, static_shapes=True)
            code = kernel.bind(args).to_triton_code(config)
        assert "tile_dependency_nested_loop_wait" in code, code
        assert "noinline=True" not in code, code


def _domain(
    *axis_specs: tuple[Any, ...],
    kind: Literal[
        "site", "allocation", "event", "task_order", "worker", "value"
    ] = "site",
    identity: int | None = None,
    allow_empty: bool = False,
) -> CoordinateDomain:
    return CoordinateDomain(
        tuple(spec[0] for spec in axis_specs),
        tuple((spec[0], spec[1]) for spec in axis_specs),
        tuple((spec[0], spec[2]) for spec in axis_specs if len(spec) == 3),
        kind=kind,
        identity=identity,
        _allow_empty=allow_empty,
    )


def _full_point_map(
    source: CoordinateDomain,
    target: CoordinateDomain,
    *target_coordinates: sympy.Expr,
) -> CoordinateRelation:
    return CoordinateRelation.point_map(
        source,
        target,
        (
            (
                tuple(
                    (axis, 0, source.axis_count_expressions[axis], 1)
                    for axis in source.axis_order
                ),
                target_coordinates,
            ),
        ),
    )


def _point_pairs(
    source: CoordinateDomain,
    target: CoordinateDomain,
    pairs: tuple[tuple[int, int], ...],
) -> CoordinateRelation:
    """Build a finite 1-D relation without materializing its result."""
    (source_axis,) = source.axis_order
    return CoordinateRelation.point_map(
        source,
        target,
        tuple(
            (((source_axis, source_point, source_point + 1, 1),), (target_point,))
            for source_point, target_point in pairs
        ),
    )


def _dense(
    domain: CoordinateDomain,
    axis_order: tuple[int, ...] | None = None,
) -> DenseTaskOrder:
    order = DenseTaskOrder.from_pid(domain, axis_order or domain.axis_order)
    assert order is not None
    return order


def _static_producers(
    producers: tuple[ReadinessProducer, ...],
) -> tuple[tuple[int, Incidence], ...]:
    return tuple((producer.producer_root, producer.incidence) for producer in producers)


def _coordinates(domain: CoordinateDomain, index: int) -> dict[int, int]:
    result: dict[int, int] = {}
    for axis in domain.axis_order:
        index, result[axis] = divmod(index, domain.axis_counts[axis])
    return result


def _point_relation(
    source: CoordinateDomain,
    target: CoordinateDomain,
    pairs: tuple[tuple[int, int], ...],
) -> CoordinateRelation:
    return CoordinateRelation.point_map(
        source,
        target,
        tuple(
            (
                tuple(
                    (axis, value, value + 1, 1)
                    for axis, value in _coordinates(source, source_index).items()
                ),
                tuple(_coordinates(target, target_index).values()),
            )
            for source_index, target_index in pairs
        ),
    )


def _relation_pairs(relation: CoordinateRelation) -> tuple[tuple[int, int], ...]:
    pairs: set[tuple[int, int]] = set()
    target_counts = relation.target_domain.axis_counts
    for source_index in range(relation.source_domain.size):
        source = _coordinates(relation.source_domain, source_index)
        substitutions = {
            coordinate_axis_symbol(axis): sympy.Integer(value)
            for axis, value in source.items()
        }
        for piece in relation.pieces:
            if not all(
                (begin_value := int(sympy.sympify(begin).xreplace(substitutions)))
                <= source[axis]
                < int(sympy.sympify(end).xreplace(substitutions))
                and (source[axis] - begin_value) % int(step) == 0
                for axis, begin, end, step in piece.source_bounds_items
            ):
                continue
            ranges = tuple(
                range(
                    max(0, int(sympy.sympify(begin).xreplace(substitutions))),
                    min(
                        target_counts[axis],
                        int(sympy.sympify(end).xreplace(substitutions)),
                    ),
                    int(step),
                )
                for axis, begin, end, step in piece.target_ranges
            )
            for point in itertools.product(*ranges):
                target_index = 0
                stride = 1
                by_axis = dict(
                    zip(
                        (axis for axis, _begin, _end, _step in piece.target_ranges),
                        point,
                        strict=True,
                    )
                )
                for axis in relation.target_domain.axis_order:
                    target_index += by_axis[axis] * stride
                    stride *= target_counts[axis]
                pairs.add((source_index, target_index))
    return tuple(sorted(pairs))


def _reverse_relation(relation: CoordinateRelation) -> CoordinateRelation:
    return _point_relation(
        relation.target_domain,
        relation.source_domain,
        tuple((target, source) for source, target in _relation_pairs(relation)),
    )


def _incidence(items_by_key: CoordinateRelation, *, grouped: bool = False) -> Incidence:
    pairs = _relation_pairs(items_by_key)
    counts = tuple(
        sum(source == key for source, _target in pairs)
        for key in range(items_by_key.source_domain.size)
    )
    count_axis = (
        max(
            (
                *items_by_key.source_domain.axis_order,
                *items_by_key.target_domain.axis_order,
            ),
            default=-1,
        )
        + 1
    )
    count_domain = CoordinateDomain.scalar(
        max(counts, default=0) + 1,
        axis=count_axis,
        kind="value",
    )
    incidence = Incidence._from_constructed(
        items_by_key,
        keys_by_item=_point_relation(
            items_by_key.target_domain,
            items_by_key.source_domain,
            tuple((target, source) for source, target in pairs),
        ),
        count_by_key=_point_relation(
            items_by_key.source_domain,
            count_domain,
            tuple(enumerate(counts)),
        ),
    )
    return incidence.with_key_major_order() if grouped else incidence


def _producer(
    root: int,
    items_by_key: CoordinateRelation,
    *,
    site_id: int | None = None,
) -> ReadinessProducer:
    return ReadinessProducer(
        producer_root=root,
        incidence=_incidence(items_by_key, grouped=True),
        producer_site_id=site_id,
    )


def _consumer(
    root: int,
    keys_by_consumer: CoordinateRelation,
    *,
    consumers_by_key: CoordinateRelation | None = None,
    consumer_id: int = 0,
    site_id: int | None = None,
    obligations: frozenset[DependencyObligation] = frozenset(),
) -> ReadinessConsumer:
    if consumers_by_key is None:
        consumers_by_key = _reverse_relation(keys_by_consumer)
        incidence = _incidence(consumers_by_key)
    else:
        incidence = Incidence._from_constructed(
            consumers_by_key,
            keys_by_item=keys_by_consumer,
        )
    return ReadinessConsumer(
        consumer_root=root,
        incidence=incidence,
        consumer_id=consumer_id,
        covered_obligations=obligations,
        consumer_site_id=site_id,
    )


def _pointwise_event(
    root_domains: tuple[CoordinateDomain, ...],
    producer_root: int,
    consumer_root: int,
    event_id: int,
    *,
    obligations: frozenset[DependencyObligation] = frozenset(),
) -> ReadinessEvent:
    producer_domain = root_domains[producer_root]
    consumer_domain = root_domains[consumer_root]
    if producer_domain.size != consumer_domain.size:
        raise ValueError("pointwise fixture requires equal task counts")
    event_domain = CoordinateDomain.scalar(
        producer_domain.size,
        kind="event",
        identity=event_id,
    )
    return ReadinessEvent(
        producers=(
            _producer(
                producer_root,
                _full_point_map(
                    event_domain,
                    producer_domain,
                    coordinate_axis_symbol(event_domain.axis_order[0]),
                ),
            ),
        ),
        consumers=(
            _consumer(
                consumer_root,
                _full_point_map(
                    consumer_domain,
                    event_domain,
                    coordinate_axis_symbol(consumer_domain.axis_order[0]),
                ),
                obligations=obligations,
            ),
        ),
    )


def _plan(
    root_domains: tuple[CoordinateDomain, ...],
    worker_count: int,
    *,
    counters: tuple[ReadinessCounterPlan, ...] = (),
    barriers: frozenset[tuple[int, int]] = frozenset(),
    execution_orders: tuple[DenseTaskOrder, ...] | None = None,
    body_orders: tuple[DenseTaskOrder, ...] | None = None,
    dispatch_mode: cross_loop_scheduler.CrossLoopDispatchMode = "static",
) -> StaticPipelinePlan:
    orders = execution_orders or tuple(_dense(domain) for domain in root_domains)
    return StaticPipelinePlan(
        worker_count=worker_count,
        execution_orders=orders,
        body_orders=body_orders if body_orders is not None else orders,
        readiness_counters=counters,
        root_barrier_edges=barriers,
        dispatch_mode=dispatch_mode,
    )


def _access(
    *,
    root: int,
    kind: Literal["load", "store"],
    block_id: int,
    allocation_id: int = 0,
    exact: bool = True,
) -> TileAccess:
    return TileAccess(
        access_id=-1,
        memory_op_index=-1,
        graph_id=root,
        root=root,
        allocation_id=allocation_id,
        kind=kind,
        tensor_name=f"tmp_{allocation_id}",
        tensor_shape=(128,),
        tensor_strides=(1,),
        storage_offset=0,
        has_explicit_mask=False,
        layout_is_symbolically_exact=exact,
        layout_is_injective=True,
        spans=(
            Span(
                block_id,
                block_symbol(block_id),
                sympy.Integer(0),
                sympy.Integer(128),
                block_symbol(block_id),
            ),
        ),
    )


_engine_incidence = tile_dependency.incidence


def _tile_incidence(
    producer: TileAccess,
    producer_domain: CoordinateDomain,
    consumer: TileAccess,
    consumer_domain: CoordinateDomain,
    prove_nonnegative: Callable[[sympy.Expr], bool] | None = None,
) -> Incidence | str:
    """The incidence of two FX-free accesses ``_access`` builds (one tile of a
    128-element tensor each): consumer task c waits for the producer tiles
    its own tile overlaps.  Accesses of a kernel, and the engine's layout
    preconditions, take the engine's."""
    if (
        producer.graph_node_index >= 0
        or consumer.graph_node_index >= 0
        or not producer.layout_is_symbolically_exact
        or not consumer.layout_is_symbolically_exact
    ):
        return _engine_incidence(
            producer, producer_domain, consumer, consumer_domain, prove_nonnegative
        )
    ((p_axis, p_count),) = producer_domain.axis_counts_items
    ((c_axis, _c_count),) = consumer_domain.axis_counts_items
    p_block = producer_domain.block_sizes[p_axis]
    c_block = consumer_domain.block_sizes[c_axis]
    c = coordinate_axis_symbol(c_axis)
    items = CoordinateRelation(
        consumer_domain,
        producer_domain,
        (
            _CoordinateRelationPiece(
                ((c_axis, 0, _c_count, 1),),
                (
                    (
                        p_axis,
                        FloorDiv(c_block * c, p_block),
                        sympy.Min(
                            p_count, FloorDiv(c_block * c + c_block - 1, p_block) + 1
                        ),
                        1,
                    ),
                ),
            ),
        ),
    )
    return Incidence.from_fibers(items, keys_by_item=items.converse())


def _dependency_graph(
    root_axes: list[list[int]],
    *accesses: TileAccess,
    root_phases: tuple[int, ...] | None = None,
) -> TileDependencyGraph:
    return build_tile_dependency_graph(
        tuple(
            dataclasses.replace(access, access_id=index, memory_op_index=index)
            for index, access in enumerate(accesses)
        ),
        root_axes,
        root_phases=root_phases,
    )


def _configured_readiness_graph(
    dependency_graph: TileDependencyGraph,
    axis_geometry: dict[int, tuple[int, int]],
) -> ReadinessGraph:
    roots, sites = instantiate_coordinate_domains(
        dependency_graph,
        axis_geometry=axis_geometry,
    )
    assert all(root is not None for root in roots)
    root_domains = tuple(root for root in roots if root is not None)
    return ReadinessGraph(
        root_domains,
        cross_loop_scheduler._build_readiness_events(
            dependency_graph,
            root_domains=root_domains,
            site_domains=sites,
            publishable_site_ids=None,
            prove_nonnegative=None,
            charge=cross_loop_scheduler._new_relation_work_budget(),
        ),
    )


class TestCrossLoopScheduler(TestCase):
    def setUp(self) -> None:
        super().setUp()
        patcher = mock.patch.object(tile_dependency, "incidence", _tile_incidence)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_dispatch_mode_changes_only_physical_root_ownership(self) -> None:
        roots = tuple(
            _domain((axis, count, 1), identity=root)
            for root, (axis, count) in enumerate(((10, 5), (20, 3)))
        )
        static = _plan(roots, 4, barriers=frozenset(((0, 1),)))
        dynamic = dataclasses.replace(static, dispatch_mode="dynamic")
        claimed = dataclasses.replace(static, dispatch_mode="claimed")

        self.assertEqual(static.execution_orders, dynamic.execution_orders)
        self.assertEqual(static.readiness_counters, dynamic.readiness_counters)
        self.assertEqual(static.root_barrier_arrival_count(0), 4)
        self.assertEqual(dynamic.root_barrier_arrival_count(0), 5)
        # Claiming workers still publish once each, after their task loop.
        self.assertEqual(claimed.root_barrier_arrival_count(0), 4)
        self.assertEqual(claimed.deferred_peer_releases(frozenset({1})), {})
        with self.assertRaisesRegex(ValueError, "invalid cross-loop dispatch mode"):
            dataclasses.replace(static, dispatch_mode=cast("Any", "invalid"))

    def test_dynamic_dispatch_rejects_same_root_inter_task_wait(self) -> None:
        root = _domain((10, 2, 1), identity=0)
        keys = CoordinateDomain.scalar(1, kind="event", identity=0)
        event = ReadinessEvent(
            (_producer(0, _point_pairs(keys, root, ((0, 0),))),),
            (_consumer(0, _point_pairs(root, keys, ((1, 0),))),),
        )
        counter = ReadinessCounterPlan(event.producers, event.consumers)
        graph = ReadinessGraph((root,), (event,))
        static = _plan((root,), 1, counters=(counter,))
        dynamic = dataclasses.replace(static, dispatch_mode="dynamic")
        claimed = dataclasses.replace(static, dispatch_mode="claimed")

        def is_safe(plan: StaticPipelinePlan) -> bool:
            return cross_loop_scheduler._schedule_is_progress_safe(
                plan,
                graph,
                (),
                {},
                _static_producers,
                cross_loop_scheduler._new_relation_work_budget(),
            )

        self.assertTrue(is_safe(static))
        self.assertFalse(is_safe(dynamic))
        self.assertFalse(is_safe(claimed))

    def test_static_geometry_uses_all_root_padded_prefixes(self) -> None:
        roots = tuple(
            _domain((axis, count, 1), identity=root)
            for root, (axis, count) in enumerate(((10, 5), (20, 3), (30, 2)))
        )
        plan = _plan(roots, 4)

        self.assertEqual(tuple(plan.static_base(root) for root in range(3)), (0, 8, 12))
        self.assertEqual(plan.static_slot_count, 16)
        self.assertEqual(plan.resident_roots, (0, 1, 2))
        self.assertEqual(plan.wave_domain.size, 4)

    def test_continuation_keeps_later_prefix_and_uses_key_count_arrivals(
        self,
    ) -> None:
        roots = tuple(
            _domain((axis, count, 1), identity=root)
            for root, (axis, count) in enumerate(((10, 8), (20, 2), (30, 2)))
        )
        keys = CoordinateDomain.scalar(2, kind="event", identity=0)
        event = ReadinessEvent(
            (
                _producer(
                    0,
                    _point_pairs(
                        keys,
                        roots[0],
                        tuple((task // 4, task) for task in range(8)),
                    ),
                ),
            ),
            (
                _consumer(
                    1,
                    _point_pairs(roots[1], keys, ((0, 0), (1, 1))),
                ),
            ),
        )
        counter = ReadinessCounterPlan(event.producers, event.consumers, 0)
        plan = _plan(roots, 4, counters=(counter,))

        self.assertEqual(plan.continuation_roots, frozenset((1,)))
        self.assertEqual(plan.resident_roots, (0, 2))
        self.assertEqual(tuple(plan.static_base(root) for root in range(3)), (0, 8, 12))
        self.assertEqual(plan.static_slot_count, 16)
        self.assertEqual(plan.root_barrier_arrival_count(0), 4)
        self.assertEqual(plan.root_barrier_arrival_count(1), 2)

    def test_execution_reorder_preserves_configured_body_pid_abi(self) -> None:
        domain = _domain((10, 2, 1), (11, 3, 1), identity=0)
        configured = _dense(domain, (10, 11))
        execution = _dense(domain, (11, 10))
        plan = _plan(
            (domain,),
            4,
            execution_orders=(execution,),
            body_orders=(configured,),
        )

        self.assertEqual(
            plan.body_orders[0].ordinal_by_task, configured.ordinal_by_task
        )
        self.assertNotEqual(
            plan.body_orders[0].ordinal_by_task, execution.ordinal_by_task
        )

    def test_symbolic_counter_map_with_concrete_capacity_is_allowed(self) -> None:
        roots = (
            _domain((10, 8, 1), identity=0),
            _domain((20, 8, 1), identity=1),
        )
        keys = CoordinateDomain.scalar(8, kind="event", identity=0)
        offset = sympy.Symbol("schedule_offset", integer=True)
        symbolic_keys = _full_point_map(
            roots[1],
            keys,
            sympy.Mod(coordinate_axis_symbol(20) + offset, 8),
        )
        symbolic_consumers = _full_point_map(
            keys,
            roots[1],
            sympy.Mod(coordinate_axis_symbol(0) - offset, 8),
        )
        event = ReadinessEvent(
            (_producer(0, _full_point_map(keys, roots[0], coordinate_axis_symbol(0))),),
            (_consumer(1, symbolic_keys, consumers_by_key=symbolic_consumers),),
        )
        counter = ReadinessCounterPlan(event.producers, event.consumers)
        plan = _plan(
            roots,
            4,
            counters=(counter,),
        )
        self.assertEqual(
            plan.readiness_counters[0].consumers[0].keys_by_consumer, symbolic_keys
        )

    def test_parameterized_task_capacity_is_not_a_dense_order(self) -> None:
        task_count = sympy.Symbol("task_count", integer=True, positive=True)
        domain = _domain((10, task_count, 1), identity=0)
        self.assertIsNone(DenseTaskOrder.from_pid(domain, domain.axis_order))

    def test_large_fixed_capacity_schedule_remains_structural(self) -> None:
        task_count = 50_000_000
        graph = _dependency_graph([[10]])
        domain = _domain((10, task_count, 1), identity=0)
        order = _dense(domain)
        for mode in ("static", "dynamic"):
            with self.subTest(mode=mode):
                plan = build_static_pipeline_plan(
                    dependency_graph=graph,
                    root_task_orders=(order,),
                    site_domains=(),
                    worker_count=148,
                    cross_loop_dispatch_mode=mode,
                )
                self.assertEqual(plan.execution_orders[0].task_count, task_count)
                self.assertLessEqual(
                    len(plan.execution_orders[0].tasks_by_ordinal.pieces), 2
                )
                expected_arrivals = 148 if mode == "static" else task_count
                self.assertEqual(plan.root_barrier_arrival_count(0), expected_arrivals)

    def test_configured_orders_require_unique_root_identities(self) -> None:
        graph = _dependency_graph([[10], [20]])
        roots = (
            _domain((10, 2, 1), identity=0),
            _domain((20, 2, 1), identity=0),
        )
        with self.assertRaisesRegex(exc.InvalidConfig, "fixed task capacity"):
            build_static_pipeline_plan(
                dependency_graph=graph,
                root_task_orders=tuple(_dense(root) for root in roots),
                site_domains=(),
                worker_count=2,
            )

    def test_event_and_consumer_ids_are_dense_and_stable(self) -> None:
        roots = (
            _domain((10, 2, 1), identity=0),
            _domain((20, 2, 1), identity=1),
        )
        event = _pointwise_event(roots, 0, 1, 0)
        self.assertEqual(event.event_id, 0)
        self.assertEqual(event.consumers[0].consumer_id, 0)

        with self.assertRaisesRegex(ValueError, "consumer IDs"):
            dataclasses.replace(
                event,
                consumers=(dataclasses.replace(event.consumers[0], consumer_id=1),),
            )
        with self.assertRaisesRegex(ValueError, "event IDs"):
            ReadinessGraph(roots, (_pointwise_event(roots, 0, 1, 1),))

    def test_filtered_counter_keeps_stable_event_consumer_id(self) -> None:
        roots = tuple(
            _domain((axis, 2, 1), identity=root)
            for root, axis in enumerate((10, 20, 30))
        )
        event = ReadinessEvent(
            _pointwise_event(roots, 0, 1, 0).producers,
            tuple(
                dataclasses.replace(
                    _pointwise_event(roots, 0, consumer_root, 0).consumers[0],
                    consumer_id=consumer_id,
                    covered_obligations=frozenset(((consumer_id, None, None),)),
                )
                for consumer_id, consumer_root in enumerate((1, 2))
            ),
        )
        graph = ReadinessGraph(roots, (event,))
        continuation = cross_loop_scheduler.FinalArrivalContinuation(0, 1)

        (counter,) = choose_readiness_counters(
            graph,
            (continuation,),
            excluded_obligations=frozenset(((0, None, None),)),
            charge=cross_loop_scheduler._new_relation_work_budget(),
        )

        self.assertEqual(tuple(item.consumer_id for item in counter.consumers), (1,))
        self.assertEqual(counter.continuation_consumer_index, 0)
        self.assertEqual(
            cross_loop_scheduler._emitted_final_arrival_continuations(
                graph, (counter,)
            ),
            (continuation,),
        )

    def test_pointwise_final_arrival_continuation_is_selected(self) -> None:
        roots = (
            _domain((10, 8, 1), identity=0),
            _domain((20, 8, 1), identity=1),
        )
        event = _pointwise_event(roots, 0, 1, 0)
        graph = ReadinessGraph(roots, (event,))
        candidates = derive_final_arrival_continuations(
            graph, (ReadinessCounterPlan(event.producers, event.consumers),)
        )
        plan = _plan(
            roots,
            8,
            counters=(ReadinessCounterPlan(event.producers, event.consumers),),
        )

        self.assertEqual(len(candidates), 1)
        charge = cross_loop_scheduler._new_relation_work_budget()
        self.assertEqual(
            choose_final_arrival_continuations(
                graph,
                candidates,
                plan,
                causal_relations=dict(
                    cross_loop_scheduler._root_causal_prerequisite_relations(
                        graph, charge
                    )
                ),
                charge=charge,
            ),
            candidates,
        )

    def test_final_arrival_continuation_rejects_cross_key_worker_strands(self) -> None:
        roots = (
            _domain((10, 8, 1), identity=0),
            _domain((20, 8, 1), identity=1),
        )
        event = _pointwise_event(roots, 0, 1, 0)
        graph = ReadinessGraph(roots, (event,))
        candidates = derive_final_arrival_continuations(
            graph, (ReadinessCounterPlan(event.producers, event.consumers),)
        )
        plan = _plan(
            roots,
            4,
            counters=(ReadinessCounterPlan(event.producers, event.consumers),),
        )

        self.assertEqual(len(candidates), 1)
        charge = cross_loop_scheduler._new_relation_work_budget()
        self.assertEqual(
            choose_final_arrival_continuations(
                graph,
                candidates,
                plan,
                causal_relations=dict(
                    cross_loop_scheduler._root_causal_prerequisite_relations(
                        graph, charge
                    )
                ),
                charge=charge,
            ),
            (),
        )

    def test_root_local_preparation_keeps_order_without_composed_grouping(
        self,
    ) -> None:
        producer = _domain((10, 2, 1), (11, 2, 1), identity=0)
        consumer = _domain((20, 2, 1), identity=1)
        roots = (producer, consumer)
        keys = CoordinateDomain.scalar(2, kind="event", identity=0)
        producer_keys = _domain((10, 2), kind="event", identity=0)
        producer_partition = KeyPartition.projection(producer, producer_keys)
        assert producer_partition is not None
        producer_incidence = producer_partition.as_incidence(
            grouped_items=_dense(producer, (11, 10))
        ).rename_domains(keys, producer)
        assert producer_incidence is not None
        event = ReadinessEvent(
            (ReadinessProducer(0, producer_incidence),),
            (
                _consumer(
                    1,
                    _full_point_map(
                        consumer,
                        keys,
                        coordinate_axis_symbol(20),
                    ),
                ),
            ),
        )
        graph = ReadinessGraph(roots, (event,))
        continuation = ReadinessCounterPlan(
            event.producers,
            event.consumers,
            continuation_consumer_index=0,
        )
        baseline = _plan(roots, 2, counters=(continuation,))
        prepared = cross_loop_scheduler._consumer_major_producer_order(
            graph,
            baseline,
            (continuation,),
            static_producers=_static_producers,
            excluded_roots=frozenset((1,)),
            charge=cross_loop_scheduler._new_relation_work_budget(),
        )

        self.assertEqual(baseline.execution_orders[0], _dense(producer, (10, 11)))
        actual = prepared.execution_orders[0]
        self.assertEqual(
            _relation_pairs(actual.ordinal_by_task),
            _relation_pairs(baseline.execution_orders[0].ordinal_by_task),
        )
        self.assertEqual(prepared.body_orders, baseline.body_orders)

        configured_consumer = _dense(consumer)
        ordinal_domain = configured_consumer.tasks_by_ordinal.source_domain
        ordinal_axis = ordinal_domain.axis_order[0]
        reflected_consumer = DenseTaskOrder._from_constructed(
            _full_point_map(
                ordinal_domain,
                consumer,
                1 - coordinate_axis_symbol(ordinal_axis),
            ),
            _full_point_map(
                consumer,
                ordinal_domain,
                1 - coordinate_axis_symbol(20),
            ),
        )
        reflected_baseline = _plan(
            roots,
            2,
            counters=(continuation,),
            execution_orders=(baseline.execution_orders[0], reflected_consumer),
            body_orders=baseline.body_orders,
        )
        reflected = cross_loop_scheduler._consumer_major_producer_order(
            graph,
            reflected_baseline,
            (continuation,),
            static_producers=_static_producers,
            excluded_roots=frozenset((1,)),
            charge=cross_loop_scheduler._new_relation_work_budget(),
        )
        self.assertEqual(
            _relation_pairs(reflected.execution_orders[0].ordinal_by_task),
            _relation_pairs(baseline.execution_orders[0].ordinal_by_task),
        )
        self.assertEqual(reflected.body_orders, baseline.body_orders)

        original_replace = dataclasses.replace

        def decline_alternate(value: object, **changes: object) -> object:
            if isinstance(value, StaticPipelinePlan) and "execution_orders" in changes:
                raise ValueError("unsupported alternate traversal")
            return original_replace(value, **changes)

        with mock.patch.object(
            cross_loop_scheduler.dataclasses,
            "replace",
            side_effect=decline_alternate,
        ):
            declined = cross_loop_scheduler._consumer_major_producer_order(
                graph,
                baseline,
                (continuation,),
                static_producers=_static_producers,
                excluded_roots=frozenset((1,)),
                charge=cross_loop_scheduler._new_relation_work_budget(),
            )
        self.assertIs(declined, baseline)

    def test_partial_consumer_declines_final_arrival_continuation(self) -> None:
        roots = (
            _domain((10, 2, 1), identity=0),
            _domain((20, 2, 1), identity=1),
        )
        event_domain = CoordinateDomain.scalar(2, kind="event", identity=0)
        event = ReadinessEvent(
            (_producer(0, _point_pairs(event_domain, roots[0], ((0, 0), (1, 1)))),),
            (_consumer(1, _point_pairs(roots[1], event_domain, ((0, 0),))),),
        )

        self.assertEqual(
            derive_final_arrival_continuations(
                ReadinessGraph(roots, (event,)),
                (ReadinessCounterPlan(event.producers, event.consumers),),
            ),
            (),
        )

    def test_nonuniform_arrival_count_is_retained_exactly(self) -> None:
        roots = (
            _domain((10, 5, 1), identity=0),
            _domain((20, 2, 1), identity=1),
        )
        keys = CoordinateDomain.scalar(2, kind="event", identity=0)
        event = ReadinessEvent(
            (
                _producer(
                    0,
                    _point_pairs(
                        keys,
                        roots[0],
                        ((0, 0), (0, 1), (1, 2), (1, 3), (1, 4)),
                    ),
                ),
            ),
            (_consumer(1, _point_pairs(roots[1], keys, ((0, 0), (1, 1)))),),
        )
        counter = ReadinessCounterPlan(event.producers, event.consumers)

        self.assertIsNone(counter.uniform_arrival_count())
        count_by_key = counter.producers[0].incidence.count_by_key
        self.assertIsNotNone(count_by_key)
        assert count_by_key is not None
        self.assertEqual(count_by_key.value_bounds(), (2, 3))
        _plan(roots, 4, counters=(counter,))

    def test_paired_incidence_composition_preserves_widening_chain(self) -> None:
        first = _domain((0, 1), (1, 4), kind="event", identity=0)
        middle = _domain((2, 4), (3, 4), identity=1)
        last = _domain((4, 8), (5, 4), identity=2)
        first_to_middle = CoordinateRelation(
            first,
            middle,
            (
                _CoordinateRelationPiece(
                    ((0, 0, 1, 1), (1, 0, 4, 1)),
                    (
                        (2, 0, 4, 1),
                        (
                            3,
                            coordinate_axis_symbol(1),
                            coordinate_axis_symbol(1) + 1,
                            1,
                        ),
                    ),
                ),
            ),
        )
        middle_to_last = CoordinateRelation(
            middle,
            last,
            (
                _CoordinateRelationPiece(
                    ((2, 0, 4, 1), (3, 0, 4, 1)),
                    (
                        (
                            4,
                            2 * coordinate_axis_symbol(2),
                            2 * coordinate_axis_symbol(2) + 2,
                            1,
                        ),
                        (
                            5,
                            coordinate_axis_symbol(3),
                            coordinate_axis_symbol(3) + 1,
                            1,
                        ),
                    ),
                ),
            ),
        )

        composed = _incidence(first_to_middle).then(_incidence(middle_to_last))

        self.assertIsNotNone(composed)
        assert composed is not None and composed.keys_by_item is not None
        expected = tuple((y, x + 8 * y) for y in range(4) for x in range(8))
        self.assertEqual(_relation_pairs(composed.items_by_key), expected)
        self.assertEqual(
            _relation_pairs(composed.keys_by_item),
            tuple((target, source) for source, target in expected),
        )

    def test_nested_entry_and_segmented_counters_preserve_identity(self) -> None:
        producer_root = _domain((10, 2, 1), (11, 4, 1), identity=0)
        consumer_root = _domain((20, 2, 1), identity=1)
        consumer_site = _domain((20, 2, 1), (21, 4, 1), identity=7)
        keys = _domain((0, 2), (1, 4), kind="event", identity=0)
        obligation = (0, None, 7)
        event = ReadinessEvent(
            (
                _producer(
                    0,
                    _full_point_map(
                        keys,
                        producer_root,
                        coordinate_axis_symbol(0),
                        coordinate_axis_symbol(1),
                    ),
                ),
            ),
            (
                _consumer(
                    1,
                    _full_point_map(
                        consumer_site,
                        keys,
                        coordinate_axis_symbol(20),
                        coordinate_axis_symbol(21),
                    ),
                    site_id=7,
                    obligations=frozenset((obligation,)),
                ),
            ),
        )
        graph = ReadinessGraph((producer_root, consumer_root), (event,))
        charge = cross_loop_scheduler._new_relation_work_budget()
        entry = _segmented_nested_loop_counter(
            graph, event, event.consumers[0], None, charge
        )
        segmented = _segmented_nested_loop_counter(
            graph, event, event.consumers[0], (0, 2, 4), charge
        )

        self.assertIsNotNone(entry)
        self.assertIsNotNone(segmented)
        assert entry is not None and segmented is not None
        self.assertEqual(
            (entry.readiness_key_domain.size, segmented.readiness_key_domain.size),
            (2, 4),
        )
        for counter in (entry, segmented):
            self.assertEqual(counter.readiness_key_domain.identity, event.event_id)
            self.assertEqual(counter.consumers[0].consumer_id, 0)
            self.assertEqual(
                counter.consumers[0].covered_obligations,
                frozenset((obligation,)),
            )

    def test_nested_entry_pulls_back_many_to_one_tail_partition(self) -> None:
        producer_root = _domain((10, 5, 1), (11, 4, 1), identity=0)
        consumer_root = _domain((21, 4, 1), identity=1)
        consumer_site = _domain((21, 4, 1), (22, 2, 1), identity=7)
        keys = _domain((0, 5), (1, 4), kind="event", identity=0)
        slot = coordinate_axis_symbol(21)
        nested = coordinate_axis_symbol(22)
        key_row = coordinate_axis_symbol(0)
        key_slot = coordinate_axis_symbol(1)
        keys_by_consumer = CoordinateRelation(
            consumer_site,
            keys,
            (
                _CoordinateRelationPiece(
                    ((21, 0, 4, 1), (22, 0, 2, 1)),
                    ((0, 3 * nested, 3 * (nested + 1), 1), (1, slot, slot + 1, 1)),
                ),
            ),
        )
        consumers_by_key = CoordinateRelation.point_map(
            keys,
            consumer_site,
            (
                (((0, 0, 3, 1), (1, 0, 4, 1)), (key_slot, sympy.Integer(0))),
                (((0, 3, 5, 1), (1, 0, 4, 1)), (key_slot, sympy.Integer(1))),
            ),
        )
        event = ReadinessEvent(
            (
                _producer(
                    0,
                    _full_point_map(
                        keys,
                        producer_root,
                        key_row,
                        key_slot,
                    ),
                ),
            ),
            (
                _consumer(
                    1,
                    keys_by_consumer,
                    consumers_by_key=consumers_by_key,
                    site_id=7,
                ),
            ),
        )
        graph = ReadinessGraph((producer_root, consumer_root), (event,))

        counter = _segmented_nested_loop_counter(
            graph,
            event,
            event.consumers[0],
            None,
            cross_loop_scheduler._new_relation_work_budget(),
        )

        self.assertIsNotNone(counter)
        assert counter is not None
        self.assertEqual(counter.readiness_key_domain.size, 4)
        self.assertEqual(counter.uniform_arrival_count(), 5)
        self.assertEqual(
            cross_loop_scheduler.nested_wait_placement(
                consumer_root, counter.consumers[0]
            ),
            (22, (0,)),
        )

        # With the work budget spent, the nested wait's reason says so.
        obligation: DependencyObligation = (0, None, 7)
        consumer = dataclasses.replace(
            event.consumers[0], covered_obligations=frozenset({obligation})
        )
        graph = ReadinessGraph(
            graph.root_domains, (dataclasses.replace(event, consumers=(consumer,)),)
        )
        remaining = 0

        def spent(amount: int) -> bool:
            nonlocal remaining
            remaining -= amount
            return remaining >= 0

        skipped: dict[DependencyObligation, str] = {}
        self.assertEqual(
            cross_loop_scheduler.collect_nested_loop_scheduling_counters(
                graph, spent, skipped
            ),
            (),
        )
        self.assertEqual(skipped, {obligation: "the scheduler's work budget ran out"})

    def test_nested_wait_counts_clipped_uniform_fanout(self) -> None:
        # Four nested iterations wait on one key: the count is uniform, and
        # every iteration waits (no static segment starts).
        consumer_root = _domain((20, 3, 1), identity=1)
        consumer_site = _domain((20, 3, 1), (21, 2, 1), identity=7)
        keys = CoordinateDomain.scalar(1, kind="event", identity=0)
        consumer = _consumer(
            1,
            _point_relation(consumer_site, keys, ((0, 0), (1, 0), (3, 0), (4, 0))),
            site_id=7,
        )
        count = consumer.incidence.count_by_key
        assert count is not None
        self.assertEqual(count.value_bounds(), (4, 4))
        self.assertEqual(
            cross_loop_scheduler.nested_wait_placement(consumer_root, consumer),
            (21, None),
        )

    def test_key_major_order_derives_a_missing_consumer_count(self) -> None:
        keys = CoordinateDomain.scalar(1, kind="event", identity=0)
        consumer_site = CoordinateDomain.scalar(6, axis=21, kind="site", identity=7)
        consumers_by_key = CoordinateRelation(
            keys,
            consumer_site,
            (_CoordinateRelationPiece(((0, 0, 1, 1),), ((21, 1, 5, 1),)),),
        )
        keys_by_consumer = CoordinateRelation.point_map(
            consumer_site,
            keys,
            (((((21, 1, 5, 1),), (sympy.Integer(0),))),),
        )
        incidence = Incidence._from_constructed(
            consumers_by_key, keys_by_item=keys_by_consumer
        )
        self.assertIsNone(incidence.count_by_key)
        derived = incidence.with_key_major_order().count_by_key
        assert derived is not None
        self.assertEqual(derived.value_bounds(), (4, 4))

    def test_coarsened_whole_root_event_uses_barrier(self) -> None:
        producer_root = _domain((10, 1, 1), identity=0)
        consumer_root = _domain((20, 6, 1), identity=1)
        keys = CoordinateDomain.scalar(4, kind="event", identity=0)
        producer_items = CoordinateRelation(
            keys,
            producer_root,
            (_CoordinateRelationPiece(((0, 0, 4, 1),), ((10, 0, 1, 1),)),),
        )
        base_incidence = _incidence(producer_items, grouped=True)
        publication = CoordinateRelation(
            producer_root,
            keys,
            (
                _CoordinateRelationPiece(
                    ((10, 0, 1, 1),),
                    (
                        (
                            0,
                            4 * coordinate_axis_symbol(10),
                            4 * (coordinate_axis_symbol(10) + 1),
                            1,
                        ),
                    ),
                ),
            ),
        )
        producer = ReadinessProducer(
            producer_root=0,
            incidence=Incidence._from_constructed(
                producer_items,
                keys_by_item=publication,
                count_by_key=base_incidence.count_by_key,
                grouped_items=base_incidence.grouped_items,
            ),
        )
        self.assertIsNotNone(KeyPartition.from_fixed_width_publication(publication))

        def consumer(end: int) -> ReadinessConsumer:
            return _consumer(
                1,
                CoordinateRelation(
                    consumer_root,
                    keys,
                    (_CoordinateRelationPiece(((20, 0, end, 1),), ((0, 0, 4, 1),)),),
                ),
                consumers_by_key=CoordinateRelation(
                    keys,
                    consumer_root,
                    (_CoordinateRelationPiece(((0, 0, 4, 1),), ((20, 0, end, 1),)),),
                ),
                obligations=frozenset(((0, None, None),)),
            )

        def selected(end: int) -> tuple[ReadinessCounterPlan, ...]:
            graph = ReadinessGraph(
                (producer_root, consumer_root),
                (ReadinessEvent((producer,), (consumer(end),)),),
            )
            return choose_readiness_counters(
                graph,
                (),
                charge=cross_loop_scheduler._new_relation_work_budget(),
            )

        with mock.patch.object(
            ReadinessCounterPlan,
            "is_root_barrier_equivalent",
            return_value=False,
        ):
            self.assertEqual(len(selected(6)), 1)
        self.assertEqual(selected(6), ())

        coarse_keys = CoordinateDomain.scalar(1, kind="event", identity=0)
        coarse_producer = _producer(
            0,
            CoordinateRelation(
                coarse_keys,
                producer_root,
                (_CoordinateRelationPiece(((0, 0, 1, 1),), ((10, 0, 1, 1),)),),
            ),
        )
        full_consumer = ReadinessConsumer(
            consumer_root=1,
            incidence=Incidence.complete(coarse_keys, consumer_root),
            consumer_id=0,
        )
        counter = ReadinessCounterPlan((coarse_producer,), (full_consumer,))
        roots = (producer_root, consumer_root)
        charge = cross_loop_scheduler._new_relation_work_budget()
        self.assertTrue(counter.is_root_barrier_equivalent(roots, charge))
        partial_consumer = _consumer(
            1,
            CoordinateRelation.point_map(
                consumer_root,
                coarse_keys,
                (((((20, 0, 3, 1),), (sympy.Integer(0),))),),
            ),
        )
        self.assertFalse(
            dataclasses.replace(
                counter, consumers=(partial_consumer,)
            ).is_root_barrier_equivalent(roots, charge)
        )
        self.assertFalse(
            dataclasses.replace(
                counter,
                consumers=(dataclasses.replace(full_consumer, consumer_site_id=7),),
            ).is_root_barrier_equivalent(roots, charge)
        )
        self.assertFalse(
            dataclasses.replace(
                counter, continuation_consumer_index=0
            ).is_root_barrier_equivalent(roots, charge)
        )

    def test_two_producer_nested_frontier_uses_shared_wave_domain(self) -> None:
        roots = (
            _domain((10, 2, 1), identity=0),
            _domain((20, 6, 1), identity=1),
            _domain((30, 1, 1), identity=2),
        )
        consumer_site = _domain((30, 1, 1), (31, 2, 1), identity=7)
        keys = CoordinateDomain.scalar(2, kind="event", identity=0)
        event = ReadinessEvent(
            (
                _producer(0, _point_pairs(keys, roots[0], ((0, 0), (1, 1)))),
                _producer(
                    1,
                    _point_pairs(
                        keys,
                        roots[1],
                        ((0, 0), (0, 1), (0, 2), (1, 3), (1, 4), (1, 5)),
                    ),
                ),
            ),
            (
                _consumer(
                    2,
                    _full_point_map(
                        consumer_site,
                        keys,
                        coordinate_axis_symbol(31),
                    ),
                    site_id=7,
                ),
            ),
        )
        graph = ReadinessGraph(roots, (event,))
        plan = _plan(roots, 2)

        frontier = cross_loop_scheduler._nested_readiness_frontier(
            graph,
            event,
            event.consumers[0],
            pipeline_plan=plan,
            static_producers=_static_producers,
            charge=cross_loop_scheduler._new_relation_work_budget(),
        )

        self.assertIsNotNone(frontier)
        assert frontier is not None
        self.assertEqual(frontier.target_domain, plan.wave_domain)
        self.assertEqual(frontier.prefix_before(3), 1)

    def test_exact_dependency_builds_one_counter_event(self) -> None:
        graph = _dependency_graph(
            [[10], [20]],
            _access(root=0, kind="store", block_id=10),
            _access(root=1, kind="load", block_id=20),
        )
        readiness = _configured_readiness_graph(graph, {10: (8, 16), 20: (8, 16)})

        self.assertEqual(len(readiness.events), 1)
        self.assertIsNone(readiness.events[0].root_barrier_producer_root)
        counters = choose_readiness_counters(
            readiness,
            (),
            charge=cross_loop_scheduler._new_relation_work_budget(),
        )
        self.assertEqual(len(counters), 1)
        self.assertEqual(counters[0].uniform_arrival_count(), 1)

    def test_a_phase_barrier_orders_a_hint_load(self) -> None:
        # A later write waits for no hint load: unordered in its phase, ordered
        # by the barrier that starts the next.
        hint = dataclasses.replace(_access(root=0, kind="load", block_id=10), hint=True)
        store = _access(root=1, kind="store", block_id=20)
        graph = _dependency_graph([[10], [20]], hint, store)
        self.assertEqual(graph.edges, ())
        self.assertEqual(graph.unordered_hint_reads, {(0, 0)})
        graph = _dependency_graph([[10], [20]], hint, store, root_phases=(0, 1))
        self.assertEqual(graph.unordered_hint_reads, frozenset())

    def test_unproved_mapping_builds_root_barrier_event(self) -> None:
        graph = _dependency_graph(
            [[10], [20]],
            _access(root=0, kind="store", block_id=10, exact=False),
            _access(root=1, kind="load", block_id=20, exact=False),
        )
        roots, sites = instantiate_coordinate_domains(
            graph,
            axis_geometry={10: (4, 16), 20: (4, 16)},
        )
        assert all(root is not None for root in roots)
        root_domains = tuple(root for root in roots if root is not None)
        readiness = ReadinessGraph(
            root_domains,
            cross_loop_scheduler._build_readiness_events(
                graph,
                root_domains=root_domains,
                site_domains=sites,
                charge=cross_loop_scheduler._new_relation_work_budget(),
            ),
        )

        self.assertEqual(len(readiness.events), 1)
        self.assertEqual(readiness.events[0].root_barrier_producer_root, 0)
        self.assertEqual(
            choose_readiness_counters(
                readiness,
                (),
                charge=cross_loop_scheduler._new_relation_work_budget(),
            ),
            (),
        )
        plan = build_static_pipeline_plan(
            dependency_graph=graph,
            root_task_orders=tuple(_dense(root) for root in root_domains),
            site_domains=sites,
            worker_count=4,
        )
        self.assertEqual(plan.readiness_counters, ())
        self.assertEqual(plan.root_barrier_edges, frozenset(((0, 1),)))
        self.assertEqual(
            set(plan.barrier_reasons.values()),
            {"the producer's place in its allocation is unknown"},
        )

        dynamic = build_static_pipeline_plan(
            dependency_graph=graph,
            root_task_orders=tuple(_dense(root) for root in root_domains),
            site_domains=sites,
            worker_count=2,
            cross_loop_dispatch_mode="dynamic",
        )
        self.assertEqual(dynamic.dispatch_mode, "dynamic")
        self.assertEqual(dynamic.root_barrier_edges, plan.root_barrier_edges)
        self.assertEqual(dynamic.root_barrier_arrival_count(0), 4)

    def test_barrier_reasons_name_only_the_dependencies_without_counters(self) -> None:
        # tmp_0's dependency has an exact counter, tmp_1's has none: the barrier
        # tmp_1 forces also orders tmp_0, which is not reported as a cause.
        graph = _dependency_graph(
            [[10], [20]],
            _access(root=0, kind="store", block_id=10),
            _access(root=1, kind="load", block_id=20),
            _access(root=0, kind="store", block_id=10, allocation_id=1, exact=False),
            _access(root=1, kind="load", block_id=20, allocation_id=1, exact=False),
        )
        roots, sites = instantiate_coordinate_domains(
            graph, axis_geometry={10: (4, 16), 20: (4, 16)}
        )
        assert all(root is not None for root in roots)
        root_domains = tuple(root for root in roots if root is not None)
        plan = build_static_pipeline_plan(
            dependency_graph=graph,
            root_task_orders=tuple(_dense(root) for root in root_domains),
            site_domains=sites,
            worker_count=4,
        )
        self.assertEqual(plan.root_barrier_edges, frozenset(((0, 1),)))
        allocations = {
            dependency.dependency_id: edge.allocation_id
            for edge in graph.edges
            for dependency in edge.access_dependencies
        }
        self.assertEqual(
            {allocations[dependency] for dependency, *_ in plan.barrier_reasons}, {1}
        )

    def test_counter_drops_a_producer_whose_barrier_its_consumer_waits_on(
        self,
    ) -> None:
        # Root 2 reads roots 0 and 1 exactly, and root 1 also inexactly: the
        # barrier 1->2 orders every task of root 1 before root 2, so only root
        # 0 arrives on root 2's counter.
        graph = _dependency_graph(
            [[10], [20], [30]],
            _access(root=0, kind="store", block_id=10),
            _access(root=1, kind="store", block_id=20, allocation_id=1),
            _access(root=1, kind="store", block_id=20, allocation_id=2, exact=False),
            _access(root=2, kind="load", block_id=30),
            _access(root=2, kind="load", block_id=30, allocation_id=1),
            _access(root=2, kind="load", block_id=30, allocation_id=2, exact=False),
        )
        roots, sites = instantiate_coordinate_domains(
            graph, axis_geometry={10: (4, 16), 20: (4, 16), 30: (4, 16)}
        )
        assert all(root is not None for root in roots)
        root_domains = tuple(root for root in roots if root is not None)
        plan = build_static_pipeline_plan(
            dependency_graph=graph,
            root_task_orders=tuple(_dense(root) for root in root_domains),
            site_domains=sites,
            worker_count=4,
        )
        self.assertEqual(plan.root_barrier_edges, frozenset(((1, 2),)))
        (counter,) = plan.readiness_counters
        self.assertEqual([p.producer_root for p in counter.producers], [0])
        self.assertEqual(counter.uniform_arrival_count(), 1)

    def test_exact_all_to_all_barrier_reason(self) -> None:
        # The consumer's one task reads every producer task's tile: one total
        # key, which a root barrier orders as a counter would.
        graph = _dependency_graph(
            [[10], [20]],
            _access(root=0, kind="store", block_id=10),
            _access(root=1, kind="load", block_id=20),
        )
        roots, sites = instantiate_coordinate_domains(
            graph, axis_geometry={10: (4, 16), 20: (1, 64)}
        )
        assert all(root is not None for root in roots)
        root_domains = tuple(root for root in roots if root is not None)
        plan = build_static_pipeline_plan(
            dependency_graph=graph,
            root_task_orders=tuple(_dense(root) for root in root_domains),
            site_domains=sites,
            worker_count=4,
        )
        self.assertEqual(plan.readiness_counters, ())
        self.assertEqual(plan.root_barrier_edges, frozenset(((0, 1),)))
        self.assertEqual(
            set(plan.barrier_reasons.values()),
            {"every consumer task waits for every producer task (exact)"},
        )

    def test_all_to_all_reason_yields_only_for_an_unkeyed_obligation(self) -> None:
        # An obligation a keyed all-to-all event still represents keeps that
        # reason beside why another relation of its was dropped (a chosen
        # barrier); one only a whole-root event covers has the dropped
        # relation's reason alone (a form failure the ladder may retry).
        obligation = (0, None, None)
        inversion = "the readiness keys do not invert to the producer's tasks"
        plan = cast(
            "StaticPipelinePlan",
            SimpleNamespace(readiness_counters=(), root_barrier_edges={(0, 1)}),
        )

        def reasons(
            unkeyed: frozenset[tuple[int, None, None]],
        ) -> tuple[set[str], bool]:
            found, form_failures = _barrier_reasons(
                plan,
                (((0, 1), frozenset((obligation,))),),
                frozenset((obligation,)),
                {obligation: cross_loop_scheduler._ALL_TO_ALL},
                {obligation: inversion},
                unkeyed,
                cross_loop_scheduler._CHOSEN_BARRIERS,
            )
            return set(found.values()), obligation in form_failures

        self.assertEqual(
            reasons(frozenset()),
            ({f"{cross_loop_scheduler._ALL_TO_ALL}; {inversion}"}, False),
        )
        self.assertEqual(reasons(frozenset((obligation,))), ({inversion}, True))

    def test_exhausted_relation_budget_uses_root_barrier(self) -> None:
        graph = _dependency_graph(
            [[10], [20]],
            _access(root=0, kind="store", block_id=10),
            _access(root=1, kind="load", block_id=20),
        )
        roots, sites = instantiate_coordinate_domains(
            graph, axis_geometry={10: (8, 16), 20: (8, 16)}
        )
        assert all(root is not None for root in roots)
        root_domains = tuple(root for root in roots if root is not None)
        with mock.patch.object(cross_loop_scheduler, "_MAX_SYMBOLIC_RELATION_WORK", 0):
            plan = build_static_pipeline_plan(
                dependency_graph=graph,
                root_task_orders=tuple(_dense(root) for root in root_domains),
                site_domains=sites,
                worker_count=4,
            )

        self.assertEqual(plan.readiness_counters, ())
        self.assertEqual(plan.root_barrier_edges, frozenset(((0, 1),)))
        self.assertEqual(
            set(plan.barrier_reasons.values()), {"the scheduler's work budget ran out"}
        )

    def test_spent_budget_keeps_a_whole_root_events_reason(self) -> None:
        # tmp_0's exact dependency spends the budget first; tmp_1's whole-root
        # event, built for its inexact layout, keeps that reason alone.
        graph = _dependency_graph(
            [[10], [20]],
            _access(root=0, kind="store", block_id=10),
            _access(root=1, kind="load", block_id=20),
            _access(root=0, kind="store", block_id=10, allocation_id=1, exact=False),
            _access(root=1, kind="load", block_id=20, allocation_id=1, exact=False),
        )
        roots, sites = instantiate_coordinate_domains(
            graph, axis_geometry={10: (4, 16), 20: (4, 16)}
        )
        assert all(root is not None for root in roots)
        root_domains = tuple(root for root in roots if root is not None)
        allocations = {
            dependency.dependency_id: edge.allocation_id
            for edge in graph.edges
            for dependency in edge.access_dependencies
        }
        for budget in range(8):
            with mock.patch.object(
                cross_loop_scheduler, "_MAX_SYMBOLIC_RELATION_WORK", budget
            ):
                plan = build_static_pipeline_plan(
                    dependency_graph=graph,
                    root_task_orders=tuple(_dense(root) for root in root_domains),
                    site_domains=sites,
                    worker_count=4,
                )
            reasons = {
                allocations[dependency]: reason
                for (dependency, *_), reason in plan.barrier_reasons.items()
            }
            self.assertEqual(
                reasons[1],
                "the producer's place in its allocation is unknown",
            )

    def test_relation_budget_degrades_monotonically_to_root_barrier(self) -> None:
        budgets = (0, 1, 2, 4, 8, 12, 16, 32, 64, 128, 192)
        for mode_index, mode in enumerate(("static", "dynamic")):
            exact_counter_seen = False
            for index, budget in enumerate(budgets):
                producer_axis = 100 + 100 * mode_index + 2 * index
                consumer_axis = producer_axis + 1
                with self.subTest(mode=mode, budget=budget):
                    graph = _dependency_graph(
                        [[producer_axis], [consumer_axis]],
                        _access(root=0, kind="store", block_id=producer_axis),
                        _access(root=1, kind="load", block_id=consumer_axis),
                    )
                    roots, sites = instantiate_coordinate_domains(
                        graph,
                        axis_geometry={
                            producer_axis: (4, 16),
                            consumer_axis: (4, 16),
                        },
                    )
                    assert all(root is not None for root in roots)
                    root_domains = tuple(root for root in roots if root is not None)
                    with mock.patch.object(
                        cross_loop_scheduler,
                        "_MAX_SYMBOLIC_RELATION_WORK",
                        budget,
                    ):
                        plan = build_static_pipeline_plan(
                            dependency_graph=graph,
                            root_task_orders=tuple(
                                _dense(root) for root in root_domains
                            ),
                            site_domains=sites,
                            worker_count=4,
                            cross_loop_dispatch_mode=mode,
                        )

                    self.assertEqual(plan.dispatch_mode, mode)
                    outcome = (
                        bool(plan.readiness_counters),
                        bool(plan.root_barrier_edges),
                    )
                    self.assertIn(outcome, ((False, True), (True, False)))
                    if outcome[0]:
                        exact_counter_seen = True
                    else:
                        self.assertFalse(exact_counter_seen)
                    if mode == "dynamic":
                        self.assertEqual(plan.root_barrier_arrival_count(0), 4)

    def test_multi_producer_join_uses_one_readiness_event(self) -> None:
        graph = _dependency_graph(
            [[10], [20], [30]],
            _access(root=0, kind="store", block_id=10),
            _access(root=1, allocation_id=1, kind="store", block_id=20),
            _access(root=2, kind="load", block_id=30),
            _access(root=2, allocation_id=1, kind="load", block_id=30),
        )
        readiness = _configured_readiness_graph(
            graph,
            {10: (8, 16), 20: (8, 16), 30: (8, 16)},
        )

        self.assertEqual(len(readiness.events), 1)
        self.assertEqual(
            tuple(producer.producer_root for producer in readiness.events[0].producers),
            (0, 1),
        )
        (counter,) = choose_readiness_counters(
            readiness,
            (),
            charge=cross_loop_scheduler._new_relation_work_budget(),
        )
        self.assertEqual(counter.uniform_arrival_count(), 2)

    def test_done_roots_drop_behind_polls_of_every_rank(self) -> None:
        """A pair's producer behind root barriers from a root polling every
        rank (transitively, or from a gated root) runs after every rank's
        launch: the pair needs no done barrier, and the producer is barrier
        gated.  The polling root itself, a root beside it and one with no
        barrier from it keep theirs."""

        def plan(pairs, polls, barriers, edges=frozenset()):
            return _unordered_reuse_roots(
                pairs,
                frozenset(edges),
                (),
                frozenset(),
                frozenset(polls),
                frozenset(barriers),
            )

        # 1 polls; 1 -> 2 -> 3 and 2 -> 4.
        barriers = {(1, 2), (2, 3), (2, 4)}
        gated = (frozenset(), frozenset((3,)))
        self.assertEqual(plan(((3, 5),), {1}, barriers), gated)
        self.assertEqual(plan(((4, 5),), {1}, barriers), (frozenset(), frozenset((4,))))
        self.assertEqual(
            plan(((1, 5),), {1}, barriers), (frozenset((1, 5)), frozenset())
        )
        self.assertEqual(
            plan(((3, 5),), set(), barriers), (frozenset((3, 5)), frozenset())
        )
        self.assertEqual(
            plan(((6, 5),), {1}, barriers), (frozenset((6, 5)), frozenset())
        )
        # A whole-root peer edge's consumer is gated (by its own waits), and a
        # root after it by the barrier.
        self.assertEqual(
            plan(((2, 5),), set(), barriers, {(0, 2)}), (frozenset(), frozenset())
        )
        self.assertEqual(plan(((3, 5),), set(), barriers, {(0, 2)}), gated)

    def test_root_barrier_selection_is_forward_and_transitively_minimal(self) -> None:
        obligations = (
            ((0, 1), frozenset(((0, None, None),))),
            ((1, 2), frozenset(((1, None, None),))),
            ((0, 2), frozenset(((2, None, None),))),
        )
        self.assertEqual(
            _select_root_barrier_edges(
                obligations_by_root_pair=obligations,
                covered_obligations=frozenset(),
                wait_placement=_WaitPlacement(),
                cover_sources={},
            ),
            frozenset(((0, 1), (1, 2))),
        )
        with self.assertRaisesRegex(exc.CrossLoopSchedulingError, "source-ordered"):
            _select_root_barrier_edges(
                obligations_by_root_pair=(((1, 0), frozenset(((3, None, None),))),),
                covered_obligations=frozenset(),
                wait_placement=_WaitPlacement(),
                cover_sources={},
            )
