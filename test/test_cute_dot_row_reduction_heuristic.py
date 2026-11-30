"""The seeds of ``CuteDotRowReductionHeuristic``: the key tile and the
query tile of a row-reduced dot in-thread, and the key tile alone, in the
order of the target. CPU binds only: the tests read seed configs and
generated source."""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING

import pytest
import torch

import helion
from helion._compiler.cute.autotune.heuristics.cute_dot_row_reduction import (
    CuteDotRowReductionHeuristic,
)
from helion._compiler.cute.target_facts import B200
from helion._testing import import_example
from helion._testing import patch_target_facts
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import forbid_native_compile
from helion._testing.cute_codegen import mock_cuda_unavailable
import helion.language as hl

if TYPE_CHECKING:
    from helion.runtime.kernel import BoundKernel

pytestmark = pytest.mark.cpu_only

pytest.importorskip("cutlass")


@functools.cache
def _fp8_attention(*, b200: bool = True) -> BoundKernel:
    """examples/fp8_attention.py bound on CPU, once per target for the
    module: its loop nest is batch-head, query tile, key tile. ``b200``
    binds it for a B200; otherwise the target has no hardware identity, as
    on a device the heuristic's readings do not cover."""
    fp8_attention_kernel = import_example("fp8_attention").fp8_attention_kernel
    kernel = helion.kernel(
        fp8_attention_kernel.fn,
        backend="cute",
        static_shapes=True,
        autotune_effort="none",
    )
    batch, heads, seq_len, head_dim = 1, 4, 256, 64
    q = torch.empty((batch * heads, seq_len, head_dim), dtype=torch.float8_e4m3fn)
    v = torch.empty((batch * heads, head_dim, seq_len), dtype=torch.float8_e4m3fn)
    with mock_cuda_unavailable(), forbid_native_compile():
        if not b200:
            return cpu_bind(kernel, (q, q, v, batch, heads))
        with patch_target_facts(hardware=B200.hardware_info()):
            return cpu_bind(kernel, (q, q, v, batch, heads))


def _key_and_query_slots(bound: BoundKernel) -> tuple[int, int, int]:
    """The ``num_threads`` slots of the key tile and of the query tile of
    examples/fp8_attention.py, and the block id of the loop that has the
    query tile: (batch-head, query tile)."""
    assert bound.host_function is not None
    spec = bound.config_spec
    key_tile = next(
        graph.block_ids[0]
        for graph in bound.host_function.device_ir.graphs
        if type(graph).__name__ == "ForLoopGraphInfo" and len(graph.block_ids) == 1
    )
    (loop,) = [item for item in spec.loop_orders if len(item.block_ids) > 1]
    slots = [item.block_id for item in spec.num_threads]
    return slots.index(key_tile), slots.index(loop.block_ids[-1]), loop.block_id


def test_cute_dot_row_reduction_seed_keeps_the_softmax_axes_in_thread() -> None:
    """``hl.dot`` over head_dim whose result is reduced (``amax``/``sum``) over
    the key tile, in a loop nest of batch-head, query tile, key tile, on a
    B200: the first seed, which is also the default, has the key tile and the query
    tile in-thread (``num_threads`` 1), the query's axis first in the order
    of the loop that has it, and the opt2 pipeline. The row statistics and
    the ``p @ v`` running sum stay in registers."""
    bound = _fp8_attention()
    assert bound.host_function is not None
    device_ir = bound.host_function.device_ir
    with (
        mock_cuda_unavailable(),
        forbid_native_compile(),
        patch_target_facts(hardware=B200.hardware_info()),
    ):
        assert CuteDotRowReductionHeuristic.is_eligible(bound.env, device_ir)
        spec = bound.config_spec
        seeds = CuteDotRowReductionHeuristic.get_seed_configs(bound.env, device_ir)
        assert seeds is not None and len(seeds) == 2
        first, second = seeds
        assert first == CuteDotRowReductionHeuristic.get_seed_config(
            bound.env, device_ir
        )
        key_slot, query_slot, loop = _key_and_query_slots(bound)
        assert query_slot != key_slot
        threads = first["num_threads"]
        assert threads[key_slot] == 1 and threads[query_slot] == 1
        assert sum(threads) == 2
        assert spec.loop_orders.config_get(first["loop_orders"], loop) == [1, 0]
        assert first["cute_compiler_pipeline"] == "opt2"
        assert "cute_dot_row_reduction" in spec.autotuner_heuristics
        default = spec.default_config()
        assert default["num_threads"] == threads
        assert default["cute_compiler_pipeline"] == "opt2"
        assert spec.loop_orders.config_get(default["loop_orders"], loop) == [1, 0]
        # The default lowers: the row max and sum accumulate in registers
        # instead of block-wide grouped reductions.
        code = bound.to_code(default)
        assert "qk_max_lane_acc" in code
        assert "l_ij_lane_acc" in code


def test_cute_dot_row_reduction_second_seed_keeps_the_key_tile_alone() -> None:
    """The second seed of the same kernel: the key tile in-thread, with the
    query tile, the loop order and the pipeline as the reference config has
    them. It is a candidate and generates code."""
    bound = _fp8_attention()
    assert bound.host_function is not None
    device_ir = bound.host_function.device_ir
    with (
        mock_cuda_unavailable(),
        forbid_native_compile(),
        patch_target_facts(hardware=B200.hardware_info()),
    ):
        spec = bound.config_spec
        seeds = CuteDotRowReductionHeuristic.get_seed_configs(bound.env, device_ir)
        assert seeds is not None and len(seeds) == 2
        second = seeds[1]
        key_slot, _query_slot, loop = _key_and_query_slots(bound)
        threads = second["num_threads"]
        assert threads[key_slot] == 1
        assert sum(threads) == 1
        assert "loop_orders" not in second.config
        assert "cute_compiler_pipeline" not in second.config
        planted = [
            config
            for config in spec.compiler_seed_configs
            if config.config.get("num_threads") == threads
        ]
        assert len(planted) == 1
        # As the search would run it: transferred to a full config.
        transferred = spec.create_config_generation().transfer_seed(planted[0])
        assert transferred is not None
        full = transferred[1]
        assert full["num_threads"] == threads
        assert full["cute_compiler_pipeline"] == "default"
        assert spec.loop_orders.config_get(full["loop_orders"], loop) == [0, 1]
        code = bound.to_code(full)
        assert "qk_max_lane_acc" in code
        assert "l_ij_lane_acc" in code


def test_cute_dot_row_reduction_key_seed_leads_off_the_measured_targets() -> None:
    """On a target the readings do not cover, the key tile in-thread alone
    stays the first seed and the default, and the seed with the query tile
    is the second."""
    bound = _fp8_attention(b200=False)
    assert bound.host_function is not None
    device_ir = bound.host_function.device_ir
    with mock_cuda_unavailable(), forbid_native_compile():
        spec = bound.config_spec
        seeds = CuteDotRowReductionHeuristic.get_seed_configs(bound.env, device_ir)
        assert seeds is not None and len(seeds) == 2
        first, second = seeds
        key_slot, query_slot, _loop = _key_and_query_slots(bound)
        assert sum(first["num_threads"]) == 1 and first["num_threads"][key_slot] == 1
        assert "cute_compiler_pipeline" not in first.config
        assert second["num_threads"][query_slot] == 1
        assert second["cute_compiler_pipeline"] == "opt2"
        default = spec.default_config()
        assert default["num_threads"] == first["num_threads"]
        assert default["cute_compiler_pipeline"] == "default"


def test_cute_dot_row_reduction_query_seed_needs_the_query_in_a_loop_nest() -> None:
    """A query tile that is its loop's only axis has no loop order to put it
    first in: the kernel gets the key tile in-thread alone, and no loop
    order."""

    @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
    def row_max(q: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
        seq_len, _ = q.shape
        out = torch.empty([seq_len], dtype=torch.float32, device=q.device)
        for tile_m in hl.tile(seq_len):
            best = hl.full([tile_m], float("-inf"), dtype=torch.float32)
            q_tile = q[tile_m, :]
            for tile_n in hl.tile(seq_len):
                k_tile = k[tile_n, :]
                scores = hl.dot(q_tile, k_tile.transpose(0, 1))
                best = torch.maximum(best, torch.amax(scores, dim=-1))
            out[tile_m] = best
        return out

    # (fp8, as the example: a bfloat16 dot of this shape is the mma-dag
    # family's, which seeds for itself)
    q = torch.empty(64, 64, dtype=torch.float8_e4m3fn)
    with mock_cuda_unavailable(), forbid_native_compile():
        bound = cpu_bind(row_max, (q, q))
        assert bound.host_function is not None
        device_ir = bound.host_function.device_ir
        seeds = CuteDotRowReductionHeuristic.get_seed_configs(bound.env, device_ir)
        assert seeds is not None and len(seeds) == 1
        assert sum(seeds[0]["num_threads"]) == 1
        assert "loop_orders" not in seeds[0].config
        assert "cute_dot_row_reduction" in bound.config_spec.autotuner_heuristics


def test_cute_dot_row_reduction_seed_needs_a_row_reduction() -> None:
    """A dot whose N axis is only stored (no reduction over it) gets no seed."""

    @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
    def scores(q: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
        batch_heads, seq_len, _ = q.shape
        out = torch.empty(
            [batch_heads, seq_len, seq_len], dtype=torch.float32, device=q.device
        )
        for bh in hl.grid(batch_heads):
            for tile_m in hl.tile(seq_len):
                q_tile = q[bh, tile_m, :]
                for tile_n in hl.tile(seq_len):
                    k_tile = k[bh, tile_n, :]
                    out[bh, tile_m, tile_n] = hl.dot(q_tile, k_tile.transpose(0, 1))
        return out

    q = torch.empty(2, 64, 64, dtype=torch.bfloat16)
    with mock_cuda_unavailable(), forbid_native_compile():
        bound = cpu_bind(scores, (q, q))
        assert bound.host_function is not None
        assert not CuteDotRowReductionHeuristic.is_eligible(
            bound.env, bound.host_function.device_ir
        )
        assert "cute_dot_row_reduction" not in bound.config_spec.autotuner_heuristics
