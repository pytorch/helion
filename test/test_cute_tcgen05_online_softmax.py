"""CPU source-generation coverage of an online-softmax loop on tensor memory.

The loop's body is the scores' dot, epilogue work over them (the running
maximum, the weights, the denominator) and the weights' dot into the
accumulator: the region renderer keeps every vector in the thread holding
its row, the weights in registers, and may issue the scores' dot one
iteration ahead (``cute_mma_dag_lookahead``).
"""

from __future__ import annotations

import functools
import re
from typing import TYPE_CHECKING

import pytest
import torch

import helion
from helion._compiler.cute import cute_mma_dag as dag
from helion._compiler.cute import cute_mma_dag_tcgen05_regions as regions
from helion._compiler.cute.autotune.heuristics.cute_mma_dag import CuteMmaDagHeuristic
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import cpu_target
from helion._testing.paged_attention_batch import basis_attention
from helion._testing.paged_attention_batch import limited_attention

if TYPE_CHECKING:
    from helion.runtime.kernel import BoundKernel

pytestmark = pytest.mark.cpu_only


@functools.cache
def _bound() -> BoundKernel[object]:
    args = (
        *(torch.empty((8, 2048, 128), dtype=torch.bfloat16) for _ in range(3)),
        torch.empty((8,), dtype=torch.int64),
    )
    with cpu_target():
        return cpu_bind(
            helion.kernel(limited_attention, backend="cute", static_shapes=True), args
        )


def _source(**config: object) -> str:
    bound = _bound()
    with cpu_target():
        return bound.to_code(
            helion.Config(cute_mma_dag="tcgen05", cute_mma_dag_warps=4, **config)
        )


def _loop(source: str) -> str:
    body = source.split("for md_i in cutlass.range(")[1]
    return body.split("\n    cute.arch.barrier()\n")[0]


def test_region_facts() -> None:
    bound = _bound()
    facts = bound.config_spec.cute_mma_dag_facts
    assert facts is not None and facts.tcgen05 is not None
    assert facts.tcgen05.lookahead_loop < 0
    assert facts.tcgen05.ahead_loops == (0,)
    with cpu_target(), bound.env, bound.host_function:
        program = dag.match_mma_dag(bound.host_function.device_ir.graphs)
        assert program is not None
        assert program.vec_slots and not regions.region_needs_scratch(program)
        # The output is a plain tile: every row exists.
        assert regions.region_live_rows(program) is None
        assert regions.region_ahead_loops(program) == (0,)


def test_program_order_source() -> None:
    source = _source(block_sizes=[128, 64], cute_mma_dag_stages=2)
    # No vector scratch: 114688 B of tiles leave room for a second CTA on
    # the SM (2 KB more would not).
    (smem,) = re.findall(
        r"md_smem = cute\.arch\.alloc_smem\(cutlass\.Uint8, (\d+),", source
    )
    assert int(smem) == 114688
    loop = _loop(source)
    # Two batches an iteration, each with its commit; the weights go to
    # their exchange tile from registers, so the loop's only tensor-memory
    # stores are the rescaled accumulator's two chunks.
    assert loop.count("tcgen05_commit(md_cb") == 2
    assert loop.count("tcgen05_st(") == 2
    assert "md_pre0" not in source and "md_live" not in source


def test_lookahead_source() -> None:
    source = _source(
        block_sizes=[128, 64], cute_mma_dag_stages=2, cute_mma_dag_lookahead="on"
    )
    assert "md_pre0 = cute.arch.alloc_smem" in source
    assert "mbarrier_init(md_pre0, 1)" in source
    head, loop = source.split("for md_i in cutlass.range(")
    loop = loop.split("\n    cute.arch.barrier()\n")[0]
    # The first scores' dot and its commit precede the loop, on the tiles
    # that landed in the ring's last slot.
    first = head.rsplit("mbar_wait(md_pre0, 0)", 1)[1]
    assert first.count("tcgen05_mma(") == 8 and first.count("tcgen05_commit(md_cb") == 1
    # An iteration: the weights' dot, the next scores' dot under its
    # guard, one commit, then the refill of the other slot.
    assert loop.count("tcgen05_commit(md_cb") == 1
    issue = loop.split("tcgen05_commit(md_cb")[0]
    assert "if md_i + 1 < 32:" in issue
    refill = loop.split("tcgen05_commit(md_cb")[1]
    assert refill.count("cp_async_bulk_tensor_shared_cta_global(") == 4
    assert (
        "mbarrier_arrive_expect_tx(md_full0 + (md_rk0 + 1) % 2, cutlass.Int32("
        in refill
    )


@pytest.mark.parametrize(
    ("blocks", "stages", "lookahead"),
    [
        ([128, 64], 2, "on"),
        ([64, 32], 3, "on"),
        # One ring slot holds no tile ahead: the knob is shed.
        ([128, 64], 1, "off"),
    ],
)
def test_lookahead_legality(blocks: list[int], stages: int, lookahead: str) -> None:
    bound = _bound()
    config = helion.Config(
        block_sizes=blocks,
        cute_mma_dag="tcgen05",
        cute_mma_dag_warps=4,
        cute_mma_dag_stages=stages,
        cute_mma_dag_lookahead="on",
    )
    with cpu_target(), bound.env:
        normalized = bound.config_spec.normalized_config(config)
    assert normalized.config["cute_mma_dag"] == "tcgen05"
    assert normalized.config["block_sizes"] == blocks
    assert normalized.config["cute_mma_dag_lookahead"] == lookahead


def test_seeds_lead_with_the_lookahead() -> None:
    bound = _bound()
    with cpu_target(), bound.env:
        seeds = CuteMmaDagHeuristic.get_seed_configs(
            bound.env, bound.host_function.device_ir
        )
    assert seeds
    first = seeds[0].config
    assert first["cute_mma_dag"] == "tcgen05"
    assert first["cute_mma_dag_lookahead"] == "on"
    # The same tile in program order follows it.
    second = seeds[1].config
    assert second["block_sizes"] == first["block_sizes"]
    assert second["cute_mma_dag"] == "tcgen05"
    assert second.get("cute_mma_dag_lookahead", "off") == "off"


def test_lookahead_tail_waits_for_the_ring() -> None:
    # The weights' dot of this loop reads the value tile staged once ahead
    # of it: no dot of an iteration's last batch waits for the ring's slot.
    # The next scores' dot, issued with that batch, reads the keys in it,
    # so the batch waits for the slot before the dot goes out.
    args = (
        torch.empty((2048, 128), dtype=torch.bfloat16),
        torch.empty((32, 64, 128), dtype=torch.bfloat16),
        torch.empty((64, 128), dtype=torch.bfloat16),
    )
    with cpu_target():
        bound = cpu_bind(
            helion.kernel(basis_attention, backend="cute", static_shapes=True), args
        )
        facts = bound.config_spec.cute_mma_dag_facts
        assert facts is not None and facts.tcgen05 is not None
        assert facts.tcgen05.ahead_loops == (0,)
        source = bound.to_code(
            helion.Config(
                block_sizes=[128],
                cute_mma_dag="tcgen05",
                cute_mma_dag_warps=4,
                cute_mma_dag_stages=2,
                cute_mma_dag_lookahead="on",
            )
        )
    assert "md_pre0 = cute.arch.alloc_smem" in source
    loop = _loop(source)
    (batch,) = re.findall(
        r"mbar_wait\(md_full0 \+ md_st0, md_rd0\)\n\s+if md_i \+ 1 < 32:\n"
        r"((?:\s+.*\n)*?)\s+_helion_mma_dag_tc\.prims\.tcgen05_commit\(md_cb",
        loop,
    )
    # ... the eight MMAs of the next iteration's scores, under the guard.
    assert batch.count("tcgen05_mma(") == 8
    assert loop.count("mbar_wait(md_full0 + md_st0, md_rd0)") == 1
