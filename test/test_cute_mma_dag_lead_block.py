"""A configured rdim whose block a lead owns, in a variant of
``examples/paged_attention.py``: its query blocks are counted by a root tile
of ``q_block`` tokens, which tiles no dot, so ``q_block``'s block is a
lead's as well as the block of the ``num_queries_per_kv * q_block`` rows.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from helion._compiler.cute import cute_mma_dag as dag
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import cpu_target
from helion._testing.paged_attention_batch import example_variant
from helion._testing.paged_attention_batch import kernel_arguments
from helion._testing.paged_attention_batch import paged_batch

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.cpu_only

_LEAD_BLOCK = (
    (
        "    num_q_blocks = q.size(0) // q_block_size + num_seqs\n",
        "    num_q_blocks = q.size(0) + num_seqs * q_block_size\n",
    ),
    (
        "[num_q_blocks, num_heads], block_size=[1, num_queries_per_kv]",
        "[num_q_blocks, num_heads], block_size=[q_block_size, num_queries_per_kv]",
    ),
    ("        gid = q_blk_tile.begin\n", "        gid = q_blk_tile.id\n"),
)


def test_seeds_leave_a_lead_block_at_one_row(tmp_path: Path) -> None:
    # Normalization pins a lead to one row, so a block that sizes a lead as
    # well as the configured rows is no configured block: the seeds, the
    # compiler default and the reference keep it at one row, where strict
    # normalization keeps them, rather than a tile it undoes.
    module = example_variant(tmp_path, "lead_block", *_LEAD_BLOCK)
    args = paged_batch(
        [1, 5, 40], [40, 37, 200], num_heads=32, num_kv_heads=8, head_dim=128
    )
    with cpu_target():
        bound = cpu_bind(module.paged_attention_kernel, kernel_arguments(module, args))
    spec = bound.config_spec
    facts = spec.cute_mma_dag_facts
    assert facts is not None
    leads = [axis.block_id for axis in facts.axes if axis.kind == dag.AXIS_LEAD]
    assert 0 in leads and any(axis.configured == (0, 4) for axis in facts.axes)
    assert [block for block, _low, _high in facts.configured_ranges] == [1, 2]
    with cpu_target(), bound.env:
        configs = [
            *spec.compiler_seed_configs,
            spec.default_config(),
            spec.autotune_reference_config(),
        ]
        assert spec.compiler_seed_configs
        for config in configs:
            normalized = spec.normalized_config(config)
            assert normalized["block_sizes"] == config["block_sizes"]
            assert normalized["block_sizes"][0] == 1
            assert normalized["cute_mma_dag"] == config["cute_mma_dag"]
