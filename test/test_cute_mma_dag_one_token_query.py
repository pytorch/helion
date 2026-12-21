"""A query tile of one token in a variant of ``examples/paged_attention.py``:
its folded query, ``[1, num_queries_per_kv, head_dim]``, has a dim of one
element, and a pointwise pass after the flatten scales each of its rows (a
head of the group) by a factor of its own.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

import helion
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import cpu_target
from helion._testing.paged_attention_batch import example_variant
from helion._testing.paged_attention_batch import kernel_arguments
from helion._testing.paged_attention_batch import paged_batch

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.cpu_only

_ONE_TOKEN_ROW_SCALED = (
    (
        "            q_idx = query_start + q_block_offset + hl.arange(q_block_size)\n",
        "            q_idx = query_start + q_block_offset + hl.arange(1)\n",
    ),
    (
        "            block_m = num_queries_per_kv * q_block_size\n",
        "            block_m = num_queries_per_kv\n",
    ),
    (
        (
            "                q_row = (q_block_offset + hl.arange(q_block_size))"
            ".repeat_interleave(\n"
        ),
        "                q_row = (q_block_offset + hl.arange(1)).repeat_interleave(\n",
    ),
    (
        "                acc.view([q_block_size, num_queries_per_kv, head_dim]),\n",
        "                acc.view([1, num_queries_per_kv, head_dim]),\n",
    ),
    (
        "            qt = qt.flatten(start_dim=0, end_dim=1)\n",
        (
            "            qt = qt.flatten(start_dim=0, end_dim=1)\n"
            "            qt = qt * (hl.arange(block_m) + 1)[:, None].to(qt.dtype)\n"
        ),
    ),
)


def test_a_one_token_query_pass_scales_its_rows(tmp_path: Path) -> None:
    # The warp mode's pass over the folded query: the shared tile's rows are
    # the row map's (the group's sixteen heads), though the source's first
    # dim, of one element, puts its two tile dims at positions 1 and 2.
    # Each thread's packet lies in one row, so the pass scales it by that
    # row's factor.  Reading the access's (rows, columns) strides by source
    # position took the column stride for the rows' and swapped them: each
    # element was scaled by its column's factor, a wrong result.
    module = example_variant(tmp_path, "one_token", *_ONE_TOKEN_ROW_SCALED)
    args = paged_batch(
        [1] * 4, [40, 37, 20, 50], num_heads=32, num_kv_heads=2, head_dim=64
    )
    config = helion.Config(block_sizes=[1, 4, 4], cute_mma_dag="warp")
    with cpu_target():
        bound = cpu_bind(module.paged_attention_kernel, kernel_arguments(module, args))
        code = bound.to_code(config)
    assert "cutlass.Int32(md_pr8)\n" in code
    assert "cutlass.Int32(md_pc8 * 8 + " not in code
