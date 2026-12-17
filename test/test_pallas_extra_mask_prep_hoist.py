"""A compact worklist's resident prep hoist and a load's ``extra_mask``.

The hoist replaces the transpose of a resident load by a read of a cache
that is filled from the resident window, not through the load's lowering.
A load with an ``extra_mask`` keeps its own lowering, which selects by the
mask.  The checks read generated code: a compact worklist needs a TPU to
run.
"""

from __future__ import annotations

import pytest
import torch

import helion
from helion._testing import TestCase
from helion._testing import onlyBackends
import helion.language as hl

pytestmark = pytest.mark.cpu_only


@helion.kernel(backend="pallas", static_shapes=True)
def masked_k_load(q, k, v, q_offsets, kv_offsets):
    """Jagged attention scores whose K load keeps the rows that begin with a
    positive element."""
    H = hl.specialize(q.size(1))
    D = hl.specialize(q.size(2))
    num_sequences = q_offsets.size(0) - 1
    out = torch.empty_like(q)
    for seq_idx in hl.grid(num_sequences):
        q_start = q_offsets[seq_idx]
        q_end = q_offsets[seq_idx + 1]
        k_start = kv_offsets[seq_idx]
        k_end = kv_offsets[seq_idx + 1]
        for tile_q in hl.tile(q_start, q_end):
            q_blk = q[tile_q, :, :].transpose(0, 1)
            acc = hl.zeros([H, tile_q, D], dtype=torch.float32)
            for tile_kv in hl.tile(k_start, k_end):
                keep = (k[tile_kv, 0, 0] > 0)[:, None, None]
                k_blk = hl.load(
                    k, [tile_kv, slice(None), slice(None)], extra_mask=keep
                ).transpose(0, 1)
                v_blk = v[tile_kv, :, :].transpose(0, 1)
                scores = torch.bmm(q_blk, k_blk.transpose(-2, -1))
                acc = acc + torch.bmm(scores.to(v.dtype), v_blk)
            out[tile_q, :, :] = acc.transpose(0, 1).to(out.dtype)
    return out


def _offsets(lengths: list[int]) -> torch.Tensor:
    ends = torch.cumsum(torch.tensor(lengths, dtype=torch.int32), 0)
    return torch.cat([torch.zeros(1, dtype=torch.int32), ends.to(torch.int32)])


@onlyBackends(["pallas"])
class TestPallasExtraMaskPrepHoist(TestCase):
    def test_load_with_an_extra_mask_gets_no_prep_cache(self) -> None:
        """The masked K load is the select and its transpose reads no prep
        cache; the V load beside it still reads its cache."""
        q_offsets = _offsets([12, 20, 5, 30])
        kv_offsets = _offsets([13, 7, 19, 11])
        q_rows, kv_rows = int(q_offsets[-1]), int(kv_offsets[-1])
        args = (
            torch.randn(q_rows, 4, 128),
            torch.randn(kv_rows, 4, 128),
            torch.randn(kv_rows, 4, 128),
            q_offsets,
            kv_offsets,
        )
        code = masked_k_load.bind(args).to_triton_code(
            helion.Config(
                block_sizes=[8, 8],
                pallas_loop_type="unroll",
                pallas_worklist_grouping=1,
            )
        )
        self.assertIn("def _rc_prep_refill():", code)
        body = code[code.index("def _dynamic_unroll_body") :]
        self.assertNotIn("k_prep[", body)
        self.assertRegex(body, r"= jnp\.where\(keep, k\[[^\n]*, :, :\], ")
        self.assertRegex(body, r"\bv_blk = v_prep\[")
