"""Rows of a matrix product that go to computed places: what the programs of Blackwell's
tensor cores take (``test_cute_mma_dag_gathered_rows.py`` runs them)."""

from __future__ import annotations

import re

import pytest
import torch

import helion
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import cpu_target
import helion.language as hl

pytestmark = pytest.mark.cpu_only

CONFIG = helion.Config(block_sizes=[64, 64, 64], cute_mma_dag="tcgen05")


@helion.kernel(backend="cute", static_shapes=True)
def _to_picked_columns(x: torch.Tensor, w: torch.Tensor, out: torch.Tensor) -> None:
    for p, c in hl.tile([x.size(1), w.size(2)]):
        acc = hl.zeros([p, c], dtype=torch.float32)
        for s in range(2):
            for k in hl.tile(x.size(2)):
                acc = hl.dot(x[s, p, k], w[s, k, c], acc=acc)
        out[2 * c.index, p] = acc.to(out.dtype).T


@helion.kernel(backend="cute", static_shapes=True)
def _with_a_sum_to_picked_rows(
    x: torch.Tensor, w: torch.Tensor, place: torch.Tensor, out: torch.Tensor
) -> None:
    for p, c in hl.tile([x.size(1), w.size(2)]):
        acc = hl.zeros([p, c], dtype=torch.float32)
        for s in range(2):
            for k in hl.tile(x.size(2)):
                acc = hl.dot(x[s, p, k], w[s, k, c], acc=acc)
        value = (acc + acc.sum(0)[None, :]).to(out.dtype)
        at = place[p]
        hl.store(out, [at, c], value, extra_mask=(at >= 0)[:, None])


def test_transposed_rows_at_computed_places_stay_off_tensor_memory() -> None:
    x, w = torch.empty(2, 2, 64, 64, dtype=torch.bfloat16)
    out = torch.empty(128, 64, dtype=torch.bfloat16)
    with cpu_target():
        spec = cpu_bind(_to_picked_columns, (x, w, out)).config_spec
        assert spec.cute_mma_dag is not None
        with pytest.raises(helion.exc.InvalidConfig, match="cute_mma_dag"):
            spec.normalized_config(CONFIG)


def test_a_stored_value_is_computed_before_the_test_of_its_row() -> None:
    """The sum of a tile's rows waits for every thread, also for one whose row is not
    stored."""
    x, w = torch.empty(2, 2, 64, 64, dtype=torch.bfloat16)
    place = torch.empty(64, dtype=torch.int32)
    out = torch.empty(192, 64, dtype=torch.bfloat16)
    with cpu_target():
        bound = cpu_bind(_with_a_sum_to_picked_rows, (x, w, place, out))
        code = bound.to_code(bound.config_spec.normalized_config(CONFIG))
    (stores,) = re.finditer(r"\n( +)if md_gm and md_gi < 192:\n((?:\1 .*\n)+)", code)
    assert "barrier(barrier_id=1" in code[: stores.start()]
    assert "stg_b32(" in stores[2] and "barrier" not in stores[2]
