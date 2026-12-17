"""Lane arrays of Metal kernels, rendered on CPU: a bfloat array is declared
float and read back through ``helion_bf16_trunc``
(``lane_fold.widen_bfloat_lane_arrays``), as Metal miscompiles per-thread
bfloat arrays.  ``test_metal.py``'s ``TestMetalLaneArrays`` runs them on
MPS."""

from __future__ import annotations

import re

import pytest
import torch

import helion
from helion._testing import skipUnlessBackends
from helion._testing.metal import render_msl
from helion._testing.metal import scores_softmax

pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["metal"])]

#: One SIMD group: 2 threads by 8 lanes of keys and 16 threads of queries,
#: and the scalar contraction walks the 32-wide head dim in slice lanes.
_SCALAR = helion.Config(block_sizes=[16, 16], num_warps=1, metal_matmul="scalar")


def _lane_arrays(dtype: torch.dtype) -> tuple[str, list[tuple[str, str, str]]]:
    """The MSL at ``_SCALAR``, and each lane array it declares: its element
    type, name and lanes."""
    q, k = torch.randn(8, 32, dtype=dtype), torch.randn(16, 32, dtype=dtype)
    msl = render_msl(scores_softmax, (q, k), _SCALAR)
    return msl, re.findall(r"(\w+) (\w+_lanes__lane\d+)\[(\d+)\];", msl)


def test_bfloat_keys_held_in_float() -> None:
    # 32 head-dim lanes x 8 keys: 512 bytes of bfloat arrays per thread,
    # which Metal reads back wrong.  Each array holds float: one store of
    # the widened key, and both later passes' reads narrowed back exactly.
    msl, arrays = _lane_arrays(torch.bfloat16)
    assert [(t, n) for t, _, n in arrays] == [("float", "8")] * 32, msl
    for _, name, _ in arrays:
        assert len(re.findall(rf"\b{name}\[lane_\d+\] = \w+;", msl)) == 1, name
        reads = re.findall(rf"(\S*)\b{name}\[lane_\d+\](?! =)", msl)
        assert reads == ["helion_bf16_trunc("] * 2, (name, reads)
    assert "inline bfloat helion_bf16_trunc(float v) {" in msl, msl


def test_half_keys_stay_half() -> None:
    msl, arrays = _lane_arrays(torch.float16)
    assert [(t, n) for t, _, n in arrays] == [("half", "8")] * 32, msl
    assert "helion_bf16_trunc" not in msl, msl
