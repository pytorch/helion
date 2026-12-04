"""The sign fold of a direct side's scales against a blocked tensor laid out
on the host, with K padding in every 128-row chunk."""

from __future__ import annotations

import inspect
from types import FunctionType
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("cutlass")

from helion._compiler.cute import block_scaled_runtime as runtime

pytestmark = pytest.mark.cpu_only


def _host_transform(fn, **bindings) -> FunctionType:
    body = inspect.unwrap(fn)
    # CuTe replaces __code__ on first compile and keeps the original Python
    # body for preprocessing: host arithmetic runs that body.
    code = getattr(body, "_original_code", body.__code__)
    return FunctionType(code, {**body.__globals__, **bindings})


class _Words:
    """The 32-bit words of a list of 64-bit pairs: a stage's scales are read
    as words and written back as pairs of the same memory."""

    def __init__(self, pairs: list[int]) -> None:
        self.pairs = pairs

    def __getitem__(self, index: int) -> int:
        return (self.pairs[index // 2] >> (32 * (index % 2))) & 0xFFFFFFFF


@pytest.mark.parametrize("bk", [64, 128, 256])
def test_wide_direct_scale_stage_matches_blocked_tensor(bk: int) -> None:
    # The scalar CuTe functions themselves, run over host integers. The
    # oracle lays a [row, group] scale tensor out with reshape and transpose:
    # it does not repeat the word-to-coordinate formula under test.
    scalar = SimpleNamespace(
        Uint32=int, Uint64=int, const_expr=lambda value: value, range_constexpr=range
    )
    mask = _host_transform(runtime._mask_tail_scale_pair, cutlass=scalar)
    load = _host_transform(
        runtime._direct_scale_load, cutlass=scalar, _mask_tail_scale_pair=mask
    )
    fold = _host_transform(runtime._direct_scale_fold, cutlass=scalar)
    rows, groups = 256, bk // 16
    rng = np.random.default_rng(404)
    logical = rng.integers(0, 256, (rows, groups), dtype=np.uint8)
    logical[:, -2:] = 255  # NaN in the padding groups of both row chunks
    logical[128, 0] = 128  # negative zero, the first scale of the second chunk

    def block(x: np.ndarray) -> np.ndarray:
        return x.reshape(2, 4, 32, -1, 4).transpose(0, 3, 2, 1, 4).copy().ravel()

    pairs = block(logical).view(np.uint64).tolist()
    word_count = 2 * len(pairs)
    row_bytes = bk // 2
    chunk_mask = row_bytes // 16 - 1
    physical_count = rows * row_bytes // 8
    data = rng.integers(0, 1 << 64, physical_count, dtype=np.uint64)
    indices = np.arange(physical_count, dtype=np.uint64).reshape(rows, groups) * 8
    address = ((indices ^ (((indices >> 7) & chunk_mask) << 4)) // 8).astype(int)
    assert np.unique(address).size == physical_count
    sentinel = 0xDAB0DAB0
    for ki in (0, 1):
        # Stage 1 with its guards: stage 0 and the word behind stay as they are.
        sf = [sentinel] * len(pairs) + pairs.copy() + [sentinel]
        payload = [sentinel] * physical_count + data.tolist() + [sentinel]
        for ix in range(len(pairs)):
            stored, masked = load(
                ix, False, 1, _Words(sf), word_count, 128 * (bk // 64), (ki, 1, 2)
            )
            fold(
                stored,
                masked,
                ix,
                1,
                sf,
                word_count,
                payload,
                physical_count * 8,
                row_bytes,
                chunk_mask,
                0,
                rows,
            )
        valid = logical.copy()
        if ki == 1:
            valid[:, -2:] = 0
        flips = (valid >> 7).astype(np.uint64) * np.uint64(0x8888888888888888)
        expected = data.copy()
        expected[address] ^= flips
        assert sf == [sentinel] * len(pairs) + block(valid & 127).view(
            np.uint64
        ).tolist() + [sentinel]
        assert payload == [sentinel] * physical_count + expected.tolist() + [sentinel]
