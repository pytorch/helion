"""Pins of KNOWN_GAPS.md,
where-arms-of-two-dtypes-selected-in-the-device-languages-promotion.

The lowering of ``torch.where`` hands its two arms to the device language as
they are, and Triton selects in its own promotion of the two: an Int8 beside
a UInt8 is a UInt8, and a 0-d element beside a tile is selected in the wider
of the two, where PyTorch keeps the tile's dtype.  Each test holds what the
generated code stores, beside eager's value.

The kernels are made without ``debug_dtype_asserts``, which the dtype-asserts
job turns on for every kernel: that mode casts every node to its traced
dtype behind the node, the where's included, and so converts what these
tests show unconverted.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch

import helion
from helion._testing import skipIfRefEagerMark
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import mock_cuda_unavailable
from helion._testing.triton_codegen import interpret_triton_selection
import helion.language as hl

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = [
    pytest.mark.cpu_only,
    skipUnlessBackends(["triton"]),
    skipIfRefEagerMark("executes generated source through Triton's CPU interpreter"),
]


def _tiles(
    a: torch.Tensor, b: torch.Tensor, y: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    for t in hl.tile(out.size(0)):
        out[t] = torch.where(y[t] > 50, a[t], b[t])
    return out


def _element(
    a: torch.Tensor, b: torch.Tensor, y: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    for t in hl.tile(out.size(0)):
        out[t] = torch.where(y[t] > 50, b[0], a[t])
    return out


def _outer_where(
    a: torch.Tensor,
    b: torch.Tensor,
    u: torch.Tensor,
    y: torch.Tensor,
    out: torch.Tensor,
) -> torch.Tensor:
    for t in hl.tile(out.size(0)):
        inner = torch.where(y[t] > 50, b[0], a[t])
        out[t] = torch.where(y[t] < 50, inner, u[t] + 0)
    return out


def _run(
    fn: object,
    args: tuple[torch.Tensor, ...],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Bind ``fn`` on the CPU and run its Triton code in Triton's CPU
    interpreter: the kernel writes into the last of ``args``."""
    with mock_cuda_unavailable():
        kernel = helion.kernel(
            fn,
            autotune_effort="none",
            static_shapes=True,
            debug_dtype_asserts=False,
        )
        bound = kernel.bind(args)
        code = bound.to_code(bound.config_spec.default_config())
    interpret_triton_selection(code, args, tmp_path / "where.py", monkeypatch)


_Y = [4, 100, 9]


def test_an_int8_arm_beside_a_uint8_arm_is_selected_as_a_uint8(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    a = torch.tensor([5, -3, 100], dtype=torch.int8)
    b = torch.tensor([0, 200, 2], dtype=torch.uint8)
    y = torch.tensor(_Y, dtype=torch.int32)
    out = torch.zeros(3, dtype=torch.int64)
    _run(_tiles, (a, b, y, out), tmp_path, monkeypatch)
    assert out.tolist() == [0, 253, 2]
    assert torch.where(y > 50, a, b).tolist() == [0, -3, 2]


def test_an_int64_element_beside_an_int8_tile_is_not_wrapped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    a = torch.tensor([5, -3, 100], dtype=torch.int8)
    b = torch.tensor([300, 0, 0])
    y = torch.tensor(_Y, dtype=torch.int32)
    out = torch.zeros(3, dtype=torch.int64)
    _run(_element, (a, b, y, out), tmp_path, monkeypatch)
    assert out.tolist() == [5, 300, 100]
    assert torch.where(y > 50, b[0], a).tolist() == [5, 44, 100]


def test_a_float32_element_beside_a_float16_tile_is_not_rounded(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    a = torch.tensor([5.5, -3.25, 100.0], dtype=torch.float16)
    b = torch.tensor([0.3, 0.0, 0.0])
    y = torch.tensor(_Y, dtype=torch.int32)
    out = torch.zeros(3, dtype=torch.float64)
    _run(_element, (a, b, y, out), tmp_path, monkeypatch)
    assert out.tolist() == [5.5, 0.30000001192092896, 100.0]
    want = torch.zeros(3, dtype=torch.float64)
    want[:] = torch.where(y > 50, b[0], a)
    assert want.tolist() == [5.5, 0.300048828125, 100.0]


# What the entry's "Why deferred" says of a reader: the inner where is an
# Int8 for eager and is held in Triton's Int64, and the outer where, of that
# and a UInt8, selects in Int64 and is eager's.  A conversion of the inner
# where alone to its Int8 makes the outer one a UInt8: 253 for -3.
def test_a_where_of_a_wider_where_and_a_uint8_is_eagers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    a = torch.tensor([-3, -5, -7], dtype=torch.int8)
    b = torch.tensor([0, 0, 0])
    u = torch.tensor([2, 2, 2], dtype=torch.uint8)
    y = torch.tensor([4, 9, 4], dtype=torch.int32)
    out = torch.zeros(3, dtype=torch.int64)
    _run(_outer_where, (a, b, u, y, out), tmp_path, monkeypatch)
    inner = torch.where(y > 50, b[0], a)
    assert out.tolist() == torch.where(y < 50, inner, u + 0).tolist() == [-3, -5, -7]
