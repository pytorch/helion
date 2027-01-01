"""``tl.dot`` of matrices that are smaller than the smallest ones a device multiplies,
and onto accumulators that are smaller than its result."""

from __future__ import annotations

from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest
import torch

import helion
from helion import _compat
from helion._testing import skipIfRefEagerMark
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import cpu_target
from helion._testing.triton_codegen import interpret_triton_selection
import helion.language as hl

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

pytestmark = [
    pytest.mark.cpu_only,
    skipIfRefEagerMark("inspects the generated code, and reference mode has none"),
    skipUnlessBackends(["triton"]),
]


def _numbers(*size: int) -> torch.Tensor:
    return torch.randint(-9, 10, size).float()


def _run(
    kernel: Callable[..., None],
    args: tuple[torch.Tensor, ...],
    block: int,
    smallest: int,
    path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> str:
    """The code of ``kernel`` for a device that multiplies no matrices with fewer than
    ``smallest`` rows or columns (16: Intel's), run by Triton's interpreter."""
    with (
        cpu_target(),
        patch.object(_compat, "_min_dot_size", lambda *_: (smallest,) * 3),
        patch.object(_compat, "_batched_dot_by_a_column_broken", lambda device: False),
    ):
        config = helion.Config(block_sizes=[block], num_warps=1)
        code = cpu_bind(kernel, args).to_triton_code(config)
    interpret_triton_selection(code, args, path, monkeypatch)
    return code


@helion.kernel(backend="triton", static_shapes=True)
def _added_products(
    a: torch.Tensor, b: torch.Tensor, c: torch.Tensor, out: torch.Tensor
) -> None:
    for h in hl.tile(a.size(0)):
        out[h, :, :] = torch.baddbmm(c[h, :, :], a[h, :, :], b[h, :, :])


@pytest.mark.parametrize("batch", (1, 4))
@pytest.mark.parametrize(
    "rows,columns,depth", ((16, 8, 16), (4, 16, 16), (16, 16, 2), (8, 4, 8))
)
def test_every_matrix_of_a_batch_is_padded(
    batch: int,
    rows: int,
    columns: int,
    depth: int,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    a = _numbers(8, rows, depth)
    b = _numbers(8, depth, columns)
    c = _numbers(8, rows, columns)
    out = torch.full_like(c, -1.0)
    path = tmp_path / "k.py"
    code = _run(_added_products, (a, b, c, out), batch, 16, path, monkeypatch)
    assert "tl.join(" in code
    assert torch.equal(out, c + a @ b)


@helion.kernel(backend="triton", static_shapes=True)
def _products_and_a_matrix(
    a: torch.Tensor, b: torch.Tensor, c: torch.Tensor, out: torch.Tensor
) -> None:
    for h in hl.tile(a.size(0)):
        out[h, :, :] = torch.baddbmm(c[:, :], a[h, :, :], b[h, :, :])


@helion.kernel(backend="triton", static_shapes=True)
def _products_and_a_row(
    a: torch.Tensor, b: torch.Tensor, c: torch.Tensor, out: torch.Tensor
) -> None:
    for h in hl.tile(a.size(0)):
        out[h, :, :] = torch.baddbmm(c[None, None, 0, :], a[h, :, :], b[h, :, :])


@helion.kernel(backend="triton", static_shapes=True)
def _linear_layers(
    a: torch.Tensor, b: torch.Tensor, c: torch.Tensor, out: torch.Tensor
) -> None:
    for h in hl.tile(a.size(0)):
        out[h, 0, :] = torch.addmm(c[0, :], a[h, 0, :], b[0, :, :])


@pytest.mark.parametrize("smallest", (1, 16))
@pytest.mark.parametrize(
    "kernel", (_products_and_a_matrix, _products_and_a_row, _linear_layers)
)
def test_an_accumulator_of_one_row_or_one_matrix(
    kernel: Callable[..., None],
    smallest: int,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``tl.dot`` broadcasts none, with (``smallest``) and without padding."""
    a, b, c = _numbers(8, 6, 32), _numbers(8, 32, 8), _numbers(6, 8)
    out = torch.zeros(8, 6, 8)
    code = _run(kernel, (a, b, c, out), 4, smallest, tmp_path / "k.py", monkeypatch)
    assert "tl.broadcast_to(" in code
    if kernel is _linear_layers:
        assert torch.equal(out[:, 0], c[0] + a[:, 0] @ b[0])
    else:
        assert torch.equal(
            out, (c if kernel is _products_and_a_matrix else c[0]) + a @ b
        )
