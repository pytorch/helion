"""Where Helion gives a batched ``tl.dot`` its one column twice."""

from __future__ import annotations

from typing import TYPE_CHECKING
from unittest.mock import patch

from packaging import version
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
    from pathlib import Path

    from helion.runtime.settings import DotPrecision

pytestmark = [
    pytest.mark.cpu_only,
    skipIfRefEagerMark("inspects the generated code, and reference mode has none"),
    skipUnlessBackends(["triton"]),
]

_TWICE = "tl.broadcast_to("


def _products(a: torch.Tensor, b: torch.Tensor, out: torch.Tensor) -> None:
    for h, j in hl.tile([a.size(0), b.size(2)]):
        out[h, :, j] = torch.bmm(a[h, :, :], b[h, :, j])


def _code(
    *,
    batch: int,
    columns: int = 1,
    warps: int = 4,
    dtype: torch.dtype = torch.float32,
    broken: bool = True,
    dot_precision: DotPrecision = "tf32",
) -> tuple[str, tuple[torch.Tensor, ...]]:
    a = torch.randint(-9, 10, (32, 4, 8)).to(dtype)
    b = torch.randint(-9, 10, (32, 8, 4)).to(dtype)
    args = a, b, torch.full((32, 4, 4), -1.0, dtype=dtype)
    kernel = helion.kernel(
        _products,
        backend="triton",
        static_shapes=True,
        dot_precision=dot_precision,
    )
    config = helion.Config(block_sizes=[batch, columns], num_warps=warps)
    with (
        cpu_target(),
        patch.object(_compat, "_batched_dot_by_a_column_broken", lambda device: broken),
        patch.object(_compat, "_min_dot_size", lambda *_: (1, 1, 1)),
    ):
        return cpu_bind(kernel, args).to_triton_code(config), args


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_the_column_twice_changes_no_value(
    dtype: torch.dtype, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    code, (a, b, out) = _code(batch=16, dtype=dtype)
    assert code.count(_TWICE) == 1
    interpret_triton_selection(code, (a, b, out), tmp_path / "k.py", monkeypatch)
    assert torch.equal(out, a @ b)


def test_one_code_for_one_column_and_for_several(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    @helion.kernel(backend="triton", static_shapes=False, dot_precision="tf32")
    def kernel(a: torch.Tensor, b: torch.Tensor, out: torch.Tensor) -> None:
        for i in hl.tile(a.size(1)):
            out[:, i, :] = torch.bmm(a[:, i, :], b[:, :, :])

    def tensors(columns: int) -> tuple[torch.Tensor, ...]:
        a = torch.randint(-9, 10, (16, 4, 8)).float()
        b = torch.randint(-9, 10, (16, 8, columns)).float()
        return a, b, torch.empty(16, 4, columns)

    with (
        cpu_target(),
        patch.object(_compat, "_batched_dot_by_a_column_broken", lambda device: True),
        patch.object(_compat, "_min_dot_size", lambda *_: (1, 1, 1)),
    ):
        config = helion.Config(block_sizes=[4], num_warps=4)
        code = cpu_bind(kernel, tensors(4)).to_triton_code(config)
    assert ".shape[2] == 1 and " in code
    for columns in (4, 1):
        a, b, out = tensors(columns)
        interpret_triton_selection(code, (a, b, out), tmp_path / "k.py", monkeypatch)
        assert torch.equal(out, a @ b)


def test_only_what_triton_gets_wrong_has_the_column_twice() -> None:
    assert _TWICE in _code(batch=8)[0]
    # One matrix in each warp, or fewer.
    assert _TWICE not in _code(batch=4)[0]
    assert _TWICE not in _code(batch=8, warps=8)[0]
    # A single matrix has no batch dimension in the code.
    assert _TWICE not in _code(batch=1, warps=1)[0]
    assert _TWICE not in _code(batch=8, columns=2)[0]
    # Not on the tensor cores.
    assert _TWICE not in _code(batch=8, dot_precision="highest")[0]
    assert _TWICE in _code(batch=8, dot_precision="highest", dtype=torch.float64)[0]
    assert _TWICE not in _code(batch=8, broken=False)[0]


@pytest.mark.parametrize(
    ("triton", "device", "hip", "broken"),
    [
        ("3.8.0", "cuda", False, True),
        ("3.9.1", "cuda", False, True),
        ("3.10.0", "cuda", False, False),
        ("3.9.0", "cuda", True, False),
        ("3.9.0", "xpu", False, False),
    ],
)
def test_the_versions_and_devices_with_the_bug(
    triton: str, device: str, hip: bool, broken: bool
) -> None:
    with (
        patch.object(_compat, "get_triton_version", lambda: version.parse(triton)),
        patch.object(_compat, "_is_hip", lambda: hip),
    ):
        found = _compat.batched_dot_by_a_column_broken(torch.device(device))
    assert found == broken
