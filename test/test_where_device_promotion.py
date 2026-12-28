"""Mixed dtype selections must convert operands before choosing a value.

Use a wider store so a conversion at the store cannot hide a wrong
selection. Disable debug dtype assertions, which cast after each node.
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
    *,
    index_dtype: torch.dtype | None = None,
) -> None:
    """Run the generated Triton code on CPU, writing into the output arguments."""
    with mock_cuda_unavailable():
        kernel = helion.kernel(
            fn,
            autotune_effort="none",
            static_shapes=True,
            debug_dtype_asserts=False,
            index_dtype=index_dtype,
        )
        bound = kernel.bind(args)
        code = bound.to_code(bound.config_spec.default_config())
    interpret_triton_selection(code, args, tmp_path / "where.py", monkeypatch)


_Y = [4, 100, 9]


def test_signed_and_unsigned_bytes_select_in_int16(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    a = torch.tensor([5, -3, 100], dtype=torch.int8)
    b = torch.tensor([0, 200, 2], dtype=torch.uint8)
    y = torch.tensor(_Y, dtype=torch.int32)
    out = torch.zeros(3, dtype=torch.int64)
    _run(_tiles, (a, b, y, out), tmp_path, monkeypatch)
    assert out.tolist() == torch.where(y > 50, a, b).tolist() == [0, -3, 2]


def test_an_int64_element_beside_an_int8_tile_wraps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    a = torch.tensor([5, -3, 100], dtype=torch.int8)
    b = torch.tensor([300, 0, 0])
    y = torch.tensor(_Y, dtype=torch.int32)
    out = torch.zeros(3, dtype=torch.int64)
    _run(_element, (a, b, y, out), tmp_path, monkeypatch)
    assert out.tolist() == torch.where(y > 50, b[0], a).tolist() == [5, 44, 100]


def test_a_float32_element_beside_a_float16_tile_rounds(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    a = torch.tensor([5.5, -3.25, 100.0], dtype=torch.float16)
    b = torch.tensor([0.3, 0.0, 0.0])
    y = torch.tensor(_Y, dtype=torch.int32)
    out = torch.zeros(3, dtype=torch.float64)
    _run(_element, (a, b, y, out), tmp_path, monkeypatch)
    want = torch.zeros(3, dtype=torch.float64)
    want[:] = torch.where(y > 50, b[0], a)
    assert out.tolist() == want.tolist() == [5.5, 0.300048828125, 100.0]


# The outer selection must promote the computed byte as well. Correcting
# only the inner selection would turn -3 into 253 in the outer one.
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


def test_nested_selections_and_padded_sum(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def nested(
        a: torch.Tensor,
        b: torch.Tensor,
        u: torch.Tensor,
        y: torch.Tensor,
        out: torch.Tensor,
    ) -> torch.Tensor:
        for t in hl.tile(y.size(0), block_size=4):
            inner = torch.where(y[t] > 50, b[0], a[t])
            value = torch.where(y[t] > 0, inner, u[t])
            out[t] = value
            out[3] = value.sum()
        return out

    a = torch.tensor([-3, -5, -7], dtype=torch.int8)
    b = torch.tensor([300])
    u = torch.tensor([201, 202, 203], dtype=torch.uint8)
    y = torch.tensor([4, 100, 0], dtype=torch.int32)
    out = torch.zeros(4, dtype=torch.int64)
    _run(nested, (a, b, u, y, out), tmp_path, monkeypatch)
    inner = torch.where(y > 50, b[0], a)
    value = torch.where(y > 0, inner, u)
    assert out.tolist() == [*value.tolist(), value.sum().item()] == [-3, 44, 203, 244]


def test_byte_wraps_before_promotion(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def wrap(
        a: torch.Tensor, b: torch.Tensor, y: torch.Tensor, out: torch.Tensor
    ) -> torch.Tensor:
        for t in hl.tile(out.size(0)):
            out[t] = torch.where(y[t] > 50, a[t] + 1, b[t] - 1)
        return out

    a = torch.tensor([-3, 127, -7], dtype=torch.int8)
    b = torch.tensor([0, 200, 2], dtype=torch.uint8)
    y = torch.tensor(_Y, dtype=torch.int32)
    out = torch.zeros(3, dtype=torch.int64)
    _run(wrap, (a, b, y, out), tmp_path, monkeypatch)
    assert out.tolist() == torch.where(y > 50, a + 1, b - 1).tolist() == [255, -128, 1]


@pytest.mark.parametrize(
    ("value", "scalar_dtype", "output_dtype"),
    [
        (2**-133, torch.float32, torch.float32),
        (2**-133, torch.float32, torch.bfloat16),
        (2 - 2**-8 - 2**-30, torch.float64, torch.int32),
    ],
)
def test_selected_element_rounds_to_bfloat16(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    value: float,
    scalar_dtype: torch.dtype,
    output_dtype: torch.dtype,
) -> None:
    a = torch.tensor([5.5, -3.25, 100.0], dtype=torch.bfloat16)
    b = torch.tensor([value], dtype=scalar_dtype)
    y = torch.tensor(_Y, dtype=torch.int32)
    out = torch.zeros(3, dtype=output_dtype)
    _run(_element, (a, b, y, out), tmp_path, monkeypatch)
    # PyTorch 2.13 and 2.14 round fp64 through fp32 here. The exact
    # value is below the midpoint and rounds to 1.9921875 in bf16.
    selected = 1.9921875 if scalar_dtype is torch.float64 else value
    want = torch.tensor([5.5, selected, 100.0], dtype=torch.bfloat16).to(output_dtype)
    assert torch.equal(out.view(torch.uint8), want.view(torch.uint8))


def test_bfloat16_and_half_tiles_select_in_float32(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def select(
        a: torch.Tensor,
        b: torch.Tensor,
        h: torch.Tensor,
        y: torch.Tensor,
        out: torch.Tensor,
    ) -> torch.Tensor:
        for t in hl.tile(y.size(0)):
            inner = torch.where(y[t] > 50, b[0], a[t])
            out[t] = torch.where(y[t] > 0, inner, h[t])
        return out

    a = torch.tensor([65536, 1, 2], dtype=torch.bfloat16)
    b = torch.tensor([0.3])
    h = torch.ones(3, dtype=torch.float16)
    y = torch.tensor([1, 100, -1], dtype=torch.int32)
    out = torch.zeros(3, dtype=torch.float32)
    _run(select, (a, b, h, y, out), tmp_path, monkeypatch)
    inner = torch.where(y > 50, b[0], a)
    assert torch.equal(out, torch.where(y > 0, inner, h))


def test_coordinate_view_is_wider_than_its_index_dtype(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def select(a: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
        for t in hl.tile(32768, 32772, block_size=4):
            j = (t.index & 3).int()
            i = hl.load(t.index, [slice(None)])
            out[j] = torch.where(a[j] < 0, i, a[j])
        return out

    a = -torch.ones(4, dtype=torch.int8)
    out = torch.zeros(4, dtype=torch.int64)
    _run(select, (a, out), tmp_path, monkeypatch, index_dtype=torch.uint8)
    assert out.tolist() == [32768, 32769, 32770, 32771]


def test_bfloat16_selection_read_by_sums_and_bool(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def read(
        a: torch.Tensor,
        b: torch.Tensor,
        y: torch.Tensor,
        f: torch.Tensor,
        count: torch.Tensor,
        narrow: torch.Tensor,
        out: torch.Tensor,
        flags: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        for t in hl.tile(y.size(0), block_size=4):
            v = torch.where(y[t] > 50, b[0], a[t])
            count[0] = v.sum(dtype=torch.float32)
            narrow[0] = v.sum()
            out[t] = torch.where(y[t] > 0, v, f[t])
            flags[t] = v.bool()
        return count, narrow, out, flags

    tiny = 2**-133
    a = torch.zeros(3, dtype=torch.bfloat16)
    b = torch.tensor([tiny])
    y = torch.tensor(_Y, dtype=torch.int32)
    count = torch.ones(1)
    narrow = torch.ones(1, dtype=a.dtype)
    out = torch.ones(3)
    flags = torch.zeros(3, dtype=torch.bool)
    _run(
        read, (a, b, y, torch.ones(3), count, narrow, out, flags), tmp_path, monkeypatch
    )
    assert count.item() == narrow.item() == tiny
    assert out.tolist() == [0, tiny, 0]
    assert flags.tolist() == [False, True, False]
