"""GPU test: ``cute_merged_flat_packets`` loads what the scalar code loads
(``test_cute_merged_flat_packets.py`` pins the generated code and the
rewrite's identities on CPU).  Concatenations along the channels through a
flattened tile whose packets cross rows: bf16 with one and two packets a
fragment, fp32, three parts, rows and planes, a partial last tile, and a
shape whose lanes join nothing."""

from __future__ import annotations

import pytest
import torch

import helion
from helion._testing import DEVICE
from helion._testing.flat_concat_kernels import KEY
from helion._testing.flat_concat_kernels import flat_config
from helion._testing.flat_concat_kernels import flat_config4
from helion._testing.flat_concat_kernels import relu_concat_planes
from helion._testing.realigned_load_kernels import concat3
from helion._testing.realigned_load_kernels import relu_concat


def _bits(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.view(torch.int16 if tensor.dtype is torch.bfloat16 else torch.int32)


def _parts(
    shapes: list[tuple[int, ...]], dtype: torch.dtype, seed: int
) -> list[torch.Tensor]:
    generator = torch.Generator().manual_seed(seed)
    xs = [torch.randn(*shape, generator=generator).mul_(4) for shape in shapes]
    xs[0].view(-1)[3] = float("nan")
    xs[1].view(-1)[1] = float("-inf")
    xs[-1].view(-1)[-1] = float("inf")
    return [x.to(device=DEVICE, dtype=dtype) for x in xs]


def _assert_relu_cat(out: torch.Tensor, xs: list[torch.Tensor]) -> None:
    expected = torch.relu(torch.cat(xs, 1))
    assert torch.equal(out.isnan(), expected.isnan())
    assert torch.equal(_bits(out.nan_to_num(nan=1.0)), _bits(expected.nan_to_num(1.0)))


@pytest.mark.parametrize(
    ("dtype", "batch", "channels", "plane", "width"),
    [
        # 13 tiles of 256 elements for 3232: the last one is partial.
        (torch.bfloat16, 2, (8, 8), 101, 8),
        (torch.bfloat16, 2, (64, 64), 3025, 16),
        (torch.float32, 3, (4, 4), 27, 4),
        # 12 rows of 3025 elements are no multiple of the lanes: the knob
        # joins nothing and the loads stay single elements.
        (torch.bfloat16, 3, (5, 7), 3025, 8),
    ],
)
def test_merged_flat_packets_match_eager(
    dtype: torch.dtype, batch: int, channels: tuple[int, int], plane: int, width: int
) -> None:
    """Each part of a concatenation loads the elements the scalar code
    loads, a NaN and the infinities included; so does the code without the
    knob."""
    xs = _parts([(batch, c, plane) for c in channels], dtype, plane)
    for merged in (True, False):
        out = torch.full([batch, sum(channels), plane], 7.0, dtype=dtype, device=DEVICE)
        kernel = helion.kernel(
            relu_concat.fn,
            backend="cute",
            static_shapes=True,
            config=helion.Config(**flat_config(width, **{KEY: merged})),
        )
        kernel(xs[0], xs[1], out)
        _assert_relu_cat(out, xs)


def test_three_parts_match_eager() -> None:
    xs = _parts([(2, c, 101) for c in (8, 16, 8)], torch.bfloat16, 3)
    for merged in (True, False):
        out = torch.full([2, 32, 101], 7.0, dtype=torch.bfloat16, device=DEVICE)
        kernel = helion.kernel(
            concat3.fn,
            backend="cute",
            static_shapes=True,
            config=helion.Config(**flat_config(8, **{KEY: merged})),
        )
        kernel(*xs, out)
        assert torch.equal(_bits(out), _bits(torch.cat(xs, 1)))


def test_rows_and_planes_match_eager() -> None:
    xs = _parts([(2, 8, 7, 7)] * 2, torch.bfloat16, 7)
    for merged in (True, False):
        out = torch.full([2, 16, 7, 7], 7.0, dtype=torch.bfloat16, device=DEVICE)
        kernel = helion.kernel(
            relu_concat_planes.fn,
            backend="cute",
            static_shapes=True,
            config=helion.Config(**flat_config4(8, **{KEY: merged})),
        )
        kernel(xs[0], xs[1], out)
        _assert_relu_cat(out, xs)
