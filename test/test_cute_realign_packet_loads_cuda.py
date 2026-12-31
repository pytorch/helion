"""GPU test: ``cute_realign_packet_loads`` loads what the scalar code loads
(``test_cute_realign_packet_loads.py`` pins the generated code on CPU).  A
row loop over inputs whose rows start at every 16-byte phase (odd row
lengths) or at every other one (even), bf16 and fp32, with one and two
packets per lane and the eight-byte packet, a tensor that ends off a packet
boundary (the guarded last fragment), and concatenations whose loads are
unswitched on one bound and on two; the elements beside each stored row are
left alone."""

from __future__ import annotations

import pytest
import torch

import helion
from helion._testing import DEVICE
from helion._testing.realigned_load_kernels import concat3
from helion._testing.realigned_load_kernels import padded_planes
from helion._testing.realigned_load_kernels import relu_concat
from helion._testing.stored_row_kernels import doubled_rows_into

KEY = "cute_realign_packet_loads"


def _bits(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.view(torch.int16 if tensor.dtype is torch.bfloat16 else torch.int32)


@pytest.mark.parametrize(
    ("dtype", "columns", "width"),
    [
        (torch.bfloat16, 1021, 8),
        (torch.bfloat16, 1018, 16),
        (torch.bfloat16, 37, 4),
        (torch.float32, 1021, 4),
        (torch.float32, 1018, 8),
        (torch.float32, 37, 2),
    ],
)
def test_realigned_rows_match_eager(
    dtype: torch.dtype, columns: int, width: int
) -> None:
    """Every row phase loads the elements the scalar code loads, a NaN and
    the infinities included, bit for bit; so does the code without the
    knob.  19 rows of 37 elements end off a packet boundary."""
    generator = torch.Generator().manual_seed(columns)
    x = torch.randn(19, columns, generator=generator).mul_(4)
    x[2] = float("-inf")
    x[3, 5] = float("nan")
    x = x.to(device=DEVICE, dtype=dtype)
    config = {
        "block_sizes": [4, 32 * width],
        "num_threads": [0, 32],
        "cute_vector_widths": [1, width],
    }
    for realign in (True, False):
        storage = torch.full([19, 1024], 7.0, dtype=dtype, device=DEVICE)
        out = storage[:, :columns]
        kernel = helion.kernel(
            doubled_rows_into.fn,
            backend="cute",
            static_shapes=True,
            config=helion.Config(**config, **{KEY: realign}),
        )
        kernel(x, out)
        assert torch.equal(_bits(out), _bits(x * 2.0))
        assert bool((storage[:, columns:] == 7.0).all())


@pytest.mark.parametrize(
    ("dtype", "plane", "width"),
    [
        (torch.bfloat16, 3025, 8),
        (torch.bfloat16, 101, 16),
        (torch.float32, 729, 4),
    ],
)
def test_unswitched_concatenations_match_eager(
    dtype: torch.dtype, plane: int, width: int
) -> None:
    """Each branch of a concatenation loads its own input in realigned
    packets: two inputs under a ReLU (a NaN stays one, whatever its
    payload), and three whose middle mask is a conjunction."""
    generator = torch.Generator().manual_seed(plane)
    xs = [
        torch.randn(2, channels, plane, generator=generator).to(
            device=DEVICE, dtype=dtype
        )
        for channels in (3, 2, 4)
    ]
    xs[0][0, 0, 3] = float("nan")
    xs[1][0, 0, 1] = float("-inf")
    config = {
        "block_sizes": [1, 4, 16 * width],
        "num_threads": [1, 0, 16],
        "cute_vector_widths": [1, 1, width],
    }
    for realign in (True, False):
        settings = helion.Config(**config, **{KEY: realign})
        storage, out = padded_planes(2, 5, plane, dtype, DEVICE)
        kernel = helion.kernel(
            relu_concat.fn, backend="cute", static_shapes=True, config=settings
        )
        kernel(xs[0], xs[1], out)
        expected = torch.relu(torch.cat(xs[:2], 1))
        assert torch.equal(out.isnan(), expected.isnan())
        assert torch.equal(out.nan_to_num(nan=1.0), expected.nan_to_num(nan=1.0))
        assert bool((storage[:, :, plane:] == 7.0).all())

        storage, out = padded_planes(2, 9, plane, dtype, DEVICE)
        kernel = helion.kernel(
            concat3.fn, backend="cute", static_shapes=True, config=settings
        )
        kernel(*xs, out)
        assert torch.equal(_bits(out), _bits(torch.cat(xs, 1)))
        assert bool((storage[:, :, plane:] == 7.0).all())
