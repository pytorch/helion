"""Rows stored through an index on the device equal eager indexing."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch

import helion
from helion._testing import DEVICE
from helion._testing.cute_scattered_rows import COPIES
from helion._testing.cute_scattered_rows import JAMMED_ROWS
from helion._testing.cute_scattered_rows import copy_masks
from helion._testing.cute_scattered_rows import scale_placed_rows
from helion._testing.cute_scattered_rows import scale_rows
from helion._testing.cute_scattered_rows import write_copies
from helion._testing.cute_scattered_rows import write_joined_rows
from helion._testing.cute_scattered_rows import write_kept_rows
from helion._testing.cute_scattered_rows import write_placed_rows
from helion._testing.cute_scattered_rows import write_rows
from helion._testing.cute_scattered_rows import written

if TYPE_CHECKING:
    from collections.abc import Callable

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires a CUDA device"
)

ROWS = 48
# Rows around the output, which an index out of its range points into.
MARGIN = 8


def _run(
    kernel: Callable[..., torch.Tensor],
    args: tuple[object, ...],
    **fields: object,
) -> torch.Tensor:
    bound = kernel.bind(args)
    config = dict(bound.config_spec.default_config().config) | fields
    return bound.compile_config(helion.Config.from_dict(config))(*args)


def _index() -> torch.Tensor:
    """Rows in random order, some skipped, some past the end of the output."""
    index = torch.randperm(4 * ROWS, device=DEVICE)[:ROWS]
    index[::7] = -1
    index[5] = 4 * ROWS
    return index


@pytest.mark.parametrize(
    ("dtype", "width", "source", "stride", "offset"),
    [
        (torch.bfloat16, 512, 512, 512, 0),
        (torch.float32, 512, 512, 520, 0),
        # Rows that start off a packet's boundary, all of them or most.
        (torch.bfloat16, 512, 512, 520, 1),
        (torch.bfloat16, 512, 512, 515, 0),
        (torch.float32, 512, 512, 515, 0),
        # A last chunk with fewer elements than a packet, behind packet loads or
        # element loads.
        (torch.bfloat16, 509, 512, 512, 0),
        (torch.float32, 510, 512, 512, 0),
        (torch.float32, 509, 509, 512, 0),
    ],
)
def test_long_rows(
    dtype: torch.dtype, width: int, source: int, stride: int, offset: int
) -> None:
    torch.manual_seed(1)
    x = torch.randn(ROWS, source, device=DEVICE).to(dtype)[:, :width]
    buffer = torch.randn(4 * ROWS + 2 * MARGIN, stride, device=DEVICE).to(dtype)
    out, index = buffer[MARGIN:-MARGIN, offset:], _index()
    want = buffer.clone()
    want[MARGIN:-MARGIN, offset:] = written((x,), out, index)
    got = _run(
        write_rows,
        (x, out, index),
        block_sizes=[4],
        num_threads=[4, 16],
        reduction_loops=[128],
        cute_vector_widths=[16 // dtype.itemsize, 1],
    )
    assert got.data_ptr() == out.data_ptr()
    # The rows and columns that no index names keep their values.
    assert torch.equal(buffer, want)


@pytest.mark.parametrize("narrow", [64, 60])
@pytest.mark.parametrize("hint", ["", "first"])
def test_rows_of_two_parts(narrow: int, hint: str) -> None:
    torch.manual_seed(2)
    x = torch.randn(ROWS, 512, device=DEVICE).to(torch.bfloat16)
    y = torch.randn(ROWS, narrow, device=DEVICE).to(torch.bfloat16)
    out = torch.zeros(4 * ROWS, 512 + narrow, dtype=torch.bfloat16, device=DEVICE)
    index = _index()
    want = written((x, y), out, index)
    got = _run(
        write_joined_rows,
        (x, y, out, index),
        block_sizes=[4],
        num_threads=[4, 16, 2],
        reduction_loops=[256],
        cute_vector_widths=[8, 8, 1],
        load_eviction_policies=["", hint, hint],
    )
    assert torch.equal(got, want)


def test_rows_that_a_tensor_keeps() -> None:
    torch.manual_seed(5)
    x = torch.randn(ROWS, 500, device=DEVICE)
    out = torch.randn(4 * ROWS, 500, device=DEVICE)
    index = torch.randperm(4 * ROWS, device=DEVICE)[:ROWS]
    keep = torch.arange(ROWS, device=DEVICE) % 3 > 0
    want = written((x,), out, torch.where(keep, index, -1))
    got = _run(
        write_kept_rows,
        (x, out, index, keep),
        block_sizes=[4],
        num_threads=[4, 16],
        reduction_loops=[512],
        cute_vector_widths=[16, 1],
    )
    assert torch.equal(got, want)


@pytest.mark.parametrize(
    ("computed", "jammed"), [(False, False), (True, False), (True, True)]
)
def test_copies_that_keep_rows_of_their_own(computed: bool, jammed: bool) -> None:
    torch.manual_seed(6)
    x = torch.randn(ROWS, 500 if jammed else 512, device=DEVICE)
    out = torch.randn(COPIES, 4 * ROWS, x.size(1), device=DEVICE)
    index = torch.randperm(4 * ROWS, device=DEVICE)[:ROWS]
    # Every other row is one that nearly all of the copies keep.
    keep = torch.rand(COPIES + 1, ROWS, device=DEVICE) < 0.5
    keep[:COPIES, ::2], keep[COPIES, ::2] = True, False
    keep[0, ::4] = False
    want = out.clone()
    for copy, mask in enumerate(copy_masks(keep, slice(None), computed)):
        want[copy, index[mask]] = x[mask]
    layout: dict[str, object] = {
        "block_sizes": [4],
        "num_threads": [4, 16],
        "reduction_loops": [256],
        "cute_vector_widths": [4, 1],
    }
    got = _run(
        write_copies,
        (x, out, index, keep, computed),
        **(JAMMED_ROWS if jammed else layout),
        cute_masked_packets=False,
    )
    assert torch.equal(got, want)


def test_jammed_rows() -> None:
    torch.manual_seed(4)
    x, scale = torch.randn(60, 500, device=DEVICE), torch.randn(60, device=DEVICE)
    assert torch.equal(_run(scale_rows, (x, scale), **JAMMED_ROWS), x * scale[:, None])


@pytest.mark.parametrize("offset", [0, 1])
def test_jammed_rows_that_the_wrapper_places(offset: int) -> None:
    torch.manual_seed(4)
    x = torch.randn(60, 500, device=DEVICE)
    scale = torch.randn(60 + offset, device=DEVICE)[offset:]
    got = _run(scale_placed_rows, (x, scale), **JAMMED_ROWS)
    assert got.data_ptr() % 16 == 4 * offset
    assert torch.equal(got, x * scale[:, None])


@pytest.mark.parametrize(
    ("offset", "width", "layout"),
    [
        (0, 512, {"num_threads": [4, 16], "reduction_loops": [128]}),
        (1, 512, {"num_threads": [4, 16], "reduction_loops": [128]}),
        # One vector per thread.
        (1, 128, {"num_threads": [4, 32], "reduction_loops": [None]}),
        # A tail: a bound for each of the sixteen elements of a vector.
        *(
            (
                offset,
                500,
                {
                    "num_threads": [4, 16],
                    "reduction_loops": [512],
                    "cute_vector_widths": [16, 1],
                },
            )
            for offset in (0, 1)
        ),
    ],
)
def test_rows_that_the_wrapper_places(
    offset: int, width: int, layout: dict[str, object]
) -> None:
    """The output starts ``offset`` elements into an allocation, which the code was
    compiled without knowing."""
    torch.manual_seed(3)
    x = torch.randn(ROWS, width, device=DEVICE)
    storage = torch.randn(4 * ROWS * width + width, device=DEVICE)
    index = torch.randperm(4 * ROWS, device=DEVICE)[: ROWS + 1 - offset]
    index = index.repeat(2)[offset:][:ROWS]
    assert index.storage_offset() == offset
    want = storage[offset:][: 4 * ROWS * width].reshape(-1, width).clone()
    want[index] = x
    got = _run(
        write_placed_rows,
        (x, storage, index, True),
        **{"block_sizes": [4], "cute_vector_widths": [4, 1], **layout},
    )
    assert got.data_ptr() % 16 == 4 * offset
    assert torch.equal(got, want)
