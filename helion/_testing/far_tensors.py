"""Tensors whose elements lie far apart, for a bind and a render on a CPU.

A bind traces the sizes and strides of its tensors, so a test can bind a
tensor whose rows lie 2**25 elements apart (8 GiB of BF16 for 128 rows)
without allocating it. No test launches one.

``apart`` gives a plain tensor that has such strides: a view over the mapping
of a sparse file, which is address space and no memory.
"""

from __future__ import annotations

from pathlib import Path
import tempfile

import torch


def apart(tensor: torch.Tensor, *strides: int) -> torch.Tensor:
    """A plain tensor with the sizes, the dtype and the elements of ``tensor``
    whose elements lie ``strides`` apart.

    The storage is the mapping of a sparse file that reaches from the first
    element to the last, and the file is removed once it is mapped. Nothing
    is allocated but the pages that the elements of ``tensor`` are copied to:
    the storage between them is address space, which no test may read or
    write."""
    assert len(strides) == tensor.ndim
    if tensor.numel() == 0:
        return torch.empty_strided(tuple(tensor.shape), strides, dtype=tensor.dtype)
    extent = 1 + sum(
        (size - 1) * stride for size, stride in zip(tensor.shape, strides, strict=True)
    )
    with tempfile.TemporaryDirectory() as directory:
        storage = torch.from_file(
            str(Path(directory) / "far"), shared=True, size=extent, dtype=tensor.dtype
        )
    view = storage.as_strided(tuple(tensor.shape), strides)
    view.copy_(tensor)
    return view
