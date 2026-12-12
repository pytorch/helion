"""A flattened tile's explicit block size is a value the kernel can name."""

from __future__ import annotations

import pytest
import torch

import helion
from helion import exc
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import cpu_target
import helion.language as hl

pytestmark = pytest.mark.cpu_only


@helion.kernel(backend="cute", static_shapes=False, autotune_effort="none")
def _offset_added_to_the_block_size(
    x: torch.Tensor, y: torch.Tensor, z: torch.Tensor
) -> torch.Tensor:
    out = torch.zeros_like(y)
    bs = hl.register_block_size(y.size(0))
    for tile in hl.tile(y.size(0), block_size=bs):
        out[tile] = y[tile] + z[int(tile.block_size + x.storage_offset()) % 16]
    return out


@helion.kernel(backend="cute", static_shapes=False, autotune_effort="none")
def _offset_alone(x: torch.Tensor, y: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    out = torch.zeros_like(y)
    bs = hl.register_block_size(y.size(0))
    for tile in hl.tile(y.size(0), block_size=bs):
        out[tile] = y[tile] + z[int(x.storage_offset()) % 16]
    return out


def _arguments(offset: int, length: int) -> tuple[torch.Tensor, ...]:
    """``x`` at ``offset`` in its storage, ``y`` of ``length`` elements."""
    base = torch.arange(160, dtype=torch.float64)
    x = base[offset : offset + 8].reshape(2, 4)
    y = torch.arange(length, dtype=torch.float64) * 0.25
    z = torch.arange(32, dtype=torch.float64) + 1
    return x, y, z


def _render(
    kernel: object,
    offset: int,
    length: int,
    block_size: int,
    num_threads: int | None = None,
) -> str:
    with cpu_target():
        bound = cpu_bind(kernel, _arguments(offset, length))  # type: ignore[arg-type]
        config = dict(bound.config_spec.default_config())
        config["block_sizes"] = [block_size]
        if num_threads is not None:
            config["num_threads"] = [num_threads]
        return bound.to_code(helion.Config(**config))


@pytest.mark.parametrize("block_size", [2, 8])
@pytest.mark.parametrize(("offset", "length"), [(2, 16), (8, 16), (8, 24)])
def test_block_size_tied_to_a_storage_offset_is_refused(block_size, offset, length):
    # ``int()`` takes the sum at its hint and leaves ``18 - s`` for the block
    # size, ``s`` the storage offset's symbol, which no argument of the device
    # function carries.  The kernel would index ``z`` with the hint's number
    # (2, where a block size of 2 at offset 2 reads ``z[4]``) at every call.
    with pytest.raises(
        exc.BackendUnsupported,
        match="block size that stands for an expression of a value the kernel "
        "cannot name",
    ):
        _render(_offset_added_to_the_block_size, offset, length, block_size)


@pytest.mark.parametrize(
    ("length", "block_size", "num_threads", "lanes"),
    [(16, 8, 2, 4), (4096, 2048, None, 2)],
)
def test_lane_loop_keeps_rendering_that_block_size(
    length, block_size, num_threads, lanes
):
    # Threads that walk the block in a lane loop (fewer threads than the
    # block has elements) never printed the block size's expression: the
    # refusal is the element loop's, and these configs render as they did.
    source = _render(
        _offset_added_to_the_block_size, 2, length, block_size, num_threads
    )
    assert f"_BLOCK_SIZE_0 = {block_size}" in source
    assert f"for lane_0 in range({lanes}):" in source


def test_block_size_beside_a_storage_offset_renders():
    # The storage offset alone leaves the block size its own symbol.
    source = _render(_offset_alone, 2, 16, 2)
    assert "_BLOCK_SIZE_0 = 2" in source
