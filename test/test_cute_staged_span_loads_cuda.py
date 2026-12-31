"""GPU tests: a window kernel's taps read from the shared-memory image of the
span its CTA reads (``cute_staged_load``, ``staged_span_loads``) return what
eager returns: planes that start anywhere on the packet grid, padded planes,
a tensor that ends inside the last packet, a span that starts inside the
first one, several planes a CTA, a plane in two tiles, fp32, guarded lanes
and hinted loads."""

from __future__ import annotations

import pytest
import torch

import helion
from helion._testing import DEVICE
import helion.language as hl


def _max_pool(
    x: torch.Tensor,
    out: torch.Tensor,
    size: hl.constexpr,
    stride: hl.constexpr,
    start: hl.constexpr,
) -> None:
    for tile_p, tile_h, tile_w in hl.tile(out.size()):
        row = (tile_h.index * stride + start)[:, None]
        col = (tile_w.index * stride + start)[None, :]
        best = x[tile_p, row, col].to(torch.float32)
        for offset in hl.static_range(1, size * size):
            value = x[tile_p, row + offset // size, col + offset % size]
            best = torch.maximum(best, value.to(torch.float32))
        out[tile_p, tile_h, tile_w] = best.to(out.dtype)


def _planes(
    planes: int, side: int, dtype: torch.dtype, plane_stride: int
) -> torch.Tensor:
    """``[planes, side, side]`` over a storage that ends with the last plane's
    last element, the planes ``plane_stride`` elements apart."""
    storage = torch.randn(
        (planes - 1) * plane_stride + side * side, device=DEVICE, dtype=dtype
    )
    return storage.as_strided((planes, side, side), (plane_stride, side, 1))


# One case per property of the fill; each compiles one kernel.
_CASES = {
    # Contiguous 55x55 planes: every plane at another phase of the packet
    # grid, and the tensor ends inside the last plane's last packet.
    "phases": {"planes": 5, "side": 55},
    # The same under guarded lanes: the taps sit in a branch on the masks.
    "guarded": {"planes": 5, "side": 55, "cute_guarded_lanes": True},
    # Two planes a CTA on two threads along the planes; the last CTA holds one.
    "two_planes": {"planes": 5, "side": 55, "tiles": 2},
    # Planes padded to 3072 elements (aligned): one phase, the last packet of
    # the last plane past the tensor's end.
    "padded": {"planes": 3, "side": 55, "plane_stride": 3072},
    # The windows start one row and one column in: the first CTA's span
    # starts inside its first packet.
    "cropped": {"planes": 4, "side": 53, "start": 1},
    # Two tiles of 16 rows over the 27 rows of a plane: the second one's
    # masks differ, and it reads a part of the first one's span.
    "split_rows": {"planes": 3, "side": 55, "row_block": 16},
    # fp32 (four elements a packet), a 3x3 window of stride 1.
    "fp32": {"planes": 3, "side": 30, "dtype": torch.float32, "stride": 1},
    # The fill takes the hint the taps name.
    "hinted": {"planes": 4, "side": 27, "policy": "l2_last"},
    # A 2x2 window of stride 2 reads each element once: no image.
    "disjoint": {"planes": 4, "side": 54, "size": 2, "staged": False},
}


@pytest.mark.parametrize("case", sorted(_CASES))
def test_staged_window_taps_match_eager(case: str) -> None:
    spec = {
        "dtype": torch.bfloat16,
        "size": 3,
        "stride": 2,
        "start": 0,
        "tiles": 1,
        "staged": True,
        **_CASES[case],
    }
    planes, side, dtype = spec["planes"], spec["side"], spec["dtype"]
    size, stride, start = spec["size"], spec["stride"], spec["start"]
    x = _planes(planes, side, dtype, spec.get("plane_stride", side * side))
    extent = (side - start - size) // stride + 1
    out = torch.full((planes, extent, extent), 12345.0, device=DEVICE, dtype=dtype)
    block = 1 << (extent - 1).bit_length()
    config: dict[str, object] = {
        "block_sizes": [spec["tiles"], spec.get("row_block", block), block],
        "num_threads": [spec["tiles"], 4, min(block, 32)],
        "cute_lane_layouts": ["strided", "strided", "strided"],
        "flatten_loops": [False],
        "cute_staged_load": True,
    }
    if "cute_guarded_lanes" in spec:
        config["cute_guarded_lanes"] = spec["cute_guarded_lanes"]
    if "policy" in spec:
        config["load_eviction_policies"] = [spec["policy"]] * (size * size)
    kernel = helion.kernel(
        _max_pool,
        backend="cute",
        static_shapes=True,
        config=helion.Config.from_dict(config),
    )
    args = (x, out, size, stride, start)
    bound = kernel.bind(args)
    code = bound.to_code(bound.config_spec.normalized_config(kernel.configs[0]))
    assert ("_cta_span = cute.arch.alloc_smem(" in code) == spec["staged"]
    kernel(*args)
    expected = torch.nn.functional.max_pool2d(
        x[:, start:, start:].to(torch.float32), size, stride
    )[:, :extent, :extent]
    torch.testing.assert_close(out, expected.to(dtype), rtol=0, atol=0)
