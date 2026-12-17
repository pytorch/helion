"""CPU render pins of the register-MMA DAG on a W4A8-style int8 program (modelled RTX 5090).

The nibble linear of ``helion._testing.cute_int8_kernels`` (int8 activations against 4-bit weights unpacked in
registers, a per-block scale epilogue) renders under one config and the whole module source is journaled in
``test_cute_mma_dag_partial_tiles.expected_cute``:

* whole tiles (N = 384 under 128-wide N tiles): the render that admitting partial tiles elsewhere must leave
  alone;
* a partial last N tile (N = 320 under 128-wide N tiles): the bound checks of the last tile's columns.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch

import helion
from helion._testing import TestCase
from helion._testing import skipIfRefEagerMark
from helion._testing import skipUnlessBackends
from helion._testing.cute_int8_kernels import nibble_linear
from helion._testing.cute_sm120 import sm120_render_target

if TYPE_CHECKING:
    from helion.runtime.kernel import BoundKernel

pytestmark = [
    pytest.mark.cpu_only,
    skipUnlessBackends(["cute"]),
    skipIfRefEagerMark("codegen pins need the compiled path"),
]

pytest.importorskip("cutlass")

CONFIG = {"block_sizes": [64, 128], "cute_mma_dag_warps": 4, "cute_mma_dag_stages": 1}


def _bind(n: int) -> BoundKernel:
    codes = torch.empty((256, 1024), dtype=torch.int8)
    qdata = torch.empty((n, 512), dtype=torch.uint8)
    scale = torch.empty((n, 4), dtype=torch.float16)
    kernel = helion.kernel(
        nibble_linear,
        backend="cute",
        static_shapes=True,
        autotune_effort="none",
        ignore_warnings=[helion.exc.FastMathUnused],
    )
    return kernel._bind_isolated((codes, qdata, scale))


def _render(n: int, config: dict[str, object]) -> str:
    with sm120_render_target():
        bound = _bind(n)
        with bound.env:
            normalized = bound.config_spec.normalized_config(
                helion.Config(**{"cute_mma_dag": "warp", **config})
            )
        return bound.to_code(normalized)


class TestMmaDagPartialTileRenders(TestCase):
    def test_whole_tiles_render_unchanged(self) -> None:
        self.assertExpectedJournal(_render(384, CONFIG))

    def test_partial_last_n_tile(self) -> None:
        # 320 columns under 128-wide N tiles: the third CTA column's tile
        # ends 64 columns past the extent.  Its weight rows past the extent
        # load as zeros, its scale loads and output stores are guarded.
        code = _render(320, CONFIG)
        self.assertIn("< 320", code)
        self.assertExpectedJournal(code)
