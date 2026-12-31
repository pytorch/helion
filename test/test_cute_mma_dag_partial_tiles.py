"""CPU render pins of the register-MMA DAG on a W4A8-style int8 program (modelled RTX 5090).

The nibble linear of ``helion._testing.cute_int8_kernels`` (int8 activations against 4-bit weights unpacked in
registers, a per-block scale epilogue) renders under one config and the whole module source is journaled in
``test_cute_mma_dag_partial_tiles.expected_cute``:

* whole tiles (N = 384 under 128-wide N tiles): the render that admitting partial tiles elsewhere must leave
  alone;
* a partial last N tile (N = 320 under 128-wide N tiles): the bound checks of the last tile's columns.

An operand that is cast ahead of its transpose is zero past the end of a partial tile in any dtype.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch

import helion
from helion._testing import DEVICE
from helion._testing import TestCase
from helion._testing import skipIfRefEagerMark
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import forbid_cuda_work
from helion._testing.cute_dense_tcgen05 import gb300_target
from helion._testing.cute_int8_kernels import nibble_linear
from helion._testing.cute_offline import compile_offline
from helion._testing.cute_sass import hinted_packets_render  # noqa: F401
from helion._testing.cute_sm120 import sm120_render_target
import helion.language as hl

if TYPE_CHECKING:
    from pathlib import Path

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


@pytest.mark.usefixtures("hinted_packets_render")
def test_a_lane_config_hinting_the_codes_keeps_the_weights_on_packets() -> None:
    # The weight bytes are rewritten to int8 in registers
    # (``register_convert``): a tensor map fetches their tile under
    # ``cute_mma_dag_loads='tma'``, so their slot is a TMA slot like the
    # codes' two.  A ``lane`` config that hints the codes' slots alone is no
    # ``tma`` config: every tile keeps its packets.  Hinting all three is
    # the ``tma`` config's kernel, and normalizes to it.
    config = {**CONFIG, "cute_mma_dag": "warp", "cute_mma_dag_stages": 2}
    with sm120_render_target():
        bound = _bind(384)
        spec = bound.config_spec
        facts = spec.cute_mma_dag_facts
        assert facts is not None
        assert facts.tma_slots == facts.staged_slots == (0, 1, 2)
        with bound.env:
            codes_only = spec.normalized_config(
                helion.Config(
                    **config,
                    cute_mma_dag_loads="lane",
                    load_eviction_policies=["", "l2_last", "l2_last", ""],
                )
            )
            every = spec.normalized_config(
                helion.Config(
                    **config,
                    cute_mma_dag_loads="lane",
                    load_eviction_policies=["l2_last"] * 3 + [""],
                )
            )
        assert codes_only.config["cute_mma_dag_loads"] == "lane"
        assert "cp_async_bulk_tensor" not in bound.to_code(codes_only)
        assert every.config["cute_mma_dag_loads"] == "tma"
        assert "cp_async_bulk_tensor" not in bound.to_code(every)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _shifted_weight_mm(
    x: torch.Tensor, w: torch.Tensor, dtype: hl.constexpr
) -> torch.Tensor:
    """x @ (w - 3).to(x.dtype).T, with w - 3 computed in ``dtype``."""
    m, k = x.size()
    n = w.size(0)
    out = torch.empty([m, n], dtype=torch.float32, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            weight = (w[tile_n, tile_k].to(dtype) - 3).to(x.dtype).T
            acc = torch.addmm(acc, x[tile_m, tile_k], weight)
        out[tile_m, tile_n] = acc
    return out


@pytest.mark.parametrize(
    ("dtype", "product", "n", "k"),
    # The value ahead of the cast has any dtype, and is zero past the end of K or of N.
    [
        (torch.int8, torch.bfloat16, 128, 1000),
        (torch.float32, torch.bfloat16, 100, 1000),
        (torch.int64, torch.float16, 100, 256),
    ],
)
def test_a_cast_below_a_transpose_masks_what_it_reads(
    dtype: torch.dtype, product: torch.dtype, n: int, k: int, tmp_path: Path
) -> None:
    # Two values are rounded to 16 bits at once, when they are packed. So the elements
    # past the end of K or N are masked before that, in the dtype of w - 3, and the zero
    # had the one of x:
    #     md_v_1 = md_v if md_a0 + 2 * md_pc < 1000 else cutlass.BFloat16(...)
    # The DSL refuses two types.
    x = torch.empty((64, k), dtype=product)
    args = x, torch.empty((n, k), dtype=torch.int8), dtype
    with gb300_target(), forbid_cuda_work():
        bound = _shifted_weight_mm._bind_isolated(args)
        config = bound.config_spec.default_config()
        assert config.config["cute_mma_dag"] == "warp"
        code = bound.to_code(config)
    end = n if n % 128 else k
    assert f"< {end} else cutlass.Float32(0.0)" in code
    assert "Float16(cutlass.Float32(0.0))" not in code
    compile_offline(bound, args, code, tmp_path)


@pytest.mark.cuda
@pytest.mark.parametrize("dtype", [torch.int8, torch.float32])
def test_nothing_past_the_end_reaches_the_product(dtype: torch.dtype) -> None:
    # w - 3 is -3 for the zeros past the end of w.
    x = torch.randint(-3, 4, (64, 1000), device=DEVICE).bfloat16()
    w = torch.randint(-3, 4, (100, 1000), device=DEVICE, dtype=torch.int8)
    bound = _shifted_weight_mm.bind((x, w, dtype))
    config = bound.config_spec.default_config()
    assert config.config["cute_mma_dag"] == "warp"
    out = bound.compile_config(config)(x, w, dtype)
    assert torch.equal(out, x.float() @ (w.float() - 3).T)
