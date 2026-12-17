from __future__ import annotations

from typing import Any
from unittest.mock import patch

import pytest
import torch

from helion import _compat
from helion._compiler.triton.backend import TileIRBackend
from helion._compiler.triton.backend import TritonBackend
from helion._testing import skipUnlessBackends
from helion.autotuner.config_spec import BlockSizeSpec
from helion.autotuner.config_spec import ConfigSpec
from helion.autotuner.config_spec import KernelMatmulFact
from helion.autotuner.config_spec import LiveTile
from helion.autotuner.config_spec import MatmulFact
from helion.runtime.config import Config

pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["triton"])]


def _make_kmf(
    *,
    live_dot_outputs: tuple[LiveTile, ...],
    live_tile_steps: tuple[tuple[LiveTile, ...], ...],
    attribution_complete: bool = True,
) -> KernelMatmulFact:
    return KernelMatmulFact(
        matmuls=(),
        knob_users=(),
        sequential_loop_trips=1,
        live_dot_outputs=live_dot_outputs,
        live_promoted_lhs=(),
        live_tile_steps=live_tile_steps,
        pipelined_regions=(),
        resident_regions=(),
        attribution_complete=attribution_complete,
    )


def _make_spec(
    *,
    capability: tuple[int, int] | None = (10, 0),
    matmul_facts: list[MatmulFact] | None = None,
    dot_out_itemsize: int | None = 4,
    live_tile_steps: tuple[tuple[LiveTile, ...], ...] | None = None,
    attribution_complete: bool = True,
    block_ids: tuple[int, ...] = (0, 1, 2),
) -> ConfigSpec:
    spec = ConfigSpec(
        backend=TritonBackend(),
        target_device_capability=capability,
        device=torch.device("cpu"),
        num_sm=148,
    )
    for bid in block_ids:
        spec.block_sizes.append(BlockSizeSpec(block_id=bid, size_hint=4096))
    spec.matmul_facts = list(matmul_facts or [])
    if live_tile_steps is not None:
        spec.kernel_matmul_fact = _make_kmf(
            live_dot_outputs=live_tile_steps[0] if live_tile_steps else (),
            live_tile_steps=live_tile_steps,
            attribution_complete=attribution_complete,
        )
    elif dot_out_itemsize is not None:
        tile = LiveTile((0, 1), (None, None), dot_out_itemsize, "dot_out")
        spec.kernel_matmul_fact = _make_kmf(
            live_dot_outputs=(tile,),
            live_tile_steps=((tile,),),
            attribution_complete=attribution_complete,
        )
    else:
        spec.kernel_matmul_fact = None
    return spec


def _fact(
    lhs_dtype: torch.dtype = torch.bfloat16,
    rhs_dtype: torch.dtype | None = None,
    m_block_id: int | None = 0,
    n_block_id: int | None = 1,
    k_block_id: int | None = 2,
    static_n: int = 4096,
) -> MatmulFact:
    return MatmulFact(
        lhs_ndim=2,
        rhs_ndim=2,
        m_block_id=m_block_id,
        n_block_id=n_block_id,
        k_block_id=k_block_id,
        static_m=4096,
        static_n=static_n,
        static_k=4096,
        lhs_dtype=lhs_dtype,
        rhs_dtype=lhs_dtype if rhs_dtype is None else rhs_dtype,
    )


def _viable(
    spec: ConfigSpec,
    *,
    backend: TritonBackend | None = None,
    is_hip: bool = False,
    **cfg_kw: Any,
) -> bool:
    target_backend = TritonBackend() if backend is None else backend
    with patch.object(_compat, "is_hip", return_value=is_hip):
        return target_backend.autotune_config_is_viable(spec, Config(**cfg_kw))


@pytest.mark.parametrize(("num_warps", "expected"), [(32, True), (64, False)])
def test_num_warps_hardware_limit(num_warps: int, expected: bool) -> None:
    spec = _make_spec(capability=(9, 0), matmul_facts=[])
    assert _viable(spec, block_sizes=[128, 128, 64], num_warps=num_warps) is expected
    assert (
        _viable(
            spec,
            backend=TileIRBackend(),
            block_sizes=[128, 128, 64],
            num_warps=num_warps,
        )
        is expected
    )


@pytest.mark.parametrize(
    ("capability", "block_sizes", "expected"),
    [
        ((10, 0), [64, 1024, 64], True),
        ((10, 0), [128, 512, 64], True),
        ((10, 0), [256, 256, 64], True),
        ((10, 0), [128, 1024, 64], False),
        ((10, 0), [256, 512, 64], False),
        ((10, 3), [128, 1024, 64], False),
        ((9, 0), [128, 1024, 64], True),
        ((12, 0), [128, 1024, 64], True),
    ],
)
def test_sm100_bf16_tmem_viability(
    capability: tuple[int, int], block_sizes: list[int], expected: bool
) -> None:
    spec = _make_spec(capability=capability, matmul_facts=[_fact()])
    assert _viable(spec, block_sizes=block_sizes, num_warps=8) is expected


def test_sub_warpgroup_and_hip_and_tiny_k_skip_tmem_screen() -> None:
    spec = _make_spec(capability=(10, 0), matmul_facts=[_fact()])
    # Below a warpgroup (<4 warps) or non-int num_warps skips the tcgen05 screen.
    assert _viable(spec, block_sizes=[128, 1024, 64], num_warps=1) is True
    assert _viable(spec, block_sizes=[256, 512, 64], num_warps=2) is True
    assert _viable(spec, block_sizes=[128, 1024, 64], num_warps=True) is True
    # Omitted or explicit None num_warps defaults to DEFAULT_NUM_WARPS (4).
    assert _viable(spec, block_sizes=[128, 1024, 64]) is False
    assert _viable(spec, block_sizes=[128, 1024, 64], num_warps=None) is False
    # Tiny K (<16) cannot lower to bf16/fp16 tcgen05.
    assert _viable(spec, block_sizes=[128, 1024, 8], num_warps=8) is True
    # AMD ROCm gfx1030 reports capability (10, 3) and has no Blackwell TMEM.
    spec_sm103 = _make_spec(capability=(10, 3), matmul_facts=[_fact()])
    assert (
        _viable(spec_sm103, is_hip=True, block_sizes=[128, 1024, 64], num_warps=8)
        is True
    )


def test_num_ctas_and_static_extents_and_block_size_edge_cases() -> None:
    spec = _make_spec(capability=(10, 0), matmul_facts=[_fact()])
    # 2-CTA cluster doubles the TMEM column budget to 1024; num_ctas<=0 falls back to 1.
    assert _viable(spec, block_sizes=[128, 1024, 64], num_warps=8, num_ctas=2) is True
    assert _viable(spec, block_sizes=[256, 1024, 64], num_warps=8, num_ctas=2) is False
    assert _viable(spec, block_sizes=[128, 256, 64], num_warps=8, num_ctas=0) is True
    assert _viable(spec, block_sizes=[128, 1024, 64], num_warps=8, num_ctas=0) is False
    assert _viable(spec, block_sizes=[128], num_warps=8) is True
    assert _viable(spec, block_sizes=[128, "auto", 64], num_warps=8) is True
    assert _viable(spec, num_warps=8) is True

    static_n_spec = _make_spec(
        matmul_facts=[_fact(m_block_id=0, n_block_id=None, static_n=1024)],
        block_ids=(0, 2),
    )
    assert _viable(static_n_spec, block_sizes=[128, 64], num_warps=8) is False

    # Fixed n_block_id=1 (not tunable) must not fall back to full problem static_n=4096.
    fixed_n_spec = _make_spec(
        matmul_facts=[_fact(m_block_id=0, n_block_id=1, static_n=4096)],
        block_ids=(0, 2),
    )
    assert _viable(fixed_n_spec, block_sizes=[128, 64], num_warps=8) is True


def test_fp32_and_mixed_dtypes_and_tileir_not_rejected() -> None:
    fp32_spec = _make_spec(matmul_facts=[_fact(torch.float32)])
    mixed_spec = _make_spec(matmul_facts=[_fact(torch.bfloat16, torch.float32)])
    bf16_spec = _make_spec(matmul_facts=[_fact()])
    assert _viable(fp32_spec, block_sizes=[128, 1024, 64], num_warps=8) is True
    assert _viable(mixed_spec, block_sizes=[128, 1024, 64], num_warps=8) is True
    assert (
        _viable(
            bf16_spec,
            backend=TileIRBackend(),
            block_sizes=[128, 1024, 64],
            num_warps=8,
        )
        is True
    )


def test_sm100_fp16_checks_all_live_tile_steps_and_attribution() -> None:
    tile_f32 = LiveTile((0, 1), (None, None), 4, "dot_out")
    tile_f16 = LiveTile((0, 1), (None, None), 2, "dot_out")
    tile_operand_f16 = LiveTile((0, 1), (None, None), 2, "operand")
    # Peak step has two 4-byte dot_outs, while a later step has a 2-byte fp16 dot_out.
    spec_mixed = _make_spec(
        matmul_facts=[_fact(torch.float16), _fact(torch.float16)],
        live_tile_steps=((tile_f32, tile_f32), (tile_f16,)),
    )
    # Non-dot_out 2-byte operand tiles must be ignored when checking dot_out widths.
    spec_all_f32 = _make_spec(
        matmul_facts=[_fact(torch.float16)],
        live_tile_steps=((tile_f32, tile_operand_f16),),
    )
    spec_no_kmf = _make_spec(matmul_facts=[_fact(torch.float16)], dot_out_itemsize=None)
    spec_incomplete = _make_spec(
        matmul_facts=[_fact(torch.float16)],
        dot_out_itemsize=4,
        attribution_complete=False,
    )
    spec_single_fallback = _make_spec(matmul_facts=[_fact(torch.float16)])
    spec_single_fallback.kernel_matmul_fact = _make_kmf(
        live_dot_outputs=(tile_f32, tile_operand_f16), live_tile_steps=()
    )
    spec_multi_empty = _make_spec(
        matmul_facts=[_fact(torch.float16), _fact(torch.float16)]
    )
    spec_multi_empty.kernel_matmul_fact = _make_kmf(
        live_dot_outputs=(tile_f32,), live_tile_steps=()
    )

    assert _viable(spec_mixed, block_sizes=[128, 1024, 64], num_warps=8) is True
    assert _viable(spec_mixed, block_sizes=[256, 1024, 64], num_warps=8) is False
    assert _viable(spec_all_f32, block_sizes=[128, 1024, 64], num_warps=8) is False
    # Missing or incomplete attribution falls back conservatively to 16-bit cols.
    assert _viable(spec_no_kmf, block_sizes=[128, 1024, 64], num_warps=8) is True
    assert _viable(spec_incomplete, block_sizes=[128, 1024, 64], num_warps=8) is True
    # Empty live_tile_steps falls back to live_dot_outputs for single matmul only.
    assert (
        _viable(spec_single_fallback, block_sizes=[128, 1024, 64], num_warps=8) is False
    )
    assert _viable(spec_multi_empty, block_sizes=[128, 1024, 64], num_warps=8) is True
