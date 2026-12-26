"""Unrolled masked persistent rows (CPU codegen; the ``cuda`` tests run them).

A padded persistent row (its extent no power of two) given more than a
warp's threads folded them to one warp and walked the rest in a runtime loop
of scalar lanes, reloading the row in every sweep, and a row past CuTe's
1024-thread reduction cap was rolled.  A row whose explicit ``num_threads``
are whole warps and whose ``cute_vector_widths`` entry divides it now keeps
its threads (``CutePersistentReductionEmitter._plan_unrolled_masked_row``):
each thread holds chunks of V elements ``threads * V`` apart in one constexpr
loop, loaded and stored as packets predicated on the chunk's first index,
its values kept in registers across the sweeps, and the threads combine with
the cross-warp two-stage shared reduce; a tensor the normalize sweep alone
reads (a residual) loads as packets there.  A one-warp row takes the layout
at V > 1.  Unmasked rows keep their layouts.  A row that pads nothing (its
extent a power of two) keeps its vector lanes, whose chunks start at
multiples of V too: their flat-index and masked loads (a cat's parts) take
the same predicated packets.
"""

from __future__ import annotations

import ast
from itertools import starmap
import logging
import re
from typing import TYPE_CHECKING
from typing import Any
from unittest.mock import patch

import pytest
import torch

import helion
from helion._compiler.ast_extension import statement_from_string
from helion._compiler.cute.autotune.heuristics.cute_unrolled_masked_rows import (
    CuteUnrolledMaskedRowHeuristic,
)
from helion._compiler.cute.autotune.heuristics.cute_unrolled_masked_rows import (
    unrolled_masked_row_seed_configs,
)
from helion._compiler.cute.autotune.search_surface import (
    cute_config_forms_unrolled_masked_row,
)
from helion._compiler.cute.backend import CuteBackend
from helion._compiler.cute.chunk_lanes import LaneChunk
from helion._compiler.cute.chunk_lanes import chunk_constant
from helion._compiler.cute.chunk_lanes import chunk_uniform_compare
from helion._compiler.cute.chunk_lanes import lane_form
from helion._compiler.cute.chunk_lanes import reads_name
from helion._compiler.cute.chunk_lanes import wraps_between_lanes
from helion._compiler.cute.memory_ops import _cute_lane_uniform_compare
from helion._compiler.cute.memory_ops import _CuteLaneIndexFacts
from helion._compiler.cute.persistent_branch_vec import (
    vectorize_branch_local_persistent_fragments,
)
from helion._testing import DEVICE
from helion._testing import import_example
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import tcgen05_target
from helion._testing.cute_codegen import without_wide_row_reload_seed
from helion._testing.cute_row_seed_kernels import argmax_rows
import helion.language as hl

if TYPE_CHECKING:
    from collections.abc import Sequence

pytestmark = [
    pytest.mark.cpu_only,
    pytest.mark.cpu_render(reduction_smem_budget_bytes=232448),
]

rms_norm_fwd = import_example("rms_norm").rms_norm_fwd

# An NCHW BatchNorm's channel rows: 12 images of 7x8 pixels, 672 elements
# per channel (padded to 1024), the runs of 56 pixels holding whole packets
# of 8 bf16.  The kernels spell the extents as literals, as the inductor
# lowering emits them.
_C, _HW, _N = 4, 56, 12
_NHW = _N * _HW
TWO_STAGE = "_cute_grouped_reduce_shared_two_stage"


@helion.kernel(backend="cute", static_shapes=True)
def _bn_train(
    x: torch.Tensor,
    running_mean: torch.Tensor,
    running_var: torch.Tensor,
    mean_out: torch.Tensor,
    rstd_out: torch.Tensor,
    y: torch.Tensor,
) -> None:
    # The mean, the variance about it, the running statistics updated in
    # place and the normalized row, from one block of each channel's row.
    for tile_c in hl.tile(4):
        rdim = hl.zeros([tile_c, 672]).size(1)
        r = hl.arange(rdim)
        index = 56 * tile_c.index.reshape([tile_c, 1]) + 224 * (r // 56) + r % 56
        v = x[index].to(torch.float32)
        mean = torch.sum(v, -1) / 672.0
        d = v - mean.reshape([tile_c, 1])
        var = torch.sum(d * d, -1) / 672.0
        rstd = torch.rsqrt(var + 1e-5)
        mean_out[tile_c] = mean
        rstd_out[tile_c] = rstd
        rm = running_mean[tile_c]
        rv = running_var[tile_c]
        running_mean[tile_c] = rm * 0.9 + mean * 0.1
        running_var[tile_c] = rv * 0.9 + var * (672.0 / 671.0) * 0.1
        y[index] = (d * rstd.reshape([tile_c, 1])).to(y.dtype)


@helion.kernel(backend="cute", static_shapes=True)
def _cat_bn(
    a: torch.Tensor,
    b: torch.Tensor,
    mean_out: torch.Tensor,
    rstd_out: torch.Tensor,
    y: torch.Tensor,
) -> None:
    # The same statistics of a cat of two channel ranges (DenseNet's
    # BatchNorm after a cat): each part loads under its channel range.
    for tile_c in hl.tile(4):
        rdim = hl.zeros([tile_c, 672]).size(1)
        r = hl.arange(rdim)
        c = tile_c.index.reshape([tile_c, 1])
        in_a = c < 2
        va = hl.load(a, [56 * c + 112 * (r // 56) + r % 56], extra_mask=in_a)
        vb = hl.load(b, [56 * (c - 2) + 112 * (r // 56) + r % 56], extra_mask=c >= 2)
        v = torch.where(in_a, va.to(torch.float32), vb.to(torch.float32))
        mean = torch.sum(v, -1) / 672.0
        d = v - mean.reshape([tile_c, 1])
        var = torch.sum(d * d, -1) / 672.0
        rstd = torch.rsqrt(var + 1e-5)
        mean_out[tile_c] = mean
        rstd_out[tile_c] = rstd
        y[56 * c + 224 * (r // 56) + r % 56] = (d * rstd.reshape([tile_c, 1])).to(
            y.dtype
        )


@helion.kernel(backend="cute", static_shapes=True)
def _cat_bn_pow2(
    a: torch.Tensor,
    b: torch.Tensor,
    mean_out: torch.Tensor,
    rstd_out: torch.Tensor,
    y: torch.Tensor,
) -> None:
    # _cat_bn over a row that pads nothing: 16 images of 64 pixels per
    # channel, 1024 elements, which the row's vector lanes hold whole (one
    # chunk per thread or several), as an unrolled masked row holds its
    # padded chunks.
    for tile_c in hl.tile(4):
        rdim = hl.zeros([tile_c, 1024]).size(1)
        r = hl.arange(rdim)
        c = tile_c.index.reshape([tile_c, 1])
        in_a = c < 2
        va = hl.load(a, [64 * c + 128 * (r // 64) + r % 64], extra_mask=in_a)
        vb = hl.load(b, [64 * (c - 2) + 128 * (r // 64) + r % 64], extra_mask=c >= 2)
        v = torch.where(in_a, va.to(torch.float32), vb.to(torch.float32))
        mean = torch.sum(v, -1) / 1024.0
        d = v - mean.reshape([tile_c, 1])
        var = torch.sum(d * d, -1) / 1024.0
        rstd = torch.rsqrt(var + 1e-5)
        mean_out[tile_c] = mean
        rstd_out[tile_c] = rstd
        y[64 * c + 256 * (r // 64) + r % 64] = (d * rstd.reshape([tile_c, 1])).to(
            y.dtype
        )


@helion.kernel(backend="cute", static_shapes=True)
def _bn_residual(
    x: torch.Tensor,
    residual: torch.Tensor,
    running_mean: torch.Tensor,
    mean_out: torch.Tensor,
    y: torch.Tensor,
) -> None:
    # A BatchNorm whose output adds a residual laid out as its input (a
    # ResNet block's), its running mean updated in place: the normalize
    # sweep alone reads the residual.  Each access spells its index, as the
    # inductor lowering emits them.
    for tile_c in hl.tile(4):
        rdim = hl.zeros([tile_c, 672]).size(1)
        c = tile_c.index.reshape([tile_c, 1])
        v = x[56 * c + 224 * (hl.arange(rdim) // 56) + hl.arange(rdim) % 56]
        res = residual[56 * c + 224 * (hl.arange(rdim) // 56) + hl.arange(rdim) % 56]
        v = v.to(torch.float32)
        mean = torch.sum(v, -1) / 672.0
        d = v - mean.reshape([tile_c, 1])
        var = torch.sum(d * d, -1) / 672.0
        rstd = torch.rsqrt(var + 1e-5)
        mean_out[tile_c] = mean
        rm = running_mean[tile_c]
        running_mean[tile_c] = rm * 0.9 + mean * 0.1
        out = d * rstd.reshape([tile_c, 1]) + res.to(torch.float32)
        y[56 * c + 224 * (hl.arange(rdim) // 56) + hl.arange(rdim) % 56] = out.to(
            y.dtype
        )


@helion.kernel(backend="cute", static_shapes=True)
def _bn_cat_residual(
    x: torch.Tensor,
    ra: torch.Tensor,
    rb: torch.Tensor,
    mean_out: torch.Tensor,
    y: torch.Tensor,
) -> None:
    # The residual is a cat of two channel ranges, read in the normalize
    # sweep alone: each part under its channel range.
    for tile_c in hl.tile(4):
        rdim = hl.zeros([tile_c, 672]).size(1)
        c = tile_c.index.reshape([tile_c, 1])
        v = x[56 * c + 224 * (hl.arange(rdim) // 56) + hl.arange(rdim) % 56]
        in_a = c < 2
        resa = hl.load(
            ra,
            [56 * c + 112 * (hl.arange(rdim) // 56) + hl.arange(rdim) % 56],
            extra_mask=in_a,
        )
        resb = hl.load(
            rb,
            [56 * (c - 2) + 112 * (hl.arange(rdim) // 56) + hl.arange(rdim) % 56],
            extra_mask=c >= 2,
        )
        res = torch.where(in_a, resa.to(torch.float32), resb.to(torch.float32))
        v = v.to(torch.float32)
        mean = torch.sum(v, -1) / 672.0
        d = v - mean.reshape([tile_c, 1])
        var = torch.sum(d * d, -1) / 672.0
        mean_out[tile_c] = mean
        out = d * torch.rsqrt(var + 1e-5).reshape([tile_c, 1]) + res
        y[56 * c + 224 * (hl.arange(rdim) // 56) + hl.arange(rdim) % 56] = out.to(
            y.dtype
        )


@helion.kernel(backend="cute", static_shapes=True)
def _bn_strided_residual(
    x: torch.Tensor, residual: torch.Tensor, mean_out: torch.Tensor, y: torch.Tensor
) -> None:
    # A channels-last residual: its row steps by the channel count, so no
    # packet holds its chunk.
    for tile_c in hl.tile(4):
        rdim = hl.zeros([tile_c, 672]).size(1)
        c = tile_c.index.reshape([tile_c, 1])
        v = x[56 * c + 224 * (hl.arange(rdim) // 56) + hl.arange(rdim) % 56]
        res = residual[c + 4 * hl.arange(rdim)]
        v = v.to(torch.float32)
        mean = torch.sum(v, -1) / 672.0
        d = v - mean.reshape([tile_c, 1])
        var = torch.sum(d * d, -1) / 672.0
        mean_out[tile_c] = mean
        out = d * torch.rsqrt(var + 1e-5).reshape([tile_c, 1]) + res.to(torch.float32)
        y[56 * c + 224 * (hl.arange(rdim) // 56) + hl.arange(rdim) % 56] = out.to(
            y.dtype
        )


@helion.kernel(backend="cute", static_shapes=True)
def _bn_gated_residual(
    x: torch.Tensor, residual: torch.Tensor, mean_out: torch.Tensor, y: torch.Tensor
) -> None:
    # The residual loads under a mask on the reduction's result: its guard
    # term reads the reduced value, which a hoisted packet may not compute
    # again.
    for tile_c in hl.tile(4):
        rdim = hl.zeros([tile_c, 672]).size(1)
        c = tile_c.index.reshape([tile_c, 1])
        v = x[56 * c + 224 * (hl.arange(rdim) // 56) + hl.arange(rdim) % 56]
        v = v.to(torch.float32)
        mean = torch.sum(v, -1) / 672.0
        mean_out[tile_c] = mean
        res = hl.load(
            residual,
            [56 * c + 224 * (hl.arange(rdim) // 56) + hl.arange(rdim) % 56],
            extra_mask=(mean > 0).reshape([tile_c, 1]),
        )
        out = v - mean.reshape([tile_c, 1]) + res.to(torch.float32)
        y[56 * c + 224 * (hl.arange(rdim) // 56) + hl.arange(rdim) % 56] = out.to(
            y.dtype
        )


def _residual_args(device: torch.device | str = "cpu") -> tuple[torch.Tensor, ...]:
    x, residual = (
        torch.randn(_N * _C * _HW, device=device).to(torch.bfloat16) for _ in range(2)
    )
    running_mean = torch.randn(_C, device=device)
    return (
        x,
        residual,
        running_mean,
        torch.empty(_C, device=device),
        torch.empty_like(x),
    )


def _bn_args(device: torch.device | str = "cpu") -> tuple[torch.Tensor, ...]:
    x = torch.randn(_N * _C * _HW, device=device).to(torch.bfloat16)
    running_mean = torch.randn(_C, device=device)
    running_var = torch.randn(_C, device=device).abs() + 0.5
    stats = [torch.empty(_C, device=device) for _ in range(2)]
    return (x, running_mean, running_var, *stats, torch.empty_like(x))


def _cat_args(device: torch.device | str = "cpu") -> tuple[torch.Tensor, ...]:
    parts = [
        torch.randn(_N * 2 * _HW, device=device).to(torch.bfloat16) for _ in range(2)
    ]
    stats = [torch.empty(_C, device=device) for _ in range(2)]
    y = torch.empty(_N * _C * _HW, device=device, dtype=torch.bfloat16)
    return (*parts, *stats, y)


def _cat_pow2_args(device: torch.device | str = "cpu") -> tuple[torch.Tensor, ...]:
    parts = [
        torch.randn(16 * 2 * 64, device=device).to(torch.bfloat16) for _ in range(2)
    ]
    stats = [torch.empty(_C, device=device) for _ in range(2)]
    y = torch.empty(16 * _C * 64, device=device, dtype=torch.bfloat16)
    return (*parts, *stats, y)


def _config(threads: int, vec: int, **extra: object) -> dict[str, object]:
    return {
        "block_sizes": [1],
        "num_threads": [1, threads],
        "cute_vector_widths": [vec, 1],
        **extra,
    }


def _normalized(bound: Any, config: dict[str, object]) -> helion.Config:
    return bound.config_spec.normalized_config(helion.Config.from_dict(config))


def _code(kernel: helion.Kernel, args: tuple[object, ...], config: dict) -> str:
    bound = cpu_bind(kernel, args)
    with patch(
        "helion._compiler.cute.thread_budget.shared_memory_budget_bytes",
        return_value=232448,
    ):
        code = bound.to_code(_normalized(bound, config))
    return code[code.index("@cute.kernel") :]


def _lane_loops(code: str) -> list[str]:
    """``range(...)`` / ``cutlass.range_constexpr(...)`` of every lane loop."""
    return [
        ast.unparse(node.iter)
        for node in ast.walk(ast.parse(code))
        if isinstance(node, ast.For)
        and isinstance(node.target, ast.Name)
        and node.target.id.startswith("synthetic_lane_")
    ]


def _lines(code: str, needle: str) -> list[str]:
    return [line.strip() for line in code.splitlines() if needle in line]


def test_a_padded_row_past_one_warp_holds_packets_on_all_its_threads() -> None:
    # 64 threads x 2 chunks of 8 cover the 672 elements: the second chunk is
    # live in the first 20 threads.  Each sweep unrolls the 16 lanes; the
    # loads are one predicated 16-byte packet per chunk, the stores one
    # flush per chunk, and the two warps combine in shared memory.  (One
    # lane per loop body: ``cute_pair_lane_math`` off.)
    code = _code(_bn_train, _bn_args(), _config(64, 8, cute_pair_lane_math=False))
    assert "block=(64, 1, 1)" in code
    assert set(_lane_loops(code)) == {"cutlass.range_constexpr(16)"}
    loads = _lines(code, "_cute_load_v16b_if(x.iterator")
    assert len(loads) == 2, code
    assert "cutlass.Int32(0)" in loads[0]
    assert "cutlass.Int32(512)" in loads[1]
    # The flat NCHW index is the chunk's own: its run of 56 pixels and the
    # pixel offset in it.
    assert "// 56 * 224" in loads[0]
    assert len(_lines(code, "_cute_store_u16_vec(y.iterator")) == 2
    assert code.count(TWO_STAGE + "(") == 2
    assert "group_span=64, group_count=1" in code
    assert "warp_reduction" not in code


def test_the_padded_chunks_are_decided_at_their_first_index() -> None:
    # 672 is a multiple of the width, so a chunk lies wholly inside the row
    # or past it: its first index decides its packet, its flush and the
    # lanes' mask, with no per-lane compare.  (One lane, and its mask, per
    # loop body: ``cute_pair_lane_math`` off.)
    code = _code(_bn_train, _bn_args(), _config(64, 8, cute_pair_lane_math=False))
    (second,) = [
        line
        for line in _lines(code, "_cute_load_v16b_if(x.iterator")
        if "cutlass.Int32(512)" in line
    ]
    assert "reduction_lane_base_1 + cutlass.Int32(512) < 672" in second
    assert "cutlass.Int32(519)" not in code
    assert "if reduction_lane_base_1 + cutlass.Int32(512) < 672:" in code
    masks = set(_lines(code, "mask_1 = "))
    chunk_mask = (
        "mask_1 = reduction_lane_base_1 + cutlass.Int32(synthetic_lane_1 // 8 * 512)"
        " < 672"
    )
    assert masks == {chunk_mask}
    # The packet's zeros are the masked lanes' value: no select per lane.
    assert ".bitcast(cutlass.BFloat16) if" not in code


def test_running_statistics_of_an_unrolled_row_wait_at_one_barrier() -> None:
    """Every thread reads the running statistics before the reductions; the
    owner writes them back after one CTA barrier, which the barrier pass
    defers past the reductions of the unrolled lane loop."""
    code = _code(_bn_train, _bn_args(), _config(64, 8))
    load = code.index("running_mean.layout.stride[0])).load()")
    barrier = code.index("cute.arch.sync_threads()", load)
    store = code.index("running_mean.layout.stride[0])).store(", load)
    assert load < barrier < store, code
    assert code.count("cute.arch.sync_threads()") == 1, code


def test_the_parts_of_a_cat_load_under_their_channel_range() -> None:
    # Each part's packet loads predicated on its channel range, so the part
    # a channel does not read issues no load.
    code = _code(
        _cat_bn, _cat_args(), _config(64, 8, cute_reduction_reloads=["register"])
    )
    for part, test in (
        ("a", "operator.lt(indices_0, 2)"),
        ("b", "operator.ge(indices_0, 2)"),
    ):
        loads = _lines(code, f"_cute_load_v16b_if({part}.iterator")
        assert len(loads) == 2, code
        assert all(test in load for load in loads), loads


@pytest.mark.parametrize("threads", [128, 64])
def test_the_parts_of_a_cat_load_as_packets_on_a_power_of_two_row(threads: int) -> None:
    # A row that pads nothing takes no unrolled masked layout: its vector
    # lanes (128 threads hold one 8-wide chunk each; on 64 the thread
    # budget leaves several) read each part's flat index r // 64, r % 64 as
    # an unrolled masked row reads its chunks.  Each packet loads predicated
    # on its part's channel range, and no element of a part is a scalar load,
    # where every one was before:
    #     load_4 = (a.iterator + cutlass.Int32(cutlass.Int32(v_11))
    #         * cutlass.Int32(a.layout.stride[0])).load()
    #         if v_1 and cutlass.Int32(v_11) < 2048 else cutlass.BFloat16(0)
    code = _code(_cat_bn_pow2, _cat_pow2_args(), _config(threads, 8))
    for part, test in (
        ("a", "operator.lt(indices_0, 2)"),
        ("b", "operator.ge(indices_0, 2)"),
    ):
        loads = _lines(code, f"_cute_load_v16b_if({part}.iterator")
        assert loads, code
        assert all(test in load for load in loads), loads
        assert not [
            line for line in _lines(code, f"({part}.iterator") if ".load() if" in line
        ], code
    # The normalize sweep reads those packets' lanes as registers, and its
    # unmasked flat store is a packet flush of the branch-local vectorizer
    # (_persistent_branch_store_values, _cute_store_u16_vec) rather than one
    # 2-byte store per element.
    assert _lines(code, "_cute_store_u16_vec(y.iterator"), code
    assert not [line for line in _lines(code, "(y.iterator + ") if ".store(" in line], (
        code
    )


def test_scalar_lanes_of_a_padded_row_unroll_on_several_warps() -> None:
    # At V = 1 the 128 threads walk 6 cyclic scalar lanes (672 / 128,
    # rounded up), unrolled; they used to fold to one warp and 21 lanes.
    code = _code(_bn_train, _bn_args(), _config(128, 1))
    assert "block=(128, 1, 1)" in code
    assert set(_lane_loops(code)) == {"cutlass.range_constexpr(6)"}
    assert "group_span=128, group_count=1" in code


def test_a_one_warp_padded_row_takes_vectors() -> None:
    # 32 threads x 3 chunks of 8: one warp at V > 1 takes the layout too,
    # and folds its lanes with a warp shuffle.  (One lane per loop body:
    # ``cute_pair_lane_math`` off.)
    code = _code(_bn_train, _bn_args(), _config(32, 8, cute_pair_lane_math=False))
    assert "block=(32, 1, 1)" in code
    assert set(_lane_loops(code)) == {"cutlass.range_constexpr(24)"}
    assert len(_lines(code, "_cute_load_v16b_if(x.iterator")) == 3
    assert "threads_in_group=32" in code
    assert TWO_STAGE not in code


def test_a_one_warp_row_of_scalar_lanes_keeps_its_runtime_loop() -> None:
    code = _code(_bn_train, _bn_args(), _config(32, 1))
    assert "block=(32, 1, 1)" in code
    assert set(_lane_loops(code)) == {"range(21)"}


def _rms_bound(width: int, **settings: Any) -> tuple[Any, tuple[torch.Tensor, ...]]:
    kernel = helion.kernel(
        rms_norm_fwd.fn,
        backend="cute",
        static_shapes=True,
        autotune_effort="none",
        ignore_warnings=[helion.exc.TensorOperationInWrapper],
        **settings,
    )
    args = (
        torch.empty((8, width), dtype=torch.bfloat16),
        torch.empty(width, dtype=torch.bfloat16),
    )
    return cpu_bind(kernel, args), args


def _rms_config(bound: Any, threads: int, vec: int) -> helion.Config:
    spec = bound.config_spec
    (reduction,) = [b.block_id for b in bound.env.block_sizes if b.reduction]
    return spec.normalized_config(
        helion.Config(
            block_sizes=[1 for _ in spec.block_sizes.valid_block_ids()],
            num_threads=[
                threads if block_id == reduction else 0
                for block_id in spec.num_threads.valid_block_ids()
            ],
            cute_vector_widths=[
                vec if block_id == reduction else 1
                for block_id in spec.cute_vector_widths.valid_block_ids()
            ],
            reduction_loops=[None],
        )
    )


def test_a_row_past_the_thread_cap_stays_persistent_in_registers() -> None:
    # 3136 elements on 256 threads hold two packets of 8 per thread: the row
    # stays persistent, where any other layout of a row past 1024 elements
    # rolls (49 scalar lanes per thread at 64 threads pass the budget).
    bound, _args = _rms_bound(3136)
    config = _rms_config(bound, 256, 8)
    assert config.reduction_loops == [None]
    code = bound.to_code(config)
    assert "block=(256, 1, 1)" in code
    assert set(_lane_loops(code)) == {"cutlass.range_constexpr(16)"}
    assert len(_lines(code, "_cute_load_v16b_if(x.iterator")) == 2
    assert _rms_config(bound, 64, 1).reduction_loops == [1024]


@helion.kernel(backend="cute", static_shapes=True)
def _bn_train_wide(
    x: torch.Tensor,
    running_mean: torch.Tensor,
    mean_out: torch.Tensor,
    y: torch.Tensor,
) -> None:
    # A channel row of 4 images of 28x28 pixels (3136 elements, padded to
    # 4096), with a running mean updated in place.
    for tile_c in hl.tile(2):
        rdim = hl.zeros([tile_c, 3136]).size(1)
        r = hl.arange(rdim)
        index = 784 * tile_c.index.reshape([tile_c, 1]) + 1568 * (r // 784) + r % 784
        v = x[index].to(torch.float32)
        mean = torch.sum(v, -1) / 3136.0
        mean_out[tile_c] = mean
        running_mean[tile_c] = running_mean[tile_c] * 0.9 + mean * 0.1
        y[index] = (v - mean.reshape([tile_c, 1])).to(y.dtype)


def test_a_wide_row_beside_a_tile_lane_loop_rolls_where_it_needs_a_barrier() -> None:
    # The in-place running mean takes a CTA barrier, which has no place in a
    # tile lane loop: with two channels per thread the 3136-wide row rolls,
    # as before; with a channel per CTA it stays persistent and unrolled.
    x = torch.randn(4 * 2 * 784).to(torch.bfloat16)
    args = (x, torch.randn(2), torch.empty(2), torch.empty_like(x))
    bound = cpu_bind(_bn_train_wide, args)
    assert _normalized(bound, _config(256, 8)).reduction_loops == [None]
    lanes = {**_config(256, 8), "block_sizes": [2]}
    assert _normalized(bound, lanes).reduction_loops == [1024]
    code = _code(_bn_train_wide, args, _config(256, 8))
    assert "block=(256, 1, 1)" in code
    assert set(_lane_loops(code)) == {"cutlass.range_constexpr(16)"}
    assert code.count("cute.arch.sync_threads()") == 1


def test_a_backend_without_the_lane_walk_keeps_no_unrolled_row() -> None:
    # The unrolled masked row walks its lanes on its requested threads, so a
    # backend that withholds the lane walk of a row wider than its threads
    # (Backend.walks_wide_persistent_reductions) keeps no such row
    # persistent: normalization rolls the layout it would otherwise keep.
    x = torch.randn(4 * 2 * 784).to(torch.bfloat16)
    args = (x, torch.randn(2), torch.empty(2), torch.empty_like(x))
    bound = cpu_bind(_bn_train_wide, args)
    spec = bound.config_spec
    (row,) = [b.block_id for b in bound.env.block_sizes if b.reduction]
    config = _config(256, 8)
    surface = spec.search_surface
    assert surface.keeps_wide_persistent_reduction(spec, config, row)
    with patch.object(CuteBackend, "walks_wide_persistent_reductions", False):
        assert not surface.keeps_wide_persistent_reduction(spec, config, row)


_PLAN = (
    "helion._compiler.cute.reduction_emitter.CutePersistentReductionEmitter"
    "._plan_unrolled_masked_row"
)
_OVERRIDE = {"autotune_config_overrides": {"reduction_loops": [None]}}
_SPEC_LOG = "helion.autotuner.config_spec"


def _refusals(caplog: pytest.LogCaptureFixture) -> list[str]:
    return [
        record.getMessage()
        for record in caplog.records
        if record.name == _SPEC_LOG and "refused" in record.getMessage()
    ]


@pytest.mark.parametrize("override", [False, True])
def test_a_refused_unrolled_row_renders_rolled(
    override: bool, caplog: pytest.LogCaptureFixture
) -> None:
    # A row past the thread cap that the backend refuses in the unrolled
    # layout renders rolled, as normalization rolled it before that layout,
    # with one warning per binding: the override's under an override entry
    # of None for the row.  The rolled form normalizes with the layout
    # withheld (_wide_persistent_rows); withholding only the override's
    # persistence leaves the layout keeping the row.
    bound, _args = _rms_bound(3136, **(_OVERRIDE if override else {}))
    spec = bound.config_spec
    config = _rms_config(bound, 256, 8)
    assert config.reduction_loops == [None]
    kept = spec.normalized_config(config, _override_persistence=False)
    assert kept.reduction_loops == [None]
    rolled = spec.normalized_config(
        config, _override_persistence=False, _wide_persistent_rows=False
    )
    assert rolled.reduction_loops == [1024]
    expected = bound.to_code(rolled)
    assert "for roffset_" in expected
    refusal = helion.exc.BackendUnsupported("cute", "an unrolled masked row")
    with (
        patch(_PLAN, side_effect=refusal),
        caplog.at_level("WARNING", logger=_SPEC_LOG),
    ):
        code = bound.to_code(config)
        again = bound.to_code(config)
    assert code == again == expected
    # The compile path keys the config's rolled form.
    assert bound._normalized_config_copy(config) == rolled
    (warning,) = _refusals(caplog)
    assert "reduction_loops[0] persistent" in warning
    assert "an unrolled masked row" in warning
    assert ("autotune_config_overrides" in warning) is override


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _sum_beside_a_slice(
    x: torch.Tensor, y: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    sums = torch.empty(x.size(0), device=x.device, dtype=torch.float32)
    doubled = torch.empty_like(y)
    for t in hl.tile(x.size(0), block_size=4):
        sums[t] = x[t, :].float().sum(-1)
        doubled[t, :] = y[t, :] * 2
    return sums, doubled


def test_refused_row_counts_the_fixed_tile_on_retry() -> None:
    x = torch.empty(3, 384)
    bound = cpu_bind(_sum_beside_a_slice, (x, torch.empty(3, 128)))
    config = bound.config_spec.default_config()
    assert config.reduction_loops == [None]
    code = bound.to_code(config)
    assert "for roffset_" in code
    assert bound._normalized_config_copy(config).reduction_loops == [256]
    # On a slice that fits the row's warp the persistent layout works.
    narrow = cpu_bind(_sum_beside_a_slice, (x, torch.empty(3, 32)))
    assert "for roffset_" not in narrow.to_code()


def test_retry_ignores_a_fixed_tile_on_another_root() -> None:
    @helion.kernel(backend="cute", static_shapes=True)
    def separate(x: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        sums = torch.empty(x.size(0), device=x.device, dtype=x.dtype)
        extra = torch.empty_like(y)
        for t in hl.tile(x.size(0), block_size=1):
            sums[t] = x[t, :].sum(-1)
        for s in hl.tile(y.size(0), block_size=8):
            extra[s] = y[s] + 1
        return sums, extra

    spec = cpu_bind(separate, (torch.empty(3, 384), torch.empty(8))).config_spec
    retry = spec.normalized_config(
        spec.default_config(), _override_persistence=False, _wide_persistent_rows=False
    )
    assert retry.reduction_loops == [None]


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="runs the kernel")
def test_refused_row_and_sibling_slice_on_a_fixed_tile() -> None:
    x = torch.randint(-5, 6, (3, 384), device=DEVICE).float()
    y = torch.arange(3 * 128, device=DEVICE, dtype=torch.float32).view(3, 128)
    sums, doubled = _sum_beside_a_slice(x, y)
    torch.testing.assert_close(sums, x.sum(-1), rtol=0, atol=0)
    torch.testing.assert_close(doubled, y * 2, rtol=0, atol=0)


@helion.kernel(backend="cute", static_shapes=True)
def _reread_then_overwrite(
    x: torch.Tensor, tmp: torch.Tensor, out: torch.Tensor
) -> None:
    # Every thread reads back an element of the row its owner stored, after
    # the reduction, and the owner then overwrites it.  On the unrolled
    # masked row a CTA barrier lands in the statement the lane-loop split
    # must guard to the owner thread, which the owner guard cannot predicate
    # (lane_loops/owner_guards.py), so the backend refuses the persistent
    # nest.
    for c in hl.tile(x.size(0)):
        v = x[c, :].float()
        tmp[c, :] = v * 2
        total = v.sum(-1)
        head = tmp[c, 5]
        tmp[c, 5] = total
        out[c] = head


@pytest.mark.parametrize(
    ("width", "channels", "chunk"), [(3136, 1, 1024), (1000, 2, 512)]
)
@pytest.mark.parametrize("override", [False, True])
def test_a_row_refused_unrolled_renders_the_chunk_it_had(
    width: int,
    channels: int,
    chunk: int,
    override: bool,
    caplog: pytest.LogCaptureFixture,
) -> None:
    # On 256 threads at V = 8, a row past the thread cap (3136 wide) and a
    # row within it past the threads two channels per CTA leave (1000 wide,
    # 512 threads) keep the unrolled masked row, whose barriers the backend
    # refuses here.  Each renders the code of the chunk normalization gave
    # it before that layout, with or without an override entry of None for
    # it, and warns once.
    kernel = helion.kernel(
        _reread_then_overwrite.fn,
        backend="cute",
        static_shapes=True,
        **(_OVERRIDE if override else {}),
    )
    x = torch.randn(2 * channels, width).to(torch.bfloat16)
    out = torch.empty(2 * channels, dtype=torch.bfloat16)
    bound = cpu_bind(kernel, (x, torch.empty_like(x), out))
    config = {
        "block_sizes": [channels],
        "num_threads": [channels, 256],
        "cute_vector_widths": [8, 1],
    }
    assert _normalized(bound, config).reduction_loops == [None]
    with caplog.at_level("WARNING", logger=_SPEC_LOG):
        code = bound.to_code(_normalized(bound, config))
    looped = {**config, "reduction_loops": [chunk]}
    assert code == bound.to_code(_normalized(bound, looped))
    assert "for roffset_" in code
    (warning,) = _refusals(caplog)
    assert "cannot predicate a statement containing sync_threads" in warning
    assert ("autotune_config_overrides" in warning) is override


def test_a_resident_schedule_keeps_the_resident_layout() -> None:
    # A config naming a resident schedule for a block the resident family
    # plans runs that block's row resident (supports_resident_threads),
    # which _plan_unrolled_masked_row declines, so the prediction declines
    # it too; under the scalar schedule the same layout is predicted.  No
    # padded row is resident on this stack, so the block is marked here.
    x = torch.randn(4 * 2 * 784).to(torch.bfloat16)
    args = (x, torch.randn(2), torch.empty(2), torch.empty_like(x))
    bound = cpu_bind(_bn_train_wide, args)
    spec = bound.config_spec
    (row,) = [b.block_id for b in bound.env.block_sizes if b.reduction]
    spec.cute_resident_reduction_blocks.add(row)
    try:
        for schedule, unrolled in (
            ("scalar", True),
            ("resident", False),
            ("pipelined", False),
        ):
            config = _config(256, 8, cute_reduction_schedule=schedule)
            assert (
                cute_config_forms_unrolled_masked_row(spec, config, row) is unrolled
            ), schedule
    finally:
        spec.cute_resident_reduction_blocks.discard(row)


_FALLBACK = "helion._compiler.cute.persistent_branch_vec._dominating_definitions"


def test_a_residual_read_after_the_reductions_loads_as_packets() -> None:
    # The normalize sweep alone reads the residual, so the split leaves the
    # loop-invariant parts of its address (``v = 56``) to the tail before
    # that sweep, where the packets' chunk proof reads them: two predicated
    # packets per thread, loaded after the reductions, as the input's are
    # before them.
    code = _code(_bn_residual, _residual_args(), _config(64, 8))
    packets = _lines(code, "_cute_load_v16b_if(residual.iterator")
    assert len(packets) == 2
    assert _lines(code, "residual.iterator") == packets
    assert len(_lines(code, "_cute_load_v16b_if(x.iterator")) == 2
    first = code.index("_cute_load_v16b_if(residual.iterator")
    assert code.rindex(TWO_STAGE) < first < code.rindex("for synthetic_lane_1 in")
    with patch(_FALLBACK, return_value={}):
        scalar = _code(_bn_residual, _residual_args(), _config(64, 8))
    assert "_cute_load_v16b_if(residual" not in scalar
    # The output's store takes its packets from the loop's own definitions.
    for render in (code, scalar):
        assert render.count("_cute_store_u16_vec(y.iterator") == 2


def test_a_residual_cat_loads_each_part_under_its_channel_range() -> None:
    code = _code(
        _bn_cat_residual,
        (
            torch.randn(_N * _C * _HW).to(torch.bfloat16),
            *(torch.randn(_N * 2 * _HW).to(torch.bfloat16) for _ in range(2)),
            torch.empty(_C),
            torch.empty(_N * _C * _HW, dtype=torch.bfloat16),
        ),
        _config(64, 8),
    )
    # Each part's packets load under its channel range (no load for the
    # channels the other part holds), the row mask and the tensor's bound.
    for part, channels in (
        ("ra", "operator.lt(indices_0, 2) and"),
        ("rb", "operator.ge(indices_0, 2) and"),
    ):
        packets = _lines(code, f"_cute_load_v16b_if({part}.iterator")
        assert len(packets) == 2
        assert _lines(code, f"{part}.iterator") == packets
        assert all(channels in packet for packet in packets)


def test_a_residual_no_packet_holds_keeps_scalar_loads() -> None:
    # A channels-last residual steps by four along the row: its loads stay
    # scalar beside the input's packets.
    x = torch.randn(_N * _C * _HW).to(torch.bfloat16)
    args = (x, torch.randn_like(x), torch.empty(_C), torch.empty_like(x))
    code = _code(_bn_strided_residual, args, _config(64, 8))
    assert len(_lines(code, "_cute_load_v16b_if(x.iterator")) == 2
    loads = _lines(code, "residual.iterator")
    assert loads and not any("_cute_load_v" in load for load in loads)


@pytest.mark.parametrize(("threads", "vec"), [(256, 4), (64, 8)])
def test_unmasked_rows_keep_their_consume_sweep_loads(threads: int, vec: int) -> None:
    # rms_norm's weight is read in the normalize sweep alone: an unmasked
    # row's markers never read the definitions before their loop.
    bound, _args = _rms_bound(1024)
    config = _rms_config(bound, threads, vec)
    with (
        patch(
            "helion._compiler.cute.thread_budget.shared_memory_budget_bytes",
            return_value=232448,
        ),
        patch(_FALLBACK) as dominating,
    ):
        bound.to_code(config)
    dominating.assert_not_called()


def test_a_gated_residual_keeps_the_reduction_out_of_its_guard() -> None:
    # The residual's mask reads the reduced mean: its packets' guards read
    # the reduced value by name and the division by the extent, so the
    # combine runs once, before them.
    x = torch.randn(_N * _C * _HW).to(torch.bfloat16)
    args = (x, torch.randn_like(x), torch.empty(_C), torch.empty_like(x))
    code = _code(_bn_gated_residual, args, _config(64, 8))
    packets = _lines(code, "_cute_load_v16b_if(residual.iterator")
    assert len(packets) == 2
    assert not any(TWO_STAGE in packet for packet in packets)


_SWEEP = "for synthetic_lane_1 in cutlass.range_constexpr(16):\n    pass"
_CONSUME = (
    "for synthetic_lane_1 in cutlass.range_constexpr(16):\n"
    "    idx = base + synthetic_lane_1 // 8 * 512 + synthetic_lane_1 % 8\n"
    "    value = _helion_persistent_branch_vec_load(1, 8, 'cutlass.BFloat16', '', "
    "x.iterator + {address}, (x.iterator + {address}).load() if {mask} else "
    "cutlass.BFloat16(0))"
)


def _vectorized(
    tail: list[str],
    address: str,
    mask: str,
    renames: dict[str, str] | None = None,
    lane_body: Sequence[str] = (),
    integers: frozenset[str] = frozenset({"k", "n"}),
) -> str:
    """An unrolled masked row's consume loop, two 8-element chunks per
    thread, after an earlier sweep and the ``tail``, as the branch-local
    vectorizer leaves it.  Between its index and its load the loop runs
    ``lane_body``."""
    consume = statement_from_string(_CONSUME.format(address=address, mask=mask))
    assert isinstance(consume, ast.For)
    consume.body[1:1] = map(statement_from_string, lane_body)
    body = [
        statement_from_string(_SWEEP),
        *map(statement_from_string, tail),
        consume,
    ]
    out = vectorize_branch_local_persistent_fragments(
        body,
        chunked_lanes={"synthetic_lane_1": 8},
        predicated_lanes={"synthetic_lane_1": "idx"},
        rename_groups=renames or {},
        integers=integers,
    )
    return "\n".join(map(ast.unparse, out))


def test_a_tail_reassignment_reading_its_own_name_spells_no_bound() -> None:
    # ``n = 16`` bounds the chunks at 16; ``n = 2; n = n * 8`` leaves ``n``
    # without a definition (its value is not ``n * 8`` at the loop), so the
    # load keeps its scalar mask.
    assert "base + 0 + 0 < 16" in _vectorized(["n = 16"], "idx", "idx < n")
    reassigned = _vectorized(["n = 2", "n = n * 8"], "idx", "idx < n")
    assert "_cute_load_v16b_if" not in reassigned
    assert "(x.iterator + idx).load() if idx < n" in reassigned


def test_a_phi_write_in_the_tail_ends_the_definitions_reading_it() -> None:
    # ``addr = k * 56`` proves the chunks; a branch reassigning ``k`` (as
    # ``k_1``, one variable with ``k`` after the final rename) ends it, so
    # the packets do not read ``k`` after the branch.
    address, mask = "(idx + addr)", "idx + addr < 4096"
    assert "k * 56 < 4096" in _vectorized(["addr = k * 56"], address, mask)
    # A ``k`` that may be 0.5 proves nothing.
    unknown = _vectorized(["addr = k * 56"], address, mask, integers=frozenset())
    assert "_cute_load_v16b_if" not in unknown
    branch = ["addr = k * 56", "if c:\n    k_1 = k + 1"]
    assert "_cute_load_v16b_if" not in _vectorized(branch, address, mask, {"k_1": "k"})


def test_a_later_loop_takes_no_packet_whose_guard_changed() -> None:
    # Both loops load two packets at one address under ``keep``, the second one
    # those of the first as long as ``keep`` is the same.
    first = _CONSUME.format(address="idx", mask="keep")
    assert _vectorized([first], "idx", "keep").count("_cute_load_v16b_if(") == 2
    changed = _vectorized([first, "keep = other"], "idx", "keep")
    assert changed.count("_cute_load_v16b_if(") == 4
    assert changed.index("keep = other") < changed.rindex("_cute_load_v16b_if(")


@pytest.mark.parametrize(
    "changed",
    [
        "for t in range(3):\n    at_1 = at + 3",
        "if c:\n    at = at + 3",
        "for t in range(3):\n    addr = addr + 3",
        "for addr in cutlass.range_constexpr(3):\n    pass",
    ],
    ids=["loop", "branch", "name_it_reads", "loop_target"],
)
def test_a_definition_in_the_lanes_ends_where_a_statement_changes_it(
    changed: str,
) -> None:
    # ``at = addr + idx`` places the packets.  Behind a loop or a branch in the
    # lanes' body that assigns ``at`` or ``addr`` again it does not.
    lane_body = ["addr = k * 56", "at = addr + idx"]
    renames = {"at_1": "at"}
    placed = _vectorized([], "at", "idx < 4096", renames, lane_body)
    assert placed.count("_cute_load_v16b_if(x.iterator + (k * 56 + ") == 2
    moved = _vectorized([], "at", "idx < 4096", renames, [*lane_body, changed])
    assert "_cute_load_v16b_if" not in moved
    assert "(x.iterator + at).load() if idx < 4096" in moved


def _family_seeds(bound: Any) -> list[helion.Config]:
    """The unrolled masked row family's seeds among the compiler seeds."""
    spec = bound.config_spec
    if CuteUnrolledMaskedRowHeuristic.name not in spec.autotuner_heuristics:
        return []
    with bound.env:
        return unrolled_masked_row_seed_configs(
            bound.env, bound.host_function.device_ir, []
        )


def _layout_of(bound: Any, seed: helion.Config) -> tuple[object, ...]:
    spec = bound.config_spec
    (row,) = [b.block_id for b in bound.env.block_sizes if b.reduction]
    config = seed.config
    return (
        config["block_sizes"],
        spec.num_threads.config_get(config["num_threads"], row, 0),
        spec.cute_vector_widths.config_get(config["cute_vector_widths"], row, 1),
        spec.cute_reduction_reloads.config_get(
            config["cute_reduction_reloads"], row, "auto"
        ),
    )


@helion.kernel(backend="cute", static_shapes=True)
def _select_rows(values: torch.Tensor, enabled: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(values)
    for row in hl.tile(values.size(0)):
        out[row, :] = torch.where(enabled[row][:, None], values[row, :], -1)
    return out


@helion.kernel(backend="cute", static_shapes=True)
def _assign_rows(values: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    for row in hl.tile(values.size(0)):
        out[row, :] = values[row, :]
    return out


_SPELLED_SWEEP = """
{name} = 8 * k
for synthetic_lane_1 in cutlass.range_constexpr(8):
    idx = base + synthetic_lane_1
    v = _helion_persistent_branch_vec_load(
        1, 8, "cutlass.BFloat16", "", x.iterator + {address}, {scalar})
"""


@pytest.mark.parametrize(
    ("address", "mask"),
    [("{name} + idx", None), ("idx", "idx < {name}")],
    ids=["address", "mask"],
)
@pytest.mark.parametrize("between", ["k = k + 1", "pass"])
def test_a_write_to_a_name_that_spells_a_packet_ends_it(
    address: str, mask: str | None, between: str
) -> None:
    # Both sweeps spell the packet by ``8 * k``: they share it unless ``k``
    # changes between them, though neither ``a`` nor ``b`` is written again.
    body: list[ast.stmt] = []
    for name in ("a", "b"):
        at = address.format(name=name)
        load = f"(x.iterator + {at}).load()"
        if mask is not None:
            load += f" if {mask.format(name=name)} else cutlass.BFloat16(0)"
        source = _SPELLED_SWEEP.format(name=name, address=at, scalar=load)
        body += [*ast.parse(source).body, *ast.parse(between).body]
    out = vectorize_branch_local_persistent_fragments(
        body,
        predicated_lanes={"synthetic_lane_1": "idx"},
        integers=frozenset({"k", "base"}),
        indexed_lanes=frozenset({"synthetic_lane_1"}),
    )
    code = "\n".join(map(ast.unparse, out))
    packets = re.findall(r"_persistent_branch_vec_\d+ = ", code)
    assert len(packets) == (1 if between == "pass" else 2), code
    assert ".load()" not in code


@pytest.mark.parametrize("between", ["keep = not keep", "pass"])
def test_a_write_to_a_packets_guard_ends_it(between: str) -> None:
    # Without ``cute_indexed_packets`` too: the zeros of a packet that ``keep``
    # masked off are not the elements of the next sweep.
    load = "(x.iterator + idx).load() if keep else cutlass.BFloat16(0)"
    sweep = _SPELLED_SWEEP.format(name="a", address="idx", scalar=load)
    out = vectorize_branch_local_persistent_fragments(
        ast.parse(f"{sweep}{between}{sweep}").body,
        predicated_lanes={"synthetic_lane_1": "idx"},
        integers=frozenset({"k", "base"}),
    )
    code = "\n".join(map(ast.unparse, out))
    packets = re.findall(r"_persistent_branch_vec_\d+ = ", code)
    assert len(packets) == (1 if between == "pass" else 2), code


def test_short_pointwise_rows_use_only_the_live_packets() -> None:
    args = (torch.empty(257, 10, dtype=torch.int64), torch.empty(257, dtype=torch.bool))
    bound = cpu_bind(_select_rows, args)
    (seed,) = _family_seeds(bound)
    code = bound.to_code(seed)
    # Five pairs cover ten values. No reduction needs a power-of-two subgroup.
    assert "block=(5, 16, 1)" in code
    assert "_cute_store_u64_vec" in code
    # A user-supplied destination keeps scalar stores, even when aligned.
    output = cpu_bind(_assign_rows, (args[0], torch.empty_like(args[0])))
    assert "_cute_store_u64_vec" not in output.to_code(seed)


def test_an_odd_row_keeps_the_last_scalar() -> None:
    args = (torch.empty(127, 7, dtype=torch.int64), torch.empty(127, dtype=torch.bool))
    bound = cpu_bind(_select_rows, args)
    code = bound.to_code(_normalized(bound, _config(4, 2)))
    assert "_cute_store_u64_vec" not in code


@helion.kernel(backend="cute", static_shapes=True)
def _scale_rows(values: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(values)
    for row in hl.tile(values.size(0)):
        out[row, :] = values[row, :] * scales[row][:, None]
    return out


@helion.kernel(backend="cute", static_shapes=True)
def _scale_view(storage: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    width = (storage.size(0) - 5) // 256
    values = storage.as_strided((256, width), (width, 1), 5)
    out = torch.empty_like(values)
    for row in hl.tile(values.size(0)):
        out[row, :] = values[row, :] * scales[row][:, None]
    return out


@helion.kernel(backend="cute", static_shapes=True)
def _conditional_scale_view(
    storage: torch.Tensor, scales: torch.Tensor
) -> torch.Tensor:
    values = storage.as_strided((256, 12), (12, 1), 5)
    out = torch.zeros_like(values)
    for row in hl.tile(values.size(0)):
        if row.block_size > 8:
            out[row, :] = values[row, :] * scales[row][:, None]
    return out


@helion.kernel(backend="cute", static_shapes=True)
def _scale_by_scalar_view(values: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    scale = scales.view(())
    out = torch.empty_like(values)
    for row in hl.tile(values.size(0)):
        out[row, :] = values[row, :] * scale[()]
    return out


def test_short_row_seed_checks_scalar_views_with_a_host_function() -> None:
    bound = cpu_bind(_scale_by_scalar_view, (torch.empty(256, 12), torch.empty(1)))
    assert not _family_seeds(bound)


@pytest.mark.parametrize("width", [10, 12])
def test_pointwise_packets_need_a_direct_runtime_base(width: int) -> None:
    # Ten columns group pairs of rows. Twelve uses a subwarp per row.
    matrix = torch.empty(256, width)
    scale = torch.empty(256)
    bound = cpu_bind(_scale_rows, (matrix, scale))
    (seed,) = _family_seeds(bound)
    marker = "packet_base" if width == 10 else "_cute_load_v16b_if("
    assert marker in bound.to_code(seed)
    bound.config_spec.unversioned_aot_owner = True
    assert bound.config_spec.unversioned_aot_code
    assert marker not in bound.to_code(seed)
    assert not _family_seeds(bound)
    # The argument starts three elements into its allocation. The absolute
    # offset is five, not eight, so the wrapper's view is four bytes off.
    offset_input = torch.empty(256 * width + 8)[3:]
    other = cpu_bind(_scale_view, (offset_input, scale))
    assert marker not in other.to_code(seed)
    assert not _family_seeds(other)
    if width == 12:
        nested = cpu_bind(_conditional_scale_view, (offset_input, scale))
        explicit = helion.Config(
            block_sizes=[32], num_threads=[32, 4], cute_vector_widths=[4, 1]
        )
        assert marker not in nested.to_code(explicit)
        assert not _family_seeds(nested)


def test_broadcast_row_packets_require_a_complete_contiguous_tile() -> None:
    matrix = torch.empty(256, 10)
    side = torch.empty(256)
    bound = cpu_bind(_scale_rows, (matrix, side))
    (seed,) = _family_seeds(bound)
    code = bound.to_code(seed)
    assert "packet_base" in code
    assert "_cute_store_u32" in code
    flags = cpu_bind(_select_rows, (matrix, torch.empty(256, dtype=torch.bool)))
    assert "packet_base" in flags.to_code(seed)
    # Grouping several rows into one vector walk must not copy a gap, assume
    # a hidden view's alignment, or round the last tile up into another row.
    for value in (
        torch.empty(256, 20)[:, ::2],
        torch.empty(256 * 10 + 1)[1:].view(256, 10),
        matrix[:-1],
    ):
        other = cpu_bind(_scale_rows, (value, side[: value.size(0)]))
        assert "packet_base" not in other.to_code(seed)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="runs the kernel")
def test_cross_row_packets_use_each_lanes_own_row() -> None:
    values = torch.arange(256 * 10, device=DEVICE, dtype=torch.float32).view(256, 10)
    values[::2, 9] = -0.0
    side = torch.arange(256, device=DEVICE, dtype=torch.float32)
    enabled = side % 2 == 0
    for kernel, vector, expected in (
        (_select_rows, enabled, torch.where(enabled[:, None], values, -1)),
        (_scale_rows, side, values * side[:, None]),
    ):
        bound = kernel.bind((values, vector))
        (seed,) = _family_seeds(bound)
        bound.set_config(seed)
        result = bound(values, vector)
        assert torch.equal(result.view(torch.int32), expected.view(torch.int32))


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="runs the kernel")
@pytest.mark.parametrize("width", [8, 10])
def test_short_pointwise_rows_preserve_high_bits_and_the_last_row(width: int) -> None:
    values = torch.arange(257 * width, device=DEVICE, dtype=torch.int64).view(
        257, width
    )
    values += 2**45
    enabled = torch.arange(257, device=DEVICE) % 3 != 0
    bound = _select_rows.bind((values, enabled))
    (seed,) = _family_seeds(bound)
    bound.set_config(seed)
    assert torch.equal(
        bound(values, enabled), torch.where(enabled[:, None], values, -1)
    )


def test_a_wide_padded_row_gets_the_unrolled_seeds_after_the_others() -> None:
    # 256 threads at a packet, half a packet and scalar lanes, persistent,
    # with register reloads (the running mean is written back in place);
    # appended after every older seed, so the default and the first seeds
    # stay as they were.
    x = torch.randn(4 * 2 * 784).to(torch.bfloat16)
    args = (x, torch.randn(2), torch.empty(2), torch.empty_like(x))
    bound = cpu_bind(_bn_train_wide, args)
    seeds = _family_seeds(bound)
    assert [_layout_of(bound, seed) for seed in seeds] == [
        ([1], 256, 8, "register"),
        ([1], 256, 4, "register"),
        ([1], 256, 1, "register"),
    ]
    spec = bound.config_spec
    assert spec.compiler_seed_configs[-len(seeds) :] == seeds
    generation = spec.create_config_generation()
    for seed in seeds:
        normalized = spec.normalized_config(seed)
        assert normalized.config["reduction_loops"] == [None]
        assert spec.normalized_config(normalized) == normalized
        # The seed transfers to the flat search space with its layout.
        _flat, canonical = generation.canonicalize_flat(generation.flatten(seed))
        assert _layout_of(bound, canonical) == _layout_of(bound, seed)
        assert canonical.config["reduction_loops"] == [None]


@pytest.mark.parametrize(
    ("width", "vecs"),
    [
        # A packet of bf16 loads, and one of the fp32 values they become.
        (192, (8, 4)),
        # 48 elements at 8 or 4 would leave most of the warp without a chunk.
        (48, (2,)),
    ],
)
def test_a_short_padded_row_gets_one_warp_rows(
    width: int, vecs: tuple[int, ...]
) -> None:
    # Chunks on each thread of a warp, four rows per CTA on four warps.
    bound, _args = _rms_bound(width)
    seeds = _family_seeds(bound)
    assert [_layout_of(bound, seed) for seed in seeds] == [
        ([4], 32, vec, "register") for vec in vecs
    ]
    code = bound.to_code(bound.config_spec.normalized_config(seeds[0]))
    assert "block=(32, 4, 1)" in code
    assert set(_lane_loops(code)) == {f"cutlass.range_constexpr({vecs[0]})"}


def test_a_full_row_below_the_occupancy_floor_gets_one_warp_rows() -> None:
    # 768,000 rows of 256: the floor of the outer axis is above one row, so
    # the older row families decline the kernel.  On [4, 128, 256] they seed it.
    for batch, layouts in (
        (6000, [([1, 4], 32, 8, "register"), ([1, 4], 32, 4, "register")]),
        (4, []),
    ):
        x = torch.empty(1, dtype=torch.bfloat16).expand(batch, 128, 256)
        weight = torch.empty(256, dtype=x.dtype)
        bound = cpu_bind(_rows_of_two_tile_axes, (x, weight))
        seeds = bound.config_spec.compiler_seed_configs
        assert seeds
        family = [seed for seed in seeds if seed in _family_seeds(bound)]
        assert [_layout_of(bound, seed) for seed in family] == layouts


@helion.kernel(backend="cute", static_shapes=True)
def _scanned_rows(x: torch.Tensor, out: torch.Tensor) -> None:
    for tile_b, tile_s in hl.tile([x.size(0), x.size(1)]):
        row = x[tile_b, tile_s, :].to(torch.float32)
        out[tile_b, tile_s, :] = hl.associative_scan(torch.maximum, row, dim=-1)


@helion.kernel(backend="cute", static_shapes=True)
def _rows_of_two_loops(x: torch.Tensor, out0: torch.Tensor, out1: torch.Tensor) -> None:
    for tile_b, tile_s in hl.tile([x.size(0), x.size(1)]):
        out0[tile_b, tile_s] = x[tile_b, tile_s, :].to(torch.float32).sum(-1)
    for tile_b, tile_s in hl.tile([x.size(0), x.size(1)]):
        out1[tile_b, tile_s] = x[tile_b, tile_s, :].to(torch.float32).amax(-1)


@pytest.mark.parametrize(
    ("kernel", "outputs"),
    [(_scanned_rows, [(6000, 128, 256)]), (_rows_of_two_loops, [(6000, 128)] * 2)],
)
def test_a_full_row_whose_emitter_keeps_its_layout_gets_no_seed(
    kernel: helion.Kernel, outputs: list[tuple[int, ...]]
) -> None:
    # row_keeps_requested_threads turns a scanned row and a kernel of several
    # root loops away, as it does for a padded row.
    x = torch.empty(1, dtype=torch.bfloat16).expand(6000, 128, 256)
    args = (x, *(torch.empty(1).expand(shape) for shape in outputs))
    assert _family_seeds(cpu_bind(kernel, args)) == []


def test_a_tile_a_fused_lowering_pins_gets_no_row_seed(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # Flash attention's backward takes 128 x 128 tiles only: a seed of one row
    # per CTA would normalize onto them, warning of a config nobody provided.
    q, k, v, o, do = (
        torch.empty(1, 2, 256, 64, dtype=torch.bfloat16) for _ in range(5)
    )
    lse, delta = (torch.empty(1, 2, 256) for _ in range(2))
    fn = import_example("attention").attention_backward.fn
    kernel = helion.kernel(fn, backend="cute", static_shapes=True)
    with tcgen05_target(), caplog.at_level(logging.WARNING):
        bound = cpu_bind(kernel, (q, k, v, o, lse, do, delta, 0.125))
        spec = bound.config_spec
        assert [item.structural_pin for item in spec.block_sizes] == [128, 128]
        assert not _family_seeds(bound)
    assert not [r for r in caplog.records if "normalized onto" in r.getMessage()]


def test_a_row_past_256_threads_takes_the_fewest_whole_warps_that_fit() -> None:
    # 12544 elements hold 56, 52 and 49 lanes per thread on 256 threads at
    # V = 8, 4 and 1; 512 threads hold 32, 28 and 25.
    bound, _args = _rms_bound(12544)
    seeds = _family_seeds(bound)
    assert [_layout_of(bound, seed) for seed in seeds] == [
        ([1], 512, 8, "register"),
        ([1], 512, 4, "register"),
        ([1], 512, 1, "register"),
    ]
    for seed in seeds:
        assert bound.config_spec.normalized_config(seed).config["reduction_loops"] == [
            None
        ]


@pytest.mark.parametrize(
    ("width", "reason"),
    [
        (1024, "an unmasked row keeps its layouts"),
        (40000, "more than 32 lanes per thread at every seeded layout: it rolls"),
        # 32 lanes on 1024 threads would spill out of 64 registers per thread.
        (32128, "more than 32 lanes per thread on 512 threads"),
        (24, "fewer chunks than half a warp at every seeded width"),
    ],
)
def test_rows_outside_the_layout_get_no_seed(width: int, reason: str) -> None:
    bound, _args = _rms_bound(width)
    assert not _family_seeds(bound), reason
    assert (
        CuteUnrolledMaskedRowHeuristic.name
        not in bound.config_spec.autotuner_heuristics
    )


@pytest.mark.parametrize(
    ("width", "layouts"),
    [
        # The unpadded seeds hold this row persistent, 96 threads of 8 or 192
        # of 4, and are preferred: the masked seeds of a 768-wide LayerNorm
        # ran 51.9 to 54.8 us against 38.6 unpadded (7b097b88, GB300).
        (768, []),
        # 320 threads of a packet cover this row too, but no seed holds it
        # unpadded (its unpadded config rolls at the reduction thread cap):
        # the masked seeds are its only persistent ones.
        (
            2560,
            [
                ([1], 256, 8, "register"),
                ([1], 256, 4, "register"),
                ([1], 256, 1, "register"),
            ],
        ),
    ],
)
@without_wide_row_reload_seed()
def test_the_unpadded_seeds_are_preferred_to_the_masked_ones(
    width: int, layouts: list[tuple[object, ...]]
) -> None:
    bound, _args = _rms_bound(width)
    spec = bound.config_spec
    (row,) = [b.block_id for b in bound.env.block_sizes if b.reduction]
    unpadded = [
        spec.num_threads.config_get(seed.config["num_threads"], row, 0)
        for seed in spec.compiler_seed_configs
        if seed.config.get("cute_unpadded_rows") is True
        and seed.config.get("reduction_loops") == [None]
    ]
    assert (96 in unpadded) == (not layouts)
    assert (CuteUnrolledMaskedRowHeuristic.name in spec.autotuner_heuristics) == (
        bool(layouts)
    )
    if layouts:
        seeds = _family_seeds(bound)
        assert [_layout_of(bound, seed) for seed in seeds] == layouts
        assert spec.compiler_seed_configs[-len(seeds) :] == seeds


@helion.kernel(backend="cute", static_shapes=True)
def _rows_of_two_tile_axes(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile_b, tile_s in hl.tile([x.size(0), x.size(1)]):
        row = x[tile_b, tile_s, :].to(torch.float32)
        rms = torch.rsqrt(torch.mean(row * row, -1, keepdim=True) + 1e-6)
        out[tile_b, tile_s, :] = (row * rms * w[None, None, :].to(torch.float32)).to(
            x.dtype
        )
    return out


def test_a_row_no_seed_holds_unpadded_keeps_its_masked_seeds() -> None:
    # 96 threads of 8 would cover these 768-wide rows unpadded, but beside
    # two tile axes the unpadded family seeds none (it seeds a lone tile
    # axis), so the masked seeds stay, after the others.
    x = torch.empty(4, 8, 768, dtype=torch.bfloat16)
    bound = cpu_bind(_rows_of_two_tile_axes, (x, torch.empty(768, dtype=x.dtype)))
    spec = bound.config_spec
    assert not any(
        seed.config.get("cute_unpadded_rows") for seed in spec.compiler_seed_configs
    )
    seeds = _family_seeds(bound)
    assert [_layout_of(bound, seed) for seed in seeds] == [
        ([1, 1], 256, 4, "register"),
        ([1, 1], 256, 1, "register"),
        ([1, 4], 32, 8, "register"),
        ([1, 4], 32, 4, "register"),
    ]
    assert spec.compiler_seed_configs[-len(seeds) :] == seeds


@pytest.mark.parametrize(
    ("extent", "unmasked", "masked"),
    [
        (6272, True, True),
        (8191, True, True),
        (8193, False, True),
        (12544, False, True),
        (16385, False, False),
        (2048, True, True),
        (4096, False, True),
        (8192, False, True),
        (16384, False, True),
        (32768, False, False),
    ],
)
def test_a_persistent_reduction_fits_the_wide_row_threads_of_32_lanes(
    extent: int, unmasked: bool, masked: bool
) -> None:
    # helion.inductor holds a factory rdim in one block only where the
    # backend prefers it (HelionScheduling.rolls_factory_rdim).  On CuTe, an
    # unmasked row that fits the seeds' first wide-row thread count, 256
    # threads of at most 32 lanes (the rdim of 12544 would take 512-thread
    # CTAs, which ran behind the loop); a row with masked parts on 512, its
    # loop loading every element of every part behind its mask.  A power of
    # two, which no reduction loop rolls, holds the same lane budget with
    # masked parts, and the default's padded bound (2048) without.
    backend = CuteBackend()
    assert backend.prefers_persistent_padded_reduction(extent, masked=False) is unmasked
    assert backend.prefers_persistent_padded_reduction(extent, masked=True) is masked


@pytest.mark.parametrize(
    ("extent", "masked", "run", "fits"),
    [
        (1568, False, 0, True),
        (1568, True, 0, False),
        (2049, False, 0, False),
        (6272, False, 196, False),
        (6144, False, 64, False),
        (4704, False, 49, True),
        (4704, True, 49, True),
        (12544, False, 49, False),
        (2048, False, 2048, False),
        (2048, False, 1, False),
    ],
)
def test_a_row_read_late_keeps_the_default_padded_block_over_even_runs(
    extent: int, masked: bool, run: int, fits: bool
) -> None:
    # A row that reads a tensor only after its reductions (a residual;
    # HelionScheduling.late_reads) in runs of an even length, or of an
    # unknown one (0), keeps the default rule: one block of at most 2048
    # padded elements without masked parts, the loop past it; so does one
    # over a power of two, whatever its runs, which the default never
    # measured as one block and loops. Over runs of an odd length (a
    # [96, 160, 7, 7] BatchNorm's 49) a padded row takes CuTe's own bound, as
    # a row without a late read does: 32 lanes on each of 256 threads, or of
    # 512 for a row with masked parts.
    backend = CuteBackend()
    assert (
        backend.prefers_persistent_padded_reduction(
            extent, masked=masked, late_reads=1, run=run
        )
        is fits
    )


def test_unmasked_rows_keep_their_layouts() -> None:
    # A power-of-two row is unmasked: several vectors per thread past one
    # warp still fold to a warp where it holds them as whole vectors, and one
    # vector per thread keeps its warps.
    bound, _args = _rms_bound(1024)
    folded = bound.to_code(_rms_config(bound, 64, 8))
    assert "block=(32, 1, 1)" in folded
    assert set(_lane_loops(folded)) == {"cutlass.range_constexpr(32)"}
    vector = bound.to_code(_rms_config(bound, 128, 8))
    assert "block=(128, 1, 1)" in vector
    assert set(_lane_loops(vector)) == {"cutlass.range_constexpr(8)"}
    assert "_cute_load_v16b_if" not in folded + vector


def _bn_reference(
    x: torch.Tensor, running_mean: torch.Tensor, running_var: torch.Tensor
) -> tuple[torch.Tensor, ...]:
    rows = x.float().view(_N, _C, _HW).permute(1, 0, 2).reshape(_C, _NHW)
    mean = rows.mean(-1)
    var = rows.var(-1, unbiased=False)
    rstd = torch.rsqrt(var + 1e-5)
    y = ((rows - mean[:, None]) * rstd[:, None]).to(torch.bfloat16)
    y = y.view(_C, _N, _HW).permute(1, 0, 2).reshape(-1)
    return (
        running_mean * 0.9 + mean * 0.1,
        running_var * 0.9 + var * (_NHW / (_NHW - 1)) * 0.1,
        mean,
        rstd,
        y,
    )


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="runs the kernel")
@pytest.mark.parametrize(
    "config",
    [_config(64, 8), _config(128, 1), _config(32, 8)],
    ids=["two_warps_v8", "four_warps_scalar", "one_warp_v8"],
)
def test_unrolled_rows_match_eager_and_repeat_bitwise(config: dict) -> None:
    torch.manual_seed(0)
    args = _bn_args(DEVICE)
    expected = _bn_reference(*args[:3])
    bound = _bn_train.bind(args)
    compiled = bound.compile_config(_normalized(bound, config))
    results = []
    for _ in range(3):
        trial = [a.clone() for a in args]
        compiled(*trial)
        results.append(trial)
    for other in results[1:]:
        assert all(starmap(torch.equal, zip(results[0], other, strict=True)))
    _x, running_mean, running_var, mean, rstd, y = results[0]
    for got, want in zip(
        (running_mean, running_var, mean, rstd), expected[:4], strict=True
    ):
        torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(y.float(), expected[4].float(), rtol=1e-2, atol=1e-2)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="runs the kernel")
@pytest.mark.parametrize("threads", [128, 64])
def test_a_power_of_two_cat_row_matches_eager_and_repeats_bitwise(threads: int) -> None:
    torch.manual_seed(0)
    args = _cat_pow2_args(DEVICE)
    x = torch.cat([part.float().view(16, 2, 64) for part in args[:2]], 1)
    rows = x.permute(1, 0, 2).reshape(_C, 1024)
    mean = rows.mean(-1)
    rstd = torch.rsqrt(rows.var(-1, unbiased=False) + 1e-5)
    y = ((rows - mean[:, None]) * rstd[:, None]).to(torch.bfloat16)
    bound = _cat_bn_pow2.bind(args)
    compiled = bound.compile_config(_normalized(bound, _config(threads, 8)))
    results = []
    for _ in range(2):
        trial = [a.clone() for a in args]
        compiled(*trial)
        results.append(trial)
    assert all(starmap(torch.equal, zip(results[0], results[1], strict=True)))
    trial = results[0]
    torch.testing.assert_close(trial[2], mean, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(trial[3], rstd, rtol=1e-5, atol=1e-5)
    got = trial[4].float().view(16, _C, 64).permute(1, 0, 2).reshape(_C, 1024)
    torch.testing.assert_close(got, y.float(), rtol=1e-2, atol=1e-2)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="runs the kernel")
def test_a_residual_row_matches_eager() -> None:
    torch.manual_seed(0)
    args = _residual_args(DEVICE)
    x, residual, running_mean = args[:3]
    rows = x.float().view(_N, _C, _HW).permute(1, 0, 2).reshape(_C, _NHW)
    res = residual.float().view(_N, _C, _HW).permute(1, 0, 2).reshape(_C, _NHW)
    mean = rows.mean(-1)
    rstd = torch.rsqrt(rows.var(-1, unbiased=False) + 1e-5)
    y = ((rows - mean[:, None]) * rstd[:, None] + res).to(torch.bfloat16)
    bound = _bn_residual.bind(args)
    compiled = bound.compile_config(_normalized(bound, _config(64, 8)))
    trial = [a.clone() for a in args]
    compiled(*trial)
    torch.testing.assert_close(trial[2], running_mean * 0.9 + mean * 0.1)
    torch.testing.assert_close(trial[3], mean, rtol=1e-5, atol=1e-5)
    got = trial[4].float().view(_N, _C, _HW).permute(1, 0, 2).reshape(_C, _NHW)
    torch.testing.assert_close(got, y.float(), rtol=1e-2, atol=1e-2)


def test_a_padded_row_that_normalization_rolls_gets_no_seed() -> None:
    # An argmax keeps its combine within a warp, so normalization rolls its
    # 3136-wide row on any threads (cute_config_forms_unrolled_masked_row
    # declines it).  Without the family's check of the normalized config it
    # would add three seeds (256 threads at V = 8, 4 and 1), each normalizing
    # to the row's loop of 32.
    kernel = helion.kernel(backend="cute", static_shapes=True)(argmax_rows)
    bound = cpu_bind(kernel, (torch.empty(64, 3136, dtype=torch.bfloat16),))
    spec = bound.config_spec
    assert not any(
        seed.config.get("reduction_loops") == [None]
        and spec.normalized_config(seed).config["reduction_loops"] != [None]
        for seed in spec.compiler_seed_configs
    )
    assert CuteUnrolledMaskedRowHeuristic.name not in spec.autotuner_heuristics


def _expr(source: str) -> ast.expr:
    return ast.parse(source, mode="eval").body


@pytest.mark.parametrize(
    ("source", "form"),
    [
        # The lane's index negated, and a negated form that is none.
        ("-i", (-1, 0, 8)),
        ("-(i * i)", None),
        # Any call but the integer casts and the Python remainder.
        ("abs(i)", None),
        # A cast wraps where an aligned chunk begins, inside another one.
        ("cutlass.Int32(i + 8)", (1, 0, 8)),
        ("cutlass.Int32(i + 2147483641)", None),
        ("8 * cutlass.Int32(i + n) - 7 * i", None),
        # A product of two lane-dependent factors, or by an unknown scale.
        ("i * i", None),
        ("i * n", None),
        # A product of known residues.
        ("3 * 5", (0, 7, 8)),
        # A remainder of a chunk value by a multiple of the width keeps its
        # residue, by another divisor loses it; of a scaled index, no form.
        ("_cute_python_mod(24, 16)", (0, 0, 8)),
        ("_cute_python_mod(24, 12)", (0, 0, 4)),
        ("_cute_python_mod(2 * i, 16)", None),
        # A quotient of the index by a multiple of the width is one value per
        # chunk; by another divisor, of a scaled index or by another operator
        # it is no form.
        ("i // 16", (0, 0, 1)),
        ("i // 12", None),
        ("(2 * i) // 16", None),
        ("i << 1", None),
        # A cycle of definitions is cut off.
        ("a", None),
    ],
    ids=[
        "negated",
        "negated-none",
        "other-call",
        "cast-aligned",
        "cast-unaligned",
        "cast-unknown",
        "two-varying",
        "unknown-scale",
        "known-residues",
        "remainder-multiple",
        "remainder-other",
        "remainder-scaled",
        "quotient-multiple",
        "quotient-other",
        "quotient-scaled",
        "other-operator",
        "cycle",
    ],
)
def test_chunk_lane_forms(source: str, form: tuple[int, int, int] | None) -> None:
    definitions = {"a": _expr("b + i"), "b": _expr("a")}
    chunk = LaneChunk("i", 8, definitions, indexed=True)
    assert lane_form(_expr(source), chunk) == form


def test_chunk_constants_and_reads_stop_at_a_cycle() -> None:
    cycle = {"a": _expr("b"), "b": _expr("a")}
    assert chunk_constant(_expr("a"), cycle) is None
    # Through a cycle, the name may be read: the conservative answer.
    assert reads_name(_expr("a"), "i", cycle)


@pytest.mark.parametrize(
    ("source", "uniform"),
    [
        ("i < 16", True),
        ("16 > i", True),
        ("i <= 16", False),
        ("i == 16", False),
        ("i < 16 < 32", False),
    ],
    ids=["below", "bound-left", "inclusive", "equality", "chained"],
)
def test_chunk_uniform_compares(source: str, uniform: bool) -> None:
    node = _expr(source)
    assert isinstance(node, ast.Compare)
    assert chunk_uniform_compare(node, LaneChunk("i", 8)) is uniform


# The sum wraps in the last lane, ahead of the 64-bit difference.
_LATE_WRAP = "(i + 2147483641) - cutlass.Int64(i)"


@pytest.mark.parametrize("call", ["abs", "cutlass.Int64", "cutlass.Uint64"])
def test_a_call_does_not_hide_a_wrap_between_lanes(call: str) -> None:
    # 2147483641 in lanes 0 to 6, and -2147483655 or what the call makes of it in
    # lane 7.
    node = _expr(f"{call}({_LATE_WRAP}) != 2147483641")
    assert isinstance(node, ast.Compare)
    assert not chunk_uniform_compare(node, LaneChunk("i", 8, indexed=True))
    # One value where nothing wraps.
    node = _expr(f"{call}((i + 8) - i) != 8")
    assert isinstance(node, ast.Compare)
    assert chunk_uniform_compare(node, LaneChunk("i", 8, indexed=True, high=1007))


@pytest.mark.parametrize(
    ("compare", "one_value"),
    [
        ("i - 8 < cutlass.Uint32(8 * n)", True),
        ("i - 3 < cutlass.Uint32(8 * n + 5)", False),
        # Nothing says that ``n`` is signed.
        ("8 * n + 5 > i - 3", False),
        ("i - 3 < 61", True),
        ("cutlass.Uint64(i) - 3 < 61", False),
    ],
)
def test_an_unsigned_side_makes_a_comparison_unsigned(
    compare: str, one_value: bool
) -> None:
    # ``i - 3`` is -3 in the first lane: 2**32 - 3 beside an unsigned bound.
    node = _expr(compare)
    assert isinstance(node, ast.Compare)
    lane = _CuteLaneIndexFacts(
        "i",
        "base",
        "lane",
        8,
        True,
        integer_vars=frozenset({"n"}),
        indexed=True,
        index_range=(0, 263),
    )
    assert (
        _cute_lane_uniform_compare(
            node.left, type(node.ops[0]), node.comparators[0], lane
        )
        is one_value
    )


@pytest.mark.parametrize(
    ("source", "high", "wraps"),
    [
        # The index, and sums that step from a multiple of the width.
        ("i", 2147483647, False),
        ("i + 2147483640", 2147483647, False),
        ("i + n", 2147483647, True),
        # A literal off the grid: only a short loop keeps it in 32 bits.
        ("i + 3", 1007, False),
        ("i + 3", 2147483647, True),
        ("i - 3", 2147483647, False),
        ("i + 2147483641", 1007, True),
        ("operator.add(i, 2147483641)", 1007, True),
        ("3 * i", 1007, False),
        ("3 * i", 2147483647, True),
        # A 32-bit cast wraps an aligned sum as a whole again, a 64-bit one
        # keeps the wrap of the part it widens.
        ("cutlass.Int32(i + 2147483641 - 1)", 1007, False),
        ("cutlass.Int64(i + 2147483641 - 1)", 1007, True),
        # Two parts that cancel leave the wrap of either.
        ("i + 2147483641 - i", 1007, True),
        ("i - i", 2147483647, False),
        # A quotient of a value that wraps for the chunk as a whole, and one by
        # a divisor that wraps inside it, although the index cancels in it.
        ("(i + 2147483640) // 16", 1007, False),
        ("q // (i + 2147483641 + q - i)", 1007, True),
        # A cast to 32 bits of a 64-bit index wraps too.
        ("cutlass.Int32(i - 3)", 2147483647, False),
        ("cutlass.Int32(i - 3)", 1 << 40, True),
        ("a", 1007, True),
    ],
)
def test_wraps_between_lanes(source: str, high: int, wraps: bool) -> None:
    integers = frozenset({"q"})
    chunk = LaneChunk("i", 8, {"a": _expr("a")}, integers=integers, low=0, high=high)
    assert wraps_between_lanes(_expr(source), chunk) is wraps


def test_a_wrap_inside_a_chunk_ends_the_forms_that_read_the_value() -> None:
    # The index's form is that of its low 32 bits, the quotient's of its value.
    chunk = LaneChunk("i", 8, integers=frozenset({"q"}), low=0)
    split = "(i + 2147483641) + 8 * q - 1"
    assert lane_form(_expr(split), chunk) == (1, 0, 8)
    assert lane_form(_expr(f"({split}) // 16"), chunk) is None
    assert lane_form(_expr(f"_cute_python_mod({split}, 16)"), chunk) is None
    node = _expr(f"{split} < 0")
    assert isinstance(node, ast.Compare)
    assert not chunk_uniform_compare(node, chunk)


def test_a_sum_that_wraps_is_no_nonnegative_dividend() -> None:
    # CuTe's ``%`` of a negative value is not the floor remainder.
    for high, form in ((1007, (1, 0, 8)), (2147483647, None)):
        chunk = LaneChunk("i", 8, nonnegative=True, low=0, high=high, kind="tile")
        assert lane_form(_expr("(i + 8) % 32"), chunk) == form


# One flat index loads and stores a row of 672 elements.  Each kernel below
# computes it another way; the value stored at a position is a function of the
# position, as two lanes may store at one.


@helion.kernel(backend="cute", static_shapes=True)
def _index_moved_by_a_loop(
    x: torch.Tensor, w: torch.Tensor, move: int, total: torch.Tensor, y: torch.Tensor
) -> None:
    for tile_c in hl.tile(4):
        r = hl.arange(hl.zeros([tile_c, 672]).size(1))
        index = 672 * tile_c.index[:, None] + r
        for _step in range(3):
            index = index + 8
        total[tile_c] = torch.sum(x[index].to(torch.float32), -1)
        y[index] = (index % 5 + 1).to(y.dtype)


@helion.kernel(backend="cute", static_shapes=True)
def _index_moved_by_a_branch(
    x: torch.Tensor, w: torch.Tensor, move: int, total: torch.Tensor, y: torch.Tensor
) -> None:
    for tile_c in hl.tile(4):
        r = hl.arange(hl.zeros([tile_c, 672]).size(1))
        index = 672 * tile_c.index[:, None] + r
        if move > 0:
            index = index + 8
        total[tile_c] = torch.sum(x[index].to(torch.float32), -1)
        y[index] = (index % 5 + 1).to(y.dtype)


@helion.kernel(backend="cute", static_shapes=True)
def _start_moved_by_a_loop(
    x: torch.Tensor, w: torch.Tensor, move: int, total: torch.Tensor, y: torch.Tensor
) -> None:
    for tile_c in hl.tile(4):
        r = hl.arange(hl.zeros([tile_c, 672]).size(1))
        start = 672 * tile_c.index
        for _step in range(3):
            start = start + 1
        index = start[:, None] + r
        total[tile_c] = torch.sum(x[index].to(torch.float32), -1)
        y[index] = (index % 5 + 1).to(y.dtype)


@helion.kernel(backend="cute", static_shapes=True)
def _start_moved_by_a_branch(
    x: torch.Tensor, w: torch.Tensor, move: int, total: torch.Tensor, y: torch.Tensor
) -> None:
    for tile_c in hl.tile(4):
        r = hl.arange(hl.zeros([tile_c, 672]).size(1))
        start = 672 * tile_c.index
        if move > 0:
            start = start + 1
        index = start[:, None] + r
        total[tile_c] = torch.sum(x[index].to(torch.float32), -1)
        y[index] = (index % 5 + 1).to(y.dtype)


@helion.kernel(backend="cute", static_shapes=True)
def _start_moved_by_whole_packets(
    x: torch.Tensor, w: torch.Tensor, move: int, total: torch.Tensor, y: torch.Tensor
) -> None:
    for tile_c in hl.tile(4):
        r = hl.arange(hl.zeros([tile_c, 672]).size(1))
        start = 672 * tile_c.index
        for _step in range(3):
            start = start + 8
        index = start[:, None] + r
        total[tile_c] = torch.sum(x[index].to(torch.float32), -1)
        y[index] = (index % 5 + 1).to(y.dtype)


@helion.kernel(backend="cute", static_shapes=True)
def _index_from_two_arms(
    x: torch.Tensor, w: torch.Tensor, move: int, total: torch.Tensor, y: torch.Tensor
) -> None:
    for tile_c in hl.tile(4):
        r = hl.arange(hl.zeros([tile_c, 672]).size(1))
        if move > 0:
            chunk = r % 2
        else:
            chunk = r % 3
        index = 672 * tile_c.index[:, None] + chunk * 8 + r
        total[tile_c] = torch.sum(x[index].to(torch.float32), -1)
        y[index] = (index % 5 + 1).to(y.dtype)


@helion.kernel(backend="cute", static_shapes=True)
def _index_rounded_to_fp16(
    x: torch.Tensor, w: torch.Tensor, move: int, total: torch.Tensor, y: torch.Tensor
) -> None:
    for tile_c in hl.tile(4):
        r = hl.arange(hl.zeros([tile_c, 672]).size(1))
        index = (672 * tile_c.index[:, None] + r).to(torch.float16).to(torch.int32)
        total[tile_c] = torch.sum(x[index].to(torch.float32), -1)
        y[index] = (index % 5 + 1).to(y.dtype)


@helion.kernel(backend="cute", static_shapes=True)
def _start_from_a_float(
    x: torch.Tensor, w: torch.Tensor, move: int, total: torch.Tensor, y: torch.Tensor
) -> None:
    for tile_c in hl.tile(4):
        r = hl.arange(hl.zeros([tile_c, 672]).size(1))
        index = (w[tile_c] * 672).to(torch.int64)[:, None] + r
        total[tile_c] = torch.sum(x[index].to(torch.float32), -1)
        y[index] = (index % 5 + 1).to(y.dtype)


@helion.kernel(backend="cute", static_shapes=True)
def _start_from_a_bool(
    x: torch.Tensor, w: torch.Tensor, move: int, total: torch.Tensor, y: torch.Tensor
) -> None:
    for tile_c in hl.tile(4):
        r = hl.arange(hl.zeros([tile_c, 672]).size(1))
        index = (672 * tile_c.index).to(torch.bool).to(torch.int64)[:, None] + r
        total[tile_c] = torch.sum(x[index].to(torch.float32), -1)
        y[index] = (index % 5 + 1).to(y.dtype)


@helion.kernel(backend="cute", static_shapes=True)
def _row_number_moved_by_a_loop(
    x: torch.Tensor, w: torch.Tensor, move: int, total: torch.Tensor, y: torch.Tensor
) -> None:
    for tile_c in hl.tile(4):
        r = hl.arange(hl.zeros([tile_c, 672]).size(1))
        row = tile_c.index + 0
        for _step in range(3):
            row = 3 - row
        index = row[:, None] * 672 + r
        total[tile_c] = torch.sum(x[index].to(torch.float32), -1)
        y[index] = (index % 5 + 1).to(y.dtype)


@helion.kernel(backend="cute", static_shapes=True)
def _row_number_from_a_float(
    x: torch.Tensor, w: torch.Tensor, move: int, total: torch.Tensor, y: torch.Tensor
) -> None:
    for tile_c in hl.tile(4):
        r = hl.arange(hl.zeros([tile_c, 672]).size(1))
        index = w[tile_c].to(torch.int64)[:, None] * 672 + r
        total[tile_c] = torch.sum(x[index].to(torch.float32), -1)
        y[index] = (index % 5 + 1).to(y.dtype)


@helion.kernel(backend="cute", static_shapes=True)
def _index_narrowed_to_int16(
    x: torch.Tensor, w: torch.Tensor, move: int, total: torch.Tensor, y: torch.Tensor
) -> None:
    for tile_c in hl.tile(4):
        r = hl.arange(hl.zeros([tile_c, 672]).size(1))
        index = (672 * tile_c.index[:, None] + r).to(torch.int16).to(torch.int32)
        total[tile_c] = torch.sum(x[index].to(torch.float32), -1)
        y[index] = (index % 5 + 1).to(y.dtype)


@helion.kernel(backend="cute", static_shapes=True)
def _mask_changed_by_a_branch(
    x: torch.Tensor, w: torch.Tensor, move: int, total: torch.Tensor, y: torch.Tensor
) -> None:
    for tile_c in hl.tile(4):
        r = hl.arange(hl.zeros([tile_c, 672]).size(1))
        index = 672 * tile_c.index[:, None] + r
        live = tile_c.index[:, None] < 2
        if move > 0:
            live = tile_c.index[:, None] >= 2
        row = hl.load(x, [index], extra_mask=live)
        total[tile_c] = torch.sum(row.to(torch.float32), -1)
        y[index] = (index % 5 + 1).to(y.dtype)


# The kernels, with the packets that their stores take.  A multiple of 672 is
# one of 8 whatever integer it is a multiple of, steps of 8 keep it one, and
# int16 keeps the low bits of an index.
_INDEXED_ROWS = {
    _index_moved_by_a_loop: 0,
    _index_moved_by_a_branch: 0,
    _start_moved_by_a_loop: 0,
    _start_moved_by_a_branch: 0,
    _start_moved_by_whole_packets: 3,
    _index_from_two_arms: 0,
    _index_rounded_to_fp16: 0,
    _start_from_a_float: 0,
    _start_from_a_bool: 0,
    _row_number_moved_by_a_loop: 3,
    _row_number_from_a_float: 3,
    _index_narrowed_to_int16: 3,
    _mask_changed_by_a_branch: 3,
}


def _index_args(device: torch.device | str = "cpu") -> tuple[Any, ...]:
    # ``x`` sums to another total in each row and from each start.  ``w * 672``
    # is 3, 673, 1347 and 2017.
    x = (torch.arange(4 * 672 + 32, device=device) % 5).to(torch.bfloat16)
    w = torch.tensor([0.005, 1.002, 2.005, 3.002], device=device)
    return x, w, 1, torch.zeros(4, device=device), torch.zeros_like(x)


@pytest.mark.parametrize(
    ("kernel", "stores"),
    _INDEXED_ROWS.items(),
    ids=[kernel.name.lstrip("_") for kernel in _INDEXED_ROWS],
)
def test_a_row_at_a_computed_index_takes_the_packets_it_proves(
    kernel: helion.Kernel, stores: int
) -> None:
    code = _code(kernel, _index_args(), _config(32, 8, cute_pair_lane_math=False))
    assert len(_lines(code, "_cute_store_u16_vec(y.iterator")) == stores, code
    # What the index or the mask is computed from, in the lanes themselves, is
    # not known ahead of them.
    assert not _lines(code, "_cute_load_v16b_if(x.iterator"), code


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="runs the kernel")
@pytest.mark.parametrize(
    "kernel", _INDEXED_ROWS, ids=[kernel.name.lstrip("_") for kernel in _INDEXED_ROWS]
)
def test_a_row_at_a_computed_index_matches_eager(kernel: helion.Kernel) -> None:
    args, expected = _index_args(DEVICE), _index_args(DEVICE)
    helion.kernel(kernel.fn, ref_mode=helion.RefMode.EAGER)(*expected)
    bound = kernel.bind(args)
    config = _config(32, 8, cute_pair_lane_math=False)
    bound.compile_config(_normalized(bound, config))(*args)
    for got, want in zip(args[3:], expected[3:], strict=True):
        assert torch.equal(got, want)


@helion.kernel(backend="cute", static_shapes=True)
def _sum_of_the_row_from_two_arms(
    x: torch.Tensor, ids: torch.Tensor, total: torch.Tensor
) -> None:
    for i in hl.grid(ids.size(0)):
        if ids[i] > 3:
            row = ids[i] - 3
        else:
            row = ids[i] + 1
        total[i] = x[row, :].to(torch.float32).sum(-1)


def test_a_row_from_two_arms_takes_no_packets_ahead_of_them() -> None:
    # The arms' variable starts as ``v_6 = cutlass.Int32(0)``: a packet ahead of
    # the branch would load row 0 for every ``i``.
    x = torch.zeros((8, 1024), dtype=torch.bfloat16)
    args = (x, torch.zeros(8, dtype=torch.int32), torch.zeros(8))
    config = {"num_threads": [32], "cute_vector_widths": [8, 1]}
    code = _code(_sum_of_the_row_from_two_arms, args, config)
    assert not _lines(code, "cute.arch.load(x.iterator"), code
    (load,) = _lines(code, "x.iterator")
    assert code.index("else:") < code.index(load), code


@helion.kernel(backend="cute", static_shapes=True)
def _sum_of_the_rows_that_a_loop_visits(
    x: torch.Tensor, ids: torch.Tensor, total: torch.Tensor
) -> None:
    for i in hl.grid(ids.size(0)):
        row = ids[i] + 0
        value = hl.zeros([x.size(1)])
        for _step in range(3):
            value = value + x[row, :]
            row = 7 - row
        total[i] = value.sum(-1)


def test_a_loop_that_changes_the_row_takes_no_packets_ahead_of_it() -> None:
    # Only the first ``row`` is known there: the second step loads ``7 - row``.
    x = torch.zeros((8, 1024), dtype=torch.bfloat16)
    args = (x, torch.zeros(8, dtype=torch.int32), torch.zeros(8))
    config = {"num_threads": [32], "cute_vector_widths": [8, 1]}
    code = _code(_sum_of_the_rows_that_a_loop_visits, args, config)
    assert not _lines(code, "cute.arch.load(x.iterator"), code
    assert code.index("for tile_offset_1 in") < code.index("(x.iterator +"), code
