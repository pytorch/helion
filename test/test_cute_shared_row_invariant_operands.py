"""A row-invariant operand staged through shared memory once per CTA (CPU
codegen; the ``cuda`` tests run it).

A persistent row reduction whose CTA runs several row groups (``num_threads
[R, T]``) loaded an operand indexed by the reduction lanes alone (a
LayerNorm's weight and bias, ``in2[:]``) in every group, after the group's
reductions.  Under ``cute_share_invariant_operands``,
``share_row_invariant_operands`` has group 0 load it once, right after the
row's first loads, into a shared image; every group reads it there after one
CTA barrier; the operands of one carrier share one image.  The knob off (the
default), an operand with a row term, a one-row CTA, overlapping packets of
different calls, a write the proof cannot name and an image past the
target's per-block shared memory keep the global loads.  The kernel's
structure offers the knob at every shape.  The compiler seeds the persistent
one-warp rows it changes where the shape holds them and the operands carry
at least the bytes each row streams in; the knob is live, and those seeds
carry it on, where the pass stages them (no dropout cutoff, side effect,
operand read by the first reduction or statistic stored before an operand
loads), and elsewhere the seeds are the layout alone and normalization pins
the knob off, as on rows over several tile axes, whose groups take the
innermost axis each divides.
"""

from __future__ import annotations

import ast
import logging
from typing import Any
from unittest.mock import patch

import pytest
import torch

import helion
from helion._compiler.cute.autotune.heuristics.cute_shared_operand_rows import (
    _operand_and_row_bytes,
)
from helion._compiler.cute.autotune.heuristics.cute_shared_operand_rows import (
    shared_operand_row_carriers,
)
from helion._compiler.cute.backend import CuteBackend
from helion._compiler.cute.pair_lane_math import _LIBRARY_PAIRS
from helion._compiler.cute.pair_lane_math import EXP_PAIR_HELPER
from helion._compiler.cute.share_row_invariant_operands import _stores_a_row
from helion._compiler.cute.share_row_invariant_operands import _takes_more_than_one
from helion._compiler.cute.share_row_invariant_operands import (
    share_row_invariant_operands,
)
from helion._compiler.cute.share_row_invariant_operands import staging_declines
from helion._testing import DEVICE
from helion._testing import cpu_render_target
from helion._testing import patch_target_facts
from helion._testing.cute_codegen import cpu_bind
from helion.autotuner.benchmark_provider import _searching_candidates
import helion.language as hl
from helion.language.memory_ops import store

pytestmark = pytest.mark.cpu_only

_ROWS, _H = 64, 768
KEY = "cute_share_invariant_operands"
LEAD = "if cutlass.Int32(cute.arch.thread_idx()[1]) == cutlass.Int32(0):"


@helion.kernel(backend="cute", static_shapes=True)
def _residual_layer_norm(
    in0: torch.Tensor,
    in1: torch.Tensor,
    in2: torch.Tensor,
    in3: torch.Tensor,
    out0: torch.Tensor,
    out1: torch.Tensor,
) -> None:
    # The residual add and LayerNorm the inductor lowering emits for a bf16
    # transformer block (OPT's): the sum is an output, the weight and bias
    # are indexed by the reduction dimension alone.
    for tile_x in hl.tile(64):
        tmp0 = in0[tile_x, :].to(torch.float32)
        tmp1 = in1[tile_x, :].to(torch.float32)
        tmp17 = in2[:].to(torch.float32)
        tmp19 = in3[:].to(torch.float32)
        tmp2 = tmp0 + tmp1
        out0[tile_x, :] = tmp2.to(torch.bfloat16)
        tmp6 = torch.sum(tmp2, -1) / 768.0
        tmp8 = tmp2 - tmp6.reshape([tile_x, 1])
        tmp11 = torch.sum(tmp8 * tmp8, -1) / 768.0
        tmp14 = torch.rsqrt(tmp11 + 1e-05)
        tmp16 = tmp8 * tmp14.reshape([tile_x, 1])
        out1[tile_x, :] = (tmp16 * tmp17 + tmp19).to(torch.bfloat16)


@helion.kernel(backend="cute", static_shapes=True)
def _row_gain_layer_norm(
    in0: torch.Tensor,
    gain: torch.Tensor,
    in2: torch.Tensor,
    in3: torch.Tensor,
    out0: torch.Tensor,
    row_out: torch.Tensor,
) -> None:
    # A per-row gain (``gain[tile_x, :]``, indexed by the row) beside the
    # row-invariant weight and bias (as many bytes as the two rows, so the
    # knob is live); the row is stored before the reductions too, as the
    # staging needs.
    for tile_x in hl.tile(64):
        tmp0 = in0[tile_x, :].to(torch.float32)
        row_out[tile_x, :] = tmp0.to(torch.bfloat16)
        tmp6 = torch.sum(tmp0, -1) / 768.0
        tmp8 = tmp0 - tmp6.reshape([tile_x, 1])
        tmp14 = torch.rsqrt(torch.sum(tmp8 * tmp8, -1) / 768.0 + 1e-05)
        g = gain[tile_x, :].to(torch.float32)
        w = in2[:].to(torch.float32)
        b = in3[:].to(torch.float32)
        normed = tmp8 * tmp14.reshape([tile_x, 1]) * g * w + b
        out0[tile_x, :] = normed.to(torch.bfloat16)


@helion.kernel(backend="cute", static_shapes=True)
def _named_layer_norm(
    in0: torch.Tensor,
    in1: torch.Tensor,
    _shr_val_0: torch.Tensor,
    in3: torch.Tensor,
    out0: torch.Tensor,
    out1: torch.Tensor,
) -> None:
    # ``_residual_layer_norm`` whose weight's argument has the name of the
    # staging's first temporary.
    for tile_x in hl.tile(64):
        tmp2 = in0[tile_x, :].to(torch.float32) + in1[tile_x, :].to(torch.float32)
        out0[tile_x, :] = tmp2.to(torch.bfloat16)
        tmp6 = torch.sum(tmp2, -1) / 768.0
        tmp8 = tmp2 - tmp6.reshape([tile_x, 1])
        tmp14 = torch.rsqrt(torch.sum(tmp8 * tmp8, -1) / 768.0 + 1e-05)
        w = _shr_val_0[:].to(torch.float32)
        b = in3[:].to(torch.float32)
        normed = tmp8 * tmp14.reshape([tile_x, 1]) * w + b
        out1[tile_x, :] = normed.to(torch.bfloat16)


@helion.kernel(backend="cute", static_shapes=True)
def _layer_norm(
    x: torch.Tensor,
    res: torch.Tensor,
    w: torch.Tensor,
    b: torch.Tensor,
    out_sum: torch.Tensor,
    out: torch.Tensor,
) -> None:
    # A residual LayerNorm of any width that stores its sum: the knob's
    # layout exists at 768 and not at 2048 (64 elements a lane on a warp).
    m, _ = x.size()
    for tile_m in hl.tile(m):
        row = x[tile_m, :].to(torch.float32) + res[tile_m, :].to(torch.float32)
        out_sum[tile_m, :] = row.to(out_sum.dtype)
        mean = torch.mean(row, -1, keepdim=True)
        centered = row - mean
        var = torch.mean(centered * centered, -1, keepdim=True)
        normed = centered * torch.rsqrt(var + 1e-5) * w[:].to(torch.float32)
        out[tile_m, :] = (normed + b[:].to(torch.float32)).to(out.dtype)


@helion.kernel(backend="cute", static_shapes=True)
def _residual_rms_norm(
    in0: torch.Tensor, in1: torch.Tensor, in2: torch.Tensor, out0: torch.Tensor
) -> None:
    # A 512-wide mean (an RMSNorm of a residual sum): two rows of 1024 bytes
    # each beside one 1024-byte weight.
    for tile_x in hl.tile(64):
        tmp2 = in0[tile_x, :].to(torch.float32) + in1[tile_x, :].to(torch.float32)
        tmp6 = torch.sum(tmp2 * tmp2, -1) / 512.0
        tmp7 = torch.rsqrt(tmp6 + 1e-06)
        w = in2[:].to(torch.float32)
        out0[tile_x, :] = (tmp2 * tmp7.reshape([tile_x, 1]) * w).to(torch.bfloat16)


@helion.kernel(backend="cute", static_shapes=True)
def _residual_layer_norm_new_axis(
    in0: torch.Tensor,
    in1: torch.Tensor,
    in2: torch.Tensor,
    in3: torch.Tensor,
    out0: torch.Tensor,
    out1: torch.Tensor,
) -> None:
    # ``_residual_layer_norm`` with its residual sum stored under a new axis:
    # the None takes a position of the subscript and no dim of out0.
    for tile_x in hl.tile(64):
        tmp0 = in0[tile_x, :].to(torch.float32)
        tmp1 = in1[tile_x, :].to(torch.float32)
        tmp17 = in2[:].to(torch.float32)
        tmp19 = in3[:].to(torch.float32)
        tmp2 = tmp0 + tmp1
        out0[None, tile_x, :] = tmp2[None, :, :].to(torch.bfloat16)
        tmp6 = torch.sum(tmp2, -1) / 768.0
        tmp8 = tmp2 - tmp6.reshape([tile_x, 1])
        tmp11 = torch.sum(tmp8 * tmp8, -1) / 768.0
        tmp14 = torch.rsqrt(tmp11 + 1e-05)
        tmp16 = tmp8 * tmp14.reshape([tile_x, 1])
        out1[tile_x, :] = (tmp16 * tmp17 + tmp19).to(torch.bfloat16)


@helion.kernel(backend="cute", static_shapes=True)
def _residual_layer_norm_ellipsis(
    in0: torch.Tensor,
    in1: torch.Tensor,
    in2: torch.Tensor,
    in3: torch.Tensor,
    out0: torch.Tensor,
    out1: torch.Tensor,
) -> None:
    # The same stored through an Ellipsis, which spans out0's dim 1.
    for tile_x in hl.tile(64):
        tmp0 = in0[tile_x, :].to(torch.float32)
        tmp1 = in1[tile_x, :].to(torch.float32)
        tmp17 = in2[:].to(torch.float32)
        tmp19 = in3[:].to(torch.float32)
        tmp2 = tmp0 + tmp1
        out0[tile_x, ...] = tmp2.to(torch.bfloat16)
        tmp6 = torch.sum(tmp2, -1) / 768.0
        tmp8 = tmp2 - tmp6.reshape([tile_x, 1])
        tmp11 = torch.sum(tmp8 * tmp8, -1) / 768.0
        tmp14 = torch.rsqrt(tmp11 + 1e-05)
        tmp16 = tmp8 * tmp14.reshape([tile_x, 1])
        out1[tile_x, :] = (tmp16 * tmp17 + tmp19).to(torch.bfloat16)


@helion.kernel(backend="cute", static_shapes=True)
def _residual_layer_norm_unstored(
    in0: torch.Tensor,
    in1: torch.Tensor,
    in2: torch.Tensor,
    in3: torch.Tensor,
    out0: torch.Tensor,
    out1: torch.Tensor,
) -> None:
    # ``_residual_layer_norm`` without its stored residual sum: no row is
    # stored before the reductions, so the staging does not run.
    for tile_x in hl.tile(64):
        tmp2 = in0[tile_x, :].to(torch.float32) + in1[tile_x, :].to(torch.float32)
        tmp17 = in2[:].to(torch.float32)
        tmp19 = in3[:].to(torch.float32)
        tmp6 = torch.sum(tmp2, -1) / 768.0
        tmp8 = tmp2 - tmp6.reshape([tile_x, 1])
        tmp11 = torch.sum(tmp8 * tmp8, -1) / 768.0
        tmp14 = torch.rsqrt(tmp11 + 1e-05)
        tmp16 = tmp8 * tmp14.reshape([tile_x, 1])
        out1[tile_x, :] = (tmp16 * tmp17 + tmp19).to(torch.bfloat16)


@helion.kernel(backend="cute", static_shapes=False)
def _dynamic_layer_norm(x: torch.Tensor, w: torch.Tensor, out: torch.Tensor) -> None:
    # ``_layer_norm`` with no static extents.
    m, _ = x.size()
    for tile_m in hl.tile(m):
        row = x[tile_m, :].to(torch.float32)
        mean = torch.mean(row, -1, keepdim=True)
        centered = row - mean
        var = torch.mean(centered * centered, -1, keepdim=True)
        normed = centered * torch.rsqrt(var + 1e-5) * w[:].to(torch.float32)
        out[tile_m, :] = normed.to(out.dtype)


@helion.kernel(backend="cute", static_shapes=True)
def _row_sum_norm(in0: torch.Tensor, out0: torch.Tensor) -> None:
    # A row reduction with no operand indexed by the reduction alone.
    for tile_x in hl.tile(64):
        tmp0 = in0[tile_x, :].to(torch.float32)
        tmp6 = torch.sum(tmp0, -1) / 768.0
        out0[tile_x, :] = (tmp0 - tmp6.reshape([tile_x, 1])).to(torch.bfloat16)


@helion.kernel(backend="cute", static_shapes=True, cute_rng_stream="word0")
def _dropout_layer_norm(
    seed: torch.Tensor,
    x: torch.Tensor,
    res: torch.Tensor,
    w: torch.Tensor,
    b: torch.Tensor,
    mask: torch.Tensor,
    out: torch.Tensor,
) -> None:
    # helion.inductor's dropout, residual add and LayerNorm (its rng stream,
    # rand > p): the backend hoists the dropout's cutoff into a helper call,
    # which the staging's write proof does not read.
    for tile_x in hl.tile(64):
        rdim = hl.zeros([tile_x, 768]).size(1)
        s0 = seed[()]
        xf = x[tile_x, :].to(torch.float32)
        rf = res[tile_x, :].to(torch.float32)
        wf = w[:].to(torch.float32)
        bf = b[:].to(torch.float32)
        offsets = (hl.arange(rdim) + 768 * tile_x.index.reshape([tile_x, 1])).to(
            torch.int32
        )
        keep = (
            hl.rand([], seed=s0, offsets=offsets.to(torch.int64) & 0xFFFFFFFF)
            > 0.10009765625
        )
        mask[tile_x, :] = keep
        h = keep.to(torch.float32) * xf * 1.1111111111111112 + rf
        mean = torch.sum(h, -1) / 768.0
        centered = h - mean.reshape([tile_x, 1])
        rstd = torch.rsqrt(torch.sum(centered * centered, -1) / 768.0 + 1e-05)
        normed = centered * rstd.reshape([tile_x, 1])
        out[tile_x, :] = (normed * wf + bf).to(torch.bfloat16)


@helion.kernel(backend="cute", static_shapes=True)
def _statistic_layer_norm(
    x: torch.Tensor,
    w: torch.Tensor,
    b: torch.Tensor,
    out: torch.Tensor,
    mean_out: torch.Tensor,
    rstd_out: torch.Tensor,
) -> None:
    # A LayerNorm that stores its mean and rstd (for the backward): its code
    # stores them after the reductions, before the weight and bias load.
    for tile_x in hl.tile(64):
        row = x[tile_x, :].to(torch.float32)
        mean = torch.sum(row, -1) / 768.0
        centered = row - mean.reshape([tile_x, 1])
        rstd = torch.rsqrt(torch.sum(centered * centered, -1) / 768.0 + 1e-05)
        normed = centered * rstd.reshape([tile_x, 1])
        out[tile_x, :] = (normed * w[:].to(torch.float32) + b[:].to(torch.float32)).to(
            torch.bfloat16
        )
        mean_out[tile_x] = mean
        rstd_out[tile_x] = rstd


@helion.kernel(backend="cute", static_shapes=True)
def _column_statistic_layer_norm(
    x: torch.Tensor,
    w: torch.Tensor,
    b: torch.Tensor,
    out: torch.Tensor,
    mean_out: torch.Tensor,
    rstd_out: torch.Tensor,
) -> None:
    # ``_statistic_layer_norm`` with its mean and rstd kept as [rows, 1]
    # columns (the keepdim form of Inductor's saved statistics): a full slice
    # over a dimension of one element is still no row.
    for tile_x in hl.tile(64):
        row = x[tile_x, :].to(torch.float32)
        mean = torch.sum(row, -1) / 768.0
        centered = row - mean.reshape([tile_x, 1])
        rstd = torch.rsqrt(torch.sum(centered * centered, -1) / 768.0 + 1e-05)
        normed = centered * rstd.reshape([tile_x, 1])
        out[tile_x, :] = (normed * w[:].to(torch.float32) + b[:].to(torch.float32)).to(
            torch.bfloat16
        )
        mean_out[tile_x, :] = mean.reshape([tile_x, 1])
        rstd_out[tile_x, :] = rstd.reshape([tile_x, 1])


@helion.kernel(backend="cute", static_shapes=True)
def _sliced_statistic_layer_norm(
    in0: torch.Tensor,
    in1: torch.Tensor,
    in2: torch.Tensor,
    in3: torch.Tensor,
    out0: torch.Tensor,
    out1: torch.Tensor,
    mean_out: torch.Tensor,
) -> None:
    # ``_residual_layer_norm`` that also stores its mean through a bounded
    # slice (``0:1`` of a [rows, 2] buffer, one element a row) before the
    # weight and bias load: a statistic, though its slice's dimension has two
    # elements.
    for tile_x in hl.tile(64):
        tmp0 = in0[tile_x, :].to(torch.float32)
        tmp1 = in1[tile_x, :].to(torch.float32)
        tmp17 = in2[:].to(torch.float32)
        tmp19 = in3[:].to(torch.float32)
        tmp2 = tmp0 + tmp1
        out0[tile_x, :] = tmp2.to(torch.bfloat16)
        tmp6 = torch.sum(tmp2, -1) / 768.0
        mean_out[tile_x, 0:1] = tmp6.reshape([tile_x, 1])
        tmp8 = tmp2 - tmp6.reshape([tile_x, 1])
        tmp11 = torch.sum(tmp8 * tmp8, -1) / 768.0
        tmp14 = torch.rsqrt(tmp11 + 1e-05)
        tmp16 = tmp8 * tmp14.reshape([tile_x, 1])
        out1[tile_x, :] = (tmp16 * tmp17 + tmp19).to(torch.bfloat16)


@helion.kernel(backend="cute", static_shapes=True)
def _scaled_sum_norm(
    x: torch.Tensor, w: torch.Tensor, b: torch.Tensor, out: torch.Tensor
) -> None:
    # The weight scales the row before its reduction: its loads come before
    # the row's first lane loop.
    for tile_x in hl.tile(64):
        row = x[tile_x, :].to(torch.float32) * w[:].to(torch.float32)
        mean = torch.sum(row, -1) / 768.0
        shifted = row - mean.reshape([tile_x, 1]) + b[:].to(torch.float32)
        out[tile_x, :] = shifted.to(torch.bfloat16)


@helion.kernel(backend="cute", static_shapes=True)
def _counted_layer_norm(
    x: torch.Tensor, w: torch.Tensor, out: torch.Tensor, total: torch.Tensor
) -> None:
    # A weighted centered row beside an atomic add of each row's mean.
    for tile_x in hl.tile(64):
        row = x[tile_x, :].to(torch.float32)
        mean = torch.sum(row, -1) / 768.0
        centered = row - mean.reshape([tile_x, 1])
        out[tile_x, :] = (centered * w[:].to(torch.float32)).to(torch.bfloat16)
        hl.atomic_add(total, [tile_x], mean)


def _bf16(*shape: int, device: str = "cpu") -> torch.Tensor:
    return torch.randn(*shape, device=device).to(torch.bfloat16)


def _empty(*shape: int, device: str = "cpu") -> torch.Tensor:
    return torch.empty(*shape, device=device, dtype=torch.bfloat16)


def _args(device: str = "cpu") -> tuple[torch.Tensor, ...]:
    return (
        _bf16(_ROWS, _H, device=device),
        _bf16(_ROWS, _H, device=device),
        _bf16(_H, device=device),
        _bf16(_H, device=device),
        _empty(_ROWS, _H, device=device),
        _empty(_ROWS, _H, device=device),
    )


def _gain_args() -> tuple[torch.Tensor, ...]:
    return (
        _bf16(_ROWS, _H),
        _bf16(_ROWS, _H),
        _bf16(_H),
        _bf16(_H),
        _empty(_ROWS, _H),
        _empty(_ROWS, _H),
    )


def _norm_args(width: int) -> tuple[torch.Tensor, ...]:
    return (
        _bf16(_ROWS, width),
        _bf16(_ROWS, width),
        _bf16(width),
        _bf16(width),
        _empty(_ROWS, width),
        _empty(_ROWS, width),
    )


def _plain_norm_args(width: int) -> tuple[torch.Tensor, ...]:
    return (_bf16(_ROWS, width), _bf16(width), _empty(_ROWS, width))


def _dropout_args() -> tuple[torch.Tensor, ...]:
    return (
        torch.tensor(7, dtype=torch.int64),
        _bf16(_ROWS, _H),
        _bf16(_ROWS, _H),
        _bf16(_H),
        _bf16(_H),
        torch.empty(_ROWS, _H, dtype=torch.bool),
        _empty(_ROWS, _H),
    )


def _statistic_args() -> tuple[torch.Tensor, ...]:
    return (
        _bf16(_ROWS, _H),
        _bf16(_H),
        _bf16(_H),
        _empty(_ROWS, _H),
        torch.empty(_ROWS),
        torch.empty(_ROWS),
    )


def _column_statistic_args() -> tuple[torch.Tensor, ...]:
    return (
        _bf16(_ROWS, _H),
        _bf16(_H),
        _bf16(_H),
        _empty(_ROWS, _H),
        torch.empty(_ROWS, 1),
        torch.empty(_ROWS, 1),
    )


def _sliced_statistic_args() -> tuple[torch.Tensor, ...]:
    return (*_args(), torch.zeros(_ROWS, 2))


def _scaled_sum_args() -> tuple[torch.Tensor, ...]:
    return (_bf16(_ROWS, _H), _bf16(_H), _bf16(_H), _empty(_ROWS, _H))


def _counted_args() -> tuple[torch.Tensor, ...]:
    return (_bf16(_ROWS, _H), torch.randn(_H), _empty(_ROWS, _H), torch.zeros(_ROWS))


def _config(
    groups: int, threads: int = 32, vec: int = 8, *, share: bool = True
) -> dict[str, object]:
    return {
        "block_sizes": [groups],
        "num_threads": [groups, threads],
        "reduction_loops": [None],
        "cute_vector_widths": [vec, 1],
        KEY: share,
    }


def _normalized(bound: Any, config: dict[str, object]) -> helion.Config:
    return bound.config_spec.normalized_config(helion.Config.from_dict(config))


def _code(
    kernel: helion.Kernel,
    args: tuple[object, ...],
    config: dict[str, object],
    budget: int | None = None,
) -> str:
    bound = cpu_bind(kernel, args)
    normalized = _normalized(bound, config)
    if budget is None:
        code = bound.to_code(normalized)
    else:
        # The target's per-block shared memory (the capacity
        # ``target_facts.max_smem_per_block`` reads), modelled.
        with patch_target_facts(smem_capacity_bytes=budget):
            code = bound.to_code(normalized)
    return code[code.index("@cute.kernel") :]


def _lines(code: str, needle: str) -> list[str]:
    return [line.strip() for line in code.splitlines() if needle in line]


def _lead_block(code: str) -> ast.If:
    (block,) = [
        node
        for node in ast.walk(ast.parse(code))
        if isinstance(node, ast.If) and ast.unparse(node).startswith(LEAD)
    ]
    return block


def test_two_row_groups_stage_the_weight_and_bias_once_per_cta() -> None:
    # Two warps a CTA, one row each, 3 packets of 8 a lane: group 0 loads
    # the 6 packets of in2 and in3 into one 1536-element image, in3's part
    # at 768; the groups read them after one barrier, where they loaded in2
    # and in3 before.
    code = _code(_residual_layer_norm, _args(), _config(2))
    assert "block=(32, 2, 1)" in code
    assert len(_lines(code, "cute.arch.alloc_smem(")) == 1
    assert (
        len(_lines(code, "cute.arch.alloc_smem(cutlass.Uint16, 1536, alignment=16)"))
        == 1
    )
    assert len(_lines(code, "_shr_img_0 + (768 + (reduction_lane_base_1")) == 6
    lead = ast.unparse(_lead_block(code))
    for tensor in ("in2", "in3"):
        assert lead.count(f"({tensor}.iterator") == 3, lead
        loads = _lines(code, f"({tensor}.iterator")
        assert len(loads) == 3, loads  # the lead block's, nowhere else
    assert lead.count("cute.arch.store(_shr_img_") == 6
    assert code.count("cute.arch.barrier()") == 1
    smem_loads = _lines(code, "= cute.arch.load(_shr_img_")
    assert len(smem_loads) == 6
    # The staging follows the rows' first loads and precedes their first
    # sweep; the barrier precedes the first read of an image.
    lines = code.splitlines()
    first_sweep = next(
        i for i, line in enumerate(lines) if "for synthetic_lane" in line
    )
    lead_at = next(i for i, line in enumerate(lines) if line.strip() == LEAD)
    row_load = max(
        i for i, line in enumerate(lines) if "(in1.iterator" in line and i < first_sweep
    )
    barrier = lines.index("    cute.arch.barrier()")
    first_read = next(
        i for i, line in enumerate(lines) if "cute.arch.load(_shr_img_" in line
    )
    assert row_load < lead_at < first_sweep < barrier < first_read


def test_four_groups_of_three_warps_stage_beside_the_shared_reduce() -> None:
    # 96 threads a row (one 16-byte packet a lane) and four rows a CTA: the
    # rows reduce through the two-stage shared reduce, the operand stages
    # beside it, still once per CTA.
    code = _code(_residual_layer_norm, _args(), _config(4, threads=96))
    assert "block=(96, 4, 1)" in code
    assert "_cute_grouped_reduce_shared_two_stage(" in code
    assert (
        len(_lines(code, "cute.arch.alloc_smem(cutlass.Uint16, 1536, alignment=16)"))
        == 1
    )
    assert ast.unparse(_lead_block(code)).count("cute.arch.store(_shr_img_") == 2


def test_the_knob_off_keeps_each_groups_loads() -> None:
    # The default: the same two-group CTA loads in2 and in3 in each group.
    code = _code(_residual_layer_norm, _args(), _config(2, share=False))
    assert "block=(32, 2, 1)" in code
    assert "_shr_img_" not in code
    assert "cute.arch.barrier()" not in code
    assert len(_lines(code, "(in2.iterator")) == 3
    bound = cpu_bind(_residual_layer_norm, _args())
    assert bound.config_spec.default_config().config.get(KEY, False) is False


def test_the_kernel_structure_offers_the_knob() -> None:
    # The LayerNorm's ``in2[:]`` opens the field, at every width (the
    # 2048-wide norm's shape cannot fire it); a row reduction whose loads
    # all name the row has no field.
    for kernel, args in (
        (_residual_layer_norm, _args()),
        (_layer_norm, _norm_args(768)),
        (_layer_norm, _norm_args(2048)),
    ):
        spec = cpu_bind(kernel, args).config_spec
        assert spec.cute_share_invariant_operand_sites
        assert KEY in spec._flat_fields()
    plain = cpu_bind(_row_sum_norm, (_bf16(_ROWS, _H), _empty(_ROWS, _H))).config_spec
    assert not plain.cute_share_invariant_operand_sites
    assert KEY not in plain._flat_fields()


def test_the_knob_on_seeds_exist_only_where_the_layout_does() -> None:
    # At 768 the persistent rows of two and four one-warp groups at a
    # 16-byte packet are seeded with the knob on, and each stages; at 2048
    # (64 elements a lane) no seed carries the knob and the seed list is
    # the one without it.
    bound = cpu_bind(_layer_norm, _norm_args(768))
    spec = bound.config_spec
    assert spec.cute_share_invariant_operand_fires is True
    seeded = [
        seed.config for seed in spec.compiler_seed_configs if seed.config.get(KEY)
    ]
    assert [
        (c["num_threads"], c["reduction_loops"], c["cute_vector_widths"])
        for c in seeded
    ] == [([2, 32], [None], [8, 1]), ([4, 32], [None], [8, 1])]
    for config in seeded:
        assert "_shr_img_" in _code(_layer_norm, _norm_args(768), config)
    wide = cpu_bind(_layer_norm, _norm_args(2048)).config_spec
    assert wide.cute_share_invariant_operand_fires is False
    assert not any(seed.config.get(KEY) for seed in wide.compiler_seed_configs)
    with patch(
        "helion._compiler.cute.autotune.heuristics.shared_operand_row_seed_configs",
        return_value=[],
    ):
        without = cpu_bind(_layer_norm, _norm_args(2048)).config_spec
    assert [s.config for s in wide.compiler_seed_configs] == [
        s.config for s in without.compiler_seed_configs
    ]


@helion.kernel(backend="cute", static_shapes=True)
def _tiled_rows_layer_norm(
    x: torch.Tensor, w: torch.Tensor, b: torch.Tensor, out: torch.Tensor
) -> None:
    # A LayerNorm whose rows a [Z, Y, X] tiling walks, as helion.inductor
    # tiles Swin's windows: one tile axis per dim of the rows.
    z, y, cols, h = x.size()
    for tile_z, tile_y, tile_x in hl.tile([z, y, cols]):
        row = x[tile_z, tile_y, tile_x, :].to(torch.float32)
        weight = w[:].to(torch.float32)
        bias = b[:].to(torch.float32)
        mean = torch.sum(row, -1) / h
        centered = row - mean[:, :, :, None]
        var = torch.sum(centered * centered, -1) / h
        normed = centered * torch.rsqrt(var + 1e-5)[:, :, :, None]
        out[tile_z, tile_y, tile_x, :] = (normed * weight + bias).to(torch.bfloat16)


@helion.kernel(backend="cute", static_shapes=True)
def _tiled_rows_layer_norm_2d(
    x: torch.Tensor, w: torch.Tensor, b: torch.Tensor, out: torch.Tensor
) -> None:
    # The same over rows that a [Y, X] tiling walks.
    y, cols, h = x.size()
    for tile_y, tile_x in hl.tile([y, cols]):
        row = x[tile_y, tile_x, :].to(torch.float32)
        weight = w[:].to(torch.float32)
        bias = b[:].to(torch.float32)
        mean = torch.sum(row, -1) / h
        centered = row - mean[:, :, None]
        var = torch.sum(centered * centered, -1) / h
        normed = centered * torch.rsqrt(var + 1e-5)[:, :, None]
        out[tile_y, tile_x, :] = (normed * weight + bias).to(out.dtype)


def _tiled_rows_args(
    *extents: int, dtype: torch.dtype = torch.bfloat16, permuted: bool = False
) -> tuple[torch.Tensor, ...]:
    x = torch.randn(*extents, 256).to(dtype)
    if permuted:
        # Rows of unit stride whose outer dims are transposed in memory.
        x = torch.randn(extents[1], extents[0], *extents[2:], 256).to(dtype)
        x = x.transpose(0, 1)
    w, b = torch.randn(256).to(dtype), torch.randn(256).to(dtype)
    return (x, w, b, torch.empty(*extents, 256, dtype=dtype))


@helion.kernel(backend="cute", static_shapes=True)
def _tiled_rows_rms_norm(
    x: torch.Tensor, r: torch.Tensor, w: torch.Tensor, out: torch.Tensor
) -> None:
    # A residual RMSNorm over rows a [Z, Y, X] tiling walks: two rows of
    # bf16 beside one bf16 weight, below the bytes the layout needs.
    z, y, cols, h = x.size()
    for tile_z, tile_y, tile_x in hl.tile([z, y, cols]):
        row = x[tile_z, tile_y, tile_x, :].to(torch.float32)
        row = row + r[tile_z, tile_y, tile_x, :].to(torch.float32)
        ms = torch.sum(row * row, -1) / h
        normed = row * torch.rsqrt(ms + 1e-6)[:, :, :, None]
        out[tile_z, tile_y, tile_x, :] = (normed * w[:].to(torch.float32)).to(
            torch.bfloat16
        )


@pytest.mark.usefixtures("seeds_by_structure")
def test_rows_on_several_tile_axes_take_the_layout_seeds() -> None:
    # Rows on three tile axes: each group of two and four one-warp rows goes
    # on the innermost axis whose extent it divides (Y of 4 here, X of 7
    # would mask a row), persistent at the 16-byte packet, and the knob,
    # whose staging pass takes one row axis, stays pinned off. With no axis
    # the groups divide, or operand bytes below the row bytes, the family
    # adds nothing, and the pin says why.
    def added(kernel: helion.Kernel, args: tuple[object, ...]) -> tuple[list[Any], str]:
        bound = cpu_bind(kernel, args)
        configs = _family_seeds(kernel, args, bound)
        for config in configs:
            assert not config.get(KEY)
            bound.to_triton_code(config)
        spec = bound.config_spec
        assert spec.cute_share_invariant_operand_fires is False
        layouts = [
            (c["block_sizes"], c["num_threads"], c["cute_vector_widths"][0])
            for c in configs
        ]
        return layouts, spec.cute_share_invariant_operand_pin_reason

    seeds, reason = added(_tiled_rows_layer_norm, _tiled_rows_args(16, 4, 7))
    assert seeds == [([1, 2, 1], [1, 2, 1, 32], 8), ([1, 4, 1], [1, 4, 1, 32], 8)]
    assert "several tile axes" in reason
    # Outer dims transposed in memory: the rows keep their packets.
    permuted = _tiled_rows_args(16, 4, 7, permuted=True)
    assert added(_tiled_rows_layer_norm, permuted)[0] == seeds
    # fp32 rows take 4-lane packets; over [Y, X] the groups go on Y of 6
    # (2 divides it, 4 does not and X of 9 takes neither).
    two = _tiled_rows_args(6, 9, dtype=torch.float32)
    assert added(_tiled_rows_layer_norm_2d, two)[0] == [([2, 1], [2, 1, 32], 4)]
    # No axis the groups divide.
    seeds, reason = added(_tiled_rows_layer_norm, _tiled_rows_args(3, 5, 7))
    assert seeds == []
    assert "none of whose static extents" in reason
    # Two bf16 rows of 256 beside one bf16 weight: 512 operand bytes against
    # 1024 row bytes.
    rms = (
        *_tiled_rows_args(16, 4, 7)[:1],
        _bf16(16, 4, 7, 256),
        _bf16(256),
        _empty(16, 4, 7, 256),
    )
    seeds, reason = added(_tiled_rows_rms_norm, rms)
    assert seeds == []
    assert "bytes of row data" in reason


def _traffic(bound: Any) -> tuple[int, int]:
    return _operand_and_row_bytes(bound.host_function.device_ir)


def test_the_knob_needs_the_operands_to_outweigh_each_rows_stream(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # Staging saves a read of the operands for each extra row of the CTA:
    # OPT's residual LayerNorm saves 3072 bytes (a bf16 weight and bias of
    # 768) against the 3072 bytes of the two bf16 rows each row streams,
    # and is live and seeded at the equality; the same kernel with an fp32
    # residual streams 4608 bytes a row, and a 512-wide RMSNorm streams 2048
    # bytes a row against one 1024-byte weight: the field stays (structure),
    # but the knob is pinned off and unseeded, and a provided True
    # normalizes off with a warning naming the bytes.
    seeded = cpu_bind(_residual_layer_norm, _args())
    assert _traffic(seeded) == (3072, 3072)
    assert seeded.config_spec.cute_share_invariant_operand_fires is True
    assert any(s.config.get(KEY) for s in seeded.config_spec.compiler_seed_configs)
    assert _normalized(seeded, _config(2)).config[KEY] is True
    fp32_residual = (
        _bf16(_ROWS, _H),
        torch.randn(_ROWS, _H),
        _bf16(_H),
        _bf16(_H),
        _empty(_ROWS, _H),
        _empty(_ROWS, _H),
    )
    rms_args = (_bf16(_ROWS, 512), _bf16(_ROWS, 512), _bf16(512), _empty(_ROWS, 512))
    message = "cute_share_invariant_operands=True in the provided config"
    for kernel, args, (operand_bytes, row_bytes) in (
        (_residual_layer_norm, fp32_residual, (3072, 4608)),
        (_residual_rms_norm, rms_args, (1024, 2048)),
    ):
        caplog.clear()
        with caplog.at_level(logging.WARNING):
            bound = cpu_bind(kernel, args)
            spec = bound.config_spec
            assert _traffic(bound) == (operand_bytes, row_bytes)
            assert spec.cute_share_invariant_operand_fires is False
            assert KEY in spec._flat_fields()
            assert not any(s.config.get(KEY) for s in spec.compiler_seed_configs)
            assert _normalized(bound, _config(2)).config[KEY] is False
        (warning,) = [
            r.getMessage() for r in caplog.records if message in r.getMessage()
        ]
        assert (
            f"operands' {operand_bytes} bytes per row are below the {row_bytes} "
            "bytes of row data each row streams in" in warning
        )


def _family_seeds(
    kernel: helion.Kernel, args: tuple[object, ...], bound: Any = None
) -> list[dict[str, object]]:
    """The seeds ``shared_operand_row_seed_configs`` adds: the bind's seed
    list past the one a bind without that family gives (``bound``: the
    kernel already bound to ``args``, whose seeds are the first list)."""
    if bound is None:
        bound = cpu_bind(kernel, args)
    seeds = [s.config for s in bound.config_spec.compiler_seed_configs]
    with patch(
        "helion._compiler.cute.autotune.heuristics.shared_operand_row_seed_configs",
        return_value=[],
    ):
        without = [
            s.config for s in cpu_bind(kernel, args).config_spec.compiler_seed_configs
        ]
    assert seeds[: len(without)] == without
    return seeds[len(without) :]


@pytest.mark.usefixtures("seeds_by_structure")
@pytest.mark.parametrize(
    ("kernel", "make_args", "reason"),
    [
        pytest.param(_dropout_layer_norm, _dropout_args, "random cutoff", id="dropout"),
        pytest.param(
            _statistic_layer_norm,
            _statistic_args,
            "stores a statistic of the row",
            id="statistic-store",
        ),
        pytest.param(
            _column_statistic_layer_norm,
            _column_statistic_args,
            "stores a statistic of the row",
            id="statistic-column",
        ),
        pytest.param(
            _sliced_statistic_layer_norm,
            _sliced_statistic_args,
            "stores a statistic of the row",
            id="statistic-slice",
        ),
        pytest.param(
            _scaled_sum_norm,
            _scaled_sum_args,
            "first reduction reads",
            id="operand-in-first-reduction",
        ),
        pytest.param(_counted_layer_norm, _counted_args, "side effect", id="atomic"),
    ],
)
def test_the_knob_is_live_only_where_the_pass_stages(
    kernel: helion.Kernel, make_args: Any, reason: str
) -> None:
    # Each kernel holds the seeded layout and the bytes, but the pass would
    # keep its code there: the knob is pinned off with the reason, and the
    # two layouts are seeded without it (what their knob-on seeds rendered).
    # With the gate opened by hand, the knob-on layouts indeed render
    # without the image.
    args = make_args()
    bound = cpu_bind(kernel, args)
    spec = bound.config_spec
    assert spec.cute_share_invariant_operand_fires is False
    assert reason in spec.cute_share_invariant_operand_pin_reason
    assert KEY in spec._flat_fields()
    with bound.env:
        carriers = [
            c.config
            for c in shared_operand_row_carriers(
                bound.env, bound.host_function.device_ir
            )[0]
        ]
    assert [c["num_threads"] for c in carriers] == [[2, 32], [4, 32]]
    assert _family_seeds(kernel, args) == carriers
    for carrier in carriers:
        assert _normalized(bound, {**carrier, KEY: True}).config[KEY] is False
    spec.cute_share_invariant_operand_fires = True
    for carrier in carriers:
        assert "_shr_img_" not in bound.to_code(
            _normalized(bound, {**carrier, KEY: True})
        )


def test_opts_residual_layer_norm_stays_live_seeded_and_staged() -> None:
    # OPT's residual add + LayerNorm (f401aecd's kernel): the pass stages the
    # layout, so the knob is live, and each layout is seeded with it on, which
    # renders the image, and right after with its knob-off twin, which
    # normalizes to the same config with only the knob off and renders without
    # the image: the search times both.
    bound = cpu_bind(_residual_layer_norm, _args())
    spec = bound.config_spec
    assert spec.cute_share_invariant_operand_fires is True
    assert spec.cute_share_invariant_operand_pin_reason == ""
    family = _family_seeds(_residual_layer_norm, _args())
    assert [(c["num_threads"], c[KEY]) for c in family] == [
        ([2, 32], True),
        ([2, 32], False),
        ([4, 32], True),
        ([4, 32], False),
    ]
    for on, twin in zip(family[::2], family[1::2], strict=True):
        on_config = _normalized(bound, on).config
        twin_config = _normalized(bound, twin).config
        assert on_config[KEY] is True
        assert twin_config == {**on_config, KEY: False}
        assert "_shr_img_" in bound.to_code(_normalized(bound, on))
        assert "_shr_img_" not in bound.to_code(_normalized(bound, twin))


def test_the_staging_needs_a_row_stored_before_the_reductions() -> None:
    # The residual LayerNorm that stores its sum before the reductions is
    # live and stages; the same kernel without that store is declined (the
    # staging measured slower there at equal config): the knob is pinned off
    # with the reason, its field stays (structure), its two layouts are
    # seeded without it, and with the gate opened by hand the pass, which
    # reads the same predicate, keeps both layouts' loads.
    stored = cpu_bind(_residual_layer_norm, _args())
    assert stored.config_spec.cute_share_invariant_operand_fires is True
    assert "_shr_img_" in stored.to_code(_normalized(stored, _config(2)))
    bound = cpu_bind(_residual_layer_norm_unstored, _args())
    spec = bound.config_spec
    assert spec.cute_share_invariant_operand_fires is False
    assert (
        "stores no row it computes before its first reduction"
        in spec.cute_share_invariant_operand_pin_reason
    )
    assert KEY in spec._flat_fields()
    assert _normalized(bound, _config(2)).config[KEY] is False
    with bound.env:
        carriers = [
            c.config
            for c in shared_operand_row_carriers(
                bound.env, bound.host_function.device_ir
            )[0]
        ]
    assert [c["num_threads"] for c in carriers] == [[2, 32], [4, 32]]
    assert _family_seeds(_residual_layer_norm_unstored, _args()) == carriers
    spec.cute_share_invariant_operand_fires = True
    for carrier in carriers:
        assert "_shr_img_" not in bound.to_code(
            _normalized(bound, {**carrier, KEY: True})
        )


@pytest.mark.parametrize(
    ("dtype", "stages"),
    [(torch.float32, True), (torch.float16, False)],
    ids=["fp32", "fp16"],
)
def test_other_dtypes_of_the_residual_layer_norm(
    dtype: torch.dtype, stages: bool
) -> None:
    # The same structure with fp32 rows, weight and bias is live and stages
    # its 16-byte packets of four floats.  In fp16 the masked packets load
    # through a select of the address, which the pass does not read: the knob
    # is not live, and with the gate opened by hand the pass keeps the loads.
    def make(*shape: int) -> torch.Tensor:
        return torch.randn(*shape).to(dtype)

    args = (
        make(_ROWS, _H),
        make(_ROWS, _H),
        make(_H),
        make(_H),
        _empty(_ROWS, _H),
        _empty(_ROWS, _H),
    )
    bound = cpu_bind(_residual_layer_norm, args)
    spec = bound.config_spec
    assert spec.cute_share_invariant_operand_fires is stages
    spec.cute_share_invariant_operand_fires = True
    code = bound.to_code(_normalized(bound, _config(2, vec=16 // dtype.itemsize)))
    assert ("_shr_img_" in code) is stages
    if not stages:
        assert "fp16 is not" in spec.cute_share_invariant_operand_pin_reason


def test_a_dynamic_row_binds_as_it_did_without_the_knob() -> None:
    # A row of no static extent: the structure offers the field, but no
    # layout is recorded and no seed built, and the seeds read none of the
    # row's sizes (reading a symbolic one guards it, which specializes the
    # kernel): the default config's code is the one without the seeds.
    bound = cpu_bind(_dynamic_layer_norm, _plain_norm_args(768))
    spec = bound.config_spec
    assert spec.cute_share_invariant_operand_sites
    assert spec.cute_share_invariant_operand_fires is False
    assert not any(s.config.get(KEY) for s in spec.compiler_seed_configs)
    code = bound.to_code(spec.default_config())
    with patch(
        "helion._compiler.cute.autotune.heuristics.shared_operand_row_seed_configs",
        return_value=[],
    ):
        plain = cpu_bind(_dynamic_layer_norm, _plain_norm_args(768))
        assert code == plain.to_code(plain.config_spec.default_config())


def test_a_shape_without_the_layout_normalizes_the_knob_off() -> None:
    # At 2048 every config, persistent or rolled, one row or several, that
    # asks for the knob normalizes to its knob-off twin; at 768 the knob
    # stays.
    wide = cpu_bind(_layer_norm, _norm_args(2048))
    for config in (
        _config(1),
        _config(2),
        _config(4, threads=128),
        {**_config(2), "reduction_loops": [1024]},
    ):
        on = _normalized(wide, config).config
        off = _normalized(wide, {**config, KEY: False}).config
        assert on.get(KEY) is False
        assert on == off
    narrow = cpu_bind(_layer_norm, _norm_args(768))
    assert _normalized(narrow, _config(2)).config[KEY] is True


def test_a_provided_true_at_a_shape_without_the_layout_warns_once(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # A provided config's True at 2048 (no 2- or 4-row one-warp layout: 64
    # elements a lane) normalizes off with one warning per binding, naming
    # the reason, and renders the knob-off code; the search's normalization
    # of its own candidates (``_fix_invalid``) stays silent.
    message = "cute_share_invariant_operands=True in the provided config"
    with caplog.at_level(logging.WARNING):
        wide = cpu_bind(_layer_norm, _norm_args(2048))
        assert _normalized(wide, _config(2)).config[KEY] is False
        assert _normalized(wide, _config(4, threads=128)).config[KEY] is False
    warnings = [r.getMessage() for r in caplog.records if message in r.getMessage()]
    assert len(warnings) == 1
    assert "more than 32 elements on each lane of a warp" in warnings[0]
    code = _code(_layer_norm, _norm_args(2048), _config(2))
    assert "_shr_img_" not in code
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        searched = cpu_bind(_layer_norm, _norm_args(2048))
        config = dict(_config(2))
        searched.config_spec.normalize(config, _fix_invalid=True)
        assert config[KEY] is False
    assert not [r for r in caplog.records if message in r.getMessage()]


def test_autotune_multi_takes_shapes_on_both_sides_of_the_layout() -> None:
    # The field depends on the kernel's structure alone, so 768 and 2048
    # wide rows (the knob can fire at one, not the other) have one
    # structural fingerprint and ``autotune_multi`` reaches its search.
    class ReachedSearch(Exception):
        pass

    args = [_norm_args(768), _norm_args(2048)]
    # Bound as ``cpu_bind`` binds, through the kernel's own cache (the keys
    # ``autotune_multi`` reads).
    with patch_target_facts(capability=(10, 0), num_sm=148, is_hip=False):
        bounds = [_layer_norm.bind(arg) for arg in args]
        keys = [
            _layer_norm._get_bound_kernel_cache_key(
                arg, _layer_norm._base_specialization_key(arg)
            )
            for arg in args
        ]
    assert all(key is not None for key in keys)
    assert bounds[0].config_spec.cute_share_invariant_operand_fires
    assert not bounds[1].config_spec.cute_share_invariant_operand_fires
    with (
        patch.object(_layer_norm, "bind", side_effect=bounds),
        patch.object(_layer_norm, "_get_bound_kernel_cache_key", side_effect=keys),
        patch(
            "helion.runtime.kernel._canonicalize_multi_shape_device",
            return_value=torch.device("cuda", 0),
        ),
        patch("helion.runtime.kernel._current_device_index", return_value=0),
        patch("helion.runtime.kernel.target_device_capability", return_value=(10, 0)),
        patch.object(CuteBackend, "autotune", side_effect=ReachedSearch) as search,
        pytest.raises(ReachedSearch),
    ):
        _layer_norm.autotune_multi(args, cache_tag="shared-operand-shapes")
    search.assert_called_once()


def test_autotune_multi_candidates_and_winner_stay_silent(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # The search runs on the 768 anchor's spec, so its candidates may keep
    # the knob on.  One compiled on every case inside the search's candidate
    # context, and the winner every binding takes afterwards, normalize the
    # knob off at 2048 without the provided-config warning, which a user's
    # explicit True there still gets.
    searched: list[object] = []
    args = [_norm_args(768), _norm_args(2048)]
    with patch_target_facts(capability=(10, 0), num_sm=148, is_hip=False):
        bounds = [_layer_norm.bind(arg) for arg in args]
        keys = [
            _layer_norm._get_bound_kernel_cache_key(
                arg, _layer_norm._base_specialization_key(arg)
            )
            for arg in args
        ]
    candidate = helion.Config.from_dict(_config(2))

    def search(anchor: object, multi_args: Any, *rest: object, **kw: object) -> object:
        for bound, _ in multi_args.cases:
            with _searching_candidates():
                bound.compile_config(candidate)
            searched.append(bound)
        return candidate

    message = "cute_share_invariant_operands=True in the provided config"
    with (
        caplog.at_level(logging.WARNING),
        patch.object(_layer_norm, "bind", side_effect=bounds),
        patch.object(_layer_norm, "_get_bound_kernel_cache_key", side_effect=keys),
        patch(
            "helion.runtime.kernel._canonicalize_multi_shape_device",
            return_value=torch.device("cuda", 0),
        ),
        patch("helion.runtime.kernel._current_device_index", return_value=0),
        patch("helion.runtime.kernel.target_device_capability", return_value=(10, 0)),
        patch.object(CuteBackend, "autotune", side_effect=search),
    ):
        winner = _layer_norm.autotune_multi(args, cache_tag="shared-operand-silent")
    assert searched == bounds
    assert winner.config[KEY] is True
    assert not [r for r in caplog.records if message in r.getMessage()]
    # Installed on both bindings: the 2048 one runs the knob-off code.
    for bound, staged in zip(bounds, (True, False), strict=True):
        config = dict(winner.config)
        bound.env.config_spec.normalize(config, _fix_invalid=True)
        assert config[KEY] is staged
    caplog.clear()
    with caplog.at_level(logging.WARNING):
        user = cpu_bind(_layer_norm, _norm_args(2048))
        _normalized(user, _config(2))
        _normalized(user, _config(2))
    assert len([r for r in caplog.records if message in r.getMessage()]) == 1


def test_a_slice_counts_the_elements_it_selects() -> None:
    # Of a dimension of 2, ``0:1`` and ``:1`` select one element and ``:``
    # two.  Of a symbolic dimension (here any non-int), a slice counts as
    # more than one unless its own bounds select at most one: ``:1`` and
    # ``3:4`` do, ``:`` and ``1:`` do not, and neither does a symbolic bound.
    assert not _takes_more_than_one(slice(0, 1), 2)
    assert not _takes_more_than_one(slice(None, 1), 2)
    assert _takes_more_than_one(slice(None, None), 2)
    size = object()
    assert not _takes_more_than_one(slice(None, 1), size)
    assert not _takes_more_than_one(slice(3, 4), size)
    assert _takes_more_than_one(slice(None, None), size)
    assert _takes_more_than_one(slice(1, None), size)
    assert _takes_more_than_one(slice(0, object()), size)


def test_a_one_row_cta_is_unchanged() -> None:
    # One warp a CTA: nothing to share, the groups' loads stay as they were.
    code = _code(_residual_layer_norm, _args(), _config(1))
    assert "block=(32, 1, 1)" in code
    assert "_shr_img_" not in code
    assert "cute.arch.barrier()" not in code
    assert len(_lines(code, "(in2.iterator")) == 3


def test_an_operand_with_a_row_term_is_not_staged() -> None:
    # ``gain[tile_x, :]`` is indexed by the row: each group keeps its loads;
    # ``in2[:]`` beside it stages.
    code = _code(_row_gain_layer_norm, _gain_args(), _config(2))
    assert "_shr_img_" in code
    lead = ast.unparse(_lead_block(code))
    assert "(gain.iterator" not in lead
    assert "(in2.iterator" in lead
    assert all("_shr_img_" not in line for line in _lines(code, "(gain.iterator"))


def test_the_staging_takes_names_the_kernel_does_not_use() -> None:
    # The weight's argument is named ``_shr_val_0``: the staging's
    # temporaries take fresh names and the argument keeps its tensor.
    code = _code(_named_layer_norm, _args(), _config(2))
    lead = _lead_block(code)
    targets = [
        node.targets[0].id
        for node in lead.body
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name)
    ]
    assert targets and "_shr_val_0" not in targets
    assert ast.unparse(lead).count("(_shr_val_0.iterator") == 3
    compile(code, "<staged>", "exec")


@pytest.mark.parametrize(
    ("groups", "threads", "fits", "packets"),
    [(2, 32, 3087, 3), (4, 96, 3221, 1)],
    ids=["2x32", "4x96"],
)
def test_the_staging_declines_past_the_shared_memory_budget(
    groups: int, threads: int, fits: int, packets: int
) -> None:
    # The budget is the backend's final check's limit
    # (``target_facts.max_smem_per_block``: the target's per-block capacity,
    # static allocations capped below sm_90), modelled here: the 3072-byte
    # image, its alignment padding (15 bytes) and, beside the three-warp
    # rows' shared reduce, that reduce's buffers must fit in it.  One byte
    # less keeps every group's global loads.
    config = _config(groups, threads)
    assert "_shr_img_" in _code(_residual_layer_norm, _args(), config, budget=fits)
    code = _code(_residual_layer_norm, _args(), config, budget=fits - 1)
    assert "_shr_img_" not in code
    assert len(_lines(code, "(in2.iterator")) == packets


# A kernel body in the generated form, for the proofs the renders above do
# not reach: two warps a CTA, one 16-byte packet of ``in2`` a lane after a
# row's first load and a loop.
_PACKET = (
    "_cute_load_v16b_if(in2.iterator + cutlass.Int32(reduction_lane_base_1 + "
    "cutlass.Int32(0)) * cutlass.Int32(in2.layout.stride[0]), "
    "reduction_lane_base_1 + cutlass.Int32(0) < {bound}, "
    "ir.VectorType.get([8], cutlass.Uint16.mlir_type))"
)


def _body(*statements: str, setup: tuple[str, ...] = ()) -> ast.FunctionDef:
    source = "\n".join(
        [
            "def k(in0, in2, out0):",
            "    reduction_lane_base_1 = cutlass.Int32(cute.arch.thread_idx()[0]) * 8",
            *(f"    {statement}" for statement in setup),
            (
                "    row = cute.arch.load(in0.iterator + reduction_lane_base_1, "
                "ir.VectorType.get([8], cutlass.Uint16.mlir_type))"
            ),
            "    for i in cutlass.range_constexpr(2):",
            "        acc = row",
            *(f"    {statement}" for statement in statements),
        ]
    )
    (definition,) = ast.parse(source).body
    assert isinstance(definition, ast.FunctionDef)
    return definition


def _stage(definition: ast.FunctionDef, **overrides: Any) -> bool:
    arguments: dict[str, Any] = {
        "thread_block_dims": (32, 2, 1),
        "constexpr_values": {},
        "uniform_names": frozenset(),
        "tensor_element_bytes": {"in0": 2, "in2": 2, "out0": 2},
        "proven_tensor_stride_values": {("in2", 0): 1},
        # Distinct tensors, as separately allocated arguments are proven.
        "proven_disjoint_tensor_pairs": {
            frozenset(pair)
            for pair in (("in0", "in2"), ("in0", "out0"), ("in2", "out0"))
        },
        "footprint": lambda definition: (0, 0),
        "smem_budget": lambda: 232448,
    }
    return share_row_invariant_operands(definition, **{**arguments, **overrides})


def test_overlapping_packets_of_one_tensor_must_be_one_call() -> None:
    # Two packets of in2 over the same elements under different predicates
    # would give the image two values for one element: declined.  The same
    # call twice stages.
    differ = _body(
        f"w0 = {_PACKET.format(bound=256)}", f"w1 = {_PACKET.format(bound=128)}"
    )
    assert not _stage(differ)
    same = _body(
        f"w0 = {_PACKET.format(bound=256)}", f"w1 = {_PACKET.format(bound=256)}"
    )
    assert _stage(same)


def test_the_packed_calls_of_paired_lanes_write_no_memory() -> None:
    # ``pair_lane_math`` runs before this pass, and by default.
    packet = f"w0 = {_PACKET.format(bound=256)}"
    lanes = "(cutlass.Float32(w0[0]), cutlass.Float32(w0[1]))"
    for helper in _LIBRARY_PAIRS.values():
        assert _stage(_body(packet, f"y, y_b = {helper}{lanes}")), helper
    assert _stage(_body(packet, f"y, y_b, s, s_b = {EXP_PAIR_HELPER}{lanes}"))
    assert not _stage(_body(packet, f"y, y_b = _opaque_helper{lanes}"))


def test_two_lanes_of_one_packet_must_read_different_elements() -> None:
    # ``(tid % 16) * 8`` under ``tid < 16``: lanes 0 and 16 address one
    # packet, one of them masked, and both would write it into the image;
    # declined.  ``tid * 8`` under the same predicate stages.
    packet = (
        "_cute_load_v16b_if(in2.iterator + cutlass.Int32(lane) * "
        "cutlass.Int32(in2.layout.stride[0]), "
        "cutlass.Int32(cute.arch.thread_idx()[0]) < 16, "
        "ir.VectorType.get([8], cutlass.Uint16.mlir_type))"
    )
    folded = "lane = (cutlass.Int32(cute.arch.thread_idx()[0]) % 16) * 8"
    assert not _stage(_body(f"w0 = {packet}", setup=(folded,)))
    distinct = "lane = cutlass.Int32(cute.arch.thread_idx()[0]) * 8"
    assert _stage(_body(f"w0 = {packet}", setup=(distinct,)))


@pytest.mark.parametrize(
    "write",
    [
        "_cute_resident_store_vector(in2, 0, acc, 8)",
        "in2[0] = acc",
        "cute.arch.store(out0.iterator + reduction_lane_base_1, acc)",
    ],
    ids=["unnamed-writer", "subscript-store", "store-in-moved-range"],
)
def test_a_write_the_proof_cannot_clear_keeps_the_loads(write: str) -> None:
    # A call that may write memory it does not name, a subscript store into
    # the staged tensor, and any store between the staging point and the
    # staged load decline the staging.
    assert _stage(_body(f"w0 = {_PACKET.format(bound=256)}"))
    assert not _stage(_body(write, f"w0 = {_PACKET.format(bound=256)}"))


@pytest.mark.parametrize(
    "dims", [None, (32, 1, 1), (32, 2, 1)], ids=["inexact", "one-group", "two-groups"]
)
def test_only_a_known_cta_of_several_row_groups_stages(
    dims: tuple[int, int, int] | None,
) -> None:
    # The pass runs on the knob alone: a launch whose shape is not exact, or
    # a CTA of one row group, keeps its loads and its body.
    definition = _body(f"w0 = {_PACKET.format(bound=256)}")
    before = ast.dump(definition)
    assert _stage(definition, thread_block_dims=dims) is (dims == (32, 2, 1))
    assert (ast.dump(definition) == before) is (dims != (32, 2, 1))


def test_a_body_that_returns_keeps_its_loads() -> None:
    # The one barrier before the first staged load must be reached by every
    # thread: a body that may return early is declined.
    returns = _body("if cute.arch.thread_idx()[1] == 1:\n        return", setup=())
    returns.body.append(ast.parse(f"w0 = {_PACKET.format(bound=256)}").body[0])
    assert not _stage(returns)
    assert _stage(_body(f"w0 = {_PACKET.format(bound=256)}"))


_LANE = "cutlass.Int32(cute.arch.thread_idx()[0])"


@pytest.mark.parametrize(
    ("setup", "offset", "staged"),
    [
        # Constexprs are values every lane knows.
        ((), f"{_LANE} * VEC", True),
        ((), f"-(-({_LANE} * 8))", True),
        ((), f"{_LANE} * 8 + 16 - 16", True),
        # A uniform argument is one value for the CTA, but not one the
        # proof can evaluate per lane: the lanes' elements stay unknown.
        ((), f"{_LANE} * 8 + base", False),
        # A name bound twice may differ between the staging point and the
        # load.
        (("lane = 0", f"lane = {_LANE} * 8"), "lane", False),
        # A layout extent is uniform but not a lane value.
        ((), f"{_LANE} * 8 + in2.layout.shape[0]", False),
        # Any other expression form is no lane value.
        ((), f"({_LANE} * 8) if {_LANE} < 32 else 0", False),
    ],
    ids=[
        "constexpr",
        "negated",
        "difference",
        "uniform-argument",
        "rebound-name",
        "layout-extent",
        "conditional",
    ],
)
def test_the_lanes_offsets_the_staging_evaluates(
    setup: tuple[str, ...], offset: str, staged: bool
) -> None:
    packet = _PACKET.replace("reduction_lane_base_1 + cutlass.Int32(0)", offset, 1)
    definition = _body(f"w0 = {packet.format(bound=256)}", setup=setup)
    assert (
        _stage(definition, constexpr_values={"VEC": 8}, uniform_names={"base"})
        is staged
    )


@pytest.mark.parametrize(
    ("predicate", "keywords", "staged"),
    [
        # A conjunction of lane-only compares and a layout extent are one
        # value for each lane in every group.
        ("(reduction_lane_base_1 < 256) and (reduction_lane_base_1 >= 0)", "", True),
        ("reduction_lane_base_1 < in2.layout.shape[0]", "", True),
        # A cache hint is a string keyword, the same for every lane.
        (None, ", cop='cs'", True),
        # A predicate that reads a value the proof does not know per lane
        # (a row count) may differ between group 0 and the others.
        ("reduction_lane_base_1 < rows", "", False),
    ],
    ids=["conjunction", "layout-extent", "cache-hint", "unknown-name"],
)
def test_the_staged_calls_read_lane_values_only(
    predicate: str | None, keywords: str, staged: bool
) -> None:
    pointer = (
        "in2.iterator + cutlass.Int32(reduction_lane_base_1 + cutlass.Int32(0)) "
        "* cutlass.Int32(in2.layout.stride[0])"
    )
    vector = "ir.VectorType.get([8], cutlass.Uint16.mlir_type)"
    call = (
        f"cute.arch.load({pointer}, {vector}{keywords})"
        if predicate is None
        else f"_cute_load_v16b_if({pointer}, {predicate}, {vector})"
    )
    assert _stage(_body(f"w0 = {call}")) is staged


_VECTOR = "ir.VectorType.get([8], cutlass.{carrier}.mlir_type)"


@pytest.mark.parametrize(
    "pointer",
    [
        "pointer",
        "in2.iterator + cutlass.Int32(reduction_lane_base_1) * 2",
    ],
    ids=["no-iterator-sum", "other-product"],
)
def test_an_address_of_another_form_keeps_its_load(pointer: str) -> None:
    # Only ``T.iterator + E * cutlass.Int32(T.layout.stride[0])`` and
    # ``T.iterator + E`` name the element a lane reads.
    vector = _VECTOR.format(carrier="Uint16")
    definition = _body(
        f"w0 = cute.arch.load({pointer}, {vector})", setup=("pointer = in2.iterator",)
    )
    assert not _stage(definition)


def test_two_carriers_of_one_tensor_keep_their_loads() -> None:
    # One image holds a tensor's elements as one carrier: packets of in2 as
    # Uint16 and as BFloat16 integers do not share it.
    uint16 = _PACKET.format(bound=256)
    bf16 = uint16.replace("cutlass.Uint16", "cutlass.BFloat16")
    offset = "reduction_lane_base_1 + cutlass.Int32(0)"
    bf16 = bf16.replace(offset, "reduction_lane_base_1 + cutlass.Int32(256)")
    assert _stage(_body(f"w0 = {uint16}"))
    assert not _stage(_body(f"w0 = {uint16}", f"w1 = {bf16}"))


def test_a_name_bound_past_the_first_loop_keeps_the_loads() -> None:
    # A staged call that reads a name bound after the row's first loop has no
    # staging point ahead of its load.
    packet = _PACKET.replace("reduction_lane_base_1 + cutlass.Int32(0)", "late", 1)
    late = _body("late = reduction_lane_base_1 + 0", f"w0 = {packet.format(bound=256)}")
    assert not _stage(late)


def test_a_collective_before_the_first_loop_is_the_staging_point() -> None:
    # The staged loads go ahead of the first collective after the names they
    # read, a CTA barrier say, not past it at the first loop.
    definition = _body(
        f"w0 = {_PACKET.format(bound=256)}", setup=("cute.arch.sync_threads()",)
    )
    assert _stage(definition)
    texts = [ast.unparse(stmt) for stmt in definition.body]
    lead = next(i for i, text in enumerate(texts) if text.startswith("if "))
    assert lead < texts.index("cute.arch.sync_threads()")


@pytest.mark.parametrize(
    ("disjoint", "staged"),
    [
        (frozenset({frozenset(("in0", "in2")), frozenset(("in2", "out0"))}), True),
        # ``out0`` may be ``in2`` or overlap it: the store ahead of the staging
        # point may write what group 0 would load before the barrier that
        # makes another group's store visible.
        (frozenset({frozenset(("in0", "in2"))}), False),
    ],
    ids=["proven-apart", "may-overlap"],
)
def test_a_store_ahead_of_the_staging_point_must_be_proven_apart(
    disjoint: frozenset[frozenset[str]], staged: bool
) -> None:
    # A store to out0 before the row's first collective sits ahead of the
    # staging point, outside the range the staged loads move over: only a
    # proof that out0 and in2 share no memory lets in2's packets load there.
    definition = _body(
        f"w0 = {_PACKET.format(bound=256)}",
        setup=(
            "cute.arch.store(out0.iterator + reduction_lane_base_1, value)",
            "cute.arch.sync_threads()",
        ),
    )
    before = ast.dump(definition)
    assert _stage(definition, proven_disjoint_tensor_pairs=disjoint) is staged
    assert (ast.dump(definition) == before) is not staged


@helion.kernel(backend="cute", static_shapes=True)
def _looped_row_scale(x: torch.Tensor, w: torch.Tensor, out: torch.Tensor) -> None:
    # A row summed in a device loop over its columns, then scaled by w[:].
    m, n = x.size()
    for tile_m in hl.tile(m):
        total = hl.zeros([tile_m], dtype=torch.float32)
        for tile_n in hl.tile(n):
            total = total + torch.sum(x[tile_m, tile_n].to(torch.float32), -1)
        row = x[tile_m, :].to(torch.float32) * w[:].to(torch.float32)
        out[tile_m, :] = (row / total[:, None]).to(out.dtype)


@helion.kernel(backend="cute", static_shapes=True)
def _operand_writing_norm(x: torch.Tensor, w: torch.Tensor, out: torch.Tensor) -> None:
    # A centered row scaled by w[:], which the kernel also writes.
    m, n = x.size()
    for tile_m in hl.tile(m):
        row = x[tile_m, :].to(torch.float32)
        centered = row - (torch.sum(row, -1) / n)[:, None]
        out[tile_m, :] = (centered * w[:].to(torch.float32)).to(out.dtype)
        w[:] = (w[:].to(torch.float32) * 2.0).to(w.dtype)


@helion.kernel(backend="cute", static_shapes=True)
def _scaled_rows(x: torch.Tensor, w: torch.Tensor, out: torch.Tensor) -> None:
    # A row scaled by w[:], reduced nowhere.
    m, _ = x.size()
    for tile_m in hl.tile(m):
        out[tile_m, :] = (x[tile_m, :].to(torch.float32) * w[:].to(torch.float32)).to(
            out.dtype
        )


@pytest.mark.parametrize(
    ("kernel", "text"),
    [
        (_looped_row_scale, "its row's body branches or loops"),
        (_operand_writing_norm, "it stores into a row-invariant operand"),
        (_scaled_rows, "its row has no reduction"),
    ],
    ids=["device-loop", "written-operand", "no-reduction"],
)
def test_the_knobs_gate_says_why_a_kernel_cannot_stage(
    kernel: helion.Kernel, text: str
) -> None:
    # The gate's warning completes "... and at this shape <text>".
    args = (_bf16(_ROWS, _H), _bf16(_H), _empty(_ROWS, _H))
    bound = cpu_bind(kernel, args)
    assert staging_declines(bound.host_function.device_ir) == text


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="runs the kernel")
@pytest.mark.parametrize(
    ("groups", "threads"), [(2, 32), (4, 32), (4, 96)], ids=["2x32", "4x32", "4x96"]
)
def test_staged_rows_match_the_one_row_cta_bitwise(groups: int, threads: int) -> None:
    # The staged groups read the values group 0 loaded with the same calls:
    # the outputs equal those of the one-row CTA bit for bit, and eager's to
    # bf16 rounding.
    torch.manual_seed(0)
    args = _args(DEVICE)
    bound = _residual_layer_norm.bind(args)
    staged_config = _normalized(bound, _config(groups, threads))
    assert "_shr_img_" in bound.to_code(staged_config)
    reference = [a.clone() for a in args]
    bound.compile_config(_normalized(bound, _config(1, threads, share=False)))(
        *reference
    )
    staged = [a.clone() for a in args]
    bound.compile_config(staged_config)(*staged)
    assert torch.equal(staged[4], reference[4])
    assert torch.equal(staged[5], reference[5])
    x = args[0].float() + args[1].float()
    var, mean = torch.var_mean(x, dim=-1, correction=0, keepdim=True)
    y = (x - mean) * torch.rsqrt(var + 1e-5) * args[2].float() + args[3].float()
    torch.testing.assert_close(staged[5].float(), y, rtol=2e-2, atol=2e-2)


def test_no_carrier_holds_a_row_that_normalization_rolls() -> None:
    # The staging changes persistent rows only.  Normalization rolls the
    # four one-warp rows of a CTA at 512 (a loop of 256) and the two and four
    # at 1024 (loops of 512 and 256), so those are no carriers, and at 1024
    # the knob stays pinned off.  Without the carriers' check of the
    # normalized config both widths take the rolled carriers and 1024 a live
    # knob that changes no code.
    for width, carried in ((512, [[2, 32]]), (1024, [])):
        bound = cpu_bind(_layer_norm, _norm_args(width))
        spec = bound.config_spec
        with bound.env:
            carriers, reason = shared_operand_row_carriers(
                bound.env, bound.host_function.device_ir
            )
        assert [c.config["num_threads"] for c in carriers] == carried
        assert all(
            spec.normalized_config(c).config["reduction_loops"] == [None]
            for c in carriers
        )
    assert spec.cute_share_invariant_operand_fires is False
    assert "normalization keeps neither" in reason


def test_a_row_stored_under_a_new_axis_or_an_ellipsis_is_a_row() -> None:
    # out0[None, tile_x, :] and out0[tile_x, ...] write the residual row as
    # out0[tile_x, :] does: the subscript's dims are read past the None, and
    # the dim the Ellipsis spans is taken whole, so the knob is live and
    # stages there as on the plain store.
    for kernel in (_residual_layer_norm_new_axis, _residual_layer_norm_ellipsis):
        bound = cpu_bind(kernel, _args())
        spec = bound.config_spec
        assert spec.cute_share_invariant_operand_fires, (
            spec.cute_share_invariant_operand_pin_reason
        )
        assert "_shr_img_" in bound.to_code(_normalized(bound, _config(2)))


@helion.kernel(backend="cute", static_shapes=True)
def _row_sums_past_a_none(
    x: torch.Tensor, w: torch.Tensor, b: torch.Tensor, out: torch.Tensor
) -> None:
    # Rows read under a new axis, a weight read whole under one, and a bias
    # under a plain full slice.
    for tile_x in hl.tile(x.size(0)):
        row = x[None, tile_x, :].to(torch.float32)
        scale = w[None, :].to(torch.float32)
        shift = b[:].to(torch.float32)
        out[None, tile_x] = torch.sum(row * scale + shift, -1)


@helion.kernel(backend="cute", static_shapes=True)
def _residual_layer_norm_bias_under_a_new_axis(
    in0: torch.Tensor,
    in1: torch.Tensor,
    in2: torch.Tensor,
    in3: torch.Tensor,
    out0: torch.Tensor,
    out1: torch.Tensor,
) -> None:
    # The residual LayerNorm with its bias read as in3[None, :].
    for tile_x in hl.tile(64):
        tmp0 = in0[tile_x, :].to(torch.float32)
        tmp1 = in1[tile_x, :].to(torch.float32)
        tmp17 = in2[:].to(torch.float32)
        tmp19 = in3[None, :].to(torch.float32)
        tmp2 = tmp0 + tmp1
        out0[tile_x, :] = tmp2.to(torch.bfloat16)
        tmp6 = torch.sum(tmp2, -1) / 768.0
        tmp8 = tmp2 - tmp6.reshape([tile_x, 1])
        tmp11 = torch.sum(tmp8 * tmp8, -1) / 768.0
        tmp14 = torch.rsqrt(tmp11 + 1e-05)
        tmp16 = tmp8 * tmp14.reshape([tile_x, 1])
        out1[tile_x, :] = (tmp16 * tmp17 + tmp19).to(torch.bfloat16)


def test_loads_past_a_none_count_the_dims_they_take() -> None:
    # x[None, tile_x, :] streams x's 768 bf16 elements a row (1536 bytes;
    # before, the full slice sat past x's rank and the row counted 2), and
    # w[None, :] takes the 1-D w whole: no row's stream, and no operand, as
    # the staging takes operands under plain full slices only (b[:]).
    bound = cpu_bind(
        _row_sums_past_a_none,
        (_bf16(_ROWS, _H), _bf16(_H), _bf16(_H), torch.empty(_ROWS)),
    )
    assert _traffic(bound) == (1536, 1536)
    # The LayerNorm's bias under a new axis is not staged, so only the
    # weight's 1536 bytes count against the two 1536-byte rows: the knob
    # stays pinned off on the bytes, as with a missing bias.
    bias_new_axis = cpu_bind(_residual_layer_norm_bias_under_a_new_axis, _args())
    assert _traffic(bias_new_axis) == (1536, 3072)
    spec = bias_new_axis.config_spec
    assert spec.cute_share_invariant_operand_fires is False
    assert "1536 bytes per row are below the 3072" in (
        spec.cute_share_invariant_operand_pin_reason
    )


@helion.kernel(backend="cute", static_shapes=True)
def _copy_under_a_leading_ellipsis(src: torch.Tensor, dst: torch.Tensor) -> None:
    for tile in hl.tile(src.size(2)):
        dst[..., tile] = src[..., tile]


def test_a_store_through_a_leading_ellipsis_writes_the_dims_it_spans() -> None:
    # dst[..., tile] into [2, 3, 32]: the Ellipsis spans dims 0 and 1, which
    # no entry names, so each tile's store writes 6 rows of elements.
    bound = cpu_bind(
        _copy_under_a_leading_ellipsis, (torch.randn(2, 3, 32), torch.empty(2, 3, 32))
    )
    assert bound.host_function is not None
    stores = [
        node
        for graph in bound.host_function.device_ir.graphs
        for node in graph.graph.nodes
        if node.target is store
    ]
    assert stores
    assert all(_stores_a_row(node) for node in stores)


def test_the_widening_stays_out_of_a_cta_whose_operands_are_staged() -> None:
    """A bf16 residual LayerNorm at four rows of 96 threads a CTA: a lane
    reads its weight and its bias through one 16-byte packet each, and
    packed pairs alone read them.  Without ``cute_share_invariant_operands``
    the two packets load as words; under it they keep their carriers and
    group 0 stages them, as it does without the pairs; in a CTA of one row
    group the share pass stages nothing and they load as words again."""
    words = "ir.VectorType.get([4], cutlass.Uint32.mlir_type)"
    with cpu_render_target():
        unshared = _code(
            _residual_layer_norm, _args(), _config(4, threads=96, share=False)
        )
        shared = _code(_residual_layer_norm, _args(), _config(4, threads=96))
        one_group = _code(_residual_layer_norm, _args(), _config(1, threads=96))
    for code in (unshared, shared, one_group):
        assert "_packed_f32x2(" in code
    assert unshared.count(words) == 2 and "_shr_img_" not in unshared
    assert all(
        f"{operand}.iterator" in line
        for operand, line in zip(
            ("in2", "in3"),
            [line for line in unshared.splitlines() if words in line],
            strict=True,
        )
    )
    assert "cutlass.Uint32.mlir_type" not in shared
    assert shared.count("cute.arch.store(_shr_img_") == 2
    assert "block=(96, 1, 1)" in one_group
    assert one_group.count(words) == 2 and "_shr_img_" not in one_group


def test_paired_lanes_and_shared_operand_images_render_on_one_kernel() -> None:
    """Both knobs on the kernel the shared images were measured on (a bf16
    residual LayerNorm, two one-warp rows a CTA): a lane reads its weight
    and bias through the tuple of its three packets, which the widening
    would leave on their 16-bit carriers and does not see (it stays out of
    a CTA whose operands are staged), so group 0 stages all six packets as
    it does without the pairs."""
    with cpu_render_target():
        bound = cpu_bind(_residual_layer_norm, _args())
        config = bound.config_spec.normalized_config(
            helion.Config.from_dict({**_config(2), "cute_pair_lane_math": True})
        )
        assert config.config[KEY] is True
        assert config.config["cute_pair_lane_math"] is True
        code = bound.to_code(config)
    assert "_packed_f32x2(" in code
    assert "cutlass.Uint32.mlir_type" not in code
    assert code.count("cute.arch.store(_shr_img_") == 6
    assert code.count("= cute.arch.load(_shr_img_") == 6
    assert code.count("cute.arch.barrier()") == 1
