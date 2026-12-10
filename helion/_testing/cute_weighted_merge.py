"""Probe FP32 rounding in the direct partial store and split-weighted merge."""

from __future__ import annotations

import importlib
from typing import cast

import cutlass
from cutlass import cute
from cutlass.cute.runtime import from_dlpack
import torch

from helion._compiler.cute._gathered_softmax_runtime import _store_normalized_pair
from helion._compiler.cute._gathered_softmax_runtime import split_weighted_merge
from helion._compiler.cute._split_weighted_merge_runtime import (
    parallel_split_weighted_merge,
)
from helion._compiler.cute.split_merge_layout import merge_scratch_bytes

cuda = importlib.import_module("cuda.bindings.driver")


@cute.kernel
def _store_partial_pair(
    values: cute.Tensor, out: cute.Tensor, fast_math: cutlass.Constexpr
) -> None:
    if cute.arch.thread_idx()[0] == 0:
        address = cutlass.Int64(cast("cute.Pointer", out.iterator).toint())
        _store_normalized_pair(
            address, values[0], values[1], cutlass.Float32(1), fast_math
        )


@cute.jit
def _launch_partial_pair(
    values: cute.Tensor,
    out: cute.Tensor,
    fast_math: cutlass.Constexpr,
    stream: cuda.CUstream,
) -> None:
    _store_partial_pair(values, out, fast_math).launch(
        grid=(1, 1, 1), block=(32, 1, 1), stream=stream
    )


def store_partial_pair(
    values: torch.Tensor, out: torch.Tensor, *, fast_math: bool
) -> None:
    _launch_partial_pair(
        from_dlpack(values),
        from_dlpack(out),
        fast_math,
        cuda.CUstream(torch.cuda.current_stream().cuda_stream),
    )


@cute.kernel
def _merge_one(
    scores: cute.Tensor,
    partials: cute.Tensor,
    out: cute.Tensor,
    live: cutlass.Int32,
    fast_math: cutlass.Constexpr,
    parallel_rows: cutlass.Constexpr,
    capacity: cutlass.Constexpr,
) -> None:
    if cutlass.const_expr(parallel_rows):
        x, y, _ = cute.arch.block_idx()
        parallel_split_weighted_merge(
            scores,
            partials,
            out,
            y * parallel_rows,
            x * 32,
            live,
            parallel_rows,
            32,
            capacity,
            fast_math,
        )
        return
    split_weighted_merge(
        scores,
        partials,
        out,
        cutlass.Int32(0),
        cutlass.Int32(0),
        live,
        fast_math=fast_math,
    )


@cute.jit
def _launch_merge_one(
    scores: cute.Tensor,
    partials: cute.Tensor,
    out: cute.Tensor,
    live: cutlass.Int32,
    fast_math: cutlass.Constexpr,
    parallel_rows: cutlass.Constexpr,
    capacity: cutlass.Constexpr,
    grid: cutlass.Constexpr,
    smem: cutlass.Constexpr,
    stream: cuda.CUstream,
) -> None:
    _merge_one(scores, partials, out, live, fast_math, parallel_rows, capacity).launch(
        grid=grid, block=(128, 1, 1), smem=smem, stream=stream
    )


def merge_one(
    scores: torch.Tensor,
    partials: torch.Tensor,
    output: torch.Tensor,
    live: int,
    fast_math: bool,
    *,
    parallel_rows: int = 0,
) -> None:
    grid = (
        (output.size(1) // 32, output.size(0) // parallel_rows, 1)
        if parallel_rows
        else (1, 1, 1)
    )
    smem = (
        merge_scratch_bytes(parallel_rows, 32, scores.size(0)) if parallel_rows else 272
    )
    _launch_merge_one(
        from_dlpack(scores),
        from_dlpack(partials),
        from_dlpack(output),
        cutlass.Int32(live),
        fast_math,
        parallel_rows,
        scores.size(0),
        grid,
        smem,
        cuda.CUstream(torch.cuda.current_stream().cuda_stream),
    )
