"""Build device inputs, independent FP32 answers and two graph-capturable calls."""

from __future__ import annotations

from itertools import accumulate
import math
from typing import TYPE_CHECKING
from typing import NamedTuple

from pretuned_kernels.int4_int8_gate_up_cute.int4_int8_gate_up_cute import (
    int4_int8_gate_up_cute,
)
from pretuned_kernels.int4_int8_gemm_cute import int4_int8_gemm_cute as gemm
import torch
import torch.nn.functional as F

from . import bf16_kv_attention as bf16
from . import nvfp4_pool_attention as nvfp4
from .cases import Attention
from .cases import Linear
import helion

if TYPE_CHECKING:
    from collections.abc import Callable


class Trial(NamedTuple):
    candidate: Callable[[], torch.Tensor]
    reference: Callable[[], torch.Tensor]
    expected: torch.Tensor


def _flash(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, info: torch.Tensor, window: int
) -> Callable[[], torch.Tensor]:
    """Prepare chronological, predecoded K/V for PyTorch's packed FlashAttention."""
    from torch.nn.attention import SDPBackend
    from torch.nn.attention import sdpa_kernel
    from torch.nn.attention.varlen import varlen_attn

    q_lengths, k_lengths, keys, values = [], [], [], []
    for start, length, col, end in info.tolist():
        if not length:
            continue
        # The only omitted segment in the workload is a trailing decode row.
        assert start == sum(q_lengths)
        first = max(0, end - length - window + 1) if window else 0
        slots = torch.arange(first, end, device=q.device) % k.size(0)
        keys.append(k[slots, col])
        values.append(v[slots, col])
        q_lengths.append(length)
        k_lengths.append(end - first)
    query = q[:, : sum(q_lengths)].transpose(0, 1).contiguous()
    key, value = torch.cat(keys), torch.cat(values)
    cu_q, cu_k = (
        torch.tensor(
            list(accumulate(lengths, initial=0)), device=q.device, dtype=torch.int32
        )
        for lengths in (q_lengths, k_lengths)
    )

    def run() -> torch.Tensor:
        with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            result = varlen_attn(
                query,
                key,
                value,
                cu_q,
                cu_k,
                max(q_lengths),
                max(k_lengths),
                window_size=(window - 1, 0),
                enable_gqa=True,
            )
        return result.transpose(0, 1)

    return run


def attention_inputs(
    case: Attention, device: str
) -> tuple[tuple[object, ...], torch.Tensor, torch.Tensor, torch.Tensor]:
    """Kernel arguments and the logical BF16 pool/table for both references."""
    t = case.t
    window = 2048 if case.sliding else 0
    end = case.history + t
    rows = 6143 if window else end
    pitch = 5 if case.segmented else (2 if window else 1)
    packing = [(0, t, 0, end)]
    if case.segmented:
        packing = [(0, t - 34, 3, end - 34), (t - 34, 33, 1, 513), (t - 1, 1, 2, 241)]
        rows = max(rows, 513)
    q, k, v, info, _, scale = bf16.bf16_kv_attention_args(
        t,
        end,
        window,
        rows,
        packing=packing,
        columns=pitch,
        segments=32 if case.segmented else 2,
        device=device,
    )
    if not case.segmented:
        return (q, k, v, info, window, scale), k, v, info

    start, length, kv_end, base, stride = bf16.varlen_arguments(info, pitch)
    if not window and not case.nvfp4:
        # Global BF16 leaves segments shorter than 17 to a separate SDPA call.
        length = torch.where(length < 17, 0, length)
        info[:, 1] = length
    tail = (window, rows if window else 0, scale)
    if case.nvfp4:
        k, v = (nvfp4.quantize_nvfp4_pool_rows(x) for x in (k, v))
        tail = (scale,)
    # 16 sequences + a spare column declared, but compacted to physical pitch 5.
    # The excess storage contains NaNs (0xff in the packed case).
    flat = [bf16.at_physical_pitch(x, 17).flatten(0, 1) for x in (k, v)]
    args = (q, *flat, start, length, kv_end, base, stride, *tail)
    if case.nvfp4:
        k, v = (nvfp4.decode_nvfp4_pool_rows(x) for x in (k, v))
    return args, k, v, info


def attention(case: Attention) -> Trial:
    args, k, v, info = attention_inputs(case, "cuda")
    fn = bf16.bf16_kv_prefill_attention_one_segment
    if case.segmented:
        fn = (
            nvfp4.nvfp4_pool_varlen_prefill_attention
            if case.nvfp4
            else bf16.bf16_kv_varlen_prefill_attention
        )
    kernel = helion.kernel(
        fn,
        backend="cute",
        static_shapes=False,
        autotune_effort="none",
        force_autotune=False,
        autotune_config_overrides={},
        config=helion.Config(**case.config),
        ignore_warnings=[helion.exc.FastMathUnused],
    )
    q, window = args[0], 2048 if case.sliding else 0
    expected = bf16.bf16_kv_attention_reference(q, k, v, info, window, args[-1])
    return Trial(lambda: kernel(*args), _flash(q, k, v, info, window), expected)


def _project(x: torch.Tensor, weight: torch.Tensor, gated: bool) -> torch.Tensor:
    y = F.linear(x, weight)
    if not gated:
        return y
    gate, up = y.chunk(2, dim=1)
    return F.silu(gate) * up


def linear_reference(
    args: tuple[torch.Tensor, ...], gated: bool
) -> tuple[Callable[[], torch.Tensor], torch.Tensor]:
    """Dequantize directly, without using the supplied group sums or centered dot."""
    codes, a_scale, _, packed, scale, offset = args
    x = codes.float() * a_scale.float()[:, None]
    n, groups = scale.shape
    # gemm.reference_rows samples in the standalone check. For all rows of
    # the full prefill chunk, avoid its [M, N, groups] double intermediates.
    # Keep only one FP32 weight tile live at a time, even at N=202048.
    y = x.new_empty((x.size(0), n))
    for start in range(0, n, 4096):
        rows = slice(start, start + 4096)
        q = (
            gemm.unpack_codes(packed[rows])
            .float()
            .view(-1, groups, x.size(1) // groups)
        )
        w = (
            (q + offset[rows, :, None].float()) * scale[rows, :, None].float()
        ).flatten(1)
        y[:, rows] = F.linear(x, w)
    if gated:
        gate, up = y.chunk(2, dim=1)
        y = F.silu(gate) * up
    activation, weight = gemm.dequantize(args)
    return lambda: _project(activation, weight, gated), y


def linear(case: Linear) -> Trial:
    args = gemm.make_inputs(
        case.m, case.n * (2 if case.gated else 1), case.k, case.group_size
    )
    fn = int4_int8_gate_up_cute.fn if case.gated else gemm.int4_int8_gemm_cute.fn
    kernel = helion.kernel(
        fn,
        backend="cute",
        static_shapes=case.static,
        autotune_effort="none",
        force_autotune=False,
        autotune_config_overrides={},
        config=helion.Config(**case.config) if case.config else None,
        dot_precision="tf32x3",
        ignore_warnings=[helion.exc.FastMathUnused],
    )
    return Trial(lambda: kernel(*args), *linear_reference(args, case.gated))


def check(
    actual: torch.Tensor,
    expected: torch.Tensor,
    case: Attention | Linear,
    *,
    reference: bool = False,
) -> tuple[float, float]:
    if actual.shape != expected.shape or actual.dtype != torch.bfloat16:
        raise ValueError(
            f"{case.name}: expected BF16 {expected.shape}, got {actual.dtype} {actual.shape}"
        )
    error = (actual.float() - expected).abs()
    relative = (error.norm() / expected.norm()).item()
    maximum = error.max().item()
    # The dense linear baseline rounds *both inputs* to BF16. The candidate
    # rounds only its output (gate/up also rounds both projections and SiLU).
    limit = 0.005
    if isinstance(case, Linear):
        limit = 0.02 if reference else (0.006 if case.gated else 0.003)
    if not math.isfinite(relative) or relative > limit:
        raise ValueError(
            f"{case.name} ({reference=}): relative L2 {relative} > {limit}, max abs {maximum}"
        )
    if isinstance(case, Attention):
        torch.testing.assert_close(actual.float(), expected, atol=0.02, rtol=0.02)
    elif not reference:
        factor = 4 if case.gated else 1
        bound = factor * (expected.abs() * 2**-7 + expected.abs().max() * 2**-12)
        if (error > bound).any():
            raise ValueError(
                f"{case.name}: element outside BF16 bound, max abs {maximum}"
            )
    return relative, maximum
