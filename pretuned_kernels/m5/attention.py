"""Full, ring and compressed M5 attention with a PyTorch SDPA reference."""

from __future__ import annotations

from functools import cache
from functools import partial
import json
from typing import TYPE_CHECKING

import torch
from torch.nn.functional import scaled_dot_product_attention

from . import attention_configs as cfg
from . import attention_kernels as ops
import helion

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Iterator

CONTEXTS = (512, 1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072)
ROWS = (1, 2, 3, 4, 5, 6, 8, 10, 12, 16, 24, 32, 48, 64)
BF = torch.bfloat16


@cache
def _compile(fn: Callable, config_json: str) -> helion.Kernel:
    return helion.kernel(
        fn,
        backend="metal",
        static_shapes=False,
        config=helion.Config(**json.loads(config_json)),
    )


def _pinned(fn: Callable, config: dict) -> helion.Kernel:
    return _compile(fn, json.dumps(config, sort_keys=True))


def _compressed(slots: int) -> tuple[torch.Tensor, torch.Tensor]:
    shape = (cfg.GROUPS, slots)
    # Four groups of 32: a signed 32-bit bit pattern holds eight 4-bit codes.
    words = torch.randint(0, 256, (*shape, 64), dtype=torch.uint8, device="mps").view(
        torch.int32
    )
    scale = torch.rand(*shape, 4, device="mps") * 0.13 + 0.12
    zero = torch.rand(*shape, 4, device="mps") * 2 - 8.5
    params = torch.stack((scale, zero), dim=-1).flatten(2).half()
    return words, params


def unpack(words: torch.Tensor, params: torch.Tensor) -> torch.Tensor:
    shift = torch.arange(8, device=words.device, dtype=torch.int32) * 4
    values = (
        ((words.unsqueeze(-1) >> shift) & 15).float().reshape(*words.shape[:2], 4, 32)
    )
    scale, zero = params.float().reshape(*words.shape[:2], 4, 2).unbind(-1)
    return ((values + zero.unsqueeze(-1)) * scale.unsqueeze(-1)).flatten(2).to(BF)


# Keep a fixed 512-token max write for comparable timing, and separately
# check the smallest legal dynamic ring for every dispatch band.
TIMED_RING = cfg.WINDOW + 512 - 1


def mask_for(
    rows: int, live: int, window: int, device: str, ring: int = TIMED_RING
) -> torch.Tensor:
    # Physical slot order. The latest writer of slot s is the last p < live
    # satisfying p % ring == s. Slots not yet written have a negative p.
    slots = ring if window else live
    key = torch.arange(slots, device=device, dtype=torch.int32)
    if window:
        key = live - 1 - ((live - 1 - key) % slots)
    query = torch.arange(live - rows, live, device=device, dtype=torch.int32)[:, None]
    seen = (key >= 0) & (key <= query)
    if window:
        seen &= key > query - window
    return seen


def _make(
    rows: int,
    live: int,
    window: int,
    compressed: bool,
    chunks: int,
    config: dict,
    merge_config: dict,
    ring: int = TIMED_RING,
) -> tuple[Callable, Callable]:
    pos = torch.arange(live - rows, live, device="mps", dtype=torch.int64)
    q = torch.randn(cfg.GROUPS, cfg.HPG * rows, cfg.HEAD_DIM, device="mps", dtype=BF)
    mask = mask_for(rows, live, window, "mps", ring)
    if compressed:
        kc, kp = _compressed(live)
        vc, vp = _compressed(live)
        split = _pinned(ops.q4kv_partial, config)
        merge = _pinned(ops.gqa_attention_combine, merge_config)
        args = (q, kc, kp, vc, vp, pos, cfg.SCALE, chunks)
        like = q
    else:
        shape = (cfg.GROUPS, ring if window else live, cfg.HEAD_DIM)
        k = torch.randn(shape, device="mps", dtype=BF)
        v = torch.randn(shape, device="mps", dtype=BF)
        split = _pinned(
            ops.cache_ring_attention_partial
            if window
            else ops.cache_flat_attention_partial,
            config,
        )
        merge = _pinned(ops.attention_combine, merge_config)
        args = (q, k, v, pos, cfg.SCALE, chunks) + ((window,) if window else ())
        like = torch.empty_like(q.view(cfg.GROUPS, cfg.HPG, rows, cfg.HEAD_DIM))

    def run() -> torch.Tensor:
        o, lse = split(*args)
        return merge(o, lse, like).view_as(q)

    def reference() -> torch.Tensor:
        keys, values = (unpack(kc, kp), unpack(vc, vp)) if compressed else (k, v)
        # Treat G as batch, HPG as heads; broadcast rather than storing 16
        # separate copies of the same K/V. The mask is bottom-right causal.
        return scaled_dot_product_attention(
            q.view(cfg.GROUPS, cfg.HPG, rows, cfg.HEAD_DIM),
            keys[:, None],
            values[:, None],
            # Use PyTorch's default scale as an independent check of the kernel.
            attn_mask=mask,
        ).reshape_as(q)

    return run, reference


def cases() -> Iterator[dict]:
    for i, (window, (lo, hi), (start, end), name, chunks, merge) in enumerate(
        cfg.CHAINS
    ):
        for rows in ROWS:
            for live in CONTEXTS:
                if lo <= rows <= hi and start <= live - rows <= end:
                    yield {
                        "kernel": "attention_bf16_swa"
                        if window
                        else "attention_bf16_global",
                        "case": f"t{rows}_kv{live}",
                        "chain": f"B{i:02}",
                        "baseline": "torch_sdpa",
                        "tol": 0.02,
                        "bytes": min(live, window or live) * 1024,
                        "make": partial(
                            _make,
                            rows,
                            live,
                            window,
                            False,
                            chunks,
                            cfg.PARTIALS[name],
                            cfg.COMBINES[merge],
                        ),
                    }
    ranges = {
        1: [(lo, hi, chunks, cfg.PARTIAL) for lo, hi, chunks in cfg.LIVES],
        **cfg.VERIFY,
    }
    i = 0
    for rows, bands in ranges.items():
        for lo, hi, chunks, config in bands:
            for live in CONTEXTS:
                if lo <= live <= hi:
                    yield {
                        "kernel": "attention_int4_global",
                        "case": f"t{rows}_kv{live}",
                        "chain": f"Q{i:02}",
                        "baseline": "torch_dequant_sdpa",
                        "tol": 0.02,
                        "bytes": live * 256,
                        "make": partial(
                            _make, rows, live, 0, True, chunks, config, cfg.COMBINE
                        ),
                    }
            i += 1
