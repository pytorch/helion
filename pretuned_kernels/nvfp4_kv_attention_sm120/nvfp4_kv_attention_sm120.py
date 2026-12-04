"""GQA prefill attention over an NVFP4 KV cache for SM120 (RTX 50xx, RTX PRO Blackwell) -- Helion CuTe backend.

The attention of ExecuTorch's NVFP4 LLM prefill (``triton::nvfp4_sdpa``): ``q [Hq, Lq, 128]`` BF16 queries over a
KV cache of ``Hkv`` heads whose key and value rows are NVFP4 (E2M1 codes packed two per byte, an E4M3 scale per 16
values and an FP32 scale per row), causal on a global layer (``window == 0``, a cache of ``Lk`` positions) or
sliding-window on a local one (a ring of ``Lk`` slots, key ``pos`` in slot ``pos % Lk``). ``pos`` is an int32
device tensor ``[kv_len, q_offset]``, so one compiled kernel serves every chunk of a chunked prefill. The kernel is
a copy of ``helion._testing.nvfp4_kv_attention.nvfp4_kv_prefill_attention`` (its E2M1 decode imported from
there), kept identical to it by ``test_pretuned_sm120``: the AOT runtime finds a kernel's heuristic beside the file
that defines it.

On SM120 the CuTe backend proves the kernel op for op (``helion._compiler.cute.nvfp4_attention_sm120``) and
replaces it with one launch of a flash-attention kernel: f16 ``mma.sync`` with the K and V tiles decoded in
registers (``cvt.rn.f16x2.e2m1x2``), every decoded tile feeding the ``Hq / Hkv`` q heads of its kv head. The
checked-in heuristic (``_helion_aot_nvfp4_kv_attention_sm120_cuda_sm120.py``) holds the key block, sweep direction
and warps that a sweep on an RTX 5080 selected. The entry ships no heuristic for another GPU, so ``pretuned_kernels/run.py`` runs it on
SM120 alone.

The cases are the model's prefill (32 q / 2 kv heads of 128, 4096 queries; sliding layers a 2048-key window over a
6143-slot ring, global layers an 8192-position cache) at kv_len 4096 and 8192 (the second 4096-token chunk). The
baselines read a BF16 copy of the decoded cache in position order with its kv heads expanded to the q heads (made
once per case, outside the timed region; four times the cache's size, before the expansion): PyTorch's
``scaled_dot_product_attention`` with a boolean mask of the visible keys, and ``flex_attention`` compiled with the
same mask as a block mask.
"""

from __future__ import annotations

import functools
import os
import sys
from typing import TYPE_CHECKING

import torch
from torch.nn.attention.flex_attention import create_block_mask
from torch.nn.attention.flex_attention import flex_attention
import torch.nn.functional as F

import helion
from helion._testing.nvfp4_kv_attention import _e2m1
from helion._testing.nvfp4_kv_attention import decode_nvfp4_rows
from helion._testing.nvfp4_kv_attention import nvfp4_kv_attention_args
from helion._testing.nvfp4_kv_attention import nvfp4_kv_attention_reference
import helion.language as hl

if TYPE_CHECKING:
    from collections.abc import Callable


# The plan keeps the accurate exp2 and division unless ``fast_math`` (``ex2.approx.ftz``): the model's attention
# is accurate.
@helion.aot_kernel(
    backend="cute", static_shapes=True, ignore_warnings=[helion.exc.FastMathUnused]
)
def nvfp4_kv_attention_sm120(
    q: torch.Tensor,
    kq: torch.Tensor,
    ks: torch.Tensor,
    kg: torch.Tensor,
    vq: torch.Tensor,
    vs: torch.Tensor,
    vg: torch.Tensor,
    pos: torch.Tensor,
    window: int,
    scale: float,
) -> torch.Tensor:
    """Causal (``window == 0``) or sliding-window attention of ``q [Hq, Lq, D]`` over the NVFP4 KV cache: a
    line-for-line copy of ``helion._testing.nvfp4_kv_attention.nvfp4_kv_prefill_attention`` (see its docstring),
    which the SM120 plan's structural matcher follows op for op."""
    hq, lq, d = q.size()
    hkv, lk, _ = kq.size()
    d = hl.specialize(d)
    groups = hl.specialize(hq // hkv)
    window = hl.specialize(window)
    q4 = q.view(hkv, groups, lq, d)
    out = torch.empty_like(q)
    o4 = out.view(hkv, groups, lq, d)
    block_n = hl.register_block_size(16, 128)
    for tile_h, tile_m in hl.tile([hkv, lq], block_size=[1, None]):
        kvh = tile_h.begin
        bm = tile_m.block_size
        q16 = q4[kvh, :, tile_m, :].to(torch.float16).reshape(groups * bm, d)
        kv_len = pos[0]
        q_offset = pos[1]
        if window == 0:
            kv_len = torch.clamp(kv_len, max=lk)  # the flat cache holds lk positions
        qpos = q_offset + tile_m.index
        m_i = hl.full([groups * bm], float("-inf"), dtype=torch.float32)
        l_i = hl.zeros([groups * bm], dtype=torch.float32)
        acc = hl.zeros([groups * bm, d], dtype=torch.float32)
        end = torch.minimum(q_offset + tile_m.begin + tile_m.block_size, kv_len)
        if window > 0:
            # the oldest key the first row sees that the ring of lk slots still holds
            start = torch.clamp(
                torch.maximum(q_offset + tile_m.begin - window + 1, kv_len - lk), min=0
            )
        else:
            start = torch.zeros_like(end)
        for tile_n in hl.tile(start, end, block_size=block_n):  # pyrefly: ignore[no-matching-overload]
            key = tile_n.index
            slot = key % lk if window > 0 else key
            kc = kq[kvh, slot, :].to(torch.int32)
            ksf = ks[kvh, slot, :].view(torch.float8_e4m3fn).to(torch.float32)
            ksb = (
                ksf[:, :, None]
                .expand(tile_n.block_size, d // 16, 8)
                .reshape(tile_n.block_size, d // 2)
            )
            k_lo = (_e2m1(kc & 15) * ksb).to(torch.float16)
            k_hi = (_e2m1(kc >> 4) * ksb).to(torch.float16)
            k16 = hl.join(k_lo, k_hi).reshape(tile_n.block_size, d)
            qk = hl.dot(q16, k16.T, out_dtype=torch.float32)
            gk = kg[kvh, slot]
            # exp2 form: log2(e) folded into the per-key score scale
            qk = qk * (gk * (scale * 1.4426950408889634))[None, :]
            visible = (key[None, :] <= qpos[:, None]) & (key[None, :] < end)
            if window > 0:
                visible = visible & (key[None, :] > qpos[:, None] - window)
            vis3 = (
                visible[None, :, :]
                .expand(groups, bm, tile_n.block_size)
                .reshape(groups * bm, tile_n.block_size)
            )
            qk = torch.where(vis3, qk, float("-inf"))
            m_ij = torch.maximum(m_i, torch.amax(qk, -1))
            safe_m = torch.where(m_ij > float("-inf"), m_ij, 0.0)
            p = torch.exp2(qk - safe_m[:, None])
            alpha = torch.exp2(m_i - safe_m)
            l_i = l_i * alpha + torch.sum(p, -1)
            vc = vq[kvh, slot, :].to(torch.int32)
            vsf = vs[kvh, slot, :].view(torch.float8_e4m3fn).to(torch.float32)
            gv = vg[kvh, slot]
            vs16 = (vsf * gv[:, None]).to(torch.float16).to(torch.float32)
            vsb = (
                vs16[:, :, None]
                .expand(tile_n.block_size, d // 16, 8)
                .reshape(tile_n.block_size, d // 2)
            )
            v_lo = (_e2m1(vc & 15) * vsb).to(torch.float16)
            v_hi = (_e2m1(vc >> 4) * vsb).to(torch.float16)
            v16 = hl.join(v_lo, v_hi).reshape(tile_n.block_size, d)
            acc = hl.dot(p.to(torch.float16), v16, acc=acc * alpha[:, None])
            m_i = m_ij
        inv_l = torch.where(l_i > 0, 1.0 / l_i, 0.0)
        o4[kvh, :, tile_m, :] = (
            (acc * inv_l[:, None]).to(out.dtype).reshape(groups, bm, d)
        )
    return out


# (Lq, kv_len, window, Lk): sliding and global layers of the model's prefill, at kv_len 4096 (the first 4096-token
# chunk) and 8192 (the second, whose sliding layers wrap the ring).
SHAPES = [
    (4096, 4096, 2048, 6143),
    (4096, 4096, 0, 8192),
    (4096, 8192, 2048, 6143),
    (4096, 8192, 0, 8192),
]


def make_inputs(
    lq: int, kv_len: int, window: int, lk: int, *, device: torch.device | str = "cuda"
) -> tuple[object, ...]:
    """``(q, kq, ks, kg, vq, vs, vg, pos, window, scale)`` for 32 q / 2 kv heads of 128, the queries the last
    ``lq`` positions (``helion._testing.nvfp4_kv_attention.nvfp4_kv_attention_args``)."""
    return nvfp4_kv_attention_args(lq, kv_len, window, lk, device=device)


def relative_error(actual: torch.Tensor, expected: torch.Tensor) -> float:
    return ((actual.float() - expected).norm() / expected.norm()).item()


def check(actual: torch.Tensor, args: tuple[object, ...]) -> None:
    """Against the FP32 attention over the decoded cache, as ``test_cute_nvfp4_attention_sm120`` checks the plan."""
    error = relative_error(actual, nvfp4_kv_attention_reference(*args))
    assert error < 5e-3, f"relative error {error:.2e}"


def _decoded_cache(
    args: tuple[object, ...],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(BF16 keys, BF16 values, visible mask): the positions the cache holds in order (a ring's
    ``max(0, kv_len - Lk) .. kv_len - 1``; a flat cache's first ``min(kv_len, Lk)``), the kv heads expanded to the
    q heads, and ``[Lq, keys]`` the keys each query sees."""
    q, kq, ks, kg, vq, vs, vg, pos, window, _scale = args
    assert isinstance(q, torch.Tensor) and isinstance(pos, torch.Tensor)
    assert isinstance(kq, torch.Tensor) and isinstance(window, int)
    hq, lq, _ = q.shape
    hkv, lk, _ = kq.shape
    kv_len, q_offset = (int(v) for v in pos.tolist())
    if window == 0:
        # the flat cache holds lk positions, as the kernel clamps
        kv_len = min(kv_len, lk)
    first = max(0, kv_len - lk)
    key = torch.arange(first, kv_len, device=q.device)
    slot = key % lk
    groups = hq // hkv
    keys = decode_nvfp4_rows(kq, ks, kg)[:, slot]  # pyrefly: ignore[bad-argument-type]
    values = decode_nvfp4_rows(vq, vs, vg)[:, slot]  # pyrefly: ignore[bad-argument-type]
    qpos = q_offset + torch.arange(lq, device=q.device)
    visible = key[None, :] <= qpos[:, None]
    if window > 0:
        visible &= key[None, :] > qpos[:, None] - window
    expand = functools.partial(torch.repeat_interleave, repeats=groups, dim=0)
    return (
        expand(keys).to(torch.bfloat16).contiguous(),
        expand(values).to(torch.bfloat16).contiguous(),
        visible,
    )


@functools.cache
def _compiled_flex_attention() -> Callable[..., torch.Tensor]:
    return torch.compile(flex_attention, dynamic=False)


def baselines(args: tuple[object, ...]) -> list[tuple[str, Callable[[], object]]]:
    """SDPA with a boolean mask and compiled ``flex_attention`` with a block mask, over the BF16 copy of the
    decoded cache."""
    q = args[0]
    scale = args[9]
    assert isinstance(q, torch.Tensor) and isinstance(scale, float)
    keys, values, visible = _decoded_cache(args)
    q4, k4, v4 = q[None], keys[None], values[None]
    mask = visible[None, None]

    def sdpa() -> torch.Tensor:
        return F.scaled_dot_product_attention(q4, k4, v4, attn_mask=mask, scale=scale)

    def mask_mod(
        b: torch.Tensor, h: torch.Tensor, q_idx: torch.Tensor, kv_idx: torch.Tensor
    ) -> torch.Tensor:
        return visible[q_idx, kv_idx]

    block_mask = create_block_mask(
        mask_mod, None, None, visible.shape[0], visible.shape[1], device=q.device
    )
    flex = _compiled_flex_attention()

    def flex_call() -> torch.Tensor:
        return flex(q4, k4, v4, block_mask=block_mask, scale=scale)

    return [("sdpa", sdpa), ("flex", flex_call)]


def use_cudagraph() -> bool:
    """Whether main() benchmarks under CUDA graphs (read by pretuned_kernels/run.py).

    True, as for the SM120 GEMM entries: main() captures each implementation's call in a CUDA graph once per case
    and times the replays (``_bench.bench_pre_captured_cudagraphs``: the L2 cleared before each replay, the
    implementations in a balanced order). A prefill call takes milliseconds, so a replay and an uncaptured call read
    the same."""
    return True


def correctness_check(shapes: list[tuple[int, int, int, int]] | None = None) -> None:
    """Check the kernel against the FP32 reference."""
    for shape in shapes or SHAPES:
        args = make_inputs(*shape)
        check(nvfp4_kv_attention_sm120(*args), args)


def main(verbose: bool = True) -> dict:
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from _bench import captured_replay
    from _bench import run_sweep

    def make_calls(shape: tuple[int, int, int, int]) -> tuple:
        args = make_inputs(*shape)
        check(nvfp4_kv_attention_sm120(*args), args)
        calls = baselines(args)
        for name, call in calls:
            # The baselines compute the same attention (over BF16 rather than FP16-rounded keys and values).
            error = relative_error(call()[0], nvfp4_kv_attention_reference(*args))  # pyrefly: ignore[bad-index]
            assert error < 1e-2, f"{name}: relative error {error:.2e}"

        captured = [(name, captured_replay(call)) for name, call in calls]
        lq, kv_len, window, lk = shape
        return (
            captured_replay(lambda: nvfp4_kv_attention_sm120(*args)),
            captured,
            f"{lq:>6d}  {kv_len:>6d}  {window:>6d}  {lk:>6d}",
        )

    return run_sweep(
        SHAPES,
        make_calls,
        # The closures replay graphs captured beforehand (no capture nested in the timer's).
        use_cudagraph=False,
        pre_captured_cudagraph=True,
        verbose=verbose,
        shape_header=f"{'Lq':>6s}  {'kv_len':>6s}  {'window':>6s}  {'Lk':>6s}",
    )


if __name__ == "__main__":
    main()
