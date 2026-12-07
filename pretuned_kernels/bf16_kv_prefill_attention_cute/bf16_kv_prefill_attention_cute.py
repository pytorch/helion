"""GQA-packed prefill attention over a BF16 KV pool for RTX 50-series GPUs (sm120) -- Helion CuTe backend.

The kernel computes the prefill attention of one sequence over a KV pool in the batched-sequence layout of
ExecuTorch's off-graph KV cache: each sequence keeps its keys and values in its own column of a
``[rows, columns, H_kv, D]`` BF16 storage, at row ``position % rows`` on a sliding-window layer (a ring) and at row
``position`` on a global layer (a flat history).  The step's segment comes at run time from ``seq_info``, the int32
``[S, 4]`` table of ``(q_start, q_len, col, kv_end)`` rows; the kernel serves the first (``q_start`` 0): query row
``r < q_len`` is position ``kv_end - q_len + r`` and attends column ``col``, rows past ``q_len`` give zeros.  One
compiled kernel serves every chunk of a chunked prefill; the window is a compile-time constant (one kernel per layer
kind).  The source is ``helion._testing.bf16_kv_attention.bf16_kv_prefill_attention``, op for op.

On sm120 the CuTe backend proves the kernel and lowers it to its whole-root BF16-KV attention plan
(``bf16_kv_attention_sm120``): one warp per query position and the 16 q heads of a kv head, bf16 m16n8k16 MMAs, K/V
blocks staged through shared memory with cp.async, and the last position groups' keys split across a CTA's warps
(``cute_bf16_kv_attn_tail``).  The checked-in configs are the best of a sweep of that knob on an RTX 5090 (other knobs
at their defaults), per layer kind.

Shapes: prefill chunks of 4096 query rows of one sequence, 32 q / 2 kv heads, head dim 128, a two-column pool; a
sliding layer (window 2048 over a 6143-row ring) at kv_end 4096 and 8192, and a global layer (a flat history of 16384
rows) at kv_end 4096, 8192 and 16384.  Baselines, both over the visible keys gathered into contiguous
``[1, H_kv, L, D]`` tensors outside the timed region: PyTorch SDPA (flash or memory-efficient attention with the
causal mask aligned to the last key where the mask is causal only, memory-efficient attention with a boolean mask built
once where the window cuts keys; K/V repeated per q head, once, if the backend refuses grouped-query attention) and
compiled flex attention.  main() checks each baseline's result against the fp32 reference before it times it.

``bf16_kv_prefill_attention_cute_dynamic`` takes the query length T at run time: the same kernel with
``static_shapes=False`` (it specializes every other size and every stride the plan's launch bakes in), whose one
compiled launch serves every T of an alignment class, at the config of T's range for the pool
(``_t_ranges_bf16_kv_prefill_attention_cute_cuda_<arch>.py``, picked on an RTX 5090 by ``t_range_sweep.py``, an
RTX 5080's sweep kept for reference).  ``main(dynamic=True)``, or
``--dynamic``, benchmarks it at T = 256 to 4096 beside the static kernel (``helion_static``, compiled per T) and
the baselines.
"""

from __future__ import annotations

import functools
import json
import math
import os
from pathlib import Path
import sys
from typing import TYPE_CHECKING
from typing import TypeVar

import torch

import helion
from helion._testing import import_path
from helion._testing.bf16_kv_attention import bf16_kv_attention_args
from helion._testing.bf16_kv_attention import bf16_kv_attention_reference
import helion.language as hl

# (layer, Lq, kv_end, window, rows)
SHAPES = [
    ("sliding", 4096, 4096, 2048, 6143),
    ("sliding", 4096, 8192, 2048, 6143),
    ("global", 4096, 4096, 0, 16384),
    ("global", 4096, 8192, 0, 16384),
    ("global", 4096, 16384, 0, 16384),
]
Q_HEADS, KV_HEADS, HEAD_DIM = 32, 2, 128
TOLERANCE = 5e-3
# The runtime-length kernel's benchmark: chunks of T over the sliding ring and the global history.
DYNAMIC_SHAPES = [
    *(("sliding", t, 4096 + t, 2048, 6143) for t in (256, 512, 1024, 2048, 4096)),
    *(("global", t, 8192 + t, 0, 16384) for t in (256, 512, 1024, 2048, 4096)),
]

if TYPE_CHECKING:
    from collections.abc import Sequence

_T = TypeVar("_T")


@helion.aot_kernel(
    backend="cute",
    static_shapes=True,
    ignore_warnings=[helion.exc.FastMathUnused],
)
def bf16_kv_prefill_attention_cute(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    seq_info: torch.Tensor,
    window: int,
    scale: float,
) -> torch.Tensor:
    """Causal (``window == 0``) or sliding-window attention of ``q [Hq, Lq, D]`` bf16 over the BF16 pool
    ``k_cache`` / ``v_cache [rows, columns, Hkv, D]``; see the module docstring for ``seq_info``."""
    hq, lq, d = q.size()
    rows, columns, hkv, _ = hl.specialize(k_cache.shape)
    hl.specialize(k_cache.stride())
    hl.specialize(v_cache.shape)
    hl.specialize(v_cache.stride())
    hl.specialize(seq_info.shape)
    hl.specialize(seq_info.stride())
    hl.specialize(q.stride(2))
    hq = hl.specialize(hq)
    d = hl.specialize(d)
    groups = hl.specialize(hq // hkv)
    window = hl.specialize(window)
    q4 = q.view(hkv, groups, lq, d)
    kf = k_cache.view(rows * columns, hkv, d)
    vf = v_cache.view(rows * columns, hkv, d)
    out = torch.empty_like(q)
    o4 = out.view(hkv, groups, lq, d)
    block_n = hl.register_block_size(16, 128)
    for tile_h, tile_m in hl.tile([hkv, lq], block_size=[1, None]):
        kvh = tile_h.begin
        bm = tile_m.block_size
        qt = q4[kvh, :, tile_m, :].reshape(groups * bm, d)
        q_len = seq_info[0, 1]
        col = seq_info[0, 2]
        kv_len = seq_info[0, 3]  # kv_end
        q_offset = kv_len - q_len
        if window == 0:
            kv_len = torch.clamp(
                kv_len, max=rows
            )  # the flat history holds rows positions
        qpos = q_offset + tile_m.index
        live = tile_m.index < q_len  # the segment's rows
        m_i = hl.full([groups * bm], float("-inf"), dtype=torch.float32)
        l_i = hl.zeros([groups * bm], dtype=torch.float32)
        acc = hl.zeros([groups * bm, d], dtype=torch.float32)
        end = torch.minimum(q_offset + tile_m.begin + tile_m.block_size, kv_len)
        if window > 0:
            # the oldest key the first row sees that the ring of rows slots still holds
            start = torch.clamp(
                torch.maximum(q_offset + tile_m.begin - window + 1, kv_len - rows),
                min=0,
            )
        else:
            start = torch.zeros_like(end)
        for tile_n in hl.tile(start, end, block_size=block_n):  # pyrefly: ignore[no-matching-overload]
            key = tile_n.index
            slot = key % rows if window > 0 else key
            row = slot * columns + col
            k = kf[row, kvh, :]
            qk = hl.dot(qt, k.T, out_dtype=torch.float32)
            # exp2 form: log2(e) folded into the score scale
            qk = qk * (scale * 1.4426950408889634)
            visible = (
                (key[None, :] <= qpos[:, None]) & (key[None, :] < end) & live[:, None]
            )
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
            v = vf[row, kvh, :]
            acc = hl.dot(p.to(torch.bfloat16), v, acc=acc * alpha[:, None])
            m_i = m_ij
        inv_l = torch.where(l_i > 0, 1.0 / l_i, 0.0)
        o4[kvh, :, tile_m, :] = (
            (acc * inv_l[:, None]).to(out.dtype).reshape(groups, bm, d)
        )
    return out


# Runtime query length: the kernel source with T a runtime size (``static_shapes=False``; the body specializes every
# other size and every stride the launch bakes in), one config per range of T.
# ``_t_ranges_<kernel>_cuda_<arch>.py`` maps a pool (sliding, rows, H_kv) to ``((last T, config), ..., (None,
# config))``, ranges in ascending T.


@functools.cache
def t_range_table(arch: str) -> dict:
    """The T-range table for ``arch`` (``"sm120"``), or an empty one where none is shipped."""
    path = (
        Path(__file__).resolve().parent
        / f"_t_ranges_bf16_kv_prefill_attention_cute_cuda_{arch}.py"
    )
    return import_path(path).T_RANGES if path.exists() else {}


def nearest_t_ranges(
    table: dict, sliding: bool, rows: int, hkv: int
) -> tuple[tuple[int | None, dict[str, object]], ...] | None:
    """The T ranges of a pool: the table's entry for (sliding, rows, H_kv), else that of the nearest listed pool of
    its layer kind (smallest sum of absolute log-ratios, a size below 1 counted as 1); None (Helion's default
    config) where the layer kind has no entry."""
    keys = [key for key in table if key[0] == sliding]
    if not keys:
        return None
    return table[
        min(
            keys,
            key=lambda key: (
                abs(math.log(key[1] / max(rows, 1)))
                + abs(math.log(key[2] / max(hkv, 1)))
            ),
        )
    ]


def pick_range(ranges: Sequence[tuple[int | None, _T]], t: int) -> _T:
    """The value of the range holding T among ``(last T or None, value)`` ranges in ascending T, the last open."""
    for last, value in ranges:
        if last is None or t <= last:
            return value
    raise AssertionError("T ranges must end with an open range")


@functools.cache
def device_arch(device_index: int) -> str:
    major, minor = torch.cuda.get_device_capability(device_index)
    return f"sm{major}{minor}"


@functools.cache
def dynamic_kernel(config: str) -> helion.Kernel:
    """The kernel with T a runtime size at one config (JSON; ``null``: Helion's default config): one object per
    config, whose bindings (one per layer kind and pool) serve every T of their alignment class."""
    settings = json.loads(config)
    return helion.kernel(
        bf16_kv_prefill_attention_cute.fn,
        backend="cute",
        static_shapes=False,
        ignore_warnings=[helion.exc.FastMathUnused],
        config=None if settings is None else helion.Config(**settings),
        autotune_effort="none",
    )


@functools.cache
def range_kernels(
    arch: str, sliding: bool, rows: int, hkv: int
) -> tuple[tuple[int | None, helion.Kernel], ...]:
    """The runtime-length kernel of each T range of a pool (``nearest_t_ranges`` of the table for ``arch``):
    ``(last T or None, kernel)``."""
    ranges = nearest_t_ranges(t_range_table(arch), sliding, rows, hkv)
    if ranges is None:
        return ((None, dynamic_kernel("null")),)
    return tuple(
        (last, dynamic_kernel(json.dumps(config, sort_keys=True)))
        for last, config in ranges
    )


def bf16_kv_prefill_attention_cute_dynamic(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    seq_info: torch.Tensor,
    window: int,
    scale: float,
) -> torch.Tensor:
    """``bf16_kv_prefill_attention_cute`` with the query length T a runtime size, at the config of T's range for the
    pool (``range_kernels``); an empty query gives an empty output, without a launch."""
    lq = q.size(1)
    if lq == 0:
        return torch.empty_like(q)
    arch = device_arch(q.device.index or 0)
    kernels = range_kernels(arch, window > 0, k_cache.size(0), k_cache.size(2))
    return pick_range(kernels, lq)(q, k_cache, v_cache, seq_info, window, scale)


def make_inputs(shape: tuple[str, int, int, int, int]) -> tuple[object, ...]:
    """The kernel's arguments for one shape: random bf16 queries and pool, seq_info for one sequence in column 0."""
    _, lq, kv_end, window, rows = shape
    return bf16_kv_attention_args(
        lq,
        kv_end,
        window,
        rows,
        hkv=KV_HEADS,
        col=0,
        scale=1.0 / math.sqrt(HEAD_DIM),
        device="cuda",
        seed=kv_end,
    )


def _gathered(
    args: tuple[object, ...],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int, int]:
    """The queries as [1, Hq, Lq, D], the visible keys' K/V of column 0 as contiguous [1, Hkv, L, D], their first
    position and the first query's position."""
    q, k, v, seq_info, window, _ = args
    assert isinstance(q, torch.Tensor) and isinstance(k, torch.Tensor)
    assert isinstance(v, torch.Tensor) and isinstance(seq_info, torch.Tensor)
    assert isinstance(window, int)
    rows = k.shape[0]
    _, q_len, _, kv_end = (int(x) for x in seq_info[0].tolist())
    q_offset = kv_end - q_len
    k0 = (
        max(0, q_offset - window + 1, kv_end - rows)
        if window
        else max(0, kv_end - rows)
    )
    pos = torch.arange(k0, kv_end, device=q.device)
    slot = pos % rows if window else pos
    kk = k[slot, 0].permute(1, 0, 2).unsqueeze(0).contiguous()
    vv = v[slot, 0].permute(1, 0, 2).unsqueeze(0).contiguous()
    return q.unsqueeze(0), kk, vv, k0, q_offset


def baselines(args: tuple[object, ...]) -> list[tuple[str, object]]:
    """PyTorch SDPA and compiled flex attention over the gathered visible keys."""
    from torch.nn.attention import SDPBackend
    from torch.nn.attention import sdpa_kernel
    from torch.nn.attention.bias import causal_lower_right
    from torch.nn.attention.flex_attention import create_block_mask
    from torch.nn.attention.flex_attention import flex_attention

    window, scale = args[4], args[5]
    assert isinstance(window, int) and isinstance(scale, float)
    qq, kk, vv, k0, q_offset = _gathered(args)
    lq, length = qq.shape[2], kk.shape[2]
    # the window never cuts a key
    causal_only = not window or q_offset + lq - 1 - window < k0
    if causal_only:
        # the keys end at the last query: the causal mask aligned to the bottom right, which flash and the
        # memory-efficient kernel apply without a mask tensor
        mask: object = causal_lower_right(lq, length)
        backends = [SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]
    else:
        qpos = torch.arange(q_offset, q_offset + lq, device=qq.device)[:, None]
        kpos = torch.arange(k0, k0 + length, device=qq.device)[None, :]
        mask = (kpos <= qpos) & (kpos > qpos - window)
        backends = [SDPBackend.EFFICIENT_ATTENTION]

    def attend(k: torch.Tensor, v: torch.Tensor, gqa: bool) -> torch.Tensor:
        with sdpa_kernel(backends):
            return torch.nn.functional.scaled_dot_product_attention(
                qq, k, v, attn_mask=mask, scale=scale, enable_gqa=gqa
            )

    try:
        attend(kk, vv, True)
        sdpa_keys = (kk, vv, True)
    except torch.cuda.OutOfMemoryError:
        raise
    except RuntimeError:
        # a backend without grouped-query support: K/V repeated per q head, once (main() checks the result against
        # the reference, so a failure of another kind does not go unnoticed)
        groups = qq.shape[1] // kk.shape[1]
        sdpa_keys = (
            kk.repeat_interleave(groups, 1),
            vv.repeat_interleave(groups, 1),
            False,
        )

    def sdpa() -> torch.Tensor:
        return attend(*sdpa_keys)

    def mask_mod(
        b: torch.Tensor, h: torch.Tensor, qi: torch.Tensor, ki: torch.Tensor
    ) -> torch.Tensor:
        qp = qi + q_offset
        kp = ki + k0
        visible = kp <= qp
        if window:
            visible = visible & (kp > qp - window)
        return visible

    block_mask = create_block_mask(mask_mod, 1, 1, lq, length, device=qq.device)
    compiled = torch.compile(flex_attention, dynamic=False)

    def flex() -> torch.Tensor:
        return compiled(qq, kk, vv, block_mask=block_mask, scale=scale, enable_gqa=True)

    return [("sdpa", sdpa), ("flex", flex)]


def use_cudagraph() -> bool:
    """Whether main() benchmarks under CUDA graphs (read by pretuned_kernels/run.py)."""
    return False


def _relative_error(out: torch.Tensor, ref: torch.Tensor) -> float:
    return ((out.float() - ref).norm() / ref.norm()).item()


def correctness_check(
    shapes: list[tuple[str, int, int, int, int]] | None = None,
) -> None:
    """Check the kernel against the fp32 reference, within ``TOLERANCE`` relative error, at its checked-in configs."""
    for shape in SHAPES if shapes is None else shapes:
        args = make_inputs(shape)
        out = bf16_kv_prefill_attention_cute(*args)
        err = _relative_error(out, bf16_kv_attention_reference(*args))
        assert err < TOLERANCE, (shape, err)


def dynamic_correctness_check() -> None:
    """Check the runtime-length kernel against the fp32 reference, within ``TOLERANCE`` relative error, for each
    layer kind of the sweep: T = 1, 5 and 37, both sides of each range edge, and 4096, each at the config of its
    range, with the rows past a shorter segment zeros; an empty query gives an empty output.  T = 256 and then 512
    (one alignment class) reuse one binding and one compiled launch."""
    arch = device_arch(torch.cuda.current_device())
    for layer, window, rows in (("sliding", 2048, 6143), ("global", 0, 16384)):
        ranges = nearest_t_ranges(t_range_table(arch), window > 0, rows, KV_HEADS) or ()
        edges = [last for last, _ in ranges if last is not None]
        for t in sorted({1, 5, 37, 4096, *edges, *(e + 1 for e in edges)}):
            args = make_inputs((layer, t, t + 4096, window, rows))
            out = bf16_kv_prefill_attention_cute_dynamic(*args)
            err = _relative_error(out, bf16_kv_attention_reference(*args))
            assert err < TOLERANCE, (layer, t, err)
        args = make_inputs((layer, 300, 5000, window, rows))
        seq_info = args[3]
        assert isinstance(seq_info, torch.Tensor)
        seq_info[0, 1] = 250  # a segment of 250 rows in a chunk of 300
        out = bf16_kv_prefill_attention_cute_dynamic(*args)
        assert (out[:, 250:] == 0).all(), layer
        err = _relative_error(out, bf16_kv_attention_reference(*args))
        assert err < TOLERANCE, (layer, "q_len 250", err)
        kernel = pick_range(range_kernels(arch, window > 0, rows, KV_HEADS), 256)
        bound = None
        for t in (256, 512):
            args = make_inputs((layer, t, t + 4096, window, rows))
            bf16_kv_prefill_attention_cute_dynamic(*args)
            if bound is None:
                bound = kernel.bind(args)
                compiled = len(bound._compile_cache)
            assert kernel.bind(args) is bound, (layer, t)
            assert len(bound._compile_cache) == compiled == 1, (layer, t)
        q = torch.empty(Q_HEADS, 0, HEAD_DIM, dtype=torch.bfloat16, device="cuda")
        args = make_inputs((layer, 256, 4352, window, rows))
        out = bf16_kv_prefill_attention_cute_dynamic(q, *args[1:])
        assert out.shape == q.shape, out.shape


def main(verbose: bool = True, dynamic: bool = False) -> dict:
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from _bench import run_sweep

    entry = (
        bf16_kv_prefill_attention_cute_dynamic
        if dynamic
        else bf16_kv_prefill_attention_cute
    )

    def make_calls(shape: tuple[str, int, int, int, int]) -> tuple:
        args = make_inputs(shape)
        out = entry(*args)
        ref = bf16_kv_attention_reference(*args)
        err = _relative_error(out, ref)
        assert err < TOLERANCE, (shape, err)
        layer, lq, kv_end, window, rows = shape
        cells = f"{layer:>8s}  {lq:>5d}  {kv_end:>6d}  {rows:>6d}"
        calls = baselines(args)
        if dynamic:
            # the static kernel, compiled for this T at its table's nearest config ([1, Hq, T, D], as the
            # baselines return)
            calls.insert(
                0,
                (
                    "helion_static",
                    lambda: bf16_kv_prefill_attention_cute(*args).unsqueeze(0),
                ),
            )
        for name, call in calls:
            base_err = _relative_error(call()[0], ref)
            assert base_err < TOLERANCE, (shape, name, base_err)
        return (lambda: entry(*args), calls, cells)

    shapes = DYNAMIC_SHAPES if dynamic else SHAPES
    # flex attention compiles once per shape (dynamic=False) into one code object's cache: keep every shape's compile
    # under Dynamo's recompile limit, past which flex would run unfused.
    with torch._dynamo.config.patch(
        recompile_limit=max(torch._dynamo.config.recompile_limit, 2 * len(shapes))
    ):
        return run_sweep(
            shapes,
            make_calls,
            use_cudagraph=use_cudagraph(),
            shape_header=f"{'layer':>8s}  {'Lq':>5s}  {'kv_end':>6s}  {'rows':>6s}",
            verbose=verbose,
            # the median of three passes: one pass's first reading can be far off
            rounds=3 if dynamic else 1,
        )


if __name__ == "__main__":
    main(dynamic="--dynamic" in sys.argv[1:])
