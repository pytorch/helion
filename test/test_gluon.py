from __future__ import annotations

import re
import unittest

import torch

from helion.runtime.settings import _get_backend

if _get_backend() != "triton":
    raise unittest.SkipTest("the gluon tests run in the triton lane")

from triton.runtime.jit import JITFunction

import helion
from helion._testing import DEVICE
from helion._testing import TestCase
from helion._testing import code_and_output
from helion._testing import skipIfRefEager
from helion._testing import skipUnlessGluon
from helion._testing.dot_scaled import decode_e2m1
from helion._testing.dot_scaled import with_sign_bits
from helion._testing.gluon_kernels import dot_mm
from helion._testing.gluon_kernels import half_mm
from helion._testing.gluon_kernels import nvfp4_mm
from helion._testing.gluon_kernels import paired_attention
from helion._testing.gluon_kernels import panel_mm
from helion._testing.gluon_kernels import row_keys_attention
from helion._testing.gluon_kernels import split_k_mm
from helion._testing.gluon_kernels import stacked_page_scores
from helion._testing.triton_codegen import GLUON_RING_CONFIG
import helion.language as hl


@helion.kernel(static_shapes=True, backend="gluon")
def row_sums(x: torch.Tensor) -> torch.Tensor:
    m, n = x.size()
    out = torch.empty([m], dtype=torch.float32, device=x.device)
    for tile_m in hl.tile(m):
        acc = hl.zeros([tile_m], dtype=torch.float32)
        for tile_n in hl.tile(n):
            acc = acc + x[tile_m, tile_n].sum(-1)
        out[tile_m] = acc
    return out


@helion.kernel(static_shapes=True, backend="gluon")
def pick_rows(state: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    b, heads, r, c = idx.size(0), state.size(1), state.size(2), state.size(3)
    out = torch.empty([b * heads, r, c], dtype=state.dtype, device=state.device)
    for tile_bh, tile_r in hl.tile([b * heads, r]):
        s = idx[tile_bh.id // heads].long()
        out[tile_bh.id, tile_r, :] = state[s, tile_bh.id % heads, tile_r, :] * 2
    return out


@helion.kernel(static_shapes=True, backend="gluon")
def mm(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    m, k = x.size()
    _, n = y.size()
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], y[tile_k, tile_n])
        out[tile_m, tile_n] = acc.to(x.dtype)
    return out


@helion.kernel(static_shapes=True, backend="gluon")
def rewrite_mm(x: torch.Tensor, y: torch.Tensor, scratch: torch.Tensor) -> torch.Tensor:
    """Each step writes its x tile, doubled, to ``scratch`` and reads it back."""
    m, k = x.size()
    _, n = y.size()
    out = torch.empty([m, n], dtype=torch.float32, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            scratch[tile_m, tile_k] = x[tile_m, tile_k] * 2
            acc = torch.addmm(acc, scratch[tile_m, tile_k], y[tile_k, tile_n])
        out[tile_m, tile_n] = acc
    return out


@helion.kernel(static_shapes=True, backend="gluon")
def decayed_mm(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    m, k = x.size()
    _, n = y.size()
    out = torch.empty([m, n], dtype=torch.float32, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc * 0.5, x[tile_m, tile_k], y[tile_k, tile_n])
        out[tile_m, tile_n] = acc
    return out


@helion.kernel(static_shapes=True, backend="gluon")
def copied_decay_mm(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    m, k = x.size()
    _, n = y.size()
    out = torch.empty([m, n], dtype=torch.float32, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            prev = acc
            r = 1.0 / (torch.sum(torch.abs(acc), dim=1) * 0.001 + 1.0)
            acc = torch.addmm(prev * r[:, None], x[tile_m, tile_k], y[tile_k, tile_n])
        out[tile_m, tile_n] = acc
    return out


@helion.kernel(static_shapes=True, backend="gluon")
def jagged_add(x: torch.Tensor, offsets: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.zeros_like(y)
    for tile in hl.tile(y.size(0)):
        starts = offsets[tile]
        nnz = offsets[tile.index + 1] - starts
        for tile_n in hl.tile(0, nnz.amax()):
            mask = tile_n.index[None, :] < nnz[:, None]
            row = hl.load(x, [starts[:, None] + tile_n.index[None, :]], extra_mask=mask)
            out[tile, tile_n] = y[tile, tile_n] + row
    return out


@helion.kernel(static_shapes=False, backend="gluon")
def segment_mm(
    a: torch.Tensor,
    w: torch.Tensor,
    order: torch.Tensor,
    starts: torch.Tensor,
    counts: torch.Tensor,
    max_t: int,
) -> torch.Tensor:
    out = torch.zeros([a.size(0), w.size(2)], dtype=torch.float32, device=a.device)
    for e in hl.grid(w.size(0)):
        start, count = starts[e], counts[e]
        for tile_t, tile_n in hl.tile([max_t, w.size(2)]):
            valid = tile_t.index < count
            rows = order[start + torch.where(valid, tile_t.index, 0)]
            acc = hl.zeros([tile_t, tile_n], dtype=torch.float32)
            for tile_k in hl.tile(a.size(1)):
                acc = torch.addmm(acc, a[rows, tile_k], w[e, tile_k, tile_n])
            hl.store(out, [rows, tile_n], acc, extra_mask=valid[:, None])
    return out


@helion.kernel(static_shapes=True, backend="gluon")
def gather_mv(w: torch.Tensor, idx: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    s = x.size(0)
    out = torch.empty([idx.size(0) * s, 1], dtype=torch.float32, device=x.device)
    for tile in hl.tile(idx.size(0) * s):
        acc = hl.zeros([tile, 1], dtype=torch.float32)
        rows = idx[tile.index // s]
        for tile_k in hl.tile(s):
            acc = hl.dot(w[rows * s + tile.index % s, tile_k], x[tile_k, :], acc=acc)
        out[tile, :] = acc
    return out


@helion.kernel(static_shapes=True, backend="gluon")
def mm_nt(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    m, k = x.size()
    n, _ = w.size()
    out = torch.empty([m, n], dtype=torch.float32, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], w[tile_n, tile_k].T)
        out[tile_m, tile_n] = acc
    return out


@helion.kernel(static_shapes=True, backend="gluon")
def step_scaled_mm(x: torch.Tensor, y: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    m, k = x.size()
    _, n = y.size()
    out = torch.empty([m, n], dtype=torch.float32, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            a = (x[tile_m, tile_k] * s[tile_k.begin]).to(x.dtype)
            acc = torch.addmm(acc, a, y[tile_k, tile_n])
        out[tile_m, tile_n] = acc
    return out


@helion.kernel(static_shapes=True, backend="gluon")
def asm_mm(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    m, k = x.size()
    _, n = y.size()
    out = torch.empty([m, n], dtype=torch.float32, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            a = hl.inline_asm_elementwise(
                "mov.b16 $0, $1;", "=h,h", [x[tile_m, tile_k]], torch.bfloat16, True, 1
            )
            acc = torch.addmm(acc, a, y[tile_k, tile_n])
        out[tile_m, tile_n] = acc
    return out


@helion.kernel(static_shapes=True, backend="gluon")
def bmm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    batch, m, k = a.size()
    n = b.size(2)
    out = torch.empty([batch, m, n], dtype=torch.float32, device=a.device)
    for tile_b, tile_m, tile_n in hl.tile([batch, m, n]):
        acc = hl.zeros([tile_b, tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.baddbmm(
                acc, a[tile_b, tile_m, tile_k], b[tile_b, tile_k, tile_n]
            )
        out[tile_b, tile_m, tile_n] = acc
    return out


@helion.kernel(static_shapes=True, backend="gluon")
def mm_add(x: torch.Tensor, y: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    m, k = x.size()
    _, n = y.size()
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], y[tile_k, tile_n])
        hl.atomic_add(out, [tile_m, tile_n], acc)
    return out


@helion.kernel(static_shapes=True, backend="gluon")
def double_then_copy(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    (n,) = x.size()
    for tile in hl.tile(n):
        v = x[tile]
        x[tile] = v * 2
        y[tile] = v
    return y


@helion.kernel(static_shapes=True, backend="gluon")
def scatter_twice(
    slots: torch.Tensor, val: torch.Tensor, a: torch.Tensor, b: torch.Tensor
) -> torch.Tensor:
    t, h, d = val.size()
    for tile_t, tile_h in hl.tile([t, h], block_size=[1, 4]):
        slot = slots[tile_t]
        block, offset = (slot // 16)[:, None, None], (slot % 16)[:, None, None]
        index = [
            block,
            offset,
            tile_h.index[None, :, None],
            hl.arange(d)[None, None, :],
        ]
        hl.store(a, index, val[tile_t, tile_h, :])
        hl.store(b, index, val[tile_t, tile_h, :] * 2)
    return b


@helion.kernel(static_shapes=True, backend="gluon")
def two_dots(
    q: torch.Tensor, k: torch.Tensor, h: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    n, c, d, dv = q.size(0), hl.specialize(q.size(1)), q.size(2), h.size(2)
    out = torch.empty([n, c, dv], dtype=torch.float32, device=q.device)
    attn = torch.empty([n, c, c], dtype=torch.float32, device=q.device)
    for tile_n, tile_v in hl.tile([n, dv]):
        acc = hl.zeros([tile_n, c, tile_v], dtype=torch.float32)
        scores = hl.zeros([tile_n, c, c], dtype=torch.float32)
        for tile_d in hl.tile(d):
            qt, kt = q[tile_n, :, tile_d], k[tile_n, :, tile_d]
            ht = h[tile_n, tile_d, tile_v]
            acc = hl.dot(qt, ht, acc=acc)
            scores = hl.dot(qt, kt.transpose(-2, -1), acc=scores)
        out[tile_n, :, tile_v] = acc
        attn[tile_n, :, :] = scores
    return out, attn


@helion.kernel(static_shapes=True, backend="gluon")
def ring_steps(
    q: torch.Tensor, k: torch.Tensor, h: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    n, c, d, dv = q.size(0), hl.specialize(q.size(1)), q.size(2), h.size(2)
    out = torch.empty([n, c, dv], dtype=torch.float32, device=q.device)
    attn = torch.empty([n, c, c], dtype=torch.float32, device=q.device)
    gram = torch.empty([n, c, c], dtype=torch.float32, device=q.device)
    for tile_n in hl.tile(n):
        acc = hl.zeros([tile_n, c, dv], dtype=torch.float32)
        scores = hl.zeros([tile_n, c, c], dtype=torch.float32)
        grams = hl.zeros([tile_n, c, c], dtype=torch.float32)
        for tile_d in hl.tile(d):
            qt = q[tile_n, :, tile_d]
            ht = h[tile_n, tile_d, :]
            kt = k[tile_n, :, tile_d]
            scores = hl.dot(qt, kt.transpose(-2, -1), acc=scores)
            grams = hl.dot(kt, kt.transpose(-2, -1), acc=grams)
            acc = hl.dot(kt, ht.to(kt.dtype), acc=acc)
        out[tile_n, :, :] = acc
        attn[tile_n, :, :] = scores
        gram[tile_n, :, :] = grams
    return out, attn, gram


@helion.kernel(static_shapes=True, backend="gluon")
def fp8_fp4_mm(
    x: torch.Tensor, x_scale: torch.Tensor, y: torch.Tensor, y_scale: torch.Tensor
) -> torch.Tensor:
    """mxfp8 times mxfp4 packed along K."""
    m, k = x.size()
    n = y.size(1)
    out = torch.empty([m, n], dtype=torch.float32, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for kk in hl.grid(k // 128):
            acc = hl.dot_scaled(
                x[tile_m, kk * 128 + hl.arange(128)],
                x_scale[tile_m, kk * 4 + hl.arange(4)],
                "e4m3",
                y[kk * 64 + hl.arange(64), tile_n],
                y_scale[tile_n, kk * 4 + hl.arange(4)],
                "e2m1",
                acc=acc,
            )
        out[tile_m, tile_n] = acc
    return out


@helion.kernel(static_shapes=True, backend="gluon")
def bf16_fp4_mm(
    x: torch.Tensor, y: torch.Tensor, y_scale: torch.Tensor
) -> torch.Tensor:
    """bf16 (no scale) times mxfp4 packed along K."""
    m, k = x.size()
    n = y.size(1)
    out = torch.empty([m, n], dtype=torch.float32, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for kk in hl.grid(k // 128):
            acc = hl.dot_scaled(
                x[tile_m, kk * 128 + hl.arange(128)],
                None,
                "bf16",
                y[kk * 64 + hl.arange(64), tile_n],
                y_scale[tile_n, kk * 4 + hl.arange(4)],
                "e2m1",
                acc=acc,
            )
        out[tile_m, tile_n] = acc
    return out


def _last_max(
    a: tuple[torch.Tensor, torch.Tensor], b: tuple[torch.Tensor, torch.Tensor]
):
    return torch.maximum(a[0], b[0]), b[1]


@helion.kernel(static_shapes=True, backend="gluon")
def scan_pair(x: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    m, n = x.size()
    out = torch.empty_like(x)
    for tile_m, tile_n in hl.tile([m, n]):
        tags = idx[tile_m].float().unsqueeze(1).expand_as(x[tile_m, tile_n])
        out[tile_m, tile_n], _ = hl.associative_scan(
            _last_max, (x[tile_m, tile_n], tags), dim=0
        )
    return out


@helion.kernel(static_shapes=True, backend="gluon")
def log_cumsum(x: torch.Tensor) -> torch.Tensor:
    (n,) = x.size()
    out = torch.empty_like(x)
    for tile in hl.tile(n):
        out[tile] = torch.cumsum(torch.log(x[tile]), 0)
    return out


@helion.kernel(static_shapes=True, backend="gluon")
def scores_with_reversed_bias(
    q: torch.Tensor, k: torch.Tensor, bias: torch.Tensor
) -> torch.Tensor:
    """Each row's sum of q @ k.T plus a bf16 bias gathered backwards along the
    keys (attention's relative-position bias): no contiguity to coalesce."""
    m = q.size(0)
    n = k.size(0)
    out = torch.empty([m], dtype=torch.float32, device=q.device)
    for tile_m in hl.tile(m, block_size=64):
        keys = hl.arange(n)
        scores = hl.dot(q[tile_m, :], k[:, :].permute(1, 0), out_dtype=torch.float32)
        dist = tile_m.index[:, None] + (n - 1) - keys[None, :]
        logits = scores + hl.load(bias, [tile_m.index[:, None], dist]).to(torch.float32)
        out[tile_m] = torch.sum(logits, dim=1)
    return out


@helion.kernel(static_shapes=True, backend="gluon")
def head_row_scores(
    cache: torch.Tensor, slots: torch.Tensor, q: torch.Tensor
) -> torch.Tensor:
    """Each block's queries against the cache rows ``slots`` picks from head 1 of
    a [rows, heads, dim] cache, the head index spread over the columns as
    ``1 + cols * 0``: a register gather of whole rows straight into a dot."""
    blocks = slots.size(0)
    dim = hl.specialize(cache.size(2))
    out = torch.empty(
        [blocks, q.size(1), slots.size(1)], dtype=torch.float32, device=q.device
    )
    for tile_b in hl.tile(blocks, block_size=1):
        cols = hl.arange(dim)
        picked = slots[tile_b.begin, :]
        keys = hl.load(cache, [picked[:, None], 1 + cols[None, :] * 0, cols[None, :]])
        out[tile_b.begin, :, :] = hl.dot(
            q[tile_b.begin, :, :], keys.T, out_dtype=torch.float32
        )
    return out


@helion.kernel(static_shapes=True, backend="gluon")
def column_softmax_stats(
    k: torch.Tensor, q: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per 128 rows of k, each column of k @ q.T's max and its exp2 sum, the
    softmax statistics of attention with keys as the MMA's rows: reductions over
    the rows of a tensor-memory tile, a row per thread (and the integer part's
    max)."""
    m = k.size(0)
    n = q.size(0)
    peak = torch.empty([m // 128, n], dtype=torch.float32, device=k.device)
    total = torch.empty([m // 128, n], dtype=torch.float32, device=k.device)
    whole = torch.empty([m // 128, n], dtype=torch.int32, device=k.device)
    for tile_m in hl.tile(m, block_size=128):
        scores = hl.dot(k[tile_m, :], q[:, :].T, out_dtype=torch.float32)
        best = torch.amax(scores, dim=0)
        peak[tile_m.id, :] = best
        total[tile_m.id, :] = torch.sum(torch.exp2(scores - best[None, :]), dim=0)
        whole[tile_m.id, :] = torch.amax(scores.to(torch.int32), dim=0)
    return peak, total, whole


@helion.kernel(static_shapes=True, backend="gluon")
def key_major_scores(
    k: torch.Tensor, q: torch.Tensor, perm: torch.Tensor
) -> tuple[torch.Tensor, ...]:
    """k @ q.T stored key-major, keys contiguous (a sparse-attention indexer's
    logits, keys as the MMA's rows), in f32 and bf16, added by atomics where
    positive (masked), and added into the keys' columns ``perm`` (a scatter of
    atomics): a tensor-memory tile, a row per thread, stored along its rows;
    and the same tile stored as it is, row-major, its 16 columns a thread."""
    m = k.size(0)
    n = q.size(0)
    out = torch.empty([n, m], dtype=torch.float32, device=k.device)
    half = torch.empty([n, m], dtype=torch.bfloat16, device=k.device)
    rows = torch.empty([m, n], dtype=torch.float32, device=k.device)
    added = torch.zeros([n, m], dtype=torch.float32, device=k.device)
    scattered = torch.zeros([n, m], dtype=torch.float32, device=k.device)
    for tile_m in hl.tile(m, block_size=128):
        scores = hl.dot(k[tile_m, :], q[:, :].T, out_dtype=torch.float32)
        out[:, tile_m] = scores.T
        half[:, tile_m] = scores.T.to(torch.bfloat16)
        rows[tile_m, :] = scores * 2.0
        hl.atomic_add(added, [slice(None), tile_m], scores.T, extra_mask=scores.T > 0)
        hl.atomic_add(scattered, [slice(None), perm[tile_m]], scores.T)
    return out, half, rows, added, scattered


@helion.kernel(static_shapes=True, backend="gluon")
def scaled_by_group_sums(x: torch.Tensor, coef: torch.Tensor) -> torch.Tensor:
    """x times per-16-column coefficients summed over 4 row blocks: gathers with no
    contiguity (each address repeats over 16 columns) beside the tile's own load."""
    out = torch.empty_like(x)
    flat = coef.view(-1)
    for t, c in hl.tile(x.size(), block_size=[8, 512]):
        acc = hl.zeros([t, c], dtype=torch.float32)
        for k in hl.static_range(4):
            rows = (k * x.size(0) + t.index)[:, None] * coef.size(1)
            acc = acc + hl.load(flat, [rows + (c.index // 16)[None, :]])
        xv = x[t, c].to(torch.float32)
        out[t, c] = (xv * acc).to(torch.bfloat16)
    return out


@helion.kernel(static_shapes=True, backend="gluon")
def biased_argmax(parts: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    """Per column of ``parts``, the K parts summed plus a bias, then the lowest id at
    the max (a router's top-1): the sum's row, which a warp holds whole, meets the
    bias load, spread one element per thread, in a convert-cost tie."""
    n = hl.specialize(parts.size(2))
    out = torch.empty([parts.size(1)], dtype=torch.int32, device=parts.device)
    for t in hl.tile(parts.size(1), block_size=1):
        key = torch.sum(parts[:, t.begin, :], dim=0) + bias[hl.arange(n)]
        top = torch.amax(key, dim=0)
        out[t.begin] = torch.amin(torch.where(key == top, hl.arange(n), n), dim=0)
    return out


def _asm(
    kernel: object, args: tuple[torch.Tensor, ...], **config: object
) -> tuple[dict[str, str], torch.Tensor]:
    """The assembly (by stage) of ``kernel`` compiled for ``args`` under ``config``,
    and its output."""
    fn = kernel.bind(args).compile_config(helion.Config(**config))  # pyrefly: ignore [missing-attribute]
    out = fn(*args)
    jit = next(v for v in fn.__globals__.values() if isinstance(v, JITFunction))
    (compiled,) = jit.device_caches[args[0].device.index][0].values()
    return compiled.asm, out


def _row_attention(
    keys: torch.Tensor, valid: torch.Tensor, q: torch.Tensor, dtype: torch.dtype
) -> torch.Tensor:
    """Each row's attention over its keys ([rows, keys, d]; ``valid``: which
    count, the others' scores -inf), the keys' transpose times the
    probabilities, divided by their sum ([rows, d, heads])."""
    keys = keys.to(dtype).float()
    scores = torch.einsum("rpd,rhd->rph", keys, q.float())
    scores = torch.where(valid[..., None], scores, float("-inf"))
    top = scores.amax(1, keepdim=True)
    prob = torch.exp2(scores - torch.where(top == float("-inf"), 0.0, top))
    total = prob.sum(1)
    acc = torch.einsum("rpd,rph->rdh", keys, prob.to(dtype).float())
    return acc / torch.where(total > 0, total, 1.0)[:, None, :]


@skipUnlessGluon()
@skipIfRefEager("gluon codegen")
class TestGluon(TestCase):
    def test_nested_tile_keeps_four_writes_above_uint32(self) -> None:
        @helion.kernel(
            backend="gluon",
            index_dtype=torch.int32,
            config=helion.Config(block_sizes=[]),
        )
        def mark(out: torch.Tensor, bounds: torch.Tensor) -> None:
            for row in hl.grid(out.size(0)):
                for tile in hl.tile(bounds[0], bounds[1], block_size=4):
                    out[row, 1 + (tile.index & 3)] = row + tile.end

        bounds = torch.tensor([2**32, 2**32 + 4], device=DEVICE, dtype=torch.int64)
        out = torch.full((2, 6), -73, device=DEVICE, dtype=torch.int32)
        mark(out, bounds)
        self.assertEqual(out.tolist(), [[-73, 4, 4, 4, 4, -73], [-73, 5, 5, 5, 5, -73]])

        bounds.copy_(torch.tensor([1, 3], device=DEVICE))
        out.fill_(-73)
        mark(out, bounds)
        self.assertEqual(
            out.tolist(), [[-73, -73, 3, 3, -73, -73], [-73, -73, 4, 4, -73, -73]]
        )

    def test_loop_unroll(self) -> None:
        # 7 inner steps unrolled by 3 (two unrolled steps and a remainder); the
        # persistent loop unrolled by 2 leaves some programs no row at all.
        x = torch.randn(40, 224, device=DEVICE)
        for config in (
            {"range_unroll_factors": [0, 3]},
            {"range_unroll_factors": [2, 0], "pid_type": "persistent_blocked"},
        ):
            code, out = code_and_output(row_sums, (x,), block_sizes=[8, 32], **config)
            self.assertIn("loop_unroll_factor=", code)
            torch.testing.assert_close(out, x.sum(-1))

    def test_scalar_index_expand_dims(self) -> None:
        # The scalar's stride broadcasts across the two tile axes in the pointer sum.
        state = torch.randn(5, 3, 32, 64, device=DEVICE)
        idx = torch.tensor([4, 0, 2], device=DEVICE, dtype=torch.int32)
        code, out = code_and_output(pick_rows, (state, idx), block_sizes=[1, 16])
        self.assertRegex(code, r"\b\w+ \* 6144\b")
        torch.testing.assert_close(out, (state[idx.long()] * 2).reshape(9, 32, 64))

    def test_matmul_configs(self) -> None:
        x = torch.randn(256, 512, device=DEVICE, dtype=torch.bfloat16)
        y = torch.randn(512, 256, device=DEVICE, dtype=torch.bfloat16)
        # A TMA ring on a flat launch.
        code, out = code_and_output(
            mm,
            (x, y),
            block_sizes=[128, 128, 64],
            indexing="tensor_descriptor",
            num_stages=3,
            num_warps=4,
        )
        self.assertIn("ring_acquire(", code)
        torch.testing.assert_close(out, x @ y, rtol=1e-2, atol=1e-1)
        # An 8-row tile: the epilogue splits an accumulator layout holding
        # broadcast registers.
        _, out = code_and_output(
            mm,
            (x, y),
            block_sizes=[8, 64, 64],
            indexing=["pointer", "pointer", "tensor_descriptor"],
            num_warps=2,
            epilogue_subtile=2,
        )
        torch.testing.assert_close(out, x @ y, rtol=1e-2, atol=1e-1)

    def test_atomic_of_repeated_registers(self) -> None:
        # An mma.sync accumulator of 4 rows holds each element in two registers:
        # its atomic issues once.
        x = torch.randn(64, 256, device=DEVICE, dtype=torch.float16)
        y = torch.randn(256, 64, device=DEVICE, dtype=torch.float16)
        out = torch.zeros(64, 64, device=DEVICE)
        code_and_output(mm_add, (x, y, out), block_sizes=[4, 8, 128], num_warps=2)
        torch.testing.assert_close(out, x.float() @ y.float(), rtol=1e-2, atol=1e-1)

    def test_a_batch_of_matrices_by_a_column(self) -> None:
        # Four matrices in each warp.
        @helion.kernel(
            backend="gluon",
            static_shapes=True,
            config=helion.Config(block_sizes=[16], num_warps=4),
        )
        def product(a: torch.Tensor, b: torch.Tensor, out: torch.Tensor) -> None:
            for h in hl.tile(a.size(0)):
                out[h, :, :] = torch.bmm(a[h, :, :], b[h, :, :])

        a = torch.randint(-3, 4, (32, 16, 32), device=DEVICE).float()
        b = torch.randint(-3, 4, (32, 32, 1), device=DEVICE).float()
        out = torch.full((32, 16, 1), -1.0, device=DEVICE)
        product(a, b, out)
        self.assertTrue(torch.equal(out, a @ b))

    def test_an_fp16_accumulator_is_added_up_in_fp32(self) -> None:
        # In fp16 the sum over the first K tile, 65552, is infinite.
        x = torch.full((64, 128), 256.0, device=DEVICE, dtype=torch.float16)
        y = torch.zeros(128, 64, device=DEVICE, dtype=torch.float16)
        y[0], y[1], y[-1] = 256, 0.0625, -256
        _, out = code_and_output(half_mm, (x, y), block_sizes=[64, 64, 32])
        self.assertTrue(torch.equal(out, torch.full_like(out, 16)))

    def test_load_read_once(self) -> None:
        # A small tile's load stays one load: its second use does not re-read
        # memory behind the store between them.
        x = torch.arange(256, device=DEVICE, dtype=torch.float32)
        y = torch.zeros_like(x)
        ref = x.clone()
        code_and_output(double_then_copy, (x, y), block_sizes=[64], num_warps=4)
        torch.testing.assert_close(y, ref)
        torch.testing.assert_close(x, ref * 2)

    def test_load_used_across_stores(self) -> None:
        # A loaded index whose first use folds away indexes two stores: the second
        # store's index is not re-read behind the first.
        slots = torch.tensor([37], device=DEVICE)
        val = torch.randn(1, 8, 64, device=DEVICE)
        a, b = (
            torch.zeros(4, 16, 8, 64, device=DEVICE),
            torch.zeros(4, 16, 8, 64, device=DEVICE),
        )
        code_and_output(scatter_twice, (slots, val, a, b))
        torch.testing.assert_close(a[2, 5], val[0])
        torch.testing.assert_close(b[2, 5], val[0] * 2)

    def test_ring_operand_of_later_dot(self) -> None:
        # k loads ahead of the first dot but feeds the second: its ring slot is
        # the second dot's step (it was the first's: the GPU faulted).
        q, k = (
            torch.randn(8, 64, 128, device=DEVICE, dtype=torch.bfloat16) for _ in "qk"
        )
        h = torch.randn(8, 128, 128, device=DEVICE, dtype=torch.bfloat16)
        code, (out, attn) = code_and_output(
            two_dots,
            (q, k, h),
            block_sizes=[1, 64, 64],
            indexing="tensor_descriptor",
            num_stages=3,
            num_warps=4,
        )
        self.assertIn("ring_acquire(", code)
        torch.testing.assert_close(out, q.float() @ h.float(), rtol=1e-2, atol=1e-1)
        torch.testing.assert_close(attn, q.float() @ k.float().mT, rtol=1e-2, atol=1e-1)

    def test_ring_steps_in_order(self) -> None:
        # k feeds three dots, one reading it as both operands (one slot), and the
        # fp32 h is read into registers while q's step is open (a plain load):
        # both took a step out of order (the GPU faulted).
        q, k = (
            torch.randn(8, 64, 128, device=DEVICE, dtype=torch.bfloat16) for _ in "qk"
        )
        h = torch.randn(8, 128, 64, device=DEVICE)
        code, (out, attn, gram) = code_and_output(
            ring_steps,
            (q, k, h),
            block_sizes=[1, 64],
            indexing="tensor_descriptor",
            num_stages=3,
            num_warps=4,
        )
        self.assertIn("ring_acquire(", code)
        kf = k.float()
        torch.testing.assert_close(out, kf @ h.bfloat16().float(), rtol=1e-2, atol=1e-1)
        torch.testing.assert_close(attn, q.float() @ kf.mT, rtol=1e-2, atol=1e-1)
        torch.testing.assert_close(gram, kf @ kf.mT, rtol=1e-2, atol=1e-1)

    def test_dot_scaled_mixed_formats(self) -> None:
        # fp8 x fp4 is a tcgen05 MMA with the fp4 operand padded (128-row tiles)
        # or Triton's decomposition in a loop (32); bf16 x fp4 the decomposition.
        x = (torch.randn(256, 512, device=DEVICE) * 0.5).to(torch.float8_e4m3fn)
        x16 = torch.randn(256, 512, device=DEVICE, dtype=torch.bfloat16)
        y = torch.randint(0, 256, [256, 128], dtype=torch.uint8, device=DEVICE)
        x_scale, y_scale = (
            torch.randint(124, 130, [rows, 16], dtype=torch.uint8, device=DEVICE)
            for rows in (256, 128)
        )
        factor_x, factor_y = (
            torch.exp2(s.float() - 127).repeat_interleave(32, 1)
            for s in (x_scale, y_scale)
        )
        w = decode_e2m1(y, 0) * factor_y.T
        for block_sizes in ([128, 128], [32, 32]):
            with self.subTest(block_sizes=block_sizes):
                config = {"block_sizes": block_sizes, "num_stages": 2}
                config["indexing"] = "tensor_descriptor"
                _, out = code_and_output(fp8_fp4_mm, (x, x_scale, y, y_scale), **config)
                expected = (x.float() * factor_x) @ w
                torch.testing.assert_close(out, expected, rtol=1e-3, atol=1e-3)
                _, out = code_and_output(bf16_fp4_mm, (x16, y, y_scale), **config)
                torch.testing.assert_close(out, x16.float() @ w, rtol=1e-3, atol=1e-3)

    def test_dot_scaled_nvfp4(self) -> None:
        # e4m3 scales: a row-major scale tile reaches tensor memory through
        # registers (tcgen05.cp reads packed blocks), and off tcgen05 Triton's
        # decomposition casts them (the translator's reads e8m0 exponents).
        x = torch.randint(0, 256, [256, 256], dtype=torch.uint8, device=DEVICE)
        y = torch.randint(0, 256, [256, 128], dtype=torch.uint8, device=DEVICE)
        x_scale, y_scale = (
            (torch.rand(rows, 32, device=DEVICE) + 0.5).to(torch.float8_e4m3fn)
            for rows in (256, 128)
        )
        factor_x, factor_y = (
            s.float().repeat_interleave(16, 1) for s in (x_scale, y_scale)
        )
        expected = (decode_e2m1(x, 1) * factor_x) @ (decode_e2m1(y, 0) * factor_y.T)
        for config in (
            {
                "block_sizes": [128, 64],
                "indexing": "tensor_descriptor",
                "num_stages": 3,
            },
            # The MMA side as a 4-warp partition (the scales through its
            # registers), its budget grown into the body's surplus (_allocate).
            {
                "block_sizes": [128, 64],
                "indexing": "tensor_descriptor",
                "num_stages": 3,
                "pid_type": "persistent_blocked",
                "num_sm_multiplier": 1,
                "range_warp_specializes": [None, True],
            },
            {"block_sizes": [32, 32], "num_stages": 1},
        ):
            with self.subTest(**config):
                _, out = code_and_output(nvfp4_mm, (x, x_scale, y, y_scale), **config)
                torch.testing.assert_close(out, expected, rtol=1e-3, atol=1e-3)
        # The scales are UE4M3 (``hl.dot_scaled``): the native tcgen05 MMA (128x64
        # tiles), which reads the scales unchanged, and Triton's decomposition
        # (32x32) both ignore a set sign bit.
        signed = with_sign_bits(x_scale)
        for config in (
            {
                "block_sizes": [128, 64],
                "indexing": "tensor_descriptor",
                "num_stages": 3,
            },
            {"block_sizes": [32, 32], "num_stages": 1},
        ):
            with self.subTest(signed=True, **config):
                _, out = code_and_output(nvfp4_mm, (x, signed, y, y_scale), **config)
                torch.testing.assert_close(out, expected, rtol=1e-3, atol=1e-3)

    def test_dot_scaled_decomposition_decodes(self) -> None:
        # Triton's decomposition (32x32 tiles) with hl.dot_scaled's decodes: E8M0
        # byte 255 is NaN and byte 0 is 2 ** -127, and uint8-stored e4m3 codes
        # are their float8_e4m3fn bits. Row 9's scales are all byte 0, with
        # operands large enough to keep its products normal.
        torch.manual_seed(0)
        x = (torch.randn(128, 256, device=DEVICE) * 0.5).to(torch.float8_e4m3fn)
        x[9] = (torch.rand(256, device=DEVICE) * 192 + 64).to(torch.float8_e4m3fn)
        y = torch.randint(0, 256, [128, 64], dtype=torch.uint8, device=DEVICE)
        x_scale = torch.randint(124, 130, [128, 8], dtype=torch.uint8, device=DEVICE)
        y_scale = torch.randint(124, 130, [64, 8], dtype=torch.uint8, device=DEVICE)
        x_scale[3, 1] = 255
        x_scale[5, 2] = 0
        x_scale[9] = 0
        factor_x = torch.exp2(x_scale.double() - 127)
        factor_x[x_scale == 255] = float("nan")
        factor_y = torch.exp2(y_scale.double() - 127).repeat_interleave(32, 1)
        w = decode_e2m1(y, 0).double() * factor_y.T
        expected = (x.double() * factor_x.repeat_interleave(32, 1)) @ w
        nan = expected.isnan()
        self.assertTrue(nan[3].all() and not nan[torch.arange(128) != 3].any())
        for codes in (x, x.view(torch.uint8)):
            with self.subTest(dtype=codes.dtype):
                _, out = code_and_output(
                    fp8_fp4_mm,
                    (codes, x_scale, y, y_scale),
                    block_sizes=[32, 32],
                    num_stages=1,
                )
                self.assertTrue(torch.equal(out.isnan(), nan))
                torch.testing.assert_close(
                    out.double()[~nan], expected[~nan], rtol=1e-3, atol=1e-3
                )
                # Row 9 is 2 ** -127 times its unit-scale value (0 if byte 0 read
                # as 0.0).
                torch.testing.assert_close(
                    out.double()[9] * 2.0**127,
                    expected[9] * 2.0**127,
                    rtol=1e-3,
                    atol=1.0,
                )

    def test_dot_scaled_decomposition_e4m3_scales_in_bf16(self) -> None:
        # An fp16 operand with E4M3 scales is scaled in bf16 (its range) before the
        # contraction: 512 x 256 = 131072 overflows fp16. K = 64 ones on the other
        # side give 2 ** 23.
        @helion.kernel(backend="gluon", static_shapes=True)
        def fp16_e4m3(
            x: torch.Tensor, xs: torch.Tensor, y: torch.Tensor, ys: torch.Tensor
        ) -> torch.Tensor:
            out = torch.empty(
                [x.size(0), y.size(1)], dtype=torch.float32, device=x.device
            )
            for tile_m, tile_n in hl.tile([x.size(0), y.size(1)]):
                out[tile_m, tile_n] = hl.dot_scaled(
                    x[tile_m, :], xs[tile_m, :], "fp16",
                    y[:, tile_n], ys[tile_n, :], "fp16",
                )  # fmt: skip
            return out

        x = torch.full((32, 64), 512.0, dtype=torch.float16, device=DEVICE)
        y = torch.ones(64, 32, dtype=torch.float16, device=DEVICE)
        xs = torch.full((32, 4), 256.0, device=DEVICE).to(torch.float8_e4m3fn)
        ys = torch.ones(32, 4, device=DEVICE).to(torch.float8_e4m3fn)
        _, out = code_and_output(
            fp16_e4m3, (x, xs, y, ys), block_sizes=[32, 32], num_stages=1
        )
        torch.testing.assert_close(out, torch.full_like(out, 2.0**23), rtol=0, atol=0)

    def test_dot_scaled_decomposition_keeps_fp16(self) -> None:
        # An "fp16" operand with E8M0 scales is scaled and contracted in fp16, as the
        # translator computed it before Helion decoded E8M0 scales: 1 + 2 ** -10
        # survives (bf16 rounds it to 1, giving 64.0 over K = 64).
        @helion.kernel(backend="gluon", static_shapes=True)
        def fp16_scaled(
            x: torch.Tensor, xs: torch.Tensor, y: torch.Tensor, ys: torch.Tensor
        ) -> torch.Tensor:
            out = torch.empty(
                [x.size(0), y.size(1)], dtype=torch.float32, device=x.device
            )
            for tile_m, tile_n in hl.tile([x.size(0), y.size(1)]):
                out[tile_m, tile_n] = hl.dot_scaled(
                    x[tile_m, :], xs[tile_m, :], "fp16",
                    y[:, tile_n], ys[tile_n, :], "e4m3",
                )  # fmt: skip
            return out

        x = torch.full((32, 64), 1.0009765625, dtype=torch.float16, device=DEVICE)
        y = torch.ones(64, 32, device=DEVICE).to(torch.float8_e4m3fn)
        unit = torch.full((32, 2), 127, dtype=torch.uint8, device=DEVICE)
        _, out = code_and_output(
            fp16_scaled, (x, unit, y, unit), block_sizes=[32, 32], num_stages=1
        )
        torch.testing.assert_close(out, torch.full_like(out, 64.0625), rtol=0, atol=0)

    def test_narrow_operand_converts_before_its_cast(self) -> None:
        # A bias gathered with no contiguity takes Triton's default layout; where
        # it meets the dot's tensor-memory layout, its bf16 load converts (the
        # cast is re-emitted after it), not the fp32 accumulator twice its size,
        # so the row reduction runs a row per thread.
        q = torch.randn(64, 128, device=DEVICE, dtype=torch.bfloat16)
        k = torch.randn(128, 128, device=DEVICE, dtype=torch.bfloat16)
        bias = torch.randn(64, 256, device=DEVICE, dtype=torch.bfloat16)
        asm, out = _asm(scores_with_reversed_bias, (q, k, bias), num_stages=1)
        converts = re.findall(r"ttg\.convert_layout .* -> tensor<(\w+)", asm["ttgir"])
        self.assertIn("64x128xbf16", converts)
        self.assertNotIn("64x128xf32", converts)
        dist = (
            torch.arange(64, device=DEVICE)[:, None]
            + 127
            - torch.arange(128, device=DEVICE)
        )
        expected = (q.float() @ k.float().T + bias.gather(1, dist).float()).sum(1)
        torch.testing.assert_close(out, expected, rtol=1e-3, atol=1e-2)

    def test_reduction_over_tensor_memory_rows(self) -> None:
        # The f32 sum over the 128 rows of a [128, 16] tile (a row per thread),
        # and the max where no f32 redux.sync takes it (sm_103), take the rows
        # into registers first: one butterfly shuffle for the row lane left, not
        # five for each of the 16 columns (80).
        k, q = (
            torch.randint(-3, 4, shape, device=DEVICE).to(torch.bfloat16)
            for shape in ((256, 64), (16, 64))
        )  # integer scores: exact in fp32
        asm, (peak, total, whole) = _asm(column_softmax_stats, (k, q), num_stages=1)
        scores = (k.float() @ q.float().T).view(2, 128, 16)
        best = scores.amax(1)
        torch.testing.assert_close(peak, best, rtol=1e-3, atol=1e-3)
        expected = torch.exp2(scores - best[:, None, :]).sum(1)
        torch.testing.assert_close(total, expected, rtol=1e-3, atol=1e-3)
        # (The conversions stay in the warp: shared memory, no shuffles.)
        self.assertLess(asm["ptx"].count("shfl.sync"), 5 * 16)
        # The int32 max reduces a whole warp with one redux.sync a column: kept.
        torch.testing.assert_close(whole, scores.int().amax(1))
        self.assertIn("redux.sync.max.s32", asm["ptx"])
        # gluon_layout's model of Triton's warpReduce: no f32 redux.sync on
        # sm_103, so a Triton that starts emitting one fails here.
        if torch.cuda.get_device_capability() == (10, 3):
            self.assertNotRegex(asm["ptx"], r"redux\.sync\.max[.a-zA-Z]*\.f32")

    def test_stores_keep_layouts_that_write_whole_sectors(self) -> None:
        # A tensor-memory tile (a row per thread, the rows across the lanes)
        # stored along its rows writes whole 32-byte sectors a warp access, in
        # f32 (128 bytes a warp) and bf16 (64): those stores, the atomics with
        # their mask, and the scatter of atomics (no layout runs further) keep
        # the tile's layout, not converted (through shared memory) to the
        # coalesced one.  The row-major store of the same tile (16 bytes of
        # each row a warp access) converts.
        k = torch.randn(512, 64, device=DEVICE, dtype=torch.bfloat16)
        q = torch.randn(16, 64, device=DEVICE, dtype=torch.bfloat16)
        perm = torch.randperm(512, device=DEVICE, dtype=torch.int32)
        asm, (out, half, rows, added, scattered) = _asm(
            key_major_scores, (k, q, perm), num_stages=1
        )
        converts = re.findall(r"ttg\.convert_layout .*", asm["ttgir"])
        self.assertFalse([c for c in converts if "tensor<16x128x" in c], converts)
        self.assertTrue([c for c in converts if "tensor<128x16xf32" in c], converts)
        expected = q.float() @ k.float().T
        torch.testing.assert_close(out, expected, rtol=1e-3, atol=1e-2)
        torch.testing.assert_close(half, out.to(torch.bfloat16))
        torch.testing.assert_close(rows, out.T * 2.0)
        torch.testing.assert_close(added, torch.where(out > 0, out, 0.0))
        torch.testing.assert_close(scattered[:, perm.long()], out)

    def test_stacked_pages_read_one_ring_slot(self) -> None:
        # Two pages (rows of 128 bytes) concatenated along their rows
        # (torch.cat) as one 128-row operand: the ring loads both boxes into
        # one slot and each row group's dot reads the stacked view (three
        # dots: one shared slot).
        cache = torch.randn(64, 64, 64, device=DEVICE, dtype=torch.bfloat16)
        pages = torch.randint(0, 64, (300, 2), device=DEVICE, dtype=torch.int32)
        keys = torch.cat(
            [cache[pages[:, 0].long()], cache[pages[:, 1].long()]], dim=1
        ).float()
        for groups, stages in ((1, 2), (3, 3)):
            with self.subTest(groups=groups):
                q = torch.randn(
                    300, groups, 32, 64, device=DEVICE, dtype=torch.bfloat16
                )
                bound = stacked_page_scores.bind((cache, pages, q))
                lanes = {"cache": "tensor_descriptor", "q": "tensor_descriptor"}
                config = helion.Config(
                    **{
                        **GLUON_RING_CONFIG,
                        "block_sizes": [],
                        "num_warps": 4,
                        "num_stages": stages,
                        "range_warp_specializes": [True],
                        "indexing": [
                            lanes.get(f.tensor_name, "pointer")
                            for f in bound.config_spec.memory_op_facts
                        ],
                    }
                )
                self.assertIn("ring_stack(", bound.to_triton_code(config))
                out = bound.compile_config(config)(cache, pages, q)
                expected = torch.relu(keys[:, None] @ q.float().transpose(2, 3))
                torch.testing.assert_close(out, expected, rtol=1e-3, atol=1e-2)

    def test_gathered_rows_load_sixteen_bytes(self) -> None:
        # The head index spread over the columns (1 + cols * 0) is constant along
        # them, as in Triton's axis info, so the gather loads each row's 256
        # contiguous bf16 16 bytes a thread, not one element at a time.
        cache = torch.randn(512, 2, 256, device=DEVICE, dtype=torch.bfloat16)
        slots = torch.randint(0, 512, (4, 64), device=DEVICE, dtype=torch.int32)
        q = torch.randn(4, 64, 256, device=DEVICE, dtype=torch.bfloat16)
        asm, out = _asm(head_row_scores, (cache, slots, q), num_stages=1)
        layouts = dict(re.findall(r"^(#\w+) = (.*)$", asm["ttgir"], re.MULTILINE))
        gathers = re.findall(
            r"tt\.load .*tensor<64x256x!tt\.ptr<bf16>, (#\w+)>", asm["ttgir"]
        )
        self.assertTrue(gathers)
        for layout in gathers:
            self.assertIn("sizePerThread = [1, 8]", layouts[layout])
        keys = cache[slots.long(), 1].float()
        torch.testing.assert_close(
            out, q.float() @ keys.transpose(1, 2), rtol=1e-3, atol=1e-2
        )

    def test_gather_takes_its_neighbours_width(self) -> None:
        # As Triton's coalesce, the gathers (one element per thread on their own)
        # load in the vector layout of the tile's load and store beside them:
        # re-issued there, not converted; no layout conversion is left.
        x = torch.randn(8, 512, device=DEVICE, dtype=torch.bfloat16)
        coef = torch.randn(32, 2048, device=DEVICE)
        asm, out = _asm(scaled_by_group_sums, (x, coef), num_warps=8)
        self.assertNotIn("ttg.convert_layout", asm["ttgir"])
        self.assertEqual(asm["ttgir"].count("tt.load"), 5)
        cols = torch.arange(512, device=DEVICE) // 16
        acc = sum(coef[k * 8 : (k + 1) * 8, cols] for k in range(4))
        torch.testing.assert_close(out, (x.float() * acc).to(torch.bfloat16))

    def test_tie_keeps_a_row_a_warp_holds_whole(self) -> None:
        # The bias load's coalesced layout gives each thread one element (no vector
        # a conversion could narrow), so it does not win the tie with the sum's row
        # (whole in each warp) as a global access: the bias converts, and the max /
        # min over the row reduce within a warp, as before the anchor rule.
        # Integer parts (exact sums) and distinct sub-integer biases: one max per column.
        parts = torch.randint(-4, 5, (18, 8, 128), device=DEVICE).float()
        bias = torch.randperm(128, device=DEVICE).float() / 1024
        asm, out = _asm(biased_argmax, (parts, bias), num_warps=4)
        rows = re.findall(
            r"\}\) : \(tensor<128x(?:f32|i32), ([^)]*)\) -> ", asm["ttgir"]
        )
        self.assertEqual(len(rows), 2)
        self.assertTrue(all(r.startswith("#ttg.slice") for r in rows), rows)
        self.assertEqual(out.tolist(), (parts.sum(0) + bias).argmax(-1).tolist())

    def test_pipelined_pointer_loads(self) -> None:
        # Pointer loads feeding a dot stream num_stages - 1 steps ahead (cp.async):
        # a tcgen05 dot reads their slots, mma.sync reads them back, and so does
        # a dot beside a TMA ring operand (in the ring's body partition).
        x = torch.randn(256, 512, device=DEVICE, dtype=torch.bfloat16)
        y = torch.randn(512, 256, device=DEVICE, dtype=torch.bfloat16)
        ring = ["tensor_descriptor", "pointer", "pointer"]
        for block_sizes, indexing, kind in (
            ([128, 128, 64], "pointer", "pipe_release"),
            ([32, 64, 64], "pointer", "pipe_take"),
            ([128, 128, 64], ring, "pipe_take"),
        ):
            with self.subTest(block_sizes=block_sizes, indexing=indexing):
                code, out = code_and_output(
                    mm, (x, y), block_sizes=block_sizes, indexing=indexing, num_stages=3
                )
                self.assertIn(f"_helion_gluon.{kind}(", code)
                if kind == "pipe_release":
                    # The zero fill is the first MMA's to overwrite (Triton's
                    # OptimizeAccumulatorInit): no tensor-memory store ahead.
                    self.assertNotIn("acc_put(", code)
                torch.testing.assert_close(out, x @ y, rtol=1e-2, atol=1e-1)
        # tcgen05 reads an fp8 operand in either order (Triton's MMAv5 rule): the
        # MN-major y slots are read in place, nothing restaged.
        x8, y8 = x.to(torch.float8_e4m3fn), y.to(torch.float8_e4m3fn)
        asm, out = _asm(dot_mm, (x8, y8), block_sizes=[128, 128, 64], num_stages=3)
        self.assertEqual(asm["ttgir"].count("ttg.local_store"), 0)
        torch.testing.assert_close(out, x8.float() @ y8.float(), rtol=1e-3, atol=1e-2)
        # A load of memory its loop writes stays in program order (only y streams).
        scratch = torch.zeros_like(x)
        code, out = code_and_output(
            rewrite_mm, (x, y[:, :64], scratch), block_sizes=[64, 64, 64], num_stages=3
        )
        self.assertEqual(code.count("pipe_alloc("), 1)
        expected = (2 * x.float()) @ y[:, :64].float()
        torch.testing.assert_close(out, expected, rtol=1e-2, atol=1e-1)
        # mma.sync reads its operands in place, a transposed one (w.T) too.
        w = y.T.contiguous()
        asm, out = _asm(mm_nt, (x[:16], w), block_sizes=[16, 16, 64], num_stages=3)
        self.assertNotRegex(asm["ttgir"], "convert_layout.*dot_op")
        torch.testing.assert_close(
            out, x[:16].float() @ w.float().T, rtol=1e-2, atol=1e-1
        )
        # A load cp.async cannot stream (K = 101: no 4 contiguous bytes) is a
        # plain load its dot stages (mma.sync through swizzled shared copies,
        # stored before either is read); an asynchronous MMA's goes to staged slots.
        x101, y101 = x[:, :101].contiguous(), y[:101].contiguous()
        for block_sizes in ([32, 32, 32], [128, 64, 32]):
            with self.subTest(block_sizes=block_sizes, k=101):
                asm, out = _asm(mm, (x101, y101), block_sizes=block_sizes, num_stages=3)
                self.assertNotRegex(asm["ttgir"], "convert_layout.*dot_op")
                torch.testing.assert_close(out, x101 @ y101, rtol=1e-2, atol=1e-1)
        # A scalar load feeding the dot (one per step) streams as one element;
        # unrolled, num_stages counts unrolled steps (Triton unrolls first).
        s = torch.rand(512, device=DEVICE)
        a = x * s[::64].repeat_interleave(64).to(x.dtype)
        for unroll, slots in ((0, 2), (2, 4)):
            with self.subTest(unroll=unroll):
                asm, out = _asm(
                    step_scaled_mm,
                    (x, y, s),
                    block_sizes=[64, 64, 64],
                    num_stages=3,
                    range_unroll_factors=[0, unroll],
                )
                self.assertIn(f"memdesc<{slots}x1xf32", asm["ttgir"])
                torch.testing.assert_close(
                    out, a.float() @ y.float(), rtol=1e-2, atol=1e-1
                )
        # A unit batch squeezes: the MMAs read the slots, into a resident accumulator
        # (mma.sync: through the squeezing reshape).
        a3, b3 = x.view(2, 128, 512), y.view(2, 256, 256).repeat(1, 2, 1)
        for indexing, tile in (
            ("pointer", 128),
            ("tensor_descriptor", 128),
            ("pointer", 16),
        ):
            with self.subTest(bmm=indexing, tile=tile):
                code, out = code_and_output(
                    bmm,
                    (a3, b3),
                    block_sizes=[1, tile, tile, 64],
                    indexing=indexing,
                    num_stages=3,
                )
                self.assertNotIn("acc_get(", code)
                torch.testing.assert_close(
                    out, (a3.float() @ b3.float()), rtol=1e-2, atol=1e-1
                )
        # An operand through inline asm (an argument list in its statement) too:
        # restaged beside y's slot, which the MMA reads in place, so that MMA
        # completes before the slot's refill.
        code, out = code_and_output(
            asm_mm, (x, y), block_sizes=[64, 64, 64], num_stages=3
        )
        self.assertRegex(code, r"tmem_dot\([^\n]*, True\)")
        torch.testing.assert_close(out, x.float() @ y.float(), rtol=1e-2, atol=1e-1)

    def test_pipelined_load_read_in_both_orders(self) -> None:
        # A pipelined pointer load MMAs read as it is and transposed (the keys
        # of the scores and of P V) is one NVMMA slot both read in place:
        # tcgen05 reads bf16 and fp8 either way; no register restage.
        for dtype in (torch.bfloat16, torch.float8_e4m3fn):
            cache = (torch.randn(64 * 128, 128, device=DEVICE) / 4).to(dtype)
            q = (torch.randn(64, 16, 128, device=DEVICE) / 4).to(dtype)
            with self.subTest(dtype=dtype):
                asm, out = _asm(
                    row_keys_attention,
                    (cache, q),
                    block_sizes=[8],
                    num_stages=3,
                    indexing="pointer",
                )
                self.assertIn("memdesc<2x128x128x", asm["ttgir"])
                self.assertNotRegex(
                    asm["ttgir"], r"local_alloc %\S+ : \(tensor<128x128x"
                )
                keys = cache.float().view(64, 128, 128)
                expected = _row_attention(
                    keys, torch.ones(64, 128, dtype=torch.bool, device=DEVICE), q, dtype
                )
                torch.testing.assert_close(out, expected, rtol=1e-2, atol=1e-2)

    def test_split_k(self) -> None:
        # Triton's axis info of a comparison: the split's bound (a multiple of the
        # block) keeps each mask run whole, so its loads stream (cp.async); and
        # its float atomics issue as vectors.
        x = torch.randn(64, 1024, device=DEVICE, dtype=torch.bfloat16)
        y = torch.randn(1024, 64, device=DEVICE, dtype=torch.bfloat16)
        asm, out = _asm(split_k_mm, (x, y), block_sizes=[32, 32, 64], num_stages=3)
        self.assertIn("ttg.async_copy_global_to_local", asm["ttgir"])
        self.assertRegex(asm["ptx"], r"(red|atom)\.global[.\w]*\.v[248]\.f32")
        torch.testing.assert_close(out, x.float() @ y.float(), rtol=1e-2, atol=1e-1)

    def test_rescaled_accumulator_stays_in_tensor_memory(self) -> None:
        # An accumulator rescaled into each MMA (flash attention's) is carried in
        # tensor memory, read just before its rescale (Triton's HoistTMEMAlloc).
        x = torch.randn(128, 256, device=DEVICE, dtype=torch.bfloat16)
        y = torch.randn(256, 64, device=DEVICE, dtype=torch.bfloat16)
        code, out = code_and_output(decayed_mm, (x, y), block_sizes=[128, 64, 64])
        self.assertRegex(code, r"acc_put\((tmem_acc\w*), acc\)\n(\s*#.*\n)*\s*for ")
        expected = torch.zeros(128, 64, device=DEVICE)
        for k in range(0, 256, 64):
            expected = expected * 0.5 + x[:, k : k + 64].float() @ y[k : k + 64].float()
        torch.testing.assert_close(out, expected, rtol=1e-2, atol=1e-1)
        # Not when a copy of it made ahead of its first read feeds the rescale
        # (the copy would keep the loop's first value).
        code, out = code_and_output(copied_decay_mm, (x, y), block_sizes=[128, 64, 64])
        expected = torch.zeros(128, 64, device=DEVICE)
        for k in range(0, 256, 64):
            r = 1.0 / (expected.abs().sum(1, keepdim=True) * 0.001 + 1.0)
            expected = expected * r + x[:, k : k + 64].float() @ y[k : k + 64].float()
        torch.testing.assert_close(out, expected, rtol=1e-2, atol=1e-1)

    def test_flash_loop_dots_issue_asynchronously(self) -> None:
        # Flash attention's loop dots issue asynchronously, each waited for where
        # its result is first read or its restaged operand next written, the
        # second P V product onto the first's tensor memory: with keys staged
        # from registers, read from ring slots, and in an unrolled loop (its
        # remainder takes the main loop's restage buffers).
        torch.manual_seed(0)
        q, k, v = (
            (0.3 * torch.randn(shape, device=DEVICE)).to(torch.bfloat16)
            for shape in ([128, 128], [5, 2, 64, 128], [5, 2, 64, 128])
        )
        s = q.float() @ k.flatten(0, 2).float().T
        p = torch.exp2(s - s.amax(1, keepdim=True))
        expected = p.bfloat16().float() @ v.flatten(0, 2).float() / p.sum(1)[:, None]
        for config in (
            {"indexing": "pointer", "num_stages": 1},
            {"indexing": "tensor_descriptor", "num_stages": 3},
            {"indexing": "pointer", "num_stages": 1, "range_unroll_factors": [0, 2]},
        ):
            with self.subTest(**config):
                code, out = code_and_output(
                    paired_attention, (q, k, v), block_sizes=[], num_warps=4, **config
                )
                self.assertNotRegex(code, r"tmem_dot\(.*, True(, \w+)?\)")
                torch.testing.assert_close(out, expected, rtol=2e-2, atol=2e-2)

    def test_invariant_copies_ahead_of_the_loop(self) -> None:
        # A small loop-invariant load (fewer elements than threads: it keeps an
        # auto layout) the pipelined gather's address math reads several times
        # is copied ahead of the K loop, not re-loaded in it (Triton's LICM).
        w = torch.randn(4 * 2048, 2048, device=DEVICE, dtype=torch.bfloat16)
        idx = torch.randint(0, 4, [2], device=DEVICE, dtype=torch.int64)
        x = torch.randn(2048, 1, device=DEVICE, dtype=torch.bfloat16)
        asm, out = _asm(
            gather_mv, (w, idx, x), block_sizes=[32, 128], num_warps=2, num_stages=5
        )
        lines = asm["ttgir"].splitlines()
        start = next(i for i, line in enumerate(lines) if "scf.for" in line)
        indent = len(lines[start]) - len(lines[start].lstrip())
        body = []
        for line in lines[start + 1 :]:
            if line.strip() and len(line) - len(line.lstrip()) <= indent:
                break
            body.append(line)
        self.assertIn("async_copy_global_to_local", "\n".join(body))
        self.assertNotRegex("\n".join(body), r"tt\.load .*tensor<32x!tt\.ptr<i64>")
        expected = w.view(4, 2048, 2048)[idx].reshape(-1, 2048).float() @ x.float()
        torch.testing.assert_close(out, expected, rtol=1e-2, atol=1e-2)

    def test_copies_of_copies(self) -> None:
        # A loop-invariant value's copy ahead of the loop takes its operands'
        # copies itself (the body's trace takes back only it: the replayed
        # load's mask), and keeps their metadata past the dry run of an inner
        # loop that takes it (rows' copies, replayed in the K loop's).
        lengths = torch.randint(0, 129, [64], device=DEVICE)
        lengths[::16] = 128  # each row tile's loop covers y
        offsets = torch.cat([lengths.new_zeros(1), lengths.cumsum(0)])
        x = torch.randn(int(offsets[-1]), device=DEVICE)
        y = torch.randn(64, 128, device=DEVICE)
        _, out = code_and_output(jagged_add, (x, offsets, y), block_sizes=[16, 16])
        expected = y.clone()
        for i, n in enumerate(lengths.tolist()):
            expected[i, :n] += x[offsets[i] : offsets[i] + n]
        torch.testing.assert_close(out, expected)
        a = torch.randn(256, 100, device=DEVICE, dtype=torch.bfloat16)
        w = torch.randn(4, 100, 200, device=DEVICE, dtype=torch.bfloat16)
        order = torch.randperm(256, device=DEVICE, dtype=torch.int32)
        counts = torch.tensor([64, 100, 60, 32], device=DEVICE, dtype=torch.int32)
        starts = (counts.cumsum(0) - counts).to(torch.int32)
        args = (a, w, order, starts, counts, 100)
        _, out = code_and_output(
            segment_mm, args, block_sizes=[32, 128, 64], num_stages=3
        )
        expert = torch.repeat_interleave(torch.arange(4, device=DEVICE), counts.long())
        rows = order.long()
        expected = torch.zeros_like(out)
        expected[rows] = torch.bmm(a[rows].float()[:, None], w[expert].float())[:, 0]
        torch.testing.assert_close(out, expected, rtol=1e-2, atol=1e-1)

    def test_loop_invariant_code_motion(self) -> None:
        # A value the inner loop does not vary is computed, and staged for its
        # MMA, once ahead of the loop (Triton's LICM).
        x = torch.randn(256, 64, device=DEVICE, dtype=torch.bfloat16)
        y = torch.randn(64, 256, device=DEVICE, dtype=torch.bfloat16)
        code, out = code_and_output(panel_mm, (x, y), block_sizes=[128, 64])
        self.assertIn("_helion_staged", code)
        torch.testing.assert_close(
            out, (x * 2).float() @ y.float(), rtol=1e-2, atol=1e-1
        )

    def test_scan_mixed_layouts(self) -> None:
        # A scan's operands from differently laid out values share one layout.
        x = torch.randn(32, 64, device=DEVICE)
        idx = torch.arange(32, device=DEVICE, dtype=torch.int32)
        _, out = code_and_output(scan_pair, (x, idx), block_sizes=[32, 32])
        torch.testing.assert_close(out, torch.cummax(x, 0).values)

    def test_scan_of_unreplayable_auto_value(self) -> None:
        # A tile smaller than the warps keeps an auto layout, and a log (no
        # recipe) cannot replay: the scan lays out that value itself.
        x = torch.rand(64, device=DEVICE) + 0.5
        _, out = code_and_output(log_cumsum, (x,), block_sizes=[16], num_warps=4)
        expected = torch.log(x).view(4, 16).cumsum(1).view(-1)
        torch.testing.assert_close(out, expected)


if __name__ == "__main__":
    unittest.main()
