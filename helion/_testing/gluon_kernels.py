"""Gluon-backend kernels shared by the GPU tests (``test/test_gluon.py``,
``test/test_gluon_ring.py``) and ``test/test_gluon_units.py`` (their code
generated on CPU)."""

from __future__ import annotations

import torch

import helion
import helion.language as hl


@helion.kernel(static_shapes=True, backend="gluon")
def dot_mm(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    m, k = x.size()
    _, n = y.size()
    out = torch.empty([m, n], dtype=torch.float32, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = hl.dot(x[tile_m, tile_k], y[tile_k, tile_n], acc=acc)
        out[tile_m, tile_n] = acc
    return out


@helion.kernel(static_shapes=True, backend="gluon")
def half_mm(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    m, k = x.size()
    _, n = y.size()
    out = torch.empty([m, n], dtype=torch.float16, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float16)
        for tile_k in hl.tile(k):
            acc = hl.dot(x[tile_m, tile_k], y[tile_k, tile_n], acc=acc)
        out[tile_m, tile_n] = acc
    return out


@helion.kernel(static_shapes=True, backend="gluon")
def split_k_mm(x: torch.Tensor, y: torch.Tensor, offset: int = 0) -> torch.Tensor:
    m, k = x.size()
    _, n = y.size()
    offset = hl.specialize(offset)
    out = torch.zeros([m, n], dtype=torch.float32, device=x.device)
    for tile_m, tile_n, outer_k in hl.tile([m, n, k], block_size=[None, None, 256]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for inner_k in hl.tile(outer_k.begin + offset, outer_k.end):
            acc = torch.addmm(acc, x[tile_m, inner_k], y[inner_k, tile_n])
        hl.atomic_add(out, [tile_m, tile_n], acc)
    return out


@helion.kernel(static_shapes=True, backend="gluon")
def nvfp4_mm(
    x: torch.Tensor, x_scale: torch.Tensor, y: torch.Tensor, y_scale: torch.Tensor
) -> torch.Tensor:
    """nvfp4 (e4m3 scales per 16) times nvfp4, both packed along K."""
    m = x.size(0)
    n = y.size(1)
    out = torch.empty([m, n], dtype=torch.float32, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for kk in hl.grid(y.size(0) // 128):
            acc = hl.dot_scaled(
                x[tile_m, hl.arange(128) + kk * 128],
                x_scale[tile_m, hl.arange(16) + kk * 16],
                "e2m1",
                y[hl.arange(128) + kk * 128, tile_n],
                y_scale[tile_n, hl.arange(16) + kk * 16],
                "e2m1",
                acc=acc,
            )
        out[tile_m, tile_n] = acc
    return out


@helion.kernel(static_shapes=True, backend="gluon")
def mm_then_mm(x: torch.Tensor, w: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """A long dot of inputs, then a dot of its output: both on the MMA
    partition's channel, the second's activations from the gated producer
    (plain loads under barrier mode)."""
    m, k = x.size()
    _, n = w.size()
    _, n2 = v.size()
    y = torch.empty([m, n], dtype=x.dtype, device=x.device)
    out = torch.empty([m, n2], dtype=torch.float32, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = hl.dot(x[tile_m, tile_k], w[tile_k, tile_n], acc=acc)
        y[tile_m, tile_n] = acc.to(x.dtype)
    for tile_p, tile_q in hl.tile([m, n2]):
        acc2 = hl.zeros([tile_p, tile_q], dtype=torch.float32)
        for tile_j in hl.tile(n):
            acc2 = hl.dot(y[tile_p, tile_j], v[tile_j, tile_q], acc=acc2)
        out[tile_p, tile_q] = acc2
    return out


@helion.kernel(static_shapes=True, backend="gluon")
def mm_then_scaled_mm(
    x: torch.Tensor, w: torch.Tensor, v: torch.Tensor
) -> torch.Tensor:
    """``mm_then_mm`` with the second dot's activation doubled in the body (a
    filled operand, ``gluon_ring.ring_fill``)."""
    m, k = x.size()
    _, n = w.size()
    _, n2 = v.size()
    y = torch.empty([m, n], dtype=x.dtype, device=x.device)
    out = torch.empty([m, n2], dtype=torch.float32, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = hl.dot(x[tile_m, tile_k], w[tile_k, tile_n], acc=acc)
        y[tile_m, tile_n] = acc.to(x.dtype)
    for tile_p, tile_q in hl.tile([m, n2]):
        acc2 = hl.zeros([tile_p, tile_q], dtype=torch.float32)
        for tile_j in hl.tile(n):
            a = (y[tile_p, tile_j].to(torch.float32) * 2).to(x.dtype)
            acc2 = hl.dot(a, v[tile_j, tile_q], acc=acc2)
        out[tile_p, tile_q] = acc2
    return out


@helion.kernel(static_shapes=True, backend="gluon")
def scale_then_wx(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """Weight rows as the MMA's M (swap-AB) over the first root's output."""
    m, k = x.size()
    n = w.size(0)
    y = torch.empty_like(x)
    out = torch.empty([n, m], dtype=torch.float32, device=x.device)
    for tile_r, tile_c in hl.tile([m, k]):
        y[tile_r, tile_c] = x[tile_r, tile_c] * 2
    for tile_n, tile_m in hl.tile([n, m]):
        acc = hl.zeros([tile_n, tile_m], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = hl.dot(w[tile_n, tile_k], y[tile_m, tile_k].T, acc=acc)
        out[tile_n, tile_m] = acc
    return out


@helion.kernel(static_shapes=True, backend="gluon")
def scale_then_chunked_wx(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """``scale_then_wx`` over K chunks, a task each, FP32 partials per chunk: the
    weight a chunked view ([n, chunks, k / chunks], [128, 1, 64] boxes)."""
    m, k = x.size()
    n, chunks, chunk_k = w.size()
    y = torch.empty_like(x)
    y_chunks = y.view(m, chunks, chunk_k)
    out = torch.empty([chunks, n, m], dtype=torch.float32, device=x.device)
    for tile_r, tile_c in hl.tile([m, k]):
        y[tile_r, tile_c] = x[tile_r, tile_c] * 2
    for tile_n, tile_h, tile_m in hl.tile([n, chunks, m], block_size=[None, 1, None]):
        acc = hl.zeros([tile_n, tile_m], dtype=torch.float32)
        for tile_k in hl.tile(chunk_k):
            acc = hl.dot(
                w[tile_n, tile_h.begin, tile_k],
                y_chunks[tile_m, tile_h.begin, tile_k].T,
                acc=acc,
            )
        out[tile_h.begin, tile_n, tile_m] = acc
    return out


@helion.kernel(static_shapes=True, backend="gluon")
def scale_then_normed_wx(
    x: torch.Tensor, g: torch.Tensor, w: torch.Tensor
) -> torch.Tensor:
    """``scale_then_wx`` with the activation the body computes each K step from
    the first root's output and a vector, both loaded ahead of the step's weight
    tile, in the weight's dtype (a norm and a quantization): the body fills its
    slot of the step (``gluon_ring.ring_fill``)."""
    m, k = x.size()
    n = w.size(0)
    y = torch.empty_like(x)
    out = torch.empty([n, m], dtype=torch.float32, device=x.device)
    for tile_r, tile_c in hl.tile([m, k]):
        y[tile_r, tile_c] = x[tile_r, tile_c] * 2
    for tile_n, tile_m in hl.tile([n, m]):
        acc = hl.zeros([tile_n, tile_m], dtype=torch.float32)
        for tile_k in hl.tile(k):
            a = (
                y[tile_m, tile_k].to(torch.float32)
                * g[tile_k].to(torch.float32)[None, :]
            ).to(w.dtype)
            acc = hl.dot(w[tile_n, tile_k], a.T, acc=acc)
        out[tile_n, tile_m] = acc
    return out


@helion.kernel(static_shapes=True, backend="gluon")
def wx_of_scaled_x(x: torch.Tensor, g: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """Weight rows over an activation the body scales by a vector each K step,
    in the weight's dtype, the weight tile loaded first: the activation's read
    joins the weight's ring step."""
    t, k = x.size()
    n = w.size(0)
    out = torch.empty([n, t], dtype=torch.float32, device=x.device)
    for tile_n, tile_t in hl.tile([n, t]):
        acc = hl.zeros([tile_n, tile_t], dtype=torch.float32)
        for tile_k in hl.tile(k):
            weight = w[tile_n, tile_k]
            a = (
                x[tile_t, tile_k].to(torch.float32)
                * g[tile_k].to(torch.float32)[None, :]
            ).to(w.dtype)
            acc = hl.dot(weight, a.T, acc=acc)
        out[tile_n, tile_t] = acc
    return out


@helion.kernel(static_shapes=True, backend="gluon")
def gate_up_wx(
    x: torch.Tensor, w1: torch.Tensor, w3: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Two weights' rows over one activation tile a K step (an MLP's gate and
    up): one load of the activation feeds both dots."""
    t, k = x.size()
    n = w1.size(0)
    out1 = torch.empty([n, t], dtype=torch.float32, device=x.device)
    out3 = torch.empty([n, t], dtype=torch.float32, device=x.device)
    for tile_n, tile_t in hl.tile([n, t]):
        acc1 = hl.zeros([tile_n, tile_t], dtype=torch.float32)
        acc3 = hl.zeros([tile_n, tile_t], dtype=torch.float32)
        for tile_k in hl.tile(k):
            a = x[tile_t, tile_k]
            acc1 = hl.dot(w1[tile_n, tile_k], a.T, acc=acc1)
            acc3 = hl.dot(w3[tile_n, tile_k], a.T, acc=acc3)
        out1[tile_n, tile_t] = acc1
        out3[tile_n, tile_t] = acc3
    return out1, out3


@helion.kernel(static_shapes=True, backend="gluon")
def gate_up_then_wide_mm(
    x: torch.Tensor, w1: torch.Tensor, w3: torch.Tensor, v: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``gate_up_wx`` keeping its gate half in bf16 too, then ``v``'s rows over
    that half in tiles twice as wide: of one task, the second root's
    accumulator ring takes a single buffer (a worker runs one of its tasks)."""
    t, k = x.size()
    n = w1.size(0)
    r = v.size(0)
    out1 = torch.empty([n, t], dtype=torch.float32, device=x.device)
    out3 = torch.empty([n, t], dtype=torch.float32, device=x.device)
    hidden = torch.empty([t, n], dtype=torch.bfloat16, device=x.device)
    out4 = torch.empty([r, t], dtype=torch.float32, device=x.device)
    for tile_n, tile_t in hl.tile([n, t]):
        acc1 = hl.zeros([tile_n, tile_t], dtype=torch.float32)
        acc3 = hl.zeros([tile_n, tile_t], dtype=torch.float32)
        for tile_k in hl.tile(k):
            a = x[tile_t, tile_k]
            acc1 = hl.dot(w1[tile_n, tile_k], a.T, acc=acc1)
            acc3 = hl.dot(w3[tile_n, tile_k], a.T, acc=acc3)
        out1[tile_n, tile_t] = acc1
        out3[tile_n, tile_t] = acc3
        hidden[tile_t, tile_n] = acc1.T.to(torch.bfloat16)
    for tile_r, tile_u in hl.tile([r, t]):
        acc4 = hl.zeros([tile_r, tile_u], dtype=torch.float32)
        for tile_j in hl.tile(n):
            acc4 = hl.dot(v[tile_r, tile_j], hidden[tile_u, tile_j].T, acc=acc4)
        out4[tile_r, tile_u] = acc4
    return out1, out3, out4


@helion.kernel(static_shapes=True, backend="gluon")
def wx_then_scaled_vx(
    x: torch.Tensor, w: torch.Tensor, v: torch.Tensor
) -> torch.Tensor:
    """Two K loops of a task: ``w`` times the input, then ``v`` times the input
    doubled in the body each K step, which fills its slot of the step: no
    producer streams the gated group the filled operand takes, so the body
    arrives for it at the first loop's steps (the weight producer only waits)."""
    m, k = x.size()
    n = w.size(0)
    out = torch.empty([n, m], dtype=torch.float32, device=x.device)
    for tile_n, tile_m in hl.tile([n, m]):
        acc = hl.zeros([tile_n, tile_m], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = hl.dot(w[tile_n, tile_k], x[tile_m, tile_k].T, acc=acc)
        acc2 = hl.zeros([tile_n, tile_m], dtype=torch.float32)
        for tile_k in hl.tile(k):
            a = (x[tile_m, tile_k].to(torch.float32) * 2).to(x.dtype)
            acc2 = hl.dot(v[tile_n, tile_k], a.T, acc=acc2)
        out[tile_n, tile_m] = acc + acc2
    return out


@helion.kernel(static_shapes=True, backend="gluon")
def gated_wy_then_scaled_vx(
    x: torch.Tensor, g: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """The first root doubles ``x`` into ``y``; the second multiplies ``w1`` by
    ``y`` (a TMA operand gated on the first root); the third multiplies ``w2``
    by ``x`` scaled by ``g`` in the body each K step, whose gating group the
    second root's ``y`` streams on the same channel: the body could not arrive
    for that group, so the computed operand is not filled and its dot issues
    from the body."""
    m, k = x.size()
    n = w1.size(0)
    y = torch.empty_like(x)
    out1 = torch.empty([n, m], dtype=torch.float32, device=x.device)
    out2 = torch.empty([n, m], dtype=torch.float32, device=x.device)
    for tile_r, tile_c in hl.tile([m, k]):
        y[tile_r, tile_c] = x[tile_r, tile_c] * 2
    for tile_n, tile_m in hl.tile([n, m]):
        acc = hl.zeros([tile_n, tile_m], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = hl.dot(w1[tile_n, tile_k], y[tile_m, tile_k].T, acc=acc)
        out1[tile_n, tile_m] = acc
    for tile_n, tile_m in hl.tile([n, m]):
        acc = hl.zeros([tile_n, tile_m], dtype=torch.float32)
        for tile_k in hl.tile(k):
            a = (
                x[tile_m, tile_k].to(torch.float32)
                * g[tile_k].to(torch.float32)[None, :]
            ).to(x.dtype)
            acc = hl.dot(w2[tile_n, tile_k], a.T, acc=acc)
        out2[tile_n, tile_m] = acc
    return out1, out2


@helion.kernel(static_shapes=True, backend="gluon")
def gated_wy_beside_scaled_vx(
    x: torch.Tensor, g: torch.Tensor, w1: torch.Tensor, w2: torch.Tensor
) -> torch.Tensor:
    """``gated_wy_then_scaled_vx``'s two dots in one K loop."""
    m, k = x.size()
    n = w1.size(0)
    y = torch.empty_like(x)
    out = torch.empty([n, m], dtype=torch.float32, device=x.device)
    for tile_r, tile_c in hl.tile([m, k]):
        y[tile_r, tile_c] = x[tile_r, tile_c] * 2
    for tile_n, tile_m in hl.tile([n, m]):
        acc = hl.zeros([tile_n, tile_m], dtype=torch.float32)
        acc2 = hl.zeros([tile_n, tile_m], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = hl.dot(w1[tile_n, tile_k], y[tile_m, tile_k].T, acc=acc)
            a = (
                x[tile_m, tile_k].to(torch.float32)
                * g[tile_k].to(torch.float32)[None, :]
            ).to(x.dtype)
            acc2 = hl.dot(w2[tile_n, tile_k], a.T, acc=acc2)
        out[tile_n, tile_m] = acc + acc2
    return out


@helion.kernel(static_shapes=True, backend="gluon")
def filled_beside_two_dots(
    x: torch.Tensor,
    y: torch.Tensor,
    z: torch.Tensor,
    v: torch.Tensor,
    w: torch.Tensor,
    u: torch.Tensor,
) -> torch.Tensor:
    """One K loop of three dots: ``v`` times an operand the body computes (from
    the tile's indices, in ``x``'s dtype), which fills its slot of the step, then
    ``w`` times ``y`` and ``u`` times ``z`` (TMA operands): the MMA channel's
    other steps run between the body's fills."""
    m, k = x.size()
    n = w.size(0)
    out = torch.empty([n, m], dtype=torch.float32, device=x.device)
    for tile_n, tile_m in hl.tile([n, m]):
        acc = hl.zeros([tile_n, tile_m], dtype=torch.float32)
        acc2 = hl.zeros([tile_n, tile_m], dtype=torch.float32)
        acc3 = hl.zeros([tile_n, tile_m], dtype=torch.float32)
        for tile_k in hl.tile(k):
            a = (
                tile_m.index[:, None].to(torch.float32) * 0.01
                + tile_k.index[None, :].to(torch.float32) * 0.001
            ).to(x.dtype)
            acc = hl.dot(v[tile_n, tile_k], a.T, acc=acc)
            acc2 = hl.dot(w[tile_n, tile_k], y[tile_m, tile_k].T, acc=acc2)
            acc3 = hl.dot(u[tile_n, tile_k], z[tile_m, tile_k].T, acc=acc3)
        out[tile_n, tile_m] = acc + acc2 + acc3
    return out


@helion.kernel(static_shapes=True, backend="gluon")
def filled_after_a_lagging_body(
    x: torch.Tensor, w: torch.Tensor, v: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """A body-only root (a chain of dependent updates of ``x``), then ``w``
    times ``x`` (TMA operands, which the MMA partition runs while the body is
    still in the first root), then ``v`` times the first root's output, which
    the body fills each K step."""
    m, k = x.size()
    n = w.size(0)
    y = torch.empty_like(x)
    out1 = torch.empty([n, m], dtype=torch.float32, device=x.device)
    out2 = torch.empty([n, m], dtype=torch.float32, device=x.device)
    for tile_r, tile_c in hl.tile([m, k]):
        a = x[tile_r, tile_c].to(torch.float32)
        for _ in hl.tile(2048, block_size=1):
            a = a * 0.5 + 1.0
        y[tile_r, tile_c] = a.to(x.dtype)
    for tile_n, tile_m in hl.tile([n, m]):
        acc = hl.zeros([tile_n, tile_m], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = hl.dot(w[tile_n, tile_k], x[tile_m, tile_k].T, acc=acc)
        out1[tile_n, tile_m] = acc
    for tile_n, tile_m in hl.tile([n, m]):
        acc = hl.zeros([tile_n, tile_m], dtype=torch.float32)
        for tile_k in hl.tile(k):
            a = (y[tile_m, tile_k].to(torch.float32) * 2).to(x.dtype)
            acc = hl.dot(v[tile_n, tile_k], a.T, acc=acc)
        out2[tile_n, tile_m] = acc
    return out1, out2


@helion.kernel(static_shapes=True, backend="gluon")
def scale_then_two_wx(
    x: torch.Tensor, w1: torch.Tensor, w3: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """``scale_then_wx`` for two weights, each product a root (task) of its own."""
    m, k = x.size()
    n = w1.size(0)
    y = torch.empty_like(x)
    out1 = torch.empty([n, m], dtype=torch.float32, device=x.device)
    out3 = torch.empty([n, m], dtype=torch.float32, device=x.device)
    for tile_r, tile_c in hl.tile([m, k]):
        y[tile_r, tile_c] = x[tile_r, tile_c] * 2
    for tile_n, tile_m in hl.tile([n, m]):
        acc = hl.zeros([tile_n, tile_m], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = hl.dot(w1[tile_n, tile_k], y[tile_m, tile_k].T, acc=acc)
        out1[tile_n, tile_m] = acc
    for tile_n, tile_m in hl.tile([n, m]):
        acc = hl.zeros([tile_n, tile_m], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = hl.dot(w3[tile_n, tile_k], y[tile_m, tile_k].T, acc=acc)
        out3[tile_n, tile_m] = acc
    return out1, out3


@helion.kernel(static_shapes=True, backend="gluon")
def scale_then_wx_and_f16_vx(
    x: torch.Tensor, w: torch.Tensor, xh: torch.Tensor, v: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """``scale_then_wx`` and, after its K loop in the same task, an fp16 one
    (tiles of another shape)."""
    m, k = x.size()
    n = w.size(0)
    kv = xh.size(1)
    y = torch.empty_like(x)
    yh = torch.empty_like(xh)
    out = torch.empty([n, m], dtype=torch.float32, device=x.device)
    outh = torch.empty([n, m], dtype=torch.float32, device=x.device)
    for tile_r, tile_c in hl.tile([m, kv]):
        yh[tile_r, tile_c] = xh[tile_r, tile_c] * 2
    for tile_r, tile_c in hl.tile([m, k]):
        y[tile_r, tile_c] = x[tile_r, tile_c] * 2
    for tile_n, tile_m in hl.tile([n, m]):
        acc = hl.zeros([tile_n, tile_m], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = hl.dot(w[tile_n, tile_k], y[tile_m, tile_k].T, acc=acc)
        out[tile_n, tile_m] = acc
        acc = hl.zeros([tile_n, tile_m], dtype=torch.float32)
        for tile_k in hl.tile(kv):
            acc = hl.dot(v[tile_n, tile_k], yh[tile_m, tile_k].T, acc=acc)
        outh[tile_n, tile_m] = acc
    return out, outh


@helion.kernel(static_shapes=True, backend="gluon")
def scale_then_wx_and_nvfp4(
    x: torch.Tensor,
    w: torch.Tensor,
    a: torch.Tensor,
    a_scale: torch.Tensor,
    b: torch.Tensor,
    b_scale: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``scale_then_wx`` and, in the same task, an nvfp4 product (e4m3 scales
    per 16, both packed along K)."""
    m, k = x.size()
    n = w.size(0)
    y = torch.empty_like(x)
    out = torch.empty([n, m], dtype=torch.float32, device=x.device)
    scaled = torch.empty([n, m], dtype=torch.float32, device=x.device)
    for tile_r, tile_c in hl.tile([m, k]):
        y[tile_r, tile_c] = x[tile_r, tile_c] * 2
    for tile_n, tile_m in hl.tile([n, m]):
        acc = hl.zeros([tile_n, tile_m], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = hl.dot(w[tile_n, tile_k], y[tile_m, tile_k].T, acc=acc)
        out[tile_n, tile_m] = acc
        acc = hl.zeros([tile_n, tile_m], dtype=torch.float32)
        for kk in hl.grid(b.size(0) // 128):
            acc = hl.dot_scaled(
                a[tile_n, hl.arange(128) + kk * 128],
                a_scale[tile_n, hl.arange(16) + kk * 16],
                "e2m1",
                b[hl.arange(128) + kk * 128, tile_m],
                b_scale[tile_m, hl.arange(16) + kk * 16],
                "e2m1",
                acc=acc,
            )
        scaled[tile_n, tile_m] = acc
    return out, scaled


@helion.kernel(static_shapes=True, backend="gluon")
def scale_then_nested_wx(
    x: torch.Tensor, w: torch.Tensor, v: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """``scale_then_wx`` with a second K loop, over ``v``, in the first's body."""
    m, k = x.size()
    n = w.size(0)
    y = torch.empty_like(x)
    out = torch.empty([n, m], dtype=torch.float32, device=x.device)
    inner_out = torch.empty([n, m], dtype=torch.float32, device=x.device)
    for tile_r, tile_c in hl.tile([m, k]):
        y[tile_r, tile_c] = x[tile_r, tile_c] * 2
    for tile_n, tile_m in hl.tile([n, m]):
        acc = hl.zeros([tile_n, tile_m], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = hl.dot(w[tile_n, tile_k], y[tile_m, tile_k].T, acc=acc)
            inner = hl.zeros([tile_n, tile_m], dtype=torch.float32)
            for tile_j in hl.tile(k):
                inner = hl.dot(v[tile_n, tile_j], y[tile_m, tile_j].T, acc=inner)
            inner_out[tile_n, tile_m] = inner
        out[tile_n, tile_m] = acc
    return out, inner_out


@helion.kernel(static_shapes=True, backend="gluon")
def split_k_parts(
    x: torch.Tensor, w4: torch.Tensor, part: torch.Tensor
) -> torch.Tensor:
    """Split K: the tasks of one block of 64 rows write their parts
    (``part``), the next root sums them.  ``w4``: [n / 64, k / 128, 64, 128]."""
    t, k = x.size()
    blocks, steps, rows, block_k = w4.size()
    splits = part.size(0)
    out = torch.empty([t, blocks * rows], dtype=torch.float32, device=x.device)
    out3 = out.view(t, blocks, rows)
    part4 = part.view(splits, t, blocks, rows)
    x3 = x.view(t, steps, block_k)
    k_len = k // splits
    for tile_s, tile_b in hl.tile([splits, blocks], block_size=[1, 1]):
        acc = hl.zeros([rows, t], dtype=torch.float32)
        for tile_k in hl.tile(k_len, block_size=block_k):
            kb = (tile_s.begin * k_len + tile_k.begin) // block_k
            w_k = hl.load(
                w4,
                [
                    tile_b.id + hl.zeros([], dtype=torch.int32),
                    kb + hl.zeros([], dtype=torch.int32),
                    slice(None),
                    slice(None),
                ],
            )
            acc = hl.dot(w_k, x3[:, kb, :].permute(1, 0), acc=acc)
        part4[tile_s.begin, :, tile_b.begin, :] = acc.permute(1, 0)
    for tile_c in hl.tile(blocks, block_size=1):
        out3[:, tile_c.begin, :] = torch.sum(part4[:, :, tile_c.begin, :], dim=0)
    return out


@helion.kernel(static_shapes=True, backend="gluon")
def split_k_halves(
    x: torch.Tensor, w4: torch.Tensor, part: torch.Tensor
) -> torch.Tensor:
    """``split_k_parts`` with each task's K range in two halves, stored apart
    (``part``: [splits, 2, t, n])."""
    t, k = x.size()
    blocks, steps, rows, block_k = w4.size()
    splits = part.size(0)
    out = torch.empty([t, blocks * rows], dtype=torch.float32, device=x.device)
    out3 = out.view(t, blocks, rows)
    part5 = part.view(splits, 2, t, blocks, rows)
    x3 = x.view(t, steps, block_k)
    half = k // splits // 2
    for tile_s, tile_b in hl.tile([splits, blocks], block_size=[1, 1]):
        low = hl.zeros([rows, t], dtype=torch.float32)
        high = hl.zeros([rows, t], dtype=torch.float32)
        for tile_k in hl.tile(half, block_size=block_k):
            kb = (tile_s.begin * 2 * half + tile_k.begin) // block_k
            low = hl.dot(w4[tile_b.begin, kb, :, :], x3[:, kb, :].T, acc=low)
            kh = kb + half // block_k
            high = hl.dot(w4[tile_b.begin, kh, :, :], x3[:, kh, :].T, acc=high)
        part5[tile_s.begin, 0, :, tile_b.begin, :] = low.T
        part5[tile_s.begin, 1, :, tile_b.begin, :] = high.T
    for tile_c in hl.tile(blocks, block_size=1):
        halves = torch.sum(part5[:, :, :, tile_c.begin, :], dim=0)
        out3[:, tile_c.begin, :] = torch.sum(halves, dim=0)
    return out


@helion.kernel(static_shapes=True, backend="gluon")
def crossed_parts(x: torch.Tensor, p: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """Two parts from one root, transposed: the tasks of one ``c`` write
    ``p[:, c]`` along the first task axis and ``q[:, c]`` along the second."""
    a_n, b_n, n = x.size()
    out = torch.empty([b_n, n], dtype=torch.float32, device=x.device)
    for tile_a, tile_b in hl.tile([a_n, b_n], block_size=[1, 1]):
        v = x[tile_a.begin, tile_b.begin, :].to(torch.float32)
        p[tile_a.begin, tile_b.begin, :] = v
        q[tile_b.begin, tile_a.begin, :] = v * 2
    for tile_c in hl.tile(b_n, block_size=1):
        c = tile_c.begin
        out[c, :] = p[:, c, :].sum(0) + q[:, c, :].sum(0)
    return out


@helion.kernel(static_shapes=True, backend="gluon")
def gather_rms_norm(
    x: torch.Tensor, weight: torch.Tensor, partial: torch.Tensor, gathered: torch.Tensor
) -> torch.Tensor:
    """An RMSNorm over a row's parts: each part's task writes its sum of
    squares (``partial``: [rows, parts]) and its values (``gathered``); each
    part's norm task reads the row's sums and its part's values.
    ``block_sizes``: both roots' part width."""
    rows, hidden = x.size()
    out = torch.empty_like(x)
    for tile_t, tile_n in hl.tile([rows, hidden], block_size=[1, None]):
        values = x[tile_t.begin, tile_n] * 2.0
        partial[tile_t.begin, tile_n.id] = torch.sum(values * values)
        gathered[tile_t.begin, tile_n] = values
    for tile_t, tile_n in hl.tile([rows, hidden], block_size=[1, None]):
        scale = torch.rsqrt(torch.sum(partial[tile_t.begin, :]) / hidden + 1e-6)
        out[tile_t.begin, tile_n] = (
            gathered[tile_t.begin, tile_n] * scale * weight[tile_n]
        )
    return out


@helion.kernel(static_shapes=True, backend="gluon")
def scaled_gather_rms_norm(
    x: torch.Tensor,
    weight: torch.Tensor,
    rows_in: torch.Tensor,
    table: torch.Tensor,
    sums: torch.Tensor,
    partial: torch.Tensor,
    gathered: torch.Tensor,
) -> torch.Tensor:
    """``gather_rms_norm`` times a table's total plus one of its row sums: a
    first root writes the table (``table``, a row a task from ``rows_in``)
    and each row's sum (``sums``); every norm task reads the table whole and
    one sum.  ``block_sizes``: both norm roots' part width."""
    rows, hidden = x.size()
    out = torch.empty_like(x)
    for tile_e in hl.tile(table.size(0), block_size=1):
        table[tile_e.begin, :] = rows_in[tile_e.begin, :] * 0.5
        sums[tile_e] = torch.sum(rows_in[tile_e.begin, :])[None]
    for tile_t, tile_n in hl.tile([rows, hidden], block_size=[1, None]):
        values = x[tile_t.begin, tile_n] * 2.0
        partial[tile_t.begin, tile_n.id] = torch.sum(values * values)
        gathered[tile_t.begin, tile_n] = values
    for tile_t, tile_n in hl.tile([rows, hidden], block_size=[1, None]):
        scale = torch.rsqrt(torch.sum(partial[tile_t.begin, :]) / hidden + 1e-6)
        total = (
            torch.sum(torch.sum(table[:, :], dim=1)) + sums[tile_t.begin % sums.size(0)]
        )
        out[tile_t.begin, tile_n] = (
            gathered[tile_t.begin, tile_n] * scale * weight[tile_n]
        ) * total
    return out


@helion.kernel(static_shapes=True, backend="gluon")
def split_k_gemv(x: torch.Tensor, w: torch.Tensor, part: torch.Tensor) -> torch.Tensor:
    """Split K over output tiles of a tuned width, the split the slower task
    axis: each task writes its part (``part``), the next root sums a tile's.
    ``block_sizes``: the parts' tile, their K step and the sum's tile."""
    t, k = x.size()
    n = w.size(0)
    splits = part.size(0)
    out = torch.empty([t, n], dtype=torch.float32, device=x.device)
    k_len = k // splits
    for tile_n, tile_s in hl.tile([n, splits], block_size=[None, 1]):
        acc = hl.zeros([tile_n, t], dtype=torch.float32)
        for tile_k in hl.tile(tile_s.begin * k_len, tile_s.begin * k_len + k_len):
            acc = hl.dot(w[tile_n, tile_k], x[:, tile_k].permute(1, 0), acc=acc)
        part[tile_s.begin, :, tile_n] = acc.permute(1, 0)
    for tile_c in hl.tile(n):
        out[:, tile_c] = part[:, :, tile_c].sum(0)
    return out


@helion.kernel(static_shapes=True, backend="gluon")
def live_barrier_chain(
    x: torch.Tensor, w: torch.Tensor, rows: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """``x + 1``, the first ``rows`` rows of ``w`` times all of it, then ``x +
    1`` plus the product's total: root barriers chain the roots, the last one's
    read of ``x + 1`` relying on the middle one's barrier, which it publishes
    after waiting on the first one's."""
    m, n = x.size()
    r, _ = w.size()
    act = torch.empty_like(x)
    out = torch.zeros([r, n], dtype=torch.float32, device=x.device)
    res = torch.empty_like(x)
    for tile_m, tile_n in hl.tile([m, n]):
        act[tile_m, tile_n] = x[tile_m, tile_n] + 1
    for tile_r in hl.tile(r, block_size=16):
        if tile_r.begin < rows[0]:
            weight = w[tile_r, :]
            out[tile_r, :] = hl.dot(
                weight, act[:, :].to(torch.bfloat16), out_dtype=torch.float32
            )
    for tile_m, tile_n in hl.tile([m, n]):
        res[tile_m, tile_n] = act[tile_m, tile_n] + torch.sum(out[:, :], dim=[0, 1])
    return act, out, res


@helion.kernel(static_shapes=True, backend="gluon")
def live_mm_scale_mm(
    x: torch.Tensor, y: torch.Tensor, w: torch.Tensor, rows: torch.Tensor
) -> torch.Tensor:
    """A matmul and a second matmul over the first ``rows[0]`` rows, between
    them each of the first ``rows[1]`` rows scaled by its sum over every column
    tile (rows past either bound stay zero).  Each root waits on the one before
    key by key (the row tile, every root's slowest axis)."""
    m, k = x.size()
    _, n = y.size()
    _, o = w.size()
    h = torch.zeros([m, n], dtype=torch.float32, device=x.device)
    h_sum = torch.zeros([n // 128, m], dtype=torch.float32, device=x.device)
    scaled = torch.zeros([m, n], dtype=torch.bfloat16, device=x.device)
    out = torch.zeros([m, o], dtype=torch.float32, device=x.device)
    for tile_n, tile_m in hl.tile([n, m], block_size=[128, None]):
        if tile_m.begin < rows[0]:
            acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
            for tile_k in hl.tile(k):
                acc = hl.dot(x[tile_m, tile_k], y[tile_k, tile_n], acc=acc)
            h[tile_m, tile_n] = acc
            h_sum[tile_n.id, tile_m] = torch.sum(acc, dim=1)
    for tile_c, tile_r in hl.tile([n, m], block_size=[64, None]):
        if tile_r.begin < rows[1]:
            total = torch.sum(h_sum[:, tile_r], dim=0)
            scaled[tile_r, tile_c] = (h[tile_r, tile_c] * total[:, None]).to(
                torch.bfloat16
            )
    for tile_o, tile_q in hl.tile([o, m], block_size=[128, None]):
        if tile_q.begin < rows[0]:
            acc2 = hl.zeros([tile_q, tile_o], dtype=torch.float32)
            for tile_j in hl.tile(n):
                acc2 = hl.dot(scaled[tile_q, tile_j], w[tile_j, tile_o], acc=acc2)
            out[tile_q, tile_o] = acc2
    return out


@helion.kernel(static_shapes=True, backend="gluon")
def gather_wrapping_columns(cache: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    """Columns 120 to 127 of ``rows``.  From lane 8 on the int32 sum is below 0, so each
    column is 2**32 below the one that the box has, and outside of the cache."""
    out = torch.empty([*rows.shape, 64], dtype=cache.dtype, device=cache.device)
    for tile_b in hl.tile(rows.size(0), block_size=1):
        columns = (hl.arange(64, dtype=torch.int32) + 2147483640).to(torch.int64)
        columns = columns - 2147483520
        out[tile_b.begin, :, :] = cache[rows[tile_b.begin, :], columns]
    return out


@helion.kernel(
    static_shapes=True,
    backend="gluon",
    ignore_warnings=[helion.exc.FastMathUnused],
)
def gathered_attention(
    cache: torch.Tensor, rows: torch.Tensor, q: torch.Tensor
) -> torch.Tensor:
    """A sparse attention split per block of ``rows`` (cache row indices): the
    scores of the gathered key rows (128 latent columns, then 64 rope columns
    indexed Triton's way) against the block's queries, then the keys'
    transpose times the probabilities: one MMA reads the gathered rows as they
    are, another their transpose."""
    blocks = rows.size(0)
    out = torch.empty([blocks, 128, q.size(1)], dtype=torch.float32, device=q.device)
    for tile_b in hl.tile(blocks, block_size=1):
        block = tile_b.begin
        picked = rows[block, :]
        keys = cache[picked, :128]
        rope = hl.load(cache, [picked[:, None], (128 + hl.arange(64))[None, :]])
        scores = hl.dot(keys, q[block, :, :128].T, out_dtype=torch.float32)
        scores = hl.dot(rope, q[block, :, 128:].T, acc=scores, out_dtype=torch.float32)
        prob = torch.exp2(scores - torch.amax(scores, dim=0)[None, :])
        out[block, :, :] = hl.dot(keys.T, prob.to(cache.dtype), out_dtype=torch.float32)
    return out


@helion.kernel(static_shapes=True, backend="gluon")
def stacked_page_scores(
    cache: torch.Tensor, pages: torch.Tensor, q: torch.Tensor
) -> torch.Tensor:
    """Per task, two pages of ``cache`` (a paged cache's [64, D] pages) stacked
    along their rows as one 128-row operand of each of ``q``'s row groups' dots
    (relu'd scores): the dots read the pages' boxes from one ring slot, where
    the ring takes them (``gluon_ring``'s stacked view)."""
    tasks = pages.size(0)
    groups = q.size(1)
    out = torch.empty(
        [tasks, groups, 128, q.size(2)], dtype=torch.float32, device=q.device
    )
    for tile_t in hl.tile(tasks, block_size=1):
        t = tile_t.begin
        first = hl.load(pages, [t, 0])
        second = hl.load(pages, [t, 1])
        keys = torch.cat([cache[first, :, :], cache[second, :, :]], dim=0)
        scores = [
            hl.dot(keys, q[t, g, :, :].T, out_dtype=torch.float32)
            for g in hl.static_range(groups)
        ]
        for g in hl.static_range(groups):
            out[t, g, :, :] = torch.relu(scores[g])
    return out


@helion.kernel(static_shapes=True, backend="gluon")
def stacked_page_runs(
    cache: torch.Tensor, pages: torch.Tensor, q: torch.Tensor
) -> torch.Tensor:
    """``stacked_page_scores`` over a run of page pairs a task, its queries
    read once: an inner loop whose step stacks its pair's boxes in one ring slot
    (a loop's dots, which the MMA partition issues where the loop is
    warp-specialized; the step's slot then opens with the stacked operand's first box)."""
    tasks = pages.size(0)
    steps = pages.size(1) // 2
    groups = q.size(1)
    out = torch.empty(
        [tasks, steps, groups, 128, q.size(2)], dtype=torch.float32, device=q.device
    )
    for tile_t in hl.tile(tasks, block_size=1):
        t = tile_t.begin
        queries = [q[t, g, :, :] for g in hl.static_range(groups)]
        for tile_s in hl.tile(steps, block_size=1):
            s = tile_s.begin
            first = hl.load(pages, [t, 2 * s])
            second = hl.load(pages, [t, 2 * s + 1])
            keys = torch.cat([cache[first, :, :], cache[second, :, :]], dim=0)
            scores = [
                hl.dot(keys, queries[g].T, out_dtype=torch.float32)
                for g in hl.static_range(groups)
            ]
            for g in hl.static_range(groups):
                out[t, s, g, :, :] = torch.relu(scores[g])
    return out


@helion.kernel(
    static_shapes=True,
    backend="gluon",
    ignore_warnings=[helion.exc.FastMathUnused],
)
def chunked_gathered_attention(
    cache: torch.Tensor, rows: torch.Tensor, q: torch.Tensor
) -> torch.Tensor:
    """``gathered_attention`` of 512 latent columns in 128-column chunks (a
    sparse MLA split's): from one index load (a dead pick, negative, reading
    row 0), a gather of each chunk and one of the 64 rope columns, the scores
    chained over all five, then each chunk's transpose times the
    probabilities (``out[block, chunk]``), the four issued before any is
    stored: each chunk read by two MMAs, the softmax between them."""
    blocks = rows.size(0)
    out = torch.empty([blocks, 4, 128, q.size(1)], dtype=torch.float32, device=q.device)
    for tile_b in hl.tile(blocks, block_size=1):
        block = tile_b.begin
        picked = rows[block, :]
        safe = torch.where(picked >= 0, picked, 0)
        keys = [cache[safe, :128], cache[safe, 128:256]]
        keys += [cache[safe, 256:384], cache[safe, 384:512]]
        queries = [q[block, :, :128], q[block, :, 128:256]]
        queries += [q[block, :, 256:384], q[block, :, 384:512]]
        scores = hl.dot(keys[0], queries[0].T, out_dtype=torch.float32)
        for c in hl.static_range(1, 4):
            scores = hl.dot(keys[c], queries[c].T, acc=scores, out_dtype=torch.float32)
        rope = cache[safe, 512:]
        scores = hl.dot(rope, q[block, :, 512:].T, acc=scores, out_dtype=torch.float32)
        prob = torch.exp2(scores - torch.amax(scores, dim=0)[None, :]).to(cache.dtype)
        outs = [
            hl.dot(keys[c].T, prob, out_dtype=torch.float32) for c in hl.static_range(4)
        ]
        for c in hl.static_range(4):
            out[block, c, :, :] = outs[c]
    return out


@helion.kernel(static_shapes=True, backend="gluon")
def paged_logits(
    cache: torch.Tensor, pages: torch.Tensor, q: torch.Tensor
) -> torch.Tensor:
    """Each request's key logits (a paged indexer's): 128 cache rows a step,
    16 a page, ``cache[pages[request, row // 16] * 16 + row % 16]`` (rows
    from a page table load through pure ops)."""
    requests, count = pages.size()
    out = torch.empty(
        [requests, count * 16, q.size(1)], dtype=torch.float32, device=q.device
    )
    for tile_r in hl.tile(requests, block_size=1):
        request = tile_r.begin
        for tile_t in hl.tile(count * 16, block_size=128):
            t = tile_t.index
            keys = cache[pages[request, t // 16] * 16 + t % 16, :]
            out[request, tile_t, :] = hl.dot(
                keys, q[request, :, :].T, out_dtype=torch.float32
            )
    return out


@helion.kernel(
    static_shapes=True,
    backend="gluon",
    ignore_warnings=[helion.exc.FastMathUnused],
)
def row_keys_attention(cache: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """Attention a query row a step over its own 128 key rows (``cache``:
    [rows * 128, d]), read by one MMA as they are and by another transposed
    (the scores, then the keys' transpose times the probabilities)."""
    rows, heads, d = q.size()
    out = torch.empty([rows, d, heads], dtype=torch.float32, device=q.device)
    for tile_t in hl.tile(rows):
        for tile_r in hl.tile(tile_t.begin, tile_t.end, block_size=1):
            row = tile_r.begin
            keys = hl.load(
                cache,
                [(row * 128 + hl.arange(128)).unsqueeze(1), hl.arange(d).unsqueeze(0)],
            )
            scores = hl.dot(keys, q[row, :, :].T, out_dtype=torch.float32)
            prob = torch.exp2(scores - torch.amax(scores, dim=0).unsqueeze(0))
            acc = hl.dot(keys.T, prob.to(cache.dtype), out_dtype=torch.float32)
            out[row, :, :] = acc / torch.sum(prob, dim=0).unsqueeze(0)
    return out


@helion.kernel(
    static_shapes=True,
    backend="gluon",
    ignore_warnings=[helion.exc.FastMathUnused],
)
def paired_attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Flash attention a pair of 64-key blocks a step (``k`` / ``v``:
    [pairs, 2, 64, d]): both scores, one online-softmax rescale, then both P V
    products, the second accumulating onto the first's result."""
    m, d = q.size()
    out = torch.empty([m, d], dtype=torch.float32, device=q.device)
    for tile_m in hl.tile(m, block_size=64):
        q_tile = q[tile_m, :]
        run_max = hl.full([tile_m], float("-inf"), dtype=torch.float32)
        run_sum = hl.zeros([tile_m], dtype=torch.float32)
        acc = hl.zeros([tile_m, d], dtype=torch.float32)
        for pair in hl.grid(k.size(0)):
            s_a = hl.dot(q_tile, k[pair, 0, :, :].T, out_dtype=torch.float32)
            s_b = hl.dot(q_tile, k[pair, 1, :, :].T, out_dtype=torch.float32)
            new_max = torch.maximum(
                run_max, torch.maximum(torch.amax(s_a, dim=1), torch.amax(s_b, dim=1))
            )
            correction = torch.exp2(run_max - new_max)
            p_a = torch.exp2(s_a - new_max[:, None])
            p_b = torch.exp2(s_b - new_max[:, None])
            acc = hl.dot(
                p_a.to(q.dtype),
                v[pair, 0, :, :],
                acc=acc * correction[:, None],
                out_dtype=torch.float32,
            )
            acc = hl.dot(
                p_b.to(q.dtype), v[pair, 1, :, :], acc=acc, out_dtype=torch.float32
            )
            run_sum = (
                run_sum * correction + torch.sum(p_a, dim=1) + torch.sum(p_b, dim=1)
            )
            run_max = new_max
        out[tile_m, :] = acc / run_sum[:, None]
    return out


@helion.kernel(
    static_shapes=True,
    backend="gluon",
    ignore_warnings=[helion.exc.FastMathUnused],
)
def wide_mm_then_paired_attention(
    x: torch.Tensor, w: torch.Tensor, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """A weight-rows matmul whose wide boxes size its channel's slot, then
    ``paired_attention`` on that channel: an attention step's four page boxes
    take part of a slot (``gluon_ring._pack_loops``)."""
    m, kk = x.size()
    n = w.size(0)
    rows, d = q.size()
    y = torch.empty([n, m], dtype=torch.float32, device=x.device)
    out = torch.empty([rows, d], dtype=torch.float32, device=q.device)
    for tile_n, tile_m in hl.tile([n, m]):
        acc = hl.zeros([tile_n, tile_m], dtype=torch.float32)
        for tile_k in hl.tile(kk):
            acc = hl.dot(w[tile_n, tile_k], x[tile_m, tile_k].T, acc=acc)
        y[tile_n, tile_m] = acc
    for tile_r in hl.tile(rows, block_size=64):
        q_tile = q[tile_r, :]
        run_max = hl.full([tile_r], float("-inf"), dtype=torch.float32)
        run_sum = hl.zeros([tile_r], dtype=torch.float32)
        o = hl.zeros([tile_r, d], dtype=torch.float32)
        for pair in hl.grid(k.size(0)):
            s_a = hl.dot(q_tile, k[pair, 0, :, :].T, out_dtype=torch.float32)
            s_b = hl.dot(q_tile, k[pair, 1, :, :].T, out_dtype=torch.float32)
            new_max = torch.maximum(
                run_max, torch.maximum(torch.amax(s_a, dim=1), torch.amax(s_b, dim=1))
            )
            correction = torch.exp2(run_max - new_max)
            p_a = torch.exp2(s_a - new_max[:, None])
            p_b = torch.exp2(s_b - new_max[:, None])
            o = hl.dot(
                p_a.to(q.dtype),
                v[pair, 0, :, :],
                acc=o * correction[:, None],
                out_dtype=torch.float32,
            )
            o = hl.dot(
                p_b.to(q.dtype), v[pair, 1, :, :], acc=o, out_dtype=torch.float32
            )
            run_sum = (
                run_sum * correction + torch.sum(p_a, dim=1) + torch.sum(p_b, dim=1)
            )
            run_max = new_max
        out[tile_r, :] = o / run_sum[:, None]
    return y, out


@helion.kernel(
    static_shapes=True,
    backend="gluon",
    ignore_warnings=[helion.exc.FastMathUnused],
)
def wide_mm_then_ranged_attention(
    x: torch.Tensor,
    w: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    bounds: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``wide_mm_then_paired_attention`` over the page pairs ``bounds[0]`` to
    ``bounds[1]``: its packed loop's trip count is a runtime value."""
    m, kk = x.size()
    n = w.size(0)
    rows, d = q.size()
    y = torch.empty([n, m], dtype=torch.float32, device=x.device)
    out = torch.empty([rows, d], dtype=torch.float32, device=q.device)
    for tile_n, tile_m in hl.tile([n, m]):
        acc = hl.zeros([tile_n, tile_m], dtype=torch.float32)
        for tile_k in hl.tile(kk):
            acc = hl.dot(w[tile_n, tile_k], x[tile_m, tile_k].T, acc=acc)
        y[tile_n, tile_m] = acc
    for tile_r in hl.tile(rows, block_size=64):
        q_tile = q[tile_r, :]
        run_max = hl.full([tile_r], float("-inf"), dtype=torch.float32)
        run_sum = hl.zeros([tile_r], dtype=torch.float32)
        o = hl.zeros([tile_r, d], dtype=torch.float32)
        for pair in hl.grid(bounds[0], bounds[1]):
            s_a = hl.dot(q_tile, k[pair, 0, :, :].T, out_dtype=torch.float32)
            s_b = hl.dot(q_tile, k[pair, 1, :, :].T, out_dtype=torch.float32)
            new_max = torch.maximum(
                run_max, torch.maximum(torch.amax(s_a, dim=1), torch.amax(s_b, dim=1))
            )
            correction = torch.exp2(run_max - new_max)
            p_a = torch.exp2(s_a - new_max[:, None])
            p_b = torch.exp2(s_b - new_max[:, None])
            o = hl.dot(
                p_a.to(q.dtype),
                v[pair, 0, :, :],
                acc=o * correction[:, None],
                out_dtype=torch.float32,
            )
            o = hl.dot(
                p_b.to(q.dtype), v[pair, 1, :, :], acc=o, out_dtype=torch.float32
            )
            run_sum = (
                run_sum * correction + torch.sum(p_a, dim=1) + torch.sum(p_b, dim=1)
            )
            run_max = new_max
        out[tile_r, :] = o / run_sum[:, None]
    return y, out


@helion.kernel(
    static_shapes=True,
    backend="gluon",
    ignore_warnings=[helion.exc.FastMathUnused],
)
def summed_mm_then_ranged_attention(
    x: torch.Tensor,
    w: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    bounds: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``wide_mm_then_ranged_attention`` with the matmul's K steps summed in
    registers, a fresh product a step: both roots' dots issue from the MMA
    partition, on one channel whose slot is a matmul step's two boxes.  An attention step's page box is half a slot, so its
    four steps take two slots (``gluon_ring._pack_loops``)."""
    m, kk = x.size()
    n = w.size(0)
    rows, d = q.size()
    y = torch.empty([n, m], dtype=torch.float32, device=x.device)
    out = torch.empty([rows, d], dtype=torch.float32, device=q.device)
    for tile_n, tile_m in hl.tile([n, m]):
        acc = hl.zeros([tile_n, tile_m], dtype=torch.float32)
        for tile_k in hl.tile(kk):
            acc = acc + hl.dot(
                w[tile_n, tile_k], x[tile_m, tile_k].T, out_dtype=torch.float32
            )
        y[tile_n, tile_m] = acc
    for tile_r in hl.tile(rows, block_size=64):
        q_tile = q[tile_r, :]
        run_max = hl.full([tile_r], float("-inf"), dtype=torch.float32)
        run_sum = hl.zeros([tile_r], dtype=torch.float32)
        o = hl.zeros([tile_r, d], dtype=torch.float32)
        for pair in hl.grid(bounds[0], bounds[1]):
            s_a = hl.dot(q_tile, k[pair, 0, :, :].T, out_dtype=torch.float32)
            s_b = hl.dot(q_tile, k[pair, 1, :, :].T, out_dtype=torch.float32)
            new_max = torch.maximum(
                run_max, torch.maximum(torch.amax(s_a, dim=1), torch.amax(s_b, dim=1))
            )
            correction = torch.exp2(run_max - new_max)
            p_a = torch.exp2(s_a - new_max[:, None])
            p_b = torch.exp2(s_b - new_max[:, None])
            o = hl.dot(
                p_a.to(q.dtype),
                v[pair, 0, :, :],
                acc=o * correction[:, None],
                out_dtype=torch.float32,
            )
            o = hl.dot(
                p_b.to(q.dtype), v[pair, 1, :, :], acc=o, out_dtype=torch.float32
            )
            run_sum = (
                run_sum * correction + torch.sum(p_a, dim=1) + torch.sum(p_b, dim=1)
            )
            run_max = new_max
        out[tile_r, :] = o / run_sum[:, None]
    return y, out


@helion.kernel(
    static_shapes=True,
    backend="gluon",
    ignore_warnings=[helion.exc.FastMathUnused],
)
def filled_mm_then_paired_attention(
    x: torch.Tensor,
    w: torch.Tensor,
    v: torch.Tensor,
    q: torch.Tensor,
    k: torch.Tensor,
    vv: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``mm_then_scaled_mm``, then ``paired_attention``, on one channel: with
    ``y`` read through pointers (``indexing``), the filled operand's group has
    no producer, so in the attention's steps another group's producer arrives
    for it (a stand-in skip under its own byte count), once a group where the
    attention packs (``gluon_ring._pack_loops``)."""
    m, kk = x.size()
    _, n = w.size()
    _, n2 = v.size()
    rows, d = q.size()
    y = torch.empty([m, n], dtype=x.dtype, device=x.device)
    z = torch.empty([m, n2], dtype=torch.float32, device=x.device)
    out = torch.empty([rows, d], dtype=torch.float32, device=q.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(kk):
            acc = hl.dot(x[tile_m, tile_k], w[tile_k, tile_n], acc=acc)
        y[tile_m, tile_n] = acc.to(x.dtype)
    for tile_p, tile_q in hl.tile([m, n2]):
        acc2 = hl.zeros([tile_p, tile_q], dtype=torch.float32)
        for tile_j in hl.tile(n):
            a = (y[tile_p, tile_j].to(torch.float32) * 2).to(x.dtype)
            acc2 = hl.dot(a, v[tile_j, tile_q], acc=acc2)
        z[tile_p, tile_q] = acc2
    for tile_r in hl.tile(rows, block_size=64):
        q_tile = q[tile_r, :]
        run_max = hl.full([tile_r], float("-inf"), dtype=torch.float32)
        run_sum = hl.zeros([tile_r], dtype=torch.float32)
        o = hl.zeros([tile_r, d], dtype=torch.float32)
        for pair in hl.grid(k.size(0)):
            s_a = hl.dot(q_tile, k[pair, 0, :, :].T, out_dtype=torch.float32)
            s_b = hl.dot(q_tile, k[pair, 1, :, :].T, out_dtype=torch.float32)
            new_max = torch.maximum(
                run_max, torch.maximum(torch.amax(s_a, dim=1), torch.amax(s_b, dim=1))
            )
            correction = torch.exp2(run_max - new_max)
            p_a = torch.exp2(s_a - new_max[:, None])
            p_b = torch.exp2(s_b - new_max[:, None])
            o = hl.dot(
                p_a.to(q.dtype),
                vv[pair, 0, :, :],
                acc=o * correction[:, None],
                out_dtype=torch.float32,
            )
            o = hl.dot(
                p_b.to(q.dtype), vv[pair, 1, :, :], acc=o, out_dtype=torch.float32
            )
            run_sum = (
                run_sum * correction + torch.sum(p_a, dim=1) + torch.sum(p_b, dim=1)
            )
            run_max = new_max
        out[tile_r, :] = o / run_sum[:, None]
    return z, out


@helion.kernel(static_shapes=True, backend="gluon")
def panel_mm(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Each N step's dot of the task's row panel, scaled in the step (the same
    value at every step: Triton's LICM stages it once)."""
    m, _ = x.size()
    _, n = y.size()
    out = torch.empty([m, n], dtype=torch.float32, device=x.device)
    for tile_m in hl.tile(m):
        a = x[tile_m, :]
        for tile_n in hl.tile(n):
            out[tile_m, tile_n] = hl.dot((a * 2).to(x.dtype), y[:, tile_n])
    return out


@helion.kernel(static_shapes=True, backend="gluon")
def step_scaled_mm(
    x: torch.Tensor, w: torch.Tensor, scale: torch.Tensor
) -> torch.Tensor:
    """Each N step's ``x @ w`` tile (K one step, as ``scale``'s dtype) scaled per
    column: a dot whose result is fresh at every step, which the body reads in
    that step."""
    m, _ = x.size()
    _, n = w.size()
    out = torch.empty([m, n], dtype=torch.bfloat16, device=x.device)
    for tile_m in hl.tile(m):
        for tile_n in hl.tile(n):
            acc = hl.dot(x[tile_m, :], w[:, tile_n], out_dtype=scale.dtype)
            out[tile_m, tile_n] = (acc * scale[tile_n][None, :]).to(torch.bfloat16)
    return out


@helion.kernel(static_shapes=True, backend="gluon")
def lane_scaled_mm(
    x: torch.Tensor, w: torch.Tensor, scales: torch.Tensor
) -> torch.Tensor:
    """Each N step's ``x @ w`` tile (K one step) times its columns' scales,
    read ahead of the dot: its row of ``scales`` ([n // 128, 128]), a
    register read riding the dot's step (a lane)."""
    m, _ = x.size()
    _, n = w.size()
    out = torch.empty([m, n], dtype=torch.bfloat16, device=x.device)
    for tile_m in hl.tile(m):
        for tile_n in hl.tile(n, block_size=128):
            s = scales[tile_n.begin // 128, :]
            acc = hl.dot(x[tile_m, :], w[:, tile_n], out_dtype=torch.float32)
            out[tile_m, tile_n] = (acc * s[None, :]).to(torch.bfloat16)
    return out


@helion.kernel(static_shapes=True, backend="gluon")
def lane_paired_scales_mm(
    x: torch.Tensor, w: torch.Tensor, scales: torch.Tensor
) -> torch.Tensor:
    """``lane_scaled_mm`` with an N step's scales two consecutive rows of
    ``scales`` ([n // 64, 64]) concatenated: two lane boxes, read as one."""
    m, _ = x.size()
    _, n = w.size()
    out = torch.empty([m, n], dtype=torch.bfloat16, device=x.device)
    for tile_m in hl.tile(m):
        for tile_n in hl.tile(n, block_size=128):
            s = torch.cat(
                [scales[tile_n.begin // 64 + k, :] for k in hl.static_range(2)], dim=0
            )
            acc = hl.dot(x[tile_m, :], w[:, tile_n], out_dtype=torch.float32)
            out[tile_m, tile_n] = (acc * s[None, :]).to(torch.bfloat16)
    return out


@helion.kernel(static_shapes=True, backend="gluon")
def lane_scale_bias_mm(
    x: torch.Tensor, w: torch.Tensor, scales: torch.Tensor, bias: torch.Tensor
) -> torch.Tensor:
    """``lane_scaled_mm`` plus a bias row of another tensor read ahead of the
    dot too: register reads of two descriptors riding one step."""
    m, _ = x.size()
    _, n = w.size()
    out = torch.empty([m, n], dtype=torch.bfloat16, device=x.device)
    for tile_m in hl.tile(m):
        for tile_n in hl.tile(n, block_size=128):
            s = scales[tile_n.begin // 128, :]
            b = bias[tile_n.begin // 128, :]
            acc = hl.dot(x[tile_m, :], w[:, tile_n], out_dtype=torch.float32)
            out[tile_m, tile_n] = (acc * s[None, :] + b[None, :]).to(torch.bfloat16)
    return out


@helion.kernel(static_shapes=True, backend="gluon")
def step_pair_mm(
    x: torch.Tensor, w: torch.Tensor, v: torch.Tensor, scale: torch.Tensor
) -> torch.Tensor:
    """Each N step's ``x @ w`` tile scaled per column plus ReLU of its ``x @ v``
    tile (K one step, one ``x`` slot both read): two dots whose results are
    fresh at every step, which the body reads in that step (a step group)."""
    m, _ = x.size()
    _, n = w.size()
    out = torch.empty([m, n], dtype=torch.bfloat16, device=x.device)
    for tile_m in hl.tile(m):
        for tile_n in hl.tile(n):
            a = x[tile_m, :]
            acc = hl.dot(a, w[:, tile_n], out_dtype=torch.float32)
            other = hl.dot(a, v[:, tile_n], out_dtype=torch.float32)
            out[tile_m, tile_n] = (acc * scale[tile_n][None, :] + torch.relu(other)).to(
                torch.bfloat16
            )
    return out


@helion.kernel(static_shapes=True, backend="gluon")
def step_mm_then_step_pair_mm(
    x: torch.Tensor, w: torch.Tensor, v: torch.Tensor, scale: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """``step_scaled_mm`` then ``step_pair_mm``: a lone per-step dot and a step
    group in two roots, whose dots' nodes share names across the graphs."""
    m, _ = x.size()
    _, n = w.size()
    out = torch.empty([m, n], dtype=torch.bfloat16, device=x.device)
    pair = torch.empty([m, n], dtype=torch.bfloat16, device=x.device)
    for tile_m in hl.tile(m):
        for tile_n in hl.tile(n):
            acc = hl.dot(x[tile_m, :], w[:, tile_n], out_dtype=torch.float32)
            out[tile_m, tile_n] = (acc * scale[tile_n][None, :]).to(torch.bfloat16)
    for tile_m in hl.tile(m):
        for tile_n in hl.tile(n):
            a = x[tile_m, :]
            acc = hl.dot(a, w[:, tile_n], out_dtype=torch.float32)
            other = hl.dot(a, v[:, tile_n], out_dtype=torch.float32)
            pair[tile_m, tile_n] = (
                acc * scale[tile_n][None, :] + torch.relu(other)
            ).to(torch.bfloat16)
    return out, pair


@helion.kernel(static_shapes=True, backend="gluon")
def step_pair_around_filled_mm(
    x: torch.Tensor, w: torch.Tensor, v: torch.Tensor, z: torch.Tensor, y: torch.Tensor
) -> torch.Tensor:
    """``step_pair_mm``'s two per-step dots around an inner K loop whose dot reads
    an operand the body computes at each inner step (``z @ 2y``): body work
    between the dots the MMA partition issues at each step."""
    m, _ = x.size()
    _, n = w.size()
    k = z.size(1)
    out = torch.empty([m, n], dtype=torch.bfloat16, device=x.device)
    for tile_m in hl.tile(m):
        for tile_n in hl.tile(n):
            a = x[tile_m, :]
            acc = hl.dot(a, w[:, tile_n], out_dtype=torch.float32)
            r = hl.zeros([tile_m, tile_n], dtype=torch.float32)
            for tile_k in hl.tile(k):
                b = (y[tile_k, tile_n] * 2).to(torch.bfloat16)
                r = hl.dot(z[tile_m, tile_k], b, acc=r)
            other = hl.dot(a, v[:, tile_n], out_dtype=torch.float32)
            out[tile_m, tile_n] = (acc + other + r).to(torch.bfloat16)
    return out


@helion.kernel(static_shapes=True, backend="gluon")
def step_pair_then_mm(
    x: torch.Tensor,
    w: torch.Tensor,
    v: torch.Tensor,
    scale: torch.Tensor,
    u: torch.Tensor,
) -> torch.Tensor:
    """``step_pair_mm`` then a K-loop dot of its output: a step group in a root
    another root depends on (a cross-loop dependency, ``cross_loop_pipeline``)."""
    m, _ = x.size()
    _, n = w.size()
    _, n2 = u.size()
    pair = torch.empty([m, n], dtype=torch.bfloat16, device=x.device)
    out = torch.empty([m, n2], dtype=torch.float32, device=x.device)
    for tile_m in hl.tile(m):
        for tile_n in hl.tile(n):
            a = x[tile_m, :]
            acc = hl.dot(a, w[:, tile_n], out_dtype=torch.float32)
            other = hl.dot(a, v[:, tile_n], out_dtype=torch.float32)
            pair[tile_m, tile_n] = (
                acc * scale[tile_n][None, :] + torch.relu(other)
            ).to(torch.bfloat16)
    for tile_p, tile_q in hl.tile([m, n2]):
        acc2 = hl.zeros([tile_p, tile_q], dtype=torch.float32)
        for tile_j in hl.tile(n):
            acc2 = hl.dot(pair[tile_p, tile_j], u[tile_j, tile_q], acc=acc2)
        out[tile_p, tile_q] = acc2
    return out


@helion.kernel(static_shapes=True, backend="gluon")
def scaled_panel_mm(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Each N step's dot of the task's row panel, scaled once ahead of the loop:
    an operand the body computes that every step's dot reads unchanged."""
    m, _ = x.size()
    _, n = y.size()
    out = torch.empty([m, n], dtype=torch.float32, device=x.device)
    for tile_m in hl.tile(m):
        a = (x[tile_m, :] * 2).to(x.dtype)
        for tile_n in hl.tile(n):
            out[tile_m, tile_n] = hl.dot(a, y[:, tile_n], out_dtype=torch.float32)
    return out


@helion.kernel(static_shapes=True, backend="gluon")
def decayed_state(k: torch.Tensor, v: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
    """Per task the state ``S = g[t] * S + k[t].T @ v[t]`` over the steps ``t`` (a
    chunked linear recurrence): a carried accumulator each step rewrites before
    its dot, whose operands are both loads."""
    b, t, d = k.size()
    e = v.size(2)
    out = torch.empty([b, d, e], dtype=torch.float32, device=k.device)
    for tile_b in hl.tile(b, block_size=1):
        state = hl.zeros([d, e], dtype=torch.float32)
        for tile_t in hl.tile(t):
            decay = g[tile_b.begin, tile_t.begin]
            kt = k[tile_b.begin, tile_t, :].T
            state = hl.dot(kt, v[tile_b.begin, tile_t, :], acc=state * decay)
        out[tile_b.begin, :, :] = state
    return out


@helion.kernel(static_shapes=True, backend="gluon")
def scaled_state(x: torch.Tensor, v: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
    """``decayed_state`` of a computed operand B: each step's rows of ``v``
    scaled by ``g`` (the body computes it every step)."""
    b, m, t = x.size()
    e = v.size(2)
    out = torch.empty([b, m, e], dtype=torch.float32, device=x.device)
    for tile_b in hl.tile(b, block_size=1):
        state = hl.zeros([m, e], dtype=torch.float32)
        for tile_t in hl.tile(t):
            scale = g[tile_b.begin, tile_t]
            w = (v[tile_b.begin, tile_t, :] * scale[:, None]).to(v.dtype)
            state = hl.dot(x[tile_b.begin, :, tile_t], w, acc=state * 0.5)
        out[tile_b.begin, :, :] = state
    return out


@helion.kernel(static_shapes=True, backend="gluon")
def chained_state(k: torch.Tensor, v: torch.Tensor, g: torch.Tensor) -> torch.Tensor:
    """``decayed_state`` of two key halves a step: two dots accumulating onto
    the decayed state one after the other (a chain onto one accumulator)."""
    b, t, d = k.size()
    e = v.size(2)
    out = torch.empty([b, d, e], dtype=torch.float32, device=k.device)
    for tile_b in hl.tile(b, block_size=1):
        state = hl.zeros([d, e], dtype=torch.float32)
        for tile_t in hl.tile(t, block_size=128):
            decay = g[tile_b.begin, tile_t.begin]
            lo, hi = tile_t.begin, tile_t.begin + 64
            state = hl.dot(
                k[tile_b.begin, lo : lo + 64, :].T,
                v[tile_b.begin, lo : lo + 64, :],
                acc=state * decay,
            )
            state = hl.dot(
                k[tile_b.begin, hi : hi + 64, :].T,
                v[tile_b.begin, hi : hi + 64, :],
                acc=state,
            )
        out[tile_b.begin, :, :] = state
    return out


@helion.kernel(
    static_shapes=True, backend="gluon", ignore_warnings=[helion.exc.FastMathUnused]
)
def running_max_dots(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """Per task the scores of a query block (loaded once) against each step's
    key tile, exponentiated against their running row max, times the step's
    value tile onto a carried product the max's change rescales: a held
    operand, a fresh result each step and a carried accumulator."""
    b, m, _ = q.size()
    t = k.size(1)
    e = v.size(2)
    out = torch.empty([b, m, e], dtype=torch.float32, device=q.device)
    for tile_b in hl.tile(b, block_size=1):
        qb = q[tile_b.begin, :, :]
        run_max = hl.full([m], -1e30, dtype=torch.float32)
        acc = hl.zeros([m, e], dtype=torch.float32)
        for tile_t in hl.tile(t):
            s = hl.dot(qb, k[tile_b.begin, tile_t, :].T, out_dtype=torch.float32)
            new_max = torch.maximum(run_max, torch.amax(s, dim=1))
            p = torch.exp2(s - new_max[:, None])
            rescale = torch.exp2(run_max - new_max)[:, None]
            acc = hl.dot(p.to(q.dtype), v[tile_b.begin, tile_t, :], acc=acc * rescale)
            run_max = new_max
        out[tile_b.begin, :, :] = acc
    return out


@helion.kernel(
    static_shapes=True, backend="gluon", ignore_warnings=[helion.exc.FastMathUnused]
)
def scaled_keys_running_max(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
) -> torch.Tensor:
    """``running_max_dots`` over keys a first root scales: the scores' key tile
    (written in the kernel) and the product's value tile stream in different
    producer groups, each skipping the other's steps."""
    b, m, _ = q.size()
    t = k.size(1)
    e = v.size(2)
    keys = torch.empty_like(k)
    out = torch.empty([b, m, e], dtype=torch.float32, device=q.device)
    for tile_c, tile_u in hl.tile([b, t], block_size=[1, None]):
        keys[tile_c, tile_u, :] = k[tile_c, tile_u, :] * 2
    for tile_b in hl.tile(b, block_size=1):
        qb = q[tile_b.begin, :, :]
        run_max = hl.full([m], -1e30, dtype=torch.float32)
        acc = hl.zeros([m, e], dtype=torch.float32)
        for tile_t in hl.tile(t):
            s = hl.dot(qb, keys[tile_b.begin, tile_t, :].T, out_dtype=torch.float32)
            new_max = torch.maximum(run_max, torch.amax(s, dim=1))
            p = torch.exp2(s - new_max[:, None])
            rescale = torch.exp2(run_max - new_max)[:, None]
            acc = hl.dot(p.to(q.dtype), v[tile_b.begin, tile_t, :], acc=acc * rescale)
            run_max = new_max
        out[tile_b.begin, :, :] = acc
    return out


@helion.kernel(static_shapes=True, backend="gluon")
def gated_state(
    x: torch.Tensor, u: torch.Tensor, w: torch.Tensor, v: torch.Tensor, g: torch.Tensor
) -> torch.Tensor:
    """Per task a gated linear recurrence ``S = g[t] * S + x[:, t] @ (v[t] *
    sigmoid(u[t] @ w))`` over the steps ``t``: a gate fresh at each step from a
    dot of the step's inputs and a weight loaded once (a held operand), and a
    carried state onto which a dot of the gated values adds."""
    b, m, t = x.size()
    e = v.size(2)
    out = torch.empty([b, m, e], dtype=torch.float32, device=x.device)
    for tile_b in hl.tile(b, block_size=1):
        wb = w[:, :]
        state = hl.zeros([m, e], dtype=torch.float32)
        for tile_t in hl.tile(t):
            gate = hl.dot(u[tile_b.begin, tile_t, :], wb, out_dtype=torch.float32)
            gated = (v[tile_b.begin, tile_t, :] * torch.sigmoid(gate)).to(v.dtype)
            decay = g[tile_b.begin, tile_t.begin]
            state = hl.dot(x[tile_b.begin, :, tile_t], gated, acc=state * decay)
        out[tile_b.begin, :, :] = state
    return out


@helion.kernel(static_shapes=True, backend="gluon")
def gated_pair_state(
    x: torch.Tensor, u: torch.Tensor, w: torch.Tensor, v: torch.Tensor, g: torch.Tensor
) -> torch.Tensor:
    """``gated_state`` of two gates a step (dots of the step's two input
    halves and two held weights, one accumulator ring for both), the gated
    values loaded ahead of them."""
    b, m, t = x.size()
    e = v.size(2)
    out = torch.empty([b, m, e], dtype=torch.float32, device=x.device)
    for tile_b in hl.tile(b, block_size=1):
        wa = w[0, :, :]
        wb = w[1, :, :]
        state = hl.zeros([m, e], dtype=torch.float32)
        for tile_t in hl.tile(t):
            values = v[tile_b.begin, tile_t, :]
            gate = hl.dot(u[tile_b.begin, 0, tile_t, :], wa, out_dtype=torch.float32)
            gate = gate + hl.dot(
                u[tile_b.begin, 1, tile_t, :], wb, out_dtype=torch.float32
            )
            gated = (values * torch.sigmoid(gate)).to(v.dtype)
            decay = g[tile_b.begin, tile_t.begin]
            state = hl.dot(x[tile_b.begin, :, tile_t], gated, acc=state * decay)
        out[tile_b.begin, :, :] = state
    return out


@helion.kernel(static_shapes=True, backend="gluon")
def gated_state_total(
    x: torch.Tensor,
    u: torch.Tensor,
    w: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    y: torch.Tensor,
    z: torch.Tensor,
) -> torch.Tensor:
    """``gated_state`` plus a sum of dots of an operand the body computes
    (``relu(y[:, t]) @ z[t]``), whose slots the body fills in its own order."""
    b, m, t = x.size()
    e = v.size(2)
    out = torch.empty([b, m, e], dtype=torch.float32, device=x.device)
    for tile_b in hl.tile(b, block_size=1):
        wb = w[:, :]
        state = hl.zeros([m, e], dtype=torch.float32)
        total = hl.zeros([m, e], dtype=torch.float32)
        for tile_t in hl.tile(t):
            gate = hl.dot(u[tile_b.begin, tile_t, :], wb, out_dtype=torch.float32)
            gated = (v[tile_b.begin, tile_t, :] * torch.sigmoid(gate)).to(v.dtype)
            decay = g[tile_b.begin, tile_t.begin]
            state = hl.dot(x[tile_b.begin, :, tile_t], gated, acc=state * decay)
            relu = torch.relu(y[tile_b.begin, :, tile_t].float()).to(y.dtype)
            total = hl.dot(relu, z[tile_b.begin, tile_t, :], acc=total)
        out[tile_b.begin, :, :] = state + total
    return out
