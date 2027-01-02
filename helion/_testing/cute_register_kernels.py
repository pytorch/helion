"""Small recurrences and reductions for the register layout of computed fragments."""

from __future__ import annotations

import itertools
from typing import Annotated

import torch

import helion
import helion.language as hl

LANES = "cute_fragment_register_lanes"
SUMS = "cute_fragment_register_warp_sums"
THREADS = "cute_fragment_threads"

_CPU = torch.device("cpu")


@helion.kernel(static_shapes=True)
def delta_rule(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, initial: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """q, k [steps, keys]; v [steps, values]; initial [keys, values]."""
    out = torch.empty_like(v)
    final = torch.empty_like(initial)
    for value in hl.tile(v.size(-1)):
        state = initial[:, value]
        for t in hl.grid(v.size(0)):
            guess = (state * k[t, :].float()[:, None]).sum(0)
            error = v[t, value].float() - guess
            state = state + k[t, :].float()[:, None] * error[None, :]
            out[t, value] = (state * q[t, :].float()[:, None]).sum(0).to(out.dtype)
        final[:, value] = state
    return out, final


def delta_rule_reference(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, initial: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    q, k, v, state = (x.double() for x in (q, k, v, initial))
    out = []
    for t in range(v.size(0)):
        state = state + k[t, :, None] * (v[t] - k[t] @ state)[None, :]
        out.append(q[t] @ state)
    return torch.stack(out), state


def delta_rule_inputs(device: torch.device = _CPU) -> tuple[torch.Tensor, ...]:
    """Forty value columns: the last tile of 16 is half full."""
    q, k = (torch.randn(6, 32, device=device) / 6 for _ in range(2))
    v, initial = (torch.randn(rows, 40, device=device) for rows in (6, 32))
    return q.bfloat16(), k.bfloat16(), v.bfloat16(), initial


@helion.kernel(static_shapes=True)
def solver(a: torch.Tensor, b: torch.Tensor, steps: int) -> torch.Tensor:
    """``steps`` conjugate-gradient steps for a [batch, n, n] and b [batch, n]."""
    out = torch.empty_like(b)
    for i in hl.grid(b.size(0)):
        matrix = a[i, :, :]
        x = hl.zeros([b.size(1)], dtype=torch.float32)
        r = b[i, :]
        p = r
        old = (r * r).sum()
        for _ in range(steps):
            image = (matrix * p[:, None]).sum(0)
            alpha = old / ((p * image).sum() + 1e-12)
            x = x + alpha * p
            r = r - alpha * image
            new = (r * r).sum()
            p = r + new / (old + 1e-12) * p
            old = new
        out[i, :] = x
    return out


def solver_inputs(
    size: int = 32, device: torch.device = _CPU
) -> tuple[torch.Tensor, ...]:
    root = torch.randn(3, size, size, device=device) / size**0.5
    eye = torch.eye(size, device=device)
    return root.transpose(1, 2) @ root + eye, torch.randn(3, size, device=device)


def solver_reference(a: torch.Tensor, b: torch.Tensor, steps: int) -> torch.Tensor:
    a, r = a.double(), b.double()
    x, p, old = torch.zeros_like(r), r, (r * r).sum(-1, keepdim=True)
    for _ in range(steps):
        image = (a * p[:, :, None]).sum(1)
        alpha = old / ((p * image).sum(-1, keepdim=True) + 1e-12)
        x, r = x + alpha * p, r - alpha * image
        new = (r * r).sum(-1, keepdim=True)
        p, old = r + new / (old + 1e-12) * p, new
    return x


@helion.kernel(static_shapes=True)
def slot_memory(
    q: torch.Tensor, keys: torch.Tensor, values: torch.Tensor, gate: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """q [batch, k]; keys [batch, k, slots]; values [batch, slots, v]; gate [batch, slots]."""
    batch, count = q.shape
    out = torch.empty([batch, values.size(-1)], dtype=q.dtype, device=q.device)
    kept = torch.empty_like(keys)
    for b in hl.grid(batch):
        decay = torch.exp(gate[b, :])
        score = hl.zeros([gate.size(-1)], dtype=torch.float32)
        for key in hl.tile(count):
            state = keys[b, key, :] * decay[None, :]
            kept[b, key, :] = state
            score += (state * q[b, key][:, None]).sum(0)
        weight = torch.softmax(score, -1)
        for value in hl.tile(values.size(-1)):
            state = values[b, :, value] * decay[:, None]
            out[b, value] = (state * weight[:, None]).sum(0)
    return out, kept


def slot_memory_inputs(device: torch.device = _CPU) -> tuple[torch.Tensor, ...]:
    return (
        torch.randn(3, 24, device=device),
        torch.randn(3, 24, 32, device=device),
        torch.randn(3, 32, 40, device=device),
        -torch.rand(3, 32, device=device),
    )


def slot_memory_reference(
    q: torch.Tensor, keys: torch.Tensor, values: torch.Tensor, gate: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    q, keys, values, decay = q.double(), keys.double(), values.double(), gate.exp()
    kept = keys * decay[:, None, :].double()
    weight = torch.softmax((kept * q[:, :, None]).sum(1), -1)
    return (values * (decay * weight)[:, :, None]).sum(1), kept


@helion.kernel(static_shapes=True)
def extrema(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """x [batch, rows, cols]: two steps that add each column's maximum to it, then
    the column maxima, the row minima of x and the sum of each matrix."""
    batch, rows, cols = x.shape
    high = torch.empty([batch, cols], dtype=x.dtype, device=x.device)
    low = torch.empty([batch, rows], dtype=x.dtype, device=x.device)
    total = torch.empty([batch], dtype=x.dtype, device=x.device)
    for b in hl.grid(batch):
        tile = x[b, :, :]
        low[b, :] = torch.amin(tile, 1)
        for _ in range(2):
            tile = tile + torch.amax(tile, 0)[None, :]
        high[b, :] = torch.amax(tile, 0)
        total[b] = tile.sum(1).sum(0).to(x.dtype)
    return high, low, total


def extrema_reference(
    x: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    y = x.double() if x.is_floating_point() else x
    low = y.amin(2)
    for _ in range(2):
        y = y + y.amax(1, keepdim=True)
    return y.amax(1), low, y.sum((1, 2))


@helion.kernel(static_shapes=True)
def fibonacci_rows(x: torch.Tensor, steps: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Carries that trade places: (a, b) becomes (b, a + b / sum(b))."""
    last = torch.empty_like(x)
    norm = torch.empty([x.size(0)], dtype=x.dtype, device=x.device)
    for i in hl.grid(x.size(0)):
        a = x[i, :]
        b = a + 1.0
        total = b.sum()
        for _ in range(steps):
            a, b = b, a + b / total
            total = b.sum()
        last[i, :] = a
        norm[i] = total
    return last, norm


@helion.kernel(static_shapes=True)
def symmetric_power(x: torch.Tensor) -> torch.Tensor:
    """The row sums of m + m.T after m has been scaled by its own row sums."""
    out = torch.empty([x.size(0), x.size(1)], dtype=x.dtype, device=x.device)
    for i in hl.grid(x.size(0)):
        m = x[i, :, :]
        for _ in range(2):
            m = m / (1.0 + m.sum(1).abs())[:, None]
        out[i, :] = (m + m.permute(1, 0)).sum(1)
    return out


@helion.kernel(static_shapes=True)
def even_columns(x: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """The scaled column sums of x [rows, cols], whose odd columns load as zero."""
    out = torch.empty([scale.size(0), x.size(1)], dtype=x.dtype, device=x.device)
    for col in hl.tile(x.size(1)):
        rows = hl.load(x, [slice(None), col], extra_mask=(col.index % 2 == 0)[None, :])
        for t in hl.grid(scale.size(0)):
            rows = rows * scale[t]
            out[t, col] = rows.sum(0)
    return out


@helion.kernel(static_shapes=True)
def stacked_sums(x: torch.Tensor, w: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """x [batch, rows, cols], w [steps, rows], out [batch, steps, cols]: the column
    sums of every step."""
    for b in hl.grid(x.size(0)):
        state = x[b, :, :]
        for t in hl.grid(w.size(0)):
            state = state * 0.5 + w[t, :][:, None]
            out[b, t, :] = state.sum(0)
    return out


@helion.kernel(static_shapes=True)
def sliding_sums(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """x [batch, rows, cols], w [steps, rows]: every step stores its column sums one
    element further, over those of the last step."""
    out = torch.zeros(
        [x.size(0), x.size(2) + w.size(0)], dtype=x.dtype, device=x.device
    )
    for b in hl.grid(x.size(0)):
        state = x[b, :, :]
        for t in hl.grid(w.size(0)):
            state = state * 0.5 + w[t, :][:, None]
            out[b, t + hl.arange(x.size(2))] = state.sum(0)
    return out


@helion.kernel(static_shapes=True)
def shrinking_sweeps(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """x [batch, rows, cols], w [steps, rows]: step ``t`` stores the columns from
    ``t`` on, so a column takes another place in its tile on every step."""
    out = torch.empty([x.size(0), x.size(2)], dtype=x.dtype, device=x.device)
    for b in hl.grid(x.size(0)):
        scale = x[b, :, :].sum(1)
        for step in hl.tile(w.size(0), block_size=1):
            for col in hl.tile(step.begin, x.size(2)):
                out[b, col] = (x[b, :, col] * (scale * w[step.id, :])[:, None]).sum(0)
    return out


@helion.kernel(static_shapes=True)
def whole_sweeps(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """``shrinking_sweeps`` over every column: only the last step's sums remain."""
    out = torch.empty([x.size(0), x.size(2)], dtype=x.dtype, device=x.device)
    for b in hl.grid(x.size(0)):
        scale = x[b, :, :].sum(1)
        for t in hl.grid(w.size(0)):
            for col in hl.tile(x.size(2)):
                out[b, col] = (x[b, :, col] * (scale * w[t, :])[:, None]).sum(0)
    return out


@helion.kernel(static_shapes=True)
def sweeps_by_stage(
    x: torch.Tensor, w: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """``whole_sweeps``, and in a second launch the total of every batch."""
    out = torch.empty([x.size(0), x.size(2)], dtype=x.dtype, device=x.device)
    total = torch.empty([x.size(0)], dtype=x.dtype, device=x.device)
    for b in hl.grid(x.size(0)):
        scale = x[b, :, :].sum(1)
        for t in hl.grid(w.size(0)):
            for col in hl.tile(x.size(2)):
                out[b, col] = (x[b, :, col] * (scale * w[t, :])[:, None]).sum(0)
    hl.barrier()
    for tile in hl.tile(x.size(0)):
        total[tile] = out[tile, :].sum(1)
    return out, total


@helion.kernel(static_shapes=True)
def balanced_rows(x: torch.Tensor) -> torch.Tensor:
    """x [batch, rows, cols]: the row sums of the matrices whose columns sum to one."""
    out = torch.empty([x.size(0), x.size(1)], dtype=x.dtype, device=x.device)
    for b in hl.tile(x.size(0)):
        tile = x[b, :, :]
        out[b, :] = (tile / tile.sum(1)[:, None, :]).sum(2)
    return out


@helion.kernel(static_shapes=True)
def doubling_rows(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """x [batch, rows, cols], w [batch, cols]: the centered rows of ``x * scale``, with a
    ``scale`` that starts as ``w`` and doubles from one tile of rows to the next."""
    out = torch.empty_like(x)
    for b in hl.tile(x.size(0)):
        scale = w[b, :]
        for rows in hl.tile(x.size(1)):
            tile = x[b, rows, :] * scale[:, None, :]
            out[b, rows, :] = tile - tile.sum(-1, keepdim=True)
            scale = scale * 2.0
    return out


@helion.kernel(static_shapes=True)
def best_experts(
    logits: torch.Tensor,
    bias: torch.Tensor,
    number: torch.Tensor,
    count: Annotated[int, hl.constexpr],
) -> tuple[torch.Tensor, torch.Tensor]:
    """logits [tokens, experts]: the ``count`` experts with the largest logit + bias,
    one after the other, and their shares of the sum of exp(logits) over them."""
    tokens, _ = logits.shape
    ids = torch.empty([tokens, count], dtype=torch.int32, device=logits.device)
    shares = torch.empty([tokens, count], dtype=torch.float32, device=logits.device)
    for t in hl.tile(tokens):
        score = torch.exp(logits[t, :])
        key = logits[t, :] + bias[:][None, :]
        place = hl.arange(8)
        picked = hl.zeros([t, 8], dtype=torch.float32)
        total = hl.zeros([t], dtype=torch.float32)
        for k in hl.static_range(count):
            best = torch.argmax(key, dim=-1).to(torch.int32)
            ids[t, k] = best
            chosen = number[:][None, :] == best[:, None]
            mine = torch.where(chosen, score, 0.0).sum(-1)
            key = torch.where(chosen, float("-inf"), key)
            total = total + mine
            picked = torch.where(place[None, :] == k, mine[:, None], picked)
        hl.store(
            shares,
            [t, place],
            picked / total[:, None],
            extra_mask=(place < count)[None, :],
        )
    return ids, shares


def best_experts_inputs(
    tokens: int = 5, experts: int = 96, device: torch.device = _CPU
) -> tuple[torch.Tensor, ...]:
    """Coarse logits: many of them are equal."""
    return (
        torch.randint(-6, 7, (tokens, experts), device=device) * 0.5,
        torch.randint(-1, 2, (experts,), device=device) * 0.5,
        torch.arange(experts, dtype=torch.int32, device=device),
    )


def best_experts_reference(
    logits: torch.Tensor, bias: torch.Tensor, number: torch.Tensor, count: int
) -> tuple[torch.Tensor, torch.Tensor]:
    order = torch.sort(logits + bias, dim=-1, descending=True, stable=True).indices
    ids = order[:, :count]
    score = logits.exp().gather(1, ids)
    return ids.to(torch.int32), score / score.sum(-1, keepdim=True)


@helion.kernel(static_shapes=True)
def best_paths(
    emission: torch.Tensor, transition: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """The steps of a Viterbi decoder: emission [batch, steps, states], transition
    [states, states]: the best predecessor of every state at every step, and the scores
    of the last one."""
    batch, steps, states = emission.shape
    back = torch.empty_like(emission, dtype=torch.int32)
    last = torch.empty([batch, states], dtype=torch.float32, device=emission.device)
    for b in hl.grid(batch):
        weight = transition[:, :]
        score = emission[b, 0, :]
        for t in hl.grid(steps):
            path = score[:, None] + weight
            back[b, t, :] = torch.argmax(path, dim=0).to(torch.int32)
            score = torch.amax(path, dim=0) + emission[b, t, :]
        last[b, :] = score
    return back, last


def best_paths_inputs(
    batch: int = 3, steps: int = 5, states: int = 32, device: torch.device = _CPU
) -> tuple[torch.Tensor, ...]:
    """Coarse scores: many paths are equally good."""
    return (
        torch.randint(-3, 4, (batch, steps, states), device=device) * 0.5,
        torch.randint(-3, 4, (states, states), device=device) * 0.5,
    )


def best_paths_reference(
    emission: torch.Tensor, transition: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    score, back = emission[:, 0], []
    for t in range(emission.size(1)):
        path = score[:, :, None] + transition
        back.append(path.argmax(1))
        score = path.amax(1) + emission[:, t]
    return torch.stack(back, 1).to(torch.int32), score


@helion.kernel(static_shapes=True)
def extreme_places(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """x [batch, rows, cols]: the row of each column's maximum after two steps that take
    each column's mean off, and the column of each row's minimum."""
    batch, rows, cols = x.shape
    high = torch.empty([batch, cols], dtype=torch.int64, device=x.device)
    low = torch.empty([batch, rows], dtype=torch.int32, device=x.device)
    for b in hl.grid(batch):
        tile = x[b, :, :]
        low[b, :] = torch.argmin(tile, 1).to(torch.int32)
        for _ in range(2):
            tile = tile - torch.amin(tile, 0)[None, :]
        high[b, :] = torch.argmax(tile, 0)
    return high, low


def extreme_places_reference(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    y = x
    for _ in range(2):
        y = y - y.amin(1, keepdim=True)
    return y.argmax(1), x.argmin(2).to(torch.int32)


@helion.kernel(static_shapes=True)
def draft_attention(
    parts: torch.Tensor,
    weights: torch.Tensor,
    query: torch.Tensor,
    keys: torch.Tensor,
    values: torch.Tensor,
    starts: torch.Tensor,
) -> torch.Tensor:
    """The attention of a draft block: parts [batch, heads, splits, rows, v] merged by
    their log weights [batch, heads, splits, rows], and that over the block's own keys.
    Batch b has the tokens from starts[b] to starts[b + 1] of query [tokens, heads, k],
    keys [tokens, k] and values [tokens, v]."""
    batch, heads, splits, window, width = parts.shape
    out = torch.zeros([query.size(0), heads, width], device=parts.device)
    for b_tile, h_tile, r in hl.tile([batch, heads, window], block_size=[1, 1, None]):
        b, h = b_tile.begin, h_tile.begin
        start = starts[b]
        count = starts[b + 1] - start
        mine = r.index < count
        n = hl.arange(window)
        top = hl.full([r], float("-inf"), dtype=torch.float32)
        merged = hl.zeros([r, width], dtype=torch.float32)
        for s in range(splits):
            part = weights[b, h, s, r]
            new = torch.maximum(top, part)
            old, share = torch.exp(top - new), torch.exp(part - new)
            merged = merged * old[:, None] + parts[b, h, s, r, :] * share[:, None]
            top = new
        q = hl.load(query, [start + r.index, h, slice(None)], extra_mask=mine[:, None])
        k = hl.load(keys, [start + n, slice(None)], extra_mask=(n < count)[:, None])
        v = hl.load(values, [start + n, slice(None)], extra_mask=(n < count)[:, None])
        score = hl.dot(q, k.T, out_dtype=torch.float32)
        score = torch.where((n < count)[None, :], score, float("-inf"))
        own = hl.dot(torch.softmax(score, -1), v.to(torch.float32))
        hl.store(
            out,
            [start + r.index, h, slice(None)],
            merged + own,
            extra_mask=mine[:, None],
        )
    return out


def draft_attention_inputs(
    size: int = 288, width: int = 64, device: torch.device = _CPU
) -> tuple[torch.Tensor, ...]:
    """Three batches of 4, 2 and 3 rows."""
    return (
        torch.randn(3, 2, 8, 4, width, device=device),
        torch.randn(3, 2, 8, 4, device=device),
        torch.randn(9, 2, size, dtype=torch.bfloat16, device=device) / 8,
        torch.randn(9, size, dtype=torch.bfloat16, device=device) / 8,
        torch.randn(9, width, dtype=torch.bfloat16, device=device),
        torch.tensor([0, 4, 6, 9], dtype=torch.int32, device=device),
    )


def draft_attention_reference(
    parts: torch.Tensor,
    weights: torch.Tensor,
    query: torch.Tensor,
    keys: torch.Tensor,
    values: torch.Tensor,
    starts: torch.Tensor,
) -> torch.Tensor:
    out = torch.zeros(query.size(0), query.size(1), values.size(1)).double()
    parts, weights, query, keys, values = (
        x.double().cpu() for x in (parts, weights, query, keys, values)
    )
    share = torch.exp(weights - weights.amax(2, keepdim=True))
    merged = (parts * share[..., None]).sum(2)
    for b, (start, end) in enumerate(itertools.pairwise(starts)):
        rows = slice(int(start), int(end))
        score = torch.softmax(query[rows].transpose(0, 1) @ keys[rows].T, -1)
        out[rows] = (merged[b, :, : int(end - start)] + score @ values[rows]).transpose(
            0, 1
        )
    return out
