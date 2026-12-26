"""Small recurrences and reductions for the register layout of computed fragments."""

from __future__ import annotations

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
