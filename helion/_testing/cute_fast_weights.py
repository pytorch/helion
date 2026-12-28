"""Fast-weight recurrences for the CuTe tests: a linear map that each chunk of a
sequence reads and then steps, as in TTT and in linear associative memory."""

from __future__ import annotations

import torch

import helion
import helion.language as hl

CHUNK = 64


@helion.kernel(static_shapes=True)
def fast_weights(
    k: torch.Tensor,
    v: torch.Tensor,
    rate: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    chunk: int,
) -> tuple[torch.Tensor, ...]:
    """``k`` [B, T, H, K], ``v`` [B, T, H, V] and ``rate`` [B, T, H], fp32 ``weight``
    [B, H, K, V] and ``bias`` [B, H, V].  Returns the weight and the bias before
    every chunk in the dtype of ``k``, and both after the last one in fp32."""
    batch, steps, heads, keys = k.shape
    values = v.size(-1)
    chunk = hl.specialize(chunk)
    chunks = helion.cdiv(steps, chunk)
    weights = torch.empty(
        [batch, chunks, heads, keys, values], dtype=k.dtype, device=k.device
    )
    biases = torch.empty([batch, chunks, heads, values], dtype=k.dtype, device=k.device)
    last_weight, last_bias = torch.empty_like(weight), torch.empty_like(bias)
    for b, h in hl.grid([batch, heads]):
        w = weight[b, h, :, :]
        shift = bias[b, h, :]
        for rows in hl.tile(steps, block_size=chunk):
            weights[b, rows.id, h, :, :] = w.to(k.dtype)
            biases[b, rows.id, h, :] = shift.to(k.dtype)
            key = k[b, rows, h, :]
            guess = hl.dot(key, w.to(k.dtype), out_dtype=torch.float32)
            error = guess + shift[None, :] - v[b, rows, h, :].float()
            step = rate[b, rows.begin, h].float()
            w = w - step * hl.dot(key.T, error.to(k.dtype), out_dtype=torch.float32)
            shift = shift - step * error.sum(0)
        last_weight[b, h, :, :] = w
        last_bias[b, h, :] = shift
    return weights, biases, last_weight, last_bias


def fast_weights_operands(
    dtype: torch.dtype,
    keys: int,
    values: int,
    device: torch.device | str,
    steps: int,
) -> tuple[object, ...]:
    batch, heads = 2, 3
    generator = torch.Generator().manual_seed(0)

    def draw(*shape: int) -> torch.Tensor:
        return torch.randn(shape, generator=generator).to(device)

    k = torch.nn.functional.normalize(draw(batch, steps, heads, keys), dim=-1)
    # The bias steps by the sum over a chunk: above 2 / CHUNK the states diverge.
    rate = (1 + torch.rand(batch, steps, heads, generator=generator)) / CHUNK
    return (
        k.to(dtype),
        draw(batch, steps, heads, values).to(dtype),
        rate.to(device, dtype),
        draw(batch, heads, keys, values),
        draw(batch, heads, values),
        CHUNK,
    )


def fast_weights_reference(
    k: torch.Tensor,
    v: torch.Tensor,
    rate: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    chunk: int,
    *,
    rounds: bool = False,
) -> tuple[torch.Tensor, ...]:
    """``fast_weights`` in fp64; with ``rounds``, each chunk goes on from the bias as
    it is stored, in the dtype of ``k``."""
    dtype = k.dtype
    k, v, rate, w, shift = (x.double() for x in (k, v, rate, weight, bias))
    weights, biases = [], []
    for begin in range(0, k.size(1), chunk):
        weights.append(w)
        if rounds:
            shift = shift.to(dtype).double()
        biases.append(shift)
        key, value = (x[:, begin : begin + chunk].transpose(1, 2) for x in (k, v))
        error = key @ w + shift[:, :, None] - value
        step = rate[:, begin, :, None]
        w = w - step[..., None] * (key.mT @ error)
        shift = shift - step * error.sum(2)
    return (
        torch.stack(weights, 1).to(dtype),
        torch.stack(biases, 1).to(dtype),
        w.float(),
        shift.float(),
    )
