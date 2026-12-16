"""better-benchmark repro sum_69989b880f6c (torchbench demucs, training and inference).

Demucs' waveform augmentation of the four separated sources (``[batch,
1 + sources, channels, samples]`` fp32, the mixture at index 0 dropped): a
random sign per (batch, source) pair, a random swap of the two channels, a
random shift of up to 44100 samples that crops every pair to ``frames``
samples, and a remix that permutes the batch separately for every source. The
remixed sources and their sum over the sources (the new mixture) are returned.
All random numbers come from four int64 seeds that the graph draws itself
(``inductor_seeds(4)``). Inductor's wrapper fills them on the host with
``aten.randint.low_out(-2**63, 2**63 - 1, [4])``, a draw from PyTorch's global
CUDA generator, which no kernel can express; ``forward()`` makes the same call
at the same place, before the first kernel. Inductor emits four kernels:

- ``triton_per_fused_inductor_lookup_seed_inductor_random_sort_0``: a
  persistent reduction over the batch per source. It draws ``tl.rand(seeds[3],
  batch_pos * sources + source)`` (the ``[1, batch, sources, 1, 1]`` random
  tensor's row-major index), sorts the batch's samples of each source and
  stores the sort's indices as int16 ``[batch, sources]``: the remix's
  permutation.
- ``triton_poi_fused_add_cat_convert_element_type_expand_gather_inductor_lookup_seed_inductor_randint_iota_mul_slice_sub_1``:
  a pointwise kernel over the ``[batch, sources, 2, frames]`` output. Per
  (batch, source) pair, at the pair's row-major index, it draws three
  ``randint64``: the sign from ``seeds[0]`` and the channel swap from
  ``seeds[1]`` (both in ``[0, 2)``) and the shift from ``seeds[2]`` (in ``[0,
  44100)``). Output channel 0 loads input channel ``swap`` and output channel 1
  input channel ``1 - swap`` (the graph's two gathers and their ``cat``), both
  at sample ``frame + shift``, times ``sign * 2 - 1``. Inductor emits one
  masked load per piece of the ``cat``; their masks are complementary, so
  every element is read once, and the port loads once at the selected channel.
- ``triton_poi_fused_expand_gather_sort_view_2``: the remix, a gather along the
  batch: ``out[b, s] = shifted[order[b, s], s]`` for every channel and frame
  (one int16 index load and one fp32 load per element).
- ``triton_poi_fused_expand_gather_sort_sum_view_3``: the sum of the remixed
  sources, ``[batch, channels, frames]`` (four loads and three adds per
  element; the port sums the full slice of the sources).

Random numbers. ``hl.rand`` and ``hl.randint`` evaluate Philox4x32-10 at the
row-major index of their shape, like Inductor, and ``cute_rng_stream="word0"``
keeps Inductor's stream on both backends (see PORTING.md). Inductor's
``randint64`` reduces the 64-bit number ``word0 | word1 << 32`` modulo the
range. For the range 2 that is word 0's lowest bit, which is also what
``hl.randint(low=0, high=2)`` returns (``abs(int32(word0)) % 2``), so the sign
and the swap are drawn with ``hl.randint``. For the range 44100 the two differ
(``hl.randint`` reduces ``abs(int32(word0))`` and never reads word 1), and
Helion has no primitive that returns Philox's raw words, so the shift kernel
spells out Triton's ``tl.randint4x`` for the counter ``(pair, 0, 0, 0)`` in
int64 arithmetic that never overflows (32x16-bit partial products) and reduces
``word1 * 2**32 + word0`` modulo the range term by term. Inductor's kernel
evaluates its three draws for every output element (from the element's flat
index divided down to its pair's); the port draws at the random tensors' own
``[batch, sources]`` shape, so a block evaluates them once per pair it holds.
Both outputs depend on the random numbers, so the checks compare them with
Inductor's compiled outputs: the remixed sources are bit-identical, and their
sum differs by the order of its adds.

Ties. ``aten.sort`` leaves the order of equal samples open. Inductor's kernel
sorts with an unstable bitonic network (``sort_with_index(stable=False)``) and
the port's sort is stable, so the two can order two equal samples of a source
differently. ``tl.rand`` draws such a pair for about one seed in 1.5 million
(21 of 32 million seeds scanned), and for a third of those (7 of 21) the remix
then permutes the batch differently from Inductor's; every other seed gives
Inductor's permutation.

The CuTe backend compiles ``random_batch_order`` with its sort of computed
rows: ``hl.rand``'s samples are staged in shared memory and ordered by integer
ranks, a stable sort. The kernel keeps its natural form, and all four kernels
pass the CuTe checks.

The kernels tile the dims that Inductor's flat index runs across: the shift
kernel ``[batch, sources, 2, frames]``, the remix ``[batch * sources, channels
* frames]`` (a gather of rows) and the sum ``[batch, channels * frames]``.
"""

from __future__ import annotations

import torch

import helion
import helion.language as hl

# The graph's literals: inductor_seeds(4) and the seeds its four draws look up.
NUM_SEEDS = 4
SIGN_SEED = 0
SWAP_SEED = 1
SHIFT_SEED = 2
ORDER_SEED = 3
# inductor_randint(0, 44100, ...): the largest shift plus one.
SHIFT_RANGE = 44100


@helion.kernel(static_shapes=True, cute_rng_stream="word0")
def random_batch_order(
    seeds: torch.Tensor,
    seed_index: hl.constexpr,
    batch: hl.constexpr,
    sources: hl.constexpr,
) -> torch.Tensor:
    # seeds: Inductor's int64 seed table. Returns the int16 [batch, sources]
    # indices that sort each source's samples along the batch.
    order = torch.empty([batch, sources], dtype=torch.int16, device=seeds.device)
    for tile_s in hl.tile(sources):
        # inductor_random([1, batch, sources, 1, 1]): the sample of (b, s) is
        # at the flat index b * sources + s.
        sample = hl.rand([batch, tile_s], seed=seeds[seed_index])
        _, index = torch.sort(sample.permute(1, 0), dim=-1)
        order[:, tile_s] = index.permute(1, 0).to(order.dtype)
    return order


@helion.kernel(static_shapes=True, cute_rng_stream="word0")
def sign_swap_shift(
    x: torch.Tensor,
    seeds: torch.Tensor,
    frames: hl.constexpr,
    sign_seed: hl.constexpr,
    swap_seed: hl.constexpr,
    shift_seed: hl.constexpr,
    shift_range: hl.constexpr,
) -> torch.Tensor:
    # x: [batch, sources, 2, samples] fp32, the sources of the input (a view
    # that skips the mixture); seeds: Inductor's int64 seed table. Returns
    # [batch, sources, 2, frames] fp32.
    batch, sources, channels, samples = x.shape
    out = torch.empty([batch, sources, 2, frames], dtype=x.dtype, device=x.device)
    for tile_b, tile_s, tile_c, tile_t in hl.tile([batch, sources, 2, frames]):
        # One draw per (batch, source) pair, at the pair's row-major index
        # (inductor_randint(0, 2, [batch, sources, 1, 1], seed)).
        sign = hl.randint([tile_b, tile_s], low=0, high=2, seed=seeds[sign_seed])
        swap = hl.randint([tile_b, tile_s], low=0, high=2, seed=seeds[swap_seed])
        # inductor_randint(0, shift_range, [batch, sources, 1, 1], seed) as
        # Inductor's randint64 draws it: tl.randint4x (Philox4x32-10 with the
        # key seed and the counter (pair, 0, 0, 0)), then
        # (word0 | word1 << 32) % shift_range. Every value is a uint32 held
        # in int64, and no product or sum exceeds 2**49.
        seed = seeds[shift_seed]
        c0 = (tile_b.index[:, None] * sources + tile_s.index[None, :]).to(torch.int64)
        c1 = hl.zeros([tile_b, tile_s], dtype=torch.int64)
        c2 = hl.zeros([tile_b, tile_s], dtype=torch.int64)
        c3 = hl.zeros([tile_b, tile_s], dtype=torch.int64)
        k0 = seed & 0xFFFFFFFF
        k1 = (seed >> 32) & 0xFFFFFFFF
        for _ in hl.static_range(10):
            # The 64-bit products 0xCD9E8D57 * c2 and 0xD2511F53 * c0 as
            # their 32x16-bit halves; the high and low words follow.
            b_lo = 0xCD9E8D57 * (c2 & 0xFFFF)
            b_hi = 0xCD9E8D57 * (c2 >> 16)
            a_lo = 0xD2511F53 * (c0 & 0xFFFF)
            a_hi = 0xD2511F53 * (c0 >> 16)
            c0 = (((b_hi + (b_lo >> 16)) >> 16) ^ c1 ^ k0) & 0xFFFFFFFF
            c2 = (((a_hi + (a_lo >> 16)) >> 16) ^ c3 ^ k1) & 0xFFFFFFFF
            c1 = (b_lo + ((b_hi & 0xFFFF) << 16)) & 0xFFFFFFFF
            c3 = (a_lo + ((a_hi & 0xFFFF) << 16)) & 0xFFFFFFFF
            k0 = (k0 + 0x9E3779B9) & 0xFFFFFFFF
            k1 = (k1 + 0xBB67AE85) & 0xFFFFFFFF
        shift = (
            (c1 % shift_range) * (2**32 % shift_range) + c0 % shift_range
        ) % shift_range
        # mul(convert_element_type(randint, fp32), 2) - 1: -1.0 or 1.0.
        scale = sign.to(torch.float32) * 2 - 1
        # cat([gather(x, 2, swap), gather(x, 2, 1 - swap)], 2): output channel
        # 0 reads input channel swap, output channel 1 the other one.
        first = (tile_c.index < 1)[None, None, :, None]
        channel = torch.where(first, swap[:, :, None, None], 1 - swap[:, :, None, None])
        # gather(..., 3, iota(frames) + shift): the frame's sample.
        sample = tile_t.index[None, None, None, :] + shift[:, :, None, None]
        value = hl.load(
            x,
            [
                tile_b.index[:, None, None, None],
                tile_s.index[None, :, None, None],
                channel,
                sample,
            ],
        )
        out[tile_b, tile_s, tile_c, tile_t] = value * scale[:, :, None, None]
    return out


@helion.kernel(static_shapes=True)
def remix_batch(
    order: torch.Tensor, x: torch.Tensor, sources: hl.constexpr
) -> torch.Tensor:
    # order: [batch * sources] int16, the flat view of the permutation; x:
    # [batch * sources, channels * frames] fp32. gather(x, batch dim, order):
    # row b * sources + s reads row order[b, s] * sources + s.
    pairs, n = x.shape
    out = torch.empty([pairs, n], dtype=x.dtype, device=x.device)
    for tile_p, tile_n in hl.tile([pairs, n]):
        picked = order[tile_p].to(torch.int64)
        row = picked * sources + tile_p.index % sources
        out[tile_p, tile_n] = x[row, tile_n]
    return out


@helion.kernel(static_shapes=True)
def sum_sources(x: torch.Tensor) -> torch.Tensor:
    # x: [batch, sources, channels * frames] fp32; returns its sum over the
    # sources, [batch, channels * frames].
    batch, sources, n = x.shape
    out = torch.empty([batch, n], dtype=x.dtype, device=x.device)
    for tile_b, tile_n in hl.tile([batch, n]):
        out[tile_b, tile_n] = torch.sum(x[tile_b, :, tile_n], dim=1)
    return out


def forward(inputs: list) -> tuple[torch.Tensor, ...]:
    (x,) = inputs[:1]
    batch, sources, channels, frames = inputs[9]  # _shape_param_8, the output
    # inductor_seeds(4), as Inductor's wrapper fills it:
    # aten.randint.low_out(-2**63, 2**63 - 1, [4], out=buf0).
    seeds = torch.empty([NUM_SEEDS], dtype=torch.int64, device=x.device)
    torch.randint(-(2**63), 2**63 - 1, [NUM_SEEDS], out=seeds)
    order = random_batch_order(seeds, ORDER_SEED, batch, sources)
    # slice(x, 1, 1, end): the sources without the mixture.
    shifted = sign_swap_shift(
        x[:, 1:], seeds, frames, SIGN_SEED, SWAP_SEED, SHIFT_SEED, SHIFT_RANGE
    )
    remixed = remix_batch(
        order.view(batch * sources),
        shifted.view(batch * sources, channels * frames),
        sources,
    )
    total = sum_sources(remixed.view(batch, sources, channels * frames))
    return (
        remixed.view(batch, sources, channels, frames),
        total.view(batch, channels, frames),
    )
