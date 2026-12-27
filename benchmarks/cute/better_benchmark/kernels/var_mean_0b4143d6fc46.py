"""better-benchmark repro var_mean_0b4143d6fc46 (hf/infer/openai/whisper-tiny).

The Whisper encoder's first step: the conv stem's output, a bf16
``[1, T, C]`` permuted view of a ``[1, C, T]`` buffer (strides
``(C*T, 1, T)``), plus the ``[T, C]`` position embeddings, returned in bf16 in
the stream's layout, followed by the first layer's LayerNorm over C (eps 1e-5,
bf16 affine) stored in bf16 as a contiguous ``[T, C]`` buffer that the graph
returns three times. The hidden dim is the outer dim of the sum's memory, so
Inductor does not fuse the LayerNorm into one row reduction; it emits four
kernels: the add over the ``[C, T]`` memory
(``triton_poi_fused_add_view_0``), a looped Welford reduction over three
blocks of 128 channels of the stored bf16 sum
(``triton_red_fused_clone_convert_element_type_var_mean_1``), a Welford
combine of the three partials per token
(``triton_per_fused_clone_convert_element_type_var_mean_2``) and a pointwise
kernel that reloads the stored sum and normalizes it
(``triton_poi_fused_add_clone_convert_element_type_mul_rsqrt_sub_var_mean_3``).

This port does not launch those four: it is one kernel in the structure of
the repro's oracle, by the user's decision of 2026-12-26 for this port
(PORTING.md, "Same kernels, same traffic"). The oracle computes the graph in
one row kernel in 4.5 us on a GB300. Four launches of a kernel that does no
work take 4.8 us there as a port's kernels are launched (4.3 to 5.1 us over
the timers and launch forms measured), so a port of the four kernels is at
0.94 of the oracle before it has read an element; with its work it stood at
0.55. The kernel walks the tokens. For a tile of them it

- adds the stream's and the position embeddings' rows in fp32 and stores
  the sum in bf16 in the stream's layout;
- takes the LayerNorm of the sum as it stored it, the bf16 values widened to
  fp32, which is what Inductor's statistics and normalizing kernels load
  (the fusion of the captured point: the sum passes through its bf16 store
  before the LayerNorm reads it);
- takes the row's statistics in two reductions in fp32, the structure of
  Inductor's persistent LayerNorm kernels and of the oracle: the mean, then
  m2, the sum of the squared deviations from it. No workspace is written.
  The mean differs from theirs in two things. It is the sum over the count
  correctly rounded, the quotient of a ``torch.mean``, where they divide
  with fp32 ``/`` (a multiply by the count's rounded reciprocal): a row is
  centred on such a mean (PORTING.md, "Counts and statistics"). And the
  sum and the count are both scaled by a power of two (2**-9 at 384
  channels: the sum of ``x * 2**-9`` over 0.75), which is why the quotient
  is stated with ``torch.addcdiv`` and not as a ``torch.mean``. The scaling
  is exact for every bf16 value and leaves the quotient what it is, and
  the scaled sum of a finite row cannot overflow, where the fp32 sum of
  384 values above 8.9e35 does: eager's ``var_mean`` and Inductor's
  recurrence keep such a row's mean finite, the oracle's sum does not;
- normalizes with the statements of Inductor's normalizing kernel, in fp32.
  Inductor's fp fusion contracts two products into their adds, and the port
  states both, so that both backends round as Inductor's kernel does (CuTe's
  compiler contracts them itself, the Triton backend rounds a product and
  an add twice). The variance's is ``fma(m2, 1 / C, 1e-5)``, stated with
  ``torch.add(..., alpha=)``: the division by the constant count multiplies
  by the count's rounded reciprocal, and that product is fused into the eps
  add. The affine's is ``fma((x - mean) * rstd, weight, bias)``, stated
  with ``torch.addcmul`` (written out, 12 of the 576000 bf16 elements
  differed on the Triton backend);
- stores the result in bf16 in the contiguous ``[T, C]`` buffer.

The fp32 sums of a row of one bf16 value are exact (the value's eight bits
and the count's), so such a row has its value as the mean, no variance, and
the bias as its output, as in eager, whatever the value. A row that holds an
infinity or a NaN is NaN throughout, as in eager and in Inductor's kernels.

Measured on a GB300 at the config a cold search picked, on the gate's
inputs. The gate's metric, the largest error against its reference, is
0.0625 for the LayerNorm output (one bf16 step at the largest outputs) and
0.015625 for the sum, as it is for the oracle and for every Inductor
compile. Against a float64 evaluation of the LayerNorm of the stored sum,
29 of the 576000 elements are not its bf16 rounding, where the oracle
leaves 27 and Inductor's compiles 23 to 28. With the stream replaced by rows
that are not centered (ReLU outputs, a coarse grid, an offset of 30 standard
deviations, small values) it is 16 to 189 elements, where Inductor's
default compile leaves 17 to 190 and the oracle 28 to 277.

The kernel works on the ``[C, T]`` memory of a batch of one, the captured
layout; ``forward()`` rejects anything else before its launch.
"""

from __future__ import annotations

import torch

import helion
import helion.language as hl


@helion.kernel(static_shapes=True)
def residual_add_layernorm(
    stream: torch.Tensor,
    positions: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    add_out: torch.Tensor,
) -> torch.Tensor:
    # stream: [T, C] bf16, the view of the stream's [C, T] memory with a
    # token per row (strides (1, T)); add_out: such a view of the sum's
    # [C, T] buffer; positions: [T, C] bf16; weight, bias: [C] bf16.
    tokens, channels = positions.shape
    norm_out = torch.empty(
        [tokens, channels], dtype=positions.dtype, device=positions.device
    )
    # The largest power of two that is at most 1 / channels.
    scale = 2.0 ** -(channels - 1).bit_length()
    for tile_t in hl.tile(tokens):
        summed = stream[tile_t, :].to(torch.float32) + positions[tile_t, :].to(
            torch.float32
        )
        stored = summed.to(add_out.dtype)
        add_out[tile_t, :] = stored
        # The LayerNorm reads the sum as it was stored, in bf16.
        x = stored.to(torch.float32)
        # The mean is the row's sum over its count, correctly rounded, as
        # torch.mean takes it (fp32 `/` multiplies by a rounded reciprocal):
        # a row of one value is centered exactly. torch.addcdiv rounds its
        # quotient that way. The sum and the count are scaled by a power of
        # two, which is exact for bf16 values and leaves the quotient as it
        # is: the sum of a finite row stays finite.
        scaled_sum = torch.sum(x * scale, dim=-1)
        mean = torch.addcdiv(
            hl.zeros([tile_t], dtype=torch.float32),
            scaled_sum,
            hl.full([tile_t], channels * scale, torch.float32),
        )
        centered = x - mean[:, None]
        m2 = torch.sum(centered * centered, dim=-1)
        # The variance is m2 over the count, and its eps add is rounded once,
        # as Inductor's normalizing kernel computes it: the division by its
        # constant count multiplies by the count's rounded reciprocal, and fp
        # fusion contracts that product into the add, fma(m2, 1 / C, 1e-5).
        var_eps = torch.add(
            hl.full([tile_t], 1e-5, torch.float32), m2, alpha=1.0 / channels
        )
        normalized = centered * torch.rsqrt(var_eps)[:, None]
        # mul(mul, weight) + bias as Inductor's kernel computes it: fp fusion
        # contracts the product into the add, fma(normalized, weight, bias).
        y = torch.addcmul(
            bias[None, :].to(torch.float32),
            normalized,
            weight[None, :].to(torch.float32),
        )
        norm_out[tile_t, :] = y.to(norm_out.dtype)
    return norm_out


def forward(inputs: list) -> tuple[torch.Tensor, ...]:
    positions, stream, weight, bias = inputs[:4]
    # _shape_param_1.._3 = [T, C], the three views of the LayerNorm output.
    flat_shape_1, flat_shape_2, flat_shape_3 = inputs[5:8]
    batch, tokens, channels = stream.shape
    stream_ct = stream.permute(0, 2, 1)
    if batch != 1 or not stream_ct.is_contiguous():
        raise ValueError("this port handles one [1, T, C] stream stored as [1, C, T]")
    # The sum's buffer, in the stream's layout; the kernel fills it through
    # the view that has a token per row.
    add_ct = torch.empty([channels, tokens], dtype=stream.dtype, device=stream.device)
    norm_out = residual_add_layernorm(
        stream.view(tokens, channels), positions, weight, bias, add_ct.permute(1, 0)
    )
    return (
        add_ct.view(batch, channels, tokens).permute(0, 2, 1),
        norm_out.view(flat_shape_1),
        norm_out.view(flat_shape_2),
        norm_out.view(flat_shape_3),
    )
