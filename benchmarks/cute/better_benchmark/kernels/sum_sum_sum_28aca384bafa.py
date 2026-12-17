"""better-benchmark repro sum_sum_sum_28aca384bafa (timm dm_nfnet_f0 training).

The backward of the end of an NFNet block and of the activation that opens
the next one, on channels-last bf16 ``[N, C, H, W]`` activations. With the
gradient ``g`` of the scaled exact (erf) GELU's output and its input ``x``,
the GELU backward ``g * 0.9622504486493761 * 1.7015043497085571 * (0.5 *
(erf(x * 0.7071067811865476) + 1) + x * (exp(x * x * -0.5) *
0.3989422804014327))`` is added to the shortcut's gradient: ``total``, the
first output. With ``scaled = total * 0.2`` (the block's ``alpha``), the
squeeze-and-excitation gate ``sig = sigmoid(logit)`` (bf16 ``[N, C, 1, 1]``,
the second output), the branch output ``branch`` and the 0-d fp32 skip-init
``gain``:

- ``sum(scaled * (branch * sig * 2.0))`` over everything, the 0-d fp32
  gradient of the gain;
- ``branch_grad = scaled * gain * 2.0`` in bf16, the gradient of the gated
  branch;
- ``sum(branch_grad * branch, [2, 3]) * (sig * (1 - sig))`` in bf16
  ``[N, C, 1, 1]``, the gradient of the gate's logit;
- its sum over the batch per channel in fp32 ``[C]``.

Inductor emits four kernels:

- ``triton_red_fused_add_convert_element_type_erf_exp_mul_sigmoid_sub_sum_0``:
  a looped reduction over the ``H * W`` positions of every ``(n, c)``. It
  loads the four activations, stores ``total`` and ``branch_grad`` in bf16
  and sums ``branch_grad * branch`` in fp32; after the loop it loads the
  gate's logit and stores ``sig`` and the logit's gradient in bf16. None of
  the graph's bf16 roundings is materialized inside the kernel (no
  ``emulate_precision_casts``): the GELU backward, ``total``,
  ``branch_grad``, the pooled sum and ``sig`` stay in fp32 between the loads
  and the stores. Inductor's fp fusion contracts the add to the shortcut's
  gradient with the product before it, which the port states with
  ``torch.addcmul``.
- ``triton_red_fused_mul_sum_1``: the first level of the split reduction of
  the gain's gradient. It indexes the dense channels-last storage of the
  stored bf16 ``total`` and of ``branch`` as one flat dimension, cut into
  ``ROWS_PER_SPLIT = 32`` positions (``32 * C`` elements) per block, and
  loads the stored bf16 ``sig`` at ``(flat // (H*W*C)) * C + offset % C``
  (``offset`` the element's index in its block); each block's fp32 sum goes
  to a ``[splits]`` workspace.
- ``triton_per_fused_mul_sum_2``: a persistent reduction that sums the
  workspace into the 0-d output.
- ``triton_red_fused_convert_element_type_sum_3``: a looped reduction over
  the batch of the stored bf16 logit gradient per channel. Like Inductor, the
  graph's bf16 round trip of this sum stays in fp32.

The port's first kernel tiles ``n`` and ``c`` and reduces over the positions
of ``[N, H*W, C]`` views of the channels-last tensors; the host views its two
``[N, H*W, C]`` outputs back as channels-last ``[N, C, H, W]``. The split
divides the positions evenly at both shape points of the repro.
"""

from __future__ import annotations

import torch

import helion
import helion.language as hl

# Inductor's split of the gain gradient's reduction at shape point bfd27ee1:
# 576 blocks of 32 positions (49152 elements) of the [N*H*W, C] storage.
ROWS_PER_SPLIT = 32


@helion.kernel(static_shapes=True)
def gelu_bwd_shortcut_add_gate_bwd(
    shortcut_grad: torch.Tensor,
    act_grad: torch.Tensor,
    act_in: torch.Tensor,
    gain: torch.Tensor,
    branch: torch.Tensor,
    gate_logit: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    # shortcut_grad, act_grad, act_in, branch: [N, H*W, C] bf16, views of the
    # channels-last tensors; gain: 0-d fp32; gate_logit: [N, C] bf16.
    batch, plane, channels = shortcut_grad.shape
    total_out = torch.empty(
        [batch, plane, channels], dtype=shortcut_grad.dtype, device=branch.device
    )
    branch_grad_out = torch.empty(
        [batch, plane, channels], dtype=shortcut_grad.dtype, device=branch.device
    )
    sig_out = torch.empty(
        [batch, channels], dtype=gate_logit.dtype, device=branch.device
    )
    logit_grad_out = torch.empty(
        [batch, channels], dtype=gate_logit.dtype, device=branch.device
    )
    for tile_n, tile_c in hl.tile([batch, channels]):
        gain_value = gain[()]
        g = act_grad[tile_n, :, tile_c].to(torch.float32) * 0.9622504486493761
        g = g * 1.7015043497085571
        x = act_in[tile_n, :, tile_c].to(torch.float32)
        cdf = (torch.erf(x * 0.7071067811865476) + 1) * 0.5
        pdf = torch.exp(x * x * -0.5) * 0.3989422804014327
        shortcut = shortcut_grad[tile_n, :, tile_c].to(torch.float32)
        # shortcut + g * (cdf + x * pdf) as Inductor's kernel computes it: fp
        # fusion contracts the add with the product, fma(g, cdf + x * pdf,
        # shortcut).
        total = torch.addcmul(shortcut, g, cdf + x * pdf)
        total_out[tile_n, :, tile_c] = total.to(total_out.dtype)
        branch_grad = total * 0.2 * gain_value * 2.0
        branch_grad_out[tile_n, :, tile_c] = branch_grad.to(branch_grad_out.dtype)
        pooled = torch.sum(
            branch_grad * branch[tile_n, :, tile_c].to(torch.float32), dim=1
        )
        sig = torch.sigmoid(gate_logit[tile_n, tile_c].to(torch.float32))
        sig_out[tile_n, tile_c] = sig.to(sig_out.dtype)
        logit_grad = pooled * (sig * (1 - sig))
        logit_grad_out[tile_n, tile_c] = logit_grad.to(logit_grad_out.dtype)
    return total_out, branch_grad_out, sig_out, logit_grad_out


@helion.kernel(static_shapes=True)
def gain_grad_partial_sums(
    total: torch.Tensor,
    branch: torch.Tensor,
    sig: torch.Tensor,
    batch_elems: hl.constexpr,
    channels: hl.constexpr,
) -> torch.Tensor:
    # total, branch: [splits, chunk] bf16, the channels-last storage ([N, H, W,
    # C] order) cut into blocks of whole positions; sig: [N * C] bf16, the
    # gate; batch_elems: H * W * C.
    splits, chunk = total.shape
    partial = torch.empty([splits], dtype=torch.float32, device=total.device)
    for tile_s in hl.tile(splits):
        scaled = total[tile_s, :].to(torch.float32) * 0.2
        # Sized from the slice, the iota names the block's reduction dim.
        offset = hl.arange(scaled.size(1))
        flat = tile_s.index[:, None] * chunk + offset[None, :]
        # The gate of the element's image and channel; a block holds whole
        # positions, so the channel is the offset's remainder.
        gate = sig[flat // batch_elems * channels + offset[None, :] % channels]
        gated = branch[tile_s, :].to(torch.float32) * gate.to(torch.float32) * 2.0
        partial[tile_s] = torch.sum(scaled * gated, dim=-1)
    return partial


@helion.kernel(static_shapes=True)
def gain_grad_sum(partial: torch.Tensor) -> torch.Tensor:
    out = torch.empty([], dtype=torch.float32, device=partial.device)
    for _ in hl.grid(1):
        out[()] = torch.sum(partial[:])
    return out


@helion.kernel(static_shapes=True)
def logit_grad_batch_sum(logit_grad: torch.Tensor) -> torch.Tensor:
    # logit_grad: [N, C] bf16. The graph rounds this sum to bf16 and back;
    # Inductor keeps it in fp32.
    batch, channels = logit_grad.shape
    out = torch.empty([channels], dtype=torch.float32, device=logit_grad.device)
    for tile_c in hl.tile(channels):
        out[tile_c] = torch.sum(logit_grad[:, tile_c].to(torch.float32), dim=0)
    return out


def forward(inputs: list) -> tuple[torch.Tensor, ...]:
    act_grad, act_in, shortcut_grad, gate_logit, branch, gain = inputs[:6]
    n, c, h, w = branch.shape
    plane = h * w

    def positions(t: torch.Tensor) -> torch.Tensor:
        return t.permute(0, 2, 3, 1).view(n, plane, c)

    total, branch_grad, sig, logit_grad = gelu_bwd_shortcut_add_gate_bwd(
        positions(shortcut_grad),
        positions(act_grad),
        positions(act_in),
        gain,
        positions(branch),
        gate_logit.view(n, c),
    )
    splits = n * plane // ROWS_PER_SPLIT
    partial = gain_grad_partial_sums(
        total.view(splits, ROWS_PER_SPLIT * c),
        positions(branch).view(splits, ROWS_PER_SPLIT * c),
        sig.view(n * c),
        plane * c,
        c,
    )
    gain_grad = gain_grad_sum(partial)
    logit_grad_sum = logit_grad_batch_sum(logit_grad)
    return (
        total.view(n, h, w, c).permute(0, 3, 1, 2),
        sig.view(n, c, 1, 1),
        gain_grad,
        branch_grad.view(n, h, w, c).permute(0, 3, 1, 2),
        logit_grad.view(n, c, 1, 1),
        logit_grad_sum,
    )
