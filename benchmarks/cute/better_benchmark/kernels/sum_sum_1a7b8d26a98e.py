"""better-benchmark repro sum_sum_1a7b8d26a98e (timm nfnet_l0 training).

The backward of the end of an NFNet block and of the activation that opens
the next one, on channels-last bf16 ``[N, C, H, W]`` activations. With the
gradient ``g`` of the scaled SiLU's output and its input ``x``, the SiLU
backward ``g * 0.9622504486493761 * sigmoid(x) * (x * (1 - sigmoid(x)) + 1)``
is added to the shortcut's gradient: ``total``, the first output. With the
squeeze-and-excitation gate ``sig = sigmoid(logit)`` (bf16 ``[N, C, 1, 1]``,
the third output) and the branch output ``branch``:

- ``branch_grad = total * 0.2 * 2.0`` in bf16 (the block's ``alpha`` and the
  gate's gain), the gradient of the gated branch and the second output;
- ``sum(branch_grad * branch, [2, 3]) * (sig * (1 - sig))`` in bf16
  ``[N, C, 1, 1]``, the gradient of the gate's logit;
- its sum over the batch per channel in fp32 ``[C]``.

Inductor emits two kernels:

- ``triton_red_fused_add_convert_element_type_mul_sigmoid_sub_sum_0``: a
  looped reduction over the ``H * W`` positions of every ``(n, c)``. It loads
  the four activations, stores ``total`` and ``branch_grad`` in bf16 and sums
  ``branch_grad * branch`` in fp32; after the loop it loads the gate's logit
  and stores ``sig`` and the logit's gradient in bf16. None of the graph's
  bf16 roundings is materialized inside the kernel (no
  ``emulate_precision_casts``): the scaled ``g``, the SiLU backward,
  ``total``, ``branch_grad``, the pooled sum and ``sig`` stay in fp32 between
  the loads and the stores. Inductor's fp fusion contracts the SiLU
  backward's two adds with the products they read, ``x * (1 - sigmoid(x))
  + 1`` and the add to the shortcut's gradient, which the port states with
  ``torch.addcmul``: ``total`` and ``branch_grad`` then equal Inductor's in
  every element on both backends (written as products and sums, CuTe's
  compiler contracts both itself and Triton rounds each product, 862 of
  38535168 bf16 elements of ``total`` apart).
- ``triton_red_fused_convert_element_type_sum_1``: a looped reduction over
  the batch of the stored bf16 logit gradient per channel. Like Inductor, the
  graph's bf16 round trip of this sum stays in fp32.

The port's first kernel tiles ``n`` and ``c`` and reduces over the positions
of ``[N, H*W, C]`` views of the channels-last tensors; the host views its two
``[N, H*W, C]`` outputs back as channels-last ``[N, C, H, W]``.
"""

from __future__ import annotations

import torch

import helion
import helion.language as hl


@helion.kernel(static_shapes=True)
def silu_bwd_shortcut_add_gate_bwd(
    shortcut_grad: torch.Tensor,
    act_grad: torch.Tensor,
    act_in: torch.Tensor,
    branch: torch.Tensor,
    gate_logit: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    # shortcut_grad, act_grad, act_in, branch: [N, H*W, C] bf16, views of the
    # channels-last tensors; gate_logit: [N, C] bf16.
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
        g = act_grad[tile_n, :, tile_c].to(torch.float32) * 0.9622504486493761
        x = act_in[tile_n, :, tile_c].to(torch.float32)
        act_sig = torch.sigmoid(x)
        shortcut = shortcut_grad[tile_n, :, tile_c].to(torch.float32)
        # shortcut + g * act_sig * (x * (1 - act_sig) + 1) as Inductor's
        # kernel computes it: fp fusion contracts both adds with the products
        # they read, fma(x, 1 - act_sig, 1) and fma(g * act_sig, ., shortcut).
        factor = torch.addcmul(torch.ones_like(x), x, 1 - act_sig)
        total = torch.addcmul(shortcut, g * act_sig, factor)
        total_out[tile_n, :, tile_c] = total.to(total_out.dtype)
        branch_grad = total * 0.2 * 2.0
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
def logit_grad_batch_sum(logit_grad: torch.Tensor) -> torch.Tensor:
    # logit_grad: [N, C] bf16. The graph rounds this sum to bf16 and back;
    # Inductor keeps it in fp32.
    batch, channels = logit_grad.shape
    out = torch.empty([channels], dtype=torch.float32, device=logit_grad.device)
    for tile_c in hl.tile(channels):
        out[tile_c] = torch.sum(logit_grad[:, tile_c].to(torch.float32), dim=0)
    return out


def forward(inputs: list) -> tuple[torch.Tensor, ...]:
    act_grad, act_in, shortcut_grad, branch, gate_logit = inputs[:5]
    n, c, h, w = branch.shape
    plane = h * w

    def positions(t: torch.Tensor) -> torch.Tensor:
        return t.permute(0, 2, 3, 1).view(n, plane, c)

    total, branch_grad, sig, logit_grad = silu_bwd_shortcut_add_gate_bwd(
        positions(shortcut_grad),
        positions(act_grad),
        positions(act_in),
        positions(branch),
        gate_logit.view(n, c),
    )
    logit_grad_sum = logit_grad_batch_sum(logit_grad)
    return (
        total.view(n, h, w, c).permute(0, 3, 1, 2),
        branch_grad.view(n, h, w, c).permute(0, 3, 1, 2),
        sig.view(n, c, 1, 1),
        logit_grad.view(n, c, 1, 1),
        logit_grad_sum,
    )
