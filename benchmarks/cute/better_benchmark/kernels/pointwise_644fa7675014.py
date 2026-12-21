"""better-benchmark repro pointwise_644fa7675014 (hf/infer BartForCausalLM and others).

The LM head's tied bf16 ``[vocab, hidden]`` embedding table, transposed and
zero-padded along the vocabulary from V = 50265 to 50272 entries (a multiple
of 8): ``constant_pad_nd(x.permute(1, 0), [0, 7, 0, 0])``, a new contiguous
bf16 ``[hidden, 50272]`` buffer. Inductor emits one pointwise kernel,
``triton_poi_fused_constant_pad_nd_permute_0``: a 2-D grid over
``[hidden, 50272]`` that loads the table once per element at
``[col, row]`` (offset ``row + hidden * col`` of its storage; masked to the
first V columns, the masked lanes reading as the padding's zero, widened to
fp32) and stores it in bf16 at ``[row, col]``. The graph's permute is free.
The port tiles the same two dimensions over the permuted view of the table
(taken in ``forward``, the same storage) with the same masked load and the
same store.
"""

from __future__ import annotations

import torch

import helion
import helion.language as hl


@helion.kernel(static_shapes=True)
def pad_vocab(x: torch.Tensor, padded_vocab: hl.constexpr) -> torch.Tensor:
    # x: [hidden, vocab] bf16, the permuted view of the [vocab, hidden] table,
    # zero-padded to padded_vocab columns.
    hidden, vocab = x.shape
    out = torch.empty([hidden, padded_vocab], dtype=x.dtype, device=x.device)
    for tile_h, tile_v in hl.tile([hidden, padded_vocab]):
        in_vocab = tile_v.index < vocab
        v = hl.load(x, [tile_h, tile_v], extra_mask=in_vocab[None, :]).to(torch.float32)
        v = torch.where(in_vocab[None, :], v, 0.0)
        out[tile_h, tile_v] = v.to(out.dtype)
    return out


def forward(inputs: list) -> tuple[torch.Tensor, ...]:
    arg0_1 = inputs[0]
    pad = inputs[1]  # _shape_param_0 = [0, pad, 0, 0]: the permuted dim 1
    if list(pad) != [0, pad[1], 0, 0]:
        raise ValueError(f"unexpected pad {pad}")
    out = pad_vocab(arg0_1.permute(1, 0), arg0_1.size(0) + pad[1])
    return (out,)
