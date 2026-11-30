"""decode_attention_onelaunch: decode_attention's flash decoding as one
launch (``gqa_attention_onelaunch``: the partial and the combine split by
``hl.barrier()``), with decode_attention's shapes, chunk counts, input
generator, reference and baselines.

Its cells and decode_attention's compare the two-launch and the one-launch
forms of one computation (their inputs are drawn from per-kernel seeds, so
the values differ); the baselines repeat decode_attention's.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from ._onelaunch_attention import gqa_attention_onelaunch
from .decode_attention import KEYS_PER_CHUNK
from .decode_attention import MAX_CHUNKS
from .decode_attention import MODE
from .decode_attention import _scale
from .decode_attention import eager
from .decode_attention import inputs
from .decode_attention import mlx
from .decode_attention import reference

if TYPE_CHECKING:
    import torch

__all__ = ["MODE", "eager", "helion", "inputs", "mlx", "reference"]


HELION_KERNELS = (gqa_attention_onelaunch,)


def helion(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, mask: torch.Tensor
) -> torch.Tensor:
    _, hq, t, d = q.shape
    hkv, keys = k.shape[1], k.shape[2]
    qg = q.view(hkv, hq // hkv * t, d)
    chunks = max(1, min(MAX_CHUNKS, keys // KEYS_PER_CHUNK))
    return gqa_attention_onelaunch(qg, k[0], v[0], mask, _scale(q), chunks).view(
        q.shape
    )
