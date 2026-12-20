"""qk_norm_rope: per-head RMSNorm of an attention input followed by its
rotary embedding (half-split, NeoX style), written head-major.

Models with q/k norms (Qwen3, Gemma 3 and others) normalize each head of
the q and k projections, rotate it by its position, and hand the attention
[H, R, D]: x [R, H, D] fp16 (the projection's output), w [D], positions
start .. start + R.

- helion: ``head_rmsnorm_rope``, norm, rotation and transpose in one kernel.
- mlx: ``mx.fast.rms_norm``, then ``mx.fast.rope`` on its [H, R, D] view,
  which rope reads strided and writes as a new [H, R, D] array; the first
  position comes as an int32 scalar (``offset``), as mlx-lm hands rope its
  cache offset, so neither the offset nor the output takes a copy kernel.
- torch_eager: ``F.rms_norm``, the rotation by cos/sin tables and a
  transpose; torch_compile fuses what it can.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

from . import f64
from ._llm_kernels import head_rmsnorm_rope

if TYPE_CHECKING:
    import mlx.core as mx

    from ..manifest import Case

MODE = "fwd"
HELION_KERNELS = (head_rmsnorm_rope,)
EPS = 1e-6
BASE = 1_000_000.0


def inputs(case: Case, gen: torch.Generator) -> dict[str, torch.Tensor]:
    r, h, d = case.params["R"], case.params["H"], case.params["D"]
    start = case.params["start"]
    return {
        "x": torch.randn(r, h, d, generator=gen).to(torch.float16),
        "w": (1 + 0.1 * torch.randn(d, generator=gen)).to(torch.float16),
        "pos": torch.arange(start, start + r, dtype=torch.int64),
        "inv_freq": inv_freq(d),
        "offset": torch.tensor(start, dtype=torch.int32),
    }


def inv_freq(d: int) -> torch.Tensor:
    """MLX's frequencies for ``mx.fast.rope(..., base=BASE)``, in float32."""
    return BASE ** (-torch.arange(0, d, 2, dtype=torch.float32) / d)


def _rotate(n: torch.Tensor, pos: torch.Tensor, inv: torch.Tensor) -> torch.Tensor:
    """Every provider computes the angle pos * inv_freq in float32, as the
    rotation is defined; only its cos and sin follow n's dtype."""
    half = n.shape[-1] // 2
    ang = (pos.float()[:, None] * inv.float()[None, :]).to(n.dtype)  # [R, D/2]
    c, s = torch.cos(ang)[:, None, :], torch.sin(ang)[:, None, :]
    x1, x2 = n[..., :half], n[..., half:]
    return torch.cat([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1)


def reference(
    x: torch.Tensor,
    w: torch.Tensor,
    pos: torch.Tensor,
    inv: torch.Tensor,
    offset: torch.Tensor,
) -> torch.Tensor:
    x, w = f64(x, w)
    n = w * x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS)
    return _rotate(n, pos, inv).transpose(0, 1).contiguous()


def eager(
    x: torch.Tensor,
    w: torch.Tensor,
    pos: torch.Tensor,
    inv: torch.Tensor,
    offset: torch.Tensor,
) -> torch.Tensor:
    n = F.rms_norm(x, [x.shape[-1]], w, EPS).float()
    return _rotate(n, pos, inv).to(x.dtype).transpose(0, 1).contiguous()


def helion(
    x: torch.Tensor,
    w: torch.Tensor,
    pos: torch.Tensor,
    inv: torch.Tensor,
    offset: torch.Tensor,
) -> torch.Tensor:
    r, h, d = x.shape
    out = head_rmsnorm_rope(x.view(r, h, 2, d // 2), w.view(2, d // 2), pos, inv, EPS)
    return out.view(h, r, d)


def mlx(
    x: mx.array, w: mx.array, pos: mx.array, inv: mx.array, offset: mx.array
) -> mx.array:
    import mlx.core as mx

    n = mx.fast.rms_norm(x, w, EPS)
    # [H, R, D]: rope rotates the second-to-last axis' positions.
    return mx.fast.rope(
        n.swapaxes(0, 1),
        x.shape[-1],
        traditional=False,
        base=BASE,
        scale=1.0,
        offset=offset,
    )
