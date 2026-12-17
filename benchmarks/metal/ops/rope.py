"""rope: rotate-half rotary embedding of q (32 heads) and k (8 heads).

cos/sin are LLaMA's default rotary tables (theta 10000), as TritonBench builds
them with ``transformers.LlamaRotaryEmbedding``; eager, torch.compile and
Helion read them.  MLX runs ``mx.fast.rope``, its hand-written RoPE kernel,
which computes each angle in the kernel instead of reading the tables.

The reference is RoPE as exact math: the inputs rotated by float64 angles
(``analytic``), not the product of the fp32 tables.  Every provider is checked
against it at the contract's own bound (``analytic_atol``): an angle held in
fp32, in a table or in a kernel, is off by up to about an ulp of the largest
angle (half an ulp rounding the product, about as much from the fp32 inverse
frequency it multiplies), which moves each of the rotation's two terms by at
most |x| times that, plus fp32 arithmetic.  Track 2's rope_fast cells use
the same contract.

The providers that read the tables (``TABLE_READERS``: torch eager,
torch.compile, Helion) also pass a second gate (``extra_gates``): the float64
product of their own tables at FP32's tolerance, the check rope had before.
It is strictly stronger for them and can only exclude a result, never favor
one; mx.fast.rope takes no tables, so it has only the first.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

from helion._testing import import_example

_examples_rope = import_example("rope")
rope_fwd = _examples_rope.rope_fwd
rope_pytorch = _examples_rope.rope_pytorch

if TYPE_CHECKING:
    import mlx.core as mx

    from ..manifest import Case

MODE = "fwd"
HELION_KERNELS = (rope_fwd,)
Q_HEADS = 32
KV_HEADS = 8
THETA = 10000.0
# The providers that read the cos/sin tables, and their second gate's
# tolerance (the manifest's FP32: rtol, atol).
TABLE_READERS = ("torch_eager", "torch_compile", "helion")
TABLE_TOLERANCE = (1e-4, 1e-5)


def inputs(case: Case, gen: torch.Generator) -> dict[str, torch.Tensor]:
    hidden, t = case.params["hidden"], case.params["T"]
    hd = hidden // Q_HEADS
    inv_freq = 1.0 / THETA ** (torch.arange(0, hd, 2, dtype=torch.float32) / hd)
    freqs = torch.arange(t, dtype=torch.float32)[:, None] * inv_freq[None, :]
    emb = torch.cat((freqs, freqs), dim=-1)[None]
    return {
        "q": torch.randn(1, Q_HEADS, t, hd, generator=gen),
        "k": torch.randn(1, KV_HEADS, t, hd, generator=gen),
        "cos": emb.cos(),
        "sin": emb.sin(),
    }


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def analytic(x: torch.Tensor, theta: float = THETA) -> torch.Tensor:
    """``x`` (positions on dim -2, head_dim on dim -1) rotated by float64
    angles: RoPE as exact math."""
    t, hd = x.shape[-2], x.shape[-1]
    inv = 1.0 / theta ** (torch.arange(0, hd, 2, dtype=torch.float64) / hd)
    angle = torch.arange(t, dtype=torch.float64)[:, None] * inv[None, :]
    angle = torch.cat((angle, angle), dim=-1)
    x = x.double()
    return x * angle.cos() + _rotate_half(x) * angle.sin()


def analytic_atol(xmax: float, positions: int) -> float:
    """The error RoPE computed with fp32 angles may carry against
    ``analytic``: an angle evaluated in fp32 is off by up to about an ulp of
    the largest angle (positions - 1), half an ulp rounding the product and
    about as much from the fp32 inverse frequency.  Each of the rotation's
    two terms moves by at most |x| times that; 1e-4 covers fp32
    arithmetic."""
    max_angle = float(positions - 1)
    ulp = 2.0 ** (math.floor(math.log2(max(max_angle, 1.0))) - 23)
    return 2.0 * xmax * ulp + 1e-4


def reference(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """RoPE as exact math (``analytic``); the fp32 tables carry the same
    error an fp32 angle does, which ``tolerance`` allows."""
    return analytic(q), analytic(k)


def table_product(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """The float64 product of the given tables: what a provider that reads
    them computes, without its rounding."""
    q, k, cos, sin = (t.double() for t in (q, k, cos, sin))
    cos, sin = cos[:, None], sin[:, None]
    return q * cos + _rotate_half(q) * sin, k * cos + _rotate_half(k) * sin


def extra_gates(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> dict[str, tuple[object, float, float, tuple[str, ...]]]:
    """The second gate: name -> (reference, rtol, atol, providers checked)."""
    return {"tables": (table_product(q, k, cos, sin), *TABLE_TOLERANCE, TABLE_READERS)}


def tolerance(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> tuple[float, float]:
    """Every provider's (rtol, atol) against ``reference``: the contract's
    bound for these inputs (the manifest names this module's tolerance)."""
    xmax = max(q.abs().max().item(), k.abs().max().item())
    return 0.0, analytic_atol(xmax, q.shape[-2])


def eager(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    return rope_pytorch(q, k, cos, sin)


def helion(
    q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    return rope_fwd(q, k, cos, sin)


def mlx(
    q: mx.array, k: mx.array, cos: mx.array, sin: mx.array
) -> tuple[mx.array, mx.array]:
    import mlx.core as mx

    # MLX's hand-written RoPE kernel; it evaluates the angles itself, so the
    # tables go unread.
    hd = q.shape[-1]
    return (
        mx.fast.rope(q, hd, traditional=False, base=THETA, scale=1.0, offset=0),
        mx.fast.rope(k, hd, traditional=False, base=THETA, scale=1.0, offset=0),
    )
