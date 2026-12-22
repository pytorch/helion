"""
Multi-head Latent Attention Example
===================================

DeepSeek-V2-style multi-head latent attention (MLA) where query/key width
``Dqk = Dh + Dr`` differs from value/output width ``Dh``. The host builds the
compressed key-value latent, up-projects content K/V, and concatenates a
decoupled rotary path onto Q and K. The Helion kernel is the same online
softmax loop as :mod:`examples.attention`, without the assert that Q, K, and V
share a last dimension.

Reference: DeepSeek-V2, section 2.1
(https://arxiv.org/html/2405.04434).
"""

# %%
# Imports
# -------

# %%
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

import helion
from helion._testing import DEVICE
import helion.language as hl

# %%
# Host projections (latent KV + decoupled RoPE)
# ---------------------------------------------


# %%
def apply_rope(x: torch.Tensor, positions: torch.Tensor | None = None) -> torch.Tensor:
    """Half-split rotary embedding. Sequence axis is 0. Last dim must be even."""
    d = x.shape[-1]
    if d % 2 != 0:
        raise ValueError(f"rotary dimension must be even, got {d}")
    t = x.shape[0]
    if positions is None:
        positions = torch.arange(t, device=x.device)
    half = d // 2
    inv_freq = 1.0 / (
        10000.0 ** (torch.arange(0, half, device=x.device, dtype=torch.float32) / half)
    )
    angles = positions.to(dtype=torch.float32)[:, None] * inv_freq[None, :]
    cos = angles.cos().to(dtype=x.dtype)
    sin = angles.sin().to(dtype=x.dtype)
    while cos.ndim < x.ndim:
        cos = cos.unsqueeze(1)
        sin = sin.unsqueeze(1)
    x1 = x[..., :half]
    x2 = x[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


def project_mla(
    h: torch.Tensor,
    w_dkv: torch.Tensor,
    w_uk: torch.Tensor,
    w_uv: torch.Tensor,
    w_dq: torch.Tensor,
    w_uq: torch.Tensor,
    w_qr: torch.Tensor,
    w_kr: torch.Tensor,
    n_heads: int,
    d_rotate: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build heads-first MLA tensors.

    Returns:
        q, k: ``[H, T, Dh + d_rotate]``
        v: ``[H, T, Dh]``
    """
    t, d = h.shape
    dh = d // n_heads
    c_kv = h @ w_dkv
    c_q = h @ w_dq
    q_c = (c_q @ w_uq).reshape(t, n_heads, dh)
    k_c = (c_kv @ w_uk).reshape(t, n_heads, dh)
    v = (c_kv @ w_uv).reshape(t, n_heads, dh)
    q_r = apply_rope((c_q @ w_qr).reshape(t, n_heads, d_rotate))
    k_r = apply_rope(h @ w_kr)[:, None, :].expand(t, n_heads, d_rotate)
    q = torch.cat([q_c, q_r], dim=-1).permute(1, 0, 2).contiguous()
    k = torch.cat([k_c, k_r], dim=-1).permute(1, 0, 2).contiguous()
    v = v.permute(1, 0, 2).contiguous()
    return q, k, v


# %%
# MLA Attention Kernel
# --------------------


# %%
@helion.kernel(
    static_shapes=True,
    # head tile, query tile, key tile. Key tile 8 does not divide T=20.
    config=helion.Config(block_sizes=[1, 4, 8], num_warps=4, num_stages=1),
)
def mla_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    causal: bool,
) -> torch.Tensor:
    """Online softmax attention with unequal Q/K vs V widths.

    Args:
        q: Query ``[H, T, Dqk]``.
        k: Key ``[H, T, Dqk]``.
        v: Value ``[H, T, Dh]``.
        causal: If True, mask future keys (``query_index >= key_index``).

    Returns:
        Attention output ``[H, T, Dh]``.
    """
    assert k.shape == q.shape
    assert v.shape[:2] == q.shape[:2]
    H, T, Dqk = q.shape
    _, _, Dh = v.shape

    out = torch.empty_like(v)
    # exp2(x * log2(e)) == exp(x); fold scale into the base-2 path
    qk_scale = math.log2(math.e) / math.sqrt(Dqk)

    for tile_b, tile_m in hl.tile([H, T]):
        m_i = hl.full([tile_b, tile_m], float("-inf"), dtype=torch.float32)
        l_i = torch.full_like(m_i, 1.0)
        acc = hl.zeros([tile_b, tile_m, Dh], dtype=torch.float32)
        q_tile = q[tile_b, tile_m, :]
        for tile_n in hl.tile(T):
            q_scaled = q_tile * qk_scale
            k_tile = k[tile_b, tile_n, :]
            scores = torch.bmm(q_scaled, k_tile.transpose(1, 2), torch.float32)
            # Key tile may run past T; padded keys must not win the max.
            oob_ok = tile_n.index[None, None, :] < T
            if causal:
                scores = torch.where(
                    oob_ok
                    & (tile_m.index[None, :, None] >= tile_n.index[None, None, :]),
                    scores,
                    float("-inf"),
                )
            else:
                scores = torch.where(oob_ok, scores, float("-inf"))
            m_ij_keepdim = torch.maximum(
                m_i[:, :, None], torch.amax(scores, -1, keepdim=True)
            )
            scores = scores - m_ij_keepdim
            m_ij = m_ij_keepdim.squeeze(-1)
            p = torch.exp2(scores)
            l_ij = torch.sum(p, -1)
            alpha = torch.exp2(m_i - m_ij)
            l_i = l_i * alpha + l_ij
            acc = acc * alpha[:, :, None]
            v_tile = v[tile_b, tile_n, :]
            p = p.to(v_tile.dtype)
            acc = torch.baddbmm(acc, p, v_tile)
            m_i = m_ij

        out[tile_b, tile_m, :] = (acc / l_i[:, :, None]).to(out.dtype)
    return out


# %%
# Testing
# -------


# %%
def _oracle(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, causal: bool
) -> torch.Tensor:
    return F.scaled_dot_product_attention(
        q, k, v, is_causal=causal, scale=1.0 / math.sqrt(q.shape[-1])
    )


def _make_mla_inputs(
    t: int = 20,
    d: int = 32,
    n_heads: int = 2,
    dc: int = 8,
    dcq: int = 12,
    dr: int = 8,
    init_scale: float = 0.2,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Build Q/K/V via ``project_mla``.

    ``init_scale`` keeps activations in a range where Helion's matmul path
    matches SDPA at ``rtol/atol=1e-4``.
    """
    s = init_scale
    hidden = torch.randn(t, d, device=DEVICE) * s
    w_dkv = torch.randn(d, dc, device=DEVICE) * s
    w_uk, w_uv = torch.randn(2, dc, d, device=DEVICE) * s
    w_dq = torch.randn(d, dcq, device=DEVICE) * s
    w_uq = torch.randn(dcq, d, device=DEVICE) * s
    w_qr = torch.randn(dcq, n_heads * dr, device=DEVICE) * s
    w_kr = torch.randn(d, dr, device=DEVICE) * s
    q, k, v = project_mla(
        hidden, w_dkv, w_uk, w_uv, w_dq, w_uq, w_qr, w_kr, n_heads, dr
    )
    return q, k, v, d // n_heads


def check(causal: bool) -> None:
    """Compare ``mla_attention`` to SDPA on MLA-shaped tensors."""
    torch.manual_seed(0)
    t, n_heads = 20, 2
    q, k, v, dh = _make_mla_inputs(t=t, n_heads=n_heads)
    got = mla_attention(q, k, v, causal)
    exp = _oracle(q, k, v, causal)
    assert got.shape == (n_heads, t, dh), (
        f"output shape {tuple(got.shape)} should be {(n_heads, t, dh)}"
    )
    torch.testing.assert_close(got, exp, rtol=1e-4, atol=1e-4)
    print(f"ok causal={causal}  out {tuple(got.shape)}")


# %%
# Main Function
# -------------


# %%
def main() -> None:
    """Run causal and non-causal MLA checks (requires CUDA)."""
    if DEVICE.type != "cuda":
        print(f"skip: device is {DEVICE}, MLA example expects CUDA")
        return
    check(True)
    check(False)


if __name__ == "__main__":
    main()
