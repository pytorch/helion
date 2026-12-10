"""Eligibility of the fused block-scaled preparation (``cute_scaled_prepare="fused"``).

The fused consumer reads the packed sides and their scales straight from
the source tensors: a K-contiguous side by TMA into its K-major stage
("direct"), a row-contiguous side by TMA into a raw ``[k-byte][row]``
staging tile that the transform warps transpose into K-major words
("transpose"), and the scales from their swizzled source layout, whose
sign bits the transform warps clear and fold into the data.  That needs
the compiler-proved byte recipes of each side to be the direct or transposed
physical layout, the scale recipes to be exactly the 32x4x4 swizzle with the padded
group count the consumer's descriptors use, and the scale spans to cover
the padded extents.  Everything else keeps the preparation kernel.
"""

from __future__ import annotations

from .block_scaled_config import block_scaled_workspace_shape
from .block_scaled_fused_layout import direct_or_transposed_mode
from .block_scaled_fused_layout import has_blocked_scales


def fused_geometry(
    *,
    lhs_byte_addresses: tuple[str, ...],
    rhs_byte_addresses: tuple[str, ...],
    lhs_scale_address: str,
    rhs_scale_address: str,
    lhs_scale_span: int,
    rhs_scale_span: int,
    m: int,
    n: int,
    k: int,
    bn: int,
    bk: int,
    cluster_m: int,
    cooperative_direct: bool = False,
) -> dict[str, tuple[str, int]] | None:
    """``{"lhs": (mode, stride), "rhs": (mode, stride)}`` or ``None``."""
    groups = k // 16
    padded_m, padded_n, padded_k = block_scaled_workspace_shape(m, n, k, bn, bk)
    padded_groups = padded_k // 16
    # With one row in a direct input, CuTe can discard a static coordinate
    # even though its descriptor still has two dimensions. Tiled preparation
    # uses an addressable padded plane and preserves its copy-coordinate rank.
    if (
        min(m, n) <= 1
        or (cluster_m != 1 and not (cluster_m == 2 and cooperative_direct))
        or k % 16
        or padded_groups != (groups + 3) // 4 * 4
    ):
        return None
    lhs = direct_or_transposed_mode(lhs_byte_addresses, m, groups)
    rhs = direct_or_transposed_mode(rhs_byte_addresses, n, groups)
    if cooperative_direct and (lhs != ("direct", k // 2) or rhs != ("direct", k // 2)):
        return None
    if lhs is None or rhs is None:
        return None
    # A transposed side stages a [k-byte][rows] tile under the TMA swizzle of
    # its row width, 64 or 128 bytes, and its eight transform warps own whole
    # sixteen-row-by-quad units (the 128-row M tile always qualifies).
    if rhs[0] == "transpose" and (bn not in (64, 128) or bn * bk % 8192):
        return None
    if not has_blocked_scales(
        lhs_scale_address, lhs_scale_span, padded_m, padded_groups
    ):
        return None
    if not has_blocked_scales(
        rhs_scale_address, rhs_scale_span, padded_n, padded_groups
    ):
        return None
    return {"lhs": lhs, "rhs": rhs}
