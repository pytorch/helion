"""Kernels and checks the Metal ``torch.topk`` tests share: the CPU-only
module (``test/test_metal_topk_codegen.py``) renders their MSL and the GPU
one (``test/test_metal_topk.py``) runs them against torch."""

from __future__ import annotations

import torch

import helion
import helion.language as hl


@helion.kernel(backend="metal", static_shapes=True)
def row_topk(
    x: torch.Tensor, k: int, largest: hl.constexpr
) -> tuple[torch.Tensor, torch.Tensor]:
    """``torch.topk`` of each row of ``x``."""
    k = hl.specialize(k)
    values = torch.empty([x.size(0), k], dtype=x.dtype, device=x.device)
    indices = torch.empty([x.size(0), k], dtype=torch.int64, device=x.device)
    for tile_m in hl.tile(x.size(0)):
        # pyrefly: ignore[bad-argument-type]
        v, i = torch.topk(x[tile_m, :], k, dim=-1, largest=largest)
        values[tile_m, :] = v
        indices[tile_m, :] = i
    return values, indices


@helion.kernel(backend="metal", static_shapes=True)
def flagged_topk(
    x: torch.Tensor, k: int, flag: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """``torch.topk`` of each row of ``x`` under an ``if`` that every thread
    and lane takes alike; zeros when ``flag`` is not positive."""
    k = hl.specialize(k)
    values = torch.zeros([x.size(0), k], dtype=x.dtype, device=x.device)
    indices = torch.zeros([x.size(0), k], dtype=torch.int64, device=x.device)
    for tile_m in hl.tile(x.size(0)):
        if flag > 0:
            v, i = torch.topk(x[tile_m, :], k, dim=-1)
            values[tile_m, :] = v
            indices[tile_m, :] = i
    return values, indices


@helion.kernel(backend="metal", static_shapes=True)
def positive_topk(x: torch.Tensor, k: int) -> torch.Tensor:
    """The ``k`` largest of each row of ``x`` where they are positive, zeros
    elsewhere: a per-element ``if`` on the results, which the lanes of their
    dim take apart."""
    k = hl.specialize(k)
    values = torch.zeros([x.size(0), k], dtype=x.dtype, device=x.device)
    for tile_m in hl.tile(x.size(0)):
        v, _ = torch.topk(x[tile_m, :], k, dim=-1)
        if v > 0:
            values[tile_m, :] = v
    return values


@helion.kernel(backend="metal", static_shapes=True)
def inner_loop_topk(x: torch.Tensor, k: int) -> torch.Tensor:
    """``torch.topk`` of each ``x[m, c]`` in a loop over ``c`` inside the
    tile of ``m``."""
    k = hl.specialize(k)
    m, c = x.size(0), x.size(1)
    values = torch.empty([m, c, k], dtype=x.dtype, device=x.device)
    for tile_m in hl.tile(m):
        for tile_c in hl.tile(c):
            v, _ = torch.topk(x[tile_m, tile_c, :], k, dim=-1)
            values[tile_m, tile_c, :] = v
    return values


@helion.kernel(backend="metal", static_shapes=True)
def biased_topk(
    x: torch.Tensor, bias: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """``torch.topk`` of each row of ``x``, ``k`` the length of ``bias``,
    plus ``bias``: the bias's ':' slice comes before the selection's, so the
    results' lane loop encloses the selection's."""
    k = bias.size(0)
    values = torch.empty([x.size(0), k], dtype=x.dtype, device=x.device)
    indices = torch.empty([x.size(0), k], dtype=torch.int64, device=x.device)
    for tile_m in hl.tile(x.size(0)):
        b = bias[None, :]
        v, i = torch.topk(x[tile_m, :], k, dim=-1)
        values[tile_m, :] = v + b
        indices[tile_m, :] = i
    return values, indices


@helion.kernel(backend="metal", static_shapes=True)
def gated_topk(
    x: torch.Tensor, w: torch.Tensor, g: torch.Tensor, k: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """``torch.topk`` of each row of ``x`` scaled by its gate ``w @ g``, a
    loop over K that shares ``g`` between the rows a thread walks in lanes
    (a router's shape)."""
    m = x.size(0)
    k = hl.specialize(k)
    values = torch.empty([m, k], dtype=torch.float32, device=x.device)
    indices = torch.empty([m, k], dtype=torch.int64, device=x.device)
    for tile_m in hl.tile(m):
        acc = hl.zeros([tile_m], dtype=torch.float32)
        for tile_k in hl.tile(w.size(1)):
            acc = acc + (w[tile_m, tile_k].float() * g[None, tile_k].float()).sum(-1)
        v, i = torch.topk(x[tile_m, :].float() * acc[:, None], k, dim=-1)
        values[tile_m, :] = v
        indices[tile_m, :] = i
    return values, indices


@helion.kernel(backend="metal", static_shapes=True)
def matmul_then_topk(
    x: torch.Tensor, y: torch.Tensor, z: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """A K loop of ``torch.addmm`` beside each tile row's ``torch.topk`` of
    ``z``: no SIMD group may take a share of the K loop alone."""
    m, kk = x.size()
    n = y.size(1)
    out = torch.empty([m, n], dtype=torch.float32, device=x.device)
    best = torch.empty([m, n // 16, 1], dtype=z.dtype, device=x.device)
    for tm, tn in hl.tile([m, n], block_size=[None, 16]):
        acc = hl.zeros([tm, tn], dtype=torch.float32)
        for tk in hl.tile(kk):
            acc = torch.addmm(acc, x[tm, tk], y[tk, tn])
        out[tm, tn] = acc
        v, _ = torch.topk(z[tm, tn], 1, dim=-1)
        best[tm, tn.id, :] = v
    return out, best


@helion.kernel(backend="metal", static_shapes=True)
def tile_topk(x: torch.Tensor, k: int, block: int) -> tuple[torch.Tensor, torch.Tensor]:
    """``torch.topk`` of each ``block``-wide tile of ``x``'s rows, its indices
    counted from the tile's first element and stored from the row's."""
    m, n = x.size()
    k = hl.specialize(k)
    block = hl.specialize(block)
    values = torch.empty([m, n // block, k], dtype=x.dtype, device=x.device)
    indices = torch.empty([m, n // block, k], dtype=torch.int64, device=x.device)
    for tile_m, tile_n in hl.tile([m, n], block_size=[1, block]):
        v, i = torch.topk(x[tile_m, tile_n], k, dim=-1)
        values[tile_m, tile_n.id, :] = v
        indices[tile_m, tile_n.id, :] = i + tile_n.begin
    return values, indices


@helion.kernel(backend="metal", static_shapes=True)
def softcapped_top(
    logits: torch.Tensor, k: int, scale: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """The ``k`` largest logits of each row, softcapped in float32 after the
    selection (``tanh`` is monotonic, so it selects the same elements), and
    their indices."""
    k = hl.specialize(k)
    values = torch.empty([logits.size(0), k], dtype=torch.float32, device=logits.device)
    indices = torch.empty([logits.size(0), k], dtype=torch.int64, device=logits.device)
    for tile_m in hl.tile(logits.size(0)):
        v, i = torch.topk(logits[tile_m, :], k, dim=-1)
        values[tile_m, :] = torch.tanh(v.to(torch.float32) * scale) * 20.0
        indices[tile_m, :] = i
    return values, indices


def special_rows(kind: str, rows: int, n: int, dtype: torch.dtype) -> torch.Tensor:
    """Rows that stress a selection's order: ``ties`` (all equal), ``nan``
    (NaNs and infinities among normal values), ``zeros`` (signed zeros),
    ``few`` (a handful of distinct values), ``ascending`` and ``descending``
    (every element better than the ones before it, or worse)."""
    gen = torch.Generator().manual_seed(0)
    if kind == "ties":
        x = torch.ones(rows, n)
    elif kind == "nan":
        x = torch.randn(rows, n, generator=gen)
        x[:, ::7] = float("nan")
        x[:, 3::11] = float("inf")
        x[:, 5::13] = -float("inf")
    elif kind == "zeros":
        x = torch.zeros(rows, n)
        x[:, ::2] = -0.0
    elif kind == "few":
        x = torch.randint(-3, 3, (rows, n), generator=gen).float()
    elif kind == "ascending":
        x = torch.arange(n).float().repeat(rows, 1)
    else:
        assert kind == "descending"
        x = torch.arange(n, 0, -1).float().repeat(rows, 1)
    return x.to(dtype)


def check_topk(
    x: torch.Tensor,
    k: int,
    largest: bool,
    values: torch.Tensor,
    indices: torch.Tensor,
) -> None:
    """``(values, indices)`` is a ``torch.topk`` of ``x``'s rows: the values
    torch selects, in its order, holding the selected elements' bits, and
    the indices a stable sort lists first, so that of equal elements the
    lowest indices come first."""
    x, values, indices = x.cpu(), values.cpu(), indices.cpu()
    assert values.dtype == x.dtype and indices.dtype == torch.int64
    assert values.shape == indices.shape == (x.size(0), k)
    expected = torch.topk(
        x if x.dtype.is_floating_point else x.long(), k, largest=largest
    )
    torch.testing.assert_close(
        values.to(expected.values.dtype),
        expected.values,
        rtol=0,
        atol=0,
        equal_nan=True,
    )
    # Equal values (NaNs and both zeros included) order by index, and a
    # tie at the k-th value keeps its lowest indices: the order of a stable
    # sort, whose first k indices are the selection's.
    keys = x.double() if x.dtype.is_floating_point else x.long()
    order = torch.sort(keys, dim=1, descending=largest, stable=True).indices
    assert torch.equal(indices, order[:, :k])
    bits = {1: torch.uint8, 2: torch.int16, 4: torch.int32, 8: torch.int64}
    view = bits[x.element_size()]
    assert torch.equal(values.view(view), x.gather(1, indices).view(view))
