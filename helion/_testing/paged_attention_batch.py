"""Inputs of ``examples/paged_attention.py`` and a dense online softmax.

``paged_batch`` builds the argument tuple of the example's
``paged_attention`` wrapper as the example's own ``test`` does, at sizes a
test picks; ``kernel_arguments`` are the kernel's arguments behind it, for
tests that bind a config; ``example_variant`` is the example with a few
lines of its source changed; ``fused_projection_query`` passes the queries
as a view of a fused projection.  ``limited_attention`` is an online-softmax
loop the fused flash body does not take (a key limit read from a tensor), and
``basis_attention`` one whose weights' dot reads a tile staged once, for the
tensor-memory region renderer's tests.
"""

from __future__ import annotations

import contextlib
import hashlib
import math
from typing import TYPE_CHECKING
from unittest.mock import patch

import torch

import helion.language as hl

if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path
    import types


def paged_batch(
    query_lens: Sequence[int],
    seq_lens: Sequence[int],
    *,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    page_size: int = 16,
    dtype: torch.dtype = torch.bfloat16,
    device: torch.device | str = "cpu",
    reserved_pages: int = 0,
) -> tuple[object, ...]:
    """The arguments of the example's ``paged_attention`` for a batch of
    sequences with ``query_lens`` query tokens over ``seq_lens`` keys each:
    every sequence takes its own run of pages of the pool.  The first
    ``reserved_pages`` pages of the pool are no sequence's and hold NaN:
    with one, the padding of the block table (zeros) names a page whose
    keys and values must not reach an output."""
    assert len(query_lens) == len(seq_lens)
    torch.manual_seed(0)
    cu_seqlens_q = [0]
    for count in query_lens:
        cu_seqlens_q.append(cu_seqlens_q[-1] + count)
    q = torch.randn(cu_seqlens_q[-1], num_heads, head_dim, dtype=dtype, device=device)
    pages_per_seq = [(count + page_size - 1) // page_size for count in seq_lens]
    key_cache = torch.randn(
        reserved_pages + sum(pages_per_seq),
        page_size,
        num_kv_heads,
        head_dim,
        dtype=dtype,
        device=device,
    )
    value_cache = torch.randn_like(key_cache)
    key_cache[:reserved_pages] = float("nan")
    value_cache[:reserved_pages] = float("nan")
    block_table = torch.zeros(
        len(seq_lens), max(pages_per_seq), dtype=torch.int32, device=device
    )
    start = reserved_pages
    for row, count in enumerate(pages_per_seq):
        block_table[row, :count] = torch.arange(start, start + count, device=device)
        start += count
    return (
        q,
        key_cache,
        value_cache,
        block_table,
        torch.tensor(list(seq_lens), dtype=torch.int32, device=device),
        torch.tensor(cu_seqlens_q, dtype=torch.int32, device=device),
        max(query_lens),
        head_dim**-0.5,
    )


def kernel_arguments(
    module: types.ModuleType, args: tuple[object, ...]
) -> tuple[object, ...]:
    """The arguments ``module.paged_attention(*args)`` passes its kernel
    (the flattened block table, the scale in base two, the specialization
    keys), in the kernel's parameter order."""
    captured: dict[str, object] = {}

    class _Captured(Exception):
        pass

    def capture(*positional: object, **named: object) -> None:
        captured["positional"], captured["named"] = positional, named
        raise _Captured

    kernel = module.paged_attention_kernel
    with (
        patch.object(module, "paged_attention_kernel", capture),
        contextlib.suppress(_Captured),
    ):
        module.paged_attention(*args)
    positional = captured["positional"]
    named = captured["named"]
    assert isinstance(positional, tuple) and isinstance(named, dict)
    names = list(kernel.signature.parameters)
    return (*positional, *(named[name] for name in names[len(positional) :]))


def example_variant(
    directory: Path, name: str, *edits: tuple[str, str]
) -> types.ModuleType:
    """``examples/paged_attention.py`` with ``edits`` (old text, new text)
    applied to its source, written to ``directory`` and imported: a kernel
    one form away from the example's.  The module is the file's own:
    ``import_path`` keeps one module per file name, and a variant of the
    same name in another test's directory is another source on disk (the
    first test's file may be gone), so the name carries the directory."""
    from . import EXAMPLES_DIR
    from . import import_path

    source = (EXAMPLES_DIR / "paged_attention.py").read_text()
    for old, new in edits:
        assert old in source, old
        source = source.replace(old, new)
    where = hashlib.sha256(str(directory.resolve()).encode()).hexdigest()[:12]
    path = directory / f"paged_attention_{name}_{where}.py"
    path.write_text(source)
    return import_path(path)


# The example's full-pages loop with a range that is not rounded to whole
# tiles: the slots of its last tile past the range are the loop's tile mask
# alone, and their scores are masked so that the reference still holds.
_ROUNDED_RANGE = """\
            full_pages = (
                diag_start // (num_pages_at_once_full * page_size)
            ) * num_pages_at_once_full
"""
_RANGE = """\
            full_pages = diag_start // page_size
"""
_SCORES = """\
                scores = hl.dot(qt, k, out_dtype=torch.float32) * scale
                m_new = torch.maximum(m_i, torch.amax(scores, 1))
"""
_MASKED_SCORES = """\
                scores = hl.dot(qt, k, out_dtype=torch.float32) * scale
                kv_full = tile_p.begin * page_size + hl.arange(block_n)
                scores = torch.where(
                    kv_full[None, :] < full_pages * page_size,
                    scores,
                    float("-inf"),
                )
                m_new = torch.maximum(m_i, torch.amax(scores, 1))
"""
PARTIAL_FULL_TILES = ((_ROUNDED_RANGE, _RANGE), (_SCORES, _MASKED_SCORES))

# The example with its KV head written as an entry below zero, which counts
# from the end of its dim and names the same head: the scalar entry of the
# key and value loads.
KV_HEAD_FROM_THE_END = (
    (
        "kv_head = tile_h.begin // num_queries_per_kv\n",
        "kv_head = tile_h.begin // num_queries_per_kv - num_kv_heads\n",
    ),
)

# The example with the size of its block table specialized: a table of one
# element then has a dim of one element, where an unmasked index tensor
# reads the only element whatever it holds.
_SPECIALIZE_HEADS = "    num_heads = hl.specialize(q.size(1))\n"
_SPECIALIZE_TABLE = "    hl.specialize(block_tables_flat.size(0))\n"
TABLE_SIZE_SPECIALIZED = ((_SPECIALIZE_HEADS, _SPECIALIZE_HEADS + _SPECIALIZE_TABLE),)
# ... and with the number of pages of its two caches specialized: the page
# dim of a pool of one page has one element.
_SPECIALIZE_POOL = (
    "    hl.specialize(key_cache.size(0))\n    hl.specialize(value_cache.size(0))\n"
)
POOL_SIZE_SPECIALIZED = ((_SPECIALIZE_HEADS, _SPECIALIZE_HEADS + _SPECIALIZE_POOL),)


def one_element_table_batch(
    *,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    dtype: torch.dtype = torch.bfloat16,
    device: torch.device | str = "cpu",
) -> tuple[tuple[object, ...], ...]:
    """A sequence of two pages (0 and 1) and four query tokens, as the
    arguments of the example's ``paged_attention`` with three block tables:
    the view of the table's first element, a table that names page 0 twice,
    and the table itself."""
    args = paged_batch(
        [4],
        [20],
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        dtype=dtype,
        device=device,
    )
    table = args[3]
    assert isinstance(table, torch.Tensor) and table.tolist() == [[0, 1]]
    return (
        (*args[:3], table[:, :1], *args[4:]),
        (*args[:3], torch.zeros_like(table), *args[4:]),
        args,
    )


def one_page_pool_batch(
    *,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    dtype: torch.dtype = torch.bfloat16,
    device: torch.device | str = "cpu",
) -> tuple[tuple[object, ...], ...]:
    """The sequence of ``one_element_table_batch`` with its two caches as
    views of their first page: with the block table as it is (pages 0 and
    1), with a table that names page 0 twice, and the whole caches."""
    _one, _full, args = one_element_table_batch(
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        dtype=dtype,
        device=device,
    )
    keys, values, table = args[1], args[2], args[3]
    assert isinstance(keys, torch.Tensor) and isinstance(values, torch.Tensor)
    assert isinstance(table, torch.Tensor)
    return (
        (args[0], keys[:1], values[:1], *args[3:]),
        (args[0], keys[:1], values[:1], torch.zeros_like(table), *args[4:]),
        args,
    )


def shared_page_batch(
    query_lens: Sequence[int],
    seq_lens: Sequence[int],
    *,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    dtype: torch.dtype = torch.bfloat16,
    device: torch.device | str = "cpu",
) -> tuple[object, ...]:
    """``paged_batch`` with every sequence (of at most a page) over the one
    page of a pool of one page."""
    args = paged_batch(
        query_lens,
        seq_lens,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        dtype=dtype,
        device=device,
    )
    keys, values, table = args[1], args[2], args[3]
    assert isinstance(keys, torch.Tensor) and isinstance(values, torch.Tensor)
    assert isinstance(table, torch.Tensor) and table.size(1) == 1
    return (
        args[0],
        keys[:1].clone(),
        values[:1].clone(),
        torch.zeros_like(table),
        *args[4:],
    )


def fused_projection_query(
    args: tuple[object, ...], num_kv_heads: int
) -> tuple[object, ...]:
    """``args`` (``paged_batch``) with the same queries as the query part of
    a fused query-key-value projection,
    ``qkv.split(...)[0].view(-1, num_heads, head_dim)``: a view whose token
    stride is ``(num_heads + 2 * num_kv_heads) * head_dim`` (for more than
    one token).  The key and value parts hold NaN, so a read of a query row
    at another token stride reaches the output."""
    q = args[0]
    assert isinstance(q, torch.Tensor)
    tokens, num_heads, head_dim = q.shape
    width = (num_heads + 2 * num_kv_heads) * head_dim
    qkv = torch.full((tokens, width), float("nan"), dtype=q.dtype, device=q.device)
    query = qkv[:, : num_heads * head_dim].view(-1, num_heads, head_dim)
    query.copy_(q)
    return (query, *args[1:])


def limited_attention(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, limit: torch.Tensor
) -> torch.Tensor:
    """Dense online-softmax attention under a per-batch key limit: batch
    ``b`` attends the keys below ``limit[b]``."""
    batch, seq, dim = q.size(0), q.size(1), q.size(2)
    out = torch.empty([batch, seq, dim], dtype=q.dtype, device=q.device)
    scale = math.log2(math.e) / math.sqrt(dim)
    for tb, tm in hl.tile([batch, seq], block_size=[1, None]):
        maximum = hl.full([tm], float("-inf"), dtype=torch.float32)
        denominator = hl.zeros([tm], dtype=torch.float32)
        accumulator = hl.zeros([tm, dim], dtype=torch.float32)
        query = q[tb.begin, tm, :]
        bound = limit[tb.begin]
        for tn in hl.tile(seq):
            score = hl.dot(query, k[tb.begin, tn, :].T) * scale
            score = torch.where(tn.index[None, :] < bound, score, float("-inf"))
            next_max = torch.maximum(maximum, torch.amax(score, dim=-1))
            probability = torch.exp2(score - next_max[:, None])
            alpha = torch.exp2(maximum - next_max)
            denominator = denominator * alpha + probability.sum(-1)
            accumulator = hl.dot(
                probability.to(v.dtype),
                v[tb.begin, tn, :],
                acc=accumulator * alpha[:, None],
            )
            maximum = next_max
        out[tb.begin, tm, :] = (accumulator / denominator[:, None]).to(q.dtype)
    return out


def basis_attention(q: torch.Tensor, k: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """Online softmax over groups of keys ``k[g]``, every group weighting
    the one value tile ``w``: the weights' dot reads a tile staged once
    ahead of the loop, and no tile of the loop's ring."""
    rows, dim = q.size(0), q.size(1)
    out = torch.empty([rows, dim], dtype=q.dtype, device=q.device)
    scale = math.log2(math.e) / math.sqrt(dim)
    for tm in hl.tile(rows):
        maximum = hl.full([tm], float("-inf"), dtype=torch.float32)
        denominator = hl.zeros([tm], dtype=torch.float32)
        accumulator = hl.zeros([tm, dim], dtype=torch.float32)
        query = q[tm, :]
        for tg in hl.tile(k.size(0), block_size=1):
            score = hl.dot(query, k[tg.begin, :, :].T) * scale
            next_max = torch.maximum(maximum, torch.amax(score, dim=-1))
            probability = torch.exp2(score - next_max[:, None])
            alpha = torch.exp2(maximum - next_max)
            denominator = denominator * alpha + probability.sum(-1)
            accumulator = hl.dot(
                probability.to(w.dtype), w[:, :], acc=accumulator * alpha[:, None]
            )
            maximum = next_max
        out[tm, :] = (accumulator / denominator[:, None]).to(q.dtype)
    return out


def limited_attention_reference(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, limit: torch.Tensor
) -> torch.Tensor:
    scores = torch.einsum("bmd,bnd->bmn", q.float(), k.float()) / math.sqrt(q.size(2))
    keys = torch.arange(k.size(1), device=q.device)
    scores = scores.masked_fill(keys[None, None, :] >= limit[:, None, None], -math.inf)
    return torch.einsum("bmn,bnd->bmd", scores.softmax(-1), v.float())
