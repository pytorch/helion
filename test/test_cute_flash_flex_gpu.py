"""GPU tests of the FlexAttention envelope on the CuTe fa4 pair body.

The example kernel (``examples/flex_attention.py``) goes through the flex
matcher, the hook renderer and the list-walk emitter. Expectations:

* a dense BlockMask with the noop mask is bitwise the dense fa4 kernel at
  the same pinned config and walk order;
* a causal BlockMask with the causal ``mask_mod`` is bitwise the causal plan
  with the single-application mask (store-back) and the descending split;
* against ``torch.nn.attention.flex_attention`` (fp32 reference) within bf16
  tolerance: rows with no visible key (output 0, LSE ``-inf``), ``M != N``,
  ``M % 256 == 128``, ``N % 128 == 64``, one KV block (the trivial walk),
  grouped-query heads, a score mod with a table gather, a (256, 128) mask;
* a random table mask with empty rows, pairs and heads launched repeatedly
  (the statistics handoff under contention) gives stable output;
* the persistent list walk (host-sorted longest-first item order) is bitwise
  the one-item-per-CTA grid and follows in-place table rewrites;
* a kernel that also stores the running row max (FlexAttention's
  ``max_scores``) matches torch's in every schedule hosting the store.
"""

from __future__ import annotations

import functools
import math
import os
from pathlib import Path
import re
import subprocess
import sys
from typing import TYPE_CHECKING
from typing import Any
from unittest.mock import patch

import pytest
import torch

pytest.importorskip("cutlass")
pytest.importorskip("cutlass.cute")
from torch.nn.attention.flex_attention import AuxRequest
from torch.nn.attention.flex_attention import create_block_mask
from torch.nn.attention.flex_attention import flex_attention as torch_flex
from torch.nn.attention.flex_attention import noop_mask

import helion
from helion._compiler.cute import cute_flash
from helion._compiler.cute.autotune.flash_surface import _resolve_cute_flash_config
from helion._testing import DEVICE
from helion._testing import EXAMPLES_DIR
from helion._testing import import_path
from helion._testing import onlyBackends
from helion._testing import skipIfNotCUDA
from helion._testing.cute_flash import compile_and_source
import helion.language as hl
from helion.runtime.cute import flash_flex
from helion.runtime.kernel import Kernel

if TYPE_CHECKING:
    from collections.abc import Callable

    from helion.runtime.kernel import BoundKernel

# The pruned-interval campaign structure the flex seeds carry.
PAIR_BODY: dict[str, object] = {
    cute_flash.FLASH_PIPELINE_FAMILY_KEY: "fa4",
    cute_flash.FLASH_EXP2_PACKET_KEY: "8x2",
    cute_flash.FLASH_E2E_SCHEDULE_KEY: "16/8",
    cute_flash.FLASH_S_LOAD_REP_KEY: 16,
    cute_flash.FLASH_P_STORE_REP_KEY: 16,
    cute_flash.FLASH_DISC_PIPE_KEY: 2,
    cute_flash.FLASH_SPLIT_P_ARRIVE_KEY: True,
    cute_flash.FLASH_EPI_TMA_KEY: True,
    cute_flash.FLASH_PERSISTENT_KEY: False,
    cute_flash.FLASH_STAT_TRANSPORT_KEY: "ring2",
    cute_flash.FLASH_SOFTMAX_DISC_KEY: True,
    # The seeded default splits a small grid's KV walk over several CTAs
    # (``cute_flash_kv_split``, 4 for most of these shapes); the pinned
    # bodies keep the one-CTA walk, ``test_split_kv_walk_matches_the_unsplit_kernel``
    # covers the splits.
    cute_flash.FLASH_KV_SPLIT_KEY: 1,
}
PAIR_DESC: dict[str, object] = {
    **PAIR_BODY,
    cute_flash.FLASH_CAUSAL_KV_ORDER_KEY: "descending",
}
# The staged-store body with 32-column chunks and the ascending walk.
STAGED_ASC: dict[str, object] = {
    **PAIR_BODY,
    cute_flash.FLASH_CAUSAL_KV_ORDER_KEY: "ascending",
    cute_flash.FLASH_EPI_TMA_KEY: False,
    cute_flash.FLASH_EPI_STG_KEY: True,
    cute_flash.FLASH_S_LOAD_REP_KEY: 32,
}


def _cute_kernel(kernel: Kernel) -> Kernel:
    return Kernel(
        kernel.fn, settings=kernel.settings.copy(backend="cute", autotune_effort="none")
    )


def _fresh_flex_kernel() -> Kernel:
    """A flex example kernel with empty bind and compile caches."""
    module = import_path(EXAMPLES_DIR / "flex_attention.py")
    return _cute_kernel(module.helion_flex_attention_kernel)


@functools.cache
def _flex_kernel() -> Kernel:
    """The module's one flex kernel: its bound kernels are keyed by the
    arguments' specialization (shapes, dtypes, the hooks' code and closure
    layout), so tests sharing a shape and a hook share one bind, and
    ``_compile_flex`` compiles each (bind, config) once per process."""
    return _fresh_flex_kernel()


def _flex_args(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    score_mod: Callable[..., Any],
    block_mask: Any,
    *,
    mask_mod: Callable[..., Any] | None = None,
    enable_gqa: bool = False,
) -> tuple[Any, ...]:
    """The kernel arguments the example wrapper builds (both lists always)."""
    full_num = block_mask.full_kv_num_blocks
    full_idx = block_mask.full_kv_indices
    if full_num is None or full_idx is None:
        full_num = torch.zeros_like(block_mask.kv_num_blocks)
        full_idx = torch.zeros_like(block_mask.kv_indices)
    return (
        q,
        k,
        v,
        score_mod,
        block_mask.kv_num_blocks,
        block_mask.kv_indices,
        full_num,
        full_idx,
        block_mask.mask_mod if mask_mod is None else mask_mod,
        block_mask.BLOCK_SIZE[0],
        block_mask.BLOCK_SIZE[1],
        1.0 / math.sqrt(q.size(-1)),
        enable_gqa,
    )


def _bind_flex(
    args: tuple[Any, ...],
    overrides: dict[str, object] | None,
    *,
    kernel: Kernel | None = None,
) -> tuple[BoundKernel, helion.Config, cute_flash.FlashAttentionConfig]:
    """Bind the flex kernel and resolve the default config plus ``overrides``,
    asserting the surface is the flex plan category and the body the walk.
    ``kernel`` (a fresh one) bypasses the module's shared kernel for a render
    that depends on more than the arguments and the config (the environment)."""
    bound = (_flex_kernel() if kernel is None else kernel).bind(args)
    spec = bound.config_spec
    assert spec.cute_flash_search_enabled
    assert spec._cute_flash_score_modifier_kinds == ("flex",)
    requested = {**spec.default_config().config, **(overrides or {})}
    normalized = bound._normalized_config_copy(helion.Config(**requested))
    resolved = _resolve_cute_flash_config(spec, normalized.config)
    assert resolved.pipeline_family == "fa4"
    # (The list walk is persistent by default; an override pins either way.)
    assert resolved.persistent == bool(requested[cute_flash.FLASH_PERSISTENT_KEY])
    return bound, normalized, resolved


def _render_flex(
    args: tuple[Any, ...], overrides: dict[str, object] | None
) -> tuple[cute_flash.FlashAttentionConfig, str]:
    """The resolved config and the source of the flex kernel at the default
    config plus ``overrides``, without compiling it."""
    bound, normalized, resolved = _bind_flex(args, overrides)
    code = bound.to_code(normalized)
    assert "flash_flex_status" in code
    return resolved, code


def _compile_flex(
    args: tuple[Any, ...],
    overrides: dict[str, object] | None,
    *,
    expect_in_code: str | None = None,
    kernel: Kernel | None = None,
) -> tuple[Any, cute_flash.FlashAttentionConfig]:
    """Compile the flex kernel at the default config plus ``overrides`` (see
    ``_bind_flex``). ``BoundKernel.compile_config`` memoizes per normalized
    config, so a second request for the same (bind, config) returns the first
    compile; its source is read back from the compile's own render
    (``get_cached_path``) rather than rendered again."""
    bound, normalized, resolved = _bind_flex(args, overrides, kernel=kernel)
    fn, code = compile_and_source(bound, normalized)
    assert "flash_flex_status" in code
    if expect_in_code is not None:
        assert expect_in_code in code
    return fn, resolved


def _run_flex(
    args: tuple[Any, ...], overrides: dict[str, object] | None = None
) -> tuple[torch.Tensor, torch.Tensor]:
    fn, _ = _compile_flex(args, overrides)
    out, lse = fn(*args)
    torch.cuda.synchronize()
    return out, lse


def _reference(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    score_mod: Callable[..., Any] | None,
    block_mask: Any,
    *,
    enable_gqa: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    out, lse = torch_flex(
        q.float(),
        k.float(),
        v.float(),
        score_mod=score_mod,
        block_mask=block_mask,
        scale=1.0 / math.sqrt(q.size(-1)),
        enable_gqa=enable_gqa,
        return_lse=True,
    )
    return out, lse


def _assert_close_to_reference(
    out: torch.Tensor, lse: torch.Tensor, out_ref: torch.Tensor, lse_ref: torch.Tensor
) -> None:
    torch.testing.assert_close(out.float(), out_ref, atol=3e-2, rtol=2e-2)
    finite = torch.isfinite(lse_ref)
    torch.testing.assert_close(lse[finite].float(), lse_ref[finite], atol=2e-2, rtol=0)
    empty = ~finite
    if empty.any():
        # A row with no visible key: output 0 and LSE -inf (flex semantics).
        assert torch.all(out[empty] == 0)
        assert torch.all(lse[empty] == float("-inf"))


def _qkv(
    batch: int,
    heads: int,
    q_seq: int,
    kv_seq: int,
    *,
    kv_heads: int | None = None,
    dtype: torch.dtype = torch.bfloat16,
    head_dim: int = 64,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    torch.manual_seed(0)
    kv_heads = heads if kv_heads is None else kv_heads
    q = torch.randn(batch, heads, q_seq, head_dim, dtype=dtype, device=DEVICE)
    k = torch.randn(batch, kv_heads, kv_seq, head_dim, dtype=dtype, device=DEVICE)
    v = torch.randn(batch, kv_heads, kv_seq, head_dim, dtype=dtype, device=DEVICE)
    return q, k, v


def _identity(score: Any, b: Any, h: Any, q_idx: Any, kv_idx: Any) -> Any:
    return score


def _causal(b: Any, h: Any, q_idx: Any, kv_idx: Any) -> Any:
    return q_idx >= kv_idx


def _sliding(b: Any, h: Any, q_idx: Any, kv_idx: Any) -> Any:
    return (q_idx >= kv_idx) & (q_idx - kv_idx <= 384)


def _empty_rows(b: Any, h: Any, q_idx: Any, kv_idx: Any) -> Any:
    # Every fourth 128-row block sees no key at all.
    return ((q_idx // 128) % 4 != 1) & (q_idx >= kv_idx)


def _band(b: Any, h: Any, q_idx: Any, kv_idx: Any) -> Any:
    return (kv_idx <= q_idx + 300) & (kv_idx + 700 >= q_idx)


@skipIfNotCUDA()
@pytest.mark.parametrize("order", ["descending", "ascending"])
def test_dense_blockmask_is_bitwise_the_dense_fa4_kernel(order: str) -> None:
    batch, heads, seq = 2, 4, 2048
    q, k, v = _qkv(batch, heads, seq, seq)
    block_mask = create_block_mask(
        noop_mask, batch, heads, seq, seq, device=DEVICE, BLOCK_SIZE=(128, 128)
    )
    args = _flex_args(q, k, v, _identity, block_mask)
    out, lse = _run_flex(
        args, {**PAIR_BODY, cute_flash.FLASH_CAUSAL_KV_ORDER_KEY: order}
    )
    dense = _cute_kernel(import_path(EXAMPLES_DIR / "attention.py").attention)
    dense_bound = dense.bind((q, k, v))
    dense_cfg = dense_bound._normalized_config_copy(
        helion.Config(
            **{
                **dense_bound.config_spec.default_config().config,
                **PAIR_BODY,
                cute_flash.FLASH_KV_ORDER_KEY: order,
            }
        )
    )
    out_dense, lse_dense = dense_bound.compile_config(dense_cfg)(q, k, v)
    torch.cuda.synchronize()
    assert torch.equal(out, out_dense.view_as(out))
    # Natural-log LSE against the dense kernel's base-2 LSE.
    torch.testing.assert_close(
        lse.float(), lse_dense.view_as(lse).float() * math.log(2.0), atol=1e-4, rtol=0
    )
    out_ref, lse_ref = _reference(q, k, v, None, block_mask)
    _assert_close_to_reference(out, lse, out_ref, lse_ref)


@skipIfNotCUDA()
def test_causal_blockmask_is_bitwise_the_causal_plan() -> None:
    batch, heads, seq = 2, 4, 2048
    q, k, v = _qkv(batch, heads, seq, seq)
    block_mask = create_block_mask(
        _causal, batch, heads, seq, seq, device=DEVICE, BLOCK_SIZE=(128, 128)
    )
    args = _flex_args(q, k, v, _identity, block_mask)
    out, lse = _run_flex(args, PAIR_DESC)
    out_ref, lse_ref = _reference(q, k, v, None, block_mask)
    _assert_close_to_reference(out, lse, out_ref, lse_ref)
    causal = _cute_kernel(import_path(EXAMPLES_DIR / "attention.py").causal_attention)
    causal_bound = causal.bind((q, k, v))
    causal_cfg = causal_bound._normalized_config_copy(
        helion.Config(
            **{
                **causal_bound.config_spec.default_config().config,
                **PAIR_DESC,
                cute_flash.FLASH_CAUSAL_LOOP_SPLIT_KEY: True,
                cute_flash.FLASH_CAUSAL_MASK_STOREBACK_KEY: True,
                cute_flash.FLASH_CAUSAL_SKIP_DEAD_TILE_KEY: False,
                cute_flash.FLASH_CAUSAL_STAGGER_KEY: False,
            }
        )
    )
    resolved = _resolve_cute_flash_config(causal_bound.config_spec, causal_cfg.config)
    assert resolved.causal_mask_storeback and resolved.causal_loop_split
    out_causal, _ = causal_bound.compile_config(causal_cfg)(q, k, v)
    torch.cuda.synchronize()
    assert torch.equal(out, out_causal.view_as(out))


_REFERENCE_CASES = {
    # name: (M, N, mask, heads, kv_heads, block sizes)
    "empty_rows": (2048, 2048, _empty_rows, 4, None, (128, 128)),
    "m_smaller": (1024, 2048, _band, 4, None, (128, 128)),
    "kv_smaller": (2048, 1024, _band, 4, None, (128, 128)),
    "ragged_m": (2048 + 128, 2048 + 128, _causal, 4, None, (128, 128)),
    "ragged_n": (2048, 2048 + 64, _band, 4, None, (128, 128)),
    "one_kv_block": (512, 128, _sliding, 4, None, (128, 128)),
    "gqa": (2048, 2048, _causal, 8, 2, (128, 128)),
    "q256": (2048 + 128, 2048 + 128, _causal, 4, None, (256, 128)),
}
_REFERENCE_BODIES: dict[str, dict[str, object] | None] = {
    "default": None,
    "pair_desc": PAIR_DESC,
    "staged_asc": STAGED_ASC,
}
# Every table geometry on the seeded (persistent, split-KV) walk; the pinned
# bodies (the descending TMA-epilogue pair body at 16 columns, the ascending
# staged-store body at 32) on the geometries that reach into the body: a
# ragged query length (the epilogue's live-row guard), a half KV tile (the
# chunk-level column mask), one KV block (the trivial walk in each order),
# empty rows (zeros and -inf through each epilogue); the 256-row tables on
# the TMA body and grouped heads on the staged body as one more check of
# the walk-level features on a pinned body.  M != N is table geometry alone.
_REFERENCE_GRID = [
    *(("default", case) for case in sorted(_REFERENCE_CASES)),
    *(
        ("pair_desc", case)
        for case in ("empty_rows", "one_kv_block", "q256", "ragged_m", "ragged_n")
    ),
    *(
        ("staged_asc", case)
        for case in ("empty_rows", "gqa", "one_kv_block", "ragged_m", "ragged_n")
    ),
]


@skipIfNotCUDA()
@pytest.mark.parametrize(
    ("body", "case"), _REFERENCE_GRID, ids=["-".join(row) for row in _REFERENCE_GRID]
)
def test_flex_matches_torch_flex_attention(body: str, case: str) -> None:
    overrides = _REFERENCE_BODIES[body]
    q_seq, kv_seq, mask, heads, kv_heads, block_sizes = _REFERENCE_CASES[case]
    batch = 2
    enable_gqa = kv_heads is not None
    q, k, v = _qkv(batch, heads, q_seq, kv_seq, kv_heads=kv_heads)
    block_mask = create_block_mask(
        mask, batch, heads, q_seq, kv_seq, device=DEVICE, BLOCK_SIZE=block_sizes
    )
    args = _flex_args(q, k, v, _identity, block_mask, enable_gqa=enable_gqa)
    out, lse = _run_flex(args, overrides)
    out_ref, lse_ref = _reference(q, k, v, None, block_mask, enable_gqa=enable_gqa)
    _assert_close_to_reference(out, lse, out_ref, lse_ref)


@skipIfNotCUDA()
def test_score_mod_with_a_table_gather() -> None:
    batch, heads, seq = 2, 4, 2048
    q, k, v = _qkv(batch, heads, seq, seq)
    torch.manual_seed(1)
    table = torch.randn(2 * seq, device=DEVICE)
    offset = seq

    def score_mod(score: Any, b: Any, h: Any, q_idx: Any, kv_idx: Any) -> Any:
        return score + hl.load(table, [kv_idx - q_idx + offset])

    def score_ref(score: Any, b: Any, h: Any, q_idx: Any, kv_idx: Any) -> Any:
        return score + table[kv_idx - q_idx + offset]

    block_mask = create_block_mask(
        _causal, batch, heads, seq, seq, device=DEVICE, BLOCK_SIZE=(128, 128)
    )
    args = _flex_args(q, k, v, score_mod, block_mask)
    out_ref, lse_ref = _reference(q, k, v, score_ref, block_mask)
    for overrides in (None, PAIR_DESC):
        out, lse = _run_flex(args, overrides)
        _assert_close_to_reference(out, lse, out_ref, lse_ref)


@skipIfNotCUDA()
@pytest.mark.parametrize(
    "overrides", [PAIR_DESC, STAGED_ASC], ids=["pair_desc", "staged_asc"]
)
def test_aux_smem_staging_is_bitwise_the_global_gather(
    overrides: dict[str, object],
) -> None:
    """``cute_flash_flex_aux_smem``: a data-dependent gather
    (``bias[h, idx[b, q, kv]]``, the graphormer-spatial shape of score_mod
    with out-of-range indices) read from the shared-memory copy through the
    sentinel select gives the same output and LSE as the clamped global
    gather, at 16- and 32-column chunks; both match torch (where
    out-of-range indices read 0, the ``hl.load`` convention)."""
    batch, heads, seq = 2, 4, 1024
    q, k, v = _qkv(batch, heads, seq, seq)
    torch.manual_seed(2)
    idx = torch.randint(-1, 9, (batch, seq, seq), device=DEVICE, dtype=torch.int32)
    bias = torch.randn(heads, 7, device=DEVICE)

    def score_mod(score: Any, b: Any, h: Any, q_idx: Any, kv_idx: Any) -> Any:
        return score + hl.load(bias, [h, hl.load(idx, [b, q_idx, kv_idx])])

    def score_ref(score: Any, b: Any, h: Any, q_idx: Any, kv_idx: Any) -> Any:
        i = idx[b, q_idx, kv_idx]
        ok = (i >= 0) & (i < 7)
        return score + torch.where(ok, bias[h, i.clamp(0, 6)], 0.0)

    block_mask = create_block_mask(
        _band, batch, heads, seq, seq, device=DEVICE, BLOCK_SIZE=(128, 128)
    )
    args = _flex_args(q, k, v, score_mod, block_mask)
    results: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    for budget in (0, 4096):
        fn, resolved = _compile_flex(
            args, {**overrides, cute_flash.FLASH_FLEX_AUX_SMEM_KEY: budget}
        )
        assert resolved.flex_aux_smem == budget
        out, lse = fn(*args)
        torch.cuda.synchronize()
        results[budget] = (out, lse)
    out, lse = results[4096]
    assert torch.equal(out, results[0][0])
    assert torch.equal(lse, results[0][1])
    out_ref, lse_ref = _reference(q, k, v, score_ref, block_mask)
    _assert_close_to_reference(out, lse, out_ref, lse_ref)


@skipIfNotCUDA()
@pytest.mark.parametrize(
    "overrides", [PAIR_DESC, STAGED_ASC], ids=["pair_desc", "staged_asc"]
)
def test_strided_table_runs_match_torch(overrides: dict[str, object]) -> None:
    """The strided-run form: ``types[b, q, kv, n]`` (int32, three literal
    trailing indices sharing one run per four-lane group) feeding gathers
    from a staged table (budget 4096), the graphormer-edge score_mod shape."""
    batch, heads, seq = 2, 4, 1024
    q, k, v = _qkv(batch, heads, seq, seq)
    torch.manual_seed(3)
    types = torch.randint(0, 8, (batch, seq, seq, 3), device=DEVICE, dtype=torch.int32)
    lengths = torch.randint(0, 4, (batch, seq, seq), device=DEVICE, dtype=torch.int32)
    table = torch.randn(heads, 24, device=DEVICE)

    def score_mod(score: Any, b: Any, h: Any, q_idx: Any, kv_idx: Any) -> Any:
        length = hl.load(lengths, [b, q_idx, kv_idx])
        total = torch.zeros_like(score)
        for n in range(3):
            et = hl.load(types, [b, q_idx, kv_idx, n])
            c = hl.load(table, [h, et + n * 8])
            total = total + torch.where(length > n, c, 0.0)
        return score + total / torch.clamp(length, min=1).to(torch.float32)

    def score_ref(score: Any, b: Any, h: Any, q_idx: Any, kv_idx: Any) -> Any:
        length = lengths[b, q_idx, kv_idx]
        total = torch.zeros_like(score)
        for n in range(3):
            c = table[h, types[b, q_idx, kv_idx, n] + n * 8]
            total = total + torch.where(length > n, c, 0.0)
        return score + total / torch.clamp(length, min=1).to(torch.float32)

    block_mask = create_block_mask(
        _causal, batch, heads, seq, seq, device=DEVICE, BLOCK_SIZE=(128, 128)
    )
    args = _flex_args(q, k, v, score_mod, block_mask)
    out_ref, lse_ref = _reference(q, k, v, score_ref, block_mask)
    fn, resolved = _compile_flex(
        args, {**overrides, cute_flash.FLASH_FLEX_AUX_SMEM_KEY: 4096}
    )
    assert resolved.flex_aux_smem == 4096
    out, lse = fn(*args)
    torch.cuda.synchronize()
    _assert_close_to_reference(out, lse, out_ref, lse_ref)


@functools.cache
def _edge_like_score_args() -> tuple[Any, ...]:
    """Flex arguments with the graphormer-edge shape of score_mod over the band
    mask: a strided int32 row-table run (``types``, three reads per element),
    a row-table vector (``lengths``) and a gathered bias table.  One instance
    per process: the tests of this hook's prefetch and cooperative loads
    compare against the same per-lane in-chunk kernel, which they then share
    through ``_compile_flex``."""
    batch, heads, seq = 2, 4, 1024
    q, k, v = _qkv(batch, heads, seq, seq)
    torch.manual_seed(4)
    types = torch.randint(0, 8, (batch, seq, seq, 3), device=DEVICE, dtype=torch.int32)
    lengths = torch.randint(0, 4, (batch, seq, seq), device=DEVICE, dtype=torch.int32)
    table = torch.randn(heads, 24, device=DEVICE)

    def score_mod(score: Any, b: Any, h: Any, q_idx: Any, kv_idx: Any) -> Any:
        length = hl.load(lengths, [b, q_idx, kv_idx])
        total = torch.zeros_like(score)
        for n in range(3):
            et = hl.load(types, [b, q_idx, kv_idx, n])
            c = hl.load(table, [h, et + n * 8])
            total = total + torch.where(length > n, c, 0.0)
        return score + total / torch.clamp(length, min=1).to(torch.float32)

    block_mask = create_block_mask(
        _band, batch, heads, seq, seq, device=DEVICE, BLOCK_SIZE=(128, 128)
    )
    return _flex_args(q, k, v, score_mod, block_mask)


@functools.cache
def _spatial_score_args() -> tuple[Any, ...]:
    """Flex arguments with the graphormer-spatial shape of score_mod over the
    band mask: one int32 row-table vector feeding a gathered bias table (one
    instance per process, as ``_edge_like_score_args``)."""
    batch, heads, seq = 2, 4, 1024
    q, k, v = _qkv(batch, heads, seq, seq)
    torch.manual_seed(4)
    dist = torch.randint(0, 7, (batch, seq, seq), device=DEVICE, dtype=torch.int32)
    bias = torch.randn(heads, 7, device=DEVICE)

    def spatial_mod(score: Any, b: Any, h: Any, q_idx: Any, kv_idx: Any) -> Any:
        return score + hl.load(bias, [h, hl.load(dist, [b, q_idx, kv_idx])])

    block_mask = create_block_mask(
        _band, batch, heads, seq, seq, device=DEVICE, BLOCK_SIZE=(128, 128)
    )
    return _flex_args(q, k, v, spatial_mod, block_mask)


# Each case below compiles two or three fa4 kernels, which runs past the
# suite's 60 s per-test timeout under CI's eight xdist workers on one B200.
_MULTI_COMPILE_TIMEOUT = pytest.mark.timeout(300)

# The prefetch and coalescing budgets below assume the unrolled PASS1 chunk
# loop: the rolled loop (``cute_flash_flex_rolled_chunks``, on by default for
# the edge-like hook's size) has no register prefetch ring.
UNROLLED: dict[str, object] = {cute_flash.FLASH_FLEX_ROLLED_CHUNKS_KEY: False}


def _edge_like_per_lane_reference(
    overrides: dict[str, object],
) -> tuple[torch.Tensor, torch.Tensor]:
    """The output and LSE of the graphormer-edge hook's unrolled per-lane
    in-chunk kernel (no prefetch, no cooperative load) on ``overrides``.
    Each edge-like kernel takes ~20 s to compile, so the prefetch and
    cooperative cases compare against this one kernel, compiled once per
    process by ``_compile_flex``."""
    args = _edge_like_score_args()
    fn, resolved = _compile_flex(
        args,
        {
            **overrides,
            **UNROLLED,
            cute_flash.FLASH_FLEX_PREFETCH_KEY: 0,
            cute_flash.FLASH_FLEX_COALESCE_KEY: 0,
        },
    )
    assert resolved.flex_prefetch == 0 and resolved.flex_coalesce == 0
    out, lse = fn(*args)
    torch.cuda.synchronize()
    return out, lse


@skipIfNotCUDA()
@onlyBackends(["cute"])
@pytest.mark.slow  # two ~20 s compiles of the edge-like hook per case
@_MULTI_COMPILE_TIMEOUT
@pytest.mark.parametrize("budget", [32, 128])
@pytest.mark.parametrize(
    "overrides", [PAIR_DESC, STAGED_ASC], ids=["pair_desc", "staged_asc"]
)
def test_next_chunk_table_prefetch_is_bitwise_the_in_chunk_loads(
    overrides: dict[str, object], budget: int
) -> None:
    """``cute_flash_flex_prefetch``: the row-table vector and the shared
    strided run issued ahead (budgets 32: the vector one chunk ahead, and
    128: both one ahead at 32 columns, two ahead at 16) give the same
    output and LSE as the in-chunk loads, on partial and full tiles; the
    body is pinned unrolled (``UNROLLED``)."""
    args = _edge_like_score_args()
    out_ref, lse_ref = _edge_like_per_lane_reference(overrides)
    # Coalescing off, as on the reference: a coalesced run is streamed, not
    # prefetched, so the budget would otherwise be inert.
    fn, resolved = _compile_flex(
        args,
        {
            **overrides,
            **UNROLLED,
            cute_flash.FLASH_FLEX_PREFETCH_KEY: budget,
            cute_flash.FLASH_FLEX_COALESCE_KEY: 0,
        },
    )
    assert resolved.flex_prefetch == budget and resolved.flex_coalesce == 0
    out, lse = fn(*args)
    torch.cuda.synchronize()
    assert torch.equal(out, out_ref)
    assert torch.equal(lse, lse_ref)


@skipIfNotCUDA()
@_MULTI_COMPILE_TIMEOUT
@pytest.mark.parametrize(
    "overrides", [PAIR_DESC, STAGED_ASC], ids=["pair_desc", "staged_asc"]
)
def test_deep_table_prefetch_lead_is_bitwise_the_in_chunk_loads(
    overrides: dict[str, object],
) -> None:
    """A single-vector score_mod at budget 128 runs three (32 columns) /
    seven (16 columns) chunks ahead and gives the same output and LSE as
    the in-chunk loads."""
    args = _spatial_score_args()
    deep: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    for budget in (0, 128):
        fn, resolved = _compile_flex(
            args,
            {
                **overrides,
                **UNROLLED,
                cute_flash.FLASH_FLEX_PREFETCH_KEY: budget,
                cute_flash.FLASH_FLEX_COALESCE_KEY: 0,
            },
        )
        assert resolved.flex_prefetch == budget
        out, lse = fn(*args)
        torch.cuda.synchronize()
        deep[budget] = (out, lse)
    assert torch.equal(deep[128][0], deep[0][0])
    assert torch.equal(deep[128][1], deep[0][1])


# The TMA-epilogue pair body with 32-column chunks and the output staged in
# the dead Q stages: the only 32-column body whose shared memory holds the
# cooperative staging of the graphormer-edge pair (136 KB).
WIDE_OVER_Q: dict[str, object] = {
    **PAIR_DESC,
    cute_flash.FLASH_S_LOAD_REP_KEY: 32,
    cute_flash.FLASH_O_OVER_Q_KEY: True,
}


@skipIfNotCUDA()
@onlyBackends(["cute"])
@pytest.mark.slow  # two ~20 s compiles of the edge-like hook per case
@_MULTI_COMPILE_TIMEOUT
@pytest.mark.parametrize(
    ("overrides", "width"),
    [
        (PAIR_DESC, 64),
        (PAIR_DESC, 32),
        (WIDE_OVER_Q, 128),
        (WIDE_OVER_Q, 64),
        (WIDE_OVER_Q, 32),
    ],
    ids=[
        "pair_desc_16-64",
        "pair_desc_16-32",
        "over_q_32-128",
        "over_q_32-64",
        "over_q_32-32",
    ],
)
def test_cooperative_table_loads_are_bitwise_the_per_lane_vectors(
    overrides: dict[str, object], width: int
) -> None:
    """``cute_flash_flex_coalesce``: the row-table runs fetched
    warp-cooperatively (whole lines of 4 / 8 / 16 rows per request at 128 /
    64 / 32 bytes per row) and staged through the warp's shared-memory
    buffer give the same output and LSE as the per-lane vectors, on partial
    and full tiles; at 16-column chunks the 64-byte spans cap the request at
    64, so the pair_desc body offers no 128.  The body is pinned unrolled
    (``UNROLLED``, the loop the cooperative stream runs in).  The ring
    prefetch is not a second axis here: runs the cooperative stream carries
    are not register-prefetched (``_prefetch_plan``), so every load of this
    hook being such a run, a prefetch budget renders the same source."""
    args = _edge_like_score_args()
    out_ref, lse_ref = _edge_like_per_lane_reference(overrides)
    fn, resolved = _compile_flex(
        args, {**overrides, **UNROLLED, cute_flash.FLASH_FLEX_COALESCE_KEY: width}
    )
    assert resolved.flex_coalesce == width, (width, resolved.flex_coalesce)
    out, lse = fn(*args)
    torch.cuda.synchronize()
    assert torch.equal(out, out_ref)
    assert torch.equal(lse, lse_ref)


@skipIfNotCUDA()
@_MULTI_COMPILE_TIMEOUT
@pytest.mark.parametrize(
    ("overrides", "width"),
    [(PAIR_DESC, 64), (WIDE_OVER_Q, 128)],
    ids=["pair_desc_16", "over_q_32"],
)
def test_cooperative_loads_of_the_spatial_vector_table_are_bitwise(
    overrides: dict[str, object], width: int
) -> None:
    """The spatial shape (one int32 vector table, a 36 KB staging at 32
    columns): a 128-byte request resolves to the widest width the body
    offers and gives the same output and LSE as the per-lane vectors."""
    args = _spatial_score_args()
    fn, resolved = _compile_flex(
        args, {**overrides, **UNROLLED, cute_flash.FLASH_FLEX_COALESCE_KEY: 0}
    )
    assert resolved.flex_coalesce == 0
    out_ref, lse_ref = fn(*args)
    torch.cuda.synchronize()
    fn, resolved = _compile_flex(
        args, {**overrides, **UNROLLED, cute_flash.FLASH_FLEX_COALESCE_KEY: 128}
    )
    assert resolved.flex_coalesce == width
    out, lse = fn(*args)
    torch.cuda.synchronize()
    assert torch.equal(out, out_ref)
    assert torch.equal(lse, lse_ref)


def _inside_storage(values: torch.Tensor, offset: int) -> torch.Tensor:
    """``values`` copied into a view starting ``offset`` elements into its
    storage, so its base is only ``offset * itemsize`` bytes past an aligned
    allocation."""
    flat = torch.zeros(
        values.numel() + offset, dtype=values.dtype, device=values.device
    )
    view = flat[offset:].view(values.shape)
    view.copy_(values)
    return view


@skipIfNotCUDA()
@pytest.mark.parametrize(
    ("form", "offset"),
    [
        ("vector", 1),
        ("vector", 4),
        ("window", 1),
        ("coop", 1),
        ("coop", 2),
        ("coop_int16", 1),
    ],
    ids=["vector_2B", "vector_8B", "window_4B", "coop_4B", "coop_8B", "coop_2B"],
)
def test_tables_starting_inside_their_storage(form: str, offset: int) -> None:
    """A score_mod table that is a view starting inside its storage: its base
    is 2, 4 or 8 bytes aligned, not 16.  The launcher passes the pointer
    with that alignment (the compiled kernel is keyed on it) and the hook's
    vector forms -- the per-lane vector of an fp16 column table, the
    diagonal window of an fp32 relative-position table, the warp-cooperative
    copies of an int32 (or int16) row table -- read the table in the pieces
    its base allows (single elements, or two 4-lane halves of an 8-lane fp16
    vector at 8 bytes; 4- or 8-byte ``cp.async.ca`` copies, or below 4 bytes
    loads and shared stores, for the cooperative copies).  They used to
    issue the 16-byte vector (or ``cp.async.cg``) anyway: a misaligned-address
    fault."""
    batch, heads, seq = 1, 2, 256
    overrides: dict[str, object] = {}
    if form.startswith("coop"):
        batch, heads, seq = 2, 4, 1024
        overrides = {
            **WIDE_OVER_Q,
            **UNROLLED,
            cute_flash.FLASH_FLEX_COALESCE_KEY: 128,
        }
    q, k, v = _qkv(batch, heads, seq, seq)
    torch.manual_seed(5)
    if form == "vector":
        table = _inside_storage(
            torch.randn(seq, device=DEVICE, dtype=torch.float16), offset
        )

        def helion_mod(score: Any, b: Any, h: Any, q_idx: Any, kv_idx: Any) -> Any:
            return score + hl.load(table, [kv_idx])

        def ref_mod(score: Any, b: Any, h: Any, q_idx: Any, kv_idx: Any) -> Any:
            return score + table[kv_idx]

        call = "_cute_flex_load_vec("
    elif form == "window":
        table = _inside_storage(torch.randn(2 * seq, device=DEVICE), offset)

        # A literal offset (a closure int would be a host scalar), so the
        # renderer proves the index inside the table: the window form.
        def helion_mod(score: Any, b: Any, h: Any, q_idx: Any, kv_idx: Any) -> Any:
            return score + hl.load(table, [q_idx - kv_idx + 255])

        def ref_mod(score: Any, b: Any, h: Any, q_idx: Any, kv_idx: Any) -> Any:
            return score + table[q_idx - kv_idx + 255]

        call = "_cute_flex_load_window("
    else:
        dtype = torch.int16 if form == "coop_int16" else torch.int32
        dist = _inside_storage(
            torch.randint(0, 7, (batch, seq, seq), device=DEVICE, dtype=dtype),
            offset,
        )
        bias = torch.randn(heads, 7, device=DEVICE)

        def helion_mod(score: Any, b: Any, h: Any, q_idx: Any, kv_idx: Any) -> Any:
            return score + hl.load(bias, [h, hl.load(dist, [b, q_idx, kv_idx])])

        def ref_mod(score: Any, b: Any, h: Any, q_idx: Any, kv_idx: Any) -> Any:
            # (Eager indexes with no int16 tensor.)
            return score + bias[h, dist[b, q_idx, kv_idx].int()]

        call = "_cute_flex_coop_issue("
    block_mask = create_block_mask(
        _causal, batch, heads, seq, seq, device=DEVICE, BLOCK_SIZE=(128, 128)
    )
    args = _flex_args(q, k, v, helion_mod, block_mask)
    fn, _ = _compile_flex(args, overrides, expect_in_code=call)
    out, lse = fn(*args)
    torch.cuda.synchronize()
    out_ref, lse_ref = _reference(q, k, v, ref_mod, block_mask)
    _assert_close_to_reference(out, lse, out_ref, lse_ref)


@skipIfNotCUDA()
@_MULTI_COMPILE_TIMEOUT
@pytest.mark.parametrize(
    ("overrides", "width"),
    [(PAIR_DESC, 64), (WIDE_OVER_Q, 128)],
    ids=["pair_desc_16", "over_q_32"],
)
def test_rolled_chunk_loop_is_bitwise_the_unrolled_kernel(
    overrides: dict[str, object], width: int
) -> None:
    """The rolled PASS1 chunk loop (``cute_flash_flex_rolled_chunks``), with
    and without the cp.async stream, gives the same output and LSE as the
    unrolled per-lane kernel."""
    args = _spatial_score_args()
    fn, resolved = _compile_flex(
        args, {**overrides, **UNROLLED, cute_flash.FLASH_FLEX_COALESCE_KEY: 0}
    )
    assert not resolved.flex_rolled_chunks
    out_ref, lse_ref = fn(*args)
    torch.cuda.synchronize()
    for coalesce in (0, width):
        fn, resolved = _compile_flex(
            args,
            {
                **overrides,
                cute_flash.FLASH_FLEX_COALESCE_KEY: coalesce,
                cute_flash.FLASH_FLEX_ROLLED_CHUNKS_KEY: True,
            },
        )
        assert resolved.flex_rolled_chunks and resolved.flex_prefetch == 0
        assert resolved.flex_coalesce == coalesce
        out, lse = fn(*args)
        torch.cuda.synchronize()
        assert torch.equal(out, out_ref), coalesce
        assert torch.equal(lse, lse_ref), coalesce


@skipIfNotCUDA()
@onlyBackends(["cute"])
@_MULTI_COMPILE_TIMEOUT
def test_cooperative_stream_lead_keeps_the_mask_prefetch_on_its_tile() -> None:
    """A score_mod streaming a per-column row table (``bias[b, h, q, kv]``
    through the cooperative ring) beside a mask_mod whose per-column table
    (``doc[kv_idx]``) rides the register prefetch ring: at 16-column chunks
    the stream runs four chunks ahead and the register ring two, so the
    stream moves to the walk's next tile while the ring still fetches
    in-tile chunks.  Each lead keeps its own tile: the same output and LSE
    as the in-chunk per-lane loads, and torch's within bf16 tolerance (one
    shared tile pointed the last chunk's mask at the next tile)."""
    batch, heads, seq = 2, 4, 256
    q, k, v = _qkv(batch, heads, seq, seq)
    torch.manual_seed(3)
    bias = torch.randn(batch, heads, seq, seq, device=DEVICE)
    doc = torch.repeat_interleave(torch.arange(4, device=DEVICE), seq // 4)

    def bias_mod(score: Any, b: Any, h: Any, q_idx: Any, kv_idx: Any) -> Any:
        return score + hl.load(bias, [b, h, q_idx, kv_idx])

    def bias_mod_ref(score: Any, b: Any, h: Any, q_idx: Any, kv_idx: Any) -> Any:
        return score + bias[b, h, q_idx, kv_idx]

    def documents(b: Any, h: Any, q_idx: Any, kv_idx: Any) -> Any:
        return (hl.load(doc, [q_idx]) == hl.load(doc, [kv_idx])) & (q_idx >= kv_idx)

    def documents_ref(b: Any, h: Any, q_idx: Any, kv_idx: Any) -> Any:
        return (doc[q_idx] == doc[kv_idx]) & (q_idx >= kv_idx)

    block_mask = create_block_mask(
        documents_ref, batch, heads, seq, seq, device=DEVICE, BLOCK_SIZE=(128, 128)
    )
    args = _flex_args(q, k, v, bias_mod, block_mask, mask_mod=documents)
    base = {
        cute_flash.FLASH_S_LOAD_REP_KEY: 16,
        cute_flash.FLASH_KV_SPLIT_KEY: 1,
        **UNROLLED,
    }
    fn, resolved = _compile_flex(
        args,
        {
            **base,
            cute_flash.FLASH_FLEX_COALESCE_KEY: 0,
            cute_flash.FLASH_FLEX_PREFETCH_KEY: 0,
        },
    )
    assert (resolved.flex_coalesce, resolved.flex_prefetch) == (0, 0)
    out_ref, lse_ref = fn(*args)
    torch.cuda.synchronize()
    bound, normalized, resolved = _bind_flex(
        args,
        {
            **base,
            cute_flash.FLASH_FLEX_COALESCE_KEY: 64,
            cute_flash.FLASH_FLEX_PREFETCH_KEY: 64,
        },
    )
    assert (resolved.flex_coalesce, resolved.flex_coalesce_slots) == (64, 4)
    fn, code = compile_and_source(bound, normalized)
    # The leads: the register ring two chunks ahead, the stream four.
    assert "flash_flex_ps = (flash_ci + 2) % 3" in code
    assert "flash_flex_ps = flash_ci % 4" in code
    out, lse = fn(*args)
    torch.cuda.synchronize()
    assert torch.equal(out, out_ref)
    assert torch.equal(lse, lse_ref)
    _assert_close_to_reference(out, lse, *_reference(q, k, v, bias_mod_ref, block_mask))


@skipIfNotCUDA()
@onlyBackends(["cute"])
@_MULTI_COMPILE_TIMEOUT
@pytest.mark.parametrize(
    ("case", "seq", "s_load_rep", "coalesce", "prefetch"),
    [
        ("documents", 256, 16, 0, 64),
        ("keep_table", 256, 16, 64, 0),
        ("ragged_keep_table", 320, 32, 0, 128),
    ],
    ids=["documents", "keep_table", "ragged_keep_table"],
)
def test_full_and_masked_hooks_give_their_shared_rings_one_shape(
    case: str, seq: int, s_load_rep: int, coalesce: int, prefetch: int
) -> None:
    """The full tiles' hook (the score_mod alone) and the partial tiles'
    hook (score_mod and mask_mod) share the register prefetch rings of the
    score's loads by name and the warp's cooperative staging ring, and the
    emitter's fills run both hooks' blocks into them, so a ring needs one
    shape in both hooks.  Planned from its own regions, the full hook got a
    different one:

    * ``documents`` (``doc[kv_idx]`` gathers, budget 64 at 16 columns): the
      full hook ran its bias vector four chunks ahead, the masked hook bias
      and documents one ahead under the same ring name, and the cross-tile
      fill indexed the masked hook's two-slot ring at slot 2 (IndexError at
      compile time);
    * ``keep_table`` (an int32 ``keep[b, h, q, kv]`` streamed beside the
      bias, two slots): the full hook's staging slot stride was half the
      masked hook's, so the stream fills wrote its slot-1 bias rows over
      the masked hook's slot-0 keep rows (max error ~2, no full tile run);
    * ``ragged_keep_table`` (a bool table, 320 columns: the loads ride the
      ring with their bounds guards): the full hook's four-lane groups put
      eight bias guards per slot where the masked hook's sixteen-lane
      groups put two (IndexError at compile time).

    Each gives the in-chunk per-lane kernel's output and LSE bitwise, and
    torch's within bf16 tolerance."""
    batch, heads = 2, 4
    q, k, v = _qkv(batch, heads, seq, seq)
    torch.manual_seed(3)
    bias = torch.randn(batch, heads, seq, seq, device=DEVICE)
    doc = torch.repeat_interleave(torch.arange(4, device=DEVICE), seq // 4)
    keep = torch.rand(batch, heads, seq, seq, device=DEVICE) > 0.3
    keep_i32 = keep.to(torch.int32)

    def bias_mod(score: Any, b: Any, h: Any, q_idx: Any, kv_idx: Any) -> Any:
        return score + hl.load(bias, [b, h, q_idx, kv_idx])

    def bias_mod_ref(score: Any, b: Any, h: Any, q_idx: Any, kv_idx: Any) -> Any:
        return score + bias[b, h, q_idx, kv_idx]

    def documents(b: Any, h: Any, q_idx: Any, kv_idx: Any) -> Any:
        return (hl.load(doc, [q_idx]) == hl.load(doc, [kv_idx])) & (q_idx >= kv_idx)

    def documents_ref(b: Any, h: Any, q_idx: Any, kv_idx: Any) -> Any:
        return (doc[q_idx] == doc[kv_idx]) & (q_idx >= kv_idx)

    def keep_table(b: Any, h: Any, q_idx: Any, kv_idx: Any) -> Any:
        return (hl.load(keep_i32, [b, h, q_idx, kv_idx]) != 0) & (q_idx >= kv_idx)

    def keep_table_ref(b: Any, h: Any, q_idx: Any, kv_idx: Any) -> Any:
        return (keep_i32[b, h, q_idx, kv_idx] != 0) & (q_idx >= kv_idx)

    def keep_bool(b: Any, h: Any, q_idx: Any, kv_idx: Any) -> Any:
        return hl.load(keep, [b, h, q_idx, kv_idx]) & (q_idx >= kv_idx)

    def keep_bool_ref(b: Any, h: Any, q_idx: Any, kv_idx: Any) -> Any:
        return keep[b, h, q_idx, kv_idx] & (q_idx >= kv_idx)

    mask_mod, mask_ref = {
        "documents": (documents, documents_ref),
        "keep_table": (keep_table, keep_table_ref),
        "ragged_keep_table": (keep_bool, keep_bool_ref),
    }[case]
    block_mask = create_block_mask(
        mask_ref, batch, heads, seq, seq, device=DEVICE, BLOCK_SIZE=(128, 128)
    )
    args = _flex_args(q, k, v, bias_mod, block_mask, mask_mod=mask_mod)
    base = {
        cute_flash.FLASH_S_LOAD_REP_KEY: s_load_rep,
        cute_flash.FLASH_KV_SPLIT_KEY: 1,
        **UNROLLED,
    }
    fn, resolved = _compile_flex(
        args,
        {
            **base,
            cute_flash.FLASH_FLEX_COALESCE_KEY: 0,
            cute_flash.FLASH_FLEX_PREFETCH_KEY: 0,
        },
    )
    assert (resolved.flex_coalesce, resolved.flex_prefetch) == (0, 0)
    out_ref, lse_ref = fn(*args)
    torch.cuda.synchronize()
    bound, normalized, resolved = _bind_flex(
        args,
        {
            **base,
            cute_flash.FLASH_FLEX_COALESCE_KEY: coalesce,
            cute_flash.FLASH_FLEX_PREFETCH_KEY: prefetch,
        },
    )
    assert (resolved.flex_coalesce, resolved.flex_prefetch) == (coalesce, prefetch)
    fn, code = compile_and_source(bound, normalized)
    # One shape for both hooks: the register lead, the groups per prefetched
    # chunk and the staging slot stride (in elements of the 4-byte tables).
    leads = set(re.findall(r"flash_flex_ps = \(flash_ci \+ \d+\) % \d+", code))
    groups = set(
        re.findall(r"for flash_flex_g in cutlass\.range_constexpr\((\d+)\)", code)
    )
    strides = set(re.findall(r"_sp \+ flash_flex_ps \* (\d+)", code))
    if case == "documents":
        assert leads == {"flash_flex_ps = (flash_ci + 1) % 2"}, leads
    elif case == "keep_table":
        assert resolved.flex_coalesce_slots == 2
        assert not leads
        assert len(strides) == 1, strides
    else:
        assert leads == {"flash_flex_ps = (flash_ci + 3) % 4"}, leads
        assert groups == {"2"}, groups
    out, lse = fn(*args)
    torch.cuda.synchronize()
    assert torch.equal(out, out_ref)
    assert torch.equal(lse, lse_ref)
    _assert_close_to_reference(out, lse, *_reference(q, k, v, bias_mod_ref, block_mask))


@skipIfNotCUDA()
@onlyBackends(["cute"])
@_MULTI_COMPILE_TIMEOUT
@pytest.mark.parametrize(
    ("score", "order", "rolled"),
    [
        ("bias", "ascending", False),
        ("bias", "descending", False),
        ("bias", "descending", True),
        ("identity", "ascending", False),
    ],
    ids=["bias_asc", "bias_desc", "bias_desc_rolled", "identity_asc"],
)
def test_partial_tile_after_a_full_tile_restages_the_mask_rows(
    score: str, order: str, rolled: bool
) -> None:
    """The cooperative stream issues the walk's next tile's first chunks
    during the current tile's PASS1, with the current tile's hook: a full
    tile copies the score's runs only (``bias``: the full hook) or nothing
    (``identity``: the dense PASS1).  An int32 ``keep[b, h, q, kv]`` table
    streamed by a causal mask_mod, with KV tile 1 fully kept, makes the last
    query tile of a 512-long sequence walk partial / full / partial tiles,
    so in either walk order a partial tile follows a full one and read its
    first chunks' keep rows from an older tile (max error ~0.8 against
    torch, no error).  It re-stages them with the masked hook's block: the
    same output and LSE as the kernel without the stream, and torch's
    within bf16 tolerance, unrolled and rolled."""
    batch, heads, seq = 2, 4, 512
    q, k, v = _qkv(batch, heads, seq, seq)
    torch.manual_seed(3)
    bias = torch.randn(batch, heads, seq, seq, device=DEVICE)
    keep = torch.rand(batch, heads, seq, seq, device=DEVICE) > 0.3
    keep[..., 128:256] = True
    keep_i32 = keep.to(torch.int32)

    def bias_mod(score: Any, b: Any, h: Any, q_idx: Any, kv_idx: Any) -> Any:
        return score + hl.load(bias, [b, h, q_idx, kv_idx])

    def bias_mod_ref(score: Any, b: Any, h: Any, q_idx: Any, kv_idx: Any) -> Any:
        return score + bias[b, h, q_idx, kv_idx]

    def keep_table(b: Any, h: Any, q_idx: Any, kv_idx: Any) -> Any:
        return (hl.load(keep_i32, [b, h, q_idx, kv_idx]) != 0) & (q_idx >= kv_idx)

    def keep_table_ref(b: Any, h: Any, q_idx: Any, kv_idx: Any) -> Any:
        return (keep_i32[b, h, q_idx, kv_idx] != 0) & (q_idx >= kv_idx)

    score_mod, score_ref = {
        "bias": (bias_mod, bias_mod_ref),
        "identity": (_identity, None),
    }[score]
    block_mask = create_block_mask(
        keep_table_ref, batch, heads, seq, seq, device=DEVICE, BLOCK_SIZE=(128, 128)
    )
    # The last query tile's walk holds a full tile between partial ones.
    assert block_mask.full_kv_num_blocks is not None
    assert block_mask.full_kv_num_blocks[..., 3].min().item() == 1
    args = _flex_args(q, k, v, score_mod, block_mask, mask_mod=keep_table)
    base = {
        cute_flash.FLASH_S_LOAD_REP_KEY: 16,
        cute_flash.FLASH_KV_SPLIT_KEY: 1,
        cute_flash.FLASH_CAUSAL_KV_ORDER_KEY: order,
        cute_flash.FLASH_FLEX_ROLLED_CHUNKS_KEY: rolled,
        cute_flash.FLASH_FLEX_PREFETCH_KEY: 0,
    }
    fn, resolved = _compile_flex(args, {**base, cute_flash.FLASH_FLEX_COALESCE_KEY: 0})
    assert resolved.flex_coalesce == 0
    out_ref, lse_ref = fn(*args)
    torch.cuda.synchronize()
    bound, normalized, resolved = _bind_flex(
        args, {**base, cute_flash.FLASH_FLEX_COALESCE_KEY: 64}
    )
    assert resolved.flex_coalesce == 64 and resolved.flex_rolled_chunks == rolled
    fn, code = compile_and_source(bound, normalized)
    out, lse = fn(*args)
    torch.cuda.synchronize()
    assert torch.equal(out, out_ref)
    assert torch.equal(lse, lse_ref)
    _assert_close_to_reference(out, lse, *_reference(q, k, v, score_ref, block_mask))
    # The partial steps' re-stage is rendered (the two hooks' issue blocks
    # differ).
    assert "(flash_flex_mstaged == cutlass.Int32(0))" in code


@skipIfNotCUDA()
@onlyBackends(["cute"])
@_MULTI_COMPILE_TIMEOUT
def test_item_words_are_bitwise_the_device_list_walk() -> None:
    """The host-built per-item bitmask words (``cute_flash_flex_item_words``,
    the default) give the same output and LSE as the device walk over the
    index lists, on the persistent loop and the plain grid."""
    batch, heads, seq = 2, 4, 2048
    q, k, v = _qkv(batch, heads, seq, seq)
    block_mask = create_block_mask(
        _band, batch, heads, seq, seq, device=DEVICE, BLOCK_SIZE=(128, 128)
    )
    args = _flex_args(q, k, v, _identity, block_mask)
    for persistent in (False, True):
        base = {**PAIR_DESC, cute_flash.FLASH_PERSISTENT_KEY: persistent}
        fn, resolved = _compile_flex(
            args,
            {**base, cute_flash.FLASH_FLEX_ITEM_WORDS_KEY: False},
            expect_in_code="for flash_flex_i in cutlass.range(flash_flex_cp0, unroll=1):",
        )
        assert not resolved.flex_item_words
        out_ref, lse_ref = fn(*args)
        torch.cuda.synchronize()
        fn, resolved = _compile_flex(
            args,
            {**base, cute_flash.FLASH_FLEX_ITEM_WORDS_KEY: True},
            expect_in_code="_flash_mFlexWords[flash_flex_wrow + cutlass.Int32(3)]",
        )
        assert resolved.flex_item_words
        out, lse = fn(*args)
        torch.cuda.synchronize()
        assert torch.equal(out, out_ref), persistent
        assert torch.equal(lse, lse_ref), persistent


def _half(b: Any, h: Any, q_idx: Any, kv_idx: Any) -> Any:
    # Every row sees the first half of the keys: equal counts (the identity
    # item order), full tiles only, not every tile.
    return kv_idx < 1024


@skipIfNotCUDA()
@onlyBackends(["cute"])
@_MULTI_COMPILE_TIMEOUT
def test_host_flags_skip_the_table_loads_bitwise() -> None:
    """The tables' host flags (``flex_item_flags``, a runtime scalar): the
    all-full bit binds the words as constants without loading them and the
    identity-order bit decodes the persistent item without the item table;
    both give the output and LSE of the table path (inference-tensor
    copies of the tables, which rebuild per call with the flags 0), on the
    persistent loop and the plain grid."""
    from helion.runtime.cute.flash_flex import FLEX_FLAG_ALL_FULL
    from helion.runtime.cute.flash_flex import FLEX_FLAG_IDENTITY_ORDER
    from helion.runtime.cute.flash_flex import flex_item_flags

    batch, heads, seq = 2, 4, 2048
    q, k, v = _qkv(batch, heads, seq, seq)
    for mask_mod, expect in (
        (noop_mask, FLEX_FLAG_ALL_FULL | FLEX_FLAG_IDENTITY_ORDER),
        (_half, FLEX_FLAG_IDENTITY_ORDER),
    ):
        block_mask = create_block_mask(
            mask_mod, batch, heads, seq, seq, device=DEVICE, BLOCK_SIZE=(128, 128)
        )
        args = _flex_args(q, k, v, _identity, block_mask)
        tables = args[4:8]
        geometry = {
            "q_block": 128,
            "batch": batch,
            "heads": heads,
            "num_pairs": seq // 256,
            "num_kv": seq // 128,
        }
        assert flex_item_flags(*tables, **geometry) == expect
        with torch.inference_mode():
            plain_tables = tuple(table.clone() for table in tables)
        assert flex_item_flags(*plain_tables, **geometry) == 0
        plain_args = (*args[:4], *plain_tables, *args[8:])
        for persistent in (False, True):
            fn, resolved = _compile_flex(
                args,
                {**PAIR_DESC, cute_flash.FLASH_PERSISTENT_KEY: persistent},
                expect_in_code="if _flash_flex_hflags & cutlass.Int32(1) == cutlass.Int32(0):",
            )
            assert resolved.flex_item_words
            out_ref, lse_ref = fn(*plain_args)
            torch.cuda.synchronize()
            out, lse = fn(*args)
            torch.cuda.synchronize()
            assert torch.equal(out, out_ref), (mask_mod.__name__, persistent)
            assert torch.equal(lse, lse_ref), (mask_mod.__name__, persistent)
            ref_out, ref_lse = _reference(q, k, v, None, block_mask)
            _assert_close_to_reference(out, lse, ref_out, ref_lse)


def _plain_table_args(args: tuple[Any, ...]) -> tuple[Any, ...]:
    """The same arguments with inference-tensor copies of the four tables:
    the uncached table path, host flags 0."""
    with torch.inference_mode():
        plain_tables = tuple(table.clone() for table in args[4:8])
    return (*args[:4], *plain_tables, *args[8:])


@skipIfNotCUDA()
@_MULTI_COMPILE_TIMEOUT
@pytest.mark.parametrize(
    ("q_seq", "block_rows", "persistent"),
    [(2048 + 128, 128, False), (2048 + 128, 128, True), (2048, 256, False)],
    ids=["odd_rows_grid", "odd_rows_persistent", "q_block_256"],
)
def test_host_flags_all_full_constants_on_odd_rows_and_256_row_tables(
    q_seq: int, block_rows: int, persistent: bool
) -> None:
    """The all-full constants where the device's word is not the plain full
    word of both stages: an odd row count (the last pair's missing
    second-stage row is the ``select_`` zero word) and 256-row BlockMask
    tables (one row, one word pair per item); bitwise the table path."""
    from helion.runtime.cute.flash_flex import FLEX_FLAG_ALL_FULL
    from helion.runtime.cute.flash_flex import FLEX_FLAG_IDENTITY_ORDER
    from helion.runtime.cute.flash_flex import flex_item_flags

    batch, heads, kv_seq = 2, 4, 2048
    q, k, v = _qkv(batch, heads, q_seq, kv_seq)
    block_mask = create_block_mask(
        noop_mask,
        batch,
        heads,
        q_seq,
        kv_seq,
        device=DEVICE,
        BLOCK_SIZE=(block_rows, 128),
    )
    args = _flex_args(q, k, v, _identity, block_mask)
    geometry = {
        "q_block": block_rows,
        "batch": batch,
        "heads": heads,
        "num_pairs": -(-q_seq // 256),
        "num_kv": kv_seq // 128,
    }
    assert (
        flex_item_flags(*args[4:8], **geometry)
        == FLEX_FLAG_ALL_FULL | FLEX_FLAG_IDENTITY_ORDER
    )
    full_word = (1 << (kv_seq // 128)) - 1
    rows = -(-q_seq // block_rows)
    if block_rows == 256:
        expect = f"flash_flex_f0_0 = cutlass.Int32({full_word})"
    else:
        expect = (
            f"flash_flex_f1_0 = cutlass.Int32(cutlass.select_(flash_m_tile1 < {rows}, "
            f"cutlass.Int32({full_word}), cutlass.Int32(0)))"
        )
    fn, resolved = _compile_flex(
        args,
        {**PAIR_DESC, cute_flash.FLASH_PERSISTENT_KEY: persistent},
        expect_in_code=expect,
    )
    assert resolved.flex_item_words
    out_ref, lse_ref = fn(*_plain_table_args(args))
    torch.cuda.synchronize()
    out, lse = fn(*args)
    torch.cuda.synchronize()
    assert torch.equal(out, out_ref)
    assert torch.equal(lse, lse_ref)
    ref_out, ref_lse = _reference(q, k, v, None, block_mask)
    _assert_close_to_reference(out, lse, ref_out, ref_lse)


@skipIfNotCUDA()
@onlyBackends(["cute"])
@_MULTI_COMPILE_TIMEOUT
def test_host_flags_follow_table_rewrites_and_graph_replay() -> None:
    """The flags live in the per-BlockMask cache behind the tables' version
    counters: rewriting a full mask's tables in place into a banded mask's
    flips them 3 -> 0 and the same compiled kernel (built with the band's
    mask hook, which full tiles never run) follows, bitwise the band's own
    tables; a CUDA-graph capture of the flags-3 mask rebuilds the tables in
    the graph with the flags 0 and replays the eager result bitwise."""
    from helion.runtime.cute.flash_flex import FLEX_FLAG_ALL_FULL
    from helion.runtime.cute.flash_flex import FLEX_FLAG_IDENTITY_ORDER
    from helion.runtime.cute.flash_flex import flex_item_flags

    batch, heads, seq = 2, 4, 2048
    q, k, v = _qkv(batch, heads, seq, seq)
    full = create_block_mask(
        noop_mask, batch, heads, seq, seq, device=DEVICE, BLOCK_SIZE=(128, 128)
    )
    band = create_block_mask(
        _band, batch, heads, seq, seq, device=DEVICE, BLOCK_SIZE=(128, 128)
    )
    args = _flex_args(q, k, v, _identity, full, mask_mod=_band)
    band_args = _flex_args(q, k, v, _identity, band)
    tables, band_tables = args[4:8], band_args[4:8]
    assert all(a.shape == b.shape for a, b in zip(tables, band_tables, strict=True))
    geometry = {
        "q_block": 128,
        "batch": batch,
        "heads": heads,
        "num_pairs": seq // 256,
        "num_kv": seq // 128,
    }
    fn, _ = _compile_flex(args, PAIR_DESC)
    assert (
        flex_item_flags(*tables, **geometry)
        == FLEX_FLAG_ALL_FULL | FLEX_FLAG_IDENTITY_ORDER
    )
    out_full, lse_full = fn(*args)
    torch.cuda.synchronize()
    ref_out, ref_lse = _reference(q, k, v, None, full)
    _assert_close_to_reference(out_full, lse_full, ref_out, ref_lse)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        graph_out, graph_lse = fn(*args)
    for _ in range(2):
        graph_out.fill_(0)
        graph_lse.fill_(0)
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(graph_out, out_full)
        assert torch.equal(graph_lse, lse_full)
    # The in-place rewrite bumps the version counters: the flags follow.
    for table, source in zip(tables, band_tables, strict=True):
        table.copy_(source)
    assert flex_item_flags(*tables, **geometry) == 0
    out_band, lse_band = fn(*args)
    torch.cuda.synchronize()
    band_ref_out, band_ref_lse = _reference(q, k, v, None, band)
    _assert_close_to_reference(out_band, lse_band, band_ref_out, band_ref_lse)
    out_own, lse_own = fn(*band_args)
    torch.cuda.synchronize()
    assert torch.equal(out_band, out_own)
    assert torch.equal(lse_band, lse_own)


@skipIfNotCUDA()
@onlyBackends(["cute"])
@_MULTI_COMPILE_TIMEOUT
@pytest.mark.parametrize("case", ["gqa", "kv_split"])
def test_host_flags_with_grouped_queries_and_the_split_walk(case: str) -> None:
    """Grouped-query heads (two KV heads for four query heads) and the
    split-KV grid (``cute_flash_kv_split`` 2: two CTAs per pair item, the
    words guarded by the all-full bit on both) with the all-full flags:
    bitwise the table path, close to torch."""
    from helion.runtime.cute.flash_flex import FLEX_FLAG_ALL_FULL
    from helion.runtime.cute.flash_flex import FLEX_FLAG_IDENTITY_ORDER
    from helion.runtime.cute.flash_flex import flex_item_flags

    batch, heads, seq = 2, 4, 2048
    kv_heads = 2 if case == "gqa" else None
    q, k, v = _qkv(batch, heads, seq, seq, kv_heads=kv_heads)
    block_mask = create_block_mask(
        noop_mask, batch, heads, seq, seq, device=DEVICE, BLOCK_SIZE=(128, 128)
    )
    args = _flex_args(q, k, v, _identity, block_mask, enable_gqa=kv_heads is not None)
    geometry = {
        "q_block": 128,
        "batch": batch,
        "heads": heads,
        "num_pairs": seq // 256,
        "num_kv": seq // 128,
    }
    assert (
        flex_item_flags(*args[4:8], **geometry)
        == FLEX_FLAG_ALL_FULL | FLEX_FLAG_IDENTITY_ORDER
    )
    overrides: dict[str, object] = {**PAIR_DESC, cute_flash.FLASH_PERSISTENT_KEY: False}
    if case == "kv_split":
        overrides[cute_flash.FLASH_KV_SPLIT_KEY] = 2
    fn, resolved = _compile_flex(
        args,
        overrides,
        expect_in_code="_flash_flex_hflags = cutlass.Int32(flash_flex_host_flags)",
    )
    assert resolved.flex_item_words
    if case == "kv_split":
        assert resolved.kv_split == 2
    out_ref, lse_ref = fn(*_plain_table_args(args))
    torch.cuda.synchronize()
    out, lse = fn(*args)
    torch.cuda.synchronize()
    assert torch.equal(out, out_ref)
    assert torch.equal(lse, lse_ref)
    ref_out, ref_lse = _reference(
        q, k, v, None, block_mask, enable_gqa=kv_heads is not None
    )
    _assert_close_to_reference(out, lse, ref_out, ref_lse)


RESIDENT_REP32: dict[str, object] = {
    **PAIR_DESC,
    cute_flash.FLASH_S_LOAD_REP_KEY: 32,
    cute_flash.FLASH_P_STORE_REP_KEY: 32,
    cute_flash.FLASH_SPLIT_P_ARRIVE_KEY: False,
    cute_flash.FLASH_SOFTMAX_REGS_KEY: 200,
    cute_flash.FLASH_CORR_REGS_KEY: 64,
    cute_flash.FLASH_OTHER_REGS_KEY: 48,
}


RESIDENT_REP16_SPLIT: dict[str, object] = {
    **RESIDENT_REP32,
    cute_flash.FLASH_P_STORE_REP_KEY: 16,
    cute_flash.FLASH_SPLIT_P_ARRIVE_KEY: True,
}
RESIDENT_REP32_SPLIT: dict[str, object] = {
    **RESIDENT_REP32,
    cute_flash.FLASH_SPLIT_P_ARRIVE_KEY: True,
}


@skipIfNotCUDA()
@_MULTI_COMPILE_TIMEOUT
@pytest.mark.parametrize(
    ("persistent", "store"),
    [
        (False, "rep32"),
        (True, "rep32"),
        (False, "rep16_split"),
        (True, "rep16_split"),
        (False, "rep32_split"),
        (True, "rep32_split"),
    ],
    ids=[
        "grid_rep32",
        "persistent_rep32",
        "grid_rep16_split",
        "persistent_rep16_split",
        "grid_rep32_split",
        "persistent_rep32_split",
    ],
)
def test_resident_pass2_is_bitwise_the_reload_pass2(
    persistent: bool, store: str
) -> None:
    """``cute_flash_s_resident``: PASS2 over the chunks PASS1 left in registers
    gives the same output and LSE as the TMEM-reload PASS2 (the per-chunk
    numerics are shared), on a mask-only walk with partial and full tiles,
    with Rep32 P stores and with Rep16 stores keeping the split P arrival."""
    batch, heads, seq = 2, 4, 2048
    q, k, v = _qkv(batch, heads, seq, seq)
    block_mask = create_block_mask(
        _band, batch, heads, seq, seq, device=DEVICE, BLOCK_SIZE=(128, 128)
    )
    args = _flex_args(q, k, v, _identity, block_mask)
    body = {
        "rep32": RESIDENT_REP32,
        "rep16_split": RESIDENT_REP16_SPLIT,
        "rep32_split": RESIDENT_REP32_SPLIT,
    }[store]
    base = {**body, cute_flash.FLASH_PERSISTENT_KEY: persistent}
    fn, resolved = _compile_flex(
        args,
        base,
        expect_in_code={
            "rep32": "fa4_disc_exp_convert_store_rep32_pipe(",
            "rep16_split": "fa4_disc_exp_convert_store_pipe(",
            "rep32_split": "fa4_disc_exp_convert_store_rep32_split(",
        }[store],
    )
    assert not resolved.s_resident
    out_ref, lse_ref = fn(*args)
    torch.cuda.synchronize()
    fn, resolved = _compile_flex(
        args,
        {**base, cute_flash.FLASH_S_RESIDENT_KEY: True},
        expect_in_code={
            "rep32": "fa4_disc_exp_convert_store_resident_rep32((flash_res_frg0, flash_res_frg1, flash_res_frg2, flash_res_frg3), ",
            "rep16_split": "fa4_disc_resident_chunk16(flash_res_frg0, ",
            "rep32_split": "fa4_disc_resident_pair32(flash_p_sum, flash_res_frg0, flash_res_frg1, ",
        }[store],
    )
    assert resolved.s_resident
    out, lse = fn(*args)
    torch.cuda.synchronize()
    assert torch.equal(out, out_ref)
    assert torch.equal(lse, lse_ref)


@skipIfNotCUDA()
@_MULTI_COMPILE_TIMEOUT
@pytest.mark.parametrize("resident", [False, True], ids=["reload", "resident"])
def test_tmem_rowmax_is_bitwise_the_software_rowmax_on_the_list_walk(
    resident: bool,
) -> None:
    """``cute_flash_rowmax="tmem"`` on the list walk's full tiles (the hardware
    per-load maxima) gives the same output and LSE as the software FMNMX tree
    (the maximum is exact in any order), with the reload and the resident PASS2."""
    batch, heads, seq = 2, 4, 2048
    q, k, v = _qkv(batch, heads, seq, seq)
    block_mask = create_block_mask(
        _band, batch, heads, seq, seq, device=DEVICE, BLOCK_SIZE=(128, 128)
    )
    args = _flex_args(q, k, v, _identity, block_mask)
    base = {**RESIDENT_REP32, cute_flash.FLASH_S_RESIDENT_KEY: resident}
    # Resolve before compiling anything: most devices skip here.
    _, _, probe = _bind_flex(args, {**base, cute_flash.FLASH_ROWMAX_KEY: "tmem"})
    if probe.rowmax != "tmem":
        pytest.skip("this device's policy has no TMEM row reduction (GB300 only)")
    fn, resolved = _compile_flex(args, base)
    assert resolved.rowmax == "software" and resolved.s_resident is resident
    out_ref, lse_ref = fn(*args)
    torch.cuda.synchronize()
    fn, resolved = _compile_flex(
        args,
        {**base, cute_flash.FLASH_ROWMAX_KEY: "tmem"},
        expect_in_code=(
            "(flash_res_frg3, flash_res_red3))" if resident else "disc_rowmax_ldred("
        ),
    )
    assert resolved.rowmax == "tmem"
    out, lse = fn(*args)
    torch.cuda.synchronize()
    assert torch.equal(out, out_ref)
    assert torch.equal(lse, lse_ref)


@skipIfNotCUDA()
@onlyBackends(["cute"])
def test_random_table_mask_with_empty_rows_is_stable_under_repeated_launches() -> None:
    batch, heads, seq = 4, 8, 2048
    torch.manual_seed(1)
    table = (torch.rand(batch, heads, seq // 128, seq // 128, device=DEVICE) < 0.4).to(
        torch.int32
    )
    table[0, 1, 2:4] = 0  # an empty pair
    table[1, 3] = 0  # an empty head

    def table_mask(b: Any, h: Any, q_idx: Any, kv_idx: Any) -> Any:
        return hl.load(table, [b, h, q_idx // 128, kv_idx // 128]) != 0

    def table_mask_ref(b: Any, h: Any, q_idx: Any, kv_idx: Any) -> Any:
        return table[b, h, q_idx // 128, kv_idx // 128] != 0

    q, k, v = _qkv(batch, heads, seq, seq)
    block_mask = create_block_mask(
        table_mask_ref, batch, heads, seq, seq, device=DEVICE, BLOCK_SIZE=(128, 128)
    )
    args = _flex_args(q, k, v, _identity, block_mask, mask_mod=table_mask)
    fn, _ = _compile_flex(args, PAIR_DESC)
    out, lse = fn(*args)
    torch.cuda.synchronize()
    out_ref, lse_ref = _reference(q, k, v, None, block_mask)
    _assert_close_to_reference(out, lse, out_ref, lse_ref)
    flush = torch.empty(256 << 20, dtype=torch.uint8, device=DEVICE)
    for _ in range(100):
        flush.zero_()
        out_again, _ = fn(*args)
    torch.cuda.synchronize()
    assert torch.equal(out_again, out)


@skipIfNotCUDA()
@onlyBackends(["cute"])
@pytest.mark.parametrize(
    ("q_seq", "kv_seq", "body"),
    [
        pytest.param(2048, 2048, PAIR_DESC, id="asymmetric-desc"),
        pytest.param(2048, 2048, STAGED_ASC, id="asymmetric-asc"),
        pytest.param(128, 2176, STAGED_ASC, id="dead-second-stage"),
        # The TMA epilogue of a ragged query length stores no dead tile
        # (``test_ragged_query_tma_epilogue_is_bitwise_the_staged_store``).
        pytest.param(128, 2176, PAIR_DESC, id="dead-second-stage-tma-store"),
    ],
)
def test_absent_stage_mma_skip_is_bitwise_the_unskipped_kernel(
    q_seq: int, kv_seq: int, body: dict[str, object]
) -> None:
    """``cute_flash_flex_skip_absent``: a random table mask (the two 128-row
    stages of a pair rarely share a tile, so each stage is absent on most
    steps) and a 128-row query (one pair whose second stage is dead on every
    step) give the same bits with the MMA skip on and off: a skipped stage's
    softmax zero-stores P, and a zero P adds nothing."""
    batch, heads = 4, 8
    torch.manual_seed(2)
    table = (
        torch.rand(batch, heads, q_seq // 128, -(-kv_seq // 128), device=DEVICE) < 0.35
    ).to(torch.int32)
    table[0, 1, 0] = 0  # an empty row (a stage absent on every step)

    def table_mask(b: Any, h: Any, q_idx: Any, kv_idx: Any) -> Any:
        return hl.load(table, [b, h, q_idx // 128, kv_idx // 128]) != 0

    def table_mask_ref(b: Any, h: Any, q_idx: Any, kv_idx: Any) -> Any:
        return table[b, h, q_idx // 128, kv_idx // 128] != 0

    q, k, v = _qkv(batch, heads, q_seq, kv_seq)
    block_mask = create_block_mask(
        table_mask_ref,
        batch,
        heads,
        q_seq,
        kv_seq,
        device=DEVICE,
        BLOCK_SIZE=(128, 128),
    )
    args = _flex_args(q, k, v, _identity, block_mask, mask_mod=table_mask)
    off_fn, off_cfg = _compile_flex(
        args, {**body, cute_flash.FLASH_FLEX_SKIP_ABSENT_KEY: False}
    )
    on_fn, on_cfg = _compile_flex(
        args, {**body, cute_flash.FLASH_FLEX_SKIP_ABSENT_KEY: True}
    )
    assert not off_cfg.flex_skip_absent
    assert on_cfg.flex_skip_absent
    out_off, lse_off = off_fn(*args)
    out_on, lse_on = on_fn(*args)
    torch.cuda.synchronize()
    assert torch.equal(out_on, out_off)
    assert torch.equal(lse_on, lse_off)
    out_ref, lse_ref = _reference(q, k, v, None, block_mask)
    _assert_close_to_reference(out_on, lse_on, out_ref, lse_ref)


@skipIfNotCUDA()
@onlyBackends(["cute"])
# One half-live tile; one full tile with a dead second stage; a full pair
# ahead of that tile (longer lengths repeat the same last pair).
@pytest.mark.parametrize("q_seq", [64, 128, 384])
def test_ragged_query_tma_epilogue_is_bitwise_the_staged_store(q_seq: int) -> None:
    """The TMA output store of a ragged query length (``M % 256 != 0``) stores
    only the live rows of the last pair: a full tile through TMA, a half-live
    tile through the row-guarded vector store, a dead tile not at all. Its
    128-row box over the coalesced (S, D, B) output view used to land in the
    next head's first rows (zeros for a dead second stage, racing that head's
    own store). Bitwise the staged vector store of the same body (the same
    sO contents, another store path) and close to torch at every head."""
    batch, heads, kv_seq = 4, 8, 2176
    torch.manual_seed(4)
    table = (
        torch.rand(batch, heads, -(-q_seq // 128), -(-kv_seq // 128), device=DEVICE)
        < 0.4
    ).to(torch.int32)
    table[0, 1, 0] = 0  # an empty row (zeros and -inf, nothing else)

    def table_mask(b: Any, h: Any, q_idx: Any, kv_idx: Any) -> Any:
        return hl.load(table, [b, h, q_idx // 128, kv_idx // 128]) != 0

    def table_mask_ref(b: Any, h: Any, q_idx: Any, kv_idx: Any) -> Any:
        return table[b, h, q_idx // 128, kv_idx // 128] != 0

    q, k, v = _qkv(batch, heads, q_seq, kv_seq)
    block_mask = create_block_mask(
        table_mask_ref,
        batch,
        heads,
        q_seq,
        kv_seq,
        device=DEVICE,
        BLOCK_SIZE=(128, 128),
    )
    args = _flex_args(q, k, v, _identity, block_mask, mask_mod=table_mask)
    staged = {
        **PAIR_DESC,
        cute_flash.FLASH_EPI_TMA_KEY: False,
        cute_flash.FLASH_EPI_STG_KEY: True,
    }
    out_tma, lse_tma = _run_flex(args, PAIR_DESC)
    out_stg, lse_stg = _run_flex(args, staged)
    assert torch.equal(out_tma, out_stg)
    assert torch.equal(lse_tma, lse_stg)
    out_ref, lse_ref = _reference(q, k, v, None, block_mask)
    _assert_close_to_reference(out_tma, lse_tma, out_ref, lse_ref)


@skipIfNotCUDA()
@onlyBackends(["cute"])
@pytest.mark.parametrize(
    ("q_seq", "kv_seq", "splits"),
    [
        pytest.param(128, 2176, True, id="128-row-query"),
        pytest.param(384, 2176, True, id="ragged-last-pair"),
        pytest.param(2048, 2048, False, id="two-live-stages"),
    ],
)
def test_dead_stage_split_merges_both_softmax_warpgroups(
    q_seq: int, kv_seq: int, splits: bool
) -> None:
    """``cute_flash_flex_dead_stage_split``: a pair whose second stage sees no
    tile walks the first stage's tiles on both softmax warpgroups and merges
    the two partial softmaxes; the result matches the unsplit kernel within
    the merge's rounding and the reference within bf16 tolerance. A pair with
    two live stages renders the split-capable body but never splits: bitwise
    the unsplit kernel."""
    batch, heads = 4, 8
    torch.manual_seed(3)
    table = (
        torch.rand(batch, heads, -(-q_seq // 128), -(-kv_seq // 128), device=DEVICE)
        < 0.4
    ).to(torch.int32)
    table[0, 1, 0] = 0  # an empty row: its stage is absent on every step

    def table_mask(b: Any, h: Any, q_idx: Any, kv_idx: Any) -> Any:
        return hl.load(table, [b, h, q_idx // 128, kv_idx // 128]) != 0

    def table_mask_ref(b: Any, h: Any, q_idx: Any, kv_idx: Any) -> Any:
        return table[b, h, q_idx // 128, kv_idx // 128] != 0

    q, k, v = _qkv(batch, heads, q_seq, kv_seq)
    block_mask = create_block_mask(
        table_mask_ref,
        batch,
        heads,
        q_seq,
        kv_seq,
        device=DEVICE,
        BLOCK_SIZE=(128, 128),
    )
    args = _flex_args(q, k, v, _identity, block_mask, mask_mod=table_mask)
    skip = {**STAGED_ASC, cute_flash.FLASH_FLEX_SKIP_ABSENT_KEY: True}
    off_fn, off_cfg = _compile_flex(
        args, {**skip, cute_flash.FLASH_FLEX_DEAD_STAGE_SPLIT_KEY: False}
    )
    on_fn, on_cfg = _compile_flex(
        args, {**skip, cute_flash.FLASH_FLEX_DEAD_STAGE_SPLIT_KEY: True}
    )
    assert not off_cfg.flex_dead_stage_split
    assert on_cfg.flex_dead_stage_split
    out_off, lse_off = off_fn(*args)
    out_on, lse_on = on_fn(*args)
    torch.cuda.synchronize()
    out_ref, lse_ref = _reference(q, k, v, None, block_mask)
    _assert_close_to_reference(out_on, lse_on, out_ref, lse_ref)
    if splits:
        # The split items' two partial softmaxes are merged in another
        # summation order: equal within fp32 rounding, not bitwise.
        torch.testing.assert_close(
            out_on.float(), out_off.float(), atol=1e-2, rtol=1e-2
        )
        finite = torch.isfinite(lse_off)
        torch.testing.assert_close(lse_on[finite], lse_off[finite], atol=1e-3, rtol=0)
        assert torch.equal(lse_on[~finite], lse_off[~finite])
    else:
        assert torch.equal(out_on, out_off)
        assert torch.equal(lse_on, lse_off)


@skipIfNotCUDA()
@_MULTI_COMPILE_TIMEOUT
# kv_seq: the one-word register walk (16 KV tiles) and the cursor walk over
# the words table (34, 64 tiles); kv_order: the slice comes off either end
# of the walk word; epilogue: the staged store, the TMA store on an even
# length, the shared softmax region's merge, grouped heads, the two-word
# register walk; tail_split: the split widths 2, 4 and 8 across those.
@pytest.mark.parametrize(
    ("tail_split", "kv_order", "kv_seq", "epilogue"),
    [
        (2, "descending", 2048, "stg"),
        (8, "descending", 2048, "stg"),
        (4, "ascending", 2048, "stg"),
        (2, "descending", 4352, "stg"),
        (4, "ascending", 4352, "stg"),
        (8, "descending", 8192, "stg"),
        (2, "descending", 8192, "tma"),
        (2, "descending", 8192, "tma_shared"),
        (4, "descending", 4352, "stg_gqa"),
        (4, "descending", 4352, "stg_register_words"),
    ],
    ids=[
        "tail2",
        "tail8",
        "tail4_asc",
        "tail2_cursor",
        "tail4_asc_cursor",
        "tail8_cursor64",
        "tail2_cursor64_tma_even",
        "tail2_cursor64_tma_even_shared",
        "tail4_cursor_gqa",
        "tail4_two_word_register_walk",
    ],
)
def test_tail_split_matches_the_unsplit_grid(
    tail_split: int, kv_order: str, kv_seq: int, epilogue: str
) -> None:
    """``cute_flash_flex_tail_split``: the grid's last partial wave runs as
    split units merged in the kernel; the full waves run unsplit.  A grid
    of one full wave plus a tail the device's idle SMs hold eight times
    (eight items per batch-head: a ragged query length, a random table
    mask with an empty row): within the merge's rounding of the unsplit
    grid (the unsplit units bitwise, the tail items within the split-KV
    tolerance), close to torch, repeat launches bitwise.  Both walk orders
    (the slice is taken off the walk word from the order's end) and both
    walk forms: the one-word register walk (16 KV tiles) and the cursor
    walk over the words table (34 and 64 KV tiles: two words, the slice's
    leading tiles consumed through the cursor); the TMA epilogue on an even
    query length (the units' merge stores through the plain output view,
    which the TMA epilogue binds only for a ragged length otherwise)."""
    sm_count = torch.cuda.get_device_properties(DEVICE).multi_processor_count
    # One full wave plus a tail of at most 16 items (eight per batch-head)
    # over the fewest even batch-heads past one wave, so head 1 (the empty
    # row's) exists and the grouped heads pair up: 20 batch-heads on 148
    # SMs (a tail of 12) and on 152 (a tail of 8).
    bh_total = next(bh for bh in range(2, sm_count, 2) if 8 * bh > sm_count)
    heads = next(h for h in (4, 2, 1) if bh_total % h == 0)
    batch = bh_total // heads
    # GQA: half as many KV heads (the cursor walk's per-item rows and the
    # merge are per query head either way).
    kv_heads = heads // 2 if epilogue == "stg_gqa" and heads % 2 == 0 else heads
    q_seq = 2048 if epilogue.startswith("tma") else 2048 - 64
    torch.manual_seed(7)
    rows, num_kv = -(-q_seq // 128), kv_seq // 128
    table = (torch.rand(batch, heads, rows, num_kv, device=DEVICE) < 0.6).to(
        torch.int32
    )
    table[0, 1, 3] = 0  # an empty row

    def table_mask(b: Any, h: Any, q_idx: Any, kv_idx: Any) -> Any:
        return hl.load(table, [b, h, q_idx // 128, kv_idx // 128]) != 0

    def table_mask_ref(b: Any, h: Any, q_idx: Any, kv_idx: Any) -> Any:
        return table[b, h, q_idx // 128, kv_idx // 128] != 0

    q, k, v = _qkv(batch, heads, q_seq, kv_seq, kv_heads=kv_heads)
    block_mask = create_block_mask(
        table_mask_ref,
        batch,
        heads,
        q_seq,
        kv_seq,
        device=DEVICE,
        BLOCK_SIZE=(128, 128),
    )
    args = _flex_args(
        q,
        k,
        v,
        _identity,
        block_mask,
        mask_mod=table_mask,
        enable_gqa=kv_heads != heads,
    )
    items = batch * heads * -(-q_seq // 256)
    waves_full, tail_items = divmod(items, sm_count)
    assert waves_full >= 1 and tail_items > 0 and tail_items * tail_split <= sm_count
    base = {
        **PAIR_DESC,
        cute_flash.FLASH_PERSISTENT_KEY: False,
        # The list walk's direction (``_flash_flex_walk_step``).
        cute_flash.FLASH_CAUSAL_KV_ORDER_KEY: kv_order,
    }
    if epilogue.startswith("tma"):
        base = {
            **base,
            cute_flash.FLASH_EPI_TMA_KEY: True,
            cute_flash.FLASH_EPI_STG_KEY: False,
        }
    if epilogue == "tma_shared":
        # The shared softmax region: the merge indexes the workspace by the
        # runtime stage.
        base = {**base, cute_flash.FLASH_SOFTMAX_REGION_KEY: "shared"}
    if epilogue == "stg_register_words":
        # Two words without the host words table: the register walk trims
        # both words.
        base = {**base, cute_flash.FLASH_FLEX_ITEM_WORDS_KEY: False}
    plain_fn, plain_cfg = _compile_flex(args, base)
    tail_fn, tail_cfg = _compile_flex(
        args,
        {**base, cute_flash.FLASH_FLEX_TAIL_SPLIT_KEY: tail_split},
        expect_in_code="if flash_pid >= _flash_tail_base:",
    )
    if epilogue.startswith("tma"):
        assert plain_cfg.epi_tma and tail_cfg.epi_tma and q_seq % 256 == 0
    if epilogue == "tma_shared":
        assert tail_cfg.softmax_region == "shared"
    if epilogue == "stg_register_words":
        assert not tail_cfg.flex_item_words and kv_seq // 128 > 32
    assert plain_cfg.causal_kv_order == kv_order == tail_cfg.causal_kv_order
    assert plain_cfg.flex_tail_split == 0 and tail_cfg.flex_tail_split == tail_split
    out_plain, lse_plain = plain_fn(*args)
    out_tail, lse_tail = tail_fn(*args)
    torch.cuda.synchronize()
    out_ref, lse_ref = _reference(
        q, k, v, None, block_mask, enable_gqa=kv_heads != heads
    )
    _assert_close_to_reference(out_tail, lse_tail, out_ref, lse_ref)
    torch.testing.assert_close(
        out_tail.float(), out_plain.float(), atol=1e-2, rtol=1e-2
    )
    finite = torch.isfinite(lse_plain)
    assert torch.equal(finite, torch.isfinite(lse_tail))
    torch.testing.assert_close(lse_tail[finite], lse_plain[finite], atol=1e-3, rtol=0)
    assert torch.equal(lse_tail[~finite], lse_plain[~finite])
    for _ in range(3):
        out_again, lse_again = tail_fn(*args)
        torch.cuda.synchronize()
        assert torch.equal(out_again, out_tail)
        assert torch.equal(lse_again, lse_tail)


def _tail_grid(
    q_seq: int, bh_total: int, tail_split: int, *, kv_heads: int | None = None
) -> tuple[tuple[Any, ...], Any, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """A tail-split grid: ``bh_total`` batch-heads of ``q_seq`` query rows
    over 2048 keys under a random table mask (an empty row in it), with the
    item count's last partial wave split ``tail_split`` ways on this device."""
    sm_count = torch.cuda.get_device_properties(DEVICE).multi_processor_count
    heads = next(h for h in (4, 3, 2, 1) if bh_total % h == 0)
    batch = bh_total // heads
    kv_seq = 2048
    torch.manual_seed(7)
    rows, num_kv = -(-q_seq // 128), kv_seq // 128
    table = (torch.rand(batch, heads, rows, num_kv, device=DEVICE) < 0.6).to(
        torch.int32
    )
    table[0, heads - 1, min(3, rows - 1)] = 0  # an empty row

    def table_mask(b: Any, h: Any, q_idx: Any, kv_idx: Any) -> Any:
        return hl.load(table, [b, h, q_idx // 128, kv_idx // 128]) != 0

    def table_mask_ref(b: Any, h: Any, q_idx: Any, kv_idx: Any) -> Any:
        return table[b, h, q_idx // 128, kv_idx // 128] != 0

    q, k, v = _qkv(batch, heads, q_seq, kv_seq, kv_heads=kv_heads)
    block_mask = create_block_mask(
        table_mask_ref,
        batch,
        heads,
        q_seq,
        kv_seq,
        device=DEVICE,
        BLOCK_SIZE=(128, 128),
    )
    args = _flex_args(
        q,
        k,
        v,
        _identity,
        block_mask,
        mask_mod=table_mask,
        enable_gqa=kv_heads is not None,
    )
    items = batch * heads * -(-q_seq // 256)
    waves_full, tail_items = divmod(items, sm_count)
    assert waves_full >= 1 and tail_items > 0 and tail_items * tail_split <= sm_count, (
        items,
        sm_count,
    )
    return args, block_mask, (q, k, v)


@functools.cache
def _tail_timeout_kernels() -> tuple[Any, ...]:
    """The grid of the forced-timeout tests and its two kernels: one config
    rendered with the default 1024 polls of the generation word (the free
    run) and with none (the forced timeout).  The two share a workspace."""
    sm_count = torch.cuda.get_device_properties(DEVICE).multi_processor_count
    args, block_mask, (q, k, v) = _tail_grid(2048 - 64, sm_count // 8 + 2, 4)
    base = {**PAIR_DESC, cute_flash.FLASH_PERSISTENT_KEY: False}
    free_fn, _ = _compile_flex(
        args,
        {**base, cute_flash.FLASH_FLEX_TAIL_SPLIT_KEY: 4},
        expect_in_code="flash_split_polls < cutlass.Int32(1024)",
    )
    with patch.dict(os.environ, {"HELION_CUTE_FLASH_FLEX_TAIL_SPIN_POLLS": "0"}):
        # The same config renders differently under the patched environment:
        # a fresh kernel keeps it out of the shared compile cache.
        timeout_fn, _ = _compile_flex(
            args,
            {**base, cute_flash.FLASH_FLEX_TAIL_SPLIT_KEY: 4},
            expect_in_code="flash_split_polls < cutlass.Int32(0)",
            kernel=_fresh_flex_kernel(),
        )
    return args, block_mask, (q, k, v), free_fn, timeout_fn


@skipIfNotCUDA()
@onlyBackends(["cute"])
@_MULTI_COMPILE_TIMEOUT
def test_tail_split_forced_timeout_leaves_the_merge_to_the_last_arriver() -> None:
    """A tail unit polls the generation word a bounded number of times
    before it gives its slice up; at 0 polls (``HELION_CUTE_FLASH_FLEX_TAIL
    _SPIN_POLLS``, read at render time) no unit but the item's last arriver
    merges anything, and that unit claims and merges every slice: the
    output is bitwise the free run's (whose units each merge their own),
    and repeat launches are bitwise."""
    args, block_mask, (q, k, v), free_fn, timeout_fn = _tail_timeout_kernels()
    out_free, lse_free = free_fn(*args)
    out_timeout, lse_timeout = timeout_fn(*args)
    torch.cuda.synchronize()
    out_ref, lse_ref = _reference(q, k, v, None, block_mask)
    _assert_close_to_reference(out_timeout, lse_timeout, out_ref, lse_ref)
    assert torch.equal(out_timeout, out_free)
    assert torch.equal(lse_timeout, lse_free)
    for _ in range(3):
        out_again, lse_again = timeout_fn(*args)
        torch.cuda.synchronize()
        assert torch.equal(out_again, out_free)
        assert torch.equal(lse_again, lse_free)


@skipIfNotCUDA()
@onlyBackends(["cute"])
@_MULTI_COMPILE_TIMEOUT
def test_tail_split_does_not_take_a_rank_of_an_earlier_launch() -> None:
    """A tail unit that runs out of polls waits for its own arrival rank.
    The rank words of the workspace are never reset: a rank carries the
    generation of the launch that wrote it, and one that an earlier launch
    left behind is not this launch's.  The ranks planted here in every rank
    word are such leftovers (the rank before the last, the last and the
    first, under the generation that the launch before left, and under
    none); a unit that took one made neither its last poll nor the sweep,
    and no unit merged its group.

    The sweep is checked by what it leaves in the workspace: at 0 polls no
    unit but the last arriver sets a claim bit, and its sweep sets them all,
    so a launch that completes leaves every claim bit set in the word of
    each group that a launch bumps.  The outputs are checked as well.  The
    launches have a query and a value tensor of their own, so that no block
    that another test released holds their output, and this test fills its
    outputs with NaN before it releases them, the first launch's included:
    whichever block the allocator hands a launch, in this run of the test
    or in a second one in the same process, a row that the launch leaves
    unwritten differs from the first launch's."""
    args, _block_mask, (q, _k, v), _free_fn, timeout_fn = _tail_timeout_kernels()
    generator = torch.Generator(device=DEVICE).manual_seed(11)
    q_own, v_own = (
        torch.randn(like.shape, generator=generator, device=DEVICE).to(like.dtype)
        for like in (q, v)
    )
    args = (q_own, args[1], v_own, *args[3:])

    def launch() -> tuple[torch.Tensor, torch.Tensor]:
        out, lse = timeout_fn(*args)
        torch.cuda.synchronize()
        return out, lse

    def release(out: torch.Tensor, lse: torch.Tensor) -> None:
        out.fill_(float("nan"))
        lse.fill_(float("nan"))

    # A workspace of this test's own: the kernel's first launch builds it.
    with patch.dict(flash_flex._FLEX_SPLIT_WORKSPACE_CACHE, clear=True):
        out_first, lse_first = launch()
        ((key, workspace),) = flash_flex._FLEX_SPLIT_WORKSPACE_CACHE.items()
        _device, _stream, items, splits, head_dim_v, banks = key
        partial, stats, counters = flash_flex.flex_split_workspace_elems(
            items, splits, head_dim_v, banks
        )
        bank = items * 2 * 4
        assert splits == 4 and counters == bank * banks
        words = workspace[partial + stats :].view(torch.int32)
        generations = words[bank : 2 * bank]
        ranks = words[2 * bank :].view(bank, splits)
        # The groups that a launch bumps: the four of every live stage.
        seen = generations.clone()
        again = launch()
        live = generations != seen
        claims = (1 << splits) - 1
        assert live.any()
        assert bool(((generations[live] & claims) == claims).all())
        assert torch.equal(again[0], out_first) and torch.equal(again[1], lse_first)
        release(*again)
        del again
        for tagged in (True, False):
            for stale in (splits - 1, splits, 1):
                # What the launch before left: its rank under the generation
                # that its bump wrote, which the words hold now.
                left = (generations >> 12) << 12 if tagged else generations * 0
                ranks[:] = left[:, None] | stale
                out, lse = launch()
                # The sweep itself: a last arriver that took a planted rank
                # made none, and its groups' words hold the bump alone.
                swept = (generations[live] & claims) == claims
                assert bool(swept.all()), (tagged, stale)
                assert not out.isnan().any() and not lse.isnan().any(), (tagged, stale)
                assert torch.equal(out, out_first), (tagged, stale)
                assert torch.equal(lse, lse_first), (tagged, stale)
                release(out, lse)
                del out, lse
        release(out_first, lse_first)


@skipIfNotCUDA()
@onlyBackends(["cute"])
@_MULTI_COMPILE_TIMEOUT
def test_tail_split_with_an_empty_last_stage_and_eight_units() -> None:
    """A query length whose last pair has no second tile (``q_seq % 256 <=
    128``): the dead stage stores no partial, counts no arrival and merges
    nothing on any unit, at the widest split (8) over a one-wave-plus-tail
    grid; within the merge's rounding of the unsplit grid, repeat launches
    bitwise."""
    sm_count = torch.cuda.get_device_properties(DEVICE).multi_processor_count
    q_seq = 2048 + 64
    pairs = -(-q_seq // 256)
    # One full wave plus the smallest tail eight units of which fit the SMs.
    bh_total = next(
        bh
        for bh in range(1, 4 * sm_count)
        if bh * pairs > sm_count and 0 < (bh * pairs) % sm_count <= sm_count // 8
    )
    args, block_mask, (q, k, v) = _tail_grid(q_seq, bh_total, 8)
    base = {**PAIR_DESC, cute_flash.FLASH_PERSISTENT_KEY: False}
    plain_fn, _ = _compile_flex(args, base)
    tail_fn, tail_cfg = _compile_flex(
        args, {**base, cute_flash.FLASH_FLEX_TAIL_SPLIT_KEY: 8}
    )
    assert tail_cfg.flex_tail_split == 8
    out_plain, lse_plain = plain_fn(*args)
    out_tail, lse_tail = tail_fn(*args)
    torch.cuda.synchronize()
    out_ref, lse_ref = _reference(q, k, v, None, block_mask)
    _assert_close_to_reference(out_tail, lse_tail, out_ref, lse_ref)
    torch.testing.assert_close(
        out_tail.float(), out_plain.float(), atol=1e-2, rtol=1e-2
    )
    finite = torch.isfinite(lse_plain)
    assert torch.equal(finite, torch.isfinite(lse_tail))
    torch.testing.assert_close(lse_tail[finite], lse_plain[finite], atol=1e-3, rtol=0)
    for _ in range(3):
        out_again, lse_again = tail_fn(*args)
        torch.cuda.synchronize()
        assert torch.equal(out_again, out_tail)
        assert torch.equal(lse_again, lse_tail)


@skipIfNotCUDA()
@onlyBackends(["cute"])
def test_tail_split_gqa_grid_replays_under_a_cuda_graph() -> None:
    """Grouped-query heads (two query heads per key head) with a tail split
    of 4; a CUDA-graph capture of the launch (the workspace and its counters
    captured with it) replays the eager result bitwise, three times."""
    sm_count = torch.cuda.get_device_properties(DEVICE).multi_processor_count
    # The fewest batch-heads in fours (two query heads per KV head) past one
    # full wave of eight items each: 20 on 148 SMs and on 152.
    bh_total = next(bh for bh in range(4, 4 * sm_count, 4) if 8 * bh > sm_count)
    args, block_mask, (q, k, v) = _tail_grid(2048 - 64, bh_total, 4, kv_heads=2)
    base = {**PAIR_DESC, cute_flash.FLASH_PERSISTENT_KEY: False}
    tail_fn, tail_cfg = _compile_flex(
        args, {**base, cute_flash.FLASH_FLEX_TAIL_SPLIT_KEY: 4}
    )
    assert tail_cfg.flex_tail_split == 4
    out_tail, lse_tail = tail_fn(*args)
    torch.cuda.synchronize()
    out_ref, lse_ref = _reference(q, k, v, None, block_mask, enable_gqa=True)
    _assert_close_to_reference(out_tail, lse_tail, out_ref, lse_ref)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        graph_out, graph_lse = tail_fn(*args)
    for _ in range(3):
        graph_out.fill_(0)
        graph_lse.fill_(0)
        graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(graph_out, out_tail)
        assert torch.equal(graph_lse, lse_tail)


@skipIfNotCUDA()
@_MULTI_COMPILE_TIMEOUT
@pytest.mark.parametrize(
    ("q_seq", "kv_seq", "body", "dead_split"),
    [
        pytest.param(64, 2176, STAGED_ASC, False, id="m64-staged"),
        pytest.param(128, 2176, PAIR_DESC, False, id="m128-tma"),
        pytest.param(128, 8320, PAIR_DESC, True, id="m128-dead-split-three-words"),
        pytest.param(384, 2176, STAGED_ASC, True, id="m384-ragged-dead-split"),
        pytest.param(2048, 2048, PAIR_DESC, False, id="aligned-tma"),
        pytest.param(
            2048 + 128,
            2048,
            {**PAIR_DESC, cute_flash.FLASH_PERSISTENT_KEY: True},
            False,
            id="ragged-persistent",
        ),
    ],
)
def test_split_kv_walk_matches_the_unsplit_kernel(
    q_seq: int, kv_seq: int, body: dict[str, object], dead_split: bool
) -> None:
    """``cute_flash_kv_split``: every work item's KV walk over two or four
    CTAs, each walking a contiguous slice of the union walk and the last
    arriving warp of each 32-row group merging the partial outputs in split
    order. A random table mask with an empty row and an empty head (zeros
    and ``-inf``), ragged query lengths (M = 64, 128, 384, 2176), the
    dead-stage split on and off and the persistent item loop: within the
    merge's rounding of the unsplit kernel (another summation order, LSE
    within 1e-3; the empty rows bitwise) and close to torch; repeated
    launches agree bitwise (the arrival counters reset themselves).  Both
    split counts run against one compile of the unsplit kernel."""
    batch, heads = 4, 8
    torch.manual_seed(5)
    table = (
        torch.rand(batch, heads, -(-q_seq // 128), -(-kv_seq // 128), device=DEVICE)
        < 0.4
    ).to(torch.int32)
    table[0, 1, 0] = 0  # an empty row
    table[1, 3] = 0  # an empty head
    if q_seq >= 256:
        table[2, 5, 1] = 0  # a dead second stage of a live first stage

    def table_mask(b: Any, h: Any, q_idx: Any, kv_idx: Any) -> Any:
        return hl.load(table, [b, h, q_idx // 128, kv_idx // 128]) != 0

    def table_mask_ref(b: Any, h: Any, q_idx: Any, kv_idx: Any) -> Any:
        return table[b, h, q_idx // 128, kv_idx // 128] != 0

    q, k, v = _qkv(batch, heads, q_seq, kv_seq)
    block_mask = create_block_mask(
        table_mask_ref,
        batch,
        heads,
        q_seq,
        kv_seq,
        device=DEVICE,
        BLOCK_SIZE=(128, 128),
    )
    args = _flex_args(q, k, v, _identity, block_mask, mask_mod=table_mask)
    base = {
        **body,
        cute_flash.FLASH_FLEX_SKIP_ABSENT_KEY: dead_split,
        cute_flash.FLASH_FLEX_DEAD_STAGE_SPLIT_KEY: dead_split,
    }
    one_fn, one_cfg = _compile_flex(args, {**base, cute_flash.FLASH_KV_SPLIT_KEY: 1})
    assert one_cfg.kv_split == 1
    out_one, lse_one = one_fn(*args)
    torch.cuda.synchronize()
    out_ref, lse_ref = _reference(q, k, v, None, block_mask)
    finite = torch.isfinite(lse_one)
    for kv_split in (2, 4):
        split_fn, split_cfg = _compile_flex(
            args, {**base, cute_flash.FLASH_KV_SPLIT_KEY: kv_split}
        )
        assert split_cfg.kv_split == kv_split
        assert split_cfg.flex_dead_stage_split is dead_split
        out_split, lse_split = split_fn(*args)
        torch.cuda.synchronize()
        _assert_close_to_reference(out_split, lse_split, out_ref, lse_ref)
        torch.testing.assert_close(
            out_split.float(), out_one.float(), atol=1e-2, rtol=1e-2
        )
        assert torch.equal(finite, torch.isfinite(lse_split))
        torch.testing.assert_close(
            lse_split[finite], lse_one[finite], atol=1e-3, rtol=0
        )
        assert torch.equal(lse_split[~finite], lse_one[~finite])
        assert torch.all(out_split[~finite] == 0)
        for _ in range(3):
            out_again, lse_again = split_fn(*args)
            torch.cuda.synchronize()
            assert torch.equal(out_again, out_split), kv_split
            assert torch.equal(lse_again, lse_split), kv_split


def _copy_tables(args: tuple[Any, ...], block_mask: Any) -> None:
    """Rewrite the kernel's four tables in place from ``block_mask``."""
    full_num = block_mask.full_kv_num_blocks
    full_idx = block_mask.full_kv_indices
    if full_num is None or full_idx is None:
        full_num = torch.zeros_like(block_mask.kv_num_blocks)
        full_idx = torch.zeros_like(block_mask.kv_indices)
    for target, source in zip(
        args[4:8],
        (block_mask.kv_num_blocks, block_mask.kv_indices, full_num, full_idx),
        strict=True,
    ):
        target.copy_(source)


@skipIfNotCUDA()
@onlyBackends(["cute"])
@pytest.mark.parametrize("early_qk", [True, False], ids=["early_qk", "item_order"])
def test_persistent_list_walk_is_bitwise_the_grid_and_follows_table_rewrites(
    early_qk: bool,
) -> None:
    batch, heads, seq = 2, 4, 2048 + 128  # a ragged last pair: 9 pairs, 17 rows
    rows = num_kv = -(-seq // 128)
    torch.manual_seed(2)
    table = (torch.rand(batch, heads, rows, num_kv, device=DEVICE) < 0.35).to(
        torch.int32
    )
    table[0, 1, 2:4] = 0  # an empty pair
    table[1, 3] = 0  # an empty head

    def table_mask(b: Any, h: Any, q_idx: Any, kv_idx: Any) -> Any:
        return hl.load(table, [b, h, q_idx // 128, kv_idx // 128]) != 0

    def table_mask_ref(b: Any, h: Any, q_idx: Any, kv_idx: Any) -> Any:
        return table[b, h, q_idx // 128, kv_idx // 128] != 0

    q, k, v = _qkv(batch, heads, seq, seq)
    block_mask = create_block_mask(
        table_mask_ref, batch, heads, seq, seq, device=DEVICE, BLOCK_SIZE=(128, 128)
    )
    args = _flex_args(q, k, v, _identity, block_mask, mask_mod=table_mask)
    fn_grid, _ = _compile_flex(args, PAIR_DESC)
    fn_persistent, resolved = _compile_flex(
        args,
        {
            **PAIR_DESC,
            cute_flash.FLASH_PERSISTENT_KEY: True,
            cute_flash.FLASH_FLEX_EARLY_QK_KEY: early_qk,
        },
        expect_in_code="flash_tile_next = flash_tile_id + flash_grid_dim"
        if early_qk
        else None,
    )
    assert resolved.persistent and resolved.persistent_loop == "while"
    assert resolved.flex_early_qk is early_qk

    def check() -> None:
        out, lse = fn_grid(*args)
        out_p, lse_p = fn_persistent(*args)
        torch.cuda.synchronize()
        assert torch.equal(out_p, out)
        finite = torch.isfinite(lse)
        assert torch.equal(finite, torch.isfinite(lse_p))
        assert torch.equal(lse_p[finite], lse[finite])
        out_ref, lse_ref = _reference(q, k, v, None, block_mask)
        _assert_close_to_reference(out_p, lse_p, out_ref, lse_ref)

    check()
    # The item order is rebuilt from the tables' version counters: a sparser
    # mask written in place (new counts, new longest-first order) is followed
    # without recompiling.
    table.copy_(torch.rand(batch, heads, rows, num_kv, device=DEVICE) < 0.15)
    table[0, 0] = 0
    block_mask = create_block_mask(
        table_mask_ref, batch, heads, seq, seq, device=DEVICE, BLOCK_SIZE=(128, 128)
    )
    _copy_tables(args, block_mask)
    check()


def _stage1_tail_absent(num_kv: int) -> Callable[..., Any]:
    """Even query tiles (stage 0) see every KV tile; odd query tiles (stage
    1) see all but the two highest: on the descending walk every item's
    first tile is absent for stage 1 and its last tile live for it. (One
    pointwise relation of both indices: a q-only term or-ed with a kv-only
    term is not a flex hook region.)"""

    def mask(b: Any, h: Any, q_idx: Any, kv_idx: Any) -> Any:
        return kv_idx // 128 + (q_idx // 128) % 2 * 2 < num_kv

    return mask


@skipIfNotCUDA()
@onlyBackends(["cute"])
@pytest.mark.parametrize(
    "structured", [True, False], ids=["stage1_tail_absent", "random_table"]
)
def test_persistent_early_qk_wraps_items_under_the_absent_stage_skip(
    structured: bool,
) -> None:
    """The early next-item QK0 with ``cute_flash_flex_skip_absent`` on a grid
    every CTA of which walks at least two items, so the hoisted head runs
    inside the loop (the 72-item shape above walks one item per CTA and
    never reaches it). That head set the walk's stage-1 liveness flag for
    the NEXT item's first tile between this item's last PV0 and PV1, so a
    last tile live for stage 1 followed by an item whose first tile is not
    lost its last PV1 (O1 short of that tile, silently). The structured mask
    makes that the case at every item boundary; the random table covers the
    rest. Bitwise the one-item grid with the skip and the persistent loop
    without it, and within tolerance of torch."""
    batch, seq = 2, 2048 + 128  # a ragged last pair: 9 pairs, 17 rows
    rows = num_kv = -(-seq // 128)
    pairs = -(-rows // 2)
    num_sm = torch.cuda.get_device_properties(DEVICE).multi_processor_count
    heads = -(-(2 * num_sm) // (batch * pairs))
    items = batch * heads * pairs
    assert items >= 2 * num_sm
    mask_dev: Callable[..., Any] | None = None
    if structured:
        mask_ref = _stage1_tail_absent(num_kv)
    else:
        torch.manual_seed(3)
        table = (torch.rand(batch, heads, rows, num_kv, device=DEVICE) < 0.35).to(
            torch.int32
        )
        table[0, 1, 2:4] = 0  # an empty pair

        def table_mask(b: Any, h: Any, q_idx: Any, kv_idx: Any) -> Any:
            return hl.load(table, [b, h, q_idx // 128, kv_idx // 128]) != 0

        def table_mask_ref(b: Any, h: Any, q_idx: Any, kv_idx: Any) -> Any:
            return table[b, h, q_idx // 128, kv_idx // 128] != 0

        mask_ref, mask_dev = table_mask_ref, table_mask
    q, k, v = _qkv(batch, heads, seq, seq)
    block_mask = create_block_mask(
        mask_ref, batch, heads, seq, seq, device=DEVICE, BLOCK_SIZE=(128, 128)
    )
    args = _flex_args(q, k, v, _identity, block_mask, mask_mod=mask_dev)
    skip = {cute_flash.FLASH_FLEX_SKIP_ABSENT_KEY: True}
    fn_grid, grid_cfg = _compile_flex(args, {**PAIR_DESC, **skip})
    assert grid_cfg.flex_skip_absent and not grid_cfg.persistent
    early = {
        **PAIR_DESC,
        cute_flash.FLASH_PERSISTENT_KEY: True,
        cute_flash.FLASH_FLEX_EARLY_QK_KEY: True,
    }
    fn_skip, cfg_skip = _compile_flex(
        args,
        {**early, **skip},
        expect_in_code=(
            "flash_flex_pv_issue1 = flash_flex_pv_last1 | cutlass.Int32(flash_o_zero1)"
        ),
    )
    assert cfg_skip.persistent and cfg_skip.flex_early_qk and cfg_skip.flex_skip_absent
    # The persistent grid is capped at the SMs' CTAs: every CTA wraps.
    assert items > num_sm * cfg_skip.persistent_ctas_per_sm
    fn_dense, cfg_dense = _compile_flex(
        args, early, expect_in_code="flash_tile_next = flash_tile_id + flash_grid_dim"
    )
    assert cfg_dense.flex_early_qk and not cfg_dense.flex_skip_absent
    out, lse = fn_grid(*args)
    out_skip, lse_skip = fn_skip(*args)
    out_dense, lse_dense = fn_dense(*args)
    torch.cuda.synchronize()
    finite = torch.isfinite(lse)
    for out_x, lse_x in ((out_skip, lse_skip), (out_dense, lse_dense)):
        assert torch.equal(out_x, out)
        assert torch.equal(torch.isfinite(lse_x), finite)
        assert torch.equal(lse_x[finite], lse[finite])
    out_ref, lse_ref = _reference(q, k, v, None, block_mask)
    _assert_close_to_reference(out_skip, lse_skip, out_ref, lse_ref)


# The campaign cell whose persistent list-walk seed deadlocked (causal, b4
# h16 s4096 d128, BlockMask 128): 1024 items over a 148-CTA grid.
_EARLY_QK_ORDER1_SHAPE = (4, 16, 4096, 128)
_EARLY_QK_ORDER1_OK = "EARLY_QK_ORDER1_OK"


def _early_qk_order1_child() -> None:
    """The body of ``test_persistent_early_qk_with_first_load_order_1_completes``
    (run in a subprocess): the persistent early-QK kernel with the loader's
    order 1 (K0, V0, Q0, Q1) and the two-stage K/V ring, against the
    one-item grid of the same body."""
    batch, heads, seq, head_dim = _EARLY_QK_ORDER1_SHAPE
    torch.manual_seed(0)
    q, k, v = (
        torch.randn(batch, heads, seq, head_dim, dtype=torch.bfloat16, device=DEVICE)
        for _ in range(3)
    )
    block_mask = create_block_mask(
        _causal, batch, heads, seq, seq, device=DEVICE, BLOCK_SIZE=(128, 128)
    )
    args = _flex_args(q, k, v, _identity, block_mask)
    body = {
        **PAIR_DESC,
        cute_flash.FLASH_KV_STAGE_KEY: 2,
        cute_flash.FLASH_FIRST_LOAD_ORDER_KEY: 1,
    }
    fn_grid, grid_cfg = _compile_flex(args, body)
    assert grid_cfg.first_load_order == 1 and grid_cfg.kv_stage == 2
    fn_persistent, cfg = _compile_flex(
        args,
        {
            **body,
            cute_flash.FLASH_PERSISTENT_KEY: True,
            cute_flash.FLASH_FLEX_EARLY_QK_KEY: True,
        },
        expect_in_code="flash_tile_next = flash_tile_id + flash_grid_dim",
    )
    assert cfg.persistent and cfg.flex_early_qk and cfg.kv_stage == 2
    # The early head takes the loader's order 3 (K0, Q0, V0, Q1).
    assert cfg.first_load_order == 3
    out, lse = fn_grid(*args)
    out_p, lse_p = fn_persistent(*args)
    torch.cuda.synchronize()
    assert torch.equal(out_p, out)
    assert torch.equal(lse_p, lse)
    print(_EARLY_QK_ORDER1_OK, flush=True)


@skipIfNotCUDA()
@onlyBackends(["cute"])
def test_persistent_early_qk_with_first_load_order_1_completes() -> None:
    """The early next-item QK0 hoists the MMA warp's waits for the next
    item's Q0 and K0 ahead of its last PV1, which still holds this item's
    last V slot. With the loader's order 1 (K0, V0, Q0, Q1) and the
    two-stage aliased K/V ring the loader blocked on the next V0's slot
    before issuing Q0: the loader waiting on the MMA's PV1, the MMA on the
    loader's Q0, every CTA that wraps (the 4K causal campaign cells hung on
    their persistent seed). The resolver now gives the early head order 3
    (K0, Q0, V0, Q1). The cell runs in a subprocess under a timeout so a
    reintroduced deadlock fails the suite instead of hanging it."""
    code = (
        "import importlib.util, sys\n"
        f"spec = importlib.util.spec_from_file_location('flex_gpu_child', {str(Path(__file__).resolve())!r})\n"
        "module = importlib.util.module_from_spec(spec)\n"
        "sys.modules['flex_gpu_child'] = module\n"
        "spec.loader.exec_module(module)\n"
        "module._early_qk_order1_child()\n"
    )
    env = {**os.environ, "HELION_BACKEND": "cute"}
    try:
        proc = subprocess.run(
            [sys.executable, "-c", code],
            capture_output=True,
            text=True,
            timeout=600,
            env=env,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        tail = (
            (exc.stderr or b"")[-2000:] if isinstance(exc.stderr, bytes) else exc.stderr
        )
        raise AssertionError(
            f"the persistent early-QK kernel did not complete (deadlock): {tail!r}"
        ) from exc
    assert proc.returncode == 0, proc.stderr[-4000:]
    assert _EARLY_QK_ORDER1_OK in proc.stdout, proc.stdout[-2000:]


def _dilated(b: Any, h: Any, q_idx: Any, kv_idx: Any) -> Any:
    diff = torch.abs(q_idx - kv_idx)
    return (diff <= 512) & (diff % 2 == 0)


def _temporal(b: Any, h: Any, q_idx: Any, kv_idx: Any) -> Any:
    q_tok = (q_idx - 128) % 512
    kv_tok = (kv_idx - 128) % 512
    return (kv_idx < 128) | (q_idx < 128) | (torch.abs(q_tok - kv_tok) < 64)


@skipIfNotCUDA()
@onlyBackends(["cute"])
@pytest.mark.parametrize("mask", [_dilated, _temporal], ids=["dilated", "temporal"])
@pytest.mark.parametrize(
    "overrides", [PAIR_DESC, STAGED_ASC], ids=["pair_desc", "staged_asc"]
)
def test_keep_word_mask_form_is_bitwise_the_element_form(
    mask: Callable[..., Any], overrides: dict[str, object]
) -> None:
    """``cute_flash_flex_mask_form``: the per-chunk keep word (lane intervals,
    the parity pattern, lane-affine remainders, the tile-uniform ``kv < 128``)
    applied through the R2P select chain writes the same ``-inf`` pattern as
    the per-element predicate, at 16- and 32-column chunks and with a
    half-live last pair; both match torch."""
    batch, heads, seq = 2, 4, 2048 + 128
    q, k, v = _qkv(batch, heads, seq, seq)
    block_mask = create_block_mask(
        mask, batch, heads, seq, seq, device=DEVICE, BLOCK_SIZE=(128, 128)
    )
    args = _flex_args(q, k, v, _identity, block_mask)
    results: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    for form in ("bitmask", "element"):
        fn, resolved = _compile_flex(
            args, {**overrides, cute_flash.FLASH_FLEX_MASK_FORM_KEY: form}
        )
        assert resolved.flex_mask_form == form
        out, lse = fn(*args)
        torch.cuda.synchronize()
        results[form] = (out, lse)
    out, lse = results["bitmask"]
    assert torch.equal(out, results["element"][0])
    assert torch.equal(lse, results["element"][1])
    out_ref, lse_ref = _reference(q, k, v, None, block_mask)
    _assert_close_to_reference(out, lse, out_ref, lse_ref)


@skipIfNotCUDA()
@_MULTI_COMPILE_TIMEOUT
@pytest.mark.parametrize(
    ("persistent", "seq"),
    [(False, 2048), (True, 2048), (False, 16384), (True, 16384)],
    ids=["grid_words", "persistent_words", "grid_cursor", "persistent_cursor"],
)
def test_shared_softmax_region_is_bitwise_the_per_stage_regions(
    persistent: bool, seq: int
) -> None:
    """``cute_flash_softmax_region="shared"``: one softmax region for both
    query stages (the stage a warp-uniform runtime value) gives the same
    output and LSE as the two per-stage regions with the same exp cadence,
    on a mask-only walk with partial, full and absent tiles, over the
    register words (2K) and the host words table's cursor (16K), on the
    grid and the persistent walks. (One CTA per pair: the split-KV walk
    the small 2K grid defaults to keeps the per-stage regions.)"""
    batch, heads = (2, 4) if seq == 2048 else (1, 2)
    q, k, v = _qkv(batch, heads, seq, seq)
    block_mask = create_block_mask(
        _band, batch, heads, seq, seq, device=DEVICE, BLOCK_SIZE=(128, 128)
    )
    args = _flex_args(q, k, v, _identity, block_mask)
    base = {
        cute_flash.FLASH_PERSISTENT_KEY: persistent,
        cute_flash.FLASH_KV_SPLIT_KEY: 1,
        cute_flash.FLASH_E2E_SCHEDULE_KEY: "16/6",
        cute_flash.FLASH_E2E_OFFSET0_KEY: 3,
        cute_flash.FLASH_E2E_OFFSET_KEY: 3,
    }
    fn, resolved = _compile_flex(args, base)
    assert resolved.softmax_region == "per_stage"
    out_ref, lse_ref = fn(*args)
    torch.cuda.synchronize()
    fn, resolved = _compile_flex(
        args,
        {**base, cute_flash.FLASH_SOFTMAX_REGION_KEY: "shared"},
        expect_in_code="flash_stage = cute.arch.make_warp_uniform(warp_idx // 4)",
    )
    assert resolved.softmax_region == "shared"
    out, lse = fn(*args)
    torch.cuda.synchronize()
    assert torch.equal(out, out_ref)
    assert torch.equal(lse, lse_ref)


def _score_table_mod(table: torch.Tensor) -> Callable[..., Any]:
    """A per-(row, column) score bias ``table[q, kv]`` (a row-strided table
    load in the score hook: a coalescible run, so the hook runs on every
    tile and stages through the per-warp cooperative ring)."""

    def score_mod(score: Any, b: Any, h: Any, q_idx: Any, kv_idx: Any) -> Any:
        return score + hl.load(table, [q_idx, kv_idx]).to(torch.float32)

    return score_mod


def _keep_table_masks(
    keep: torch.Tensor,
) -> tuple[Callable[..., Any], Callable[..., Any]]:
    """A causal mask gated by a per-(row, column) table ``keep[q, kv]`` (a
    row-strided table load in the mask hook: the coalescible run the
    staging ring serves, and the prefetch's per-chunk table load): the
    Helion form for the kernel and the eager form for the BlockMask."""

    def helion_mask(b: Any, h: Any, q_idx: Any, kv_idx: Any) -> Any:
        return (q_idx >= kv_idx) & (hl.load(keep, [q_idx, kv_idx]) != 0)

    def torch_mask(b: Any, h: Any, q_idx: Any, kv_idx: Any) -> Any:
        return (q_idx >= kv_idx) & (keep[q_idx, kv_idx] != 0)

    return helion_mask, torch_mask


_SHARED_COVERAGE: dict[str, dict[str, object]] = {
    # The shapes and bodies the shared region must match per stage on.
    "ragged": {"seq": 1920},
    "fp16": {"dtype": torch.float16},
    "gqa": {"kv_heads": 2},
    "rep32_store": {
        "overrides": {
            cute_flash.FLASH_S_LOAD_REP_KEY: 32,
            cute_flash.FLASH_P_STORE_REP_KEY: 32,
            cute_flash.FLASH_SPLIT_P_ARRIVE_KEY: False,
        }
    },
    "mixed_store": {
        "overrides": {
            cute_flash.FLASH_P_STORE_REP_KEY: 32,
            cute_flash.FLASH_SPLIT_P_ARRIVE_KEY: True,
        }
    },
    "resident": {
        "overrides": {**RESIDENT_REP32, cute_flash.FLASH_S_RESIDENT_KEY: True}
    },
    "coalesced_mask": {
        "table_mask": True,
        "overrides": {
            cute_flash.FLASH_FLEX_ROLLED_CHUNKS_KEY: False,
            cute_flash.FLASH_FLEX_COALESCE_KEY: 64,
        },
        "expect": ("flex_coalesce", 64),
    },
    "prefetched_mask": {
        "table_mask": True,
        "overrides": {
            cute_flash.FLASH_FLEX_ROLLED_CHUNKS_KEY: False,
            cute_flash.FLASH_FLEX_PREFETCH_KEY: 32,
        },
        "expect": ("flex_prefetch", 32),
    },
    "coalesced_score": {
        "score_table": True,
        "overrides": {
            cute_flash.FLASH_FLEX_ROLLED_CHUNKS_KEY: False,
            cute_flash.FLASH_FLEX_COALESCE_KEY: 64,
        },
        "expect": ("flex_coalesce", 64),
    },
}


@skipIfNotCUDA()
@_MULTI_COMPILE_TIMEOUT
@pytest.mark.parametrize("case", sorted(_SHARED_COVERAGE), ids=sorted(_SHARED_COVERAGE))
def test_shared_softmax_region_coverage_is_bitwise_the_per_stage_regions(
    case: str,
) -> None:
    """The shared softmax region matches the per-stage regions bitwise on a
    ragged query length (the live-rows guard), fp16, grouped-query heads,
    the Rep32 and the mixed Rep32/Rep16 P stores, the resident PASS2, and
    the table-gated mask whose hook stages its rows through the per-warp
    cooperative ring (``cute_flash_flex_coalesce``: the ring is addressed by
    the runtime stage) or prefetches them (``cute_flash_flex_prefetch``),
    and a score region (a coalesced score table: the hook on every tile)."""
    spec = _SHARED_COVERAGE[case]
    batch, heads = 2, 4
    seq = int(spec.get("seq", 2048))
    kv_heads = spec.get("kv_heads")
    q, k, v = _qkv(
        batch,
        heads,
        seq,
        seq,
        kv_heads=kv_heads,  # pyrefly: ignore[bad-argument-type]
        dtype=spec.get("dtype", torch.bfloat16),  # pyrefly: ignore[bad-argument-type]
    )
    if spec.get("table_mask"):
        torch.manual_seed(1)
        keep = (torch.rand(seq, seq, device=DEVICE) < 0.7).to(torch.int32)
        helion_mask, torch_mask = _keep_table_masks(keep)
    else:
        helion_mask = torch_mask = _band
    score_mod: Callable[..., Any] = _identity
    if spec.get("score_table"):
        torch.manual_seed(2)
        score_mod = _score_table_mod(
            torch.randn(seq, seq, dtype=torch.bfloat16, device=DEVICE)
        )
    block_mask = create_block_mask(
        torch_mask, batch, heads, seq, seq, device=DEVICE, BLOCK_SIZE=(128, 128)
    )
    args = _flex_args(
        q,
        k,
        v,
        score_mod,
        block_mask,
        mask_mod=helion_mask,
        enable_gqa=kv_heads is not None,
    )
    base = {
        cute_flash.FLASH_KV_SPLIT_KEY: 1,
        cute_flash.FLASH_E2E_OFFSET0_KEY: 3,
        cute_flash.FLASH_E2E_OFFSET_KEY: 3,
        **spec.get("overrides", {}),  # pyrefly: ignore[bad-argument-type]
    }
    fn, resolved = _compile_flex(args, base)
    assert resolved.softmax_region == "per_stage"
    expect = spec.get("expect")
    if expect is not None:
        name, value = expect  # pyrefly: ignore[bad-assignment]
        assert getattr(resolved, name) == value, (name, getattr(resolved, name))
    out_ref, lse_ref = fn(*args)
    torch.cuda.synchronize()
    fn, resolved = _compile_flex(
        args,
        {**base, cute_flash.FLASH_SOFTMAX_REGION_KEY: "shared"},
        expect_in_code="flash_stage = cute.arch.make_warp_uniform(warp_idx // 4)",
    )
    assert resolved.softmax_region == "shared"
    if expect is not None:
        name, value = expect  # pyrefly: ignore[bad-assignment]
        assert getattr(resolved, name) == value
    if case == "coalesced_mask":
        assert resolved.flex_coalesce_slots  # the staging ring is in use
    out, lse = fn(*args)
    torch.cuda.synchronize()
    assert torch.equal(out, out_ref)
    assert torch.equal(lse, lse_ref)


def _window(width: int) -> Callable[..., Any]:
    def window(b: Any, h: Any, q_idx: Any, kv_idx: Any) -> Any:
        return (q_idx >= kv_idx) & (q_idx - kv_idx <= width)

    return window


def _documents_320(b: Any, h: Any, q_idx: Any, kv_idx: Any) -> Any:
    # 320-token documents (not a multiple of the tile): every boundary tile
    # is partial with whole-warp kept rows on one side, but the keep-word
    # peephole has no lane word for the ``// 320`` equality (element form).
    return (q_idx // 320) == (kv_idx // 320)


# (name: batch, heads, kv_heads, q_seq, kv_seq, mask, config overrides,
# dtype, whether the knob renders the plain hook: a table gather or a
# predicate the keep-word peephole does not fold (``// 320``), or no mask).
_FAST_FULL_CASES: dict[str, tuple[Any, ...]] = {
    # 2000 (even, both stages of the last pair partly live) and 3001 (odd:
    # the unaligned epilogue); longer even lengths repeat 2000's last pair.
    "ragged_causal_2000": (2, 2, 2, 2000, 2000, _causal, {}, torch.bfloat16, False),
    "ragged_causal_3001": (1, 2, 2, 3001, 3001, _causal, {}, torch.bfloat16, False),
    "ragged_causal_fp16": (2, 2, 2, 2000, 2000, _causal, {}, torch.float16, False),
    "ragged_causal_resident": (
        2,
        2,
        2,
        2000,
        2000,
        _causal,
        {cute_flash.FLASH_S_RESIDENT_KEY: True, cute_flash.FLASH_S_LOAD_REP_KEY: 32},
        torch.bfloat16,
        False,
    ),
    "ragged_causal_shared_region": (
        2,
        2,
        2,
        2000,
        2000,
        _causal,
        {cute_flash.FLASH_SOFTMAX_REGION_KEY: "shared"},
        torch.bfloat16,
        False,
    ),
    "causal_diagonal": (2, 2, 2, 2048, 2048, _causal, {}, torch.bfloat16, False),
    # A window inside one pair (its two partial edges meet) and one wider
    # than a pair (full tiles between them); 512 falls between the two.
    "window_256": (2, 2, 2, 2048, 2048, _window(256), {}, torch.bfloat16, False),
    "window_1024": (2, 2, 2, 2048, 2048, _window(1024), {}, torch.bfloat16, False),
    "band": (2, 4, 4, 2048, 2048, _band, {}, torch.bfloat16, False),
    "band_gqa_persistent": (
        2,
        8,
        2,
        2048,
        2048,
        _band,
        {cute_flash.FLASH_PERSISTENT_KEY: True},
        torch.bfloat16,
        False,
    ),
    "documents_320": (2, 2, 2, 2048, 2048, _documents_320, {}, torch.bfloat16, True),
    "documents_table": (2, 2, 2, 2048, 2048, None, {}, torch.bfloat16, True),
    "whisper_noop_ragged": (
        2,
        2,
        2,
        448,
        1500,
        noop_mask,
        {},
        torch.bfloat16,
        True,
    ),
}


@skipIfNotCUDA()
@onlyBackends(["cute"])
@_MULTI_COMPILE_TIMEOUT
@pytest.mark.parametrize("case", list(_FAST_FULL_CASES))
def test_flex_hook_fast_full_is_bitwise_the_plain_hook(case: str) -> None:
    """``cute_flash_flex_hook_fast_full``: a warp whose rows keep every
    column of a partial tile takes the step's dense path, which is the same
    values in the same places: the same output and LSE as the plain hook on
    ragged causal lengths (every tile of the ragged query row is a partial
    tile for torch; two-pass, resident and shared-region bodies, fp16), the
    causal diagonal, sliding windows of three widths, a band, a GQA band on
    the persistent walk.  Document masks (a table gather, or ``// 320``
    which the keep-word peephole does not fold) and a mask-less ragged cross
    attention (Whisper's 448 x 1500) keep the plain hook: the knob renders
    the same code."""
    batch, heads, kv_heads, q_seq, kv_seq, mask, base, dtype, plain = _FAST_FULL_CASES[
        case
    ]
    mask_arg: Callable[..., Any] | None = None
    if mask is None:
        doc = (torch.arange(q_seq, device=DEVICE) // 320).to(torch.int32)

        def documents_table(b: Any, h: Any, q_idx: Any, kv_idx: Any) -> Any:
            return hl.load(doc, [q_idx]) == hl.load(doc, [kv_idx])

        def documents_table_ref(b: Any, h: Any, q_idx: Any, kv_idx: Any) -> Any:
            return doc[q_idx] == doc[kv_idx]

        mask, mask_arg = documents_table_ref, documents_table
    q, k, v = _qkv(batch, heads, q_seq, kv_seq, kv_heads=kv_heads, dtype=dtype)
    block_mask = create_block_mask(
        mask, batch, heads, q_seq, kv_seq, device=DEVICE, BLOCK_SIZE=(128, 128)
    )
    args = _flex_args(
        q, k, v, _identity, block_mask, mask_mod=mask_arg, enable_gqa=kv_heads != heads
    )
    base = {**base, cute_flash.FLASH_KV_SPLIT_KEY: 1}
    fast = {**base, cute_flash.FLASH_FLEX_HOOK_FAST_FULL_KEY: True}
    if plain:
        # The knob renders the same source: compare the renders, compile nothing.
        resolved, plain_code = _render_flex(args, base)
        assert resolved.flex_hook_fast_full is False and not resolved.s_resident
        resolved, fast_code = _render_flex(args, fast)
        assert resolved.flex_hook_fast_full is True
        assert fast_code == plain_code
        return
    fn, resolved = _compile_flex(args, base)
    assert resolved.flex_hook_fast_full is False
    assert resolved.s_resident is (case == "ragged_causal_resident")
    out_ref, lse_ref = fn(*args)
    torch.cuda.synchronize()
    fn, resolved = _compile_flex(
        args,
        fast,
        expect_in_code="flash_flex_needs_mask = cutlass.Boolean(cute.arch.vote_any_sync(flash_flex_masked))",
    )
    assert resolved.flex_hook_fast_full is True
    out, lse = fn(*args)
    torch.cuda.synchronize()
    assert torch.equal(out, out_ref)
    assert torch.equal(lse, lse_ref)


@skipIfNotCUDA()
@_MULTI_COMPILE_TIMEOUT
@pytest.mark.parametrize(
    "case",
    [
        "causal_d128_persistent",
        "band_d64_persistent",
        "gqa_d64_grid",
        "ragged_d128_persistent",
        "shared_region_d128_persistent",
        "cross_d64_persistent",
        "many_items_shared_d128_persistent",
        "fp16_d128_persistent",
    ],
)
def test_shared_staged_output_tile_is_bitwise_the_two_tiles(case: str) -> None:
    """``cute_flash_o_stage``: one staged output tile shared by the pair's two
    query stages (the epilogue warp drains stage 0's TMA store before the
    correction warps stage stage 1 into the tile) gives the same output and
    LSE as a tile per stage: on the persistent loop at head dim 128, where
    the freed tile deepens the K/V ring from 3 to 4 slots; at head dim 64;
    with grouped-query heads on the plain grid; on a ragged query length
    (the hybrid TMA / row-guarded epilogue); under the shared softmax
    region; on a persistent cross-attention grid (448 queries over 1536
    unmasked keys, the whisper shape's form); with more items than twice the
    device's SMs under the shared region, so every CTA crosses item
    boundaries (odd counts on some) and the shared tile is handed between
    items, repeated over five launches; and in fp16."""
    head_dim = 128 if "d128" in case else 64
    persistent = "persistent" in case
    batch, heads = 2, 2
    if "many_items" in case:
        # 8 x 10 batch-heads x 4 pairs = 320 items: 2-3 per CTA on 148 SMs.
        batch, heads = 8, 10
    kv_heads = 1 if "gqa" in case else None
    seq = 1024 + (128 if "ragged" in case else 0)
    q_seq, kv_seq = (448, 1536) if "cross" in case else (seq, seq)
    q, k, v = _qkv(
        batch,
        heads,
        q_seq,
        kv_seq,
        kv_heads=kv_heads,
        head_dim=head_dim,
        dtype=torch.float16 if "fp16" in case else torch.bfloat16,
    )
    if "many_items" in case:
        sm_count = torch.cuda.get_device_properties(DEVICE).multi_processor_count
        assert batch * heads * (q_seq // 256) >= 2 * sm_count
    mask = noop_mask if "cross" in case else _band if "band" in case else _causal
    block_mask = create_block_mask(
        mask, batch, heads, q_seq, kv_seq, device=DEVICE, BLOCK_SIZE=(128, 128)
    )
    args = _flex_args(q, k, v, _identity, block_mask, enable_gqa=kv_heads is not None)
    base = {
        **PAIR_DESC,
        cute_flash.FLASH_PERSISTENT_KEY: persistent,
        cute_flash.FLASH_KV_STAGE_KEY: 4,
    }
    if "shared" in case:
        base[cute_flash.FLASH_SOFTMAX_REGION_KEY] = "shared"
    results: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
    for o_stage in (2, 1):
        fn, resolved = _compile_flex(
            args, {**base, cute_flash.FLASH_O_STAGE_KEY: o_stage}
        )
        assert resolved.o_stage == o_stage and resolved.epi_tma
        assert resolved.softmax_region == (
            "shared" if "shared" in case else "per_stage"
        )
        # Two staged tiles at head dim 128 clamp the ring to the 227 KB cap.
        assert resolved.kv_stage == (3 if head_dim == 128 and o_stage == 2 else 4)
        out, lse = fn(*args)
        torch.cuda.synchronize()
        results[o_stage] = (out, lse)
        if o_stage == 1 and "many_items" in case:
            # The tile is handed between items on every CTA: repeat launches.
            for _ in range(5):
                again_out, again_lse = fn(*args)
                torch.cuda.synchronize()
                assert torch.equal(again_out, out)
                assert torch.equal(again_lse, lse)
    assert torch.equal(results[1][0], results[2][0])
    assert torch.equal(results[1][1], results[2][1])
    out_ref, lse_ref = _reference(
        q, k, v, None, block_mask, enable_gqa=kv_heads is not None
    )
    _assert_close_to_reference(*results[1], out_ref, lse_ref)


# -- the row-max store (FlexAttention's ``max_scores``) ---------------------------

_LSE_ALLOC = (
    "    lse = torch.empty((B, H, M), dtype=torch.float32, device=out.device)\n"
)
_LSE_STORE_RETURN = (
    "        lse[tile_b, tile_h, tile_m] = lse_row[None, None, :]\n"
    "    return out, lse\n"
)
# The stored running max (base-2 ``m``, or natural units) and the factor that
# takes it to FlexAttention's natural-unit ``max_scores``.
_ROW_MAX_FORMS: dict[str, tuple[str, float]] = {
    "log2": ("m_i", math.log(2.0)),
    "natural": ("m_i / log_2_e", 1.0),
}


@pytest.fixture(scope="module")
def row_max_kernel(
    tmp_path_factory: pytest.TempPathFactory,
) -> Callable[[str], Kernel]:
    """The example kernel with a third ``[B, H, M]`` fp32 output, the running
    row max of ``_ROW_MAX_FORMS[form]`` stored beside the LSE."""
    root = tmp_path_factory.mktemp("flex_row_max")

    @functools.cache
    def build(form: str) -> Kernel:
        value = _ROW_MAX_FORMS[form][0]
        source = (EXAMPLES_DIR / "flex_attention.py").read_text()
        for old, new in (
            (
                _LSE_ALLOC,
                _LSE_ALLOC + "    row_max = torch.empty((B, H, M), dtype=torch.float32,"
                " device=out.device)\n",
            ),
            (
                _LSE_STORE_RETURN,
                _LSE_STORE_RETURN.replace(
                    "    return out, lse\n",
                    f"        row_max[tile_b, tile_h, tile_m] = ({value})[None, None, :]\n"
                    "    return out, lse, row_max\n",
                ),
            ),
        ):
            assert source.count(old) == 1, old
            source = source.replace(old, new)
        path = root / f"flex_attention_row_max_{form}.py"
        path.write_text(source)
        return _cute_kernel(import_path(path).helion_flex_attention_kernel)

    return build


def _compile_row_max(
    kernel: Kernel, args: tuple[Any, ...], overrides: dict[str, object]
) -> tuple[Any, cute_flash.FlashAttentionConfig]:
    """Compile the row-max kernel at the default config plus ``overrides``
    (any family), asserting the fused flex body hosts the store."""
    bound = kernel.bind(args)
    spec = bound.config_spec
    assert spec.cute_flash_search_enabled
    assert spec._cute_flash_score_modifier_kinds == ("flex",)
    requested = {**spec.default_config().config, **overrides}
    normalized = bound._normalized_config_copy(helion.Config(**requested))
    resolved = _resolve_cute_flash_config(spec, normalized.config)
    fn, code = compile_and_source(bound, normalized)
    assert "flash_flex_status" in code and "_flash_mRowMax[" in code
    return fn, resolved


def _softcap(score: Any, b: Any, h: Any, q_idx: Any, kv_idx: Any) -> Any:
    return 30.0 * torch.tanh(score / 30.0)


def _assert_row_max_matches(
    row_max: torch.Tensor,
    form: str,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    score_mod: Callable[..., Any] | None,
    block_mask: Any,
    out: torch.Tensor,
    lse: torch.Tensor,
) -> None:
    """The stored row max against torch's fp32 ``max_scores`` (natural units,
    ``-inf`` for a row with no visible key), and O / LSE against torch."""
    out_ref, aux = torch_flex(
        q.float(),
        k.float(),
        v.float(),
        score_mod=score_mod,
        block_mask=block_mask,
        scale=1.0 / math.sqrt(q.size(-1)),
        return_aux=AuxRequest(lse=True, max_scores=True),
    )
    _assert_close_to_reference(out, lse, out_ref, aux.lse)
    natural = row_max * _ROW_MAX_FORMS[form][1]
    finite = torch.isfinite(aux.max_scores)
    torch.testing.assert_close(
        natural[finite], aux.max_scores[finite], atol=1e-4, rtol=1e-5
    )
    assert torch.all(row_max[~finite] == float("-inf"))


def _documents(seq: int) -> tuple[Callable[..., Any], Callable[..., Any]]:
    """A captured-tensor document mask (documents of 300, 129, 500 and the
    rest), causal within each: the Helion form and torch's."""
    lengths = [300, 129, 500, seq - 929]
    doc = torch.cat(
        [torch.full((n,), i, dtype=torch.int32) for i, n in enumerate(lengths)]
    ).to(DEVICE)

    def documents(b: Any, h: Any, q_idx: Any, kv_idx: Any) -> Any:
        return (hl.load(doc, [q_idx]) == hl.load(doc, [kv_idx])) & (q_idx >= kv_idx)

    def documents_ref(b: Any, h: Any, q_idx: Any, kv_idx: Any) -> Any:
        return (doc[q_idx] == doc[kv_idx]) & (q_idx >= kv_idx)

    return documents, documents_ref


@skipIfNotCUDA()
@onlyBackends(["cute"])
@pytest.mark.parametrize("head_dim", [64, 128])
@pytest.mark.parametrize("case", ["causal", "softcap", "documents"])
def test_row_max_store_matches_torch_max_scores(
    row_max_kernel: Callable[[str], Kernel], case: str, head_dim: int
) -> None:
    """The fused flex forward storing the running row max beside the LSE at
    the default config (the split-KV walk at this grid): torch's fp32
    ``max_scores`` within fp32 rounding, for a causal mask, a soft-capped
    score under it and a captured-tensor document mask."""
    batch, heads, seq = 2, 4, 1152
    q, k, v = _qkv(batch, heads, seq, seq, head_dim=head_dim)
    score_mod = _softcap if case == "softcap" else _identity
    mask_mod = mask_ref = _causal
    if case == "documents":
        mask_mod, mask_ref = _documents(seq)
    block_mask = create_block_mask(
        mask_ref, batch, heads, seq, seq, device=DEVICE, BLOCK_SIZE=(128, 128)
    )
    args = _flex_args(q, k, v, score_mod, block_mask, mask_mod=mask_mod)
    fn, _ = _compile_row_max(row_max_kernel("log2"), args, {})
    out, lse, row_max = fn(*args)
    torch.cuda.synchronize()
    _assert_row_max_matches(
        row_max,
        "log2",
        q,
        k,
        v,
        None if score_mod is _identity else score_mod,
        block_mask,
        out,
        lse,
    )


# (name: config overrides, the stored form)
_ROW_MAX_SCHEDULES: dict[str, tuple[dict[str, object], str]] = {
    "unsplit": ({**PAIR_DESC}, "log2"),
    "unsplit_natural": ({**PAIR_DESC}, "natural"),
    "no_alpha_pin": (
        {**PAIR_DESC, cute_flash.FLASH_RESCALE_THRESHOLD_KEY: 0.0},
        "log2",
    ),
    "persistent": (
        {cute_flash.FLASH_KV_SPLIT_KEY: 1, cute_flash.FLASH_PERSISTENT_KEY: True},
        "log2",
    ),
    "staged_ascending": ({**STAGED_ASC}, "log2"),
    "shared_softmax_region": (
        {**PAIR_DESC, cute_flash.FLASH_SOFTMAX_REGION_KEY: "shared"},
        "log2",
    ),
    "kv_split_2": (
        {**PAIR_DESC, cute_flash.FLASH_KV_SPLIT_KEY: 2},
        "log2",
    ),
    "kv_split_4_persistent": (
        {cute_flash.FLASH_KV_SPLIT_KEY: 4, cute_flash.FLASH_PERSISTENT_KEY: True},
        "natural",
    ),
    "dead_stage_split": (
        {
            **STAGED_ASC,
            cute_flash.FLASH_FLEX_SKIP_ABSENT_KEY: True,
            cute_flash.FLASH_FLEX_DEAD_STAGE_SPLIT_KEY: True,
        },
        "log2",
    ),
    "tail_split_2": (
        {**PAIR_DESC, cute_flash.FLASH_FLEX_TAIL_SPLIT_KEY: 2},
        "log2",
    ),
    "ws_2cta": ({cute_flash.FLASH_PIPELINE_FAMILY_KEY: "ws_2cta"}, "log2"),
}


@skipIfNotCUDA()
@onlyBackends(["cute"])
@pytest.mark.parametrize("name", list(_ROW_MAX_SCHEDULES))
def test_row_max_store_across_schedules(
    row_max_kernel: Callable[[str], Kernel], name: str
) -> None:
    """Every schedule hosting the row-max store, on a soft-capped score
    with every fourth 128-row block seeing no key (row max ``-inf``): the
    one-CTA walks store the true max the softmax tracks apart from the
    alpha-pinned one, the split renders (split-KV, the tail split, the
    dead-stage split) unpin the walk's last step and fold the published
    maxima, and the cooperative 2-CTA pair stores its own."""
    overrides, form = _ROW_MAX_SCHEDULES[name]
    batch, heads, seq = 2, 4, 1152
    q, k, v = _qkv(batch, heads, seq, seq)
    block_mask = create_block_mask(
        _empty_rows, batch, heads, seq, seq, device=DEVICE, BLOCK_SIZE=(128, 128)
    )
    args = _flex_args(q, k, v, _softcap, block_mask)
    fn, resolved = _compile_row_max(row_max_kernel(form), args, overrides)
    if name == "ws_2cta":
        assert resolved.pipeline_family == "ws_2cta"
    out, lse, row_max = fn(*args)
    torch.cuda.synchronize()
    _assert_row_max_matches(row_max, form, q, k, v, _softcap, block_mask, out, lse)


@skipIfNotCUDA()
@onlyBackends(["cute"])
def test_row_max_store_leaves_the_unsplit_outputs_bitwise(
    row_max_kernel: Callable[[str], Kernel],
) -> None:
    """The one-CTA walk's row-max store only adds the tracked maximum and
    its store: O and the LSE are bitwise the kernel without it."""
    batch, heads, seq = 2, 4, 1152
    q, k, v = _qkv(batch, heads, seq, seq)
    block_mask = create_block_mask(
        _causal, batch, heads, seq, seq, device=DEVICE, BLOCK_SIZE=(128, 128)
    )
    args = _flex_args(q, k, v, _softcap, block_mask)
    out, lse = _run_flex(args, PAIR_DESC)
    fn, _ = _compile_row_max(row_max_kernel("log2"), args, PAIR_DESC)
    out_max, lse_max, _ = fn(*args)
    torch.cuda.synchronize()
    assert torch.equal(out_max, out)
    assert torch.equal(lse_max, lse)
