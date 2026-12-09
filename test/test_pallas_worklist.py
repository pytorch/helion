"""Tests for Pallas flattened worklists.

Layered bottom-up so each layer is tested before the next depends on it:

1. Builder unit tests (this file, ``TestWorklistBuilder``) -- pure JAX,
   CPU-only, no Helion compiler.  Assert :func:`flatten_worklist` matches a slow
   Python reference across length distributions and edge cases.

Later layers (resolver generality, codegen goldens, numerics) are added as the
corresponding checkpoints land.
"""

from __future__ import annotations

import ast
import types
import unittest
from unittest.mock import patch

import pytest
import torch

import helion
from helion import exc
from helion._compiler.backend_registry import repair_backend_codegen
from helion._compiler.pallas.compact_worklist import Axis
from helion._compiler.pallas.compact_worklist import CompactWorklistPlan
from helion._compiler.pallas.compact_worklist import TensorPolicy
from helion._compiler.pallas.compact_worklist import _classify_tensor_policies
from helion._compiler.pallas.compact_worklist import _validate_host_bounds
from helion._compiler.pallas.compact_worklist import detect_compact_worklist_plan
from helion._compiler.pallas.compact_worklist import metadata_arg_names
from helion._compiler.pallas.compact_worklist import render_build_worklist
from helion._compiler.pallas.compact_worklist import resolve_for_worklist
from helion._testing import DEVICE
from helion._testing import _get_backend
from helion._testing import code_and_output
from helion._testing import onlyBackends
from helion._testing import skipIfPallasInterpret
from helion._testing import skipIfRefEager
from helion._testing import skipUnlessPallas
from helion.autotuner.config_fragment import EnumFragment
import helion.language as hl
from helion.runtime.settings import is_pallas_interpret

if _get_backend() == "pallas" and is_pallas_interpret():
    pytest.skip(
        "compact worklist is TPU-only: JAX interpret mode does not support "
        "dynamic pl.BoundedSlice sizes",
        allow_module_level=True,
    )

try:
    import jax
    import jax.numpy as jnp
    import numpy as np

    from helion.runtime.pallas.compact_worklist import flatten_worklist
    from helion.runtime.pallas.compact_worklist import packed_upper_bound

    HAS_JAX = True
except ImportError:  # pragma: no cover - jax optional
    HAS_JAX = False


def _expr(src: str) -> ast.AST:
    return ast.parse(src, mode="eval").body


def _python_flatten_reference(
    base, length, block, *, grouping=1, dep_base=None, dep_len=None
):
    """Slow, obviously-correct Python reference for :func:`flatten_worklist`.

    Returns plain Python lists over the *valid* ``[0, num_work)`` range only
    (no padding); the builder's padded tail is never indexed at runtime.
    """
    owner_ids = []
    tile_starts = []
    tile_extents = []
    range_start = []
    range_len = []
    for p in range(len(base)):
        logical_count = -(-int(length[p]) // block)  # cdiv, NOT clamped up
        for t in range(0, logical_count, grouping):
            tile_count = min(grouping, logical_count - t)
            owner_ids.append(p)
            tile_starts.append(int(base[p]) + t * block)
            tile_extents.append(min(tile_count * block, int(length[p]) - t * block))
            if dep_base is not None:
                assert dep_len is not None
                range_start.append(int(dep_base[p]))
                range_len.append(int(dep_len[p]))
    return {
        "owner_ids": owner_ids,
        "tile_starts": tile_starts,
        "tile_extents": tile_extents,
        "range_start": range_start if dep_base is not None else None,
        "range_len": range_len if dep_len is not None else None,
        "num_work": len(owner_ids),
    }


@onlyBackends(["pallas"])
@unittest.skipUnless(HAS_JAX, "jax not available")
class TestWorklistBuilder(unittest.TestCase):
    """Unit tests for :func:`flatten_worklist`."""

    def _check(self, lengths, block, *, grouping=1, dep_lengths=None):
        """Build with JAX and assert the valid range matches the reference."""
        lengths = list(lengths)
        # Owners are packed contiguously, so base = exclusive cumsum of lengths.
        base = [0]
        for L in lengths[:-1]:
            base.append(base[-1] + L)
        total = sum(lengths)
        num_owners = len(lengths)
        UPPER = packed_upper_bound(total, num_owners, block * grouping)

        dep_base = None
        if dep_lengths is not None:
            dep_lengths = list(dep_lengths)
            dep_base = [0]
            for L in dep_lengths[:-1]:
                dep_base.append(dep_base[-1] + L)

        meta = flatten_worklist(
            jnp.asarray(base, jnp.int32),
            jnp.asarray(lengths, jnp.int32),
            block,
            UPPER,
            grouping=grouping,
            dep_base=None if dep_base is None else jnp.asarray(dep_base, jnp.int32),
            dep_len=None
            if dep_lengths is None
            else jnp.asarray(dep_lengths, jnp.int32),
        )
        ref = _python_flatten_reference(
            base,
            lengths,
            block,
            grouping=grouping,
            dep_base=dep_base,
            dep_len=dep_lengths,
        )

        num_work = int(meta.num_work)
        self.assertEqual(num_work, ref["num_work"])
        self.assertLessEqual(num_work, UPPER)
        # Every metadata array has the static UPPER shape.
        self.assertEqual(meta.owner_ids.shape, (UPPER,))
        self.assertEqual(meta.tile_starts.shape, (UPPER,))
        self.assertEqual(meta.tile_extents.shape, (UPPER,))

        # The valid [0, num_work) prefix matches the reference exactly.
        np.testing.assert_array_equal(
            np.asarray(meta.owner_ids)[:num_work], ref["owner_ids"]
        )
        np.testing.assert_array_equal(
            np.asarray(meta.tile_starts)[:num_work], ref["tile_starts"]
        )
        np.testing.assert_array_equal(
            np.asarray(meta.tile_extents)[:num_work], ref["tile_extents"]
        )
        if dep_lengths is not None:
            np.testing.assert_array_equal(
                np.asarray(meta.range_start)[:num_work], ref["range_start"]
            )
            np.testing.assert_array_equal(
                np.asarray(meta.range_len)[:num_work], ref["range_len"]
            )
        else:
            self.assertIsNone(meta.range_start)
            self.assertIsNone(meta.range_len)
        return meta, num_work

    def test_length_distributions(self):
        rng = np.random.default_rng(29)
        cases = [
            ("uniform", [256, 256, 256, 256]),
            ("ramp", [1, 128, 256, 384, 512]),
            ("descending", [512, 256, 128, 1]),
            ("random", rng.integers(1, 600, size=16).tolist()),
            ("all_partial", [3, 7, 1, 5]),
            ("single_owner", [500]),
            ("sparse", [0, 0, 300, 0]),
        ]
        for name, lengths in cases:
            with self.subTest(name=name):
                self._check(lengths, block=128)

    def test_num_work_zero(self):
        # total_compact == 0 => num_work == 0; valid range is empty.
        _, num_work = self._check([0, 0, 0, 0], block=128)
        self.assertEqual(num_work, 0)

    def test_with_dep_range(self):
        self._check([300, 100, 256], block=128, dep_lengths=[512, 64, 200])

    def test_grouping_two(self):
        meta, num_work = self._check(
            [0, 3, 8, 9, 16, 17, 24, 25],
            block=8,
            grouping=2,
            dep_lengths=[1, 2, 3, 4, 5, 6, 7, 8],
        )
        self.assertEqual(
            np.asarray(meta.owner_ids)[:num_work].tolist(),
            [1, 2, 3, 4, 5, 5, 6, 6, 7, 7],
        )
        self.assertEqual(
            np.asarray(meta.tile_starts)[:num_work].tolist(),
            [0, 3, 11, 20, 36, 52, 53, 69, 77, 93],
        )
        self.assertEqual(
            np.asarray(meta.tile_extents)[:num_work].tolist(),
            [3, 8, 9, 16, 16, 1, 16, 8, 16, 9],
        )

    def test_empty_dep_stored_raw(self):
        # An empty ordered range (kv_len == 0) must be stored RAW (not clamped
        # up to 1) -- otherwise the inner fori_loop processes phantom KV rows.
        meta, num_work = self._check(
            [256, 128, 256], block=128, dep_lengths=[0, 100, 0]
        )
        rs = np.asarray(meta.range_len)[:num_work]
        # owners 0 and 2 have kv_len == 0; their work items must carry raw 0.
        owners = np.asarray(meta.owner_ids)[:num_work]
        self.assertTrue((rs[owners == 0] == 0).all())
        self.assertTrue((rs[owners == 2] == 0).all())
        self.assertTrue((rs[owners == 1] == 100).all())

    def test_upper_bound_is_megablocks(self):
        self.assertEqual(packed_upper_bound(1000, 4, 128), -(-1000 // 128) + 3)
        self.assertEqual(packed_upper_bound(0, 4, 128), 3)


@onlyBackends(["pallas"])
class TestResolveForWorklist(unittest.TestCase):
    """resolve_for_worklist generality + leak-check.

    Proves "no +1 pattern-match": offsets[g+a] for arbitrary a, distinct
    begin/end tensors, and affine g*S forms all resolve, while a device/
    body-local bound raises exc.InvalidConfig.
    """

    def _resolve(self, src, subs, leak_ok):
        return ast.unparse(resolve_for_worklist(_expr(src), subs, leak_ok=set(leak_ok)))

    def test_supported_expressions(self):
        cases = [
            ("offsets[g]", {"offsets"}, "offsets[work_g]"),
            ("offsets[g + 1]", {"offsets"}, "offsets[work_g + 1]"),
            ("offsets[g + 2]", {"offsets"}, "offsets[work_g + 2]"),
            ("lo[g]", {"lo", "hi"}, "lo[work_g]"),
            ("hi[g]", {"lo", "hi"}, "hi[work_g]"),
            # base-in-index style affine bound; S is a host constant.
            ("g * S", {"S"}, "work_g * S"),
            ("g * S + S", {"S"}, "work_g * S + S"),
        ]
        for src, leak_ok, expected in cases:
            with self.subTest(src=src):
                self.assertEqual(
                    self._resolve(src, {"g": "work_g"}, leak_ok),
                    expected,
                )

    def test_does_not_mutate_input(self):
        e = _expr("offsets[g + 1]")
        resolve_for_worklist(e, {"g": "work_g"}, leak_ok={"offsets"})
        self.assertEqual(ast.unparse(e), "offsets[g + 1]")

    def test_unsupported_leaks_rejected(self):
        cases = [
            "offsets[g] + tmp",  # tmp is neither owner coordinate nor host tensor.
            "dev_val[g]",
        ]
        for src in cases:
            with self.subTest(src=src), self.assertRaises(exc.InvalidConfig):
                resolve_for_worklist(_expr(src), {"g": "work_g"}, leak_ok={"offsets"})


def _axis(kind, loop_var, block_id=0):
    return Axis(
        kind=kind,
        block_id=block_id,
        loop_var=loop_var,
        base=_expr("0"),
        length=_expr("1"),
        block_size_var="1" if kind == "owner_grid" else "",
    )


def _plan(*, ordered, owner_indexed, grouping=1):
    axes = [_axis("owner_grid", "seq", 0), _axis("compact_tile", "tile_q", 1)]
    if ordered:
        axes.append(_axis("ordered", "tile_kv", 2))
    policies = [TensorPolicy(arg_name="q", kind="compact_aligned_load")]
    if owner_indexed:
        policies.append(TensorPolicy(arg_name="k", kind="owner_indexed"))
    return CompactWorklistPlan(
        axes=tuple(axes),
        tensor_policies=tuple(policies),
        upper_bound_expr="",
        grouping=grouping,
    )


@onlyBackends(["pallas"])
class TestMetadataArgNames(unittest.TestCase):
    """metadata_arg_names is policy-derived."""

    def test_args_by_shape(self):
        cases = [
            (
                "dense_kv",
                _plan(ordered=False, owner_indexed=True),
                ["work_seq", "q_begin", "q_extent"],
            ),
            (
                "fully_jagged",
                _plan(ordered=True, owner_indexed=False),
                ["work_seq", "q_begin", "q_extent", "kv_begin", "kv_len"],
            ),
            (
                "grouped",
                _plan(ordered=True, owner_indexed=False, grouping=2),
                ["work_seq", "q_begin", "q_extent", "kv_begin", "kv_len"],
            ),
        ]
        for name, plan, expected in cases:
            with self.subTest(name=name):
                self.assertEqual(metadata_arg_names(plan), expected)
                self.assertEqual(len(metadata_arg_names(plan)), len(expected))


@onlyBackends(["pallas"])
class TestRenderBuilderParams(unittest.TestCase):
    """render_build_worklist param collection (feedback #3)."""

    def test_num_owners_free_name_included(self):
        # num_owners_expr="B" references a host scalar not in base/length; the
        # builder must take B as a parameter (else jnp.arange(B) is undefined).
        plan = CompactWorklistPlan(
            axes=(
                _axis("owner_grid", "seq", 0),
                Axis(
                    kind="compact_tile",
                    block_id=1,
                    loop_var="tile_q",
                    base=_expr("off[seq]"),
                    length=_expr("off[seq + 1] - off[seq]"),
                    block_size_var="",
                ),
            ),
            tensor_policies=(TensorPolicy(arg_name="q", kind="compact_aligned_load"),),
            upper_bound_expr="",
            num_owners_expr="B",
        )
        src, offset_params = render_build_worklist(
            plan, block_expr="8", upper_expr="16"
        )
        self.assertIn("off", offset_params)
        self.assertIn("B", offset_params)
        self.assertIn("jnp.arange(B", src)


# ---------------------------------------------------------------------------
# Detection + autotuner-gating integration (trace real kernels; CPU ok)
# ---------------------------------------------------------------------------


@helion.kernel(backend="pallas", static_shapes=True)
def _dense_kv_kernel(q, k, v, q_offsets):
    num_sequences = q_offsets.size(0) - 1
    out = torch.empty_like(q)
    for seq_idx in hl.grid(num_sequences):
        q_start = q_offsets[seq_idx]
        q_end = q_offsets[seq_idx + 1]
        k_blk = k[seq_idx, :, :, :].transpose(0, 1)
        v_blk = v[seq_idx, :, :, :].transpose(0, 1)
        for tile_q in hl.tile(q_start, q_end):
            q_blk = q[tile_q, :, :].transpose(0, 1)
            scores = torch.bmm(q_blk, k_blk.transpose(-2, -1))
            acc = torch.bmm(scores.to(v.dtype), v_blk)
            out[tile_q, :, :] = acc.transpose(0, 1).to(out.dtype)
    return out


@helion.kernel(backend="pallas", static_shapes=True)
def _fully_jagged_kernel(q, k, v, q_offsets, kv_offsets):
    H = hl.specialize(q.size(1))
    D = hl.specialize(q.size(2))
    num_sequences = q_offsets.size(0) - 1
    out = torch.empty_like(q)
    for seq_idx in hl.grid(num_sequences):
        q_start = q_offsets[seq_idx]
        q_end = q_offsets[seq_idx + 1]
        k_start = kv_offsets[seq_idx]
        k_end = kv_offsets[seq_idx + 1]
        for tile_q in hl.tile(q_start, q_end):
            q_blk = q[tile_q, :, :].transpose(0, 1)
            acc = hl.zeros([H, tile_q, D], dtype=torch.float32)
            for tile_kv in hl.tile(k_start, k_end):
                k_blk = k[tile_kv, :, :].transpose(0, 1)
                v_blk = v[tile_kv, :, :].transpose(0, 1)
                scores = torch.bmm(q_blk, k_blk.transpose(-2, -1))
                acc = acc + torch.bmm(scores.to(v.dtype), v_blk)
            out[tile_q, :, :] = acc.transpose(0, 1).to(out.dtype)
    return out


@helion.kernel(backend="pallas", static_shapes=True)
def _aliased_ordered_load_kernel(q, backing, q_offsets, kv_offsets):
    """Read two differently sized views of one allocation in the ordered loop."""
    H = hl.specialize(q.size(1))
    D = hl.specialize(q.size(2))
    short = backing[:7]
    long = backing[:15]
    out = torch.empty_like(q)
    for seq_idx in hl.grid(q_offsets.size(0) - 1):
        q_start = q_offsets[seq_idx]
        q_end = q_offsets[seq_idx + 1]
        kv_start = kv_offsets[seq_idx]
        kv_end = kv_offsets[seq_idx + 1]
        for tile_q in hl.tile(q_start, q_end):
            q_blk = q[tile_q, :, :].transpose(0, 1)
            acc = hl.zeros([H, tile_q, D], dtype=torch.float32)
            for tile_kv in hl.tile(kv_start, kv_end):
                short_blk = short[tile_kv, :, :].transpose(0, 1)
                long_blk = long[tile_kv, :, :].transpose(0, 1)
                short_scores = torch.bmm(q_blk, short_blk.transpose(-2, -1))
                long_scores = torch.bmm(q_blk, long_blk.transpose(-2, -1))
                acc = acc + torch.bmm(short_scores.to(short.dtype), short_blk)
                acc = acc + torch.bmm(long_scores.to(long.dtype), long_blk)
            out[tile_q, :, :] = acc.transpose(0, 1).to(out.dtype)
    return out


@helion.kernel(backend="pallas", static_shapes=True)
def _causal_jagged_kernel(q, k, v, offsets):
    H = hl.specialize(q.size(1))
    D = hl.specialize(q.size(2))
    num_sequences = offsets.size(0) - 1
    out = torch.empty_like(q)
    for seq_idx in hl.grid(num_sequences):
        q_start = offsets[seq_idx]
        q_end = offsets[seq_idx + 1]
        k_start = offsets[seq_idx]
        k_end = offsets[seq_idx + 1]
        for tile_q in hl.tile(q_start, q_end):
            q_blk = q[tile_q, :, :].transpose(0, 1)
            acc = hl.zeros([H, tile_q, D], dtype=torch.float32)
            for tile_k in hl.tile(k_start, min(k_end, tile_q.end)):
                k_blk = k[tile_k, :, :].transpose(0, 1)
                v_blk = v[tile_k, :, :].transpose(0, 1)
                scores = torch.bmm(q_blk, k_blk.transpose(-2, -1))
                causal = tile_k.index[None, None, :] <= tile_q.index[None, :, None]
                scores = torch.where(causal, scores, 0.0)
                acc = torch.baddbmm(acc, scores.to(v.dtype), v_blk)
            out[tile_q, :, :] = acc.transpose(0, 1).to(out.dtype)
    return out


# Sliding-window causal attention: each query attends to the keys in a fixed
# span before it, so the ordered loop's begin also depends on the enclosing
# tile.  The kernel below spells the span as a literal in both its bound and
# its mask, since a module global would be read at runtime by the body while
# the bound baked a value.  This copy is for the reference and the assertions;
# test_sliding_window_preserves_source_range pins it to the kernel's literal.
_SLIDING_WINDOW = 16


@helion.kernel(backend="pallas", static_shapes=True)
def _sliding_window_jagged_kernel(q, k, v, offsets):
    H = hl.specialize(q.size(1))
    D = hl.specialize(q.size(2))
    num_sequences = offsets.size(0) - 1
    out = torch.empty_like(q)
    for seq_idx in hl.grid(num_sequences):
        q_start = offsets[seq_idx]
        q_end = offsets[seq_idx + 1]
        k_start = offsets[seq_idx]
        k_end = offsets[seq_idx + 1]
        for tile_q in hl.tile(q_start, q_end):
            q_blk = q[tile_q, :, :].transpose(0, 1)
            acc = hl.zeros([H, tile_q, D], dtype=torch.float32)
            for tile_k in hl.tile(
                max(k_start, tile_q.begin - 16),
                min(k_end, tile_q.end),
            ):
                k_blk = k[tile_k, :, :].transpose(0, 1)
                v_blk = v[tile_k, :, :].transpose(0, 1)
                scores = torch.bmm(q_blk, k_blk.transpose(-2, -1))
                delta = tile_q.index[None, :, None] - tile_k.index[None, None, :]
                keep = (delta >= 0) & (delta <= 16)
                scores = torch.where(keep, scores, 0.0)
                acc = torch.baddbmm(acc, scores.to(v.dtype), v_blk)
            out[tile_q, :, :] = acc.transpose(0, 1).to(out.dtype)
    return out


@helion.kernel(backend="pallas", static_shapes=True)
def _flash_prep_kernel(q, k, v, q_offsets, kv_offsets):
    """Jagged flash attention: a max reduction (amax) whose padded scores must be -inf,
    so its softmax mask fill is -inf (not the prep cache's 0)."""
    H = hl.specialize(q.size(1))
    D = hl.specialize(q.size(2))
    num_sequences = q_offsets.size(0) - 1
    out = torch.empty_like(q)
    for seq_idx in hl.grid(num_sequences):
        q_start = q_offsets[seq_idx]
        q_end = q_offsets[seq_idx + 1]
        k_start = kv_offsets[seq_idx]
        k_end = kv_offsets[seq_idx + 1]
        for tile_q in hl.tile(q_start, q_end):
            q_blk = q[tile_q, :, :].transpose(0, 1)
            m_i = hl.full([H, tile_q], float("-inf"), dtype=torch.float32)
            l_i = torch.full_like(m_i, 1.0)
            acc = hl.zeros([H, tile_q, D], dtype=torch.float32)
            for tile_kv in hl.tile(k_start, k_end):
                k_blk = k[tile_kv, :, :].transpose(0, 1)
                v_blk = v[tile_kv, :, :].transpose(0, 1)
                qk = torch.bmm(q_blk, k_blk.transpose(-2, -1)).to(torch.float32)
                m_ij = torch.maximum(m_i, torch.amax(qk, -1))
                p = torch.exp(qk - m_ij[:, :, None])
                l_ij = torch.sum(p, -1)
                alpha = torch.exp(m_i - m_ij)
                l_i = l_i * alpha + l_ij
                acc = acc * alpha[:, :, None]
                acc = torch.baddbmm(acc, p.to(v.dtype), v_blk)
                m_i = m_ij
            acc = acc / l_i[:, :, None]
            out[tile_q, :, :] = acc.transpose(0, 1).to(out.dtype)
    return out


@helion.kernel(backend="pallas", static_shapes=True)
def _kv_owned_jagged_kernel(q, dO, kv_template, q_offsets, kv_offsets):
    num_sequences = q_offsets.size(0) - 1
    out = torch.empty_like(kv_template)
    for seq_idx in hl.grid(num_sequences):
        q_start = q_offsets[seq_idx]
        q_end = q_offsets[seq_idx + 1]
        kv_start = kv_offsets[seq_idx]
        kv_end = kv_offsets[seq_idx + 1]
        for tile_kv in hl.tile(kv_start, kv_end):
            acc = kv_template[tile_kv, :, :].transpose(0, 1).to(torch.float32)
            for tile_q in hl.tile(q_start, q_end):
                q_blk = q[tile_q, :, :].transpose(0, 1)
                do_blk = dO[tile_q, :, :].transpose(0, 1)
                acc = acc + (q_blk + do_blk).sum(dim=1, keepdim=True)
            out[tile_kv, :, :] = acc.transpose(0, 1).to(out.dtype)
    return out


@helion.kernel(backend="pallas", static_shapes=True)
def _add_kernel(x, y):
    out = torch.empty_like(x)
    for tile in hl.tile(out.size()):
        out[tile] = x[tile] + y[tile]
    return out


@helion.kernel(backend="pallas", static_shapes=True)
def _nested_tile_no_grid_kernel(x, y):
    """Nested ``hl.tile(..., block_size=)`` + ``hl.tile(mb_cta.begin, mb_cta.end)``,
    no ``hl.grid``. Mirrors ``examples/rms_norm.py::rms_norm_bwd``: the config
    space offers ``pallas_worklist_grouping`` because the nest is jagged-shaped,
    but ``detect_compact_worklist_plan`` can't recognise it (needs ``hl.grid``).
    Used to guard against a raise past the autotuner's skip path."""
    out = torch.empty_like(x)
    m_block = hl.register_block_size(x.size(0))
    for mb_cta in hl.tile(x.size(0), block_size=m_block):
        for mb in hl.tile(mb_cta.begin, mb_cta.end):
            out[mb, :] = x[mb, :] + y[mb, :]
    return out


@helion.kernel(backend="pallas", static_shapes=True)
def _noprep_ordered_kernel(q, k, q_offsets):
    """Jagged ordered reduction whose reused operand (k) has NO transpose prep:
    k is summed over each ordered tile, never head-major transposed.  It can still
    use the resident-cache window; it just must not emit a prep cache/refill."""
    out = torch.empty_like(q)
    for seq_idx in hl.grid(q_offsets.size(0) - 1):
        start = q_offsets[seq_idx]
        end = q_offsets[seq_idx + 1]
        for tile_q in hl.tile(start, end):
            acc = q[tile_q, :, :].to(torch.float32)
            for tile_kv in hl.tile(start, end):
                acc = acc + k[tile_kv, :, :].sum(0, keepdim=True).to(torch.float32)
            out[tile_q, :, :] = acc.to(out.dtype)
    return out


@helion.kernel(backend="pallas", static_shapes=True)
def _unpacked_ordered_kernel(q, k, v, q_offsets, kv_offsets):
    """K/V DO have a head-major transpose (a cacheable prep exists), but the ordered
    bound is ``kv_offsets[seq + 1] + 1`` -- NOT the packed-consecutive T[g]/T[g+1]
    shape.  The overflow guard's max(kv_offsets[i+1]-kv_offsets[i]) would under-count
    that range, so resident caching must stay OFF (streamed emit_pipeline) even
    though the prep is present."""
    H = hl.specialize(q.size(1))
    D = hl.specialize(q.size(2))
    out = torch.empty_like(q)
    for seq_idx in hl.grid(q_offsets.size(0) - 1):
        q_start = q_offsets[seq_idx]
        q_end = q_offsets[seq_idx + 1]
        k_start = kv_offsets[seq_idx]
        k_end = kv_offsets[seq_idx + 1]
        for tile_q in hl.tile(q_start, q_end):
            q_blk = q[tile_q, :, :].transpose(0, 1)
            acc = hl.zeros([H, tile_q, D], dtype=torch.float32)
            for tile_kv in hl.tile(k_start, k_end + 1):  # NON-packed (end = T[g+1]+1)
                k_blk = k[tile_kv, :, :].transpose(0, 1)
                v_blk = v[tile_kv, :, :].transpose(0, 1)
                scores = torch.bmm(q_blk, k_blk.transpose(-2, -1))
                acc = acc + torch.bmm(scores.to(v.dtype), v_blk)
            out[tile_q, :, :] = acc.transpose(0, 1).to(out.dtype)
    return out


@helion.kernel(backend="pallas", static_shapes=True)
def _nested_ordered_load_kernel(q, k, offsets):
    """Ordered input loaded both directly and inside nested control flow."""
    out = torch.empty_like(q)
    for seq_idx in hl.grid(offsets.size(0) - 1):
        start = offsets[seq_idx]
        end = offsets[seq_idx + 1]
        for tile_q in hl.tile(start, end):
            acc = q[tile_q, :, :].transpose(0, 1).to(torch.float32)
            for tile_kv in hl.tile(start, end):
                k_blk = k[tile_kv, :, :].transpose(0, 1)
                acc = acc + k_blk.sum(dim=1, keepdim=True).to(torch.float32)
                if end > start:
                    nested = k[tile_kv, :, :]
                    acc = acc + nested.sum(dim=0).unsqueeze(1).to(torch.float32)
            out[tile_q, :, :] = acc.transpose(0, 1).to(out.dtype)
    return out


@helion.kernel(backend="pallas", static_shapes=True)
def _offset_ordered_load_kernel(q, k, offsets):
    """Ordered input with both tiled and tile-relative scalar loads."""
    out = torch.empty_like(q)
    for seq_idx in hl.grid(offsets.size(0) - 1):
        start = offsets[seq_idx]
        end = offsets[seq_idx + 1]
        for tile_q in hl.tile(start, end):
            acc = q[tile_q, :, :].transpose(0, 1).to(torch.float32)
            for tile_kv in hl.tile(start, end):
                k_blk = k[tile_kv, :, :].transpose(0, 1)
                acc = acc + k_blk.sum(dim=1, keepdim=True).to(torch.float32)
                edge = k[tile_kv.begin + 7, :, :]
                acc = acc + edge[:, None, :].to(torch.float32)
            out[tile_q, :, :] = acc.transpose(0, 1).to(out.dtype)
    return out


@helion.kernel(backend="pallas", static_shapes=True)
def _minor_transpose_ordered_kernel(q, k, q_offsets):
    H = hl.specialize(q.size(1))
    D = hl.specialize(q.size(2))
    out = torch.empty_like(q)
    for seq_idx in hl.grid(q_offsets.size(0) - 1):
        start = q_offsets[seq_idx]
        end = q_offsets[seq_idx + 1]
        for tile_q in hl.tile(start, end):
            acc = hl.zeros([tile_q, H, D], dtype=torch.float32)
            for tile_kv in hl.tile(start, end):
                k_minor = k[tile_kv, :, :].transpose(1, 2)
                acc = acc + k_minor.transpose(1, 2).sum(0, keepdim=True).to(
                    torch.float32
                )
            out[tile_q, :, :] = acc.to(out.dtype)
    return out


@helion.kernel(backend="pallas", static_shapes=True)
def _duplicate_prep_ordered_kernel(q, k, q_offsets):
    H = hl.specialize(q.size(1))
    D = hl.specialize(q.size(2))
    out = torch.empty_like(q)
    for seq_idx in hl.grid(q_offsets.size(0) - 1):
        start = q_offsets[seq_idx]
        end = q_offsets[seq_idx + 1]
        for tile_q in hl.tile(start, end):
            acc = hl.zeros([tile_q, H, D], dtype=torch.float32)
            for tile_kv in hl.tile(start, end):
                a = k[tile_kv, :, :].transpose(0, 1)
                b = k[tile_kv, :, :].permute(1, 0, 2)
                acc = acc + (a + b).sum(dim=1).unsqueeze(0).to(torch.float32)
            out[tile_q, :, :] = acc.to(out.dtype)
    return out


@helion.kernel(backend="pallas", static_shapes=True)
def _raw_and_prepped_ordered_kernel(q, k, q_offsets):
    H = hl.specialize(q.size(1))
    D = hl.specialize(q.size(2))
    out = torch.empty_like(q)
    for seq_idx in hl.grid(q_offsets.size(0) - 1):
        start = q_offsets[seq_idx]
        end = q_offsets[seq_idx + 1]
        for tile_q in hl.tile(start, end):
            acc = hl.zeros([tile_q, H, D], dtype=torch.float32)
            for tile_kv in hl.tile(start, end):
                raw = k[tile_kv, :, :]
                prep = raw.transpose(0, 1)
                acc = acc + raw.sum(0, keepdim=True).to(torch.float32)
                acc = acc + prep.sum(dim=1).unsqueeze(0).to(torch.float32)
            out[tile_q, :, :] = acc.to(out.dtype)
    return out


@helion.kernel(backend="pallas", static_shapes=True)
def _four_dim_major_permute_ordered_kernel(q, k, q_offsets):
    out = torch.empty_like(q)
    for seq_idx in hl.grid(q_offsets.size(0) - 1):
        start = q_offsets[seq_idx]
        end = q_offsets[seq_idx + 1]
        for tile_q in hl.tile(start, end):
            acc = q[tile_q, :, :, :].to(torch.float32)
            for tile_kv in hl.tile(start, end):
                prep = k[tile_kv, :, :, :].permute(1, 2, 0, 3)
                acc = acc + prep.sum(dim=2).unsqueeze(0).to(torch.float32)
            out[tile_q, :, :, :] = acc.to(out.dtype)
    return out


@helion.kernel(backend="pallas", static_shapes=True)
def _four_dim_non_ordered_permute_kernel(q, k, q_offsets):
    out = torch.empty_like(q)
    for seq_idx in hl.grid(q_offsets.size(0) - 1):
        start = q_offsets[seq_idx]
        end = q_offsets[seq_idx + 1]
        for tile_q in hl.tile(start, end):
            acc = q[tile_q, :, :, :].to(torch.float32)
            for tile_kv in hl.tile(start, end):
                prep = k[tile_kv, :, :, :].permute(0, 2, 1, 3)
                acc = acc + prep.permute(0, 2, 1, 3).sum(dim=0, keepdim=True).to(
                    torch.float32
                )
            out[tile_q, :, :, :] = acc.to(out.dtype)
    return out


# A grouped GEMM, out[s:e] = lhs[s:e] @ rhs[g] per group: both inner tile loops
# have static bounds.
@helion.kernel(backend="pallas", static_shapes=True)
def _grouped_gemm_kernel(lhs, rhs, offsets):
    M, K = lhs.size()
    G, _, N = rhs.size()
    out = torch.empty(M, N, dtype=lhs.dtype, device=lhs.device)
    for g in hl.grid(G):
        s = offsets[g]
        e = offsets[g + 1]
        for tile_m in hl.tile(s, e):
            for tile_n in hl.tile(0, N):
                acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
                for tile_k in hl.tile(0, K):
                    acc = acc + torch.matmul(
                        lhs[tile_m, tile_k], rhs[g, tile_k, tile_n]
                    )
                out[tile_m, tile_n] = acc.to(out.dtype)
    return out


# ``_grouped_gemm_kernel`` accumulating through ``hl.dot(acc=...)``.
@helion.kernel(backend="pallas", static_shapes=True)
def _grouped_gemm_dot_kernel(lhs, rhs, offsets):
    M, K = lhs.size()
    G, _, N = rhs.size()
    out = torch.empty(M, N, dtype=lhs.dtype, device=lhs.device)
    for g in hl.grid(G):
        s = offsets[g]
        e = offsets[g + 1]
        for tile_m in hl.tile(s, e):
            for tile_n in hl.tile(0, N):
                acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
                for tile_k in hl.tile(0, K):
                    acc = hl.dot(lhs[tile_m, tile_k], rhs[g, tile_k, tile_n], acc=acc)
                out[tile_m, tile_n] = acc.to(out.dtype)
    return out


# ``_grouped_gemm_kernel`` minus each tile's column sums. The sums mix the rows
# of a tile, so its loads keep the row mask. What a tile sums depends on how the
# rows are tiled (block size, sublane-aligned work items), so there is no single
# eager reference and only the generated code is checked.
@helion.kernel(backend="pallas", static_shapes=True)
def _grouped_gemm_centered_kernel(lhs, rhs, offsets):
    M, K = lhs.size()
    G, _, N = rhs.size()
    out = torch.empty(M, N, dtype=lhs.dtype, device=lhs.device)
    for g in hl.grid(G):
        s = offsets[g]
        e = offsets[g + 1]
        for tile_m in hl.tile(s, e):
            for tile_n in hl.tile(0, N):
                acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
                for tile_k in hl.tile(0, K):
                    acc = acc + torch.matmul(
                        lhs[tile_m, tile_k], rhs[g, tile_k, tile_n]
                    )
                out[tile_m, tile_n] = (acc - acc.sum(0, keepdim=True)).to(out.dtype)
    return out


def _eager_grouped_gemm(lhs, rhs, offsets):
    """Rows ``[0, offsets[-1])`` of the grouped GEMM (later rows are undefined)."""
    out = torch.empty(int(offsets[-1]), rhs.shape[2], dtype=lhs.dtype)
    for g in range(rhs.shape[0]):
        s, e = int(offsets[g]), int(offsets[g + 1])
        out[s:e] = (lhs[s:e].float() @ rhs[g].float()).to(lhs.dtype)
    return out


def _offsets(lengths):
    lengths = torch.tensor(lengths, dtype=torch.int32)
    return torch.cat(
        [torch.zeros(1, dtype=torch.int32), torch.cumsum(lengths, 0).to(torch.int32)]
    )


def _worklist_config(
    block_sizes: list[int],
    *,
    loop_type: str = "unroll",
    grouping: int = 1,
    bucket_rows: int = 0,
) -> helion.Config:
    return helion.Config(
        block_sizes=block_sizes,
        pallas_loop_type=loop_type,
        pallas_worklist_grouping=grouping,
        **({"pallas_worklist_bucket_rows": bucket_rows} if bucket_rows else {}),
    )


@onlyBackends(["pallas"])
class TestDetectAndGating(unittest.TestCase):
    """Flattened-worklist detection and autotuner gating over real traces.

    Runs on CPU: ``kernel.bind`` traces with fake tensors, no device needed.
    """

    def _dense_kv_plan(self):
        qo = _offsets([16, 16, 16, 16])
        lq = int(qo[-1])
        q = torch.randn(lq, 2, 8)
        k = torch.randn(4, 16, 2, 8)
        v = torch.randn(4, 16, 2, 8)
        bk = _dense_kv_kernel.bind((q, k, v, qo))
        with bk.env:
            return detect_compact_worklist_plan(bk.host_function)

    def test_dependent_bound_grammar(self):
        """The AST recognizer accepts exactly the two clamped-end forms.

        The traced-SymInt recognizer for kernels without a worklist plan
        (``tracing_ops._dependent_tile_end_expr``) must accept the same forms;
        it is covered end-to-end by the dense tests in test_pallas.py.
        """
        from helion._compiler.pallas.compact_worklist import _ordered_source_end

        for accepted in (
            "tile_q.end",
            "hl.tile_end(tile_q)",
            "min(offsets[seq_idx + 1], tile_q.end)",
            "builtins.min(offsets[seq_idx + 1], hl.tile_end(tile_q))",
            "min(hl.tile_end(tile_q), offsets[seq_idx + 1])",
        ):
            with self.subTest(accepted=accepted):
                source_end, clamped = _ordered_source_end(
                    _expr("offsets[seq_idx]"),
                    _expr(accepted),
                    "tile_q",
                    _expr("offsets[seq_idx]"),
                    _expr("offsets[seq_idx + 1]"),
                )
                self.assertTrue(clamped)
                # Either form yields the full source end, never the clamped one.
                self.assertEqual(ast.unparse(source_end), "offsets[seq_idx + 1]")

        for unsupported in (
            "foo.tile_end(tile_q)",
            "foo.min(offsets[seq_idx + 1], tile_q.end)",
            # A different tile's edge is not the enclosing compact tile.
            "min(offsets[seq_idx + 1], tile_k.end)",
            # A begin edge is the sliding-window form, matched separately.
            "max(offsets[seq_idx], tile_q.begin)",
        ):
            with self.subTest(unsupported=unsupported):
                source_end, clamped = _ordered_source_end(
                    _expr("offsets[seq_idx]"),
                    _expr(unsupported),
                    "tile_q",
                    _expr("offsets[seq_idx]"),
                    _expr("offsets[seq_idx + 1]"),
                )
                self.assertFalse(clamped)
                self.assertEqual(ast.unparse(source_end), unsupported)

    def test_sliding_window_begin_grammar(self):
        """The begin recognizer accepts exactly ``max(src, tile.begin - W)``."""
        from helion._compiler.pallas.compact_worklist import _ordered_source_begin

        for accepted, window in (
            ("max(offsets[seq_idx], tile_q.begin - 16)", 16),
            ("max(tile_q.begin - 16, offsets[seq_idx])", 16),
            ("builtins.max(offsets[seq_idx], hl.tile_begin(tile_q) - 4)", 4),
            # A bare begin is the degenerate zero-lookback window.
            ("max(offsets[seq_idx], tile_q.begin)", 0),
        ):
            with self.subTest(accepted=accepted):
                source_begin, got = _ordered_source_begin(_expr(accepted), "tile_q")
                self.assertEqual(got, window)
                self.assertEqual(ast.unparse(source_begin), "offsets[seq_idx]")

        for unsupported in (
            # An ordinary source bound.
            "offsets[seq_idx]",
            # min() is the end form, not a lookback.
            "min(offsets[seq_idx], tile_q.begin - 16)",
            # A different tile's edge.
            "max(offsets[seq_idx], tile_k.begin - 16)",
            # Adding to the edge is a lookahead, which the clamp cannot express.
            "max(offsets[seq_idx], tile_q.begin + 16)",
            # Neither operand is an edge.
            "max(offsets[seq_idx], 0)",
        ):
            with self.subTest(unsupported=unsupported):
                source_begin, got = _ordered_source_begin(_expr(unsupported), "tile_q")
                self.assertIsNone(got)
                self.assertEqual(ast.unparse(source_begin), unsupported)

        # A non-literal lookback is clearly an attempted window, so it is named
        # rather than left to the generic host-bound error.  A module global in
        # particular is read at runtime by the kernel body, so baking it into
        # the iteration bound would let a rebind mask keys the loop never
        # visits.
        for rejected in (
            "max(offsets[seq_idx], tile_q.begin - WINDOW)",
            "max(offsets[seq_idx], tile_q.begin - w * 2)",
            # A negative literal parses as a unary minus, not a Constant.
            "max(offsets[seq_idx], tile_q.begin - -4)",
        ):
            with (
                self.subTest(rejected=rejected),
                self.assertRaisesRegex(exc.InvalidConfig, "integer literal"),
            ):
                _ordered_source_begin(_expr(rejected), "tile_q")

    def test_sliding_window_accepts_a_kernel_local_window(self):
        """A name bound inside the kernel is the workaround the error names.

        Prologue assignments are inlined before the begin is matched, so the
        literal reaches the bound and the body sees the same value -- unlike a
        module global, which the body would read at runtime.  Function level
        and grid body both work; the window sits at function level here since
        that is the more natural place to write it.
        """

        @helion.kernel(backend="pallas", static_shapes=True)
        def kernel(q, k, v, offsets):
            H = hl.specialize(q.size(1))
            D = hl.specialize(q.size(2))
            window = 12
            out = torch.empty_like(q)
            for seq_idx in hl.grid(offsets.size(0) - 1):
                start = offsets[seq_idx]
                end = offsets[seq_idx + 1]
                for tile_q in hl.tile(start, end):
                    q_blk = q[tile_q, :, :].transpose(0, 1)
                    acc = hl.zeros([H, tile_q, D], dtype=torch.float32)
                    for tile_k in hl.tile(
                        max(start, tile_q.begin - window), min(end, tile_q.end)
                    ):
                        k_blk = k[tile_k, :, :].transpose(0, 1)
                        v_blk = v[tile_k, :, :].transpose(0, 1)
                        scores = torch.bmm(q_blk, k_blk.transpose(-2, -1))
                        delta = (
                            tile_q.index[None, :, None] - tile_k.index[None, None, :]
                        )
                        keep = (delta >= 0) & (delta <= window)
                        scores = torch.where(keep, scores, 0.0)
                        acc = torch.baddbmm(acc, scores.to(v.dtype), v_blk)
                    out[tile_q, :, :] = acc.transpose(0, 1).to(out.dtype)
            return out

        offsets = _offsets([12, 20, 5, 30])
        length = int(offsets[-1])
        args = (
            torch.randn(length, 4, 128),
            torch.randn(length, 4, 128),
            torch.randn(length, 4, 128),
            offsets,
        )
        bound = kernel.bind(args)
        assert bound.host_function is not None
        with bound.env:
            plan = detect_compact_worklist_plan(bound.host_function)
        self.assertEqual(plan.ordered_begin_window, 12)
        code = bound.to_triton_code(_worklist_config([8, 8]))
        self.assertIn("q_begin_ref[_wid] - 12", code)
        # No launcher-passed copy of the window: nothing can drift from it.
        self.assertNotIn("_source_module", code)

    def test_function_level_name_does_not_shadow_a_loop_coordinate(self):
        """A pre-loop name a loop rebinds must not be inlined into its bounds.

        Function-level assignments reach the compact bounds so a window width
        can live there, but the owner coordinate is bound by the grid loop:
        inlining the pre-loop value would rewrite offsets[seq_idx] to
        offsets[0] and give every owner the same range.
        """

        @helion.kernel(backend="pallas", static_shapes=True)
        def kernel(q, k, v, offsets):
            H = hl.specialize(q.size(1))
            D = hl.specialize(q.size(2))
            out = torch.empty_like(q)
            seq_idx = 0
            for seq_idx in hl.grid(offsets.size(0) - 1):
                start = offsets[seq_idx]
                end = offsets[seq_idx + 1]
                for tile_q in hl.tile(start, end):
                    q_blk = q[tile_q, :, :].transpose(0, 1)
                    acc = hl.zeros([H, tile_q, D], dtype=torch.float32)
                    for tile_k in hl.tile(start, end):
                        k_blk = k[tile_k, :, :].transpose(0, 1)
                        v_blk = v[tile_k, :, :].transpose(0, 1)
                        scores = torch.bmm(q_blk, k_blk.transpose(-2, -1))
                        acc = torch.baddbmm(acc, scores.to(v.dtype), v_blk)
                    out[tile_q, :, :] = acc.transpose(0, 1).to(out.dtype)
            return out

        offsets = _offsets([12, 20, 5])
        length = int(offsets[-1])
        args = (
            torch.randn(length, 4, 128),
            torch.randn(length, 4, 128),
            torch.randn(length, 4, 128),
            offsets,
        )
        bound = kernel.bind(args)
        assert bound.host_function is not None
        with bound.env:
            plan = detect_compact_worklist_plan(bound.host_function)
        compact = plan.compact_axis
        self.assertEqual(ast.unparse(compact.base), "offsets[seq_idx]")
        self.assertEqual(
            ast.unparse(compact.length),
            "offsets[seq_idx + 1] - offsets[seq_idx]",
        )
        # Still the packed-offsets idiom, which the shadowed form would lose.
        self.assertEqual(compact.packed_offset_arg, "offsets")

    def test_direct_tile_end_requires_matching_begins(self):
        from helion._compiler.pallas.compact_worklist import _ordered_source_end

        # A bare tile.end names no source end, so it can only stand in for the
        # compact tile's own range when the two begins agree.
        with self.assertRaisesRegex(exc.InvalidConfig, "begins to match"):
            _ordered_source_end(
                _expr("kv_offsets[seq_idx]"),
                _expr("tile_q.end"),
                "tile_q",
                _expr("q_offsets[seq_idx]"),
                _expr("q_offsets[seq_idx + 1]"),
            )

        # The min form renders both sides from what the kernel wrote, so
        # mismatched begins are fine there.
        source_end, clamped = _ordered_source_end(
            _expr("kv_offsets[seq_idx]"),
            _expr("min(kv_offsets[seq_idx + 1], tile_q.end)"),
            "tile_q",
            _expr("q_offsets[seq_idx]"),
            _expr("q_offsets[seq_idx + 1]"),
        )
        self.assertTrue(clamped)
        self.assertEqual(ast.unparse(source_end), "kv_offsets[seq_idx + 1]")

    def _fully_jagged_plan(self):
        qo = _offsets([16, 16, 16, 16])
        lq = int(qo[-1])
        q = torch.randn(lq, 2, 8)
        k = torch.randn(lq, 2, 8)
        v = torch.randn(lq, 2, 8)
        bk = _fully_jagged_kernel.bind((q, k, v, qo, qo))
        with bk.env:
            return detect_compact_worklist_plan(bk.host_function)

    def test_dense_kv_axes_and_policies(self):
        plan = self._dense_kv_plan()
        self.assertEqual(
            [(a.kind, a.loop_var) for a in plan.axes],
            [("owner_grid", "seq_idx"), ("compact_tile", "tile_q")],
        )
        self.assertIsNone(plan.ordered_axis)
        policies = {p.arg_name: p.kind for p in plan.tensor_policies}
        self.assertEqual(policies["q"], "compact_aligned_load")
        self.assertEqual(policies["out"], "compact_exact_store")
        self.assertEqual(policies["k"], "owner_indexed")
        self.assertEqual(policies["v"], "owner_indexed")
        # q_offsets is a builder input, not a device tensor policy.
        self.assertNotIn("q_offsets", policies)

    def test_dense_kv_bounds_general(self):
        # Proves capture is general (no +1 pattern-match): length is end - begin.
        plan = self._dense_kv_plan()
        axis = plan.compact_axis
        self.assertEqual(ast.unparse(axis.base), "q_offsets[seq_idx]")
        self.assertEqual(
            ast.unparse(axis.length),
            "q_offsets[seq_idx + 1] - q_offsets[seq_idx]",
        )

    def test_dense_kv_metadata_args(self):
        # Owner_indexed tensors consume owner_ids -> 3 scalar-prefetch args.
        self.assertEqual(
            metadata_arg_names(self._dense_kv_plan()),
            ["work_seq", "q_begin", "q_extent"],
        )

    def test_fully_jagged_ordered_axis(self):
        plan = self._fully_jagged_plan()
        self.assertEqual(
            [(a.kind, a.loop_var) for a in plan.axes],
            [
                ("owner_grid", "seq_idx"),
                ("compact_tile", "tile_q"),
                ("ordered", "tile_kv"),
            ],
        )
        ordered = plan.ordered_axis
        self.assertIsNotNone(ordered)
        self.assertEqual(ast.unparse(ordered.base), "kv_offsets[seq_idx]")
        self.assertEqual(
            ast.unparse(ordered.length),
            "kv_offsets[seq_idx + 1] - kv_offsets[seq_idx]",
        )

    def test_fully_jagged_metadata_args(self):
        # owner_ids is always included (the owner-grid prologue q_offsets[seq]
        # is not DCE'd, so the owner pid must be a valid owner index).
        self.assertEqual(
            metadata_arg_names(self._fully_jagged_plan()),
            ["work_seq", "q_begin", "q_extent", "kv_begin", "kv_len"],
        )

    def test_gating_offers_worklist_grouping_for_jagged(self):
        qo = _offsets([16, 16, 16, 16])
        lq = int(qo[-1])
        bk = _dense_kv_kernel.bind(
            (
                torch.randn(lq, 2, 8),
                torch.randn(4, 16, 2, 8),
                torch.randn(4, 16, 2, 8),
                qo,
            )
        )
        fields = bk.env.config_spec._flat_fields()
        loop_type_field = fields["pallas_loop_type"]
        grouping_field = fields["pallas_worklist_grouping"]
        self.assertIsInstance(loop_type_field, EnumFragment)
        self.assertIsInstance(grouping_field, EnumFragment)
        choices = loop_type_field.choices
        self.assertEqual(choices, ("fori_loop", "emit_pipeline", "unroll"))
        self.assertEqual(grouping_field.choices, (0, 1, 2))
        bucket_field = fields["pallas_worklist_bucket_rows"]
        self.assertIsInstance(bucket_field, EnumFragment)
        self.assertEqual(bucket_field.choices, (0, 16, 32, 64))
        self.assertEqual(list(bk.env.config_spec.grid_block_ids), [0])

    def test_gating_absent_for_non_jagged(self):
        bk = _add_kernel.bind((torch.randn(64, 64), torch.randn(64, 64)))
        fields = bk.env.config_spec._flat_fields()
        # No inner Pallas loops -> no pallas_loop_type field at all.
        self.assertNotIn("pallas_loop_type", fields)
        self.assertNotIn("pallas_worklist_grouping", fields)
        self.assertNotIn("pallas_worklist_bucket_rows", fields)

    def test_clean_region_is_not_an_autotuner_field(self):
        offsets = _offsets([16, 16, 16, 16])
        length = int(offsets[-1])
        spec = _fully_jagged_kernel.bind(
            (
                torch.randn(length, 2, 8),
                torch.randn(length, 2, 8),
                torch.randn(length, 2, 8),
                offsets,
                offsets,
            )
        ).env.config_spec
        self.assertFalse(spec.supports_config_key("pallas_clean_region"))
        self.assertNotIn("pallas_clean_region", spec._flat_fields())

    def test_clean_region_rejects_non_extent_masks(self):
        from helion._compiler.pallas.tracing_ops import _clean_region_predicate
        from helion._compiler.tile_strategy import LoopDimInfo

        graph = torch.fx.Graph()
        plan = types.SimpleNamespace(compact_axis=types.SimpleNamespace(block_id=1))
        compact_info = LoopDimInfo()
        state = types.SimpleNamespace(
            codegen=types.SimpleNamespace(
                active_device_loops={
                    1: [types.SimpleNamespace(block_id_to_info={1: compact_info})]
                }
            )
        )
        env = types.SimpleNamespace(
            compact_worklist_plan=plan,
            is_jagged_tile=lambda block_id: block_id == 2,
        )
        with (
            patch(
                "helion._compiler.compile_environment.CompileEnvironment.current",
                return_value=env,
            ),
            patch(
                "helion._compiler.pallas.tracing_ops._is_compact_ordered_inner_loop",
                return_value=True,
            ),
        ):
            self.assertIsNone(
                _clean_region_predicate(
                    state, graph, [2], ["0"], ["8"], ["8"], ["8"], {}
                )
            )

            env.is_jagged_tile = lambda _block_id: False
            compact_info.mask_has_lower_bound = True
            with (
                patch(
                    "helion._compiler.pallas.tracing_ops._clean_region_body_is_replay_safe",
                    return_value=True,
                ),
                patch(
                    "helion._compiler.pallas.tracing_ops._graph_uses_tile_mask",
                    return_value=True,
                ),
            ):
                self.assertIsNone(
                    _clean_region_predicate(
                        state, graph, [2], ["0"], ["8"], ["8"], ["8"], {}
                    )
                )

    def test_clean_region_rejects_distributed_body_replay(self):
        from helion._compiler.pallas.tracing_ops import (
            _clean_region_body_is_replay_safe,
        )
        from helion.language.distributed_ops import remote_barrier

        graph = torch.fx.Graph()
        graph.call_function(remote_barrier, args=(0,))
        self.assertFalse(
            _clean_region_body_is_replay_safe(types.SimpleNamespace(), graph)
        )

    def test_grouping_downgrades_on_kernel_without_hl_grid(self):
        """`pallas_worklist_grouping` is offered for any nested-tile kernel,
        but ``detect_compact_worklist_plan`` needs an ``hl.grid`` owner. When
        the kernel uses ``hl.tile(x, block_size=...)`` as the outer loop
        instead, compiling with ``grouping in (1, 2)`` must silently
        downgrade to no-op — not raise past the autotuner's skip path."""
        bk = _nested_tile_no_grid_kernel.bind(
            (torch.randn(128, 64), torch.randn(128, 64))
        )
        fields = bk.env.config_spec._flat_fields()
        self.assertIn("pallas_worklist_grouping", fields)
        # Must not raise: compile a config that would have hit
        # `detect_compact_worklist_plan`'s InvalidConfig raise.
        for grouping in (1, 2):
            with self.subTest(grouping=grouping):
                bk.compile_config(
                    helion.Config(
                        block_sizes=[128, 32],
                        pallas_loop_type="unroll",
                        pallas_worklist_grouping=grouping,
                    ),
                    allow_print=False,
                )


@onlyBackends(["pallas"])
@unittest.skipUnless(HAS_JAX, "jax not available")
class TestWorklistRender(unittest.TestCase):
    """The generated jnp _build_worklist.

    Renders the builder from a real plan, execs it under JAX (CPU), and checks
    it matches the library flatten_worklist -- proving the resolver output drops
    straight into a runnable jnp builder with a traced num_work.
    """

    BLOCK = 32

    def _render_and_exec(self, plan, offset_arrays, upper):
        src, offset_params = render_build_worklist(
            plan, block_expr=str(self.BLOCK), upper_expr=str(upper)
        )
        # The rendered builder now calls a module-level ``flatten_worklist``
        # (provided by the backend's embedded-helper inlining in real generated
        # modules) rather than importing it inline, so supply it here.
        namespace: dict = {"flatten_worklist": flatten_worklist}
        exec(compile(src, "<build_worklist>", "exec"), namespace)
        builder = namespace["_build_worklist"]
        return src, offset_params, builder(*offset_arrays)

    def test_dense_kv_builder_matches_flatten(self):
        qlens = [20, 40, 5, 33]
        qo = _offsets(qlens)
        lq = int(qo[-1])
        bk = _dense_kv_kernel.bind(
            (
                torch.randn(lq, 2, 8),
                torch.randn(4, 16, 2, 8),
                torch.randn(4, 16, 2, 8),
                qo,
            )
        )
        with bk.env:
            plan = detect_compact_worklist_plan(bk.host_function)
        upper = packed_upper_bound(lq, 4, self.BLOCK)
        qo_j = jnp.asarray(qo.numpy())
        src, offset_params, meta = self._render_and_exec(plan, (qo_j,), upper)

        self.assertEqual(offset_params, ["q_offsets"])
        self.assertIn("flatten_worklist(", src)
        self.assertIn("jnp.arange(q_offsets.shape[0] - 1", src)
        # No dependent range for dense-KV.
        self.assertNotIn("dep_base", src)
        self.assertIsNone(meta.range_start)

        ref = flatten_worklist(qo_j[:-1], qo_j[1:] - qo_j[:-1], self.BLOCK, upper)
        nw = int(meta.num_work)
        self.assertEqual(nw, int(ref.num_work))
        self.assertEqual(nw, sum(-(-n // self.BLOCK) for n in qlens))
        np.testing.assert_array_equal(
            np.asarray(meta.tile_starts)[:nw], np.asarray(ref.tile_starts)[:nw]
        )
        np.testing.assert_array_equal(
            np.asarray(meta.tile_extents)[:nw], np.asarray(ref.tile_extents)[:nw]
        )

    def test_fully_jagged_builder_has_raw_dep_range(self):
        qlens = [20, 40, 5, 33]
        kvlens = [16, 0, 30, 8]  # owner 1 has an empty KV range
        qo = _offsets(qlens)
        kvo = _offsets(kvlens)
        lq = int(qo[-1])
        lkv = int(kvo[-1])
        bk = _fully_jagged_kernel.bind(
            (
                torch.randn(lq, 2, 8),
                torch.randn(lkv, 2, 8),
                torch.randn(lkv, 2, 8),
                qo,
                kvo,
            )
        )
        with bk.env:
            plan = detect_compact_worklist_plan(bk.host_function)
        upper = packed_upper_bound(lq, 4, self.BLOCK)
        qo_j = jnp.asarray(qo.numpy())
        kvo_j = jnp.asarray(kvo.numpy())
        src, offset_params, meta = self._render_and_exec(plan, (qo_j, kvo_j), upper)

        self.assertEqual(offset_params, ["q_offsets", "kv_offsets"])
        self.assertIn("dep_base=dep_base, dep_len=dep_len", src)
        self.assertIsNotNone(meta.range_start)

        nw = int(meta.num_work)
        owners = np.asarray(meta.owner_ids)[:nw]
        rl = np.asarray(meta.range_len)[:nw]
        # Empty KV stored RAW (not clamped up), nonzero preserved.
        self.assertTrue((rl[owners == 1] == 0).all())
        self.assertTrue((rl[owners == 2] == 30).all())


# ---------------------------------------------------------------------------
# Review-feedback hardening
# ---------------------------------------------------------------------------


@helion.kernel(backend="pallas", static_shapes=True)
def _dual_offset_kernel(q, lo, hi):
    # Distinct begin/end tensors (lo[g]/hi[g]); arrays have B entries (not B+1),
    # so num_owners must be lo.shape[0], NOT lo.shape[0] - 1.
    out = torch.empty_like(q)
    for seq in hl.grid(lo.size(0)):
        for tile in hl.tile(lo[seq], hi[seq]):
            out[tile, :, :] = q[tile, :, :] * 2.0
    return out


@onlyBackends(["pallas"])
@unittest.skipUnless(HAS_JAX, "jax not available")
class TestBuilderDistinctTensors(unittest.TestCase):
    """Builder render with distinct begin/end tensors (feedback #2)."""

    BLOCK = 8

    def test_lo_hi_builder_includes_both_args(self):
        # Render must accept distinct begin/end tensors (lo[g]/hi[g]) -- this is
        # the render-layer generality of feedback #2.  Detection now REJECTS this
        # idiom for store safety (see TestUpperBoundPacking), so the plan is built
        # manually here to keep the render path covered for a future non-packed PR.
        lo = torch.tensor([0, 30, 70], dtype=torch.int32)
        hi = torch.tensor([20, 60, 99], dtype=torch.int32)
        plan = CompactWorklistPlan(
            axes=(
                _axis("owner_grid", "seq", 0),
                Axis(
                    kind="compact_tile",
                    block_id=1,
                    loop_var="tile",
                    base=_expr("lo[seq]"),
                    length=_expr("hi[seq] - lo[seq]"),
                    block_size_var="",
                ),
            ),
            tensor_policies=(TensorPolicy(arg_name="q", kind="compact_aligned_load"),),
            upper_bound_expr="",
            num_owners_expr="lo.shape[0]",
        )
        # num_owners from the hl.grid bound (lo.size(0) -> lo.shape[0]), no -1.
        self.assertEqual(plan.num_owners_expr, "lo.shape[0]")
        upper = packed_upper_bound(120, 3, self.BLOCK)
        src, offset_params = render_build_worklist(
            plan, block_expr=str(self.BLOCK), upper_expr=str(upper)
        )
        # Both lo and hi must be parameters (hi was missing before the fix).
        self.assertEqual(offset_params, ["lo", "hi"])
        self.assertIn("jnp.arange(lo.shape[0]", src)

        # The rendered builder now calls a module-level ``flatten_worklist``
        # (supplied by the backend's embedded-helper inlining in real modules)
        # rather than importing it inline, so provide it here.
        namespace: dict = {"flatten_worklist": flatten_worklist}
        exec(compile(src, "<bw>", "exec"), namespace)
        meta = namespace["_build_worklist"](
            jnp.asarray(lo.numpy()), jnp.asarray(hi.numpy())
        )
        lengths = (hi - lo).tolist()
        ref = flatten_worklist(
            jnp.asarray(lo.numpy()),
            jnp.asarray((hi - lo).numpy()),
            self.BLOCK,
            upper,
        )
        nw = int(meta.num_work)
        self.assertEqual(nw, int(ref.num_work))
        self.assertEqual(nw, sum(-(-n // self.BLOCK) for n in lengths))
        np.testing.assert_array_equal(
            np.asarray(meta.tile_starts)[:nw], np.asarray(ref.tile_starts)[:nw]
        )


class _StubParams:
    def __init__(self, arguments):
        self.arguments = arguments


class _StubHostFn:
    """Minimal HostFunction stand-in for _validate_host_bounds unit tests."""

    def __init__(self, arg_tensors):
        # arg_tensors: dict[name -> torch.Tensor] (1-D = offsets, >1-D = data).
        self.args = ast.arguments(
            posonlyargs=[],
            args=[ast.arg(arg=n) for n in arg_tensors],
            vararg=None,
            kwonlyargs=[],
            kw_defaults=[],
            kwarg=None,
            defaults=[],
        )
        self.local_types = None
        self.params = _StubParams(dict(arg_tensors))


def _bound_axis(base_src, length_src):
    return Axis(
        kind="compact_tile",
        block_id=1,
        loop_var="tile_q",
        base=_expr(base_src),
        length=_expr(length_src),
        block_size_var="",
    )


@onlyBackends(["pallas"])
class TestHostBoundValidation(unittest.TestCase):
    """detect rejects non-host-evaluable / non-offsets bounds (feedback #3, #4)."""

    def _host_fn(self):
        return _StubHostFn(
            {
                "q": torch.empty(64, 2, 8),  # 3-D data tensor
                "q_offsets": torch.empty(5, dtype=torch.int32),  # 1-D offsets
            }
        )

    _OWNERS = "q_offsets.shape[0] - 1"

    def test_host_offsets_tensor_accepted(self):
        host_fn = self._host_fn()
        axes = [_bound_axis("q_offsets[seq]", "q_offsets[seq + 1] - q_offsets[seq]")]
        _validate_host_bounds(host_fn, axes, "seq", self._OWNERS)  # no raise

    def test_invalid_bounds_rejected(self):
        cases = [
            (
                "unknown_device_value",
                self._host_fn(),
                [_bound_axis("q_offsets[seq]", "dev[seq] - q_offsets[seq]")],
                self._OWNERS,
            ),
            (
                "multidim_data_tensor",
                self._host_fn(),
                [_bound_axis("q_offsets[seq]", "q[seq]")],
                self._OWNERS,
            ),
            (
                "scalar_num_owners",
                _StubHostFn({"q_offsets": torch.empty(5, dtype=torch.int32), "B": 4}),
                [_bound_axis("q_offsets[seq]", "q_offsets[seq + 1] - q_offsets[seq]")],
                "B",
            ),
            (
                "scalar_bound",
                _StubHostFn({"q_offsets": torch.empty(5, dtype=torch.int32), "S": 16}),
                [_bound_axis("q_offsets[seq]", "S")],
                self._OWNERS,
            ),
        ]
        for name, host_fn, axes, owners in cases:
            with self.subTest(name=name), self.assertRaises(exc.InvalidConfig):
                _validate_host_bounds(host_fn, axes, "seq", owners)


@onlyBackends(["pallas"])
class TestPolicyClassification(unittest.TestCase):
    """Unsupported flattened-axis indexing is rejected, not silently dropped."""

    def _grid_loop(self, src):
        return ast.parse(src).body[0]

    def test_leading_dim_classified(self):
        loop = self._grid_loop(
            "for seq in g:\n"
            "    for tile_q in t:\n"
            "        out[tile_q, :, :] = q[tile_q, :, :]\n"
        )
        policies = {
            p.arg_name: p.kind
            for p in _classify_tensor_policies(loop, "seq", "tile_q", None, set())
        }
        self.assertEqual(policies["q"], "compact_aligned_load")
        self.assertEqual(policies["out"], "compact_exact_store")

    def test_non_leading_flattened_dim_rejected(self):
        loop = self._grid_loop(
            "for seq in g:\n"
            "    for tile_q in t:\n"
            "        out[:, tile_q, :] = q[:, tile_q, :]\n"
        )
        with self.assertRaises(exc.InvalidConfig):
            _classify_tensor_policies(loop, "seq", "tile_q", None, set())

    def test_ordered_axis_store_rejected(self):
        loop = self._grid_loop(
            "for seq in g:\n"
            "    for tile_q in tq:\n"
            "        for tile_kv in tkv:\n"
            "            out[tile_kv, :, :] = k[tile_kv, :, :]\n"
        )
        with self.assertRaisesRegex(exc.InvalidConfig, "ordered-axis stores"):
            _classify_tensor_policies(loop, "seq", "tile_q", "tile_kv", set())


@onlyBackends(["pallas"])
class TestWorklistConfig(unittest.TestCase):
    """Flattening is explicit, validated, and emitted only for matching kernels."""

    def _kernel(self, fn, config):
        return helion.kernel(fn, config=config, static_shapes=True, backend="pallas")

    def test_grouping_one_generates_worklist(self):
        def fn(q, k, v, q_offsets):
            out = torch.empty_like(q)
            for seq_idx in hl.grid(q_offsets.size(0) - 1):
                k_blk = k[seq_idx, :, :, :].transpose(0, 1)
                v_blk = v[seq_idx, :, :, :].transpose(0, 1)
                for tile_q in hl.tile(q_offsets[seq_idx], q_offsets[seq_idx + 1]):
                    q_blk = q[tile_q, :, :].transpose(0, 1)
                    scores = torch.bmm(q_blk, k_blk.transpose(-2, -1))
                    out[tile_q, :, :] = (
                        torch.bmm(scores.to(v.dtype), v_blk)
                        .transpose(0, 1)
                        .to(out.dtype)
                    )
            return out

        qo = _offsets([12, 20, 5, 30])
        lq = int(qo[-1])
        args = (
            torch.randn(lq, 2, 8),
            torch.randn(4, 16, 2, 8),
            torch.randn(4, 16, 2, 8),
            qo,
        )
        kernel = self._kernel(fn, _worklist_config([8]))
        bound = kernel.bind(args)
        code = bound.to_triton_code(_worklist_config([8]))
        # The unified launcher selects its flattened path from the generated
        # builder kwargs; there is no separate launcher name.
        self.assertIn("_compact_build_worklist=_build_worklist", code)
        self.assertIn("def _build_worklist(", code)
        # Regular output imports ``flatten_worklist`` from helion (the builder calls
        # it as a module-level name); the dependency-free path embeds it instead.
        self.assertIn(
            "from helion.runtime.pallas.compact_worklist import flatten_worklist", code
        )
        ast.parse(code)
        # Dependency-free output embeds the helper source at module scope (no helion
        # import), so the standalone is self-contained, and it still parses.
        free = bound.to_code(
            _worklist_config([8]),
            options=helion.OutputCodeOptions(allow_helion_deps=False),
        )
        self.assertIn("def flatten_worklist(", free)
        self.assertNotIn("from helion.runtime.pallas.compact_worklist import", free)
        self.assertNotIn("import helion", free)
        ast.parse(free)
        # Offsets arg index is non-empty (q_offsets feeds the builder).
        self.assertRegex(code, r"_compact_offset_arg_indices=\[\d")
        self.assertIn("_compact_num_scalar_prefetch=3", code)
        self.assertIn("_wid = pl.program_id(0)", code)
        self.assertIn("work_seq_ref[_wid]", code)

    def test_unsupported_kernel_downgrades(self):
        """A kernel with no owner ``hl.grid`` can't build a compact-worklist
        plan, but ``pallas_worklist_grouping`` is an independent autotune knob
        that may still be set on it. Compiling with grouping in (1, 2) must
        downgrade to a no-op — the generated code contains no compact-worklist
        builder — rather than raising ``InvalidConfig`` past the autotuner's
        skip path (which would fail the whole sweep step)."""

        def fn(x, y):
            out = torch.empty_like(x)
            for tile in hl.tile(out.size()):
                out[tile] = x[tile] + y[tile]
            return out

        kernel = self._kernel(fn, _worklist_config([16, 16]))
        args = (torch.randn(64, 64), torch.randn(64, 64))
        bound = kernel.bind(args)
        for grouping in (1, 2):
            with self.subTest(grouping=grouping):
                code = bound.to_code(_worklist_config([16, 16], grouping=grouping))
                self.assertNotIn("_compact_build_worklist=", code)
                self.assertNotIn("def _build_worklist(", code)

    def test_invalid_worklist_grouping_raises(self):
        args = (torch.randn(64, 64), torch.randn(64, 64))
        bound = _add_kernel.bind(args)
        for grouping in (True, -1, 3):
            with (
                self.subTest(grouping=grouping),
                self.assertRaisesRegex(
                    exc.InvalidConfig, "Invalid pallas_worklist_grouping"
                ),
            ):
                bound.to_triton_code(
                    helion.Config(
                        block_sizes=[16, 16],
                        pallas_worklist_grouping=grouping,
                    )
                )

    def test_grouping_zero_is_noop_for_unsupported_kernel(self):
        args = (torch.randn(64, 64), torch.randn(64, 64))
        code = _add_kernel.bind(args).to_triton_code(
            helion.Config(
                block_sizes=[16, 16],
                pallas_worklist_grouping=0,
            )
        )
        self.assertNotIn("_compact_build_worklist", code)
        self.assertNotIn("_build_worklist", code)

    def test_grouping_zero_dynamic_unroll_raises(self):
        qo = _offsets([12, 20, 5, 30])
        lq = int(qo[-1])
        args = (
            torch.randn(lq, 2, 8),
            torch.randn(4, 16, 2, 8),
            torch.randn(4, 16, 2, 8),
            qo,
        )
        with self.assertRaisesRegex(
            exc.InvalidConfig, "requires static inner-loop bounds"
        ):
            _dense_kv_kernel.bind(args).to_triton_code(
                helion.Config(
                    block_sizes=[8],
                    pallas_loop_type="unroll",
                    pallas_worklist_grouping=0,
                )
            )


@onlyBackends(["pallas"])
class TestStaticInnerLoopWorklist(unittest.TestCase):
    """A compact tile holding only static inner loops (a grouped GEMM).

    With ``pallas_worklist_grouping=1`` and ``pallas_loop_type='unroll'`` the
    kernel fills its worklist in SMEM (``_fill_worklist``) and the launcher
    slices the compact tensors at sublane-aligned rows. Runs on CPU:
    ``kernel.bind`` traces with fake tensors.
    """

    def _bound(self, dtype=torch.bfloat16, kernel=_grouped_gemm_kernel):
        offsets = _offsets([5, 0, 20, 7])
        args = (
            torch.randn(int(offsets[-1]), 128, dtype=dtype),
            torch.randn(4, 128, 256, dtype=dtype),
            offsets,
        )
        return kernel.bind(args)

    def test_detects_static_inner_loops(self):
        bound = self._bound()
        with bound.env:
            plan = detect_compact_worklist_plan(bound.host_function)
        self.assertTrue(plan.static_inner_loops)
        self.assertIsNone(plan.ordered_axis)
        # The owner count comes from rhs.size() and folds to a literal.
        self.assertEqual(plan.num_owners_expr, "4")

        # No inner loop, or an ordered (jagged) one, does not set static_inner_loops.
        qo = _offsets([16, 16])
        lq = int(qo[-1])
        q = torch.randn(lq, 2, 8)
        kv = torch.randn(2, 16, 2, 8)
        jagged = torch.randn(lq, 2, 8)
        for kernel, args in (
            (_dense_kv_kernel, (q, kv, kv, qo)),
            (_fully_jagged_kernel, (q, jagged, jagged, qo, qo)),
        ):
            with self.subTest(kernel=kernel.fn.__name__):
                other = kernel.bind(args)
                with other.env:
                    plan = detect_compact_worklist_plan(other.host_function)
                self.assertFalse(plan.static_inner_loops)

    def test_worklist_is_filled_in_kernel(self):
        bound = self._bound()
        config = _worklist_config([32, 256, 128])
        code = bound.to_triton_code(config)
        self.assertIn("def _fill_worklist(", code)
        self.assertIn("_compact_fill_worklist=_fill_worklist", code)
        self.assertNotIn("_compact_build_worklist=", code)
        # bf16 rows tile in 16-row sublane groups.
        self.assertIn("_compact_sublane=16", code)
        self.assertIn(
            "from helion.runtime.pallas.compact_worklist import fill_owner_tiles", code
        )
        ast.parse(code)
        free = bound.to_code(
            config, options=helion.OutputCodeOptions(allow_helion_deps=False)
        )
        self.assertIn("def fill_owner_tiles(", free)
        self.assertNotIn("import helion", free)
        ast.parse(free)

        # Other loop types keep the per-owner grid; grouping=2 is rejected.
        for loop_type in ("fori_loop", "emit_pipeline"):
            with self.subTest(loop_type=loop_type):
                other = bound.to_triton_code(
                    _worklist_config([32, 256, 128], loop_type=loop_type)
                )
                self.assertIn("_launcher(_helion__grouped_gemm_kernel, (4,),", other)
                self.assertNotIn("_compact_", other)
        with self.assertRaisesRegex(
            exc.InvalidConfig, "requires static inner-loop bounds"
        ):
            bound.to_triton_code(_worklist_config([32, 256, 128], grouping=2))

    def test_sublane_follows_the_dtype(self):
        code = self._bound(torch.float32).to_triton_code(
            _worklist_config([32, 256, 128])
        )
        self.assertIn("_compact_sublane=8", code)

    def test_block_must_be_a_multiple_of_the_sublane(self):
        with self.assertRaisesRegex(exc.InvalidConfig, "multiple of the sublane 16"):
            self._bound().to_triton_code(_worklist_config([8, 256, 128]))

    def test_buffer_counts_reach_the_launcher(self):
        bound = self._bound()
        config = helion.Config(
            block_sizes=[32, 256, 128],
            pallas_loop_type="unroll",
            pallas_worklist_grouping=1,
            pallas_worklist_buffer_count=[3, 4, 2],
        )
        code = bound.to_triton_code(config)
        args, kwargs = self._launcher_call(code)
        self.assertEqual(
            ast.literal_eval(kwargs["_compact_buffer_counts"]),
            {args.index("lhs"): 3, args.index("rhs"): 4},
        )
        default = bound.to_triton_code(_worklist_config([32, 256, 128]))
        self.assertNotIn("_compact_buffer_counts", default)

    def test_row_buckets_add_a_body_per_bucket(self):
        bound = self._bound()
        code = bound.to_triton_code(_worklist_config([64, 256, 128], bucket_rows=16))
        self.assertIn("lax.switch(", code)
        # No bucket, or one of the whole block, keeps the single body.
        for bucket in (0, 64):
            with self.subTest(bucket=bucket):
                other = bound.to_triton_code(
                    _worklist_config([64, 256, 128], bucket_rows=bucket)
                )
                self.assertNotIn("lax.switch(", other)

    def test_row_buckets_must_tile_the_block_in_sublanes(self):
        bound = self._bound()
        for bucket in (8, 48):
            with (
                self.subTest(bucket=bucket),
                self.assertRaisesRegex(
                    exc.InvalidConfig,
                    "must be a multiple of the sublane 16 and divide the block 64",
                ),
            ):
                bound.to_triton_code(
                    _worklist_config([64, 256, 128], bucket_rows=bucket)
                )

    @staticmethod
    def _device_function(code):
        """Source of the generated device function (``_helion_*``)."""
        (fn,) = [
            node
            for node in ast.parse(code).body
            if isinstance(node, ast.FunctionDef) and node.name.startswith("_helion_")
        ]
        return ast.unparse(fn)

    def test_compact_window_carry_needs_no_row_offset(self):
        # A compact window holds a single work item, so its carry store does not
        # compare the tile's row offset with the work item's bounds.
        bound = self._bound()
        for block in (16, 32):
            with self.subTest(block=block):
                code = self._device_function(
                    bound.to_triton_code(_worklist_config([block, 256, 128]))
                )
                self.assertNotIn("offset_1", code)

    @staticmethod
    def _launcher_call(code):
        """The tensor args (as source) and keywords of the ``_launcher`` call."""
        (call,) = [
            node
            for node in ast.walk(ast.parse(code))
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "_launcher"
        ]
        args = [ast.unparse(arg) for arg in call.args[2:]]  # after kernel, grid
        return args, {kw.arg: kw.value for kw in call.keywords}

    @staticmethod
    def _lhs_load(code):
        # The first load, of ``lhs``: raw, or selected by its tile's mask.
        (line,) = [
            line.strip()
            for line in code.splitlines()
            if line.strip().startswith("load = ") and "lhs" in line
        ]
        return line

    def test_row_local_tiles_load_unowned_rows_unmasked(self):
        # Each output row reads only the same lhs row, and the carry store keeps
        # only the owned rows (``jnp.where``), so the rows a tile does not own
        # need not be zeroed on load.
        for kernel in (_grouped_gemm_kernel, _grouped_gemm_dot_kernel):
            with self.subTest(kernel=kernel.fn.__name__):
                code = self._bound(kernel=kernel).to_triton_code(
                    _worklist_config([32, 256, 128])
                )
                self.assertNotIn("mask", self._lhs_load(code))
                self.assertIn("jnp.where(mask_", code)

        # Row-mixing ops (column sum) or non-worklist carry stores keep the
        # load mask.
        for kernel, loop_type in (
            (_grouped_gemm_centered_kernel, "unroll"),
            (_grouped_gemm_kernel, "fori_loop"),
        ):
            with self.subTest(kernel=kernel.fn.__name__, loop_type=loop_type):
                code = self._bound(kernel=kernel).to_triton_code(
                    _worklist_config([32, 256, 128], loop_type=loop_type)
                )
                self.assertIn("jnp.where(mask_", self._lhs_load(code))


@skipUnlessPallas("compact worklist numerics need Pallas TPU")
class TestStaticInnerLoopNumerics(unittest.TestCase):
    """The in-kernel worklist's grouped GEMM matches eager.

    Compares rows ``[0, offsets[-1])`` only: later rows are undefined. A
    single K tile keeps the kernel's per-tile bf16 matmul rounding equal to
    the reference's.
    """

    def _check(
        self,
        lengths,
        *,
        extra_rows=0,
        extra_fill=None,
        buffer_counts=None,
        kernel=_grouped_gemm_kernel,
        blocks=(16, 32),
        bucket_rows=0,
    ):
        offsets = _offsets(lengths)
        total = int(offsets[-1])
        torch.manual_seed(0)
        lhs = torch.randn(total + extra_rows, 128, dtype=torch.bfloat16)
        if extra_fill is not None:
            lhs[total:] = extra_fill
        rhs = torch.randn(len(lengths), 128, 256, dtype=torch.bfloat16)
        ref = _eager_grouped_gemm(lhs, rhs, offsets)
        args = (lhs.to(DEVICE), rhs.to(DEVICE), offsets.to(DEVICE))
        for block in blocks:
            with self.subTest(block=block):
                config = dict(
                    _worklist_config([block, 256, 128], bucket_rows=bucket_rows)
                )
                if buffer_counts is not None:
                    config["pallas_worklist_buffer_count"] = buffer_counts
                code, out = code_and_output(kernel, args, **config)
                self.assertIn("_compact_fill_worklist=_fill_worklist", code)
                self.assertNotIn("mask", TestStaticInnerLoopWorklist._lhs_load(code))
                self.assertEqual("lax.switch(" in code, 0 < bucket_rows < block)
                torch.testing.assert_close(out[:total].cpu(), ref, rtol=2e-2, atol=2e-2)

    def test_empty_owners(self):
        # Empty owners first, between others and last, at unaligned rows.
        self._check([0, 21, 0, 0, 11, 0])

    def test_owners_straddle_sublane_and_block_boundaries(self):
        self._check([5, 40, 3, 30, 70])

    def test_owners_inside_one_sublane_tile(self):
        self._check([1, 2, 3, 1])

    def test_rows_past_the_last_offset(self):
        self._check([5, 0, 20, 7], extra_rows=19)

    def test_unowned_nan_rows_stay_out(self):
        # The last owner ends mid-sublane, so its last tile reads (unmasked)
        # NaN rows past the last offset; they must not reach the owned rows.
        for kernel in (_grouped_gemm_kernel, _grouped_gemm_dot_kernel):
            with self.subTest(kernel=kernel.fn.__name__):
                self._check(
                    [5, 0, 20, 9],
                    extra_rows=19,
                    extra_fill=float("nan"),
                    kernel=kernel,
                )

    def test_buffer_counts(self):
        self._check([5, 40, 3, 30, 70], buffer_counts=[3, 4, 2])

    def test_row_buckets(self):
        # Work items of 1..block live rows, starting at aligned and unaligned
        # rows, run every branch: tiny owners inside one sublane tile, owners
        # straddling bucket and block boundaries, empty owners, an owner of
        # several full blocks.
        for lengths in (
            [5, 40, 3, 30, 70],
            [0, 21, 0, 0, 11, 0],
            [1, 2, 3, 1],
            [150, 3, 64, 17],
        ):
            with self.subTest(lengths=lengths):
                self._check(lengths, blocks=(32, 64, 128), bucket_rows=16)
        self._check([150, 3, 64, 17], blocks=(128,), bucket_rows=32)

    def test_row_buckets_keep_unowned_nan_rows_out(self):
        for kernel in (_grouped_gemm_kernel, _grouped_gemm_dot_kernel):
            with self.subTest(kernel=kernel.fn.__name__):
                self._check(
                    [5, 0, 20, 9],
                    extra_rows=19,
                    extra_fill=float("nan"),
                    kernel=kernel,
                    blocks=(64,),
                    bucket_rows=16,
                )


@skipUnlessPallas("fill_owner_tiles writes SMEM refs inside a Pallas kernel")
class TestFillOwnerTiles(unittest.TestCase):
    """The in-kernel worklist splits each owner at sublane-aligned rows."""

    @staticmethod
    def _reference(lengths, block, sublane):
        tiles = []
        base = 0
        for owner, length in enumerate(lengths):
            end = base + length
            if length:
                for tile in range(base - base % sublane, end, block):
                    start = max(tile, base)
                    tiles.append((owner, start, min(tile + block, end) - start))
            base = end
        return tiles

    @staticmethod
    def _fill(lengths, block, sublane):
        from jax.experimental import pallas as pl
        from jax.experimental.pallas import tpu as pltpu

        from helion.runtime.pallas.compact_worklist import aligned_upper_bound
        from helion.runtime.pallas.compact_worklist import fill_owner_tiles

        owners = len(lengths)
        upper = aligned_upper_bound(sum(lengths), owners, block, sublane)

        def kernel(offsets_ref, num_work_ref, owner_ref, start_ref, extent_ref):
            def owner_tiles(owner, num_work):
                base = offsets_ref[owner]
                length = offsets_ref[owner + 1] - base
                return fill_owner_tiles(
                    num_work,
                    owner,
                    base,
                    length,
                    block,
                    sublane,
                    owner_ref,
                    start_ref,
                    extent_ref,
                )

            num_work_ref[0] = jax.lax.fori_loop(0, owners, owner_tiles, jnp.int32(0))

        smem = pl.BlockSpec(memory_space=pltpu.SMEM)
        table = jax.ShapeDtypeStruct((upper,), jnp.int32)
        num_work, owner, start, extent = pl.pallas_call(
            kernel,
            out_shape=(jax.ShapeDtypeStruct((1,), jnp.int32), table, table, table),
            in_specs=[smem],
            out_specs=(smem, smem, smem, smem),
            interpret=is_pallas_interpret(),
        )(jnp.asarray(_offsets(lengths).numpy()))
        tiles = [
            (int(owner[i]), int(start[i]), int(extent[i]))
            for i in range(int(num_work[0]))
        ]
        return tiles, upper

    def test_matches_reference(self):
        mixed = [0, 5, 0, 40, 3, 0, 100]
        for lengths, block, sublane in (
            (mixed, 16, 16),
            (mixed, 32, 16),
            ([7, 13, 9], 8, 8),
            ([0, 0, 0], 32, 16),
        ):
            with self.subTest(lengths=lengths, block=block, sublane=sublane):
                tiles, upper = self._fill(lengths, block, sublane)
                self.assertEqual(tiles, self._reference(lengths, block, sublane))
                self.assertLessEqual(len(tiles), upper)
                for _owner, start, extent in tiles:
                    # Each tile fits the aligned window the kernel reads.
                    end = start + extent
                    window = -(-end // sublane) * sublane - (start - start % sublane)
                    self.assertLessEqual(window, block)


@onlyBackends(["pallas"])
class TestWorklistLoopDispatch(unittest.TestCase):
    @staticmethod
    def _fully_jagged_args():
        qo = _offsets([12, 20, 5, 30])
        kvo = _offsets([13, 7, 19, 11])
        lq, lkv = int(qo[-1]), int(kvo[-1])
        return (
            torch.randn(lq, 4, 128),
            torch.randn(lkv, 4, 128),
            torch.randn(lkv, 4, 128),
            qo,
            kvo,
        )

    @staticmethod
    def _causal_jagged_args():
        offsets = _offsets([12, 20, 5, 30])
        length = int(offsets[-1])
        return (
            torch.randn(length, 4, 128),
            torch.randn(length, 4, 128),
            torch.randn(length, 4, 128),
            offsets,
        )

    def test_dependent_tile_end_preserves_source_range(self):
        args = self._causal_jagged_args()
        bound = _causal_jagged_kernel.bind(args)
        assert bound.host_function is not None
        with bound.env:
            plan = detect_compact_worklist_plan(bound.host_function)
        self.assertTrue(plan.ordered_end_clamped_to_compact)
        ordered = plan.ordered_axis
        assert ordered is not None
        self.assertEqual(
            ast.unparse(ordered.length),
            "offsets[seq_idx + 1] - offsets[seq_idx]",
        )

    def test_sliding_window_preserves_source_range(self):
        args = self._causal_jagged_args()
        bound = _sliding_window_jagged_kernel.bind(args)
        assert bound.host_function is not None
        with bound.env:
            plan = detect_compact_worklist_plan(bound.host_function)
        self.assertEqual(plan.ordered_begin_window, _SLIDING_WINDOW)
        self.assertTrue(plan.ordered_end_clamped_to_compact)
        ordered = plan.ordered_axis
        assert ordered is not None
        # Both clamps narrow only the compute range; the resident window and
        # its refills still cover the whole source range.
        self.assertEqual(ast.unparse(ordered.base), "offsets[seq_idx]")
        self.assertEqual(
            ast.unparse(ordered.length),
            "offsets[seq_idx + 1] - offsets[seq_idx]",
        )

    def test_sliding_window_composes_with_loop_types_and_grouping(self):
        args = self._causal_jagged_args()
        window_begin = (
            f"jnp.maximum(k_begin_ref[_wid], q_begin_ref[_wid] - {_SLIDING_WINDOW})"
        )
        compute_end = (
            "jnp.minimum(k_begin_ref[_wid] + k_len_ref[_wid], "
            "q_begin_ref[_wid] + q_extent_ref[_wid])"
        )
        for grouping in (1, 2):
            for loop_type, marker in (
                ("unroll", "def _dynamic_unroll_body"),
                ("fori_loop", "jax.lax.fori_loop"),
                ("emit_pipeline", "pltpu.emit_pipeline"),
            ):
                with self.subTest(grouping=grouping, loop_type=loop_type):
                    code = _sliding_window_jagged_kernel.bind(args).to_triton_code(
                        _worklist_config([8, 8], grouping=grouping, loop_type=loop_type)
                    )
                    self.assertIn(marker, code)
                    self.assertIn(window_begin, code)
                    self.assertIn(compute_end, code)
                    if loop_type == "unroll":
                        # Resident reads stay window-relative off the source
                        # start, so a begin past that start needs no rebasing.
                        self.assertIn("pl.ds(offset_2 - k_begin_ref[_wid]", code)

    def test_dependent_tile_end_composes_with_loop_types_and_grouping(self):
        args = self._causal_jagged_args()
        for grouping in (1, 2):
            for loop_type, marker in (
                ("unroll", "def _dynamic_unroll_body"),
                ("fori_loop", "jax.lax.fori_loop"),
                ("emit_pipeline", "pltpu.emit_pipeline"),
            ):
                with self.subTest(grouping=grouping, loop_type=loop_type):
                    code = _causal_jagged_kernel.bind(args).to_triton_code(
                        _worklist_config([8, 8], grouping=grouping, loop_type=loop_type)
                    )
                    self.assertIn(marker, code)
                    self.assertIn(
                        "jnp.minimum(k_begin_ref[_wid] + k_len_ref[_wid], "
                        "q_begin_ref[_wid] + q_extent_ref[_wid])",
                        code,
                    )
                    if loop_type == "unroll":
                        self.assertNotIn("pltpu.make_async_copy", code)
                        self.assertNotIn("dma_semaphore", code)
                        self.assertNotIn("scratch_0", code)

    def test_unroll_uses_resident_value_carry(self):
        code = _fully_jagged_kernel.bind(self._fully_jagged_args()).to_triton_code(
            _worklist_config([8, 8])
        )

        # A flattened unroll reduction uses a dynamic value-carried resident
        # loop, reuses the unified launcher, and keeps q/out in aligned windows.
        # The transpose-cache structure is covered by TestResidentPrepHoistCodegen.
        self.assertIn("def _dynamic_unroll_body", code)
        self.assertIn("lax.fori_loop", code)
        self.assertNotIn("pltpu.emit_pipeline(", code)
        self.assertNotIn("scratch_0", code)
        self.assertIn("_compact_aligned_arg_indices=", code)

    def test_pre_broadcast_dropped_when_loop_type_cannot_apply_it(self):
        """The transform widens loop-carried VMEM scratch, which only the
        streaming lowerings allocate.  Pinning the flag off for "unroll" keeps
        both settings from autotuning as two configs that generate one kernel.
        """
        spec = _fully_jagged_kernel.bind(self._fully_jagged_args()).env.config_spec
        for loop_type, retained in (
            ("unroll", False),
            ("fori_loop", True),
            ("emit_pipeline", True),
        ):
            with self.subTest(loop_type=loop_type):
                config: dict[str, object] = {
                    "block_sizes": [8, 8],
                    "pallas_loop_type": loop_type,
                    "pallas_worklist_grouping": 1,
                    "pallas_pre_broadcast": True,
                }
                spec.normalize(config)
                self.assertEqual("pallas_pre_broadcast" in config, retained)

    def test_grouping_two_emits_static_compact_variants(self):
        qo = _offsets([12, 20, 5, 30])
        lq = int(qo[-1])
        args = (
            torch.randn(lq, 4, 128),
            torch.randn(4, 16, 4, 128),
            torch.randn(4, 16, 4, 128),
            qo,
        )
        code = _dense_kv_kernel.bind(args).to_triton_code(
            _worklist_config([8], grouping=2)
        )

        self.assertIn("grouping=2", code)
        self.assertIn("@pl.when(q_extent_ref[_wid] <= 8)", code)
        self.assertIn("@pl.when(q_extent_ref[_wid] > 8)", code)
        self.assertIn("_BLOCK_SIZE_1 = int(8)", code)
        self.assertIn("_BLOCK_SIZE_2 = int(16)", code)
        self.assertIn("q[pl.ds(0, _BLOCK_SIZE_1)", code)
        self.assertIn("q[pl.ds(0, _BLOCK_SIZE_2)", code)
        self.assertIn("out[:, :, :] = jnp.zeros_like(out[:, :, :])", code)
        self.assertIn("_compact_block=16", code)
        self.assertIn("_compact_num_scalar_prefetch=3", code)

    def test_grouping_two_composes_with_loop_types(self):
        for loop_type in ("unroll", "emit_pipeline", "fori_loop"):
            with self.subTest(loop_type=loop_type):
                code = _fully_jagged_kernel.bind(
                    self._fully_jagged_args()
                ).to_triton_code(
                    _worklist_config([8, 8], loop_type=loop_type, grouping=2)
                )
                self.assertIn("@pl.when(q_extent_ref[_wid] <= 8)", code)
                self.assertIn("@pl.when(q_extent_ref[_wid] > 8)", code)
                if loop_type == "unroll":
                    self.assertEqual(code.count("def _rc_prep_refill():"), 1)
                    self.assertNotIn("k_prep_1", code)
                elif loop_type == "emit_pipeline":
                    self.assertEqual(code.count("pltpu.emit_pipeline("), 2)
                    self.assertNotIn("_rc_prep_refill", code)
                else:
                    self.assertIn("pltpu.make_async_copy", code)
                    self.assertNotIn("k_buf_1", code)
                    self.assertNotIn("v_buf_1", code)

    def test_emit_pipeline_streams(self):
        code = _fully_jagged_kernel.bind(self._fully_jagged_args()).to_triton_code(
            _worklist_config([8, 8], loop_type="emit_pipeline")
        )

        self.assertIn("_compact_build_worklist=_build_worklist", code)
        self.assertIn("pltpu.emit_pipeline(", code)
        self.assertNotIn("_rc_prep_refill", code)
        self.assertIn("_compact_ordered_aligned_arg_indices=[]", code)
        self.assertIn("_compact_ordered_window=0", code)

    def test_emit_pipeline_clamps_deferred_mask_kv_loads(self):
        """Packed streamed KV loads with a proven downstream zero-select mask
        can clamp to the backing tensor instead of padding it host-side.

        A full-block ``pl.ds`` at a data-dependent offset can run off the end of
        the last tile, and the fallback for that is ``_ds_pad_dims`` ->
        ``torch.nn.functional.pad``, i.e. a full copy of every streamed operand
        on every launch.  Letting the index map choose the SIZE removes the copy;
        the existing deferred-mask pass proves that the potentially stale tail
        reaches ``where(mask, value, 0)`` before use.
        """
        code = _fully_jagged_kernel.bind(self._fully_jagged_args()).to_triton_code(
            _worklist_config([8, 8], loop_type="emit_pipeline")
        )

        self.assertIn("pltpu.emit_pipeline(", code)
        self.assertIn("pl.BoundedSlice", code)
        # The streamed inner-loop load clamps its own extent ...
        self.assertIn("jnp.clip(", code)
        # ... so the k/v operands no longer need a padded host-side copy.
        self.assertNotIn("_ds_pad_dims=", code)

    def test_emit_pipeline_masks_packed_bound_beyond_tensor_extent(self):
        q_offsets = _offsets([8])
        kv_offsets = _offsets([17])
        code = _fully_jagged_kernel.bind(
            (
                torch.randn(8, 2, 128),
                torch.randn(7, 2, 128),
                torch.randn(7, 2, 128),
                q_offsets,
                kv_offsets,
            )
        ).to_triton_code(
            _worklist_config([8, 8], loop_type="emit_pipeline", grouping=2)
        )

        # Keep the short-DMA fast path, but retain a physical extent mask in the
        # masked branch and require that bound before entering the clean branch.
        self.assertNotIn("_ds_pad_dims=", code)
        self.assertIn("jnp.clip(7 -", code)
        self.assertIn("jnp.minimum(", code)
        self.assertRegex(code, r"indices_\d+ < 7")
        self.assertRegex(code, r"_region_clean.*<= 7")

    def test_emit_pipeline_scopes_physical_masks_to_each_alias(self):
        q = torch.randn(8, 2, 128)
        backing = torch.randn(15, 2, 128)
        code = _aliased_ordered_load_kernel.bind(
            (q, backing, _offsets([8]), _offsets([17]))
        ).to_triton_code(
            _worklist_config([8, 8], loop_type="emit_pipeline", grouping=1)
        )

        mask_lines = [line for line in code.splitlines() if "= jnp.where" in line]
        short_masks = [line for line in mask_lines if ", short_blk" in line]
        long_masks = [line for line in mask_lines if ", long_blk" in line]
        self.assertTrue(short_masks)
        self.assertTrue(long_masks)
        for line in short_masks:
            self.assertIn("< 7", line)
            self.assertNotIn("< 15", line)
        for line in long_masks:
            self.assertIn("< 15", line)
            self.assertNotIn("< 7", line)

    def test_emit_pipeline_clamp_fails_closed_for_other_accesses(self):
        offsets = _offsets([12, 20, 5, 30])
        length = int(offsets[-1])
        args = (
            torch.randn(length, 4, 128),
            torch.randn(length, 4, 128),
            offsets,
        )
        for kernel in (_nested_ordered_load_kernel, _offset_ordered_load_kernel):
            with self.subTest(kernel=kernel.fn.__name__):
                code = kernel.bind(args).to_triton_code(
                    _worklist_config([8, 8], loop_type="emit_pipeline")
                )
                self.assertIn("_ds_pad_dims=[(2, 0, 8, 7)]", code)
                if kernel is _nested_ordered_load_kernel:
                    self.assertIn("lax.cond", code)
                    self.assertNotIn("_region_clean", code)

    def test_clean_region_splits_off_the_masked_tail(self):
        """A proven candidate automatically emits a guarded body pair whose
        clean branch has the bounds masks of both tiled axes dropped."""
        config = helion.Config(
            block_sizes=[8, 8],
            pallas_loop_type="emit_pipeline",
            pallas_worklist_grouping=2,
        )
        bound = _fully_jagged_kernel.bind(self._fully_jagged_args())
        code = bound.to_triton_code(config)

        self.assertIn("_region_clean", code)
        self.assertIn("pl.when(_region_clean)", code)
        self.assertIn("pl.when(jnp.logical_not(_region_clean))", code)

    def test_clean_region_covers_mask_fill_and_inverted_nesting(self):
        q, k, v, q_offsets, kv_offsets = self._fully_jagged_args()
        cases = (
            (_flash_prep_kernel, (q, k, v, q_offsets, kv_offsets), True),
            (
                _kv_owned_jagged_kernel,
                (q, torch.randn_like(q), torch.randn_like(k), q_offsets, kv_offsets),
                False,
            ),
        )
        for kernel, args, has_negative_infinity_fill in cases:
            with self.subTest(kernel=kernel.fn.__name__):
                code = kernel.bind(args).to_triton_code(
                    _worklist_config([8, 8], loop_type="emit_pipeline", grouping=2)
                )
                self.assertIn("pltpu.emit_pipeline(", code)
                self.assertIn("_region_clean", code)
                self.assertEqual("float('-inf')" in code, has_negative_infinity_fill)

    def test_default_loop_type_streams_with_fori(self):
        code = _fully_jagged_kernel.bind(self._fully_jagged_args()).to_triton_code(
            helion.Config(
                block_sizes=[8, 8],
                pallas_worklist_grouping=1,
            )
        )

        self.assertIn("_compact_build_worklist=_build_worklist", code)
        self.assertIn("jax.lax.fori_loop", code)
        self.assertIn("pltpu.make_async_copy", code)
        self.assertNotIn("pltpu.emit_pipeline(", code)
        self.assertNotIn("_rc_prep_refill", code)
        self.assertIn("_compact_ordered_aligned_arg_indices=[]", code)
        self.assertIn("_compact_ordered_window=0", code)

    def test_no_ordered_axis_skips_inner_pipeline(self):
        qo = _offsets([12, 20, 5, 30])
        lq = int(qo[-1])
        args = (
            torch.randn(lq, 4, 128),
            torch.randn(4, 16, 4, 128),
            torch.randn(4, 16, 4, 128),
            qo,
        )
        code = _dense_kv_kernel.bind(args).to_triton_code(_worklist_config([8]))

        self.assertNotIn("_hbm_arg_indices=", code)
        self.assertNotIn("pltpu.make_async_copy", code)
        # Dense-KV has no ordered axis, so no inner pipeline either.
        self.assertNotIn("pltpu.emit_pipeline", code)

    def test_unroll_uses_resident_q_like_loads(self):
        qo = _offsets([12, 20, 5, 30])
        kvo = _offsets([13, 7, 19, 11])
        lq, lkv = int(qo[-1]), int(kvo[-1])
        args = (
            torch.randn(lq, 4, 128),
            torch.randn(lq, 4, 128),
            torch.randn(lkv, 4, 128),
            qo,
            kvo,
        )
        code = _kv_owned_jagged_kernel.bind(args).to_triton_code(
            _worklist_config([8, 8])
        )

        # Here the ordered axis is the q-like loop; under resident caching it
        # lowers via the fori path while out stays the exact-store window.
        self.assertIn("lax.fori_loop", code)
        self.assertNotIn("pltpu.emit_pipeline(", code)
        self.assertIn("_compact_aligned_arg_indices=", code)


def _eager_dense_kv(q, k, v, qo):
    """Ground-truth jagged-Q dense-KV GDPA in plain torch (per sequence)."""
    out = torch.empty_like(q)
    for s in range(len(qo) - 1):
        a, b = int(qo[s]), int(qo[s + 1])
        kb = k[s].transpose(0, 1)
        vb = v[s].transpose(0, 1)
        qb = q[a:b].transpose(0, 1)
        scores = torch.bmm(qb, kb.transpose(-2, -1))
        out[a:b] = torch.bmm(scores, vb).transpose(0, 1)
    return out


def _eager_fully_jagged(q, k, v, qo, kvo):
    """Ground-truth fully-jagged GDPA in plain torch (empty KV range -> zeros)."""
    out = torch.empty_like(q)
    for s in range(len(qo) - 1):
        a, b = int(qo[s]), int(qo[s + 1])
        ka, kb_ = int(kvo[s]), int(kvo[s + 1])
        qb = q[a:b].transpose(0, 1)
        if kb_ > ka:
            kb = k[ka:kb_].transpose(0, 1)
            vb = v[ka:kb_].transpose(0, 1)
            scores = torch.bmm(qb, kb.transpose(-2, -1))
            acc = torch.bmm(scores, vb)
        else:
            acc = torch.zeros_like(qb)
        out[a:b] = acc.transpose(0, 1)
    return out


def _eager_causal_jagged(q, k, v, offsets):
    out = torch.empty_like(q)
    for s in range(len(offsets) - 1):
        begin, end = int(offsets[s]), int(offsets[s + 1])
        qb = q[begin:end].transpose(0, 1)
        kb = k[begin:end].transpose(0, 1)
        vb = v[begin:end].transpose(0, 1)
        scores = torch.bmm(qb, kb.transpose(-2, -1))
        out[begin:end] = torch.bmm(torch.tril(scores), vb).transpose(0, 1)
    return out


def _eager_sliding_window_jagged(q, k, v, offsets, window=_SLIDING_WINDOW):
    out = torch.empty_like(q)
    for s in range(len(offsets) - 1):
        begin, end = int(offsets[s]), int(offsets[s + 1])
        qb = q[begin:end].transpose(0, 1)
        kb = k[begin:end].transpose(0, 1)
        vb = v[begin:end].transpose(0, 1)
        scores = torch.bmm(qb, kb.transpose(-2, -1))
        idx = torch.arange(end - begin)
        delta = idx[:, None] - idx[None, :]
        keep = (delta >= 0) & (delta <= window)
        kept = torch.where(keep, scores, torch.zeros_like(scores))
        out[begin:end] = torch.bmm(kept, vb).transpose(0, 1)
    return out


def _exact_causal_jagged_inputs(offsets, num_heads, head_dim):
    length = int(offsets[-1])
    q = torch.ones(length, num_heads, head_dim, dtype=torch.float32)
    k = torch.zeros_like(q)
    v = torch.zeros_like(q)
    tokens = torch.arange(length)
    heads = torch.arange(num_heads)
    features = tokens.remainder(head_dim)
    k[tokens[:, None], heads[None, :], features[:, None]] = 1.0
    v[tokens[:, None], heads[None, :], features[:, None]] = (
        (tokens[:, None] + 1) * (heads[None, :] + 1)
    ).to(torch.float32)
    return q.to(DEVICE), k.to(DEVICE), v.to(DEVICE)


@onlyBackends(["pallas"])
class TestUpperBoundPacking(unittest.TestCase):
    """Only packed-offset bounds are accepted; non-packed is rejected.

    The masked full-block store is only correct for monotonic owner offsets, so
    detection accepts only the packed-offsets idiom (begin=T[g], end=T[g+1]).
    """

    def test_packed_consecutive_structural_matcher(self):
        from helion._compiler.pallas.compact_worklist import _packed_consecutive

        cases = [
            ("offsets[seq]", "offsets[seq + 1]", True),
            ("offsets[seq + 2]", "offsets[seq + 3]", True),
            # Same tensor but non-consecutive indices may skip rows.
            ("offsets[seq]", "offsets[seq + 2]", False),
            ("lo[seq]", "hi[seq + 1]", False),
            ("offsets[seq * seq]", "offsets[seq * seq + 1]", False),
        ]
        for begin, end, expected in cases:
            with self.subTest(begin=begin, end=end):
                self.assertIs(
                    _packed_consecutive(_expr(begin), _expr(end), "seq"),
                    expected,
                )

    def test_packed_idiom_accepted(self):
        # offsets[g] / offsets[g+1] (same tensor, consecutive) => packed: accepted.
        qo = _offsets([16, 16, 16, 16])
        bk = _dense_kv_kernel.bind(
            (
                torch.randn(64, 2, 8),
                torch.randn(4, 16, 2, 8),
                torch.randn(4, 16, 2, 8),
                qo,
            )
        )
        with bk.env:
            plan = detect_compact_worklist_plan(bk.host_function)
        self.assertEqual(plan.compact_axis.loop_var, "tile_q")

    def test_distinct_begin_end_rejected(self):
        # lo[g] / hi[g] (distinct tensors) may be non-monotonic -> the spilling
        # store could clobber an earlier owner; rejected for store safety.
        lo = torch.tensor([0, 30, 70], dtype=torch.int32)
        hi = torch.tensor([20, 60, 99], dtype=torch.int32)
        bk = _dual_offset_kernel.bind((torch.randn(120, 2, 8), lo, hi))
        with bk.env, self.assertRaises(exc.InvalidConfig):
            detect_compact_worklist_plan(bk.host_function)


@onlyBackends(["pallas"])
class TestConfigStateIsolation(unittest.TestCase):
    """A worklist plan must not leak into a later config.

    One CompileEnvironment is reused across all configs of a BoundKernel, and
    many lowering paths gate on ``env.compact_worklist_plan is not None``.  If a
    worklist config is codegen'd first, a later fori/emit/unroll config on the
    same kernel must not inherit the stale plan.
    """

    def test_worklist_plan_does_not_leak_to_later_config(self):
        kernel = helion.kernel(
            _dense_kv_kernel.fn, static_shapes=True, backend="pallas"
        )
        qo = _offsets([12, 20, 5, 30])
        lq = int(qo[-1])
        args = (
            torch.randn(lq, 2, 8),
            torch.randn(4, 16, 2, 8),
            torch.randn(4, 16, 2, 8),
            qo,
        )
        bound = kernel.bind(args)
        # Grouping 2 first exercises the temporary doubled-block codegen state.
        grouped = bound.to_triton_code(
            _worklist_config([8], loop_type="fori_loop", grouping=2)
        )
        self.assertIn("@pl.when(q_extent_ref[_wid] <= 8)", grouped)
        self.assertIn("_compact_block=16", grouped)
        # A subsequent grouping-1 config must recover the original block and body.
        worklist = bound.to_triton_code(_worklist_config([8], loop_type="fori_loop"))
        self.assertIn("work_seq_ref", worklist)
        self.assertNotIn("_compact_group_", worklist)
        self.assertIn("_compact_block=8", worklist)
        # Then a fori config on the SAME bound kernel (same env): must be clean.
        fori = bound.to_triton_code(
            helion.Config(block_sizes=[8], pallas_loop_type="fori_loop")
        )
        self.assertNotIn("work_seq_ref", fori)
        self.assertNotIn("_compact_build_worklist", fori)
        self.assertNotIn("_build_worklist", fori)


@onlyBackends(["pallas"])
class TestPrologueScoping(unittest.TestCase):
    """Prologue assigns must stop at the selected loop."""

    def test_collect_stops_before_loop(self):
        from helion._compiler.pallas.compact_worklist import _collect_prologue_assigns

        body = ast.parse(
            "x = a[g]\n"
            "for t in loop:\n"
            "    use(x)\n"
            "x = a[g] + 5\n"  # reassignment AFTER the loop must be ignored
        ).body
        loop = body[1]
        scoped = _collect_prologue_assigns(body, before=loop)
        self.assertEqual(ast.unparse(scoped["x"]), "a[g]")
        # Without the cutoff, the later (wrong) binding would win.
        unscoped = _collect_prologue_assigns(body)
        self.assertEqual(ast.unparse(unscoped["x"]), "a[g] + 5")


@skipUnlessPallas("worklist-flattening numerics need Pallas TPU or interpret mode")
class TestWorklistNumerics(unittest.TestCase):
    """Device/interpret numerics for worklist flattening vs eager ground truth.

    These are the device-side guards the host tests can't give: the masked
    full-block ordered-overwrite store and resident ordered loop must reproduce
    the exact result of a plain per-sequence torch computation. Dense-KV (no
    ordered axis) runs in Pallas interpret on CPU; fully jagged ordered-loop
    cases are TPU-only (see per-test skips).

    NB: the comparison is against an INDEPENDENT eager reference.  The ordered
    inner loop's lowering miscompiles these jagged patterns in interpret mode
    (verified: large abs error vs eager), so interpret is not a sound oracle for
    it. On real TPU, worklist flattening matches eager to bf16-matmul roundoff.
    """

    def test_dense_kv_unaligned_matches_eager(self):
        # Unaligned offsets + partial last tiles => the store-overlap case that
        # ordered-overwrite under "arbitrary" must repair.  block=16, lengths not
        # multiples of 16 and one < block (7).
        B, H, KV, D, block = 4, 2, 16, 16, 16
        qo = _offsets([10, 23, 7, 40])
        lq = int(qo[-1])
        torch.manual_seed(0)
        # bf16 (the kernels' real dtype): matmuls run at the same precision as the
        # eager reference, so a plain assert_close at the usual jagged-attention
        # tolerance holds. fp32 inputs would expose the TPU bf16-matmul gap vs an
        # fp32 reference and need an unreasonably loose tolerance.
        q = torch.randn(lq, H, D, device=DEVICE, dtype=torch.bfloat16)
        k = torch.randn(B, KV, H, D, device=DEVICE, dtype=torch.bfloat16)
        v = torch.randn(B, KV, H, D, device=DEVICE, dtype=torch.bfloat16)
        ref = _eager_dense_kv(q.cpu(), k.cpu(), v.cpu(), qo)
        for grouping in (1, 2):
            with self.subTest(grouping=grouping):
                _, out = code_and_output(
                    _dense_kv_kernel,
                    (q, k, v, qo.to(DEVICE)),
                    **_worklist_config([block], grouping=grouping),
                )
                torch.testing.assert_close(out.cpu(), ref, rtol=2e-2, atol=2e-2)

    def test_causal_dependent_tile_end_matches_eager(self):
        H, D, block = 2, 128, 8
        offsets = _offsets([20])
        q, k, v = _exact_causal_jagged_inputs(offsets, H, D)
        ref = _eager_causal_jagged(q.cpu(), k.cpu(), v.cpu(), offsets)
        for grouping in (1, 2):
            with self.subTest(grouping=grouping):
                _, out = code_and_output(
                    _causal_jagged_kernel,
                    (q, k, v, offsets.to(DEVICE)),
                    **_worklist_config(
                        [block, block], loop_type="unroll", grouping=grouping
                    ),
                )
                torch.testing.assert_close(out.cpu(), ref, rtol=0, atol=0)

    def test_sliding_window_matches_eager(self):
        H, D, block = 2, 128, 8
        # Longer than the window, so tiles exist that the lookback excludes
        # entirely -- the case a plain causal clamp would still visit.  Two
        # sequences so the second rebases off a nonzero resident-window start.
        offsets = _offsets([40, 24])
        q, k, v = _exact_causal_jagged_inputs(offsets, H, D)
        ref = _eager_sliding_window_jagged(q.cpu(), k.cpu(), v.cpu(), offsets)
        for grouping in (1, 2):
            with self.subTest(grouping=grouping):
                _, out = code_and_output(
                    _sliding_window_jagged_kernel,
                    (q, k, v, offsets.to(DEVICE)),
                    **_worklist_config(
                        [block, block], loop_type="unroll", grouping=grouping
                    ),
                )
                torch.testing.assert_close(out.cpu(), ref, rtol=0, atol=0)

    @skipIfPallasInterpret(
        "dynamic worklist streaming is validated on real TPU, not Pallas interpret"
    )
    def test_sliding_window_streaming_matches_eager(self):
        H, D, block = 2, 128, 8
        offsets = _offsets([40, 13])
        q, k, v = _exact_causal_jagged_inputs(offsets, H, D)
        ref = _eager_sliding_window_jagged(q.cpu(), k.cpu(), v.cpu(), offsets)
        for grouping in (1, 2):
            for loop_type in ("fori_loop", "emit_pipeline"):
                with self.subTest(grouping=grouping, loop_type=loop_type):
                    _, out = code_and_output(
                        _sliding_window_jagged_kernel,
                        (q, k, v, offsets.to(DEVICE)),
                        **_worklist_config(
                            [block, block], loop_type=loop_type, grouping=grouping
                        ),
                    )
                    torch.testing.assert_close(out.cpu(), ref, rtol=0, atol=0)

    @skipIfPallasInterpret(
        "dynamic worklist streaming is validated on real TPU, not Pallas interpret"
    )
    def test_causal_dependent_tile_end_streaming_matches_eager(self):
        H, D, block = 2, 128, 8
        offsets = _offsets([20, 13])
        q, k, v = _exact_causal_jagged_inputs(offsets, H, D)
        ref = _eager_causal_jagged(q.cpu(), k.cpu(), v.cpu(), offsets)
        for grouping in (1, 2):
            for loop_type in ("fori_loop", "emit_pipeline"):
                with self.subTest(grouping=grouping, loop_type=loop_type):
                    _, out = code_and_output(
                        _causal_jagged_kernel,
                        (q, k, v, offsets.to(DEVICE)),
                        **_worklist_config(
                            [block, block],
                            loop_type=loop_type,
                            grouping=grouping,
                        ),
                    )
                    torch.testing.assert_close(out.cpu(), ref, rtol=0, atol=0)

    def test_dense_kv_empty_batch_zero_grid(self):
        # total_q == 0 => num_work == 0 => dynamic grid=(0,).  End-to-end guard
        # that the empty-batch launch returns an empty output (Mosaic tolerates
        # the zero grid; no static skip needed).
        B, H, KV, D, block = 4, 2, 16, 16, 16
        qo = _offsets([0, 0, 0, 0])
        q = torch.zeros(0, H, D, device=DEVICE, dtype=torch.float32)
        k = torch.randn(B, KV, H, D, device=DEVICE, dtype=torch.float32)
        v = torch.randn(B, KV, H, D, device=DEVICE, dtype=torch.float32)
        _, out = code_and_output(
            _dense_kv_kernel,
            (q, k, v, qo.to(DEVICE)),
            **_worklist_config([block]),
        )
        self.assertEqual(tuple(out.shape), (0, H, D))

    def test_static_shapes_output_shape_not_frozen_across_lengths(self):
        # Two inputs with the same worklist size and owner count but different
        # total token counts generate byte-identical source (the token dim enters
        # only via runtime offsets and a data-dependent loop): lengths [10,6]
        # (lq=16) and [3,2] (lq=5) both give 2 owners / 2 tiles.  Under
        # static_shapes=True those two BoundKernels must compile to distinct
        # modules; otherwise PyCodeCache (which keys by source text) returns one
        # shared module whose cached output-meta placeholder freezes the output
        # extent to the first call, so the later, smaller q returns the earlier,
        # larger output shape.
        B, H, KV, D, block = 2, 2, 16, 16, 16
        k = torch.randn(B, KV, H, D, device=DEVICE, dtype=torch.bfloat16)
        v = torch.randn(B, KV, H, D, device=DEVICE, dtype=torch.bfloat16)
        qo_big = _offsets([10, 6])  # lq = 16
        qo_small = _offsets([3, 2])  # lq = 5
        lq_big, lq_small = int(qo_big[-1]), int(qo_small[-1])
        torch.manual_seed(0)
        q_big = torch.randn(lq_big, H, D, device=DEVICE, dtype=torch.bfloat16)
        q_small = torch.randn(lq_small, H, D, device=DEVICE, dtype=torch.bfloat16)
        cfg = _worklist_config([block])
        # Compile the larger length first, then the smaller one on the SAME kernel.
        code_big, out_big = code_and_output(
            _dense_kv_kernel, (q_big, k, v, qo_big.to(DEVICE)), **cfg
        )
        code_small, out_small = code_and_output(
            _dense_kv_kernel, (q_small, k, v, qo_small.to(DEVICE)), **cfg
        )
        # Precondition of this test: both lengths emit byte-identical source, so
        # pre-fix they collide to one PyCodeCache module.  If a future change bakes
        # the token dim into the source this assertion fails loudly, flagging that
        # the test no longer exercises the shared-module path (rather than passing
        # silently on two independently-correct shapes).
        self.assertEqual(code_big, code_small)
        self.assertEqual(tuple(out_big.shape), (lq_big, H, D))
        # Without a shape-distinct module this was (lq_big, H, D), the frozen
        # first-call extent.
        self.assertEqual(tuple(out_small.shape), (lq_small, H, D))

    @skipIfPallasInterpret(
        "the flattened ordered KV paths are validated on real TPU, not "
        "Pallas interpret mode"
    )
    def test_fully_jagged_with_empty_kv_matches_eager(self):
        # Ordered inner KV loop + an empty KV range (seq 2: kv_len==0) to exercise
        # the empty-range identity and per-work-item scratch privacy.
        H, D, block = 2, 16, 16
        qo = _offsets([10, 23, 7, 40])
        kvo = _offsets([16, 5, 0, 33])
        lq, lkv = int(qo[-1]), int(kvo[-1])
        torch.manual_seed(0)
        q = torch.randn(lq, H, D, device=DEVICE, dtype=torch.bfloat16)
        k = torch.randn(lkv, H, D, device=DEVICE, dtype=torch.bfloat16)
        v = torch.randn(lkv, H, D, device=DEVICE, dtype=torch.bfloat16)
        ref = _eager_fully_jagged(q.cpu(), k.cpu(), v.cpu(), qo, kvo)
        configs = (
            ("unroll", 1),
            ("fori_loop", 1),
            ("unroll", 2),
            ("emit_pipeline", 2),
            ("fori_loop", 2),
        )
        for loop_type, grouping in configs:
            with self.subTest(loop_type=loop_type, grouping=grouping):
                _, out = code_and_output(
                    _fully_jagged_kernel,
                    (q, k, v, qo.to(DEVICE), kvo.to(DEVICE)),
                    **_worklist_config(
                        [block, block], loop_type=loop_type, grouping=grouping
                    ),
                )
                torch.testing.assert_close(out.cpu(), ref, rtol=2e-2, atol=2e-2)

    @skipIfPallasInterpret(
        "dynamic worklist streaming is validated on real TPU, not Pallas interpret"
    )
    def test_unpacked_ordered_exact_size_uses_zero_oob_rows(self):
        H, D, block = 2, 128, 8
        q_offsets = _offsets([9, 7])
        kv_offsets = _offsets([9, 7])
        length = int(q_offsets[-1])
        torch.manual_seed(0)
        q = torch.randn(length, H, D, device=DEVICE, dtype=torch.bfloat16)
        k = torch.randn(length, H, D, device=DEVICE, dtype=torch.bfloat16)
        v = torch.randn(length, H, D, device=DEVICE, dtype=torch.bfloat16)

        padded_k = torch.nn.functional.pad(k.cpu(), (0, 0, 0, 0, 0, 1))
        padded_v = torch.nn.functional.pad(v.cpu(), (0, 0, 0, 0, 0, 1))
        ref = torch.empty_like(q.cpu())
        for seq_idx in range(len(q_offsets) - 1):
            q_start, q_end = int(q_offsets[seq_idx]), int(q_offsets[seq_idx + 1])
            kv_start = int(kv_offsets[seq_idx])
            kv_end = int(kv_offsets[seq_idx + 1]) + 1
            q_blk = q.cpu()[q_start:q_end].transpose(0, 1)
            k_blk = padded_k[kv_start:kv_end].transpose(0, 1)
            v_blk = padded_v[kv_start:kv_end].transpose(0, 1)
            scores = torch.bmm(q_blk, k_blk.transpose(-2, -1))
            ref[q_start:q_end] = torch.bmm(scores, v_blk).transpose(0, 1)

        _, out = code_and_output(
            _unpacked_ordered_kernel,
            (q, k, v, q_offsets.to(DEVICE), kv_offsets.to(DEVICE)),
            **_worklist_config([block, block], loop_type="emit_pipeline", grouping=1),
        )
        torch.testing.assert_close(out.cpu(), ref, rtol=2e-2, atol=2e-2)

    @skipIfPallasInterpret(
        "dynamic worklist streaming is validated on real TPU, not Pallas interpret"
    )
    def test_packed_ordered_oversized_bound_uses_zero_oob_rows(self):
        H, D, block = 2, 128, 8
        q_offsets = _offsets([8])
        kv_offsets = _offsets([17])
        torch.manual_seed(2)
        q = torch.randn(8, H, D, device=DEVICE, dtype=torch.bfloat16)
        k = torch.randn(7, H, D, device=DEVICE, dtype=torch.bfloat16)
        v = torch.randn(7, H, D, device=DEVICE, dtype=torch.bfloat16)

        padded_k = torch.nn.functional.pad(k.cpu(), (0, 0, 0, 0, 0, 10))
        padded_v = torch.nn.functional.pad(v.cpu(), (0, 0, 0, 0, 0, 10))
        q_blk = q.cpu().transpose(0, 1)
        k_blk = padded_k.transpose(0, 1)
        v_blk = padded_v.transpose(0, 1)
        scores = torch.bmm(q_blk, k_blk.transpose(-2, -1))
        ref = torch.bmm(scores.to(v_blk.dtype), v_blk).transpose(0, 1)

        code, out = code_and_output(
            _fully_jagged_kernel,
            (q, k, v, q_offsets.to(DEVICE), kv_offsets.to(DEVICE)),
            **_worklist_config([block, block], loop_type="emit_pipeline", grouping=2),
        )
        self.assertRegex(code, r"indices_\d+ < 7")
        torch.testing.assert_close(out.cpu(), ref, rtol=2e-2, atol=2e-2)

    @skipIfPallasInterpret(
        "dynamic worklist streaming is validated on real TPU, not Pallas interpret"
    )
    def test_differing_size_read_aliases_keep_own_physical_bounds(self):
        H, D, block = 2, 128, 8
        q = torch.ones(8, H, D, device=DEVICE, dtype=torch.bfloat16)
        backing_cpu = torch.zeros(15, H, D, dtype=torch.bfloat16)
        # This row belongs only to the longer view. If its physical mask is
        # contaminated by the shorter alias's extent, the output becomes zero.
        backing_cpu[7] = 1
        backing = backing_cpu.to(DEVICE)

        _, out = code_and_output(
            _aliased_ordered_load_kernel,
            (q, backing, _offsets([8]).to(DEVICE), _offsets([17]).to(DEVICE)),
            **_worklist_config([block, block], loop_type="emit_pipeline", grouping=1),
        )
        torch.testing.assert_close(out.cpu(), torch.full_like(q.cpu(), D))

    @skipIfPallasInterpret(
        "dynamic worklist streaming is validated on real TPU, not Pallas interpret"
    )
    def test_clean_region_flash_and_inverted_nesting_match_eager(self):
        H, D, block = 2, 128, 8
        q_offsets = _offsets([16, 7])
        kv_offsets = _offsets([16, 9])
        lq, lkv = int(q_offsets[-1]), int(kv_offsets[-1])
        torch.manual_seed(1)
        q = torch.randn(lq, H, D, device=DEVICE, dtype=torch.bfloat16)
        k = torch.randn(lkv, H, D, device=DEVICE, dtype=torch.bfloat16)
        v = torch.randn(lkv, H, D, device=DEVICE, dtype=torch.bfloat16)
        grad = torch.randn_like(q)
        template = torch.randn_like(k)
        config = _worklist_config([block, block], loop_type="emit_pipeline", grouping=2)

        q_cpu, k_cpu, v_cpu = q.cpu(), k.cpu(), v.cpu()
        flash_ref = torch.empty_like(q_cpu)
        inverted_ref = torch.empty_like(k_cpu)
        for seq_idx in range(len(q_offsets) - 1):
            q_start, q_end = int(q_offsets[seq_idx]), int(q_offsets[seq_idx + 1])
            kv_start = int(kv_offsets[seq_idx])
            kv_end = int(kv_offsets[seq_idx + 1])
            q_blk = q_cpu[q_start:q_end].transpose(0, 1)
            k_blk = k_cpu[kv_start:kv_end].transpose(0, 1)
            v_blk = v_cpu[kv_start:kv_end].transpose(0, 1)
            scores = torch.bmm(q_blk, k_blk.transpose(-2, -1)).float()
            probabilities = torch.softmax(scores, dim=-1).to(v_cpu.dtype)
            flash_ref[q_start:q_end] = torch.bmm(probabilities, v_blk).transpose(0, 1)

            contribution = (
                q_cpu[q_start:q_end].transpose(0, 1)
                + grad.cpu()[q_start:q_end].transpose(0, 1)
            ).sum(dim=1, keepdim=True)
            inverted_ref[kv_start:kv_end] = (
                template.cpu()[kv_start:kv_end].transpose(0, 1).float()
                + contribution.float()
            ).transpose(0, 1)

        flash_code, flash_out = code_and_output(
            _flash_prep_kernel,
            (q, k, v, q_offsets.to(DEVICE), kv_offsets.to(DEVICE)),
            **config,
        )
        inverted_code, inverted_out = code_and_output(
            _kv_owned_jagged_kernel,
            (
                q,
                grad,
                template,
                q_offsets.to(DEVICE),
                kv_offsets.to(DEVICE),
            ),
            **config,
        )
        self.assertIn("_region_clean", flash_code)
        self.assertIn("_region_clean", inverted_code)
        torch.testing.assert_close(flash_out.cpu(), flash_ref, rtol=3e-2, atol=3e-2)
        torch.testing.assert_close(
            inverted_out.cpu(), inverted_ref, rtol=2e-2, atol=2e-2
        )

    @skipIfPallasInterpret(
        "the zero-row resident DMA path is validated on real TPU, not "
        "Pallas interpret mode"
    )
    def test_fully_jagged_all_empty_kv_matches_zero(self):
        """Positive Q with globally empty K/V exercises the dummy resident row."""
        H, D, block = 2, 16, 16
        qo = _offsets([10, 23, 7, 40])
        kvo = _offsets([0, 0, 0, 0])
        lq = int(qo[-1])
        torch.manual_seed(0)
        q = torch.randn(lq, H, D, device=DEVICE, dtype=torch.bfloat16)
        k = torch.empty(0, H, D, device=DEVICE, dtype=torch.bfloat16)
        v = torch.empty(0, H, D, device=DEVICE, dtype=torch.bfloat16)

        _, out = code_and_output(
            _fully_jagged_kernel,
            (q, k, v, qo.to(DEVICE), kvo.to(DEVICE)),
            **_worklist_config([block, block], loop_type="unroll"),
        )

        torch.testing.assert_close(out, torch.zeros_like(q), rtol=0, atol=0)

    @skipIfPallasInterpret(
        "the resident-cache ordered KV path is validated on real TPU, not "
        "Pallas interpret mode"
    )
    def test_grouped_fast_math_mask_elision_matches_eager(self):
        H, D, block = 2, 16, 16
        qo = _offsets([10, 23, 7, 40])
        kvo = _offsets([16, 5, 0, 33])
        lq, lkv = int(qo[-1]), int(kvo[-1])
        torch.manual_seed(0)
        q = torch.randn(lq, H, D, device=DEVICE, dtype=torch.bfloat16)
        k = torch.randn(lkv, H, D, device=DEVICE, dtype=torch.bfloat16)
        v = torch.randn(lkv, H, D, device=DEVICE, dtype=torch.bfloat16)
        ref = _eager_fully_jagged(q.cpu(), k.cpu(), v.cpu(), qo, kvo)
        kernel = helion.kernel(
            _fully_jagged_kernel.fn,
            backend="pallas",
            static_shapes=True,
            fast_math=True,
        )

        code, out = code_and_output(
            kernel,
            (q, k, v, qo.to(DEVICE), kvo.to(DEVICE)),
            **_worklist_config([block, block], loop_type="unroll", grouping=2),
        )
        self.assertEqual(code.count("lax.dot_general(scores"), 2)
        torch.testing.assert_close(out.cpu(), ref, rtol=2e-2, atol=2e-2)

    @skipIfPallasInterpret(
        "the resident-cache ordered KV path is validated on real TPU, not "
        "Pallas interpret mode"
    )
    def test_fully_jagged_long_kv_matches_eager(self):
        # Long, jagged KV (several kvblock trips, non-divisible final tiles per
        # sequence): the end-to-end numeric check for a jagged ordered reduction,
        # which lowers to the range-keyed transpose cache and accumulates carried
        # state across many ordered iterations. Compared to an independent eager
        # reference by relative L2 (below). Whether the cache lowering is actually
        # emitted is a separate concern, checked by TestResidentPrepHoistCodegen.
        #
        # Compared by RELATIVE L2 (not element-wise assert_close): the long
        # accumulation makes the output large-magnitude, so individual bf16
        # elements drift O(1) in absolute terms and near-zero outputs blow up the
        # pointwise rtol, while the normalized error stays at the bf16-matmul
        # floor (~0.003).  A structural bug would be O(1) relative, not ~1e-3.
        H, D, qblock, kvblock = 4, 128, 128, 64
        qo = _offsets([130, 257, 64, 400])
        kvo = _offsets([300, 191, 512, 33])  # 5/3/8/1 kvblock trips
        lq, lkv = int(qo[-1]), int(kvo[-1])
        torch.manual_seed(0)
        q = torch.randn(lq, H, D, device=DEVICE, dtype=torch.bfloat16)
        k = torch.randn(lkv, H, D, device=DEVICE, dtype=torch.bfloat16)
        v = torch.randn(lkv, H, D, device=DEVICE, dtype=torch.bfloat16)
        _, out = code_and_output(
            _fully_jagged_kernel,
            (q, k, v, qo.to(DEVICE), kvo.to(DEVICE)),
            **_worklist_config([qblock, kvblock]),
        )
        ref = _eager_fully_jagged(q.cpu(), k.cpu(), v.cpu(), qo, kvo).float()
        rel_l2 = ((out.cpu().float() - ref).norm() / ref.norm()).item()
        self.assertLess(rel_l2, 1e-2, f"relative L2 {rel_l2} exceeds 1e-2")


@unittest.skipUnless(HAS_JAX, "jax not available")
@skipUnlessPallas("jax_fn export needs Pallas TPU or interpret mode")
class TestWorklistJaxExport(unittest.TestCase):
    """Worklist flattening embeds in outer ``jax.jit`` via ``Kernel.jax_fn``.

    Guards the pure-JAX export path: ``jax.jit(kernel.jax_fn)`` must match the
    eager result.
    """

    def test_jax_fn_under_x64_jit_matches_eager(self) -> None:
        """A compact worklist kernel runs under an outer x64 JIT."""
        B, H, KV, D, block = 8, 2, 16, 16, 16
        qo = _offsets([10, 23, 7, 40, 0, 16, 33, 5])
        lq = int(qo[-1])
        q = jax.random.normal(jax.random.PRNGKey(0), (lq, H, D), jnp.bfloat16)
        k = jax.random.normal(jax.random.PRNGKey(1), (B, KV, H, D), jnp.bfloat16)
        v = jax.random.normal(jax.random.PRNGKey(2), (B, KV, H, D), jnp.bfloat16)
        qod = jnp.asarray(qo.numpy())
        kernel = helion.kernel(
            _dense_kv_kernel.fn,
            config=_worklist_config([block], grouping=2),
            static_shapes=True,
            backend="pallas",
        )
        # Regression: an outer x64 JIT around a compact worklist kernel whose
        # nested pl.kernel has a dynamic grid bound.
        with jax.enable_x64(True):
            out = jax.block_until_ready(jax.jit(kernel.jax_fn)(q, k, v, qod))
            self.assertTrue(jax.config.jax_enable_x64)
        # jnp reference (dense-KV GDPA) at the kernel's bf16 precision -- stays in
        # JAX, no torch round-trip.
        bounds = qo.tolist()
        per_seq = []
        for s in range(B):
            a0, b0 = bounds[s], bounds[s + 1]
            qb = jnp.swapaxes(q[a0:b0], 0, 1)  # [H, m, D]
            kb = jnp.swapaxes(k[s], 0, 1)  # [H, KV, D]
            vb = jnp.swapaxes(v[s], 0, 1)
            scores = jnp.matmul(qb, jnp.swapaxes(kb, -2, -1))
            per_seq.append(jnp.swapaxes(jnp.matmul(scores.astype(v.dtype), vb), 0, 1))
        ref = jnp.concatenate(per_seq, axis=0)
        np.testing.assert_allclose(
            np.asarray(out).astype(np.float32),
            np.asarray(ref).astype(np.float32),
            rtol=2e-2,
            atol=2e-2,
        )


@unittest.skipUnless(HAS_JAX, "jax not available")
class TestResidentCacheWindowGuard(unittest.TestCase):
    """The runtime backstop that raises (rather than silently over-reading the
    resident-cache window) when a per-source reduction length exceeds the
    compile-time window size ``C``."""

    def _setup(self):
        from jax.experimental.pallas import tpu as pltpu

        from helion.runtime.pallas.launcher import (
            _compact_raise_if_range_exceeds_window,
        )
        from helion.runtime.pallas.launcher import _get_vmem_limit_bytes
        from helion.runtime.pallas.launcher import compact_ordered_physical_window

        # Two ordered operands (K/V) large enough that C is VMEM-bound, not
        # clamped to the leading dim (so a source CAN exceed C).
        total = 4 * 8192
        k = torch.zeros(total, 4, 128, dtype=torch.bfloat16)
        operands = [((total, 4, 128), 2), ((total, 4, 128), 2)]
        c = compact_ordered_physical_window(
            operands,
            _get_vmem_limit_bytes(pltpu, False),
            128,
            prep_operands=operands,
        )
        self.assertLess(c, total)  # VMEM-bound, so overflow is representable
        return _compact_raise_if_range_exceeds_window, k, c

    def test_fits_does_not_raise(self):
        guard, k, c = self._setup()
        # Every source is exactly C tokens (<= C): must not raise.
        offsets = torch.tensor([0, c, 2 * c, 3 * c, 4 * c], dtype=torch.int32)
        guard((offsets, k, k), [1, 2], 0, 0, c)

    def test_source_exceeding_c_raises(self):
        guard, k, c = self._setup()
        # First source is C+1 tokens (> C): must raise.
        offsets = torch.tensor([0, c + 1, 2 * c + 1], dtype=torch.int32)
        with self.assertRaisesRegex(RuntimeError, "exceeds the resident window"):
            guard((offsets, k, k), [1, 2], 0, 0, c)

    def test_inactive_window_is_inert(self):
        guard, k, c = self._setup()
        offsets = torch.tensor([0, c + 1, 2 * c + 1], dtype=torch.int32)
        # No resident window (resident caching inactive: empty ordered-operand set) =>
        # nothing to guard, whatever the offset index.
        guard((offsets, k, k), [], 0, 0, c)
        guard((offsets, k, k), [], -1, -1, 0)

    def test_active_zero_window_raises(self):
        guard, k, _c = self._setup()
        offsets = torch.tensor([0, 1], dtype=torch.int32)
        with self.assertRaisesRegex(RuntimeError, "compiled ordered window is invalid"):
            guard((offsets, k, k), [1, 2], 0, 0, 0)

    def test_active_window_uncheckable_bound_raises(self):
        guard, k, c = self._setup()
        offsets = torch.tensor([0, c + 1, 2 * c + 1], dtype=torch.int32)
        # Window active ([1, 2]) but the ordered bound or active-owner mask
        # is not checkable (index -1): must RAISE rather than silently proceed.
        with self.assertRaisesRegex(RuntimeError, "not a.*checkable"):
            guard((offsets, k, k), [1, 2], -1, 0, c)
        with self.assertRaisesRegex(RuntimeError, "not a.*checkable"):
            guard((offsets, k, k), [1, 2], 0, -1, c)

    def test_empty_offsets_no_crash(self):
        guard, k, c = self._setup()
        # 0 sources (single/empty offset array) must not crash on .max() of an
        # empty diff; the guard treats it as nothing to check.
        offsets = torch.tensor([0], dtype=torch.int32)
        guard((offsets, k, k), [1, 2], 0, 0, c)

    def test_zero_work_source_is_not_guarded(self):
        guard, k, c = self._setup()
        # Source 0 has a KV range larger than the window, but q_len==0, so it
        # produces no worklist item and never refills the resident cache.
        q_offsets = torch.tensor([0, 0, 1], dtype=torch.int32)
        kv_offsets = torch.tensor([0, c + 1, c + 1], dtype=torch.int32)
        guard((q_offsets, kv_offsets, k, k), [2, 3], 1, 0, c)

    def test_active_work_source_is_guarded(self):
        guard, k, c = self._setup()
        q_offsets = torch.tensor([0, 1, 1], dtype=torch.int32)
        kv_offsets = torch.tensor([0, c + 1, c + 1], dtype=torch.int32)
        with self.assertRaisesRegex(RuntimeError, "exceeds the resident window"):
            guard((q_offsets, kv_offsets, k, k), [2, 3], 1, 0, c)


class TestOrderedWindowBudget(unittest.TestCase):
    """Resident-cache VMEM budget capacity and derived physical window sizing."""

    def _budget(self, operands, vmem=64 * 1024 * 1024, *, prep_operands):
        from helion.runtime.pallas.launcher import compact_ordered_budget_capacity

        return compact_ordered_budget_capacity(
            operands, vmem, prep_operands=prep_operands
        )

    def _physical(self, operands, block, vmem=64 * 1024 * 1024, *, prep_operands):
        from helion.runtime.pallas.launcher import compact_ordered_physical_window

        return compact_ordered_physical_window(
            operands, vmem, block, prep_operands=prep_operands
        )

    def test_vmem_bound_budgets_window_plus_cache(self):
        # C = 0.5 * VMEM / (per_token_bytes * 3). The factor 3 reserves room for the
        # resident window (double-buffered by Pallas: 2x) plus the transpose cache
        # (1x). Two bf16 [T, 4, 128] operands => per_token_bytes = 2*(4*128*2) = 2048.
        vmem = 64 * 1024 * 1024
        operands = [((1_000_000, 4, 128), 2)] * 2
        self.assertEqual(
            self._budget(operands, vmem, prep_operands=operands),
            int(vmem * 0.5) // (2048 * 3),
        )

    def test_no_prep_budget_uses_resident_window_only(self):
        # With no prep-cache copy, the same resident operands only reserve the 2x
        # double-buffered window footprint rather than the old 3x
        # window-plus-transpose-cache footprint.
        vmem = 64 * 1024 * 1024
        operands = [((1_000_000, 4, 128), 2)] * 2
        self.assertEqual(
            self._budget(operands, vmem, prep_operands=[]),
            int(vmem * 0.5) // (2048 * 2),
        )

    def test_short_operand_gets_one_block_physical_window(self):
        # The budget capacity is not clamped to the leading dim.  The physical
        # allocation is capped by the operand extent rounded UP to the ordered
        # block, so total_kv < block still gets a legal padded one-block window.
        operands = [((100, 4, 128), 2)]
        self.assertGreater(self._budget(operands, prep_operands=operands), 100)
        self.assertEqual(self._physical(operands, 128, prep_operands=operands), 128)

    def test_budget_too_small_returns_zero_physical_window(self):
        # A resident config is invalid when VMEM cannot hold one ordered block.
        operands = [((1_000_000, 4, 128), 4)]
        self.assertLess(self._budget(operands, vmem=1024, prep_operands=operands), 128)
        self.assertEqual(
            self._physical(operands, 128, vmem=1024, prep_operands=operands),
            0,
        )

    def test_dtype_scales_window(self):
        # C scales with the dtype: fp32 (4 bytes) has twice the per-token footprint
        # of bf16 (2 bytes), so it fits half as many tokens.
        vmem = 64 * 1024 * 1024
        bf16_operands = [((1_000_000, 4, 128), 2)]
        fp32_operands = [((1_000_000, 4, 128), 4)]
        bf16 = self._budget(bf16_operands, vmem, prep_operands=bf16_operands)
        fp32 = self._budget(fp32_operands, vmem, prep_operands=fp32_operands)
        self.assertEqual(bf16, 2 * fp32)

    def test_empty_operands_is_zero(self):
        self.assertEqual(self._budget([], prep_operands=[]), 0)


# The two classes below run under every backend and bind Pallas kernels on the
# CPU.  Reference mode (``HELION_INTERPRET=1``) binds a kernel without
# compiling it: there is no generated code and no device IR to read.
_READS_GENERATED_CODE = "asks a kernel bound on the CPU for its Pallas code"
_READS_DEVICE_IR = "walks the device IR of a kernel bound on the CPU"


@skipIfRefEager(_READS_GENERATED_CODE)
@unittest.skipUnless(HAS_JAX, "jax not available")
class TestResidentPrepHoistCodegen(unittest.TestCase):
    """Codegen checks for optional resident-prep cache lowering."""

    def test_jagged_gdpa_emits_resident_prep_cache(self):
        code = _fully_jagged_kernel.bind(self._resident_args()).to_triton_code(
            _worklist_config([8, 8])
        )
        self.assertIn("_rc_prep_refill", code)
        self.assertIn("jnp.maximum(_wid - 1, 0)", code)
        self.assertIn("_rc_full_ordered_tiles", code)
        self.assertIn(
            "_rc_full_ordered_tiles < (kv_len_ref[_wid] + _BLOCK_SIZE_2 - 1) "
            "// _BLOCK_SIZE_2",
            code,
        )
        self.assertNotIn("_rc_full_nkv", code)
        self.assertIn("kv_len_ref[_wid]", code)
        refill_guard = next(
            line
            for line in code.splitlines()
            if "kv_begin_ref[_wid]" in line and "jnp.maximum(_wid - 1, 0)" in line
        )
        self.assertIn("kv_len_ref[_wid]", refill_guard)
        self.assertNotIn("work_seq_ref", refill_guard)
        self.assertIn("broadcasted_iota", code)
        self.assertIn(
            "jax.lax.broadcasted_iota(jnp.int32, (1, _BLOCK_SIZE_2, 1), 1)",
            code,
        )
        self.assertIn("jnp.where", code)
        # The refill fills the padded tail with the prep's declared tail_fill_value
        # (0 for the transpose prep) via full_like, so the value is an explicit contract.
        self.assertIn("jnp.full_like", code)
        self.assertIn("_prep", code)
        self.assertNotIn("_hm", code)
        self.assertRegex(code, r"=\s*\w+_prep\[[^\n]+pl\.ds")

    def _resident_args(self):
        qo = _offsets([12, 20, 5, 30])
        kvo = _offsets([13, 7, 19, 11])
        lq, lkv = int(qo[-1]), int(kvo[-1])
        return (
            torch.randn(lq, 4, 128),
            torch.randn(lkv, 4, 128),
            torch.randn(lkv, 4, 128),
            qo,
            kvo,
        )

    def _fast_math_resident_code(self, grouping: int) -> str:
        kernel = helion.kernel(
            _fully_jagged_kernel.fn,
            backend="pallas",
            static_shapes=True,
            fast_math=True,
        )
        return kernel.bind(self._resident_args()).to_triton_code(
            _worklist_config([8, 8], grouping=grouping)
        )

    def test_resident_prep_zero_fill_load_mask_elided_from_reduction(self):
        # The prep-hoisted resident K load reads a zero-filled cache (the refill writes
        # tail_fill_value=0 once), so its per-tile fill-0 mask is redundant and dropped.
        # Prove it by backtracking the q@kᵀ dot's K operand: dot -> permute (transpose)
        # -> a _prep[...] cache read, with NO jnp.where anywhere on that chain.
        import re

        code = _fully_jagged_kernel.bind(self._resident_args()).to_triton_code(
            _worklist_config([8, 8])
        )
        body = code[code.index("def _dynamic_unroll_body") :]
        dot = re.search(r"dot_general\(\w+, (permute_\d+),", body)
        self.assertIsNotNone(dot, "q@kᵀ dot should read a permute operand")
        pvar = dot.group(1)
        pdef = re.search(rf"\b{pvar} = jnp\.transpose\((\w+),", body)
        self.assertIsNotNone(pdef, f"{pvar} should be a jnp.transpose")
        src = pdef.group(1)
        # the transposed operand is defined directly from the prep cache read, not a
        # jnp.where -- i.e. the fill-0 mask is gone from the K path.
        self.assertRegex(body, rf"\b{src} = \w+_prep\[")
        self.assertNotRegex(body, rf"\b{src} = jnp\.where")

    def test_fast_math_elides_zero_score_masks_for_both_groupings(self):
        for grouping in (1, 2):
            with self.subTest(grouping=grouping):
                code = self._fast_math_resident_code(grouping)
                score_masks = [
                    line
                    for line in code.splitlines()
                    if "jnp.where" in line and ", scores" in line
                ]
                self.assertEqual(score_masks, [])
                self.assertEqual(code.count("lax.dot_general(scores"), grouping)

    def test_strict_math_keeps_zero_score_mask(self):
        code = _fully_jagged_kernel.bind(self._resident_args()).to_triton_code(
            _worklist_config([8, 8])
        )
        score_masks = [
            line
            for line in code.splitlines()
            if "jnp.where" in line and ", scores" in line
        ]
        self.assertEqual(len(score_masks), 1)
        self.assertNotIn("lax.dot_general(scores", code)

    def test_flash_resident_prep_keeps_softmax_neg_inf_mask(self):
        # Flash's fill-0 K/V load masks elide (prep cache zeroed), but the amax
        # reduction's softmax mask fills -inf (!= the cache's 0 tail) and is downstream
        # of the dot, so it is preserved.  Assert the score mask specifically: a
        # jnp.where whose fill is a -inf full (not merely the m_i init's -inf full).
        kernel = helion.kernel(
            _flash_prep_kernel.fn,
            backend="pallas",
            static_shapes=True,
            fast_math=True,
        )
        code = kernel.bind(self._resident_args()).to_triton_code(
            _worklist_config([8, 8])
        )
        self.assertIn("_rc_prep_refill", code)  # prep cache installed
        self.assertRegex(code, r"jnp\.where\([^\n]*jnp\.full\(\[\], float\('-inf'\)")

    def test_prep_fallback_leaves_load_masks_intact(self):
        # If prep lowerings are not installed (a fallback), elision must not fire: no
        # cache is zero-filled, so the per-tile masks are still required.  Patch the
        # prep-lowering install to return [] (the shape of every fallback branch) and
        # confirm no prep cache is read and the reduction keeps its jnp.where masks.
        # The first Pallas render of a process reloads the codegen modules, which
        # would put the patched function back: complete that reload before the patch,
        # and check that the render asked the patch.
        repair_backend_codegen("pallas")
        with patch(
            "helion._compiler.pallas.tracing_ops._prepare_resident_prep_lowerings",
            return_value=[],
        ) as prepare:
            code = _fully_jagged_kernel.bind(self._resident_args()).to_triton_code(
                _worklist_config([8, 8])
            )
        self.assertGreater(prepare.call_count, 0)
        self.assertNotIn("_prep[", code)  # no prep cache installed -> none read
        self.assertIn("jnp.where", code)  # per-tile masks preserved

    def test_four_dim_resident_prep_tail_mask_tracks_ordered_axis(self):
        qo = _offsets([12, 20, 5, 30])
        lq = int(qo[-1])
        args = (
            torch.randn(lq, 2, 3, 5),
            torch.randn(lq, 2, 3, 5),
            qo,
        )
        code = _four_dim_major_permute_ordered_kernel.bind(args).to_triton_code(
            _worklist_config([8, 8])
        )
        self.assertIn("_rc_prep_refill", code)
        self.assertIn("jnp.transpose", code)
        self.assertIn(
            "jax.lax.broadcasted_iota(jnp.int32, (1, 1, _BLOCK_SIZE_2, 1), 2)",
            code,
        )
        self.assertIn("jnp.where", code)


@unittest.skipUnless(HAS_JAX, "jax not available")
class TestResidentCacheAndPrepHoist(unittest.TestCase):
    """Resident windows are correctness-bearing; prep hoists are optional."""

    def _resident_cache_plan(self):
        return CompactWorklistPlan(
            axes=(
                Axis("owner_grid", 0, "seq", ast.Constant(0), ast.Constant(1), "1"),
                Axis(
                    "compact_tile",
                    1,
                    "tile_q",
                    ast.Constant(0),
                    ast.Constant(1),
                    "",
                    packed_offset_arg="qo",
                ),
                Axis(
                    "ordered",
                    2,
                    "tile_kv",
                    ast.Constant(0),
                    ast.Constant(1),
                    "",
                    packed_offset_arg="kvo",
                ),
            ),
            tensor_policies=(TensorPolicy("k", "ordered_reduction"),),
            upper_bound_expr="",
        )

    def _active_resident_cache_decision(self):
        from helion._compiler.pallas.compact_worklist import ResidentCacheDecision
        from helion._compiler.pallas.compact_worklist import ResidentCacheRangeSpec

        return ResidentCacheDecision(
            resident_operands=("k",),
            range_spec=ResidentCacheRangeSpec("kvo", "qo"),
            physical_window=64,
            inactive_reason=None,
            resident_key_fields=("range_start",),
            prep_key_fields=("range_start", "range_len"),
        )

    def _prep_hoists_for(self, kernel, args):
        from helion._compiler.generate_ast import GenerateAST
        from helion._compiler.pallas.compact_worklist import detect_resident_prep_hoists
        from helion._compiler.pallas.plan_tiling import plan_tiling

        config = _worklist_config([8, 8])
        bk = kernel.bind(args)
        with bk.env, bk.host_function:
            codegen = GenerateAST(bk.host_function, config)
            with codegen.device_function:
                plan_tiling(
                    codegen.codegen_graphs,
                    config,
                    codegen.device_function.tile_strategy,
                )
                plan = detect_compact_worklist_plan(bk.host_function)
                return detect_resident_prep_hoists(codegen.codegen_graphs, plan)

    @skipIfRefEager(_READS_DEVICE_IR)
    def test_descriptor_scan_accepts_direct_major_transpose(self):
        qo = _offsets([12, 20, 5, 30])
        kvo = _offsets([13, 7, 19, 11])
        lq, lkv = int(qo[-1]), int(kvo[-1])
        hoists = self._prep_hoists_for(
            _fully_jagged_kernel,
            (
                torch.randn(lq, 4, 128),
                torch.randn(lkv, 4, 128),
                torch.randn(lkv, 4, 128),
                qo,
                kvo,
            ),
        )
        self.assertEqual({h.host_arg for h in hoists}, {"k", "v"})
        self.assertEqual({h.perm for h in hoists}, {(1, 0, 2)})

    @skipIfRefEager(_READS_DEVICE_IR)
    def test_descriptor_scan_rejects_trailing_dim_transpose(self):
        qo = _offsets([12, 20, 5, 30])
        lq = int(qo[-1])
        hoists = self._prep_hoists_for(
            _minor_transpose_ordered_kernel,
            (torch.randn(lq, 4, 128), torch.randn(lq, 4, 128), qo),
        )
        self.assertEqual(hoists, ())

    @skipIfRefEager(_READS_DEVICE_IR)
    def test_descriptor_scan_rejects_permute_when_ordered_dim_stays_leading(self):
        qo = _offsets([12, 20, 5, 30])
        lq = int(qo[-1])
        hoists = self._prep_hoists_for(
            _four_dim_non_ordered_permute_kernel,
            (torch.randn(lq, 2, 3, 5), torch.randn(lq, 2, 3, 5), qo),
        )
        self.assertEqual(hoists, ())

    @skipIfRefEager(_READS_DEVICE_IR)
    def test_descriptor_scan_rejects_duplicate_preps_for_host(self):
        qo = _offsets([12, 20, 5, 30])
        lq = int(qo[-1])
        hoists = self._prep_hoists_for(
            _duplicate_prep_ordered_kernel,
            (torch.randn(lq, 4, 128), torch.randn(lq, 4, 128), qo),
        )
        self.assertEqual(hoists, ())

    @skipIfRefEager(_READS_DEVICE_IR)
    def test_descriptor_scan_rejects_raw_plus_prepped_use(self):
        qo = _offsets([12, 20, 5, 30])
        lq = int(qo[-1])
        hoists = self._prep_hoists_for(
            _raw_and_prepped_ordered_kernel,
            (torch.randn(lq, 4, 128), torch.randn(lq, 4, 128), qo),
        )
        self.assertEqual(hoists, ())

    @skipIfRefEager(_READS_GENERATED_CODE)
    def test_no_prep_ordered_reduction_gets_resident_window_without_prep_cache(self):
        qo = _offsets([12, 20, 5, 30])
        lq = int(qo[-1])
        args = (torch.randn(lq, 4, 128), torch.randn(lq, 4, 128), qo)
        code = _noprep_ordered_kernel.bind(args).to_triton_code(
            _worklist_config([8, 8])
        )
        self.assertNotIn("_rc_prep_refill", code)
        self.assertNotIn("_prep", code)
        self.assertIn("lax.fori_loop", code)
        self.assertNotIn("pltpu.emit_pipeline(", code)
        self.assertRegex(code, r"_compact_ordered_aligned_arg_indices=\[[0-9, ]+\]")
        self.assertNotIn("_compact_ordered_aligned_arg_indices=[]", code)
        self.assertNotIn("_compact_ordered_offset_arg_index=-1", code)
        self.assertNotIn("_compact_active_mask_arg_index=-1", code)
        self.assertNotIn("_compact_ordered_window=0", code)

    @skipIfRefEager(_READS_GENERATED_CODE)
    def test_resident_unroll_rejects_insufficient_vmem(self):
        qo = _offsets([12, 20, 5, 30])
        lq = int(qo[-1])
        args = (torch.randn(lq, 4, 128), torch.randn(lq, 4, 128), qo)
        with (
            patch(
                "helion.runtime.pallas.launcher._get_vmem_limit_bytes", return_value=1
            ),
            self.assertRaisesRegex(
                exc.InvalidConfig, "VMEM budget cannot hold one ordered block"
            ),
        ):
            _noprep_ordered_kernel.bind(args).to_triton_code(_worklist_config([8, 8]))

    def test_active_resident_cache_requires_range_start_metadata(self):
        from helion._compiler.device_function import TensorArg
        from helion._compiler.pallas.backend import PallasBackend

        env = types.SimpleNamespace(
            compact_worklist_plan=self._resident_cache_plan(),
            compact_worklist_resident_cache_decision=(
                self._active_resident_cache_decision()
            ),
            compact_worklist_offset_params=[],
            compact_worklist_block=8,
        )
        args = [
            TensorArg("q_ref", torch.empty(1), "q"),
            TensorArg("k_ref", torch.empty(64, 4, 128), "k"),
            TensorArg("qo_ref", torch.empty(3, dtype=torch.int32), "qo"),
            TensorArg("kvo_ref", torch.empty(3, dtype=torch.int32), "kvo"),
        ]
        fields_without_range = ["owner_ids", "tile_starts", "tile_extents"]

        with (
            patch(
                "helion._compiler.compile_environment.CompileEnvironment.current",
                return_value=env,
            ),
            patch(
                "helion._compiler.pallas.compact_worklist.metadata_field_names",
                return_value=fields_without_range,
            ),
            self.assertRaisesRegex(exc.InvalidConfig, "range metadata"),
        ):
            PallasBackend()._compact_worklist_launcher_args(args)

    @skipIfRefEager(_READS_GENERATED_CODE)
    def test_unpacked_ordered_bound_streams_with_emit_pipeline(self):
        qo = _offsets([12, 20, 5, 30])
        kvo = _offsets([13, 7, 19, 11])
        lq, lkv = int(qo[-1]), int(kvo[-1])
        args = (
            torch.randn(lq, 4, 128),
            torch.randn(lkv, 4, 128),
            torch.randn(lkv, 4, 128),
            qo,
            kvo,
        )
        code = _unpacked_ordered_kernel.bind(args).to_triton_code(
            _worklist_config([128, 128], loop_type="emit_pipeline")
        )
        self.assertNotIn("_rc_prep_refill", code)
        self.assertNotIn("_prep", code)
        self.assertIn("emit_pipeline", code)
        self.assertIn("_compact_ordered_aligned_arg_indices=[]", code)
        self.assertIn("_compact_ordered_offset_arg_index=-1", code)
        self.assertIn("_compact_active_mask_arg_index=-1", code)
        self.assertIn("_compact_ordered_window=0", code)
        # The logical end can exceed the backing K/V extent, so shortening the
        # DMA would leave a lane that the loop mask considers valid stale.
        # Pin the block extent used by the padding assertion below.
        self.assertIn("_ds_pad_dims=[(3, 0, 128, 127), (4, 0, 128, 127)]", code)
        self.assertNotIn("jnp.clip(50 -", code)

    @skipIfRefEager(_READS_GENERATED_CODE)
    def test_unpacked_ordered_bound_rejects_resident_unroll(self):
        qo = _offsets([12, 20, 5, 30])
        kvo = _offsets([13, 7, 19, 11])
        lq, lkv = int(qo[-1]), int(kvo[-1])
        args = (
            torch.randn(lq, 4, 128),
            torch.randn(lkv + 8, 4, 128),
            torch.randn(lkv + 8, 4, 128),
            qo,
            kvo,
        )
        with self.assertRaisesRegex(exc.InvalidConfig, "ordered bound is not packed"):
            _unpacked_ordered_kernel.bind(args).to_triton_code(_worklist_config([8, 8]))

    def test_resident_ordered_entries_filter_ordered_operands(self):
        from helion._compiler.pallas.compact_worklist import resident_ordered_entries

        plan = types.SimpleNamespace(
            tensor_policies=(
                TensorPolicy("k", "ordered_reduction"),
                TensorPolicy("v", "ordered_reduction"),
                TensorPolicy("q", "compact_aligned_load"),
            )
        )
        self.assertEqual(
            {p.arg_name for p in resident_ordered_entries(plan)}, {"k", "v"}
        )

    def test_resident_cache_decision_can_be_active_without_prep(self):
        from helion._compiler.pallas.compact_worklist import (
            build_resident_cache_decision,
        )

        plan = CompactWorklistPlan(
            axes=(
                Axis("owner_grid", 0, "seq", ast.Constant(0), ast.Constant(1), "1"),
                Axis(
                    "compact_tile",
                    1,
                    "tile_q",
                    ast.Constant(0),
                    ast.Constant(1),
                    "",
                    packed_offset_arg="qo",
                ),
                Axis(
                    "ordered",
                    2,
                    "tile_kv",
                    ast.Constant(0),
                    ast.Constant(1),
                    "",
                    packed_offset_arg="qo",
                ),
            ),
            tensor_policies=(TensorPolicy("k", "ordered_reduction"),),
            upper_bound_expr="",
        )
        decision = build_resident_cache_decision(
            plan,
            [((64, 4, 128), 2)],
            physical_window=64,
        )
        self.assertTrue(decision.active)
        self.assertEqual(decision.resident_operands, ("k",))
        self.assertEqual(decision.resident_key_fields, ("range_start",))
        self.assertEqual(decision.prep_key_fields, ("range_start", "range_len"))

    def test_resident_cache_decision_is_inactive_when_window_not_viable(self):
        from helion._compiler.pallas.compact_worklist import (
            build_resident_cache_decision,
        )

        plan = CompactWorklistPlan(
            axes=(
                Axis("owner_grid", 0, "seq", ast.Constant(0), ast.Constant(1), "1"),
                Axis(
                    "compact_tile",
                    1,
                    "tile_q",
                    ast.Constant(0),
                    ast.Constant(1),
                    "",
                    packed_offset_arg="qo",
                ),
                Axis(
                    "ordered",
                    2,
                    "tile_kv",
                    ast.Constant(0),
                    ast.Constant(1),
                    "",
                    packed_offset_arg="kvo",
                ),
            ),
            tensor_policies=(TensorPolicy("k", "ordered_reduction"),),
            upper_bound_expr="",
        )
        decision = build_resident_cache_decision(
            plan,
            [((1_000_000, 4, 128), 4)],
            physical_window=0,
        )
        self.assertFalse(decision.active)
        self.assertEqual(
            decision.inactive_reason,
            "VMEM budget cannot hold one ordered block",
        )

    def test_ordered_bound_must_be_packed_consecutive(self):
        import ast
        import types

        from helion._compiler.pallas.compact_worklist import _packed_consecutive
        from helion._compiler.pallas.compact_worklist import ordered_resident_bound_arg

        def e(src):
            return ast.parse(src, mode="eval").body

        self.assertTrue(_packed_consecutive(e("kvo[g]"), e("kvo[g + 1]"), "g"))
        self.assertFalse(_packed_consecutive(e("kvo[g]"), e("kvo[g + 1] + 128"), "g"))
        self.assertFalse(_packed_consecutive(e("lo[g]"), e("hi[g + 1]"), "g"))

        def plan(packed):
            return types.SimpleNamespace(
                ordered_axis=types.SimpleNamespace(packed_offset_arg=packed)
            )

        self.assertEqual(ordered_resident_bound_arg(plan("kvo")), "kvo")
        self.assertIsNone(ordered_resident_bound_arg(plan(None)))


@onlyBackends(["pallas"])
class TestCompactWindowSpec(unittest.TestCase):
    """The BlockSpec a compact-worklist window is built from.

    The window must clamp its own transfer: a compact/jagged tensor is normally
    allocated with exactly ``sum(lengths)`` rows, so a fixed full-window
    transfer reads past the end on the last window of the final range.
    """

    def _spec(self, rows=200, window=256, start=0):
        import jax.numpy as jnp

        from helion.runtime.pallas.launcher import _compact_window_block_spec

        t = torch.zeros(rows, 2, 8)
        starts = jnp.asarray([start], jnp.int32)
        return _compact_window_block_spec(t, window, 0, (starts,)), rows, window

    def test_window_is_a_self_clamping_bounded_slice(self):
        """A BoundedSlice block dim lets the index map pick the transfer size,
        which is what an Element window cannot express."""
        from jax.experimental import pallas as pl

        spec, _rows, window = self._spec()
        self.assertIsInstance(spec.block_shape[0], pl.BoundedSlice)
        self.assertEqual(spec.block_shape[0].block_size, window)
        # Trailing dims ride along whole.
        self.assertEqual(tuple(spec.block_shape[1:]), (2, 8))

    def test_transfer_never_leaves_the_tensor(self):
        """start + size <= rows for every start, including a start past the end.

        Worklist entries past ``num_work`` are padded with a repeated owner but
        an unbounded group offset, so they can record a start beyond the tensor;
        the slice has to stay legal for those too.
        """
        rows, window = 200, 256
        for start in (0, 1, rows - window // 2, rows - 1, rows, rows + 10_000):
            with self.subTest(start=start):
                spec, _, _ = self._spec(rows=rows, window=window, start=start)
                sliced = spec.index_map(0)[0]
                lo = int(sliced.start)
                size = int(sliced.size)
                self.assertGreaterEqual(lo, 0)
                self.assertGreaterEqual(size, 1)
                self.assertLessEqual(lo + size, rows)

    def test_one_row_operand_slices_that_row(self):
        """An empty resident operand is padded to one dummy row, so the window
        has an in-bounds row to slice: ``ds(0, 1)`` rather than ``ds(0, 0)``.

        The row is never read -- an operand is only empty when every ordered
        range is empty, so the reduction is zero-trip.
        """
        spec, _rows, _window = self._spec(rows=1, window=256, start=0)
        sliced = spec.index_map(0)[0]
        self.assertEqual(int(sliced.start), 0)
        self.assertEqual(int(sliced.size), 1)

    def test_zero_row_operand_keeps_a_one_block_window(self):
        """A zero-row operand must still admit a window.

        Returning 0 would make the resident decision inactive, and
        ``pallas_loop_type='unroll'`` rejects that outright, so a legal
        all-empty ordered reduction would stop compiling.
        """
        from helion.runtime.pallas.launcher import compact_ordered_physical_window

        vmem = 64 * 1024 * 1024
        self.assertEqual(
            compact_ordered_physical_window(
                [((0, 2, 8), 2)], vmem, 128, prep_operands=[]
            ),
            128,
        )

    def test_full_window_when_it_fits(self):
        """A window wholly inside the tensor transfers all of it -- the clamp
        must not shrink transfers that were already in bounds."""
        spec, _rows, window = self._spec(rows=4096, window=256, start=1000)
        sliced = spec.index_map(0)[0]
        self.assertEqual(int(sliced.start), 1000)
        self.assertEqual(int(sliced.size), window)

    def test_aligned_windows_tile_the_rows(self):
        """In-kernel worklist windows start on a sublane row and hold the
        tile in at most one block. Output windows end at the tile's last
        full sublane tile (the ordered carry writes the partial one with the
        next work item), except the last, so the write-backs are disjoint and
        cover every row once."""
        import jax.numpy as jnp

        from helion.runtime.pallas.launcher import _compact_aligned_window_block_spec

        rows, block, sublane = 61, 32, 16
        # fill_owner_tiles' work items for owners of 5, 40 and 16 rows.
        starts = jnp.asarray([0, 5, 32, 45], jnp.int32)
        extents = jnp.asarray([5, 27, 13, 16], jnp.int32)
        num_work = jnp.asarray([4], jnp.int32)
        t = torch.zeros(rows, 8)
        load = _compact_aligned_window_block_spec(
            t, block, sublane, starts, extents, None, 2
        )
        store = _compact_aligned_window_block_spec(
            t, block, sublane, starts, extents, num_work, 2
        )
        stored = []
        for wid in range(4):
            start = int(starts[wid])
            end = start + int(extents[wid])
            window = load.index_map(wid)[0]
            lo, size = int(window.start), int(window.size)
            self.assertEqual(lo, start - start % sublane)
            self.assertEqual(lo + size, min(-(-end // sublane) * sublane, rows))
            self.assertLessEqual(size, block)
            window = store.index_map(wid)[0]
            lo, size = int(window.start), int(window.size)
            stored.extend(range(lo, lo + size))
        self.assertEqual(stored, list(range(rows)))

    def test_sublane_tile_windows_cover_the_rows(self):
        """Windows sliced in whole sublane tiles hold each work item's rows, and
        the output windows write every row once."""
        import jax.numpy as jnp

        from helion.runtime.pallas.launcher import _compact_aligned_window_block_spec

        rows, block, sublane = 64, 32, 16
        # fill_owner_tiles' work items for owners of 5, 40, 16 and 3 rows.
        starts = jnp.asarray([0, 5, 32, 45, 61], jnp.int32)
        extents = jnp.asarray([5, 27, 13, 16, 3], jnp.int32)
        num_work = jnp.asarray([5], jnp.int32)
        t = torch.zeros(rows, 8)
        load = _compact_aligned_window_block_spec(
            t, block, sublane, starts, extents, None, 2
        )
        store = _compact_aligned_window_block_spec(
            t, block, sublane, starts, extents, num_work, 2
        )
        stored = []
        for wid in range(5):
            start = int(starts[wid])
            end = start + int(extents[wid])
            window = load.index_map(wid)[0]
            lo, size = int(window.start) * sublane, int(window.size) * sublane
            self.assertLessEqual(lo, start)
            self.assertGreaterEqual(lo + size, end)
            window = store.index_map(wid)[0]
            lo, size = int(window.start) * sublane, int(window.size) * sublane
            stored.extend(range(lo, lo + size))
        self.assertEqual(stored, list(range(rows)))


@onlyBackends(["pallas"])
class TestZeroRowResidentPadding(unittest.TestCase):
    """A resident operand with no rows gets exactly one dummy row.

    Positive Q with all-empty KV is a legal zero-trip ordered reduction, but the
    resident window is opened regardless, so an operand with zero rows would
    leave it with no in-bounds row to slice.
    """

    def _pad_dims_and_resident(self, kvlens, block=128):
        import ast as _ast
        import re as _re

        qo = _offsets([300, 100])
        ko = _offsets(kvlens)
        lq, lk = int(qo[-1]), int(ko[-1])
        bk = _fully_jagged_kernel.bind(
            (
                torch.randn(lq, 2, 8),
                torch.randn(lk, 2, 8),
                torch.randn(lk, 2, 8),
                qo,
                ko,
            )
        )
        code = bk.to_triton_code(_worklist_config([block, block]))

        def grab(name, default=None):
            match = _re.search(rf"{name}=(\[[^\]]*\]|\d+)", code)
            if match is None:
                return default
            return _ast.literal_eval(match.group(1))

        return (
            grab("_ds_pad_dims", []),
            grab("_compact_ordered_aligned_arg_indices", []),
        )

    def test_zero_row_kv_pads_one_row_per_resident_operand(self):
        pad_dims, resident = self._pad_dims_and_resident([0, 0])
        self.assertTrue(resident, "expected an active resident window for zero-row KV")
        for arg in resident:
            # block_size 1 makes the pad formula reduce to extra_pad: one row.
            self.assertIn((arg, 0, 1, 1), pad_dims)

    def test_non_empty_kv_pads_nothing(self):
        """The dummy row must be confined to the degenerate case: padding a real
        operand would copy the whole tensor."""
        pad_dims, resident = self._pad_dims_and_resident([256, 128])
        self.assertTrue(resident, "expected an active resident window")
        for arg in resident:
            self.assertNotIn((arg, 0, 1, 1), pad_dims)


if __name__ == "__main__":
    unittest.main()
