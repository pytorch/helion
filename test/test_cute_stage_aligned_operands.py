"""CPU-only tests of the CuTe unaligned-operand staging pass.

The pass (``helion/_compiler/cute/stage_aligned_operands.py``) pads matmul
operands whose strides fail the TensorMap proof through a host copy so the
tcgen05 pipeline keeps its TMA producers. These tests bind GEMMs on CPU
tensors under the fake sm_100 target and inspect the host function and the
rendered host prologue; no GPU is used.
"""

from __future__ import annotations

import ast
import inspect
import os
import sys
from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest
import torch

from test._cute_kernels import _gemm
from test.cute_population_contracts import tcgen05_mma_support
from test.test_cute_tcgen05_ordinary_exploration import _ordinary_gemm

import helion
from helion._compiler.cute.mma_support import get_cute_mma_support
from helion._compiler.cute.stage_aligned_operands import _collect_tensor_leaves
from helion._compiler.cute.stage_aligned_operands import _has_non_benign_global_tensor
from helion._compiler.cute.stage_aligned_operands import _has_unchecked_host_call
from helion._compiler.cute.stage_aligned_operands import _needs_staging
from helion._compiler.cute.state import cute_env_state
from helion._testing import DEVICE
from helion._testing import RefEagerTestDisabled
from helion._testing import TestCase
from helion._testing import default_cute_mma_support
from helion._testing import onlyBackends
from helion._testing import patch_cute_mma_support
from helion._testing import patch_target_facts
from helion._testing import skipIfNotCUDA
from helion._testing.cute_cp_async_a import bmm_into
from helion._testing.cute_cp_async_a import gemm_into
from helion._testing.cute_cp_async_a import keyword_addmm_gemm
from helion._testing.cute_cp_async_a import residual_gemm
from helion._testing.cute_cp_async_a import two_output_gemm
from helion._testing.cute_dense_tcgen05 import wrapper_plans
import helion.language as hl

if TYPE_CHECKING:
    from helion.runtime.kernel import BoundKernel

# The B200 model with tcgen05 MMA support, CUDA hidden, the inputs traced
# as ``cuda:0`` tensors of a 148-SM device, and the reduction SMEM budget.
pytestmark = [
    pytest.mark.cpu_only,
    pytest.mark.cpu_render(
        mma_support=tcgen05_mma_support(),
        forbid_native=False,
        fake_device_sm_count=148,
        reduction_smem_budget_bytes=232448,
    ),
]

CPU_DEVICE = "cpu"


def _inplace_gemm(a: torch.Tensor, b: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    m, k = a.size()
    _, n = b.size()
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
        out[tile_m, tile_n] = acc.to(out.dtype)
    return out


def _dot_gemm(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    m, k = x.size()
    _, n = y.size()
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            x_tile = x[tile_m, tile_k]
            y_tile = y[tile_k, tile_n]
            acc = hl.dot(x_tile, y_tile, acc=acc)
        out[tile_m, tile_n] = acc.to(x.dtype)
    return out


def _inplace_through_alias(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    # ``a`` is a matmul operand and is written through the host alias
    # ``scratch``: it must stay the caller's tensor, not a padded copy.
    m, k = a.size()
    _, n = b.size()
    scratch = a.detach()
    out = torch.empty([m, n], dtype=a.dtype, device=a.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
        out[tile_m, tile_n] = acc.to(out.dtype)
        scratch[tile_m, tile_n] = acc.to(a.dtype)
    return out


def _merged_view_operands(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    # Operands reached through ``view`` / ``contiguous`` are not staged: a
    # view that merges the padded axis fails on the slice and ``contiguous``
    # already copies.
    m, k = a.size()
    _, n = b.size()
    a2 = a.reshape(-1).view(m, k)
    b2 = b.contiguous()
    out = torch.empty([m, n], dtype=a.dtype, device=a.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, a2[tile_m, tile_k], b2[tile_k, tile_n])
        out[tile_m, tile_n] = acc.to(out.dtype)
    return out


def _annotated_alias_store(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    m, k = a.size()
    _, n = b.size()
    scratch: torch.Tensor = a.detach()
    out = torch.empty([m, n], dtype=a.dtype, device=a.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
        out[tile_m, tile_n] = acc.to(out.dtype)
        scratch[tile_m, tile_n] = acc.to(a.dtype)
    return out


def _tuple_alias_store(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    m, k = a.size()
    _, n = b.size()
    scratch, other = a, b
    out = torch.empty([m, n], dtype=a.dtype, device=a.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, a[tile_m, tile_k], other[tile_k, tile_n])
        out[tile_m, tile_n] = acc.to(out.dtype)
        scratch[tile_m, tile_n] = acc.to(a.dtype)
    return out


def _hl_store_into_operand(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    m, k = a.size()
    _, n = b.size()
    out = torch.empty([m, n], dtype=a.dtype, device=a.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
        out[tile_m, tile_n] = acc.to(out.dtype)
        hl.store(a, [tile_m, tile_n], acc.to(a.dtype))
    return out


def _dict_return(a: torch.Tensor, b: torch.Tensor) -> dict[str, torch.Tensor]:
    m, k = a.size()
    _, n = b.size()
    out = torch.empty([m, n], dtype=a.dtype, device=a.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
        out[tile_m, tile_n] = acc.to(out.dtype)
    return {"out": out, "a": a}


def _layout_query(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    m, k = a.size()
    _, n = b.size()
    assert a.is_contiguous()
    out = torch.empty([m, n], dtype=a.dtype, device=a.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
        out[tile_m, tile_n] = acc.to(out.dtype)
    return out


def _bias_rows(x: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    # No matmul: an unaligned bias operand is read, never staged.
    out = torch.empty_like(x)
    for tile_m, tile_n in hl.tile(x.size()):
        out[tile_m, tile_n] = x[tile_m, tile_n] + bias[tile_m, tile_n]
    return out


def _bind(fn: object, *args: torch.Tensor, **settings: object) -> BoundKernel:
    return helion.kernel(fn, backend="cute", static_shapes=True, **settings).bind(args)  # pyrefly: ignore[bad-argument-type]


def _staging_statements(
    bound: BoundKernel, *, precopies: tuple[str, ...] = ()
) -> list[str]:
    # An empty host prelude must not hide a deferred copy of a mutable input.
    assert (
        tuple(copy.target for copy in bound.config_spec.tcgen05.precopies) == precopies
    )
    return [
        ast.unparse(statement)
        for statement in bound.host_function.body
        if isinstance(statement, ast.Assign)
        and "constant_pad_nd" in ast.unparse(statement)
    ]


def test_needs_staging_rule() -> None:
    aligned = torch.empty((64, 4096), dtype=torch.bfloat16)
    assert _needs_staging(aligned) is None
    assert _needs_staging(aligned.T) is None
    # Odd bf16 rows: 8194-byte stride; padded to 4160 elements (128-byte rows).
    odd = torch.empty((4097, 4097), dtype=torch.bfloat16)
    assert _needs_staging(odd) == 63
    # An aligned extent that still fails the proof pads a whole block so the
    # copy is never a zero-pad alias.
    assert _needs_staging(torch.empty((4096, 4097), dtype=torch.bfloat16).T) == 64
    # fp8: 128-byte rows need 128-element multiples.
    assert _needs_staging(torch.empty((128, 4100), dtype=torch.float8_e4m3fn)) == 124
    # Under-aligned base offset.
    assert _needs_staging(torch.empty((64, 4096), dtype=torch.bfloat16)[1:]) is None
    assert _needs_staging(torch.empty((128, 4097), dtype=torch.bfloat16)[1:]) == 63
    assert (
        _needs_staging(torch.empty((8, 64, 4096), dtype=torch.bfloat16)[:, :, 1:]) == 1
    )
    # Rank-1 and rank-4 operands and axes of extent one are ignored.
    assert _needs_staging(torch.empty(4097, dtype=torch.bfloat16)) is None
    assert _needs_staging(torch.empty((2, 4, 1024, 68), dtype=torch.bfloat16)) is None
    # Even a short matrix can need staging. Empty and broadcast inputs never do.
    assert _needs_staging(torch.empty((16, 4100), dtype=torch.float8_e4m3fn)) == 124
    assert _needs_staging(torch.empty((63, 4097), dtype=torch.bfloat16)) == 63
    assert _needs_staging(odd[:0]) is None
    assert _needs_staging(odd[:1].expand(4, -1)) is None
    assert _needs_staging(torch.empty((1, 4096), dtype=torch.bfloat16)) is None


def _precopy_config(bound: BoundKernel, enabled: bool) -> helion.Config:
    spec = bound.config_spec
    return spec.normalized_config(
        {**spec.default_config().config, "tcgen05_prologue_precopy": enabled}
    )


def _staged_code(bound: BoundKernel, *operands: str) -> str:
    assert not _staging_statements(bound, precopies=operands)
    default = bound.config_spec.default_config()
    assert default == _precopy_config(bound, True)
    code = bound.to_code(default)
    assert f"_helion_cute_launches = {1 + len(operands)}" in code
    assert "tcgen05_ab_tma" in code
    direct = bound.to_code(_precopy_config(bound, False))
    assert "_helion_stage_copy_" not in direct
    assert "constant_pad_nd" not in direct
    assert bound.to_code(default) == code
    return code


def _gemm_beside_zeros(
    a: torch.Tensor, b: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    m, k = a.size()
    n = b.size(1)
    out = torch.empty([m, n], dtype=a.dtype, device=a.device)
    extra = torch.zeros([m, n], dtype=a.dtype, device=a.device)
    for i, j in hl.tile([m, n]):
        acc = hl.zeros([i, j], dtype=torch.float32)
        for r in hl.tile(k):
            acc = torch.addmm(acc, a[i, r], b[r, j])
        out[i, j] = acc.to(a.dtype)
    return out, extra


def test_launch_count_includes_copies_and_fills() -> None:
    # The search decides about the first copy. The second operand is large and
    # copied in any case. Under cute_pdl another kernel fills the zeros.
    for shape in ((96, 67, 64), (1024, 1025, 1024)):
        m, k, n = shape
        a = torch.empty((m, k), dtype=torch.bfloat16, device=CPU_DEVICE)
        b = torch.empty((k, n), dtype=a.dtype, device=CPU_DEVICE)
        bound = _bind(_gemm_beside_zeros, a, b)
        config = bound.config_spec.default_config()
        for pdl in (False, True):
            config.config["cute_pdl"] = pdl
            code = bound.to_code(config)
            launches = 2 + pdl
            assert code.count("    _launcher(") == launches
            assert f"_gemm_beside_zeros._helion_cute_launches = {launches}" in code


def test_a_large_operand_is_copied_beside_six_columns() -> None:
    # Eight columns are the fewest that tcgen05 takes, so b is not copied with
    # a. The search only decides about b. a would be copied without it, too.
    a = torch.empty((512, 1025), dtype=torch.bfloat16, device=CPU_DEVICE)
    b = torch.empty((1025, 6), dtype=a.dtype, device=CPU_DEVICE)
    bound = _bind(_gemm_beside_zeros, a, b)
    config = bound.config_spec.default_config()
    for precopy, copies in ((True, 2), (False, 1)):
        config.config["tcgen05_prologue_precopy"] = precopy
        code = bound.to_code(config)
        assert "a = a_staged[:, :1025]" in code
        assert ("b = b_staged[:, :6]" in code) == precopy
        assert code.count("_launcher(_helion_stage_copy_") == copies


def test_precopy_requires_a_safe_unaligned_operand() -> None:
    a = torch.empty((96, 67), dtype=torch.bfloat16, device=CPU_DEVICE)
    b = torch.empty((67, 64), dtype=a.dtype, device=CPU_DEVICE)
    kernel = helion.kernel(_gemm_with_mutable_arg, backend="cute", static_shapes=True)
    disjoint = kernel.bind((a, b, torch.empty_like(a)))
    assert "a = a_staged[:, :67]" in _staged_code(disjoint, "a")
    alias = kernel.bind((a, b, a.view_as(a)))
    assert alias is not disjoint
    aligned = torch.empty((96, 72), dtype=a.dtype, device=CPU_DEVICE)[:, :67]
    # Replay the saved default with aligned rows, aliased inputs or copies off.
    saved = disjoint.config_spec.default_config()
    assert saved.get("tcgen05_prologue_precopy") is True
    other = torch.empty_like(a)
    for bound in (
        kernel.bind((aligned, b, other)),
        alias,
        _bind(_gemm_with_mutable_arg, a, b, other, cute_stage_unaligned_operands=False),
    ):
        assert not _staging_statements(bound)
        normalized = bound.config_spec.normalized_config(saved)
        assert "tcgen05_prologue_precopy" not in normalized
        assert "_helion_stage_copy_" not in bound.to_code(saved)


def _registered_gemm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    m, k = a.size()
    n = b.size(1)
    bm = hl.register_block_size(m)
    bn = hl.register_block_size(n)
    bk = hl.register_block_size(16)
    out = torch.empty((m, n), dtype=a.dtype, device=a.device)
    for i, j in hl.tile([m, n], block_size=[bm, bn]):
        acc = hl.zeros([i, j], dtype=torch.float32)
        for r in hl.tile(k, block_size=bk):
            acc = torch.addmm(acc, a[i, r], b[r, j])
        out[i, j] = acc.to(a.dtype)
    return out


def test_precopy_for_registered_tiles() -> None:
    # Registered dimensions still have config entries. Both unaligned
    # inputs can be copied into aligned rows before the TensorMap loads.
    a = torch.empty((1024, 67), dtype=torch.bfloat16, device=CPU_DEVICE)
    b = torch.empty((128, 67), dtype=a.dtype, device=CPU_DEVICE).T
    _staged_code(_bind(_registered_gemm, a, b), "a", "b")


def test_flat_default_stages_registered_tiles() -> None:
    # With 16-wide K tiles the flat default cannot realign A in the
    # producer. Without the copy it emits a scalar dot instead of TMA.
    a = torch.empty((512, 260), dtype=torch.bfloat16, device=CPU_DEVICE)
    b = torch.empty((260, 256), dtype=a.dtype, device=CPU_DEVICE)
    bound = _bind(_registered_gemm, a, b)
    assert bound.config_spec.tcgen05.prologue_active
    default = bound.config_spec.default_config()
    assert default.get("pid_type") == "flat"
    code = bound.to_code(default)
    assert "_helion_stage_copy_" in code
    assert "tcgen05_ab_tma" in code


def test_precopy_respects_tma_stage_alignment() -> None:
    # A narrow K-major B tile can have unaligned rows in shared memory
    # even when both staged operands would have aligned global strides.
    a = torch.empty((128, 17), dtype=torch.bfloat16, device=CPU_DEVICE)
    b = torch.empty((9, 17), dtype=a.dtype, device=CPU_DEVICE).T
    bound = _bind(_ordinary_gemm, a, b)
    default = bound.config_spec.default_config()
    assert "cute.gemm(" in bound.to_code(default)
    direct = _precopy_config(bound, False)
    assert "_helion_stage_copy" not in bound.to_code(direct)
    assert bound.to_code(default) == bound.to_code(direct)


def test_odd_gemm_operands_are_staged_and_tma_proven() -> None:
    a = torch.empty((1025, 1025), dtype=torch.bfloat16, device=CPU_DEVICE)
    b = torch.empty((1025, 1025), dtype=torch.bfloat16, device=CPU_DEVICE)
    bound = _bind(_ordinary_gemm, a, b)
    assert _staging_statements(bound) == [
        "a = torch.constant_pad_nd(a, [0, 63])[:, :1025]",
        "b = torch.constant_pad_nd(b, [0, 63])[:, :1025]",
    ]
    assert bound.host_function.backend_rewrote_ast
    # The TMA producers the staged layout unlocks are checked on a GPU by
    # ``TestCuteStageAlignedOperandsGpu`` below. The generated host code
    # makes each copy through a copy kernel of the module
    # (``lower_host_staged_copies``):
    code = bound.to_code(bound.config_spec.default_config())
    assert "constant_pad_nd" not in code
    for name in ("a", "b"):
        assert f"{name} if not {name}.is_neg() else torch.empty_strided(" in code
        assert (
            f"{name}_staged = torch.empty((1025, 1088), dtype={name}.dtype, "
            f"device={name}.device)"
        ) in code
        assert f"{name} = {name}_staged[:, :1025]" in code


# The persistent 128-row CTA pairs over 64-deep k-blocks.
_PAIR128_CONFIG = helion.Config(
    block_sizes=[1, 128, 64, 64],
    pid_type="persistent_blocked",
    tcgen05_cluster_m=2,
    tcgen05_cta_group="two",
)


def test_k_major_rows_stage_through_a_copy_kernel_into_the_k_wide_view() -> None:
    # bf16 [8, 197, 197] @ [8, 197, 64]: 394-byte K rows (2 mod 16) no
    # TensorMap addresses. The host copies A into 256-column rows in one pass,
    # through a copy kernel of the module, where ``constant_pad_nd`` filled
    # the padded rows and then copied through PyTorch's generic strided copy
    # (20 + 65 us at 768 matrices on GB300, ahead of a 23 us GEMM):
    #     a_staged = torch.empty((8, 197, 256), dtype=a.dtype, device=a.device)
    #     _launcher(_helion_stage_copy_0_helion_bmm_into, (...), a if not a.is_neg()
    #               else torch.empty_strided(...).copy_(a), a_staged, ...)
    #     a = a_staged[:, :, :197]
    # The GEMM's TensorMap is built on the K-wide slice (K = 3 x 64 + 5), so
    # the last box's K tail is TMA zero-fill: the pad columns, which the copy
    # leaves unwritten past the 16-byte packet that covers K, are never read.
    a = torch.empty((8, 197, 197), dtype=torch.bfloat16, device=CPU_DEVICE)
    b = torch.empty((8, 197, 64), dtype=torch.bfloat16, device=CPU_DEVICE)
    out = torch.empty((8, 197, 64), dtype=torch.bfloat16, device=CPU_DEVICE)
    bound = _bind(bmm_into, a, b, out)
    assert _staging_statements(bound) == [
        "a = torch.constant_pad_nd(a, [0, 59])[:, :, :197]"
    ]
    # (the flat one-CTA tcgen05 tile over 64-deep k-blocks)
    config = bound.config_spec.normalized_config(
        helion.Config(block_sizes=[1, 64, 64, 64])
    )
    code = bound.to_code(config)
    assert "constant_pad_nd" not in code
    kernel = "_helion_stage_copy_0_helion_bmm_into"
    allocate = code.index(
        "a_staged = torch.empty((8, 197, 256), dtype=a.dtype, device=a.device)"
    )
    copy = code.index(f"_launcher({kernel}, (")
    view = code.index("a = a_staged[:, :, :197]")
    gemm = code.index("_launcher(_helion_bmm_into, ")
    assert allocate < copy < view < gemm
    # (a negated view is materialized with its own strides first: the copy
    # kernel reads the strides it was compiled for)
    assert (
        ", a if not a.is_neg() else torch.empty_strided(a.size(), a.stride(), "
        "dtype=a.dtype, device=a.device).copy_(a), a_staged, block=(256, 1, 1)"
    ) in code
    # The GEMM loads the K-wide view through TMA.
    (plan,) = (p for p in wrapper_plans(code) if p["kind"] == "tcgen05_ab_tma")
    assert plan["k_total_size"] == 197
    assert "tma_atom_a" in code
    # The copy reads at most K elements of a row and stores whole 16-byte
    # packets into the 256-column rows.
    assert "if sc_col + sc_j < 197:" in code
    assert "sc_row * 256 + sc_col, divby=8" in code
    assert "num_bits_per_copy=128" in code
    assert f"{kernel}._helion_cute_use_pdl = True" in code
    # The persistent 128-row CTA pairs, which run tall ragged batches
    # (``batched_pair128_matrix``), load the same K-wide view.
    paired = bound.to_code(bound.config_spec.normalized_config(_PAIR128_CONFIG))
    assert "CtaGroup.TWO" in paired
    assert f"_launcher({kernel}, (" in paired
    (plan,) = (p for p in wrapper_plans(paired) if p["kind"] == "tcgen05_ab_tma")
    assert plan["k_total_size"] == 197
    # An M-major operand keeps ``constant_pad_nd``, which re-lays it out
    # K-major (the copy kernel copies rows of the operand's unit-stride axis).
    wide = _bind(residual_gemm, *_x_transposed_args(1018, 640))
    wide_code = wide.to_code(wide.config_spec.default_config())
    assert "a = torch.constant_pad_nd(a, [0, 64])[:, :512]" in wide_code
    assert "_helion_stage_copy_" not in wide_code


def test_a_small_operand_is_copied_with_a_large_one() -> None:
    # TMA loads both operands of a GEMM or neither. Without a copy of the small
    # a, the pipeline would load both of them one element at a time:
    #     for _load_i in range((8192 + 64 - 1) // 64):
    #         sB_mma[...] = b[pid_0, _gk, _gn]
    def batch(*shape: int) -> torch.Tensor:
        return torch.empty((5, *shape), dtype=torch.bfloat16, device=CPU_DEVICE)

    out = batch(50, 1002)
    for a, expected in (
        (batch(50, 514), "a = torch.constant_pad_nd(a, [0, 62])[:, :, :514]"),
        # The epilogue warps cannot load these columns of 50 with cp.async.
        # The copy keeps their order, for one pass over the rows of a.mT.
        (batch(514, 50).mT, "a = torch.constant_pad_nd(a.mT, [0, 14])[:, :, :50].mT"),
    ):
        b = batch(514, 1002)
        bound = _bind(bmm_into, a, b, out)
        assert _staging_statements(bound) == [
            expected,
            "b = torch.constant_pad_nd(b, [0, 22])[:, :, :1002]",
        ]
        code = bound.to_code(bound.config_spec.default_config())
        assert "constant_pad_nd" not in code
        assert code.count("_launcher(_helion_stage_copy_") == 2

    # An aligned b would lose its TMA loads to every other column of a.
    a = torch.empty((9, 672), dtype=torch.bfloat16, device=CPU_DEVICE)[:, ::2]
    b = torch.empty((336, 7992), dtype=a.dtype, device=CPU_DEVICE)
    bound = _bind(_ordinary_gemm, a, b)
    assert _staging_statements(bound) == [
        "a = torch.constant_pad_nd(a, [0, 48])[:, :336]"
    ]
    # Two small operands do not pay for the copies' launches.
    a, b = batch(50, 130), batch(130, 50)
    assert not _staging_statements(_bind(bmm_into, a, b, batch(50, 50)))


def _two_products(
    x: torch.Tensor, a: torch.Tensor, b: torch.Tensor, p: torch.Tensor, q: torch.Tensor
) -> None:
    for tile_m, tile_n in hl.tile(p.shape):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        acc1 = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(x.size(1)):
            xk = x[tile_m, tile_k]
            acc = torch.addmm(acc, xk, a[tile_k, tile_n])
            acc1 = torch.addmm(acc1, xk, b[tile_k, tile_n])
        p[tile_m, tile_n] = acc.to(p.dtype)
        q[tile_m, tile_n] = acc1.to(q.dtype)


def test_right_operands_of_one_left_operand_are_copied_in_one_order() -> None:
    # One MMA computes x @ a.mT and x @ b if both are stored alike. The copy of a
    # alone would keep its order and leave both products to scalar threads.
    def matrix(*shape: int) -> torch.Tensor:
        return torch.empty(shape, dtype=torch.float16, device=CPU_DEVICE)

    x, out = matrix(2000, 283)[:, :278], matrix(2000, 1572)
    columns, rows = matrix(1572, 278).T, matrix(278, 1572)
    kept = "torch.constant_pad_nd(a.mT, [0, 42])[..., :278].mT"
    padded = "torch.constant_pad_nd(a, [0, 28])[..., :1572]"
    for b, text in (
        (rows, padded),
        # A copy packs every other column into rows.
        (matrix(278, 3144)[:, ::2], padded),
        (columns.clone(), kept),
    ):
        bound = _bind(_two_products, x, columns, b, out, out.clone())
        assert f"a = {text}".replace("...", ":") in _staging_statements(bound)
        code = bound.to_code(bound.config_spec.default_config())
        assert "cute.gemm(" in code and "dot_acc = dot_acc" not in code


def test_two_loops_that_share_an_operand_copy_it_in_one_order() -> None:
    def kernel(
        x: torch.Tensor,
        y: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        c: torch.Tensor,
        p: torch.Tensor,
        q: torch.Tensor,
    ) -> None:
        for tile_m, tile_n in hl.tile(p.shape):
            acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
            acc1 = hl.zeros([tile_m, tile_n], dtype=torch.float32)
            for tile_k in hl.tile(x.size(1)):
                acc = torch.addmm(acc, x[tile_m, tile_k], a[tile_k, tile_n])
                acc1 = torch.addmm(acc1, x[tile_m, tile_k], b[tile_k, tile_n])
            p[tile_m, tile_n] = (acc + acc1).to(p.dtype)
        for tile_m, tile_n in hl.tile(q.shape):
            acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
            acc1 = hl.zeros([tile_m, tile_n], dtype=torch.float32)
            for tile_k in hl.tile(y.size(1)):
                acc = torch.addmm(acc, y[tile_m, tile_k], b[tile_k, tile_n])
                acc1 = torch.addmm(acc1, y[tile_m, tile_k], c[tile_k, tile_n])
            q[tile_m, tile_n] = (acc + acc1).to(q.dtype)

    def matrix(*shape: int) -> torch.Tensor:
        return torch.empty(shape, dtype=torch.float16, device=CPU_DEVICE)

    # c lies in rows, so b beside it and a beside b are copied to rows. A copy of
    # a by columns made the default persistent, which two loops cannot be.
    x, out = matrix(2000, 283)[:, :278], matrix(2000, 1572)
    a, c = matrix(1572, 278).T, matrix(278, 1572)
    bound = _bind(kernel, x, x.clone(), a, a.clone(), c, out, out.clone())
    copies = _staging_statements(bound)
    for name in "abc":
        assert f"{name} = torch.constant_pad_nd({name}, [0, 28])[:, :1572]" in copies
    bound.to_code(bound.config_spec.default_config())


def test_a_small_operand_stays_if_its_copy_cannot_help() -> None:
    b = torch.empty((1026, 4098), device=CPU_DEVICE)
    a = torch.empty((33, 1026), device=CPU_DEVICE)
    with patch_cute_mma_support(default_cute_mma_support(tcgen05_tf32=True)):
        bound = _bind(_ordinary_gemm, a, b, dot_precision="tf32")
        assert [text[0] for text in _staging_statements(bound)] == ["a", "b"]
        # No TF32 pipeline loads the columns of a, so the copy transposes them.
        columns = torch.empty((1026, 33), device=CPU_DEVICE).T
        bound = _bind(_ordinary_gemm, columns, b, dot_precision="tf32")
        assert _staging_statements(bound)[0] == (
            "a = torch.constant_pad_nd(a, [0, 30])[:, :1026]"
        )
        # Aligned columns would stay columns.
        columns = torch.empty((1026, 40), device=CPU_DEVICE).T
        b = torch.empty((1026, 130), device=CPU_DEVICE)
        assert not _staging_statements(
            _bind(_ordinary_gemm, columns, b, dot_precision="tf32")
        )
    # The large operand is written, so it keeps its rows of 2004 bytes.
    a = torch.empty((8, 50, 514), dtype=torch.bfloat16, device=CPU_DEVICE)
    b = torch.empty((8, 514, 1002), dtype=a.dtype, device=CPU_DEVICE)
    assert not _staging_statements(_bind(bmm_into, a, b, b[:, :50]))


@pytest.mark.parametrize("impl", ["auto", "universal"])
def test_a_small_operand_stays_without_a_tcgen05_mma(
    impl: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    # No tcgen05 kernel would load the copy of a: neither on a GPU without that
    # MMA nor under HELION_CUTE_MMA_IMPL=universal. It would only add a launch.
    monkeypatch.setenv("HELION_CUTE_MMA_IMPL", impl)
    on = impl != "auto"

    def batch(*shape: int) -> torch.Tensor:
        return torch.empty((5, *shape), dtype=torch.bfloat16, device=CPU_DEVICE)

    support = default_cute_mma_support(tcgen05_f16bf16=on, tcgen05_tf32=on)
    with patch_cute_mma_support(support):
        bound = _bind(bmm_into, batch(50, 514), batch(1002, 514).mT, batch(50, 1002))
        assert [text[0] for text in _staging_statements(bound)] == ["b"]
        a = torch.empty((33, 1026), device=CPU_DEVICE)
        b = torch.empty((1026, 4098), device=CPU_DEVICE)
        bound = _bind(_ordinary_gemm, a, b, dot_precision="tf32")
        assert [text[0] for text in _staging_statements(bound)] == ["b"]


def _bmm_into_both_orders(
    a: torch.Tensor, b: torch.Tensor, rows: torch.Tensor, columns: torch.Tensor
) -> None:
    for z, m, n in hl.tile(rows.shape):
        acc = hl.zeros([z, m, n], dtype=torch.float32)
        for k in hl.tile(a.size(-1)):
            acc = torch.baddbmm(acc, a[z, m, k], b[z, k, n])
        rows[z, m, n] = acc.to(rows.dtype)
        columns[z, m, n] = acc.to(columns.dtype)


def test_a_batch_stored_in_both_orders_copies_no_small_operand() -> None:
    # In z = x @ w; return z, z.mT.contiguous() the tcgen05 epilogue would store
    # a tile by rows and by columns, which it cannot do for a batch. On warp MMAs
    # the copy of a only adds its launch: 21.3 us became 23.6 on GB300.
    def batch(*shape: int) -> torch.Tensor:
        return torch.empty((5, *shape), dtype=torch.bfloat16, device=CPU_DEVICE)

    a, b = batch(19, 270), batch(270, 2742)
    for columns, copied in (
        (batch(2742, 19).mT, ["b"]),
        (batch(19, 2742), ["a", "b"]),
    ):
        bound = _bind(_bmm_into_both_orders, a, b, batch(19, 2742), columns)
        assert [text[0] for text in _staging_statements(bound)] == copied


def test_exact_fp32_operands_are_copied_for_a_small_grid() -> None:
    # The threads of an exact fp32 GEMM load one element at a time. Aligned rows
    # save them nothing if the 16x16 tiles use every SM: on GB300 the untuned
    # 1541x5141x2545 took 34.8 ms with copies of both operands, and 14.9 without.
    # 38 tiles leave most of 152 SMs idle, and those copies stay.
    a = torch.empty((302, 1754), device=CPU_DEVICE)
    b = torch.empty((29, 1754), device=CPU_DEVICE).T
    for num_sm, copied in ((152, ["a"]), (38, [])):
        with patch_target_facts(num_sm=num_sm):
            bound = _bind(_ordinary_gemm, a, b, dot_precision="ieee")
            assert [text[0] for text in _staging_statements(bound)] == copied
            code = bound.to_code(bound.config_spec.default_config())
            assert ("a = torch.constant_pad_nd(a, [0, 6])[:, :1754]" in code) is bool(
                copied
            )
            assert "_helion_stage_copy_" not in code


@pytest.mark.parametrize("heuristics", [True, False])
def test_the_number_of_sms_that_decides_a_copy_is_in_the_key(heuristics: bool) -> None:
    # 960 x 32 outputs are 120 tiles of 16 x 16. A binding for the 132 SMs of one
    # GPU copies a, and it must not serve a GPU of the same kind with 114.
    a = torch.empty((960, 1001), device=CPU_DEVICE)
    b = torch.empty((1001, 32), device=CPU_DEVICE)
    settings = {"disable_autotuner_heuristics": not heuristics}
    for num_sm, copied in ((132, ["a"]), (114, [])):
        with patch_target_facts(num_sm=num_sm):
            bound = _bind(_ordinary_gemm, a, b, dot_precision="ieee", **settings)
            assert [text[0] for text in _staging_statements(bound)] == copied
            assert "config_num_sm" in bound.env.compiler_fact_specialization_facts
    # Rows that TMA can load are not copied on any GPU.
    a, b = torch.empty((960, 1024), device=CPU_DEVICE), b[:1].expand(1024, 32).clone()
    bound = _bind(_ordinary_gemm, a, b, dot_precision="ieee", **settings)
    assert not cute_env_state(bound.env).stages_by_num_sm


def test_fp32_operands_off_tcgen05_are_copied_by_pytorch() -> None:
    # Four columns are too few for a TF32 pipeline. Untuned, 12814x179x4 takes
    # 171 us on GB300 after the copy kernel and 58 us after the copy of PyTorch.
    a = torch.empty((12814, 186), device=CPU_DEVICE)[:, :179]
    with patch_cute_mma_support(default_cute_mma_support(tcgen05_tf32=True)):
        for n, by_kernel in ((4, False), (64, True)):
            b = torch.empty((179, n), device=CPU_DEVICE)
            bound = _bind(_ordinary_gemm, a, b, dot_precision="tf32")
            code = bound.to_code(bound.config_spec.default_config())
            assert ("_helion_stage_copy_" in code) is by_kernel
            assert ("a = torch.constant_pad_nd(a, " in code) is not by_kernel


def _batch_start_gemm(a: torch.Tensor, b: torch.Tensor, out: torch.Tensor) -> None:
    for z, m, n in hl.tile([8, 197, 64], block_size=[1, None, None]):
        acc = hl.zeros([m, n], dtype=torch.float32)
        for k in hl.tile(197):
            lhs = a[z.begin, m, k]
            acc = torch.addmm(acc, lhs, b[z.begin, k, n])
        out[z.begin, m, n] = acc.to(out.dtype)


def _offset_batch_gemm(a: torch.Tensor, b: torch.Tensor, out: torch.Tensor) -> None:
    for z, m, n in hl.tile([8, 197, 64], block_size=[1, None, None]):
        acc = hl.zeros([m, n], dtype=torch.float32)
        for k in hl.tile(197):
            acc = torch.addmm(acc, a[z.begin + 1, m, k], b[z.begin, k, n])
        out[z.begin, m, n] = acc.to(out.dtype)


def test_batch_start_stages_only_plain_read_only_operands() -> None:
    storage = torch.empty((9, 197, 197), dtype=torch.bfloat16, device=CPU_DEVICE)
    a = storage[1:]
    b = torch.empty((8, 197, 64), dtype=a.dtype, device=CPU_DEVICE)
    out = torch.empty_like(b)
    bound = _bind(_batch_start_gemm, a, b, out)
    assert _staging_statements(bound) == [
        "a = torch.constant_pad_nd(a, [0, 59])[:, :, :197]"
    ]
    code = bound.to_code(bound.config_spec.default_config())
    assert "a = a_staged[:, :, :197]" in code
    assert "cute.copy(tma_atom_a," in code
    assert "cute.copy(tma_atom_b," in code

    # Reading the first eight of nine planes also preserves the batch index.
    # An offset in the kernel or an output alias still disables staging.
    assert _staging_statements(_bind(_batch_start_gemm, storage, b, out))
    assert not _staging_statements(_bind(_offset_batch_gemm, storage, b, out))
    assert not _staging_statements(_bind(_batch_start_gemm, a, b, a[:, :, :64]))


def test_only_the_unaligned_operand_is_staged() -> None:
    a = torch.empty((1024, 1025), dtype=torch.bfloat16, device=CPU_DEVICE)
    b = torch.empty((1025, 1024), dtype=torch.bfloat16, device=CPU_DEVICE)
    bound = _bind(_dot_gemm, a, b)
    # ``x`` has 2050-byte rows; ``y`` has 2048-byte rows and stays in place.
    assert _staging_statements(bound) == [
        "x = torch.constant_pad_nd(x, [0, 63])[:, :1025]"
    ]
    # The kernel is planned on this copy. The ragged rows alone would
    # leave the flat default [64, 16, 16].
    default = bound.config_spec.default_config()
    assert default.get("block_sizes") == [128, 128, 64]
    assert default.get("tcgen05_cluster_m") == 2


def test_aligned_gemm_is_left_alone() -> None:
    a = torch.empty((1024, 1024), dtype=torch.bfloat16, device=CPU_DEVICE)
    bound = _bind(_ordinary_gemm, a, a)
    assert _staging_statements(bound) == []
    assert not bound.host_function.backend_rewrote_ast


def test_written_operand_is_not_staged() -> None:
    a = torch.empty((1025, 1025), dtype=torch.bfloat16, device=CPU_DEVICE)
    out = torch.empty((1025, 1025), dtype=torch.bfloat16, device=CPU_DEVICE)
    bound = _bind(_inplace_gemm, a, a, out)
    # ``out`` is written and returned: never staged even though unaligned.
    assert _staging_statements(bound) == [
        "a = torch.constant_pad_nd(a, [0, 63])[:, :1025]",
        "b = torch.constant_pad_nd(b, [0, 63])[:, :1025]",
    ]


def test_unaligned_pointwise_inputs_skip_staging_use_analysis() -> None:
    bias = torch.empty((1025, 1025), dtype=torch.bfloat16, device=CPU_DEVICE)
    assert _needs_staging(bias) is not None
    with patch(
        "helion._compiler.cute.stage_aligned_operands._uses_are_benign"
    ) as check:
        bound = _bind(_bias_rows, bias, bias)
    check.assert_not_called()
    assert _staging_statements(bound) == []


def test_operand_written_through_an_alias_is_not_staged() -> None:
    a = torch.empty((1025, 1025), dtype=torch.bfloat16, device=CPU_DEVICE)
    b = torch.empty((1025, 1025), dtype=torch.bfloat16, device=CPU_DEVICE)
    bound = _bind(_inplace_through_alias, a, b)
    assert _staging_statements(bound) == [
        "b = torch.constant_pad_nd(b, [0, 63])[:, :1025]"
    ]


@pytest.mark.parametrize(
    "kernel,staged",
    (
        (_annotated_alias_store, ["b"]),
        # The tuple unpacking aliases both operands.
        (_tuple_alias_store, []),
        (_hl_store_into_operand, ["b"]),
        (_dict_return, ["b"]),
        (_layout_query, ["b"]),
    ),
    ids=lambda value: value.__name__ if callable(value) else "-".join(value) or "none",
)
def test_other_mentions_of_an_operand_keep_it_unstaged(kernel, staged) -> None:
    # Any mention of ``a`` beyond tile reads, metadata and the matmul operand
    # itself (an annotated or tuple alias that is stored into, an ``hl.store``
    # into it, a ``return`` of it, a layout query the copy would answer
    # differently) keeps the argument on its original tensor; an operand
    # mentioned only in those forms is still staged.
    a = torch.empty((1025, 1025), dtype=torch.bfloat16, device=CPU_DEVICE)
    b = torch.empty((1025, 1025), dtype=torch.bfloat16, device=CPU_DEVICE)
    bound = _bind(kernel, a, b)
    assert _staging_statements(bound) == [
        f"{name} = torch.constant_pad_nd({name}, [0, 63])[:, :1025]" for name in staged
    ]


def test_operands_behind_merging_views_are_not_staged() -> None:
    a = torch.empty((1025, 1025), dtype=torch.bfloat16, device=CPU_DEVICE)
    b = torch.empty((1025, 1025), dtype=torch.bfloat16, device=CPU_DEVICE)
    bound = _bind(_merged_view_operands, a, b)
    assert _staging_statements(bound) == []


def test_setting_disables_the_pass() -> None:
    a = torch.empty((1025, 1025), dtype=torch.bfloat16, device=CPU_DEVICE)
    bound = _bind(_ordinary_gemm, a, a, cute_stage_unaligned_operands=False)
    assert _staging_statements(bound) == []
    assert "cute_stage_unaligned_operands=False" in bound.format_kernel_decorator(
        bound.config_spec.default_config(), bound.settings
    )


def test_misaligned_bound_base_is_staged_and_cache_separated() -> None:
    # A 16-byte-stride slice starting 2 bytes off a 16-byte boundary
    # (storage[:, 1:1025]) has aligned static strides (1032, 1) and a zero
    # fake storage offset, so only the concrete bound pointer reveals the
    # misalignment. Staging must activate for the misaligned view, stay off
    # for the aligned view of the identical shape/strides, and separate both
    # bindings in the kernel cache in either call order.
    storage = torch.empty((256, 1032), dtype=torch.bfloat16, device=CPU_DEVICE)
    a_aligned = storage[:, :1024]
    a_misaligned = storage[:, 1:1025]
    b = torch.empty((1024, 256), dtype=torch.bfloat16, device=CPU_DEVICE)
    assert a_aligned.data_ptr() % 16 == 0
    assert a_misaligned.data_ptr() % 16 == 2
    assert a_aligned.shape == a_misaligned.shape
    assert a_aligned.stride() == a_misaligned.stride()

    # Misaligned-base K-major A beside N-major B is handled directly in
    # hardware by the boundary-masked ``tma_shifted`` prologue (no DRAM copy)
    # while remaining cache-separated from the aligned view in either order.
    bound_mis_a = _bind(_ordinary_gemm, a_misaligned, b)
    assert not _staging_statements(bound_mis_a, precopies=("a",))
    assert bound_mis_a.config_spec.tcgen05.prologue_raw_mode == "tma_shifted"
    ka1 = helion.kernel(_ordinary_gemm, backend="cute", static_shapes=True)
    ba1_al = ka1.bind((a_aligned, b))
    ba1_mis = ka1.bind((a_misaligned, b))
    assert ba1_al is not ba1_mis
    assert ba1_al.config_spec.tcgen05.prologue_active is False
    assert ba1_mis.config_spec.tcgen05.prologue_raw_mode == "tma_shifted"

    # Misaligned-base B has no shifted-TMA path: staging activates for the
    # misaligned view, stays off for the aligned view of identical shape/strides,
    # and separates both bindings in the kernel cache in either call order.
    a_al = torch.empty((256, 1024), dtype=torch.bfloat16, device=CPU_DEVICE)
    b_storage = torch.empty((1024, 264), dtype=torch.bfloat16, device=CPU_DEVICE)
    b_aligned = b_storage[:, :256]
    b_misaligned = b_storage[:, 1:257]
    assert b_aligned.data_ptr() % 16 == 0
    assert b_misaligned.data_ptr() % 16 == 2
    assert b_aligned.shape == b_misaligned.shape
    assert b_aligned.stride() == b_misaligned.stride()

    bound_mis = _bind(_ordinary_gemm, a_al, b_misaligned)
    assert _staging_statements(bound_mis) == [
        "b = torch.constant_pad_nd(b, [0, 64])[:, :256]"
    ]
    code_mis = bound_mis.to_code(bound_mis.config_spec.default_config())
    assert "_helion_stage_copy_0_" in code_mis
    assert "constant_pad_nd" not in code_mis
    assert "if sc_col + sc_j <" not in code_mis

    # Both binding orders on the same kernel must produce distinct bindings.
    k1 = helion.kernel(_ordinary_gemm, backend="cute", static_shapes=True)
    b1_al = k1.bind((a_al, b_aligned))
    b1_mis = k1.bind((a_al, b_misaligned))
    assert b1_al is not b1_mis
    assert _staging_statements(b1_al) == []
    assert _staging_statements(b1_mis) == [
        "b = torch.constant_pad_nd(b, [0, 64])[:, :256]"
    ]

    k2 = helion.kernel(_ordinary_gemm, backend="cute", static_shapes=True)
    b2_mis = k2.bind((a_al, b_misaligned))
    b2_al = k2.bind((a_al, b_aligned))
    assert b2_mis is not b2_al
    assert _staging_statements(b2_mis) == [
        "b = torch.constant_pad_nd(b, [0, 64])[:, :256]"
    ]
    assert _staging_statements(b2_al) == []


def test_small_inner_stride_copy_kernel_admitted_and_large_stride_rejected() -> None:
    # Inner strides up to 16 bytes (1..8 for bf16) emit the generated copy
    # kernel with ``sc_col * S`` / ``sc_j * S`` addressing; larger inner
    # strides (e.g. stride 9 = 18 bytes) fall back to ``constant_pad_nd``.
    b = torch.empty((1024, 512), dtype=torch.bfloat16, device=CPU_DEVICE)
    for inner_stride in (2, 3, 4, 8):
        storage = torch.empty(
            (512, 1024 * inner_stride), dtype=torch.bfloat16, device=CPU_DEVICE
        )
        a = storage[:, ::inner_stride]
        bound = _bind(_ordinary_gemm, a, b)
        code = bound.to_code(bound.config_spec.default_config())
        assert "_helion_stage_copy_0_" in code
        assert "constant_pad_nd" not in code
        assert f"sc_col * {inner_stride}" in code
        assert f"sc_j * {inner_stride}" in code

    storage_big = torch.empty((512, 1024 * 9), dtype=torch.bfloat16, device=CPU_DEVICE)
    a_big = storage_big[:, ::9]
    bound_big = _bind(_ordinary_gemm, a_big, b)
    code_big = bound_big.to_code(bound_big.config_spec.default_config())
    assert "_helion_stage_copy_0_" not in code_big
    assert "constant_pad_nd" in code_big


def _gemm_with_mutable_arg(
    a: torch.Tensor, b: torch.Tensor, other: torch.Tensor
) -> torch.Tensor:
    other.fill_(1)
    m, k = a.size()
    _, n = b.size()
    out = torch.empty((m, n), dtype=a.dtype, device=a.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
        out[tile_m, tile_n] = acc.to(out.dtype)
    return out


def _gemm_with_mutable_container_arg(
    a: torch.Tensor, b: torch.Tensor, others: list[torch.Tensor]
) -> torch.Tensor:
    others[0].fill_(1)
    m, k = a.size()
    _, n = b.size()
    out = torch.empty((m, n), dtype=a.dtype, device=a.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
        out[tile_m, tile_n] = acc.to(out.dtype)
    return out


_GLOBAL_WRITE_TARGET: torch.Tensor | None = None
_GLOBAL_WRITE_LIST: list[torch.Tensor] = []
_GLOBAL_WRITE_STATE = sys.modules[__name__]


def _gemm_with_global_write(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    assert _GLOBAL_WRITE_TARGET is not None
    _GLOBAL_WRITE_TARGET.fill_(1)
    m, k = x.size()
    _, n = y.size()
    out = torch.empty((m, n), dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], y[tile_k, tile_n])
        out[tile_m, tile_n] = acc.to(out.dtype)
    return out


def _gemm_with_global_list_write(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    _GLOBAL_WRITE_LIST[0].fill_(1)
    m, k = x.size()
    _, n = y.size()
    out = torch.empty((m, n), dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], y[tile_k, tile_n])
        out[tile_m, tile_n] = acc.to(out.dtype)
    return out


def _gemm_with_module_attr_write(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    _GLOBAL_WRITE_STATE._GLOBAL_WRITE_TARGET.fill_(1)
    m, k = x.size()
    _, n = y.size()
    out = torch.empty((m, n), dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], y[tile_k, tile_n])
        out[tile_m, tile_n] = acc.to(out.dtype)
    return out


def test_overlapping_mutable_argument_disables_staging() -> None:
    # A host-body write through another argument (direct or inside a container)
    # sharing ``a``'s storage must not be hidden behind a staging copy inserted
    # at ``host.body[:0]``; when ``other`` is disjoint, staging activates and
    # registers the alias guard so a later overlapping call with identical
    # shape, strides, and 32-byte pointer residue misses the cache and stays
    # unstaged (and vice versa).
    storage = torch.empty((512, 1032), dtype=torch.bfloat16, device=CPU_DEVICE)
    a = storage[:, 1:1025]
    b = torch.empty((1024, 512), dtype=torch.bfloat16, device=CPU_DEVICE)
    alias = a.view_as(a)
    disjoint_storage = torch.empty((512, 1048), dtype=torch.bfloat16, device=CPU_DEVICE)
    # Match alias's exact 32-byte pointer residue and (1032, 1) stride so only
    # the alias guard separates the two bindings.
    residue_delta = ((alias.data_ptr() - disjoint_storage.data_ptr()) % 32) // 2
    disjoint = disjoint_storage.as_strided((512, 1024), (1032, 1), residue_delta)
    assert disjoint.shape == alias.shape
    assert disjoint.stride() == alias.stride()
    assert disjoint.data_ptr() % 32 == alias.data_ptr() % 32

    k1 = helion.kernel(_gemm_with_mutable_arg, backend="cute", static_shapes=True)
    b_disjoint = k1.bind((a, b, disjoint))
    assert _staging_statements(b_disjoint) == [
        "a = torch.constant_pad_nd(a, [0, 64])[:, :1024]"
    ]
    b_alias = k1.bind((a, b, alias))
    assert b_alias is not b_disjoint
    assert _staging_statements(b_alias) == []

    k2 = helion.kernel(_gemm_with_mutable_arg, backend="cute", static_shapes=True)
    b2_alias = k2.bind((a, b, alias))
    assert _staging_statements(b2_alias) == []
    b2_disjoint = k2.bind((a, b, disjoint))
    assert b2_disjoint is not b2_alias
    assert _staging_statements(b2_disjoint) == [
        "a = torch.constant_pad_nd(a, [0, 64])[:, :1024]"
    ]

    kc = helion.kernel(
        _gemm_with_mutable_container_arg, backend="cute", static_shapes=True
    )
    bc_disjoint = kc.bind((a, b, [disjoint]))
    assert _staging_statements(bc_disjoint) == [
        "a = torch.constant_pad_nd(a, [0, 64])[:, :1024]"
    ]
    bc_alias = kc.bind((a, b, [alias]))
    assert bc_alias is not bc_disjoint
    assert _staging_statements(bc_alias) == []

    # Same tensor object passed directly as ``a`` and inside a mutable container
    # (``others=[a]``) on the stride-staging path must also refuse staging.
    odd_a = torch.empty((512, 513), dtype=torch.bfloat16, device=CPU_DEVICE)
    odd_b = torch.empty((513, 512), dtype=torch.bfloat16, device=CPU_DEVICE)
    bc_same = kc.bind((odd_a, odd_b, [odd_a]))
    assert _staging_statements(bc_same) == []

    # A host-body write through a bare global, global container, or
    # module-attribute tensor referencing a staged operand's storage must also
    # disable staging (globals sit outside env.input_sources).
    global _GLOBAL_WRITE_TARGET
    _GLOBAL_WRITE_TARGET = a
    _GLOBAL_WRITE_LIST[:] = [a]
    try:
        kc_global = helion.kernel(
            _gemm_with_global_write, backend="cute", static_shapes=True
        )
        assert _staging_statements(kc_global.bind((a, b))) == []
        kc_list = helion.kernel(
            _gemm_with_global_list_write, backend="cute", static_shapes=True
        )
        assert _staging_statements(kc_list.bind((a, b))) == []
    finally:
        _GLOBAL_WRITE_TARGET = None
        _GLOBAL_WRITE_LIST.clear()


def _reset_global_buffer() -> None:
    assert _GLOBAL_WRITE_TARGET is not None
    _GLOBAL_WRITE_TARGET.fill_(1)


def _touch_host_helper(t: torch.Tensor) -> None:
    t.fill_(1)


def _gemm_with_callable_arg(
    x: torch.Tensor, y: torch.Tensor, mutate: object
) -> torch.Tensor:
    mutate()  # type: ignore[operator]
    m, k = x.size()
    _, n = y.size()
    out = torch.empty((m, n), dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], y[tile_k, tile_n])
        out[tile_m, tile_n] = acc.to(out.dtype)
    return out


def _gemm_with_global_helper(
    x: torch.Tensor, y: torch.Tensor, other: torch.Tensor
) -> torch.Tensor:
    _touch_host_helper(other)
    m, k = x.size()
    _, n = y.size()
    out = torch.empty((m, n), dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], y[tile_k, tile_n])
        out[tile_m, tile_n] = acc.to(out.dtype)
    return out


def _gemm_with_global_reset(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    _reset_global_buffer()
    m, k = x.size()
    _, n = y.size()
    out = torch.empty((m, n), dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], y[tile_k, tile_n])
        out[tile_m, tile_n] = acc.to(out.dtype)
    return out


def _gemm_with_aliased_callable_arg(
    x: torch.Tensor, y: torch.Tensor, mutate: object
) -> torch.Tensor:
    cb = mutate
    cb.__call__()  # type: ignore[operator]
    m, k = x.size()
    _, n = y.size()
    out = torch.empty((m, n), dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], y[tile_k, tile_n])
        out[tile_m, tile_n] = acc.to(out.dtype)
    return out


_GLOBAL_SHAPE_LIST = [512, 512]
_GLOBAL_SHAPE_DICT = {"m": 512, "n": 512}


def _gemm_reading_global_list_and_dict(
    x: torch.Tensor, y: torch.Tensor
) -> torch.Tensor:
    m = _GLOBAL_SHAPE_DICT["m"]
    k = x.size(1)
    n = _GLOBAL_SHAPE_LIST[1]
    out = torch.empty(_GLOBAL_SHAPE_LIST, dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], y[tile_k, tile_n])
        out[tile_m, tile_n] = acc.to(out.dtype)
    return out


def _gemm_with_container_slot_callable(
    x: torch.Tensor, y: torch.Tensor, mutate: object
) -> torch.Tensor:
    cb: list[object] = [None]
    cb[0] = mutate
    cb[0].__call__()  # type: ignore[operator]
    m, k = x.size()
    _, n = y.size()
    out = torch.empty((m, n), dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], y[tile_k, tile_n])
        out[tile_m, tile_n] = acc.to(out.dtype)
    return out


def _gemm_with_rebound_tensor_param_callable(
    x: torch.Tensor, y: torch.Tensor, other: object, mutate: object
) -> torch.Tensor:
    other = mutate
    other.__call__()  # type: ignore[operator]
    m, k = x.size()
    _, n = y.size()
    out = torch.empty((m, n), dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], y[tile_k, tile_n])
        out[tile_m, tile_n] = acc.to(out.dtype)
    return out


def _gemm_with_builtin_key_callable(
    x: torch.Tensor, y: torch.Tensor, mutate: object
) -> torch.Tensor:
    _ = sorted([1, 2], key=mutate)  # type: ignore[arg-type]
    m, k = x.size()
    _, n = y.size()
    out = torch.empty((m, n), dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], y[tile_k, tile_n])
        out[tile_m, tile_n] = acc.to(out.dtype)
    return out


def _gemm_with_scalar_and_dtype_params(
    x: torch.Tensor, y: torch.Tensor, group: int, out_dtype: torch.dtype
) -> torch.Tensor:
    m, k = x.size()
    _, n = y.size()
    assert k >= group
    out = torch.empty((m, n), dtype=out_dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], y[tile_k, tile_n])
        out[tile_m, tile_n] = acc.to(out.dtype)
    return out


_NONE_MODULE_CALLEE: object = None


def _gemm_with_none_module_callee(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    _ = _NONE_MODULE_CALLEE()  # type: ignore[operator]
    m, k = x.size()
    _, n = y.size()
    out = torch.empty((m, n), dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], y[tile_k, tile_n])
        out[tile_m, tile_n] = acc.to(out.dtype)
    return out


def test_global_attr_cycle_and_unchecked_host_calls_disable_staging() -> None:
    storage = torch.empty((512, 1032), dtype=torch.bfloat16, device=CPU_DEVICE)
    a = storage[:, 1:1025]
    b = torch.empty((1024, 512), dtype=torch.bfloat16, device=CPU_DEVICE)
    disjoint = torch.empty((512, 1024), dtype=torch.bfloat16, device=CPU_DEVICE)

    # A callable argument closing over ``a`` mutates ``a`` before the GEMM
    # (directly or via a local alias ``cb = mutate; cb.__call__()``).
    def _mutate() -> None:
        a.fill_(1)

    def _mutate_key(v: int) -> int:
        a.fill_(1)
        return v

    k_cb = helion.kernel(_gemm_with_callable_arg, backend="cute", static_shapes=True)
    assert _staging_statements(k_cb.bind((a, b, _mutate))) == []
    k_cb_alias = helion.kernel(
        _gemm_with_aliased_callable_arg, backend="cute", static_shapes=True
    )
    assert _staging_statements(k_cb_alias.bind((a, b, _mutate))) == []
    k_cb_slot = helion.kernel(
        _gemm_with_container_slot_callable, backend="cute", static_shapes=True
    )
    assert _staging_statements(k_cb_slot.bind((a, b, _mutate))) == []
    k_cb_rebind = helion.kernel(
        _gemm_with_rebound_tensor_param_callable, backend="cute", static_shapes=True
    )
    assert _staging_statements(k_cb_rebind.bind((a, b, disjoint, _mutate))) == []
    k_cb_key = helion.kernel(
        _gemm_with_builtin_key_callable, backend="cute", static_shapes=True
    )
    assert _staging_statements(k_cb_key.bind((a, b, _mutate_key))) == []

    # Reading unhashable pure-data global containers (list / dict) in host
    # code must bind and stage cleanly without TypeError: unhashable type.
    # Use a misaligned-base B (no shifted-TMA path) so host staging runs.
    a_al_gd = torch.empty((256, 1024), dtype=torch.bfloat16, device=CPU_DEVICE)
    b_mis_gd = torch.empty((1024, 264), dtype=torch.bfloat16, device=CPU_DEVICE)[
        :, 1:257
    ]
    k_gdata = helion.kernel(
        _gemm_reading_global_list_and_dict, backend="cute", static_shapes=True
    )
    assert _staging_statements(k_gdata.bind((a_al_gd, b_mis_gd))) == [
        "y = torch.constant_pad_nd(y, [0, 64])[:, :256]"
    ]

    # Scalar (SymInt/int) and torch.dtype parameters read in host code must
    # keep staging enabled on stride-staged operands.
    odd_a = torch.empty((512, 513), dtype=torch.bfloat16, device=CPU_DEVICE)
    odd_b = torch.empty((513, 512), dtype=torch.bfloat16, device=CPU_DEVICE)
    k_meta = helion.kernel(
        _gemm_with_scalar_and_dtype_params, backend="cute", static_shapes=True
    )
    assert _staging_statements(k_meta.bind((odd_a, odd_b, 1, torch.bfloat16))) == [
        "x = torch.constant_pad_nd(x, [0, 63])[:, :513]"
    ]

    # A global Python helper called on the host must also disable staging
    # (even when passed a disjoint tensor or zero args).
    k_helper = helion.kernel(
        _gemm_with_global_helper, backend="cute", static_shapes=True
    )
    assert _staging_statements(k_helper.bind((a, b, disjoint))) == []

    global _GLOBAL_WRITE_TARGET, _NONE_MODULE_CALLEE
    _GLOBAL_WRITE_TARGET = a
    # Bound tensor method ``a.numel`` has ``__module__ is None``: the guard
    # must decline cleanly without crashing on ``None.split``.
    _NONE_MODULE_CALLEE = a.numel
    try:
        for fn, guard in (
            (_gemm_with_module_attr_write, _has_non_benign_global_tensor),
            (_gemm_with_global_reset, _has_unchecked_host_call),
            (_gemm_with_none_module_callee, _has_unchecked_host_call),
        ):
            mod_ast = ast.parse(inspect.getsource(fn))
            fn_def = mod_ast.body[0]
            assert isinstance(fn_def, ast.FunctionDef)
            fake_host = type(
                "_FakeHost",
                (),
                {
                    "body": fn_def.body,
                    "fn": fn,
                    "params": type("_P", (), {"arguments": {}})(),
                },
            )()
            assert guard(fake_host, {"x", "y"})  # type: ignore[arg-type]
        # Cyclic global containers must not cause RecursionError.
        cyc: list[object] = []
        cyc.append(cyc)
        cyc_leaves: list[torch.Tensor] = []
        _collect_tensor_leaves(cyc, cyc_leaves)
        assert cyc_leaves == []
    finally:
        _GLOBAL_WRITE_TARGET = None
        _NONE_MODULE_CALLEE = None


def _x_transposed_args(m: int, n: int) -> tuple[torch.Tensor, ...]:
    # ``x.T`` of a [512, m] activation: M-contiguous A with 2 * m-byte K rows.
    x = torch.empty((512, m), dtype=torch.bfloat16, device=CPU_DEVICE)
    b = torch.empty((512, n), dtype=torch.bfloat16, device=CPU_DEVICE)
    residual = torch.empty((m, n), dtype=torch.float32, device=CPU_DEVICE)
    return x.T, b, residual


def test_narrow_gemm_copies_an_m_major_a_with_cp_async() -> None:
    # 2036-byte K rows: no TensorMap can address A. Up to N=256 the epilogue
    # warps copy it with cp.async in the kernel instead of the host staging a
    # transposing copy:
    #     cute.copy(tcgen05_cpa_0_0_tc, tcgen05_cpa_0_0_g[None, None, None, k],
    #               tcgen05_cpa_0_0_s[None, None, None, tcgen05_cpa_state.index],
    #               pred=tcgen05_cpa_0_0_p)
    #     cute.arch.cp_async_mbarrier_arrive_noinc(tcgen05_cpa_full + ...)
    bound = _bind(residual_gemm, *_x_transposed_args(1018, 128))
    assert _staging_statements(bound) == []
    assert bound.config_spec.tcgen05.cp_async_a_provable
    config = bound.config_spec.default_config()
    # 4 paired tiles would leave most of 148 SMs idle: 128-row tiles.
    assert config.config["block_sizes"] == [128, 128, 64]
    assert config.config["pid_type"] == "flat"
    code = bound.to_code(config)
    assert "constant_pad_nd" not in code
    assert "'a_cp_async': True" in code
    assert "tma_atom_a" not in code
    # The copies write the stage through the generic proxy, the UMMA reads it
    # through the async proxy: the MMA warp fences after its wait.
    wait = code.index("cute.arch.mbarrier_wait(tcgen05_cpa_full")
    assert code[wait:].split("\n", 2)[1].strip() == (
        "cute.arch.fence_view_async_shared()"
    )
    # Rows k % 4 == 0 start 16-byte aligned, k % 4 == 2 8-byte aligned, the
    # odd rows 4-byte aligned: one copy width per row class.
    for bits in (128, 64, 32):
        assert f"num_bits_per_copy={bits}" in code
    # one arrive ahead of the K loop per stage, one refill in it
    assert (
        code.count("cp_async_mbarrier_arrive_noinc")
        == 1 + config.config["tcgen05_ab_stages"]
    )


def _batched_m_major_args(
    batch: int, m: int, n: int, k: int, batch_stride: int | None = None
) -> tuple[torch.Tensor, ...]:
    # ``x.transpose(1, 2)`` of [batch, k, m] storage: an M-major A whose K rows
    # are 2 * m bytes apart (attention's ``attn.transpose(1, 2) @ grad``).
    stride = m * k if batch_stride is None else batch_stride
    x = torch.empty(batch * stride, dtype=torch.bfloat16, device=CPU_DEVICE)
    a = x.as_strided((batch, m, k), (stride, 1, m))
    b = torch.empty((batch, k, n), dtype=torch.bfloat16, device=CPU_DEVICE)
    out = torch.empty((batch, m, n), dtype=torch.bfloat16, device=CPU_DEVICE)
    return a, b, out


def test_batched_gemm_copies_an_m_major_a_with_cp_async() -> None:
    # bf16 [8, 196, 196] @ [8, 196, 64] with 392-byte K rows (8 mod 16): no
    # TensorMap addresses A. The host left it in place (no transposing copy);
    # the epilogue warps copy each tile's matrix, the base moved by the batch
    # index:
    #     tcgen05_cpa_a = cute.make_tensor(cute.make_ptr(cutlass.BFloat16,
    #         (a.iterator + cutlass.Int64(cutlass.Int32(indices_0))
    #          * cutlass.Int64(38416)).toint(), ...), ...)
    bound = _bind(bmm_into, *_batched_m_major_args(8, 196, 64, 196))
    assert _staging_statements(bound) == []
    assert bound.config_spec.tcgen05.cp_async_a_provable
    config = bound.config_spec.default_config()
    # 8 matrices of two 128-row tiles (16 paired 256-row tiles would leave
    # most SMs idle), N = 64 wide; the short K loop keeps 64 of its 196 rows
    # in flight: four 16-deep k-blocks (``_cp_async_a_default``)
    assert config.config["block_sizes"] == [1, 128, 64, 16]
    assert config.config["pid_type"] == "flat"
    assert config.config["tcgen05_ab_stages"] == 4
    code = bound.to_code(config)
    assert "constant_pad_nd" not in code
    assert "'a_cp_async': True" in code
    assert "tma_atom_a" not in code
    assert "(a.iterator + cutlass.Int64(cutlass.Int32(indices_0)) * " in code
    assert "cutlass.Int64(38416)).toint()" in code
    # Rows k % 2 == 0 start 16-byte aligned, the odd rows 8-byte aligned.
    for bits in (128, 64):
        assert f"num_bits_per_copy={bits}" in code
    # K = 196 = 12 * 16 + 4: each class holds 98 K rows, so every issue
    # predicates its k-block's 8 class rows on them (the last k-block's rows
    # past K are zero-filled):
    #     tcgen05_cpa_0_1_pk[0, _tcgen05_cpa_m, _tcgen05_cpa_k] = (
    #         tcgen05_cpa_0_1_p[0, _tcgen05_cpa_m, 0]
    #         and (tcgen05_tma_k_tile + cutlass.Int32(4)) * cutlass.Int32(8)
    #         + tcgen05_cpa_0_1_c[0, _tcgen05_cpa_m, _tcgen05_cpa_k][1]
    #         < cutlass.Int32(98))
    assert "(tcgen05_tma_k_tile + cutlass.Int32(4)) * cutlass.Int32(8) + " in code
    assert "< cutlass.Int32(98)" in code
    assert "pred=tcgen05_cpa_0_0_pk)" in code
    # four k-blocks ahead of the K loop, one refill in it
    assert code.count("cp_async_mbarrier_arrive_noinc") == 1 + 4


@pytest.mark.parametrize(
    ("k", "block_k", "ab_stages"),
    # a quarter of the K loop in flight, at least 64 rows; the 128-row
    # tile's deepest ring (4 stages of 64) holds under half of K = 1024
    ((196, 16, 4), (512, 64, 2), (1024, 64, 4)),
)
def test_short_k_loops_keep_a_quarter_of_k_in_flight(
    k: int, block_k: int, ab_stages: int
) -> None:
    bound = _bind(bmm_into, *_batched_m_major_args(8, 196, 64, k))
    config = bound.config_spec.default_config().config
    assert config["block_sizes"] == [1, 128, 64, block_k]
    assert config["tcgen05_ab_stages"] == ab_stages


def test_period_four_rows_take_32_deep_k_blocks_at_least() -> None:
    # 4084-byte K rows (4 mod 16): four row classes, 16-, 4-, 8- and 4-byte
    # copies. A 16-deep k-block gives each class 4 rows, under the 16-byte
    # copy's 8 thread rows, so the shallowest depth is 32: the short K loop's
    # default keeps its 64 rows in two 32-deep k-blocks, and a 16-deep sample
    # is projected to 32.
    x = torch.empty((192, 2042), dtype=torch.bfloat16, device=CPU_DEVICE)
    b = torch.empty((192, 128), dtype=torch.bfloat16, device=CPU_DEVICE)
    residual = torch.empty((2042, 128), dtype=torch.float32, device=CPU_DEVICE)
    bound = _bind(residual_gemm, x.T, b, residual)
    spec = bound.config_spec
    assert spec.tcgen05.cp_async_a_provable
    assert spec.tcgen05.cp_async_a_min_block_k == 32
    config = spec.default_config().config
    assert config["block_sizes"] == [128, 128, 32]
    assert config["tcgen05_ab_stages"] == 2
    assert "num_bits_per_copy=32" in bound.to_code(helion.Config(**config))
    values = {**config, "block_sizes": [128, 128, 16]}
    spec.normalize(values, _fix_invalid=True)
    assert values["block_sizes"] == [128, 128, 32]
    with pytest.raises(helion.exc.InvalidConfig, match="cp.async producer"):
        bound.to_code(helion.Config(**{**config, "block_sizes": [128, 128, 16]}))


def test_period_four_rows_under_32_deep_k_stay_staged() -> None:
    # K = 24 over 32772-byte K rows (4 mod 16): no depth fits (16 under the
    # 32-deep minimum, 32 and 64 past K with no K tail beyond a first
    # k-block), so the host stages A and the default config renders.
    x = torch.empty((24, 16386), dtype=torch.bfloat16, device=CPU_DEVICE)
    w = torch.empty((24, 64), dtype=torch.bfloat16, device=CPU_DEVICE)
    out = torch.empty((16386, 64), dtype=torch.bfloat16, device=CPU_DEVICE)
    bound = _bind(gemm_into, x.T, w, out)
    assert not bound.config_spec.tcgen05.cp_async_a_provable
    assert _staging_statements(bound)
    code = bound.to_code(bound.config_spec.default_config())
    assert "'a_cp_async': True" not in code


def test_cp_async_a_copies_16_and_32_deep_k_blocks() -> None:
    # The producer copies 16-, 32- or 64-deep k-blocks: a 16-deep one splits
    # into two classes of 8 rows (``(128, 8)`` class tiles), K = 196 into 13
    # k-blocks whose class rows run to 98.
    bound = _bind(bmm_into, *_batched_m_major_args(8, 196, 64, 196))
    default = bound.config_spec.default_config().config
    for bk, rows in ((16, 8), (32, 16)):
        config = helion.Config(
            **{**default, "block_sizes": [1, 256, 64, bk], "tcgen05_ab_stages": 4}
        )
        code = bound.to_code(config)
        assert "'a_cp_async': True" in code
        assert f"(128, {rows}), (tile_offset_1 // cutlass.Int32(128)" in code
        assert f"* cutlass.Int32({rows}) + tcgen05_cpa_0_1_c" in code
    # A sample's depth stays where the producer copies it and K admits it,
    # else the deepest within it (8 -> 16, 128 -> 64).
    for sampled, kept in ((16, 16), (32, 32), (8, 16), (128, 64)):
        values = {**default, "block_sizes": [1, 128, 64, sampled]}
        bound.config_spec.normalize(values, _fix_invalid=True)
        assert values["block_sizes"][3] == kept


def test_batched_a_off_a_16_byte_matrix_stride_is_staged() -> None:
    # Matrices 38420 elements apart (76840 bytes, 8 mod 16): the copies'
    # 16-byte rows of one matrix would be 8-byte rows of the next, so the
    # host stages A as before.
    args = _batched_m_major_args(8, 196, 64, 196, batch_stride=38420)
    bound = _bind(bmm_into, *args)
    assert _staging_statements(bound) == [
        "a = torch.constant_pad_nd(a, [0, 60])[:, :, :196]"
    ]
    assert not bound.config_spec.tcgen05.cp_async_a_provable


def test_k_tail_zero_fills_the_last_k_block_of_an_m_major_a() -> None:
    # ``x.T`` of a [1000, 1018] activation: K = 1000 = 15 * 64 + 40, rows in
    # classes of four (16 class rows a k-block, 250 a class); the copies of
    # k-block 15 keep its first 10 class rows and zero-fill the other 6.
    x = torch.empty((1000, 1018), dtype=torch.bfloat16, device=CPU_DEVICE)
    b = torch.empty((1000, 128), dtype=torch.bfloat16, device=CPU_DEVICE)
    residual = torch.empty((1018, 128), dtype=torch.float32, device=CPU_DEVICE)
    bound = _bind(residual_gemm, x.T, b, residual)
    assert _staging_statements(bound) == []
    assert bound.config_spec.tcgen05.cp_async_a_provable
    config = bound.config_spec.default_config()
    code = bound.to_code(config)
    assert "* cutlass.Int32(16) + tcgen05_cpa_0_3_c" in code
    assert "< cutlass.Int32(250)" in code
    stages = config.config["tcgen05_ab_stages"]
    assert code.count("cp_async_mbarrier_arrive_noinc") == 1 + min(stages, 16)


def test_cp_async_a_pairs_m_subtiles_on_one_b_stage() -> None:
    bound = _bind(residual_gemm, *_x_transposed_args(1018, 128))
    config = helion.Config(
        **{
            **bound.config_spec.default_config().config,
            "block_sizes": [256, 128, 64],
            "tcgen05_ab_stages": 4,
        }
    )
    code = bound.to_code(config)
    # Both 128-row subtiles' UMMAs read the stage's B, the second through a
    # fragment of its own, in one statement (no CTA barrier between them):
    #     if tcgen05_exec_active:
    #         for _tcgen05_kblk_idx in range(...):
    #             cute.gemm(tiled_mma, acc_frag, [tcgen05_tCrA[...]],
    #                       [tcgen05_tCrB[...]], acc_frag)
    #         for _tcgen05_kblk_idx in range(...):
    #             cute.gemm(tcgen05_msub_tiled_mma, tcgen05_msub_acc_frag,
    #                       [tcgen05_msub_tCrA[...]], [tcgen05_msub_tCrB[...]], ...)
    assert "tcgen05_msub_tCrB = tiled_mma.make_fragment_B(sB)" in code
    loop_start = code.index("for tile_offset_2 in")
    loop = code[
        loop_start : code.index("tcgen05_acc_pipeline.producer_commit", loop_start)
    ]
    assert "tcgen05_msub_tCrB[" in loop
    assert "sync_threads" not in loop
    # The epilogue drains each subtile at its own rows.
    assert "for _tcgen05_msub in cutlass.range(2, unroll_full=True):" in code
    assert (
        "tcgen05_full_tile = tile_offset_0 + cutlass.Int32(_tcgen05_msub) * "
        "cutlass.Int32(128) + cutlass.Int32(128) <= 1018"
    ) in code


def test_cp_async_a_second_subtile_starts_past_a_short_output() -> None:
    bound = _bind(residual_gemm, *_x_transposed_args(100, 128))
    config = helion.Config(
        **{
            **bound.config_spec.default_config().config,
            "block_sizes": [256, 128, 64],
            "tcgen05_ab_stages": 4,
        }
    )
    code = bound.to_code(config)
    # Rows 128 to 255 hold no output. Static extents of 100 rows make one tile
    # of 128 whose stride is zero, so the second subtile passed for rows 0 to
    # 127 and stored rows 128 to 227:
    #     cute.local_tile(cute.make_identity_tensor((100, 128)), (128, 128), (1, 0))
    # Its coordinates come from both halves of the tile and are compared with
    # the 100 rows. An extent of cutlass.Int32(100) has stride zero as well with
    # CuTe DSL 4.9.0.
    assert "for _tcgen05_msub in cutlass.range(2, unroll_full=True):" in code
    assert "cute.make_identity_tensor((256, 128))" in code
    assert "cute.elem_less(_coord, (100, 128))" in code
    assert "make_identity_tensor((cutlass.Int32(100)" not in code


@pytest.mark.parametrize(("m", "block_m"), ((100, 128), (126, 128), (130, 256)))
def test_cp_async_a_default_pairs_subtiles_only_past_128_rows(
    m: int, block_m: int
) -> None:
    bound = _bind(bmm_into, *_batched_m_major_args(300, m, 64, 512))
    config = bound.config_spec.default_config()
    assert config.config["block_sizes"][:2] == [1, block_m]
    assert "'a_cp_async': True" in bound.to_code(config)


def test_cp_async_a_needs_a_16_byte_aligned_bound_base() -> None:
    # ``x[:, 1:1019].T`` starts 2 bytes into ``x``: the producer's 16-byte
    # copies cannot address it, so the host stages A as before (the fake
    # tensor's storage offset is zero; the bound pointer decides).
    x = torch.empty((512, 1020), dtype=torch.bfloat16, device=CPU_DEVICE)
    _, b, residual = _x_transposed_args(1018, 128)
    bound = _bind(residual_gemm, x[:, 1:1019].T, b, residual)
    assert _staging_statements(bound) == [
        "a = torch.constant_pad_nd(a, [0, 64])[:, :512]"
    ]
    assert not bound.config_spec.tcgen05.cp_async_a_provable


def test_cp_async_a_runs_beside_an_output_no_tensormap_addresses() -> None:
    # 520-byte output rows: the output takes the SIMT store, A still the
    # cp.async producer (the scalar producers ran this 0.54 ms -> 47 ms).
    a, b, _ = _x_transposed_args(1018, 128)
    out = torch.empty((1018, 130), dtype=torch.float32, device=CPU_DEVICE)[:, :128]
    bound = _bind(gemm_into, a, b, out)
    assert _staging_statements(bound) == []
    assert bound.config_spec.tcgen05.cp_async_a_provable
    config = bound.config_spec.default_config()
    assert config.config["block_sizes"] == [128, 128, 64]
    assert "'a_cp_async': True" in bound.to_code(config)


def test_cp_async_a_keeps_128_row_tiles_beside_several_outputs() -> None:
    # 239 128-row tiles would pair, but the fanout of two output stores has
    # no paired M subtiles: the default and a projected sample keep 128 rows.
    a, b, _ = _x_transposed_args(30522, 128)
    bound = _bind(two_output_gemm, a, b)
    assert bound.config_spec.tcgen05.cp_async_a_provable
    config = bound.config_spec.default_config()
    assert config.config["block_sizes"] == [128, 128, 64]
    assert "'a_cp_async': True" in bound.to_code(config)
    sample = {**config.config, "block_sizes": [256, 128, 128]}
    bound.config_spec.normalize(sample, _fix_invalid=True)
    assert sample["block_sizes"] == [128, 128, 64]


def test_cp_async_a_needs_the_flat_edge_tma_path() -> None:
    # The producer runs whole tiles or the flat-edge TMA path: without the
    # path the host stages A over the 1018-row edge and the default compiles.
    bound = _bind(
        residual_gemm, *_x_transposed_args(1018, 128), cute_flat_edge_tma=False
    )
    assert _staging_statements(bound) == [
        "a = torch.constant_pad_nd(a, [0, 64])[:, :512]"
    ]
    assert not bound.config_spec.tcgen05.cp_async_a_provable
    bound.to_code(bound.config_spec.default_config())


def test_keyword_matmul_operands_keep_their_roles() -> None:
    # ``mat2=`` written before ``mat1=``: B is the unaligned operand (260-byte
    # K-major rows), and the host stages it rather than taking it for A.
    a = torch.empty((1024, 136), dtype=torch.bfloat16, device=CPU_DEVICE)[:, :130]
    b = torch.empty((2048, 130), dtype=torch.bfloat16, device=CPU_DEVICE).T
    bound = _bind(keyword_addmm_gemm, a, b)
    assert [statement.split(" = ")[0] for statement in _staging_statements(bound)] == [
        "b"
    ]


def test_cp_async_a_pairs_m_subtiles_in_both_accumulator_stages() -> None:
    # A one-stage sample of the 256-row tile takes the second stage: its two
    # subtiles' accumulators fill both (an explicit one-stage config is
    # refused).
    bound = _bind(residual_gemm, *_x_transposed_args(30522, 128))
    sample = {
        **bound.config_spec.default_config().config,
        "block_sizes": [256, 128, 64],
        "tcgen05_acc_stages": 1,
    }
    with pytest.raises(helion.exc.InvalidConfig, match="cp.async producer"):
        bound.to_code(helion.Config(**sample))
    bound.config_spec.normalize(sample, _fix_invalid=True)
    assert sample["block_sizes"] == [256, 128, 64]
    assert sample["tcgen05_acc_stages"] == 2
    assert "'a_cp_async': True" in bound.to_code(helion.Config(**sample))


def test_small_unstaged_a_keeps_scalar_producers_without_flat_edge_tma() -> None:
    # Below ``STAGING_MIN_ELEMENTS`` A stays in place whatever the producer;
    # without the flat-edge TMA path the 1018-row edge keeps the scalar
    # producers instead of the cp.async copies, and the config compiles.
    x = torch.empty((192, 1018), dtype=torch.bfloat16, device=CPU_DEVICE)
    b = torch.empty((192, 128), dtype=torch.bfloat16, device=CPU_DEVICE)
    residual = torch.empty((1018, 128), dtype=torch.float32, device=CPU_DEVICE)
    bound = _bind(residual_gemm, x.T, b, residual, cute_flat_edge_tma=False)
    assert _staging_statements(bound) == []
    # the 256-row tile too: the MMA plan's prediction agrees with codegen
    for block_m in (128, 256):
        config = helion.Config(
            **{
                **bound.config_spec.default_config().config,
                "block_sizes": [block_m, 128, 64],
                "pid_type": "flat",
                "tcgen05_acc_stages": 2,
            }
        )
        assert "cp_async_mbarrier_arrive_noinc" not in bound.to_code(config)


def test_explicit_configs_stay_allowed_where_staging_would_not_pad_a() -> None:
    # A 192-deep A sits below the staging minimum: the host never padded it,
    # so an explicit config off the cp.async envelope keeps the scalar
    # producers it ran on rather than being refused.
    x = torch.empty((192, 1018), dtype=torch.bfloat16, device=CPU_DEVICE)
    b = torch.empty((192, 128), dtype=torch.bfloat16, device=CPU_DEVICE)
    residual = torch.empty((1018, 128), dtype=torch.float32, device=CPU_DEVICE)
    bound = _bind(residual_gemm, x.T, b, residual)
    spec = bound.config_spec
    assert spec.tcgen05.cp_async_a_provable
    assert not spec.tcgen05.cp_async_a_unstaged
    config = helion.Config(
        **{
            **spec.default_config().config,
            "block_sizes": [128, 128, 128],
            "tcgen05_ab_stages": 2,
        }
    )
    assert "cp_async_mbarrier_arrive_noinc" not in bound.to_code(config)


def test_forced_universal_mma_keeps_staging_an_m_major_a() -> None:
    # Only the tcgen05 kernel runs the cp.async producer: under a forced
    # universal MMA the host stages A as before, so explicit configs are not
    # judged by the producer's envelope (``validate_cp_async_a_config``).
    with patch.dict(os.environ, {"HELION_CUTE_MMA_IMPL": "universal"}):
        bound = _bind(residual_gemm, *_x_transposed_args(1018, 128))
    assert not bound.config_spec.tcgen05.cp_async_a_provable
    assert not bound.config_spec.tcgen05.cp_async_a_unstaged
    assert _staging_statements(bound) != []


def test_device_without_tcgen05_keeps_staging_an_m_major_a() -> None:
    # Only the tcgen05 kernel runs the cp.async producer: on a device
    # without it (sm90, sm120) the host stages A as before.
    with patch_cute_mma_support(
        default_cute_mma_support(
            supported_impls=("universal", "warp"),
            tcgen05_f16bf16=False,
            tcgen05_f8=False,
        )
    ):
        bound = _bind(residual_gemm, *_x_transposed_args(1018, 128))
        assert not bound.config_spec.tcgen05.cp_async_a_provable
        assert _staging_statements(bound) != []


def test_wide_gemm_keeps_staging_an_m_major_a() -> None:
    # Five 128-wide tile columns each read A: the staged copy pays for itself.
    bound = _bind(residual_gemm, *_x_transposed_args(1018, 640))
    # The host relays A out K-major (the staging pass's row-major copy).
    assert _staging_statements(bound) == [
        "a = torch.constant_pad_nd(a, [0, 64])[:, :512]"
    ]
    assert not bound.config_spec.tcgen05.cp_async_a_provable


def _fixed_m_tile_residual_gemm(
    a: torch.Tensor, b: torch.Tensor, residual: torch.Tensor
) -> torch.Tensor:
    m, k = a.size()
    _, n = b.size()
    out = torch.empty([m, n], dtype=torch.float32, device=a.device)
    for tile_m, tile_n in hl.tile([m, n], block_size=[128, None]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
        out[tile_m, tile_n] = acc + residual[tile_m, tile_n]
    return out


def test_fixed_tile_block_size_keeps_staging_an_m_major_a() -> None:
    # A fixed M block size is no config block size, so the producer's
    # envelope (``cp_async_a_config_ok``) cannot judge a config's tile: the
    # host stages A as before, and the default compiles instead of being
    # refused for the producer's envelope.
    bound = _bind(_fixed_m_tile_residual_gemm, *_x_transposed_args(1018, 128))
    assert not bound.config_spec.tcgen05.cp_async_a_provable
    assert _staging_statements(bound) != []
    bound.to_code(bound.config_spec.default_config())


def _named_fixed_m_tile_residual_gemm(
    a: torch.Tensor, b: torch.Tensor, residual: torch.Tensor
) -> torch.Tensor:
    m, k = a.size()
    _, n = b.size()
    block_m = 128
    out = torch.empty([m, n], dtype=torch.float32, device=a.device)
    for tile_m, tile_n in hl.tile([m, n], block_size=[block_m, None]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
        out[tile_m, tile_n] = acc + residual[tile_m, tile_n]
    return out


def test_named_fixed_tile_block_size_keeps_staging_an_m_major_a() -> None:
    # A block size held in a name (``block_size=[block_m, None]``) is read as
    # fixed too: the host stages A as before (an unstaged A the producer's
    # proof refuses would fall to the scalar producers), and the default
    # compiles.
    bound = _bind(_named_fixed_m_tile_residual_gemm, *_x_transposed_args(1018, 128))
    assert not bound.config_spec.tcgen05.cp_async_a_provable
    assert _staging_statements(bound) != []
    bound.to_code(bound.config_spec.default_config())


def _seeded_accumulator_gemm(
    a: torch.Tensor, b: torch.Tensor, residual: torch.Tensor
) -> torch.Tensor:
    m, k = a.size()
    _, n = b.size()
    out = torch.empty([m, n], dtype=torch.float32, device=a.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = residual[tile_m, tile_n].to(torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
        out[tile_m, tile_n] = acc
    return out


def _matmul_operator_gemm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    m, k = a.size()
    _, n = b.size()
    out = torch.empty([m, n], dtype=torch.float32, device=a.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc += a[tile_m, tile_k] @ b[tile_k, tile_n]
        out[tile_m, tile_n] = acc
    return out


def _halved_dot_gemm(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    m, k = a.size()
    _, n = b.size()
    out = torch.empty([m, n], dtype=torch.float32, device=a.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = acc + 0.5 * hl.dot(a[tile_m, tile_k], b[tile_k, tile_n])
        out[tile_m, tile_n] = acc
    return out


def test_dot_without_an_accumulator_keeps_staging_an_m_major_a() -> None:
    # ``hl.dot`` without ``acc=`` decodes to no MMA the producer's proof
    # accepts, so the host stages A as before. (A dot that is added as it is gets
    # an accumulator: ``plain_products``.)
    a, b, _ = _x_transposed_args(1018, 128)
    bound = _bind(_halved_dot_gemm, a, b)
    assert not bound.config_spec.tcgen05.cp_async_a_unstaged
    assert _staging_statements(bound) != []


@pytest.mark.parametrize(
    ("rows", "inner", "columns"),
    [
        # B is small, and A takes it along where TMA loads both.
        (500_000, 256, 42),
        # B is copied for its own size.
        (8192, 4096, 130),
    ],
)
def test_a_dot_without_an_accumulator_keeps_the_rows_that_a_partial_tile_needs(
    rows: int, inner: int, columns: int
) -> None:
    # No tcgen05 program takes this kernel. The warp MMAs do, but in rows of whole
    # 16-byte packets they have no partial last tile, so that a copy of B left the
    # kernel to plain loops.
    a = torch.empty((rows, inner), device=CPU_DEVICE)
    b = torch.empty((inner, columns), device=CPU_DEVICE)
    with patch_cute_mma_support(default_cute_mma_support(tcgen05_tf32=True)):
        bound = _bind(_halved_dot_gemm, a, b, dot_precision="tf32")
        assert not _staging_statements(bound)
        seeds = bound.config_spec.compiler_seed_configs
        assert any(seed.config["cute_mma_dag"] != "off" for seed in seeds)
        # The accumulator's sum is a tcgen05 GEMM, whose operands TMA loads.
        assert _staging_statements(_bind(_ordinary_gemm, a, b, dot_precision="tf32"))


def test_matmul_operator_keeps_staging_an_m_major_a() -> None:
    # ``@`` takes no tcgen05 MMA the producer's proof decodes, so the host
    # stages A as before.
    a, b, _ = _x_transposed_args(1018, 128)
    bound = _bind(_matmul_operator_gemm, a, b)
    assert not bound.config_spec.tcgen05.cp_async_a_unstaged
    assert _staging_statements(bound) != []


def test_small_unaligned_b_keeps_staging_an_m_major_a() -> None:
    # B's 260-byte rows fail the TensorMap rule. The cp.async producer
    # requires a TMA B, so A needs a staging copy too.
    a, _, residual = _x_transposed_args(1018, 128)
    b = torch.empty((512, 130), dtype=torch.bfloat16, device=CPU_DEVICE)[:, :128]
    bound = _bind(residual_gemm, a, b, residual)
    assert not bound.config_spec.tcgen05.cp_async_a_unstaged
    assert _staging_statements(bound) != []


def test_seeded_accumulator_keeps_staging_an_m_major_a() -> None:
    # An accumulator that starts from a tensor read is no MMA the producer's
    # proof accepts, so the host stages A as before instead of leaving it to
    # the scalar producers.
    bound = _bind(_seeded_accumulator_gemm, *_x_transposed_args(1018, 128))
    assert not bound.config_spec.tcgen05.cp_async_a_provable
    assert not bound.config_spec.tcgen05.cp_async_a_unstaged
    assert _staging_statements(bound) != []


@pytest.mark.parametrize(
    "overrides",
    (
        {"tcgen05_split_k": 2},
        {"tcgen05_layout_overrides_smem_swizzle_a": 64},
    ),
    ids=("split_k", "swizzle_a"),
)
def test_cp_async_a_stays_off_configs_its_views_do_not_cover(
    overrides: dict[str, object],
) -> None:
    # A split K (each split's own k-blocks) or another A swizzle (the copies
    # address the SW128 stage) would load the unstaged A with the scalar
    # producers: an explicit config is refused, a search sample is projected
    # onto the cp.async envelope.
    bound = _bind(residual_gemm, *_x_transposed_args(1018, 128))
    values = {**bound.config_spec.default_config().config, **overrides}
    with pytest.raises(helion.exc.InvalidConfig, match="cp.async producer"):
        bound.to_code(helion.Config(**values))
    bound.config_spec.normalize(values, _fix_invalid=True)
    assert "cp_async_mbarrier_arrive_noinc" in bound.to_code(helion.Config(**values))
    for key, value in overrides.items():
        assert values.get(key) != value


# GPU tests of the CuTe unaligned-operand staging pass.
#
# A GEMM over odd-sized rows (``K = 1025`` bf16: 2050-byte strides) fails the
# TensorMap proof; with the staging pass the host pads the operands and the
# tcgen05 default config keeps its TMA producers, and the result matches torch.


_skip_without_tcgen05 = pytest.mark.skipif(
    not (torch.cuda.is_available() and get_cute_mma_support().tcgen05_f16bf16),
    reason="needs tcgen05 (sm100)",
)
_residual_gemm = helion.kernel(residual_gemm, static_shapes=True)
_gemm_into = helion.kernel(gemm_into, static_shapes=True)
_two_output_gemm = helion.kernel(two_output_gemm, static_shapes=True)
_bmm_into = helion.kernel(bmm_into, static_shapes=True)


@pytest.mark.cuda
@onlyBackends(["cute"])
@skipIfNotCUDA()
class TestCuteStageAlignedOperandsGpu(RefEagerTestDisabled, TestCase):
    def _check(
        self,
        a: torch.Tensor,
        b: torch.Tensor,
        copied: tuple[str, ...] = (),
        padded: tuple[str, ...] = (),
    ) -> None:
        # ``copied``: staged through the module's copy kernel (rows of the
        # unit-stride axis); ``padded``: re-laid out by ``constant_pad_nd``.
        bound = _gemm.bind((a, b))
        config = bound.config_spec.default_config()
        code = bound.to_code(config)
        for name in ("a", "b"):
            self.assertEqual(f"{name}_staged = torch.empty(" in code, name in copied)
            self.assertEqual(f"{name} = torch.constant_pad_nd(" in code, name in padded)
        if copied or padded:
            self.assertIn("tma_tensor_a", code)
            self.assertIn("tma_tensor_b", code)
        bound.set_config(config)
        # The reference sums in fp32. PyTorch's own bf16 product does not have
        # to: cuBLAS 13.11 rounds partial sums of ``test_transposed_odd_operand``.
        expected = (a.float() @ b.float()).to(torch.bfloat16)
        torch.testing.assert_close(bound(a, b), expected, rtol=1e-2, atol=1e-1)

    def test_odd_rows_both_operands(self) -> None:
        a = torch.randn(1025, 1025, device=DEVICE, dtype=torch.bfloat16)
        b = torch.randn(1025, 1025, device=DEVICE, dtype=torch.bfloat16)
        self._check(a, b, copied=("a", "b"))

    def test_odd_k_stages_a_only(self) -> None:
        a = torch.randn(512, 1025, device=DEVICE, dtype=torch.bfloat16)
        b = torch.randn(1025, 512, device=DEVICE, dtype=torch.bfloat16)
        self._check(a, b, copied=("a",))

    def test_negated_view_operands_are_materialized_with_their_strides(
        self,
    ) -> None:
        # A lazily negated view (``torch._neg_view``) is materialized with
        # its own strides ahead of the copy kernel
        # (``torch.empty_strided(...).copy_(a)``): the kernel reads the
        # strides it was compiled for, which ``resolve_neg()`` would not keep
        # for rows with gaps between them (strides (1026, 1) -> (1025, 1)),
        # and the CuTe launcher takes no negated view. Dense and gapped rows.
        b = torch.randn(1025, 1025, device=DEVICE, dtype=torch.bfloat16)
        for storage in (
            torch.randn(1025, 1025, device=DEVICE, dtype=torch.bfloat16),
            torch.randn(1025, 1026, device=DEVICE, dtype=torch.bfloat16)[:, :1025],
        ):
            negated = torch._neg_view(storage)
            self.assertTrue(negated.is_neg())
            self._check(negated, b, copied=("a", "b"))
            # The same binding can win without staging. It must keep
            # the original row stride while materializing the view.
            bound = _gemm.bind((negated, b))
            bound.set_config(_precopy_config(bound, False))
            torch.testing.assert_close(
                bound(negated, b), negated @ b, rtol=1e-2, atol=1e-1
            )

    def test_transposed_odd_operand(self) -> None:
        a = torch.randn(1025, 512, device=DEVICE, dtype=torch.bfloat16)
        b = torch.randn(512, 1025, device=DEVICE, dtype=torch.bfloat16)
        # ``a.T`` ([512, 1025], strides (1, 512)) has 1024-byte outer strides
        # and stays in place; ``b.T`` ([1025, 512], strides (1, 1025)) has
        # 2050-byte outer strides and is copied in its order.
        self._check(a.T, b.T, copied=("b",))

    def test_aligned_operands_untouched(self) -> None:
        a = torch.randn(1024, 1024, device=DEVICE, dtype=torch.bfloat16)
        self._check(a, a)

    def test_batched_odd_rows_copy_through_the_copy_kernel(self) -> None:
        # The copy kernel stages each matrix's 394-byte K rows (K = 197:
        # three 64-deep k-blocks and a 5-column tail, which the K-wide view's
        # TensorMap zero-fills) into 256-column rows ahead of the GEMM, bf16
        # and fp16, from a contiguous batch and from rows 1 to 197 of
        # [8, 198, 197] storage (a 2-byte base, a batch stride of 39006), on
        # the default, a flat 64-row tile and the persistent 128-row CTA
        # pairs; the outputs start as NaN.
        storage = torch.randn(8, 198, 197, device=DEVICE, dtype=torch.bfloat16)
        for a in (
            torch.randn(8, 197, 197, device=DEVICE, dtype=torch.bfloat16),
            torch.randn(8, 197, 197, device=DEVICE, dtype=torch.float16),
            storage[:, 1:],
        ):
            b = torch.randn(8, 197, 64, device=DEVICE, dtype=a.dtype)
            out = torch.empty(8, 197, 64, device=DEVICE, dtype=a.dtype)
            bound = _bmm_into.bind((a, b, out))
            configs = [
                bound.config_spec.default_config(),
                bound.config_spec.normalized_config(
                    helion.Config(block_sizes=[1, 64, 64, 64])
                ),
                bound.config_spec.normalized_config(_PAIR128_CONFIG),
            ]
            for config in configs:
                code = bound.to_code(config)
                self.assertNotIn("constant_pad_nd", code)
                self.assertIn("a_staged = torch.empty((8, 197, 256)", code)
                bound.set_config(config)
                out.fill_(float("nan"))
                bound(a, b, out)
                torch.testing.assert_close(
                    out.float(), torch.bmm(a.float(), b.float()), rtol=2e-2, atol=5e-2
                )

    def test_batch_start_loads_from_an_offset_view(self) -> None:
        torch.manual_seed(0)
        storage = torch.randn(9, 197, 197, device=DEVICE, dtype=torch.bfloat16)
        a = storage[1:]
        b = torch.randn(8, 197, 64, device=DEVICE, dtype=a.dtype)
        out = torch.full_like(b, float("nan"))
        before = storage.clone()
        bound = _bind(_batch_start_gemm, a, b, out)
        config = bound.config_spec.default_config()
        self.assertIn("a = a_staged[:, :, :197]", bound.to_code(config))
        bound.set_config(config)
        bound(a, b, out)
        self.assertTrue(torch.equal(storage, before))
        torch.testing.assert_close(
            out.float(), torch.bmm(a.float(), b.float()), rtol=2e-2, atol=5e-2
        )

    def test_misaligned_base_and_small_stride_copy_through_copy_kernel(self) -> None:
        torch.manual_seed(0)
        bf = torch.bfloat16
        storage = torch.randn(512, 1032, device=DEVICE, dtype=bf)
        a_al = torch.randn(512, 1024, device=DEVICE, dtype=bf)
        b_storage = torch.randn(1024, 520, device=DEVICE, dtype=bf)
        wide3 = torch.randn(512, 3072, device=DEVICE, dtype=bf)
        wide4 = torch.randn(512, 4096, device=DEVICE, dtype=bf)
        b = torch.randn(1024, 512, device=DEVICE, dtype=bf)
        k = helion.kernel(_ordinary_gemm, backend="cute", static_shapes=True)
        # Misaligned-base A beside N-major B uses the zero-copy tma_shifted
        # prologue directly on SM100 without host staging.
        for a_mis, rhs_al in (
            (storage[:, 1:1025], b),
            (
                torch.randn(512, 1032, device=DEVICE, dtype=torch.float16)[:, 1:1025],
                torch.randn(1024, 512, device=DEVICE, dtype=torch.float16),
            ),
        ):
            bound_ts = k.bind((a_mis, rhs_al))
            cfg_ts = bound_ts.config_spec.default_config()
            code_ts = bound_ts.to_code(cfg_ts)
            if torch.cuda.get_device_capability()[0] == 10:
                self.assertEqual(
                    bound_ts.config_spec.tcgen05.prologue_raw_mode, "tma_shifted"
                )
                self.assertNotIn("_helion_stage_copy_0_", code_ts)
            bound_ts.set_config(cfg_ts)
            out_ts = bound_ts(a_mis, rhs_al)
            torch.testing.assert_close(
                out_ts.float(), a_mis.float() @ rhs_al.float(), rtol=2e-2, atol=5e-2
            )
        # Misaligned-base B and small-stride A views stage through the copy
        # kernel (no constant_pad_nd).
        for a, rhs in (
            (a_al, b_storage[:, 1:513]),
            (wide3[:, ::3], b),
            (wide4[:, ::4], b),
            (
                torch.randn(512, 1024, device=DEVICE, dtype=torch.float16),
                torch.randn(1024, 520, device=DEVICE, dtype=torch.float16)[:, 1:513],
            ),
        ):
            bound = k.bind((a, rhs))
            cfg = bound.config_spec.default_config()
            code = bound.to_code(cfg)
            self.assertIn("_helion_stage_copy_0_", code)
            self.assertNotIn("constant_pad_nd", code)
            bound.set_config(cfg)
            out = bound(a, rhs)
            torch.testing.assert_close(
                out.float(), a.float() @ rhs.float(), rtol=2e-2, atol=5e-2
            )

    def test_torch_compile_misaligned_and_odd_k_gemm(self) -> None:
        torch.manual_seed(0)
        torch._dynamo.reset()
        bf = torch.bfloat16
        gemm = helion.kernel(
            _ordinary_gemm, backend="cute", static_shapes=True, autotune_effort="none"
        )
        x = torch.randn((512, 1032), device=DEVICE, dtype=bf)
        b = torch.randn((1024, 512), device=DEVICE, dtype=bf)
        compiled_slice = torch.compile(lambda inp, w: gemm(inp[:, 1:1025], w))
        out_slice = compiled_slice(x, b)
        torch.testing.assert_close(
            out_slice.float(), x[:, 1:1025].float() @ b.float(), rtol=2e-2, atol=1.0
        )

        # Unaligned graph input whose slice restores 16-byte alignment: Dynamo
        # capture and Inductor lowering must still agree on staging (never
        # baking a shifted-TMA base_shift from a synthetic graph input), and a
        # subsequent eager call on a misaligned B slice still stages cleanly.
        unaligned_inp = x[:, 1:]
        compiled_realigned = torch.compile(
            lambda inp, w: gemm(inp[:, 7:1031], w), fullgraph=True
        )
        out_realigned = compiled_realigned(unaligned_inp, b)
        torch.testing.assert_close(
            out_realigned.float(),
            unaligned_inp[:, 7:1031].float() @ b.float(),
            rtol=2e-2,
            atol=1.0,
        )
        b_mis = torch.randn((1024, 520), device=DEVICE, dtype=bf)[:, 1:513]
        eager_bound = gemm.bind((x[:, :1024], b_mis))
        self.assertIn(
            "_helion_stage_copy_0_",
            eager_bound.to_code(eager_bound.config_spec.default_config()),
        )

        gemm_out = helion.kernel(
            _gemm_into.fn, backend="cute", static_shapes=True, autotune_effort="none"
        )
        oa = torch.randn((512, 513), device=DEVICE, dtype=bf)
        ob = torch.randn((513, 512), device=DEVICE, dtype=bf)
        oout = torch.empty((512, 512), device=DEVICE, dtype=bf)
        compiled_into = torch.compile(lambda a, w, o: gemm_out(a, w, o))
        compiled_into(oa, ob, oout)
        torch.testing.assert_close(
            oout.float(), oa.float() @ ob.float(), rtol=2e-2, atol=0.5
        )


@pytest.mark.cuda
@onlyBackends(["cute"])
@skipIfNotCUDA()
@_skip_without_tcgen05
class TestCuteCpAsyncOperandGpu(RefEagerTestDisabled, TestCase):
    """An M-contiguous A no TensorMap can address, copied by the epilogue
    warps with ``cp.async`` (``helion/_compiler/cute/cp_async_operand.py``)."""

    def _check(self, m: int, row_stride: int, block_m: int | None) -> None:
        x = torch.randn(512, row_stride, device=DEVICE, dtype=torch.bfloat16)
        a = x[:, :m].T
        b = torch.randn(512, 128, device=DEVICE, dtype=torch.bfloat16)
        residual = torch.randn(m, 128, device=DEVICE, dtype=torch.float32)
        bound = _residual_gemm.bind((a, b, residual))
        config = bound.config_spec.default_config()
        if block_m is not None:
            config = helion.Config(
                **{
                    **config.config,
                    "block_sizes": [block_m, 128, 64],
                    "tcgen05_ab_stages": 4,
                }
            )
        code = bound.to_code(config)
        self.assertNotIn("constant_pad_nd", code)
        self.assertIn("cp_async_mbarrier_arrive_noinc", code)
        bound.set_config(config)
        torch.testing.assert_close(
            bound(a, b, residual),
            a.float() @ b.float() + residual,
            rtol=1e-3,
            atol=1e-2,
        )

    def test_row_classes_of_four(self) -> None:
        # 2036-byte K rows: 16-, 8- and 4-byte copies by row; the default
        # 128-row tile, whose last tile ends 6 rows past M.
        self._check(1018, 1018, None)

    def test_paired_m_subtiles(self) -> None:
        # The 256-row tile: the last pair's second subtile (rows 896-1023)
        # holds 122 rows inside M.
        self._check(1018, 1018, 256)

    def test_paired_m_subtile_wholly_past_m(self) -> None:
        # M=890: the last pair's second subtile (rows 896-1023) lies wholly
        # past M, as on 30522 rows.
        self._check(890, 890, 256)

    def test_rows_behind_a_short_output_stay(self) -> None:
        # M=100: the second subtile (rows 128-255) lies past the whole output.
        # It stored rows 128-227, here into the rows behind the output.
        for m in (2, 100, 126):
            a = torch.randn(512, m, device=DEVICE, dtype=torch.bfloat16).T
            b = torch.randn(512, 128, device=DEVICE, dtype=torch.bfloat16)
            rows = torch.empty(256, 128, device=DEVICE, dtype=torch.bfloat16)
            bound = _gemm_into.bind((a, b, rows[:m]))
            default = bound.config_spec.default_config()
            for block_m in (128, 256):
                config = helion.Config(
                    **{**default.config, "block_sizes": [block_m, 128, 64]}
                )
                self.assertIn("cp_async_mbarrier_arrive_noinc", bound.to_code(config))
                bound.set_config(config)
                rows.fill_(7.0)
                bound(a, b, rows[:m])
                torch.testing.assert_close(
                    rows[:m].float(), a.float() @ b.float(), rtol=1e-2, atol=5e-2
                )
                self.assertTrue(bool((rows[m:] == 7.0).all()), f"{m} {block_m}")

    def test_matrices_behind_a_short_one_keep_their_rows(self) -> None:
        # 64 matrices of 4 rows. The second half of a 256-row tile, once the
        # default here, stored rows 128 to 131: rows 0 to 3 of the matrix 32
        # further on. Integers, so that each sum is exact.
        a = torch.randint(-4, 5, (64, 256, 4), device=DEVICE).to(torch.bfloat16).mT
        b = torch.randint(-4, 5, (64, 256, 1024), device=DEVICE).to(torch.bfloat16)
        out = torch.empty(64, 4, 1024, device=DEVICE, dtype=torch.float32)
        bound = _bmm_into.bind((a, b, out))
        default = bound.config_spec.default_config()
        for block_m in (128, 256):
            block_sizes = [1, block_m, *default.config["block_sizes"][2:]]
            config = helion.Config(**{**default.config, "block_sizes": block_sizes})
            self.assertIn("cp_async_mbarrier_arrive_noinc", bound.to_code(config))
            bound.set_config(config)
            out.fill_(float("nan"))
            bound(a, b, out)
            self.assertTrue(torch.equal(out, a.float() @ b.float()), str(block_m))

    def test_paired_default_on_whole_tiles(self) -> None:
        # 30720 rows of 30722-wide storage: whole 256-row tiles fill the SMs,
        # so the default pairs the subtiles and stores through TMA.
        self._check(30720, 30722, None)

    def test_row_classes_of_two_in_a_wider_row(self) -> None:
        # 2040-byte K rows (8-byte copies on odd rows) over 1018 of 1020
        # columns: the last K row's class copies element pairs.
        self._check(1018, 1020, 256)

    def test_output_no_tensormap_addresses(self) -> None:
        # 520-byte output rows take the SIMT store beside the cp.async A.
        a = torch.randn(512, 1018, device=DEVICE, dtype=torch.bfloat16).T
        b = torch.randn(512, 128, device=DEVICE, dtype=torch.bfloat16)
        out = torch.empty(1018, 130, device=DEVICE, dtype=torch.float32)[:, :128]
        bound = _gemm_into.bind((a, b, out))
        config = bound.config_spec.default_config()
        self.assertIn("cp_async_mbarrier_arrive_noinc", bound.to_code(config))
        bound.set_config(config)
        bound(a, b, out)
        torch.testing.assert_close(out, a.float() @ b.float(), rtol=1e-3, atol=1e-2)

    def test_batched_matrices_with_a_k_tail(self) -> None:
        # bf16 [8, 196, 196] @ [8, 196, 64], A M-major (392-byte K rows): each
        # matrix copied from its own base, K = 196 ending 4 rows into the last
        # k-block (zero-filled past K), on the default (128 rows, 16-deep
        # k-blocks on four stages), and over 64-deep k-blocks on a 256-row
        # tile (two subtiles, the second 68 rows inside M) and a 128-row one,
        # into a NaN-filled output.
        a = torch.randn(8, 196, 196, device=DEVICE, dtype=torch.bfloat16).transpose(
            1, 2
        )
        b = torch.randn(8, 196, 64, device=DEVICE, dtype=torch.bfloat16)
        out = torch.empty(8, 196, 64, device=DEVICE, dtype=torch.bfloat16)
        bound = _bmm_into.bind((a, b, out))
        default = bound.config_spec.default_config()
        configs = [default] + [
            helion.Config(**{**default.config, "block_sizes": [1, block_m, 64, 64]})
            for block_m in (256, 128)
        ]
        for config in configs:
            code = bound.to_code(config)
            self.assertNotIn("constant_pad_nd", code)
            self.assertIn("cp_async_mbarrier_arrive_noinc", code)
            bound.set_config(config)
            out.fill_(float("nan"))
            bound(a, b, out)
            torch.testing.assert_close(
                out.float(), torch.bmm(a.float(), b.float()), rtol=2e-2, atol=5e-2
            )

    def test_two_outputs_keep_128_row_tiles(self) -> None:
        # Two output stores: the 128-row tile over 239 M tiles.
        a = torch.randn(512, 30522, device=DEVICE, dtype=torch.bfloat16).T
        b = torch.randn(512, 128, device=DEVICE, dtype=torch.bfloat16)
        bound = _two_output_gemm.bind((a, b))
        config = bound.config_spec.default_config()
        self.assertEqual(config.config["block_sizes"], [128, 128, 64])
        bound.set_config(config)
        out, out2 = bound(a, b)
        reference = a.float() @ b.float()
        torch.testing.assert_close(out, reference, rtol=1e-3, atol=1e-2)
        torch.testing.assert_close(out2, reference, rtol=1e-3, atol=1e-2)
