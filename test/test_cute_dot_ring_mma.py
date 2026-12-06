from __future__ import annotations

import ast
import collections
import logging
from typing import TYPE_CHECKING
from typing import Any
from unittest.mock import patch

import pytest
import torch
from torch import Tensor

import helion
from helion._compiler.cute import fragment_mma_dot
from helion._compiler.cute.autotune.heuristics.cute_gemv_ring_mma import (
    CuteGemvRingMmaHeuristic,
)
from helion._compiler.cute.ring_mma_dot import _FIRST_ROW_DEPTH
from helion._compiler.cute.ring_mma_dot import _first_row_value
from helion._compiler.cute.ring_mma_dot import _guards_every_effect
from helion._compiler.cute.ring_mma_dot import _is_row_bound
from helion._compiler.cute.ring_mma_dot import _once_assigned
from helion._compiler.cute.ring_mma_dot import ring_mma_smem_budget
from helion._compiler.cute.target_facts import SM8X_STATIC_SMEM_LIMIT_BYTES
from helion._compiler.cute.target_facts import SM12X_MAX_SMEM_PER_BLOCK
from helion._compiler.cute.target_facts import max_smem_per_block
from helion._testing import DEVICE
from helion._testing import PRETUNED_KERNELS_DIR
from helion._testing import import_example
from helion._testing import import_path
from helion._testing import skipIfLowVRAM
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import cpu_target
from helion._testing.cute_codegen import mock_cuda_unavailable
import helion.language as hl

if TYPE_CHECKING:
    from collections.abc import Callable
# Source checks bind on CPU and run in the CPU lane; the tests that launch
# kernels are marked ``cuda``.
pytestmark = [pytest.mark.cpu_only, skipUnlessBackends(["cute"])]


def gemv(w: Tensor, x: Tensor) -> Tensor:
    """``w @ x`` as the scalar dot fallback: one row tile, a K loop, N = 1."""
    M, K = w.size()
    x2 = x.view(K, 1)
    out = torch.empty([M, 1], dtype=x.dtype, device=x.device)
    for tile_m in hl.tile(M):
        acc = hl.zeros([tile_m, 1], dtype=torch.float32)
        for tile_k in hl.tile(K):
            acc = hl.dot(w[tile_m, tile_k], x2[tile_k, :], acc=acc)
        out[tile_m, :] = acc
    return out.view(M)


def gemv_scaled(w: Tensor, x: Tensor) -> Tensor:
    """A computed row operand: the element loop is not the plain fold."""
    M, K = w.size()
    x2 = x.view(K, 1)
    out = torch.empty([M, 1], dtype=x.dtype, device=x.device)
    for tile_m in hl.tile(M):
        acc = hl.zeros([tile_m, 1], dtype=torch.float32)
        for tile_k in hl.tile(K):
            acc = hl.dot(w[tile_m, tile_k] * 2, x2[tile_k, :], acc=acc)
        out[tile_m, :] = acc
    return out.view(M)


def gather_gemv(w: Tensor, idx: Tensor, x: Tensor) -> Tensor:
    """examples/gather_gemv.py: a gathered row index and ``acc +=``."""
    B, S, _ = w.size()
    N = idx.size(0)
    w_view = w.view(B * S, S)
    x2 = x.view(S, 1)
    out = torch.empty([N * S, 1], dtype=x.dtype, device=x.device)
    for tile in hl.tile(N * S):
        acc = hl.zeros([tile, 1], dtype=torch.float32)
        idx_gather = idx[tile.index // S]
        for tile_k in hl.tile(S):
            gathered = w_view[idx_gather * S + tile.index % S, tile_k]
            acc += hl.dot(gathered, x2[tile_k, :])
        out[tile, :] = acc
    return out.view(N, S)


def masked_gather_gemv(w: Tensor, idx: Tensor, x: Tensor) -> Tensor:
    """A gathered row index under an extra mask: the odd rows read matrix 0."""
    B, S, _ = w.size()
    N = idx.size(0)
    w_view = w.view(B * S, S)
    x2 = x.view(S, 1)
    out = torch.empty([N * S, 1], dtype=x.dtype, device=x.device)
    for tile in hl.tile(N * S):
        acc = hl.zeros([tile, 1], dtype=torch.float32)
        idx_gather = hl.load(idx, [tile.index // S], extra_mask=tile.index % 2 == 0)
        for tile_k in hl.tile(S):
            gathered = w_view[idx_gather * S + tile.index % S, tile_k]
            acc += hl.dot(gathered, x2[tile_k, :])
        out[tile, :] = acc
    return out.view(N, S)


def gemv_of_kept_rows(w: Tensor, x: Tensor) -> Tensor:
    """``w @ x`` with the odd rows masked off by the row load itself: they
    read as zeros and their results, zeros, are stored."""
    M, K = w.size()
    x2 = x.view(K, 1)
    out = torch.empty([M, 1], dtype=x.dtype, device=x.device)
    for tile_m in hl.tile(M):
        acc = hl.zeros([tile_m, 1], dtype=torch.float32)
        kept = (tile_m.index % 2 == 0)[:, None]
        for tile_k in hl.tile(K):
            rows = hl.load(w, [tile_m, tile_k], extra_mask=kept)
            acc = hl.dot(rows, x2[tile_k, :], acc=acc)
        out[tile_m, :] = acc
    return out.view(M)


def gemv_of_listed_rows(w: Tensor, idx: Tensor, x: Tensor) -> Tensor:
    """``w[idx] @ x`` for an index list padded with the table's row count:
    the row load masks the padding off itself, so those rows read as zeros
    and their results, zeros, are stored."""
    M, K = w.size()
    N = idx.size(0)
    x2 = x.view(K, 1)
    out = torch.empty([N, 1], dtype=x.dtype, device=x.device)
    for tile_n in hl.tile(N):
        acc = hl.zeros([tile_n, 1], dtype=torch.float32)
        rows = idx[tile_n]
        listed = (rows < M)[:, None]
        for tile_k in hl.tile(K):
            gathered = hl.load(w, [rows, tile_k], extra_mask=listed)
            acc = hl.dot(gathered, x2[tile_k, :], acc=acc)
        out[tile_n, :] = acc
    return out.view(N)


def gemv_of_kept_byte_rows(w: Tensor, x: Tensor) -> Tensor:
    """``gemv_of_kept_rows`` for rows of signed bytes, converted in the
    kernel."""
    M, K = w.size()
    x2 = x.view(K, 1)
    out = torch.empty([M, 1], dtype=x.dtype, device=x.device)
    for tile_m in hl.tile(M):
        acc = hl.zeros([tile_m, 1], dtype=torch.float32)
        kept = (tile_m.index % 2 == 0)[:, None]
        for tile_k in hl.tile(K):
            rows = hl.load(w, [tile_m, tile_k], extra_mask=kept).to(x.dtype)
            acc = hl.dot(rows, x2[tile_k, :], acc=acc)
        out[tile_m, :] = acc
    return out.view(M)


def gemv_of_odd_byte_rows(w: Tensor, x: Tensor) -> Tensor:
    """``gemv_of_kept_byte_rows`` keeping the other rows: the mask fails for
    the first row of a launch."""
    M, K = w.size()
    x2 = x.view(K, 1)
    out = torch.empty([M, 1], dtype=x.dtype, device=x.device)
    for tile_m in hl.tile(M):
        acc = hl.zeros([tile_m, 1], dtype=torch.float32)
        kept = (tile_m.index % 2 == 1)[:, None]
        for tile_k in hl.tile(K):
            rows = hl.load(w, [tile_m, tile_k], extra_mask=kept).to(x.dtype)
            acc = hl.dot(rows, x2[tile_k, :], acc=acc)
        out[tile_m, :] = acc
    return out.view(M)


def gemv_of_odd_byte_rows_from_a_column(w: Tensor, x: Tensor) -> Tensor:
    """``gemv_of_odd_byte_rows`` over the columns from 2048 on: a K loop
    that starts past the operands' first elements."""
    M, K = w.size()
    x2 = x.view(K, 1)
    out = torch.empty([M, 1], dtype=x.dtype, device=x.device)
    for tile_m in hl.tile(M):
        acc = hl.zeros([tile_m, 1], dtype=torch.float32)
        kept = (tile_m.index % 2 == 1)[:, None]
        for tile_k in hl.tile(2048, K):
            rows = hl.load(w, [tile_m, tile_k], extra_mask=kept).to(x.dtype)
            acc = hl.dot(rows, x2[tile_k, :], acc=acc)
        out[tile_m, :] = acc
    return out.view(M)


def gemv_of_flagged_byte_rows(w: Tensor, flags: Tensor, x: Tensor) -> Tensor:
    """``gemv_of_kept_byte_rows`` keeping the rows that ``flags`` names: a
    mask on data."""
    M, K = w.size()
    x2 = x.view(K, 1)
    out = torch.empty([M, 1], dtype=x.dtype, device=x.device)
    for tile_m in hl.tile(M):
        acc = hl.zeros([tile_m, 1], dtype=torch.float32)
        kept = (flags[tile_m] > 0)[:, None]
        for tile_k in hl.tile(K):
            rows = hl.load(w, [tile_m, tile_k], extra_mask=kept).to(x.dtype)
            acc = hl.dot(rows, x2[tile_k, :], acc=acc)
        out[tile_m, :] = acc
    return out.view(M)


def gemv_of_the_first_byte_rows(w: Tensor, x: Tensor, n: int) -> Tensor:
    """``gemv_of_kept_byte_rows`` keeping the first ``n`` rows: a mask on an
    argument."""
    M, K = w.size()
    x2 = x.view(K, 1)
    out = torch.empty([M, 1], dtype=x.dtype, device=x.device)
    for tile_m in hl.tile(M):
        acc = hl.zeros([tile_m, 1], dtype=torch.float32)
        kept = (tile_m.index < n)[:, None]
        for tile_k in hl.tile(K):
            rows = hl.load(w, [tile_m, tile_k], extra_mask=kept).to(x.dtype)
            acc = hl.dot(rows, x2[tile_k, :], acc=acc)
        out[tile_m, :] = acc
    return out.view(M)


def gemv_of_flagged_byte_rows_of_a_sized_table(flags: Tensor, x: Tensor) -> Tensor:
    """``gemv_of_flagged_byte_rows`` over a table of ones that the wrapper
    sizes by the storage offset of ``flags``: as many rows as ``flags`` has,
    less that offset.  A static-shape trace reads 0 for the offset, whatever
    the input's, and the binding's key holds none (KNOWN_GAPS.md,
    dispatch-does-not-key-guarded-values)."""
    K = x.size(0)
    M = flags.size(0)
    table = torch.ones(
        [M - flags.storage_offset(), K], dtype=torch.int8, device=x.device
    )
    x2 = x.view(K, 1)
    out = torch.empty([M, 1], dtype=x.dtype, device=x.device)
    for tile_m in hl.tile(M):
        acc = hl.zeros([tile_m, 1], dtype=torch.float32)
        kept = (flags[tile_m] > 0)[:, None]
        for tile_k in hl.tile(K):
            rows = hl.load(table, [tile_m, tile_k], extra_mask=kept).to(x.dtype)
            acc = hl.dot(rows, x2[tile_k, :], acc=acc)
        out[tile_m, :] = acc
    return out.view(M)


def gemv_bytes(w: Tensor, x: Tensor) -> Tensor:
    """``w @ x`` for rows of signed bytes, converted in the kernel."""
    M, K = w.size()
    x2 = x.view(K, 1)
    out = torch.empty([M, 1], dtype=x.dtype, device=x.device)
    for tile_m in hl.tile(M):
        acc = hl.zeros([tile_m, 1], dtype=torch.float32)
        for tile_k in hl.tile(K):
            acc = hl.dot(w[tile_m, tile_k].to(x.dtype), x2[tile_k, :], acc=acc)
        out[tile_m, :] = acc
    return out.view(M)


def gather_gemv_bytes(w: Tensor, idx: Tensor, x: Tensor) -> Tensor:
    """examples/gather_gemv.py on one-byte weights: the gathered tile is
    converted in the kernel."""
    B, S, _ = w.size()
    N = idx.size(0)
    w_view = w.view(B * S, S)
    x2 = x.view(S, 1)
    out = torch.empty([N * S, 1], dtype=x.dtype, device=x.device)
    for tile in hl.tile(N * S):
        acc = hl.zeros([tile, 1], dtype=torch.float32)
        idx_gather = idx[tile.index // S]
        for tile_k in hl.tile(S):
            gathered = w_view[idx_gather * S + tile.index % S, tile_k].to(x.dtype)
            acc += hl.dot(gathered, x2[tile_k, :])
        out[tile, :] = acc
    return out.view(N, S)


def gemv_of_listed_rows_of_two(
    w: Tensor, idx: Tensor, flags: Tensor, x: Tensor
) -> Tensor:
    """``w[idx] @ x`` over operands that the wrapper doubles, for the listed
    rows that ``flags`` keeps: the index of another row is not read (an
    ``extra_mask`` of its gather).  Every size is specialized, so each copy's
    extents are literals that come from the specialized sizes."""
    hl.specialize(w.size(0))
    K = hl.specialize(w.size(1))
    N = hl.specialize(idx.size(0))
    hl.specialize(flags.size(0))
    hl.specialize(x.size(0))
    table = torch.cat((w, w))
    listed = torch.cat((idx, idx))
    kept = torch.cat((flags, flags))
    x2 = torch.cat((x, x)).view(K, 1)
    out = torch.empty([2 * N, 1], dtype=x.dtype, device=x.device)
    for tile_n in hl.tile(2 * N):
        acc = hl.zeros([tile_n, 1], dtype=torch.float32)
        row = hl.load(listed, [tile_n], extra_mask=kept[tile_n] > 0)
        for tile_k in hl.tile(K):
            rows = table[row, tile_k].to(x.dtype)
            acc = hl.dot(rows, x2[tile_k, :], acc=acc)
        out[tile_n, :] = acc
    return out.view(2 * N)


def _ring_config(
    rows: int = 64,
    chunk: int = 256,
    threads: int = 128,
    stages: int = 3,
    split: str = "k",
    **extra: Any,
) -> helion.Config:
    return helion.Config(
        block_sizes=[rows, chunk],
        num_threads=[1, threads],
        cute_vector_widths=[1, max(2, min(8, chunk // threads))],
        cute_dot_ring_mma=True,
        cute_dot_ring_stages=stages,
        cute_dot_ring_split=split,
        **extra,
    )


def _byte_ring_config(
    rows: int, chunk: int, threads: int, stages: int, split: str, **extra: Any
) -> helion.Config:
    """A ring over rows of bytes: one K packet of ``chunk // threads`` bytes
    per thread (a packed integer of 2, 4 or 8 bytes, or the words of 16)."""
    config = _ring_config(rows, chunk, threads, stages, split, **extra)
    config.config["cute_vector_widths"] = [1, chunk // threads]
    return config


def _cpu_code(
    fn: Callable[..., object],
    args: tuple[object, ...],
    config: helion.Config,
    **settings: Any,
) -> str:
    with (
        mock_cuda_unavailable(),
        patch("torch.cuda._lazy_init", side_effect=AssertionError("GPU forbidden")),
    ):
        kernel = helion.kernel(
            fn,
            backend="cute",
            static_shapes=True,
            ignore_warnings=[helion.exc.TensorOperationInWrapper],
            **settings,
        )
        bound = cpu_bind(kernel, args)
        return bound.to_code(config)


def _cpu_spec(
    fn: Callable[..., object],
    args: tuple[object, ...],
    capability: tuple[int, int] = (10, 0),
    **settings: Any,
) -> Any:
    with mock_cuda_unavailable():
        kernel = helion.kernel(
            fn,
            backend="cute",
            static_shapes=True,
            ignore_warnings=[helion.exc.TensorOperationInWrapper],
            **settings,
        )
        return cpu_bind(kernel, args, capability=capability).config_spec


@pytest.mark.parametrize(
    ("dtype", "helper"),
    [(torch.float16, "_cute_mma_f16"), (torch.bfloat16, "_cute_mma_bf16")],
)
def test_gemv_dot_streams_through_the_ring(dtype: torch.dtype, helper: str) -> None:
    code = _cpu_code(
        gemv,
        (torch.empty(256, 4096, dtype=dtype), torch.empty(4096, dtype=dtype)),
        _ring_config(),
    )
    # 64 rows x 256 K per chunk, 3 ring slots of row tile + vector chunk, the
    # four warps' partial sums: (64 + 1) * 512 * 3 + 4 * 64 * 4 bytes.
    assert "cute.arch.alloc_smem(cutlass.Uint8, 100864, alignment=128)" in code
    # The row tile moves by cp.async (16 packets per thread per chunk), the
    # ring waits with STAGES - 2 groups outstanding, and the warps consume it
    # with ldmatrix + mma.sync; no element converts, no shuffle sums.
    assert "_cute_ring_cp_async_16(" in code
    assert "cute.arch.cp_async_wait_group(1)" in code
    assert "_cute_ring_ldmatrix_x4(" in code
    assert f"{helper}(" in code
    assert "_cute_ring_sts_f32(" in code  # the K split's cross-warp sum
    assert "_cute_grouped_reduce" not in code
    assert "warp_reduction" not in code
    assert "bitcast(cutlass.Float16)" not in code
    assert "bitcast(cutlass.BFloat16)" not in code
    assert "_helion_vfold_acc" not in code
    # K = 4096 is 16 whole chunks: no zero-filled tail packets.
    assert "_cute_ring_cp_async_16_zfill(" not in code


def test_pdl_release_follows_the_last_mma() -> None:
    code = _cpu_code(
        gemv,
        (
            torch.empty(256, 4096, dtype=torch.float16),
            torch.empty(4096, dtype=torch.float16),
        ),
        _ring_config(cute_pdl=True),
    )
    # The generic entry release is dropped; the ring releases its dependents
    # once after its last MMA (released at entry, the dependents' CTAs take
    # the slots the ring leaves free: 55 us instead of 46 at 7 CTAs per SM).
    assert code.count("cute.arch.griddepcontrol_wait()") == 1
    assert code.count("cute.arch.griddepcontrol_launch_dependents()") == 1
    assert code.rindex("_cute_mma_f16(") < code.index(
        "cute.arch.griddepcontrol_launch_dependents()"
    )
    assert code.index("cute.arch.griddepcontrol_launch_dependents()") < code.index(
        ".store("
    )


def test_m_split_puts_the_warps_on_row_atoms() -> None:
    code = _cpu_code(
        gemv,
        (
            torch.empty(256, 4096, dtype=torch.float16),
            torch.empty(4096, dtype=torch.float16),
        ),
        _ring_config(rows=64, chunk=256, threads=64, stages=3, split="m"),
    )
    assert "_cute_ring_ldmatrix_x4(" in code
    assert "_cute_mma_f16(" in code
    # No partial sums to combine: each warp owns whole rows.
    assert "_cute_ring_sts_f32(" not in code
    assert "cute.arch.alloc_smem(cutlass.Uint8, 99840, alignment=128)" in code


def test_k_tail_is_zero_filled() -> None:
    code = _cpu_code(
        gemv,
        (
            torch.empty(256, 4160, dtype=torch.float16),
            torch.empty(4160, dtype=torch.float16),
        ),
        _ring_config(),
    )
    # 4160 = 16 chunks of 256 plus 64: the last chunk's packets past K are
    # zero-filled through cp.async's src-size (on both operands).
    assert "_cute_ring_cp_async_16_zfill(" in code
    assert "_cute_mma_f16(" in code


def test_gathered_row_operand_takes_the_ring() -> None:
    code = _cpu_code(
        gather_gemv,
        (
            torch.empty(8, 2048, 2048, dtype=torch.float16),
            torch.empty(2, dtype=torch.int32),
            torch.empty(2048, dtype=torch.float16),
        ),
        _ring_config(),
    )
    assert "_cute_mma_f16(" in code
    assert "_cute_ring_cp_async_16(" in code
    # The gathered row index is re-instantiated per packet row of the thread
    # (16 rows: 64 rows x 32 packets over 128 threads) and per stored row,
    # with the bounds-masked gather turned into an address select (no branch).
    assert code.count("idx.iterator") >= 16
    assert "else idx.iterator + cutlass.Int32(0)" in code
    assert ").load() if" not in code
    # A row past the tile reads row 0 instead (never stored).
    assert "else cutlass.Int32(0)" in code


def test_masked_gather_keeps_its_value_select() -> None:
    code = _cpu_code(
        masked_gather_gemv,
        (
            torch.empty(8, 2048, 2048, dtype=torch.float16),
            torch.empty(2, dtype=torch.int32),
            torch.empty(2048, dtype=torch.float16),
        ),
        _ring_config(),
    )
    assert "_cute_mma_f16(" in code
    # The masked gather loads unconditionally from a selected address (the
    # tensor base when masked) and keeps the lowering's value select, so an
    # in-bounds row under the extra mask still reads 0, as it did.
    assert ").load() if" not in code
    assert (
        "else idx.iterator + cutlass.Int32(0) * cutlass.Int32(idx.layout.stride[0])).load()"
        in code
    )
    assert "= _ring_gather" in code
    assert code.count("else cutlass.Int32(0)") >= 16


def test_masked_rows_take_a_zero_rows_value_where_they_are_stored() -> None:
    """A row that an ``extra_mask`` of its load takes out is stored like any
    other.  The ring streams row 0's bytes for it, with the copies of every
    other row (the ring carries no per-row state), and the epilogue, which
    evaluates the mask again, replaces the dot the row accumulated by a zero
    row's: +0.0, or NaN for a vector that is not finite.  The dot of row 0
    less itself is that value where the dot is finite.  One that is not (an
    infinity or a NaN in row 0 or in the vector, finite bf16 operands that
    overflow fp32) is settled by zero times the vector's elements."""
    half, bf16 = torch.float16, torch.bfloat16
    for dtype, helper in ((half, "_cute_mma_f16("), (bf16, "_cute_mma_bf16(")):
        code = _cpu_code(
            gemv_of_kept_rows,
            (torch.empty(256, 4096, dtype=dtype), torch.empty(4096, dtype=dtype)),
            _ring_config(),
        )
        assert helper in code
        assert "_cute_ring_cp_async_16_zfill(" not in code
        for line in (
            "_ring_val_e0 = _ring_tot0\n",
            "if not v_3_copy_0_e0:\n",
            "_ring_val_e0 = _ring_val_e0 - _ring_val_e0\n",
            "if _ring_val_e0 != _ring_val_e0:\n",
            "while _ring_kz_e0 < 4096:\n",
            "_ring_val_e0 = _ring_val_e0 + cutlass.Float32(0.0) * cutlass.Float32((x2.iterator + ",
            "_ring_kz_e0 = _ring_kz_e0 + 1 if _ring_val_e0 == _ring_val_e0 else cutlass.Int32(4096)\n",
            "acc_e0 = acc_e0 + _ring_val_e0\n",
        ):
            assert line in code
    # The mask of the row tile itself is not decided there: the store
    # carries it, so a row past the tile is never stored.
    ragged = _cpu_code(
        gemv_of_kept_rows,
        (torch.empty(250, 4096, dtype=half), torch.empty(4096, dtype=half)),
        _ring_config(),
    )
    assert " if v_3_copy_0_p0 and mask_0_p0 else cutlass.Int32(0)\n" in ragged
    assert "if not v_3_copy_0_e0:\n" in ragged
    assert "if mask_0_e0:\n" in ragged
    # An index list padded past its table, under a mask that says what the
    # load's bound says: the mask is the kernel's and is decided, the bound
    # is not (``test_rows_past_their_tile_or_table_keep_their_accumulated_dot``).
    listed = _cpu_code(
        gemv_of_listed_rows,
        (
            torch.empty(300, 4096, dtype=half),
            torch.zeros(256, dtype=torch.int32),
            torch.empty(4096, dtype=half),
        ),
        _ring_config(),
    )
    assert (
        " if v_1_copy_0_p0 and cutlass.Int32(rows_copy_0_p0) < 300 else cutlass.Int32(0)\n"
        in listed
    )
    assert "if not v_1_copy_0_e0:\n" in listed


def test_rows_past_their_tile_or_table_keep_their_accumulated_dot() -> None:
    """A row that fails the mask of its own tile is never stored, and a row
    index that fails the load's bound is outside its table, which is no
    valid program (eager PyTorch raises).  Such a row streams row 0, which
    its operand holds, and the epilogue has nothing to decide: these kernels
    keep the code they had."""
    half = torch.float16
    gathered = (
        torch.empty(8, 2048, 2048, dtype=half),
        torch.zeros(2, dtype=torch.int32),
        torch.empty(2048, dtype=half),
    )
    ragged_gathered = (
        torch.empty(8, 2000, 2000, dtype=half),
        torch.zeros(2, dtype=torch.int32),
        torch.empty(2000, dtype=half),
    )
    for fn, args, select in (
        (
            gemv,
            (torch.empty(250, 4096, dtype=half), torch.empty(4096, dtype=half)),
            " if mask_0_p0 else cutlass.Int32(0)\n",
        ),
        (
            gather_gemv,
            gathered,
            " if cutlass.Int32(v_6_p0) < 16384 else cutlass.Int32(0)\n",
        ),
        (
            gather_gemv,
            ragged_gathered,
            " if mask_0_p0 and cutlass.Int32(v_6_p0) < 16000 else cutlass.Int32(0)\n",
        ),
        (
            masked_gather_gemv,
            gathered,
            " if cutlass.Int32(v_10_p0) < 16384 else cutlass.Int32(0)\n",
        ),
    ):
        code = _cpu_code(fn, args, _ring_config())
        assert "_cute_ring_cp_async_16(" in code
        assert select in code
        assert "_ring_val_" not in code
        assert "acc_e0 = acc_e0 + _ring_tot0\n" in code
    # Rows without a mask stream their own bytes.
    plain = _cpu_code(
        gemv,
        (torch.empty(256, 4096, dtype=half), torch.empty(4096, dtype=half)),
        _ring_config(),
    )
    assert "_ring_rowidx0 = cutlass.Int32(indices_0_p0)\n" in plain
    assert "_ring_val_" not in plain
    assert "acc_e0 = acc_e0 + _ring_tot0\n" in plain


def test_row_mask_is_what_a_stored_row_can_fail() -> None:
    """The two kinds of conjunct that the epilogue leaves alone, read from
    the code: the load's bound on the row index, and a test that every store
    sits under."""

    def expr(text: str) -> ast.expr:
        return ast.parse(text, mode="eval").body

    row = expr("v_6")
    assert _is_row_bound(expr("cutlass.Int32(v_6) < 16384"), row, 16384)
    assert _is_row_bound(expr("cutlass.Int64(v_6) < cutlass.Int64(16384)"), row, 16384)
    # Another bound, another index, another comparison: masks of the kernel.
    assert not _is_row_bound(expr("cutlass.Int32(v_6) < 100"), row, 16384)
    assert not _is_row_bound(expr("cutlass.Int32(v_5) < 16384"), row, 16384)
    assert not _is_row_bound(expr("cutlass.Int32(v_6) <= 16384"), row, 16384)
    assert not _is_row_bound(expr("cutlass.Int32(v_6 + 1) < 16384"), row, 16384)

    def guarded(text: str) -> bool:
        return _guards_every_effect(ast.parse(text).body, ast.dump(expr("mask_0")))

    assert guarded("v_4 = cutlass.Float16(acc)\nif mask_0:\n    p.store(v_4)")
    assert guarded("if mask_0 and keep:\n    p.store(v_4)")
    assert guarded("if keep:\n    if mask_0:\n        p.store(v_4)")
    # A store outside the test, under another one, or in its ``else``; a
    # call the pass cannot see into.
    assert not guarded("p.store(v_4)")
    assert not guarded("if keep:\n    p.store(v_4)")
    assert not guarded("if mask_0:\n    v_5 = v_4\nelse:\n    p.store(v_4)")
    assert not guarded("if mask_0 or keep:\n    p.store(v_4)")
    assert not guarded("if mask_0:\n    p.store(v_4)\nq.store(v_4)")
    assert not guarded("old = _cute_atomic_add_float32(p, v_4)")
    # Reading is no effect, and statements that hold no such test say
    # nothing about the row: a value that only flows on is decided.
    assert guarded("v_5 = cutlass.Float32(q.load())\nif mask_0:\n    p.store(v_5)")
    assert not guarded("v_4 = cutlass.Float16(acc)")
    assert not guarded("if keep:\n    v_4 = cutlass.Float16(acc)")
    assert guarded("if keep:\n    v_5 = v_4\nif mask_0:\n    p.store(v_4)")


def test_knob_needs_one_k_packet_per_thread() -> None:
    spec = _cpu_spec(
        gemv,
        (
            torch.empty(256, 4096, dtype=torch.float16),
            torch.empty(4096, dtype=torch.float16),
        ),
    )
    # A 512 chunk on 128 threads with 2-element packets is two packets per
    # thread (a blocked lane base the matcher declines): the knob is inert,
    # so the search does not carry a duplicate identity of the knob-off code.
    two_packets = _ring_config(rows=64, chunk=512, threads=128)
    two_packets.config["cute_vector_widths"] = [1, 2]
    assert spec.normalized_config(two_packets).config["cute_dot_ring_mma"] is False
    one_packet = _ring_config(rows=64, chunk=512, threads=128)
    one_packet.config["cute_vector_widths"] = [1, 4]
    assert spec.normalized_config(one_packet).config["cute_dot_ring_mma"] is True


def test_pdl_release_is_pinned_under_the_ring() -> None:
    spec = _cpu_spec(
        gemv,
        (
            torch.empty(256, 4096, dtype=torch.float16),
            torch.empty(4096, dtype=torch.float16),
        ),
    )
    normalized = spec.normalized_config(
        _ring_config(cute_pdl=True, cute_pdl_release="entry")
    ).config
    assert normalized["cute_dot_ring_mma"] is True
    # The ring places the release itself (after its last MMA): the key is inert.
    assert normalized["cute_pdl_release"] == "auto"


def test_computed_row_operand_regenerates_knob_off() -> None:
    code = _cpu_code(
        gemv_scaled,
        (
            torch.empty(256, 4096, dtype=torch.float16),
            torch.empty(4096, dtype=torch.float16),
        ),
        _ring_config(),
    )
    # The element loop scales the operand first: not the plain fold, so the
    # kernel is generated again with the knob off and keeps the reduction.
    assert "_cute_mma_f16(" not in code
    assert "_cute_ring_cp_async_16(" not in code
    assert "_cute_grouped_reduce" in code or "warp_reduction" in code


def test_knob_needs_rolled_rows_and_whole_warps() -> None:
    spec = _cpu_spec(
        gemv,
        (
            torch.empty(256, 4096, dtype=torch.float16),
            torch.empty(4096, dtype=torch.float16),
        ),
    )
    on = spec.normalized_config(_ring_config()).config
    assert on["cute_dot_ring_mma"] is True
    assert on["cute_dot_ring_stages"] == 3
    assert on["cute_dot_ring_split"] == "k"
    # Threads on the rows (the fragment layout), a scalar K width or fewer
    # than 16 rows cannot take the ring: the knob is inert.
    off = _ring_config()
    off.config["num_threads"] = [8, 4]
    assert spec.normalized_config(off).config["cute_dot_ring_mma"] is False
    off = _ring_config()
    off.config["cute_vector_widths"] = [1, 1]
    assert spec.normalized_config(off).config["cute_dot_ring_mma"] is False
    off = _ring_config(rows=8)
    assert spec.normalized_config(off).config["cute_dot_ring_mma"] is False
    # Inert knobs pin their companions to the defaults.
    assert spec.normalized_config(off).config["cute_dot_ring_stages"] == 3
    assert spec.normalized_config(off).config["cute_dot_ring_split"] == "k"


def test_stage_and_split_knobs_are_repaired() -> None:
    spec = _cpu_spec(
        gemv,
        (
            torch.empty(256, 4096, dtype=torch.float16),
            torch.empty(4096, dtype=torch.float16),
        ),
    )
    # 128 x 256 x 8 stages is 528 KB: the ring shrinks to the 3 stages that fit.
    repaired = spec.normalized_config(
        _ring_config(rows=128, chunk=256, threads=128, stages=8, split="m")
    ).config
    assert repaired["cute_dot_ring_mma"] is True
    assert repaired["cute_dot_ring_stages"] == 3
    # 32 rows are two atoms: four warps cannot split them, the K steps can.
    repaired = spec.normalized_config(
        _ring_config(rows=32, chunk=256, threads=128, stages=4, split="m")
    ).config
    assert repaired["cute_dot_ring_mma"] is True
    assert repaired["cute_dot_ring_split"] == "k"
    with pytest.raises(helion.exc.InvalidConfig):
        spec.normalized_config(_ring_config(stages=5))


def test_ring_stays_within_the_static_shared_memory_of_the_target() -> None:
    """The ring's stages are static ``cute.arch.alloc_smem`` allocations, of
    which libNVVM compiles 48 KiB below sm_90 whatever a block opts in to
    (``target_facts.static_smem_limit``).  There a geometry past the limit is
    repaired as one past the block's capacity is, to fewer stages where
    those fit and to no ring where none does, and the seeds are the
    geometries within it."""
    half = torch.float16
    args = (torch.empty(256, 4096, dtype=half), torch.empty(4096, dtype=half))
    # 64 x 256 in three stages with a K split's partial sums: 100,864 bytes,
    # and 67,584 in two; 32 x 256: 51,200 and 34,304; 32 x 128 in four
    # stages: 34,048.
    past = _ring_config()
    fewer = _ring_config(rows=32, chunk=256, threads=128, stages=3)
    within = _ring_config(rows=32, chunk=128, threads=64, stages=4)
    limit = SM8X_STATIC_SMEM_LIMIT_BYTES
    assert ring_mma_smem_budget(None, (8, 6)) == limit
    assert ring_mma_smem_budget(None, (9, 0)) == ring_mma_smem_budget(None, None)
    assert ring_mma_smem_budget(None, None) > limit
    key, stages = "cute_dot_ring_mma", "cute_dot_ring_stages"
    for capability, compiles in (((8, 6), False), ((9, 0), True)):
        with mock_cuda_unavailable():
            kernel = helion.kernel(gemv, backend="cute", static_shapes=True)
            bound = cpu_bind(kernel, args, capability=capability)
            spec = bound.config_spec
            assert spec.normalized_config(past).config[key] is compiles
            repaired = spec.normalized_config(fewer).config
            assert repaired[key] is True
            assert repaired[stages] == (3 if compiles else 2)
            assert spec.normalized_config(within).config[key] is True
            seeds = [
                seed
                for seed in spec.compiler_seed_configs
                if seed.config.get(key) is True
            ]
            assert seeds
            for seed in seeds:
                assert spec.normalized_config(seed).config[key] is True
            if not compiles:
                assert [seed.config["block_sizes"] for seed in seeds] == [[32, 128]]
                assert "_cute_ring_cp_async_16(" not in bound.to_code(past)
                assert "_cute_ring_cp_async_16(" in bound.to_code(fewer)
                assert "_cute_ring_cp_async_16(" in bound.to_code(within)


def test_ring_budget_is_the_per_block_maximum_of_the_final_check() -> None:
    """The search admits a ring by the shared memory the kernel's final check
    allows (``target_facts.max_smem_per_block``), so a ring it admits is one
    the kernel compiles: on an sm_120 target whose device cannot be queried
    that is 99 KiB, not the sm_100 parts' 227."""
    assert ring_mma_smem_budget(None, (12, 0)) == SM12X_MAX_SMEM_PER_BLOCK
    for capability in ((8, 6), (9, 0), (10, 0), (12, 0), None):
        assert ring_mma_smem_budget(None, capability) == max_smem_per_block(
            torch.device("cpu"), capability
        )
    half = torch.float16
    args = (torch.empty(256, 4096, dtype=half), torch.empty(4096, dtype=half))
    # 128 x 256 with an M split: 198,144 bytes in three stages and 132,096
    # in two, which an sm_100 part holds and an sm_120 part does not.
    config = _ring_config(rows=128, chunk=256, threads=128, stages=3, split="m")
    key = "cute_dot_ring_mma"
    for capability, fits in (((10, 0), True), ((12, 0), False)):
        with mock_cuda_unavailable():
            kernel = helion.kernel(gemv, backend="cute", static_shapes=True)
            bound = cpu_bind(kernel, args, capability=capability)
            assert bound.config_spec.normalized_config(config).config[key] is fits
            assert ("_cute_ring_cp_async_16(" in bound.to_code(config)) is fits


def test_fp32_dot_has_no_ring_knob() -> None:
    spec = _cpu_spec(
        gemv,
        (
            torch.empty(256, 4096, dtype=torch.float32),
            torch.empty(4096, dtype=torch.float32),
        ),
    )
    with pytest.raises(helion.exc.InvalidConfig):
        spec.normalized_config(_ring_config())
    assert "cute_dot_ring_mma" not in spec._flat_fields()


_BYTE_ROW_RINGS = [
    (torch.float16, "_cute_signed_bytes_to_f16_words", "_cute_mma_f16"),
    (torch.bfloat16, "_cute_signed_bytes_to_bf16_words", "_cute_mma_bf16"),
]


@pytest.mark.parametrize(("dtype", "convert", "mma"), _BYTE_ROW_RINGS, ids=str)
def test_signed_byte_rows_stream_through_the_ring(
    dtype: torch.dtype, convert: str, mma: str
) -> None:
    """Rows of signed bytes that the kernel converts to the vector's dtype
    (``w[m, k].to(x.dtype)``) stream through the ring as bytes, half the
    shared memory and half the cp.async packets of 16-bit rows, and convert
    on the way to the fragments."""
    code = _cpu_code(
        gemv_bytes,
        (torch.empty(256, 4096, dtype=torch.int8), torch.empty(4096, dtype=dtype)),
        _byte_ring_config(32, 256, 64, 4, "m"),
    )
    # 4 ring slots of a 32 x 256 byte row tile and a 256-element vector
    # chunk: (32 * 256 + 256 * 2) * 4 bytes, no partial sums on an M split.
    assert "cute.arch.alloc_smem(cutlass.Uint8, 34816, alignment=128)" in code
    assert "_cute_ring_cp_async_16(" in code
    assert "cute.arch.cp_async_wait_group(2)" in code
    assert "_cute_ring_sts_f32(" not in code
    # No ldmatrix: a lane reads the word of its four bytes of rows g and
    # g + 8 (8 rows of 256 bytes apart) and the exact packed conversion
    # makes its two fragment words of each; the vector's words are those of
    # the same four K positions.
    assert "_cute_ring_ldmatrix_x4(" not in code
    assert "+ _ring_boff + 2048)" in code
    assert f"_ring_a0, _ring_a2 = {convert}(_ring_wlo)" in code
    assert f"_ring_a1, _ring_a3 = {convert}(_ring_whi)" in code
    assert "+ _ring_xoff + 4)" in code
    assert code.count(f" = {mma}(") > 0
    assert code.count(f" = {convert}(") == 2 * code.count(f" = {mma}(")
    # No byte is extracted, converted or multiplied on its own.
    assert ".bitcast(cutlass.Int8)" not in code
    assert "_cute_grouped_reduce" not in code
    assert "_helion_vfold_acc" not in code


@pytest.mark.parametrize(
    ("rows", "chunk", "threads", "stages", "split", "smem"),
    [
        # A thread's K packet: a packed integer of 2 or 8 bytes, or the four
        # words of 16 (the test above reads 4).  Shared memory: the stages'
        # row tiles and vector chunks plus a K split's partial sums.
        (64, 256, 128, 3, "k", (64 * 256 + 512) * 3 + 4 * 64 * 4),
        (32, 512, 64, 3, "k", (32 * 512 + 1024) * 3 + 2 * 32 * 4),
        (16, 1024, 64, 3, "k", (16 * 1024 + 2048) * 3 + 2 * 16 * 4),
    ],
)
def test_byte_packets_of_every_width_take_the_ring(
    rows: int, chunk: int, threads: int, stages: int, split: str, smem: int
) -> None:
    """A row tail and a K tail: the packet's guard (the row's mask, the K
    bound) and each byte's own select under it become the ring's clamped
    rows and zero-filled tail packets."""
    code = _cpu_code(
        gemv_bytes,
        (
            torch.empty(250, 4000, dtype=torch.int8),
            torch.empty(4000, dtype=torch.bfloat16),
        ),
        _byte_ring_config(rows, chunk, threads, stages, split),
    )
    assert f"cute.arch.alloc_smem(cutlass.Uint8, {smem}, alignment=128)" in code
    assert "_cute_ring_cp_async_16_zfill(" in code
    assert "_cute_ring_ldmatrix_x4(" not in code
    assert " = _cute_signed_bytes_to_bf16_words(" in code
    assert " = _cute_mma_bf16(" in code
    assert ".bitcast(cutlass.Int8)" not in code
    assert "_cute_load_v16b_if(" not in code


def test_masked_signed_byte_rows_take_a_zero_rows_value() -> None:
    """Rows of signed bytes under an ``extra_mask`` of the row load stream
    like the others, and the epilogue stores a zero row's value for them
    (``test_masked_rows_take_a_zero_rows_value_where_they_are_stored``)."""
    code = _cpu_code(
        gemv_of_kept_byte_rows,
        (
            torch.empty(256, 4096, dtype=torch.int8),
            torch.empty(4096, dtype=torch.float16),
        ),
        _byte_ring_config(32, 256, 64, 4, "m"),
    )
    assert " = _cute_signed_bytes_to_f16_words(" in code
    assert "_cute_ring_cp_async_16_zfill(" not in code
    for line in (
        "if not v_3_copy_0_e0lo:\n",
        "_ring_val_e0lo = _ring_val_e0lo - _ring_val_e0lo\n",
        "while _ring_kz_e0lo < 4096:\n",
    ):
        assert line in code


def test_gathered_signed_byte_rows_take_the_ring() -> None:
    """examples/gather_gemv.py on one-byte weights (TritonBench's inputs)."""
    S = 4096
    code = _cpu_code(
        gather_gemv_bytes,
        (
            torch.empty(8, S, S, dtype=torch.int8),
            torch.zeros(2, dtype=torch.int64),
            torch.empty(S, dtype=torch.bfloat16),
        ),
        _byte_ring_config(32, 256, 64, 4, "m"),
    )
    assert "cute.arch.alloc_smem(cutlass.Uint8, 34816, alignment=128)" in code
    assert " = _cute_signed_bytes_to_bf16_words(" in code
    assert "_cute_ring_ldmatrix_x4(" not in code
    # The gathered row index is re-instantiated per packet row of the thread
    # (8 rows: 32 rows x 16 packets over 64 threads) and per stored row.
    assert code.count("idx.iterator") >= 8


def test_byte_rows_on_the_ring_need_the_packed_conversion_of_the_target() -> None:
    """The packed conversion to BF16 subtracts with ``sub.bf16x2``: a target
    below the capability its row names regenerates with the knob off."""
    args = (
        torch.empty(256, 4096, dtype=torch.int8),
        torch.empty(4096, dtype=torch.bfloat16),
    )
    convert, minimum = fragment_mma_dot._BYTE_ROW_CONVERSIONS["cutlass.BFloat16"]
    assert minimum == (9, 0)
    with patch.dict(
        fragment_mma_dot._BYTE_ROW_CONVERSIONS,
        {"cutlass.BFloat16": (convert, (10, 1))},
    ):
        code = _cpu_code(gemv_bytes, args, _byte_ring_config(32, 256, 64, 4, "m"))
    assert "_cute_ring_cp_async_16(" not in code
    assert "_cute_mma_" not in code
    assert "_cute_grouped_reduce" in code


@pytest.mark.parametrize("rows_dtype", [torch.float16, torch.int8], ids=str)
def test_ring_reads_64_bit_index_arithmetic(rows_dtype: torch.dtype) -> None:
    """``index_dtype=torch.int64`` (which a tensor of 2**31 elements also
    selects) spells the kernel's index arithmetic in 64-bit casts: the same
    streaming dot, on the same ring."""
    args = (
        torch.empty(256, 4096, dtype=rows_dtype),
        torch.empty(4096, dtype=torch.float16),
    )
    if rows_dtype is torch.int8:
        fn, config = gemv_bytes, _byte_ring_config(32, 256, 64, 4, "m")
    else:
        fn, config = gemv, _ring_config()
    off = helion.Config(**{**config.config, "cute_dot_ring_mma": False})
    generic = _cpu_code(fn, args, off, index_dtype=torch.int64)
    assert "cutlass.Int64(cute.arch.thread_idx()[0])" in generic
    assert "_cute_ring_cp_async_16(" not in generic
    code = _cpu_code(fn, args, config, index_dtype=torch.int64)
    assert "_cute_ring_cp_async_16(" in code
    assert " = _cute_mma_f16(" in code
    assert "_cute_grouped_reduce" not in code
    # These operands' rows, row stride and bytes along K are far below
    # 2**31: the ring's own address arithmetic is what it is under 32-bit
    # indices (``test_a_row_stride_past_2_31_elements_is_read_in_64_bits``,
    # ``test_k_offsets_past_2_31_bytes_are_64_bit_products``).
    narrow = _cpu_code(fn, args, config)
    for text in (code, narrow):
        assert "_ring_rowidx0 = cutlass.Int32(" in text
        assert "_ring_wrb = cutlass.Int64(cutlass.Int32(w.layout.stride[0])) * " in text
        assert " + cutlass.Int64((_ring_i + " in text
        assert "(cutlass.Int64(_ring_i + " not in text


# A K of this many 16-bit elements is more than 2**31 bytes; two rows of it
# are 2**31 elements, which gives the kernel 64-bit indices.
_K_PAST_2_31_BYTES = 2**30 + 4096


@pytest.mark.parametrize("rows_dtype", [torch.float16, torch.int8], ids=str)
def test_k_offsets_past_2_31_bytes_are_64_bit_products(
    rows_dtype: torch.dtype,
) -> None:
    """The byte offset of a chunk along K is its index times the chunk's
    bytes.  For an operand of 2**31 bytes or more along K the index is
    widened first (the 32-bit product would wrap): the vector here, and rows
    of 16-bit elements; the bytes of an int8 row stay below 2**31."""
    K = _K_PAST_2_31_BYTES
    args = (torch.empty(2, K, dtype=rows_dtype), torch.empty(K, dtype=torch.float16))
    if rows_dtype is torch.int8:
        fn, config = gemv_bytes, _byte_ring_config(16, 256, 128, 6, "k")
    else:
        fn, config = gemv, _ring_config()
    code = _cpu_code(fn, args, config)
    assert "_cute_ring_cp_async_16(" in code
    row_copy = next(
        line
        for line in code.split("for _ring_i in")[1].splitlines()
        if "_ring_rowptr0 + " in line
    )
    vector_copy = next(
        line
        for line in code.split("for _ring_i in")[1].splitlines()
        if "_ring_xbase + " in line
    )
    assert "_ring_xbase + (cutlass.Int64(_ring_i + " in vector_copy
    wide_rows = "_ring_rowptr0 + (cutlass.Int64(_ring_i + " in row_copy
    assert wide_rows is (rows_dtype is torch.float16)


def test_a_row_stride_past_2_31_elements_is_read_in_64_bits() -> None:
    """The ring reads the row index and the row stride in 32 bits where the
    row operand's extents fit them; their product is 64-bit.  Every other
    row of a table whose rows have 2**30 bytes and more lies 2**31 bytes and
    more from the next: that stride, and the index it multiplies, are read
    in 64 bits."""
    K = _K_PAST_2_31_BYTES
    x = torch.empty(K, dtype=torch.float16)
    config = _byte_ring_config(16, 256, 128, 6, "k")
    apart = _cpu_code(gemv_bytes, (torch.empty(4, K, dtype=torch.int8)[::2], x), config)
    assert "_cute_ring_cp_async_16(" in apart
    assert "_ring_rowidx0 = cutlass.Int64(" in apart
    assert "_ring_wrb = cutlass.Int64(cutlass.Int64(w.layout.stride[0])) * 1\n" in apart
    adjacent = _cpu_code(gemv_bytes, (torch.empty(2, K, dtype=torch.int8), x), config)
    assert "_cute_ring_cp_async_16(" in adjacent
    assert "_ring_rowidx0 = cutlass.Int32(" in adjacent
    assert (
        "_ring_wrb = cutlass.Int64(cutlass.Int32(w.layout.stride[0])) * 1\n" in adjacent
    )


def _ring_seed_shapes(
    fn: Callable[..., object], args: tuple[object, ...]
) -> list[tuple[int, int, int, int, str]]:
    """``(rows, chunk, stages, threads, split)`` of the ring heuristic's
    seeds, in order; each must keep the ring knob through normalization."""
    with mock_cuda_unavailable():
        kernel = helion.kernel(
            fn,
            backend="cute",
            static_shapes=True,
            ignore_warnings=[helion.exc.TensorOperationInWrapper],
        )
        bound = cpu_bind(kernel, args)
        assert bound.host_function is not None
        with bound.env, cpu_target():
            seeds = CuteGemvRingMmaHeuristic.get_seed_configs(
                bound.env, bound.host_function.device_ir
            )
        shapes = []
        for seed in seeds:
            normalized = bound.config_spec.normalized_config(seed).config
            assert normalized["cute_dot_ring_mma"] is True
            rows, chunk = seed.config["block_sizes"]
            threads = seed.config["num_threads"][1]
            assert seed.config["cute_vector_widths"] == [1, chunk // threads]
            shapes.append(
                (
                    rows,
                    chunk,
                    seed.config["cute_dot_ring_stages"],
                    threads,
                    seed.config["cute_dot_ring_split"],
                )
            )
        return shapes


def test_byte_rows_seed_their_own_ring_geometries() -> None:
    S = 2048
    idx = torch.zeros(2, dtype=torch.int64)
    x = torch.empty(S, dtype=torch.bfloat16)
    byte_shapes = _ring_seed_shapes(
        gather_gemv_bytes, (torch.empty(8, S, S, dtype=torch.int8), idx, x)
    )
    word_shapes = _ring_seed_shapes(
        gather_gemv, (torch.empty(8, S, S, dtype=torch.bfloat16), idx, x)
    )
    # 16-row tiles on four and on eight warps, then the deeper row tiles;
    # the geometries of 16-bit rows follow.
    assert byte_shapes[:4] == [
        (16, 256, 6, 128, "k"),
        (16, 512, 8, 256, "k"),
        (64, 256, 3, 64, "k"),
        (128, 256, 2, 128, "k"),
    ]
    assert byte_shapes[4:] == word_shapes
    assert len(set(byte_shapes)) == len(byte_shapes)


def test_ring_budget_counts_one_byte_per_row_element() -> None:
    spec = _cpu_spec(
        gemv_bytes,
        (
            torch.empty(256, 4096, dtype=torch.int8),
            torch.empty(4096, dtype=torch.bfloat16),
        ),
    )
    # 128 x 256 bytes x 8 stages is 266 KB with the vector chunks: the ring
    # shrinks to the 6 stages that fit (16-bit rows fit 3).
    repaired = spec.normalized_config(_byte_ring_config(128, 256, 128, 8, "m")).config
    assert repaired["cute_dot_ring_mma"] is True
    assert repaired["cute_dot_ring_stages"] == 6
    # 16 bytes per thread are the words of a byte packet.
    words = spec.normalized_config(_byte_ring_config(16, 1024, 64, 3, "k")).config
    assert words["cute_dot_ring_mma"] is True
    assert words["cute_vector_widths"] == [1, 16]


@pytest.mark.parametrize(
    "rows_dtype", [torch.bool, torch.uint8, torch.float32], ids=str
)
def test_converted_rows_other_than_signed_bytes_have_an_inert_ring_knob(
    rows_dtype: torch.dtype,
) -> None:
    """Only signed bytes have the packed conversion: for any other row
    dtype that the kernel converts to the vector's, the search neither
    offers nor seeds the knob, and a config that names it runs the knob-off
    code."""
    spec = _cpu_spec(
        gemv_bytes,
        (
            torch.empty(256, 4096, dtype=rows_dtype),
            torch.empty(4096, dtype=torch.bfloat16),
        ),
    )
    config = _byte_ring_config(32, 256, 64, 4, "m")
    assert spec.normalized_config(config).config["cute_dot_ring_mma"] is False
    assert not _offers_the_ring(spec)


def test_byte_rows_keep_the_scalar_dot_in_an_unversioned_aot_bundle() -> None:
    """The ring copies a byte row 16 bytes at aligned addresses, and an
    unversioned AOT bundle launches a binding's code for inputs at any base
    residue: there the knob is neither offered nor seeded for such rows and
    is inert in a config, which ran the scalar dot before.  A cache that
    takes the binding later finds its search laid out
    (``ConfigSpec.unversioned_aot_owner``): the knob stays offered and is
    inert in a config."""
    args = (
        torch.empty(256, 4096, dtype=torch.int8),
        torch.empty(4096, dtype=torch.bfloat16),
    )
    config = _byte_ring_config(32, 256, 64, 4, "m")
    spec = _cpu_spec(gemv_bytes, args)
    assert _offers_the_ring(spec)
    assert spec.normalized_config(config).config["cute_dot_ring_mma"] is True
    spec.unversioned_aot_owner = True
    assert _offers_the_ring(spec)
    assert spec.normalized_config(config).config["cute_dot_ring_mma"] is False
    spec = _cpu_spec(gemv_bytes, args, autotune_cache="AOTAutotuneCache")
    assert spec.unversioned_aot_bundle
    assert not _offers_the_ring(spec)
    assert spec.normalized_config(config).config["cute_dot_ring_mma"] is False


def _offers_the_ring(spec: Any) -> bool:
    """Whether the search has the ring knob, and a compiler seed turns it on."""
    key = "cute_dot_ring_mma"
    offered = key in spec._flat_fields()
    seeded = any(seed.config.get(key) is True for seed in spec.compiler_seed_configs)
    assert offered == seeded
    return offered


def test_search_offers_the_ring_where_the_device_runs_it() -> None:
    """Signed byte rows take the ring where the device has their packed
    conversion (``sub.bf16x2`` for a bf16 vector: sm_90), and a config's K
    packet must be one a tile lane loads: 16 elements of the vector are 32
    bytes, from sm_100 on."""
    rows = torch.empty(256, 4096, dtype=torch.int8)
    bf16 = (rows, torch.empty(4096, dtype=torch.bfloat16))
    fp16 = (rows, torch.empty(4096, dtype=torch.float16))
    narrow = _byte_ring_config(32, 256, 64, 4, "m")
    wide = _byte_ring_config(16, 1024, 64, 3, "k")
    key = "cute_dot_ring_mma"

    spec = _cpu_spec(gemv_bytes, bf16, capability=(8, 0))
    assert not _offers_the_ring(spec)
    assert spec.normalized_config(narrow).config[key] is False
    assert _offers_the_ring(_cpu_spec(gemv_bytes, fp16, capability=(8, 0)))

    spec = _cpu_spec(gemv_bytes, bf16, capability=(9, 0))
    assert _offers_the_ring(spec)
    assert spec.normalized_config(narrow).config[key] is True
    assert spec.normalized_config(wide).config[key] is False

    spec = _cpu_spec(gemv_bytes, bf16)
    assert _offers_the_ring(spec)
    assert spec.normalized_config(wide).config[key] is True


# ---- the decline contract, on the generic kernel text itself: the pass must
# refuse (and leave the body untouched) whenever the lowering it replaces is
# not the plain streaming dot.


def _generic_gather_text() -> str:
    """The knob-off code of ``gather_gemv`` (rolled rows, a K loop, the K lane
    loop with the plain lane base and the two masked packet loads)."""
    config = _ring_config()
    config.config["cute_dot_ring_mma"] = False
    return _cpu_code(
        gather_gemv,
        (
            torch.empty(8, 2048, 2048, dtype=torch.float16),
            torch.empty(2, dtype=torch.int32),
            torch.empty(2048, dtype=torch.float16),
        ),
        config,
    )


def _run_ring_pass(
    text: str,
    *,
    maybe_empty: tuple[str, ...] = (),
    geometry: dict[str, Any] | None = None,
    **tensors_of: Tensor,
) -> tuple[bool, bool]:
    """``(fired, untouched)`` of the ring pass on the kernel of ``text``, whose
    tensor arguments are the fixture's unless ``tensors_of`` names another.
    The binding shows an element of each but those of ``maybe_empty``, and
    ``geometry`` replaces the fixture's blocks, threads and stages."""
    from helion._compiler.ast_read_writes import HELION_LANE_LOOP_VAR_ATTR
    from helion._compiler.cute.ring_mma_dot import ring_mma_dot

    module = ast.parse(text)
    kernel = next(
        node
        for node in module.body
        if isinstance(node, ast.FunctionDef) and node.name.startswith("_helion_")
    )
    for node in ast.walk(kernel):
        if (
            isinstance(node, ast.For)
            and isinstance(node.target, ast.Name)
            and node.target.id.startswith("lane_")
        ):
            setattr(node, HELION_LANE_LOOP_VAR_ATTR, node.target.id)
    before = "\n".join(ast.unparse(stmt) for stmt in kernel.body)
    s = 2048
    shapes = {
        "w_view": torch.empty(8 * s, s, dtype=torch.float16),
        "x2": torch.empty(s, dtype=torch.float16).view(s, 1),
        "idx": torch.empty(2, dtype=torch.int32),
        "out": torch.empty(2 * s, 1, dtype=torch.float16),
        **tensors_of,
    }
    tensors = {arg.arg: shapes[arg.arg] for arg in kernel.args.args}
    counter = [0]

    def new_var(name: str) -> str:
        counter[0] += 1
        return f"{name}_{counter[0]}"

    body, fired = ring_mma_dot(
        kernel.body,
        **{
            "thread_block_dims": (128, 1, 1),
            "rows": 64,
            "chunk": 256,
            "stages": 3,
            "split": "k",
            **(geometry or {}),
        },
        k_block_var="_BLOCK_SIZE_1",
        tensors=tensors,
        aligned=set(tensors),
        nonempty=set(tensors) - set(maybe_empty),
        new_var=new_var,
        rows_block_var="_BLOCK_SIZE_0",
    )
    # Untouched: the returned statements are the kernel's own, and the
    # kernel's lists were not spliced (a declined pass must not mutate).
    after = "\n".join(ast.unparse(stmt) for stmt in body)
    own = "\n".join(ast.unparse(stmt) for stmt in kernel.body)
    return fired, after == before and own == before


def _replace_once(text: str, old: str, new: str) -> str:
    assert text.count(old) >= 1, old
    return text.replace(old, new, 1)


def test_generic_text_fixture_takes_the_ring() -> None:
    fired, untouched = _run_ring_pass(_generic_gather_text())
    assert fired and not untouched


def test_declines_a_shifted_k_coordinate() -> None:
    # The vector packet reads K shifted by 8: not the streaming order.
    text = _replace_once(
        _generic_gather_text(),
        "cutlass.Int32(lane_base_1) * cutlass.Int32(x2.layout.stride[0])",
        "cutlass.Int32(lane_base_1 + 8) * cutlass.Int32(x2.layout.stride[0])",
    )
    assert _run_ring_pass(text) == (False, True)


def test_declines_a_scaled_lane_base() -> None:
    # Every other K element: the lane base is not the plain K position.
    text = _replace_once(
        _generic_gather_text(),
        "lane_base_1 = tile_offset_1 + cutlass.Int32(cute.arch.thread_idx()[0]) * 2 + cutlass.Int32(lane_1) * 2",
        "lane_base_1 = tile_offset_1 + cutlass.Int32(cute.arch.thread_idx()[0]) * 4 + cutlass.Int32(lane_1) * 2",
    )
    assert _run_ring_pass(text) == (False, True)


def test_declines_a_k_mask_that_is_not_the_loop_extent() -> None:
    # The vector packet is masked at 1024 while the K loop runs to 2048: the
    # replaced lowering zeroed half of K, the ring would not.
    text = _generic_gather_text()
    vector_line = next(line for line in text.split("\n") if "x2.iterator" in line)
    assert "lane_base_1 < 2048" in vector_line
    text = text.replace(
        vector_line, vector_line.replace("lane_base_1 < 2048", "lane_base_1 < 1024")
    )
    assert _run_ring_pass(text) == (False, True)


def test_declines_a_masked_load_of_a_tensor_that_may_be_empty(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # A masked load reads without its branch: a row that fails its predicate
    # streams row 0 of the row operand, and the row's masked gather reads the
    # first index.  A valid program can mask every element of a tensor
    # without elements (an ``extra_mask``), which has neither.
    text = _generic_gather_text()
    for name, empty in (
        ("w_view", torch.empty(0, 2048, dtype=torch.float16)),
        ("idx", torch.empty(0, dtype=torch.int32)),
    ):
        caplog.clear()
        with caplog.at_level(
            logging.DEBUG, logger="helion._compiler.cute.ring_mma_dot"
        ):
            assert _run_ring_pass(text, **{name: empty}) == (False, True)
        assert f"a masked load reads the first element of {name}" in caplog.text


def test_declines_a_masked_load_the_binding_shows_no_element_of(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # The static extents of a tensor are not all that says it holds an
    # element: code that runs without the binding's dispatch guards meets
    # extents that came from a size only the binding fixes.  The pass takes
    # the tensors that hold one in every call the code serves from its
    # caller, and declines for a row operand and for a gathered index list
    # that are not among them.
    text = _generic_gather_text()
    for name in ("w_view", "idx"):
        caplog.clear()
        with caplog.at_level(
            logging.DEBUG, logger="helion._compiler.cute.ring_mma_dot"
        ):
            assert _run_ring_pass(text, maybe_empty=(name,)) == (False, True)
        assert f"a masked load reads the first element of {name}" in caplog.text


@pytest.mark.parametrize(
    ("dtype", "config"),
    [
        (torch.float16, _ring_config()),
        (torch.int8, _byte_ring_config(32, 256, 64, 4, "m")),
    ],
    ids=["half", "bytes"],
)
def test_ring_reads_no_first_element_without_dispatch_guards(
    dtype: torch.dtype, config: helion.Config
) -> None:
    # The index list is a copy that the wrapper makes; its extent is a
    # literal that comes from a specialized size.  The binding's own launches
    # come with that size, so the list holds an element and the ring reads
    # its first one for a row whose gather is masked off.  The graph that
    # Inductor renders the kernel into guards no specialized size and serves
    # a list without elements too: there the ring declines, and the gather
    # stays a load behind its mask.
    #
    # Rows of bytes had no ring before theirs.  With a masked gather they
    # take it only where the first row of a launch makes that load by its
    # position (``test_masked_gathers_that_the_first_row_makes``).  Under
    # the ``extra_mask`` of this gather, which is on data, it need not: the
    # gather stays behind its mask in the binding's own code as well.
    x_dtype = dtype if dtype.is_floating_point else torch.bfloat16
    with mock_cuda_unavailable():
        bound = cpu_bind(
            helion.kernel(
                gemv_of_listed_rows_of_two,
                backend="cute",
                static_shapes=False,
                autotune_effort="none",
                ignore_warnings=[helion.exc.TensorOperationInWrapper],
            ),
            (
                torch.zeros(128, 4096, dtype=dtype),
                torch.zeros(256, dtype=torch.int32),
                torch.zeros(256, dtype=torch.int32),
                torch.zeros(2048, dtype=x_dtype),
            ),
        )
        own = bound.to_code(config)
        with bound.env.without_dispatch_guards():
            unguarded = bound.to_code(config)
    first_index = " else listed.iterator + cutlass.Int32(0) * "
    for code in (unguarded,) if dtype.is_floating_point else (unguarded, own):
        assert "_cute_ring_cp_async_16(" not in code
        assert first_index not in code
        assert ".load() if " in code and " else cutlass.Int32(0)" in code
    if dtype.is_floating_point:
        assert "_cute_ring_cp_async_16(" in own
        assert first_index in own


def _row_pointers(code: str) -> list[str]:
    """The statements of ``code`` that give a ring its row pointers."""
    return [
        line.strip()
        for line in code.split("\n")
        if line.strip().startswith("_ring_rowptr")
    ]


@pytest.mark.parametrize(
    ("fn", "args"),
    [
        (gemv_of_kept_byte_rows, lambda w, x: (w, x)),
        (gemv_of_odd_byte_rows, lambda w, x: (w, x)),
        (
            gemv_of_flagged_byte_rows,
            lambda w, x: (w, torch.zeros(256, dtype=torch.int32), x),
        ),
        (gemv_of_the_first_byte_rows, lambda w, x: (w, x, 128)),
    ],
    ids=["even-rows", "odd-rows", "flagged-rows", "first-n-rows"],
)
def test_a_byte_row_that_fails_its_mask_streams_the_vector(
    fn: Callable[..., object],
    args: Callable[[Tensor, Tensor], tuple[object, ...]],
) -> None:
    # Rows of bytes had no ring before theirs.  A 16-bit row that fails its
    # mask streams row 0 of the row operand, and the operand's extents in
    # the trace do not show that the call at hand holds that row
    # (KNOWN_GAPS.md, dispatch-does-not-key-guarded-values).  A byte row
    # streams bytes of the vector, which every row of the code without the
    # ring reads: the ring adds no read of the row operand to a launch,
    # whatever the mask is on (the row's position, data, an argument) and
    # whether or not the first row of the launch meets it.
    code = _cpu_code(
        fn,
        args(
            torch.empty(256, 4096, dtype=torch.int8),
            torch.empty(4096, dtype=torch.float16),
        ),
        _byte_ring_config(32, 256, 64, 4, "m"),
    )
    assert "_cute_ring_cp_async_16(" in code, code
    assert "_cute_mma_f16(" in code, code
    pointers = _row_pointers(code)
    assert pointers, code
    for line in pointers:
        assert " = (_ring_wg if " in line, line
        assert " else _ring_xg) + cutlass.Int64(_ring_rowidx" in line, line


def test_a_failing_byte_row_streams_the_vector_from_its_own_k_start() -> None:
    """A K loop that starts at column 2048.  The row's range starts 2048
    bytes into a row and the vector's 4096 bytes into the vector, whose
    elements have two bytes.  A row that fails its mask streams the vector
    from the vector's start: bytes that the code without the ring reads."""
    code = _cpu_code(
        gemv_of_odd_byte_rows_from_a_column,
        (
            torch.empty(256, 4096, dtype=torch.int8),
            torch.empty(4096, dtype=torch.float16),
        ),
        _byte_ring_config(32, 256, 64, 4, "m"),
    )
    assert "_cute_ring_cp_async_16(" in code
    assert "_ring_xbase = _ring_xg + cutlass.Int64(4096)\n" in code
    pointers = _row_pointers(code)
    assert pointers, code
    for line in pointers:
        assert " else _ring_xg + cutlass.Int64(2048)) + cutlass.Int64(_ring_" in line
        assert line.endswith(" * _ring_wrb + cutlass.Int64(2048)"), line


def test_a_16_bit_row_that_fails_its_mask_streams_row_0() -> None:
    """The ring of 16-bit rows is the one that they had: the base of a row
    pointer is the row operand's, and a row that fails its mask has the
    index 0."""
    code = _cpu_code(
        gemv_of_kept_rows,
        (
            torch.empty(256, 4096, dtype=torch.float16),
            torch.empty(4096, dtype=torch.float16),
        ),
        _ring_config(),
    )
    pointers = _row_pointers(code)
    assert pointers, code
    for line in pointers:
        assert " = _ring_wg + cutlass.Int64(_ring_rowidx" in line, line
    assert " else cutlass.Int32(0)\n" in code
    assert "_ring_xg)" not in code


@pytest.mark.parametrize(
    ("expr", "value"),
    [
        # The row's position and what the kernel computes from it: integers,
        # and the truth values of their comparisons.
        ("tile_offset_0 + 3", 3),
        ("cutlass.Int64(indices_0) * 2 + v_0", 4096),
        ("indices_0 < 250", True),
        ("cutlass.Int32(indices_0 // v_0) < 2", True),
        ("operator.eq(_cute_python_mod(cutlass.Int32(indices_0), 2), 1)", False),
        ("mask_0 and not operator.ge(tile_offset_0, 32)", True),
        ("mask_0 and True", True),
        # No arithmetic of the position: a loaded value, an argument, a
        # thread index, a name that the kernel assigns twice.
        ("gathered < 250", None),
        ("indices_0 < n", None),
        ("cute.arch.thread_idx()[0] < 4", None),
        ("twice < 250", None),
        ("mask_0 or gathered", None),
        # Values that the code's 32-bit arithmetic would not give.
        ("(indices_0 - 1) // 2 < 1", None),
        ("indices_0 + 2147483647 + 1 > 0", None),
        # A constant that an index cast narrows to another value (-1 here).
        ("indices_0 < cutlass.Int32(4294967295)", None),
        ("indices_0 < 4294967295", None),
        ("indices_0 < cutlass.Int64(2147483647)", True),
        # An integer under ``and``, ``or`` or ``not``: the DSL gives the
        # operand that decides (2 here, where a truth value would be 1).
        ("(tile_offset_0 + 2 or tile_offset_0 + 3) == 1", None),
        ("mask_0 and v_0", None),
        ("not tile_offset_0", None),
        # A truth value in arithmetic, in a comparison or under a cast: the
        # DSL makes the sum of two a truth value again, and orders them as
        # signed one-bit integers.
        ("(indices_0 < 250) + (indices_0 < 300) == 2", None),
        ("(indices_0 < 250) < (indices_0 < 300)", None),
        ("(indices_0 < 250) == (indices_0 < 300)", None),
        ("cutlass.Int32(indices_0 < 250) == 1", None),
    ],
)
def test_first_row_value(expr: str, value: int | None) -> None:
    """What a mask is at block 0, lane 0 of the row loop, from the names
    that the kernel assigns once."""
    kernel = ast.parse(
        """
def kernel(idx, n):
    pid_0 = cutlass.Int32(cute.arch.block_idx()[0])
    tile_offset_0 = pid_0 * _BLOCK_SIZE_0
    v_0 = 4096
    twice = 0
    twice = 1
    for lane_0 in range(32):
        indices_0 = tile_offset_0 + cutlass.Int32(lane_0)
        mask_0 = indices_0 < 250
        gathered = (idx.iterator + cutlass.Int32(indices_0)).load()
"""
    ).body[0]
    assert isinstance(kernel, ast.FunctionDef)
    position = len(kernel.body) - 1
    definitions = _once_assigned(kernel.body, position, kernel.body[position], {})
    definitions["_BLOCK_SIZE_0"] = ast.Constant(value=32)
    definitions["lane_0"] = ast.Constant(value=0)
    result = _first_row_value(ast.parse(expr, mode="eval").body, definitions)
    # An integer or a truth value: 1 is not True here.
    assert type(result) is type(value)
    assert result == value


class _ChainDefinitions(dict[str, ast.expr]):
    """The definitions of two chains of names over ``indices_0 = 0``, each
    made when it is looked up, with a count of the lookups of each name:
    ``v_k`` reads the name before it twice (``v_{k-1} + v_{k-1}``), and
    ``w_k`` adds 24 ones to the name before it, a left-associated sum with
    24 operations above that name."""

    def __init__(self) -> None:
        super().__init__(indices_0=ast.Constant(value=0))
        self.lookups: collections.Counter[str] = collections.Counter()

    def get(self, key: str, default: ast.expr | None = None) -> ast.expr | None:
        self.lookups[key] += 1
        if key not in self:
            chain, level = key.split("_")
            before = f"{chain}_{int(level) - 1}"
            if level == "0":
                text = "indices_0"
            elif chain == "v":
                text = f"{before} + {before}"
            else:
                text = before + " + 1" * 24
            self[key] = ast.parse(text, mode="eval").body
        return super().get(key, default)


def test_first_row_value_evaluates_each_name_of_a_chain_once() -> None:
    """Names that each read the one before twice: the evaluation looks each
    definition up once, where a chain of 12 takes 2**12 walks of the first
    name otherwise, and the deepest one that it follows 2**48.  A walk past
    ``_FIRST_ROW_DEPTH`` levels has no value, whether names or operations
    nest that deep."""
    definitions = _ChainDefinitions()

    def lookups_of(name: str, value: bool | None) -> int:
        """The names that the evaluation of ``name < 1`` looks up, each of
        them once."""
        definitions.lookups.clear()
        expr = ast.parse(f"{name} < 1", mode="eval").body
        assert _first_row_value(expr, definitions) is value
        assert set(definitions.lookups.values()) == {1}
        return len(definitions.lookups)

    # ``v_k`` down to ``v_0`` and ``indices_0`` are k + 2 names, and the
    # constant of ``indices_0`` is at level 2 * k + 3 below the comparison.
    assert lookups_of("v_12", True) == 14
    deepest = (_FIRST_ROW_DEPTH - 3) // 2
    assert lookups_of(f"v_{deepest}", True) == deepest + 2
    assert lookups_of(f"v_{deepest + 1}", None) == deepest + 3
    assert lookups_of("v_5000", None) == _FIRST_ROW_DEPTH // 2
    # 25 levels a name: three names evaluate, sixty do not, nor do 5,000.
    assert lookups_of("w_3", False) == 5
    assert lookups_of("w_60", None) <= _FIRST_ROW_DEPTH
    assert lookups_of("w_5000", None) <= _FIRST_ROW_DEPTH


def test_declines_a_row_operand_that_does_not_hold_the_k_range(
    caplog: pytest.LogCaptureFixture,
) -> None:
    # A row that fails its predicate streams the K range of row 0 in its
    # place, whatever the row packet's own K mask.  A valid program can mask
    # every row of a table narrower than the vector (an ``extra_mask``), so
    # the row operand has to hold the range: here its rows have 16 elements
    # of the 2048.
    text = _generic_gather_text()
    row_line = next(line for line in text.split("\n") if "w_view.iterator" in line)
    assert "lane_base_1 < 2048" in row_line
    narrow = torch.empty(8 * 2048, 16, dtype=torch.float16)
    with caplog.at_level(logging.DEBUG, logger="helion._compiler.cute.ring_mma_dot"):
        assert _run_ring_pass(text, w_view=narrow) == (False, True)
    assert "the row operand does not hold the K range" in caplog.text


def test_declines_a_store_reading_a_lane_body_value() -> None:
    text = _replace_once(
        _generic_gather_text(),
        "cutlass.Float16(acc)",
        "cutlass.Float16(acc + cutlass.Float32(load_1))",
    )
    assert _run_ring_pass(text) == (False, True)


def test_declines_two_candidate_row_loops_untouched() -> None:
    text = _generic_gather_text()
    module = ast.parse(text)
    kernel = next(
        node
        for node in module.body
        if isinstance(node, ast.FunctionDef) and node.name.startswith("_helion_")
    )
    row_loop = next(
        node
        for node in kernel.body
        if isinstance(node, ast.For) and ast.unparse(node.target) == "lane_0"
    )
    kernel.body.append(ast.parse(ast.unparse(row_loop)).body[0])
    assert _run_ring_pass(ast.unparse(module)) == (False, True)


def _under_an_if(text: str) -> str:
    """``text`` with the row loop of its kernel under ``if True:``."""
    module = ast.parse(text)
    kernel = next(
        node
        for node in module.body
        if isinstance(node, ast.FunctionDef) and node.name.startswith("_helion_")
    )
    position = next(
        index
        for index, node in enumerate(kernel.body)
        if isinstance(node, ast.For) and ast.unparse(node.target) == "lane_0"
    )
    kernel.body[position] = ast.If(
        test=ast.Constant(value=True), body=[kernel.body[position]], orelse=[]
    )
    return ast.unparse(ast.fix_missing_locations(module))


def test_a_masked_gather_of_byte_rows_needs_its_row_loop_in_the_kernel_itself() -> None:
    # The first row of a launch is lane 0 of a row loop that block 0 runs: a
    # statement of the kernel itself.  Rows of bytes whose ring would send a
    # masked gather to its tensor's first element take no ring from a nested
    # loop, which shows no such row.  Byte rows without a gather keep the
    # ring there, as 16-bit rows keep theirs: a byte row that fails its mask
    # reads the vector.
    config = _byte_ring_config(32, 256, 64, 4, "m")
    config.config["cute_dot_ring_mma"] = False
    geometry = {
        "thread_block_dims": (64, 1, 1),
        "rows": 32,
        "chunk": 256,
        "stages": 4,
        "split": "m",
        "target_device_capability": (10, 0),
    }
    S = 4096
    gathered = _cpu_code(
        gather_gemv_bytes,
        (
            torch.empty(8, S, S, dtype=torch.int8),
            torch.zeros(2, dtype=torch.int64),
            torch.empty(S, dtype=torch.bfloat16),
        ),
        config,
    )
    assert "if cutlass.Int32(v_1) < 2 else cutlass.Int64(0)" in gathered
    tensors = {
        "w_view": torch.empty(8 * S, S, dtype=torch.int8),
        "x2": torch.empty(S, 1, dtype=torch.bfloat16),
        "idx": torch.empty(2, dtype=torch.int64),
        "out": torch.empty(2 * S, 1, dtype=torch.bfloat16),
    }
    assert _run_ring_pass(gathered, geometry=geometry, **tensors) == (True, False)
    nested = _under_an_if(gathered)
    assert _run_ring_pass(nested, geometry=geometry, **tensors) == (False, True)
    ragged = _cpu_code(
        gemv_bytes,
        (
            torch.empty(250, 4096, dtype=torch.int8),
            torch.empty(4096, dtype=torch.bfloat16),
        ),
        config,
    )
    assert "mask_0 = indices_0 < 250" in ragged
    tensors = {
        "w": torch.empty(250, 4096, dtype=torch.int8),
        "x2": torch.empty(4096, 1, dtype=torch.bfloat16),
        "out": torch.empty(250, 1, dtype=torch.bfloat16),
    }
    for text in (ragged, _under_an_if(ragged)):
        assert _run_ring_pass(text, geometry=geometry, **tensors) == (True, False)
    assert _run_ring_pass(_under_an_if(_generic_gather_text())) == (True, False)


def test_masked_gathers_that_the_first_row_makes() -> None:
    """A gather that the ring sends to its tensor's first element where its
    mask fails, with the ``if`` tests that it runs under: each conjunct has
    to hold at the first row by the row's position."""
    from helion._compiler.cute.ring_mma_dot import _gathers_with_guards
    from helion._compiler.cute.ring_mma_dot import _made_by_the_first_row

    def gather(name: str, index: str, mask: str) -> str:
        address = f"idx.iterator + cutlass.Int32({index}) * cutlass.Int32(idx.layout.stride[0])"
        return f"{name} = ({address}).load() if {mask} else cutlass.Int32(0)"

    body = ast.parse(
        "\n".join(
            [
                gather("at_position", "pos", "cutlass.Int32(pos) < 2"),
                gather("at_value", "value", "cutlass.Int32(value) < 2"),
                gather("past_the_end", "shifted", "cutlass.Int32(shifted) < 2"),
                gather("kept", "pos", "keep"),
                "if mask_0:",
                "    " + gather("under_the_tile_mask", "pos", "cutlass.Int32(pos) < 2"),
                "else:",
                "    " + gather("under_an_else", "pos", "cutlass.Int32(pos) < 2"),
                "for step in range(2):",
                "    " + gather("in_a_loop", "pos", "cutlass.Int32(pos) < 2"),
            ]
        )
    ).body
    definitions = {
        name: ast.parse(value, mode="eval").body
        for name, value in {
            "pos": "tile_offset_0 + cutlass.Int32(lane_0)",
            "tile_offset_0": "cutlass.Int32(cute.arch.block_idx()[0]) * 32",
            "lane_0": "0",
            "shifted": "pos + 5",
            "mask_0": "pos < 250",
            "value": "(table.iterator + cutlass.Int32(pos)).load()",
        }.items()
    }
    made = {}
    for under, value, _ in _gathers_with_guards(body):
        (name,) = (
            ast.unparse(stmt.targets[0])
            for stmt in ast.walk(ast.Module(body=body, type_ignores=[]))
            if isinstance(stmt, ast.Assign) and stmt.value is value
        )
        made[name] = under is not None and _made_by_the_first_row(
            [*under, value.test], definitions
        )
    assert made == {
        # Row 0 reads element 0.
        "at_position": True,
        # A loaded index: the position does not say whether its bound holds.
        "at_value": False,
        # Row 0 fails the bound: index 5 of 2.
        "past_the_end": False,
        # A mask on data.
        "kept": False,
        "under_the_tile_mask": True,
        "under_an_else": False,
        "in_a_loop": False,
    }


_needs_mma = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() < (8, 0),
    reason="mma.sync m16n8k16 and cp.async need compute capability 8.0",
)
# A ring that no stage count brings under 48 KiB is more static shared
# memory than a target below sm_90 compiles: there the kernel is generated
# without the knob, which a test that looks for the ring in the code cannot
# take.
_needs_static_smem_past_48k = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() < (9, 0),
    reason="more than 48 KiB of static shared memory needs compute capability 9.0",
)


@pytest.mark.cuda
@_needs_mma
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
@pytest.mark.parametrize(
    ("rows", "chunk", "threads", "stages", "split"),
    [
        pytest.param(64, 256, 128, 3, "k", marks=_needs_static_smem_past_48k),
        (32, 128, 64, 4, "k"),
        pytest.param(64, 256, 64, 3, "m", marks=_needs_static_smem_past_48k),
    ],
)
def test_gemv_ring_matches_torch(
    dtype: torch.dtype, rows: int, chunk: int, threads: int, stages: int, split: str
) -> None:
    torch.manual_seed(0)
    w = torch.randn(256, 4096, device=DEVICE, dtype=dtype)
    x = torch.randn(4096, device=DEVICE, dtype=dtype)
    kernel = helion.kernel(
        gemv,
        backend="cute",
        static_shapes=True,
        config=_ring_config(rows, chunk, threads, stages, split),
    )
    code = kernel.bind((w, x)).to_triton_code(kernel.configs[0])
    assert "_cute_ring_cp_async_16(" in code
    out = kernel(w, x)
    expected = (w.float() @ x.float()).to(dtype)
    torch.testing.assert_close(out.float(), expected.float(), rtol=1e-2, atol=1e-1)


@pytest.mark.cuda
@_needs_mma
@pytest.mark.parametrize(
    ("m", "k"),
    [(256, 4160), (100, 4096), (48, 1000), (17, 1000), (1, 1000), (48, 1004)],
)
def test_gemv_ring_ragged_extents_match_torch(m: int, k: int) -> None:
    """K past the last whole chunk (zero-filled packets, a partial MMA step),
    rows past the last whole tile (clamped rows, guarded stores); a tile under
    16 rows cannot form an MMA atom and a row stride that is not 16-byte
    aligned cannot be a cp.async packet: the knob is inert and the fallback
    runs."""
    torch.manual_seed(0)
    w = torch.randn(m, k, device=DEVICE, dtype=torch.float16)
    x = torch.randn(k, device=DEVICE, dtype=torch.float16)
    kernel = helion.kernel(
        gemv,
        backend="cute",
        static_shapes=True,
        config=_ring_config(rows=32, chunk=256, threads=128, stages=3, split="k"),
    )
    code = kernel.bind((w, x)).to_triton_code(kernel.configs[0])
    assert ("_cute_ring_cp_async_16" in code) == (m >= 16 and (k * 2) % 16 == 0)
    out = kernel(w, x)
    expected = (w.float() @ x.float()).to(torch.float16)
    torch.testing.assert_close(out.float(), expected.float(), rtol=1e-2, atol=1e-1)


@pytest.mark.cuda
@_needs_mma
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=str)
@pytest.mark.parametrize("split", ["k", "m"])
def test_ring_gives_masked_rows_a_zero_rows_value(
    dtype: torch.dtype, split: str
) -> None:
    """Rows under an ``extra_mask`` of the row load, with a row tail and a K
    tail: the masked rows' results are those of rows of zeros, as the scalar
    dot stores them (the ring stored the dot of row 0 for them)."""
    torch.manual_seed(0)
    w = torch.randn(250, 4000, device=DEVICE, dtype=dtype)
    x = torch.randn(4000, device=DEVICE, dtype=dtype)
    kernel = helion.kernel(
        gemv_of_kept_rows,
        backend="cute",
        static_shapes=True,
        config=_ring_config(rows=32, chunk=128, threads=64, stages=3, split=split),
    )
    code = kernel.bind((w, x)).to_triton_code(kernel.configs[0])
    assert "_cute_ring_cp_async_16(" in code
    out = kernel(w, x)
    expected = (w.float() @ x.float()).to(dtype)
    expected[1::2] = 0
    assert torch.count_nonzero(out[1::2]) == 0
    torch.testing.assert_close(out.float(), expected.float(), rtol=1e-2, atol=1e-1)
    # Zero times an infinity is a NaN: the masked rows of a vector that is
    # not finite, which the dot of row 0 (an infinity or a NaN) announces.
    x_inf = x.clone()
    x_inf[1234] = float("inf")
    out = kernel(w, x_inf)
    assert torch.isnan(out[1::2]).all()
    kept = w[0::2].float() @ x_inf.float()
    torch.testing.assert_close(
        out[0::2].float(), kept.to(dtype).float(), rtol=1e-2, atol=1e-1, equal_nan=True
    )
    # A row 0 that is not finite says nothing about the vector: its dot is
    # stored, and the masked rows are zeros all the same.
    for value in (float("nan"), float("inf")):
        w_bad = w.clone()
        w_bad[0, 7] = value
        out = kernel(w_bad, x)
        assert not torch.isfinite(out[0])
        assert torch.count_nonzero(out[1::2]) == 0
    if dtype is torch.bfloat16:
        # Finite operands whose dot overflows fp32 look the same to the
        # accumulated value; the zero row's products settle it: zeros.
        w_big = w.clone()
        w_big[0] = 1e30
        out = kernel(w_big, torch.full_like(x, 1e30))
        assert torch.isinf(out[0])
        assert torch.count_nonzero(out[1::2]) == 0


@pytest.mark.cuda
@_needs_mma
def test_ring_stores_zeros_for_the_padding_of_an_index_list() -> None:
    """An index that an ``extra_mask`` of the row load takes out need not be
    in the table: the padding of an index list streams row 0 and is stored
    as zeros, between rows that are stored as they are."""
    torch.manual_seed(0)
    w = torch.randn(300, 4000, device=DEVICE, dtype=torch.float16)
    idx = torch.randint(0, 300, (250,), device=DEVICE, dtype=torch.int32)
    idx[1::2] = 300
    x = torch.randn(4000, device=DEVICE, dtype=torch.float16)
    kernel = helion.kernel(
        gemv_of_listed_rows,
        backend="cute",
        static_shapes=True,
        config=_ring_config(rows=32, chunk=128, threads=64, stages=3),
    )
    code = kernel.bind((w, idx, x)).to_triton_code(kernel.configs[0])
    assert "_cute_ring_cp_async_16(" in code
    out = kernel(w, idx, x)
    assert torch.count_nonzero(out[1::2]) == 0
    expected = (w[idx[0::2].long()].float() @ x.float()).to(torch.float16)
    torch.testing.assert_close(
        out[0::2].float(), expected.float(), rtol=1e-2, atol=1e-1
    )
    # A table without rows, where every listed row is padding: there is no
    # row 0 to stream, so the ring declines, and the table's loads stay
    # scalar behind their predicate.
    empty = torch.empty(0, 4000, device=DEVICE, dtype=torch.float16)
    padding = torch.zeros(250, device=DEVICE, dtype=torch.int32)
    code = kernel.bind((empty, padding, x)).to_triton_code(kernel.configs[0])
    assert "_cute_ring_cp_async_16(" not in code
    out = kernel(empty, padding, x)
    assert out.shape == (250,)
    assert torch.count_nonzero(out) == 0


@pytest.mark.cuda
@_needs_mma
@_needs_static_smem_past_48k
def test_masked_gather_gemv_ring_matches_torch() -> None:
    torch.manual_seed(0)
    w = torch.randn(8, 2048, 2048, device=DEVICE, dtype=torch.float16)
    idx = torch.randint(1, 8, (2,), device=DEVICE, dtype=torch.int32)
    x = torch.randn(2048, device=DEVICE, dtype=torch.float16)
    kernel = helion.kernel(
        masked_gather_gemv,
        backend="cute",
        static_shapes=True,
        config=_ring_config(rows=64, chunk=256, threads=128, stages=3, split="k"),
        ignore_warnings=[helion.exc.TensorOperationInWrapper],
    )
    code = kernel.bind((w, idx, x)).to_triton_code(kernel.configs[0])
    assert "_cute_ring_cp_async_16(" in code
    out = kernel(w, idx, x)
    rows = torch.arange(2 * 2048, device=DEVICE)
    gathered = torch.where(rows % 2 == 0, idx[rows // 2048].long(), 0)
    expected = (
        w.view(8 * 2048, 2048)[gathered * 2048 + rows % 2048].float() @ x.float()
    ).to(torch.float16)
    torch.testing.assert_close(out.view(-1), expected, rtol=1e-2, atol=1e-1)


@pytest.mark.cuda
@_needs_mma
def test_gather_gemv_ring_matches_torch() -> None:
    torch.manual_seed(0)
    w = torch.randn(8, 2048, 2048, device=DEVICE, dtype=torch.float16)
    idx = torch.randint(0, 8, (2,), device=DEVICE, dtype=torch.int32)
    x = torch.randn(2048, device=DEVICE, dtype=torch.float16)
    kernel = helion.kernel(
        gather_gemv,
        backend="cute",
        static_shapes=True,
        config=_ring_config(rows=64, chunk=256, threads=128, stages=3, split="k"),
        ignore_warnings=[helion.exc.TensorOperationInWrapper],
    )
    out = kernel(w, idx, x)
    expected = (w[idx].float() @ x.float()).to(torch.float16)
    torch.testing.assert_close(out, expected, rtol=1e-2, atol=1e-1)


_needs_byte_conversion = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() < (9, 0),
    reason="the packed byte conversion to BF16 needs compute capability 9.0",
)
# 16 elements of the half-precision vector per thread are a 32-byte packet,
# which a tile lane loads from sm_100 on; below it the vector stays on scalar
# loads and the kernel is generated again without the knob.
_needs_32_byte_packets = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability() < (10, 0),
    reason="a 32-byte tile packet needs compute capability 10.0",
)


@pytest.mark.cuda
@_needs_byte_conversion
@pytest.mark.parametrize(
    ("dtype", "rows", "chunk", "threads", "stages", "split"),
    [
        # Both dtypes and both warp splits over the four packet widths (4,
        # 2, 8 and 16 bytes per thread).
        (torch.float16, 32, 256, 64, 4, "m"),
        (torch.bfloat16, 64, 256, 128, 3, "k"),
        (torch.float16, 32, 512, 64, 3, "k"),
        pytest.param(
            torch.bfloat16, 16, 1024, 64, 3, "k", marks=_needs_32_byte_packets
        ),
    ],
    ids=str,
)
def test_gemv_of_signed_bytes_on_the_ring_matches_torch(
    dtype: torch.dtype, rows: int, chunk: int, threads: int, stages: int, split: str
) -> None:
    """Every byte value, a row tail and a K tail: the conversion is exact and
    so is each product, so the result is the fp32 sum's rounding."""
    torch.manual_seed(0)
    w = torch.randint(-128, 128, (250, 4000), device=DEVICE, dtype=torch.int8)
    w[0, :256] = torch.arange(-128, 128, device=DEVICE, dtype=torch.int8)
    x = torch.randn(4000, device=DEVICE, dtype=dtype)
    kernel = helion.kernel(
        gemv_bytes,
        backend="cute",
        static_shapes=True,
        config=_byte_ring_config(rows, chunk, threads, stages, split),
    )
    code = kernel.bind((w, x)).to_triton_code(kernel.configs[0])
    assert "_cute_ring_cp_async_16(" in code
    assert " = _cute_signed_bytes_to_" in code
    out = kernel(w, x)
    expected = (w.double() @ x.double()).to(dtype)
    torch.testing.assert_close(out.float(), expected.float(), rtol=2e-2, atol=1.0)
    # One-hot vectors read single columns back, in every row: each byte
    # sits at its own row and K position of the fragments (the lanes of a
    # K step, its neighbors, a chunk boundary, the K tail).
    for position in (0, 1, 2, 3, 5, 15, 16, 255, 256, 3999):
        probe = torch.zeros(4000, device=DEVICE, dtype=dtype)
        probe[position] = 1.0
        assert torch.equal(kernel(w, probe), w[:, position].to(dtype))


@pytest.mark.cuda
@_needs_byte_conversion
def test_gather_gemv_of_signed_bytes_on_the_ring_matches_torch() -> None:
    torch.manual_seed(0)
    S = 2048
    w = torch.randint(-128, 128, (8, S, S), device=DEVICE, dtype=torch.int8)
    idx = torch.randint(0, 8, (2,), device=DEVICE, dtype=torch.int64)
    x = torch.randn(S, device=DEVICE, dtype=torch.bfloat16)
    kernel = helion.kernel(
        gather_gemv_bytes,
        backend="cute",
        static_shapes=True,
        config=_byte_ring_config(32, 256, 64, 4, "m"),
        ignore_warnings=[helion.exc.TensorOperationInWrapper],
    )
    code = kernel.bind((w, idx, x)).to_triton_code(kernel.configs[0])
    assert "_cute_ring_cp_async_16(" in code
    assert " = _cute_signed_bytes_to_bf16_words(" in code
    out = kernel(w, idx, x)
    expected = (w[idx].double() @ x.double()).to(torch.bfloat16)
    torch.testing.assert_close(out.float(), expected.float(), rtol=2e-2, atol=1.0)


@pytest.mark.cuda
@_needs_byte_conversion
@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16], ids=str)
def test_ring_gives_masked_byte_rows_a_zero_rows_value(dtype: torch.dtype) -> None:
    """``test_ring_gives_masked_rows_a_zero_rows_value`` for rows of signed
    bytes: zeros, NaN for a vector that is not finite, and zeros again where
    finite bf16 elements overflow the dot that a masked row accumulates (of
    the vector's bytes, which it streams) and that of row 0."""
    torch.manual_seed(0)
    w = torch.randint(-128, 128, (250, 4000), device=DEVICE, dtype=torch.int8)
    x = torch.randn(4000, device=DEVICE, dtype=dtype)
    kernel = helion.kernel(
        gemv_of_kept_byte_rows,
        backend="cute",
        static_shapes=True,
        config=_byte_ring_config(32, 256, 64, 4, "m"),
    )
    code = kernel.bind((w, x)).to_triton_code(kernel.configs[0])
    assert " = _cute_signed_bytes_to_" in code
    out = kernel(w, x)
    expected = (w.double() @ x.double()).to(dtype)
    expected[1::2] = 0
    assert torch.count_nonzero(out[1::2]) == 0
    torch.testing.assert_close(out.float(), expected.float(), rtol=2e-2, atol=1.0)
    x_inf = x.clone()
    x_inf[1234] = float("inf")
    assert torch.isnan(kernel(w, x_inf)[1::2]).all()
    if dtype is torch.bfloat16:
        w_big = w.clone()
        w_big[0] = 127
        out = kernel(w_big, torch.full_like(x, 1e36))
        assert torch.isinf(out[0])
        assert torch.count_nonzero(out[1::2]) == 0


def _check_masked_byte_rows(
    kernel: helion.Kernel, args: tuple[Tensor, ...], kept: Tensor, start: int = 0
) -> None:
    w, x = args[0], args[-1]
    out = kernel(*args)
    expected = (w[:, start:].double() @ x[start:].double()).to(x.dtype)
    expected[~kept] = 0
    assert torch.count_nonzero(out[~kept]) == 0
    torch.testing.assert_close(out.float(), expected.float(), rtol=2e-2, atol=1.0)


@pytest.mark.cuda
@_needs_byte_conversion
def test_ring_reads_the_vector_for_byte_rows_that_fail_their_mask() -> None:
    """Byte rows under a mask that the first row of the launch fails, over
    all columns and over those from 2048 on, and under one on data that
    keeps some rows, the first row not among them, and then none: the ring
    streams the vector's bytes for the others and stores a zero row's value,
    and the rows that are kept match eager."""
    torch.manual_seed(0)
    w = torch.randint(-128, 128, (250, 4000), device=DEVICE, dtype=torch.int8)
    x = torch.randn(4000, device=DEVICE, dtype=torch.bfloat16)
    rows = torch.arange(250, device=DEVICE)
    config = _byte_ring_config(32, 256, 64, 4, "m")
    odd = helion.kernel(
        gemv_of_odd_byte_rows, backend="cute", static_shapes=True, config=config
    )
    assert " else _ring_xg) + " in odd.bind((w, x)).to_triton_code(config)
    _check_masked_byte_rows(odd, (w, x), rows % 2 == 1)
    past = helion.kernel(
        gemv_of_odd_byte_rows_from_a_column,
        backend="cute",
        static_shapes=True,
        config=config,
    )
    code = past.bind((w, x)).to_triton_code(config)
    assert " else _ring_xg + cutlass.Int64(2048)) + " in code
    _check_masked_byte_rows(past, (w, x), rows % 2 == 1, start=2048)
    flagged = helion.kernel(
        gemv_of_flagged_byte_rows, backend="cute", static_shapes=True, config=config
    )
    for kept in (rows % 3 == 1, rows < 0):
        flags = kept.to(torch.int32)
        assert " else _ring_xg) + " in flagged.bind((w, flags, x)).to_triton_code(
            config
        )
        _check_masked_byte_rows(flagged, (w, flags, x), kept)


@pytest.mark.cuda
@_needs_byte_conversion
def test_ring_over_byte_rows_reads_no_row_of_a_table_without_rows() -> None:
    """A table whose rows the wrapper counts from an input's storage offset.
    The call with a view at another offset shares the binding of the first
    one today (the key holds no offset) and leaves the table without rows: a
    valid call where its mask takes every row out.  The ring streams the
    vector's bytes for those rows and reads no row of the table, so the call
    returns zeros.  (A ring that streamed row 0 of the table there, as that
    of 16-bit rows does, stopped this call with an illegal memory access.)"""
    config = _byte_ring_config(32, 256, 64, 4, "m")
    kernel = helion.kernel(
        gemv_of_flagged_byte_rows_of_a_sized_table,
        backend="cute",
        static_shapes=True,
        config=config,
        ignore_warnings=[helion.exc.TensorOperationInWrapper],
    )
    x = torch.ones(4096, device=DEVICE, dtype=torch.bfloat16)
    odd = torch.arange(256, device=DEVICE) % 2
    backing = torch.zeros(512, device=DEVICE, dtype=torch.int32)
    backing[:256] = odd
    code = kernel.bind((backing[:256], x)).to_triton_code(config)
    assert "_cute_ring_cp_async_16(" in code
    assert " else _ring_xg) + " in code
    assert torch.equal(kernel(backing[:256], x).float(), 4096.0 * odd)
    assert torch.count_nonzero(kernel(backing[256:], x)) == 0


@pytest.mark.cuda
@_needs_byte_conversion
@skipIfLowVRAM(
    "streams two rows of 2**31 bytes and their vector", required_bytes=10 * 1024**3
)
@pytest.mark.parametrize(
    ("rows_dtype", "row_step"),
    [(torch.float16, 1), (torch.int8, 1), (torch.int8, 2)],
    ids=["float16", "int8", "int8-every-other-row"],
)
def test_ring_reads_k_past_2_31_bytes(rows_dtype: torch.dtype, row_step: int) -> None:
    """``test_k_offsets_past_2_31_bytes_are_64_bit_products`` on the device:
    single weights along the rows, powers of two, sum to a value that names
    every one of them, in the chunks before and behind 2**31 bytes of the
    vector (and of a 16-bit row).  Every other row of four has a row stride
    past 2**31 elements
    (``test_a_row_stride_past_2_31_elements_is_read_in_64_bits``)."""
    K = _K_PAST_2_31_BYTES
    positions = (0, 2**29, 2**30 - 1, 2**30, K - 1)
    w = torch.zeros(2 * row_step, K, device=DEVICE, dtype=rows_dtype)[::row_step]
    x = torch.zeros(K, device=DEVICE, dtype=torch.float16)
    for bit, position in enumerate(positions):
        w[0, position] = 1 << bit
        w[1, position] = -(1 << bit)
        x[position] = 1.0
    if rows_dtype is torch.int8:
        fn, config = gemv_bytes, _byte_ring_config(16, 256, 128, 6, "k")
    else:
        fn, config = gemv, _ring_config()
    kernel = helion.kernel(fn, backend="cute", static_shapes=True, config=config)
    code = kernel.bind((w, x)).to_triton_code(kernel.configs[0])
    assert "_ring_xbase + (cutlass.Int64(_ring_i + " in code
    assert ("_ring_rowidx0 = cutlass.Int64(" in code) is (row_step == 2)
    total = float((1 << len(positions)) - 1)
    assert kernel(w, x).tolist() == [total, -total]


@pytest.mark.cuda
@_needs_byte_conversion
@pytest.mark.parametrize("rows_dtype", [torch.float16, torch.int8], ids=str)
def test_ring_matches_torch_under_64_bit_indices(rows_dtype: torch.dtype) -> None:
    torch.manual_seed(0)
    if rows_dtype is torch.int8:
        w = torch.randint(-128, 128, (250, 4000), device=DEVICE, dtype=torch.int8)
        fn, config = gemv_bytes, _byte_ring_config(32, 256, 64, 4, "m")
        tolerance = {"rtol": 2e-2, "atol": 1.0}
    else:
        w = torch.randn(250, 4000, device=DEVICE, dtype=torch.float16)
        fn, config = gemv, _ring_config(rows=32, chunk=256, threads=128)
        tolerance = {"rtol": 1e-2, "atol": 1e-1}
    x = torch.randn(4000, device=DEVICE, dtype=torch.float16)
    kernel = helion.kernel(
        fn,
        backend="cute",
        static_shapes=True,
        index_dtype=torch.int64,
        config=config,
    )
    code = kernel.bind((w, x)).to_triton_code(kernel.configs[0])
    assert "_cute_ring_cp_async_16(" in code
    out = kernel(w, x)
    expected = (w.double() @ x.double()).to(torch.float16)
    torch.testing.assert_close(out.float(), expected.float(), **tolerance)


@pytest.mark.parametrize(
    ("compute", "capability", "num_sm"),
    [("sm100", (10, 0), 148), ("sm103", (10, 3), 152)],
)
def test_the_pretuned_gather_gemv_configs_stream_their_rows_through_the_ring(
    compute: str, capability: tuple[int, int], num_sm: int
) -> None:
    """Each config of pretuned_kernels/gather_gemv_cute renders, for its input
    on the GPU its table is for (B200 or GB300), the kernel that its search
    timed: the gathered int8 rows on the cp.async ring.  A config that lost
    the ring would still compute the result, on scalar loads, and that is
    what the same config renders for a vector whose data starts off a
    16-byte boundary: the entry's table has no config for such an input."""
    entry = PRETUNED_KERNELS_DIR / "gather_gemv_cute"
    heuristic = import_path(entry / f"_helion_aot_gather_gemv_cute_cuda_{compute}.py")
    # A kernel of the test's own: the entry module's kernel is the one that
    # the device tests bind.
    kernel = import_path(
        PRETUNED_KERNELS_DIR / "_example_kernel.py"
    ).pretuned_cute_kernel(
        import_example("gather_gemv").gather_gemv,
        entry / "gather_gemv_cute.py",
        ignore_warnings=[helion.exc.TiledKMatmulAccumulationWarning],
    )
    select = heuristic.autotune_gather_gemv_cute
    idx = torch.empty(heuristic._GATHERED, dtype=torch.int64)

    def render(w: Tensor, x: Tensor, tuned: dict[str, object]) -> str:
        with mock_cuda_unavailable():
            return cpu_bind(
                kernel, (w, idx, x), capability=capability, num_sm=num_sm
            ).to_code(helion.Config.from_dict(tuned))

    sizes = heuristic._KEYS_gather_gemv_cute
    configs = heuristic._CONFIGS_gather_gemv_cute
    for size, tuned in zip(sizes, configs, strict=True):
        assert tuned["cute_dot_ring_mma"] is True
        w = torch.empty(heuristic._MATRICES, size, size, dtype=torch.int8)
        x = torch.empty(size, dtype=torch.bfloat16)
        assert select(w, idx, x) is tuned
        assert "_cute_ring_cp_async_16(" in render(w, x, tuned), size
    # The smallest input once more, with the vector as the elements of a
    # longer one after its first: contiguous, two bytes off the boundary.
    w = torch.empty(heuristic._MATRICES, sizes[0], sizes[0], dtype=torch.int8)
    shifted = torch.empty(sizes[0] + 1, dtype=torch.bfloat16)[1:]
    assert shifted.is_contiguous() and shifted.data_ptr() % 16 == 2
    assert select(w, idx, shifted) is None
    assert "_cute_ring_cp_async_16(" not in render(w, shifted, configs[0])
