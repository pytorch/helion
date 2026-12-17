"""Flattened gathers vectorized along a tile axis by the V-loop sink.

``hl.load(x_flat, [(starts[:, None] + tile_k.index[None, :])[:, :, None] * M
+ tile_m.index[None, None, :]])`` gathers rows of a flattened 2-D tensor; the
index is ``row + tile_m.index`` so consecutive ``tile_m`` lanes are
consecutive elements.  With a vector width on ``tile_m`` and
``cute_vloop_sink`` the load lowering emits the pointer with the lane index
as its own term (``cute/flat_gather_lane.py``), the sink loads every row as
one predicated 16-byte packet (``cute/masked_packet_load.py``) and packs the
per-lane stores of the same shape into one 16-byte store.

CPU code generation only; the nested-row seed tests run the kernels.
"""

from __future__ import annotations

import ast
import functools
from typing import TYPE_CHECKING
from unittest.mock import patch
import warnings

import pytest
import torch

import helion
from helion._compiler.cute.flat_gather_lane import _PrefixBounds
from helion._compiler.cute.flat_gather_lane import match_flat_gather_lane
from helion._compiler.device_ir import ForLoopGraphInfo
from helion._compiler.device_ir_analysis import _placeholder_resolver
from helion._compiler.device_ir_analysis import _reads_memory
from helion._testing import DEVICE
from helion._testing import cpu_render_target
from helion._testing import import_example
from helion._testing.cute_codegen import cpu_bind
import helion.language as hl
from helion.language import _tracing_ops
from helion.language import memory_ops
from helion.language.tile_ops import tile_index

jagged_mean_kernel = import_example("jagged_mean").jagged_mean_kernel
jagged_softmax_kernel = import_example("jagged_softmax").jagged_softmax_kernel
jagged_sum_kernel = import_example("jagged_sum").jagged_sum_kernel

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Iterator


cutlass = pytest.importorskip("cutlass")

# Code-generation checks on CPU; the tests that run a kernel are ``cuda``.
pytestmark = pytest.mark.cpu_only


@pytest.fixture
def cpu_only() -> Iterator[None]:
    with cpu_render_target(reduction_smem_budget_bytes=232448):
        yield


def _code(kernel: helion.Kernel, args: tuple[object, ...], config: dict | None) -> str:
    """``kernel``'s code bound to ``args`` at ``config`` (None: the default)."""
    bound = cpu_bind(kernel, args)
    normalized = (
        bound.config_spec.default_config()
        if config is None
        else bound.config_spec.normalized_config(helion.Config.from_dict(config))
    )
    with patch(
        "helion._compiler.cute.thread_budget.shared_memory_budget_bytes",
        return_value=232448,
    ):
        return bound.to_code(normalized)


def _jagged_args(columns: int = 128) -> tuple[torch.Tensor, torch.Tensor]:
    return torch.empty((731, columns)), torch.empty(18, dtype=torch.int64)


def _loops(code: str, target: str) -> list[ast.For]:
    return [
        node
        for node in ast.walk(ast.parse(code))
        if isinstance(node, ast.For)
        and isinstance(node.target, ast.Name)
        and node.target.id == target
    ]


SUM_CONFIG = {
    "block_sizes": [1, 128, 128],
    "num_threads": [1, 32, 8],
    "cute_vector_widths": [1, 4, 1],
    "cute_lane_layouts": ["strided", "blocked", "strided"],
    "cute_vloop_sink": True,
    "cute_lane_unroll": 8,
    "cute_min_blocks_per_mp": 1,
}

SOFTMAX_CONFIG = {
    "block_sizes": [1, 128, 128, 128],
    "num_threads": [1, 32, 8, 8],
    "cute_vector_widths": [1, 4, 1, 1],
    "cute_lane_layouts": ["strided", "blocked", "strided", "strided"],
    "cute_vloop_sink": True,
    "cute_lane_unroll": 8,
    "cute_min_blocks_per_mp": 1,
}


def test_jagged_sum_gathers_rows_as_predicated_packets(cpu_only: None) -> None:
    kernel = helion.kernel(jagged_sum_kernel.fn, backend="cute")
    code = _code(kernel, _jagged_args(), SUM_CONFIG)
    # The gather's pointer carries the feature index as its own term, so the
    # sink finds the vectorized axis and loads V features per row at once:
    # 16 rows per thread (128 / 8 threads), unrolled by 8, loaded before any
    # is consumed.
    assert "x_flat.layout.stride[0])).load()" not in code
    assert code.count("_cute_load_v16b_if(x_flat.iterator") == 8
    (lane_loop,) = _loops(code, "lane_2")
    assert ast.unparse(lane_loop.iter) == "range(2)"
    first_consume = next(
        index for index, stmt in enumerate(lane_loop.body) if isinstance(stmt, ast.For)
    )
    loads = [
        index
        for index, stmt in enumerate(lane_loop.body)
        if "_cute_load_v16b_if" in ast.unparse(stmt)
    ]
    assert len(loads) == 8 and max(loads) < first_consume
    # The masked rows are zero-filled by the predicated load itself; no
    # per-lane select repeats the fill.
    assert "if mask_2_u0 else cutlass.Float32(0)" not in code
    # Per-lane state lives in V-element fragments and the per-row-tile
    # combine across the jagged threads runs once for all V lanes.
    assert "row_sums_frag = cute.make_rmem_tensor(4, cutlass.Float32)" in code
    assert code.count("_cute_grouped_reduce_shared_two_stage_fragment(") == 1
    assert "block=(32, 8, 1)" in code


def test_jagged_softmax_vectorizes_both_passes_and_packs_the_stores(
    cpu_only: None,
) -> None:
    kernel = helion.kernel(jagged_softmax_kernel.fn, backend="cute", fast_math=True)
    code = _code(kernel, _jagged_args(), SOFTMAX_CONFIG)
    assert "x_flat.layout.stride[0])).load()" not in code
    # Pass one's sum sweep re-reads the rows its max sweep loaded: the input
    # is never written, so the sweep reads the first sweep's packets from a
    # register fragment (16 rows x 4 lanes per thread) instead; pass two
    # loads the rows again.
    assert code.count("_cute_load_v16b_if(x_flat.iterator") == 16
    assert "_vsink_cache = cute.make_rmem_tensor(64, cutlass.Uint32)" in code
    assert code.count("_vsink_cache[(lane_2 * 8 + 7) * 4 + vec_lane_1]") == 1
    # The online-softmax state is a fragment per lane and the two combines
    # of a row tile run once for all V lanes each.
    assert "block_max_frag = cute.make_rmem_tensor(4, cutlass.Float32)" in code
    assert "block_L_frag = cute.make_rmem_tensor(4, cutlass.Float32)" in code
    assert code.count("_cute_grouped_reduce_shared_two_stage_fragment(") == 2
    # The max's -inf fill is not a zero fill: its select stays.
    assert "else cutlass.Float32(float('-inf'))" in code
    # Pass two's per-lane stores into the fresh output (proven disjoint from
    # the gathered input) flush as one 16-byte packet per row under the
    # row's own mask, and its loads move above those stores.
    assert code.count("_cute_store_u32_vec(out.iterator") == 8
    assert ".store(cutlass.Float32(v_" not in code
    assert "_vsink_store_vals_u0.append(" in code
    assert "block=(32, 8, 1)" in code


def test_a_jagged_feature_tile_loads_straddling_chunks_at_the_chunk_mask(
    cpu_only: None,
) -> None:
    """``hl.jagged_tile(feature_counts)`` has no static extent: a chunk may
    straddle it.  The row width is an ``int`` argument, whose packet residue
    the binding pins into its cache key, so the packet is loaded under the
    mask of its first lane; the lanes past the extent feed only the row fold,
    which is re-masked against its entry value instead of each packet."""
    kernel = helion.kernel(jagged_mean_kernel.fn, backend="cute", fast_math=True)
    x, offsets = _jagged_args()
    counts = torch.empty(17, dtype=torch.int32)
    bound = cpu_bind(kernel, (x, offsets, counts, 128))
    assert (
        "cute_flat_gather_int_factor_residue_v1"
        in bound.env.runtime_input_specializations
    )
    code = _code(kernel, (x, offsets, counts, 128), SUM_CONFIG)
    assert "_vsink_chunk_mask = lane_base_1 < feature_counts" in code
    assert code.count("_cute_load_v16b_if(x_flat.iterator") == 8
    assert ", mask_2_u0 and _vsink_chunk_mask, ir.VectorType" in code
    assert "if mask_2_u0 and mask_1_u0 else cutlass.Float32(0)" not in code
    assert (
        "sum_1_lane_acc_frag[vec_lane_1] = sum_1_lane_acc_frag[vec_lane_1] if mask_1_u0"
        " else sum_1_lane_acc_entry_frag[vec_lane_1]"
    ) in code
    assert "x_flat.layout.stride[0])).load()" not in code
    # The vectorized seeds lead for this kernel too.
    seeds = bound.config_spec.compiler_seed_configs
    assert seeds and seeds[0].config.get("cute_vloop_sink") is True


def test_an_int_row_width_that_is_not_a_packet_multiple_keeps_the_scalar_gather(
    cpu_only: None,
) -> None:
    kernel = helion.kernel(jagged_mean_kernel.fn, backend="cute", fast_math=True)
    x, offsets = _jagged_args(132)
    counts = torch.empty(17, dtype=torch.int32)
    code = _code(kernel, (x, offsets, counts, 130), SUM_CONFIG)
    assert "_cute_load_v16b_if" not in code
    assert "x_flat.layout.stride[0])).load()" in code


def test_a_scaled_lane_term_keeps_the_scalar_gather(cpu_only: None) -> None:
    @helion.kernel(backend="cute")
    def strided_gather(x_data: torch.Tensor, x_offsets: torch.Tensor) -> torch.Tensor:
        M = x_data.shape[1]
        num_rows = x_offsets.size(0) - 1
        out = torch.zeros([num_rows, M // 2], dtype=x_data.dtype, device=x_data.device)
        x_flat = x_data.view(-1)
        for tile_b in hl.tile(num_rows):
            starts = x_offsets[tile_b]
            ends = x_offsets[tile_b.index + 1]
            nnz = ends - starts
            for tile_m in hl.tile(M // 2):
                acc = hl.zeros([tile_b, tile_m], dtype=x_data.dtype)
                for tile_k in hl.jagged_tile(nnz):
                    base = starts[:, None] + tile_k.index[None, :]
                    # Every other feature: the lane coordinate is scaled, so
                    # consecutive lanes are not consecutive elements.
                    flat = base[:, :, None] * M + 2 * tile_m.index[None, None, :]
                    acc = acc + hl.load(x_flat, [flat]).sum(dim=1)
                out[tile_b, tile_m] = acc
        return out

    code = _code(strided_gather, _jagged_args(), SUM_CONFIG)
    assert "_cute_load_v16b_if" not in code
    assert "x_flat.layout.stride[0])).load()" in code


def test_an_odd_row_width_keeps_the_scalar_gather(cpu_only: None) -> None:
    # 130 features: a row's start is not a multiple of the packet, so the
    # packets would straddle rows (and the extent is not a multiple of V).
    kernel = helion.kernel(jagged_sum_kernel.fn, backend="cute")
    code = _code(
        kernel,
        _jagged_args(130),
        {**SUM_CONFIG, "block_sizes": [1, 256, 128]},
    )
    assert "_cute_load_v16b_if" not in code
    assert "x_flat.layout.stride[0])).load()" in code


def test_a_wide_lane_loads_two_packets_per_row_in_one_sweep(cpu_only: None) -> None:
    kernel = helion.kernel(jagged_sum_kernel.fn, backend="cute")
    code = _code(
        kernel,
        _jagged_args(),
        {**SUM_CONFIG, "num_threads": [1, 16, 8], "cute_vector_widths": [1, 8, 1]},
    )
    # Eight features per lane span two consecutive 16-byte packets: both
    # load under the row's predicate in one call, so the 128-column tile is
    # covered by 16 threads in a single sweep over the rows instead of two
    # 64-column sweeps, each a dependent round of loads and a combine.
    assert code.count("_cute_load_v32b_if(x_flat.iterator") == 8
    assert "_cute_load_v16b_if(" not in code
    (feature_loop,) = _loops(code, "lane_1")
    assert ast.unparse(feature_loop.iter) == "range(1)"
    assert "row_sums_frag = cute.make_rmem_tensor(8, cutlass.Float32)" in code
    assert code.count("_cute_grouped_reduce_shared_two_stage_fragment(") == 1
    assert code.count("_cute_store_u32_vec(out.iterator") == 1
    assert "block=(16, 8, 1)" in code


MEAN_CONFIG = {
    "block_sizes": [1, 64, 128],
    "num_threads": [1, 16, 32],
    "cute_vector_widths": [1, 4, 1],
    "cute_lane_layouts": ["strided", "blocked", "strided"],
    "cute_vloop_sink": True,
    "cute_lane_unroll": 4,
    "cute_min_blocks_per_mp": 1,
}


def _mean_args() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    return (
        torch.empty((4096, 64)),
        torch.empty(65, dtype=torch.int64),
        torch.empty(64, dtype=torch.int32),
        64,
    )


def test_a_lane_invariant_select_conjunct_moves_onto_the_fold(cpu_only: None) -> None:
    kernel = helion.kernel(jagged_mean_kernel.fn, backend="cute", fast_math=True)
    code = _code(kernel, _mean_args(), MEAN_CONFIG)
    # jagged_mean's feature tile is jagged: the gather's select guard is
    # ``row_mask and feature_mask`` with the feature mask invariant across the
    # rows.  Its only consumer is the row fold, so the select is gone from the
    # strip (no per-packet select behind a load, which made ptxas reuse one
    # destination register and serialize the rows) and the fold is re-masked
    # against its entry value after each update instead.
    assert "if mask_2_u0 and mask_1_u0 else" not in code
    assert (
        "x_slice_u0 = cutlass.Uint32(_vsink_vec_u0[vec_lane_1]).bitcast(cutlass.Float32)"
        in code
    )
    assert (
        "sum_1_lane_acc_entry_frag[vec_lane_1] = sum_1_lane_acc_frag[vec_lane_1]"
        in code
    )
    assert (
        "sum_1_lane_acc_frag[vec_lane_1] = sum_1_lane_acc_frag[vec_lane_1] if mask_1_u0"
        " else sum_1_lane_acc_entry_frag[vec_lane_1]"
    ) in code
    # The cross-thread combine of the fold is still hoisted out of the V-loop.
    assert code.count("_cute_grouped_reduce_shared_two_stage_fragment(") == 1
    assert "block=(16, 32, 1)" in code


@helion.kernel(fast_math=True, backend="cute")
def _jagged_sum_and_sumsq(
    x_data: torch.Tensor,
    x_offsets: torch.Tensor,
    x_feature_counts: torch.Tensor,
    max_M: int,
) -> torch.Tensor:
    num_rows = x_offsets.size(0) - 1
    out = torch.zeros([num_rows, max_M], dtype=x_data.dtype, device=x_data.device)
    x_flat = x_data.view(-1)
    for tile_b in hl.tile(num_rows):
        starts = x_offsets[tile_b]
        ends = x_offsets[tile_b.index + 1]
        nnz = ends - starts
        feature_counts = x_feature_counts[tile_b]
        for tile_m in hl.jagged_tile(feature_counts):
            row_sums = hl.zeros([tile_b, tile_m], dtype=x_data.dtype)
            row_sq = hl.zeros([tile_b, tile_m], dtype=x_data.dtype)
            for tile_k in hl.jagged_tile(nnz):
                flat_indices = (starts[:, None] + tile_k.index[None, :])[
                    :, :, None
                ] * max_M
                flat_indices = flat_indices + tile_m.index[None, None, :]
                x_slice = hl.load(x_flat, [flat_indices])
                row_sums = row_sums + x_slice.sum(dim=1)
                row_sq = row_sq + (x_slice * x_slice).sum(dim=1)
            out[tile_b, tile_m] = row_sums + row_sq
    return out


def test_a_second_consumer_keeps_the_select(cpu_only: None) -> None:
    # ``x_slice`` feeds two folds (its sum and its square's sum): the loaded
    # value is observed other than through one identity-matched fold, so the
    # per-lane select stays on the packet.
    code = _code(_jagged_sum_and_sumsq, _mean_args(), MEAN_CONFIG)
    assert "_cute_load_v16b_if(x_flat.iterator" in code
    assert "and mask_1_u0 else cutlass.Float32(0)" in code
    assert "_entry" not in code


@helion.kernel(fast_math=True, backend="cute")
def _jagged_max_kernel(
    x_data: torch.Tensor,
    x_offsets: torch.Tensor,
    x_feature_counts: torch.Tensor,
    max_M: int,
) -> torch.Tensor:
    num_rows = x_offsets.size(0) - 1
    out = torch.zeros([num_rows, max_M], dtype=x_data.dtype, device=x_data.device)
    x_flat = x_data.view(-1)
    for tile_b in hl.tile(num_rows):
        starts = x_offsets[tile_b]
        ends = x_offsets[tile_b.index + 1]
        nnz = ends - starts
        feature_counts = x_feature_counts[tile_b]
        for tile_m in hl.jagged_tile(feature_counts):
            row_max = hl.full([tile_b, tile_m], float("-inf"), dtype=x_data.dtype)
            for tile_k in hl.jagged_tile(nnz):
                flat_indices = (starts[:, None] + tile_k.index[None, :])[
                    :, :, None
                ] * max_M
                flat_indices = flat_indices + tile_m.index[None, None, :]
                x_slice = hl.load(x_flat, [flat_indices])
                row_max = torch.maximum(row_max, x_slice.amax(dim=1))
            out[tile_b, tile_m] = row_max
    return out


def _jagged_inputs(
    rows: int, length: int, features: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    torch.manual_seed(0)
    lengths = torch.randint(1, length + 1, (rows,), device=DEVICE)
    offsets = torch.nn.functional.pad(lengths.cumsum(0), (1, 0))
    counts = torch.randint(1, features + 1, (rows,), device=DEVICE, dtype=torch.int32)
    x = torch.randn(int(offsets[-1]), features, device=DEVICE)
    # Rows past feature_counts hold values the fold must not observe.
    x[:, features // 2 :] += 1000.0
    return x, offsets, counts, features


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_fold_mask_hoist_matches_the_reference_on_a_jagged_feature_tile() -> None:
    reference_jagged_mean_kernel_pytorch = import_example(
        "jagged_mean"
    ).reference_jagged_mean_kernel_pytorch

    x, offsets, counts, features = _jagged_inputs(64, 128, 64)
    kernel = helion.kernel(jagged_mean_kernel.fn, backend="cute", fast_math=True)
    bound = kernel.bind((x, offsets, counts, features))
    config = helion.Config(**MEAN_CONFIG)
    code = bound.to_code(config)
    assert "sum_1_lane_acc_entry_frag" in code
    out = bound.compile_config(config)(x, offsets, counts, features)
    expected = reference_jagged_mean_kernel_pytorch(x, offsets, counts, features)
    torch.testing.assert_close(out, expected, rtol=1e-4, atol=1e-3)
    # A max fold over the same jagged feature tile (its select carries -inf).
    x, offsets, counts, features = _jagged_inputs(64, 128, 64)
    bound = _jagged_max_kernel.bind((x, offsets, counts, features))
    out = bound.compile_config(config)(x, offsets, counts, features)
    expected = torch.zeros_like(out)
    for row in range(64):
        rows = x[int(offsets[row]) : int(offsets[row + 1])]
        valid = int(counts[row])
        expected[row, :valid] = rows[:, :valid].amax(dim=0)
    torch.testing.assert_close(out, expected)


@helion.kernel(backend="cute", fast_math=True)
def _jagged_softmax_into(
    x_data: torch.Tensor, x_offsets: torch.Tensor, y: torch.Tensor
) -> torch.Tensor:
    """``jagged_softmax_kernel`` storing into a user tensor instead of its own."""
    num_rows, M = x_offsets.size(0) - 1, x_data.size(1)
    x_flat = x_data.view(-1)
    for tile_b in hl.tile(num_rows):
        starts = x_offsets[tile_b]
        ends = x_offsets[tile_b.index + 1]
        seqlens = ends - starts
        for tile_m in hl.tile(M):
            block_max = hl.full([tile_b, tile_m], float("-inf"), dtype=x_data.dtype)
            block_new_max = hl.full([tile_b, tile_m], float("-inf"), dtype=x_data.dtype)
            block_L = hl.full([tile_b, tile_m], 0.0, dtype=x_data.dtype)
            for tile_k in hl.jagged_tile(seqlens):
                base_indices = starts[:, None] + tile_k.index[None, :]
                flat_indices = (
                    base_indices[:, :, None] * M + tile_m.index[None, None, :]
                )
                x_slice = hl.load(x_flat, [flat_indices])
                slice_max = x_slice.amax(dim=1)
                block_new_max = torch.maximum(block_max, slice_max)
                block_L *= torch.exp(block_max - block_new_max)
                block_L += torch.exp(x_slice - block_new_max[:, None, :]).sum(dim=1)
                block_max = block_new_max
            for tile_k in hl.jagged_tile(seqlens):
                base_indices = starts[:, None] + tile_k.index[None, :]
                flat_indices = (
                    base_indices[:, :, None] * M + tile_m.index[None, None, :]
                )
                x_slice = hl.load(x_flat, [flat_indices])
                block_out = (
                    torch.exp(x_slice - block_max[:, None, :]) / block_L[:, None, :]
                )
                hl.store(y, [flat_indices], block_out)
    return y


def test_a_store_into_a_possible_alias_disables_the_packet_cache(
    cpu_only: None,
) -> None:
    # Pass one's sum sweep re-reads the rows its max sweep loaded.  When the
    # output ``y`` shares its storage with ``x_data`` (whose flat view the
    # sweeps read), the kernel's stores into ``y`` may change those rows, so
    # the second sweep may not be served from the first sweep's registers:
    # it re-issues its loads.  "Never written" is not proven by name but by
    # the kernel's disjointness proof (``proven_disjoint_tensor_pairs``).
    x, offsets = _jagged_args()
    code = _code(_jagged_softmax_into, (x, offsets, x.view(-1)), SOFTMAX_CONFIG)
    assert "_vsink_cache" not in code
    # Both sweeps of pass one load their own packets (8 + 8); pass two's
    # loads stay scalar, in order with its stores into the aliasing ``y``.
    assert code.count("_cute_load_v16b_if(x_flat.iterator") == 16
    # A separately stored ``y`` is proven disjoint for this binding (the
    # storage-span predicate is part of the bound kernel's cache key), as is
    # jagged_softmax's own freshly allocated ``out``: the cache stays.
    code = _code(
        _jagged_softmax_into, (x, offsets, torch.empty(731 * 128)), SOFTMAX_CONFIG
    )
    assert "_vsink_cache = cute.make_rmem_tensor(64, cutlass.Uint32)" in code
    kernel = helion.kernel(jagged_softmax_kernel.fn, backend="cute", fast_math=True)
    code = _code(kernel, _jagged_args(), SOFTMAX_CONFIG)
    assert "_vsink_cache = cute.make_rmem_tensor(64, cutlass.Uint32)" in code
    assert code.count("_cute_load_v16b_if(x_flat.iterator") == 16


@helion.kernel(backend="cute", fast_math=True)
def _jagged_mean_with_row_store(
    x_data: torch.Tensor,
    x_offsets: torch.Tensor,
    x_feature_counts: torch.Tensor,
    max_M: int,
    y: torch.Tensor,
) -> torch.Tensor:
    num_rows = x_offsets.size(0) - 1
    out = torch.zeros([num_rows, max_M], dtype=x_data.dtype, device=x_data.device)
    x_flat = x_data.view(-1)
    for tile_b in hl.tile(num_rows):
        starts = x_offsets[tile_b]
        ends = x_offsets[tile_b.index + 1]
        nnz = ends - starts
        feature_counts = x_feature_counts[tile_b]
        for tile_m in hl.jagged_tile(feature_counts):
            row_sums = hl.zeros([tile_b, tile_m], dtype=x_data.dtype)
            for tile_k in hl.jagged_tile(nnz):
                flat_indices = (starts[:, None] + tile_k.index[None, :])[
                    :, :, None
                ] * max_M
                flat_indices = flat_indices + tile_m.index[None, None, :]
                x_slice = hl.load(x_flat, [flat_indices])
                row_sums = row_sums + x_slice.sum(dim=1)
                # A store into ``y`` on every row, reading neither the
                # gathered value nor the fold.
                y[tile_b, tile_k, tile_m] = hl.full(
                    [tile_b, tile_k, tile_m], 1.0, dtype=x_data.dtype
                )
            out[tile_b, tile_m] = row_sums
    return out


def test_an_effectful_row_loop_keeps_the_select_on_its_scalar_load(
    cpu_only: None,
) -> None:
    # The row loop stores into ``y`` on every row while ``y`` shares its
    # storage with the input: the gather could not be widened across that
    # store, and a fold-mask hoist on the scalar load would read rows past
    # ``nnz`` unconditionally.  The backend refuses the schedule before the
    # sink runs (the lane reduction would reorder a possibly aliasing write);
    # the sink itself drops a marked select only once its load was widened
    # into a predicated packet (``_is_lane_extract``).
    x, offsets, counts, features = _mean_args()
    with pytest.raises(helion.exc.BackendUnsupported, match="aliasing write"):
        _code(
            _jagged_mean_with_row_store,
            (x, offsets, counts, features, x.view(64, 64, 64)),
            MEAN_CONFIG,
        )
    # With a separately stored ``y`` (proven disjoint) the loads are widened
    # and the hoist applies as for jagged_mean.
    code = _code(
        _jagged_mean_with_row_store,
        (x, offsets, counts, features, torch.empty((64, 64, 64))),
        MEAN_CONFIG,
    )
    assert "_cute_load_v16b_if(x_flat" in code
    assert "if mask_2_u0 and mask_1_u0 else" not in code
    assert "_entry" in code


def test_an_extremum_fold_keeps_its_select(cpu_only: None) -> None:
    # Only the zero identity is admitted: a dropped select would let the rows
    # past the row mask contribute the packet's zero fill, which is not the
    # identity of a max.  The max kernel keeps every select and no entry
    # value is saved.
    code = _code(_jagged_max_kernel, _mean_args(), MEAN_CONFIG)
    assert "_entry" not in code
    assert "float('-inf')" in code


@helion.kernel(backend="cute", static_shapes=True)
def swapped_pair_sum(
    in0: torch.Tensor, in1: torch.Tensor, out0: torch.Tensor, out1: torch.Tensor
) -> None:
    """helion.inductor's split first kernel of a residual add of two
    channels-last bf16 [4, 32, 7, 4] tensors whose H and W are swapped in
    memory, with its sum over H and W (better-benchmark's sum_9683f50f2dcf
    at a small shape): ``in0`` is read as a tile, ``in1`` through the flat
    index ``row + tile_x.index``, whose row takes ``//`` and ``%`` of the
    position."""
    for tile_z, tile_y, tile_x in hl.tile([4, 2, 32]):
        acc = hl.zeros([tile_z, tile_y, tile_x], dtype=torch.float32)
        for tile_r in hl.tile(14):
            tmp0 = in0[tile_z, tile_y, tile_r, tile_x].to(torch.float32)
            row = (
                32 * (tile_r.index.reshape([tile_r, 1]) // 7)
                + 64 * tile_y.index.reshape([tile_y, 1, 1])
                + 128 * (tile_r.index.reshape([tile_r, 1]) % 7)
                + 896 * tile_z.index.reshape([tile_z, 1, 1, 1])
            )
            tmp1 = in1[row + tile_x.index].to(torch.float32)
            tmp2 = tmp0 + tmp1
            out0[tile_z, tile_y, tile_r, tile_x] = tmp2.to(torch.bfloat16)
            acc = acc + torch.sum(tmp2, -2)
        out1[tile_z, tile_y, tile_x] = acc


SWAPPED_PAIR_CONFIG = {
    "block_sizes": [1, 2, 32, 16],
    "num_threads": [1, 1, 4, 8],
    "loop_orders": [[1, 0, 2]],
    "cute_vector_widths": [1, 1, 8, 1],
    "cute_lane_layouts": ["blocked", "blocked", "blocked", "strided"],
    "cute_vloop_sink": True,
    "cute_lane_unroll": 8,
}


def _swapped_pair_args(in1_numel: int = 3584) -> tuple[torch.Tensor, ...]:
    return (
        torch.empty(4, 2, 14, 32, dtype=torch.bfloat16),
        torch.empty(in1_numel, dtype=torch.bfloat16),
        torch.empty(4, 2, 14, 32, dtype=torch.bfloat16),
        torch.empty(4, 2, 32),
    )


def test_a_gather_whose_row_divides_a_tile_index_loads_packets(
    cpu_only: None,
) -> None:
    # The row's // 7 and % 7 of tile_r keep it in [0, 3552] on every lane,
    # so the gather's index < 3584 term repeats the tile masks
    # (gathered_bounds.proven_gather_positions) and goes, and the sink
    # loads 8 lanes of in1 at once beside in0's packets.
    code = _code(swapped_pair_sum, _swapped_pair_args(), SWAPPED_PAIR_CONFIG)
    assert "_cute_load_v16b_if(in1.iterator" in code
    assert "< 3584" not in code


@helion.kernel(backend="cute", static_shapes=True)
def swapped_pair_sum_unsqueezed(
    in0: torch.Tensor, in1: torch.Tensor, out0: torch.Tensor, out1: torch.Tensor
) -> None:
    """swapped_pair_sum with the unit dims of its indices added by
    ``unsqueeze`` rather than ``reshape``."""
    for tile_z, tile_y, tile_x in hl.tile([4, 2, 32]):
        acc = hl.zeros([tile_z, tile_y, tile_x], dtype=torch.float32)
        for tile_r in hl.tile(14):
            tmp0 = in0[tile_z, tile_y, tile_r, tile_x].to(torch.float32)
            r = tile_r.index.unsqueeze(1)
            row = (
                32 * (r // 7)
                + 64 * tile_y.index.unsqueeze(1).unsqueeze(2)
                + 128 * (r % 7)
                + 896 * tile_z.index.unsqueeze(1).unsqueeze(2).unsqueeze(3)
            )
            tmp1 = in1[row + tile_x.index].to(torch.float32)
            tmp2 = tmp0 + tmp1
            out0[tile_z, tile_y, tile_r, tile_x] = tmp2.to(torch.bfloat16)
            acc = acc + torch.sum(tmp2, -2)
        out1[tile_z, tile_y, tile_x] = acc


def test_indices_unsqueezed_load_packets_too(cpu_only: None) -> None:
    # unsqueeze adds unit dims as reshape does: the same bound is proven.
    code = _code(swapped_pair_sum_unsqueezed, _swapped_pair_args(), SWAPPED_PAIR_CONFIG)
    assert "_cute_load_v16b_if(in1.iterator" in code
    assert "< 3584" not in code


@helion.kernel(backend="cute", static_shapes=True)
def lane_last_pair_sum(
    in0: torch.Tensor, in1: torch.Tensor, out0: torch.Tensor, out1: torch.Tensor
) -> None:
    """``swapped_pair_sum`` with its gather's row summed in the subscript,
    the lane added last: the top add's operands are the row and the lane."""
    for tile_z, tile_y, tile_x in hl.tile([4, 2, 32]):
        acc = hl.zeros([tile_z, tile_y, tile_x], dtype=torch.float32)
        for tile_r in hl.tile(14):
            tmp0 = in0[tile_z, tile_y, tile_r, tile_x].to(torch.float32)
            tmp1 = in1[
                (
                    32 * (tile_r.index.reshape([tile_r, 1]) // 7)
                    + 64 * tile_y.index.reshape([tile_y, 1, 1])
                    + 128 * (tile_r.index.reshape([tile_r, 1]) % 7)
                    + 896 * tile_z.index.reshape([tile_z, 1, 1, 1])
                )
                + tile_x.index
            ].to(torch.float32)
            tmp2 = tmp0 + tmp1
            out0[tile_z, tile_y, tile_r, tile_x] = tmp2.to(torch.bfloat16)
            acc = acc + torch.sum(tmp2, -2)
        out1[tile_z, tile_y, tile_x] = acc


@helion.kernel(backend="cute", static_shapes=True)
def lane_first_pair_sum(
    in0: torch.Tensor, in1: torch.Tensor, out0: torch.Tensor, out1: torch.Tensor
) -> None:
    """``lane_last_pair_sum`` with the lane first in the sum, as a printer
    orders the terms: the chain's first add takes the lane."""
    for tile_z, tile_y, tile_x in hl.tile([4, 2, 32]):
        acc = hl.zeros([tile_z, tile_y, tile_x], dtype=torch.float32)
        for tile_r in hl.tile(14):
            tmp0 = in0[tile_z, tile_y, tile_r, tile_x].to(torch.float32)
            tmp1 = in1[
                tile_x.index
                + 32 * (tile_r.index.reshape([tile_r, 1]) // 7)
                + 64 * tile_y.index.reshape([tile_y, 1, 1])
                + 128 * (tile_r.index.reshape([tile_r, 1]) % 7)
                + 896 * tile_z.index.reshape([tile_z, 1, 1, 1])
            ].to(torch.float32)
            tmp2 = tmp0 + tmp1
            out0[tile_z, tile_y, tile_r, tile_x] = tmp2.to(torch.bfloat16)
            acc = acc + torch.sum(tmp2, -2)
        out1[tile_z, tile_y, tile_x] = acc


@helion.kernel(backend="cute", static_shapes=True)
def lane_middle_pair_sum(
    in0: torch.Tensor, in1: torch.Tensor, out0: torch.Tensor, out1: torch.Tensor
) -> None:
    """``lane_last_pair_sum`` with the lane in the middle of the sum."""
    for tile_z, tile_y, tile_x in hl.tile([4, 2, 32]):
        acc = hl.zeros([tile_z, tile_y, tile_x], dtype=torch.float32)
        for tile_r in hl.tile(14):
            tmp0 = in0[tile_z, tile_y, tile_r, tile_x].to(torch.float32)
            tmp1 = in1[
                32 * (tile_r.index.reshape([tile_r, 1]) // 7)
                + 64 * tile_y.index.reshape([tile_y, 1, 1])
                + tile_x.index
                + 128 * (tile_r.index.reshape([tile_r, 1]) % 7)
                + 896 * tile_z.index.reshape([tile_z, 1, 1, 1])
            ].to(torch.float32)
            tmp2 = tmp0 + tmp1
            out0[tile_z, tile_y, tile_r, tile_x] = tmp2.to(torch.bfloat16)
            acc = acc + torch.sum(tmp2, -2)
        out1[tile_z, tile_y, tile_x] = acc


def _device_function(code: str) -> str:
    """The device function of rendered module ``code``, unparsed under one
    name (the source comments go with the parse)."""
    (function,) = (
        node
        for node in ast.parse(code).body
        if isinstance(node, ast.FunctionDef) and node.name.startswith("_helion_")
    )
    function.name = "_helion_kernel"
    return ast.unparse(function)


@functools.cache
def _lane_last_device_function() -> str:
    """``lane_last_pair_sum``'s device function at ``SWAPPED_PAIR_CONFIG``,
    rendered once for the module."""
    code = _code(lane_last_pair_sum, _swapped_pair_args(), SWAPPED_PAIR_CONFIG)
    assert "_cute_load_v16b_if(in1.iterator" in code
    return _device_function(code)


@pytest.mark.parametrize(
    "kernel", [lane_first_pair_sum, lane_middle_pair_sum], ids=["first", "middle"]
)
def test_a_lane_anywhere_in_the_sum_loads_the_packets_of_the_lane_last(
    cpu_only: None, kernel: helion.Kernel
) -> None:
    # Integer adds of one width give one sum in any order: the gather's add
    # chain is rewritten so the lane is added last, and the kernel is the
    # one whose subscript adds it last.
    code = _code(kernel, _swapped_pair_args(), SWAPPED_PAIR_CONFIG)
    assert _device_function(code) == _lane_last_device_function()


@helion.kernel(backend="cute", static_shapes=True)
def wide_term_lane_last_pair_sum(
    in0: torch.Tensor, in1: torch.Tensor, out0: torch.Tensor, out1: torch.Tensor
) -> None:
    """``lane_last_pair_sum`` whose row starts with an int64 term: the row
    adds in int64 and the int32 lane joins it last."""
    for tile_z, tile_y, tile_x in hl.tile([4, 2, 32]):
        acc = hl.zeros([tile_z, tile_y, tile_x], dtype=torch.float32)
        for tile_r in hl.tile(14):
            tmp0 = in0[tile_z, tile_y, tile_r, tile_x].to(torch.float32)
            tmp1 = in1[
                (
                    (32 * (tile_r.index.reshape([tile_r, 1]) // 7)).to(torch.int64)
                    + 64 * tile_y.index.reshape([tile_y, 1, 1])
                    + 128 * (tile_r.index.reshape([tile_r, 1]) % 7)
                    + 896 * tile_z.index.reshape([tile_z, 1, 1, 1])
                )
                + tile_x.index
            ].to(torch.float32)
            tmp2 = tmp0 + tmp1
            out0[tile_z, tile_y, tile_r, tile_x] = tmp2.to(torch.bfloat16)
            acc = acc + torch.sum(tmp2, -2)
        out1[tile_z, tile_y, tile_x] = acc


@helion.kernel(backend="cute", static_shapes=True)
def wide_term_lane_first_pair_sum(
    in0: torch.Tensor, in1: torch.Tensor, out0: torch.Tensor, out1: torch.Tensor
) -> None:
    """``wide_term_lane_last_pair_sum`` with the int32 lane first: the chain
    adds in int64 from its first add."""
    for tile_z, tile_y, tile_x in hl.tile([4, 2, 32]):
        acc = hl.zeros([tile_z, tile_y, tile_x], dtype=torch.float32)
        for tile_r in hl.tile(14):
            tmp0 = in0[tile_z, tile_y, tile_r, tile_x].to(torch.float32)
            tmp1 = in1[
                tile_x.index
                + (32 * (tile_r.index.reshape([tile_r, 1]) // 7)).to(torch.int64)
                + 64 * tile_y.index.reshape([tile_y, 1, 1])
                + 128 * (tile_r.index.reshape([tile_r, 1]) % 7)
                + 896 * tile_z.index.reshape([tile_z, 1, 1, 1])
            ].to(torch.float32)
            tmp2 = tmp0 + tmp1
            out0[tile_z, tile_y, tile_r, tile_x] = tmp2.to(torch.bfloat16)
            acc = acc + torch.sum(tmp2, -2)
        out1[tile_z, tile_y, tile_x] = acc


def test_an_int32_lane_among_int64_terms_loads_the_packets_of_the_lane_last(
    cpu_only: None,
) -> None:
    # The int32 lane of a chain that adds in int64 is moved out like any
    # other: the row starts with its int64 term, so every add of it is int64
    # as in the chain, and the kernel is the one whose subscript adds the
    # lane last.
    code = _code(
        wide_term_lane_first_pair_sum, _swapped_pair_args(), SWAPPED_PAIR_CONFIG
    )
    reference = _code(
        wide_term_lane_last_pair_sum, _swapped_pair_args(), SWAPPED_PAIR_CONFIG
    )
    assert "_cute_load_v16b_if(in1.iterator" in reference
    assert _device_function(code) == _device_function(reference)


@helion.kernel(backend="cute", static_shapes=True)
def loaded_row_lane_first_pair_sum(
    in0: torch.Tensor,
    in1: torch.Tensor,
    idx: torch.Tensor,
    out0: torch.Tensor,
    out1: torch.Tensor,
) -> None:
    """``lane_first_pair_sum`` whose row reads an int64 loaded index, as
    helion.inductor's indirect indexing writes it: the lane joins it in
    int64."""
    for tile_z, tile_y, tile_x in hl.tile([4, 2, 32]):
        acc = hl.zeros([tile_z, tile_y, tile_x], dtype=torch.float32)
        for tile_r in hl.tile(14):
            tmp0 = in0[tile_z, tile_y, tile_r, tile_x].to(torch.float32)
            tmp1 = in1[
                tile_x.index
                + 32 * idx[tile_y].reshape([tile_y, 1, 1])
                + 32 * (tile_r.index.reshape([tile_r, 1]) // 7)
                + 128 * (tile_r.index.reshape([tile_r, 1]) % 7)
                + 896 * tile_z.index.reshape([tile_z, 1, 1, 1])
            ].to(torch.float32)
            tmp2 = tmp0 + tmp1
            out0[tile_z, tile_y, tile_r, tile_x] = tmp2.to(torch.bfloat16)
            acc = acc + torch.sum(tmp2, -2)
        out1[tile_z, tile_y, tile_x] = acc


def test_a_row_by_a_loaded_index_splits_off_the_lane() -> None:
    # The loaded term is int64, the tile terms int32: the int64 row splits
    # off the int32 lane.  (Its gather keeps the bound the loaded index
    # needs, and with it scalar loads, in either order.)
    index, env = _in1_index(
        loaded_row_lane_first_pair_sum,
        (
            torch.empty(4, 2, 14, 32, dtype=torch.bfloat16),
            torch.empty(3584, dtype=torch.bfloat16),
            torch.zeros(2, dtype=torch.int64),
            torch.empty(4, 2, 14, 32, dtype=torch.bfloat16),
            torch.empty(4, 2, 32),
        ),
    )
    split = match_flat_gather_lane(index, env)
    assert split is not None
    assert split.row.meta["val"].dtype is torch.int64
    assert split.lane_dim == 3


def _in1_index(
    kernel: helion.Kernel,
    args: tuple[object, ...] | None = None,
    name: str = "in1",
) -> tuple[object, object]:
    """The index of ``kernel``'s gather of ``name`` (``in1`` by default) once
    bound (to ``args``, the swapped pair's by default), and the binding's
    environment."""
    with cpu_render_target():
        bound = cpu_bind(kernel, _swapped_pair_args(3616) if args is None else args)
    (index,) = (
        node.args[1][0]
        for info in bound.host_function.device_ir.graphs
        for node in info.graph.nodes
        if node.op == "call_function"
        and node.target is memory_ops.load
        and str(node.args[0]) == name
    )
    return index, bound.env


def test_a_lane_first_in_the_sum_splits_off_its_row() -> None:
    # The traced chain ((((x + a) + b) + c) + d) becomes ((((a + b) + c) + d)
    # + x): the matcher's row is the sum of the four other terms, the lane
    # the tile index of tile_x.
    index, env = _in1_index(lane_first_pair_sum)
    split = match_flat_gather_lane(index, env)
    assert split is not None
    assert split.lane_dim == 3
    terms = []
    pending = [split.row]
    while pending:
        node = pending.pop()
        if node.target is torch.ops.aten.add.Tensor:
            pending.extend(reversed(node.args))
        else:
            terms.append(node.target)
    assert terms == [torch.ops.aten.mul.Tensor] * 4


@helion.kernel(backend="cute", static_shapes=True)
def shared_term_pair_sum(
    in0: torch.Tensor, in1: torch.Tensor, out0: torch.Tensor, out1: torch.Tensor
) -> None:
    """``lane_first_pair_sum`` whose gather adds one sum of two terms twice,
    through two adds: the chain reaches that add twice."""
    for tile_z, tile_y, tile_x in hl.tile([4, 2, 32]):
        acc = hl.zeros([tile_z, tile_y, tile_x], dtype=torch.float32)
        for tile_r in hl.tile(14):
            tmp0 = in0[tile_z, tile_y, tile_r, tile_x].to(torch.float32)
            half = 32 * (tile_r.index.reshape([tile_r, 1]) // 7) + 64 * (
                tile_y.index.reshape([tile_y, 1, 1])
            )
            tmp1 = in1[
                tile_x.index
                + half
                + (half + 896 * tile_z.index.reshape([tile_z, 1, 1, 1]))
            ].to(torch.float32)
            tmp2 = tmp0 + tmp1
            out0[tile_z, tile_y, tile_r, tile_x] = tmp2.to(torch.bfloat16)
            acc = acc + torch.sum(tmp2, -2)
        out1[tile_z, tile_y, tile_x] = acc


def test_a_sum_that_adds_a_term_twice_splits_off_its_row() -> None:
    # The row reads the shared sum's two terms twice each, and the adds the
    # rewrite leaves unused, the shared one among them (used by two of
    # them), are erased once each.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        index, env = _in1_index(shared_term_pair_sum)
    assert not [item for item in caught if "already erased" in str(item.message)]
    split = match_flat_gather_lane(index, env)
    assert split is not None
    graph = index.graph
    graph.lint()
    # Four adds sum the row's five terms, one adds the lane: the traced
    # chain's three adds and the shared one are gone.
    index_adds = [
        node
        for node in graph.nodes
        if node.target is torch.ops.aten.add.Tensor
        and node.meta["val"].dtype is torch.int32
    ]
    assert len(index_adds) == 5


@helion.kernel(backend="cute", static_shapes=True)
def captured_index_gather(
    x_flat: torch.Tensor, ids: torch.Tensor, out: torch.Tensor
) -> None:
    """A gather whose index, a lane-first sum over a loaded row, is read in
    the root graph and again in a nested loop, which takes it as an
    argument."""
    for tile_y, tile_x in hl.tile([out.size(0), out.size(1)]):
        index = tile_x.index + 8 * ids[tile_y][:, None] + 8
        acc = x_flat[index].to(torch.float32)
        for _tile_k in hl.tile(4):
            acc = acc + x_flat[index].to(torch.float32)
        out[tile_y, tile_x] = acc


def test_a_nested_loop_takes_the_rewritten_index() -> None:
    # The nested graph's argument list follows the root graph's rewrite: its
    # placeholder stands for the new row + lane, which still reads the
    # loaded row.
    with cpu_render_target():
        bound = cpu_bind(
            captured_index_gather,
            (
                torch.empty(4096, dtype=torch.bfloat16),
                torch.zeros(8, dtype=torch.int32),
                torch.empty(8, 64),
            ),
        )
    device_ir = bound.host_function.device_ir
    resolve = _placeholder_resolver(device_ir)
    (loop,) = (info for info in device_ir.graphs if isinstance(info, ForLoopGraphInfo))
    (index,) = (
        node.args[1][0]
        for node in loop.graph.nodes
        if node.op == "call_function"
        and node.target is memory_ops.load
        and str(node.args[0]) == "x_flat"
    )
    # The loop body reads its argument through _new_var.
    assert index.target is _tracing_ops._new_var
    assert index.args[0].op == "placeholder"
    outer = resolve(index.args[0])
    assert any(outer is node for node in outer.graph.nodes)
    assert match_flat_gather_lane(outer, bound.env) is not None
    assert _reads_memory(index, resolve)


@helion.kernel(backend="cute", static_shapes=False)
def symnode_row_gather(
    x_flat: torch.Tensor, y: torch.Tensor, out: torch.Tensor
) -> None:
    """A gather whose row adds a sum defined before it and ``y.size(1)``,
    whose node the subscript creates after that sum."""
    for tile_r, tile_x in hl.tile([out.size(0), out.size(1)]):
        half = 64 * tile_r.index[:, None] + 128 * tile_r.index[:, None]
        out[tile_r, tile_x] = x_flat[tile_x.index + y.size(1) + half].to(torch.float32)


def test_a_scalar_node_in_the_row_is_added_after_its_definition() -> None:
    # y.size(1) is 64 for every input (marked static): a multiple of the
    # packet, so the row moves, its first add after both its terms.
    y = torch.empty(2, 64)
    torch._dynamo.mark_static(y, 1)
    with cpu_render_target():
        bound = cpu_bind(
            symnode_row_gather,
            (torch.empty(1024, dtype=torch.bfloat16), y, torch.empty(4, 64)),
        )
    (index,) = (
        node.args[1][0]
        for info in bound.host_function.device_ir.graphs
        for node in info.graph.nodes
        if node.op == "call_function"
        and node.target is memory_ops.load
        and str(node.args[0]) == "x_flat"
    )
    assert match_flat_gather_lane(index, bound.env) is not None


@helion.kernel(backend="cute", static_shapes=True)
def doubling_gather(x_flat: torch.Tensor, ids: torch.Tensor, out: torch.Tensor) -> None:
    """A gather whose row doubles a loaded value 12 times: a chain of 4096
    terms."""
    for tile_y, tile_x in hl.tile([out.size(0), out.size(1)]):
        t = 8 * ids[tile_y][:, None]
        t = t + t
        t = t + t
        t = t + t
        t = t + t
        t = t + t
        t = t + t
        t = t + t
        t = t + t
        t = t + t
        t = t + t
        t = t + t
        t = t + t
        out[tile_y, tile_x] = x_flat[(tile_x.index + t) + 8].to(torch.float32)


def test_a_chain_of_too_many_terms_keeps_its_order() -> None:
    # The chain reaches each doubled add twice: past 64 terms it is read no
    # further and keeps its order (its terms are whole packets).
    with cpu_render_target():
        bound = cpu_bind(
            doubling_gather,
            (
                torch.empty(4096, dtype=torch.bfloat16),
                torch.zeros(8, dtype=torch.int32),
                torch.empty(8, 64),
            ),
        )
    (index,) = (
        node.args[1][0]
        for info in bound.host_function.device_ir.graphs
        for node in info.graph.nodes
        if node.op == "call_function"
        and node.target is memory_ops.load
        and str(node.args[0]) == "x_flat"
    )
    assert match_flat_gather_lane(index, bound.env) is None
    assert index.args[1] == 8


@helion.kernel(backend="cute", static_shapes=True)
def span_sum(x_spans: torch.Tensor, out: torch.Tensor) -> None:
    """The sum of each span of 16 bf16 elements of a [656, 16] view, read at
    the span 16 + x + 160 * y: a lane-first index of whole packets on dim
    0, whose stride is 16."""
    for tile_y, tile_x in hl.tile([out.size(0), out.size(1)]):
        rows = x_spans[16 + tile_x.index + 160 * tile_y.index[:, None], :]
        out[tile_y, tile_x] = rows.to(torch.float32).sum(-1)


def test_an_index_of_another_dim_than_the_stride_1_dim_keeps_its_order() -> None:
    # Only the stride-1 dim reads a lane as packets: a span index has no
    # lane to expose and keeps the order it was written in.
    with cpu_render_target():
        bound = cpu_bind(
            span_sum, (torch.empty(656, 16, dtype=torch.bfloat16), torch.empty(4, 160))
        )
    # The load computes its index where it is traced; its copy in the rolled
    # reduction's graph takes that index as an argument.
    indices = [
        index
        for info in bound.host_function.device_ir.graphs
        for node in info.graph.nodes
        if node.op == "call_function"
        and node.target is memory_ops.load
        and str(node.args[0]) == "x_spans"
        and (index := node.args[1][0]).op != "placeholder"
    ]
    assert indices
    for index in indices:
        assert match_flat_gather_lane(index, bound.env) is None
        first = index
        while first.target is torch.ops.aten.add.Tensor:
            first = first.args[0]
        assert first.target is tile_index


@helion.kernel(backend="cute", static_shapes=True)
def part_packet_pair_sum(
    in0: torch.Tensor, in1: torch.Tensor, out0: torch.Tensor, out1: torch.Tensor
) -> None:
    """``lane_first_pair_sum`` whose rows start 36 elements apart along r:
    every other row starts in the middle of a packet."""
    for tile_z, tile_y, tile_x in hl.tile([4, 2, 32]):
        acc = hl.zeros([tile_z, tile_y, tile_x], dtype=torch.float32)
        for tile_r in hl.tile(14):
            tmp0 = in0[tile_z, tile_y, tile_r, tile_x].to(torch.float32)
            tmp1 = in1[
                tile_x.index
                + 36 * (tile_r.index.reshape([tile_r, 1]) // 7)
                + 64 * tile_y.index.reshape([tile_y, 1, 1])
                + 128 * (tile_r.index.reshape([tile_r, 1]) % 7)
                + 896 * tile_z.index.reshape([tile_z, 1, 1, 1])
            ].to(torch.float32)
            tmp2 = tmp0 + tmp1
            out0[tile_z, tile_y, tile_r, tile_x] = tmp2.to(torch.bfloat16)
            acc = acc + torch.sum(tmp2, -2)
        out1[tile_z, tile_y, tile_x] = acc


def test_a_row_of_part_packets_keeps_the_order_of_its_sum() -> None:
    # No packet would read this lane: the chain stays as written, the lane
    # added first.
    index, env = _in1_index(part_packet_pair_sum)
    assert match_flat_gather_lane(index, env) is None
    first = index
    while first.target is torch.ops.aten.add.Tensor:
        first = first.args[0]
    assert first.target is tile_index


@helion.kernel(backend="cute", static_shapes=True)
def scaled_lane_pair_sum(
    in0: torch.Tensor, in1: torch.Tensor, out0: torch.Tensor, out1: torch.Tensor
) -> None:
    """``lane_first_pair_sum`` reading every other element along the lane."""
    for tile_z, tile_y, tile_x in hl.tile([4, 2, 32]):
        acc = hl.zeros([tile_z, tile_y, tile_x], dtype=torch.float32)
        for tile_r in hl.tile(14):
            tmp0 = in0[tile_z, tile_y, tile_r, tile_x].to(torch.float32)
            tmp1 = in1[
                2 * tile_x.index
                + 32 * (tile_r.index.reshape([tile_r, 1]) // 7)
                + 64 * tile_y.index.reshape([tile_y, 1, 1])
                + 128 * (tile_r.index.reshape([tile_r, 1]) % 7)
                + 896 * tile_z.index.reshape([tile_z, 1, 1, 1])
            ].to(torch.float32)
            tmp2 = tmp0 + tmp1
            out0[tile_z, tile_y, tile_r, tile_x] = tmp2.to(torch.bfloat16)
            acc = acc + torch.sum(tmp2, -2)
        out1[tile_z, tile_y, tile_x] = acc


@helion.kernel(backend="cute", static_shapes=True)
def twice_lane_pair_sum(
    in0: torch.Tensor, in1: torch.Tensor, out0: torch.Tensor, out1: torch.Tensor
) -> None:
    """``lane_middle_pair_sum`` adding the lane a second time, last."""
    for tile_z, tile_y, tile_x in hl.tile([4, 2, 32]):
        acc = hl.zeros([tile_z, tile_y, tile_x], dtype=torch.float32)
        for tile_r in hl.tile(14):
            tmp0 = in0[tile_z, tile_y, tile_r, tile_x].to(torch.float32)
            tmp1 = in1[
                32 * (tile_r.index.reshape([tile_r, 1]) // 7)
                + 64 * tile_y.index.reshape([tile_y, 1, 1])
                + tile_x.index
                + 128 * (tile_r.index.reshape([tile_r, 1]) % 7)
                + 896 * tile_z.index.reshape([tile_z, 1, 1, 1])
                + tile_x.index
            ].to(torch.float32)
            tmp2 = tmp0 + tmp1
            out0[tile_z, tile_y, tile_r, tile_x] = tmp2.to(torch.bfloat16)
            acc = acc + torch.sum(tmp2, -2)
        out1[tile_z, tile_y, tile_x] = acc


@helion.kernel(backend="cute", static_shapes=True)
def two_width_pair_sum(
    in0: torch.Tensor, in1: torch.Tensor, out0: torch.Tensor, out1: torch.Tensor
) -> None:
    """``lane_first_pair_sum`` whose last terms join as int64: the lane and
    the first term add in int32 first."""
    for tile_z, tile_y, tile_x in hl.tile([4, 2, 32]):
        acc = hl.zeros([tile_z, tile_y, tile_x], dtype=torch.float32)
        for tile_r in hl.tile(14):
            tmp0 = in0[tile_z, tile_y, tile_r, tile_x].to(torch.float32)
            tmp1 = in1[
                tile_x.index
                + 32 * (tile_r.index.reshape([tile_r, 1]) // 7)
                + (
                    64 * tile_y.index.reshape([tile_y, 1, 1])
                    + 128 * (tile_r.index.reshape([tile_r, 1]) % 7)
                    + 896 * tile_z.index.reshape([tile_z, 1, 1, 1])
                ).to(torch.int64)
            ].to(torch.float32)
            tmp2 = tmp0 + tmp1
            out0[tile_z, tile_y, tile_r, tile_x] = tmp2.to(torch.bfloat16)
            acc = acc + torch.sum(tmp2, -2)
        out1[tile_z, tile_y, tile_x] = acc


@helion.kernel(backend="cute", static_shapes=True)
def wide_lane_pair_sum(
    in0: torch.Tensor, in1: torch.Tensor, out0: torch.Tensor, out1: torch.Tensor
) -> None:
    """``lane_first_pair_sum`` whose lane alone is int64: the chain adds in
    int64, its other terms are int32."""
    for tile_z, tile_y, tile_x in hl.tile([4, 2, 32]):
        acc = hl.zeros([tile_z, tile_y, tile_x], dtype=torch.float32)
        for tile_r in hl.tile(14):
            tmp0 = in0[tile_z, tile_y, tile_r, tile_x].to(torch.float32)
            tmp1 = in1[
                tile_x.index.to(torch.int64)
                + 32 * (tile_r.index.reshape([tile_r, 1]) // 7)
                + 64 * tile_y.index.reshape([tile_y, 1, 1])
                + 128 * (tile_r.index.reshape([tile_r, 1]) % 7)
                + 896 * tile_z.index.reshape([tile_z, 1, 1, 1])
            ].to(torch.float32)
            tmp2 = tmp0 + tmp1
            out0[tile_z, tile_y, tile_r, tile_x] = tmp2.to(torch.bfloat16)
            acc = acc + torch.sum(tmp2, -2)
        out1[tile_z, tile_y, tile_x] = acc


@pytest.mark.parametrize(
    "kernel",
    [scaled_lane_pair_sum, twice_lane_pair_sum, wide_lane_pair_sum],
    ids=["scaled", "twice", "wide_lane"],
)
def test_a_sum_that_cannot_move_its_lane_keeps_the_scalar_gather(
    cpu_only: None, kernel: helion.Kernel
) -> None:
    # A scaled lane is no lane, nor is one the sum adds twice (the rest of
    # the sum then varies along the lane).  Nor can the widths be reconciled
    # where the lane is the chain's only int64 term (the int32 row would add
    # in int32): each keeps its order.
    code = _code(kernel, _swapped_pair_args(3616), SWAPPED_PAIR_CONFIG)
    assert "_cute_load_v16b_if(in1.iterator" not in code
    assert "in1.layout.stride[0])).load()" in code


def test_a_lane_in_an_int32_sum_that_cannot_wrap_loads_packets(cpu_only: None) -> None:
    # The lane and 32 * (r // 7) add in int32 before the int64 term joins.
    # Their sum lies in [0, 63] on every lane the tile masks admit, so its
    # terms join the int64 chain, the lane among them, and the gather loads
    # packets as the lane-last subscript's does.
    code = _code(two_width_pair_sum, _swapped_pair_args(3616), SWAPPED_PAIR_CONFIG)
    assert "_cute_load_v16b_if(in1.iterator" in code
    assert "in1.layout.stride[0])).load()" not in code


@helion.kernel(backend="cute", static_shapes=True)
def scalar_offset_pair_sum(
    in0: torch.Tensor,
    in1: torch.Tensor,
    offs: torch.Tensor,
    out0: torch.Tensor,
    out1: torch.Tensor,
) -> None:
    """``wide_lane_pair_sum`` with a 0-dim int64 term (a scalar load) in the
    chain: the lane is still its only dimensioned int64 term."""
    for tile_z, tile_y, tile_x in hl.tile([4, 2, 32]):
        acc = hl.zeros([tile_z, tile_y, tile_x], dtype=torch.float32)
        for tile_r in hl.tile(14):
            tmp0 = in0[tile_z, tile_y, tile_r, tile_x].to(torch.float32)
            tmp1 = in1[
                tile_x.index.to(torch.int64)
                + 8 * offs[0]
                + 32 * (tile_r.index.reshape([tile_r, 1]) // 7)
                + 64 * tile_y.index.reshape([tile_y, 1, 1])
                + 128 * (tile_r.index.reshape([tile_r, 1]) % 7)
                + 896 * tile_z.index.reshape([tile_z, 1, 1, 1])
            ].to(torch.float32)
            tmp2 = tmp0 + tmp1
            out0[tile_z, tile_y, tile_r, tile_x] = tmp2.to(torch.bfloat16)
            acc = acc + torch.sum(tmp2, -2)
        out1[tile_z, tile_y, tile_x] = acc


@helion.kernel(backend="cute", static_shapes=True)
def scalar_offset_wide_row_pair_sum(
    in0: torch.Tensor,
    in1: torch.Tensor,
    offs: torch.Tensor,
    out0: torch.Tensor,
    out1: torch.Tensor,
) -> None:
    """``scalar_offset_pair_sum`` whose row also holds a dimensioned int64
    term after an int32 one: the rewritten row starts with it."""
    for tile_z, tile_y, tile_x in hl.tile([4, 2, 32]):
        acc = hl.zeros([tile_z, tile_y, tile_x], dtype=torch.float32)
        for tile_r in hl.tile(14):
            tmp0 = in0[tile_z, tile_y, tile_r, tile_x].to(torch.float32)
            tmp1 = in1[
                tile_x.index.to(torch.int64)
                + 8 * offs[0]
                + 32 * (tile_r.index.reshape([tile_r, 1]) // 7)
                + 64 * tile_y.index.reshape([tile_y, 1, 1]).to(torch.int64)
                + 128 * (tile_r.index.reshape([tile_r, 1]) % 7)
                + 896 * tile_z.index.reshape([tile_z, 1, 1, 1])
            ].to(torch.float32)
            tmp2 = tmp0 + tmp1
            out0[tile_z, tile_y, tile_r, tile_x] = tmp2.to(torch.bfloat16)
            acc = acc + torch.sum(tmp2, -2)
        out1[tile_z, tile_y, tile_x] = acc


def _scalar_offset_args() -> tuple[torch.Tensor, ...]:
    in0, in1, out0, out1 = _swapped_pair_args(1 << 20)
    return in0, in1, torch.zeros(1, dtype=torch.int64), out0, out1


def _narrowing_adds(kernel: helion.Kernel) -> list[str]:
    """The adds of the bound device IR whose operands promote to another
    dtype than the add's own."""
    with patch(
        "helion._compiler.cute.thread_budget.shared_memory_budget_bytes",
        return_value=232448,
    ):
        bound = cpu_bind(kernel, _scalar_offset_args())
    narrowing = []
    for info in bound.host_function.device_ir.graphs:
        for node in info.graph.nodes:
            if node.target is not torch.ops.aten.add.Tensor:
                continue
            values = [
                arg.meta.get("val")
                for arg in node.args
                if isinstance(arg, torch.fx.Node)
            ]
            if len(values) == 2 and all(isinstance(v, torch.Tensor) for v in values):
                if torch.result_type(*values) is not node.meta["val"].dtype:
                    narrowing.append(node.name)
    return narrowing


def test_a_scalar_int64_term_does_not_start_the_row(cpu_only: None) -> None:
    # A 0-dim int64 term (8 * offs[0]) does not promote a dimensioned int32
    # one, so an int32 row it started would wrap it.  With the lane the
    # chain's only dimensioned int64 term, the chain keeps its order and the
    # gather its scalar loads; with another dimensioned int64 term after an
    # int32 one, the row starts there and the int64 row splits off the
    # lane.  Either way every add keeps the width its operands promote to.
    code = _code(scalar_offset_pair_sum, _scalar_offset_args(), SWAPPED_PAIR_CONFIG)
    assert "_cute_load_v16b_if(in1.iterator" not in code
    assert _narrowing_adds(scalar_offset_pair_sum) == []
    assert _narrowing_adds(scalar_offset_wide_row_pair_sum) == []
    index, env = _in1_index(scalar_offset_wide_row_pair_sum, _scalar_offset_args())
    split = match_flat_gather_lane(index, env)
    assert split is not None
    assert split.row.meta["val"].dtype is torch.int64


@helion.kernel(backend="cute", static_shapes=True)
def printer_order_loaded_sum(
    in0: torch.Tensor,
    in1: torch.Tensor,
    idx: torch.Tensor,
    out0: torch.Tensor,
    out1: torch.Tensor,
) -> None:
    """``loaded_row_lane_first_pair_sum`` with a constant first, as the
    printer orders a sum's terms: ``160 + tile_x.index`` adds in int32, and
    its sum joins the loaded term's int64 adds."""
    for tile_z, tile_y, tile_x in hl.tile([4, 2, 32]):
        acc = hl.zeros([tile_z, tile_y, tile_x], dtype=torch.float32)
        for tile_r in hl.tile(14):
            tmp0 = in0[tile_z, tile_y, tile_r, tile_x].to(torch.float32)
            tmp1 = in1[
                160
                + tile_x.index
                + 32 * idx[tile_y].reshape([tile_y, 1, 1])
                + 32 * (tile_r.index.reshape([tile_r, 1]) // 7)
                + 128 * (tile_r.index.reshape([tile_r, 1]) % 7)
                + 896 * tile_z.index.reshape([tile_z, 1, 1, 1])
            ].to(torch.float32)
            tmp2 = tmp0 + tmp1
            out0[tile_z, tile_y, tile_r, tile_x] = tmp2.to(torch.bfloat16)
            acc = acc + torch.sum(tmp2, -2)
        out1[tile_z, tile_y, tile_x] = acc


@helion.kernel(backend="cute", static_shapes=True)
def lane_last_loaded_sum(
    in0: torch.Tensor,
    in1: torch.Tensor,
    idx: torch.Tensor,
    out0: torch.Tensor,
    out1: torch.Tensor,
) -> None:
    """``printer_order_loaded_sum`` with the lane added last, as
    helion.inductor's flat_lane() wrote the subscript."""
    for tile_z, tile_y, tile_x in hl.tile([4, 2, 32]):
        acc = hl.zeros([tile_z, tile_y, tile_x], dtype=torch.float32)
        for tile_r in hl.tile(14):
            tmp0 = in0[tile_z, tile_y, tile_r, tile_x].to(torch.float32)
            tmp1 = in1[
                (
                    160
                    + 32 * idx[tile_y].reshape([tile_y, 1, 1])
                    + 32 * (tile_r.index.reshape([tile_r, 1]) // 7)
                    + 128 * (tile_r.index.reshape([tile_r, 1]) % 7)
                    + 896 * tile_z.index.reshape([tile_z, 1, 1, 1])
                )
                + tile_x.index
            ].to(torch.float32)
            tmp2 = tmp0 + tmp1
            out0[tile_z, tile_y, tile_r, tile_x] = tmp2.to(torch.bfloat16)
            acc = acc + torch.sum(tmp2, -2)
        out1[tile_z, tile_y, tile_x] = acc


def _module(code: str, name: str) -> str:
    """Rendered module ``code`` unparsed with kernel ``name`` renamed, without
    its comments and docstrings."""
    tree = ast.parse(code)
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and ast.get_docstring(node) is not None:
            node.body = node.body[1:]
    return ast.unparse(tree).replace(name, "kernel")


def _loaded_sum_args() -> tuple[torch.Tensor, ...]:
    in0, in1, out0, out1 = _swapped_pair_args(4096)
    return in0, in1, torch.zeros(2, dtype=torch.int64), out0, out1


def test_a_lane_after_a_constant_splits_off_a_loaded_row() -> None:
    # 160 + tile_x.index lies in [160, 191] on every lane the tile masks
    # admit, so no partial sum of it wraps: its terms join the int64 chain,
    # and the int64 row of the constant and the four other terms splits off
    # the int32 lane.
    index, env = _in1_index(printer_order_loaded_sum, _loaded_sum_args())
    split = match_flat_gather_lane(index, env)
    assert split is not None
    assert split.row.meta["val"].dtype is torch.int64
    assert split.lane_dim == 3


@pytest.mark.parametrize(
    "config", [None, SWAPPED_PAIR_CONFIG], ids=["default", "vloop_sink"]
)
def test_a_lane_after_a_constant_renders_the_lane_last_code(
    cpu_only: None, config: dict | None
) -> None:
    # Both orders of the sum render one kernel (apart from its name), at the
    # default config and at the V-loop sink layout.
    code = _code(printer_order_loaded_sum, _loaded_sum_args(), config)
    reference = _code(lane_last_loaded_sum, _loaded_sum_args(), config)
    assert _module(code, "printer_order_loaded_sum") == _module(
        reference, "lane_last_loaded_sum"
    )


@helion.kernel(backend="cute", static_shapes=True)
def coefficient_order_gather(
    x_flat: torch.Tensor, ids: torch.Tensor, out: torch.Tensor
) -> None:
    """A gather at x + 8 * y + 16 * ids[y], the terms by coefficient as the
    printer orders them: x + 8 * y adds in int32, and its sum joins the
    loaded term in int64."""
    for tile_y, tile_x in hl.tile([out.size(0), out.size(1)]):
        out[tile_y, tile_x] = x_flat[
            tile_x.index + 8 * tile_y.index[:, None] + 16 * ids[tile_y][:, None]
        ].to(torch.float32)


def test_a_lane_before_a_scaled_tile_index_splits_off_a_loaded_row() -> None:
    # x < 8 and y < 16 keep x + 8 * y in [0, 127] on every lane the tile
    # masks admit: the int64 row 16 * ids[y] + 8 * y splits off the lane.
    index, env = _in1_index(
        coefficient_order_gather,
        (
            torch.empty(4096, dtype=torch.bfloat16),
            torch.zeros(16, dtype=torch.int64),
            torch.empty(16, 8),
        ),
        name="x_flat",
    )
    split = match_flat_gather_lane(index, env)
    assert split is not None
    assert split.row.meta["val"].dtype is torch.int64
    assert split.lane_dim == 1


@helion.kernel(backend="cute", static_shapes=True)
def offset_gather(
    x_flat: torch.Tensor, ids: torch.Tensor, out: torch.Tensor, offset: hl.constexpr
) -> None:
    """A gather at offset + x + 16 * ids[y]: offset + x adds in int32."""
    for tile_y, tile_x in hl.tile([out.size(0), out.size(1)]):
        out[tile_y, tile_x] = x_flat[
            offset + tile_x.index + 16 * ids[tile_y][:, None]
        ].to(torch.float32)


@pytest.mark.parametrize(
    ("offset", "splits"),
    [(2**31 - 32, True), (2**31 - 24, False)],
    ids=["fits", "may_wrap"],
)
def test_an_int32_prefix_splits_only_where_it_cannot_wrap(
    offset: int, splits: bool
) -> None:
    # x < 32: offset + x reaches 2**31 - 1, the largest int32, at offset
    # 2**31 - 32, and the prefix's terms join the chain.  Eight more and
    # the int32 sum can wrap (2**31 - 24 + 31 is -2**31 + 7 in int32) where
    # int64 adds would not: the chain keeps its order.
    index, env = _in1_index(
        offset_gather,
        (
            torch.empty(4096, dtype=torch.bfloat16),
            torch.zeros(4, dtype=torch.int64),
            torch.empty(4, 32),
            offset,
        ),
        name="x_flat",
    )
    split = match_flat_gather_lane(index, env)
    if splits:
        assert split is not None
        assert split.row.meta["val"].dtype is torch.int64
    else:
        assert split is None
        prefix = index.args[0]
        assert prefix.meta["val"].dtype is torch.int32
        assert prefix.args == (prefix.args[0], offset)
        assert prefix.args[0].target is tile_index


@helion.kernel(backend="cute", static_shapes=True)
def loaded_prefix_gather(
    x_flat: torch.Tensor, ids32: torch.Tensor, ids: torch.Tensor, out: torch.Tensor
) -> None:
    """A gather whose int32 prefix x + 8 * ids32[y] holds an int32 loaded
    value, before the int64 16 * ids[y]."""
    for tile_y, tile_x in hl.tile([out.size(0), out.size(1)]):
        out[tile_y, tile_x] = x_flat[
            tile_x.index + 8 * ids32[tile_y][:, None] + 16 * ids[tile_y][:, None]
        ].to(torch.float32)


@helion.kernel(backend="cute", static_shapes=True)
def stored_index_gather(
    x_flat: torch.Tensor, ids: torch.Tensor, out: torch.Tensor, index_out: torch.Tensor
) -> None:
    """``offset_gather`` at offset 8, whose index is stored as well."""
    for tile_y, tile_x in hl.tile([out.size(0), out.size(1)]):
        index = 8 + tile_x.index + 16 * ids[tile_y][:, None]
        out[tile_y, tile_x] = x_flat[index].to(torch.float32)
        index_out[tile_y, tile_x] = index


@helion.kernel(backend="cute", static_shapes=True)
def shifted_tile_gather(
    x_flat: torch.Tensor, ids: torch.Tensor, out: torch.Tensor
) -> None:
    """``offset_gather`` at offset 8 over the tiles of x from 8 to 40."""
    for tile_y, tile_x in hl.tile([0, 8], [out.size(0), out.size(1)]):
        out[tile_y, tile_x] = x_flat[8 + tile_x.index + 16 * ids[tile_y][:, None]].to(
            torch.float32
        )


def _loaded_prefix_args() -> tuple[torch.Tensor, ...]:
    return (
        torch.empty(4096, dtype=torch.bfloat16),
        torch.zeros(4, dtype=torch.int32),
        torch.zeros(4, dtype=torch.int64),
        torch.empty(4, 32),
    )


def _stored_index_args() -> tuple[torch.Tensor, ...]:
    return (
        torch.empty(4096, dtype=torch.bfloat16),
        torch.zeros(4, dtype=torch.int64),
        torch.empty(4, 32),
        torch.empty(4, 32, dtype=torch.int64),
    )


def _shifted_tile_args() -> tuple[torch.Tensor, ...]:
    return (
        torch.empty(4096, dtype=torch.bfloat16),
        torch.zeros(4, dtype=torch.int64),
        torch.empty(4, 40),
    )


@pytest.mark.parametrize(
    ("kernel", "args"),
    [
        (loaded_prefix_gather, _loaded_prefix_args),
        (stored_index_gather, _stored_index_args),
        (shifted_tile_gather, _shifted_tile_args),
    ],
    ids=["loaded_value", "stored_index", "shifted_tile"],
)
def test_an_int32_prefix_without_a_proven_bound_keeps_the_order(
    kernel: helion.Kernel, args: Callable[[], tuple[torch.Tensor, ...]]
) -> None:
    # Nothing bounds a loaded value.  The rewritten index may differ on a
    # lane the tile masks turn off, where the int32 prefix may wrap: an
    # index also stored as a value is read as more than an address, which
    # only an access's mask keeps unread there.  Nor is a tile that does
    # not start at 0 read.  Each chain keeps its order, its int32 prefix
    # first.
    index, env = _in1_index(kernel, args(), name="x_flat")
    assert match_flat_gather_lane(index, env) is None
    prefix = index.args[0]
    assert prefix.meta["val"].dtype is torch.int32
    first = prefix
    while first.target is torch.ops.aten.add.Tensor:
        first = first.args[0]
    assert first.target is tile_index


def test_a_gather_that_may_leave_its_tensor_keeps_its_bound(cpu_only: None) -> None:
    # One element less: the last lane's index, 3583, is past the tensor, so
    # the bound stays and the gather keeps its scalar loads.
    code = _code(swapped_pair_sum, _swapped_pair_args(3583), SWAPPED_PAIR_CONFIG)
    assert "_cute_load_v16b_if(in1.iterator" not in code
    assert "< 3583" in code


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="runs the kernel")
def test_a_gather_whose_row_divides_a_tile_index_matches_the_reference() -> None:
    # The packets of in1 hold the elements the scalar gather reads: the sums
    # and the stored add match torch on the swapped pair.
    in0 = torch.randn(4, 2, 14, 32, device=DEVICE, dtype=torch.bfloat16)
    in1 = torch.randn(3584, device=DEVICE, dtype=torch.bfloat16)
    out0 = torch.empty_like(in0)
    out1 = torch.empty(4, 2, 32, device=DEVICE)
    args = (in0, in1, out0, out1)
    bound = swapped_pair_sum.bind(args)
    config = bound.config_spec.normalized_config(
        helion.Config.from_dict(SWAPPED_PAIR_CONFIG)
    )
    assert "_cute_load_v16b_if(in1.iterator" in bound.to_code(config)
    bound.compile_config(config)(*args)
    r = torch.arange(14, device=DEVICE)
    y = torch.arange(2, device=DEVICE)
    z = torch.arange(4, device=DEVICE)
    row = (
        32 * (r[None, None, :] // 7)
        + 64 * y[None, :, None]
        + 128 * (r[None, None, :] % 7)
        + 896 * z[:, None, None]
    )
    index = row[..., None] + torch.arange(32, device=DEVICE)
    expected = in0.float() + in1[index].float()
    torch.testing.assert_close(out0, expected.to(torch.bfloat16))
    torch.testing.assert_close(out1, expected.sum(2), rtol=1e-4, atol=1e-4)


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def wide_divisor_pair_sum(
    in0: torch.Tensor, in1: torch.Tensor, out0: torch.Tensor, out1: torch.Tensor
) -> None:
    """``swapped_pair_sum`` whose row divides tile_r by 2**32 + 1, a divisor
    the int32 index arithmetic wraps to 1: the analysis models no such
    division, so the gather keeps its bound."""
    for tile_z, tile_y, tile_x in hl.tile([4, 2, 32]):
        acc = hl.zeros([tile_z, tile_y, tile_x], dtype=torch.float32)
        for tile_r in hl.tile(14):
            tmp0 = in0[tile_z, tile_y, tile_r, tile_x].to(torch.float32)
            row = (
                32 * (tile_r.index.reshape([tile_r, 1]) // 4294967297)
                + 64 * tile_y.index.reshape([tile_y, 1, 1])
                + 128 * (tile_r.index.reshape([tile_r, 1]) % 7)
                + 896 * tile_z.index.reshape([tile_z, 1, 1, 1])
            )
            tmp1 = in1[row + tile_x.index].to(torch.float32)
            tmp2 = tmp0 + tmp1
            out0[tile_z, tile_y, tile_r, tile_x] = tmp2.to(torch.bfloat16)
            acc = acc + torch.sum(tmp2, -2)
        out1[tile_z, tile_y, tile_x] = acc


def test_a_divisor_past_int32_keeps_the_bound(cpu_only: None) -> None:
    code = _code(wide_divisor_pair_sum, _swapped_pair_args(3583), SWAPPED_PAIR_CONFIG)
    assert "< 3583" in code
    assert "_cute_load_v16b_if(in1.iterator" not in code


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def strided_copy(x: torch.Tensor, out: torch.Tensor) -> None:
    """A gather at twice the tile's index, which no vector loop sinks."""
    for tile in hl.tile(out.size(0)):
        out[tile] = x[tile.index * 2]


def test_the_sink_knob_alone_leaves_a_kernel_where_nothing_sinks(
    cpu_only: None,
) -> None:
    # The gather's bound is provable, but nothing sinks: the kernel is
    # generated again with the knob off, its bound kept.
    args = (torch.empty(64), torch.empty(32))
    off = _code(strided_copy, args, {"block_sizes": [32]})
    on = _code(strided_copy, args, {"block_sizes": [32], "cute_vloop_sink": True})
    assert "< 64" in off
    assert on == off


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def gathered_rhs_mm(mask: torch.Tensor, v: torch.Tensor, out: torch.Tensor) -> None:
    """A matmul whose right operand is gathered through its contraction
    tile's index."""
    for tile_k, tile_h in hl.tile([mask.size(1), v.size(1)]):
        acc = hl.zeros([tile_k, tile_h], dtype=torch.float32)
        for tile_q in hl.tile(mask.size(0)):
            acc = acc + mask[tile_q, tile_k].T @ v[tile_q.index * 1, tile_h]
        out[tile_k, tile_h] = acc.to(out.dtype)


def test_the_sink_knob_alone_leaves_a_matmul_where_nothing_sinks(
    cpu_only: None,
) -> None:
    # The gathered operand's bound is provable, but no vector loop sinks in
    # a matmul: the knob leaves the code as it is.
    args = tuple(torch.empty(32, 32, dtype=torch.bfloat16) for _ in range(3))
    off = _code(gathered_rhs_mm, args, {"block_sizes": [16, 16, 16]})
    on = _code(
        gathered_rhs_mm, args, {"block_sizes": [16, 16, 16], "cute_vloop_sink": True}
    )
    assert on == off


@helion.kernel(backend="cute", static_shapes=True)
def prefix_forms_gather(
    x_flat: torch.Tensor, ids: torch.Tensor, out: torch.Tensor
) -> None:
    """Integer forms of tile_y's index beside the gather of x_flat."""
    for tile_y, tile_x in hl.tile([out.size(0), out.size(1)]):
        y = tile_y.index[:, None]
        terms = (y // 4) + (y % 64) + (y % 3) + (40 - y)
        out[tile_y, tile_x] = x_flat[
            terms + tile_x.index + 16 * ids[tile_y][:, None]
        ].to(torch.float32)


def test_the_prefix_intervals_of_integer_forms(cpu_only: None) -> None:
    # tile_y's index lies in [0, 3] (4 rows): a quotient takes the floor of
    # each end, a remainder that wraps no multiple of its divisor keeps the
    # range, one that may wrap spans the divisor, and a difference subtracts
    # the far end.
    with cpu_render_target():
        bound = cpu_bind(
            prefix_forms_gather,
            (
                torch.empty(4096, dtype=torch.bfloat16),
                torch.zeros(4, dtype=torch.int64),
                torch.empty(4, 32),
            ),
        )
    device_ir = bound.host_function.device_ir
    bounds = _PrefixBounds(bound.env, device_ir.noncanonical_task_origin_block_ids)
    found: dict[str, tuple[int, int] | None] = {}
    for info in device_ir.graphs:
        for node in info.graph.nodes:
            if node.target is torch.ops.aten.div.Tensor_mode:
                found["quotient"] = bounds.interval(node)
            elif node.target is torch.ops.aten.remainder.Scalar:
                found[f"remainder-{node.args[1]}"] = bounds.interval(node)
            elif node.target is torch.ops.aten.sub.Tensor:
                found["difference"] = bounds.interval(node)
    assert found == {
        "quotient": (0, 0),
        "remainder-64": (0, 3),
        "remainder-3": (0, 2),
        "difference": (37, 40),
    }, found


def _plus_ones(y: torch.Tensor, count: int) -> torch.Tensor:
    for _ in range(count):
        y = y + 1
    return y


@helion.kernel(backend="cute", static_shapes=True)
def deep_prefix_gather(
    x_flat: torch.Tensor, ids: torch.Tensor, out: torch.Tensor
) -> None:
    """A chain of 70 adds and a float product beside the gather of x_flat."""
    for tile_y, tile_x in hl.tile([out.size(0), out.size(1)]):
        y = tile_y.index[:, None]
        terms = _plus_ones(y, 70) + (y * 0.5).to(torch.int64)
        out[tile_y, tile_x] = x_flat[
            terms + tile_x.index + 16 * ids[tile_y][:, None]
        ].to(torch.float32)


def test_the_prefix_intervals_stop_at_the_depth_bound_and_floats(
    cpu_only: None,
) -> None:
    # Over tile_y's [0, 3], the chain's 60th add lies in [60, 63]; its 70th
    # is past the depth bound (64), and a float product converted to an
    # integer has no interval.
    with cpu_render_target():
        bound = cpu_bind(
            deep_prefix_gather,
            (
                torch.empty(4096, dtype=torch.bfloat16),
                torch.zeros(4, dtype=torch.int64),
                torch.empty(4, 32),
            ),
        )
    device_ir = bound.host_function.device_ir
    nodes = [node for info in device_ir.graphs for node in info.graph.nodes]
    adds = [node for node in nodes if node.target is torch.ops.aten.add.Tensor]
    (converted,) = (
        node
        for node in nodes
        if node.target is torch.ops.prims.convert_element_type.default
        and node.args[1] is torch.int64
    )

    def interval(node: torch.fx.Node) -> tuple[int, int] | None:
        # A fresh analysis each: it memoizes each node's interval.
        bounds = _PrefixBounds(bound.env, device_ir.noncanonical_task_origin_block_ids)
        return bounds.interval(node)

    assert interval(adds[59]) == (60, 63)
    assert interval(adds[69]) is None
    assert interval(converted) is None
