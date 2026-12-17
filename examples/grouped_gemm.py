"""
Grouped GEMM Example
====================

This example demonstrates grouped matrix multiplication (GEMM) where multiple
input matrices ``A_i`` (with potentially different numbers of rows ``M_i``)
are multiplied against a shared weight matrix ``B`` (or one per group). The
results are concatenated in the original group order.

Key ideas used in this implementation:

- Pack all groups' rows into one contiguous tensor ``A_packed`` with shape
  ``[sum(M_i), K]``. This improves memory locality and simplifies indexing.

- Represent group boundaries with ``group_offsets`` (size ``G+1``), so that
  rows for group ``g`` live in ``A_packed[group_offsets[g]:group_offsets[g+1]]``.

- Use data-dependent tiling over the concatenated row dimension to efficiently
  support jagged group sizes (different ``M_i`` per group) without padding.

Five kernels are provided:

1) ``grouped_gemm_jagged`` - a simple kernel that iterates groups and tiles
   dynamically.
2) ``grouped_gemm_jagged_persistent`` - a persistent kernel with dynamic tile
   assignment for better load balancing across streaming multiprocessors (SMs).
3) ``grouped_gemm_shared_weight`` - the shared-weight product as one static
   tile space over the packed rows, with persistence left to the autotuner
   (the plain GEMM formulation, which gets the autotuner's GEMM search).
4) ``grouped_gemm_jagged_moe`` - the simple kernel with one weight matrix per
   group, ``B[g]``, as in a Mixture-of-Experts layer.
5) ``grouped_gemm_jagged_persistent_round_robin`` - the persistent kernel in
   the form tuned for the Triton backend: tiles dealt round-robin across
   groups, up to 256x256.
"""

# %%
# Imports and Dependencies
# ------------------------

# %%
from __future__ import annotations

import itertools
from typing import Callable

import torch

import helion
from helion._testing import DEVICE
from helion._testing import run_example
import helion.language as hl

# %%
# Grouped GEMM Kernel - Basic Implementation
# ------------------------------------------


# %%
@helion.kernel(
    # Intentional: per-group tiles over device-dependent row counts; the flat
    # padded alternative is examples/grouped_gemm_capacity.py.
    ignore_warnings=[helion.exc.NestedTileUnderGridCollapse],
    static_shapes=False,
)
def grouped_gemm_jagged(
    A_packed: torch.Tensor,  # [total_M, K], where total_M == sum(M_i)
    B: torch.Tensor,  # [K, N] shared across all groups
    group_offsets: torch.Tensor,  # [G+1], int32/int64, row offsets into A_packed
) -> torch.Tensor:  # [total_M, N] concatenated outputs for all groups
    """
    Perform grouped GEMM on jagged inputs using row offsets.

    Args:
        A_packed: Row-wise concatenation of per-group inputs ``A_i``,
            shape ``[sum(M_i), K]``.
        B: Shared weight matrix, shape ``[K, N]``.
        group_offsets: Row offsets delimiting each group within ``A_packed``,
            shape ``[G+1]``. For group ``g``: rows are
            ``start = group_offsets[g]`` to ``end = group_offsets[g+1]``.

    Returns:
        Output tensor of shape ``[sum(M_i), N]`` equal to
        ``torch.cat([A_i @ B for i in groups], dim=0)``.
    """
    total_M, K = A_packed.shape
    K2, N = B.shape
    assert K == K2, "K dimension mismatch between A_packed and B"

    out = torch.empty(
        total_M,
        N,
        dtype=torch.promote_types(A_packed.dtype, B.dtype),
        device=A_packed.device,
    )

    G = group_offsets.size(0) - 1

    # Process each group independently, tiling over its specific M_g dimension
    for g in hl.grid(G):
        start = group_offsets[g]
        end = group_offsets[g + 1]
        M_g = end - start
        if M_g != 0:
            # Create 2D tiling pattern over output dimensions (M_g x N) for current group
            for tile_m, tile_n in hl.tile([M_g, N]):
                acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
                # K-reduction loop: multiply tiles along K dimension
                for tile_k in hl.tile(K):
                    a_blk = A_packed[start + tile_m.index, tile_k]
                    b_blk = B[tile_k, tile_n]
                    # Perform fused multiply-add with FP32 accumulation for numerical stability
                    acc = torch.addmm(acc, a_blk, b_blk)
                # Convert accumulator to output dtype and store result
                out[start + tile_m.index, tile_n] = acc.to(out.dtype)

    return out


# %%
# Grouped GEMM Kernel - Persistent Implementation
# -----------------------------------------------


# %%
@helion.kernel(static_shapes=False)
def grouped_gemm_jagged_persistent(
    A_packed: torch.Tensor,  # [total_M, K]
    B: torch.Tensor,  # [K, N]
    group_offsets: torch.Tensor,  # [G+1], row offsets into A_packed
) -> torch.Tensor:
    """
    Persistent grouped GEMM with dynamic tile metadata computation.

    This variant computes tile assignments dynamically in the kernel,
    similar to TritonBench's WS variant.

    Args:
        A_packed: Packed A, concatenated by rows across groups, ``[sum(M_i), K]``.
        B: Shared weight matrix, ``[K, N]``.
        group_offsets: Row offsets delimiting each group within ``A_packed``.

    Returns:
        Output tensor of shape ``[sum(M_i), N]``.
    """
    # Set worker count to match the backend's persistent worker abstraction.
    num_workers = helion.runtime.get_num_sm(A_packed.device)

    # Define tunable block sizes for M, N dimensions (auto-tuned at runtime)
    BLOCK_M = hl.register_block_size(32, 128)
    BLOCK_N = hl.register_block_size(32, 128)
    total_M, K = A_packed.shape
    K2, N = B.shape
    assert K == K2

    out = torch.zeros(
        total_M,
        N,
        dtype=torch.promote_types(A_packed.dtype, B.dtype),
        device=A_packed.device,
    )

    G = group_offsets.size(0) - 1

    for worker_id in hl.grid(num_workers):
        # Persistent thread pattern: each worker processes tiles across all groups
        # using strided/interleaved assignment for load balancing.
        # (i.e. each worker takes every num_workers-th tile. e.g., worker 0 takes tiles 0, N, 2N, ...)
        for g in hl.grid(G):
            group_start = group_offsets[g]
            group_end = group_offsets[g + 1]
            m_size = group_end - group_start

            if m_size > 0:
                # Compute tile grid dimensions for current group
                num_m_tiles = (m_size + BLOCK_M - 1) // BLOCK_M
                # Calculate number of N tiles (shared across all groups)
                num_n_tiles = (N + BLOCK_N - 1) // BLOCK_N
                num_group_tiles = num_m_tiles * num_n_tiles

                # Distribute tiles among workers using strided access pattern
                for local_tile in hl.grid(num_group_tiles):
                    tile_in_group = local_tile * num_workers + worker_id
                    if tile_in_group < num_group_tiles:
                        # Convert linear tile index to 2D (M, N) tile coordinates
                        # pyrefly: ignore[unsupported-operation]
                        m_tile_idx = tile_in_group % num_m_tiles
                        # pyrefly: ignore[unsupported-operation]
                        n_tile_idx = tile_in_group // num_m_tiles

                        # Compute global memory indices for current tile
                        base_row = group_start + m_tile_idx * BLOCK_M
                        # pyrefly: ignore[unsupported-operation]
                        base_col = n_tile_idx * BLOCK_N

                        # Generate row and column index ranges for tile access
                        row_idx = base_row + hl.arange(BLOCK_M)
                        col_idx = base_col + hl.arange(BLOCK_N)

                        # Apply boundary masks to handle partial tiles at edges
                        rows_valid = row_idx < group_end
                        cols_valid = col_idx < N

                        # Initialize FP32 accumulator for numerical precision
                        acc = hl.zeros([BLOCK_M, BLOCK_N], dtype=torch.float32)

                        # Iterate over K dimension in blocks for matrix multiplication
                        for k_tile in hl.tile(K):
                            k_idx = k_tile.index

                            # Load tiles from A_packed and B with boundary checking
                            a_blk = hl.load(
                                A_packed,
                                [row_idx, k_idx],
                                extra_mask=rows_valid[  # pyrefly: ignore[bad-index]
                                    :, None
                                ],
                            )
                            b_blk = hl.load(
                                B,
                                [k_idx, col_idx],
                                extra_mask=cols_valid[None, :],  # pyrefly: ignore[bad-index]
                            )

                            # Perform tile-level matrix multiplication and accumulate
                            acc = torch.addmm(acc, a_blk, b_blk)

                        # Write accumulated result to output with boundary masking
                        # pyrefly: ignore[bad-index]
                        valid_2d = rows_valid[:, None] & cols_valid[None, :]
                        hl.store(
                            out,
                            [row_idx, col_idx],
                            acc.to(out.dtype),
                            extra_mask=valid_2d,
                        )

    return out


# %%
# Grouped GEMM Kernel - Shared Weight, Backend-Scheduled
# -------------------------------------------------------


# %%
@helion.kernel(static_shapes=True)
def grouped_gemm_shared_weight(
    A_packed: torch.Tensor,  # [total_M, K]
    B: torch.Tensor,  # [K, N], shared by every group
    group_offsets: torch.Tensor,  # [G+1], kept for the grouped-GEMM interface
) -> torch.Tensor:
    """
    Grouped GEMM over packed rows with one weight matrix shared by every group.

    With a single ``B`` the grouped product ``cat([A_i @ B])`` is the dense
    GEMM over ``A_packed``: no row needs to know its group, so the output
    tiles may cross group boundaries and the whole product is one static
    tile space. Persistence, tile order and the tensor-core pipeline are
    left to the autotuner's GEMM search (the body is the plain ``matmul``
    example's; that example additionally pins two range knobs). The two
    kernels above keep the group structure in the program:
    ``grouped_gemm_jagged_persistent`` schedules tiles itself (register-index
    tiles under data-dependent branches, a schedule the CuTe segmented-matmul
    normalization reads back as the per-group tile loop under the autotuner's
    structural policy), and ``grouped_gemm_jagged`` tiles each group on its own
    (a data-dependent M extent per group). This kernel lives beside them to show
    that, for a shared weight, the grouping adds nothing the dense product lacks.

    Args:
        A_packed: Row-wise concatenation of the groups' inputs, ``[sum(M_i), K]``.
        B: Shared weight matrix, ``[K, N]``.
        group_offsets: Row offsets delimiting the groups; unused by the math,
            kept so the three kernels share one calling convention.

    Returns:
        ``A_packed @ B`` of shape ``[sum(M_i), N]``.
    """
    total_M, K = A_packed.shape
    K2, N = B.shape
    assert K == K2, "K dimension mismatch between A_packed and B"
    out = torch.empty(
        total_M,
        N,
        dtype=torch.promote_types(A_packed.dtype, B.dtype),
        device=A_packed.device,
    )
    for tile_m, tile_n in hl.tile([total_M, N]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(K):
            acc = torch.addmm(acc, A_packed[tile_m, tile_k], B[tile_k, tile_n])
        out[tile_m, tile_n] = acc.to(out.dtype)
    return out


# %%
# Grouped GEMM Kernel - One Weight Matrix per Group
# -------------------------------------------------


# %%
@helion.kernel(
    # Intentional: per-expert tiles over device-dependent row counts (the MoE
    # variant of grouped_gemm_jagged); see grouped_gemm_capacity.py for flat.
    ignore_warnings=[helion.exc.NestedTileUnderGridCollapse],
    static_shapes=True,
)
def grouped_gemm_jagged_moe(
    A_packed: torch.Tensor,
    B: torch.Tensor,
    group_offsets: torch.Tensor,
) -> torch.Tensor:
    """
    Grouped GEMM with one weight matrix per group, as in a Mixture-of-Experts
    layer, where the rows routed to expert ``g`` are multiplied by ``B[g]``.

    Args:
        A_packed: Rows of all groups, sorted by group, shape ``[total_M, K]``.
        B: Per-group weight matrices, shape ``[G, K, N]``.
        group_offsets: Row offsets delimiting each group within ``A_packed``,
            shape ``[G+1]``, with ``group_offsets[G] == total_M``.

    Returns:
        Output tensor of shape ``[total_M, N]`` whose rows
        ``group_offsets[g]:group_offsets[g+1]`` hold ``A_g @ B[g]``.
    """
    total_M, K = A_packed.shape
    G, K2, N = B.shape
    assert K == K2, "K dimension mismatch between A_packed and B"

    out = torch.empty(
        total_M,
        N,
        dtype=torch.promote_types(A_packed.dtype, B.dtype),
        device=A_packed.device,
    )

    for g in hl.grid(G):
        start = group_offsets[g]
        end = group_offsets[g + 1]
        for tile_m in hl.tile(start, end):
            for tile_n in hl.tile(N):
                acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
                for tile_k in hl.tile(K):
                    acc = torch.addmm(
                        acc, A_packed[tile_m, tile_k], B[g, tile_k, tile_n]
                    )
                out[tile_m, tile_n] = acc.to(out.dtype)

    return out


# %%
# Grouped GEMM Kernel - Persistent, Tuned for Triton
# --------------------------------------------------


# %%
@helion.kernel(static_shapes=False)
def grouped_gemm_jagged_persistent_round_robin(
    A_packed: torch.Tensor,  # [total_M, K]
    B: torch.Tensor,  # [K, N]
    group_offsets: torch.Tensor,  # [G+1], row offsets into A_packed
) -> torch.Tensor:
    """
    Persistent grouped GEMM whose output tiles are dealt round-robin across
    groups: the form of ``grouped_gemm_jagged_persistent`` tuned for the
    Triton backend, where the TritonBench wrappers below run it.

    It differs from ``grouped_gemm_jagged_persistent`` in three ways:

    - The tiles of all groups, one group after the other, are dealt to the
      workers round-robin, so that groups with fewer tiles than there are
      workers do not all land on the low-numbered workers, and each worker
      steps only through the tiles it takes. Each group's deal starts after
      a count of the earlier groups' tiles, ``group_start // BLOCK_M`` row
      tiles per column of tiles: exact when their sizes are multiples of
      ``BLOCK_M``, and low otherwise, so that groups of fewer rows than
      ``BLOCK_M`` can start on the same workers.
    - Tiles range up to 256x256 (large bf16 GEMMs want 256-wide tiles on AMD
      MI350).
    - The output is allocated with ``torch.empty`` instead of ``torch.zeros``:
      every output element of a group is stored by exactly one tile.

    ``grouped_gemm_jagged_persistent`` keeps its schedule, which the CuTe
    backend's segmented-matmul normalization reads back as a per-group tile
    loop.

    Args:
        A_packed: Packed A, concatenated by rows across groups, ``[sum(M_i), K]``.
        B: Shared weight matrix, ``[K, N]``.
        group_offsets: Row offsets delimiting each group within ``A_packed``,
            ``[G+1]``. Rows that no group covers are left uninitialized
            (the offsets of ``_pack_group_inputs`` cover every row).

    Returns:
        Output tensor of shape ``[sum(M_i), N]``.
    """
    # One program per worker, as in grouped_gemm_jagged_persistent.
    num_workers = helion.runtime.get_num_sm(A_packed.device)

    # Tunable block sizes for M and N, up to 256 wide.
    BLOCK_M = hl.register_block_size(32, 256)
    BLOCK_N = hl.register_block_size(32, 256)
    total_M, K = A_packed.shape
    K2, N = B.shape
    assert K == K2

    # Every output element of a group is stored by exactly one tile.
    out = torch.empty(
        total_M,
        N,
        dtype=torch.promote_types(A_packed.dtype, B.dtype),
        device=A_packed.device,
    )

    G = group_offsets.size(0) - 1

    for worker_id in hl.grid(num_workers):
        for g in hl.grid(G):
            group_start = group_offsets[g]
            group_end = group_offsets[g + 1]
            m_size = group_end - group_start

            if m_size > 0:
                # Tile grid of the group (the row tiles counted from
                # m_size - 1, so that no intermediate exceeds m_size)
                num_m_tiles = (m_size - 1) // BLOCK_M + 1
                num_n_tiles = (N + BLOCK_N - 1) // BLOCK_N
                # With int32 offsets and N < 2**31, the tile counts and tile
                # indices below stay under 2**31 for outputs of fewer than
                # 2**40 elements: tiles are at least 32x32, and for r rows
                # (r <= total_M), ceil(r / 32) * ceil(N / 32) is at most
                # r * N / 1024 + r / 32 + N / 32 + 1.
                num_group_tiles = num_m_tiles * num_n_tiles

                # The deal continues from the earlier groups. This count of
                # their tiles is exact when their sizes are multiples of
                # BLOCK_M and low otherwise, so that the deal may start on
                # workers that took the previous group's last tiles: that
                # costs balance, not results, since any start gives every
                # tile of the group to exactly one worker.
                tiles_before = group_start // BLOCK_M * num_n_tiles
                # The worker's first tile of the group, in [0, num_workers):
                # Helion's % follows Python, whatever the dividend's sign.
                first_tile = (worker_id - tiles_before) % num_workers
                # The worker takes tiles first_tile, first_tile + num_workers,
                # ... below num_group_tiles: exactly this many.
                worker_tiles = (
                    num_group_tiles - first_tile + num_workers - 1
                ) // num_workers
                for local_tile in hl.grid(worker_tiles):
                    tile_in_group = local_tile * num_workers + first_tile
                    # Convert linear tile index to 2D (M, N) tile coordinates
                    # pyrefly: ignore[unsupported-operation]
                    m_tile_idx = tile_in_group % num_m_tiles
                    # pyrefly: ignore[unsupported-operation]
                    n_tile_idx = tile_in_group // num_m_tiles

                    # Compute global memory indices for current tile
                    base_row = group_start + m_tile_idx * BLOCK_M
                    # pyrefly: ignore[unsupported-operation]
                    base_col = n_tile_idx * BLOCK_N

                    # Generate row and column index ranges for tile access
                    row_idx = base_row + hl.arange(BLOCK_M)
                    col_idx = base_col + hl.arange(BLOCK_N)

                    # Apply boundary masks to handle partial tiles at edges
                    rows_valid = row_idx < group_end
                    cols_valid = col_idx < N

                    # Initialize FP32 accumulator for numerical precision
                    acc = hl.zeros([BLOCK_M, BLOCK_N], dtype=torch.float32)

                    # Iterate over K dimension in blocks for matrix multiplication
                    for k_tile in hl.tile(K):
                        k_idx = k_tile.index

                        # Load tiles from A_packed and B with boundary checking
                        a_blk = hl.load(
                            A_packed,
                            [row_idx, k_idx],
                            extra_mask=rows_valid[:, None],  # pyrefly: ignore[bad-index]
                        )
                        b_blk = hl.load(
                            B,
                            [k_idx, col_idx],
                            extra_mask=cols_valid[None, :],  # pyrefly: ignore[bad-index]
                        )

                        # Perform tile-level matrix multiplication and accumulate
                        acc = torch.addmm(acc, a_blk, b_blk)

                    # Write accumulated result to output with boundary masking
                    # pyrefly: ignore[bad-index]
                    valid_2d = rows_valid[:, None] & cols_valid[None, :]
                    hl.store(
                        out,
                        [row_idx, col_idx],
                        acc.to(out.dtype),
                        extra_mask=valid_2d,
                    )

    return out


# %%
# Data Preparation Utilities
# --------------------------


# %%
def _pack_group_inputs(
    group_A: list[torch.Tensor], group_B: list[torch.Tensor]
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    Build ``A_packed``, shared ``B``, and ``group_offsets`` from grouped inputs.

    Expectations:
    - All ``A_i`` share the same ``K`` and dtype/device.
    - All groups share the same ``B`` (as produced by TritonBench inputs).

    Returns ``(A_packed, B_shared, group_offsets)`` where
    ``group_offsets`` has length ``G+1`` with ``group_offsets[0] == 0`` and
    ``group_offsets[g+1] - group_offsets[g] == M_g``.
    """
    assert len(group_A) > 0
    device = group_A[0].device
    dtype = group_A[0].dtype

    # Extract shared weight matrix B (same for all groups in TritonBench)
    B_shared = group_B[0]

    # Compute group offsets and concatenate all A matrices row-wise
    M_sizes = [int(a.size(0)) for a in group_A]
    starts = [0]
    for m in M_sizes:
        starts.append(starts[-1] + m)
    group_offsets = torch.tensor(starts, device=device, dtype=torch.int32)
    A_packed = torch.cat(group_A, dim=0).to(device=device, dtype=dtype).contiguous()
    return A_packed, B_shared, group_offsets


def _pack_group_inputs_per_call(
    group_A: list[torch.Tensor], group_B: list[torch.Tensor]
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    ``_pack_group_inputs`` for packing inside a timed call: the same tensors
    (under the same expectations), built without waiting for the device on
    CUDA and ROCm.

    ``torch.tensor(..., device=...)`` copies the offsets from pageable host
    memory, which waits for the work queued on the device, so a timed loop
    would leave the device idle while the host launches the next call. On
    CUDA and ROCm devices the offsets are built in pinned host memory and
    copied asynchronously; the caching host allocator keeps the buffer until
    the copy has run. Elsewhere they are copied from pageable memory, as in
    ``_pack_group_inputs``.
    """
    device = group_A[0].device
    starts = [0, *itertools.accumulate(int(a.size(0)) for a in group_A)]
    pinned = device.type == "cuda"
    group_offsets = torch.tensor(
        starts, dtype=torch.int32, device=torch.device("cpu"), pin_memory=pinned
    ).to(device, non_blocking=pinned)
    return torch.cat(group_A, dim=0), group_B[0], group_offsets


# %%
# TritonBench Integration Wrappers
# --------------------------------


# %%
def grouped_gemm_jagged_tritonbench(
    tb_op: object,
    group_A: list[torch.Tensor],
    group_B: list[torch.Tensor],
    w: torch.Tensor | None = None,
    split: torch.Tensor | None = None,
) -> Callable[[], torch.Tensor]:
    """Adapter for basic grouped GEMM kernel to work with TritonBench benchmark suite."""

    def inner() -> torch.Tensor:
        A_packed, B_shared, group_offsets = _pack_group_inputs(group_A, group_B)
        return grouped_gemm_jagged(A_packed, B_shared, group_offsets)

    return inner


def grouped_gemm_shared_weight_example(
    group_A: list[torch.Tensor], group_B: list[torch.Tensor]
) -> torch.Tensor:
    """Runs the shared-weight kernel on packed inputs."""
    A_packed, B_shared, group_offsets = _pack_group_inputs(group_A, group_B)
    return grouped_gemm_shared_weight(A_packed, B_shared, group_offsets)


def _tritonbench_persistent_kernel() -> helion.Kernel[torch.Tensor]:
    """
    The persistent kernel of the TritonBench wrappers below:
    ``grouped_gemm_jagged_persistent_round_robin`` on the Triton backend, where
    it was tuned, and ``grouped_gemm_jagged_persistent`` on the others, TileIR
    (which extends the Triton backend) among them.
    """
    if grouped_gemm_jagged_persistent_round_robin.settings.backend == "triton":
        return grouped_gemm_jagged_persistent_round_robin
    return grouped_gemm_jagged_persistent


def grouped_gemm_jagged_persistent_tritonbench(
    tb_op: object,
    group_A: list[torch.Tensor],
    group_B: list[torch.Tensor],
    w: torch.Tensor | None = None,
    split: torch.Tensor | None = None,
) -> Callable[[], torch.Tensor]:
    """Adapter for persistent grouped GEMM kernel with dynamic work distribution for TritonBench.

    Every timed call packs the inputs, as TritonBench's ``aten_grouped_mm``
    baseline does (``grouped_gemm_jagged_persistent_preprocessed_tritonbench``
    packs once, as ``preprocessed_aten_grouped_mm`` does).
    """
    kernel = _tritonbench_persistent_kernel()

    def inner() -> torch.Tensor:
        A_packed, B_shared, group_offsets = _pack_group_inputs_per_call(
            group_A, group_B
        )
        return kernel(A_packed, B_shared, group_offsets)

    return inner


def grouped_gemm_jagged_persistent_preprocessed_tritonbench(
    tb_op: object,
    group_A: list[torch.Tensor],
    group_B: list[torch.Tensor],
    w: torch.Tensor | None = None,
    split: torch.Tensor | None = None,
) -> Callable[[], torch.Tensor]:
    """Adapter for the persistent grouped GEMM kernel with the inputs packed once,
    outside the timed call, as TritonBench's ``preprocessed_aten_grouped_mm``
    does."""
    kernel = _tritonbench_persistent_kernel()
    A_packed, B_shared, group_offsets = _pack_group_inputs(group_A, group_B)

    def inner() -> torch.Tensor:
        return kernel(A_packed, B_shared, group_offsets)

    return inner


# %%
# Reference Implementation for Validation
# ---------------------------------------


# %%
def _reference_grouped_gemm(
    group_A: list[torch.Tensor], group_B: list[torch.Tensor]
) -> torch.Tensor:
    B_shared = group_B[0]
    outs = [a @ B_shared for a in group_A]
    return torch.cat(outs, dim=0)


def _reference_grouped_gemm_moe(
    A_packed: torch.Tensor, B: torch.Tensor, group_offsets: torch.Tensor
) -> torch.Tensor:
    offsets = group_offsets.tolist()
    outs = [
        A_packed[start:end] @ B[g]
        for g, (start, end) in enumerate(itertools.pairwise(offsets))
    ]
    return torch.cat(outs, dim=0)


def grouped_gemm_jagged_example(
    group_A: list[torch.Tensor], group_B: list[torch.Tensor]
) -> torch.Tensor:
    """
    Wrapper to run grouped_gemm_jagged with unpacked TritonBench inputs.
    """
    A_packed, B_shared, group_offsets = _pack_group_inputs(group_A, group_B)
    return grouped_gemm_jagged(A_packed, B_shared, group_offsets)


def grouped_gemm_jagged_persistent_example(
    group_A: list[torch.Tensor], group_B: list[torch.Tensor]
) -> torch.Tensor:
    """
    Wrapper to run grouped_gemm_jagged_persistent with unpacked TritonBench inputs.
    """
    A_packed, B_shared, group_offsets = _pack_group_inputs(group_A, group_B)
    return grouped_gemm_jagged_persistent(A_packed, B_shared, group_offsets)


def grouped_gemm_jagged_persistent_round_robin_example(
    group_A: list[torch.Tensor], group_B: list[torch.Tensor]
) -> torch.Tensor:
    """
    Wrapper to run grouped_gemm_jagged_persistent_round_robin with unpacked
    TritonBench inputs.
    """
    A_packed, B_shared, group_offsets = _pack_group_inputs(group_A, group_B)
    return grouped_gemm_jagged_persistent_round_robin(A_packed, B_shared, group_offsets)


# %%
# Test Harness and Validation
# ---------------------------


# %%
def main() -> None:
    torch.manual_seed(0)  # Ensure reproducible test results
    device = DEVICE
    dtype = torch.bfloat16
    G = 4  # Number of groups to test
    K, N = 256, 128  # Shared dimensions: K (reduction), N (output columns)
    # Create test data with varying group sizes (M_i = 64, 128, 192, 256)
    group_A = [
        torch.randn(64 * (i + 1), K, device=device, dtype=dtype).contiguous()
        for i in range(G)
    ]
    # Shared weight matrix B replicated for each group (as per TritonBench convention)
    group_B = [torch.randn(K, N, device=device, dtype=dtype).contiguous()] * G

    print("Testing grouped GEMM kernels...")
    run_example(
        grouped_gemm_jagged_example,
        _reference_grouped_gemm,
        (group_A, group_B),
        rtol=1e-2,
        atol=1e-2,
    )
    print("✓ Non-persistent kernel passed")

    run_example(
        grouped_gemm_shared_weight_example,
        _reference_grouped_gemm,
        (group_A, group_B),
        rtol=1e-2,
        atol=1e-2,
    )
    print("✓ Shared-weight kernel passed")

    run_example(
        grouped_gemm_jagged_persistent_example,
        _reference_grouped_gemm,
        (group_A, group_B),
        rtol=1e-2,
        atol=1e-2,
    )
    print("✓ Persistent kernel passed")

    # The round-robin form is tuned for the Triton backend, where the
    # TritonBench wrappers run it.
    if grouped_gemm_jagged_persistent_round_robin.settings.backend == "triton":
        run_example(
            grouped_gemm_jagged_persistent_round_robin_example,
            _reference_grouped_gemm,
            (group_A, group_B),
            rtol=1e-2,
            atol=1e-2,
        )
        print("✓ Round-robin persistent kernel passed")

    A_packed, _, group_offsets = _pack_group_inputs(group_A, group_B)
    B = torch.randn(G, K, N, device=device, dtype=dtype)
    run_example(
        grouped_gemm_jagged_moe,
        _reference_grouped_gemm_moe,
        (A_packed, B, group_offsets),
        rtol=1e-2,
        atol=1e-2,
    )
    print("✓ Per-group-weights kernel passed")

    print("\nAll tests passed!")


if __name__ == "__main__":
    main()
