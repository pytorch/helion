"""What helion.inductor tells a backend about a matmul it lowers, and the plan
the backend answers with (``Backend.inductor_matmul_plan``)."""

from __future__ import annotations

import dataclasses

import torch


@dataclasses.dataclass(frozen=True)
class MatmulFacts:
    """A matmul helion.inductor lowers, ``a @ b`` (rank 2) or ``torch.bmm(a, b)``
    (rank 3), or a kernel's dot of that form. Sizes, strides and storage offsets
    are in elements; a field is None where helion.inductor does not know it:
    an operand's layout before ``use_native_matmul()`` fixes it, a dot's
    strides."""

    dtype: torch.dtype
    out_dtype: torch.dtype
    # fp32 under torch.backends.cuda.matmul.fp32_precision == "tf32"
    tf32: bool
    # the device's compute capability major (None off GPUs) and SM count
    major: int | None
    sm_count: int
    rank: int = 2
    batch: int | None = None
    m: int | None = None
    n: int | None = None
    k: int | None = None
    a_strides: tuple[int, ...] | None = None
    b_strides: tuple[int, ...] | None = None
    a_offset: int | None = None
    b_offset: int | None = None
    # A pad_mm cost query supplies torch's permission to split K.
    padding_split_k: bool | None = None
    capability: tuple[int, int] | None = None
    # The other operand is written directly to aligned intermediate rows.
    aligned_peer: bool = False
    # Number of dot updates in each K loop of a proposed fusion.
    products_per_loop: tuple[int, ...] = ()
    # A read with no matrix stride proof needs per-thread indexing.
    indexed_operand: bool = False
    # The epilogue loads an additional input.
    epilogue_load: bool = False
    # Side of the common load, or None for disjoint products.
    shared_rhs: bool | None = None
    # Row pitches (bytes) of stores combining products in the
    # common-input orientation. Empty for independent outputs.
    combined_rows: tuple[int, ...] = ()
    # No pointwise nodes in the proposed group. A backend may change
    # the orientation of a group of bare products.
    plain_products: bool = True
    # Each independent store has M and N strides in elements and an
    # element size in bytes. Neither stride must be one. Zero strides
    # mean we could not prove a two-axis matrix address.
    output_strides: tuple[tuple[tuple[int, int, int], ...], ...] = ()
    # Element strides of each unshared operand, (M, K) or (K, N).
    member_strides: tuple[tuple[int, int], ...] = ()
    # Load dtypes of the unshared matrices, before any casts in the K loop.
    member_dtypes: tuple[torch.dtype, ...] = ()


@dataclasses.dataclass(frozen=True)
class MatmulTile:
    """Representative geometry for costing a dot. Does not constrain tuning."""

    m: int
    n: int
    k: int
    batch: int
    sm_count: int
    bm: int
    bn: int
    bk: int
    ctas: int
    itemsize: int
    rates: MatmulRates | None = None
    # Output tile of one product in the proposed group. This can
    # be a shared-input MMA or one of several serial K loops.
    # None means scalar updates.
    loop_tile: tuple[int, int] | None = None
    # Tiles that a single loop of all products can use on register MMA, from
    # the smallest one up. Their sums fit in registers.
    register_tiles: tuple[tuple[int, int], ...] = ()
    # Only TMA fills this tile, e.g. 8 columns for x @ w with 4. Where threads
    # have to copy w, the dot accumulates scalars.
    tma_columns: bool = False
    # Threads store the outputs, whose rows are not 16 bytes apart. TMA stores
    # the others from a tcgen05 pipeline.
    threads_store: bool = False
    # Smallest square tile for disjoint loops, or the register-budget
    # square for a TF32 DAG that can also run on warp MMA.
    warp_side: int = 1
    # Elements fetched per useful A or B element, including strided gaps.
    input_spans: tuple[int, int] = (1, 1)
    # Candidate flat split-K counts for a standalone product whose
    # unsplit grid leaves idle SMs. Each uses an FP32 workspace.
    k_splits: tuple[int, ...] = ()

    @property
    def register_loop(self) -> bool:
        """Do the products of loop_tile run on register MMA?"""
        return self.loop_tile is not None and self.loop_tile in self.register_tiles[:1]


@dataclasses.dataclass(frozen=True)
class MatmulPlan:
    """A backend's plan for a matmul; the defaults lower it as written."""

    # Answered without layouts: whether helion.inductor reads the operands'
    # layouts and asks again for `transpose` of a @ b, or the sizes and layouts
    # for the other fields (a bmm's `transpose` included).
    may_transpose: bool = False
    may_rewrite: bool = False
    # Lower as the transposed product: (b.T @ a.T).T, (b.mT @ a.mT).mT for bmm.
    transpose: bool = False
    # Copy b to a K-major (column-major) buffer.
    copy_b_k_major: bool = False
    # Row strides of aligned copies of a and b; None reads an operand as it is.
    stage: tuple[int | None, int | None] = (None, None)
    # Alignment in elements of an intermediate row that a dot can read directly.
    row_alignment: int = 1
    # All supplied strides admit direct tile loads without alignment copies.
    direct_loads: bool = False
    # Even after materializing the transform, the plain dot must load
    # its other input with per-thread copies.
    scalar_peer: bool = False
    # When B must be copied anyway, prefer a row-major destination.
    # This never requests an additional copy.
    prefer_n_major_b: bool = False
    # A kernel's dot keeps its K loop however short K is, or reads K whole.
    keep_k_loop: bool = False
    whole_k: bool = False
    # Can products sharing an input keep the single-dot lowering
    # in one K loop? SIMT can answer even without an MMA tile.
    shared_k_loop: bool = True
    # Scalar issue slots per output and K step for the proposed loops.
    # Zero if the backend did not estimate scalar work.
    scalar_issues: int = 0
    # Can pointwise consumers use tile coordinates as values without
    # losing the planned dot implementation?
    epilogue_coordinates: bool = True
    tile: MatmulTile | None = None
    # Equivalent multiply-adds on a short grid, including idle SMs.
    # Only reported for padding queries with direct operand loads.
    padding_macs: int | None = None


@dataclasses.dataclass(frozen=True)
class MatmulRates:
    scalar: float  # FP32 instructions/s
    bandwidth: float  # bytes/s
    mma: float  # multiply-adds/s
    launch: float = 1.05e-6  # seconds per launch, measured with one-warp kernels
    # A K loop of several products on register MMA (register_loop_seconds) or
    # on tcgen05 (tcgen05_loop_seconds), fitted on GB300 to 22 loops and 33
    # kernels with K from 64 to 4096. Both start later than a one-warp kernel.
    # In SM cycles per 16 columns of K: the loads of a register loop, each
    # 16 x 8 MMA of one of its warps, and one product of a tcgen05 pipeline.
    mma_start: float = 0.8e-6
    load_cycles: int = 40
    mma_cycles: int = 16
    pipeline_cycles: int = 50
    # Bytes/s of the outputs. Two products of 13701 x 1000 elements and K = 32
    # take 28.5 us in one register loop, whose threads store pairs, and 12.6 us
    # in two kernels with TMA stores.
    thread_stores: float = 2.8e12
    tma_stores: float = 5e12

    def cycles(self, count: float, sm_count: int) -> float:
        """Seconds of ``count`` cycles of an SM with 128 scalar lanes."""
        return count * 128 * sm_count / self.scalar

    def split_seconds(self, intermediate_bytes: int) -> float:
        """Launching another kernel and writing and rereading the live result."""
        return self.launch + 2 * intermediate_bytes / self.bandwidth


def matmul_rates(dtype: torch.dtype, device: torch.device) -> MatmulRates | None:
    try:
        from torch._inductor.analysis.device_info import datasheet_tops
        from torch._inductor.utils import _get_device_info_key
        from torch._inductor.utils import get_device_dram_gbps
        from torch._inductor.utils import get_device_tflops
    except ImportError:
        # Older supported torch versions can lack these device queries.
        return None

    if device.type == "cuda" and not torch.cuda.is_available():
        # Inductor would cache an empty list of devices, and the next compile
        # of a fake cuda:0 tensor in this process would index it.
        return None
    name = _get_device_info_key(device)
    if name is None:
        return None

    def fp32_rate(tf32: bool) -> float | None:
        rate = datasheet_tops(torch.float32, is_tf32=tf32, device_name=name)
        if rate is None and device.type == "cuda":
            from triton.testing import get_max_simd_tflops
            from triton.testing import get_max_tensorcore_tflops

            # Triton reads the current device's capability and takes the
            # SM clock in kHz, as reported by CUDA.
            peak = get_max_tensorcore_tflops if tf32 else get_max_simd_tflops
            with torch.cuda.device(device):
                clock = torch.cuda.get_device_properties(device).clock_rate
                rate = peak(torch.float32, clock)
        return rate

    # An FP32 instruction after a TF32 dot still uses the scalar pipes.
    scalar = fp32_rate(False)
    if not scalar:
        return None
    bandwidth = get_device_dram_gbps(device)
    if device.type == "cuda" and dtype == torch.float32:
        # PyTorch 2.16 caches get_device_tflops(float32) under the first
        # setting it sees. After an IEEE dot, x @ a.T and x @ b.T of three
        # 1024x1024 TF32 matrices would be priced as scalar code and share
        # a loop. At the TF32 rate each of them gets its own kernel.
        #     acc = torch.addmm(acc, tmp0, tmp1)
        #     acc1 = torch.addmm(acc1, tmp0, tmp2)
        mma = fp32_rate(torch.backends.cuda.matmul.fp32_precision == "tf32")
    else:
        mma = get_device_tflops(dtype, device)
    if not bandwidth or not mma:
        return None
    # FLOPs count an FMA twice. Rotating BF16 and FP32 copies on GB300
    # sustained 7.1 TB/s of the nominal 8 TB/s (140 fs per byte).
    return MatmulRates(scalar * 1e12 / 2, bandwidth * 1e9 * (7.1 / 8), mma * 1e12 / 2)
