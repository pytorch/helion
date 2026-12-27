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
    # Width of a column group with private reductions, e.g.
    # y[i, j] = x[i, j] - mean[i, group(j)].
    group_width: int | None = None
    epilogue_ops: frozenset[str] = frozenset()
    epilogue_dtypes: frozenset[torch.dtype] = frozenset()
    reductions: tuple[str, ...] = ()
    reduction_dtypes: tuple[torch.dtype, ...] = ()
    # Number of adjacent columns that share a logical index in the reader.
    column_lanes: int = 1
    # Instructions of the readers per element of the product, as the
    # multiply-adds an MMA does in that time.
    epilogue_macs: float = 0
    # Item sizes of the t[row, column] matrices the readers load.
    column_aux_sizes: tuple[int, ...] = ()
    # Shared memory one block can request, for that query.
    shared_memory: int = 0


@dataclasses.dataclass(frozen=True)
class ReducedGrid:
    """The grid of a dot whose epilogue reduces each tile."""

    # Output slots in all of its waves, including padding and idle SMs.
    elements: int
    # Device time that the dot alone saves with a grid of its own, in
    # equivalent multiply-adds.
    lost_macs: float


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
    ctas: int
    itemsize: int
    full_width: int
    # Can the kernel of the dot also rank its rows? It holds them whole:
    #     acc = torch.addmm(acc, in0[tile_y, tile_r], in1[tile_r, :])
    #     tmp2, tmp3 = torch.topk(acc, 4, -1)
    ranks_rows: bool
    partial_rows: int
    partials: bool = False
    rates: MatmulRates | None = None
    # Requested bytes per tile row for partial results and their fold reads.
    partial_bytes: int = 0
    # Grids of a kernel that reduces each of its tiles, or whole rows.
    partials_grid: ReducedGrid | None = None
    full_width_grid: ReducedGrid | None = None
    # Strips in which a CTA stores a tile of whole rows: thirteen of 16 columns
    # for the 208 that hold a row of 200. Zero on a CTA pair.
    full_width_strips: int = 0

    @property
    def programs(self) -> int:
        return self.batch * (-(-self.m // self.bm)) * (-(-self.n // self.bn))

    @property
    def waves(self) -> int:
        return -(-self.programs * self.ctas // self.sm_count)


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
    # All supplied strides admit direct tile loads without alignment copies.
    direct_loads: bool = False
    # Whether pad_mm's zero pad of a's M (b's N) may move to the output.
    pad_output: tuple[bool, bool] = (False, False)
    # A kernel's dot keeps its K loop however short K is, or reads K whole.
    keep_k_loop: bool = False
    whole_k: bool = False
    tile: MatmulTile | None = None
    # Equivalent multiply-adds that tiles of whole column groups add to the
    # plain product. Reported for queries with a group_width.
    column_group_macs: float = 0


@dataclasses.dataclass(frozen=True)
class MatmulRates:
    scalar: float  # FP32 instructions/s
    bandwidth: float  # bytes/s
    mma: float  # multiply-adds/s
    launch: float = 1.05e-6  # seconds per launch, measured with one-warp kernels
    # The same for kernels that load a matrix and rank its rows of eight.
    reader: float = 2.2e-6
    # Staging one strip of a tile for its TMA store, where all threads of the
    # CTA wait for each other before and after it, and each column in it.
    strip: float = 0.16e-6
    strip_column: float = 0.004e-6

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
        # Autotuning can also run on older versions of torch.
        return None

    # get_device_tflops(float32) can price a TF32 tensor-core dot.
    # An FP32 instruction after the dot still uses the scalar pipes.
    name = _get_device_info_key(device)
    if name is None:
        return None
    scalar = datasheet_tops(torch.float32, is_tf32=False, device_name=name)
    if scalar is None and device.type == "cuda":
        if torch.backends.cuda.matmul.fp32_precision != "tf32":
            scalar = get_device_tflops(torch.float32, device)
        elif torch.cuda.is_available():
            from triton.testing import get_max_simd_tflops

            # Triton's SIMD fallback reads the current device's capability
            # and takes the SM clock in kHz, as reported by CUDA.
            with torch.cuda.device(device):
                clock = torch.cuda.get_device_properties(device).clock_rate
                scalar = get_max_simd_tflops(torch.float32, clock)
    if not scalar:
        return None
    bandwidth = get_device_dram_gbps(device)
    mma = get_device_tflops(dtype, device)
    if not bandwidth or not mma:
        return None
    # FLOPs count an FMA twice. Rotating BF16 and FP32 copies on GB300
    # sustained 7.1 TB/s of the nominal 8 TB/s (140 fs per byte).
    return MatmulRates(scalar * 1e12 / 2, bandwidth * 1e9 * (7.1 / 8), mma * 1e12 / 2)
