"""What helion.inductor tells a backend about a matmul it lowers, and the plan
the backend answers with (``Backend.inductor_matmul_plan``)."""

from __future__ import annotations

import dataclasses

import torch

# The longest K that Inductor reads as one block, tmp0 = in0[tile_y, :], where the
# backend asks for no loop (should_use_persistent_reduction(), no multi_kernel).
WHOLE_K_MAX = 64


@dataclasses.dataclass(frozen=True)
class OperandTransform:
    """What the K loop of a dot reads to compute an operand, e.g. x + pos."""

    # The dtypes and the (row, K) strides of the loads. None stands for an
    # address that is not linear, e.g. x[index[y], r].
    loads: tuple[tuple[torch.dtype, tuple[int, int] | None], ...]
    # Does it compute a mask from positions, as a pad, or from two matrices?
    masks: bool = False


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
    # Row stride and storage offset of a row-major residual, in elements.
    # Pass n for a packed matrix. None means no residual was given,
    # in which case the tile reports capabilities for a packed one.
    aux_stride: int | None = None
    aux_offset: int = 0
    # Lowering already transposed a dot with a lone residual. Its
    # epilogue sees the same column-major layout for both matrices.
    column_major_aux: bool = False
    # Is the transform considered for the dot in A's loads rather than B's?
    prologue_left: bool = False
    # Do the matrices that it reads store K together, as x of [M, K] does and
    # a w of [K, N] does not?
    prologue_by_k: bool = True
    # The dtypes of the matrices it reads: (dtype,) for relu(x), two for
    # x + y, and (fp32,) for x.bfloat16() of an fp32 x.
    prologue_inputs: tuple[torch.dtype, ...] = ()
    # The same for a transform of the other operand in the same K loop. None if
    # the dot loads that operand as it is.
    peer_inputs: tuple[torch.dtype, ...] | None = None
    # The operands that a loop of several products computes, e.g. relu(x).
    transforms: tuple[OperandTransform, ...] = ()
    # The dtypes in which it stores the products and what it computes from them.
    output_dtypes: frozenset[torch.dtype] = frozenset()
    # Number of dot updates in each K loop of a proposed fusion.
    products_per_loop: tuple[int, ...] = ()
    # The projected transform indexes its input per thread.
    indexed_operand: bool = False
    # The epilogue loads an additional input.
    epilogue_load: bool = False
    # The epilogue computes, e.g. out[y, x] = relu(acc), with or without a load.
    epilogue: bool = False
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
class EpilogueShares:
    """Parts of the nominal rates in a kernel that stores several results."""

    # Multiply-adds on the representative tile, on tiles small enough to fill
    # the GPU, and on clipped tiles whose epilogue also reads a matrix.
    paired: float
    small: float
    clipped: float
    # Instructions of the epilogue, and the same between loads of a matrix.
    compute: float
    loaded: float


@dataclasses.dataclass(frozen=True)
class IdleLoop:
    """The part of the output that one SM computes, as rows and columns, for a
    dot whose tiles leave SMs idle."""

    # With several results, one CTA per tile runs the whole K loop.
    several: tuple[int, int]
    # Alone, two CTAs can halve the rows of a tile. Each copies half of its
    # columns of B.
    pair: tuple[int, int] | None = None
    # Alone, so many CTAs can each run a slice of K for the same tile.
    slices: int = 1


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
    # One transformed A tile can serve more columns than a plain dot.
    # Count all CTAs sharing it as a unit. B serves bm rows per tile.
    a_rows: int
    a_columns: int
    a_ctas: int
    # Dense auxiliary reads, including masked edge tiles.
    aux_load: bool = False
    rates: MatmulRates | None = None
    # Can the epilogue itself stage the load on the representative grid?
    aux_epilogue: bool = False
    # Output tile of one product in the proposed group. This can
    # be a shared-input MMA or one of several serial K loops.
    # None means scalar updates.
    loop_tile: tuple[int, int] | None = None
    # Tiles that a single loop of all products can use on register MMA, from
    # the smallest one up. Their sums fit in registers.
    register_tiles: tuple[tuple[int, int], ...] = ()
    # Can such a loop also compute the transforms and store the output_dtypes?
    register_covers: bool = True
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
    idle_loop: IdleLoop | None = None
    epilogue_shares: EpilogueShares | None = None

    # May a transform stay inline, including on the ordinary lowering path?
    operand_prologue: bool = True
    scalar_prologue: bool = False
    # A collective stages both operands per output tile, without CTA sharing.
    collective_prologue: tuple[int, int] | None = None
    # The tcgen05 tile that a transform leaves to the dot, where it cannot use
    # bm x bn, e.g. 64 x 8 for N = 136.
    narrow_prologue: tuple[int, int] | None = None

    def operand_elements(self, *, left: bool, shared: bool = True) -> float:
        """Transform work on scalar outputs or on full waves of tiles."""
        if self.scalar_prologue:
            return self.batch * self.m * self.n * self.k
        tile = self
        if self.collective_prologue is not None:
            bm, bn = self.collective_prologue
            tile = dataclasses.replace(self, bm=bm, bn=bn, ctas=1)
        elif left:
            tile = dataclasses.replace(
                self,
                bm=self.a_rows,
                bn=self.a_columns if shared else self.bn,
                ctas=self.a_ctas if shared else self.ctas,
            )
        width = tile.bm if left else tile.bn
        return tile.waves * width * self.k * self.sm_count / tile.ctas

    @property
    def mma_steps(self) -> int:
        """MMAs along K. One takes 16 columns of a 16-bit dtype and 8 of TF32."""
        return -(-self.k * self.itemsize // 32)

    @property
    def register_loop(self) -> bool:
        """Do the products of loop_tile run on register MMA?"""
        return self.loop_tile is not None and self.loop_tile in self.register_tiles[:1]

    @property
    def programs(self) -> int:
        return self.batch * (-(-self.m // self.bm)) * (-(-self.n // self.bn))

    @property
    def waves(self) -> int:
        return -(-self.programs * self.ctas // self.sm_count)

    def epilogue_seconds(
        self, rates: MatmulRates, *, transfer: float, work: float, matrix: bool
    ) -> float:
        """Time that storing several results adds to the dot.

        ``transfer`` and ``work`` are the seconds each output element takes to
        move and to compute on the whole GPU. SMs without a tile of the dot
        cannot help. Over several waves of tiles the instructions overlap the
        multiply-adds of the next tile, while loads and stores compete with
        its operands. The search can also fill the GPU with smaller tiles.
        Clipped tiles lose both choices when the epilogue reads a ``matrix``.
        """
        shares = self.epilogue_shares
        assert shares is not None
        outputs = self.batch * self.m * self.n
        tile = self.bm * self.bn * self.sm_count / self.ctas
        waves = max(1.0, self.programs * self.ctas / self.sm_count)
        dot = tile * self.k / (shares.paired * rates.mma)
        small = outputs * self.k / (shares.small * rates.mma)
        alone = min(waves * dot, small)
        work /= shares.loaded if matrix else shares.compute
        spread = outputs * (transfer + work)
        # The shares were fitted to outputs of many tiles. Few tiles leave SMs
        # idle, which only the dot with one result can use.
        idle = spread + self.idle_loop_seconds(rates)
        if matrix and not self.aux_epilogue:
            clipped = outputs * self.k / (shares.clipped * rates.mma)
            return max(clipped + spread - alone, idle)
        paired = waves * (max(dot, tile * work) + tile * transfer) + min(
            dot, tile * work
        )
        added = min(paired, small + spread) - alone
        return added if self.idle_loop is None else max(added, idle)

    def idle_loop_seconds(self, rates: MatmulRates) -> float:
        """Time that the K loop of a dot saves on idle SMs, with one result.

        For h = addmm(b, x, w) with 128 x 128 outputs and K = 4096, storing h
        and silu(h) takes 6.3 us in one kernel. Alone, h splits K over 64 SMs.
        With a second kernel for silu(h) that takes 4.1 us. For 640 x 640
        outputs and K = 16384, two CTAs share each tile of h, and the two
        kernels take 19.5 us instead of 25.4.
        """
        idle = self.idle_loop
        if idle is None:
            return 0.0
        # The GPU reads both operands once.
        reads = self.k * (self.m + self.n) * self.itemsize / rates.bandwidth

        def seconds(
            rows: int, columns: int, *, ctas: int = 1, slices: int = 1
        ) -> float:
            copies = (rows + columns / ctas) * self.itemsize / rates.sm_copies
            macs = rows * columns * self.sm_count / rates.mma
            return max(self.k * max(copies, macs) / slices, reads)

        several = alone = seconds(*idle.several)
        if idle.pair is not None:
            alone = min(alone, seconds(*idle.pair, ctas=2))
        if idle.slices > 1:
            split = seconds(*idle.several, slices=idle.slices) + rates.exchange
            alone = min(alone, split)
        return several - alone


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
    # Equivalent multiply-adds saved by `transpose`. None if the backend
    # transposes for another reason than the time of its plain tiles.
    transpose_macs: float | None = None
    # Copy b to a K-major (column-major) buffer.
    copy_b_k_major: bool = False
    # Row strides of aligned copies of a and b; None reads an operand as it is.
    stage: tuple[int | None, int | None] = (None, None)
    # Alignment in elements of an intermediate row that a dot can read directly.
    row_alignment: int = 1
    # All supplied strides admit direct tile loads without alignment copies.
    direct_loads: bool = False
    # The same, or the kernel itself copies a large operand to aligned rows.
    tile_loads: bool = False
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
    # How a dot without a tile runs once an operand is transformed, where the
    # plain dot is faster: "staged" for a warp MMA that waits for its own loads,
    # "scalar" for an operand held in registers, "loads" and "waits" for the
    # loops of an exact fp32 dot and of a batch of them.
    transformed_dot: str | None = None
    sm_count: int = 0
    # M and N outputs sharing a transform, including when the
    # prologue loses the dense tile. Scalar dots share nothing.
    operand_block: tuple[int, int] = (1, 1)
    tile: MatmulTile | None = None
    # Equivalent multiply-adds on a short grid, including idle SMs.
    # Only reported for padding queries with direct operand loads.
    padding_macs: int | None = None
    # Equivalent multiply-adds saved by moving the residual out of the
    # dot. None outside the pair model, including backend-specific swaps.
    plain_store_macs: float | None = None
    # The part of it that a better grid for the plain dot saves.
    plain_grid_macs: float | None = None


@dataclasses.dataclass(frozen=True)
class MatmulRates:
    scalar: float  # FP32 instructions/s
    bandwidth: float  # bytes/s
    mma: float  # multiply-adds/s
    launch: float = 1.05e-6  # seconds per launch, measured with one-warp kernels
    # The longer start of a tcgen05 kernel than of a warp MMA, in seconds.
    pipeline: float = 1.4e-6
    # Bytes/s that one SM copies into shared memory in a tcgen05 K loop, on one
    # CTA and on a pair (82 to 85 bytes per cycle in four loops on GB300).
    sm_copies: float = 171e9
    # Adding up the partial products of a split K loop, with their workspace.
    exchange: float = 1.6e-6
    # A transform in the K loop of a tcgen05 dot that reads more than it writes,
    # e.g. an fp32 x in x.bfloat16() @ w.T, fitted on GB300 to 75 products of
    # 16 to 65536 rows: a later start, the share of the bandwidth that one SM can
    # take, in multiples of its even part, and the bandwidth of the L2 cache, in
    # multiples of that of the memory.
    wide_start: float = 0.25e-6
    sm_share: float = 6.0
    cached: float = 2.5
    # A dot whose transformed operand rules out its fast path, measured on
    # GB300 with K from 26 to 6696. In SM cycles per element of K:
    #   staged    a warp MMA, where each warp stages both operands and waits
    #   paired    the same with x[y, r] and s[y, r] of a TF32 x * s side by side
    #   scalar    one thread per output, which reads and adds one by one
    #   convert   each conversion in such a loop
    #   indirect  a load at a loaded index in it, e.g. w[idx[r], x]
    # In issue slots per multiply-add:
    #   register  K read whole, relu(x[y, :]) held in registers
    #   load      an exact fp32 dot without its tiles in shared memory
    #   hidden    math that costs nothing beside two global loads
    staged_cycles: int = 31
    paired_cycles: int = 14
    scalar_cycles: int = 200
    convert_cycles: int = 10
    indirect_cycles: int = 150
    register_slots: int = 80
    load_slots: int = 20
    hidden_slots: int = 15
    # A K loop of several products on register MMA (register_loop_seconds) or
    # on tcgen05 (tcgen05_loop_seconds), fitted on GB300 to 22 loops and 33
    # kernels with K from 64 to 4096. Both start later than a one-warp kernel.
    # In SM cycles per 16 columns of K: the loads of a register loop, each
    # 16 x 8 MMA of one of its warps, and one product of a tcgen05 pipeline.
    mma_start: float = 0.8e-6
    load_cycles: int = 40
    mma_cycles: int = 16
    pipeline_cycles: int = 50
    # Per element of K, one of the matrices that a scalar thread waits for. With
    # their launch, loops of two products with a common input take 1.4, 2.6, 8.2
    # and 33.6 us for K = 24, 64, 256 and 1000.
    thread_cycles: int = 19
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
