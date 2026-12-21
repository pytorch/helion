# pyrefly: ignore-errors
"""Blackwell SM100 persistent CLC tcgen05 ragged-K grouped GEMM runtime.

Computes ``out[g] = A_g @ B_g`` for each group ``g in [0, E)``, where:

- ``B_g = mat_b[eff_start_g:eff_end_g, :]`` is loaded through a single static
  wrapped 4-D TMA descriptor that hardware-clips and zero-fills past
  ``min(eff_end_g, b_rows)``.
- In unfused mode (``a_mode="tma"``), ``A_g = mat_a[eff_start_g:eff_end_g, :].T``
  uses the same static wrapped 4-D TMA descriptor clamped to ``a_rows`` while
  the K loop spans ``[0, max(a_rows, b_rows))``, so unequal operand row counts
  zero-fill the shorter operand and preserve NaN/Inf propagation from the
  longer operand identically to the ordinary and legacy lowerings.
- In K-gathered modes (``a_mode="cpasync"`` and ``a_mode="tma_gather4"``),
  the K loop spans ``[0, max(idx_len, b_rows))`` while ``idx`` reads clamp to
  ``idx_len`` (filling past ``idx_len`` with ``-1``) and every gathered token
  index is range-checked at its original integer width (int32 or int64)
  against ``[0, a_rows)`` before narrowing, replacing any out-of-range token
  with ``-1`` so both ``cp.async`` and ``tile::gather4`` zero-fill out-of-range
  rows.
- Empty groups (``eff_start_g >= eff_end_g``) zero-fill their output tiles
  without reading stale TMEM, and partial M/N edge tiles clip cleanly on
  hardware.
"""

from typing import Any
from typing import Callable

import cuda.bindings.driver as cuda
import cutlass
from cutlass import Boolean
from cutlass import Int32
from cutlass import Int64
from cutlass import const_expr
from cutlass._mlir import ir
from cutlass._mlir.dialects import llvm
import cutlass.cute as cute
from cutlass.cute.nvgpu import cpasync
from cutlass.cute.nvgpu import tcgen05
from cutlass.cute.typing import Pointer
from cutlass.cutlass_dsl import dsl_user_op
import cutlass.memory as memory
import cutlass.pipeline as pipeline
from cutlass.pipeline import Agent
from cutlass.pipeline import CooperativeGroup
from cutlass.pipeline import PipelineAsync
from cutlass.pipeline import PipelineClcFetchAsync
from cutlass.pipeline import PipelineTmaStore
from cutlass.pipeline import PipelineTmaUmma
from cutlass.pipeline import PipelineUmmaAsync
from cutlass.pipeline import PipelineUserType
from cutlass.pipeline import make_pipeline_state
from cutlass.pipeline import pipeline_init_arrive
from cutlass.pipeline import pipeline_init_wait
from cutlass.tensor_utils import LayoutEnum
import cutlass.utils as utils
import cutlass.utils.blackwell_helpers as sm100_utils
from cutlass.utils.gemm.sm100 import epilogue_smem_copy_and_partition
from cutlass.utils.gemm.sm100 import epilogue_tmem_copy_and_partition
from cutlass.utils.gemm.sm100 import transform_partitioned_tensor_layout

from ._tcgen05_ptx_helpers import cp_async_16
from ._tcgen05_ptx_helpers import cp_async_16_zfill
from ._tcgen05_ptx_helpers import gather4_desc_addr
from ._tcgen05_ptx_helpers import gather4_load

BIG_INT = 1 << 30
BIG_INT_INV = 1 << 34

_DTYPE_MAP: dict[str, type[cutlass.Numeric]] = {
    "bfloat16": cutlass.BFloat16,
    "float16": cutlass.Float16,
}


@cute.jit
def _create_ragged_k_tensor(T: cute.Tensor) -> cute.Tensor:
    """Wrap a 2-D MN-major ``(MN, S)`` tensor with 2 extra 64-bit wraparound
    dimensions along mode 1 so one static TMA descriptor zero-fills past
    ``offset + length`` for every group."""
    stride_r = Int64(T.stride[1])
    wrap_stride = Int64(BIG_INT_INV) - stride_r
    new_shape = (T.shape[0], Int32(BIG_INT), Int32(BIG_INT + 1), Int32(T.shape[1] + 1))
    new_stride = (T.stride[0], stride_r, wrap_stride, stride_r)
    return cute.make_tensor(
        T.iterator,
        cute.make_layout(new_shape, stride=new_stride),
    )


@cute.jit
def _offset_ragged_k_tensor(
    T: cute.Tensor, offset: Int32, length: Int32
) -> cute.Tensor:
    offset_val = Int32(BIG_INT) - length
    sliced = T[(None, None, Int32(BIG_INT), offset + length)]
    return cute.domain_offset((None, offset_val), sliced)


@cute.jit
def _group_k_range(
    offsets: cute.Tensor,
    g_idx: Int32,
    valid_rows: Int32,
    offsets_has_zero: cutlass.Constexpr[bool],
) -> tuple[Int32, Int32]:
    """Load group ``g_idx``'s ``[start, end)`` at ``offsets``'s width, clamp to
    ``[0, valid_rows]`` before narrowing to ``Int32``, and return ``(start, len_k)``."""
    if const_expr(offsets.element_type == cutlass.Int64):
        if const_expr(offsets_has_zero):
            raw_start = Int64(offsets[g_idx])
            raw_end = Int64(offsets[g_idx + Int32(1)])
        else:
            raw_start = (
                Int64(offsets[g_idx - Int32(1)]) if g_idx > Int32(0) else Int64(0)
            )
            raw_end = Int64(offsets[g_idx])
        limit = Int64(valid_rows)
        s0 = max(Int64(0), raw_start)
        s1 = min(limit, s0)
        e0 = max(Int64(0), raw_end)
        e1 = min(limit, e0)
        start = Int32(s1)
        end = Int32(e1)
    else:
        if const_expr(offsets_has_zero):
            raw_start = Int32(offsets[g_idx])
            raw_end = Int32(offsets[g_idx + Int32(1)])
        else:
            raw_start = (
                Int32(offsets[g_idx - Int32(1)]) if g_idx > Int32(0) else Int32(0)
            )
            raw_end = Int32(offsets[g_idx])
        s0 = max(Int32(0), raw_start)
        start = min(valid_rows, s0)
        e0 = max(Int32(0), raw_end)
        end = min(valid_rows, e0)
    len_k = end - start if end > start else Int32(0)
    return start, len_k


@cute.jit
def _load_clamped_token(idx: cute.Tensor, pos: Int32, a_rows: Int32) -> Int32:
    """Load ``idx[pos]`` and validate against ``[0, a_rows)`` at ``idx``'s
    original integer width, returning ``-1`` for any out-of-range row."""
    if const_expr(idx.element_type == cutlass.Int64):
        raw = Int64(idx[pos])
        ok = raw >= Int64(0) and raw < Int64(a_rows)
        return Int32(raw) if ok else Int32(-1)
    raw = Int32(idx[pos])
    ok = raw >= Int32(0) and raw < a_rows
    return raw if ok else Int32(-1)


@dsl_user_op
def _mbarrier_arrive_release_cluster(
    mbar_ptr: Pointer,
    peer_cta_rank: Int32,
    *,
    loc: ir.Location | None = None,
    ip: ir.InsertionPoint | None = None,
) -> None:
    """Release CTA-local shared-memory writes at cluster scope, then arrive on
    the leader CTA's mbarrier."""
    cute.arch.inline_ptx(
        "fence.release.sync_restrict::shared::cta.cluster;\n\t"
        "{\n\t.reg .b32 ra;\n\t"
        "mapa.shared::cluster.u32 ra, {$r0}, {$r1};\n\t"
        "mbarrier.arrive.relaxed.cluster.shared::cluster.b64 _, [ra];\n\t}",
        read_only_args=[Int32(mbar_ptr.toint(loc=loc, ip=ip)), Int32(peer_cta_rank)],
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _mbarrier_acquire_cluster(
    mbar_ptr: Pointer,
    phase: Int32,
    *,
    loc: ir.Location | None = None,
    ip: ir.InsertionPoint | None = None,
) -> None:
    """Upgrade a completed CTA-scope mbarrier wait to cluster-scope acquire so
    the 2-CTA leader observes the peer CTA's ``cp.async`` shared-memory writes."""
    cute.arch.inline_ptx(
        "{\n\t.reg .pred P1;\n\t"
        "mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 "
        "P1, [{$r0}], {$r1}, 10000000;\n\t}",
        read_only_args=[Int32(mbar_ptr.toint(loc=loc, ip=ip)), Int32(phase)],
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _cp_async_4_zfill(
    dst_smem: Int32,
    src_gmem: Int64,
    src_bytes: Int32,
    *,
    loc: ir.Location | None = None,
    ip: ir.InsertionPoint | None = None,
) -> None:
    """``cp.async.ca`` 4 bytes from global to shared; reads ``src_bytes``
    (0 or 4) and zero-fills the remainder."""
    llvm.inline_asm(
        None,
        [
            Int32(dst_smem).ir_value(loc=loc, ip=ip),
            Int64(src_gmem).ir_value(loc=loc, ip=ip),
            Int32(src_bytes).ir_value(loc=loc, ip=ip),
        ],
        "cp.async.ca.shared.global [$0], [$1], 4, $2;",
        "r,l,r,~{memory}",
        has_side_effects=True,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


class Sm100RaggedKGemm:
    """Persistent SM100 tcgen05 ragged-K grouped GEMM with optional K-gather A."""

    def __init__(
        self,
        *,
        dtype_name: str,
        tile_m: int,
        tile_n: int,
        a_mode: str,
        use_clc: bool,
        use_pdl: bool,
        swizzle_size: int,
        raster_along_m: bool,
        offsets_has_zero: bool,
        num_sm: int,
    ) -> None:
        self.dtype = _DTYPE_MAP[dtype_name]
        self.acc_dtype = cutlass.Float32
        self.mma_tiler = (tile_m, tile_n, 64)
        self.cluster_m = 2 if tile_m == 256 else 1
        self.cluster_shape_mn = (self.cluster_m, 1)
        self.use_2cta = self.cluster_m == 2
        self.cta_group = tcgen05.CtaGroup.TWO if self.use_2cta else tcgen05.CtaGroup.ONE
        self.a_mode = a_mode
        self.gather_a = a_mode != "tma"
        self.use_idx_prefetch = self.gather_a
        self.use_clc = use_clc
        self.use_pdl = use_pdl
        self.swizzle_size = swizzle_size
        self.raster_along_m = raster_along_m
        self.offsets_has_zero = offsets_has_zero
        self.num_sm = num_sm

        self.cta_tile_m = tile_m // self.cluster_m
        self.cta_tile_n = tile_n
        self.tile_k = 64
        self.cta_tile_shape_mnk = (self.cta_tile_m, self.cta_tile_n, self.tile_k)

        self.mma_inst_n = tile_n if tile_n <= 256 else tile_n // 2
        self.num_ab_warps = 4 if self.gather_a else 1
        self.epilog_warp_id = (0, 1, 2, 3)
        self.mma_warp_id = 4
        self.ab_load_warp_id = 5
        self.sched_warp_id = 5 + self.num_ab_warps  # 6 (tma) or 9 (gather)
        self.a_prefetch_warp_id = (
            self.sched_warp_id + 1 if self.use_idx_prefetch else -1
        )
        total_warps = 12 if self.gather_a else 8
        self.threads_per_cta = total_warps * 32
        self.num_regs_epi = 256
        self.num_regs_other = 120

        self.epilog_sync_bar_id = 1
        self.tmem_alloc_bar_id = 2
        self.num_clc_stage = 3
        self.num_acc_stage = 2 if self.cta_tile_n <= 256 else 1
        self._base_c_stage = 2
        self.num_c_stage = self._base_c_stage
        self.c_layout = LayoutEnum.ROW_MAJOR

        # Populated inside ``_setup_attributes`` during ``@cute.jit`` lowering.
        self.tiled_mma: Any = None
        self.cluster_layout_vmnk: Any = None
        self.epi_tile: Any = None
        self.ab_stage = 2
        self.a_smem_layout_staged: Any = None
        self.b_smem_layout_staged: Any = None
        self.c_smem_layout_staged: Any = None
        self.num_tmem_alloc_cols = 0
        self.a_stage_bytes = 0
        self.num_tma_load_bytes = 0

    def _setup_attributes(self) -> None:
        self.tiled_mma = sm100_utils.make_trivial_tiled_mma(
            self.dtype,
            self.dtype,
            cute.nvgpu.OperandMajorMode.MN,
            cute.nvgpu.OperandMajorMode.MN,
            self.acc_dtype,
            self.cta_group,
            (self.mma_tiler[0], self.mma_inst_n),
        )
        self.cluster_layout_vmnk = cute.tiled_divide(
            cute.make_layout((self.cluster_m, 1, 1)),
            (self.tiled_mma.thr_id.shape,),
        )
        self.epi_tile = sm100_utils.compute_epilogue_tile_shape(
            self.cta_tile_shape_mnk,
            self.use_2cta,
            self.c_layout,
            self.dtype,
        )
        smem_cap = memory.get_smem_capacity_in_bytes("sm_100")
        a_one = sm100_utils.make_smem_layout_a(
            self.tiled_mma, self.mma_tiler, self.dtype, 1
        )
        b_one = sm100_utils.make_smem_layout_b(
            self.tiled_mma, self.mma_tiler, self.dtype, 1
        )
        c_one = sm100_utils.make_smem_layout_epi(
            self.dtype, self.c_layout, self.epi_tile, 1
        )
        ab_bytes = cute.size_in_bytes(self.dtype, a_one) + cute.size_in_bytes(
            self.dtype, b_one
        )
        c_bytes = cute.size_in_bytes(self.dtype, c_one)
        base_c = self._base_c_stage
        best_ab = 2
        best_c = base_c
        for cand_ab in range(2, 9):
            idx_bytes = (
                cand_ab * (16 + 4 * self.tile_k) if self.use_idx_prefetch else 48
            )
            raw_hdr = (
                cand_ab * 16
                + self.num_acc_stage * 16
                + self.num_clc_stage * 32
                + idx_bytes
                + 64
            )
            hdr = ((raw_hdr + 1023) // 1024) * 1024
            used = hdr + cand_ab * ab_bytes + base_c * c_bytes
            if used <= smem_cap:
                best_ab = cand_ab
                best_c = min(4, base_c + (smem_cap - used) // c_bytes)
        self.ab_stage = best_ab
        self.num_c_stage = best_c

        self.a_smem_layout_staged = sm100_utils.make_smem_layout_a(
            self.tiled_mma, self.mma_tiler, self.dtype, self.ab_stage
        )
        self.b_smem_layout_staged = sm100_utils.make_smem_layout_b(
            self.tiled_mma, self.mma_tiler, self.dtype, self.ab_stage
        )
        self.c_smem_layout_staged = sm100_utils.make_smem_layout_epi(
            self.dtype, self.c_layout, self.epi_tile, self.num_c_stage
        )
        acc_shape = self.tiled_mma.partition_shape_C(self.mma_tiler[:2])
        tCtAcc_fake = self.tiled_mma.make_fragment_C(
            cute.append(acc_shape, self.num_acc_stage)
        )
        self.num_tmem_alloc_cols = memory.get_num_tmem_alloc_cols(
            tCtAcc_fake, arch="sm_100"
        )

        a_one_bytes = cute.size_in_bytes(
            self.dtype, cute.slice_(self.a_smem_layout_staged, (None, None, None, 0))
        )
        b_one_bytes = cute.size_in_bytes(
            self.dtype, cute.slice_(self.b_smem_layout_staged, (None, None, None, 0))
        )
        self.a_stage_bytes = a_one_bytes
        atom_thr = cute.size(self.tiled_mma.thr_id.shape)
        if self.a_mode == "cpasync":
            self.num_tma_load_bytes = b_one_bytes * atom_thr
        else:
            self.num_tma_load_bytes = (a_one_bytes + b_one_bytes) * atom_thr

    @cute.jit
    def launch_dense(
        self,
        mat_a: cute.Tensor,
        mat_b: cute.Tensor,
        out: cute.Tensor,
        offsets: cute.Tensor,
        stream: cuda.CUstream,
    ) -> None:
        self._launch_impl(mat_a, offsets, mat_b, out, offsets, stream)

    @cute.jit
    def launch_gathered(
        self,
        mat_a: cute.Tensor,
        idx: cute.Tensor,
        mat_b: cute.Tensor,
        out: cute.Tensor,
        offsets: cute.Tensor,
        stream: cuda.CUstream,
    ) -> None:
        self._launch_impl(mat_a, idx, mat_b, out, offsets, stream)

    @cute.jit
    def _launch_impl(
        self,
        mat_a: cute.Tensor,
        idx: cute.Tensor,
        mat_b: cute.Tensor,
        out: cute.Tensor,
        offsets: cute.Tensor,
        stream: cuda.CUstream,
    ) -> None:
        self._setup_attributes()
        experts, hidden, columns = out.shape
        a_rows = mat_a.shape[0]
        b_rows = mat_b.shape[0]
        if const_expr(self.gather_a):
            a_valid_rows = idx.shape[0]
        else:
            a_valid_rows = a_rows
        valid_k_rows = max(a_valid_rows, b_rows)

        a_mn = cute.make_tensor(
            mat_a.iterator,
            cute.make_layout(
                (hidden, a_rows), stride=(mat_a.stride[1], mat_a.stride[0])
            ),
        )
        b_nk = cute.make_tensor(
            mat_b.iterator,
            cute.make_layout(
                (columns, b_rows), stride=(mat_b.stride[1], mat_b.stride[0])
            ),
        )
        c_mnl = cute.make_tensor(
            out.iterator,
            cute.make_layout(
                (hidden, columns, experts),
                stride=(out.stride[1], out.stride[2], out.stride[0]),
            ),
        )

        a_smem_one = cute.slice_(self.a_smem_layout_staged, (None, None, None, 0))
        b_smem_one = cute.slice_(self.b_smem_layout_staged, (None, None, None, 0))
        epi_smem_one = cute.select(self.c_smem_layout_staged, mode=[0, 1])

        a_op = cpasync.CopyBulkTensorTileG2SOp(self.cta_group)
        b_op = cpasync.CopyBulkTensorTileG2SOp(self.cta_group)

        if const_expr(self.a_mode == "tma"):
            a_tma_src = _create_ragged_k_tensor(a_mn)
            tma_atom_a, tma_tensor_a = cute.nvgpu.make_tiled_tma_atom_A(
                a_op,
                a_tma_src,
                a_smem_one,
                self.mma_tiler,
                self.tiled_mma,
                self.cluster_layout_vmnk.shape,
            )
        elif const_expr(self.a_mode == "tma_gather4"):
            a_atom_base = sm100_utils.make_smem_layout_atom(
                sm100_utils.get_smem_layout_atom_ab(
                    cute.nvgpu.OperandMajorMode.MN,
                    self.dtype,
                    (self.cta_tile_m, self.tile_k),
                ),
                self.dtype,
            )
            swz = a_atom_base.inner
            outer = a_atom_base.outer
            tma_g4_smem = cute.make_composed_layout(
                swz, 0, cute.make_layout((outer.shape[0], 1), stride=outer.stride)
            )
            tma_atom_a, tma_tensor_a = cpasync.make_tiled_tma_atom(
                a_op, a_mn, tma_g4_smem, tma_g4_smem.shape
            )
        else:
            tma_atom_a, tma_tensor_a = cute.nvgpu.make_tiled_tma_atom_A(
                a_op,
                a_mn,
                a_smem_one,
                self.mma_tiler,
                self.tiled_mma,
                self.cluster_layout_vmnk.shape,
            )

        b_tma_src = _create_ragged_k_tensor(b_nk)
        tma_atom_b, tma_tensor_b = cute.nvgpu.make_tiled_tma_atom_B(
            b_op,
            b_tma_src,
            b_smem_one,
            self.mma_tiler,
            self.tiled_mma,
            self.cluster_layout_vmnk.shape,
        )
        tma_atom_c, tma_tensor_c = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileS2GOp(), c_mnl, epi_smem_one, self.epi_tile
        )

        m_clusters = cute.ceil_div(hidden, self.mma_tiler[0])
        n_tiles = cute.ceil_div(columns, self.mma_tiler[1])
        problem_ntile_mnl = (m_clusters * self.cluster_m, n_tiles, experts)
        if const_expr(self.use_clc):
            sched_params = utils.ClcDynamicPersistentTileSchedulerParams(
                problem_shape_ntile_mnl=problem_ntile_mnl,
                cluster_shape_mnk=(self.cluster_m, 1, 1),
                swizzle_size=self.swizzle_size,
                raster_along_m=self.raster_along_m,
            )
            grid = utils.ClcDynamicPersistentTileScheduler.get_grid_shape(sched_params)
        else:
            sched_params = utils.PersistentTileSchedulerParams(
                problem_shape_ntile_mnl=problem_ntile_mnl,
                cluster_shape_mnk=(self.cluster_m, 1, 1),
            )
            grid = utils.StaticPersistentTileScheduler.get_grid_shape(
                sched_params, self.num_sm // self.cluster_m
            )

        self.kernel(
            self.tiled_mma,
            tma_atom_a,
            tma_tensor_a,
            tma_atom_b,
            tma_tensor_b,
            tma_atom_c,
            tma_tensor_c,
            mat_a,
            idx,
            offsets,
            sched_params,
            self.cluster_layout_vmnk,
            self.a_smem_layout_staged,
            self.b_smem_layout_staged,
            self.c_smem_layout_staged,
            self.epi_tile,
            Int32(hidden),
            Int32(a_rows),
            Int32(a_valid_rows),
            Int32(b_rows),
            Int32(valid_k_rows),
        ).launch(
            grid=grid,
            block=[self.threads_per_cta, 1, 1],
            cluster=(self.cluster_m, 1, 1),
            stream=stream,
            min_blocks_per_mp=1,
            use_pdl=self.use_pdl,
        )

    @cute.kernel
    def kernel(
        self,
        tiled_mma: cute.TiledMma,
        tma_atom_a: cute.CopyAtom,
        tma_tensor_a: cute.Tensor,
        tma_atom_b: cute.CopyAtom,
        tma_tensor_b: cute.Tensor,
        tma_atom_c: cute.CopyAtom,
        tma_tensor_c: cute.Tensor,
        mat_a: cute.Tensor,
        idx: cute.Tensor,
        offsets: cute.Tensor,
        sched_params: utils.ClcDynamicPersistentTileSchedulerParams
        | utils.PersistentTileSchedulerParams,
        cluster_layout_vmnk: cute.Layout,
        a_smem_layout_staged: cute.ComposedLayout,
        b_smem_layout_staged: cute.ComposedLayout,
        c_smem_layout_staged: cute.ComposedLayout,
        epi_tile: cute.Tile,
        hidden: Int32,
        a_rows: Int32,
        a_valid_rows: Int32,
        b_rows: Int32,
        valid_k_rows: Int32,
    ) -> None:
        warp_idx = cute.arch.make_warp_uniform(cute.arch.warp_idx())
        tidx, _, _ = cute.arch.thread_idx()
        lane_idx = cute.arch.lane_idx()
        cta_rank_in_cluster = cute.arch.make_warp_uniform(
            cute.arch.block_idx_in_cluster()
        )
        is_leader_cta = cta_rank_in_cluster == Int32(0)
        bidx, bidy, bidz = cute.arch.block_idx()
        gdim = cute.arch.grid_dim()
        mma_tile_coord_v = cta_rank_in_cluster % cute.size(tiled_mma.thr_id.shape)
        thr_mma = tiled_mma.get_slice(mma_tile_coord_v)

        if warp_idx == Int32(self.ab_load_warp_id):
            cpasync.prefetch_descriptor(tma_atom_b)
            cpasync.prefetch_descriptor(tma_atom_c)
            if const_expr(self.a_mode != "cpasync"):
                cpasync.prefetch_descriptor(tma_atom_a)

        idx_mbar_len = self.ab_stage * 2 if self.use_idx_prefetch else 2
        idx_buf_len = self.ab_stage * self.tile_k if self.use_idx_prefetch else 4

        @cute.struct
        class SharedStorage:
            ab_mbar: cute.struct.MemRange[Int64, self.ab_stage * 2]
            acc_mbar: cute.struct.MemRange[Int64, self.num_acc_stage * 2]
            clc_mbar: cute.struct.MemRange[Int64, self.num_clc_stage * 2]
            clc_response: cute.struct.Align[
                cute.struct.MemRange[Int32, self.num_clc_stage * 4], 16
            ]
            idx_mbar: cute.struct.MemRange[Int64, idx_mbar_len]
            idx_buf: cute.struct.Align[cute.struct.MemRange[Int32, idx_buf_len], 16]
            tmem_dealloc_mbar: Int64
            tmem_holding_buf: Int32

        smem = memory.SmemAllocator()
        storage = smem.allocate(SharedStorage)

        sA = smem.allocate_tensor(
            element_type=self.dtype,
            layout=a_smem_layout_staged.outer,
            byte_alignment=1024,
            swizzle=a_smem_layout_staged.inner,
        )
        sB = smem.allocate_tensor(
            element_type=self.dtype,
            layout=b_smem_layout_staged.outer,
            byte_alignment=1024,
            swizzle=b_smem_layout_staged.inner,
        )
        sC = smem.allocate_tensor(
            element_type=self.dtype,
            layout=c_smem_layout_staged.outer,
            byte_alignment=1024,
            swizzle=c_smem_layout_staged.inner,
        )

        if const_expr(self.a_mode == "cpasync"):
            if const_expr(self.use_2cta):
                prod_cnt = (
                    Int32(1 + self.num_ab_warps * 32 + 1)
                    if is_leader_cta
                    else Int32(self.num_ab_warps * 32)
                )
            else:
                prod_cnt = 1 + self.num_ab_warps * 32
        else:
            prod_cnt = 1

        ab_pipeline = PipelineTmaUmma.create(
            barrier_storage=storage.ab_mbar.data_ptr(),
            num_stages=self.ab_stage,
            producer_group=CooperativeGroup(Agent.Thread, prod_cnt),
            consumer_group=CooperativeGroup(Agent.Thread, 1),
            tx_count=self.num_tma_load_bytes,
            cta_layout_vmnk=cluster_layout_vmnk,
            defer_sync=True,
        )
        acc_pipeline = PipelineUmmaAsync.create(
            barrier_storage=storage.acc_mbar.data_ptr(),
            num_stages=self.num_acc_stage,
            producer_group=CooperativeGroup(Agent.Thread),
            consumer_group=CooperativeGroup(Agent.Thread, 4 * self.cluster_m),
            cta_layout_vmnk=cluster_layout_vmnk,
            defer_sync=True,
        )
        idx_async_prefetch = const_expr(
            self.use_idx_prefetch and idx.element_type == Int32
        )
        if const_expr(self.use_idx_prefetch):
            idx_pipeline = PipelineAsync.create(
                barrier_storage=storage.idx_mbar.data_ptr(),
                num_stages=self.ab_stage,
                producer_group=CooperativeGroup(
                    Agent.Thread, 32 if idx_async_prefetch else 1
                ),
                consumer_group=CooperativeGroup(Agent.Thread, self.num_ab_warps),
                defer_sync=True,
            )
        if const_expr(self.use_clc):
            clc_cons_warps = (
                4 + 1 + self.num_ab_warps + 1 + (1 if self.use_idx_prefetch else 0)
            )
            clc_pipeline = PipelineClcFetchAsync.create(
                barrier_storage=storage.clc_mbar.data_ptr(),
                num_stages=self.num_clc_stage,
                producer_group=CooperativeGroup(Agent.Thread),
                consumer_group=CooperativeGroup(
                    Agent.Thread, clc_cons_warps * self.cluster_m
                ),
                tx_count=16,
                cta_layout_vmnk=cluster_layout_vmnk,
                defer_sync=True,
            )

        tmem_alloc_barrier = pipeline.NamedBarrier(
            barrier_id=self.tmem_alloc_bar_id, num_threads=160
        )
        epilog_barrier = pipeline.NamedBarrier(
            barrier_id=self.epilog_sync_bar_id, num_threads=128
        )
        tmem = memory.TmemAllocator(
            storage.tmem_holding_buf.ptr,
            barrier_for_retrieve=tmem_alloc_barrier,
            allocator_warp_id=0,
            is_two_cta=self.use_2cta,
            two_cta_tmem_dealloc_mbar_ptr=storage.tmem_dealloc_mbar.ptr,
        )

        pipeline_init_arrive(cluster_shape_mn=self.cluster_shape_mn, is_relaxed=True)
        pipeline_init_wait(cluster_shape_mn=self.cluster_shape_mn)

        if const_expr(self.use_clc):
            clc_response_base = Int32(storage.clc_response.data_ptr().toint())
            clc_response_ptr = storage.clc_response.data_ptr()

        # Reallocate registers uniformly across all 3 warp groups before any
        # warp-role branch so idle warps never stall setmaxnreg's collective.
        if const_expr(self.gather_a):
            if warp_idx < Int32(4):
                cute.arch.setmaxregister_increase(self.num_regs_epi)
            else:
                cute.arch.setmaxregister_decrease(self.num_regs_other)

        # Role: CLC Scheduler warp
        if const_expr(self.use_clc):
            if warp_idx == Int32(self.sched_warp_id):
                if const_expr(self.use_pdl):
                    cute.arch.griddepcontrol_wait()
                tile_sched = utils.ClcDynamicPersistentTileScheduler.create(
                    sched_params, (bidx, bidy, bidz), gdim, clc_response_ptr
                )
                work_tile = tile_sched.initial_work_tile_info()
                clc_prod = make_pipeline_state(
                    PipelineUserType.Producer, self.num_clc_stage
                )
                clc_cons = make_pipeline_state(
                    PipelineUserType.Consumer, self.num_clc_stage
                )
                while work_tile.is_valid_tile:
                    if is_leader_cta:
                        clc_pipeline.producer_acquire(clc_prod)
                        mbar = clc_pipeline.producer_get_barrier(clc_prod)
                        slot_p = cute.make_ptr(
                            Int32,
                            clc_response_base + clc_prod.index * Int32(16),
                            cute.AddressSpace.smem,
                            assumed_align=16,
                        )
                        with cute.arch.elect_one():
                            cute.arch.issue_clc_query(mbar, slot_p)
                        clc_prod.advance()
                    clc_pipeline.consumer_wait(clc_cons)
                    slot_c = cute.make_ptr(
                        Int32,
                        clc_response_base + clc_cons.index * Int32(16),
                        cute.AddressSpace.smem,
                        assumed_align=16,
                    )
                    work_tile = tile_sched.work_tile_info_from_clc_response(slot_c)
                    with cute.arch.elect_one():
                        clc_pipeline.consumer_release(clc_cons)
                    clc_cons.advance()
                if is_leader_cta:
                    clc_pipeline.producer_tail(clc_prod)

        # Role: A-index prefetch warp (cpasync and tma_gather4)
        if const_expr(self.use_idx_prefetch):
            if warp_idx == Int32(self.a_prefetch_warp_id):
                if const_expr(self.use_pdl):
                    cute.arch.griddepcontrol_wait()
                if const_expr(self.use_clc):
                    tile_sched = utils.ClcDynamicPersistentTileScheduler.create(
                        sched_params, (bidx, bidy, bidz), gdim, clc_response_ptr
                    )
                    clc_cons = make_pipeline_state(
                        PipelineUserType.Consumer, self.num_clc_stage
                    )
                else:
                    tile_sched = utils.StaticPersistentTileScheduler.create(
                        sched_params, (bidx, bidy, bidz), gdim
                    )
                work_tile = tile_sched.initial_work_tile_info()
                idx_prod = make_pipeline_state(PipelineUserType.Producer, self.ab_stage)
                idx_base_ptr = storage.idx_buf.data_ptr()
                idx_smem_base = Int32(idx_base_ptr.toint())
                idx_gmem_base = Int64(idx.iterator.toint())
                BK = self.tile_k
                while work_tile.is_valid_tile:
                    _, _, g_idx = work_tile.tile_idx
                    start, len_k = _group_k_range(
                        offsets, g_idx, valid_k_rows, self.offsets_has_zero
                    )
                    _, len_idx = _group_k_range(
                        offsets, g_idx, a_valid_rows, self.offsets_has_zero
                    )
                    k_tile_cnt = (
                        (len_k + Int32(BK - 1)) // Int32(BK)
                        if len_k > Int32(0)
                        else Int32(0)
                    )
                    full_idx_tiles = len_idx // Int32(BK)
                    if const_expr(idx_async_prefetch):
                        for kt in cutlass.range(full_idx_tiles, unroll=1):
                            idx_pipeline.producer_acquire(idx_prod)
                            stage_smem = idx_smem_base + idx_prod.index * Int32(BK * 4)
                            base_s = start + kt * Int32(BK)
                            for j in cutlass.range_constexpr(BK // 32):
                                off = lane_idx + Int32(j * 32)
                                _cp_async_4_zfill(
                                    stage_smem + off * Int32(4),
                                    idx_gmem_base + Int64(base_s + off) * Int64(4),
                                    Int32(4),
                                )
                            cute.arch.cp_async_mbarrier_arrive_noinc(
                                idx_pipeline.producer_get_barrier(idx_prod)
                            )
                            idx_prod.advance()
                        for kt in cutlass.range(full_idx_tiles, k_tile_cnt, unroll=1):
                            idx_pipeline.producer_acquire(idx_prod)
                            stage_smem = idx_smem_base + idx_prod.index * Int32(BK * 4)
                            base_s = start + kt * Int32(BK)
                            k_rem = len_idx - kt * Int32(BK)
                            for j in cutlass.range_constexpr(BK // 32):
                                off = lane_idx + Int32(j * 32)
                                in_k = off < k_rem
                                _cp_async_4_zfill(
                                    stage_smem + off * Int32(4),
                                    (
                                        idx_gmem_base + Int64(base_s + off) * Int64(4)
                                        if in_k
                                        else idx_gmem_base
                                    ),
                                    Int32(4) if in_k else Int32(0),
                                )
                            cute.arch.cp_async_mbarrier_arrive_noinc(
                                idx_pipeline.producer_get_barrier(idx_prod)
                            )
                            idx_prod.advance()
                    else:
                        for kt in cutlass.range(full_idx_tiles, unroll=1):
                            idx_pipeline.producer_acquire(idx_prod)
                            stage_ptr = idx_base_ptr + idx_prod.index * BK
                            stage_t = cute.make_tensor(
                                stage_ptr, cute.make_layout((BK,))
                            )
                            base_s = start + kt * Int32(BK)
                            for j in cutlass.range_constexpr(BK // 32):
                                off = lane_idx + Int32(j * 32)
                                stage_t[off] = _load_clamped_token(
                                    idx, base_s + off, a_rows
                                )
                            cute.arch.sync_warp()
                            if lane_idx == Int32(0):
                                idx_pipeline.producer_commit(idx_prod)
                            idx_prod.advance()
                        for kt in cutlass.range(full_idx_tiles, k_tile_cnt, unroll=1):
                            idx_pipeline.producer_acquire(idx_prod)
                            stage_ptr = idx_base_ptr + idx_prod.index * BK
                            stage_t = cute.make_tensor(
                                stage_ptr, cute.make_layout((BK,))
                            )
                            base_s = start + kt * Int32(BK)
                            k_rem = len_idx - kt * Int32(BK)
                            for j in cutlass.range_constexpr(BK // 32):
                                off = lane_idx + Int32(j * 32)
                                val = Int32(-1)
                                if off < k_rem:
                                    val = _load_clamped_token(idx, base_s + off, a_rows)
                                stage_t[off] = val
                            cute.arch.sync_warp()
                            if lane_idx == Int32(0):
                                idx_pipeline.producer_commit(idx_prod)
                            idx_prod.advance()
                    if const_expr(self.use_clc):
                        clc_pipeline.consumer_wait(clc_cons)
                        slot_c = cute.make_ptr(
                            Int32,
                            clc_response_base + clc_cons.index * Int32(16),
                            cute.AddressSpace.smem,
                            assumed_align=16,
                        )
                        work_tile = tile_sched.work_tile_info_from_clc_response(slot_c)
                        with cute.arch.elect_one():
                            clc_pipeline.consumer_release(clc_cons)
                        clc_cons.advance()
                    else:
                        tile_sched.advance_to_next_work()
                        work_tile = tile_sched.get_current_work()
                idx_pipeline.producer_tail(idx_prod)

        # Role: AB load warp(s)
        if warp_idx >= Int32(self.ab_load_warp_id) and warp_idx < Int32(
            self.ab_load_warp_id + self.num_ab_warps
        ):
            dma_warp_idx = warp_idx - Int32(self.ab_load_warp_id)
            dma_tidx = tidx - Int32(self.ab_load_warp_id * 32)
            cta_layout_a = cute.make_layout(
                cute.slice_(cluster_layout_vmnk, (0, 0, None, 0)).shape
            )
            cta_layout_b = cute.make_layout(
                cute.slice_(cluster_layout_vmnk, (0, None, 0, 0)).shape
            )
            coord_vmnk = cluster_layout_vmnk.get_flat_coord(cta_rank_in_cluster)

            if const_expr(self.use_clc):
                tile_sched = utils.ClcDynamicPersistentTileScheduler.create(
                    sched_params, (bidx, bidy, bidz), gdim, clc_response_ptr
                )
                clc_cons = make_pipeline_state(
                    PipelineUserType.Consumer, self.num_clc_stage
                )
            else:
                tile_sched = utils.StaticPersistentTileScheduler.create(
                    sched_params, (bidx, bidy, bidz), gdim
                )
            work_tile = tile_sched.initial_work_tile_info()
            ab_prod = make_pipeline_state(PipelineUserType.Producer, self.ab_stage)
            if const_expr(self.use_idx_prefetch):
                idx_cons = make_pipeline_state(PipelineUserType.Consumer, self.ab_stage)
                idx_base_ptr = storage.idx_buf.data_ptr()

            if const_expr(self.a_mode == "cpasync"):
                # 8 threads span one 128-byte cache line (64 bf16/fp16) along M,
                # so 128 threads cover 16 K-rows in parallel (4 rows per warp) and
                # each thread loops over J=4 K-rows x 2 cache lines (128-row CTA tile),
                # halving idx loads and 64-bit row-pointer multiplies.
                BK = self.tile_k
                SEGS = 8
                P = (32 * self.num_ab_warps) // SEGS  # 16
                J = BK // P  # 4
                q = dma_tidx % Int32(SEGS)
                kk0 = dma_tidx // Int32(SEGS)
                sA_base = Int32(sA.iterator.toint())
                x_base = Int64(mat_a.iterator.toint())
                ld_bytes = Int64(mat_a.stride[0]) * Int64(2)
                dst_off = cute.make_rmem_tensor((J,), Int32)
                for j in cutlass.range_constexpr(J):
                    kk = kk0 + Int32(P * j)
                    dst_off[j] = kk * Int32(128) + ((q ^ (kk % Int32(8))) * Int32(16))
            elif const_expr(self.a_mode == "tma_gather4"):
                BK = self.tile_k
                sA_base = Int32(sA.iterator.toint())
                tma_a_desc_addr = Int64(
                    gather4_desc_addr(tma_atom_a, storage.ab_mbar.data_ptr())
                )
                M_CHUNKS = self.cta_tile_m // 64
                G4_PER_WARP = (BK // 4) // self.num_ab_warps

            if const_expr(self.use_pdl):
                cute.arch.griddepcontrol_wait()

            while work_tile.is_valid_tile:
                m_idx, n_idx, g_idx = work_tile.tile_idx
                _, len_k = _group_k_range(
                    offsets, g_idx, valid_k_rows, self.offsets_has_zero
                )
                _, len_idx = _group_k_range(
                    offsets, g_idx, a_valid_rows, self.offsets_has_zero
                )
                start_b, len_b = _group_k_range(
                    offsets, g_idx, b_rows, self.offsets_has_zero
                )
                k_tile_cnt = (
                    (len_k + Int32(self.tile_k - 1)) // Int32(self.tile_k)
                    if len_k > Int32(0)
                    else Int32(0)
                )

                b_g = _offset_ragged_k_tensor(tma_tensor_b, start_b, len_b)
                gB_tiles = cute.local_tile(
                    b_g, (self.mma_tiler[1], self.mma_tiler[2]), (n_idx, None)
                )
                tBgB_part = thr_mma.partition_B(gB_tiles)
                tBsB, tBgB = cpasync.tma_partition(
                    tma_atom_b,
                    coord_vmnk[1],
                    cta_layout_b,
                    cute.group_modes(sB, 0, 3),
                    cute.group_modes(tBgB_part, 0, 3),
                )

                if const_expr(self.a_mode == "tma"):
                    start_a, len_a = _group_k_range(
                        offsets, g_idx, a_valid_rows, self.offsets_has_zero
                    )
                    a_g = _offset_ragged_k_tensor(tma_tensor_a, start_a, len_a)
                    gA_tiles = cute.local_tile(
                        a_g,
                        (self.mma_tiler[0], self.mma_tiler[2]),
                        (m_idx // Int32(self.cluster_m), None),
                    )
                    tAgA_part = thr_mma.partition_A(gA_tiles)
                    tAsA, tAgA = cpasync.tma_partition(
                        tma_atom_a,
                        coord_vmnk[2],
                        cta_layout_a,
                        cute.group_modes(sA, 0, 3),
                        cute.group_modes(tAgA_part, 0, 3),
                    )
                    peek_ab = Boolean(True)
                    if k_tile_cnt > Int32(0):
                        peek_ab = ab_pipeline.producer_try_acquire(ab_prod)
                    for kt in cutlass.range(k_tile_cnt, unroll=1):
                        ab_pipeline.producer_acquire(ab_prod, peek_ab)
                        tma_bar = ab_pipeline.producer_get_barrier(ab_prod)
                        cute.copy(
                            tma_atom_a,
                            tAgA[(None, kt)],
                            tAsA[(None, ab_prod.index)],
                            tma_bar_ptr=tma_bar,
                        )
                        cute.copy(
                            tma_atom_b,
                            tBgB[(None, kt)],
                            tBsB[(None, ab_prod.index)],
                            tma_bar_ptr=tma_bar,
                        )
                        ab_pipeline.producer_commit(ab_prod)
                        ab_prod.advance()
                        peek_ab = Boolean(True)
                        if kt + Int32(1) < k_tile_cnt:
                            peek_ab = ab_pipeline.producer_try_acquire(ab_prod)
                elif const_expr(self.a_mode == "cpasync"):
                    m_col0 = m_idx * Int32(self.cta_tile_m) + q * Int32(8)
                    m_valid0 = m_col0 < hidden
                    m_valid1 = (m_col0 + Int32(64)) < hidden
                    all_m_valid = m_valid0 and m_valid1
                    col_byte = Int64(m_col0) * Int64(2)
                    peek_ab = Boolean(True)
                    if k_tile_cnt > Int32(0):
                        peek_ab = ab_pipeline.producer_try_acquire(ab_prod)
                    for kt in cutlass.range(k_tile_cnt, unroll=1):
                        idx_pipeline.consumer_wait(idx_cons)
                        istage = cute.make_tensor(
                            idx_base_ptr + idx_cons.index * BK,
                            cute.make_layout((BK,)),
                        )
                        r_rows = cute.make_rmem_tensor((J,), Int32)
                        any_invalid = Int32(0)
                        k_rem = len_idx - kt * Int32(BK)
                        for j in cutlass.range_constexpr(J):
                            pos = kk0 + Int32(P * j)
                            v = istage[pos]
                            if const_expr(idx_async_prefetch):
                                v = (
                                    v
                                    if (pos < k_rem and v >= Int32(0) and v < a_rows)
                                    else Int32(-1)
                                )
                            r_rows[j] = v
                            any_invalid = any_invalid | v
                        cute.arch.sync_warp()
                        if lane_idx == Int32(0):
                            idx_pipeline.consumer_release(idx_cons)
                        idx_cons.advance()
                        if not peek_ab:
                            ab_pipeline.sync_object_empty.wait(
                                ab_prod.index, ab_prod.phase
                            )
                        is_tma_warp = dma_warp_idx == (kt & Int32(3))
                        if is_leader_cta and is_tma_warp:
                            ab_pipeline.sync_object_full.arrive_and_expect_tx(
                                ab_prod.index, self.num_tma_load_bytes
                            )
                        tma_bar = ab_pipeline.producer_get_barrier(ab_prod)
                        if is_tma_warp:
                            cute.copy(
                                tma_atom_b,
                                tBgB[(None, kt)],
                                tBsB[(None, ab_prod.index)],
                                tma_bar_ptr=tma_bar,
                            )
                        stage_addr = sA_base + ab_prod.index * Int32(self.a_stage_bytes)
                        # Any out-of-range row or tail-K slot was written as -1 by
                        # a_prefetch_warp, so ``any_invalid >= 0`` proves all J rows
                        # are in [0, a_rows) and takes the unpredicated fast path.
                        if all_m_valid and any_invalid >= Int32(0):
                            for j in cutlass.range_constexpr(J):
                                row_ptr = (
                                    x_base + Int64(r_rows[j]) * ld_bytes + col_byte
                                )
                                d0 = stage_addr + dst_off[j]
                                cp_async_16(d0, row_ptr)
                                cp_async_16(d0 + Int32(BK * 128), row_ptr + Int64(128))
                        else:
                            for j in cutlass.range_constexpr(J):
                                v = r_rows[j]
                                k_ok = v >= Int32(0)
                                safe_row = v if k_ok else Int32(0)
                                ok0 = m_valid0 and k_ok
                                ok1 = m_valid1 and k_ok
                                row_ptr = x_base + Int64(safe_row) * ld_bytes + col_byte
                                d0 = stage_addr + dst_off[j]
                                cp_async_16_zfill(
                                    d0,
                                    row_ptr if ok0 else x_base,
                                    Int32(16) if ok0 else Int32(0),
                                    l2_prefetch_256b=True,
                                )
                                cp_async_16_zfill(
                                    d0 + Int32(BK * 128),
                                    row_ptr + Int64(128) if ok1 else x_base,
                                    Int32(16) if ok1 else Int32(0),
                                    l2_prefetch_256b=True,
                                )
                        cute.arch.cp_async_mbarrier_arrive_noinc(
                            ab_pipeline.sync_object_full.get_barrier(ab_prod.index)
                        )
                        ab_prod.advance()
                        peek_ab = Boolean(True)
                        if kt + Int32(1) < k_tile_cnt:
                            peek_ab = ab_pipeline.producer_try_acquire(ab_prod)
                else:
                    m_base = m_idx * Int32(self.cta_tile_m)
                    peek_ab = Boolean(True)
                    if k_tile_cnt > Int32(0):
                        peek_ab = ab_pipeline.producer_try_acquire(ab_prod)
                    for kt in cutlass.range(k_tile_cnt, unroll=1):
                        idx_pipeline.consumer_wait(idx_cons)
                        istage = cute.make_tensor(
                            idx_base_ptr + idx_cons.index * BK,
                            cute.make_layout((BK,)),
                        )
                        r_idx = cute.make_rmem_tensor((G4_PER_WARP, 4), Int32)
                        k_rem = len_idx - kt * Int32(BK)
                        for g4 in cutlass.range_constexpr(G4_PER_WARP):
                            k0 = (
                                dma_warp_idx * Int32(G4_PER_WARP) + Int32(g4)
                            ) * Int32(4)
                            for v_i in cutlass.range_constexpr(4):
                                pos = k0 + Int32(v_i)
                                rv = istage[pos]
                                if const_expr(idx_async_prefetch):
                                    rv = (
                                        rv
                                        if (
                                            pos < k_rem
                                            and rv >= Int32(0)
                                            and rv < a_rows
                                        )
                                        else Int32(-1)
                                    )
                                r_idx[g4, v_i] = rv
                        cute.arch.sync_warp()
                        if lane_idx == Int32(0):
                            idx_pipeline.consumer_release(idx_cons)
                        idx_cons.advance()

                        if not peek_ab:
                            ab_pipeline.sync_object_empty.wait(
                                ab_prod.index, ab_prod.phase
                            )
                        is_tma_warp = dma_warp_idx == (kt & Int32(3))
                        if is_leader_cta and is_tma_warp:
                            ab_pipeline.sync_object_full.arrive_and_expect_tx(
                                ab_prod.index, self.num_tma_load_bytes
                            )
                        tma_bar = ab_pipeline.producer_get_barrier(ab_prod)
                        if is_tma_warp:
                            cute.copy(
                                tma_atom_b,
                                tBgB[(None, kt)],
                                tBsB[(None, ab_prod.index)],
                                tma_bar_ptr=tma_bar,
                            )
                        stage_addr = sA_base + ab_prod.index * Int32(self.a_stage_bytes)
                        mbar_i = Int32(tma_bar.toint())
                        with cute.arch.elect_one():
                            for g4 in cutlass.range_constexpr(G4_PER_WARP):
                                k_grp = dma_warp_idx * Int32(G4_PER_WARP) + Int32(g4)
                                for mc in cutlass.range_constexpr(M_CHUNKS):
                                    dst_ptr = (
                                        stage_addr
                                        + Int32(mc * BK * 128)
                                        + k_grp * Int32(512)
                                    )
                                    gather4_load(
                                        dst_ptr,
                                        tma_a_desc_addr,
                                        m_base + Int32(mc * 64),
                                        r_idx[g4, 0],
                                        r_idx[g4, 1],
                                        r_idx[g4, 2],
                                        r_idx[g4, 3],
                                        mbar_i,
                                        two_cta=(self.cluster_m == 2),
                                    )
                        ab_prod.advance()
                        peek_ab = Boolean(True)
                        if kt + Int32(1) < k_tile_cnt:
                            peek_ab = ab_pipeline.producer_try_acquire(ab_prod)

                if const_expr(self.use_clc):
                    clc_pipeline.consumer_wait(clc_cons)
                    slot_c = cute.make_ptr(
                        Int32,
                        clc_response_base + clc_cons.index * Int32(16),
                        cute.AddressSpace.smem,
                        assumed_align=16,
                    )
                    work_tile = tile_sched.work_tile_info_from_clc_response(slot_c)
                    with cute.arch.elect_one():
                        clc_pipeline.consumer_release(clc_cons)
                    clc_cons.advance()
                else:
                    tile_sched.advance_to_next_work()
                    work_tile = tile_sched.get_current_work()
            if dma_warp_idx == Int32(0):
                ab_pipeline.producer_tail(ab_prod)

        # Role: MMA warp
        if warp_idx == Int32(self.mma_warp_id):
            tmem.wait_for_alloc()
            if const_expr(self.use_pdl):
                cute.arch.griddepcontrol_wait()
            acc_tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
            tCrA = tiled_mma.make_fragment_A(sA)
            tCrB = tiled_mma.make_fragment_B(sB)
            acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
            tCtAcc_base = cute.make_tensor(
                acc_tmem_ptr,
                tiled_mma.make_fragment_C(
                    cute.append(acc_shape, self.num_acc_stage)
                ).layout,
            )
            if const_expr(self.use_clc):
                tile_sched = utils.ClcDynamicPersistentTileScheduler.create(
                    sched_params, (bidx, bidy, bidz), gdim, clc_response_ptr
                )
                clc_cons = make_pipeline_state(
                    PipelineUserType.Consumer, self.num_clc_stage
                )
            else:
                tile_sched = utils.StaticPersistentTileScheduler.create(
                    sched_params, (bidx, bidy, bidz), gdim
                )
            work_tile = tile_sched.initial_work_tile_info()
            ab_cons = make_pipeline_state(PipelineUserType.Consumer, self.ab_stage)
            acc_prod = make_pipeline_state(
                PipelineUserType.Producer, self.num_acc_stage
            )
            need_nonleader = const_expr(self.a_mode == "cpasync" and self.use_2cta)
            num_k_blocks = cute.size(tCrA, mode=[2])
            while work_tile.is_valid_tile:
                _, _, g_idx = work_tile.tile_idx
                _, len_k = _group_k_range(
                    offsets, g_idx, valid_k_rows, self.offsets_has_zero
                )
                k_tile_cnt = (
                    (len_k + Int32(self.tile_k - 1)) // Int32(self.tile_k)
                    if len_k > Int32(0)
                    else Int32(0)
                )
                tCtAcc = tCtAcc_base[(None, None, None, acc_prod.index)]
                peek_full = Boolean(True)
                if k_tile_cnt > Int32(0) and (is_leader_cta or need_nonleader):
                    peek_full = ab_pipeline.consumer_try_wait(ab_cons)
                if is_leader_cta:
                    acc_pipeline.producer_acquire(acc_prod)
                tiled_mma.set(tcgen05.Field.ACCUMULATE, False)
                for kt in cutlass.range(k_tile_cnt, unroll=1):
                    if const_expr(need_nonleader):
                        if not is_leader_cta:
                            ab_pipeline.consumer_wait(ab_cons, peek_full)
                            # Order this CTA's generic-proxy cp.async A writes
                            # before the leader's 2-CTA UMMA async-proxy read.
                            cute.arch.fence_view_async_shared()
                            with cute.arch.elect_one():
                                _mbarrier_arrive_release_cluster(
                                    ab_pipeline.sync_object_full.get_barrier(
                                        ab_cons.index
                                    ),
                                    cta_rank_in_cluster & Int32(0xFE),
                                )
                    if is_leader_cta:
                        ab_pipeline.consumer_wait(ab_cons, peek_full)
                        if const_expr(self.a_mode == "cpasync"):
                            # Order generic-proxy cp.async A writes before UMMA
                            # reads sA through the async proxy.
                            cute.arch.fence_view_async_shared()
                        if const_expr(need_nonleader):
                            _mbarrier_acquire_cluster(
                                ab_pipeline.sync_object_full.get_barrier(ab_cons.index),
                                ab_cons.phase,
                            )
                        for kb in cutlass.range(num_k_blocks, unroll_full=True):
                            cute.gemm(
                                tiled_mma,
                                tCtAcc,
                                tCrA[(None, None, kb, ab_cons.index)],
                                tCrB[(None, None, kb, ab_cons.index)],
                                tCtAcc,
                            )
                            tiled_mma.set(tcgen05.Field.ACCUMULATE, True)
                        ab_pipeline.consumer_release(ab_cons)
                    ab_cons.advance()
                    peek_full = Boolean(True)
                    if kt + Int32(1) < k_tile_cnt and (is_leader_cta or need_nonleader):
                        peek_full = ab_pipeline.consumer_try_wait(ab_cons)
                if is_leader_cta:
                    acc_pipeline.producer_commit(acc_prod)
                acc_prod.advance()
                if const_expr(self.use_clc):
                    clc_pipeline.consumer_wait(clc_cons)
                    slot_c = cute.make_ptr(
                        Int32,
                        clc_response_base + clc_cons.index * Int32(16),
                        cute.AddressSpace.smem,
                        assumed_align=16,
                    )
                    work_tile = tile_sched.work_tile_info_from_clc_response(slot_c)
                    with cute.arch.elect_one():
                        clc_pipeline.consumer_release(clc_cons)
                    clc_cons.advance()
                else:
                    tile_sched.advance_to_next_work()
                    work_tile = tile_sched.get_current_work()
            if is_leader_cta:
                acc_pipeline.producer_tail(acc_prod)

        # Role: Epilogue warps (0..3)
        if warp_idx < Int32(4):
            tmem.allocate(self.num_tmem_alloc_cols)
            tmem.wait_for_alloc()
            if const_expr(self.use_pdl):
                cute.arch.griddepcontrol_wait()
            acc_tmem_ptr = tmem.retrieve_ptr(self.acc_dtype)
            acc_shape = tiled_mma.partition_shape_C(self.mma_tiler[:2])
            tCtAcc_base = cute.make_tensor(
                acc_tmem_ptr,
                tiled_mma.make_fragment_C(
                    cute.append(acc_shape, self.num_acc_stage)
                ).layout,
            )
            tmem.relinquish_alloc_permit()

            epi_desc = type(
                "Desc",
                (),
                {
                    "cta_tile_shape_mnk": self.cta_tile_shape_mnk,
                    "c_layout": self.c_layout,
                    "c_dtype": self.dtype,
                    "acc_dtype": self.acc_dtype,
                    "epilog_sync_bar_id": self.epilog_sync_bar_id,
                    "epilogue_warp_id": self.epilog_warp_id,
                    "num_c_stage": self.num_c_stage,
                    "use_2cta_instrs": self.use_2cta,
                },
            )()

            gC_all = cute.local_tile(
                tma_tensor_c, self.mma_tiler[:2], (None, None, None)
            )
            tCgC_all = thr_mma.partition_C(gC_all)
            tCgC_all = transform_partitioned_tensor_layout(tCgC_all)
            tAcc_all = transform_partitioned_tensor_layout(tCtAcc_base)

            tiled_copy_t2r, tTR_tAcc_base, tTR_rAcc = epilogue_tmem_copy_and_partition(
                epi_desc, tidx, tAcc_all, tCgC_all, epi_tile, self.use_2cta
            )
            tTR_rC = cute.make_rmem_tensor(tTR_rAcc.shape, self.dtype)
            tiled_copy_r2s, tRS_rC, tRS_sC = epilogue_smem_copy_and_partition(
                epi_desc, tiled_copy_t2r, tTR_rC, tidx, sC
            )
            bSG_sC, bSG_gC_all = cpasync.tma_partition(
                tma_atom_c,
                0,
                cute.make_layout(1),
                cute.group_modes(sC, 0, 2),
                cute.group_modes(cute.flat_divide(tCgC_all, epi_tile), 0, 2),
            )
            c_pipeline = PipelineTmaStore.create(
                num_stages=self.num_c_stage,
                producer_group=CooperativeGroup(Agent.Thread, 128),
            )

            if const_expr(self.use_clc):
                tile_sched = utils.ClcDynamicPersistentTileScheduler.create(
                    sched_params, (bidx, bidy, bidz), gdim, clc_response_ptr
                )
                clc_cons = make_pipeline_state(
                    PipelineUserType.Consumer, self.num_clc_stage
                )
            else:
                tile_sched = utils.StaticPersistentTileScheduler.create(
                    sched_params, (bidx, bidy, bidz), gdim
                )
            work_tile = tile_sched.initial_work_tile_info()
            acc_cons = make_pipeline_state(
                PipelineUserType.Consumer, self.num_acc_stage
            )
            c_prod = make_pipeline_state(PipelineUserType.Producer, self.num_c_stage)
            subtile_cnt = cute.size(tTR_tAcc_base, mode=[3]) * cute.size(
                tTR_tAcc_base, mode=[4]
            )

            while work_tile.is_valid_tile:
                m_idx, n_idx, g_idx = work_tile.tile_idx
                _, len_k = _group_k_range(
                    offsets, g_idx, valid_k_rows, self.offsets_has_zero
                )
                k_empty = len_k <= Int32(0)

                bSG_gC = bSG_gC_all[
                    (None, None, None, m_idx // Int32(self.cluster_m), n_idx, g_idx)
                ]
                bSG_gC = cute.group_modes(bSG_gC, 1, cute.rank(bSG_gC))
                tTR_tAcc = tTR_tAcc_base[(None, None, None, None, None, acc_cons.index)]
                tTR_tAcc = cute.group_modes(tTR_tAcc, 3, cute.rank(tTR_tAcc))

                acc_pipeline.consumer_wait(acc_cons)
                for st in cutlass.range_constexpr(subtile_cnt):
                    if k_empty:
                        tTR_rC.fill(self.dtype(0.0))
                    else:
                        cute.copy(
                            tiled_copy_t2r, tTR_tAcc[(None, None, None, st)], tTR_rAcc
                        )
                        tTR_rC.store(tTR_rAcc.load().to(self.dtype))
                    if const_expr(st == subtile_cnt - 1):
                        cute.arch.fence_view_async_tmem_load()
                        with cute.arch.elect_one():
                            acc_pipeline.consumer_release(acc_cons)
                    if warp_idx == Int32(0):
                        c_pipeline.producer_acquire()
                    epilog_barrier.arrive_and_wait()
                    cute.copy(
                        tiled_copy_r2s, tRS_rC, tRS_sC[(None, None, None, c_prod.index)]
                    )
                    cute.arch.fence_proxy("async.shared", space="cta")
                    epilog_barrier.arrive_and_wait()
                    if warp_idx == Int32(0):
                        cute.copy(
                            tma_atom_c,
                            bSG_sC[(None, c_prod.index)],
                            bSG_gC[(None, st)],
                        )
                        c_pipeline.producer_commit()
                    c_prod.advance()
                acc_cons.advance()

                if const_expr(self.use_clc):
                    clc_pipeline.consumer_wait(clc_cons)
                    slot_c = cute.make_ptr(
                        Int32,
                        clc_response_base + clc_cons.index * Int32(16),
                        cute.AddressSpace.smem,
                        assumed_align=16,
                    )
                    work_tile = tile_sched.work_tile_info_from_clc_response(slot_c)
                    with cute.arch.elect_one():
                        clc_pipeline.consumer_release(clc_cons)
                    clc_cons.advance()
                else:
                    tile_sched.advance_to_next_work()
                    work_tile = tile_sched.get_current_work()
            if warp_idx == Int32(0):
                c_pipeline.producer_tail()
            if const_expr(self.use_pdl):
                cute.arch.griddepcontrol_launch_dependents()
            tmem.free(acc_tmem_ptr)


def make_ragged_k_sm100_launch(
    *,
    dtype_name: str,
    tile_m: int,
    tile_n: int,
    a_mode: str,
    use_clc: bool,
    use_pdl: bool,
    swizzle_size: int,
    raster_along_m: bool,
    offsets_has_zero: bool,
    num_sm: int,
) -> Callable[..., None]:
    """Return a CuTe-DSL ``@cute.jit`` entry for the configured ragged-K GEMM."""
    runner = Sm100RaggedKGemm(
        dtype_name=dtype_name,
        tile_m=tile_m,
        tile_n=tile_n,
        a_mode=a_mode,
        use_clc=use_clc,
        use_pdl=use_pdl,
        swizzle_size=swizzle_size,
        raster_along_m=raster_along_m,
        offsets_has_zero=offsets_has_zero,
        num_sm=num_sm,
    )
    if a_mode == "tma":
        return runner.launch_dense
    return runner.launch_gathered


__all__ = [
    "Sm100RaggedKGemm",
    "make_ragged_k_sm100_launch",
]
