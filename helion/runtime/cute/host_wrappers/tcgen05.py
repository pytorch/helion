"""Host wrapper emitters of the tcgen05 GEMM family.

The A/B operand TMA atoms and tiled MMA of a tcgen05 GEMM (``tcgen05_ab_tma``
and its TF32 raw-RNA / TMA-RN grouped variants), the epilogue TMA store and
auxiliary-input load atoms (``tcgen05_d_tma`` / ``tcgen05_aux_tma``) and the
static persistent grouped scheduler's parameters and grid
(``tcgen05_grouped_static_persistent``).
"""

from __future__ import annotations

from typing import cast

from .... import exc
from ...._compiler.cute.device_state import Tcgen05GroupedSchedulerMode
from ...._compiler.cute.grouped_row_union import (
    ab_stages_supported as row_union_ab_stages_supported,
)
from ...._compiler.cute.grouped_row_union import (
    schedule_by_name as row_union_schedule_by_name,
)
from ...._compiler.cute.grouped_row_union import (
    with_ab_stages as row_union_with_ab_stages,
)
from ...._compiler.cute.strategies import tcgen05_default_epilogue_tile_expr
from ...._compiler.cute.strategies import tcgen05_explicit_d_store_tile_expr
from ...._compiler.cute.strategies import tcgen05_explicit_epilogue_tile_expr
from ...._compiler.cute.strategies import tcgen05_smem_layout_expr
from ...._compiler.cute.strategies import tcgen05_smem_stage_expr
from ...._compiler.cute.tcgen05_constants import (
    TCGEN05_GROUPED_STATIC_RESERVED_SMS_CONFIG_KEY,
)
from ..arg_signature import schema_layout_facts
from ..arg_signature import schema_pointer_alignment
from ..occupancy import get_max_active_clusters
from ..plan_facts import plan_optional_merge_k_dims
from ..plan_facts import tcgen05_grouped_dynamic_ab_tensormap_rank
from ..plan_facts import tcgen05_grouped_scheduler_mode
from ..plan_facts import tcgen05_has_worklist_tensormaps
from ..plan_facts import tcgen05_plan_orientation
from ..plan_facts import tcgen05_static_tensor_maps
from .context import HostWrapperContext
from .context import HostWrapperEmitter
from .context import permuted_layout_shape_stride
from .grouped_static import RESIDENT_GRID_PLAN_KEY
from .grouped_static import grouped_static_active_clusters
from .grouped_static import grouped_static_quotas


def _refuse_layouts_off_their_tensor_maps(ctx: HostWrapperContext) -> None:
    """Ask the plan's static TensorMaps of the key the wrapper is compiled for
    (``Tcgen05StaticTensorMap.refuse_unless_described``).

    A key that bakes a tensor's layout is asked it here, once for all the
    launches it serves; the wrapper compiled for it is the same whatever
    stride a dimension of one element has, so that stride is asked nothing.
    A key that keeps the layout a runtime value serves every layout with one
    wrapper: it is asked the base alone, and the launcher asks the live
    tensors (``_build_cute_schema_and_args``).  An emission without a key
    asks nothing.
    """
    if ctx.schema_key is None or tcgen05_has_worklist_tensormaps(
        (ctx.plan, *ctx.kernel_plans)
    ):
        return
    for tensor_map in tcgen05_static_tensor_maps(ctx.plan):
        entry = ctx.schema_key[tensor_map.index]
        tensor_map.refuse_unless_described(
            schema_pointer_alignment(entry), schema_layout_facts(entry), baked=True
        )


def _dynamic_size_one_extent(size: int) -> str:
    """Keep a size-1 TMA layout extent dynamic so CuTe preserves its coordinate mode."""
    return "cutlass.Int32(1)" if size == 1 else str(size)


def append_epilogue_tma_wrapper(
    ctx: HostWrapperContext,
    *,
    tensor_idx: int,
    bm: int,
    bn: int,
    stage_count: int,
    dtype: str,
    kernel_args: list[str],
    copy_op: str,
    epi_tile_m: int | None = None,
    epi_tile_n: int | None = None,
    d_store_box_n: int | None = None,
    epi_tile_raw_expr: str | None = None,
    tensor_name: str | None = None,
    rank3_mnl_tensor: bool = False,
    orientation: str = "mn",
    column_major: bool = False,
    transposed: bool = False,
    bounded_output_shift: bool = False,
    extents: tuple[int, int] | None = None,
    bool_storage: bool = False,
) -> None:
    assert len(kernel_args) == 2
    assert orientation in ("mn", "nm")
    worklist_nm_store = orientation == "nm"
    # The TensorMap addresses the destination's transposed (N, M) view: an
    # N,M-oriented worklist's, or a swapped GEMM's (``transposed``, its
    # accumulator the destination's tile transposed). A swapped [16, 4096]
    # output takes ``(arg2_shape1, arg2_shape0, 1):(arg2_stride1,
    # arg2_stride0, 0)``, its column-major D tile then landing row-major.
    swap_view = worklist_nm_store or transposed
    assert not transposed or (rank3_mnl_tensor and not bounded_output_shift)
    d_store_layout = (
        "cutlass.utils.layout.LayoutEnum.COL_MAJOR"
        if worklist_nm_store or column_major
        else "cutlass.utils.layout.LayoutEnum.ROW_MAJOR"
    )
    tensor_expr = tensor_name if tensor_name is not None else f"arg{tensor_idx}"
    explicit_epi_tile = any(
        value is not None for value in (epi_tile_m, epi_tile_n, d_store_box_n)
    )
    if epi_tile_raw_expr is not None:
        # The device-exact epilogue-tile expression, threaded verbatim so the
        # host TMA-store atom is built from the same layout the device r2s
        # copy writes through: the bm=128 CtaGroup.TWO family's N-mode
        # permuted tile (which the plain ``epi_tile_m/n`` integer keys cannot
        # express; see ``tcgen05_two_cta_m128_epilogue_tile_expr``), and the
        # tile a store narrower than the matmul plan's epilogue dtype walks
        # (sized by the plan's dtype, not this output's).
        assert not explicit_epi_tile
        epi_tile_expr = epi_tile_raw_expr
    elif explicit_epi_tile:
        checked_epi_tile_m = ctx.require_positive_int(epi_tile_m, "epi_tile_m")
        checked_epi_tile_n = ctx.require_positive_int(epi_tile_n, "epi_tile_n")
        checked_d_store_box_n = ctx.require_positive_int(d_store_box_n, "d_store_box_n")
        assert checked_epi_tile_n == checked_d_store_box_n
        epi_tile_expr = tcgen05_explicit_d_store_tile_expr(
            checked_epi_tile_m, checked_d_store_box_n
        )
    else:
        epi_tile_expr = tcgen05_default_epilogue_tile_expr(
            bm,
            bn,
            dtype,
            c_layout=d_store_layout,
        )
    tma_atom, tma_tensor = kernel_args
    epi_tile = f"{tma_atom}_epi_tile"
    smem_layout = f"{tma_atom}_smem_layout"
    cta_v_layout = f"{tma_atom}_cta_v_layout"
    gmem_tensor = (
        f"{tma_atom}_d_nm"
        if worklist_nm_store and rank3_mnl_tensor
        else f"{tma_atom}_gmem_mnl"
        if rank3_mnl_tensor
        else tensor_expr
    )
    cta_tiler_expr = (
        epi_tile
        if rank3_mnl_tensor
        else f"cute.composition(cute.make_identity_layout({gmem_tensor}.shape), {epi_tile})"
    )
    rank3_gmem_shape = (
        f"(arg{tensor_idx}_shape1, arg{tensor_idx}_shape0, 1)"
        if swap_view
        else f"(arg{tensor_idx}_shape0, arg{tensor_idx}_shape1, 1)"
    )
    rank3_gmem_stride = (
        f"(arg{tensor_idx}_stride1, arg{tensor_idx}_stride0, 0)"
        if swap_view
        else f"(arg{tensor_idx}_stride0, arg{tensor_idx}_stride1, 0)"
    )
    gmem_pointer = (
        f"cute.recast_ptr(arg{tensor_idx}.iterator, dtype=cutlass.Uint8)"
        if bool_storage
        else f"arg{tensor_idx}.iterator"
    )
    if bounded_output_shift:
        if not rank3_mnl_tensor or column_major or ctx.descriptors is not None:
            raise exc.BackendUnsupported(
                "cute", "bounded D shift requires its proved rank-3 output view"
            )
        extra_extent = f"arg{tensor_idx}_shape0 + 1"
        rank3_gmem_shape = (
            f"(arg{tensor_idx}_shape1, arg{tensor_idx}_shape0, {extra_extent})"
            if worklist_nm_store
            else f"(arg{tensor_idx}_shape0, arg{tensor_idx}_shape1, {extra_extent})"
        )
        rank3_gmem_stride = (
            f"(arg{tensor_idx}_stride1, arg{tensor_idx}_stride0, arg{tensor_idx}_stride0)"
            if worklist_nm_store
            else f"(arg{tensor_idx}_stride0, arg{tensor_idx}_stride1, arg{tensor_idx}_stride0)"
        )
        base_ptr = (
            f"cute.recast_ptr(arg{tensor_idx}.iterator, dtype=cutlass.Uint8)"
            if bool_storage
            else f"arg{tensor_idx}.iterator"
        )
        gmem_pointer = (
            f"({base_ptr} - cutlass.Int64(arg{tensor_idx}_shape0) "
            f"* cutlass.Int64(arg{tensor_idx}_stride0))"
        )
    if extents is not None and not worklist_nm_store and not bounded_output_shift:
        # A destination larger than the GEMM (``d_extents``): the TensorMap
        # clips the edge tiles at the GEMM's (M, N), a column-major one too.
        rows, cols = extents
        rank3_gmem_shape = (
            f"({_dynamic_size_one_extent(rows)}, {_dynamic_size_one_extent(cols)}, 1)"
        )
    gmem_layout = (
        ctx.descriptors.layout(f"arg{tensor_idx}", output=True)
        if ctx.descriptors is not None and extents is None and not transposed
        else f"{rank3_gmem_shape}, stride={rank3_gmem_stride}"
    )
    # Keep these layout arguments in sync with the device-side
    # ``make_smem_layout_epi`` calls; the wrapper's TMA atom and the kernel's
    # SMEM staging must slice the same epilogue tile shape.
    ctx.body.extend(
        (
            f"    {epi_tile} = {epi_tile_expr}",
            (
                f"    {smem_layout} = cutlass.utils.blackwell_helpers."
                "make_smem_layout_epi("
                f"{dtype}, {d_store_layout}, "
                f"{epi_tile}, {stage_count})"
            ),
            *(
                (
                    (
                        f"    {gmem_tensor} = cute.make_tensor("
                        f"{gmem_pointer}, "
                        "layout=cute.make_layout("
                        f"{gmem_layout}))"
                    ),
                )
                if rank3_mnl_tensor
                else ()
            ),
            (f"    {cta_v_layout} = {cta_tiler_expr}"),
            (
                f"    {tma_atom}, {tma_tensor} = "
                "cute.nvgpu.cpasync.make_tiled_tma_atom("
                f"{copy_op}, "
                f"{gmem_tensor}, cute.slice_({smem_layout}, (None, None, 0)), "
                f"{cta_v_layout})"
            ),
        )
    )
    ctx.call_args.extend(kernel_args)


def emit_d_tma(ctx: HostWrapperContext, plan: dict[str, object]) -> None:
    """``tcgen05_d_tma``: the epilogue's TMA store atom over the output."""
    d_idx = ctx.plan_int("d_idx")
    bm = ctx.plan_int("bm")
    bn = ctx.plan_int("bn")
    c_stage_count = ctx.plan_int("c_stage_count")
    output_dtype = str(plan["output_dtype"])
    kernel_args = [str(arg) for arg in cast("list[object]", plan["kernel_args"])]
    # The launch checks d_extents, including any tail written directly by
    # the epilogue. Only the TensorMap stops at the last whole packet.
    d_extents = cast("list[int] | None", plan.get("d_extents"))
    tma_extents = cast("list[int] | None", plan.get("d_tma_extents", d_extents))
    # The tiles of the epilogue run over the product, whose rows an output of
    # 100 rows cuts off.
    grid_extents = cast("list[int] | None", plan.get("d_grid_extents", d_extents))
    if plan.get("d_transposed") and tma_extents is not None:
        # Launch checks use argument order. Both the descriptor and its
        # coordinate tensor use the transposed (N, M) tile order.
        assert grid_extents is not None
        tma_extents = tma_extents[::-1]
        grid_extents = grid_extents[::-1]
    d_fp4_storage = bool(plan.get("d_fp4_storage"))
    if d_fp4_storage and tma_extents is not None:
        # The output has bytes, its map the two FP4 elements of each.
        assert grid_extents is not None
        tma_extents = [tma_extents[0], 2 * tma_extents[1]]
        grid_extents = [grid_extents[0], 2 * grid_extents[1]]
    d_bool_storage = bool(plan.get("d_bool_storage"))
    # PyTorch stores ``torch.bool`` as 1-byte values (0/1), whereas CuTe DSL
    # treats ``cutlass.Boolean`` as 1-bit; recast the GMEM pointer to
    # ``cutlass.Uint8`` so TMA stores write 1-byte entries matching PyTorch.
    d_ptr_expr = (
        f"cute.recast_ptr(arg{d_idx}.iterator, dtype=cutlass.Uint8)"
        if d_bool_storage
        else f"arg{d_idx}.iterator"
    )
    d_tensor_name = None
    hier_layout = plan.get("d_hier_layout")
    d_flat_view = plan.get("d_flat_view")
    pair_extents = cast("list[int] | None", plan.get("d_extents"))
    if isinstance(d_flat_view, dict):
        shape = cast("list[int]", d_flat_view["shape"])
        sdims = cast("list[int]", d_flat_view["stride_dims"])
        rows_expr, cols_expr = map(_dynamic_size_one_extent, shape)
        d_tensor_name = f"{kernel_args[0]}_d_flat"
        ctx.body.append(
            f"    {d_tensor_name} = cute.make_tensor(arg{d_idx}.iterator, "
            f"layout=cute.make_layout(({rows_expr}, {cols_expr}), "
            f"stride=(arg{d_idx}_stride{sdims[0]}, arg{d_idx}_stride{sdims[1]})))"
        )
    elif hier_layout is not None:
        # A fused view/permute store (``radix_store``): the TMA store
        # addresses the destination through its proved hierarchical
        # [M, N] layout instead of the argument's own shape.
        hier_shape, hier_stride = cast("list[str]", hier_layout)
        d_tensor_name = f"{kernel_args[0]}_d_hier"
        ctx.body.append(
            f"    {d_tensor_name} = cute.make_tensor({d_ptr_expr}, "
            f"layout=cute.make_layout({hier_shape}, stride={hier_stride}))"
        )
    elif d_fp4_storage:
        # Packed NVFP4 (uint8 / float4_e2m1fn_x2) destination: recast byte
        # pointer to 4-bit Float4E2M1FN over the logical (M, N) element shape.
        rows_expr, cols_expr = (
            map(_dynamic_size_one_extent, tma_extents)
            if tma_extents is not None
            else (f"arg{d_idx}_shape0", f"arg{d_idx}_shape1 * 2")
        )
        d_tensor_name = f"{kernel_args[0]}_d_fp4"
        ctx.body.append(
            f"    {d_tensor_name} = cute.make_tensor("
            f"cute.recast_ptr(arg{d_idx}.iterator, dtype=cutlass.Float4E2M1FN), "
            f"layout=cute.make_layout(({rows_expr}, {cols_expr}), "
            f"stride=(arg{d_idx}_stride0 * 2, 1)))"
        )
    elif bool(plan.get("d_interleaved_pair")):
        # Interleaved pair destination: [M, I, 2] viewed as [M, 2*I], or
        # batched [M, H, J, 2] (d_leading_passthrough) viewed as [M, 2*J, H].
        col_axis = 2 if plan.get("d_leading_passthrough") else 1
        width = (
            str(pair_extents[1]) if pair_extents else f"arg{d_idx}_shape{col_axis} * 2"
        )
        if bool(plan.get("d_leading_passthrough")):
            d_tensor_name = f"{kernel_args[0]}_d_pair_b"
            ctx.body.append(
                f"    {d_tensor_name} = cute.make_tensor(arg{d_idx}.iterator, "
                "layout=cute.make_layout("
                f"(arg{d_idx}_shape0, {width}, arg{d_idx}_shape1), "
                f"stride=(arg{d_idx}_stride0, arg{d_idx}_stride3, arg{d_idx}_stride1)))"
            )
        else:
            d_tensor_name = f"{kernel_args[0]}_d_pair"
            ctx.body.append(
                f"    {d_tensor_name} = cute.make_tensor(arg{d_idx}.iterator, "
                f"layout=cute.make_layout((arg{d_idx}_shape0, {width}), "
                f"stride=(arg{d_idx}_stride0, arg{d_idx}_stride2)))"
            )
    elif (d_rg := plan.get("d_row_group")) is not None:
        # Row-grouped destination (tma_shifted): view [M, N] as
        # (M // g, N, g) with stride (g * N, 1, N) so each M-tile writes
        # sub-row j = 0..g-1 via 3-D TMA store.
        d_rg_int = int(cast("int", d_rg))
        d_tensor_name = f"{kernel_args[0]}_d_rg"
        ctx.body.append(
            f"    {d_tensor_name} = cute.make_tensor({d_ptr_expr}, "
            "layout=cute.make_layout("
            f"(arg{d_idx}_shape0 // {d_rg_int}, arg{d_idx}_shape1, {d_rg_int}), "
            f"stride=(arg{d_idx}_stride0 * {d_rg_int}, arg{d_idx}_stride1, arg{d_idx}_stride0)))"
        )
    elif bool(plan.get("d_leading_passthrough")):
        d_tensor_name = f"{kernel_args[0]}_d_tma"
        d_lp_count = int(cast("int", plan.get("d_leading_passthrough_count", 1)))
        d_batch_dim = int(cast("int", plan.get("d_batch_dim", 0)))
        d_order: tuple[int, ...] = (
            (2, 3, 1, 0)
            if d_lp_count == 2
            else ((0, 2, 1) if d_batch_dim == 1 else (1, 2, 0))
        )
        if tma_extents is None:
            if d_bool_storage:
                shape_expr = ", ".join(f"arg{d_idx}_shape{a}" for a in d_order)
                stride_expr = ", ".join(f"arg{d_idx}_stride{a}" for a in d_order)
                ctx.body.append(
                    f"    {d_tensor_name} = cute.make_tensor({d_ptr_expr}, "
                    f"layout=cute.make_layout(({shape_expr}), "
                    f"stride=({stride_expr})))"
                )
            else:
                ctx.append_permuted_cute_tensor_view(d_tensor_name, d_idx, d_order)
        else:
            # A batched destination larger than the GEMM: its (M, N, L...) view
            # stops at the GEMM's (M, N), as a rank-2 one's does below. Keep
            # size-1 extents dynamic (``cutlass.Int32(1)``) so CuTe does not
            # collapse the coordinate mode on SM100 CtaGroup.TWO TMA stores.
            rows, cols = tma_extents
            rows_expr = _dynamic_size_one_extent(rows)
            cols_expr = _dynamic_size_one_extent(cols)
            batch_shapes = ", ".join(f"arg{d_idx}_shape{a}" for a in d_order[2:])
            stride_expr = ", ".join(f"arg{d_idx}_stride{a}" for a in d_order)
            ctx.body.append(
                f"    {d_tensor_name} = cute.make_tensor({d_ptr_expr}, "
                f"layout=cute.make_layout(({rows_expr}, {cols_expr}, {batch_shapes}), "
                f"stride=({stride_expr})))"
            )
    elif (chunk_slot := plan.get("d_chunk_slot")) is not None:
        # Chunk pre-activation destination [M, 2, I]: expose slot 0 or 1 as
        # [M, I] with row stride arg_stride0 (2*I) and unit column stride.
        width = str(pair_extents[1]) if pair_extents else f"arg{d_idx}_shape2"
        slot_int = int(cast("int", chunk_slot))
        assert slot_int in (0, 1)
        d_tensor_name = f"{kernel_args[0]}_d_chunk_{slot_int}"
        ptr_expr = (
            f"arg{d_idx}.iterator"
            if slot_int == 0
            else f"arg{d_idx}.iterator + arg{d_idx}_stride1"
        )
        ctx.body.append(
            f"    {d_tensor_name} = cute.make_tensor({ptr_expr}, "
            "layout=cute.make_layout("
            f"(arg{d_idx}_shape0, {width}), "
            f"stride=(arg{d_idx}_stride0, arg{d_idx}_stride2)))"
        )
    elif tma_extents is not None and not plan.get("rank3_mnl_tensor"):
        # A destination of another size than the GEMM: the TensorMap clips the
        # edge tiles at the rows and columns that both have. Keep
        # size-1 extents dynamic (``cutlass.Int32(1)``) so CuTe does not
        # collapse the coordinate mode on SM100 CtaGroup.TWO TMA stores.
        rows, cols = tma_extents
        rows_expr = _dynamic_size_one_extent(rows)
        cols_expr = _dynamic_size_one_extent(cols)
        d_tensor_name = f"{kernel_args[0]}_d_view"
        ctx.body.append(
            f"    {d_tensor_name} = cute.make_tensor({d_ptr_expr}, "
            f"layout=cute.make_layout(({rows_expr}, {cols_expr}), "
            f"stride=(arg{d_idx}_stride0, arg{d_idx}_stride1)))"
        )
    elif d_bool_storage and not bool(plan.get("rank3_mnl_tensor")):
        d_tensor_name = f"{kernel_args[0]}_d_u8"
        ctx.body.append(
            f"    {d_tensor_name} = cute.make_tensor({d_ptr_expr}, "
            f"layout=arg{d_idx}.layout)"
        )
    _refuse_layouts_off_their_tensor_maps(ctx)
    append_epilogue_tma_wrapper(
        ctx,
        tensor_idx=d_idx,
        bm=bm,
        bn=bn,
        stage_count=c_stage_count,
        dtype=output_dtype,
        kernel_args=kernel_args,
        copy_op="cute.nvgpu.cpasync.CopyBulkTensorTileS2GOp()",
        epi_tile_m=ctx.plan_optional_int("epi_tile_m"),
        epi_tile_n=ctx.plan_optional_int("epi_tile_n"),
        d_store_box_n=ctx.plan_optional_int("d_store_box_n"),
        epi_tile_raw_expr=ctx.plan_optional_str("epi_tile_raw_expr"),
        tensor_name=d_tensor_name,
        rank3_mnl_tensor=bool(plan.get("rank3_mnl_tensor")),
        orientation=tcgen05_plan_orientation(plan),
        column_major=bool(plan.get("d_column_major")),
        transposed=bool(plan.get("d_transposed")),
        bounded_output_shift=bool(plan.get("bounded_output_shift")),
        extents=None if tma_extents is None else (tma_extents[0], tma_extents[1]),
        bool_storage=d_bool_storage,
    )
    if tma_extents != grid_extents:
        # For 259 columns stored in tiles of 256, a 256-column coordinate
        # tensor divides into one tile with stride zero. Tile 1 would then
        # write over tile 0. Span the original tile grid so tile 1 starts
        # at column 256 and the descriptor clips every store in it. The same
        # holds for the rows of a product that a shorter output cuts off
        # (d_grid_extents).
        assert grid_extents is not None
        rows_expr, cols_expr = map(_dynamic_size_one_extent, grid_extents)
        coords = kernel_args[1]
        ctx.body.append(
            f"    {coords} = cute.make_tensor({coords}.iterator, "
            f"cute.make_layout(({rows_expr}, {cols_expr}, *{coords}.shape[2:]), "
            f"stride={coords}.stride))"
        )


def emit_aux_tma(ctx: HostWrapperContext, plan: dict[str, object]) -> None:
    """``tcgen05_aux_tma``: the epilogue's TMA load atom over an auxiliary input."""
    c_idx = ctx.plan_int("c_idx")
    bm = ctx.plan_int("bm")
    bn = ctx.plan_int("bn")
    stage_count = ctx.plan_int("stage_count")
    input_dtype = str(plan["input_dtype"])
    kernel_args = [str(arg) for arg in cast("list[object]", plan["kernel_args"])]
    _refuse_layouts_off_their_tensor_maps(ctx)
    c_bool_storage = bool(plan.get("c_bool_storage"))
    column_major = bool(plan.get("c_column_major"))
    c_ptr_expr = (
        f"cute.recast_ptr(arg{c_idx}.iterator, dtype=cutlass.Uint8)"
        if c_bool_storage
        else f"arg{c_idx}.iterator"
    )
    c_tensor_name: str | None = None
    if bool(plan.get("c_leading_passthrough")):
        c_tensor_name = f"{kernel_args[0]}_c_tma"
        if c_bool_storage:
            ctx.body.append(
                f"    {c_tensor_name} = cute.make_tensor({c_ptr_expr}, "
                f"layout=cute.make_layout("
                f"(arg{c_idx}_shape1, arg{c_idx}_shape2, arg{c_idx}_shape0), "
                f"stride=(arg{c_idx}_stride1, arg{c_idx}_stride2, "
                f"arg{c_idx}_stride0)))"
            )
        else:
            ctx.append_permuted_cute_tensor_view(c_tensor_name, c_idx, (1, 2, 0))
    elif c_bool_storage:
        c_tensor_name = f"{kernel_args[0]}_c_u8"
        ctx.body.append(
            f"    {c_tensor_name} = cute.make_tensor({c_ptr_expr}, "
            f"layout=arg{c_idx}.layout)"
        )
    append_epilogue_tma_wrapper(
        ctx,
        tensor_idx=c_idx,
        bm=bm,
        bn=bn,
        stage_count=stage_count,
        dtype=input_dtype,
        kernel_args=kernel_args,
        copy_op="cute.nvgpu.cpasync.CopyBulkTensorTileG2SOp()",
        tensor_name=c_tensor_name,
        bool_storage=c_bool_storage,
        column_major=column_major,
        # The ring stages the kernel's epilogue subtile, which the
        # epilogue (output) dtype sizes; an operand of another dtype keeps
        # that subtile in its own element type. Without this a bf16
        # residual of an FP32 output got a (128, 64) box beside the
        # kernel's (128, 32) stage and wrote past its ring (illegal
        # address). A plan that took an explicit subtile names it
        # (``epi_tile``): the default (128, 64) box beside a (128, 32) stage
        # would overrun the ring the same way.
        epi_tile_raw_expr=(
            tcgen05_explicit_epilogue_tile_expr(*cast("list[int]", plan["epi_tile"]))
            if "epi_tile" in plan
            else tcgen05_default_epilogue_tile_expr(
                bm,
                bn,
                str(plan["epi_dtype"]),
                c_layout=(
                    "cutlass.utils.layout.LayoutEnum.COL_MAJOR"
                    if column_major
                    else "cutlass.utils.layout.LayoutEnum.ROW_MAJOR"
                ),
            )
        ),
    )


def tcgen05_physical_cluster(plan: dict[str, object]) -> tuple[int, int, int]:
    """The launch cluster of a wrapper plan: ``(cluster_m, cluster_n, 1)``,
    or ``(cluster_m * cluster_n, 1, 1)`` where the plan's ``cluster_axis`` is
    ``"m"``.  An N,M grouped worklist's output column tiles lie along the
    physical M axis, so the two pairs of its 4-CTA cluster sit side by side
    along M and multicast the packed rows, physical operand B."""
    cluster_m = plan.get("cluster_m", 1)
    cluster_n = plan.get("cluster_n", 1)
    assert type(cluster_m) is int and type(cluster_n) is int
    if plan.get("cluster_axis") == "m":
        return (cluster_m * cluster_n, 1, 1)
    return (cluster_m, cluster_n, 1)


def emit_grouped_static_persistent(
    ctx: HostWrapperContext, plan: dict[str, object]
) -> None:
    """``tcgen05_grouped_static_persistent``: the static persistent scheduler's parameters, quotas and grid."""
    assert ctx.num_sm is not None and ctx.num_sm > 0
    sched_params_arg = str(plan["sched_params_arg"])
    total_clusters_arg = str(plan["total_clusters_arg"])
    cluster_m = ctx.plan_int("cluster_m", 1)
    cluster_n = ctx.plan_int("cluster_n", 1)
    reserved_sms = ctx.plan_int(TCGEN05_GROUPED_STATIC_RESERVED_SMS_CONFIG_KEY, 0)
    max_active_clusters = grouped_static_active_clusters(
        num_sm=ctx.num_sm,
        cluster_m=max(1, cluster_m),
        reserved_sms=reserved_sms,
        num_sm_multiplier=ctx.plan_int("num_sm_multiplier", 1),
        cluster_n=cluster_n,
    )
    resident_grid = plan.get(RESIDENT_GRID_PLAN_KEY) is True
    if resident_grid and ctx.device is not None and ctx.device.type == "cuda":
        # The count above is SMs over the CTAs of a cluster.  The device holds
        # fewer clusters of more than a pair at once (a cluster lives inside
        # one GPC), and one CTA of these kernels an SM whatever the
        # multiplier asks for: the surplus clusters would start only as the
        # first ones retire, which a launch that waits for every CTA of its
        # grid never lets them.  The count is the device's: it is asked
        # without the stream of the launch, so a context that holds a part
        # of the device's SMs is not seen (a stated limit of such launches,
        # ``companion_device``, Alias guard).
        max_active_clusters = min(
            max_active_clusters,
            get_max_active_clusters(
                ctx.device, max(1, cluster_m) * cluster_n, reserved_sms=reserved_sms
            ),
        )
    quota_args = tuple(
        str(arg)
        for arg in cast("tuple[object, ...]", plan.get("static_group_quota_args", ()))
    )
    quotas: tuple[int, ...] = ()
    scheduler_mode = tcgen05_grouped_scheduler_mode(plan)
    runtime_direct_tile_table = scheduler_mode in (
        Tcgen05GroupedSchedulerMode.RUNTIME_DIRECT,
        Tcgen05GroupedSchedulerMode.RUNTIME_CLC,
    )
    runtime_direct_clc = scheduler_mode is Tcgen05GroupedSchedulerMode.RUNTIME_CLC
    grouped_mailbox_clc = bool(plan.get("grouped_mailbox_clc"))
    if quota_args:
        problem_shapes = cast(
            "tuple[tuple[int, int, int], ...]", plan["static_problem_shapes"]
        )
        assert len(quota_args) == len(problem_shapes)
        assert tcgen05_plan_orientation(plan) != "nm"
        assert cluster_m == 1 and cluster_n == 1
        quotas = grouped_static_quotas(
            problem_shapes,
            bm=ctx.plan_int("bm"),
            bn=ctx.plan_int("bn"),
            bk=ctx.plan_int("bk"),
            max_active_clusters=max_active_clusters,
        )
    if (runtime_direct_clc or grouped_mailbox_clc) and resident_grid:
        raise exc.BackendUnsupported(
            "cute",
            "a CLC request grid launches a cluster per work item, which the "
            "device does not hold at once",
        )
    # The CLC request grids are (cluster_m, cluster_n, 1) clusters: the
    # cluster whose pairs sit along M (``tcgen05_physical_cluster``) is the
    # static scheduler's (``cute_mma._grouped_worklist_runs_column_lanes``).
    assert not (
        (runtime_direct_clc or grouped_mailbox_clc) and plan.get("cluster_axis") == "m"
    )
    if runtime_direct_clc:
        # The host table is exact: one real output record per z cluster, with
        # no padded/phantom tail. Launching the full request grid lets CLC
        # cancel each pending z cluster at most once and makes response bidz
        # the record index consumed identically by every CTA in the cluster.
        ctx.body.extend(
            (
                f"    grid_x = cutlass.Int32({cluster_m})",
                f"    grid_y = cutlass.Int32({cluster_n})",
                f"    grid_z = {total_clusters_arg}",
            )
        )
    elif grouped_mailbox_clc:
        # Launch the sound worst-case cluster grid for device-offsets CLC.
        # Every z in [0, total_clusters) runs or is cancelled once; clusters
        # whose bidz exceeds the runtime tile count skip publication.
        ctx.body.extend(
            (
                (
                    f"    {sched_params_arg} = cutlass.utils.PersistentTileSchedulerParams("
                    f"({cluster_m}, {cluster_n}, {total_clusters_arg}), "
                    f"({cluster_m}, {cluster_n}, 1))"
                ),
                f"    grid_x = cutlass.Int32({cluster_m})",
                f"    grid_y = cutlass.Int32({cluster_n})",
                f"    grid_z = {total_clusters_arg}",
            )
        )
        ctx.call_args.append(sched_params_arg)
    else:
        # (the physical cluster: an N,M worklist's pairs sit along M,
        # ``tcgen05_physical_cluster``)
        physical_m, physical_n, _ = tcgen05_physical_cluster(plan)
        ctx.body.append(
            f"    {sched_params_arg} = cutlass.utils.PersistentTileSchedulerParams("
            f"({physical_m}, {physical_n}, {total_clusters_arg}), "
            f"({physical_m}, {physical_n}, 1))"
        )
        ctx.body.extend(
            (
                (
                    "    _tcgen05_grouped_grid = "
                    "cutlass.utils.StaticPersistentGroupTileScheduler.get_grid_shape("
                    f"{sched_params_arg}, cutlass.Int32({max_active_clusters}))"
                ),
                "    grid_x = _tcgen05_grouped_grid[0]",
                "    grid_y = _tcgen05_grouped_grid[1]",
                "    grid_z = _tcgen05_grouped_grid[2]",
            )
        )
        if not runtime_direct_tile_table:
            ctx.call_args.append(sched_params_arg)
    if runtime_direct_tile_table:
        ctx.call_args.append(total_clusters_arg)
    ctx.call_args.extend(f"cutlass.Int32({quota})" for quota in quotas)


def _build_prologue_tma_lines(
    *,
    atom_name: str,
    tensor_name: str,
    arg_idx: int,
    side: str,
    mode: str,
    raw_dtype: str,
    tma_order: list[int] | None,
    mn_major: bool,
    bm: int,
    bn: int,
    bk: int,
    bk_raw: int,
    use_2cta_instrs: bool,
    tiled_mma: str,
    smem_layout: str,
    b_stage_select: bool,
    tma_internal_type_arg: str,
    coop_n: int = 1,
    coop_slice_layout: str = "",
    merge_k_dims: tuple[int, int] | None = None,
    src_override: str = "",
    tmem_a_mcast_cluster_vmnk: str = "",
    sw128_mn8: bool = False,
    mcast_compact: bool = False,
) -> tuple[str, ...]:
    """Emit unified host-wrapper TensorMap lines for one operand-A or operand-B
    prologue tensor (primary raw or side-2D) across ``inplace``/``sw128`` and
    ``compact_tma`` (K-major, MN-major, packed int4, 2-D/3-D/4-D, bool->Uint8)."""
    is_bool = raw_dtype == "cutlass.Boolean"
    ptr_expr = (
        f"cute.recast_ptr(arg{arg_idx}.iterator, dtype=cutlass.Uint8)"
        if is_bool
        else f"arg{arg_idx}.iterator"
    )
    setup: list[str] = []
    if src_override:
        src = src_override
    elif is_bool or tma_order is not None or merge_k_dims is not None:
        src = f"{atom_name}_src"
        order = tma_order if tma_order is not None else [0, 1]
        shapes, strides = permuted_layout_shape_stride(
            arg_idx, order, merge_k_dims=merge_k_dims
        )
        setup.append(
            f"    {src} = cute.make_tensor({ptr_expr}, "
            f"layout=cute.make_layout(({shapes}), stride=({strides})))"
        )
    else:
        src = f"arg{arg_idx}"

    cta_mn = (
        ((bm // 2 if use_2cta_instrs else bm) // coop_n)
        if side == "A"
        else (bn // 2 if use_2cta_instrs else bn)
    )
    if mode == "compact_tma":
        if mn_major and sw128_mn8:
            raw_layout = (
                "cute.make_composed_layout("
                "cute.make_swizzle(3, 4, 3), 0, "
                f"cute.make_layout(({bk_raw}, {cta_mn}), stride=({cta_mn}, 1)))"
            )
            tiler = f"({bk_raw}, {cta_mn})"
        elif mn_major:
            raw_layout = f"cute.make_layout(({bk_raw}, {cta_mn}), stride=({cta_mn}, 1))"
            tiler = f"({bk_raw}, {cta_mn})"
        else:
            raw_layout = f"cute.make_layout(({cta_mn}, {bk_raw}), stride=({bk_raw}, 1))"
            tiler = f"({cta_mn}, {bk_raw})"
        if (sw128_mn8 or mcast_compact) and tmem_a_mcast_cluster_vmnk:
            copy_op_c = (
                "cute.nvgpu.cpasync.CopyBulkTensorTileG2SMulticastOp("
                "cute.nvgpu.tcgen05.CtaGroup.ONE), "
            )
            mcast_kw = (
                f", num_multicast=cute.size({tmem_a_mcast_cluster_vmnk}, mode=[2])"
            )
        else:
            copy_op_c = (
                "cute.nvgpu.cpasync.CopyBulkTensorTileG2SOp("
                "cute.nvgpu.tcgen05.CtaGroup.ONE), "
            )
            mcast_kw = ""
        setup.extend(
            (
                f"    {atom_name}_raw_layout = {raw_layout}",
                (
                    f"    {atom_name}, {tensor_name} = cute.nvgpu.cpasync.make_tiled_tma_atom("
                    f"{copy_op_c}"
                    f"{src}, {atom_name}_raw_layout, {tiler}{mcast_kw})"
                ),
            )
        )
    elif side == "A":
        if coop_n > 1:
            assert coop_slice_layout
            setup.append(
                f"    {atom_name}, {tensor_name} = cute.nvgpu.cpasync.make_tiled_tma_atom("
                "cute.nvgpu.cpasync.CopyBulkTensorTileG2SOp("
                "cute.nvgpu.tcgen05.CtaGroup.ONE), "
                f"{src}, {coop_slice_layout}, ({cta_mn}, {bk}))"
            )
        else:
            copy_op = (
                "cute.nvgpu.cpasync.CopyBulkTensorTileG2SMulticastOp("
                "cute.nvgpu.tcgen05.CtaGroup.ONE), "
                if tmem_a_mcast_cluster_vmnk
                else "cute.nvgpu.cpasync.CopyBulkTensorTileG2SOp("
                "cute.nvgpu.tcgen05.CtaGroup.ONE), "
            )
            cluster_arg = (
                f", {tmem_a_mcast_cluster_vmnk}.shape"
                if tmem_a_mcast_cluster_vmnk
                else ""
            )
            setup.append(
                f"    {atom_name}, {tensor_name} = cute.nvgpu.make_tiled_tma_atom_A("
                f"{copy_op}"
                f"{src}, cute.slice_({smem_layout}, (None, None, None, 0)), "
                f"({bm}, {bn}, {bk}), {tiled_mma}{cluster_arg}{tma_internal_type_arg})"
            )
    else:
        setup.append(
            f"    {atom_name}, {tensor_name} = cute.nvgpu.make_tiled_tma_atom_B("
            "cute.nvgpu.cpasync.CopyBulkTensorTileG2SOp("
            "cute.nvgpu.tcgen05.CtaGroup.ONE), "
            f"{src}, "
            + tcgen05_smem_stage_expr(smem_layout, select=b_stage_select)
            + f", ({bm}, {bn}, {bk}), {tiled_mma}{tma_internal_type_arg})"
        )
    return tuple(setup)


def emit_ab_tma(ctx: HostWrapperContext, plan: dict[str, object]) -> None:
    """``tcgen05_ab_tma`` / ``tcgen05_grouped_rna`` / ``tcgen05_grouped_tma_rn``:
    the tiled MMA, the A/B SMEM layouts and the A/B TMA atoms."""
    kind = plan["kind"]
    lhs_idx = ctx.plan_int("lhs_idx")
    rhs_idx = ctx.plan_int("rhs_idx")
    bm = ctx.plan_int("bm")
    bn = ctx.plan_int("bn")
    bk = ctx.plan_int("bk")
    cluster_m = ctx.plan_int("cluster_m", 1)
    cluster_n = ctx.plan_int("cluster_n", 1)
    input_dtype = str(plan["input_dtype"])
    acc_dtype = str(plan["acc_dtype"])
    # fp32 GMEM operands run the MMA as tf32: the A/B cute tensors keep their
    # torch-derived Float32 element type, and the TMA descriptors recast to
    # the plan's TFloat32 via ``internal_type`` (both are 4 bytes wide, so the
    # SMEM layout/byte math is unchanged). Mirrors quack's gemm_sm100 fp32
    # handling.
    if kind == "tcgen05_grouped_rna":
        # RNA conversion consumes raw FP32 words after TMA completion. Keep
        # the descriptor in FP32: TMA rounding would change tie/NaN semantics.
        if (
            input_dtype != "cutlass.TFloat32"
            or cluster_m != 1
            or cluster_n != 1
            or plan.get("operand_transform") != "tf32_rna"
        ):
            raise exc.BackendUnsupported(
                "cute", "raw RNA descriptors require one-CTA TF32 MMA"
            )
        tma_internal_type_arg = ", internal_type=cutlass.Float32"
    elif kind == "tcgen05_grouped_tma_rn":
        if (
            input_dtype != "cutlass.TFloat32"
            or cluster_m != 1
            or cluster_n != 1
            or plan.get("operand_transform") != "tf32_tma_rn"
            or type(plan.get("converter_warps")) is not int
            or plan["converter_warps"] != 0
            or plan.get("scheduler_self_consumer") is not False
        ):
            raise exc.BackendUnsupported(
                "cute", "TF32 TMA RN requires its converter-free one-CTA schedule"
            )
        tma_internal_type_arg = ", internal_type=cutlass.TFloat32"
    else:
        tma_internal_type_arg = (
            ", internal_type=cutlass.TFloat32"
            if input_dtype == "cutlass.TFloat32"
            else ""
        )
    ab_stage_count = ctx.plan_int("ab_stage_count", 2)
    # Optional ``smem_swizzle_*`` overrides recorded by the device-side
    # codegen when the user opts into a non-default A/B SMEM atom
    # swizzle. When absent the wrapper emits the legacy
    # ``make_smem_layout_a/b`` calls. The no-override wrapper markers
    # are covered by the focused tcgen05 SMEM-swizzle codegen test.
    smem_swizzle_a_raw = plan.get("smem_swizzle_a")
    smem_swizzle_b_raw = plan.get("smem_swizzle_b")
    smem_swizzle_a: int | None = (
        int(smem_swizzle_a_raw) if isinstance(smem_swizzle_a_raw, int) else None
    )
    smem_swizzle_b: int | None = (
        int(smem_swizzle_b_raw) if isinstance(smem_swizzle_b_raw, int) else None
    )
    a_k_major = bool(plan.get("a_k_major", True))
    # K-major (column-major / K-contiguous) B. Absent on the MN-major
    # (row-major B) default path.
    b_k_major = bool(plan.get("b_k_major"))
    lhs_tma_order = ctx.plan_optional_order("lhs_tma_order")
    rhs_merge_k_dims = plan_optional_merge_k_dims(plan, "rhs_merge_k_dims")
    rhs_skip_dims: tuple[int, ...] = (
        (rhs_merge_k_dims[0],) if rhs_merge_k_dims is not None else ()
    )
    rhs_tma_order = ctx.plan_optional_order("rhs_tma_order", skip_dims=rhs_skip_dims)
    # A grouped B whose rows are a permuted view of the stored rows: every
    # mode of the row axis is a TensorMap dimension of its own, and a tile is
    # one box over them (no copy of the operand in the paired order).
    rhs_row_modes = ctx.plan_optional_row_modes("rhs_tma_row_modes")
    lhs_row_modes = ctx.plan_optional_row_modes("lhs_tma_row_modes")

    def row_modes_layout(
        idx: int, modes: tuple[tuple[int, int], ...], form: str
    ) -> str:
        """The layout of the grouped ``[group, row, k]`` argument ``idx`` with
        its rows as the modes of a view, in the form of its descriptor: the
        rows of one group (``"rows"``, placed per group on the device), of
        every group in one axis (``"groups"``: the groups are one more mode,
        the slowest) or of one group beside a group axis (``"rank3"``)."""
        extents = [str(extent) for extent, _ in modes]
        strides = [f"{step} * arg{idx}_stride1" for _, step in modes]
        if form == "groups":
            extents.append(f"arg{idx}_shape0")
            strides.append(f"arg{idx}_stride0")
        rows = f"({', '.join(extents)},)"
        row_strides = f"({', '.join(strides)},)"
        if form == "rank3":
            return (
                f"({rows}, arg{idx}_shape2, arg{idx}_shape0), "
                f"stride=({row_strides}, arg{idx}_stride2, arg{idx}_stride0)"
            )
        return f"({rows}, arg{idx}_shape2), stride=({row_strides}, arg{idx}_stride2)"

    # A physical operand that is a rank-1 buffer of rows: its descriptor
    # view is built from the plan's static geometry (dynamic TensorMaps
    # place it per group on device).
    lhs_tma_flat = ctx.plan_optional_flat_matrix("lhs_tma_flat")
    rhs_tma_flat = ctx.plan_optional_flat_matrix("rhs_tma_flat")
    if (lhs_tma_flat is not None and lhs_tma_order is not None) or (
        rhs_tma_flat is not None and rhs_tma_order is not None
    ):
        raise exc.BackendUnsupported(
            "cute", "a tcgen05 operand view is either permuted or a flat matrix"
        )
    rhs_rank3_grouped_nt = bool(plan.get("rhs_rank3_grouped_nt"))
    lhs_rank3_grouped_nt = bool(plan.get("lhs_rank3_grouped_nt"))
    shared_rhs = bool(plan.get("shared_rhs"))
    orientation = tcgen05_plan_orientation(plan)
    swapped_nm = orientation == "nm"
    dynamic_ab_tensormaps = bool(plan.get("dynamic_ab_tensormaps"))
    fixed_ab_tensormaps = bool(plan.get("fixed_ab_tensormaps"))
    full_allocation_a = bool(plan.get("full_allocation_a"))
    full_allocation_b = bool(plan.get("full_allocation_b"))
    full_allocation_b_rank3 = bool(plan.get("full_allocation_b_rank3"))
    fixed_grouped_b_rank3 = bool(plan.get("fixed_grouped_b_rank3"))
    if fixed_grouped_b_rank3 and not fixed_ab_tensormaps:
        raise exc.BackendUnsupported(
            "cute", "rank-3 immutable grouped B requires fixed A/B TensorMaps"
        )
    if fixed_ab_tensormaps and (not swapped_nm or dynamic_ab_tensormaps):
        raise exc.BackendUnsupported(
            "cute",
            "fixed full-allocation A/B TensorMaps require the N,M worklist "
            "orientation and cannot also be dynamic",
        )
    row_union_schedule = plan.get("row_union_schedule")
    row_profile = row_union_schedule_by_name(row_union_schedule)
    if row_union_schedule is not None and row_profile is None:
        raise exc.BackendUnsupported("cute", "unknown row-union physical descriptor")
    if row_profile is not None:
        row_union_ab_stages = plan.get("row_union_ab_stages", row_profile.ab_stages)
        if not row_union_ab_stages_supported(row_profile, row_union_ab_stages):
            raise exc.BackendUnsupported(
                "cute", "row-union physical descriptor ring depth"
            )
        row_profile = row_union_with_ab_stages(row_profile, row_union_ab_stages)
        expected = {
            "row_union_schedule": row_profile.name,
            "bm": row_profile.mma_m,
            "bn": row_profile.mma_n,
            "bk": row_profile.block_k,
            "orientation": "nm",
            "cluster_m": row_profile.cluster_m,
            "cluster_n": row_profile.cluster_n,
            "ab_stage_count": row_profile.ab_stages,
            "a_producer_partition": row_profile.producer_cluster,
            "lhs_tma_order": (1, 0),
            "rhs_tma_order": (0, 1),
            "input_dtype": "cutlass.BFloat16",
            "acc_dtype": "cutlass.Float32",
            "a_k_major": False,
            "b_k_major": True,
        }
        if any(plan.get(key) != value for key, value in expected.items()) or (
            dynamic_ab_tensormaps or fixed_ab_tensormaps or shared_rhs
        ):
            raise exc.BackendUnsupported(
                "cute", "row-union physical descriptor contract"
            )
    if swapped_nm and not (dynamic_ab_tensormaps or fixed_ab_tensormaps or row_profile):
        raise exc.BackendUnsupported(
            "cute",
            "tcgen05 N,M-oriented A/B TensorMaps require dynamic per-group or "
            "fixed full-allocation descriptors",
        )
    dynamic_ab_tensormap_rank2 = (
        dynamic_ab_tensormaps and tcgen05_grouped_dynamic_ab_tensormap_rank(plan) == 2
    )
    immutable_mn_profile = (
        not swapped_nm
        and dynamic_ab_tensormap_rank2
        and not lhs_rank3_grouped_nt
        and rhs_rank3_grouped_nt
        and a_k_major
        and (b_k_major or full_allocation_b_rank3)
        and not shared_rhs
        and (
            (
                cluster_m == 2
                and cluster_n in (1, 2)
                and bm in (128, 256)
                and bn in (128, 192, 224, 256)
            )
            or (
                cluster_m == 1
                and cluster_n == 1
                and bm in (64, 128)
                and bn in (128, 256)
            )
        )
        and plan.get("source_m_tile") == bm
        and plan.get("device_split_sizes") is True
        and plan.get("device_layout_kind") in ("offsets", "split_sizes")
    )
    if full_allocation_a and not (
        immutable_mn_profile
        or (
            swapped_nm
            and dynamic_ab_tensormap_rank2
            and lhs_rank3_grouped_nt
            and not shared_rhs
            and a_k_major
            and ((cluster_m == 1 and bm in (64, 128)) or (cluster_m == 2 and bm == 256))
            and cluster_n == 1
        )
    ):
        raise exc.BackendUnsupported(
            "cute", "full-allocation A requires a K-major grouped N,M input"
        )
    if full_allocation_b and not immutable_mn_profile:
        raise exc.BackendUnsupported(
            "cute", "immutable grouped physical B requires the device M,N profile"
        )
    if full_allocation_b_rank3 and not (full_allocation_b and immutable_mn_profile):
        raise exc.BackendUnsupported(
            "cute", "rank-3 immutable physical B requires its proved M,N input mode"
        )
    if shared_rhs and (
        not swapped_nm
        or not dynamic_ab_tensormap_rank2
        or lhs_rank3_grouped_nt
        or rhs_rank3_grouped_nt
        or fixed_ab_tensormaps
    ):
        raise exc.BackendUnsupported(
            "cute", "shared rank-2 RHS requires the N,M dynamic rank-2 worklist route"
        )
    kernel_args = [str(arg) for arg in cast("list[object]", plan["kernel_args"])]
    # ``a_cp_async``: the kernel's epilogue warps copy A with ``cp.async``
    # (``cute_mma``'s ``tcgen05_cp_async_a``; no TensorMap can address it), so
    # the wrapper builds B's TMA atom only.
    a_cp_async = bool(plan.get("a_cp_async"))
    b_cp_async = bool(plan.get("b_cp_async"))
    gather4_operand = plan.get("gather4_operand")
    if gather4_operand not in (None, "b"):
        raise exc.BackendUnsupported("cute", "invalid gather4_operand")
    # A members loop (or 1-CTA dual-B): one B atom per member tensor, each over
    # one member's (bm, member_bn) tile of the stacked MMA.
    member_idxs = cast("list[int] | None", plan.get("rhs_member_idxs"))
    # or one A atom per member tensor under one B (member-major tiles)
    lhs_member_idxs = cast("list[int] | None", plan.get("lhs_member_idxs"))
    # 2-CTA dual-B specialization (CTA 0 loads B0, CTA 1 loads B1 — 1 B copy/CTA).
    dual_b = bool(plan.get("dual_b"))
    grouped_dual_b = bool(plan.get("grouped_dual_b"))
    raw_slot_axis = plan.get("rhs_slot_axis")
    rhs_slot_axis: int | None = (
        int(cast("int", raw_slot_axis)) if raw_slot_axis is not None else None
    )
    rhs_slot_rank: int | None = (
        ctx.plan_int("rhs_slot_rank") if rhs_slot_axis is not None else None
    )
    # Unified operand-A / operand-B prologue TMA metadata.
    prologue_side = cast("str | None", plan.get("prologue_side"))
    prologue_raw_mode = cast("str", plan.get("prologue_raw_mode") or "inplace")
    prologue_raw_major = cast("str", plan.get("prologue_raw_major") or "k")
    prologue_raw_dtype = cast("str", plan.get("prologue_raw_dtype") or input_dtype)
    prologue_raw_arg_idx = (
        ctx.plan_int("prologue_raw_arg_idx") if prologue_side is not None else -1
    )
    prologue_raw_tma_order = cast(
        "list[int] | None", plan.get("prologue_raw_tma_order")
    )
    prologue_raw_merge_k_dims = plan_optional_merge_k_dims(
        plan, "prologue_raw_merge_k_dims"
    )
    prologue_b_raw_dtype = cast("str", plan.get("prologue_b_raw_dtype") or input_dtype)
    prologue_b_raw_arg_idx = (
        ctx.plan_int("prologue_b_raw_arg_idx") if prologue_side == "AB" else -1
    )
    prologue_b_raw_tma_order = cast(
        "list[int] | None", plan.get("prologue_b_raw_tma_order")
    )
    prologue_is_packed_int4 = bool(plan.get("prologue_is_packed_int4"))
    prologue_coop_n = int(cast("int", plan.get("prologue_coop_n") or 1))
    a_source_tmem = bool(plan.get("a_source_tmem"))
    prologue_side_2d = cast(
        "list[dict[str, object]]", plan.get("prologue_side_2d") or []
    )
    prologue_a_kvecs = cast(
        "list[dict[str, object]]", plan.get("prologue_a_kvecs") or []
    )
    a_tmem_tma_raw = (
        a_source_tmem
        and prologue_side == "A"
        and prologue_raw_mode in ("ldg", "compact_tma")
        and prologue_raw_major != "mn"
        and not prologue_is_packed_int4
    )
    a_tmem_mn8_raw = (
        a_source_tmem
        and prologue_side == "A"
        and prologue_raw_mode == "compact_tma"
        and prologue_raw_major == "mn"
        and prologue_raw_dtype in ("cutlass.Int8", "cutlass.Float8E4M3FN")
        and not prologue_is_packed_int4
    )
    a_tmem_i4_raw = (
        a_source_tmem
        and prologue_side == "A"
        and prologue_raw_mode == "compact_tma"
        and prologue_is_packed_int4
        and prologue_raw_major != "mn"
        and input_dtype == "cutlass.BFloat16"
    )
    a_no_tma = a_cp_async or (
        prologue_side == "A"
        and prologue_raw_mode in ("ldg", "row_gather")
        and not a_tmem_tma_raw
    )
    b_no_tma = prologue_side == "B" and prologue_raw_mode in ("ldg", "row_gather")
    tma_atom_b2 = ""
    tma_tensor_b2 = ""
    rhs2_idx: int | None = None
    n_extra_args = 2 * len(prologue_side_2d) + 2 * len(prologue_a_kvecs)
    base_kernel_args = (
        kernel_args[: len(kernel_args) - n_extra_args] if n_extra_args else kernel_args
    )
    # Sequential K-parts (``tcgen05/k_parts.py``): one full-tile A atom and one
    # full-tile B atom per K-part, all sharing the same (sA, sB) ring.
    k_parts = bool(plan.get("k_parts"))
    if k_parts:
        if (
            lhs_member_idxs is None
            or member_idxs is None
            or len(lhs_member_idxs) != len(member_idxs)
            or len(lhs_member_idxs) < 2
            or a_cp_async
            or swapped_nm
            or row_profile is not None
            or len(kernel_args) != 4 * len(lhs_member_idxs)
        ):
            raise exc.BackendUnsupported(
                "cute",
                "k-parts descriptors require matching A/B part lists on the plain TMA plan",
            )
        tma_atom_a, tma_tensor_a = kernel_args[0], kernel_args[1]
        tma_atom_b, tma_tensor_b = (
            kernel_args[2 * len(lhs_member_idxs)],
            kernel_args[2 * len(lhs_member_idxs) + 1],
        )
    elif member_idxs is not None:
        if (
            a_no_tma
            or swapped_nm
            or row_profile is not None
            or len(base_kernel_args) != 2 + 2 * len(member_idxs)
        ):
            raise exc.BackendUnsupported(
                "cute", "member B descriptors require the plain M,N A/B TMA plan"
            )
        tma_atom_a, tma_tensor_a = base_kernel_args[:2]
        tma_atom_b, tma_tensor_b = base_kernel_args[2:4]
    elif lhs_member_idxs is not None:
        if (
            a_no_tma
            or swapped_nm
            or row_profile is not None
            or len(base_kernel_args) != 2 + 2 * len(lhs_member_idxs)
        ):
            raise exc.BackendUnsupported(
                "cute", "member A descriptors require the plain M,N A/B TMA plan"
            )
        tma_atom_a, tma_tensor_a = base_kernel_args[:2]
        tma_atom_b, tma_tensor_b = base_kernel_args[-2:]
    elif a_no_tma:
        assert len(base_kernel_args) == 2
        tma_atom_b, tma_tensor_b = base_kernel_args
        tma_atom_a, tma_tensor_a = f"{tma_atom_b}_cpa", ""
    elif b_cp_async:
        assert len(kernel_args) == 2
        tma_atom_a, tma_tensor_a = kernel_args
        tma_atom_b, tma_tensor_b = f"{tma_atom_a}_cpb", ""
    elif b_no_tma:
        assert len(base_kernel_args) == 2
        tma_atom_a, tma_tensor_a = base_kernel_args
        tma_atom_b, tma_tensor_b = f"{tma_atom_a}_notma_b", ""
    elif dual_b:
        assert len(base_kernel_args) == 6
        (
            tma_atom_a,
            tma_tensor_a,
            tma_atom_b,
            tma_tensor_b,
            tma_atom_b2,
            tma_tensor_b2,
        ) = base_kernel_args
        rhs2_idx = None if rhs_slot_axis is not None else ctx.plan_int("rhs2_idx")
    else:
        assert len(base_kernel_args) == 4
        tma_atom_a, tma_tensor_a, tma_atom_b, tma_tensor_b = base_kernel_args
    _refuse_layouts_off_their_tensor_maps(ctx)

    # CtaGroup.TWO is selected when ``cluster_m == 2 and bm == 256`` —
    # the V=2 path. ``cluster_n`` extends the cluster along the N axis
    # but does not change the V dimension. Cycle 26's
    # ``cluster_m * cluster_n == 2`` test happened to work for
    # cluster_m=2 cluster_n=1 but rejects the canonical Quack-best
    # cluster_m=2 cluster_n=2 4-CTA cluster (product=4). Use
    # ``cluster_m == 2`` directly so cluster_n=2 keeps CtaGroup.TWO.
    #
    # The bm=128 CtaGroup.TWO family (fp8 small-grid) cannot be derived from
    # ``bm == 256`` here, so the device codegen records the resolved decision
    # on the plan as ``use_2cta_instrs``. Honor it when present; fall back to
    # the legacy bm==256 derivation for golden-stable older plans.
    plan_use_2cta = plan.get("use_2cta_instrs")
    if plan_use_2cta is not None:
        assert isinstance(plan_use_2cta, bool)
        use_2cta_instrs = plan_use_2cta
    else:
        use_2cta_instrs = cluster_m == 2 and bm == 256
    cta_group = (
        "cute.nvgpu.tcgen05.CtaGroup.TWO"
        if use_2cta_instrs
        else "cute.nvgpu.tcgen05.CtaGroup.ONE"
    )
    cluster_shape = repr(tcgen05_physical_cluster(plan))
    # The cluster's lanes multicast A along N; along M (``cluster_axis``)
    # they multicast B, and A's atom is a pair's.
    a_multicast = cluster_n > 1 and plan.get("cluster_axis") != "m"
    tiled_mma = f"{tma_atom_a}_tiled_mma"
    cluster_layout_vmnk = f"{tma_atom_a}_cluster_layout_vmnk"
    smem_a_layout = f"{tma_atom_a}_smem_layout"
    smem_b_layout = f"{tma_atom_b}_smem_layout"
    lhs_hier_k_view = plan.get("lhs_hier_k_view")
    lhs_flat_view = plan.get("lhs_flat_view")
    lhs_tma = f"{tma_atom_a}_lhs_tma"
    lhs_tma_arg = (
        lhs_tma
        if (
            dynamic_ab_tensormaps
            or fixed_ab_tensormaps
            or swapped_nm
            or lhs_tma_order is not None
            or lhs_tma_flat is not None
            or lhs_hier_k_view is not None
            or lhs_flat_view is not None
        )
        else f"arg{lhs_idx}"
    )
    rhs_tma = f"{tma_atom_b}_rhs_tma"
    if swapped_nm:
        if not (lhs_rank3_grouped_nt or shared_rhs or row_profile):
            raise exc.BackendUnsupported(
                "cute",
                "tcgen05 N,M-oriented A/B TensorMaps require grouped rank-3 logical A",
            )
        if shared_rhs or row_profile is not None:
            # Physical A is the one shared logical B[K,N]. Its immutable
            # rank-2 descriptor is reused for every group; only the packed
            # logical A and output descriptors require per-group updates.
            lhs_tma_layout = (
                f"(arg{lhs_idx}_shape1, arg{lhs_idx}_shape0), "
                f"stride=(arg{lhs_idx}_stride1, arg{lhs_idx}_stride0)"
            )
        elif lhs_row_modes is not None:
            # The weights' rows are the modes of a view in every descriptor
            # form: immutable over all groups or rewritten per group.
            lhs_tma_layout = row_modes_layout(
                lhs_idx,
                lhs_row_modes,
                (
                    ("rank3" if fixed_grouped_b_rank3 else "groups")
                    if fixed_ab_tensormaps or full_allocation_a
                    else ("rows" if dynamic_ab_tensormap_rank2 else "rank3")
                ),
            )
        elif fixed_ab_tensormaps or full_allocation_a:
            if fixed_grouped_b_rank3:
                lhs_tma_layout = (
                    f"(arg{lhs_idx}_shape1, arg{lhs_idx}_shape2, "
                    f"arg{lhs_idx}_shape0), "
                    f"stride=(arg{lhs_idx}_stride1, arg{lhs_idx}_stride2, "
                    f"arg{lhs_idx}_stride0)"
                )
            else:
                # K-major grouped B can flatten to one immutable [G*N,K]
                # allocation. Device coordinates add the group base.
                lhs_tma_layout = (
                    f"(arg{lhs_idx}_shape0 * arg{lhs_idx}_shape1, "
                    f"arg{lhs_idx}_shape2), stride=(arg{lhs_idx}_stride1, "
                    f"arg{lhs_idx}_stride2)"
                )
        elif dynamic_ab_tensormap_rank2:
            lhs_tma_layout = (
                f"(arg{lhs_idx}_shape1, arg{lhs_idx}_shape2), "
                f"stride=(arg{lhs_idx}_stride1, arg{lhs_idx}_stride2)"
            )
        else:
            lhs_tma_layout = (
                f"(arg{lhs_idx}_shape1, arg{lhs_idx}_shape2, "
                f"arg{lhs_idx}_shape0), "
                f"stride=(arg{lhs_idx}_stride1, arg{lhs_idx}_stride2, "
                f"arg{lhs_idx}_stride0)"
            )
        if (
            fixed_ab_tensormaps
            or dynamic_ab_tensormap_rank2
            or not dynamic_ab_tensormaps
        ):
            rhs_tma_layout = (
                f"(arg{rhs_idx}_shape0, arg{rhs_idx}_shape1), "
                f"stride=(arg{rhs_idx}_stride0, arg{rhs_idx}_stride1)"
            )
        else:
            rhs_tma_layout = (
                f"(arg{rhs_idx}_shape0, arg{rhs_idx}_shape1, 1), "
                f"stride=(arg{rhs_idx}_stride0, arg{rhs_idx}_stride1, 0)"
            )
        if ctx.descriptors is not None:
            rhs_tma_layout = ctx.descriptors.layout(f"arg{rhs_idx}")
        lhs_tma_setup = (
            (
                f"    {lhs_tma} = cute.make_tensor("
                f"arg{lhs_idx}.iterator, "
                f"layout=cute.make_layout({lhs_tma_layout}))"
            ),
        )
        rhs_tma_setup = (
            (
                f"    {rhs_tma} = cute.make_tensor("
                f"arg{rhs_idx}.iterator, "
                f"layout=cute.make_layout({rhs_tma_layout}))"
            ),
        )
    else:
        rhs_physical_n = f"arg{rhs_idx}_shape1"
        if full_allocation_b and not full_allocation_b_rank3:
            rhs_physical_n = f"arg{rhs_idx}_shape0 * arg{rhs_idx}_shape1"
        lhs_tma_setup = (
            (
                (
                    f"    {lhs_tma} = cute.make_tensor("
                    f"arg{lhs_idx}.iterator, "
                    "layout=cute.make_layout("
                    + (
                        f"(arg{lhs_idx}_shape0, arg{lhs_idx}_shape1), "
                        f"stride=(arg{lhs_idx}_stride0, arg{lhs_idx}_stride1)))"
                        if dynamic_ab_tensormap_rank2
                        else (
                            f"(arg{lhs_idx}_shape0, arg{lhs_idx}_shape1, 1), "
                            f"stride=(arg{lhs_idx}_stride0, "
                            f"arg{lhs_idx}_stride1, 0)))"
                        )
                    )
                ),
            )
            if dynamic_ab_tensormaps
            else ()
        )
        rhs_tma_setup = (
            (
                f"    {rhs_tma} = cute.make_tensor("
                f"arg{rhs_idx}.iterator, "
                "layout=cute.make_layout("
                + (
                    # The weights' rows as the modes of a view, in the form
                    # of their descriptor.
                    row_modes_layout(
                        rhs_idx,
                        rhs_row_modes,
                        (
                            ("groups" if full_allocation_b else "rows")
                            if dynamic_ab_tensormap_rank2
                            and not full_allocation_b_rank3
                            else "rank3"
                        ),
                    )
                    + "))"
                    if rhs_row_modes is not None
                    else f"({rhs_physical_n}, arg{rhs_idx}_shape2), "
                    f"stride=(arg{rhs_idx}_stride1, arg{rhs_idx}_stride2)))"
                    if dynamic_ab_tensormap_rank2 and not full_allocation_b_rank3
                    else (
                        f"(arg{rhs_idx}_shape1, arg{rhs_idx}_shape2, "
                        f"arg{rhs_idx}_shape0), "
                        f"stride=(arg{rhs_idx}_stride1, arg{rhs_idx}_stride2, "
                        f"arg{rhs_idx}_stride0)))"
                    )
                )
                if rhs_rank3_grouped_nt
                else f"    {rhs_tma} = cute.make_tensor("
                f"arg{rhs_idx}.iterator, "
                "layout=cute.make_layout("
                f"(arg{rhs_idx}_shape1, arg{rhs_idx}_shape0), "
                f"stride=(arg{rhs_idx}_stride1, arg{rhs_idx}_stride0)))"
            ),
        )
    smem_a_layout_expr = tcgen05_smem_layout_expr(
        tiled_mma=tiled_mma,
        bm=bm,
        bn=bn,
        bk=bk,
        dtype_str=(prologue_raw_dtype if a_tmem_tma_raw else input_dtype),
        num_stages=ab_stage_count,
        operand="a",
        swizzle_override=smem_swizzle_a,
        k_major=a_k_major,
    )
    smem_b_layout_expr = tcgen05_smem_layout_expr(
        tiled_mma=tiled_mma,
        bm=bm,
        bn=bn,
        bk=bk,
        dtype_str=input_dtype,
        num_stages=ab_stage_count,
        operand="b",
        swizzle_override=smem_swizzle_b,
        k_major=b_k_major,
    )

    def _append_hier_k_view(target: str, arg_idx: int, view: dict[str, object]) -> None:
        mn_sz = int(cast("int", view["mn_size"]))
        k_in = int(cast("int", view["k_in"]))
        k_out = int(cast("int", view["k_out"]))
        mn_d = int(cast("int", view["mn_dim"]))
        kin_d = int(cast("int", view["k_in_dim"]))
        kout_d = int(cast("int", view["k_out_dim"]))
        b_sz = view.get("batch_size")
        b_d = view.get("batch_dim")
        has_batch = isinstance(b_sz, int) and isinstance(b_d, int)
        s_mn = f"arg{arg_idx}_stride{mn_d}"
        s_kin = f"arg{arg_idx}_stride{kin_d}"
        s_kout = f"arg{arg_idx}_stride{kout_d}"
        if bool(view.get("padded")):
            if has_batch:
                shape_expr = f"({mn_sz}, {k_in}, ({k_out}, {b_sz}))"
                stride_expr = f"({s_mn}, {s_kin}, ({s_kout}, arg{arg_idx}_stride{b_d}))"
            else:
                shape_expr = f"({mn_sz}, {k_in}, {k_out})"
                stride_expr = f"({s_mn}, {s_kin}, {s_kout})"
        elif has_batch:
            shape_expr = f"({mn_sz}, ({k_in}, {k_out}), {b_sz})"
            stride_expr = f"({s_mn}, ({s_kin}, {s_kout}), arg{arg_idx}_stride{b_d})"
        else:
            shape_expr = f"({mn_sz}, ({k_in}, {k_out}))"
            stride_expr = f"({s_mn}, ({s_kin}, {s_kout}))"
        ctx.body.append(
            f"    {target} = cute.make_tensor(arg{arg_idx}.iterator, "
            f"layout=cute.make_layout({shape_expr}, stride={stride_expr}))"
        )

    if isinstance(lhs_hier_k_view, dict):
        _append_hier_k_view(lhs_tma, lhs_idx, lhs_hier_k_view)
    rhs_hier_k_view = plan.get("rhs_hier_k_view")
    if isinstance(rhs_hier_k_view, dict):
        _append_hier_k_view(rhs_tma, rhs_idx, rhs_hier_k_view)
    if isinstance(lhs_flat_view, dict):
        lshape = cast("list[int]", lhs_flat_view["shape"])
        lsdims = cast("list[int]", lhs_flat_view["stride_dims"])
        ctx.body.append(
            f"    {lhs_tma} = cute.make_tensor(arg{lhs_idx}.iterator, "
            f"layout=cute.make_layout(({lshape[0]}, {lshape[1]}), "
            f"stride=(arg{lhs_idx}_stride{lsdims[0]}, arg{lhs_idx}_stride{lsdims[1]})))"
        )
    rhs_flat_view = plan.get("rhs_flat_view")
    if isinstance(rhs_flat_view, dict):
        rshape = cast("list[int]", rhs_flat_view["shape"])
        rsdims = cast("list[int]", rhs_flat_view["stride_dims"])
        ctx.body.append(
            f"    {rhs_tma} = cute.make_tensor(arg{rhs_idx}.iterator, "
            f"layout=cute.make_layout(({rshape[0]}, {rshape[1]}), "
            f"stride=(arg{rhs_idx}_stride{rsdims[0]}, arg{rhs_idx}_stride{rsdims[1]})))"
        )
    if (
        lhs_tma_order is not None
        and lhs_member_idxs is None
        and prologue_side not in ("A", "AB")
        and lhs_hier_k_view is None
        and lhs_flat_view is None
    ):
        ctx.append_permuted_cute_tensor_view(lhs_tma, lhs_idx, lhs_tma_order)
    if (
        rhs_tma_order is not None
        and member_idxs is None
        and rhs_slot_axis is None
        and rhs_flat_view is None
        and prologue_side not in ("B", "AB")
        and rhs_hier_k_view is None
    ):
        ctx.append_permuted_cute_tensor_view(
            rhs_tma, rhs_idx, rhs_tma_order, merge_k_dims=rhs_merge_k_dims
        )
    rhs2_tma = f"{tma_atom_b2}_rhs_tma" if dual_b else ""
    rhs2_tma_setup_lines: tuple[str, ...] = ()
    if dual_b and rhs_slot_axis is not None:
        assert rhs_slot_rank is not None
        # 2-slot RHS view (rank 3 [2, J, K]/[J, 2, K] or rank 4
        # [H, 2, J, K]/[H, J, 2, K]): expose slot 0 and slot 1 as two
        # TensorMap views over the single tensor argument.
        rhs_tma_setup = (
            _rhs_slot_view_line(
                rhs_tma, rhs_idx, 0, slot_axis=rhs_slot_axis, rank=rhs_slot_rank
            ),
        )
        rhs2_tma_setup_lines = (
            _rhs_slot_view_line(
                rhs2_tma, rhs_idx, 1, slot_axis=rhs_slot_axis, rank=rhs_slot_rank
            ),
        )
    elif dual_b:
        assert rhs2_idx is not None
        if rhs_tma_order is not None:
            ctx.append_permuted_cute_tensor_view(rhs2_tma, rhs2_idx, rhs_tma_order)
        else:
            rhs2_tma_setup_lines = (
                (
                    f"    {rhs2_tma} = cute.make_tensor("
                    f"arg{rhs2_idx}.iterator, "
                    "layout=cute.make_layout("
                    f"(arg{rhs2_idx}_shape1, arg{rhs2_idx}_shape0), "
                    f"stride=(arg{rhs2_idx}_stride1, arg{rhs2_idx}_stride0)))"
                ),
            )
    lhs_shifted_tma_setup: tuple[str, ...] = ()
    if prologue_side == "A" and prologue_raw_mode == "tma_shifted":
        tma_shift_rg = ctx.plan_int("prologue_tma_row_group")
        tma_shift_base = ctx.plan_int("prologue_tma_base_shift")
        if tma_shift_rg == 1:
            lhs_shifted_tma_setup = (
                (
                    f"    {lhs_tma} = cute.make_tensor("
                    f"cute.make_ptr({input_dtype}, "
                    f"arg{lhs_idx}.iterator.toint() - cutlass.Int64({2 * tma_shift_base}), "
                    "cute.AddressSpace.gmem, assumed_align=16), "
                    f"layout=cute.make_layout((arg{lhs_idx}_shape0, "
                    f"arg{lhs_idx}_shape1 + {tma_shift_base}), "
                    f"stride=(arg{lhs_idx}_stride0, arg{lhs_idx}_stride1)))"
                ),
            )
        else:
            lhs_shifted_tma_setup = (
                (
                    f"    {lhs_tma} = cute.make_tensor(arg{lhs_idx}.iterator, "
                    f"layout=cute.make_layout((arg{lhs_idx}_shape0 // {tma_shift_rg}, "
                    f"arg{lhs_idx}_shape1 * {tma_shift_rg}), "
                    f"stride=(arg{lhs_idx}_shape1 * {tma_shift_rg}, 1)))"
                ),
            )
    if lhs_tma_flat is not None:
        ctx.append_flat_matrix_view(lhs_tma, lhs_idx, lhs_tma_flat)
    if rhs_tma_flat is not None and rhs_flat_view is None:
        ctx.append_flat_matrix_view(rhs_tma, rhs_idx, rhs_tma_flat)
    lhs_tma_setup_lines = (
        ()
        if (
            lhs_tma_order is not None
            or lhs_tma_flat is not None
            or lhs_hier_k_view is not None
            or lhs_flat_view is not None
            or a_cp_async
        )
        else lhs_tma_setup
    )
    rhs_tma_setup_lines = (
        ()
        if member_idxs is not None
        or (rhs_tma_order is not None and rhs_slot_axis is None)
        or rhs_tma_flat is not None
        or rhs_flat_view is not None
        or b_cp_async
        or gather4_operand == "b"
        or rhs_hier_k_view is not None
        else rhs_tma_setup
    )
    ctx.body.extend(
        (
            (
                f"    {tiled_mma} = cutlass.utils.blackwell_helpers.make_trivial_tiled_mma("
                f"{input_dtype}, "
                f"{input_dtype}, "
                + (
                    "cute.nvgpu.OperandMajorMode.K, "
                    if a_k_major
                    else "cute.nvgpu.OperandMajorMode.MN, "
                )
                + (
                    "cute.nvgpu.OperandMajorMode.K, "
                    if b_k_major
                    else "cute.nvgpu.OperandMajorMode.MN, "
                )
                + f"{acc_dtype}, "
                f"{cta_group}, "
                f"({bm}, {bn}), "
                + (
                    "cute.nvgpu.tcgen05.OperandSource.TMEM)"
                    if a_source_tmem
                    else "cute.nvgpu.tcgen05.OperandSource.SMEM)"
                )
            ),
            (
                f"    {cluster_layout_vmnk} = cute.tiled_divide("
                f"cute.make_layout({cluster_shape}), ({tiled_mma}.thr_id.shape,))"
            ),
            f"    {smem_a_layout} = {smem_a_layout_expr}",
            f"    {smem_b_layout} = {smem_b_layout_expr}",
            *(() if prologue_side in ("A", "AB") else lhs_tma_setup_lines),
            *(() if prologue_side in ("B", "AB") else rhs_tma_setup_lines),
            *rhs2_tma_setup_lines,
        )
    )
    # ``make_tiled_tma_atom_A`` vs ``_B`` asymmetry:
    # - ``_B`` always passes ``cluster_layout_vmnk.shape`` as
    #   its trailing arg (CuTe's signature for B requires the
    #   cluster shape; the cluster_m=1 cluster_n=1 case still
    #   passes the 1x1x1 shape harmlessly).
    # - ``_A`` only adds the same trailing arg when
    #   ``cluster_n > 1``. For the validated cluster_n=1
    #   paths, A's atom is constructed without the cluster
    #   shape while B still receives it. The asymmetry is
    #   intentional: A only needs the cluster shape when N
    #   multicast is active (cluster_n>1). The cluster_n=1
    #   form is pinned by
    #   ``test_tcgen05_role_local_monolithic_codegen_markers``.
    coop_slice_layout = ""
    coop_slice_lines: tuple[str, ...] = ()
    if prologue_side == "A" and prologue_coop_n > 1:
        coop_slice_layout = f"{tma_atom_a}_coop_slice_layout"
        cta_m_half = (bm // 2 if use_2cta_instrs else bm) // prologue_coop_n
        coop_slice_lines = (
            (
                f"    {coop_slice_layout} = cute.make_composed_layout("
                f"cute.make_swizzle(3, 4, 3), 0, "
                f"cute.make_layout(({cta_m_half}, {bk}), stride=({bk}, 1)))"
            ),
        )
    prologue_bk_raw = bk // 2 if prologue_is_packed_int4 else bk
    tmem_a_mcast_vmnk = (
        cluster_layout_vmnk
        if (a_source_tmem or bool(plan.get("a_side_k_mcast_n"))) and cluster_n > 1
        else ""
    )
    a_tma_lines: tuple[str, ...]
    if a_no_tma or lhs_member_idxs is not None:
        a_tma_lines = coop_slice_lines
    elif prologue_side in ("A", "AB"):
        a_tma_lines = (
            *(lhs_shifted_tma_setup if prologue_raw_mode == "tma_shifted" else ()),
            *coop_slice_lines,
            *_build_prologue_tma_lines(
                atom_name=tma_atom_a,
                tensor_name=tma_tensor_a,
                arg_idx=prologue_raw_arg_idx,
                side="A",
                mode=("inplace" if a_tmem_tma_raw else prologue_raw_mode),
                raw_dtype=prologue_raw_dtype,
                tma_order=prologue_raw_tma_order,
                mn_major=(prologue_raw_major == "mn"),
                bm=bm,
                bn=bn,
                bk=bk,
                bk_raw=prologue_bk_raw,
                use_2cta_instrs=use_2cta_instrs,
                tiled_mma=tiled_mma,
                smem_layout=smem_a_layout,
                b_stage_select=False,
                tma_internal_type_arg=tma_internal_type_arg,
                coop_n=prologue_coop_n,
                coop_slice_layout=coop_slice_layout,
                merge_k_dims=prologue_raw_merge_k_dims,
                src_override=(lhs_tma if prologue_raw_mode == "tma_shifted" else ""),
                tmem_a_mcast_cluster_vmnk=tmem_a_mcast_vmnk,
                sw128_mn8=a_tmem_mn8_raw,
                mcast_compact=a_tmem_i4_raw,
            ),
        )
    else:
        a_tma_lines = (
            f"    {tma_atom_a}, {tma_tensor_a} = cute.nvgpu.make_tiled_tma_atom_A("
            "cutlass.utils.blackwell_helpers.cluster_shape_to_tma_atom_A("
            f"{cluster_shape}, {tiled_mma}.thr_id), "
            f"{lhs_tma_arg}, "
            f"cute.slice_({smem_a_layout}, (None, None, None, 0)), "
            f"({bm}, {bn}, {bk}), {tiled_mma}"
            + (
                f", cute.tiled_divide(cute.make_layout({row_profile.producer_cluster!r}), ({tiled_mma}.thr_id.shape,)).shape"
                if row_profile is not None
                else f", {cluster_layout_vmnk}.shape"
                if a_multicast
                else ""
            )
            + tma_internal_type_arg
            + ")",
        )
    b_tma_lines: tuple[str, ...]
    if member_idxs is not None or b_no_tma or b_cp_async:
        b_tma_lines = ()
    elif gather4_operand == "b":
        b_tma_lines = (
            (
                f"    {tma_atom_b} = _helion_tc_gprod.make_gather4_atom("
                f"arg{rhs_idx}, 64, {smem_b_layout}.inner)"
            ),
            f"    {tma_tensor_b} = arg{rhs_idx}",
        )
    elif prologue_side in ("B", "AB"):
        b_tma_lines = _build_prologue_tma_lines(
            atom_name=tma_atom_b,
            tensor_name=tma_tensor_b,
            arg_idx=(
                prologue_b_raw_arg_idx
                if prologue_side == "AB"
                else prologue_raw_arg_idx
            ),
            side="B",
            mode="inplace" if prologue_side == "AB" else prologue_raw_mode,
            raw_dtype=(
                prologue_b_raw_dtype if prologue_side == "AB" else prologue_raw_dtype
            ),
            tma_order=(
                prologue_b_raw_tma_order
                if prologue_side == "AB"
                else prologue_raw_tma_order
            ),
            mn_major=(False if prologue_side == "AB" else prologue_raw_major == "mn"),
            bm=bm,
            bn=bn,
            bk=bk,
            bk_raw=bk if prologue_side == "AB" else prologue_bk_raw,
            use_2cta_instrs=use_2cta_instrs,
            tiled_mma=tiled_mma,
            smem_layout=smem_b_layout,
            b_stage_select=bool(plan.get("b_stage_select")),
            tma_internal_type_arg=tma_internal_type_arg,
        )
    elif grouped_dual_b:
        b_tma_lines = (
            (
                f"    {tma_atom_b}_sub_mma = "
                "cutlass.utils.blackwell_helpers.make_trivial_tiled_mma("
                f"{input_dtype}, {input_dtype}, "
                + (
                    "cute.nvgpu.OperandMajorMode.K, "
                    if a_k_major
                    else "cute.nvgpu.OperandMajorMode.MN, "
                )
                + (
                    "cute.nvgpu.OperandMajorMode.K, "
                    if b_k_major
                    else "cute.nvgpu.OperandMajorMode.MN, "
                )
                + f"{acc_dtype}, cute.nvgpu.tcgen05.CtaGroup.ONE, "
                f"({bm // 2 if cluster_m == 2 else bm}, {bn // 2}), "
                "cute.nvgpu.tcgen05.OperandSource.SMEM)"
            ),
            *(
                (
                    (
                        f"    {tma_atom_b}_smem_half = "
                        "cutlass.utils.blackwell_helpers.make_smem_layout_b("
                        f"{tma_atom_b}_sub_mma, "
                        f"({bm}, {bn // 2}, {bk}), "
                        f"{input_dtype}, 1, is_k_major={b_k_major})"
                    ),
                )
                if cluster_m == 1
                else ()
            ),
            (
                f"    {tma_atom_b}, {tma_tensor_b} = cute.nvgpu.make_tiled_tma_atom_B("
                "cutlass.utils.blackwell_helpers.cluster_shape_to_tma_atom_B("
                f"{cluster_shape}, {tiled_mma}.thr_id), "
                f"{rhs_tma}, "
                + (
                    f"cute.slice_({tma_atom_b}_smem_half, (None, None, None, 0))"
                    if cluster_m == 1
                    else tcgen05_smem_stage_expr(
                        smem_b_layout,
                        select=bool(plan.get("b_stage_select")),
                    )
                )
                + f", ({bm // 2 if cluster_m == 2 else bm}, {bn // 2}, {bk}), "
                f"{tma_atom_b}_sub_mma, (1, 1, 1, 1){tma_internal_type_arg})"
            ),
        )
    elif dual_b:
        b_tma_lines = (
            (
                f"    {tma_atom_b}_sub_mma = "
                "cutlass.utils.blackwell_helpers.make_trivial_tiled_mma("
                f"{input_dtype}, {input_dtype}, "
                + (
                    "cute.nvgpu.OperandMajorMode.K, "
                    if a_k_major
                    else "cute.nvgpu.OperandMajorMode.MN, "
                )
                + (
                    "cute.nvgpu.OperandMajorMode.K, "
                    if b_k_major
                    else "cute.nvgpu.OperandMajorMode.MN, "
                )
                + f"{acc_dtype}, cute.nvgpu.tcgen05.CtaGroup.ONE, "
                f"({bm // 2}, {bn // 2}), "
                "cute.nvgpu.tcgen05.OperandSource.SMEM)"
            ),
            *(
                (
                    f"    {atom_name}, {tensor_name} = cute.nvgpu.make_tiled_tma_atom_B("
                    "cutlass.utils.blackwell_helpers.cluster_shape_to_tma_atom_B("
                    f"{cluster_shape}, {tiled_mma}.thr_id), "
                    f"{rhs_expr}, "
                    + tcgen05_smem_stage_expr(
                        smem_b_layout,
                        select=bool(plan.get("b_stage_select")),
                    )
                    + f", ({bm // 2}, {bn // 2}, {bk}), "
                    f"{tma_atom_b}_sub_mma, (1, 1, 1, 1){tma_internal_type_arg})"
                )
                for atom_name, tensor_name, rhs_expr in (
                    (tma_atom_b, tma_tensor_b, rhs_tma),
                    (tma_atom_b2, tma_tensor_b2, rhs2_tma),
                )
            ),
        )
    else:
        b_tma_lines = (
            f"    {tma_atom_b}, {tma_tensor_b} = cute.nvgpu.make_tiled_tma_atom_B("
            "cutlass.utils.blackwell_helpers.cluster_shape_to_tma_atom_B("
            f"{cluster_shape}, {tiled_mma}.thr_id), "
            f"{rhs_tma}, "
            + tcgen05_smem_stage_expr(
                smem_b_layout,
                select=row_profile is not None or bool(plan.get("b_stage_select")),
            )
            + ", "
            + f"({bm}, {bn}, {bk}), {tiled_mma}, {cluster_layout_vmnk}.shape"
            f"{tma_internal_type_arg})",
        )
    side_tma_lines: list[str] = []
    if prologue_side is not None:
        for s_entry in prologue_side_2d:
            entry_side = str(s_entry.get("side") or prologue_side)
            side_tma_lines.extend(
                _build_prologue_tma_lines(
                    atom_name=str(s_entry["atom_name"]),
                    tensor_name=str(s_entry["tensor_name"]),
                    arg_idx=int(cast("int", s_entry["arg_idx"])),
                    side=entry_side,
                    mode=str(s_entry["mode"]),
                    raw_dtype=str(s_entry["raw_dtype"]),
                    tma_order=cast("list[int] | None", s_entry.get("tma_order")),
                    mn_major=bool(s_entry.get("mn_major")),
                    bm=bm,
                    bn=bn,
                    bk=bk,
                    bk_raw=bk,
                    use_2cta_instrs=use_2cta_instrs,
                    tiled_mma=tiled_mma,
                    smem_layout=smem_a_layout if entry_side == "A" else smem_b_layout,
                    b_stage_select=bool(plan.get("b_stage_select")),
                    tma_internal_type_arg=tma_internal_type_arg,
                    coop_n=prologue_coop_n if entry_side == "A" else 1,
                    coop_slice_layout=coop_slice_layout,
                    tmem_a_mcast_cluster_vmnk=(
                        tmem_a_mcast_vmnk if prologue_side == "A" else ""
                    ),
                )
            )
        if prologue_a_kvecs:
            if not a_source_tmem or prologue_side != "A":
                raise exc.BackendUnsupported(
                    "cute",
                    "TMA-staged prologue k-vectors require TMEM-A (a_source_tmem)",
                )
            for kv_entry in prologue_a_kvecs:
                kv_atom = str(kv_entry["atom_name"])
                kv_tensor = str(kv_entry["tensor_name"])
                kv_idx = int(cast("int", kv_entry["arg_idx"]))
                side_tma_lines.append(
                    f"    {kv_atom}, {kv_tensor} = "
                    "cute.nvgpu.cpasync.make_tiled_tma_atom("
                    "cute.nvgpu.cpasync.CopyBulkTensorTileG2SOp(), "
                    f"cute.make_tensor(arg{kv_idx}.iterator, "
                    f"cute.make_layout((arg{kv_idx}.shape[0], cutlass.Int32(1)), "
                    f"stride=(1, {bk}))), "
                    f"cute.make_layout(({bk}, 1)), ({bk}, 1))"
                )
    ctx.body.extend((*a_tma_lines, *b_tma_lines, *side_tma_lines))
    if lhs_tma_flat is not None:
        ctx.append_flat_matrix_coordinates(tma_tensor_a, lhs_tma_flat)
    if rhs_tma_flat is not None:
        ctx.append_flat_matrix_coordinates(tma_tensor_b, rhs_tma_flat)
    if k_parts:
        assert lhs_member_idxs is not None and member_idxs is not None
        part_count = len(lhs_member_idxs)
        for p, idx in enumerate(lhs_member_idxs):
            atom, tensor = kernel_args[2 * p], kernel_args[2 * p + 1]
            lhs = f"arg{idx}"
            if lhs_tma_order is not None:
                lhs = f"{atom}_lhs_tma"
                ctx.append_permuted_cute_tensor_view(lhs, idx, lhs_tma_order)
            ctx.body.append(
                f"    {atom}, {tensor} = cute.nvgpu.make_tiled_tma_atom_A("
                "cutlass.utils.blackwell_helpers.cluster_shape_to_tma_atom_A("
                f"{cluster_shape}, {tiled_mma}.thr_id), {lhs}, "
                f"cute.slice_({smem_a_layout}, (None, None, None, 0)), "
                f"({bm}, {bn}, {bk}), {tiled_mma}"
                + (f", {cluster_layout_vmnk}.shape" if a_multicast else "")
                + f"{tma_internal_type_arg})"
            )
        b_stage_expr = tcgen05_smem_stage_expr(
            smem_b_layout,
            select=bool(plan.get("b_stage_select")),
        )
        for p, idx in enumerate(member_idxs):
            atom = kernel_args[2 * part_count + 2 * p]
            tensor = kernel_args[2 * part_count + 2 * p + 1]
            rhs = f"arg{idx}"
            if rhs_tma_order is not None:
                rhs = f"{atom}_rhs_tma"
                ctx.append_permuted_cute_tensor_view(rhs, idx, rhs_tma_order)
            elif not b_k_major:
                rhs = f"{atom}_rhs_tma"
                ctx.body.append(
                    f"    {rhs} = cute.make_tensor(arg{idx}.iterator, "
                    f"layout=cute.make_layout("
                    f"(arg{idx}_shape1, arg{idx}_shape0), "
                    f"stride=(arg{idx}_stride1, arg{idx}_stride0)))"
                )
            ctx.body.append(
                f"    {atom}, {tensor} = cute.nvgpu.make_tiled_tma_atom_B("
                "cutlass.utils.blackwell_helpers.cluster_shape_to_tma_atom_B("
                f"{cluster_shape}, {tiled_mma}.thr_id), {rhs}, "
                f"{b_stage_expr}, "
                f"({bm}, {bn}, {bk}), {tiled_mma}, {cluster_layout_vmnk}.shape"
                f"{tma_internal_type_arg})"
            )
    elif member_idxs is not None:
        _emit_member_b_atoms(
            ctx,
            member_idxs=member_idxs,
            member_args=kernel_args[2:],
            tiled_mma_template=(
                "cutlass.utils.blackwell_helpers.make_trivial_tiled_mma("
                f"{input_dtype}, {input_dtype}, "
                + (
                    "cute.nvgpu.OperandMajorMode.K, "
                    if a_k_major
                    else "cute.nvgpu.OperandMajorMode.MN, "
                )
                + (
                    "cute.nvgpu.OperandMajorMode.K, "
                    if b_k_major
                    else "cute.nvgpu.OperandMajorMode.MN, "
                )
                + f"{acc_dtype}, {cta_group}, ({bm}, {{n}}), "
                "cute.nvgpu.tcgen05.OperandSource.SMEM)"
            ),
            cluster_shape=cluster_shape,
            tma_internal_type_arg=tma_internal_type_arg,
            input_dtype=input_dtype,
            rhs_tma_order=rhs_tma_order,
            b_k_major=b_k_major,
            rhs_slot_axis=rhs_slot_axis,
            rhs_slot_rank=rhs_slot_rank,
        )
    if lhs_member_idxs is not None and not k_parts:
        # Member-major tiles over the members' own A: each member's
        # ``(bm, bk)`` box through the plain tiled MMA and A stage.
        for g, idx in enumerate(lhs_member_idxs):
            atom, tensor = kernel_args[2 * g], kernel_args[2 * g + 1]
            lhs = f"arg{idx}"
            if lhs_tma_order is not None:
                lhs = f"{atom}_lhs_tma"
                ctx.append_permuted_cute_tensor_view(lhs, idx, lhs_tma_order)
            ctx.body.append(
                f"    {atom}, {tensor} = cute.nvgpu.make_tiled_tma_atom_A("
                "cutlass.utils.blackwell_helpers.cluster_shape_to_tma_atom_A("
                f"{cluster_shape}, {tiled_mma}.thr_id), {lhs}, "
                f"cute.slice_({smem_a_layout}, (None, None, None, 0)), "
                f"({bm}, {bn}, {bk}), {tiled_mma}"
                + (f", {cluster_layout_vmnk}.shape" if a_multicast else "")
                + f"{tma_internal_type_arg})"
            )
    ctx.call_args.extend(kernel_args)


def _rhs_slot_view_line(
    view_name: str,
    arg_idx: int,
    slot: int,
    *,
    slot_axis: int,
    rank: int,
) -> str:
    """Emit a Cute tensor view slicing ``slot`` (0 or 1) along ``slot_axis`` of
    a rank-3 ``[2, J, K]``/``[J, 2, K]`` or rank-4 ``[H, 2, J, K]``/``[H, J, 2, K]``
    K-major RHS argument."""
    ptr = (
        f"arg{arg_idx}.iterator"
        if slot == 0
        else f"arg{arg_idx}.iterator + arg{arg_idx}_stride{slot_axis}"
    )
    if rank == 3:
        n_dim = 1 if slot_axis == 0 else 0
        layout = (
            f"cute.make_layout((arg{arg_idx}_shape{n_dim}, arg{arg_idx}_shape2), "
            f"stride=(arg{arg_idx}_stride{n_dim}, arg{arg_idx}_stride2))"
        )
    else:
        assert rank == 4
        n_dim = 2 if slot_axis == 1 else 1
        layout = (
            f"cute.make_layout((arg{arg_idx}_shape{n_dim}, arg{arg_idx}_shape3, arg{arg_idx}_shape0), "
            f"stride=(arg{arg_idx}_stride{n_dim}, arg{arg_idx}_stride3, arg{arg_idx}_stride0))"
        )
    return f"    {view_name} = cute.make_tensor({ptr}, layout={layout})"


def _emit_member_b_atoms(
    ctx: HostWrapperContext,
    *,
    member_idxs: list[int],
    member_args: list[str],
    tiled_mma_template: str,
    cluster_shape: str,
    tma_internal_type_arg: str,
    input_dtype: str,
    rhs_tma_order: tuple[int, ...] | None,
    b_k_major: bool,
    rhs_slot_axis: int | None = None,
    rhs_slot_rank: int | None = None,
) -> None:
    """A members loop's (or 1-CTA dual-B's) B atoms: each member's
    ``(bm, member_bn)`` tile through a tiled MMA of that width, so each CTA
    loads its share of every member's rows into its view of the stacked B stage
    (``cute_mma._tcgen05_member_smem_setup``)."""
    bm = ctx.plan_int("bm")
    bk = ctx.plan_int("bk")
    member_bn = ctx.plan_int("member_bn")
    ab_stage_count = ctx.plan_int("ab_stage_count", 2)
    first_atom = member_args[0]
    tiled_mma = f"{first_atom}_member_tiled_mma"
    cluster_layout_vmnk = f"{first_atom}_member_cluster_layout_vmnk"
    smem_layout = f"{first_atom}_member_smem_layout"
    ctx.body.extend(
        (
            f"    {tiled_mma} = {tiled_mma_template.format(n=member_bn)}",
            (
                f"    {cluster_layout_vmnk} = cute.tiled_divide("
                f"cute.make_layout({cluster_shape}), ({tiled_mma}.thr_id.shape,))"
            ),
            (
                f"    {smem_layout} = cutlass.utils.blackwell_helpers.make_smem_layout_b("
                f"{tiled_mma}, ({bm}, {member_bn}, {bk}), {input_dtype}, "
                f"{ab_stage_count}, is_k_major={b_k_major})"
            ),
        )
    )
    for g, idx in enumerate(member_idxs):
        atom, tensor = member_args[2 * g], member_args[2 * g + 1]
        rhs = f"{atom}_rhs_tma"
        if rhs_slot_axis is not None:
            assert rhs_slot_rank is not None
            ctx.body.append(
                _rhs_slot_view_line(
                    rhs, idx, g, slot_axis=rhs_slot_axis, rank=rhs_slot_rank
                )
            )
        elif rhs_tma_order is not None:
            ctx.append_permuted_cute_tensor_view(rhs, idx, rhs_tma_order)
        else:
            ctx.body.append(
                f"    {rhs} = cute.make_tensor(arg{idx}.iterator, "
                f"layout=cute.make_layout((arg{idx}_shape1, arg{idx}_shape0), "
                f"stride=(arg{idx}_stride1, arg{idx}_stride0)))"
            )
        ctx.body.append(
            f"    {atom}, {tensor} = cute.nvgpu.make_tiled_tma_atom_B("
            "cutlass.utils.blackwell_helpers.cluster_shape_to_tma_atom_B("
            f"{cluster_shape}, {tiled_mma}.thr_id), {rhs}, "
            f"cute.slice_({smem_layout}, (None, None, None, 0)), "
            f"({bm}, {member_bn}, {bk}), {tiled_mma}, {cluster_layout_vmnk}.shape"
            f"{tma_internal_type_arg})"
        )


# Keep transitive Helion device helpers with each wrapper that compiles them.
GROUPED_MAILBOX_DEPENDENCIES = (
    "language/_gelu_tanh_approx.py",
    "_compiler/cute/_flash_runtime.py",
    "_compiler/cute/_mlir_compat.py",
    "_compiler/cute/epilogue_helpers.py",
)
GROUPED_RNA_DEPENDENCIES = (
    *GROUPED_MAILBOX_DEPENDENCIES,
    "_compiler/cute/tcgen05_flattened_prefix.py",
    "_compiler/cute/tcgen05_operand_pipeline.py",
    "_compiler/cute/tcgen05_operand_transform.py",
    "_compiler/cute/tcgen05_storage.py",
)
GROUPED_TMA_RN_DEPENDENCIES = (
    *GROUPED_MAILBOX_DEPENDENCIES,
    "_compiler/cute/tcgen05_flattened_prefix.py",
)


def _ab_tma_namespace(plan: dict[str, object]) -> dict[str, object]:
    if plan.get("gather4_operand") is not None:
        from ...._compiler.cute import _tcgen05_grouped_a_producer_runtime

        return {"_helion_tc_gprod": _tcgen05_grouped_a_producer_runtime}
    return {}


EMITTERS = (
    HostWrapperEmitter("tcgen05_d_tma", emit_d_tma),
    HostWrapperEmitter("tcgen05_aux_tma", emit_aux_tma),
    HostWrapperEmitter(
        "tcgen05_grouped_static_persistent",
        emit_grouped_static_persistent,
    ),
    HostWrapperEmitter(
        "tcgen05_ab_tma",
        emit_ab_tma,
        namespace=_ab_tma_namespace,
    ),
    HostWrapperEmitter(
        "tcgen05_grouped_rna", emit_ab_tma, source_dependencies=GROUPED_RNA_DEPENDENCIES
    ),
    HostWrapperEmitter(
        "tcgen05_grouped_tma_rn",
        emit_ab_tma,
        source_dependencies=GROUPED_TMA_RN_DEPENDENCIES,
    ),
)
