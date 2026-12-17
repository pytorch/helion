"""Cooperative per-tile hoisting of pure 1D row-vector epilogue subexpressions.

When a tcgen05 epilogue chain contains a step whose non-accumulator operand is
a pure 1D row-vector expression — for example inference BatchNorm's::

    invstd = 1.0 / torch.sqrt(var[tile_n].to(torch.float32) + eps)
    t = (acc - mean[tile_n].to(torch.float32)) * invstd * g[tile_n].to(torch.float32)

evaluating ``invstd`` inside the per-subtile epilogue loop computes
``cute.math.sqrt`` for every element of every row of the accumulator tile
(128 redundant calls per column on a 128-row per-CTA tile).

Instead, the epilogue warp group cooperatively computes each hoisted expression
once per column of the ``bn``-wide tile into a CTA-shared 1D FP32 SMEM buffer
before the subtile loop (hidden behind ``acc_wait`` on ``pre_acc_wait``), then
reads the already-computed FP32 row per subtile via a stride-``(0, 1)`` 2D view
and vectorized shared loads.
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING

import torch

from ..cute_epilogue import _auxiliary_tensor_expr_operands
from ..cute_epilogue import _AuxiliaryTensorLoadExpr
from ..cute_epilogue import _LeafBindings
from ..cute_epilogue import _render_auxiliary_tensor_expr
from ..cute_epilogue import hoistable_rowvec_exclusive_leaves
from ..cute_epilogue import hoistable_rowvec_subexprs

if TYPE_CHECKING:
    from collections.abc import Sequence

    from ..cute_epilogue import Tcgen05UnaryEpilogueChain
    from ..cute_epilogue import _TensorExpr


@dataclasses.dataclass(frozen=True, eq=False)
class HoistedRowvecLeaf:
    """One 1D row-vector input leaf read by a hoisted subexpression."""

    expr: _AuxiliaryTensorLoadExpr
    tensor_name: str
    dtype_str: str
    extent: int


@dataclasses.dataclass(frozen=True, eq=False)
class HoistedRowvecRecord:
    """Codegen state for one cooperatively hoisted 1D row-vector subexpression."""

    expr: _TensorExpr
    leaves: tuple[HoistedRowvecLeaf, ...]
    smem_layout: str
    smem_ptr: str
    smem: str
    view2d: str
    aux_tile: str
    aux_part_base: str
    aux_xfm: str
    aux_planned: str
    aux_epi: str
    ttr_aux: str
    ttr_aux_grouped: str
    ttr_aux_subtile: str
    aux_rmem: str
    aux_loaded: str


def plan_hoisted_rowvec_subexprs(
    chain: Tcgen05UnaryEpilogueChain,
    aux_step_exprs: Sequence[_AuxiliaryTensorLoadExpr],
    *,
    df: object,
    backend: object,
) -> tuple[list[HoistedRowvecRecord], set[int]]:
    """Plan CTA-shared FP32 SMEM buffers for hoistable row-vector subexpressions.

    Returns ``(records, suppressed_aux_indices)`` where ``suppressed_aux_indices``
    names indices in ``aux_step_exprs`` whose raw per-subtile loads are replaced
    entirely by the hoisted expression(s).
    """
    exprs = hoistable_rowvec_subexprs(chain)
    if not exprs:
        return [], set()
    exclusive_leaves = hoistable_rowvec_exclusive_leaves(chain, hoisted=exprs)
    suppressed = {
        idx for idx, expr in enumerate(aux_step_exprs) if expr in exclusive_leaves
    }
    records: list[HoistedRowvecRecord] = []
    for rec_idx, expr in enumerate(exprs):
        leaves: list[HoistedRowvecLeaf] = []
        for leaf in _auxiliary_tensor_expr_operands(expr):
            src_node = leaf.load_node.args[0]
            assert isinstance(src_node, torch.fx.Node)
            tensor = src_node.meta["val"]
            assert isinstance(tensor, torch.Tensor)
            tensor_name = df.tensor_arg(tensor).name  # pyrefly: ignore [missing-attribute]
            df.placeholder_args.add(tensor_name)  # pyrefly: ignore [missing-attribute]
            extent = tensor.shape[0]
            assert type(extent) is int
            leaves.append(
                HoistedRowvecLeaf(
                    expr=leaf,
                    tensor_name=tensor_name,
                    dtype_str=backend.dtype_str(tensor.dtype),  # pyrefly: ignore [missing-attribute]
                    extent=extent,
                )
            )
        new_var = df.new_var  # pyrefly: ignore [missing-attribute]
        records.append(
            HoistedRowvecRecord(
                expr=expr,
                leaves=tuple(leaves),
                smem_layout=new_var(f"tcgen05_hoisted_rv_smem_layout_{rec_idx}"),
                smem_ptr=new_var(f"tcgen05_hoisted_rv_smem_ptr_{rec_idx}"),
                smem=new_var(f"tcgen05_hoisted_rv_smem_{rec_idx}"),
                view2d=new_var(f"tcgen05_hoisted_rv_view2d_{rec_idx}"),
                aux_tile=new_var(f"tcgen05_hoisted_rv_tile_{rec_idx}"),
                aux_part_base=new_var(f"tcgen05_hoisted_rv_part_base_{rec_idx}"),
                aux_xfm=new_var(f"tcgen05_hoisted_rv_xfm_{rec_idx}"),
                aux_planned=new_var(f"tcgen05_hoisted_rv_planned_{rec_idx}"),
                aux_epi=new_var(f"tcgen05_hoisted_rv_epi_{rec_idx}"),
                ttr_aux=new_var(f"tcgen05_hoisted_rv_tTR_{rec_idx}"),
                ttr_aux_grouped=new_var(f"tcgen05_hoisted_rv_tTR_grouped_{rec_idx}"),
                ttr_aux_subtile=new_var(f"tcgen05_hoisted_rv_tTR_subtile_{rec_idx}"),
                aux_rmem=new_var(f"tcgen05_hoisted_rv_rmem_{rec_idx}"),
                aux_loaded=new_var(f"tcgen05_hoisted_rv_loaded_{rec_idx}"),
            )
        )
    return records, suppressed


def render_hoisted_rowvec_smem_setup(
    records: Sequence[HoistedRowvecRecord], *, bn: int
) -> list[str]:
    """Allocate one 1D FP32 SMEM row vector ``(bn,)`` per hoisted expression."""
    lines: list[str] = []
    for rec in records:
        lines.extend(
            [
                f"{rec.smem_layout} = cute.make_layout(({bn},), stride=(1,))",
                (
                    f"{rec.smem_ptr} = cute.arch.alloc_smem("
                    f"cutlass.Float32, cute.cosize({rec.smem_layout}), alignment=128)"
                ),
                f"{rec.smem} = cute.make_tensor({rec.smem_ptr}, {rec.smem_layout})",
            ]
        )
    return lines


def render_hoisted_rowvec_copy_lines(
    records: Sequence[HoistedRowvecRecord],
    *,
    bn: int,
    n_size: str,
    n_index: str,
    epi_active: str,
    epi_tidx: str,
    epi_warp_count: int,
    new_var: object,
) -> list[str]:
    """Cooperatively compute each hoisted row-vector expression once per column
    of the current N tile into its CTA-shared FP32 SMEM row. The caller emits
    the shared epilogue barrier that publishes promoted and hoisted rows."""
    if not records:
        return []
    threads = epi_warp_count * 32
    copy_elems = (bn + threads - 1) // threads
    inner: list[str] = []
    for rec_idx, rec in enumerate(records):
        leaf_bound = min(leaf.extent for leaf in rec.leaves)
        c_var = f"_tcgen05_rv_c_{rec_idx}"
        g_var = f"_tcgen05_rv_g_{rec_idx}"
        val_var = f"_tcgen05_rv_val_{rec_idx}"
        out_rmem = f"_tcgen05_rv_out_{rec_idx}"
        leaf_lines: list[str] = []
        leaf_locals: _LeafBindings = {}
        for leaf_idx, leaf in enumerate(rec.leaves):
            l_rmem = f"_tcgen05_rv_lrmem_{rec_idx}_{leaf_idx}"
            l_val = f"_tcgen05_rv_lval_{rec_idx}_{leaf_idx}"
            leaf_lines.extend(
                [
                    f"                {l_rmem} = cute.make_rmem_tensor((1,), {leaf.dtype_str})",
                    (
                        f"                {l_rmem}[0] = "
                        f"({leaf.tensor_name}.iterator + cutlass.Int64({g_var}) * "
                        f"cutlass.Int64({leaf.tensor_name}.layout.stride[0])).load()"
                    ),
                    f"                {l_val} = {l_rmem}.load()",
                ]
            )
            leaf_locals[leaf.expr] = l_val
        expr_prelude, expr_res = _render_auxiliary_tensor_expr(
            rec.expr,
            "",
            leaf_locals,
            new_var,
            "                ",
        )
        inner.extend(
            [
                f"    for _tcgen05_rv_i_{rec_idx} in cutlass.range_constexpr({copy_elems}):",
                f"        {c_var} = {epi_tidx} + cutlass.Int32(_tcgen05_rv_i_{rec_idx} * {threads})",
                f"        if {c_var} < cutlass.Int32({bn}):",
                f"            {g_var} = ({n_index}) + {c_var}",
                f"            {val_var} = cutlass.Float32(0.0)",
                f"            if {g_var} < cutlass.Int32({n_size}) and {g_var} < cutlass.Int32({leaf_bound}):",
                *leaf_lines,
                *(expr_prelude.rstrip("\n").splitlines() if expr_prelude else []),
                f"                {out_rmem} = cute.make_rmem_tensor((1,), cutlass.Float32)",
                f"                {out_rmem}.store(({expr_res}).to(cutlass.Float32))",
                f"                {val_var} = {out_rmem}[0]",
                f"            {rec.smem}[{c_var}] = {val_var}",
            ]
        )
    return [f"if {epi_active}:\n" + "\n".join(inner)]


def render_hoisted_rowvec_tile_view_lines(
    records: Sequence[HoistedRowvecRecord],
    *,
    bm: int,
    bn: int,
    thr_mma: str,
    epilogue_rest_mode: str,
    epi_tile: str,
    thr_copy_t2r: str,
    tiled_copy_r2s: str,
    retile_for_r2s: bool,
) -> list[str]:
    """Partition each hoisted SMEM row vector as a stride-``(0, 1)`` 2D view."""
    lines: list[str] = []
    for rec in records:
        lines.extend(
            [
                (
                    f"{rec.view2d} = cute.make_tensor("
                    f"{rec.smem}.iterator, cute.make_layout(({bm}, {bn}), stride=(0, 1)))"
                ),
                f"{rec.aux_tile} = {rec.view2d}",
                f"{rec.aux_part_base} = {thr_mma}.partition_C({rec.aux_tile})",
                (
                    f"{rec.aux_xfm} = "
                    f"cutlass.utils.gemm.sm100.transform_partitioned_tensor_layout({rec.aux_part_base})"
                ),
                (
                    f"{rec.aux_planned} = cute.make_tensor("
                    f"{rec.aux_xfm}.iterator, "
                    f"cute.append(cute.append(cute.append({rec.aux_xfm}.layout, "
                    f"{epilogue_rest_mode}), {epilogue_rest_mode}), {epilogue_rest_mode}))"
                ),
                f"{rec.aux_epi} = cute.flat_divide({rec.aux_planned}, {epi_tile})",
                f"{rec.ttr_aux} = {thr_copy_t2r}.partition_D({rec.aux_epi})",
                *(
                    [f"{rec.ttr_aux} = {tiled_copy_r2s}.retile({rec.ttr_aux})"]
                    if retile_for_r2s
                    else []
                ),
                (
                    f"{rec.ttr_aux_grouped} = cute.group_modes("
                    f"{rec.ttr_aux}, 3, cute.rank({rec.ttr_aux}))"
                ),
            ]
        )
    return lines


def render_hoisted_rowvec_subtile_load_lines(
    records: Sequence[HoistedRowvecRecord], *, prelude_indent: str
) -> list[str]:
    """Emit the per-subtile vectorized SMEM->register load for each hoisted row."""
    lines: list[str] = []
    for rec in records:
        lines.append(
            f"{prelude_indent}{rec.ttr_aux_subtile} = "
            f"{rec.ttr_aux_grouped}[(None, None, None, cutlass.Int32(_tcgen05_subtile))]\n"
            f"{prelude_indent}{rec.aux_rmem} = "
            f"cute.make_rmem_tensor({rec.ttr_aux_subtile}.layout, cutlass.Float32)\n"
            f"{prelude_indent}cute.autovec_copy("
            f"cute.filter_zeros({rec.ttr_aux_subtile}), "
            f"cute.filter_zeros({rec.aux_rmem}))\n"
            f"{prelude_indent}{rec.aux_loaded} = {rec.aux_rmem}.load()\n"
        )
    return lines
