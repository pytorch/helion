"""Epilogue walk for tcgen05 row-scatter sinks (``tcgen05.row_scatter``).

Each epilogue warp walks the accumulator's TMEM subtiles directly in registers,
evaluates each sink's epilogue chain, and scatters each thread's row(s) to the
indexed destination rows without allocating a C SMEM ring or TMA store::

    tcgen05_scat_dst = cutlass.Int64(0)
    if tcgen05_scat_row < cutlass.Int32(M):
        tcgen05_scat_dst = cutlass.Int64(
            (
                idx.iterator
                + cutlass.Int64(tcgen05_scat_row) * cutlass.Int64(idx.layout.stride[0])
            ).load()
        )
    tcgen05_scat_roff = tcgen05_scat_dst * cutlass.Int64(out.layout.stride[0])
    tcgen05_scat_row_ok = (
        tcgen05_scat_row < cutlass.Int32(M)
        and tcgen05_scat_dst >= cutlass.Int64(0)
        and tcgen05_scat_dst < cutlass.Int64(out.shape[0])
    )
    for _tcgen05_subtile in cutlass.range(tcgen05_scat_subtile_count, unroll_full=True):
        if _tcgen05_subtile == 0:
            tcgen05_acc_pipeline.consumer_wait(tcgen05_acc_consumer_state)
        cute.copy(
            tcgen05_scat_t2r,
            tcgen05_scat_tTR_tAcc[..., _tcgen05_subtile],
            tcgen05_scat_tTR_rAcc,
        )
        tcgen05_scat_loaded = tcgen05_scat_tTR_rAcc.load()
        if _tcgen05_subtile == tcgen05_scat_subtile_count - 1:
            cute.arch.fence_view_async_tmem_load()
            with cute.arch.elect_one():
                tcgen05_acc_pipeline.consumer_release(tcgen05_acc_consumer_state)
        # ... chain(loaded) -> tcgen05_scat_rmem ...
        if tcgen05_scat_row_ok:
            for _g in cutlass.range_constexpr(cute.size(tcgen05_scat_cols) // 4):
                _col = tcgen05_scat_cols[4 * _g][1]
                _cute_red_add_f32_vec(
                    (out.iterator + (tcgen05_scat_roff + cutlass.Int64(_col))).llvm_ptr,
                    [tcgen05_scat_rmem[4 * _g + 0], ...],
                )

On 128-row CTA tiles (``bm=256`` 2-CTA or ``bm=128`` 1-CTA, ``"thread"``) and
64-row 2-CTA tiles (``bm=128`` 2-CTA, ``"warp_pair"``), each epilogue thread
owns one row of contiguous columns, so ``idx[row]`` is loaded once per tile and
writes issue as 16-byte ``red.global.add.v4.f32`` / ``STG.E.128`` packets
whenever ``N`` and the destination's layout are naturally aligned. On 64-row
1-CTA tiles (``"lanes"``), each thread owns two rows and preloads both
destination row offsets and bounds checks once per tile before scattering per
element.
"""

from __future__ import annotations

import textwrap
from typing import TYPE_CHECKING

import torch

from .... import exc
from ...ast_extension import statement_from_string
from ...compile_environment import CompileEnvironment
from ..atomic_ops import _CUTE_VECTOR_ATOMIC_HELPERS
from ..atomic_ops import _CUTE_VECTOR_ATOMIC_MIN_CAPABILITY
from ..atomic_ops import _CUTE_VECTOR_ATOMIC_WIDTHS
from ..atomic_ops import _CUTE_VECTOR_HALF_ATOMIC_WIDTHS
from ..emitters.memory_access import _cute_tile_begin_expr
from ..strategies import tcgen05_resolve_epilogue_tile
from .row_reduction_epilogue import _ownership
from .row_reduction_epilogue import _refusal as _row_reduction_refusal

if TYPE_CHECKING:
    import ast
    from collections.abc import Sequence

    from ...inductor_lowering import CodegenState
    from ..device_state import CuteTcgen05StoreValue
    from .row_scatter import Tcgen05RowScatterSink

_ROW_MAJOR = "cutlass.utils.layout.LayoutEnum.ROW_MAJOR"
_VECTOR_ADD_WIDTHS = {
    torch.float32: tuple(reversed(_CUTE_VECTOR_ATOMIC_WIDTHS)),
    torch.float16: tuple(reversed(_CUTE_VECTOR_HALF_ATOMIC_WIDTHS)),
    torch.bfloat16: tuple(reversed(_CUTE_VECTOR_HALF_ATOMIC_WIDTHS)),
}


def _vector_width(
    env: CompileEnvironment,
    sink: Tcgen05RowScatterSink,
    *,
    n_size: int,
    ownership: str,
) -> int:
    """Largest naturally aligned vector packet width (1 for scalar fallback)."""
    from ..memory_ops import cute_reduction_vector_layout_aligned

    if ownership not in ("thread", "warp_pair"):
        return 1
    dest = sink.store.args[0].meta["val"]  # pyrefly: ignore [missing-attribute]
    assert isinstance(dest, torch.Tensor)
    if sink.mode == "add":
        capability = env.config_spec.target_device_capability
        if capability is None or capability < _CUTE_VECTOR_ATOMIC_MIN_CAPABILITY:
            return 1
        widths = _VECTOR_ADD_WIDTHS.get(dest.dtype)
        if widths is None or dest.dtype not in _CUTE_VECTOR_ATOMIC_HELPERS:
            return 1
    else:
        itemsize = dest.dtype.itemsize
        widths = tuple(
            w for w in (16 // itemsize, 8 // itemsize, 4 // itemsize) if w >= 2
        )
    for width in widths:
        if n_size % width == 0 and cute_reduction_vector_layout_aligned(
            env, dest, 1, width
        ):
            return width
    return 1


def _scalar_single_row_loop(
    sink: Tcgen05RowScatterSink,
    *,
    dest_name: str,
    vals: str,
    cols: str,
    roff_var: str,
    n_size: int,
    n_needs_guard: bool,
) -> str:
    ptr_expr = f"({dest_name}.iterator + ({roff_var} + cutlass.Int64(_col)))"
    if sink.mode == "add":
        op = f"cute.arch.atomic_add({ptr_expr}.llvm_ptr, {vals}[_i], sem='relaxed')"
    else:
        op = f"{ptr_expr}.store({vals}[_i])"
    body = [f"_col = {cols}[_i][1]"]
    if n_needs_guard:
        body.append(f"if _col < cutlass.Int32({n_size}):\n    {op}")
    else:
        body.append(op)
    return f"for _i in cutlass.range_constexpr(cute.size({cols})):\n" + textwrap.indent(
        "\n".join(body), "    "
    )


def _emit_single_row_scatter(
    sink: Tcgen05RowScatterSink,
    *,
    env: CompileEnvironment,
    dest_name: str,
    vals: str,
    cols: str,
    row_ok_var: str,
    roff_var: str,
    n_size: int,
    n_needs_guard: bool,
    vec_width: int,
) -> list[str]:
    """Emit the per-subtile scatter for a single-row thread (``thread`` / ``warp_pair``)."""
    dest = sink.store.args[0].meta["val"]  # pyrefly: ignore [missing-attribute]
    assert isinstance(dest, torch.Tensor)
    dtype_str = env.backend.dtype_str(dest.dtype)
    scalar_loop = _scalar_single_row_loop(
        sink,
        dest_name=dest_name,
        vals=vals,
        cols=cols,
        roff_var=roff_var,
        n_size=n_size,
        n_needs_guard=n_needs_guard,
    )
    if vec_width > 1:
        if sink.mode == "add":
            helper = _CUTE_VECTOR_ATOMIC_HELPERS[dest.dtype]
            elems = ", ".join(
                f"{vals}[{vec_width} * _g + {j}]" for j in range(vec_width)
            )
            vec_lines = [
                f"{helper}(({dest_name}.iterator + ({roff_var} + cutlass.Int64(_col))).llvm_ptr, [{elems}])"
            ]
        else:
            align_bytes = vec_width * dest.dtype.itemsize
            vec_lines = [
                f"_vec = cute.make_rmem_tensor({vec_width}, {dtype_str})",
                f"for _j in cutlass.range_constexpr({vec_width}):",
                f"    _vec[_j] = {vals}[{vec_width} * _g + _j]",
                f"_addr = cute.make_ptr({dtype_str}, ({dest_name}.iterator + ({roff_var} + cutlass.Int64(_col))).toint(), cute.AddressSpace.gmem, assumed_align={align_bytes})",
                f"cute.make_tensor(_addr, cute.make_layout({vec_width})).store(_vec.load())",
            ]
        group_body = [f"_col = {cols}[{vec_width} * _g][1]"]
        if n_needs_guard:
            group_body.append(
                f"if _col < cutlass.Int32({n_size}):\n"
                + textwrap.indent("\n".join(vec_lines), "    ")
            )
        else:
            group_body.extend(vec_lines)
        inner = (
            f"if cutlass.const_expr(cute.size({cols}) % {vec_width} == 0):\n"
            f"    for _g in cutlass.range_constexpr(cute.size({cols}) // {vec_width}):\n"
            + textwrap.indent("\n".join(group_body), "        ")
            + "\nelse:\n"
            + textwrap.indent(scalar_loop, "    ")
        )
    else:
        inner = scalar_loop
    return [f"if {row_ok_var}:\n" + textwrap.indent(inner, "    ")]


def _emit_lanes_scatter(
    sink: Tcgen05RowScatterSink,
    *,
    dest_name: str,
    vals: str,
    cols: str,
    row0_var: str,
    row0_ok_var: str,
    row1_ok_var: str,
    roff0_var: str,
    roff1_var: str,
    n_size: int,
    n_needs_guard: bool,
) -> list[str]:
    """Emit the per-subtile scatter for a 2-row thread (``"lanes"``, ``bm=64`` 1-CTA)."""

    def _op(roff: str) -> str:
        ptr_expr = f"({dest_name}.iterator + ({roff} + cutlass.Int64(_col)))"
        if sink.mode == "add":
            return f"cute.arch.atomic_add({ptr_expr}.llvm_ptr, _val, sem='relaxed')"
        return f"{ptr_expr}.store(_val)"

    cond0 = (
        f"{row0_ok_var} and _col < cutlass.Int32({n_size})"
        if n_needs_guard
        else row0_ok_var
    )
    cond1 = (
        f"{row1_ok_var} and _col < cutlass.Int32({n_size})"
        if n_needs_guard
        else row1_ok_var
    )
    body = [
        f"_r = {cols}[_i][0]",
        f"_col = {cols}[_i][1]",
        f"_val = {vals}[_i]",
        f"if _r == {row0_var}:",
        f"    if {cond0}:",
        f"        {_op(roff0_var)}",
        "else:",
        f"    if {cond1}:",
        f"        {_op(roff1_var)}",
    ]
    return [
        f"for _i in cutlass.range_constexpr(cute.size({cols})):\n"
        + textwrap.indent("\n".join(body), "    ")
    ]


def codegen_tcgen05_row_scatters(
    state: CodegenState,
    sinks: Sequence[Tcgen05RowScatterSink],
    value: CuteTcgen05StoreValue,
) -> list[ast.AST]:
    """The statements of the epilogue walk that scatters ``sinks``."""
    # ``_row_reduction_refusal`` checks the same dense-tile/warp-group/aux
    # envelope shared by D-less tcgen05 sink walks.
    if (refusal := _row_reduction_refusal(state, value, sinks)) is not None:
        raise exc.BackendUnsupported(
            "cute", f"a tcgen05 row-scatter epilogue needs {refusal}"
        )
    df = state.device_function
    env = CompileEnvironment.current()
    m_block_id, n_block_id = (env.resolve_block_id(s) for s in sinks[0].tile_shape)
    assert m_block_id is not None and n_block_id is not None
    m_size = env.block_sizes[m_block_id].size
    n_size = env.block_sizes[n_block_id].size
    if type(m_size) is not int or type(n_size) is not int:
        raise exc.BackendUnsupported(
            "cute", "a tcgen05 row-scatter epilogue needs static M and N"
        )
    for sink in sinks:
        dest_fake = sink.store.args[0].meta["val"]  # pyrefly: ignore [missing-attribute]
        idx_fake = sink.index_load.args[0].meta["val"]  # pyrefly: ignore [missing-attribute]
        if (
            not isinstance(dest_fake, torch.Tensor)
            or type(dest_fake.shape[1]) is not int
            or dest_fake.shape[1] < n_size
            or not isinstance(idx_fake, torch.Tensor)
            or type(idx_fake.shape[0]) is not int
            or idx_fake.shape[0] < m_size
        ):
            raise exc.BackendUnsupported(
                "cute",
                "a tcgen05 row-scatter epilogue needs destination columns >= N "
                "and row index length >= M",
            )
    ownership = _ownership(value)
    assert ownership is not None
    claims = [df.cute_state.claim_tcgen05_store_site(value, s.store) for s in sinks]
    waits, releases = not claims[0][0], claims[-1][1]
    lifecycle = value.lifecycle_context
    acc_pipeline, acc_state = lifecycle.acc_pipeline, lifecycle.acc_consumer_state
    two_cta = lifecycle.is_two_cta
    bm, bn, bk = value.bm, value.bn, value.bk
    _, epi_tile_expr = tcgen05_resolve_epilogue_tile(
        bm=bm,
        bn=bn,
        is_two_cta=two_cta,
        elem_dtype="cutlass.Float32",
        c_layout=_ROW_MAJOR,
    )
    m_index = _cute_tile_begin_expr(state, env.block_sizes[m_block_id].var)
    n_index = _cute_tile_begin_expr(state, env.block_sizes[n_block_id].var)
    n = {
        key: df.new_var(f"tcgen05_scat_{key}")
        for key in (
            "tAcc",
            "epi_tile",
            "atom",
            "tAcc_epi",
            "t2r",
            "thr_t2r",
            "tTR_tAcc",
            "cC",
            "tCcC",
            "tTR_cC",
            "tTR_rAcc",
            "subtile_count",
            "loaded",
            "cols",
            "row",
            "row1",
            "c0",
        )
    }
    body = [
        f"{n['tAcc']} = cutlass.utils.gemm.sm100.transform_partitioned_tensor_layout({value.epi_acc_frag_base})",
        f"{n['epi_tile']} = {epi_tile_expr}",
        f"{n['atom']} = cutlass.utils.blackwell_helpers.get_tmem_load_op(({bm // 2 if two_cta else bm}, {bn}, {bk}), {_ROW_MAJOR}, cutlass.Float32, cutlass.Float32, {n['epi_tile']}, {two_cta!s})",
        f"{n['tAcc_epi']} = cute.flat_divide({n['tAcc']}, {n['epi_tile']})",
        f"{n['t2r']} = cute.nvgpu.tcgen05.make_tmem_copy({n['atom']}, {n['tAcc_epi']}[(None, None, 0, 0, 0)])",
        f"{n['thr_t2r']} = {n['t2r']}.get_slice({value.epi_tidx})",
        f"{n['tTR_tAcc']} = {n['thr_t2r']}.partition_S({n['tAcc_epi']})[(None, None, None, None, None, {acc_state}.index)]",
        f"{n['tTR_tAcc']} = cute.group_modes({n['tTR_tAcc']}, 3, cute.rank({n['tTR_tAcc']}))",
        f"{n['cC']} = cute.local_tile(cute.make_identity_tensor(({m_size}, {n_size})), ({bm}, {bn}), (({m_index}) // cutlass.Int32({bm}), ({n_index}) // cutlass.Int32({bn})))",
        f"{n['tCcC']} = cutlass.utils.gemm.sm100.transform_partitioned_tensor_layout({value.thr_mma}.partition_C({n['cC']}))",
        f"{n['tTR_cC']} = {n['thr_t2r']}.partition_D(cute.flat_divide({n['tCcC']}, {n['epi_tile']}))",
        f"{n['tTR_cC']} = cute.group_modes({n['tTR_cC']}, 3, cute.rank({n['tTR_cC']}))",
        f"{n['tTR_rAcc']} = cute.make_rmem_tensor({n['tTR_cC']}[(None, None, None, 0)].shape, cutlass.Float32)",
        f"{n['subtile_count']} = cutlass.const_expr(cute.size({n['tTR_tAcc']}.shape, mode=[3]))",
        f"{n['row']} = {n['tTR_cC']}[(None, None, None, 0)][0][0]",
    ]

    # Preload each sink's destination row offset(s) and destination bounds check
    # ONCE per tile before the subtile loop so ``idx[row]`` is never reloaded
    # per subtile and out-of-range destination indices never write past
    # ``dest.shape[0]``.
    sink_offsets: list[tuple[str, str, str, str | None, str | None]] = []
    if ownership == "lanes":
        body += [
            f"{n['c0']} = {n['tTR_cC']}[(None, None, None, 0)]",
            f"{n['row1']} = cutlass.Int32(-1)",
            f"for _tcgen05_scat_ri in cutlass.range_constexpr(cute.size({n['c0']})):",
            f"    if {n['c0']}[_tcgen05_scat_ri][0] != {n['row']}:",
            f"        {n['row1']} = {n['c0']}[_tcgen05_scat_ri][0]",
        ]
    for sink in sinks:
        dest = sink.store.args[0].meta["val"]  # pyrefly: ignore [missing-attribute]
        idx_tensor = sink.index_load.args[0].meta["val"]  # pyrefly: ignore [missing-attribute]
        assert isinstance(dest, torch.Tensor)
        assert isinstance(idx_tensor, torch.Tensor)
        dest_name = df.tensor_arg(dest).name
        idx_name = df.tensor_arg(idx_tensor).name
        dst0 = df.new_var("tcgen05_scat_dst")
        roff0 = df.new_var("tcgen05_scat_roff")
        row_ok0 = df.new_var("tcgen05_scat_row_ok")
        body += [
            f"{dst0} = cutlass.Int64(0)",
            f"if {n['row']} < cutlass.Int32({m_size}):",
            f"    {dst0} = cutlass.Int64(({idx_name}.iterator + cutlass.Int64({n['row']}) * cutlass.Int64({idx_name}.layout.stride[0])).load())",
            f"{roff0} = {dst0} * cutlass.Int64({dest_name}.layout.stride[0])",
            f"{row_ok0} = {n['row']} < cutlass.Int32({m_size}) and {dst0} >= cutlass.Int64(0) and {dst0} < cutlass.Int64({dest_name}.shape[0])",
        ]
        if ownership == "lanes":
            dst1 = df.new_var("tcgen05_scat_dst1")
            roff1 = df.new_var("tcgen05_scat_roff1")
            row_ok1 = df.new_var("tcgen05_scat_row_ok1")
            body += [
                f"{dst1} = cutlass.Int64(0)",
                f"if {n['row1']} >= cutlass.Int32(0) and {n['row1']} < cutlass.Int32({m_size}):",
                f"    {dst1} = cutlass.Int64(({idx_name}.iterator + cutlass.Int64({n['row1']}) * cutlass.Int64({idx_name}.layout.stride[0])).load())",
                f"{roff1} = {dst1} * cutlass.Int64({dest_name}.layout.stride[0])",
                f"{row_ok1} = {n['row1']} >= cutlass.Int32(0) and {n['row1']} < cutlass.Int32({m_size}) and {dst1} >= cutlass.Int64(0) and {dst1} < cutlass.Int64({dest_name}.shape[0])",
            ]
            sink_offsets.append((dest_name, roff0, row_ok0, roff1, row_ok1))
        else:
            sink_offsets.append((dest_name, roff0, row_ok0, None, None))

    n_needs_guard = (n_size % bn) != 0
    loop = [
        f"cute.copy({n['t2r']}, {n['tTR_tAcc']}[(None, None, None, cutlass.Int32(_tcgen05_subtile))], {n['tTR_rAcc']})",
        f"{n['loaded']} = {n['tTR_rAcc']}.load()",
    ]
    if releases:
        # TMEM is completely read once the last subtile loads into registers:
        # release the accumulator stage immediately (before global scatter) so
        # the MMA warp overlaps the next tile with our global writes.
        loop.append(
            f"if _tcgen05_subtile == {n['subtile_count']} - 1:\n"
            "    cute.arch.fence_view_async_tmem_load()\n"
            "    with cute.arch.elect_one():\n"
            f"        {acc_pipeline}.consumer_release({acc_state})"
        )
    loop.append(
        f"{n['cols']} = {n['tTR_cC']}[(None, None, None, cutlass.Int32(_tcgen05_subtile))]"
    )
    if waits:
        loop.insert(
            0,
            f"if _tcgen05_subtile == 0:\n    {acc_pipeline}.consumer_wait({acc_state})",
        )
    for sink, (dest_name, roff0, row_ok0, roff1, row_ok1) in zip(
        sinks, sink_offsets, strict=True
    ):
        dest = sink.store.args[0].meta["val"]  # pyrefly: ignore [missing-attribute]
        assert isinstance(dest, torch.Tensor)
        dest_dtype_str = env.backend.dtype_str(dest.dtype)
        if sink.chain.steps:
            prelude, vals_expr = sink.chain.render_prelude_and_expr(
                n["loaded"], df.new_var, ""
            )
            loop += prelude.splitlines()
        else:
            vals_expr = n["loaded"]
        # ``analyze_tcgen05_unary_epilogue_chain`` strips a trailing root cast,
        # which is an implicit destination cast on ``store`` but an explicit
        # user cast on ``atomic_add`` (e.g. ``acc.to(bf16)`` into an fp32
        # destination): apply ``value_dtype`` before ``dest.dtype`` when they
        # differ so the rounding step is preserved.
        if sink.value_dtype != dest.dtype:
            val_dtype_str = env.backend.dtype_str(sink.value_dtype)
            converted_expr = f"({vals_expr}).to({val_dtype_str}).to({dest_dtype_str})"
        else:
            converted_expr = f"({vals_expr}).to({dest_dtype_str})"
        # Store into a per-subtile register tensor outside any branch so
        # element indexing inside ``if col < N`` never leaks a TensorSSA cache
        # across MLIR scf.if regions.
        vals_rmem = df.new_var("tcgen05_scat_rmem")
        loop += [
            f"{vals_rmem} = cute.make_rmem_tensor({n['cols']}.shape, {dest_dtype_str})",
            f"{vals_rmem}.store({converted_expr})",
        ]
        if ownership == "lanes":
            assert roff1 is not None and row_ok1 is not None
            loop += _emit_lanes_scatter(
                sink,
                dest_name=dest_name,
                vals=vals_rmem,
                cols=n["cols"],
                row0_var=n["row"],
                row0_ok_var=row_ok0,
                row1_ok_var=row_ok1,
                roff0_var=roff0,
                roff1_var=roff1,
                n_size=n_size,
                n_needs_guard=n_needs_guard,
            )
        else:
            vec_width = _vector_width(env, sink, n_size=n_size, ownership=ownership)
            loop += _emit_single_row_scatter(
                sink,
                env=env,
                dest_name=dest_name,
                vals=vals_rmem,
                cols=n["cols"],
                row_ok_var=row_ok0,
                roff_var=roff0,
                n_size=n_size,
                n_needs_guard=n_needs_guard,
                vec_width=vec_width,
            )
    body.append(
        f"for _tcgen05_subtile in cutlass.range({n['subtile_count']}, unroll_full=True):\n"
        + textwrap.indent("\n".join(loop), "    ")
    )
    if releases:
        body.append(f"if {lifecycle.epi_active}:\n    {acc_state}.advance()")
        if lifecycle.free_tmem_in_epilogue:
            body.append(
                f"if {lifecycle.epi_active}:\n"
                + textwrap.indent(
                    "\n".join(lifecycle.render_epilogue_tmem_free_lines()), "    "
                )
            )
    if value.use_role_local_epi:
        main = statement_from_string(
            "if True:\n" + textwrap.indent("\n".join(body), "    ")
        )
        sync_before = statement_from_string("cute.arch.sync_threads()")
        sync_after = statement_from_string("cute.arch.sync_threads()")
        df.cute_state.register_tcgen05_per_tile_stmts([sync_before, main, sync_after])
        df.cute_state.register_tcgen05_epi_role_stmts([main])
        stmts = [sync_before, main, sync_after]
    else:
        stmts = [
            statement_from_string(
                "if True:\n    cute.arch.sync_threads()\n"
                f"    if {lifecycle.epi_active}:\n"
                + textwrap.indent("\n".join(body), "        ")
                + "\n    cute.arch.sync_threads()"
            )
        ]
    post_loop = (
        [
            statement_from_string(line)
            for line in lifecycle.render_store_post_loop_lines()
        ]
        if df.cute_state.owns_tcgen05_teardown(
            value, is_secondary=claims[0][0], is_final=releases
        )
        else []
    )
    df.cute_state.register_tcgen05_post_loop_stmts(post_loop)
    return [*stmts, *post_loop]
