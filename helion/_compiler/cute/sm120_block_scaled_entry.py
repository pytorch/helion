"""Host entries of the SM120 block-scaled GEMM plans (wrapper kind ``block_scaled_warp_mma_sm120``).

An entry is a small CuTe DSL module rendered from the wrapper plan and executed once per launcher: the format's
preparation kernel(s) and

    @cute.jit
    def _entry(<the plan's ``operands`` tensors>, alpha: cutlass.Float32, stream: CUstream)

which launches the preparation and calls ``_gemm``, an ``Sm120BlockScaledGemmKernel`` built for the plan (its
epilogue mode and schedule are constructor arguments, ``build_entry``), on [rows, K, 1] views of the operands,
the blocked scale factors in the workspace and the epilogue mode's ``epilogue_args`` (``gemm_call``).

A new plan format registers its builder (plan -> ``_entry``) in ``ENTRY_BUILDERS``; ``operand_view``,
``scale_factor_views`` and ``gemm_call`` render the GEMM's tensor views and call, and ``build_entry`` constructs the
GEMM and executes the source.
"""

from __future__ import annotations

import importlib
import textwrap
from typing import TYPE_CHECKING
from typing import Any
from typing import cast

from ... import exc
from .block_scaled_config import SM120_EPI_TILE
from .block_scaled_config import SM120_TILE
from .block_scaled_config import W4A8_GROUP_RATIO
from .block_scaled_config import W4A8_PREPARE_THREADS
from .block_scaled_config import block_scaled_workspace_shape
from .block_scaled_config import sm120_nvfp4_tile_k_choices
from .block_scaled_config import sm120_nvfp4_workspace_shape
from .block_scaled_config import w4a8_preparation_grid
from .block_scaled_config import w4a8_workspace_layout
from .block_scaled_config import w4a8_workspace_shape
from .mxfp8_prepare import blocked_scale_position
from .mxfp8_prepare import exec_entry
from .mxfp8_prepare import scale_copy_branch
from .mxfp8_prepare import scale_preparation_source

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Mapping
    from collections.abc import Sequence

    from .sm120_block_scaled_runtime import Sm120Epilogue
    from .sm120_block_scaled_runtime import Sm120Schedule

# The host entry's parameters after its tensor operands.
ENTRY_TAIL_PARAMETERS = "alpha: cutlass.Float32, stream: CUstream"


def operand_view(
    name: str, pointer: str, rows: int, columns: int, row_stride: str
) -> str:
    """``name = `` a [rows, columns, 1] view with unit column stride at ``pointer`` (the GEMM's A, B and C)."""
    return (
        f"    {name} = cute.make_tensor({pointer}, cute.make_layout(({rows}, {columns}, 1), "
        f"stride=({row_stride}, 1, {row_stride} * {rows})))"
    )


def scale_factor_views(
    dtype: str, lhs_count: int, rhs_count: int, rhs_blocked: str | None = None
) -> list[str]:
    """``sfa`` / ``sfb``: the blocked scale factors in the workspace, lhs first (``scale_preparation_source``), or
    ``sfb`` in the tensor ``rhs_blocked`` names (pre-blocked weight scales, ``sm120_prepared_scales``)."""
    rhs = (
        f"cute.recast_ptr({rhs_blocked}.iterator, dtype={dtype})"
        if rhs_blocked
        else f"sf + {lhs_count}"
    )
    return [
        f"    sf = cute.recast_ptr(workspace.iterator, dtype={dtype})",
        f"    sfa = cute.make_tensor(sf, cute.make_layout({lhs_count}))",
        f"    sfb = cute.make_tensor({rhs}, cute.make_layout({rhs_count}))",
    ]


def gemm_call(plan: Mapping[str, object], epilogue_args: str) -> str:
    """The GEMM on ``a3`` / ``b3`` / ``sfa`` / ``sfb`` / ``c3``: a persistent grid of the plan's ``num_sm`` CTAs."""
    return f"    _gemm(a3, b3, sfa, sfb, c3, {epilogue_args}, {plan['num_sm']}, stream)"


def build_entry(
    plan: Mapping[str, object],
    source: str,
    *,
    sf_vec_size: int,
    epilogue: Sm120Epilogue,
    schedule: Sm120Schedule | None = None,
    tile_mnk: Sequence[int] = SM120_TILE,
    namespace: Mapping[str, object] | None = None,
) -> object:
    """Execute an entry ``source`` with ``_gemm`` built for ``plan`` and return its ``_entry``.

    ``schedule`` defaults to the plan's tile-scheduler swizzle with the remaining ``Sm120Schedule`` defaults;
    ``tile_mnk`` is the CTA tile (a format with a K-tile knob passes its own); ``namespace`` adds the helpers the
    format's preparation source calls.  The epilogue subtile is ``SM120_EPI_TILE``.
    """
    import cutlass
    import cutlass.cute as cute

    from .sm120_block_scaled_runtime import Sm120BlockScaledGemmKernel
    from .sm120_block_scaled_runtime import Sm120Schedule

    gemm = Sm120BlockScaledGemmKernel(
        cutlass.Float32,
        sf_vec_size,
        tuple(tile_mnk),
        SM120_EPI_TILE,
        epilogue=epilogue,
        schedule=schedule or Sm120Schedule(swizzle_size=cast("int", plan["swizzle"])),
    )
    entry_namespace: dict[str, Any] = {
        "cutlass": cutlass,
        "cute": cute,
        "CUstream": importlib.import_module("cuda.bindings.driver").CUstream,
        "_gemm": gemm,
        **(namespace or {}),
    }
    return exec_entry(source, f"helion_sm120_{plan['format']}", entry_namespace)


def mxfp8_entry_source(plan: Mapping[str, object]) -> str:
    """``mxfp8``: byte scale preparation (``mxfp8_prepare``) + the E4M3 x E4M3 GEMM with the alpha epilogue."""
    m, n, k = (cast("int", plan[key]) for key in ("m", "n", "k"))
    prepare, threads = scale_preparation_source(
        m,
        n,
        k,
        SM120_TILE[1],
        SM120_TILE[2],
        str(plan["lhs_scale_address"]),
        str(plan["rhs_scale_address"]),
    )
    mp, np_, kp = block_scaled_workspace_shape(m, n, k, SM120_TILE[1], SM120_TILE[2])
    rhs_rows = "b.stride[1]" if plan["rhs_transposed"] else "b.stride[0]"
    return prepare + "\n".join(
        [
            "",
            "",
            "@cute.jit",
            (
                "def _entry(a: cute.Tensor, b: cute.Tensor, sa: cute.Tensor, sb: cute.Tensor, "
                f"workspace: cute.Tensor, output: cute.Tensor, {ENTRY_TAIL_PARAMETERS}):"
            ),
            f"    _prepare(sa, sb, workspace).launch(grid=({(threads + 255) // 256}, 1, 1), block=(256, 1, 1), stream=stream)",
            operand_view("a3", "a.iterator", m, k, "a.stride[0]"),
            operand_view("b3", "b.iterator", n, k, rhs_rows),
            operand_view("c3", "output.iterator", m, n, "output.stride[0]"),
            *scale_factor_views("cutlass.Float8E8M0FNU", mp * kp // 32, np_ * kp // 32),
            gemm_call(plan, "(alpha,)"),
            "",
        ]
    )


def _mxfp8_entry(plan: Mapping[str, object]) -> object:
    from .sm120_block_scaled_runtime import Sm120AlphaEpilogue

    return build_entry(
        plan,
        mxfp8_entry_source(plan),
        sf_vec_size=32,
        epilogue=Sm120AlphaEpilogue(),
    )


def nvfp4_scale_preparation_source(plan: Mapping[str, object]) -> tuple[str, int]:
    """The ``nvfp4`` plan's ``_prepare(sa, sb[, sbu], workspace)`` kernel and its thread count.

    Copies the per-16 E4M3 scales into the 32x4x4 blocked layout of the workspace
    (``mxfp8_prepare.blocked_scale_position``), zero padded to the ``sm120_nvfp4_workspace_shape`` extents, lhs
    first.  The plan's ``lhs_scale_address`` / ``rhs_scale_address`` (and, for gate_up, ``rhs_up_scale_address``)
    give the byte offset of the scale of (``row``, ``group``) in the ``sa`` / ``sb`` (/ ``sbu``) tensors.  The
    scales are UE4M3 (``hl.dot_scaled``'s E4M3 scales are unsigned, and the MMA reads them so): the copy clears the
    sign bit.  With ``scale_words`` a thread moves the four groups ``4q .. 4q + 3`` of a row, four contiguous bytes
    in both layouts, as the 32-bit word at byte offset ``address(row, 4q)`` (unit group strides, 4-byte rows,
    4-byte aligned bases), else one byte.  gate_up's blocked rows are the virtual rows of the gate|up interleave
    (``SM120_EPI_TILE[1]`` gate rows, then as many up rows, ...), read from ``sb`` / ``sbu``.  With ``rhs_blocked``
    the weight scales come pre-blocked (the GEMM reads them in place): ``_prepare(sa, workspace)`` copies the
    activation's alone.  Launch it with ``(threads + 255) // 256`` CTAs of 256 threads.
    """
    m, n, k = (cast("int", plan[key]) for key in ("m", "n", "k"))
    gate_up = bool(plan["gate_up"])
    words = bool(plan["scale_words"])
    blocked = bool(plan["rhs_blocked"])
    interleave = SM120_EPI_TILE[1]
    unit = 4 if words else 1
    mp, np_, kp = sm120_nvfp4_workspace_shape(m, n, k, gate_up=gate_up)
    groups, padded_groups = k // 16, kp // 32
    per_row = padded_groups // unit
    lhs_count = mp * per_row
    total = lhs_count if blocked else (mp + np_) * per_row
    element = "cutlass.Uint32" if words else "cutlass.Uint8"
    mask = "0x7F7F7F7F" if words else "0x7F"

    def load(source: str, address_key: str) -> str:
        address = str(plan[address_key])
        index = f"({address}) // 4" if words else address
        return f"{element}(cute.recast_ptr({source}.iterator, dtype={element})[{index}]) & {element}({mask})"

    weight_scales = (
        "" if blocked else f"sb: cute.Tensor, {'sbu: cute.Tensor, ' if gate_up else ''}"
    )
    lines = [
        "@cute.kernel",
        f"def _prepare(sa: cute.Tensor, {weight_scales}workspace: cute.Tensor):",
        "    linear = cutlass.Int64(cute.arch.block_idx()[0]) * 256 + cutlass.Int64(cute.arch.thread_idx()[0])",
        f"    out = cute.recast_ptr(workspace.iterator, dtype={element})",
    ]
    sides = [("lhs", m, 0, "linear")]
    if not blocked:
        sides.append(
            (
                "rhs",
                2 * n if gate_up else n,
                mp * padded_groups,
                f"linear - {lhs_count}",
            )
        )
    for side, rows, offset, slot in sides:
        # ``blocked``: the row in the blocked layout; ``row``: the scale tensor's row; ``group``: the first group.
        position = blocked_scale_position(offset, "blocked", "group", padded_groups)
        lines += [
            f"    {'if' if side == 'lhs' else 'elif'} linear < {lhs_count if side == 'lhs' else total}:",
            f"        slot = {slot}",
            f"        blocked = slot // {per_row}",
            f"        group = slot % {per_row}{f' * {unit}' if words else ''}",
            f"        sf = {element}(0)",
            f"        if blocked < {rows} and group < {groups}:",
        ]
        if side == "lhs":
            lines += [
                "            row = blocked",
                f"            sf = {load('sa', 'lhs_scale_address')}",
            ]
        elif not gate_up:
            lines += [
                "            row = blocked",
                f"            sf = {load('sb', 'rhs_scale_address')}",
            ]
        else:
            lines += [
                f"            row = blocked // {2 * interleave} * {interleave} + blocked % {interleave}",
                f"            if blocked // {interleave} % 2 == 0:",
                f"                sf = {load('sb', 'rhs_scale_address')}",
                "            else:",
                f"                sf = {load('sbu', 'rhs_up_scale_address')}",
            ]
        lines.append(f"        out[{f'({position}) // 4' if words else position}] = sf")
    return "\n".join(lines) + "\n", total


def nvfp4_entry_source(plan: Mapping[str, object]) -> str:
    """``nvfp4``: the E4M3 scale preparation + the E2M1 x E2M1 GEMM with the row-scale or gate_up epilogue.

    The packed ``uint8 [rows, K / 2]`` operands are read in place as E2M1 (row stride ``2 * stride[0]``); gate_up
    reads both weight halves through one hierarchical view of ``w_gate``: virtual row ``2 * I * j + I * h + r``
    (``I = SM120_EPI_TILE[1]``) is weight row ``h * N / 2 + I * j + r``, which the binding proves is ``w_up``'s row
    ``I * j + r`` for ``h = 1`` (``nvfp4_sm120._gate_up_adjacency``).
    """
    m, n, k = (cast("int", plan[key]) for key in ("m", "n", "k"))
    gate_up = bool(plan["gate_up"])
    interleave = SM120_EPI_TILE[1]
    prepare, threads = nvfp4_scale_preparation_source(plan)
    mp, np_, kp = sm120_nvfp4_workspace_shape(m, n, k, gate_up=gate_up)
    if gate_up:
        b_view = (
            "    b3 = cute.make_tensor(cute.recast_ptr(b.iterator, dtype=cutlass.Float4E2M1FN), cute.make_layout("
            f"(({interleave}, 2, {n // interleave}), {k}, 1), stride=((b.stride[0] * 2, b.stride[0] * {2 * n}, "
            f"b.stride[0] * {2 * interleave}), 1, b.stride[0] * {4 * n})))"
        )
    else:
        b_view = operand_view(
            "b3",
            "cute.recast_ptr(b.iterator, dtype=cutlass.Float4E2M1FN)",
            n,
            k,
            "b.stride[0] * 2",
        )
    blocked = bool(plan["rhs_blocked"])
    weight_scales = "" if blocked else f"sb, {'sbu, ' if gate_up else ''}"
    half_scales = bool(plan["half_scales"])
    return prepare + "\n".join(
        [
            "",
            "",
            "@cute.jit",
            (
                "def _entry(a: cute.Tensor, b: cute.Tensor, sa: cute.Tensor, sb: cute.Tensor, workspace: cute.Tensor, "
                "output: cute.Tensor, g: cute.Tensor, pts: cute.Tensor, "
                f"{'sbu: cute.Tensor, ' if gate_up and not blocked else ''}"
                f"{'pts_up: cute.Tensor, ' if half_scales else ''}{ENTRY_TAIL_PARAMETERS}):"
            ),
            (
                f"    _prepare(sa, {weight_scales}workspace).launch(grid=({(threads + 255) // 256}, 1, 1), "
                "block=(256, 1, 1), stream=stream)"
            ),
            operand_view(
                "a3",
                "cute.recast_ptr(a.iterator, dtype=cutlass.Float4E2M1FN)",
                m,
                k,
                "a.stride[0] * 2",
            ),
            b_view,
            operand_view("c3", "output.iterator", m, n, "output.stride[0]"),
            *scale_factor_views(
                "cutlass.Float8E4M3FN",
                mp * kp // 32,
                np_ * kp // 32,
                "sb" if blocked else None,
            ),
            gemm_call(plan, "(g, pts, pts_up)" if half_scales else "(g, pts)"),
            "",
        ]
    )


def _nvfp4_entry(plan: Mapping[str, object]) -> object:
    from .sm120_block_scaled_runtime import Sm120GateUpEpilogue
    from .sm120_block_scaled_runtime import Sm120GateUpScalesEpilogue
    from .sm120_block_scaled_runtime import Sm120RowColumnScaleEpilogue
    from .sm120_block_scaled_runtime import Sm120VectorScaleEpilogue

    tile_k = cast("int", plan["tile_k"])
    if tile_k not in sm120_nvfp4_tile_k_choices(cast("int", plan["k"])):
        raise exc.BackendUnsupported(
            "cute", f"invalid SM120 NVFP4 CTA tile K {tile_k} for K={plan['k']}"
        )
    gate_up = bool(plan["gate_up"])
    if gate_up:
        # The fold pairs the epilogue's column blocks: whole gate|up pairs per CTA tile, the plan's N / 2 a multiple
        # of a pair's output width (``nvfp4_sm120.sm120_nvfp4_operands``).
        assert SM120_TILE[1] % (2 * SM120_EPI_TILE[1]) == 0
        assert cast("int", plan["n"]) % (SM120_TILE[1] // 2) == 0
    if plan["half_scales"]:
        epilogue: Sm120Epilogue = Sm120GateUpScalesEpilogue(SM120_EPI_TILE[1])
    elif gate_up:
        epilogue = Sm120GateUpEpilogue()
    elif plan["column_pts"]:
        epilogue = Sm120RowColumnScaleEpilogue()
    else:
        epilogue = Sm120VectorScaleEpilogue()
    return build_entry(
        plan,
        nvfp4_entry_source(plan),
        sf_vec_size=16,
        epilogue=epilogue,
        tile_mnk=(SM120_TILE[0], SM120_TILE[1], tile_k),
    )


# The NVFP4 -> MXFP8 weight decode (``w4a8_sm120``) of one (row, group of 32) in the pre-pass starts from
# ``scales``, the group's two E4M3 scale bytes: ``s16`` (the scales in fp32), ``sf`` (the UE8M0 group scale byte)
# and ``p`` (2^-e in fp32) of the canonical decode's e = ceil_log2(max(s16) * (6 / 448)) in [-127, 127].  Both
# decodes then compute the same value = e4m3(fp16(e2m1 * fp16(s16 * 2^-e))).
_W4A8_GROUP_SCALE = (
    "s16 = cute.make_rmem_tensor(2, cutlass.Float32)",
    "s16.store(cute.recast_tensor(scales, cutlass.Float8E4M3FN).load().to(cutlass.Float32))",
    "ratio = cute.make_rmem_tensor(1, cutlass.Float32)",
    f"ratio[0] = cutlass.max(s16[0], s16[1]) * cutlass.Float32({W4A8_GROUP_RATIO!r})",
    "bits = cute.recast_tensor(ratio, cutlass.Int32)[0]",
    "exponent = (bits >> 23) & 255",
    "e = exponent - 127",
    "if (bits & 8388607) != 0:",
    "    e = e + 1",
    "if exponent == 0:",
    "    e = cutlass.Int32(-127)",
    "e = cutlass.max(cutlass.min(e, cutlass.Int32(127)), cutlass.Int32(-127))",
    "sf = cutlass.Uint8(e + 127)",
    "negated = cutlass.max(cutlass.min(-e, cutlass.Int32(127)), cutlass.Int32(-126))",
    "power = cute.make_rmem_tensor(1, cutlass.Int32)",
    "power[0] = (negated + 127) << 23",
    "p = cute.recast_tensor(power, cutlass.Float32)[0]",
)


def _w4a8_group_decode(weight_offset: int, k: int) -> tuple[str, ...]:
    """The "scalar" decode: one thread decodes the whole group, its 16 packed bytes (32 E2M1 values, low nibble
    first) read as four 32-bit words, in fp32 with the two fp16 roundings, and writes it with eight 32-bit stores."""
    return (
        "words = cute.recast_ptr(q.iterator, dtype=cutlass.Uint32)",
        "packed = cute.make_rmem_tensor(4, cutlass.Uint32)",
        "first = (row * q.stride[0] + pair * 16) // 4",
        "for i in cutlass.range_constexpr(4):",
        "    packed[i] = words[first + i]",
        "vals = cute.make_rmem_tensor(32, cutlass.Float32)",
        "vals.store(cute.recast_tensor(packed, cutlass.Float4E2M1FN).load().to(cutlass.Float32))",
        "mult = cute.make_rmem_tensor(2, cutlass.Float32)",
        "mult[0] = s16[0] * p",
        "mult[1] = s16[1] * p",
        "mult.store(mult.load().to(cutlass.Float16).to(cutlass.Float32))",
        "for i in cutlass.range_constexpr(32):",
        "    vals[i] = vals[i] * mult[i // 16]",
        "res = cute.make_rmem_tensor(32, cutlass.Float8E4M3FN)",
        "res.store(vals.load().to(cutlass.Float16).to(cutlass.Float32).to(cutlass.Float8E4M3FN))",
        "out = cute.recast_ptr(workspace.iterator, dtype=cutlass.Uint32)",
        "decoded = cute.recast_tensor(res, cutlass.Uint32)",
        f"first = ({weight_offset} + row * {k} + pair * 32) // 4",
        "for i in cutlass.range_constexpr(8):",
        "    out[first + i] = decoded[i]",
    )


def _w4a8_half_group_decode(weight_offset: int, k: int) -> tuple[str, ...]:
    """The "vec" decode: a thread decodes one half of the group, the 16 values that share the E4M3 scale
    ``s16[half]``: two read-only 32-bit loads, packed f16x2 arithmetic (``cvt.rn.f16x2.e2m1x2`` is exact;
    ``mul.rn.f16x2`` and ``cvt.rn.satfinite.e4m3x2.f16x2`` round as the fp32 form does, an E2M1 value times an fp16
    value being exact in fp32), one 16-byte store (``device.ptx`` rows); a warp's stores are one contiguous
    512-byte run."""
    return (
        "multiplier = s16[0]",
        "if half == 1:",
        "    multiplier = s16[1]",
        "scale = ptx.splat_f16x2(multiplier * p)",
        "source = q.iterator.toint() + (row * q.stride[0] + pair * 16 + half * 8)",
        "lo = ptx.scale_e2m1x8_to_e4m3x8(ptx.ldg_nc_b32(source), scale)",
        "hi = ptx.scale_e2m1x8_to_e4m3x8(ptx.ldg_nc_b32(source + 4), scale)",
        (
            f"ptx.stg_v4_b32(workspace.iterator.toint() + ({weight_offset} + row * {k} + pair * 32 + half * 16), "
            "lo[0], lo[1], hi[0], hi[1])"
        ),
    )


def _w4a8_prepare_prefix(
    plan: Mapping[str, object], parameters: str
) -> tuple[list[str], list[str]]:
    """The start both ``w4a8`` pre-passes share: the kernel header ``_prepare(<parameters>)`` (with ``pdl``, its
    ``griddepcontrol.launch_dependents`` as it starts) and the branch that copies the activation's UE8M0 scales into
    the blocked layout (``mxfp8_prepare.scale_copy_branch``, at kernel indentation, keyed by ``linear``)."""
    m, n, k = (cast("int", plan[key]) for key in ("m", "n", "k"))
    lhs_count, _, _ = w4a8_workspace_layout(m, n, k)
    _, _, kp = w4a8_workspace_shape(m, n, k)
    header = [
        "@cute.kernel",
        f"def _prepare({parameters}):",
        *(("    cute.arch.griddepcontrol_launch_dependents()",) if plan["pdl"] else ()),
    ]
    copy = scale_copy_branch(
        "if",
        limit=lhs_count,
        slot="linear",
        source="sa",
        rows=m,
        groups=k // 32,
        padded_groups=kp // 32,
        offset=0,
        address=str(plan["lhs_scale_address"]),
    )
    return header, copy


def w4a8_preparation_source(plan: Mapping[str, object]) -> tuple[str, int]:
    """The ``w4a8`` plan's ``_prepare(sa, q, s, workspace)`` kernel and its CTA count (``W4A8_PREPARE_THREADS``
    threads each, ``block_scaled_config.w4a8_preparation_grid``).

    A thread copies one UE8M0 activation scale byte into the 32x4x4 blocked layout (``mxfp8_prepare``'s
    ``scale_copy_branch``, as the MXFP8 plans do), or decodes one (weight row, group of 32: ``pair``) of the
    ``w4a8_workspace_shape`` extents (``decode`` "scalar", ``_w4a8_group_decode``) or one half of it ("vec" /
    "vec_gs", ``_w4a8_half_group_decode``) into the decoded E4M3 weight (row stride K) and writes the group scale
    (the even half, in "vec") at its ``blocked_scale_position`` after the activation's.  Padding rows and groups get
    zero scale bytes.  The packed weight is read in 32-bit words (the plan proved 4-byte rows; the launcher stages an
    under-aligned ``qdata`` base).  The plan's ``lhs_scale_address`` / ``rhs_scale_address`` give the byte offset of
    the scale of (``row``, ``group``) in ``sa`` (groups of 32) / ``s`` (groups of 16: a group of 32 reads groups
    ``2 * pair`` and ``2 * pair + 1``).  Offsets are 64-bit (N * K may pass 2^31).  "vec_gs" runs the "vec" threads
    as a grid-stride loop over fewer CTAs.  With ``pdl`` the kernel lets the GEMM launch
    (``griddepcontrol.launch_dependents``) as it starts; the GEMM waits for its completion before reading the
    workspace.
    """
    m, n, k = (cast("int", plan[key]) for key in ("m", "n", "k"))
    rhs_address = plan["rhs_scale_address"]
    decode = cast("str", plan["decode"])
    lhs_count, rhs_count, weight_offset = w4a8_workspace_layout(m, n, k)
    _, _, kp = w4a8_workspace_shape(m, n, k)
    groups, padded_groups = k // 32, kp // 32
    ctas, iterations = w4a8_preparation_grid(
        m, n, k, decode, cast("int", plan["num_sm"])
    )
    position = blocked_scale_position(lhs_count, "row", "pair", padded_groups)
    header, copy = _w4a8_prepare_prefix(
        plan, "sa: cute.Tensor, q: cute.Tensor, s: cute.Tensor, workspace: cute.Tensor"
    )

    if decode == "scalar":
        total = lhs_count + rhs_count
        slot = (f"slot = linear - {lhs_count}",)
        weight = _w4a8_group_decode(weight_offset, k)
        scale = (f"workspace[{position}] = sf",)
    else:
        total = lhs_count + 2 * rhs_count
        slot = (
            f"slot = (linear - {lhs_count}) // 2",
            f"half = (linear - {lhs_count}) % 2",
        )
        weight = _w4a8_half_group_decode(weight_offset, k)
        scale = ("if half == 0:", f"    workspace[{position}] = sf")
    body = [
        # ``scale_copy_branch`` renders kernel-level lines; the body is indented below.
        *textwrap.dedent("\n".join(copy)).splitlines(),
        f"elif linear < {total}:",
        *(f"    {line}" for line in slot),
        f"    row = slot // {padded_groups}",
        f"    pair = slot % {padded_groups}",
        "    sf = cutlass.Uint8(0)",
        f"    if row < {n} and pair < {groups}:",
        "        scale_bytes = cute.recast_ptr(s.iterator, dtype=cutlass.Uint8)",
        "        scales = cute.make_rmem_tensor(2, cutlass.Uint8)",
        "        group = pair * 2",
        f"        scales[0] = scale_bytes[{rhs_address}]",
        "        group = pair * 2 + 1",
        f"        scales[1] = scale_bytes[{rhs_address}]",
        *(f"        {line}" for line in (*_W4A8_GROUP_SCALE, *weight)),
        *(f"    {line}" for line in scale),
    ]
    cta = "cutlass.Int64(cute.arch.block_idx()[0])"
    tid = "cutlass.Int64(cute.arch.thread_idx()[0])"
    lines = list(header)
    if iterations == 1:
        lines.append(f"    linear = {cta} * {W4A8_PREPARE_THREADS} + {tid}")
        lines += (f"    {line}" for line in body)
    else:
        lines += [
            f"    for iteration in cutlass.range({iterations}, unroll=1):",
            f"        cta = cutlass.Int64(iteration) * {ctas} + {cta}",
            f"        linear = cta * {W4A8_PREPARE_THREADS} + {tid}",
        ]
        lines += (f"        {line}" for line in body)
    return "\n".join(lines) + "\n", ctas


def w4a8_predecoded_preparation_source(plan: Mapping[str, object]) -> tuple[str, int]:
    """The ``w4a8`` plan's ``_prepare(sa, workspace)`` kernel of a pre-decoded weight and its CTA count: the
    activation scales alone, as ``w4a8_preparation_source`` copies them (the GEMM reads the weight and its blocked
    group scales in place)."""
    m, n, k = (cast("int", plan[key]) for key in ("m", "n", "k"))
    lhs_count, _, _ = w4a8_workspace_layout(m, n, k)
    header, copy = _w4a8_prepare_prefix(plan, "sa: cute.Tensor, workspace: cute.Tensor")
    lines = [
        *header,
        (
            f"    linear = cutlass.Int64(cute.arch.block_idx()[0]) * {W4A8_PREPARE_THREADS}"
            " + cutlass.Int64(cute.arch.thread_idx()[0])"
        ),
        *copy,
    ]
    return "\n".join(lines) + "\n", -(-lhs_count // W4A8_PREPARE_THREADS)


def w4a8_entry_source(plan: Mapping[str, object]) -> str:
    """``w4a8``: the pre-pass (activation scales, weight decode) + the E4M3 x E4M3 GEMM of the activation and
    the decoded weight in the workspace, with the column-scale epilogue (``epilogue_args == (col_scale,)``).  A
    ``predecoded`` weight (``sm120_prepared_scales``) is the GEMM's ``b`` operand itself, its blocked group scales
    (``sb``) the GEMM's ``sfb``: the pre-pass copies the activation scales alone."""
    m, n, k = (cast("int", plan[key]) for key in ("m", "n", "k"))
    lhs_count, rhs_count, weight_offset = w4a8_workspace_layout(m, n, k)
    predecoded = bool(plan["predecoded"])
    if predecoded:
        prepare, ctas = w4a8_predecoded_preparation_source(plan)
        launch, weight, weight_rows = (
            "_prepare(sa, workspace)",
            "b.iterator",
            "b.stride[0]",
        )
    else:
        prepare, ctas = w4a8_preparation_source(plan)
        launch = "_prepare(sa, b, sb, workspace)"
        weight, weight_rows = f"workspace.iterator + {weight_offset}", str(k)
    return prepare + "\n".join(
        [
            "",
            "",
            "@cute.jit",
            (
                "def _entry(a: cute.Tensor, b: cute.Tensor, sa: cute.Tensor, sb: cute.Tensor, workspace: cute.Tensor, "
                f"output: cute.Tensor, col_scale: cute.Tensor, {ENTRY_TAIL_PARAMETERS}):"
            ),
            (
                f"    {launch}.launch(grid=({ctas}, 1, 1), "
                f"block=({W4A8_PREPARE_THREADS}, 1, 1), stream=stream)"
            ),
            operand_view(
                "a3",
                "cute.recast_ptr(a.iterator, dtype=cutlass.Float8E4M3FN)",
                m,
                k,
                "a.stride[0]",
            ),
            operand_view(
                "b3",
                f"cute.recast_ptr({weight}, dtype=cutlass.Float8E4M3FN)",
                n,
                k,
                weight_rows,
            ),
            operand_view("c3", "output.iterator", m, n, "output.stride[0]"),
            *scale_factor_views(
                "cutlass.Float8E8M0FNU",
                lhs_count,
                rhs_count,
                "sb" if predecoded else None,
            ),
            gemm_call(plan, "(col_scale,)"),
            "",
        ]
    )


def _w4a8_entry(plan: Mapping[str, object]) -> object:
    # Function-local like ``build_entry``'s imports (they import cutlass); the emitter's ``source_dependencies``
    # declare both modules, as the walk over the exec'd entry cannot reach them.
    from .device import ptx
    from .sm120_block_scaled_runtime import Sm120ColumnScaleEpilogue
    from .sm120_block_scaled_runtime import Sm120Schedule

    return build_entry(
        plan,
        w4a8_entry_source(plan),
        sf_vec_size=32,
        epilogue=Sm120ColumnScaleEpilogue(),
        schedule=Sm120Schedule(
            swizzle_size=cast("int", plan["swizzle"]),
            raster_along_m=bool(plan["raster_m"]),
            pdl=bool(plan["pdl"]),
        ),
        namespace={"ptx": ptx},
    )


# Plan ``format`` -> host entry builder.
ENTRY_BUILDERS: dict[str, Callable[[Mapping[str, object]], object]] = {
    "mxfp8": _mxfp8_entry,
    "nvfp4": _nvfp4_entry,
    "w4a8": _w4a8_entry,
}


def make_sm120_entry(plan: Mapping[str, object]) -> object:
    """The host entry of an SM120 block-scaled wrapper plan."""
    return ENTRY_BUILDERS[cast("str", plan["format"])](plan)
