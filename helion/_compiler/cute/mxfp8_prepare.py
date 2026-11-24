"""Pack live E8M0 scale bytes while native MXFP8 TMA reads original operands."""

from __future__ import annotations

import hashlib
import importlib
import linecache
from typing import TYPE_CHECKING
from typing import Any
from typing import cast

from .block_scaled_config import block_scaled_workspace_shape

if TYPE_CHECKING:
    from collections.abc import Mapping


def _plan_int(plan: Mapping[str, object], key: str, default: int) -> int:
    """Read an integer coordinate without coercing malformed plan metadata."""
    value = plan.get(key, default)
    if type(value) is not int:
        raise ValueError(f"MXFP8 plan coordinate {key!r} must be an integer")
    return value


def blocked_scale_position(
    offset: int, row: str, group: str, padded_groups: int
) -> str:
    """The workspace byte of scale (``row``, ``group``), ``offset`` bytes into the workspace, in the 32x4x4 blocked
    scale-factor layout the block-scaled MMAs read: 512-byte atoms of 128 rows by 4 groups, ``padded_groups // 4``
    atoms per 128-row band; in an atom, row ``r`` starts at byte ``(r % 32) * 16 + (r % 128) // 32 * 4`` and holds
    its 4 groups in consecutive bytes.  ``row`` and ``group`` name kernel variables."""
    return (
        f"{offset} + ({row} // 128 * {padded_groups // 4} + {group} // 4) * 512 + ({row} % 32) * 16"
        f" + (({row} % 128) // 32) * 4 + {group} % 4"
    )


def scale_copy_branch(
    keyword: str,
    *,
    limit: int,
    slot: str,
    source: str,
    rows: int,
    groups: int,
    padded_groups: int,
    offset: int,
    address: str,
) -> list[str]:
    """The ``{keyword} linear < {limit}:`` branch of a ``_prepare`` kernel that copies one operand's scale bytes:
    thread ``slot`` copies the byte of (``row``, ``group``) at byte offset ``address`` of ``source`` (zero outside
    ``rows`` x ``groups``: the padding) to its ``blocked_scale_position`` after ``offset``."""
    return [
        f"    {keyword} linear < {limit}:",
        f"        slot = {slot}",
        f"        row = slot // {padded_groups}",
        f"        group = slot % {padded_groups}",
        "        sf = cutlass.Uint8(0)",
        f"        if row < {rows} and group < {groups}:",
        f"            sf = cutlass.Uint8(cute.recast_ptr({source}.iterator, dtype=cutlass.Uint8)[{address}])",
        f"        position = {blocked_scale_position(offset, 'row', 'group', padded_groups)}",
        "        workspace[position] = sf",
    ]


def scale_preparation_source(
    m: int,
    n: int,
    k: int,
    bn: int,
    bk: int,
    lhs_scale_address: str,
    rhs_scale_address: str,
    *,
    pdl: bool = False,
) -> tuple[str, int]:
    """The ``_prepare(sa, sb, workspace)`` kernel and its thread count.

    One thread per workspace byte copies a per-32 E8M0 scale byte (``row``, ``group``; the addresses are byte
    offsets into the scale tensors in those names) unchanged into the 32x4x4 blocked scale-factor layout (the MMA
    reads UE8M0: byte 255 is NaN), zero padded to the ``block_scaled_workspace_shape`` extents: lhs scales first, rhs
    scales after them (``scale_copy_branch``).  Launch it with ``(threads + 255) // 256`` CTAs of 256 threads.
    """
    mp, np, kp = block_scaled_workspace_shape(m, n, k, bn, bk)
    groups, padded_groups = k // 32, kp // 32
    lhs_count = mp * padded_groups
    total = (mp + np) * padded_groups
    lines = [
        "@cute.kernel",
        "def _prepare(sa: cute.Tensor, sb: cute.Tensor, workspace: cute.Tensor):",
        *(("    cute.arch.griddepcontrol_launch_dependents()",) if pdl else ()),
        "    linear = cutlass.Int64(cute.arch.block_idx()[0]) * 256 + cutlass.Int64(cute.arch.thread_idx()[0])",
    ]
    lines += [
        *scale_copy_branch(
            "if",
            limit=lhs_count,
            slot="linear",
            source="sa",
            rows=m,
            groups=groups,
            padded_groups=padded_groups,
            offset=0,
            address=lhs_scale_address,
        ),
        *scale_copy_branch(
            "elif",
            limit=total,
            slot=f"linear - {lhs_count}",
            source="sb",
            rows=n,
            groups=groups,
            padded_groups=padded_groups,
            offset=lhs_count,
            address=rhs_scale_address,
        ),
    ]
    return "\n".join(lines) + "\n", total


def scale_byte_offset(row_stride: int, group_stride: int, *, packed_words: bool) -> str:
    """The byte offset of the scale of (``row``, ``group``) the scale preparations read, in a scale tensor of
    element strides (``row_stride``, ``group_stride``): one byte per group ([rows, groups]: E8M0 ``uint8`` /
    ``float8_e8m0fnu``, or NVFP4's E4M3 bytes), or ``packed_words``: int32 words of four groups ([rows,
    ceil(groups / 4)], low byte first).  The SM100 MXFP8 plan and the SM120 plans address their scales with it."""
    if packed_words:
        return f"row * {row_stride * 4} + (group // 4) * {group_stride * 4} + group % 4"
    return f"row * {row_stride} + group * {group_stride}"


def exec_entry(source: str, tag: str, namespace: dict[str, Any]) -> object:
    """Execute a rendered host-entry module and return its ``_entry``.

    The file name carries the source hash and the source is registered in ``linecache`` (the CuTe DSL reads a
    ``@cute.jit`` function's source back through it), and dropped again when the module fails to execute.
    """
    filename = f"<{tag}:{hashlib.sha256(source.encode()).hexdigest()}>"
    linecache.cache[filename] = (
        len(source),
        None,
        source.splitlines(keepends=True),
        filename,
    )
    try:
        exec(compile(source, filename, "exec"), namespace)
    except BaseException:
        linecache.cache.pop(filename, None)
        raise
    return namespace["_entry"]


def preparation_source(plan: Mapping[str, object]) -> str:
    m, n, k, bn, bk = [cast("int", plan[key]) for key in ("m", "n", "k", "bn", "bk")]
    prepare, total = scale_preparation_source(
        m,
        n,
        k,
        bn,
        bk,
        str(plan["lhs_scale_address"]),
        str(plan["rhs_scale_address"]),
        pdl=bool(plan.get("pdl")),
    )
    lines = [prepare.rstrip("\n")]
    rhs = (
        f"cute.make_tensor(b.iterator, cute.make_layout(({n}, {k}), stride=(b.stride[1], b.stride[0])))"
        if plan["rhs_transposed"]
        else "b"
    )
    lines += [
        "",
        "@cute.jit",
        "def _entry(a: cute.Tensor, b: cute.Tensor, sa: cute.Tensor, sb: cute.Tensor, workspace: cute.Tensor, output: cute.Tensor, alpha: cutlass.Float32, stream: CUstream):",
        *(
            []
            if plan.get("fused_scales")
            else [
                f"    _prepare(sa, sb, workspace).launch(grid=({(total + 255) // 256}, 1, 1), block=(256, 1, 1), stream=stream)"
            ]
        ),
        f"    rhs = {rhs}",
        *(
            [
                f"    transposed_output = cute.make_tensor(output.iterator, cute.make_layout(({n}, {m}), stride=(output.stride[1], output.stride[0])))",
                "    _consumer.mxfp8_packed(rhs, a, sb, sa, transposed_output, alpha, stream)",
            ]
            if plan.get("swap_ab")
            else [
                (
                    "    _consumer.mxfp8_packed(a, rhs, sa, sb, output, alpha, stream)"
                    if plan.get("fused_scales")
                    else "    _consumer.mxfp8(a, rhs, workspace, output, alpha, stream)"
                ),
            ]
        ),
    ]
    return "\n".join(lines) + "\n"


def make_mxfp8_entry(plan: Mapping[str, object]) -> object:
    import cutlass
    import cutlass.cute as cute

    from .block_scaled_runtime import Sm100BlockScaledGemm

    source = preparation_source(plan)
    namespace: dict[str, Any] = {
        "cutlass": cutlass,
        "cute": cute,
        "CUstream": importlib.import_module("cuda.bindings.driver").CUstream,
        "_consumer": Sm100BlockScaledGemm(
            cast("int", plan["n"] if plan.get("swap_ab") else plan["m"]),
            cast("int", plan["m"] if plan.get("swap_ab") else plan["n"]),
            cast("int", plan["k"]),
            cast("int", plan["bn"]),
            cast("int", plan["bk"]),
            cast("int", plan["stages"]),
            cast("int", plan["cluster_m"]),
            cast("bool", plan["persistent"]),
            cast("int", plan["num_sm"]),
            tuple(
                {
                    "torch.float16": cutlass.Float16,
                    "torch.bfloat16": cutlass.BFloat16,
                    "torch.float32": cutlass.Float32,
                }[name]
                for name in cast("tuple[str,...]", plan["round_dtypes"])
            ),
            operand_format="mxfp8",
            fused_scales=bool(plan.get("fused_scales", False)),
            sf_tma=bool(plan.get("sf_tma", False)),
            sf_inplace=bool(plan.get("sf_inplace", False)),
            accumulator_stages=cast("int", plan.get("accumulator_stages", 1)),
            prefetch_output_registers=cast(
                "bool", plan.get("prefetch_output_registers", False)
            ),
            tma_output=cast("bool", plan.get("tma_output", False)),
            compact_m=bool(plan.get("compact_m", False)),
            logical_m_per_cta=_plan_int(plan, "logical_m_per_cta", 128),
            lhs_scale_row_stride=_plan_int(
                plan,
                "rhs_scale_row_stride"
                if plan.get("swap_ab")
                else "lhs_scale_row_stride",
                1,
            ),
            lhs_scale_column_stride=_plan_int(
                plan,
                "rhs_scale_column_stride"
                if plan.get("swap_ab")
                else "lhs_scale_column_stride",
                0,
            ),
            rhs_scale_row_stride=_plan_int(
                plan,
                "lhs_scale_row_stride"
                if plan.get("swap_ab")
                else "rhs_scale_row_stride",
                1,
            ),
            rhs_scale_column_stride=_plan_int(
                plan,
                "lhs_scale_column_stride"
                if plan.get("swap_ab")
                else "rhs_scale_column_stride",
                0,
            ),
            pdl=bool(plan.get("pdl", False)),
        ),
    }
    return exec_entry(source, "helion_mxfp8", namespace)
