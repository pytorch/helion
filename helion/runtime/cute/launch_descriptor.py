"""Per-kernel launch facts of a compiled CuTe kernel, derived once.

The compiler renders a kernel's wrapper plans (``_helion_cute_wrapper_plans``)
and a few launch attributes (``_helion_cute_cluster_shape``,
``_helion_cute_use_pdl``, ...) into the generated module as plain assignments;
the launcher used to re-derive the constants it needs from the plan list on
every slow-path launch.  :class:`CuteLaunchDescriptor` computes the
plan-derived constants once per plan list -- which plans are present (and
that the singleton kinds are singletons), which operands the staged plan
kinds address with 16-byte instructions, which static TensorMaps the dense
tcgen05 plans build, whether the plans bake tensor shapes -- and
:func:`cute_launch_descriptor` caches it on the kernel keyed
on the identity of the plan list object (tests reassign the attribute on a
live kernel).  The launch attributes read live: tests set them after the
first use and ``_helion_cute_source_hash`` is assigned after module load.
The descriptor also holds the element types that the kernel names for its
tensors, which the launcher compares a launch's tensors with: the types of
the plans, and those that a native module without a plan for its tensors
states itself (``_helion_cute_compiled_dtypes``, read where the descriptor
is built: the generated module assigns it where it defines the kernel).
Leaf module: imports ``helion.exc`` and ``plan_facts`` only.
"""

from __future__ import annotations

from contextlib import suppress
from dataclasses import dataclass
from typing import TYPE_CHECKING
from typing import Any
from typing import cast

from ... import exc
from .plan_facts import tcgen05_has_worklist_tensormaps
from .plan_facts import tcgen05_plan_orientation
from .plan_facts import tcgen05_static_tensor_maps
from .plan_facts import uses_dedicated_mxfp8_consumer

if TYPE_CHECKING:
    from collections.abc import Mapping
    from collections.abc import Sequence

    from .plan_facts import Tcgen05StaticTensorMap


def cluster_shape_from_wrapper_plans(
    wrapper_plans: Sequence[dict[str, object]],
) -> tuple[int, int, int] | None:
    cluster_m = 1
    cluster_n = 1
    for plan in wrapper_plans:
        if plan.get("kind") != "tcgen05_ab_tma":
            continue
        plan_cluster_m = plan.get("cluster_m", 1)
        plan_cluster_n = plan.get("cluster_n", 1)
        assert isinstance(plan_cluster_m, int)
        assert isinstance(plan_cluster_n, int)
        cluster_m = max(cluster_m, plan_cluster_m)
        cluster_n = max(cluster_n, plan_cluster_n)
    if cluster_m * cluster_n <= 1:
        return None
    return (cluster_m, cluster_n, 1)


def cooperative(cute_kernel: object) -> bool:
    """Whether all CTAs must be resident for a generated grid join."""
    return getattr(cast("Any", cute_kernel), "_helion_cute_cooperative", False) is True


def use_pdl(cute_kernel: object) -> bool:
    """Whether the generated kernel asked for programmatic dependent launch.

    The device function then waits (``griddepcontrol_wait``) before its first
    global memory access, so the launch and prologue overlap the previous
    kernel in the stream.
    """
    return getattr(cast("Any", cute_kernel), "_helion_cute_use_pdl", False) is True


def min_blocks_per_mp(
    cute_kernel: object, wrapper_plans: Sequence[dict[str, object]] = ()
) -> int | None:
    """The ``min_blocks_per_mp`` (ptxas ``minnctapersm``) to launch
    ``cute_kernel`` with, ``None`` for none.

    An emitter's ``_helion_cute_min_blocks_per_mp`` wins.  The fa4 flash
    topology otherwise declares one CTA per SM: ptxas honors the kernel's
    ``setmaxnreg`` register reallocation (the softmax warps' 200-register
    grant) only when the kernel declares ``min_blocks_per_mp``, and fa4 holds
    one CTA per SM anyway (512 threads, TMEM, shared memory near the cap).
    The 256-thread ws_overlap topology runs two CTAs per SM and declares
    none.
    """
    explicit = getattr(cast("Any", cute_kernel), "_helion_cute_min_blocks_per_mp", None)
    if type(explicit) is int and explicit > 0:
        return explicit
    if any(plan.get("topology") == "fa4" for plan in wrapper_plans):
        return 1
    return None


# ``CU_SHAREDMEM_CARVEOUT_DEFAULT``: the driver's own "no preference" value of
# ``CU_FUNC_ATTRIBUTE_PREFERRED_SHARED_MEMORY_CARVEOUT``.
DRIVER_DEFAULT_SMEM_CARVEOUT = -1


def preferred_smem_carveout(
    cute_kernel: object, wrapper_plans: Sequence[dict[str, object]] = ()
) -> int | None:
    """The ``preferred_smem_carveout`` to pass the CuTe DSL's launch of
    ``cute_kernel``, ``None`` for none.

    A launch with ``min_blocks_per_mp`` above 1 passes
    ``DRIVER_DEFAULT_SMEM_CARVEOUT``.  Without a preference the DSL has the
    compiler size the kernel's carveout from the launch's dynamic shared
    memory alone, which leaves out the static allocations (``alloc_smem``
    tiles, the cross-warp reduce buffers) and caps the CTAs per SM at what
    fits in that carveout.  Any preference stops that calculation, and the
    driver sizes the carveout for the occupancy the other limits allow; -1
    is the driver's own "no preference", should a DSL apply the value.
    """
    min_blocks = min_blocks_per_mp(cute_kernel, wrapper_plans)
    if min_blocks is not None and min_blocks > 1:
        return DRIVER_DEFAULT_SMEM_CARVEOUT
    return None


def cluster_shape(
    cute_kernel: object, wrapper_plans: Sequence[dict[str, object]]
) -> tuple[int, int, int] | None:
    explicit_cluster_shape = getattr(
        cast("Any", cute_kernel), "_helion_cute_cluster_shape", None
    )
    if explicit_cluster_shape is not None:
        if (
            isinstance(explicit_cluster_shape, tuple)
            and len(explicit_cluster_shape) == 3
            and all(isinstance(dim, int) for dim in explicit_cluster_shape)
        ):
            return cast("tuple[int, int, int]", explicit_cluster_shape)
        raise exc.BackendUnsupported(
            "cute",
            f"invalid _helion_cute_cluster_shape: {explicit_cluster_shape!r}",
        )
    return cluster_shape_from_wrapper_plans(wrapper_plans)


def wrapper_plan_bakes_tensor_shapes(plan: dict[str, object]) -> bool:
    """Whether this launch plan supports the guarded static-layout schema.

    This is a separate veto from host_metadata.can_bake_tensor_shapes, which
    checks the lowering's matmul/collective ownership. Both must permit baking;
    their allowlists are not interchangeable (for example, partial TMA tiles).
    """
    kind = str(plan.get("kind", ""))
    if kind == "bf16_kv_attention" and plan.get("lq") is None:
        # A runtime-length launch takes the query's length and the query's and
        # output's strides from the runtime layout parameters.
        return False
    if kind in {
        # Paged attention uses the guarded shape/stride schema. The alias
        # guard is shared by all MMA-DAG kernels and contributes no runtime-
        # layout requirement; alias-only plans can therefore specialize too.
        # A grouped worklist carries the same guard under its own family.
        "helion_paged_attention",
        "helion_mma_dag_alias",
        # Scalar Int64 workspace pointer sized from compile-time constants;
        # imposes no runtime-layout requirement on the GEMM operands.
        "helion_tcgen05_side_k_stats",
        "helion_small_biased_attention",
        "helion_flash_row_mma",
        "helion_warp_mma_gemm",
        "helion_register_subblocks",
        "chunk_prepare_tma",
        "chunk_recurrence_sm100",
        "chunk_recurrence_warp_dv4",
        "gdn_recurrence_sm100",
        "gathered_mma_tma",
        "block_scaled_mma",
        "block_scaled_warp_mma_sm120",
        # whole-root plan over exact input metadata (a static-length one, above); its standalone launch reads no
        # device-kernel layout
        "bf16_kv_attention",
        "ragged_k_sm100",
    }:
        return True
    if not kind.startswith("tcgen05"):
        return False
    if kind != "tcgen05_ab_tma":
        return True
    # Pure-TMA clipped-edge plans (``cute_mma`` sets ``tma_clipped_edges`` when
    # every A/B load and D output store routes through hardware-clipping TMA
    # descriptors with no SIMT fringe store or scalar K-tail fallback) only need
    # static integer extents and blocks (excluding size-1 M/N extents, whose
    # static mode collapses in CuTe's TMA coordinate tensor): baking their
    # layouts eliminates constant-bank stride loads and keeps TMA coordinates
    # 32-bit for bulk ``cute.prefetch``.
    if plan.get("tma_clipped_edges") is True:
        return all(
            type(plan.get(key)) is int and cast("int", plan.get(key)) > minimum
            for key, minimum in (
                ("m_size", 1),
                ("n_size", 1),
                ("k_total_size", 0),
                ("bm", 0),
                ("bn", 0),
                ("bk", 0),
            )
        )
    # A row-union plan records its extents in MMA order already (``cute_mma``
    # swaps them with the profile), so only the plain N,M plan pairs the
    # problem extents crosswise with the MMA tile.
    extent_blocks = (
        (("n_size", "bm"), ("m_size", "bn"), ("k_total_size", "bk"))
        if tcgen05_plan_orientation(plan) == "nm" and "row_union_schedule" not in plan
        else (("m_size", "bm"), ("n_size", "bn"), ("k_total_size", "bk"))
    )
    for extent_key, block_key in extent_blocks:
        extent = plan.get(extent_key)
        block = plan.get(block_key)
        if type(extent) is not int or type(block) is not int or extent % block:
            return False
    return True


# Wrapper plans whose device bodies address the named tensors with 16-byte-wide
# instructions: TMA tensor maps over q/k/v (and the outputs the epilogues store
# or reduce through TMA), 128-bit copies of the output tile, the row programs'
# 16-byte packets. A TMA descriptor encodes its global address in 16-byte
# units, and the CuTe DSL builds one over a pointer whose assumed alignment
# is only 8 bytes without complaint: the base is rounded down to 16 bytes and
# every tile reads (or writes) 8 bytes before the tensor, giving a wrong
# result instead of a fault. ``default_cute_launcher`` therefore stages an
# under-aligned binding of these operands through a 16-byte-aligned copy and
# copies the outputs back after the launch. Values are (input index keys,
# output index keys); the flash kinds add their ``epi_aux{i}_idx`` inputs.
STAGED_PLAN_OPERANDS: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "helion_flash": (
        ("q_idx", "k_idx", "v_idx", "bias_idx", "alibi_idx", "document_idx"),
        ("o_idx", "lse_idx", "row_max_idx"),
    ),
    "helion_flash_row_mma": (
        ("q_idx", "k_idx", "v_idx", "bias_idx"),
        ("o_idx", "lse_idx"),
    ),
    "helion_flash_gated": (("q_idx", "k_idx", "v_idx"), ("o_idx",)),
    "helion_flash_gated_row_mma": (("q_idx", "k_idx", "v_idx"), ("o_idx",)),
    "helion_flash_bwd": (
        ("q_idx", "k_idx", "v_idx", "do_idx", "lse_idx", "delta_idx"),
        ("dq_idx", "dk_idx", "dv_idx"),
    ),
    "helion_flash_bwd_row_mma": (
        ("q_idx", "k_idx", "v_idx", "do_idx", "lse_idx", "delta_idx"),
        ("dq_idx", "dk_idx", "dv_idx"),
    ),
    # The GEMM's A/B TMA loads and C TMA store.  A format lists more in its ``aligned_inputs`` (``_staged_operands``):
    # scale words its preparation reads 32 bits at a time, caller-owned blocked scales the GEMM reads by TMA.
    "block_scaled_warp_mma_sm120": (("lhs_idx", "rhs_idx"), ("out_idx",)),
    # 16-byte q / K-code / gate loads and output / code stores, 8-byte V-code loads, u16 K-scale pairs (the V
    # scales and the MXFP8 scales are single bytes; the fp32 row scales and the int32 positions are
    # element-aligned)
    "nvfp4_attention_sm120": (
        (
            "attn_q_idx",
            "attn_kq_idx",
            "attn_ks_idx",
            "attn_vq_idx",
            "attn_gate_idx",
        ),
        ("attn_out_idx", "attn_mx_codes_idx"),
    ),
    # 16-byte q / K / V loads and output stores (the int32 segment table is element-aligned)
    "bf16_kv_attention": (
        ("attn_q_idx", "attn_k_idx", "attn_v_idx"),
        ("attn_out_idx",),
    ),
    # 16-byte A / B operand loads and output stores (offsets and optional gather idx are element-aligned)
    "ragged_k_sm100": (
        ("rk_a_idx", "rk_b_idx"),
        ("rk_out_idx",),
    ),
}
STAGED_OPERAND_ALIGNMENT = 16

# Whole-root plans that pass host-encoded TensorMap descriptor addresses as
# scalar wrapper arguments.  Their descriptor payload embeds the tensor data
# pointers, so patching only the ordinary tensor-pointer slots would leave a
# fast relaunch aimed at the first invocation's buffers; they stay on the
# pointer-keyed launch cache until the fastpath can also rebuild or patch raw
# TensorMap descriptors.  The SM100 block-scaled entry (``block_scaled_mma``)
# is not one of them, and its launch holds no state of one call that the
# relaunch's guards do not see: it takes its tensors as tensors (the
# workspace among them) and encodes their TensorMaps in the compiled host
# function, at every launch, and an operand below its alignment misses the
# relaunch's guard, so the marshalled path stages it as before.  The SM120
# entry stays listed until a relaunch of it has been run on that hardware.
FASTPATH_EXCLUDED_KINDS = frozenset(
    {
        "chunk_prepare_tma",
        "chunk_recurrence_sm100",
        "chunk_recurrence_warp_dv4",
        "gdn_recurrence_sm100",
        "gathered_mma_tma",
        "block_scaled_warp_mma_sm120",
    }
)


def block_scaled_aligned_inputs(plan: Mapping[str, object]) -> tuple[str, ...]:
    """Index keys of a block-scaled plan's inputs read with an alignment
    assumption. The fused consumer TMAs each packed operand and its scales,
    including dual-B's second weights. Linear preparation reads sides with
    a proved qword recipe as 8-byte words."""
    if uses_dedicated_mxfp8_consumer(plan):
        if plan.get("sf_tma") is True:
            return ("lhs_idx", "rhs_idx", "lhs_scale_idx", "rhs_scale_idx")
        return ("lhs_idx", "rhs_idx")
    if plan.get("prepare") == "fused":
        inputs = ("lhs_idx", "rhs_idx", "lhs_scale_idx", "rhs_scale_idx")
        return (
            (*inputs, "rhs1_idx", "rhs1_scale_idx")
            if plan.get("dual_b") is True
            else inputs
        )
    return tuple(
        f"{side}_idx"
        for side in ("lhs", "rhs")
        if plan.get(f"{side}_qword_address") is not None
    )


def _staged_operands(
    plans: Sequence[dict[str, object]],
) -> tuple[tuple[int, bool], ...]:
    """The (argument index, is_output) operands the kernel's plans stage."""
    operands: dict[int, bool] = {}
    for plan in plans:
        kind = str(plan.get("kind"))
        roles = STAGED_PLAN_OPERANDS.get(kind)
        if kind == "block_scaled_mma":
            roles = (block_scaled_aligned_inputs(plan), ())
            if plan.get("tma_output") is True:
                roles = (roles[0], ("out_idx",))
        elif kind == "bf16_kv_attention" and plan.get("kv_format"):
            # a packed storage's (q4_gs32_zpf16, NVFP4) K and V are the codes views of the storage, whose staged copies
            # would not keep the pairs or scales the launch reads past each row's codes (the host code stages an
            # under-aligned storage whole: ``q4_kv_views.checked_q4_kv_views``, ``checked_nvfp4_kv_views``); a
            # runtime-length launch reads the query and writes the output in 16-bit units
            roles = (
                ((), ())
                if plan.get("lq") is None
                else (("attn_q_idx",), ("attn_out_idx",))
            )
        elif kind == "bf16_kv_attention" and plan.get("lq") is None:
            # a runtime-length launch reads the query and writes the output in 16-bit units
            roles = (("attn_k_idx", "attn_v_idx"), ())
        elif kind == "block_scaled_warp_mma_sm120":
            # A format's own aligned reads (``aligned_inputs``: the nvfp4 plan's 32-bit scale words, the nvfp4 and
            # w4a8 plans' pre-blocked weight scales).
            inputs, outputs = STAGED_PLAN_OPERANDS[kind]
            extra = cast("tuple[str, ...]", plan.get("aligned_inputs", ()))
            roles = (inputs + extra, outputs)
        if roles is None:
            continue
        input_keys, output_keys = roles
        if kind in ("helion_flash", "helion_flash_row_mma"):
            aux_count = plan.get("epi_aux_count", 0)
            assert isinstance(aux_count, int)
            input_keys += tuple(f"epi_aux{i}_idx" for i in range(aux_count))
        for keys, is_output in ((input_keys, False), (output_keys, True)):
            for key in keys:
                index = plan.get(key)
                if isinstance(index, int):
                    operands[index] = operands.get(index, False) or is_output
    return tuple(operands.items())


# The wrapper plans whose MMA is built for an element type, with the two
# operands it reads: a dense or grouped kernel's A/B plan and the two kinds of
# the flat grouped template, which share its emitter.
TCGEN05_OPERAND_PLAN_KINDS = frozenset(
    {"tcgen05_ab_tma", "tcgen05_grouped_rna", "tcgen05_grouped_tma_rn"}
)

# The forward attention plans that name tensors and one element type
# (``dtype``): the fused forward body, the row program, the small biased body,
# the gated body and the gated row program. Each names its query, keys, values
# and output, which are of that type. A plan names more tensors where its
# kernel has them, and these are read as well: a tensor bias, which is of that
# type; the log-sum-exp output, the row maxima and the ALiBi slopes, which are
# FP32 for every kernel of these kinds; and the inputs of a row epilogue, each
# with the type that the plan names for it (``epi_aux{i}_dtype``).
ATTENTION_PLAN_KINDS = frozenset(
    {
        "helion_flash",
        "helion_flash_row_mma",
        "helion_small_biased_attention",
        "helion_flash_gated",
        "helion_flash_gated_row_mma",
    }
)

# The backward attention plans, the fused kernels' and the row program's. Each
# names nine tensors and one element type: the type of the query, the keys,
# the values and the gradients of the output, of the keys and of the values.
# The log-sum-exp, delta and the gradient of the query are FP32 for every
# kernel of these kinds: a plan is written for no other types.
ATTENTION_BACKWARD_PLAN_KINDS = frozenset(
    {"helion_flash_bwd", "helion_flash_bwd_row_mma"}
)


def _compiled_dtypes(
    plans: Sequence[dict[str, object]], stated: Mapping[int, str] | None
) -> tuple[tuple[int, tuple[str, ...]], ...]:
    """An argument's position with the element types that the kernel names
    for it, as generated code names a tensor of each.

    A plan that names a tensor argument and the element type its kernel was
    compiled for is read here. Of the tcgen05 matmul family: an operand plan
    names its two operands and the type the MMA reads them in (the MMA's own
    name for FP32 operands, TFloat32, is the tensors' Float32), an output
    descriptor its output and the type it is stored in (a static layout with
    a tail in one direction has two descriptors of its output), the TensorMap
    of an auxiliary input that input and the type it is loaded in. Of
    attention: a plan of ``ATTENTION_PLAN_KINDS`` names its query, keys,
    values and output and the type of the four (``dtype``), and where the
    kernel has them a bias of that type, an FP32 log-sum-exp, row maxima and
    slopes, and the inputs of a row epilogue, each with its own type; a plan
    of ``ATTENTION_BACKWARD_PLAN_KINDS`` names six tensors of its type and
    three that its kind takes in FP32. A plan of another kind names nothing
    here.

    ``stated`` is what a native module without a plan for its tensors states
    of them itself (``_helion_cute_compiled_dtypes``: position to type), or
    ``None``. Where two sources name one argument in two types, both are
    kept: a launch may hold a tensor of either."""
    compiled: dict[int, set[str]] = {}
    for plan in plans:
        kind = plan.get("kind")
        if kind in TCGEN05_OPERAND_PLAN_KINDS:
            operands = plan.get("input_dtype")
            if operands == "cutlass.TFloat32":
                operands = "cutlass.Float32"
            lhs_dtype = plan.get("a_source_dtype") or operands
            rhs_dtype = plan.get("b_source_dtype") or operands
            named = []
            prologue_side = plan.get("prologue_side")
            if prologue_side not in ("A", "AB"):
                named.append((plan.get("lhs_idx"), lhs_dtype))
            if prologue_side not in ("B", "AB"):
                named.append((plan.get("rhs_idx"), rhs_dtype))
            if prologue_side in ("A", "B", "AB"):
                raw_dt = plan.get("prologue_raw_dtype") or operands
                named.append((plan.get("prologue_raw_arg_idx"), raw_dt))
                if prologue_side == "AB":
                    b_raw_dt = plan.get("prologue_b_raw_dtype") or operands
                    named.append((plan.get("prologue_b_raw_arg_idx"), b_raw_dt))
                for s_entry in cast(
                    "Sequence[dict[str, object]]", plan.get("prologue_side_2d") or ()
                ):
                    named.append(
                        (s_entry.get("arg_idx"), s_entry.get("raw_dtype") or operands)
                    )
                for kv_entry in cast(
                    "Sequence[dict[str, object]]", plan.get("prologue_a_kvecs") or ()
                ):
                    named.append((kv_entry.get("arg_idx"), operands))
            # a members loop's own operands: its B tensors
            # (``rhs_member_idxs``) or its A tensors (``lhs_member_idxs``),
            # plus 2-CTA dual-B's second B tensor (``rhs2_idx``).
            named += [
                (index, operands)
                for key in ("rhs_member_idxs", "lhs_member_idxs")
                for index in cast("Sequence[int]", plan.get(key) or ())
            ]
            if plan.get("rhs2_idx") is not None:
                named.append((plan.get("rhs2_idx"), operands))
        elif kind == "tcgen05_d_tma":
            output = (
                "cutlass.Boolean"
                if bool(plan.get("d_bool_storage"))
                else (
                    "cutlass.Uint8"
                    if bool(plan.get("d_fp4_storage"))
                    else plan.get("output_dtype")
                )
            )
            named = [(plan.get("d_idx"), output)]
        elif kind == "tcgen05_aux_tma":
            aux_dtype = (
                "cutlass.Boolean"
                if bool(plan.get("c_bool_storage"))
                else plan.get("input_dtype")
            )
            named = [(plan.get("c_idx"), aux_dtype)]
        elif kind in ATTENTION_PLAN_KINDS:
            attention = plan.get("dtype")
            named = [
                (plan.get(key), attention)
                for key in ("q_idx", "k_idx", "v_idx", "o_idx", "bias_idx")
            ]
            named += [
                (plan.get(key), "cutlass.Float32")
                for key in ("lse_idx", "row_max_idx", "alibi_idx")
            ]
            inputs = plan.get("epi_aux_count")
            named += [
                (plan.get(f"epi_aux{at}_idx"), plan.get(f"epi_aux{at}_dtype"))
                for at in range(inputs if isinstance(inputs, int) else 0)
            ]
        elif kind in ATTENTION_BACKWARD_PLAN_KINDS:
            attention = plan.get("dtype")
            named = [
                (plan.get(key), attention)
                for key in ("q_idx", "k_idx", "v_idx", "do_idx", "dk_idx", "dv_idx")
            ]
            named += [
                (plan.get(key), "cutlass.Float32")
                for key in ("lse_idx", "delta_idx", "dq_idx")
            ]
        else:
            continue
        for index, dtype in named:
            if isinstance(index, int) and isinstance(dtype, str):
                compiled.setdefault(index, set()).add(dtype)
    for index, dtype in (stated or {}).items():
        compiled.setdefault(index, set()).add(dtype)
    return tuple((index, tuple(sorted(dtypes))) for index, dtypes in compiled.items())


def _staged_strided_reads(plans: Sequence[dict[str, object]]) -> frozenset[int]:
    """Staged, physically indexed inputs must preserve their original strides,
    including gaps between rows and reads through overlapping windows."""
    indices: set[int] = set()
    for plan in plans:
        if plan.get("kind") != "block_scaled_mma" or uses_dedicated_mxfp8_consumer(
            plan
        ):
            continue
        for key in block_scaled_aligned_inputs(plan):
            index = plan.get(key)
            if isinstance(index, int):
                indices.add(index)
    return frozenset(indices)


def _singleton(
    plans: Sequence[dict[str, object]], kind: str, message: str
) -> dict[str, object] | None:
    matching = [plan for plan in plans if plan.get("kind") == kind]
    if len(matching) > 1:
        raise exc.BackendUnsupported("cute", message)
    return matching[0] if matching else None


def _alias_plan(plans: Sequence[dict[str, object]]) -> dict[str, object] | None:
    for plan in plans:
        if plan.get("kind") == "block_scaled_mma" and all(
            key in plan
            for key in (
                "lhs_idx",
                "rhs_idx",
                "lhs_scale_idx",
                "rhs_scale_idx",
                "out_idx",
            )
        ):
            # Source-specialized single-root plans still need to check the
            # caller's writable byte interval against every actual read.
            roles = ["lhs", "rhs", "lhs_scale", "rhs_scale"]
            if plan.get("dual_b") is True:
                if not all(
                    type(plan.get(k)) is int for k in ("rhs1_idx", "rhs1_scale_idx")
                ):
                    raise exc.BackendUnsupported(
                        "cute", "invalid dual-B block-scaled plan"
                    )
                roles.extend(("rhs1", "rhs1_scale"))
            if "row_prefix_idx" in plan:
                roles.append("row_prefix")
            if "k_prefix_idx" in plan:
                roles.append("k_prefix")
            if "row_base_idx" in plan:
                roles.append("row_base")
            if "row_multiplier_idx" in plan:
                roles.extend(("row_multiplier", "post_multiplier"))
            if "row_placement_slots" in plan:
                roles.extend(("route_index", "inverse_owner", "other_out"))
            if "gate_table_idx" in plan:
                roles.append("gate_table")
            if "window_codes_idx" in plan:
                # The plane a window program stores its codes in: every CTA
                # writes it while the others still read the operands.
                roles.append("window_codes")
            roles.append("out")
            stored = ("out", "other_out", "window_codes")
            if "companion" in plan:
                # The producers of a joined launch write the row operand
                # while the tiles read the other tensors.
                stored += ("lhs",)
            tables = plan.get("window_table_idxs", ())
            if not isinstance(tables, tuple) or not all(
                type(i) is int and i >= 0 for i in tables
            ):
                raise exc.BackendUnsupported(
                    "cute", "invalid gate window table operands"
                )
            return {
                "family": "block-scaled contraction",
                "tensor_idx": [*(plan[name + "_idx"] for name in roles), *tables],
                "tensor_names": [
                    *roles,
                    *(f"window_table_{i}" for i in range(len(tables))),
                ],
                "stored": [
                    *(name in stored for name in roles),
                    *([False] * len(tables)),
                ],
            }
    return _singleton(plans, "helion_mma_dag_alias", "multiple mma_dag alias plans")


@dataclass(frozen=True)
class CuteLaunchDescriptor:
    """The plan-derived launch constants of one kernel (see the module doc)."""

    plans_source: object
    plans: tuple[dict[str, object], ...]
    grouped_static_plans: tuple[dict[str, object], ...]
    split_k_plan: dict[str, object] | None
    merged_sync_plan: dict[str, object] | None
    side_k_stats_plan: dict[str, object] | None
    fixup_plan: dict[str, object] | None
    chunk_prepare_plan: dict[str, object] | None
    chunk_recurrence_plan: dict[str, object] | None
    sm100_recurrence_plan: dict[str, object] | None
    gdn_recurrence_plan: dict[str, object] | None
    ragged_k_sm100_plan: dict[str, object] | None
    alias_plan: dict[str, object] | None
    # The layouts of integers that a launch is held to the element type of:
    # the position of each and the type that the kernel was compiled for
    # (``layout_idx`` and ``device_layout_dtype`` of a worklist's plan that
    # names the type of the layout it reads on the device).
    held_layouts: tuple[tuple[int, str], ...]
    # The offsets that a launch is held to the sizes and the strides of: the
    # position, the sizes and, where the kernel compiled them, the strides
    # (``layout_idx``, ``layout_sizes`` and ``layout_strides`` of the plan
    # of a row union into an output that is proved fresh).
    held_offsets: tuple[tuple[int, tuple[int, ...], tuple[int, ...] | None], ...]
    # The tensors that a launch is held to the sizes and the strides of: the
    # position of each, the sizes that its kernel was compiled for (None
    # for one that it reads at the launch) and the strides that the kernel
    # addresses it by, and whether the kernel stores into it and does not
    # load it, where a size is the least that a launch brings
    # (``stride_idx``, ``held_sizes``,
    # ``held_strides`` and ``held_stored`` of a register-MMA GEMM's plan,
    # whose body holds the extents and the strides of its bind as
    # literals).
    held_strides: tuple[tuple[int, tuple[int | None, ...], tuple[int, ...], bool], ...]
    plans_bake_tensor_shapes: bool
    # An argument's position with the element types that the kernel names for
    # it: the launcher compares the tensors of a launch with them.
    compiled_dtypes: tuple[tuple[int, tuple[str, ...]], ...]
    staged_operands: tuple[tuple[int, bool], ...]
    staged_strided_reads: frozenset[int]
    # The inputs that a joined launch writes (the row operand of a
    # block-scaled plan with a companion pipeline): a staged copy of one
    # would be read in place of the rows its producers write.
    launch_written_inputs: frozenset[int]
    staged_input_alignment: int
    fastpath_excluded: bool
    static_tensor_maps: tuple[Tcgen05StaticTensorMap, ...]

    @staticmethod
    def of(
        plans_source: object, stated_dtypes: Mapping[int, str] | None = None
    ) -> CuteLaunchDescriptor:
        plans = tuple(
            cast("dict[str, object]", plan)
            for plan in (
                cast("Sequence[object]", plans_source)
                if plans_source is not None
                else ()
            )
        )
        return CuteLaunchDescriptor(
            plans_source=plans_source,
            plans=plans,
            grouped_static_plans=tuple(
                plan
                for plan in plans
                if plan.get("kind") == "tcgen05_grouped_static_persistent"
            ),
            split_k_plan=_singleton(
                plans,
                "helion_tcgen05_split_k",
                "multiple tcgen05 split-K wrapper plans",
            ),
            merged_sync_plan=_singleton(
                plans,
                "helion_tcgen05_merged_sync",
                "multiple tcgen05 merged-sync wrapper plans",
            ),
            side_k_stats_plan=_singleton(
                plans,
                "helion_tcgen05_side_k_stats",
                "multiple tcgen05 side-K stats wrapper plans",
            ),
            fixup_plan=_singleton(
                plans, "helion_mma_dag_fixup", "multiple mma_dag fixup wrapper plans"
            ),
            chunk_prepare_plan=_singleton(
                plans, "chunk_prepare_tma", "multiple chunk-prepare wrapper plans"
            ),
            chunk_recurrence_plan=_singleton(
                plans,
                "chunk_recurrence_warp_dv4",
                "multiple chunk-recurrence wrapper plans",
            ),
            sm100_recurrence_plan=_singleton(
                plans, "chunk_recurrence_sm100", "multiple SM100 recurrence plans"
            ),
            gdn_recurrence_plan=_singleton(
                plans, "gdn_recurrence_sm100", "multiple gdn recurrence plans"
            ),
            ragged_k_sm100_plan=_singleton(
                plans, "ragged_k_sm100", "multiple ragged_k_sm100 plans"
            ),
            alias_plan=_alias_plan(plans),
            held_layouts=tuple(
                (
                    cast("int", plan["layout_idx"]),
                    cast("str", plan["device_layout_dtype"]),
                )
                for plan in plans
                if "device_layout_dtype" in plan
            ),
            held_offsets=tuple(
                (
                    cast("int", plan["layout_idx"]),
                    tuple(cast("list[int]", plan["layout_sizes"])),
                    tuple(cast("list[int]", plan["layout_strides"]))
                    if "layout_strides" in plan
                    else None,
                )
                for plan in plans
                if "layout_sizes" in plan
            ),
            held_strides=tuple(
                (position, tuple(sizes), tuple(strides), stored)
                for plan in plans
                if "stride_idx" in plan
                for position, sizes, strides, stored in zip(
                    cast("list[int]", plan["stride_idx"]),
                    cast("list[list[int | None]]", plan["held_sizes"]),
                    cast("list[list[int]]", plan["held_strides"]),
                    cast("list[bool]", plan["held_stored"]),
                    strict=True,
                )
            ),
            plans_bake_tensor_shapes=not (
                bool(plans)
                and any(not wrapper_plan_bakes_tensor_shapes(plan) for plan in plans)
            ),
            compiled_dtypes=_compiled_dtypes(plans, stated_dtypes),
            staged_operands=_staged_operands(plans),
            staged_strided_reads=_staged_strided_reads(plans),
            launch_written_inputs=frozenset(
                cast("int", plan["lhs_idx"])
                for plan in plans
                if plan.get("kind") == "block_scaled_mma" and "companion" in plan
            ),
            # Only the Uint64 qword inputs of the standalone preparation
            # require 8 bytes. Fused TMA operands and outputs need 16.
            staged_input_alignment=(
                8
                if len(plans) == 1
                and plans[0].get("kind") == "block_scaled_mma"
                and plans[0].get("format") != "mxfp8"
                and plans[0].get("prepare") in ("tiled", "linear")
                else STAGED_OPERAND_ALIGNMENT
            ),
            fastpath_excluded=any(
                plan.get("kind") in FASTPATH_EXCLUDED_KINDS for plan in plans
            ),
            static_tensor_maps=(
                ()
                if tcgen05_has_worklist_tensormaps(plans)
                else tuple(
                    tensor_map
                    for plan in plans
                    for tensor_map in tcgen05_static_tensor_maps(plan)
                )
            ),
        )


def cute_launch_descriptor(cute_kernel: object) -> CuteLaunchDescriptor:
    """The kernel's descriptor, rebuilt when its plan list object changes."""
    any_kernel = cast("Any", cute_kernel)
    plans_source = getattr(any_kernel, "_helion_cute_wrapper_plans", None)
    cached = getattr(any_kernel, "_helion_cute_launch_descriptor", None)
    if isinstance(cached, CuteLaunchDescriptor) and cached.plans_source is plans_source:
        return cached
    descriptor = CuteLaunchDescriptor.of(
        plans_source, getattr(any_kernel, "_helion_cute_compiled_dtypes", None)
    )
    with suppress(AttributeError, TypeError):
        any_kernel._helion_cute_launch_descriptor = descriptor
    return descriptor


def bake_tensor_shapes(cute_kernel: object) -> bool:
    """Whether the compiled wrapper bakes tensor sizes and strides: not when
    the kernel opted out or one of its plans propagates runtime layouts."""
    return not (
        getattr(
            cast("Any", cute_kernel), "_helion_cute_disable_bake_tensor_shapes", False
        )
        or not cute_launch_descriptor(cute_kernel).plans_bake_tensor_shapes
    )
