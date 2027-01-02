"""The host-side metadata of a rendered CuTe kernel.

``post_kernel_metadata_statements`` resolves the wrapper plans the lowering
registered (``CuteCodegenState.wrapper_plans``) against the launcher's argument
order, records them on the compile (``CuteEnvState.resolved_wrapper_plans``, the
runtime hooks' copy) and renders the module statements that follow the kernel
(``<kernel>._helion_cute_wrapper_plans``, ``<kernel>._helion_cute_index_bits``,
``<kernel>._helion_cute_cluster_shape``);
``can_bake_tensor_shapes`` decides the ``_helion_cute_disable_bake_tensor_shapes``
exemption at the head of the host wrapper.  Both run from
``CuteBackend.finalize_host_statements``, before its host passes.
"""

from __future__ import annotations

from typing import TYPE_CHECKING
from typing import cast

import torch

from ..ast_extension import statement_from_string
from ..compile_environment import CompileEnvironment
from ..device_function import ConstExprArg
from ..device_function import TensorArg
from .state import cute_codegen_state
from .state import cute_env_state

if TYPE_CHECKING:
    import ast

    from ..generate_ast import GenerateAST
    from ..host_function import HostFunction

# The plain (non-grouped) tcgen05 GEMM wrapper plans: A/B TMA loads and the D
# TMA store over the problem tensors themselves.  Baking the tensor layouts
# into the wrapper schema makes the TMA coordinate tensors' strides immediates
# (the launcher's full-tile guard still decides per plan); with runtime
# layouts every tcgen05 kernel fetched them from two constant-bank lines (LDCU
# misses) and multiplied them into its TMA coordinates on the TMA-load warp's
# post-release critical path.  The grouped variants (device tensormaps, shared
# RHS, full-allocation operands, device split sizes, bounded output shifts)
# re-point descriptors in-kernel and keep the runtime layouts.
_PLAIN_TCGEN05_AB_PLAN_GROUPED_KEYS = frozenset(
    {
        "shared_rhs",
        "fixed_ab_tensormaps",
        "dynamic_ab_tensormaps",
        "full_allocation_a",
        "full_allocation_b",
        "device_split_sizes",
        "fixed_grouped_b_rank3",
        "source_m_tile",
    }
)
_PLAIN_TCGEN05_D_PLAN_GROUPED_KEYS = frozenset(
    {"fixed_tensormap", "bounded_output_shift", "dynamic_d_tensormap"}
)


def _plain_tcgen05_plan_bakes(plan: dict[str, object]) -> bool:
    kind = plan.get("kind")
    if kind == "tcgen05_ab_tma":
        return not any(plan.get(key) for key in _PLAIN_TCGEN05_AB_PLAN_GROUPED_KEYS)
    if kind == "tcgen05_d_tma":
        return not any(plan.get(key) for key in _PLAIN_TCGEN05_D_PLAN_GROUPED_KEYS)
    return False


# Plans exempting a declared matmul from the compiler's shape-bake veto.
# Runtime launch_descriptor.wrapper_plan_bakes_tensor_shapes separately checks
# the launch plan (including partial TMA tiles); membership here is not enough.
_BAKING_PLAN_KINDS = frozenset(
    {
        "helion_small_biased_attention",
        "helion_flash_row_mma",
        "helion_warp_mma_gemm",
        "helion_register_subblocks",
        "helion_flash",
        "helion_flash_gated",
        "helion_flash_gated_row_mma",
        "chunk_prepare_tma",
        "chunk_recurrence_sm100",
        "chunk_recurrence_warp_dv4",
        "gdn_recurrence_sm100",
        "helion_flash_bwd",
        "helion_flash_bwd_row_mma",
        "gathered_mma_tma",
        "block_scaled_mma",
        "block_scaled_warp_mma_sm120",
        "helion_mma_dag_tma",
        "helion_mma_dag_alias",
        "helion_tcgen05_side_k_stats",
        # a whole-root plan whose wrapper passes addresses to a standalone launch compiled for the exact input
        # metadata the plan requires: the kernel's (empty) device body reads no layout (a runtime-length launch,
        # which takes the query's length and the query's and output's strides as arguments, never bakes:
        # ``can_bake_tensor_shapes``)
        "bf16_kv_attention",
        "ragged_k_sm100",
    }
)

# The wrapper-plan entries naming a tensor argument; each is rewritten to the
# ``_idx`` position of that argument in the launcher's argument order.
_PLAN_TENSOR_NAME_KEYS: tuple[str, ...] = (
    "attn_q_name",
    "attn_kq_name",
    "attn_ks_name",
    "attn_kg_name",
    "attn_vq_name",
    "attn_vs_name",
    "attn_vg_name",
    "attn_out_name",
    "attn_pos_name",
    "attn_gate_name",
    "attn_mx_codes_name",
    "attn_mx_scales_name",
    "attn_k_name",
    "attn_v_name",
    "attn_info_name",
    # the BF16-KV attention plan's varlen spelling: its position vectors and row stride
    "attn_q_start_name",
    "attn_q_len_name",
    "attn_kv_len_name",
    "attn_kv_base_name",
    "attn_kv_stride_name",
    "attn_scale_name",
    "lhs_name",
    "rhs_name",
    "rhs2_name",
    "rhs1_name",
    "prologue_raw_arg_name",
    "prologue_b_raw_arg_name",
    "lhs_scale_name",
    "rhs1_scale_name",
    "row_prefix_name",
    "k_prefix_name",
    "row_base_name",
    "route_index_name",
    "inverse_owner_name",
    "other_out_name",
    "gate_table_name",
    "window_codes_name",
    "rhs_scale_name",
    "row_scale_name",
    "pts_name",
    "rhs_up_scale_name",
    "pts_up_name",
    "col_scale_name",
    "row_multiplier_name",
    "post_multiplier_name",
    "workspace_name",
    "c_name",
    "d_name",
    "q_name",
    "k_name",
    "g_name",
    "w_name",
    "u_name",
    "h_name",
    "beta_name",
    "a_log_name",
    "dt_name",
    "cu_seqlens_name",
    "cu_chunks_name",
    "chunk_to_seq_name",
    "kd_name",
    "qd_name",
    "ak_name",
    "aq_name",
    "gt_name",
    "v_name",
    "o_name",
    "out_name",
    "state_name",
    "do_name",
    "delta_name",
    "dq_name",
    "dk_name",
    "dv_name",
    "lse_name",
    "row_max_name",
    "bias_name",
    "alibi_name",
    "document_name",
    "document_range_name",
    "row_kv_begin_name",
    "row_kv_begin_work_name",
    "scale_name",
    "layout_name",
    "n_sizes_name",
    "k_sizes_name",
    "direct_pointers_name",
    "direct_strides_name",
    "m_extent_name",
    "epi_aux0_name",
    "epi_aux1_name",
    "epi_aux2_name",
    "epi_aux3_name",
    # cute_mma_dag tcgen05 tensor maps (one per operand).
    *(f"tma{index}_name" for index in range(16)),
)


def can_bake_tensor_shapes(cg: GenerateAST) -> bool:
    """Whether the host wrapper may bake the tensor layouts into the kernel
    schema: no matmul lowering, wrapper plans that all bake, a completely
    lowered collective register chain, or complete static collectives."""
    state = cute_codegen_state(cg)
    if any(
        plan.get("kind") == "bf16_kv_attention" and plan.get("lq") is None
        for plan in state.wrapper_plans
    ):
        # the runtime-length BF16-KV attention launch reads the query's length and the query's and output's
        # strides from the wrapper's runtime layout parameters
        return False
    if (
        state.wrapper_plans
        and all(
            plan.get("kind") == "helion_mma_dag_alias" for plan in state.wrapper_plans
        )
        and cute_env_state(CompileEnvironment.current()).runtime_owner_only
    ):
        # The warp mode of an MMA dataflow program over a runtime extent: its
        # kernel addresses its tensors through their base pointers and the
        # strides the binding keys, and reads no layout, so one compiled
        # launcher serves every size the binding does.  (The tensor-memory
        # mode's launcher takes runtime layouts already, although this check
        # lets its ``helion_mma_dag_tma`` plan bake: the launch descriptor's
        # veto, ``wrapper_plan_bakes_tensor_shapes``, does not.)
        return False
    if not state.uses_matmul:
        return True
    if state.wrapper_plans:
        return all(
            _plain_tcgen05_plan_bakes(plan) or plan.get("kind") in _BAKING_PLAN_KINDS
            for plan in state.wrapper_plans
        )
    lanes = cg.device_function.cute_state.lanes
    return (
        lanes.collective_register_chain_lowered
        and state.matmul_declaration_count >= 2
        and state.matmul_declaration_count == len(lanes.collective_mma_sites)
    ) or has_complete_static_collectives(cg)


def has_complete_static_collectives(cg: GenerateAST) -> bool:
    """Whether every matmul declared under ``cute_collective_static_layouts``
    lowered as a collective with static layouts."""
    state = cute_codegen_state(cg)
    lanes = cg.device_function.cute_state.lanes
    return (
        cast(
            "bool",
            cg.device_function.config.get("cute_collective_static_layouts", False),
        )
        and not state.wrapper_plans
        and lanes.collective_mma_static_layouts
        and state.matmul_declaration_count > 0
        and state.matmul_declaration_count == len(lanes.collective_mma_sites)
    )


def index_width(env: CompileEnvironment) -> int:
    """The width in bits of the type that the bind's kernels compute their
    indices in (``CompileEnvironment.index_type``): the bind's index type as
    the backend widens it for tile indices, at least 32 bits."""
    return torch.iinfo(env.backend.tile_index_dtype(env.index_dtype)).bits


def post_kernel_metadata_statements(
    cg: GenerateAST, host: HostFunction
) -> list[ast.AST]:
    """Resolve the wrapper plans against the launcher's argument order, record
    them on the compile and return the module statements after the kernel.

    A kernel with a plan whose D TensorMap the device builds, or with a
    grouped plan whose A and B maps the device rewrites, also states the
    width of its index type (``<kernel>._helion_cute_index_bits``): the
    device forms the base of each group's map as a product in that type,
    and the launcher holds the row offsets of such a destination
    (``launcher._tcgen05_grouped_row_span_fits_index_type``) and the row and
    group offsets of such operands
    (``launcher._validate_tcgen05_grouped_dynamic_ab_base_offsets``) to it,
    for a launch with other tensors than the bind's. No product is formed,
    and nothing is stated, under tables of direct pointers and for the
    immutable maps of the bounded output shift. The bind chose the type from
    its own tensors, and the text names it wherever the kernel computes in
    it; here it is stated once for the launcher, in every render of the
    kernel, so a module that its caller executes and one that Inductor loads
    are judged as one that the bound kernel compiles."""
    fn = cg.device_function
    plans = cute_codegen_state(cg).wrapper_plans
    resolved_plans = _resolve_plan_arg_positions(cg, host, plans) if plans else []
    env = CompileEnvironment.current()
    cute_env_state(env).resolved_wrapper_plans = resolved_plans
    statements: list[ast.AST] = []
    if plans:
        statements.append(
            statement_from_string(
                f"{fn.name}._helion_cute_wrapper_plans = {resolved_plans!r}"
            )
        )
    if any(
        not plan.get("direct_pointer_metadata")
        and (
            plan.get("dynamic_d_tensormap")
            or (
                plan.get("kind") == "tcgen05_grouped_static_persistent"
                and plan.get("dynamic_ab_tensormaps")
                and plan.get("bounded_output_shift") is not True
            )
        )
        for plan in resolved_plans
    ):
        statements.append(
            statement_from_string(
                f"{fn.name}._helion_cute_index_bits = {index_width(env)}"
            )
        )
    from .cute_mma import launch_index_reach

    if (reach := launch_index_reach(env)) is not None:
        # The furthest element offset that the kernel's index type
        # addresses, and the positions of its tensors among the launcher's
        # arguments (``launcher._validate_index_reach``).
        tensors = [
            position
            for position, arg in enumerate(
                arg
                for arg in fn.sorted_args()
                if not (isinstance(arg, ConstExprArg) and arg.host_str() != arg.name)
            )
            if isinstance(arg, TensorArg)
        ]
        statements.append(
            statement_from_string(
                f"{fn.name}._helion_cute_index_reach = {(reach, tensors)!r}"
            )
        )
    if fn.cute_state.tcgen05.compiled_dtypes:
        launcher_arg_positions = _launcher_arg_positions(cg)
        resolved_dtypes = {
            launcher_arg_positions[name]: dtype
            for name, dtype in fn.cute_state.tcgen05.compiled_dtypes.items()
        }
        statements.append(
            statement_from_string(
                f"{fn.name}._helion_cute_compiled_dtypes = {resolved_dtypes!r}"
            )
        )
    if fn.cute_state.tcgen05.cluster_shape is not None:
        statements.append(
            statement_from_string(
                f"{fn.name}._helion_cute_cluster_shape = {fn.cute_state.tcgen05.cluster_shape!r}"
            )
        )
    staging_copies = cute_env_state(env).host_staging_copies
    if staging_copies:
        # ``stage_aligned_operands``: the host function copies that many
        # operands before it launches the kernel, each through the module's
        # copy kernel or with PyTorch (the runtime's copy, the constant
        # pad). The timers read the count off the kernel object the host
        # function launches (``benchmarking.host_staging_copies``).
        statements.append(
            statement_from_string(
                f"{fn.name}._helion_cute_host_staging_copies = {staging_copies}"
            )
        )
    if fn.cute_state.tcgen05.fallback_cluster_shape is not None:
        # ``tcgen05_fallback_cluster``: the launcher passes the fallback
        # cluster beside the preferred one and lets the two bodies share
        # their shared memory.
        statements.append(
            statement_from_string(
                f"{fn.name}._helion_cute_fallback_cluster_shape = "
                f"{fn.cute_state.tcgen05.fallback_cluster_shape!r}"
            )
        )
    return statements


def _capture_pdl_wrapper_parameter_sizes(
    params: list[str], annotations: dict[str, str], mode: str
) -> tuple[int, ...] | None:
    """Prove the entire wrapper-owned ABI: tensor maps then one Int32 mode."""
    if (
        len(params) < 2
        or params[-1] != mode
        or len(set(params)) != len(params)
        or annotations.get(mode) != "cutlass.Int32"
        or any(
            annotations.get(param)
            != "cutlass.GridConstant[_helion_mma_dag_tc.cuda.TensorMap]"
            for param in params[:-1]
        )
    ):
        return None
    return (128,) * (len(params) - 1) + (4,)


def _launcher_arg_positions(cg: GenerateAST) -> dict[str, int]:
    return {
        arg.name: idx
        for idx, arg in enumerate(
            [
                arg
                for arg in cg.device_function.sorted_args()
                if not (isinstance(arg, ConstExprArg) and arg.host_str() != arg.name)
            ]
        )
    }


def parameter_names(host: HostFunction) -> list[str]:
    """The parameters of ``host`` in the order of a call's arguments."""
    return [argument.arg for argument in (*host.args.posonlyargs, *host.args.args)]


def _resolve_plan_arg_positions(
    cg: GenerateAST, host: HostFunction, plans: list[dict[str, object]]
) -> list[dict[str, object]]:
    launcher_arg_positions = _launcher_arg_positions(cg)
    host_arg_positions = {name: idx for idx, name in enumerate(parameter_names(host))}
    resolved_plans: list[dict[str, object]] = []
    for plan in plans:
        resolved = dict(plan)
        mode = resolved.get("capture_pdl_mode_param")
        if resolved.get(
            "capture_pdl_contract"
        ) == "paired-output-stores-v1" and isinstance(mode, str):
            resolved.pop("capture_pdl_parameter_sizes", None)
            # Derive from the final device signature, including any additional
            # wrapper maps. Unknown/interleaved arguments leave no proof.
            fn = cg.device_function
            sizes = _capture_pdl_wrapper_parameter_sizes(
                fn.wrapper_only_params, fn.wrapper_only_param_annotations, mode
            )
            if sizes is not None:
                resolved["capture_pdl_parameter_sizes"] = sizes
        # The ``key[:-5] + "_idx"`` substring rewrite turns each tensor name
        # into a positional index resolved against the device function's
        # sorted-arg ordering so the runtime launcher can identify the tensor
        # args.
        for key in _PLAN_TENSOR_NAME_KEYS:
            if key in resolved:
                arg_name = str(resolved.pop(key))
                resolved[key[:-5] + "_idx"] = launcher_arg_positions[arg_name]
                if key in {"layout_name", "n_sizes_name"} and (
                    arg_name in host_arg_positions
                ):
                    resolved[key[:-5] + "_bind_idx"] = host_arg_positions[arg_name]
        # A members loop's B tensors, or its A tensors under one B
        # (``cute_mma._mma_member_chains``).
        for side in ("rhs", "lhs"):
            member_names = resolved.pop(f"{side}_member_names", None)
            if isinstance(member_names, list):
                resolved[f"{side}_member_idxs"] = [
                    launcher_arg_positions[str(name)] for name in member_names
                ]
        # The cute_mma_dag alias guard names every tensor argument of its
        # program (the names stay for the launcher's error message).
        tensor_names = resolved.get("tensor_names")
        if isinstance(tensor_names, list):
            resolved["tensor_idx"] = [
                launcher_arg_positions[str(name)] for name in tensor_names
            ]
        # The register-MMA GEMM names the arguments that its body moves as
        # pairs, in the same way.
        pair_names = resolved.get("pair_names")
        if isinstance(pair_names, list):
            resolved["pair_idx"] = [
                launcher_arg_positions[str(name)] for name in pair_names
            ]
        # And the tensors that its body addresses by the strides of its bind
        # (``held_strides``).
        stride_names = resolved.get("stride_names")
        if isinstance(stride_names, list):
            resolved["stride_idx"] = [
                launcher_arg_positions[str(name)] for name in stride_names
            ]
        # ... and so does the plan of a worklist whose lanes store a program,
        # for the tensors they address.
        program_names = resolved.get("program_tensor_names")
        if isinstance(program_names, list):
            resolved["program_tensor_idx"] = [
                launcher_arg_positions[str(name)] for name in program_names
            ]
        table_names = resolved.pop("window_table_names", None)
        if isinstance(table_names, list):
            resolved["window_table_idxs"] = tuple(
                launcher_arg_positions[name] for name in table_names
            )
        a_prologue_aux_names = resolved.pop("a_prologue_aux_names", None)
        if isinstance(a_prologue_aux_names, list):
            resolved["a_prologue_aux_idxs"] = [
                launcher_arg_positions[str(name)] for name in a_prologue_aux_names
            ]
        side_2d_entries = resolved.get("prologue_side_2d")
        if isinstance(side_2d_entries, list):
            resolved_sides: list[dict[str, object]] = []
            for entry in side_2d_entries:
                if isinstance(entry, dict):
                    s_copy = dict(entry)
                    arg_name = s_copy.pop("arg_name", None)
                    if arg_name is not None:
                        s_copy["arg_idx"] = launcher_arg_positions[str(arg_name)]
                    resolved_sides.append(s_copy)
            resolved["prologue_side_2d"] = resolved_sides
        a_kvec_entries = resolved.get("prologue_a_kvecs")
        if isinstance(a_kvec_entries, list):
            resolved_kvecs: list[dict[str, object]] = []
            for entry in a_kvec_entries:
                if isinstance(entry, dict):
                    k_copy = dict(entry)
                    arg_name = k_copy.pop("arg_name", None)
                    if arg_name is not None:
                        k_copy["arg_idx"] = launcher_arg_positions[str(arg_name)]
                    resolved_kvecs.append(k_copy)
            resolved["prologue_a_kvecs"] = resolved_kvecs
        resolved_plans.append(resolved)
    return resolved_plans
