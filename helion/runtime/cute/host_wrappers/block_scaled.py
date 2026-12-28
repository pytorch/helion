"""Host wrapper emitter of the native block-scaled (NVFP4 / MXFP8) GEMM.

The device root is ``pass``: the wrapper calls the rendered preparation and
the SM100 block-scaled GEMM host entry (``block_scaled_prepare``) with the
argument tensors, so the emitter re-proves the plan's geometry, binds the
entry into the wrapper namespace and spells the host call.
"""

from __future__ import annotations

from typing import Any
from typing import cast

from .... import exc
from ...._compiler.cute.block_scaled_config import BALANCED_MAX_BATCHES
from ...._compiler.cute.block_scaled_config import K_PREFIX_K_LIMIT
from ...._compiler.cute.block_scaled_config import MXFP8_PIPELINE_STAGES
from ...._compiler.cute.block_scaled_config import NVFP4_MAX_STAGES
from ...._compiler.cute.block_scaled_config import RHS_BATCH_LIMITS
from ...._compiler.cute.block_scaled_config import WIDE_TILE_N
from ...._compiler.cute.block_scaled_config import direct_scale_threads
from ...._compiler.cute.block_scaled_config import dual_b_second_accumulator_fits
from ...._compiler.cute.block_scaled_config import epilogue_teams_fit
from ...._compiler.cute.block_scaled_config import mxfp8_direct_stage_bytes
from ...._compiler.cute.block_scaled_config import mxfp8_second_accumulator_fits
from ...._compiler.cute.block_scaled_config import nvfp4_pipeline_fits
from ...._compiler.cute.block_scaled_config import nvfp4_second_accumulator_fits
from ...._compiler.cute.block_scaled_config import nvfp4_stage_bytes
from ...._compiler.cute.block_scaled_config import paired_direct_tiles
from ...._compiler.cute.block_scaled_config import valid_gate_clamp
from ...._compiler.cute.block_scaled_epilogue import validate_pointwise_epilogue_plan
from ...._compiler.cute.block_scaled_gated_columns import BF16_TABLE_SIZE
from ...._compiler.cute.block_scaled_window_program import valid_window_program
from ...._compiler.cute.companion_device import state_bytes
from ..plan_facts import uses_dedicated_mxfp8_consumer
from .context import HostWrapperContext
from .context import HostWrapperEmitter

# The tensors of one product that the device code reads beside its operands
# and scales: the bounds of its row prefix and its two multipliers.
_SINGLE_PRODUCT_ROLES = ("row_prefix", "row_multiplier", "post_multiplier")
# The tensors every product has.
_SINGLE_PRODUCT_OPERANDS = ("lhs", "rhs", "lhs_scale", "rhs_scale", "out")


def emit_block_scaled(ctx: HostWrapperContext, plan: dict[str, object]) -> None:
    """``block_scaled_mma``: re-prove the wrapper geometry; the host call replaces the launch."""
    # The batched direct consumer serves both formats: E2M1 pairs with one
    # E4M3 scale per 16 K elements (8 bytes), E4M3 with one E8M0 scale per 32.
    # The single-matrix MXFP8 consumer keeps its own tiles and depths.
    batched_mxfp8 = plan.get("format") == "mxfp8" and "block_scaled_batch_size" in plan
    direct_2d_unfolded = (
        "block_scaled_batch_size" not in plan
        and plan.get("fused") is not None
        and (
            plan.get("format") in ("mxfp4", "mxfp8")
            or plan.get("scale_fold_threads", 256) == 0
        )
    )
    single_mxfp8 = uses_dedicated_mxfp8_consumer(plan)
    plan_format = cast("str", plan.get("format", "nvfp4"))
    if (
        plan_format not in ("nvfp4", "mxfp4", "mxfp8")
        or ctx.plan_int("bn")
        not in (
            (8, 16, 32, 64, 128, 224, 256)
            if single_mxfp8
            else (64, 128, WIDE_TILE_N, 256)
        )
        or (
            ctx.plan_int("bn") == WIDE_TILE_N
            and not (
                "block_scaled_batch_size" in plan
                and ctx.plan_int("cluster_m") == 1
                and "row_placement_slots" not in plan
                and plan.get("accumulator_stages", 1) == 1
            )
        )
        or ctx.plan_int("bk") not in (64, 128, 256)
        or ctx.plan_int("stages")
        not in (
            MXFP8_PIPELINE_STAGES if single_mxfp8 else range(2, NVFP4_MAX_STAGES + 1)
        )
        or ctx.plan_int("cluster_m") not in (1, 2)
        or (ctx.plan_int("bn") == 8 and ctx.plan_int("cluster_m") != 1)
        or any(ctx.plan_int(key) <= 0 for key in ("m", "n", "k", "workspace_bytes"))
        or ctx.plan_int("k") % (32 if plan_format in ("mxfp8", "mxfp4") else 16)
        or type(plan.get("persistent")) is not bool
    ):
        raise exc.BackendUnsupported("cute", "invalid block-scaled wrapper geometry")

    group_k = 32 if plan_format in ("mxfp8", "mxfp4") else 16
    row_bytes = ctx.plan_int("k") if plan_format == "mxfp8" else ctx.plan_int("k") // 2
    if "retain_rhs" in plan and not (
        (
            plan["retain_rhs"] is True
            or (
                type(plan["retain_rhs"]) is int
                and plan["retain_rhs"] in RHS_BATCH_LIMITS
                and "pooled" not in plan
                and "row_prefix_idx" in plan
            )
        )
        and "block_scaled_batch_size" in plan
        and plan.get("fused") is not None
        and (plan.get("format", "nvfp4") == "nvfp4" or batched_mxfp8)
    ):
        raise exc.BackendUnsupported("cute", "invalid RHS TMA retention plan")
    if "stream_rhs" in plan and not (
        plan["stream_rhs"] is True
        and "retain_rhs" not in plan
        and "block_scaled_batch_size" in plan
        and plan.get("fused") is not None
        and (plan.get("format", "nvfp4") == "nvfp4" or batched_mxfp8)
    ):
        raise exc.BackendUnsupported("cute", "invalid RHS TMA streaming plan")
    if "rhs_k_leading" in plan and not (
        plan["rhs_k_leading"] is True and batched_mxfp8
    ):
        raise exc.BackendUnsupported(
            "cute", "a K-leading right operand needs the batched MXFP8 plan"
        )
    if any(key.startswith("k_prefix") for key in plan) and not (
        batched_mxfp8
        and type(plan.get("k_prefix_block")) is int
        # The round-up of a batch's K extent to blocks stays in 32 bits: the
        # block is at most K, the extent at most K rounded up to a K tile,
        # and K is below the limit (``K_PREFIX_K_LIMIT``).
        and 0 < ctx.plan_int("k_prefix_block") <= ctx.plan_int("k") < K_PREFIX_K_LIMIT
        # No K tile is partly masked.
        and ctx.plan_int("k_prefix_block") % ctx.plan_int("bk") == 0
        and type(plan.get("k_prefix_idx")) is int
        and type(plan.get("k_prefix_comparison_int32")) is bool
    ):
        raise exc.BackendUnsupported(
            "cute",
            "a contraction-axis prefix needs the batched MXFP8 plan, K tiles "
            "that divide its block, a block no longer than K and fewer than "
            f"{K_PREFIX_K_LIMIT} elements along K",
        )
    if any(key.startswith("row_base") for key in plan) and not (
        batched_mxfp8
        and type(plan.get("row_base_index")) is int
        and ctx.plan_int("row_base_index") >= 0
        and type(plan.get("row_base_shift")) is int
        and 0 <= ctx.plan_int("row_base_shift") < 32
        and type(plan.get("row_base_idx")) is int
        # The plain store of the consumer: no placement, gate or multiplier.
        and "row_placement_slots" not in plan
        and "gated_columns" not in plan
        and "row_multiplier_idx" not in plan
        and plan.get("row_prefix_indices") == (1, 0)
    ):
        raise exc.BackendUnsupported(
            "cute",
            "rows behind a device offset need the batched MXFP8 plan's plain store",
        )
    if "rows_first" in plan and not (
        plan["rows_first"] is True and batched_mxfp8 and "pooled" not in plan
    ):
        raise exc.BackendUnsupported(
            "cute",
            "row tiles are walked first by the batched MXFP8 plan's own workers",
        )
    if "balanced_workers" in plan and not (
        plan["balanced_workers"] is True
        and batched_mxfp8
        and ctx.plan_int("cluster_m") == 1
        and plan.get("persistent") is True
        # A worker's scan of the batches is traced a step a batch.
        and ctx.plan_int("block_scaled_batch_size") <= BALANCED_MAX_BATCHES
    ):
        raise exc.BackendUnsupported(
            "cute",
            "balanced workers need the one-CTA batched MXFP8 plan of at most "
            f"{BALANCED_MAX_BATCHES} batches",
        )
    if "gated_lane_pairs" in plan and not (
        plan["gated_lane_pairs"] is True
        # A lane's registers hold whole gate/up pairs of its row for every
        # group that divides half an epilogue chunk.
        and plan.get("gated_columns") in (1, 2, 4, 8, 16)
        and "block_scaled_batch_size" in plan
        and "row_placement_slots" not in plan
        and plan.get("epilogue_n") in (32, 64)
    ):
        raise exc.BackendUnsupported(
            "cute", "lane-pair stores require a batched paired-column gate"
        )

    if "warp_route" in plan and not (
        plan["warp_route"] is True
        and "row_placement_slots" in plan
        and "block_scaled_batch_size" in plan
        and (
            ctx.plan_int("cluster_m") == 1
            or (ctx.plan_int("bn") in (128, 256) and ctx.plan_int("bk") in (128, 256))
        )
        and ctx.plan_int("epilogue_n") in (32, 64)
        and ctx.plan_int("bn") % ctx.plan_int("epilogue_n") == 0
    ):
        raise exc.BackendUnsupported(
            "cute", "warp route needs a supported typed placement"
        )
    if "idle_exit" in plan and (
        plan["idle_exit"] is not True
        or "block_scaled_batch_size" not in plan
        or plan.get("row_prefix_indices") != (1, 0)
    ):
        raise exc.BackendUnsupported(
            "cute", "idle workers exit early in a batched projection only"
        )
    if "pooled" in plan and (
        plan["pooled"] is not True
        or "block_scaled_batch_size" not in plan
        or "row_prefix_indices" not in plan
        or plan.get("persistent") is not True
    ):
        raise exc.BackendUnsupported(
            "cute", "one pool of workers walks a batched projection only"
        )
    if "mixed_rows" in plan and not (
        plan["mixed_rows"] is True and plan.get("pooled") is True
    ):
        raise exc.BackendUnsupported(
            "cute", "a mixed row order is an order of the pooled walk"
        )
    if "reuse_row_scale" in plan and (
        plan["reuse_row_scale"] is not True
        or "block_scaled_batch_size" not in plan
        or "row_multiplier_idx" not in plan
        or "post_multiplier_idx" not in plan
    ):
        raise exc.BackendUnsupported(
            "cute", "row-scale reuse requires both multipliers of a batched projection"
        )
    if "row_scale_per_tile" in plan and not (
        plan["row_scale_per_tile"] is True
        and (
            plan.get("reuse_row_scale") is True
            or (
                batched_mxfp8
                and plan.get("warp_route") is True
                and "row_multiplier_idx" not in plan
                and "post_multiplier_idx" not in plan
            )
        )
    ):
        raise exc.BackendUnsupported(
            "cute", "per-tile loads need shared row scales or an unscaled warp route"
        )

    if "gated_clamp" in plan and not (
        plan.get("gated_columns")
        and plan["gated_clamp"] is not None
        and valid_gate_clamp(plan["gated_clamp"])
    ):
        raise exc.BackendUnsupported("cute", "invalid paired gate clamp")
    if "gated_clamp_propagates_nan" in plan and not (
        plan["gated_clamp_propagates_nan"] is True and "gated_clamp" in plan
    ):
        raise exc.BackendUnsupported("cute", "invalid paired gate clamp NaN mode")

    if "gated_columns" in plan and "block_scaled_batch_size" not in plan:
        raise exc.BackendUnsupported(
            "cute", "paired columns require a batched projection"
        )
    # A gate quantized again in windows: the lane that owns a row of an
    # epilogue chunk replays the program on the window it holds.
    program = plan.get("window_program")
    tables = plan.get("window_table_idxs", ())
    if not isinstance(tables, tuple) or ("window_table_idxs" in plan and not tables):
        raise exc.BackendUnsupported("cute", "invalid gate window table operands")
    if ("window_program" in plan or "window_codes_idx" in plan or tables) and not (
        valid_window_program(program, len(tables))
        and isinstance(program, tuple)
        and "gated_columns" in plan
        and "gated_lane_pairs" not in plan
        and "row_placement_slots" not in plan
        and ctx.plan_int("epilogue_n") == 2 * program[0]
        and ctx.plan_int("bn") % ctx.plan_int("epilogue_n") == 0
        and ctx.plan_int("n") % ctx.plan_int("epilogue_n") == 0
        and type(plan.get("window_codes_idx")) is int
        and plan.get("window_codes_idx") != plan.get("out_idx")
    ):
        raise exc.BackendUnsupported("cute", "invalid gate window program")
    if "gate_table_idx" in plan:
        if (
            "gated_columns" not in plan
            or "row_placement_slots" in plan
            or program is not None
            or tables
        ):
            raise exc.BackendUnsupported("cute", "invalid paired gate table")
        tables = (plan["gate_table_idx"],)
    if tables:
        schema = ctx.schema_key
        layout = ("tensor", "torch.float32", 1, (BF16_TABLE_SIZE,), (1,))
        if schema is None or any(
            type(index) is not int
            or not 0 <= index < len(schema)
            or len(schema[index]) not in (5, 6)
            or schema[index][:5] != layout
            for index in tables
        ):
            what = "paired gate" if "gate_table_idx" in plan else "gate window"
            raise exc.BackendUnsupported("cute", f"invalid {what} table layout")
    # Single-matrix MXFP8 has its own staged TMA epilogue. The direct
    # accumulator ring serves batched and 2-D direct plans across NVFP4, MXFP4,
    # and MXFP8, with C slots that are disjoint or share scale columns at 256.
    dual_b = plan.get("dual_b") is True
    if "dual_b" in plan and not (
        dual_b
        and "block_scaled_batch_size" not in plan
        and "row_prefix_indices" not in plan
        and ctx.plan_int("bn") in (64, 128)
        and plan.get("prepare") == "fused"
        and plan.get("fused") == dict.fromkeys(("lhs", "rhs"), ("direct", row_bytes))
        and "epilogue_program" in plan
        and type(plan.get("rhs1_idx")) is int
        and type(plan.get("rhs1_scale_idx")) is int
        and "gated_columns" not in plan
        and "row_placement_slots" not in plan
        and plan.get("epilogue_teams", 1) == 1
    ):
        raise exc.BackendUnsupported("cute", "invalid dual-B block-scaled plan")
    if "epilogue_program" in plan:
        prog = plan["epilogue_program"]
        if not (
            validate_pointwise_epilogue_plan(prog)
            and isinstance(prog, tuple)
            and prog[2] == (2 if dual_b else 1)
            and "block_scaled_batch_size" not in plan
            and "row_prefix_indices" not in plan
            and "gated_columns" not in plan
            and "window_program" not in plan
            and plan.get("epilogue_teams", 1) == 1
            and type(plan.get("epilogue_allow_fma", True)) is bool
        ):
            raise exc.BackendUnsupported(
                "cute", "invalid block-scaled pointwise epilogue program"
            )
    if "accumulator_stages" in plan and not single_mxfp8:
        if not (
            type(plan["accumulator_stages"]) is int
            and plan["accumulator_stages"] in (1, 2)
            and plan.get("persistent") is True
            and plan.get("prepare") == "fused"
            and plan.get("fused")
            == dict.fromkeys(("lhs", "rhs"), ("direct", row_bytes))
            and (
                dual_b_second_accumulator_fits(
                    plan_format, ctx.plan_int("bn"), ctx.plan_int("bk")
                )
                if dual_b
                else (
                    mxfp8_second_accumulator_fits
                    if plan_format in ("mxfp8", "mxfp4")
                    else nvfp4_second_accumulator_fits
                )(ctx.plan_int("bn"), ctx.plan_int("bk"))
            )
        ):
            raise exc.BackendUnsupported("cute", "invalid NVFP4 accumulator stages")
    if "tma_output" in plan and not single_mxfp8:
        if not (
            plan["tma_output"] is True
            and "block_scaled_batch_size" not in plan
            and "row_prefix_indices" not in plan
            and "gated_columns" not in plan
            and "row_placement_slots" not in plan
            and plan.get("epilogue_teams", 1) == 1
            and ctx.plan_int("epilogue_n", 64) in (16, 32, 64)
        ):
            raise exc.BackendUnsupported("cute", "invalid 2-D block-scaled TMA output")
    if "l2_group_m" in plan:
        if not (
            type(plan["l2_group_m"]) is int
            and plan["l2_group_m"] in (1, 4, 8, 16)
            and "block_scaled_batch_size" not in plan
            and plan.get("persistent") is True
            and "rows_first" not in plan
        ):
            raise exc.BackendUnsupported("cute", "invalid 2-D block-scaled L2 group")

    if "scale_fold_threads" in plan:
        sides = plan.get("fused")
        fold = ctx.plan_int("scale_fold_threads")
        if fold == 0:
            if not (
                direct_2d_unfolded
                and plan.get("prepare") == "fused"
                and sides == dict.fromkeys(("lhs", "rhs"), ("direct", row_bytes))
            ):
                raise exc.BackendUnsupported("cute", "invalid direct NVFP4 scale team")
        elif not (
            plan.get("format", "nvfp4") == "nvfp4"
            and plan.get("prepare") == "fused"
            and ctx.plan_int("cluster_m") == 1
            and isinstance(sides, dict)
            and all(
                isinstance(side := sides.get(name), tuple)
                and len(side) == 2
                and side[0] == "direct"
                for name in ("lhs", "rhs")
            )
            and fold in (64, 128)
            and fold == direct_scale_threads(ctx.plan_int("bn"), ctx.plan_int("bk"))
        ):
            raise exc.BackendUnsupported("cute", "invalid direct NVFP4 scale team")
    if "epilogue_teams" in plan and not (
        type(plan["epilogue_teams"]) is int
        and plan["epilogue_teams"] in (2, 3, 4)
        and "block_scaled_batch_size" in plan
        and plan.get("epilogue_n", 64) in (32, 64)
        # After the scale team's own check: its threads share the registers.
        and epilogue_teams_fit(
            ctx.plan_int("bn"),
            ctx.plan_int("epilogue_n", 64),
            # The MXFP8 form reads its scale atoms as they are: no scale team.
            0 if batched_mxfp8 else ctx.plan_int("scale_fold_threads", 256),
            ctx.plan_int("epilogue_teams"),
        )
    ):
        raise exc.BackendUnsupported(
            "cute",
            "epilogue teams drain a batched tile's column chunks, each thread "
            "with the registers that load a chunk",
        )

    if "block_scaled_batch_size" in plan:
        batches = plan["block_scaled_batch_size"]
        m = ctx.plan_int("m")
        k = ctx.plan_int("k")
        n = ctx.plan_int("n")
        # NVFP4 takes its two multipliers always; MXFP8 both or neither.
        multipliers = not batched_mxfp8 or "row_multiplier_idx" in plan
        # The epilogue stages the rounded BF16 pairs of a gate, else the
        # result; a window program stores from the registers.
        layouts = plan.get("batch_operand_layouts")
        result = layouts.get("out") if isinstance(layouts, dict) else None
        staged_bytes = (
            0
            if "window_program" in plan
            else 2
            if "gated_columns" in plan
            or (
                isinstance(result, tuple)
                and result[:1] in (("torch.bfloat16",), ("torch.float16",))
            )
            else 4
        )
        if not (
            type(batches) is int
            and 1 < batches <= 65535
            and m > 1
            and plan.get("format", "nvfp4") in ("nvfp4", "mxfp8")
            and k % group_k == 0
            and plan.get("prepare") == "fused"
            and plan.get("fused")
            == {"lhs": ("direct", row_bytes), "rhs": ("direct", row_bytes)}
            and (
                not batched_mxfp8
                or (
                    ctx.plan_int("bk") in (128, 256)
                    and "scale_fold_threads" not in plan
                    and nvfp4_pipeline_fits(
                        mxfp8_direct_stage_bytes(
                            ctx.plan_int("bn"),
                            ctx.plan_int("bk"),
                            ctx.plan_int("cluster_m"),
                        ),
                        ctx.plan_int("stages"),
                        ctx.plan_int("bn"),
                        ctx.plan_int("epilogue_n"),
                        staged_bytes,
                        ctx.plan_int("epilogue_teams", 1),
                    )
                )
            )
            and (
                ctx.plan_int("cluster_m") == 1
                or ctx.plan_int("cluster_m") == 2
                and ctx.plan_int("num_sm") >= 2
                and paired_direct_tiles(m, n, k, ctx.plan_int("bn"), ctx.plan_int("bk"))
            )
            and plan.get("persistent") is True
            and (
                plan.get("pdl") is False
                or plan.get("pdl") is True
                and ctx.plan_int("cluster_m") == 1
                and "companion" not in plan
            )
            and k % ctx.plan_int("bk") == 0
            and n % 128 == 0
            and n % ctx.plan_int("bn") == 0
            # The direct ring's depth is free up to its shared memory: the
            # bound of a two-byte result (the planner proved the output's).
            and nvfp4_pipeline_fits(
                nvfp4_stage_bytes(
                    ctx.plan_int("bn"), ctx.plan_int("bk"), ctx.plan_int("cluster_m")
                ),
                ctx.plan_int("stages"),
                ctx.plan_int("bn"),
                ctx.plan_int("epilogue_n", 64),
                2,
                ctx.plan_int("epilogue_teams", 1),
            )
            and plan.get("row_prefix_indices") == (1, 0)
            and type(plan.get("row_prefix_idx")) is int
            and all(
                (type(plan.get(key + "_idx")) is int) is multipliers
                and (key + "_idx" in plan) is multipliers
                for key in ("row_multiplier", "post_multiplier")
            )
        ):
            raise exc.BackendUnsupported(
                "cute", "invalid batched block-scaled wrapper geometry"
            )

        roles = (
            "lhs",
            "rhs",
            "lhs_scale",
            "rhs_scale",
            "row_prefix",
            *(("k_prefix",) if "k_prefix_block" in plan else ()),
            *(("row_base",) if "row_base_index" in plan else ()),
            *(("row_multiplier", "post_multiplier") if multipliers else ()),
            "out",
            *(("window_codes",) if isinstance(program, tuple) else ()),
            *(
                ("route_index", "inverse_owner", "other_out")
                if "row_placement_slots" in plan
                else ()
            ),
        )
        expected = plan.get("batch_operand_layouts")
        if (
            ctx.schema_key is None
            or not isinstance(expected, dict)
            or set(expected) != set(roles)
        ):
            raise exc.BackendUnsupported(
                "cute", "batched block-scaled wrapper needs the bound operand layouts"
            )
        padded_groups = (k // group_k + 3) // 4 * 4
        sa = (m + 127) // 128 * 128 * padded_groups
        sb = (n + 127) // 128 * 128 * padded_groups
        out_n = n
        if "gated_columns" in plan:
            grain = ctx.plan_int("gated_columns")
            if (
                grain not in (1, 2, 4, 8, 16)
                or "row_placement_slots" in plan
                or n % (2 * grain)
                or plan.get("round_dtypes") != ("torch.bfloat16",)
            ):
                raise exc.BackendUnsupported("cute", "invalid paired column epilogue")
            out_n = n // 2
        matrix_layouts = {
            "row_prefix": ((batches + 1,), (1,)),
            "k_prefix": ((batches + 1,), (1,)),
            "row_multiplier": ((batches, m), (m, 1)),
            "post_multiplier": ((batches,), (1,)),
            "out": ((batches, m, out_n), (m * out_n, out_n, 1)),
            "lhs_scale": ((batches, sa), (sa, 1)),
            "rhs_scale": ((batches, sb), (sb, 1)),
        }
        if isinstance(program, tuple):
            # One code per row and window in the atoms a row operand's
            # scales take: 128 rows by four windows, padded to whole atoms.
            atoms = (m + 127) // 128 * 128 * ((out_n // program[0] + 3) // 4 * 4)
            matrix_layouts["window_codes"] = ((batches, atoms), (atoms, 1))
        if "row_placement_slots" in plan:
            slots = ctx.plan_int("row_placement_slots")
            args = [plan.get(k + "_idx") for k in roles]
            if not (
                0 < slots < 1 << 30
                and batches * m < 1 << 31
                and slots * n < 1 << 62
                and all(
                    args.count(plan.get(k + "_idx")) == 1 for k in ("out", "other_out")
                )
            ):
                raise exc.BackendUnsupported("cute", "invalid finite row placement")
            matrix_layouts.update(
                route_index=((batches, m), (m, 1)),
                inverse_owner=((2, slots), (slots, 1)),
                out=((slots, n), (n, 1)),
                other_out=((slots, n), (n, 1)),
            )
        if "row_base_index" in plan:
            # A flat destination and the tensor of its offset: one dimension
            # each, of the bound lengths.
            lengths = []
            for role in ("out", "row_base"):
                spec = expected[role]
                if not (
                    isinstance(spec, tuple)
                    and len(spec) == 3
                    and isinstance(spec[1], tuple)
                    and len(spec[1]) == 1
                    and type(spec[1][0]) is int
                    and spec[1][0] > 0
                ):
                    raise exc.BackendUnsupported(
                        "cute", "invalid flat block-scaled destination"
                    )
                lengths.append(spec[1][0])
            if (
                ctx.plan_int("row_base_index") >= lengths[1]
                or m * out_n >= 1 << 31
                or plan.get("out_idx") == plan.get("row_base_idx")
            ):
                raise exc.BackendUnsupported(
                    "cute", "invalid flat block-scaled destination"
                )
            matrix_layouts.update(
                out=((lengths[0],), (1,)), row_base=((lengths[1],), (1,))
            )
        for role in roles:
            spec = expected[role]
            index = plan.get(role + "_idx")
            if (
                type(index) is not int
                or not 0 <= index < len(ctx.schema_key)
                or not isinstance(spec, tuple)
                or len(spec) != 3
            ):
                raise exc.BackendUnsupported(
                    "cute", "invalid batched block-scaled operand position"
                )
            dtype, shape, strides = spec
            entry = ctx.schema_key[index]
            if (
                not isinstance(shape, tuple)
                or not shape
                or (role not in matrix_layouts and shape[0] != batches)
                or not isinstance(strides, tuple)
                or len(strides) != len(shape)
                or (role in matrix_layouts and matrix_layouts[role] != (shape, strides))
                or (
                    role in ("lhs", "rhs")
                    and strides[0] != (m if role == "lhs" else n) * row_bytes
                )
                or (
                    batched_mxfp8
                    and role in ("lhs", "rhs")
                    and (dtype, shape, strides)
                    != (
                        # A K-leading right operand is a ``[K, N]`` plane.
                        ("torch.float8_e4m3fn", (batches, k, n), (n * k, n, 1))
                        if role == "rhs" and "rhs_k_leading" in plan
                        else (
                            "torch.float8_e4m3fn",
                            (batches, m if role == "lhs" else n, k),
                            ((m if role == "lhs" else n) * k, k, 1),
                        )
                    )
                )
                or (
                    batched_mxfp8
                    and role in ("lhs_scale", "rhs_scale")
                    and dtype not in ("torch.uint8", "torch.float8_e8m0fnu")
                )
                or (
                    "gated_columns" in plan
                    and role == "out"
                    and dtype
                    not in (
                        ("torch.float8_e4m3fn",)
                        if isinstance(program, tuple)
                        else ("torch.bfloat16",)
                        if "gated_lane_pairs" in plan
                        else ("torch.bfloat16", "torch.float32")
                    )
                )
                or (role == "window_codes" and dtype != "torch.uint8")
                or (role in ("route_index", "inverse_owner") and dtype != "torch.int32")
                or (
                    role in ("k_prefix", "row_base")
                    and dtype not in ("torch.int32", "torch.int64")
                )
                or (
                    "row_placement_slots" in plan
                    and role in ("out", "other_out")
                    and dtype != "torch.bfloat16"
                )
                or len(entry) not in (5, 6)
                or entry[:5] != ("tensor", dtype, len(shape), shape, strides)
            ):
                raise exc.BackendUnsupported(
                    "cute",
                    f"batched block-scaled {role} does not match the bound layout",
                )
        if "companion" in plan:
            _check_companion(
                ctx, plan, batches * m, [*(plan[r + "_idx"] for r in roles), *tables]
            )
    elif "companion" in plan:
        raise exc.BackendUnsupported(
            "cute", "a companion pipeline feeds a batched projection only"
        )
    elif not single_mxfp8:
        # One 2-D block-scaled product: the device code reads and stores the
        # caller's tensors in the element types and layouts of the binding.
        expected = plan.get("operand_layouts")
        if (
            ctx.schema_key is None
            or not isinstance(expected, dict)
            or set(expected)
            != {
                *_SINGLE_PRODUCT_OPERANDS,
                *(("rhs1", "rhs1_scale") if dual_b else ()),
                *(role for role in _SINGLE_PRODUCT_ROLES if role + "_idx" in plan),
            }
        ):
            raise exc.BackendUnsupported(
                "cute",
                "block-scaled wrapper needs the bound layouts of its operands, "
                "row bounds and multipliers",
            )
        for role, spec in expected.items():
            index = plan[role + "_idx"]
            if (
                type(index) is not int
                or not 0 <= index < len(ctx.schema_key)
                or not isinstance(spec, tuple)
                or len(spec) != 3
            ):
                raise exc.BackendUnsupported(
                    "cute", "invalid block-scaled operand position"
                )
            dtype, shape, strides = spec
            entry = ctx.schema_key[index]
            if (
                not isinstance(shape, tuple)
                or not isinstance(strides, tuple)
                or len(entry) not in (5, 6)
                or entry[:5] != ("tensor", dtype, len(shape), shape, strides)
            ):
                raise exc.BackendUnsupported(
                    "cute", f"block-scaled {role} does not match the bound layout"
                )


def _check_companion(
    ctx: HostWrapperContext, plan: dict[str, object], rows: int, operands: list[object]
) -> None:
    """``companion``: the launch runs the producer of the row operand on
    companion warps (``companion_block_scaled.py``). One producer task per
    row of the whole batch; the launch state and the producer's arguments
    follow the consumer's in the launch."""
    joined = plan["companion"]
    schema = ctx.schema_key
    assert schema is not None
    if not (
        isinstance(joined, dict)
        and set(joined)
        == {"warps", "chunk", "tasks", "reset", "module", "args", "state"}
        # The consumer's own threads keep their registers beside one or two
        # more warps; its direct MXFP8 form has no transform warps to pass.
        and joined["warps"] in (1, 2)
        and plan.get("format") == "mxfp8"
        and plan.get("pdl") is False
        and type(joined["tasks"]) is int
        and joined["tasks"] == rows
        and type(joined["chunk"]) is int
        and 1 <= joined["chunk"] <= 256
        # A grid of several rows is not resident at once: no grid barrier.
        and joined["reset"] == "epoch"
        and isinstance(joined["module"], str)
        and isinstance(joined["args"], tuple)
        and all(type(index) is int for index in (joined["state"], *joined["args"]))
    ):
        raise exc.BackendUnsupported("cute", "invalid companion pipeline plan")
    state = cast("int", joined["state"])
    arguments = cast("tuple[int, ...]", joined["args"])
    words = state_bytes(rows, cast("int", joined["chunk"])) // 4
    if not (
        # The launch appends the producer's arguments and the state to the
        # consumer's own: none of them is an operand of the contraction.
        arguments == tuple(range(state - len(arguments), state))
        and state == len(schema) - 1
        and all(
            type(index) is int and index < state - len(arguments) for index in operands
        )
        and schema[state][:5] == ("tensor", "torch.int32", 1, (words,), (1,))
    ):
        raise exc.BackendUnsupported(
            "cute", "companion pipeline arguments do not match the launch"
        )


def entry_namespace(
    prefix: str, entry: object, plan: dict[str, object]
) -> dict[str, object]:
    """Bind a whole-root host entry (and a literal alpha) as ``{prefix}_entry`` / ``{prefix}_alpha``."""
    namespace: dict[str, object] = {f"{prefix}_entry": entry}
    if "scale_value" in plan:
        namespace[f"{prefix}_alpha"] = plan["scale_value"]
    return namespace


def entry_host_call(
    body: list[str],
    plan: dict[str, object],
    prefix: str,
    operand_keys: tuple[str, ...],
    trailing_keys: tuple[str, ...] = (),
    trailing: tuple[str, ...] = (),
) -> None:
    """Call ``{prefix}_entry`` with the ``operand_keys`` tensors, the fp32 alpha, the stream, the
    ``trailing_keys`` tensors and the ``trailing`` argument expressions."""
    arguments = [f"arg{plan[key]}" for key in operand_keys]
    alpha = f"arg{plan['scale_idx']}" if "scale_idx" in plan else f"{prefix}_alpha"
    arguments.extend((f"cutlass.Float32({alpha})", "stream"))
    arguments.extend(f"arg{plan[key]}" for key in trailing_keys)
    arguments.extend(trailing)
    body.append(f"    {prefix}_entry(" + ", ".join(arguments) + ")")


def block_scaled_namespace(plan: dict[str, object]) -> dict[str, object]:
    from ...._compiler.cute.block_scaled_prepare import make_block_scaled_entry

    return entry_namespace("_helion_block_scaled", make_block_scaled_entry(plan), plan)


def block_scaled_host_call(body: list[str], plan: dict[str, object]) -> None:
    trailing: tuple[str, ...] = ()
    if "companion" in plan:
        companion = cast("dict[str, Any]", plan["companion"])
        state_and_producer = (companion["state"], *companion["args"])
        trailing = (
            "(" + "".join(f"arg{index}, " for index in state_and_producer) + ")",
        )
    if "window_table_idxs" in plan:
        tables = cast("tuple[int, ...]", plan["window_table_idxs"])
        trailing += ("(" + "".join(f"arg{index}, " for index in tables) + ")",)
    entry_host_call(
        body,
        plan,
        "_helion_block_scaled",
        (
            "lhs_idx",
            "rhs_idx",
            "lhs_scale_idx",
            "rhs_scale_idx",
            "workspace_idx",
            "out_idx",
        ),
        (
            *(("row_prefix_idx",) if "row_prefix_idx" in plan else ()),
            *(
                ("row_multiplier_idx", "post_multiplier_idx")
                if "row_multiplier_idx" in plan
                else ()
            ),
            *(
                ("route_index_idx", "inverse_owner_idx", "other_out_idx")
                if "row_placement_slots" in plan
                else ()
            ),
            *(
                key
                for key in (
                    "gate_table_idx",
                    "window_codes_idx",
                    "k_prefix_idx",
                    "row_base_idx",
                )
                if key in plan
            ),
            *(("rhs1_idx", "rhs1_scale_idx") if plan.get("dual_b") is True else ()),
        ),
        trailing,
    )


EMITTERS = (
    HostWrapperEmitter(
        "block_scaled_mma",
        emit_block_scaled,
        namespace=block_scaled_namespace,
        host_call=block_scaled_host_call,
        # The entry is rendered and exec'd (``__module__`` None) and its
        # imports are function-local, so the helper walk cannot reach these.
        source_dependencies=(
            "exc.py",
            "_compiler/cute/block_scaled_config.py",
            "_compiler/cute/block_scaled_epilogue.py",
            "_compiler/cute/_flash_row_mma_runtime.py",
            "_compiler/cute/_flash_runtime.py",
            "_compiler/cute/epilogue_helpers.py",
            "_compiler/cute/gelu_tanh_approx.py",
            "language/_decorators.py",
            "language/_gelu_tanh_approx.py",
            "_compiler/ast_extension.py",
            "_compiler/cute/math_templates.py",
            "_compiler/inductor_lowering.py",
            # ``block_scaled_window_program`` proves its panels with it.
            "_compiler/cute/block_scaled_gated_columns.py",
            "_compiler/cute/block_scaled_prepare.py",
            "_compiler/cute/block_scaled_runtime.py",
            "_compiler/cute/tcgen05/pointwise_epilogue.py",
            "_compiler/cute/block_scaled_window_program.py",
            "_compiler/cute/block_scaled_window_runtime.py",
            "_compiler/cute/companion_device.py",
            "_compiler/cute/inline_asm_helpers.py",
            "_compiler/cute/_mlir_compat.py",
            "_compiler/cute/vec_utils.py",
            "_compiler/inline_asm_constraints.py",
            "language/inline_asm_ops.py",
            "_compiler/cute/device/ptx.py",
            # ``block_scaled_config`` imports the provenance tag; its closure.
            "_compiler/cute/block_scaled_provenance.py",
            "_compiler/compile_environment.py",
            "_compiler/host_function.py",
            "_compiler/indexing_strategy.py",
            "_compiler/rebound_dims.py",
            "_compiler/variable_origin.py",
            "language/_tracing_ops.py",
            "language/creation_ops.py",
            "language/memory_ops.py",
            "language/quantized_ops.py",
            "language/tile_ops.py",
            "language/view_ops.py",
            "_compiler/cute/mxfp8_mma.py",
            "_compiler/cute/mxfp8_prepare.py",
        ),
    ),
)
