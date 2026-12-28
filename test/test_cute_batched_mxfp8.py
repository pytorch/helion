"""The batched whole-K MXFP8 contraction on CPU: its plans, the proofs it
declines, its search vocabulary and the wrapper's own layout proof.

``hl.dot_scaled(a[e, m, :], sa[e, atoms], "e4m3", w[e, n, :].T, sw[e, atoms],
"e4m3")`` under a leading batch index reaches the batched block-scaled
consumer NVFP4 uses (``helion._testing.cute_batched_mxfp8``).
"""

from __future__ import annotations

from collections import Counter
from functools import cache
import inspect
import re
import sys
from typing import TYPE_CHECKING
from typing import Any

import pytest
import torch

import helion
from helion import exc
from helion._compiler.autotuner_heuristics.common import dedupe_configs
from helion._compiler.cute import block_scaled_config
from helion._compiler.cute import block_scaled_dot
from helion._compiler.cute import block_scaled_k_prefix
from helion._compiler.cute import block_scaled_mma
from helion._compiler.cute import block_scaled_row_base
from helion._compiler.cute import block_scaled_runtime
from helion._compiler.cute import block_scaled_window_program
from helion._compiler.cute.autotune.heuristics.cute_block_scaled import (
    CuteBlockScaledMmaHeuristic,
)
from helion._compiler.cute.block_scaled_config import BALANCED_MAX_BATCHES
from helion._compiler.cute.block_scaled_config import K_PREFIX_K_LIMIT
from helion._compiler.cute.block_scaled_config import POOLED_MAX_BATCHES
from helion._compiler.cute.block_scaled_config import RHS_STREAM
from helion._compiler.cute.block_scaled_config import accumulator_frees_at_load
from helion._compiler.cute.block_scaled_config import balanced_batch_work
from helion._compiler.cute.block_scaled_config import balanced_worker_grid
from helion._compiler.cute.block_scaled_config import balanced_worker_shares
from helion._compiler.cute.block_scaled_config import block_scaled_choices
from helion._compiler.cute.block_scaled_config import mxfp8_accumulator_overlap
from helion._compiler.cute.block_scaled_config import mxfp8_direct_stage_bytes
from helion._compiler.cute.block_scaled_config import mxfp8_second_accumulator_fits
from helion._compiler.cute.block_scaled_config import normalize_block_scaled_config
from helion._compiler.cute.block_scaled_config import nvfp4_pipeline_fits
from helion._compiler.cute.block_scaled_prepare import make_block_scaled_entry
from helion._compiler.cute.block_scaled_provenance import IntegerRecipe
from helion._compiler.cute.block_scaled_window_program import valid_window_program
from helion._compiler.cute.block_scaled_window_runtime import converted_entry
from helion._testing import cute_batched_block_scaled
from helion._testing import cute_batched_mxfp8
from helion._testing import import_path
from helion._testing import patch_target_facts
from helion._testing.cute_batched_block_scaled import batched_config
from helion._testing.cute_batched_block_scaled import batched_operands
from helion._testing.cute_batched_mxfp8 import FACTORS
from helion._testing.cute_batched_mxfp8 import MX_WINDOWS
from helion._testing.cute_batched_mxfp8 import atom_bytes
from helion._testing.cute_batched_mxfp8 import batched_mxfp8
from helion._testing.cute_batched_mxfp8 import batched_mxfp8_config
from helion._testing.cute_batched_mxfp8 import batched_mxfp8_operands
from helion._testing.cute_batched_mxfp8 import place_scales
from helion._testing.cute_batched_mxfp8 import reference_product
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import cpu_bind_in_outer_trace
from helion._testing.cute_codegen import cpu_target
from helion._testing.cute_codegen import whole_refusal
from helion._testing.cute_codegen import with_index_type
from helion._testing.cute_dense_tcgen05 import wrapper_plans
from helion.language import memory_ops
from helion.runtime.cute.host_wrappers.block_scaled import emit_block_scaled
from helion.runtime.cute.host_wrappers.context import HostWrapperContext
from helion.runtime.cute.host_wrappers.mma_dag import MmaDagAliasGuard
from helion.runtime.cute.launch_descriptor import _alias_plan

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from helion.runtime.kernel import BoundKernel

pytestmark = pytest.mark.cpu_only

FORMS = ("plain", "glu8", "glu8_bf16", "clamped", "scaled", "placed")


def test_capability_marker_keeps_its_module_name_and_value() -> None:
    """Kernels outside the repository probe the marker by module and name and
    write the batched ``dot_scaled`` form only where it reads 1."""
    assert vars(block_scaled_dot)["BLOCK_SCALED_BATCHED_DOT_ABI"] == 1
    assert vars(block_scaled_dot)["BLOCK_SCALED_LEADING_RHS_ABI"] == 1
    assert vars(block_scaled_dot)["BLOCK_SCALED_PAIRED_FORMS_ABI"] == 1
    assert vars(block_scaled_k_prefix)["BLOCK_SCALED_K_PREFIX_ABI"] == 1
    assert vars(block_scaled_config)["BLOCK_SCALED_BALANCED_WORKERS_ABI"] == 1
    assert vars(block_scaled_config)["BLOCK_SCALED_ACCUMULATOR_OVERLAP_ABI"] == 1
    assert vars(block_scaled_config)["BLOCK_SCALED_RHS_STREAM_ABI"] == 1
    assert vars(block_scaled_row_base)["BLOCK_SCALED_ROW_BASE_ABI"] == 1
    assert vars(block_scaled_window_program)["BLOCK_SCALED_WINDOW_PROGRAM_ABI"] == 1
    assert vars(block_scaled_window_program)["BLOCK_SCALED_WINDOW_GATE_ABI"] == 1
    assert vars(block_scaled_window_program)["BLOCK_SCALED_WINDOW_BF16_LOOKUP_ABI"] == 1
    assert vars(block_scaled_config)["BLOCK_SCALED_MXFP8_PAIRED_PLACEMENT_ABI"] == 1
    assert vars(block_scaled_config)["BLOCK_SCALED_ROWS_FIRST_ABI"] == 1
    assert vars(block_scaled_config)["BLOCK_SCALED_POOLED_LEADING_RHS_ABI"] == 1


# The reference program with the type of its row indices named, the 32-bit
# control and the 64-bit one: the shared kernel does not name it and takes
# HELION_INDEX_DTYPE. The expectations of this module are facts of 32-bit
# row indices (a gate keeps its form under them, a mask is compared in
# them), so ``_bound`` binds the 32-bit program by name: the same programs
# under either setting of the variable. What 64-bit indices change is held
# by ``test_row_indices_of_64_bits_keep_the_form_and_decline_a_gate``.
_NARROW_INDICES = helion.kernel(
    batched_mxfp8.fn,
    backend="cute",
    static_shapes=True,
    autotune_effort="none",
    fast_math=False,
    cute_exact_division=True,
    index_dtype=torch.int32,
)
_WIDE_INDICES = helion.kernel(
    batched_mxfp8.fn,
    backend="cute",
    static_shapes=True,
    autotune_effort="none",
    fast_math=False,
    cute_exact_division=True,
    index_dtype=torch.int64,
)


@cache
def _bound(form: str, shape: tuple[tuple[str, int], ...] = ()):
    """The reference program under 32-bit row indices, named."""
    args = batched_mxfp8_operands("cpu", form, **dict(shape))
    with cpu_target():
        return cpu_bind(_NARROW_INDICES, args), args


@cache
def _plan(
    form: str,
    overrides: tuple[tuple[str, object], ...] = (),
    shape: tuple[tuple[str, int], ...] = (),
) -> dict[str, object]:
    bound, _ = _bound(form, shape)
    with cpu_target():
        (plan,) = wrapper_plans(bound.to_code(batched_mxfp8_config(**dict(overrides))))
    return plan


def _roles(plan: dict[str, object], args: tuple) -> dict[str, torch.Tensor]:
    """Wrapper roles of the fixture's arguments, in their order."""
    a, b, sa, sb, out, edges = args[:6]
    roles = {
        "lhs": a,
        "rhs": b,
        "lhs_scale": sa,
        "rhs_scale": sb,
        "out": out,
        "row_prefix": edges,
    }
    if "row_multiplier_idx" in plan:
        roles["row_multiplier"], roles["post_multiplier"] = args[7:9]
    if "row_placement_slots" in plan:
        roles["route_index"], roles["inverse_owner"], roles["other_out"] = args[9:12]
    if "window_codes_idx" in plan:
        roles["window_codes"] = args[12]
    if "k_prefix_idx" in plan:
        roles["k_prefix"] = args[13]
    if "row_base_idx" in plan:
        roles["row_base"] = args[14]
    return roles


def _schema(
    plan: dict[str, object], roles: dict[str, torch.Tensor], tables: tuple = ()
) -> list:
    positions = [(plan[role + "_idx"], tensor) for role, tensor in roles.items()]
    positions.extend(zip(plan.get("window_table_idxs", ()), tables, strict=True))
    schema: list = [()] * (len(positions) + 1)
    for index, tensor in positions:
        assert isinstance(index, int)
        schema[index] = (
            "tensor",
            str(tensor.dtype),
            tensor.ndim,
            tuple(tensor.shape),
            tensor.stride(),
            16,
        )
    return schema


def _emit(plan: dict[str, object], schema: list) -> None:
    emit_block_scaled(HostWrapperContext([], [], plan, None, schema, None, None), plan)


def test_dense_table_gate_keeps_the_mxfp8_fp32_store() -> None:
    args = batched_mxfp8_operands("cpu", "glu8", e=3, m=19, k=128, columns=128)
    table = torch.empty(65536)
    kernel = with_index_type(batched_mxfp8)
    values = kernel.normalize_args(*args, gate_table=table)
    with cpu_target():
        bound = cpu_bind(kernel, values)
        (plan,) = wrapper_plans(bound.to_code(batched_mxfp8_config()))
    assert plan["gated_columns"] == 8 and "gate_table_idx" in plan
    assert plan["batch_operand_layouts"]["out"][0] == "torch.float32"
    assert not bound.config_spec.tcgen05.gated_lane_pairs_available


@pytest.mark.parametrize("form", FORMS)
def test_every_epilogue_reaches_the_batched_consumer(form: str) -> None:
    """One mechanism for both formats: the plan is the NVFP4 batch's with a
    format, E4M3 rows read at their K width and no workspace."""
    plan = _plan(form)
    common = {
        "kind": "block_scaled_mma",
        "format": "mxfp8",
        "m": 137,
        "n": 128,
        "k": 256,
        "bn": 128,
        "bk": 128,
        "stages": 2,
        "cluster_m": 1,
        "persistent": True,
        "prepare": "fused",
        "fused": {"lhs": ("direct", 256), "rhs": ("direct", 256)},
        "block_scaled_batch_size": 3,
        "row_prefix_indices": (1, 0),
        "workspace_bytes": 1,
        "round_dtypes": ("torch.bfloat16",),
        "scale_value": 1.0,
    }
    assert {key: plan[key] for key in common} == common
    # The single-matrix MXFP8 keys stay with that plan.
    assert not {"fused_scales", "sf_tma", "epilogue_mode", "tile_m"} & plan.keys()
    assert ("gated_columns" in plan) == (form in ("glu8", "glu8_bf16", "clamped"))
    assert plan.get("gated_clamp") == ((1.625, 4.75) if form == "clamped" else None)
    assert plan.get("row_placement_slots") == (139 if form == "placed" else None)
    multipliers = {"row_multiplier_idx", "post_multiplier_idx"}
    assert (multipliers <= plan.keys()) == (form == "scaled")
    assert (multipliers & plan.keys() == set()) == (form != "scaled")
    bound, args = _bound(form)
    roles = _roles(plan, args)
    layouts = plan["batch_operand_layouts"]
    assert isinstance(layouts, dict)
    assert layouts["lhs"] == ("torch.float8_e4m3fn", (3, 137, 256), (35072, 256, 1))
    assert layouts["rhs"] == ("torch.float8_e4m3fn", (3, 128, 256), (32768, 256, 1))
    assert layouts["lhs_scale"][1] == (3, atom_bytes(137, 8)) == (3, 2048)
    assert layouts["out"][0] == str(roles["out"].dtype)
    # The wrapper proves the same layouts again from the launch's own schema.
    _emit(plan, _schema(plan, roles))


# Whole row tile pairs, two K tiles and two column tiles: what two CTAs a
# tile need, and a K prefix of more than one block.
K_SHAPE = (("m", 256), ("k", 512), ("columns", 256))
PAIR = (("cute_scaled_cluster_m", 2),)
# Two accumulators of 256 columns: they share the columns the scales take.
OVERLAP = (
    ("cute_scaled_tile_n", 256),
    ("cute_scaled_stages", 4),
    ("cute_scaled_accumulator_stages", 2),
)


@pytest.mark.parametrize("form", ["plain", "placed"])
def test_batched_pdl_survives_search_and_respects_an_opt_out(form: str) -> None:
    """The dense and row-placement searches repair the schedule separately."""
    bound, args = _bound(form)
    config = batched_mxfp8_config(cute_scaled_accumulator_stages=2, cute_pdl=True)
    with cpu_target():
        spec = bound.config_spec
        selected = spec.create_config_generation().transfer_seed(config)
        disabled = spec.create_config_generation(
            overrides={"cute_pdl": False}
        ).transfer_seed(config)
        assert selected is not None and disabled is not None
        source = bound.to_code(selected[1])
        (plan,) = wrapper_plans(source)
        (plain,) = wrapper_plans(bound.to_code(disabled[1]))
    assert plan["pdl"] is True and plan["accumulator_stages"] == 2
    assert plain == plan | {"pdl": False} and _plan(form)["pdl"] is False
    # The native launch owns the dependency. Its replaced root stays inert.
    assert "griddepcontrol" not in source and "_helion_cute_use_pdl" not in source
    schema = _schema(plan, _roles(plan, args))
    _emit(plan, schema)
    for invalid in ({"pdl": 1}, {"companion": {}}):
        with pytest.raises(exc.BackendUnsupported, match="wrapper geometry"):
            _emit(plan | invalid, schema)


def test_batched_pdl_requires_the_single_cta_direct_policy() -> None:
    bound, args = _bound("plain", K_SHAPE)
    with cpu_target():
        # Generic release and spread settings are inert for a native plan.
        single = batched_mxfp8_config(cute_pdl=True)
        custom = batched_mxfp8_config(
            cute_pdl=True, cute_pdl_release="none", cute_pdl_spread=True
        )
        assert wrapper_plans(bound.to_code(custom)) == wrapper_plans(
            bound.to_code(single)
        )
        config = batched_mxfp8_config(cute_pdl=True, cute_scaled_cluster_m=2)
        with pytest.raises(exc.BackendUnsupported, match="one CTA per tile"):
            bound.to_code(config)
        repaired = dict(config.config)
        bound.config_spec.normalize(repaired, _fix_invalid=True)
        assert repaired["cute_pdl"] is False
    pair = _plan("plain", PAIR, K_SHAPE)
    schema = _schema(pair, _roles(pair, args))
    _emit(pair, schema)
    with pytest.raises(exc.BackendUnsupported, match="wrapper geometry"):
        _emit(pair | {"pdl": True}, schema)


@pytest.mark.parametrize("form", ["leading", "leading_placed"])
def test_right_operand_read_along_its_leading_axis(form: str) -> None:
    """``w[e, :, n]`` contracts the rows of ``w[e]`` and keeps its columns:
    the plan of the K-contiguous form with the right operand's layout
    turned; the wrapper proves that layout from the launch. Two CTAs take a
    tile where the K-contiguous form's do."""
    twin = _plan("placed" if form == "leading_placed" else "plain")
    plan = _plan(form)
    assert plan["rhs_k_leading"] is True and "rhs_k_leading" not in twin
    layouts, twin_layouts = plan["batch_operand_layouts"], twin["batch_operand_layouts"]
    assert isinstance(layouts, dict) and isinstance(twin_layouts, dict)
    # [E, K, columns]: a K step is a run of whole column lines.
    assert layouts["rhs"] == ("torch.float8_e4m3fn", (3, 256, 128), (32768, 128, 1))
    assert layouts | {"rhs": twin_layouts["rhs"]} == twin_layouts
    turned = {"rhs_k_leading", "batch_operand_layouts"}
    assert {key: value for key, value in plan.items() if key not in turned} == {
        key: value for key, value in twin.items() if key not in turned
    }
    bound, args = _bound(form)
    roles = _roles(plan, args)
    _emit(plan, _schema(plan, roles))
    k_contiguous = args[1].transpose(1, 2).contiguous()
    for altered, operands in (
        # The K-contiguous bytes of the same weight are the other form's operand,
        (plan, roles | {"rhs": k_contiguous}),
        # the other form's plan does not read this one,
        (twin, roles),
        # and two CTAs do not share the last of these 137 rows.
        (plan | {"cluster_m": 2}, roles),
        (plan | {"rhs_k_leading": 1}, roles),
    ):
        with pytest.raises(exc.BackendUnsupported):
            _emit(altered, _schema(plan, operands))
    with cpu_target():
        spec = bound.config_spec
        assert spec.tcgen05.batched_mxfp8_leading_rhs
        assert not _bound("plain")[0].config_spec.tcgen05.batched_mxfp8_leading_rhs
        with pytest.raises(exc.BackendUnsupported, match="cute_scaled_cluster_m=2"):
            bound.to_code(batched_mxfp8_config(cute_scaled_cluster_m=2))
    # Whole tile pairs: the K-contiguous pair's plan with the layout turned.
    pair = _plan(form, PAIR, K_SHAPE)
    pair_twin = _plan("placed" if form == "leading_placed" else "plain", PAIR, K_SHAPE)
    assert pair["cluster_m"] == pair_twin["cluster_m"] == 2
    assert {key: value for key, value in pair.items() if key not in turned} == {
        key: value for key, value in pair_twin.items() if key not in turned
    }
    _emit(pair, _schema(pair, _roles(pair, _bound(form, K_SHAPE)[1])))
    # One pool of workers walks it as it walks the K-contiguous form: a
    # worker takes the operand planes of a tile's product as it reaches the
    # tile, whichever axis of the right one leads. The plan of the grid per
    # batch with the pool's flag, one CTA a tile and two; a placement also
    # takes the pool's mixed row order.
    pool = (("cute_scaled_persistent", "pooled"),)
    pooled = _plan(form, pool)
    assert pooled == plan | {"pooled": True}
    _emit(pooled, _schema(pooled, roles))
    pooled_pair = _plan(form, (*PAIR, *pool), K_SHAPE)
    assert pooled_pair == pair | {"pooled": True}
    _emit(pooled_pair, _schema(pooled_pair, _roles(pair, _bound(form, K_SHAPE)[1])))
    if form == "leading_placed":
        mixed = _plan(form, (*pool, ("cute_scaled_mixed_rows", True)))
        assert mixed == pooled | {"mixed_rows": True}


@pytest.mark.parametrize("form", ["k_prefix", "k_prefix_leading", "k_block_256"])
def test_operands_masked_to_a_prefix_of_the_contraction_axis(form: str) -> None:
    """Both operands and their scales under ``arange(K) // block * block <
    bounds[e + 1] - bounds[e]``: the plan of the unmasked form with the bound
    tensor and the block, and K tiles that divide the block; two CTAs a tile
    count the K tiles of their batch alike. A mask the consumer does not
    reproduce declines; it is never dropped."""
    twin = _plan("leading" if form == "k_prefix_leading" else "plain", (), K_SHAPE)
    plan = _plan(form, (), K_SHAPE)
    block = 256 if form == "k_block_256" else 128
    assert plan["k_prefix_block"] == block
    assert plan["k_prefix_comparison_int32"] is True
    layouts, twin_layouts = plan["batch_operand_layouts"], twin["batch_operand_layouts"]
    assert isinstance(layouts, dict) and isinstance(twin_layouts, dict)
    assert layouts == twin_layouts | {"k_prefix": ("torch.int64", (4,), (1,))}
    # The bound follows the row bound in the layouts, as in the arguments.
    assert list(layouts).index("k_prefix") == list(layouts).index("row_prefix") + 1
    added = {
        "k_prefix_block",
        "k_prefix_comparison_int32",
        "k_prefix_idx",
        "batch_operand_layouts",
    }
    moved = {key for key in twin if key.endswith("_idx")}
    assert {k: v for k, v in plan.items() if k not in added | moved} == {
        k: v for k, v in twin.items() if k not in added | moved
    }
    bound, args = _bound(form, K_SHAPE)
    roles = _roles(plan, args)
    assert roles["k_prefix"] is not roles["row_prefix"]
    _emit(plan, _schema(plan, roles))
    # Two CTAs a tile: the same plan, and the pair's of the unmasked form.
    pair = _plan(form, PAIR, K_SHAPE)
    assert pair == plan | {"cluster_m": 2}
    pair_twin = _plan(
        "leading" if form == "k_prefix_leading" else "plain", PAIR, K_SHAPE
    )
    assert {k: v for k, v in pair.items() if k not in added | moved} == {
        k: v for k, v in pair_twin.items() if k not in added | moved
    }
    _emit(pair, _schema(pair, roles))
    for altered, operands in (
        # Bounds of another length or type, a block the K tiles do not
        # divide and a plan without its block.
        (plan, roles | {"k_prefix": torch.empty(5, dtype=torch.int64)}),
        (plan, roles | {"k_prefix": torch.empty(4, dtype=torch.float32)}),
        (plan | {"k_prefix_block": 64}, roles),
        (plan | {"k_prefix_block": 0}, roles),
        ({k: v for k, v in plan.items() if k != "k_prefix_block"}, roles),
        ({k: v for k, v in plan.items() if k != "k_prefix_comparison_int32"}, roles),
    ):
        with pytest.raises(exc.BackendUnsupported):
            _emit(altered, _schema(plan, operands))
    with cpu_target():
        spec = bound.config_spec
        assert spec.tcgen05.batched_mxfp8_k_block == block
        assert (
            _bound("plain", K_SHAPE)[0].config_spec.tcgen05.batched_mxfp8_k_block == 0
        )
        wide = batched_mxfp8_config(cute_scaled_tile_k=256, cute_scaled_stages=3)
        if block == 256:
            (plan_256,) = wrapper_plans(bound.to_code(wide))
            assert (plan_256["bk"], plan_256["k_prefix_block"]) == (256, 256)
        else:
            # Half of a 256-element K tile would be masked.
            with pytest.raises(exc.InvalidConfig, match="cute_scaled_tile_k"):
                bound.to_code(wide)
    choices = block_scaled_choices(
        batched=True, single_output=True, batched_mxfp8=True, k_prefix_block=block
    )
    dense = block_scaled_choices(batched=True, single_output=True, batched_mxfp8=True)
    assert choices == dense | {
        "cute_scaled_tile_k": (256, 128) if block == 256 else (128,),
        "cute_scaled_persistent": _UNPOOLED(dense),
    }
    assert block_scaled_choices(
        batched=True, k_prefix_block=block
    ) == block_scaled_choices(batched=True)


@pytest.mark.parametrize("form", ["flat", "flat_leading"])
def test_rows_stored_behind_a_device_offset_of_a_flat_destination(form: str) -> None:
    """``flat[base[1] // 2 + edges[e] * N + m * N + n]`` in 64 bits: the plan
    of the slab form with a one-dimensional destination, the offsets' tensor,
    its entry and the shift that makes it elements; pairs, a second
    accumulator and a K prefix keep theirs. The wrapper proves both tensors
    again."""
    slab = "leading" if form == "flat_leading" else "plain"
    twin, plan = _plan(slab), _plan(form)
    assert (plan["row_base_index"], plan["row_base_shift"]) == (1, 1)
    layouts, twin_layouts = plan["batch_operand_layouts"], twin["batch_operand_layouts"]
    assert isinstance(layouts, dict) and isinstance(twin_layouts, dict)
    assert layouts == twin_layouts | {
        "row_base": ("torch.int64", (2,), (1,)),
        "out": ("torch.bfloat16", (3 * 137 * 128 + 64,), (1,)),
    }
    # The offsets follow the row bound in the layouts, as in the arguments.
    assert list(layouts).index("row_base") == list(layouts).index("row_prefix") + 1
    added = {
        "row_base_index",
        "row_base_shift",
        "row_base_idx",
        "batch_operand_layouts",
    }
    moved = {key for key in twin if key.endswith("_idx")}
    assert {k: v for k, v in plan.items() if k not in added | moved} == {
        k: v for k, v in twin.items() if k not in added | moved
    }
    _, args = _bound(form)
    roles = _roles(plan, args)
    _emit(plan, _schema(plan, roles))
    for overrides in (PAIR, OVERLAP, (*PAIR, *OVERLAP)):
        wide = _plan(form, overrides, K_SHAPE)
        wide_twin = _plan(slab, overrides, K_SHAPE)
        assert wide["cluster_m"] == (2 if PAIR[0] in overrides else 1)
        assert {k: v for k, v in wide.items() if k not in added | moved} == {
            k: v for k, v in wide_twin.items() if k not in added | moved
        }
        _emit(wide, _schema(wide, _roles(wide, _bound(form, K_SHAPE)[1])))
    for altered, operands in (
        # Offsets of another type, an entry past them, a shift of no power of
        # two below 2**32, a destination of two dimensions or of the offsets'
        # own storage, and the forms whose stores are not the plain one.
        (plan, roles | {"row_base": torch.empty(2, dtype=torch.float32)}),
        (plan, roles | {"row_base": torch.empty(1, dtype=torch.int64)}),
        (plan, roles | {"out": torch.empty(3 * 137, 128, dtype=torch.bfloat16)}),
        (plan | {"row_base_shift": 32}, roles),
        (plan | {"row_base_index": -1}, roles),
        (plan | {"row_base_idx": plan["out_idx"]}, roles),
        (plan | {"row_multiplier_idx": 9}, roles),
        (plan | {"gated_columns": 8}, roles),
        ({k: v for k, v in plan.items() if k != "row_base_shift"}, roles),
        ({k: v for k, v in plan.items() if k != "row_base_idx"}, roles),
    ):
        with pytest.raises(exc.BackendUnsupported):
            _emit(altered, _schema(plan, operands))


def test_a_block_longer_than_the_contraction_axis_is_the_whole_axis() -> None:
    """A mask in blocks longer than K keeps all of K or nothing. The consumer
    rounds a batch's K extent up to blocks in 32 bits, where 2**31 - 128
    wraps: the plan names K as the block, the plan of a mask in K-element
    blocks, and the launch refuses a block above K."""
    plan = _plan("k_block_whole", (), K_SHAPE)
    twin = _plan("k_prefix", (), K_SHAPE)
    k = dict(K_SHAPE)["k"]
    assert plan["k_prefix_block"] == plan["k"] == k
    assert plan == twin | {"k_prefix_block": k}
    _, args = _bound("k_block_whole", K_SHAPE)
    roles = _roles(plan, args)
    schema = _schema(plan, roles)
    _emit(plan, schema)
    for block in (2 * k, 2**31 - 128):
        with pytest.raises(exc.BackendUnsupported, match="contraction-axis prefix"):
            _emit(plan | {"k_prefix_block": block}, schema)


def test_a_contraction_axis_with_a_prefix_stays_below_its_limit() -> None:
    """The consumer rounds a batch's K extent up to prefix blocks in 32 bits,
    as extent + block - 1. The extent is at most K rounded up to a K tile
    and the block at most K: below the limit the sum fits, and at K = block
    = 2**30 + 128, which the planner's other limits admit, it wraps. The plan
    declines an axis of the limit or more by name (here the limit is lowered
    to the fixture's K, which plans otherwise) and the launch refuses it."""
    assert K_PREFIX_K_LIMIT == 2**30
    for bk in (64, 128, 256):
        longest = K_PREFIX_K_LIMIT - 1
        padded = -(-longest // bk) * bk
        assert padded + longest - 1 <= 2**31 - 1
    assert 2 * (2**30 + 128) - 1 > 2**31 - 1
    k = dict(K_SHAPE)["k"]
    args = batched_mxfp8_operands("cpu", "k_prefix", **dict(K_SHAPE))
    with pytest.MonkeyPatch.context() as patch, cpu_target():
        patch.setattr(block_scaled_mma, "K_PREFIX_K_LIMIT", k)
        short = cpu_bind(_NARROW_INDICES, args)
        with pytest.raises(exc.BackendUnsupported, match="of fewer than"):
            short.to_code(batched_mxfp8_config())
    plan = _plan("k_prefix", (), K_SHAPE)
    schema = _schema(plan, _roles(plan, _bound("k_prefix", K_SHAPE)[1]))
    _emit(plan, schema)
    with pytest.raises(exc.BackendUnsupported, match="elements along K"):
        _emit(plan | {"k": K_PREFIX_K_LIMIT}, schema)


def test_a_flat_store_compares_its_end_without_adding_to_the_address() -> None:
    """The origin of rows behind a device offset is any 64-bit value. The
    check takes the count from the destination's elements: added to the
    address it wraps just below 2**63, where a packet at 2**63 - 8 and a
    tail element at 2**63 - 1 passed. (Int64 tensors wrap as the device's
    arithmetic does.)"""
    elements = 4096

    def inside(address: int, count: int) -> bool:
        at = torch.tensor(address, dtype=torch.int64)
        return bool(block_scaled_runtime.flat_store_inside(at, count, elements))

    for count in (8, 1):
        assert inside(0, count) and inside(elements - count, count)
        assert not inside(-1, count)
        assert not inside(elements - count + 1, count)
        assert not inside(2**63 - count, count)
        assert not inside(-(2**63), count)


@pytest.mark.parametrize(
    "form",
    [
        "flat_narrow",
        "flat_unit3",
        "flat_next_edge",
        "flat_unit33",
        "flat_strided_base",
        "flat_doubled",
        "flat_narrow_unit",
    ],
)
def test_a_flat_index_the_consumer_cannot_reproduce_declines(form: str) -> None:
    """A 32-bit sum of a device offset (it wraps where the consumer does
    not), an offset divided by no power of two and rows behind another
    batch's bound; an offset divided by 2**32 and offsets of another stride,
    which the launch's wrapper refuses, decline here with the others; a
    sum that is no sum of the form's four terms; and an int32 offset divided
    by 2**31, a unit its type does not hold: the source divides by -2**31
    where the consumer would shift by 31 bits. (Under 64-bit row indices the
    first kernel's sum is a 64-bit one, which the consumer reproduces.)"""
    bound, _ = _bound(form)
    with cpu_target(), pytest.raises(exc.BackendUnsupported, match="flat destination"):
        bound.to_code(batched_mxfp8_config())


def test_a_shared_sum_is_not_walked_along_each_of_its_paths(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """``at = at + at``, 24 times over, is one expression with 2**24 paths to
    its leaves. The walk that flattens a flat index ends at the fifth term."""
    walk = block_scaled_row_base._terms
    calls = []

    def counted(*args: object) -> bool:
        calls.append(1)
        return walk(*args)

    monkeypatch.setattr(block_scaled_row_base, "_terms", counted)
    bound, _ = _bound("flat_doubled")
    with cpu_target(), pytest.raises(exc.BackendUnsupported, match="flat destination"):
        bound.to_code(batched_mxfp8_config())
    assert 0 < len(calls) < 256


@pytest.mark.parametrize(
    ("form", "error", "reason"),
    [
        # One side masked alone, positions that are not whole blocks and a
        # bound of another batch: the consumer reproduces none of them.
        ("k_one_side", exc.InvalidConfig, "proved packed contraction"),
        ("k_ragged", exc.InvalidConfig, "proved packed contraction"),
        # A scale left unmasked, or masked in other blocks than its data: a
        # masked product could be a NaN that skipping the block would hide.
        ("k_plain_scales", exc.InvalidConfig, "proved packed contraction"),
        ("k_scale_block", exc.InvalidConfig, "proved packed contraction"),
        # Blocks that no K tile of whole scale chunks divides.
        ("k_block_96", exc.InvalidConfig, "proved packed contraction"),
        # The data's mask compared in 64 bits and its scales' in 32: from a
        # bound of 2**31 on they keep different blocks. (Under 64-bit row
        # indices both are compared in 64.)
        ("k_wide_positions", exc.InvalidConfig, "proved packed contraction"),
        # A block of 2**32 + 128 on 32-bit positions: the data's mask
        # multiplies by the wrapped 128 and keeps one block, where the plan
        # would name all of K.
        ("k_block_wrapped", exc.InvalidConfig, "proved packed contraction"),
        ("k_other_edge", exc.BackendUnsupported, "whole K blocks"),
    ],
)
def test_a_mask_the_consumer_cannot_reproduce_declines(
    form: str, error: type[Exception], reason: str
) -> None:
    bound, _ = _bound(form, K_SHAPE)
    with cpu_target():
        exposed = error is exc.BackendUnsupported
        assert bound.config_spec.cute_scaled_mma_available is exposed
        with pytest.raises(error, match=reason):
            bound.to_code(batched_mxfp8_config())


def test_schedules_of_the_direct_consumer() -> None:
    """K tiles of whole scale chunks, a ring bounded by shared memory, the
    paired tile and the second accumulator all reach the plan."""
    wide = (("m", 512), ("k", 512), ("columns", 256))
    paired = _plan(
        "plain",
        (
            ("cute_scaled_cluster_m", 2),
            ("cute_scaled_tile_k", 256),
            ("cute_scaled_stages", 3),
            ("cute_scaled_epilogue_n", 32),
        ),
        wide,
    )
    assert (paired["cluster_m"], paired["bk"], paired["stages"]) == (2, 256, 3)
    assert paired["epilogue_n"] == 32 and paired["fused"]["lhs"] == ("direct", 512)
    deep = _plan(
        "plain",
        (("cute_scaled_persistent", "shared"), ("cute_scaled_stages", 6)),
        wide,
    )
    assert (deep["bk"], deep["stages"], deep["persistent"]) == (128, 6, True)
    kept = _plan("plain", (("cute_scaled_retain_rhs", True),))
    assert kept == _plan("plain") | {"retain_rhs": True}
    streamed = _plan("plain", (("cute_scaled_retain_rhs", RHS_STREAM),))
    assert streamed == _plan("plain") | {"stream_rhs": True}
    twice = _plan(
        "glu8",
        (
            ("cute_scaled_accumulator_stages", 2),
            ("cute_scaled_persistent", "shared"),
            ("cute_scaled_tile_k", 256),
            ("cute_scaled_stages", 3),
        ),
        (("m", 256), ("k", 512), ("columns", 256)),
    )
    assert twice["accumulator_stages"] == 2 and twice["gated_columns"] == 8
    pair = _plan(
        "plain", (("cute_scaled_cluster_m", 2), ("cute_scaled_stages", 8)), wide
    )
    assert (pair["cluster_m"], pair["bk"], pair["stages"]) == (2, 128, 8)
    bound, _ = _bound("plain", wide)
    with cpu_target():
        for overrides, error, reason in (
            # 67,584 bytes a stage at 128 x 256 tiles: three stages fit.
            (
                {"cute_scaled_tile_k": 256, "cute_scaled_stages": 4},
                exc.BackendUnsupported,
                "exceed shared memory .at most 3 fit.",
            ),
            # 25,600 bytes a stage for each CTA of a pair: eight fit, and a
            # ring past five stages is checked with the config.
            (
                {"cute_scaled_cluster_m": 2, "cute_scaled_stages": 9},
                exc.InvalidConfig,
                "fit shared memory",
            ),
        ):
            with pytest.raises(error, match=reason):
                bound.to_code(batched_mxfp8_config(**overrides))


def test_a_reservation_holds_for_the_whole_batched_launch() -> None:
    """Where SMs are reserved (``persistent_reserved_sms``) the launch of a
    batch stays inside the SMs that are left: a wave per batch divides them
    as "shared" does, the balanced row has a worker for every batch or is
    declined, and every start is a launch inside them. Where no start has a
    share for every batch, the plain start walks one pool, and is the
    binding's default without a search."""
    kernel = helion.kernel(
        batched_mxfp8.fn,
        backend="cute",
        static_shapes=True,
        autotune_effort="none",
        fast_math=False,
        cute_exact_division=True,
        persistent_reserved_sms=146,
        index_dtype=torch.int32,
    )
    key = "cute_scaled_persistent"
    # Three batches of two tiles each.
    operands = batched_mxfp8_operands("cpu", "plain")

    def launched(bound, config: helion.Config) -> int:
        (plan,) = wrapper_plans(bound.to_code(config))
        consumer = inspect.unwrap(make_block_scaled_entry(plan)).__globals__[
            "_consumer"
        ]
        return consumer.clusters * consumer.cluster_m * consumer.grid_batches

    def starts(bound) -> list[dict]:
        return [
            seed.config
            for seed in CuteBlockScaledMmaHeuristic.get_seed_configs(
                bound.env, bound.host_function.device_ir
            )
        ]

    # The budget a reservation leaves is the SM count the binding sees. Two
    # SMs have no worker for every batch: the pool alone fits them, the one
    # start is the plain tile on the pool, and the binding compiles it
    # without a search.
    with cpu_target(), patch_target_facts(capability=(10, 0), num_sm=2, is_hip=False):
        bound = kernel._bind_isolated(operands)
        assert bound.config_spec.num_sm == 2
        for schedule, reason in (
            (True, "and so does True where SMs are reserved"),
            ("shared", "splits the SM budget between the batches"),
            ("balanced", "no more batches than the SMs that are left"),
        ):
            with pytest.raises(exc.BackendUnsupported, match=reason):
                bound.to_code(batched_mxfp8_config(**{key: schedule}))
        # (Its second copy asks L2 to keep the weights, as for any batch of
        # more than one row tile.)
        start, retained = starts(bound)
        assert _schedule(start) == (1, 128, 128, 4, "pooled")
        assert retained == start | {"cute_scaled_retain_rhs": True}
        default = bound.config_spec.default_config()
        assert default.config == start
        assert launched(bound, default) == 2
    # Four SMs give every batch one worker.
    with cpu_target(), patch_target_facts(capability=(10, 0), num_sm=4, is_hip=False):
        bound = kernel._bind_isolated(operands)
        menu = starts(bound)
        assert {seed[key] for seed in menu} >= {True, "shared", "balanced"}
        # Every start is a launch inside the four: a wave or a share has a
        # cluster for each of the three batches, and the balanced row a
        # worker for each.
        assert all(
            3 * seed["cute_scaled_cluster_m"] <= 4
            for seed in menu
            if seed[key] in (True, "shared")
        )
        assert all(seed[key] in (True, "shared", "balanced") for seed in menu)
        for schedule, workers in ((True, 3), ("balanced", 4), ("pooled", 4)):
            config = batched_mxfp8_config(**{key: schedule})
            assert launched(bound, config) == workers


def test_no_start_is_on_the_pool_for_a_form_the_pool_does_not_read() -> None:
    """A K prefix and rows behind a device offset are read once a CTA, for
    the batch of its grid row: the planner declines the pool for them and
    their search has no pool, so no start names it, however crowded the
    batch, and the first start is the binding's default without a search.
    Where SMs are reserved and no start has a share of them for every batch,
    such a form keeps no start: the pool is kept for the forms it reads."""
    key = "cute_scaled_persistent"
    shape = {"e": 3, "m": 512, "k": 256, "columns": 512}
    placed = batched_mxfp8_operands("cpu", "placed", slots=1538, **shape)
    window = batched_mxfp8_operands("cpu", "glu8_mx", **shape)
    # The K bounds follow the codes of a window program in the signature.
    bounds = torch.empty(4, dtype=torch.int64)
    prefixed = ((*placed, None, bounds), (*window, bounds))

    def starts(bound) -> list[dict]:
        return [
            seed.config
            for seed in CuteBlockScaledMmaHeuristic.get_seed_configs(
                bound.env, bound.host_function.device_ir
            )
        ]

    # Twelve row tiles a batch for two workers: a crowded placement and a
    # crowded window program start on the pool, and with a K prefix on a
    # share or a wave.
    with cpu_target(), patch_target_facts(capability=(10, 0), num_sm=2, is_hip=False):
        for whole, prefix in zip((placed, window), prefixed, strict=True):
            assert starts(_NARROW_INDICES._bind_isolated(whole))[0][key] == "pooled"
            bound = _NARROW_INDICES._bind_isolated(prefix)
            assert bound.config_spec.tcgen05.batched_mxfp8_k_block == 128
            menu = starts(bound)
            assert menu
            assert all(seed[key] in (True, "shared", "balanced") for seed in menu)
            default = bound.config_spec.default_config()
            assert default.config == menu[0]
            (plan,) = wrapper_plans(bound.to_code(default))
            assert plan["k_prefix_block"] == 128
    reserved = helion.kernel(
        batched_mxfp8.fn,
        backend="cute",
        static_shapes=True,
        autotune_effort="none",
        fast_math=False,
        cute_exact_division=True,
        persistent_reserved_sms=146,
        index_dtype=torch.int32,
    )
    with cpu_target(), patch_target_facts(capability=(10, 0), num_sm=2, is_hip=False):
        for operands in (
            *prefixed,
            batched_mxfp8_operands("cpu", "k_prefix", **shape),
            batched_mxfp8_operands("cpu", "flat", **shape),
        ):
            assert starts(reserved._bind_isolated(operands)) == []


def test_balanced_workers_follow_the_work_of_each_batch() -> None:
    """``cute_scaled_persistent="balanced"`` plans one row of the device's
    workers for every form of the batched consumer; the device divides them
    by the batches' bounds, and every tile of every batch has one worker."""
    balanced = (("cute_scaled_persistent", "balanced"),)
    shared = (("cute_scaled_persistent", "shared"),)
    for form, shape in (
        ("plain", ()),
        ("placed", ()),
        ("leading", ()),
        ("k_prefix", K_SHAPE),
        ("k_prefix_leading", K_SHAPE),
    ):
        plan, split = _plan(form, balanced, shape), _plan(form, shared, shape)
        own = _plan(form, (), shape)
        assert "balanced_workers" not in split and "balanced_workers" not in own
        # The workers of one grid of the default schedule, in one row.
        assert plan == split | {"balanced_workers": True, "num_sm": own["num_sm"]}
        assert plan["persistent"] is True and plan["cluster_m"] == 1
        bound, args = _bound(form, shape)
        roles = _roles(plan, args)
        _emit(plan, _schema(plan, roles))
        for wrong in ({"cluster_m": 2}, {"persistent": False}, {"format": "nvfp4"}):
            with pytest.raises(exc.BackendUnsupported):
                _emit(plan | wrong, _schema(plan, roles))
    twice = _plan(
        "k_prefix", (*balanced, ("cute_scaled_accumulator_stages", 2)), K_SHAPE
    )
    assert twice["accumulator_stages"] == 2 and twice["balanced_workers"] is True
    # Two CTAs per tile each count half a tile: declined, never dropped.
    bound, _ = _bound("plain", (("m", 512), ("k", 512), ("columns", 256)))
    with cpu_target(), pytest.raises(exc.InvalidConfig, match="balanced workers"):
        bound.to_code(
            batched_mxfp8_config(
                cute_scaled_persistent="balanced",
                cute_scaled_cluster_m=2,
                cute_scaled_tile_k=256,
                cute_scaled_stages=3,
            )
        )

    # The device's division: a batch with tiles has a worker, the others
    # follow the work, and the tiles of a batch are covered once.
    assert balanced_worker_grid(148, 4, 1000) == 148
    assert balanced_worker_grid(148, 4, 12) == 48
    assert balanced_worker_grid(2, 4, 1000) == 4
    assert balanced_worker_shares([96] * 4, [96 * 25] * 4, 148) == [37] * 4
    assert balanced_worker_shares([192, 192, 0, 0], [192, 192, 0, 0], 148) == [
        74,
        74,
        0,
        0,
    ]
    # Batches without K tiles still store their zeros, at four K tiles a
    # tile: eight K tiles beside none are three shares to one.
    work = [balanced_batch_work(672, k_tiles) for k_tiles in (8, 8, 0, 0)]
    assert work == [8064, 8064, 2688, 2688]
    assert balanced_worker_shares([672] * 4, work, 148) == [55, 55, 19, 19]
    assert balanced_worker_shares([0] * 4, [0] * 4, 148) == [0] * 4
    for tiles, work, workers in (
        ([5, 0, 1, 300], [5, 0, 1, 300], 16),
        ([1, 1, 1, 1], [9, 1, 1, 1], 4),
        ([7, 3], [7 * 40, 3], 3),
    ):
        shares = balanced_worker_shares(tiles, work, workers)
        assert sum(shares) <= workers
        for count, share in zip(tiles, shares, strict=True):
            assert (share > 0) == (count > 0)
            ran = sorted(
                tile for worker in range(share) for tile in range(worker, count, share)
            )
            assert ran == list(range(count))


def test_the_batch_template_serves_the_direct_consumer() -> None:
    """What the batched consumer offers a schedule and an epilogue it offers
    this format too: 192-column tiles of a dense result, idle workers that
    return early, epilogue teams, per-tile multiplier loads and a second
    accumulator under a row placement."""
    columns = (("m", 256), ("k", 256), ("columns", 384))
    dense = _plan(
        "plain",
        (
            ("cute_scaled_tile_n", 192),
            ("cute_scaled_idle_exit", True),
            ("cute_scaled_epilogue_teams", 3),
        ),
        columns,
    )
    assert (dense["bn"], dense["idle_exit"], dense["epilogue_teams"]) == (192, True, 3)
    assert dense["fused"]["rhs"] == ("direct", 256) and dense["format"] == "mxfp8"
    gate = _plan(
        "glu8",
        (
            ("cute_scaled_tile_n", 192),
            ("cute_scaled_epilogue_n", 32),
            ("cute_scaled_epilogue_teams", 3),
        ),
        columns,
    )
    assert (gate["bn"], gate["gated_columns"], gate["epilogue_teams"]) == (192, 8, 3)
    scaled = _plan("scaled", (("cute_scaled_reuse_row_scale", "tile"),))
    assert scaled["row_scale_per_tile"] is True
    placed = _plan(
        "placed",
        (
            ("cute_scaled_accumulator_stages", 2),
            ("cute_scaled_warp_route", True),
            ("cute_scaled_idle_exit", True),
            ("cute_scaled_epilogue_teams", 2),
        ),
    )
    assert placed["accumulator_stages"] == 2 and placed["epilogue_teams"] == 2
    assert placed["idle_exit"] is True and placed["warp_route"] is True
    # The wide tile is a dense result's, on columns that are whole such tiles.
    for form, shape in (("placed", columns[2:]), ("plain", (("columns", 256),))):
        bound, _ = _bound(form, shape)
        with cpu_target(), pytest.raises(exc.InvalidConfig, match="cute_scaled_tile_n"):
            bound.to_code(batched_mxfp8_config(cute_scaled_tile_n=192))
    # No scale team shares the registers of this consumer's epilogue teams:
    # four teams of 64-column chunks fit a 256-column tile.
    teams = _plan(
        "plain",
        (
            ("cute_scaled_tile_n", 256),
            ("cute_scaled_epilogue_teams", 4),
        ),
        (("m", 256), ("k", 256), ("columns", 256)),
    )
    assert teams["epilogue_teams"] == 4


def test_a_row_placement_takes_two_ctas_a_tile() -> None:
    """Rows in whole pairs of 128 give a placement two CTAs a tile, as they
    do the NVFP4 batch: each CTA places its own 128 rows, a warp shares one
    route lookup, and two accumulators of 256 columns overlap. Rows that are
    not whole pairs keep the shared route to one CTA a tile."""
    paired = (
        ("cute_scaled_cluster_m", 2),
        ("cute_scaled_tile_n", 256),
        ("cute_scaled_stages", 3),
        ("cute_scaled_accumulator_stages", 2),
        ("cute_scaled_warp_route", True),
        ("cute_scaled_persistent", "pooled"),
    )
    shape = (("m", 256), ("k", 256), ("columns", 256))
    bound, _ = _bound("placed", shape)
    assert bound.config_spec.cute_scaled_owned_row_extents == (256, 256, 256)
    plan = _plan("placed", paired, shape)
    assert (plan["cluster_m"], plan["bn"], plan["stages"]) == (2, 256, 3)
    assert plan["accumulator_stages"] == 2 and plan["pooled"] is True
    assert plan["warp_route"] is True and plan["row_placement_slots"] == 139
    early = _plan(
        "placed",
        (
            *paired,
            ("cute_scaled_mixed_rows", True),
            ("cute_scaled_reuse_row_scale", "tile"),
        ),
        shape,
    )
    assert early == plan | {"mixed_rows": True, "row_scale_per_tile": True}
    # One accumulator and a grid of workers per batch take the pair as well.
    grid = _plan("placed", (*paired[:3], paired[4]), shape)
    assert (grid["cluster_m"], grid["warp_route"]) == (2, True)
    assert "accumulator_stages" not in grid and "pooled" not in grid
    odd = (("m", 300), ("k", 256), ("columns", 256))
    bound, _ = _bound("placed", odd)
    assert bound.config_spec.cute_scaled_owned_row_extents == (300, 256, 256)
    with (
        cpu_target(),
        pytest.raises(
            exc.InvalidConfig, match="warp route sharing requires a batched MXFP8"
        ),
    ):
        bound.to_code(batched_mxfp8_config(**dict(paired)))


def test_row_scale_reuse_requires_the_native_mxfp8_batch() -> None:
    bound, _ = _bound("scaled")
    config = batched_mxfp8_config(
        cute_scaled_mma=False, cute_scaled_reuse_row_scale="tile"
    )
    with (
        cpu_target(),
        pytest.raises(
            exc.InvalidConfig, match="row-scale reuse requires a batched MXFP8"
        ),
    ):
        bound.config_spec.normalize(dict(config))


def test_a_placement_whose_batch_count_is_a_device_value_binds() -> None:
    """A grid bound that is a device value leaves its block without a size:
    the placement has no extents to pair tiles on, and the kernel binds and
    has the consumer decline by name."""
    args = batched_mxfp8_operands("cpu", "placed", m=256)
    args += (None,) * (15 - len(args)) + (torch.tensor(3),)
    with cpu_target():
        bound = cpu_bind(_NARROW_INDICES, args)
        assert bound.config_spec.cute_scaled_owned_row_extents is None
        with pytest.raises(
            exc.BackendUnsupported, match="block-scaled contraction proof declined"
        ):
            bound.to_code(batched_mxfp8_config())


ROWS = (("cute_scaled_rows_first", True),)


@pytest.mark.parametrize(
    ("form", "overrides", "shape"),
    [
        ("placed", (), ()),
        ("leading_placed", PAIR, K_SHAPE),
        ("plain", (("cute_scaled_persistent", "balanced"),), ()),
        ("k_prefix", OVERLAP, K_SHAPE),
        ("flat", (), ()),
    ],
)
def test_rows_first_counts_the_live_row_tiles_of_a_column_tile_first(
    form: str,
    overrides: tuple[tuple[str, object], ...],
    shape: tuple[tuple[str, int], ...],
) -> None:
    """``cute_scaled_rows_first`` changes the order in which the workers of a
    batch take its tiles and nothing else: every form's plan with the flag
    beside it, proved again by the wrapper. The pool finds a tile's batch
    from an index that counts a row tile's columns first and declines it,
    and only a placement, whose rows go where their routes say, offers it to
    a search."""
    base = _plan(form, overrides, shape)
    rows = _plan(form, (*overrides, *ROWS), shape)
    assert "rows_first" not in base and rows == base | {"rows_first": True}
    assert _plan(form, (*overrides, ("cute_scaled_rows_first", False)), shape) == base
    bound, args = _bound(form, shape)
    schema = _schema(rows, _roles(rows, args))
    _emit(rows, schema)
    for altered in (rows | {"rows_first": 1}, rows | {"pooled": True}):
        with pytest.raises(exc.BackendUnsupported):
            _emit(altered, schema)
    if form == "placed":
        pooled = (*ROWS, ("cute_scaled_persistent", "pooled"))
        with cpu_target(), pytest.raises(exc.InvalidConfig, match="row tiles first"):
            bound.to_code(batched_mxfp8_config(**dict(pooled)))
        placed = block_scaled_choices(batched=True, placement=True, batched_mxfp8=True)
        assert placed["cute_scaled_rows_first"] == (False, True)
        dense = block_scaled_choices(batched=True, single_output=True)
        mx = block_scaled_choices(batched=True, single_output=True, batched_mxfp8=True)
        assert "cute_scaled_rows_first" not in dense | mx
        assert "cute_scaled_rows_first" not in block_scaled_choices(
            batched=True, placement=True
        )
        # A search proposal for the pool loses the flag; the other schedules
        # keep it.
        for schedule, kept in (("pooled", False), (True, True), ("shared", True)):
            config: dict[str, object] = {
                "cute_scaled_mma": True,
                "cute_scaled_persistent": schedule,
                "cute_scaled_rows_first": True,
            }
            normalize_block_scaled_config(
                config,
                available=True,
                capability=(10, 3),
                fix_invalid=True,
                batched=True,
                placement=True,
                batched_mxfp8=True,
            )
            assert config["cute_scaled_persistent"] == schedule
            assert ("cute_scaled_rows_first" in config) == kept


@pytest.mark.parametrize(
    ("form", "error"),
    [
        # Another batch's scales or weights: the operation is not the batch's.
        ("other_scale", exc.InvalidConfig),
        ("other_weight", exc.InvalidConfig),
        # The scale tile gathered along [group, row]: the same address
        # formula, counted along the other axes of the tile.
        ("transposed_scale", exc.InvalidConfig),
        # A bound, scale layout or store the consumer cannot prove.
        ("other_edge", exc.BackendUnsupported),
        ("natural_scale", exc.BackendUnsupported),
        ("unbounded", exc.BackendUnsupported),
    ],
)
def test_a_broken_batch_proof_declines(form: str, error: type[Exception]) -> None:
    args = batched_mxfp8_operands("cpu", "plain")
    with cpu_target():
        bound = cpu_bind(_NARROW_INDICES, (*args[:6], form))
        spec = bound.config_spec
        exposed = error is exc.BackendUnsupported
        assert spec.cute_scaled_mma_available is exposed
        assert spec.tcgen05.batched_mxfp8_available is exposed
        with pytest.raises(error):
            bound.to_code(batched_mxfp8_config())


# What a config that names the native contraction gets from a kernel that
# is no candidate of it.
_NOT_OFFERED = "native block scaling requires a proved packed contraction"
# The generic lowering's refusal of this program on origin/main, with a
# statement beside the product as without one: no axis for the K groups of
# its scale gather.
_NO_GROUP_AXIS = r"hl\.arange\(\) requires an active tile/reduction axis"


@pytest.mark.parametrize(
    "form", ["beside_store", "beside_atomic", "beside_nested", "beside_print"]
)
def test_a_batch_is_offered_only_where_nothing_else_has_an_effect(form: str) -> None:
    """The batched whole-K contraction is offered, as the default and as
    seeds, to a kernel that holds no statement with an effect beside the
    product. With a store, an atomic, a conditional store or a device print
    of the kernel's own beside it, the kernel is bound as without this form:
    no candidate, no seed, the generic default, which the generic lowering
    refuses for this program as it did, and a config that names the native
    contraction is invalid."""
    plain = batched_mxfp8_operands("cpu", "plain")
    marks = torch.empty(plain[4].size(2), dtype=torch.int32)
    with cpu_target():
        offered = cpu_bind(_NARROW_INDICES, plain).config_spec
        assert offered.tcgen05.batched_scaled_offered
        assert offered.default_config().config["cute_scaled_mma"] is True
        bound = cpu_bind(
            _NARROW_INDICES, (*plain[:6], form, None, None, None, None, marks)
        )
        spec = bound.config_spec
        assert not spec.cute_scaled_mma_available
        assert not spec.tcgen05.batched_scaled_offered
        assert not spec.tcgen05.batched_mxfp8_available
        assert not list(spec.compiler_seed_configs)
        default = spec.default_config()
        assert default.config.get("cute_scaled_mma", False) is False
        with pytest.raises(exc.BackendUnsupported, match=_NO_GROUP_AXIS):
            bound.to_code(default)
        with pytest.raises(exc.InvalidConfig, match=_NOT_OFFERED):
            bound.to_code(batched_mxfp8_config())


@pytest.mark.parametrize("matcher", ["row_placement", "window_program", "operands"])
def test_a_row_named_by_its_index_binds_as_the_tile(matcher: str) -> None:
    """A load or a store may name a tile's rows or columns by the tile or by
    the tile's ``.index``. Lowering reads both as the tile, and so do the
    matchers that decide the offer before it
    (``block_scaled_provenance.subscript_tile``): the route load and the two
    stores of a row placement and the payload store of a window program.
    The proof of the operands needs no such reading: it runs again on the
    lowered graph (``match_scaled_dot``, which no seal carries there), and
    its recipes give a tile and its ``.index`` the same coordinate. Every
    spelling is offered the form and binds alike: the same candidate
    status, window, default, starts and generated code."""
    forms = {
        "row_placement": ("placed", "placed_indexed", "placed_indexed_column"),
        "window_program": ("glu8_mx", "glu8_mx_indexed"),
        "operands": ("plain", "indexed_lhs_row", "indexed_rhs_row"),
    }[matcher]
    calls = [batched_mxfp8_operands("cpu", form) for form in forms]
    if matcher == "window_program":
        config = batched_mxfp8_config(**dict(_WHOLE_WINDOWS))
    else:
        config = batched_mxfp8_config()
    facts = []
    with cpu_target():
        for call in calls:
            bound = cpu_bind(_NARROW_INDICES, call)
            spec = bound.config_spec
            facts.append(
                (
                    spec.cute_scaled_mma_available,
                    spec.tcgen05.batched_scaled_offered,
                    spec.tcgen05.gate_window,
                    spec.default_config(),
                    list(spec.compiler_seed_configs),
                    # The host code names the form once, in the statement
                    # that asks whether it is a "leading" one.
                    bound.to_code(config).replace(repr(call[6]), "form"),
                )
            )
    assert all(fact == facts[0] for fact in facts[1:])
    available, offered, window, default, seeds, code = facts[0]
    assert available and offered and seeds
    assert default.config["cute_scaled_mma"] is True
    assert window == (32 if matcher == "window_program" else 0)
    (plan,) = wrapper_plans(code)
    assert plan["kind"] == "block_scaled_mma"
    assert ("row_placement_slots" in plan) == (matcher == "row_placement")


def test_padded_storage_is_a_candidate_the_plan_declines_by_name() -> None:
    """The offer reads no operand's storage, nor the destination's of a
    product stored whole. With the left operand, the weights or the
    destination a view of a padded buffer the kernel is still a candidate
    with the native default, and the plan declines it by the layout's name."""
    for padded in (0, 1, 4):
        args = list(batched_mxfp8_operands("cpu", "plain"))
        tensor = args[padded]
        wide = torch.empty(*tensor.shape[:2], tensor.size(2) + 32, dtype=tensor.dtype)
        args[padded] = wide[:, :, : tensor.size(2)]
        with cpu_target():
            bound = cpu_bind(_NARROW_INDICES, tuple(args))
            spec = bound.config_spec
            assert spec.cute_scaled_mma_available
            assert spec.tcgen05.batched_scaled_offered
            default = spec.default_config()
            assert default.config["cute_scaled_mma"] is True
            with pytest.raises(
                exc.BackendUnsupported, match="needs contiguous storage per batch"
            ):
                bound.to_code(default)


@pytest.mark.parametrize("padded", [4, 11, 9, 10])
def test_a_placement_into_padded_storage_is_no_candidate(padded: int) -> None:
    """Of the result's storage the offer reads what the proof of a row
    placement reads: its two destinations and its two tables have to be
    contiguous (``match_row_placement``). A placement into a view of a
    padded buffer (arguments 4 and 11), or through a table that is one
    (arguments 9 and 10), is not offered the form: it is bound as before
    the form, no candidate and without starts."""
    args = list(batched_mxfp8_operands("cpu", "placed"))
    tensor = args[padded]
    wide = torch.empty(tensor.size(0), tensor.size(1) + 8, dtype=tensor.dtype)
    args[padded] = wide[:, : tensor.size(1)]
    with cpu_target():
        bound = cpu_bind(_NARROW_INDICES, tuple(args))
        spec = bound.config_spec
        assert not spec.cute_scaled_mma_available
        assert not spec.tcgen05.batched_scaled_offered
        assert not spec.tcgen05.batched_mxfp8_available
        assert not list(spec.compiler_seed_configs)
        default = spec.default_config()
        assert default.config.get("cute_scaled_mma", False) is False
        with pytest.raises(exc.BackendUnsupported, match=_NO_GROUP_AXIS):
            bound.to_code(default)
        with pytest.raises(exc.InvalidConfig, match=_NOT_OFFERED):
            bound.to_code(batched_mxfp8_config())


@pytest.mark.parametrize(
    "form", ["plain", "placed", "k_prefix", "flat", "glu8", "glu8_mx"]
)
def test_row_indices_of_64_bits_keep_the_form_and_decline_a_gate(form: str) -> None:
    """Under 64-bit row indices (``index_dtype=torch.int64``, which Helion
    also picks when input sizes or strides require it) the whole
    product, the row placement, a K prefix and a flat destination keep the
    native default and the compiler seeds they have under 32-bit ones, and
    the default renders their plan; the K prefix is then compared in 64
    bits. A gate does not: its columns are matched as the 32-bit
    ``hl.arange`` that the kernel writes under 32-bit indices, and the
    64-bit one is another statement. A gated epilogue is then a store the
    consumer cannot take: a candidate with the default and the seeds of 32
    bits, whose default the plan declines. The two stores of a window
    program are then no program the offer knows: the kernel is bound as
    before the form, no candidate and without seeds. Both binds name their
    index type, so the comparison is the same under HELION_INDEX_DTYPE."""
    operands = batched_mxfp8_operands("cpu", form)
    with cpu_target():
        control = cpu_bind(_NARROW_INDICES, operands)
        bound = cpu_bind(_WIDE_INDICES, operands)
        assert control.env.index_dtype == torch.int32
        assert bound.env.index_dtype == torch.int64
        narrow = control.config_spec
        spec = bound.config_spec
        default = spec.default_config()
        seeds = list(spec.compiler_seed_configs)
        assert narrow.cute_scaled_mma_available
        assert narrow.tcgen05.batched_mxfp8_available
        if form == "glu8_mx":
            assert len(list(narrow.compiler_seed_configs)) == 5
            assert not spec.cute_scaled_mma_available
            assert not spec.tcgen05.batched_scaled_offered
            assert not spec.tcgen05.batched_mxfp8_available
            assert not seeds
            assert default.config.get("cute_scaled_mma", False) is False
            with pytest.raises(exc.BackendUnsupported, match=_NO_GROUP_AXIS):
                bound.to_code(default)
            with pytest.raises(exc.InvalidConfig, match=_NOT_OFFERED):
                bound.to_code(batched_mxfp8_config())
            return
        assert spec.cute_scaled_mma_available
        assert spec.tcgen05.batched_scaled_offered
        assert default.config["cute_scaled_mma"] is True
        assert default == narrow.default_config()
        assert seeds == list(narrow.compiler_seed_configs)
        assert len(seeds) == {"placed": 6, "k_prefix": 3, "glu8": 3}.get(form, 4)
        if form == "glu8":
            with pytest.raises(exc.BackendUnsupported, match="proof declined"):
                bound.to_code(default)
            return
        (plan,) = wrapper_plans(bound.to_code(default))
        assert plan["kind"] == "block_scaled_mma"
        assert ("row_placement_slots" in plan) == (form == "placed")
        if form == "k_prefix":
            assert plan["k_prefix_block"] == 128
            assert plan["k_prefix_comparison_int32"] is False


# The table of test_what_is_admitted_against_what_disqualifies_it. A row is a
# form of the shared kernel: the form's name there, the stores of it that
# name the batch, and the number of its starts.
_ROWS: dict[str, tuple[str, tuple[str, ...], int]] = {
    "product": ("plain", ("product",), 4),
    "multipliers": ("scaled", ("product",), 4),
    "placement": ("placed", (), 6),
    "gate": ("glu8", ("gate",), 3),
    "window": ("glu8_mx", ("payload", "codes"), 5),
    "k_prefix": ("k_prefix", ("product",), 3),
    "flat": ("flat", (), 4),
    "leading": ("leading", ("product",), 4),
}
_LAST_STATEMENT = '                    hl.device_print("column ", other[n])\n'
_STORES = {
    "product": "hl.store(out, [e, m, n], value, extra_mask=live)",
    "gate": "hl.store(out, [e, m, col], gate, extra_mask=live)",
    "payload": '[e, m.index if form == "glu8_mx_indexed" else m, col],',
    "codes": "[e, address],",
}
_ANOTHER_BATCH = {
    "reversed": "a.size(0) - 1 - e",
    "id": "batch.id",
    "end": "batch.end - 1",
}
# The limits the plan names, each as its whole text and the one reason of
# its refusal.
_OUTER_TRACE = whole_refusal(
    "the binding does not prove the exact sizes and strides of its inputs: "
    "it does not key them, or an input was bound inside an outer trace"
)
_BATCH_INDEX = whole_refusal(
    "the batch index of the store is not the begin of the batch tile: the "
    "consumer stores the product of a batch at that batch"
)
_EPILOGUE = whole_refusal(
    "the stored value (under a gate the plan matched, the value that gate "
    "reads) is not the contraction's result under an epilogue the consumer "
    "runs: the result r, r * f or f * r for one float f (a finite literal or "
    "a host value), or (r * row[e, m].unsqueeze(1)) * scalar[e] as written "
    "for FP32 tensors row and scalar and the product's batch index e and row "
    "index m; then any conversions to FP16, BF16 or FP32, and in front of a "
    "gate exactly one, to BF16"
)
_GATE_ROUNDING = whole_refusal(
    "a gate reads the contraction's result under its epilogue rounded exactly "
    "once, to BF16: no second conversion in front of the gate"
)
_KERNEL_TENSORS = whole_refusal(
    "a tensor the plan reads or writes could not be traced to an argument of "
    "the kernel (the tensor passed in, not a view the kernel takes of it), or "
    "proved to be fresh storage from a factory the kernel calls (torch.empty, "
    "zeros, ones or full, their _like forms, torch.empty_strided, "
    "torch.constant_pad_nd, or Tensor.new_empty, new_zeros, new_ones or "
    "new_full; a host statement, call or write that is not known to leave "
    "tensor storage alone voids that proof for every tensor)"
)
_ROW_BOUND = whole_refusal(
    "the store mask is not a row bound the consumer reads (tile rows below an "
    "int32 or int64 limit, or below the difference of two, loaded from a "
    "one-dimensional tensor)"
)
_LAYOUT = whole_refusal(
    "a batched whole-K contraction needs contiguous storage per batch: "
    "operand planes of rows by K bytes, scale planes of 128-row by four-group "
    "atoms (padded to whole atoms), a dense output and, where it scales, a "
    "(batches, M) row multiplier and a (batches,) batch multiplier"
)
_GATE_ARITHMETIC = whole_refusal(
    "a gated epilogue requires fast_math=False. Computed sigmoid gates and "
    "window programs also require cute_exact_division=True. A dense gate "
    "store requires BF16 for a rounded gate or FP32 for its unrounded product"
)
_ROW_BASE = whole_refusal(
    "the one index of a flat destination is not rows behind a device offset "
    "the consumer reads (base[c] // unit + bounds[e] * N + row * N + column in "
    "64 bits, bounds the row bound's tensor, no output multiplier)"
)


def _beside(statement: str) -> list[tuple[str, str, int]]:
    """``statement`` as the last one of the grid's body, behind every form's
    stores."""
    return [(_LAST_STATEMENT, f"{_LAST_STATEMENT}        {statement}\n", 1)]


# A column that is a fact of the source: the shared kernel with statements
# replaced, each as (old text, new text, occurrences), and the text of the
# plan's refusal, or None where the kernel is then no candidate.
_FACTS: dict[str, tuple[list[tuple[str, str, int]], str | None]] = {
    # A statement of the kernel's own behind the product's stores.
    "print_beside": (_beside('hl.device_print("batch ", edges[e])'), None),
    "atomic_beside": (_beside("hl.atomic_add(edges, [e], 0)"), None),
    "store_beside": (_beside("edges[e] = 0"), None),
    # One row more than the row bound.
    "bound_inclusive": (
        [("live = (m.index < span)[:, None]", "live = (m.index <= span)[:, None]", 1)],
        _ROW_BOUND,
    ),
    # The row multiplier of the next batch.
    "other_row": ([("row[e, m]", "row[other_e, m]", 1)], _EPILOGUE),
    # The product rounded a second time in front of a gate: a product that
    # no gate reads keeps both conversions and plans.
    "rounded_twice": (
        [
            (
                "value = acc.to(torch.bfloat16)",
                "value = acc.to(torch.float16).to(torch.bfloat16)",
                1,
            )
        ],
        _GATE_ROUNDING,
    ),
    # The destination as a view that the kernel makes.
    "view": (
        [
            (
                "    groups = a.size(2) // 32\n",
                "    groups = a.size(2) // 32\n    out = out[:]\n",
                1,
            )
        ],
        _KERNEL_TENSORS,
    ),
    # A store at another batch than the operands'; at the batch tile's id and
    # at its end less one, which the proof does not take for the tile's
    # begin. One of the two stores of a window program elsewhere is no
    # window program.
    **{
        f"{store}_{name}": (
            [(text, text.replace("[e,", f"[{batch},"), 1)],
            None if store in ("payload", "codes") else _BATCH_INDEX,
        )
        for store, text in _STORES.items()
        for name, batch in _ANOTHER_BATCH.items()
    },
}
# A column that is the storage of one argument (``_in_wider_storage``): the
# text of the limit the plan names where it is not the layout's. The
# offer reads no operand's storage; of a placement's result it reads what
# test_a_placement_into_padded_storage_is_no_candidate holds.
_STORAGE_WORDS = {
    5: _ROW_BOUND,
    12: whole_refusal(
        "a gate quantized again in windows stores one code per row and window "
        "in 128-row by four-window atoms: a contiguous (batches, atoms) plane "
        "padded to whole atoms"
    ),
    13: whole_refusal(
        "operands masked along the contraction axis need one mask of whole K "
        "blocks in front of a batch bound: arange(K) // block * block < "
        "bounds[batch + 1] - bounds[batch]"
    ),
    14: _ROW_BASE,
}
_PLACEMENT_RESULT = (4, 9, 10, 11)


def _in_wider_storage(args: list[object], index: int) -> None:
    """Argument ``index`` of the shared kernel as a view of a wider buffer:
    a tensor of two or more dimensions with 32 more elements behind its last
    dimension, a one-dimensional one as every second element."""
    tensor = args[index]
    assert isinstance(tensor, torch.Tensor) and tensor.is_contiguous()
    if tensor.ndim == 1:
        args[index] = torch.empty(2 * tensor.size(0), dtype=tensor.dtype)[::2]
    else:
        wide = torch.empty(*tensor.shape[:-1], tensor.size(-1) + 32, dtype=tensor.dtype)
        args[index] = wide[..., : tensor.size(-1)]


# Slow: 124 binds of the reference program, one a cell. The rows are the
# forms this commit admits, which is what the table is of.
@pytest.mark.slow
@pytest.mark.parametrize("row", list(_ROWS))
def test_what_is_admitted_against_what_disqualifies_it(
    row: str, tmp_path: Path
) -> None:
    """The table of what this commit admits against what disqualifies it.
    The rows are its forms: the whole product, with the two multipliers, as
    a row placement, with a gated epilogue, as a window program, on a K
    prefix, into a flat destination, and with the right operand read along
    its leading axis. The columns are facts that the batched consumer does
    not reproduce: one changed statement of the shared kernel (``_FACTS``),
    one argument in wider storage, or a binding inside an outer trace. A
    cell has one of three answers, and in none does the default, a start or
    the tests' config, which names the native contraction, render the
    consumer. What is admitted has tests of its own, named below.

    No candidate, bound as without this form (no start, the generic default,
    which the generic lowering refuses for this program as it did, and the
    tests' config invalid): a statement of the kernel's own behind the
    product's stores (a print, an atomic, a store), and one of a window
    program's two stores at another batch.

    A candidate without the form's default or starts: a binding inside an
    outer trace, as an Inductor graph makes it, where nothing proves the
    exact sizes. The default is the generic config, refused as it was, and
    the plan declines the tests' config for that reason.

    A candidate by the exposure that the plan declines: the product stored
    at another batch, at the batch tile's id or at its end less one; a row
    bound that keeps one row more; the row multiplier of another batch; a
    gate or a window program over the product rounded twice; a
    destination that is a view the kernel makes; and each argument in
    storage that is not the contiguous planes the consumer reads (the
    operands, their scales, the destination and the multipliers by the
    layout's name; the row bound, a window program's codes, the K bounds and
    a flat destination's offsets by their own). The offer reads the program
    for the operation, for an effect beside the product and, of a placement,
    its result; it reads no operand's storage and not what a store or a mask
    computes. Those are judged by the plan's proof, which names what it
    lacks. Such a binding has the native default and the form's starts, and
    the plan declines the default, every start and the tests' config with
    the text beside the fact, whole and as the refusal's one reason: the
    kernel does not compile under its default, as it did not before this
    form (the generic lowering refuses each of these programs), and a
    search finds every start refused at ``to_code``.

    Other tests hold the other columns:
    - a statement beside the product in the kernel's own forms, one under a
      condition among them:
      test_a_batch_is_offered_only_where_nothing_else_has_an_effect;
    - operands, scales and weights of another batch, in another orientation
      or scale layout, an unbounded store: test_a_broken_batch_proof_declines,
      test_right_operand_read_along_its_leading_axis;
    - a K mask, a K block or a K extent the consumer cannot reproduce:
      test_a_mask_the_consumer_cannot_reproduce_declines,
      test_a_block_longer_than_the_contraction_axis_is_the_whole_axis,
      test_a_contraction_axis_with_a_prefix_stays_below_its_limit;
    - a flat index of another unit, bound or width:
      test_a_flat_index_the_consumer_cannot_reproduce_declines;
    - a window program without its proof, and the constants of a gate:
      test_a_window_program_without_its_proof_declines,
      test_the_saturating_conversion_stands_for_clamps_at_its_range;
    - a placement's destinations and tables in other storage:
      test_a_placement_into_padded_storage_is_no_candidate;
    - arguments that alias at a launch, and the layout the wrapper checks
      again: test_a_launch_refuses_window_codes_that_overlap_an_operand,
      test_wrapper_proves_the_layout_of_every_operand;
    - a tile named by its ``.index``:
      test_a_row_named_by_its_index_binds_as_the_tile;
    - 64-bit row indices:
      test_row_indices_of_64_bits_keep_the_form_and_decline_a_gate."""
    form, stores, starts = _ROWS[row]
    native = batched_mxfp8_config(**dict(_WHOLE_WINDOWS if row == "window" else ()))
    plain = batched_mxfp8_operands("cpu", form)
    facts = ["print_beside", "atomic_beside", "store_beside", "bound_inclusive", "view"]
    if row == "multipliers":
        facts.append("other_row")
    if row in ("gate", "window"):
        facts.append("rounded_twice")
    facts += [f"{store}_{name}" for store in stores for name in _ANOTHER_BATCH]
    cells: list[tuple[str | int, str | None]] = [
        (fact, _FACTS[fact][1]) for fact in facts
    ]
    cells += [
        (index, _STORAGE_WORDS.get(index, _LAYOUT))
        for index, value in enumerate(plain)
        if isinstance(value, torch.Tensor)
        and not (row == "placement" and index in _PLACEMENT_RESULT)
    ]
    before, kernel_source, after = inspect.getsource(cute_batched_mxfp8).partition(
        inspect.getsource(batched_mxfp8.fn)
    )
    assert kernel_source

    def bound_as_before(bound: BoundKernel[object], invalid: bool) -> None:
        spec = bound.config_spec
        assert not list(spec.compiler_seed_configs)
        default = spec.default_config()
        assert default.config.get("cute_scaled_mma", False) is False
        with pytest.raises(exc.BackendUnsupported, match=_NO_GROUP_AXIS):
            bound.to_code(default)
        if invalid:
            with pytest.raises(exc.InvalidConfig, match=_NOT_OFFERED):
                bound.to_code(native)
        else:
            with pytest.raises(exc.BackendUnsupported, match=_OUTER_TRACE):
                bound.to_code(native)

    traced = cpu_bind_in_outer_trace(_NARROW_INDICES, plain)
    assert not traced.env.exact_input_metadata_holds()
    assert traced.config_spec.cute_scaled_mma_available
    with cpu_target():
        bound_as_before(traced, invalid=False)
        for fact, words in cells:
            kernels = cute_batched_mxfp8
            args = list(plain)
            if isinstance(fact, int):
                _in_wider_storage(args, fact)
            else:
                changed = kernel_source
                for old, new, occurrences in _FACTS[fact][0]:
                    assert changed.count(old) == occurrences, old
                    changed = changed.replace(old, new)
                path = tmp_path / f"batched_mxfp8_{row}_{fact}.py"
                path.write_text(before + changed + after)
                kernels = import_path(path)
            bound = cpu_bind(with_index_type(kernels.batched_mxfp8), tuple(args))
            spec = bound.config_spec
            if words is None:
                assert not spec.cute_scaled_mma_available, fact
                assert not spec.tcgen05.batched_scaled_offered, fact
                assert not spec.tcgen05.batched_mxfp8_available, fact
                bound_as_before(bound, invalid=True)
                continue
            assert spec.cute_scaled_mma_available, fact
            assert spec.tcgen05.batched_scaled_offered, fact
            default = spec.default_config()
            assert default.config["cute_scaled_mma"] is True, fact
            seeds = list(spec.compiler_seed_configs)
            assert len(seeds) == starts, fact
            # The promoted default is the first start: each config once.
            for config in dedupe_configs((default, *seeds, native)):
                with pytest.raises(exc.BackendUnsupported, match=words):
                    bound.to_code(config)


def test_group_coordinate_rewrites_a_shared_recipe_once() -> None:
    """``integer_recipe`` shares the recipe of a node between its uses: an
    index doubled forty times is forty recipes, not 2**40 paths."""
    recipe = IntegerRecipe("range", value=8, bits=64)
    for _ in range(40):
        recipe = IntegerRecipe("add", (recipe, recipe), bits=64)
    named = block_scaled_dot.group_coordinate(recipe, 8)
    assert named is not None
    depth = 0
    while named.operation == "add":
        assert named.operands[0] is named.operands[1]
        named = named.operands[0]
        depth += 1
    assert depth == 40
    assert named == IntegerRecipe(
        "coordinate", value=block_scaled_dot.GROUP_AXIS, bits=64
    )
    assert block_scaled_dot.group_coordinate(recipe, 4) is None


_PANELS = (("in", "float32"), ("in", "float32"))
# The fixture's gates on the two panels of a pair, entry by entry.
_GLU = (
    *_PANELS,
    ("neg", "float32", 0),
    ("exp", "float32", 2),
    ("const", "float32", (1.0).hex()),
    ("add", "float32", 3, 4),
    ("reciprocal", "float32", 5),
    ("const", "float32", (1.0).hex()),
    ("mul", "float32", 6, 7),
    ("mul", "float32", 0, 8),
    ("mul", "float32", 9, 1),
)
_CLAMPED = (
    *_PANELS,
    ("const", "float32", (4.75).hex()),
    ("lt", "bool", 0, 2),
    ("const", "float32", (4.75).hex()),
    ("where", "float32", 3, 0, 4),
    ("const", "float32", (1.625).hex()),
    ("mul", "float32", 5, 6),
    ("neg", "float32", 7),
    ("exp", "float32", 8),
    ("const", "float32", (1.0).hex()),
    ("add", "float32", 9, 10),
    ("reciprocal", "float32", 11),
    ("const", "float32", (1.0).hex()),
    ("mul", "float32", 12, 13),
    ("mul", "float32", 5, 14),
    ("const", "float32", (-4.75).hex()),
    ("gt", "bool", 1, 16),
    ("const", "float32", (-4.75).hex()),
    ("where", "float32", 17, 1, 18),
    ("const", "float32", (4.75).hex()),
    ("lt", "bool", 19, 20),
    ("const", "float32", (4.75).hex()),
    ("where", "float32", 21, 19, 22),
    ("const", "float32", (1.0).hex()),
    ("add", "float32", 23, 24),
    ("mul", "float32", 15, 25),
)
_BOUNDED = (
    *_PANELS,
    ("const", "float32", (4.0).hex()),
    ("asm", "float32", "div.rn.f32 $0, $1, $2;", "=f,f,f", (0, 2)),
    ("tanh", "float32", 3),
    ("const", "float32", (4.0).hex()),
    ("mul", "float32", 4, 5),
    ("const", "float32", (1.0).hex()),
    ("fma", "float32", 4, 4, 7),
    ("div", "float32", 4, 8),
    ("const", "float32", (0.5).hex()),
    ("add", "float32", 9, 10),
    ("mul", "float32", 6, 11),
    ("const", "float32", (2.5).hex()),
    ("asm", "float32", "div.rn.f32 $0, $1, $2;", "=f,f,f", (1, 13)),
    ("tanh", "float32", 14),
    ("const", "float32", (2.5).hex()),
    ("mul", "float32", 15, 16),
    ("mul", "float32", 12, 17),
)


def _quantized(gate: tuple) -> tuple[tuple, int, int]:
    """``gate`` and the entries of the fixture's quantizer (``quant_mx_group``)
    on its last entry, in the order the two stores reach them (the payload's
    factor first, then its bounds), with the payload and the code."""
    g = len(gate) - 1
    ops = (
        *gate,
        ("isnan", "bool", g),
        ("const", "float32", "inf"),
        ("abs", "float32", g),
        ("where", "float32", g + 1, g + 2, g + 3),
        ("amax", "float32", g + 4),
        ("const", "float32", (1.0 / 448.0).hex()),
        ("mul", "float32", g + 5, g + 6),
        (
            "asm",
            "int32",
            "{ .reg .b16 p; cvt.rp.ue8m0x2.f32 p, 0.0, $1; cvt.u32.u16 $0, p; }",
            "=r,f",
            (g + 7,),
        ),
        ("const", "int32", 255),
        ("eq", "bool", g + 8, g + 9),
        ("const", "float32", "nan"),
        ("const", "int32", 254),
        ("sub", "int32", g + 12, g + 8),
        ("lshift", "int32", g + 13, 23),
        ("asm", "float32", "mov.b32 $0, $1;", "=f,r", (g + 14,)),
        ("where", "float32", g + 10, g + 11, g + 15),
        ("mul", "float32", g, g + 16),
        ("const", "float32", (-448.0).hex()),
        ("clamp_min", "float32", g + 17, g + 18),
        ("const", "float32", (448.0).hex()),
        ("clamp_max", "float32", g + 19, g + 20),
        ("cast", "float8_e4m3fn", g + 21),
        ("cast", "uint8", g + 8),
    )
    return ops, g + 22, g + 23


# The plain gate's program, and its gate's entry: quantizer entry ``i`` of
# the comments above is ``_G + i``.
_MX_PROGRAM, _MX_PAYLOAD, _MX_CODE = _quantized(_GLU)
_G = len(_GLU) - 1
_WHOLE_WINDOWS = (("block_sizes", (64, 64)),)


@pytest.mark.parametrize(
    ("form", "window", "gate", "overrides"),
    [
        ("glu8_mx", 32, _GLU, _WHOLE_WINDOWS),
        ("clamped_mx", 32, _CLAMPED, _WHOLE_WINDOWS),
        ("bounded_mx", 32, _BOUNDED, _WHOLE_WINDOWS),
        ("glu8_mx16", 16, _GLU, ()),
    ],
)
def test_a_quantized_gate_is_a_window_program(
    form: str, window: int, gate: tuple, overrides: tuple[tuple[str, object], ...]
) -> None:
    """The rounded pairs, gated and quantized in windows along their row,
    leave the epilogue as E4M3 bytes and one code per window in the atoms
    the next contraction reads: every operator of the gate and of the
    quantizer is one plan entry, whichever gate it is."""
    plan = _plan(form, overrides)
    assert plan["window_program"] == (window, *_quantized(gate))
    assert valid_window_program(plan["window_program"])
    assert plan["gated_columns"] == 8
    # The program is the gate: the plan names no formula of its own.
    assert "gated_clamp" not in plan
    assert plan["epilogue_n"] == 2 * window
    assert "gated_lane_pairs" not in plan and "row_placement_slots" not in plan
    bound, args = _bound(form)
    assert bound.config_spec.tcgen05.gate_window == window
    roles = _roles(plan, args)
    layouts = plan["batch_operand_layouts"]
    assert isinstance(layouts, dict)
    assert layouts["out"] == ("torch.float8_e4m3fn", (3, 137, 64), (137 * 64, 64, 1))
    # 256 padded rows by the windows of a row, padded to whole atoms of four.
    atoms = atom_bytes(137, 64 // window)
    assert layouts["window_codes"] == ("torch.uint8", (3, atoms), (atoms, 1))
    schema = _schema(plan, roles)
    _emit(plan, schema)
    out, codes = roles["out"], roles["window_codes"]
    for role, tensor in (
        ("out", torch.empty(3, 137, 64)),
        ("out", torch.empty(3, 137, 128, dtype=out.dtype)[:, :, ::2]),
        ("window_codes", codes.view(torch.int16)),
        ("window_codes", codes[:, :-1]),
        ("window_codes", torch.empty(3, 2 * atoms, dtype=torch.uint8)[:, ::2]),
    ):
        with pytest.raises(exc.BackendUnsupported):
            _emit(plan, _schema(plan, roles | {role: tensor}))
    program = plan["window_program"]
    assert isinstance(program, tuple)
    for altered in (
        plan | {"epilogue_n": window},
        plan | {"window_program": (48, *program[1:])},
        plan | {"window_program": (*program[:2], program[2] - 1, program[3])},
        plan | {"window_program": (*program[:3], program[2])},
        plan | {"window_codes_idx": plan["out_idx"]},
        plan | {"gated_lane_pairs": True},
        {key: value for key, value in plan.items() if key != "gated_columns"},
        {key: value for key, value in plan.items() if key != "window_codes_idx"},
        {key: value for key, value in plan.items() if key != "window_program"},
    ):
        with pytest.raises(exc.BackendUnsupported):
            _emit(altered, schema)


def test_a_launch_refuses_window_codes_that_overlap_an_operand() -> None:
    """The codes are the second tensor a window program stores. A caller who
    passes one buffer under two names is only visible at the launch: its
    guard holds the codes' bytes against every tensor the CTAs read, and
    against the rows they store."""
    plan = _plan("glu8_mx", _WHOLE_WINDOWS)
    _, args = _bound("glu8_mx")
    roles = _roles(plan, args)
    alias = _alias_plan([plan])
    assert alias is not None
    names = alias["tensor_names"]
    assert {
        name for name, stored in zip(names, alias["stored"], strict=True) if stored
    } == {"out", "window_codes"}

    def launch(**changed: torch.Tensor) -> None:
        tensors = roles | changed
        physical: list[object] = [None] * (max(alias["tensor_idx"]) + 1)
        for name, index in zip(names, alias["tensor_idx"], strict=True):
            physical[index] = tensors[name]
        MmaDagAliasGuard(alias, tuple(physical)).check(tuple(physical))

    launch()
    # The guard reads byte spans: a few bytes of the codes under another name.
    shared = roles["window_codes"].view(-1)[8:24]
    for role in ("lhs_scale", "rhs_scale", "lhs", "rhs", "row_prefix", "out"):
        with pytest.raises(exc.BackendUnsupported, match="window_codes"):
            launch(**{role: shared})


@pytest.mark.parametrize("both", [False, True])
def test_window_lookup_reads_rounded_panel_bits(both: bool) -> None:
    # Different formal views with overlapping read-only storage and nonzero starts.
    storage = torch.empty(65538)
    first, second = storage[1:65537], storage[2:]
    args = batched_mxfp8_operands("cpu", "glu8_mx")
    with cpu_target():
        bound = cpu_bind(
            _NARROW_INDICES, (*args, None, None, None, first if both else None, second)
        )
        (plan,) = wrapper_plans(
            bound.to_code(batched_mxfp8_config(**dict(_WHOLE_WINDOWS)))
        )
    program = plan["window_program"]
    loads = [op for op in program[1] if op[0] == "lookup_bf16"]
    assert loads == (
        [("lookup_bf16", "float32", 0, 0), ("lookup_bf16", "float32", 1, 1)]
        if both
        else [("lookup_bf16", "float32", 1, 0)]
    )
    indices = plan["window_table_idxs"]
    tables = (first, second) if both else (second,)
    roles = _roles(plan, args)
    schema = _schema(plan, roles, tables)
    _emit(plan, schema)
    for invalid in ((), (-1,), (len(schema),), (plan["out_idx"],)):
        with pytest.raises(exc.BackendUnsupported):
            _emit(plan | {"window_table_idxs": invalid}, schema)
    width, ops, payload, code = program
    slot = ops.index(loads[0])
    for entry in (
        ("lookup_bf16", "float32", 2, 0),
        ("lookup_bf16", "float32", 0, False),
    ):
        changed_ops = (*ops[:slot], entry, *ops[slot + 1 :])
        assert not valid_window_program(
            (width, changed_ops, payload, code), len(tables)
        )
    for layout in (
        ("torch.bfloat16", 1, (65536,), (1,)),
        ("torch.float32", 1, (65535,), (1,)),
        ("torch.float32", 1, (65536,), (2,)),
    ):
        changed = schema.copy()
        changed[indices[-1]] = ("tensor", *layout)
        with pytest.raises(exc.BackendUnsupported, match="window table layout"):
            _emit(plan, changed)
    alias = _alias_plan([plan])
    assert alias is not None
    physical = [None] * len(schema)
    for role, tensor in roles.items():
        physical[plan[role + "_idx"]] = tensor
    for index, tensor in zip(indices, tables, strict=True):
        physical[index] = tensor
    guard = MmaDagAliasGuard(alias, tuple(physical))
    guard.check(tuple(physical))
    for output in (roles["out"], roles["window_codes"]):
        physical[indices[-1]] = output
        with pytest.raises(exc.BackendUnsupported, match="window_table"):
            guard.check(tuple(physical))


def test_short_or_strided_window_table_is_not_offered() -> None:
    args = batched_mxfp8_operands("cpu", "glu8_mx")
    for table in (torch.empty(65535), torch.empty(131072)[::2]):
        with cpu_target():
            bound = cpu_bind(_NARROW_INDICES, (*args, None, None, None, table, None))
            assert bound.config_spec.tcgen05.gate_window == 0
            with pytest.raises(exc.InvalidConfig, match=_NOT_OFFERED):
                bound.to_code(batched_mxfp8_config(**dict(_WHOLE_WINDOWS)))


def test_window_lookup_proves_the_load_and_unsigned_index() -> None:
    args = batched_mxfp8_operands("cpu", "glu8_mx")
    with cpu_target():
        bound = cpu_bind(
            _NARROW_INDICES, (*args, None, None, None, torch.empty(65536), None)
        )
    ir = bound.host_function.device_ir
    graph = ir.graphs[ir.root_ids[0]].graph
    stores = list(graph.find_nodes(op="call_function", target=memory_ops.store))
    (bits,) = graph.find_nodes(
        op="call_function", target=torch.ops.aten.bitwise_and.Scalar
    )
    (load,) = (n for n in bits.users if n.target is memory_ops.load)
    source, subscript, _, _ = load.args
    with bound.env, bound.host_function:
        assert block_scaled_window_program.match_window_program(stores, bound.env)
        # An explicit mask or caching request and a sign-extended or truncated index
        # have different semantics from a read at the complete BF16 bit pattern.
        for node, replacement in (
            (load, (source, subscript, stores[0].args[3], None)),
            (load, (source, subscript, None, "first")),
            (load, (source, [bits.args[0]], None, None)),
            (bits, (bits.args[0], 32767)),
        ):
            with pytest.MonkeyPatch.context() as change:
                change.setattr(node, "args", replacement)
                assert (
                    block_scaled_window_program.match_window_program(stores, bound.env)
                    is None
                )


def test_a_window_program_is_not_a_rolled_reduction() -> None:
    """Beside a long K the window's maximum is a reduction the generic
    lowering would loop over in chunks. The native contraction replays it on
    registers, so its config names no chunk and the plan is the short one's."""
    shape = (("k", 3072),)
    bound, _ = _bound("glu8_mx", shape)
    assert len(bound.config_spec.reduction_loops) == 1
    native = batched_mxfp8_config(**dict(_WHOLE_WINDOWS))
    generic = batched_mxfp8_config(**dict(_WHOLE_WINDOWS), cute_scaled_mma=False)
    with cpu_target():
        normalize = bound.env.config_spec.normalized_config
        assert normalize(native).config["reduction_loops"] == [None]
        assert normalize(generic).config["reduction_loops"] != [None]
    plan = _plan("glu8_mx", _WHOLE_WINDOWS, shape)
    assert plan["window_program"] == _plan("glu8_mx", _WHOLE_WINDOWS)["window_program"]
    assert plan["k"] == 3072


def test_a_window_program_stages_nothing() -> None:
    """Its lanes store from their registers, so the operand ring has the
    shared memory in which the teams of another gate stage their chunks."""
    shape = (("columns", 256),)
    deep = (
        *_WHOLE_WINDOWS,
        ("cute_scaled_tile_n", 256),
        ("cute_scaled_stages", 4),
        ("cute_scaled_epilogue_n", 64),
        ("cute_scaled_epilogue_teams", 4),
    )
    plan = _plan("glu8_mx", deep, shape)
    assert (plan["stages"], plan["epilogue_teams"]) == (4, 4)
    _, args = _bound("glu8_mx", shape)
    schema = _schema(plan, _roles(plan, args))
    _emit(plan, schema)
    with pytest.raises(exc.BackendUnsupported):
        _emit(plan | {"stages": 5}, schema)
    with pytest.raises(exc.BackendUnsupported, match="at most 3 fit"):
        _plan("glu8_bf16", deep, shape)


@pytest.mark.parametrize("form", ["plain", "scaled", "placed", "bounded_mx"])
def test_one_pool_of_workers_walks_the_direct_batches(form: str) -> None:
    """``cute_scaled_persistent="pooled"`` serves the direct consumer whatever
    its epilogue: the plan is the one of a grid per batch with the pool's
    flag, and the wrapper proves the persistent batch the pool stands on."""
    overrides = _WHOLE_WINDOWS if form in MX_WINDOWS else ()
    own = _plan(form, overrides)
    plan = _plan(form, (*overrides, ("cute_scaled_persistent", "pooled")))
    assert "pooled" not in own and plan == own | {"pooled": True}
    _, args = _bound(form)
    schema = _schema(plan, _roles(plan, args))
    _emit(plan, schema)
    for altered in (plan | {"pooled": False}, plan | {"persistent": False}):
        with pytest.raises(exc.BackendUnsupported, match="one pool of workers"):
            _emit(altered, schema)


def _UNPOOLED(choices: dict[str, tuple[object, ...]]) -> tuple[object, ...]:
    return tuple(v for v in choices["cute_scaled_persistent"] if v != "pooled")


def test_a_pool_scans_a_bounded_batch() -> None:
    """A warp finds its tile's batch by a scan of the batches: the search
    offers the pool to the format, and the plan declines a longer batch."""
    choices = block_scaled_choices(batched=True, batched_mxfp8=True)
    assert "pooled" in choices["cute_scaled_persistent"]
    shape = (("e", POOLED_MAX_BATCHES + 1), ("m", 128), ("k", 128))
    bound, _ = _bound("plain", shape)
    with (
        cpu_target(),
        pytest.raises(exc.BackendUnsupported, match="at most 16 batches"),
    ):
        bound.to_code(batched_mxfp8_config(cute_scaled_persistent="pooled"))
    # A form bound once a CTA takes no pool: the spec names both, a K prefix
    # and rows behind a device offset, and the search offers it to neither.
    for form, shape in (("k_prefix", K_SHAPE), ("flat", ())):
        bound, _ = _bound(form, shape)
        tcgen05 = bound.config_spec.tcgen05
        assert tcgen05.batched_mxfp8_flat_store is (form == "flat")
        assert (
            "pooled"
            not in block_scaled_choices(
                batched=True,
                batched_mxfp8=True,
                k_prefix_block=tcgen05.batched_mxfp8_k_block,
                flat_store=tcgen05.batched_mxfp8_flat_store,
            )["cute_scaled_persistent"]
        )
        with (
            cpu_target(),
            pytest.raises(exc.InvalidConfig, match="cute_scaled_persistent"),
        ):
            bound.to_code(batched_mxfp8_config(cute_scaled_persistent="pooled"))
    assert not _bound("plain")[0].config_spec.tcgen05.batched_mxfp8_flat_store


def test_balanced_workers_scan_a_bounded_batch() -> None:
    """A balanced worker counts the work of every batch as its CTA starts, a
    traced step a batch, twice: the plan declines a longer batch by name, no
    start asks for one, and the wrapper holds a plan to the same bound."""
    assert BALANCED_MAX_BATCHES == POOLED_MAX_BATCHES
    shape = (("e", BALANCED_MAX_BATCHES + 1), ("m", 128), ("k", 128))
    bound, _ = _bound("plain", shape)
    with cpu_target():
        with pytest.raises(exc.BackendUnsupported, match="at most 16 of them"):
            bound.to_code(batched_mxfp8_config(cute_scaled_persistent="balanced"))
        seeds = CuteBlockScaledMmaHeuristic.get_seed_configs(
            bound.env, bound.host_function.device_ir
        )
    assert seeds and not any(
        seed.config["cute_scaled_persistent"] == "balanced" for seed in seeds
    )
    plan = _plan("plain", (("cute_scaled_persistent", "balanced"),))
    schema = _schema(plan, _roles(plan, _bound("plain")[1]))
    _emit(plan, schema)
    with pytest.raises(exc.BackendUnsupported, match="at most 16 batches"):
        _emit(plan | {"block_scaled_batch_size": BALANCED_MAX_BATCHES + 1}, schema)


def test_a_team_per_chunk_returns_the_accumulator_at_its_load() -> None:
    """One load per lane holds the whole tile when every chunk of it has a
    team: the accumulator takes the next tile while this one is stored. A
    team with a chunk still to load keeps it, and so does every other form."""
    for bn, teams in ((256, 4), (192, 3), (128, 2), (64, 1)):
        assert accumulator_frees_at_load(True, bn, 64, teams)
        assert not accumulator_frees_at_load(False, bn, 64, teams)
    for bn, teams in ((256, 2), (256, 3), (192, 2), (128, 1)):
        assert not accumulator_frees_at_load(True, bn, 64, teams)


def test_the_saturating_conversion_stands_for_clamps_at_its_range() -> None:
    """The payload's conversion saturates at 448 and keeps a NaN, as the
    quantizer's two clamps there do: the replay converts the value before
    them. A narrower clamp is the program's own and stays."""
    assert _MX_PROGRAM[_G + 21][0] == "clamp_max"
    assert _MX_PROGRAM[_G + 19][0] == "clamp_min"
    assert converted_entry(_MX_PROGRAM, _MX_PAYLOAD) == _G + 17

    def bounded(index: int, value: float) -> tuple:
        ops = list(_MX_PROGRAM)
        ops[_G + index] = ("const", "float32", value.hex())
        return tuple(ops)

    assert converted_entry(bounded(20, 1024.0), _MX_PAYLOAD) == _G + 17
    assert converted_entry(bounded(20, 447.0), _MX_PAYLOAD) == _G + 21
    assert converted_entry(bounded(18, -447.0), _MX_PAYLOAD) == _G + 19
    assert converted_entry(bounded(18, 448.0), _MX_PAYLOAD) == _G + 19


def test_overflowing_window_constant_declines_a_saved_plan() -> None:
    plan = _plan("glu8_mx", _WHOLE_WINDOWS)
    width, ops, payload, code = plan["window_program"]
    position = next(i for i, op in enumerate(ops) if op[:2] == ("const", "float32"))
    malformed = (
        *ops[:position],
        ("const", "float32", "0x1p1024"),
        *ops[position + 1 :],
    )
    program = (width, malformed, payload, code)
    assert not valid_window_program(program)
    _, args = _bound("glu8_mx")
    with pytest.raises(exc.BackendUnsupported, match="invalid gate window program"):
        _emit(plan | {"window_program": program}, _schema(plan, _roles(plan, args)))


def test_window_program_entries_are_typed_and_straight_line() -> None:
    """The wrapper replays nothing it cannot prove: operands come from
    earlier entries with the types of the operator, the payload is the one
    cast of an element value and the code one byte per window."""
    for gate in (_GLU, _CLAMPED, _BOUNDED):
        assert valid_window_program((32, *_quantized(gate)))
    assert valid_window_program((16, _MX_PROGRAM, _MX_PAYLOAD, _MX_CODE))
    g = _G

    def altered(index: int, entry: tuple) -> tuple:
        ops = list(_MX_PROGRAM)
        ops[index] = entry
        return (32, tuple(ops), _MX_PAYLOAD, _MX_CODE)

    for program in (
        (32, _MX_PROGRAM, _MX_CODE, _MX_PAYLOAD),
        (32, _MX_PROGRAM[: g + 22], g + 21, g + 8),
        (32, (), 0, 0),
        (32, list(_MX_PROGRAM), _MX_PAYLOAD, _MX_CODE),
        # One panel, a third one, and a result that is a panel.
        (32, _MX_PROGRAM[1:], _MX_PAYLOAD - 1, _MX_CODE - 1),
        altered(2, ("in", "float32")),
        (32, _PANELS, 0, 1),
        # A forward reference and a peak of a window value.
        altered(g + 7, ("mul", "float32", g + 5, g + 9)),
        altered(g + 7, ("amax", "float32", g + 5)),
        # A sum or a difference that reads a product: the generic lowering
        # contracts it, where an ``fma`` entry is the source's own.
        altered(g + 17, ("add", "float32", g, g + 16)),
        altered(g + 17, ("sub", "float32", g + 16, g)),
        # Operands of another type, and a constant that is not a literal.
        altered(g + 13, ("sub", "int32", g + 12, g + 7)),
        altered(g + 16, ("where", "float32", g + 8, g + 11, g + 15)),
        altered(g + 6, ("const", "float32", 0.5)),
        altered(g + 9, ("const", "int32", 1 << 31)),
        altered(g + 14, ("lshift", "int32", g + 13, 32)),
        altered(3, ("exp", "float32", 0, 1)),
        altered(3, ("tanh", "int32", 2)),
        altered(5, ("div", "float32", 3)),
        altered(5, ("fma", "float32", 3, 4)),
        altered(5, ("lt", "float32", 3, 4)),
        altered(g + 10, ("gt", "bool", g + 8, g + 9)),
        # Registers that do not match the operands, and a second output.
        altered(g + 8, ("asm", "int32", "nop;", "=r,r", (g + 7,))),
        altered(g + 8, ("asm", "int32", "nop;", "=r,=r,f", (g + 7,))),
        altered(g + 15, ("asm", "float32", "nop;", "=f,r,r", (g + 14,))),
        altered(g + 22, ("cast", "uint8", g + 21)),
        altered(g + 23, ("cast", "uint8", g + 17)),
        altered(3, ("sqrt", "float32", 0)),
    ):
        assert not valid_window_program(program), program
    # A sum of values that are no products, and the contraction itself.
    assert valid_window_program(altered(g + 17, ("add", "float32", g + 3, g + 16)))
    assert valid_window_program(altered(g + 17, ("fma", "float32", g, g + 16, g)))


@pytest.mark.parametrize(
    ("form", "overrides", "limit"),
    [
        # Half a window per column tile, and a chunk of half a window.
        ("glu8_mx", (), "multiples of twice the window"),
        (
            "glu8_mx16",
            (("cute_scaled_epilogue_n", 64),),
            "cute_scaled_epilogue_n must be one of",
        ),
        # Codes that are not the row operand's atoms.
        ("mx_natural_codes", _WHOLE_WINDOWS, "128-row by four-window atoms"),
        # A second store that is no window program's (codes of another
        # window; the atoms' address with its rows along the second dim and
        # its windows along the first, the same recipe on another tile; a
        # sum of a product, which only the generic lowering contracts) is a
        # write the contraction does not own: the kernel is offered no batch
        # and is no candidate of the native contraction.
        ("mx_other_window", _WHOLE_WINDOWS, _NOT_OFFERED),
        ("mx_turned_codes", _WHOLE_WINDOWS, _NOT_OFFERED),
        ("mx_product_sum", _WHOLE_WINDOWS, _NOT_OFFERED),
        # A payload and windows viewed by the row tile, whose origin the
        # codes are counted from, beside a gate on the column tile's
        # columns: under equal block sizes the views have the gate's shape,
        # and the consumer would number the windows from the column tile.
        ("mx_row_windows", _WHOLE_WINDOWS, _NOT_OFFERED),
        # More operations than a program holds, one behind the other: no
        # program, and no walk as deep as the gate.
        ("mx_deep", _WHOLE_WINDOWS, _NOT_OFFERED),
    ],
)
def test_a_window_program_without_its_proof_declines(
    form: str, overrides: tuple[tuple[str, object], ...], limit: str
) -> None:
    bound, _ = _bound(form)
    offered = bound.config_spec.tcgen05.batched_scaled_offered
    assert offered == (limit != _NOT_OFFERED)
    assert bound.config_spec.cute_scaled_mma_available == offered
    with (
        cpu_target(),
        pytest.raises((exc.BackendUnsupported, exc.InvalidConfig), match=limit),
    ):
        bound.to_code(batched_mxfp8_config(**dict(overrides)))


def test_row_share_seed_uses_the_gate_window() -> None:
    bound, _ = _bound(
        "glu8_mx16", (("e", 4), ("m", 128), ("k", 1024), ("columns", 768))
    )
    with cpu_target():
        (seed,) = (
            candidate
            for candidate in bound.config_spec.compiler_seed_configs
            if candidate.get("cute_scaled_retain_rhs") == 2
        )
        (plan,) = wrapper_plans(bound.to_code(seed))
    assert plan["epilogue_n"] == 32 and plan["retain_rhs"] == 2


def test_a_window_program_on_a_fixed_column_tile_keeps_its_starts() -> None:
    """A column tile the kernel fixes is no entry of ``block_sizes``, so no
    start adjusts it to whole windows: the starts and the native default of
    the quantized gate stay, on the tile as the kernel wrote it."""
    seeds = _seeds("glu8_mx_fixed")
    assert seeds and all(seed["cute_scaled_mma"] is True for seed in seeds)
    assert all(len(seed["block_sizes"]) == 1 for seed in seeds)
    assert [_schedule(seed) for seed in seeds] == [
        _schedule(seed) for seed in _seeds("glu8_mx")
    ]
    bound, _ = _bound("glu8_mx_fixed")
    with cpu_target():
        default = bound.config_spec.default_config()
        assert default.config == seeds[0]
        (plan,) = wrapper_plans(bound.to_code(default))
    assert plan["window_program"][0] == 32 and plan["format"] == "mxfp8"


_TILES = whole_refusal(
    "a batched contraction needs complete tiles: N a multiple of 128 and of "
    "cute_scaled_tile_n, K a multiple of cute_scaled_tile_k"
)
_EXTENT = whole_refusal(
    "a batched contraction needs 2 to 65535 batches of at least two rows (a "
    "singleton extent collapses the rank of its TMA descriptors)"
)
_PERSISTENT = whole_refusal(
    "a batched whole-K contraction needs a persistent schedule "
    "(cute_scaled_persistent True, 'shared', 'pooled' or 'balanced')"
)
_PERSISTENT_UNPOOLED = whole_refusal(
    "a batched whole-K contraction with a contraction-axis prefix or rows "
    "behind a device offset needs a persistent schedule other than a pool "
    "(cute_scaled_persistent True, 'shared' or 'balanced')"
)


def test_a_refusal_names_the_rule_of_this_form() -> None:
    """A K of one and a half K tiles lacks complete tiles, not contiguous
    storage, and so does an N of half a column tile, whose scales the layout
    would be read at the padded extent for: the tiles are asked before the
    layout. A batch of one row is declined by the batch's extents. The
    schedules a refusal lists are this form's: balanced workers too, and no
    pool in front of a K prefix or rows behind a device offset. Two
    accumulators are refused with the form's one preparation."""
    ragged, _ = _bound("plain", (("k", 384),))
    narrow, _ = _bound("plain")
    single, _ = _bound("plain", (("m", 1),))
    with cpu_target():
        with pytest.raises(exc.BackendUnsupported, match=_TILES):
            ragged.to_code(batched_mxfp8_config(cute_scaled_tile_k=256))
        wrapper_plans(ragged.to_code(batched_mxfp8_config()))
        with pytest.raises(exc.BackendUnsupported, match=_TILES):
            narrow.to_code(batched_mxfp8_config(cute_scaled_tile_n=256))
        with pytest.raises(exc.BackendUnsupported, match=_EXTENT):
            single.to_code(batched_mxfp8_config())
        for form, shape, limit in (
            ("plain", (), _PERSISTENT),
            ("k_prefix", K_SHAPE, _PERSISTENT_UNPOOLED),
            ("flat", (), _PERSISTENT_UNPOOLED),
        ):
            bound, _ = _bound(form, shape)
            with pytest.raises(exc.BackendUnsupported, match=limit):
                bound.to_code(batched_mxfp8_config(cute_scaled_persistent=False))
        dense, _ = _bound("plain")
        with pytest.raises(exc.InvalidConfig) as refused:
            dense.to_code(
                batched_mxfp8_config(
                    cute_scaled_cluster_m=2,
                    cute_scaled_accumulator_stages=2,
                    cute_pdl=True,
                )
            )
    assert str(refused.value).splitlines()[0] == (
        "two accumulator stages require a batched whole-K MXFP8 product with "
        "one dense destination, a row placement or a gate quantized again in "
        "windows, cute_scaled_prepare 'fused', a persistent schedule, cute_pdl "
        "only on one CTA, and a "
        "cute_scaled_tile_n of 64, 128 or 256 (two "
        "accumulators of 256 columns share the columns the scales take)"
    )


# The shared kernel without the exact division a gate's rounding relies on.
# The three settings the expectation depends on are named, since the
# environment sets the default of each (HELION_CUTE_EXACT_DIVISION,
# HELION_FAST_MATH, HELION_INDEX_DTYPE): no fast_math, which the limit names
# as well, and the 32-bit row indices a gate keeps its form under.
_INEXACT = helion.kernel(
    batched_mxfp8.fn,
    backend="cute",
    static_shapes=True,
    autotune_effort="none",
    fast_math=False,
    cute_exact_division=False,
    index_dtype=torch.int32,
)


def test_a_gate_without_exact_division_declines_by_name() -> None:
    """The consumer rounds a gate as the kernel does only under exact
    division and without fast_math. The limit goes on to the two types this
    form stores a gate as, the rounded BF16 gate and its FP32 product, where
    the scaled sum's names BF16 alone."""
    args = batched_mxfp8_operands("cpu", "glu8")
    with cpu_target():
        bound = cpu_bind(_INEXACT, args)
        assert bound.config_spec.cute_scaled_mma_available
        with pytest.raises(exc.BackendUnsupported, match=_GATE_ARITHMETIC):
            bound.to_code(batched_mxfp8_config())


# Stored values of the "factor" form that are no epilogue the consumer runs:
# a second factor, and a literal factor that is not finite. The plan would
# hold that one as a float, which the generated module writes with ``repr``:
# a name the module does not bind.
_OTHER_FACTORS = {
    "two_factors": "((acc * 0.75) * 0.75)",
    "overflow": "(acc * 1e309)",
    "nan": '(acc * float("nan"))',
}


def test_a_batch_without_multipliers_takes_one_scalar_factor(tmp_path: Path) -> None:
    """A whole-K batch scales its product by its two multipliers or, without
    them, by one float: the factor every block-scaled kernel takes at its
    launch. The epilogue's limit names both forms, where the scaled sum's
    batch names its multipliers alone, and says a literal factor is finite:
    a second factor and a factor that is not finite are declined by it."""
    for form, factor in FACTORS.items():
        assert _plan(form)["scale_value"] == factor
    source = inspect.getsource(cute_batched_mxfp8)
    once = "value = (acc * 0.75).to(torch.bfloat16)"
    assert source.count(once) == 1
    for name, stored in _OTHER_FACTORS.items():
        # One module name a case: ``import_path`` keeps a module by its file
        # name.
        path = tmp_path / f"batched_mxfp8_{name}.py"
        path.write_text(source.replace(once, f"value = {stored}.to(torch.bfloat16)"))
        kernel = import_path(path).batched_mxfp8
        with cpu_target():
            bound = cpu_bind(kernel, batched_mxfp8_operands("cpu", "factor"))
            with pytest.raises(exc.BackendUnsupported, match=_EPILOGUE):
                bound.to_code(batched_mxfp8_config())


# The limit of the scaled sum's batch for a stored value it does not run:
# its two multipliers, and no float factor.
_SUM_BATCH_EPILOGUE = whole_refusal(
    "the stored value (under a gate the plan matched, the value that gate "
    "reads) is not the contraction's result under an epilogue the consumer "
    "runs: (r * row[e, m].unsqueeze(1)) * scalar[e] as written for the result "
    "r, FP32 tensors row and scalar and the product's batch index e and row "
    "index m; then any conversions to FP16, BF16 or FP32, and in front of a "
    "gate exactly one, to BF16"
)


def test_a_scaled_sum_batch_meets_a_non_finite_factor_at_its_epilogue(
    tmp_path: Path,
) -> None:
    """The reader that declines a literal factor that is not finite serves
    the scaled sum's batch as well, and runs before the rule for the
    operands a batch needs: with ``acc * 1e309`` in place of its two
    multipliers that kernel is refused by its own epilogue's text."""
    source = inspect.getsource(cute_batched_block_scaled)
    scaled = "((acc * row[e, m].unsqueeze(1)) * post[post_e])"
    assert source.count(scaled) == 1
    path = tmp_path / "batched_scaled_sum_overflow.py"
    path.write_text(source.replace(scaled, "(acc * 1e309)"))
    kernel = import_path(path).batched_contraction
    with cpu_target():
        bound = cpu_bind(kernel, (*batched_operands("cpu"), "plain"))
        with pytest.raises(exc.BackendUnsupported, match=_SUM_BATCH_EPILOGUE):
            bound.to_code(batched_config())


def test_a_flat_destination_takes_no_output_multiplier() -> None:
    """The two multipliers of the "scaled" form in front of a flat store are
    an epilogue the consumer runs elsewhere; what a flat destination lacks
    is the multiplier, and its limit says so."""
    args = list(batched_mxfp8_operands("cpu", "flat"))
    args[7:9] = batched_mxfp8_operands("cpu", "scaled")[7:9]
    with cpu_target():
        bound = cpu_bind(_NARROW_INDICES, tuple(args))
        assert bound.config_spec.cute_scaled_mma_available
        with pytest.raises(exc.BackendUnsupported, match=_ROW_BASE):
            bound.to_code(batched_mxfp8_config())


def test_search_vocabulary_of_the_batched_format() -> None:
    """One preparation and K tiles of whole 128-element scale chunks; the
    schedule, the ring depths and the epilogue are the batch's, as for NVFP4."""
    nvfp4 = block_scaled_choices(batched=True, single_output=True)
    mx = block_scaled_choices(batched=True, single_output=True, batched_mxfp8=True)
    assert mx["cute_scaled_prepare"] == ("fused",)
    assert mx["cute_scaled_prepare_rows"] == (32,)
    assert mx["cute_scaled_tile_k"] == (256, 128)
    # Its batches are bounded on the device: one more worker schedule.
    assert mx["cute_scaled_persistent"] == (
        *nvfp4["cute_scaled_persistent"],
        "balanced",
    )
    changed = {
        "cute_scaled_prepare",
        "cute_scaled_prepare_rows",
        "cute_scaled_tile_k",
        "cute_scaled_persistent",
    }
    assert {key for key in nvfp4 if nvfp4[key] != mx.get(key)} == changed
    assert mx.keys() == nvfp4.keys()
    assert block_scaled_choices(batched=True, single_output=True) == nvfp4

    def normalize(config: dict[str, object], *, fix: bool, mxfp8: bool = True) -> dict:
        normalize_block_scaled_config(
            config,
            available=True,
            capability=(10, 3),
            fix_invalid=fix,
            batched=True,
            single_output=True,
            batched_mxfp8=mxfp8,
        )
        return config

    base = {"cute_scaled_mma": True}
    assert normalize(dict(base), fix=False)["cute_scaled_prepare"] == "fused"
    # A worker that moves between products cannot choose a single hint
    # from the first product's live rows.
    pooled = base | {"cute_scaled_persistent": "pooled", "cute_scaled_retain_rhs": 2}
    with pytest.raises(exc.InvalidConfig, match="non-pooled"):
        normalize(dict(pooled), fix=False)
    assert "cute_scaled_retain_rhs" not in normalize(pooled, fix=True)
    # Shared memory bounds the ring at this format's bytes: six stages of
    # the 128 x 128 E4M3 tile (33,792 bytes each), three of the 128 x 256
    # tile (67,584), where NVFP4's 36,864 leave room for five.
    six = base | {
        "cute_scaled_stages": 6,
        "cute_scaled_cluster_m": 1,
        "cute_scaled_tile_k": 128,
    }
    assert normalize(dict(six), fix=False)["cute_scaled_stages"] == 6
    deep = six | {"cute_scaled_tile_k": 256}
    with pytest.raises(exc.InvalidConfig, match="MXFP8 rings .* fit shared memory"):
        normalize(dict(deep), fix=False)
    assert normalize(dict(deep), fix=True)["cute_scaled_stages"] == 3
    assert normalize(dict(deep), fix=True, mxfp8=False)["cute_scaled_stages"] == 5
    # The staging of four epilogue teams leaves no ring beside 256 x 256 E4M3
    # tiles (101,376 bytes a stage): a search proposal keeps one team.
    teams_key = "cute_scaled_epilogue_teams"
    crowded = base | {
        "cute_scaled_tile_n": 256,
        "cute_scaled_tile_k": 256,
        "cute_scaled_cluster_m": 1,
        "cute_scaled_stages": 4,
        teams_key: 4,
    }
    repaired = normalize(dict(crowded), fix=True)
    assert repaired["cute_scaled_stages"] == 2 and teams_key not in repaired
    # NVFP4's stages are half the size; its scale team leaves two teams the
    # registers of a 64-column chunk.
    assert normalize(dict(crowded), fix=True, mxfp8=False)[teams_key] == 2
    for wrong in (
        {"cute_scaled_prepare": "tiled"},
        {"cute_scaled_tile_k": 64},
        {"cute_scaled_prepare_rows": 16},
    ):
        with pytest.raises(exc.InvalidConfig):
            normalize(base | wrong, fix=False)
        repaired = normalize(base | wrong, fix=True)
        assert repaired == normalize(dict(base), fix=False)
    # Balanced workers count whole tiles: one CTA each. The NVFP4 batch has
    # no such schedule.
    pair = base | {"cute_scaled_persistent": "balanced", "cute_scaled_cluster_m": 2}
    with pytest.raises(exc.InvalidConfig, match="balanced workers"):
        normalize(dict(pair), fix=False)
    assert normalize(dict(pair), fix=True)["cute_scaled_cluster_m"] == 1
    assert normalize(dict(pair), fix=True)["cute_scaled_persistent"] == "balanced"
    with pytest.raises(exc.InvalidConfig, match="cute_scaled_persistent"):
        normalize(pair | {"cute_scaled_cluster_m": 1}, fix=False, mxfp8=False)
    # Two accumulators: both C slots and the scale columns have 512 columns.
    # Slots of 256 columns share the columns the scales take; the NVFP4
    # batch keeps disjoint slots.
    assert mxfp8_second_accumulator_fits(128, 256)
    assert mxfp8_accumulator_overlap(128, 256) == 0
    assert mxfp8_second_accumulator_fits(256, 128)
    assert mxfp8_accumulator_overlap(256, 128) == 12
    assert mxfp8_accumulator_overlap(256, 256) == 24
    two = base | {"cute_scaled_accumulator_stages": 2, "cute_scaled_tile_n": 128}
    assert normalize(dict(two), fix=False)["cute_scaled_accumulator_stages"] == 2
    wide = two | {"cute_scaled_tile_n": 256, "cute_scaled_stages": 4}
    assert normalize(dict(wide), fix=False)["cute_scaled_accumulator_stages"] == 2
    with pytest.raises(exc.InvalidConfig, match="two accumulator stages"):
        normalize(dict(wide), fix=False, mxfp8=False)
    # Shared memory of one stage: both payload tiles and their scale chunks.
    assert mxfp8_direct_stage_bytes(128, 128, 1) == 33792
    assert mxfp8_direct_stage_bytes(128, 256, 2) == 51200
    assert nvfp4_pipeline_fits(mxfp8_direct_stage_bytes(128, 128, 1), 6, 128, 64, 2)
    assert not nvfp4_pipeline_fits(mxfp8_direct_stage_bytes(128, 256, 1), 4, 128, 64, 2)


# Whether ``_seeds`` renders every start of a binding, or the first alone.
_EVERY_START = False


def _seeds(form: str, shape: tuple[tuple[str, int], ...] = ()) -> list[dict]:
    """The starts of a binding's search. A start that does not reach the
    consumer is not a start: the first one, the default without a search, is
    rendered here, and ``test_every_search_start_reaches_the_consumer``
    renders the others."""
    return _starts(form, shape, _EVERY_START)


@cache
def _starts(form: str, shape: tuple[tuple[str, int], ...], every: bool) -> list[dict]:
    bound, _ = _bound(form, shape)
    with cpu_target():
        seeds = CuteBlockScaledMmaHeuristic.get_seed_configs(
            bound.env, bound.host_function.device_ir
        )
        for seed in seeds if every else seeds[:1]:
            (plan,) = wrapper_plans(bound.to_code(seed))
            assert plan["format"] == "mxfp8"
    return [seed.config for seed in seeds]


def _schedule(seed: dict) -> tuple:
    return tuple(
        seed[key]
        for key in (
            "cute_scaled_cluster_m",
            "cute_scaled_tile_n",
            "cute_scaled_tile_k",
            "cute_scaled_stages",
            "cute_scaled_persistent",
        )
    )


# The shapes the search-start tests bind (the fixture's own otherwise).
_DENSE = (("m", 512), ("k", 1024), ("columns", 512))
_MANY = (("e", 4), ("m", 256), ("k", 3584), ("columns", 6144))
_CROWDED = (("e", 4), ("m", 2048), ("k", 3584), ("columns", 6144))
_ROUTED = (("e", 4), ("m", 256), ("k", 3072), ("columns", 3584), ("slots", 256))
_LONG = (("e", 4), ("m", 2048), ("k", 3072), ("columns", 3584), ("slots", 2048))
_DEEP = (("e", 4), ("m", 24576), ("k", 3072), ("columns", 3072), ("slots", 24576))


def _native(seeds: list[dict]) -> list[tuple]:
    return [(*_schedule(seed), seed.get("cute_scaled_retain_rhs")) for seed in seeds]


def test_search_starts_are_native_and_follow_the_binding() -> None:
    """The first start of a binding is the default without a search and
    compiles to the batched consumer; the others follow the bound extents
    (``test_every_search_start_reaches_the_consumer`` renders them)."""
    small = _seeds("plain")
    # 137 rows by 128 columns and two K steps: no wider tile, no deeper ring.
    # The row of workers divided by the batches' bounds follows the grids.
    assert [_schedule(seed) for seed in small] == [
        (1, 128, 128, 4, True),
        (1, 128, 256, 3, True),
        (1, 128, 128, 4, "balanced"),
        (1, 128, 128, 4, True),
    ]
    assert small[2] == small[0] | {"cute_scaled_persistent": "balanced"}
    assert small[-1] == small[0] | {"cute_scaled_retain_rhs": True}
    assert all(
        seed["cute_scaled_mma"] is True and seed["cute_scaled_prepare"] == "fused"
        for seed in small
    )
    bound, _ = _bound("plain")
    with cpu_target():
        # Without a search the kernel runs its first start, not the generic
        # lowering (which has no axis for the K groups of the scale gather).
        default = bound.config_spec.default_config()
        assert default.config["cute_scaled_mma"] is True
        (plan,) = wrapper_plans(bound.to_code(default))
        assert (plan["bn"], plan["bk"], plan["stages"]) == (128, 128, 4)
    # A dense result: the wider column tile first, then the deeper ring.
    wide = _seeds("plain", _DENSE)
    assert [_schedule(seed) for seed in wide[:5]] == [
        (1, 256, 128, 4, True),
        (1, 128, 128, 6, True),
        (1, 128, 128, 4, True),
        (1, 128, 256, 3, True),
        (2, 128, 256, 4, True),
    ]
    assert wide[-1] == wide[0] | {"cute_scaled_retain_rhs": True}
    # An FP32 result stages twice the bytes: one stage less at either tile.
    gated = _seeds("glu8", _DENSE)
    assert [_schedule(seed) for seed in gated[:3]] == [
        (1, 256, 128, 3, True),
        (1, 128, 128, 5, True),
        (1, 128, 128, 4, True),
    ]
    # Four balanced batches whose tiles one wave of workers can take: first
    # the 192-column tile whose idle workers leave, shared across the batch.
    wave = _seeds("plain", _MANY)
    assert [_schedule(seed) for seed in wave[:6]] == [
        (1, 192, 128, 4, "shared"),
        (1, 256, 128, 4, True),
        (1, 128, 128, 6, True),
        (1, 128, 128, 4, True),
        (1, 256, 128, 4, "shared"),
        (1, 128, 128, 4, "shared"),
    ]
    assert wave[0]["cute_scaled_idle_exit"] is True
    # More tiles than two waves of workers: the classic starts lead.
    crowded = _seeds("plain", _CROWDED)
    assert _schedule(crowded[0]) == (1, 256, 128, 4, True)
    # A right operand read along its leading axis: the dense starts at one
    # CTA per tile.
    turned = _seeds("leading", _DENSE)
    assert turned == [seed for seed in wide if seed["cute_scaled_cluster_m"] == 1]
    assert len(turned) == len(wide) - 1

    # Operands masked to a prefix of K blocks: one CTA per tile, and no K
    # tile wider than a block.
    masked = _seeds("k_prefix", _DENSE)
    assert _native(masked) == _native(
        [seed for seed in turned if seed["cute_scaled_tile_k"] == 128]
    )
    assert len(masked) == len(turned) - 1
    blocks = _seeds("k_block_256", _DENSE)
    assert _native(blocks) == _native(turned)
    # The row of workers divided by the batches' bounds: the deep ring on
    # narrow tiles, one accumulator, no route.
    (divided,) = (seed for seed in wide if seed["cute_scaled_persistent"] == "balanced")
    assert _schedule(divided)[:4] == (1, 128, 128, 6)
    assert divided.get("cute_scaled_accumulator_stages") != 2
    assert divided.get("cute_scaled_warp_route") is None
    for seeds in (turned, masked, blocks):
        assert [
            _schedule(seed)
            for seed in seeds
            if seed["cute_scaled_persistent"] == "balanced"
        ] == [(1, 128, 128, 6, "balanced")]
    # Two CTAs a 256-column tile are a start of deep slabs only
    # (``test_search_starts_of_deep_slabs_and_quantized_gates``).
    for seeds in (wide, turned, masked, crowded):
        assert not any(
            seed["cute_scaled_cluster_m"] == 2 and seed["cute_scaled_tile_n"] == 256
            for seed in seeds
        )
    # A broken proof gets no native start.
    args = batched_mxfp8_operands("cpu", "plain")
    with cpu_target():
        other = cpu_bind(_NARROW_INDICES, (*args[:6], "other_scale"))
        assert not CuteBlockScaledMmaHeuristic.is_eligible(
            other.env, other.host_function.device_ir
        )


def test_per_tile_loads_without_output_multipliers_need_a_warp_route() -> None:
    route = (("cute_scaled_warp_route", True),)
    per_tile = (("cute_scaled_reuse_row_scale", "tile"),)
    late = _plan("placed", route)
    early = _plan("placed", (*route, *per_tile))
    assert "row_multiplier_idx" not in late
    assert "row_scale_per_tile" not in late and "reuse_row_scale" not in early
    assert early == late | {"row_scale_per_tile": True}
    assert "row_scale_per_tile" not in _plan("placed", per_tile)
    _, args = _bound("placed")
    schema = _schema(early, _roles(early, args))
    _emit(early, schema)
    without_route = {k: v for k, v in early.items() if k != "warp_route"}
    with pytest.raises(exc.BackendUnsupported, match="per-tile loads"):
        _emit(without_route, schema)
    with pytest.raises(exc.BackendUnsupported, match="row-scale reuse"):
        _emit(without_route | {"reuse_row_scale": True}, schema)


@pytest.mark.slow
def test_warp_route_loads_can_precede_the_accumulator_wait(tmp_path: Path) -> None:
    route = (("cute_scaled_warp_route", True),)
    counts = set()
    for early in (False, True):
        options = (*route, ("cute_scaled_reuse_row_scale", "tile")) if early else route
        directory = tmp_path / ("early" if early else "late")
        directory.mkdir()
        ptx = _entry_ir(_plan("placed", options), "placed", (), ptx=directory)
        # The epilogue's persistent tile loop ends its setup at the first
        # TMEM read. Ignore the producer and MMA warps' loads and barriers.
        # (CuTe DSL 4.9.0 leaves the pragma off this loop. The text then starts
        # at an earlier one, with three waits of other warps.)
        prefix = ptx[: ptx.index("tcgen05.ld.sync.aligned")]
        epilogue = prefix[prefix.rindex('.pragma "nounroll";') :]
        route_load, owner_load = [
            m.start() for m in re.finditer(r"\bld\.global\.(?:b|s|u)32\s", epilogue)
        ]
        *others, wait = [
            m.start() for m in re.finditer(r"mbarrier\.try_wait\.parity", epilogue)
        ]
        counts.add(len(others))
        if early:
            assert route_load < owner_load < wait
        else:
            assert wait < route_load < owner_load
    assert counts in ({0}, {3})


def test_search_starts_of_placed_rows() -> None:
    """The starts of a row placement follow its rows and tiles: one route
    lookup per warp, the pool and the second accumulator where the
    placement is crowded, two CTAs a tile for deep slabs."""
    # Placed rows: narrow tiles, one route lookup per warp, the deep ring.
    placed = _seeds("placed")
    assert _schedule(placed[0]) == (1, 128, 128, 4, True)
    assert placed[0]["cute_scaled_warp_route"] is True
    assert placed[1] | {"cute_scaled_warp_route": True} == placed[0]
    assert placed[0] | {"cute_scaled_reuse_row_scale": "tile"} in placed
    assert not any(seed["cute_scaled_cluster_m"] == 2 for seed in placed)
    # With a deep K pipeline and one wave of column tiles the search
    # also overlaps the launch. The first seed stays the default.
    one_wave = _seeds("placed", (("e", 4), ("m", 128), ("k", 1024), ("columns", 3584)))
    (overlap,) = (seed for seed in one_wave if seed.get("cute_pdl"))
    assert _schedule(one_wave[0]) == (1, 128, 128, 6, True)
    assert one_wave[0]["cute_scaled_warp_route"] is True
    assert not one_wave[0].get("cute_pdl")
    assert _schedule(overlap) == (1, 128, 128, 5, True)
    assert overlap["cute_scaled_epilogue_teams"] == 2
    assert overlap["cute_scaled_warp_route"] is True
    assert overlap["cute_scaled_reuse_row_scale"] == "tile"
    assert overlap["cute_scaled_retain_rhs"] is True
    assert overlap["cute_compiler_pipeline"] == "opt2"
    routed = _seeds("placed", _ROUTED)
    assert not any(seed.get("cute_pdl") for seed in (*placed, *routed))
    assert [
        (*_schedule(seed), seed.get("cute_scaled_warp_route")) for seed in routed[:4]
    ] == [
        (1, 128, 128, 6, "shared", True),
        (1, 128, 128, 6, True, True),
        (1, 128, 128, 4, True, True),
        (1, 128, 128, 4, True, None),
    ]
    # A crowded placement drains through the second accumulator first: from
    # the pool, which follows the rows of a call, then under a fixed share.
    long = _seeds("placed", _LONG)
    assert _schedule(long[0]) == (1, 128, 128, 6, "pooled")
    assert long[0]["cute_scaled_accumulator_stages"] == 2
    assert long[1] == long[0] | {"cute_scaled_persistent": "shared"}
    assert long[2] | {"cute_scaled_accumulator_stages": 2} == long[1]
    assert not any(seed["cute_scaled_tile_n"] == 256 for seed in long)
    assert not any(seed["cute_scaled_persistent"] == "pooled" for seed in routed)
    # The row of workers divided by the batches' bounds: the deep ring on
    # narrow tiles and, with more tiles than workers (224 of the placement
    # that is not crowded), the second accumulator, which no fixed share of
    # that placement takes.
    for seeds in (routed, long):
        (divided,) = (
            seed for seed in seeds if seed["cute_scaled_persistent"] == "balanced"
        )
        assert _schedule(divided)[:4] == (1, 128, 128, 6)
        assert divided.get("cute_scaled_accumulator_stages") == 2
        assert divided.get("cute_scaled_warp_route") is True
    assert [
        seed["cute_scaled_persistent"]
        for seed in routed
        if seed.get("cute_scaled_accumulator_stages") == 2
    ] == ["balanced"]
    # A deep slab also takes 256-column tiles under both accumulators, on
    # two CTAs a tile with the ring their shared memory holds, then on one.
    deep = _seeds("placed", _DEEP)
    assert [
        (
            *_schedule(seed),
            seed["cute_scaled_accumulator_stages"],
            seed["cute_scaled_warp_route"],
        )
        for seed in deep[:3]
    ] == [
        (2, 256, 128, 6, "pooled", 2, True),
        (1, 256, 128, 4, "pooled", 2, True),
        (1, 128, 128, 6, "pooled", 2, True),
    ]
    assert deep[3] == deep[2] | {"cute_scaled_persistent": "shared"}
    # The first of them again on a grid per batch whose workers count a
    # column tile's row tiles first: rows that lie in runs by destination
    # then reach every destination in every wave. Not below the deep slabs.
    assert deep[4] == deep[0] | {
        "cute_scaled_persistent": True,
        "cute_scaled_rows_first": True,
    }
    assert [seed for seed in deep if seed.get("cute_scaled_rows_first")] == [deep[4]]
    assert not any(seed.get("cute_scaled_rows_first") for seed in (*long, *routed))
    # A placement whose right operand is read along its leading axis takes
    # the placement's starts as they are, the pool first (the default
    # without a search): before the pool read that operand, its pooled
    # starts were no configs of the form and a search began from the grids.
    for shape, placement in ((_LONG, long), (_DEEP, deep)):
        turned_placement = _seeds("leading_placed", shape)
        assert turned_placement == placement
        assert turned_placement[0]["cute_scaled_persistent"] == "pooled"


def test_search_starts_of_deep_slabs_and_quantized_gates() -> None:
    """Deep slabs start on two CTAs a 256-column tile under both
    accumulators; a gate quantized again starts from whole windows, with
    teams and, where crowded, the pool."""
    # A dense result of a deep slab: two CTAs a 256-column tile under both
    # accumulators and the deepest ring the pair's shared memory holds, also
    # for a right operand read along its leading axis and for a K prefix,
    # whose K extent is the slab's rows. An FP32 result stages twice the
    # bytes: one stage less.
    slab = ("e", 4), ("m", 24576), ("k", 3072), ("columns", 3072)
    reduced = ("e", 4), ("m", 3072), ("k", 24576), ("columns", 3072)
    for form, shape, stages in (
        ("plain", slab, 6),
        ("leading", slab, 6),
        ("k_prefix", reduced, 6),
        ("glu8", slab, 5),
    ):
        (pair,) = (
            seed
            for seed in _seeds(form, shape)
            if seed["cute_scaled_cluster_m"] == 2 and seed["cute_scaled_tile_n"] == 256
        )
        assert _schedule(pair) == (2, 256, 128, stages, True)
        assert pair["cute_scaled_accumulator_stages"] == 2
    # A gate quantized again: the column block holds whole windows; one wave
    # takes a team per chunk of its widest tile, a crowded batch the second
    # accumulator, and its ring has the shared memory nothing is staged in.
    quantized = _seeds("glu8_mx", _MANY)
    assert _schedule(quantized[0]) == (1, 192, 128, 5, "shared")
    assert quantized[0]["cute_scaled_epilogue_teams"] == 3
    assert quantized[0]["cute_scaled_idle_exit"] is True
    assert _schedule(quantized[1]) == (1, 128, 128, 6, True)
    assert quantized[1]["cute_scaled_accumulator_stages"] == 2
    assert quantized[1]["cute_scaled_epilogue_teams"] == 2
    assert all(seed["block_sizes"][-1] % 64 == 0 for seed in quantized)
    # A crowded batch starts from the pool, which follows the rows of a
    # call: two CTAs a 256-column tile under both accumulators, the second
    # accumulator alone, two CTAs a tile, a team per chunk; then the same
    # under a grid per batch and a fixed share.
    drained = _seeds("glu8_mx", _CROWDED)
    assert [
        (
            *_schedule(seed),
            seed["cute_scaled_accumulator_stages"],
            seed["cute_scaled_epilogue_teams"],
        )
        for seed in drained[:4]
    ] == [
        (2, 256, 128, 6, "pooled", 2, 2),
        (1, 128, 128, 6, "pooled", 2, 2),
        (2, 256, 128, 6, "pooled", 1, 4),
        (1, 192, 128, 5, "pooled", 1, 3),
    ]
    assert drained[4:6] == [quantized[1], quantized[0]]
    assert drained[1] == quantized[1] | {"cute_scaled_persistent": "pooled"}
    assert drained[6] == drained[0] | {"cute_scaled_persistent": True}
    assert drained[7] == quantized[2]
    assert _schedule(quantized[2]) == (2, 256, 128, 6, True)
    assert not any(
        seed["cute_scaled_cluster_m"] == 2
        and seed["cute_scaled_accumulator_stages"] == 2
        for seed in quantized
    )
    # Even if 192 divides N, the fixed column block only offers the
    # standard widths. Neither the window nor the row-share start may ask for it.
    shape = (("e", 4), ("m", 128), ("k", 1024), ("columns", 768))
    fixed = _seeds("glu8_mx_fixed", shape)
    assert fixed and all(s["cute_scaled_tile_n"] != 192 for s in fixed)
    narrow = _seeds("glu8_mx16", (("m", 137), ("k", 256), ("columns", 256)))
    assert _schedule(narrow[0]) == (1, 256, 128, 2, True)
    assert narrow[0]["cute_scaled_epilogue_teams"] == 4


@pytest.mark.slow
def test_every_search_start_reaches_the_consumer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Every start of every binding the three tests of the search starts
    read compiles to the batched consumer, not only the first of each."""
    monkeypatch.setattr(sys.modules[__name__], "_EVERY_START", True)
    test_search_starts_are_native_and_follow_the_binding()
    test_search_starts_of_placed_rows()
    test_search_starts_of_deep_slabs_and_quantized_gates()


def test_wrapper_proves_the_layout_of_every_operand() -> None:
    """The plan alone launches nothing: the wrapper checks the format's
    dtypes, dense strides, scale atoms, schedule and row bound again."""
    plan = _plan("plain")
    _, args = _bound("plain")
    roles = _roles(plan, args)
    _emit(plan, _schema(plan, roles))
    a, b, sa, sb = args[:4]
    for role, tensor in (
        # E2M1 pairs are the other format's payload.
        ("lhs", torch.empty(3, 137, 256, dtype=torch.uint8)),
        ("rhs", b.transpose(1, 2)),
        ("lhs", torch.empty(3, 2 * 137, 256, dtype=a.dtype)[:, ::2]),
        # One scale byte per row and group in whole atoms, nothing wider.
        ("lhs_scale", sa.view(torch.int32)),
        ("rhs_scale", sb[:, :-1]),
        ("row_prefix", torch.empty(4, dtype=torch.int32)),
    ):
        with pytest.raises(exc.BackendUnsupported):
            _emit(plan, _schema(plan, roles | {role: tensor}))
    for altered in (
        plan | {"fused": {"lhs": ("direct", 128), "rhs": ("direct", 128)}},
        plan | {"bk": 64},
        plan | {"stages": 7},
        plan | {"bk": 256, "stages": 4},
        plan | {"prepare": "tiled"},
        plan | {"scale_fold_threads": 128},
        plan | {"row_prefix_indices": (0, 1)},
        plan | {"row_multiplier_idx": 9},
        plan | {"k": 250},
        {key: value for key, value in plan.items() if key != "row_prefix_idx"},
    ):
        with pytest.raises(exc.BackendUnsupported):
            _emit(altered, _schema(plan, roles))


def test_scale_atoms_and_reference_agree_with_the_gathered_bytes() -> None:
    """The fixture's atom placement is the layout the kernel's gather reads,
    and its FP64 reference decodes E8M0 exponents per 32 K elements."""
    torch.manual_seed(0)
    natural = torch.randint(120, 135, (2, 137, 8), dtype=torch.uint8)
    atoms = place_scales(natural)
    assert atoms.shape == (2, atom_bytes(137, 8))
    row, group = 131, 5
    offset = (row // 128 * 2 + group // 4) * 512 + row % 32 * 16
    offset += row % 128 // 32 * 4 + group % 4
    assert atoms[1, offset] == natural[1, row, group]
    assert int((atoms != 0).sum()) == natural.numel()
    a = torch.tensor([[[1.0, -2.0] * 16]]).to(torch.float8_e4m3fn)
    b = torch.tensor([[[0.5, 3.0] * 16]]).to(torch.float8_e4m3fn)
    scale = torch.tensor([[[128]]], dtype=torch.uint8)
    product = reference_product(a, b, scale, scale - 2)
    assert product.item() == 16 * (0.5 - 6.0) * 2.0 * 0.5
    # Code 255 is the format's NaN, not 2 ** 128.
    assert reference_product(a, b, scale, scale + 127).isnan().all()


# A list of kernels, not a product of forms and schedules: a form of the
# consumer and, behind the slash, the schedule it is traced under (a worker
# policy, "pair" for two CTAs a tile, "overlap" for two accumulators that
# share columns, "rows" for the row tiles first). The docstring names the
# path of the template each one adds to the traces.
@pytest.mark.slow
@pytest.mark.parametrize(
    "form",
    [
        "glu8",
        "placed",
        "leading",
        "leading_placed",
        "k_prefix",
        "k_prefix_leading",
        "plain/balanced",
        "leading_placed/balanced",
        "k_prefix/balanced",
        "leading/pooled",
        "leading_placed/pooled",
        "leading/pair",
        "leading_placed/pair",
        "k_prefix/pair",
        "k_prefix_leading/pair",
        "plain/overlap",
        "leading_placed/overlap",
        "k_prefix/overlap",
        "k_prefix_leading/pair+overlap",
        "flat",
        "flat_leading/pair+overlap",
        "clamped_mx",
        "bounded_mx",
        "placed/rows",
        "leading_placed/rows+pair",
        "k_prefix/rows",
    ],
)
def test_entry_traces_for_the_device(
    form: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Trace the consumer's kernel for SM103 without a device: the FP32 gate
    store, a placement without multipliers, a right operand read along its
    leading axis, a K tile count read from the device, workers that divide
    the batches by their bounds, two CTAs a tile of each of these forms,
    two accumulators that share columns, rows stored behind a device
    offset and a gate quantized again are the format's own paths. The two
    programs replay every gate operator; the plain placement, the second
    program and the leading right operand (dense and placed) walk one pool
    of workers.

    Rows behind a device offset store through addresses the launch reads:
    the trace checks every packet, and every element of a tail, against the
    elements of the flat destination, and no other form traces that check.
    (The compiled module holds only the device's code, so the trace's own
    calls are the evidence here; the device cases launch origins that put
    rows in front of the destination and behind it.)"""
    checked = []
    inside = block_scaled_runtime.flat_store_inside

    def recording(address: object, count: int, elements: object) -> object:
        checked.append((count, elements))
        return inside(address, count, elements)

    monkeypatch.setattr(block_scaled_runtime, "flat_store_inside", recording)
    form, _, schedule = form.partition("/")
    overrides = (("cute_scaled_persistent", schedule),) if schedule else ()
    shape: tuple[tuple[str, int], ...] = ()
    if schedule == "pair":
        overrides, shape = PAIR, K_SHAPE
    elif schedule == "overlap":
        overrides, shape = OVERLAP, K_SHAPE
    elif schedule == "pair+overlap":
        overrides, shape = (*PAIR, *OVERLAP), K_SHAPE
    elif schedule == "rows":
        # A grid of workers for every batch, counting the row tiles first.
        overrides = ROWS
    elif schedule == "rows+pair":
        overrides, shape = (*ROWS, *PAIR), K_SHAPE
    if form in MX_WINDOWS:
        overrides = (*overrides, *_WHOLE_WINDOWS)
    if not schedule and form in ("placed", "bounded_mx"):
        overrides = (*overrides, ("cute_scaled_persistent", "pooled"))
    plan = _plan(form, overrides, shape)
    assert plan["cluster_m"] == (2 if "pair" in schedule else 1)
    assert plan.get("rows_first", False) is ("rows" in schedule)
    assert plan.get("accumulator_stages", 1) == (2 if "overlap" in schedule else 1)
    assert "tcgen05" in _entry_ir(plan, form, shape)
    elements = batched_mxfp8_operands("cpu", form, **dict(shape))[4].numel()
    assert set(checked) == (
        {(8, elements), (1, elements)} if "row_base_idx" in plan else set()
    )


@pytest.mark.slow
def test_batched_pdl_waits_before_the_worker_scan(tmp_path: Path) -> None:
    """All threads read M and K prefixes before the TMA warp starts its work.
    A successor can safely allocate its own TMEM only after this CTA owns its
    columns."""
    plan = _plan(
        "k_prefix",
        (("cute_scaled_persistent", "balanced"), ("cute_pdl", True)),
        K_SHAPE,
    )
    ptx = _entry_ir(plan, "k_prefix", K_SHAPE, ptx=tmp_path)
    wait = "griddepcontrol.wait"
    release = "griddepcontrol.launch_dependents"
    assert ptx.count(wait) == ptx.count(release) == 1
    assert (
        ptx.index(wait)
        < ptx.index("ld.global")
        < ptx.index("tcgen05.alloc")
        < ptx.index(release)
        < ptx.index("cp.async.bulk.tensor")
    )


@pytest.mark.slow
def test_an_fp32_gate_off_16_bytes_is_stored_by_element(tmp_path: Path) -> None:
    """The halves of a packet of FP32 gate products leave as 16-byte vectors
    where the destination's pointer is on 16 bytes, and as single elements
    where it is not (the launch takes the pointer's alignment from the
    destination's address): in the PTX of the kernel for SM103, four packets
    a thread are eight vector stores under the one and 32 four-byte stores
    and no vector store under the other. They are the kernel's only stores
    to global memory."""
    plan = _plan("glu8")
    stores = {}
    for align in (16, 4):
        directory = tmp_path / str(align)
        directory.mkdir()
        ptx = _entry_ir(plan, "glu8", (), align, directory)
        stores[align] = Counter(re.findall(r"st\.global[.\w]*", ptx))
    assert stores[16] == {"st.global.v4.b32": 8}
    assert stores[4] == {"st.global.b32": 32}


def _entry_ir(
    plan: dict[str, object],
    form: str,
    shape: tuple[tuple[str, int], ...],
    out_align: int = 16,
    ptx: Path | None = None,
    *,
    args: tuple | None = None,
) -> str:
    """The IR of the plan's kernel, traced for SM103 without a device, its
    destination's pointer at ``out_align`` bytes (the launch takes that from
    the destination's address) and every other tensor's at 16. With a
    directory ``ptx``, the PTX of the kernel instead, dumped there."""
    cutlass = pytest.importorskip("cutlass")
    cute = pytest.importorskip("cutlass.cute")
    dsl = pytest.importorskip("cutlass.cutlass_dsl")
    driver = pytest.importorskip("cuda.bindings.driver")
    if args is None:
        _, args = _bound(form, shape)
    roles = _roles(plan, args)
    roles["workspace"] = torch.empty(1, dtype=torch.uint8)
    dtypes = {
        torch.bfloat16: cutlass.BFloat16,
        torch.float32: cutlass.Float32,
        torch.uint8: cutlass.Uint8,
        torch.int32: cutlass.Int32,
        torch.int64: cutlass.Int64,
        torch.float8_e4m3fn: cutlass.Float8E4M3FN,
    }

    def fake(tensor: torch.Tensor, align: int = 16) -> object:
        return cute.runtime.make_fake_tensor(
            dtypes[tensor.dtype],
            tuple(tensor.shape),
            tuple(tensor.stride()),
            assumed_align=align,
        )

    order = ["lhs", "rhs", "lhs_scale", "rhs_scale", "workspace"]
    operands = [fake(roles[role]) for role in order]
    operands.append(fake(roles["out"], out_align))
    operands += [cutlass.Float32(1.0), driver.CUstream(0), fake(roles["row_prefix"])]
    if form in ("placed", "leading_placed"):
        operands += [
            fake(roles[role]) for role in ("route_index", "inverse_owner", "other_out")
        ]
    if form in MX_WINDOWS:
        operands.append(fake(roles["window_codes"]))
    if "k_prefix_idx" in plan:
        operands.append(fake(roles["k_prefix"]))
    if "row_base_idx" in plan:
        operands.append(fake(roles["row_base"]))
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("CUTE_DSL_ARCH", "sm_103a")
        # The DSL read CUTE_DSL_ARCH when it was imported: set afterwards, the
        # variable leaves the architecture to a getter that asks the CUDA
        # driver, over a minute without a device on a busy machine.  Set the
        # getter's backing field as well.
        patch.setattr(dsl.CuTeDSL._get_dsl().envar, "_arch", "sm_103a")
        if ptx is not None:
            return cute.compile(
                make_block_scaled_entry(plan),
                *operands,
                options=f"--dump-dir {ptx} --keep-ptx",
            ).__ptx__
        compiled = cute.compile(
            make_block_scaled_entry(plan), *operands, no_jit_engine=True, no_cache=True
        )
    return str(compiled.ir_module)


def test_initial_operand_probes_require_a_nonempty_k_prefix(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Trace both first-stage probes and compare their guard to the actual K loop bound."""
    pipeline = pytest.importorskip("cutlass.pipeline")
    ir = pytest.importorskip("cutlass._mlir.ir")
    arith = pytest.importorskip("cutlass._mlir.dialects.arith")
    scf = pytest.importorskip("cutlass._mlir.dialects.scf")
    probes = ("producer_try_acquire", "consumer_try_wait")
    verified = set()

    def check(probe: Callable[..., object]) -> Callable[..., object]:
        k_count = None

        def traced(*args: object, **kwargs: object) -> object:
            nonlocal k_count
            block = ir.InsertionPoint.current.block
            guard = block.owner.opview
            assert isinstance(guard, scf.IfOp) and block == guard.then_block
            condition = guard.condition.owner.opview
            assert isinstance(condition, arith.CmpIOp)
            if condition.predicate.value == int(arith.CmpIPredicate.sgt):
                zero = condition.rhs.owner.opview
                assert isinstance(zero, arith.ConstantOp) and zero.value.value == 0
                k_count = ir.Value(condition.lhs)
            else:
                # The lookahead probe is inside the loop that uses these stages.
                assert condition.predicate.value == int(arith.CmpIPredicate.slt)
                loop = guard.parent.opview
                assert isinstance(loop, scf.ForOp)
                assert ir.Value(loop.upperBound) == k_count == ir.Value(condition.rhs)
                verified.add(probe.__name__)
            return probe(*args, **kwargs)

        return traced

    cls = pipeline.PipelineTmaUmma
    for name in probes:
        monkeypatch.setattr(cls, name, check(getattr(cls, name)))
    _entry_ir(_plan("k_prefix", (), K_SHAPE), "k_prefix", K_SHAPE)
    assert verified == set(probes)


@pytest.mark.slow
def test_row_share_sign_extends_int32_offsets(monkeypatch: pytest.MonkeyPatch) -> None:
    """For [-1, 0, 3] a zero extension reverses both half-share decisions."""
    arith = pytest.importorskip("cutlass._mlir.dialects.arith")
    _, args = _bound("plain")
    narrow = (*args[:5], torch.empty_like(args[5], dtype=torch.int32), *args[6:])
    with cpu_target():
        bound = cpu_bind(_NARROW_INDICES, narrow)
        (plan,) = wrapper_plans(
            bound.to_code(batched_mxfp8_config(cute_scaled_retain_rhs=2))
        )

    retain = block_scaled_runtime._retain_batch_weights
    seen = []

    def check(*values: Any) -> object:
        for offset in values[:4]:
            seen.append(isinstance(offset.ir_value().owner.opview, arith.ExtSIOp))
        return retain(*values)

    monkeypatch.setattr(block_scaled_runtime, "_retain_batch_weights", check)
    _entry_ir(plan, "plain", (), args=narrow)
    assert seen == [True] * 4


@pytest.mark.slow
@pytest.mark.parametrize(
    ("value", "policies"),
    [
        (False, []),
        (True, ["l2_policy_evict_last"]),
        (RHS_STREAM, ["l2_policy_evict_first"]),
        (2, ["l2_policy_evict_last", "l2_policy_evict_first"]),
    ],
)
def test_the_weight_loads_carry_the_chosen_cache_policy(
    value: bool | str | int, policies: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The trace builds no hint by default, one for a fixed policy and
    both for a row share. Observe the constructors during tracing because
    the compiled module only holds the device code.
    """
    created = []

    def recording(name: str, real: Callable[[], object]) -> Callable[[], object]:
        def create() -> object:
            created.append(name)
            return real()

        return create

    for name, real in (
        ("l2_policy_evict_last", block_scaled_runtime.l2_policy_evict_last),
        ("l2_policy_evict_first", block_scaled_runtime.l2_policy_evict_first),
    ):
        monkeypatch.setattr(block_scaled_runtime, name, recording(name, real))
    overrides = (("cute_scaled_retain_rhs", value),) if value else ()
    plan = _plan("plain", overrides)
    assert plan.get("retain_rhs", False) == (False if value == RHS_STREAM else value)
    assert plan.get("stream_rhs", False) is (value == RHS_STREAM)
    assert "tcgen05" in _entry_ir(plan, "plain", ())
    assert created == policies
