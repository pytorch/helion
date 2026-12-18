"""Two finite, independently owned output matrices for an ordinary scaled MMA."""

from __future__ import annotations

import inspect
from unittest.mock import patch

from cuda.bindings import driver as cuda
from cutlass.cutlass_dsl import CuTeDSL
import pytest
import torch

import helion
from helion import Config
from helion import exc
from helion._compiler.cute import block_scaled_runtime
from helion._compiler.cute.autotune.heuristics.cute_block_scaled import (
    CuteBlockScaledMmaHeuristic,
)
from helion._compiler.cute.block_scaled_prepare import make_block_scaled_entry
from helion._compiler.cute.block_scaled_runtime import _route_witness_lane
from helion._compiler.cute.block_scaled_runtime import _route_witness_row
from helion._compiler.cute.target_facts import GB300
from helion._testing import cpu_render_target
from helion._testing import default_cute_mma_support
from helion._testing.cute_batched_block_scaled import batched_config
from helion._testing.cute_batched_block_scaled import batched_contraction
from helion._testing.cute_batched_block_scaled import batched_operands
from helion._testing.cute_batched_block_scaled import earlier_starts
from helion._testing.cute_batched_block_scaled import placed_operands
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import cpu_target
from helion._testing.cute_dense_tcgen05 import wrapper_plans
from helion._testing.cute_recurrence_host import compile_host_offline
from helion.runtime.cute import launcher
from helion.runtime.cute.host_wrappers.mma_dag import MmaDagAliasGuard
from helion.runtime.cute.launch_descriptor import _alias_plan
from helion.runtime.cute.sass_check import _cubin_blobs

pytestmark = pytest.mark.cpu_only


def test_bounded_writes_share_workers_without_changing_the_owners() -> None:
    with cpu_target():
        bound = cpu_bind(batched_contraction, placed_operands("cpu"))
        bound.config_spec.num_sm = 2
        seeds = earlier_starts(
            CuteBlockScaledMmaHeuristic.get_seed_configs(
                bound.env, bound.host_function.device_ir
            )
        )
        *starts, routed, doubled = seeds
        assert [
            (seed.config["cute_scaled_persistent"], seed.config["cute_scaled_prepare"])
            for seed in starts
        ] == [
            (True, "fused"),
            ("shared", "fused"),
            (True, "fused_active"),
            ("shared", "fused_active"),
        ]
        (per_expert,), (shared,), (per_active,), (shared_active,) = [
            wrapper_plans(bound.to_code(seed)) for seed in starts
        ]
        assert routed.config == starts[-1].config | {"cute_scaled_warp_route": True}
        (warp,) = wrapper_plans(bound.to_code(routed))
        assert warp == shared_active | {"warp_route": True}
        # The shared worker of a product has a successor tile: one start
        # contracts it under the placing epilogue of the last.
        assert doubled.config == routed.config | {"cute_scaled_accumulator_stages": 2}
        (two,) = wrapper_plans(bound.to_code(doubled))
        assert two == warp | {"accumulator_stages": 2}
        assert "cute_scaled_warp_route" in {
            k for k, _, _ in bound.config_spec.flat_key_layout()
        }
    assert per_expert["num_sm"] == 2 and shared == per_expert | {"num_sm": 1}
    assert per_active == per_expert | {"scale_fold_threads": per_expert["bk"]}
    assert shared_active == shared | {"scale_fold_threads": shared["bk"]}
    assert shared["row_placement_slots"] == 139


def test_row_scale_per_tile_is_a_reuse_value() -> None:
    """``cute_scaled_reuse_row_scale='tile'`` plans the reuse plus one field:
    a lane that owns a row loads the two multipliers (and a placement's
    route) once per tile, ahead of the accumulator, so no global load follows
    the tile's stores in the chunk loop. Legal wherever the reuse is; True
    keeps the per-chunk loads."""
    key = "cute_scaled_reuse_row_scale"
    with cpu_target():
        bound = cpu_bind(batched_contraction, placed_operands("cpu"))
        generation = bound.config_spec.create_config_generation()
        (index,) = generation._key_to_flat_indices[key][0]
        assert generation.flat_spec[index].choices == (False, True, "tile")
        base = batched_config().config | {
            "cute_scaled_epilogue_n": 32,
            "cute_scaled_warp_route": True,
        }
        (chunk,) = wrapper_plans(bound.to_code(Config.from_dict(base | {key: True})))
        (tile,) = wrapper_plans(bound.to_code(Config.from_dict(base | {key: "tile"})))
        assert "row_scale_per_tile" not in chunk
        assert tile == chunk | {"row_scale_per_tile": True}
        entry = inspect.unwrap(make_block_scaled_entry(tile))
        consumer = entry.__globals__["_consumer"]
        assert consumer.row_scale_per_tile is True and consumer.reuse_row_scale
        # Without the native contraction there is no row to own.
        off = batched_config().config | {key: "tile", "cute_scaled_mma": False}
        with pytest.raises(exc.InvalidConfig, match="row-scale reuse requires"):
            bound.config_spec.normalize(dict(off))
    stage = inspect.getsource(block_scaled_runtime.Sm100BlockScaledGemm)
    wait = stage.index("tile_post = tile_scales[1][0]")
    assert stage.index("c_pipe.consumer_wait(cstate)", wait) < stage.index(
        "current_acc = cute.make_tensor", wait
    )
    assert "rounded = (regs.load() * tile_factor) * tile_post" in stage


def test_dense_batched_output_has_no_warp_route_coordinate() -> None:
    with cpu_target():
        bound = cpu_bind(batched_contraction, (*batched_operands("cpu"), "plain"))
        assert "cute_scaled_warp_route" not in {
            key for key, _, _ in bound.config_spec.flat_key_layout()
        }
        config = batched_config()
        config.config["cute_scaled_warp_route"] = True
        with pytest.raises(
            (exc.InvalidConfig, exc.BackendUnsupported),
            match="warp route sharing requires a batched NVFP4 row placement",
        ):
            bound.to_code(config)


def test_cooperative_typed_panel_retains_pair_only_with_legal_geometry() -> None:
    with cpu_target():
        args = placed_operands("cpu", m=512, groups=112, columns=512)
        bound = cpu_bind(batched_contraction, args)
        spec = bound.config_spec
        spec.num_sm = 16
        assert spec.cute_scaled_owned_rows
        assert spec.cute_scaled_owned_row_extents == (512, 512, 1792)
        seeds = CuteBlockScaledMmaHeuristic.get_seed_configs(
            bound.env, bound.host_function.device_ir
        )
        pair, reuse, tile = (s for s in seeds if s.config["cute_scaled_cluster_m"] == 2)
        assert reuse.config == pair.config | {"cute_scaled_reuse_row_scale": True}
        # The pair of the single-wave starts: one pool of workers for the
        # products, routes and multipliers loaded once per tile, retained
        # weights, idle workers exiting, and each CTA's rows drained in the
        # placement's 64-column chunks on the two teams their registers allow
        # (whose staged chunks take a stage of the ring), from two
        # accumulators that share the scales' columns.
        assert tile.config == reuse.config | {
            "cute_scaled_persistent": "pooled",
            "cute_scaled_reuse_row_scale": "tile",
            "cute_scaled_retain_rhs": True,
            "cute_scaled_idle_exit": True,
            "cute_scaled_epilogue_teams": 2,
            "cute_scaled_stages": 4,
            "cute_scaled_accumulator_stages": 2,
        }
        (tile_plan,) = wrapper_plans(bound.to_code(tile))
        assert tile_plan["cluster_m"] == 2 and tile_plan["row_scale_per_tile"]
        assert (tile_plan["epilogue_n"], tile_plan["epilogue_teams"]) == (64, 2)
        assert tile_plan["accumulator_stages"] == 2
        assert (
            pair.config["cute_scaled_warp_route"]
            and pair.config["cute_scaled_tile_n"] == 256
        )
        for fix in (False, True):
            selected = dict(pair.config)
            spec.normalize(selected, _fix_invalid=fix)
            assert selected["cute_scaled_cluster_m"] == 2
        (plan,) = wrapper_plans(bound.to_code(pair))
        assert (
            plan["bn"],
            plan["bk"],
            plan["stages"],
            plan["cluster_m"],
            plan["warp_route"],
        ) == (256, 256, 5, 2, True)
        assert (
            plan["row_placement_slots"] == 139
            and plan["out_idx"] != plan["other_out_idx"]
        )
        generation = spec.create_config_generation()
        (reused,) = wrapper_plans(
            bound.to_code(generation.unflatten(generation.flatten(reuse)))
        )
        assert reused == plan | {"reuse_row_scale": True}
        # Four workers cannot place a whole cluster on each of three products.
        spec.num_sm = 4
        assert not any(
            seed.config.get("cute_scaled_reuse_row_scale")
            for seed in earlier_starts(
                CuteBlockScaledMmaHeuristic.get_seed_configs(
                    bound.env, bound.host_function.device_ir
                )
            )
        )
        spec.num_sm = 16
        # Each CTA of a pair places its own 128 rows: the pair's other tiles
        # and the unshared route keep the two CTAs.
        for other in (
            {"cute_scaled_warp_route": False},
            {"cute_scaled_tile_n": 128},
            {"cute_scaled_tile_k": 128},
            {"cute_scaled_tile_n": 128, "cute_scaled_tile_k": 128},
            {"cute_scaled_tile_n": 128, "cute_scaled_warp_route": False},
        ):
            config = pair.config | other
            (paired,) = wrapper_plans(bound.to_code(type(pair).from_dict(config)))
            assert (paired["cluster_m"], paired["bn"], paired["bk"]) == (
                2,
                config["cute_scaled_tile_n"],
                config["cute_scaled_tile_k"],
            )
            assert paired.get("warp_route", False) is config["cute_scaled_warp_route"]
            assert paired["row_placement_slots"] == 139
            repaired = dict(config)
            spec.normalize(repaired, _fix_invalid=True)
            assert repaired["cute_scaled_cluster_m"] == 2
        for wrong, failure, reason in (
            (
                {"cute_scaled_stages": 6},
                exc.InvalidConfig,
                "NVFP4 rings deeper than five stages require",
            ),
            # The schedule has the tiles: the error names the rest of it too.
            (
                {"cute_pdl": True},
                exc.InvalidConfig,
                "warp route sharing requires .* complete tile pairs .* no cute_pdl",
            ),
            (
                {"cute_scaled_persistent": False},
                exc.InvalidConfig,
                "warp route sharing requires .* a persistent schedule",
            ),
            # Without the route the plan declines: it names what the batch
            # lacks, and nothing of the pair's tiles, which the config has.
            (
                {"cute_scaled_warp_route": False, "cute_pdl": True},
                exc.BackendUnsupported,
                "(?m)proof declined: a batched [^;]* launch under cute_pdl$",
            ),
            (
                {"cute_scaled_warp_route": False, "cute_scaled_persistent": False},
                exc.BackendUnsupported,
                r"(?m)proof declined: a batched [^;]* 'shared' or 'pooled'\)$",
            ),
        ):
            with pytest.raises(failure, match=reason):
                bound.to_code(type(pair).from_dict(pair.config | wrong))
        odd = cpu_bind(
            batched_contraction, placed_operands("cpu", m=384, groups=112, columns=512)
        )
        odd.config_spec.num_sm = 16
        assert odd.config_spec.cute_scaled_owned_row_extents == (384, 512, 1792)
        with pytest.raises(
            (exc.InvalidConfig, exc.BackendUnsupported),
            match="warp route sharing requires .* M a multiple of 256",
        ):
            odd.to_code(pair)


def test_two_ctas_place_the_tile_the_config_asks_for() -> None:
    """Whether two CTAs can place a tile's rows depends on the tile the
    config asks for and the placement's extents, not on 256-by-256 tiles:
    256 rows of 128 columns and K elements hold a pair of 128-wide tiles and
    no 256-wide one."""
    with cpu_target():
        bound = cpu_bind(batched_contraction, placed_operands("cpu", m=256))
        spec = bound.config_spec
        spec.num_sm = 2
        assert spec.cute_scaled_owned_row_extents == (256, 128, 128)
        pair = batched_config().config | {
            "cute_scaled_cluster_m": 2,
            "cute_scaled_warp_route": True,
        }
        (plan,) = wrapper_plans(bound.to_code(Config.from_dict(pair)))
        assert (plan["cluster_m"], plan["bn"], plan["bk"]) == (2, 128, 128)
        assert plan["warp_route"] is True
        # A search keeps that pair, and takes a tile whose pairs the extents
        # do not hold down to one CTA; the explicit request is refused.
        kept = dict(pair)
        spec.normalize(kept, _fix_invalid=True)
        assert kept["cute_scaled_cluster_m"] == 2
        assert kept["cute_scaled_warp_route"] is True
        wide = pair | {"cute_scaled_tile_n": 256}
        repaired = dict(wide)
        spec.normalize(repaired, _fix_invalid=True)
        assert repaired["cute_scaled_cluster_m"] == 1
        with pytest.raises(exc.InvalidConfig, match="M a multiple of 256"):
            spec.normalize(dict(wide))


# The shared program under dynamic shapes: its row placement is proved
# where the row count of the owner tag and the slot count are literals.
_dynamic_contraction = helion.kernel(
    batched_contraction.fn, backend="cute", static_shapes=False, autotune_effort="none"
)


def test_two_ctas_place_rows_of_a_binding_with_dynamic_shapes() -> None:
    """The extents that decide a pair are the binding's under the key of its
    input metadata, and a binding with dynamic shapes has them as a
    static-shape one does: the 128-wide pair of the test above is planned,
    kept by a search and accepted as an explicit request, and a tile whose
    pairs the extents do not hold is refused by name."""
    operands = placed_operands("cpu", m=256)
    slots = operands[4].size(0)
    with cpu_target():
        bound = cpu_bind(_dynamic_contraction, (*operands, 256, slots))
        spec = bound.config_spec
        spec.num_sm = 2
        assert spec.cute_scaled_owned_rows
        assert spec.cute_scaled_owned_row_extents == (256, 128, 128)
        pair = batched_config().config | {
            "cute_scaled_cluster_m": 2,
            "cute_scaled_warp_route": True,
        }
        spec.normalize(dict(pair))
        kept = dict(pair)
        spec.normalize(kept, _fix_invalid=True)
        assert kept["cute_scaled_cluster_m"] == 2
        assert kept["cute_scaled_warp_route"] is True
        (plan,) = wrapper_plans(bound.to_code(Config.from_dict(pair)))
        assert (plan["cluster_m"], plan["bn"], plan["bk"]) == (2, 128, 128)
        assert plan["warp_route"] is True
        with pytest.raises(exc.InvalidConfig, match="M a multiple of 256"):
            spec.normalize(pair | {"cute_scaled_tile_n": 256})


@pytest.mark.parametrize("static", [True, False])
def test_a_placement_whose_batch_count_is_a_device_value_binds(static: bool) -> None:
    """A grid bound that is a device value leaves its block without a size:
    the placement has no extents to pair tiles on, and the kernel binds,
    renders on the generic contraction and has the consumer decline by
    name."""
    operands = placed_operands("cpu", m=256)
    slots = operands[4].size(0)
    kernel = batched_contraction if static else _dynamic_contraction
    with cpu_target():
        bound = cpu_bind(kernel, (*operands, 256, slots, torch.tensor(3)))
        assert bound.config_spec.cute_scaled_owned_row_extents is None
        config = batched_config()
        bound.to_code(Config.from_dict(config.config | {"cute_scaled_mma": False}))
        with pytest.raises(
            exc.BackendUnsupported, match="block-scaled contraction proof declined"
        ):
            bound.to_code(config)


def test_search_repairs_pipeline_only_for_two_proved_native_destinations() -> None:
    with cpu_target():
        bound = cpu_bind(
            batched_contraction, placed_operands("cpu", groups=16, columns=256)
        )
        spec = bound.config_spec
        assert spec.cute_scaled_owned_rows
        original = batched_config().config | {
            "cute_scaled_prepare": "linear",
            "cute_scaled_persistent": False,
            "cute_scaled_cluster_m": 2,
            "cute_scaled_tile_n": 256,
            "cute_scaled_tile_k": 256,
            "cute_scaled_stages": 5,
            "cute_pdl": True,
        }
        changed = dict(original)
        spec.normalize(changed, _fix_invalid=True)
        assert changed["cute_scaled_prepare"] == "fused"
        assert changed["cute_scaled_persistent"] is True
        assert changed["cute_scaled_cluster_m"] == 1
        assert changed["cute_scaled_stages"] == 3
        # The repaired product now has one CTA per tile, so it can keep PDL.
        assert changed["cute_pdl"] is True
        (plan,) = wrapper_plans(bound.to_code(Config.from_dict(changed)))
        assert plan["pdl"] is True and plan["cluster_m"] == 1
        assert changed["block_sizes"] == original["block_sizes"]
        assert changed["cute_scaled_tile_n"] == changed["cute_scaled_tile_k"] == 256
        # A placed pair cannot use PDL. When repair keeps PDL on one
        # CTA, the second accumulator is still legal.
        overlap = batched_config().config | {
            "cute_pdl": True,
            "cute_scaled_cluster_m": 2,
            "cute_scaled_accumulator_stages": 2,
        }
        spec.normalize(overlap, _fix_invalid=True)
        (single,) = wrapper_plans(bound.to_code(Config.from_dict(overlap)))
        assert single["pdl"] and single["cluster_m"] == 1
        assert single["accumulator_stages"] == 2

        # Explicit requests and non-native paths are never silently rewritten.
        strict = dict(original)
        spec.normalize(strict)
        generic = original | {"cute_scaled_mma": False}
        spec.normalize(generic, _fix_invalid=True)
        for key in (
            "cute_scaled_prepare",
            "cute_scaled_persistent",
            "cute_scaled_cluster_m",
            "cute_scaled_stages",
            "cute_pdl",
        ):
            assert strict[key] == generic[key] == original[key]
        valid = batched_config().config | {
            "cute_scaled_prepare": "fused_active",
            "cute_scaled_persistent": "shared",
            "cute_scaled_warp_route": True,
            "cute_scaled_reuse_row_scale": True,
        }
        spec.normalize(valid)
        repaired = dict(valid)
        spec.normalize(repaired, _fix_invalid=True)
        assert repaired == valid

    with cpu_target():
        # The same two tables and outputs, with the wrong inverse check.
        bad = cpu_bind(batched_contraction, placed_operands("cpu", "opposite_owner"))
        assert not bad.config_spec.cute_scaled_owned_rows
        prior = dict(original)
        bad.config_spec.normalize(prior, _fix_invalid=True)
        assert (
            prior["cute_scaled_cluster_m"] == 2
            and prior["cute_scaled_prepare"] == "linear"
        )


def test_bounded_scatter_proves_both_writes_and_checks_changed_addresses() -> None:
    args = placed_operands("cpu")
    with cpu_target():
        code = cpu_bind(batched_contraction, args).to_code(batched_config())
    (plan,) = wrapper_plans(code)
    assert plan["row_placement_slots"] == 139
    alias = _alias_plan([plan])
    assert alias is not None
    roles = alias["tensor_names"]
    assert {
        name for name, flag in zip(roles, alias["stored"], strict=True) if flag
    } == {"out", "other_out"}
    keys = {
        "lhs": 0,
        "rhs": 1,
        "lhs_scale": 2,
        "rhs_scale": 3,
        "out": 4,
        "row_multiplier": 5,
        "post_multiplier": 6,
        "row_prefix": 7,
        "route_index": 9,
        "inverse_owner": 10,
        "other_out": 11,
    }
    physical = [None] * (max(alias["tensor_idx"]) + 1)
    for name, idx in zip(roles, alias["tensor_idx"], strict=True):
        physical[idx] = args[keys[name]]
    guard = MmaDagAliasGuard(alias, tuple(physical))
    guard.check(tuple(physical))
    for sink in ("out", "other_out"):
        for other in (
            "out",
            "other_out",
            "inverse_owner",
            "route_index",
            "row_multiplier",
            "rhs",
        ):
            if other == sink:
                continue
            bad = list(physical)
            i = plan[sink + "_idx"]
            # A different Storage object can refer to an interior byte address.
            bad[plan[other + "_idx"]] = torch.from_dlpack(physical[i].flatten()[1:])
            with pytest.raises(
                exc.BackendUnsupported,
                match="block-scaled contraction arguments .* alias",
            ):
                guard.check(tuple(bad))


@pytest.mark.parametrize(
    "form", ["missing_inverse", "opposite_owner", "shift_tag", "float_divisor"]
)
def test_unproved_ownership_declines(form: str) -> None:
    with cpu_target(), pytest.raises(exc.BackendUnsupported, match="proof declined"):
        cpu_bind(batched_contraction, placed_operands("cpu", form)).to_code(
            batched_config()
        )


@pytest.mark.parametrize("width", [32, 64])
def test_warp_placement_agrees_with_every_independent_packet(width: int) -> None:
    """All lanes, including inactive rows, supply exactly one mutable, checked route."""
    group = width // 8
    slots, capacity = 139, 137
    # Non-power-of-two slab length, reverse ownership, aliases rejected, out-of-range
    # and live-but-invalid tags. Old map results may not survive a new epoch.
    for live in (0, 1, 71, 128, 137, 9, 0, 137):
        fw = [(r * 7 + live) % (2 * slots) for r in range(capacity)]
        fw[:5] = [2 * slots, -1, fw[2], fw[2], -(2**31)]
        inverse = {k: r for r, k in enumerate(fw[:live]) if 0 <= k < 2 * slots}
        inverse.pop(fw[8], None)
        for start in (0, 128):
            claims = []
            for lane in range(128):
                row = start + _route_witness_row(lane, group)
                code = fw[row] if row < live else -1
                claims.append(
                    code if 0 <= code < 2 * slots and inverse.get(code) == row else -1
                )
            assert sorted(
                _route_witness_row(lane, group) for lane in range(128)
            ) == list(range(128))
            for thread in range(128):
                for packet in range(group):
                    # Independent coordinates of the original 16-byte packet store.
                    row = start + ((thread + packet * 128) * 8) // width
                    want = fw[row] if row < live else -1
                    if not 0 <= want < 2 * slots or inverse.get(want) != row:
                        want = -1
                    lane = _route_witness_lane(thread, packet, group)
                    assert 0 <= lane < 32
                    assert claims[thread // 32 * 32 + lane] == want


@pytest.mark.slow
def test_placed_unshared_row_scale_compiles_on_sm103a() -> None:
    """Compile a two-destination contraction with per-element row scaling."""
    args = placed_operands("cpu", groups=16)
    config = batched_config()
    config.config.update(
        cute_scaled_tile_k=256,
        cute_scaled_stages=5,
        cute_scaled_epilogue_n=32,
        cute_scaled_persistent="shared",
        cute_scaled_reuse_row_scale=False,
    )
    issues = []
    with (
        cpu_render_target(
            GB300, mma_support=default_cute_mma_support(), forbid_native=False
        ),
        patch.object(CuTeDSL._get_dsl().envar, "_arch", "sm_103a"),
    ):
        # Bound under the target: ``cpu_bind`` binds for 148 SMs whatever
        # target surrounds it.
        bound = batched_contraction._bind_isolated(args)
        assert bound.config_spec.target_device_capability == GB300.capability
        assert bound.config_spec.num_sm == GB300.num_sm
        # Exercise the shared budget even with only two tiles per expert.
        bound.config_spec.num_sm = 3
        host = bound.compile_config(config)
        host(
            *args,
            _launcher=lambda entry, grid, *operands, block: issues.append(
                (entry, grid, operands, block)
            ),
        )
        ((entry, grid, operands, block),) = issues
        (plan,) = entry._helion_cute_wrapper_plans
        assert plan["num_sm"] == 1
        assert plan["row_placement_slots"] == args[4].size(0)
        assert plan["row_multiplier_idx"] != plan["post_multiplier_idx"]
        assert plan["epilogue_n"] == 32 and not plan.get("reuse_row_scale", False)
        pack = launcher._build_cute_schema_and_args(
            entry,
            operands,
            (*grid, 1, 1),
            signature=launcher._cute_arg_signature(entry, operands, validate=False),
        )
        wrapped = launcher._create_cute_wrapper(
            entry, pack.schema, block, num_sm=GB300.num_sm
        )
        compiled = compile_host_offline(
            wrapped, *pack.launch_args, cuda.CUstream(0), gpu_arch="sm_103a"
        )
    (blob,) = _cubin_blobs(compiled.ir_module)
    assert blob.startswith(b"\x7fELF")
