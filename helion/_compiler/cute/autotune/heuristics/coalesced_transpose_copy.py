# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

from typing import TYPE_CHECKING

from .....runtime.config import Config
from ....autotuner_heuristics.registry import AutotunerHeuristic
from ...coalesced_transpose_copy import _TILE_TRANSPOSE_SPEC
from ...coalesced_transpose_copy import match_coalesced_transpose_copy
from ...flat_gather_lane import base_aligned_for_seed
from ...tile_packing import TILES_PER_BLOCK_CHOICES
from .cute import _seq_config_list

if TYPE_CHECKING:
    from ....compile_environment import CompileEnvironment
    from ....device_ir import DeviceIR


class CuteCoalescedTransposeCopyHeuristic(AutotunerHeuristic):
    """Seed coalesced SMEM-transposed ``STG.128`` schedules for strided N-D
    block swizzles and tiled block transposes."""

    name = "cute_coalesced_transpose_copy"
    backend = "cute"
    priority = 114
    promote_seed_to_default = True

    @classmethod
    def is_eligible(cls, env: CompileEnvironment, device_ir: DeviceIR) -> bool:
        return (
            match_coalesced_transpose_copy(env, device_ir, allow_unbound=True)
            is not None
        )

    @classmethod
    def get_seed_config(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> Config | None:
        # Ranking uses the leading candidate of either family. Keep
        # the single-seed hook consistent with that choice.
        seeds = cls.get_seed_configs(env, device_ir)
        return seeds[0] if seeds else None

    @classmethod
    def get_seed_configs(
        cls, env: CompileEnvironment, device_ir: DeviceIR
    ) -> list[Config]:
        match = match_coalesced_transpose_copy(env, device_ir, allow_unbound=True)
        if match is None:
            return []
        spec = env.config_spec
        # Both layouts import vector-copy helpers that the unversioned
        # standalone launcher cannot supply. Rerank without them when
        # a cache takes ownership of an already bound kernel.
        spec.seeds_rest_on_addresses = True
        if spec.unversioned_aot_code:
            return []
        pdl_choices: tuple[bool, ...] = (
            (True, False) if spec.supports_config_key("cute_pdl") else (False,)
        )
        seeds: list[Config] = []

        if match.kind == "block_swizzle":
            layers = match.q_extent * (match.dst_pack_bytes // 4)
            pack_counts = spec.cute_tile_pack_counts
            packs = [
                pack
                for pack in sorted(TILES_PER_BLOCK_CHOICES, reverse=True)
                if pack > 1
                and 32 <= pack * match.r_extent <= 256
                and layers * match.r_extent * pack <= 4096
                and match.k_extent % pack == 0
                and any(cnt % pack == 0 for cnt in pack_counts.values())
            ]
            if not packs:
                return []
            nt_map = {match.r_bid: match.r_extent}
            if match.s_bid is not None:
                nt_map[match.s_bid] = 1
            bs_map = {match.r_bid: match.r_extent}
            # Literal units have no slot. Register a one only for the
            # axes the matched copy consumes, never an unrelated block.
            units = {match.k_bid, match.q_bid, *(b for b, _ in match.batch_bids)}
            for block in spec.block_sizes:
                if block.block_id != match.r_bid:
                    if block.block_id not in units:
                        return []
                    bs_map[block.block_id] = 1
            # The scalar body in this layout can be much slower than
            # the ordinary default. A bundle without address guards
            # cannot use a default selected by the example addresses.
            if not (
                base_aligned_for_seed(
                    env, match.src.tensor, min(16, match.src_pack_bytes)
                )
                and base_aligned_for_seed(env, match.dst.tensor, 16)
            ):
                return []
            for pack in packs[:2]:
                for pdl in pdl_choices:
                    cand: dict[str, object] = {
                        "block_sizes": _seq_config_list(spec.block_sizes, bs_map),
                        "num_threads": _seq_config_list(spec.num_threads, nt_map),
                        "cute_tiles_per_block": pack,
                    }
                    if spec.supports_config_key("cute_pdl"):
                        cand["cute_pdl"] = pdl
                    seeds.append(Config.from_dict(cand))
            return seeds

        dst_es = match.dst.tensor.dtype.itemsize
        tile_dim, nt_r, nt_k = _TILE_TRANSPOSE_SPEC[dst_es]
        bs_map = {match.r_bid: tile_dim, match.k_bid: tile_dim}
        nt_map = {match.r_bid: nt_r, match.k_bid: nt_k}
        for bbid, _ in match.batch_bids:
            bs_map[bbid] = 1
            nt_map[bbid] = 1
        for pdl in pdl_choices:
            cand = {
                "block_sizes": _seq_config_list(spec.block_sizes, bs_map),
                "num_threads": _seq_config_list(spec.num_threads, nt_map),
            }
            if spec.supports_config_key("cute_vector_widths"):
                cand["cute_vector_widths"] = _seq_config_list(
                    spec.cute_vector_widths, {}
                )
            if spec.supports_config_key("cute_pdl"):
                cand["cute_pdl"] = pdl
            seeds.append(Config.from_dict(cand))
        return seeds
