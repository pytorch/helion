from __future__ import annotations

import importlib
import inspect
import json
import os
from pathlib import Path
import pickle
import re
import tempfile
from typing import TYPE_CHECKING
from typing import Any
from typing import Callable
from typing import cast
import unittest
from unittest.mock import patch

from hypothesis import given
from hypothesis import settings
from hypothesis import strategies as st
import numpy as np
import pytest
import torch

import helion
from helion import exc
from helion._compiler.compile_environment import CompileEnvironment
from helion._compiler.cute import target_facts
from helion._compiler.cute.autotune.heuristics.cute import (
    _tcgen05_grouped_worklist_seed_family,
)
from helion._compiler.cute.autotune.search_surface import (
    enable_cute_chunk_prepare_schedule_search,
)
from helion._compiler.cute.autotune.search_surface import (
    enable_cute_chunk_recurrence_search,
)
from helion._compiler.cute.backend import CuteBackend
from helion._compiler.cute.grouped_worklist_policy import GroupedWorklistTargetPolicy
from helion._compiler.cute.strategies import TCGEN05_L2_SWIZZLE_SIZE_CONFIG_KEY
from helion._compiler.cute.tcgen05_config import Tcgen05AbStagesThreeSearchConstraints
from helion._compiler.cute.tcgen05_config import facts
from helion._compiler.cute.tcgen05_config import repair
from helion._compiler.cute.tcgen05_config import smem
from helion._compiler.cute.tcgen05_config import surface
from helion._compiler.cute.tcgen05_constants import (
    TCGEN05_AB_STAGES_THREE_MIN_DEVICE_SMEM_OPTIN,
)
from helion._compiler.cute.tcgen05_constants import (
    TCGEN05_AB_STAGES_THREE_RESERVED_SMEM_BYTES,
)
from helion._compiler.cute.tcgen05_constants import TCGEN05_GROUPED_MODE_CONFIG_KEY
from helion._compiler.cute.tcgen05_constants import TCGEN05_GROUPED_MODE_DIRECT
from helion._compiler.cute.tcgen05_constants import TCGEN05_GROUPED_MODE_DYNAMIC
from helion._compiler.cute.tcgen05_constants import TCGEN05_GROUPED_MODE_STATIC
from helion._compiler.cute.tcgen05_constants import TCGEN05_GROUPED_MODE_WORKLIST_NM
from helion._compiler.cute.tcgen05_constants import (
    TCGEN05_GROUPED_RUNTIME_DIRECT_CONFIG_KEY,
)
from helion._compiler.cute.tcgen05_constants import (
    TCGEN05_GROUPED_STATIC_PROBLEM_SIGNATURE_CONFIG_KEY,
)
from helion._compiler.cute.tcgen05_constants import (
    TCGEN05_GROUPED_STATIC_RESERVED_SMS_CONFIG_KEY,
)
from helion._compiler.cute.tcgen05_constants import (
    TCGEN05_GROUPED_STATIC_RESERVED_SMS_MAX,
)
from helion._compiler.cute.tcgen05_constants import (
    TCGEN05_GROUPED_WORKLIST_DEVICE_SOURCE_M_TILE_CHOICES,
)
from helion._compiler.cute.tcgen05_constants import (
    TCGEN05_GROUPED_WORKLIST_LARGE_SOURCE_M_TILE,
)
from helion._compiler.cute.tcgen05_constants import (
    TCGEN05_GROUPED_WORKLIST_SMALL_SOURCE_M_TILE,
)
from helion._compiler.cute.tcgen05_constants import (
    TCGEN05_GROUPED_WORKLIST_SOURCE_M_TILE_CHOICES,
)
from helion._compiler.cute.tcgen05_constants import (
    TCGEN05_GROUPED_WORKLIST_SOURCE_M_TILE_CONFIG_KEY,
)
from helion._compiler.cute.tcgen05_constants import (
    TCGEN05_GROUPED_WORKLIST_SOURCE_M_TILE_DEFAULT,
)
from helion._compiler.cute.tcgen05_constants import (
    TCGEN05_SCHED_CONSUMER_WAIT_MODE_CONFIG_KEY,
)
from helion._compiler.cute.tcgen05_constants import (
    TCGEN05_SCHED_CONSUMER_WAIT_MODE_WARP_LEADER,
)
from helion._compiler.cute.tcgen05_constants import TCGEN05_TWO_CTA_SEED_PID_TYPE
from helion._compiler.cute.tcgen05_constants import (
    resolve_tcgen05_grouped_worklist_mma_profile,
)
from helion._compiler.cute.tcgen05_constants import tcgen05_grouped_worklist_smem_bytes
from helion._compiler.flydsl.backend import FlyDSLBackend
from helion._compiler.pallas.backend import PallasBackend
from helion._compiler.triton.backend import GluonBackend
from helion._compiler.triton.backend import TritonBackend
from helion._testing import TestCase
from helion._testing import cpu_render_target
from helion._testing import onlyBackends
from helion._testing import skipIfNotTriton
from helion._testing import skipIfRefEager
from helion._testing import skipUnlessBackends
from helion._testing import skipUnlessCuteAvailable
from helion._testing.cute_codegen import cpu_bind
from helion._testing.padded_range_kernels import grid_pick_column
from helion._testing.padded_range_kernels import host_arange_mark
from helion._testing.padded_range_kernels import host_arange_mark_then_row_sums
from helion._testing.triton_codegen import interpret_triton_selection
from helion.autotuner.config_fragment import BooleanFragment
from helion.autotuner.config_fragment import EnumFragment
from helion.autotuner.config_fragment import ListOf
from helion.autotuner.config_fragment import PowerOfTwoFragment
from helion.autotuner.config_spec import BlockSizeSpec
from helion.autotuner.config_spec import ConfigSpec
from helion.autotuner.config_spec import LoopOrderSpec
from helion.autotuner.config_spec import MatmulFact
from helion.autotuner.config_spec import ReductionLoopSpec
import helion.language as hl
from helion.runtime.settings import _get_backend

pytestmark = pytest.mark.cpu_only

if TYPE_CHECKING:
    from collections.abc import Mapping


def _json_safe_values() -> st.SearchStrategy[Any]:
    # JSON-safe primitives/containers
    scalar = st.one_of(
        st.integers(), st.floats(allow_nan=False), st.booleans(), st.text()
    )
    leaf = st.one_of(scalar, st.none())
    return st.recursive(
        leaf,
        lambda children: st.one_of(
            st.lists(children, max_size=4),
            st.dictionaries(st.text(min_size=0, max_size=8), children, max_size=4),
        ),
        max_leaves=8,
    )


def _known_keys_strategy() -> st.SearchStrategy[dict[str, Any]]:
    # For known keys, None values are omitted by constructor; favor non-None
    return st.fixed_dictionaries(
        {
            "block_sizes": st.lists(
                st.integers(min_value=1, max_value=4096), max_size=4
            ),
            "num_threads": st.one_of(
                st.integers(min_value=1, max_value=128),
                st.lists(st.integers(min_value=1, max_value=128), max_size=4),
            ),
            "loop_orders": st.lists(
                st.lists(st.integers(min_value=0, max_value=4), max_size=4),
                max_size=3,
            ),
            "flatten_loops": st.lists(st.booleans(), max_size=4),
            "l2_groupings": st.lists(
                st.integers(min_value=1, max_value=128), max_size=4
            ),
            "reduction_loops": st.lists(
                st.one_of(st.integers(min_value=0, max_value=8), st.none()),
                max_size=4,
            ),
            "range_unroll_factors": st.lists(
                st.integers(min_value=1, max_value=16), max_size=4
            ),
            "range_warp_specializes": st.lists(
                st.one_of(st.booleans(), st.none()), max_size=4
            ),
            "range_num_stages": st.lists(
                st.integers(min_value=1, max_value=8), max_size=4
            ),
            "range_multi_buffers": st.lists(
                st.one_of(st.booleans(), st.none()), max_size=4
            ),
            "range_flattens": st.lists(st.one_of(st.booleans(), st.none()), max_size=4),
            "static_ranges": st.lists(st.booleans(), max_size=4),
            "pallas_load_buffer_count": st.lists(
                st.integers(min_value=1, max_value=2), max_size=4
            ),
            "pallas_indirect_access_mode": st.sampled_from(["dma", "one_hot"]),
            "load_eviction_policies": st.lists(
                st.sampled_from(["", "first", "last"]), max_size=4
            ),
            "load_cache_modifiers": st.lists(st.sampled_from(["", ".cg"]), max_size=4),
            "store_cache_modifiers": st.lists(
                st.sampled_from(["", ".cs", ".wt"]), max_size=4
            ),
            "cute_async_load_stages": st.integers(min_value=0, max_value=5),
            "cute_async_load_lookahead": st.integers(min_value=0, max_value=4),
            "cute_async_load_group_rows": st.sampled_from([2, 4]),
            "cute_async_load_cache": st.sampled_from(["cg", "ca"]),
            "cute_async_store_policy": st.sampled_from(["default", "l2_evict_last"]),
            "cute_bf16x2_recurrence": st.booleans(),
            "cute_proven_bounds": st.booleans(),
            "cute_affine_scan_schedule": st.sampled_from(
                ["ordinary", "direct_m16n8_v1", "direct_m16n16_v1"]
            ),
            "cute_packet_prefetch": st.sampled_from([0, 2, 4, 8]),
            "num_warps": st.integers(min_value=1, max_value=64),
            "num_stages": st.integers(min_value=1, max_value=16),
            "pid_type": st.sampled_from(
                ["flat", "xyz", "persistent_blocked", "persistent_interleaved"]
            ),
            "cross_loop_pipeline": st.sampled_from(["barrier", "static", "dynamic"]),
            "host_tensor_descriptors": st.booleans(),
            "cute_chunk_recurrence_dv_partitions": st.sampled_from([2, 4]),
            "cute_chunk_recurrence_register_cap": st.sampled_from([72, 76, 80]),
            "cute_chunk_prepare_schedule": st.sampled_from(
                [
                    "split_alias_cpc1",
                    "split_alias_cpc2",
                    "split_alias_cpc3",
                    "split_alias_cpc4",
                    "split_alias_cpc5",
                ]
            ),
            "indexing": st.sampled_from(["pointer", "tensor_descriptor"]),
        }
    )


def _unknown_keys_strategy() -> st.SearchStrategy[dict[str, Any]]:
    key = st.from_regex(r"[A-Za-z_][A-Za-z0-9_]{0,12}")
    # Avoid colliding with known keys and enforce distinctness
    return st.dictionaries(
        keys=key.filter(
            lambda k: (
                k
                not in {
                    "block_sizes",
                    "num_threads",
                    "loop_orders",
                    "flatten_loops",
                    "l2_groupings",
                    "reduction_loops",
                    "range_unroll_factors",
                    "range_warp_specializes",
                    "range_num_stages",
                    "range_multi_buffers",
                    "range_flattens",
                    "static_ranges",
                    "pallas_load_buffer_count",
                    "pallas_indirect_access_mode",
                    "load_eviction_policies",
                    "load_cache_modifiers",
                    "store_cache_modifiers",
                    "cute_async_load_stages",
                    "cute_async_load_lookahead",
                    "cute_async_load_group_rows",
                    "cute_async_load_cache",
                    "cute_async_store_policy",
                    "cute_bf16x2_recurrence",
                    "cute_proven_bounds",
                    "cute_affine_scan_schedule",
                    "cute_packet_prefetch",
                    "num_warps",
                    "num_stages",
                    "pid_type",
                    "cross_loop_pipeline",
                    "cute_chunk_recurrence_dv_partitions",
                    "cute_chunk_recurrence_register_cap",
                    "cute_chunk_prepare_schedule",
                    "indexing",
                }
            )
        ),
        values=_json_safe_values(),
        max_size=4,
    )


class TestPallasLoadBufferCountConfig(TestCase):
    @staticmethod
    def _config_spec(
        num_tensors: int, *, has_pallas_inner_loops: bool = True
    ) -> ConfigSpec:
        spec = ConfigSpec(backend=PallasBackend())
        spec.pallas_load_buffer_count.length = num_tensors
        spec.has_pallas_inner_loops = has_pallas_inner_loops
        return spec

    def test_default_and_search_surface(self) -> None:
        spec = self._config_spec(2)
        field = spec._flat_fields()["pallas_load_buffer_count"]
        self.assertEqual(field.default(), [1, 1])
        self.assertEqual(field.pattern_neighbors([1, 1]), [[2, 1], [1, 2], [2, 2]])
        self.assertIn(
            ("pallas_load_buffer_count", *field.fingerprint()),
            spec.structural_fingerprint(),
        )
        self.assertNotIn("pallas_load_buffer_count", spec.default_config())

        fori_config = helion.Config(pallas_loop_type="fori_loop")
        spec.normalize(fori_config)
        self.assertEqual(fori_config.pallas_load_buffer_count, [1, 1])

        config = helion.Config(
            pallas_loop_type="fori_loop", pallas_load_buffer_count=[2, 1]
        )
        spec.normalize(config)
        self.assertEqual(config.pallas_load_buffer_count, [2, 1])

        unroll_config = helion.Config(
            pallas_loop_type="unroll", pallas_load_buffer_count=[2, 1]
        )
        spec.normalize(unroll_config)
        self.assertEqual(unroll_config.pallas_load_buffer_count, [2, 1])

    def test_inactive_field_is_ignored(self) -> None:
        cases = (
            (self._config_spec(2), "emit_pipeline", [2], True),
            (
                self._config_spec(2, has_pallas_inner_loops=False),
                "fori_loop",
                [2],
                False,
            ),
            (self._config_spec(0), "fori_loop", [], False),
        )
        for spec, loop_type, values, present_in_search in cases:
            with self.subTest(num_tensors=spec.pallas_load_buffer_count.length):
                self.assertEqual(
                    "pallas_load_buffer_count" in spec._flat_fields(),
                    present_in_search,
                )
                config = helion.Config.from_dict(
                    {
                        "pallas_loop_type": loop_type,
                        "pallas_load_buffer_count": values,
                    }
                )
                spec.normalize(config)
                self.assertNotIn("pallas_load_buffer_count", config)

    def test_non_pallas_backend_rejects_the_field(self) -> None:
        spec = ConfigSpec(backend=TritonBackend())
        with self.assertRaisesRegex(
            exc.InvalidConfig,
            "Unsupported config keys for backend 'triton'",
        ):
            spec.normalize(helion.Config(pallas_load_buffer_count=[]))

    def test_rejects_invalid_explicit_lists(self) -> None:
        spec = self._config_spec(2)
        invalid_values = (
            (2, 1),
            [1],
            [1, True],
            [0, 1],
            [3, 1],
        )

        for value in invalid_values:
            with self.subTest(value=value), self.assertRaises(exc.InvalidConfig):
                spec.normalize(
                    helion.Config.from_dict(
                        {
                            "pallas_loop_type": "fori_loop",
                            "pallas_load_buffer_count": value,
                        }
                    )
                )

        zero_tensor_spec = self._config_spec(0)
        with self.assertRaises(exc.InvalidConfig):
            zero_tensor_spec.normalize(
                helion.Config(
                    pallas_loop_type="fori_loop", pallas_load_buffer_count=[2]
                )
            )


class TestPallasWorklistBufferCountConfig(TestCase):
    @staticmethod
    def _config_spec(num_tensors: int) -> ConfigSpec:
        spec = ConfigSpec(backend=PallasBackend())
        spec.pallas_worklist_buffer_count.length = num_tensors
        return spec

    def test_kept_only_with_a_compact_worklist(self) -> None:
        spec = self._config_spec(3)
        self.assertEqual(spec.pallas_worklist_buffer_count.default(), [2, 2, 2])
        for grouping in (1, 2):
            with self.subTest(grouping=grouping):
                config = helion.Config(
                    pallas_worklist_grouping=grouping,
                    pallas_worklist_buffer_count=[3, 4, 2],
                )
                spec.normalize(config)
                self.assertEqual(config.pallas_worklist_buffer_count, [3, 4, 2])
        config = helion.Config(pallas_worklist_grouping=1)
        spec.normalize(config)
        self.assertNotIn("pallas_worklist_buffer_count", config)
        for config in (
            helion.Config(pallas_worklist_buffer_count=[3, 4, 2]),
            helion.Config(
                pallas_worklist_grouping=0, pallas_worklist_buffer_count=[3, 4, 2]
            ),
        ):
            with self.subTest(config=config):
                spec.normalize(config)
                self.assertNotIn("pallas_worklist_buffer_count", config)

    def test_rejects_invalid_explicit_lists(self) -> None:
        spec = self._config_spec(2)
        for value in ((2, 3), [3], [2, True], [1, 2], [9, 2]):
            with self.subTest(value=value), self.assertRaises(exc.InvalidConfig):
                spec.normalize(
                    helion.Config.from_dict(
                        {
                            "pallas_worklist_grouping": 1,
                            "pallas_worklist_buffer_count": value,
                        }
                    )
                )

    def test_accepts_counts_up_to_8(self) -> None:
        spec = self._config_spec(2)
        config = helion.Config(
            pallas_worklist_grouping=1, pallas_worklist_buffer_count=[8, 5]
        )
        spec.normalize(config)
        self.assertEqual(config.pallas_worklist_buffer_count, [8, 5])


class TestPallasWorklistBucketRowsConfig(TestCase):
    def test_kept_only_with_grouping_one(self) -> None:
        spec = ConfigSpec(backend=PallasBackend())
        config = helion.Config(
            pallas_worklist_grouping=1, pallas_worklist_bucket_rows=32
        )
        spec.normalize(config)
        self.assertEqual(config.pallas_worklist_bucket_rows, 32)
        for config in (
            helion.Config(pallas_worklist_bucket_rows=32),
            helion.Config(pallas_worklist_grouping=0, pallas_worklist_bucket_rows=32),
            helion.Config(pallas_worklist_grouping=2, pallas_worklist_bucket_rows=32),
        ):
            with self.subTest(config=config):
                # Without grouping 1 the bucket does not apply: normalize drops it.
                spec.normalize(config)
                self.assertNotIn("pallas_worklist_bucket_rows", config)

    def test_rejects_invalid_values(self) -> None:
        spec = ConfigSpec(backend=PallasBackend())
        for value in (-16, True, 16.0, "16"):
            with self.subTest(value=value), self.assertRaises(exc.InvalidConfig):
                spec.normalize(
                    helion.Config.from_dict(
                        {
                            "pallas_worklist_grouping": 1,
                            "pallas_worklist_bucket_rows": value,
                        }
                    )
                )


def _count_columns_then_sum_rows(
    x: torch.Tensor, pos: torch.Tensor, y: torch.Tensor, z: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    m, n = x.shape
    counts = torch.empty([m], dtype=torch.int32, device=x.device)
    y_sums = torch.empty([y.size(0)], dtype=y.dtype, device=y.device)
    z_sums = torch.empty([z.size(0)], dtype=z.dtype, device=z.device)
    for tile_m in hl.tile(m):
        above = hl.arange(n)[None, :] >= pos[tile_m][:, None]
        counts[tile_m] = above.to(torch.int32).sum(-1)
    for tile_y in hl.tile(y.size(0)):
        y_sums[tile_y] = y[tile_y, :].sum(-1)
    for tile_z in hl.tile(z.size(0)):
        z_sums[tile_z] = z[tile_z, :].sum(-1)
    return counts, y_sums, z_sums


def _zero_row_then_mark_columns(x: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
    m, n = x.shape
    out = torch.empty_like(x)
    for tile_m in hl.tile(m):
        row = x[tile_m, :]
        top = row.amax(-1, keepdim=True)
        x[tile_m, :] = 0.0
        out[tile_m, :] = torch.where(
            hl.arange(n)[None, :] == pos[tile_m][:, None], -1.0, row - top
        )
    return out


def _mark_columns_sum_rows_then_rerun_atomics(
    x: torch.Tensor, pos: torch.Tensor, y: torch.Tensor, z: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    m, n = x.shape
    out = torch.empty_like(x)
    y_sums = torch.empty([y.size(0)], dtype=y.dtype, device=y.device)
    z_out = torch.empty_like(z)
    for tile_m in hl.tile(m):
        row = x[tile_m, :]
        cols = hl.arange(n)
        out[tile_m, :] = torch.where(cols[None, :] == pos[tile_m][:, None], -1.0, row)
    for tile_y in hl.tile(y.size(0)):
        y_sums[tile_y] = y[tile_y, :].sum(-1)
    for tile_z in hl.tile(z.size(0)):
        old = hl.atomic_add(z, [tile_z, slice(None)], 1.0)
        z_out[tile_z, :] = old * old.sum(-1, keepdim=True)
    return out, y_sums, z_out


def _mark_columns_beside_a_row_sum(
    x: torch.Tensor, pos: torch.Tensor, y: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    m, n = x.shape
    out = torch.empty_like(x)
    sums = torch.empty([y.size(0)], dtype=y.dtype, device=y.device)
    for tile_m in hl.tile(m):
        row = x[tile_m, :]
        cols = hl.arange(n)
        out[tile_m, :] = torch.where(cols[None, :] == pos[tile_m][:, None], -1.0, row)
        sums[tile_m] = y[tile_m, :].sum(-1)
    return out, sums


def _double_in_tiles_of_explicit_sizes(x: torch.Tensor, out: torch.Tensor) -> None:
    for tile_m, tile_n in hl.tile(out.size(), block_size=[8, 16]):
        out[tile_m, tile_n] = x[tile_m, tile_n] * 2.0


def _double_in_tiles_of_one_explicit_size(x: torch.Tensor, out: torch.Tensor) -> None:
    for tile_m, tile_n in hl.tile(out.size(), block_size=[8, None]):
        out[tile_m, tile_n] = x[tile_m, tile_n] * 2.0


def _double_in_tiles_of_registered_sizes(x: torch.Tensor, out: torch.Tensor) -> None:
    block_m = hl.register_block_size(out.size(0))
    block_n = hl.register_block_size(out.size(1))
    for tile_m, tile_n in hl.tile(out.size(), block_size=[block_m, block_n]):
        out[tile_m, tile_n] = x[tile_m, tile_n] * 2.0


def _double_and_add_one_in_loops_sharing_registered_sizes(
    x: torch.Tensor, out: torch.Tensor, other: torch.Tensor
) -> None:
    # Two root loops over the same registered sizes share one flatten_loops
    # slot.
    block_m = hl.register_block_size(out.size(0))
    block_n = hl.register_block_size(out.size(1))
    for tile_m, tile_n in hl.tile(out.size(), block_size=[block_m, block_n]):
        out[tile_m, tile_n] = x[tile_m, tile_n] * 2.0
    for tile_a, tile_b in hl.tile(out.size(), block_size=[block_m, block_n]):
        other[tile_a, tile_b] = x[tile_a, tile_b] + 1.0


def _double_and_accumulate_in_loops_sharing_registered_sizes(
    x: torch.Tensor, out: torch.Tensor, other: torch.Tensor
) -> None:
    # The second loop adds into its target: it is right only where every
    # element is loaded and stored once.
    block_m = hl.register_block_size(out.size(0))
    block_n = hl.register_block_size(out.size(1))
    for tile_m, tile_n in hl.tile(out.size(), block_size=[block_m, block_n]):
        out[tile_m, tile_n] = x[tile_m, tile_n] * 2.0
    for tile_a, tile_b in hl.tile(out.size(), block_size=[block_m, block_n]):
        other[tile_a, tile_b] += x[tile_a, tile_b]


def _double_and_add_one_in_loops_of_two_extents(
    x: torch.Tensor, out: torch.Tensor, other: torch.Tensor
) -> None:
    # The loops share the registered sizes and one flatten_loops slot, and
    # the second ends a row and a column short.
    block_m = hl.register_block_size(out.size(0))
    block_n = hl.register_block_size(out.size(1))
    for tile_m, tile_n in hl.tile(out.size(), block_size=[block_m, block_n]):
        out[tile_m, tile_n] = x[tile_m, tile_n] * 2.0
    for tile_a, tile_b in hl.tile(
        [out.size(0) - 1, out.size(1) - 1], block_size=[block_m, block_n]
    ):
        other[tile_a, tile_b] = x[tile_a, tile_b] + 1.0


def _double_and_add_one_in_loops_over_the_sizes_and_over_each(
    x: torch.Tensor, out: torch.Tensor, other: torch.Tensor
) -> None:
    # The loops over one registered size each share the pair's slot, but not
    # the pair's flattened size.
    block_m = hl.register_block_size(out.size(0))
    block_n = hl.register_block_size(out.size(1))
    for tile_m, tile_n in hl.tile(out.size(), block_size=[block_m, block_n]):
        out[tile_m, tile_n] = x[tile_m, tile_n] * 2.0
    for tile_r in hl.tile(out.size(0), block_size=block_m):
        for tile_c in hl.tile(out.size(1), block_size=block_n):
            other[tile_r, tile_c] = x[tile_r, tile_c] + 1.0


def _guarded_pair() -> tuple[tuple[torch.Tensor, torch.Tensor], torch.Tensor]:
    """A 64 x 32 ``x`` and ``out`` that lead larger buffers, and the zeros
    behind ``out``: a load or a store past either lands in its buffer."""
    size = 64 * 32
    x_buffer = torch.arange(12 * size, dtype=torch.float32)
    out_buffer = torch.zeros(12 * size)
    args = (x_buffer[:size].view(64, 32), out_buffer[:size].view(64, 32))
    return args, out_buffer[size:]


def _mark_columns_beside_rerun_atomics(
    x: torch.Tensor, pos: torch.Tensor, z: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    m, n = x.shape
    out = torch.empty_like(x)
    z_out = torch.empty_like(z)
    for tile_m in hl.tile(m):
        row = x[tile_m, :]
        cols = hl.arange(n)
        out[tile_m, :] = torch.where(cols[None, :] == pos[tile_m][:, None], -1.0, row)
    for tile_z in hl.tile(z.size(0)):
        old = hl.atomic_add(z, [tile_z, slice(None)], 1.0)
        z_out[tile_z, :] = old * old.sum(-1, keepdim=True)
    return out, z_out


def _count_columns_in_a_branch_beside_row_sums(
    x: torch.Tensor, pos: torch.Tensor, r: torch.Tensor, y: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    m, n = x.shape
    hits = torch.zeros([m], dtype=torch.float32, device=x.device)
    r_sums = torch.empty([m], dtype=r.dtype, device=r.device)
    y_sums = torch.empty([y.size(0)], dtype=y.dtype, device=y.device)
    for tile_m in hl.tile(m):
        if pos[tile_m.begin] >= 0:
            hit = hl.arange(n)[None, :] == pos[tile_m][:, None]
            hits[tile_m] = hit.to(torch.float32).sum(-1)
        r_sums[tile_m] = r[tile_m, :].sum(-1)
    for tile_y in hl.tile(y.size(0)):
        y_sums[tile_y] = y[tile_y, :].sum(-1)
    return hits, r_sums, y_sums


def _count_columns_then_sum_rows_of_their_extent(
    x: torch.Tensor, pos: torch.Tensor, y: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    m, n = x.shape
    counts = torch.empty([m], dtype=torch.int32, device=x.device)
    x_sums = torch.empty([m], dtype=x.dtype, device=x.device)
    y_sums = torch.empty([y.size(0)], dtype=y.dtype, device=y.device)
    scaled = torch.empty([m], dtype=x.dtype, device=x.device)
    for tile_m in hl.tile(m):
        above = hl.arange(n)[None, :] >= pos[tile_m][:, None]
        counts[tile_m] = above.to(torch.int32).sum(-1)
    for tile_m in hl.tile(m):
        x_sums[tile_m] = x[tile_m, :].sum(-1)
    for tile_y in hl.tile(y.size(0)):
        y_sums[tile_y] = y[tile_y, :].sum(-1)
    for tile_m in hl.tile(m):
        ones = hl.full([tile_m, 64], 1.0, dtype=x.dtype)
        scaled[tile_m] = (ones * pos[tile_m][:, None]).sum(-1)
    return counts, x_sums, y_sums, scaled


def _count_columns_then_sum_their_rows(
    x: torch.Tensor, pos: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    m, n = x.shape
    counts = torch.empty([m], dtype=torch.int32, device=x.device)
    sums = torch.empty([m], dtype=x.dtype, device=x.device)
    for tile_m in hl.tile(m):
        hit = hl.arange(n)[None, :] == pos[tile_m][:, None]
        counts[tile_m] = hit.to(torch.int32).sum(-1)
        sums[tile_m] = x[tile_m, :].sum(-1)
    return counts, sums


def _sum_rows_then_count_their_columns(
    x: torch.Tensor, pos: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    m, n = x.shape
    counts = torch.empty([m], dtype=torch.int32, device=x.device)
    sums = torch.empty([m], dtype=x.dtype, device=x.device)
    for tile_m in hl.tile(m):
        sums[tile_m] = x[tile_m, :].sum(-1)
        hit = hl.arange(n)[None, :] == pos[tile_m][:, None]
        counts[tile_m] = hit.to(torch.int32).sum(-1)
    return counts, sums


def _mark_columns_then_add_rows_in_a_branch(
    x: torch.Tensor, pos: torch.Tensor, y: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    m, n = x.shape
    sums = torch.empty([m], dtype=x.dtype, device=x.device)
    out = torch.empty_like(x)
    y_sums = torch.empty([y.size(0)], dtype=y.dtype, device=y.device)
    for tile_m in hl.tile(m):
        hit = torch.where(hl.arange(n)[None, :] == pos[tile_m][:, None], 1.0, 0.0)
        sums[tile_m] = hit.sum(-1)
        if pos[tile_m.begin] >= 0:
            out[tile_m, :] = x[tile_m, :] + hit
    for tile_y in hl.tile(y.size(0)):
        y_sums[tile_y] = y[tile_y, :].sum(-1)
    return sums, out, y_sums


def _mark_columns_then_add_rows_in_a_loop(
    x: torch.Tensor, pos: torch.Tensor, y: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    m, n = x.shape
    sums = torch.empty([m], dtype=x.dtype, device=x.device)
    out = torch.empty_like(x)
    y_sums = torch.empty([y.size(0)], dtype=y.dtype, device=y.device)
    for tile_m in hl.tile(m):
        hit = torch.where(hl.arange(n)[None, :] == pos[tile_m][:, None], 1.0, 0.0)
        sums[tile_m] = hit.sum(-1)
        for _ in hl.grid(2):
            out[tile_m, :] = x[tile_m, :] + hit
    for tile_y in hl.tile(y.size(0)):
        y_sums[tile_y] = y[tile_y, :].sum(-1)
    return sums, out, y_sums


def _mask_rows_causally_then_sum_them(x: torch.Tensor) -> torch.Tensor:
    b, n, _ = x.shape
    out = torch.empty([b, n], dtype=x.dtype, device=x.device)
    for tile_b in hl.tile(b):
        rows = hl.arange(n)
        causal = rows[:, None] >= rows[None, :]
        out[tile_b, :] = torch.where(causal[None, :, :], x[tile_b, :, :], 0.0).sum(-1)
    return out


def _normalize_selected_values(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    probs = x.new_empty(x.size(0), 50)
    index = torch.empty_like(probs, dtype=torch.int64)
    for rows in hl.tile(x.size(0)):
        values, picked = torch.topk(x[rows, :], 50, dim=-1)
        weights = (values - values.amax(-1)[:, None]).exp()
        probs[rows, :] = weights / weights.sum(-1)[:, None]
        index[rows, :] = picked
    return probs, index


def _sum_a_range_then_the_bare_range(x: torch.Tensor) -> torch.Tensor:
    m = x.size(0)
    out = torch.zeros([m, 2], dtype=x.dtype, device=x.device)
    for tile_m in hl.tile(m):
        out[tile_m, 0] = (x[tile_m, 0:1] * 0 + hl.arange(200)[None, :]).sum(-1)
    for tile_m in hl.tile(m):
        out[tile_m, 1] = x[tile_m, 0] * 0 + hl.arange(200).sum()
    return out


def _sum_two_ranges_then_a_wide_row(x: torch.Tensor) -> torch.Tensor:
    m = x.size(0)
    out = torch.zeros([m, 3], dtype=x.dtype, device=x.device)
    for tile_m in hl.tile(m):
        out[tile_m, 0] = (x[tile_m, 0:1] * 0 + hl.arange(600)[None, :]).sum(-1)
    for tile_m in hl.tile(m):
        out[tile_m, 1] = (x[tile_m, 0:1] * 0 + hl.arange(200)[None, :]).sum(-1)
    for tile_m in hl.tile(m):
        row = hl.full([1, 1024], 2.0, dtype=x.dtype)
        out[tile_m, 2] = (x[tile_m, 0:1] * 0 + row).sum(-1)
    return out


def _sum_rows(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(0)], dtype=torch.float32, device=x.device)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile, :].to(torch.float32).sum(-1)
    return out


def _sum_rows_against_a_ramp(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(0)], dtype=torch.float32, device=x.device)
    for tile in hl.tile(x.size(0)):
        rdim = hl.zeros([tile, 512]).size(1)
        ramp = hl.arange(rdim).to(torch.float32)
        out[tile] = (x[tile, :] * ramp).sum(-1)
    return out


def _sum_two_rows(
    x: torch.Tensor, y: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    x_sums = torch.empty([x.size(0)], dtype=torch.float32, device=x.device)
    y_sums = torch.empty([y.size(0)], dtype=torch.float32, device=y.device)
    for tile in hl.tile(x.size(0)):
        x_sums[tile] = x[tile, :].sum(-1)
        y_sums[tile] = y[tile, :].sum(-1)
    return x_sums, y_sums


def _sum_rows_by_twos(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(0)], dtype=torch.float32, device=x.device)
    for tile in hl.tile(x.size(0), block_size=2):
        out[tile] = x[tile, :].to(torch.float32).sum(-1)
    return out


def _row_variances(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(0)], dtype=torch.float32, device=x.device)
    for tile in hl.tile(x.size(0)):
        row = x[tile, :].to(torch.float32)
        centered = row - row.mean(-1, keepdim=True)
        out[tile] = (centered * centered).mean(-1)
    return out


def _sum_columns(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(1)], dtype=x.dtype, device=x.device)
    for tile_n in hl.tile(x.size(1)):
        out[tile_n] = x[:, tile_n].float().sum(0).to(x.dtype)
    return out


def _bind_with_overrides(
    fn: Callable[..., object],
    args: tuple[torch.Tensor, ...],
    overrides: dict[str, object],
    *,
    static_shapes: bool = True,
) -> Any:
    """``fn`` bound on CPU for the backend under test with
    ``autotune_config_overrides=overrides``."""
    kernel = helion.kernel(
        fn,
        backend="cute" if _get_backend() == "cute" else "triton",
        static_shapes=static_shapes,
        autotune_config_overrides=overrides,
    )
    return cpu_bind(kernel, args)


@onlyBackends(["triton", "cute"])
class TestConfigAPI(TestCase):
    def test_num_sm_multiplier_explicit_values_and_search_space(self) -> None:
        spec = ConfigSpec(backend=TritonBackend())
        for value in (1, 3, 128):
            config = helion.Config(
                pid_type="persistent_blocked", num_sm_multiplier=value
            )
            spec.normalize(config)
            self.assertEqual(config.num_sm_multiplier, value)

        for value in (0, 129, 3.0, True):
            with self.subTest(value=value), self.assertRaises(exc.InvalidConfig):
                spec.normalize(
                    helion.Config.from_dict(
                        {
                            "pid_type": "persistent_blocked",
                            "num_sm_multiplier": value,
                        }
                    )
                )

        fragment = spec._flat_fields()["num_sm_multiplier"]
        self.assertIsInstance(fragment, PowerOfTwoFragment)
        assert isinstance(fragment, PowerOfTwoFragment)
        self.assertEqual(
            fragment.search_values(),
            [1, 2, 4, 8, 16, 32, 64, 128],
        )

    def test_maxnreg_explicit_values_and_search_space(self) -> None:
        with (
            patch("helion.autotuner.config_spec.supports_maxnreg", return_value=True),
            patch("helion.autotuner.config_spec._regs_per_block", return_value=65536),
            patch(
                "helion.autotuner.config_spec.warps_to_threads",
                side_effect=lambda num_warps: num_warps * 32,
            ),
        ):
            spec = ConfigSpec(backend=TritonBackend())
            for value in (1, 80, 100, 256):
                config = helion.Config(pid_type="persistent_blocked", maxnreg=value)
                spec.normalize(config)
                self.assertEqual(config.maxnreg, value)

            unlimited = helion.Config.from_dict(
                {"pid_type": "persistent_blocked", "maxnreg": None}
            )
            spec.normalize(unlimited)
            self.assertIsNone(unlimited.maxnreg)

            for value in (0, 257, 32.0, True):
                with self.subTest(value=value), self.assertRaises(exc.InvalidConfig):
                    spec.normalize(
                        helion.Config.from_dict(
                            {"pid_type": "persistent_blocked", "maxnreg": value}
                        )
                    )

            fragment = spec._flat_fields()["maxnreg"]
            self.assertIsInstance(fragment, EnumFragment)
            assert isinstance(fragment, EnumFragment)
            self.assertEqual(fragment.search_values(), [None, 32, 64, 128, 256])

            repaired = helion.Config(
                pid_type="persistent_blocked", num_warps=32, maxnreg=100
            )
            spec.normalize(repaired, _fix_invalid=True)
            self.assertEqual(repaired.maxnreg, 64)

            round_trip = helion.Config.from_json(
                helion.Config(
                    pid_type="persistent_blocked",
                    num_sm_multiplier=3,
                    maxnreg=100,
                ).to_json()
            )
            spec.normalize(round_trip)
            self.assertEqual(round_trip.num_sm_multiplier, 3)
            self.assertEqual(round_trip.maxnreg, 100)

    def test_config_import_path_stability(self) -> None:
        runtime = importlib.import_module("helion.runtime")

        self.assertIs(helion.Config, runtime.Config)
        self.assertIs(helion.Config, helion.runtime.Config)

    @patch("helion.runtime.kernel._amd_base_arch_for_index", lambda index: None)
    def test_cuda_device_capability_specializes_bound_kernel_cache_key(self) -> None:
        @helion.kernel()
        def device_key_kernel(device: hl.constexpr) -> None:
            pass

        device = torch.device("cuda:0")
        # Patch the helion seam (target_device_capability, imported into
        # runtime.kernel) rather than torch.cuda.get_device_capability: the
        # latter is memoized behind _target_device_capability, mirroring the
        # is_hip / _is_hip pattern where tests mock the public wrapper, not
        # the cached inner query.
        with (
            patch(
                "helion.runtime.kernel.target_device_capability", return_value=(9, 0)
            ),
            patch(
                "helion.runtime.kernel.compiler_promotion_specialization_key",
                return_value=(),
            ),
        ):
            sm90_key = device_key_kernel._base_specialization_key((device,))
        with (
            patch(
                "helion.runtime.kernel.target_device_capability",
                return_value=(10, 0),
            ),
            patch(
                "helion.runtime.kernel.compiler_promotion_specialization_key",
                return_value=(),
            ),
        ):
            sm100_key = device_key_kernel._base_specialization_key((device,))

        self.assertEqual(sm90_key[-3:], ("cuda", (9, 0), False))
        self.assertEqual(sm100_key[-3:], ("cuda", (10, 0), False))
        self.assertNotEqual(sm90_key, sm100_key)

        promotion = (("synthetic", "NVIDIA B200"),)
        with (
            patch(
                "helion.runtime.kernel.target_device_capability",
                return_value=(10, 0),
            ),
            patch(
                "helion.runtime.kernel.compiler_promotion_specialization_key",
                return_value=promotion,
            ),
        ):
            promoted_key = device_key_kernel._base_specialization_key((device,))
        self.assertEqual(
            promoted_key[-4:],
            ("cuda", (10, 0), promotion, False),
        )

    def test_config_constructor_signature_contains_expected_kwargs(self) -> None:
        # Keep this list in sync with public kwargs; removal/rename should fail tests
        expected = {
            "block_sizes",
            "num_threads",
            "loop_orders",
            "flatten_loops",
            "l2_groupings",
            "reduction_loops",
            "range_unroll_factors",
            "range_warp_specializes",
            "range_num_stages",
            "range_multi_buffers",
            "range_flattens",
            "static_ranges",
            "pallas_load_buffer_count",
            "load_eviction_policies",
            "load_cache_modifiers",
            "store_cache_modifiers",
            "cute_async_load_stages",
            "cute_async_load_lookahead",
            "cute_async_load_group_rows",
            "cute_async_load_cache",
            "cute_async_store_policy",
            "cute_bf16x2_recurrence",
            "cute_proven_bounds",
            "cute_affine_scan_schedule",
            "cute_packet_prefetch",
            "num_warps",
            "num_stages",
            "pid_type",
            "cross_loop_pipeline",
            "host_tensor_descriptors",
            "indexing",
        }
        compiler_internal = {
            "cute_chunk_recurrence_dv_partitions",
            "cute_chunk_recurrence_register_cap",
            "cute_chunk_prepare_schedule",
        }

        sig = inspect.signature(helion.Config.__init__)
        kwonly = {
            name
            for name, p in sig.parameters.items()
            if p.kind is inspect.Parameter.KEYWORD_ONLY
        }
        # Expected kwargs must be present as keyword-only
        self.assertTrue(expected.issubset(kwonly))
        self.assertTrue(compiler_internal.isdisjoint(kwonly))

    def test_cross_loop_pipeline_is_an_admitted_triton_field(self) -> None:
        from helion.autotuner.config_generation import ConfigGeneration

        self.assertEqual(helion.Config().cross_loop_pipeline, "barrier")
        self.assertEqual(
            helion.Config(cross_loop_pipeline="dynamic").cross_loop_pipeline,
            "dynamic",
        )

        with patch("helion._compat.is_hip", return_value=False):
            spec = ConfigSpec(backend=TritonBackend())
            self.assertTrue(spec.supports_config_key("cross_loop_pipeline"))
            self.assertNotIn("cross_loop_pipeline", spec._flat_fields())
            with self.assertRaisesRegex(
                exc.InvalidConfig,
                "only for kernels with compiler-inferred cross-loop dependencies",
            ):
                spec.normalize(helion.Config(cross_loop_pipeline="barrier"))

            spec.enable_cross_loop_pipeline()
            field = spec._flat_fields()["cross_loop_pipeline"]
            self.assertIsInstance(field, EnumFragment)
            assert isinstance(field, EnumFragment)
            self.assertIs(field, spec.cross_loop_pipeline)
            self.assertEqual(field.choices, ("barrier", "static", "dynamic"))
            self.assertEqual(
                spec.default_config()["cross_loop_pipeline"],
                "barrier",
            )

            dynamic_config = spec.default_config()
            dynamic_config.config["cross_loop_pipeline"] = "dynamic"
            spec.normalize(dynamic_config)
            generation = ConfigGeneration(spec)
            round_trip = generation.unflatten(generation.flatten(dynamic_config))
            self.assertEqual(
                round_trip["cross_loop_pipeline"],
                "dynamic",
            )

            with self.assertRaisesRegex(
                exc.InvalidConfig,
                "must be one of",
            ):
                spec.normalize(
                    helion.Config.from_dict({"cross_loop_pipeline": "unknown"})
                )

    def test_retired_pipeline_drops_a_saved_value(self) -> None:
        """A kernel whose only cross-loop dependencies were a prefetch-only
        root's loads offers no cross_loop_pipeline: a config saved before
        still normalizes, without the key and with a warning."""
        with patch("helion._compat.is_hip", return_value=False):
            spec = ConfigSpec(backend=TritonBackend())
            spec.cross_loop_pipeline_retired = True
            config = helion.Config(
                cross_loop_pipeline="static", pid_type="persistent_blocked"
            )
            with self.assertLogs("helion.autotuner.config_spec", "WARNING") as logs:
                spec.normalize(config)
            self.assertNotIn("cross_loop_pipeline", config)
            self.assertIn(
                "Ignoring cross_loop_pipeline='static'", "\n".join(logs.output)
            )
            # On Gluon a saved cross_loop_tmem_prefetch, whose candidates exist
            # only under the pipeline, goes too, with or without it.
            spec = ConfigSpec(backend=GluonBackend())
            spec.cross_loop_pipeline_retired = True
            for config, fix in (
                (
                    helion.Config(
                        cross_loop_pipeline="dynamic",
                        cross_loop_tmem_prefetch=[4],
                        pid_type="persistent_blocked",
                    ),
                    False,
                ),
                (
                    helion.Config(
                        cross_loop_pipeline="dynamic",
                        cross_loop_tmem_prefetch=[4],
                        pid_type="persistent_blocked",
                    ),
                    True,  # the autotuner's fixing path drops them the same way
                ),
                (
                    helion.Config(
                        cross_loop_tmem_prefetch=[4], pid_type="persistent_blocked"
                    ),
                    False,
                ),
            ):
                with self.assertLogs("helion.autotuner.config_spec", "WARNING") as logs:
                    spec.normalize(config, _fix_invalid=fix)
                self.assertNotIn("cross_loop_pipeline", config)
                self.assertEqual(config.get("cross_loop_tmem_prefetch", []), [])
                self.assertIn(
                    "cross_loop_tmem_prefetch=[4]: this kernel",
                    "\n".join(logs.output),
                )

    def test_legacy_cross_loop_schedule_normalizes_to_pipeline(self) -> None:
        with patch("helion._compat.is_hip", return_value=False):
            spec = ConfigSpec(backend=TritonBackend())
            spec.enable_cross_loop_pipeline()

            barrier = helion.Config.from_dict({"cross_loop_schedule": "barrier"})
            spec.normalize(barrier)
            self.assertNotIn("cross_loop_schedule", barrier)
            self.assertEqual(barrier["cross_loop_pipeline"], "barrier")

            static = helion.Config.from_dict({"cross_loop_schedule": "static_pipeline"})
            spec.normalize(static)
            self.assertNotIn("cross_loop_schedule", static)
            self.assertEqual(static["cross_loop_pipeline"], "static")

            matching = helion.Config.from_dict(
                {
                    "cross_loop_schedule": "static_pipeline",
                    "cross_loop_pipeline": "static",
                }
            )
            spec.normalize(matching)
            self.assertNotIn("cross_loop_schedule", matching)
            self.assertEqual(matching["cross_loop_pipeline"], "static")

            with self.assertRaisesRegex(exc.InvalidConfig, "conflicting"):
                spec.normalize(
                    helion.Config.from_dict(
                        {
                            "cross_loop_schedule": "static_pipeline",
                            "cross_loop_pipeline": "dynamic",
                        }
                    )
                )

            with self.assertRaisesRegex(exc.InvalidConfig, "must be one of"):
                spec.normalize(
                    helion.Config.from_dict({"cross_loop_schedule": "unknown"})
                )

    def test_legacy_cross_loop_schedule_keeps_dependency_gate(self) -> None:
        with patch("helion._compat.is_hip", return_value=False):
            spec = ConfigSpec(backend=TritonBackend())
            with self.assertRaisesRegex(
                exc.InvalidConfig,
                "only for kernels with compiler-inferred cross-loop dependencies",
            ):
                spec.normalize(
                    helion.Config.from_dict({"cross_loop_schedule": "static_pipeline"})
                )

    def test_saved_reduction_loops_entries_of_retired_slots(self) -> None:
        # A reduction dim an older version offered a loop and this version
        # keeps persistent keeps its reduction_loops slot, pinned to None, so
        # the configs that version saved line up with this version's by
        # position, also with trailing entries left off.  Any chunk for a
        # pinned slot keeps the reduction persistent: no smaller loop over
        # such a dim compiled or computed the right results then.
        def spec_with(sizes: list[int], retired: set[int]) -> ConfigSpec:
            spec = ConfigSpec(backend=TritonBackend())
            for block_id, size in enumerate(sizes):
                spec.reduction_loops.append(
                    ReductionLoopSpec(
                        block_id=block_id,
                        size_hint=size,
                        persistent_reason="retired" if block_id in retired else None,
                    )
                )
            return spec

        wide = [200, 2097152, 1024]
        two_retired = [200, 2097152, 300, 1024]
        with patch("helion._compat.is_hip", return_value=False):
            for sizes, retired, saved, expected in (
                ([200], {0}, [None], [None]),
                ([200], {0}, [256], [None]),
                ([200], {0}, [512], [None]),
                # Each entry keeps its dim: 64 chunks the 2097152-wide one.
                (wide, {0}, [None, 64, None], [None, 64, None]),
                (wide, {0}, [256, 64, 512], [None, 64, 512]),
                ([2097152, 200, 1024], {1}, [64, None, 128], [64, None, 128]),
                ([200], {0}, [64], [None]),
                (wide, {0}, [64, 64, None], [None, 64, None]),
                # Trailing entries left off take their defaults.
                (wide, {0}, [None, 64], [None, 64, None]),
                (two_retired, {0, 2}, [None, 64, None], [None, 64, None, None]),
            ):
                with self.subTest(saved=saved):
                    config = spec_with(sizes, retired).normalized_config(
                        {"reduction_loops": saved}
                    )
                    self.assertEqual(config.reduction_loops, expected)
            # A config longer than the older versions' is rejected.
            with self.assertRaisesRegex(exc.InvalidConfig, "Too many values"):
                spec_with(wide, {0}).normalized_config(
                    {"reduction_loops": [None, 64, None, None]}
                )

    @skipIfRefEager("ref mode has no config spec or reduction-loop slots")
    def test_reduction_loops_override_of_none_is_honored(self) -> None:
        # autotune_config_overrides={"reduction_loops": [None]}, or the scalar
        # {"reduction_loop": None}, keeps the row in one block.  CuTe's thread
        # budget used to roll the row of 1536, past its 1024 reduction
        # threads, into chunks of 1024 (ConfigSpec.normalize()), also in the
        # search's configs after the override was merged, and effort "none"
        # ran the default, which rolls it; the scalar clashed with the list a
        # generated config holds ("Cannot specify both").  Now the default
        # and the generated configs hold None, and no thread budget rolls a
        # config's None.  A config that gives a chunk, explicit or saved,
        # keeps it.  Without the override, configs load as before (CuTe rolls
        # a None).  A kernel whose reduction Helion cannot roll has no slot:
        # the override's None is met there rather than rejected.
        cute = _get_backend() == "cute"
        with cpu_render_target():
            for overrides in (
                {},
                {"reduction_loops": [None]},
                {"reduction_loop": None},
            ):
                bound = _bind_with_overrides(
                    _sum_rows, (torch.empty(16, 1536),), overrides
                )
                spec = bound.config_spec
                default = spec.default_config()
                explicit = {"block_sizes": default.block_sizes}
                chunk = spec.normalized_config({**explicit, "reduction_loops": [256]})
                given = spec.normalized_config({**explicit, "reduction_loops": [None]})
                generated = spec.create_config_generation(overrides=overrides or None)
                drawn = [generated.random_config().reduction_loops for _ in range(8)]
                code = bound.to_code(default) if cute else ""
                with self.subTest(overrides=overrides):
                    self.assertEqual(
                        [slot.override_persistent for slot in spec.reduction_loops],
                        [bool(overrides)],
                    )
                    self.assertEqual(chunk.reduction_loops, [256])
                    if overrides:
                        self.assertEqual(default.reduction_loops, [None])
                        self.assertEqual(given.reduction_loops, [None])
                        self.assertEqual(drawn, [[None]] * 8)
                        if cute:
                            # The row in one block: each thread's lanes, no loop
                            # over chunks.
                            self.assertIn("synthetic_lane", code)
                            self.assertNotIn("roffset", code)
                    elif cute:
                        self.assertEqual(default.reduction_loops, [1024])
                        self.assertEqual(given.reduction_loops, [1024])
                        self.assertIn("roffset", code)
            for overrides in ({"reduction_loops": [None]}, {"reduction_loop": None}):
                bound = _bind_with_overrides(
                    _sum_rows_against_a_ramp, (torch.empty(16, 512),), overrides
                )
                spec = bound.config_spec
                with self.subTest(slotless=overrides):
                    self.assertEqual(len(spec.reduction_loops), 0)
                    generated = spec.create_config_generation(overrides=overrides)
                    self.assertNotIn(
                        "reduction_loops", generated.random_config().config
                    )
                    bound.to_code(spec.default_config())

    @skipIfRefEager("ref mode has no config spec or reduction-loop slots")
    def test_reduction_loops_override_names_slots_by_their_config_positions(
        self,
    ) -> None:
        # The override's entries name the reduction_loops slots by their
        # positions in a config, which the layout of older versions' slots
        # reorders (DeviceIR._record_legacy_reduction_loops): the retired
        # slot of the columns marked beside a row sum goes ahead of the sum's
        # slot, and the 2097152-wide row ahead of the branch's 256-wide sum,
        # whose dim was allocated first.  Each entry of None keeps the
        # reduction of its own slot persistent, a chunk loops its own, and the
        # scalar spreads None to every slot.
        x, pos = torch.empty(16, 200), torch.zeros(16, dtype=torch.int64)
        beside = (x, pos, torch.empty(16, 1024))
        branch = (x, pos, torch.empty(16, 256), torch.empty(2, 2097152))
        with cpu_render_target():
            for fn, args, overrides, marked, drawn in (
                (
                    _mark_columns_beside_a_row_sum,
                    beside,
                    {"reduction_loops": [None, 64]},
                    [(200, False), (1024, False)],
                    [None, 64],
                ),
                (
                    _mark_columns_beside_a_row_sum,
                    beside,
                    {"reduction_loop": None},
                    [(200, False), (1024, True)],
                    [None, None],
                ),
                (
                    _count_columns_in_a_branch_beside_row_sums,
                    branch,
                    {"reduction_loops": [64, None]},
                    [(2097152, False), (256, True)],
                    [64, None],
                ),
            ):
                spec = _bind_with_overrides(fn, args, overrides).config_spec
                generated = spec.create_config_generation(overrides=overrides)
                with self.subTest(kernel=fn.__name__, overrides=overrides):
                    self.assertEqual(
                        [
                            (slot.size_hint, slot.override_persistent)
                            for slot in spec.reduction_loops
                        ],
                        marked,
                    )
                    self.assertEqual(generated.random_config().reduction_loops, drawn)

    @skipIfRefEager("ref mode has no config spec or reduction-loop slots")
    def test_reduction_loops_override_of_none_keeps_seeds_and_knobs(self) -> None:
        # The override marks its slots (ReductionLoopSpec.override_persistent)
        # rather than pinning them as a padded range's (persistent_reason),
        # which seeds and knobs read as a dim that never rolls.  Within the
        # reduction threads, where the override's None held before, a kernel
        # keeps the seeds, the search space and the default it has without
        # the override, and a CuTe register tile keeps its fold knob.
        override = {"reduction_loops": [None]}
        with cpu_render_target():
            plain, marked = (
                _bind_with_overrides(
                    _sum_rows, (torch.empty(16, 768),), overrides
                ).config_spec
                for overrides in ({}, override)
            )
            self.assertEqual([slot.pinned for slot in marked.reduction_loops], [False])
            self.assertEqual(marked.compiler_seed_configs, plain.compiler_seed_configs)
            self.assertEqual(marked.default_config(), plain.default_config())
            self.assertEqual(
                *(
                    [
                        (type(fragment), vars(fragment))
                        for fragment in spec.create_config_generation().flat_spec
                    ]
                    for spec in (marked, plain)
                )
            )
            if _get_backend() != "cute":
                return
            for overrides in ({}, override):
                # 8 threads of 4-wide vectors over 32 columns, and 8 threads
                # over the 64 rows: a register tile, which keeps its knobs.
                bound = _bind_with_overrides(
                    _sum_columns, (torch.empty(64, 128),), overrides
                )
                spec = bound.config_spec
                (rows,) = spec.reduction_block_ids
                (columns,) = spec.block_sizes.valid_block_ids()
                config = spec.normalized_config(
                    helion.Config(
                        block_sizes=[32],
                        num_threads=[
                            {columns: 8, rows: 8}.get(block_id, 0)
                            for block_id in spec.num_threads.valid_block_ids()
                        ],
                        reduction_loops=[None],
                        cute_vector_widths=[
                            4 if block_id == columns else 1
                            for block_id in spec.cute_vector_widths.valid_block_ids()
                        ],
                        cute_register_tile_cooperative_fold=True,
                    )
                )
                with self.subTest(overrides=overrides):
                    self.assertEqual(config.reduction_loops, [None])
                    self.assertIs(
                        config.config["cute_register_tile_cooperative_fold"], True
                    )

    @skipIfRefEager("ref mode has no config spec or reduction-loop slots")
    def test_reduction_loops_override_of_none_rolls_where_no_lanes_walk_it(
        self,
    ) -> None:
        # A backend whose persistent reductions cover no more than their
        # threads (Backend.walks_wide_persistent_reductions: FlyDSL, with 64
        # of them) would sum only part of a wider row it kept persistent.
        # The override's None of such a row rolls into chunks as before, with
        # one warning, while that of a row within the threads holds.  CuTe
        # with the lane walk withheld rolls its row of 1536 the same way, in
        # a loop whose chunks cover every column.  A refusal without a
        # message is named by its type.
        logger = "helion.autotuner.config_spec"
        with cpu_render_target():
            spec = ConfigSpec(backend=FlyDSLBackend(), target_device_capability=None)
            spec.block_sizes.append(BlockSizeSpec(block_id=0, size_hint=16))
            for block_id, size in ((1, 1536), (2, 64)):
                spec.reduction_loops.append(
                    ReductionLoopSpec(block_id=block_id, size_hint=size)
                )
            with self.assertLogs(logger, "WARNING") as logs:
                spec.mark_override_persistent_reductions(
                    {"reduction_loops": [None, None]}
                )
            (warning,) = logs.output
            self.assertIn(
                "reduction_loops[0] (1536 wide, past its 64 reduction threads)",
                warning,
            )
            self.assertEqual(
                [slot.override_persistent for slot in spec.reduction_loops],
                [False, True],
            )
            given = spec.normalized_config(
                {"block_sizes": [1], "reduction_loops": [None, None]}
            )
            for config in (spec.default_config(), given):
                self.assertEqual(config.reduction_loops, [64, None])
            with self.assertLogs(logger, "WARNING") as logs:
                spec.warn_override_persistence_refused(AssertionError())
                spec.warn_override_persistence_refused(AssertionError("again"))
            (warning,) = logs.output
            self.assertIn("reduction_loops[1] persistent", warning)
            self.assertIn("(AssertionError)", warning)
            if _get_backend() != "cute":
                return
            override = {"reduction_loops": [None]}
            with (
                patch.object(CuteBackend, "walks_wide_persistent_reductions", False),
                self.assertLogs(logger, "WARNING") as logs,
            ):
                bound = _bind_with_overrides(
                    _sum_rows, (torch.empty(16, 1536),), override
                )
                spec = bound.config_spec
                default = spec.default_config()
                generated = spec.create_config_generation(overrides=override)
                drawn = generated.random_config()
                code = bound.to_code(default)
            self.assertEqual(len(logs.output), 1)
            self.assertEqual(
                [slot.override_persistent for slot in spec.reduction_loops], [False]
            )
            self.assertEqual(default.reduction_loops, [1024])
            self.assertIsNotNone(drawn.reduction_loops[0])
            self.assertRegex(
                code,
                r"for roffset_\d+ in range\(cutlass\.Int32\(0\), cutlass\.Int32\(1536\)",
            )

    @skipIfNotTriton("the tile limit applies where a persistent reduction is one tile")
    @skipIfRefEager("ref mode has no config spec or reduction-loop slots")
    def test_reduction_loops_override_of_none_rolls_a_row_past_the_tile(
        self,
    ) -> None:
        # A Triton persistent reduction is one tile over the row's padded
        # extent, and no tile holds more than 2**20 elements.  The override's
        # None of a row of 2**21 rolls into chunks, with one warning, in the
        # default config, in a given config and in the configs the autotuner
        # generates, which hold the slot's reference chunk rather than the
        # override's None.  A row of 2**20 in tiles of two rows passes the
        # limit too, though the row alone does not: a config whose tile would
        # (all of them, the tiles being fixed) rolls the row, with one
        # warning, as without the override; in tiles of two rows of 4096 the
        # None holds.  (Under dynamic shapes a tile has no size to check:
        # test_reduction_loops_override_of_none_stands_on_a_row_of_runtime_extent.)
        override = {"reduction_loops": [None]}
        logger = "helion.autotuner.config_spec"
        for fn, rows in (
            (_sum_rows, torch.empty(2, 2097152)),
            (_sum_rows_by_twos, torch.empty(2, 1048576)),
        ):
            with cpu_render_target(), self.assertLogs(logger, "WARNING") as logs:
                plain = _bind_with_overrides(fn, (rows,), {}).config_spec
                spec = _bind_with_overrides(fn, (rows,), override).config_spec
                generated = spec.create_config_generation(overrides=override)
                drawn = [generated.random_config().reduction_loops for _ in range(4)]
                default = spec.default_config()
                reference = spec.autotune_reference_config()
                given = spec.normalized_config(
                    {"block_sizes": default.block_sizes, "reduction_loops": [None]}
                )
                # On the modelled device, which the seeds behind a default
                # read where they are ranked.
                plain_default = plain.default_config()
                plain_reference = plain.autotune_reference_config()
            with self.subTest(kernel=fn.__name__):
                self.assertEqual(default, plain_default)
                self.assertEqual(reference, plain_reference)
                self.assertEqual(given.reduction_loops, reference.reduction_loops)
                self.assertIsNotNone(given.reduction_loops[0])
                self.assertEqual(drawn, [reference.reduction_loops] * 4)
                (warning,) = [
                    line for line in logs.output if "autotune_config_overrides" in line
                ]
                self.assertIn("1048576 elements", warning)
        with cpu_render_target():
            spec = _bind_with_overrides(
                _sum_rows_by_twos, (torch.empty(2, 4096),), override
            ).config_spec
            self.assertEqual(spec.default_config().reduction_loops, [None])

    @skipIfNotTriton("the tile limit applies where a persistent reduction is one tile")
    @skipIfRefEager("ref mode has no config spec or reduction-loop slots")
    def test_reduction_loops_override_of_none_stands_on_a_row_of_runtime_extent(
        self,
    ) -> None:
        # Under dynamic shapes the tile of a Triton persistent reduction has
        # no size to check against the 2**20 elements of a tile: later calls
        # may lengthen or shorten the row.  Where the reference config loops
        # over the row, the override's None stands, unchecked and without a
        # warning, in the configs the autotuner generates and in a given
        # config, as a given None does without the override, and the default
        # config is the one without the override.  So a row of 8192, which
        # the reference config loops over in chunks of 4096 and the default
        # config keeps persistent, gets no less persistence from the
        # override.  A row of 2**20 in tiles of two rows holds the None too:
        # Triton's compiler refuses its tile at this extent, as it refuses a
        # given None there without the override.
        override = {"reduction_loops": [None]}
        for fn, rows in (
            (_sum_rows, torch.empty(16, 8192)),
            (_sum_rows_by_twos, torch.empty(2, 1048576)),
        ):
            with (
                cpu_render_target(),
                patch("helion.autotuner.config_spec.log.warning") as warning,
            ):
                plain = _bind_with_overrides(
                    fn, (rows,), {}, static_shapes=False
                ).config_spec
                spec = _bind_with_overrides(
                    fn, (rows,), override, static_shapes=False
                ).config_spec
                generated = spec.create_config_generation(overrides=override)
                drawn = [generated.random_config().reduction_loops for _ in range(4)]
                default = spec.default_config()
                given = spec.normalized_config(
                    {"block_sizes": default.block_sizes, "reduction_loops": [None]}
                )
                # On the modelled device, which the seeds behind a default
                # read where they are ranked.
                plain_default = plain.default_config()
            with self.subTest(kernel=fn.__name__):
                (slot,) = spec.reduction_loops
                self.assertFalse(slot.override_persistent)
                self.assertNotIn(
                    slot.block_id, spec.persistent_reduction_numel_constraints
                )
                self.assertIsNotNone(
                    spec.autotune_reference_config().reduction_loops[0]
                )
                self.assertEqual(default, plain_default)
                self.assertEqual(given.reduction_loops, [None])
                self.assertEqual(drawn, [[None]] * 4)
                self.assertFalse(
                    [
                        call
                        for call in warning.call_args_list
                        if "autotune_config_overrides" in str(call.args[0])
                    ]
                )
        # A row past the 2**20 elements of a tile when the kernel binds rolls,
        # with the warning, as a static one does: Triton's compiler refuses a
        # persistent tile at that extent.
        with (
            cpu_render_target(),
            patch("helion.autotuner.config_spec.log.warning") as warning,
        ):
            spec = _bind_with_overrides(
                _sum_rows, (torch.empty(2, 2**21),), override, static_shapes=False
            ).config_spec
            generated = spec.create_config_generation(overrides=override)
            drawn = [generated.random_config().reduction_loops for _ in range(4)]
        (slot,) = spec.reduction_loops
        self.assertFalse(slot.override_persistent)
        self.assertNotIn(None, [loops[0] for loops in drawn])
        self.assertTrue(
            [
                call
                for call in warning.call_args_list
                if "autotune_config_overrides" in str(call.args[0])
            ]
        )

    @skipUnlessBackends(["cute"])
    @skipIfRefEager("ref mode has no config spec or reduction-loop slots")
    def test_reduction_loops_override_of_none_rolls_where_its_config_is_refused(
        self,
    ) -> None:
        # Where the backend refuses a config that keeps the override's None,
        # and takes it rolled as without the override, that config rolls,
        # with one warning per binding:
        # - its render: CuTe lays out one laned persistent row per loop, and
        #   the sum over 2048 columns, which has no slot, always walks lanes,
        #   so the 1536-wide sum kept persistent beside it makes the lowering
        #   refuse the kernel ("nested reduction has no complete
        #   enclosing-lane schedule").  The default config, which reads None,
        #   renders the code of the kernel without the override.
        # - its normalization: 1024 rows of a block on 1024 threads leave a
        #   persistent row no thread, a given config that the thread budget
        #   makes valid by rolling it, and so do the generated configs of an
        #   override that pins those blocks and threads.
        logger = "helion.autotuner.config_spec"
        override = {"reduction_loops": [None]}
        pinned = {"block_sizes": [1024], "num_threads": [1024, 0]}
        args = (torch.empty(16, 1536), torch.empty(16, 2048))
        with cpu_render_target():
            plain = _bind_with_overrides(_sum_two_rows, args, {})
            bound = _bind_with_overrides(_sum_two_rows, args, override)
            default = bound.config_spec.default_config()
            with self.assertLogs(logger, "WARNING") as logs:
                code = bound.to_code(default)
                again = bound.to_code(default)
            self.assertEqual(default.reduction_loops, [None])
            self.assertEqual(code, plain.to_code(plain.config_spec.default_config()))
            self.assertEqual(again, code)
            (warning,) = logs.output
            self.assertIn(
                "nested reduction has no complete enclosing-lane schedule", warning
            )
            rows = (torch.empty(8192, 1536),)
            spec = _bind_with_overrides(_sum_rows, rows, override).config_spec
            with self.assertLogs(logger, "WARNING") as logs:
                given = spec.normalized_config({**pinned, "reduction_loops": [None]})
            self.assertEqual(given.reduction_loops, [1024])
            (warning,) = logs.output
            self.assertIn("has no thread budget left", warning)
            spec = _bind_with_overrides(
                _sum_rows, rows, {**override, **pinned}
            ).config_spec
            generated = spec.create_config_generation(overrides={**override, **pinned})
            with self.assertLogs(logger, "WARNING") as logs:
                drawn = [generated.random_config().reduction_loops for _ in range(4)]
            self.assertEqual(drawn, [[1024]] * 4)
            self.assertEqual(len(logs.output), 1)

    @skipIfNotTriton("the promoted seed asserted is one of the Triton heuristics'")
    @skipIfRefEager("ref mode has no config spec or reduction-loop slots")
    def test_reduction_loops_override_of_none_holds_over_a_promoted_chunk(
        self,
    ) -> None:
        # The Triton heuristics promote a seed that rolls the variances of
        # rows of 65536 into chunks to the default config, which effort
        # "none" runs: the override's None holds over that chunk.
        x = torch.empty(64, 65536, dtype=torch.bfloat16)
        with cpu_render_target():
            for overrides in ({}, {"reduction_loops": [None]}):
                spec = _bind_with_overrides(_row_variances, (x,), overrides).config_spec
                promoted = spec.compiler_default_config
                with self.subTest(overrides=overrides):
                    self.assertIsNotNone(promoted)
                    (chunk,) = promoted.reduction_loops
                    self.assertIsNotNone(chunk)
                    self.assertEqual(
                        spec.default_config().reduction_loops,
                        [None] if overrides else [chunk],
                    )

    @skipIfNotTriton("Triton configs are the saved configs that must keep loading")
    @skipIfRefEager("ref mode has no config spec or reduction-loop slots")
    def test_saved_reduction_loops_of_dims_now_kept_persistent_load(self) -> None:
        # Older versions offered a reduction loop to the row's dim beside a
        # free hl.arange of its size (no chunk size of it compiled) and to the
        # power-of-two dim a reduction over the range's subscript got, after
        # the full slices' dims.  This version keeps both reductions
        # persistent in slots pinned to None, and the configs older versions
        # saved, full or trimmed, load with each entry at its own dim.  The
        # row of 2097152 is too wide for a persistent reduction, so it needs
        # the saved chunk of 64 that follows the retired dim's entry.  Beside
        # a row sum in the same loop, the row's dim took the loop's graph
        # from the sum's: the configs then have one entry, which stays at the
        # row's slot, and the sum's slot follows it.
        mark, mark_then_sums = host_arange_mark, host_arange_mark_then_row_sums
        mark_beside_sum = _mark_columns_beside_a_row_sum
        x, pos = torch.empty(16, 200), torch.zeros(16, dtype=torch.int64)
        wide, medium = torch.empty(2, 2097152), torch.empty(4, 1024)
        with cpu_render_target():
            bound = {
                fn: cpu_bind(
                    helion.kernel(fn, backend="triton", static_shapes=True), args
                )
                for fn, args in (
                    (mark, (x, pos)),
                    (mark_then_sums, (x, pos, wide, medium)),
                    (_count_columns_then_sum_rows, (x, pos, wide, medium)),
                    (mark_beside_sum, (x, pos, torch.empty(16, 1024))),
                )
            }
            for fn, pinned in (
                (mark, [True]),
                (mark_then_sums, [True, False, False]),
                (_count_columns_then_sum_rows, [False, False, True]),
                (mark_beside_sum, [True, False]),
            ):
                slots = bound[fn].config_spec.reduction_loops
                self.assertEqual([spec.pinned for spec in slots], pinned)
            for fn, saved, expected in (
                (mark, [None], [None]),
                (mark, [256], [None]),
                (mark, [512], [None]),
                (mark_then_sums, [None, 64, None], [None, 64, None]),
                (mark_then_sums, [None, 64], [None, 64, None]),
                (_count_columns_then_sum_rows, [64, None, None], [64, None, None]),
                (_count_columns_then_sum_rows, [64], [64, None, None]),
                (mark_beside_sum, [None], [None, None]),
                (mark_beside_sum, [None, 64], [None, 64]),
                # A chunk for a retired slot, which never compiled, keeps the
                # reduction persistent.
                (mark, [64], [None]),
                (mark_then_sums, [64, None, None], [None, None, None]),
                (_count_columns_then_sum_rows, [None, None, 64], [None, None, None]),
                (mark_beside_sum, [64], [None, None]),
            ):
                spec = bound[fn].config_spec
                config = helion.Config(
                    block_sizes=[2] * len(spec.block_sizes), reduction_loops=saved
                )
                with self.subTest(kernel=fn.__name__, saved=saved):
                    normalized = spec.normalized_config(config)
                    self.assertEqual(normalized.reduction_loops, expected)
            # The saved chunk of 64 still loops the 2097152-wide row, from the
            # full config and from the trimmed one.
            codes = [
                bound[mark_then_sums].to_triton_code(
                    helion.Config(block_sizes=[2, 2, 2], reduction_loops=saved)
                )
                for saved in ([None, 64, None], [None, 64])
            ]
        for code in codes:
            (block,) = re.findall(
                r"tl\.range\(0, 2097152, (_REDUCTION_BLOCK_\d+)\)", code
            )
            self.assertIn(f"{block} = 64", code)

    def _check_flattened_root_tile(
        self, fn: Callable[..., object], sizes: list[int]
    ) -> None:
        """``fn(x, out)``, which doubles ``x`` in one root tile loop, at
        ``flatten_loops=[True]``: the slot is a choice, and the flattened
        loop walks the loop's elements."""
        args, guard = _guarded_pair()
        with cpu_render_target():
            bound = cpu_bind(helion.kernel(fn, static_shapes=True), args)
            spec = bound.config_spec
            (slot,) = spec.flatten_loops
            self.assertIsInstance(slot._fragment(spec), BooleanFragment)
            asked = helion.Config(block_sizes=sizes, flatten_loops=[True])
            self.assertEqual(spec.normalized_config(asked).flatten_loops, [True])
            code = bound.to_code(asked)
            self.assertNotEqual(code, bound.to_code(helion.Config(block_sizes=sizes)))
        if _get_backend() == "cute":
            # Each thread decodes an element: no index is a multiple of a
            # block size.
            self.assertIn("indices_1 = offsets_0_1 % 32\n", code)
            self.assertIn("indices_0 = offsets_0_1 // 32\n", code)
            return
        with (
            tempfile.TemporaryDirectory() as directory,
            pytest.MonkeyPatch.context() as monkeypatch,
        ):
            interpret_triton_selection(
                code, args, Path(directory) / "kernel.py", monkeypatch
            )
        torch.testing.assert_close(args[1], args[0] * 2.0, rtol=0, atol=0)
        self.assertEqual(int(guard.count_nonzero()), 0)

    @skipIfRefEager("ref mode has no config spec")
    def test_flatten_loops_of_a_tile_with_explicit_block_sizes_walks_its_elements(
        self,
    ) -> None:
        # A guard of the layout that the compiler has: the block_size argument
        # of a flattened root tile is the tile's size.  Read as a step between
        # elements, which it is for hl.grid, each lane would index a tile's
        # begin (2032 of the 2048 elements wrong for sizes of 8 and 16), and
        # the lanes past the last tile would store out of bounds.
        for fn, sizes in (
            (_double_in_tiles_of_explicit_sizes, []),
            (_double_in_tiles_of_one_explicit_size, [16]),
        ):
            with self.subTest(kernel=fn.__name__):
                self._check_flattened_root_tile(fn, sizes)

    @skipIfRefEager("ref mode has no config spec")
    def test_flatten_loops_of_a_tile_with_registered_block_sizes_walks_its_elements(
        self,
    ) -> None:
        # Registered block sizes reach the tile as its block_size argument
        # too.  A guard, as above: read as steps, its lanes would index rows
        # and columns a block size apart, far past the tensor.
        self._check_flattened_root_tile(_double_in_tiles_of_registered_sizes, [8, 16])

    @skipIfNotTriton("runs the loops in Triton's CPU interpreter")
    @skipIfRefEager("ref mode has no config spec")
    def test_flatten_loops_refuses_a_second_loop_over_shared_registered_sizes(
        self,
    ) -> None:
        # Loops that are given the same registered block sizes share one
        # flatten_loops slot, and the dispatch lays out one flattened tile per
        # block tuple.  Two flattened tiles over one tuple would index every
        # load and store by the outer product of their flat lanes: a plain
        # store would repeat the right value, and the accumulating store on
        # 63 x 31, whose blocks end inside a row, would have 465 of its 1953
        # elements wrong.  The second loop is refused, where an assertion of
        # the strategy ended it, and each kernel is right with the slot off.
        def short(value: torch.Tensor) -> torch.Tensor:
            expected = torch.zeros_like(value)
            expected[:-1, :-1] = value[:-1, :-1]
            return expected

        flattened = helion.Config(block_sizes=[8, 16], flatten_loops=[True])
        for fn, shape, other_of in (
            (
                _double_and_add_one_in_loops_sharing_registered_sizes,
                (64, 32),
                lambda x: x + 1.0,
            ),
            (
                _double_and_add_one_in_loops_over_the_sizes_and_over_each,
                (64, 32),
                lambda x: x + 1.0,
            ),
            (
                _double_and_add_one_in_loops_of_two_extents,
                (64, 32),
                lambda x: short(x + 1.0),
            ),
            (
                _double_and_accumulate_in_loops_sharing_registered_sizes,
                (64, 32),
                lambda x: x,
            ),
            (
                _double_and_accumulate_in_loops_sharing_registered_sizes,
                (63, 31),
                lambda x: x,
            ),
        ):
            with self.subTest(fn=fn.__name__, shape=shape):
                x = torch.arange(shape[0] * shape[1], dtype=torch.float32).view(shape)
                args = (x, torch.zeros(shape), torch.zeros(shape))
                with cpu_render_target():
                    bound = cpu_bind(helion.kernel(fn, static_shapes=True), args)
                    self.assertEqual(len(bound.config_spec.flatten_loops), 1)
                    with self.assertRaisesRegex(
                        exc.InvalidConfig, "two loops over the same block sizes"
                    ):
                        bound.to_code(flattened)
                    code = bound.to_code(helion.Config(block_sizes=[8, 16]))
                with (
                    tempfile.TemporaryDirectory() as directory,
                    pytest.MonkeyPatch.context() as monkeypatch,
                ):
                    interpret_triton_selection(
                        code, args, Path(directory) / "kernel.py", monkeypatch
                    )
                torch.testing.assert_close(args[1], x * 2.0, rtol=0, atol=0)
                torch.testing.assert_close(args[2], other_of(x), rtol=0, atol=0)

    @skipIfNotTriton("Triton configs are the saved configs that must keep loading")
    @skipIfRefEager("ref mode has no config spec")
    def test_saved_flatten_loops_of_a_tile_with_explicit_block_sizes_loads(
        self,
    ) -> None:
        # What an older version saved for the tile loop over block sizes of 8
        # and 16 when its search turned flatten_loops on.  That version's
        # kernel had 128 lanes for the 16 tiles of a 64 x 32 tensor, each at
        # a tile's begin: 2032 of the 2048 elements were wrong, and 112
        # stores went past the tensor.  A guard that such a config keeps
        # loading as it was saved, and that its flattened kernel, which walks
        # the loop's elements, is right and stays in bounds.
        saved = helion.Config.from_json(
            '{"flatten_loops": [true], "block_sizes": [], "l2_groupings": [1],'
            ' "loop_orders": [[0, 1]], "range_unroll_factors": [0],'
            ' "range_num_stages": [0], "range_multi_buffers": [null],'
            ' "range_flattens": [null], "num_warps": 4, "num_stages": 1,'
            ' "load_eviction_policies": [""], "indexing": ["pointer", "pointer"],'
            ' "atomic_indexing": [], "pid_type": "flat",'
            ' "range_warp_specializes": []}'
        )
        args, guard = _guarded_pair()
        with cpu_render_target():
            bound = cpu_bind(
                helion.kernel(
                    _double_in_tiles_of_explicit_sizes,
                    backend="triton",
                    static_shapes=True,
                ),
                args,
            )
            loaded = bound.config_spec.normalized_config(saved)
            self.assertEqual(loaded.flatten_loops, [True])
            code = bound.to_code(saved)
            self.assertNotEqual(code, bound.to_code(helion.Config()))
        with (
            tempfile.TemporaryDirectory() as directory,
            pytest.MonkeyPatch.context() as monkeypatch,
        ):
            interpret_triton_selection(
                code, args, Path(directory) / "kernel.py", monkeypatch
            )
        torch.testing.assert_close(args[1], args[0] * 2.0, rtol=0, atol=0)
        self.assertEqual(int(guard.count_nonzero()), 0)

    @skipIfNotTriton("Triton configs are the saved configs that must keep loading")
    @skipIfRefEager("ref mode has no config spec or reduction-loop slots")
    def test_saved_reduction_loops_of_dims_retired_by_either_rule_load(self) -> None:
        # Older versions also offered a loop to a row the rerun check refuses
        # (an atomic whose result a later loop reads, or a row reloaded after
        # the store of zeros), also beside a free hl.arange of its size.  The
        # configs they saved load with each entry at its own dim, also with
        # the last entry left off.  Such a dim's chunk ran, with wrong results,
        # and one for a dim beside a free range never compiled: both keep the
        # reduction persistent.
        x, pos = torch.empty(16, 200), torch.zeros(16, dtype=torch.int64)
        wide, medium = torch.empty(2, 2097152), torch.empty(4, 1024)
        zero_then_mark = _zero_row_then_mark_columns
        mark_sums_atomics = _mark_columns_sum_rows_then_rerun_atomics
        mark_atomics = _mark_columns_beside_rerun_atomics
        with cpu_render_target():
            bound = {
                fn: cpu_bind(
                    helion.kernel(fn, backend="triton", static_shapes=True), args
                )
                for fn, args in (
                    (zero_then_mark, (x, pos)),
                    (mark_sums_atomics, (x, pos, wide, medium)),
                    (mark_atomics, (x, pos, medium)),
                )
            }
            for fn, slots in (
                (zero_then_mark, [(200, True)]),
                (mark_sums_atomics, [(200, True), (2097152, False), (1024, True)]),
                (mark_atomics, [(200, True), (1024, True)]),
            ):
                self.assertEqual(
                    [
                        (spec.size_hint, spec.pinned)
                        for spec in bound[fn].config_spec.reduction_loops
                    ],
                    slots,
                )
            for fn, saved, expected in (
                (zero_then_mark, [None], [None]),
                (mark_sums_atomics, [None, 64, None], [None, 64, None]),
                (mark_sums_atomics, [None, 64], [None, 64, None]),
                (zero_then_mark, [64], [None]),
                (mark_sums_atomics, [None, 64, 16], [None, 64, None]),
                (mark_atomics, [None, 16], [None, None]),
            ):
                spec = bound[fn].config_spec
                config = helion.Config(
                    block_sizes=[2] * len(spec.block_sizes), reduction_loops=saved
                )
                with self.subTest(kernel=fn.__name__, saved=saved):
                    normalized = spec.normalized_config(config)
                    self.assertEqual(normalized.reduction_loops, expected)
            # The trimmed config's 64 still loops the 2097152-wide row.
            code = bound[mark_sums_atomics].to_triton_code(
                helion.Config(block_sizes=[2, 2, 2], reduction_loops=[None, 64])
            )
        (block,) = re.findall(r"tl\.range\(0, 2097152, (_REDUCTION_BLOCK_\d+)\)", code)
        self.assertIn(f"{block} = 64", code)

    @skipIfNotTriton("Triton configs are the saved configs that must keep loading")
    @skipIfRefEager("ref mode has no config spec or reduction-loop slots")
    def test_saved_reduction_loops_where_older_versions_met_the_range(
        self,
    ) -> None:
        # Older versions padded the range's subscript to 256, which joined the
        # sum over r's 256 columns into one dim.  The range read in a branch
        # kept that dim from rolling, so the configs they saved have one
        # entry, for y's 2097152 columns; the r dim rolls now, after it.
        # Beside a full slice of the range's extent in another loop, older
        # versions read the range through the slice's dim, which the range
        # kept persistent, and had no dim of 256: their entries are for the
        # rows of 2097152 and 64 columns.
        x, pos = torch.empty(16, 200), torch.zeros(16, dtype=torch.int64)
        wide = torch.empty(2, 2097152)
        branch = _count_columns_in_a_branch_beside_row_sums
        extent = _count_columns_then_sum_rows_of_their_extent
        with cpu_render_target():
            bound = {
                fn: cpu_bind(
                    helion.kernel(fn, backend="triton", static_shapes=True), args
                )
                for fn, args in (
                    (branch, (x, pos, torch.empty(16, 256), wide)),
                    (extent, (x, pos, wide)),
                )
            }
            for fn, slots in (
                (branch, [(2097152, False), (256, False)]),
                (extent, [(2097152, False), (64, False)]),
            ):
                self.assertEqual(
                    [
                        (spec.size_hint, spec.pinned)
                        for spec in bound[fn].config_spec.reduction_loops
                    ],
                    slots,
                )
            for fn, saved, expected in (
                (branch, [64], [64, None]),
                (extent, [64, 32], [64, 32]),
                (extent, [None, 32], [None, 32]),
            ):
                spec = bound[fn].config_spec
                config = helion.Config(
                    block_sizes=[2] * len(spec.block_sizes), reduction_loops=saved
                )
                with self.subTest(kernel=fn.__name__, saved=saved):
                    normalized = spec.normalized_config(config)
                    self.assertEqual(normalized.reduction_loops, expected)
            # The saved 64 loops the 2097152-wide row, too wide to stay
            # persistent.
            spec = bound[branch].config_spec
            code = bound[branch].to_triton_code(
                helion.Config(
                    block_sizes=[2] * len(spec.block_sizes), reduction_loops=[64]
                )
            )
        (block,) = re.findall(r"tl\.range\(0, 2097152, (_REDUCTION_BLOCK_\d+)\)", code)
        self.assertIn(f"{block} = 64", code)

    @skipIfNotTriton("Triton configs are the saved configs that must keep loading")
    @skipIfRefEager("ref mode has no config spec or reduction-loop slots")
    def test_saved_reduction_loops_of_a_range_typed_before_a_full_slice(
        self,
    ) -> None:
        # Typed before a full slice of its extent in the same loop, the
        # range's subscript kept its padded 256 in older versions, and its sum
        # had a dim of 256 with a slot of its own, also with the slice in a
        # branch or an inner loop.  The range and the slice share one dim of
        # 200 now, which keeps that slot, pinned.  So does a range subscripted
        # on two axes, a causal mask: its dim takes both and the slice's two,
        # where older versions had literal 256s.  Typed after the slice, the
        # range read the slice's dim then too, which the free range keeps
        # persistent: no slot.  A sum over the bare range joins the range's
        # dim as well, but only a slice gave older versions' range the
        # slice's dim, so the subscripted range's sum keeps its slot; and a
        # padded 1024 that a later row of 1024 joined keeps the position
        # older versions allocated it at, ahead of the 256 after it.
        x, pos = torch.empty(16, 200), torch.zeros(16, dtype=torch.int64)
        wide = torch.empty(2, 2097152)
        with cpu_render_target():
            for fn, args, slots in (
                (_count_columns_then_sum_their_rows, (x, pos), [(200, True)]),
                (_sum_rows_then_count_their_columns, (x, pos), []),
                (
                    _mark_columns_then_add_rows_in_a_branch,
                    (x, pos, wide),
                    [(2097152, False), (200, True)],
                ),
                (
                    _mark_columns_then_add_rows_in_a_loop,
                    (x, pos, wide),
                    [(2097152, False), (200, True)],
                ),
                (
                    _mask_rows_causally_then_sum_them,
                    (torch.empty(4, 200, 200),),
                    [(200, True)],
                ),
                (_sum_a_range_then_the_bare_range, (x,), [(200, True)]),
                (_sum_two_ranges_then_a_wide_row, (x,), [(1024, False), (200, True)]),
            ):
                spec = cpu_bind(
                    helion.kernel(fn, backend="triton", static_shapes=True), args
                ).config_spec
                with self.subTest(kernel=fn.__name__):
                    self.assertEqual(
                        [
                            (slot.size_hint, slot.pinned)
                            for slot in spec.reduction_loops
                        ],
                        slots,
                    )
                    # The entries older versions saved load by position; a
                    # pinned slot's entry runs persistent.
                    config = helion.Config(
                        block_sizes=[2] * len(spec.block_sizes),
                        reduction_loops=[64] * len(slots),
                    )
                    self.assertEqual(
                        spec.normalized_config(config).reduction_loops,
                        [None if pinned else 64 for _, pinned in slots],
                    )

    @skipIfRefEager("ref mode has no config spec or reduction-loop slots")
    def test_reductions_over_selected_ranks_stay_in_one_block(self) -> None:
        # The softmax over the top 50 of a row, as in top-k sampling. The
        # selection yields its 50 values at once. CuTe's default used to
        # loop over 32 of them at a time, a kernel it refuses to generate
        # ("torch.topk output that feeds anything but a store"). Triton's
        # config with that loop added all 50 values in each iteration:
        #     for roffset_2 in tl.range(0, 50, _REDUCTION_BLOCK_2):
        #         sum_1_acc = sum_1_acc + topk_values
        # The slot stays for the configs that were saved with one.
        x = torch.empty(64, 1024)
        for backend in ("triton", "cute"):
            with self.subTest(backend=backend), cpu_render_target():
                kernel = helion.kernel(
                    _normalize_selected_values,
                    backend=backend,
                    autotune_effort="none",
                    static_shapes=True,
                )
                bound = cpu_bind(kernel, (x,))
                (slot,) = bound.config_spec.reduction_loops
                self.assertTrue(slot.pinned)
                self.assertEqual(slot.size_hint, 50)
                config = bound.config_spec.default_config().config
                self.assertEqual(config["reduction_loops"], [None])
                code = bound.to_code(helion.Config(**config))
                saved = helion.Config(**{**config, "reduction_loops": [32]})
                self.assertEqual(bound.to_code(saved), code)

    @skipIfRefEager("ref mode has no config spec or reduction-loop slots")
    def test_reduction_loop_slots_line_up_with_origin_main(self) -> None:
        # The sizes of the reduction_loops slots origin/main (415adfb59) gave
        # these kernels, recorded by binding them there.  The configs it saved
        # must keep loading with each entry at its dim: the same number of
        # slots, and a slot this version does not pin naming a dim of the old
        # size.  A pinned slot (a dim kept persistent) may name another size,
        # the range's 200 for the padded 256.
        x, pos = torch.empty(16, 200), torch.zeros(16, dtype=torch.int64)
        wide, medium = torch.empty(2, 2097152), torch.empty(4, 1024)
        cases = (
            (
                _count_columns_then_sum_rows,
                (x, pos, wide, medium),
                [2097152, 1024, 256],
            ),
            (_count_columns_then_sum_their_rows, (x, pos), [256]),
            (_mark_columns_beside_rerun_atomics, (x, pos, medium), [200, 1024]),
            (
                _mark_columns_sum_rows_then_rerun_atomics,
                (x, pos, wide, medium),
                [200, 2097152, 1024],
            ),
            (_mark_columns_then_add_rows_in_a_branch, (x, pos, wide), [2097152, 256]),
            (_mark_columns_then_add_rows_in_a_loop, (x, pos, wide), [2097152, 256]),
            (_mask_rows_causally_then_sum_them, (torch.empty(4, 200, 200),), [256]),
            (_sum_rows_then_count_their_columns, (x, pos), []),
            (_zero_row_then_mark_columns, (x, pos), [200]),
            (_sum_a_range_then_the_bare_range, (x,), [256]),
            (_sum_two_ranges_then_a_wide_row, (x,), [1024, 256]),
            (grid_pick_column, (x, pos), [256]),
            (host_arange_mark, (x, pos), [200]),
            (
                host_arange_mark_then_row_sums,
                (x, pos, wide, medium),
                [200, 2097152, 1024],
            ),
        )
        with cpu_render_target():
            for fn, args, origin_main in cases:
                spec = cpu_bind(
                    helion.kernel(fn, backend="triton", static_shapes=True), args
                ).config_spec
                with self.subTest(kernel=fn.__name__):
                    slots = list(spec.reduction_loops)
                    self.assertEqual(len(slots), len(origin_main))
                    for slot, size in zip(slots, origin_main, strict=True):
                        if not slot.pinned:
                            self.assertEqual(slot.size_hint, size)

    @skipIfNotTriton("The code and slots asserted are Triton's")
    @skipIfRefEager("ref mode has no config spec or reduction-loop slots")
    def test_load_typed_before_the_range_subscript_shares_its_dim(self) -> None:
        # The load over the range is typed before the subscript names the
        # extent of 200, with the padded 256, and the op between them pinned
        # the subscript's dim to 256 (CuTe then refused a sum over the two
        # dims).  Device IR tracing gives the load and the subscript one dim
        # of 200, as when the subscript comes first, with no reduction loop:
        # the range stays outside it.  Older configs had one for the 256,
        # whose slot stays, pinned to None.
        x, pos = torch.empty(16, 200), torch.zeros(16, dtype=torch.int64)
        with cpu_render_target():
            bound = cpu_bind(
                helion.kernel(grid_pick_column, backend="triton", static_shapes=True),
                (x, pos),
            )
            code = bound.to_code(bound.config_spec.default_config())
            spec = bound.config_spec
            saved = spec.normalized_config(helion.Config(reduction_loops=[None]))
        (rdim,) = [info for info in bound.env.block_sizes if info.reduction]
        self.assertEqual(rdim.size, 200)
        self.assertEqual(
            [
                (slot.block_id, slot.size_hint, slot.pinned)
                for slot in spec.reduction_loops
            ],
            [(rdim.block_id, 200, True)],
        )
        self.assertEqual(saved.reduction_loops, [None])
        self.assertRegex(code, r"mask_\d+ = indices_\d+ < 200")
        # That mask covers the range's padding lanes, so neither the load
        # through the range nor the sum over it masks them again.
        self.assertNotIn("tl.arange(0, 256) < 200", code)

    def test_cross_loop_pipeline_is_barrier_and_static_on_amd(self) -> None:
        with patch("helion._compat.is_hip", return_value=True):
            backend = TritonBackend()
            # Barrier mode lowers to portable Triton (grid barrier plus a
            # cooperative launch) and static mode's counter waits lower to
            # acquire-atomic polls; only dynamic keeps PTX waits.
            self.assertEqual(backend.cross_loop_pipelines(), ("barrier", "static"))
            spec = ConfigSpec(backend=backend)
            self.assertTrue(spec.supports_config_key("cross_loop_pipeline"))
            spec.enable_cross_loop_pipeline(choices=backend.cross_loop_pipelines())
            fragment = spec._flat_fields()["cross_loop_pipeline"]
            self.assertIsInstance(fragment, EnumFragment)
            assert isinstance(fragment, EnumFragment)
            self.assertEqual(fragment.choices, ("barrier", "static"))
            # The in-band multi-rank transport is still NVIDIA-only.
            self.assertFalse(spec.supports_config_key("cross_loop_transport"))

    def test_cross_loop_pipeline_is_not_supported_on_xpu(self) -> None:
        with patch("helion._compat.is_hip", return_value=False):
            spec = ConfigSpec(
                backend=TritonBackend(),
                device=torch.device("xpu"),
                num_sm=1,
            )
            self.assertFalse(spec.supports_config_key("cross_loop_pipeline"))

    def test_host_tensor_descriptors_require_cuda_host_support(self) -> None:
        with patch(
            "helion._compat.supports_host_tensor_descriptor",
            return_value=True,
        ):
            cuda_spec = ConfigSpec(
                backend=TritonBackend(),
                device=torch.device("cuda"),
                num_sm=1,
                target_device_capability=(9, 0),
            )
            xpu_spec = ConfigSpec(
                backend=TritonBackend(),
                device=torch.device("xpu"),
                num_sm=1,
            )
            self.assertTrue(cuda_spec.supports_config_key("host_tensor_descriptors"))
            self.assertFalse(xpu_spec.supports_config_key("host_tensor_descriptors"))
            pre_hopper_spec = ConfigSpec(
                backend=TritonBackend(),
                device=torch.device("cuda"),
                num_sm=1,
                target_device_capability=(8, 0),
            )
            self.assertFalse(
                pre_hopper_spec.supports_config_key("host_tensor_descriptors")
            )

        with patch(
            "helion._compat.supports_host_tensor_descriptor",
            return_value=False,
        ):
            cuda_spec = ConfigSpec(
                backend=TritonBackend(),
                device=torch.device("cuda"),
                num_sm=1,
                target_device_capability=(9, 0),
            )
            self.assertFalse(cuda_spec.supports_config_key("host_tensor_descriptors"))

    def test_host_tensor_descriptors_autotune_and_normalize(self) -> None:
        with patch(
            "helion._compat.supports_host_tensor_descriptor",
            return_value=True,
        ):
            spec = ConfigSpec(
                backend=TritonBackend(),
                device=torch.device("cuda"),
                num_sm=1,
                target_device_capability=(9, 0),
            )
            choices = EnumFragment(("pointer", "tensor_descriptor"))
            spec.indexing = ListOf(choices, length=1)
            self.assertIsInstance(
                spec._flat_fields()["host_tensor_descriptors"], BooleanFragment
            )

            pointer = helion.Config(indexing="pointer", host_tensor_descriptors=True)
            spec.normalize(pointer)
            self.assertFalse(pointer.host_tensor_descriptors)

            descriptor = helion.Config(
                indexing="tensor_descriptor", host_tensor_descriptors=True
            )
            spec.normalize(descriptor)
            self.assertTrue(descriptor.host_tensor_descriptors)

            spec.indexing = ListOf(choices, length=0)
            spec.atomic_indexing = ListOf(choices, length=1)
            self.assertIsInstance(
                spec._flat_fields()["host_tensor_descriptors"], BooleanFragment
            )

    def test_cute_chunk_internal_config_mapping_serialization(self) -> None:
        from helion.autotuner.local_cache import parse_cache_entry

        values = {
            "cute_chunk_recurrence_dv_partitions": 4,
            "cute_chunk_recurrence_register_cap": 76,
            "cute_chunk_prepare_schedule": "split_alias_cpc2",
        }
        config = helion.Config.from_dict(values)
        self.assertEqual(dict(config), values)
        self.assertEqual(dict(helion.Config.from_json(config.to_json())), values)
        cache_entry = parse_cache_entry(
            json.dumps(
                {
                    "key": {
                        "fields": {
                            "hardware": "test",
                            "specialization_key": "test",
                            "config_spec_hash": "test",
                        }
                    },
                    "config": config.to_json(),
                    "flat_config": json.dumps([4, 76, "split_alias_cpc2"]),
                }
            )
        )
        self.assertEqual(dict(cache_entry.config), values)

    def test_cute_chunk_recurrence_register_cap_serialization_and_scope(self) -> None:
        from helion._compiler.cute.backend import CuteBackend
        from helion.autotuner.config_generation import ConfigGeneration

        config = helion.Config.from_dict(
            {
                "cute_chunk_recurrence_dv_partitions": 4,
                "cute_chunk_recurrence_register_cap": 76,
            }
        )

        spec = ConfigSpec(backend=CuteBackend())
        with self.assertRaisesRegex(
            exc.InvalidConfig,
            "available only for matched BT16 chunk-recurrence kernels",
        ):
            spec.normalize(config)

        enable_cute_chunk_recurrence_search(spec, preferred_partitions=2)
        field = spec._flat_fields()["cute_chunk_recurrence_register_cap"]
        self.assertIs(field, spec.cute_chunk_recurrence_register_cap)
        self.assertEqual(field.choices, (None, 72, 76, 80))
        self.assertIsNone(
            spec.default_config().config.get("cute_chunk_recurrence_register_cap")
        )
        generation = ConfigGeneration(spec)
        round_trip = generation.unflatten(generation.flatten(config))
        self.assertEqual(round_trip["cute_chunk_recurrence_dv_partitions"], 4)
        self.assertEqual(round_trip["cute_chunk_recurrence_register_cap"], 76)
        with self.assertRaisesRegex(exc.InvalidConfig, "must be one of"):
            spec.normalize(
                helion.Config.from_dict({"cute_chunk_recurrence_register_cap": 64})
            )

        triton_spec = ConfigSpec(backend=TritonBackend())
        with self.assertRaisesRegex(
            exc.InvalidConfig,
            "Unsupported config keys for backend 'triton'",
        ):
            triton_spec.normalize(
                helion.Config.from_dict({"cute_chunk_recurrence_register_cap": 72})
            )

    def test_cute_chunk_recurrence_integer_knobs_require_exact_integers(self) -> None:
        from helion._compiler.cute.backend import CuteBackend

        spec = ConfigSpec(backend=CuteBackend())
        enable_cute_chunk_recurrence_search(spec, preferred_partitions=4)
        for key, value, expected in (
            ("cute_chunk_recurrence_dv_partitions", True, 4),
            ("cute_chunk_recurrence_dv_partitions", 4.0, 4),
            ("cute_chunk_recurrence_register_cap", False, None),
            ("cute_chunk_recurrence_register_cap", 72.0, None),
        ):
            with self.subTest(key=key, value=value):
                config = {key: value}
                with self.assertRaisesRegex(exc.InvalidConfig, "must be one of"):
                    spec.normalize(config)

                spec.normalize(config, _fix_invalid=True)
                self.assertEqual(config[key], expected)

    def test_cute_chunk_prepare_schedule_serialization_and_scope(self) -> None:
        from helion._compiler.cute.backend import CuteBackend

        config = helion.Config.from_dict(
            {"cute_chunk_prepare_schedule": "split_alias_cpc2"}
        )

        spec = ConfigSpec(backend=CuteBackend())
        with self.assertRaisesRegex(
            exc.InvalidConfig,
            "available only for matched BT16 chunk-prepare kernels",
        ):
            spec.normalize(config)

        enable_cute_chunk_prepare_schedule_search(
            spec, preferred_schedule="split_alias_cpc2"
        )
        field = spec._flat_fields()["cute_chunk_prepare_schedule"]
        self.assertIs(field, spec.cute_chunk_prepare_schedule)
        self.assertEqual(
            field.choices,
            (
                "split_alias_cpc2",
                "split_alias_cpc1",
                "split_alias_cpc3",
                "split_alias_cpc4",
                "split_alias_cpc5",
            ),
        )
        self.assertEqual(
            spec.default_config()["cute_chunk_prepare_schedule"],
            "split_alias_cpc2",
        )
        with self.assertRaisesRegex(exc.InvalidConfig, "must be one of"):
            spec.normalize(
                helion.Config.from_dict({"cute_chunk_prepare_schedule": "delayed_qk"})
            )

    def test_warp_specialization_uses_effective_launcher_warp_count(self) -> None:
        backend = TritonBackend()
        config = helion.Config(
            num_warps=1,
            range_warp_specializes=[None, True],
        )

        self.assertEqual(backend.effective_num_warps(config), 4)

    def test_mapping_behavior_len_iter_dict_roundtrip(self) -> None:
        data = {
            "block_sizes": [64, 32],
            "num_warps": 8,
            "custom_extra": {"a": 1},
        }
        cfg = helion.Config(**data)

        # Supports Mapping protocol
        self.assertEqual(len(cfg), len(cfg.config))
        self.assertEqual(dict(cfg), cfg.config)
        self.assertEqual(set(iter(cfg)), set(cfg.config.keys()))

        # Equality and hash coherence
        cfg2 = helion.Config(**data)
        self.assertEqual(cfg, cfg2)
        self.assertEqual(hash(cfg), hash(cfg2))

    @settings(deadline=None)
    @given(
        st.builds(lambda a, b: (a, b), _known_keys_strategy(), _unknown_keys_strategy())
    )
    def test_json_roundtrip_preserves_keys_and_values(
        self, pair: tuple[dict[str, Any], dict[str, Any]]
    ) -> None:
        known, unknown = pair
        data = {**known, **unknown}
        cfg = helion.Config(**data)

        # JSON round-trip
        json_str = cfg.to_json()
        restored = helion.Config.from_json(json_str)

        # Compare as dicts; JSON dumps may reorder keys
        self.assertEqual(dict(restored), dict(cfg))

        # Unknown keys must persist
        for k in unknown:
            self.assertIn(k, restored)
            self.assertEqual(restored[k], unknown[k])

    @settings(deadline=None)
    @given(_known_keys_strategy(), _unknown_keys_strategy())
    def test_pickle_roundtrip_preserves_equality_and_hash(
        self, known: dict[str, Any], unknown: dict[str, Any]
    ) -> None:
        data = {**known, **unknown}
        cfg = helion.Config(**data)
        blob = pickle.dumps(cfg)
        restored = pickle.loads(blob)

        self.assertEqual(restored, cfg)
        self.assertEqual(hash(restored), hash(cfg))

    def test_list_tuple_hash_equivalence(self) -> None:
        cfg_list = helion.Config(block_sizes=[32, 64], loop_orders=[[1, 0]])
        cfg_tuple = helion.Config(block_sizes=[32, 64], loop_orders=[[1, 0]])

        # Same content should be equal and have equal hashes
        self.assertEqual(cfg_list, cfg_tuple)
        self.assertEqual(hash(cfg_list), hash(cfg_tuple))

    def test_pre_serialized_json_backward_compat(self) -> None:
        # Simulated config JSON saved in a prior release (hand-written, stable keys)
        json_str = (
            "{\n"
            '  "block_sizes": [64, 32],\n'
            '  "num_warps": 8,\n'
            '  "indexing": "pointer",\n'
            '  "custom_extra": {"alpha": 1, "beta": [1, 2]}\n'
            "}\n"
        )

        restored = helion.Config.from_json(json_str)

        expected = {
            "block_sizes": [64, 32],
            "num_warps": 8,
            "indexing": "pointer",
            "custom_extra": {"alpha": 1, "beta": [1, 2]},
        }
        self.assertEqual(dict(restored), expected)

        # Ensure we can still serialize it back and preserve content
        rejson = restored.to_json()
        reread = helion.Config.from_json(rejson)
        self.assertEqual(dict(reread), expected)

    def test_epilogue_subtile_rewrites_only_store_slots(self) -> None:
        env = CompileEnvironment(torch.device("cpu"), helion.Settings(backend="triton"))
        spec = env.config_spec
        spec.epilogue_subtile_candidate_enabled = True
        spec.store_indices = [1, 3]
        config = {
            "epilogue_subtile": 2,
            "indexing": ["pointer", "block_ptr", "pointer", "block_ptr"],
        }

        spec.fix_epilogue_subtile_store_indexing(config)

        self.assertEqual(
            config["indexing"],
            ["pointer", "tensor_descriptor", "pointer", "tensor_descriptor"],
        )


@onlyBackends(["triton", "cute"])
class TestSettingsEnv(TestCase):
    def test_persistent_reserved_sms_env_var(self) -> None:
        with patch.dict(
            os.environ,
            {"HELION_PERSISTENT_RESERVED_SMS": "5"},
            clear=False,
        ):
            settings = helion.Settings()
        self.assertEqual(settings.persistent_reserved_sms, 5)

    def test_autotune_force_persistent_limits_config_spec(self) -> None:
        settings = helion.Settings(autotune_force_persistent=True)
        env = CompileEnvironment(torch.device("cpu"), settings)
        self.assertEqual(
            env.config_spec.allowed_pid_types,
            ("persistent_blocked", "persistent_interleaved"),
        )

    def test_autotune_force_persistent_no_symm_mem_keeps_multiplier(self) -> None:
        # force_persistent + distributed but no symm-mem signal must NOT clamp the
        # signal-pad budget; the clamp is symm-mem-specific.
        settings = helion.Settings(autotune_force_persistent=True)
        with (
            patch("torch.distributed.is_initialized", return_value=True),
            patch("helion._dist_utils.max_num_blocks_for_symm_mem", return_value=10000),
            patch("helion.runtime.get_num_sm", return_value=200),
        ):
            env = CompileEnvironment(torch.device("cuda", 0), settings)
            env.restrict_pid_types_for_persistent(())
        self.assertEqual(env.config_spec.max_num_sm_multiplier, 128)
        self.assertEqual(
            env.config_spec.allowed_pid_types,
            ("persistent_blocked", "persistent_interleaved"),
        )

    def test_autotune_force_persistent_clamps_on_symm_mem(self) -> None:
        # force_persistent + a symm-mem arg must clamp to the signal-pad budget.
        settings = helion.Settings(autotune_force_persistent=True)
        with (
            patch("torch.distributed.is_initialized", return_value=True),
            patch("helion._dist_utils.max_num_blocks_for_symm_mem", return_value=10000),
            patch("helion.runtime.get_num_sm", return_value=200),
            patch("helion._dist_utils.is_symm_mem_tensor", return_value=True),
        ):
            env = CompileEnvironment(torch.device("cuda", 0), settings)
            # is_symm_mem_tensor is mocked, so a plain CPU tensor is enough and
            # avoids requiring a CUDA build on the runner.
            env.restrict_pid_types_for_persistent((torch.empty(1),))
        self.assertEqual(env.config_spec.max_num_sm_multiplier, 32)

    def test_distributed_alone_keeps_all_pid_types(self) -> None:
        # A distributed process alone must NOT restrict pid_types; the kernel
        # must actually require a persistent kernel (barrier / symm-mem arg).
        settings = helion.Settings()
        with (
            patch("helion._dist_utils.max_num_blocks_for_symm_mem", return_value=10000),
            patch("helion.runtime.get_num_sm", return_value=200),
        ):
            env = CompileEnvironment(torch.device("cuda", 0), settings)
            env.restrict_pid_types_for_persistent(())
        self.assertEqual(
            env.config_spec.allowed_pid_types,
            ("flat", "xyz", "persistent_blocked", "persistent_interleaved"),
        )

    def test_distributed_barrier_limits_pid_types_to_persistent(self) -> None:
        # A barrier restricts pid_types but is NOT a symm-mem signal, so it must
        # leave max_num_sm_multiplier untouched.
        settings = helion.Settings()
        with (
            patch("torch.distributed.is_initialized", return_value=True),
            patch("helion._dist_utils.max_num_blocks_for_symm_mem", return_value=10000),
            patch("helion.runtime.get_num_sm", return_value=200),
        ):
            env = CompileEnvironment(torch.device("cuda", 0), settings)
            env.has_barrier = True
            env.restrict_pid_types_for_persistent(())
        self.assertEqual(
            env.config_spec.allowed_pid_types,
            ("persistent_blocked", "persistent_interleaved"),
        )
        self.assertEqual(env.config_spec.max_num_sm_multiplier, 128)

    def test_distributed_symm_mem_arg_limits_pid_types_to_persistent(self) -> None:
        # A symm-mem tensor arg (no barrier) is the other persistent signal and
        # must restrict pid_types just like a barrier does.
        settings = helion.Settings()
        with (
            patch("torch.distributed.is_initialized", return_value=True),
            patch("helion._dist_utils.max_num_blocks_for_symm_mem", return_value=10000),
            patch("helion.runtime.get_num_sm", return_value=200),
            patch("helion._dist_utils.is_symm_mem_tensor", return_value=True),
        ):
            env = CompileEnvironment(torch.device("cuda", 0), settings)
            env.restrict_pid_types_for_persistent((torch.empty(1),))
        self.assertEqual(
            env.config_spec.allowed_pid_types,
            ("persistent_blocked", "persistent_interleaved"),
        )

    def test_persistent_block_limit_caps_num_sm_multiplier(self) -> None:
        # max_blocks=10000, 200 SMs -> 10000 // 200 = 50 -> floor pow2 = 32
        settings = helion.Settings()
        with (
            patch("torch.distributed.is_initialized", return_value=True),
            patch("helion._dist_utils.max_num_blocks_for_symm_mem", return_value=10000),
            patch("helion.runtime.get_num_sm", return_value=200),
            patch("helion._dist_utils.is_symm_mem_tensor", return_value=True),
        ):
            env = CompileEnvironment(torch.device("cuda", 0), settings)
            env.restrict_pid_types_for_persistent((torch.empty(1),))
        self.assertEqual(env.config_spec.max_num_sm_multiplier, 32)

    def test_persistent_block_limit_handles_zero_raw_max(self) -> None:
        # max_blocks=144, 148 SMs -> 144 // 148 = 0 -> must clamp to 1
        # without crashing on `1 << -1`.
        settings = helion.Settings()
        with (
            patch("torch.distributed.is_initialized", return_value=True),
            patch("helion._dist_utils.max_num_blocks_for_symm_mem", return_value=144),
            patch("helion.runtime.get_num_sm", return_value=148),
            patch("helion._dist_utils.is_symm_mem_tensor", return_value=True),
        ):
            env = CompileEnvironment(torch.device("cuda", 0), settings)
            env.restrict_pid_types_for_persistent((torch.empty(1),))
        self.assertEqual(env.config_spec.max_num_sm_multiplier, 1)

    def test_backend_env_var_accepts_cute(self) -> None:
        with patch.dict(
            os.environ,
            {"HELION_BACKEND": "cute"},
            clear=False,
        ):
            settings = helion.Settings()
        self.assertEqual(settings.backend, "cute")

    def test_backend_tileir_requires_enable_tile(self) -> None:
        env = {"HELION_BACKEND": "tileir", "ENABLE_TILE": "0"}
        with (
            patch.dict(os.environ, env, clear=False),
            self.assertRaises(exc.MissingEnableTile),
        ):
            helion.Settings()

    def test_backend_tileir_kwarg_requires_enable_tile(self) -> None:
        with (
            patch.dict(os.environ, {"ENABLE_TILE": "0"}, clear=False),
            self.assertRaises(exc.MissingEnableTile),
        ):
            helion.Settings(backend="tileir")

    def test_backend_tileir_with_enable_tile(self) -> None:
        env = {"HELION_BACKEND": "tileir", "ENABLE_TILE": "1"}
        with patch.dict(os.environ, env, clear=False):
            settings = helion.Settings()
        self.assertEqual(settings.backend, "tileir")

    @skipUnlessCuteAvailable("Constructs a cute CompileEnvironment")
    def test_compile_environment_selects_cute_backend(self) -> None:
        settings = helion.Settings(backend="cute")
        env = CompileEnvironment(torch.device("cpu"), settings)
        self.assertEqual(env.backend_name, "cute")
        self.assertEqual(env.backend.default_launcher_name, "_default_cute_launcher")

    @skipUnlessCuteAvailable("Constructs a cute CompileEnvironment")
    def test_num_threads_support_is_backend_specific(self) -> None:
        triton_env = CompileEnvironment(
            torch.device("cpu"), helion.Settings(backend="triton")
        )
        self.assertFalse(triton_env.config_spec.supports_config_key("num_threads"))
        self.assertNotIn("num_threads", triton_env.config_spec.supported_config_keys())

        cute_env = CompileEnvironment(
            torch.device("cpu"), helion.Settings(backend="cute")
        )
        self.assertTrue(cute_env.config_spec.supports_config_key("num_threads"))

    def test_pallas_backend_uses_exact_factory_and_static_reduction_dims(
        self,
    ) -> None:
        from helion._compiler.pallas.backend import PallasBackend
        from helion._compiler.triton.backend import TritonBackend

        triton = TritonBackend()
        pallas = PallasBackend()

        self.assertTrue(triton.pad_factory_tensors_to_power_of_2)
        self.assertEqual(triton.static_rdim_size(384), 512)
        self.assertFalse(pallas.pad_factory_tensors_to_power_of_2)
        self.assertEqual(pallas.static_rdim_size(384), 384)

    def test_triton_rejects_num_threads_in_normalize(self) -> None:
        env = CompileEnvironment(torch.device("cpu"), helion.Settings(backend="triton"))
        with self.assertRaisesRegex(
            helion.exc.InvalidConfig,
            rf"Unsupported config keys for backend '{env.backend_name}'",
        ):
            env.config_spec.normalize({"num_threads": [2]})

    def test_block_size_spec_max_size_bounded_by_world_size(self) -> None:
        """Regression test: BlockSizeSpec.max_size must be bounded by size_hint//world_size
        in a distributed setting, not the raw size_hint."""
        from helion.autotuner.config_spec import BlockSizeSpec

        size_hint = 1024
        world_size = 4

        with (
            patch("torch.distributed.is_initialized", return_value=True),
            patch("torch.distributed.get_world_size", return_value=world_size),
        ):
            spec = BlockSizeSpec(block_id=0, size_hint=size_hint)

        # max_size should be bounded by size_hint // world_size = 256, not 1024
        self.assertLessEqual(spec.max_size, size_hint // world_size)

    def test_bounded_inner_block_size_clamped_to_outer_value(self) -> None:
        from helion._compiler.triton.backend import TritonBackend
        from helion.autotuner.config_spec import BlockSizeSpec
        from helion.autotuner.config_spec import ConfigSpec

        # Use Triton only as a concrete backend; this normalize behavior is
        # backend-agnostic.
        spec = ConfigSpec(backend=TritonBackend())
        spec.block_sizes.append(BlockSizeSpec(block_id=0, size_hint=1024))
        spec.block_sizes.append(
            BlockSizeSpec(block_id=1, size_hint=1024, bounded_by_block_id=0)
        )

        config = {"block_sizes": [64, 256]}
        spec.normalize(config)

        self.assertEqual(config["block_sizes"][:2], [64, 64])

    def test_block_size_declared_ceiling_outlives_the_dimension_hint(self) -> None:
        from helion.autotuner.config_spec import BlockSizeSpec

        # Only the dimension's extent caps this spec: nothing was declared.
        extent_only = BlockSizeSpec(block_id=0, size_hint=4096)
        extent_only.update_hint(64)
        self.assertEqual(extent_only.max_size, 64)
        self.assertIsNone(extent_only.declared_max_size)

        # A declared ceiling (``update_max``) is kept apart from the extent
        # cap (``update_hint``): the search range takes the smaller of the
        # two, the declared value stays readable for surfaces that tile
        # past the extent.
        spec = BlockSizeSpec(block_id=0, size_hint=4096)
        spec.update_max(128)
        spec.update_hint(64)
        self.assertEqual((spec.max_size, spec.declared_max_size), (64, 128))
        spec.update_max(32)
        self.assertEqual((spec.max_size, spec.declared_max_size), (32, 32))
        self.assertEqual(spec._fragment(ConfigSpec(backend=TritonBackend())).high, 32)

    def test_bounded_inner_block_size_keeps_valid_inner_value(self) -> None:
        from helion._compiler.triton.backend import TritonBackend
        from helion.autotuner.config_spec import BlockSizeSpec
        from helion.autotuner.config_spec import ConfigSpec

        spec = ConfigSpec(backend=TritonBackend())
        spec.block_sizes.append(BlockSizeSpec(block_id=0, size_hint=1024))
        spec.block_sizes.append(
            BlockSizeSpec(block_id=1, size_hint=1024, bounded_by_block_id=0)
        )

        config = {"block_sizes": [256, 64]}
        spec.normalize(config)

        self.assertEqual(config["block_sizes"][:2], [256, 64])

    def test_bounded_inner_block_size_clamps_multi_level_nesting(self) -> None:
        from helion._compiler.triton.backend import TritonBackend
        from helion.autotuner.config_spec import BlockSizeSpec
        from helion.autotuner.config_spec import ConfigSpec

        spec = ConfigSpec(backend=TritonBackend())
        spec.block_sizes.append(BlockSizeSpec(block_id=0, size_hint=1024))
        spec.block_sizes.append(
            BlockSizeSpec(block_id=1, size_hint=1024, bounded_by_block_id=0)
        )
        spec.block_sizes.append(
            BlockSizeSpec(block_id=2, size_hint=1024, bounded_by_block_id=1)
        )

        config = {"block_sizes": [64, 256, 512]}
        spec.normalize(config)

        self.assertEqual(config["block_sizes"][:3], [64, 64, 64])

    def test_bounded_inner_block_size_keeps_its_minimum_and_pin(self) -> None:
        # Clamped to an outer block of 8, an inner block whose minimum or
        # structural pin is 16 stays at 16, wider than its extent: the clamp
        # took it to 8.
        for constraint in ("min_size", "pin"):
            spec = ConfigSpec(backend=TritonBackend())
            spec.block_sizes.append(BlockSizeSpec(block_id=0, size_hint=1024))
            inner = BlockSizeSpec(block_id=1, size_hint=1024, bounded_by_block_id=0)
            spec.block_sizes.append(inner)
            if constraint == "min_size":
                inner.update_min(16)
            else:
                inner.pin_structurally(16, reason="a test pin")
            for block_sizes in ([8, 16], [8, 64]):
                with self.subTest(constraint=constraint, block_sizes=block_sizes):
                    config = {"block_sizes": block_sizes}
                    spec.normalize(config)
                    self.assertEqual(config["block_sizes"][:2], [8, 16])

    def test_bounded_inner_block_size_repairs_cute_num_threads(self) -> None:
        from helion._compiler.cute.backend import CuteBackend
        from helion.autotuner.config_spec import BlockSizeSpec
        from helion.autotuner.config_spec import ConfigSpec
        from helion.autotuner.config_spec import NumThreadsSpec

        spec = ConfigSpec(backend=CuteBackend())
        spec.block_sizes.append(BlockSizeSpec(block_id=0, size_hint=1024))
        spec.block_sizes.append(
            BlockSizeSpec(block_id=1, size_hint=1024, bounded_by_block_id=0)
        )
        spec.num_threads.append(NumThreadsSpec(block_id=0, size_hint=1024))
        spec.num_threads.append(NumThreadsSpec(block_id=1, size_hint=1024))

        config = {"block_sizes": [64, 256], "num_threads": [64, 256]}
        spec.normalize(config)

        self.assertEqual(config["block_sizes"][:2], [64, 64])
        self.assertEqual(config["num_threads"][:2], [64, 64])

    def test_detect_outer_block_bound_requires_end_minus_begin(self) -> None:
        from types import SimpleNamespace

        import sympy

        from helion._compiler.host_function import SymbolOrigin
        from helion._compiler.type_info import _detect_outer_block_bound
        from helion._compiler.variable_origin import TileBeginOrigin
        from helion._compiler.variable_origin import TileEndOrigin

        begin = sympy.Symbol("begin")
        end = sympy.Symbol("end")
        fake_host = SimpleNamespace(
            expr_to_origin={
                begin: SymbolOrigin(TileBeginOrigin(3)),
                end: SymbolOrigin(TileEndOrigin(3)),
            }
        )
        fake_env = SimpleNamespace(get_block_id=lambda _numel: None)

        with (
            patch(
                "helion._compiler.type_info.HostFunction.current",
                return_value=fake_host,
            ),
            patch(
                "helion._compiler.type_info._symint_expr",
                side_effect=lambda expr: expr,
            ),
        ):
            self.assertEqual(_detect_outer_block_bound(end - begin, fake_env), 3)
            self.assertIsNone(_detect_outer_block_bound(begin + end, fake_env))

    def test_detect_outer_block_bound_accepts_direct_block_size(self) -> None:
        from types import SimpleNamespace

        from helion._compiler.type_info import _detect_outer_block_bound

        numel = object()
        fake_env = SimpleNamespace(
            get_block_id=lambda value: 5 if value is numel else None
        )

        with patch(
            "helion._compiler.type_info._symint_expr",
            side_effect=AssertionError("_symint_expr should not be called"),
        ):
            self.assertEqual(_detect_outer_block_bound(numel, fake_env), 5)

    def test_bounded_block_size_repr_includes_bound(self) -> None:
        from helion.autotuner.config_spec import BlockSizeSpec

        self.assertIn(
            "bounded_by_block_id=7",
            repr(BlockSizeSpec(block_id=1, size_hint=64, bounded_by_block_id=7)),
        )

    def test_autotune_search_acf_env_var_strips_whitespace(self) -> None:
        with patch.dict(
            os.environ,
            {"HELION_AUTOTUNE_SEARCH_ACF": "/a/first.bin, /b/second.bin ,/c/third.bin"},
            clear=False,
        ):
            settings = helion.Settings()
        self.assertEqual(
            settings.autotune_search_acf,
            ["/a/first.bin", "/b/second.bin", "/c/third.bin"],
        )


@onlyBackends(["triton", "cute"])
class TestFormatKernelDecorator(TestCase):
    def test_format_kernel_decorator_includes_index_dtype(self) -> None:
        """Test that format_kernel_decorator includes index_dtype when set."""
        config = helion.Config(block_sizes=[8], num_warps=4)
        settings = helion.Settings(index_dtype=torch.int64)
        from helion.runtime.kernel import BoundKernel

        decorator = BoundKernel.format_kernel_decorator(None, config, settings)  # type: ignore[arg-type]

        self.assertIn("index_dtype=torch.int64", decorator)


@onlyBackends(["triton", "cute"])
class TestHardwareConfigSpecRanges(TestCase):
    """Tests for NVIDIA/AMD num_warps and num_stages range constraints.

    AMD GPUs have different hardware constraints than NVIDIA:
    - Max threads per block: 1024
    - Threads per wavefront: 64 (vs 32 for NVIDIA warps)
    - Max num_warps = 1024 / 64 = 16 (vs 32 for NVIDIA)
    - num_stages is also constrained differently for AMD pipelining

    These tests mock supports_amd_cdna_tunables to verify the correct ranges
    are used based on the GPU architecture.
    """

    @patch("helion.autotuner.config_spec.amd_tunable_arch", lambda device: None)
    def test_flat_config_uses_nvidia_ranges_when_not_amd(self) -> None:
        """Test that flat_config uses NVIDIA ranges (1-32, 1-8) when not on AMD."""
        from helion._compiler.triton.backend import TritonBackend
        from helion.autotuner.config_fragment import IntegerFragment
        from helion.autotuner.config_fragment import NumWarpsFragment
        from helion.autotuner.config_spec import ConfigSpec

        captured: dict[str, object] = {}

        def capture_fn(fragment: object) -> object:
            if isinstance(fragment, NumWarpsFragment):
                captured["num_warps"] = fragment
            elif isinstance(fragment, IntegerFragment) and not captured.get(
                "num_stages"
            ):
                captured["num_stages"] = fragment
            return fragment.default() if hasattr(fragment, "default") else fragment

        with (
            patch(
                "helion.autotuner.config_spec.supports_amd_cdna_tunables",
                return_value=False,
            ),
        ):
            config_spec = ConfigSpec(backend=TritonBackend())
            config_spec.flat_config(capture_fn)

        num_warps = captured["num_warps"]
        num_stages = captured["num_stages"]

        self.assertEqual(num_warps.low, 1)
        self.assertEqual(num_warps.high, 32)
        self.assertEqual(num_stages.low, 1)
        self.assertEqual(num_stages.high, 8)

    def test_flat_config_uses_amd_ranges_when_amd(self) -> None:
        """Test that flat_config uses AMD ranges (1-16, 1-4) when on AMD CDNA."""
        from helion._compiler.triton.backend import TritonBackend
        from helion.autotuner.config_fragment import IntegerFragment
        from helion.autotuner.config_fragment import NumWarpsFragment
        from helion.autotuner.config_spec import ConfigSpec

        captured: dict[str, object] = {}

        def capture_fn(fragment: object) -> object:
            if isinstance(fragment, NumWarpsFragment):
                captured["num_warps"] = fragment
            elif isinstance(fragment, IntegerFragment) and not captured.get(
                "num_stages"
            ):
                captured["num_stages"] = fragment
            return fragment.default() if hasattr(fragment, "default") else fragment

        with (
            patch(
                "helion.autotuner.config_spec.supports_amd_cdna_tunables",
                return_value=True,
            ),
        ):
            config_spec = ConfigSpec(backend=TritonBackend())
            config_spec.flat_config(capture_fn)

        num_warps = captured["num_warps"]
        num_stages = captured["num_stages"]

        self.assertEqual(num_warps.low, 1)
        self.assertEqual(num_warps.high, 16)
        self.assertEqual(num_stages.low, 1)
        self.assertEqual(num_stages.high, 4)

    def test_flat_config_uses_tileir_ranges_when_tileir(self) -> None:
        """Test that flat_config searches TileIR num_warps from 1 to 32 (default 4)
        and num_stages from 0 to 10 (default 1)."""
        from helion._compiler.triton.backend import TileIRBackend
        from helion.autotuner.config_fragment import NumWarpsFragment
        from helion.autotuner.config_spec import ConfigSpec

        captured: dict[str, object] = {}

        def capture_fn(fragment: object) -> object:
            if isinstance(fragment, NumWarpsFragment):
                # TileIR overrides num_warps, so capture the last one
                captured["num_warps"] = fragment
            return fragment.default() if hasattr(fragment, "default") else fragment

        with (
            patch(
                "helion.autotuner.config_spec.supports_amd_cdna_tunables",
                return_value=False,
            ),
        ):
            config_spec = ConfigSpec(backend=TileIRBackend())
            default = config_spec.flat_config(capture_fn)

        num_warps = captured["num_warps"]
        assert isinstance(num_warps, NumWarpsFragment)

        # TileIR searches every worker warp count CUDA Tile accepts.
        self.assertEqual(num_warps.low, 1)
        self.assertEqual(num_warps.high, 32)
        self.assertEqual(num_warps.default(), 4)

        num_stages = config_spec._num_stages_fragment()
        assert isinstance(num_stages, EnumFragment)
        self.assertEqual(sorted(num_stages.choices), list(range(11)))
        self.assertEqual(default["num_stages"], 1)
        # A config that omits num_stages gets the same default.
        self.assertEqual(config_spec.normalized_config({})["num_stages"], 1)

    def test_eviction_policy_choices_do_not_leak_mocked_amd_state(self) -> None:
        """Mocked AMD capability detection should not poison later Triton specs."""
        from helion._compiler.triton.backend import TritonBackend
        from helion.autotuner.config_spec import ConfigSpec

        with patch(
            "helion.autotuner.config_spec.supports_amd_cdna_tunables",
            return_value=True,
        ):
            amd_spec = ConfigSpec(backend=TritonBackend())
        self.assertEqual(amd_spec.load_eviction_policies.inner.choices, ("",))

        with patch(
            "helion.autotuner.config_spec.supports_amd_cdna_tunables",
            return_value=False,
        ):
            nvidia_spec = ConfigSpec(backend=TritonBackend())
        self.assertEqual(
            nvidia_spec.load_eviction_policies.inner.choices,
            ("", "first", "last"),
        )

    def test_scalar_empty_eviction_policy_survives_normalization(self) -> None:
        from helion._compiler.triton.backend import TritonBackend
        from helion.autotuner.config_spec import ConfigSpec

        with patch(
            "helion.autotuner.config_spec.supports_amd_cdna_tunables",
            return_value=False,
        ):
            config_spec = ConfigSpec(backend=TritonBackend())
        config_spec.load_eviction_policies.length = 2
        config = helion.Config(load_eviction_policies="")

        config_spec.normalize(config)

        self.assertEqual(config.load_eviction_policies, "")

    def test_load_cache_modifier_choices_do_not_leak_mocked_amd_state(self) -> None:
        """Mocked AMD capability detection should not poison later Triton specs."""
        from helion._compiler.triton.backend import TritonBackend
        from helion.autotuner.config_spec import ConfigSpec

        with patch(
            "helion.autotuner.config_spec.supports_amd_cdna_tunables",
            return_value=True,
        ):
            amd_spec = ConfigSpec(backend=TritonBackend())
        self.assertEqual(amd_spec.load_cache_modifiers.inner.choices, ("", ".cg"))

        with patch(
            "helion.autotuner.config_spec.supports_amd_cdna_tunables",
            return_value=False,
        ):
            nvidia_spec = ConfigSpec(backend=TritonBackend())
        self.assertEqual(nvidia_spec.load_cache_modifiers.inner.choices, ("",))

    def test_store_cache_modifier_choices_do_not_leak_mocked_amd_state(self) -> None:
        """Mocked AMD capability detection should not poison later Triton specs."""
        from helion._compiler.triton.backend import TritonBackend
        from helion.autotuner.config_spec import ConfigSpec

        with patch(
            "helion.autotuner.config_spec.supports_amd_cdna_tunables",
            return_value=True,
        ):
            amd_spec = ConfigSpec(backend=TritonBackend())
        self.assertEqual(
            amd_spec.store_cache_modifiers.inner.choices,
            ("", ".cs", ".wt"),
        )

        with patch(
            "helion.autotuner.config_spec.supports_amd_cdna_tunables",
            return_value=False,
        ):
            nvidia_spec = ConfigSpec(backend=TritonBackend())
        self.assertEqual(nvidia_spec.store_cache_modifiers.inner.choices, ("",))


class TestConfigSpecNormalizedCopy(TestCase):
    def test_nested_containers_are_copied_without_copying_opaque_leaves(self) -> None:
        class NonCopyable:
            def __deepcopy__(self, memo: object) -> None:
                raise AssertionError("opaque config leaves must not be deep-copied")

        spec = ConfigSpec(
            backend=TritonBackend(),
            user_defined_tunables={"metadata": EnumFragment((None,))},
        )
        spec.loop_orders.append(LoopOrderSpec([0, 1]))
        opaque = NonCopyable()
        tensor = torch.empty(0)
        requested = helion.Config(
            loop_orders=[[0, 1]],
            metadata={"nested": ([opaque, tensor],)},
        )
        requested_values = dict(requested.config)

        normalized = spec.normalized_config(requested)

        self.assertIsNot(normalized, requested)
        self.assertEqual(requested.config, requested_values)
        self.assertEqual(normalized.config["num_warps"], 4)
        self.assertEqual(normalized.config["num_stages"], 1)
        self.assertEqual(normalized.config["pid_type"], "flat")
        normalized.loop_orders[0][0] = 1
        normalized_metadata = cast("dict[str, object]", normalized["metadata"])
        normalized_tuple = cast("tuple[object, ...]", normalized_metadata["nested"])
        normalized_nested = cast("list[object]", normalized_tuple[0])
        normalized_nested.append("normalized-only")
        requested_metadata = cast("dict[str, object]", requested["metadata"])
        requested_tuple = cast("tuple[object, ...]", requested_metadata["nested"])
        requested_nested = cast("list[object]", requested_tuple[0])
        self.assertEqual(requested.loop_orders, [[0, 1]])
        self.assertEqual(len(requested_nested), 2)
        self.assertIs(normalized_nested[0], opaque)
        self.assertIs(normalized_nested[1], tensor)


class _Scale(int):
    pass


class _Index:
    """An index that is no number: equal only to itself."""

    def __init__(self, value: int) -> None:
        self.value = value

    def __index__(self) -> int:
        return self.value


_OPAQUE_CHOICES = (1, "wide", _Scale(2))


def _scaled_by_choice(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    scale = hl.register_tunable("scale", EnumFragment(choices=_OPAQUE_CHOICES))
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] * scale
    return out


class TestConfigValueEdgeCases(TestCase):
    def test_loop_order_with_an_entry_that_is_no_index_is_invalid(self) -> None:
        """An entry that is not hashable raised a TypeError from the set the
        check builds, which the callers that ask about one config of a batch
        (``BoundKernel.has_compiled_config``) do not catch."""
        spec = ConfigSpec(backend=TritonBackend())
        spec.loop_orders.append(LoopOrderSpec([0, 1]))
        for value in ([0, []], [{}, 1], [1.0, 0.0], [0, 0], [0, 2]):
            with self.subTest(value=value), self.assertRaises(exc.InvalidConfig):
                spec.normalize(helion.Config(loop_orders=[value]))
        # A tuple of ints normalizes, and bools and numpy integers, which
        # index as ints, stay accepted: a config built in code may hold them.
        # They are stored as the ints they index as.
        for value in (
            (1, 0),
            [True, False],
            [np.int64(1), np.int64(0)],
            [_Index(1), _Index(0)],
        ):
            config = helion.Config(loop_orders=[value])
            spec.normalize(config)
            self.assertEqual(config.loop_orders, [[1, 0]])
            self.assertEqual([type(i) for i in config.loop_orders[0]], [int, int])

    @skipIfRefEager("ref eager mode generates no code")
    def test_tunable_choice_that_is_no_scalar_is_an_invalid_config(self) -> None:
        """``hl.register_tunable`` checks the type of the fragment's default
        only; a config that selects a choice of another type failed an
        assert in code generation."""
        bound = cpu_bind(helion.kernel(_scaled_by_choice), (torch.empty(64),))
        self.assertIn("scale = 1", bound.to_code(helion.Config(block_sizes=[16])))
        with self.assertRaisesRegex(
            exc.InvalidConfig, "tunable 'scale' must be an int, a float or a bool"
        ):
            bound.to_code(helion.Config(block_sizes=[16], scale="wide"))
        # A value of a subclass of int compiles as it did.
        self.assertIn(
            "scale = 2",
            bound.to_code(helion.Config(block_sizes=[16], scale=_Scale(2))),
        )


class TestCuteTcgen05ConfigSpecSplit(TestCase):
    @staticmethod
    def _make_cute_tcgen05_spec():
        from helion._compiler.cute.backend import CuteBackend
        from helion.autotuner.config_spec import BlockSizeSpec
        from helion.autotuner.config_spec import ConfigSpec

        spec = ConfigSpec(backend=CuteBackend())
        spec.tcgen05.search_enabled = True
        for block_id, size_hint in enumerate((4096, 4096, 4096)):
            spec.block_sizes.append(
                BlockSizeSpec(
                    block_id=block_id,
                    size_hint=size_hint,
                    max_size=256 if block_id < 2 else 128,
                )
            )
        return spec

    @staticmethod
    def _make_permuted_cute_tcgen05_spec():
        from helion._compiler.cute.backend import CuteBackend
        from helion.autotuner.config_spec import BlockSizeSpec
        from helion.autotuner.config_spec import ConfigSpec

        # Config order is [N, K, M], while semantic MMA axes are M=2, N=0, K=1.
        spec = ConfigSpec(backend=CuteBackend())
        spec.tcgen05.search_enabled = True
        for block_id, max_size in enumerate((256, 128, 256)):
            spec.block_sizes.append(
                BlockSizeSpec(
                    block_id=block_id,
                    size_hint=4096,
                    max_size=max_size,
                )
            )
        facts.register_mma_analysis(
            spec.tcgen05,
            m_block_id=2,
            n_block_id=0,
            k_block_id=1,
            compile_time_static_extents=(4096, 4096, 4096),
            input_dtype=torch.bfloat16,
            has_leading_passthrough=False,
            explicit_epi_tile_compatible=True,
        )
        return spec

    @staticmethod
    def _register_default_cute_tcgen05_mma_analysis(spec):
        facts.register_mma_analysis(
            spec.tcgen05,
            m_block_id=0,
            n_block_id=1,
            k_block_id=2,
            compile_time_static_extents=(4096, 4096, 4096),
            input_dtype=torch.bfloat16,
            has_leading_passthrough=False,
            explicit_epi_tile_compatible=True,
        )
        return spec

    @staticmethod
    def _add_cute_tcgen05_matmul_fact(
        spec,
        *,
        static_k: int,
        k_block_id: int = 2,
    ) -> None:
        spec.matmul_facts.append(
            MatmulFact(
                lhs_ndim=2,
                rhs_ndim=3,
                m_block_id=0,
                n_block_id=1,
                k_block_id=k_block_id,
                static_m=256,
                static_n=None,
                static_k=static_k,
                lhs_dtype=torch.bfloat16,
                rhs_dtype=torch.bfloat16,
            )
        )

    @staticmethod
    def _grouped_worklist_config(
        *,
        block_sizes: tuple[int, int, int] | list[int] = (256, 128, 64),
        source_m_tile: int = TCGEN05_GROUPED_WORKLIST_SOURCE_M_TILE_DEFAULT,
        cluster_m: int = 2,
        **overrides: Any,
    ) -> helion.Config:
        values: dict[str, Any] = {
            "block_sizes": list(block_sizes),
            "pid_type": "persistent_interleaved",
            "tcgen05_cluster_m": cluster_m,
            "tcgen05_cluster_n": 1,
            "tcgen05_grouped_mode": TCGEN05_GROUPED_MODE_WORKLIST_NM,
            "tcgen05_grouped_worklist_source_m_tile": source_m_tile,
        }
        values.update(overrides)
        return helion.Config(**values)

    def _grouped_worklist_generation(
        self,
        spec: Any,
        *,
        source_m_tile: int,
        cluster_m: int = 2,
    ) -> tuple[Any, list[Any], int, int, int]:
        from helion.autotuner.config_generation import ConfigGeneration

        spec.compiler_seed_configs = [
            self._grouped_worklist_config(
                source_m_tile=source_m_tile,
                cluster_m=cluster_m,
            )
        ]
        generation = ConfigGeneration(spec)
        [(flat, _normalized)] = generation.seed_flat_config_pairs()
        _m_flat, n_flat, k_flat = generation.block_size_indices[:3]
        [cluster_flat], _ = generation._key_to_flat_indices["tcgen05_cluster_m"]
        return generation, flat, n_flat, k_flat, cluster_flat

    def _constrained_grouped_worklist_spec(self, smem_budget: int) -> Any:
        spec = self._register_default_cute_tcgen05_mma_analysis(
            self._make_cute_tcgen05_spec()
        )
        spec._cute_tcgen05_config.ab_stages_three_search_constraints = (
            Tcgen05AbStagesThreeSearchConstraints(
                dtype_bytes=2,
                per_cta_smem_budget_bytes=smem_budget,
            )
        )
        return spec

    @staticmethod
    def _enum_fragment(fragment: object) -> EnumFragment:
        assert isinstance(fragment, EnumFragment)
        return fragment

    def test_normalized_config_drops_none_core_values(self) -> None:
        spec = self._make_cute_tcgen05_spec()
        requested = helion.Config.from_dict(
            {"block_sizes": [256, 128, 128], "xcd_remap": None}
        )

        normalized = spec.normalized_config(requested)

        self.assertNotIn("xcd_remap", normalized.config)
        self.assertIsNone(requested.config["xcd_remap"])

    def test_grouped_static_seed_representation(self) -> None:
        from helion.autotuner.config_generation import ConfigGeneration

        spec = self._make_cute_tcgen05_spec()
        spec.allowed_pid_types = ("flat",)
        seeds: list[helion.Config] = []
        modes = (TCGEN05_GROUPED_MODE_STATIC, TCGEN05_GROUPED_MODE_DYNAMIC)
        for pid_type, mode in zip(
            ("persistent_blocked", "persistent_interleaved"), modes, strict=True
        ):
            seed = helion.Config(block_sizes=[128, 64, 64], pid_type=pid_type)
            seed.config[TCGEN05_GROUPED_MODE_CONFIG_KEY] = mode
            seeds.append(seed)
        spec.compiler_seed_configs = seeds

        generation = ConfigGeneration(spec)
        pairs = generation.seed_flat_config_pairs()
        self.assertEqual(len(pairs), 2)
        [pid_index], _ = generation._key_to_flat_indices["pid_type"]
        [mode_index], _ = generation._key_to_flat_indices[
            TCGEN05_GROUPED_MODE_CONFIG_KEY
        ]
        pid_fragment = generation.flat_spec[pid_index]
        mode_fragment = generation.flat_spec[mode_index]
        for (flat, normalized), mode in zip(pairs, modes, strict=True):
            self.assertEqual(normalized.config[TCGEN05_GROUPED_MODE_CONFIG_KEY], mode)
            generation.encode_config(flat)
            self.assertEqual(pid_fragment.pattern_neighbors(flat[pid_index]), ["flat"])
            self.assertEqual(mode_fragment.pattern_neighbors(flat[mode_index]), [None])

    def test_grouped_worklist_source_tile_normalization(self) -> None:
        spec = self._make_cute_tcgen05_spec()
        self.assertEqual(
            TCGEN05_GROUPED_WORKLIST_SOURCE_M_TILE_CHOICES,
            tuple(sorted(TCGEN05_GROUPED_WORKLIST_SOURCE_M_TILE_CHOICES)),
        )
        self.assertEqual(
            surface.optional_fragments(spec.tcgen05)[
                TCGEN05_GROUPED_WORKLIST_SOURCE_M_TILE_CONFIG_KEY
            ].default(),
            TCGEN05_GROUPED_WORKLIST_SOURCE_M_TILE_DEFAULT,
        )
        for source_m_tile in TCGEN05_GROUPED_WORKLIST_SOURCE_M_TILE_CHOICES:
            with self.subTest(source_m_tile=source_m_tile):
                config = helion.Config(
                    block_sizes=[256, 128, 128],
                    pid_type="persistent_interleaved",
                    tcgen05_grouped_mode=TCGEN05_GROUPED_MODE_WORKLIST_NM,
                    tcgen05_grouped_worklist_source_m_tile=source_m_tile,
                )
                spec.normalize(config)
                self.assertEqual(
                    config.config[TCGEN05_GROUPED_WORKLIST_SOURCE_M_TILE_CONFIG_KEY],
                    source_m_tile,
                )

        for invalid_value in (256.0, True, 225):
            wrong_type_config = helion.Config(
                block_sizes=[256, 128, 128],
                pid_type="persistent_interleaved",
                tcgen05_grouped_mode=TCGEN05_GROUPED_MODE_WORKLIST_NM,
                tcgen05_grouped_worklist_source_m_tile=256,
            )
            wrong_type_config.config[
                TCGEN05_GROUPED_WORKLIST_SOURCE_M_TILE_CONFIG_KEY
            ] = invalid_value
            with self.assertRaisesRegex(
                exc.InvalidConfig,
                r"source_m_tile.*"
                + re.escape(str(TCGEN05_GROUPED_WORKLIST_DEVICE_SOURCE_M_TILE_CHOICES)),
            ):
                spec.normalize(wrong_type_config)

        invalid = helion.Config(
            block_sizes=[256, 128, 128],
            tcgen05_grouped_mode=TCGEN05_GROUPED_MODE_DYNAMIC,
            tcgen05_grouped_worklist_source_m_tile=256,
        )
        with self.assertRaisesRegex(exc.InvalidConfig, "source_m_tile"):
            spec.normalize(invalid)
        spec.normalize(invalid, _fix_invalid=True)
        self.assertNotIn(
            TCGEN05_GROUPED_WORKLIST_SOURCE_M_TILE_CONFIG_KEY,
            invalid.config,
        )

    def test_grouped_runtime_direct_normalization(self) -> None:
        spec = self._make_cute_tcgen05_spec()
        spec.target_device_capability = (10, 0)

        def grouped_config(
            *,
            block_k: int = 64,
            grouped_mode: str = TCGEN05_GROUPED_MODE_WORKLIST_NM,
            runtime_direct: bool = True,
            clc: bool = False,
            static_signature: bool = False,
        ) -> helion.Config:
            config = helion.Config(
                block_sizes=[256, 128, block_k],
                pid_type="persistent_interleaved",
                tcgen05_grouped_mode=grouped_mode,
                tcgen05_grouped_runtime_direct=runtime_direct,
                **(
                    {
                        "tcgen05_strategy": "role_local_with_scheduler",
                        "tcgen05_warp_spec_scheduler_warps": 1,
                        "tcgen05_persistence_model": "clc_persistent",
                    }
                    if clc
                    else {}
                ),
            )
            if static_signature:
                config.config[TCGEN05_GROUPED_STATIC_PROBLEM_SIGNATURE_CONFIG_KEY] = [
                    1,
                    256,
                    128,
                    64,
                ]
            return config

        def rejected_and_repaired(
            factory: Callable[[], helion.Config], message: str
        ) -> helion.Config:
            with self.assertRaisesRegex(exc.InvalidConfig, message):
                spec.normalize(factory())
            repaired = factory()
            spec.normalize(repaired, _fix_invalid=True)
            return repaired

        for enabled in (False, True):
            with self.subTest(enabled=enabled):
                config = grouped_config(block_k=128, runtime_direct=enabled)
                spec.normalize(config)
                self.assertIs(
                    config.config[TCGEN05_GROUPED_RUNTIME_DIRECT_CONFIG_KEY],
                    enabled,
                )

        invalid = grouped_config(block_k=128)
        invalid.config[TCGEN05_GROUPED_RUNTIME_DIRECT_CONFIG_KEY] = 1
        with self.assertRaisesRegex(exc.InvalidConfig, "must be a boolean"):
            spec.normalize(invalid)

        unsupported_cases = (
            {"grouped_mode": TCGEN05_GROUPED_MODE_DYNAMIC},
            {"static_signature": True},
        )
        for case in unsupported_cases:
            with self.subTest(unsupported=case):
                repaired = rejected_and_repaired(
                    lambda case=case: grouped_config(**case),
                    "must not silently fall back",
                )
            self.assertNotIn(
                TCGEN05_GROUPED_RUNTIME_DIRECT_CONFIG_KEY,
                repaired.config,
            )

        for fix_invalid in (False, True):
            valid_clc = grouped_config(clc=True)
            spec.normalize(valid_clc, _fix_invalid=fix_invalid)
            self.assertEqual(
                valid_clc.config["tcgen05_persistence_model"], "clc_persistent"
            )
            self.assertEqual(valid_clc.config["tcgen05_warp_spec_scheduler_warps"], 1)

        invalid_clc_cases = (
            {"runtime_direct": False},
            {"grouped_mode": TCGEN05_GROUPED_MODE_DYNAMIC},
            {"static_signature": True},
        )
        for case in invalid_clc_cases:
            with self.subTest(invalid_clc=case):
                repaired_clc = rejected_and_repaired(
                    lambda case=case: grouped_config(clc=True, **case),
                    "exact one-record-per-cluster tile table",
                )
            self.assertNotEqual(
                repaired_clc.config.get("tcgen05_persistence_model"),
                "clc_persistent",
            )

        repaired_with_reservation = grouped_config(clc=True, runtime_direct=False)
        repaired_with_reservation.config[
            TCGEN05_GROUPED_STATIC_RESERVED_SMS_CONFIG_KEY
        ] = 52
        spec.normalize(repaired_with_reservation, _fix_invalid=True)
        self.assertNotEqual(
            repaired_with_reservation.config.get("tcgen05_persistence_model"),
            "clc_persistent",
        )
        self.assertEqual(
            repaired_with_reservation.config[
                TCGEN05_GROUPED_STATIC_RESERVED_SMS_CONFIG_KEY
            ],
            52,
        )

    def test_grouped_worklist_panel_requires_runtime_direct(self) -> None:
        spec = self._make_cute_tcgen05_spec()

        def panel_config(*, runtime_direct: bool | None = None) -> helion.Config:
            config = helion.Config(
                block_sizes=[256, 128, 64],
                pid_type="persistent_interleaved",
                tcgen05_grouped_mode=TCGEN05_GROUPED_MODE_WORKLIST_NM,
                tcgen05_l2_swizzle_size=8,
            )
            if runtime_direct is not None:
                config.config[TCGEN05_GROUPED_RUNTIME_DIRECT_CONFIG_KEY] = (
                    runtime_direct
                )
            return config

        for runtime_direct in (None, False):
            with (
                self.subTest(runtime_direct=runtime_direct),
                self.assertRaisesRegex(
                    exc.InvalidConfig,
                    "requires tcgen05_grouped_runtime_direct=True",
                ),
            ):
                spec.normalize(panel_config(runtime_direct=runtime_direct))

            repaired = panel_config(runtime_direct=runtime_direct)
            spec.normalize(repaired, _fix_invalid=True)
            self.assertEqual(
                repaired.config[TCGEN05_L2_SWIZZLE_SIZE_CONFIG_KEY],
                1,
            )

        runtime_direct = panel_config(runtime_direct=True)
        spec.normalize(runtime_direct)
        self.assertEqual(
            runtime_direct.config[TCGEN05_L2_SWIZZLE_SIZE_CONFIG_KEY],
            8,
        )

    def test_grouped_worklist_seed_fields_round_trip(self) -> None:
        from helion.autotuner.config_generation import ConfigGeneration

        cases = (
            (
                "source_m_tile",
                128,
                TCGEN05_GROUPED_WORKLIST_SOURCE_M_TILE_CONFIG_KEY,
                TCGEN05_GROUPED_WORKLIST_SMALL_SOURCE_M_TILE,
            ),
            (
                "runtime_direct",
                64,
                TCGEN05_GROUPED_RUNTIME_DIRECT_CONFIG_KEY,
                True,
            ),
        )
        for name, block_k, key, expected in cases:
            with self.subTest(name=name):
                spec = self._make_cute_tcgen05_spec()
                seed = helion.Config(
                    block_sizes=[256, 128, block_k],
                    pid_type="persistent_interleaved",
                    tcgen05_grouped_mode=TCGEN05_GROUPED_MODE_WORKLIST_NM,
                )
                seed.config[key] = expected
                spec.compiler_seed_configs = [seed]
                generation = ConfigGeneration(spec)
                [(flat, normalized)] = generation.seed_flat_config_pairs()
                self.assertEqual(normalized.config[key], expected)
                generation.encode_config(flat)
                self.assertEqual(generation.unflatten(flat).config[key], expected)

    def test_grouped_worklist_one_cta_accepts_bk128_ab5(self) -> None:
        spec = self._register_default_cute_tcgen05_mma_analysis(
            self._make_cute_tcgen05_spec()
        )
        config = self._grouped_worklist_config(
            block_sizes=[256, 128, 128],
            source_m_tile=TCGEN05_GROUPED_WORKLIST_SMALL_SOURCE_M_TILE,
            cluster_m=1,
            num_stages=7,
            num_warps=8,
            tcgen05_ab_stages=5,
            tcgen05_acc_stages=2,
            tcgen05_c_stages=2,
            tcgen05_num_epi_warps=4,
            tcgen05_consumer_regs=256,
        )

        spec.normalize(config)

        self.assertEqual(config.block_sizes[:3], [256, 128, 128])
        self.assertEqual(config.config["tcgen05_ab_stages"], 5)
        self.assertEqual(config.config["tcgen05_consumer_regs"], 256)

    def test_grouped_worklist_two_cta_fix_preserves_logical_tile(self) -> None:
        spec = self._make_cute_tcgen05_spec()
        facts.register_mma_analysis(
            spec.tcgen05,
            m_block_id=0,
            n_block_id=1,
            k_block_id=2,
            compile_time_static_extents=(4096, 4096, 4096),
            input_dtype=torch.bfloat16,
            has_leading_passthrough=False,
            explicit_epi_tile_compatible=True,
        )
        surface.allow_cluster_m2_search(spec.tcgen05, static_k=128)

        for source_m_tile in (
            TCGEN05_GROUPED_WORKLIST_SOURCE_M_TILE_DEFAULT,
            TCGEN05_GROUPED_WORKLIST_LARGE_SOURCE_M_TILE,
        ):
            for block_k in (64, 128):
                with self.subTest(
                    source_m_tile=source_m_tile,
                    block_k=block_k,
                ):
                    config = self._grouped_worklist_config(
                        block_sizes=[256, 128, block_k],
                        source_m_tile=source_m_tile,
                    )

                    spec.normalize(config, _fix_invalid=True)

                    self.assertEqual(config.block_sizes[:3], [256, 128, block_k])
                    self.assertEqual(config.config["tcgen05_cluster_m"], 2)
                    self.assertEqual(
                        config.config["pid_type"],
                        "persistent_interleaved",
                    )

    def test_grouped_worklist_search_fix_projects_semantic_tile(self) -> None:
        spec = self._register_default_cute_tcgen05_mma_analysis(
            self._make_cute_tcgen05_spec()
        )
        cases = (
            (32, 1, [128, 256, 32], [256, 128, 64], 1),
            (32, 2, [128, 256, 256], [256, 128, 128], 2),
            # BK=96 is equidistant; the deterministic tie breaks toward 64.
            (224, 1, [128, 256, 96], [256, 128, 64], 2),
            # Exact canary family: a BN neighbor must return to logical BN=128.
            (224, 2, [256, 256, 128], [256, 128, 128], 2),
            (256, 1, [64, 64, 256], [256, 128, 128], 2),
        )
        for source_m_tile, cluster_m, block_sizes, expected, expected_cluster in cases:
            with self.subTest(
                source_m_tile=source_m_tile,
                cluster_m=cluster_m,
                block_sizes=block_sizes,
            ):
                config = self._grouped_worklist_config(
                    block_sizes=[*block_sizes],
                    source_m_tile=source_m_tile,
                    cluster_m=cluster_m,
                )

                repair.fix_search_config(spec._cute_tcgen05_config, config.config)

                self.assertEqual(config.block_sizes[:3], expected)
                self.assertEqual(config.config["tcgen05_cluster_m"], expected_cluster)

    def test_grouped_worklist_search_fix_rejects_no_divisible_block_k(self) -> None:
        spec = self._register_default_cute_tcgen05_mma_analysis(
            self._make_cute_tcgen05_spec()
        )
        surface.allow_cluster_m2_search(spec.tcgen05, static_k=96)
        config = self._grouped_worklist_config(
            block_sizes=[256, 256, 128],
            source_m_tile=224,
        )

        with self.assertRaisesRegex(exc.InvalidConfig, "no supported block_k"):
            spec.normalize(config, _fix_invalid=True)

    def test_grouped_worklist_config_generation_canonicalizes_neighbors(
        self,
    ) -> None:
        cases = (
            (32, 1, 256, 32, 1, 64),
            (32, 2, 256, 256, 2, 128),
            (224, 1, 256, 32, 2, 64),
            (224, 2, 256, 128, 2, 128),
            (256, 1, 64, 256, 2, 128),
        )
        for (
            source_m_tile,
            sampled_cluster,
            sampled_bn,
            sampled_bk,
            expected_cluster,
            expected_bk,
        ) in cases:
            with self.subTest(
                source_m_tile=source_m_tile,
                sampled_cluster=sampled_cluster,
                sampled_bk=sampled_bk,
            ):
                spec = self._register_default_cute_tcgen05_mma_analysis(
                    self._make_cute_tcgen05_spec()
                )
                generation, flat, n_flat, k_flat, cluster_flat = (
                    self._grouped_worklist_generation(
                        spec,
                        source_m_tile=source_m_tile,
                    )
                )
                neighbor = [*flat]
                neighbor[n_flat] = sampled_bn
                neighbor[k_flat] = sampled_bk
                neighbor[cluster_flat] = sampled_cluster

                canonical_flat, normalized = generation.canonicalize_flat(neighbor)

                self.assertEqual(normalized.block_sizes[:3], [256, 128, expected_bk])
                self.assertEqual(
                    normalized.config["tcgen05_cluster_m"], expected_cluster
                )
                self.assertEqual(canonical_flat[n_flat], 128)
                self.assertEqual(canonical_flat[k_flat], expected_bk)
                self.assertEqual(canonical_flat[cluster_flat], expected_cluster)

    def test_grouped_worklist_config_generation_uses_fact_static_k(self) -> None:
        spec = self._register_default_cute_tcgen05_mma_analysis(
            self._make_cute_tcgen05_spec()
        )
        self._add_cute_tcgen05_matmul_fact(spec, static_k=192)
        # A fact for another semantic K block must not constrain this MMA.
        self._add_cute_tcgen05_matmul_fact(
            spec,
            static_k=96,
            k_block_id=1,
        )
        self.assertIsNone(spec._cute_tcgen05_config.cluster_m2_search_constraints)
        generation, flat, _n_flat, k_flat, _cluster_flat = (
            self._grouped_worklist_generation(
                spec,
                source_m_tile=224,
            )
        )
        neighbor = [*flat]
        neighbor[k_flat] = 128

        canonical_flat, normalized = generation.canonicalize_flat(neighbor)

        self.assertEqual(normalized.block_sizes[:3], [256, 128, 64])
        self.assertEqual(canonical_flat[k_flat], 64)

    def test_grouped_worklist_config_generation_uses_aliased_fact_static_k(
        self,
    ) -> None:
        spec = self._register_default_cute_tcgen05_mma_analysis(
            self._make_cute_tcgen05_spec()
        )
        k_spec = spec.block_sizes[2]
        k_spec.block_ids.append(7)
        spec.block_sizes[2] = k_spec
        self._add_cute_tcgen05_matmul_fact(spec, static_k=192, k_block_id=7)
        generation, flat, _n_flat, k_flat, _cluster_flat = (
            self._grouped_worklist_generation(
                spec,
                source_m_tile=224,
            )
        )
        neighbor = [*flat]
        neighbor[k_flat] = 128

        canonical_flat, normalized = generation.canonicalize_flat(neighbor)

        self.assertEqual(normalized.block_sizes[:3], [256, 128, 64])
        self.assertEqual(canonical_flat[k_flat], 64)

    def test_grouped_worklist_fact_static_k_rejects_without_constraints(
        self,
    ) -> None:
        spec = self._register_default_cute_tcgen05_mma_analysis(
            self._make_cute_tcgen05_spec()
        )
        self._add_cute_tcgen05_matmul_fact(spec, static_k=96)
        self.assertIsNone(spec._cute_tcgen05_config.cluster_m2_search_constraints)
        config = self._grouped_worklist_config(source_m_tile=224)

        with self.assertRaisesRegex(exc.InvalidConfig, "no supported block_k"):
            spec.normalize(config, _fix_invalid=True)

    def test_grouped_worklist_config_generation_respects_k_constraints(
        self,
    ) -> None:
        cases = (
            # BK128 does not divide K192, so choose the exact BK64 profile.
            (192, None, False, 224, 2, 1, 128, 2, 64),
            # Generic max-K-tile limits must not rewrite a valid one-CTA BK64.
            (32768, None, False, 32, 1, 1, 64, 1, 64),
            # Generic edge-tail policy must not select a non-dividing worklist BK.
            (192, None, True, 224, 2, 2, 128, 2, 64),
            # The source-32 two-CTA profile owns the same exact-divisibility rule.
            (192, None, True, 32, 2, 2, 128, 2, 64),
            # Generic constraints and matching semantic facts are intersected.
            (256, 192, False, 224, 2, 2, 128, 2, 64),
        )
        for (
            static_k,
            fact_static_k,
            allow_edge_k_tail_family,
            source_m_tile,
            seed_cluster,
            sampled_cluster,
            sampled_bk,
            expected_cluster,
            expected_bk,
        ) in cases:
            with self.subTest(
                static_k=static_k,
                allow_edge_k_tail_family=allow_edge_k_tail_family,
                source_m_tile=source_m_tile,
                sampled_cluster=sampled_cluster,
            ):
                spec = self._register_default_cute_tcgen05_mma_analysis(
                    self._make_cute_tcgen05_spec()
                )
                if fact_static_k is not None:
                    self._add_cute_tcgen05_matmul_fact(
                        spec,
                        static_k=fact_static_k,
                    )
                surface.allow_cluster_m2_search(
                    spec.tcgen05,
                    static_k=static_k,
                    allow_edge_k_tail_family=allow_edge_k_tail_family,
                )
                generation, flat, n_flat, k_flat, cluster_flat = (
                    self._grouped_worklist_generation(
                        spec,
                        source_m_tile=source_m_tile,
                        cluster_m=seed_cluster,
                    )
                )
                neighbor = [*flat]
                neighbor[n_flat] = 256
                neighbor[k_flat] = sampled_bk
                neighbor[cluster_flat] = sampled_cluster

                canonical_flat, normalized = generation.canonicalize_flat(neighbor)

                self.assertEqual(normalized.block_sizes[:3], [256, 128, expected_bk])
                self.assertEqual(
                    normalized.config["tcgen05_cluster_m"], expected_cluster
                )
                self.assertEqual(canonical_flat[n_flat], 128)
                self.assertEqual(canonical_flat[k_flat], expected_bk)
                self.assertEqual(canonical_flat[cluster_flat], expected_cluster)

    def test_grouped_worklist_two_cta_seed_survives_without_generic_constraints(
        self,
    ) -> None:
        spec = self._register_default_cute_tcgen05_mma_analysis(
            self._make_cute_tcgen05_spec()
        )
        self.assertIsNone(spec._cute_tcgen05_config.cluster_m2_search_constraints)

        for source_m_tile in (
            TCGEN05_GROUPED_WORKLIST_SOURCE_M_TILE_DEFAULT,
            TCGEN05_GROUPED_WORKLIST_LARGE_SOURCE_M_TILE,
        ):
            with self.subTest(source_m_tile=source_m_tile):
                generation, flat, _n_flat, _k_flat, _cluster_flat = (
                    self._grouped_worklist_generation(
                        spec,
                        source_m_tile=source_m_tile,
                    )
                )
                [seed] = spec.compiler_seed_configs
                spec.compiler_default_config = seed

                effective = spec.default_config()
                self.assertEqual(effective.config["tcgen05_cluster_m"], 2)
                self.assertEqual(effective.config["block_sizes"][:3], [256, 128, 64])

                [(seed_flat, normalized)] = generation.seed_flat_config_pairs()
                self.assertEqual(seed_flat, flat)
                self.assertEqual(normalized.config["tcgen05_cluster_m"], 2)
                unflattened = generation.unflatten([*flat])
                self.assertEqual(unflattened.config["tcgen05_cluster_m"], 2)
                self.assertEqual(unflattened.config["block_sizes"][:3], [256, 128, 64])

    def test_tcgen05_search_fields_do_not_leak_to_other_backends(self) -> None:
        from helion._compiler.metal.backend import MetalBackend
        from helion._compiler.pallas.backend import PallasBackend
        from helion._compiler.triton.backend import TileIRBackend
        from helion._compiler.triton.backend import TritonBackend
        from helion.autotuner.config_generation import ConfigGeneration
        from helion.autotuner.config_spec import BlockSizeSpec
        from helion.autotuner.config_spec import ConfigSpec

        for backend in (
            TritonBackend(),
            PallasBackend(),
            TileIRBackend(),
            MetalBackend(),
        ):
            spec = ConfigSpec(backend=backend)
            # Only the CuTe surface builds a tcgen05 facade for its spec.
            self.assertIsNone(spec._cute_tcgen05_config)
            spec.block_sizes.append(
                BlockSizeSpec(block_id=0, size_hint=128, max_size=128)
            )
            flat_keys = {key for key, _count, _is_sequence in spec.flat_key_layout()}
            self.assertFalse(
                any(key.startswith("tcgen05_") for key in flat_keys),
                f"{backend.name} search surface leaked tcgen05 keys: {flat_keys}",
            )
            default_config = spec.default_config()
            self.assertFalse(
                any(key.startswith("tcgen05_") for key in default_config.config),
                f"{backend.name} default config leaked tcgen05 keys: "
                f"{default_config.config}",
            )
            gen = ConfigGeneration(spec)
            generated_config = gen.unflatten(gen.default_flat())
            self.assertFalse(
                any(key.startswith("tcgen05_") for key in generated_config.config),
                f"{backend.name} generated config leaked tcgen05 keys: "
                f"{generated_config.config}",
            )

    def test_explicit_tcgen05_strategy_config_validation(self) -> None:
        spec = self._make_cute_tcgen05_spec()

        with self.assertRaisesRegex(
            exc.InvalidConfig,
            "tcgen05 strategy invariants violated",
        ):
            spec.normalize(
                helion.Config(
                    block_sizes=[128, 128, 64],
                    tcgen05_strategy="role_local_monolithic",
                    tcgen05_warp_spec_c_input_warps=1,
                )
            )

        with self.assertRaises(exc.InvalidConfig):
            spec.normalize(
                helion.Config(
                    block_sizes=[128, 128, 64],
                    **{
                        TCGEN05_SCHED_CONSUMER_WAIT_MODE_CONFIG_KEY: (
                            TCGEN05_SCHED_CONSUMER_WAIT_MODE_WARP_LEADER
                        )
                    },
                )
            )

        config = helion.Config(
            block_sizes=[128, 128, 64],
            tcgen05_strategy="role_local_with_scheduler",
            tcgen05_warp_spec_scheduler_warps=1,
            tcgen05_warp_spec_c_input_warps=1,
        )
        spec.normalize(config)
        self.assertEqual(config.config["tcgen05_strategy"], "role_local_with_scheduler")
        self.assertEqual(config.config["tcgen05_warp_spec_c_input_warps"], 1)

    def test_grouped_static_reserved_sms_envelope(self) -> None:
        spec = self._make_cute_tcgen05_spec()

        def grouped_config(reserved_sms: object) -> helion.Config:
            config = helion.Config(
                block_sizes=[128, 64, 64],
                pid_type=TCGEN05_TWO_CTA_SEED_PID_TYPE,
            )
            config.config.update(
                {
                    TCGEN05_GROUPED_MODE_CONFIG_KEY: TCGEN05_GROUPED_MODE_DYNAMIC,
                    TCGEN05_GROUPED_STATIC_RESERVED_SMS_CONFIG_KEY: reserved_sms,
                }
            )
            return config

        for mode in (True, "unknown", None):
            invalid = helion.Config(
                block_sizes=[128, 64, 64],
                **{TCGEN05_GROUPED_MODE_CONFIG_KEY: mode},
            )
            with self.assertRaisesRegex(exc.InvalidConfig, "grouped_mode"):
                spec.normalize(invalid)
            spec.normalize(invalid, _fix_invalid=True)
            self.assertNotIn(TCGEN05_GROUPED_MODE_CONFIG_KEY, invalid.config)

        for reserved_sms in (4, 0):
            config = grouped_config(reserved_sms)
            spec.normalize(config)
            if reserved_sms:
                self.assertEqual(
                    config.config[TCGEN05_GROUPED_STATIC_RESERVED_SMS_CONFIG_KEY],
                    reserved_sms,
                )
            else:
                self.assertNotIn(
                    TCGEN05_GROUPED_STATIC_RESERVED_SMS_CONFIG_KEY,
                    config.config,
                )

        cases: tuple[tuple[str, dict[str, object]], ...] = (
            ("missing_grouped_mode", {}),
            (
                "static_mode",
                {
                    "pid_type": TCGEN05_TWO_CTA_SEED_PID_TYPE,
                    TCGEN05_GROUPED_MODE_CONFIG_KEY: TCGEN05_GROUPED_MODE_STATIC,
                },
            ),
            (
                "nonpersistent_pid",
                {
                    "pid_type": "flat",
                    TCGEN05_GROUPED_MODE_CONFIG_KEY: TCGEN05_GROUPED_MODE_DYNAMIC,
                },
            ),
        )

        for name, extra_config in cases:
            with self.subTest(name=name):
                config = helion.Config(block_sizes=[128, 64, 64])
                config.config.update(extra_config)
                config.config[TCGEN05_GROUPED_STATIC_RESERVED_SMS_CONFIG_KEY] = 5
                spec.normalize(config)
                self.assertNotIn(
                    TCGEN05_GROUPED_STATIC_RESERVED_SMS_CONFIG_KEY,
                    config.config,
                )

        for value in (-1, True, "4", None, TCGEN05_GROUPED_STATIC_RESERVED_SMS_MAX + 1):
            with (
                self.subTest(value=value),
                self.assertRaisesRegex(exc.InvalidConfig, "reserved_sms"),
            ):
                spec.normalize(grouped_config(value))
            repaired = grouped_config(value)
            spec.normalize(repaired, _fix_invalid=True)
            self.assertNotIn(
                TCGEN05_GROUPED_STATIC_RESERVED_SMS_CONFIG_KEY,
                repaired.config,
            )

    def test_grouped_grid_multiplier_requires_independent_worklist(self) -> None:
        spec = self._make_cute_tcgen05_spec()

        def make_config(grouped_mode: str, multiplier: int) -> helion.Config:
            return helion.Config(
                block_sizes=[256, 128, 64],
                num_sm_multiplier=multiplier,
                pid_type=TCGEN05_TWO_CTA_SEED_PID_TYPE,
                tcgen05_grouped_mode=grouped_mode,
            )

        for grouped_mode, multiplier in (
            (TCGEN05_GROUPED_MODE_STATIC, 2),
            (TCGEN05_GROUPED_MODE_DYNAMIC, 2),
            (TCGEN05_GROUPED_MODE_DIRECT, 2),
            (TCGEN05_GROUPED_MODE_WORKLIST_NM, 3),
        ):
            with self.subTest(grouped_mode=grouped_mode, multiplier=multiplier):
                with self.assertRaisesRegex(
                    exc.InvalidConfig, "independent single-CTA N,M worklist"
                ):
                    spec.normalize(make_config(grouped_mode, multiplier))

                repaired = make_config(grouped_mode, multiplier)
                spec.normalize(repaired, _fix_invalid=True)
                self.assertNotIn("num_sm_multiplier", repaired.config)

        independent = make_config(TCGEN05_GROUPED_MODE_WORKLIST_NM, 2)
        spec.normalize(independent)
        self.assertEqual(independent.config["num_sm_multiplier"], 2)

    def test_grouped_clc_rejects_ignored_occupancy_limits(self) -> None:
        from helion._compiler.cute.strategies import (
            TCGEN05_PERSISTENCE_MODEL_CONFIG_KEY,
        )
        from helion._compiler.cute.strategies import Tcgen05PersistenceModel

        spec = self._make_cute_tcgen05_spec()

        def make_config() -> helion.Config:
            return helion.Config(
                block_sizes=[256, 128, 64],
                pid_type=TCGEN05_TWO_CTA_SEED_PID_TYPE,
                tcgen05_strategy="role_local_with_scheduler",
                tcgen05_warp_spec_scheduler_warps=1,
                **{
                    TCGEN05_GROUPED_MODE_CONFIG_KEY: (TCGEN05_GROUPED_MODE_WORKLIST_NM),
                    TCGEN05_GROUPED_RUNTIME_DIRECT_CONFIG_KEY: True,
                    TCGEN05_GROUPED_STATIC_RESERVED_SMS_CONFIG_KEY: 4,
                    TCGEN05_PERSISTENCE_MODEL_CONFIG_KEY: (
                        Tcgen05PersistenceModel.CLC_PERSISTENT.value
                    ),
                },
            )

        with self.assertRaisesRegex(exc.InvalidConfig, "exact full tile-record grid"):
            spec.normalize(make_config())

        repaired = make_config()
        spec.normalize(repaired, _fix_invalid=True)
        self.assertNotIn(
            TCGEN05_GROUPED_STATIC_RESERVED_SMS_CONFIG_KEY,
            repaired.config,
        )

    def test_grouped_static_problem_signature_envelope(self) -> None:
        spec = self._make_cute_tcgen05_spec()
        key = TCGEN05_GROUPED_STATIC_PROBLEM_SIGNATURE_CONFIG_KEY
        signature = [2, 128, 64, 32, 16, 128, 1536]

        def make_config(
            value: object, mode: object = TCGEN05_GROUPED_MODE_DIRECT
        ) -> helion.Config:
            config = helion.Config(
                block_sizes=[128, 64, 64],
                pid_type="persistent_interleaved",
            )
            config.config[key] = value
            if mode is not None:
                config.config[TCGEN05_GROUPED_MODE_CONFIG_KEY] = mode
            return config

        config = make_config(signature)
        spec.normalize(config)
        self.assertEqual(config.config[key], signature)
        minimized = config.minimize(spec)
        spec.normalize(minimized)
        self.assertEqual(minimized.config[key], signature)

        dynamic = make_config(signature, TCGEN05_GROUPED_MODE_DYNAMIC)
        spec.normalize(dynamic)
        self.assertEqual(dynamic.config[key], signature)

        static = make_config(signature, TCGEN05_GROUPED_MODE_STATIC)
        spec.normalize(static)
        self.assertEqual(static.config[key], signature)

        invalid_values = (
            (2, 128, 64, 32, 16, 128, 1536),
            [True, 128, 64, 32],
            [2, 128, 64, 32],
            [1, 128, 0, 32],
        )
        for value in invalid_values:
            with self.subTest(value=value):
                invalid = make_config(value)
                with self.assertRaisesRegex(exc.InvalidConfig, key):
                    spec.normalize(invalid)
                fixed = make_config(value)
                spec.normalize(fixed, _fix_invalid=True)
                self.assertNotIn(key, fixed.config)

        for mode in (None, TCGEN05_GROUPED_MODE_WORKLIST_NM):
            with self.subTest(mode=mode):
                invalid = make_config(signature, mode)
                with self.assertRaisesRegex(exc.InvalidConfig, key):
                    spec.normalize(invalid)
                fixed = make_config(signature, mode)
                spec.normalize(fixed, _fix_invalid=True)
                self.assertNotIn(key, fixed.config)

    def test_deep_ab_stage_mode_envelopes_and_stage7_roundtrip(self) -> None:
        def selected_config() -> helion.Config:
            return self._grouped_worklist_config(
                pid_type=TCGEN05_TWO_CTA_SEED_PID_TYPE,
                num_stages=7,
                num_warps=8,
                tcgen05_ab_stages=7,
                tcgen05_acc_stages=2,
                tcgen05_c_stages=2,
                tcgen05_num_epi_warps=4,
                tcgen05_consumer_regs=240,
            )

        def dynamic_config(
            ab_stages: int, c_stages: int | None = None
        ) -> helion.Config:
            config = helion.Config(
                block_sizes=[128, 64, 64],
                pid_type=TCGEN05_TWO_CTA_SEED_PID_TYPE,
                tcgen05_ab_stages=ab_stages,
                tcgen05_grouped_mode=TCGEN05_GROUPED_MODE_DYNAMIC,
            )
            if c_stages is not None:
                config.config["tcgen05_c_stages"] = c_stages
            return config

        spec = self._register_default_cute_tcgen05_mma_analysis(
            self._make_cute_tcgen05_spec()
        )
        grouped_ab4 = dynamic_config(4)
        spec.normalize(grouped_ab4)
        grouped_ab4.config["tcgen05_ab_stages"] = 4.0
        with self.assertRaisesRegex(exc.InvalidConfig, "tcgen05_ab_stages"):
            spec.normalize(grouped_ab4)

        grouped_ab8 = dynamic_config(8, 4)
        spec.normalize(grouped_ab8)
        self.assertEqual(grouped_ab8.config["tcgen05_ab_stages"], 8)
        minimized_ab8 = grouped_ab8.minimize(spec)
        spec.normalize(minimized_ab8)
        self.assertEqual(minimized_ab8.config["tcgen05_ab_stages"], 8)
        self.assertEqual(minimized_ab8.config["tcgen05_c_stages"], 4)

        for ab_stages, c_stages in ((8, 2), (4, 4)):
            mismatched = dynamic_config(ab_stages, c_stages)
            with (
                self.subTest(ab_stages=ab_stages, c_stages=c_stages),
                self.assertRaisesRegex(exc.InvalidConfig, "tcgen05_ab_stages"),
            ):
                spec.normalize(mismatched)

        config = selected_config()
        spec.normalize(config)
        self.assertEqual(config.block_sizes, [256, 128, 64])
        self.assertEqual(config.config["tcgen05_ab_stages"], 7)
        minimized = config.minimize(spec)
        self.assertNotIn("tcgen05_cluster_n", minimized.config)
        self.assertNotIn("tcgen05_acc_stages", minimized.config)
        self.assertNotIn("tcgen05_c_stages", minimized.config)
        spec.normalize(minimized)
        self.assertEqual(minimized.config["tcgen05_ab_stages"], 7)

        constrained_spec = self._constrained_grouped_worklist_spec(1)
        with self.assertRaisesRegex(exc.InvalidConfig, "tcgen05_ab_stages"):
            constrained_spec.normalize(selected_config())

    def test_grouped_worklist_two_cta_deep_ab_uses_conservative_smem_capacity(
        self,
    ) -> None:
        def selected_config(source_m_tile: int, ab_stages: int) -> helion.Config:
            return self._grouped_worklist_config(
                source_m_tile=source_m_tile,
                pid_type=TCGEN05_TWO_CTA_SEED_PID_TYPE,
                tcgen05_ab_stages=ab_stages,
            )

        for invalid_cluster_m in (True, 4):
            with self.subTest(invalid_cluster_m=invalid_cluster_m):
                invalid = selected_config(
                    TCGEN05_GROUPED_WORKLIST_SOURCE_M_TILE_DEFAULT,
                    7,
                )
                invalid.config["tcgen05_cluster_m"] = invalid_cluster_m
                self.assertIsNone(
                    resolve_tcgen05_grouped_worklist_mma_profile(
                        invalid,
                        block_k=64,
                    )
                )

        b200_capacity_bytes = TCGEN05_AB_STAGES_THREE_MIN_DEVICE_SMEM_OPTIN
        constrained_budget_bytes = (
            b200_capacity_bytes - TCGEN05_AB_STAGES_THREE_RESERVED_SMEM_BYTES
        )
        cases = (
            (TCGEN05_GROUPED_WORKLIST_SOURCE_M_TILE_DEFAULT, 7, True, 232_448),
            (TCGEN05_GROUPED_WORKLIST_LARGE_SOURCE_M_TILE, 6, True, 214_016),
            (TCGEN05_GROUPED_WORKLIST_LARGE_SOURCE_M_TILE, 7, False, 246_784),
        )
        for source_m_tile, ab_stages, should_fit, required_bytes in cases:
            with self.subTest(
                source_m_tile=source_m_tile,
                ab_stages=ab_stages,
                should_fit=should_fit,
            ):
                config = selected_config(source_m_tile, ab_stages)
                profile = resolve_tcgen05_grouped_worklist_mma_profile(
                    config,
                    block_k=64,
                )
                assert profile is not None
                self.assertEqual((profile.mma_m, profile.mma_n), (256, source_m_tile))
                self.assertEqual(
                    tcgen05_grouped_worklist_smem_bytes(
                        group_count=1,
                        device_split_sizes=False,
                        sched_stage_count=1,
                        bm=profile.mma_m,
                        bn=profile.mma_n,
                        bk=64,
                        dtype_bytes=2,
                        ab_stages=ab_stages,
                        acc_stages=2,
                        c_stages=2,
                        cluster_m=2,
                    ),
                    required_bytes,
                )

                spec = self._constrained_grouped_worklist_spec(constrained_budget_bytes)
                facts.register_grouped_worklist_smem_facts(
                    spec.tcgen05,
                    group_count=1,
                    device_split_sizes=False,
                )
                if should_fit:
                    spec.normalize(config)
                else:
                    with self.assertRaisesRegex(exc.InvalidConfig, "tcgen05_ab_stages"):
                        spec.normalize(config)

    def test_grouped_worklist_deep_ab_normalization_uses_device_split_facts(
        self,
    ) -> None:
        config = self._grouped_worklist_config(
            pid_type=TCGEN05_TWO_CTA_SEED_PID_TYPE,
            tcgen05_ab_stages=7,
        )
        constrained_budget_bytes = (
            TCGEN05_AB_STAGES_THREE_MIN_DEVICE_SMEM_OPTIN
            - TCGEN05_AB_STAGES_THREE_RESERVED_SMEM_BYTES
        )
        for group_count, should_fit in ((20, True), (21, False)):
            with self.subTest(group_count=group_count, should_fit=should_fit):
                spec = self._constrained_grouped_worklist_spec(constrained_budget_bytes)
                facts.register_grouped_worklist_smem_facts(
                    spec.tcgen05,
                    group_count=group_count,
                    device_split_sizes=True,
                )
                if should_fit:
                    spec.normalize(helion.Config.from_dict(config.config))
                else:
                    with self.assertRaisesRegex(exc.InvalidConfig, "tcgen05_ab_stages"):
                        spec.normalize(helion.Config.from_dict(config.config))

    def test_reviewed_grouped_worklist_seeds_fit_conservative_b200_smem(self) -> None:
        seed_inputs = (
            (6, 6 * 32, 4096, 4096, "k", 32),
            (6, 6 * 224, 7168, 3072, "k", 224),
            (8, 8 * 4096, 4096, 2048, "k", 256),
            (8, 8 * 4096, 4096, 2048, "n", 256),
        )
        reviewed_configs = [
            config
            for groups, packed_m, n, k, b_major, source_m_tile in seed_inputs
            for config in _tcgen05_grouped_worklist_seed_family(
                groups=groups,
                packed_m=packed_m,
                n=n,
                k=k,
                b_major=b_major,
                source_m_tile=source_m_tile,
                num_sm=148,
                target_policy=GroupedWorklistTargetPolicy(),
            )[0]
        ]
        spec = self._constrained_grouped_worklist_spec(
            TCGEN05_AB_STAGES_THREE_MIN_DEVICE_SMEM_OPTIN
            - TCGEN05_AB_STAGES_THREE_RESERVED_SMEM_BYTES
        )
        facts.register_grouped_worklist_smem_facts(
            spec.tcgen05,
            group_count=8,
            device_split_sizes=False,
        )

        for config in reviewed_configs:
            with self.subTest(config=config.config):
                ab_stages = config.config["tcgen05_ab_stages"]
                assert isinstance(ab_stages, int)
                # AB1-3 use the ordinary admission path; deeper reviewed seeds
                # must pass the conservative all-scheduler SMEM upper bound.
                self.assertTrue(
                    ab_stages < 4
                    or smem._grouped_worklist_nm_ab_config_matches(
                        spec._cute_tcgen05_config, config.config, ab_stages
                    )
                )

    def test_grouped_dynamic_deep_stage_smem_accounts_for_output_dtype(self) -> None:
        from helion._compiler.cute.backend import CuteBackend
        from helion._compiler.cute.tcgen05_config import CuteTcgen05Config

        config = CuteTcgen05Config(ConfigSpec(backend=CuteBackend()))
        with (
            patch.object(
                target_facts,
                "per_cta_smem_capacity_bytes",
                return_value=232448,
            ),
            patch(
                "helion._compiler.cute.tcgen05_config.smem.tcgen05_default_epilogue_tile_size",
                return_value=(128, 32),
            ),
        ):
            self.assertTrue(
                smem.grouped_dynamic_stages_fit_for_target(
                    config,
                    dtype_bytes=2,
                    output_dtype_bytes=2,
                    device=torch.device("cuda"),
                    bm=128,
                    bn=64,
                    bk=64,
                    cluster_m=1,
                    ab_stages=8,
                    c_stages=4,
                )
            )
            self.assertFalse(
                smem.grouped_dynamic_stages_fit_for_target(
                    config,
                    dtype_bytes=2,
                    output_dtype_bytes=4,
                    device=torch.device("cuda"),
                    bm=128,
                    bn=64,
                    bk=64,
                    cluster_m=1,
                    ab_stages=8,
                    c_stages=4,
                )
            )

    def test_direct_cute_config_spec_enforces_clc_arch_gate(self) -> None:
        from helion._compiler.cute.strategies import (
            TCGEN05_PERSISTENCE_MODEL_CONFIG_KEY,
        )
        from helion._compiler.cute.strategies import Tcgen05PersistenceModel

        with (
            patch("torch.cuda.is_available", return_value=True),
            patch("torch.cuda.current_device", return_value=0),
            # ConfigSpec's indexing choices probe the (faked) device through
            # this memoized seam; without a GPU the probe would initialize CUDA.
            patch("helion._compat._supports_tensor_descriptor", return_value=True),
            # Patch the helion seam: torch.cuda.get_device_capability is
            # memoized behind _target_device_capability (is_hip / _is_hip
            # pattern), so the CuTe search surface's capability must
            # be patched at the wrapper, not the cached torch query.
            patch(
                "helion._compat.target_device_capability",
                return_value=(9, 0),
            ),
        ):
            spec = self._make_cute_tcgen05_spec()

        with self.assertRaisesRegex(
            exc.InvalidConfig,
            "requires CUDA compute capability major >= 10",
        ):
            spec.normalize(
                helion.Config(
                    block_sizes=[128, 128, 64],
                    pid_type="persistent_interleaved",
                    tcgen05_strategy="role_local_with_scheduler",
                    tcgen05_warp_spec_scheduler_warps=1,
                    tcgen05_warp_spec_c_input_warps=1,
                    **{
                        TCGEN05_PERSISTENCE_MODEL_CONFIG_KEY: (
                            Tcgen05PersistenceModel.CLC_PERSISTENT.value
                        )
                    },
                )
            )

    def test_aux_kernel_detection_routes_strategy_search_surface(self) -> None:
        spec = self._make_cute_tcgen05_spec()
        tcgen05_config = spec._cute_tcgen05_config

        def choices(fragments: Mapping[str, object], key: str) -> tuple[object, ...]:
            return self._enum_fragment(fragments[key]).choices

        narrow = surface.strategy_autotune_fragments(tcgen05_config)
        self.assertEqual(
            choices(narrow, "tcgen05_strategy"), ("role_local_monolithic",)
        )
        self.assertEqual(choices(narrow, "tcgen05_warp_spec_c_input_warps"), (0,))

        tcgen05_config.aux_kernel_detected = True
        widened = surface.strategy_autotune_fragments(tcgen05_config)
        self.assertEqual(
            choices(widened, "tcgen05_strategy"),
            ("role_local_monolithic", "role_local_with_scheduler"),
        )
        self.assertEqual(
            choices(widened, "tcgen05_warp_spec_c_input_warps"),
            (0, 1),
        )

    def test_compiler_seed_fragments_preserve_base_search_choices(self) -> None:
        spec = self._make_cute_tcgen05_spec()
        spec.compiler_seed_configs = [
            helion.Config(
                pid_type="flat",
                tcgen05_consumer_regs=240,
                tcgen05_strategy="role_local_with_scheduler",
                tcgen05_warp_spec_scheduler_warps=1,
                tcgen05_persistence_model="non_persistent",
            ),
            helion.Config(
                pid_type="persistent_interleaved",
                tcgen05_persistence_model="clc_persistent",
            ),
            helion.Config.from_dict(
                {
                    "tcgen05_consumer_regs": True,
                    "tcgen05_strategy": "invalid",
                    "tcgen05_warp_spec_scheduler_warps": True,
                    "tcgen05_persistence_model": "invalid",
                }
            ),
        ]
        tcgen05_config = spec._cute_tcgen05_config

        consumer = self._enum_fragment(
            surface.consumer_regs_autotune_fragments(tcgen05_config)[
                "tcgen05_consumer_regs"
            ]
        )
        strategy = surface.strategy_autotune_fragments(tcgen05_config)
        persistence = self._enum_fragment(
            surface.persistence_model_autotune_fragments(tcgen05_config)[
                "tcgen05_persistence_model"
            ]
        )
        strategy_fragment = self._enum_fragment(strategy["tcgen05_strategy"])
        scheduler_fragment = self._enum_fragment(
            strategy["tcgen05_warp_spec_scheduler_warps"]
        )

        self.assertEqual(consumer.choices, (256, 240))
        self.assertEqual(consumer.search_choices, (256,))
        self.assertEqual(
            strategy_fragment.choices,
            ("role_local_monolithic", "role_local_with_scheduler"),
        )
        self.assertEqual(strategy_fragment.search_choices, ("role_local_monolithic",))
        self.assertEqual(scheduler_fragment.choices, (0, 1))
        self.assertEqual(scheduler_fragment.search_choices, (0,))
        self.assertEqual(
            persistence.choices,
            ("non_persistent", "static_persistent", "clc_persistent"),
        )
        self.assertEqual(
            persistence.search_choices,
            ("non_persistent", "static_persistent"),
        )

    def test_default_seed_values_do_not_add_degenerate_fragments(self) -> None:
        baseline = self._make_cute_tcgen05_spec()
        baseline_hash = baseline.structural_fingerprint_hash()

        spec = self._make_cute_tcgen05_spec()
        spec.compiler_seed_configs = [
            helion.Config(
                pid_type="flat",
                tcgen05_consumer_regs=256,
                tcgen05_persistence_model="non_persistent",
            )
        ]
        fields = surface.flat_fields(spec._cute_tcgen05_config)

        self.assertNotIn("tcgen05_consumer_regs", fields)
        self.assertNotIn("tcgen05_persistence_model", fields)
        self.assertEqual(spec.structural_fingerprint_hash(), baseline_hash)

        spec.compiler_seed_configs = [
            helion.Config(
                pid_type="flat",
                tcgen05_persistence_model="static_persistent",
            )
        ]
        persistence = self._enum_fragment(
            surface.flat_fields(spec._cute_tcgen05_config)["tcgen05_persistence_model"]
        )
        self.assertEqual(
            persistence.choices,
            ("non_persistent", "static_persistent"),
        )
        self.assertIsNone(persistence.search_choices)
        self.assertNotEqual(spec.structural_fingerprint_hash(), baseline_hash)
        self.assertIn(
            (
                "tcgen05_persistence_model",
                "enum",
                repr("non_persistent"),
                repr("static_persistent"),
            ),
            spec.structural_fingerprint(),
        )

    def test_mixed_grouped_persistence_seed_search_domain(self) -> None:
        from helion.autotuner.config_generation import ConfigGeneration

        spec = self._make_cute_tcgen05_spec()
        spec.target_device_capability = (10, 0)
        spec.allowed_pid_types = ("flat",)
        spec.compiler_seed_configs = [
            helion.Config(
                pid_type="persistent_interleaved",
                tcgen05_grouped_mode=TCGEN05_GROUPED_MODE_WORKLIST_NM,
                tcgen05_grouped_runtime_direct=True,
            ),
            helion.Config(
                pid_type="persistent_interleaved",
                tcgen05_grouped_mode=TCGEN05_GROUPED_MODE_WORKLIST_NM,
                tcgen05_grouped_runtime_direct=True,
                tcgen05_persistence_model="clc_persistent",
                tcgen05_strategy="role_local_with_scheduler",
                tcgen05_warp_spec_scheduler_warps=1,
            ),
        ]

        generation = ConfigGeneration(spec)
        [persistence_index], _ = generation._key_to_flat_indices[
            "tcgen05_persistence_model"
        ]
        persistence = self._enum_fragment(generation.flat_spec[persistence_index])
        self.assertEqual(
            persistence.choices,
            ("non_persistent", "static_persistent", "clc_persistent"),
        )
        self.assertEqual(
            persistence.search_choices,
            ("non_persistent",),
        )
        self.assertEqual(
            persistence.search_values(),
            ["non_persistent"],
        )
        self.assertIn(
            (
                "tcgen05_persistence_model",
                "enum",
                repr("non_persistent"),
                repr("static_persistent"),
                repr("clc_persistent"),
                "search",
                repr("non_persistent"),
            ),
            spec.structural_fingerprint(),
        )

        pairs = generation.seed_flat_config_pairs()
        self.assertEqual(len(pairs), 2)
        by_model = {
            normalized.config["tcgen05_persistence_model"]: flat
            for flat, normalized in pairs
        }
        self.assertEqual(set(by_model), {"static_persistent", "clc_persistent"})
        feature_dim = sum(fragment.dim() for fragment in generation.flat_spec)
        for flat in by_model.values():
            self.assertEqual(len(generation.encode_config(flat)), feature_dim)
        for model in ("static_persistent", "clc_persistent"):
            self.assertEqual(
                persistence.pattern_neighbors(by_model[model][persistence_index]),
                ["non_persistent"],
            )


if __name__ == "__main__":
    unittest.main()


def test_every_cute_only_config_key_is_backend_specific() -> None:
    """The base backend accepts every key outside BACKEND_SPECIFIC_KEYS, so a
    CuTe-only knob missing from the set reaches Triton configs unrejected."""
    from helion.autotuner.config_spec import BACKEND_SPECIFIC_KEYS
    from helion.autotuner.config_spec import VALID_KEYS

    cute_only = {key for key in VALID_KEYS if key.startswith(("cute_", "tcgen05_"))}
    assert cute_only
    assert sorted(cute_only - BACKEND_SPECIFIC_KEYS) == []
