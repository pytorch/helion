from __future__ import annotations

import json
import math
import unittest

import pytest
import torch

import helion
from helion._testing.cute_codegen import cpu_bind
from helion.autotuner.config_model.features import FEATURES_VERSION
from helion.autotuner.config_model.features import config_features
from helion.autotuner.config_model.features import kernel_features
from helion.autotuner.config_model.features import knob_by_axis
import helion.language as hl

pytestmark = pytest.mark.cpu_only


@helion.kernel(backend="cute", autotune_effort="none")
def _add_transposed(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(0), x.size(1)], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([x.size(0), x.size(1)]):
        out[tile_m, tile_n] = x[tile_m, tile_n] + y[tile_m, tile_n]
    return out


@helion.kernel(backend="cute", autotune_effort="none")
def _row_sum(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(0)], dtype=x.dtype, device=x.device)
    for tile_m in hl.tile(x.size(0)):
        out[tile_m] = x[tile_m, :].sum(-1)
    return out


@helion.kernel(backend="cute", autotune_effort="none")
def _matmul(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    m, k = x.size()
    n = y.size(1)
    out = torch.empty([m, n], dtype=x.dtype, device=x.device)
    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, x[tile_m, tile_k], y[tile_k, tile_n])
        out[tile_m, tile_n] = acc.to(x.dtype)
    return out


@helion.kernel(backend="cute", autotune_effort="none")
def _fixed_add(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile_m, tile_n in hl.tile(x.size(), block_size=[8, 64]):
        out[tile_m, tile_n] = x[tile_m, tile_n] + 1
    return out


@helion.kernel(backend="cute", autotune_effort="none")
def _two_pass_rows(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    m, n = x.size()
    for tile_m in hl.tile(m):
        acc = hl.zeros([tile_m], dtype=torch.float32)
        for tile_n in hl.tile(n):
            acc = acc + x[tile_m, tile_n].float().sum(-1)
        for tile_n in hl.tile(n):
            out[tile_m, tile_n] = (x[tile_m, tile_n].float() - acc[:, None]).to(x.dtype)
    return out


_BOUND: dict[str, object] = {}


def _bound(name: str = "add") -> object:
    """One CPU binding per kernel for the module: a row-major add with one
    transposed operand, a row sum, a matmul, an add with fixed block sizes
    and a row kernel with two loops over the row, one after the other."""
    if name not in _BOUND:
        bf16 = torch.bfloat16
        if name == "add":
            x = torch.randn(256, 512, dtype=bf16)
            y = torch.randn(512, 256, dtype=bf16).t()
            _BOUND[name] = cpu_bind(_add_transposed, (x, y))
        elif name == "row_sum":
            _BOUND[name] = cpu_bind(_row_sum, (torch.randn(1024, 4096, dtype=bf16),))
        elif name == "fixed":
            _BOUND[name] = cpu_bind(_fixed_add, (torch.randn(1024, 1024, dtype=bf16),))
        elif name == "two_pass":
            _BOUND[name] = cpu_bind(
                _two_pass_rows, (torch.randn(256, 512, dtype=bf16),)
            )
        else:
            x = torch.randn(512, 256, dtype=bf16)
            y = torch.randn(256, 1024, dtype=bf16)
            _BOUND[name] = cpu_bind(_matmul, (x, y))
    return _BOUND[name]


def _features(name: str = "add") -> dict:
    bound = _bound(name)
    with bound.env:
        return kernel_features(bound.host_function.device_ir, bound.env)


def _warp_bytes(config: dict, name: str = "add") -> float:
    surface = _bound(name).env.config_spec.search_surface
    return config_features(_features(name), config, surface)["cute.log2_warp_bytes"]


def _roles(features: dict) -> dict[int, str]:
    return {axis["block_id"]: axis["role"] for axis in features["axes"]}


class TestFeatures(unittest.TestCase):
    def test_kernel_features_describe_the_kernel(self) -> None:
        features = _features()
        self.assertEqual(features["version"], FEATURES_VERSION)
        self.assertEqual(features["backend"], "cute")
        scalars = features["scalars"]
        self.assertEqual(scalars["kernel.loads"], 2)
        self.assertEqual(scalars["kernel.stores"], 1)
        self.assertEqual(scalars["kernel.pointwise"], 1)
        self.assertEqual(scalars["kernel.log2_grid_numel"], math.log2(256 * 512))
        self.assertEqual([a["extent"] for a in features["axes"]], [256, 512])
        self.assertEqual(features["knobs"]["block_sizes"], [[0], [1]])
        # x and the store run along n, y along m: y is a transposing read.
        self.assertEqual(features["contiguous_axis"], 1)
        self.assertEqual(scalars["kernel.transposed_loads"], 1)
        self.assertEqual(scalars["kernel.broadcast_loads"], 0)
        json.dumps(features)  # serializable

    def test_reduction_features(self) -> None:
        features = _features("row_sum")
        scalars = features["scalars"]
        # The rolled reduction loop's copy of the load is not counted again.
        self.assertEqual(scalars["kernel.loads"], 1)
        self.assertEqual(scalars["kernel.reductions"], 1)
        self.assertEqual(scalars["kernel.log2_reduction_extent"], 12)
        self.assertEqual(_roles(features), {0: "grid", 1: "reduction"})
        # The row is read along the reduction, which no grid tile covers.
        self.assertEqual(features["contiguous_axis"], 1)
        self.assertEqual(scalars["kernel.contiguous_axis=reduction"], 1)

    def test_matmul_features(self) -> None:
        features = _features("matmul")
        scalars = features["scalars"]
        self.assertEqual(scalars["kernel.matmul"], 1)
        self.assertEqual(_roles(features), {0: "grid", 1: "grid", 2: "loop"})
        # The problem is the output's, not the k loop's too.
        self.assertEqual(scalars["kernel.log2_grid_numel"], math.log2(512 * 1024))
        # Each operand misses a grid axis: CTAs along it read the same tiles.
        self.assertEqual(scalars["kernel.reused_loads"], 2)
        self.assertEqual(scalars["kernel.broadcast_loads"], 0)
        row = config_features(features, {"block_sizes": [64, 128, 32]})
        self.assertEqual(row["geom.log2_ctas"], math.log2(8 * 8))
        self.assertEqual(row["geom.log2_tile"], math.log2(64 * 128))
        self.assertEqual(row["geom.log2_inner_tile"], 5)

    def test_fixed_block_sizes(self) -> None:
        features = _features("fixed")
        self.assertEqual([a["fixed_block"] for a in features["axes"]], [8, 64])
        row = config_features(features, {})
        self.assertEqual(row["geom.log2_ctas"], math.log2(128 * 16))
        self.assertEqual(row["geom.log2_tile"], math.log2(8 * 64))

    def test_sibling_loops_are_separate_paths(self) -> None:
        features = _features("two_pass")
        # The first loop sums the row: its axis is a reduction.
        self.assertEqual(_roles(features), {0: "grid", 1: "reduction", 2: "loop"})
        self.assertEqual([p["axes"] for p in features["paths"]], [[0, 1], [0, 2]])
        surface = _bound("two_pass").env.config_spec.search_surface
        config = {"block_sizes": [16, 16, 16], "num_threads": [0, 0, 0]}
        row = config_features(features, config, surface)
        # One loop runs at a time: 16 x 16 threads, not 16 x 16 x 16.
        self.assertEqual(row["cute.log2_cta_threads"], 8)
        self.assertEqual(row["geom.log2_inner_tile"], 4)

    def test_config_features_hold_geometry_and_knobs(self) -> None:
        features = _features()
        row = config_features(features, {"block_sizes": [16, 64], "num_warps": 4})
        self.assertEqual(row["knob.num_warps"], 4)
        self.assertEqual(row["knob.block_sizes.max"], 64)
        self.assertEqual(row["geom.log2_ctas"], math.log2(16 * 8))
        self.assertEqual(row["geom.log2_tile"], math.log2(16 * 64))
        self.assertEqual(row["geom.log2_contiguous_block"], math.log2(64))
        # The kernel's scalars are part of every config's features.
        self.assertEqual(row["kernel.loads"], 2)
        # Block sizes that do not fit the kernel give no geometry.
        row = config_features(features, {"block_sizes": [16]})
        self.assertNotIn("geom.log2_ctas", row)

    def test_default_config_features(self) -> None:
        bound = _bound("row_sum")
        spec = bound.env.config_spec
        config = dict(spec.default_config())
        row = config_features(_features("row_sum"), config, spec.search_surface)
        rows = 1024 // config["block_sizes"][0]
        self.assertEqual(row["geom.log2_ctas"], math.log2(rows))
        chunk = config["reduction_loops"][0]
        if chunk is None:
            self.assertEqual(row["geom.rolled_reductions"], 0)
        else:
            self.assertEqual(row["geom.log2_reduction_chunk"], math.log2(chunk))
        # The config omits num_threads: each axis takes a thread per element,
        # at most a CTA's.
        self.assertNotIn("num_threads", config)
        self.assertLessEqual(row["cute.log2_contiguous_threads"], 10)
        self.assertLessEqual(row["cute.log2_cta_threads"], 10)
        # A feature the kernel lacks is left out, not NaN.
        self.assertNotIn("pointwise.sfu_ops", row)
        self.assertTrue(all(math.isfinite(v) for v in row.values()))

    def test_knob_by_axis(self) -> None:
        features = _features()
        self.assertEqual(
            knob_by_axis(features, {"num_threads": [4, 16]}, "num_threads", 0),
            {0: 4, 1: 16},
        )
        self.assertEqual(knob_by_axis(features, {}, "num_threads", 0), {0: 0, 1: 0})
        self.assertIsNone(
            knob_by_axis(features, {"num_threads": [4]}, "num_threads", 0)
        )

    def test_cute_surface_adds_lane_features(self) -> None:
        bound = _bound()
        surface = bound.env.config_spec.search_surface
        config = {
            "block_sizes": [16, 64],
            "num_threads": [4, 16],
            "cute_vector_widths": [1, 4],
        }
        row = config_features(_features(), config, surface)
        # 16 threads along n each walk 4 elements: one 4-wide bf16 vector.
        self.assertEqual(row["cute.vector_bytes"], 8)
        # The launch numbers lanes along m (first in the loop order) first:
        # a warp's 4 lanes along m leave 8 along n, reading 8 x 8 bytes.
        self.assertEqual(row["cute.log2_warp_bytes"], 6)
        # n first: all 16 of its lanes in one warp.
        swapped = {**config, "loop_orders": [[1, 0]]}
        self.assertEqual(_warp_bytes(swapped), 7)
        # 4 threads along n each walk 16 elements in 4-wide vectors: blocked,
        # a warp instruction reads one vector per run; strided, the 4 lanes'
        # vectors sit side by side.
        runs = {**swapped, "num_threads": [4, 4]}
        self.assertEqual(_warp_bytes(runs), 3)
        strided = {**runs, "cute_lane_layouts": ["blocked", "strided"]}
        self.assertEqual(_warp_bytes(strided), 5)
        # Flattened, one thread axis of 64 threads walks n (the last in the
        # order) fastest, 16 elements each: one vector per lane when blocked,
        # 32 lanes' vectors when strided; with m last, no lanes along n.
        flat = {**config, "loop_orders": [[0, 1]], "flatten_loops": [True]}
        self.assertEqual(_warp_bytes(flat), 3)
        flat_strided = {**flat, "cute_lane_layouts": ["strided", "strided"]}
        self.assertEqual(_warp_bytes(flat_strided), 8)
        flat_m = {**flat_strided, "loop_orders": [[1, 0]]}
        self.assertEqual(_warp_bytes(flat_m), 3)
        # A nested tile's threads come after the enclosing tile's: 4 lanes
        # along m leave 8 of the inner n loop's 16 (two-byte strided vectors).
        nested = {
            "block_sizes": [4, 64, 64],
            "num_threads": [4, 16, 16],
            "cute_lane_layouts": ["blocked", "blocked", "strided"],
        }
        self.assertEqual(_warp_bytes(nested, "two_pass"), 4)
        # A reduction lays its lanes out strided whatever the layout knob: 32
        # lanes along the row, of scalars or of 4-wide vectors.
        rows = {"block_sizes": [4], "num_threads": [4, 32], "reduction_loops": [1024]}
        self.assertEqual(_warp_bytes(rows, "row_sum"), 6)
        row_vectors = {**rows, "cute_vector_widths": [4, 1]}
        self.assertEqual(_warp_bytes(row_vectors, "row_sum"), 8)
        self.assertEqual(row["cute.log2_cta_threads"], math.log2(64))
        # y (half the load bytes) is contiguous along m, with fewer threads.
        self.assertAlmostEqual(row["cute.uncoalesced_load_share"], 0.5)
        # A width past what a thread walks is clamped; 0 threads = one per element.
        config = {**config, "num_threads": [4, 0], "cute_vector_widths": [1, 8]}
        row = config_features(_features(), config, surface)
        self.assertEqual(row["cute.vector_bytes"], 2)
        self.assertEqual(row["cute.log2_cta_threads"], math.log2(4 * 64))


if __name__ == "__main__":
    unittest.main()
