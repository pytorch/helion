from __future__ import annotations

import csv
import dataclasses
import json
import math
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import numpy as np
import pytest
import torch

import helion
from helion._testing.cute_codegen import cpu_bind
from helion.autotuner import LFBOTreeSearch
from helion.autotuner import cache_classes
from helion.autotuner.config_model import shipped
from helion.autotuner.config_model.dataset import KernelSamples
from helion.autotuner.config_model.dataset import load_searches
from helion.autotuner.config_model.features import FEATURES_VERSION
from helion.autotuner.config_model.features import config_features
from helion.autotuner.config_model.features import kernel_features
from helion.autotuner.config_model.features import knob_by_axis
from helion.autotuner.config_model.model import ConfigModel
from helion.autotuner.config_model.model import TreeEnsemble
from helion.autotuner.config_model.search import ConfigModelSearch
from helion.autotuner.config_model.search import rank_configs
from helion.autotuner.local_cache import _search_policy_hash
from helion.autotuner.logger import _AUTOTUNE_CSV_FIELDS
from helion.autotuner.logger import _json_safe
import helion.language as hl
from helion.runtime import settings as settings_module
from helion.runtime.settings import Settings
from helion.runtime.settings import default_autotuner_fn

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


def _kernel(name: str, times: dict[int, float], features: dict) -> KernelSamples:
    return KernelSamples(
        run_id=name,
        kernel_name=name,
        features=features,
        samples=[({"block_sizes": [16, b]}, ms) for b, ms in times.items()],
    )


class TestModel(unittest.TestCase):
    def test_learns_a_ranking_across_kernels(self) -> None:
        features = _features()
        # Wider contiguous blocks are faster in every training kernel.
        train = [
            _kernel(
                f"k{i}", {b: (1 + i) * 1024 / b for b in (8, 16, 32, 64, 128)}, features
            )
            for i in range(6)
        ]
        for kind in ("tree", "gbt"):
            model = ConfigModel.fit(train, kind=kind)
            scores = model.score(features, [{"block_sizes": [16, b]} for b in (8, 128)])
            self.assertLess(scores[1], scores[0], kind)
            with tempfile.TemporaryDirectory() as tmp:
                model.save(Path(tmp) / "m.json")
                loaded = ConfigModel.load(Path(tmp) / "m.json")
            self.assertEqual(loaded.feature_names, model.feature_names)
            self.assertEqual(loaded.training["kind"], kind)
            configs = [{"block_sizes": [16, b]} for b in (8, 32, 128)]
            np.testing.assert_array_equal(
                loaded.score(features, configs), model.score(features, configs)
            )

    def test_trees_predict_what_scikit_learn_predicts(self) -> None:
        from sklearn.ensemble import HistGradientBoostingRegressor
        from sklearn.tree import DecisionTreeRegressor

        rng = np.random.default_rng(0)
        x = rng.normal(size=(400, 5))
        y = x[:, 0] * 2 + np.sin(x[:, 1]) + (x[:, 2] > 0)
        # Missing values, which each split sends one way.
        x[rng.random(x.shape) < 0.2] = np.nan
        probe = rng.normal(size=(200, 5))
        probe[rng.random(probe.shape) < 0.3] = np.nan
        for regressor in (
            HistGradientBoostingRegressor(max_iter=20, random_state=0),
            DecisionTreeRegressor(max_depth=6, random_state=0),
        ):
            regressor.fit(x, y)
            ensemble = TreeEnsemble.from_sklearn(regressor)
            # And rows at each split's threshold and just above it, where a
            # comparison in another precision would go the other way.
            edges = [probe]
            for tree in ensemble.trees:
                for feature, threshold in zip(
                    tree.feature, tree.threshold, strict=True
                ):
                    if abs(threshold) == np.finfo(np.float64).max:
                        continue  # a split of missing values from the rest
                    for value in (threshold, np.nextafter(threshold, np.inf)):
                        row = probe[:1].copy()
                        row[0, feature] = value
                        edges.append(row)
            rows = np.concatenate(edges)
            np.testing.assert_array_equal(
                ensemble.predict(rows), regressor.predict(rows)
            )

    def test_load_refuses_files_it_cannot_read(self) -> None:
        features = _features()
        model = ConfigModel.fit(
            [_kernel("k", {8: 2.0, 64: 1.0}, features)], kind="tree"
        )
        data = json.loads(model.to_json())

        def tree(feature: int, left: int) -> dict[str, list[float]]:
            # One split, its right child leaf 1.
            return {
                "feature": [feature],
                "threshold": [0.0],
                "missing_left": [1],
                "left": [left],
                "right": [-2],
                "leaf_value": [1.0, 2.0],
            }

        for change, message in (
            ({"format": "other"}, "not a Helion config model"),
            ({"format_version": 0}, "format version"),
            ({"features_version": 0}, "features version"),
            # A child at or above its parent: a walk from the root may loop.
            ({"trees": [tree(0, left=0)]}, "out of order"),
            ({"trees": [tree(0, left=-3)]}, "out of order"),
            ({"trees": [tree(len(data["feature_names"]), left=-1)]}, "does not name"),
            ({"uses_surface": "false"}, "valid 'uses_surface'"),
            ({"baseline": None}, "valid 'baseline'"),
            (
                {"trees": [{**tree(0, left=-1), "leaf_value": [1.0, float("nan")]}]},
                "not finite",
            ),
            ({"trees": [{"feature": []}]}, "without the arrays"),
            ({"baseline": 10**400}, "valid 'baseline'"),
            (
                {"trees": [{**tree(0, left=-1), "leaf_value": [1.0, 10**400]}]},
                "no list",
            ),
            ({"trees": [{**tree(0, left=-1), "feature": 0}]}, "no list"),
            ({"trees": [{**tree(0, left=-1), "left": [None]}]}, "no list"),
            (
                {"trees": [{**tree(0, left=-1), "threshold": [float("inf")]}]},
                "not finite",
            ),
        ):
            with self.assertRaisesRegex(ValueError, message):
                ConfigModel.from_json(json.dumps({**data, **change}))

    def test_rank_configs_returns_scored_candidates(self) -> None:
        features = _features()
        train = [
            _kernel(f"k{i}", {b: 1024 / b for b in (8, 16, 32, 64, 128)}, features)
            for i in range(3)
        ]
        surface = _bound().env.config_spec.search_surface
        model = ConfigModel.fit(train, kind="tree", surface=surface)
        ranked = rank_configs(_bound(), model, random_configs=8, beam=2, max_rounds=2)
        self.assertGreater(len(ranked), 1)
        self.assertEqual([r.score for r in ranked], sorted(r.score for r in ranked))
        self.assertIn(ranked[0].origin, {"default", "seed", "random", "neighbor"})
        self.assertIn("neighbor", {r.origin for r in ranked})
        # A model trained without the backend's features ranks without them.
        plain = ConfigModel.fit(train, kind="tree")
        self.assertTrue(rank_configs(_bound(), plain, random_configs=8, max_rounds=1))

    def test_cache_keys_name_the_model(self) -> None:
        # A model's choice is not the default search's winner, and another
        # model's or another top_k's choice is neither.
        features = _features()
        surface = _bound().env.config_spec.search_surface
        train = [_kernel("k", {b: 1024 / b for b in (8, 16, 32, 64, 128)}, features)]
        first = ConfigModel.fit(train, kind="tree", surface=surface)
        other = ConfigModel.fit(train, kind="tree", surface=surface, clip_log2=1.0)
        x = torch.randn(256, 512, dtype=torch.bfloat16)
        args = (x, torch.randn(512, 256, dtype=torch.bfloat16).t())

        def key(search: object) -> str:
            return _search_policy_hash(search, cute_flash_search_enabled=False)

        keys = {
            key(LFBOTreeSearch(_bound(), args)),
            key(ConfigModelSearch(_bound(), args, model=first)),
            key(ConfigModelSearch(_bound(), args, model=other)),
            key(ConfigModelSearch(_bound(), args, model=first, top_k=0)),
        }
        self.assertEqual(len(keys), 4)
        self.assertEqual(
            key(ConfigModelSearch(_bound(), args, model=first)),
            key(ConfigModelSearch(_bound(), args, model=first)),
        )

    def test_refuses_kernels_it_cannot_score(self) -> None:
        features = _features()
        train = [_kernel("k", {b: 1024 / b for b in (8, 16, 32)}, features)]
        model = ConfigModel.fit(train, kind="tree")
        model.check_compatible(features, None)
        surface = _bound().env.config_spec.search_surface
        with self.assertRaisesRegex(ValueError, "without the backend"):
            model.check_compatible(features, surface)
        with self.assertRaisesRegex(ValueError, "trained on cute kernels"):
            model.check_compatible({**features, "backend": "triton"}, None)
        with self.assertRaisesRegex(ValueError, "features version"):
            model.check_compatible({**features, "version": 0}, None)


@dataclasses.dataclass
class _KeepsAutotuner:
    """An autotune cache layer that only holds its search: binding on CPU
    leaves the hardware the real layers key by unknown."""

    autotuner: object
    autotuner_factory: object


class TestConfigModelSetting(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(self.enterContext(tempfile.TemporaryDirectory()))
        features = _features()
        surface = _bound().env.config_spec.search_surface
        train = [
            _kernel(f"k{i}", {b: 1024 / b for b in (8, 16, 32, 64, 128)}, features)
            for i in range(3)
        ]
        self.model = ConfigModel.fit(train, kind="tree", surface=surface)
        self.model.save(self.tmp / "cute.json")
        for cached in (
            shipped._read_model,
            shipped.warn_unusable,
            settings_module._warn_config_model_overridden,
        ):
            cached.cache_clear()
            self.addCleanup(cached.cache_clear)

    def _search(
        self, search_args: dict[str, object] | None = None, **settings: object
    ) -> object:
        """The search default_autotuner_fn builds for the add kernel with
        ``settings`` (and the caller's ``search_args``)."""
        kernel = helion.kernel(
            _add_transposed.fn, backend="cute", autotune_effort="quick", **settings
        )
        x = torch.randn(256, 512, dtype=torch.bfloat16)
        y = torch.randn(512, 256, dtype=torch.bfloat16).t()
        bound = cpu_bind(kernel, (x, y))
        layers = {bound.settings.autotune_cache: _KeepsAutotuner}
        with mock.patch.dict(cache_classes, layers):
            return default_autotuner_fn(bound, (x, y), **(search_args or {})).autotuner

    def test_a_model_file_chooses_the_config(self) -> None:
        search = self._search(
            autotune_config_model=str(self.tmp / "cute.json"),
            autotune_config_model_top_k=3,
        )
        self.assertIsInstance(search, ConfigModelSearch)
        self.assertEqual(search.top_k, 3)
        self.assertEqual(search.model.to_json(), self.model.to_json())
        # A model of another backend's kernels: the default search.
        triton = dataclasses.replace(self.model, backend="triton")
        triton.save(self.tmp / "triton.json")
        with self.assertLogs(shipped.log, "WARNING"):
            search = self._search(autotune_config_model=str(self.tmp / "triton.json"))
        self.assertNotIsInstance(search, ConfigModelSearch)
        # Likewise a file that is no model of this Helion's features.
        old = {**json.loads(self.model.to_json()), "features_version": 1}
        (self.tmp / "old.json").write_text(json.dumps(old))
        with self.assertLogs(shipped.log, "WARNING") as logs:
            search = self._search(autotune_config_model=str(self.tmp / "old.json"))
        self.assertIn("features version", logs.output[0])
        self.assertNotIsInstance(search, ConfigModelSearch)
        # A caller's argument that only another search takes: that search.
        with self.assertLogs(shipped.log, "WARNING") as logs:
            search = self._search(
                {"max_generations": 3},
                autotune_config_model=str(self.tmp / "cute.json"),
            )
        self.assertIn("max_generations", logs.output[0])
        self.assertNotIsInstance(search, ConfigModelSearch)
        # A search HELION_AUTOTUNER names comes first, with a warning.
        with (
            mock.patch.dict(os.environ, {"HELION_AUTOTUNER": "RandomSearch"}),
            self.assertLogs(settings_module.log, "WARNING"),
        ):
            search = self._search(autotune_config_model=str(self.tmp / "cute.json"))
        self.assertNotIsInstance(search, ConfigModelSearch)

    def test_a_search_without_a_model_says_why(self) -> None:
        with (
            mock.patch.object(shipped, "_MODELS_DIR", self.tmp / "none"),
            self.assertRaisesRegex(ValueError, "Helion ships no model"),
        ):
            x = torch.randn(256, 512, dtype=torch.bfloat16)
            ConfigModelSearch(_bound(), (x, x.t().contiguous().t()))

    def test_builtin_names_the_model_helion_ships(self) -> None:
        with mock.patch.object(shipped, "_MODELS_DIR", self.tmp):
            search = self._search(autotune_config_model="builtin")
        self.assertIsInstance(search, ConfigModelSearch)
        self.assertEqual(search.top_k, 1)
        # Where Helion ships no model for the backend: the default search.
        with (
            mock.patch.object(shipped, "_MODELS_DIR", self.tmp / "none"),
            self.assertLogs(shipped.log, "WARNING"),
        ):
            search = self._search(autotune_config_model="builtin")
        self.assertNotIsInstance(search, ConfigModelSearch)

    def test_helion_ships_a_cute_model_it_can_read(self) -> None:
        model = shipped.shipped_model("cute")
        assert model is not None
        self.assertEqual(model.backend, "cute")
        self.assertEqual(model.features_version, FEATURES_VERSION)
        self.assertTrue(model.uses_surface)
        ranked = rank_configs(_bound(), model, random_configs=8, max_rounds=1)
        self.assertTrue(ranked)

    def test_top_k_must_not_be_negative(self) -> None:
        with self.assertRaisesRegex(ValueError, "non-negative"):
            Settings(autotune_config_model_top_k=-1)


class TestDataset(unittest.TestCase):
    def test_joins_csv_rows_to_records(self) -> None:
        features = _features()
        # A feature the kernel lacks, which an older log may hold as NaN.
        features = {
            **features,
            "scalars": {
                **features["scalars"],
                "kernel.log2_reduction_extent": math.nan,
            },
        }
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp) / "run"
            record = {
                "run_id": "r1",
                "kernel_name": "k",
                "kernel_features": features,
                "configs": {"a": {"block_sizes": [16, 64]}},
            }
            records = [
                record,
                # A re-run of the search records the configs it timed.
                {**record, "configs": {"b": {"block_sizes": [16, 8]}}},
                # Features of another version are not this Helion's.
                {
                    **record,
                    "run_id": "r2",
                    "kernel_features": {**features, "version": 0},
                },
                # Two searches of one run_id with different features (the id
                # leaves out strides): the CSV cannot tell their times apart.
                {**record, "run_id": "r3"},
                {
                    **record,
                    "run_id": "r3",
                    "kernel_features": {**features, "contiguous_axis": 0},
                },
                # Likewise a search whose record has features of another
                # version (or none) beside one with current features.
                {**record, "run_id": "r4"},
                {**record, "run_id": "r4", "kernel_features": None},
            ]
            # As the autotune log writes them: NaN as text, no NaN literal.
            base.with_suffix(".meta.jsonl").write_text(
                "".join(
                    json.dumps(_json_safe(r), allow_nan=False) + "\n" for r in records
                )
            )
            with base.with_suffix(".csv").open("w", newline="") as f:
                w = csv.writer(f)
                w.writerow(_AUTOTUNE_CSV_FIELDS)
                w.writerow(["r1", "1", "a", "0", "ok", "2.0", "0.1", ""])
                w.writerow(["r1", "2", "a", "0", "ok", "1.5", "0.1", ""])
                w.writerow(["r1", "3", "b", "0", "ok", "4.0", "0.1", ""])
                w.writerow(["r1", "4", "b", "0", "error", "", "0.1", ""])
                w.writerow(["r2", "5", "a", "0", "ok", "1.0", "0.1", ""])
                w.writerow(["r3", "6", "a", "0", "ok", "1.0", "0.1", ""])
                w.writerow(["r4", "7", "a", "0", "ok", "1.0", "0.1", ""])
            (kernel,) = load_searches([base])
        self.assertEqual(kernel.best_ms, 1.5)
        self.assertEqual(sorted(ms for _, ms in kernel.samples), [1.5, 4.0])
        model = ConfigModel.fit([kernel], kind="tree")
        self.assertEqual(
            len(model.score(kernel.features, [{"block_sizes": [16, 8]}])), 1
        )


if __name__ == "__main__":
    unittest.main()
