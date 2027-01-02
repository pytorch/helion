from __future__ import annotations

from dataclasses import dataclass
from dataclasses import field
import json
import logging
import os
from pathlib import Path
import sys
import tempfile
from typing import TYPE_CHECKING
import unittest
from unittest.mock import Mock
from unittest.mock import patch

import pytest
import torch

import helion
from helion import exc
from helion._testing import onlyBackends
from helion._testing import skipIfRefEager
from helion.autotuner.base_search import BaseSearch
from helion.autotuner.benchmark_provider import _ArgumentsLeftBinding
from helion.autotuner.config_spec import CompilerSeeds
from helion.autotuner.config_spec import SearchDimensionInfo
from helion.autotuner.handoff import _HandoffStop
from helion.autotuner.logger import AutotuningLogger
from helion.autotuner.logger import _ElapsedFormatter
from helion.autotuner.metrics import AutotuneMetrics
from helion.autotuner.search_space_logger import DimensionStats
from helion.autotuner.search_space_logger import SearchSpaceReport
from helion.autotuner.search_space_logger import SearchSpaceTracker
from helion.autotuner.search_space_logger import _dimension_from_info
from helion.autotuner.search_space_logger import analyze_search_space
from helion.autotuner.search_space_logger import canonical_config_id
import helion.language as hl
from helion.runtime.config import Config
from helion.runtime.settings import Settings

if TYPE_CHECKING:
    from collections.abc import Callable

pytestmark = pytest.mark.cpu_only


def _add_one(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] + 1
    return out


def test_elapsed_formatter_preserves_plain_messages() -> None:
    record = logging.makeLogRecord({"msg": "compiled %s", "args": ("candidate",)})
    assert _ElapsedFormatter(lambda: 7).format(record) == "[7s] compiled candidate"


@pytest.mark.parametrize("with_exception", [False, True])
def test_elapsed_formatter_preserves_diagnostics(with_exception: bool) -> None:
    stack = "Stack (most recent call last):\n  caller requesting compilation"
    try:
        raise ValueError("candidate exceeds shared memory")
    except ValueError:
        record = logging.makeLogRecord(
            {
                "msg": "skipping %s",
                "args": ("candidate",),
                "exc_info": sys.exc_info() if with_exception else None,
                "stack_info": stack,
            }
        )
    output = _ElapsedFormatter(lambda: 11).format(record)
    assert output.startswith("[11s] skipping candidate\n")
    assert output.endswith(stack)
    if with_exception:
        assert "Traceback (most recent call last):" in output
        assert "test_elapsed_formatter_preserves_diagnostics" in output
        assert "ValueError: candidate exceeds shared memory\n" in output
    else:
        assert "ValueError" not in output


def test_canonical_config_id_preserves_existing_ids() -> None:
    assert (
        canonical_config_id(Config(block_sizes=[32], num_warps=4)) == "29d7df3c0d434e3e"
    )
    assert canonical_config_id(Config(clip=float("inf"))) == "d1993d5fd618154a"


@dataclass
class _FakeConfig:
    """Minimal stand-in for runtime.Config used by the tracker.

    ``SearchSpaceTracker`` reads feature values via ``_extract_feature_value``
    and a canonical config id via ``.config``.
    """

    block_sizes: list[int] = field(kw_only=True)
    loop_orders: list[int] = field(kw_only=True)
    num_warps: int = field(kw_only=True)
    epilogue_subtile: object = field(default=None, kw_only=True)

    @property
    def config(self) -> dict[str, object]:
        return {
            "block_sizes": list(self.block_sizes),
            "loop_orders": list(self.loop_orders),
            "num_warps": self.num_warps,
            "epilogue_subtile": self.epilogue_subtile,
        }

    def get(self, key: str, default: object = None) -> object:
        return self.config.get(key, default)


def _report(
    *,
    dimensions: list[DimensionStats],
    disabled_features: list[str] | None = None,
    shape_constraints: list[str] | None = None,
    backend: str = "triton",
    total: int | None = 138240,
    kernel_name: str = "kernel_under_test",
) -> SearchSpaceReport:
    return SearchSpaceReport(
        kernel_name=kernel_name,
        specialization_key=None,
        backend=backend,
        hardware="NVIDIA H100",
        dimensions=dimensions,
        total_search_space_size=total,
        disabled_features=disabled_features or [],
        shape_constraints=shape_constraints or [],
    )


def _dim(
    name: str, cardinality: int, values: list[object] | None = None
) -> DimensionStats:
    return DimensionStats(
        name=name,
        dim_type="discrete",
        cardinality=cardinality,
        possible_values=values,
    )


class TestDimensionStats(unittest.TestCase):
    def test_summary_line_and_coverage(self) -> None:
        dim = _dim("num_warps", 6, [1, 2, 4, 8, 16, 32])
        for w in (1, 2, 4):
            dim.observe(w)
        self.assertEqual(dim.observed_count, 3)
        self.assertEqual(dim.coverage_percent, 50.0)
        self.assertEqual(dim.to_summary_line(), "num_warps: 3/6 options tested (50.0%)")

    def test_zero_cardinality_renders_not_applicable(self) -> None:
        dim = _dim("epilogue_subtile", 0)
        self.assertFalse(dim.applicable)
        self.assertIn("no autotunable choices", dim.to_summary_line())

    def test_observed_count_clamped_to_cardinality(self) -> None:
        """A deliberately-too-small cardinality estimate clamps the count."""
        dim = _dim("l2_groupings", 4)
        for v in (1, 2, 4, 8, 16):  # 5 distinct, estimate is 4
            dim.observe(v)
        self.assertEqual(dim.observed_count, 4)
        self.assertEqual(dim.coverage_percent, 100.0)


class TestSearchSpaceTracker(unittest.TestCase):
    def test_coverage_denominator_uses_cardinality_when_values_absent(self) -> None:
        """Regression: block_sizes/loop_orders must not divide by zero."""
        dims = [
            _dim("block_sizes", 4096),
            _dim("loop_orders", 24),
            _dim("num_warps", 6, [1, 2, 4, 8, 16, 32]),
        ]
        tracker = SearchSpaceTracker(_report(dimensions=dims))
        for i in range(16):
            tracker.record_config(
                _FakeConfig(
                    block_sizes=[32 + i, 64],
                    loop_orders=[0, 1] if i % 2 else [1, 0],
                    num_warps=[1, 2, 4, 8, 16, 32][i % 6],
                )
            )
        report = tracker.finish("LFBOTreeSearch", 502.5)
        by_name = {d.name: d for d in report.dimensions}

        self.assertEqual(by_name["block_sizes"].cardinality, 4096)
        self.assertEqual(by_name["block_sizes"].observed_count, 16)
        self.assertAlmostEqual(by_name["block_sizes"].coverage_percent, 16 / 4096 * 100)

        self.assertEqual(by_name["loop_orders"].cardinality, 24)
        self.assertEqual(by_name["loop_orders"].observed_count, 2)

        self.assertEqual(by_name["num_warps"].coverage_percent, 100.0)

        # The rendered summary uses cardinality as the denominator, and flags
        # the under-explored dimension.
        joined = "\n".join(_capture(report, "coverage"))
        self.assertIn("block_sizes: 16/4096 options tested", joined)
        self.assertIn("only 16 of 4096 values tested", joined)

    def test_empty_dimension_reports_zero_not_crash(self) -> None:
        dims = [_dim("loop_orders", 0)]
        tracker = SearchSpaceTracker(_report(dimensions=dims))
        report = tracker.finish("LFBOTreeSearch", 1.0)
        self.assertEqual(report.dimensions[0].cardinality, 0)
        self.assertEqual(report.dimensions[0].coverage_percent, 0.0)

    def test_zero_option_feature_excluded_from_aggregates(self) -> None:
        dims = [_dim("epilogue_subtile", 0), _dim("num_warps", 6, [1, 2, 4, 8, 16, 32])]
        tracker = SearchSpaceTracker(_report(dimensions=dims))
        for w in (1, 2, 4, 8, 16, 32):
            tracker.record_config(
                _FakeConfig(block_sizes=[32], loop_orders=[0], num_warps=w)
            )
        report = tracker.finish("LFBOTreeSearch", 1.0)
        self.assertEqual(report.avg_feature_coverage, 100.0)
        self.assertEqual(report.min_feature_coverage, 100.0)

    def test_keys_without_a_config_attribute_are_observed(self) -> None:
        """A backend's own keys live only in the config's dict."""
        dims = [_dim("backend_knob", 4, [1, 2, 4, 8]), _dim("backend_sizes", 3)]
        tracker = SearchSpaceTracker(_report(dimensions=dims))
        for knob, sizes in ((1, [16]), (2, [16]), (4, [32])):
            config = Config(block_sizes=[32], backend_knob=knob, backend_sizes=sizes)
            self.assertFalse(hasattr(config, "backend_knob"))
            tracker.record_config(config)
        report = tracker.finish("LFBOTreeSearch", 1.0)
        by_name = {d.name: d for d in report.dimensions}
        self.assertEqual(by_name["backend_knob"].observed_count, 3)
        self.assertEqual(by_name["backend_sizes"].observed_count, 2)

    def test_none_counts_where_it_is_a_choice(self) -> None:
        """maxnreg's default, no limit, is one of its five choices."""
        choices = [None, 32, 64, 128, 256]
        dims = [_dim("maxnreg", 5, choices), _dim("backend_knob", 4, [1, 2, 4, 8])]
        tracker = SearchSpaceTracker(_report(dimensions=dims))
        for maxnreg in choices:
            tracker.record_config(Config(block_sizes=[32], maxnreg=maxnreg))
        report = tracker.finish("LFBOTreeSearch", 1.0)
        by_name = {d.name: d for d in report.dimensions}
        self.assertEqual(by_name["maxnreg"].observed_count, 5)
        # A key the configs do not have, without None among its choices:
        # not applicable.
        self.assertEqual(by_name["backend_knob"].observed_count, 0)

    def test_distinct_configs_counted_by_canonical_id(self) -> None:
        """Re-attempting an identical config counts once (canonical id set)."""
        tracker = SearchSpaceTracker(_report(dimensions=[_dim("num_warps", 6)]))
        for _ in range(3):
            tracker.record_config(
                _FakeConfig(block_sizes=[32], loop_orders=[0], num_warps=4)
            )
        report = tracker.finish("RandomSearch", 1.0)
        self.assertEqual(report.configs_tested, 1)
        self.assertEqual(report.explored_valid, 3)


class _ListHandler(logging.Handler):
    def __init__(self) -> None:
        super().__init__()
        self.lines: list[str] = []

    def emit(self, record: logging.LogRecord) -> None:
        self.lines.append(record.getMessage())


def _capture(
    report: SearchSpaceReport, name: str = "test_search_space_logger"
) -> list[str]:
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.propagate = False
    handler = _ListHandler()
    logger.handlers = [handler]
    report.log_summary(logger)
    return handler.lines


class TestExploredValidityTracking(unittest.TestCase):
    """Explored-config validity breakdown (valid vs. rejected candidates)."""

    def _finished(
        self, *, valid_configs: list[_FakeConfig], invalid: int
    ) -> SearchSpaceReport:
        tracker = SearchSpaceTracker(
            _report(dimensions=[_dim("num_warps", 6)], total=100)
        )
        for cfg in valid_configs:
            tracker.record_config(cfg)
        tracker.record_invalid(invalid)
        return tracker.finish("RandomSearch", 1.0)

    def _cfg(self, w: int) -> _FakeConfig:
        return _FakeConfig(block_sizes=[32], loop_orders=[0], num_warps=w)

    def test_valid_and_invalid_counts(self) -> None:
        report = self._finished(
            valid_configs=[self._cfg(w) for w in (1, 2, 4, 8)], invalid=2
        )
        self.assertEqual(report.explored_valid, 4)
        self.assertEqual(report.explored_invalid, 2)
        self.assertEqual(report.explored_total, 6)
        self.assertAlmostEqual(report.explored_valid_percent, 4 / 6 * 100)

    def test_record_invalid_ignores_nonpositive(self) -> None:
        tracker = SearchSpaceTracker(_report(dimensions=[]))
        tracker.record_invalid(0)
        tracker.record_invalid(-5)
        self.assertEqual(tracker.invalid_config_count, 0)

    def test_zero_attempts_percent(self) -> None:
        report = self._finished(valid_configs=[], invalid=0)
        self.assertEqual(report.explored_total, 0)
        self.assertEqual(report.explored_valid_percent, 0.0)

    def test_log_summary_breakdown(self) -> None:
        report = self._finished(
            valid_configs=[self._cfg(w) for w in (1, 2, 4, 8, 16, 32, 1, 2)], invalid=2
        )
        # explored_valid is a raw attempt count (8), on the same scale as
        # explored_invalid; configs_tested is the distinct count (6).
        self.assertEqual(report.explored_valid, 8)
        self.assertEqual(report.configs_tested, 6)
        joined = "\n".join(_capture(report, "validity"))
        self.assertIn("Configs attempted: 10", joined)
        self.assertIn("8 valid", joined)
        self.assertIn("2 invalid", joined)

        empty = self._finished(valid_configs=[], invalid=0)
        joined = "\n".join(_capture(empty, "validity_empty"))
        self.assertNotIn("Configs attempted", joined)


class TestDisabledFeatureGrouping(unittest.TestCase):
    def test_generic_backend_features_collapsed(self) -> None:
        disabled = [
            f"cute_flash_x{i}: Not supported by triton backend" for i in range(78)
        ]
        disabled += [
            "epilogue_subtile: Not a matmul-like kernel",
            "pallas_loop_type: Triton backend (no Pallas loops)",
        ]
        lines = _capture(_report(dimensions=[], disabled_features=disabled))
        joined = "\n".join(lines)

        self.assertIn("Disabled features (80):", joined)
        self.assertIn("- epilogue_subtile: Not a matmul-like kernel", joined)
        self.assertIn("- pallas_loop_type: Triton backend (no Pallas loops)", joined)
        summary_lines = [
            ln for ln in lines if "feature(s) not supported by triton backend" in ln
        ]
        self.assertEqual(len(summary_lines), 1)
        self.assertIn("78 feature(s) not supported by triton backend", summary_lines[0])
        self.assertFalse(
            any("- cute_flash_x" in ln and "feature(s)" not in ln for ln in lines)
        )

    def test_no_generic_line_when_none_collapsible(self) -> None:
        disabled = ["epilogue_subtile: Not a matmul-like kernel"]
        lines = _capture(_report(dimensions=[], disabled_features=disabled))
        self.assertFalse(any("feature(s) not supported by" in ln for ln in lines))


class _FakeSpec:
    """Duck-typed ConfigSpec exposing only what a branch under test reads."""

    def __init__(self, **attrs: object) -> None:
        self.__dict__.update(attrs)


class TestDimensionFromInfo(unittest.TestCase):
    def test_pid_type_reports_disabled_values(self) -> None:
        spec = _FakeSpec(
            allowed_pid_types=("flat", "xyz"), tensor_numel_constraints=None
        )
        info = SearchDimensionInfo(
            name="pid_type",
            cardinality=2,
            values=["flat", "xyz"],
            is_sequence=False,
            num_items=0,
        )
        dim = _dimension_from_info(info, spec)
        assert dim is not None
        self.assertEqual(dim.cardinality, 2)
        self.assertEqual(dim.possible_values, ["flat", "xyz"])
        self.assertIn("2 pid_type(s) disabled", dim.constrained_by or "")
        self.assertIn("persistent_blocked", dim.constrained_by or "")
        self.assertIn("persistent_interleaved", dim.constrained_by or "")

    def test_pid_type_no_constraint_when_all_allowed(self) -> None:
        spec = _FakeSpec(
            allowed_pid_types=(
                "flat",
                "xyz",
                "persistent_blocked",
                "persistent_interleaved",
            ),
            tensor_numel_constraints=None,
        )
        info = SearchDimensionInfo(
            name="pid_type",
            cardinality=4,
            values=["flat", "xyz", "persistent_blocked", "persistent_interleaved"],
            is_sequence=False,
            num_items=0,
        )
        dim = _dimension_from_info(info, spec)
        assert dim is not None
        self.assertEqual(dim.cardinality, 4)
        self.assertIsNone(dim.constrained_by)


class TestDisallowPidTypeReasons(unittest.TestCase):
    def _spec(self) -> object:
        from helion._compiler.triton.backend import TritonBackend
        from helion.autotuner.config_spec import ConfigSpec

        return ConfigSpec(backend=TritonBackend())

    def test_reason_recorded_on_disallow(self) -> None:
        spec = self._spec()
        spec.disallow_pid_type("xyz", reason="grid too large for y/z")
        self.assertEqual(
            spec.disallowed_pid_type_reasons["xyz"], "grid too large for y/z"
        )
        self.assertNotIn("xyz", spec.allowed_pid_types)

    def test_first_reason_wins(self) -> None:
        spec = self._spec()
        spec.disallow_pid_type("xyz", reason="first")
        spec.disallow_pid_type("xyz", reason="second")
        self.assertEqual(spec.disallowed_pid_type_reasons["xyz"], "first")

    def test_conflicting_restrictions_keep_a_default_for_the_repro(self) -> None:
        spec = self._spec()
        for pid_type in spec.allowed_pid_types:
            if pid_type != "flat":
                spec.disallow_pid_type(pid_type, reason="flat launch only")
        with self.assertRaisesRegex(
            exc.BackendUnsupported, "flat .*persistent kernel.*flat launch only"
        ):
            spec.disallow_pid_type(
                "flat", reason="grid barrier requires a persistent kernel"
            )
        self.assertNotIn("flat", spec.disallowed_pid_type_causes)
        self.assertNotIn("flat", spec.disallowed_pid_type_reasons)
        self.assertEqual(spec.allowed_pid_types, ("flat",))
        self.assertEqual(spec.default_config().pid_type, "flat")

    def test_no_reason_leaves_map_empty(self) -> None:
        spec = self._spec()
        spec.disallow_pid_type("xyz")
        self.assertNotIn("xyz", spec.disallowed_pid_type_reasons)

    def test_the_last_pid_type_is_kept_and_the_refusal_names_the_reasons(
        self,
    ) -> None:
        # The refusal to take a kernel's last pid_type away names that one
        # with its reason and each of the others with the reason recorded
        # for it, and records nothing for the one it keeps.
        spec = self._spec()
        (*others, last) = spec.allowed_pid_types
        for index, pid_type in enumerate(others):
            spec.disallow_pid_type(pid_type, reason=f"reason {index}")
        with self.assertRaisesRegex(
            exc.BackendUnsupported, "any pid_type for this kernel"
        ) as caught:
            spec.disallow_pid_type(last, reason="the last reason")
        message = str(caught.exception)
        self.assertIn(f"{last} (the last reason)", message)
        for index, pid_type in enumerate(others):
            self.assertIn(f"{pid_type} (reason {index})", message)
        self.assertEqual(spec.allowed_pid_types, (last,))
        self.assertNotIn(last, spec.disallowed_pid_type_reasons)
        self.assertNotIn(last, spec.disallowed_pid_type_causes)
        self.assertEqual(spec.default_config().pid_type, last)
        # One that was taken away before is disallowed again and leaves the
        # allowed pid types as they are (the cause is recorded beside the
        # first).
        spec.disallow_pid_type(others[0], reason="again")
        self.assertEqual(spec.allowed_pid_types, (last,))

    def test_analyze_search_space_surfaces_reason(self) -> None:
        spec = self._spec()
        spec.disallow_pid_type("xyz", reason="grid too large for y/z")
        report = analyze_search_space(spec, kernel_name="k")
        pid_constraints = [
            c for c in report.shape_constraints if c.startswith("pid_type restricted")
        ]
        self.assertEqual(len(pid_constraints), 1)
        self.assertIn("xyz (grid too large for y/z)", pid_constraints[0])

    def test_analyze_search_space_disabled_without_reason(self) -> None:
        spec = self._spec()
        spec.disallow_pid_type("xyz")
        report = analyze_search_space(spec, kernel_name="k")
        pid_constraints = [
            c for c in report.shape_constraints if c.startswith("pid_type restricted")
        ]
        self.assertEqual(len(pid_constraints), 1)
        self.assertIn("disabled: xyz", pid_constraints[0])
        self.assertNotIn("xyz (", pid_constraints[0])

    def test_stale_reason_ignored_when_pid_type_reallowed(self) -> None:
        spec = self._spec()
        spec.disallow_pid_type("xyz", reason="temporarily out")
        spec.allowed_pid_types = (*spec.allowed_pid_types, "xyz")
        self.assertIn("xyz", spec.disallowed_pid_type_reasons)
        report = analyze_search_space(spec, kernel_name="k")
        pid_constraints = [
            c for c in report.shape_constraints if c.startswith("pid_type restricted")
        ]
        for c in pid_constraints:
            self.assertNotIn("xyz", c)


class TestTotalSearchSpaceSize(unittest.TestCase):
    """The reported total is the exact combinatorial product of per-dimension
    cardinalities (arbitrary precision, never truncated), or None ('unknown')
    when a dimension's cardinality can't be determined."""

    def _spec(self) -> object:
        from helion._compiler.triton.backend import TritonBackend
        from helion.autotuner.config_spec import ConfigSpec

        return ConfigSpec(backend=TritonBackend())

    def test_large_product_not_truncated(self) -> None:
        """A space far above 1e12 reports the exact big int, not None/'unknown'."""
        from helion.autotuner.config_spec import SearchDimensionInfo

        spec = self._spec()
        # 4^4 * 3^7 * ... style: force a >1e12 product via controlled dims.
        dims = [
            SearchDimensionInfo("indexing", 256, None, False, 0),
            SearchDimensionInfo("load_eviction_policies", 2187, None, False, 0),
            SearchDimensionInfo("a", 25, None, False, 0),
            SearchDimensionInfo("b", 25, None, False, 0),
            SearchDimensionInfo("c", 9, None, False, 0),
            SearchDimensionInfo("d", 9, None, False, 0),
            SearchDimensionInfo("e", 8, None, False, 0),
            SearchDimensionInfo("f", 8, None, False, 0),
            SearchDimensionInfo("g", 6, None, False, 0),
        ]
        spec.iter_search_dimensions = lambda value_limit=100: iter(dims)  # type: ignore[method-assign]
        report = analyze_search_space(spec, kernel_name="k")
        expected = 256 * 2187 * 25 * 25 * 9 * 9 * 8 * 8 * 6
        self.assertEqual(report.total_search_space_size, expected)
        self.assertGreater(expected, 10**12)
        # Rendered as the exact integer, never "unknown"/"infinite".
        self.assertEqual(report.to_dict()["total_search_space_size"], str(expected))

    def test_unknown_cardinality_makes_total_unknown(self) -> None:
        """A dimension whose cardinality is unknown (0 sentinel) -> None/'unknown'."""
        from helion.autotuner.config_spec import SearchDimensionInfo

        spec = self._spec()
        dims = [
            SearchDimensionInfo("known", 8, None, False, 0),
            SearchDimensionInfo("custom", 0, None, False, 0),  # unreportable
        ]
        spec.iter_search_dimensions = lambda value_limit=100: iter(dims)  # type: ignore[method-assign]
        report = analyze_search_space(spec, kernel_name="k")
        self.assertIsNone(report.total_search_space_size)
        self.assertEqual(report.to_dict()["total_search_space_size"], "unknown")


class TestReductionLoopCardinality(unittest.TestCase):
    def test_reduction_loop_reports_cardinality(self) -> None:
        """A reduction loop must not make the whole report unavailable."""
        from helion._compiler.triton.backend import TritonBackend
        from helion.autotuner.config_spec import ConfigSpec
        from helion.autotuner.config_spec import ReductionLoopSpec

        spec = ConfigSpec(backend=TritonBackend())
        spec.reduction_loops.append(ReductionLoopSpec(block_id=0, size_hint=4096))
        # Regression: both of these raised NotImplementedError.
        self.assertEqual(spec.reduction_loops.cardinality(spec), 10)
        report = analyze_search_space(spec, kernel_name="k")
        self.assertIsNotNone(report.total_search_space_size)
        dim = next(d for d in report.dimensions if d.name == "reduction_loops")
        self.assertEqual(dim.cardinality, 10)


class TestRestrictionReasons(unittest.TestCase):
    def _spec(self) -> object:
        from helion._compiler.triton.backend import TritonBackend
        from helion.autotuner.config_spec import ConfigSpec

        return ConfigSpec(backend=TritonBackend())

    def test_analyze_search_space_surfaces_restriction(self) -> None:
        spec = self._spec()
        spec.restriction_reasons.append(("tcgen05 cluster_m restricted to [1]", "why"))
        report = analyze_search_space(spec, kernel_name="k")
        self.assertIn(
            "tcgen05 cluster_m restricted to [1] (why)", report.shape_constraints
        )

    def test_record_restriction_dedupes_repeat(self) -> None:
        from helion.autotuner import config_spec as cs

        store: list[tuple[str, str]] = []
        cs._record_restriction(store, "tcgen05 narrowed", "matmul cute backend", False)
        cs._record_restriction(store, "tcgen05 narrowed", "matmul cute backend", False)
        self.assertEqual(store, [("tcgen05 narrowed", "matmul cute backend")])

    def test_disallow_pid_type_logs_live_when_verbose(self) -> None:
        from helion._compiler.triton.backend import TritonBackend
        from helion.autotuner import config_spec as cs
        from helion.autotuner.config_spec import ConfigSpec

        spec = ConfigSpec(backend=TritonBackend(), log_restrictions_verbose=True)
        with self.assertLogs(cs.log, level="INFO") as captured:
            spec.disallow_pid_type("xyz", reason="grid too large")
        self.assertTrue(any("xyz" in line for line in captured.output))

    def test_no_live_log_when_flag_off(self) -> None:
        from helion._compiler.triton.backend import TritonBackend
        from helion.autotuner import config_spec as cs
        from helion.autotuner.config_spec import ConfigSpec

        spec = ConfigSpec(backend=TritonBackend(), log_restrictions_verbose=False)
        with self.assertNoLogs(cs.log, level="INFO"):
            spec.disallow_pid_type("xyz", reason="grid too large")
        self.assertEqual(spec.disallowed_pid_type_reasons["xyz"], "grid too large")


class TestSaveReport(unittest.TestCase):
    """report.save() must never crash on awkward paths and must produce
    per-kernel/per-hash filenames that don't clobber each other."""

    def _report_obj(self, kernel_name: str = "kernel_under_test") -> SearchSpaceReport:
        dim = _dim("num_warps", 6, [1, 2, 4, 8, 16, 32])
        return _report(dimensions=[dim], kernel_name=kernel_name)

    def test_save_embeds_kernel_and_hash(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            target = os.path.join(d, "out.json")
            saved = self._report_obj().save(target, "deadbeef")
            self.assertEqual(
                saved, os.path.join(d, "out.kernel_under_test.deadbeef.json")
            )
            self.assertTrue(os.path.isfile(saved))
            json.loads(Path(saved).read_text())

    def test_hash_determines_path(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            target = os.path.join(d, "out.json")
            a = self._report_obj("kernel_a").save(target, "aaaa")
            b = self._report_obj("kernel_b").save(target, "bbbb")
            self.assertNotEqual(a, b)
            self.assertTrue(os.path.isfile(a))
            self.assertTrue(os.path.isfile(b))
            a2 = self._report_obj("kernel_a").save(target, "aaaa")
            self.assertEqual(a, a2)

    def test_save_without_hash(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            target = os.path.join(d, "out.json")
            first = self._report_obj().save(target, None)
            self.assertEqual(first, os.path.join(d, "out.kernel_under_test.json"))
            self.assertTrue(os.path.isfile(first))
            second = self._report_obj().save(target, None)
            self.assertNotEqual(first, second)
            self.assertTrue(os.path.isfile(second))

    def test_save_to_existing_directory(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            saved = self._report_obj().save(d, "deadbeef")
            self.assertEqual(
                saved,
                os.path.join(
                    d, "autotune_search_space.kernel_under_test.deadbeef.json"
                ),
            )
            self.assertTrue(os.path.isfile(saved))

    def test_save_to_trailing_separator_directory(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            target = os.path.join(d, "nested") + os.sep
            saved = self._report_obj().save(target, "deadbeef")
            self.assertEqual(
                saved,
                os.path.join(
                    d, "nested", "autotune_search_space.kernel_under_test.deadbeef.json"
                ),
            )
            self.assertTrue(os.path.isfile(saved))

    def test_save_never_raises_on_bad_path(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            blocker = os.path.join(d, "blocker")
            Path(blocker).write_text("x")
            target = os.path.join(blocker, "out.json")
            saved = self._report_obj().save(target, "deadbeef")
            self.assertEqual(saved, "")


class TestConfigOverridesAndACF(unittest.TestCase):
    """analyze_search_space must reflect the space actually searched: pinned
    fields collapse to cardinality 1, and advanced_controls_file (which lives
    outside _flat_fields) is added as its own enum dimension."""

    def _spec(self) -> object:
        from helion._compiler.triton.backend import TritonBackend
        from helion.autotuner.config_spec import ConfigSpec

        return ConfigSpec(backend=TritonBackend())

    def _with_dims(self, spec: object, dims: list[object]) -> None:
        spec.iter_search_dimensions = lambda value_limit=100: iter(dims)  # type: ignore[method-assign]

    def test_override_clamps_dimension_to_one(self) -> None:
        spec = self._spec()
        self._with_dims(
            spec,
            [
                SearchDimensionInfo("pid_type", 3, ["flat", "xyz", "x"], False, 0),
                SearchDimensionInfo("num_warps", 4, None, False, 0),
            ],
        )
        report = analyze_search_space(
            spec, kernel_name="k", config_overrides={"pid_type": "flat"}
        )
        by_name = {d.name: d for d in report.dimensions}
        self.assertEqual(by_name["pid_type"].cardinality, 1)
        self.assertEqual(by_name["pid_type"].possible_values, ["flat"])
        self.assertIn(
            "autotune_config_overrides", by_name["pid_type"].constrained_by or ""
        )
        # Total reflects the clamp: 1 * 4 rather than 3 * 4.
        self.assertEqual(report.total_search_space_size, 4)

    def test_acf_added_as_dimension_with_default(self) -> None:
        spec = self._spec()
        self._with_dims(spec, [SearchDimensionInfo("num_warps", 4, None, False, 0)])
        report = analyze_search_space(
            spec, kernel_name="k", advanced_controls_files=["a.acf", "b.acf"]
        )
        acf = next(d for d in report.dimensions if d.name == "advanced_controls_file")
        # Two files plus the implicit default "".
        self.assertEqual(acf.cardinality, 3)
        self.assertEqual(acf.possible_values, ["a.acf", "b.acf", ""])
        self.assertEqual(report.total_search_space_size, 4 * 3)

    def test_acf_absent_when_not_configured(self) -> None:
        spec = self._spec()
        self._with_dims(spec, [SearchDimensionInfo("num_warps", 4, None, False, 0)])
        report = analyze_search_space(spec, kernel_name="k")
        self.assertNotIn("advanced_controls_file", [d.name for d in report.dimensions])

    def test_acf_dedupes_explicit_default(self) -> None:
        spec = self._spec()
        self._with_dims(spec, [SearchDimensionInfo("num_warps", 4, None, False, 0)])
        report = analyze_search_space(
            spec, kernel_name="k", advanced_controls_files=["a.acf", ""]
        )
        acf = next(d for d in report.dimensions if d.name == "advanced_controls_file")
        self.assertEqual(acf.cardinality, 2)
        self.assertEqual(acf.possible_values, ["a.acf", ""])

    def test_acf_can_be_overridden(self) -> None:
        spec = self._spec()
        self._with_dims(spec, [SearchDimensionInfo("num_warps", 4, None, False, 0)])
        report = analyze_search_space(
            spec,
            kernel_name="k",
            advanced_controls_files=["a.acf", "b.acf"],
            config_overrides={"advanced_controls_file": "a.acf"},
        )
        acf = next(d for d in report.dimensions if d.name == "advanced_controls_file")
        self.assertEqual(acf.cardinality, 1)
        self.assertEqual(acf.possible_values, ["a.acf"])


def _no_config() -> Config:
    raise exc.NoConfigFound


def _fake_search(settings: Settings, autotune: Callable[[], Config]) -> BaseSearch:
    """object.__new__(BaseSearch) with only the attributes the logging path reads."""
    search = object.__new__(BaseSearch)
    search.settings = settings
    search.log = AutotuningLogger(settings)
    search.args = ()
    search.kernel = Mock()
    search.kernel.format_kernel_decorator.return_value = "@helion.kernel(...)"
    search.kernel.get_cached_path.return_value = None
    search.kernel.is_cacheable.return_value = False
    search.benchmark_provider = Mock()
    search.benchmark_provider.compile_deadline_cascade.return_value = None
    search.benchmark_provider.prelude_failure_cascade.return_value = None
    search._prepare = Mock()
    search._search_space_tracker = SearchSpaceTracker(
        _report(dimensions=[_dim("num_warps", 6, [1, 2, 4, 8, 16, 32])])
    )
    search._autotune_metrics = AutotuneMetrics()
    search._finalize_autotune_metrics = Mock()
    search._autotune = autotune
    return search


class TestReportOnSearchFailure(unittest.TestCase):
    """The end-of-run report must also be emitted when the search raises."""

    def test_failed_search_still_logs_report(self) -> None:
        search = _fake_search(Settings(autotune_log_search_space=True), _no_config)
        with (
            self.assertLogs(search.log._logger, level="INFO") as captured,
            self.assertRaises(exc.NoConfigFound),
        ):
            search.autotune()
        joined = "\n".join(captured.output)
        self.assertIn("Autotune Search Space Analysis", joined)
        self.assertIn("Outcome: failed (NoConfigFound)", joined)

    def test_a_search_that_starts_again_elsewhere_logs_no_failure(self) -> None:
        def leave() -> Config:
            raise _ArgumentsLeftBinding(None)

        search = _fake_search(Settings(autotune_log_search_space=True), leave)
        with (
            self.assertLogs(search.log._logger, level="INFO") as captured,
            self.assertRaises(_ArgumentsLeftBinding),
        ):
            search.autotune()
        self.assertIn("Outcome: left", "\n".join(captured.output))

    def test_handoff_stop_logs_report_with_handoff_outcome(self) -> None:
        def handoff_stop() -> Config:
            raise _HandoffStop

        search = _fake_search(Settings(autotune_log_search_space=True), handoff_stop)
        with (
            self.assertLogs(search.log._logger, level="INFO") as captured,
            self.assertRaises(_HandoffStop),
        ):
            search.autotune()
        joined = "\n".join(captured.output)
        self.assertIn("Autotune Search Space Analysis", joined)
        self.assertIn("Outcome: handoff", joined)

    def test_successful_search_logs_report_once(self) -> None:
        config = Config(block_sizes=[32], num_warps=4)
        search = _fake_search(Settings(autotune_log_search_space=True), lambda: config)
        search._search_space_tracker.record_config(
            _FakeConfig(block_sizes=[32], loop_orders=[0], num_warps=4)
        )
        with self.assertLogs(search.log._logger, level="INFO") as captured:
            self.assertIs(search.autotune(), config)
        joined = "\n".join(captured.output)
        self.assertEqual(joined.count("Autotune Search Space Analysis"), 1)
        self.assertIn("Autotuning complete", joined)
        self.assertNotIn("Outcome:", joined)

    def test_successful_search_names_the_jobs_that_raised_in_the_worker(self) -> None:
        config = Config(block_sizes=[32], num_warps=4)
        search = _fake_search(Settings(), lambda: config)
        with self.assertLogs(search.log._logger, level="INFO") as captured:
            search.autotune()
        self.assertNotIn("raised an exception", "\n".join(captured.output))

        search = _fake_search(Settings(), lambda: config)
        search._autotune_metrics.num_worker_job_exceptions = 3
        with self.assertLogs(search.log._logger, level="WARNING") as captured:
            search.autotune()
        self.assertIn(
            "3 benchmark jobs raised an exception past their candidate's "
            "compile and first call. The warnings above quote each different "
            "error of a re-timing and, up to a limit, of a candidate; the "
            "debug log has every job's.",
            "\n".join(captured.output),
        )

        search = _fake_search(Settings(), lambda: config)
        search._autotune_metrics.num_worker_job_exceptions = 12
        search._autotune_metrics.num_isolated_rebenchmark_exceptions = 11
        with self.assertLogs(search.log._logger, level="WARNING") as captured:
            search.autotune()
        self.assertIn(
            "12 benchmark jobs raised an exception past their candidate's "
            "compile and first call, 11 of them re-timings, which gave no "
            "reading. The warnings above quote",
            "\n".join(captured.output),
        )

        # ``autotune_ignore_errors`` silences the jobs' warnings, not the
        # count, which is logged either way like the other failure counts;
        # the line then points at no warnings.
        search = _fake_search(Settings(autotune_ignore_errors=True), lambda: config)
        search._autotune_metrics.num_worker_job_exceptions = 12
        search._autotune_metrics.num_isolated_rebenchmark_exceptions = 11
        with self.assertLogs(search.log._logger, level="WARNING") as captured:
            search.autotune()
        joined = "\n".join(captured.output)
        self.assertIn(
            "12 benchmark jobs raised an exception past their candidate's "
            "compile and first call, 11 of them re-timings, which gave no "
            "reading. autotune_ignore_errors silenced their warnings; the "
            "debug log has every job's error.",
            joined,
        )
        self.assertNotIn("The warnings above", joined)

    def test_failed_search_saves_report_with_outcome(self) -> None:
        with tempfile.TemporaryDirectory() as d:
            search = _fake_search(
                Settings(
                    autotune_log_search_space=True,
                    autotune_log_search_space_path=os.path.join(d, "out.json"),
                ),
                _no_config,
            )
            with self.assertRaises(exc.NoConfigFound):
                search.autotune()
            data = json.loads(
                Path(os.path.join(d, "out.kernel_under_test.json")).read_text()
            )
        self.assertEqual(data["outcome"], "failed")
        self.assertEqual(data["error_type"], "NoConfigFound")


@onlyBackends(["triton", "cute"])
@skipIfRefEager("the bind compiles the kernel; ref mode does not")
def test_a_failed_ranking_of_the_seeds_leaves_none_behind() -> None:
    # A ranking of the compiler seeds that fails, or is interrupted,
    # raises what it raised. Where the ranking waits for the first read
    # of the seeds (``Backend.defers_compiler_seeds``), it is forgotten
    # with the fields it had set when it ended: the next read hands out
    # no seeds, and does not rank again.
    x = torch.empty(64)
    for failure in (IndexError("another failure"), KeyboardInterrupt("interrupted")):
        ranked = []

        def half_ranked(
            env: object,
            device_ir: object,
            failure: BaseException = failure,
            ranked: list[object] = ranked,
        ) -> list[object]:
            ranked.append(device_ir)
            seeds = env.config_spec.seeds  # type: ignore[attr-defined]
            seeds.autotuner_heuristics = ["set before the failure"]
            seeds.compiler_seed_timeout_retry_repetitions = 3
            raise failure

        kernel = helion.kernel(
            _add_one, autotune_effort="none", disable_autotuner_heuristics=False
        )
        bound = None
        with patch("helion.runtime.kernel.compiler_seed_configs", half_ranked):
            with pytest.raises(type(failure), match=str(failure)):
                bound = kernel.bind((x,))
                bound.config_spec.seeds  # noqa: B018 (the first read ranks)
            assert len(ranked) == 1
            if bound is not None:
                assert bound.config_spec.seeds == CompilerSeeds()
                assert len(ranked) == 1
        waits = kernel.bind((x,)).env.backend.defers_compiler_seeds
        assert (bound is not None) == waits, failure


if __name__ == "__main__":
    unittest.main()
