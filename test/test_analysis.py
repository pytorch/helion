from __future__ import annotations

import copy
import unittest

import pytest
import torch

import helion
from helion._compiler.analysis import Analysis
from helion._compiler.analysis import AnalysisCycleError
from helion._compiler.analysis import AnalysisManager
from helion._compiler.analysis import AnalysisStageError
from helion._compiler.analysis import core
from helion._compiler.backend import DeviceIRStage
from helion._compiler.device_ir import DeviceIR
from helion._testing import onlyBackends
from helion._testing.cute_codegen import cpu_bind
import helion.language as hl

pytestmark = pytest.mark.cpu_only


class _Counted(Analysis[int]):
    calls = 0

    @classmethod
    def compute(cls, analyses: AnalysisManager) -> int:
        cls.calls += 1
        return len(analyses.device_ir.graphs) + 40


class _Derived(Analysis[int]):
    @classmethod
    def compute(cls, analyses: AnalysisManager) -> int:
        return analyses.get(_Counted) + 2


class _Late(Analysis[int]):
    min_stage = DeviceIRStage.AFTER_ANALYSIS
    stable = True

    @classmethod
    def compute(cls, analyses: AnalysisManager) -> int:
        return 7


class _SelfCycle(Analysis[int]):
    @classmethod
    def compute(cls, analyses: AnalysisManager) -> int:
        return analyses.get(_OtherCycle)


class _OtherCycle(Analysis[int]):
    @classmethod
    def compute(cls, analyses: AnalysisManager) -> int:
        return analyses.get(_SelfCycle)


class TestAnalysisManager(unittest.TestCase):
    def setUp(self) -> None:
        _Counted.calls = 0

    def test_computes_once_and_resolves_dependencies(self) -> None:
        manager = DeviceIR().analyses
        self.assertEqual(manager.get(_Derived), 42)
        self.assertEqual(manager.get(_Counted), 40)
        self.assertEqual(_Counted.calls, 1)
        self.assertTrue(manager.is_cached(_Derived))

    def test_invalidate_drops_dependents(self) -> None:
        manager = DeviceIR().analyses
        manager.get(_Derived)
        manager.invalidate(_Counted)
        # _Derived was computed from _Counted: its fact goes too.
        self.assertFalse(manager.is_cached(_Counted))
        self.assertFalse(manager.is_cached(_Derived))
        self.assertEqual(manager.get(_Derived), 42)
        self.assertEqual(_Counted.calls, 2)
        manager.invalidate(_Derived)
        self.assertTrue(manager.is_cached(_Counted))
        manager.invalidate()
        self.assertFalse(manager.is_cached(_Counted))

    def test_stages_gate_and_drop_facts(self) -> None:
        manager = DeviceIR().analyses
        with self.assertRaisesRegex(AnalysisStageError, "_Late reads the IR from"):
            manager.get(_Late)
        manager.advance(DeviceIRStage.AFTER_ANALYSIS)
        self.assertEqual(manager.get(_Late), 7)
        manager.get(_Counted)
        manager.advance(DeviceIRStage.AFTER_KERNEL_MATMUL_FACT)
        # _Late is stable; _Counted is not, and the stage drops it.
        self.assertTrue(manager.is_cached(_Late))
        self.assertFalse(manager.is_cached(_Counted))

    def test_copies_get_their_own_manager(self) -> None:
        ir = DeviceIR()
        ir.analyses.get(_Counted)
        ir.analyses.advance(DeviceIRStage.AFTER_ANALYSIS)
        clone = copy.copy(ir)
        self.assertIs(clone.analyses.device_ir, clone)
        self.assertIs(clone.analyses.stage, DeviceIRStage.AFTER_ANALYSIS)
        self.assertFalse(clone.analyses.is_cached(_Counted))
        self.assertIs(clone.graphs, ir.graphs)

    def test_cycle_names_the_chain(self) -> None:
        manager = DeviceIR().analyses
        with self.assertRaisesRegex(
            AnalysisCycleError, "_SelfCycle -> _OtherCycle -> _SelfCycle"
        ):
            manager.get(_SelfCycle)
        # A failed computation caches nothing and leaves no analysis running.
        self.assertFalse(manager.is_cached(_SelfCycle))
        self.assertEqual(manager.get(_Counted), 40)

    def test_each_device_ir_has_its_own_manager(self) -> None:
        first, second = DeviceIR(), DeviceIR()
        first.analyses.get(_Counted)
        self.assertFalse(second.analyses.is_cached(_Counted))


@helion.kernel(backend="cute", autotune_effort="none")
def _gelu(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size()):
        out[tile] = torch.nn.functional.gelu(x[tile])
    return out


@helion.kernel(backend="cute", autotune_effort="none")
def _row_sum(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(0)], dtype=x.dtype, device=x.device)
    for tile_m in hl.tile(x.size(0)):
        out[tile_m] = x[tile_m, :].sum(-1)
    return out


@onlyBackends(["cute"])
class TestCoreAnalyses(unittest.TestCase):
    """Lowering publishes the manager's core facts in their ConfigSpec fields."""

    def test_pointwise_kernel(self) -> None:
        bound = cpu_bind(_gelu, (torch.randn(64, 128, dtype=torch.bfloat16),))
        spec = bound.env.config_spec
        analyses = bound.host_function.device_ir.analyses
        self.assertIs(spec.memory_op_facts, analyses.get(core.MemoryOpAnalysis))
        self.assertEqual(len(spec.memory_op_facts), 2)
        self.assertEqual(spec.pointwise_facts, [analyses.get(core.PointwiseAnalysis)])
        self.assertIs(spec.reduction_kernel_fact, analyses.get(core.ReductionAnalysis))
        self.assertEqual(spec.reduction_kernel_fact.reductions, ())
        self.assertIsNone(analyses.get(core.MatmulAnalysis))

    def test_reduction_kernel(self) -> None:
        bound = cpu_bind(_row_sum, (torch.randn(64, 128),))
        spec = bound.env.config_spec
        analyses = bound.host_function.device_ir.analyses
        fact = analyses.get(core.ReductionAnalysis)
        self.assertIs(spec.reduction_kernel_fact, fact)
        self.assertEqual(len(fact.reductions), 1)
        self.assertEqual(spec.pointwise_facts, [])
        self.assertIsNone(analyses.get(core.PointwiseAnalysis))
        self.assertIs(spec.accumulator_facts, analyses.get(core.AccumulatorAnalysis))

    def test_recomputing_needs_no_config_spec_fields(self) -> None:
        bound = cpu_bind(_gelu, (torch.randn(64, 128, dtype=torch.bfloat16),))
        analyses = bound.host_function.device_ir.analyses
        expected = analyses.get(core.PointwiseAnalysis)
        # Recomputed from scratch, the pointwise fact asks the manager for the
        # facts it builds on rather than reading them from ConfigSpec.
        analyses.invalidate(core.StructureAnalysis)
        self.assertFalse(analyses.is_cached(core.PointwiseAnalysis))
        spec = bound.env.config_spec
        spec.memory_op_facts = []
        spec.reduction_kernel_fact = None
        spec.accumulator_facts = [object()]
        host_function = bound.host_function
        with bound.env, host_function, host_function.device_ir:
            self.assertEqual(analyses.get(core.PointwiseAnalysis), expected)


if __name__ == "__main__":
    unittest.main()
