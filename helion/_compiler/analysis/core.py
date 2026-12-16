"""The core analyses of a lowered ``DeviceIR``, whose facts the seed heuristics read.

``lower_to_device_ir`` asks for each once the graphs are final (from
``DeviceIRStage.AFTER_MULTI_ROOT_PID_RESTRICTION``, after reduction rolling)
and publishes the fact in its ``ConfigSpec`` field (``memory_op_facts``,
``reduction_kernel_fact``, ...), where the heuristics and the search surface
read it; the manager holds the same object. Each analysis asks the manager
for the facts it builds on, so asking for any of them first computes what it
needs. All are ``stable`` snapshots: each describes the IR as it was
computed, and ``lower_to_device_ir`` has always used them, unchanged, through
the backend rewrites of the stages after them (``AFTER_ANALYSIS``,
``AFTER_KERNEL_MATMUL_FACT``, ``AFTER_POINTWISE_FACTS``). Their published
ConfigSpec copies are not updated if a fact is invalidated later, so nothing
invalidates them once lowering has published them.

- ``StructureAnalysis``: per-graph structure and liveness that the others
  derive from (a ``DeviceIRAnalysis``), with the root-grid topology.
- ``MemoryOpAnalysis``: one ``MemoryOpFact`` per load and store, in the order
  code generation lowers them.
- ``TileAccessAnalysis``: the tile accesses of each root, for the tile
  dependency graph.
- ``AccumulatorAnalysis``: the loop-carried accumulators.
- ``ReductionAnalysis``: the ``ReductionKernelFact``: reduction descriptors
  and the live-tile timeline.
- ``MatmulAnalysis``: the ``KernelMatmulFact`` of every contraction, or None.
- ``MatmulEpilogueAnalysis``: a matmul with a reduction over its output as
  epilogue.
- ``PointwiseAnalysis``: a pure elementwise kernel's sizes, or None.

Besides each other, they read the ``ConfigSpec`` state tracing leaves (the
block sizes, ``matmul_facts``) and the environment's size hints.
"""

from __future__ import annotations

from typing import TYPE_CHECKING
from typing import ClassVar

from ..backend import DeviceIRStage
from ..device_ir_analysis import DeviceIRAnalysis
from .manager import Analysis

if TYPE_CHECKING:
    from ...autotuner.config_spec import AccumulatorFact
    from ...autotuner.config_spec import KernelMatmulFact
    from ...autotuner.config_spec import MatmulWithReductionEpilogueFact
    from ...autotuner.config_spec import MemoryOpFact
    from ...autotuner.config_spec import PointwiseElementwiseFact
    from ...autotuner.config_spec import ReductionKernelFact
    from ..tile_dependency import TileAccess
    from .manager import AnalysisManager


class _CoreAnalysis:
    """What every core analysis declares: it reads the final graphs, and its
    fact stays cached through the later stages."""

    min_stage: ClassVar[DeviceIRStage | None] = (
        DeviceIRStage.AFTER_MULTI_ROOT_PID_RESTRICTION
    )
    stable: ClassVar[bool] = True


class StructureAnalysis(_CoreAnalysis, Analysis[DeviceIRAnalysis]):
    """Structural and liveness observations of every graph, built once."""

    @classmethod
    def compute(cls, analyses: AnalysisManager) -> DeviceIRAnalysis:
        return DeviceIRAnalysis.build(analyses.device_ir, analyses.env)


class MemoryOpAnalysis(_CoreAnalysis, Analysis["list[MemoryOpFact]"]):
    """One fact per load and store, so a heuristic can map each
    ``Config.indexing`` and eviction slot to its graph op."""

    @classmethod
    def compute(cls, analyses: AnalysisManager) -> list[MemoryOpFact]:
        device_ir = analyses.device_ir
        assert device_ir.host_function is not None
        return analyses.get(StructureAnalysis).memory_op_facts(
            device_ir, analyses.env, device_ir.host_function
        )


class TileAccessAnalysis(_CoreAnalysis, Analysis["tuple[TileAccess, ...]"]):
    """The tile accesses of each root, which the tile dependency graph orders."""

    @classmethod
    def compute(cls, analyses: AnalysisManager) -> tuple[TileAccess, ...]:
        device_ir = analyses.device_ir
        assert device_ir.host_function is not None
        return analyses.get(StructureAnalysis).tile_accesses(
            device_ir, analyses.env, device_ir.host_function
        )


class AccumulatorAnalysis(_CoreAnalysis, Analysis["list[AccumulatorFact]"]):
    """The loop-carried accumulators, which any heuristic may read."""

    @classmethod
    def compute(cls, analyses: AnalysisManager) -> list[AccumulatorFact]:
        return analyses.get(StructureAnalysis).accumulator_facts(analyses.env)


class ReductionAnalysis(_CoreAnalysis, Analysis["ReductionKernelFact"]):
    """The reduction descriptors, the loop and grid axes, the coalescing-
    sensitive axes and the complete live-tile timeline (empty descriptors
    for a kernel without reductions)."""

    @classmethod
    def compute(cls, analyses: AnalysisManager) -> ReductionKernelFact:
        return analyses.device_ir.reduction_kernel_fact(
            analyses.get(MemoryOpAnalysis), analyses.get(StructureAnalysis)
        )


class MatmulAnalysis(_CoreAnalysis, Analysis["KernelMatmulFact | None"]):
    """Every contraction of a kernel with a matmul, which both matmul front
    ends read: axis roles, the knobs the dots compete for, per-dot work and
    peak liveness. None without a matmul (``ConfigSpec.matmul_facts``)."""

    @classmethod
    def compute(cls, analyses: AnalysisManager) -> KernelMatmulFact | None:
        env = analyses.env
        return analyses.get(StructureAnalysis).kernel_matmul_fact(env, env.config_spec)


class MatmulEpilogueAnalysis(
    _CoreAnalysis, Analysis["list[MatmulWithReductionEpilogueFact]"]
):
    """A matmul whose epilogue reduces over its output (matmul_rms_norm):
    one matmul fact and one sized full-extent reduction in its graph."""

    @classmethod
    def compute(
        cls, analyses: AnalysisManager
    ) -> list[MatmulWithReductionEpilogueFact]:
        return analyses.device_ir.matmul_reduction_epilogue_facts(
            analyses.get(ReductionAnalysis)
        )


class PointwiseAnalysis(_CoreAnalysis, Analysis["PointwiseElementwiseFact | None"]):
    """The sizes of a pure elementwise kernel, so a seed can size a tile that
    saturates bandwidth. None for a kernel with a reduction, a matmul or an
    accumulator."""

    @classmethod
    def compute(cls, analyses: AnalysisManager) -> PointwiseElementwiseFact | None:
        return analyses.get(StructureAnalysis).pointwise_fact(
            analyses.env.config_spec,
            analyses.get(MemoryOpAnalysis),
            analyses.get(ReductionAnalysis),
            analyses.get(AccumulatorAnalysis),
        )
