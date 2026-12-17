"""The analyses of one ``DeviceIR`` and the manager that runs and caches them.

An analysis reads a lowered ``DeviceIR`` (and the compile environment: the
inputs' shapes and strides, the device, the ``ConfigSpec``) and returns a
result, a *fact*, without generating code and without a ``Config``. Readers
ask the ``DeviceIR``'s manager for it::

    fact = device_ir.analyses.get(SomeAnalysis)

The first ``get`` of an analysis computes it; later ones return the same
object, which nobody may change. Computing a fact may need the lowering
context (the ``CompileEnvironment``, ``HostFunction`` and ``DeviceIR``
active, as in ``lower_to_device_ir``); reading a cached one needs nothing. An analysis that builds on another asks for
it in its ``compute``; the manager records that edge, so dropping a fact
(``invalidate``) also drops every fact computed from it, and an analysis
that asks for itself, directly or through others, raises
``AnalysisCycleError``.

The manager only holds whole-kernel facts: an analysis is a class with no
parameters. A fact that depends on a config belongs to code generation, not
here.

Facts and lowering stages
-------------------------
``lower_to_device_ir`` rewrites the device IR in stages (``DeviceIRStage``):
``DeviceIR.enter_stage`` tells the manager it enters a stage (``advance``),
runs the backend's passes for it, and then has the manager drop what those
passes may have made untrue (``drop_unstable``). A fact describes the IR as
it was when the fact was computed, so:

- an analysis whose inputs only exist from some stage on names it as
  ``min_stage``: it may be computed from the entry into that stage on, its
  passes included, and asking for it earlier raises ``AnalysisStageError``
  (rather than caching a fact of half-lowered graphs);
- entering a stage, and leaving its passes, drops every cached fact whose
  analysis is not ``stable``, and every fact computed from one. A ``stable``
  analysis's fact is kept: either it stays true through the rewrites of the
  later stages, or its readers want it as it was computed, a snapshot (the
  analysis's docstring says which).

The stages bound only the backend's passes: lowering's own code between them
also rewrites the IR without telling the manager, so a fact that is not
stable is only safe to read in the stage that computed it.

The shallow copies of a ``DeviceIR`` (``copy.copy``) get a manager of their
own, at the same stage: a copy may hold other graphs or roots, of which the
original's facts are not true.
"""

from __future__ import annotations

from typing import TYPE_CHECKING
from typing import Any
from typing import ClassVar
from typing import Generic
from typing import TypeVar

if TYPE_CHECKING:
    from ..backend import DeviceIRStage
    from ..compile_environment import CompileEnvironment
    from ..device_ir import DeviceIR

T = TypeVar("T")


class Analysis(Generic[T]):
    """A config-independent analysis of one ``DeviceIR`` whose result is a fact.

    Subclasses implement ``compute``, which may ask ``analyses`` for the facts
    it builds on.
    """

    # The lowering stage from whose entry (its passes included) the analysis
    # may read the IR; None for any.
    min_stage: ClassVar[DeviceIRStage | None] = None
    # Whether the fact stays cached when lowering enters a later stage.
    stable: ClassVar[bool] = False

    @classmethod
    def compute(cls, analyses: AnalysisManager) -> T:
        raise NotImplementedError


class AnalysisCycleError(RuntimeError):
    """An analysis asked, directly or through others, for itself."""


class AnalysisStageError(RuntimeError):
    """An analysis was asked for before lowering reached its ``min_stage``."""


def _stage_index(stage: DeviceIRStage) -> int:
    from ..backend import DeviceIRStage

    # The stages are declared, and entered, in pipeline order.
    return list(DeviceIRStage).index(stage)


class AnalysisManager:
    """Runs the analyses of one ``DeviceIR`` on demand and caches their facts."""

    def __init__(self, device_ir: DeviceIR) -> None:
        self.device_ir = device_ir
        # The last lowering stage entered, or None before the first.
        self.stage: DeviceIRStage | None = None
        self._results: dict[type[Analysis[Any]], Any] = {}
        # For each analysis, the cached analyses whose compute asked for it.
        self._dependents: dict[type[Analysis[Any]], set[type[Analysis[Any]]]] = {}
        self._running: list[type[Analysis[Any]]] = []

    @property
    def env(self) -> CompileEnvironment:
        from ..compile_environment import CompileEnvironment

        return CompileEnvironment.current()

    def get(self, analysis: type[Analysis[T]]) -> T:
        """The fact of ``analysis``, computed on the first call."""
        if self._running:
            self._dependents.setdefault(analysis, set()).add(self._running[-1])
        if analysis in self._results:
            return self._results[analysis]
        if analysis in self._running:
            chain = " -> ".join(a.__name__ for a in (*self._running, analysis))
            raise AnalysisCycleError(f"analysis cycle: {chain}")
        if analysis.min_stage is not None and (
            self.stage is None
            or _stage_index(self.stage) < _stage_index(analysis.min_stage)
        ):
            raise AnalysisStageError(
                f"{analysis.__name__} reads the IR from {analysis.min_stage} on; "
                f"lowering is at {self.stage}"
            )
        self._running.append(analysis)
        try:
            result = analysis.compute(self)
        finally:
            self._running.pop()
        self._results[analysis] = result
        return result

    def is_cached(self, analysis: type[Analysis[Any]]) -> bool:
        return analysis in self._results

    def invalidate(self, *analyses: type[Analysis[Any]]) -> None:
        """Drop the cached facts of ``analyses`` and of every analysis
        computed from them, or of every analysis when none is named, so the
        next ``get`` computes them again."""
        if not analyses:
            self._results.clear()
            self._dependents.clear()
            return
        pending = list(analyses)
        while pending:
            analysis = pending.pop()
            self._results.pop(analysis, None)
            pending.extend(self._dependents.pop(analysis, ()))

    def advance(self, stage: DeviceIRStage) -> None:
        """Enter lowering stage ``stage``, whose passes may rewrite the IR:
        drop the facts that are not ``stable``."""
        self.stage = stage
        self.drop_unstable()

    def drop_unstable(self) -> None:
        """Drop the facts that are not ``stable``, and every fact computed
        from one."""
        unstable = [a for a in self._results if not a.stable]
        if unstable:
            self.invalidate(*unstable)
