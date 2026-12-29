"""Which tile bounds masks a Metal kernel drops, and the pass that refutes it.

A tile whose block divides its extent needs no bounds mask, unless the
launch runs more threads on its axis than the tile spans: those surplus
threads would index past it.  The shared rule (``_setup_mask``) judges that
by the dispatch's planned thread axes, and Metal launches each axis at the
largest extent its emitted code gives it, which can differ from the plan: a
reduction placed on the lowest axis (``reduction_axis_first``) moves the
tiles above it, and sibling passes of one loop share their axes.

So a pass drops a mask on the plan's word and records the axis and thread
count it relied on (``MetalBackend.allows_elided_tile_mask``).  The launch
checks each record (``MetalBackend.launcher_keyword_args``); a record the
launch contradicts raises :class:`MaskElisionRefuted`, and :class:`MetalRetry`
generates the kernel again under the earlier rule, which drops masks only
when every thread axis of every strategy has one extent, so no axis can
have surplus threads whichever one the code lands on.

MPP's staging writes and materialization reads skip their checks that an
index lies inside its tile on the same records
(``MetalBackend.tile_index_inside``); fragment runs keep the uniform rule.

The per-axis rule matters for any launch that isn't square: a GEMV that
lays 32 word columns of its weights beside 8 threads of its K split kept
every mask under the uniform rule, and its masked loads ran it 1.4-1.7x
slower on an M4 Pro.
"""

from __future__ import annotations

import contextlib
from typing import TYPE_CHECKING

from ... import exc
from ...exc import BackendUnsupported
from ..emitter_protocols import RetryPolicy

if TYPE_CHECKING:
    from collections.abc import Iterator

    from ...runtime.config import Config


class MaskElisionRefuted(exc.Base):
    """A pass dropped a tile mask for a thread count its launch doesn't
    run on that axis.  An ``exc.Base``, so codegen's visitors pass it to
    ``generate_ast`` unwrapped."""

    def report(self) -> str:
        return str(self)


class InvariantStagingOverBudget(exc.Base):
    """A pass that stages loads before their loops
    (``mpp_matmul._hoist_invariant``) needs more threadgroup memory than
    there is: generated again, its MPP ops read those loads as device views
    (``plan_mpp_matmuls``' ``invariant_views``).  An ``exc.Base``, so
    codegen's visitors pass it to ``generate_ast`` unwrapped."""

    def report(self) -> str:
        return str(self)


class MppLinesUnavailable(exc.Base):
    """An MPP plan's row values lie over rows whose layout keeps none of
    them in one thread's registers (``mpp_lines.publish_lines``): generated
    again, the plan keeps them in the Scalar layout.  An ``exc.Base``, so
    codegen's visitors pass it to ``generate_ast`` unwrapped."""

    def report(self) -> str:
        return str(self)


class MppHandoffUnavailable(exc.Base):
    """This config cannot schedule or fit the alternate materialized dot plan:
    generated again, the kernel disables ``materialized_dots`` and falls back
    to the legacy lowering.  An ``exc.Base``, so codegen's visitors pass it to
    ``generate_ast`` unwrapped."""

    def report(self) -> str:
        return str(self)


class MppCarryUnavailable(exc.Base):
    """An MPP register carry's source and destination ops diverged in their
    final cooperative tensor layouts after planning: generated again, the plan
    stages the seed through ``_mpp_seed`` instead (``mpp_carry_off``).  An
    ``exc.Base``, so codegen's visitors pass it to ``generate_ast`` unwrapped."""

    def report(self) -> str:
        return str(self)


class RootsOverLaunch(exc.Base):
    """The roots of a kernel, whose automatic thread counts were each fitted
    alone (``MetalBackend.tile_loop_thread_count``), launch more threads
    together than the budget, which their per-axis maximum takes, or under
    MPP register runs planned for another thread count than the launch:
    generated again, every root's tiles count together.  An ``exc.Base``,
    so codegen's visitors pass it to ``generate_ast`` unwrapped."""

    def report(self) -> str:
        return str(self)


class MetalRetry(RetryPolicy):
    """Metal's regeneration: a pass whose launch refutes its masks is
    generated again under the uniform rule, one whose loads staged before
    their loops need too much threadgroup memory with those loads read as
    device views (``MetalBackend.finalize_kernel_def``), one whose MPP
    ops' layouts keep no row values in registers without lines
    (``mpp_lines.publish_lines``), one whose materialized multi-dot handoff
    cannot be scheduled or fit threadgroup scratch without materialized dots
    (``MppHandoffUnavailable``, ``materialized_dots_off``), and one whose
    roots, fitted alone, launch
    more threads together than the budget, or whose roots, planned apart,
    are refused, with every root's tiles counted together
    (``RootsOverLaunch``, ``joint_roots``).  A refused fragment pass that
    read rounded float32 loads as their views (their tiles staged over the
    threadgroup budget, say), or whose planner refused with them on, is
    generated again with them computed (``fragment_views_off``), as the
    search's facts are then planned.  A refused config with a block under its
    default's floor is
    generated again, once, with the floor's blocks
    (``search_surface.floored``), the tiles it had before the search went
    below the floor; ``MatmulFallback`` handles the rest."""

    signals = (
        MaskElisionRefuted,
        InvariantStagingOverBudget,
        MppLinesUnavailable,
        MppHandoffUnavailable,
        MppCarryUnavailable,
        RootsOverLaunch,
        BackendUnsupported,
    )

    def __init__(self) -> None:
        # Imported here: search_surface imports the compiler, which imports
        # the backend that imports this module.
        from .search_surface import MatmulFallback

        self._matmul = MatmulFallback()
        self._floored = False

    @contextlib.contextmanager
    def scope(self) -> Iterator[None]:
        from .search_surface import _metal_backend

        backend = _metal_backend()
        backend.uniform_masks = False
        backend.invariant_views = False
        backend.mpp_lines_off = False
        backend.materialized_dots_off = False
        backend.mpp_carry_off = False
        backend.fragment_views_off = False
        backend.mpp_plan_narrow = backend.mpp_plan_views = False
        backend.joint_roots = False
        backend.several_roots = False
        backend.roots_apart_differ = False
        try:
            with self._matmul.scope():
                yield
        finally:
            backend.uniform_masks = False
            backend.invariant_views = False
            backend.mpp_lines_off = False
            backend.materialized_dots_off = False
            backend.mpp_carry_off = False
            backend.fragment_views_off = False
            backend.joint_roots = False
            backend.several_roots = False
            backend.roots_apart_differ = False

    def repair(
        self, signal: BaseException, config: Config, *, caller_graphs: bool
    ) -> Config | None:
        from .search_surface import _metal_backend

        backend = _metal_backend()
        repaired = self._repair(signal, config, caller_graphs=caller_graphs)
        if repaired is not None:
            # The next pass finds anew whether planning its roots apart
            # changes a count.
            backend.roots_apart_differ = False
        return repaired

    def _repair(
        self, signal: BaseException, config: Config, *, caller_graphs: bool
    ) -> Config | None:
        from .search_surface import _metal_backend

        backend = _metal_backend()
        if isinstance(signal, MaskElisionRefuted):
            if backend.uniform_masks:
                return None
            backend.uniform_masks = True
            return config
        if isinstance(signal, (RootsOverLaunch, BackendUnsupported)):
            # A kernel of several roots that fails where planning its roots
            # apart changed a count is planned again with every root's tiles
            # counted together, as before; then a refusal goes on to the
            # matmul fallback, whose next lowering is planned apart anew.
            if (
                backend.several_roots
                and backend.roots_apart_differ
                and not backend.joint_roots
            ):
                backend.joint_roots = True
                return config
            if isinstance(signal, RootsOverLaunch):
                return None
        if isinstance(signal, MppHandoffUnavailable) or (
            isinstance(signal, BackendUnsupported)
            and backend.mpp_plan is not None
            and backend.mpp_plan.materialized_dots
        ):
            if caller_graphs or backend.materialized_dots_off:
                return None
            backend.materialized_dots_off = True
            return config
        if isinstance(signal, MppLinesUnavailable):
            if caller_graphs or backend.mpp_lines_off:
                return None
            backend.mpp_lines_off = True
            return config
        if isinstance(signal, MppCarryUnavailable):
            if caller_graphs or backend.mpp_carry_off:
                return None
            backend.mpp_carry_off = True
            return config
        if isinstance(signal, InvariantStagingOverBudget):
            # A caller's graphs keep the first pass's planning.
            if caller_graphs or backend.invariant_views:
                return None
            backend.invariant_views = True
            return config
        if (
            isinstance(signal, BackendUnsupported)
            and not caller_graphs
            and not backend.fragment_views_off
            and (
                (backend.mpp_plan_refused and backend.mpp_plan_narrow)
                or backend.mpp_plan_views
            )
        ):
            backend.fragment_views_off = True
            return config
        if isinstance(signal, BackendUnsupported) and not (
            caller_graphs or self._floored
        ):
            # A refused config with a block under its default's floor is
            # generated again with the floor's blocks first, its other
            # values as normalized: the tiles the floor of 16 gave it, which
            # compiled, before the search reached 8.  Then the matmul
            # fallback goes on from there.
            self._floored = True
            from ..compile_environment import CompileEnvironment
            from .search_surface import floored

            raised = floored(CompileEnvironment.current().config_spec, config.config)
            if raised is not None:
                backend.joint_roots = False
                return raised
        fallback = self._matmul.repair(signal, config, caller_graphs=caller_graphs)
        if fallback is not None:
            backend.joint_roots = False
        return fallback
