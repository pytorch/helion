"""Programmatic dependent launch (``cute_pdl``) placement in a CuTe kernel.

``prepare_device_body`` runs ahead of the device-body passes
(``CuteBackend.finalize_device_body``): it splices the ``griddepcontrol``
wait and this kernel's own release around the rendered body (the cluster
sync of the cluster-reduce sites goes between the argument preamble and the
body) and, on the tcgen05 entry-wait path, follows the waits of the body
with early releases.  ``place_late_wait`` runs after the passes and moves
the wait of a kernel whose zero fills launch as fill kernels down to the
first touch of a filled tensor.  ``insert_spread_pad`` (``cute_pdl_spread``)
pads the renamed kernel's shared memory after the kernel-def passes
(``CuteBackend.finalize_kernel_def``).  ``pdl_applies`` is the gate the host
zero-fill launches share.  The knob choices and the pure sizing helpers live
in ``cute.pdl_release``.
"""

from __future__ import annotations

import ast
import dataclasses
import math
from typing import TYPE_CHECKING
from typing import cast

import torch

from .... import exc
from ...ast_extension import create
from ...ast_extension import expr_from_string
from ...ast_extension import statement_from_string
from ...compile_environment import CompileEnvironment
from ...host_function import HostFunction
from ...source_location import SyntheticLocation
from .._ast_pass_utils import statement_lists
from ..pdl_release import CUTE_PDL_RELEASE_DEFAULT
from ..pdl_release import CUTE_PDL_SPREAD_KEY
from ..pdl_release import DEFAULT_RESIDENT_THREADS_PER_SM
from ..pdl_release import DEFAULT_SMEM_PER_SM
from ..pdl_release import SMEM_ALLOCATION_UNIT
from ..pdl_release import SPREAD_KEEP_HELPER
from ..pdl_release import SPREAD_PAD_NAME
from ..pdl_release import block_barriers_per_sm
from ..pdl_release import is_release
from ..pdl_release import last_wave_guard
from ..pdl_release import padded_grid_is_resident
from ..pdl_release import resident_ctas_per_sm
from ..pdl_release import spread_pad_bytes
from ..smem_footprint import kernel_smem_footprint
from ..state import cute_codegen_state
from ..target_facts import max_smem_per_block
from ..tcgen05_constants import TCGEN05_MAX_TMEM_COLS
from ..tcgen05_constants import tcgen05_ab_smem_bytes_per_cta

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Iterator
    from collections.abc import Mapping
    from collections.abc import Sequence

    from ...device_function import DeviceFunction


@dataclasses.dataclass
class LateWait:
    """A ``cute_pdl`` wait held back for ``place_late_wait``: the wait, the
    release statements of the kernel's own dependents, the kernel-argument
    names whose first mention bounds it, and whether the release comes before
    the wait in the plain form too (``launch``, ``_pdl_release_placement``);
    otherwise it follows the wait there."""

    wait: ast.stmt
    release: list[ast.stmt]
    names: set[str]
    release_first: bool = False


def prepare_device_body(
    fn: DeviceFunction, body: list[ast.stmt], body_start: int
) -> tuple[list[ast.stmt], LateWait | None]:
    """``body`` with the cluster sync, the ``cute_pdl`` wait and this kernel's
    release placed; ``body[:body_start]`` is the argument preamble.  Returns
    the wait to place after the body passes (``place_late_wait``), if any."""
    cluster_sync: list[ast.stmt] = []
    if fn.cute_state.lanes.simt_cluster_reduce_sites > 0:
        # One fence + cluster barrier covering every cluster-reduce
        # site's mbarrier init (emitted into the preamble above).
        cluster_sync = [
            statement_from_string("cute.arch.mbarrier_init_fence()"),
            statement_from_string("cute.arch.cluster_arrive_relaxed()"),
            statement_from_string("cute.arch.cluster_wait()"),
        ]
    dependent_launch: list[ast.stmt] = []
    dependent_release: list[ast.stmt] = []
    late: LateWait | None = None
    if needs_entry_wait(fn):
        # Cluster launch control launches early with cute_pdl off as well. A
        # body that places its own waits, but not ahead of every read, gets
        # one at the top. It releases its dependents where it did before.
        with SyntheticLocation():
            dependent_launch = [
                statement_from_string("cute.arch.griddepcontrol_wait()")
            ]
    elif pdl_applies(fn):
        # Programmatic dependent launch (``cute_pdl``): the launch and
        # this prologue overlap the previous kernel in the stream; wait
        # for it before the first global memory access.  ``cute_pdl_release``
        # places the release of this kernel's own dependents: ``entry``
        # releases right after the wait so the dependents' CTAs become
        # resident while this kernel runs (they hold SM slots while they
        # wait: a one-wave kernel's gain, a multi-wave kernel's possible
        # cost), ``exit`` releases after the body's last statement,
        # ``none`` leaves it to the implicit trigger at grid completion,
        # after which a dependent starts later than a plain stream edge
        # would have launched it, ``last_wave`` releases at entry in the
        # CTAs of the launch's last wave only (``_last_wave_release``),
        # ``auto`` (the default) picks ``entry`` while the grid fits
        # in one wave and ``last_wave`` past it, ``entry`` again for one
        # paired attention unit per CTA (``_implicit_pdl_release``), and
        # ``launch`` releases right ahead of the wait
        # (``_pdl_release_placement``).  The dependents still wait for
        # this grid's completion and memory flush at their own wait, so
        # the placement never changes what they read after it.  A tcgen05
        # kernel on the entry-wait path (``cute_pdl_entry_wait``) gets
        # only the wait here: its early releases follow the waits of the
        # body, this one included (``_tcgen05_early_pdl_release``, below).
        with SyntheticLocation():
            wait = statement_from_string("cute.arch.griddepcontrol_wait()")
            dependent_launch = [wait]
            capture_mode = next(
                (
                    plan["capture_pdl_mode_param"]
                    for plan in cute_codegen_state(fn.codegen).wrapper_plans
                    if "capture_pdl_mode_param" in plan
                ),
                None,
            )
            if capture_mode is not None:
                dependent_launch = [
                    statement_from_string(
                        f"if {capture_mode} == 0:\n    cute.arch.griddepcontrol_wait()"
                    )
                ]
            # Behind the fill kernels of this kernel's own zero fills the
            # wait may move down to the first statement that touches a
            # filled tensor (``_place_late_pdl_wait``, on the lowered
            # body): the fill kernel releases its dependents only after
            # its own wait, so every earlier kernel of the stream has
            # completed when this grid starts, and the fill's writes are
            # confined to the filled tensors.  The operand loads and the
            # K loop of a split-K kernel then overlap the fill instead of
            # waiting for it.
            late_wait_names = _late_pdl_wait_names(fn)
            if late_wait_names:
                dependent_launch = []
            placement = _pdl_release_placement(fn)
            release = statement_from_string(
                "cute.arch.griddepcontrol_launch_dependents()"
            )
            if placement == "entry":
                dependent_launch.append(release)
            elif placement == "launch":
                dependent_launch.insert(0, release)
            elif placement == "exit":
                dependent_release = [release]
            elif placement == "last_wave":
                dependent_launch.extend(_last_wave_release(fn, release))
            elif placement == "loader_tail":
                # Only the proved paired body owns this release. Its EARLY
                # anchor waits before inputs; a late call waits before stores.
                assert capture_mode is not None
            if late_wait_names:
                late = LateWait(
                    wait,
                    list(dependent_launch),
                    late_wait_names,
                    release_first=placement == "launch",
                )
    body = [
        *dependent_launch,
        *body[:body_start],
        *cluster_sync,
        *body[body_start:],
        *dependent_release,
    ]
    if fn.cute_state.tcgen05.pdl_entry_wait:
        body = _tcgen05_early_pdl_release(fn, body)
    _keep_tmem_permit(fn, body)
    return body, late


def _pdl_release_placement(fn: DeviceFunction) -> str:
    """Where a kernel ``cute_pdl`` shapes releases its own dependents:
    ``cute_pdl_release`` with ``auto`` resolved for this launch
    (``_implicit_pdl_release``).  The tcgen05 entry-wait path places its
    releases itself (``_tcgen05_early_pdl_release``): ``none`` here.

    ``launch`` puts the release right ahead of the kernel's own wait.  The
    dependent grid launches once every CTA of this grid has issued the
    release or exited, so a grid that fits in one wave launches it as soon
    as its CTAs are all resident, while its own primary may still run; past
    the wait the dependent launches only once that primary has completed.
    A small kernel between two large ones then no longer holds back the
    second: a row-max fold of 64 CTAs behind a 4096 x 128256 x 4096 GEMM,
    resident beside the GEMM's last wave, lets the next GEMM's launch and
    prologue overlap that wave as it would behind the GEMM itself (back to
    back on a GB300: 2126 us a call against 2166 with the fold's release
    after its wait, and 2115 for the GEMM alone).  Behind a chain of small
    kernels that all release that way the dependents' dependents launch as
    well, a cascade of parked CTAs (32 back-to-back calls, us a call with
    ``launch`` against ``entry``: the 64-CTA fold 3.13 against 2.37, a
    128-CTA row sum 3.21 against 2.05), so the placement is no default and
    only a search that sees the next kernel's launch samples it
    (``search_surface.pdl_fields``).

    The dependents still wait for this grid's completion, which waits for
    its own primary, so what they read after their wait is unchanged.  A
    dependent that reads ahead of its wait relies on its primary's
    predecessors having completed, and none of those reads sits behind a
    ``launch`` kernel: the audited capture kernel trusts audited
    predecessors alone (``runtime.cute.capture_pdl.CaptureGuard``), the
    fission consumer's producer is an ordinary launch (``pdl_applies``),
    and the late wait behind a fill kernel relies on that kernel's own
    source, which waits before it releases (``host_zero_fill_launches``).
    The paged attention schedule takes ``entry`` for ``launch``: its
    capture contract needs every trigger after its wait (``LaunchEffects``),
    and its placements were measured on its own catalogue.  So does a
    kernel that ``cute_pdl_defer_wait`` gave a wait mode
    (``pdl_defer_wait.reserve``, which runs ahead of this question): it
    enters the same guard as an audited predecessor, and a dependent that
    the guard lets read ahead of its wait behind this kernel's entry wait
    relies on this kernel having waited before it released."""
    placement = "none"
    if not fn.cute_state.tcgen05.pdl_entry_wait:
        placement = cast(
            "str", fn.config.config.get("cute_pdl_release", CUTE_PDL_RELEASE_DEFAULT)
        )
    if placement == "loader_tail" and not fn.cute_state.lanes.pdl_loader_tail_release:
        # Only the proved paired body places this release, and its codegen
        # records where it does: on a launch known to fit one wave
        # (``loader_tail_release_applies``).  Everywhere else the kernel gets
        # the automatic release: past one wave, where that body keeps the
        # capture contract's conditional wait, and where a later effect
        # proof declined the capture route, which leaves an ordinary entry
        # wait.
        placement = "auto"
    if placement == "auto":
        placement = _implicit_pdl_release(fn, "entry")
    if placement == "launch" and (
        _paged_attention(fn) or fn.cute_state.lanes.pdl_deferred_wait is not None
    ):
        placement = "entry"
    return placement


def _paged_attention(fn: DeviceFunction) -> bool:
    """Whether a wrapper plan of the kernel is a paged attention plan
    (every one of them, paired or not, keeps its trigger after its wait)."""
    return any(
        plan.get("kind") == "helion_paged_attention"
        for plan in cute_codegen_state(fn.codegen).wrapper_plans
    )


def exit_release_applies(fn: DeviceFunction) -> bool:
    """Whether ``prepare_device_body`` puts this kernel's release behind the
    body's last statement (``cute_pdl_release: exit`` on a kernel ``cute_pdl``
    shapes).

    Every thread runs that release, so the first one to finish triggers the
    dependents.  A lowering whose threads finish at different times asks
    while it renders its root and keeps one common end for it (the paired
    attention body's final join).  What codegen adds after the question only
    takes the generic release away (a tcgen05 entry wait, a native
    ``use_pdl`` plan, a body that triggers its dependents itself) and never
    moves it to the exit, so every kernel that gets the exit release was
    answered True.
    """
    return pdl_applies(fn) and _pdl_release_placement(fn) == "exit"


def place_late_wait(body: list[ast.stmt], late: LateWait) -> list[ast.stmt]:
    """``body`` (after the device-body passes) with the held-back wait placed."""
    return _place_late_pdl_wait(
        body, late.wait, late.release, late.names, release_first=late.release_first
    )


def insert_spread_pad(
    fn: DeviceFunction,
    definition: ast.FunctionDef,
    constexpr_values: Mapping[str, int],
) -> None:
    """``cute_pdl_spread``: pad the body's shared memory so that an early
    launch of this kernel cannot pack its CTAs denser than one wave on an
    idle device (``_pdl_spread_statements``).  The pad goes in after every
    body pass, sized against the body they left (a fused two-pass cache
    allocates late); ``constexpr_values`` resolves the constexpr names of
    its sizes and trip counts.

    A pad also settles what the release placement had to estimate.  The
    last wave's guard is placed ahead of the body passes, against a resident
    capacity that reads ``cute_min_blocks_per_mp`` as the kernel's occupancy
    (``pdl_resident_capacity``).  With the pad in, a grid whose launch proves
    it resident at once (``_padded_grid_is_resident``) has no last wave: the
    CTAs ahead of the guard would only hold the dependents back until they
    exit, so the guard gives way to the plain release that a one-wave grid
    gets (``_release_at_entry``; var_mean_var_mean_mean_0efb69a14422's
    combine kernel, 352 one-warp CTAs padded to three per SM on 152 SMs, at
    ``cute_min_blocks_per_mp`` 2: the port's captured sequence reads 32.3 us
    behind the guard and 28.8 behind the plain release)."""
    if pdl_applies(fn) and fn.config.config.get(CUTE_PDL_SPREAD_KEY):
        index = _pdl_spread_index(definition.body)
        pad = _pdl_spread_statements(fn, definition, constexpr_values)
        if pad and _padded_grid_is_resident(fn):
            index -= _release_at_entry(definition.body)
        definition.body[index:index] = pad


def _release_at_entry(body: list[ast.stmt]) -> int:
    """Replace the last wave's guard of ``body`` by the release it guards;
    returns how many statements that took out (one, or none without a
    guard).  The guard is the two statements ``_last_wave_release``
    rendered and nothing that resembles them (``last_wave_guard``): right
    behind the wait, or leading the body where the wait is a late one
    (``_place_late_pdl_wait``)."""
    wait = [ast.unparse(statement) for statement in body].index(
        "cute.arch.griddepcontrol_wait()"
    )
    for start in (wait + 1, 0):
        guard = last_wave_guard(body[start : start + 2])
        if guard is not None:
            body[start : start + 2] = guard.body
            return 1
    return 0


def _padded_grid_is_resident(fn: DeviceFunction) -> bool:
    """Whether the grid of a kernel that ``cute_pdl_spread`` padded is
    resident at once as far as the launch proves it
    (``padded_grid_is_resident``).  Left to the estimate: a launch in
    clusters, whose CTAs the hardware places a cluster at a time, and a
    kernel that may hold tensor memory, of which an SM has a pool of its
    own that the bound does not count: the tcgen05 entry-wait path, a
    lowering that launches with an occupancy of its own, a matmul lowered
    through tcgen05 and every lowering that launches through a wrapper
    plan (the native MMA, attention and recurrence bodies)."""
    env = CompileEnvironment.current()
    lanes = fn.cute_state.lanes
    tcgen05 = fn.cute_state.tcgen05
    ctas = pdl_launch_ctas(fn)
    if ctas is None or lanes.launch_block is None:
        return False
    if max(lanes.simt_cluster_n, lanes.grid_cluster_n) > 1:
        return False
    if (
        tcgen05.pdl_entry_wait
        or tcgen05.min_blocks_per_mp is not None
        or tcgen05.matmul_fx_nodes
        or cute_codegen_state(fn.codegen).wrapper_plans
    ):
        return False
    return padded_grid_is_resident(
        ctas,
        env.config_spec.num_sm,
        math.prod(lanes.launch_block),
        block_barriers_per_sm(env.config_spec.target_device_capability),
    )


def _resident_threads_per_sm(device: torch.device) -> int:
    """The resident thread slots per SM of ``device`` (the hardware limit
    ``_implicit_pdl_release`` sizes CTAs per SM against), queried from the
    device when it is a live CUDA device and the sm_90+ default otherwise."""
    if device.type == "cuda" and torch.cuda.is_available():
        threads = getattr(
            torch.cuda.get_device_properties(device),
            "max_threads_per_multi_processor",
            0,
        )
        if isinstance(threads, int) and threads > 0:
            return threads
    return DEFAULT_RESIDENT_THREADS_PER_SM


def _smem_per_sm(device: torch.device) -> int:
    """The shared memory of one SM of ``device`` (what ``cute_pdl_spread``
    sizes its pad against), queried from the device when it is a live CUDA
    device and the sm_90+ default otherwise."""
    if device.type == "cuda" and torch.cuda.is_available():
        capacity = getattr(
            torch.cuda.get_device_properties(device),
            "shared_memory_per_multiprocessor",
            0,
        )
        if isinstance(capacity, int) and capacity > 0:
            return capacity
    return DEFAULT_SMEM_PER_SM


def _tcgen05_early_pdl_release(
    fn: DeviceFunction, body: list[ast.stmt]
) -> list[ast.stmt]:
    """``cute_pdl_release`` on a tcgen05 kernel launched as a programmatic
    dependent (``cute_pdl_entry_wait``).

    The lowering waits where it knows each warp's first global read (the
    TMA-load role, the epilogue role, the flat kernel's all-warp wait, or
    the entry wait ``pdl_applies`` adds when those do not cover the
    body) and releases the dependents after the MMA warp's last MMA.  That
    late release leaves the next kernel's launch to the epilogue tail: in
    a back-to-back sequence of short GEMMs the dependent's launch is
    processed in the ~0.3 us the primary still runs, and its cold launch
    state (the catalogue replays after an L2 flush) is exposed on every
    node.  ``entry`` (``auto`` on a one-wave launch) puts a release right
    after every one of the lowering's waits, so the dependents launch as
    soon as this kernel's predecessor is done and overlap this whole
    kernel: fp8 256^3 GEMM nodes (64 CTAs, 16-call graphs replayed
    after an L2 flush) drop from 1.42-1.72 us (bimodal across processes)
    to a steady 1.44 us, cuBLAS 1.49 us.  A release ahead of the waits
    (the kernel's first statement) launches the dependents' dependents
    too, a cascade of parked CTAs that measured 1.54-1.68 us on the same
    nodes, so the release follows the wait, and ``launch`` (the generic
    path's release ahead of its wait, ``_pdl_release_placement``) takes
    it there too.  ``last_wave`` guards that release to the last
    wave's CTAs, ``exit`` and ``none`` leave the family's late release as
    the only trigger (a second trigger from a CTA is a no-op, so the late
    one stays on every placement).

    A CTA that allocates TMEM more than once (``_end_of_repeated_allocations``)
    releases when it has all of it. With tiles of 128 x 256 x 8, a loop around the
    product hung on GB300 when it was launched twice in a row:

        for tile_offset_2 in range(3):
            tcgen05_tmem_allocator.allocate(512)
            cute.arch.griddepcontrol_wait()
            cute.arch.griddepcontrol_launch_dependents()
            ...
            tcgen05_tmem_allocator.free(...)

    A CTA of the next kernel took the TMEM between two passes and held it while it
    waited for this kernel, which never got it back. The release now follows the loop.
    Of two products in a row, that of the second one's MMA warp stays: this warp has
    waited for the allocation, while that of the TMA loads can be ahead of it.
    """
    if end := _end_of_repeated_allocations(body):
        ahead, behind = body[:end], body[end:]
        # (that of the MMA warp: if tcgen05_exec_active: ...)
        _drop(ahead, lambda s: isinstance(s, ast.If) and all(map(is_release, s.body)))
        if not any(is_release(node) for stmt in behind for node in ast.walk(stmt)):
            with SyntheticLocation():
                behind.append(
                    statement_from_string(
                        "cute.arch.griddepcontrol_launch_dependents()"
                    )
                )
        return [*ahead, *behind]
    placement = fn.config.config.get("cute_pdl_release", CUTE_PDL_RELEASE_DEFAULT)
    if placement == "auto":
        if fn.cute_state.tcgen05.pdl_clc_after_tma_release:
            # Direct multicast CLC emits a single release right after the
            # TMA-load loop exits (once ``try_cancel`` has drained all pending
            # clusters) instead of at entry, where the dependent grid would
            # race ``try_cancel``.
            return body
        placement = _implicit_pdl_release(fn, "entry")
    if placement == "launch":
        placement = "entry"
    if placement not in ("entry", "last_wave"):
        return body
    release_call = "cute.arch.griddepcontrol_launch_dependents()"
    prefix: list[ast.stmt] = []
    guard: str | None = None
    if placement == "last_wave":
        with SyntheticLocation():
            statements = _last_wave_release(fn, statement_from_string(release_call))
        if len(statements) == 2:
            prefix = statements[:1]
            guard = ast.unparse(cast("ast.If", statements[1]).test)

    def release() -> ast.stmt:
        with SyntheticLocation():
            if guard is None:
                return statement_from_string(release_call)
            return create(
                ast.If,
                test=expr_from_string(guard),
                body=[statement_from_string(release_call)],
                orelse=[create(ast.Pass)],
            )

    def is_wait(statement: ast.stmt) -> bool:
        return (
            isinstance(statement, ast.Expr)
            and isinstance(statement.value, ast.Call)
            and ast.unparse(statement.value) == "cute.arch.griddepcontrol_wait()"
        )

    def visit(statements: list[ast.stmt]) -> list[ast.stmt]:
        result: list[ast.stmt] = []
        for statement in statements:
            result.append(statement)
            if is_wait(statement):
                result.append(release())
                continue
            for field in ("body", "orelse", "finalbody"):
                nested = getattr(statement, field, None)
                if isinstance(nested, list) and nested:
                    setattr(statement, field, visit(nested))
            for handler in getattr(statement, "handlers", None) or ():
                handler.body = visit(handler.body)
        return result

    if body and is_wait(body[0]):
        # The entry wait stays the body's first statement; the guard's
        # CTA index follows it, ahead of the guarded release.
        return [body[0], *prefix, release(), *visit(body[1:])]
    return [*prefix, *visit(body)]


def _drop(statements: list[ast.stmt], dropped: Callable[[ast.stmt], bool]) -> None:
    """Take what is ``dropped`` out of ``statements``, at any depth."""
    for block in statement_lists(statements):
        block[:] = [stmt for stmt in block if not dropped(stmt)]


def _tmem_call(stmt: ast.stmt) -> tuple[str, str] | None:
    """``("tcgen05_tmem_allocator", "allocate")`` for
    ``tcgen05_tmem_allocator.allocate(512)``, and so on."""
    if (
        isinstance(stmt, ast.Expr)
        and isinstance(stmt.value, ast.Call)
        and isinstance(method := stmt.value.func, ast.Attribute)
        and isinstance(method.value, ast.Name)
        and "tmem_allocator" in method.value.id
    ):
        return method.value.id, method.attr
    return None


def _allocations(statements: list[ast.stmt]) -> int:
    """How often a CTA allocates TMEM in ``statements`` at most, where a loop runs each
    of its own twice."""
    total = 0
    for stmt in statements:
        if isinstance(stmt, ast.If):
            total += max(_allocations(stmt.body), _allocations(stmt.orelse))
        elif isinstance(stmt, (ast.For, ast.While)):
            total += 2 * _allocations(stmt.body)
        elif call := _tmem_call(stmt):
            total += call[1] == "allocate"
    return total


def _end_of_repeated_allocations(body: list[ast.stmt]) -> int:
    """The index behind the last statement of ``body`` that allocates TMEM, if a CTA
    allocates it more than once, and 0 otherwise."""
    if _allocations(body) < 2:
        return 0
    return max(index for index, stmt in enumerate(body, 1) if _allocations([stmt]))


def _keep_tmem_permit(fn: DeviceFunction, body: list[ast.stmt]) -> None:
    """A CTA that allocates TMEM while it holds some keeps the permit to allocate until
    the last such allocation.

    The permit goes from one CTA of an SM to the next. If two products are computed
    before the first one is stored,

        tcgen05_tmem_allocator.allocate(256)
        tcgen05_tmem_allocator.relinquish_alloc_permit()
        ...
        tcgen05_tmem_allocator_1.allocate(256)
        tcgen05_tmem_allocator_1.relinquish_alloc_permit()
        ...
        tcgen05_tmem_allocator.free(...)

    two CTAs each held the TMEM of their first product and waited for the second. Now
    the first ``relinquish_alloc_permit`` is dropped. A CTA of the kernel before this one
    can need the permit, too, so this one waits for that kernel before it allocates.

    That costs time, as the CTAs of an SM start one after another. It is not done if they
    can all wait at once and leave enough TMEM for one of them: with 32 columns for each
    product, ten CTAs of 192 threads hold 320 of 512. Tiles of 128 x 128 x 32 take 128
    columns for each, but the operands of both products only fit three times into the
    shared memory of an SM.
    """
    from ..cute_mma_dag_tcgen05 import tcgen05_tmem_cols

    def calls(statements: list[ast.stmt]) -> Iterator[tuple[str, str, ast.stmt]]:
        """In the order that a CTA runs them, where a loop has two passes."""
        for stmt in statements:
            if call := _tmem_call(stmt):
                yield *call, stmt
            inner = [*getattr(stmt, "body", ()), *getattr(stmt, "orelse", ())]
            yield from calls(inner * (1 + isinstance(stmt, (ast.For, ast.While))))

    plan = fn.cute_state.tcgen05.matmul_plan
    if plan is None:
        return
    allocators: set[str] = set()
    held: set[str] = set()
    most = 1
    before: list[ast.stmt] = []
    ahead: list[ast.stmt] = []
    for allocator, method, stmt in calls(body):
        allocators.add(allocator)
        if method == "allocate":
            held.add(allocator)
            if len(held) > 1:
                most = max(most, len(held))
                ahead = [*before]
        elif method == "relinquish_alloc_permit":
            before.append(stmt)
        elif method == "free":
            held.discard(allocator)
    if most == 1:
        return
    columns = tcgen05_tmem_cols(plan.acc_stage_count * plan.bn)
    if most * columns > TCGEN05_MAX_TMEM_COLS:
        raise exc.InvalidConfig(
            f"{most} matmuls of a tile hold {most * columns} columns of TMEM at a time, "
            f"more than the {TCGEN05_MAX_TMEM_COLS} of an SM; use smaller N tiles or "
            "fewer tcgen05_acc_stages"
        )
    device = CompileEnvironment.current().device
    rings = len(allocators) * tcgen05_ab_smem_bytes_per_cta(
        bm=plan.bm,
        bn=plan.bn,
        bk=plan.bk,
        dtype_bytes=plan.input_dtype_bytes,
        ab_stages=plan.ab_stage_count,
        cluster_m=plan.cluster_m,
    )
    ctas = min(
        _resident_threads_per_sm(device) // plan.cta_thread_count,
        _smem_per_sm(device) // rings,
    )
    if (ctas * (most - 1) + 1) * columns > TCGEN05_MAX_TMEM_COLS:
        _drop(body, lambda stmt: any(stmt is release for release in ahead))
        if fn.cute_state.tcgen05.pdl_entry_wait:
            index = next(i for i, stmt in enumerate(body) if _allocations([stmt]))
            with SyntheticLocation():
                body.insert(
                    index, statement_from_string("cute.arch.griddepcontrol_wait()")
                )


def _late_pdl_wait_names(fn: DeviceFunction) -> set[str]:
    """The kernel-argument names through which this ``cute_pdl`` kernel
    (generic path) can reach a host zero fill that launches as a
    dependent fill kernel: the filled tensors' own arguments and every
    argument whose fake tensor shares their storage (a host view or
    alias, a tensor descriptor built on them).  The first mention of any
    of these bounds the late wait.  Empty when the wait stays at the top:
    no fill kernel (none admitted, every fill elided as dead, or a stage of
    a bundle of separately launched roots, whose fills are its wrapper's:
    the kernel's primary is an unknown predecessor, or the stage before
    it), the tcgen05 entry-wait path, no filled tensor the kernel touches,
    or a kernel with access paths the names cannot account for
    (wrapper-only or extra parameters: a lowering's own tensor maps and
    pointers, the flash backward's ``_fbwd_tma_dq``, which reduce into a
    tensor without naming it)."""
    from ..host_zero_fill_launches import zero_fill_launch_tensors
    from ..host_zero_fill_launches import zero_fill_launches_apply

    env = CompileEnvironment.current()
    host = HostFunction.current()
    if fn.cute_state.tcgen05.pdl_entry_wait or not zero_fill_launches_apply(
        host, fn, env, fn.config
    ):
        return set()
    if (
        fn.wrapper_only_params
        or fn.codegen._extra_params
        or fn.sourceless_prologue_params
    ):
        return set()
    storages = {
        fake.untyped_storage()
        for fake in zero_fill_launch_tensors(host, env, fn.config)
    }
    if not storages:
        return set()
    arguments = [
        *fn._tensor_args.values(),
        *fn._tensor_descriptor_args.values(),
    ]
    return {
        argument.name
        for argument in arguments
        if argument.fake_value.untyped_storage() in storages
    }


def _place_late_pdl_wait(
    body: list[ast.stmt],
    wait: ast.stmt,
    release: list[ast.stmt],
    names: set[str],
    *,
    release_first: bool = False,
) -> list[ast.stmt]:
    """Put the ``cute_pdl`` wait of a kernel whose zero fills launch as
    fill kernels before the first top-level statement of the lowered body
    that mentions a filled tensor, when a statement touching memory (a
    subscript, a load / store / copy / barrier call: a split-K kernel's
    operand pipeline) precedes it; otherwise the kernel keeps the plain
    form, the wait first and the entry release right after it, or the
    release first when it goes ahead of the wait (``release_first``)."""

    def mentions(statement: ast.AST) -> bool:
        return any(
            isinstance(node, ast.Name) and node.id in names
            for node in ast.walk(statement)
        )

    def touches_memory(statement: ast.AST) -> bool:
        for node in ast.walk(statement):
            if isinstance(node, ast.Subscript):
                return True
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and any(
                    token in node.func.attr
                    for token in (
                        "load",
                        "store",
                        "copy",
                        "atomic",
                        "cp_async",
                        "tma",
                        "sync",
                        "barrier",
                        "red",
                    )
                )
            ):
                return True
        return False

    release_ids = {id(statement) for statement in release}
    rest = [statement for statement in body if id(statement) not in release_ids]
    first = next((i for i, statement in enumerate(rest) if mentions(statement)), None)
    if first is not None and any(
        isinstance(s, (ast.For, ast.While)) and touches_memory(s) for s in rest[:first]
    ):
        return [*release, *rest[:first], wait, *rest[first:]]
    if release_first:
        return [*release, wait, *rest]
    return [wait, *release, *rest]


def _implicit_pdl_release(fn: DeviceFunction, default: str) -> str:
    """The release placement ``cute_pdl_release: auto`` resolves to:
    ``entry`` (``default``) while the kernel's launch is known to fit in
    one wave of CTAs, ``last_wave`` past it and for a grid the host
    sizes at runtime (``_last_wave_release`` then compares against the
    launched grid).  A persistent launch sized to the resident capacity
    (``_NUM_SM * num_sm_multiplier``, or the tcgen05 schedulers'
    ``min(work, capacity)`` clusters) is one wave by construction.  A
    paired attention launch of one unit per CTA keeps ``entry`` past one
    wave too (``_entry_release_past_one_wave``).

    A release right after the wait lets the dependents' CTAs become
    resident while this kernel runs.  PTX launches the dependent grid
    only once every CTA of this grid has issued the trigger or exited.
    When the whole grid was resident from the start the dependents only
    fill idle slots and the next kernel starts 0.3-0.5 us earlier
    (24-27% on the catalogue's one-wave reductions and pointwise
    kernels); when the grid runs in several waves a release from every
    CTA stretches it instead (rope fwd on [2, 16, 512, 128]: 1024 CTAs
    on 148 SMs at ``cute_min_blocks_per_mp`` 4, 2.47 us unreleased,
    2.75 released at entry) while a release from the last wave's CTAs
    alone keeps the earlier waves undisturbed and still overlaps the
    dependents' launch with the tail (2.42 us; embedding of 64 x 512
    tokens from a 65536 x 1024 table, 32768 CTAs of 128 threads: 42.7
    us unreleased, 45.9 at entry, 43.0 from the last wave).

    The CTA count is the one the launcher receives: the program-id
    strategy's static grid (``ProgramIDs.static_grid_size``: the sum
    over the roots of a multi-root kernel, the parent of an L2-grouped
    one, ``num_sm * num_sm_multiplier`` for a persistent one), divided by the
    paired-attention item group, then times the fused-body or split-K grid
    multiplier and the cluster size. The resident capacity is the SM count
    times the CTAs an SM holds, estimated from
    the launch block (``resident_ctas_per_sm``: the thread limit, or the
    occupancy the lowering launches with, else ``cute_min_blocks_per_mp``
    when the config asked for one).
    A launch shape or SM count codegen cannot know takes ``default``.
    The guard of a kernel that ``cute_pdl_spread`` pads gives way to the
    plain release once the pad is in, where the launch proves the padded
    grid resident at once (``insert_spread_pad``).
    """
    if _launch_fits_one_wave(fn):
        return default
    if _entry_release_past_one_wave(fn):
        return "entry"
    return "last_wave"


def _launch_fits_one_wave(fn: DeviceFunction) -> bool:
    """Whether the kernel's launch is one wave of CTAs as far as codegen can
    tell: a static CTA count within the resident capacity, a persistent
    launch sized to that capacity, or a device whose capacity is unknown.
    The test ``auto`` and ``loader_tail`` apply (``_implicit_pdl_release``,
    ``loader_tail_release_applies``)."""
    capacity = pdl_resident_capacity(fn)
    if capacity is None:
        return True
    ctas = pdl_launch_ctas(fn)
    if ctas is not None and ctas <= capacity:
        return True
    return ctas is None and _pdl_launch_is_persistent(fn)


def _entry_release_past_one_wave(fn: DeviceFunction) -> bool:
    """Whether a launch known to take more than one wave still releases its
    dependents at entry in every CTA: the proved paired attention schedule
    with one unit per CTA on a static grid.

    The dependent grid launches once every CTA of this grid has released or
    exited, and its CTAs then need SMs.  One paired CTA holds an SM for its
    whole life (it owns the SM's tensor memory), so with ``n`` CTAs on a
    capacity of ``c`` the last CTA enters, and with a release at entry in
    every CTA the dependents launch, at the ``(n - c)``-th exit: every CTA
    of this grid is resident or done by then, and the dependents take SMs
    only as this grid's CTAs leave them.  The last-wave guard launches them
    when CTAs ``0 .. n - c - 1`` in particular have exited, which is never
    earlier and waits for the slowest of those: 200 units of 17 pages on
    148 SMs start the next call 26.6-27.1 us after the launch instead of
    25.0-25.2, with 96 SMs idle meanwhile (0.4-0.8 us per call at two
    calls).  The guard's measurements are of grids of 1024-32768 short
    CTAs at several per SM, which keep it (``_implicit_pdl_release``).

    A persistent partition of that schedule launches one wave and never
    asks; a grid the host sizes at runtime keeps the guard, which compares
    against the launched grid.  ``last_wave`` as an explicit value keeps the
    guard on every kernel.
    """
    return (
        fn.cute_state.lanes.attention_item_group > 1 and pdl_launch_ctas(fn) is not None
    )


def loader_tail_release_applies(fn: DeviceFunction) -> bool:
    """Whether ``cute_pdl_release: loader_tail`` releases from the loader's
    tail: while the launch is known to fit in one wave of CTAs, and while
    codegen does not know the device's SM count and so cannot count waves
    (``_launch_fits_one_wave``, the test ``auto`` applies, which keeps the
    placement it is asked about on a device of unknown capacity).

    The dependent grid launches once every CTA of this grid has released or
    exited.  In one wave that is when the slowest loader has the release's
    lead of pages left (``cute_mma_dag_release_lead``, four by default),
    and the dependents' CTAs take over the SMs as this grid's CTAs
    retire.  Past one wave the earlier waves count at their exit, so a tail
    release launches the dependents only when the last wave's loaders are
    nearly done, and the SMs a partial last wave leaves idle stay idle for
    that whole wave: little better than no dependent launch.  Such a launch,
    and one the host sizes at runtime on a device whose SM count is known,
    takes the automatic placement instead (``_implicit_pdl_release``): the
    entry of every CTA for this schedule's one unit per CTA on a static grid
    (``_entry_release_past_one_wave``), the last wave's guard on a grid the
    host sizes at runtime.
    """
    return _launch_fits_one_wave(fn)


def _pdl_launch_is_persistent(fn: DeviceFunction) -> bool:
    """Whether the program-id strategy launches a persistent grid (one
    sized to the device: ``_NUM_SM * num_sm_multiplier`` CTAs, or the
    tcgen05 schedulers' ``min(work, capacity)`` clusters, whose count
    ``static_grid_size`` cannot give)."""
    from ...program_id import ForEachProgramID

    pid = fn.pid
    if pid is None:
        return False
    if isinstance(pid, ForEachProgramID):
        return bool(pid.cases) and pid.cases[0]._is_persistent()
    return pid._is_persistent()


def pdl_launch_ctas(fn: DeviceFunction) -> int | None:
    """The CTA count of this kernel's launch when it is static: the
    program-id strategy's grid (``ProgramIDs.static_grid_size``) divided by
    the attention item group, then times the fused-body or split-K grid
    multiplier and the cluster size, or the count a wrapper plan launches
    (``cute_state.lanes.launch_ctas``) where the
    launcher sizes the grid from the plan; ``None`` for a grid the host
    sizes at runtime."""
    if fn.cute_state.lanes.launch_ctas is not None:
        return fn.cute_state.lanes.launch_ctas
    if fn.pid is None:
        return None
    grid = fn.pid.static_grid_size()
    if grid is None:
        return None
    return (
        grid
        // fn.cute_state.lanes.attention_item_group
        * fn.cute_state.lanes.launch_grid_multiplier
        * max(fn.cute_state.lanes.simt_cluster_n, fn.cute_state.lanes.grid_cluster_n)
    )


def pdl_resident_capacity(fn: DeviceFunction) -> int | None:
    """How many CTAs of this launch the device holds at once, as far as
    codegen can tell: the SM count times ``resident_ctas_per_sm`` of the
    launch block (the thread limit, or the occupancy the lowering launches
    with, else ``cute_min_blocks_per_mp`` when the config asked for one);
    ``None`` when the SM count is unknown (CPU targets)."""
    env = CompileEnvironment.current()
    num_sm = env.config_spec.num_sm
    if num_sm <= 1:
        return None
    min_blocks = fn.config.config.get("cute_min_blocks_per_mp", 0)
    if not isinstance(min_blocks, int):
        min_blocks = 0
    if fn.cute_state.tcgen05.pdl_entry_wait:
        # A tcgen05 GEMM kernel fills the SM's shared memory with its
        # operand ring: one CTA per SM unless the config asked ptxas for
        # an occupancy (the thread limit would call a 1024-CTA flat grid
        # of 192-thread CTAs one wave).
        return num_sm * max(1, min_blocks)
    if fn.cute_state.tcgen05.min_blocks_per_mp is not None:
        # A lowering that launches with an occupancy of its own (the paged
        # attention roles: one CTA holds the SM's tensor memory) overrides
        # the tunable, as it does for the kernel's ``minnctapersm``
        # (``launch_attributes``).  A config that leaves the tunable out
        # would otherwise be sized by the thread limit, which calls three
        # 640-thread paired CTAs per SM resident.
        min_blocks = fn.cute_state.tcgen05.min_blocks_per_mp
    launch_block = fn.cute_state.lanes.launch_block
    per_sm = resident_ctas_per_sm(
        math.prod(launch_block) if launch_block is not None else None,
        min_blocks,
        max_threads_per_sm=_resident_threads_per_sm(env.device),
    )
    return num_sm * per_sm


def _last_wave_release(fn: DeviceFunction, release: ast.stmt) -> list[ast.stmt]:
    """The statements of ``cute_pdl_release: last_wave``: ``release`` at
    entry, guarded so that only the CTAs of the launch's last wave issue
    it.

    ``griddepcontrol.launch_dependents`` is per CTA and the dependent grid
    launches once every CTA of this grid has issued it or exited.  A CTA
    that never issues it counts at its exit, so guarding the entry
    release to the CTAs whose dispatch-order index (``block_idx`` linear
    in the launch grid, x fastest, the order the hardware dispatches
    them) lies within the resident capacity (``pdl_resident_capacity``)
    of the grid's end launches the dependents as the last wave starts:
    their CTAs fill the slots the tail frees and the earlier waves kept
    every slot.  A grid known to fit in one wave gets the plain entry
    release, as does a launch whose capacity codegen cannot size; a grid
    the host sizes at runtime compares against ``grid_dim``'s product.
    The guard carries an explicit empty else branch: the FMA fusion pass
    pads every empty statement list with a located ``pass`` (origin
    comments included), and the branch is rendered either way.
    """
    capacity = pdl_resident_capacity(fn)
    if capacity is None:
        return [release]
    ctas = pdl_launch_ctas(fn)
    if ctas is not None and ctas <= capacity:
        return [release]
    if ctas is None and _pdl_launch_is_persistent(fn):
        return [release]
    cta = fn.new_var("pdl_cta")
    grid_dim = "cutlass.Int32(cute.arch.grid_dim()[{}])"
    block_idx = "cutlass.Int32(cute.arch.block_idx()[{}])"
    statements = [
        statement_from_string(
            f"{cta} = {block_idx.format(0)} + {grid_dim.format(0)} * "
            f"({block_idx.format(1)} + {grid_dim.format(1)} * {block_idx.format(2)})"
        )
    ]
    if ctas is not None:
        first = f"{ctas - capacity}"
    else:
        first = (
            f"{grid_dim.format(0)} * {grid_dim.format(1)} * {grid_dim.format(2)}"
            f" - {capacity}"
        )
    statements.append(
        create(
            ast.If,
            test=expr_from_string(f"{cta} >= {first}"),
            body=[release],
            orelse=[create(ast.Pass)],
        )
    )
    return statements


def _pdl_spread_statements(
    fn: DeviceFunction,
    definition: ast.FunctionDef,
    constexpr_values: Mapping[str, int],
) -> list[ast.stmt]:
    """The statements of ``cute_pdl_spread``: one shared allocation that
    raises the kernel's footprint to the smallest one at which more
    CTAs than ``ceil(CTAs / SMs)`` no longer fit on an SM
    (``spread_pad_bytes``), kept live by ``_helion_pdl_spread_keep``;
    nothing for a grid the host sizes at runtime, a body whose
    allocations already enforce that density or that may allocate shared
    memory codegen cannot bound (``smem_footprint``: a non-literal size,
    or the storage a family allocates through the DSL's
    ``SmemAllocator``: the fa4 flash backward holds the per-block maximum
    that way, and a pad on top of it would fail every launch), a density
    the pad cannot hold with the slack it keeps per CTA, or an SM count
    codegen cannot know.  The pad is sized against the bounds of what the
    body allocates (``kernel_smem_footprint``, the buffers of the
    shared-memory reduces it calls counted once per traced copy): at one
    CTA per SM the padded kernel reaches the footprint whatever the compiler
    drops, while a denser grid's pad assumes the allocations the compiler
    may drop are live, and a kernel whose compiler drops them stays below
    the footprint (``spread_pad_bytes``).

    A programmatic dependent launches while its primary runs and the
    hardware dispatches its CTAs onto whatever SMs have room: when the
    primary's CTAs leave none beside them, every CTA of a small
    dependent lands on the few SMs the primary left idle and runs
    packed there once the primary completes (vanilla linear attention
    forward: the 128 one-warp CTAs of the chunk state kernel on the
    20 SMs the 128-CTA, 164 KB output kernel leaves idle, 7.45 us per
    call against 4.1 spread).  At one wave's density the CTAs beyond
    the idle SMs wait for the primary's to retire and take their SMs
    one each, which costs nothing on an idle device (the dispatcher
    spreads a fresh grid the same way) and lets the search's isolated
    timing read the knob as a tie.
    """
    env = CompileEnvironment.current()
    num_sm = env.config_spec.num_sm
    ctas = pdl_launch_ctas(fn)
    own = kernel_smem_footprint(definition, constexpr_values, fn.pid)
    if num_sm <= 1 or ctas is None or own.high is None:
        return []
    pad = spread_pad_bytes(
        ctas,
        num_sm,
        own.low,
        own.high,
        own_padding=own.padding,
        smem_per_sm=_smem_per_sm(env.device),
        max_smem_per_block=max_smem_per_block(
            env.device, env.config_spec.target_device_capability
        ),
    )
    if pad is None:
        return []
    with SyntheticLocation():
        return [
            statement_from_string(
                f"{SPREAD_PAD_NAME} = cute.arch.alloc_smem("
                f"cutlass.Uint8, {pad}, alignment={SMEM_ALLOCATION_UNIT})"
            ),
            statement_from_string(f"{SPREAD_KEEP_HELPER}({SPREAD_PAD_NAME}.toint())"),
        ]


def _pdl_spread_index(body: Sequence[ast.AST]) -> int:
    """Where the pad of ``cute_pdl_spread`` goes: right after the
    kernel's own wait and release (the plain release, or the
    ``last_wave`` CTA index and guard), which the final selection reads
    as the two statements after the wait (``generic_release_rendered``);
    after the wait alone when the kernel releases ahead of it
    (``launch``) or does not release early."""
    statements = [ast.unparse(statement) for statement in body]
    index = statements.index("cute.arch.griddepcontrol_wait()") + 1
    if index < len(statements) and statements[index] == (
        "cute.arch.griddepcontrol_launch_dependents()"
    ):
        return index + 1
    if index + 1 < len(body):
        guard_index = body[index]
        if (
            isinstance(guard_index, ast.Assign)
            and ast.unparse(guard_index.targets[0]).startswith("pdl_cta")
            and isinstance(body[index + 1], ast.If)
        ):
            return index + 2
    return index


def whole_root_host_call(fn: DeviceFunction) -> str | None:
    """The kind of a wrapper plan of ``fn`` with a whole-root host entry (``HostWrapperEmitter.host_call``), which
    replaces the generic kernel's launch; None when no plan has one."""
    from ....runtime.cute.host_wrappers import HOST_WRAPPER_EMITTERS

    for plan in cute_codegen_state(fn.codegen).wrapper_plans:
        kind = cast("str", plan["kind"])
        if HOST_WRAPPER_EMITTERS[kind].host_call is not None:
            return kind
    return None


def needs_entry_wait(fn: DeviceFunction) -> bool:
    """Whether a kernel that ``cute_pdl`` does not shape starts early and reads
    global memory ahead of its own waits."""
    from ..pdl_coverage import global_names
    from ..pdl_coverage import reads_need_a_wait
    from ..pdl_coverage import waits_cover_global_reads

    return (
        not pdl_applies(fn)
        and whole_root_host_call(fn) is None
        and reads_need_a_wait(fn)
        and not waits_cover_global_reads([*fn.preamble, *fn.body], global_names(fn))
    )


def pdl_applies(fn: DeviceFunction) -> bool:
    """Whether ``cute_pdl`` shapes this kernel.

    The knob launches the kernel as a programmatic dependent of the
    previous kernel in the stream and splices ``griddepcontrol_wait()``
    in ahead of the scalar preamble, the preamble, the cluster sync and
    the body, so every global read, write, atomic and bulk copy, on
    every path, follows the wait; the passes that run afterwards may
    hoist register or shared allocations above it, never a memory
    access.  The generic path also places the kernel's own release
    (``cute_pdl_release``); the tcgen05 entry-wait path below gets the
    wait alone here, its early releases follow the waits of the body
    (``_tcgen05_early_pdl_release``).  It stays out of kernels
    that already take part in dependent launch, which generate exactly
    the knob-off code: native plans launched with ``use_pdl``, and
    bodies that wait on or release their dependents themselves.  A release
    ahead of the knob's wait (``launch``) lets the dependents start before
    this kernel's predecessors finish, which a dependent that waits before
    it reads never sees; the materialized-fission consumer loads an operand
    ahead of its wait, relying on its producer having started after
    everything ahead of it, and the producer gets its entry release inserted
    after this function runs, so ``_stage_config`` keeps the knob away from
    it.  ``griddepcontrol`` needs sm_90, so older targets are left
    alone as well, and so are kernels a whole-root plan replaces
    (``whole_root_host_call``). The single-token rank-1 recurrence schedules,
    including the split schedule, stay stream-ordered because their
    noncoherent input loads can issue before the wait. Explicit PDL
    markers exclude those schedules during planning.
    """
    env = CompileEnvironment.current()
    if fn.config.config.get("cute_pdl") is not True:
        return False
    capability = env.config_spec.target_device_capability
    if capability is None or capability < (9, 0):
        return False
    if whole_root_host_call(fn):
        # A whole-root plan's host entry replaces the kernel's launch: the generic kernel never runs, and the
        # plan places its own wait and release (its wrapper's ``pdl``).
        return False
    roots = fn.cute_state.root_plans
    if (
        roots.single_token_rank1_plan is not None
        or roots.split_single_token_rank1_plan is not None
    ):
        # These schedules require noncoherent loads, including the index
        # _cute_rank1_load_i32_nc(slots.iterator). The load can issue before
        # griddepcontrol_wait() and select a stale slot. Keep the ordinary
        # launch. Explicit waits already excluded these plans in pre_codegen.
        return False
    if fn.cute_state.tcgen05.pdl_entry_wait:
        # A tcgen05 kernel launched with ``use_pdl`` through its wrapper
        # plan places late waits where its lowering knows the first
        # global read of each warp (the flat kernel's prefetch, the
        # persistent TMA-load and epilogue roles); when the generated
        # body reads global memory ahead of those on some path (the
        # grouped layout reads of the prologue, a scheduler-warp or
        # grouped persistent builder without role waits, a root-body
        # load ahead of the K loop) it gets this wait at the top of the
        # body instead. Its releases all follow either wait.
        from ..pdl_coverage import global_names
        from ..pdl_coverage import waits_cover_global_reads

        return not waits_cover_global_reads([*fn.preamble, *fn.body], global_names(fn))
    if any(
        plan.get("use_pdl") for plan in cute_codegen_state(fn.codegen).wrapper_plans
    ):
        return False
    return not any(
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr
        in ("griddepcontrol_wait", "griddepcontrol_launch_dependents")
        for stmt in [*fn.preamble, *fn.body]
        for node in ast.walk(stmt)
    )
