"""Where a ``cute_pdl`` kernel releases its own dependents.

``cute_pdl_release`` names the placement of ``griddepcontrol_launch_dependents``
in a kernel launched as a programmatic dependent (``cute_pdl``): ``entry``
right after the kernel's own wait, ``exit`` after the body's last statement,
``none`` leaves the implicit trigger at grid completion, ``last_wave``
releases at entry in the CTAs of the launch's last wave only (the CTAs whose
dispatch-order index is within the resident capacity of the grid's end;
every earlier CTA counts as released when it exits, so the dependents launch
as the last wave starts and never hold slots the earlier waves need; a grid
that fits in one wave releases at plain entry), and ``auto`` (the default)
picks ``entry`` while the launch grid is known to fit in one wave of
resident CTAs and ``last_wave`` past it or when the host sizes the grid at
runtime (``passes.pdl._implicit_pdl_release``); a paired attention launch
of one unit per CTA on a static grid keeps ``entry`` past one wave, where
each CTA holds an SM for its whole life and the last wave's guard would
only wait for the first CTAs in particular
(``passes.pdl._entry_release_past_one_wave``).  ``launch`` releases
right ahead of the kernel's own wait, so the dependents launch once this
grid's CTAs are all resident, even while its own primary still runs: a
small kernel between two large ones then lets the next large kernel's
launch and prologue overlap the first one's last wave, which ``entry``
holds back until that kernel completes.  On a chain of small kernels that
all release that way the dependents' dependents launch too, a cascade of
parked CTAs (32 back-to-back row-max folds of 64 CTAs on a GB300: 3.13 us a
call against 2.37 with ``entry``), so no default takes it.  It is a
generic-path placement (``passes.pdl._pdl_release_placement``; the paged
attention schedule takes ``entry`` for it, the tcgen05 entry-wait path
too).  The placement follows the grid, so the search leaves it at
``auto`` (the proved paired kernel aside, below) except where its
benchmark sees what ``launch`` changes, the next kernel's launch: a search
timed in back-to-back cycles behind the kernel its sequence runs before
it samples ``launch`` too (``search_surface.pdl_fields``); the explicit
values serve pins, seeds and users. Proved paired capture overlap can request
``loader_tail``: while the launch is known to fit in one wave the audited
loader releases four logical pages before its end, with an unconditional
release after the loop for short/empty ranges
(``cute_mma_dag_release_lead`` names another lead than four pages, which a
search samples where it samples this policy); past one wave, or when the
host sizes the grid at runtime, a tail release would only hold the
dependents back until the last wave's loaders finish, and the placement is
the automatic one: the entry of every CTA for that kernel's one unit per
CTA on a static grid, the last wave's guard on a grid the host sizes at
runtime (``passes.pdl.loader_tail_release_applies``).
Its dependency waits and capture-storage proof are unchanged. A proved
single-root paired kernel whose config names none of the dependent-launch
options gets that guarded overlap with the ``loader_tail`` release
(``CUTE_PDL_CAPTURE_DEFAULT``), and the compiler's paired seeds carry it
too. An ``autotune_config_overrides`` entry that contradicts the policy
declines it for a seed as for a config, and an entry for one of the policy's
own options likewise for a config the kernel selects without a search (a
cached result, the default of a kernel that does not autotune).
A search that times eager launches cannot observe the overlap and samples
neither it nor a non-``auto`` release.
A search whose benchmark times back-to-back captured launches (rotating
input banks, ``search_surface.pdl_fields``) samples the overlap and both
releases. In every other search each paired config carries the default
policy, whatever a user seed or a cached config names.
The tcgen05 GEMM kernels, whose lowering waits in
its warp roles and releases after the MMA warp's last MMA, take the same
placements: ``entry`` and ``last_wave`` add the (guarded) release right
after each of those waits, ``exit`` and ``none`` keep the late release
alone, and ``launch`` adds the release as ``entry`` does
(``passes.pdl._tcgen05_early_pdl_release``). One whose CTA allocates TMEM
more than once releases behind the last allocation only, on every
placement. On direct-multicast CLC
kernels (``clc_direct_multicast``), ``auto`` instead places one release
right after the TMA-load ``while`` loop exits (once ``try_cancel`` has
drained pending clusters) beside the MMA exit release so the dependent
grid does not race CLC cancellation at entry, while explicit ``entry``,
``exit``, and ``none`` keep their usual meanings.  The choices live
here, a leaf module, because both the config spec (the fragment and
normalization) and the device-function codegen read them.

``cute_pdl_spread`` (a boolean, off by default) keeps the CTAs of a
programmatic dependent from packing: the dependent grid launches while its
primary still runs, and the hardware dispatches its CTAs onto whatever SMs
have room at that moment.  When the primary's CTAs leave no room beside
them (a 164 KB operand ring in a 196 KB carveout leaves no 26 KB slot) every
CTA of a small dependent lands on the few SMs the primary left idle, six or
seven to an SM, and runs there when the primary completes instead of
spreading over the SMs it vacates (vanilla linear attention forward, chunk
state kernel of 128 one-warp CTAs behind the 128-CTA output kernel: 7.45 us
per call packed, 4.1 spread).  The knob pads the kernel's shared memory
(``spread_pad_bytes``) so that at most ``ceil(CTAs / SMs)`` of its CTAs fit
on one SM, its density on an idle device, which an early launch then cannot
exceed: the CTAs beyond the idle SMs wait for the primary's to retire and
take their SMs one each.  The pad is one more static allocation of the
kernel body kept live by ``_helion_pdl_spread_keep`` (the DSL drops a dead
one), sized against what the body allocates as ``smem_footprint`` bounds
it: its own allocations and the buffers of the shared-memory reduces it
calls (``spread_pad_bytes`` says which bound).  Other device helpers that
allocate on their own are not seen; they only raise the total, and the
slack each CTA keeps covers small ones.  A pad also settles the release
placement where the launch alone proves that the padded grid is resident at
once (``padded_grid_is_resident``): such a kernel releases at plain entry
whatever occupancy its config asks ptxas for
(``passes.pdl.insert_spread_pad``).
"""

from __future__ import annotations

import ast
from types import MappingProxyType
from typing import TYPE_CHECKING

from ..zero_fill_kernels import ZERO_FILL_KERNEL_PREFIX
from ..zero_fill_kernels import helper_kernel_names
from .paged_attention_registers import SETMAXNREG_MAX
from .paged_attention_registers import SM_REGISTERS
from .paged_attention_registers import THREADS_PER_WARP
from .target_facts import DEFAULT_MAX_SMEM_PER_BLOCK

if TYPE_CHECKING:
    from collections.abc import Sequence

    from ...autotuner.config_spec import ConfigSpec

CUTE_PDL_RELEASE_CHOICES: tuple[str, ...] = (
    "auto",
    "entry",
    "none",
    "exit",
    "last_wave",
    "loader_tail",
    "launch",
)
CUTE_PDL_RELEASE_DEFAULT = CUTE_PDL_RELEASE_CHOICES[0]
# The releases a launch with the capture contract can use.  ``last_wave`` is
# among them as the explicit name of the last wave's guard.  Past one wave
# ``auto`` and the ``loader_tail`` fallback resolve to ``entry`` for the
# paired schedule's one unit per CTA on a static grid, so only a config
# that names ``last_wave`` gets the guard there, and nothing samples it.
CUTE_PDL_CAPTURE_RELEASE_CHOICES: tuple[str, ...] = (
    CUTE_PDL_RELEASE_DEFAULT,
    "entry",
    "loader_tail",
    "last_wave",
)
CUTE_PDL_CAPTURE_OVERLAP_KEY = "cute_pdl_capture_overlap"
# The dependent-launch policy of a proved single-root paired attention kernel
# whose config names none of ``cute_pdl``, capture overlap, the release and
# spread padding: launched as a dependent, reading inputs ahead of a
# predecessor the capture guard proved harmless (an unproved or eager launch
# keeps the entry wait), and releasing its own dependents when its loader has
# the release's lead in pages left (four, or the config's
# ``cute_mma_dag_release_lead``) on a one-wave launch, from every CTA's entry
# past it.
CUTE_PDL_CAPTURE_DEFAULT = MappingProxyType(
    {
        "cute_pdl": True,
        CUTE_PDL_CAPTURE_OVERLAP_KEY: True,
        "cute_pdl_release": "loader_tail",
    }
)


def capture_policy_available(config_spec: ConfigSpec) -> bool:
    """Whether the kernel's paired schedule takes that policy: the kernel has
    the capture-time dependency proof (a single native paired-attention
    root) and no explicit dependent-launch markers, which would own the
    wait and the release.

    The one statement of that condition: every rule about the policy asks
    it, so normalization, the paired seeds and the search cannot drift
    apart."""
    return (
        config_spec.cute_pdl_capture_overlap_available
        and not config_spec.has_explicit_pdl
    )


# The hardware limits every target with ``griddepcontrol`` (sm_90 and up)
# shares: resident CTAs per SM and, when the device cannot be queried, the
# resident threads per SM (H100, B200).
MAX_RESIDENT_CTAS_PER_SM = 32
DEFAULT_RESIDENT_THREADS_PER_SM = 2048


def resident_ctas_per_sm(
    threads_per_cta: int | None,
    min_blocks_hint: int,
    *,
    max_threads_per_sm: int = DEFAULT_RESIDENT_THREADS_PER_SM,
) -> int:
    """How many CTAs of the launch an SM holds at once, as far as codegen can
    tell.

    The thread limit (``max_threads_per_sm // threads_per_cta``, at most
    ``MAX_RESIDENT_CTAS_PER_SM``) is a hard ceiling.  ``cute_min_blocks_per_mp``,
    when set, is the occupancy the config asked ptxas for (it caps registers
    so that many CTAs fit): it is taken as the estimate, bounded by the
    thread limit, since the measured multi-wave regression (rope, 1024 CTAs
    at ``min_blocks`` 4 on 148 SMs) is one the thread limit alone would call
    one wave.  Without the hint the thread limit is the estimate; without the
    launch shape (an argument-sized axis) one CTA per SM is all that is
    known.
    """
    cap = MAX_RESIDENT_CTAS_PER_SM
    if threads_per_cta is not None and threads_per_cta > 0:
        cap = max(1, min(cap, max_threads_per_sm // threads_per_cta))
    if min_blocks_hint > 0:
        return max(1, min(min_blocks_hint, cap))
    if threads_per_cta is None or threads_per_cta <= 0:
        return 1
    return cap


# Every barrier a CTA can name (PTX ``bar.sync``: 0 through 15).
BARRIERS_PER_CTA = 16


def block_barriers_per_sm(capability: tuple[int, int] | None) -> int:
    """The block barriers of one SM in CUDA's occupancy model
    (``cuda_occupancy.h`` of CUDA 13.0, ``cudaOccMaxBlocksPerSMBlockBarrierLimit``):
    64 on sm_90, sm_100 and sm_103 (twice the 32 CTAs the SM holds), 24 on
    sm_101, sm_110 and sm_120 (the 24 CTAs of those parts); 0 for a part the
    model does not list or an unknown one."""
    if capability is None:
        return 0
    major, minor = capability[:2]
    if (major, minor) in ((10, 1), (11, 0)) or major == 12:
        return 24
    if major in (9, 10, 11):
        return 64
    return 0


def padded_grid_is_resident(
    ctas: int, num_sm: int, threads_per_cta: int, barriers_per_sm: int
) -> bool:
    """Whether a static grid that ``cute_pdl_spread`` pads is resident at
    once whatever code its CTAs run, by the limits of CUDA's occupancy
    model that a launch without tensor memory meets.

    The pad admits ``ceil(ctas / num_sm)`` CTAs per SM by shared memory, the
    density an idle device spreads the grid at (its premise, and this
    function's: ``smem_footprint`` sees the body's allocations up to the
    slack each CTA keeps).  That many are resident when the SM's registers
    and block barriers hold them, and the launch alone bounds both: a
    thread owns at most ``SETMAXNREG_MAX`` of the SM's ``SM_REGISTERS``
    registers, so eight warps of any code fit, which is also inside every
    thread and CTA limit; and a CTA names at most ``BARRIERS_PER_CTA`` of
    the SM's ``barriers_per_sm`` barriers (``block_barriers_per_sm``).
    ``cute_min_blocks_per_mp`` does not enter: it is a floor on what ptxas
    leaves room for, and a floor below the pad's density says nothing about
    the density the kernel runs at.  Tensor memory is the caller's to rule
    out (``passes.pdl._padded_grid_is_resident``).  A grid past these
    bounds may be resident at once too; nothing here proves it, and it
    keeps the estimate of ``resident_ctas_per_sm``.
    """
    if ctas <= 0 or num_sm <= 0 or threads_per_cta <= 0:
        return False
    density = -(-ctas // num_sm)
    warps = -(-threads_per_cta // THREADS_PER_WARP)
    resident_warps = SM_REGISTERS // (SETMAXNREG_MAX * THREADS_PER_WARP)
    return (
        density * warps <= resident_warps
        and density * BARRIERS_PER_CTA <= barriers_per_sm
    )


def last_wave_guard(statements: Sequence[ast.AST]) -> ast.If | None:
    """The guard among ``statements`` when they are exactly what
    ``cute_pdl_release: last_wave`` renders
    (``passes.pdl._last_wave_release``): the CTA's index assigned to a
    ``pdl_cta`` name, then an ``if`` that compares that name with ``>=``,
    whose body is the release alone and whose else branch is a lone
    ``pass``.  A kernel's own statements keep the user's names, so a pass
    that rewrites the guard asks for all of it."""
    if len(statements) != 2:
        return None
    index, guard = statements
    if not (
        isinstance(index, ast.Assign)
        and len(index.targets) == 1
        and isinstance(index.targets[0], ast.Name)
        and index.targets[0].id.startswith("pdl_cta")
        and isinstance(guard, ast.If)
    ):
        return None
    test = guard.test
    if not (
        isinstance(test, ast.Compare)
        and isinstance(test.left, ast.Name)
        and test.left.id == index.targets[0].id
        and len(test.ops) == 1
        and isinstance(test.ops[0], ast.GtE)
        and len(guard.body) == 1
        and is_release(guard.body[0])
        and len(guard.orelse) == 1
        and isinstance(guard.orelse[0], ast.Pass)
    ):
        return None
    return guard


CUTE_PDL_SPREAD_KEY = "cute_pdl_spread"
# ``cute_pdl_defer_wait``: the wait of a ``cute_pdl`` kernel deferred to its
# first written tensor where a captured launch proves that safe
# (``pdl_defer_wait``).
CUTE_PDL_DEFER_WAIT_KEY = "cute_pdl_defer_wait"
# ``cute_pdl_detach``: a captured launch of such a kernel leaves, in the
# graph, the launches ahead of it that it is independent of
# (``pdl_defer_wait``: the contract's ``detach``).
CUTE_PDL_DETACH_KEY = "cute_pdl_detach"
# Shared memory per SM of the sm_90 / sm_100 parts (228 KiB), the default
# when the device cannot be queried, and the slice of an SM's shared memory
# the system reserves for every resident CTA.
DEFAULT_SMEM_PER_SM = 233472
SMEM_RESERVED_PER_CTA = 1024
# Shared allocations are laid out in 128-byte units, and every resident CTA
# of a padded kernel keeps one 1 KB unit of slack beyond its footprint and
# the alignment padding ahead of the body's allocations: the pad's own
# alignment and the allocations of the device helpers ``smem_footprint``
# does not model must not cost a resident CTA at the density the pad targets.
SMEM_ALLOCATION_UNIT = 128
SPREAD_SLACK_PER_CTA = 1024
# The pad allocation's variable and the helper that keeps it live.
SPREAD_PAD_NAME = "pdl_spread_pad"
SPREAD_KEEP_HELPER = "_helion_pdl_spread_keep"


def spread_pad_bytes(
    ctas: int,
    num_sm: int,
    own_low: int,
    own_high: int,
    *,
    own_padding: int = 0,
    smem_per_sm: int = DEFAULT_SMEM_PER_SM,
    max_smem_per_block: int = DEFAULT_MAX_SMEM_PER_BLOCK,
) -> int | None:
    """The shared memory to add to a kernel whose body keeps between
    ``own_low`` and ``own_high`` bytes (``smem_footprint``'s bounds, the
    buffers of the reduce helpers it calls included; the compiler may drop
    what the lower bound leaves out) so that at most ``ceil(ctas / num_sm)``
    of its CTAs are resident per SM, or ``None`` when its own allocation
    already enforces that density or no pad within the per-block maximum can.

    The footprint is the smallest one at which ``cap + 1`` CTAs no longer fit
    in an SM's shared memory, each CTA counting its system-reserved slice:
    ``(cap + 1) * (footprint + reserved) > smem_per_sm``.  With one CTA per
    SM the pad is the footprint less ``own_low``: the padded kernel reaches
    the footprint even when the compiler drops every allocation the lower
    bound leaves out.  When those allocations are live it overshoots the
    footprint by them, which costs L1 carve-out and room for a dependent
    launch's early CTAs, though no resident CTA of its own (``own_low``
    leaves out whatever the walk cannot show the compiler keeps on every
    block, ``smem_footprint``).  With more CTAs per SM a pad that large
    would cost resident CTAs when those allocations are live, so the pad is
    the footprint less ``own_high``, and a kernel whose compiler drops
    allocations stays below the footprint, with more CTAs per SM.

    The pad is declined unless ``cap`` CTAs fit with ``SPREAD_SLACK_PER_CTA``
    to spare each, laid out with the alignment padding ahead of the body's
    allocations (``own_padding``) and rounded up to the allocation unit
    (past a cap of 14 on a 228 KiB SM no footprint leaves that slack), and
    ``own_high`` plus the pad stays within the per-block maximum with the
    padding ahead of each (the pad's own ``SMEM_ALLOCATION_UNIT`` alignment
    included).  The allocations ``own_high`` leaves out (helpers
    ``smem_footprint`` does not model) only raise the total.
    """
    if ctas <= 0 or num_sm <= 0 or not 0 <= own_low <= own_high:
        return None
    cap = -(-ctas // num_sm)
    footprint = smem_per_sm // (cap + 1) - SMEM_RESERVED_PER_CTA + 1
    own = own_low if cap == 1 else own_high
    if footprint <= own or footprint > max_smem_per_block:
        return None
    allocated = (
        -(-(footprint + own_padding) // SMEM_ALLOCATION_UNIT) * SMEM_ALLOCATION_UNIT
    )
    if cap * (allocated + SMEM_RESERVED_PER_CTA + SPREAD_SLACK_PER_CTA) > smem_per_sm:
        return None
    pad = footprint - own
    if own_high + own_padding + pad + SMEM_ALLOCATION_UNIT - 1 > max_smem_per_block:
        return None
    return pad


_WAIT_CALL = "cute.arch.griddepcontrol_wait()"
# ``<kernel>.<attribute> = {...}``: the contract of a kernel with a deferred
# dependency wait (``pdl_defer_wait``), which the launcher reads
# (``helion.runtime.cute.capture_pdl_launch``, which names it again: the
# runtime does not import the compiler).
DEFER_WAIT_ATTRIBUTE = "_helion_cute_pdl_defer_wait"
_RELEASE_CALL = "cute.arch.griddepcontrol_launch_dependents()"


def _is_bare_call(node: ast.AST, dotted_name: str) -> bool:
    """``node`` is the expression statement ``dotted_name()`` (no arguments)."""
    if not isinstance(node, ast.Expr) or not isinstance(node.value, ast.Call):
        return False
    call = node.value
    if call.args or call.keywords:
        return False
    parts: list[str] = []
    func: ast.expr = call.func
    while isinstance(func, ast.Attribute):
        parts.append(func.attr)
        func = func.value
    if not isinstance(func, ast.Name):
        return False
    parts.append(func.id)
    return ".".join(reversed(parts)) == dotted_name


def _is_wait(node: ast.AST) -> bool:
    return _is_bare_call(node, "cute.arch.griddepcontrol_wait")


def is_release(node: ast.AST) -> bool:
    return _is_bare_call(node, "cute.arch.griddepcontrol_launch_dependents")


def device_kernels(module: ast.Module) -> list[ast.FunctionDef]:
    """The kernels proper among the ``cute.kernel`` functions of a generated
    module: all but the helper kernels -- the fill kernels that host zero
    fills launch as and the staging copies of unaligned operands -- which
    always wait and release at entry and say nothing about the release of
    the kernel they run for.

    A function ``<name>`` of the module has the kernel proper
    ``_helion_<name>``, and its helper kernels are the ones the code
    generator's own rule names for it (``helper_kernel_names``). A kernel
    named ``zero_fill_demo`` therefore keeps its kernel proper, whose name
    begins with the fill kernels' prefix, beside its fill kernels. The
    split-K workspace names the fill kernel of its atomic epilogue itself,
    under the same prefix, in a module whose producer is a kernel of another
    module (``split_k_workspace_codegen``): a kernel under the prefix that
    is no function's kernel proper is a fill kernel as well."""
    kernels = [
        node
        for node in module.body
        if isinstance(node, ast.FunctionDef)
        and any(ast.unparse(d) == "cute.kernel" for d in node.decorator_list)
    ]
    names = dict.fromkeys(kernel.name for kernel in kernels)
    functions = [
        node.name
        for node in module.body
        if isinstance(node, ast.FunctionDef) and node.name not in names
    ]
    proper = {f"_helion_{function}" for function in functions}
    helpers = {
        name for function in functions for name in helper_kernel_names(names, function)
    }
    return [
        kernel
        for kernel in kernels
        if kernel.name not in helpers
        and (
            kernel.name in proper or not kernel.name.startswith(ZERO_FILL_KERNEL_PREFIX)
        )
    ]


def _capture_wait_params(module: ast.Module) -> dict[str, str] | None:
    """The wait-mode parameter of every kernel of ``module`` whose wrapper
    plan carries the audited paired capture contract, or that carries the
    contract of a deferred dependency wait (``cute_pdl_defer_wait``,
    ``DEFER_WAIT_ATTRIBUTE``), by kernel name; ``None``
    when a plan launches with ``use_pdl`` (a family that owns its dependent
    launch)."""
    capture_waits: dict[str, str] = {}
    for node in module.body:
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Attribute)
            and node.targets[0].attr == DEFER_WAIT_ATTRIBUTE
            and isinstance(node.targets[0].value, ast.Name)
        ):
            try:
                contract = ast.literal_eval(node.value)
            except (ValueError, TypeError):
                continue
            mode = contract.get("mode_param") if isinstance(contract, dict) else None
            if isinstance(mode, str):
                capture_waits[node.targets[0].value.id] = mode
            continue
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Attribute)
            and node.targets[0].attr == "_helion_cute_wrapper_plans"
        ):
            if "'use_pdl': True" in ast.unparse(node.value):
                return None
            if not isinstance(node.targets[0].value, ast.Name):
                continue
            try:
                plans = ast.literal_eval(node.value)
            except (ValueError, TypeError):
                continue
            if not isinstance(plans, list):
                continue
            for plan in plans:
                if (
                    isinstance(plan, dict)
                    and plan.get("kind") == "helion_paged_attention"
                    and plan.get("capture_pdl_contract") == "paired-output-stores-v1"
                    and isinstance(mode := plan.get("capture_pdl_mode_param"), str)
                ):
                    capture_waits[node.targets[0].value.id] = mode
    return capture_waits


def loader_tail_release_rendered(source: str) -> bool:
    """Whether the generated module ``source`` renders the paired attention
    body's own early release (``cute_pdl_release: loader_tail`` on a launch
    known to fit one wave): the audited capture kernel, whose entry wait is
    the contract's conditional one, calls its body with
    ``capture_release_tail=True`` and the contract's wait-mode parameter.

    That body releases the kernel's dependents when its loader has the
    release's lead in pages left (``cute_mma_dag_release_lead``, one of
    ``cute_mma_dag.MMA_DAG_RELEASE_LEAD_CHOICES``), later than the generic
    entry release and well before the grid completes; like the generic
    release it is invisible to the kernel's isolated eager timing
    (``CuteBackend.finalist_preference``).
    Past one wave the same config renders the generic release instead
    (``generic_release_rendered``): at the entry of every CTA for this
    kernel's one unit per CTA on a static grid, under the last wave's guard
    on a grid the host sizes at runtime
    (``passes.pdl._implicit_pdl_release``)."""
    try:
        module = ast.parse(source)
    except SyntaxError:
        return False
    capture_waits = _capture_wait_params(module)
    if not capture_waits:
        return False
    for kernel in device_kernels(module):
        mode = capture_waits.get(kernel.name)
        if mode is None or not any(
            _is_capture_wait(statement, mode) for statement in kernel.body
        ):
            continue
        for node in ast.walk(kernel):
            if not isinstance(node, ast.Call):
                continue
            keywords = {keyword.arg: keyword.value for keyword in node.keywords}
            tail = keywords.get("capture_release_tail")
            wait_mode = keywords.get("capture_pdl_wait_mode")
            if (
                isinstance(tail, ast.Constant)
                and tail.value is True
                and isinstance(wait_mode, ast.Name)
                and wait_mode.id == mode
            ):
                return True
    return False


def generic_release_rendered(source: str) -> bool:
    """Whether the generated module ``source`` renders the generic early
    release of ``cute_pdl_release`` (``entry``, ``last_wave``'s guard, or
    ``launch``).

    The generic path places its release as a top-level statement of the
    kernel body right after the top-level ``griddepcontrol_wait`` (``entry``;
    ``last_wave`` puts the CTA index assignment and the guard whose only
    statement is the release there), or right before it (``launch``, below
    any allocation the passes hoist above both).  The families that own their dependent
    launch (tcgen05, warp-MMA, collective, block-scaled) release under their
    own role predicates or after their last MMA, and a kernel on the generic
    path with ``none`` or ``exit`` releases nowhere early.  A tcgen05 kernel
    (its wrapper plan launches with ``use_pdl``) also releases right after
    each of its waits under ``entry``, the entry wait included, but stays
    outside this preference: its back-to-back timing in the autotuner sees
    the knob directly, and ranking its structurally different finalists by
    the release once picked a CLC-persistent kernel 7% behind in the
    catalogue's regime.  The autotuner's final selection asks this of a
    finalist's rendered source (``CuteBackend.finalist_preference``).
    The audited capture wrapper's conditional EARLY wait has the same entry
    release ordering; its metadata identifies the exact mode parameter.
    """
    try:
        module = ast.parse(source)
    except SyntaxError:
        return False
    capture_waits = _capture_wait_params(module)
    if capture_waits is None:
        return False
    for kernel in device_kernels(module):
        waits = [
            i
            for i, statement in enumerate(kernel.body)
            if _is_wait(statement)
            or _is_capture_wait(statement, capture_waits.get(kernel.name))
        ]
        if not waits:
            continue
        index = waits[0]
        if index > 0:
            # ``launch``'s release right ahead of the wait, or the late wait
            # behind this kernel's fill kernels: the entry release (plain, or
            # ``last_wave``'s CTA index and guard) leads the body, the wait
            # precedes the first touch of a filled tensor.
            leading = kernel.body[:2]
            if is_release(kernel.body[0]) or is_release(kernel.body[index - 1]):
                return True
            if (
                len(leading) == 2
                and isinstance(leading[0], ast.Assign)
                and len(leading[0].targets) == 1
                and isinstance(leading[0].targets[0], ast.Name)
                and leading[0].targets[0].id.startswith("pdl_cta")
                and isinstance(leading[1], ast.If)
                and len(leading[1].body) == 1
                and is_release(leading[1].body[0])
            ):
                return True
        following = kernel.body[index + 1 : index + 3]
        if not following:
            continue
        if is_release(following[0]):
            return True
        first = following[0]
        if (
            len(following) == 2
            and isinstance(first, ast.Assign)
            and len(first.targets) == 1
            and isinstance(first.targets[0], ast.Name)
            and first.targets[0].id.startswith("pdl_cta")
            and isinstance(following[1], ast.If)
            and len(following[1].body) == 1
            and is_release(following[1].body[0])
        ):
            return True
    return False


def _is_capture_wait(statement: ast.stmt, mode: str | None) -> bool:
    """Recognize only the audited wrapper's EARLY branch, not arbitrary waits."""
    return (
        mode is not None
        and isinstance(statement, ast.If)
        and not statement.orelse
        and len(statement.body) == 1
        and _is_wait(statement.body[0])
        and isinstance(statement.test, ast.Compare)
        and isinstance(statement.test.left, ast.Name)
        and statement.test.left.id == mode
        and len(statement.test.ops) == 1
        and isinstance(statement.test.ops[0], ast.Eq)
        and len(statement.test.comparators) == 1
        and isinstance(statement.test.comparators[0], ast.Constant)
        and type(statement.test.comparators[0].value) is int
        and statement.test.comparators[0].value == 0
    )


def spread_rendered(source: str) -> bool:
    """Whether the generated module ``source`` pads a kernel's shared memory
    for ``cute_pdl_spread`` (a kernel body that keeps a pad allocation live
    through ``_helion_pdl_spread_keep``); the knob is inert, and the module
    free of the pad, when the kernel's own allocation already holds its CTAs
    to one wave's density or the grid is sized at runtime."""
    try:
        module = ast.parse(source)
    except SyntaxError:
        return False
    for node in ast.walk(module):
        if (
            isinstance(node, ast.FunctionDef)
            and any(ast.unparse(d) == "cute.kernel" for d in node.decorator_list)
            and any(
                isinstance(call, ast.Call)
                and isinstance(call.func, ast.Name)
                and call.func.id == SPREAD_KEEP_HELPER
                for statement in node.body
                for call in ast.walk(statement)
            )
        ):
            return True
    return False
