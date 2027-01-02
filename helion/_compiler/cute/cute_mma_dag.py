"""The ``cute_mma_dag`` lowering: a warp-level MMA dataflow owner for root tiles.

``cute_mma_dag="warp"`` replaces the SIMT body of a root tile whose device
loop is a dataflow of ``hl.dot`` calls over fp32 ``Frag`` accumulators -- a
*serial state recurrence* ``carry = dot(A_i, B_i, acc=rescale(carry))`` with
per-iteration stores of the carry, or a K-tile loop accumulating several
fragments that an epilogue of further dots (fragments as operands, masks,
rescales) and stores consumes -- by one CTA of ``cute_mma_dag_warps`` warps
that keeps the fragments in ``mma.sync`` C layout, stages the per-iteration
operand tiles into XOR-swizzled shared memory (``cp.async`` for provably
aligned direct loads, cooperative packet passes otherwise) and runs
``ldmatrix`` + ``mma.sync.m16n8k16`` over the static K extents.  The delta-rule
state kernels add fragments as operands inside the loop (the carry cast to
bf16 as a B operand of the
same iteration that accumulates into it), *derived* fragments (pointwise
values over several fragments and tiles loaded at the fragment coordinates:
``vnew = u - dot``, ``dS = dS - dot``), mid-iteration stores of derived
values and the orientation rule (a no-acc dot consumed only transposed is
emitted transposed, so its mask relabels by coordinates and no exchange is
needed).  Later increments (Frag reductions, tf32) extend the typed IR below
rather than rewrite it.  A root tile without any device loop -- one
``torch.matmul`` / ``hl.dot`` over tiles staged once per CTA and a fused
epilogue of pointwise values, reductions and stores (an indexer's
``relu(q @ k^T) * w`` summed over the heads) -- is the same program with an
empty loop list: the warp emitter renders its root region alone.

A GEMM over a whole ``:`` axis with a row epilogue (``acc = torch.addmm(acc,
x[tile_m, tile_k], y[tile_k, :])`` in a K loop, then ``acc - acc.sum(-1,
keepdim=True) / n`` and a store of the whole row) is the same IR: the
``addmm`` is a dot accumulating into the carry, the ``keepdim`` sums are
row ``Vec`` values, and a fragment chain may read a vector of the program
(``check_vecs``: the emitters read the register of the element's row or
column, or relay the vector through the scratch).  The ``:`` axis
is an ``rdim`` fragment axis the ``cute_mma_dag_cluster`` knob splits over
a thread-block cluster (``cluster_split_axis`` / ``apply_mma_dag_cluster``:
each CTA owns ``extent // cluster`` of its columns and a row sum along it
adds the peers' partials through distributed shared memory).

The module is split in three layers:

* the *typed IR* (:class:`MmaDagProgram`): value kinds ``Scalar`` (uniform
  0-d), ``Vec`` (1-D along the M, N or K role), ``Smem`` operand tiles
  (:class:`OperandTile`) and the ``Frag`` carry, built from the FX graphs by
  :func:`match_mma_dag` without looking at any config (the autotuner heuristic
  runs it on ``device_ir`` to decide admission);
* the *planner* (:func:`plan_mma_dag`): per config, assigns the warp layouts
  (M-split-first or N-split-first per fragment shape, chosen to feed as many
  fragment operands from registers as possible), checks the register /
  shared-memory budgets and the operand routes and records a
  :class:`MmaDagPlan` on ``cute_state``;
* the *emitter* (``cute_mma_dag_codegen.py``): renders the device body as
  source text from the plan, like ``cute_warp_mma_gemm.py`` does.

Admission fails closed: anything the matcher does not understand is "not
mine" (the existing lowering runs unchanged and the knobs never appear); a
config that selects the mode on an admitted kernel but cannot run it raises
``BackendUnsupported`` / ``InvalidConfig``, never a silent SIMT fallback.
"""

from __future__ import annotations

import contextlib
import dataclasses
import functools
import itertools
import math
import operator
import sys
from typing import TYPE_CHECKING
from typing import Any
from typing import Literal
from typing import NamedTuple
from typing import cast

import sympy
import torch
from torch.multiprocessing.reductions import StorageWeakRef

from ... import exc
from ...language._gelu_tanh_approx import _gelu_erf
from ...language._gelu_tanh_approx import _gelu_tanh_approx
from ..compile_environment import CompileEnvironment
from ..compile_environment import FixedBlockSizeSource
from ..compile_environment import LoopSpecBlockSizeSource
from . import target_facts
from .cache_hint_forms import STAGED_LOAD_L2_HINTS as MMA_DAG_L2_HINTS
from .cute_warp_mma_gemm import warp_mma_warp_layout
from .fx_matcher import _is_call
from .paged_attention_page_order import MMA_DAG_CLIPPED_PAGE_LEAD_CHOICES
from .paged_attention_page_order import MMA_DAG_CLIPPED_PAGE_LEAD_DEFAULT
from .paged_attention_page_order import MMA_DAG_CLIPPED_PAGE_LEAD_KEY
from .paged_attention_page_order import MMA_DAG_PAGE_ORDER_BUCKETED
from .paged_attention_page_order import MMA_DAG_PAGE_ORDER_KEY
from .paged_attention_page_order import MMA_DAG_PAGE_ORDER_REVERSED
from .paged_attention_page_order import MMA_DAG_PAGE_ORDER_SOURCE
from .paged_attention_prefetch import BOUNDARY_PREFETCH_RANGE_AHEAD_DISTANCES
from .paged_attention_prefetch import BOUNDARY_PREFETCH_SIBLING
from .paged_attention_registers import MMA_DAG_REGISTER_QUOTAS_CHOICES
from .paged_attention_registers import MMA_DAG_REGISTER_QUOTAS_DEFAULT
from .paged_attention_registers import MMA_DAG_REGISTER_QUOTAS_KEY
from .paged_attention_release import MMA_DAG_RELEASE_LEAD_DEFAULT
from .paged_attention_shared_memory import MMA_DAG_PARTITION_LOOK_CHOICES
from .paged_attention_shared_memory import MMA_DAG_PARTITION_LOOK_GROUP
from .paged_attention_shared_memory import MMA_DAG_PARTITION_LOOK_KEY
from .paged_attention_shared_memory import MMA_DAG_VALUE_RING_CHOICES
from .paged_attention_shared_memory import MMA_DAG_VALUE_RING_KEY
from .paged_attention_shared_memory import MMA_DAG_VALUE_RING_TILES_CHOICES
from .paged_attention_shared_memory import MMA_DAG_VALUE_RING_TILES_KEY
from .paged_attention_shared_memory import PAIRED_DEFAULT_VALUE_RING
from .paged_attention_shared_memory import ValueRing
from .paged_attention_shared_memory import ValueRingTiles
from .paged_attention_shared_memory import partition_look_reason
from .paged_attention_shared_memory import value_ring_reason

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Collection
    from collections.abc import Iterable
    from collections.abc import Mapping
    from collections.abc import Sequence
    from typing_extensions import Self

    from torch.fx.node import Node

    from ...autotuner.config_fragment import ConfigSpecFragment
    from ...runtime.config import Config
    from ..compile_environment import ConfigValueExpression
    from ..device_ir import GraphInfo
    from .analysis.separable_index_map import SeparableIndexMap
    from .cute_mma_dag_tcgen05 import StreamedLoopFacts
    from .cute_mma_dag_tcgen05 import Tcgen05Facts
    from .cute_mma_dag_tcgen05 import Tcgen05Plan
    from .cute_mma_dag_tcgen05_vertical import Tcgen05VerticalChainPlan
    from .paged_attention_transport import PagedAttentionSchedule
    from .paged_attention_transport import PagedAttentionScheduleFacts

    Layouts = dict[tuple[int, int], tuple[int, int]]

MMA_DAG_KEY = "cute_mma_dag"
MMA_DAG_OFF = "off"
MMA_DAG_WARP = "warp"
# The TMEM-resident mode of the same owner (cute_mma_dag_tcgen05.py); it
# joins the knob's choices only where its facts admit it.
MMA_DAG_TCGEN05 = "tcgen05"
MMA_DAG_MODES: tuple[str, ...] = (MMA_DAG_OFF, MMA_DAG_WARP)
MMA_DAG_WARPS_KEY = "cute_mma_dag_warps"
MMA_DAG_WARP_CHOICES: tuple[int, ...] = (1, 2, 4, 8)
MMA_DAG_DEFAULT_WARPS = 4
MMA_DAG_STAGES_KEY = "cute_mma_dag_stages"
MMA_DAG_STAGE_CHOICES: tuple[int, ...] = (1, 2, 3, 4, 6, 8)
# Four stages hide the per-iteration load latency of the serial chain (s2
# fwd_h 64x64 x 8 warps: 4 stages 128 us, 2 stages 227 us, 1 stage 273 us);
# with one CTA per SM eight keep the ring full (fwd_h 132 us, bwd_dh 258
# against 263), so the seeds try eight first where the shared memory allows.
MMA_DAG_DEFAULT_STAGES = 4
MMA_DAG_SEED_STAGES: tuple[int, ...] = (8, 4, 2)
# Operand routes: ``direct`` (cp.async packets straight into the swizzled
# tile), ``inplace`` (cp.async of the raw tile, then each thread rewrites its
# own packets through the pointwise DAG after its wait) and ``sync`` (a
# cooperative pass of synchronous global loads for unaligned sources).
ROUTE_DIRECT = "direct"
ROUTE_INPLACE = "inplace"
# ``convert``: cp.async of a wider (fp32) source tile into a raw ring slot,
# then each thread rewrites its own packets into the 16-bit operand tile.
ROUTE_CONVERT = "convert"
ROUTE_SYNC = "sync"
MMA_DAG_STORE_KEY = "cute_mma_dag_store"
MMA_DAG_STORE_STAGED = "staged"
MMA_DAG_STORE_DIRECT = "direct"
MMA_DAG_STORE_TMA = "tma"
# ``staged`` writes the carry tile through a double-buffered shared tile as
# 16-byte packets (the mma.sync C layout alone stores eight scattered 16-byte
# row segments per warp instruction); ``direct`` stores the fragment pairs.
MMA_DAG_STORE_CHOICES: tuple[str, ...] = (MMA_DAG_STORE_STAGED, MMA_DAG_STORE_DIRECT)
# ``tma``: the staged 16-bit snapshots of the warp mode go out as one bulk
# tensor store per 128-byte slab from one thread instead of every thread's
# packets (``WarpMmaDagEmitter.plan_tma_stores``; a snapshot it does not
# admit, an fp32 one, the tensor-memory mode and a direct program keep the
# ``staged`` render).  Accepted by name, not in the search fragment until
# measured: ``MMA_DAG_STORE_ACCEPTED`` is what the planner and the config
# normalizer admit, ``MMA_DAG_STORE_CHOICES`` what the search draws from.
MMA_DAG_STORE_ACCEPTED: tuple[str, ...] = (*MMA_DAG_STORE_CHOICES, MMA_DAG_STORE_TMA)
MMA_DAG_EXCHANGE_KEY = "cute_mma_dag_exchange"
MMA_DAG_EXCHANGE_AUTO = "auto"
MMA_DAG_EXCHANGE_SMEM = "smem"
# ``auto`` feeds a fragment to a dot through registers where the warp layouts
# allow (the identity repack of a same-orientation A operand) and through a
# shared bf16 tile otherwise; ``smem`` always exchanges through shared memory
# (same numerics; the A/B lever for the register routes).  In the
# tensor-memory region programs ``auto`` has the tensor core read an fp32 A
# operand that is a plain fragment (a dot result or a carry) straight from
# its accumulator columns -- the same fp32 words the exchange tile would
# hold, truncated to tf32 by the MMA either way -- and an ``X @ X`` dot
# exchange one tile for both operands (the MN-major fp32 tile under the
# 32-byte-unit swizzle reads K-major as well); ``smem`` keeps every operand's
# own exchange tile.  gated wy at (8, 8, 1024, 64): the Neumann chain's
# shared stores fall from 64 to 32 KB an iteration and the w / u loops read
# T in place, 42.8 -> 36.8 us (B200, 1024 CTAs).
MMA_DAG_EXCHANGE_CHOICES: tuple[str, ...] = (
    MMA_DAG_EXCHANGE_AUTO,
    MMA_DAG_EXCHANGE_SMEM,
)
MMA_DAG_V_LAG_KEY = "cute_mma_dag_v_lag"
# The paired loader keeps the original K0,K1,V0,V1 order at zero. Positive
# values issue K(i) before V(i-lag), with a guarded bounded-head drain.
MMA_DAG_V_LAG_CHOICES: tuple[int, ...] = (0, 1, 2, 3)
# Paired non-MMA warps may suspend at barriers, leaving the issuer warps'
# latency-sensitive waits unchanged. Short and long pipelines can differ.
MMA_DAG_SLEEP_WAITS_KEY = "cute_mma_dag_sleep_waits"
# Retire the paired allocation after its last TMEM reads, before output stores.
MMA_DAG_EARLY_TMEM_RETIREMENT_KEY = "cute_mma_dag_early_tmem_retirement"
# Paired queries can use a proved rectangular TMA map or scalar shared stores.
MMA_DAG_QUERY_TMA_KEY = "cute_mma_dag_query_tma"
# Paired V transport can inspect proved scale metadata before fetching raw bytes.
MMA_DAG_VALUE_METADATA_SKIP_KEY = "cute_mma_dag_value_metadata_skip"
# Read immutable scale words while the prior shared-slot consumer is active.
MMA_DAG_VALUE_METADATA_READ_OVERLAP_KEY = "cute_mma_dag_value_metadata_read_overlap"
# ``serial`` prepares P after the prior PV; ``early`` prepares it in registers
# before that wait. ``early_tmem`` also keeps denominator partials in TMEM.
MMA_DAG_PROBABILITY_SCHEDULE_KEY = "cute_mma_dag_probability_schedule"
MMA_DAG_PROBABILITY_SCHEDULE_SERIAL = "serial"
MMA_DAG_PROBABILITY_SCHEDULE_EARLY = "early"
MMA_DAG_PROBABILITY_SCHEDULE_EARLY_TMEM = "early_tmem"
MMA_DAG_PROBABILITY_SCHEDULE_CHOICES: tuple[str, ...] = (
    MMA_DAG_PROBABILITY_SCHEDULE_SERIAL,
    MMA_DAG_PROBABILITY_SCHEDULE_EARLY,
    MMA_DAG_PROBABILITY_SCHEDULE_EARLY_TMEM,
)
# Paired fast-math loads may shift a boundary tile's TMA boxes past keys that
# no row of the tile sees, so the hardware fills them with zeros instead of
# fetching them from their own addresses: ``leading`` those before every
# row's window, ``trailing`` those after every row's causal bound, ``both``
# the larger of the two on each tile. Measured on the SDG eval kernel
# (B200), the leading clip made every sliding-window case faster and the
# trailing clip alone gained nothing.
MMA_DAG_KEY_CLIP_KEY = "cute_mma_dag_key_clip"
MMA_DAG_KEY_CLIP_OFF = "off"
MMA_DAG_KEY_CLIP_LEADING = "leading"
MMA_DAG_KEY_CLIP_TRAILING = "trailing"
MMA_DAG_KEY_CLIP_BOTH = "both"
# How the proved paired schedule divides its units (two adjacent leading
# items, one request with two heads) among CTAs. ``item`` launches one CTA
# per unit. ``whole`` launches ``min(units, SMs)`` persistent CTAs, each
# running a contiguous range of whole units as one page stream; its results
# are bit-identical to ``item``. ``balanced`` launches the same grid and
# gives every CTA an equal share of the pages: a unit that crosses a share
# boundary runs in parts, which the kernel merges. That reassociates the
# unit's sums, so it needs ``fast_math``; units that run in one CTA keep
# ``item``'s bits.
MMA_DAG_PARTITION_KEY = "cute_mma_dag_partition"
MMA_DAG_PARTITION_ITEM = "item"
MMA_DAG_PARTITION_WHOLE = "whole"
MMA_DAG_PARTITION_BALANCED = "balanced"
# A range skew of the balanced partition, in slots (pages): the CTAs' shares
# fall linearly from the mean plus the skew for the first CTA to the mean
# minus the skew for the last, so the CTAs of a launch end one after another
# instead of together and a dependent launch takes their SMs over gradually.
# Zero, the default, is equal shares. The device applies at most a
# thirty-second of the launch's mean share, whatever the lengths are.
MMA_DAG_PARTITION_SKEW_KEY = "cute_mma_dag_partition_skew"
MMA_DAG_PARTITION_SKEW_CHOICES: tuple[int, ...] = (0, 1, 2, 4, 8, 16)
# Boundary L2 prefetch of the paired schedule's ``item`` partition: how many
# K pages (both heads, with their scales) the idle control warp of a CTA
# requests into L2 for a unit that has not started. Zero, the default and
# the meaning of a missing key, is off and renders the kernel without it.
# A prefetch reads nothing back, so results are bit-identical with any
# value. It pays only where the requested pages are still in L2 when their
# unit loads them: back-to-back calls of equal-length requests that rotate
# over two or three inputs measured about 1 us less per call on a window of
# 17 pages; requests of unequal length kept little of that, and more inputs
# than L2 holds or units of hundreds of pages measured a loss. No default
# selects it; a search times it where its benchmark cycles input banks, on
# the grids that have a form
# (``paged_attention_prefetch.boundary_prefetch_form`` has the two forms
# and the grids past which they measured a loss).
MMA_DAG_BOUNDARY_PREFETCH_KEY = "cute_mma_dag_boundary_prefetch"
MMA_DAG_BOUNDARY_PREFETCH_CHOICES: tuple[int, ...] = (0, 8, 12, 4)
# The sibling prefetch of a cold launch: K pages the CTAs that would start on
# idle SMs request for the waiting units in a launch whose host installed no
# head start. On a grid of fewer units than SMs the sibling form serves only
# in a launch the capture guard overlapped with a launch of the same kernel
# that left SMs idle; every other launch (the first call of a sequence, a
# call behind another kernel, an eager call) has a head start of zero and
# requested nothing. With this option such a launch's first ``SMs - units``
# CTAs serve as they would overlapped, its first pages only. Zero, the
# default and the meaning of a missing key, is off and renders the kernel
# without it; results are bit-identical with any value.
#
# The requests of a cold launch do not help that launch: its waiting units
# start as its own SMs free up, long behind them. They help the next launch
# that reads the same pages, and only while those are still in L2.
# Measured (B200, the SDG eval harness, a 17-page window, 128 requests, us
# per call at three calls a sample against the same config without it):
# with the eval's three input banks, whose call sequence returns to a
# bank's pages three launches later, 2 pages took 0.23 to 0.38 off one
# case and 0.14 and 0.07 off two others (0.12 to 0.18 and 0.06 to 0.10
# together with the first tile's skipped rescale); with six banks it gained
# nothing (+0.04 +- 0.11 and +0.07 +- 0.02). On the harness's random data,
# measured with that skip, 0.04 to 0.16 off, and at twelve calls a sample
# between 0.07 more and 0.12 less. Deeper cold prefetches lost
# (7 pages +0.18, 12 pages +1.21). Where it does not pay it costs each
# serving CTA twelve page requests. No default selects it; a search samples
# it with the sibling prefetch it belongs to, where its benchmark cycles
# input banks.
MMA_DAG_BOUNDARY_PREFETCH_COLD_KEY = "cute_mma_dag_boundary_prefetch_cold"
MMA_DAG_BOUNDARY_PREFETCH_COLD_CHOICES: tuple[int, ...] = (0, 2)
# The range-ahead prefetch of the paired schedule's ``balanced`` partition,
# as a distance in CTAs: the spare control warp of CTA ``c`` requests the
# first three K pages and five V pages of the stream of CTA ``c + D`` at the
# CTA's start (``range_ahead`` in ``paged_attention_prefetch``, with the
# distances and what was measured). It has a key of its own beside the page
# counts of ``cute_mma_dag_boundary_prefetch``: those are pages of a unit on
# a grid of one unit per CTA, this is a CTA of a persistent launch, on a
# grid of more units than SMs, and a config has at most one of the two.
# Zero, the default and the meaning of a missing key, is off and renders the
# kernel without the role; results are bit-identical with any value. No
# default selects it; a search samples it where it samples the page counts,
# where its benchmark cycles input banks.
MMA_DAG_BOUNDARY_PREFETCH_AHEAD_KEY = "cute_mma_dag_boundary_prefetch_ahead"
MMA_DAG_BOUNDARY_PREFETCH_AHEAD_CHOICES: tuple[int, ...] = (
    0,
    *BOUNDARY_PREFETCH_RANGE_AHEAD_DISTANCES,
)
# The lead of the paired loader's tail release (``cute_pdl_release=
# "loader_tail"``), in pages: the loader releases the launch's dependents
# when its stream has that many pages left. Four, the default and the
# meaning of a missing key, is the lead the release has always had and
# renders the kernel without the option. The release moves no data, so
# results are bit-identical with any lead. The dependent launch follows the
# last CTA's release by several microseconds, so with four pages the next
# call of a long stream enters only as this one ends, and a longer lead lets
# its CTAs take the SMs as they free up; a short stream that releases that
# early holds its successor's CTAs resident beside its own instead. Measured
# on a B200 (SDG eval harness, two input banks, us per call against four
# pages): 16 pages took 1.0 and 0.8 on average, in two batches, off 128
# requests of 211 and 391 pages (none to 2.0 over twelve cases in the
# first; 2.05 less to 0.5 more in the second, one case slower), and added
# 2.0 to 3.4 to 128 requests of a 17-page window (8 pages up to 1.4) and
# 1.5 where random K and V bound the stream by the CTA and not by memory.
# No default selects it; like the release it belongs to, a search samples it
# only where its benchmark times back-to-back captured launches, and only
# in configs whose release is the loader's own
# (``paged_attention_release_lead_renders``).
MMA_DAG_RELEASE_LEAD_KEY = "cute_mma_dag_release_lead"
MMA_DAG_RELEASE_LEAD_CHOICES: tuple[int, ...] = (MMA_DAG_RELEASE_LEAD_DEFAULT, 8, 16)
MMA_DAG_PASS_WARPS_KEY = "cute_mma_dag_pass_warps"
MMA_DAG_PASS_WARPS_OFF = "off"
MMA_DAG_PASS_WARPS_ON = "on"
MMA_DAG_PASS_WARPS_MMA = "mma"
MMA_DAG_PASS_WARPS_ATTENTION = "attention"
MMA_DAG_PASS_WARPS_ATTENTION_SCOPED = "attention_scoped"
MMA_DAG_PASS_WARPS_ATTENTION_PAIRED = "attention_paired"
MMA_DAG_ATTENTION_PASS_WARPS: tuple[str, ...] = (
    MMA_DAG_PASS_WARPS_ATTENTION,
    MMA_DAG_PASS_WARPS_ATTENTION_SCOPED,
    MMA_DAG_PASS_WARPS_ATTENTION_PAIRED,
)
# tcgen05 at eight warps with loop operand passes: ``on`` has warps 4-7
# rewrite the operand tiles one tile ahead of the epilogue warps' chain
# (handing each over through a per-stage mbarrier); ``off`` runs the passes
# on the chain, the extra warps draining the stores.  ``mma`` (the
# tensor-memory region programs' streamed K loops with operand passes,
# ``cute_mma_dag_tcgen05_regions``): one more warp issues the MMAs and the
# ring refills while every warp of the config runs the passes, each ring
# slot handed over through a ``ready`` mbarrier -- no CTA barrier in the
# loop, the pass of one iteration overlaps the tensor core's work on the
# previous (se_block backward at 4096x1024 on a B200: dx 22.1 -> 21.1 us,
# dw 39.9 -> 35.9 against the campaign winners, the cell 69.6 -> 63.4 us
# graph; bit-equal to the chain schedule's render of the same tile).  The
# warp owns no packet of the passes and drains it reaches outside its loop
# (``pass_guard``).
# ``attention`` uses the proved paged recurrence's ten- or thirteen-warp
# topology. ``attention_scoped`` retains the per-key recurrence's pipeline
# with twelve warps and 128/64/32 compute/conversion/control register quotas.
# ``attention_paired`` groups two proved independent heads in a twenty-warp
# CTA with 144/72/48 compute/conversion/control quotas by default
# (``cute_mma_dag_register_quotas``). These are explicit
# search choices; reduced denominators retain only ``attention``.
MMA_DAG_PASS_WARPS_CHOICES: tuple[str, ...] = (
    MMA_DAG_PASS_WARPS_OFF,
    MMA_DAG_PASS_WARPS_ON,
    MMA_DAG_PASS_WARPS_MMA,
    *MMA_DAG_ATTENTION_PASS_WARPS,
)


def paged_attention_pass_warp_choices(facts: CuteMmaDagFacts) -> tuple[str, ...]:
    """Schedules whose role topology implements the proved recurrence."""
    if facts.attention is None:
        return ()
    if facts.attention.partial_statistics:
        return (MMA_DAG_PASS_WARPS_ATTENTION_PAIRED,)
    if facts.attention.denominator_per_key:
        return (
            MMA_DAG_ATTENTION_PASS_WARPS
            if facts.attention.paired_items
            else (MMA_DAG_PASS_WARPS_ATTENTION, MMA_DAG_PASS_WARPS_ATTENTION_SCOPED)
        )
    return (MMA_DAG_PASS_WARPS_ATTENTION,)


def paired_output_stores(facts: CuteMmaDagFacts | None) -> bool:
    """Whether some config of the kernel runs the paired attention schedule,
    whose body stores the kernel's outputs itself and takes every
    ``cute_store_policy`` for them (``_paged_attention_io.store_output_rows``)."""
    return (
        facts is not None
        and MMA_DAG_PASS_WARPS_ATTENTION_PAIRED
        in paged_attention_pass_warp_choices(facts)
    )


def paged_attention_v_lag_choices(
    facts: CuteMmaDagFacts, pass_warps: object
) -> tuple[int, ...]:
    """Only a proved paired loader consumes the V issue-distance knob."""
    if (
        facts.attention is not None
        and facts.attention.paired_items
        and pass_warps == MMA_DAG_PASS_WARPS_ATTENTION_PAIRED
    ):
        return MMA_DAG_V_LAG_CHOICES
    return (0,)


def paged_attention_register_quota_choices(
    attention: PagedAttentionScheduleFacts | None, pass_warps: object
) -> tuple[str, ...]:
    """Register splits of the warp roles, default first: only the paired body
    has the roles ``cute_mma_dag_register_quotas`` names. Normalization, the
    config contract, the planner and the seeds take the choices from here."""
    if (
        attention is not None
        and attention.paired_items
        and pass_warps == MMA_DAG_PASS_WARPS_ATTENTION_PAIRED
    ):
        return MMA_DAG_REGISTER_QUOTAS_CHOICES
    return (MMA_DAG_REGISTER_QUOTAS_DEFAULT,)


def paged_attention_early_retirement_default(pass_warps: object) -> bool:
    """Whether a config that leaves ``cute_mma_dag_early_tmem_retirement`` out
    retires the allocation early: the paired schedule does, and no other body
    has that phase. Normalization, a flattened config's default, the config
    contract and the planner all take the default from here."""
    return pass_warps == MMA_DAG_PASS_WARPS_ATTENTION_PAIRED


def paged_attention_probability_choices(
    facts: CuteMmaDagFacts, pass_warps: object
) -> tuple[str, ...]:
    """Early P preparation has a lifetime proof for paired reference scores."""
    if (
        facts.attention is not None
        and facts.attention.paired_items
        and facts.attention.reference_scores
        and pass_warps == MMA_DAG_PASS_WARPS_ATTENTION_PAIRED
    ):
        return MMA_DAG_PROBABILITY_SCHEDULE_CHOICES
    return (MMA_DAG_PROBABILITY_SCHEDULE_SERIAL,)


def paged_attention_paired_facts(
    attention: PagedAttentionScheduleFacts | None,
    pass_warps: object,
    value_metadata_skip: object = False,
) -> PagedAttentionScheduleFacts | None:
    """The bind's attention facts where a config runs the proved paired
    schedule without the value-metadata transport, else None: the kernel
    has the pair proof, the config names ``attention_paired`` and does not
    skip the value metadata. The knobs of that body's own loader ask here,
    each ahead of its own conditions.
    """
    if (
        attention is None
        or not attention.paired_items
        or pass_warps != MMA_DAG_PASS_WARPS_ATTENTION_PAIRED
        or value_metadata_skip is True
    ):
        return None
    return attention


def paged_attention_key_clip_choices(
    attention: PagedAttentionScheduleFacts | None,
    pass_warps: object,
    value_metadata_skip: object = False,
) -> tuple[str, ...]:
    """Key clips the paired loader implements for this kernel, default first.

    The value-metadata actor copies unshifted scale words, so it keeps whole
    tiles; other schedules have no shifted loader. Normalization, a flattened
    config's default, the config contract, the planner and the seeds all take
    the choices, and with them the default, from here.
    """
    paired = paged_attention_paired_facts(attention, pass_warps, value_metadata_skip)
    if paired is not None:
        return paired.key_clip_choices
    return (MMA_DAG_KEY_CLIP_OFF,)


def paged_attention_partition_choices(
    facts: CuteMmaDagFacts, pass_warps: object
) -> tuple[str, ...]:
    """Only the proved paired schedule can run several units in one CTA."""
    if (
        facts.attention is not None
        and facts.attention.paired_items
        and pass_warps == MMA_DAG_PASS_WARPS_ATTENTION_PAIRED
    ):
        return facts.attention.partition_choices
    return (MMA_DAG_PARTITION_ITEM,)


def paged_attention_partition_skew_choices(
    facts: CuteMmaDagFacts, partition: object
) -> tuple[int, ...]:
    """Only the balanced partition cuts ranges that a skew can move."""
    if facts.attention is not None and partition == MMA_DAG_PARTITION_BALANCED:
        return facts.attention.partition_skew_choices
    return (0,)


def paged_attention_boundary_prefetch_choices(
    attention: PagedAttentionScheduleFacts | None,
    pass_warps: object,
    value_metadata_skip: object = False,
    partition: object = MMA_DAG_PARTITION_ITEM,
) -> tuple[int, ...]:
    """K pages the paired schedule's idle control warp may prefetch per unit.

    The role belongs to the control warp that the value-metadata transport
    and a balanced partition's merge helper use, serves the units of a grid
    of one unit per CTA, and needs a form for the bind's grid
    (``PagedAttentionScheduleFacts.boundary_prefetch_form``). Zero, off,
    leads everywhere. Normalization, the config contract and the planner
    take the choices from here.
    """
    paired = paged_attention_paired_facts(attention, pass_warps, value_metadata_skip)
    if (
        paired is not None
        and paired.boundary_prefetch_form
        and partition == MMA_DAG_PARTITION_ITEM
    ):
        return MMA_DAG_BOUNDARY_PREFETCH_CHOICES
    return (0,)


def paged_attention_boundary_prefetch_cold_choices(
    attention: PagedAttentionScheduleFacts | None,
    pass_warps: object,
    value_metadata_skip: object = False,
    partition: object = MMA_DAG_PARTITION_ITEM,
    boundary_prefetch: object = 0,
) -> tuple[int, ...]:
    """K pages the sibling prefetch of a config may request in a cold launch.

    The option extends the sibling form's role to the launches without a
    head start, so it belongs to a config that runs that role: a boundary
    prefetch of ``boundary_prefetch`` pages, other than none, on a grid
    whose form is the sibling one (fewer units than SMs). Zero, off, leads
    everywhere. Normalization, the config contract and the planner take
    the choices from here.
    """
    if (
        type(boundary_prefetch) is int
        and boundary_prefetch != 0
        and boundary_prefetch
        in paged_attention_boundary_prefetch_choices(
            attention, pass_warps, value_metadata_skip, partition
        )
        and attention is not None
        and attention.boundary_prefetch_form == BOUNDARY_PREFETCH_SIBLING
    ):
        return MMA_DAG_BOUNDARY_PREFETCH_COLD_CHOICES
    return (0,)


def paged_attention_boundary_prefetch_ahead_choices(
    attention: PagedAttentionScheduleFacts | None,
    pass_warps: object,
    value_metadata_skip: object = False,
    partition: object = MMA_DAG_PARTITION_ITEM,
) -> tuple[int, ...]:
    """Distances in CTAs at which the spare control warp of a balanced CTA
    may prefetch for the CTA ahead: the range-ahead prefetch.

    The role is the balanced partition's, on the paired schedule without
    the value-metadata transport, where the bind's grid has it
    (``PagedAttentionScheduleFacts.boundary_prefetch_range_ahead``: more
    units than SMs). Zero, off, leads everywhere. Normalization, the config
    contract and the planner take the choices from here.
    """
    paired = paged_attention_paired_facts(attention, pass_warps, value_metadata_skip)
    if (
        paired is not None
        and paired.boundary_prefetch_range_ahead
        and partition == MMA_DAG_PARTITION_BALANCED
    ):
        return (0, *paired.boundary_prefetch_range_ahead)
    return (0,)


def paged_attention_release_lead_choices(
    attention: PagedAttentionScheduleFacts | None, pass_warps: object
) -> tuple[int, ...]:
    """Pages ahead of its end at which the paired loader may release the
    launch's dependents, default first: only the paired body has that
    release. Whether a config's dependent-launch policy releases from the
    loader's tail at all is checked once the policy is resolved
    (``search_surface.release_lead_policy_reason``). Normalization, the
    config contract and the planner take the choices from here.
    """
    if (
        attention is not None
        and attention.paired_items
        and pass_warps == MMA_DAG_PASS_WARPS_ATTENTION_PAIRED
    ):
        return MMA_DAG_RELEASE_LEAD_CHOICES
    return (MMA_DAG_RELEASE_LEAD_DEFAULT,)


def paged_attention_release_lead_renders(
    attention: PagedAttentionScheduleFacts | None, partition: object
) -> bool:
    """Whether a lead of the tail release can render for a paired config on
    ``partition``: whether such a config's ``loader_tail`` release is the
    loader's own on this bind's grid.

    A persistent partition launches one wave of CTAs. One unit per CTA is
    one wave unless the grid is known to take more
    (``PagedAttentionScheduleFacts.past_one_wave_units``): there a
    ``loader_tail`` config renders the automatic release and the kernel it
    renders without a lead (``passes.pdl.loader_tail_release_applies``). The
    config contract keeps such a lead, as it keeps the release's name; a
    search does not sample it, since every value of it is one kernel
    (``CuteConfigGenerationExtension._repair_release_lead``).
    """
    return (
        attention is not None
        and attention.paired_items
        and (partition != MMA_DAG_PARTITION_ITEM or not attention.past_one_wave_units)
    )


def paged_attention_value_ring_facts(
    attention: PagedAttentionScheduleFacts | None,
    pass_warps: object,
    value_metadata_skip: object = False,
    partition: object = MMA_DAG_PARTITION_ITEM,
) -> PagedAttentionScheduleFacts | None:
    """The bind's attention facts where a config's schedule has a raw V ring
    whose depth it may name, else None: only the paired body has the ring,
    the value-metadata actor walks it at its default depth, and the
    partition has to be one the bind offers. The choices and the config
    contract's reason both ask here.
    """
    paired = paged_attention_paired_facts(attention, pass_warps, value_metadata_skip)
    if paired is None or partition not in paired.partition_choices:
        return None
    return paired


def paged_attention_value_ring_choices(
    attention: PagedAttentionScheduleFacts | None,
    pass_warps: object,
    value_metadata_skip: object = False,
    partition: object = MMA_DAG_PARTITION_ITEM,
) -> tuple[int, ...]:
    """Pages of raw V per head the paired body may stage, default first.

    Only the paired body has the ring, and the value-metadata actor walks
    it at its default depth (``paged_attention_value_ring_facts``). Any
    other depth must fit the device: the
    body's shared-memory table is replayed with that depth against the
    capacity of one CTA, for one unit per CTA or with the query stages and
    plan tables of the config's persistent partition
    (``paged_attention_shared_memory.value_ring_reason``). On a B200 one
    unit per CTA holds three pages per head (the contract admits the depth
    from 214,936 of 232,448 bytes at 40 query columns); a persistent CTA
    with two query stages does up to 32 query columns and not at 40.
    Normalization, the config contract and the planner take the choices
    from here.
    """
    ringed = paged_attention_value_ring_facts(
        attention, pass_warps, value_metadata_skip, partition
    )
    if ringed is None:
        return (PAIRED_DEFAULT_VALUE_RING,)
    return tuple(
        depth
        for depth in MMA_DAG_VALUE_RING_CHOICES
        if paged_attention_value_ring_fit(ringed, depth, partition) is None
    )


def paged_attention_value_ring_tiles_choices(
    attention: PagedAttentionScheduleFacts | None,
    pass_warps: object,
    value_metadata_skip: object = False,
    partition: object = MMA_DAG_PARTITION_ITEM,
    value_ring: object = PAIRED_DEFAULT_VALUE_RING,
) -> tuple[int, ...]:
    """Tiles of raw V the paired body may stage in a ring counted in tiles,
    zero (the ring counted in pages) first.

    Such a ring is a persistent CTA's, of a kernel with a sliding window,
    in the place of the default depth in pages: a config that names another
    depth in pages has that ring. The tile count must fit the device with
    the query stages and plan tables of the config's partition
    (``paged_attention_shared_memory.value_ring_reason``), and twice the
    pages a CTA streams must fit the Int32 the body numbers its tiles in.
    On a B200 five tiles fit a persistent CTA of 40 query columns with two
    query stages (222,552 of 232,448 bytes at its largest layout, 640
    units), where a third page per head, six tiles, does not (238,936).
    Normalization, the config contract and
    the planner take the choices from here.
    """
    ringed = paged_attention_value_ring_facts(
        attention, pass_warps, value_metadata_skip, partition
    )
    if (
        ringed is None
        or partition == MMA_DAG_PARTITION_ITEM
        or not ringed.windowed
        or type(value_ring) is not int
        or value_ring != PAIRED_DEFAULT_VALUE_RING
        or not 0 < ringed.partition_units * ringed.partition_page_limit < 2**30
    ):
        return (0,)
    return (
        0,
        *(
            tiles
            for tiles in MMA_DAG_VALUE_RING_TILES_CHOICES[1:]
            if paged_attention_value_ring_fit(ringed, ValueRingTiles(tiles), partition)
            is None
        ),
    )


def paged_attention_value_ring_fit(
    attention: PagedAttentionScheduleFacts, depth: ValueRing, partition: object
) -> str | None:
    """Why a paired CTA of ``partition`` cannot stage ``depth`` pages of raw
    V per head on the bind's device, or None: ``value_ring_reason`` for one
    unit per CTA, or with the query stages and plan tables of a persistent
    partition."""
    persistent = partition != MMA_DAG_PARTITION_ITEM
    return value_ring_reason(
        depth,
        attention.smem_capacity,
        attention.query_columns,
        query_stages=attention.partition_q_stages if persistent else 0,
        units=attention.partition_units if persistent else 0,
        balanced=partition == MMA_DAG_PARTITION_BALANCED,
    )


def paged_attention_partition_look_facts(
    attention: PagedAttentionScheduleFacts | None,
    pass_warps: object,
    value_metadata_skip: object = False,
    partition: object = MMA_DAG_PARTITION_ITEM,
) -> PagedAttentionScheduleFacts | None:
    """The bind's attention facts where a config's schedule, partition and
    grid have a spare warp that can look for a unit's lowest part, else
    None: the paired schedule on the balanced partition, the only one that
    splits units, of a grid known to hold more units than the device has
    SMs (``PagedAttentionScheduleFacts.past_one_wave_units``), where the
    look was measured. The choices and the config contract's reason both
    ask here.
    """
    paired = paged_attention_paired_facts(attention, pass_warps, value_metadata_skip)
    if (
        paired is None
        or partition != MMA_DAG_PARTITION_BALANCED
        or partition not in paired.partition_choices
        or not paired.past_one_wave_units
    ):
        return None
    return paired


def paged_attention_partition_look_choices(
    attention: PagedAttentionScheduleFacts | None,
    pass_warps: object,
    value_metadata_skip: object = False,
    partition: object = MMA_DAG_PARTITION_ITEM,
    value_ring: object = PAIRED_DEFAULT_VALUE_RING,
    value_ring_tiles: object = 0,
) -> tuple[str, ...]:
    """Which threads of a balanced CTA may look at the counter of the split
    unit it runs the lowest part of (``cute_mma_dag_partition_look``), the
    compute group, which every kernel has, first.

    The spare warp's look is the balanced partition's on a grid of more
    units than SMs (``paged_attention_partition_look_facts``), and what the
    warp stages for the groups must fit the device beside the config's raw
    V ring (``paged_attention_partition_look_fit``). Normalization, the
    config contract and the planner take the choices from here.
    """
    choices, _fit = paged_attention_partition_look_offer(
        attention,
        pass_warps,
        value_metadata_skip,
        partition,
        value_ring,
        value_ring_tiles,
    )
    return choices


def paged_attention_partition_look_offer(
    attention: PagedAttentionScheduleFacts | None,
    pass_warps: object,
    value_metadata_skip: object = False,
    partition: object = MMA_DAG_PARTITION_ITEM,
    value_ring: object = PAIRED_DEFAULT_VALUE_RING,
    value_ring_tiles: object = 0,
) -> tuple[tuple[str, ...], str | None]:
    """``paged_attention_partition_look_choices`` and, where the partition
    and the grid have the spare warp's look and only the device refuses
    it, why its CTA does not hold the stage beside the config's raw V
    ring: the look's facts and its fit, computed once for the choices and
    for the reason the config contract gives.
    """
    looked = paged_attention_partition_look_facts(
        attention, pass_warps, value_metadata_skip, partition
    )
    if looked is None:
        return (MMA_DAG_PARTITION_LOOK_GROUP,), None
    fit = paged_attention_partition_look_fit(looked, value_ring, value_ring_tiles)
    if fit is not None:
        return (MMA_DAG_PARTITION_LOOK_GROUP,), fit
    return MMA_DAG_PARTITION_LOOK_CHOICES, None


def paged_attention_partition_look_fit(
    attention: PagedAttentionScheduleFacts,
    value_ring: object = PAIRED_DEFAULT_VALUE_RING,
    value_ring_tiles: object = 0,
) -> str | None:
    """Why a balanced CTA of the bind cannot stage what its spare warp's
    look leaves the compute groups, beside a raw V ring of ``value_ring``
    pages per head or ``value_ring_tiles`` tiles, or None
    (``paged_attention_shared_memory.partition_look_reason``). A ring the
    option does not have counts as the default's: its own rule refuses the
    config."""
    ring: ValueRing = PAIRED_DEFAULT_VALUE_RING
    if (
        type(value_ring_tiles) is int
        and value_ring_tiles in (MMA_DAG_VALUE_RING_TILES_CHOICES[1:])
    ):
        ring = ValueRingTiles(value_ring_tiles)
    elif type(value_ring) is int and value_ring in MMA_DAG_VALUE_RING_CHOICES:
        ring = value_ring
    return partition_look_reason(
        attention.smem_capacity,
        attention.query_columns,
        query_stages=attention.partition_q_stages,
        units=attention.partition_units,
        value_ring=ring,
    )


def paged_attention_page_order_facts(
    attention: PagedAttentionScheduleFacts | None,
    pass_warps: object,
    value_metadata_skip: object = False,
    partition: object = MMA_DAG_PARTITION_ITEM,
) -> PagedAttentionScheduleFacts | None:
    """The bind's attention facts where a config's own options would run
    the bucketed page order, else None: the paired schedule's one-unit CTAs
    without the value-metadata transport. Whether the bind then offers the
    order is the facts' to say; the choices and the config contract's
    reason both ask here.
    """
    paired = paged_attention_paired_facts(attention, pass_warps, value_metadata_skip)
    if paired is None or partition != MMA_DAG_PARTITION_ITEM:
        return None
    return paired


def paged_attention_reversed_order_partition(
    attention: PagedAttentionScheduleFacts | None, partition: object
) -> bool:
    """Whether the reversed walk runs on ``partition`` of this bind: with
    one unit per CTA, and on a persistent partition of a grid known to hold
    more units than the device has SMs
    (``PagedAttentionScheduleFacts.past_one_wave_units``).

    A persistent CTA of such a grid streams several units. In source order
    each ends on the tile of its newest page, which raises the running
    maximum and rescales, right ahead of the unit's epilogue; the walk
    makes that tile the unit's first, which takes the rescale arm anyway.
    B200, 148 SMs, a 2047-key window over prompts whose K and V are zero
    (the SDG eval's data, on which the newest page alone raises the
    maximum), us per call at two calls a sample against the source order,
    on the balanced partition: with the clipped page 8 pages from a unit's
    end 1.03 less at 296 units and 0.75 less at 320, with the page last
    0.65 and 0.15 less. That gain is the data's: over pages that are all
    nonzero the walk read 0.5 more at 320 units, and on the eval's own
    cases it gains at some positions and loses a timer step at others. So
    no default takes the walk on a persistent partition; a search times it
    per case. The parts of a unit that several CTAs share keep their steps,
    and a step's page and tile come from the one mapping every role uses.
    Whole units, which no CTA shares, run the walk by the same rule and
    were not timed under it. With no more units than SMs a persistent CTA
    runs about one unit, the form one unit per CTA has, and the walk was
    not measured there.
    """
    return partition == MMA_DAG_PARTITION_ITEM or (
        attention is not None and attention.past_one_wave_units
    )


def paged_attention_page_order_choices(
    attention: PagedAttentionScheduleFacts | None,
    pass_warps: object,
    value_metadata_skip: object = False,
    partition: object = MMA_DAG_PARTITION_ITEM,
) -> tuple[str, ...]:
    """Orders in which the paired schedule may stream a unit's pages, the
    source's first.

    Both other orders change the sequence of the recurrence's tiles, which
    only fast math licenses, and belong to the paired schedule without the
    value-metadata transport. The bucketed order permutes whole interior
    tiles and pays only for units of many interior pages: the bind has it
    where both hold (``PagedAttentionScheduleFacts.page_order_available``),
    with one unit per CTA. Its sorting warp is the value-metadata actor's
    and the spare one of a persistent partition, whose CTAs stream several
    units. The reversed order walks a work item's pages newest first, for a
    kernel with a sliding window whose source loop visits them oldest first
    (``PagedAttentionScheduleFacts.reversed_order_missing`` is empty), with
    one unit per CTA and on the persistent partitions of a grid of more
    units than SMs (``paged_attention_reversed_order_partition``); it was
    not examined with that transport.
    Normalization, the config contract and the planner take the choices
    from here.
    """
    choices: tuple[str, ...] = (MMA_DAG_PAGE_ORDER_SOURCE,)
    paired = paged_attention_paired_facts(attention, pass_warps, value_metadata_skip)
    if paired is None:
        return choices
    ordered = paged_attention_page_order_facts(
        attention, pass_warps, value_metadata_skip, partition
    )
    if ordered is not None and ordered.page_order_available:
        choices += (MMA_DAG_PAGE_ORDER_BUCKETED,)
    walk_runs = paged_attention_reversed_order_partition(paired, partition)
    if walk_runs and not paired.reversed_order_missing:
        choices += (MMA_DAG_PAGE_ORDER_REVERSED,)
    return choices


def paged_attention_clipped_page_lead_choices(
    attention: PagedAttentionScheduleFacts | None,
    pass_warps: object,
    value_metadata_skip: object = False,
    partition: object = MMA_DAG_PARTITION_ITEM,
    page_order: object = MMA_DAG_PAGE_ORDER_SOURCE,
) -> tuple[int, ...]:
    """Leads of the clipped page a paired config may name, the default
    first: the pages a reversed walk has left when it takes the work item's
    oldest page (``paged_attention_page_order``). Only a walk in reversed
    order has that page to place, so every other config has the default
    alone. Normalization, the config contract and the planner take the
    choices from here.
    """
    if (
        page_order == MMA_DAG_PAGE_ORDER_REVERSED
        and MMA_DAG_PAGE_ORDER_REVERSED
        in paged_attention_page_order_choices(
            attention, pass_warps, value_metadata_skip, partition
        )
    ):
        return MMA_DAG_CLIPPED_PAGE_LEAD_CHOICES
    return (MMA_DAG_CLIPPED_PAGE_LEAD_DEFAULT,)


def paged_attention_pass_warps_reason(
    facts: CuteMmaDagFacts, pass_warps: object
) -> str | None:
    """Shared semantic gate for the explicit attention schedule family."""
    if facts.attention is None:
        return "the paged-attention semantic and transport proof did not match"
    if pass_warps not in paged_attention_pass_warp_choices(facts):
        if facts.attention.partial_statistics:
            return "raw attention statistics require the paired schedule"
        if pass_warps == MMA_DAG_PASS_WARPS_ATTENTION_PAIRED:
            return (
                "attention_paired requires a per-key denominator and compatible "
                "paired-head bounds, layout, and shared-memory capacity"
            )
        return f"{pass_warps} requires the per-key denominator"
    return None


# Ring depth the pass-warp seed asks for: the next tile must land before
# its pass is due (at two slots the TMA of tile i + 1 goes out with
# iteration i and the pass warps wait on it: gated fwd_h_delta at s2 305 us
# against 268 at three).
MMA_DAG_PASS_WARP_STAGES = 3
# Pass work per pass-warp thread (16-byte packets per iteration) from which
# the pass-warp seed leads for a one-wave grid: measured at s2 on a B200,
# gated fwd_h_delta's k pass of 8 packets 338 -> 270 us (s1 70 -> 62, s0
# 31 -> 24; at bdv 64 451 -> 411), gated dstate's two 2-packet passes 548 ->
# 619, bwd_dh's 4-packet q*scale 180 -> 198 (the handoff costs ~90 cycles an
# iteration); the CTA-rich K-loop kernels (dqk, dv: 8 packets, grids far
# beyond the SM count) lose a CTA per SM to the pass seed's ring depth
# (318 -> 430, 186 -> 289) and stay with the autotuner.
MMA_DAG_PASS_WARP_PACKETS = 8
MMA_DAG_LOADS_KEY = "cute_mma_dag_loads"
MMA_DAG_LOADS_TMA = "tma"
MMA_DAG_LOADS_LANE = "lane"
# The tensor-memory region programs' derived values read 2-D tiles at the
# fragment coordinates (a fresh accumulator's seed, a reduction's operand):
# ``tma`` fetches them into the loop ring beside the operand tiles (one
# 16-byte shared load per chunk; the tiles that do not fit the shared memory
# stay lane loads), ``lane`` keeps every lane's global pair loads (one sector
# per lane per load) and the shared memory for occupancy.  Inert elsewhere.
MMA_DAG_LOADS_CHOICES: tuple[str, ...] = (MMA_DAG_LOADS_TMA, MMA_DAG_LOADS_LANE)


def mma_dag_loads_choices(capability: tuple[int, int] | None) -> tuple[str, ...]:
    """The ``cute_mma_dag_loads`` routes of a target of ``capability``:
    both from sm_90 on (and on a target of unknown capability), ``lane``
    alone below.  The warp mode's ``tma`` route fetches its ring tiles by
    bulk tensor copies (``plan_tma``), which a device below sm_90 has not
    (libNVVM refuses them for sm_80); its ``mbarrier`` slot release and its
    ``tma`` snapshot stores need them as well."""
    if capability is not None and capability < (9, 0):
        return (MMA_DAG_LOADS_LANE,)
    return MMA_DAG_LOADS_CHOICES


# How the warp mode's TMA ring hands a slot back for its refill.  ``barrier``
# (the default): a CTA barrier after every iteration's reads, after which
# thread 0 refills the slot.  ``mbarrier``: every warp arrives on the slot's
# ``empty`` mbarrier once its reads of the slot are issued, and one warp --
# a different one each iteration -- waits for the slot's arrivals before it
# refills it (behind the iteration's epilogue for a ring spanning its outer
# loop), so no CTA barrier aligns the warps every iteration: a warp waits
# only for its own data.  The ring must hold TMA tiles alone and its loop no
# shared write of its own (passes, exchange tiles, side tiles, staged
# snapshots), whose readers still need the barrier (``slot_release_ring``
# in the emitter); elsewhere the knob is inert.  sm_120 runs no
# ``setmaxnreg`` (ptxas accepts it and drops it), so a dedicated producer
# warp would cost every warp registers on the SM sub-partition holding it:
# the issuing warp is a math warp.  RTX 5080, int8 W4A8 linear 4096 x 6656 x
# 4096 (gs 256), 128x128 tiles, 8 warps, 2 stages: 701 -> 651 us.
MMA_DAG_SLOT_RELEASE_KEY = "cute_mma_dag_slot_release"
MMA_DAG_SLOT_RELEASE_BARRIER = "barrier"
MMA_DAG_SLOT_RELEASE_MBARRIER = "mbarrier"
MMA_DAG_SLOT_RELEASE_CHOICES: tuple[str, ...] = (
    MMA_DAG_SLOT_RELEASE_BARRIER,
    MMA_DAG_SLOT_RELEASE_MBARRIER,
)
# The unroll hint (``cutlass.range(..., unroll=N)``) of the warp mode's loops
# that walk a ring's slots: an innermost ring loop of more than one trip,
# and the outer loop whose iterations a one-trip ring spans (its epilogue
# issues the next iteration's tiles).  ptxas then schedules one iteration's
# epilogue and refill with the next one's fragment loads and MMAs, which a
# loop back-edge keeps apart.  1 (the default) leaves the loops rolled;
# elsewhere the knob is inert.  RTX 5080, int8 W4A8 linears at M = 4096 (gs
# 256), 128x128, 8 warps, 2 stages, released ring, the group loop at 2:
# 6656 x 4096 658-686 -> 651 us, 8704 x 6656 1401-1418 -> 1331, 6656 x
# 19968 3424 -> 3140 (at 4 the 8704 x 6656 kernel spills).
MMA_DAG_UNROLL_KEY = "cute_mma_dag_unroll"
MMA_DAG_UNROLL_CHOICES: tuple[int, ...] = (1, 2, 4)
# The largest unroll hint of a one-stage ring.  ptxas 13.4.59 (the CuTe DSL
# 4.8.1 assembler) assembles examples/paged_attention.py's warp mode at one
# stage, unroll 4, two warps and block sizes [1, 2, 1] into a kernel that
# reads the register it assigns the thread index before writing it there:
# the boundary loop's swizzled cp.async destinations come from a stale
# register, some packets of its K/V tiles are never written, and the
# outputs read stale shared memory (NaN; compute-sanitizer reports WAW
# hazards on the copies).  The PTX is correct, and identical at unroll 2
# but for the count, which assembles correctly.  Which configs go wrong is
# the assembler's register allocation, which nothing in the config
# predicts: that tile and warp count went wrong under some L2 hint patterns
# and, with the binding's extents read at runtime, under every pattern
# measured (none and all l2_last included), while 25 other one-stage
# unroll-4 points (one to 16 pages a tile, one to eight warps) stayed
# exact.  So every one-stage ring is capped; no unroll-2 and no deeper ring
# measured went wrong.  All of that was measured while the kernels' names
# held "cutlass", which can cost a kernel its thread index
# (``standalone_launcher._standalone_compile``).  Later, on a B200, that tile
# was right at unroll 4 under both names, with eight hint patterns (the two
# logged ones among them) on two batches; the other points were not repeated.
MMA_DAG_ONE_STAGE_MAX_UNROLL = 2
# The assembler that measurement read (the producer its cubins name,
# ``sass_check.assembler``): a CuTe DSL that embeds another one fails
# test_cute_mma_dag_paged_attention.py until the cap is measured again.
MMA_DAG_ONE_STAGE_ASSEMBLER = "Cuda compilation tools, release 13.4, V13.4.59"
# How the warp mode's loop-variant per-thread side loads (a decay row of the
# operand pass, a scalar of the carry rescale) reach the iteration:
# ``register`` loads them one iteration ahead into registers; ``ring``
# cp.asyncs each thread's elements into a per-stage shared slot together
# with the operand tiles (a ring depth ahead, no register waits).
MMA_DAG_AUX_KEY = "cute_mma_dag_aux"
MMA_DAG_AUX_REGISTER = "register"
MMA_DAG_AUX_RING = "ring"
# The warp mode's per-thread side loads that vary with an innermost ring
# loop (a decay scalar, a gate row read by the operand pass or the carry
# rescale, a derived value's row): ``register`` loads them one iteration
# ahead into registers (the register prefetch); ``ring`` stages them beside
# the operand tiles -- 4-byte ``cp.async`` packets into the loop's aux ring
# (``AuxRing``: per stage, a word per thread per site, 16-byte runs of the
# pass operands' vectors along the contiguous dim, and the fp32 vectors the
# lanes read by coordinate -- the carry rescale's row, a derived value's row
# -- copied once per CTA), the lanes reading them from shared memory (the
# same bytes: bitwise the same result).  bwd_dh at (8, 8, 1024, 64, 64),
# [32, 64] 4 warps 4 stages: 19.9 -> 11.1 us.  No subject outside the warp
# mode or where no such load exists -- a load varying with a loop whose
# ring stages a tile for the bound inputs (``mma_dag_ring_loops``: a loop
# whose operands all take the synchronous route has no ring to ride) --
# fail closed: ``register``.
MMA_DAG_AUX_CHOICES: tuple[str, ...] = (MMA_DAG_AUX_REGISTER, MMA_DAG_AUX_RING)
# The most shared bytes a thread's side-load slots take per ring stage.
MMA_DAG_AUX_MAX_BYTES = 64
MMA_DAG_PERSISTENT_KEY = "cute_mma_dag_persistent"
# The tcgen05 mode's launch: 0 runs one root tile per CTA over the flat grid;
# ``k`` launches ``k`` CTAs per SM that loop over the tiles (the generic
# ``persistent_interleaved`` program ids), so the barrier / tensor-memory
# setup is paid once per CTA and a CTA's next tile follows its epilogue
# without a relaunch (b8 h80 mamba2 chunk state, 4 CTAs per SM: 159 -> 147
# us).  ``k`` should match the occupancy the shared and tensor memory allow:
# a CTA that is not resident waits for a whole resident CTA's tile loop.
MMA_DAG_PERSISTENT_CHOICES: tuple[int, ...] = (0, 1, 2, 3, 4)
MMA_DAG_RING_PREFETCH_KEY = "cute_mma_dag_ring_prefetch"
# A tensor-memory region program's plain K loop (two warps run it: one
# issues the MMAs, one refills the ring by TMA): ``d > 0`` has the loop's
# idle warps touch the source lines of the ring tiles ``d`` iterations past
# the one the refill requests with ``prefetch.global.L2``, paced by the
# refill's progress (a word the producer publishes: ``emit_ring_prefetch``),
# so the tile's TMA finds its lines in L2 instead of waiting on DRAM under
# the tiles in flight (matmul_layernorm at (4096, 1024, 4096), fp16, GB300,
# pairs of 128 x 256 tiles, six K64 slots, inputs out of L2: kernel 26.6 to
# 26.9 us without, 25.9 to 26.1 at d = 4, 26.3 at d = 2).  0: no prefetch
# (inputs that sit in L2 gain nothing from it).
MMA_DAG_RING_PREFETCH_CHOICES: tuple[int, ...] = (0, 2, 4, 6)
MMA_DAG_DERIVED_KEY = "cute_mma_dag_derived"
MMA_DAG_DERIVED_EXCHANGE = "exchange"
MMA_DAG_DERIVED_PASS = "pass"
# How a dot operand that is a pointwise value over several loaded tiles
# (``2 * g * x * s * (1 - s)`` feeding a dot) reaches the tensor core:
# ``exchange`` computes it register by register as a derived fragment at the
# fragment coordinates and writes the fragment into its exchange tile;
# ``pass`` rewrites the staged source tiles packet by packet straight into the
# operand tile (the convert pass over several raw tiles: 16-byte shared
# loads, fp32 math, one rounding into the operand dtype), the derived
# fragments it replaces never materializing.  Inert where no operand is such
# a chain (``CuteMmaDagFacts.pass_chains``).
MMA_DAG_DERIVED_CHOICES: tuple[str, ...] = (
    MMA_DAG_DERIVED_EXCHANGE,
    MMA_DAG_DERIVED_PASS,
)
MMA_DAG_EPILOGUE_KEY = "cute_mma_dag_epilogue"
MMA_DAG_EPILOGUE_ROW = "row"
MMA_DAG_EPILOGUE_SPLIT = "split"
MMA_DAG_EPILOGUE_STREAMED = "streamed"
MMA_DAG_EPILOGUE_CHAIN = "chain"
MMA_DAG_CHAIN_GROUPS_KEY = "cute_mma_dag_chain_groups"
MMA_DAG_CHAIN_GROUPS_CHOICES: tuple[int, ...] = (1, 2, 4, 8)
# How the tensor-memory region programs' epilogue threads hold a fragment:
# ``row`` keeps one row per thread on four epilogue warps (half a row at the
# 64-row tiles, whose 16x32bx2 loads split the row over the lane halves);
# ``split`` runs the epilogue on eight warps, each warp of a pair (warps w and
# w + 4 reach the same tensor-memory lanes) owning half of every fragment's
# columns -- the loads, the derived chains, the register carries, the stores
# and the exchanges all run over the thread's half, so the derived-value
# register budget counts half rows and the 128 x 128 tile fits it (the
# sparse-attention indexer's logits at (512, 4096): 64 x 64 at four warps 38.5
# us against Triton's 128-column tiles at 30 us).  The split has no subject
# outside the region programs, with fewer than eight warps, or where a
# fragment reduction / vector needs whole rows (fail closed: ``row``) --
# except row reductions along the split axis on the fixup grid
# (``cute_mma_dag_split='fixup'``), where the warp pair's halves of a row
# are two partials of the grid's round: a one-CTA-per-SM grid then runs its
# epilogue on eight warps, as two CTAs per SM would (matmul_layernorm at
# 2048^3, fp16, GB300, 8 x 256 columns: 21.2 us streamed on four epilogue
# warps, 19.1 split).
# ``streamed`` keeps the one-row-per-thread layout but re-reads the row from
# tensor memory a 64-column chunk at a time per phase (a row reduction ends a
# phase), so a wide row (256 fp32 columns per thread spill under the
# 255-register budget: matmul_layernorm at 2048^3 lost ~1.5 us per call to
# the spills) never sits whole in registers; offered only where a root block
# without derived values stores fragments (``epilogue_knob_admitted``).
MMA_DAG_EPILOGUE_CHOICES: tuple[str, ...] = (
    MMA_DAG_EPILOGUE_ROW,
    MMA_DAG_EPILOGUE_SPLIT,
    MMA_DAG_EPILOGUE_STREAMED,
    MMA_DAG_EPILOGUE_CHAIN,
)
# Local fp32 columns per thread above which the seeds stream the epilogue
# (two 64-column chunks fit the registers; four spill).
MMA_DAG_EPILOGUE_STREAM_COLS = 128
MMA_DAG_LOOKAHEAD_KEY = "cute_mma_dag_lookahead"
MMA_DAG_LOOKAHEAD_OFF = "off"
MMA_DAG_LOOKAHEAD_ON = "on"
# A tensor-memory region program whose one ring loop runs one fresh dot and
# the derived values over its result (a score per head, folded into a
# carry): ``on`` issues iteration i + 1's dot ahead of iteration i's epilogue
# -- the result alternates between two tensor-memory slots and two commit
# barriers by iteration parity, the ring refills the slot the waited dot
# released -- so the MMA and its commit round trip run under the epilogue
# instead of ahead of it (``off``: the batch, its commit wait, then the
# epilogue, one commit in flight).  No subject elsewhere (fail closed).
# (A ninth warp owning the issue chain -- the dot's commit wait, the refill,
# the previous epilogue's arrival, the next dot -- measured 15-30 % slower
# than warp 0 issuing between its waits on the indexer at (512, 4096), with
# polling and with suspended waits alike: the chain is the MMA's commit
# round trip, not warp 0's share of the epilogue.)
MMA_DAG_LOOKAHEAD_CHOICES: tuple[str, ...] = (
    MMA_DAG_LOOKAHEAD_OFF,
    MMA_DAG_LOOKAHEAD_ON,
)
# The driver reserves this much shared memory per resident CTA: an SM's
# ``capacity + reserved`` bytes hold ``(capacity + reserved) // (smem +
# reserved)`` CTAs of ``smem`` bytes (B200: 233472 B per SM, 232448 per CTA).
MMA_DAG_SMEM_CTA_RESERVED = 1024
# Tensor memory columns of one SM (the tcgen05 mode's second occupancy limit).
MMA_DAG_TMEM_COLUMNS = 512
# The tcgen05 region renderer's thread-block cluster: the CTAs a full-slice
# (``rdim``) fragment axis is split across (``CuteMmaDagFacts.split_axis``),
# each holding ``extent // cluster`` of its columns; a row reduction along
# the axis adds the peers' partial sums through distributed shared memory.
MMA_DAG_CLUSTER_KEY = "cute_mma_dag_cluster"
# The split count of the full-slice axis: CTAs per thread-block cluster
# (``cute_mma_dag_split = "cluster"``, at most ``MMA_DAG_CLUSTER_MAX``, a
# portable cluster) or N tiles of the fixup grid (``"fixup"``, at most
# ``MMA_DAG_FIXUP_MAX_TILES``: a CTA waits for the peers of its row tile,
# launched in order right behind it).
MMA_DAG_CLUSTER_CHOICES: tuple[int, ...] = (1, 2, 4, 8, 16)
MMA_DAG_CLUSTER_MAX = 8
MMA_DAG_FIXUP_MAX_TILES = 16
# How the CTAs sharing a row tile of a split full-slice axis combine their
# row reductions: through distributed shared memory inside one cluster, or
# through a global workspace of tagged records (the region renderer's
# ``emit_fixup_exchange``).  ``pair`` is the fixup grid
# whose adjacent row tiles form two-CTA clusters: the two CTAs issue one
# ``cta_group::2`` MMA over both row tiles, so each stages its own rows of A
# and half of the N tile's columns of B (two thirds of the one-CTA tile's
# bytes per ring slot: a deeper ring in the same shared memory, and the
# dense pair kernel's bytes per MMA).  ``pair_admitted`` names its programs.
MMA_DAG_SPLIT_KEY = "cute_mma_dag_split"
MMA_DAG_SPLIT_CLUSTER = "cluster"
MMA_DAG_SPLIT_FIXUP = "fixup"
MMA_DAG_SPLIT_PAIR = "pair"
MMA_DAG_SPLIT_CHOICES: tuple[str, ...] = (
    MMA_DAG_SPLIT_CLUSTER,
    MMA_DAG_SPLIT_FIXUP,
    MMA_DAG_SPLIT_PAIR,
)
# The splits that fold the N tiles of a row tile into the launch dim and
# combine their row reductions through the global workspace.
MMA_DAG_SPLIT_GRID: tuple[str, ...] = (MMA_DAG_SPLIT_FIXUP, MMA_DAG_SPLIT_PAIR)
MMA_DAG_FIXUP_SETTLE_KEY = "cute_mma_dag_fixup_settle"
# Cycles of the SM's counter that a CTA of such a grid lets pass between its
# own records of an exchange round and its first read of the row tile's
# (``emit_fixup_exchange``).  The read is speculative: every thread reads
# its row's records at once, and a read that finds a peer's record missing
# costs every thread another round of loads, so the pause that pays is how
# far apart the CTAs of a row tile store, which is the kernel's.  fp16
# matmul + layer norm on GB300, us per call of one pinned config at 300 /
# 600 / 1000 cycles (of 0, 300, 600, 1000 and 1500 the fastest is one of
# these in each): 512 x 1024 x 1024, sixteen 64 x 64 tiles a row tile
# under the row epilogue, 6.60 / 6.67 / 6.87; 4096 x 1024 x 4096, four
# 128 x 256 tiles a row tile as pairs under the split epilogue, 26.60 /
# 26.24 / 26.37; 2048^3, eight such tiles, 18.05 / 17.83 / 17.62.  (On the
# first the CTAs of a row tile store 250 to 380 cycles apart at the median,
# 520 to 640 at the 90th percentile, and an arrival counter that thread 0
# polls ahead of the read, in place of the pause, read 0.5 us slower.)
# The default is the one-CTA grid's of narrow tiles; the pair seed has a twin
# at the longest (``cute_mma_dag_seeds.FIXUP_SETTLE_SEED``).
# (The default first.)
MMA_DAG_FIXUP_SETTLE_DEFAULT = 300
MMA_DAG_FIXUP_SETTLE_CHOICES: tuple[int, ...] = (
    MMA_DAG_FIXUP_SETTLE_DEFAULT,
    600,
    1000,
)
MMA_DAG_SIDE_KEY = "cute_mma_dag_side"
MMA_DAG_SIDE_STAGED = "staged"
MMA_DAG_SIDE_GLOBAL = "global"
# Where a tensor-memory region program's epilogue reads its side vectors (a
# layer norm's weight and bias along the fragment's columns).  ``staged``:
# every CTA widens each vector once into shared memory, where that is free
# (``side_stage_candidates``, ``plan_tcgen05_regions``), and the epilogue
# reads fp32 packets from there.  ``global``: every epilogue thread loads
# the 16-byte global packets of its columns, unpacks them and converts each
# element.  Staging saves a thread the conversions of the columns it covers
# and costs every CTA the staging; which is more is the kernel's.  fp16
# matmul + layer norm on GB300, one pinned config each: 2048^3, eight
# 128 x 256 tiles a row tile as pairs under the split epilogue, 18.8 to
# 18.9 us global and 17.7 to 17.8 staged (with the output's early store
# group); 512 x 1024 x 1024, sixteen 64 x 64 tiles a row tile under the row
# epilogue, 6.57 us global and 6.64 staged (1.029 and 1.014 of
# torch.compile in the same processes).  (The default first.)
MMA_DAG_SIDE_CHOICES: tuple[str, ...] = (MMA_DAG_SIDE_STAGED, MMA_DAG_SIDE_GLOBAL)
MMA_DAG_KEYS: tuple[str, ...] = (
    MMA_DAG_KEY,
    MMA_DAG_WARPS_KEY,
    MMA_DAG_STAGES_KEY,
    MMA_DAG_STORE_KEY,
    MMA_DAG_EXCHANGE_KEY,
    MMA_DAG_PASS_WARPS_KEY,
    MMA_DAG_V_LAG_KEY,
    MMA_DAG_SLEEP_WAITS_KEY,
    MMA_DAG_EARLY_TMEM_RETIREMENT_KEY,
    MMA_DAG_QUERY_TMA_KEY,
    MMA_DAG_VALUE_METADATA_SKIP_KEY,
    MMA_DAG_VALUE_METADATA_READ_OVERLAP_KEY,
    MMA_DAG_PROBABILITY_SCHEDULE_KEY,
    MMA_DAG_KEY_CLIP_KEY,
    MMA_DAG_PARTITION_KEY,
    MMA_DAG_PARTITION_SKEW_KEY,
    MMA_DAG_REGISTER_QUOTAS_KEY,
    MMA_DAG_BOUNDARY_PREFETCH_KEY,
    MMA_DAG_BOUNDARY_PREFETCH_COLD_KEY,
    MMA_DAG_BOUNDARY_PREFETCH_AHEAD_KEY,
    MMA_DAG_RELEASE_LEAD_KEY,
    MMA_DAG_VALUE_RING_KEY,
    MMA_DAG_VALUE_RING_TILES_KEY,
    MMA_DAG_PAGE_ORDER_KEY,
    MMA_DAG_CLIPPED_PAGE_LEAD_KEY,
    MMA_DAG_PARTITION_LOOK_KEY,
    MMA_DAG_LOADS_KEY,
    MMA_DAG_SLOT_RELEASE_KEY,
    MMA_DAG_UNROLL_KEY,
    MMA_DAG_AUX_KEY,
    MMA_DAG_PERSISTENT_KEY,
    MMA_DAG_RING_PREFETCH_KEY,
    MMA_DAG_CLUSTER_KEY,
    MMA_DAG_SPLIT_KEY,
    MMA_DAG_FIXUP_SETTLE_KEY,
    MMA_DAG_SIDE_KEY,
    MMA_DAG_DERIVED_KEY,
    MMA_DAG_EPILOGUE_KEY,
    MMA_DAG_CHAIN_GROUPS_KEY,
    MMA_DAG_LOOKAHEAD_KEY,
)
# The one policy value per rendered packet form (the normalizer's canonical
# value of a staged slot: equal kernels share one autotune identity).
MMA_DAG_L2_CANONICAL: dict[str, str] = {
    "evict_last": "l2_last",
    "evict_first": "streaming",
}
# The SASS check a kernel with hinted packets declares
# (``_helion_cute_sass_checks``): the launcher verifies the assembler's
# encoding of every hinted ``cp.async`` before the kernel may run (see
# ``helion.runtime.cute.sass_check``).
MMA_DAG_HINTED_CP_ASYNC_CHECK = "hinted_cp_async"
# Live fp32 fragment words per thread the carry may occupy.
MMA_DAG_MAX_FRAG_REGS = 128
# Fragments plus one dot's operand words (repacked A, one K step of B).
MMA_DAG_MAX_LIVE_REGS = 192
# Tile ladder of the seed heuristic for the tunable M / N axes.
MMA_DAG_TILE_LADDER: tuple[int, ...] = (16, 32, 64, 128)
MMA_DAG_MIN_BM = 16
MMA_DAG_MIN_BN = 8
MMA_DAG_K_STEP = 16
# An int8 MMA steps 32 elements of K (``mma.sync.m16n8k32``).
MMA_DAG_INT8_K_STEP = 32


def mma_dag_takes_row(extent: int) -> bool:
    """Whether cute_mma_dag takes a reduction row of ``extent`` elements read
    as one block as it is, such as the K of helion.inductor's stored bmm
        tmp0 = in0[tile_z, tile_y, :]
        tmp1 = in1[tile_z, :, tile_x]
        tmp2 = torch.bmm(tmp0, tmp1)
    a power of two and a multiple of the MMA K step. Another row it computes
    padded to the next such row (``mma_dag_padded_row``) where the row only
    contracts dots over tiles loaded from memory (``padded_rows_zero_filled``),
    and declines elsewhere."""
    return extent > 0 and not extent & (extent - 1) and extent % MMA_DAG_K_STEP == 0


# The longest K of which each small matrix of a batch reads the whole at once.
SMALL_MATRIX_WHOLE_K_MAX = 128


def is_small_matrix(m: int, n: int, k: int) -> bool:
    """Whether an ``m`` x ``n`` product of ``k`` steps fills no part of a tile of the
    tensor cores well: fewer than 64 rows, and fewer than 128 columns or steps."""
    return m < 64 and (n < 128 or k < 128)


def small_matrix_reads_k_whole(m: int, n: int, k: int, dtype: torch.dtype) -> bool:
    """Whether the warp MMAs compute each matrix of a batch of 16-bit products

        out[b, m, n] = torch.bmm(x[b, m, :], y[b, :, n])

    in less time than the tensor cores compute it in a loop over K: small ones with a
    short K.  After a search on GB300, in microseconds, B x M x N x K:

                             warp MMAs    tensor cores
          8 x  56 x  56 x 32      2.05            2.56
        512 x  32 x 128 x 64      4.10            8.72
         64 x  64 x  64 x 64      2.56            2.05
        192 x 128 x 128 x 64      5.13            3.08
    """
    from .tcgen05.search_plan import tcgen05_min_n

    return (
        is_small_matrix(m, n, k)
        and n >= tcgen05_min_n(dtype)
        and k <= SMALL_MATRIX_WHOLE_K_MAX
        and mma_dag_takes_row(k)
    )


def mma_dag_padded_row(extent: int) -> int:
    """The row cute_mma_dag computes a reduction row of ``extent`` elements
    over when it does not take the row as it is (``mma_dag_takes_row``): the
    next power of two (the size the frontend gives the full slice's block,
    ``static_rdim_size``), but at least one MMA K step (16 over a K of 8,
    whose frontend block is 8), and a row the swizzled shared tiles hold (a
    K-major K of 80 padded to 80 only would make rows of ten 16-byte chunks,
    which the eight-way XOR swizzle maps past the row: chunk 9 of row 7 to
    14). The window attention backward's bf16
    ``attn.mT @ grad`` over 7x7 windows, a bmm of [B, 49, 49] (column-major)
    by [B, 49, 32], computes its K of 49 over a 64-wide row:
        md_zf = cutlass.Int32(16) if md_pr4 < 49 else cutlass.Int32(0)
        _helion_mma_dag.cp_async_16_zfill(md_t1 + md_pr4 * 64 + ..., md_base_1 + cutlass.Int64(md_pr4) * 64 + ..., md_zf)
        md_ok = cutlass.Int32(1) if md_pr < 49 and md_a1 + 2 * md_pc < 49 else cutlass.Int32(0)
        md_lo = _helion_mma_dag.ldg_bf16_as_f32_pred(md_base + cutlass.Int64(md_pr) * 98 + ..., md_ok)
    its B rows and A columns past 49 zero-filled, the fourth K step of each
    MMA adding 15 products of zeros. The row it is not taken over runs the
    SIMT dot: GB300, 32768 matrices, of stock Inductor max-autotune (its
    Triton template) in CUDA graphs over cold inputs, full-effort autotune,
    0.17 on the SIMT dot (577 us) against 1.34 padded (74.8 us)."""
    return max(MMA_DAG_K_STEP, 1 << (extent - 1).bit_length())


_OPERAND_DTYPES: tuple[torch.dtype, ...] = (torch.bfloat16, torch.float16)
# fp32 operands run as tf32 (``mma.sync.m16n8k8.tf32``, inputs rounded to tf32;
# Triton's ``input_precision='tf32'`` truncates them) only under that setting.
_TF32_DTYPE = torch.float32


def _operand_dtypes() -> tuple[torch.dtype, ...]:
    """The operand dtypes of the warp MMAs: the 16-bit ones, int8 (the int8
    MMA accumulating exactly in int32) and fp32 where the dot precision
    computes it on tensor cores (tf32, or 3xTF32 under ``tf32x3``)."""
    from .mma_support import cute_fp32_dot_uses_3xtf32
    from .mma_support import cute_fp32_dot_uses_tf32

    if cute_fp32_dot_uses_tf32() or cute_fp32_dot_uses_3xtf32():
        return (*_OPERAND_DTYPES, _TF32_DTYPE, torch.int8)
    return (*_OPERAND_DTYPES, torch.int8)


def mma_dag_int_carries_ok(program: MmaDagProgram) -> bool:
    """Whether every int32 fragment is an int8 dot's result or accumulator:
    an int32 carry, dot or derived value elsewhere has no register form."""
    int_slots = mma_dag_int_slots(program)
    for loop in program.loops:
        for carry in loop.carries:
            val = carry.placeholder.meta.get("val")
            if isinstance(val, torch.Tensor) and val.dtype == torch.int32:
                if carry.slot not in int_slots:
                    return False
    for dot in program.dots:
        val = dot.node.meta.get("val")
        int_result = isinstance(val, torch.Tensor) and val.dtype == torch.int32
        int_operands = dot.a.dtype == torch.int8 and dot.b.dtype == torch.int8
        if int_result != int_operands:
            return False
    for derived in program.derived:
        val = derived.node.meta.get("val")
        if isinstance(val, torch.Tensor) and val.dtype == torch.int32:
            return False
    return True


# Scalar / vector side loads (decays, masks, scales) the per-lane loads read.
_AUX_DTYPES: tuple[torch.dtype, ...] = (torch.float32, torch.float16, torch.bfloat16)
# Side values of at most one tile dim may also be int32 (window bounds a
# mask compares against).
_SIDE_DTYPES: tuple[torch.dtype, ...] = (*_AUX_DTYPES, torch.int32)
_STORE_DTYPES: tuple[torch.dtype, ...] = (
    torch.bfloat16,
    torch.float16,
    torch.float32,
)
# What a fragment is stored as besides (a quantized result; ``vec_stores`` and
# the carries' seeds take the dtypes above only).
_FRAGMENT_STORE_DTYPES: tuple[torch.dtype, ...] = (
    *_STORE_DTYPES,
    torch.float8_e4m3fn,
)
AXIS_ROOT = "root"
AXIS_RDIM = "rdim"
AXIS_LOOP = "loop"
AXIS_LEAD = "lead"


# ---------------------------------------------------------------------------
# Fragment coordinate model (pure functions; the CPU tests prove them)
# ---------------------------------------------------------------------------


def mma_dag_frag_regs(bm: int, bn: int, warps: int) -> int:
    """fp32 words per thread of one ``bm x bn`` fragment over ``warps`` warps."""
    return (bm * bn) // (32 * warps)


def accumulator_coordinates(
    *, lane: int, am: int, an: int, j: int, wmi: int, wni: int, wtm: int, wtn: int
) -> tuple[int, int]:
    """Tile-local ``(row, col)`` of register ``j`` of atom ``(am, an)`` in
    lane ``lane`` of the warp at ``(wmi, wni)`` of the warp grid.

    ``mma.sync.m16n8k16`` C layout: lane ``(g, c) = (lane // 4, lane % 4)``
    holds rows ``g`` / ``g + 8`` (``j < 2`` / ``j >= 2``) and columns ``2c``
    / ``2c + 1`` (``j`` even / odd) of each atom.
    """
    g, c = lane // 4, lane % 4
    row = wmi * wtm + 16 * am + g + 8 * (j >= 2)
    col = wni * wtn + 8 * an + 2 * c + (j & 1)
    return row, col


def ldmatrix_lane_matrix_halves(role: str, lane: int) -> tuple[int, int]:
    """``(mn_half, k_half)`` of the 8x8 matrix lane ``lane`` supplies a row
    address for in one ``ldmatrix.x4``.

    The A fragment orders its four words (rows 0-7, k 0-7), (rows 8-15, k
    0-7), (rows 0-7, k 8-15), (rows 8-15, k 8-15); two adjacent B atoms order
    theirs (atom, k 0-7), (atom, k 8-15), (atom + 1, k 0-7), (atom + 1, k
    8-15).  Lanes ``8q .. 8q + 7`` address matrix ``q``.
    """
    q = lane // 8
    if role == "a":
        return q % 2, q // 2
    return q // 2, q % 2


def ldmatrix_lane_address(
    *,
    role: str,
    trans: bool,
    lane: int,
    mn_base: int,
    k_step: int,
    elem_bytes: int = 2,
) -> tuple[int, int]:
    """Tile-local ``(row, chunk)`` of the 16-byte packet lane ``lane``
    addresses for one ``ldmatrix.x4`` of operand ``role`` ("a" / "b").

    ``trans`` says the shared tile stores the operand with K along its rows
    (its columns run along M / N) and is read with ``ldmatrix.trans``;
    otherwise K runs along the columns.  ``mn_base`` is the first M / N
    index of the atom (pair) and ``k_step`` the 16-wide K step.
    """
    l8 = lane % 8
    mn_half, k_half = ldmatrix_lane_matrix_halves(role, lane)
    per_chunk = 16 // elem_bytes
    if trans:
        row = 16 * k_step + l8 + 8 * k_half
        chunk = (mn_base + 8 * mn_half) // per_chunk
    else:
        row = mn_base + l8 + 8 * mn_half
        chunk = (16 * k_step + 8 * k_half) // per_chunk
    return row, chunk


def emulate_ldmatrix(
    tile: Sequence[Sequence[int]],
    *,
    trans: bool,
    addresses: Sequence[tuple[int, int]],
    elem_bytes: int = 2,
) -> list[list[list[int]]]:
    """Model ``ldmatrix.x4[.trans]`` on an index tile.

    ``tile[row][col]`` holds the element identities of a shared tile whose
    columns are contiguous; ``addresses[lane]`` is the ``(row, chunk)`` each
    lane supplies.  Returns ``[lane][word][half]`` element identities: lane
    ``(g, c)`` receives row ``g``, columns ``2c``, ``2c + 1`` of each 8x8
    matrix (rows ``2c``, ``2c + 1`` of column ``g`` with ``.trans``).
    """
    per_chunk = 16 // elem_bytes
    result: list[list[list[int]]] = []
    for lane in range(32):
        g, c = lane // 4, lane % 4
        words: list[list[int]] = []
        for matrix in range(4):
            base_row, base_chunk = addresses[8 * matrix]
            base_col = base_chunk * per_chunk
            for row_lane in range(8):
                row, chunk = addresses[8 * matrix + row_lane]
                assert (row, chunk) == (base_row + row_lane, base_chunk), (
                    "the eight lanes of one matrix must address consecutive rows"
                )
            if trans:
                words.append(
                    [tile[base_row + 2 * c + h][base_col + g] for h in range(2)]
                )
            else:
                words.append(
                    [tile[base_row + g][base_col + 2 * c + h] for h in range(2)]
                )
        result.append(words)
    return result


def frag_word_blocks(
    role: str, route: str, atom: int, k_step: int
) -> list[tuple[int, int, int]]:
    """The producer register blocks ``(am, an, half)`` packed into the words
    of a register-routed operand fragment (the mirror of the emitter's
    ``emit_frag_words``): for A (``atom`` = the consumer's atom row) the
    four words of ``k_step``; for B (``atom`` = the consumer's atom column)
    the two words, K block ``kb`` being the producer's row block ``(kb // 2,
    kb % 2)`` of n-atom ``atom`` when the ``[K, N]`` fragment is transposed
    by ``movmatrix``, or n-atom ``kb`` of row block ``(atom // 2, atom % 2)``
    when an ``[N, K]`` fragment is repacked as is.
    """
    if role == "a":
        return [
            (atom, 2 * k_step, 0),
            (atom, 2 * k_step, 1),
            (atom, 2 * k_step + 1, 0),
            (atom, 2 * k_step + 1, 1),
        ]
    blocks = []
    for kb in (2 * k_step, 2 * k_step + 1):
        if route == ROUTE_MOVMATRIX:
            blocks.append((kb // 2, atom, kb % 2))
        else:
            blocks.append((atom // 2, kb, atom % 2))
    return blocks


def swizzled_chunk(row: int, chunk: int, chunks_per_row: int) -> int:
    """Python model of ``cute_warp_mma_gemm._swizzled_chunk``."""
    if chunks_per_row >= 8:
        return chunk ^ (row % 8)
    if chunks_per_row == 1:
        return chunk
    rows_per_group = 8 // chunks_per_row
    return chunk ^ ((row // rows_per_group) % chunks_per_row)


def transposed_swizzled_chunk(row: int, chunk: int, chunks_per_row: int) -> int:
    """Python model of ``cute_mma_dag_codegen._transposed_swizzle``."""
    if chunks_per_row >= 8:
        return chunk ^ (row % 8) ^ ((row // 8) % 8)
    return swizzled_chunk(row, chunk, chunks_per_row)


# ---------------------------------------------------------------------------
# Typed IR
# ---------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class Axis:
    """One tiled dimension of the kernel.

    ``root`` axes are the root grid's tile dims (block size from the config),
    ``loop`` a device loop's tile (a dot K extent per iteration, or an inner
    tile the loop's fragments are sized by), ``rdim`` a static ``:`` extent
    and ``lead`` a root block of size one (a batch coordinate, never a
    fragment dim).  ``extent`` is the full dim; ``loop`` the index (into
    ``MmaDagProgram.loops``) of the device loop a ``loop`` axis belongs to.
    """

    index: int
    block_id: int
    kind: str
    extent: int
    loop: int = -1
    # A fixed tile loop or complete root tile (``hl.tile(n, block_size=C)``):
    # the size is the kernel's, not the config's.  An ``rdim`` whose extent
    # is not a row the owner takes (``mma_dag_takes_row``) is computed over
    # its padded row (``mma_dag_padded_row``): a K of 49 has size 64.
    size: int | None = None
    # A root axis whose extent is a runtime size (a dynamic-shape kernel's
    # ``M``): ``extent`` is then the binding's size hint, which only the
    # heuristics read; every tile may be the partial last one, so the warp
    # path predicates the axis against the runtime extent
    # (``MmaDagEmitter.axis_extent``) and no block divides it.
    dynamic: bool = False
    # An ``rdim`` whose extent the config sets, a positive multiple of one
    # block size: ``(block id, multiplier)`` of ``hl.arange(q_block)``,
    # ``num_queries_per_kv * q_block``, ``pages * page_size``.  ``extent``
    # is its value under the sizes the matcher resolved (the config's when
    # planning, each block's smallest when matching without one: the facts
    # then size the axis per config, ``CuteMmaDagFacts.block_size``); a
    # multiple no block names has a negative ``block_id`` of its own.
    configured: tuple[int, int] | None = None

    def divides(self, block: int) -> bool:
        """Whether ``block`` divides the extent in every call (never for a
        dynamic extent)."""
        return not self.dynamic and self.extent % block == 0


@dataclasses.dataclass(frozen=True)
class Window:
    """An rdim tile at a runtime row offset, live below a runtime limit: a
    varlen kernel's ``x[token_base[j] + hl.arange(C), ...]`` under
    ``extra_mask=(hl.arange(C) < valid_len[j])[:, None]``.  ``offset`` and
    ``limit`` are uniform 0-d integer loads (``MmaDagProgram.scalar_loads``,
    read once per CTA); a row at or past ``limit``, or past the tensor
    dim's ``extent``, loads as zero and is not stored.

    A 2-D tile's window is its first tile dim (the rows) at a 16-byte
    multiple of a row stride: the emitter moves the tile's packets and
    pairs by whole rows and predicates them per row (``row_exists``), so a
    window on the contiguous dim, or on the second tile dim, is not
    admitted (it would misalign the packets and guard the wrong elements).
    A vector's window may be at any stride: its elements are read and
    stored one by one under per-element predicates (``bounds``)."""

    offset: Access
    limit: Access
    extent: int


@dataclasses.dataclass(frozen=True)
class RowTable:
    """A one-dim integer table a row part reads its index through (the page
    ids of a block table)."""

    fake: torch.Tensor = dataclasses.field(compare=False)
    name: str
    dtype: torch.dtype


@dataclasses.dataclass(frozen=True)
class RowPart:
    """One tensor dim behind a mapped row axis (``RowMap``): tile row ``r``
    reads the dim at ``base + (r // divisor) % extent`` -- with ``table``,
    at the index the table holds there (``key_cache[page_ids, ...]``, the
    page ids loaded from ``block_table[base + hl.arange(extent)]``).
    ``base`` is a uniform index expression; a part indexed by a leading
    group tile (``lead``) starts at the CTA's coordinate along it."""

    position: int
    stride: int
    divisor: int
    extent: int
    base: sympy.Expr
    table: RowTable | None = None
    lead: Axis | None = None
    # Whether the part's index wraps within the tile (every part but the
    # first, whose ``row // divisor`` stays below its extent).
    wraps: bool = False
    # Whether the extent is a block size multiple: one value under each
    # config (``hl.arange(pages)``), where a slice's or a tile's is the
    # tensor's.
    flex: bool = False


@dataclasses.dataclass(frozen=True)
class RowLimit:
    """Rows whose ``base + r // divisor`` is at or past ``limit`` do not
    exist: a load reads them as zero, a store drops them.  A limit comes
    from the kernel's own mask or zero fill, or from the tile mask of a
    loop over a runtime range (``_Matcher.arange_tile_loop``): ``part`` is
    then the row part whose index is the loop's tile (-1 otherwise), and
    the limit keeps or drops each element of that part whole.  ``loops``
    are the device loops the base and the bound vary in, the declaring
    loops of the lookups they read included."""

    divisor: int
    base: sympy.Expr
    limit: sympy.Expr
    loops: tuple[int, ...] = ()
    part: int = -1


@dataclasses.dataclass(frozen=True)
class RowMap:
    """How the rows of a 2-D tile reach a tensor that a view folds into
    them: ``qt = hl.load(q, [tokens, heads, hl.arange(D)], extra_mask=...)
    .flatten(0, 1)`` has ``len(tokens) * len(heads)`` rows, row ``r`` at
    token ``r // len(heads)`` and head ``r % len(heads)``.  The parts list
    the folded tensor dims in the view's order (the last varies fastest);
    the tile's columns are the tensor's contiguous dim as in any 2-D access.
    ``loops`` are the device loops a base, limit or table index varies
    with, and the loop that declares the access or its table read.  Only
    the consumers that implement the map lower such an access
    (the cp.async staging of an operand tile and the per-lane stores)."""

    parts: tuple[RowPart, ...]
    limits: tuple[RowLimit, ...]
    loops: tuple[int, ...]


@dataclasses.dataclass(frozen=True)
class RowGather:
    """How the elements along one axis of an access reach the tensor dim
    behind it: element ``r`` sits at index ``index[r]``, a one-dim integer
    value over the axis that every thread can compute by itself -- a table's
    entries (``k[b, best[b, t, tile_j], :]``), a tile at an offset
    (``q[starts[b] + tile_r.index, :]``, ``x[tile_i.index - 1, :]``) that may
    end past the tensor, where it reads zero, or a masked read of either
    (``ids[first + tile_i.index]``).  ``mask`` is the access's own
    ``extra_mask`` along the axis (None: every element is read): a load
    reads zero where it is false, a store writes nothing.  ``loads`` are the
    side loads the two read, ``loops`` the device loops they vary in, the
    loop that declares the access included.

    Only the consumers that evaluate the recipe lower such an access: in the
    warp mode the ``cp.async`` staging of an operand tile, the per-element
    side loads and the stores; in the tensor-memory mode the packets of an
    operand tile (``Tcgen05MmaDagEmitter.emit_packet_pass``) and the stores
    behind the loops (``emit_direct_store``)."""

    index: Node
    mask: Node | None
    loads: tuple[Access, ...]
    loops: tuple[int, ...]
    # No loop changes the two (the loop that declares the access may not).
    fixed: bool = False


@dataclasses.dataclass(frozen=True)
class Subscript:
    """One subscript position of a tensor access: a whole tile of ``axis``
    (``root`` / ``loop`` / ``lead`` tiles and ``:`` rdims) or a uniform
    integer expression ``expr`` over grid loop indices and the leading tile
    ids, optionally through scalar integer table loads (``loops`` lists
    address dependencies and the declaring loops of those loads;
    ``loop_dependent`` says there is at least one).  An ``axis`` subscript
    may carry a loop-invariant uniform ``offset`` over the leading tile ids
    (``x[tile_k.index + tile_c.begin * C]``): the tile's elements sit at
    ``offset`` plus the axis position, proven in bounds by the matcher; or
    a ``window`` (an rdim tile at a runtime offset, predicated per row).

    A scalar subscript that can be negative counts from the end of its dim,
    as a Python int in that place does: ``end`` is that dim's size, and the
    emitters render the entry as the generic lowering's select
    (``MmaDagEmitterBase.scalar``).  ``expr`` stays the entry as written,
    which the matchers compare, and ``end`` takes no part in a comparison
    of two subscripts."""

    kind: str  # "axis" | "scalar"
    axis: Axis | None = None
    expr: sympy.Expr | None = None
    loop_dependent: bool = False
    loops: tuple[int, ...] = ()
    offset: sympy.Expr | None = None
    window: Window | None = None
    # A grouped read uses floor(global_axis_index / divisor). Its value
    # retains the logical axis, while its physical tensor dim is smaller.
    divisor: int | None = None
    # The dim is read at computed indices, not at the axis' own positions.
    gather: RowGather | None = None
    end: sympy.Expr | None = dataclasses.field(default=None, compare=False)

    @property
    def loop_set(self) -> frozenset[int]:
        """The loops this subscript varies with."""
        if self.kind == "axis":
            assert self.axis is not None
            own = frozenset({self.axis.loop} if self.axis.loop >= 0 else ())
            return own if self.gather is None else own | set(self.gather.loops)
        return frozenset(self.loops)


@dataclasses.dataclass(frozen=True)
class Access:
    """A load or store of a tensor argument at admitted subscripts.

    ``dims`` are the axes of the accessed value's dims in positional order
    (one per non-scalar subscript, lead axes included); ``tile_dims`` the
    fragment-sized ones (lead axes dropped).
    """

    node: Node
    # Excluded from ``__eq__``: from Python 3.13 the generated ``__eq__``
    # compares field by field, and a tensor ``==`` is elementwise.  The node
    # determines the fake value anyway.
    fake: torch.Tensor = dataclasses.field(compare=False)
    name: str
    strides: tuple[int, ...]
    subscripts: tuple[Subscript, ...]
    dims: tuple[Axis, ...]
    # Element stride of the tensor dim behind each value dim (positional:
    # the two ``:`` dims of ``w[idx, i, :, :]`` share one axis when D == C).
    dim_strides: tuple[int, ...] = ()
    # A load's slot in ``Config.load_eviction_policies`` (the n-th load
    # without an explicit policy in program order, as the ordinary lowering
    # numbers its sites); None for a store.
    eviction_slot: int | None = None
    # Explicit logical coordinates for a rank-one physical storage view.
    # This is not an affine tensor layout: dim_strides/subscripts are empty,
    # and only a consumer implementing the map may lower the access.
    index_map: SeparableIndexMap | None = None
    # The rows of a 2-D tile folded over several tensor dims (``RowMap``):
    # ``dims`` are the row axis and the contiguous column axis, the folded
    # dims' subscripts are scalar zeros (their indices are the map's) and
    # the row's entry of ``dim_strides`` is 0, which no consumer may use.
    row_map: RowMap | None = None

    @property
    def dtype(self) -> torch.dtype:
        return self.fake.dtype

    @property
    def grouped(self) -> bool:
        """Whether a logical axis gathers groups of a smaller physical dim."""
        return any(subscript.divisor is not None for subscript in self.subscripts)

    @property
    def gather(self) -> tuple[int, RowGather] | None:
        """The value dim read at computed indices and its recipe (None: the
        access has none)."""
        position = 0
        for subscript in self.subscripts:
            if subscript.kind != "axis":
                continue
            if subscript.gather is not None:
                return position, subscript.gather
            position += 1
        return None

    @property
    def tile_dims(self) -> tuple[Axis, ...]:
        return tuple(axis for axis in self.dims if axis.kind != AXIS_LEAD)

    @property
    def tile_dim_strides(self) -> tuple[int, ...]:
        """Element strides of ``tile_dims`` (lead dims dropped)."""
        if self.index_map is not None:
            raise _NotMine
        return tuple(
            stride
            for axis, stride in zip(self.dims, self.dim_strides, strict=True)
            if axis.kind != AXIS_LEAD
        )

    @property
    def repeated_axes(self) -> bool:
        """Whether one axis indexes two dims (a ``[C, C]`` tile over one rdim)."""
        return len(set(self.dims)) != len(self.dims)

    def stride_of(self, axis: Axis) -> int:
        """Element stride of the tensor dim ``axis`` indexes (the axis must
        index exactly one dim; positional lookups use ``stride_at``)."""
        if self.index_map is not None:
            raise _NotMine
        strides = [
            stride
            for subscript, stride in zip(self.subscripts, self.strides, strict=True)
            if subscript.kind == "axis" and subscript.axis is axis
        ]
        if len(strides) != 1:
            raise KeyError(axis)
        return strides[0]

    def subscript_index(self, position: int) -> int:
        """The subscript (tensor dim) behind value dim ``position``."""
        if self.index_map is not None:
            raise _NotMine
        axis_positions = [
            index
            for index, subscript in enumerate(self.subscripts)
            if subscript.kind == "axis"
        ]
        return axis_positions[position]

    def stride_at(self, position: int) -> int:
        """Element stride of the tensor dim behind value dim ``position``."""
        if self.index_map is not None:
            raise _NotMine
        return self.dim_strides[position]

    @property
    def tile_positions(self) -> tuple[int, ...]:
        """Value dim positions of the fragment-sized dims."""
        return tuple(
            index for index, axis in enumerate(self.dims) if axis.kind != AXIS_LEAD
        )

    @property
    def windows(self) -> tuple[tuple[int, Window], ...]:
        """The windowed dims: (value dim position, window)."""
        result = []
        position = 0
        for subscript in self.subscripts:
            if subscript.kind != "axis":
                continue
            if subscript.window is not None:
                result.append((position, subscript.window))
            position += 1
        return tuple(result)

    def window_at(self, position: int) -> Window | None:
        """The window of value dim ``position`` (None: not windowed)."""
        return dict(self.windows).get(position)

    def tile_window(self, tile_position: int) -> Window | None:
        """The window of fragment-sized dim ``tile_position``."""
        return self.window_at(self.tile_positions[tile_position])

    @property
    def loops(self) -> frozenset[int]:
        """The device loops the access varies with (empty: loop-invariant)."""
        result: frozenset[int] = frozenset()
        for subscript in self.subscripts:
            result |= subscript.loop_set
        if self.row_map is not None:
            result |= frozenset(self.row_map.loops)
        return result


@dataclasses.dataclass(frozen=True)
class Operand:
    """One dot operand: the shared tile it is read from and how.

    The tile is either a 2-D load (``load``; ``pointwise`` says a pointwise
    DAG sits between the load and the operand value) or a fragment
    (``frag``: a carry, a finished accumulator, an earlier dot result or a
    derived value).  ``swap`` says the operand *value* is the source read
    transposed (for a fragment: relative to the registers, so a transposed
    producer is folded in); ``flip`` says the dot is emitted transposed and
    the operand's logical ``(M, K)`` / ``(K, N)`` dims are the value's dims
    swapped; ``trans`` says the operand's K dim runs along the shared tile's
    rows, so it is read with ``ldmatrix.trans``.  ``aux_loads`` are the
    vector / scalar loads the pointwise DAG reads.
    """

    role: str  # "a" | "b"
    kind: str  # "load" | "frag"
    value: Node
    load: Access | None
    frag: Node | None
    pointwise: bool
    swap: bool
    rows: Axis
    cols: Axis
    trans: bool
    aux_loads: tuple[Access, ...]
    # Exchange tiles are shared between operands with the same source and
    # the same pointwise chain (``dA`` read straight and transposed).
    chain_key: tuple[object, ...]
    flip: bool = False
    # Position of the shared tile's rows among the source's two tile dims
    # (the columns are the other one); the dims may share one axis.
    rows_pos: int = 0
    # The shared tile holds the operand transposed relative to its source
    # (an fp32 B operand whose K would run along the rows: stored [N, K] so
    # ``ldmatrix`` serves the tf32 fragments; the pass / exchange writes
    # scatter).  ``rows`` / ``cols`` and ``trans`` describe the stored tile.
    transposed_tile: bool = False
    # The axis of each dim of ``value`` (None for a size-1 dim): the frame
    # of the coordinates a pass evaluates the value at.
    dims: tuple[Axis | None, ...] = ()
    # An int8 operand computed from a byte tile by a chain ``swar_byte_ops``
    # takes four bytes at a time: its shared tile holds the source bytes as
    # loaded (one tile for every such chain over the same source, the
    # ``chain_key``), and each lane rewrites its fragment words in
    # registers between the ``ldmatrix`` and the MMA.
    register_convert: bool = False

    @property
    def cols_pos(self) -> int:
        return 1 - self.rows_pos

    @property
    def logical_swap(self) -> bool:
        """Whether the logical operand is the registers / tile transposed:
        a fragment ``[K, M]`` feeding A or ``[N, K]`` feeding B."""
        return self.swap != self.flip

    @property
    def dtype(self) -> torch.dtype:
        return cast("torch.Tensor", self.value.meta["val"]).dtype


@dataclasses.dataclass(frozen=True)
class Dot:
    """``result = dot(a, b, acc)`` with its fragment slot assignment.

    ``acc`` is None, a fragment leaf, or a pointwise DAG over one fragment
    leaf (``acc_frag``); ``slot`` is the register slot of the result (the
    accumulator's own slot when the dot accumulates in place).
    ``transposed`` says the orientation rule applies: the registers hold the
    transposed product (``rows`` / ``cols`` are the emitted dims and ``a`` /
    ``b`` the FX operands with their roles swapped), because every consumer
    reads the result transposed.
    """

    node: Node
    a: Operand
    b: Operand
    acc: Node | None
    acc_frag: Node | None
    acc_slot: int | None
    rows: Axis
    cols: Axis
    k: Axis
    region: str  # "loop" | "epilogue"
    slot: int
    transposed: bool = False
    # The device loop whose body holds the dot (-1: the root region).
    loop: int = -1
    # Register vectors read while materializing the accumulator expression.
    acc_vecs: tuple[Node, ...] = ()


@dataclasses.dataclass(frozen=True)
class Derived:
    """A fragment defined by a pointwise DAG over several fragment leaves
    (``frags``, all in the slot's layout) and 2-D tiles loaded at the
    fragment coordinates (``loads``): ``vnew = u - dot(w, h)``, ``dS = dS -
    dot(w^T, dv)``, or over tiles alone (``dk = dk_as + d_ba * beta``, a
    fresh accumulator seed).  ``slot`` is the register slot it is
    materialized in (an input's slot when that input dies here)."""

    node: Node
    slot: int
    frags: tuple[Node, ...]
    loads: tuple[Access, ...]
    aux_loads: tuple[Access, ...]
    rows: Axis
    cols: Axis
    loop: int = -1
    vecs: tuple[Node, ...] = ()
    # The registers hold the FX value's dims swapped, as those of its sources
    # do (products that are only read transposed are emitted transposed).
    transposed: bool = False


@dataclasses.dataclass(frozen=True)
class Store:
    """A store of a fragment-derived value; ``frag`` is the fragment leaf,
    ``swap`` says the store's tile dims are the fragment's swapped."""

    access: Access
    value: Node
    frag: Node
    swap: bool
    region: str
    # Loop stores: "carry_in" (the carry's value at loop entry, hoisted to
    # the iteration top) or "body" (a dot / derived value at its program
    # point); "epilogue" after the loop.
    source: str
    loop: int = -1


@dataclasses.dataclass(frozen=True)
class Carry:
    """One loop-carried fragment: its init (``init``: a 2-D load, seeded as
    loaded or, with ``init_value``, through a pointwise value over it
    evaluated per register; ``init_frag``: a fragment of the enclosing
    region, the accumulator of an earlier loop carried on, or with
    ``init_value`` a pointwise value over it evaluated per register;
    neither: zeros), the body placeholder, the body output (copied into the
    slot at the iteration end when computed elsewhere) and the phi after
    the loop."""

    slot: int
    init: Access | None
    placeholder: Node
    output: Node
    phi: Node
    rows: Axis
    cols: Axis
    init_frag: Node | None = None
    init_value: Node | None = None
    # The scalar / vector loads the init value reads.
    init_aux: tuple[Access, ...] = ()


@dataclasses.dataclass(frozen=True)
class VecCarry:
    """A loop-carried fp32 vector (``[1, C]``, varying along one axis) in
    vector slot ``slot``: a scalar fill at entry, an earlier loop's vector
    (``init_vec``) carried on, or a vector from memory (``init_value``: a bias
    that a fast-weight recurrence steps beside its matrix), a pointwise value
    over the loads ``init_aux`` evaluated per register.  An ``identity`` carry
    passes through the loop unchanged (a gradient accumulator of a decay mode
    the kernel does not run) and needs no registers (``slot`` is -1)."""

    slot: int
    placeholder: Node
    init: Node
    output: Node
    phi: Node
    identity: bool
    init_vec: Node | None = None
    init_fill: float = 0.0
    init_value: Node | None = None
    init_aux: tuple[Access, ...] = ()


@dataclasses.dataclass(frozen=True)
class VecSlot:
    """A vector register set: ``axis`` is the dim it varies along,
    ``orient`` whether that is the rows (``sum(-1)``) or the columns
    (``sum(-2)``) of the fragments reduced into it; a ``scalar`` slot (no
    axis) is one value every lane holds."""

    axis: Axis | None
    # A scalar-filled carry starts "pending" in the matcher until a vector
    # operation links it to a reduction's layout. Programs have no pending slots.
    orient: str  # "rows" | "cols" | "scalar" | "pending"


@dataclasses.dataclass(frozen=True)
class Reduce:
    """A sum or maximum along one of the last two dims of a pointwise value over one
    fragment leaf (``frag``, in the registers; aux loads beside it) into
    vector slot ``slot``: each lane reduces its registers along the reduced
    dim, the quad / octet shuffles complete the warp's part and the warp
    grid's other split goes through shared memory.  With ``vec`` set the
    value is a vector reduced to a scalar."""

    node: Node
    value: Node
    frag: Node | None
    orient: str
    slot: int
    aux_loads: tuple[Access, ...]
    loop: int = -1
    vec: Node | None = None
    kind: Literal["sum", "max", "min"] = "sum"
    vecs: tuple[Node, ...] = ()


@dataclasses.dataclass(frozen=True)
class Scan:
    """``hl.cumsum(value, dim, reverse)`` (an ``_associative_scan`` whose
    combine function is one ``add``) of a pointwise value over one fragment
    leaf (``frag``; aux loads beside it) along the fragment's rows: an
    inclusive prefix sum down (``reverse``: up) every column, a fragment of
    its own in ``slot`` (the input's when it dies here).  Each lane's octet
    scans its rows with up / down shuffles, the atoms and halves chain the
    carry, and the warps along the split meet in the scratch tile."""

    node: Node
    value: Node
    frag: Node
    orient: str  # "rows"
    slot: int
    aux_loads: tuple[Access, ...]
    reverse: bool
    loop: int = -1


@dataclasses.dataclass(frozen=True)
class VecOp:
    """A pointwise vector value over vector leaves (``vecs``: carries,
    reductions, earlier ops) and aux loads, materialized in vector slot
    ``slot`` (an input's when that input dies here)."""

    node: Node
    slot: int
    vecs: tuple[Node, ...]
    aux_loads: tuple[Access, ...]
    loop: int = -1


@dataclasses.dataclass(frozen=True)
class VecStore:
    """A store of a vector value (``[1, C]`` fp32): the lanes holding each
    element once write it (``c == 0`` of the first warp column for a row
    vector); thread 0 stores a scalar."""

    access: Access
    value: Node
    vec: Node
    loop: int = -1


@dataclasses.dataclass(frozen=True)
class Loop:
    """One device loop of the program and its body region.

    ``axes`` are the loop's tile axes (empty for ``hl.grid`` / fixed-step
    loops, whose index is ``symbol``), ``carries`` its fragment carries,
    ``steps`` the body in program order (dots, derived values, stores and
    nested loops).  An ``innermost`` loop stages its operand tiles through
    the cp.async ring; an outer loop issues its tiles once per iteration.
    """

    index: int
    parent: int
    depth: int
    node: Node
    graph_id: int
    axes: tuple[Axis, ...]
    symbol: sympy.Symbol | None
    begin: object
    end: object
    carries: tuple[Carry, ...]
    vec_carries: tuple[VecCarry, ...]
    steps: tuple[Step, ...]
    innermost: bool
    # A single-axis tile loop whose ``hl.tile`` bound varies with the CTA's
    # root tile coordinates: the bound over the ``bound_symbol``
    # placeholders, else None.  The axis' ``extent`` is the bound's largest
    # value; the loop's trip count is the bound in block steps, per CTA
    # (``loop_bound_range``).
    tile_end: sympy.Expr | None = None
    # A tile loop over a uniform runtime range whose tile no access indexes
    # (``for tile_p in hl.tile(first, last, block_size=pages)`` reading
    # ``tile_p.begin`` alone): it walks ``begin`` to ``end`` in steps of
    # ``step`` (a block size expression), ``symbol`` is the trip's ordinal
    # and the emitted loop counts ``ceil((end - begin) / step)`` trips from
    # zero.  None: a grid loop of step one or a tile loop over its axes.
    step: sympy.Expr | None = None
    # Such a loop whose range the matcher proved to be a whole number of
    # steps (``analysis.whole_range``), so that its folded tiles take no
    # tile mask.  The proof takes the kernel's integer arithmetic exactly;
    # the emitter asserts the property where the loop runs, and a range
    # that breaks it stops the kernel instead of staging a tile past it.
    whole_trips: bool = False

    @property
    def varying_end(self) -> bool:
        """Whether the bound differs over the CTAs, or leaves the kernel's own
        fixed block a partial last trip.  The end of a searched block no size
        divides is neither: the vertical chain of the tensor-memory mode runs
        such tails itself."""
        return self.tile_end is not None and not (
            self.tile_end.is_Integer and self.axes[0].size is None
        )

    @property
    def carry_placeholders(self) -> frozenset[Node]:
        return frozenset(carry.placeholder for carry in self.carries)

    @property
    def small_carries(self) -> tuple[VecCarry, ...]:
        """The vector carries (the name the single-loop gate uses)."""
        return self.vec_carries

    @property
    def nested(self) -> tuple[Loop, ...]:
        return tuple(step for step in self.steps if isinstance(step, Loop))

    @property
    def static_trip(self) -> int | None:
        if isinstance(self.begin, int) and isinstance(self.end, int):
            return self.end - self.begin
        return None


Step = Dot | Derived | Store | Reduce | Scan | VecOp | VecStore | Loop


@dataclasses.dataclass(frozen=True)
class MmaDagProgram:
    """The matched MMA dataflow program (config-free).

    The root region ``body`` holds the root graph's steps in program order
    (loops included); ``loops`` lists every device loop in pre-order.  The
    single-loop fields (``loop_node`` .. ``epilogue_order``) describe the
    single-loop shape (one loop, an epilogue) for the tcgen05 mode, which
    admits only ``simple`` programs; a loop-less program (every step in
    the root region: dots over tiles staged once per CTA, derived values,
    reductions, stores) leaves them empty (``loop_node`` None, the ids -1).
    """

    root_graph_id: int
    loop_graph_id: int
    loop_node: Node | None
    loop_axis: Axis | None
    loop_block_id: int
    loop_symbol: sympy.Symbol | None
    begin: object
    end: object
    axes: tuple[Axis, ...]
    carries: tuple[Carry, ...]
    dots: tuple[Dot, ...]
    stores: tuple[Store, ...]
    # Fragment slot -> (rows, cols) axes, carries first.
    slots: tuple[tuple[Axis, Axis], ...]
    # Fragment leaf node -> slot (placeholders, phis, loop outputs, dots,
    # derived values).
    frag_slots: dict[Node, int]
    # The (first) loop body in program order: dots, derived values and body
    # stores (carry snapshots are hoisted to the iteration top by the
    # emitter).
    steps: tuple[Dot | Derived | Store, ...] = ()
    derived: tuple[Derived, ...] = ()
    loops: tuple[Loop, ...] = ()
    body: tuple[Step, ...] = ()
    # Loop placeholders that alias a value of the enclosing region (read-only
    # loop inputs) -> that value.
    aliases: dict[Node, Node] = dataclasses.field(default_factory=dict)
    # Fragment or vector leaf (dot, derived value, reduction, vector op,
    # carry placeholder, phi) -> its defining region (-1: the root region).
    frag_regions: dict[Node, int] = dataclasses.field(default_factory=dict)
    # Vector slots and the vector leaves (carry placeholders, phis,
    # reductions, vector ops) in them.
    vec_slots: tuple[VecSlot, ...] = ()
    vec_leaves: dict[Node, int] = dataclasses.field(default_factory=dict)
    reduces: tuple[Reduce, ...] = ()
    vec_ops: tuple[VecOp, ...] = ()
    vec_stores: tuple[VecStore, ...] = ()
    # Prefix sums of fragments along their rows (fragments of their own).
    scans: tuple[Scan, ...] = ()
    # Vector slot -> the fragment slots whose warp split it follows (the
    # component of carries / ops / reductions it belongs to).
    vec_frag_slots: dict[int, tuple[int, ...]] = dataclasses.field(default_factory=dict)
    # ``tile.index`` values (``tile.index[None, :]``) -> their root axis.
    tile_index_loads: dict[Node, Axis] = dataclasses.field(default_factory=dict)
    # Derived fragments that are a pointwise chain over loaded tiles alone,
    # read by nothing but dot operands of their own innermost loop (root
    # node -> the chain's derived steps, leaves first): the ``pass`` route
    # of ``cute_mma_dag_derived`` writes such an operand's tile straight
    # from the staged source tiles (``mma_dag_pass_chains``).
    pass_chains: dict[Node, tuple[Derived, ...]] = dataclasses.field(
        default_factory=dict
    )
    # Declared integer tunables retain their config identity, not a default or
    # size hint. Semantic matchers can consume these without an active compiler.
    config_scalars: dict[sympy.Symbol, ConfigValueExpression] = dataclasses.field(
        default_factory=dict
    )
    config_fragments: dict[str, ConfigSpecFragment] = dataclasses.field(
        default_factory=dict
    )
    # Uniform scalars that are the sum of a one-dim integer recipe over
    # ``hl.arange(E)`` (the rank of a block among per-sequence starts: node
    # -> ``E``), and the masked or whole one-dim loads those recipes read
    # (load -> its mask, or None): every thread of the CTA runs the ``E``
    # elements once, ahead of the access bases that index with the sum.
    scalar_reductions: dict[Node, int] = dataclasses.field(default_factory=dict)
    reduction_loads: dict[Node, Node | None] = dataclasses.field(default_factory=dict)
    # ``x.repeat_interleave(G)`` values the pointwise recipes read
    # (``_Matcher.repeat_source``): node -> ``(x, G)``; element ``r`` is
    # ``x[r // G]``.
    repeats: dict[Node, tuple[Node, int]] = dataclasses.field(default_factory=dict)
    # The predicate of a root ``if`` that holds every step of the program
    # (``if q_block_offset < query_len:`` around the whole body): a uniform
    # Boolean the CTA evaluates once, after its uniform scalars; a CTA whose
    # predicate is false runs nothing.  None: the body is unconditional.
    guard: Node | None = None

    @property
    def dtype(self) -> torch.dtype:
        return self.dots[0].a.dtype

    @property
    def region_forms(self) -> bool:
        """Whether the program has a form the warp emitter and the
        tensor-memory region renderer lower, and the single-loop
        tensor-memory emitter does not: a root guard, a scalar reduction, a
        tile loop over a runtime range, a row-mapped access or a row axis
        the config sizes."""
        return bool(
            self.guard is not None
            or self.scalar_reductions
            or any(loop.step is not None for loop in self.loops)
            or any(access.row_map is not None for access in self.accesses)
            or any(axis.configured is not None for axis in self.axes)
        )

    def tiled_axes(self) -> frozenset[int]:
        """The axes (by index) some tile runs along: the dims of the
        accesses, the fragment slots and the dots' K extents.  An rdim that
        only a row map folds into a tile's rows (the head group of
        ``q[tokens, heads, :].flatten(0, 1)``) is not one."""
        return frozenset(
            {axis.index for access in self.accesses for axis in access.dims}
            | {axis.index for slot in self.slots for axis in slot}
            | {dot.k.index for dot in self.dots}
        )

    @property
    def windowed(self) -> bool:
        """Whether some access is a window (rows at a runtime offset under a
        runtime limit): the warp mode predicates them per row; the tcgen05
        region renderer lands a windowed load's box at the offset and masks
        its reads by the limit (``tcgen05_facts`` says which programs)."""
        return any(access.windows for access in self.accesses)

    @property
    def windowed_stores(self) -> bool:
        """Whether some store is a window (its rows past the limit dropped):
        the warp emitter's guarded stores only."""
        return any(store.access.windows for store in self.stores) or any(
            step.access.windows for step in self.vec_stores
        )

    def chain_root(self, operand: Operand) -> Node | None:
        """The pass chain root a fragment operand reads (None: not one)."""
        if operand.frag is None:
            return None
        root = self.resolve(operand.frag)
        return root if root in self.pass_chains else None

    def chain_loads(self, root: Node) -> tuple[Access, ...]:
        """The 2-D tiles a pass chain reads, one entry per load node."""
        seen: dict[Node, Access] = {}
        for derived in self.pass_chains[root]:
            for access in derived.loads:
                seen.setdefault(access.node, access)
        return tuple(seen.values())

    @property
    def elem_bytes(self) -> int:
        return self.dtype.itemsize

    @property
    def simple(self) -> bool:
        """The single-loop shape: one innermost loop over at most one tile axis
        carrying fragments (seeded with zeros, a tile as loaded or a
        fragment value; a pointwise value over a loaded tile is the region
        renderer's), every loop operand staged per iteration, derived values
        over fragments, then an epilogue."""
        if len(self.loops) != 1:
            return False
        loop = self.loops[0]
        return (
            loop.innermost
            and len(loop.axes) <= 1
            and not loop.small_carries
            and bool(loop.carries)
            and all(
                carry.init is None or carry.init_value is None for carry in loop.carries
            )
            and all(
                self.is_ring(dot, operand)
                for dot in self.dots
                if dot.loop == 0
                for operand in (dot.a, dot.b)
                if operand.load is not None
            )
            and all(derived.frags for derived in self.derived)
        )

    @property
    def lead_axes(self) -> tuple[Axis, ...]:
        return tuple(axis for axis in self.axes if axis.kind == AXIS_LEAD)

    @property
    def tunable_axes(self) -> tuple[Axis, ...]:
        return tuple(axis for axis in self.axes if axis.kind in (AXIS_ROOT, AXIS_LOOP))

    def dots_in(self, region: str) -> tuple[Dot, ...]:
        return tuple(dot for dot in self.dots if dot.region == region)

    def stores_in(self, region: str) -> tuple[Store, ...]:
        return tuple(store for store in self.stores if store.region == region)

    @property
    def carry_placeholders(self) -> frozenset[Node]:
        return frozenset(carry.placeholder for carry in self.carries)

    def frag_operands(self, region: str) -> tuple[tuple[Dot, Operand], ...]:
        return tuple(
            (dot, operand)
            for dot in self.dots_in(region)
            for operand in (dot.a, dot.b)
            if operand.kind == "frag"
        )

    def early_exchange(self, dot: Dot, operand: Operand) -> bool:
        """Whether a fragment operand of a loop dot reads that loop's carry
        at loop entry: its exchange tile is written before the iteration
        barrier (double-buffered by iteration parity) instead of behind its
        own."""
        return (
            dot.loop >= 0
            and operand.kind == "frag"
            and operand.frag in self.loops[dot.loop].carry_placeholders
        )

    def level(self, access: Access) -> int:
        """The innermost loop ``access`` varies with (-1: loop-invariant)."""
        loops = access.loops
        if not loops:
            return -1
        return max(loops, key=lambda index: self.loops[index].depth)

    def is_ring(self, dot: Dot, operand: Operand) -> bool:
        """Whether a load operand rides its dot's cp.async ring: the dot sits
        in an innermost loop and the tile varies with that loop.  Other
        loads are staged once per iteration of the loop they vary with (or
        once per CTA)."""
        return (
            operand.load is not None
            and dot.loop >= 0
            and self.loops[dot.loop].innermost
            and self.level(operand.load) == dot.loop
        )

    def ring_derived_load(self, derived: Derived, access: Access) -> bool:
        return (
            derived.loop >= 0
            and self.loops[derived.loop].innermost
            and self.level(access) == derived.loop
        )

    def fixed_derived_load(self, derived: Derived, access: Access) -> bool:
        """Whether ``access`` is a loop-invariant 2-D tile of a derived value
        outside every loop (an epilogue's residual term): staged once in the
        root frame ahead of the loops instead of loaded per lane after
        them."""
        return derived.loop < 0 and not access.loops and len(access.tile_dims) == 2

    def loop_has_ring(self, loop: int) -> bool:
        """Whether innermost loop ``loop`` reads a tile that varies with it,
        which the cp.async ring can stage if packets fit
        (``MmaDagPlan.has_async_tiles``).  Its exchange tiles of the carry at
        entry are then double-buffered by iteration parity; without such a tile
        the trailing barrier of every iteration orders them."""
        return any(
            self.is_ring(dot, operand)
            for dot in self.dots
            if dot.loop == loop
            for operand in (dot.a, dot.b)
        ) or any(
            self.ring_derived_load(derived, access)
            for derived in self.derived
            if derived.loop == loop
            for access in derived.loads
        )

    def staged_ahead_of_loops(self, key: tuple[object, ...]) -> bool:
        """Whether the once-per-CTA staged tile with sharing key ``key`` is
        first read -- so its per-element pass runs -- ahead of the first
        loop's ring prologue: by a root dot before the first loop or by a
        dot inside that loop (the emitter settles a segment's tiles before
        running it).  The raw source tile of such a converted operand is
        dead once the loops start and may overlay their frames."""
        first_loop = next(
            (step.index for step in self.body if isinstance(step, Loop)), None
        )
        for step in self.body:
            if isinstance(step, Dot):
                if any(operand.chain_key == key for operand in (step.a, step.b)):
                    return True
            elif isinstance(step, Loop):
                return any(
                    operand.chain_key == key
                    for dot in self.dots
                    if dot.loop >= 0 and first_loop in self.enclosing_loops(dot.loop)
                    for operand in (dot.a, dot.b)
                )
        return False

    def read_within_one_root_segment(self, key: tuple[object, ...]) -> bool:
        """Whether every dot reading the operand tile with sharing key ``key``
        is a root dot, all in one run of root steps between two loops: a
        tile written for them is dead once the next loop starts and may
        overlay the loops' frames."""
        readers = [
            dot
            for dot in self.dots
            if any(operand.chain_key == key for operand in (dot.a, dot.b))
        ]
        if not readers or any(dot.loop >= 0 for dot in readers):
            return False
        positions = [
            index
            for index, step in enumerate(self.body)
            if isinstance(step, Dot) and any(step.node is dot.node for dot in readers)
        ]
        if len(positions) != len(readers):
            return False
        return not any(
            isinstance(step, Loop)
            for step in self.body[min(positions) : max(positions)]
        )

    def enclosing_loops(self, loop: int) -> list[int]:
        """Loop ``loop`` and the loops it is nested in, innermost first."""
        result = []
        while loop >= 0:
            result.append(loop)
            loop = self.loops[loop].parent
        return result

    def operand_frame(self, dot: Dot, operand: Operand) -> int:
        """The shared-memory frame of the operand's tile: a ring tile's loop,
        a staged load's level, an exchange tile's writing region (the dot's
        loop for its carry at entry, else the producing fragment's region)."""
        if operand.load is not None:
            return dot.loop if self.is_ring(dot, operand) else self.level(operand.load)
        assert operand.frag is not None
        if self.early_exchange(dot, operand):
            return dot.loop
        return self.frag_regions.get(self.resolve(operand.frag), -1)

    def resolve(self, node: Node) -> Node:
        """``node`` through its ``_new_var`` copies, ``_mask_to`` (an identity
        on whole tiles) and loop placeholders aliasing a value of the
        enclosing region."""
        return _resolve(node, self.aliases)

    def dots_along(self, axis: Axis) -> tuple[Dot, ...]:
        """The dots that contract over ``axis``."""
        return tuple(dot for dot in self.dots if dot.k is axis)

    @property
    def accesses(self) -> tuple[Access, ...]:
        result: list[Access] = []
        for carry in self.carries:
            if carry.init is not None:
                result.append(carry.init)
            result.extend(carry.init_aux)
        for loop in self.loops:
            for vec_carry in loop.vec_carries:
                result.extend(vec_carry.init_aux)
        for dot in self.dots:
            for operand in (dot.a, dot.b):
                if operand.load is not None:
                    result.append(operand.load)
                result.extend(operand.aux_loads)
            result.extend(self.acc_loads.get(dot.node, ()))
        for derived in self.derived:
            result.extend(derived.loads)
            result.extend(derived.aux_loads)
        result.extend(store.access for store in self.stores)
        result.extend(self.store_aux_loads)
        for reduce in self.reduces:
            result.extend(reduce.aux_loads)
        for op in self.vec_ops:
            result.extend(op.aux_loads)
        for scan in self.scans:
            result.extend(scan.aux_loads)
        result.extend(store.access for store in self.vec_stores)
        result.extend(self.scalar_loads)
        result.extend(self.index_loads.values())
        seen: dict[Node, Access] = {}
        while result:
            # (The loads behind a computed index are accesses of their own.)
            behind: list[Access] = []
            for access in result:
                if access.node not in seen:
                    seen[access.node] = access
                    if access.gather is not None:
                        behind.extend(access.gather[1].loads)
            result = behind
        return tuple(seen.values())

    @property
    def side_tensors(self) -> tuple[tuple[torch.Tensor, str], ...]:
        """The tensors the program reads outside its accesses: the tables
        the row maps read their indices through and the one-dim loads of
        the scalar reductions' recipes (fake tensor, argument name).  Read
        ahead of the stores like every load."""
        from .fx_matcher import _host_tensor_ref

        result: dict[str, torch.Tensor] = {}
        for access in self.accesses:
            if access.row_map is None:
                continue
            for part in access.row_map.parts:
                if part.table is not None:
                    result.setdefault(part.table.name, part.table.fake)
        for node in self.reduction_loads:
            ref = _host_tensor_ref(node.args[0])
            assert ref is not None
            result.setdefault(ref.name, ref.fake)
        return tuple((fake, name) for name, fake in result.items())

    # Vector / scalar loads of the accumulator rescales and the store values
    # are attached after construction (they need the whole program).
    acc_loads: dict[Node, tuple[Access, ...]] = dataclasses.field(default_factory=dict)
    store_aux_loads: tuple[Access, ...] = ()
    # Uniform integer scalars read from tensors -- a varlen walk's loop
    # bounds, a window's row offset and limit: loads at subscripts uniform
    # over the leading tiles, read once per CTA ahead of the loops.
    scalar_loads: tuple[Access, ...] = ()
    # Invariant integer expression DAGs used as loop bounds, in dependency
    # order. Their loads and induction retain the FX integer width.
    uniform_values: tuple[Node, ...] = ()
    # Uniform integer expressions used inside pointwise recipes, possibly
    # depending on the current device-loop indices.
    aux_indices: dict[Node, sympy.Expr] = dataclasses.field(default_factory=dict)
    # Uniform integer table reads used as tensor subscripts. A read retains
    # the loops its own address depends on, so operand staging reads the
    # index for the same iteration (including a prefetched future one).
    index_loads: dict[sympy.Symbol, Access] = dataclasses.field(default_factory=dict)
    # Typed scalar index expressions are separate from invariant bounds: their
    # tensor nodes retain INT32/INT64 wrapping and may read a future iteration.
    index_values: dict[sympy.Symbol, Node] = dataclasses.field(default_factory=dict)
    # The device loops an index value depends on, the declaring loops of the
    # lookups it reads included (``_Matcher.index_load_loops``): a value
    # with one is not evaluated ahead of that loop.
    index_value_loops: dict[Node, tuple[int, ...]] = dataclasses.field(
        default_factory=dict
    )
    index_exprs: dict[Node, sympy.Expr] = dataclasses.field(default_factory=dict)
    # Vector leaf -> the 2-D dim it is read along (``v[:, None]``: 0), where
    # the dim is positional (a slot over one axis, ``rows is cols``).
    vec_positions: dict[Node, int] = dataclasses.field(default_factory=dict)
    # One-dim tile load -> the 2-D dims it is read along through a
    # ``v[:, None]`` / ``v[None, :]`` subscript (sorted; absent: an implicit
    # trailing broadcast, the last dim), where an operand tile's two dims
    # are one axis (``mma_dag_aux_records``).
    aux_positions: dict[Node, tuple[int, ...]] = dataclasses.field(default_factory=dict)
    # The epilogue's dots and stores in program order (their FX nodes).
    epilogue_order: tuple[Node, ...] = ()


@dataclasses.dataclass(frozen=True)
class AxisFacts:
    block_id: int
    kind: str
    extent: int
    # The device loop (index into ``CuteMmaDagFacts.loops``) a loop axis
    # tiles (-1 otherwise).
    loop: int = -1
    # Whether a root tile may overshoot the extent (``extent % size != 0``:
    # the last CTA's rows past the extent are zero-filled operand rows and
    # zero side loads, their stores dropped).  See ``ragged_root_axes``.
    ragged: bool = False
    # The block size of a fixed tile loop or complete root, the padded row of
    # an rdim (``Axis.size``), or one for a root axis of one element that the
    # frontend tiles by one whatever the config says
    # (``LoopSpecBlockSizeSource.tiles_by_one``); None for an axis the config
    # sizes.
    fixed: int | None = None
    # The smallest block of a ragged contiguous dim: its CTAs must start at
    # whole moves of the accesses along it (``ragged_min_blocks``).
    min_block: int = 1
    # A root axis whose last tile may be partial at a block that does not
    # divide the extent (``tail_root_axes``): the smallest such block (0:
    # whole tiles only, unless ``ragged``).
    tail: int = 0
    # A runtime extent (``Axis.dynamic``): ``extent`` is a size hint.
    dynamic: bool = False
    # An rdim the config sizes (``Axis.configured``): the block whose size
    # it is a multiple of, and the multiplier.  ``extent`` and ``fixed``
    # are then its values at that block's smallest size.
    configured: tuple[int, int] | None = None
    # A loop axis whose last trip may be partial (``ragged_loop_axes``).
    partial: bool = False

    def divides(self, block: int) -> bool:
        """Whether ``block`` divides the extent in every call (never for a
        dynamic extent)."""
        return not self.dynamic and self.extent % block == 0

    @property
    def tunable(self) -> bool:
        """Whether the config sizes this axis (a root or loop tile without
        a fixed block size)."""
        return self.kind in (AXIS_ROOT, AXIS_LOOP) and self.fixed is None


@dataclasses.dataclass(frozen=True)
class TileFacts:
    """A shared tile: ``(rows, cols)`` axis indices, element size, and
    whether it lives in the operand ring (``stages`` slots) or once."""

    rows: int
    cols: int
    elem_bytes: int
    ring: bool
    # Element size of the raw source tile staged beside it (0: none).
    source_bytes: int = 0
    # Buffers of a non-ring tile (an exchange tile written before the
    # iteration barrier is double-buffered by iteration parity).
    copies: int = 1
    # The exchange-tile key of a fragment operand's tile (``FragEdgeFacts
    # .key``): allocated only when the layout solver exchanges that edge.
    edge_key: int | None = None
    # The loop whose shared-memory frame holds the tile (-1: the root
    # frame, live for the whole kernel); sibling loops' frames overlap.
    frame: int = -1
    # The raw source tile of a root-frame converted operand consumed ahead
    # of the first loop overlays the loops' frames (dead once they start).
    source_overlays: bool = False
    # A root-frame exchange tile read within one root segment overlays the
    # loops' frames as well (written after the loops before it, dead before
    # the loop after it starts).
    overlays: bool = False
    # The exchange tile of a pass chain root (``MmaDagProgram.pass_chains``):
    # under ``cute_mma_dag_derived='pass'`` the derived pass writes it from
    # the staged sources (the warp emitter: one copy behind the iteration
    # barrier; the tensor-memory region renderer: a ring tile, one slot per
    # stage, written at the iteration top).
    pass_ring: bool = False
    # What the warp planner allocates of the tile (``mma_dag_planned_smem``),
    # by ``cute_mma_dag_loads`` route: a derived value's tile only where
    # cp.async can stage it (otherwise the lanes load it from global
    # memory), an epilogue's loop-invariant tile under ``tma`` only
    # (``mma_dag_derived_routes``).
    lane_staged: bool = True
    tma_staged: bool = True
    # A pass chain root's tile under ``cute_mma_dag_derived='pass'``, by
    # loads route: whether the derived pass writes it (one copy, behind the
    # iteration barrier), which takes every tile the chain reads staged;
    # otherwise the fragment takes an exchange route.
    pass_lane: bool = False
    pass_tma: bool = False
    # A converted operand's raw source tile (``source_bytes``): whether
    # cp.async can stage the source at all (the config-free half of
    # ``async_route_reason``) and the axis of its contiguous dim, whose
    # rows must hold whole 16-byte packets (the other half); otherwise the
    # operand takes the synchronous pass, which stages no raw tile.
    source_async: bool = False
    source_cols: int = -1

    @property
    def bytes_per_element(self) -> int:
        return self.elem_bytes + self.source_bytes


@dataclasses.dataclass(frozen=True)
class LoopFacts:
    """A device loop's place in the nest: its parent (-1: root) and whether
    it is innermost (owns a cp.async ring of ``stages`` slots).  A tile loop
    whose bound varies with the CTA's root tile coordinates carries the
    bound (``Loop.tile_end``), its tile axis index and whether a dot
    operand over that axis is rewritten by a pass that can mask the
    elements past the bound of a partial last trip."""

    parent: int
    innermost: bool
    axis: int = -1
    end: sympy.Expr | None = None
    maskable: bool = False
    # Whether that operand is computed, so that only its exchange can mask it.
    masks_fragment: bool = False
    # The elements along the loop's tile of one packet of a K dot's other operand,
    # which is zeroed past the bound by whole packets (``mma_dag_bound_masks``).
    packet: int = 1
    # A fragment or vector runs along the loop's tile: at a partial last trip
    # its elements past the bound are predicated (``MmaDagPlan.ragged``).
    fragments: bool = False
    # The most elements one move takes along the loop's tile
    # (``axis_move_elements``): the move is predicated as a whole, so a
    # partial trip may end between two moves only.
    move: int = 1


@dataclasses.dataclass(frozen=True)
class VecFacts:
    """A vector slot: the axis index it varies along (-1: a scalar),
    whether that is the rows or the columns of the fragments reduced into
    its family (``frags``: fragment slot indices), whose warp split it
    follows."""

    axis: int
    orient: str
    frags: tuple[int, ...]


@dataclasses.dataclass(frozen=True)
class FragEdgeFacts:
    """A fragment operand of a dot: the producer and consumer slots, whether
    the logical operand is the producer's registers transposed, the K axis
    index, the element size, the exchange-tile sharing key, the region
    (loop edges are exchanged every iteration), whether the consumer dot
    runs inside a device loop, and whether such an operand is a hoisted
    root exchange: a fragment defined at the root and read by a loop's dot
    has one value for every iteration, so the region emitter writes its
    tile once ahead of the loop (``hoisted_exchange_loop``) -- an epilogue
    edge feeding a tensor-core operand in every iteration."""

    role: str
    logical_swap: bool
    producer: int
    consumer: int
    k: int
    elem_bytes: int
    key: int
    region: str
    in_loop: bool = False
    hoisted: bool = False
    # The operand's exchange zeroes it past the bound of its K loop
    # (``bound_mask_operand``): at a block that leaves a partial last trip
    # it takes no register route.
    bound_mask: bool = False


@dataclasses.dataclass(frozen=True)
class AuxLoadFacts:
    """A per-thread side load varying with an innermost ring loop that
    ``cute_mma_dag_aux='ring'`` stages beside the loop's operand tiles
    (``mma_dag_aux_records``; what the smem estimate needs without the
    graphs).  ``kind``: ``"shared"`` (an fp32 scalar or one-dim vector
    copied once per CTA into the loop's side tile -- the scalar by thread 0,
    element ``t`` of the vector by thread ``t`` -- and read by any lane at
    any coordinate: a pass operand's decay scalar / gate row across its
    packets, the carry rescale's scalar / row, a derived value's row),
    ``"scalar"`` (a 16-bit / integer pass-operand scalar: a word per
    thread), ``"across"`` (a 16-bit pass-operand vector across its packets'
    run: a word per packet the thread owns), ``"run"`` (a pass operand's
    vector along the source tile's contiguous dim, copied once per CTA as
    16-byte runs) or ``"packed"`` (such a vector whose runs cannot be 16-byte
    copies: a word per packet element).  ``index`` numbers the load within
    its loop (a vector read by two operands is copied once); ``axis`` is its
    one tile dim (-1: a scalar), ``elem_bytes`` its element size; a pass
    operand's record carries the operand tile's rows / cols axes, contiguous
    axis and element size (its packets per thread size the word slots)."""

    loop: int
    kind: str
    index: int = 0
    axis: int = -1
    elem_bytes: int = 4
    rows: int = -1
    cols: int = -1
    along: int = -1
    operand_bytes: int = 2


@dataclasses.dataclass(frozen=True)
class DotFacts:
    """One dot's transient registers: its result slot, its K axis index,
    whether its A operand is a fragment read straight (it may be repacked
    from registers for the whole K extent), whether B is a fragment and the
    operand element size (a tf32 K step is eight K: twice the words)."""

    slot: int
    k: int
    a_identity: bool
    b_frag: bool
    elem_bytes: int = 2


@dataclasses.dataclass(frozen=True)
class CuteMmaDagFacts:
    """What the config spec needs to validate the knobs without the graphs."""

    axes: tuple[AxisFacts, ...]
    # Fragment slots as (rows, cols) axis indices.
    frags: tuple[tuple[int, int], ...]
    tiles: tuple[TileFacts, ...]
    # Loop carry snapshots staged through shared memory: (rows, cols, bytes).
    staging: tuple[tuple[int, int, int], ...]
    # Axis indices that serve as a dot K extent (multiples of 16; of 32 for
    # an int8 dot's, ``int8_k_axes``).
    k_axes: tuple[int, ...]
    smem_capacity: int
    grid_blocks: int = 1
    int8_k_axes: tuple[int, ...] = ()
    # A register-converted byte tile whose source cannot be staged as whole
    # 16-byte packets (``async_tile_reason``): the warp mode declines it.
    unstaged_byte_tiles: bool = False
    # The planner declines every config over a folded operand tile
    # (``declined_folded_tile_reason``): one that cannot be staged by
    # 16-byte packets or boxes, or whose pass addresses its source by other
    # than two tile dims.
    declined_folded_tiles: bool = False
    # Loop axes whose last trip may be partial (a block that does not divide
    # a static extent): ``ragged_loop_axes``.
    ragged_loop_axes: frozenset[int] = frozenset()
    # Some dot multiplies int8 operands (the warp INT8 MMA): the lowering is
    # the autotune-off default on more targets than the floating dots'.
    int8_dots: bool = False
    # The loop nest (``TileFacts.frame`` indexes it); one innermost loop
    # with no nesting is the single-loop shape.
    loops: tuple[LoopFacts, ...] = (LoopFacts(-1, True),)
    # The frame of each staging entry (empty: all in loop 0's frame).
    staging_frames: tuple[int, ...] = ()
    # Whether each staging entry's snapshot can go out as 16-byte packets
    # from its staging tile (``staged_store_reason`` but for the packet
    # count of a row, which the config's columns decide): the warp
    # planner writes the others from the fragments (``mma_dag_planned_smem``).
    staging_stageable: tuple[bool, ...] = ()
    # ``element_store``s' staging tiles: (rows, cols, bytes). They make
    # ``cute_mma_dag_store`` a search subject, but ``mma_dag_smem_estimate``
    # does not charge them: the planner stages such a store only where its
    # tile fits beside the rest (``plan_mma_dag``), else stores it directly,
    # so every config the estimate admitted before still runs.
    element_staging: tuple[tuple[int, int, int], ...] = ()
    # Vector slots (row / column reductions of fragments and their carries).
    vecs: tuple[VecFacts, ...] = ()
    # The tcgen05 mode's admission facts (None: not admitted).
    tcgen05: Tcgen05Facts | None = None
    # Slot indices live together at some program point (the register budget
    # is the largest group); empty: every slot is live throughout.
    live: tuple[tuple[int, ...], ...] = ()
    # Fragment operands of the dots, in program order (the layout solver's
    # input; the seeds prefer warp counts that need no exchange tile).
    edges: tuple[FragEdgeFacts, ...] = ()
    # Streaming multiprocessors of the device (0: unknown): a second CTA per
    # SM only matters once there are more CTAs than SMs.
    sm_count: int = 0
    # Loop operand tiles rewritten by a per-element pass (a pointwise chain
    # or a dtype conversion): work that splits across more threads.
    loop_passes: int = 0
    dots: tuple[DotFacts, ...] = ()
    # Whether some fragment operand can take a register route (an A read
    # straight, or any B): only then can the exchange knob choose between
    # the registers and the shared tile.
    identity_candidates: bool = False
    # The full-slice fragment axis a thread-block cluster may split
    # (``cluster_split_axis``; -1: none).  ``sizes`` then carries its
    # per-CTA extent under its block id (``apply_mma_dag_cluster``).
    split_axis: int = -1
    # Some row reduction along the split axis sits inside a loop: the
    # split's CTAs meet in its exchange round on every trip
    # (``fixup_admitted``).
    looped_split_reduces: bool = False
    # Some innermost ring loop of the bound inputs (``mma_dag_ring_loops``)
    # has per-thread side loads varying with it (``aux_loads``):
    # ``MMA_DAG_AUX_KEY`` has a subject.
    aux_candidates: bool = False
    # Some innermost ring loop has an operand tile a tensor map can fetch
    # (a contiguous, 16-byte aligned source): ``MMA_DAG_LOADS_KEY`` has a
    # subject in the warp mode (``MMA_DAG_LOADS_TMA``).
    tma_ring: bool = False
    # Some innermost ring loop whose slots the ``mbarrier`` slot release can
    # hand back (``mma_dag_release_ring``): the int8 seed leads with it.
    release_ring: bool = False
    # Whether an epilogue value reads a loop-invariant 2-D tile with
    # contiguous columns (the loads knob's other warp subject: staged once
    # ahead of the loops under ``tma``, loaded per lane under ``lane``).
    fixed_derived: bool = False
    # Prefix sums of fragments: (fragment slot, orient); a scan split
    # across warps meets in the vector scratch.
    scans: tuple[tuple[int, str], ...] = ()
    # Dot operands that are pass chains (``MmaDagProgram.pass_chains``): the
    # ``cute_mma_dag_derived`` knob has a subject only when there are some.
    pass_chains: int = 0
    # ``load_eviction_policies`` slots of the tile loads the warp mode stages
    # through cp.async packets (``mma_dag_staged_loads``): the slots whose
    # L2 policies the packets carry; every other slot is inert in the mode.
    staged_slots: tuple[int, ...] = ()
    # The staged slots whose tiles a tensor map may fetch under
    # ``cute_mma_dag_loads='tma'`` (``mma_dag_tma_slots``); a hinted one keeps
    # its packets, so hinting every one of them under ``lane`` renders the
    # ``tma`` kernel (the normalizer pins the route there).
    tma_slots: tuple[int, ...] = ()
    # The side loads the aux ring stages (``mma_dag_aux_records``, per
    # innermost ring loop of the bound inputs): the smem estimate's and the
    # per-thread cap's inputs under ``MMA_DAG_AUX_RING``.
    aux_loads: tuple[AuxLoadFacts, ...] = ()
    # The explicit paged-attention topology: graph-free facts only after
    # both the online recurrence and physical byte transport are proved.
    attention: PagedAttentionScheduleFacts | None = None
    mapped_io: bool = False
    # Native bit decoders currently have only the dedicated attention emitter.
    native_s2f6_operands: bool = False
    # The blocks the configured rdims are multiples of
    # (``AxisFacts.configured``) with the sizes a config may give them:
    # ``(block id, smallest, largest)``.  A block that a lead axis owns is
    # that axis's one row, which normalization pins, so the seeds and the
    # reference do not size it as a configured block.
    configured_ranges: tuple[tuple[int, int, int], ...] = ()
    # The program has a row-mapped access (``RowMap``): a view folds tile
    # dims into its rows, which the ordinary lowering refuses (it would
    # move elements between threads), so this owner alone runs the kernel.
    # The mode then leads its domain and a config that leaves the warps or
    # the stages out takes ones that run its tiles (``mma_dag_owner_knobs``).
    owner_only: bool = False
    # Some store is row-mapped.  On tensor memory it goes out through its
    # staging tile alone (the direct store addresses a row by one stride):
    # ``cute_mma_dag_store`` has no ``direct`` in that mode.
    folded_stores: bool = False

    def block_size(self, axis: int, sizes: Mapping[int, object]) -> int | None:
        facts = self.axes[axis]
        if facts.kind == AXIS_LEAD:
            return facts.fixed or 1
        if facts.kind == AXIS_RDIM:
            if facts.configured is not None:
                # A multiple of a block size the config sets, computed over
                # its padded row where it is no row the owner takes.
                source, multiplier = facts.configured
                value = sizes.get(source)
                if type(value) is int:
                    extent = value * multiplier
                    return (
                        extent
                        if mma_dag_takes_row(extent)
                        else mma_dag_padded_row(extent)
                    )
            value = sizes.get(facts.block_id)
            if type(value) is int:
                return value
            # A padded row is computed at its padding (64 over a K of 49).
            return facts.extent if facts.fixed is None else facts.fixed
        if facts.fixed is not None:
            return facts.fixed
        value = sizes.get(facts.block_id)
        return value if type(value) is int else None

    @property
    def configured_blocks(self) -> frozenset[int]:
        """The blocks whose config sizes the configured rdims read
        (``AxisFacts.configured``): ``block_size`` needs them in its
        ``sizes`` beside the tile axes' own."""
        return frozenset(
            axis.configured[0] for axis in self.axes if axis.configured is not None
        )

    def root_grid_blocks(self) -> set[int]:
        """The blocks of the root grid's dims: the tiles and the leading
        coordinates a flat program id decodes (``loop_orders`` orders
        them)."""
        return {
            axis.block_id for axis in self.axes if axis.kind in (AXIS_ROOT, AXIS_LEAD)
        }

    def cluster_of(self, sizes: Mapping[int, object]) -> int:
        """The cluster size ``sizes`` encodes: the split axis's extent over
        its per-CTA size (1 without a split)."""
        if self.split_axis < 0:
            return 1
        axis = self.axes[self.split_axis]
        size = sizes.get(axis.block_id)
        if type(size) is not int or size <= 0 or axis.extent % size:
            return 1
        return axis.extent // size

    @property
    def live_groups(self) -> tuple[tuple[int, ...], ...]:
        return self.live or (tuple(range(len(self.frags))),)

    @functools.cached_property
    def witness(self) -> MmaDagWitness | None:
        """``mma_dag_witness`` of these facts, searched once: a binding
        asks it in its cross-check, mode domain, normalization, reference,
        seeds and promotion."""
        return mma_dag_witness(self)


@dataclasses.dataclass(frozen=True)
class SmemTileSpec:
    """One shared tile of the plan's layout: ``slots`` ring copies of
    ``rows x cols`` elements of ``elem_bytes`` at ``offset``; a converted
    operand stages its raw source tile beside it (``raw_offset``)."""

    name: str
    offset: int
    rows: int
    cols: int
    elem_bytes: int
    slots: int
    raw_offset: int = -1
    raw_elem_bytes: int = 0
    # The raw source tile of a transposed operand tile is ``cols x rows``.
    raw_swapped: bool = False
    # Ring slots of the raw source tile: the pass consumes it ahead of the
    # iteration barrier the refill follows, so one fewer than the operand
    # ring's (one at two stages).
    raw_slots: int = 1
    # The raw tile overlays the nested loops' frames (see
    # ``MmaDagProgram.staged_ahead_of_loops``).
    raw_overlays: bool = False
    # The tile itself does (a root exchange tile read within one root
    # segment, see ``MmaDagProgram.read_within_one_root_segment``).
    overlays: bool = False

    @property
    def bytes(self) -> int:
        return self.rows * self.cols * self.elem_bytes

    @property
    def raw_bytes(self) -> int:
        return self.rows * self.cols * self.raw_elem_bytes


@dataclasses.dataclass(frozen=True)
class AuxRing:
    """The ``MMA_DAG_AUX_RING`` slots of one innermost ring loop.  Per
    stage (``stages`` of them from ``offset``), ``words`` 4-byte slots per
    thread (``[slot][thread]`` words: a 16-bit scalar or row-vector element
    the thread's packets read, copied and read by the same thread) followed
    by the vectors along the source tiles' contiguous dim (``vector_bytes``
    in all, copied once per CTA with 16-byte ``cp.async`` by the first
    threads and read behind a barrier: a packet reads its run of ``run``
    elements); both ride the operand tile's cp.async group.  Then the side
    tile: ``shared_slots`` (``stages + 1``) slots of ``shared_bytes`` from
    ``shared_base``, each holding the fp32 scalars and vectors the lanes
    read by coordinate (the pass operands' decay scalar / gate row, the
    carry rescale's, a derived value's row) -- the scalar copied by thread
    0, element ``t`` of a vector by thread ``t``, the tile of iteration ``i
    + stages`` issued with the group of operand tile ``i + stages - 1`` so
    the iteration's wait and barrier publish it one iteration ahead of its
    reads, which then sit anywhere in the iteration (ahead of the operand
    wait included).  ``runs`` maps the run accesses to ``(elements per
    packet run, bytes per run, byte offset in the stage)``; ``shared`` maps
    the side tile's accesses to ``(elements, byte offset in the slot)``."""

    offset: int
    words: int
    vector_bytes: int
    runs: dict[Node, tuple[int, int, int]]
    threads: int
    shared: dict[Node, tuple[int, int]] = dataclasses.field(default_factory=dict)
    shared_bytes: int = 0
    shared_base: int = 0
    shared_slots: int = 2

    @property
    def stage_bytes(self) -> int:
        """Bytes per stage of the per-thread words and the runs."""
        return self.threads * self.words * 4 + self.vector_bytes

    def total_bytes(self, stages: int) -> int:
        return mma_dag_aux_ring_bytes(self.stage_bytes, self.shared_bytes, stages)


@dataclasses.dataclass(frozen=True)
class MmaDagPlan:
    """The program plus the config-selected tiles, warps and routes."""

    program: MmaDagProgram
    # Axis index -> block size.
    sizes: tuple[int, ...]
    warps: int
    stages: int
    # Operand routes keyed by (dot node, role): direct / inplace / convert /
    # sync / identity / movmatrix / exchange.
    routes: dict[tuple[Node, str], str]
    staged_stores: tuple[Store, ...]
    exchange_mode: str
    # ``element_store``s staged through a shared tile and copied out along
    # its rows (the warp mode's ``cute_mma_dag_store="staged"``).
    element_stores: tuple[Store, ...] = ()
    # Fragment shape (rows, cols) -> warp grid (wm, wn).
    layouts: Layouts = dataclasses.field(default_factory=dict)
    # Derived values' 2-D tile loads (by load node): ``shared`` (cp.async
    # into a ring slot, read per lane from shared memory) or ``global``
    # (per-lane global pair loads at the fragment coordinates).
    derived_routes: dict[Node, str] = dataclasses.field(default_factory=dict)
    # ``warp`` (mma.sync, this module's emitter) or ``tcgen05``.
    compute: str = MMA_DAG_WARP
    tcgen05: Tcgen05Plan | None = None
    # CTAs per SM of a persistent tcgen05 launch (0: one tile per CTA).
    persistent: int = 0
    # The split count of axis ``split_axis`` (an axis index): the CTAs of
    # the thread-block cluster (the trailing grid dim indexes them) or the
    # N tiles of the fixup grid (``split_mode``); 1 without a split.
    cluster: int = 1
    split_axis: int = -1
    split_mode: str = MMA_DAG_SPLIT_CLUSTER
    # ``MMA_DAG_EPILOGUE_KEY``: the region renderer's root epilogue reads
    # its fragment rows whole (``row`` / ``split``) or streamed chunk by chunk,
    # or runs the 6-warp persistent vertical-chain schedule (``chain``).
    epilogue: str = MMA_DAG_EPILOGUE_ROW
    vertical_chain: Tcgen05VerticalChainPlan | None = None
    chain_groups: int = 1
    # ``MMA_DAG_RING_PREFETCH_KEY``: iterations past the refill's tile whose
    # source lines a plain K loop's idle warps prefetch into L2 (0: none).
    ring_prefetch: int = 0
    # ``MMA_DAG_FIXUP_SETTLE_KEY``: cycles between a CTA's records of a
    # fixup round and its first read of the row tile's.
    fixup_settle: int = MMA_DAG_FIXUP_SETTLE_DEFAULT
    # ``MMA_DAG_SIDE_KEY``: the epilogue's side vectors staged in shared
    # memory, or read as global packets.
    side: str = MMA_DAG_SIDE_STAGED
    # Dots contracting over a varying-bound loop axis whose bound leaves
    # some CTA a partial last trip: dot node -> the role of the load operand
    # whose pass zeroes the elements past the bound (``mma_dag_bound_masks``).
    bound_masks: dict[Node, str] = dataclasses.field(default_factory=dict)
    # ``MMA_DAG_AUX_RING``: loop index -> the per-stage side-load slots of
    # that innermost ring loop (empty: the register form); ``aux_bytes``
    # their total.
    aux_rings: dict[int, AuxRing] = dataclasses.field(default_factory=dict)
    aux_bytes: int = 0
    # ``MMA_DAG_LOADS_KEY``: in the warp mode ``tma`` fetches the ring tiles
    # whose box one tensor map covers (the emitter decides per tile),
    # ``lane`` keeps the per-thread cp.async packets.
    loads: str = MMA_DAG_LOADS_TMA
    # ``MMA_DAG_SLOT_RELEASE_KEY``: how the warp mode's TMA rings hand their
    # slots back (the emitter decides per ring).
    slot_release: str = MMA_DAG_SLOT_RELEASE_BARRIER
    # ``MMA_DAG_UNROLL_KEY``: the unroll hint of the loops walking a ring.
    unroll: int = 1
    # ``MMA_DAG_STORE_TMA`` in the warp mode with staged snapshots: the
    # emitter stores the snapshots it admits by bulk tensor copies.
    tma_stores: bool = False
    # Axis index -> the config's block size (the stride between CTAs along a
    # root axis); ``sizes`` pads a ragged root axis below its MMA atom up to
    # it.  Empty: the block sizes are the sizes.
    blocks: tuple[int, ...] = ()
    # ``cute_mma_dag_derived``: how pass-chain operands reach their tiles.
    derived_mode: str = MMA_DAG_DERIVED_EXCHANGE
    # Staged tile load (by node) -> the L2 cache policy of its cp.async
    # packets (``MMA_DAG_L2_HINTS``: the config's ``load_eviction_policies``
    # at the load's slot); absent: a plain packet.
    load_hints: dict[Node, str] = dataclasses.field(default_factory=dict)
    # ``cute_mma_dag_pass_warps='mma'`` (tensor-memory region programs): one
    # warp beyond the config's issues the streamed loops' MMAs and refills;
    # ``threads`` stays the config's warps (the passes, the epilogue), the
    # launch adds the warp (``launch_threads``).
    mma_warp: bool = False
    # Explicitly selected paged attention has its own producer topology;
    # ordinary choices retain the existing tcgen05 or warp plan.
    attention: PagedAttentionSchedule | None = None

    @property
    def threads(self) -> int:
        return 32 * self.warps

    @property
    def launch_threads(self) -> int:
        """The CTA's thread count: the config's warps plus the MMA warp."""
        if self.attention is not None:
            return 32 * self.attention.launch_warps
        return self.threads + (32 if self.mma_warp else 0)

    def block(self, axis: Axis) -> int:
        """The config's block size of ``axis`` (see ``blocks``)."""
        return (self.blocks or self.sizes)[axis.index]

    @property
    def absorbed(self) -> frozenset[Node]:
        """The derived steps (by node) a pass-routed operand replaces: the
        emitters skip them, their values are evaluated inside the pass."""
        program = self.program
        nodes: set[Node] = set()
        for dot in program.dots:
            for operand in (dot.a, dot.b):
                if self.route(dot, operand) != ROUTE_DERIVED:
                    continue
                root = program.chain_root(operand)
                assert root is not None
                nodes.update(step.node for step in program.pass_chains[root])
        return frozenset(nodes)

    def derived_pairs(self, loop: int = -2) -> tuple[tuple[Dot, Operand], ...]:
        """The pass-routed operands of loop ``loop`` (every loop when
        omitted), one entry per shared tile, in program order."""
        program = self.program
        return self.unique(
            (
                (dot, operand)
                for dot in program.dots
                if loop == -2 or dot.loop == loop
                for operand in (dot.a, dot.b)
            ),
            (ROUTE_DERIVED,),
        )

    def ring_derived(self, loop: int = -2) -> tuple[tuple[Derived, Access], ...]:
        """Derived tile loads staged through the ring of loop ``loop`` (every
        loop when omitted), in program order, one entry per load node."""
        seen: set[Node] = set()
        result = []
        for derived in self.program.derived:
            if derived.loop < 0 or (loop != -2 and derived.loop != loop):
                continue
            for access in derived.loads:
                if (
                    self.derived_routes.get(access.node) == DERIVED_SHARED
                    and access.node not in seen
                ):
                    seen.add(access.node)
                    result.append((derived, access))
        return tuple(result)

    def fixed_derived(self) -> tuple[tuple[Derived, Access], ...]:
        """Derived tile loads staged once in the root frame (the epilogue
        values' loop-invariant tiles), in program order, one per load node."""
        seen: set[Node] = set()
        result = []
        for derived in self.program.derived:
            if derived.loop >= 0:
                continue
            for access in derived.loads:
                if (
                    self.derived_routes.get(access.node) == DERIVED_SHARED
                    and access.node not in seen
                ):
                    seen.add(access.node)
                    result.append((derived, access))
        return tuple(result)

    def size(self, axis: Axis) -> int:
        return self.sizes[axis.index]

    def static_extent(self, size: object) -> int | None:
        """A value dim's extent under the plan's config (None: no static
        one): a literal, a size the kernel specialized, or a multiple of a
        block size the config sets."""
        if isinstance(size, torch.SymInt):
            env = CompileEnvironment.current()
            expr = env.specialize_expr(env.shape_env.replace(size._sympy_()))
            for axis in self.program.axes:
                if axis.configured is None:
                    continue
                source, multiplier = axis.configured
                if expr == sympy.Mul(
                    sympy.Integer(multiplier), env.block_sizes[source].symbol()
                ):
                    return axis.extent
        return _static_int(size)

    def ragged(self, axis: Axis) -> bool:
        """Whether the fragment rows of ``axis`` overshoot the rows the CTA
        owns: the block does not divide the extent (the last CTA holds rows
        past it) or the block is below the MMA atom (every CTA computes the
        atom, of which it owns the block).  ``mma_dag_config_reason`` admits
        this only for the axes ``ragged_root_axes`` names.  A padded row
        (``padded_row_axes``) overshoots its extent in every CTA."""
        block = self.block(axis)
        if axis.kind == AXIS_RDIM:
            # The staging zero-fills a padded row's elements past the extent
            # under ``in_bounds``'s guard (``md_pr < 49`` over a K of 49 on a
            # 64-wide row). Unguarded, the window attention backward's bmm of
            # 4100 x [49, 49] (column-major) by [49, 32] loads B's K rows
            # 49-63 from the next matrix and A's from past each matrix's
            # last row: max abs error 25.9 against an fp32 reference (0.12
            # guarded). A cluster-split rdim (``extent // cluster`` per CTA)
            # is not padded: its slices are whole.
            return axis.size is not None and axis.size != axis.extent
        return (
            axis.kind == AXIS_ROOT
            and (block != self.size(axis) or not axis.divides(block))
        ) or (
            axis.kind == AXIS_LOOP
            and (axis.extent % block != 0 or axis.index in self.partial_axes)
        )

    @functools.cached_property
    def partial_axes(self) -> frozenset[int]:
        """The loop axes whose bound varies over the CTAs and leaves some of
        them a partial last trip, where a fragment or vector runs along the
        tile (the scores of a token against the keys up to its own) or an index
        tensor picks a row for each of its elements (``k[best[t, j], :]`` over
        ``hl.tile(t + 1)``, whose entries past ``t`` name no row): the
        elements past the CTA's bound are guarded like those past an extent
        (``MmaDagEmitterBase.in_bounds``)."""
        return frozenset(
            axis.index
            for loop in self.program.loops
            if loop.tile_end is not None and not loop.tile_end.is_Integer
            for axis in loop.axes
            if packets_end_at_the_bound(self.program, axis)
            and not loop_trip_range(
                loop.tile_end, self.program.axes, self.sizes, axis.index
            )[2]
        )

    def whole_trips(self, loop: Loop) -> bool:
        """Whether every trip of a loop with one end for all CTAs is whole."""
        return loop.tile_end is None or (
            not loop.varying_end and loop.axes[0].extent % self.block(loop.axes[0]) == 0
        )

    def slot_shape(self, slot: int) -> tuple[int, int]:
        rows, cols = self.program.slots[slot]
        return self.size(rows), self.size(cols)

    def slot_layout(self, slot: int) -> tuple[int, int]:
        shape = self.slot_shape(slot)
        layout = self.layouts.get(shape) or warp_mma_warp_layout(*shape, self.warps)
        assert layout is not None
        return layout

    def route(self, dot: Dot, operand: Operand) -> str:
        return self.routes[(dot.node, operand.role)]

    def exchange_copies(self, dot: Dot, operand: Operand) -> int:
        program = self.program
        return (
            2
            if program.early_exchange(dot, operand) and program.loop_has_ring(dot.loop)
            else 1
        )

    def tile_bytes(self, operand: Operand) -> int:
        return (
            self.size(operand.rows) * self.size(operand.cols) * operand.dtype.itemsize
        )

    def raw_tile_bytes(self, operand: Operand) -> int:
        """The raw source tile staged beside a converted operand (0: none)."""
        if operand.load is None or operand.load.dtype == operand.dtype:
            return 0
        return (
            self.size(operand.rows)
            * self.size(operand.cols)
            * operand.load.dtype.itemsize
        )

    def unique_operands(
        self, region: str, routes: tuple[str, ...]
    ) -> tuple[tuple[Dot, Operand], ...]:
        """The region's operands on ``routes`` with one entry per shared
        tile (operands with the same source and pointwise chain share it)."""
        return self.unique(
            (
                (dot, operand)
                for dot in self.program.dots_in(region)
                for operand in (dot.a, dot.b)
            ),
            routes,
        )

    def unique(
        self,
        pairs: Iterable[tuple[Dot, Operand]],
        routes: tuple[str, ...] | None = None,
    ) -> tuple[tuple[Dot, Operand], ...]:
        """``pairs`` filtered to ``routes`` with one entry per shared tile."""
        seen: set[tuple[object, ...]] = set()
        result = []
        for dot, operand in pairs:
            if routes is not None and self.route(dot, operand) not in routes:
                continue
            if operand.chain_key in seen:
                continue
            seen.add(operand.chain_key)
            result.append((dot, operand))
        return tuple(result)

    def ring_pairs(
        self, loop: int, routes: tuple[str, ...] | None = None
    ) -> tuple[tuple[Dot, Operand], ...]:
        """The per-iteration load operands of innermost loop ``loop`` (the
        ring candidates, synchronous ones included) on ``routes``."""
        program = self.program
        return self.unique(
            (
                (dot, operand)
                for dot in program.dots
                if loop == -2 or dot.loop == loop
                for operand in (dot.a, dot.b)
                if program.is_ring(dot, operand)
            ),
            routes,
        )

    def ring_operands(self, loop: int = -2) -> tuple[tuple[Dot, Operand], ...]:
        """Operands staged through the cp.async ring of loop ``loop`` (every
        loop when omitted), in program order."""
        return self.ring_pairs(loop, (ROUTE_DIRECT, ROUTE_INPLACE, ROUTE_CONVERT))

    def has_async_tiles(self, loop: int) -> bool:
        """Whether innermost loop ``loop`` stages a tile through the cp.async
        ring: ahead of the iteration that reads it, or at the top of that
        iteration with one stage.  A loop may have none though
        ``MmaDagProgram.loop_has_ring`` is true: the threads fill the tile of an
        operand that no packet fits themselves (``ROUTE_SYNC``), and read a
        derived value's ``DERIVED_GLOBAL`` load from global memory."""
        return bool(self.ring_operands(loop) or self.ring_derived(loop))

    def staged_operands(
        self, region: int, routes: tuple[str, ...] | None = None
    ) -> tuple[tuple[Dot, Operand], ...]:
        """Load operands staged once per execution of region ``region``
        (-1: once per CTA): tiles invariant in the dots' own loops that vary
        with ``region``, read by the dots of ``region`` itself or of loops
        nested in it."""
        program = self.program
        return self.unique(
            (
                (dot, operand)
                for dot in program.dots
                for operand in (dot.a, dot.b)
                if operand.load is not None
                and not program.is_ring(dot, operand)
                and program.level(operand.load) == region
            ),
            routes,
        )

    def early_prologues(self) -> dict[int, int]:
        """Loop -> the nested loop whose ring prologue the loop issues ahead
        of each iteration: during iteration ``i``'s epilogue (the steps after
        the nested loop) the ring tiles of iteration ``i + 1``'s first
        ``stages - 1`` nested iterations go out, overlapping the epilogue
        instead of being waited on right after they are issued.  A loop
        qualifies when it has exactly one nested loop, an innermost one
        that copies tiles ahead at more than one stage, whose bounds name no loop's
        index (the prologue evaluates them ahead of the iteration), and no
        shared tile its own steps read (operands, derived tiles, exchange
        tiles, staging) overlaps the nested loop's frame: the prologue
        rewrites that frame while the steps after the nested loop run.
        With no step after the nested loop (a per-block epilogue folded
        into the nested loop) the prologue goes out at the end of the
        iteration instead (``emit_outer_iteration``), so the ring still
        spans the outer iterations."""
        program = self.program
        if self.stages < 2:
            return {}
        operand_specs, derived_specs, staging_specs, _total, _scratch = (
            self.smem_layout()
        )
        loop_symbols = {
            loop.symbol for loop in program.loops if loop.symbol is not None
        }
        result: dict[int, int] = {}
        for loop in program.loops:
            nested = [step for step in loop.steps if isinstance(step, Loop)]
            if len(nested) != 1 or not nested[0].innermost:
                continue
            inner = nested[0]
            if not self.has_async_tiles(inner.index):
                continue
            if any(
                _bound_symbols(bound) & loop_symbols
                for bound in (inner.begin, inner.end)
            ):
                continue
            # (No step after the nested loop: the prologue goes out at the end
            # of the iteration, ``emit_outer_iteration``.)
            # The nested frame's extent: every tile of the nested loop.
            inner_ranges = [
                (spec.offset, spec.offset + spec.bytes * spec.slots)
                for dot in program.dots
                if dot.loop == inner.index
                for operand in (dot.a, dot.b)
                if self.route(dot, operand) not in REGISTER_ROUTES
                for spec in [operand_specs[operand.chain_key]]
            ]
            inner_ranges += [
                (spec.offset, spec.offset + spec.bytes * spec.slots)
                for derived, access in self.ring_derived(inner.index)
                for spec in [derived_specs[access.node]]
            ]
            inner_ranges += [
                (spec.raw_offset, spec.raw_offset + spec.raw_bytes * spec.raw_slots)
                for dot in program.dots
                if dot.loop == inner.index
                for operand in (dot.a, dot.b)
                if self.route(dot, operand) not in REGISTER_ROUTES
                for spec in [operand_specs[operand.chain_key]]
                if spec.raw_elem_bytes
            ]
            # The tiles the loop's own steps read.
            own_ranges = [
                (spec.offset, spec.offset + spec.bytes * spec.slots)
                for dot in program.dots
                if dot.loop == loop.index
                for operand in (dot.a, dot.b)
                if self.route(dot, operand) not in REGISTER_ROUTES
                for spec in [operand_specs[operand.chain_key]]
            ]
            own_ranges += [
                (spec.offset, spec.offset + spec.bytes * spec.slots)
                for derived in program.derived
                if derived.loop == loop.index
                for access in derived.loads
                if access.node in derived_specs
                for spec in [derived_specs[access.node]]
            ]
            own_ranges += [
                (spec.offset, spec.offset + spec.bytes * spec.slots)
                for store in self.staged_stores
                if store.loop == loop.index
                for spec in [staging_specs[store.access.node]]
            ]
            if any(
                a_lo < b_hi and b_lo < a_hi
                for a_lo, a_hi in inner_ranges
                for b_lo, b_hi in own_ranges
            ):
                continue
            result[loop.index] = inner.index
        return result

    def smem_layout(
        self,
    ) -> tuple[
        dict[tuple[object, ...], SmemTileSpec],
        dict[Node, SmemTileSpec],
        dict[Node, SmemTileSpec],
        int,
        SmemTileSpec | None,
    ]:
        """The shared-memory layout the emitter renders: operand tiles by
        sharing key (ring, staged / exchange tiles, in program order), the
        derived values' ring tiles by load node, the carry staging tiles by
        store node, the total and the vector scratch (the aux rings sit
        behind the total: ``mma_dag_aux_rings``).  Operands
        with the same sharing key share one tile; every ring tile has a
        slot per stage (a single-slot tile rewritten at the top of the next
        iteration would race with lanes still reading it: there is no
        trailing barrier).  Tiles live in the frame of the loop that writes
        them; sibling loops' frames overlap (``mma_dag_frame_bytes``),
        nested ones follow their parent's own tiles."""
        program = self.program
        # (frame, kind, key) -> spec without offsets, in program order.
        items: list[tuple[int, str, object, SmemTileSpec]] = []
        seen: set[tuple[object, ...]] = set()
        count = 0
        for dot in program.dots:
            for operand in (dot.a, dot.b):
                route = self.route(dot, operand)
                if route in REGISTER_ROUTES or operand.chain_key in seen:
                    continue
                seen.add(operand.chain_key)
                exchange = route == ROUTE_EXCHANGE
                # An exchange tile of the carry at loop entry is written
                # before the iteration barrier: two copies by parity.  (A
                # pass chain's tile is written behind the iteration barrier
                # where the exchange route wrote its fragment: one copy.)
                if exchange:
                    slots = self.exchange_copies(dot, operand)
                elif program.is_ring(dot, operand):
                    slots = self.stages
                else:
                    slots = 1
                frame = program.operand_frame(dot, operand)
                spec = SmemTileSpec(
                    f"{'md_x' if exchange else 'md_t'}{count}",
                    0,
                    self.size(operand.rows),
                    self.size(operand.cols),
                    operand.dtype.itemsize,
                    slots,
                    overlays=exchange
                    and frame == -1
                    and program.read_within_one_root_segment(operand.chain_key),
                )
                count += 1
                if route == ROUTE_CONVERT:
                    load = operand.load
                    assert load is not None
                    spec = dataclasses.replace(
                        spec,
                        raw_offset=0,
                        raw_elem_bytes=load.dtype.itemsize,
                        raw_swapped=operand.transposed_tile,
                        raw_slots=mma_dag_raw_slots(slots),
                        raw_overlays=frame == -1
                        and program.staged_ahead_of_loops(operand.chain_key),
                    )
                items.append((frame, "operand", operand.chain_key, spec))
        # Derived values' tiles: one ring slot per stage, read per lane.
        for index, (owner, access) in enumerate(self.ring_derived()):
            rows, cols = access.tile_dims
            spec = SmemTileSpec(
                f"md_d{index}",
                0,
                self.size(rows),
                self.size(cols),
                access.dtype.itemsize,
                self.stages,
            )
            items.append((owner.loop, "derived", access.node, spec))
        # The epilogue values' loop-invariant tiles: one copy in the root
        # frame, live across the loops.
        for index, (_owner, access) in enumerate(
            self.fixed_derived(), start=len(self.ring_derived())
        ):
            rows, cols = access.tile_dims
            spec = SmemTileSpec(
                f"md_d{index}",
                0,
                self.size(rows),
                self.size(cols),
                access.dtype.itemsize,
                1,
            )
            items.append((-1, "derived", access.node, spec))
        for index, store in enumerate(self.staged_stores):
            rows, cols = self.slot_shape(program.frag_slots[store.frag])
            spec = SmemTileSpec(
                f"md_sg{index}",
                0,
                rows,
                cols,
                store.access.dtype.itemsize,
                2,
            )
            items.append((store.loop, "staging", store.access.node, spec))
        for index, store in enumerate(self.element_stores):
            rows, cols = self.slot_shape(program.frag_slots[store.frag])
            spec = SmemTileSpec(
                f"md_se{index}", 0, rows, cols, store.access.dtype.itemsize, 1
            )
            items.append((-1, "staging", store.access.node, spec))
        # The vector operations' shared scratch (cross-warp reductions,
        # relayouts, scalar reductions), used one at a time behind barriers.
        scratch_bytes = self.vec_scratch_bytes()
        if scratch_bytes:
            spec = SmemTileSpec("md_rv", 0, 1, scratch_bytes // 4, 4, 1)
            items.append((-1, "scratch", (), spec))
        # Frame layout: a loop's tiles follow the frames of the loops nested
        # in it (so the innermost ring sits at the start); sibling frames
        # share one extent.
        children: dict[int, list[int]] = {}
        for loop in program.loops:
            children.setdefault(loop.parent, []).append(loop.index)
        placed: dict[int, list[tuple[str, object, SmemTileSpec]]] = {}

        def layout(frame: int, base: int) -> int:
            nested = [layout(child, base) for child in children.get(frame, ())]
            frame_items = [item for item in items if item[0] == frame]
            # Raw source tiles dead once the nested loops start overlay
            # their frames, from the frame's base.
            overlay = base
            overlays: dict[object, int] = {}
            for _frame, _kind, key, spec in frame_items:
                if spec.raw_elem_bytes and spec.raw_overlays:
                    overlays[key] = overlay
                    overlay += spec.raw_bytes * spec.raw_slots
            for _frame, _kind, key, spec in frame_items:
                if spec.overlays:
                    overlays[key] = overlay
                    overlay += spec.bytes * spec.slots
            offset = max(max(nested, default=base), overlay)
            own: list[tuple[str, object, SmemTileSpec]] = []
            for _frame, kind, key, spec in frame_items:
                if spec.overlays:
                    own.append(
                        (kind, key, dataclasses.replace(spec, offset=overlays[key]))
                    )
                    continue
                spec = dataclasses.replace(spec, offset=offset)
                offset += spec.bytes * spec.slots
                if spec.raw_elem_bytes and key in overlays:
                    spec = dataclasses.replace(spec, raw_offset=overlays[key])
                elif spec.raw_elem_bytes:
                    spec = dataclasses.replace(spec, raw_offset=offset)
                    offset += spec.raw_bytes * spec.raw_slots
                own.append((kind, key, spec))
            placed[frame] = own
            return offset

        total = layout(-1, 0)
        tiles: dict[tuple[object, ...], SmemTileSpec] = {}
        derived: dict[Node, SmemTileSpec] = {}
        staging: dict[Node, SmemTileSpec] = {}
        scratch: SmemTileSpec | None = None
        for own in placed.values():
            for kind, key, spec in own:
                if kind == "operand":
                    tiles[cast("tuple[object, ...]", key)] = spec
                elif kind == "derived":
                    derived[cast("Node", key)] = spec
                elif kind == "staging":
                    staging[cast("Node", key)] = spec
                else:
                    scratch = spec
        return tiles, derived, staging, total, scratch

    def vec_layout(self, slot: int) -> tuple[int, int] | None:
        """The warp grid a vector slot's family follows (its fragments share
        the split along the vector's dim); None for a scalar."""
        family = self.program.vec_frag_slots[slot]
        if not family:
            return None
        return self.slot_layout(family[0])

    def vec_scratch_bytes(self) -> int:
        """The vector operations' shared scratch: the largest cross-warp
        reduction (one vector per warp along the other split), relayout
        (one vector) or scalar reduction (one value per warp)."""
        program = self.program
        scratch = 0
        for index, vec in enumerate(program.vec_slots):
            layout = self.vec_layout(index)
            if layout is None or vec.axis is None:
                scratch = max(scratch, self.warps * 4)
                continue
            wm, wn = layout
            other = wn if vec.orient == "rows" else wm
            scratch = max(scratch, max(other, 1) * self.size(vec.axis) * 4)
        # A scan split across warps along its dim: one total per warp per
        # column (a row scan).
        for scan in program.scans:
            wm, _wn = self.slot_layout(scan.slot)
            _rows, cols = self.slot_shape(scan.slot)
            scratch = max(scratch, wm * cols * 4)
        return scratch

    @property
    def smem_bytes(self) -> int:
        return self.smem_layout()[3] + self.aux_bytes


# Fragment operand routes: ``identity`` repacks the producer's registers into
# the operand words (an ``[M, K]`` fragment feeding A, an ``[N, K]`` one
# feeding B), ``movmatrix`` transposes each 8x8 block in registers (a ``[K,
# N]`` fragment feeding B), ``shuffle`` picks each fp32 (tf32) operand word
# from the producer's registers with two lane shuffles and a select (the
# same three shapes, one K step at a time) and ``exchange`` goes through a
# shared tile.
ROUTE_IDENTITY = "identity"
ROUTE_MOVMATRIX = "movmatrix"
ROUTE_SHUFFLE = "shuffle"
ROUTE_EXCHANGE = "exchange"
# ``derived``: a pass chain's operand tile written packet by packet from the
# chain's staged source tiles (``cute_mma_dag_derived='pass'``); the
# fragment the chain would define never materializes.
ROUTE_DERIVED = "derived"
REGISTER_ROUTES: tuple[str, ...] = (ROUTE_IDENTITY, ROUTE_MOVMATRIX, ROUTE_SHUFFLE)
# Derived values' tile loads: staged through the ring and read per lane from
# shared memory, or loaded per lane from global memory.
DERIVED_SHARED = "shared"
DERIVED_GLOBAL = "global"


# ---------------------------------------------------------------------------
# Config legality (shared by the planner, ``normalize`` and the seeds)
# ---------------------------------------------------------------------------


def mma_dag_smem_estimate(
    facts: CuteMmaDagFacts,
    resolved: Sequence[int],
    stages: int,
    warps: int | None = None,
    derived: str = MMA_DAG_DERIVED_EXCHANGE,
    aux: str = MMA_DAG_AUX_REGISTER,
    *,
    solution: tuple[Layouts, tuple[str, ...], int] | None = None,
) -> int:
    """Shared memory for ``resolved`` block sizes (by axis index) at
    ``stages``: every operand tile (ringed ones ``stages`` times, converted
    ones beside their raw source), the exchange tiles the layout solver
    needs at ``warps`` (all of them when ``warps`` is None) plus the
    double-buffered staging tile of every loop snapshot.  Under
    ``derived='pass'`` a pass chain's exchange tile is a ring tile instead;
    under ``aux='ring'`` (at a known ``warps``) each ring loop's aux ring
    (``stages`` stages of its per-thread side loads and ``stages + 1`` side
    tile slots, ``mma_dag_aux_estimate``) follows the frames.  Under the
    layout solver's routes (``cute_mma_dag_exchange='auto'``) the warp
    planner allocates at most this much beside the element stores' staging
    tiles, which it adds only where they fit (``plan_mma_dag``): it leaves
    out the tiles a config does not stage.  Under ``exchange='smem'`` it
    also allocates the exchange tiles of the fragment operands the solver
    routes through registers, which this count leaves out:
    ``mma_dag_planned_smem`` counts what the planner allocates, and
    ``mma_dag_warp_smem`` is what the admission charges.  ``solution``:
    the caller's ``mma_dag_layout_solution`` at these sizes and ``warps``,
    if it has one."""
    exchanged: set[int] | None = None
    layouts: Layouts = {}
    if warps is not None and (facts.edges or facts.vecs):
        layouts, routes, _bytes = solution or mma_dag_layout_solution(
            facts, resolved, warps
        )
        exchanged = {
            edge.key
            for edge, route in zip(facts.edges, routes, strict=True)
            if route == ROUTE_EXCHANGE
        }
    items: list[tuple[int, int]] = []
    overlays: list[tuple[int, int]] = []
    if warps is not None and (facts.vecs or facts.scans):
        items.append((-1, mma_dag_vec_scratch(facts, resolved, layouts, warps)))
    for tile in facts.tiles:
        # A pass chain's tile is written whatever route the layout solver
        # gives its edge (one copy, like the exchange tile it replaces).
        passed = tile.pass_ring and derived == MMA_DAG_DERIVED_PASS
        if (
            tile.edge_key is not None
            and exchanged is not None
            and tile.edge_key not in exchanged
            and not passed
        ):
            continue
        slots = stages if tile.ring else tile.copies
        elements = resolved[tile.rows] * resolved[tile.cols]
        source = elements * mma_dag_raw_slots(slots) * tile.source_bytes
        if tile.source_overlays:
            overlays.append((tile.frame, source))
            source = 0
        if tile.overlays:
            overlays.append((tile.frame, elements * slots * tile.elem_bytes))
            continue
        items.append((tile.frame, elements * slots * tile.elem_bytes + source))
    for index, (rows, cols, elem_bytes) in enumerate(facts.staging):
        frame = facts.staging_frames[index] if facts.staging_frames else 0
        items.append((frame, 2 * resolved[rows] * resolved[cols] * elem_bytes))
    total = mma_dag_frame_bytes(facts.loops, items, overlays)
    if aux == MMA_DAG_AUX_RING and warps is not None:
        total += mma_dag_aux_estimate(facts, resolved, stages, 32 * warps, total)[0]
    return total


def mma_dag_planned_smem(
    facts: CuteMmaDagFacts,
    resolved: Sequence[int],
    stages: int,
    warps: int,
    *,
    derived: str,
    aux: str,
    exchange: str,
    store: str,
    loads: str,
    solution: tuple[Layouts, tuple[str, ...], int] | None = None,
) -> int:
    """The shared memory the warp planner allocates (``MmaDagPlan.smem_bytes``)
    for ``resolved`` fragment sizes (by axis index) under these knobs, but
    for the element stores' staging tiles, which it adds only where they
    fit beside this number (``plan_mma_dag``).  Unlike
    ``mma_dag_smem_estimate`` it counts the tiles the routes allocate:
    every fragment operand's exchange tile under ``exchange='smem'`` (the
    layout solver's under ``auto``), a pass chain's tile once where the
    derived pass writes it, a raw source tile beside a converted operand
    that cp.async can stage, the derived values' tiles cp.async can stage
    (``TileFacts.lane_staged`` / ``tma_staged``) and a loop snapshot's
    staging tile where ``store`` stages it.  ``solution`` as for
    ``mma_dag_smem_estimate``."""
    tma = loads == MMA_DAG_LOADS_TMA
    exchanged: set[int] | None = None
    layouts: Layouts = {}
    if facts.edges or facts.vecs:
        layouts, routes, _bytes = solution or mma_dag_layout_solution(
            facts, resolved, warps
        )
        if exchange == MMA_DAG_EXCHANGE_AUTO:
            exchanged = {
                edge.key
                for edge, route in zip(facts.edges, routes, strict=True)
                if route == ROUTE_EXCHANGE
            }
    items: list[tuple[int, int]] = []
    overlays: list[tuple[int, int]] = []
    if facts.vecs or facts.scans:
        items.append((-1, mma_dag_vec_scratch(facts, resolved, layouts, warps)))
    for tile in facts.tiles:
        if not (tile.tma_staged if tma else tile.lane_staged):
            continue
        elements = resolved[tile.rows] * resolved[tile.cols]
        if derived == MMA_DAG_DERIVED_PASS and (
            tile.pass_tma if tma else tile.pass_lane
        ):
            # (``ROUTE_DERIVED``: one copy in the tile's frame.)
            items.append((tile.frame, elements * tile.elem_bytes))
            continue
        if (
            tile.edge_key is not None
            and exchanged is not None
            and tile.edge_key not in exchanged
        ):
            continue
        slots = stages if tile.ring else tile.copies
        source = 0
        if (
            tile.source_bytes
            and tile.source_async
            and resolved[tile.source_cols] * tile.source_bytes % 16 == 0
        ):
            source = elements * mma_dag_raw_slots(slots) * tile.source_bytes
        if tile.source_overlays:
            overlays.append((tile.frame, source))
            source = 0
        if tile.overlays:
            overlays.append((tile.frame, elements * slots * tile.elem_bytes))
            continue
        items.append((tile.frame, elements * slots * tile.elem_bytes + source))
    if store in (MMA_DAG_STORE_STAGED, MMA_DAG_STORE_TMA):
        for index, (rows, cols, elem_bytes) in enumerate(facts.staging):
            stageable = (
                facts.staging_stageable[index] if facts.staging_stageable else True
            )
            if not stageable or resolved[cols] * elem_bytes % 16:
                continue
            frame = facts.staging_frames[index] if facts.staging_frames else 0
            items.append((frame, 2 * resolved[rows] * resolved[cols] * elem_bytes))
    total = mma_dag_frame_bytes(facts.loops, items, overlays)
    if aux == MMA_DAG_AUX_RING:
        total += mma_dag_aux_estimate(facts, resolved, stages, 32 * warps, total)[0]
    return total


def mma_dag_warp_smem(
    facts: CuteMmaDagFacts,
    resolved: Sequence[int],
    stages: int,
    warps: int,
    derived: str = MMA_DAG_DERIVED_EXCHANGE,
    aux: str = MMA_DAG_AUX_REGISTER,
    exchange: str = MMA_DAG_EXCHANGE_AUTO,
    store: str = MMA_DAG_STORE_STAGED,
    loads: str = MMA_DAG_LOADS_TMA,
    *,
    solution: tuple[Layouts, tuple[str, ...], int] | None = None,
) -> int:
    """The shared memory the warp mode's admission charges a config:
    ``mma_dag_smem_estimate`` for its tile at the layout solver's routes,
    and under ``exchange='smem'``, which routes every fragment operand
    through its exchange tile, where that fits the capacity, at least what
    the planner then allocates (``mma_dag_planned_smem``).  The estimate
    alone would admit tiles whose extra exchange tiles overflow the plan;
    the planner's count alone would admit under ``smem`` tiles the
    estimate refuses under ``auto``, which needs less shared memory.  The
    two counts share one layout solution (``solution``: the caller's at
    these sizes and ``warps``, if it has one)."""
    if solution is None and (facts.edges or facts.vecs):
        solution = mma_dag_layout_solution(facts, resolved, warps)
    smem = mma_dag_smem_estimate(
        facts, resolved, stages, warps, derived, aux, solution=solution
    )
    if exchange == MMA_DAG_EXCHANGE_AUTO or (
        facts.smem_capacity and smem > facts.smem_capacity
    ):
        return smem
    return max(
        smem,
        mma_dag_planned_smem(
            facts,
            resolved,
            stages,
            warps,
            derived=derived,
            aux=aux,
            exchange=exchange,
            store=store,
            loads=loads,
            solution=solution,
        ),
    )


def mma_dag_aux_stage(
    records: Sequence[AuxLoadFacts], resolved: Sequence[int], threads: int
) -> tuple[int, int, int]:
    """One loop's aux ring at ``resolved`` block sizes (by axis index) over
    ``threads``: ``(words per thread, run bytes, side tile bytes)`` of its
    records (``AuxLoadFacts``; ``mma_dag_aux_ring`` lays the same numbers
    out by node).  The words and runs are per stage; the side tile (the
    ``"shared"`` records, a 16-byte-aligned slot per vector or scalar) is
    per slot, and the ring keeps ``stages + 1`` of them."""
    words = vector_bytes = shared_bytes = 0
    seen: set[tuple[str, int]] = set()
    for record in records:
        if record.kind == "scalar":
            words += 1
            continue
        if record.kind == "shared":
            if ("shared", record.index) in seen:
                continue
            seen.add(("shared", record.index))
            shared_bytes += mma_dag_aux_tile_bytes(
                mma_dag_aux_elements(record, resolved), record.elem_bytes
            )
            continue
        es = record.operand_bytes
        run_elems = 16 // es
        packets = resolved[record.rows] * resolved[record.cols] * es // 16
        per_thread = -(-packets // threads)
        if record.kind == "across":
            words += per_thread
        elif record.kind == "packed":
            words += run_elems * per_thread
        else:
            assert record.kind == "run", record.kind
            if ("run", record.index) in seen:
                continue
            seen.add(("run", record.index))
            cpr = resolved[record.along] * es // 16
            vector_bytes += cpr * run_elems * record.elem_bytes
    return words, vector_bytes, shared_bytes


def mma_dag_aux_cap_reason(
    loop: int,
    words: int,
    vector_bytes: int,
    shared_bytes: int,
    threads: int,
    stages: int,
) -> str | None:
    """Why one loop's aux ring exceeds ``MMA_DAG_AUX_MAX_BYTES`` per thread
    per stage (None: it fits): the ring's bytes (``mma_dag_aux_ring_bytes``:
    ``stages`` stages of the thread's words and the CTA-wide runs, ``stages +
    1`` slots of the side tile) over its stages and threads."""
    total = mma_dag_aux_ring_bytes(
        words * 4 * threads + vector_bytes, shared_bytes, stages
    )
    if -(-total // (stages * threads)) > MMA_DAG_AUX_MAX_BYTES:
        return (
            f"{MMA_DAG_AUX_KEY}: loop {loop}'s side loads take {total} B over"
            f" {stages} stages, more than {MMA_DAG_AUX_MAX_BYTES} per thread per stage"
        )
    return None


def mma_dag_aux_estimate(
    facts: CuteMmaDagFacts,
    resolved: Sequence[int],
    stages: int,
    threads: int,
    base: int,
) -> tuple[int, str | None]:
    """The aux rings' shared memory behind the frames' ``base`` bytes under
    ``MMA_DAG_AUX_RING`` (each ring 128-byte aligned: ``stages`` stages of
    words and runs, then ``stages + 1`` side tile slots; the bytes
    ``mma_dag_aux_rings`` lays out) and the first loop's per-thread cap
    reason (``mma_dag_aux_cap_reason``; None: every loop fits)."""
    offset = base
    reason: str | None = None
    by_loop: dict[int, list[AuxLoadFacts]] = {}
    for record in facts.aux_loads:
        by_loop.setdefault(record.loop, []).append(record)
    for loop in sorted(by_loop):
        words, vector_bytes, shared_bytes = mma_dag_aux_stage(
            by_loop[loop], resolved, threads
        )
        if reason is None:
            reason = mma_dag_aux_cap_reason(
                loop, words, vector_bytes, shared_bytes, threads, stages
            )
        offset = (offset + 127) // 128 * 128
        offset += mma_dag_aux_ring_bytes(
            threads * words * 4 + vector_bytes, shared_bytes, stages
        )
    return offset - base, reason


def mma_dag_aux_tile_bytes(elements: int, elem_bytes: int = 4) -> int:
    """Bytes of one shared vector of ``elements`` within an aux ring's side
    tile (each vector starts at a 16-byte boundary)."""
    return -(-elements * elem_bytes // 16) * 16


def mma_dag_aux_elements(record: AuxLoadFacts, resolved: Sequence[int]) -> int:
    """Elements of a ``"shared"`` record's side tile entry at ``resolved``
    block sizes: the vector's block extent, or one for a scalar."""
    return 1 if record.axis < 0 else resolved[record.axis]


def mma_dag_aux_ring_bytes(stage_bytes: int, shared_bytes: int, stages: int) -> int:
    """Shared memory of one loop's aux ring: ``stages`` stages of its
    per-thread words and runs (``stage_bytes`` each) followed by the
    ``stages + 1`` slots of its side tile (``shared_bytes`` each: the tile
    of iteration ``i + stages`` is issued one group ahead of operand tile
    ``i + stages - 1``, while iteration ``i``'s is still read)."""
    return stage_bytes * stages + shared_bytes * (stages + 1)


def mma_dag_ring_loops(
    env: CompileEnvironment, program: MmaDagProgram
) -> frozenset[int]:
    """The loops whose cp.async ring stages a tile for the bound inputs: a
    load operand varying with its dot's innermost loop that the packets can
    stage (``async_route_reason`` None), or a derived value's ring load they
    can (``async_tile_reason`` None).  ``MmaDagProgram.loop_has_ring`` is
    the program-level notion (some operand varies with the loop); this is
    the emitter's (``MmaDagPlan.ring_operands`` / ``ring_derived``): an
    operand whose source the packets cannot stage -- an under-aligned base,
    a stride off the 16-byte grid -- takes the synchronous lane pass and
    stages nothing, and a loop of such operands alone has no ring for a
    side tile to ride.  The routes read the bound tensors alone (no config),
    so the facts and every plan agree at the shared frontend's minimum
    dot widths. Plans also check the chosen source width: smaller native
    MMA atoms without a whole raw packet take the synchronous pass. If
    this removes an advertised auxiliary ring, planning rejects that option
    rather than emitting an incomplete ring."""
    loops: set[int] = set()
    for dot in program.dots:
        for operand in (dot.a, dot.b):
            if (
                program.is_ring(dot, operand)
                and async_route_reason(env, operand) is None
            ):
                loops.add(dot.loop)
    for derived in program.derived:
        for access in derived.loads:
            if (
                program.ring_derived_load(derived, access)
                and async_tile_reason(env, access, 1) is None
            ):
                loops.add(derived.loop)
    return frozenset(loops)


def mma_dag_aux_records(
    env: CompileEnvironment, program: MmaDagProgram, loop: Loop
) -> list[tuple[Node, AuxLoadFacts]]:
    """The side loads of innermost ring loop ``loop`` the aux ring stages
    (``MMA_DAG_AUX_RING``), as ``(load node, record)`` in program order: per
    pass operand (a load rewritten by a pointwise pass) each aux load
    varying with the loop -- an fp32 scalar or an fp32 vector across the
    operand's packets (the decay scalar, the gate row) an entry of the
    loop's side tile (``"shared"``: copied once per CTA, the scalar by
    thread 0 and element ``t`` by thread ``t``, read by coordinate; the
    tile is never more packets than the words per thread would be, since
    a packet run spans at least 16 bytes of the operand row) when its
    elements all exist (``side_tile`` below; else the per-thread kind: the
    tile copies the block extent, the per-thread words the unpredicated
    sites alone), a 16-bit scalar a word per thread, a 16-bit vector
    across the packets a word per packet the thread owns, one along the
    source tile's contiguous dim a 16-byte run per packet copied once per
    CTA (a word per packet element where its runs cannot be 16-byte
    copies, or where the dim may run ragged: a run copies the whole block,
    past a ragged extent, while the predicated reads there skip the ring)
    -- and the other per-thread
    side loads varying with the loop that the lanes read at their own
    coordinates (the carry rescale's decay scalar / row, a derived value's
    gate row, a store's or reduction's vector): fp32 scalars and one-dim
    fp32 vectors (``"shared"`` entries of the side tile too) of a tensor
    the program never stores, with no window and no ragged axis (their
    elements all exist: the packets read nothing past an extent).  Whether
    the loop's ring exists for the bound inputs is ``mma_dag_ring_loops``'
    question."""
    from ...language import memory_ops

    index = loop.index
    records: list[tuple[Node, AuxLoadFacts]] = []
    numbers: dict[Node, int] = {}

    def number(node: Node) -> int:
        return numbers.setdefault(node, len(numbers))

    stored = {
        _storage(store.access) for store in (*program.stores, *program.vec_stores)
    }
    ragged = ragged_root_axes(program)

    def side_tile(access: Access) -> bool:
        """Whether ``access`` can take an entry of the side tile: an fp32
        scalar or one-dim vector of a tensor the program never stores, with
        no window and no ragged axis (the tile copies the vector's block
        extent once per CTA, so every element must exist)."""
        return (
            access.dtype == torch.float32
            and len(access.tile_dims) <= 1
            and not access.windows
            # (The tile copies a block of consecutive elements; the picked ones
            # are loaded one by one.)
            and access.gather is None
            and _storage(access) not in stored
            and not any(axis.index in ragged for axis in access.tile_dims)
        )

    for dot in program.dots:
        if dot.loop != index:
            continue
        for operand in (dot.a, dot.b):
            load = operand.load
            if load is None or operand.kind != "load" or not operand.pointwise:
                continue
            es = load.dtype.itemsize
            run_elems = 16 // es
            # The source tile's packets run along its contiguous dim: a
            # vector along it is read as a run, one across it once per packet
            # row.  Over a tile whose two dims are one axis ([C, C]:
            # fwd_h_delta at D = C) the axis names no dim, so the dim is the
            # position the vector was read along (``aux_positions``: ``v[:,
            # None]`` 0, ``v[None, :]`` 1; an implicit trailing broadcast the
            # last) -- read along both, it takes a word per packet element.
            contiguous = next(
                j for j, stride in enumerate(load.tile_dim_strides) if stride == 1
            )
            along = load.tile_dims[contiguous]
            one_axis = operand.rows is operand.cols
            for access in operand.aux_loads:
                if (
                    program.level(access) != index
                    or access.grouped
                    or access.gather is not None
                ):
                    continue
                geometry = {
                    "rows": operand.rows.index,
                    "cols": operand.cols.index,
                    "along": along.index,
                    "operand_bytes": es,
                }
                both = False
                if not access.tile_dims:
                    along_vector = False
                elif one_axis:
                    positions = program.aux_positions.get(access.node, (1,))
                    along_vector = positions == (contiguous,)
                    both = len(positions) > 1
                else:
                    along_vector = access.tile_dims[0] is along
                shared = side_tile(access)
                if not access.tile_dims:
                    kind = "shared" if shared else "scalar"
                elif both:
                    kind = "packed"
                elif not along_vector:
                    kind = "shared" if shared else "across"
                elif (
                    len(access.tile_dims) == 1
                    and access.dtype in (torch.float16, torch.bfloat16, torch.float32)
                    and (run_elems * access.dtype.itemsize) % 16 == 0
                    and aux_run_reason(env, access) is None
                    and along.index not in ragged
                ):
                    kind = "run"
                else:
                    kind = "packed"
                records.append(
                    (
                        access.node,
                        AuxLoadFacts(
                            index,
                            kind,
                            number(access.node),
                            access.tile_dims[0].index if access.tile_dims else -1,
                            access.dtype.itemsize,
                            **geometry,
                        ),
                    )
                )
    operand_nodes = {node for node, _record in records}
    scalar_nodes = {access.node for access in program.scalar_loads}
    for access in program.accesses:
        node = access.node
        if (
            _is_call(node, memory_ops.store)
            or node in scalar_nodes
            or node in operand_nodes
            or node in numbers
        ):
            continue
        if not side_tile(access) or program.level(access) != index:
            continue
        if not access.tile_dims:
            records.append((node, AuxLoadFacts(index, "shared", number(node))))
        else:
            records.append(
                (
                    node,
                    AuxLoadFacts(
                        index,
                        "shared",
                        number(node),
                        access.tile_dims[0].index,
                        access.dtype.itemsize,
                    ),
                )
            )
    return records


def mma_dag_aux_loads(
    env: CompileEnvironment, program: MmaDagProgram
) -> dict[int, list[tuple[Node, AuxLoadFacts]]]:
    """Innermost ring loop of the bound inputs (``mma_dag_ring_loops``) ->
    the side loads its aux ring stages (``mma_dag_aux_records``), for the
    loops that have some."""
    result: dict[int, list[tuple[Node, AuxLoadFacts]]] = {}
    for index in sorted(mma_dag_ring_loops(env, program)):
        loop = program.loops[index]
        if not loop.innermost:
            continue
        records = mma_dag_aux_records(env, program, loop)
        if records:
            result[index] = records
    return result


def mma_dag_aux_reason(facts: CuteMmaDagFacts, mode: str) -> str | None:
    """Why ``cute_mma_dag_aux='ring'`` has no subject for this config (None:
    it has): the warp mode with a side load varying with an innermost ring
    loop of the bound inputs (``CuteMmaDagFacts.aux_candidates``)."""
    if mode != MMA_DAG_WARP:
        return "the tensor-memory renderers prefetch their own side loads"
    if not facts.aux_candidates:
        return "no per-thread side load varies with an innermost ring loop"
    return None


def mma_dag_raw_slots(slots: int) -> int:
    """Ring slots of a converted operand's raw source tile beside an operand
    ring of ``slots``: iteration ``i``'s pass consumes its raw tile before
    the iteration barrier, and the refill past that barrier (for iteration
    ``i + slots - 1``) may take the slot over, so ``slots - 1`` raw tiles are
    ever live (one at two stages); a single-slot tile keeps one."""
    return max(1, slots - 1)


def mma_dag_frame_bytes(
    loops: Sequence[LoopFacts],
    items: Sequence[tuple[int, int]],
    overlays: Sequence[tuple[int, int]] = (),
) -> int:
    """Shared memory of ``items`` (``(frame, bytes)``) laid out by frame: a
    loop's frame holds its own tiles and, past them, the frames of its
    nested loops; sibling loops never run together, so their frames share
    one extent (the largest).  The root frame (-1) is live throughout.
    ``overlays`` (``(frame, bytes)``) are dead once the frame's nested loops
    start and share their extent."""
    own: dict[int, int] = {}
    for frame, nbytes in items:
        own[frame] = own.get(frame, 0) + nbytes
    overlaid: dict[int, int] = {}
    for frame, nbytes in overlays:
        overlaid[frame] = overlaid.get(frame, 0) + nbytes
    children: dict[int, list[int]] = {}
    for index, loop in enumerate(loops):
        children.setdefault(loop.parent, []).append(index)

    def size(frame: int) -> int:
        nested = [size(child) for child in children.get(frame, ())]
        return own.get(frame, 0) + max(max(nested, default=0), overlaid.get(frame, 0))

    return size(-1)


def mma_dag_warp_layout(
    bm: int, bn: int, warps: int, n_first: bool = False
) -> tuple[int, int] | None:
    """``(wm, wn)`` warps along M and N of a ``bm x bn`` fragment: M split
    first (``warp_mma_warp_layout``) or N split first.

    A fragment that feeds a B operand from registers needs every warp to own
    whole K rows (``wm == 1``), the N-first grid; one that feeds A needs whole
    M rows (``wn == 1``), the M-first grid.
    """
    if not n_first:
        return warp_mma_warp_layout(bm, bn, warps)
    if warps < 1 or bm % 16 or bn % 8:
        return None
    wn = min(warps, bn // 8)
    if warps % wn:
        return None
    wm = warps // wn
    if (bm // 16) % wm:
        return None
    return wm, wn


def mma_dag_vec_split(
    vec: VecFacts,
    facts: CuteMmaDagFacts,
    resolved: Sequence[int],
    layouts: Layouts,
    warps: int,
) -> int | None:
    """The warp split a vector family follows (``wm`` of its fragments for a
    row vector, ``wn`` for a column vector), None when the fragments
    disagree (the layouts cannot carry the vector)."""
    if vec.orient == "scalar":
        return 1
    splits: set[int] = set()
    for slot in vec.frags:
        rows, cols = facts.frags[slot]
        shape = (resolved[rows], resolved[cols])
        layout = layouts.get(shape) or warp_mma_warp_layout(*shape, warps)
        if layout is None:
            return None
        splits.add(layout[0] if vec.orient == "rows" else layout[1])
    if len(splits) != 1:
        return None
    return splits.pop()


def mma_dag_vec_violations(
    facts: CuteMmaDagFacts, resolved: Sequence[int], layouts: Layouts, warps: int
) -> int:
    """How many vector families the layouts cannot carry."""
    return sum(
        1
        for vec in facts.vecs
        if mma_dag_vec_split(vec, facts, resolved, layouts, warps) is None
    )


def mma_dag_vec_regs(
    facts: CuteMmaDagFacts, resolved: Sequence[int], layouts: Layouts, warps: int
) -> int:
    """fp32 registers per lane the vector slots hold: a row vector over an
    extent ``E`` split ``wm`` ways is ``E / wm / 8`` words (rows ``g`` and
    ``g + 8`` of each 16-row atom), a column vector ``E / wn / 8``."""
    regs = 0
    for vec in facts.vecs:
        split = mma_dag_vec_split(vec, facts, resolved, layouts, warps)
        if split is None:
            continue
        if vec.orient == "scalar":
            regs += 1
        else:
            regs += max(1, resolved[vec.axis] // split // 8)
    return regs


def mma_dag_vec_scratch(
    facts: CuteMmaDagFacts, resolved: Sequence[int], layouts: Layouts, warps: int
) -> int:
    """The shared scratch the vector operations share (one write, barrier,
    read, barrier at a time): the largest of the cross-warp halves of the
    reductions (one fp32 vector per warp along the other split), the
    row / column relayouts (one vector) and the scalar reductions (one
    value per warp)."""
    scratch = 0
    for vec in facts.vecs:
        if vec.orient == "scalar":
            scratch = max(scratch, warps * 4)
            continue
        rows, cols = facts.frags[vec.frags[0]]
        shape = (resolved[rows], resolved[cols])
        layout = layouts.get(shape) or warp_mma_warp_layout(*shape, warps)
        if layout is None:
            continue
        other = layout[1] if vec.orient == "rows" else layout[0]
        scratch = max(scratch, max(other, 1) * resolved[vec.axis] * 4)
    for slot, _orient in facts.scans:
        rows, cols = facts.frags[slot]
        shape = (resolved[rows], resolved[cols])
        layout = layouts.get(shape) or warp_mma_warp_layout(*shape, warps)
        if layout is None:
            continue
        scratch = max(scratch, layout[0] * resolved[cols] * 4)
    return scratch


def mma_dag_transient_regs(
    facts: CuteMmaDagFacts,
    resolved: Sequence[int],
    warps: int,
    *,
    solution: tuple[Layouts, tuple[str, ...], int] | None = None,
) -> int:
    """Registers one dot holds beside the fragments: the A words repacked
    from a fragment for the whole K extent (identity route; one K step of
    ``ldmatrix`` A fragments otherwise) plus one K step of B fragments for
    every n atom.  The dots run one after another, so the largest counts.
    ``solution``: the caller's ``mma_dag_layout_solution`` at these sizes
    and ``warps``, if it has one."""
    # The solver's warp grids and routes (M-first grids, fragment operands
    # repacked, without edge facts).
    layouts: Layouts = {}
    routes: dict[tuple[int, str], str] = {}
    if facts.edges:
        layouts, edge_routes, _bytes = solution or mma_dag_layout_solution(
            facts, resolved, warps
        )
        for edge, route in zip(facts.edges, edge_routes, strict=True):
            key = (edge.consumer, edge.role)
            if route in REGISTER_ROUTES or key not in routes:
                routes[key] = route
    most = 0
    for facts_dot in facts.dots:
        rows, cols = facts.frags[facts_dot.slot]
        bm, bn = resolved[rows], resolved[cols]
        layout = layouts.get((bm, bn)) or warp_mma_warp_layout(bm, bn, warps)
        if layout is None:
            continue
        wm, wn = layout
        wtm, wtn = bm // wm, bn // wn
        k = resolved[facts_dot.k]
        a_route = routes.get((facts_dot.slot, "a"), ROUTE_IDENTITY)
        b_route = routes.get((facts_dot.slot, "b"), ROUTE_MOVMATRIX)
        # Words per K step and atom: a 16-bit K step is 16 K (four A words
        # per m atom, two B words per n atom), a tf32 one eight K.
        k_per_word = 64 if facts_dot.elem_bytes == 2 else 32
        a_words = (
            wtm * k // k_per_word
            if facts_dot.a_identity and wn == 1 and a_route in REGISTER_ROUTES
            else wtm // 4
        )
        # A register-routed B fragment binds its words for every K step.
        b_words = (
            k * wtn // k_per_word
            if facts_dot.b_frag and b_route in REGISTER_ROUTES
            else wtn // 4
        )
        most = max(most, a_words + b_words)
    return most


def cluster_split_axis(program: MmaDagProgram) -> Axis | None:
    """The full-slice (``rdim``) axis a thread-block cluster may split so
    each CTA holds a slice of its columns: the columns of some fragment
    slot, the rows of none, no dot's K extent, and no vector along it (a
    vector along the split axis would be scattered over the cluster, a
    contraction over it would be cut short).  None when there is no such
    axis or there are several."""
    cols = {cols for _rows, cols in program.slots if cols.kind == AXIS_RDIM}
    rows = {rows for rows, _cols in program.slots}
    k_axes = {dot.k for dot in program.dots}
    vec_axes = {slot.axis for slot in program.vec_slots if slot.axis is not None}
    candidates = [
        axis
        for axis in program.axes
        if axis in cols
        and axis not in rows
        and axis not in k_axes
        and axis not in vec_axes
    ]
    return candidates[0] if len(candidates) == 1 else None


class Reason(str):
    """Why a config cannot run the program, as ``mma_dag_config_reason`` and
    the tcgen05 / region admission behind it return it.  A plain ``str`` to
    every caller (``is None`` checks, ``f"{key}: {reason}"`` wrappers, the
    exact-text pins), carrying ``knob``: the config key whose smaller or
    default value may lift the refusal -- ``cute_mma_dag_stages`` for the
    shared-memory budgets (``mma_dag_repair`` sheds stages on that tag), a
    knob's own key where the knob is out of its choices or has no subject
    in the mode; None for the tile rules and the register / tensor-memory
    budgets, which no single knob owns."""

    __slots__ = ("knob",)
    knob: str | None

    def __new__(cls, text: str, knob: str | None = None) -> Self:
        reason = super().__new__(cls, text)
        reason.knob = knob
        return reason


def epilogue_knob_admitted(facts: CuteMmaDagFacts) -> bool:
    """Whether ``cute_mma_dag_epilogue`` has a subject: a tensor-memory
    region program whose root epilogue stores fragments (the streamed form
    reads such a block's rows chunk by chunk where they span more than one
    64-column load; narrower rows keep the whole-row form either way)."""
    tc = facts.tcgen05
    return tc is not None and tc.regions and bool(tc.root_store_slots)


def fixup_admitted(facts: CuteMmaDagFacts) -> bool:
    """Whether the fixup split (``cute_mma_dag_split = "fixup"``) can lower
    the program: a split axis, and the fixup grid folds the row tile and
    the N tile into one launch dim (``pid // tiles``, ``pid % tiles``), so
    exactly one root tile axis and no leading (batch) axes.  The knob's
    fragment, the seeds and the repairs offer the fixup form only here.

    Not a program that has both a loop whose bound follows the row tile
    and a row reduction along the split axis inside a loop.  A round in a
    loop body runs once per trip and counts itself
    (``emit_fixup_exchange``, ``fixup_round_counter``; the cluster split's
    ``cluster_rounds_counted``).  The grid's counted round was run on the
    device under static and loaded loop bounds, on the configs the grid
    had before the row tile's bound, the pair, the ring prefetch and the
    wider seed came to it.  A program with a bound that follows the row
    tile did not compile on the grid until the grid defined its trip
    counts (``define_axis_bases``); with such a round it is kept to the
    cluster split.  And what is new on the grid keeps off every program
    with such a round: the pair (``pair_admitted``), the ring prefetch
    (``mma_dag_ring_prefetch_reason``) and the wider fixup seed
    (``cute_mma_dag_tcgen05.tcgen05_wider_fixup_seed``)."""
    if facts.split_axis < 0:
        return False
    kinds = [axis.kind for axis in facts.axes]
    if kinds.count(AXIS_ROOT) != 1 or AXIS_LEAD in kinds:
        return False
    return not (
        facts.looped_split_reduces and any(loop.end is not None for loop in facts.loops)
    )


def mma_dag_axis_base(axis: Axis) -> str:
    """The emitters' name for the CTA's first index along ``axis`` (loop
    axes: per iteration)."""
    return f"md_a{axis.index}"


def grid_root_axis(plan: MmaDagPlan) -> Axis | None:
    """The root tile axis of a plan on the fixup or pair grid
    (``MMA_DAG_SPLIT_GRID`` over more than one N tile), None for every
    other plan.  Those grids fold the N tiles of a row tile, and a pair's
    two row tiles, into the launch dim, so the launch index is no row tile:
    the tile's first row is the base their emitter decodes
    (``define_axis_bases``), which is what ``tile.begin`` / ``tile.id`` and
    their symbols have to read (``CuteBackend.tile_begin_expr``)."""
    if plan.cluster <= 1 or plan.split_mode not in MMA_DAG_SPLIT_GRID:
        return None
    return next(axis for axis in plan.program.axes if axis.kind == AXIS_ROOT)


def pair_admitted(facts: CuteMmaDagFacts) -> bool:
    """Whether the pair split (``cute_mma_dag_split = "pair"``) can lower
    the program: the fixup grid's programs whose one dot is a plain K loop
    over two loaded tiles, its B columns along the split axis
    (``cute_mma_dag_tcgen05_regions.region_pair``), and no exchange round
    inside a loop (``fixup_admitted`` says why).  A fact of the program:
    what a bind's tensors add is ``pair_bind_reason``."""
    tc = facts.tcgen05
    return (
        fixup_admitted(facts)
        and tc is not None
        and tc.pair_item >= 0
        and not facts.looped_split_reduces
    )


def pair_bind_reason(facts: CuteMmaDagFacts) -> str | None:
    """Why the pair split cannot run an admitted program (``pair_admitted``)
    on the bound tensors (None: it can): TMA has to stage both tiles of the
    dot, and a base that is not proven 16-byte aligned or a stride off the
    16-byte grid takes the synchronous pass instead, which the planner
    refuses under the pair (``Tcgen05Facts.pair_direct``).  The
    normalization falls back to the one-CTA grid on it and the seeds leave
    the pair out; the split's choices do not read it."""
    tc = facts.tcgen05
    if tc is not None and tc.pair_item >= 0 and not tc.pair_direct:
        return (
            f"{MMA_DAG_SPLIT_KEY}={MMA_DAG_SPLIT_PAIR!r} needs both operand "
            "tiles staged by TMA (a 16-byte aligned base and strides)"
        )
    return None


def pair_row_tiles_reason(
    facts: CuteMmaDagFacts, sizes: Mapping[int, object]
) -> str | None:
    """Why the root tile of ``sizes`` cannot pair up (None: it can, or
    neither ``sizes`` nor the kernel names its size): the launch's row
    tiles form two-CTA clusters, so their count is even.  A tile whose
    size the kernel fixes is in no config's ``sizes``
    (``CuteMmaDagFacts.block_size``)."""
    for index, axis in enumerate(facts.axes):
        if axis.kind != AXIS_ROOT:
            continue
        size = facts.block_size(index, sizes)
        if size is not None and size > 0 and (axis.extent // size) % 2:
            return (
                f"{MMA_DAG_SPLIT_KEY}={MMA_DAG_SPLIT_PAIR!r} pairs adjacent row "
                f"tiles: {axis.extent // size} tiles of {size} rows are an odd count"
            )
    return None


def head_group(axis: AxisFacts) -> bool:
    """Whether ``axis`` is a group of leading coordinates of a fixed size G
    (the query heads of one KV head, ``block_size=[1, num_queries_per_kv]``),
    whose size need not be a power of two: the group is no tile dim.  The
    matcher admits it only where every access folds it into the rows of a
    tile (``RowMap``), whose ``G * q_block`` rows are an rdim the config
    sizes; such rows are computed over the next power of two
    (``mma_dag_padded_row``), the extra rows dead (``padded_fragment_rows``).
    The emitters render every quotient and remainder by G as integer
    division (``row_index``, a limit's ``row // G``, ``repeat_interleave``,
    a scalar ``tile.begin // G``), and the grid holds whole groups (the
    matcher requires G to divide the extent).  The tensor-memory mode
    fetches such rows as one box and keeps the rows past it dead
    (``padded_folded_rows``)."""
    return axis.kind == AXIS_LEAD and axis.fixed is not None


def apply_mma_dag_cluster(
    facts: CuteMmaDagFacts,
    sizes: dict[int, object],
    cluster: object,
    split: object = MMA_DAG_SPLIT_CLUSTER,
) -> str | None:
    """Resolve the ``cute_mma_dag_cluster`` knob (under the ``split`` mode)
    into ``sizes``: the split axis's per-CTA extent under its block id.
    Returns why ``cluster`` is illegal for the program (None: applied; 1
    leaves ``sizes`` alone)."""
    if type(cluster) is not int or cluster not in MMA_DAG_CLUSTER_CHOICES:
        return f"{MMA_DAG_CLUSTER_KEY} {cluster!r} must be one of {MMA_DAG_CLUSTER_CHOICES}"
    if split not in MMA_DAG_SPLIT_CHOICES:
        return f"{MMA_DAG_SPLIT_KEY} {split!r} must be one of {MMA_DAG_SPLIT_CHOICES}"
    if cluster == 1:
        return None
    if split == MMA_DAG_SPLIT_CLUSTER and cluster > MMA_DAG_CLUSTER_MAX:
        return (
            f"{MMA_DAG_CLUSTER_KEY}={cluster}: a portable thread-block cluster "
            f"holds at most {MMA_DAG_CLUSTER_MAX} CTAs ({MMA_DAG_SPLIT_KEY}="
            f"{MMA_DAG_SPLIT_FIXUP!r} splits the axis over a grid)"
        )
    if split in MMA_DAG_SPLIT_GRID:
        if cluster > MMA_DAG_FIXUP_MAX_TILES:
            return (
                f"{MMA_DAG_CLUSTER_KEY}={cluster}: the fixup grid holds at most "
                f"{MMA_DAG_FIXUP_MAX_TILES} tiles of a row (its CTAs wait for "
                "each other)"
            )
        if not fixup_admitted(facts):
            return (
                f"{MMA_DAG_SPLIT_KEY}={split!r} needs one root tile "
                "axis and no leading axes"
            )
    if split == MMA_DAG_SPLIT_PAIR:
        if not pair_admitted(facts):
            return (
                f"{MMA_DAG_SPLIT_KEY}={MMA_DAG_SPLIT_PAIR!r} needs one dot in a "
                "plain K loop over two loaded 16-bit tiles, its B columns along "
                "the split axis"
            )
        reason = pair_bind_reason(facts) or pair_row_tiles_reason(facts, sizes)
        if reason is not None:
            return reason
    if facts.split_axis < 0:
        return (
            f"{MMA_DAG_CLUSTER_KEY}={cluster}: the program has no full-slice "
            "fragment axis a cluster could split"
        )
    axis = facts.axes[facts.split_axis]
    if axis.extent % cluster:
        return (
            f"{MMA_DAG_CLUSTER_KEY}={cluster} must divide the extent "
            f"{axis.extent} of the split axis"
        )
    sizes[axis.block_id] = axis.extent // cluster
    return None


def mma_dag_config_reason(
    facts: CuteMmaDagFacts,
    sizes: Mapping[int, object],
    warps: object,
    stages: object,
    mode: str = MMA_DAG_WARP,
    derived: str = MMA_DAG_DERIVED_EXCHANGE,
    epilogue: str = MMA_DAG_EPILOGUE_ROW,
    lookahead: str = MMA_DAG_LOOKAHEAD_OFF,
    aux: str = MMA_DAG_AUX_REGISTER,
    persistent: bool = False,
    pass_warps: str = MMA_DAG_PASS_WARPS_OFF,
    chain_groups: int = 1,
    exchange: str = MMA_DAG_EXCHANGE_AUTO,
    store: str = MMA_DAG_STORE_STAGED,
    loads: str = MMA_DAG_LOADS_TMA,
    pair: bool = False,
) -> Reason | None:
    """Why the block sizes / warps / stages cannot run the program in
    ``mode`` (None: they can).

    ``sizes`` maps block ids to the config's block sizes (the split axis's
    per-CTA extent included, see ``apply_mma_dag_cluster``); ``derived`` is
    the ``cute_mma_dag_derived`` route (it sizes the pass chains' tiles);
    ``epilogue`` the ``cute_mma_dag_epilogue`` layout (it sizes the
    tensor-memory epilogue's register budget); ``lookahead`` the
    ``cute_mma_dag_lookahead`` schedule (it doubles the ring loop's dot
    slot in tensor memory); ``aux`` the ``cute_mma_dag_aux`` route (the
    warp mode's aux rings take shared memory); ``persistent`` the
    ``cute_mma_dag_persistent`` launch (a tensor-memory region program's
    root items then live beside the loop frames); ``pass_warps`` the
    ``cute_mma_dag_pass_warps`` schedule (``mma`` adds the streamed loops'
    ``ready`` barriers and needs their accumulators in tensor memory);
    ``exchange`` the ``cute_mma_dag_exchange`` route (``smem`` adds the
    warp mode's register-routed operands' exchange tiles; the tensor-memory
    mode's shared memory counts every exchange tile in either route),
    ``store`` / ``loads`` the ``cute_mma_dag_store`` / ``cute_mma_dag_loads``
    routes, which decide which of the warp mode's tiles its planner
    allocates under ``smem`` (``mma_dag_warp_smem``);
    ``pair`` the ``cute_mma_dag_split = "pair"`` grid (its B ring tile is
    half the slice per CTA, and it keeps one tile per CTA in program order).
    """
    if any(axis.dynamic for axis in facts.axes) and (
        persistent
        or pass_warps in MMA_DAG_ATTENTION_PASS_WARPS
        or (
            mode != MMA_DAG_WARP
            and any(axis.dynamic and axis.kind != AXIS_LEAD for axis in facts.axes)
        )
    ):
        # The persistent schedules count their work items from the extents,
        # and the tensor-memory renderers keep whole root tiles (a runtime
        # extent is predicated per CTA tile); a runtime count of leading
        # coordinates only sizes the flat grid, in either mode.
        return Reason("a runtime extent runs only on the warp path's flat grid")
    if facts.native_s2f6_operands and pass_warps not in MMA_DAG_ATTENTION_PASS_WARPS:
        return Reason(
            "native S2F6 operands require the proved attention transport",
            MMA_DAG_PASS_WARPS_KEY,
        )
    if facts.mapped_io and pass_warps not in MMA_DAG_ATTENTION_PASS_WARPS:
        return Reason(
            "folded storage index maps require the proved attention transport",
            MMA_DAG_PASS_WARPS_KEY,
        )
    if mode == MMA_DAG_TCGEN05:
        from .cute_mma_dag_tcgen05 import tcgen05_warps_reason

        warps_reason = tcgen05_warps_reason(warps)
        if warps_reason is not None:
            return warps_reason
    elif type(warps) is not int or warps not in MMA_DAG_WARP_CHOICES:
        return Reason(
            f"{MMA_DAG_WARPS_KEY} {warps!r} must be one of {MMA_DAG_WARP_CHOICES}",
            MMA_DAG_WARPS_KEY,
        )
    if persistent and mode != MMA_DAG_TCGEN05:
        return Reason(
            f"{MMA_DAG_PERSISTENT_KEY} needs the tcgen05 mode", MMA_DAG_PERSISTENT_KEY
        )
    if type(stages) is not int or stages not in MMA_DAG_STAGE_CHOICES:
        return Reason(
            f"{MMA_DAG_STAGES_KEY} {stages!r} must be one of {MMA_DAG_STAGE_CHOICES}",
            MMA_DAG_STAGES_KEY,
        )
    if aux not in MMA_DAG_AUX_CHOICES:
        return Reason(
            f"{MMA_DAG_AUX_KEY} {aux!r} must be one of {MMA_DAG_AUX_CHOICES}",
            MMA_DAG_AUX_KEY,
        )
    if mode == MMA_DAG_TCGEN05 and aux != MMA_DAG_AUX_REGISTER:
        return Reason(f"{MMA_DAG_AUX_KEY}={aux!r} needs the warp mode", MMA_DAG_AUX_KEY)
    resolved: list[int] = []
    for index, axis in enumerate(facts.axes):
        size = facts.block_size(index, sizes)
        if size is None:
            return Reason(
                f"the block size of tile axis {axis.block_id} must be an integer"
            )
        if size <= 0 or (size & (size - 1) and not head_group(axis)):
            return Reason(
                f"block size {size} of tile axis {axis.block_id} must be a power of two"
            )
        if size < axis.min_block:
            return Reason(
                f"block size {size} of tile axis {axis.block_id} must be at least "
                f"{axis.min_block}: each CTA must start at a whole move along "
                "this contiguous dim"
            )
        if axis.kind in (AXIS_ROOT, AXIS_LOOP) and not axis.divides(size):
            # A root tile past its extent (a 16-row MMA atom over M = 8)
            # runs on the warp path where the emitter predicates the ragged
            # rows; the tensor-memory renderers keep whole tiles.
            attention = facts.attention
            attention_padding = (
                pass_warps in MMA_DAG_ATTENTION_PASS_WARPS
                and attention is not None
                and not axis.dynamic
                and index == attention.query_axis
                and axis.extent == attention.query_rows
                and size == attention.query_block
            )
            if (
                axis.kind == AXIS_ROOT
                and not attention_padding
                and index in varying_bound_axes(facts)
            ):
                return Reason(
                    f"block size {size} must divide the extent {axis.extent} of tile "
                    f"axis {axis.block_id}: a loop bound varies with its tiles"
                )
            # A ragged static loop: a static bound the block does not divide,
            # on an axis the per-access predication covers, with no whole-
            # block side copy along it (the side tile and runs copy every
            # element of the block).
            bounded = (
                axis.kind == AXIS_LOOP
                and index in facts.ragged_loop_axes
                and any(
                    loop.end is not None
                    and loop.axis == index
                    # (A bound that varies over the CTAs guards its elements
                    # itself where a fragment runs along the tile,
                    # ``MmaDagPlan.partial_axes``.)
                    and (loop.fragments or sympy.sympify(loop.end).is_Integer)
                    for loop in facts.loops
                )
                and not any(
                    index in (record.axis, record.along)
                    and record.kind in ("shared", "run")
                    for record in facts.aux_loads
                )
            )
            # A partial last tile on a tail axis (``tail_root_axes``): the
            # warp path predicates it like a ragged axis' last tile, where
            # no whole-block side copy runs along the axis.
            tail = (
                axis.tail > 0
                and size >= axis.tail
                and not any(
                    record.axis == index and record.kind in ("shared", "run")
                    for record in facts.aux_loads
                )
            )
            chain_tma_tail = (
                mode == MMA_DAG_TCGEN05
                and epilogue == MMA_DAG_EPILOGUE_CHAIN
                and facts.tcgen05 is not None
                and facts.tcgen05.vertical_chain is not None
                and not axis.dynamic
            )
            if (
                not attention_padding
                and not chain_tma_tail
                and not ((axis.ragged or tail) and mode == MMA_DAG_WARP)
                and not (bounded and mode == MMA_DAG_WARP)
            ):
                if axis.dynamic:
                    return Reason(
                        f"the runtime extent of tile axis {axis.block_id} needs "
                        "the warp path's predication of a partial last tile"
                    )
                return Reason(
                    f"block size {size} must divide the extent {axis.extent} of tile axis {axis.block_id}"
                )
        resolved.append(size)
    for index in facts.k_axes:
        if resolved[index] % MMA_DAG_K_STEP:
            return Reason(
                f"the dot K extent {resolved[index]} must be a multiple of {MMA_DAG_K_STEP}"
            )
    if facts.unstaged_byte_tiles and mode == MMA_DAG_WARP:
        return Reason(
            "a register-converted byte tile must stage whole packets (its source "
            "is not provably 16-byte aligned)"
        )
    for index in facts.int8_k_axes:
        if resolved[index] % MMA_DAG_INT8_K_STEP:
            return Reason(
                f"the int8 dot K extent {resolved[index]} must be a multiple of "
                f"{MMA_DAG_INT8_K_STEP}"
            )
    for loop in facts.loops:
        if loop.end is None:
            continue
        _lo, _hi, aligned = loop_trip_range(loop.end, facts.axes, resolved, loop.axis)
        if (
            mode == MMA_DAG_TCGEN05
            and sympy.sympify(loop.end).is_Integer
            and facts.axes[loop.axis].fixed is None
        ):
            # (A static extent: the block was checked against it above.)
            continue
        if not aligned and mode == MMA_DAG_TCGEN05:
            # The tcgen05 emitters walk a static trip count (the planner
            # declines the partial trip; the seeds and the search must not
            # offer it).
            return Reason(
                f"the bound of the loop over tile axis {facts.axes[loop.axis].block_id}"
                f" is not a multiple of its block size {resolved[loop.axis]} in every"
                " CTA: the tcgen05 mode runs no partial trip"
            )
        if not aligned and not loop.maskable:
            return Reason(
                f"the bound of the loop over tile axis {facts.axes[loop.axis].block_id}"
                f" is not a multiple of its block size {resolved[loop.axis]} in every"
                " CTA and no operand pass can mask the partial trip"
            )
        if not aligned and not loop_end_multiple(
            loop.end, facts.axes, resolved, loop.packet
        ):
            return Reason(
                f"the bound of the loop over tile axis {facts.axes[loop.axis].block_id}"
                f" is not a multiple of the {loop.packet} elements of a 16-byte packet"
                " of an operand in every CTA"
            )
        if not aligned and loop.masks_fragment and derived == MMA_DAG_DERIVED_PASS:
            return Reason(
                f"the bound of the loop over tile axis {facts.axes[loop.axis].block_id}"
                f" is not a multiple of its block size {resolved[loop.axis]} in every"
                " CTA: the exchange of a computed operand masks the partial trip, the"
                f" {derived!r} route does not"
            )
        if not aligned and loop.fragments and loop.axis not in facts.ragged_loop_axes:
            return Reason(
                f"the bound of the loop over tile axis {facts.axes[loop.axis].block_id}"
                f" is not a multiple of its block size {resolved[loop.axis]} in every"
                " CTA and its elements past the bound cannot be predicated"
            )
        if (
            not aligned
            and loop.fragments
            and not loop_end_multiple(loop.end, facts.axes, resolved, loop.move)
        ):
            return Reason(
                f"the bound of the loop over tile axis {facts.axes[loop.axis].block_id}"
                f" can fall inside a move of {loop.move} elements along it"
            )
    if pass_warps in MMA_DAG_ATTENTION_PASS_WARPS:
        from .paged_attention_config import paged_attention_config_reason

        reason = paged_attention_config_reason(
            facts,
            sizes,
            {
                MMA_DAG_KEY: mode,
                MMA_DAG_PASS_WARPS_KEY: pass_warps,
                MMA_DAG_WARPS_KEY: warps,
                MMA_DAG_STAGES_KEY: stages,
                MMA_DAG_DERIVED_KEY: derived,
                MMA_DAG_EPILOGUE_KEY: epilogue,
                MMA_DAG_LOOKAHEAD_KEY: lookahead,
                MMA_DAG_AUX_KEY: aux,
                MMA_DAG_PERSISTENT_KEY: int(persistent),
                MMA_DAG_CLUSTER_KEY: facts.cluster_of(sizes),
            },
        )
        return None if reason is None else Reason(reason, MMA_DAG_PASS_WARPS_KEY)
    assert type(warps) is int
    if mode == MMA_DAG_TCGEN05:
        from .cute_mma_dag_tcgen05 import tcgen05_config_reason

        return tcgen05_config_reason(
            facts,
            resolved,
            warps,
            stages,
            derived,
            epilogue=epilogue,
            lookahead=lookahead,
            persistent=persistent,
            pass_warps=pass_warps,
            chain_groups=chain_groups,
            pair=pair,
        )
    if pair:
        return Reason(
            f"{MMA_DAG_SPLIT_KEY}={MMA_DAG_SPLIT_PAIR!r} needs the tcgen05 mode",
            MMA_DAG_SPLIT_KEY,
        )
    if epilogue != MMA_DAG_EPILOGUE_ROW:
        return Reason(
            f"{MMA_DAG_EPILOGUE_KEY}={epilogue!r} needs the tcgen05 mode",
            MMA_DAG_EPILOGUE_KEY,
        )
    if lookahead != MMA_DAG_LOOKAHEAD_OFF:
        return Reason(
            f"{MMA_DAG_LOOKAHEAD_KEY}={lookahead!r} needs the tcgen05 mode",
            MMA_DAG_LOOKAHEAD_KEY,
        )
    if facts.cluster_of(sizes) > 1:
        return Reason(
            f"{MMA_DAG_WARP}: one CTA per root tile (no cluster split)",
            MMA_DAG_CLUSTER_KEY,
        )
    # The warp mode's fragments: a ragged root axis below its atom (a
    # block of one row over M = 1) is computed at the atom.
    resolved = mma_dag_padded_sizes(facts, resolved)
    frag_words: list[int] = []
    for rows, cols in facts.frags:
        bm, bn = resolved[rows], resolved[cols]
        if bm % MMA_DAG_MIN_BM or bn % MMA_DAG_MIN_BN:
            return Reason(
                f"a {bm}x{bn} fragment needs rows in multiples of 16 and columns of 8"
            )
        if warp_mma_warp_layout(bm, bn, warps) is None:
            return Reason(
                f"{warps} warps cannot tile a {bm}x{bn} fragment into 16x8 atoms"
            )
        frag_words.append(bm * bn)
    # The budget is the largest set of fragments live at one program point
    # (an attention tile consumed before the next no-acc dot's result exists
    # shares its registers with it).
    words = max(sum(frag_words[slot] for slot in group) for group in facts.live_groups)
    regs = words // (32 * warps)
    # (One layout solution at these sizes for every count below.)
    solution: tuple[Layouts, tuple[str, ...], int] | None = None
    if facts.vecs:
        solution = mma_dag_layout_solution(facts, resolved, warps)
        layouts = solution[0]
        if mma_dag_vec_violations(facts, resolved, layouts, warps):
            return Reason(
                f"{warps} warps cannot split the fragments of a vector reduction "
                "the same way"
            )
        regs += mma_dag_vec_regs(facts, resolved, layouts, warps)
    if regs > MMA_DAG_MAX_FRAG_REGS:
        return Reason(
            f"the live fragments need {regs} registers per thread over {warps} "
            f"warps (limit {MMA_DAG_MAX_FRAG_REGS})"
        )
    if solution is None and facts.edges:
        solution = mma_dag_layout_solution(facts, resolved, warps)
    live = regs + mma_dag_transient_regs(facts, resolved, warps, solution=solution)
    if live > MMA_DAG_MAX_LIVE_REGS:
        return Reason(
            f"the fragments and one dot's operand words need {live} registers "
            f"per thread over {warps} warps (limit {MMA_DAG_MAX_LIVE_REGS})"
        )
    if aux == MMA_DAG_AUX_RING:
        base = mma_dag_smem_estimate(
            facts, resolved, stages, warps, derived, solution=solution
        )
        _bytes, reason = mma_dag_aux_estimate(facts, resolved, stages, 32 * warps, base)
        if reason is not None:
            return Reason(reason, MMA_DAG_AUX_KEY)
    smem = mma_dag_warp_smem(
        facts,
        resolved,
        stages,
        warps,
        derived,
        aux,
        exchange,
        store,
        loads,
        solution=solution,
    )
    if facts.smem_capacity and smem > facts.smem_capacity:
        return Reason(
            f"{stages} stages of operand tiles need {smem} B of shared memory "
            f"(capacity {facts.smem_capacity})",
            MMA_DAG_STAGES_KEY,
        )
    return None


def _ragged_atom(facts: CuteMmaDagFacts, index: int) -> int:
    """The MMA atom a ragged root axis is computed at: 16 where it is a
    fragment's rows, 8 where its columns (1 for an axis of no fragment)."""
    atom = 1
    for rows, cols in facts.frags:
        if rows == index:
            atom = max(atom, MMA_DAG_MIN_BM)
        elif cols == index:
            atom = max(atom, MMA_DAG_MIN_BN)
    return atom


def mma_dag_padded_sizes(facts: CuteMmaDagFacts, resolved: Sequence[int]) -> list[int]:
    """The warp mode's fragment sizes at the resolved block sizes: a ragged
    root axis (``AxisFacts.ragged``) whose block is below the MMA atom it
    serves -- 16 as fragment rows, 8 as columns -- is padded to the atom
    (the frontend pins a tile over an extent of one to one row; the CTA
    computes the atom and stores its block's rows)."""
    padded = list(resolved)
    for index, axis in enumerate(facts.axes):
        if axis.ragged:
            padded[index] = max(resolved[index], _ragged_atom(facts, index))
    return padded


def mma_dag_ragged_ceilings(facts: CuteMmaDagFacts) -> dict[int, int]:
    """Block id -> MMA atom of each ragged root axis: the block-size search
    ceiling the frontend left at the extent (``BlockSizeSpec.dim_max_size``:
    8 over M = 8) must admit the atom-sized tile the warp path computes and
    the seeds walk (``mma_dag_seed_ladder``: 16 over M = 8).  An extent at or
    above its atom already admits it, and no other block widens: the ragged
    tile is this lowering's, not the backend's.  (An extent of one has the
    frontend's tile, ``AxisFacts.fixed``, under every config.)"""
    return {
        axis.block_id: _ragged_atom(facts, index)
        for index, axis in enumerate(facts.axes)
        if axis.ragged and axis.fixed is None
    }


def _fixed_sizes(facts: CuteMmaDagFacts) -> dict[int, int]:
    """Block id -> size of every axis the config does not size: one for a
    lead, the extent for an rdim (its padded row when the extent is not a
    row the owner takes: ``mma_dag_padded_row``), the kernel's block size
    for a fixed-size tile loop."""
    sizes: dict[int, int] = {}
    for axis in facts.axes:
        if axis.tunable or axis.configured is not None:
            # (A configured rdim is sized by its block's entry.)
            continue
        if axis.fixed is not None:
            sizes[axis.block_id] = axis.fixed
        else:
            sizes[axis.block_id] = 1 if axis.kind == AXIS_LEAD else axis.extent
    return sizes


def mma_dag_repair(
    facts: CuteMmaDagFacts,
    sizes: Mapping[int, object],
    warps: object,
    stages: object,
    mode: str = MMA_DAG_WARP,
) -> tuple[dict[int, int], int, int] | None:
    """A legal ``(sizes, warps, stages)`` near the request: fewer stages
    first, then fewer warps, then the larger tunable tile halved (None: no
    legal config).  The blocks the configured rdims are multiples of are
    tiles here too (``mma_dag_configured_repair_sizes``): the result names
    each one, and halving one halves every rdim it sizes
    (``mma_dag_configured_halving``)."""
    if mode == MMA_DAG_TCGEN05:
        from .cute_mma_dag_tcgen05 import tcgen05_repair

        return tcgen05_repair(facts, sizes, warps, stages)
    tunable = [axis.block_id for axis in facts.axes if axis.tunable]
    fixed = _fixed_sizes(facts)
    current: dict[int, int] = dict(fixed)
    for block_id in tunable:
        value = sizes.get(block_id)
        current[block_id] = value if type(value) is int else 16
    warps_now = warps if type(warps) is int and warps in MMA_DAG_WARP_CHOICES else 8
    stages_now = (
        stages if type(stages) is int and stages in MMA_DAG_STAGE_CHOICES else 4
    )
    configured = mma_dag_configured_repair_sizes(facts, sizes)
    current.update(configured)
    for _ in range(64):
        reason = mma_dag_config_reason(facts, current, warps_now, stages_now)
        if reason is None:
            return current, warps_now, stages_now
        if stages_now > 1 and (
            mma_dag_config_reason(facts, current, warps_now, 1) is None
            or (reason is not None and reason.knob == MMA_DAG_STAGES_KEY)
        ):
            stages_now = max(s for s in MMA_DAG_STAGE_CHOICES if s < stages_now)
            continue
        legal_warps = [
            w
            for w in MMA_DAG_WARP_CHOICES
            if mma_dag_config_reason(facts, current, w, stages_now) is None
        ]
        if legal_warps:
            warps_now = max(legal_warps)
            continue
        # Block id -> the tile that halving the block shrinks: a tunable
        # axis's own, or the largest rdim a configured block sizes.
        candidates = {b: current[b] for b in tunable if current[b] > 1}
        for block_id in configured:
            rdim = mma_dag_configured_halving(facts, current, block_id)
            if rdim is not None:
                candidates[block_id] = rdim
        if not candidates:
            return None
        largest = max(candidates, key=candidates.__getitem__)
        current[largest] //= 2
        # Powers of two below the fragment floors are hopeless for that axis.
        if largest not in configured and current[largest] < 8:
            return None
    return None


def mma_dag_configured_repair_sizes(
    facts: CuteMmaDagFacts, sizes: Mapping[int, object]
) -> dict[int, int]:
    """Block id -> size of each block the configured rdims are multiples
    of (``CuteMmaDagFacts.configured_ranges``) that no root or loop axis
    owns: the request's, at most the block's largest, else the smallest of
    its seed ladder.

    The repairs walk these blocks as tiles of their own: the config sizes
    such an rdim through the block alone (``q_block`` gives the rows of
    ``4 * q_block``), so a repaired tile is a repaired block size, and
    every rdim of the block follows it.  An owned block keeps its axis's
    size, a tunable tile's or a fixed tile's.  (``configured_ranges``
    already leaves out a lead's block, the one row that normalization
    pins.)"""
    owned = {
        axis.block_id for axis in facts.axes if axis.kind in (AXIS_ROOT, AXIS_LOOP)
    }
    configured: dict[int, int] = {}
    for block_id, _low, high in facts.configured_ranges:
        if block_id in owned:
            continue
        value = sizes.get(block_id)
        configured[block_id] = (
            min(value, high)
            if type(value) is int
            else min(mma_dag_configured_ladder(facts, block_id))
        )
    return configured


def mma_dag_configured_halving(
    facts: CuteMmaDagFacts, sizes: Mapping[int, int], block_id: int
) -> int | None:
    """The largest rdim configured block ``block_id`` sizes at ``sizes``,
    where halving the block stays within its range and shrinks some rdim
    it sizes (None: the block is at its smallest size, or every rdim it
    sizes is at its padded row: a ``q_block`` of two gives eight rows of a
    sixteen-row fragment, as one does).  The warp repair halves the block
    whose tile is the largest."""
    value = sizes[block_id]
    low = next(
        low for block, low, _high in facts.configured_ranges if block == block_id
    )
    if value // 2 < low:
        return None
    halved = {**sizes, block_id: value // 2}
    rdims = [
        index
        for index, axis in enumerate(facts.axes)
        if axis.configured is not None and axis.configured[0] == block_id
    ]
    before = [cast("int", facts.block_size(index, sizes)) for index in rdims]
    after = [facts.block_size(index, halved) for index in rdims]
    if before == after:
        return None
    return max(before)


def mma_dag_pass_packets(facts: CuteMmaDagFacts, resolved: Sequence[int]) -> int:
    """16-byte packets of the loop's passed operand tiles per pass-warp
    thread and iteration at the resolved sizes."""
    tc = facts.tcgen05
    if tc is None:
        return 0
    packets = sum(
        resolved[tile.rows] * resolved[tile.cols] * tile.source_bytes // 16
        for tile in tc.tiles
        if tile.region == "loop" and tile.passed
    )
    return packets // (32 * 4)


def mma_dag_cta_count(facts: CuteMmaDagFacts, resolved: Sequence[int]) -> int:
    """CTAs of the grid at the resolved sizes: the leading tiles times the
    root tiles' counts (one CTA per root tile, a ragged tail included)."""
    ctas = facts.grid_blocks
    for index, axis in enumerate(facts.axes):
        if axis.kind == AXIS_ROOT:
            ctas *= -(-axis.extent // resolved[index])
    return ctas


def mma_dag_pass_warps_lead(facts: CuteMmaDagFacts, resolved: Sequence[int]) -> bool:
    """Whether the pass-warp seed leads (becomes the default): a grid of
    one wave -- the serial state chains, one CTA per SM, where the extra
    ring depth costs no occupancy -- whose passes are worth at least
    ``MMA_DAG_PASS_WARP_PACKETS`` per thread and iteration."""
    return (
        facts.sm_count > 0
        and mma_dag_cta_count(facts, resolved) <= facts.sm_count
        and mma_dag_pass_packets(facts, resolved) >= MMA_DAG_PASS_WARP_PACKETS
    )


def streamed_loop_subject(loop: StreamedLoopFacts, derived: str) -> bool:
    """Whether ``cute_mma_dag_pass_warps='mma'`` has a subject in streamed
    candidate ``loop`` at the derived route: the loop streams (no pass
    chain, or the pass route writes the chain's ring tile) and some operand
    takes a pass (the pass warps have work the MMA warp overlaps)."""
    if loop.chains and derived != MMA_DAG_DERIVED_PASS:
        return False
    return bool(loop.passes or loop.chains)


def mma_dag_pass_warps_reason(
    facts: CuteMmaDagFacts,
    warps: int,
    stages: int,
    mode: str,
    pass_warps: str = MMA_DAG_PASS_WARPS_ON,
    derived: str = MMA_DAG_DERIVED_EXCHANGE,
) -> str | None:
    """Why ``cute_mma_dag_pass_warps=pass_warps`` has no subject for this
    config (None: it has).  ``on``: the tcgen05 single-loop emitter at eight
    warps with loop operand passes and a ring of at least two slots (the
    pass warps rewrite the next tile while the chain's MMA reads the current
    one).  ``mma``: a tensor-memory region program with a streamed K loop
    (``Tcgen05Facts.streamed``) whose operand tiles take a pass -- a
    conversion or pointwise rewrite of a loaded tile, or a pass chain --
    where a loop with a pass chain streams under
    ``cute_mma_dag_derived='pass'`` only (the chain's tile is an exchange
    tile otherwise, ``streamed_loop_subject``)."""
    if mode != MMA_DAG_TCGEN05:
        return "the warp mode runs its passes on every warp"
    if pass_warps in MMA_DAG_ATTENTION_PASS_WARPS:
        reason = paged_attention_pass_warps_reason(facts, pass_warps)
        if reason is not None:
            return reason
        attention = facts.attention
        assert attention is not None
        if warps != attention.compute_warps or stages != attention.raw_stages:
            return (
                "the attention schedule needs "
                f"{attention.compute_warps} compute warps and "
                f"{attention.raw_stages} raw stages"
            )
        return None
    if pass_warps == MMA_DAG_PASS_WARPS_MMA:
        if facts.tcgen05 is None or not facts.tcgen05.regions:
            return "the MMA warp serves the region renderer's streamed loops"
        if not facts.tcgen05.streamed:
            return "no K loop streams over ring tiles"
        if not any(
            streamed_loop_subject(loop, derived) for loop in facts.tcgen05.streamed
        ):
            if any(loop.chains for loop in facts.tcgen05.streamed):
                return (
                    f"a streamed loop with a pass chain streams under "
                    f"{MMA_DAG_DERIVED_KEY}={MMA_DAG_DERIVED_PASS!r} only"
                )
            return "no streamed loop operand needs a pass"
        return None
    if facts.tcgen05 is None or facts.tcgen05.regions:
        return "the region renderer has no pass warps"
    if facts.loop_passes == 0:
        return "no loop operand needs a pass"
    if warps != max(MMA_DAG_WARP_CHOICES):
        return f"the pass warps are warps 4-7 of {max(MMA_DAG_WARP_CHOICES)}"
    if stages < 2:
        return "the next tile needs its own ring slot (stages >= 2)"
    return None


def mma_dag_epilogue_reason(
    facts: CuteMmaDagFacts, warps: object, mode: str, fixup: bool | None = None
) -> str | None:
    """Why ``cute_mma_dag_epilogue='split'`` has no subject for this config
    (None: it has): a tensor-memory region program whose epilogue holds
    whole rows nowhere (no fragment reduction, no vector) or whose rows'
    halves meet in the fixup grid's round (row reductions along the split
    axis, ``Tcgen05Facts.split_exchange``), at eight warps (warps 4-7 take
    the other half of every row's columns).  ``fixup``: whether the config
    runs the fixup grid (``cute_mma_dag_split`` in ``MMA_DAG_SPLIT_GRID``,
    ``'fixup'`` or ``'pair'``, over more than one tile); None where the
    caller has the tile alone (the planner declines the other splits of
    such a program)."""
    if mode != MMA_DAG_TCGEN05:
        return "the warp mode has no tensor-memory epilogue"
    tc = facts.tcgen05
    if tc is None or not tc.regions:
        return "the single-loop renderer keeps one row per epilogue thread"
    if not tc.split_epilogue:
        return "a fragment reduction or a vector of the program needs whole rows"
    if warps != max(MMA_DAG_WARP_CHOICES):
        return f"the split epilogue pairs warps 4-7 with 0-3 ({max(MMA_DAG_WARP_CHOICES)} warps)"
    if tc.split_exchange and fixup is False:
        return (
            "the halves of a reduced row meet in the fixup grid's round "
            f"({MMA_DAG_SPLIT_KEY} in {MMA_DAG_SPLIT_GRID!r})"
        )
    return None


def mma_dag_lookahead_reason(
    facts: CuteMmaDagFacts, stages: object, mode: str
) -> str | None:
    """Why ``cute_mma_dag_lookahead='on'`` has no subject for this config
    (None: it has): a tensor-memory region program whose one ring loop is
    a fresh dot and the derived values over it (``region_lookahead``), or
    one with a ring loop whose leading fresh dot only its own iteration's
    first block reads (``region_ahead_loops``: an online-softmax loop), with
    a ring of two slots at least (the next tile lands under the epilogue)."""
    if mode != MMA_DAG_TCGEN05:
        return "the warp mode issues its dots in program order"
    tc = facts.tcgen05
    if tc is None or not tc.regions or (tc.lookahead_loop < 0 and not tc.ahead_loops):
        return "no ring loop starts with a fresh dot its own iteration reads"
    if type(stages) is not int or stages < 2:
        return "the next tile needs its own ring slot (stages >= 2)"
    return None


def mma_dag_persistent_reason(
    facts: CuteMmaDagFacts, mode: str, lookahead: str = MMA_DAG_LOOKAHEAD_OFF
) -> str | None:
    """Why ``cute_mma_dag_persistent`` has no subject for this config
    (None: it has): the tensor-memory mode -- the single-loop renderer's
    tile loop, or a region program the tile loop admits
    (``Tcgen05Facts.persistent_reason``: static root loop trips) under the
    program-order ring schedule (the lookahead loop keeps one tile per
    CTA)."""
    if mode != MMA_DAG_TCGEN05:
        return "the warp mode launches one tile per CTA"
    tc = facts.tcgen05
    if tc is None:
        return "the kernel or the target does not admit the tcgen05 mode"
    if not tc.regions:
        return None
    if lookahead == MMA_DAG_LOOKAHEAD_ON:
        return "the lookahead schedule keeps one tile per CTA"
    return tc.persistent_reason


def mma_dag_ring_prefetch_reason(facts: CuteMmaDagFacts, mode: str) -> str | None:
    """Why ``cute_mma_dag_ring_prefetch`` has no subject for this program
    (None: it has): a tensor-memory region program with a streamed K loop
    whose operand tiles take no pass (the plain K loop: two warps run it,
    the others are idle until its exit) and lie one tile apart a trip in
    their tensors (no runtime-range loop, no row-mapped tile).  Not a
    program with a row reduction along the split axis inside a loop: the
    knob would put new configs on the fixup grid's and the pair split's
    round inside a loop (``fixup_admitted``)."""
    if mode != MMA_DAG_TCGEN05:
        return "the warp mode's ring is filled by every warp"
    tc = facts.tcgen05
    if tc is None or not tc.regions:
        return "the single-loop renderer has no idle warps in its loop"
    if facts.looped_split_reduces:
        return "a row reduction along the split axis runs inside a loop"
    if not any(
        loop.passes == 0 and loop.chains == 0 and loop.contiguous
        for loop in tc.streamed
    ):
        return "no streamed K loop over plain loaded tiles"
    return None


def mma_dag_fixup_settle_reason(facts: CuteMmaDagFacts, mode: str) -> str | None:
    """Why ``cute_mma_dag_fixup_settle`` has no subject for this program
    (None: it has): a tensor-memory region program that the fixup grid can
    lower (``fixup_admitted``) and that reduces a fragment's rows along the
    split axis, so that the grid's CTAs exchange in rounds."""
    if mode != MMA_DAG_TCGEN05:
        return "the warp mode has no fixup grid"
    tc = facts.tcgen05
    if tc is None or not tc.regions or not fixup_admitted(facts):
        return "the program has no fixup grid"
    if not tc.split_rounds:
        return "no row reduction along the split axis: the grid has no round"
    return None


def mma_dag_side_reason(facts: CuteMmaDagFacts, mode: str) -> str | None:
    """Why ``cute_mma_dag_side`` has no subject for this program (None: it
    has): a tensor-memory region program that loads a side vector along a
    fragment's columns (``Tcgen05Facts.side_vectors``)."""
    if mode != MMA_DAG_TCGEN05:
        return "the warp mode stages no side vector"
    tc = facts.tcgen05
    if tc is None or not tc.regions:
        return "the single-loop renderer stages no side vector"
    if not tc.side_vectors:
        return "no side vector along a fragment's columns"
    return None


def mma_dag_seed_warps(bm: int, bn: int) -> int:
    """The seed heuristic's warp count: the most warps (at most eight) that
    tile ``bm x bn`` within the register budget.

    The recurrence is a latency-bound serial chain with one CTA per SM, so
    more warps mean more memory parallelism and shorter per-warp instruction
    streams (64x64 at s2: 8 warps 117 us, 4 warps 132 us, 2 warps 200 us).
    """
    for warps in reversed(MMA_DAG_WARP_CHOICES):
        if (
            warp_mma_warp_layout(bm, bn, warps) is not None
            and mma_dag_frag_regs(bm, bn, warps) <= MMA_DAG_MAX_FRAG_REGS
        ):
            return warps
    return 1


def mma_dag_ctas_per_sm(
    smem: int, smem_capacity: int, tmem_cols: int = 0, limit: int = 32
) -> int:
    """The CTAs one SM holds at ``smem`` bytes of shared memory each (0 or
    an unknown capacity: ``limit``) and, for the tcgen05 mode, ``tmem_cols``
    tensor-memory columns each -- the occupancy prediction the seeds rank
    by (the register count is ptxas's and follows this occupancy: it sizes
    registers to what the static shared memory allows)."""
    ctas = limit
    if smem_capacity:
        ctas = min(
            ctas,
            (smem_capacity + MMA_DAG_SMEM_CTA_RESERVED)
            // (smem + MMA_DAG_SMEM_CTA_RESERVED),
        )
    if tmem_cols:
        ctas = min(ctas, MMA_DAG_TMEM_COLUMNS // tmem_cols)
    return ctas


def mma_dag_seed_configs(
    facts: CuteMmaDagFacts,
) -> list[tuple[dict[int, int], int, int]]:
    """Ranked ``(sizes, warps, stages)`` seeds.

    Tunable axes walk the ladder {16, 32, 64, 128} (divisors of the extent);
    warps are the most that tile every fragment within the register budget
    and, when fewer warps let every fragment operand of the loop take a
    register route (no exchange tile, no extra barrier per iteration), the
    most such warps as well, ranked first unless a loop operand needs a
    per-element pass (fwd_h_delta at s2: four warps 296 us, eight 335 us;
    gated, with the key rescaled in place, eight 522 against four 598;
    dstate, whose attention tile is exchanged at any warp count, keeps
    eight: 612 us against 679 at four); stages prefer eight.  Ranking: CTAs
    >= 128 first, then the largest (and squarest) root tile, the
    exchange-free warps, two CTAs per SM of shared memory (when the grid
    exceeds the SM count), the largest loop tile, stages, warps.
    """
    tunable = [axis for axis in facts.axes if axis.tunable]
    fixed = _fixed_sizes(facts)
    ladders = [mma_dag_seed_ladder(axis) for axis in tunable]
    # The blocks the configured rdims are multiples of walk the sizes that
    # put those rdims on the tile ladder.
    configured = [block_id for block_id, _low, _high in facts.configured_ranges]
    ladders += [mma_dag_configured_ladder(facts, block_id) for block_id in configured]
    cta_rich = _cta_rich(facts)
    ranked: list[tuple[tuple[int, ...], tuple[dict[int, int], int, int]]] = []
    for full_choice in itertools.product(*ladders):
        choice = full_choice[: len(tunable)]
        sizes: dict[int, int] = dict(fixed)
        for axis, tile in zip(tunable, choice, strict=True):
            sizes[axis.block_id] = tile
        sizes.update(zip(configured, full_choice[len(tunable) :], strict=True))
        resolved = [facts.block_size(i, sizes) for i in range(len(facts.axes))]
        if any(size is None for size in resolved):
            continue
        resolved_sizes = mma_dag_padded_sizes(facts, cast("list[int]", resolved))
        legal = [
            w
            for w in MMA_DAG_WARP_CHOICES
            if mma_dag_config_reason(facts, sizes, w, 1) is None
        ]
        if not legal:
            continue
        # (warps, preferred): the budget warps, and the most exchange-free
        # warps when fewer suffice.  Per-element operand passes split across
        # the threads, so they favour the budget warps (gated fwd_h_delta:
        # eight warps 522 us against four 598); without one the
        # exchange-free count leads.  A kernel whose fragments are sized by
        # rdims and loop tiles alone, with a grid of leading tiles far
        # beyond the SM count (the per-chunk delta kernels: 8192 CTAs),
        # draws its parallelism from co-resident CTAs: four warps lead there
        # (at s2: dqkw 639 us against 656 at eight, wy_dL 450 against 477,
        # wy 794 against 1034, dk level) and tiles over budget at four warps
        # rank behind.
        candidates = [(max(legal), 1)]
        if cta_rich:
            if MMA_DAG_DEFAULT_WARPS in legal:
                candidates = [(MMA_DAG_DEFAULT_WARPS, 1)]
                if max(legal) != MMA_DAG_DEFAULT_WARPS:
                    candidates.append((max(legal), 0))
            else:
                candidates = [(max(legal), 0)]
        elif any(edge.region == "loop" for edge in facts.edges):
            exchange_free = [
                w
                for w in legal
                if mma_dag_layout_solution(facts, resolved_sizes, w)[2] == 0
            ]
            if exchange_free and max(exchange_free) != max(legal):
                if facts.loop_passes == 0:
                    candidates = [(max(exchange_free), 1), (max(legal), 0)]
                else:
                    candidates.append((max(exchange_free), 0))
        ctas = facts.grid_blocks
        root_area = 1
        root_perimeter = 0
        loop_area = 1
        # Loops of one iteration cannot overlap their loads with the
        # previous tile's MMAs: among CTA-rich kernels every loop keeps at
        # least two trips (wy_dL at s2: kk tiles of 64 run 420 us, 128
        # run 450).
        pipelined = 1
        for axis, tile in zip(tunable, choice, strict=True):
            if axis.kind == AXIS_ROOT:
                ctas *= -(-axis.extent // tile)
                root_area *= tile
                root_perimeter += tile
            else:
                loop_area *= tile
                if cta_rich and axis.extent // tile < 2:
                    pipelined = 0
        for index, axis in enumerate(facts.axes):
            # A configured rdim ranks as the tile it is: the rows of the
            # fragments like a root tile, any other like a loop tile.
            if axis.configured is None:
                continue
            if any(rows == index for rows, _cols in facts.frags):
                root_area *= resolved_sizes[index]
                root_perimeter += resolved_sizes[index]
            elif any(cols == index for _rows, cols in facts.frags):
                loop_area *= resolved_sizes[index]
        # Without a device loop nothing rides a cp.async ring: the stage
        # depth is inert (the normalizer pins it), one seed per tile.
        stage_choices = (
            MMA_DAG_SEED_STAGES if facts.loops else (MMA_DAG_DEFAULT_STAGES,)
        )
        seeded: list[tuple[int, int, int, int]] = []
        for warps, preferred in candidates:
            depths = [
                stages
                for stages in stage_choices
                if mma_dag_config_reason(facts, sizes, warps, stages) is None
            ]
            fallback = 0
            if not depths and facts.loops:
                # A tile whose ring fits no seed depth seeds at the deepest
                # depth that fits (one stage) rather than not at all: the
                # per-channel state chains at D = 128 stage five tiles per
                # slot (state_du_kda at (4, 16, 2048, 128, 128): two stages
                # of [32] need 235 KB), so no [32] / [64] tile had a warp
                # seed and the one-stage [32] / [64] configs (127 / 150 us)
                # were the search's to find behind the seeded two-stage
                # [16] (218 us).  A one-stage ring overlaps nothing, so the
                # warp count is a measured question there: the default
                # warps join the budget warps ([32] at four warps 127 us
                # against 205 at eight).  These seeds rank behind every
                # seed of a depth the ladder knows: they join the list, they
                # displace no seed and promote no default.
                fallback = 1
                depths = [
                    stages
                    for stages in sorted(MMA_DAG_STAGE_CHOICES, reverse=True)
                    if stages < min(stage_choices)
                    and mma_dag_config_reason(facts, sizes, warps, stages) is None
                ][:1]
                if (
                    depths
                    and MMA_DAG_DEFAULT_WARPS in legal
                    and all(w != MMA_DAG_DEFAULT_WARPS for w, _ in candidates)
                    and mma_dag_config_reason(
                        facts, sizes, MMA_DAG_DEFAULT_WARPS, depths[0]
                    )
                    is None
                ):
                    seeded.append((MMA_DAG_DEFAULT_WARPS, 0, depths[0], fallback))
            seeded.extend((warps, preferred, stages, fallback) for stages in depths)
        for warps, preferred, stages, fallback in seeded:
            # Shared memory for two CTAs per SM counts once the grid has
            # more CTAs than SMs (bdv 16 at s2: 256 CTAs, two stages 342
            # us against 444 at three); otherwise the deeper ring wins.
            two_per_sm = int(
                _seed_two_per_sm(facts, ctas, resolved_sizes, warps, stages)
            )
            # Among equal root areas the squarer tile stages fewer
            # operand rows.
            rank = (
                1 - fallback,
                int(ctas >= 128),
                root_area,
                -root_perimeter,
                preferred,
                two_per_sm,
                pipelined,
                loop_area,
                stages,
                warps,
            )
            ranked.append((rank, (sizes, warps, stages)))
    ranked.sort(key=operator.itemgetter(0), reverse=True)
    return [seed for _rank, seed in ranked]


def mma_dag_owner_knobs(
    facts: CuteMmaDagFacts,
    sizes: Mapping[int, object],
    warps: int | None,
    stages: int | None,
    *,
    exchange: str = MMA_DAG_EXCHANGE_AUTO,
    store: str = MMA_DAG_STORE_STAGED,
    loads: str = MMA_DAG_LOADS_TMA,
) -> tuple[int, int] | None:
    """The warps and stages a config of an owner-only program
    (``CuteMmaDagFacts.owner_only``) runs its tiles at where it names none
    (``None``): the most warps that tile the fragments within the register
    budget and the deepest ring that fits, as the seeds choose them, under
    the config's ``exchange`` / ``store`` / ``loads`` routes (the shared
    memory the warp mode's admission charges, ``mma_dag_warp_smem``); a
    named one is kept.  None when no choice runs the tiles."""
    for w in sorted(MMA_DAG_WARP_CHOICES, reverse=True) if warps is None else (warps,):
        for s in (
            sorted(MMA_DAG_STAGE_CHOICES, reverse=True) if stages is None else (stages,)
        ):
            if (
                mma_dag_config_reason(
                    facts, sizes, w, s, exchange=exchange, store=store, loads=loads
                )
                is None
            ):
                return w, s
    return None


def mma_dag_configured_ladder(facts: CuteMmaDagFacts, block_id: int) -> list[int]:
    """The seed sizes of a block the configured rdims are multiples of
    (``AxisFacts.configured``): the sizes the config may give it that put
    every such rdim of a fragment on the tile ladder (a ``q_block`` of 4 to
    32 for rows of ``4 * q_block``), or the largest size it may take where
    none does (a decode bucket's ``q_block`` of one: four rows of a padded
    sixteen-row fragment).  A multiplier that is not a power of two puts the
    rdim's padded row on the ladder (``mma_dag_padded_row``): rows of ``3 *
    q_block`` take a ``q_block`` of 4 to 32 as well, 12 rows of a 16-row
    fragment to 96 of a 128-row one, the next power of two of the
    multiplier times the size."""
    low, high = next(
        (low, high) for block, low, high in facts.configured_ranges if block == block_id
    )
    multipliers = [
        1 << (axis.configured[1] - 1).bit_length()
        for index, axis in enumerate(facts.axes)
        if axis.configured is not None
        and axis.configured[0] == block_id
        and any(index in frag for frag in facts.frags)
    ]
    sizes = [
        size
        for size in (1 << shift for shift in range(12))
        if low <= size <= high
        and all(size * multiplier in MMA_DAG_TILE_LADDER for multiplier in multipliers)
    ]
    if not sizes:
        sizes = [
            max(size for size in (1 << shift for shift in range(12)) if size <= high)
        ]
    return sizes


def mma_dag_seed_ladder(axis: AxisFacts) -> list[int]:
    """The seed tiles of a tunable axis: the ladder's divisors of the
    extent and, for an axis that may run ragged, either the smallest ladder
    tile covering the extent (a 16-row atom over M = 8, 32 over 24: the padded
    rows cost MMA work the tensor core does not notice at these sizes; for a loop
    that no ladder tile divides, those up to the one covering it) or,
    when an extent exceeds the ladder with no ladder divisor (e.g. M = 1000),
    the full ladder so predicated warp seeds are still produced.  A runtime
    extent (``AxisFacts.dynamic``) takes the ladder's tiles up to the one
    covering its size hint: every tile is predicated there, and no divisor of
    the hint holds for the other sizes."""
    if axis.dynamic:
        return [
            tile
            for tile in MMA_DAG_TILE_LADDER
            if tile < 2 * axis.extent or tile == MMA_DAG_TILE_LADDER[0]
        ]
    ladder = [tile for tile in MMA_DAG_TILE_LADDER if axis.extent % tile == 0]
    if axis.ragged:
        padded = next(
            (tile for tile in MMA_DAG_TILE_LADDER if tile >= axis.extent), None
        )
        if padded is not None and padded not in ladder:
            ladder.append(padded)
        elif not ladder:
            # ``padded is None`` implies ``axis.extent > MMA_DAG_TILE_LADDER[-1]``
            # with no divisor in the ladder; seed the full predicated ladder.
            ladder = list(MMA_DAG_TILE_LADDER)
    elif axis.partial and not ladder:
        # (2051 keys a token: every tile leaves a partial last trip.)
        ladder = [tile for tile in MMA_DAG_TILE_LADDER if tile < 2 * axis.extent]
    return ladder


def _cta_rich(facts: CuteMmaDagFacts) -> bool:
    """A grid of leading tiles far beyond the SM count with no root tile
    (the per-chunk delta kernels): parallelism comes from co-resident CTAs."""
    return (
        facts.sm_count > 0
        and facts.grid_blocks >= 2 * facts.sm_count
        and not any(axis.kind == AXIS_ROOT for axis in facts.axes)
    )


def _seed_ctas(facts: CuteMmaDagFacts, sizes: Mapping[int, int]) -> int:
    ctas = facts.grid_blocks
    for axis in facts.axes:
        if axis.kind == AXIS_ROOT:
            ctas *= -(-axis.extent // sizes[axis.block_id])
    return ctas


def _seed_two_per_sm(
    facts: CuteMmaDagFacts,
    ctas: int,
    resolved: Sequence[int],
    warps: int,
    stages: int,
) -> bool:
    """Whether the config's shared memory leaves room for two CTAs per SM
    (moot for a grid within the SM count or an unknown capacity)."""
    return (facts.sm_count > 0 and ctas <= facts.sm_count) or mma_dag_ctas_per_sm(
        mma_dag_smem_estimate(facts, resolved, stages, warps), facts.smem_capacity
    ) >= 2


def mma_dag_seed_store(facts: CuteMmaDagFacts) -> str:
    """The ``cute_mma_dag_store`` of the warp mode's seeds
    (``MmaDagSeedPlanner.configs``): the fragment pairs where a loop
    snapshot is fp32 (8-byte pairs either way), the staging tile
    otherwise."""
    return (
        MMA_DAG_STORE_DIRECT
        if any(elem_bytes == 4 for _rows, _cols, elem_bytes in facts.staging)
        else MMA_DAG_STORE_STAGED
    )


def mma_dag_seed_variants(
    facts: CuteMmaDagFacts,
    ranked: Sequence[tuple[dict[int, int], int, int]],
) -> list[tuple[dict[int, int], int, int, str]]:
    """Measured neighbours of the top warp seed of a CTA-rich program,
    ``(sizes, warps, stages, exchange)``, to follow the ranked seeds
    ``ranked`` (the first seed stays).  The cold autotune of the gated delta
    rule at s1 left the ranked ladder for each of them; measured against the
    default at s1 / s2 (B200, us):

    - the ring one step deeper while two CTAs per SM still fit (the ladder
      walks 8 / 4 / 2: dqkw 193 -> 182 / 757 -> 713, wy_dL 117 -> 117 /
      446 -> 437), and the same with every fragment operand exchanged
      through shared memory (dqkw 182 / 704);
    - the fragment operands exchanged through shared memory where the
      automatic routes keep some in registers (dqkw 192 / 742), for 16-bit
      operands: the fp32 tiles of a tf32 chain cost wy 139 -> 155;
    - a loop axis a dot contracts over at its full extent -- one trip -- when
      that is a ladder tile and the shared memory keeps its CTAs per SM
      (wy_dL [64, 64, 128] 115 / 442; dqkw [128, 32, 64, 64, 64] 192 / 753;
      the nested K loop of dqkw at 128 halves the CTAs and runs 258), with
      its shared-memory exchange twin (wy_dL 110 / 414, dqkw 189 / 723);
    - a single-loop program with the ring at one stage (dk [64] 52 -> 49 /
      161 -> 156) and at the 32 tile with two warps and one stage, the most
      co-resident CTAs (dk 47 / 149); a multi-loop program loses the
      overlap (dqkw 205, wy_dL 126).
    """
    if not ranked or not _cta_rich(facts):
        return []
    sizes, warps, stages = ranked[0]
    seen = {
        (tuple(sorted(s.items())), w, st, MMA_DAG_EXCHANGE_AUTO) for s, w, st in ranked
    }
    variants: list[tuple[dict[int, int], int, int, str]] = []

    def resolve(candidate: Mapping[int, int]) -> list[int] | None:
        resolved = [facts.block_size(i, candidate) for i in range(len(facts.axes))]
        if any(size is None for size in resolved):
            return None
        return mma_dag_padded_sizes(facts, cast("list[int]", resolved))

    def ctas_per_sm(candidate: Mapping[int, int], w: int, st: int) -> int:
        resolved = resolve(candidate)
        if resolved is None or not facts.smem_capacity:
            return 0
        return facts.smem_capacity // max(
            1, mma_dag_smem_estimate(facts, resolved, st, w)
        )

    def exchanges(candidate: Mapping[int, int], w: int) -> bool:
        """Whether forcing the shared-memory exchange changes the routes
        (of 16-bit fragment operands)."""
        resolved = resolve(candidate)
        return bool(
            facts.edges
            and all(dot.elem_bytes == 2 for dot in facts.dots)
            and resolved is not None
            and any(
                route in REGISTER_ROUTES
                for route in mma_dag_layout_solution(facts, resolved, w)[1]
            )
        )

    # (A variant is checked under the routes its seed config carries: the
    # seeds' store, the default loads.)
    store = mma_dag_seed_store(facts)

    def add(candidate: Mapping[int, int], w: int, st: int, exchange: str) -> None:
        key = (tuple(sorted(candidate.items())), w, st, exchange)
        if (
            key in seen
            or mma_dag_config_reason(
                facts, candidate, w, st, exchange=exchange, store=store
            )
            is not None
        ):
            return
        seen.add(key)
        variants.append((dict(candidate), w, st, exchange))

    def add_with_twin(candidate: Mapping[int, int], w: int, st: int) -> None:
        add(candidate, w, st, MMA_DAG_EXCHANGE_AUTO)
        if exchanges(candidate, w):
            add(candidate, w, st, MMA_DAG_EXCHANGE_SMEM)

    resolved = resolve(sizes)
    if resolved is None:
        return []
    ctas = _seed_ctas(facts, sizes)
    deeper = next((s for s in MMA_DAG_STAGE_CHOICES if s > stages), None)
    if (
        deeper is not None
        and facts.loops
        and _seed_two_per_sm(facts, ctas, resolved, warps, deeper)
    ):
        add_with_twin(sizes, warps, deeper)
    if exchanges(sizes, warps):
        add(sizes, warps, stages, MMA_DAG_EXCHANGE_SMEM)
    occupancy = ctas_per_sm(sizes, warps, stages)
    for index in facts.k_axes:
        axis = facts.axes[index]
        if (
            axis.kind == AXIS_LOOP
            and axis.extent in MMA_DAG_TILE_LADDER
            and sizes.get(axis.block_id, axis.extent) < axis.extent
        ):
            full = {**sizes, axis.block_id: axis.extent}
            if ctas_per_sm(full, warps, stages) >= occupancy:
                add_with_twin(full, warps, stages)
    if len(facts.loops) == 1:
        if stages > 1:
            add(sizes, warps, 1, MMA_DAG_EXCHANGE_AUTO)
        small = {
            axis.block_id: 32
            if axis.kind == AXIS_LOOP and axis.extent % 32 == 0
            else size
            for axis in facts.axes
            for size in [sizes.get(axis.block_id)]
            if size is not None
        }
        if 2 in MMA_DAG_WARP_CHOICES:
            add({**sizes, **small}, 2, 1, MMA_DAG_EXCHANGE_AUTO)
    return variants


# ---------------------------------------------------------------------------
# Matcher
# ---------------------------------------------------------------------------


# Placeholders of a varying loop bound (``Loop.tile_end``), indexed by axis:
# a tile's id, a root tile's begin and a root axis' block size.
BOUND_ID = "md_id"
BOUND_BEGIN = "md_begin"
BOUND_BLOCK = "md_bs"


def bound_symbol(kind: str, axis: int) -> sympy.Symbol:
    return sympy.Symbol(f"{kind}{axis}", integer=True, nonnegative=True)


def _bound_placeholder(symbol: sympy.Symbol) -> tuple[str, int]:
    for kind in (BOUND_BEGIN, BOUND_BLOCK, BOUND_ID):
        if symbol.name.startswith(kind):
            return kind, int(symbol.name[len(kind) :])
    raise AssertionError(f"not a bound placeholder: {symbol}")


def loop_bound_terms(
    end: sympy.Expr, sizes: Sequence[int]
) -> tuple[int, dict[tuple[str, int], int]]:
    """``end`` at the config's block ``sizes`` (by axis index) as an affine
    form: the constant and the integer coefficient of each remaining
    coordinate placeholder ``(kind, axis)``."""
    blocks = {
        symbol: sympy.Integer(
            sizes[_bound_placeholder(cast("sympy.Symbol", symbol))[1]]
        )
        for symbol in end.free_symbols
        if cast("sympy.Symbol", symbol).name.startswith(BOUND_BLOCK)
    }
    expr = sympy.expand(end.xreplace(blocks))
    symbols = sorted(expr.free_symbols, key=str)
    if not symbols:
        return int(expr), {}
    poly = sympy.Poly(expr, *symbols)
    terms: dict[tuple[str, int], int] = {}
    for symbol in symbols:
        terms[_bound_placeholder(cast("sympy.Symbol", symbol))] = int(
            poly.coeff_monomial(symbol)
        )
    return int(poly.coeff_monomial(1)), terms


def _bound_coordinate_steps(
    terms: Mapping[tuple[str, int], int],
    axes: Sequence[AxisFacts] | Sequence[Axis],
    sizes: Sequence[int],
) -> list[tuple[int, int]]:
    """Per coordinate term of a varying bound: the bound's step between
    neighbouring coordinate values and the number of values."""
    steps: list[tuple[int, int]] = []
    for (kind, axis), coefficient in terms.items():
        facts = axes[axis]
        if kind == BOUND_ID:
            count = (
                facts.extent if facts.kind == AXIS_LEAD else facts.extent // sizes[axis]
            )
            steps.append((coefficient, count))
        else:
            steps.append((coefficient * sizes[axis], facts.extent // sizes[axis]))
    return steps


def varying_bound_axes(facts: CuteMmaDagFacts) -> frozenset[int]:
    """The root axes whose tile coordinates a tile loop's varying bound
    reads (``(tile_m.id + 1) * block_m``).  The bound analysis
    (``loop_axis_extent``, ``loop_trip_range``) takes their blocks to divide
    their extents: a partial last tile's bound runs past the loop extent the
    loads are checked against (``mma_dag_config_reason`` declines it)."""
    axes: set[int] = set()
    for loop in facts.loops:
        if loop.end is None:
            continue
        for symbol in sympy.sympify(loop.end).free_symbols:
            kind, axis = _bound_placeholder(cast("sympy.Symbol", symbol))
            if kind != BOUND_BLOCK:
                axes.add(axis)
    return frozenset(axes)


def loop_bound_range(
    end: sympy.Expr, axes: Sequence[AxisFacts] | Sequence[Axis], sizes: Sequence[int]
) -> tuple[int, int]:
    """The smallest and largest value of a varying loop bound over the
    CTAs at block ``sizes`` (the bound is nondecreasing in every
    coordinate)."""
    constant, terms = loop_bound_terms(end, sizes)
    hi = constant
    for step, count in _bound_coordinate_steps(terms, axes, sizes):
        hi += step * (count - 1)
    return constant, hi


def loop_trip_range(
    loop_end: sympy.Expr,
    axes: Sequence[AxisFacts] | Sequence[Axis],
    sizes: Sequence[int],
    axis: int,
) -> tuple[int, int, bool]:
    """``(fewest trips, most trips, aligned)`` of a varying-bound tile loop
    over tile axis ``axis``: ``aligned`` says every CTA's bound is a
    multiple of the block size (no partial last trip anywhere)."""
    size = sizes[axis]
    lo, hi = loop_bound_range(loop_end, axes, sizes)
    aligned = loop_end_multiple(loop_end, axes, sizes, size)
    return -(-lo // size), -(-hi // size), aligned


def loop_end_multiple(
    loop_end: sympy.Expr,
    axes: Sequence[AxisFacts] | Sequence[Axis],
    sizes: Sequence[int],
    unit: int,
) -> bool:
    """Whether every CTA's bound of a varying-bound tile loop is a multiple of
    ``unit``."""
    constant, terms = loop_bound_terms(loop_end, sizes)
    return constant % unit == 0 and all(
        step % unit == 0 or count <= 1
        for step, count in _bound_coordinate_steps(terms, axes, sizes)
    )


def _static_int(value: object) -> int | None:
    from ...language.matmul_ops import _static_dim_value

    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, torch.SymInt):
        return _static_dim_value(CompileEnvironment.current(), value)
    if isinstance(value, sympy.Integer):
        return int(value)
    return None


# ``torch.matmul`` of two 16-bit tiles: ``aten.mm`` for rank-2 operands and
# ``aten.bmm`` once a rank-3 operand is involved (matmul_ops.py batches the
# other through ``unsqueeze`` / ``expand``; the batch dim is a leading tile
# of block size one, so the dot is the same ``[M, K] @ [K, N]``).
_ROUNDED_MATMUL_TARGETS: tuple[object, ...] = (
    torch.ops.aten.mm.default,
    torch.ops.aten.bmm.default,
)


def mm_dot_dtype(node: object) -> torch.dtype | None:
    """The dtype of a ``torch.matmul`` of two same-dtype tiles (``aten.mm``,
    ``aten.bmm`` with a size-one lead batch, or the ``aten.addmm`` an
    ``acc += a @ b`` of fp32 tiles is traced as) the owner runs as a dot: a
    16-bit product (rounded once to the operands' dtype, see
    ``rounded_dot_dtype``) or, under the default ``tf32`` dot precision, an
    fp32 ``mm`` / ``addmm`` product on tf32 MMAs -- the same contract Triton
    applies to the same source (``tl.dot(..., input_precision='tf32')``);
    ``"ieee"`` keeps fp32 matmuls on the exact lowering.  An fp32 ``bmm`` is
    not admitted (only the 16-bit batched form is proved).  None for anything
    else."""
    if any(_is_call(node, target) for target in _ROUNDED_MATMUL_TARGETS):
        operands = 2
    elif _is_call(node, torch.ops.aten.addmm.default):
        # The accumulator is an fp32 fragment: a 16-bit addmm would round
        # the running sum.
        operands = 3
    else:
        return None
    assert isinstance(node, torch.fx.Node)
    if len(node.args) != operands or node.kwargs:
        return None
    val = node.meta.get("val")
    if not isinstance(val, torch.Tensor) or val.dtype not in _operand_dtypes():
        return None
    if operands == 3 and val.dtype != torch.float32:
        return None
    if _is_call(node, torch.ops.aten.bmm.default) and val.dtype not in _OPERAND_DTYPES:
        return None
    for arg in node.args:
        arg_val = arg.meta.get("val") if isinstance(arg, torch.fx.Node) else None
        if not isinstance(arg_val, torch.Tensor) or arg_val.dtype != val.dtype:
            return None
    return val.dtype


def accumulating_addmm_dtype(node: object) -> torch.dtype | None:
    """The 16-bit operand dtype of ``torch.addmm(acc, a, b)`` over an fp32
    accumulator and two same-dtype 16-bit tiles -- the ``acc =
    torch.addmm(acc, a, b)`` idiom of a tiled GEMM, the form ``hl.dot(a, b,
    acc=acc)`` takes: the fp32 products accumulate into the fp32 fragment
    with no rounding (Triton lowers the same source to ``tl.dot(a, b,
    acc)``; the SIMT lowering widens both operands and accumulates fp32
    FMAs).  None for anything else (an addmm of fp32 tiles is
    ``mm_dot_dtype``'s tf32 dot)."""
    if not _is_call(node, torch.ops.aten.addmm.default):
        return None
    assert isinstance(node, torch.fx.Node)
    if len(node.args) != 3 or node.kwargs:
        return None
    val = node.meta.get("val")
    if not isinstance(val, torch.Tensor) or val.dtype != torch.float32:
        return None
    acc = node.args[0]
    acc_val = acc.meta.get("val") if isinstance(acc, torch.fx.Node) else None
    if not isinstance(acc_val, torch.Tensor) or acc_val.dtype != torch.float32:
        return None
    dtypes = {
        cast("torch.Tensor", arg.meta["val"]).dtype
        if isinstance(arg, torch.fx.Node)
        and isinstance(arg.meta.get("val"), torch.Tensor)
        else None
        for arg in node.args[1:]
    }
    if len(dtypes) != 1:
        return None
    (dtype,) = dtypes
    return dtype if dtype in _OPERAND_DTYPES else None


def _dot_operands(node: Node) -> tuple[object, object]:
    """The ``(a, b)`` operand arguments of a dot (``addmm`` leads with its
    accumulator)."""
    if _is_call(node, torch.ops.aten.addmm.default):
        return node.args[1], node.args[2]
    return node.args[0], node.args[1]


def rounded_dot_dtype(node: object) -> torch.dtype | None:
    """The 16-bit dtype of a ``torch.matmul`` of two 16-bit tiles
    (``aten.mm``): a dot whose fp32 product is rounded once to the operands'
    dtype -- its fragment holds the fp32 product and every reader evaluates
    the rounded value.  None for anything else (an fp32 ``aten.mm`` is a
    plain tf32 dot: its readers take the fp32 registers as they are)."""
    dtype = mm_dot_dtype(node)
    return dtype if dtype in _OPERAND_DTYPES else None


def _is_dot(node: object) -> bool:
    """An ``hl.dot``, a rounded 16-bit ``aten.mm`` / ``aten.bmm``, an fp32
    ``aten.mm`` / ``aten.addmm`` the owner runs (``mm_dot_dtype``) or a
    16-bit ``aten.addmm`` into an fp32 accumulator
    (``accumulating_addmm_dtype``)."""
    from ...language.matmul_ops import dot

    return (
        _is_call(node, dot)
        or mm_dot_dtype(node) is not None
        or accumulating_addmm_dtype(node) is not None
    )


def _dot_acc(node: Node) -> object:
    """The accumulator argument of a dot (``aten.mm`` has none; ``addmm``
    leads with it).  A fresh fp32 ``hl.zeros`` read only by this dot
    (``hl.dot(a, b, acc=hl.zeros(...))``) is no accumulator: the dot opens
    its own slot."""
    if _is_call(node, torch.ops.aten.addmm.default):
        acc = node.args[0]
    elif mm_dot_dtype(node) is not None:
        return None
    else:
        acc = node.args[2]
    if (
        isinstance(acc, torch.fx.Node)
        and _is_zero_full(acc)
        and all(user is node for user in acc.users)
    ):
        return None
    return acc


def _is_zero_full(node: Node) -> bool:
    """An fp32 ``hl.zeros`` / ``hl.full(..., 0.0)`` with no device argument."""
    from ...language import creation_ops

    if not _is_call(node, creation_ops.full):
        return False
    if len(node.args) not in (3, 4) or (
        len(node.args) == 4 and node.args[3] is not None
    ):
        return False
    fill = node.args[1]
    if type(fill) not in (int, float) or fill != 0:
        return False
    return node.args[2] in (torch.float32, torch.int32)


def _is_zero_fill(node: Node) -> bool:
    """``hl.zeros`` of any dtype: a ``full`` whose fill is a literal zero."""
    from ...language import creation_ops

    if not _is_call(node, creation_ops.full) and not _is_call(
        node, torch.ops.aten.full.default
    ):
        return False
    fill = node.args[1]
    return isinstance(fill, (int, float)) and not isinstance(fill, bool) and fill == 0


def _tile_index_position(node: Node) -> int | None:
    """``tile.index`` (the 1-D ``tile_index`` value itself, position 0) or
    broadcast by ``None`` subscripts (``tile.index[None, :]`` is a ``load`` of
    the ``tile_index`` value): the position of its one tile dim, None for
    any other node."""
    from ...language import memory_ops
    from ...language import tile_ops

    if _is_call(node, tile_ops.tile_index):
        return 0
    if not _is_call(node, memory_ops.load) or len(node.args) < 4:
        return None
    source, indices = node.args[0], node.args[1]
    if (
        not _is_call(source, tile_ops.tile_index)
        or node.args[2] is not None
        or node.args[3] is not None
        or not isinstance(indices, (list, tuple))
    ):
        return None
    positions = [i for i, index in enumerate(indices) if index is not None]
    if len(positions) != 1 or indices[positions[0]] != slice(None):
        return None
    return positions[0]


_FRAGMENT_REDUCTIONS: dict[object, Literal["sum", "max", "min"]] = {
    torch.ops.aten.sum.dim_IntList: "sum",
    torch.ops.aten.amax.default: "max",
    torch.ops.aten.amin.default: "min",
}


def _is_fragment_reduction(node: Node) -> bool:
    return node.op == "call_function" and node.target in _FRAGMENT_REDUCTIONS


def _tile_signature(access: Access) -> tuple[object, ...] | None:
    """What makes two loads of a region the same tile: the tensor, its
    dtype and strides, and whole-tile subscripts of the same axes (loads
    with scalar subscripts are not deduplicated)."""
    if (
        access.index_map is not None
        or access.row_map is not None
        or access.grouped
        or access.gather is not None
        or any(subscript.kind != "axis" for subscript in access.subscripts)
    ):
        return None
    return (
        access.name,
        access.dtype,
        access.strides,
        tuple(
            (
                cast("Axis", subscript.axis).block_id,
                subscript.offset,
                (subscript.window.offset.node, subscript.window.limit.node)
                if subscript.window is not None
                else None,
            )
            for subscript in access.subscripts
        ),
    )


def _storage(access: Access) -> StorageWeakRef:
    """The storage an access reads or writes: views of one tensor (a host
    slice passed as another argument) share it, their names do not."""
    return StorageWeakRef(access.fake.untyped_storage())


def _resolve(node: Node, aliases: Mapping[Node, Node]) -> Node:
    """``node`` through ``_new_var`` copies, ``_mask_to`` (structurally an
    identity: the emitter applies it to the rows of a ragged root tile) and
    the placeholder ``aliases``."""
    from ...language import _tracing_ops

    while True:
        if _is_call(node, _tracing_ops._new_var) or _is_call(
            node, _tracing_ops._mask_to
        ):
            node = cast("Node", node.args[0])
        elif node in aliases:
            node = aliases[node]
        else:
            return node


def _is_whole_slice(node: Node) -> bool:
    """Whether an ``aten.slice`` keeps every element (``v[:]``)."""
    whole = {"start": 0, "end": sys.maxsize, "step": 1}
    bounds = dict(zip(("dim", *whole), node.args[1:], strict=False))
    bounds.update(node.kwargs)
    return all(
        bounds.get(name) is None
        or (isinstance(bounds[name], int) and bounds[name] == value)
        for name, value in whole.items()
    )


def added_dims(node: Node) -> list[object] | None:
    """The index of a view that adds dims, None for any other node: of ``subscript``
    as written, and of the two other ways to write ``v[:, None]`` spelled the same
    way.  They are ``unsqueeze``, which the subscript of a computed value traces to,
    and ``v.reshape([tile_m, 1])``, with which Inductor broadcasts a column."""
    from ...language import view_ops

    if _is_call(node, view_ops.subscript):
        index = node.args[1] if len(node.args) > 1 else None
        return list(index) if isinstance(index, (list, tuple)) else [index]
    value = node.meta.get("val")
    if not isinstance(value, torch.Tensor):
        return None
    if _is_call(node, torch.ops.aten.unsqueeze.default):
        dims: list[object] = [slice(None)] * value.ndim
        dims[int(cast("int", node.args[1])) % value.ndim] = None
        return dims
    if not _is_call(node, torch.ops.aten.view.default):
        return None
    source = cast("Node", node.args[0]).meta["val"]
    ones = [isinstance(size, int) and size == 1 for size in value.shape]
    kept = [size for size, one in zip(value.shape, ones, strict=True) if not one]
    known_equal = CompileEnvironment.current().known_equal
    if (
        not any(ones)
        or len(kept) != source.ndim
        or not all(map(known_equal, kept, source.shape))
    ):
        return None
    return [None if one else slice(None) for one in ones]


def _is_swap_permute(node: object) -> bool:
    """A permute / transpose that swaps the two trailing dims."""
    if not isinstance(node, torch.fx.Node) or node.op != "call_function":
        return False
    if node.target is torch.ops.aten.permute.default:
        perm = list(node.args[1])  # type: ignore[arg-type]
        return perm == [*range(len(perm) - 2), len(perm) - 1, len(perm) - 2]
    if node.target is torch.ops.aten.transpose.int:
        ndim = cast("torch.Tensor", node.meta["val"]).ndim
        dims = {
            int(cast("int", node.args[1])) % ndim,
            int(cast("int", node.args[2])) % ndim,
        }
        return dims == {ndim - 2, ndim - 1}
    return False


def _is_pointwise(node: Node) -> bool:
    from ..inductor_lowering import PointwiseLowering

    if isinstance(node.meta.get("lowering"), PointwiseLowering):
        return True
    if _bit_view(node):
        return True
    return node.op == "call_function" and node.target in (
        torch.ops.aten.where.self,
        torch.ops.aten.scalar_tensor.default,
        _gelu_tanh_approx,
        _gelu_erf,
    )


def _bit_view(node: Node) -> bool:
    """Whether ``node`` reads fp32 values as int32 words or back
    (``x.view(torch.int32)``: the exponent of a power-of-two scale)."""
    if node.op != "call_function" or node.target is not torch.ops.aten.view.dtype:
        return False
    source = node.args[0]
    assert isinstance(source, torch.fx.Node)
    return {source.meta["val"].dtype, node.meta["val"].dtype} == {
        torch.float32,
        torch.int32,
    }


def _uniform_input(node: Node) -> bool:
    """Whether a chain input is uniform over the tile (0-d / size-1 dims)."""
    val = node.meta.get("val")
    return not isinstance(val, torch.Tensor) or all(
        isinstance(size, int) and size == 1 for size in val.shape
    )


_SCALAR_INDEX_PREDICATES = frozenset(
    (
        torch.ops.aten.eq.Tensor,
        torch.ops.aten.eq.Scalar,
        torch.ops.aten.ne.Tensor,
        torch.ops.aten.ne.Scalar,
        torch.ops.aten.lt.Tensor,
        torch.ops.aten.lt.Scalar,
        torch.ops.aten.le.Tensor,
        torch.ops.aten.le.Scalar,
        torch.ops.aten.gt.Tensor,
        torch.ops.aten.gt.Scalar,
        torch.ops.aten.ge.Tensor,
        torch.ops.aten.ge.Scalar,
    )
)


_SCALAR_INDEX_OPS = _SCALAR_INDEX_PREDICATES | frozenset(
    (
        torch.ops.aten.add.Tensor,
        torch.ops.aten.sub.Tensor,
        torch.ops.aten.mul.Tensor,
        torch.ops.aten.div.Tensor_mode,
        torch.ops.aten.remainder.Scalar,
        torch.ops.aten.clamp.default,
        torch.ops.aten.clamp_min.default,
        torch.ops.aten.clamp_max.default,
        torch.ops.aten.minimum.default,
        torch.ops.aten.maximum.default,
        torch.ops.prims.convert_element_type.default,
    )
)


# Boolean combinations a one-dim recipe (``_Matcher.uniform_vector``) may
# hold beside the scalar index operations.
_VECTOR_RECIPE_OPS = frozenset(
    (
        torch.ops.aten.bitwise_and.Tensor,
        torch.ops.aten.bitwise_or.Tensor,
        torch.ops.aten.logical_and.default,
        torch.ops.aten.logical_or.default,
    )
)
# The longest one-dim recipe a CTA sums at entry (every thread walks it).
_SCALAR_REDUCTION_MAX = 4096


def _is_scalar_index_pointwise(node: Node) -> bool:
    """Uniform integer arithmetic and comparison intermediates in addresses.

    Comparison operands retain the lowering's integer-width semantics. Divisors
    are positive literals representable in the result dtype, excluding zero and
    MIN/-1 overflow even after converting a Python scalar to the tensor width.
    """
    if not _is_pointwise(node) or node.target not in _SCALAR_INDEX_OPS:
        return False
    if node.meta["val"].dtype == torch.bool:
        # Boolean intermediates are typed predicates, not integer arithmetic.
        # Their operands are checked recursively by index_value, so floating
        # point dependencies and nonuniform tensors remain unsupported.
        return node.target in _SCALAR_INDEX_PREDICATES and all(
            isinstance(arg, torch.fx.Node) or type(arg) is int for arg in node.args
        )
    if node.target in (
        torch.ops.aten.div.Tensor_mode,
        torch.ops.aten.remainder.Scalar,
    ):
        if (
            len(node.args) != 2
            or type(node.args[1]) is not int
            or not 0 < node.args[1] <= torch.iinfo(node.meta["val"].dtype).max
        ):
            return False
        if (
            node.target is torch.ops.aten.div.Tensor_mode
            and node.kwargs.get("rounding_mode") != "floor"
        ):
            return False
    return True


def _plain_integer_scalar_load(node: Node) -> bool:
    """An Int32/Int64 scalar load with no mask or explicit eviction policy."""
    from ...language import memory_ops

    val = node.meta.get("val")
    return (
        _is_call(node, memory_ops.load)
        and isinstance(val, torch.Tensor)
        and val.ndim == 0
        and val.dtype in (torch.int32, torch.int64)
        and len(node.args) >= 4
        and node.args[2] is None
        and node.args[3] is None
    )


_LOSSLESS_WIDTH = {
    torch.float16: 1,
    torch.bfloat16: 1,
    torch.float32: 2,
    torch.float64: 3,
}


def _exact_round_trip(chain: tuple[object, ...], dtype: torch.dtype) -> bool:
    """Whether a pointwise chain over a load of ``dtype`` (a chain key, listed
    from the value down to the source) only widens the elements losslessly
    (16-bit -> fp32 / fp64, fp32 -> fp64) and narrows them back to ``dtype``:
    the identity on the bits.  Anything else (another op, a narrowing on
    the way, a different 16-bit type) is a real pass."""
    if dtype not in _LOSSLESS_WIDTH or not chain:
        return False
    targets: list[torch.dtype] = []
    for entry in chain:
        if not isinstance(entry, tuple) or len(entry) < 4:
            return False
        target, args, kwargs, inputs = entry[0], entry[1], entry[2], entry[3]
        if (
            target is not torch.ops.prims.convert_element_type.default
            or kwargs
            or inputs
            or not isinstance(args, tuple)
            or len(args) != 2
            or args[0] != "source"
            or not isinstance(args[1], torch.dtype)
            or args[1] not in _LOSSLESS_WIDTH
        ):
            return False
        targets.append(args[1])
    if targets[0] != dtype:
        return False
    current = dtype
    for target in reversed(targets[1:]):
        if target != current and _LOSSLESS_WIDTH[target] <= _LOSSLESS_WIDTH[current]:
            return False
        current = target
    return True


def _chain_key(chain: Sequence[tuple[object, ...]]) -> tuple[object, ...]:
    """The sharing key of a pointwise chain (listed from the operand value
    down to the source).

    A transposed read of the same values shares the tile -- the transpose
    is a property of the read, not of the tile -- so permute markers are
    dropped.  An op with a vector / tile input depends on which way the
    source is turned under it, so such an entry carries the parity of the
    permutes between it and the source (``(attn - col).T`` vs ``attn.T -
    col`` differ; ``where(mask, dA, 0)`` read straight and transposed do not).
    """
    permutes_below = sum(1 for entry in chain if len(entry) == 1)
    key: list[object] = []
    for entry in chain:
        if len(entry) == 1:
            permutes_below -= 1
            continue
        inputs = cast("tuple[Node, ...]", entry[3])
        orientation = None if all(map(_uniform_input, inputs)) else permutes_below % 2
        key.append((*entry, orientation))
    return tuple(key)


def _chain_arg(arg: object, source: Node) -> object:
    """An argument of a pointwise op for the sharing key: the traced source,
    another node, or the literal itself (lists element-wise)."""
    if isinstance(arg, torch.fx.Node):
        return "source" if arg is source else "node"
    if isinstance(arg, (list, tuple)):
        return tuple(_chain_arg(item, source) for item in arg)
    return arg


def _node_inputs(node: Node) -> list[Node]:
    from torch.fx.node import map_arg

    inputs: list[Node] = []

    def visit(value: Node) -> Node:
        inputs.append(value)
        return value

    map_arg((node.args, {**node.kwargs, "_extra_deps": None}), visit)
    return inputs


def _is_add_combine(graph: GraphInfo) -> bool:
    """Whether a scan's combine graph is the plain ``add`` of its two
    inputs (``hl.cumsum``): two placeholders, one ``aten.add.Tensor`` over
    them without a scale, returned."""
    nodes = list(graph.graph.nodes)
    placeholders = [node for node in nodes if node.op == "placeholder"]
    calls = [node for node in nodes if node.op == "call_function"]
    outputs = [node for node in nodes if node.op == "output"]
    if len(placeholders) != 2 or len(calls) != 1 or len(outputs) != 1:
        return False
    (add,) = calls
    if not _is_call(add, torch.ops.aten.add.Tensor) or add.kwargs:
        return False
    if len(add.args) != 2 or set(add.args) != set(placeholders):
        return False
    return outputs[0].args == (add,)


def _bound_symbols(bound: object) -> set[sympy.Symbol]:
    """The free symbols of a loop bound (a Python int, or an FX node whose
    value is an int / SymInt)."""
    if isinstance(bound, torch.fx.Node):
        val = bound.meta.get("val")
        if isinstance(val, torch.SymInt):
            return {cast("sympy.Symbol", s) for s in val._sympy_().free_symbols}
    return set()


class _NotMine(Exception):
    """Raised inside the matcher for any shape it does not own."""


def _fold_tile_loop_bounds(
    expr: sympy.Expr, matcher: _Matcher, loops: Sequence[int]
) -> sympy.Expr:
    """``Min`` / ``Max`` terms over a fixed-size tile loop's index that one
    branch always wins (``min(tile.begin + C, n)`` where the loop walks
    ``n`` in whole blocks) folded to that branch: the index of a fixed-size
    loop over a static extent ranges over ``[0, ceil(extent / size))``, and
    an affine argument is extreme at the ends."""
    if not expr.has(sympy.Min, sympy.Max):
        return expr
    ranges: dict[sympy.Basic, tuple[int, int]] = {}
    for loop in loops:
        symbol = matcher.loop_symbols.get(loop)
        if symbol is None:
            continue
        axes = [
            axis
            for axis in matcher.axis_list
            if axis.kind == AXIS_LOOP and axis.loop == loop and axis.size is not None
        ]
        if len(axes) == 1:
            size = axes[0].size
            assert size is not None
            # The last trip of a ragged loop (a block that does not divide
            # the extent) is an index of the range too.
            ranges[symbol] = (0, -(-axes[0].extent // size) - 1)
    if not ranges:
        return expr

    def affine(term: sympy.Basic, symbol: sympy.Basic) -> bool:
        # ``sympy.degree`` raises on a non-polynomial term (``floor``, ``Mod``,
        # a nested Min / Max this fold left alone): ask first.
        if not isinstance(term, sympy.Expr) or not term.is_polynomial(symbol):
            return False
        try:
            return sympy.degree(term, symbol) <= 1
        except sympy.PolynomialError:
            return False

    def fold(node: sympy.Basic) -> sympy.Basic:
        if isinstance(node, (sympy.Min, sympy.Max)):
            args = [fold(a) for a in node.args]
            symbols = sorted(
                {s for a in args for s in a.free_symbols}, key=lambda s: str(s)
            )
            over_loop = any(s in ranges for s in symbols)
            if over_loop and not (
                all(s in ranges for s in symbols)
                and all(affine(a, s) for a in args for s in symbols)
            ):
                # A min / max over the loop index that is not affine in it
                # (``min(tile.id // 2, 3)``) has no closed form the emitter
                # renders per iteration: not this owner's.
                raise _NotMine
            if over_loop:
                # Every argument at every corner of the loop index box; an
                # affine argument is extreme at a corner.
                corners: list[dict[sympy.Basic, sympy.Integer]] = [{}]
                for s in symbols:
                    lo, hi = ranges[s]
                    corners = [
                        {**c, s: sympy.Integer(b)} for c in corners for b in (lo, hi)
                    ]
                values = [[a.xreplace(c) for c in corners] for a in args]
                for i, candidate in enumerate(args):
                    wins = True
                    for j in range(len(args)):
                        if j == i:
                            continue
                        for v, o in zip(values[i], values[j], strict=True):
                            mine, other = cast("Any", v), cast("Any", o)
                            if (
                                not (mine.is_number and other.is_number)
                                or (isinstance(node, sympy.Min) and other < mine)
                                or (isinstance(node, sympy.Max) and other > mine)
                            ):
                                wins = False
                                break
                        if not wins:
                            break
                    if wins:
                        return candidate
                # No branch wins over the whole index range (``min(tile.begin
                # + C, n)`` with a ragged last block): the emitter renders
                # no per-iteration min / max.
                raise _NotMine
            return type(node)(*args, evaluate=False)
        if node.args:
            return node.func(*[fold(a) for a in node.args])
        return node

    return cast("sympy.Expr", fold(expr))


@dataclasses.dataclass
class _LoopBuild:
    """A device loop under construction (registered before its body is
    walked, so the walkers can cross its boundary)."""

    index: int
    parent: int
    depth: int
    node: Node
    graph: GraphInfo
    placeholders: list[Node]
    args: list[Node]
    carry_placeholders: set[Node] = dataclasses.field(default_factory=set)
    vec_carries: list[VecCarry] = dataclasses.field(default_factory=list)


class _Matcher:
    def static_int(self, value: object) -> int | None:
        """Resolve configured extents; singleton checks must ignore the config."""
        if isinstance(value, torch.SymInt) and self.resolve_block_size is not None:
            from .fragment_storage import configured_fragment_expr

            env = CompileEnvironment.current()
            expr = configured_fragment_expr(
                env, value._sympy_(), self.resolve_block_size
            )
            if expr != value._sympy_():
                resolved = env.specialize_expr(cast("sympy.Expr", expr))
                return int(resolved) if resolved.is_Integer else None
        return _static_int(value)

    def __init__(
        self,
        graphs: Sequence[GraphInfo],
        resolve_block_size: Callable[[int], int | torch.SymInt | None] | None = None,
    ) -> None:
        self.resolve_block_size = resolve_block_size
        self.graphs = graphs
        # The access strides that are trace literals no binding fact keys
        # without exact input metadata (``baked_stride``): tensor and dim,
        # by the tensor's identity (a tensor ``==`` is elementwise).
        self.unkeyed_strides: dict[tuple[int, int], tuple[torch.Tensor, int]] = {}
        # The runtime input sizes the program bakes in at this binding's
        # values (``baked_size``): their symbols.
        self.unkeyed_sizes: set[sympy.Symbol] = set()
        # Whether some access is row-mapped (``_row_mapped_access``), and
        # whether a baked stride is a runtime value (``baked_stride``).
        self.mapped_rows = False
        self.hinted_metadata = False
        self.axes: dict[int, Axis] = {}
        self.axis_list: list[Axis] = []
        self.mapped_accesses: dict[Node, Access] = {}
        self.root_block_ids: tuple[int, ...] = ()
        # Canonical block id -> loop index of the tile loops and of the
        # grid-like (fixed step one) loops; the latter's index symbols.
        self.loop_blocks: dict[int, int] = {}
        self.grid_blocks: dict[int, int] = {}
        self.loop_symbols: dict[int, sympy.Symbol] = {}
        self.frag_slots: dict[Node, int] = {}
        self.slots: list[tuple[Axis, Axis]] = []
        self.carry_placeholders: set[Node] = set()
        # Fragment leaves whose registers hold the FX value transposed.
        self.transposed: set[Node] = set()
        # Program order of every node, loop bodies numbered at their call.
        self.order: dict[Node, int] = {}
        # Load node -> its ``load_eviction_policies`` slot (program order of
        # the loads without an explicit policy, the ordinary lowering's
        # site order).
        self.eviction_slots: dict[Node, int] = {}
        # Loop placeholders aliasing a value of the enclosing region.
        self.aliases: dict[Node, Node] = {}
        self.loop_builds: list[_LoopBuild] = []
        self.loops: list[Loop | None] = []
        self.loop_calls: dict[Node, int] = {}
        self.graph_by_id: dict[int, GraphInfo] = {}
        self.dots: list[Dot] = []
        self.stores: list[Store] = []
        self.derived: list[Derived] = []
        self.acc_loads: dict[Node, tuple[Access, ...]] = {}
        # Fragment leaf -> the region (loop index, -1 root) defining it.
        self.region_of: dict[Node, int] = {}
        # Vector slots, their leaves, and the steps producing / storing them.
        self.vec_slot_list: list[VecSlot] = []
        self.vec_leaves: dict[Node, int] = {}
        self.reduces: list[Reduce] = []
        self.vec_ops: list[VecOp] = []
        self.vec_stores: list[VecStore] = []
        self.scans: list[Scan] = []
        # The helper-function graphs (scan combine functions) by id, and
        # the ones a scan step consumed (every one must be).
        self.helpers: dict[int, GraphInfo] = {}
        self.used_helpers: set[int] = set()
        # Union-find over vector slots (carries, ops and reductions link
        # them) and the fragment slots reduced into each.
        self.vec_parent: list[int] = []
        self.vec_frags: dict[int, list[int]] = {}
        # ``tile.index`` values (``_tile_index_position``) -> their root /
        # loop axis.
        self.tile_index_loads: dict[Node, Axis] = {}
        # Tile loops whose ``hl.tile`` bound varies with the CTA's root tile
        # coordinates (``(tile_m.id + 1) * block_m``): block id -> the bound.
        self.loop_ends: dict[int, tuple[sympy.Expr, sympy.Expr]] = {}
        # Uniform scalars read from tensors (``scalar_load``), by node.
        self.scalar_loads: dict[Node, Access] = {}
        self.uniform_values: dict[Node, None] = {}
        self.aux_indices: dict[Node, sympy.Expr] = {}
        # The loops whose indices the recipe of a gather under match reads.
        self.gather_loops: set[int] | None = None
        self.index_loads: dict[Node, tuple[sympy.Symbol, Access]] = {}
        self.index_values: dict[Node, tuple[sympy.Symbol, tuple[int, ...]]] = {}
        self.index_exprs: dict[Node, sympy.Expr] = {}
        # Loop-local loads and scalar recipes need a speculation proof before
        # moving to CTA entry: an empty loop must not dereference a body
        # lookup or evaluate potentially undefined integer arithmetic.
        self.node_regions: dict[Node, int] = {}
        # Vector leaf -> the 2-D dims it is read along (``note_vec_position``).
        self.vec_positions: dict[Node, set[int]] = {}
        # One-dim load -> the 2-D dims a subscript reads it along.
        self.aux_positions: dict[Node, set[int]] = {}
        # Tile loops over a fixed block size: canonical block id -> size.
        self.fixed_sizes: dict[int, int] = {}
        # The root ``if`` holding the whole body (``_guard``): its graphs by
        # id, its call, its predicate and the nodes it guards.
        # The rdims of block size multiples no block names
        # (``configured_axis``), by ``(block id, multiplier)``, and whether
        # the match met such a size it could not resolve (``match_mma_dag``
        # then matches at each block's smallest size).
        self.configured: dict[tuple[int, int], Axis] = {}
        self.unresolved_sizes = False
        # Tile loops over a uniform runtime range (``Loop.step``): canonical
        # block id -> the step, and loop index -> the range's begin.
        self.step_blocks: dict[int, sympy.Expr] = {}
        self.step_begins: dict[int, tuple[sympy.Expr, tuple[int, ...]]] = {}
        self.step_ends: dict[int, tuple[sympy.Expr, tuple[int, ...]]] = {}
        self.step_end_nodes: dict[int, object] = {}
        # Loop -> whether its range is proved whole (``whole_range``).
        self.whole_ranges: dict[int, bool] = {}
        self.scalar_reductions: dict[Node, int] = {}
        self.reduction_loads: dict[Node, Node | None] = {}
        # The one-dim table loads the row maps read indices through
        # (``row_part_index``): no access of their own.
        self.table_loads: set[Node] = set()
        # ``x.repeat_interleave(G)`` values read beside fragments
        # (``repeat_source``): node -> ``(x, G)``.
        self.repeats: dict[Node, tuple[Node, int]] = {}
        # The values between a fragment and its row-mapped store (the view
        # that splits the rows, the rounding): the store evaluates the
        # fragment's value itself (``split_view_source``).
        self.split_values: set[Node] = set()
        # The tile blocks along the dims of the dots and their operands.
        self.tiled_blocks: set[int] = set()
        self.guard_graphs: dict[int, GraphInfo] = {}
        self.else_graphs: dict[int, GraphInfo] = {}
        self.guard_call: Node | None = None
        self.guard: Node | None = None
        self.guarded: set[Node] = set()

    # -- axes ------------------------------------------------------------------

    def canonical(self, block_id: int) -> int:
        return self.env.canonical_block_id(block_id)

    def axis_of_block(
        self, block_id: int, kind: str | None = None, loop: int = -1
    ) -> Axis:
        block_id = self.canonical(block_id)
        axis = self.axes.get(block_id)
        if axis is None:
            info = self.env.block_sizes[block_id]
            configured: tuple[int, int] | None = None
            if kind is None:
                if block_id in self.root_block_ids:
                    # (A loop's bound may read the coordinate of a leading
                    # tile before the root axes are numbered.)
                    fixed = info.block_size_source
                    kind = (
                        AXIS_LEAD
                        if block_id not in self.tiled_blocks
                        and isinstance(fixed, FixedBlockSizeSource)
                        and fixed.value == 1
                        else AXIS_ROOT
                    )
                elif info.reduction:
                    kind = AXIS_RDIM
                elif block_id in self.loop_blocks:
                    kind = AXIS_LOOP
                    loop = self.loop_blocks[block_id]
                elif (
                    info.is_tile
                    and block_id not in self.grid_blocks
                    and not isinstance(info.block_size_source, FixedBlockSizeSource)
                ):
                    # A registered block size no loop tiles
                    # (``hl.arange(q_block)``): an rdim the config sizes.
                    kind = AXIS_RDIM
                    configured = (block_id, 1)
                else:
                    raise _NotMine
            dynamic = False
            if kind == AXIS_LOOP:
                extent = self.loop_axis_extent(block_id, info.size)
            elif configured is not None:
                extent = self.static_int(info.var)
                self.unresolved_sizes |= extent is None
            else:
                extent = self.static_int(info.size)
                if extent is None and kind == AXIS_RDIM:
                    # A size the kernel specialized under dynamic shapes
                    # (``static_rdim_block``): the block's own variable.
                    extent = _static_int(info.var)
                if extent is None and kind in (AXIS_ROOT, AXIS_LEAD):
                    extent = self.dynamic_root_extent(
                        block_id, info.size, lead=kind == AXIS_LEAD
                    )
                    dynamic = extent is not None
                elif (
                    kind == AXIS_RDIM
                    and extent is not None
                    and _static_int(info.size) is None
                ):
                    # A reduction dim over a block size multiple
                    # (``pages * page_size``); None: an input size the
                    # kernel specialized.
                    configured = self.block_size_multiple(info.size)
                elif kind == AXIS_RDIM and extent is None:
                    self.unresolved_sizes |= (
                        self.block_size_multiple(info.size) is not None
                    )
            if extent is None or extent <= 0:
                raise _NotMine
            size = (
                self.fixed_sizes.get(block_id)
                if kind in (AXIS_ROOT, AXIS_LOOP, AXIS_LEAD)
                else None
            )
            if kind == AXIS_RDIM and not mma_dag_takes_row(extent):
                # Computed over its padded row, which the program must keep
                # to dots over zero-filled loads (``padded_rows_zero_filled``).
                size = mma_dag_padded_row(extent)
            # A ragged static loop (``size`` does not divide ``extent``) runs
            # a partial last trip under a constant bound (``_loop``); a dot
            # over it masks the positions past the extent.
            axis = Axis(
                len(self.axis_list),
                block_id,
                kind,
                extent,
                loop,
                size,
                dynamic,
                configured,
            )
            self.axes[block_id] = axis
            self.axis_list.append(axis)
        return axis

    def block_size_multiple(self, size: object) -> tuple[int, int] | None:
        """``(block id, multiplier)`` of a size that is a positive multiple
        of one tile's block size (None for any other size): one value under
        each config."""
        from ..host_function import HostFunction
        from ..variable_origin import BlockSizeOrigin

        if not isinstance(size, torch.SymInt):
            return None
        expr = self.env.specialize_expr(self.env.shape_env.replace(size._sympy_()))
        if not isinstance(expr, sympy.Expr) or len(expr.free_symbols) != 1:
            return None
        (symbol,) = expr.free_symbols
        info = HostFunction.current().expr_to_origin.get(cast("sympy.Symbol", symbol))
        if info is None or not isinstance(info.origin, BlockSizeOrigin):
            return None
        block_id = self.canonical(info.origin.block_id)
        if not self.env.block_sizes[block_id].is_tile:
            return None
        multiplier = sympy.simplify(sympy.Mul(expr, sympy.Pow(symbol, -1)))
        if not multiplier.is_Integer or multiplier <= 0:
            return None
        return block_id, int(multiplier)

    def configured_axis(self, size: object) -> Axis | None:
        """The rdim of a value dim whose size is a block size multiple no
        block names (``num_queries_per_kv * q_block``); None for any other
        size, or while the sizes are not resolved."""
        configured = self.block_size_multiple(size)
        if configured is None:
            return None
        axis = self.configured.get(configured)
        if axis is None:
            extent = self.static_int(size)
            if extent is None or extent <= 0:
                self.unresolved_sizes = True
                return None
            axis = Axis(
                len(self.axis_list),
                -1 - len(self.configured),
                AXIS_RDIM,
                extent,
                size=None if mma_dag_takes_row(extent) else mma_dag_padded_row(extent),
                configured=configured,
            )
            self.configured[configured] = axis
            self.axis_list.append(axis)
        return axis

    def static_rdim_block(self, extent: int) -> int | None:
        """The reduction block of a static extent whose own size is a symbol
        the kernel specialized (``hl.specialize(q.size(2))`` under dynamic
        shapes: the dims read 128, the block still names the size)."""
        for info in reversed(self.env.block_sizes):
            if (
                info.reduction
                and isinstance(info.size, torch.SymInt)
                and extent in (_static_int(info.size), _static_int(info.var))
            ):
                return info.block_id
        return None

    def dynamic_root_extent(
        self, block_id: int, size: object, lead: bool = False
    ) -> int | None:
        """The size hint of a root axis whose extent is a runtime size: a
        dynamic-shape kernel's tensor dim (``codes.size(0)`` under
        ``static_shapes=False``), an expression in input sizes alone.  The
        axis is then ``Axis.dynamic``.  None for anything else (a fixed root
        tile, an extent reading a block size or a tile coordinate).  A
        ``lead`` axis tiles no fragment: its count of CTAs may also read
        block sizes (``q.size(0) // q_block + num_seqs`` blocks of queries)."""
        from ..host_function import HostFunction
        from ..variable_origin import BlockSizeOrigin

        source = self.env.block_sizes[block_id].block_size_source
        if not isinstance(size, torch.SymInt) or (
            isinstance(source, FixedBlockSizeSource)
            and not (lead and source.value == 1)
        ):
            return None
        expr = self.env.specialize_expr(self.env.shape_env.replace(size._sympy_()))
        if not expr.free_symbols:
            return None
        expr_to_origin = HostFunction.current().expr_to_origin
        for symbol in expr.free_symbols:
            info = expr_to_origin.get(cast("sympy.Symbol", symbol))
            # Host values only (input sizes, scalar arguments): never a block
            # size, a tile coordinate or a device value.
            if info is None or not (
                info.origin.is_host()
                or (lead and isinstance(info.origin, BlockSizeOrigin))
            ):
                return None
        hint = self.env.size_hint(size)
        return hint if hint > 0 else None

    def spans_axis(self, axis: Axis, size: object, extent: int | None) -> bool:
        """Whether a tensor dim of ``size`` (``extent`` when static) spans the
        extent of ``axis``: the same literal, or for a dynamic root axis a
        runtime size.  A tile of a dynamic axis is read and written only
        below the axis' runtime extent, as Helion's ``x[tile]`` is masked by
        the tile's range, not by ``x``'s size: under ``static_shapes=False``
        each input dim has its own size symbol (the activation's codes and
        scales each their own ``M``), and the tensor must hold the tile's
        range as it must for any Helion kernel."""
        if axis.dynamic:
            return extent is None and isinstance(size, torch.SymInt)
        if extent is None:
            return False
        if axis.kind == AXIS_LOOP:
            # (A loop over the first rows of a longer dim.)
            return axis.extent <= extent
        return extent == axis.extent

    def loop_axis_extent(self, block_id: int, size: object) -> int | None:
        """The static extent a tile loop's axis walks: its ``hl.tile`` bound
        when that is static, else the bound's largest value over the root
        tile coordinates it depends on (``(tile_m.id + 1) * block_m`` walks
        the chunk at the last row tile), recorded in ``loop_ends``.  The
        bound must be affine and nondecreasing in those coordinates (a
        block size divides its axis' extent, so the last tile's id is
        ``extent / block - 1``); anything else is not this owner's."""
        from ..host_function import HostFunction
        from ..variable_origin import BlockSizeOrigin
        from ..variable_origin import GridOrigin
        from ..variable_origin import TileBeginOrigin
        from ..variable_origin import TileIdOrigin

        if isinstance(size, int) and not isinstance(size, bool):
            return size
        if not isinstance(size, torch.SymInt):
            return None
        expr = self.env.specialize_expr(self.env.shape_env.replace(size._sympy_()))
        if not expr.free_symbols:
            return int(expr) if expr.is_Integer else None
        expr_to_origin = HostFunction.current().expr_to_origin
        largest: dict[sympy.Symbol, sympy.Expr] = {}
        ones: dict[sympy.Symbol, sympy.Expr] = {}
        # The bound over the axis-indexed placeholders of ``bound_symbol``
        # (env-independent: the facts and the emitter evaluate it).
        placeholders: dict[sympy.Symbol, sympy.Expr] = {}
        coordinates: list[sympy.Symbol] = []
        for symbol in sorted(expr.free_symbols, key=str):
            symbol = cast("sympy.Symbol", symbol)
            info = expr_to_origin.get(symbol)
            if info is None:
                raise _NotMine
            origin = info.origin
            if isinstance(origin, BlockSizeOrigin):
                if self.canonical(origin.block_id) not in self.root_block_ids:
                    raise _NotMine
                ones[symbol] = sympy.Integer(1)
                placeholders[symbol] = bound_symbol(
                    BOUND_BLOCK, self.axis_of_block(origin.block_id).index
                )
                continue
            # (A tile of one index names its coordinate as a grid's does.)
            if not isinstance(
                origin, (TileIdOrigin, TileBeginOrigin)
            ) and not self.lead_coordinate(origin):
                raise _NotMine
            axis = self.bound_coordinate_axis(cast("GridOrigin", origin).block_id)
            if axis.kind == AXIS_LEAD:
                if axis.dynamic or axis.size not in (None, 1):
                    # (No static largest coordinate; a group's id is not
                    # its begin.)
                    raise _NotMine
                largest[symbol] = sympy.Integer(axis.extent - 1)
                placeholders[symbol] = bound_symbol(BOUND_ID, axis.index)
            elif axis.kind == AXIS_ROOT and not axis.dynamic:
                # (A loop bound that reads the tiles of a runtime extent has
                # no static largest value.)
                block = self.env.block_sizes[axis.block_id].symbol()
                ones[block] = sympy.Integer(1)
                if isinstance(origin, TileIdOrigin):
                    largest[symbol] = sympy.Add(
                        sympy.Mul(sympy.Integer(axis.extent), sympy.Pow(block, -1)),
                        sympy.Integer(-1),
                    )
                    placeholders[symbol] = bound_symbol(BOUND_ID, axis.index)
                else:
                    largest[symbol] = sympy.Integer(axis.extent) - block
                    placeholders[symbol] = bound_symbol(BOUND_BEGIN, axis.index)
            else:
                raise _NotMine
            coordinates.append(symbol)
        if not coordinates:
            raise _NotMine
        try:
            poly = sympy.Poly(expr, *coordinates)
        except sympy.PolynomialError:
            raise _NotMine from None
        if poly.total_degree() > 1:
            raise _NotMine
        for coefficient in poly.coeffs():
            # Nonnegative at every block size: a single monomial in the
            # block sizes with a nonnegative integer coefficient (a
            # difference such as ``block_m - block_n`` is positive at 1 and
            # negative at real sizes).
            coefficient = sympy.expand(sympy.sympify(coefficient))
            blocks = sorted(coefficient.free_symbols, key=str)
            if blocks and (
                not all(symbol in ones for symbol in blocks)
                or len(sympy.Poly(coefficient, *blocks).terms()) != 1
            ):
                raise _NotMine
            unit = coefficient.xreplace(ones)
            if not unit.is_Integer or unit < 0:
                raise _NotMine
        extent = sympy.simplify(expr.xreplace(largest))
        if not extent.is_Integer or int(extent) <= 0:
            raise _NotMine
        self.loop_ends[block_id] = (expr, sympy.expand(expr.xreplace(placeholders)))
        return int(extent)

    def axis_of_size(self, size: object) -> Axis | None:
        """The axis behind a value dim, before resolving configured tile sizes."""
        # A tile configured to have one lane still owns an axis. Classify
        # singleton dimensions without resolving configured tile sizes.
        static = _static_int(size)
        if static == 1:
            return None
        block_id = self.env.resolve_block_id(size)
        if block_id is None and static is not None:
            block_id = self.static_rdim_block(static)
        if block_id is None:
            axis = self.configured_axis(size)
            if axis is None:
                raise _NotMine
            return axis
        return self.axis_of_block(block_id)

    def shape_axes(self, node: Node) -> tuple[Axis | None, ...]:
        val = node.meta.get("val")
        if not isinstance(val, torch.Tensor):
            raise _NotMine
        return tuple(self.axis_of_size(size) for size in val.shape)

    def tile_dims(self, node: Node) -> tuple[Axis, ...]:
        """The fragment-sized dims of ``node`` (size-1 and lead dims dropped)."""
        return tuple(
            axis
            for axis in self.shape_axes(node)
            if axis is not None and axis.kind != AXIS_LEAD
        )

    # -- helpers ------------------------------------------------------------------

    def tile_rank(self, node: Node) -> int | None:
        """``len(tile_dims(node))``; None for a value with a dim no axis
        tiles (the index vector of a leading group, a row index before a
        view folds it)."""
        try:
            return len(self.tile_dims(node))
        except _NotMine:
            return None

    def repeat_source(self, node: Node) -> tuple[Node, int] | None:
        """``x.repeat_interleave(G, dim=0)`` of a one-dim ``x`` as traced:
        ``view(clone(expand(unsqueeze(x, 1), [E, G])), [E * G])``; returns
        ``(x, G)``, or None for any other value."""
        if not _is_call(node, torch.ops.aten.view.default):
            return None
        val = node.meta.get("val")
        source = node.args[0]
        if not isinstance(val, torch.Tensor) or val.ndim != 1:
            return None
        if _is_call(source, torch.ops.aten.clone.default):
            source = cast("Node", source).args[0]
        if not _is_call(source, torch.ops.aten.expand.default):
            return None
        expanded = cast("Node", source)
        inner = expanded.args[0]
        if (
            not _is_call(inner, torch.ops.aten.unsqueeze.default)
            or cast("Node", inner).args[1] != 1
        ):
            return None
        origin = cast("Node", inner).args[0]
        shape = cast("torch.Tensor", expanded.meta["val"]).shape
        if not isinstance(origin, torch.fx.Node) or len(shape) != 2:
            return None
        extent = self.static_int(shape[0])
        repeat = self.static_int(shape[1])
        origin_val = origin.meta.get("val")
        if (
            extent is None
            or repeat is None
            or repeat < 1
            or not isinstance(origin_val, torch.Tensor)
            or origin_val.ndim != 1
            or self.static_int(origin_val.shape[0]) != extent
            or self.static_int(val.shape[0]) != extent * repeat
        ):
            return None
        return origin, repeat

    def is_frag_leaf(self, node: object) -> bool:
        return isinstance(node, torch.fx.Node) and self.resolve(node) in self.frag_slots

    def lead_coordinate(self, origin: object) -> bool:
        """Whether a symbol of ``origin`` is a leading tile's coordinate (its
        id, or its begin: lead tiles have block size one); ``_NotMine`` for
        the id or begin of any other tile."""
        from ..variable_origin import GridOrigin
        from ..variable_origin import TileBeginOrigin
        from ..variable_origin import TileIdOrigin

        if not isinstance(origin, GridOrigin) or type(origin) not in (
            GridOrigin,
            TileBeginOrigin,
            TileIdOrigin,
        ):
            return False
        if self.axis_of_block(origin.block_id).kind != AXIS_LEAD:
            raise _NotMine
        return True

    def bound_coordinate_axis(self, block_id: int) -> Axis:
        """Axis whose extent bounds its zero-based, unit-stride coordinates."""
        if self.canonical(block_id) in self.noncanonical_coordinate_blocks:
            # A trip count cannot bound shifted or strided coordinates. Such
            # origins need a separate proof before unmasked transfer planning.
            raise _NotMine
        return self.axis_of_block(block_id)

    def uniform_expr(
        self, subscript: object, *, root_coordinates: bool = False
    ) -> tuple[sympy.Expr, tuple[int, ...]]:
        """A uniform integer subscript and its loop dependencies, including
        the declaring loops of table lookups even at invariant addresses."""

        if isinstance(subscript, bool):
            raise _NotMine
        if isinstance(subscript, int):
            return sympy.Integer(subscript), ()
        if not isinstance(subscript, torch.fx.Node):
            raise _NotMine
        val = subscript.meta.get("val")
        if isinstance(val, torch.Tensor):
            # A Boolean subscript is a mask, not an integer 0/1 address.
            if val.dtype == torch.bool:
                raise _NotMine
            return self.index_value(subscript)
        if isinstance(val, int) and not isinstance(val, bool):
            return sympy.Integer(val), ()
        if not isinstance(val, torch.SymInt):
            raise _NotMine
        return self.uniform_sym(val._sympy_(), root_coordinates=root_coordinates)

    def index_value(self, node: Node) -> tuple[sympy.Expr, tuple[int, ...]]:
        """A typed scalar integer recipe with Boolean comparison intermediates.

        Never turn tensor arithmetic into unbounded SymPy algebra or move a
        declaring-loop load outside its guard.
        """
        node = self.resolve(node)
        val = node.meta.get("val")
        if isinstance(val, (int, torch.SymInt)) and not isinstance(val, bool):
            expr, loops = self.uniform_expr(node)
        elif _plain_integer_scalar_load(node):
            expr, loops = self.index_load(node)
        else:
            known = self.index_values.get(node)
            if known is not None:
                return known
            if (
                not isinstance(val, torch.Tensor)
                or val.ndim != 0
                or val.dtype not in (torch.int32, torch.int64, torch.bool)
            ):
                raise _NotMine
            dependencies: set[int] = set()
            if not self.scalar_reduction(node):
                if not self.scalar_index_pointwise(node):
                    raise _NotMine
                for value in _node_inputs(node):
                    _expr, value_loops = self.index_value(value)
                    dependencies.update(value_loops)
            expr = sympy.Symbol(
                f"_mma_dag_index_value_{len(self.index_values)}", integer=True
            )
            loops = tuple(sorted(dependencies))
            self.index_values[node] = expr, loops
        self.index_exprs[node] = expr
        return expr, loops

    def positive_block_expr(self, node: object) -> bool:
        """Whether a symnode is positive under every config: an expression
        in block sizes alone (each at least one) that sympy proves positive
        (``16 * num_pages_at_once``)."""
        from ..host_function import HostFunction
        from ..variable_origin import BlockSizeOrigin

        if not isinstance(node, torch.fx.Node):
            return False
        val = node.meta.get("val")
        if not isinstance(val, torch.SymInt):
            return False
        expr = val._sympy_()
        origins = HostFunction.current().expr_to_origin
        symbols = sorted(expr.free_symbols, key=str)
        for symbol in symbols:
            info = origins.get(cast("sympy.Symbol", symbol))
            if info is None or not isinstance(info.origin, BlockSizeOrigin):
                return False
        if not symbols:
            return False
        # A polynomial in block sizes (each at least one) with nonnegative
        # integer coefficients, not all zero.
        try:
            coefficients = sympy.Poly(expr, *symbols).coeffs()
        except sympy.PolynomialError:
            return False
        return all(
            coefficient.is_Integer and int(coefficient) >= 0
            for coefficient in coefficients
        ) and any(int(coefficient) > 0 for coefficient in coefficients)

    def scalar_index_pointwise(self, node: Node) -> bool:
        """``_is_scalar_index_pointwise``, or a floor division by a block
        size expression (``diag_start // (pages * page_size)``): positive
        like the literal divisors, and one value for the whole launch."""
        if _is_scalar_index_pointwise(node):
            return True
        return bool(
            _is_pointwise(node)
            and node.target is torch.ops.aten.div.Tensor_mode
            and node.meta["val"].dtype != torch.bool
            and len(node.args) == 2
            and node.kwargs.get("rounding_mode") == "floor"
            and self.positive_block_expr(node.args[1])
        )

    def scalar_reduction(self, node: Node) -> bool:
        """Whether ``node`` is ``torch.sum`` of a one-dim integer recipe over
        ``hl.arange(E)`` (``uniform_vector``) computed in the root ahead of
        every step: the rank reduction ``torch.sum(((starts <= gid) &
        valid).to(torch.int32))``.  ``_NotMine`` for such a sum the CTA
        could not run at entry."""
        if node in self.scalar_reductions:
            return True
        if (
            not _is_call(node, torch.ops.aten.sum.default)
            or len(node.args) != 1
            or node.kwargs
            or not isinstance(node.args[0], torch.fx.Node)
        ):
            return False
        if self.node_regions.get(node, -1) >= 0 or node in self.guarded:
            # (Run at CTA entry: a sum inside a loop or behind the guard
            # would need its own program point.)
            raise _NotMine
        extent = self.uniform_vector(node.args[0])
        if extent is None:
            raise _NotMine
        self.scalar_reductions[node] = extent
        return True

    def uniform_vector(self, node: Node) -> int | None:
        """The extent of a one-dim integer or Boolean recipe every thread
        can evaluate element by element (None: a uniform scalar, admitted by
        ``uniform_value``): ``hl.arange(E)``, a one-dim load indexed by it
        (whole, or under a mask that is such a recipe), and the integer
        index arithmetic, comparisons and Boolean combinations of those with
        uniform scalars."""
        from ...language import memory_ops
        from .fx_matcher import _host_tensor_ref

        node = self.resolve(node)
        val = node.meta.get("val")
        if isinstance(val, torch.Tensor) and val.ndim == 0:
            # (A scalar read from a tensor is defined with the bases, behind
            # the sums that index them: the recipe's scalars are the
            # kernel's integers and the CTA's coordinates.)
            raise _NotMine
        if not isinstance(val, torch.Tensor):
            self.uniform_value(node)
            return None
        if val.ndim != 1 or val.dtype not in (torch.int32, torch.int64, torch.bool):
            raise _NotMine
        extent = self.static_int(val.shape[0])
        if extent is None or not 0 < extent <= _SCALAR_REDUCTION_MAX:
            raise _NotMine
        if self.node_regions.get(node, -1) >= 0 or node in self.guarded:
            raise _NotMine
        if self.arange_extent(node) == extent:
            return extent
        if _is_call(node, memory_ops.load):
            ref = _host_tensor_ref(node.args[0])
            indices = node.args[1]
            if (
                len(node.args) < 4
                or node.args[3] is not None
                or ref is None
                or ref.fake.ndim != 1
                or self.baked_stride(ref.fake, 0) != 1
                or val.dtype == torch.bool
                or not isinstance(indices, (list, tuple))
                or len(indices) != 1
                or not isinstance(indices[0], torch.fx.Node)
                or self.arange_extent(self.resolve(indices[0])) != extent
            ):
                raise _NotMine
            mask = node.args[2]
            if mask is None:
                size = self.static_int(ref.fake.shape[0])
                if size is None or size < extent:
                    # An unmasked read needs every element inside the tensor.
                    raise _NotMine
            elif (
                not isinstance(mask, torch.fx.Node)
                or mask.meta["val"].dtype != torch.bool
                # (The predicated load the emitters have reads int32.)
                or ref.fake.dtype != torch.int32
                or self.uniform_vector(mask) != extent
            ):
                raise _NotMine
            self.reduction_loads[node] = (
                self.resolve(mask) if isinstance(mask, torch.fx.Node) else None
            )
            return extent
        if node.target not in _VECTOR_RECIPE_OPS and not self.scalar_index_pointwise(
            node
        ):
            raise _NotMine
        if not _is_pointwise(node):
            raise _NotMine
        extents = {self.uniform_vector(value) for value in _node_inputs(node)}
        if extents - {None} != {extent}:
            raise _NotMine
        return extent

    def arange_extent(self, node: object) -> int | None:
        """``iota_extent`` with a configured extent resolved
        (``hl.arange(q_block_size)``)."""
        if not isinstance(node, torch.fx.Node):
            return None
        node = self.resolve(node)
        if (
            not _is_call(node, torch.ops.prims.iota.default)
            or len(node.args) != 1
            or node.kwargs.get("start", 0) != 0
            or node.kwargs.get("step", 1) != 1
        ):
            return None
        size = node.args[0]
        if type(size) is int:
            return size
        if isinstance(size, torch.fx.Node):
            return self.static_int(size.meta.get("val"))
        return None

    def index_load(self, node: Node) -> tuple[sympy.Symbol, tuple[int, ...]]:
        """A scalar integer table lookup used as a uniform tensor index."""
        node = self.resolve(node)
        known = self.index_loads.get(node)
        if known is not None:
            symbol, access = known
            return symbol, self.index_load_loops(node, access)
        if not _plain_integer_scalar_load(node):
            raise _NotMine
        access = self.access(node)
        if access.dims:
            raise _NotMine
        if node in self.guarded and not self.constant_in_bounds(access):
            # (The emitters read a root lookup with the bases, ahead of the
            # guard that may be what makes its address valid.)
            raise _NotMine
        symbol = sympy.Symbol(f"_mma_dag_index_{len(self.index_loads)}", integer=True)
        self.index_loads[node] = symbol, access
        return symbol, self.index_load_loops(node, access)

    def index_load_loops(self, node: Node, access: Access) -> tuple[int, ...]:
        # A lookup declared inside a loop must not be dereferenced before
        # that loop executes, even when its address is iteration-invariant.
        loops = set(access.loops)
        region = self.node_regions[node]
        if region >= 0:
            loops.add(region)
        return tuple(sorted(loops))

    def indexes_loop(self, axis: Axis, loop: int) -> bool:
        """Whether the iteration index of tile loop ``loop`` is the index of its
        tile along ``axis``: each other axis of the loop is a single tile."""
        others = (
            self.axis_of_block(block_id)
            for block_id, of_loop in self.loop_blocks.items()
            if of_loop == loop
        )
        return all(
            other is axis or (other.size is not None and other.extent <= other.size)
            for other in others
        )

    def uniform_sym(
        self, expr: object, *, root_coordinates: bool = False
    ) -> tuple[sympy.Expr, tuple[int, ...]]:
        """``uniform_expr`` of a sympy integer expression.

        Pointwise recipes may read a root tile's begin or id as a scalar.
        Address callers retain the stricter leading-coordinate contract.
        """
        from ..host_function import HostFunction
        from ..variable_origin import BlockSizeOrigin
        from ..variable_origin import GridOrigin
        from ..variable_origin import TensorSizeOrigin
        from ..variable_origin import TileBeginOrigin
        from ..variable_origin import TileIdOrigin

        if not isinstance(expr, sympy.Expr):
            raise _NotMine
        expr_to_origin = HostFunction.current().expr_to_origin
        loops: list[int] = []
        tile_subs: dict[sympy.Symbol, sympy.Expr] = {}
        for symbol in expr.free_symbols:
            info = expr_to_origin.get(cast("sympy.Symbol", symbol))
            if info is None:
                raise _NotMine
            origin = info.origin
            # A grid loop's index: ``hl.grid``'s index symbol, or the
            # ``tile.begin`` of a block-size-one ``hl.tile`` loop (the loop
            # walks ``range(begin, end)`` in steps of one, so its begin is
            # its index).
            grid_loop = (
                self.grid_blocks.get(self.canonical(origin.block_id))
                if type(origin) is GridOrigin
                or (
                    isinstance(origin, TileBeginOrigin)
                    and self.canonical(origin.block_id) in self.grid_blocks
                )
                else None
            )
            if (
                isinstance(origin, (TileBeginOrigin, TileIdOrigin))
                and self.canonical(origin.block_id) in self.step_blocks
            ):
                # The begin of a tile loop over a runtime range: the range's
                # begin plus whole steps (its id, and a begin read ahead of
                # the loop, are not mine).
                loop = self.grid_blocks[self.canonical(origin.block_id)]
                if not isinstance(origin, TileBeginOrigin) or (
                    loop not in self.step_begins
                ):
                    raise _NotMine
                known = self.loop_symbols.setdefault(
                    loop,
                    sympy.Symbol(
                        f"_mma_dag_loop_{loop}", integer=True, nonnegative=True
                    ),
                )
                begin, begin_loops = self.step_begins[loop]
                tile_subs[cast("sympy.Symbol", symbol)] = sympy.Add(
                    begin,
                    sympy.Mul(known, self.step_blocks[self.canonical(origin.block_id)]),
                )
                for dependency in (*begin_loops, loop):
                    if dependency not in loops:
                        loops.append(dependency)
            elif grid_loop is not None:
                loop = grid_loop
                known = self.loop_symbols.setdefault(loop, cast("sympy.Symbol", symbol))
                if known != symbol:
                    raise _NotMine
                if loop not in loops:
                    loops.append(loop)
            elif (
                isinstance(origin, (TileBeginOrigin, TileIdOrigin))
                and self.canonical(origin.block_id) in self.loop_blocks
            ):
                # A tile loop's begin or id: uniform per iteration.  The
                # loop's symbol is its iteration index (the emitter's loop
                # variable); the begin is that index times the block size,
                # known statically only for a fixed-size tile loop.
                loop = self.loop_blocks[self.canonical(origin.block_id)]
                axis = self.axis_of_block(origin.block_id)
                if axis.size is None or not self.indexes_loop(axis, loop):
                    raise _NotMine
                known = self.loop_symbols.setdefault(
                    loop,
                    sympy.Symbol(
                        f"_mma_dag_loop_{loop}", integer=True, nonnegative=True
                    ),
                )
                tile_subs[cast("sympy.Symbol", symbol)] = (
                    sympy.Mul(known, sympy.Integer(axis.size))
                    if isinstance(origin, TileBeginOrigin)
                    else known
                )
                if loop not in loops:
                    loops.append(loop)
            elif (
                type(origin) is GridOrigin
                and self.canonical(origin.block_id) not in self.root_block_ids
            ):
                raise _NotMine
            elif isinstance(origin, BlockSizeOrigin):
                # Every selected block size is uniform across the launch.
                # The emitter resolves its symbol from the current config.
                pass
            elif (
                root_coordinates
                and isinstance(origin, (TileBeginOrigin, TileIdOrigin))
                and self.canonical(origin.block_id) in self.root_block_ids
            ) or self.lead_coordinate(origin):
                pass
            elif not (isinstance(origin, TensorSizeOrigin) or origin.is_host()):
                # (A host value -- a tensor size, an int argument -- is one
                # value for the whole grid.)
                raise _NotMine
        if tile_subs:
            expr = _fold_tile_loop_bounds(
                cast("sympy.Expr", expr.xreplace(tile_subs)), self, loops
            )
        return expr, tuple(sorted(loops))

    def tile_offset(
        self, offset: object, axis: Axis, extent: int | None, stride: int, itemsize: int
    ) -> sympy.Expr:
        """The uniform offset of an ``axis`` subscript ``tile.index + offset``
        (``_NotMine`` unless it is a nonnegative affine form of the leading
        tile coordinates that keeps every tile of ``axis`` inside the
        ``extent``-long tensor dim, so the access needs no mask, and keeps
        16-byte alignment of the dim's byte offsets)."""
        from ..host_function import HostFunction
        from ..variable_origin import GridOrigin

        if isinstance(offset, torch.SymInt):
            offset = offset._sympy_()
        elif isinstance(offset, int) and not isinstance(offset, bool):
            offset = sympy.Integer(offset)
        expr, loops = self.uniform_sym(offset)
        if loops or extent is None or axis.dynamic:
            # (A runtime extent has no static bound to keep the tiles in.)
            raise _NotMine
        expr_to_origin = HostFunction.current().expr_to_origin
        symbols = sorted(expr.free_symbols, key=str)
        highest: dict[sympy.Symbol, int] = {}
        for symbol in symbols:
            info = expr_to_origin.get(cast("sympy.Symbol", symbol))
            assert info is not None
            origin = info.origin
            if not self.lead_coordinate(origin):
                raise _NotMine
            assert isinstance(origin, GridOrigin)
            lead = self.bound_coordinate_axis(origin.block_id)
            if lead.dynamic:
                # (A runtime count of leading tiles bounds no offset.)
                raise _NotMine
            highest[cast("sympy.Symbol", symbol)] = lead.extent - 1
        try:
            poly = sympy.Poly(expr, *symbols) if symbols else None
        except sympy.PolynomialError:
            raise _NotMine from None
        coefficients = (
            [sympy.Integer(expr)] if poly is None else [*poly.coeffs(), poly.TC()]
        )
        if poly is not None and poly.total_degree() > 1:
            raise _NotMine
        for coefficient in coefficients:
            if not coefficient.is_integer or coefficient < 0:
                raise _NotMine
            if int(coefficient) * stride * itemsize % 16:
                raise _NotMine
        largest = int(expr.xreplace(highest))
        if largest + axis.extent > extent:
            raise _NotMine
        return expr

    def bound_varies(self, val: torch.SymInt) -> bool:
        """Whether a grid loop bound varies within the kernel: any symbol
        that is not a host/config value (size, int argument, block size) or a lead
        tile's id -- an enclosing grid loop's index, a device tile's
        position, a value minted in device code (``int or int`` on a loop
        index), or a symbol of unknown origin.  The emitter renders bounds
        with the host's symbols, and an enclosing loop evaluates a nested
        loop's bounds ahead of its iteration (the early ring prologue)."""
        from ..host_function import HostFunction
        from ..variable_origin import BlockSizeOrigin
        from ..variable_origin import TileBeginOrigin
        from ..variable_origin import TileIdOrigin

        expr_to_origin = HostFunction.current().expr_to_origin
        for symbol in val._sympy_().free_symbols:
            info = expr_to_origin.get(cast("sympy.Symbol", symbol))
            if info is None:
                return True
            origin = info.origin
            if isinstance(origin, (TileIdOrigin, TileBeginOrigin)):
                if self.axis_of_block(origin.block_id).kind != AXIS_LEAD:
                    return True
            elif isinstance(origin, BlockSizeOrigin) or self.lead_coordinate(origin):
                continue
            elif not origin.is_host():
                return True
        return False

    def scalar_load(self, node: Node) -> Access:
        """A uniform scalar read from a tensor -- a grid loop bound, a
        window's row offset or limit: a plain load of one integer at
        subscripts uniform over leading tile coordinates or invariant lookups
        (``chunk_offsets[hn % N]``, ``lengths[request_ids[0]]``), the same for
        every thread of the CTA and loop-invariant, so the emitter reads it
        once ahead of the loops.  ``_NotMine`` for anything else (a masked
        load, a value computed from several loads, a subscript varying with
        a loop)."""
        access = self.scalar_load_access(node)
        if access is None:
            raise _NotMine
        return access

    def scalar_load_access(self, node: object) -> Access | None:
        """``scalar_load`` of a value that may be something else (None)."""
        if not isinstance(node, torch.fx.Node):
            return None
        node = self.resolve(node)
        known = self.scalar_loads.get(node)
        if known is not None:
            return known
        if not _plain_integer_scalar_load(node):
            return None
        access = self.access(node)
        if (
            access.dims
            or access.index_map is not None
            or any(
                subscript.kind != "scalar" or subscript.loop_dependent
                for subscript in access.subscripts
            )
        ):
            # (A per-iteration scalar -- ``decay[idx, i_t]`` -- is a side
            # load of the iteration, not a uniform of the CTA.)
            return None
        if self.node_regions[node] >= 0 or node in self.guarded:
            # An enclosing loop may have no iterations and the root guard
            # may be false, but these scalars are read at CTA entry. Only
            # constant, proved in-bounds addresses are safe to speculate.
            # Symbolic addresses (including table lookups) retain their
            # declaring region. The finished program also rejects any
            # loaded storage that it writes.
            if not self.constant_in_bounds(access):
                return None
        self.scalar_loads[node] = access
        return access

    def constant_in_bounds(self, access: Access) -> bool:
        """Whether every subscript of ``access`` is a constant inside its
        tensor dim: an address any CTA may read at entry."""
        for subscript, size in zip(access.subscripts, access.fake.shape, strict=True):
            extent = self.static_int(size)
            if (
                not isinstance(subscript.expr, sympy.Integer)
                or extent is None
                or not 0 <= subscript.expr < extent
            ):
                return False
        return True

    def uniform_value(self, node: Node) -> None:
        """An invariant scalar integer expression over uniform loads.

        Boolean intermediates may select integer bounds. A device-loop index
        or a load indexed by one is not invariant and remains unsupported here.
        """
        from ...language import creation_ops
        from ...language import memory_ops

        node = self.resolve(node)
        if node in self.uniform_values:
            return
        val = node.meta.get("val")
        if isinstance(val, (int, torch.SymInt)) and not isinstance(val, bool):
            _expr, loops = self.uniform_expr(node)
            if loops:
                raise _NotMine
        else:
            if (
                not isinstance(val, torch.Tensor)
                or val.ndim != 0
                or val.dtype not in (torch.int32, torch.int64, torch.bool)
            ):
                raise _NotMine
            if _is_call(node, memory_ops.load):
                self.scalar_load(node)
            elif self.scalar_reduction(node):
                pass
            elif _is_pointwise(node) or any(
                _is_call(node, target)
                for target in (
                    torch.ops.aten.full.default,
                    creation_ops.full,
                )
            ):
                if (
                    (self.node_regions[node] >= 0 or node in self.guarded)
                    and _is_pointwise(node)
                    and not self.scalar_index_pointwise(node)
                ):
                    # Speculating safe loads does not make every composed
                    # bound safe: a skipped loop may divide by zero, for
                    # example. The typed index whitelist admits only total
                    # integer recipes, including positive literal divisors.
                    raise _NotMine
                for value in _node_inputs(node):
                    self.uniform_value(value)
            else:
                raise _NotMine
        self.uniform_values[node] = None

    def iota_extent(self, node: object) -> int | None:
        """The extent of ``hl.arange(E)`` (``iota(E)`` from 0 in steps of
        one); None for any other value."""
        if not isinstance(node, torch.fx.Node):
            return None
        node = self.resolve(node)
        if (
            not _is_call(node, torch.ops.prims.iota.default)
            or len(node.args) != 1
            or type(node.args[0]) is not int
            or node.kwargs.get("start", 0) != 0
            or node.kwargs.get("step", 1) != 1
        ):
            return None
        return cast("int", node.args[0])

    def window_index(self, index: object) -> tuple[int, Access | None] | None:
        """A subscript that is ``hl.arange(E)`` (``(E, None)``: the whole
        dim, like ``:``) or ``scalar + hl.arange(E)`` (a window of ``E``
        rows at the uniform scalar load's offset); None for other
        subscripts."""
        if not isinstance(index, torch.fx.Node):
            return None
        node = self.resolve(index)
        val = node.meta.get("val")
        if (
            not isinstance(val, torch.Tensor)
            or val.ndim != 1
            or val.dtype not in (torch.int32, torch.int64)
        ):
            return None
        extent = self.iota_extent(node)
        if extent is not None:
            return extent, None
        if not _is_call(node, torch.ops.aten.add.Tensor) or len(node.args) != 2:
            return None
        for first, second in (node.args, node.args[::-1]):
            extent = self.iota_extent(first)
            if extent is None:
                continue
            offset = self.scalar_load_access(second)
            if offset is not None:
                return extent, offset
        return None

    def window_limits(self, mask: object, ndim: int) -> dict[int, tuple[int, Access]]:
        """The row predicate of a windowed access: ``extra_mask`` is
        ``hl.arange(E) < limit`` (``limit`` a uniform scalar load), as a
        vector over a 1-D value or broadcast by one ``[:, None]`` /
        ``[None, :]`` subscript over a 2-D value: value dim position ->
        ``(E, limit)``.  ``_NotMine`` for any other mask."""
        from ...language import view_ops

        if not isinstance(mask, torch.fx.Node):
            raise _NotMine
        node = self.resolve(mask)
        val = node.meta.get("val")
        if not isinstance(val, torch.Tensor) or val.dtype != torch.bool:
            raise _NotMine
        position = 0
        if val.ndim == 2:
            index = node.args[1] if len(node.args) > 1 else None
            if (
                not _is_call(node, view_ops.subscript)
                or not isinstance(index, (list, tuple))
                or len(index) != 2
                or index.count(None) != 1
                or index.count(slice(None)) != 1
            ):
                raise _NotMine
            position = list(index).index(slice(None))
            node = self.resolve(cast("Node", node.args[0]))
        elif val.ndim != 1 or ndim != 1:
            raise _NotMine
        if not _is_call(node, torch.ops.aten.lt.Tensor) or len(node.args) != 2:
            raise _NotMine
        extent = self.iota_extent(node.args[0])
        limit = self.scalar_load_access(node.args[1])
        if extent is None or limit is None:
            raise _NotMine
        return {position: (extent, limit)}

    def grouped_index(
        self, index: object, size: object, extent: int | None
    ) -> tuple[Axis, int] | None:
        """Prove a positive constant floor division of a whole logical axis.

        Grouped loads keep their logical shape and are evaluated at each
        operand element. Offsets, arbitrary gathers, and grouped stores
        have separate address/alias contracts and are not admitted here.
        """
        from ..indexing_strategy import subscript_tile_info

        if not isinstance(index, torch.fx.Node):
            return None
        index = self.resolve(index)
        if not (
            _is_call(index, torch.ops.aten.floor_divide.default)
            or (
                _is_call(index, torch.ops.aten.div.Tensor_mode)
                and index.kwargs.get("rounding_mode") == "floor"
            )
        ):
            return None
        if len(index.args) != 2:
            return None
        source, divisor = index.args
        if not isinstance(divisor, int) or divisor <= 0:
            return None
        val = index.meta.get("val")
        block_id = self.env.resolve_block_id(size)
        if (
            not isinstance(val, torch.Tensor)
            or val.ndim != 1
            or val.dtype not in (torch.int32, torch.int64)
            or block_id is None
            or extent is None
        ):
            return None
        axis = self.bound_coordinate_axis(block_id)
        iota = self.iota_extent(source)
        if iota is not None:
            if axis.kind != AXIS_RDIM or axis.extent != iota:
                return None
        elif isinstance(source, torch.fx.Node) and _tile_index_position(source) == 0:
            if axis.kind not in (AXIS_ROOT, AXIS_LOOP) or self.shape_axes(source) != (
                axis,
            ):
                return None
        else:
            tile = subscript_tile_info(self.env, source)
            if (
                tile is None
                or self.canonical(tile.block_id) != axis.block_id
                or axis.kind not in (AXIS_ROOT, AXIS_LOOP)
                or not self.env.known_equal(tile.offset, 0)
            ):
                return None
        if (axis.extent + divisor - 1) // divisor > extent:
            return None
        return axis, divisor

    def access(self, node: Node) -> Access:
        """Keep ordinary indexing first, then prove explicitly mapped storage
        and last a tile whose rows a view folds over several dims."""
        if node in self.mapped_accesses:
            return self.mapped_accesses[node]
        try:
            return self._ordinary_access(node)
        except _NotMine:
            pass
        try:
            return self._mapped_access(node)
        except _NotMine:
            pass
        try:
            return self._row_mapped_access(node)
        except _NotMine:
            return self._gathered_access(node)

    def _gathered_access(self, node: Node) -> Access:
        """A load or store of one or two tile dims whose first reads its
        tensor dim at computed indices (``RowGather``)."""
        from ...language import memory_ops
        from ..indexing_strategy import is_tile_subscript
        from ..indexing_strategy import subscript_tile_info
        from .fx_matcher import _host_tensor_ref

        is_load = _is_call(node, memory_ops.load)
        if not is_load and not _is_call(node, memory_ops.store):
            raise _NotMine
        if len(node.args) < 4 or (is_load and node.args[3] is not None):
            raise _NotMine
        mask = node.args[2] if is_load else node.args[3]
        ref = _host_tensor_ref(node.args[0])
        indices = node.args[1]
        value = node if is_load else node.args[2]
        if (
            ref is None
            or not isinstance(indices, (list, tuple))
            or ref.fake.ndim != len(indices)
            or not isinstance(value, torch.fx.Node)
        ):
            raise _NotMine
        fake = ref.fake
        value_dims = self.shape_axes(value)
        if not 1 <= len(value_dims) <= 2 or any(axis is None for axis in value_dims):
            raise _NotMine
        dims = cast("tuple[Axis, ...]", value_dims)
        if any(axis.kind == AXIS_LEAD or axis.dynamic for axis in dims):
            raise _NotMine
        for axis in dims:
            if axis.kind in (AXIS_ROOT, AXIS_LOOP):
                # (The rows are picked from the tile's index, and which of them
                # exist is read off its extent.)
                self.bound_coordinate_axis(axis.block_id)
        strides = [self.baked_stride(fake, dim) for dim in range(fake.ndim)]
        subscripts: list[Subscript] = []
        dim_strides: list[int] = []
        gathered: tuple[int, Node] | None = None
        for dim, index in enumerate(indices):
            if index == slice(None):
                if len(dim_strides) >= len(dims):
                    raise _NotMine
                axis = dims[len(dim_strides)]
                if (
                    axis.kind != AXIS_RDIM
                    or self.baked_size(fake.shape[dim]) != axis.extent
                ):
                    raise _NotMine
                subscripts.append(Subscript("axis", axis))
                dim_strides.append(strides[dim])
                continue
            if isinstance(index, slice):
                raise _NotMine
            tile = (
                subscript_tile_info(self.env, index)
                if is_tile_subscript(index)
                else None
            )
            val = index.meta.get("val") if isinstance(index, torch.fx.Node) else None
            if (
                tile is not None
                and isinstance(val, torch.Tensor)
                and not self.env.known_equal(tile.offset, 0)
            ):
                # (Rows a constant away from the tile's: picked, like any.)
                tile = None
            if tile is not None and self.canonical(tile.block_id) in (
                *self.root_block_ids,
                *self.loop_blocks,
            ):
                # The whole tile of another axis.
                axis = self.bound_coordinate_axis(tile.block_id)
                if (
                    len(dim_strides) >= len(dims)
                    or axis is not dims[len(dim_strides)]
                    or not self.env.known_equal(tile.offset, 0)
                    or not self.spans_axis(
                        axis, fake.shape[dim], self.static_int(fake.shape[dim])
                    )
                ):
                    raise _NotMine
                subscripts.append(Subscript("axis", axis))
                dim_strides.append(strides[dim])
                continue
            if tile is not None:
                raise _NotMine
            if isinstance(val, torch.Tensor) and val.ndim == 1:
                if (
                    gathered is not None
                    or dim_strides
                    or val.dtype not in (torch.int32, torch.int64)
                    or self.shape_axes(cast("Node", index)) != (dims[0],)
                ):
                    raise _NotMine
                gathered = len(subscripts), cast("Node", index)
                subscripts.append(Subscript("axis", dims[0]))
                dim_strides.append(strides[dim])
                continue
            expr, scalar_loops = self.uniform_expr(index)
            subscripts.append(
                Subscript(
                    "scalar",
                    None,
                    expr,
                    bool(scalar_loops),
                    scalar_loops,
                    end=self.scalar_end(index, fake.shape[dim]),
                )
            )
        if gathered is None or len(dim_strides) != len(dims):
            raise _NotMine
        entry, index_node = gathered
        if (
            is_load
            and len(dims) == 2
            and (dim_strides[1] != 1 or (dim_strides[0] * fake.dtype.itemsize) % 16)
        ):
            # (The rows are read as whole packets.  They are stored as the strides
            # allow: an image's channels element by element.)
            raise _NotMine
        side: list[Access] = []
        seen: set[Node] = set()
        loops: set[int] = set()
        self.gather_recipe(index_node, side, seen, loops)
        if mask is not None:
            if not isinstance(mask, torch.fx.Node):
                raise _NotMine
            mask_axes = self.shape_axes(mask)
            if len(mask_axes) > len(dims) or any(
                axis is not None and (position != 0 or axis is not dims[0])
                for position, axis in enumerate(
                    mask_axes, start=len(dims) - len(mask_axes)
                )
            ):
                # (A mask along the columns would cut a load's packets, and a store's
                # guard is one of its rows.)
                raise _NotMine
            self.gather_recipe(mask, side, seen, loops)
        for access in side:
            loops |= access.loops
        for visited in seen:
            axis = self.tile_index_loads.get(visited)
            if axis is not None and axis.loop >= 0:
                loops.add(axis.loop)
        fixed = not loops
        if self.node_regions[node] >= 0:
            loops.add(self.node_regions[node])
        subscripts[entry] = dataclasses.replace(
            subscripts[entry],
            gather=RowGather(
                index_node, mask, tuple(side), tuple(sorted(loops)), fixed
            ),
        )
        access = Access(
            node=node,
            fake=fake,
            name=ref.name,
            strides=tuple(strides),
            subscripts=tuple(subscripts),
            dims=dims,
            dim_strides=tuple(dim_strides),
            eviction_slot=self.eviction_slots.get(node) if is_load else None,
        )
        self.mapped_accesses[node] = access
        return access

    def gather_recipe(
        self, node: Node, side: list[Access], seen: set[Node], loops: set[int]
    ) -> None:
        """``aux_dag`` of a gather's index or mask, which may also read the
        indices of the loops around it: they join ``loops``."""
        outer, self.gather_loops = self.gather_loops, loops
        try:
            self.aux_dag(node, side, seen)
        finally:
            self.gather_loops = outer

    def merged_view(self, node: Node) -> Node:
        """The only reader of load ``node``: a view that merges its leading
        dims into one and keeps the last (``.flatten(0, 1)``)."""
        users = list(node.users)
        val = node.meta.get("val")
        if len(users) != 1 or not isinstance(val, torch.Tensor) or val.ndim < 3:
            raise _NotMine
        view = users[0]
        if not _is_call(view, torch.ops.aten.view.default) and not _is_call(
            view, torch.ops.aten.reshape.default
        ):
            raise _NotMine
        merged = view.meta.get("val")
        if (
            not isinstance(merged, torch.Tensor)
            or merged.ndim != 2
            or not self.env.known_equal(merged.shape[1], val.shape[-1])
        ):
            raise _NotMine
        return view

    def split_view_source(self, value: object, dtype: torch.dtype) -> Node:
        """The fp32 2-D value a row-mapped store writes: ``value`` is that
        value split along its rows by a view and rounded to the stored
        ``dtype`` (``acc.view([q_block, heads, D]).to(out.dtype)``); the
        store's pack rounds once, as the conversion does."""
        if not isinstance(value, torch.fx.Node):
            raise _NotMine
        node = value
        converted = False
        chain: list[Node] = []
        for _ in range(8):
            if node in self.aliases:
                node = self.aliases[node]
            elif _is_call(node, torch.ops.prims.convert_element_type.default):
                if converted or node.args[1] != dtype or len(node.users) != 1:
                    raise _NotMine
                converted = True
                chain.append(node)
                node = cast("Node", node.args[0])
            elif _is_call(node, torch.ops.aten.view.default) or _is_call(
                node, torch.ops.aten.reshape.default
            ):
                source = node.args[0]
                val = node.meta.get("val")
                if not isinstance(source, torch.fx.Node):
                    raise _NotMine
                inner = source.meta.get("val")
                if (
                    not isinstance(val, torch.Tensor)
                    or not isinstance(inner, torch.Tensor)
                    or val.ndim < 3
                    or inner.ndim != 2
                    or inner.dtype != torch.float32
                    or converted is (dtype == torch.float32)
                    or len(node.users) != 1
                    or not self.env.known_equal(inner.shape[1], val.shape[-1])
                ):
                    raise _NotMine
                self.split_values.update((*chain, node))
                return source
            else:
                raise _NotMine
        raise _NotMine

    def arange_tile_loop(self, node: object) -> int | None:
        """The tile loop over a runtime range whose block size is the
        extent of ``hl.arange(B)`` (None: no such loop).  A value dim of a
        loop's block size is the loop's tile inside its body: Helion masks
        every load and store along it by the loop's range, so element ``k``
        of the last tile exists only where ``tile.begin + k`` lies below
        the range's end.  (A multiple of the block size, ``hl.arange(pages *
        page_size)``, names no tile and takes no mask.)"""
        if not isinstance(node, torch.fx.Node):
            return None
        node = self.resolve(node)
        if not _is_call(node, torch.ops.prims.iota.default) or not node.args:
            return None
        size = node.args[0]
        if not isinstance(size, torch.fx.Node):
            return None
        val = size.meta.get("val")
        if not isinstance(val, torch.SymInt):
            return None
        block_id = self.env.get_block_id(val)
        if block_id is None or self.canonical(block_id) not in self.step_blocks:
            return None
        return self.grid_blocks[self.canonical(block_id)]

    def whole_range(self, loop: int) -> bool:
        """Whether the tile loop ``loop`` over a runtime range is proved to
        run whole tiles alone: from zero to a multiple of its step
        (``analysis.whole_range``).  Its tiles then have no element past
        the range to mask (``Loop.whole_trips``)."""
        known = self.whole_ranges.get(loop)
        if known is None:
            from .analysis.whole_range import WholeRange

            block_id = next(
                block
                for block, index in self.grid_blocks.items()
                if index == loop and block in self.step_blocks
            )
            proof = WholeRange(
                self.resolve,
                (info.symbol() for info in self.env.block_sizes),
                self.guard,
            )
            known = self.step_begins[loop][0] == 0 and proof.whole(
                self.step_end_nodes[loop], self.step_blocks[block_id]
            )
            self.whole_ranges[loop] = known
        return known

    def row_part_index(
        self, index: object
    ) -> tuple[int, sympy.Expr, tuple[int, ...], RowTable | None, int | None]:
        """A one-dim index of a folded tensor dim: ``(extent, base, loops,
        table, tile loop)`` of ``hl.arange(E)``, ``base + hl.arange(E)``
        (``base`` a uniform integer), or such indices read from a one-dim
        integer table (``block_table[base + hl.arange(E)]``, through its
        ``view`` and integer conversion).  The tile loop is the loop over a
        runtime range that masks the index (``arange_tile_loop``)."""
        from ...language import memory_ops
        from .fx_matcher import _host_tensor_ref

        if not isinstance(index, torch.fx.Node):
            raise _NotMine
        node = self.resolve(index)
        val = node.meta.get("val")
        if (
            not isinstance(val, torch.Tensor)
            or val.ndim != 1
            or val.dtype not in (torch.int32, torch.int64)
        ):
            raise _NotMine
        extent = self.static_int(val.shape[0])
        if extent is None or extent < 1:
            raise _NotMine
        if self.arange_extent(node) == extent:
            return extent, sympy.Integer(0), (), None, self.arange_tile_loop(node)
        if (
            _is_call(node, torch.ops.aten.add.Tensor)
            and len(node.args) == 2
            # (``alpha`` scales the second operand.)
            and not node.kwargs
        ):
            for first, second in (node.args, node.args[::-1]):
                if self.arange_extent(first) == extent:
                    base, loops = self.uniform_expr(second)
                    return extent, base, loops, None, self.arange_tile_loop(first)
        table = node
        for _ in range(4):
            if _is_call(table, torch.ops.prims.convert_element_type.default):
                # The lookup reads the table's own integers: a conversion
                # on the way must keep every value (int32 to int64).
                source = self.resolve(cast("Node", table.args[0]))
                narrow = cast("torch.Tensor", source.meta["val"]).dtype
                wide = cast("torch.Tensor", table.meta["val"]).dtype
                if (
                    narrow not in (torch.int32, torch.int64)
                    or wide not in (torch.int32, torch.int64)
                    or wide.itemsize < narrow.itemsize
                ):
                    raise _NotMine
                table = source
            elif (
                _is_call(table, torch.ops.aten.view.default)
                and isinstance(table.args[0], torch.fx.Node)
                and cast("torch.Tensor", table.args[0].meta["val"]).ndim == 1
            ):
                table = self.resolve(cast("Node", table.args[0]))
        if not _is_call(table, memory_ops.load):
            raise _NotMine
        ref = _host_tensor_ref(table.args[0])
        indices = table.args[1]
        if (
            len(table.args) < 4
            # (An ``extra_mask`` of the table load is not decoded: the
            # slots a tile of a loop does not hold are the loop's mask.)
            or table.args[2] is not None
            or table.args[3] is not None
            or ref is None
            or ref.fake.ndim != 1
            or ref.fake.dtype not in (torch.int32, torch.int64)
            or self.baked_stride(ref.fake, 0) != 1
            or not isinstance(indices, (list, tuple))
            or len(indices) != 1
        ):
            raise _NotMine
        inner_extent, base, loops, inner_table, tile_loop = self.row_part_index(
            indices[0]
        )
        if inner_extent != extent or inner_table is not None:
            raise _NotMine
        self.table_loads.add(table)
        # (A table read inside a loop is not dereferenced before that loop
        # runs, whatever its address: ``index_load_loops``.)
        region = self.node_regions.get(table, -1)
        if region >= 0:
            loops = tuple(sorted({*loops, region}))
        return (
            extent,
            base,
            loops,
            RowTable(ref.fake, ref.name, ref.fake.dtype),
            tile_loop,
        )

    def row_limit(
        self,
        mask: object,
        ndim: int,
        parts: Mapping[int, tuple[Node | None, RowPart]],
    ) -> RowLimit:
        """The limit a mask puts on the rows of a folded access:
        ``extra_mask=tokens[:, None, None] < query_end`` drops the rows
        whose token index is at or past the uniform ``query_end``.
        ``parts`` are the folded value dims by position, with their index
        nodes."""
        from ...language import view_ops

        if not isinstance(mask, torch.fx.Node):
            raise _NotMine
        node = self.resolve(mask)
        if (
            not (
                _is_call(node, torch.ops.aten.lt.Tensor)
                or _is_call(node, torch.ops.aten.lt.Scalar)
            )
            or len(node.args) != 2
            or not isinstance(node.args[0], torch.fx.Node)
        ):
            raise _NotMine
        limit, limit_loops = self.uniform_expr(node.args[1])
        if limit_loops:
            raise _NotMine
        index = self.resolve(node.args[0])
        position = 0
        if _is_call(index, view_ops.subscript):
            subscript = index.args[1]
            if (
                not isinstance(subscript, (list, tuple))
                or len(subscript) != ndim
                or subscript.count(slice(None)) != 1
                or subscript.count(None) != ndim - 1
            ):
                raise _NotMine
            position = list(subscript).index(slice(None))
            index = self.resolve(cast("Node", index.args[0]))
        elif ndim != 1:
            raise _NotMine
        if position not in parts:
            raise _NotMine
        source, part = parts[position]
        if (
            source is None
            or self.resolve(source) is not index
            or part.table
            # The rows below a limit on the first part are a prefix of the
            # tile, which the staging, the limit pass and the warps'
            # liveness rely on; a part that wraps (heads < 2 of four a
            # token) would keep rows 0, 1, 4, 5, ...
            or part.wraps
        ):
            raise _NotMine
        return RowLimit(part.divisor, part.base, limit)

    def zero_filled_rows(self, view: Node, rows: int) -> RowLimit | None:
        """The row limit of a load whose merged view is read only through
        ``torch.where(positions[:, None] < limit, view, zeros)`` with
        ``positions`` a uniform base plus ``hl.arange(rows)``: the rows at
        or past ``limit`` read as zero, which the staging does itself (the
        ``where`` then aliases the view).  The limit names the loops its
        base and its bound vary in (a bound looked up in a table declared
        in a loop names no loop symbol): the tile is staged inside them.
        None: the view is read as it is."""
        from ...language import view_ops

        users = list(view.users)
        if len(users) != 1 or not _is_call(users[0], torch.ops.aten.where.self):
            return None
        where = users[0]
        condition, kept, fill = where.args
        if (
            kept is not view
            or not isinstance(condition, torch.fx.Node)
            or not isinstance(fill, torch.fx.Node)
            or not _is_zero_fill(self.resolve(fill))
        ):
            return None
        node = self.resolve(condition)
        if (
            not (
                _is_call(node, torch.ops.aten.lt.Tensor)
                or _is_call(node, torch.ops.aten.lt.Scalar)
            )
            or len(node.args) != 2
            or not isinstance(node.args[0], torch.fx.Node)
        ):
            return None
        index = self.resolve(node.args[0])
        if (
            not _is_call(index, view_ops.subscript)
            or index.args[1] != [slice(None), None]
            or not isinstance(index.args[0], torch.fx.Node)
        ):
            return None
        try:
            extent, base, loops, table, tile_loop = self.row_part_index(index.args[0])
            limit, limit_loops = self.uniform_expr(node.args[1])
        except _NotMine:
            return None
        if extent != rows or table is not None or tile_loop is not None:
            return None
        self.aliases[where] = view
        return RowLimit(1, base, limit, tuple(sorted({*loops, *limit_loops})))

    def _row_mapped_access(self, node: Node) -> Access:
        """A load whose only reader merges its leading dims into the rows
        of a 2-D tile, or the store of a 2-D fragment a view splits along
        its rows (``RowMap``); ``_NotMine`` for anything else."""
        from ...language import memory_ops
        from ..indexing_strategy import is_tile_subscript
        from ..indexing_strategy import subscript_tile_info
        from .fx_matcher import _host_tensor_ref

        is_load = _is_call(node, memory_ops.load)
        if not is_load and not _is_call(node, memory_ops.store):
            raise _NotMine
        if len(node.args) < 4 or (is_load and node.args[3] is not None):
            raise _NotMine
        mask = node.args[2] if is_load else node.args[3]
        ref = _host_tensor_ref(node.args[0])
        indices = node.args[1]
        if (
            ref is None
            or not isinstance(indices, (list, tuple))
            or ref.fake.ndim != len(indices)
        ):
            raise _NotMine
        fake = ref.fake
        view: Node | None = None
        if is_load:
            view = self.merged_view(node)
            shape = cast("torch.Tensor", view.meta["val"]).shape
        else:
            source = self.split_view_source(node.args[2], fake.dtype)
            shape = cast("torch.Tensor", source.meta["val"]).shape
        rows, cols = self.axis_of_size(shape[0]), self.axis_of_size(shape[1])
        if (
            rows is None
            or cols is None
            or rows is cols
            or rows.kind != AXIS_RDIM
            or cols.kind != AXIS_RDIM
        ):
            raise _NotMine
        strides = [self.baked_stride(fake, dim) for dim in range(fake.ndim)]
        # The value dims: every subscript but the uniform scalars.
        value_dims: list[int] = []
        scalars: dict[int, Subscript] = {}
        tiles: dict[int, Axis] = {}
        for dim, index in enumerate(indices):
            if index == slice(None):
                value_dims.append(dim)
                continue
            if isinstance(index, slice):
                raise _NotMine
            val = index.meta.get("val") if isinstance(index, torch.fx.Node) else None
            if isinstance(val, torch.Tensor) and val.ndim == 1:
                value_dims.append(dim)
                continue
            # (A scalar of a tile -- its begin, its end, its id -- names
            # the tile's block as well, and is an entry of one element.)
            tile = (
                subscript_tile_info(self.env, index)
                if is_tile_subscript(index)
                else None
            )
            if is_tile_subscript(index) and (
                tile is None or self.canonical(tile.block_id) not in self.root_block_ids
            ):
                # The tile of a loop inside the kernel: its index is no
                # launch-uniform scalar (``uniform_expr`` would read its
                # block size), and the folded rows have no place for it.
                raise _NotMine
            if tile is not None:
                # A leading group tile: the CTA's own coordinates along it.
                axis = self.axis_of_block(tile.block_id)
                if (
                    axis.kind != AXIS_LEAD
                    or not self.env.known_equal(tile.offset, 0)
                    or self.static_int(fake.shape[dim]) != axis.extent
                ):
                    raise _NotMine
                tiles[dim] = axis
                value_dims.append(dim)
                continue
            expr, scalar_loops = self.uniform_expr(index)
            scalars[dim] = Subscript(
                "scalar",
                None,
                expr,
                bool(scalar_loops),
                scalar_loops,
                end=self.scalar_end(index, fake.shape[dim]),
            )
        if len(value_dims) < 3:
            raise _NotMine
        cols_dim = value_dims[-1]
        cols_index = indices[cols_dim]
        if (
            strides[cols_dim] != 1
            or self.baked_size(fake.shape[cols_dim]) != cols.extent
            or (
                cols_index != slice(None)
                and self.arange_extent(cols_index) != cols.extent
            )
        ):
            # (The tile's columns are the whole contiguous dim.)
            raise _NotMine
        loops: set[int] = set()
        # An access declared in a loop is staged inside it, also at an
        # address that no iteration changes (``table[base + hl.arange(4)]``
        # for a uniform ``base``): the loop may run no iteration, and the
        # kernel then reads neither the tile nor the table slots that name
        # its rows.  A symbolic address keeps its declaring region, as a
        # scalar's does.
        region = self.node_regions.get(node, -1)
        if region >= 0:
            loops.add(region)
        decoded: list[
            tuple[int, Node | None, int, sympy.Expr, RowTable | None, bool]
        ] = []
        # Part position -> the loop over a runtime range whose tile the
        # part's index is (``arange_tile_loop``).
        tile_loops: dict[int, int] = {}
        for dim in value_dims[:-1]:
            index = indices[dim]
            if dim in tiles:
                # (A leading tile of one element where the kernel fixes none.)
                decoded.append(
                    (dim, None, tiles[dim].size or 1, sympy.S.Zero, None, False)
                )
            elif index == slice(None):
                extent = self.baked_size(fake.shape[dim])
                if extent < 1:
                    raise _NotMine
                decoded.append((dim, None, extent, sympy.S.Zero, None, False))
            else:
                extent, base, part_loops, table, tile_loop = self.row_part_index(index)
                loops.update(part_loops)
                if tile_loop is not None:
                    tile_loops[len(decoded)] = tile_loop
                part_node = self.resolve(cast("Node", index))
                count = cast("torch.Tensor", part_node.meta["val"]).shape[0]
                flex = self.block_size_multiple(count) is not None
                decoded.append((dim, cast("Node", index), extent, base, table, flex))
        total = 1
        for _dim, _index, extent, _base, _table, _flex in decoded:
            total *= extent
        if total != rows.extent:
            raise _NotMine
        parts: list[RowPart] = []
        by_position: dict[int, tuple[Node | None, RowPart]] = {}
        divisor = total
        for position, (dim, index, extent, base, table, flex) in enumerate(decoded):
            divisor //= extent
            if (strides[dim] * fake.dtype.itemsize) % 16:
                # (The staged packets are 16 bytes: whole packets per row.)
                raise _NotMine
            part = RowPart(
                dim,
                strides[dim],
                divisor,
                extent,
                base,
                table,
                tiles.get(dim),
                wraps=position > 0,
                flex=flex,
            )
            parts.append(part)
            by_position[position] = (index, part)
        limits: list[RowLimit] = []
        if mask is not None:
            limits.append(self.row_limit(mask, len(value_dims), by_position))
        if view is not None:
            zero_fill = self.zero_filled_rows(view, rows.extent)
            if zero_fill is not None:
                limits.append(zero_fill)
        for position, tile_loop in tile_loops.items():
            # The part's index is a tile of loop ``tile_loop``: the access
            # is staged inside it.  Its last trip may end past the range,
            # and the elements there do not exist (``arange_tile_loop``):
            # the tile's rows behind them are rows a limit drops, and no
            # table slot is read for them -- unless the range is proved to
            # hold whole tiles alone.
            part = parts[position]
            if self.node_regions.get(node) != tile_loop or part.wraps:
                # (The mask is the loop body's; the rows below a limit are
                # a prefix of the tile, ``row_limit``.)
                raise _NotMine
            loops.add(tile_loop)
            if self.whole_range(tile_loop):
                continue
            block_id = next(
                block
                for block, loop in self.grid_blocks.items()
                if loop == tile_loop and block in self.step_blocks
            )
            begin, begin_loops = self.step_begins[tile_loop]
            end, end_loops = self.step_ends[tile_loop]
            ordinal = self.loop_symbols.setdefault(
                tile_loop,
                sympy.Symbol(
                    f"_mma_dag_loop_{tile_loop}", integer=True, nonnegative=True
                ),
            )
            limits.append(
                RowLimit(
                    part.divisor,
                    sympy.Add(begin, sympy.Mul(ordinal, self.step_blocks[block_id])),
                    end,
                    tuple(sorted({*begin_loops, *end_loops, tile_loop})),
                    position,
                )
            )
        for limit in limits:
            loops.update(limit.loops)
        if limits and any(
            part.table is not None and part.table.dtype != torch.int32 for part in parts
        ):
            # A row past a limit reads no slot of the table (the slot may
            # lie past it): the predicated read the emitters have is of
            # int32.
            raise _NotMine
        for limit in limits:
            for expr in (limit.base, limit.limit):
                for symbol in expr.free_symbols:
                    loop = next(
                        (
                            index
                            for index, known in self.loop_symbols.items()
                            if known == symbol
                        ),
                        None,
                    )
                    if loop is not None:
                        loops.add(loop)
        subscripts: list[Subscript] = []
        for dim in range(fake.ndim):
            if dim == cols_dim:
                subscripts.append(Subscript("axis", cols))
            elif dim in scalars:
                subscripts.append(scalars[dim])
            else:
                subscripts.append(Subscript("scalar", None, sympy.S.Zero))
        access = Access(
            node=node,
            fake=fake,
            name=ref.name,
            strides=tuple(strides),
            subscripts=tuple(subscripts),
            dims=(rows, cols),
            dim_strides=(0, 1),
            eviction_slot=self.eviction_slots.get(node) if is_load else None,
            row_map=RowMap(tuple(parts), tuple(limits), tuple(sorted(loops))),
        )
        self.mapped_accesses[node] = access
        self.mapped_rows = True
        if view is not None:
            # The merged view is the tile.
            self.aliases[view] = node
        return access

    def _mapped_access(self, node: Node) -> Access:
        from ...language import memory_ops
        from .analysis.separable_index_map import prove_separable_index_map
        from .fx_matcher import _host_tensor_ref

        is_load = _is_call(node, memory_ops.load)
        if not is_load and not _is_call(node, memory_ops.store):
            raise _NotMine
        if len(node.args) < 4 or (is_load and node.args[3] is not None):
            raise _NotMine
        mask = node.args[2] if is_load else node.args[3]
        ref = _host_tensor_ref(node.args[0])
        indices = node.args[1]
        if (
            ref is None
            or ref.fake.ndim != 1
            # (Not ``stride() != (1,)``: comparing a stride a launch chooses
            # would guard it to one for every later lowering of the kernel.)
            or self.env.known_stride(ref.fake, 0) != 1
            or mask is not None
            or not isinstance(indices, (tuple, list))
            or len(indices) != 1
            or not isinstance(indices[0], torch.fx.Node)
        ):
            raise _NotMine
        extent = _static_int(ref.fake.shape[0])
        mapped = (
            prove_separable_index_map(self, indices[0], extent)
            if extent is not None
            else None
        )
        if mapped is None:
            raise _NotMine
        access = Access(
            node=node,
            fake=ref.fake,
            name=ref.name,
            strides=(1,),
            subscripts=(),
            dims=tuple(part.axis for part in mapped.axes),
            eviction_slot=self.eviction_slots.get(node) if is_load else None,
            index_map=mapped,
        )
        self.mapped_accesses[node] = access
        return access

    def scalar_end(self, index: object, size: int | torch.SymInt) -> sympy.Expr | None:
        """The size of its dim, for a scalar subscript entry ``index`` that
        counts from the dim's end where it is negative (``Subscript.end``);
        None for an entry that cannot be negative.

        A Python int in a subscript counts from the end, and so does a
        symbolic one: an int argument, a host statement's arithmetic on one,
        the coordinate of a loop that may start below zero.  The generic
        lowering gives such an entry a select
        (``scalar_index_from_the_end``); this one addressed the tile ahead
        of the tensor, for a negative literal too.  The symbolic entries
        that get the select are the generic lowering's
        (``scalar_index_may_be_negative``), but for one that the ranges of
        its grid loops prove non-negative (``grid_entry_is_nonnegative``):
        the reversed index ``n - 1 - i`` of ``hl.grid(n)`` keeps its code.
        An element that the body loads keeps its value, as an index
        tensor's elements do (``KNOWN_GAPS.md``,
        ``index-tensor-out-of-bounds``)."""
        from ..indexing_strategy import scalar_index_may_be_negative

        val = index.meta.get("val") if isinstance(index, torch.fx.Node) else index
        if isinstance(val, torch.SymInt):
            if not scalar_index_may_be_negative(val) or self.grid_entry_is_nonnegative(
                val
            ):
                return None
        elif not isinstance(val, int) or val >= 0:
            return None
        static = self.static_int(size)
        if static is not None:
            return sympy.Integer(static)
        if not isinstance(size, torch.SymInt):
            raise _NotMine
        end, loops = self.uniform_sym(size._sympy_())
        if loops:
            raise _NotMine
        return end

    def grid_entry_is_nonnegative(self, val: torch.SymInt) -> bool:
        """Whether the scalar entry ``val`` is an expression of ``hl.grid``
        indices alone that is non-negative over the loops' whole ranges.

        A grid loop with a static begin, a step of one and a static count
        walks ``[begin, begin + count)``, which bounds the entry from both
        sides; the generic lowering's sign rule knows where a loop starts
        and not where it ends.  Any other symbol (an int argument, a tile's
        coordinate, a loop whose bounds are not static) leaves the entry
        unproven."""
        from torch.utils._sympy.value_ranges import ValueRanges
        from torch.utils._sympy.value_ranges import bound_sympy

        from ..host_function import HostFunction
        from ..variable_origin import GridOrigin

        expr = cast("sympy.Expr", val._sympy_())
        origins = HostFunction.current().expr_to_origin
        ranges: dict[sympy.Symbol, ValueRanges] = {}
        for symbol in expr.free_symbols:
            info = origins.get(cast("sympy.Symbol", symbol))
            if info is None or type(info.origin) is not GridOrigin:
                return False
            block_id = info.origin.block_id
            starts = self.env.loop_starts.get(block_id)
            count = self.static_int(self.env.block_sizes[block_id].size)
            if (
                not starts
                or count is None
                or count < 1
                or any(type(begin) is not int or step != 1 for begin, step in starts)
            ):
                return False
            begins = [cast("int", begin) for begin, _step in starts]
            ranges[cast("sympy.Symbol", symbol)] = ValueRanges(
                min(begins), max(begins) + count - 1
            )
        if not ranges:
            return False
        return bool(bound_sympy(expr, ranges).lower >= 0)

    def _ordinary_access(self, node: Node) -> Access:
        """Decode a load / store site; ``_NotMine`` for unsupported indexing."""
        from ...language import memory_ops
        from ..indexing_strategy import is_tile_subscript
        from ..indexing_strategy import subscript_tile_info
        from .fx_matcher import _host_tensor_ref

        is_load = _is_call(node, memory_ops.load)
        if not is_load and not _is_call(node, memory_ops.store):
            raise _NotMine
        if len(node.args) < 4:
            raise _NotMine
        if is_load and node.args[3] is not None:
            raise _NotMine
        mask = node.args[2] if is_load else node.args[3]
        ref = _host_tensor_ref(node.args[0])
        indices = node.args[1]
        if ref is None or not isinstance(indices, (list, tuple)):
            raise _NotMine
        fake = ref.fake
        if fake.ndim != len(indices):
            raise _NotMine
        strides = [self.baked_stride(fake, dim) for dim in range(fake.ndim)]
        value = node.meta.get("val") if is_load else node.args[2]
        value_fake = (
            value.meta.get("val") if isinstance(value, torch.fx.Node) else value
        )
        if not isinstance(value_fake, torch.Tensor):
            raise _NotMine
        value_sizes = list(value_fake.shape)
        limits = self.window_limits(mask, value_fake.ndim) if mask is not None else {}
        subscripts: list[Subscript] = []
        dims: list[Axis] = []
        dim_strides: list[int] = []
        for dim, index in enumerate(indices):
            extent = self.static_int(fake.shape[dim])
            grouped = (
                self.grouped_index(index, value_sizes[0], extent)
                if is_load and value_sizes
                else None
            )
            if grouped is not None:
                axis, divisor = grouped
                value_sizes.pop(0)
                subscripts.append(Subscript("axis", axis, divisor=divisor))
                dims.append(axis)
                dim_strides.append(strides[dim])
                continue
            window = None if index == slice(None) else self.window_index(index)
            if index == slice(None) or window is not None:
                if not value_sizes:
                    raise _NotMine
                size = value_sizes.pop(0)
                block_id = self.env.resolve_block_id(size)
                if block_id is None:
                    raise _NotMine
                axis = self.axis_of_block(block_id)
                if axis.kind != AXIS_RDIM:
                    raise _NotMine
                if window is None or window[1] is None:
                    # ``:`` or ``hl.arange(E)`` over the whole dim.
                    if axis.extent != extent or (
                        window is not None and window[0] != extent
                    ):
                        raise _NotMine
                    subscripts.append(Subscript("axis", axis))
                else:
                    # A window of the axis' rows at a runtime offset: its
                    # mask names the limit.  (Which dims may window, and at
                    # what stride, is judged over the finished access.)
                    iota, offset = window
                    assert offset is not None
                    limit = limits.pop(len(dims), None)
                    if (
                        limit is None
                        or limit[0] != iota
                        or axis.extent != iota
                        or extent is None
                    ):
                        raise _NotMine
                    subscripts.append(
                        Subscript("axis", axis, window=Window(offset, limit[1], extent))
                    )
                dims.append(axis)
                dim_strides.append(strides[dim])
                continue
            if isinstance(index, slice):
                raise _NotMine
            tile = (
                subscript_tile_info(self.env, index)
                if is_tile_subscript(index)
                else None
            )
            if tile is not None and self.canonical(tile.block_id) in self.step_blocks:
                # (The tile of a loop over a runtime range has no axis.)
                raise _NotMine
            tile_blocks = [*self.root_block_ids, *self.loop_blocks]
            if tile is not None and self.canonical(tile.block_id) in tile_blocks:
                if not value_sizes:
                    raise _NotMine
                # Both a bare tile and tile.index + offset require the tile's
                # own coordinates to be bounded by its declared extent.
                axis = self.bound_coordinate_axis(tile.block_id)
                size = value_sizes.pop(0)
                size_block = self.env.resolve_block_id(size)
                if size_block is None or self.canonical(size_block) != axis.block_id:
                    raise _NotMine
                offset = None
                if not self.env.known_equal(tile.offset, 0):
                    offset = self.tile_offset(
                        tile.offset, axis, extent, strides[dim], fake.dtype.itemsize
                    )
                elif not self.spans_axis(axis, fake.shape[dim], extent):
                    raise _NotMine
                subscripts.append(Subscript("axis", axis, offset=offset))
                dims.append(axis)
                dim_strides.append(strides[dim])
                continue
            expr, loops = self.uniform_expr(index)
            subscripts.append(
                Subscript(
                    "scalar",
                    None,
                    expr,
                    bool(loops),
                    loops,
                    end=self.scalar_end(index, fake.shape[dim]),
                )
            )
        if value_sizes or limits:
            # (A mask over a dim that is not a window is not mine.)
            raise _NotMine
        access = Access(
            node=node,
            fake=fake,
            name=ref.name,
            strides=tuple(strides),
            subscripts=tuple(subscripts),
            dims=tuple(dims),
            dim_strides=tuple(dim_strides),
            eviction_slot=self.eviction_slots.get(node) if is_load else None,
        )
        if access.grouped and len(access.tile_dims) != 2:
            # Vector auxiliaries have separate ring, alias, and iteration-ahead
            # table protocols. Grouped addressing is currently proved only
            # for the per-element 2D operand recipe.
            raise _NotMine
        if len(access.tile_dims) == 2:
            # A tile's window is its first tile dim (the rows) at a 16-byte
            # multiple of a row stride: the emitter moves the tile's
            # packets and pairs by whole rows and predicates them per row
            # (``row_exists``, ``bounds`` at a pair's first element), so a
            # window on the contiguous dim or on the second tile dim would
            # misalign the packets and guard the wrong elements.  (A
            # vector's window may be at any stride: its elements move one
            # by one under per-element predicates.)
            for position, _window in access.windows:
                if position != access.tile_positions[0]:
                    raise _NotMine
                if (access.dim_strides[position] * fake.dtype.itemsize) % 16:
                    raise _NotMine
        return access

    def baked_size(self, size: object) -> int:
        """A tensor dim's size the program bakes in: its static value, or
        for a runtime input size this binding's value, which ``match`` keys
        the binding by (``_NotMine`` for a size reading anything else)."""
        from ..host_function import HostFunction
        from ..variable_origin import TensorSizeOrigin

        static = self.static_int(size)
        if static is not None:
            return static
        if not isinstance(size, torch.SymInt):
            raise _NotMine
        expr = self.env.specialize_expr(self.env.shape_env.replace(size._sympy_()))
        origins = HostFunction.current().expr_to_origin
        for symbol in expr.free_symbols:
            info = origins.get(cast("sympy.Symbol", symbol))
            if info is None or not isinstance(info.origin, TensorSizeOrigin):
                raise _NotMine
        self.unkeyed_sizes.update(
            cast("sympy.Symbol", symbol) for symbol in expr.free_symbols
        )
        return self.env.size_hint(size)

    def baked_stride(self, fake: torch.Tensor, dim: int) -> int:
        """The element stride of dim ``dim`` of ``fake`` the program bakes
        into its addresses (``_NotMine`` for a stride no trace literal
        names)."""
        known = self.env.known_stride(fake, dim)
        stride = fake.stride(dim)
        static = self.static_int(stride)
        if static is None:
            # A dynamic-shape kernel's stride the kernel specializes
            # (``hl.specialize(x.stride(d))``), or one its wrapper fixes.
            static = known
        if static is None and isinstance(stride, torch.SymInt):
            allocated = self.allocated_stride(fake, dim)
            if allocated is not None:
                return allocated
            # A stride over a runtime size (``key_cache.stride(0)`` under
            # dynamic shapes): this binding's value, which ``match`` keys
            # the binding by.
            static = self.env.size_hint(stride)
            self.hinted_metadata = True
        if static is None:
            raise _NotMine
        if known != static:
            # A trace literal (a contiguous dynamic input's size-derived
            # stride) that only exact input metadata keys (``match``).
            self.unkeyed_strides[id(fake), dim] = (fake, dim)
        return static

    def allocated_stride(self, fake: torch.Tensor, dim: int) -> int | None:
        """The element stride of dim ``dim`` of ``fake`` when ``fake`` has
        the layout of the host code's ``torch.empty_like(x)`` of an input
        ``x`` whose layout the binding keys
        (``CompileEnvironment.empty_like_template``), as
        ``out = torch.empty_like(q)`` of a ``q`` that is a view of a fused
        projection; None for any other tensor, and where the layout is not
        derived (below).

        ``empty_like`` keeps ``x``'s strides where ``x`` is non-overlapping
        and dense (dims of one element aside) and lays the tensor out densely
        in the order of ``x``'s strides otherwise.  With ``x``'s strides
        keyed (``baked_stride``), pairwise distinct and positive, both give
        the dense strides in that order in every dim of more than one
        element, which are this binding's at every launch when no dim inside
        ``dim`` has a runtime size.  Tied or zero strides give no such
        order: ``empty_like`` orders tied dims by their sizes and leaves a
        dim of stride 0 where it is, which no order of the strides alone
        gives.  For those, and for a runtime size inside ``dim``, the answer
        is None: ``baked_stride`` takes the stride's hint, as for any other
        runtime stride, which a binding keeps only where it keys exact input
        metadata (``key_baked_metadata``).  The two can differ in a dim of
        one element, which no address reads past its first element, and in
        a tensor without elements, which no address reads."""
        template = self.env.empty_like_template(fake)
        if (
            template is None
            or self.env.tensor_input_source(template) is None
            or self.env.tensor_has_runtime_layout(template)
        ):
            return None
        strides = [self.baked_stride(template, d) for d in range(template.ndim)]
        if min(strides) <= 0 or len(set(strides)) != len(strides):
            return None
        dense = 1
        for inner in sorted(range(template.ndim), key=strides.__getitem__):
            if inner == dim:
                break
            size = self.static_int(template.size(inner))
            if size is None:
                return None
            dense *= max(size, 1)
        return dense

    def resolve(self, node: Node) -> Node:
        """``node`` through its ``_new_var`` copies, ``_mask_to`` and the
        loop placeholders aliasing a value of the enclosing region."""
        return _resolve(node, self.aliases)

    def vec_sources(self, node: Node, *, stop_at_fragments: bool = False) -> list[Node]:
        """The vector leaves under ``node`` (through pointwise ops, views,
        ``_new_var`` and aliases), in input order, each once."""
        from ...language import memory_ops

        result: list[Node] = []
        seen: set[Node] = set()

        def visit(current: Node) -> None:
            current = self.resolve(current)
            if current in seen:
                return
            seen.add(current)
            if stop_at_fragments and self.is_frag_leaf(current):
                return
            if current in self.vec_leaves:
                result.append(current)
                return
            if current.op != "call_function" or _is_call(current, memory_ops.load):
                return
            if (
                added_dims(current) is not None
                or _is_call(current, torch.ops.aten.expand.default)
                or _is_pointwise(current)
            ):
                for inp in _node_inputs(current):
                    visit(inp)

        visit(node)
        return result

    def users_of(self, node: Node) -> list[Node]:
        """``node.users`` with loop boundaries crossed: a value passed to a
        ``_for_loop`` continues at the body placeholder(s) it binds."""
        from ...language import _tracing_ops

        result: list[Node] = []
        for user in node.users:
            if _is_call(user, _tracing_ops._for_loop) and user in self.loop_calls:
                build = self.loop_builds[self.loop_calls[user]]
                result.extend(
                    placeholder
                    for placeholder, arg in zip(
                        build.placeholders, build.args, strict=True
                    )
                    if arg is node
                )
            else:
                result.append(user)
        return result

    def feeds_dot_operand(self, node: Node) -> bool:
        """Whether a pointwise/view chain feeds a dot in a matched region.

        ``users_of`` crosses only loops already matched in program order.
        Other register consumers evaluate vector side inputs in place.
        """
        from ...language import _tracing_ops

        pending = [node]
        seen: set[Node] = set()
        while pending:
            current = pending.pop()
            for user in self.users_of(current):
                if _is_dot(user):
                    if current in _dot_operands(user):
                        return True
                    continue
                if user in seen:
                    continue
                seen.add(user)
                if (
                    _is_pointwise(user)
                    or _is_swap_permute(user)
                    or added_dims(user) is not None
                    or _is_call(user, torch.ops.aten.expand.default)
                    or _is_call(user, _tracing_ops._new_var)
                    or _is_call(user, _tracing_ops._mask_to)
                ):
                    pending.append(user)
        return False

    def has_source(self, node: Node, memo: dict[Node, bool]) -> bool:
        """Whether a 2-D tile load or a fragment lies under ``node``."""
        from ...language import memory_ops

        if node in memo:
            return memo[node]
        resolved = self.resolve(node)
        if self.is_frag_leaf(resolved):
            result = True
        elif resolved in self.vec_leaves:
            # A vector of the program is a side input of a value (one
            # register per row / column), never its 2-D source.
            result = False
        elif resolved in self.table_loads or resolved in self.reduction_loads:
            # (An index table or a scalar recipe's vector: no tile.)
            result = False
        elif isinstance(resolved.meta.get("val"), (int, torch.SymInt)):
            # A size (``qt.shape[0]`` as the extent of an ``hl.arange``)
            # reads no element of the tile it is the size of.
            result = False
        elif _is_call(resolved, memory_ops.load):
            result = False
            if _tile_index_position(resolved) is None:
                access = self.access(resolved)
                result = len(access.tile_dims) == 2 and not access.grouped
        elif resolved.op != "call_function":
            result = False
        else:
            result = any(self.has_source(inp, memo) for inp in _node_inputs(resolved))
        memo[node] = result
        return result

    def aux_dag(
        self,
        node: Node,
        aux: list[Access],
        seen: set[Node],
        vecs: list[Node] | None = None,
    ) -> None:
        """Admit a value with no 2-D source: loads of at most one tile dim,
        symnodes, iota, scalar tensors, broadcasts, permutes, pointwise --
        and, where the caller passes ``vecs``, the program's vectors (a
        reduction of a fragment, a vector carry or op: ``dgc_pos + is_last *
        dgc_last[:, None, :]`` reads the column sum of its own fragment),
        collected there; a value evaluated per tile element rather than per
        fragment register (an operand pass) cannot read one."""
        from ...language import _tracing_ops
        from ...language import creation_ops
        from ...language import memory_ops

        if node in seen:
            return
        seen.add(node)
        if node in self.aliases:
            self.aux_dag(self.aliases[node], aux, seen, vecs)
            return
        if node in self.vec_leaves:
            if vecs is None:
                raise _NotMine
            if node not in vecs:
                vecs.append(node)
            val = node.meta.get("val")
            if isinstance(val, torch.Tensor) and val.ndim == 2:
                # A keepdim vector varies along its original tile dimension,
                # even with one configured lane. Find the inserted singleton
                # without resolving configured tile sizes.
                sizes = [_static_int(size) for size in val.shape]
                if sizes.count(1) == 1:
                    self.note_vec_position(node, 1 - sizes.index(1))
            return
        if node.op != "call_function":
            raise _NotMine
        if node in self.scalar_reductions:
            # (A uniform scalar the CTA computes once at entry.)
            self.uniform_value(node)
            return
        if isinstance(node.meta.get("val"), torch.SymInt):
            expr, loops = self.uniform_expr(node, root_coordinates=True)
            if loops and vecs is None:
                # Operand passes can run ahead of the iteration they feed.
                # Admit composed loop indices through the fragment recipe
                # callers that provide a vector dependency list, and for the
                # rows a gather picks, whose recipe is evaluated at the
                # iteration it is issued for (``_GatherEvaluator``).
                if self.gather_loops is None:
                    raise _NotMine
                self.gather_loops.update(loops)
            self.aux_indices[node] = expr
            return
        if _is_call(node, torch.ops.aten.expand.default):
            # ``broadcast_to``: the output dims are the input's or size one.
            self.shape_axes(node)
            self.aux_dag(cast("Node", node.args[0]), aux, seen, vecs)
            return
        position = _tile_index_position(node)
        if position is not None:
            # A root / loop tile's global indices: the CTA's (iteration's)
            # base plus the coordinate (``hl.arange`` relabels the same way).
            axis = self.shape_axes(node)[position]
            val = node.meta.get("val")
            source = node.args[0]
            if (
                axis is None
                or axis.kind not in (AXIS_ROOT, AXIS_LOOP)
                or (
                    isinstance(source, torch.fx.Node)
                    and isinstance(source.meta.get("val"), torch.Tensor)
                    and self.shape_axes(source) != (axis,)
                )
                or not isinstance(val, torch.Tensor)
                or val.dtype not in (torch.int32, torch.int64)
            ):
                raise _NotMine
            self.tile_index_loads[node] = axis
            return
        if _is_call(node, memory_ops.load):
            # (A uniform integer scalar -- a window's limit compared with
            # ``hl.arange`` -- is read once per CTA, whatever its width.)
            access = self.scalar_load_access(node) or self.access(node)
            if access.node not in self.scalar_loads and (
                (len(access.tile_dims) > 1 and not access.grouped)
                or (
                    access.dtype not in _SIDE_DTYPES
                    and not (
                        access.grouped and access.dtype in (torch.int8, torch.uint8)
                    )
                )
            ):
                raise _NotMine
            aux.append(access)
            return
        if _is_call(node, _tracing_ops._get_symnode):
            if not isinstance(node.meta.get("val"), (torch.SymInt, torch.SymFloat)):
                raise _NotMine
            return
        if _is_call(node, torch.ops.prims.iota.default):
            if (
                len(node.args) != 1
                or node.kwargs.get("start", 0) != 0
                or node.kwargs.get("step", 1) != 1
            ):
                raise _NotMine
            self.shape_axes(node)
            return
        if _is_call(node, torch.ops.aten.scalar_tensor.default):
            fill = node.args[0]
            if isinstance(fill, torch.fx.Node):
                # (A number the kernel was called with, or a size.)
                self.aux_dag(fill, aux, seen, vecs)
            elif not isinstance(fill, (int, float)):
                raise _NotMine
            return
        if _is_call(node, torch.ops.aten.full.default):
            # ``torch.zeros_like(v)``: a constant at every coordinate.
            if len(node.args) < 2 or type(node.args[1]) not in (int, float):
                raise _NotMine
            self.shape_axes(node)
            return
        if _is_call(node, creation_ops.full):
            # ``hl.zeros`` / ``hl.full`` read beside a fragment (the zero
            # seed an ``acc += 2 * g * s`` adds its first term to, the
            # ``-inf`` a ``where(mask, acc, ...)`` selects): a uniform
            # floating constant, rendered as a literal (non-finite values
            # as ``float(...)`` calls).
            if (
                len(node.args) < 3
                or type(node.args[1]) not in (int, float)
                or node.args[2] not in _AUX_DTYPES
            ):
                raise _NotMine
            self.shape_axes(node)
            return
        if _is_call(node, _tracing_ops._new_var) or _is_call(
            node, _tracing_ops._mask_to
        ):
            self.aux_dag(cast("Node", node.args[0]), aux, seen, vecs)
            return
        repeat = self.repeat_source(node)
        if repeat is not None:
            # ``x.repeat_interleave(G)``: element ``r`` is ``x[r // G]`` (the
            # query position of each row of a folded tile).
            self.shape_axes(node)
            self.repeats[node] = repeat
            self.aux_dag(repeat[0], aux, seen, vecs)
            return
        index = added_dims(node)
        if index is not None:
            if any(item is not None and item != slice(None) for item in index):
                raise _NotMine
            self.shape_axes(node)
            inner = self.resolve(cast("Node", node.args[0]))
            if len(index) == 2 and index.count(None) == 1:
                # ``v[:, None]`` / ``v[None, :]``: the vector varies along
                # the dim its ``:`` lands on.
                position = list(index).index(slice(None))
                if inner in self.vec_leaves:
                    self.note_vec_position(inner, position)
                else:
                    # The 1-D loads under the subscripted value (through its
                    # pointwise ops) are read along that dim.
                    for load_node in self.vector_loads(inner):
                        self.aux_positions.setdefault(load_node, set()).add(position)
            self.aux_dag(cast("Node", node.args[0]), aux, seen, vecs)
            return
        if _is_swap_permute(node):
            self.shape_axes(node)
            self.aux_dag(cast("Node", node.args[0]), aux, seen, vecs)
            return
        if _is_pointwise(node):
            self.shape_axes(node)
            for inp in _node_inputs(node):
                self.aux_dag(inp, aux, seen, vecs)
            return
        raise _NotMine

    def trace_source(
        self,
        node: Node,
        vecs: list[Node] | None = None,
        _branch_memo: dict[Node, tuple[Node, bool, tuple[object, ...]]] | None = None,
        *,
        allow_multi_branch: bool = False,
    ) -> tuple[Node, bool, list[Access], tuple[object, ...], bool]:
        """Follow the single 2-D source path under ``node``.

        Returns the source (a 2-D load or a fragment leaf), whether the
        trailing dims were swapped on the way, the aux loads, the chain key
        of the pointwise ops between (for exchange sharing) and whether any
        pointwise op sits between.  ``vecs`` collects the program's vectors
        the side inputs read (``aux_dag``); without it they are not mine.
        """
        from ...language import _tracing_ops
        from ...language import memory_ops
        from .analysis.native_s2f6_operand import match_native_s2f6_operand

        memo: dict[Node, bool] = {}
        aux: list[Access] = []
        seen: set[Node] = set()
        chain: list[tuple[object, ...]] = []
        swap = False
        pointwise = False
        current = node
        for _ in range(64):
            if _is_call(current, _tracing_ops._new_var) or _is_call(
                current, _tracing_ops._mask_to
            ):
                current = cast("Node", current.args[0])
                continue
            if current in self.aliases:
                current = self.aliases[current]
                continue
            if self.is_frag_leaf(current):
                return current, swap, aux, _chain_key(chain), pointwise
            if _is_call(current, memory_ops.load):
                access = self.access(current)
                if len(access.tile_dims) != 2 or access.grouped:
                    raise _NotMine
                return current, swap, aux, _chain_key(chain), pointwise
            if _is_swap_permute(current):
                swap = not swap
                chain.append(("permute",))
                current = cast("Node", current.args[0])
                continue
            native = match_native_s2f6_operand(current, resolve=self.resolve)
            if native is not None:
                # Only this complete integer/assembly proof may cross the
                # BF16 bitcast. Arbitrary views and inline assembly retain
                # their existing refusal. Addressing, aux lifetime and the
                # complete region closure are still checked below.
                dimensions = self.tile_dims(current)
                if len(dimensions) != 2 or dimensions != self.tile_dims(native.raw):
                    raise _NotMine
                self.aux_dag(native.scale, aux, seen, vecs)
                chain.append(("native_s2f6_bf16", (), (), (native.scale,)))
                pointwise = True
                current = native.raw
                continue
            if not _is_pointwise(current):
                raise _NotMine
            if len(self.tile_dims(current)) != 2:
                raise _NotMine
            pointwise = True
            inputs = _node_inputs(current)
            # One source, however often the op reads it (``c * c``), or a
            # multi-branch pointwise DAG whose branches all resolve to the same
            # single source leaf with identical transpose parity (e.g.
            # ``silu(x) = x / (1 + exp(-x))``).
            sources = list(
                dict.fromkeys(inp for inp in inputs if self.has_source(inp, memo))
            )
            if not sources:
                raise _NotMine
            if len(sources) > 1:
                if not allow_multi_branch:
                    raise _NotMine
                if _branch_memo is None:
                    _branch_memo = {}
                for inp in inputs:
                    if inp not in sources:
                        self.aux_dag(inp, aux, seen, vecs)
                branch_results: list[tuple[Node, bool, tuple[object, ...]]] = []
                for src_inp in sources:
                    if src_inp in _branch_memo:
                        branch_results.append(_branch_memo[src_inp])
                        continue
                    b_leaf, b_swap, b_aux, b_chain, _b_pw = self.trace_source(
                        src_inp, vecs, _branch_memo, allow_multi_branch=True
                    )
                    for a_acc in b_aux:
                        if a_acc.node not in seen:
                            seen.add(a_acc.node)
                            aux.append(a_acc)
                    res_tuple = (b_leaf, b_swap, b_chain)
                    _branch_memo[src_inp] = res_tuple
                    branch_results.append(res_tuple)
                leaf0, swap0, _ = branch_results[0]
                if any(
                    bl is not leaf0 or bs != swap0 for bl, bs, _ in branch_results[1:]
                ):
                    raise _NotMine
                branch_key_map = {
                    src_inp: b_chain
                    for src_inp, (_, _, b_chain) in zip(
                        sources, branch_results, strict=True
                    )
                }
                chain.append(
                    (
                        ("dag", current.target),
                        tuple(
                            ("branch", branch_key_map[arg])
                            if isinstance(arg, torch.fx.Node) and arg in branch_key_map
                            else _chain_arg(arg, current)
                            for arg in current.args
                        ),
                        tuple(sorted((k, repr(v)) for k, v in current.kwargs.items())),
                        tuple(inp for inp in inputs if inp not in branch_key_map),
                    )
                )
                if swap0:
                    chain.append(("permute",))
                return leaf0, swap != swap0, aux, _chain_key(chain), True
            for inp in inputs:
                if inp is not sources[0]:
                    self.aux_dag(inp, aux, seen, vecs)
            # The chain key names the op, where the source sits among its
            # arguments, its non-node arguments and its other inputs.
            chain.append(
                (
                    current.target,
                    tuple(_chain_arg(arg, sources[0]) for arg in current.args),
                    tuple(sorted((k, repr(v)) for k, v in current.kwargs.items())),
                    tuple(inp for inp in inputs if inp is not sources[0]),
                )
            )
            current = sources[0]
        raise _NotMine

    def slot_dims(self, leaf: Node) -> tuple[Axis, Axis]:
        """The (rows, cols) axes of the registers holding fragment ``leaf``
        (a transposed producer holds its FX value's dims swapped)."""
        return self.slots[self.frag_slots[leaf]]

    def register_swap(self, leaf: Node, swap: bool) -> bool:
        """``swap`` (FX permute parity from ``leaf`` to a value) relative to
        the registers of ``leaf``."""
        return swap != (leaf in self.transposed)

    def operand(
        self,
        role: str,
        node: object,
        dot_dims: tuple[Axis, Axis],
        *,
        flip: bool = False,
    ) -> Operand:
        """The operand of role ``role`` read from value ``node``; ``flip``
        says the dot is emitted transposed, so the value's dims are the
        logical operand dims swapped (``dot_dims`` are the logical ones)."""
        if not isinstance(node, torch.fx.Node):
            raise _NotMine
        value = node
        val = value.meta.get("val")
        if not isinstance(val, torch.Tensor) or val.dtype not in _operand_dtypes():
            raise _NotMine
        operand_dims = self.tile_dims(value)
        if len(operand_dims) != 2:
            raise _NotMine
        if flip:
            operand_dims = (operand_dims[1], operand_dims[0])
        # The operand's logical (M, K) / (K, N) must be the dot's axes.
        m_or_n, k = dot_dims
        expected = (m_or_n, k) if role == "a" else (k, m_or_n)
        if operand_dims != expected:
            raise _NotMine
        source, swap, aux, chain, pointwise = self.trace_source(
            value, allow_multi_branch=True
        )
        if self.is_frag_leaf(source):
            source_dims = self.slot_dims(source)
            swap = self.register_swap(source, swap)
            frame = self.region_of.get(source, -1)
        else:
            loaded = self.access(source)
            # (A row-mapped load's value still has the dims its view folds.)
            source_dims = (
                loaded.tile_dims
                if loaded.row_map is not None
                else self.tile_dims(source)
            )
            frame = self.innermost_loop(loaded.loops)
        if len(source_dims) != 2:
            raise _NotMine
        # The operand tile is written once per execution of its frame (the
        # exchange of a fragment's region, a staged or ring tile's loop):
        # the pointwise chain's aux loads must not vary below it.
        if not self.aux_within(aux, frame):
            raise _NotMine
        logical_swap = swap != flip
        if (
            tuple(reversed(source_dims)) if logical_swap else source_dims
        ) != operand_dims:
            raise _NotMine
        k_source_pos = (
            (0 if logical_swap else 1) if role == "a" else (1 if logical_swap else 0)
        )
        # A tf32 B operand whose K runs along the natural tile's rows is
        # stored transposed ([N, K]): ``ldmatrix.trans`` cannot read fp32,
        # and per-lane loads cost 16 per atom and K step.
        transposed_tile = role == "b" and val.dtype == torch.float32
        if self.is_frag_leaf(source):
            if val.dtype == torch.int8:
                # No exchange or shuffle route writes or holds bytes: an int8
                # operand comes from a loaded tile.
                raise _NotMine
            rows, cols = source_dims
            trans = k_source_pos == 0
            transposed_tile = transposed_tile and trans
            if transposed_tile:
                rows, cols = cols, rows
                trans = False
                chain = (*chain, "transposed")
            return Operand(
                role=role,
                kind="frag",
                value=value,
                load=None,
                frag=source,
                pointwise=pointwise,
                swap=swap,
                rows=rows,
                cols=cols,
                trans=trans,
                aux_loads=tuple(aux),
                dims=self.shape_axes(value),
                chain_key=(source, chain),
                flip=flip,
                transposed_tile=transposed_tile,
            )
        access = self.access(source)
        if access.tile_dims != source_dims:
            raise _NotMine
        if pointwise and _exact_round_trip(chain, access.dtype):
            # ``x.float().to(x.dtype)`` leaves every element's bits as
            # loaded: the tile is staged as loaded, no per-element pass.
            pointwise = False
            chain = ()
        if access.index_map is not None:
            column = access.index_map.axes[1]
            if column.divisor != 1 or column.major_stride != 1:
                raise _NotMine
            contiguous = [1]
        else:
            contiguous = [
                position
                for position, stride in enumerate(access.tile_dim_strides)
                if stride == 1
            ]
        if len(contiguous) != 1:
            raise _NotMine
        cols_pos = contiguous[0]
        rows_pos = 1 - cols_pos
        rows, cols = source_dims[rows_pos], source_dims[cols_pos]
        # The tile is staged as loaded, or rewritten per element (a 16-bit
        # tile in place or from an fp32 source, an fp32 operand from a 16-bit
        # source; the in-place pass rewrites 16-bit packets only).
        if not pointwise and access.dtype != val.dtype:
            raise _NotMine
        if pointwise and access.dtype not in (
            *_OPERAND_DTYPES,
            torch.float32,
            torch.int8,
            torch.uint8,
            torch.int32,
        ):
            raise _NotMine
        # An int32 tile reaches an operand only as fp32 (``group_sum.to(
        # float32)``: the int32 convert pass writes fp32 packets).
        if pointwise and access.dtype == torch.int32 and val.dtype != torch.float32:
            raise _NotMine
        if pointwise and access.dtype == val.dtype == torch.float32:
            raise _NotMine
        # Byte packets widen into 16-bit operands only. Both natural and
        # transposed fp32 destinations require a different packet protocol.
        if access.dtype in (torch.int8, torch.uint8) and val.dtype == torch.float32:
            raise _NotMine
        trans = k_source_pos == rows_pos
        # The int32 convert pass writes the natural, K-contiguous tile only.
        if pointwise and access.dtype == torch.int32 and trans:
            raise _NotMine
        # (Only the widen pass scatters into the transposed tile: an
        # unaligned source keeps the natural tile and per-lane B reads.)
        transposed_tile = (
            transposed_tile
            and trans
            and access.dtype != val.dtype
            and async_tile_reason(CompileEnvironment.current(), access, cols_pos)
            is None
        )
        if transposed_tile:
            rows, cols = cols, rows
            trans = False
            chain = (*chain, "transposed")
        result = Operand(
            role=role,
            kind="load",
            value=value,
            load=access,
            frag=None,
            pointwise=pointwise,
            swap=swap,
            rows=rows,
            cols=cols,
            trans=trans,
            aux_loads=tuple(aux),
            dims=self.shape_axes(value),
            chain_key=(source, chain),
            flip=flip,
            rows_pos=rows_pos,
            transposed_tile=transposed_tile,
        )
        if (
            pointwise
            and val.dtype == torch.int8
            and access.dtype in (torch.int8, torch.uint8)
            and not trans
            and not transposed_tile
            and not aux
            and swar_byte_ops(result) is not None
        ):
            result = dataclasses.replace(
                result, register_convert=True, chain_key=(source, ("bytes",))
            )
        if val.dtype == torch.int8 and (
            result.trans
            or result.transposed_tile
            or (
                pointwise
                and not result.register_convert
                and access.dtype != torch.uint8
            )
        ):
            # An int8 operand is read by the byte ldmatrix with K along the
            # tile columns (``ldmatrix.trans`` moves 16-bit pairs), and a
            # computed one is rewritten in registers or by the byte convert
            # pass of a uint8 source: the in-place pass (an int8 source) and
            # the fp32 / 16-bit convert passes write 16-bit packets.
            raise _NotMine
        return result

    def squeeze_lead(self, node: Node) -> Node:
        """A dot operand through the views that touch only its leading
        dims: the ``unsqueeze`` / ``expand`` pair ``torch.matmul`` batches a
        rank-2 operand with (``kt[None].expand(tile_m, -1, -1)`` against a
        ``[tile_m, H, D]`` operand, ``tile_m`` a leading tile of block size
        one) and the ``_mask_to`` / ``_new_var`` wrappers around them.  A
        view that adds or expands anything but a size-one / leading dim
        keeps the operand as it is (``operand`` then declines the tile
        dims)."""
        from ...language import _tracing_ops

        current = node
        peeled = False
        for _ in range(16):
            if _is_call(current, _tracing_ops._new_var) or _is_call(
                current, _tracing_ops._mask_to
            ):
                inner = cast("Node", current.args[0])
            elif _is_call(current, torch.ops.aten.unsqueeze.default) or _is_call(
                current, torch.ops.aten.expand.default
            ):
                inner = cast("Node", current.args[0])
                if not isinstance(inner, torch.fx.Node):
                    return node
                outer_axes, inner_axes = (
                    self.shape_axes(current),
                    self.shape_axes(inner),
                )
                # The two trailing dims are the same axes; every other dim
                # of either value is size one or a leading tile.
                if (
                    len(outer_axes) < 2
                    or len(inner_axes) < 2
                    or outer_axes[-2:] != inner_axes[-2:]
                    or any(
                        axis is not None and axis.kind != AXIS_LEAD
                        for axis in (*outer_axes[:-2], *inner_axes[:-2])
                    )
                ):
                    return node
                peeled = True
            else:
                break
            current = inner
        return current if peeled else node

    def peels_fill(self, node: Node, peeled: Node) -> bool:
        """Whether ``squeeze_lead`` took dot operand ``node`` to ``peeled``
        past a ``_mask_to`` that ``peeled`` may need: the frontend zero-fills
        the batched view, ``_mask_to(exp(a[tile_m, :]).unsqueeze(0).expand(
        [tile_z, -1, -1]), 0)``, and the peeled ``exp(load)`` is 1 where the
        staging zero-fills the load.  A tile loaded as it is needs no fill."""
        from ...language import _tracing_ops
        from ...language import memory_ops

        if _is_call(self.resolve(peeled), memory_ops.load):
            return False
        current = node
        while current is not peeled:
            if _is_call(current, _tracing_ops._mask_to):
                return True
            current = cast("Node", current.args[0])
        return False

    def leaf_consumers(self, leaf: Node) -> list[Node]:
        """The nodes consuming ``leaf``'s value, looked through the
        transparent nodes (``_new_var``, permutes, views, pointwise ops)."""
        from ...language import _tracing_ops

        consumers: list[Node] = []
        seen: set[Node] = set()
        stack = [leaf]
        while stack:
            for user in self.users_of(stack.pop()):
                if user in seen:
                    continue
                seen.add(user)
                if _is_call(user, torch.ops.aten.sym_size.int) or _is_call(
                    user, torch.ops.aten.sym_stride.int
                ):
                    # Shape queries read no data.
                    continue
                if (
                    _is_call(user, _tracing_ops._new_var)
                    or _is_call(user, _tracing_ops._mask_to)
                    or user in self.aliases
                    or _is_swap_permute(user)
                    or added_dims(user) is not None
                    or _is_pointwise(user)
                ):
                    stack.append(user)
                else:
                    consumers.append(user)
        return consumers

    def accumulates_in_place(self, node: Node, leaf: Node, loop: int) -> bool:
        """Whether dot ``node`` may accumulate into ``leaf``'s own registers.

        The dots and stores of a region are emitted in program order and a
        dot's accumulator is materialized right before its MMAs, so every
        other consumer of the leaf must come earlier in program order (it
        has read the registers by then) -- or be a loop-entry snapshot of
        the carry, which the loop body writes before any dot.  A later
        consumer would read the accumulated value: it forces a fresh slot.
        So does a leaf of an enclosing region (or of an earlier loop): the
        next iteration reads its registers again.
        """
        from ...language import memory_ops

        if self.region_of.get(leaf) != loop:
            return False
        order = self.order
        for consumer in self.leaf_consumers(leaf):
            if consumer is node or order[consumer] < order[node]:
                continue
            if (
                loop >= 0
                and _is_call(consumer, memory_ops.store)
                and leaf in self.loop_builds[loop].carry_placeholders
            ):
                continue
            return False
        return True

    def frag_value(
        self, node: object, vecs: list[Node] | None = None
    ) -> tuple[Node, bool, list[Access]]:
        """A pointwise DAG over one fragment leaf: the leaf, whether the
        value is the leaf's registers transposed and the aux loads (the
        vectors read beside them go to ``vecs``, see ``aux_dag``)."""
        if not isinstance(node, torch.fx.Node):
            raise _NotMine
        source, swap, aux, _chain, _pointwise = self.trace_source(node, vecs)
        if not self.is_frag_leaf(source):
            raise _NotMine
        return source, self.register_swap(source, swap), aux

    def check_vecs(self, vecs: Iterable[Node], slot: int, loop: int) -> None:
        """The vectors a value evaluated per register of fragment slot
        ``slot`` in region ``loop`` reads: each is defined in that region or
        an enclosing one (its registers hold the value when the step runs)
        and varies along one of the slot's two dims (a scalar broadcasts),
        so the emitter reads the register of the element's row or column --
        a ``[C, C]`` slot over one axis leaves the dim ambiguous."""
        rows, cols = self.slots[slot]
        for vec in vecs:
            if self.region_of.get(vec, -1) not in (
                loop,
                *self.enclosing_regions(loop),
            ):
                raise _NotMine
            axis = self.vec_slot_list[self.vec_leaves[vec]].axis
            if axis is None:
                continue
            if rows is cols:
                # Over one axis the dim is positional: the one broadcast the
                # vector is read with (``v[:, None]``) names it.
                if axis is not rows or len(self.vec_positions.get(vec, ())) != 1:
                    raise _NotMine
            elif axis not in (rows, cols):
                raise _NotMine

    def note_vec_position(self, vec: Node, position: int) -> None:
        """Record a 2-D dim a vector is read along (``v[:, None]``: 0)."""
        self.vec_positions.setdefault(vec, set()).add(position)

    def vector_loads(self, node: Node) -> list[Node]:
        """The one-dim tile loads under one-dim value ``node`` (through
        pointwise ops over one-dim values), each once."""
        from ...language import memory_ops

        result: list[Node] = []
        seen: set[Node] = set()
        stack = [node]
        while stack:
            current = self.resolve(stack.pop())
            if current in seen:
                continue
            seen.add(current)
            val = current.meta.get("val")
            if not isinstance(val, torch.Tensor) or val.ndim != 1:
                continue
            if _is_call(current, memory_ops.load):
                result.append(current)
                continue
            if current.op == "call_function":
                stack.extend(
                    arg for arg in current.args if isinstance(arg, torch.fx.Node)
                )
        return result

    def sources(
        self, node: Node, leaf: Node | None = None, *, products: bool = False
    ) -> list[Node]:
        """The fragment leaves and 2-D tile loads under ``node`` (through
        pointwise ops, permutes, subscripts and ``_new_var``), in input
        order, each once; ``leaf`` counts as a fragment leaf (a dot not yet
        registered), and with ``products`` every dot does."""
        from ...language import _tracing_ops
        from ...language import memory_ops

        result: list[Node] = []
        seen: set[Node] = set()

        def visit(current: Node) -> None:
            current = self.resolve(current)
            if current in seen:
                return
            seen.add(current)
            if (
                current is leaf
                or self.is_frag_leaf(current)
                or (products and _is_dot(current))
            ):
                result.append(current)
                return
            if current in self.vec_leaves or current.op != "call_function":
                # A vector is a side input (``aux_dag``), not a source.
                return
            if _is_call(current, memory_ops.load):
                if _tile_index_position(current) is None:
                    access = self.access(current)
                    if len(access.tile_dims) == 2 and not access.grouped:
                        result.append(current)
                return
            if (
                added_dims(current) is not None
                or _is_swap_permute(current)
                or _is_pointwise(current)
                or _is_call(current, _tracing_ops._new_var)
                or _is_call(current, _tracing_ops._mask_to)
            ):
                for inp in _node_inputs(current):
                    visit(inp)

        visit(node)
        return result

    def consumed_only_transposed(self, node: Node) -> bool:
        """Whether every use of fragment ``node`` is a dot operand read
        through an odd number of permutes (the orientation rule: emitting the
        product transposed makes those reads straight).  A value over several
        products (``ds = p * (dp - c)`` of an attention's gradient) is read
        so where each of them is: they are held transposed together, and the
        value with them (``Derived.transposed``)."""
        joined, pending = {node}, [node]
        while pending:
            partners = self.partners_read_transposed(pending.pop())
            if partners is None:
                return False
            for partner in partners - joined - self.transposed:
                if partner in self.frag_slots:
                    # (Held straight already.)
                    return False
                joined.add(partner)
                pending.append(partner)
        return True

    def partners_read_transposed(self, node: Node) -> set[Node] | None:
        """The other products that the values made of fragment ``node`` read, where
        every use of those values is a dot operand read through an odd number of
        permutes (None: one is not)."""
        from ...language import _tracing_ops

        parities: list[bool] = []
        partners: set[Node] = set()

        def visit(current: Node, parity: bool) -> bool:
            for user in self.users_of(current):
                if _is_dot(user):
                    if _dot_acc(user) is current or current not in _dot_operands(user):
                        return False
                    parities.append(parity)
                elif _is_swap_permute(user):
                    if not visit(user, not parity):
                        return False
                elif user in self.aliases:
                    if not visit(user, parity):
                        return False
                elif (
                    _is_call(user, _tracing_ops._new_var)
                    or _is_call(user, _tracing_ops._mask_to)
                    or added_dims(user) is not None
                    or _is_pointwise(user)
                ):
                    others = [
                        source
                        for source in self.sources(user, node, products=True)
                        if source is not node
                    ]
                    if others and (
                        parity
                        or not all(
                            _is_dot(other)
                            and _dot_acc(other) is None
                            and self.region_of.get(node, self.node_regions[node])
                            == self.node_regions[other]
                            for other in others
                        )
                    ):
                        return False
                    partners.update(others)
                    if not visit(user, parity):
                        return False
                else:
                    return False
            return True

        read = visit(node, False) and bool(parities) and all(parities)
        return partners if read else None

    def dies_at(self, leaf: Node, node: Node, *, skip: Collection[Node] = ()) -> bool:
        """Whether ``node`` is the last reader of ``leaf``'s registers (a
        fragment's or a vector's), so it may take them over: every other
        consumer precedes ``node`` in program order and nothing carries the
        value out of its graph.  Copies, aliases, views and pointwise values
        that are not fragments / vectors of their own are evaluated where
        they are consumed, so the walk looks through them to their readers.
        ``skip`` names users that read nothing (a loop's own carry
        placeholder and phi when ``node`` is the loop)."""
        from ...language import _tracing_ops

        stack = [leaf]
        seen: set[Node] = set()
        while stack:
            for user in self.users_of(stack.pop()):
                if user in seen or user is node or user in skip:
                    continue
                seen.add(user)
                if user.op == "output":
                    return False
                if _is_call(user, torch.ops.aten.sym_size.int) or _is_call(
                    user, torch.ops.aten.sym_stride.int
                ):
                    continue
                if (
                    _is_call(user, _tracing_ops._new_var)
                    or _is_call(user, _tracing_ops._mask_to)
                    or user in self.aliases
                ):
                    stack.append(user)
                    continue
                if self.order.get(user, -1) >= self.order[node]:
                    return False
                if user in self.frag_slots or user in self.vec_leaves:
                    continue
                if (
                    _is_swap_permute(user)
                    or added_dims(user) is not None
                    or _is_call(user, torch.ops.aten.expand.default)
                    or _is_pointwise(user)
                ):
                    stack.append(user)
        return True

    # -- the match ----------------------------------------------------------

    def match(self) -> MmaDagProgram | None:
        try:
            program = self._match()
        except _NotMine:
            return None
        return program if self.key_baked_metadata() else None

    def host_picks_layout(self, fake: torch.Tensor) -> bool:
        """Whether a call may give ``fake`` other strides than the trace has, as in::

            out = torch.empty([m, n]) if rows else torch.empty([n, m]).T

        An address made of them, ``out.iterator.toint() + md_a1 * 2 + md_a2 *
        2048``, would store the other layout transposed. The same holds for a
        clone of such a tensor, and for one that a call in the host code can lay
        out anew. The layout of ``torch.empty_like(x)`` is also read at run time,
        but follows from ``x``."""
        layout: torch.Tensor | None = fake
        while layout is not None and self.env.tensor_has_runtime_layout(layout):
            layout = self.env.empty_like_template(layout)
        return layout is None

    def key_baked_metadata(self) -> bool:
        """Key the binding by the input strides and sizes the matched
        program bakes in that no binding fact covers; False when one of them
        cannot be keyed (the program is then not mine).

        A runtime extent keys no exact input metadata (the DAG heuristic's
        ``seed_specialization_facts``): a stride the program bakes in must
        be one every call has (``known_stride``), and none of a layout that the
        host code picks (``host_picks_layout``).  An input's stride becomes
        one by specializing it, as ``hl.specialize(x.stride(d))`` in the
        kernel would: the binding is then keyed by it and a call with
        another layout binds anew.  A size the program bakes in, likewise."""
        from torch._dynamo.source import TensorProperty
        from torch._dynamo.source import TensorPropertySource

        if any(
            self.host_picks_layout(fake) for fake, _ in self.unkeyed_strides.values()
        ):
            return False
        if (self.hinted_metadata or self.unkeyed_sizes) and not self.mapped_rows:
            # (Only the programs with row-mapped accesses bake in a runtime
            # size or a stride over one so far.)
            return False
        if not (self.unkeyed_strides or self.unkeyed_sizes) or not any(
            axis.dynamic for axis in self.axis_list
        ):
            return True
        if not self.mapped_rows:
            # (Likewise keyed by their strides: any other program keeps to
            # the strides every call has.)
            return False
        sources = []
        for fake, dim in self.unkeyed_strides.values():
            source = self.env.tensor_input_source(fake)
            if source is None:
                return False
            sources.append(TensorPropertySource(source, TensorProperty.STRIDE, dim))
        if any(
            not self.env.shape_env.var_to_sources.get(symbol)
            for symbol in self.unkeyed_sizes
        ):
            return False
        self.env.specialized_strides.update(sources)
        self.env.specialized_vars.update(self.unkeyed_sizes)
        return True

    def _number(self, graph: GraphInfo, counter: itertools.count[int]) -> None:
        """Program order of every node: a loop body is numbered at its
        ``_for_loop`` call, so the order compares across graphs."""
        from ...language import _tracing_ops

        for node in graph.graph.nodes:
            self.order[node] = next(counter)
            if _is_call(node, _tracing_ops._for_loop):
                body = self.graph_by_id.get(cast("int", node.args[0]))
                if body is not None:
                    self._number(body, counter)
            elif _is_call(node, _tracing_ops._if) and len(node.args) > 1:
                body = self.guard_graphs.get(cast("int", node.args[1]))
                if body is not None:
                    self._number(body, counter)

    def _match(self) -> MmaDagProgram:
        from ...language import _tracing_ops
        from ...language import memory_ops
        from ..device_ir import ElseGraphInfo
        from ..device_ir import ForLoopGraphInfo
        from ..device_ir import HelperFunctionGraphInfo
        from ..device_ir import IfGraphInfo
        from ..device_ir import ReductionLoopGraphInfo
        from ..device_ir import RootGraphInfo
        from ..host_function import HostFunction
        from .cute_mma import analyze_cute_mma_node

        graphs = self.graphs
        self.aliases.update(
            # (``x.view(torch.int32)`` traces as the view and its alias, and
            # ``v[:, None]`` of a computed value slices the whole dim first.)
            (node, cast("Node", node.args[0]))
            for graph in graphs
            for target in (torch.ops.aten.alias.default, torch.ops.aten.slice.Tensor)
            for node in graph.graph.find_nodes(op="call_function", target=target)
            if target is torch.ops.aten.alias.default or _is_whole_slice(node)
        )
        roots = [graph for graph in graphs if isinstance(graph, RootGraphInfo)]
        loops = [
            graph
            for graph in graphs
            if isinstance(graph, ForLoopGraphInfo)
            and not isinstance(graph, ReductionLoopGraphInfo)
        ]
        # The combine functions of the scans (``hl.cumsum``): inert graphs
        # a scan step must account for (``_scan`` reads them).
        helpers = [
            graph for graph in graphs if isinstance(graph, HelperFunctionGraphInfo)
        ]
        # A root ``if`` around the whole body and its empty ``else``
        # (``_guard`` checks the shape).
        guards = [graph for graph in graphs if isinstance(graph, IfGraphInfo)]
        elses = [graph for graph in graphs if isinstance(graph, ElseGraphInfo)]
        # One root graph and its device loops (none at all is the loop-less
        # shape: one GEMM over staged tiles with a fused epilogue, lowered
        # as a root region of dots, derived values, reductions and stores).
        if (
            len(roots) != 1
            or len(guards) > 1
            or len(elses) != len(guards)
            or len(graphs) != 1 + len(loops) + len(helpers) + len(guards) + len(elses)
        ):
            raise _NotMine
        root = roots[0]
        self.graph_by_id = {graph.graph_id: graph for graph in loops}
        self.helpers = {graph.graph_id: graph for graph in helpers}
        self.guard_graphs = {graph.graph_id: graph for graph in guards}
        self.else_graphs = {graph.graph_id: graph for graph in elses}
        self._number(root, itertools.count())
        if len(self.order) != sum(
            len(graph.graph.nodes)
            for graph in graphs
            if graph not in helpers and graph not in elses
        ):
            # A loop graph no ``_for_loop`` call reaches (or an ``if`` no
            # root ``_if`` call does).
            raise _NotMine
        # The tunable eviction slots of the loads, numbered in program order
        # as the ordinary lowering numbers its load sites.  (The predicate's
        # module imports the config spec, which imports this one: a
        # function-scope import.)
        from ..device_ir_analysis import _load_needs_eviction_tunable

        for node in sorted(self.order, key=self.order.__getitem__):
            if _is_call(node, memory_ops.load) and _load_needs_eviction_tunable(node):
                self.eviction_slots[node] = len(self.eviction_slots)
        # The structural gate above needs no compile state; everything from
        # here on resolves block ids and symbol origins through the current
        # environment and host function.
        self.env = CompileEnvironment.current()
        device_ir = HostFunction.current().device_ir
        # Registered sizes may alias the raw IDs recorded for loop origins.
        # Resolve once so every coordinate proof uses the same canonical set.
        self.noncanonical_coordinate_blocks = frozenset(
            self.canonical(block_id)
            for block_id in device_ir.noncanonical_task_origin_block_ids
        )
        # Contractions the tensor-core families already claim (tcgen05
        # collective / warp-MMA search, or a dot their operand analyzer
        # accepts) keep their search surface: this owner exists for the
        # kernels that would otherwise run SIMT.
        if self.env.config_spec.tcgen05.search_enabled:
            raise _NotMine
        for graph in graphs:
            for node in graph.graph.nodes:
                if _is_dot(node):
                    cand = analyze_cute_mma_node(node, graphs=graphs)
                    if (
                        cand is not None
                        and cand.operands.prologue is None
                        and cand.side_k_reduction is None
                    ):
                        raise _NotMine
        if len(device_ir.grid_block_ids) != 1:
            raise _NotMine
        self.root_block_ids = tuple(
            self.canonical(b) for b in device_ir.grid_block_ids[0]
        )
        if len(set(self.root_block_ids)) != len(self.root_block_ids):
            raise _NotMine
        (root_output,) = root.graph.find_nodes(op="output")
        if root_output.args != (None,):
            raise _NotMine
        # The dots tell which root blocks tile fragments; the rest are leads.
        dot_nodes = [
            node for graph in graphs for node in graph.graph.nodes if _is_dot(node)
        ]
        if not dot_nodes:
            raise _NotMine
        tiled_blocks = self.tiled_blocks
        for node in dot_nodes:
            val = node.meta.get("val")
            if not isinstance(val, torch.Tensor) or (
                val.dtype not in (torch.float32, torch.int32)
                and rounded_dot_dtype(node) is None
            ):
                raise _NotMine
            for size in val.shape[-2:]:
                block_id = self.env.resolve_block_id(size)
                if block_id is not None:
                    tiled_blocks.add(self.canonical(block_id))
            for operand in _dot_operands(node):
                if isinstance(operand, torch.fx.Node):
                    operand_val = operand.meta.get("val")
                    if isinstance(operand_val, torch.Tensor):
                        for size in operand_val.shape[-2:]:
                            block_id = self.env.resolve_block_id(size)
                            if block_id is not None:
                                tiled_blocks.add(self.canonical(block_id))
        # Loop axes first (in loop order), then the root axes: the loops'
        # blocks are known from their calls.
        calls = sorted(
            (
                node
                for graph in graphs
                for node in graph.graph.nodes
                if _is_call(node, _tracing_ops._for_loop)
            ),
            key=lambda node: self.order[node],
        )
        for index, call in enumerate(calls):
            graph = self.graph_by_id.get(cast("int", call.args[0]))
            if not isinstance(graph, ForLoopGraphInfo):
                raise _NotMine
            for block_id in graph.block_ids:
                block_id = self.canonical(block_id)
                if block_id in self.loop_blocks or block_id in self.grid_blocks:
                    raise _NotMine
                source = self.env.block_sizes[block_id].block_size_source
                if isinstance(source, FixedBlockSizeSource):
                    fixed = self.static_int(source.value)
                    if fixed is None or fixed < 1:
                        raise _NotMine
                    if fixed == 1:
                        # ``hl.grid`` / a Python ``range``: one index, step one.
                        self.grid_blocks[block_id] = index
                        continue
                    # ``hl.tile(n, block_size=C)`` with a specialized ``C``:
                    # a tile loop whose block size is the kernel's.
                    self.fixed_sizes[block_id] = fixed
                if self.env.block_sizes[block_id].size is None:
                    # A tile loop over a runtime range (tensor bounds): no
                    # axis; ``_loop`` checks that it is uniform and
                    # ``_ordinary_access`` that no access indexes its tile.
                    if len(graph.block_ids) != 1:
                        raise _NotMine
                    self.grid_blocks[block_id] = index
                    self.step_blocks[block_id] = (
                        sympy.Integer(self.fixed_sizes.pop(block_id))
                        if block_id in self.fixed_sizes
                        else self.env.block_sizes[block_id].symbol()
                    )
                    continue
                self.loop_blocks[block_id] = index
                self.axis_of_block(block_id, AXIS_LOOP, loop=index)

        for block_id in self.root_block_ids:
            source = self.env.block_sizes[block_id].block_size_source
            if block_id in tiled_blocks:
                if isinstance(source, FixedBlockSizeSource):
                    fixed = self.static_int(source.value)
                    extent = self.static_int(self.env.block_sizes[block_id].size)
                    # One fixed root tile owns the complete logical axis.
                    # Partial fixed root tiling still needs its own coordinate proof.
                    if fixed is None or extent is None or fixed < extent or fixed < 1:
                        raise _NotMine
                    self.fixed_sizes[block_id] = fixed
                self.axis_of_block(block_id, AXIS_ROOT)
            else:
                if isinstance(source, FixedBlockSizeSource) and source.value != 1:
                    # A root tile of a fixed size that tiles no dot: a group
                    # of leading coordinates (the query heads of one KV
                    # head) whose accesses fold it into a row axis
                    # (``RowMap``).  Whole groups only.
                    fixed = self.static_int(source.value)
                    extent = self.static_int(self.env.block_sizes[block_id].size)
                    if fixed is None or extent is None or fixed < 1 or extent % fixed:
                        raise _NotMine
                    self.fixed_sizes[block_id] = fixed
                self.axis_of_block(block_id, AXIS_LEAD)

        # -- the root region (loops recursively) in program order.
        body = self._region(root, -1)
        if len(self.loop_calls) != len(loops):
            raise _NotMine
        if set(self.helpers) != self.used_helpers:
            # A combine function no scan step consumed.
            raise _NotMine
        if not self.dots or not (self.stores or self.vec_stores):
            raise _NotMine
        store_aux: list[Access] = []
        for store in self.stores:
            # (The vectors the value reads were checked by ``_store``.)
            _leaf, _swap, aux = self.frag_value(store.value, [])
            store_aux.extend(aux)
        for vec_store in self.vec_stores:
            store_aux.extend(self.aux_of_vec(vec_store.value))
        # Every vector family needs a fragment to take its warp split from.
        vec_frag_slots: dict[int, tuple[int, ...]] = {}
        for slot in range(len(self.vec_slot_list)):
            root_slot = self.vec_root(slot)
            frags = sorted(
                {
                    frag
                    for other in range(len(self.vec_slot_list))
                    if self.vec_root(other) == root_slot
                    for frag in self.vec_frags.get(other, ())
                }
            )
            if not frags and self.vec_slot_list[slot].axis is not None:
                raise _NotMine
            assert self.vec_slot_list[slot].orient != "pending"
            vec_frag_slots[slot] = tuple(frags)
        completed = [cast("Loop", loop) for loop in self.loops]
        # The single-loop fields describe the first loop; a loop-less
        # program leaves them empty (``simple`` is False, so only the warp
        # emitter and the region renderer, which walk ``body``, see it).
        first = completed[0] if completed else None
        program = MmaDagProgram(
            root_graph_id=root.graph_id,
            loop_graph_id=first.graph_id if first is not None else -1,
            loop_node=first.node if first is not None else None,
            loop_axis=first.axes[0] if first is not None and first.axes else None,
            loop_block_id=self.canonical(
                cast("ForLoopGraphInfo", self.graph_by_id[first.graph_id]).block_ids[0]
            )
            if first is not None
            else -1,
            loop_symbol=first.symbol if first is not None else None,
            begin=first.begin if first is not None else 0,
            end=first.end if first is not None else 0,
            axes=tuple(self.axis_list),
            carries=tuple(carry for loop in completed for carry in loop.carries),
            dots=tuple(self.dots),
            stores=tuple(self.stores),
            slots=tuple(self.slots),
            frag_slots=dict(self.frag_slots),
            steps=tuple(
                cast("Dot | Derived | Store", step)
                for step in (first.steps if first is not None else ())
                if not isinstance(step, Loop)
            ),
            derived=tuple(self.derived),
            loops=tuple(completed),
            body=body,
            aliases=dict(self.aliases),
            frag_regions=dict(self.region_of),
            vec_slots=tuple(self.vec_slot_list),
            vec_leaves=dict(self.vec_leaves),
            reduces=tuple(self.reduces),
            vec_ops=tuple(self.vec_ops),
            vec_stores=tuple(self.vec_stores),
            scans=tuple(self.scans),
            vec_frag_slots=vec_frag_slots,
            tile_index_loads=dict(self.tile_index_loads),
            config_scalars={
                symbol: self.env.config_value_expressions[symbol]
                for symbol in self.env.tunable_symbols
                if symbol in self.env.config_value_expressions
            },
            config_fragments=dict(self.env.config_spec.user_defined_tunables),
            acc_loads=self.acc_loads,
            store_aux_loads=tuple(store_aux),
            scalar_loads=tuple(self.scalar_loads.values()),
            uniform_values=tuple(self.uniform_values),
            aux_indices=dict(self.aux_indices),
            index_loads=dict(self.index_loads.values()),
            index_values={
                symbol: node for node, (symbol, _loops) in self.index_values.items()
            },
            index_value_loops={
                node: loops for node, (_symbol, loops) in self.index_values.items()
            },
            index_exprs=dict(self.index_exprs),
            aux_positions={
                node: tuple(sorted(positions))
                for node, positions in self.aux_positions.items()
            },
            vec_positions={
                vec: next(iter(positions))
                for vec, positions in self.vec_positions.items()
                if len(positions) == 1
            },
            epilogue_order=tuple(
                step.node if isinstance(step, Dot) else step.access.node
                for step in body
                if isinstance(step, (Dot, Store))
            ),
            guard=self.guard,
            scalar_reductions=dict(self.scalar_reductions),
            reduction_loads=dict(self.reduction_loads),
            repeats=dict(self.repeats),
        )
        for d in program.dots:
            if d.a.dtype != d.b.dtype:
                raise _NotMine
        # A tensor the program both loads and stores (through any name or
        # view: by storage) is not staged: its tiles and side loads would
        # be read ahead of the stores.
        # A computed host subscript can have synthetic storage even
        # when the launch returns a view. Check every possible owner on
        # both sides before prefetching a read ahead of a snapshot.
        stored = {
            storage
            for store in (*program.stores, *program.vec_stores)
            for storage in self.env.tensor_storage_alternatives(store.access.fake)
        }
        if any(
            not _is_call(access.node, memory_ops.store)
            and not stored.isdisjoint(self.env.tensor_storage_alternatives(access.fake))
            for access in program.accesses
        ) or any(
            not stored.isdisjoint(self.env.tensor_storage_alternatives(fake))
            for fake, _name in program.side_tensors
        ):
            raise _NotMine
        # A leading group wider than one coordinate (the query heads of one
        # KV head) reaches a tile only folded into its rows (``RowMap``): an
        # access taking it as a leading dim would read the group's first
        # coordinate for every one of them (a batch of matrices tiled two
        # at a time).
        wide = {
            axis.index
            for axis in program.axes
            if axis.kind == AXIS_LEAD and self.fixed_sizes.get(axis.block_id, 1) != 1
        }
        if any(
            axis.index in wide for access in program.accesses for axis in access.dims
        ):
            raise _NotMine
        if not padded_rows_zero_filled(program):
            raise _NotMine
        program.pass_chains.update(mma_dag_pass_chains(program))
        return program

    def _region(self, graph: GraphInfo, loop: int) -> tuple[Step, ...]:
        """The steps of ``graph`` (the body of loop ``loop``; -1: the root)
        in program order: dots, derived fragments, stores and nested loops.
        Every load is decoded (unsupported indexing is not mine) and every
        other node must feed one of the steps."""
        from ...language import _tracing_ops
        from ...language import memory_ops
        from ...language import scan_ops

        steps: list[Step] = []
        self.node_regions.update((node, loop) for node in graph.graph.nodes)
        loaded: dict[tuple[object, ...], Node] = {}
        for node in graph.graph.nodes:
            if _is_call(node, torch.ops.aten.sum.default):
                # A scalar reduction's recipe claims its one-dim loads.
                with contextlib.suppress(_NotMine):
                    self.scalar_reduction(node)
        undecoded: list[Node] = []
        for node in graph.graph.nodes:
            if node in self.reduction_loads:
                continue
            if _is_call(node, memory_ops.load) and _tile_index_position(node) is None:
                try:
                    access = self.access(node)
                except _NotMine:
                    # (Unless a row map claims it as its index table.)
                    undecoded.append(node)
                    continue
                signature = _tile_signature(access)
                if signature is None:
                    continue
                first = loaded.setdefault(signature, node)
                if first is not node:
                    # The same whole tile loaded again in this region (dk
                    # reads dL straight and transposed): one tile, every
                    # consumer reads the first load.
                    self.aliases[node] = first
            elif _is_call(node, memory_ops.store):
                # (A row-mapped store claims the values that split its
                # fragment's rows.)
                with contextlib.suppress(_NotMine):
                    self.access(node)
        if not all(node in self.table_loads for node in undecoded):
            raise _NotMine
        for node in graph.graph.nodes:
            step: Step
            if node in self.split_values:
                continue
            if _is_call(node, _tracing_ops._if):
                steps.extend(self._guard(node, graph, loop, steps))
                continue
            if _is_call(node, _tracing_ops._for_loop):
                step = self._loop(node, loop)
            elif _is_dot(node):
                step = self._dot(node, loop)
                self.dots.append(step)
            elif _is_call(node, memory_ops.store):
                step = self._store(node, loop)
                if isinstance(step, VecStore):
                    self.vec_stores.append(step)
                else:
                    self.stores.append(step)
            elif _is_fragment_reduction(node):
                step = self._reduce(node, loop)
                self.reduces.append(step)
            elif _is_call(node, scan_ops._associative_scan):
                step = self._scan(node, loop)
                self.scans.append(step)
            elif (
                _is_pointwise(node)
                and self.tile_rank(node) == 2
                and (
                    len(self.sources(node)) > 1
                    or (
                        any(self.is_frag_leaf(source) for source in self.sources(node))
                        and self.vec_sources(node, stop_at_fragments=True)
                        # Dot operand passes cannot read vector registers.
                        # Other consumers already evaluate these values in place.
                        and self.feeds_dot_operand(node)
                    )
                    or (
                        # A pointwise value over one loaded tile that a
                        # reduction sums (the row norms of a windowed q):
                        # a fragment of its own, so the reduction has
                        # registers to sum.
                        self.sources(node)
                        and not self.is_frag_leaf(self.sources(node)[0])
                        and any(
                            _is_fragment_reduction(user)
                            or _is_call(user, _tracing_ops._mask_to)
                            and any(_is_fragment_reduction(u) for u in user.users)
                            for user in node.users
                        )
                    )
                )
            ):
                step = self._derived(node, loop)
                self.derived.append(step)
            elif (
                _is_pointwise(node)
                and (self.tile_rank(node) or 0) <= 1
                and self.tile_rank(node) is not None
                and self.vec_sources(node)
                and isinstance(node.meta.get("val"), torch.Tensor)
                and node.meta["val"].dtype == torch.float32
            ):
                step = self._vec_op(node, loop)
                self.vec_ops.append(step)
            else:
                continue
            steps.append(step)
        self._check_closure(graph, steps)
        return tuple(steps)

    def _guard(
        self, node: Node, graph: GraphInfo, loop: int, before: Sequence[Step]
    ) -> tuple[Step, ...]:
        """The root ``if`` that holds the whole body: the last call of the
        root graph, ahead of which the root computes uniform scalars only
        (no step), with an empty ``else`` and no value read after it.  The
        guarded graph's steps are the root region's; its placeholders alias
        the root's values."""
        from ..device_ir import RootGraphInfo

        if (
            loop != -1
            or not isinstance(graph, RootGraphInfo)
            or before
            or self.guard_call is not None
            or node.users
            or len(node.args) != 5
        ):
            raise _NotMine
        test, if_id, else_id, if_args, else_args = node.args
        body = self.guard_graphs.get(cast("int", if_id))
        other = self.else_graphs.get(cast("int", else_id))
        if (
            body is None
            or other is None
            or not isinstance(test, torch.fx.Node)
            or not isinstance(if_args, (list, tuple))
            or else_args not in ([], ())
        ):
            raise _NotMine
        # Nothing follows the ``if`` in the root, and the ``else`` is empty.
        following = list(graph.graph.nodes)
        following = following[following.index(node) + 1 :]
        if any(later.op != "output" for later in following):
            raise _NotMine
        if any(
            other_node.op != "output" or other_node.args not in (([],), ((),))
            for other_node in other.graph.nodes
        ):
            raise _NotMine
        val = test.meta.get("val")
        if (
            not isinstance(val, torch.Tensor)
            or val.ndim != 0
            or val.dtype != torch.bool
        ):
            raise _NotMine
        self.uniform_value(test)
        placeholders = list(body.graph.find_nodes(op="placeholder"))
        if len(placeholders) != len(if_args) or not all(
            isinstance(arg, torch.fx.Node) for arg in if_args
        ):
            raise _NotMine
        for placeholder, arg in zip(placeholders, if_args, strict=True):
            self.aliases[placeholder] = cast("Node", arg)
        self.guard_call = node
        self.guard = test
        self.guarded.update(body.graph.nodes)
        return self._region(body, -1)

    def _check_closure(self, graph: GraphInfo, steps: Sequence[Step]) -> None:
        """Every call in ``graph`` feeds a step (a loop's arguments and
        outputs included); the ``getitem`` / ``_phi`` nodes of its loops
        are the carries' plumbing."""
        from ...language import _tracing_ops

        anchors: list[Node] = []
        if self.guard_call is not None and self.guard_call.graph is graph.graph:
            # The root of a guarded program computes what the guard and the
            # guarded body read.
            anchors.append(self.guard_call)
            steps = ()
        for step in steps:
            if isinstance(step, Loop):
                anchors.append(step.node)
            elif isinstance(step, (Store, VecStore)):
                anchors.append(step.access.node)
            else:
                anchors.append(step.node)
        (output,) = graph.graph.find_nodes(op="output")
        outputs = output.args[0]
        if isinstance(outputs, (list, tuple)):
            anchors.extend(node for node in outputs if isinstance(node, torch.fx.Node))
        closure = self._closure(anchors)
        for node in graph.graph.nodes:
            if node.op != "call_function" or node in closure:
                continue
            if node.target is operator.getitem and node.args[0] in self.loop_calls:
                continue
            if node.target is _tracing_ops._phi:
                continue
            raise _NotMine

    def _loop(self, node: Node, parent: int) -> Loop:
        """A ``_for_loop`` call: its tile / grid axes, carries (fragments,
        and identity vectors / scalars), read-only inputs, then the body."""
        from ...language import _tracing_ops
        from ..device_ir import ForLoopGraphInfo

        if (
            len(node.args) != 4
            or not isinstance(node.args[1], (list, tuple))
            or not isinstance(node.args[2], (list, tuple))
            or not isinstance(node.args[3], (list, tuple))
        ):
            raise _NotMine
        graph = self.graph_by_id.get(cast("int", node.args[0]))
        if not isinstance(graph, ForLoopGraphInfo) or node in self.loop_calls:
            raise _NotMine
        if any(
            build.graph is graph for build in self.loop_builds
        ):  # pragma: no cover - two calls of one graph
            raise _NotMine
        begins, ends, args = (
            list(node.args[1]),
            list(node.args[2]),
            list(node.args[3]),
        )
        block_ids = [self.canonical(b) for b in graph.block_ids]
        if not (len(block_ids) == len(begins) == len(ends)) or not block_ids:
            raise _NotMine
        index = len(self.loop_builds)
        depth = 1 if parent < 0 else self.loop_builds[parent].depth + 1
        axes: list[Axis] = []
        begin: object = begins[0]
        end: object = ends[0]
        tile_end: sympy.Expr | None = None
        for block_id, lo, hi in zip(block_ids, begins, ends, strict=True):
            if block_id in self.root_block_ids:
                raise _NotMine
            if block_id in self.grid_blocks:
                # ``hl.grid`` / a Python ``range``: one index, step one.
                if len(block_ids) != 1:
                    raise _NotMine
                for bound in (lo, hi):
                    if isinstance(bound, torch.fx.Node):
                        val = bound.meta.get("val")
                        if isinstance(val, torch.Tensor):
                            # A bound loaded or computed from invariant
                            # integer values: one scalar per CTA, evaluated
                            # ahead of the loop at its original integer width.
                            if val.dtype not in (torch.int32, torch.int64):
                                raise _NotMine
                            self.uniform_value(bound)
                            continue
                        if not isinstance(val, (int, torch.SymInt)):
                            raise _NotMine
                        if isinstance(val, torch.SymInt) and self.bound_varies(val):
                            raise _NotMine
                    elif type(bound) is not int:
                        raise _NotMine
                if self.grid_blocks.get(block_id) != index:
                    raise _NotMine
                if block_id in self.step_blocks:
                    self.step_begins[index] = self.uniform_expr(lo)
                    self.step_ends[index] = self.uniform_expr(hi)
                    self.step_end_nodes[index] = hi
            else:
                # A tile loop walks its axis' whole extent in block steps.
                if self.loop_blocks.get(block_id) != index:
                    raise _NotMine
                axis = self.axis_of_block(block_id, AXIS_LOOP, loop=index)
                axes.append(axis)
                if lo != 0:
                    raise _NotMine
                hi_val = hi if not isinstance(hi, torch.fx.Node) else hi.meta.get("val")
                if block_id in self.loop_ends:
                    # The bound varies with the CTA's root tile coordinates:
                    # the loop walks it in block steps, its trip count per
                    # CTA (``tile_end`` renders it in the kernel).
                    if not isinstance(hi_val, torch.SymInt) or (
                        self.env.specialize_expr(
                            self.env.shape_env.replace(hi_val._sympy_())
                        )
                        != self.loop_ends[block_id][0]
                    ):
                        raise _NotMine
                    if len(block_ids) != 1:
                        raise _NotMine
                    tile_end = self.loop_ends[block_id][1]
                elif self.static_int(hi_val) != axis.extent:
                    raise _NotMine
                elif axis.size is not None and axis.extent % axis.size:
                    # A static extent the loop's fixed block size does not
                    # divide: the last trip is partial, run like a varying
                    # bound (``mma_dag_bound_masks`` zeroes its K positions
                    # past the extent).
                    if len(block_ids) != 1:
                        raise _NotMine
                    tile_end = sympy.Integer(axis.extent)
                elif (
                    axis.size is None
                    and len(block_ids) == 1
                    and axis.extent % MMA_DAG_TILE_LADDER[0]
                ):
                    # No block of 16 or more divides this extent (2051 keys a
                    # token), and the last trip is partial under every one.  (Of
                    # 8, which the columns of a fragment may take, the trips can
                    # be whole: ``MmaDagPlan.whole_trips``.)
                    tile_end = sympy.Integer(axis.extent)
        if len(axes) > 1:
            # A multi-dim tile loop has no single bound; its iteration
            # space is the product of its axes' trips.
            begin, end = 0, 0
        placeholders = list(graph.graph.find_nodes(op="placeholder"))
        (output,) = graph.graph.find_nodes(op="output")
        outputs = output.args[0]
        if not isinstance(outputs, (list, tuple)):
            raise _NotMine
        if len(placeholders) != len(args) or not all(
            isinstance(arg, torch.fx.Node) for arg in args
        ):
            raise _NotMine
        getitems: dict[int, Node] = {}
        for user in node.users:
            if user.target is not operator.getitem or type(user.args[1]) is not int:
                raise _NotMine
            getitems[user.args[1]] = user
        if sorted(getitems) != list(range(len(outputs))):
            raise _NotMine
        carried: dict[Node, tuple[Node, Node, Node]] = {}
        for position, out in enumerate(outputs):
            getitem = getitems[position]
            if getitem.args != (node, position):
                raise _NotMine
            phis = list(getitem.users)
            if len(phis) != 1 or not _is_call(phis[0], _tracing_ops._phi):
                raise _NotMine
            phi = phis[0]
            init = phi.args[0]
            if phi.args != (init, getitem) or not isinstance(init, torch.fx.Node):
                raise _NotMine
            matches = [i for i, arg in enumerate(args) if arg is init]
            if len(matches) != 1 or not isinstance(out, torch.fx.Node):
                raise _NotMine
            placeholder = placeholders[matches[0]]
            if placeholder in carried:
                raise _NotMine
            carried[placeholder] = (init, out, phi)
        build = _LoopBuild(
            index,
            parent,
            depth,
            node,
            graph,
            placeholders,
            cast("list[Node]", args),
        )
        self.loop_builds.append(build)
        self.loops.append(None)
        self.loop_calls[node] = index
        carries: list[Carry] = []
        small: list[VecCarry] = []
        for placeholder, arg in zip(placeholders, args, strict=True):
            if placeholder not in carried:
                # A read-only input: the body reads the enclosing region's
                # value.
                self.aliases[placeholder] = cast("Node", arg)
                continue
            init, out, phi = carried[placeholder]
            val = placeholder.meta.get("val")
            if not isinstance(val, torch.Tensor) or val.dtype not in (
                torch.float32,
                torch.int32,
            ):
                raise _NotMine
            dims = self.tile_dims(placeholder)
            if len(dims) == 2:
                if self.tile_dims(init) != dims:
                    raise _NotMine
                carry_init, init_frag, slot, init_value, init_aux, init_vecs = (
                    self._carry_init(init, node, placeholder, phi)
                )
                if slot < 0:
                    slot = len(self.slots)
                    self.slots.append((dims[0], dims[1]))
                # The init value is evaluated in the enclosing region.
                self.check_vecs(init_vecs, slot, parent)
                self.frag_slots[placeholder] = slot
                self.frag_slots[phi] = slot
                self.carry_placeholders.add(placeholder)
                build.carry_placeholders.add(placeholder)
                self.region_of[placeholder] = index
                self.region_of[phi] = parent
                carries.append(
                    Carry(
                        slot=slot,
                        init=carry_init,
                        placeholder=placeholder,
                        output=out,
                        phi=phi,
                        rows=dims[0],
                        cols=dims[1],
                        init_frag=init_frag,
                        init_value=init_value,
                        init_aux=init_aux,
                    )
                )
            elif len(dims) <= 1:
                if self.resolve(out) is placeholder:
                    # The identity pass-through (the gradient accumulator of
                    # a decay mode the kernel does not run): nothing may read
                    # it afterwards.
                    if phi.users:
                        raise _NotMine
                    small.append(VecCarry(-1, placeholder, init, out, phi, True))
                    continue
                init_vec, vslot, init_fill, vec_aux = self._vec_carry_init(
                    init, node, placeholder, phi, dims[0] if dims else None
                )
                self.vec_leaves[placeholder] = vslot
                self.vec_leaves[phi] = vslot
                self.region_of[placeholder] = index
                self.region_of[phi] = parent
                small.append(
                    VecCarry(
                        vslot,
                        placeholder,
                        init,
                        out,
                        phi,
                        False,
                        init_vec,
                        init_fill,
                        init_value=init if vec_aux else None,
                        init_aux=vec_aux,
                    )
                )
                build.vec_carries.append(small[-1])
            else:
                raise _NotMine
        # ``_new_var`` copies of the placeholders are the same fragments.
        for body_node in graph.graph.nodes:
            if _is_call(body_node, _tracing_ops._new_var) and self.is_frag_leaf(
                body_node.args[0]
            ):
                self.frag_slots[body_node] = self.frag_slots[
                    self.resolve(cast("Node", body_node.args[0]))
                ]
        steps = self._region(graph, index)
        children = [step for step in steps if isinstance(step, Loop)]
        produced = {step.node for step in steps if isinstance(step, (Dot, Derived))}
        produced.update(carry.phi for child in children for carry in child.carries)
        for carry in carries:
            # The loop output is a dot, derived value or child-loop result (copied
            # into the carry's slot at the iteration end when computed in
            # another one), or the carry itself, unchanged.
            out = self.resolve(carry.output)
            if out is not carry.placeholder and (
                out not in produced
                or self.slots[self.frag_slots[out]] != (carry.rows, carry.cols)
            ):
                raise _NotMine
        vec_produced = {
            step.node for step in steps if isinstance(step, (Reduce, VecOp))
        }
        vec_produced.update(
            carry.phi for child in children for carry in child.vec_carries
        )
        for vec_carry in small:
            if vec_carry.identity:
                continue
            out = self.resolve(vec_carry.output)
            output_slot = self.vec_leaves.get(out)
            if out not in vec_produced or output_slot is None:
                raise _NotMine
            self.link_vecs(vec_carry.slot, output_slot)
            if self.vec_root(vec_carry.slot) != self.vec_root(output_slot):
                raise _NotMine
        loop = Loop(
            index=index,
            parent=parent,
            depth=depth,
            node=node,
            graph_id=graph.graph_id,
            axes=tuple(axes),
            symbol=self.loop_symbols.get(index),
            begin=begin,
            end=end,
            carries=tuple(carries),
            vec_carries=tuple(small),
            steps=steps,
            innermost=not children,
            tile_end=tile_end,
            step=next(
                (
                    self.step_blocks[block_id]
                    for block_id in block_ids
                    if block_id in self.step_blocks
                ),
                None,
            ),
            whole_trips=self.whole_ranges.get(index, False),
        )
        self.loops[index] = loop
        return loop

    # -- vectors -----------------------------------------------------------

    def new_vec_slot(self, axis: Axis | None, orient: str) -> int:
        self.vec_slot_list.append(VecSlot(axis, orient))
        self.vec_parent.append(len(self.vec_parent))
        return len(self.vec_slot_list) - 1

    def vec_root(self, slot: int) -> int:
        while self.vec_parent[slot] != slot:
            self.vec_parent[slot] = self.vec_parent[self.vec_parent[slot]]
            slot = self.vec_parent[slot]
        return slot

    def link_vecs(self, a: int, b: int) -> None:
        """Slots ``a`` and ``b`` of one orientation share one warp split (a
        value flows from one into the other without a relayout)."""
        ra, rb = self.vec_root(a), self.vec_root(b)
        if ra == rb or self.vec_slot_list[ra].axis is not self.vec_slot_list[rb].axis:
            # A broadcast scalar has no vector layout to contribute.
            return
        oa, ob = self.vec_slot_list[ra].orient, self.vec_slot_list[rb].orient
        if oa != ob and (oa == "pending" or ob == "pending"):
            orient = ob if oa == "pending" else oa
            for slot, value in enumerate(self.vec_slot_list):
                if self.vec_root(slot) in (ra, rb):
                    self.vec_slot_list[slot] = dataclasses.replace(value, orient=orient)
        if self.vec_slot_list[ra].orient == self.vec_slot_list[rb].orient:
            self.vec_parent[rb] = ra

    def _vec_carry_init(
        self,
        init: Node,
        loop_node: Node,
        placeholder: Node,
        phi: Node,
        axis: Axis | None,
    ) -> tuple[Node | None, int, float, tuple[Access, ...]]:
        """A vector carry's init: a scalar fill (a fresh slot), a vector of the
        enclosing region (its slot when nothing else reads it after the
        loop starts, else a fresh slot it is copied into), or a pointwise value
        over loads along the vector's axis (those loads, and a fresh slot)."""
        from ...language import creation_ops

        if _is_call(init, creation_ops.full):
            if len(init.args) not in (3, 4) or (
                len(init.args) == 4 and init.args[3] is not None
            ):
                raise _NotMine
            fill = init.args[1]
            if type(fill) not in (int, float):
                raise _NotMine
            fill = cast("float | int", fill)
            if math.isnan(fill):
                raise _NotMine
            if init.args[2] is not torch.float32:
                raise _NotMine
            return (
                None,
                self.new_vec_slot(axis, "pending" if axis is not None else "scalar"),
                float(fill),
                (),
            )
        source = self.resolve(init)
        if source not in self.vec_leaves:
            aux: list[Access] = []
            self.aux_dag(init, aux, set())
            if (
                not aux
                or self.tile_dims(init) != (() if axis is None else (axis,))
                or init.meta["val"].dtype != torch.float32
            ):
                raise _NotMine
            slot = self.new_vec_slot(axis, "pending" if axis is not None else "scalar")
            return None, slot, 0.0, tuple(aux)
        source_slot = self.vec_leaves[source]
        if self.vec_slot_list[source_slot].axis is not axis:
            raise _NotMine
        # The carry takes over the vector's registers when nothing else reads
        # them once the loop starts (its own placeholder and phi read nothing).
        if self.dies_at(source, loop_node, skip=(placeholder, phi)):
            return source, source_slot, 0.0, ()
        slot = self.new_vec_slot(axis, self.vec_slot_list[source_slot].orient)
        self.link_vecs(source_slot, slot)
        return source, slot, 0.0, ()

    def _reduce(self, node: Node, loop: int) -> Reduce:
        """A sum, maximum or minimum of a pointwise value over one fragment leaf
        (aux loads beside it; a value over several sources is a derived
        fragment first) into a vector along the fragment's rows."""
        if len(node.args) < 2 or node.kwargs or len(node.args) > 3:
            raise _NotMine
        kind = _FRAGMENT_REDUCTIONS[node.target]
        dims = node.args[1]
        if not isinstance(dims, (list, tuple)) or len(dims) != 1:
            raise _NotMine
        # (``keepdim=True`` keeps a size-one dim the vector machinery drops:
        # the row norms ``(q * q).sum(-1, keepdim=True)`` read as ``[:, None]``.)
        value = node.args[0]
        if not isinstance(value, torch.fx.Node):
            raise _NotMine
        val = value.meta.get("val")
        if not isinstance(val, torch.Tensor) or val.dtype != torch.float32:
            raise _NotMine
        ndim = val.ndim
        dim = int(cast("int", dims[0])) % ndim
        if dim == ndim - 1:
            orient = "rows"
        elif dim == ndim - 2:
            orient = "cols"
        else:
            raise _NotMine
        source = self.resolve(value)
        if source in self.vec_leaves:
            # A vector summed over its axis: a scalar.
            vec_slot = self.vec_leaves[source]
            vec_axis = self.vec_slot_list[vec_slot].axis
            if (
                orient != "rows"
                or vec_axis is None
                or self.tile_dims(value) != (vec_axis,)
                or self.tile_dims(node)
            ):
                raise _NotMine
            slot = self.new_vec_slot(None, "scalar")
            self.vec_leaves[node] = slot
            self.region_of[node] = loop
            return Reduce(
                node=node,
                value=value,
                frag=None,
                orient="scalar",
                slot=slot,
                aux_loads=(),
                loop=loop,
                vec=source,
                kind=kind,
                vecs=(source,),
            )
        vecs: list[Node] = []
        leaf, swap, aux = self.frag_value(value, vecs)
        if swap or len(self.tile_dims(value)) != 2:
            raise _NotMine
        if self.region_of.get(leaf, -1) not in (loop, *self.enclosing_regions(loop)):
            raise _NotMine
        self.check_vecs(vecs, self.frag_slots[leaf], loop)
        rows, cols = self.slot_dims(leaf)
        axis = rows if orient == "rows" else cols
        if self.tile_dims(node) != (axis,):
            raise _NotMine
        slot = self.new_vec_slot(axis, orient)
        self.vec_frags.setdefault(slot, []).append(self.frag_slots[leaf])
        self.vec_leaves[node] = slot
        self.region_of[node] = loop
        return Reduce(
            node=node,
            value=value,
            frag=leaf,
            orient=orient,
            slot=slot,
            aux_loads=tuple(aux),
            loop=loop,
            kind=kind,
            vecs=tuple(vecs),
        )

    def _scan(self, node: Node, loop: int) -> Scan:
        """``hl.cumsum(value, dim, reverse)`` of a pointwise value over one
        fragment leaf along the fragment's rows (``dim`` the second-last):
        an inclusive prefix sum per column, a fragment of its own.  The
        value may read the program's vectors beside the fragment (``dg_raw
        + is_last[None, :, None] * dg_last[:, None, :]``: the state-carry
        term folded into the last row before the reverse scan), checked
        like a reduction's.  The combine function must be the plain
        ``add``; a scan along the columns, of a tuple, or of anything but a
        fragment value is not mine."""
        if len(node.args) != 5 or node.kwargs:
            raise _NotMine
        graph_id, value, dim, reverse, is_tuple = node.args
        if (
            is_tuple
            or not isinstance(value, torch.fx.Node)
            or type(reverse) is not bool
            or type(dim) is not int
            or type(graph_id) is not int
        ):
            raise _NotMine
        helper = self.helpers.get(graph_id)
        if helper is None or not _is_add_combine(helper):
            raise _NotMine
        val = node.meta.get("val")
        if not isinstance(val, torch.Tensor) or val.dtype != torch.float32:
            raise _NotMine
        dim %= val.ndim
        if dim != val.ndim - 2:
            raise _NotMine
        vecs: list[Node] = []
        leaf, swap, aux = self.frag_value(value, vecs)
        if swap or len(self.tile_dims(value)) != 2:
            raise _NotMine
        if self.region_of.get(leaf, -1) not in (loop, *self.enclosing_regions(loop)):
            raise _NotMine
        self.check_vecs(vecs, self.frag_slots[leaf], loop)
        rows, cols = self.slot_dims(leaf)
        # The scanned dim is the fragment's rows by position and by axis.
        if self.shape_axes(node)[dim] is not rows:
            raise _NotMine
        if self.tile_dims(node) != (rows, cols) or not self.aux_within(aux, loop):
            raise _NotMine
        # The input's slot when it is defined here and dies at the scan
        # (its only reads are the scan's own value), else a fresh one.
        if self.region_of.get(leaf) == loop and self.dies_at(leaf, node):
            slot = self.frag_slots[leaf]
        else:
            slot = len(self.slots)
            self.slots.append((rows, cols))
        self.used_helpers.add(graph_id)
        self.frag_slots[node] = slot
        self.region_of[node] = loop
        return Scan(
            node=node,
            value=value,
            frag=leaf,
            orient="rows",
            slot=slot,
            aux_loads=tuple(aux),
            reverse=reverse,
            loop=loop,
        )

    def enclosing_regions(self, loop: int) -> list[int]:
        """The loops enclosing region ``loop`` and the root."""
        result: list[int] = []
        while loop >= 0:
            loop = self.loop_builds[loop].parent
            result.append(loop)
        return result

    def innermost_loop(self, loops: Iterable[int]) -> int:
        """The deepest of ``loops`` (-1 when there is none)."""
        return max(loops, key=lambda index: self.loop_builds[index].depth, default=-1)

    def aux_within(self, aux: Iterable[Access], frame: int) -> bool:
        """Whether every aux load varies only with region ``frame`` or a loop
        enclosing it, so a value evaluated once per execution of ``frame``
        sees the right elements."""
        allowed = {frame, *self.enclosing_regions(frame)}
        return all(access.loops <= allowed for access in aux)

    def _vec_op(self, node: Node, loop: int) -> VecOp:
        """A pointwise vector value: its vector inputs share one slot family;
        it takes over the slot of a dying input (a carry first), else a
        fresh one."""
        val = node.meta.get("val")
        if not isinstance(val, torch.Tensor) or val.dtype != torch.float32:
            raise _NotMine
        dims = self.tile_dims(node)
        axis = dims[0] if dims else None
        vecs = self.vec_sources(node)
        for leaf in vecs:
            # Vector inputs vary along the value's axis; scalars broadcast.
            leaf_axis = self.vec_slot_list[self.vec_leaves[leaf]].axis
            if leaf_axis is not None and leaf_axis is not axis:
                raise _NotMine
        aux = self.aux_of_vec(node)
        slot = -1
        carries = self.carry_vec_placeholders
        ordered = sorted(vecs, key=lambda leaf: 0 if leaf in carries else 1)
        for leaf in ordered:
            # A dying input of the value's own kind, defined in this region
            # (an enclosing region's vector is read again by every iteration),
            # hands over its slot.
            if self.vec_slot_list[self.vec_leaves[leaf]].axis is not axis:
                continue
            if self.region_of.get(leaf) == loop and self.dies_at(leaf, node):
                slot = self.vec_leaves[leaf]
                break
        if slot < 0:
            if axis is None:
                slot = self.new_vec_slot(None, "scalar")
            else:
                orient = next(
                    (
                        self.vec_slot_list[self.vec_leaves[leaf]].orient
                        for leaf in vecs
                        if self.vec_slot_list[self.vec_leaves[leaf]].axis is axis
                    ),
                    None,
                )
                if orient is None:
                    # Scalars broadcast along a loaded vector: no lane map.
                    raise _NotMine
                slot = self.new_vec_slot(axis, orient)
        for leaf in vecs:
            self.link_vecs(slot, self.vec_leaves[leaf])
        self.vec_leaves[node] = slot
        self.region_of[node] = loop
        return VecOp(
            node=node,
            slot=slot,
            vecs=tuple(vecs),
            aux_loads=tuple(aux),
            loop=loop,
        )

    @property
    def carry_vec_placeholders(self) -> set[Node]:
        return {
            carry.placeholder
            for build in self.loop_builds
            for carry in build.vec_carries
        }

    def aux_of_vec(self, node: Node) -> list[Access]:
        """The scalar / vector loads under a vector value beside its vector
        leaves."""
        from ...language import memory_ops

        aux: list[Access] = []
        seen: set[Node] = set()

        def visit(current: Node) -> None:
            current = self.resolve(current)
            if current in seen or current in self.vec_leaves:
                return
            seen.add(current)
            if _is_call(current, memory_ops.load):
                return
            if not (
                added_dims(current) is not None
                or _is_call(current, torch.ops.aten.expand.default)
                or _is_pointwise(current)
            ):
                raise _NotMine
            for inp in _node_inputs(current):
                if self.vec_sources(inp):
                    visit(inp)
                else:
                    self.aux_dag(inp, aux, seen)

        visit(node)
        return aux

    def _closure(self, anchors: Sequence[Node]) -> set[Node]:
        seen: set[Node] = set()
        stack = list(anchors)
        while stack:
            node = stack.pop()
            if node in seen:
                continue
            seen.add(node)
            stack.extend(node.all_input_nodes)
        return seen

    def _carry_init(
        self, init: Node, loop_node: Node, placeholder: Node, phi: Node
    ) -> tuple[
        Access | None, Node | None, int, Node | None, tuple[Access, ...], list[Node]
    ]:
        """A carry's init: ``(load access, fragment, slot, value, aux loads,
        vectors)`` -- zeros (no access, no fragment), a 2-D load (seeded per
        lane), a fragment of the enclosing region (an earlier loop's
        accumulator carried on: its own slot when nothing else reads it
        after this loop starts, else a copy into a fresh one), or a
        pointwise ``value`` over one of those: over a fragment (``T = eye +
        A`` with ``A`` the kk loop's accumulator) evaluated per register
        into a fresh slot; over a 2-D load (``A = -(beta * Akk[b])``, ``T =
        eye + A`` of the anchored transform, whose gram arrives from
        memory) evaluated per register over the tile's pairs loaded at the
        fragment coordinates.  ``slot`` < 0 asks for a fresh slot."""
        from ...language import creation_ops
        from ...language import memory_ops

        if _is_call(init, creation_ops.full):
            if not _is_zero_full(init):
                raise _NotMine
            return None, None, -1, None, (), []
        source = self.resolve(init)
        vecs: list[Node] = []
        if not self.is_frag_leaf(source) and any(
            self.is_frag_leaf(leaf) for leaf in self.sources(init)
        ):
            # A pointwise value over one fragment of the enclosing region
            # (``T = eye + A``): evaluated per register into a fresh slot.
            leaf, swap, aux = self.frag_value(init, vecs)
            if swap or self.slot_dims(leaf) != self.tile_dims(init):
                raise _NotMine
            return None, leaf, -1, init, tuple(aux), vecs
        if self.is_frag_leaf(source):
            if source in self.transposed:
                raise _NotMine
            # Every other reader of the fragment must precede the loop for
            # the carry to take over its registers (its own placeholder and
            # phi read nothing).
            exclusive = self.dies_at(source, loop_node, skip=(placeholder, phi))
            slot = self.frag_slots[source] if exclusive else -1
            return None, source, slot, None, (), []
        loaded = source
        if _is_call(loaded, torch.ops.prims.convert_element_type.default):
            if loaded.args[1] is not torch.float32:
                raise _NotMine
            loaded = cast("Node", loaded.args[0])
        if _is_call(loaded, memory_ops.load):
            # The tile as loaded (widened on the way): no per-register pass.
            access = self.access(loaded)
            if (
                len(access.tile_dims) != 2
                or access.dtype not in _STORE_DTYPES
                or access.grouped
            ):
                # Raw carry seeds use consecutive pair loads.  Grouped
                # addressing is supported only by operand evaluation.
                raise _NotMine
            return access, None, -1, None, (), []
        # A pointwise chain over one 2-D load, read straight at the carry's
        # coordinates (its side inputs: aux loads and vectors).
        load, swap, aux, _chain, pointwise = self.trace_source(init, vecs)
        if not pointwise or swap or self.is_frag_leaf(load):
            raise _NotMine
        access = self.access(load)
        if access.tile_dims != self.tile_dims(init) or access.dtype not in _AUX_DTYPES:
            raise _NotMine
        return access, None, -1, init, tuple(aux), vecs

    def encloses(self, loop: int, axis: Axis) -> bool:
        """Whether a loop axis belongs to region ``loop`` or an enclosing loop
        (any non-loop axis qualifies)."""
        if axis.kind != AXIS_LOOP:
            return True
        while loop >= 0:
            if loop == axis.loop:
                return True
            loop = self.loop_builds[loop].parent
        return False

    def _dot(self, node: Node, loop: int) -> Dot:
        from ...language import memory_ops

        region = "loop" if loop >= 0 else "epilogue"
        if rounded_dot_dtype(node) is not None:
            # The evaluator rounds the fragment where a pointwise reader
            # evaluates it.  A store reads it rounded too: ``_store`` admits
            # only a value of the tensor's own dtype, and writing the fp32
            # registers to that 16-bit tensor rounds them once, as in
            #     out[tile_m, tile_n] = torch.mm(a[tile_m, :], b[:, tile_n])
            # whose store is
            #     md_v = cutlass.BFloat16(md_c0_0_0_0)
            # bit for bit the store of acc = torch.addmm(acc, a, b) as
            # acc.to(torch.bfloat16).  Without the store, the matmul above
            # stays SIMT (4096 x 2048 x 64 on a B200: 2.8 ms against 14 us).
            # Any other reader would take the registers as they are.
            if not all(
                _is_pointwise(user) or _is_call(user, memory_ops.store)
                for user in self.users_of(node)
            ):
                raise _NotMine
        elif mm_dot_dtype(node) is not None:
            # An fp32 matmul: a tf32 dot (``addmm`` carries its accumulator
            # as the leading argument, ``mm`` has none).
            pass
        elif accumulating_addmm_dtype(node) is not None:
            # ``torch.addmm(acc, a16, b16)``: 16-bit operands accumulating
            # fp32 products into the leading fp32 accumulator, the dot
            # ``hl.dot(a16, b16, acc=acc)`` spells.
            pass
        elif len(node.args) not in (3, 4) or (
            len(node.args) == 4 and node.args[3] not in (None, torch.float32)
        ):
            raise _NotMine
        result_dims = self.tile_dims(node)
        if len(result_dims) != 2:
            raise _NotMine
        rows, cols = result_dims
        a_node, b_node = _dot_operands(node)
        if not isinstance(a_node, torch.fx.Node) or not isinstance(
            b_node, torch.fx.Node
        ):
            raise _NotMine
        operands = (a_node, b_node)
        a_node, b_node = self.squeeze_lead(a_node), self.squeeze_lead(b_node)
        a_dims = self.tile_dims(a_node)
        if len(a_dims) != 2 or a_dims[0] is not rows:
            raise _NotMine
        k = a_dims[1]
        if k.kind == AXIS_LEAD:
            raise _NotMine
        if (
            k.kind == AXIS_RDIM
            and k.size is not None
            and k.size != k.extent
            and any(
                itertools.starmap(
                    self.peels_fill, zip(operands, (a_node, b_node), strict=True)
                )
            )
        ):
            # A padded row's extra K steps must add products of zeros
            # (``padded_rows_zero_filled``): batched ``exp(load)`` operands
            # stripped of the frontend's fill (``peels_fill``) would add
            # 1 * 1 per padded element of K.
            raise _NotMine
        # A loop axis sizes the dot only inside that loop (or a nested one).
        if not all(self.encloses(loop, axis) for axis in (rows, cols, k)):
            raise _NotMine
        acc = _dot_acc(node)
        # The orientation rule: a no-acc dot read only transposed is emitted
        # transposed (the FX B source feeds A and vice versa), so the reads
        # are straight and an ``hl.arange`` mask relabels by coordinates.
        transposed = acc is None and self.consumed_only_transposed(node)
        if transposed:
            a = self.operand("a", b_node, (cols, k), flip=True)
            b = self.operand("b", a_node, (rows, k), flip=True)
            rows, cols = cols, rows
            self.transposed.add(node)
        else:
            a = self.operand("a", a_node, (rows, k))
            b = self.operand("b", b_node, (cols, k))
        acc_frag: Node | None = None
        acc_slot: int | None = None
        vecs: list[Node] = []
        slot: int
        if acc is None:
            slot = len(self.slots)
            self.slots.append((rows, cols))
        else:
            if not isinstance(acc, torch.fx.Node):
                raise _NotMine
            if self.tile_dims(acc) != result_dims:
                raise _NotMine
            acc_frag, swap, aux = self.frag_value(acc, vecs)
            if swap:
                raise _NotMine
            acc_slot = self.frag_slots[acc_frag]
            if self.slots[acc_slot] != (rows, cols):
                raise _NotMine
            self.check_vecs(vecs, acc_slot, loop)
            self.acc_loads[node] = tuple(aux)
            # A pointwise acc (``T * 0.5``) is materialized into its slot
            # before the MMAs (hoisted to the loop top when nothing earlier
            # reads it); an operand of the same dot reading that leaf
            # (``dot(Apow, T, acc=T * 0.5)``) would then see the rescaled
            # registers through its exchange, repacked words or shuffles.
            rescaled = self.resolve(acc) is not acc_frag
            reads_leaf = any(
                operand.kind == "frag" and self.resolve(operand.frag) is acc_frag
                for operand in (a, b)
                if operand.frag is not None
            )
            if self.accumulates_in_place(node, acc_frag, loop) and not (
                rescaled and reads_leaf
            ):
                slot = acc_slot
            else:
                slot = len(self.slots)
                self.slots.append((rows, cols))
        self.frag_slots[node] = slot
        self.region_of[node] = loop
        return Dot(
            node=node,
            a=a,
            b=b,
            acc=acc if isinstance(acc, torch.fx.Node) else None,
            acc_frag=acc_frag,
            acc_slot=acc_slot,
            rows=rows,
            cols=cols,
            k=k,
            region=region,
            slot=slot,
            transposed=transposed,
            loop=loop,
            acc_vecs=tuple(vecs),
        )

    def _derived(self, node: Node, loop: int) -> Derived:
        """A pointwise value over several fragments / 2-D tiles becomes a
        fragment of its own, computed register by register (tiles loaded at
        the fragment coordinates); over tiles alone it is a fresh
        accumulator seed (``dk = dk_as + d_ba * beta``).  A 16-bit-typed
        value (``2.0 * grad_out[m, n] * s[m, n]`` of half tiles, promoted by
        torch to half) holds its rounded elements in the fp32 registers:
        the emitter widens them exactly on definition and re-types them on
        every read, so the readers see the FX dtype."""
        from ...language import memory_ops

        dims = self.tile_dims(node)
        if not all(self.encloses(loop, axis) for axis in dims):
            raise _NotMine
        val = node.meta.get("val")
        if (
            len(dims) != 2
            or not isinstance(val, torch.Tensor)
            or val.dtype not in _AUX_DTYPES
        ):
            raise _NotMine
        frags: list[Node] = []
        loads: list[Access] = []
        # Products read only transposed are held transposed (``_dot``), and so
        # is the value computed from them alone.
        sources = self.sources(node)
        transposed = bool(sources) and all(
            source in self.transposed and not self.trace_source_to(node, source)[1]
            for source in sources
        )
        if transposed:
            dims = (dims[1], dims[0])
        for source in sources:
            # Every source must sit at the value's own coordinates: a
            # fragment in the same slot shape, read straight; a load whose
            # tile dims are the value's.
            _leaf, swap, _aux = self.trace_source_to(node, source)
            if self.is_frag_leaf(source):
                if (
                    self.register_swap(source, swap) != transposed
                    or self.slot_dims(source) != dims
                ):
                    raise _NotMine
                frags.append(source)
            else:
                assert _is_call(source, memory_ops.load)
                access = self.access(source)
                if swap or access.tile_dims != dims or access.dtype not in _AUX_DTYPES:
                    raise _NotMine
                loads.append(access)
        if not frags and not loads:
            raise _NotMine
        vecs: list[Node] = []
        aux = self.aux_of(node, vecs)
        if transposed:
            if vecs:
                # (A vector's registers follow the untransposed layout.)
                raise _NotMine
            self.transposed.add(node)
        # Reuse the slot of a fragment input defined in this region that dies
        # here (its only uses are inside this value's DAG), else a fresh one;
        # an enclosing region's fragment is read again by every iteration.
        slot = -1
        for leaf in frags:
            if self.region_of.get(leaf) == loop and self.dies_at(leaf, node):
                slot = self.frag_slots[leaf]
                break
        if slot < 0:
            slot = len(self.slots)
            self.slots.append((dims[0], dims[1]))
        self.check_vecs(vecs, slot, loop)
        self.frag_slots[node] = slot
        self.region_of[node] = loop
        return Derived(
            node=node,
            slot=slot,
            frags=tuple(frags),
            loads=tuple(loads),
            aux_loads=tuple(aux),
            rows=dims[0],
            cols=dims[1],
            loop=loop,
            vecs=tuple(vecs),
            transposed=transposed,
        )

    def trace_source_to(
        self, node: Node, source: Node
    ) -> tuple[Node, bool, list[Access]]:
        """The permute parity between ``node`` and one of its sources (the
        path is unique: pointwise DAGs are trees over their sources)."""
        from ...language import _tracing_ops

        def visit(current: Node, parity: bool) -> bool | None:
            if current is source:
                return parity
            if _is_call(current, _tracing_ops._new_var) or _is_call(
                current, _tracing_ops._mask_to
            ):
                return visit(cast("Node", current.args[0]), parity)
            if current in self.aliases:
                return visit(self.aliases[current], parity)
            if current.op != "call_function" or self.is_frag_leaf(current):
                return None
            if _is_swap_permute(current):
                parity = not parity
            elif not (added_dims(current) is not None or _is_pointwise(current)):
                return None
            for inp in _node_inputs(current):
                result = visit(inp, parity)
                if result is not None:
                    return result
            return None

        parity = visit(node, False)
        if parity is None:
            raise _NotMine
        return source, parity, []

    def aux_of(self, node: Node, vecs: list[Node] | None = None) -> list[Access]:
        """The scalar / vector loads under ``node`` beside its sources (the
        inputs with no source go through ``aux_dag``; the program's vectors
        among them to ``vecs``)."""
        from ...language import memory_ops

        aux: list[Access] = []
        seen: set[Node] = set()

        def visit(current: Node) -> None:
            current = self.resolve(current)
            if current in seen or self.is_frag_leaf(current):
                return
            seen.add(current)
            if _is_call(current, memory_ops.load):
                return
            if not (
                added_dims(current) is not None
                or _is_swap_permute(current)
                or _is_pointwise(current)
            ):
                raise _NotMine
            for inp in _node_inputs(current):
                if self.sources(inp):
                    visit(inp)
                else:
                    self.aux_dag(inp, aux, seen, vecs)

        visit(node)
        return aux

    def _store(self, node: Node, loop: int) -> Store | VecStore:
        from .matmul_utils import strip_new_vars

        region = "loop" if loop >= 0 else "epilogue"
        access = self.access(node)
        value = node.args[2]
        if access.row_map is not None:
            # The fp32 fragment value under the view that splits its rows
            # and the rounding to the stored dtype, which the store's pack
            # performs.
            value = self.split_view_source(value, access.dtype)
        if not isinstance(value, torch.fx.Node):
            raise _NotMine
        value_fake = value.meta.get("val")
        if not isinstance(value_fake, torch.Tensor) or (
            value_fake.dtype != access.dtype and access.row_map is None
        ):
            raise _NotMine
        if len(access.tile_dims) <= 1:
            # A vector / scalar store: a vector value along the stored axis
            # (scalars broadcast), or a scalar value.
            if (
                access.dtype not in _STORE_DTYPES
                or self.tile_dims(value) != access.tile_dims
            ):
                raise _NotMine
            if access.dtype != torch.float32:
                # The store rounds one fp32 vector, as the conversion does.
                if not _is_call(value, torch.ops.prims.convert_element_type.default):
                    raise _NotMine
                value = cast("Node", value.args[0])
                if self.resolve(value) not in self.vec_leaves:
                    raise _NotMine
            axis = access.tile_dims[0] if access.tile_dims else None
            vecs = self.vec_sources(value)
            if not vecs or any(
                self.vec_slot_list[self.vec_leaves[leaf]].axis not in (axis, None)
                for leaf in vecs
            ):
                raise _NotMine
            self.aux_of_vec(value)
            # The stored registers follow a vector input of the stored kind
            # (scalars alone broadcast into a vector store have no lane map).
            vec = next(
                (
                    leaf
                    for leaf in vecs
                    if self.vec_slot_list[self.vec_leaves[leaf]].axis is axis
                ),
                None,
            )
            if vec is None:
                raise _NotMine
            return VecStore(access=access, value=value, vec=vec, loop=loop)
        if len(access.tile_dims) != 2 or access.dtype not in _FRAGMENT_STORE_DTYPES:
            raise _NotMine
        vecs: list[Node] = []
        leaf, swap, _aux = self.frag_value(value, vecs)
        if self.tile_dims(value) != access.tile_dims:
            raise _NotMine
        self.check_vecs(vecs, self.frag_slots[leaf], loop)
        rows, cols = self.slots[self.frag_slots[leaf]]
        expected = (cols, rows) if swap else (rows, cols)
        if access.tile_dims != expected:
            raise _NotMine
        if region == "loop":
            # A loop store snapshots this loop's carry at loop entry (hoisted
            # to the iteration top; the value itself or its cast) or stores a
            # value computed in this loop at its program point.
            if leaf in self.loop_builds[loop].carry_placeholders:
                source = "carry_in"
                stored = strip_new_vars(value)
                if stored is not leaf and not (
                    _is_call(stored, torch.ops.prims.convert_element_type.default)
                    and strip_new_vars(cast("Node", stored.args[0])) is leaf
                ):
                    raise _NotMine
            elif self.region_of.get(leaf) == loop:
                source = "body"
            else:
                raise _NotMine
        else:
            source = "epilogue"
        return Store(
            access=access,
            value=value,
            frag=leaf,
            swap=swap,
            region=region,
            source=source,
            loop=loop,
        )


def padded_row_axes(program: MmaDagProgram) -> frozenset[int]:
    """The full-slice axes (by index) computed over a padded row
    (``mma_dag_padded_row``): their extent is not a row cute_mma_dag takes."""
    return frozenset(
        axis.index
        for axis in program.axes
        if axis.kind == AXIS_RDIM and axis.size is not None and axis.size != axis.extent
    )


def padded_fragment_rows(program: MmaDagProgram) -> frozenset[int]:
    """The padded rows (``padded_row_axes``) that fragments may run along:
    a row axis the config sizes below the MMA atom
    (``num_queries_per_kv * q_block`` at a ``q_block`` of one: four rows of
    a sixteen-row fragment), used as the rows of fragments and row vectors
    and nothing else.  The rows past the extent are then rows of their own:
    their operand rows are zero-filled, their side loads predicated and
    their stores dropped (``MmaDagPlan.ragged``, as for the rows a ragged
    root tile overshoots), and whatever they compute meets no other row --
    no dot contracts over the axis, no reduction runs along it and no
    fragment has it as its columns."""
    padded = {
        axis.index
        for axis in program.axes
        if axis.index in padded_row_axes(program) and axis.configured is not None
    }
    padded.difference_update(dot.k.index for dot in program.dots)
    padded.difference_update(cols.index for _rows, cols in program.slots)
    for reduce in program.reduces:
        slot = program.vec_slots[reduce.slot]
        if slot.axis is None or reduce.orient != "rows":
            # (A reduction to a scalar, or down the columns, sums the rows.)
            if reduce.frag is not None:
                rows, _cols = program.slots[
                    program.frag_slots[program.resolve(reduce.frag)]
                ]
                padded.discard(rows.index)
    for scan in program.scans:
        rows, _cols = program.slots[program.frag_slots[program.resolve(scan.frag)]]
        padded.discard(rows.index)
    for slot in program.vec_slots:
        if slot.axis is not None and slot.orient != "rows":
            padded.discard(slot.axis.index)
    return frozenset(padded)


def padded_folded_rows(access: Access) -> bool:
    """Whether the folded rows of ``access`` (``RowMap``) are padded under
    every config: a multiple of a block size by a factor that is not a power
    of two (``3 * q_block`` for a head group of three, ``head_group``), on
    a tile of the next power of two (``mma_dag_padded_row``)."""
    if access.row_map is None:
        return False
    configured = access.dims[0].configured
    return configured is not None and bool(configured[1] & (configured[1] - 1))


def padded_rows_zero_filled(program: MmaDagProgram) -> bool:
    """Whether every padded row of ``program`` (``padded_row_axes``) only
    contracts dots over tiles loaded from memory, which the staging
    zero-fills past the extent (``MmaDagPlan.ragged``), so the padded K
    steps add products of zeros. A pointwise operand over such a tile
    takes the frontend's ``_mask_to`` fill there (``value_bounds``): for
    ``torch.bmm(torch.exp(a[tile_z, tile_y, :]), torch.exp(b[tile_z, :,
    tile_x]))`` over K = 49 it renders
        md_v_3 = md_v_2 if 2 * md_pc < 49 else cutlass.BFloat16(cutlass.Float32(0.0))
    and matches an fp32 reference to 0.19 (bf16 rounding, as the SIMT dot);
    without the fill each padded step adds exp(0) * exp(0) = 1 (every
    output off by 15). Where the fill wraps a batch view that the dot
    peels off its operand (``_Matcher.squeeze_lead``), only an operand
    loaded as it is keeps the padding (``_Matcher.peels_fill``).

    Every move along the contiguous dim of a padded tile must lie wholly
    inside the extent or wholly past it (``contiguous_granule_bytes``): a
    K-major K of 52 in rows 56 elements apart loads the 16-byte packet of
    columns 48-55 whole, columns 52-55 being the row's padding (NaN there:
    every output NaN), while a K of 56 there fills whole packets and 98-byte
    rows (K = 49) move element by element.

    The padding is kept out of everything the guards were not written for:
    no fragment or vector runs along a padded row (an attention's P @ V
    would make it the columns of the output), and no other access reads it
    (a store, a side load, a window at a runtime offset, a folded index
    map): such programs stay with the other lowerings."""
    padded = padded_row_axes(program) - padded_fragment_rows(program)
    if not padded:
        return True
    for rows, cols in program.slots:
        if rows.index in padded or cols.index in padded:
            return False
    if any(
        slot.axis is not None and slot.axis.index in padded
        for slot in program.vec_slots
    ):
        return False
    operand_loads = {
        operand.load.node
        for dot in program.dots
        if dot.k.index in padded
        for operand in (dot.a, dot.b)
        if operand.load is not None
    }
    for access in program.accesses:
        if not {axis.index for axis in access.dims} & padded:
            continue
        if (
            access.node not in operand_loads
            or access.windows
            or access.index_map is not None
        ):
            return False
        granule = contiguous_granule_bytes(access)
        for axis, stride in zip(access.tile_dims, access.tile_dim_strides, strict=True):
            if (
                axis.index in padded
                and stride == 1
                and (axis.extent * access.dtype.itemsize) % granule
            ):
                return False
    return True


def _smallest_block_size(block_id: int) -> int | None:
    """The smallest size a config may give tile block ``block_id`` (None for
    a block the config does not size)."""
    spec = CompileEnvironment.current().config_spec.block_sizes
    if block_id not in spec.valid_block_ids():
        return None
    return spec.block_id_lookup(block_id).min_size


def match_mma_dag(
    graphs: Sequence[GraphInfo],
    *,
    resolve_block_size: Callable[[int], int | torch.SymInt | None] | None = None,
) -> MmaDagProgram | None:
    """Match the MMA dataflow program in ``graphs``.

    Needs the compile environment and host function to be current (the
    autotuner heuristic enters them; pre-codegen already runs inside them).
    Heuristics omit the resolver; plan-time matching uses configured extents.
    """
    matcher = _Matcher(graphs, resolve_block_size)
    program = matcher.match()
    if program is None and resolve_block_size is None and matcher.unresolved_sizes:
        # A fragment dim is a multiple of a block size the config sets
        # (``Axis.configured``): match at each block's smallest size, as a
        # config may choose.  The facts size such an axis per config.
        program = _Matcher(graphs, _smallest_block_size).match()
    if program is not None and not mma_dag_int_carries_ok(program):
        return None
    if program is not None and any(
        access.index_map is not None for access in program.accesses
    ):
        from .analysis.paged_attention_match import match_paged_attention
        from .paged_attention_transport import _direct_io

        semantic = match_paged_attention(program)
        # Recognition precedes pointer-residue specialization. Prove the
        # logical/physical index relation now; selected transport repeats
        # alignment and target checks after those cache-key facts exist.
        if (
            semantic is None
            or semantic.key.raw.fake.ndim != 5
            or _direct_io(semantic, int(semantic.key.raw.fake.shape[3])) is None
        ):
            return None
    return program


def _frag_readers(program: MmaDagProgram) -> dict[Node, list[tuple[object, ...]]]:
    """Every step reading a fragment leaf, by the (resolved) leaf: carries
    (output / seed), dots (accumulator / operand), derived values, stores,
    reductions and scans."""
    readers: dict[Node, list[tuple[object, ...]]] = {}

    def add(leaf: Node | None, *reader: object) -> None:
        if leaf is not None:
            readers.setdefault(program.resolve(leaf), []).append(reader)

    for loop in program.loops:
        for carry in loop.carries:
            add(carry.output, "carry", loop)
            add(carry.init_frag, "carry", loop)
    for dot in program.dots:
        add(dot.acc_frag, "acc", dot)
        for operand in (dot.a, dot.b):
            add(operand.frag, "operand", dot, operand)
    for derived in program.derived:
        for frag in derived.frags:
            add(frag, "derived", derived)
    for store in program.stores:
        add(store.frag, "store", store)
    for reduce in program.reduces:
        add(reduce.frag, "reduce", reduce)
    for scan in program.scans:
        add(scan.frag, "scan", scan)
    return readers


def mma_dag_int_slots(program: MmaDagProgram) -> frozenset[int]:
    """The fragment slots holding int32 registers: the result and accumulator
    slots of the int8 dots, which accumulate exactly in int32."""
    slots: set[int] = set()
    for dot in program.dots:
        if dot.a.dtype == torch.int8:
            slots.add(dot.slot)
            if dot.acc_slot is not None:
                slots.add(dot.acc_slot)
    return frozenset(slots)


_SWAR_BINARY: dict[object, str] = {
    torch.ops.aten.bitwise_and.Scalar: "and",
    torch.ops.aten.bitwise_or.Scalar: "or",
    torch.ops.aten.bitwise_xor.Scalar: "xor",
    torch.ops.aten.__and__.Scalar: "and",
    torch.ops.aten.__or__.Scalar: "or",
    torch.ops.aten.__xor__.Scalar: "xor",
    torch.ops.aten.__rshift__.Scalar: "shr",
    torch.ops.aten.__lshift__.Scalar: "shl",
    torch.ops.aten.mul.Tensor: "mul",
    torch.ops.aten.add.Tensor: "add",
    torch.ops.aten.sub.Tensor: "sub",
}

_SWAR_INT_DTYPES = (torch.int8, torch.uint8, torch.int16, torch.int32, torch.int64)


def swar_byte_ops(operand: Operand) -> tuple[tuple[str, int], ...] | None:
    """The pointwise chain from a byte tile to an 8-bit operand value as
    operations on four packed bytes at once, or None when some step has no
    such form.  Every step must be exact modulo 256 lane by lane: bitwise
    ops, left shifts, power-of-two multiplies, additions and subtractions
    of integer constants and integer casts (``((packed & 15).to(int32) * 16
    - 128).to(int8)``), plus logical right shifts of a value still typed
    ``uint8`` (``packed >> 4``); a right shift of a wider or signed value,
    a comparison or a general multiply needs the element values."""
    load = operand.load
    if (
        load is None
        or load.dtype not in (torch.int8, torch.uint8)
        or operand.dtype not in (torch.int8, torch.uint8)
    ):
        return None
    steps: list[tuple[str, int, torch.dtype]] = []
    node = operand.value
    while node is not load.node:
        if node.op != "call_function" or not node.args or node.kwargs:
            return None
        source = node.args[0]
        if not isinstance(source, torch.fx.Node):
            return None
        if node.target is torch.ops.aten.permute.default:
            # The operand's transposed read moves elements, not values.
            node = source
            continue
        source_val = source.meta.get("val")
        if not isinstance(source_val, torch.Tensor):
            return None
        if node.target is torch.ops.prims.convert_element_type.default:
            if node.args[1] not in _SWAR_INT_DTYPES:
                return None
            node = source
            continue
        kind = _SWAR_BINARY.get(node.target)
        if kind is None or len(node.args) != 2:
            return None
        constant = node.args[1]
        if not isinstance(constant, int) or isinstance(constant, bool):
            return None
        if source_val.dtype not in _SWAR_INT_DTYPES:
            return None
        steps.append((kind, constant, source_val.dtype))
        node = source
    ops: list[tuple[str, int]] = []
    for kind, constant, dtype in reversed(steps):
        if kind == "mul":
            if constant <= 0 or constant & (constant - 1):
                return None
            kind, constant = "shl", constant.bit_length() - 1
        if kind == "shr" and (dtype != torch.uint8 or constant < 0):
            return None
        if kind == "shl" and constant < 0:
            return None
        if kind == "sub":
            kind, constant = "add", -constant
        ops.append((kind, constant))
    return tuple(ops)


def mma_dag_pass_chains(program: MmaDagProgram) -> dict[Node, tuple[Derived, ...]]:
    """The pass chains of ``program``: derived fragments read by nothing but
    dot operands of their own innermost loop, defined by a pointwise chain
    over 2-D tiles alone (each step's fragment inputs are chain steps with
    that one reader) whose tiles vary with the loop and have contiguous
    columns of a 16-bit / fp32 dtype -- what the ``pass`` route of
    ``cute_mma_dag_derived`` rewrites into the operand tile straight from
    the staged sources.  Root node -> the chain's derived steps, leaves
    first.  Anything else keeps the register-direct derived fragment and
    its exchange tile.  (Whether the sources prove 16-byte aligned for the
    staging copies is the planner's: a chain whose sources cp.async cannot
    stage keeps its exchange route, which the admission facts record per
    loads route, ``TileFacts.pass_lane`` / ``pass_tma``.)"""
    by_node = {derived.node: derived for derived in program.derived}
    readers = _frag_readers(program)
    chains: dict[Node, tuple[Derived, ...]] = {}
    for root in program.derived:
        loop = root.loop
        if loop < 0 or not program.loops[loop].innermost:
            continue
        root_readers = readers.get(root.node, [])
        if not root_readers or any(
            reader[0] != "operand" or cast("Dot", reader[1]).loop != loop
            for reader in root_readers
        ):
            continue
        chain: list[Derived] = []
        pending = [root]
        ok = True
        while pending and ok:
            step = pending.pop()
            if step.loop != loop or step.vecs or any(other is step for other in chain):
                ok = False
                break
            chain.append(step)
            for access in step.loads:
                if (
                    len(access.tile_dims) != 2
                    or access.tile_dims != (step.rows, step.cols)
                    or access.dtype not in _AUX_DTYPES
                    or access.tile_dim_strides[1] != 1
                    or not program.ring_derived_load(step, access)
                ):
                    ok = False
                    break
            for frag in step.frags:
                leaf = program.resolve(frag)
                source = by_node.get(leaf)
                reads = readers.get(leaf, [])
                if (
                    source is None
                    or len(reads) != 1
                    or reads[0][0] != "derived"
                    or reads[0][1] is not step
                ):
                    ok = False
                    break
                pending.append(source)
        if ok:
            chains[root.node] = tuple(reversed(chain))
    return chains


def _whole_k_words(program: MmaDagProgram, dot: Dot, operand: Operand) -> bool:
    """Whether a register-routed ``operand`` binds its words for the whole K
    extent before the MMAs: 16-bit fragments always (repacked once); fp32
    ones when the producer is the dot's own accumulator (the shuffles must
    read it before the MMAs rewrite it), else one K step at a time."""
    assert operand.frag is not None
    return operand.dtype.itemsize == 2 or program.frag_slots[operand.frag] == dot.slot


def contiguous_granule_bytes(access: Access) -> int:
    """The widest move the warp emitter may make along the contiguous dim
    of ``access``, whatever the tensor's base alignment: a 16-byte packet
    (``cp.async``, staged-store ``stg.v4``) where every other stride is a
    16-byte multiple, an element pair (``ldg.b32`` / ``stg.b32``) where every
    one is a pair multiple, else one element. Window attention's [49, 49]
    bf16 scores (98-byte rows) move element by element: a column ragged at 49
    is predicated per element."""
    es = access.dtype.itemsize
    strides = [stride * es for stride in access.strides if stride != 1]
    for granule in (16, 2 * es):
        if all(stride % granule == 0 for stride in strides):
            return granule
    return es


def element_store(store: Store) -> bool:
    """Whether ``store`` writes its tile element by element: a store after
    the loops (or of a loop-less program) into an output whose rows no pair
    move fits (``contiguous_granule_bytes``), not transposed. The fragment
    pairs would store one element per lane, a warp instruction touching
    eight rows in two-byte pieces (``stg_bf16`` over the mma.sync layout);
    ``cute_mma_dag_store="staged"`` writes the tile into a shared staging
    tile instead, and the lanes copy it out along the rows, a warp
    instruction 32 consecutive elements of one row (``WarpMmaDagEmitter.
    emit_element_store``), where the tile fits (``plan_mma_dag``). Window attention's 49 x 49 bf16 scores (98-byte
    rows), 4096 matrices on 64x64 tiles: 29.0 us with the fragment stores,
    6.5 us without any store.

    An fp8 store into rows of whole 16-byte packets goes the same way, as
    packets: its fragment pairs would store two bytes per lane."""
    access = store.access
    fp8 = access.dtype == torch.float8_e4m3fn
    return (
        store.region == "epilogue"
        and not store.swap
        # (``tile_dim_strides`` refuses a folded storage index map)
        and access.index_map is None
        and len(access.tile_dims) == 2
        and access.tile_dim_strides[1] == 1
        and (fp8 or access.dtype in (torch.bfloat16, torch.float16, torch.float32))
        and not access.windows
        and contiguous_granule_bytes(access) == (16 if fp8 else access.dtype.itemsize)
    )


def packet_store(env: CompileEnvironment, store: Store, cols: int) -> bool:
    """Whether the ``cols``-wide rows of an ``element_store`` are written as
    16-byte packets: from an aligned base, a whole number per row."""
    from .memory_ops import cute_tensor_base_is_aligned

    access = store.access
    return cols * access.dtype.itemsize % 16 == 0 and cute_tensor_base_is_aligned(
        env, access.fake, 16, symbolic_sizes=True
    )


def ragged_root_axes(
    program: MmaDagProgram, *, include_dividing: bool = False
) -> frozenset[int]:
    """The root axes (by index) whose tile may overshoot the extent on the
    warp path.  Each access along such an axis is predicated per element,
    per pair, per 16-byte packet or per row by the emitter, so the axis
    must be one the predication covers: never a dot's K (padded K rows
    would sum into the result; operand zero-fill alone does not cover
    fragment operands), the contiguous dim of a 2-D tile only where its
    extent fills whole moves of the widest kind its strides allow
    (``contiguous_granule_bytes``: a packet or element pair then lies
    wholly inside the extent or wholly past it; its blocks start every CTA
    at a whole move, ``ragged_min_blocks``) and no ladder tile divides
    it (an axis that may run ragged gives up the whole-tile forms: the aux
    side tile and runs, the TMA store; 512 keeps whole tiles), never offset (``tile.index
    + c``: the bounds proof assumed the whole tile fits), never both dims
    of one access and never a dim of a scanned fragment (a reversed prefix
    sum would carry the padded rows into the real ones).

    A contiguous dim may run ragged so that one CTA covers a small
    matrix: a batch of bf16 56 x 56 x 32 products,
    ``torch.bmm(in0[tile_z, tile_y, :], in1[tile_z, :, tile_x])``, tiles
    N = 56 with one 64-wide CTA whose last 8 columns are not loaded (their
    packets zero-filled) and not stored. Without it the N tile must divide
    56, so seven 8-wide CTAs per matrix each re-read the whole A tile and
    store 16-byte row pieces: GB300, 8192 matrices, the full-effort pick of
    64 x 8 tiles (one warp) 67.7 us, 64 x 64 tiles 22.1 us (stock
    Inductor's best, its Triton template, 32.5 us).

    ``include_dividing`` drops the clause that no ladder tile divides a contiguous
    dim (``tail_root_axes``: the axes that may end in a partial last tile
    only at a block that does not divide the extent)."""
    candidates = {axis.index for axis in program.axes if axis.kind == AXIS_ROOT}
    candidates.difference_update(dot.k.index for dot in program.dots)
    for access in program.accesses:
        if access.index_map is not None:
            # Ordinary warp predication has no folded-address contract.
            # The selected attention schedule proves its row padding itself.
            candidates.difference_update(axis.index for axis in access.dims)
            continue
        if access.repeated_axes:
            candidates.difference_update(axis.index for axis in access.dims)
        if len(access.tile_dims) == 2:
            granule = contiguous_granule_bytes(access)
            candidates.difference_update(
                axis.index
                for axis, stride in zip(
                    access.tile_dims, access.tile_dim_strides, strict=True
                )
                if stride == 1
                and (
                    # A runtime extent: no whole-move proof of its last tile.
                    axis.dynamic
                    or (
                        not include_dividing
                        and axis.extent % MMA_DAG_TILE_LADDER[0] == 0
                    )
                    or (axis.extent * access.dtype.itemsize) % granule
                )
            )
        candidates.difference_update(
            cast("Axis", subscript.axis).index
            for subscript in access.subscripts
            if subscript.kind == "axis" and subscript.offset is not None
        )
    for scan in program.scans:
        candidates.difference_update(axis.index for axis in program.slots[scan.slot])
    return frozenset(candidates)


def ragged_loop_axes(program: MmaDagProgram) -> frozenset[int]:
    """The loop axes (by index) whose last trip may run partial on the warp
    path (``mma_dag_config_reason`` admits a block that does not divide such
    an axis' static extent): the exclusions of ``ragged_root_axes`` that the
    per-access predication relies on -- no folded-address or repeated-axis
    access, a contiguous dim only where its extent fills whole moves
    (``contiguous_granule_bytes``), no offset subscript and no scanned
    fragment along the axis.  A dot's K is admitted: the bound masks zero its
    positions past the extent."""
    candidates = {axis.index for axis in program.axes if axis.kind == AXIS_LOOP}
    for access in program.accesses:
        if access.index_map is not None or access.repeated_axes:
            candidates.difference_update(axis.index for axis in access.dims)
            continue
        if len(access.tile_dims) == 2:
            # A packet or element pair along the contiguous dim must lie
            # wholly inside the extent or wholly past it (``packet_exists``,
            # ``pair_preds`` check its first element).
            granule = contiguous_granule_bytes(access)
            candidates.difference_update(
                axis.index
                for axis, stride in zip(
                    access.tile_dims, access.tile_dim_strides, strict=True
                )
                if stride == 1 and (axis.extent * access.dtype.itemsize) % granule
            )
        candidates.difference_update(
            cast("Axis", subscript.axis).index
            for subscript in access.subscripts
            if subscript.kind == "axis" and subscript.offset is not None
        )
    for scan in program.scans:
        candidates.difference_update(axis.index for axis in program.slots[scan.slot])
    return frozenset(candidates)


def axis_move_elements(program: MmaDagProgram, axis: Axis) -> int:
    """The most elements one move of the warp emitter takes along ``axis``: of
    the 2-D accesses contiguous along it (``contiguous_granule_bytes``), else
    one."""
    return max(
        (
            contiguous_granule_bytes(access) // access.dtype.itemsize
            for access in program.accesses
            if access.index_map is None and len(access.tile_dims) == 2
            for dim, stride in zip(
                access.tile_dims, access.tile_dim_strides, strict=True
            )
            if dim is axis and stride == 1
        ),
        default=1,
    )


def ragged_min_blocks(program: MmaDagProgram, ragged: frozenset[int]) -> dict[int, int]:
    """Axis index -> the smallest block of each ``ragged`` axis that is the
    contiguous dim of a 2-D access (``AxisFacts.min_block``): the elements
    of the widest move along it (``contiguous_granule_bytes``), so that
    every CTA, a block from the last, starts at a whole move.  A block below
    the MMA atom is computed at the atom (``mma_dag_padded_sizes``): bf16
    56 x 56 products on 1-wide N blocks would issue B's 16-byte packets and
    the output's column pairs two bytes apart, a pair writing the next
    CTA's column; their packets need blocks of 8, 98-byte rows (N = 49)
    none."""
    blocks: dict[int, int] = {}
    for access in program.accesses:
        if access.index_map is not None or len(access.tile_dims) != 2:
            continue
        elements = contiguous_granule_bytes(access) // access.dtype.itemsize
        for axis, stride in zip(access.tile_dims, access.tile_dim_strides, strict=True):
            if stride == 1 and axis.index in ragged:
                blocks[axis.index] = max(blocks.get(axis.index, 1), elements)
    return blocks


def tail_root_axes(program: MmaDagProgram) -> dict[int, int]:
    """Axis index -> smallest block of each root axis whose last tile may be
    partial at a block that does not divide the extent, though a ladder tile
    divides it (``ragged_root_axes`` keeps whole tiles on such an axis: a
    202048-column output admits 64-wide N tiles only).  These are the axes
    ``ragged_root_axes(include_dividing=True)`` adds, less any dim of a fragment a
    reduction reads (the rows past the extent of a register-converted
    operand are not zero: they would enter the reduction).  At such a block
    the warp path predicates the last tile like a ragged axis'
    (``MmaDagPlan.ragged``); the facts decided for whole tiles stay, so the
    block is admitted only where no whole-block side copy (an aux load of
    the ``"shared"`` or ``"run"`` kind) runs along the axis
    (``mma_dag_config_reason``).  A dividing block renders as before.  The
    smallest block is a ladder tile and a whole move of every contiguous
    access along the axis (``ragged_min_blocks``)."""
    ragged = ragged_root_axes(program)
    tail = set(ragged_root_axes(program, include_dividing=True) - ragged)
    for reduce in program.reduces:
        slot = program.frag_slots.get(reduce.frag) if reduce.frag is not None else None
        if slot is None:
            return {}
        tail.difference_update(axis.index for axis in program.slots[slot])
    blocks = ragged_min_blocks(program, frozenset(tail))
    return {
        index: max(blocks.get(index, 1), MMA_DAG_TILE_LADDER[0])
        for index in sorted(tail)
    }


def mma_dag_staged_loads(program: MmaDagProgram) -> tuple[Access, ...]:
    """The 2-D tile loads the warp mode stages through cp.async packets
    (``emit_issue_tile``): the dot operands' source tiles and the derived
    values' ring tiles, one entry per load node in program order.  Their
    ``load_eviction_policies`` slots are the ones the packets honor
    (``MMA_DAG_L2_HINTS``).  Config-free (the facts are built before the
    inputs' alignment is bound): a source tile the plan routes to
    synchronous lane loads instead (``async_route_reason``) ignores its
    slot."""
    seen: dict[Node, Access] = {}
    for dot in program.dots:
        for operand in (dot.a, dot.b):
            load = operand.load
            if load is not None and load.index_map is None and load.node not in seen:
                seen[load.node] = load
    for derived in program.derived:
        for access in derived.loads:
            if access.node not in seen and program.ring_derived_load(derived, access):
                seen[access.node] = access
    return tuple(seen.values())


def mma_dag_load_hints(program: MmaDagProgram, policies: object) -> dict[Node, str]:
    """Staged tile load (by node) -> the L2 cache policy of its packets under
    the config's ``load_eviction_policies`` (a list by slot, or one policy
    for every load); loads whose policy names no L2 hint are absent."""
    hints: dict[Node, str] = {}
    for access in mma_dag_staged_loads(program):
        slot = access.eviction_slot
        if slot is None:
            continue
        if isinstance(policies, str):
            policy: object = policies
        elif isinstance(policies, (list, tuple)) and slot < len(policies):
            policy = policies[slot]
        else:
            continue
        hint = MMA_DAG_L2_HINTS.get(policy) if isinstance(policy, str) else None
        if hint is not None:
            hints[access.node] = hint
    return hints


def mma_dag_facts(program: MmaDagProgram) -> CuteMmaDagFacts:
    from .analysis.paged_attention_match import match_paged_attention
    from .cute_warp_mma_gemm import _device_sm_count
    from .paged_attention_transport import paged_attention_schedule_facts

    env = CompileEnvironment.current()
    ragged = ragged_root_axes(program)
    min_blocks = ragged_min_blocks(program, ragged)
    tails = tail_root_axes(program)
    grid_blocks = 1
    grid_steps = env.config_spec.literal_root_grid_steps
    for axis in program.lead_axes:
        # (A grid root runs one program for each step of its range, and none
        # where the step leads away from its end.)
        step = grid_steps.get(axis.block_id) or axis.size or 1
        grid_blocks *= max(0, -(-axis.extent // step))
    tiles: list[TileFacts] = []
    seen: set[tuple[object, ...]] = set()
    # Exchange-tile keys numbered as ``mma_dag_frag_edges`` numbers them.
    edge_keys: dict[tuple[object, ...], int] = {}
    # The derived tiles the warp planner stages, by loads route.
    lane_routes = mma_dag_derived_routes(env, program, MMA_DAG_LOADS_LANE)
    tma_routes = mma_dag_derived_routes(env, program, MMA_DAG_LOADS_TMA)

    def chain_staged(operand: Operand, routes: dict[Node, str]) -> bool:
        root = program.chain_root(operand)
        return root is not None and all(
            routes.get(access.node) == DERIVED_SHARED
            for access in program.chain_loads(root)
        )

    for dot in program.dots:
        for operand in (dot.a, dot.b):
            if operand.chain_key in seen:
                continue
            seen.add(operand.chain_key)
            source_bytes = 0
            source_async = False
            source_cols = -1
            if (
                operand.load is not None
                and operand.load.dtype != operand.dtype
                and not operand.register_convert
            ):
                source_bytes = operand.load.dtype.itemsize
                source_async = async_route_reason(env, operand) is None
                source_cols = operand.load.tile_dims[operand.cols_pos].index
            frame = program.operand_frame(dot, operand)
            tiles.append(
                TileFacts(
                    operand.rows.index,
                    operand.cols.index,
                    operand.dtype.itemsize,
                    program.is_ring(dot, operand),
                    source_bytes,
                    2
                    if program.early_exchange(dot, operand)
                    and program.loop_has_ring(dot.loop)
                    else 1,
                    edge_keys.setdefault(operand.chain_key, len(edge_keys))
                    if operand.kind == "frag"
                    else None,
                    frame,
                    source_bytes > 0
                    and frame == -1
                    and program.staged_ahead_of_loops(operand.chain_key),
                    operand.kind == "frag"
                    and frame == -1
                    and program.read_within_one_root_segment(operand.chain_key),
                    pass_ring=program.chain_root(operand) is not None,
                    pass_lane=chain_staged(operand, lane_routes),
                    pass_tma=chain_staged(operand, tma_routes),
                    source_async=source_async,
                    source_cols=source_cols,
                )
            )
    # Derived values' tiles ride the ring too (read per lane from the slot);
    # a tile of another level is loaded per lane from global memory.
    derived_loads: dict[Node, tuple[Derived, Access]] = {}
    for derived in program.derived:
        for access in derived.loads:
            if program.ring_derived_load(derived, access):
                derived_loads.setdefault(access.node, (derived, access))
    for derived, access in derived_loads.values():
        rows, cols = access.tile_dims
        staged = lane_routes[access.node] == DERIVED_SHARED
        tiles.append(
            TileFacts(
                rows.index,
                cols.index,
                access.dtype.itemsize,
                True,
                frame=derived.loop,
                lane_staged=staged,
                tma_staged=staged,
            )
        )
    # The epilogue values' loop-invariant tiles: one copy in the root frame
    # (``mma_dag_smem_estimate`` counts them whatever the loads route: a
    # config legal under ``tma`` is legal under ``lane``).
    fixed_loads: dict[Node, tuple[Derived, Access]] = {}
    for derived in program.derived:
        for access in derived.loads:
            if program.fixed_derived_load(derived, access):
                fixed_loads.setdefault(access.node, (derived, access))
    for _derived, access in fixed_loads.values():
        rows, cols = access.tile_dims
        tiles.append(
            TileFacts(
                rows.index,
                cols.index,
                access.dtype.itemsize,
                False,
                lane_staged=False,
                tma_staged=tma_routes[access.node] == DERIVED_SHARED,
            )
        )
    snapshots = [
        store
        for store in program.stores
        if store.region == "loop" and store.source == "carry_in"
    ]
    element_staging = tuple(
        (
            program.slots[program.frag_slots[store.frag]][0].index,
            program.slots[program.frag_slots[store.frag]][1].index,
            store.access.dtype.itemsize,
        )
        for store in program.stores
        if element_store(store)
    )
    staging = tuple(
        (
            program.slots[program.frag_slots[store.frag]][0].index,
            program.slots[program.frag_slots[store.frag]][1].index,
            store.access.dtype.itemsize,
        )
        for store in snapshots
    )
    from .cute_mma_dag_tcgen05 import tcgen05_facts

    split = cluster_split_axis(program)
    aux_loads = mma_dag_aux_loads(env, program)
    attention = match_paged_attention(program)
    partial = ragged_loop_axes(program)

    def fixed_size(axis: Axis) -> int | None:
        if axis.kind == AXIS_ROOT and axis.size is None:
            info = env.block_sizes[axis.block_id]
            source = info.block_size_source
            if isinstance(source, LoopSpecBlockSizeSource) and source.tiles_by_one(
                info
            ):
                return 1
        return axis.size

    return CuteMmaDagFacts(
        axes=tuple(
            AxisFacts(
                a.block_id,
                a.kind,
                a.extent,
                a.loop,
                a.index in ragged,
                fixed_size(a),
                min_blocks.get(a.index, 1),
                tails.get(a.index, 0),
                a.dynamic,
                a.configured,
                a.index in partial,
            )
            for a in program.axes
        ),
        frags=tuple((rows.index, cols.index) for rows, cols in program.slots),
        tiles=tuple(tiles),
        staging=staging,
        k_axes=tuple(sorted({dot.k.index for dot in program.dots})),
        smem_capacity=target_facts.per_cta_smem_capacity_bytes(env.device),
        grid_blocks=grid_blocks,
        int8_k_axes=tuple(
            sorted({dot.k.index for dot in program.dots if dot.a.dtype == torch.int8})
        ),
        unstaged_byte_tiles=any(
            operand.register_convert
            and operand.load is not None
            and async_tile_reason(env, operand.load, operand.cols_pos) is not None
            for dot in program.dots
            for operand in (dot.a, dot.b)
        ),
        declined_folded_tiles=declined_folded_tile_reason(env, program) is not None,
        ragged_loop_axes=partial,
        int8_dots=any(dot.a.dtype == torch.int8 for dot in program.dots),
        tcgen05=tcgen05_facts(program),
        live=mma_dag_live_slots(program),
        edges=mma_dag_frag_edges(program),
        sm_count=_device_sm_count(env.device),
        loop_passes=sum(
            1
            for dot in program.dots
            for operand in (dot.a, dot.b)
            if operand.load is not None
            and program.is_ring(dot, operand)
            and (operand.pointwise or operand.load.dtype != operand.dtype)
        ),
        dots=tuple(
            DotFacts(
                dot.slot,
                dot.k.index,
                dot.a.kind == "frag"
                and not dot.a.logical_swap
                and _whole_k_words(program, dot, dot.a),
                dot.b.kind == "frag" and _whole_k_words(program, dot, dot.b),
                dot.a.dtype.itemsize,
            )
            for dot in program.dots
        ),
        aux_candidates=bool(aux_loads),
        tma_ring=mma_dag_tma_ring(program),
        release_ring=mma_dag_release_ring(program),
        fixed_derived=mma_dag_fixed_derived(program),
        identity_candidates=any(
            ((dot.a.kind == "frag" and not dot.a.logical_swap) or dot.b.kind == "frag")
            and (
                dot.a.dtype.itemsize == 2
                or any(
                    operand.kind == "frag" and program.operand_frame(dot, operand) >= 0
                    for operand in (dot.a, dot.b)
                )
            )
            for dot in program.dots
        ),
        loops=tuple(
            LoopFacts(
                loop.parent,
                loop.innermost,
                axis=loop.axes[0].index if loop.tile_end is not None else -1,
                end=loop.tile_end,
                maskable=loop.tile_end is not None
                and bool(reduced := program.dots_along(loop.axes[0]))
                # (Rows past a bound of its own that a CTA has in a tile that the
                # tensor fills are zeroed where a loop with no other loop inside
                # reads them, ``emit_bound_tail_zero``.  Packets always stop at an
                # end that all CTAs share, ``MmaDagPlan.ragged``.)
                and (
                    loop.innermost
                    or isinstance(loop.tile_end, sympy.Integer)
                    or packets_end_at_the_bound(program, loop.axes[0])
                )
                # (A product in a loop inside this one masks one operand and
                # leaves the other its rows past the bound.)
                and all(
                    dot.loop == loop.index and bound_mask_operand(dot) is not None
                    for dot in reduced
                ),
                packet=bound_packet_elements(program, loop.axes[0])
                if loop.tile_end is not None
                else 1,
                masks_fragment=loop.tile_end is not None
                and any(
                    masked.kind == "frag"
                    for dot in program.dots
                    if dot.k is loop.axes[0]
                    and (masked := bound_mask_operand(dot)) is not None
                ),
                fragments=loop.tile_end is not None
                and fragment_along(program, loop.axes[0]),
                move=axis_move_elements(program, loop.axes[0])
                if loop.tile_end is not None
                else 1,
            )
            for loop in program.loops
        ),
        staging_frames=tuple(store.loop for store in snapshots),
        # (Sixteen columns hold whole packets of any element size: the
        # config's columns are counted per config.)
        staging_stageable=tuple(
            staged_store_reason(env, store, 16) is None for store in snapshots
        ),
        element_staging=element_staging,
        vecs=tuple(
            VecFacts(
                slot.axis.index if slot.axis is not None else -1,
                slot.orient,
                program.vec_frag_slots[index],
            )
            for index, slot in enumerate(program.vec_slots)
        ),
        split_axis=split.index if split is not None else -1,
        looped_split_reduces=any(
            step.frag is not None
            and step.orient == "rows"
            and step.loop >= 0
            and program.slots[program.frag_slots[step.frag]][1] is split
            for step in program.reduces
        ),
        scans=tuple((scan.slot, scan.orient) for scan in program.scans),
        tma_slots=mma_dag_tma_slots(program),
        staged_slots=tuple(
            sorted(
                {
                    access.eviction_slot
                    for access in mma_dag_staged_loads(program)
                    if access.eviction_slot is not None
                }
            )
        ),
        pass_chains=len(
            {
                operand.chain_key
                for dot in program.dots
                for operand in (dot.a, dot.b)
                if program.chain_root(operand) is not None
            }
        ),
        aux_loads=tuple(
            record for records in aux_loads.values() for _node, record in records
        ),
        attention=(
            paged_attention_schedule_facts(env, attention)
            if attention is not None
            else None
        ),
        mapped_io=any(access.index_map is not None for access in program.accesses),
        native_s2f6_operands=any(
            isinstance(entry, tuple) and entry[0] == "native_s2f6_bf16"
            for dot in program.dots
            for operand in (dot.a, dot.b)
            for entry in cast("tuple[object, ...]", operand.chain_key[1])
        ),
        owner_only=any(access.row_map is not None for access in program.accesses),
        folded_stores=any(store.access.row_map is not None for store in program.stores),
        configured_ranges=tuple(
            (
                block_id,
                env.config_spec.block_sizes.block_id_lookup(block_id).min_size,
                env.config_spec.block_sizes.block_id_lookup(block_id).max_size,
            )
            for block_id in sorted(
                {
                    axis.configured[0]
                    for axis in program.axes
                    if axis.configured is not None
                }
                - {axis.block_id for axis in program.axes if axis.kind == AXIS_LEAD}
            )
            if block_id in env.config_spec.block_sizes.valid_block_ids()
        ),
    )


def mma_dag_live_slots(program: MmaDagProgram) -> tuple[tuple[int, ...], ...]:
    """The slot sets live at each step (loop bodies and root region alike,
    in program order).

    A loop's carries are live over its whole body (and on to their phis'
    last readers); a dot / derived result is live from its step to its last
    reader (operand, accumulator, derived input or store).
    """
    flat: list[Step] = []
    spans: dict[int, tuple[int, int]] = {}

    def walk(steps: Sequence[Step]) -> None:
        for step in steps:
            if isinstance(step, Loop):
                start = len(flat)
                walk(step.steps)
                spans[step.index] = (start, max(start, len(flat) - 1))
            else:
                flat.append(step)

    walk(program.body)
    defined: dict[int, int] = {}
    last_use: dict[int, int] = {}

    def use(slot: int, index: int) -> None:
        last_use[slot] = max(last_use.get(slot, index), index)

    def define(slot: int, index: int) -> None:
        defined[slot] = min(defined.get(slot, index), index)
        use(slot, index)

    for index, step in enumerate(flat):
        if isinstance(step, Dot):
            for operand in (step.a, step.b):
                if operand.frag is not None:
                    use(program.frag_slots[program.resolve(operand.frag)], index)
            if step.acc_frag is not None:
                use(program.frag_slots[step.acc_frag], index)
            define(step.slot, index)
        elif isinstance(step, Derived):
            for leaf in step.frags:
                use(program.frag_slots[leaf], index)
            define(step.slot, index)
        elif isinstance(step, Scan):
            use(program.frag_slots[step.frag], index)
            define(step.slot, index)
        elif isinstance(step, (Store, Reduce)) and step.frag is not None:
            use(program.frag_slots[step.frag], index)
    for loop in program.loops:
        start, end = spans[loop.index]
        for carry in loop.carries:
            define(carry.slot, start)
            use(carry.slot, end)
    groups: list[tuple[int, ...]] = []
    for index in range(len(flat)):
        live = {
            slot for slot, start in defined.items() if start <= index <= last_use[slot]
        }
        groups.append(tuple(sorted(live)))
    return tuple(groups)


# ---------------------------------------------------------------------------
# Planner
# ---------------------------------------------------------------------------


def _decline(reason: str) -> exc.BackendUnsupported:
    return exc.BackendUnsupported("cute", f"cute_mma_dag: {reason}")


def async_route_reason(
    env: CompileEnvironment, operand: Operand, source_cols: int | None = None
) -> str | None:
    """Why the operand's source tile cannot be staged with 16-byte
    ``cp.async`` packets straight from global memory (None: it can).  A
    pointwise operand's source is rewritten packet by packet: in place at
    the same dtype, or through a supported byte/16-bit/fp32 conversion.
    ``source_cols`` is the planner's resolved contiguous source width;
    configuration-free callers leave it unknown."""
    load = operand.load
    assert load is not None
    byte_conversion = load.dtype in (torch.int8, torch.uint8) and operand.dtype in (
        torch.float16,
        torch.bfloat16,
        torch.int8,
    )
    if (
        load.dtype != operand.dtype
        and torch.float32 not in (load.dtype, operand.dtype)
        and not byte_conversion
    ):
        return "the source tile dtype differs from the operand dtype"
    if source_cols is not None and source_cols * load.dtype.itemsize % 16:
        return "the source rows do not contain whole 16-byte packets"
    return async_tile_reason(env, load, operand.cols_pos)


def async_tile_reason(
    env: CompileEnvironment, load: Access, cols_pos: int
) -> str | None:
    """Why a 2-D tile whose tile dim ``cols_pos`` is the contiguous one
    cannot be staged with 16-byte ``cp.async`` packets (None: it can)."""
    from .memory_ops import cute_tensor_base_is_aligned

    es = load.dtype.itemsize
    if load.tile_dim_strides[cols_pos] != 1:
        return "the tile columns are not contiguous"
    if not cute_tensor_base_is_aligned(env, load.fake, 16, symbolic_sizes=True):
        return "the tensor base is not provably 16-byte aligned"
    for stride in load.strides:
        if stride != 1 and (stride * es) % 16:
            return "a non-contiguous stride is not a multiple of 16 bytes"
    return None


def staged_store_reason(env: CompileEnvironment, store: Store, bn: int) -> str | None:
    """Why a loop carry snapshot (``bn`` columns) cannot be written as
    16-byte packets from the shared staging tile (None: it can)."""
    from .memory_ops import cute_tensor_base_is_aligned

    if store.region != "loop" or store.source != "carry_in" or store.swap:
        return "only loop-entry snapshots are staged"
    access = store.access
    if access.row_map is not None:
        return "a folded store is written by the lanes holding its rows"
    if access.gather is not None:
        return "a store at computed rows is written by the lanes holding them"
    es = access.dtype.itemsize
    if access.tile_dim_strides[1] != 1 or (bn * es) % 16:
        return "the stored rows must be contiguous whole packets"
    if not cute_tensor_base_is_aligned(env, access.fake, 16, symbolic_sizes=True):
        return "the tensor base is not provably 16-byte aligned"
    for stride in access.strides:
        if stride != 1 and (stride * es) % 16:
            return "a non-contiguous stride is not a multiple of 16 bytes"
    return None


def declined_folded_tile_reason(
    env: CompileEnvironment, program: MmaDagProgram
) -> str | None:
    """Why ``plan_mma_dag`` declines every config of ``program`` over one of
    its folded operand tiles (one loaded through ``Access.row_map``; None:
    it declines none so, as far as the bound inputs tell), in either mode.
    The planner stages a folded tile by 16-byte packets or boxes or not at
    all: the synchronous lane loads address a row by one stride, which such
    a tile has not.  The reasons it cannot are the config-free half of
    ``async_route_reason``: the dtypes, the contiguous columns, and the base
    residues and strides the binding keys.  A pointwise or converting pass
    over a staged folded tile addresses an element of its source by two
    tile dims (``pass_source_dims``).  Rows padded under every config
    (``folded_rows_padded_at_every_config``: a head group that is not a
    power of two, or a group of four whose bucket or lead holds one token)
    are staged under a row predicate in the warp mode and as one box in
    tensor memory; neither takes a table of int64 indices (the warp emitter
    declines a predicated read of one, ``row_offset``, and a read through
    a table is a box per table row)."""
    for dot in program.dots:
        for operand in (dot.a, dot.b):
            load = operand.load
            if operand.kind == "frag" or load is None or load.row_map is None:
                continue
            reason = async_route_reason(env, operand)
            if reason is not None:
                return reason
            if (
                not operand.register_convert
                and (load.dtype != operand.dtype or operand.pointwise)
                and pass_source_dims(env, program, load.node) != 2
            ):
                return "a pass over a folded operand tile of other than two dims"
            if folded_rows_padded_at_every_config(env, program, load) and any(
                part.table is not None and part.table.dtype != torch.int32
                for part in load.row_map.parts
            ):
                return "padded folded rows read through a table of int64 indices"
    return None


def tensor_memory_folded_pass_reason(program: MmaDagProgram) -> str | None:
    """Why the tensor-memory mode lowers no config of ``program`` (None: no
    such reason; ``tcgen05_facts`` admits no program with one): a folded
    operand tile with row limits that a conversion or pointwise pass
    rewrites (a query scaled after its flatten).  The passes rewrite the
    landed box whole, and only the direct route zeroes the rows a limit
    drops; the synchronous route stages no folded tile (``plan_mma_dag``)."""
    for dot in program.dots:
        for operand in (dot.a, dot.b):
            load = operand.load
            if (
                operand.kind != "frag"
                and load is not None
                and load.row_map is not None
                and load.row_map.limits
                and not operand.register_convert
                and (load.dtype != operand.dtype or operand.pointwise)
            ):
                return (
                    "a tensor-memory pass over a folded tile does not apply "
                    "its row limit"
                )
    return None


def pass_source_dims(
    env: CompileEnvironment, program: MmaDagProgram, node: Node
) -> int:
    """How many dims of ``node``, the source tile of an operand's pointwise
    or converting pass, the pass addresses an element by
    (``MmaDagEmitterBase.tile_coords``, which takes two): every dim but
    those of one element and those of a leading tile axis.  The query of a
    head group, [q_block, G, head_dim], has three."""
    val = node.meta.get("val")
    assert isinstance(val, torch.Tensor)
    lead = {axis.block_id for axis in program.axes if axis.kind == AXIS_LEAD}
    dims = 0
    for size in val.shape:
        if isinstance(size, int) and size == 1:
            continue
        block_id = env.resolve_block_id(size)
        if block_id is not None and env.canonical_block_id(block_id) in lead:
            continue
        dims += 1
    return dims


def folded_rows_padded_at_every_config(
    env: CompileEnvironment, program: MmaDagProgram, access: Access
) -> bool:
    """Whether the folded rows of ``access`` (``RowMap``), ``multiplier *
    q_block`` for the configured block ``q_block``, are padded
    (``mma_dag_padded_row``) at every size the binding lets the block
    take: a multiplier that is not a power of two (``padded_folded_rows``),
    or four rows of a bucket whose blocks hold one token or of a block that
    a lead axis owns as well, which normalization pins to one row (as
    ``CuteMmaDagFacts.configured_ranges`` does)."""
    configured = access.dims[0].configured
    if access.row_map is None or configured is None:
        return False
    block_id, multiplier = configured
    if block_id not in env.config_spec.block_sizes.valid_block_ids():
        return False
    spec = env.config_spec.block_sizes.block_id_lookup(block_id)
    size, largest = spec.min_size, spec.max_size
    if any(
        axis.kind == AXIS_LEAD and axis.block_id == block_id for axis in program.axes
    ):
        size = largest = 1
    while size <= largest:
        if mma_dag_padded_row(multiplier * size) == multiplier * size:
            return False
        size *= 2
    return True


class MmaDagWitness(NamedTuple):
    """A config the owner lowers (``mma_dag_witness``): its mode, the
    sizes of its blocks, its warps and its stages."""

    mode: str
    sizes: dict[int, int]
    warps: int
    stages: int


def mma_dag_witness(facts: CuteMmaDagFacts) -> MmaDagWitness | None:
    """The first config of the program that the owner lowers at the bound
    inputs: one whose tiles, warps and stages ``mma_dag_config_reason``
    admits in a mode of the program, where the planner declines no folded
    operand tile at every config (``CuteMmaDagFacts.declined_folded_tiles``:
    a tile it cannot stage, or one whose pass it cannot address).  None:
    the owner lowers no config of it.

    The witnesses are the configs the normalizer and the seeds reach: the
    repair of a config that names no tile, warp count or stage depth
    (``mma_dag_repair``) in the warp mode and, where the program has one,
    the tensor-memory mode, then the first seed of either mode's ladder
    (``mma_dag_seed_configs``, ``tcgen05_seed_configs``), from which the
    seed planner ranks its seeds.  Without a witness neither the
    normalizer nor the seeds find a config the owner lowers: its admission
    refuses every tile of both modes (the registers or the tile shape, as
    for a small paged attention batch bound at static shapes).  The warp
    repair comes first: where it succeeds, the answer costs a fraction of
    a millisecond.  The warp repair only shrinks a tile (the tensor-memory
    one walks its ladders), so a ladder can hold alone: at head dim 512,
    32 query heads over one KV head at one page a loop (the repair's
    start) are a 32x16 fragment that eight warps cannot tile and four hold
    in no fewer than 144 registers a thread, where the warp ladder's two
    pages run at eight warps."""
    from .cute_mma_dag_tcgen05 import tcgen05_seed_configs

    if facts.declined_folded_tiles:
        return None
    tensor_memory = facts.tcgen05 is not None
    repaired = mma_dag_repair(facts, {}, None, None)
    if repaired is not None:
        return MmaDagWitness(MMA_DAG_WARP, *repaired)
    if tensor_memory:
        repaired = mma_dag_repair(facts, {}, None, None, MMA_DAG_TCGEN05)
        if repaired is not None:
            return MmaDagWitness(MMA_DAG_TCGEN05, *repaired)
    seeds = mma_dag_seed_configs(facts)
    if seeds:
        return MmaDagWitness(MMA_DAG_WARP, *seeds[0])
    if tensor_memory:
        seeds = tcgen05_seed_configs(facts)
        if seeds:
            return MmaDagWitness(MMA_DAG_TCGEN05, *seeds[0])
    return None


def mma_dag_lowers_some_config(facts: CuteMmaDagFacts) -> bool:
    """Whether the owner lowers some config of the program at the bound
    inputs: whether it has a witness (``CuteMmaDagFacts.witness``)."""
    return facts.witness is not None


def frag_register_route(
    *,
    role: str,
    logical_swap: bool,
    producer: tuple[int, int],
    consumer: tuple[int, int],
    k: int,
    layout_p: tuple[int, int],
    layout_c: tuple[int, int],
    elem_bytes: int = 2,
    per_iteration: bool = True,
) -> str | None:
    """The register route of a fragment operand (``producer`` / ``consumer``
    are the fragment shapes, ``layout_*`` their warp grids), or None when it
    must go through shared memory.

    Every lane of the consumer warp needs its operand words for the whole K
    extent, so the producer warp must own whole K rows of the fragment and
    the two warp grids must split the shared M / N extent identically:

    * A from ``[M, K]`` (``identity``): producer and consumer ``wn == 1`` with
      the same ``wm``;
    * B from ``[K, N]`` (``movmatrix``): producer and consumer ``wm == 1``
      with the same ``wn`` (each 8x8 block transposed in registers);
    * B from ``[N, K]`` (``identity``): producer ``wn == 1``, consumer ``wm ==
      1``, ``wm_p == wn_c``.

    An fp32 (tf32) operand takes the ``shuffle`` route in the same three
    shapes, but only when its exchange would be rewritten every iteration
    (``per_iteration``): a tile written once per CTA and read with ldmatrix
    costs less than shuffling the words again in every iteration.
    """
    rows_c, cols_c = consumer
    wm_p, wn_p = layout_p
    wm_c, wn_c = layout_c
    route: str | None = None
    if role == "a":
        if logical_swap:
            return None
        if producer == (rows_c, k) and wn_p == wn_c == 1 and wm_p == wm_c:
            route = ROUTE_IDENTITY
    elif not logical_swap:
        if producer == (k, cols_c) and wm_p == wm_c == 1 and wn_p == wn_c:
            route = ROUTE_MOVMATRIX
    elif producer == (cols_c, k) and wn_p == 1 and wm_c == 1 and wm_p == wn_c:
        route = ROUTE_IDENTITY
    if route is None or elem_bytes == 2:
        return route
    return ROUTE_SHUFFLE if per_iteration else None


def mma_dag_frag_edges(program: MmaDagProgram) -> tuple[FragEdgeFacts, ...]:
    """The fragment operands of the dots as facts, in program order (the
    planner maps the solver's routes back to the operands by this order)."""
    keys: dict[tuple[object, ...], int] = {}
    edges = []
    for dot in program.dots:
        for operand in (dot.a, dot.b):
            if operand.kind != "frag":
                continue
            assert operand.frag is not None
            edges.append(
                FragEdgeFacts(
                    role=operand.role,
                    logical_swap=operand.logical_swap,
                    producer=program.frag_slots[operand.frag],
                    consumer=dot.slot,
                    k=dot.k.index,
                    elem_bytes=operand.dtype.itemsize,
                    key=keys.setdefault(operand.chain_key, len(keys)),
                    # Written per iteration of some loop, or once per CTA.
                    region="loop"
                    if program.operand_frame(dot, operand) >= 0
                    else "epilogue",
                    in_loop=dot.loop >= 0,
                    hoisted=dot.loop >= 0 and program.operand_frame(dot, operand) == -1,
                    bound_mask=dot.k.loop >= 0
                    and program.loops[dot.k.loop].tile_end is not None
                    and bound_mask_operand(dot) is operand,
                )
            )
    return tuple(edges)


def mma_dag_square_layout(bm: int, bn: int, warps: int) -> tuple[int, int] | None:
    """``(wm, wn)`` of the squarest warp tile of a ``bm x bn`` fragment over
    ``warps`` warps (ties: fewer warps along M, so fewer warps convert the
    same B columns), or None when no grid tiles it."""
    if bm % 16 or bn % 8:
        return None
    best: tuple[tuple[float, int], tuple[int, int]] | None = None
    for wm in range(1, warps + 1):
        if warps % wm:
            continue
        wn = warps // wm
        if (bm // 16) % wm or (bn // 8) % wn:
            continue
        wtm, wtn = bm // wm, bn // wn
        key = (max(wtm, wtn) / min(wtm, wtn), wm)
        if best is None or key < best[0]:
            best = (key, (wm, wn))
    return None if best is None else best[1]


def mma_dag_layout_solution(
    facts: CuteMmaDagFacts, resolved: Sequence[int], warps: int
) -> tuple[Layouts, tuple[str, ...], int]:
    """The warp grid of every fragment shape, the route of every fragment
    operand (by ``facts.edges`` order) and the bytes exchanged through shared
    memory per loop iteration: among the M-first / N-first choices per
    shape, the combination that carries every vector reduction (its
    fragments split the vector's dim the same way) and exchanges the fewest
    bytes per iteration (ties: fewer exchanged tiles, then M-first).

    A program with int8 dots also weighs the squarest grid of each shape
    (``mma_dag_square_layout``) and takes it at equal violations, ahead of
    the exchanged bytes: its byte operands are rewritten in every warp's
    registers, and an M-first or N-first warp tile at eight warps holds one
    operand's fragments for the whole row or column of the tile (128 x 16
    or 16 x 128 at a 128 x 128 tile; 255 registers and spills where 64 x 32
    takes 245).  RTX 5080, int8 W4A8 linears at M = 4096 (gs 256), 128x128
    tiles, 8 warps, 2 stages, ``mbarrier`` slot release: qkv 1394 us on the
    2 x 4 grid; the lm_head projection (M = 1024) 8038 us against 29960 on
    the N-first grid's spills; a gate/up 128 x 64 tile's two accumulators
    take the 4 x 2 grid (6759 us against 10819 on 2 x 4)."""

    def partial(k: int) -> bool:
        """Whether some CTA's last trip over loop axis ``k`` is partial."""
        return any(
            loop.end is not None
            and loop.axis == k
            and not loop_trip_range(loop.end, facts.axes, resolved, k)[2]
            for loop in facts.loops
        )

    slot_shapes = [(resolved[rows], resolved[cols]) for rows, cols in facts.frags]
    shapes = sorted(set(slot_shapes))
    best: (
        tuple[tuple[int, int, int, int, int], Layouts, tuple[str, ...], int] | None
    ) = None
    candidates: list[tuple[int, Layouts]] = []
    for n_first in itertools.product((False, True), repeat=len(shapes)):
        layouts: Layouts = {}
        for shape, flag in zip(shapes, n_first, strict=True):
            layout = mma_dag_warp_layout(*shape, warps, n_first=flag)
            if layout is None:
                break
            layouts[shape] = layout
        if len(layouts) == len(shapes):
            # The square grids rank first among equal costs (``-1``).
            candidates.append((sum(n_first), layouts))
    square_first = False
    if facts.int8_dots:
        square = {shape: mma_dag_square_layout(*shape, warps) for shape in shapes}
        if all(layout is not None for layout in square.values()):
            candidates.insert(0, (-1, cast("Layouts", square)))
            square_first = True
    for tie, layouts in candidates:
        violations = mma_dag_vec_violations(facts, resolved, layouts, warps)
        routes: list[str] = []
        exchanged: set[int] = set()
        loop_bytes = 0
        for edge in facts.edges:
            producer = slot_shapes[edge.producer]
            consumer = slot_shapes[edge.consumer]
            route = (
                None
                if edge.bound_mask and partial(edge.k)
                else frag_register_route(
                    role=edge.role,
                    logical_swap=edge.logical_swap,
                    producer=producer,
                    consumer=consumer,
                    k=resolved[edge.k],
                    layout_p=layouts[producer],
                    layout_c=layouts[consumer],
                    elem_bytes=edge.elem_bytes,
                    per_iteration=edge.region == "loop",
                )
            )
            if route is None:
                route = ROUTE_EXCHANGE
                if edge.key not in exchanged:
                    exchanged.add(edge.key)
                    if edge.region == "loop":
                        loop_bytes += producer[0] * producer[1] * edge.elem_bytes
            routes.append(route)
        # (The square grid outranks exchanged bytes: an exchange costs a
        # pass over shared memory, a spilled fragment every MMA.)
        rank = 0 if tie == -1 or not square_first else 1
        cost = (violations, rank, loop_bytes, len(exchanged), tie)
        if best is None or cost < best[0]:
            best = (cost, layouts, tuple(routes), loop_bytes)
    assert best is not None
    return best[1], best[2], best[3]


def solve_mma_dag_layouts(
    program: MmaDagProgram,
    facts: CuteMmaDagFacts,
    plan_sizes: tuple[int, ...],
    warps: int,
) -> tuple[Layouts, dict[tuple[Node, str], str]]:
    """``mma_dag_layout_solution`` keyed by the program's operands."""
    layouts, routes, _bytes = mma_dag_layout_solution(facts, plan_sizes, warps)
    keyed: dict[tuple[Node, str], str] = {}
    index = 0
    for dot in program.dots:
        for operand in (dot.a, dot.b):
            if operand.kind == "frag":
                keyed[(dot.node, operand.role)] = routes[index]
                index += 1
    assert index == len(routes)
    return layouts, keyed


def fragment_along(program: MmaDagProgram, axis: Axis) -> bool:
    """Whether a fragment or a vector of ``program`` runs along ``axis``."""
    return any(axis in slot for slot in program.slots) or any(
        slot.axis is axis for slot in program.vec_slots
    )


def packets_end_at_the_bound(program: MmaDagProgram, axis: Axis) -> bool:
    """Whether the packets that ``program`` loads along ``axis`` leave out what lies
    past the bound of the axis' loop (``MmaDagPlan.partial_axes``)."""
    return fragment_along(program, axis) or any(
        access.gather is not None and access.dims[access.gather[0]] is axis
        for access in program.accesses
    )


def bound_mask_operand(dot: Dot) -> Operand | None:
    """The operand of ``dot`` whose elements past a K loop's bound are
    zeroed as it is written: a load operand its pointwise pass rewrites (A
    first), else a fragment operand, by its exchange (``emit_exchange``)."""
    for operand in (dot.a, dot.b):
        if (
            operand.kind == "load"
            and operand.pointwise
            # Its rows past the extent are not zero after the in-register
            # rewrite.
            and not operand.register_convert
        ):
            return operand
    return next((x for x in (dot.a, dot.b) if x.kind == "frag"), None)


def bound_packet_elements(program: MmaDagProgram, axis: Axis) -> int:
    """The most elements along K axis ``axis`` in one packet of the operand that
    no pass masks at a partial trip of the axis' loop (``bound_mask_operand``):
    the part of its tile past the bound is zeroed in shared memory, a packet at a
    time (``emit_bound_tail_zero``), so every CTA's bound must fall between two."""
    return max(
        (
            16 // operand.load.dtype.itemsize
            for dot in program.dots_along(axis)
            for operand in (dot.a, dot.b)
            if operand is not bound_mask_operand(dot)
            and operand.load is not None
            and axis in operand.load.tile_dims
            and operand.load.tile_dims.index(axis) != operand.rows_pos
        ),
        default=1,
    )


def mma_dag_bound_masks(
    program: MmaDagProgram, sizes: Sequence[int]
) -> dict[Node, str]:
    """The operand each dot over a varying-bound loop axis masks when the
    bound leaves some CTA a partial last trip at block ``sizes``
    (``bound_mask_operand``), which zeroes the elements at K positions past
    the bound.  ``BackendUnsupported`` when a
    dot has no such operand (the config cannot run exactly)."""
    masks: dict[Node, str] = {}
    for loop in program.loops:
        if loop.tile_end is None:
            continue
        (axis,) = loop.axes
        _lo, _hi, aligned = loop_trip_range(
            loop.tile_end, program.axes, sizes, axis.index
        )
        if aligned:
            continue
        for dot in program.dots:
            if dot.k is not axis:
                continue
            masked = bound_mask_operand(dot)
            if masked is not None:
                masks[dot.node] = masked.role
            else:
                raise _decline(
                    f"the bound of the loop over tile axis {axis.block_id} is not a"
                    f" multiple of its block size {sizes[axis.index]} in every CTA"
                    " and no operand pass of the dot can mask the partial trip"
                )
        elements = bound_packet_elements(program, axis)
        if not loop_end_multiple(loop.tile_end, program.axes, sizes, elements):
            raise _decline(
                f"the bound of the loop over tile axis {axis.block_id} is not a"
                f" multiple of the {elements} elements of a 16-byte packet of an"
                " operand in every CTA"
            )
    return masks


def mma_dag_derived_routes(
    env: CompileEnvironment, program: MmaDagProgram, loads_mode: str
) -> dict[Node, str]:
    """The warp planner's route of every derived value's tile load (by load
    node) under ``cute_mma_dag_loads=loads_mode``: ``DERIVED_SHARED`` or
    ``DERIVED_GLOBAL``."""
    routes: dict[Node, str] = {}
    for derived in program.derived:
        for access in derived.loads:
            # The derived value's tile rides the ring when it varies with
            # the value's own innermost loop and cp.async can stage it;
            # otherwise each lane loads its pairs from global memory at the
            # fragment coordinates.  A load node has one route, read by
            # every value that reads the tile: one that some reader loads
            # per lane is loaded per lane by all of them (staged for the
            # others, it would ride a ring it does not vary with, beside
            # its root-frame copy).
            if routes.get(access.node) == DERIVED_GLOBAL:
                continue
            routes[access.node] = (
                DERIVED_SHARED
                if (
                    program.ring_derived_load(derived, access)
                    or (
                        program.fixed_derived_load(derived, access)
                        and loads_mode == MMA_DAG_LOADS_TMA
                    )
                )
                and async_tile_reason(env, access, 1) is None
                else DERIVED_GLOBAL
            )
    return routes


def plan_mma_dag(graphs: Sequence[GraphInfo], config: object) -> MmaDagPlan | None:
    """The plan for ``config`` (None when the knob is off); raises
    ``BackendUnsupported`` when the knob is on but the kernel or the config
    cannot run the lowering."""
    from ..device_function import DeviceFunction

    get = cast("dict[str, object]", config).get  # pyrefly: ignore[missing-attribute]
    mode = get(MMA_DAG_KEY, MMA_DAG_OFF)
    if mode == MMA_DAG_OFF or mode is None:
        return None
    if mode not in (MMA_DAG_WARP, MMA_DAG_TCGEN05):
        raise _decline(f"unknown mode {mode!r}")
    if CompileEnvironment.current().config_spec.cute_mma_dag_phase_index is not None:
        from ..host_function import HostFunction
        from .materialized_fission_codegen import _region_graph_ids

        ir = HostFunction.current().device_ir
        if len(ir.root_ids) != 1:
            raise _decline("ordered MMA-DAG requires a projected single-root phase")
        region = _region_graph_ids(list(graphs), ir.root_ids[0])
        graphs = [graph for graph in graphs if graph.graph_id in region]
    program = match_mma_dag(
        graphs,
        resolve_block_size=DeviceFunction.current().resolved_block_size,
    )
    if program is None:
        raise _decline("the kernel is not an MMA dataflow program the owner lowers")
    df = DeviceFunction.current()
    env = CompileEnvironment.current()
    sizes_by_block: dict[int, object] = {}
    for axis in program.axes:
        if axis.kind in (AXIS_ROOT, AXIS_LOOP, AXIS_LEAD):
            sizes_by_block[axis.block_id] = df.resolved_block_size(axis.block_id)
        elif axis.configured is not None:
            source = axis.configured[0]
            sizes_by_block[source] = df.resolved_block_size(source)
    for axis in program.lead_axes:
        if sizes_by_block[axis.block_id] != (axis.size or 1):
            raise _decline("leading root tiles must have block size 1")
    warps = get(MMA_DAG_WARPS_KEY, MMA_DAG_DEFAULT_WARPS)
    stages = get(MMA_DAG_STAGES_KEY, MMA_DAG_DEFAULT_STAGES)
    store_mode = get(MMA_DAG_STORE_KEY, MMA_DAG_STORE_STAGED)
    exchange_mode = get(MMA_DAG_EXCHANGE_KEY, MMA_DAG_EXCHANGE_AUTO)
    pass_warps = get(MMA_DAG_PASS_WARPS_KEY, MMA_DAG_PASS_WARPS_OFF)
    loads_mode = get(MMA_DAG_LOADS_KEY, MMA_DAG_LOADS_TMA)
    cluster = get(MMA_DAG_CLUSTER_KEY, 1)
    split_mode = get(MMA_DAG_SPLIT_KEY, MMA_DAG_SPLIT_CLUSTER)
    aux_mode = get(MMA_DAG_AUX_KEY, MMA_DAG_AUX_REGISTER)
    derived_mode = get(MMA_DAG_DERIVED_KEY, MMA_DAG_DERIVED_EXCHANGE)
    if derived_mode not in MMA_DAG_DERIVED_CHOICES:
        raise _decline(
            f"{MMA_DAG_DERIVED_KEY} {derived_mode!r} must be one of {MMA_DAG_DERIVED_CHOICES}"
        )
    epilogue = get(MMA_DAG_EPILOGUE_KEY, MMA_DAG_EPILOGUE_ROW)
    if epilogue not in MMA_DAG_EPILOGUE_CHOICES:
        raise _decline(
            f"{MMA_DAG_EPILOGUE_KEY} {epilogue!r} must be one of {MMA_DAG_EPILOGUE_CHOICES}"
        )
    chain_groups = cast("int", get(MMA_DAG_CHAIN_GROUPS_KEY, 1))
    if (
        type(chain_groups) is not int
        or chain_groups not in MMA_DAG_CHAIN_GROUPS_CHOICES
    ):
        raise _decline(
            f"{MMA_DAG_CHAIN_GROUPS_KEY} {chain_groups!r} must be one of "
            f"{MMA_DAG_CHAIN_GROUPS_CHOICES}"
        )
    lookahead = get(MMA_DAG_LOOKAHEAD_KEY, MMA_DAG_LOOKAHEAD_OFF)
    if lookahead not in MMA_DAG_LOOKAHEAD_CHOICES:
        raise _decline(
            f"{MMA_DAG_LOOKAHEAD_KEY} {lookahead!r} must be one of {MMA_DAG_LOOKAHEAD_CHOICES}"
        )
    persistent = get(MMA_DAG_PERSISTENT_KEY, 0)
    if persistent not in MMA_DAG_PERSISTENT_CHOICES or type(persistent) is not int:
        raise _decline(
            f"{MMA_DAG_PERSISTENT_KEY} {persistent!r} must be one of {MMA_DAG_PERSISTENT_CHOICES}"
        )
    ring_prefetch = get(MMA_DAG_RING_PREFETCH_KEY, 0)
    if (
        ring_prefetch not in MMA_DAG_RING_PREFETCH_CHOICES
        or type(ring_prefetch) is not int
    ):
        raise _decline(
            f"{MMA_DAG_RING_PREFETCH_KEY} {ring_prefetch!r} must be one of {MMA_DAG_RING_PREFETCH_CHOICES}"
        )
    fixup_settle = get(MMA_DAG_FIXUP_SETTLE_KEY, MMA_DAG_FIXUP_SETTLE_DEFAULT)
    if (
        fixup_settle not in MMA_DAG_FIXUP_SETTLE_CHOICES
        or type(fixup_settle) is not int
    ):
        raise _decline(
            f"{MMA_DAG_FIXUP_SETTLE_KEY} {fixup_settle!r} must be one of {MMA_DAG_FIXUP_SETTLE_CHOICES}"
        )
    side = get(MMA_DAG_SIDE_KEY, MMA_DAG_SIDE_STAGED)
    if side not in MMA_DAG_SIDE_CHOICES:
        raise _decline(
            f"{MMA_DAG_SIDE_KEY} {side!r} must be one of {MMA_DAG_SIDE_CHOICES}"
        )
    facts = mma_dag_facts(program)
    if ring_prefetch:
        reason = mma_dag_ring_prefetch_reason(facts, cast("str", mode))
        if reason is not None:
            raise _decline(f"{MMA_DAG_RING_PREFETCH_KEY}: {reason}")
    if side != MMA_DAG_SIDE_STAGED:
        reason = mma_dag_side_reason(facts, cast("str", mode))
        if reason is not None:
            raise _decline(f"{MMA_DAG_SIDE_KEY}: {reason}")
    reason = apply_mma_dag_cluster(facts, sizes_by_block, cluster, split_mode)
    if reason is not None:
        raise _decline(reason)
    assert type(cluster) is int and isinstance(split_mode, str)
    pair = cluster > 1 and split_mode == MMA_DAG_SPLIT_PAIR
    if pass_warps in MMA_DAG_ATTENTION_PASS_WARPS:
        from .paged_attention_config import paged_attention_config_reason

        reason = paged_attention_config_reason(
            facts, sizes_by_block, cast("Mapping[str, object]", config)
        )
        if reason is not None:
            raise _decline(reason)
    if pass_warps not in MMA_DAG_PASS_WARPS_CHOICES:
        raise _decline(
            f"{MMA_DAG_PASS_WARPS_KEY} {pass_warps!r} must be one of {MMA_DAG_PASS_WARPS_CHOICES}"
        )
    reason = mma_dag_config_reason(
        facts,
        sizes_by_block,
        warps,
        stages,
        cast("str", mode),
        cast("str", derived_mode),
        epilogue=cast("str", epilogue),
        lookahead=cast("str", lookahead),
        aux=cast("str", aux_mode),
        persistent=persistent > 0,
        pass_warps=cast("str", pass_warps),
        chain_groups=chain_groups,
        pair=pair,
    )
    if reason is not None:
        raise _decline(reason)
    if store_mode not in MMA_DAG_STORE_ACCEPTED:
        raise _decline(
            f"{MMA_DAG_STORE_KEY} {store_mode!r} must be one of {MMA_DAG_STORE_ACCEPTED}"
        )
    if exchange_mode not in MMA_DAG_EXCHANGE_CHOICES:
        raise _decline(
            f"{MMA_DAG_EXCHANGE_KEY} {exchange_mode!r} must be one of {MMA_DAG_EXCHANGE_CHOICES}"
        )
    if loads_mode not in MMA_DAG_LOADS_CHOICES:
        raise _decline(
            f"{MMA_DAG_LOADS_KEY} {loads_mode!r} must be one of {MMA_DAG_LOADS_CHOICES}"
        )
    slot_release = get(MMA_DAG_SLOT_RELEASE_KEY, MMA_DAG_SLOT_RELEASE_BARRIER)
    if slot_release not in MMA_DAG_SLOT_RELEASE_CHOICES:
        raise _decline(
            f"{MMA_DAG_SLOT_RELEASE_KEY} {slot_release!r} must be one of "
            f"{MMA_DAG_SLOT_RELEASE_CHOICES}"
        )
    if slot_release == MMA_DAG_SLOT_RELEASE_MBARRIER and (
        mode != MMA_DAG_WARP
        or cast("int", stages) < 2
        or loads_mode != MMA_DAG_LOADS_TMA
    ):
        raise _decline(
            f"{MMA_DAG_SLOT_RELEASE_KEY}={slot_release!r} needs the warp mode's "
            "TMA ring at two stages or more"
        )
    unroll = get(MMA_DAG_UNROLL_KEY, 1)
    if unroll not in MMA_DAG_UNROLL_CHOICES or type(unroll) is not int:
        raise _decline(
            f"{MMA_DAG_UNROLL_KEY} {unroll!r} must be one of {MMA_DAG_UNROLL_CHOICES}"
        )
    if unroll != 1 and mode != MMA_DAG_WARP:
        raise _decline(f"{MMA_DAG_UNROLL_KEY}={unroll!r} needs the warp mode")
    if aux_mode not in MMA_DAG_AUX_CHOICES:
        raise _decline(
            f"{MMA_DAG_AUX_KEY} {aux_mode!r} must be one of {MMA_DAG_AUX_CHOICES}"
        )
    assert type(warps) is int and type(stages) is int
    if pass_warps != MMA_DAG_PASS_WARPS_OFF:
        reason = mma_dag_pass_warps_reason(
            facts,
            warps,
            stages,
            cast("str", mode),
            cast("str", pass_warps),
            cast("str", derived_mode),
        )
        if reason:
            raise _decline(f"{MMA_DAG_PASS_WARPS_KEY}: {reason}")
    if persistent:
        if mode != MMA_DAG_TCGEN05:
            raise _decline(f"{MMA_DAG_PERSISTENT_KEY} needs the tcgen05 mode")
        if cluster > 1:
            raise _decline(
                f"{MMA_DAG_PERSISTENT_KEY}: a persistent launch has no cluster split"
            )
        if (
            get("pid_type", "flat") != "persistent_interleaved"
            or get("num_sm_multiplier", 1) != persistent
        ):
            raise _decline(
                f"{MMA_DAG_PERSISTENT_KEY}={persistent} launches "
                f"persistent_interleaved program ids, {persistent} per SM"
            )
    elif get("pid_type", "flat") != "flat":
        raise _decline("the lowering needs the flat program-id grid")
    blocks = tuple(
        cast("int", facts.block_size(axis.index, sizes_by_block))
        for axis in program.axes
    )
    # The fragments of the warp mode are the block sizes padded to the MMA
    # atoms (``mma_dag_padded_sizes``); the tensor-memory mode keeps them.
    sizes = (
        tuple(mma_dag_padded_sizes(facts, blocks)) if mode == MMA_DAG_WARP else blocks
    )
    if pass_warps in MMA_DAG_ATTENTION_PASS_WARPS:
        from .analysis.paged_attention_match import match_paged_attention
        from .paged_attention_transport import plan_paged_attention_schedule

        # The proved attention topology keeps its state in registers/TMEM;
        # it does not allocate the generic renderer's derived-value layout.
        selected = MmaDagPlan(
            program=program,
            sizes=sizes,
            warps=warps,
            stages=stages,
            routes={},
            staged_stores=(),
            exchange_mode=cast("str", exchange_mode),
            compute=MMA_DAG_TCGEN05,
            blocks=blocks,
        )
        semantic = match_paged_attention(program)
        assert semantic is not None
        schedule = plan_paged_attention_schedule(
            env, semantic, selected, cast("Config", config)
        )
        if schedule is None:
            raise _decline("the selected plan cannot run the attention schedule")
        return dataclasses.replace(selected, attention=schedule)
    if mode == MMA_DAG_TCGEN05 and epilogue == MMA_DAG_EPILOGUE_CHAIN:
        from .cute_mma_dag_tcgen05_vertical import plan_tcgen05_vertical_chain

        if persistent:
            raise _decline(
                f"{MMA_DAG_EPILOGUE_KEY}={MMA_DAG_EPILOGUE_CHAIN!r} manages its "
                f"own persistent loop (set {MMA_DAG_PERSISTENT_KEY}=0)"
            )
        if ring_prefetch:
            # (``mma_dag_ring_prefetch_reason`` answers for the region
            # renderer, which lowers the same program under the other
            # epilogues.  The chain kernel is another emitter's: its six
            # warps are its roles, and its producer publishes no progress
            # word for a prefetch to follow.)
            raise _decline(
                f"{MMA_DAG_RING_PREFETCH_KEY}: the region renderer's prefetch "
                f"has no subject under {MMA_DAG_EPILOGUE_KEY}="
                f"{MMA_DAG_EPILOGUE_CHAIN!r}"
            )
        vc_plan = plan_tcgen05_vertical_chain(
            program, facts, sizes, stages, n_groups=chain_groups
        )
        return MmaDagPlan(
            program=program,
            sizes=sizes,
            warps=warps,
            stages=stages,
            routes={},
            staged_stores=(vc_plan.store,),
            exchange_mode=cast("str", exchange_mode),
            compute=MMA_DAG_TCGEN05,
            epilogue=MMA_DAG_EPILOGUE_CHAIN,
            vertical_chain=vc_plan,
            chain_groups=chain_groups,
            blocks=blocks,
        )
    layouts: Layouts = {}
    routes: dict[tuple[Node, str], str] = {}
    if mode == MMA_DAG_WARP:
        # (Tensor cores keep the fragments in memory of their own. There is no grid of
        # the warps then: 8 of them have none on a tile of 64 x 8.)
        layouts, routes = solve_mma_dag_layouts(program, facts, sizes, warps)
        if mma_dag_vec_violations(facts, sizes, layouts, warps):
            raise _decline("the warp layouts cannot carry a vector reduction")
    bound_masks = mma_dag_bound_masks(program, sizes)
    derived_routes = mma_dag_derived_routes(env, program, cast("str", loads_mode))
    for dot in program.dots:
        for operand in (dot.a, dot.b):
            if operand.kind == "frag":
                root = program.chain_root(operand)
                if (
                    derived_mode == MMA_DAG_DERIVED_PASS
                    and root is not None
                    and (
                        mode == MMA_DAG_TCGEN05
                        or all(
                            derived_routes[access.node] == DERIVED_SHARED
                            for access in program.chain_loads(root)
                        )
                    )
                ):
                    # The chain's tile is written from its staged sources
                    # (every one a ring tile; a source the lanes load keeps
                    # the exchange route); the warp layouts never see the
                    # fragment.  The tensor-memory planner checks its own
                    # aux tiles.
                    routes[(dot.node, operand.role)] = ROUTE_DERIVED
                elif mode == MMA_DAG_TCGEN05 or exchange_mode != MMA_DAG_EXCHANGE_AUTO:
                    routes[(dot.node, operand.role)] = ROUTE_EXCHANGE
                continue
            assert operand.load is not None
            source_cols = sizes[operand.load.tile_dims[operand.cols_pos].index]
            if operand.register_convert:
                # The tile holds the source bytes; the lanes rewrite their
                # fragment words (``Operand.register_convert``).
                if async_tile_reason(env, operand.load, operand.cols_pos) is not None:
                    raise _decline(
                        "a register-converted byte tile must stage whole packets"
                    )
                route = ROUTE_DIRECT
            elif async_route_reason(env, operand, source_cols) is not None:
                route = ROUTE_SYNC
            elif operand.load.dtype != operand.dtype:
                route = ROUTE_CONVERT
            elif operand.pointwise:
                route = ROUTE_INPLACE
            else:
                route = ROUTE_DIRECT
            row_map = operand.load.row_map
            if row_map is not None and route == ROUTE_SYNC:
                # The lane loads of the synchronous pass address a row by
                # one stride, which a folded tile has not.
                raise _decline(
                    "a folded operand tile is staged by packets or boxes: "
                    f"{async_route_reason(env, operand, source_cols)}"
                )
            if (
                row_map is not None
                and row_map.limits
                and mode == MMA_DAG_TCGEN05
                and route != ROUTE_DIRECT
            ):
                # The tensor-memory passes rewrite the landed box whole: the
                # rows a limit drops would reach the pointwise recipe (the
                # limit pass zeroes them on the direct route only).
                raise _decline(
                    "a tensor-memory pass over a folded tile does not apply "
                    "its row limit"
                )
            if (
                row_map is not None
                and route in (ROUTE_INPLACE, ROUTE_CONVERT)
                and pass_source_dims(env, program, operand.load.node) != 2
            ):
                # The passes address an element of their source by two tile
                # dims (``tile_coords``); a query folded from its tokens and
                # a head group, [q_block, G, head_dim], has three.
                raise _decline(
                    "a pass over a folded operand tile of other than two dims"
                )
            routes[(dot.node, operand.role)] = route
    staged = tuple(
        store
        for store in program.stores
        if store_mode in (MMA_DAG_STORE_STAGED, MMA_DAG_STORE_TMA)
        and staged_store_reason(
            env, store, sizes[program.slots[program.frag_slots[store.frag]][1].index]
        )
        is None
    )
    if mode == MMA_DAG_TCGEN05:
        from .cute_mma_dag_tcgen05 import plan_tcgen05

        tc = plan_tcgen05(
            program,
            facts,
            sizes,
            routes,
            warps,
            stages,
            # (The tensor-memory mode stores its staged tiles by TMA on its
            # own: ``tma`` is ``staged`` there.)
            MMA_DAG_STORE_DIRECT
            if store_mode == MMA_DAG_STORE_DIRECT
            else MMA_DAG_STORE_STAGED,
            pass_warps == MMA_DAG_PASS_WARPS_ON,
            cast("str", loads_mode),
            persistent=bool(persistent),
            derived_mode=cast("str", derived_mode),
            epilogue=cast("str", epilogue),
            lookahead=cast("str", lookahead),
            exchange_mode=cast("str", exchange_mode),
            mma_warp=pass_warps == MMA_DAG_PASS_WARPS_MMA,
            pair=pair,
            stage_side=side == MMA_DAG_SIDE_STAGED,
        )
        for loop in program.loops:
            if not loop.varying_end:
                continue
            assert loop.tile_end is not None
            # The tcgen05 emitters walk a static trip count: every CTA must
            # run the same, aligned number of trips (the bound equals the
            # axis extent at every root tile).
            (axis,) = loop.axes
            lo, hi, aligned = loop_trip_range(
                loop.tile_end, program.axes, sizes, axis.index
            )
            if not aligned:
                raise _decline(
                    "the tcgen05 mode runs a varying-bound loop only when every"
                    " CTA's bound is a multiple of the K block (no partial trip)"
                )
        return MmaDagPlan(
            program=program,
            sizes=sizes,
            warps=warps,
            stages=stages,
            routes=routes,
            staged_stores=tc.staged_stores,
            exchange_mode=cast("str", exchange_mode),
            compute=MMA_DAG_TCGEN05,
            tcgen05=tc,
            persistent=cast("int", persistent),
            cluster=cluster,
            split_axis=facts.split_axis if cluster > 1 else -1,
            split_mode=split_mode if cluster > 1 else MMA_DAG_SPLIT_CLUSTER,
            derived_mode=cast("str", derived_mode),
            epilogue=cast("str", epilogue),
            ring_prefetch=ring_prefetch,
            fixup_settle=fixup_settle,
            side=cast("str", side),
            mma_warp=tc.mma_warp,
        )
    # (The warp mode's: the tensor-memory mode stores through its own tiles.)
    element_stores = tuple(
        store
        for store in program.stores
        if store_mode in (MMA_DAG_STORE_STAGED, MMA_DAG_STORE_TMA)
        and element_store(store)
        and (
            store.access.dtype.itemsize != 1
            or packet_store(env, store, sizes[store.access.tile_dims[1].index])
        )
    )
    if element_stores and facts.smem_capacity:
        # The staging tiles take shared memory the estimate does not charge
        # (``CuteMmaDagFacts.element_staging``): where they would not fit
        # beside the rest, the stores go out from the fragments.
        staging_bytes = 0
        for store in element_stores:
            rows, cols = program.slots[program.frag_slots[store.frag]]
            staging_bytes += (
                sizes[rows.index] * sizes[cols.index] * store.access.dtype.itemsize
            )
        smem = mma_dag_warp_smem(
            facts,
            sizes,
            stages,
            warps,
            cast("str", derived_mode),
            cast("str", aux_mode),
            cast("str", exchange_mode),
            cast("str", store_mode),
            cast("str", loads_mode),
        )
        if smem + staging_bytes > facts.smem_capacity:
            element_stores = ()
    plan = MmaDagPlan(
        program=program,
        sizes=sizes,
        warps=warps,
        stages=stages,
        routes=routes,
        staged_stores=staged,
        element_stores=element_stores,
        exchange_mode=cast("str", exchange_mode),
        layouts=layouts,
        derived_routes=derived_routes,
        bound_masks=bound_masks,
        loads=cast("str", loads_mode),
        slot_release=cast("str", slot_release),
        unroll=unroll,
        blocks=blocks,
        derived_mode=cast("str", derived_mode),
        load_hints=mma_dag_load_hints(program, get("load_eviction_policies", [])),
        tma_stores=store_mode == MMA_DAG_STORE_TMA and bool(staged),
    )
    if aux_mode == MMA_DAG_AUX_RING:
        aux_rings, aux_bytes = mma_dag_aux_rings(plan)
        # The aux rings ride the loops' operand rings (the emitter issues
        # their copies with the ring tiles): the plan's loops (``ring_
        # operands`` / ``ring_derived``) must be the facts' (``mma_dag_ring_
        # loops``: the smem estimate the config was admitted on), and there
        # must be one.
        aux_loops = {record.loop for record in facts.aux_loads}
        if set(aux_rings) != aux_loops:
            raise _decline(
                f"{MMA_DAG_AUX_KEY}: the aux rings' loops {sorted(aux_rings)} "
                f"differ from the facts' {sorted(aux_loops)}"
            )
        if not aux_rings:
            raise _decline(
                f"{MMA_DAG_AUX_KEY}={aux_mode!r}: no side load varies with a loop "
                "whose ring stages a tile"
            )
        plan = dataclasses.replace(plan, aux_rings=aux_rings, aux_bytes=aux_bytes)
    if facts.smem_capacity and plan.smem_bytes > facts.smem_capacity:
        raise _decline(
            f"{plan.smem_bytes} B of shared memory exceed the capacity {facts.smem_capacity}"
        )
    return plan


def tma_tile_source(load: Access, cols_pos: int) -> bool:
    """Whether a 2-D tile of ``load`` (tile dim ``cols_pos`` contiguous) is
    one a tensor map can fetch: contiguous columns, every other stride a
    multiple of 16 bytes, and no windowed dim.  A bulk tensor copy lands
    the box whole, zero only past the tensor's bounds: the rows of a
    window at and past its runtime limit (``Window``) must load as zero,
    which the warp mode's packets do row by row (``emit_issue_tile``), so
    a windowed tile keeps its packets under ``cute_mma_dag_loads='tma'``.
    (The base alignment is a bind-time fact the emitter checks per config,
    through ``async_tile_reason``.)"""
    es = load.dtype.itemsize
    return (
        len(load.tile_dims) == 2
        and load.index_map is None
        and load.gather is None
        and not load.windows
        and load.tile_dim_strides[cols_pos] == 1
        and all(stride == 1 or (stride * es) % 16 == 0 for stride in load.strides)
    )


def mma_dag_fixed_derived(program: MmaDagProgram) -> bool:
    """Whether an epilogue value reads a loop-invariant 2-D tile with
    contiguous columns that no other value loads per lane (the alignment
    check is per config, the planner's; a tile one reader loads per lane
    every reader does, ``mma_dag_derived_routes``)."""
    per_lane = {
        access.node
        for derived in program.derived
        for access in derived.loads
        if not (
            program.ring_derived_load(derived, access)
            or program.fixed_derived_load(derived, access)
        )
    }
    return any(
        access.index_map is None
        and program.fixed_derived_load(derived, access)
        and access.tile_dim_strides[1] == 1
        and access.node not in per_lane
        for derived in program.derived
        for access in derived.loads
    )


def mma_dag_tma_ring(program: MmaDagProgram) -> bool:
    """Whether some innermost ring loop has a tile a tensor map can fetch
    (the subject of ``MMA_DAG_LOADS_KEY`` in the warp mode): a contiguous
    source with 16-byte strides.  The alignment, box and slot checks are per
    config, the emitter's (a tile failing them keeps its packets)."""
    for dot in program.dots:
        for operand in (dot.a, dot.b):
            load = operand.load
            if load is None or not program.is_ring(dot, operand):
                continue
            if tma_tile_source(load, operand.cols_pos):
                return True
    return any(
        program.ring_derived_load(derived, access) and tma_tile_source(access, 1)
        for derived in program.derived
        for access in derived.loads
    )


def mma_dag_release_ring(program: MmaDagProgram) -> bool:
    """Whether some innermost ring loop of a fixed bound can hand its slots
    back through mbarriers (``MMA_DAG_SLOT_RELEASE_MBARRIER``) whatever the
    config: its dots' ring operands are tiles a tensor map can fetch, read
    as loaded or rewritten in registers (``register_convert``), no dot of
    the loop takes a fragment operand (an exchange tile) and no derived
    value or side load rides the loop.  The emitter's own test
    (``slot_release_ring``) also checks the config's routes and tensor
    maps."""
    loops = {
        dot.loop
        for dot in program.dots
        if dot.loop >= 0 and program.loops[dot.loop].innermost
    }
    for index in sorted(loops):
        loop = program.loops[index]
        if loop.varying_end:
            continue
        dots = [dot for dot in program.dots if dot.loop == index]
        ring = [
            (dot, operand)
            for dot in dots
            for operand in (dot.a, dot.b)
            if operand.load is not None and program.is_ring(dot, operand)
        ]
        if not ring or any(
            operand.kind == "frag" or operand.aux_loads
            for dot in dots
            for operand in (dot.a, dot.b)
        ):
            continue
        if any(
            program.ring_derived_load(derived, access)
            for derived in program.derived
            for access in derived.loads
            if derived.loop == index
        ):
            continue
        if all(
            tma_tile_source(operand.load, operand.cols_pos)
            and (
                operand.register_convert
                or (not operand.pointwise and operand.load.dtype == operand.dtype)
            )
            for _dot, operand in ring
            if operand.load is not None
        ):
            return True
    return False


def mma_dag_tma_slots(program: MmaDagProgram) -> tuple[int, ...]:
    """The ``load_eviction_policies`` slots of the staged tile loads a tensor
    map may fetch under ``cute_mma_dag_loads='tma'`` (``mma_dag_tma_ring``'s
    per-load test: a ring operand's own tile -- not a converted operand's
    raw source; a byte tile rewritten in registers (``register_convert``)
    is the operand's own tile -- or a derived value's ring load, with
    contiguous columns and 16-byte strides; the emitter's alignment, box
    and slot checks are per config).  A hinted slot keeps its cp.async
    packets whatever the loads knob says (``plan_tma``), so a ``lane``
    config hinting every one of these slots renders the ``tma`` config's
    kernel: the normalizer pins the route to ``tma`` there."""
    slots: set[int] = set()
    for dot in program.dots:
        for operand in (dot.a, dot.b):
            load = operand.load
            if (
                load is None
                or load.eviction_slot is None
                or (load.dtype != operand.dtype and not operand.register_convert)
                or not program.is_ring(dot, operand)
            ):
                continue
            if tma_tile_source(load, operand.cols_pos):
                slots.add(load.eviction_slot)
    for derived in program.derived:
        for access in derived.loads:
            if (
                access.eviction_slot is not None
                and program.ring_derived_load(derived, access)
                and tma_tile_source(access, 1)
            ):
                slots.add(access.eviction_slot)
    return tuple(sorted(slots))


def mma_dag_aux_candidates(env: CompileEnvironment, program: MmaDagProgram) -> bool:
    """Whether some innermost ring loop of the bound inputs has a per-thread
    side load varying with the loop (the subject of ``MMA_DAG_AUX_KEY``:
    ``mma_dag_aux_loads``)."""
    return bool(mma_dag_aux_loads(env, program))


def aux_run_reason(env: CompileEnvironment, access: Access) -> str | None:
    """Why the elements of vector ``access`` one packet reads cannot be
    copied as 16-byte ``cp.async`` runs (None: they can): the vector must be
    contiguous and every run start 16-byte aligned."""
    from .memory_ops import cute_tensor_base_is_aligned

    es = access.dtype.itemsize
    if access.tile_dim_strides[0] != 1:
        return "the vector is not contiguous"
    if not cute_tensor_base_is_aligned(env, access.fake, 16, symbolic_sizes=True):
        return "the tensor base is not provably 16-byte aligned"
    for stride in access.strides:
        if stride != 1 and (stride * es) % 16:
            return "a non-contiguous stride is not a multiple of 16 bytes"
    return None


def mma_dag_aux_ring(
    env: CompileEnvironment,
    program: MmaDagProgram,
    loop: Loop,
    sizes: Sequence[int],
    threads: int,
    stages: int,
) -> AuxRing | None:
    """The side-load slots of innermost ring loop ``loop`` (None: it has
    none; ``mma_dag_aux_records`` names them), at ``offset`` 0 and a side
    tile of two slots (``mma_dag_aux_rings`` places the ring and sizes the
    tile to ``stages + 1``; ``stages`` sizes the per-thread cap alone): per
    pass operand (a load rewritten by a pointwise pass) and per aux load
    varying with the loop, an fp32 scalar
    or vector across the tile's packets takes an entry of the side tile
    (its block extent once per CTA, read by coordinate), a 16-bit scalar a
    word per thread, a 16-bit vector across the packets a word per packet
    the thread owns, one along the contiguous dim its block extent once per
    CTA (a word per packet element when its runs cannot be 16-byte copies
    or the dim may run ragged); the other fp32 side loads of the loop take
    side tile entries too."""
    records = mma_dag_aux_records(env, program, loop)
    if not records:
        return None
    words, vector_bytes, shared_bytes = mma_dag_aux_stage(
        [record for _node, record in records], sizes, threads
    )
    reason = mma_dag_aux_cap_reason(
        loop.index, words, vector_bytes, shared_bytes, threads, stages
    )
    if reason is not None:
        raise _decline(reason)
    runs: dict[Node, tuple[int, int, int]] = {}
    shared: dict[Node, tuple[int, int]] = {}
    run_offset = shared_offset = 0
    for node, record in records:
        if record.kind == "run" and node not in runs:
            es = record.operand_bytes
            run_elems = 16 // es
            run_bytes = run_elems * record.elem_bytes
            runs[node] = (run_elems, run_bytes, run_offset)
            run_offset += (sizes[record.along] * es // 16) * run_bytes
        elif record.kind == "shared" and node not in shared:
            elements = mma_dag_aux_elements(record, sizes)
            shared[node] = (elements, shared_offset)
            shared_offset += mma_dag_aux_tile_bytes(elements, record.elem_bytes)
    assert run_offset == vector_bytes and shared_offset == shared_bytes
    return AuxRing(0, words, vector_bytes, runs, threads, shared, shared_bytes)


def mma_dag_aux_rings(plan: MmaDagPlan) -> tuple[dict[int, AuxRing], int]:
    """The side-load slot regions of the plan's innermost ring loops, placed
    after the operand tiles (loop index -> ring: ``stages`` stages of words
    and runs, then the ``stages + 1`` side tile slots), and their total
    bytes."""
    env = CompileEnvironment.current()
    program = plan.program
    rings: dict[int, AuxRing] = {}
    base = plan.smem_bytes
    offset = base
    for loop in program.loops:
        if not loop.innermost:
            continue
        # The aux copies ride the issues of the emitter's ring.
        if not plan.has_async_tiles(loop.index):
            continue
        ring = mma_dag_aux_ring(
            env, program, loop, plan.sizes, plan.threads, plan.stages
        )
        if ring is None:
            continue
        offset = (offset + 127) // 128 * 128
        rings[loop.index] = dataclasses.replace(
            ring,
            offset=offset,
            shared_base=offset + ring.stage_bytes * plan.stages,
            shared_slots=plan.stages + 1,
        )
        offset += ring.total_bytes(plan.stages)
    return rings, (offset - base if rings else 0)


__all__ = [
    "AXIS_LEAD",
    "AXIS_LOOP",
    "AXIS_RDIM",
    "AXIS_ROOT",
    "DERIVED_GLOBAL",
    "DERIVED_SHARED",
    "MMA_DAG_AUX_CHOICES",
    "MMA_DAG_AUX_KEY",
    "MMA_DAG_AUX_MAX_BYTES",
    "MMA_DAG_AUX_REGISTER",
    "MMA_DAG_AUX_RING",
    "MMA_DAG_CHAIN_GROUPS_CHOICES",
    "MMA_DAG_CHAIN_GROUPS_KEY",
    "MMA_DAG_CLUSTER_CHOICES",
    "MMA_DAG_CLUSTER_KEY",
    "MMA_DAG_CLUSTER_MAX",
    "MMA_DAG_DEFAULT_STAGES",
    "MMA_DAG_DEFAULT_WARPS",
    "MMA_DAG_DERIVED_CHOICES",
    "MMA_DAG_DERIVED_EXCHANGE",
    "MMA_DAG_DERIVED_KEY",
    "MMA_DAG_DERIVED_PASS",
    "MMA_DAG_EPILOGUE_CHAIN",
    "MMA_DAG_EPILOGUE_CHOICES",
    "MMA_DAG_EPILOGUE_KEY",
    "MMA_DAG_EPILOGUE_ROW",
    "MMA_DAG_EPILOGUE_SPLIT",
    "MMA_DAG_EPILOGUE_STREAMED",
    "MMA_DAG_EPILOGUE_STREAM_COLS",
    "MMA_DAG_EXCHANGE_CHOICES",
    "MMA_DAG_EXCHANGE_KEY",
    "MMA_DAG_FIXUP_MAX_TILES",
    "MMA_DAG_HINTED_CP_ASYNC_CHECK",
    "MMA_DAG_KEY",
    "MMA_DAG_KEYS",
    "MMA_DAG_L2_CANONICAL",
    "MMA_DAG_L2_HINTS",
    "MMA_DAG_LOADS_CHOICES",
    "MMA_DAG_LOADS_KEY",
    "MMA_DAG_LOADS_LANE",
    "MMA_DAG_LOADS_TMA",
    "MMA_DAG_LOOKAHEAD_CHOICES",
    "MMA_DAG_LOOKAHEAD_KEY",
    "MMA_DAG_LOOKAHEAD_OFF",
    "MMA_DAG_LOOKAHEAD_ON",
    "MMA_DAG_MODES",
    "MMA_DAG_OFF",
    "MMA_DAG_ONE_STAGE_ASSEMBLER",
    "MMA_DAG_ONE_STAGE_MAX_UNROLL",
    "MMA_DAG_PASS_WARPS_CHOICES",
    "MMA_DAG_PASS_WARPS_KEY",
    "MMA_DAG_PASS_WARPS_OFF",
    "MMA_DAG_PASS_WARPS_ON",
    "MMA_DAG_PASS_WARP_STAGES",
    "MMA_DAG_SEED_STAGES",
    "MMA_DAG_SLOT_RELEASE_BARRIER",
    "MMA_DAG_SLOT_RELEASE_CHOICES",
    "MMA_DAG_SLOT_RELEASE_KEY",
    "MMA_DAG_SLOT_RELEASE_MBARRIER",
    "MMA_DAG_SMEM_CTA_RESERVED",
    "MMA_DAG_SPLIT_CHOICES",
    "MMA_DAG_SPLIT_CLUSTER",
    "MMA_DAG_SPLIT_FIXUP",
    "MMA_DAG_SPLIT_GRID",
    "MMA_DAG_SPLIT_KEY",
    "MMA_DAG_SPLIT_PAIR",
    "MMA_DAG_STAGES_KEY",
    "MMA_DAG_STAGE_CHOICES",
    "MMA_DAG_STORE_ACCEPTED",
    "MMA_DAG_STORE_CHOICES",
    "MMA_DAG_STORE_DIRECT",
    "MMA_DAG_STORE_KEY",
    "MMA_DAG_STORE_STAGED",
    "MMA_DAG_STORE_TMA",
    "MMA_DAG_TCGEN05",
    "MMA_DAG_TMEM_COLUMNS",
    "MMA_DAG_UNROLL_CHOICES",
    "MMA_DAG_UNROLL_KEY",
    "MMA_DAG_WARP",
    "MMA_DAG_WARPS_KEY",
    "MMA_DAG_WARP_CHOICES",
    "REGISTER_ROUTES",
    "ROUTE_CONVERT",
    "ROUTE_DERIVED",
    "ROUTE_DIRECT",
    "ROUTE_EXCHANGE",
    "ROUTE_IDENTITY",
    "ROUTE_INPLACE",
    "ROUTE_MOVMATRIX",
    "ROUTE_SHUFFLE",
    "ROUTE_SYNC",
    "Access",
    "AuxLoadFacts",
    "Axis",
    "Carry",
    "CuteMmaDagFacts",
    "Derived",
    "Dot",
    "FragEdgeFacts",
    "MmaDagPlan",
    "MmaDagProgram",
    "Operand",
    "Reason",
    "Store",
    "Subscript",
    "accumulator_coordinates",
    "apply_mma_dag_cluster",
    "async_route_reason",
    "async_tile_reason",
    "cluster_split_axis",
    "emulate_ldmatrix",
    "epilogue_knob_admitted",
    "fixup_admitted",
    "frag_register_route",
    "grid_root_axis",
    "ldmatrix_lane_address",
    "match_mma_dag",
    "mma_dag_aux_candidates",
    "mma_dag_aux_estimate",
    "mma_dag_aux_loads",
    "mma_dag_aux_reason",
    "mma_dag_aux_records",
    "mma_dag_aux_ring",
    "mma_dag_aux_rings",
    "mma_dag_aux_stage",
    "mma_dag_axis_base",
    "mma_dag_config_reason",
    "mma_dag_ctas_per_sm",
    "mma_dag_derived_routes",
    "mma_dag_facts",
    "mma_dag_frag_edges",
    "mma_dag_frag_regs",
    "mma_dag_layout_solution",
    "mma_dag_live_slots",
    "mma_dag_load_hints",
    "mma_dag_loads_choices",
    "mma_dag_pass_chains",
    "mma_dag_planned_smem",
    "mma_dag_repair",
    "mma_dag_ring_loops",
    "mma_dag_seed_configs",
    "mma_dag_seed_store",
    "mma_dag_seed_warps",
    "mma_dag_smem_estimate",
    "mma_dag_staged_loads",
    "mma_dag_tma_slots",
    "mma_dag_transient_regs",
    "mma_dag_warp_layout",
    "mma_dag_warp_smem",
    "pair_admitted",
    "pair_bind_reason",
    "plan_mma_dag",
    "solve_mma_dag_layouts",
    "staged_store_reason",
    "swizzled_chunk",
    "transposed_swizzled_chunk",
]
