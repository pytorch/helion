"""``torch.topk`` on Metal.

Each thread holds elements of the selected dimension, one per thread of the
dimension's thread axis, walked over a rolled reduction loop's chunks
(``reduction_loops``) or over a persistent dimension's lanes.  Selection runs
in two phases, both in :func:`site_msl`'s helpers:

- **SIMD segments.** The threads of a row that share a SIMD group (a
  *segment*: up to 32 lanes, consecutive on a contiguous axis, ``below``
  lanes apart on a strided one, a lane alone otherwise) keep one sorted list
  of the row's best ``k`` keys seen so far, slot ``t`` on the segment's lane
  ``t % W`` in register ``t // W``.  Each step every lane offers one
  element: a comparison with the list's ``k``-th value in the element's own
  type keeps the elements that can still enter (no element of a long row,
  once the list has filled with good ones), a ``simd_ballot`` collects them,
  and each is inserted by shifting the slots after its rank one lane up.
- **Merge.** The segments of a row write their lists to threadgroup memory,
  the row's first segment inserts them into its own, and writes the row's
  ``k`` results back, where every thread of the row reads the slots it holds
  of the outputs.

Keys order like torch compares the elements, by an unsigned image of their
bits: NaN above infinity, ``-0.0`` equal to ``0.0``, complemented for
``largest=False``; equal keys order by index, so the lowest index of a tie
comes first in either direction, and the values keep their elements' bits.

The launch layout, which picks the segments, is final only after codegen, so
the lowering registers a *site* (``TOPK_SITE_GLOBAL_PREFIX``) and
``metal_jit`` writes its helpers (:func:`site_msl`) and sizes its scratch
(:func:`site_scratch_slots`) from the launch.
"""

from __future__ import annotations

import ast
import dataclasses
import math
from typing import TYPE_CHECKING

import torch

from ... import exc
from ...language._tracing_ops import _if
from ..ast_extension import expr_from_string
from ..ast_extension import statement_from_string
from ..aten_lowering import _env_arg
from ..aten_lowering import topk_args
from ..aten_lowering import topk_lowering
from ..compile_environment import CompileEnvironment
from ..generate_ast import GenerateAST
from ..reduction_strategy import LoopedReductionStrategy
from ..reduction_strategy import ReductionStrategy
from ..tile_strategy import DeviceGridState
from ..tile_strategy import DeviceLoopState
from ._constants import MAX_THREADGROUP_MEMORY_BYTES
from ._constants import SIMD_WIDTH
from .backend import MetalBackend
from .lane_fold import LANE_JAM
from .lane_fold import LANE_ONCE
from .lane_fold import LANE_TOPK
from .lane_fold import MAX_LANE_COPIES
from .mpp_matmul import Graphs
from .mpp_matmul import check_uniform
from .padded_twin import padded_twin_owner
from .reduction import alloc_threadgroup_buffer
from .reduction import group_path
from .reduction import resolve_group
from .reduction_strategy import MetalPaddedTwinStrategy
from .reduction_strategy import MetalPersistentReductionStrategy

if TYPE_CHECKING:
    import sympy
    from torch.fx.node import Node

    from ..aten_lowering import LoweringContext
    from ..device_function import DeviceFunction

#: Prefix of the generated module-level globals describing a top-k site,
#: ``(site, axis, span, k, largest, dtype)``, for ``metal_jit``.
TOPK_SITE_GLOBAL_PREFIX = "_METAL_TOPK_SITE_"

#: Most threadgroup memory one site's merge rounds take; the segments of a
#: row merge in as many rounds as that leaves them.
_ROUND_BUDGET_BYTES = MAX_THREADGROUP_MEMORY_BYTES // 2

_INDEX_NONE = "0xffffffffu"

#: The fewest candidates a step merges with a bitonic network rather than by
#: inserting them one at a time.
_BULK_MIN = 4


@dataclasses.dataclass(frozen=True)
class _Type:
    """How a dtype's elements are keyed: the MSL type they compute in, the
    unsigned type holding their bits, the key type, the bit width and kind."""

    compute: str
    raw: str
    score: str
    bits: int
    kind: str  # "float", "signed" or "unsigned"
    infinity: int = 0

    def to_raw(self, v: str) -> str:
        if self.bits == 8:
            return f"ushort(as_type<uchar>({v}))"
        return f"as_type<{self.raw}>({v})"

    def from_raw(self, r: str) -> str:
        if self.bits == 8:
            return f"as_type<{self.compute}>(uchar({r}))"
        return f"as_type<{self.compute}>({r})"


_TYPES: dict[torch.dtype, _Type] = {
    torch.float16: _Type("half", "ushort", "uint", 16, "float", 0x7C00),
    torch.bfloat16: _Type("bfloat", "ushort", "uint", 16, "float", 0x7F80),
    torch.float32: _Type("float", "uint", "uint", 32, "float", 0x7F800000),
    torch.int8: _Type("char", "ushort", "uint", 8, "signed"),
    torch.uint8: _Type("uchar", "ushort", "uint", 8, "unsigned"),
    torch.int16: _Type("short", "ushort", "uint", 16, "signed"),
    torch.int32: _Type("int", "uint", "uint", 32, "signed"),
    torch.int64: _Type("long", "ulong", "ulong", 64, "signed"),
}

#: The MSL scalar bytes of each key and raw type, for scratch sizing.
_BYTES = {"ushort": 2, "uint": 4, "ulong": 8}

#: Shuffles of the key and raw types; Metal has no 64-bit SIMD shuffle.
TOPK_PREAMBLE = """
namespace helion_topk {
template <typename T>
inline T shfl(T v, ushort lane) {
  return ::metal::simd_shuffle(v, lane);
}
inline ulong shfl(ulong v, ushort lane) {
  uint2 p = as_type<uint2>(v);
  return as_type<ulong>(uint2(::metal::simd_shuffle(p.x, lane),
                              ::metal::simd_shuffle(p.y, lane)));
}
template <typename T>
inline T shfl_up(T v, ushort delta) {
  return ::metal::simd_shuffle_up(v, delta);
}
inline ulong shfl_up(ulong v, ushort delta) {
  uint2 p = as_type<uint2>(v);
  return as_type<ulong>(uint2(::metal::simd_shuffle_up(p.x, delta),
                              ::metal::simd_shuffle_up(p.y, delta)));
}
template <typename T>
inline T shfl_xor(T v, ushort mask) {
  return ::metal::simd_shuffle_xor(v, mask);
}
inline ulong shfl_xor(ulong v, ushort mask) {
  uint2 p = as_type<uint2>(v);
  return as_type<ulong>(uint2(::metal::simd_shuffle_xor(p.x, mask),
                              ::metal::simd_shuffle_xor(p.y, mask)));
}
inline uint ballot(bool b) {
  return static_cast<uint>(static_cast<ulong>(::metal::simd_ballot(b)));
}
}  // namespace helion_topk
"""


@dataclasses.dataclass(frozen=True)
class Layout:
    """Where a site's threads lie, from the launch's threadgroup size.

    The selected dim's threads are ``extent`` threads of ``axis``, ``below``
    lanes apart in launch order; ``span`` of them hold elements.  A row's
    threads that share a SIMD group form its segments, ``width`` lanes each,
    ``stride`` lanes apart; ``segments`` per row, ``rows`` rows.  No axis
    (``axis`` -1) puts each thread's row on that thread alone.
    """

    axis: int
    dims: tuple[int, int, int]
    span: int
    width: int
    stride: int

    @property
    def extent(self) -> int:
        return 1 if self.axis < 0 else self.dims[self.axis]

    @property
    def below(self) -> int:
        return 1 if self.axis < 0 else math.prod(self.dims[: self.axis])

    @property
    def segments(self) -> int:
        return self.extent // self.width

    @property
    def rows(self) -> int:
        return math.prod(self.dims) // self.extent

    @property
    def pattern(self) -> int:
        """The segment's lanes, as a mask shifted to its first lane."""
        return sum(1 << (j * self.stride) for j in range(self.width))


def layout(axis: int, span: int, dims: tuple[int, int, int]) -> Layout:
    """Split the selected dim's threads into SIMD segments.

    A contiguous power-of-two axis groups up to 32 consecutive lanes; a
    power-of-two axis above a power-of-two block of ``below`` lanes groups
    the lanes of each row ``below`` apart, up to ``32 // below`` of them, as
    the strided group reductions do (``reduction.group_path``).  Any other
    layout (``masked`` and ``shared_tree`` groups) keeps each lane alone.
    """
    if axis < 0:
        return Layout(axis, dims, 1, 1, 1)
    extent = dims[axis]
    below = math.prod(dims[:axis])
    path = group_path(axis, dims)
    if path == "contiguous":
        return Layout(axis, dims, span, min(extent, SIMD_WIDTH), 1)
    if (
        path == "strided"
        and below < SIMD_WIDTH
        and extent & (extent - 1) == 0
        and SIMD_WIDTH % below == 0
    ):
        return Layout(axis, dims, span, min(extent, SIMD_WIDTH // below), below)
    return Layout(axis, dims, span, 1, 1)


@dataclasses.dataclass(frozen=True)
class Site:
    """A top-k's codegen-time facts, as its module global carries them."""

    name: str
    axis: int
    span: int
    k: int
    largest: bool
    dtype: torch.dtype

    @property
    def type(self) -> _Type:
        return _TYPES[self.dtype]

    def rounds(self, lay: Layout) -> int:
        """The segments one merge round takes: as many of a row's segments,
        past its first, as fit the round budget, at least one."""
        if lay.segments == 1:
            return 1
        t = self.type
        entry = _BYTES[t.score] + 4 + _BYTES[t.raw]
        fit = _ROUND_BUDGET_BYTES // (lay.rows * self.k * entry)
        return max(1, min(lay.segments - 1, fit))


def site_scratch_slots(site: Site, lay: Layout, buffer: str) -> int:
    """The slots of a site's scratch ``buffer``: ``bound``, the row's shared
    bound; ``score``, ``index`` and ``raw``, each merge round's lists,
    ``rounds`` per row, which the index and raw buffers also reuse for the
    row's results."""
    if buffer == "bound":
        return lay.rows if _shares_bound(site) else 1
    if buffer == "score" and lay.segments == 1:
        return 1
    return lay.rows * site.rounds(lay) * site.k


def check_scratch(site: Site, lay: Layout) -> None:
    """Refuse a launch whose site's scratch alone overflows threadgroup
    memory: its rows' results and merge rounds and their shared bounds."""
    t = site.type
    sizes = {"score": _BYTES[t.score], "index": 4, "raw": _BYTES[t.raw], "bound": 4}
    need = sum(
        site_scratch_slots(site, lay, buffer) * size for buffer, size in sizes.items()
    )
    if need > MAX_THREADGROUP_MEMORY_BYTES:
        raise exc.BackendUnsupported(
            "metal",
            f"torch.topk's selection of {site.k} for each of the "
            f"threadgroup's {lay.rows} threads off the selected dim (its "
            "rows, and the threads of any other dim such as the results') "
            f"takes {need} bytes of threadgroup memory, more than Metal's "
            f"{MAX_THREADGROUP_MEMORY_BYTES} per threadgroup; give the "
            "kernel fewer rows per threadgroup (smaller tiles)",
        )


def _score_msl(t: _Type, largest: bool) -> str:
    """The body computing ``img``, the key of the bits ``r``."""
    ones = (1 << t.bits) - 1
    if t.kind == "float":
        sign = 1 << (t.bits - 1)
        img = (
            f"const {t.score} b = {t.score}(r);\n"
            f"  const {t.score} mag = b & {sign - 1:#x}u;\n"
            f"  const {t.score} img = mag == 0 ? {t.score}({sign:#x}u) : "
            f"(mag > {t.infinity:#x}u ? {t.score}({ones:#x}u) : "
            f"((b & {sign:#x}u) != 0 ? (b ^ {ones:#x}u) : (b | {sign:#x}u)));"
        )
    elif t.kind == "signed":
        sign = 1 << (t.bits - 1)
        suffix = "ul" if t.score == "ulong" else "u"
        img = f"const {t.score} img = ({t.score}(r) ^ {sign:#x}{suffix}) & {ones:#x}{suffix};"
    else:
        img = f"const {t.score} img = {t.score}(r);"
    if largest:
        return f"{img}\n  return img;"
    suffix = "ul" if t.score == "ulong" else "u"
    return f"{img}\n  return img ^ {ones:#x}{suffix};"


def _unscore_msl(t: _Type, largest: bool) -> str:
    """The body computing the value whose key is ``score``: the inverse of
    :func:`_score_msl` up to the zeros and NaNs, which a key merges."""
    ones = (1 << t.bits) - 1
    suffix = "ul" if t.score == "ulong" else "u"
    img = "score" if largest else f"(score ^ {ones:#x}{suffix})"
    if t.kind == "float":
        sign = 1 << (t.bits - 1)
        bits = (
            f"const {t.score} img = {img};\n"
            f"  const {t.raw} r = {t.raw}((img & {sign:#x}u) != 0 ? (img ^ {sign:#x}u) "
            f": (img ^ {ones:#x}u));"
        )
    elif t.kind == "signed":
        sign = 1 << (t.bits - 1)
        bits = f"const {t.raw} r = {t.raw}({img} ^ {sign:#x}{suffix});"
    else:
        bits = f"const {t.raw} r = {t.raw}({img});"
    return f"{bits}\n  return {t.from_raw('r')};"


def _pass_all(t: _Type, largest: bool) -> str:
    """The bound every element passes: an empty list's."""
    if t.kind == "float":
        return f"{t.compute}({'-' if largest else ''}INFINITY)"
    limit = "lowest" if largest else "max"
    return f"::metal::numeric_limits<{t.compute}>::{limit}()"


def _filter(t: _Type, largest: bool) -> str:
    """Whether ``v`` may enter a list whose ``k``-th value is ``s.tv``: never
    false for an element that would (NaN and ties included)."""
    if t.kind == "float":
        return "!(v < s.tv)" if largest else "!(v > s.tv)"
    return "v >= s.tv" if largest else "v <= s.tv"


def _shares_bound(site: Site) -> bool:
    """Whether a site's segments share a per-row bound through a threadgroup
    atomic: Metal's threadgroup atomics are 32-bit."""
    return site.type.score == "uint"


def site_msl(site: Site, lay: Layout) -> str:
    """The MSL helpers of one top-k site at launch layout ``lay``.

    A segment's list is sorted best first over its lanes and registers;
    ``tsc``/``tix`` are its ``k``-th key (the empty key while it holds fewer)
    and ``bsc`` the best bound known for the row's ``k``-th key: the larger
    of that key and the keys other segments published, through a
    threadgroup atomic, for theirs.  An element is offered only if it can
    still beat the bound (``tv``, the bound's value, in the element's own
    type).  A step with few such elements inserts them one at a time; one
    with more, when the list fits one register a lane, sorts them with a
    bitonic network and merges them in.
    """
    t = site.type
    n = site.name
    k, w, stride = site.k, lay.width, lay.stride
    slots = -(-k // w)
    tx, ty, _ = lay.dims
    sc, rw, ct = t.score, t.raw, t.compute
    rounds = site.rounds(lay)
    kth_reg, kth_lane = (k - 1) // w, ((k - 1) % w) * stride
    shared = _shares_bound(site)
    if lay.axis < 0:
        geometry = (
            "  s.pos = 0;\n"
            "  s.row = lin;\n"
            "  s.rank = 0;\n"
            "  s.seg = 0;\n"
            "  const uint base = lin % 32u;"
        )
        row = f"tid.x + {tx}u * (tid.y + {ty}u * tid.z)"
    else:
        below = lay.below
        geometry = (
            f"  s.pos = tid[{lay.axis}];\n"
            f"  s.row = {n}_row(tid);\n"
            f"  s.rank = s.pos % {w}u;\n"
            f"  s.seg = s.pos / {w}u;\n"
            f"  const uint base = lin % 32u - s.rank * {stride}u;"
        )
        row = (
            f"(tid.x + {tx}u * (tid.y + {ty}u * tid.z)) % {below}u + {below}u * "
            f"((tid.x + {tx}u * (tid.y + {ty}u * tid.z)) / {below * lay.extent}u)"
        )
    order = "largest" if site.largest else "smallest"
    pass_all = _pass_all(t, site.largest)
    if shared:
        bound_init = (
            "  if (s.pos == 0) {\n"
            "    bound[s.row] = 0;\n"
            "  }\n"
            "  ::metal::threadgroup_barrier(::metal::mem_flags::mem_threadgroup);"
        )
        bound_publish = (
            "    if (s.rank == 0) {\n"
            "      ::metal::atomic_fetch_max_explicit(\n"
            "          reinterpret_cast<threadgroup ::metal::atomic_uint*>(bound) + s.row,\n"
            "          s.tsc, ::metal::memory_order_relaxed);\n"
            "    }"
        )
        bound_read = (
            "  const uint shared_bound = ::metal::atomic_load_explicit(\n"
            "      reinterpret_cast<threadgroup ::metal::atomic_uint*>(bound) + s.row,\n"
            "      ::metal::memory_order_relaxed);\n"
            "  if (shared_bound > s.bsc) {\n"
            f"    s.bsc = shared_bound;\n"
            f"    s.tv = {n}_unscore(shared_bound);\n"
            "  }"
        )
    else:
        bound_init = bound_publish = bound_read = ""
    stages = []
    size = 2
    while size <= w:
        dist = size // 2
        while dist >= 1:
            stages.append((size, dist))
            dist //= 2
        size *= 2
    sort_steps = "\n".join(
        f"  c = {n}_exchange(c, s, {size}u, {dist}u, true);" for size, dist in stages
    )
    merge_steps = "\n".join(
        f"  m = {n}_exchange(m, s, {2 * w}u, {dist}u, false);"
        for dist in (2**e for e in reversed(range(w.bit_length() - 1)))
    )
    bulk = ""
    if slots == 1 and w > 1:
        bulk = f"""
struct {n}_key {{
  {sc} sc;
  uint ix;
  {rw} rw;
}};
// One compare-exchange of a bitonic network over a segment's lanes: the
// lane keeps the better of its key and its partner's (``size``, ``dist``:
// the network's stage) when it holds the stage's better slot.  ``up`` sorts
// worst first.
inline {n}_key {n}_exchange({n}_key a, thread const {n}_state& s, uint size, uint dist,
                            bool up) {{
  const ushort d = ushort(dist * {stride}u);
  {n}_key b;
  b.sc = helion_topk::shfl_xor(a.sc, d);
  b.ix = helion_topk::shfl_xor(a.ix, d);
  b.rw = helion_topk::shfl_xor(a.rw, d);
  const bool lower = (s.rank & dist) == 0;
  const bool first = (s.rank & size) == 0;
  const bool keep_better = (lower == first) != up;
  const bool a_better = {n}_better(a.sc, a.ix, b.sc, b.ix);
  return a_better == keep_better ? a : b;
}}
// Merge the step's candidates (each lane's, or the empty key where it
// passed nothing) into the list: sort them worst first, keep the better of
// each slot's key and the candidate facing it (the best {w} of both, a
// bitonic sequence), and sort that best first.
inline {n}_state {n}_bulk({n}_state s, {sc} cs, uint ci, {rw} cr, bool pass) {{
  {n}_key c;
  c.sc = pass ? cs : {sc}(0);
  c.ix = pass ? ci : {_INDEX_NONE};
  c.rw = pass ? cr : {rw}(0);
{sort_steps}
  {n}_key m;
  const bool mine = {n}_better(s.sc[0], s.ix[0], c.sc, c.ix);
  m.sc = mine ? s.sc[0] : c.sc;
  m.ix = mine ? s.ix[0] : c.ix;
  m.rw = mine ? s.rw[0] : c.rw;
{merge_steps}
  s.sc[0] = m.sc;
  s.ix[0] = m.ix;
  s.rw[0] = m.rw;
  return s;
}}"""
    bulk_call = (
        f"""  if (::metal::popcount(m) >= {_BULK_MIN}u) {{
    s = {n}_bulk(s, cs, ci, cr, pass);
    s.tsc = helion_topk::shfl(s.sc[{kth_reg}], s.kth);
    s.tix = helion_topk::shfl(s.ix[{kth_reg}], s.kth);
    return {n}_settle(s, bound);
  }}
"""
        if bulk
        else ""
    )
    return f"""
// torch.topk site {n}: the {order} {k} of {ct} elements; the
// selected dim's {lay.span} live threads of {lay.extent} on axis {lay.axis}
// form segments of {w} lanes {stride} apart, {lay.segments} per row, {lay.rows} rows.
struct {n}_state {{
  {sc} sc[{slots}];
  uint ix[{slots}];
  {rw} rw[{slots}];
  {sc} tsc;
  uint tix;
  {sc} bsc;
  {ct} tv;
  uint pos, row, rank, seg, mask;
  ushort last, kth;
}};
inline uint {n}_row(uint3 tid) {{
  return {row};
}}
inline {sc} {n}_score({rw} r) {{
  {_score_msl(t, site.largest)}
}}
inline {ct} {n}_unscore({sc} score) {{
  {_unscore_msl(t, site.largest)}
}}
inline bool {n}_better({sc} as, uint ai, {sc} bs, uint bi) {{
  return as > bs || (as == bs && ai < bi);
}}
inline {n}_state {n}_init(threadgroup uint* bound, uint3 tid) {{
  {n}_state s;
  const uint lin = tid.x + {tx}u * (tid.y + {ty}u * tid.z);
{geometry}
  s.last = ushort(base + {(w - 1) * stride}u);
  s.kth = ushort(base + {kth_lane}u);
  s.mask = {lay.pattern:#x}u << base;
  for (uint j = 0; j < {slots}u; ++j) {{
    s.sc[j] = 0;
    s.ix[j] = {_INDEX_NONE};
    s.rw[j] = 0;
  }}
  s.tsc = 0;
  s.tix = {_INDEX_NONE};
  s.bsc = 0;
  s.tv = {pass_all};
{bound_init}
  return s;
}}
// The list's new k-th key raises the bound, which other segments then read.
inline {n}_state {n}_settle({n}_state s, threadgroup uint* bound) {{
  if (s.tix != {_INDEX_NONE} && s.tsc > s.bsc) {{
    s.bsc = s.tsc;
    s.tv = {n}_unscore(s.tsc);
{bound_publish}
  }}
  return s;
}}
inline {n}_state {n}_insert({n}_state s, {sc} cs, uint ci, {rw} cr) {{
  uint at = 0;
  for (uint j = 0; j < {slots}u; ++j) {{
    const bool b = j * {w}u + s.rank < {k}u && {n}_better(s.sc[j], s.ix[j], cs, ci);
    at += ::metal::popcount(helion_topk::ballot(b) & s.mask);
  }}
  {sc} psc[{slots}];
  uint pix[{slots}];
  {rw} prw[{slots}];
  for (uint j = 0; j < {slots}u; ++j) {{
    psc[j] = helion_topk::shfl_up(s.sc[j], ushort({stride}));
    pix[j] = helion_topk::shfl_up(s.ix[j], ushort({stride}));
    prw[j] = helion_topk::shfl_up(s.rw[j], ushort({stride}));
    if (j > 0) {{
      const {sc} wsc = helion_topk::shfl(s.sc[j - 1], s.last);
      const uint wix = helion_topk::shfl(s.ix[j - 1], s.last);
      const {rw} wrw = helion_topk::shfl(s.rw[j - 1], s.last);
      if (s.rank == 0) {{
        psc[j] = wsc;
        pix[j] = wix;
        prw[j] = wrw;
      }}
    }}
  }}
  for (uint j = 0; j < {slots}u; ++j) {{
    const uint t = j * {w}u + s.rank;
    if (t == at) {{
      s.sc[j] = cs;
      s.ix[j] = ci;
      s.rw[j] = cr;
    }} else if (t > at) {{
      s.sc[j] = psc[j];
      s.ix[j] = pix[j];
      s.rw[j] = prw[j];
    }}
  }}
  s.tsc = helion_topk::shfl(s.sc[{kth_reg}], s.kth);
  s.tix = helion_topk::shfl(s.ix[{kth_reg}], s.kth);
  return s;
}}
{bulk}
// Insert the candidates of the lanes in ``m`` (``pass``: this lane's).
inline {n}_state {n}_winners({n}_state s, uint m, {sc} cs, uint ci, {rw} cr, bool pass,
                             threadgroup uint* bound) {{
{bulk_call}  while (m != 0u) {{
    const ushort lane = ushort(::metal::ctz(m));
    m &= m - 1u;
    const {sc} ws = helion_topk::shfl(cs, lane);
    const uint wi = helion_topk::shfl(ci, lane);
    const {rw} wr = helion_topk::shfl(cr, lane);
    if ({n}_better(ws, wi, s.tsc, s.tix)) {{
      s = {n}_insert(s, ws, wi, wr);
    }}
  }}
  return {n}_settle(s, bound);
}}
inline {n}_state {n}_push({n}_state s, {ct} v, uint i, bool ok, threadgroup uint* bound) {{
{bound_read}
  const bool pass = ok && s.pos < {lay.span}u && {_filter(t, site.largest)};
  const uint m = helion_topk::ballot(pass) & s.mask;
  if (m != 0u) {{
    const {rw} r = {t.to_raw("v")};
    s = {n}_winners(s, m, {n}_score(r), i, r, pass, bound);
  }}
  return s;
}}
inline {n}_state {n}_finish({n}_state s, threadgroup {sc}* tsc, threadgroup uint* tix,
                            threadgroup {rw}* trw, threadgroup uint* bound) {{
  ::metal::threadgroup_barrier(::metal::mem_flags::mem_threadgroup);
  for (uint first = 1; first < {lay.segments}u; first += {rounds}u) {{
    if (s.seg >= first && s.seg < first + {rounds}u) {{
      for (uint j = 0; j < {slots}u; ++j) {{
        const uint t = j * {w}u + s.rank;
        if (t < {k}u) {{
          const uint e = (s.row * {rounds}u + s.seg - first) * {k}u + t;
          tsc[e] = s.sc[j];
          tix[e] = s.ix[j];
          trw[e] = s.rw[j];
        }}
      }}
    }}
    ::metal::threadgroup_barrier(::metal::mem_flags::mem_threadgroup);
    if (s.seg == 0) {{
      const uint n = ::metal::min({rounds}u, {lay.segments}u - first) * {k}u;
      for (uint c0 = 0; c0 < n; c0 += {w}u) {{
        const uint c = c0 + s.rank;
        const uint e = s.row * {rounds * k}u + ::metal::min(c, n - 1u);
        const {sc} cs = tsc[e];
        const uint ci = tix[e];
        const {rw} cr = trw[e];
        const bool pass = c < n && ci != {_INDEX_NONE} && {n}_better(cs, ci, s.tsc, s.tix);
        const uint m = helion_topk::ballot(pass) & s.mask;
        if (m != 0u) {{
          s = {n}_winners(s, m, cs, ci, cr, pass, bound);
        }}
      }}
    }}
    ::metal::threadgroup_barrier(::metal::mem_flags::mem_threadgroup);
  }}
  if (s.seg == 0) {{
    for (uint j = 0; j < {slots}u; ++j) {{
      const uint t = j * {w}u + s.rank;
      if (t < {k}u) {{
        tix[s.row * {k}u + t] = s.ix[j];
        trw[s.row * {k}u + t] = s.rw[j];
      }}
    }}
  }}
  ::metal::threadgroup_barrier(::metal::mem_flags::mem_threadgroup);
  return s;
}}
// A thread past the results (a padded dim's) reads the last one, which its
// masked store drops.
inline {ct} {n}_read_value(threadgroup {rw}* trw, uint3 tid, uint j) {{
  const {rw} r = trw[{n}_row(tid) * {k}u + ::metal::min(j, {k - 1}u)];
  return {t.from_raw("r")};
}}
inline long {n}_read_index(threadgroup uint* tix, uint3 tid, uint j) {{
  return long(tix[{n}_row(tid) * {k}u + ::metal::min(j, {k - 1}u)]);
}}
"""


def _block_of_size(size: int | torch.SymInt) -> int | None:
    """The block a dim of ``size`` is held by: its own, or for a literal size
    the reduction block of that extent (``literal_dims``), a padded twin's
    owner for the twin."""
    block_id = CompileEnvironment.current().resolve_block_id(size)
    if block_id is not None and (owner := padded_twin_owner(block_id)) is not None:
        return owner
    return block_id


def _lane_loop(fn: DeviceFunction, block_id: int) -> tuple[str, int] | None:
    """The lane loop a persistent dim's lanes take and its trip count, if
    it has one."""
    strategy = fn.tile_strategy.block_id_to_strategy.get((block_id,))
    if isinstance(strategy, MetalPersistentReductionStrategy):
        return strategy.lane_loop()
    return None


def _refuse_counter_overflow(extent: sympy.Expr, block_size: int) -> None:
    """Refuse a rolled top-k whose loop counter could pass ``INT_MAX``.

    The printer's loop counters are ``int`` (KNOWN_GAPS.md,
    ``metal-loop-counter-overflows-int``): a loop over ``extent`` in steps of
    ``block_size`` ends with the counter at ``extent`` rounded up to a step.
    A symbolic extent, which could take any size at launch, is not rolled
    (``MetalBackend.rolls_topk``) and is refused here should one reach it.
    """
    if extent.is_Integer and -(-int(extent) // block_size) * block_size < 2**31:
        return
    raise exc.BackendUnsupported(
        "metal",
        f"torch.topk rolled over a dim of size {extent} in steps of "
        f"{block_size}: the loop's int counter could pass 2**31 - 1; leave "
        "the dimension persistent (reduction_loops=None)",
    )


@topk_lowering.register_codegen("metal")
def codegen_topk_metal(ctx: LoweringContext, node: Node) -> object:
    """``torch.topk(x, k, dim, largest, sorted)``: the module docstring's
    selection over the dim's threads, whatever ``sorted`` says (sorted
    output is always valid).

    The results go to threadgroup memory and each thread reads the slots of
    the ``k`` dim it holds: that dim is held by the reduction block of
    extent ``k`` (``literal_dims``), so a thread reads slot ``indices`` of
    that block, or slot 0 when ``k`` is 1.
    """
    source, k, dim, largest = topk_args(node)
    value = source.meta["val"]
    assert isinstance(value, torch.Tensor)
    env = CompileEnvironment.current()
    backend = env.backend
    assert isinstance(backend, MetalBackend)
    assert isinstance(ctx.cg, GenerateAST)
    if value.dtype not in _TYPES:
        raise exc.BackendUnsupported("metal", f"torch.topk of {value.dtype}")
    # No results to select (k=0): torch.topk returns empty tensors.
    zero = f"static_cast({_TYPES[value.dtype].compute}, 0)"
    empty = expr_from_string(zero), expr_from_string("static_cast(long, 0)")
    # A 0-dim source is refused before lowering (prepare_node_lowering).
    assert value.ndim > 0
    if k == 1 and value.shape[dim] == 1:
        # One element to select from: the value itself, at index 0.
        element = _env_arg(ctx, source)
        assert isinstance(element, ast.AST)
        return element, expr_from_string("static_cast(long, 0)")
    block_id = _block_of_size(value.shape[dim])
    loops = ctx.cg.active_device_loops.get(block_id) if block_id is not None else None
    if block_id is None or not loops:
        if k == 0:
            return empty
        raise exc.BackendUnsupported(
            "metal",
            f"torch.topk over dim {dim} of size {value.shape[dim]}, which no "
            "loop or ':' slice of the kernel spreads over threads",
        )
    loop_state = loops[-1]
    strategy = loop_state.strategy
    if isinstance(strategy, MetalPaddedTwinStrategy):
        strategy = strategy.owner()
        block_id = strategy.block_index
    fn = ctx.cg.device_function
    graphs = Graphs(ctx.cg.codegen_graphs)
    rolled = isinstance(strategy, LoopedReductionStrategy)
    if rolled:
        assert isinstance(strategy, LoopedReductionStrategy)
        _refuse_counter_overflow(
            env.specialize_expr(env.block_sizes[strategy.block_index].numel),
            strategy.block_size,
        )
    if k == 0:
        # After the guard: the loop the roller made for an empty selection
        # stays in the code.
        return empty
    if rolled and (owner := graphs.owner(node)) is not None and owner.target is _if:
        raise exc.BackendUnsupported(
            "metal",
            "torch.topk over a rolled dim (reduction_loops) under an if: "
            "its results, merged after the reduction loop, would be read "
            "inside it; leave the dimension persistent (reduction_loops=None)",
        )
    lane, lanes = None, 1
    if isinstance(strategy, ReductionStrategy):
        # A ':' slice's positions count from 0.
        position = strategy.argreduce_position_var()
        if isinstance(strategy, MetalPersistentReductionStrategy):
            lane, lanes = strategy.lane_loop() or (None, 1)
    else:
        # A tile's positions count from its first element, as torch.topk
        # counts them on the tile; a tile wider than its threads walks lanes.
        position = (
            f"(({ctx.cg.index_var(block_id)}) - ({ctx.cg.tile_begin_var(block_id)}))"
        )
        assert isinstance(loop_state, (DeviceGridState, DeviceLoopState))
        for var, extent in loop_state.lane_loops:
            if block_id in loop_state.lane_loop_block_ids.get(var, ()):
                lane, lanes = var, extent
    if lanes > MAX_LANE_COPIES:
        raise exc.BackendUnsupported(
            "metal",
            f"torch.topk over a dim walked in {lanes} lanes per thread: each "
            f"lane's push is a copy of its own (at most {MAX_LANE_COPIES}, as "
            "for a reduction's lane fold); give the dim more threads (more "
            "num_warps, smaller tiles) or roll it with reduction_loops",
        )

    def threaded(block: int) -> bool:
        return (fn.tile_strategy.thread_extent_for_block_id(block) or 1) > 1

    check_uniform(
        node,
        graphs,
        "torch.topk across threads (SIMD-group exchanges and threadgroup barriers)",
        threaded,
    )
    group = resolve_group(fn, strategy.block_size_var(block_id))
    if group is None or group.span <= 1:
        axis, span = -1, 1
    else:
        axis, span = group.axis, group.span
    site = fn.new_var("_topk")
    ctx.cg.module_statements.append(
        statement_from_string(
            f"{TOPK_SITE_GLOBAL_PREFIX}{site} = ({site!r}, {axis}, {span}, {k}, "
            f"{largest!r}, {str(value.dtype).removeprefix('torch.')!r})"
        )
    )
    t = _TYPES[value.dtype]
    scratch = {
        name: alloc_threadgroup_buffer(
            dtype, f"{site}.{name}", prefix=f"{site}_tg_{name}"
        )
        for name, dtype in (
            ("score", t.score),
            ("index", "uint"),
            ("raw", t.raw),
            ("bound", "uint"),
        )
    }
    state = fn.new_var(f"{site}_s")
    element = _env_arg(ctx, source)
    assert isinstance(element, ast.AST)
    mask = ctx.cg.mask_var(block_id)
    bound = scratch["bound"]
    push = statement_from_string(
        f"{state} = {site}_push({state}, static_cast({t.compute}, {{v}}), "
        f"static_cast(uint, {position}), {mask or 'True'}, {bound})",
        v=element,
    )
    init = statement_from_string(f"{state} = {site}_init({bound}, tid)")
    finish = statement_from_string(
        f"{state} = {site}_finish({state}, {scratch['score']}, "
        f"{scratch['index']}, {scratch['raw']}, {bound})"
    )
    out_block = None if k == 1 else _block_of_size(k)
    if k != 1 and out_block is None:
        raise exc.BackendUnsupported(
            "metal",
            f"torch.topk's {k} results: no reduction dim of extent {k} holds "
            "them; store them through a ':' slice of that extent",
        )
    slot = "0" if out_block is None else ctx.cg.index_var(out_block)
    reads_in = None if out_block is None else _lane_loop(fn, out_block)
    values = fn.new_var(f"{site}_values")
    indices = fn.new_var(f"{site}_indices")
    # The results' lane loop, when it is not the selection's own, would run
    # the selection once per lane: a jam unrolls it, or, past the copies a
    # jam may make, the selection runs in its first lane only.
    once = []
    if reads_in is not None and reads_in[0] != lane:
        results_lane, results_lanes = reads_in
        once = [
            statement_from_string(
                f"{LANE_JAM if results_lanes <= MAX_LANE_COPIES else LANE_ONCE}"
                f"({results_lane}, {state}, {site}_init)"
            )
        ]
    reads = [
        *once,
        statement_from_string(
            f"{values} = {site}_read_value({scratch['raw']}, tid, static_cast(uint, {slot}))"
        ),
        statement_from_string(
            f"{indices} = {site}_read_index({scratch['index']}, tid, static_cast(uint, {slot}))"
        ),
    ]
    if rolled:
        # A top-k whose results span the rolled dim keeps it persistent
        # (``ReductionRoller.is_reduction``).
        assert out_block != block_id
        assert isinstance(loop_state, DeviceLoopState)
        loop_state.outer_prefix.append(init)
        ctx.cg.add_statement(push)
        loop_state.outer_suffix.extend([finish, *reads])
    else:
        ctx.cg.add_statement(init)
        if lane is not None:
            ctx.cg.add_statement(
                statement_from_string(
                    f"{state} = {LANE_TOPK}({site}_push, {state}, "
                    f"static_cast({t.compute}, {{v}}), "
                    f"static_cast(uint, {position}), {mask or 'True'}, {bound}, {lane})",
                    v=element,
                )
            )
        else:
            ctx.cg.add_statement(push)
        ctx.cg.add_statement(finish)
        for read in reads:
            ctx.cg.add_statement(read)
    return expr_from_string(values), expr_from_string(indices)
