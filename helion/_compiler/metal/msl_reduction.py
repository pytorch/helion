"""MSL device-side reduction preamble for the Metal backend.

The heavy lifting is done by c10's SIMD-group reductions: Helion's copies of
them (``c10_helpers``), or Inductor's ``c10/metal/reduction_utils.h``, which
ships with PyTorch and is reachable from ``torch.mps.compile_shader``, for a
kernel that takes the headers.  They provide:

- ``c10::metal::simd_{sum,prod,max,min}`` -- 32-lane SIMD-group reductions with
  bfloat upcasting, a ``long`` fallback in the headers (Metal has no 64-bit
  SIMD reduction), and NaN propagation for floating-point min/max (but in
  a ``fast_math`` kernel that carries the copies, ``c10_helpers``'
  ``FAST_HELPERS``, which ignore a NaN).
- ``c10::metal::simd_arg{min,max}(value, index)`` (the headers) --
  ``simd_ballot``-based index selection returning a ``pair``.

This module wraps those helpers for Helion's needs: leading barriers make
threadgroup scratch reusable inside device loops, segmented butterflies isolate
sub-SIMD-group reductions, and argreductions compare carried global indices
rather than assuming that SIMD lane order is index order.

The one primitive it does *not* reuse is ``c10::metal::threadgroup_*``: that
helper re-reduces with a partially populated SIMD group, which the ``long``
emulation mis-handles.  ``HELION_TG_REDUCE`` below builds the same two-stage
reduction on top of ``helion_red``'s ``simd_*`` wrappers (``c10::metal``'s for
the numeric kinds, Metal's ``simd_any`` for votes); its second stage never
runs on a partially populated SIMD group.
"""

from __future__ import annotations

#: ``#include`` lines added to the MSL preamble when a kernel reduces and
#: takes torch's c10 headers (``c10_helpers``).
REDUCTION_INCLUDES: tuple[str, ...] = ("#include <c10/metal/reduction_utils.h>",)

#: The ``c10::metal`` helpers ``REDUCTION_PREAMBLE`` calls: the SIMD-group
#: reductions its macros paste (``simd_##NAME``) for sum, prod, max and min,
#: ``max``, ``min`` and ``simdgroup_size``.
REDUCTION_C10 = frozenset(
    {"simd_sum", "simd_prod", "simd_max", "simd_min", "max", "min", "simdgroup_size"}
)

#: Reduction kinds with a Metal group implementation.
SUPPORTED_REDUCTIONS = frozenset({"sum", "prod", "max", "min", "any"})
SUPPORTED_ARGREDUCTIONS = frozenset({"argmin", "argmax"})

#: MSL namespace holding Helion's reduction entry points.  Every reduction the
#: Metal backend emits goes through it -- including the ones that are a plain
#: forward to ``c10::metal`` -- so ``metal_jit`` can decide whether a kernel
#: needs the reduction preamble by looking for this single name.
REDUCTION_NAMESPACE = "helion_red"
COMPENSATED_SUM = "group_sum_compensated"
SINGLE_SCOPE_COMPENSATED_SUM = "group_sum_compensated_single_scope"
#: Their uniform-run forms (``UNIFORM_PREAMBLE``), the names
#: ``metal_jit._settle_uniform_sites`` gives them at a uniform site.
UNIFORM_COMPENSATED_SUM = "group_uniform_sum_compensated"
UNIFORM_SINGLE_SCOPE_COMPENSATED_SUM = "group_uniform_sum_compensated_single_scope"
COMPENSATED_SUMS = frozenset(
    {
        COMPENSATED_SUM,
        SINGLE_SCOPE_COMPENSATED_SUM,
        UNIFORM_COMPENSATED_SUM,
        UNIFORM_SINGLE_SCOPE_COMPENSATED_SUM,
    }
)

#: How ``helion_red::group_*`` lays out a group reduction, chosen per
#: reduction site by ``reduction.group_path`` once ``metal_jit`` knows the
#: launch.  The preamble names each as ``path_<name>`` with its index here.
GROUP_PATHS = ("contiguous", "strided", "masked", "shared_tree")

#: Group reductions of a value that is the same on every lane of a run of
#: ``below`` consecutive lanes, that is, whose operand has no dim on the thread
#: axes below the reduced one (``reduction.uniform_below``): the second stage
#: of a reduction over two thread axes, which reduces the first stage's
#: result.  ``strided_*`` reduces each run's lanes on their own, so every
#: thread folds one partial per SIMD group in sequence; these fold one copy
#: per run instead.  A butterfly folds the runs that share a SIMD group;
#: each SIMD group (or each run, where a run spans whole SIMD groups) then
#: writes one slot, and a SIMD reduction folds the slots, a tree rather than
#: strided_*'s sequence.  ``metal_jit`` renames a site's ``group_*`` call to
#: these only where its path is ``strided`` over more lanes than a SIMD group
#: (``_settle_uniform_sites``; within one SIMD group strided_*'s butterfly
#: already folds one copy per run).  ``group_uniform_*``'s fallback to
#: ``group_*`` off that path is only a guard.  ``metal_jit`` appends these to
#: the preamble of a kernel that calls them, so the MSL of other kernels is
#: unchanged.
UNIFORM_PREAMBLE = """
namespace helion_red {

#define HELION_UNIFORM_REDUCE(NAME, IDENTITY, COMBINE)                        \\
  template <typename T>                                                      \\
  inline T uniform_##NAME(threadgroup T* scratch, T v, uint lane, uint below, \\
                          uint size) {                                       \\
    constexpr uint w = ::c10::metal::simdgroup_size;                         \\
    for (uint off = below; off < w; off <<= 1) {                             \\
      T o = sxor(v, ushort(off));                                            \\
      v = (COMBINE);                                                         \\
    }                                                                        \\
    const uint stride = ::metal::max(below, w);                              \\
    ::metal::threadgroup_barrier(::metal::mem_flags::mem_threadgroup);       \\
    if (lane % stride == 0) {                                                \\
      scratch[lane / stride] = v;                                            \\
    }                                                                        \\
    ::metal::threadgroup_barrier(::metal::mem_flags::mem_threadgroup);       \\
    const uint first = (lane - lane % size) / stride;                        \\
    T slot = lane % w < size / stride ? scratch[first + lane % w]            \\
                                      : T(IDENTITY);                         \\
    return ::c10::metal::simd_##NAME(slot);                                  \\
  }                                                                          \\
  template <typename T>                                                      \\
  inline T group_uniform_##NAME(uint path, threadgroup T* scratch, T v,      \\
                                uint3 tid, uint axis, uint span, uint tx,     \\
                                uint ty, uint tz) {                           \\
    if (path != path_strided) {                                              \\
      return group_##NAME(path, scratch, v, tid, axis, span, tx, ty, tz);     \\
    }                                                                        \\
    const uint extent = axis == 0 ? tx : (axis == 1 ? ty : tz);              \\
    const uint below = axis == 0 ? 1 : (axis == 1 ? tx : tx * ty);            \\
    const uint lane = tid.x + tx * (tid.y + ty * tid.z);                     \\
    if (span < extent) {                                                     \\
      v = tid[axis] < span ? v : T(IDENTITY);                                \\
    }                                                                        \\
    return uniform_##NAME(scratch, v, lane, below, extent * below);          \\
  }
HELION_UNIFORM_REDUCE(sum, 0, v + o)
HELION_UNIFORM_REDUCE(prod, 1, v * o)
HELION_UNIFORM_REDUCE(max, max_identity<T>(), ::c10::metal::max(v, o))
HELION_UNIFORM_REDUCE(min, min_identity<T>(), ::c10::metal::min(v, o))
#undef HELION_UNIFORM_REDUCE

}  // namespace helion_red
""".strip()

REDUCTION_PREAMBLE = """
namespace helion_red {

@GROUP_PATHS@

// Whole-SIMD-group reductions, straight from Inductor.
#define HELION_SIMD_REDUCE(NAME)                                   \\
  template <typename T>                                            \\
  inline T simd_##NAME(T v) {                                      \\
    return ::c10::metal::simd_##NAME(v);                           \\
  }
HELION_SIMD_REDUCE(sum)
HELION_SIMD_REDUCE(prod)
HELION_SIMD_REDUCE(max)
HELION_SIMD_REDUCE(min)
#undef HELION_SIMD_REDUCE

// Bool reductions accumulate in int, since the segmented path shuffles values.
// Whole SIMD groups can still use Metal's native boolean vote.
template <typename T>
inline T simd_any(T v) {
  return T(::metal::simd_any(bool(v)));
}

// Metal has no 64-bit simd_shuffle_xor overload; shuffle the halves instead.
template <typename T>
inline T sxor(T v, ushort m) {
  return ::metal::simd_shuffle_xor(v, m);
}
inline long sxor(long v, ushort m) {
  uint2 p = as_type<uint2>(v);
  return as_type<long>(uint2(::metal::simd_shuffle_xor(p.x, m),
                             ::metal::simd_shuffle_xor(p.y, m)));
}
inline ulong sxor(ulong v, ushort m) {
  uint2 p = as_type<uint2>(v);
  return as_type<ulong>(uint2(::metal::simd_shuffle_xor(p.x, m),
                              ::metal::simd_shuffle_xor(p.y, m)));
}

// Butterfly over `span` contiguous lanes (a power of two dividing the SIMD
// width), leaving the group result in every lane of the group.  Used when a
// SIMD group holds more than one reduction group, where c10::metal::simd_*
// would fold unrelated groups together.
#define HELION_SEG_REDUCE(NAME, EXPR)                              \\
  template <typename T>                                            \\
  inline T seg_##NAME(T v, uint span) {                            \\
    for (uint off = span >> 1; off > 0; off >>= 1) {               \\
      T o = sxor(v, ushort(off));                                  \\
      v = (EXPR);                                                  \\
    }                                                              \\
    return v;                                                      \\
  }
HELION_SEG_REDUCE(sum, v + o)
HELION_SEG_REDUCE(prod, v * o)
HELION_SEG_REDUCE(max, ::c10::metal::max(v, o))
HELION_SEG_REDUCE(min, ::c10::metal::min(v, o))
HELION_SEG_REDUCE(any, v | o)
#undef HELION_SEG_REDUCE

// "Is this the extremum?" -- NaN counts as one, matching torch and
// c10::metal::simd_arg*.  The integral case has no NaN.
template <typename T>
inline bool is_extremum(T v, T best) {
  return v == best;
}
inline bool is_extremum(float v, float best) {
  return v == best || ::metal::isnan(v);
}
inline bool is_extremum(half v, half best) {
  return v == best || ::metal::isnan(v);
}
inline bool is_extremum(bfloat v, bfloat best) {
  return v == best || ::metal::isnan(float(v));
}

// Whole-SIMD-group argmin/argmax.  c10::metal::simd_arg* selects the first
// winning SIMD lane, which is only the lowest index when each lane carries its
// own lane index.  A rolled reduction instead carries the winner from several
// chunks, so reduce the value first and then the global candidate index.
#define HELION_SIMD_ARGREDUCE(NAME, VALUE_OP)                      \\
  template <typename T, typename I>                                \\
  inline I simd_##NAME(T v, I idx) {                               \\
    T best = ::c10::metal::simd_##VALUE_OP(v);                     \\
    I cand = is_extremum(v, best)                                  \\
                 ? idx                                             \\
                 : ::metal::numeric_limits<I>::max();              \\
    return ::c10::metal::simd_min(cand);                           \\
  }
HELION_SIMD_ARGREDUCE(argmax, max)
HELION_SIMD_ARGREDUCE(argmin, min)
#undef HELION_SIMD_ARGREDUCE

// Segmented argmin/argmax.  c10::metal::simd_arg* ballots over all 32 lanes,
// which would span several reduction groups when span < 32; reduce the value
// within the segment, then take the lowest index attaining it (torch's
// tie-break).
#define HELION_SEG_ARGREDUCE(NAME, VALUE_OP)                       \\
  template <typename T, typename I>                                \\
  inline I seg_##NAME(T v, I idx, uint span) {                     \\
    T best = seg_##VALUE_OP(v, span);                              \\
    I cand = is_extremum(v, best)                                  \\
                 ? idx                                             \\
                 : ::metal::numeric_limits<I>::max();              \\
    return seg_min(cand, span);                                    \\
  }
HELION_SEG_ARGREDUCE(argmax, max)
HELION_SEG_ARGREDUCE(argmin, min)
#undef HELION_SEG_ARGREDUCE

// max/min identities for masked positions and padded slots.  Floating
// reductions accumulate in float, whose identities are -inf/+inf, so an
// all-inf group returns inf rather than the finite extreme.  Integral
// types have no infinity and use lowest()/max().
template <typename T>
inline T max_identity() { return ::metal::numeric_limits<T>::lowest(); }
template <>
inline float max_identity<float>() { return -::metal::numeric_limits<float>::infinity(); }
template <typename T>
inline T min_identity() { return ::metal::numeric_limits<T>::max(); }
template <>
inline float min_identity<float>() { return ::metal::numeric_limits<float>::infinity(); }

// Cross-SIMD-group reduction, in two stages: every SIMD group folds its own
// lanes and writes one scratch slot, then every thread of the reduction group
// folds those slots itself, so the result needs no broadcast (and no third
// barrier).  Every thread reads the same slots in the same order, so they
// agree bit for bit.  Up to 4 slots (spans <= 128) a plain fold over the
// slots is fastest; beyond that, a SIMD reduction over them (at 8 slots the
// fold wins on some kernels and loses on others).
// ``size / 32`` is a constant at every call site, so the branch folds away.
//
// Deliberately not a forward to ``c10::metal::threadgroup_*``.  That helper
// guards its second stage with ``idx < ceil(size / 32)``, so a span of
// 64..512 re-reduces with only 2..16 of the 32 lanes live.  Metal has no
// 64-bit SIMD reduction, so c10 emulates the ``long`` case with
// ``simd_shuffle_and_fill_down``, whose fill is ``int2(0)`` -- the identity
// for sum and for nothing else.  An int64 ``amax`` over an all-negative span
// therefore returned 0.  Reading a padded slot instead keeps all 32 lanes
// live, which is correct for every dtype and costs one select.
//
// The leading barrier makes the scratch buffer safe to reuse across
// device-loop iterations: without it a fast thread's stage-1 write for
// iteration i+1 can clobber a slow thread's stage-2 read for iteration i.
#define HELION_TG_REDUCE(NAME, IDENTITY, COMBINE)                            \\
  template <typename T>                                                      \\
  inline T tg_##NAME(threadgroup T* buf, T v, uint idx, uint size) {         \\
    constexpr uint w = ::c10::metal::simdgroup_size;                         \\
    const uint groups = size / w;                                            \\
    ::metal::threadgroup_barrier(::metal::mem_flags::mem_threadgroup);       \\
    T part = simd_##NAME(v);                                                 \\
    if (idx % w == 0) {                                                      \\
      buf[idx / w] = part;                                                   \\
    }                                                                        \\
    ::metal::threadgroup_barrier(::metal::mem_flags::mem_threadgroup);       \\
    if (groups <= 4) {                                                       \\
      T acc = buf[0];                                                        \\
      for (uint g = 1; g < groups; ++g) {                                    \\
        T o = buf[g];                                                        \\
        acc = (COMBINE);                                                     \\
      }                                                                      \\
      return acc;                                                            \\
    }                                                                        \\
    const uint lane = idx % w;                                               \\
    T slot = lane < groups ? buf[lane] : T(IDENTITY);                        \\
    return simd_##NAME(slot);                                               \\
  }
HELION_TG_REDUCE(sum, 0, acc + o)
HELION_TG_REDUCE(prod, 1, acc * o)
HELION_TG_REDUCE(max, max_identity<T>(), ::c10::metal::max(acc, o))
HELION_TG_REDUCE(min, min_identity<T>(), ::c10::metal::min(acc, o))
HELION_TG_REDUCE(any, 0, acc | o)
#undef HELION_TG_REDUCE

// Reduction over runs of `span` consecutive lanes: the seg/simd/tg tier for
// that span.  `idx` is the lane's position in its run; `partials` (one slot
// per SIMD group) is only touched above the SIMD width, at the run's slice.
#define HELION_LANE_REDUCE(NAME)                                             \\
  template <typename T>                                                      \\
  inline T lanes_##NAME(threadgroup T* partials, T v, uint idx, uint span,   \\
                        uint simd_group) {                                   \\
    constexpr uint w = ::c10::metal::simdgroup_size;                         \\
    if (span < w) {                                                          \\
      return seg_##NAME(v, span);                                            \\
    }                                                                        \\
    if (span == w) {                                                         \\
      return simd_##NAME(v);                                                 \\
    }                                                                        \\
    const uint groups = span / w;                                            \\
    return tg_##NAME(partials + (simd_group / groups) * groups, v, idx, span); \\
  }
HELION_LANE_REDUCE(sum)
HELION_LANE_REDUCE(prod)
HELION_LANE_REDUCE(max)
HELION_LANE_REDUCE(min)
HELION_LANE_REDUCE(any)
#undef HELION_LANE_REDUCE

// Reduction over the runs of positions `below` apart in aligned groups of
// `size` lanes, for a power-of-two `below`.  A butterfly folds the lanes of a
// SIMD group that share a run.  Above the SIMD width each SIMD group writes one
// partial per run and every thread folds its own run's partials in order, so
// a run's threads agree bit for bit.  All runs share two barriers, where one
// collective per run would pay two each (CuTe's
// _cute_grouped_reduce_shared_columns makes the same trade).
#define HELION_STRIDED_REDUCE(NAME, COMBINE)                                 \\
  template <typename T>                                                      \\
  inline T strided_##NAME(threadgroup T* scratch, T v, uint lane, uint below, \\
                          uint size) {                                       \\
    constexpr uint w = ::c10::metal::simdgroup_size;                         \\
    for (uint off = below; off < ::metal::min(size, w); off <<= 1) {         \\
      T o = sxor(v, ushort(off));                                            \\
      v = (COMBINE);                                                         \\
    }                                                                        \\
    if (size <= w) {                                                         \\
      return v;                                                              \\
    }                                                                        \\
    const uint runs = ::metal::min(below, w);                                \\
    const uint stride = ::metal::max(below, w);                              \\
    ::metal::threadgroup_barrier(::metal::mem_flags::mem_threadgroup);       \\
    if (lane % w < runs) {                                                   \\
      scratch[lane / w * runs + lane % w] = v;                               \\
    }                                                                        \\
    ::metal::threadgroup_barrier(::metal::mem_flags::mem_threadgroup);       \\
    const uint base = lane - lane % size;                                    \\
    const uint first = base + lane % below;                                  \\
    v = scratch[first / w * runs + first % w];                               \\
    for (uint p = first + stride; p < base + size; p += stride) {            \\
      T o = scratch[p / w * runs + p % w];                                   \\
      v = (COMBINE);                                                         \\
    }                                                                        \\
    return v;                                                                \\
  }
HELION_STRIDED_REDUCE(sum, v + o)
HELION_STRIDED_REDUCE(prod, v * o)
HELION_STRIDED_REDUCE(max, ::c10::metal::max(v, o))
HELION_STRIDED_REDUCE(min, ::c10::metal::min(v, o))
HELION_STRIDED_REDUCE(any, v | o)
#undef HELION_STRIDED_REDUCE

// Reduce the launched axis. Non-contributing positions enter with the identity.
// Each thread retains its own row's result.  Rows a power of two apart take
// strided_* above; any other stride uses one masked ordinary collective per
// row, like CuTe's grouped helpers.
#define HELION_GROUP_REDUCE(NAME, IDENTITY, COMBINE)                          \\
  template <typename T>                                                      \\
  inline T group_##NAME(uint path, threadgroup T* scratch, T v, uint3 tid,    \\
                        uint axis, uint span, uint tx, uint ty, uint tz) {   \\
    constexpr uint w = ::c10::metal::simdgroup_size;                         \\
    const uint extent = axis == 0 ? tx : (axis == 1 ? ty : tz);              \\
    const uint below = axis == 0 ? 1 : (axis == 1 ? tx : tx * ty);            \\
    const uint lane = tid.x + tx * (tid.y + ty * tid.z);                     \\
    if (span < extent) {                                                    \\
      v = tid[axis] < span ? v : T(IDENTITY);                                \\
    }                                                                       \\
    if (path == path_contiguous) {                                           \\
      return lanes_##NAME(scratch, v, lane % extent, extent, lane / w);       \\
    }                                                                        \\
    const uint size = extent * below;                                        \\
    if (path == path_strided) {                                              \\
      return strided_##NAME(scratch, v, lane, below, size);                  \\
    }                                                                        \\
    const uint pos = lane % size;                                            \\
    const uint row = pos % below;                                            \\
    T selected = T(IDENTITY);                                                \\
    for (uint p = 0; p < below; ++p) {                                       \\
      T input = row == p ? v : T(IDENTITY);                                   \\
      T result;                                                              \\
      if (path == path_masked) {                                             \\
        result = lanes_##NAME(scratch, input, pos, size, lane / w);           \\
      } else {                                                               \\
        ::metal::threadgroup_barrier(::metal::mem_flags::mem_threadgroup);     \\
        scratch[lane] = input;                                               \\
        ::metal::threadgroup_barrier(::metal::mem_flags::mem_threadgroup);     \\
        for (uint stride = 1; stride < size; stride *= 2) {                  \\
          if (pos % (2 * stride) == 0 && pos + stride < size) {              \\
            T v = scratch[lane];                                            \\
            T o = scratch[lane + stride];                                   \\
            scratch[lane] = (COMBINE);                                       \\
          }                                                                  \\
          ::metal::threadgroup_barrier(::metal::mem_flags::mem_threadgroup);   \\
        }                                                                    \\
        result = scratch[lane - pos];                                        \\
      }                                                                      \\
      if (row == p) { selected = result; }                                   \\
    }                                                                        \\
    return selected;                                                         \\
  }
HELION_GROUP_REDUCE(sum, 0, v + o)
HELION_GROUP_REDUCE(prod, 1, v * o)
HELION_GROUP_REDUCE(max, max_identity<T>(), ::c10::metal::max(v, o))
HELION_GROUP_REDUCE(min, min_identity<T>(), ::c10::metal::min(v, o))
HELION_GROUP_REDUCE(any, 0, v | o)
#undef HELION_GROUP_REDUCE

// Argreductions compose the same collective twice. Masked identities cannot
// supply candidate indices, even when they tie a valid infinity.
#define HELION_GROUP_ARGREDUCE(NAME, VALUE_OP)                                \\
  template <typename T, typename I>                                          \\
  inline I group_##NAME(uint path, threadgroup T* vpartials,                 \\
                        threadgroup I* ipartials, T v, I i, uint3 tid,        \\
                        uint axis, uint span, uint tx, uint ty, uint tz) {   \\
    T best = group_##VALUE_OP(path, vpartials, v, tid, axis, span, tx, ty, tz);\\
    I cand = tid[axis] < span && is_extremum(v, best)                          \\
                 ? i : ::metal::numeric_limits<I>::max();                    \\
    return group_min(path, ipartials, cand, tid, axis, span, tx, ty, tz);      \\
  }
HELION_GROUP_ARGREDUCE(argmax, max)
HELION_GROUP_ARGREDUCE(argmin, min)
#undef HELION_GROUP_ARGREDUCE

}  // namespace helion_red
""".strip().replace(
    "@GROUP_PATHS@",
    "\n".join(
        f"constexpr constant uint path_{name} = {index};"
        for index, name in enumerate(GROUP_PATHS)
    ),
)

# Keep the original scalar preamble byte-for-byte for kernels without a pair
# reduction. Reuse its geometry and barriers when the pair is needed.
_PAIR_MERGE = """\
inline float pair_rounding_error(float a, float b, float sum) {
  #pragma clang fp reassociate(off)
  // FastTwoSum, with the larger-magnitude term first.
  return ::metal::abs(a) >= ::metal::abs(b) ? (a - sum) + b : (b - sum) + a;
}

inline float2 merge_sum_pair(float2 a, float2 b) {
  #pragma clang fp reassociate(off)
  float sum = a.x + b.x;
  // Match the ordinary high add for infinities, NaNs and overflow. Do not
  // recover a residual by subtracting an infinity from itself.
  if (!::metal::isfinite(sum)) {
    return float2(sum, 0.0f);
  }
  // Symmetric in a/b: butterfly partners must produce the same pair.
  float low = (a.y + b.y) + pair_rounding_error(a.x, b.x, sum);
  float hi = sum + low;
  return float2(hi, ::metal::isfinite(hi) ? pair_rounding_error(sum, low, hi) : 0.0f);
}

inline float2 sxor(float2 v, ushort offset) {
  return float2(sxor(v.x, offset), sxor(v.y, offset));
}
"""

COMPENSATED_REDUCTION_PREAMBLE = (
    REDUCTION_PREAMBLE.replace(
        "#undef HELION_SEG_REDUCE",
        _PAIR_MERGE
        + "HELION_SEG_REDUCE(sum_pair, merge_sum_pair(v, o))\n"
        + "#undef HELION_SEG_REDUCE\n\n"
        + "inline float2 simd_sum_pair(float2 v) {\n"
        + "  return seg_sum_pair(v, ::c10::metal::simdgroup_size);\n"
        + "}",
    )
    .replace(
        "#undef HELION_TG_REDUCE",
        "HELION_TG_REDUCE(sum_pair, 0, merge_sum_pair(acc, o))\n"
        "#undef HELION_TG_REDUCE",
    )
    .replace(
        "#undef HELION_LANE_REDUCE",
        "HELION_LANE_REDUCE(sum_pair)\n#undef HELION_LANE_REDUCE",
    )
    .replace(
        "#undef HELION_STRIDED_REDUCE",
        "HELION_STRIDED_REDUCE(sum_pair, merge_sum_pair(v, o))\n"
        "#undef HELION_STRIDED_REDUCE",
    )
    .replace(
        "#undef HELION_GROUP_REDUCE",
        "HELION_GROUP_REDUCE(sum_pair, 0, merge_sum_pair(v, o))\n"
        "#undef HELION_GROUP_REDUCE\n\n"
        # ``UNIFORM_PREAMBLE`` adds the pair's uniform-run forms after this.
        "#define HELION_PAIR_REDUCTIONS 1\n\n@COMPENSATED_HELPERS@",
    )
)


def _compensated_helper(name: str, cold: str) -> str:
    return (
        f"inline float {name}(uint path, threadgroup float2* scratch,\n"
        "    threadgroup float* scalar, threadgroup uint* votes, float2 v,\n"
        "    uint3 tid, uint axis, uint span, uint tx, uint ty, uint tz) {\n"
        "  #pragma clang fp reassociate(off)\n"
        "  constexpr uint w = ::c10::metal::simdgroup_size;\n"
        "  uint extent = axis == 0 ? tx : (axis == 1 ? ty : tz);\n"
        "  uint below = axis == 0 ? 1 : (axis == 1 ? tx : tx * ty);\n"
        "  // At most extent active pairs. Their combined magnitude is at\n"
        "  // most FLT_MAX / 4, leaving headroom for rounded intermediates.\n"
        "  float limit = ::metal::numeric_limits<float>::max() / (8.0f * float(extent));\n"
        "  bool lane_risk = tid[axis] < span &&\n"
        "      !(::metal::abs(v.x) <= limit && ::metal::abs(v.y) <= limit);\n"
        "  bool risk = ::metal::simd_any(lane_risk);\n"
        "  if (path == path_shared_tree || extent * below > w) {\n"
        "    // These collectives contain workgroup barriers. Reuse the\n"
        "    // vote slots only after all readers from the last call finish.\n"
        "    uint lane = tid.x + tx * (tid.y + ty * tid.z);\n"
        "    ::metal::threadgroup_barrier(::metal::mem_flags::mem_threadgroup);\n"
        "    if (lane % w == 0) { votes[lane / w] = uint(risk); }\n"
        "    ::metal::threadgroup_barrier(::metal::mem_flags::mem_threadgroup);\n"
        "    uint any_risk = 0;\n"
        "    for (uint i = 0; i < tx * ty * tz / w; ++i) { any_risk |= votes[i]; }\n"
        "    risk = any_risk != 0;\n"
        "  }\n"
        + cold
        + "  float2 sum = group_sum_pair(path, scratch, v, tid, axis, span, tx, ty, tz);\n"
        "  return sum.x + sum.y;\n"
        "}"
    )


_SHARED_SCOPE_FALLBACK = """\
  if (risk) {
    // The broad vote synchronizes entry; it must not select the
    // numerical result for other logical reductions sharing lanes.
    bool group_risk = group_max(path, scalar, lane_risk ? 1.0f : 0.0f,
                               tid, axis, span, tx, ty, tz) > 0.0f;
    float legacy = group_sum(path, scalar, v.x, tid, axis, span, tx, ty, tz);
    // All participants reach the pair collective, even on a risky
    // logical group. Mask only operands, never barrier participation.
    float2 pair = group_sum_pair(path, scratch, group_risk ? float2(0) : v,
                                 tid, axis, span, tx, ty, tz);
    return group_risk ? legacy : pair.x + pair.y;
  }
"""


_SINGLE_SCOPE_FALLBACK = "  if (risk) { return group_sum(path, scalar, v.x, tid, axis, span, tx, ty, tz); }\n"


def compensated_reduction_preamble(names: set[str]) -> str:
    """The reduction preamble with the compensated sums ``names`` calls; a
    uniform-run form (``UNIFORM_PREAMBLE``) counts as its plain one."""
    names = {name.replace("group_uniform_", "group_") for name in names}
    helpers = []
    if COMPENSATED_SUM in names:
        helpers.append(_compensated_helper(COMPENSATED_SUM, _SHARED_SCOPE_FALLBACK))
    if SINGLE_SCOPE_COMPENSATED_SUM in names:
        helpers.append(
            _compensated_helper(SINGLE_SCOPE_COMPENSATED_SUM, _SINGLE_SCOPE_FALLBACK)
        )
    return COMPENSATED_REDUCTION_PREAMBLE.replace(
        "@COMPENSATED_HELPERS@", "\n\n".join(helpers)
    )


def _uniform_form(helper: str) -> str:
    """``helper``, a compensated sum, with each collective it calls in its
    uniform-run form: every operand it reduces (the pair, the risk vote, the
    plain fallback's value) is uniform where its own operand is."""
    for name in ("sum_compensated", "sum_pair", "sum", "max"):
        helper = helper.replace(f" group_{name}(", f" group_uniform_{name}(")
    return helper


# The compensated pair's uniform-run forms, for a kernel that calls both
# (``HELION_PAIR_REDUCTIONS``): ``uniform_*`` and ``group_uniform_*`` above,
# with the pair merge and its SIMD reduction.
UNIFORM_PREAMBLE += f"""

#ifdef HELION_PAIR_REDUCTIONS
namespace helion_red {{

inline float2 uniform_sum_pair(threadgroup float2* scratch, float2 v, uint lane,
                               uint below, uint size) {{
  constexpr uint w = ::c10::metal::simdgroup_size;
  for (uint off = below; off < w; off <<= 1) {{
    float2 o = sxor(v, ushort(off));
    v = merge_sum_pair(v, o);
  }}
  const uint stride = ::metal::max(below, w);
  ::metal::threadgroup_barrier(::metal::mem_flags::mem_threadgroup);
  if (lane % stride == 0) {{
    scratch[lane / stride] = v;
  }}
  ::metal::threadgroup_barrier(::metal::mem_flags::mem_threadgroup);
  const uint first = (lane - lane % size) / stride;
  float2 slot = lane % w < size / stride ? scratch[first + lane % w]
                                         : float2(0.0f);
  return simd_sum_pair(slot);
}}

inline float2 group_uniform_sum_pair(uint path, threadgroup float2* scratch,
                                     float2 v, uint3 tid, uint axis, uint span,
                                     uint tx, uint ty, uint tz) {{
  if (path != path_strided) {{
    return group_sum_pair(path, scratch, v, tid, axis, span, tx, ty, tz);
  }}
  const uint extent = axis == 0 ? tx : (axis == 1 ? ty : tz);
  const uint below = axis == 0 ? 1 : (axis == 1 ? tx : tx * ty);
  const uint lane = tid.x + tx * (tid.y + ty * tid.z);
  if (span < extent) {{
    v = tid[axis] < span ? v : float2(0.0f);
  }}
  return uniform_sum_pair(scratch, v, lane, below, extent * below);
}}

{_uniform_form(_compensated_helper(UNIFORM_COMPENSATED_SUM, _SHARED_SCOPE_FALLBACK))}

{_uniform_form(_compensated_helper(UNIFORM_SINGLE_SCOPE_COMPENSATED_SUM, _SINGLE_SCOPE_FALLBACK))}

}}  // namespace helion_red
#endif"""
