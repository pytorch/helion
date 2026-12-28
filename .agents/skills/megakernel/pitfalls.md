# Megakernel pitfalls

These are the mistakes that cost the most time when building Helion
megakernels. Each could plausibly happen again on a new model. Each entry
gives the symptom, the cause, and what to do. The most dangerous ones fail
silently: the kernel runs and gives correct results, but a feature you rely
on is gone.

## Silent loss of a feature

**Ring loads fall back to pointer loads, or shared memory blows up.**

- Cause: a call to a user Python function in the kernel's host code, even a
  helper whose result is unused. Helion cannot see into it, so it assumes the
  call may have changed every tensor the host code allocated before it, and
  drops the layout facts their TMA descriptors need. A
  `HostCallDropsTensorDescriptors` warning names the call.
- Fix: make such calls before the first allocation, or move them into the
  caller and pass the result as an argument. Builtins such as `max()` are
  fine.

**A tensor gets no descriptor.**

- Cause: an argument is a view at a nonzero storage offset (for example
  `kv[..., 128:]`), or two arguments are views of one storage.
- Fix: pass one buffer at offset 0, and select the part with an index
  dimension inside the kernel.

**A config entry has no effect.**

- Cause: some entries cannot apply and are dropped, some with a
  `ConfigRequestDropped` warning and some silently (knobs.md lists them).
  The compiler also regenerates quietly without lanes, shared slots, step
  groups or the publisher when they cannot apply.
- Fix: verify every structural entry in the generated code, and read the
  `HELION_LOGS=megakernel` lines. Remove entries that never apply, so the
  config stays truthful.

**A loop silently loses warp specialization.**

- Cause: the intra-loop barrier walk could not prove a loop's stores apart
  across iterations, so the loop takes a barrier between iterations and its
  `range_warp_specializes` entry is reset. Stores at constant offsets from
  a loaded start are proven apart when the loop has an unmasked access that
  bounds its trip count, or a masked one whose mask is the single
  comparison `index < bound` of its own index (signed dtype, a bound fixed
  for the loop's run). A second mask condition, a mask on other values, a
  carried start or a per-iteration bound pins the loop. One odd width did
  this to the ML4 indexer: T=32 128K 71.5 vs 55.7 us/launch.
- Fix: write ragged-edge masks in that single-comparison form, and check
  the generated code at odd widths.

**The whole ring disappears and every root runs several times slower.**

- Cause: hand-written synchronization in a ring root, such as an inline-asm
  spin or code that depends on the result of an acquire-release atomic. The
  typical case is a "last arriver does the merge or finalize" join.
- Fix: let the compiler order roots, and express the join differently: an
  `hl.barrier()` before the consumer root, a merge in the next root's
  epilogue, or FP32 atomic sums into a zeroed buffer (which make the
  summation order nondeterministic).

**Positional config lists bind to the wrong loop or op.**

- Cause: a loop was moved, a load added, or a `static_range` count changed.
  Every later slot of `block_sizes`, `indexing` and the `range_*` lists then
  rebinds silently, ring loads lose their descriptors, and you measure an
  artifact.
- Fix: derive these lists from tensor and loop names at bind time, and
  re-check them after every restructuring.

**A served "ours" arm is actually stock.**

- Cause: the serving framework swallowed an import or patch error, or a
  width threshold or default environment value routed some batch sizes to
  the stock path.
- Fix: refuse to start when a covered piece is disabled, raise during graph
  capture when a covered piece would fall back, and fail benchmark arms that
  show no megakernel engagement on every rank.

## Dependencies that come out coarser than expected

`HELION_LOGS=megakernel` tells you when an edge became a whole-root barrier,
and names the store and load that caused it. The usual causes:

- **Subscripts the analysis cannot bound.** Complicated index arithmetic
  (mixed-radix forms such as `n // 32`, `n % 32 // 8`, `n % 8`), or separate
  views of one buffer at different storage offsets. Rewrite the subscript in
  a simple affine form (a tile index, or `base + hl.arange(n)`), and index
  the parent tensor rather than an offset view.
- **Mismatched tiles or padded rows.** If the producer and consumer tile one
  axis differently, or the consumer reads padding rows no producer writes,
  the edge degrades to a barrier. Align the block sizes, and have the
  producer write the padding rows (for example, duplicate the last valid
  row).

## Index math and memory safety

**Crash or wrong rows only after long serving.**

- Cause: an int32 value loaded from a table (a cache slot, a page id) is
  multiplied by a row stride in int32 and wraps. Slots are often allocated
  in ascending order, so this can surface only after millions of tokens.
- Fix: cast loaded indices to int64 before scaling, and test with indices
  whose product with the row stride passes 2^31.

**The kernel is much slower in situ than in the module bench.**

- Cause: one argument with more than 2^31 elements switches the whole
  kernel to 64-bit index math. Small benchmark pools hide this.
- Fix: benchmark with served-size pools, and keep large pools on
  descriptor-based (TMA) access where possible.

**Hangs or corruption in some unrelated part of the model.**

- Cause: scratch state (counters, per-chunk statistics) is not reset
  between launches, so a stale value produces stray stores, sometimes at
  negative offsets, into a neighboring live allocation. Sanitizers do not
  see stores into live allocations, and the Gluon backend has no device
  asserts.
- Fix: reset scratch every launch, and read only the chunks you own. In any
  hang, check for stray stores first.

**Wrong or slow gathered rows.**

- Cause: TMA row gathers do not mask, and out-of-bounds rows cost more than
  real reads.
- Fix: give every unused lane a distinct in-bounds row (for example its own
  position) and mask the result instead. Pointing all of them at one row
  makes a hot spot.

**Step times of milliseconds at some batch sizes.**

- Cause: graph-padded rows routed nowhere, so a consumer polled for data no
  producer would write. It hangs, or stalls until an armed wait deadline
  fires.
- Fix: give padded rows valid inputs (for example the first row's routing),
  so every expected producer task runs.

**Loads became scalar.**

- Cause: index arithmetic changed and lost contiguity, for example through
  signed division and modulo, or broadcast tricks like adding `0 * arange`.
- Fix: after any index-math change, check SASS load and store widths.

## Synchronization

- **Odd cluster sizes waste SMs** (knobs.md, `cross_loop_dsmem`). Cluster
  size comes from the source's split, so choose splits that give even sizes.
- **Any fence makes every release expensive.** One `fence.sc`,
  `fence.acq_rel` or `membar` anywhere in the kernel turns relaxed `REDG`
  releases into returning `ATOMG` atomics. Count them in SASS after any
  synchronization change, and don't add fences or acquire-release atomics in
  source.
- **A wait inside a short constant loop serializes it.** The loop then stays
  rolled and pays one L2 round trip per iteration. When the producers finish
  before the loop starts anyway, restructure so a single wait sits before the
  loop.
- **An atomic inside an inner `hl.tile` loop publishes every iteration.**
  Split the work with `hl.static_range` instead, so the publication happens
  once per task.

## Registers and code size

- **Spills move with unrelated changes.** Values computed before warp
  specialization are live in every partition, so tight worker budgets push
  reloads into the body's hot loop (knobs.md, `worker_registers`).
- **Large FP32 tiles in the body spill.** Score tiles and wide accumulators
  are typical, and the reloads slow other roots' code. The
  `OversizedThreadTensor` warning flags extreme cases. Use more warps,
  smaller tiles, or a different task shape.
- **Code size is a tax.** Unrolled per-peer loops, giant straight-line roots
  and duplicated bodies grow the text. Roots far from the start of the text
  are fetched cold, and layout alone shifts timing. Keep loops rolled with
  runtime trip counts and avoid duplicate copies of a body.
- **`num_warps` changes reduction order** (knobs.md). Moving a load can also
  change layouts and therefore summation order. Report which images stay
  bitwise.

## Language limits to design around

- **Roots cannot be optional.** An `hl.tile` loop must be at the top level of
  the kernel; a host `if` around a root raises `NestedGridLoop`. Guard the
  root's body with an `hl.constexpr` flag instead. The emptied root still
  dispatches its tasks and shifts placement, so give it a minimal task count
  when disabled (for example a 1-task extent).
- **Helpers are traced with fake tensors.** They cannot contain `hl.tile`
  loops or data-dependent `if`s; keep both in the kernel body. Inside a
  helper, read with `hl.load` / `hl.store`: a subscript there is torch
  indexing on a fake tensor.
- **Module-level constants are runtime values.** A module-level integer or
  float reaches the kernel as a runtime scalar, not a constant. Where a tile
  extent, `hl.arange` size or `hl.static_range` count needs a constant, use a
  literal in the body, a size read from a tensor, or an `hl.constexpr`
  parameter.
- **Write size-dependent choices as arithmetic.** Under dynamic shapes, a
  Python `if` on a size, even a specialized one, can merge its two outcomes
  into an unknown symbol. Integer arithmetic on the size stays exact.
- **Prefetch-only roots order nothing.** Later stores do not wait for a root
  whose only effect is `hl.prefetch`. A prefetch at the end of a
  critical-path task also delays that task's release. Put prefetches where
  the worker would otherwise wait.
- **Eager glue kernels with static shapes recompile per request count.**
  Each compile stalls serving. Use dynamic shapes and `hl.specialize` the
  pool sizes and strides.
- **Some idioms fail in codegen.** `zip` over lists of remote tensors, and
  atomics with broadcast 2-D index tensors, both fail. Write explicit
  statements and use flat 1-D indices.

## Numerics

- **Verify kernels must be window-invariant.** If a token's result depends
  on where the verify window starts (for example because new rows are
  combined differently from cached ones), speculative acceptance collapses on
  repeated content even though accuracy looks fine.
- **Match the serving stack's quantizer.** Reference checks should use the
  serving library's own quantization routines. They may use fast-math
  reciprocals, and a few flipped roundings move quantized MoE outputs
  noticeably.
- **Judge last-bit differences against an FP64 reference.** Random-weight
  multi-layer chains amplify single-ulp flips chaotically, so a large
  relative error there is not evidence of a bug.

## Measurement traps

Several measurement setups have produced confident, wrong conclusions:
stamped timelines, synthetic routing, small KV pools, short contexts,
unrealistic prompts, single-launch module benches (an issuer change that
cost about 6 us a layer only showed in the served step), comparisons across
jobs or with unmatched server flags, and per-arm library autotune caches.
profiling.md describes the protocol that avoids each.
