# Megakernel patterns

These are the structural patterns that repeatedly paid off when writing
Helion megakernels for decode and speculative verify, with the reason each
one works. They are starting points, not rules. Bound each one on your kernel
before building it (see profiling.md).

Two facts from SKILL.md's cost model explain most of them. Weight streams
are bandwidth-bound and well hidden: the ring streams them ahead of each
task's dependency wait, near the HBM rate. Hops are latency-bound and serial,
about a microsecond each, so the gap to a hand-written kernel is usually the
serial hops on the critical path and what parks behind them.

## Structure and scheduling

- **Fewer serial hops beats faster hops.** When a short phase (norm
  statistics, quantization, routing, a merge) sits between two streams,
  consider:
  - folding it into the producer's epilogue;
  - recomputing it in each consumer task;
  - moving it into the previous kernel's tail.

  Recompute pays when the redundant work is small next to the hop. It stops
  paying at wide rows, where every consumer re-reads a lot.
- **Source order is the schedule and the placement.** Workers take roots
  in source order, and a root's first wave starts on the workers after the
  ones its predecessors' tasks took. Consequences:
  - Put a root whose operand arrives late after the streaming roots that
    can start immediately, so workers don't park on it.
  - Put routing, quantization and other glue directly behind the root that
    feeds it.
  - Issue a task's MMAs before its epilogue work.
- **Order reads by readiness.** A task waits for a producer root at its first
  read of that root's output. Load weights and long-finished inputs before
  the inputs that arrive last, so the independent loads issue before the
  spin.
- **Shape tensors for the dependencies you want.**
  - Keep the producer's split axis as its own dimension in the scratch
    tensor, so a consumer can wait for one key instead of the whole root.
  - Give independent outputs separate tensors: a root sharing a tensor's
    stores with another output also waits for that output.
  - Write a cache-update root after every root that reads the cache.
- **Size roots to whole waves.** A root with slightly more tasks than
  workers runs a second, light wave. Choose task shapes (split counts, rows
  per task, chunk sizes) so each root fits one wave on the real worker count.
  Compute the worker count in the caller (`helion.runtime.get_num_sm` with
  the reserved SMs and cluster size you launch with) and pass it in as a
  constexpr; never hardcode it. When
  two weight streams would run back to back on the same workers, give the
  later one fewer tasks or move it, so it does not queue behind the first.
- **One wave can also hurt.** When every task of a root ends at the same
  moment, all the following weight streams start together. A slightly light
  last wave can serve as a natural stagger. Measure across widths.
- **Static dispatch for known counts, claims for data-dependent counts.**
  Claims cost an atomic each and give up cross-task prefetch. Use them only
  where routing decides how many tasks are live, and order those tasks so
  live work comes first.
- **Match the synchronization to the data.** Try `hl.barrier()` on edges
  that are nearly all-to-all but stay keyed (knobs.md). For partial overlap,
  align producer and consumer tiles so the edge stays keyed. Don't chase
  barrier-to-counter conversions on truly all-to-all edges; the release
  dominates either way.
- **Single-source images.** Write one kernel per layer or module, with
  `hl.constexpr` image flags guarding root bodies (dense and MoE layers,
  first and last layers, boundaries, batch widths). Pick per-shape structure
  from an explicit table keyed by width, and write a one-line reason in
  source when a caller picks a task shape.
- **Reuse shared blocks.** Split planning, flash-decode steps, paged logits
  and top-k exist as shared building blocks. Fix a structural problem once in
  the shared block and spot-check another model, rather than forking a copy
  that will drift.

## Streaming and the ring

- **Put weights on the ring and mark them `evict_first`.** Single-use
  streams that stay in L2 evict the working set of whatever runs next,
  including the next kernel and your own code.
- **Prefer 16 KB or larger ring steps.** Bytes in flight (depth times slot
  size) set per-SM bandwidth, and each step has a fixed cost.
- **One big box sets the slot size for every root on that channel.** When
  the slot size is wasted on small-step roots, shrink the big box (more rows
  per step, fewer columns, more stages) or let step packing fit several small
  steps per slot. Don't reach for a second ring.
- **Small-row GEMVs.** When a task's weight rows (the MMA's M) are below
  64, the tensor-core MMA is not available and the dot falls back to
  register MMAs. In that case:
  - Keep both operands on the same ring step.
  - Split K across warps, then do one fixed-order fold after the loop.
  - Produce norm statistics in the producer's epilogue instead of a separate
    reduction step.
  - At 8 or fewer live rows, a full-K task per output tile avoids K-split
    partial sums and their extra hop.
- **Avoid making activations a computed MMA operand inside a K loop.** An
  operand produced in registers each step serializes the loop. Produce it in
  memory in an earlier root (or the previous kernel) and let it ride the ring.
- **Lay out weights in their serving framework's format.** Read weights in
  place. Reordering a weight so each TMA box is one contiguous block streams
  a few percent faster. Do it only if nothing else (prefill, the stock path,
  the drafter) reads that weight, because a second copy costs KV capacity.

## MoE

- **The head is the problem, not the expert stream.** The router logits, the
  top-k, the quantization of activations and the first expert task form a
  serial chain before any weight streams. Consider:
  - computing router logits and top-k in the previous kernel's norm tail;
  - quantizing activations there too, so the MoE kernel starts directly on
    expert tiles;
  - running the shared-expert stream first, which can start before routing
    is done.
- **Stream each distinct expert once.** Group tokens by expert (expert-major
  tasks guarded by a live count), rather than streaming per (token, expert).
  Real text routes to many distinct experts, and the byte floor is distinct
  experts times expert size.
- **The tail scales with columns per task.** Combine, all-reduce and norm
  tasks with wide column ranges serialize their loads, pushes and polls.
  Narrower tail tasks and fewer handoffs after the down projection usually
  win. Fold the combine and finalize into one root where possible.
- **Up-to-down handoff.** It is hard to beat a global round trip with a keyed
  edge, because the consumer is paced by its own accumulator drain. Bound the
  handoff with a no-dependency ceiling before trying exotic transports.
- **Store contiguous columns.** When the output order is permuted (for
  example interleaved gate and up columns), permute the values in registers
  and store contiguous columns, rather than scattering to a computed index.
- **Wider batches need different granularity.** As rows grow:
  - pad token tiles to powers of two;
  - give each task more tiles (for example several down-projection tiles per
    task);
  - expect fewer ring stages to fit.

  Keep the narrow images unchanged.

## Attention

- **Split-KV decode.** Use as many splits as workers, as balanced contiguous
  page ranges, planned so the split root fits one wave. Then merge the splits.
- **Long context needs depth in the key loop.** If one iteration of keys and
  values is in flight, the loop period is one memory latency. Get two or more
  iterations in flight:
  - take two pages a step as one stacked operand (`torch.cat` of the page
    boxes along rows): one MMA per step instead of one per page;
  - keep the loop's operands tensor-core shaped and on the ring, so small
    page boxes pack several per slot;
  - add stages if shared memory allows.

  Prefetching pages into L2 does not help, because it evicts the lines that
  the latency-bound loads need.
- **Short context still matters.** A form that wins at 128K can lose at a
  few thousand tokens, through more splits, a larger score tile (spills) or
  merge overhead. Measure every consolidated attention form at short and
  long context. Hand pages to the splits one at a time, so a short context
  still fills the workers, and let each split take its mask-free pages two
  a step.
- **Merge placement.** A separate merge root costs a hop plus a small task
  on the critical path. When the output projection is small and unquantized,
  consider merging in its epilogue: treat the split partials as extra columns
  and weight them by the log-sum-exp terms. When it is large or quantized,
  keep a separate merge root, one wave of grouped merge tasks.
- **Masks.** Apply full 2-D causal masks only on the boundary tile. Column
  masks elsewhere are cheaper.
- **Sparse or gathered attention (top-k picks).**
  - Gather key rows with TMA row gathers. Give unused picks distinct
    in-bounds rows, because out-of-bounds zero-fill and repeated hot rows
    are both slow.
  - When several rows of a request share their picks, gather once for all of
    them.
  - Fold a row's splits online in balanced chunks, so the root fits one wave.
  - Let the producer issue the gathers ahead (a row gather under a marked
    loop rides the ring, knobs.md) rather than pipelining them in registers.
- **Head dim 128 or below is consumer-bound.** Softmax instruction count per
  score element dominates. Fewer instructions per element (cheap masks, no
  redundant conversions) and MMA run-ahead help more than more ring depth.

## Indexers and top-k

- **The logits root is an epilogue-bound chain.** Issue every MMA of a step
  before its first epilogue, read keys once for all row groups, store logits
  straight from the tensor-memory register layout, and prefer 128-row MMA
  tiles over 64-row ones where the shapes allow.
- **Per-page key scales ride the keys' step.** Load them as descriptor
  boxes right before the step's dot, so they take the dot's lane instead of
  a body gather or a ring step of their own (knobs.md, `indexing`).
- **Plan logits tasks as one wave** across requests, with lanes per request
  scaled by the batch.
- **Small k over short rows** (routing, for example top-8 of a few hundred
  experts): `torch.topk` inside the kernel.
- **Thousands of picks** (sparse-attention indexers): a radix select, from
  the shared top-k block. Run it in registers within one task for one tile,
  or across tasks for long rows.
  - Use masked atomics or `hl.histogram` for the bin counts.
  - Use int32 scans.
  - Keep two histogram copies when many lanes hit the same bins.
  - Use as few roots as possible: each root boundary is a hop, and the chain
    waits for each row's slowest lane.
- **Skip the indexer when it selects everything.** If every request's window
  is no longer than the top-k size, offer a dense variant that skips the
  indexer and top-k. Make sure long-context tests exercise the sparse path.

## Linear attention and recurrent mixers

These are the gated delta-rule mixers (for example GDN and KDA) that carry a
per-head state matrix instead of a KV cache.

- **Choose tensor shapes so reductions stay in-thread.** Reorganize the state
  layout (for example key chunks along an in-thread dimension) so each
  token's state update needs few shuffles. The update loop is
  shuffle-bound.
- **Hoist per-(request, head) work** such as decay and beta into a small
  root, instead of repeating it per task.
- **Keep per-token operands off global scratch.** A token's operands written
  to and read back from global scratch put an L2 round trip on the serial
  chain. Keep them in registers or shared memory where the source can express
  it.
- **Fold the final reduction into the consumer.** Output-projection partial
  sums can be FP32 atomics into a buffer an early root zeroes. The next image
  then reads and rounds them, and no reduce root is needed. FP32 atomics
  make the summation order nondeterministic, so use them only where
  run-to-run bitwise repeatability is not required, and say so in the
  kernel's docstring.
- **Prefer the serving framework's state-cache contract.** For speculative
  verify, writing the compact inputs the framework replays on acceptance can
  be much cheaper than writing a full state per token. At wide batches,
  state writes dominate bandwidth.

## Norms, residuals and quantization

- **Compute statistics where the data already is.** Row sums of squares can
  come from the all-reduce task or the producer's epilogue. Quantized
  activations can come from the norm root.
- **Write-only and row-window variants.** A boundary image that only writes
  (or only reads), or that covers just the live rows, is much cheaper than
  the general form. Generate these with constexpr flags.
- **Fold launch glue.** Small framework kernels around the megakernel (state
  commits, scatters, embedding gathers, draft-input fusion) add up. Folding
  them into neighboring images is worthwhile even when each fold looks
  neutral.

## Cross-rank communication

- **Pick the transport per buffer** (`cross_loop_transport`, knobs.md). To
  stay lamport-eligible, give each buffer one unmasked tile store per task
  through the local view, and separate symmetric allocations for separate
  store sites.
- **Push whole 128-byte lines.** Arrange lanes along the row so one warp
  store covers a full line rather than scattered 16-byte pieces.
- **Reduce bytes at wide rows.** In-band all-reduce bytes are K-splits times
  rows times width. Use fewer K-splits per output and pre-reduce before
  pushing where possible.
- **One-shot pushes over two-shot** for latency-bound payloads. Revisit only
  when the payload is genuinely bandwidth-bound.
- **Keep fences off the compute path.** A system-scope release waits for
  every outstanding remote store of the SM. The publisher partition takes
  keyed peer releases off the body; don't add fences or acquire-release
  atomics in source.

## Prefetch and launch edges

- **Prefetch helps only latency-bound windows.** Overlapping two
  bandwidth-bound phases just moves bytes. Prefetching into a latency-bound
  gather or glue chain slows it, because of L2 and HBM contention.
- **What tends to work:**
  - a prefetch-only loop before `hl.pdl_wait()` for weights that don't
    depend on the previous kernel (the shared expert, the first projection);
  - triggering `hl.pdl_launch_dependents()` right after the last weight
    stream;
  - a worker that is about to sit idle in a wait prefetching, into L2, the K
    steps beyond ring depth of its own next task (only in that idle window,
    and not while gathers run);
  - `hl.prefetch_code()` at entry.
- **What tends not to work:**
  - L2 prefetch of streams that are already bandwidth-bound;
  - prefetching during gather-heavy phases;
  - shared-memory pre-staging before the PDL wait. Persistent full-SM
    kernels are not co-resident with their predecessor, so there is no window.
- **Don't leave memory operations in flight at exit.** Outstanding atomics,
  bulk stores and prefetches at CTA exit delay the dependent launch.

## Registers, shared memory and warps

- **Count warps and registers per partition before adding work.** Large FP32
  tiles in the body (score tiles, wide accumulators) spill, and the reloads
  land in other roots' code. More pollers or wider pollers take registers
  from the body.
- **Fix per-thread state rather than adding residency.** When an epilogue
  holds broadcast per-head weights in every thread, split the token dimension
  across warps or fold the weights into an earlier operand.
- **Recycle idle shared memory with source structure.** For example, let a
  gather root use stages the weight ring leaves idle during that phase.
  Shared memory is a fixed per-launch carve, and an over-budget config fails.

## Multi-request (batch > 1)

- **Lay rows out request-major with padded lanes.** Use a power-of-two lane
  count of at least 8, or 16 where a tensor-core tile needs it. Keep the
  batch-1 image unchanged.
- **Only modules that need request structure should see it** (attention,
  indexers). MoE and projections treat rows as dense.
- **Widening a batch-1 megakernel keeps its advantage only up to a few
  requests.** Beyond that, per-request work in attention and MoE must be
  restructured: shared key gathers, wider-row MoE granularity, fewer in-band
  bytes. Stock libraries scale with batch better than naive per-request roots.
- **Cover every served width.** A megakernel that serves only batch 1 while
  larger batches silently fall back to the stock path produces misleading
  results. Pad odd widths to the next supported tile and check at every
  served width.
