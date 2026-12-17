# Megakernel knobs: config keys and language features

A Helion megakernel is shaped by two things: the kernel source (which loops
exist, in what order, over which tiles) and a config (how each loop and
memory operation lowers). This document explains the config keys and `hl.*`
features that matter for megakernels, and what each one changes in the
generated code. It also covers what the compiler decides on its own, so you
can predict the generated code from your source and config.

## The structure the knobs act on

SKILL.md defines roots, tasks and workers. On the Gluon backend a megakernel
lowers to a **ring** when `num_stages >= 2`, `num_warps` is a multiple of 4
and some loads use `"tensor_descriptor"` indexing; otherwise every load is a
plain load and dot operands are staged from registers. The ring is one
warp-specialized kernel:

- TMA **producer** partitions (2 warps each) stream the eligible descriptor
  loads into a shared-memory ring of slots. They stream each task's weights
  from launch entry, ahead of that task's dependency wait: the main reason
  one megakernel beats a chain of kernels.
- An **MMA** partition issues the tensor-core dots under the loops marked
  in `range_warp_specializes` (normally roots). The mark does not create the
  ring.
- The **body** partition runs everything else: epilogues, softmax,
  reductions, stores, and the unmarked dots.
- Small helper partitions claim tasks, poll remote data and publish
  releases.

Each issuer reads its operands through a **ring channel** of its own,
`num_stages` slots deep. A slot is sized by the widest step in its channel.

## General rules for configs

- **A config entry is honored exactly, or refused.** A config that does not
  fit shared memory, tensor memory or registers fails with OutOfResources.
  That is an acceptable outcome; the compiler never shrinks a value to make
  it fit. Choose smaller boxes or fewer stages yourself.
- **Some entries can still be dropped.** A ring that cannot lower falls
  back to plain loads with one `ConfigRequestDropped` warning naming
  `num_stages` and the reason; hand-set ring keys (`worker_registers`,
  `cross_loop_tmem_prefetch`, `cross_loop_claim_groups`) then refuse the
  config. Other drops are fully silent: a warp-specialization request on a
  loop the compiler has to keep sequential is reset, and a claim-group
  request without claimed dispatch is removed. The generated code is the only
  proof that an entry took effect.
- **Removed keys fail.** `cross_loop_mma_issue`, `cross_loop_async_release`,
  `producer_warps` and `cross_loop_body_groups` no longer exist; a config
  holding one is refused (`Invalid config keys`). What they chose is now the
  compiler's (last section). `worker_registers` is one flat list again (no
  per-phase lists).
- **Many keys are positional lists** (one slot per loop, per memory op or per
  candidate): `block_sizes`, `indexing`, `range_*`, `cross_loop_*`. Moving a
  loop or adding a load silently rebinds every later slot. Derive these lists
  at bind time from names, not by hand: the shared `_ring_config` module's
  `ring_config_fields(bound, loads=...)` returns `indexing` and
  `range_warp_specializes` from the names of the tensors that ride the ring.
  Re-check every list after restructuring the source.
- **Hand-set keys versus searched keys.** The autotuner searches the ordinary
  keys. The cross-loop structure keys marked "hand-set" below are never
  proposed by the search; you set them deliberately.
- **Configure before binding.** A binding keys its tensor-descriptor guards
  on the config it has when it binds. Derive the config per binding (an
  `mk_config(bound)` that reads the bound arguments' shapes) and compile with
  it. Don't mutate the config of an already-bound kernel.

## Execution and structure

**`cross_loop_pipeline`**: how the roots run together.

- `"barrier"` (the default): grid-wide synchronization between roots; no
  task-level scheduling. It cannot carry cross-rank dependencies.
- `"static"`: persistent workers with fixed task ownership, using the
  compiler-derived dependency schedule.
- `"dynamic"`: on the Gluon ring, a fixed first wave, after which workers
  claim tasks from a ticket counter. Claiming only applies to guarded roots,
  whose body ends in `if <slowest-axis offset> < <live count>:` with no
  else, so the live task count comes from data. Without a ring, `"dynamic"`
  is one-shot packet dispatch.

Static dispatch is cheaper wherever the task count is known: claims cost an
atomic each and give up cross-task prefetch and code warmth. Use `"dynamic"`
when routing or other data decides how many tasks are live. Megakernels use
`pid_type="persistent_blocked"`.

**`num_warps`**: the warp count of the body (compute) partition only. The
compiler sizes the helper partitions by their role, and they do not follow
this key. Two cautions:

- It changes reduction layouts and therefore summation order. Two variants
  of the same computation (for example a fused and an unfused image) should
  share it, or their outputs drift in the last bits.
- 8 warps can cure body spills from large tiles. More warps per CTA also
  leave fewer registers per thread.

**`num_stages`**: the ring depth, i.e. the number of slots per ring channel.
Each slot is sized by the widest step that goes through its channel, so one
large box sets the slot size for every root sharing that channel.

- Below saturation, per-SM bandwidth is about bytes in flight divided by
  memory latency (Little's law). Depth times slot size is therefore the lever
  for streaming roots.
- A pure weight stream usually saturates at a modest depth (around four
  slots), and more depth buys little. A latency-bound loop, such as
  long-context attention, needs enough depth to keep two or more of its
  iterations in flight.
- When the MMA partition and the body both read ring operands, the kernel
  holds two channels of `num_stages` slots. If depth no longer fits, shrink
  the widest box before giving up stages: Qwen3.5 attention at 64 lanes
  fits 5 stages instead of 3 with a K step of 64, which cut its 128K cost
  over the body-issued form from +8..+12 to +1..+2.6 us/layer. Check the
  shared-memory fit of every image after a change.

**`range_num_stages`** (per loop): the software-pipelining depth of a loop
that does not ride the ring (cp.async pointer loads). Values 0 and 1 mean no
pipelining. It is not a second ring depth.

**`range_warp_specializes`** (per loop): `True` on a loop, normally the
root, gives the dots under it to the MMA partition, which issues every dot
of its loops that it can: resident accumulators, a fresh result each step,
and chains carried across steps. Dots at a task's own statements (outside
any device loop) and unmarked dots issue from the body. An unmarked root's
descriptor loads still ride the ring.

- Only the first `True` in each root's loop nest counts.
- MMA issue frees the body and lets the MMA run ahead, but it is not always
  faster, and a module bench can miss the difference: on Muse TP4 at one
  request, MMA-issued sliding-window attention ran about 6 us per layer
  slower served, which the single-launch layer bench did not show.
  Unmarking that root restored the body-issued code. There is no separate
  issuer key.
- A loop the compiler must keep sequential (for example a store it cannot
  prove disjoint from a later read in the same loop) has the entry reset.
  Check the generated code; pitfalls.md lists what pins a loop.

**`range_unroll_factors`**: a factor of 1 does not keep a loop rolled. LLVM
still fully unrolls constant-trip loops. To keep code small, give the loop a
runtime trip count.

**`block_sizes`**: tile sizes, which set:

- the TMA box sizes, and therefore the ring slot sizes and step packing;
- the task count of each root, and therefore its waves (one wave means one
  task per worker);
- the MMA shape. Tensor-core MMAs need M (the first operand's rows) of 64
  or 128, while N can be as small as 8 or 16. At decode, put weight rows in
  M and tokens in N. A dot whose M is below 64 falls back to register
  MMAs.

**`indexing`** (per memory op): `"tensor_descriptor"` makes a load a TMA load.
Under a ring it becomes a ring load when it qualifies; `"pointer"` is a plain
load.

- Put weight streams and the activation operands of dots on the ring.
- Keep small scattered reads (indices, statistics) and small outputs as
  pointer accesses.
- A ring load has no extra mask, starts on a whole box, and has a last box
  dimension that is a multiple of 16 bytes and at most 256 elements. It
  must not be written by its own root. A load that breaks these rules stays
  a plain load.
- A ring load that no dot reads (a register read) takes a ring step of its
  own, unless it sits ahead of the next dot of an MMA-issued loop step, with
  only pure compute between and not feeding that dot: then it rides that
  dot's step and barrier (a lane). Per-page key scales beside their keys are
  the typical case: ML4 indexer T=32 128K 79.0 us/launch with steps of their
  own, 48.97 on lanes.

**`worker_registers`** (hand-set; one value per helper partition, the
publisher included): `setmaxnreg` budgets, in multiples of 8 from 24 to 256.
By default one allocator decides: each helper gets a floor by role (a
scalar-only worker the minimum, a producer holding tensors 40, an MMA
partition storing tensors 48, a tagged poller 104), the partitions of a
warpgroup share its highest value, the body takes what is left up to 256,
and any surplus goes to the lowest warpgroups. Set the key only to pin
budgets. A list of the wrong length is refused with an error that names the
partitions in order, and so is a pin that leaves the body below 24.

- Values computed before warp specialization stay live in every partition.
  When a worker's budget is too low, ptxas spills those values, and the
  reloads can land inside the body's hot loop. The effect is non-monotonic
  and shifts with unrelated code changes.
- After any meaningful source change, re-check STACK and local loads per
  partition (see profiling.md) and re-tune pinned budgets if needed.

**`load_eviction_policies`** (per load: `"first"` / `"last"`), or
`eviction_policy="evict_first"` / `"evict_last"` on `hl.load`: L2 eviction
hints.

- Mark single-use weight streams `evict_first`. Unmarked streams flush the
  L2 working set of whatever runs next, including the next kernel and your
  own megakernel's code. The gain often shows up in the neighbor kernel,
  so judge it on the whole step.
- Never mark data that is re-read in the launch (KV, activations, state).
- Gluon TMA loads take the hint through an interim PTX pass, per
  descriptor: every load site of one descriptor must resolve to the same
  policy, or its copies stay unhinted with a warning.

**`prefetch_indexing`** (per `hl.prefetch`): `"tensor_descriptor"` issues one
TMA box prefetch per box, which is nearly free to issue. It suits
fixed-address tensors such as weights. `"pointer"` issues per-row bulk or
per-line prefetches, which can take microseconds of issue time for large
regions.

**`num_sm_multiplier`**: launches several CTAs per SM. Ring megakernels hold
an SM's shared and tensor memory, so this rarely fits. If you use it, the
source's task planning must assume the larger worker count.

## Cross-loop keys (hand-set unless noted)

**`cross_loop_transport`** (one entry per symmetric-memory allocation that has
more than one legal transport; searched): how cross-rank data and its
readiness travel.

- `"tagged"`: each 8-byte word pairs a 32-bit value with the launch epoch,
  so the data is its own readiness signal and no release fence is needed.
  The words go into a buffer every rank polls in full where the rules allow,
  or otherwise into a per-tile copy that ring producers poll. Tags double
  the bytes.
- `"lamport"`: words carry no tag. An unwritten word holds a reserved NaN
  pattern that readers recognize and reset for a later launch. Only eligible
  when every word is written once per launch by one unmasked store through
  the local view, one tile per task. This suits wide payloads.
- `"counter"`: plain peer stores, ordered by keyed peer counters, with a
  release fence per publication (batched by the publisher partition, see
  below). It costs no extra bytes but adds latency.

Without the key, the compiler picks per entry: tagged words, except counters
where no ring polls a per-tile copy or a rule only codegen checks refuses the
tags (the copies' memory budget, pollers that would take the body's
registers, a ring that fell back). That move to counters is logged only at
debug level (`HELION_LOGS=+megakernel`), so spell the value when you depend
on it. The pick is never lamport: request it explicitly (`_ring_config`'s
`lamport_transports(bound)` requests it for every eligible allocation). An
explicit value is honored, or the config is refused. Rule of thumb:

- tagged for small, latency-critical payloads;
- lamport for wide eligible payloads;
- counter when tag bytes would cost more than the wait they remove, for
  example large 16-bit payloads at many rows. Measure per buffer.

**`cross_loop_dsmem`** (one bool per candidate pair of producer stores and a
consumer load): carries that edge through cluster distributed shared memory
(DSMEM). The cluster size comes from the source's split of the producer, not
from config. Consequences:

- One launch has one cluster shape, so clustering a single edge changes
  worker counts and placement for every root. Budget the whole kernel, not
  just the edge.
- DSMEM is a low-latency transport, but its bandwidth per receiving SM is
  far below L2's. It pays for small exchanges (a few KB per rank per edge)
  or exchanges that overlap compute.
- Prefer even cluster sizes. Every worker of a persistent clustered launch
  must be resident, so an odd size launches only as many workers as the
  next even size can place, which leaves SMs idle. Plan task counts with the
  reduced worker count.
- An ineligible entry is refused (`InvalidConfig`) with the reason.

**`cross_loop_claim_groups`** (bool; only with `"dynamic"` and a ring):
consecutive claimed roots draw tickets from one stream, so a later root's
tasks interleave with an earlier root's live keys. Rarely needed.

**`cross_loop_tmem_prefetch`** (per candidate K loop, an integer tile count):
the last N weight tiles of the loop stream into spare tensor memory ahead of
the task's dependency wait. After the wait, those steps load only the other
operand.

- The count is taken exactly. A count past the loop's steps or the free
  tensor memory is refused.
- Gains saturate after a few tiles.
- The extra early traffic slows roots running concurrently on the same SMs,
  so size it by measurement.

## Settings that matter (kernel or environment, not config)

- **`static_shapes` and `hl.specialize`.** Specialize every size and stride;
  only per-step values (positions, lengths, routing) stay dynamic. Outside a
  CUDA graph, see pitfalls.md on recompiles.
- **`persistent_reserved_sms`** (`HELION_PERSISTENT_RESERVED_SMS`): launch
  fewer workers. Occasionally a fixed worker count that matches the task
  plan beats using every SM. It is also a bound tool, for example to
  simulate the worker loss of a cluster shape. Task planning in source must
  use the same worker count.
- **`dot_precision`**: use `"ieee"` where small FP32 products must be exact,
  for example in recurrent cores.
- **`wait_deadline_s`** (`HELION_WAIT_DEADLINE_S`): once armed with
  `helion.runtime.arm_wait_record`, a cross-GPU in-band wait that spins past
  the deadline writes a wait record (read it with
  `helion.runtime.read_wait_record`) and traps. Use it to diagnose hangs.
  Local spins are not bounded.
- Timeline settings are described in profiling.md.

## Language features

- **`hl.pdl_wait()` and `hl.pdl_launch_dependents()`.** Programmatic
  dependent launch is written by you; the compiler never adds it.
  - `pdl_wait` goes on the host before the first device loop.
  - `pdl_launch_dependents` lets the next kernel start launching. Place it
    right after your last weight stream, not at the very end, so the next
    kernel's pre-wait work overlaps your tail.
  - Top-level loops before `pdl_wait` may only prefetch (no loads or stores).
    This is how you warm the weights that do not depend on the previous
    kernel.
- **`hl.prefetch(tensor, index)`.** Warms L2. It orders nothing and changes
  no result. It is cheap to issue with `prefetch_indexing="tensor_descriptor"`.
- **`hl.prefetch_code()`.** Prefetches the kernel's own code into L2, at
  entry or between two roots. Large megakernels outgrow the launch's
  instruction prefetch, and weight streams evict code between launches.
- **`hl.barrier()`** between two roots. Every same-rank dependency it
  separates becomes one whole-root barrier: a single wait and release per
  worker instead of per-task keyed waits. The compiler already lowers exact
  all-to-all edges this way. Use `hl.barrier()` where an edge is nearly
  all-to-all but stays keyed, with many keys per consumer or many per-task
  releases. Measure it against the keyed form.
- **`hl.constexpr` kernel parameters.** Use them for structural, per-shape
  choices: which roots exist, task shapes and image flags. A flag guarding a
  root's body lets one source serve several images while the flag-off code
  stays identical.
- **`hl.register_tunable`.** For pure numeric tunables. It stays symbolic
  until codegen, so it cannot choose structure; use a constexpr parameter
  and an explicit per-shape table for that.
- **`hl.static_range`.** Unrolls at trace time. Splitting a root's work into
  `hl.static_range` halves instead of an inner `hl.tile` loop lets an atomic
  or publication happen once per task instead of once per iteration.
- **`hl.atomic_*(..., extra_mask=)`** (not `hl.atomic_cas`). Masked atomics:
  masked lanes do nothing. Use them to count only live lanes (for example
  radix top-k histograms) instead of dumping dead lanes into discard bins.
- **`hl.histogram(values, num_bins, mask=)`.** int32 counts of a 1-D integer
  tile in a compile-time power-of-two number of bins (`tl.histogram`), with
  no memory effects. Values outside `[0, num_bins)` land in an unspecified
  bin, so mask them.
- **Row gathers: `hl.load(t, [index_tensor, cols])`.** Under descriptor
  indexing this becomes a TMA row gather. The constraints are a 2-D
  row-major tensor, at least 8 static rows, and a 16-byte-aligned column box
  of 32 bytes to 256 elements. Under a marked loop, a gather that tcgen05
  dots read is a ring load: the producer loads its index one iteration ahead and
  issues the gather into a slot (`ring_config_fields`: list the tensor in
  `loads=`; `gathers=` keeps a body gather). It stays a body gather when its
  own root writes the gathered or index tensor, or the index is itself a
  ring load. TMA gathers do not mask, so give unused lanes distinct
  in-bounds rows.
- **Stacked operands: `torch.cat` of 2, 4 or 8 equal ring loads of one
  tensor along rows** (for example two KV pages at independent coordinates)
  is one slot, read by one MMA as a stacked operand, where the boxes stack
  in shared memory (rows a multiple of 8, each row within one 128-byte
  swizzle span). Otherwise the cat joins its boxes in registers.
- **Symmetric-memory tensors and their remote views.** These carry
  cross-rank data inside the megakernel. The compiler orders remote reads
  after the producing root's stores and picks the transport per allocation
  (see `cross_loop_transport`).

## What the compiler decides (no knob)

Knowing these lets you write the plain form and expect good code:

- **The MMA partition takes the loop dots under a marked loop** (see
  `range_warp_specializes`), on tensor-memory accumulator rings, so it runs
  ahead of the softmax or epilogue and frees body registers.
- **Step groups.** The dots one loop step issues (two or more in one block)
  share one accumulator claim and commit, and the body waits once per step.
  A group forms only when nothing but those dots, their slots' views and
  pure values sits between them: keep loops, branches and other calls out of
  that span. GLM-5.3 indexer B=8 128K: 61.7 -> 58.35 us.
- **Chained dots stay in tensor memory.** A dot that accumulates onto
  another dot's result does so in place, and dots on ring slots issue
  asynchronously, in loops and at a task's own statements. Their waits are
  sunk to the first read of the result.
- **One slot can serve several dots.** A ring load read by several tcgen05
  dots (none a register or block-scaled MMA) takes one slot, released by
  the last reader. Readers in different partitions, or a dot of another
  block between them, get a slot each.
- **Small steps share slots.** Consecutive steps of a loop smaller than a
  slot pack into one slot when the sizes divide evenly, on either channel,
  if the loop waits for no dependency inside and its operands are plain TMA
  copies.
- **Accumulator rings that overfill tensor memory** lose their step groups,
  then merge per row class; still short, the per-step dots issue from the
  body; only then does the ring fall back.
- **Read-only loads move early.** Loads of memory nothing in the launch
  writes issue before the dependency waits; don't hoist them by hand.
- **Releases go through a publisher.** The ring body posts its keyed peer
  releases to a one-warp publisher partition, which issues them batched
  behind one system fence, so the fence stalls the publisher, not the body.
  It takes a spare warp (the CTA's padding warp, else a gated producer's
  second); without one, the releases stay inline. Skipped tasks publish
  their arrivals in bulk.
- **LLVM's SLP vectorizer is off** for Helion's Gluon kernels on sm_100 and
  later (interim): it packed per-element compares into vector predicates
  (2-D causal masks at 128K: -2.7..-8.3% without it).
- **Quiet regenerations are logged.** Ring fallback, shared slots or lanes
  turned off, step groups dropped, merged accumulator rings, body-issued
  per-step dots and inline releases each log one line under
  `HELION_LOGS=megakernel`.
- **Fixed by the compiler, not configurable:** the depth of the
  tensor-memory accumulator ring; a load partition's warps; who issues the
  loop dots under a marked loop; whether releases use the publisher; the
  cluster size, which comes from the source's split. Don't look for knobs
  for these.
