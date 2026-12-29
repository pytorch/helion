# Profiling a megakernel: finding where the time goes

A megakernel replaces a chain of kernels with one persistent launch. That
means the usual per-kernel profile tells you almost nothing about why it is
slow. Its time is spread across roots that overlap, wait on each other and
compete for the same memory system. This document describes a top-down
method: start from the served step, narrow to a phase, explain the phase from
the timeline and the generated code, then bound a fix before building it.

Vocabulary: a **root** is a top-level `hl.tile` / `hl.grid` loop, a **task**
is one iteration of it, a **worker** is the persistent CTA on one SM that
runs tasks, and a **hop** is a dependency edge between tasks on different
workers (the producer releases, the consumer detects and proceeds).

## 1. Start from the step, with three columns

Every comparison table has three columns: your megakernel, the stock serving
path with its best flags, and the strongest hand-written reference. A
two-column before/after hides whether you are winning anything that matters.

Decompose one served step (one decode or verify iteration) into:

- **GPU time of the main forward** (verify or decode), split into
  per-module buckets: attention, MoE or MLP, mixer, norms and communication.
  Put the same work in the same bucket for every column; for example, stock's
  separate router kernel belongs in the MoE bucket if your MoE megakernel
  does routing.
- **Draft or auxiliary forwards**, if speculative decoding is on.
- **Host time** between graph launches. Check that the step is not
  host-bound before optimizing kernels: if adding GPU work does not move the
  step, the host sets the pace.

Then compute two floors per module:

- the **byte floor**: bytes the module must read per step, divided by
  achievable HBM bandwidth;
- the **hop floor**: the serial dependency hops it needs times a typical hop
  cost.

The gap between measured time and the larger floor is your headroom. Work on
the biggest gap first and keep a list of small items for later.

Profilers lie in predictable ways:

- CUPTI inflates host gaps.
- Under PDL, the next kernel's CTAs launch early and wait, so a kernel that
  follows yours can absorb your tail and look slow.
- Kernel-replay profilers (Nsight Compute) serialize launches. They cannot
  see PDL overlap and can hang on cross-rank waits, so keep them for
  self-contained microbenchmarks.
- Rank modules by profile, but judge changes by served step time.

## 2. Read the dependency plan

`HELION_LOGS=megakernel` prints the schedule the compiler derived:

- which edges became keyed readiness counters;
- which became whole-root barriers, and why (for example "every consumer
  task waits for every producer task", or an access the analysis could not
  bound);
- the transport chosen for each cross-rank allocation;
- why a ring fell back, if it did, and each quieter regeneration (lanes,
  shared slots, step groups, merged accumulator rings, inline releases).
  `HELION_LOGS=+megakernel` adds debug lines, such as a compiler-picked
  transport moved to counters.

Read it for every new kernel and after every source restructuring. An edge
you expected to be precise but that coarsened to a barrier usually points to
a source form the analysis cannot see through. See pitfalls.md for the
common ones.

## 3. Read the timeline

The built-in timeline profiler is the main tool. Set
`HELION_LOGS=timeline` (or the `megakernel_timeline` setting to a path
prefix) with a fixed config. Each launch then writes, per rank:

- per-worker entry and exit;
- per-task `start`, `ready` (its last dependency wait ended) and `end`;
- a per-root summary of wait, idle and work.

Plot with `python -m helion.runtime.timeline plot <file>`, or load it for
your own analysis with `helion.runtime.timeline.load`. Under CUDA-graph
replay, launch once on the capturing stream before capture to keep the last
16 replays.

A task's `wait` (`ready - start`) includes any work placed before its scoped
wait. Waits that sit ahead of a root's task loop, such as root barriers,
appear as the next task's `idle`, not as `wait`.

Questions the timeline answers:

- **Critical path.** Follow the chain of root ends through the launch.
- **Hops.** A consumer task's `ready` minus its producer's `end` is the
  hop. Sum the serial hops on the critical path.
- **Waves.** Count tasks per worker per root. A light last wave, or a root
  that wraps onto workers still busy with an earlier root, shows up directly.
- **Parking.** Some workers wait inside a task for a late operand while the
  data for another root's task has already arrived.
- **Stragglers.** Per-worker spread at the end of a root, and whether slow
  tasks follow the request (data imbalance) or the SM.

A `# root: <label>` comment above each root's loop names it in the
timeline, the plan and the barrier report.

For ring questions, set `HELION_TIMELINE_STEPS=K` to add per-partition
stamps:

- the producer's readiness waits;
- per ring step, when the slot was free, the TMA issue, the consumer's full
  wait and the dot issue;
- the MMA partition's commits and the body's takes.

Use these to tell producer-bound, MMA-bound and consumer-bound loops apart.

Stamps have costs and blind spots. Interpret them with care:

- **Stamps cost time.** They are plain stores, but a Muse TP4 layer launch
  at 8 requests still reads 10-17 us longer stamped. Compare times within
  one timeline. Take absolute numbers and A/B results from unstamped runs,
  and confirm any "producer-bound" conclusion from step stamps on an
  unstamped run.
- **Body stamps start at the body.** In a ring kernel, task stamps belong to
  the body partition. A task's "start" is the body taking it, which is long
  after the producer began streaming its weights, so body-view work per task
  is not streaming time.
- **Releases move between windows.** A per-task release sits inside the
  task's window and looks like work. A barrier release after the task loop
  shows up only as the next task's idle gap. Anchor edge measurements at the
  producer's end, not at the consumer's start.

## 4. Read the generated code

Many root causes become visible only in the generated code. Reading it is not
optional.

- `kernel.bind(args).to_triton_code(config)` returns the generated Gluon or
  Triton for one binding and config. `HELION_PRINT_OUTPUT_CODE=1` prints it
  at compile time; under `torch.distributed` it prints only rank 1's code.
- Dump the compiled TTGIR (Triton's GPU-level IR), PTX and SASS of the
  served images as well. The Triton cache directory holds them, and
  `cuobjdump` / `nvdisasm` read the cubin. `nvdisasm -g` maps SASS back to
  lines of the generated code.
- No GPU is needed to read code. Helion's testing helpers can bind against a
  modelled Blackwell target on CPU (`helion._testing.triton_codegen`). Set
  the SM count to the served device's, or task placement will differ.

What to look for:

- **Generated Gluon.** Check:
  - whether the kernel became a ring (`gl.warp_specialize`) and which
    partitions it holds;
  - which loads ride the ring and which are pointer loads;
  - where each dependency wait and release sits relative to the loads;
  - which dots the MMA partition issues (`acc_claim`), whether a step's
    dots share one claim (`acc_slot`), and whether dots are asynchronous;
  - per-step layout conversions;
  - unexpected loops that stayed rolled or unrolled.
- **TTGIR.** Count `convert_layout` operations, which round-trip through
  shared memory with barriers. Check the layouts of reductions and stores.
- **SASS**, per partition where possible. Count:
  - `REG`, `STACK`, and `LDL`/`STL` inside hot loops. Spills there are
    expensive, because L1 is mostly used as shared memory.
  - `BAR.SYNC` per loop step.
  - Fences (`MEMBAR`, `fence.sc`, `fence.acq_rel`). Any such fence anywhere in
    the kernel turns cheap `REDG` releases into returning `ATOMG` atomics.
  - `UTMALDG` per ring step.
  - Global load and store vector widths (scalar `LDG.U16` where you expected
    `LDG.128` means lost contiguity).
  - Tensor-core MMA kind: tcgen05 versus a register MMA fallback.
  - Instruction counts of critical roots. Large megakernels are sensitive to
    instruction fetch, and code that sits far from the start of the text is
    fetched cold.

## 5. Bound before you build

Before writing a fix, measure what it could gain, by editing the generated
code by hand. Copy the generated Gluon of the served kernel, make the change
you are considering, and time it in place. Typical edits:

- reorder statements;
- swap operand roles;
- change a box or step size;
- move a wait;
- drop a release;
- let a consumer read data nothing writes (a "no dependency" ceiling for a
  hop).

A count-asserting text-substitution script makes the edits reproducible.

Rules:

- **Exact bounds versus upper bounds.** An edit that keeps the results
  correct is an exact bound. An edit that drops work or breaks numerics is an
  upper bound only; label it, and never count it as a win. A large win from a
  "correct" edit that fails the module check usually means work was dropped.
- **Bound jointly.** Removing one hop often just exposes the next wait.
  Bound the combination you would actually build. Single ceilings don't add
  up.
- **Prefer in-situ bounds.** Bound inside the full kernel rather than in a
  microbenchmark: microbenchmark wins often vanish once other roots compete
  for bandwidth.
- **Translate wins.** Turn a win into a source change (preferred) or a
  general idea, and never ship the hand edit. Classify each edit as
  expressible in source today or not.

Write the decision rule down before measuring (for example: "build it if the
bound is at least X per layer at the served shapes"). Then apply it
mechanically.

## 6. Codegen identity before A/B

Never time a change whose generated code did not change. Before any A/B:

1. Generate every served image on the base and on the candidate, and compare
   them. Include every batch width, every layer variant, draft kernels and
   anything an integration overlay swaps in.
2. Normalize the comparison: strip locations and debug info, and renumber
   SSA values and labels.
3. Compare at TTGIR or PTX level, not only the generated Python. Gluon helper
   changes at trace time move TTGIR without touching the Python. ptxas is not
   deterministic on large kernels, so the same PTX can give different SASS;
   compare at PTX, not SASS.
4. Attribute every changed image to a commit.
5. A/B only the changed images, at the shapes that are served.

## 7. Measurement hygiene

Large megakernels are noisy in specific ways. Defend against each:

- **Code placement.** Where a large megakernel's code lands in memory can
  move it by several percent through instruction-cache effects, with no
  change to the code itself. To average this out, shift the code: launch a
  dummy kernel of N KB of code once at process start, before the megakernel
  loads, or pad the generated code by hand. Run every arm at several pads,
  report the mean over pads with its standard error and the sign count, and
  alternate arm order. A sub-percent delta from a single build is
  unresolved, not zero.
- **Bimodality.** Some setups put whole processes or GPUs into fast or slow
  modes. Use many processes per arm, compare like modes, and keep both arms in
  one job on one node.
- **Cold versus warm.** Judge module benches with a cold L2 (flush between
  replays) inside a CUDA graph, unless the served situation is genuinely
  warm.
- **Realistic inputs.**
  - Use real weights.
  - Use the real distinct-expert count for MoE: real text routes to many
    more experts than synthetic or concentrated routing does.
  - Use served-size KV pools: a pool large enough to need 64-bit indexing
    changes the generated code.
  - Use served context lengths.
- **Chains and module benches mislead.** Multi-layer chains with constant
  routing are bimodal and overstate served gains, and a single-launch module
  bench can miss what only shows under PDL in the served step. Changes of
  placement or of the dot issuer in particular need a served pair.

## 8. The served A/B

The served step is the final judge. A sound protocol:

- **Arms:** ours, stock with its best flags, and the reference, all on the
  same serving base, with identical server flags. Audit flag parity. A
  mismatched flag can make one arm run prefill eagerly and invalidate the
  comparison.
- **Order:** palindromic (ABBA or ABCCBA), two or more rounds, one node, one
  job.
- **Frozen caches:** seed every arm from one frozen copy of the serving
  library's autotune cache, and refuse startup retuning. Otherwise library
  kernels pick different tactics per arm, which fakes or hides deltas. Warm
  every arm's compile caches identically.
- **Acceptance:** with speculative decoding, pin acceptance to a fixed
  golden length for timing (natural acceptance swings between runs) and
  compare step time. Measure real acceptance separately for accuracy.
- **Health guard:** fail an arm unless the megakernels are engaged on every
  rank at every captured batch size, with zero fallbacks to the stock path.
  Serving frameworks swallow import errors, and a silent stock arm is the
  most common way to get a wrong result.
- **Points:** every served concurrency, plus long context. Long-context
  points need warm-up and enough KV capacity for all requests.
- **Shared tools:** one shared prompt and benchmark tool, never copies, so
  a fix reaches every harness. Check that prompts are distinct and
  realistic: degenerate prompts change routing and attention selection, and
  can inflate acceptance.

## 9. Accuracy checks

Any reduction order is acceptable if output dtypes match stock and accuracy
holds. Check:

- **Task accuracy** (for example GSM8K), on the full set and paired against
  stock, for close calls. Small samples are noise.
- **Speculative acceptance length**, paired per question. It is a sensitive
  canary for numerics changes in verify kernels.
- **Long-context retrieval** (passkey at several depths) whenever attention,
  indexer or top-k changes.
- **Module-level checks** at every served width:
  - bitwise repeatability (unless FP32 atomic sums are used by design);
  - NaN-poisoned scratch;
  - padded and dead lanes finite;
  - graph replay equal to eager.
- **Window invariance for verify kernels** (pitfalls.md, Numerics).
