---
name: megakernel
description: Write, tune and profile Helion megakernels, persistent kernels that fuse a model layer or sub-layer (attention, MoE, mixer, norms, all-reduce) into one launch, using kernel source and config only. Use when building a megakernel for a new model or module, choosing its config knobs, finding where its time goes, or comparing it against the stock serving path and hand-written baselines.
---

# Helion megakernels

This skill is for writing a megakernel for a new model in Helion without
changing the compiler. It explains how a megakernel is structured, how the
compiler schedules it, where its time goes, and how to work from a first
correct kernel to a fast one. Four companion documents go deeper:

- `knobs.md`: every config key and `hl.*` feature that matters, and what it
  changes in the generated code.
- `profiling.md`: how to find where the time goes, using the dependency
  plan, the timeline profiler, the generated code and served A/Bs.
- `patterns.md`: structural patterns that worked, by module type (MoE,
  attention, indexers, linear attention, norms, communication).
- `pitfalls.md`: mistakes that cost the most time, most of them silent.

## What a megakernel is

A megakernel is one Helion kernel whose body holds several top-level
`hl.tile` / `hl.grid` loops that run as a single persistent launch. Each
top-level loop is a **root**: one phase of the layer, such as a projection,
the attention splits, routing, an expert stream or an all-reduce. Each
iteration of a root is a **task**.

Instead of ending one kernel and starting the next, the compiler launches one
persistent CTA per SM, called a **worker**. Workers run tasks root by root.
A task waits only for the specific producer tasks whose outputs it reads.

Why this wins at decode and speculative verify:

- **Fewer kernel boundaries.** Small batches make every phase short. A
  kernel boundary costs a drain, a launch and a ramp-up, which is a large
  fraction of a short phase.
- **Overlap.** Persistent workers can stream the next phase's weights while
  the current phase finishes, and short glue work can overlap a neighbor's
  stream.

## How the compiler runs it

**1. Roots and tasks.** Host code before the first loop allocates scratch
tensors and views. Each top-level loop after that is a root. No statements
may sit between roots, except `hl.barrier()`, `hl.prefetch_code()` and the
PDL operations. Values cannot cross roots in registers; they must go
through tensors.

**2. Dependencies come from subscripts.** The compiler compares the regions
each task stores with the regions each later task loads. An edge where it
can tell which producer tasks a consumer needs becomes a keyed readiness
counter. An edge where every consumer needs every producer, or where an
access cannot be bounded, becomes a whole-root barrier.

- A task waits for a producer root at its **first read** of that root's
  output, in source order. So read inputs that are ready early first.
- Keep the producer's axis visible in the consumer's subscripts if you want
  per-key readiness.
- `HELION_LOGS=megakernel` prints the plan and why each edge was chosen.

**3. Workers, placement and dispatch.** The task-level schedule needs
`pid_type="persistent_blocked"` and `cross_loop_pipeline="static"` or
`"dynamic"`. The default, `"barrier"`, puts a grid-wide barrier between
roots instead.

Roots run in source order. Workers are numbered, and a root's first wave of
tasks starts on the workers after the ones the previous roots' tasks took,
so source order is also placement. There are two dispatch modes:

- **Static dispatch** fixes which worker runs each task.
- **Claimed dispatch** applies to a **guarded root**, whose body ends with
  `if <slowest-axis offset> < <live count>:` and has no else. Its live task
  count is decided by data, such as routing. After a fixed first wave,
  workers claim its tasks from a ticket counter, and skipped tasks still
  publish their readiness.

**4. The ring.** On the Gluon backend, with `num_stages >= 2` and
tensor-descriptor (TMA) loads, the kernel becomes one warp-specialized ring
kernel with partitions:

- TMA **producers** (2 warps each) filling a shared-memory ring of
  `num_stages` slots;
- an **MMA** partition issuing the tensor-core dots under the loops marked
  in `range_warp_specializes` (normally roots); the body issues the rest;
- the **body** (`num_warps` warps), which runs epilogues, softmax,
  reductions and stores;
- small helpers: claimer, pollers and publisher.

Each issuer (MMA partition, body) reads its operands through a **ring
channel** of its own, `num_stages` slots deep. Each slot is sized by the
widest step in its channel.

Weights do not depend on activations, so the producer streams them from
launch entry, ahead of each task's dependency wait. This is the single most
important property of a ring megakernel.

**5. Cross-rank data.** Tensor-parallel megakernels exchange data through
symmetric-memory tensors. A root stores into its rank's buffer, and a
*later* root reads peers' views (from
`torch.ops.symm_mem.get_remote_tensors`). The compiler orders these accesses
and carries readiness per allocation with a transport you can choose (see
`cross_loop_transport` in knobs.md). Same-rank edges can also travel through
cluster shared memory (DSMEM).

**6. Launch edges.** Programmatic dependent launch (PDL) is written in
source, never added by the compiler:

- `hl.pdl_wait()` before the first real root;
- `hl.pdl_launch_dependents()` where the next kernel may start launching;
- optional prefetch-only loops before the wait, which warm weights that do
  not depend on the previous kernel.

**7. One launch, one budget.** Every root shares one shared-memory and
tensor-memory carve, one warp layout and one cluster shape. A config that
does not fit fails with OutOfResources. The compiler never shrinks your
values to make it fit; you change the config or the source.

## Where the time goes

Keep this cost model in mind; profiling.md shows how to measure each part.

- **Streaming.** Phases that read weights are bandwidth-bound. Per-SM
  bandwidth is roughly bytes in flight divided by memory latency (Little's
  law), so ring depth times slot size is the lever. The floor is total bytes
  divided by HBM bandwidth.
- **Hops.** Every cross-worker edge costs a release on the producer (a fence
  that waits for that SM's own in-flight memory traffic) plus detection on
  the consumer. Each costs on the order of a microsecond, more under heavy
  streaming. Serial hops on the critical path add up, and short glue phases
  are mostly hops.
- **Waves.** A root with slightly more tasks than workers runs a second
  wave. A root that lands on workers still busy with an earlier root queues
  behind it.
- **Fixed per-task costs.** Cold code, the first loads after a wait, and
  epilogues.
- **Code size.** Large megakernels fetch instructions cold, and layout alone
  shifts timing by a few percent.

The gap to a strong hand-written kernel is usually hops and placement, not
streaming rate.

## Anatomy of a megakernel source

The shape below follows the served megakernels in
`pretuned_kernels/megakernels/`. Read one or two of them, along with their
module docstrings, which list the roots in launch order, before writing your
own.

The sketch below is illustrative, not a tested kernel:

```python
@helion.kernel(static_shapes=True, backend="gluon")
def mlp_block(x, w_up, w_down, residual, out):
    rows, hidden = x.shape
    act = torch.empty((rows, w_up.size(0)), dtype=torch.bfloat16, device=x.device)
    down = torch.empty((rows, hidden), dtype=torch.float32, device=x.device)
    hl.pdl_wait()
    hl.prefetch_code()
    # root: up projection and activation
    for tn, tt in hl.tile([w_up.size(0), rows], block_size=[128, None]):
        acc = hl.zeros([tn, tt], dtype=torch.float32)
        for tk in hl.tile(hidden):                  # K step from the config
            acc = hl.dot(w_up[tn, tk], x[tt, tk].T, acc=acc)  # weights as M
        s = acc.T
        act[tt, tn] = (s * torch.sigmoid(s)).to(torch.bfloat16)
    # root: down projection; each task waits for the act tiles it reads
    for dn, dt in hl.tile([hidden, rows], block_size=[128, None]):
        acc = hl.zeros([dn, dt], dtype=torch.float32)
        for dk in hl.tile(w_down.size(1)):
            acc = hl.dot(w_down[dn, dk], act[dt, dk].T, acc=acc)
        down[dt, dn] = acc.T
    hl.pdl_launch_dependents()                      # after the last weight stream
    # root: residual add
    for rt, rn in hl.tile([rows, hidden], block_size=[1, 1024]):
        out[rt, rn] = (down[rt, rn] + residual[rt, rn].float()).to(out.dtype)
    return out


def mk_config(bound):
    rows = int(bound.fake_args[0].size(0))
    lanes = max(16, 1 << (rows - 1).bit_length())   # token tile: the MMA's N
    return helion.Config(
        block_sizes=[lanes, 64, lanes, 64],         # loops without a block_size, in order
        num_warps=4, num_stages=4,
        pid_type="persistent_blocked", cross_loop_pipeline="static",
        **ring_config_fields(bound, loads=("x", "w_up", "act", "w_down")),
    )

run = compiled(mlp_block, mk_config, args)          # derived and cached per binding
```

`ring_config_fields` and `compiled` come from the shared `_ring_config`
module next to the served megakernels. A `# root: <label>` comment above a
root's loop names that root in logs and timelines.

Conventions that matter:

- **Weights as M, tokens as N.** Tensor-core MMAs need 64 or 128 rows in
  their first operand (M), while N can be as small as 8 or 16. At decode,
  put the weight's output rows in M and the tokens in N, and transpose the
  accumulator in the epilogue. Small batches then stay on tensor cores.
- **Sizes.** Specialize every size and stride (`hl.specialize`, or static
  shapes). Only values that really change per step stay dynamic: positions,
  lengths, routing.
- **Constants.** A module-level integer reaches the kernel as a runtime
  scalar. Use literals in the body, sizes read from tensors, or
  `hl.constexpr` parameters.
- **Image flags.** Structural variants (layer type, batch width,
  write-only boundaries) are `hl.constexpr` parameters that guard root
  bodies. A disabled root keeps an empty body. It still dispatches its
  tasks, so make its task count minimal when disabled. Code with the flag
  off stays identical.
- **Host code.** A user Python call in host code drops TMA for the tensors
  allocated before it (pitfalls.md). Compute plans in the caller and pass
  them in as constexprs.
- **Helpers.** Device helpers are straight-line functions on tiles. They
  cannot contain `hl.tile` loops or branch on tensor values, and they read
  with `hl.load` rather than subscripts.
- **Derived configs.** Derive the config from the binding. A function like
  `mk_config` above sets token tiles by row count, takes ring depth from an
  explicit per-width table, and picks `indexing` and
  `range_warp_specializes` by tensor name. Don't hand-maintain positional
  lists.
- **Tensor parallelism.** Take `group_name: hl.ProcessGroupName` as an
  argument and get peer views with
  `torch.ops.symm_mem.get_remote_tensors(buf, group_name)` in host code.
  The caller allocates the symmetric buffers and keeps them alive.
- **Shared blocks.** Reuse the shared building blocks before writing your
  own: `_flash_decode` (split-KV decode), `_sparse_mla`, `_paged_logits`
  (indexer logits) and `_topk` (exact top-k).

## Workflow for a new model

1. **Baselines and floors.** Measure stock serving with its best flags, and
   the strongest hand-written reference if one exists. Profile stock per
   module. Compute the byte floor per step. Record real-text routing
   statistics and dump real inputs and outputs for module checks.
2. **Biggest gap first.** Build one module megakernel at a time (attention,
   MoE, mixer), in new files behind an integration toggle. Check each one
   against a reference on real weights before touching performance.
3. **Correctness at every served shape.** Check:
   - every batch width and layer variant the server captures;
   - bitwise repeatability (except where FP32 atomic sums make the order
     nondeterministic by design), and runs with NaN-poisoned scratch;
   - that padded and dead lanes are finite;
   - that CUDA-graph replay matches eager.

   Any reduction order is acceptable if output dtypes match stock and
   accuracy holds.
4. **Read the plan and the code.** Check:
   - the dependency plan (`HELION_LOGS=megakernel`);
   - the generated Gluon: which loads ride the ring, where waits sit, which
     dots the MMA partition issues;
   - SASS for spills, fences and load widths.
5. **Profile and bound.** Take a timeline of the served shape and find the
   critical path. Bound each idea by hand-editing the generated code before
   building it.
6. **Iterate in source first.** Root order, task shapes, folds, image flags,
   then config. Census the generated code of every served image, and A/B
   only what changed.
7. **Validate served.** Run a palindromic A/B against stock and the
   reference on one node, with frozen caches, an engagement guard, accuracy
   checks and long-context points.
8. **Cover every width.** Fail loudly instead of falling back to the stock
   path at any captured batch size.

## Principles

- **Bound before you build.** Every performance hypothesis gets a measured
  bound from a hand-edited copy of the generated code, inside the full
  kernel. Most "obvious" levers don't survive this.
- **Source first, then config.** Root order, task shapes, folds and
  per-shape tables in source are the main levers. The config tunes; it does
  not restructure.
- **Explicit and transparent.** Choose structure with explicit, per-shape
  tables in source (an `hl.constexpr` plus a table keyed by width), not with
  thresholds or cost rules buried in helpers. A config that does not fit
  failing with OutOfResources is fine.
- **Verify that knobs took effect.** Some entries are dropped quietly when
  they cannot apply, and the compiler makes several decisions itself (knobs.md
  lists them). Check the generated code, not the config.
- **One source of truth.** Share bodies and blocks between variants. Copies
  drift.
- **Always three columns.** Every table shows yours, stock and the
  reference, at the shapes that are served.
- **Codegen identity before A/B.** Don't time a change whose generated code
  did not change. Time only the images whose code did change.
- **The served step decides.** Chains and module benches are for ranking
  ideas. Verify matters more than draft, and long context matters as much as
  short.
- **Consolidate.** Fewer launches and fewer glue kernels are worth landing
  even when neutral, as long as nothing regresses.
