# Known Gaps

This file tracks reproducible defects on `main` whose fixes were too
large for the change that found them. Follow [Fix What You Find](AGENTS.md#fix-what-you-find).
Include wrong results, crashes on valid programs, out-of-bounds accesses
and incorrect analysis that affects later decisions. Omit deliberately
unsupported forms, missed optimizations and feature requests.

Use the same `## lowercase-slug` in the entry and any `Deferred:` review
note. Add the entry when deferring a defect and name it in your reply.
Reviewers check new and revised entries. Keep the description accurate
at the commit that contains it. Fix small defects when you find them and
remove the entry in the commit that fixes it.

Keep each entry short. Prefer one minimal reproducer per distinct failure
and a representative result over a run log. Use these five fields.

- Area: component, affected backends and configuration.
- What is wrong: trigger, expected and observed results, and where measured.
  Distinguish code inspection from execution.
- Since: introducing change if known, otherwise present on `main` when listed.
- Why deferred: the specific obstacle or tradeoff.
- Pinned by: tests that hold the current behavior, or none.

<a id="ptxas-signed-extrema-chains"></a>
**Historical note for `ptxas-signed-extrema-chains`.** CuTe DSL 4.7.0
(CUDA 13.3) could drop a negation in signed int16 and int32 min/max
chains. In form 2, `inner = torch.maximum(-v, -(v * 2))` fed
`torch.maximum(inner + (v - v), -(v + 1))`. The supported 4.8.1
assembler kept the negations. All 270 B200 comparisons across the
seven reported forms and their variants matched eager at `995e22518`,
consistent with the earlier 36 passing GB300 launches. Those checks
predate the 4.9.0 pin and have not been repeated with that release.

Comments and test docstrings that cite this name for wrong results
describe the **4.7.0 assembler**, even where written in the present
tense. The unsigned keys, restrictions on proving row lengths and
tcgen05 refusals remain as precautions. The probes checked the reported
chains on 4.8.1. They did not test removing any of these guards.

The former cases were (1) stack and unbind, (2) an identity between
extrema, (3) the same in a loop, (4) nested cast and negation pairs,
(5) two-step widening of int16, (6) compare and select, and (7) integer
`torch.fmax` or `torch.fmin`. The checks used 16 × 256 int16 and int32
inputs with two seeds, six element layouts and three loop layouts.

## concurrent-sessions-in-one-environment

- Area: one bound kernel's `CompileEnvironment` entered by two threads at
  once, every backend.
- What is wrong: Nothing keeps two sessions in one environment apart,
  except where Dynamo's compile lock is held (Metal's renders, entries
  made under `torch.compile`). Entering the environment enters its fake
  mode, whose stack of replaced modes is shared by every thread, so the
  thread that leaves first pops the other's record and restores the
  other's ambient mode on itself. Both sessions also share one shape
  environment. A test that holds one thread inside sees a second enter
  (`main` 235b10086, Triton, CPU).
- Since: on `main` when the entry was added.
- Why deferred: A lock of the environment's own deadlocks against
  Dynamo's compile lock, which eager code generation takes inside the
  environment and `torch.compile` holds around it. Taking the compile
  lock on every entry leaves a forked child waiting for good, so a fix
  needs one lock order and fork handling.
- Pinned by: none.

## host-tensor-under-a-device-name

- Area: Host tensor names inside device loops on every backend.
- What is wrong: the name is not the tensor. `visit_Assign`
  (`helion/_compiler/device_ir.py`) binds `w = y` to a `_new_var` copy,
  which the host function holds no name for, and binds an item of a list
  to the tensor that the tracer holds for the list at that moment, as it
  binds a tuple target (`a, b = y, z`) to the tensor itself. Since
  "[compiler] Resolve stable storage-only tensor names in device loops
  (#5234)" (`helion/_compiler/host_tensor_aliases.py`), a name that one
  local assignment binds is the tensor for indexing, memory operations,
  prefetches and metadata reads where the assignment dominates its reads,
  its source stays fixed and every live use of the copy is covered:
  through `w = y`, a load, a store and a prefetch have the code of `y`'s
  own name. A memory operand through another name of host storage (a
  copy of a copy, a join of two tensors) is refused with
  `TypeInferenceError` from `HostFunction.tensor_argument_origin`, a
  limit (CuTe's computed-fragment path compiles one,
  `a = t; w = a; out[b, :, :] = w[b, :, :] + 1.0` over a tile of block
  1, and addresses `t` by its own strides). With
  `x = torch.arange(8.0)`, `y = x + 100`, `z = x + 200` and `out` of
  zeros, each form in a kernel of its own, bound on the CPU at `main`
  9252655f2, run in Triton's CPU interpreter, on CuTe's thread simulator
  and under pallas-interpret, and Metal's code read:

  1. A prefetch through a name that #5234 does not resolve
     (`a = y; w = a; hl.prefetch(w, [tile])`) where the prefetch is
     dropped (CuTe, Pallas, Metal, and Triton without PTX): no lowering
     prints its address, and the copies' statements stay in the code and
     name the tensor's placeholder, a failure at the launch. Its error,
     `HostTensorDirectUsage` in the operation `prefetch`, asks for a
     load, which a prefetch does not need. The same with the prefetch
     alone in an arm (`if x[0] > -1: hl.prefetch(w, [tile])`) on CuTe,
     Pallas and Metal, where the error names the operation `branch`.
     Triton with PTX prints the address and refuses the name with
     `TypeInferenceError`.
  2. A branch or an inner loop that reads a name of the tensor, if only
     for its size, takes the copy as an operand
     (`w = y`, then `if x[0] > -1: out[tile] = x[tile] + w.size(0)`, or
     the same in `for _ in hl.grid(2):`), in a kernel where every planned
     use of a name that #5234 would resolve is a metadata read:
     `resolve_stable_tensor_aliases` then gives up on every plan (a
     memory operand through such a name anywhere in the kernel,
     `u = x; t = u[tile]`, resolves the size read too). Its code names
     the tensor's placeholder, a failure at the launch on the four
     backends, with `HostTensorDirectUsage` in the operation `branch` or
     `inner loop`, which asks for a load that the kernel does not need.
     With `y.size(0)` in place of `w.size(0)` the code holds no
     placeholder and runs right in Triton's CPU interpreter and under
     pallas-interpret. (The placeholder is what a lowering prints for a
     host tensor that nothing loads, the undefined `_host_tensor` on
     `main` and `_unloaded_host_tensor_y` with the commit that added this
     entry; a launch that fails on it raises `HostTensorDirectUsage`
     naming the tensor and a use of it there, the backend's `NameError`
     on `main`.)
  3. A name that is bound to the tensor itself, a named item of a host
     list or a tuple target, and that a device branch or loop rebinds
     keeps its first tensor: a wrong result. With `sources = [y, z]` above
     the loop,

     ```python
     for tile in hl.tile(x.size(0)):
         v = sources[0]
         if x[0] > -1:  # or: for _ in hl.grid(2):
             v = sources[1]
         out[tile] = v[tile]
     ```

     stores `y` where eager stores `z`, 8 of 8 elements, with the branch
     and with the loop; and a loop that reads the name ahead of its
     rebinding (`v = sources[0]`, then in `for i in hl.grid(8)`:
     `out[i] = v[i]` followed by `v = sources[1]`) stores `y` in every
     element, 7 of 8. Tuple targets that a loop swaps (in a device loop,
     `for _ in hl.grid(1):` `a, b = y, z`, then in an inner
     `for i in hl.grid(8)`: `out[i] = a[i]` followed by `a, b = b, a`)
     store `y` in every element where eager stores `y` and `z` in turn,
     4 of 8. With `a, b = y, z` in host code above the loop instead, the
     bind raises an `InternalError` on the four backends (a `KeyError`:
     the tensor is not in `tensor_to_origin`).
  4. An item of a host list that device code changed in place before
     the read (through a call, or in a branch that does not run) is the
     item that the tracer holds: `container-changed-in-place` has it.
  5. What Python decides from the copy while the kernel is traced: its
     layout and its identity. The copy is another object than the
     tensor, laid out anew, and so is the copy that `b = a` makes of a
     value of device code. A read through a name that the kernel's
     source binds once, to a name that it binds at most once, is asked
     of the tensor (`w.stride(0)`, `w.storage_offset()`, `w.is_contiguous()`, `w is y`,
     `id(w)`, `torch.Tensor.stride(w, 0)`, `getattr(w, "stride")`), in
     the body of an inner loop and in the arm of a branch as well, which
     the tracer hands a copy of each value bound outside. With dynamic
     shapes this also covers a Python helper's direct read of an input's
     stride or storage offset through such a name. These cases remain:
     - through a name with a second binding, or assigned from one. With
       `a = x[tile]`, `o = x[tile] + 1`, `w = a` and then
       `for _ in hl.grid(2): if x[0] > 100: w = o` (never taken),
       `if w is a:` takes the else arm; and in
       `for _ in hl.grid(2):` the body `if w is a: ...` followed by
       `w = o` takes the else arm on both trips, where eager takes the
       true arm on the first.
     - With static shapes, a Python function of the kernel's module
       called with the name (`def first_stride(t): return t.stride(0)`,
       then `out[tile] = x[tile] + first_stride(w)` with `w = y`), and
       a view of the name (`w.t().stride(0)`), read the copy's stride.
       With every second element of a tensor as `y`, each adds 1 where
       eager adds 2, 8 of 8 elements. With `y` in place of `w` that
       static binding is right. The offset is 0 even for `y` itself
       (`tensor-storage-property-taken-at-trace-time`). Checked in
       Triton's CPU interpreter, on CuTe's thread simulator and under
       pallas-interpret.
     - With dynamic shapes, a view **made inside a Python helper** can
       keep a literal stride even when the helper gets the input itself.
       With `def step(t): return t[:].stride(0)` or
       `def step(t): return t.t().stride(0)`, a grid loop storing
       `step(y)` or `step(w)` after `w = y` emits a store of 1 for
       `y = torch.arange(32)[4:12]`. The binding serves
       `torch.arange(32)[:16:2]` too, where Python returns 2. Rendered
       on CPU with Triton at `origin/main` 5dee2072f and here. Calling
       `first_stride` directly on either name now reads the runtime stride.
- Since: on `main` when this entry was added.
- Why deferred: A general fix needs to merge bindings across control
  flow and separate runtime metadata from trace-time constants. A helper
  can make arbitrary views. Their storage identifies possible owners,
  but recovering the stride expression needs the view operations and
  their axes. Keying every owner's entire layout would lose reuse even
  for a helper testing a single stride for zero.
- Pinned by: `test/test_unloaded_host_tensors.py::test_a_rebound_item_of_a_host_list_still_keeps_its_first_tensor`
  (form 3 with the branch, in Triton's CPU interpreter),
  `test/test_unloaded_host_tensors.py::test_a_copy_that_only_a_dropped_prefetch_takes_has_an_entry`
  (form 1, CuTe's and Pallas's code) and
  `test/test_unloaded_host_tensors.py::test_the_record_names_an_inner_loop_or_a_branch_by_its_words`
  (form 2's record on the four backends).

## cute-topk-store-mask-without-a-thread-for-its-flags

- Area: CuTe backend, a `torch.topk` output stored under an `extra_mask`
  with a flag per stored column.
- What is wrong: output `j` of a top-k is held on the lane at position `j`
  of the sorted dim, a flag on the lanes of the row the store is written
  through. The store is guarded, and right, where a thread holds both for
  every column whose flag can be set. No such thread is named in three
  layouts: the row of flags shares a thread axis with the sorted dim and a
  column has no thread of both rows (fewer threads than such columns,
  their count no multiple of the sorted row's, which happens beside another
  root loop whose row is as wide as the sorted one; or the two rows in
  vectors of different widths or thread counts); the row is rolled in a
  loop of its own (`reduction_loops`); the store's index names no row (an
  `hl.arange`). There a mask whose flags are known to vary is refused by
  name: one with a load below them, or computed from an `hl.arange` by
  statements that are placed or whose value is computed (ATen operations on
  ranges of literal lengths and numbers). Any other mask keeps the store
  without a guard, in which every thread that holds output `j` stores it
  under the flags of its own lanes: a column is stored when any of those
  flags is set. With `x` of 2 x 32, `y` of 3 x 32, `flags` of 3 x 4, static
  shapes and the default config:

  ```python
  for tile in hl.tile(x.size(0)):
      first[tile, :] = x[tile, :] * 2
  for tile in hl.tile(y.size(0)):
      values, _ = torch.topk(y[tile, :], 4, dim=-1)
      counted = torch.cumsum(torch.ones_like(flags[tile, :]), dim=-1) > 2
      hl.store(second, [tile, slice(None)], values, extra_mask=counted)
  ```

  `counted` is false, false, true, true in every row, and eager stores
  columns 2 and 3. The generated code, run on a CPU model of the launch,
  stores columns 0 and 1 of every row as well, 6 of the 12 elements: two
  threads walk the four flags in two lanes, so the threads that hold
  outputs 0 and 1 hold the flags of columns 2 and 3 too. The same kernel
  with `> 0` in place of `> 2` (one flag per row by its values) is right,
  which is why the form is not refused. A scan of a range,
  `torch.cumsum(hl.arange(4)[None, :], dim=-1) > 2`, is the same case: the
  scan is no ATen operation in the traced kernel, so its value is not
  computed.
- Since: on `main` when this entry was added, there for every mask with a
  flag per column; the commit that adds this entry guards or refuses the
  others.
- Why deferred: Computing the value on the flag's thread needs another
  lane model for `_cute_topk_store_index_exprs`, which changes every
  top-k store. A refusal needs an interpreter for statements that are no
  ATen operation, or it refuses right masks with one flag per row.
- Pinned by: the store without a guard that the kernel above and the scan of a
  range compile to, in
  `test/test_cute_selection_network.py::test_topk_store_keeps_its_code_where_no_thread_has_an_unplaced_flag`.

## cute-top-1-into-memory-that-another-access-may-touch

- Area: CuTe backend, a `torch.topk` with `k = 1` whose output is stored into
  several columns, into a tile other than the sorted one, or through a stack
  tensor, in a kernel with one of these for any such top-1:
  - another access of the kernel's launch that may touch the same elements,
    at any place: also another store of the same top-1, and one in an inner
    loop or a branch;
  - memory that the launch writes and that a second name may reach, by a
    read or a write: a pointer (`hl.stacktensor_like`), or a tensor that is
    not proven to share no memory with the first one. The proof is about
    whole buffers. So two slices of one buffer count even if they are apart,
    and so do two arguments of a module that checks no call, as the
    ahead-of-time cache writes it;
  - a load of a tile's index under a mask, anywhere in the launch, as
    `hl.load(row.index, [slice(None), None], extra_mask=mask)`: it is 0 where
    the mask is not set, which the proof does not know;
  - lanes without a column of their own: those of a tile whose index
    broadcasts with a range, a slice or the index of another tile, as in
    `out[row.index[:, None], order[column], hl.arange(8)]`, those of two slices
    or of a slice and a range that broadcast and whose lengths are not known to
    be equal, as in `out[row.index[:, None], order[:], positions[:n]]`, or under
    a mask with flags along another dim than the last that are not known to be
    on its lanes, as those of an `hl.arange`;
  - what looks like such a broadcast: a constant beside the index of a tile, if
    it comes from outside of an inner loop or is computed from a range or a
    slice (`hl.arange(8) // 8`);
  - at the config, a refusal with all columns filled, such as that of flags
    that are loaded as `flags[tile, :]` for a store through `hl.arange(4)`,
    in a row of symbolic size. The kernel is then generated again
    (`CuteRegeneration.run`).

  There is one answer for the kernel, so one of these also leaves its other
  top-1s in one column, those of another launch behind an `hl.barrier()` too.
- What is wrong: only the first lane of the sorted row stores the output,
  so one column is filled and the others keep what they had. (Without a mask,
  that lane fills a bounded slice of a tensor of one dim, in a loop, and
  another tile whose index is loaded or has a scalar behind it, as in
  `out[row, order[column]] = value` and `out[row, column, 0] = value`.) A
  store through a stack tensor has no guard for that lane, and the others
  store 0. In all other kernels every column is filled, unless the store goes
  wrong with any value, also with a number, as with static shapes beside an
  `hl.arange` and a slice of its length
  (cute-free-range-matched-to-a-tile-by-size). One such form has no entry of
  its own: an index that is loaded over a slice has the lanes of another slice
  of its length. So
  `hl.store(out, [slice(None), row.index[:, None], cols[:]], value)`, with as
  many planes in `out` as elements in `cols`, stores `out[i, row, cols[i]]`
  only. With `x`, `y` and `out` of 16 x 8, on an H100 at the default config:

  ```python
  for row in hl.tile(x.size(0)):
      value, index = torch.topk(x[row, :], 1, dim=-1)
      out[row, :] = value
      out[row, 2:3] = index.float()
      out[row, :4] = y[row, :4]
  ```

  Columns 4 to 7 keep what they had.
- Since: on `main` when this entry was added, there also without such an
  access.
- Why deferred: The lanes run one behind the other. If every lane stores
  its column, a later lane writes it over what an earlier lane has stored
  behind the top-1. The passes over the lanes order most of such accesses
  or refuse the kernel, but they relate two accesses by the name of their
  tensor (cute-lane-loop-runs-accesses-lane-by-lane), do not see one at a
  place that all lanes share under a mask of each lane, and leave the nest
  of a register tile as it is where they refuse it. `main` is right where a
  later store covers the other columns. A fix has to run the lanes once for
  each step between two barriers. For the flags it has to know the length
  of a row of symbolic size: the range takes the lanes of a dim that has
  its length in the config, which may be the tile.
- Pinned by: the values that are right, in
  `test/test_cute_selection_network.py`,
  `test_a_top_1_fills_its_columns_only_if_nothing_else_touches_them`,
  `test_a_top_1_stores_nothing_where_no_lane_has_all_of_its_indices` and
  `test_a_top_1_fills_its_columns_only_in_memory_that_is_known_to_be_apart`,
  and in `test/test_cute_topk.py`,
  `test_the_last_store_of_a_row_wins_beside_a_top_1`,
  `test_the_last_store_through_another_name_wins_beside_a_top_1`,
  `test_a_read_by_another_name_is_ahead_of_a_top_1`,
  `test_other_accesses_keep_their_order_beside_a_top_1`,
  `test_a_top_1_fills_its_columns_in_each_launch_or_in_none` and
  `test_two_stores_of_a_top_1_with_columns_in_common_compile_behind_a_sum`.
  That one lane stores is pinned by
  `test_a_pointer_beside_a_repeated_top_1_leaves_it_in_one_lane` and
  `test_a_repeated_top_1_needs_the_lanes_of_its_flags`.

## cute-two-rows-of-one-root-on-one-thread-axis

- Area: CuTe backend, several root loops, one root with two full slices
  where one is as long as another root's slice, static and symbolic
  shapes.
- What is wrong: full slices of one size share a block, in whichever
  root loops they stand, and the dispatcher lays a reduction block out in
  one root, the one whose block-id range holds it
  (`TileStrategyDispatch._root_branches`,
  `helion/_compiler/tile_dispatch.py`). A root that uses another root's
  block beside a row of its own gets both on the first reduction axis,
  each indexed by `thread_idx()[0]`. A thread then holds one element of
  the two rows' cross product for each lane, its diagonal, and a value
  over both rows is computed and stored along that diagonal only. With
  `x`, `first` of 10 x 32, `y`, `second` of 5 x 32 x 8, symbolic shapes
  and `block_sizes=[1, 1]`:

  ```python
  for tile in hl.tile(x.size(0)):
      first[tile, :] = x[tile, :] * 2
  for tile in hl.tile(y.size(0)):
      second[tile, :, :] = y[tile, :, :] * 2
  ```

  1,240 of the 1,280 elements of `second` differ from eager's, and 1,180
  at `block_sizes=[4, 4]`, in bounds, on a CPU model of the launch
  (every thread of every block runs the generated code) on `main`; a run
  on a B200 in sentinel buffers, on the stack that adds this entry, gave
  the same counts and changed no sentinel element. A value with a
  literal dim meets a row in the
  same way: with `x`, `first` of 2 x 16, `w`, `second` of 3 x 16 and
  `num_threads=[0, 0, 4, 4]`, `weighted = hl.full([tile, 16, 4], 0.5) *
  w[tile, :].unsqueeze(-1)` followed by `second[tile, :] =
  weighted.sum(-1) + w[tile, :]` in the second loop has all 48 elements
  of `second` wrong on that model, with static and with symbolic shapes.
  Rows that meet only in a value that is one number along both are right:
  `hl.full([tile, 16, 4], 0.5).sum(-1) + w[tile, :]` in that kernel
  stores eager's values.

  On that model, over 20,135 kernels of two and three root loops with
  full slices of different lengths, 997 cases that compile store other
  values than eager's for this reason, on `main` and on the stack that
  adds this entry: 609 in bounds (198 with static and 411 with symbolic
  shapes) and 388 with static shapes that also had an access outside
  their tensor at that commit, from threads past a narrower row.
- Since: on `main` when this entry was added.
- Why deferred: Rows that meet only in a value constant along both are
  right and must keep compiling, so a refusal needs a dataflow analysis
  over every operation, branch and loop. A built refusal refused right
  kernels in two review rounds, and a thread axis per row changes the
  launch shape of every such kernel.
- Pinned by: none.

## cute-row-of-a-loop-between-two-over-one-registered-block

- Area: CuTe backend, several root loops, `hl.register_block_size` ahead of
  them, and a full slice, or an `hl.arange` whose length is no power of two, in
  a loop ahead of a later loop over the registered block.
- What is wrong: `TileStrategyDispatch._root_branches`
  (`helion/_compiler/tile_dispatch.py`) gives a row to the root loop whose
  block ids lie around the row's own. The registered block has a lower id
  than all of them, so the range of the loop ahead of its own is empty, and
  the row belongs to no loop. What counts the threads of the launch by the
  root loops misses those of the row.

  ```python
  block = hl.register_block_size(2, 64)
  for i in hl.tile(v.size(0)):
      q[i] = v[i, :].sum(-1)
  for z, y, x in hl.tile([5, 257, 101], block_size=[None, None, block]):
      hl.atomic_add(out, [z, y, x], w[z, y, x])
  ```

  With `v` of 300 x 64 all 8 threads of the row's axis add: `out` holds
  eight times `w` at the default config, in all of 20 launches on a B200.
  A sum in tiles beside such a row takes neighbours for one group that are
  none. With `v` of 4,096 x 32 this kernel is refused for that at its default
  config (`reduction_threads.py`), and it would not have to be:

  ```python
  block = hl.register_block_size(256)
  for i in hl.tile(v.size(0)):
      total = hl.zeros([i], dtype=torch.float32)
      for k in hl.tile(v.size(1)):
          total = total + v[i, k].sum(-1)
      q[i] = total + v[i, :].amax(-1)
  for i, j in hl.tile([4, 256], block_size=[None, block]):
      x[i, j] = x[i, j] + 1
  ```

  The launch can also be wider than the row. Here a row has 4 threads along axis
  0, and the range makes it `block=(64, 4, 4)`. Nothing keeps the other 60
  threads from the row. Threads 4 to 7 add up its columns 4 to 67, so four of the
  next row's, and store that sum to `y[i]`, too. In the last row they read past
  the end of `x`:

  ```python
  block = hl.register_block_size(512)
  for i in hl.tile(x.size(0)):
      y[i] = x[i, :].sum(-1)
  for i, j in hl.tile([2, 512], block_size=[None, block]):
      u[i, j] = u[i, j] + 1
  for i in hl.tile(2):
      c = hl.arange(512)
      v[i, c] = v[i, c] + 1
  ```

  With `x` of 300 x 64 at least 165 of the 300 sums were wrong at the default
  config, in each of 60 launches on a B200. With
  `y[i, :] = x[i, :] - x[i, :].sum(-1, keepdim=True)` in the first loop, 60
  values are also stored past the end of `y`.

  And at `block_sizes=[4, 1, 4]` this kernel is launched with one of the 16
  threads of a row, and never writes 120 of the 136 elements of `y`:

  ```python
  block = hl.register_block_size(96)
  for i in hl.tile(96, block_size=block):
      p[i] = p[i] * 2
  for h in hl.tile(8):
      c = hl.arange(17)
      y[h, c] = x[h, c] + 1
  for i, j in hl.tile([3, 32], block_size=[None, block]):
      o[i, j] = m[i, j]
  ```
- Since: on `main` when this entry was added.
- Why deferred: of 56,360 random configs on GB300s, a repair that takes the
  loop of a row from the graphs (`_roots_using`) made 2,254 right, but it
  refused 16 that are right today, three of them default configs. There a free
  range had to move to an axis of its own, and then another loop's threads
  shared the axis of a sum. That needs a rule for the axes of ranges first,
  and a commit of its own. To refuse each launch that is wider than a row's sum
  would cost kernels that are right. Behind the loop with the range,
  `y[i, :] = x[i, :] - x[i, :].sum(-1, keepdim=True)` has a mask that keeps the
  other threads from storing. 12 configs of such a kernel were right in 20
  launches each on a B200.
- Pinned by: none.

## cute-load-behind-per-lane-atomics-reads-early-lanes

- Area: CuTe backend, a load after per-lane atomics on its tensor in a
  tile body whose lane loop nest is kept whole (nested reduction or
  `hl.rand` comparison).
- What is wrong: The load stands inside the lane loop behind each lane's
  atomic, so it reads the atomics of lanes up to its own, where the
  program loads after every atomic of the tile. With `x` of 1024 x 32
  (bfloat16, `x[i, j] = ((32 * i + j) * 7 + 3) % 9 - 4`), `count` of 32
  (float32, `count[j] = j + 1`), static shapes,
  `block_sizes=[1024, 16]`, `num_threads=[1, 4]`,
  `cute_vector_widths=[1, 4]`,
  `cute_lane_layouts=["strided", "blocked"]` and `cute_vloop_sink=True`

  ```python
  m, n = x.size()
  out = torch.zeros(n, dtype=torch.float32, device=x.device)
  block_m = hl.register_block_size(m)
  block_n = hl.register_block_size(n)
  for tile_n in hl.tile(n, block_size=block_n):
      old = hl.atomic_add(
          count, [tile_n], hl.full([tile_n], 1.0, dtype=torch.float32)
      )
      second = count[tile_n.id * block_n + 1]
      acc = old * second
      for tile_m in hl.tile(m, block_size=block_m):
          acc += torch.sum(x[tile_m, tile_n].to(torch.float32), dim=0)
      out[tile_n] = acc
  return out
  ```

  on a CPU model of the launch 2 of 32 elements of `out` differ with the
  threads in order (`out[0]` is 1.0 for 2.0) and 8 in reverse order. With
  `cute_rng_stream="word0"`, `x` and `count` of 16 (float32,
  `x[i] = i + 1`, `count[i] = 10 * i + 3`),
  `seeds = torch.tensor([12345])`, `block_sizes=[8]` and
  `num_threads=[1]`

  ```python
  out = torch.empty_like(x)
  for tile in hl.tile(x.size(0)):
      keep = hl.rand([tile], seed=seeds[0]) > 0.1
      hl.atomic_add(count, [tile], 1.0)
      c = count[tile.begin + 1]
      out[tile] = keep.to(torch.float32) * x[tile] * c
  return out
  ```

  `out[0]` is 13.0 for 14.0 and `out[8]` 837.0 for 846.0 on the model. A
  load of the first lane's element is right in both kernels.
- Since: on `main` before "[cutedsl] Fix reduction kernels that failed
  to compile or gave wrong results (#4935)" for one layout: the kernel
  above with one thread and all 16 columns as vector lanes
  (`num_threads=[1, 1]`, `cute_vector_widths=[1, 16]`) compiles at
  be339aaf5, and of the variants loading `count[tile_n.id * 16 + k]`
  the 15 with `k > 0` are wrong on the model. #4935, which keeps the
  barrier in the tile's lane loop beside the nested reduction, admitted
  the layouts with several threads on the columns, the reproducer's
  among them (refused at be339aaf5).
- Why deferred: The load must run after every lane's atomic, a
  redistribution of the nest that the pass expanding the placeholder
  would have to build. A refusal by form alone refuses the right loads of
  a first lane's element.
- Pinned by: test/test_cute_vloop_sink.py,
  `test_a_load_of_a_later_lanes_element_after_the_atomics_runs_per_lane`
  (the atomic, the barrier and the load in one lane loop).

## cute-atomic-converts-a-product-per-lane

- Area: CuTe backend's scalar matmul, `hl.atomic_add` of a product in an
  integer dtype that cannot hold its sum over K, with more K elements
  than threads.
- What is wrong: Each thread walks its share of the K tile in lanes, and
  the atomic adds every lane's partial sum on its own
  (`CuteAtomicLaneRoute.PER_LANE`). The partial sum takes the product's
  dtype first, so it wraps or truncates once per lane instead of once per
  tile.

  ```
  for rows, columns, inner in hl.tile([x.size(0), y.size(1), x.size(1)]):
      hl.atomic_add(
          out,
          [rows, columns],
          hl.dot(x[rows, inner], y[inner, columns], out_dtype=torch.int16),
      )
  ```

  With operands of 32 x 64 and 64 x 48, `out` in int32 and K tiles of 32,
  of 1,536 elements (GB300, `main` ebd2f0080), int8 operands of 64 to 127
  give 906 wrong on 8 K threads, all on one and none on 32. With
  `out_dtype=torch.int32` and operands in [-2, 2), bf16 gives 1,070,
  1,359 and none, and fp32 gives 1,378 on 8 threads and on one. Results
  are right while sums fit int16 or products are whole numbers.
- Since: on `main` when the entry was added.
- Why deferred: The route that completes the sum first
  (`CuteAtomicLaneRoute.OWNED`) has no schedule for an atomic beside the
  K lanes of a grid's tile and refuses the config. Sending these products
  there refuses the default config, which is right while the sums fit.
- Pinned by: `test_an_atomic_converts_each_product_as_before`
  (test/test_cute_dot_out_dtype.py), the conversion of a partial sum to uint8.

## cute-held-pointer-store-touches-no-tensor

- Area: CuTe lane-loop nest check (`_tensor_accesses` in
  `lane_loops/statements.py`), per-lane stores through a pointer of
  unknown origin in a root body.
- What is wrong: A store through `cute.make_ptr(...)` of an address, or
  through a name not bound from a tensor's iterator, is read as touching
  no tensor. A lane-invariant load of the pointed-to tensor then stays in
  the lane loop. Given to `distribute_lane_loops()` with one row lane
  loop of eight lanes, this body keeps the load of
  `buf[tile_offset_0 + 1]` after the branch.

  ```python
  acc = cutlass.Float32(7.0)
  if flag:
      (cute.make_ptr(cutlass.Float32, cutlass.Int64(addr), cute.AddressSpace.gmem) + cutlass.Int32(indices_0)).store(acc)
  w = (buf.iterator + cutlass.Int32(tile_offset_0 + 1) * cutlass.Int32(buf.layout.stride[0])).load()
  (out.iterator + cutlass.Int32(indices_0) * cutlass.Int32(out.layout.stride[0])).store(acc * w)
  ```

  With `flag` true, `addr` the address of `buf`, `buf` zeros and
  `tile_offset_0` 0, `out[0]` is 0 where the program stores 49. The
  other seven elements are right. The same store spelled through the
  tensor's name is refused.
- Since: on `main` when this entry was added (measured on a5e5b3a09).
- Why deferred: Reading such a store as a write of every tensor refuses
  right kernels (`test_size_one_stack_tensor_store`). The check would
  need a pointer analysis, since the address given to `cute.make_ptr` is
  a runtime value.
- Pinned by: test/test_cute_lane_loop_distribution.py,
  `test_a_store_through_a_pointer_bound_from_a_tensor_writes_that_tensor`
  (the `make_ptr` case placed as above) and
  `test_a_store_of_unknown_origin_writes_every_tensor_where_origin_main_kept_the_nest`.

## cute-standalone-module-reads-again-behind-an-alias

- Area: CuTe lowerings that read a loaded tensor again (`hl.split`,
  reshape between threads, matmul K loop, a sort, a top-k and the serial
  fallback of a scan), in the standalone ahead-of-time module where
  `storage_facts_enforced` is false.
- What is wrong: The first three ask `_tensor_written_anywhere`, which
  treats two arguments as two memories where the binding proved it. A bound
  kernel binds again for an aliased call, but the module checks no call and
  runs the same code. A sort, a top-k and a scan do not use that proof in the
  module (`_stores_before_reread`): they read their row again where only
  another argument is stored to, and are refused where the row also needs a
  copy.

  ```
  for rows in hl.tile(x.size(0)):  # x is n x 2
      value = x[rows, :]
      y[rows, :] = 0.0
      left[rows], right[rows] = hl.split(value)
  ```

  Code generated under `without_storage_facts()` reads `x` again for both
  halves, behind the store to `y`. Called with `y` for `x`, 1024 x 2
  fp32, all 2,048 elements are wrong (`block_sizes=[8]`,
  `num_threads=[8, 2]`, measured on GB300). With two memories they are
  right.
- Since: on `main` when the entry was added.
- Why deferred: Without the binding's proof, a stored argument could alias the
  load. Rejecting every config that rereads an operand would rule out many
  working configs. Of 40 random configs of a 64 x 64 matmul, 9 in fp32 and 29
  in int32 read an operand again. A sort that copies its row for each store to
  another argument would be right on one thread only: nothing orders the copy
  and the stores of other threads
  (`cute-static-shapes-leave-overlapping-arguments-unordered`). A fix needs call
  checks like `_standalone_validate_aliases`.
- Pinned by: none.

## cute-free-range-load-stored-along-a-symbolic-slice

- Area: CuTe thread axis of a free `hl.arange` (`_cute_iota_expr`),
  whose loaded value is stored along a full slice of symbolic size.
- What is wrong: With symbolic shapes the range gets another thread axis
  than the store's slice, which renders as `thread_idx()[0]`. With `w`
  and `second` of 3 x 2, 3 of 6 elements differ from eager.

  ```python
  for tile in hl.tile(w.size(0)):
      second[tile, :] = w[tile, hl.arange(2)] * 2
  ```

  For `w = [[1, 2], [3, 4], [5, 6]]` eager gives
  `[[2, 4], [6, 8], [10, 12]]`. At `block_sizes=[1]` two threads race
  with unequal values. A CPU thread model gives
  `[[4, 4], [8, 8], [12, 12]]` and a B200 gave
  `[[2, 2], [6, 6], [10, 10]]` in each of 20 launches. At the default
  block size of 4 there is no race, and both the model and a B200 give
  `[[2, 2], [6, 6], [12, 12]]`. Static shapes are right at both configs.
- Since: on `main` when this entry was added.
- Why deferred: A range's lane is chosen where it is lowered, before the
  store is known. Extending `FreeArangeLanes` moves free ranges of
  working kernels to other thread axes, which needs device timing
  measurements.
- Pinned by: none.

## refused-cached-winner-outside-bound-autotune

- Area: the autotune caches whose hits are stored winners (local, remote,
  an application's own), on every backend, read on a path that compiles
  the hit outside `BoundKernel.autotune`, `Kernel.autotune_multi` and
  fusion autotuning: a kernel with `autotune_handoff=True`, and an
  application that calls a cache's `autotune()` and compiles the result
  itself.
- What is wrong: a stored winner that the kernel's code generation refuses
  with `BackendUnsupported` (one that an earlier version stored and this
  one no longer generates; `Backend.refuses_cached_config` answers from the
  config and keeps it) is a hit on every call, so the call fails every
  time and the kernel is not tuned again. The handoff benchmarks the hit
  as its finalist inside `Backend.autotune` (`find_handoff`), where the
  refusal ends the call, until the entry is removed or
  `HELION_FORCE_AUTOTUNE=1` is set. A cache's own `autotune()` reads no
  force setting: `skip_cache=True` skips its read and still replaces the
  entry (`HELION_SKIP_CACHE=1` skips the read and the write). Read in the
  code on `main` at ebd2f0080, not run on these paths. The same entry
  through `BoundKernel.autotune` was run there (the add example behind a
  one-entry cache, code generation refusing a block size of 8, CPU,
  Triton and CuTe: `BackendUnsupported` on each of three calls, no
  search); that path, `Kernel.autotune_multi(force=False)` and fusion
  autotuning tune the entry again since the commit that added this entry.
- Since: on `main` when the entry was added (#5608 made a miss of the
  entries that a backend's `refuses_cached_config` refuses, no more).
- Why deferred: the handoff's hit is a finalist of a session that an
  agent's source continues, so a refusal there has to restart the session,
  not one compile. One rule for every consumer of a hit, an application's
  own among them, belongs in the cache, which would have to compile its
  hit before it answers, the AOT modes among its consumers and inside the
  ephemeral compile cache: a redesign of what a cache hit is.
- Pinned by: none.

## reference-mode-tile-index-narrow-index-dtype

- Area: Reference mode (`HELION_INTERPRET=1`) `RefTile.index`, with
  `index_dtype` an integer dtype other than int32 or int64.
- What is wrong: Triton can narrow the result of arithmetic on a tile's
  index to the kernel's index dtype. Reference mode computes with int32
  whenever the coordinates fit int32. With
  `index_dtype=torch.int16` and int64 `x` of 64 elements,
  `out[tile] = x[tile] + tile.index * 256 * 256` returns `x` under
  Triton on a B200, and `x + 65536 * arange(64)` in reference mode.
  Measured also at int8, uint8 and uint32. Arithmetic inside the dtype,
  gathers and stores are right. CuTe's generated code uses Int32 at
  int16, int8, uint8 and uint16, but was not run on a device.
  Widening offsets at memory accesses keeps the ambiguity of a scalar
  beside adjacent vectors (`zero-dim-index-counts-among-index-tensors`).
- Since: on `main` when the entry was added.
- Why deferred: The coordinate itself can be wider than the result.
  In Triton's CPU interpreter, for an eight-element int16 input `x`
  filled with 31000, `tile.index * 100 * 100` at lane 7 with int16
  indices returns 4464, while `tile.index * x[tile]` returns 217000.
  The emitted int32 coordinate is narrowed after each scalar product
  but stays wide in the tensor product. With int8 indices that tensor
  product instead returns 20392, as the coordinate is first cast to
  int16. Matching needs operation-specific promotion and separate
  wide-coordinate coverage.
- Pinned by: `test_int16_tile_index_in_reference_mode` in
  `test/test_int64_indexing.py` covers arithmetic inside int16.
  `test_narrow_arange_index`, `test_narrow_integer_indices_are_offsets`
  and `test_narrow_scalar_index_and_mixed_dtypes` in
  `test/test_ref_eager.py` cover the corrected memory accesses.
  The same module covers masked scalar and vector pairs, Parameter
  indices and adjacent broadcast groups. Its
  `test_narrow_indices_broadcast_only_when_adjacent` checks the scalar
  beside two vectors and the product of two separated columns.

## tile-index-and-range-pair-by-block

- Area: Triton `SubscriptIndexing` for index tensors that broadcast
  together, where a tile's index tensor shares a dim with an
  `hl.arange` index.
- What is wrong: Beside a 0-d index tensor, the tile's index and the
  range share one dim, and their lanes pair only within a block. The
  elements reached depend on the block size.

  ```python
  for tile in hl.tile(r.size(0)):
      row = rows[0]
      a = hl.arange(r.size(0))
      c = r[tile]
      out[c, a, row] = (a * 100.0)[:]
  ```

  With `out` of 6 x 6 x 3, `rows = [1, 0]` and
  `r = [3, 0, 5, 1, 4, 2]`, one block of 8 stores PyTorch's six
  elements. `block_sizes=[1]` stores 36, and `[2]` or `[4]` is Triton's
  shape error. A range index of several dims pairs the same way without
  a 0-d index.

  ```python
  for tile in hl.tile(r.size(0)):
      a = hl.arange(out.size(1))
      columns = a[:, None] * 0 + a[None, :]
      out[r[tile], columns] = 1.0
  ```

  This stores PyTorch's six elements of a 6 x 6 tensor with one block of
  8, and all 36 in blocks of one. Measured in Triton's CPU interpreter.
- Since: on `main` when the entry was added.
- Why deferred: What such index tensors select is a language decision.
  A refusal or a pairing across blocks changes kernels that compile
  today.
- Pinned by: `test/test_padded_range_index_mask.py`. Its tests in blocks
  of one element hold that no lane leaves the tensor and leave open which
  elements are reached:
  `test_a_range_behind_a_tiles_index_tensor_keeps_its_mask`,
  `test_a_range_ahead_of_a_tiles_index_tensor_stays_masked`,
  `test_an_atomic_add_keeps_the_ranges_mask`,
  `test_a_load_keeps_the_ranges_mask` and
  `test_each_dim_of_an_index_tensor_keeps_its_own_mask`.
  `test_a_range_and_a_tiles_index_tensor_in_one_block_match_eager` holds
  PyTorch's result where one block holds the tile.

## index-tensor-of-several-dims-apart-from-another-index-tensor

- Area: Triton `SubscriptIndexing.compute_per_dim_indexing`, for an
  index tensor of two or more dims separated from another index tensor
  by a tile, slice or integer, in stores and atomics.
- What is wrong: each index tensor is laid out along ONE dim of the value
  (`tile_strategy.expand_str`). For an index tensor of two dims that puts
  its second dim on the value's last dim, where it meets the lanes of the
  other index tensor, and its first dim one place ahead of its own:

  ```python
  for tile in hl.tile(r.size(0)):
      a = hl.arange(6)
      b = hl.arange(4)
      x = b[:, None] * 0 + a[None, :]
      out[x, tile, r[tile]] = 1.0
  ```

  With `out` of 6 x 6 x 6 zeros and `r = [3, 0, 5, 1, 4, 2]`, PyTorch's
  `out[x, :, r] = 1.0` on whole tensors broadcasts `x` and `r` together and
  sets the 36 elements `out[j, t, r[j]]`. One block of 8, which holds the
  tile, sets those 36. With `block_sizes=[1]` the kernel sets the 36
  elements `out[j, t, r[t]]`, and with `block_sizes=[2]` Triton refuses the
  shapes ("Cannot make_shape_compatible: incompatible dimensions at index
  4: 8 and 2"). With the index tensor of two dims last (`out[r[tile], tile,
  x]`) a block of one element sets `out[r[t], t, j]`, and blocks of 2 and 8
  are Triton's shape error. With a range in the place of `r[tile]` (`a2 =
  hl.arange(6)`, `out[x, tile, a2]`) the kernel sets PyTorch's elements at
  every block size; with the range first (`out[a2, tile, x]`) a block of
  one element sets all 216 elements, and blocks of 2 and 8 are Triton's
  shape error. With a slice or an integer between, the layout is the same:
  `hl.atomic_add(out, [x3, slice(None), x3], 1.0)` with `x3` of 4 x 4 x 6
  built from ranges adds four times what PyTorch's indexing adds (2,304 for
  576 in a block of 8 that holds the tile's six elements), and
  `out[a2, 1, x3] = 1.0` sets 36 elements where PyTorch's indexing sets 6,
  at every block size. A 0-d index tensor is one of the index tensors that
  do not stand together, where an integer in its place is none: with
  `z = rows[0]`
  holding 1, `out[x, tile, z] = 1.0` has this layout (the statement's 36
  elements in blocks of one element, Triton's shape error in blocks of 2,
  6 elements in a block of 8), and `out[x, tile, 1] = 1.0` is the
  statement at each of those block sizes. Where the layout is PyTorch's,
  the subscript is right: `out[x, 1, a2, z] = 1.0` and the atomic add
  through it, the last dim of `x` on the range's, where PyTorch
  broadcasts the two.

  Measured in Triton's CPU interpreter on upstream main and here, under
  Triton 3.9, 3.8.0 and 3.7.1, at blocks of 1, 2 and 8 (the subscripts
  with a 0-d index tensor here only). Under 3.8.0 and 3.9 each of the
  others sets as many elements to the same sum on upstream main as here,
  and upstream main also changes memory outside the tensor: the stores
  through `r[tile]` and the one with the range first at a block of one
  element, the kernels through an index tensor of three dims at every
  block. Here every access stays inside the tensor. Under Triton 3.7.1
  upstream main's code of the atomic adds is Triton's error ("Cannot
  broadcast, rank mismatch"; through `[x3, slice(None), x3]` and
  `[a2, 1, x3]` at every block, through `[x3, tile, x3]` at a block of 8);
  here, with the padding lanes masked, Triton takes that code, and the adds
  have this layout. Of the kernels quoted here, these three atomic adds
  compile under Triton 3.7.1 only with the masks of the padding lanes,
  which upstream main does not have; so do other atomic adds of this
  layout, such as the one through `[x, tile, z]` in a block of 8.

  Reference mode follows the eager pairs for broadcast-compatible
  multi-axis indices under Triton. For example, with the 4 x 6 `x`
  above, `out[x, 1, x] = 1.0` sets six diagonal elements in Triton's
  CPU interpreter and in Triton reference mode. CuTe reference mode
  gives the indices independent axes and sets all 36 elements. A row
  or column with an inserted singleton axis still takes one independent
  axis on either backend. The reference layout does not reproduce the
  block-dependent behavior of Triton's generated code described above.
- Since: on `main` when the entry was added.
- Why deferred: Placing each dim needs the positions computed for
  broadcast index tensors, in typing and in code. It changes kernels
  that compile today, and some forms such as `out[x, tile, a2]` already
  match PyTorch at every block size.
- Pinned by: `test/test_index_tensor_broadcast.py::test_an_index_of_two_dims_apart_from_one_with_a_dim_compiles_as_it_did` holds PyTorch's result where one block holds the tile; what smaller blocks give is not held. `test/test_index_tensor_broadcast.py::test_an_index_of_two_dims_apart_from_a_zero_dim_index_renders` holds that the code of such a subscript with a 0-d index tensor renders, and `test/test_index_tensor_broadcast.py::test_an_index_of_two_dims_beside_a_range_and_a_zero_dim_index_matches_eager` the store and the atomic add through `[x, 1, a2, z]` to PyTorch's result.
  `test_separated_matrix_indices_follow_backend_layout` and
  `test_separated_matrix_indices_masked_access` in `test/test_ref_eager.py`
  cover the reference layouts.

## zero-dim-index-counts-among-index-tensors

- Area: Subscript type propagation (`_device_indexing_size`) on every
  backend, for a 0-d index tensor beside two or more 1-D index tensors.
  Also reference mode atomics and `hl.store`.
- What is wrong: Two 1-D index tensors beside an int index a dim each.

  ```python
  for tile_m, tile_n in hl.tile(out.shape):
      out[tile_m, tile_n] = x3[1, rows[tile_m], cols[tile_n]]
  ```

  This is the [m, n] block. With `row = idx[0]` for the int, the three
  broadcast to [m] and the store fails with `RankMismatch`. Where no
  shape is compared the pairing compiles, and on Triton the elements
  reached depend on block sizes.

  ```python
  for tile_r, tile_c in hl.tile([out.size(1), out.size(2)]):
      hl.atomic_add(out, [rows[0], tile_r.index, tile_c.index], 1)
  ```

  With `out` of 2 x 2 x 3 and `rows = [1, 0]`, Triton adds to three of
  six elements of `out[1]` at `block_sizes=[2, 2]`, and to all six at
  `[1, 2]` and `[1, 1]`. CuTe adds to all six at every block size.

  ```python
  for tile_r, tile_c in hl.tile([out.size(1), out.size(2)]):
      out[rows[0], r[tile_r], tile_c.index] = y[tile_r]
  ```

  This passes type propagation with one dim, but the tile-index rewrite
  would store to the two tiles' block. Triton's lowering refuses it with
  `BackendUnsupported`, and CuTe compiles it.

  ```python
  for tile in hl.tile(cols.size(0)):
      row = rows[tile.begin]
      c = cols[tile]
      hl.atomic_add(out, [row, c, c], 1.0)
  ```

  Compiled code adds to 4 paired elements for 4 columns on Triton and
  CuTe. `ref_mode=RefMode.EAGER` adds to all 16.
- Since: on `main` when this entry was added.
- Why deferred: Whether a 0-d index tensor acts as an integer or as a
  pairing index tensor is a language decision. Either reading changes
  kernels that compile today, such as `x3[row, c, c]`.
- Pinned by: `test/test_zero_dim_index_subscripts.py::test_a_zero_dim_index_counts_among_the_tile_index_tensors`,
  `test/test_zero_dim_index_subscripts.py::test_a_tensor_assigned_through_paired_tile_indexes_is_refused`,
  `test/test_index_tensor_tile_masks.py::test_index_tensors_of_two_tiles_beside_a_zero_dim_index_pair_by_block`
  (through the tiles' own indexes and through gathered ones: three of the
  six elements with blocks of 2 x 2, all six with 1 x 2 and 1 x 1, and no
  lane outside the tensor),
  `test/test_index_tensor_broadcast.py::test_a_zero_dim_index_among_tiles_beside_a_new_axis_is_refused_by_name`,
  `test/test_index_tensor_broadcast.py::test_a_zero_dim_index_among_tiles_with_its_first_tensor_twice_is_refused`
  (two tiles that one fixed block each holds, and in fixed blocks of two:
  `test/test_index_tensor_broadcast.py::test_two_tiles_that_one_block_each_holds_pair_as_on_whole_tensors`;
  a number through the tiles' own indexes:
  `test/test_index_tensor_broadcast.py::test_a_number_stored_through_two_tiles_own_indexes_keeps_binding`),
  for `hl.store`,
  `test/test_index_tensor_broadcast.py::test_hl_store_with_its_first_index_tensor_twice_is_refused_in_the_lowering`,
  for a tile's own index
  `test/test_index_tensor_broadcast.py::test_a_tensor_typed_for_a_paired_region_is_refused`
  (the copy that compiles:
  `test/test_index_tensor_broadcast.py::test_a_copy_through_a_tiles_own_index_is_the_copy_through_the_tile`),
  and for an operand of another lane source
  `test/test_index_tensor_broadcast.py::test_an_operand_of_another_lane_source_keeps_the_subscript_refused`
  (blocks of 4 over six elements; a block that holds them:
  `test/test_index_tensor_broadcast.py::test_a_tile_that_one_block_holds_is_no_lane_source_of_its_own`).

## atomic-number-operand-outside-the-targets-dtype

- Area: an atomic on an integer tensor whose operand is a Python number
  that the tensor's dtype does not hold, the plain store of such a
  number (`out[tile] = number`) and the fill of a tile with one
  (`hl.full`, `torch.full_like`, the number of a `torch.where`): an
  integer past the dtype's range
  (`65580` for an int16, `4294967340` for an int32, `300` for a uint8 or
  an int8) or a float past it (`1e10`). The number is a scalar argument
  of the kernel or is written in the kernel, as the operand of
  `hl.atomic_add`, `hl.atomic_max`, `hl.atomic_min`, `hl.atomic_and`,
  `hl.atomic_or`, `hl.atomic_xor` or `hl.atomic_xchg`, as the expected
  or the new value of `hl.atomic_cas`, or as the value of the store.
  Reference mode against compiled code on the Triton, the CuTe and the
  Pallas backends.
- What is wrong: such a number is converted without a check. An integer
  becomes the dtype's wrapped value, in compiled code and in reference
  mode (`_ref_operand` converts it through int64). A float past the range
  raises in reference mode (`RuntimeError: value cannot be converted to
  type int32 without overflow`) and is converted in compiled code. In
  `for tile in hl.tile(out.size(0)):`, with `out` an int32
  tensor of 44, 44, -56, 7 and `bound: int` an argument of 4294967340:

  ```python
  hl.atomic_add(out, [tile], 4294967340)     # 88, 88, -12, 51: adds 44
  hl.atomic_cas(out, [tile], 4294967340, 9)  # 9, 9, -56, 7: swaps the 44s
  hl.atomic_max(out, [tile], bound)          # 44, 44, 44, 44
  ```

  That is what eager's arithmetic does with such an integer
  (`x + 4294967340` adds 44 to an int32 `x`, `x == 65580` is true for an
  int16 44, and `&` wraps as well), and not what eager's store and clamp
  do (`x[0] = 4294967340` for the int32 and `torch.clamp_min(x, 65580)`
  for the int16 raise). A float past the range has no one value in
  compiled code: it depends on the backend, on whether the number is an
  argument or is written, and on Triton on the element.

  Measured on a B200 and under `pallas-interpret`, over the nine operand
  positions (the seven operands and the two values of the
  compare-and-swap; no float for the three bitwise atomics), with an
  argument and with a written number, for int16 (65580, 1e10), int32
  (4294967340, 1e10), uint8 (300) and int8 (300), 96 cells: reference
  mode has the wrapped value in the 72 of an integer and raises in the 24
  of the float.
  - Triton and CuTe compile 38 of them: the eight atomics on int32 and the
    compare-and-swap on int16. The integer is wrapped in all 22 cells. The
    float gives a value in all 16. An argument of 1e10 is the dtype's
    maximum on both (a sum wraps from there). Written, it is the dtype's
    minimum on CuTe (0 for the int16) and 16776640 on Triton for the
    int32, where `hl.atomic_cas(out, [tile], 1e10, 9)` swaps the two
    elements that hold 44, and `hl.atomic_cas(out, [tile], 44, 1e10)` on
    the int16 stores 0 in one of them and 1 in the other.
  - Pallas: the integer is wrapped on int16, uint8 and int8 (54 cells);
    4294967340 on int32 raises (18 cells: `OverflowError` for the written
    number, the `RuntimeError` above for the argument). The float is
    refused in 16 of its 24 cells, where it would be stored and where
    `main` raises for every float number: as the operand of the maximum,
    the minimum and the exchange and as the new value of a
    compare-and-swap. In the other 8 it gives a value: the
    expected value of a compare-and-swap swaps nothing, a written 1e10 is
    added in floats and the sum converted (32767 in every element of the
    int16), and an argument of 1e10 is converted first, to the dtype's
    maximum, and then added.

  `-2` for a uint8 is 254 wherever it runs, in reference mode too (18
  more cells: `torch.as_tensor` takes it).

  The plain store does the same. `out[tile] = number` in the same loop,
  on a B200, with an argument and with a written number (54 cells: int16,
  int32, uint8 and int8; numbers that the dtype holds, floats with a
  fraction among them, and the numbers above with `300.5` for the 8-bit
  dtypes and `-1.5` for the uint8): reference mode raises in 18. Triton
  and CuTe compile all 54 and raise in none. The 36 numbers that the
  dtype holds are stored as reference mode stores them, a float
  truncated. In the 18:
  - an integer past the range is stored wrapped on both (44 for 65580,
    for 4294967340 and for 300);
  - a float argument is the dtype's maximum on both for 1e10, 44 for
    300.5 and 0 for -1.5 in the uint8;
  - a written float is the backend's: 1e10 is -896 in the int16 and
    16776320 in the int32 on Triton, 0 and the minimum on CuTe; 300.5 is
    128 in the uint8 and -128 in the int8 on Triton, 44 on CuTe; -1.5 in
    the uint8 is 128 on Triton and 255 on CuTe;
  - Pallas stores the integer wrapped (6 cells; 4294967340 on int32
    raises) and refuses the float (10 cells).

  So does a fill with a written integer past the range, on the Triton
  backend. On a B200, with `x` a uint8 tensor of three elements in a
  block of four, `hl.full([tile], 300, dtype=x.dtype)`,
  `torch.full_like(x[tile], 300)` and
  `torch.where(flags[tile], x[tile], 300)` hold 44 in every element,
  where eager's `torch.full`, `torch.full_like` and `torch.where` raise
  (`value cannot be converted to type uint8_t without overflow`). A
  reduction over the fill reduces the three 44s:
  `(fill.float() - 300).sum(0)` is -768.0, and `(fill.float() /
  300).prod(0)` the product of three quotients of 44 by 300. (18
  kernels: the three forms stored, summed in the tile and in a dim of
  three, as float32 and as float64, and multiplied in the tile.) The
  other integer dtypes, a float past the range, a scalar argument and
  the other backends were not measured for the fill.

  An arithmetic operand of such a number was not measured.
- Since: on `main` when this entry was added, for reference mode and for
  the Triton and the CuTe backends: reference mode's 96 cells are the same
  there (the float's 24 raise), and the 38 that compile give the same
  elements, one by one; the store's 54 cells
  are the same there on both, cell for cell, and Pallas's store raises
  for every float there and wraps the same integers. The fill's 18
  kernels hold a value at `9f249f95a` as well: 44 in the three that
  store it, and the same sums and product over the `torch.where`. Over
  `hl.full` and `torch.full_like` the sum is -1024.0 there and the
  product that of four quotients (10 kernels): the lane past the three
  elements is reduced as well, until "[triton] Fill an fp8 tile with
  the value that eager converts the number to", which keeps the mask
  of a reduction over a fill whose dtype does not hold its number. On
  Pallas the same
  cells raise on `main` and the same give a value; seven of the values
  are others there, where `main` combines or compares a scalar argument
  with the elements before the conversion and the argument is now
  converted first, as every scalar operand of an atomic is: an integer
  argument in the maximum and the minimum of the uint8 and as the
  expected value on int16, uint8 and int8 (5 cells: no swap for 65580 on
  the int16 on `main`), and the float argument of a sum on int16 and
  int32 (32767 in every element of the int16 on `main`, as for the
  written number).
- Why deferred: what such a number means is a language decision, since
  eager has two answers. Raising needs a guard in every atomic and store
  with a scalar argument, and refusing written numbers rejects kernels
  that compile today.
- Pinned by: none.

## container-changed-in-place

- Area: list and dict types in type propagation
  (`CollectionType.propagate_setitem`, `CallableType.propagate_call`,
  `visit_AugAssign`) and device lowering, every backend.
- What is wrong: the type of a list or a dict is one object for every
  statement that names the container, and it has no order of changes. A
  change in place either changes the type for the statements before it as
  well, or does not reach the type, and the statements after it are
  compiled with the old contents. A change in a branch counts as made
  whether or not the branch runs.

  A change that reaches the statements before it: an assignment to an
  element changes the type object in place.

  ```python
  items = [1]
  for tile in hl.tile(x.size(0)):
      out[tile] = x[tile] + items[0]
  items[0] = 5
  ```

  computes `x + 5` for `x + 1`, and so does `more = items; more[0] = 5`
  after the loop. With `d = {}` and a loop that reads `len(d)`, `d["a"] = 5`
  after the loop compiles the loop with 1; so does the assignment under a
  second name, through a list that holds the dict, or in a function of the
  kernel.

  A change in a branch that does not run: the branch changes the one type
  object, and the merge after the `if` joins the object with itself. After
  `items = [1]`, the statement `if x.sum() > 1000000: items[0] = 5` (not
  taken when the kernel runs) and a loop that reads `items[0]` compute
  `x + 5` for `x + 1`, and a key that such a branch adds to a dict counts
  in `len(d)`. A key that the dict already holds is merged with its old
  value and is right; an element of a list never is:
  `CollectionType.propagate_setitem` looks the index up among the list's
  element types, where it is not.

  Changes that do not reach the type: a call that changes a container it is
  handed (it runs on proxies of its arguments while the kernel is typed), and
  an augmented assignment (`+=`, `*=`, `|=`), which gives its target the
  type of the result and leaves the other names of the object theirs. With
  `def fill(items): items.append(5)` in the kernel's module,

  ```python
  items = [1]
  fill(items)
  n = len(items)
  for tile in hl.tile(x.size(0)):
      out[tile] = x[tile] + n
  ```

  computes `x + 1` for `x + 2`. So do `list.append(items, 5)` and
  `operator.iadd(items, [5])` in place of the call, a function that kept
  the list (`functools.partial(fill, items)`), `more = items; more += [5]`,
  `holder = [items]; holder[0] += [5]`, and a function of the kernel with
  `lst += [5]` on its parameter; a dict in the same ways (`d |= {"b": 5}`
  under a second name, a call that sets a key). A comprehension over the
  container and a device loop over a list of tensors read the old contents
  as `len` does. A loop, a list comprehension or a generator expression
  over a list or a dict that the compiler holds empty is refused
  (`Iteration over SequenceType([]) is not supported: it has no elements,
  but a call may add some in place, ...`); a dict comprehension over one
  is an empty dict, so `len({0: item for item in items})` after
  `add(items, y)` (below) is 0 where Python has 1. A tuple or a range made
  from the container after any of the changes above that do not reach
  its type, or a tuple read out of it, holds the old contents as well, and
  a loop over one that holds none takes no step. With
  `def add(items, value): items.append(value)` and
  `def put(items, value): items[0] = value` in the kernel's module, after
  `items = []` and `add(items, y)`, the loops `for item in tuple(items):`
  and `for _ in hl.static_range(len(items)):` in the device loop, and
  `for _ in range(len(items)):` in host code, take no step where Python
  takes one; so does `for item in holder[0]:`
  after `holder = [()]` and `put(holder, (y,))`, a loop over an item of a
  dict that a call sets the same way, and, in host code, `for _ in t:` in
  `for t in holder:`. Without a function of the module, the device loop
  over `tuple(items)` takes no step after `items = []` and
  `list.append(items, y)`, or `more = items` and `more += [y]`, in host
  code; so does `for _ in hl.static_range(len(parts)):` after
  `parts = []`, `other = parts` and `other += [x[tile, 0]]` in the device
  loop. Each of these nine forms differs from eager in 8 of 8 elements in
  Triton's CPU interpreter; they were refused before a loop over no
  element compiled, and the forms of this paragraph are examples, not a
  complete list. In device code,

  ```python
  for tile in hl.tile(x.size(0)):
      vals = [x[tile]]
      other = vals
      other += [x[tile] * 2]
      acc = x[tile] * 0
      for v in vals:
          acc = acc + v
      out[tile] = acc
  ```

  computes `x` for `x * 3`.

  A subscript of an item that the container holds only after such a change
  does not compile: the index is evaluated on the container as the compiler
  holds it. After `items = [1, 2]` and `fill(items)`, a read of `items[2]`,
  by a literal index or by the index of an `hl.static_range` loop, ends in
  `TypeInferenceError: IndexError: list index out of range`, and the
  assignment `items[2] = 7` in `... list assignment index out of range`,
  although Python has the item; a key that a call added to a dict ends in
  `TypeInferenceError: KeyError`.

  A tensor of the host that device code reads out of a list is the item
  that the compiler holds in the same way. With `cached = [x]` above the
  loop and `def _swap(items, tensor): items[0] = tensor` in the kernel's
  module, `_swap(cached, y)` followed by `out[tile] = cached[0][tile]`,
  or by `v = cached[0]` and `out[tile] = v[tile]`, stores `x` where eager
  stores `y`; and `if x[0] > 100: cached[0] = y` (not taken) followed by
  the same reads stores `y` where eager stores `x`: 8 of 8 elements in
  each, in Triton's CPU interpreter and on CuTe's thread simulator.

  Measured against Python, with the kernel bound on the CPU and its Triton
  code run through Triton's CPU interpreter: of 3788 kernels that cross 66
  ways of changing a list or a dict (and no change) with the reads after
  it, in host code, in the device loop and in a branch, 224 compute another
  value.
- Since: on `main` when this entry was added.
- Why deferred: the fix gives container types an order of changes under
  every name, in type propagation and device lowering. A tried marking
  of changed lists refused kernels that are right, and aliasing under
  `+=` is a language decision.
- Pinned by: `test/test_generate_ast.py::
  TestItemThatAContainerOfDeviceCodeDoesNotHave::
  test_item_that_a_host_call_added_gets_the_error_of_a_literal_index` (the
  subscript of an item that a call added) and `TestLoopsOverNothing::
  test_loop_over_an_empty_list_or_dict_is_refused` (the refusal of a loop
  over the empty container); the other forms: none.

## host-control-flow-binds-as-if-it-ran

- Area: host scopes of loops and branches in type propagation
  (`visit_For`, `visit_While`, `visit_If`, `LocalScope.merge_if_else`,
  `_call_nested_function`), every backend.
- What is wrong: `visit_For` returns with the loop's scope still open,
  so nested host loops and branches bind a name otherwise than Python,
  with no error. A branch holding a host loop keeps its earlier bindings
  as if it ran.

  ```python
  factor = 2
  if x.sum() > 1000000:  # not taken when the kernel runs
      factor = 3
      for _ in range(2):
          pass
  for tile in hl.tile(x.size(0)):
      out[tile] = x[tile] * factor
  ```

  computes `x * 3` for `x * 2`. A host loop in a host loop's body loses
  what the outer body binds after it.

  ```python
  factor = 0
  for _ in range(1):
      for _ in range(1):
          pass
      factor = 2
  ```

  leaves 0. A nested function with a host loop leaves its own scope open
  as well: after `count = 2` and a host call `describe(5)` of such a
  `def describe(count)`, the kernel reads 5 for its own `count`, and after
  `scale = 2` and `assert n > 0, (describe(5), (scale := 3))` it reads 3 for
  `scale` although the assertion holds (both bound on the CPU, CuTe and
  Triton). A loop that may run no iteration binds as if it ran, and a loop's
  `else` block is typed with the names from ahead of the loop.
  Measured in Triton's CPU interpreter, 42 of 454 nested kernels and 126
  of 384 kernels with maybe-empty loops or `else` blocks compute another
  value than Python.

  A conditional assignment can also leave a name unbound. With
  `x = torch.tensor([1.] * 4 + [-2.] * 4)`, the first tile below returns
  four 3s where Python raises `UnboundLocalError` (Triton interpreter,
  `161507efc`).

  ```python
  if x.sum() > 0:
      scale = 3
  out = torch.empty_like(x)
  for t in hl.tile(x.size(0), block_size=4):
      a = x[t]
      if a.sum() > 0:
          a = a * scale
      out[t] = a
  ```

- Since: on `main` when this entry was added.
- Why deferred: closing the scope alone was measured to break 18 of the
  384 kernels that are right today. The fix also needs a join with the
  earlier bindings, which changes what kernels with nested host control
  flow compile to. The host cannot tell which tiles will use an
  unbound name. Checking unconditionally rejects skipped branches,
  while reporting only executed reads needs a device error signal
  and a way to observe it across asynchronous backends.
- Pinned by: none.

## host-assignment-that-python-skips-keeps-one-value

- Area: type propagation of the wrapper (`visit_Compare`, `visit_Try`,
  `visit_Assert`), every backend.
- What is wrong: the trace gives a name one value where Python may have
  skipped the assignment. Each form stands ahead of a loop with
  `out[i] = scale * x[i]`, which has the wrong literal in the generated code
  (bound on the CPU, CuTe and Triton):

  ```python
  scale = 2
  ignored = n < 2 < (scale := 3)  # n = 5: Python stops, and scale is 2
  ```

  multiplies by 3, also with `2 < 1` in the place of `n < 2`, and so does

  ```python
  try:
      scale = 2
      assert n > 0, (scale := 3)  # n = 5: scale is 2
  except AssertionError:
      pass
  ```

  With `scale = 3`, `assert n > 0` and `scale = 2` in the `try`, a call with
  `n = 0` multiplies by 2, where Python has 3. Without a value before it, the
  kernel multiplies by 3 after `2 < 1 < (scale := 3)` and after
  `assert n > 0, (scale := 3)`, and Python raises an UnboundLocalError.
- Since: on `main` when the entry was added.
- Why deferred: a name that may have either value has to merge its types.
  Kernels that compile today have types that do not merge, such as
  `limit = None` ahead of `0 < n <= (limit := x.size(0))`, or need the literal,
  such as `"ab"[index]`. An operand behind a comparison that the trace finds
  false cannot just be dropped: a later call can find `limits.which < 1` true
  if the program sets that attribute of a module between the calls, and so can
  a later step of a host loop, whose body is typed twice. A special case for two
  constants, as in `2 < 1`, would leave the rest. A `try` needs the bindings
  from each point where it can fail. A name that only a message assigns stays
  known for the messages behind it, as in `assert n > 2, (why := "small")` ahead
  of `assert n < 9, why`.
- Pinned by: none.

## mutable-global-predicate-keeps-the-binding-call-value

- Area: host expressions used in launch bounds and device constants,
  shared type propagation and binding cache.
- What is wrong: bind with module global `host_mode = "scale"`, set it
  to `"copy"`, then call the same binding on eight ones. With
  `static_shapes=True`, `hl.tile(8 if host_mode == "copy" else 4,
  block_size=4)` still launches one program, leaving the last four
  outputs of a copy untouched. In a full eight-element loop,
  `x[t] + pair[0]` with `pair = (4.0 if host_mode == "copy" else 2.0,)`
  returns 3 instead of 5. Both reproduced in the Triton CPU interpreter.
- Since: reproduced on `main` at `161507efc`.
- Why deferred: the binding key does not guard module globals.
  Making dependent scalars runtime arguments broke compile-time uses
  and paged attention. A fix needs consistent specialization of host
  expressions, grid bounds and device values across cached calls.
- Pinned by: none.

## in-place-update-of-a-tensor-with-two-names

- Area: device tracing (`WalkDeviceAST`), every backend, every config.
- What is wrong: an in-place update of a device tensor does not always reach
  a second name of the tensor; in eager mode both names are one tensor.
  Inside `for tile_m in hl.tile(m):`, with `x` fp32 of m x n and
  `e = x[tile_m, 0] + 0.0`:

  ```python
  c = e  # copies the value: two values from here on
  e.add_(x[tile_m, 1])  # c keeps the old value
  ```

  ```python
  (c,) = (e,)  # a tuple target hands the tensor on: c follows e.add_(y)
  e += x[tile_m, 1]  # c keeps the old value: `+=` is lowered as `e = e + y`
  ```

  A `for` loop over a tuple or list display binds its target by an
  assignment of the first kind where the element is a name, so an update
  through the target does not reach the element:

  ```python
  f = x[tile_m, 1] + 0.0
  for v in (e, f):
      v.add_(1.0)  # e and f keep their values
  ```

  Measured on the generated code at the default config, executed on the CPU
  (Triton in its interpreter, CuTe through the scalar stand-ins of
  `helion/_testing/cute_scalar_threads.py`) on an 8 x 5 input, whose odd
  row stride keeps CuTe from loading two columns as one vector, which the
  stand-ins do not run: `c` in the first two forms, `e` and `f` in the
  third, differ in 8 of 8 rows on both backends from reference mode, which
  runs the kernel's Python and gives eager's values.

  An in-place method that compiles is lowered as its functional form, by
  a twin's lowering or by a decomposition, which rebinds the one name the
  method is called on, so the first form holds for every such method. The
  methods of the unary and the pointwise ops, the clamps by a bound, the
  powers and the interpolation (`abs_`, `neg_`, `exp_`, `floor_`, `fmod_`,
  `eq_`, `clamp_`, `pow_`, `lerp_`, ...; 67 on Triton, 63 on CuTe) failed
  to compile until they were lowered so, and reach this defect since: on a
  B200, with `b = a` ahead of `a.neg_()`, `out[tile] = b` stores the old
  values, for each of them on both backends, where eager stores the new
  ones. A view of the tensor is a second name in this sense: with
  `w = a.view(-1)`, an update of `a` does not reach `w` nor one of `w`
  reach `a`. On `origin/main`, on a B200, `a.mul_(2.0)` and `a.sin_()`
  store the old values through the other of the two, on both backends,
  where reference mode stores the new ones; `a.neg_()` and
  `a.clamp_max_(0.0)` do since they compile.
- Since: on `main` when this entry was added.
- Why deferred: a kernel means what eager mode does, where an update in
  place reaches every name and view of the tensor. The
  tracer has no notion of two names of one tensor: a second name sees an
  update only where both names share a traced value. Eager's meaning needs
  alias sets that follow copies, loop and branch inputs and merges, in the
  tracer and in every pass that reads its values, and an in-place lowering
  of `+=`: a redesign of how values are kept. For a view of the tensor
  the same lowering of `+=` is
  `augmented-assignment-does-not-reach-a-views-aliases`.
- Pinned by: `update_through_the_target_mirrored_by_an_assignment` of
  `test/test_static_loop_elements.py`, a loop that is right because its
  target is a copy.

## static-loop-elements-evaluated-per-iteration

- Area: static loop unrolling (`StaticLoopUnroller._unroll_loop`), host and
  device code, every backend and config.
- What is wrong: `for v in (a, b): <body>` over a tuple or list display is
  unrolled into `v = a; <body>; v = b; <body>`, so an element is evaluated
  where its iteration starts, behind the earlier bodies. Python evaluates
  every element ahead of the first body. A body that changes what a later
  element reads changes that element. Inside `for tile_m in hl.tile(m):`,
  with `x` fp32 of m x n, `e = x[tile_m, 0] + 0.0`, `f = x[tile_m, 1] + 0.0`
  and `acc = hl.zeros([tile_m], dtype=torch.float32)`:

  ```python
  for v in (e, f):
      f = f * 2.0
      acc = acc + v  # the second v is the doubled f
  ```

  ```python
  for v in (x[tile_m, 1], e * 2.0, x[tile_m, 2] + e):
      e = e + 1.0  # the second and the third v are computed from this e
      acc = acc + v
  ```

  ```python
  for v in (e, f * 2.0):
      acc = acc + v
      f.add_(1.0)  # or f += 1.0: the second v is (f + 1) * 2
  ```

  ```python
  for v in (x[tile_m, 1], out[tile_m, 0]):
      out[tile_m, 0] = v + 1.0  # the second v is loaded behind the store
  ```

  The same in host code, with `step = 3`:

  ```python
  for k in (1, step, step + 1):  # Python: 1, 3, 4
      step = step * 2  # compiled: 1, 6, 13; with `step += 1`: 1, 4, 6
  ```

  And an assignment expression in the iterable is evaluated where its
  element is: in `for k in (1, (step := step + 1)):` a first body that reads
  `step` has the old one.

  Measured on the generated code at the default config, executed on the CPU
  (Triton in its interpreter, CuTe through the scalar stand-ins of
  `helion/_testing/cute_scalar_threads.py`) against reference mode on an
  8 x 5 input, whose odd row stride keeps CuTe from loading two columns as
  one vector, which the stand-ins do not run: what the kernel computes from
  the elements differs in 8 of 8 rows on both backends in each form (the
  third with `add_` and with `+=`, the host loop with `=` and with `+=`),
  but for the load behind a store, which differs in 8 of 8 rows on Triton
  (the stand-ins do not run its CuTe code).

  The late evaluation is right where Python's element follows the body: an
  element that is a tensor the body updates in place, or a view of it
  (`for v in (e, f):` or `for v in (e, f.view(-1)):` with `f += 1.0` or
  `f.add_(1.0)` in the body).
- Since: on `main` when this entry was added.
- Why deferred: The unroller runs ahead of type propagation and knows
  neither types nor aliases. Both local fixes were built and measured, and
  each breaks loops that are right today, such as an element that must
  follow an in-place update. A fix needs unrolling during or after type
  propagation.
- Pinned by: none. `test/test_static_loop_elements.py` holds the loops
  named here that are right today, which a fix has to keep right.

## generator-expression-evaluated-where-it-is-written

- Area: generator expressions in device code, every backend
  (`WalkDeviceAST._handle_comprehension_unrolling`).
- What is wrong: Python computes a generator's elements once, when
  something iterates it. Device code computes them where the expression
  stands and keeps them as a tuple. Inside
  `for tile in hl.tile(x.size(0))`

  ```python
  groups = ((1,), (0,))  # ahead of the tile loop
  acc = x[tile]
  for i in hl.static_range(2):
      if (1 // v for v in groups[i]):  # never iterated
          acc = acc + 1
  ```

  This ends in an `InternalError` (`ZeroDivisionError`) where Python
  computes `x + 2`. With `g = (x[tile] for _ in hl.static_range(2))`,
  `sum(g) + sum(g)` gives `x * 4` for Python's `x * 2`, and `len(g)` and
  `g[0]` compute where Python raises `TypeError`. Measured with the kernel
  bound on the CPU and its Triton code run in Triton's CPU interpreter.
- Since: on `main` when this entry was added.
- Why deferred: A fix holds the generator as a lazy iterator that is used
  up. Every consumer in the device walk and its type in type propagation
  must then take elements one at a time, which is a redesign.
- Pinned by: none.

## comprehension-value-held-as-a-tuple

- Area: list comprehension and generator expression values in device code,
  every backend (`TypePropagation._compare`,
  `WalkDeviceAST._handle_comprehension_unrolling`).
- What is wrong: Type propagation types the value as a list of its
  elements and folds `==` by elements, while device code holds a tuple.
  In Python a list never equals a tuple and a generator equals only
  itself. Inside a tile loop, `if [1 for _ in (1,)] == (1,)` around
  `acc = acc + 1` adds 1 where Python adds nothing, and `== [1]` adds
  nothing where Python adds 1. `(None for _ in (1,)) == (None,)` is true.
  `values[0] = 2` on a comprehension value is refused where Python
  assigns. Measured with Triton code in Triton's CPU interpreter.
- Since: on `main` when this entry was added.
- Why deferred: Sequence types need the kind and the generator identity of
  their value, kept wherever a type is rebuilt. Three partial fixes were
  built and measured, and each made the fold and the device code disagree
  on kernels that compile and are right today.
- Pinned by: `test/test_generate_ast.py::TestItemThatAStaticIndexSelects::
  test_item_assignment_to_a_comprehension_value_is_refused` (the refusal
  of the item assignment); none for the comparisons.

## tensor-storage-property-taken-at-trace-time

- Area: Host tracing of `x.storage_offset()`, `x.data_ptr()` and
  `x.is_contiguous()` on all backends.
- What is wrong: The read is evaluated on the trace tensor and held as a
  constant.

  ```python
  @helion.kernel(static_shapes=True)
  def add_offset(x, y):
      out = torch.zeros_like(y)
      offset = x.storage_offset()
      for tile in hl.tile(y.size(0)):
          out[tile] = y[tile] + offset
      return out

  x = torch.arange(160.0)[2:18].reshape(4, 4)  # at storage offset 2
  add_offset(x, y)  # y + 0, where Python adds 2
  ```

  The result is `y + 0` where Python adds 2. On the CPU (Triton
  interpreter, CuTe thread by thread) the 9 of 12 calls per backend with a
  view not at offset 0 compute with 0, and `x.data_ptr() % 1024` adds 0.

  CuTe now checks both possible owners for a store through
  `picked = a if x.storage_offset() else b` beside a load of `a`.
  See `test_lane_chosen_store_beside_a_host_selection_is_refused`.

  With dynamic shapes, direct input reads now use the current symbolic
  offset before the loop, in its header and in its body, including for
  rank-zero views. Reading a derived view in a device helper can still
  raise `InductorLoweringError` (a helper returning
  `x[1].storage_offset()` in a grid store, Triton CPU render on
  `origin/main` 5dee2072f and here, lowering `aten.select.int`).
  On `c79d6ed4f` with PyTorch
  `2.17.0.dev20261212+cu132` on GB300, tracing at zero also folded a
  later offset of 2 to zero before the loop. This predates `4a2ded57a`.
  `test_dynamic_shapes_compute_with_the_calls_storage_offset` now expects
  `y + 2` for the dynamic second call.

  With `static_shapes=False` on Triton, `x.is_contiguous()` kept the
  first call's bool across 16 layout changes. With `torch.compile` and
  `dynamic=True` after an eager bind on a strided matrix, switching to
  dense caused `InductorError` in two of six call orders on B200.
  See `test_a_dynamic_capture_refuses_a_dense_matrixs_contiguity`.

  In the historical descriptor probe, only the backing alignment of
  the offset-supplying argument changed. The second binding was
  inspected without launching it.

  | Alignment check | First binding | Second binding |
  | --- | --- | --- |
  | Direct tensor arguments meet descriptor alignment | Yes | Yes |
  | Derived view meets descriptor alignment | Yes | No |
  | Descriptors in selected program | 4 | 4 |

  The current `test_tensor_descriptor_on_view_of_shared_storage_keys_storage_bases`
  expects three descriptors for the misaligned call.
- Since: on `main` when this entry was added.
- Why deferred: With static shapes `CompileEnvironment._to_fake_tensor`
  builds the trace tensor from sizes and strides, and the kernel key holds
  no offset. Keying on it rebinds per view. Contiguity needs changes in
  kernel keys, AOT export and the `torch.compile` fusion path.
- Pinned by: the offset read ahead of the loop with static shapes, by
  `test/test_tensor_storage_properties.py::test_static_shapes_compute_with_a_storage_offset_of_zero`,
  and the refusal of a dense matrix's contiguity under a dynamic capture,
  by `test_a_dynamic_capture_refuses_a_dense_matrixs_contiguity` of that
  module; none for the data pointer and for the 16 second calls.

## python-number-taken-at-a-hint

- Area: scalar tracing, every backend. `int()`, `float()` and `min()` of a
  symbolic block size, and an integer kernel argument as an `F.hardtanh`
  limit.
- What is wrong: in forms 1 to 5 the conversion runs on the hint of the
  block size, and the kernel computes with that number under every config.
  Each form is measured with Triton's code in Triton's CPU interpreter
  at origin/main 9f249f95a, with dynamic shapes: `x` sits at storage
  offset 2 and has `x.size(0) == 2`, `y` has 16 elements, and the loop's
  statement is `out[tile] = y[tile] + z[...]`. The hint is 16 for a block
  size registered for `y.size(0)` (forms 2 and 5) and 64 for a tile's
  own default block size (forms 1, 3 and 4), which the subscript's
  `% 16` makes the element that a block size of 16 reads. Each form is
  right at a block size of 16 and has every element wrong at 2 and at 8.

  1. The tile's default block size. In `for tile in hl.tile(y.size(0)):`
     the subscript `z[int(tile.block_size + x.storage_offset()) % 16]`
     reads `z[2]` where a block size of 2 reads `z[4]` and one of 8
     `z[10]`.
  2. A registered block size that the loop is given
     (`bs = hl.register_block_size(y.size(0))`, then
     `hl.tile(y.size(0), block_size=bs)`), with the same subscript: the
     same on Triton. On CuTe a root tile of one dim is a flattened tile.
     Its element loop refuses this form with `BackendUnsupported` (the
     block size stands for an expression of the storage offset's symbol,
     which nothing in the kernel names). Its lane loop, which a config
     with fewer threads than the block has elements takes, renders the
     form: at a block size of 8 with `num_threads=[2]` the code reads
     `z[2]` for eager's `z[10]` (rendered on the CPU, not run). Metal,
     whose tile codegen drops the loop's block-size argument, renders the
     form at every block size: at 8 its code loads `z + 2 * z_stride_0`
     for eager's `z[10]` (rendered on the CPU, not run).
  3. A size in the offset's place:
     `z[int(tile.block_size + x.size(0)) % 16]`, as form 1.
  4. The loop inside a root loop: `for i in hl.grid(x.size(0)):` around
     form 1's loop, storing `out[i, tile]`. 32 of 32 elements are wrong.
  5. The block size alone, through `int()` or through `float()`. With
     form 2's registered block size the statement
     `out[tile] = y[tile] + float(tile.block_size / 2)` adds 8.0 in every
     tile, where a block size of 2 adds 1.0 and one of 8 adds 4.0: the
     hint's number as a float. `z[int(tile.block_size) % 16]` reads `z[0]`
     where a block size of 2 reads `z[2]` and one of 8 `z[8]`.

  In forms 6 to 8 the call runs on the symbol's hint, and the kernel
  computes with the resulting number in every tile, under every config
  and at every launch. Each is measured with Triton's code in Triton's
  CPU interpreter at origin/main 9f249f95a, with kernels of its own.

  6. `min()` of a block size in a host statement. With `x` of 32 elements
     and `block_size = hl.register_block_size(x.size(0))` the hint of the
     block size is 32, the size it is registered for. With a block size
     of 4 in the config and `low = min(block_size - 3, 3)` before the
     loop, `out[tile] = x[tile] + low` adds 3 where Python adds 1.
  7. `int()` of a float expression of a block size in a device loop. With
     the same `x` and block size,
     `out[tile] = x[tile] + int(block_size * 1.5)` adds 48 where Python
     adds 6.
  8. A limit of `F.hardtanh` that is an integer argument of the kernel.
     `out[tile] = F.hardtanh(x[tile], low, 100)` with `low: int`, traced
     with -5 and launched with 3, clamps at -5: 131 wrong elements of the
     256 int16 values from -128.

  Such a number can stand where a clamp takes its bound. The CuTe code of
  a clamp of uint8 elements by the bound
  `high = min(block_size - 3, 3) * 128 - 128` at a block size of 4,
  rendered at origin/main 9f249f95a and at the commit that added forms 6
  to 8, holds the hint's number as a constant (256, which is
  `cutlass.Uint8(0)`). On a B200 the kernel returns
  eager's result only because the number is 0 in eight bits, which is the
  bound the kernel has there.
  It reaches the clamp through a call or a name, never as an integer
  that the clamp call writes, so it keeps the lowering that a clamp by
  a number had, on every backend (`clamp-bound-not-a-python-integer`).
- Since: on `main` when this entry was added.
- Why deferred: The number is made in the trace, before any backend. A
  refusal like `CompileEnvironment.check_config_values_unspecialized`
  changes which kernels compile and needs a census first. The `hardtanh`
  form needs symbolic scalar typing, a separate change.
- Pinned by: `test/test_cute_block_size_sources.py` holds form 2 on CuTe,
  the element loop's refusal and the lane loop's render, and
  `test/test_metal_block_size_sources.py` its render on Metal; none for
  the numbers. That a clamp by such a number (forms 6 and 8) keeps
  its lowering is held, in the trace of every backend, by
  `test/test_clamp_bounds.py::test_a_number_that_tracing_took_at_a_hint_keeps_its_lowering`,
  and that a uint8 clamp by the integer of form 6 keeps its constant on
  CuTe by
  `test/test_cute_integer_extrema.py::test_a_uint8_clamp_by_an_integer_taken_at_a_hint_keeps_its_constant`.

## size-hint-of-a-computed-constant-is-8192

- Area: every backend: an expression of a constant of the module, such as
  `TWO - 1`, or of an integer argument `k`, such as `k // 2` or
  `hl.specialize(k // 2)`, as a bound of `hl.register_block_size` or as the
  length of a loop.
- What is wrong: the size hint of the expression is 8,192 whatever its value.

  ```python
  TWO = 2

  @helion.kernel(static_shapes=True)
  def one_row(x, out):  # [256, 64] and [256]
      n = TWO - 1
      for tile in hl.tile(x.size(0), block_size=hl.register_block_size(n, n)):
          row = tile.begin
          out[row] = x[row, :].sum()
  ```

  The block is registered as (8192, 8192) in place of (1, 1). Untuned on
  Triton the kernel stores 1 of 256 rows, without an error (run on a B200 at
  `main` b3660b91a). CuTe refuses it with "no thread budget left" (bound on a
  CPU). `hl.specialize(k) // 2` and `int(TWO) - 1` have their own value. With
  `n = k // 2`, `block = hl.register_block_size(n)` in a device loop and
  `hl.specialize(k)` below it, both backends refuse the kernel with "bounds
  changed during static unrolling" (bound on a CPU), as the trace knows the
  value by then. In a sum over a loop of `TWELVE + 4` columns, with
  `TWELVE = 12`, inside a loop over rows, the column block of the untuned
  config is 8,192 on Triton (bound on a CPU for a B200).
- Since: on `main` when this entry was added.
- Why deferred: `CompileEnvironment.size_hint` could evaluate the expression
  at the hints of its symbols. On a copy of `main` that does so, the kernel
  above registers (1, 1), the refused one is accepted with the bounds (1, 8)
  for `k = 17`, and the column block is 16 (bound on a CPU). But it changes
  the default config and the search space of every loop over such an
  expression, on every backend, and takes lanes and times of its own.
- Pinned by: none.

## block-registered-again-after-its-loop-is-refused

- Area: every backend: `hl.register_block_size` with a block as a bound.
- What is wrong: the bound is the size hint of the block's symbol, and not a
  size of the block. The hint is 64. The first loop over the block replaces it
  with the size hint of its own length, which is 8,192 for a loop over an outer
  tile. An empty loop, or one whose bounds are tensors, leaves it at 64.

  ```python
  @helion.kernel(static_shapes=True)
  def two_loops(x, y):  # [96] and [96]
      block = hl.register_block_size(16, 16)
      for tile in hl.tile(x.size(0), block_size=block):
          x[tile] += 1
      for tile in hl.tile(
          y.size(0), block_size=hl.register_block_size(block, block)
      ):
          y[tile] += 1
  ```

  This is refused with "Expected integer power of two, got 96". With loops
  over 128 elements the block gets the bounds (128, 128) in place of (16, 16)
  (bound on a CPU at `main` e073a804c, Triton and CuTe).
- Since: on `main` when this entry was added.
- Why deferred: the bounds that the block is registered with, in place of the
  hint, were tried for calls that name one block twice. They break kernels
  that are right today. A block registered as `(n, n)` with `n = BASE - 1` and
  `BASE = 65` gets 8,192 (size-hint-of-a-computed-constant-is-8192), where the
  symbol's 64 is right by chance. In an unrolled loop whose steps register
  `(a, a)` and `(b, a)`, for two blocks of 16, the second step is refused. A
  repair for every such call needs right hints first. One only for calls that
  write one name twice, for a block that asked for one size, needs no hint.
  Both need the same answer from the type pass and from the replay of a loop.
- Pinned by: none.

## nested-function-registers-one-block-for-all-calls

- Area: every backend: a function in the kernel that calls
  `hl.register_block_size`, and is called more than once.
- What is wrong: a call gets the block of the first one, with its bounds, or is
  refused if its own bounds differ.

  ```python
  @helion.kernel(static_shapes=True)
  def two_blocks(x, y):  # [256] and [256]
      def register(size):
          return hl.register_block_size(size, size)

      for tile in hl.tile(x.size(0), block_size=register(32)):
          x[tile] += 1
      for tile in hl.tile(y.size(0), block_size=register(64)):
          y[tile] += 1
  ```

  Both loops share one block with the bounds (32, 32), without an error
  (bound on a CPU at `main` e073a804c, Triton and CuTe). With
  `hl.register_block_size(size)`, the search of the second loop ends at the
  size of the first. The two loops share the block inside `hl.grid(1)` as
  well. There the calls can also be statements, `a = register(32)` and
  `b = register(64)`, and then the second is refused with "bounds changed
  during static unrolling".
- Since: on `main` when this entry was added.
- Why deferred: the type pass keeps one type for each call in the source, and
  code generation reads the block from it. A block for each call takes a copy
  of the function's body for each call, in the type pass, the device IR and
  code generation. An error for the second call would be a small change, but
  it would refuse kernels that are right with the block of the first.
- Pinned by: none.

## python-conversion-taken-at-the-binding-call

- Area: tracing of scalars, every backend: `int()` or `bool()` of an
  integer that depends on an integer argument of the kernel, and `int()`,
  `float()` or `bool()` of a float computed from integer arguments or,
  without static shapes, from a size. The conversion runs where the
  kernel is traced and hands the kernel a Python number; every later call
  with other values of those arguments, or with another size. Kernels
  also reach it through a loop over a range or an `hl.static_range` that
  such a number bounds, which takes no step where the call that binds the
  kernel makes the number 0 (`TypeInfo.iterates_nothing`,
  `TypePropagation.visit_For` and `_evaluate_comprehension`).
- What is wrong: PyTorch answers the conversion with the values the kernel
  is traced with (`SymInt.__int__`; `SymFloat.__int__`, which truncates and
  asks the integer; `SymFloat.__float__`; `__bool__` of both): an integer
  argument's symbol has the value of the call that binds the kernel, a
  size's symbol its hint. The code holds the result as a constant: for
  `x[tile] + int(n / m)` bound with `n = 7` and `m = 2` it is
  `v_0 = tl.full([], 3.0, tl.float32)` on Triton, `v_0 = 3` on CuTe and
  `v_0 = jnp.array(3, dtype=jnp.float32)` on Pallas. The values of integer
  arguments are no part of the bound kernel's key, so a later call with
  other values reuses that kernel and computes with the first call's
  number.

  Each form is measured with `out[tile] = x[tile] + <form>` in
  `for tile in hl.tile(x.size(0)):` over 8 float32 zeros, called with
  `n = 7`, `m = 2` and then with `n = 11`, `m = 12` (for a size: 8
  elements and then 16, with `static_shapes=False`), at origin/main
  9f249f95a and at this entry's commit, with the same outcome at both:
  the first call is right and the second adds the first call's number.
  Triton's code is bound on a CPU with `Kernel.bind`, which returns the
  same bound kernel for both calls, and run in Triton's CPU interpreter;
  CuTe's the same way on a model of its threads; under pallas-interpret
  the kernel is called twice. 22 kernels, the same on the three backends:

  1. `int()` of an integer argument. `int(n)` adds 7 where Python adds 11.
     So does `k = int(n)` in a host statement above the loop with
     `x[tile] + k`, `y[int(n)]` as an index, and `for _ in range(int(n)):`
     as the bound of a loop in device code that adds 1 each time.
  2. `int()` of a float of integer arguments. `int(n / m)` adds 3 for 0
     and `int(n * 0.5)` adds 3 for 5; each also as `y[int(...)]` and as
     `range(int(...))`.
  3. `int()` of a float of a size without static shapes.
     `int(x.size(0) / 4)` adds 2 for 4; also as an index and as a range
     bound.
  4. `float()` of the same floats. `float(n / m)` adds 3.5 for
     0.9166666865348816, `float(n * 0.5)` adds 3.5 for 5.5, and
     `float(x.size(0) / 4)` adds 2.0 for 4.0, the last also from a host
     statement (`k = float(x.size(0) / 4)`).
  5. `bool()`. `bool(n - 7)` adds 0 for 1, in device code and from a host
     statement; `bool(n / m - 3.5)`, `bool(n * 0.5 - 3.5)` and
     `bool(x.size(0) / 4 - 2.0)` do in device code.

  A loop that such a number bounds takes no step where the call that
  binds the kernel makes the number 0, and the kernel is compiled without
  the loop's body. With `f = 2` and `for _ in range(int(n)): f = f + 1` in
  host code ahead of `out[tile] = x[tile] * f`, bound with `n = 0`, a call
  with `n = 3` computes `x * 2` for `x * 5`; bound with `n = 1` instead,
  the loop's names are read when the kernel runs, and every call is right.
  The same loop in a branch that runs, and a loop over
  `tuple(range(int(n)))` there, do the same. In device code,
  `for _ in hl.static_range(int(n)):` around `acc = acc + 1`, bound with
  `n = 0`, adds 0 where a call with `n = 2` adds 2 (bound with `n = 1` it
  adds 1 at every call, as `range(int(n))` of item 1 does);
  `len([1 for _ in hl.static_range(int(n))])` adds 0 for 3; and without
  static shapes `hl.static_range(int(x.size(0) / 8) - 1)`, bound with 8
  elements, adds 0 for 1 with 16. Measured on the CPU with `x` from
  `torch.arange`, Triton's code bound once and run in Triton's CPU
  interpreter for both calls: each second call differs from eager in every
  element but, in the host forms, the one where `x` is 0. These kernels
  were refused while a loop over no element did not compile.

  Not in this entry, each measured the same way at both trees. A float
  argument of the kernel has no value where the kernel is traced: its
  `int()`, `float()` and `bool()` end in a `TorchOpTracingError` from
  PyTorch's guard error, in device code and in a host statement.
  `float(n)` of an integer argument in device code raises
  `ShapeSpecializingCall`. `math.trunc(n / m)` and `torch.sym_int(n / m)`
  in device code stay expressions of the arguments, which each call
  computes with its own values: right at both calls here
  (`scalar-truncation-rewritten-before-lowering` says what they compute
  at other values). In a
  host statement `int()`, `float()` and `bool()` of a float of integer
  arguments end in the same guard error, and `int(x.size(0) / 4)` is
  computed by each call. With static shapes a size is a number, and a
  call with another size binds another kernel. The conversions of a
  comparison of integer arguments (`int(n > m)`, `bool(n > m)` and
  `torch.sym_int(n > m)`) keep the first call's number as well, in 8
  kernels on each of the three backends: `x[tile] + int(n > m)` called
  with 7 and 2 and then with 11 and 12 adds 1 where Python adds 0. They
  are listed by `symbolic-bool-number-taken-at-a-hint`, which the
  commit "[compiler] Refuse device forms that compile wrong; lower
  Pallas's or of bools" adds.

  The way out that works today: `n = hl.specialize(n)` above the loop
  (and `m`; for a size, `hl.specialize(x.size(0))`) makes the value part
  of the bound kernel's key. Each of the 22 forms is then right at both
  calls, the second one bound anew, on Triton and CuTe; under
  pallas-interpret 21 are, and the second call of `range(int(n / m))`,
  whose bound is 0, ends in Pallas's own `ValueError` for a grid of 0.
- Since: on `main` when this entry was added.
- Why deferred: Keying the bound kernel on the converted value changes
  dispatch keys and compile counts of working programs. Refusing the
  conversion stops kernels that are right today, 9 of 22 forms for `int()`
  of a float. Both are the user's decision.
- Pinned by: none.

## host-reads-of-a-filtered-list

- Area: host-code type propagation of filtered comprehensions and the reads
  of them, every backend.
- What is wrong: the result of a filtered comprehension is typed from ONE
  representative element, however many the filter keeps when the kernel
  runs, and a read of it is typed from the representative's FIRST item,
  whatever the read selects. The host code executes the statement and
  passes the run's value, so the kernel is compiled for another value than
  it gets, silently. In

  ```python
  def kernel(x, items):
      out = torch.empty_like(x)
      kept = [c for c in items if c[0] > 0]
      v = kept[-1][1]  # the statements of a form
      for tile in hl.tile(x.size(0)):
          out[tile] = x[tile] + v + (2 * v) % 2
      return out
  ```

  with `items` a tuple argument of three tuples, and one compiled kernel
  that is called with the inputs that keep 3, 2, 1 and 0 of the three
  elements:

  1. An item behind the first is typed as the first. With elements
     `(1, 10.5)`, `v = kept[-1][1]` is an int: the host passes the float,
     and what the compiler simplified for an int is wrong for it
     (`(2 * v) % 2` is 0). With elements `(1, None)`, `tag = kept[-1][1]`
     is an int, and `if tag is None:` in the loop is compiled as False.
     Wrong in the runs that keep 3, 2 and 1.
  2. Two reads are one value. `first, _ = kept[0]` and
     `last, _ = kept[-1]` give both names the representative's first
     value, so `last - first` is compiled as 0 (the runs that keep 3 and
     2), for a tuple, a list and a record; so do `(a, _), *front = kept`
     and `*rest, (b, _) = kept` for `b - a`, and, with records and
     `kept = [c for c in records if c.first > 0]`,
     `kept[-1].first - kept[0].first`. Two subscripts,
     `kept[-1][0] - kept[0][0]`, are right: a number that a subscript
     reads is a value of the run.
  3. The same as form 1 in what is made from an element or from the list:
     `tuple(kept[-1])[1]`, `(kept + kept)[-1][1]`, and an index of the
     run, `n = len(kept)` and `kept[n - 1][1]`, are ints (3, 2 and 1). A
     value beside the list is typed as the list's element, or the element
     as it: `tag = (kept + [None])[-1]` is no None in the loop (every
     run); `(ints + floats)[-1]`, with `ints = [c[0] for c in kept]` and
     `floats = [c[1] for c in kept]`, is an int (3, 2 and 1);
     `(kept + [(0.5, 0.25)])[0][1]` is an int (every run); and with
     elements `(1, 10)`, `a, b = (kept + [(7, 8)])[1:][0]` gives `a` the 7
     where the list's second element is read (3 and 2).
  4. A tensor has the static sizes of another tensor. With elements
     `(1, t)`, `t` of 8 elements,
     `tensors = [c[1] for c in items if c[0] > 0]` and `y` of 16:
     `v = (tensors + [y])[0]` is typed with 8 elements, so a loop over
     `v.size(0)` fills 8 of y's 16 in the run that keeps 0, and
     `(tensors + [y])[-1]` is typed with 8 in every run. `v[tile]` in a
     loop over another tensor's 8 elements is right.

  Measured with the generated Triton code in Triton's CPU interpreter
  against the kernel's Python: each form above at `origin/main` and at
  the commit that added this entry, with the same result in each run; and
  a generated survey of 21442 kernels that read such a list and what is
  built from it. A kernel is right when every run gives Python's result;
  the last column counts the kernels that raise in every run in Python
  and raise when they are called. At the commit that added this entry:

  | kernels of the survey | right | wrong | refused | raises as Python |
  | --- | --- | --- | --- | --- |
  | the list and its elements, 41 | 24 | 10 | 7 | 0 |
  | what is made from an element, 132 | 25 | 24 | 83 | 0 |
  | what calls and operators build from the list, 155 | 67 | 43 | 45 | 0 |
  | slices and starred rests of the list, 10 | 3 | 0 | 7 | 0 |
  | elements that hold a tuple, 38 | 27 | 8 | 3 | 0 |
  | another class of value beside the elements, 99 | 38 | 11 | 50 | 0 |
  | an index of the run, host tests, names beside a star, 39 | 16 | 20 | 3 | 0 |
  | tensors of other static sizes, 124 | 38 | 24 | 62 | 0 |
  | generated: tuples, 13916 | 7984 | 1707 | 3523 | 702 |
  | generated: tuples that hold a tuple, 2800 | 1754 | 721 | 325 | 0 |
  | generated: records, 1024 | 168 | 72 | 784 | 0 |
  | generated: dicts, 704 | 600 | 68 | 28 | 8 |
  | generated: numbers, 928 | 458 | 182 | 283 | 5 |
  | generated: filtered lists of filtered lists, 284 | 67 | 0 | 217 | 0 |
  | generated: two layouts of one kind, 896 | 684 | 128 | 84 | 0 |
  | host calls without items, lengths, int-only uses, 252 | 170 | 0 | 81 | 1 |
  | all, 21442 | 12123 | 3018 | 5585 | 716 |

  The generated kernels are the product of elements (ints and floats at
  two positions), sources (the list; a fixed part after it, before it, in
  a starred display, repeated, through `tuple()` and `list()`; a second
  filtered list) and reads (an index and then a subscript, a field, a key,
  an unpacking, a helper, a comparison; `len`, a loop, a starred
  unpacking, a comprehension, a slice, `sum`, `max`). A refused kernel
  ends in a typed error when it is compiled; none ends in an
  InternalError. At `origin/main`, 34 of the kernels that are right here
  are wrong (a host call that returns no items), and 282 of the kernels
  that are refused here end in an InternalError.
- Since: on `main` when this entry was added.
- Why deferred: A fix needs a redesign of host container typing, and three
  reviewed attempts each leaked another route. `_runtime_item` on every
  unpacked name refuses 84 right kernels, and on numbers only it refuses an
  `x.reshape(2, size)` that compiles today.
- Pinned by: none.

## host-scalar-float-floor-division

- Area: host scalar expressions in device code (a kernel's `float` argument
  and what is computed from it, a `torch.SymFloat`), on the Triton backend.
  CuTe, Pallas, Metal and FlyDSL refuse the expression
  (`BackendUnsupported`), and with it `math.floor(s / r)`, the integer
  whose float it is (the first three refuse every rounding of an operand
  that holds a quotient of float scalars: `float-arguments-read-as-fp32`).
  TileIR prints Triton's text and was not run.
- What is wrong: `SymFloat.__floordiv__` floors the rounded quotient, which
  is one too high where the exact quotient lies just below a whole number.
  Python divides the dividend less its remainder. With a float argument
  `s`,

  ```python
  for tile in hl.tile(x.size(0)):
      out[tile] = x[tile] + (s // 0.1)
  ```

  adds 10.0 for `s = 1.0`, 70.0 for 7.0 and 25.0 for 2.5 on a B200, where
  Python gives 9.0, 69.0 and 24.0. `main` has the same values.
- Since: on `main` when this entry was added.
- Why deferred: PyTorch builds `ToFloat(FloorToInt(FloatTrueDiv(s, 0.1)))`,
  the expression of `float(math.floor(s / 0.1))`, for which the floor is
  right. Python's result needs a new symbolic float floor division that
  the ShapeEnv evaluates and every backend's printer prints.
- Pinned by: none for the value. The refusals: `test/test_pallas.py`
  (`test_a_scalar_function_without_a_pallas_form_is_refused`),
  `test/test_host_scalar_expressions.py`
  (`test_metal_refuses_a_scalar_function_it_has_no_text_for`) and
  `test/test_scalar_printer.py`
  (`test_the_floor_division_of_float_scalars_stays_refused`, CuTe).

## caches-miss-an-edited-function-of-the-settings

- Area: every backend, a kernel with a function among its settings:
  `autotune_config_filter`, `autotune_baseline_fn`, `autotune_benchmark_fn`,
  an `autotuner_fn` of its own, or an accuracy check that is no
  `AccuracyCheck`. Two caches: Inductor's on disk, for a compiled function
  that calls the kernel (`helion/_compiler/_dynamo/config_digest.py`), and
  Helion's own, of search results (`helion/autotuner/local_cache.py`).
  Inductor's cache treats every other setting alike that holds a value
  Helion does not know, such as `autotune_seed_configs` in a sequence that
  is no list or tuple.
- What is wrong: after an edit of the function, or of something that it
  reads, the caches still answer with what the old one led to. With
  `autotune_config_filter=lambda config: config if config["num_warps"] == n
  else None`, one process with `n = 2` and a later one with `n = 4`, the
  later one still runs two warps. For a searched kernel,
  an eager call does so by Helion's cache, and a compiled function by
  Inductor's. With two given configs the eager call takes the right one, and
  the compiled function does not. Measured on an H100, Triton. Helion's cache
  notices an edit within the kernel's decorator, whose text is in its key. A
  CuTe flash search does not use that cache where the kernel has a filter, a
  benchmark function or an accuracy check of the user's own, and it knows a
  baseline function by its code, or does not use the cache where it cannot.
- Since: on `main` when the entry was added.
- Why deferred: nothing tells whether a Python function has changed. It can
  read objects, modules, files and variables of the environment. To take each
  one as changed makes every process compile and search again, and a process
  that may not search (`HELION_DISALLOW_AUTOTUNING=1`) fails where it finds
  the code of an earlier one today.
- Pinned by: `test_an_unknown_setting_counts_by_whether_there_is_one`
  (`test/test_custom_op.py`), for Inductor's cache.

## compiled-function-misses-an-edited-aot-heuristic

- Area: every backend, a kernel that takes its config from a heuristic file
  of the AOT cache (`helion.aot_kernel`,
  `autotune_cache="AOTAutotuneCache"` or
  `autotuner_fn=AOTAutotuneCache[...]`), called in a function that
  `torch.compile` compiles. Inductor's cache on disk finds the function by
  a digest (`helion/_compiler/_dynamo/config_digest.py`), which has the
  variables that name the file's directory, but neither the file nor a
  function that the kernel has as `key=`.
- What is wrong: after an edit of the file, later processes still run the
  code of the old one. With a kernel that returns `x + f` for a tunable
  `f`, one process with a heuristic that selects `f = 2` and a later one
  with `f = 3`, the later one adds 2 in the compiled function and 3 in an
  eager call. Measured on a B200, Triton and CuTe. Another case by reading.
  A binding keeps its config, and an `aot_kernel` in evaluate mode the
  plain heuristic that it read first. Where a process changes
  `HELION_AOT_DATA_DIR` between an eager call and the compile, the code has
  the config of the first directory and the digest of the second.
- Since: on `main` when the entry was added.
- Why deferred: the digest would have to be that of the contents which the
  config came from. A process selects a config in an eager call or at the
  lowering, keeps the module of a plain heuristic, and reads one under a
  structural policy each time. An edit between the capture and the lowering
  would put the code of one version under the digest of the other.
- Pinned by: none.

## two-filters-share-a-search-result

- Area: every backend, Helion's cache of search results
  (`helion/autotuner/local_cache.py`) and the identifiers of
  `HELION_AOT_MODE=collect`, for a kernel with an `autotune_config_filter`
  or an `autotune_benchmark_fn`. A CuTe flash search with one does not use
  that cache, but it does collect.
- What is wrong: the key says that there is such a function, but not which.
  One kernel function wrapped twice, with `autotune_config_filter=lambda
  config: config if config["num_warps"] == n else None` for an `n` of 2 and
  of 4, has one entry. The second one runs the two warps that its filter
  drops, in the same process or in a later one. Measured on an H100, Triton.
- Since: on `main` when the entry was added.
- Why deferred: scoped out of the change that listed it, which left what
  `main` has as well to changes of their own. The key could have the
  fingerprint of the function (`_python_function_cache_policy`), and its
  presence where there is none. That fingerprint holds the file of the
  function, so any edit of the file would tune the kernel again.
- Pinned by: `test_a_filter_and_a_benchmark_function_have_keys_of_their_own`
  (`test/test_accuracy_check_cache_banks.py`).

## float-scalar-rounding-without-libdevice

- Area: rounding of float scalars to integers in device code, TileIR and
  FlyDSL.
- What is wrong: Under a PyTorch that takes `FloorToInt(n)` of an integer
  symbol for `n`, `math.floor`, `math.ceil`, `math.trunc` and
  `torch.sym_int` of a float scalar are dropped. With a float argument `s`,

  ```python
  for tile in hl.tile(x.size(0)):
      out[tile] = x[tile] + math.floor(s)
  ```

  adds 1.5 for `s = 1.5` where Python adds 1. A whole value is right. Under
  a PyTorch that keeps the rounding no value is wrong, but TileIR's
  compiler fails on libdevice's trunc and llrint and FlyDSL refuses by
  name. TileIR ran on a B200 only under PyTorch 2.13, which keeps the
  rounding. FlyDSL was read from the printer's text and not run.
- Since: on `main` when this entry was added.
- Why deferred: Each backend needs a rounding of its own, found and
  measured on hardware that was not available. Refusing instead would turn
  away kernels that are right today for whole values.
- Pinned by: `test/test_host_scalar_expressions.py`
  (`test_tileir_keeps_a_float_scalar_s_rounding_as_it_was`,
  `test_flydsl_refuses_a_scalar_function_it_has_no_text_for`).

## round-decimal-in-float32-without-float64

- Area: `round(x, n)` of a float scalar expression in device code, Triton
  on devices without float64.
- What is wrong: Inductor's form rounds `10**n * x` in float32. With float
  arguments `s` and `r`,

  ```python
  for tile in hl.tile(x.size(0)):
      out[tile] = x[tile] + round(s / r, 1)
  ```

  is `libdevice.nearbyint(10.0 * (s / r)) * 0.1` and adds 0.8 for
  `s = 0.85`, `r = 1.0`, where Python rounds the float32 0.85 to 0.9.
  Measured on a B200 on `main` and with the printer's float64 check patched
  to fail, not on a device without float64. A device with float64 adds 0.9.
- Since: on `main` when this entry was added.
- Why deferred: No float32 product rounds a decimal place correctly, so the
  form needs arithmetic of its own, measured on a device without float64
  that was not available. Refusing would turn away kernels that compile
  today.
- Pinned by: `test/test_host_scalar_expressions.py`
  (`test_a_float_argument_rounds_to_a_decimal_place_in_float64`, the text
  with the check patched to fail).

## float-rounded-past-int64

- Area: host scalar expressions in device code, where an operation among
  float tensors takes the result. On Triton: integer arithmetic over the
  rounding of a float scalar, and the rounding of an expression that mixes
  a float scalar with an integer. On Metal and CuTe: integer arithmetic
  over `math.floor`, `math.ceil` or `math.trunc` of a float scalar (they
  refuse `round` and the rounding of such an expression).
- What is wrong: A device integer is an int64, which does not hold a whole
  float from 2**63, where Python's integer is unbounded. With a float `s`
  and an int `n`,

  ```python
  for tile in hl.tile(x.size(0)):
      out[0, tile] = x[tile] + (round(s) + 1)
      out[1, tile] = x[tile] + math.floor(s * n)
  ```

  For `s = 1.5 * 2**63` and `n = 1` the kernel adds -9.223372e18 in the
  first row and 9.223372e18 in the second, where Python has 1.3835058e19
  in both (B200, Triton). `s = 2.5` is right. `x[tile] + (math.floor(s) +
  1)` adds -9.223372e18 at that `s` on Triton and CuTe. The rounding alone
  is right.
- Since: `round(s) + 1` and `math.floor(s * n)`: on `main` when this
  entry was added. Integer arithmetic over `math.floor(s)`,
  `math.ceil(s)` and `math.trunc(s)`: since the commit that added this
  entry, which keeps the rounding of a float scalar where `main` dropped
  it, under CuTe and Metal as well.
- Why deferred: Float64 arithmetic would be right past 2**63 and inexact
  between 2**53 and 2**63, where int64 is exact. That is a decision about
  the language's integers. A follow-up could raise in the host function
  before launch.
- Pinned by: `test/test_host_scalar_expressions.py`
  (`test_a_float_takes_a_rounding_with_no_integer_in_between`, the int64
  text of `math.floor(s) + 1`).

## float-arguments-read-as-fp32

- Area: Python float kernel arguments used in device code, on Triton, CuTe
  and Pallas. On Triton and CuTe this includes runtime float arguments
  used as `alpha` in `torch.add` or `value` in `addcmul` or `addcdiv`
  with fp64 operands.
- What is wrong: the launch passes a float argument as fp32. Triton types a
  Python float argument fp32; the CuTe launcher declares it
  `cutlass.Float32` (`helion/runtime/cute/arg_signature.py`); the host
  function of a Pallas kernel wraps it in a one-element float32 tensor
  (`PallasBackend.transform_host_arg`). Device code
  therefore computes with the argument rounded to fp32, where Python, eager
  and reference mode compute with the double. A statement of the host
  function above the device loop computes with the double, and the kernel
  takes its result as an argument. One float is not such a result:
  `torch.sym_float` of an integer that a host statement computed, which
  PyTorch makes of `masked_fill`'s number inside the loop. The Triton,
  Metal and CuTe backends take the float of the host's integer for it;
  Pallas, TileIR and FlyDSL print it from the argument, as `main` does on
  every backend.

  ```python
  for tile in hl.tile(x.size(0)):
      out[tile] = x[tile] + math.ceil(s)
  ```

  For `s = 1 + 2**-30`, which is 1.0 as an fp32, the kernel adds 1 where
  Python adds 2; `x[tile] + math.ceil(s * 2.0)` adds 2 for 3, and
  `if s > 1.0:` in the loop takes the other branch. With an fp64 `x`,
  `x[tile] * s` for `s = 0.1` multiplies by 0.10000000149011612. Measured
  on a B200 on both backends, on `main` and at this entry's commit.
  Against eager on 11,032 fp64 values, on both backends, `x * s` differs
  in all but 7 elements and `x + s` in 9,284; on CuTe `s ** x` differs in
  6,430 and `x ** s` in 9,015 (the Triton backend refuses a float power by
  a scalar value of the kernel with PyTorch 2.12 and later). With
  `n = math.ceil(s)` above the loop, `x[tile] + n` adds 2 (measured under
  Triton).

  Pallas, measured under `pallas-interpret` with a float32 `x`: at this
  entry's commit the two roundings and the comparison above give the same
  (1 for 2, 2 for 3, the other branch), and `n = math.ceil(s)` above the
  loop adds 2. A remainder is float32's as well: `x[tile] + s % r` for
  `s = 1.5` and `r = 0.3` adds 0.2999999523162842 where Python's
  remainder is 5.551115123125783e-17 (`out[tile] = s % r` and `s % 0.3`
  do the same); for `s = 0.7`, `7.0 % s` is 1.1920928955078125e-07 for
  4.440892098500626e-16 and `n % s` with `n = 100000` is
  0.1017029881477356 for 0.10000000000634413.
  On `main` at 9f249f95a the comparison and the remainders have these
  numbers; a rounding was not in a Pallas kernel there
  (`x[tile] + math.ceil(s)` added `s`). Nothing ran on a TPU.

  A rounding of a quotient of float scalars (`math.floor`, `math.ceil`,
  `math.trunc` or `round` of `s / r`, `s / 0.1`, `0.7 / r` or `n / s`)
  shows the float32 at ordinary arguments: float32's `0.7 / 0.1` is 7.0,
  which Python's quotient is below, so `x[tile] + math.trunc(s / r)` for
  `s = 0.7` and `r = 0.1` adds 7 where Python adds 6. Triton's kernel
  adds 7, on `main` and at this entry's commit (in Triton's CPU
  interpreter, libdevice's calls computed with numpy).

  CuTe, Pallas and Metal compile the roundings that `main` compiles
  there: `math.floor`, `math.ceil` and `math.trunc` of a float scalar
  itself (a float argument, or a float that the host computed), and on
  Pallas and Metal `math.floor` and `math.ceil` of a remainder of two
  float scalars. `main` dropped such a rounding and computed with the
  unrounded scalar; it is applied now, to the float32 argument. Two
  truncations compile at both trees without being one
  (`scalar-truncation-rewritten-before-lowering`): `math.trunc` of a
  quotient of int arguments, and on Pallas and Metal of a remainder of
  float scalars. Every other rounding that reaches a printer there
  (`math.floor`, `math.ceil`, `math.trunc` or `round`) ended in an
  error on `main` (Inductor's Triton text: a `NameError` for
  `triton_helpers`, `libdevice` or `tl_math` when a Pallas or a CuTe
  kernel ran; Metal's code held the text) and is refused by name
  (`BackendUnsupported`, "scalar expression TruncToInt(FloatTrueDiv(s,
  r))"). Among them: a rounding of an operand that holds a quotient of
  float scalars, of an int scalar times a float scalar (for
  `n = 100000` and `s = 0.7` the product of the float32 argument is
  below 70000, Python's `math.floor(n * s)`), of `abs(s)`, `math.floor`
  and `math.ceil` of a quotient of ints, and `round` of any operand.
  Metal is read from its code; nothing ran on a Metal device.

  This paragraph is a PyTorch that takes the rounding of an integer
  symbol for the integer. Under one that keeps that rounding, `main`
  dropped none and every rounding there ended in the error of Inductor's
  text; each is refused by name, the rounding of a float scalar itself
  among them, so that no kernel reaches this gap there that did not
  compile on `main`.
- Since: on `main` when this entry was added.
- Why deferred: The scalar argument type is part of every kernel's launch
  signature and caches, so a double changes the generated code of every
  kernel with a float argument. Pallas traces with JAX's 64-bit mode off.
- Pinned by: none for the values. The refusals: `test/test_pallas.py`
  (`test_a_scalar_function_without_a_pallas_form_is_refused`),
  `test/test_host_scalar_expressions.py`
  (`test_metal_refuses_a_scalar_function_it_has_no_text_for`) and
  `test/test_scalar_printer.py`
  (`test_a_rounding_that_was_triton_text_stays_refused`, CuTe), each
  with the roundings of `helion/_testing/host_scalars.py`
  (`REFUSED_ROUNDINGS`).

## scalar-truncation-rewritten-before-lowering

- Area: `math.trunc` and `torch.sym_int` of an int quotient or a float
  remainder of kernel arguments, every backend that compiles them.
- What is wrong: PyTorch rewrites the truncation before a Helion printer
  sees it. With int arguments `n`, `m` and float arguments `s`, `r`,

  ```python
  for tile in hl.tile(x.size(0)):
      out[tile] = x[tile] + math.trunc(n / m)
  ```

  computes the floor division. For `n = -7`, `m = 3` it adds -3 where
  Python adds -2, and with float64 `x` in Triton's interpreter alone, for `n =
  2**54 - 1`, `m = 2` it adds
  9007199254740991 for 9007199254740992. `ShapeEnv.simplify` replaces the
  atom,

  ```python
  # TruncToInt(IntTrueDiv(a,b)) == FloorDiv(a, b)
  trunc_replacements[atom] = FloorDiv(base, divisor)
  ```

  which works for an exact nonnegative quotient but fails for a negative
  fractional quotient.

  ```python
  for tile in hl.tile(x.size(0)):
      out[tile] = x[tile] + math.trunc(s % r)
  ```

  adds the remainder itself, 1.5 where Python adds 1 for `s = 7.5`,
  `r = 2.0`. `TruncToInt.eval` returns its operand,

  ```python
  if number.is_integer is True and not number.is_Float:
      return number
  ```

  because `PythonMod` declares `is_integer = True`. Measured on the CPU in
  Triton's interpreter and under `pallas-interpret`, with nothing on a GPU.
  A PyTorch whose `TruncToInt.eval` lacks that test keeps the remainder's
  truncation.
- Since: on `main` when this entry was added.
- Why deferred: The wrong step is in PyTorch. Helion would have to keep the
  quotient atom from `ShapeEnv.simplify` and intercept `math.trunc` in type
  propagation and tracing with a rounding function of its own, which
  changes generated code on four backends.
- Pinned by: `test/test_host_scalar_expressions.py`
  (`test_pytorch_rewrites_two_truncations_of_scalars`, the two
  rewrites on PyTorch's functions;
  `test_a_truncation_that_pytorch_rewrites_computes_another_number`,
  the two kernels' code run in Triton's CPU interpreter; under a
  PyTorch that keeps the truncation of a remainder both pin that the
  truncation is there).

## integer-alpha-intermediate-overflow

- Area: integer `torch.add` on Triton and CuTe when the compiler cannot
  prove the range of a device intermediate or replay a loop carry and
  falls back to Inductor.
- What is wrong: intermediates can wrap and the final `alpha` conversion
  has no range check. For int8 ones, tiles of 16 and
  `torch.add(x[t], x[t], alpha=...)`, Triton's CPU interpreter with CUDA
  metadata gives these results with runtime scalar arguments.

  - `(t.begin * k) // (2**60 + 1)` with `k = 2**60` gives 1 instead of 16
    at offset 16. The product wraps to zero before division.
  - `(t.begin * k) // 2` with `k = 16` gives -127 at offset 16. The product
    fits but eager rejects the final alpha of 128.
  - Start `q = scale + t.begin` with `scale = 100.0`. In `hl.grid(2)` use
    `alpha=math.floor(q)` then double `q`. At offset zero the second
    iteration gives -55 where eager rejects 200.

  CuTe generates the same unchecked narrowing for the two quotients.
  It also does so for the loop carry on PyTorch 2.17. On versions that
  retain `FloorToInt` on an integer symbol, including PyTorch 2.14, CuTe
  rejects the loop carry during code generation. These CuTe results
  describe the generated source only.
- Since: reproduced on `origin/main` (f02994955) and the parent of the
  symbolic scale lowering (6d59619e3).
- Why deferred: exact quotients need wider integer arithmetic. A loop carry
  needs its original precision from initialization through every update
  (`float-arguments-read-as-fp32`). Checking only the final device value
  can trap on valid inputs. With `k = 2**59`,
  `(t.begin * k) // 2**56 - 128` at offset 16 computes -256 after wrapping
  the product, yet narrowing recovers the correct alpha of zero.
- Pinned by: `test_unchecked_integer_alpha` and
  `test_unchecked_integer_alpha_from_a_loop_carry` in
  `test/test_sixteen_bit_compound_ops.py`. The valid case is covered by
  `test_add_keeps_a_previously_supported_integer_quotient`.

## int-quotient-divided-in-float32

- Area: true division of two int scalars in device code and what reads it,
  Triton backend.
- What is wrong: Triton divides two ints in float32, where Python's
  quotient is a double. With int arguments `n` and `m`,

  ```python
  for tile in hl.tile(x.size(0)):
      out[tile] = x[tile] + math.floor(n / m)
  ```

  adds 16777216 for `n = 2**24 + 1`, `m = 1` where Python adds 16777217.
  Of six roundings on 23 input pairs, 76 agree with Python, 56 disagree and 6
  raise.

  ```python
  for tile in hl.tile(x.size(0)):
      out[tile] = x[tile] * (n / m)
  ```

  With a float64 `x` and `n = 7`, `m = 3` this multiplies by
  2.3333332538604736 where Python has 2.3333333333333335. Both were
  measured in Triton's CPU interpreter, on `main` and at this entry's
  commit.
- Since: on `main` when this entry was added.
- Why deferred: A float64 quotient under a rounding makes right results
  wrong for ints from `2**53`, beside a float32 argument, and where SymPy
  folds a sum, a case `dedupe_symints` leaves unguardable. A reader that
  is no rounding is not known where the quotient is printed.
- Pinned by: `test/test_host_scalar_expressions.py`
  (`test_a_float_takes_a_rounding_with_no_integer_in_between`: the text
  of a rounding of the quotient, Inductor's for `n / 2` as it is:
  `floor = triton_helpers.rounding_to_int(n / 2, tl.int64, 'floor')`
  where PyTorch has that helper); none for the reader that is no
  rounding, and none for the numbers that miss Python's.

## integer-of-a-tunable-sum-rounds-another-number

- Area: an integer or a condition that a device loop computes from a float
  sum with a tunable that it declares, on every backend that compiles one.
  Also a float sum in a nested loop that reads such an integer from outside.
- What is wrong: the code has the number of SymPy's expression, which adds
  the constants of the sum first. Python adds from left to right.

  ```python
  for tile in hl.tile(x.size(0)):
      h = hl.register_tunable("h", EnumFragment(choices=(-0.3, 0.1)))
      out[0, tile] = x[tile] * math.ceil(h + 0.1 + 2.2)
      v = x[tile]
      if h + 0.1 + 2.2 > 2.0:
          v = v + 1
      out[1, tile] = v
  ```

  For `h = -0.3` and an int32 `x` of ones, Python has 2 and 1. CuTe and
  Triton store 3 and 2 on a GB300. By CuTe's code, `x[n]` and `hl.tile(n)`
  for that `n` read element 3 and three elements. A float that the loop
  computes from the integer, as `math.ceil(h + 0.1 + 2.2) + 0.5`, is right.
  In a nested loop that has the integer from outside it is right only if
  the outer loop computes the same sum. The nested loop has the integer as
  text, and adds the terms in the order of the text, also where the integer
  itself is right.

  ```python
  for row in hl.tile(x.size(0)):
      g = hl.register_tunable("g", EnumFragment(choices=(0.4, 0.2)))
      n = hl.register_tunable("n", EnumFragment(choices=(3, 5)))
      whole = math.floor(n * 0.29 * 100)
      for column in hl.tile(x.size(1)):
          out[row, column] = x[row, column] * ((g + whole) + g)
  ```

  For `n = 3` and an fp64 `x` of ones, Python has 86.80000000000001, with
  86 for the integer. CuTe has the 86 and stores 86.8 on a GB300. A wrong
  integer also changes a sum that it drops out of, as in
  `(whole + g) - whole` with `whole = math.floor((h + 1.0) - h) + n`.
- Since: on `main` when this entry was added.
- Why deferred: the code has such an integer in many places, and each one
  prints the expression by itself: the range of a loop, an index, a
  condition, an exponent. To correct one of them alone would give one name
  two numbers. A nested loop does not know which operation of the outer
  loop made the integer, and two of them can have one expression.
- Pinned by: none.

## float-sum-with-an-argument-adds-in-another-order

- Area: a float sum of tunables that a device loop declares and of a scalar
  argument of the kernel, on CuTe and on Triton where the consumer is
  narrower than fp64 or the graph does not expose the terms as constants
  and kernel arguments. Other backends were not checked.
- What is wrong: the code adds the terms in the order that SymPy prints
  them, and `h + h` as `2 * h`. Python adds from left to right.

  ```python
  def scale(x: torch.Tensor, out: torch.Tensor, m: int):
      for row in hl.tile(x.size(0)):
          h = hl.register_tunable("h", EnumFragment(choices=(0.1, 0.7)))
          g = hl.register_tunable("g", EnumFragment(choices=(-1.1, 0.4)))
          out[row, :] = x[row, :] * (((h + g) + h) + m)
  ```

  For `m = 1` and an fp64 `x` of ones, Python has 0.09999999999999998.
  CuTe stores 0.09999999999999987 on a GB300. Triton now replays this
  sum in source order for an fp64 consumer. Where Triton still prints
  the symbolic expression, it can both reorder the terms and read the
  tunables in fp32 alongside a runtime argument. A float argument itself
  still reaches the device in fp32 (`float-arguments-read-as-fp32`).
- Since: on `main` when this entry was added.
- Why deferred: replaying these sums for CuTe and narrower Triton
  consumers would change the generated arithmetic and its precision.
  When tracing folds terms away, the graph has already lost their order.
- Pinned by: `test/test_triton_float_tunable_fp64.py` checks the corrected
  fp64 sum with a runtime integer.

## float-sum-without-its-tunable-folded

- Area: a float sum in which a tunable that the device loop declares
  cancels, on every backend that compiles one.
- What is wrong: the code has the number that SymPy's expression has
  without the tunable. Python adds the numbers of the config.

  ```python
  for tile in hl.tile(x.size(0)):
      h = hl.register_tunable("h", EnumFragment(choices=(0.3, 0.7)))
      out[tile] = x[tile] * ((h + 0.1) - h)
  ```

  For `h = 0.3` Python has 0.10000000000000003. CuTe and Triton multiply an
  fp64 `x` by 0.1 on a GB300.
- Since: on `main` when this entry was added.
- Why deferred: such a sum is a constant to PyTorch, whose trace puts its
  number into the graph and keeps no node for the sum. Helion would have to
  trace the arithmetic of floats by itself.
- Pinned by: none.

## float-sum-of-an-int-quotient-folded

- Area: host scalar expressions in device code, every backend that
  compiles them. A sum of float constants with the quotient of two `int`
  kernel arguments, or with the index of a grid loop.
- What is wrong: SymPy adds the constants of a sum, so `(q + c) - c` is
  `q`, where IEEE arithmetic rounds the sum first.

  ```python
  for tile in hl.tile(x.size(0)):
      out[tile] = x[tile] + math.floor(
          (n / m + 9007199254740992.0) - 9007199254740992.0
      )
  ```

  The kernel floors the quotient and adds 1 where Python adds 2 for
  `n = 3`, `m = 2`. Triton's code has no constant. Without `floor` the
  multiplier is 1.5 where Python has 2.0, in Triton's CPU interpreter,
  CuTe's thread simulator and `pallas-interpret`. Metal's code was read,
  not run. A float argument in place of `n / m` keeps Python's number.

  A sum with a grid index folds the same way, alone or with a tunable:

  ```python
  for i in hl.grid(8):
      h = hl.register_tunable("h", EnumFragment(choices=(-0.3, 0.1)))
      out[i] = i + ((h + 9007199254740992.0) - 9007199254740988.0)
  ```

  With `h = -0.3` and an fp64 `out`, Python has 4.0 in row 0. On a B200,
  CuTe and Triton store 3.700000047683716.
- Since: on `main` when this entry was added.
- Why deferred: the fold is SymPy's, on PyTorch's symbolic float, so
  Helion has no local correction. Keeping Python's rounding needs a value
  for each float operation of a device loop, on every backend.
- Pinned by: none.

## pallas-root-loop-bound-of-one-element

- Area: Pallas backend, launch of a kernel whose root loop bound is a
  tensor of one dim and one element. Measured under `pallas-interpret`
  only, no TPU ran.
- What is wrong: the kernel compiles and its launch raises.

  ```python
  for tile in hl.tile(end):      # end = torch.tensor([3], dtype=torch.int32)
      out[tile] = x[tile] + 1    # x and out of 64 elements
  ```

  The call raises `ValueError: Grid must consist of Python integers and
  JAX Arrays: (<class 'torch.Tensor'>,)`. The host function evaluates
  the device's read of the bound over the torch tensor, so the block
  count is a tensor. With a bound of 0 the kernel launches and equals
  eager. Triton and CuTe compile the kernel.
- Since: on `main` when this entry was added.
- Why deferred: a compile-time refusal would refuse the empty loop that
  works. An integer read of the bound for the host makes the launch
  reach `pallas-tile-loop-over-part-of-a-dim`, turning an error into a
  wrong result, and judging both takes a TPU.
- Pinned by: `test/test_pallas_tensor_loop_bound.py`, under Pallas's
  interpreter: the launch error of the bound of one element, and the
  empty loop that launches.

## store-value-of-a-tiles-block-over-a-whole-dim

- Area: Triton, CuTe, Metal and Pallas. An assignment, `hl.store`,
  `hl.atomic_add` or `hl.atomic_cas` supplies one tile for a whole
  dimension (a full slice or `hl.arange`).
- What is wrong: no error by name, and a result at some block sizes. The
  statement has a shape only where one block holds the dim:

  ```python
  for tile in hl.tile(y.size(0)):
      out[1, :] = y[tile]
  ```

  Type propagation compares the rank of an assigned value with the
  region's and no dim (`propagate_setitem`); `hl.store` and the atomics
  compare nothing. With six elements, Triton's code in its CPU
  interpreter on a view inside a larger buffer: at a block of 1 each
  block's one element is broadcast over the row, and the row ends as six
  times `y[5]`, the last block's; at blocks of 2 and 4 Triton raises its
  shape error ("Cannot make_shape_compatible"). The same block sizes run
  and raise for `hl.store(out, [1, slice(None)], y[tile])`, for the store
  under `extra_mask=y[tile] > 0`, for the three through
  `a = hl.arange(y.size(0))` in the slice's place, and for
  `hl.store(out, [1, a, a], y[tile])` (the assignment through two ranges
  is a `RankMismatch`: the ranks differ). `hl.atomic_add(out, [1,
  slice(None)], y[tile])` and `hl.atomic_cas(out, [1, slice(None)], 0.0,
  y[tile])` run at a block of 1 as well, to another result than the
  statement on whole tensors, and raise at 2 and 4. The stores and
  the compare-and-swap are the same under Triton 3.7.1, 3.8.0 and 3.9; the add's
  result at a block of 1 differs between the versions: under 3.9 every
  element of the row holds the sum of the tile's elements, and under
  3.8.0 and 3.7.1 the first one holds it and others hold values that
  change from run to run. So does `hl.atomic_add(out, [1, a, b],
  v[tile_r, tile_c])` with two ranges and both tiles' blocks, at blocks
  of 1. CuTe (its thread model): the assignment and
  `hl.store` through the range store `y[5]` to the whole row at blocks of
  1, 2 and 4, with no error at any; through the slice they run at a block
  of 1 and are a `ShapeMismatch` at 2 and 4; the atomics are refused.
  A 0-d index tensor in the integer's place changes none of this on
  Triton and CuTe; the
  subscripts that `zero-dim-index-counts-among-index-tensors` refuses are
  refused with such a value as well. The atomics are the same with the
  slice ahead of the scalar entries: `hl.atomic_add(out, [slice(None),
  1], y[tile])` and `[slice(None), 1, 0]`, and with 0-d index tensors in
  the integers' place, one (`[slice(None), z]`), two that stand apart
  (`[slice(None), z, 1, q]`) and two that stand together (`[slice(None),
  z, q]`), are the statement on whole tensors where one block holds the
  dim (six elements in a block of 8), another result at a block of 1 and
  Triton's shape error at 2 and 4.
  One set of these statements is refused by name on Triton: through a
  subscript in which the first index tensor stands twice (`[1, a, a]`),
  with an operand of this kind (the value of an atomic, either operand of
  `hl.atomic_cas`, the `extra_mask` of a load, an assigned tensor of the
  region's rank) the lowering raises `BackendUnsupported`, also where a
  0-d index tensor stands in the integer's place apart from the repeated
  tensor (`[row, None, a, a]`) or is itself the repeated one
  (`out[:, row, row] = y[tile]`), while the tile's loop has several
  blocks. Where the block the lowering compiles with is known to hold
  the tile's whole extent (the default config's block of 8 for six
  elements, a block that `hl.tile` fixes), the statement has its shape
  and compiles: through `[1, a, a]` the range runs along a dim at each
  of its two places (`out[1, i, j]` takes `y[j]`, 36 elements, where
  PyTorch's indexing on whole tensors pairs the two and reaches the
  diagonal). `hl.store` through such a subscript compiles as above,
  as does every access through a subscript without the repeat.
  One more form is reached as on upstream main, because the refusal of
  one tile's index tensors at two dims leaves alone a tile that no
  config can split (one element, or a block size fixed at the extent
  or more): a tile's block of eight lanes that holds one element
  (`hl.tile(r.size(0), block_size=8)` with one element in `r` and `v`,
  static shapes), stored over a range's dim by
  `hl.store(out, [c, c, a], v[tile])` with `c = r[tile]` and
  `a = hl.arange(6)`, as by `[c, a]`, `[0, a]` and `[c, 0, a]`, writes
  the element to the row's first element and 0 to its other five where
  the statement on whole tensors writes the element six times, and is
  Triton's shape error with `a = hl.arange(r.size(0))`, on upstream
  main as well (Triton's code in its CPU interpreter), while at
  `block_size=1` and at the config's blocks it is the statement on
  whole tensors. With two or four elements in that block the statement
  raises on whole tensors and `[c, c, a]` writes the block's elements
  to the first places of each row `out[r[i], r[j]]` and 0 to the
  rest, on upstream main as well.

  Metal refuses an integer beside the slice or range. With a rank-zero
  index tensor `row`, the CPU render of `out[row, :] = y[tile]` and the
  corresponding `hl.store` shows each thread writing its element to the
  entire row. This was not run on Metal. Pallas refuses the range and
  masked store and raises at runtime for the slice.
- Since: on `main` when this entry was added.
- Why deferred: the statement is right where one block holds the dim,
  so it cannot be a bind-time error. A check in each backend's lowering
  would refuse kernels that run today, and judging it takes the
  generated code of the suite and ports.
- Pinned by: `test/test_index_tensor_broadcast.py::test_an_atomic_of_a_tiles_block_over_a_sliced_dim_is_right_where_one_block_holds_it` holds the atomics through a slice ahead of 0-d index tensors where one block holds the dim; what smaller blocks give is not held. The refused set:
  `test/test_index_tensor_broadcast.py::test_an_operand_of_other_lanes_through_an_index_tensor_that_stands_twice`.

## atomic-add-of-a-one-element-value-block-under-triton-3-8

- Area: Triton backend under Triton 3.8.0 and 3.7.1, an atomic add
  through index tensors that stand together and a tile, at a block size
  of 1.
- What is wrong: Helion renders the same text under the three Tritons,
  yet results differ in Triton's CPU interpreter. No device ran the
  older versions.

  ```python
  for tile in hl.tile(v.size(0)):
      x = 6 * hl.arange(4)[:, None] + hl.arange(6)[None, :]
      hl.atomic_add(out, [x, tile, 1], v[tile][None, None, :])
  ```

  With `out` of 24 x 6 x 3 zeros, six values in `v` and
  `block_sizes=[1]`, Triton 3.9 matches eager in all 144 elements. Under
  3.8.0 and 3.7.1, 6 of the 144 hold eager's value and the others change
  from run to run. Blocks of 2 and 8 match eager under each version, as
  does `hl.store` of the same value. The config space includes the block
  of 1.
- Since: on `main` when the entry was added.
- Why deferred: the difference is in the older versions' interpreter,
  not Helion's code. A refusal by Triton version would refuse kernels
  that are right under 3.9, and compiled 3.8.0 and 3.7.1 are not
  measured.
- Pinned by: none. Under those Tritons the result changes from run to
  run, so no test can hold it.

## negative-symbolic-int-index-not-normalized

- Area: compiled kernels: a load, a store or an atomic in a device loop
  through a subscript with an integer entry that is symbolic (an int
  argument of the kernel, an int that a host statement computes from one, a
  tunable, a coordinate of a loop). On the Triton and CuTe backends: such
  an entry outside its dim when the kernel runs, and a literal entry
  outside its dim; and the tile of a loop that begins below 0 as an entry.
- What is wrong: eager PyTorch counts a negative integer index from the
  end of its dim and raises for one outside `[-size, size)`. Triton's and
  CuTe's code count a symbolic integer in `[-size, 0)` from the end
  (`index_0 = tl.where(i < 0, tl.where(i + 4 < 0, i, i + 4), i)`) and use
  one outside `[-size, size)` as it is, as they use the elements of an
  index tensor (`index-tensor-out-of-bounds`): memory outside the tensor is
  read or written.

  ```python
  def kernel(x, v, i: int):
      for tile in hl.tile(x.size(1)):
          x[i, tile] = v[tile]
  ```

  With `x` a view of four rows of a larger buffer, an entry one past
  either end of its dim (`i = 4` and `i = -5` in the first dim) writes
  elements that are not its dim's, the buffer's rows behind and ahead of
  the view or a neighbouring row's: the Triton code, run through Triton's
  CPU interpreter, for a store and `hl.atomic_add` with an int argument,
  with `j = i - 1` that a host statement computes and with a tunable, the
  entry in the first dim and in the last, static and dynamic shapes (80 of
  80 cells; a load returns the elements there, and `hl.atomic_cas`
  compares them). The CuTe code, run thread by thread on the CPU with every
  access checked against its tensor, loads and stores outside the tensor
  in the same cells (its atomics have no CPU stand-in). Reference mode
  follows eager.

  A literal entry is in the same place. `x[-5, tile]` and `x[4, tile]` on
  four rows, for which eager raises, compile, and where the kernel reaches
  the statement they address the row ahead of `x` and the row behind it,
  on Triton and on CuTe, under static and dynamic shapes (a load and a
  store, the entry in the first dim and in the last, blocks of 2 and 8: 32
  of 32 cells a backend, Triton's code in its CPU interpreter and CuTe's
  thread by thread). On origin/main the 32 cells of each backend have the
  same outcome and the same code. CuTe's fragment lowerings refuse some
  such forms by errors of their own
  (`test/test_cute_fragment_assertion.py::test_checked_literal_scalar_reads_require_an_in_bounds_row`,
  `test/test_cute_fragment_index_domains.py::test_literal_fragment_row_addresses_match_positive_coordinates`).

  On CuTe the count from the end is the general lowering's
  (`_cute_resolve_subscript`) and the MMA-DAG lowering's
  (`MmaDagEmitterBase.scalar`), which also uses an entry outside
  `[-size, size)` as it is. The atomics of a computed fragment have a
  select of their own under a range mask (`fragment_atomics.py`: an entry
  outside its dim updates nothing). Register sub-blocks and the gated
  flash bodies leave a kernel with a scalar entry that is or may be
  negative to the general lowering.

  The tile of a loop that begins below 0. `hl.tile` and `hl.grid` take a
  begin of either sign (`hl.tile(-4, 0)`, an int argument). The loop's
  coordinates (`tile.begin`, `tile.end`, `tile.id`, a grid index) are
  symbolic integers and count from the end as above. The tile itself as
  an entry does not:

  ```python
  def kernel(x, out, off: int):
      for own in hl.tile(-4, 0):
          for tile in hl.tile(x.size(1)):
              out[own.begin + off, tile] = x[own, tile].sum(0)
  ```

  Triton's code addresses the tile's elements at `offset + arange`, which
  are the rows ahead of `x`: with `x` a view of eight rows of a larger
  buffer and `off = 4`, the sums are those of the buffer's four rows ahead
  of the view (Triton's CPU interpreter; a literal begin and int
  arguments, static and dynamic shapes, 6 of 6 cells, as on origin/main).
  A store through such a tile writes ahead of its tensor:
  `for t in hl.tile(-2, 2): out[t] = ...` stores `out[-2]` and `out[-1]`
  outside `out` in its first block, on both backends (24 cells of a table
  of a lone root tile from -2, 12 on each backend: Triton's code in its
  CPU interpreter, with every tensor inside a buffer whose guard elements
  each hold their own value, and CuTe's code thread by thread; on
  origin/main as well). Where the begin comes from does not matter: an
  int argument, a host statement's int, a size or a rank-zero tensor
  that is below 0 when the kernel runs does the same (360 cells on each
  backend of a kernel called with a begin of -2: a lone tile, a tile over
  two dims and a tile inside a grid). On CuTe the elements outside the
  tensor are left out where each lane stores the one output of a
  `torch.topk` into its own column: with eight elements in `out`,
  `for t in hl.tile(-8, -7): out[t] = value` stores nothing, and eager mode
  stores `out[0]`. Reference mode takes Python's
  slice of the tile: `x[-4:-2]` counts from the end, and `x[-2:0]` is
  empty.

  Pallas has its own lowering of a scalar index. In its interpret mode on
  the CPU, of 32 cells with a negative int argument inside its dim (a
  load, a store, `hl.atomic_add` and `hl.atomic_cas`; the entry in the
  first dim and in the last; `-1` and `-size`; static and dynamic shapes)
  28 equal eager and 4 are refused (a load with the entry in the first dim
  under dynamic shapes: "Pallas VMEM scalar load requires a static
  resident extent"). Pallas direct and rolled local
  scalar loads count valid negative tensor indices from the logical
  extent before padding. See `index-tensor-out-of-bounds` for offsets
  outside that range.
  Metal's rendered code has Triton's select.
- Since: on `main` when this entry was added.
- Why deferred: Scalar and vector indices need a consistent answer
  for out-of-range accesses (see `index-tensor-out-of-bounds`). Negative
  tile coordinates need language semantics of their own. A compile-time
  check would reject accesses in loops that run zero times, such as
  `bounds[1]` on a one-element tensor in
  `test/test_cute_mma_dag_uniform_bounds.py::test_loop_local_bound_without_bounds_proof_is_not_speculated`.
- Pinned by: `test/test_zero_dim_index_subscripts.py::
  test_a_negative_symbolic_int_index_counts_from_the_end` (the select's
  text, which keeps an index below `-size` as it is; no test runs an index
  outside its dim). The test of `bounds[1]` above binds a kernel with a
  literal past its dim.

## load-through-scalars-is-rank-0

- Area: Triton backend, pointer lowering. An unmasked load or atomic
  return value through only scalars, `None`s and one-element slices, its
  rank-reading consumers, and one-element `bool` mask blocks.
- What is wrong: such a load is typed with its dims of one element, and in
  Triton's code it is a scalar: no entry of the subscript gives the offset
  a shape (a masked load gets a block shaped zero for it). A consumer whose
  code subscripts the value by the rank its type has fails when Triton
  compiles the kernel: "too many indices for tensor of rank 0".

  ```python
  for tile_m, tile_n in hl.tile([8, 4]):
      out[tile_m, tile_n] = w[tile_m, tile_n] + x[3, None]
  ```

  Compiled natively on a B200, a table of five such load forms and their
  scalar twins, 68 consumers and seven configs (3,689 cells): 348 cells
  raise that error, among them a binary operand, both operands of
  `hl.atomic_cas` and a read-modify-write at two tiles, and the mask of
  an `hl.load` and of an `hl.store` of a stack tensor. On origin/main 268
  raise it, and 80, masked stores to a stack tensor, are refused when the
  kernel is rendered. No cell was found wrong: 1,743 have the outputs of
  the statement they were compared with (the scalar twin, `x[3]` for
  `x[3, None]`; for a stack tensor's mask the unmasked statement), and
  1,104 compile with nothing to compare (a twin itself, a plain
  statement, a twin that fails). CuTe's code does not take this path: it
  stores the example above as eager does at blocks of [8, 4], [2, 2] and
  [1, 1] (its code run thread by thread on the CPU).

  The value of an atomic through such a subscript is a scalar the same
  way and fails in the same consumers (`w[tile_m, tile_n] + old` with
  `old = hl.atomic_max(rows, [3, slice(None)], -1.0)` on an 8 x 1
  tensor); `hl.atomic_cas` gives its pointer the region's dims, and its
  value has them. A subscript and an `unsqueeze` that the kernel writes
  are no such consumers (`old[None, :]`, `x[3, None].unsqueeze(0)`):
  they take the scalar and give a block of the result's dims
  (`TileStrategyDispatch.one_element_block`). The counts above are from
  before that; their table was not compiled again. A second table, on a
  B200 with those two: nine values of one element (five scalars of one
  dim, among them an atomic's value and a `keepdim` sum of a 1-D tile,
  which is a scalar as well; two scalars of two dims; an `hl.full`
  block of each rank), 45 consumers and `flatten_loops` on and off, 732
  cells, each compared with reference mode. 267 fail in Triton's
  compilation (353 on origin/main), 435 have reference mode's result,
  and Helion refuses 30 (an integer subscript of a value, a value of one
  dim stored to two tiles). The scalars fail as a pointwise operand of
  fewer dims than the result, in `expand` to another rank and as an
  operand of `hl.atomic_cas` at tiles (the error above), in `view` and
  in a sum, a mean, an `amax` and a `squeeze` along one of two dims
  ("'dtype' object has no attribute 'numel'"), in a `cumsum` and in
  `torch.stack` behind the value's dim ("invalid axis"), in `sort` and
  `topk` ("list index out of range") and in `permute`; outside the
  table, as an index tensor (`table[ids[3, None], tile]`, the error
  above). A block of the value's dims, which the subscript gives and
  `hl.full` builds, is one dim too many beside tiles that
  `flatten_loops` made one, as a pointwise operand, a stored value and
  a mask ("Expected pointer argument to have shape ..."):
  `w[tile_m, tile_n] + x[3, None][None, :]` compiles at blocks of
  [4, 4] and fails with the two tiles flattened, as
  `w[tile_m, tile_n] + hl.full([1, 1], 2.0)` does on origin/main. So
  does such a block as an index tensor under a subscript: with
  `row = hl.full([1, 1], 0, dtype=torch.int64) + ids[3]`,
  `table[row, cols[tile_m, tile_n], :]` compiles at blocks of [4, 4]
  and fails with the tiles flattened.

  Two consumers give a wrong result without an error. They take the
  result's rank from their operands as the code holds them, so a scalar
  that is typed with the leading dims loses them, and an op along such
  a dim runs along the next one. On a B200, on origin/main as here,
  with `x` of 1 to 8 and tiles of four:

  ```python
  kept = torch.where(x[tile] > 0, x[tile], x[1, None, None] * 0)
  out[tile] = torch.cumsum(kept, 0)
  ```

  `kept` is typed `[1, 4]` and is `[4]` in the code: the cumsum along
  dim 0 gives 1, 3, 6, 10 and 5, 11, 18, 26 where eager gives 1 to 8.
  With an `hl.full([1, 1], 0.0)` block in the scalar's place the result
  is eager's. `hl.join(x[1, None], x[2, None])` is typed `[1, 2]` and
  is `[2]` in the code: `torch.cumsum` of it along dim 0, summed over
  that dim and stored, gives `x[1]` and `x[1] + x[2]` where eager gives
  `x[1]` and `x[2]`.

  The operands of one element. An assignment in eager drops the leading
  dims of one element that a value has beyond its target's, and a mask
  broadcasts the same way; Triton refuses an operand of more dims than
  its pointer. An operand with a dim of more than one element (the value
  of a store or of an atomic, either operand of `hl.atomic_cas`, a `bool`
  mask) is a block in the code. Its leading dims of one element are
  dropped where the dims that stay are the region's as they are typed
  (each one element, the same tile's block, or as many elements of a dim
  that no tile gives: `out[tile] = x[tile][None, :]`), and it gets one
  dim of one element for the tiles that `flatten_loops` made one. Any
  other operand with such dims ahead (a tile's block over a whole dim,
  another tile's block, a range's elements at a tile's dim) keeps its
  typed dims and Triton's error at every block size, as on upstream
  main. Where an index tensor of two dims or more, but fewer than the
  region's, stands apart from the subscript's other index tensors, the
  pointer has more dims than the region and no operand's dims are
  dropped: an operand keeps the dims it is written with. A value of a
  store or an atomic add, or a mask, of more dims than the pointer is
  Triton's rank error, and one of the pointer's rank broadcasts as on
  upstream main; `hl.atomic_cas` broadcasts its operands to the region's
  shape, so an operand of the pointer's rank is Triton's rank error
  there, as on upstream main. An index tensor that makes up the whole
  region (`out[z, 2, x]` with `x` of two dims) is not laid along one
  dim, and the rule above drops an operand's leading dims there. An
  operand of one element is passed as it is, and a `bool` mask
  of one element that `hl.full` builds is a block:

  ```python
  for tile in hl.tile(out.size(0)):
      mask = hl.full([1, 1], True, dtype=torch.bool)
      hl.store(out, [tile], x[tile], extra_mask=mask)
  ```

  fails in Triton's compilation ("Expected pointer argument to have shape
  ..."), and so does such a mask of `[1]` or of `[1, 1]` at a load and a
  store of a stack tensor, and at a scalar pointer ("Mask argument cannot
  be block type if pointer argument is not a block"): of a table of 3,778
  cells compiled natively on a B200, 67 end in these two errors (55 and
  12), each with a mask that `hl.full` builds. On origin/main 43 of them
  raise the same errors, and 24, masked stores to a stack tensor, are
  refused when the kernel is rendered. None of the 67 has a result.
  CuTe's code stores through the mask above, and loads through it, as
  eager does at blocks of 8, 2 and 1 (its code run thread by thread on
  the CPU).
- Since: on `main` when this entry was added.
- Why deferred: giving the load a block, and separately reshaping in
  each consumer, were both built and reviewed three times. Each failed
  kernels that compile on origin/main, mostly under `flatten_loops`,
  because the typed dims do not say what the code holds.
- Pinned by: none.

## and-or-of-symbolic-numbers-in-device-code

- Area: `_and` / `_or` of `helion/language/_tracing_ops.py` in device
  code between two symbolic numbers (int or float arguments), on every
  backend.
- What is wrong: Python's `a or b` is `a` when `a` is true and `b`
  otherwise, and `a and b` the reverse: one of the operands, not a bool. No
  backend generates a select between two device values for it, which is
  why the value of a symbolic number beside a true literal (`n or 1`) is
  refused; a test of its truth (`if n and 2:`) needs no select and
  compiles. Two symbolic numbers are typed as a number, traced with a bool
  as their fake value and printed as Python's own `n or m`:

  ```python
  for tile in hl.tile(out.size(0)):
      out[tile] = x[tile] + (n or m)
  ```

  Measured with `out` and `x` of six float32 and the int arguments
  `(n, m)` = (5, 7) and (0, 7), float arguments for `a` and `b`, against
  Python's values:
  - Triton, compiled on a B200: `n or m`, `n and m`, `a or b`, `a and b`
    and `not (n and m)` raise `triton.compiler.errors.CompilationError`
    (`Cannot bitcast data-type of size 32 to data-type of size 1`). The
    same code is right on Triton's CPU interpreter, which runs Python's
    `or` on Python numbers and so does not show the failure.
  - Pallas, interpret mode: `n or m` raises
    `jax.errors.TracerBoolConversionError` (Python's own `or` asks a traced
    number for its truth). `n and m` is refused: its code would be `&`,
    which is Python's `and` for two bools only.
  - CuTe: right, compiled on the B200.
  - Metal: the kernels compile to code; it was not run.
  - On every backend `(n and m) > 1` and `(n or m) + 1` raise
    `helion.exc.InternalError` when the kernel is bound (`TypeError: '>' not
    supported between instances of 'SymBool' and 'int'`, and
    `GuardOnDataDependentSymNode`): the fake value is a bool where the type
    is an int. `a = n and m` ahead of an `if` whose body reads `a` raises
    `InductorLoweringError` (`no origin` for the fake's symbol; measured
    under Pallas).
  - The sign of a zero: `a or 0.0` is `a` and `a and 0.0` is 0.0 for every
    `a`, and for `a = -0.0` Python's values are 0.0 and -0.0 (Triton's code
    on its CPU interpreter, with `x` of -0.0).
- Since: on `main` when this entry was added.
- Why deferred: the fakes need a number-typed symbol and each backend a
  select for numbers, while every bool `and` / `or` keeps its code.
  Pallas's `_is_symbolic_bool` relies on today's refusals, so the fake
  must change first, and results need a GPU, TPU and Metal device.
- Pinned by: none. `test/test_and_or_of_numbers.py` and
  `test/test_pallas.py` (`test_and_of_two_numbers_is_refused`) hold the
  refusals that stand in front of it, and
  `test_or_of_numbers_is_not_handed_on_as_a_bool` the refusals that
  Pallas's `or` of two bools relies on.

## view-of-a-slice-in-the-order-of-its-lanes

- Area: Triton, a kernel with a view that splits or merges dims where a full
  slice stands behind the first of them, a tile is neither the first dim of
  both shapes nor the last dim of both, one of them has a part of it that is
  no half, quarter and so on (`tile.block_size // 3`), or that have more
  than 128 lanes together. All views of such a kernel, and of every kernel
  on TileIR.
- What is wrong: Triton holds a dim in a power of two of lanes, and the
  view keeps the order of the lanes, not that of the elements:

  ```python
  for tile in hl.tile(x.size(0), block_size=4):
      a = x[tile, :]  # 12 columns
      rows = torch.stack([a, y[tile, :]], 2).reshape(tile, 2, a.size(1))
      out[tile] = rows.amax(2).sum(1)
  ```

  With zeros but for a 1 in column 6 of `x`, `out` is 0 at the default
  config, eager's is 1. Sixteen columns fill their lanes, but in chunks a
  row holds elements of the other: with 0 to 15 in `x` and 16 to 31 in `y`,
  `reduction_loops=[8]` gives 58, eager 54. 75 pairs of a 1 and a 0,
  viewed as `[tile, 2, 75]`, 2 x 128 lanes, have the sums 64 and 11,
  eager's are 38 and 37 (H100, main 433d97cfd). With six columns of which
  only the last holds a 1, `[tile, 6]` viewed as `[3, 2 * tile.block_size]`,
  `amax(0)`, then as `[2, tile]`, `sum(0)`, gives 0, 1, 0, 0 for the rows
  of a tile, eager 0, 2, 0, 2 (Triton's CPU interpreter, same commit).
- Since: present on `main` when listed.
- Why deferred: literal dims are split into single lanes and joined in the
  other order. By hand on an H100, 128 lanes of 1,024 rows took 1.8 s to
  compile that way and 2.5 s in the old order, and of 8,192 rows 59 s and
  56 s. The lanes of a slice are too many for that, or not known before
  the launch. Its elements would have to be gathered through shared
  memory, which a long row does not fit into, and its loop would have to
  load what the view holds, not the slice. A tile between the dims, or one
  that changes ends, would have to be split, too. One view in the other
  order alone would be worse: `rows` viewed back as `[tile, a.size(1), 2]`
  is right on `main`, as neither view moves an element. TileIR keeps its
  code because nothing has run the splits there yet.
- Pinned by: `test_all_views_of_a_kernel_or_none_put_the_elements_in_order`
  in `test/test_triton_view_order.py`.

## view-in-root-loops-that-wait-for-each-other

- Area: Triton, a kernel with a view that splits or merges literal dims
  where a root loop reads what another one wrote, or with `hl.barrier()`, a
  remote barrier or a remote copy that waits for what it receives.
- What is wrong: Triton holds six elements in eight lanes and `[2, 3]` in
  2 x 4, and all views of such a kernel keep the order of the lanes:

  ```python
  for tile in hl.tile(x.size(0), block_size=4):
      twice[tile, :] = x[tile, :] * 2
  for tile in hl.tile(x.size(0), block_size=4):
      rows = twice[tile, hl.arange(6)].reshape(tile, 2, 3)
      out[tile] = rows.amax(2).sum(1)
  ```

  With ones in columns 0 and 3 of `x` and zeros elsewhere, `out` is 2,
  eager's is 4, also with `hl.barrier()` between the loops (H100, default
  config, main 433d97cfd). The view is right in root loops that do not wait.
- Since: present on `main` when listed.
- Why deferred: such a launch needs all of its programs on the GPU at once,
  and the splits that put the elements in order take registers. With them, 1
  of 410 configs of random kernels that are right on `main` was refused, as
  2,432 programs did not fit (GB300, `cross_loop_pipeline`; its partial sums
  are cast to int32). Whether they fit is known only after the kernel is
  compiled. Against that, 404 configs that are wrong or fail on `main` were
  right.
- Pinned by: `test_a_view_in_a_root_loop_that_waits_keeps_its_lanes` in
  `test/test_views.py` and `test_root_loops_that_wait_keep_the_order_of_the_lanes`
  in `test/test_triton_view_order.py`.

## sums-of-a-split-row-times-an-infinite-factor

- Area: Triton, rows that a view splits or merges and that are only added
  up, with a factor or a divisor from a tensor or an argument between the
  sums: `(rows.sum(2) * w[tile][:, None]).sum(1)`.
- What is wrong: the view keeps the order of the lanes there on purpose, so
  the partial sums are of other rows than in eager. All together they are
  the same, but not where a product between the sums is infinite. With six
  rows as `[tile, 2, 3]`, times inf or over 0:

  | Rows | Partial sums | Result | Eager |
  |---|---|---|---|
  | 1, 0, 0, 1, 0, 0 | 2 and 0 | NaN | 1 and 1: inf |
  | 3, 0, 0, -1, 1, 0 | 2 and 1 | inf | 3 and 0: NaN |

  Finite values can overflow in the same way: rows `a, a, 0, 2a, -4a, 0`
  times `a = 2**63` give NaN, eager's is 0 (Triton's CPU interpreter, main
  433d97cfd).
- Since: present on `main` when listed.
- Why deferred: what the tensor holds is not known, and kernels whose
  products between the sums are finite are right as they are. With the
  splits that put the elements in order, those with a factor per row ran at
  0.65x to 1.63x (H100).
- Pinned by: none.

## symbolic-bool-number-taken-at-a-hint

- Area: scalar tracing, every backend. A Python conversion of a symbolic
  bool that compares a block size, an int kernel argument or, without
  static shapes, a size.
- What is wrong: `int(b)`, `bool(b)`, `b + 1`, `sum`, `in` and tuple `==`
  run on the symbol's hint, and the code holds the result as a constant.
  `out[tile] = x[tile] + ((tile.block_size > 64) + 1)` over 1024 float32
  elements adds 1 at every block size, wrong at 256 and 1024 (Triton's CPU
  interpreter, pallas-interpret, CuTe code on a CPU thread model). With
  `n: int`, `(n > 5) + 1` bound at 9 still adds 2 in a later call at 3
  under pallas-interpret, and so does `x.size(0) > 64` with
  `static_shapes=False`. On Triton no GPU call was made. The bound code
  is wrong the same way in the CPU interpreter.
- Since: on `main` when this entry was added.
- Why deferred: the number is made in the trace, before any backend. A
  refusal rejects kernels that are right today, `torch.sym_ite` changes
  generated code and misses `int()`, and `env.specialized_vars` changes
  compile counts.
- Pinned by: `test/test_loop_symbol_bool.py::test_a_bool_of_no_loop_symbol_is_not_refused`
  holds that conversions of a bool of an argument, of a size and of a
  block size bind; none for the numbers.

## symbolic-bool-value-takes-float-comparisons-as-complementary

- Area: scalar tracing, every backend. A symbolic bool that compares a
  float and is negated or combined with its opposite comparison.
- What is wrong: sympy takes `a > 5.0` and `a <= 5.0` as each other's
  negation, but a NaN makes both false. With `a = NaN` in a tile loop,
  `x[tile] + (not (a <= 5.0))` beside `x[tile] + (a > 5.0)` adds 0 where
  Python adds 1. `(a > 5.0) ^ True` and `torch.sym_not(a > 5.0)` also add
  0 for 1, and `(a > 5.0) | (a <= 5.0)` adds 1 for 0. Measured in Triton's
  CPU interpreter and under pallas-interpret. CuTe was not run. Every
  other float is right. A `while` test and `NumericType.known_equal` are
  affected by code reading only.
- Since: on `main` when this entry was added.
- Why deferred: the value is built in many places (`_not`, `_and`, `_or`,
  `_eval_unary_impl`, `_eval_binary_op`, `_bool_op`, called functions). An
  `Eq(b, False)` predicate fixed only Python's `not` forms. A full fix
  redesigns how device code reads a symbolic bool and changes generated
  code.
- Pinned by: none.

## lower-rank-operand-placed-at-the-first-dim-of-its-size

- Area: placement of a lower-rank pointwise operand
  (`TileStrategyDispatch.broadcast_expand_dims` and four copies of its
  rule). Measured on Triton's CPU interpreter and under pallas-interpret.
- What is wrong: a literal dim's block is found by its size, so where two
  result dims share a size, an operand that broadcasting aligns with the
  last is placed at the first.

  ```python
  for tile in hl.tile(out.size(0)):
      values = (hl.arange(4).unsqueeze(1) * 10 + hl.arange(4)).float()
      out[tile] = values.mean(1).sum() + tile.index * 0
  ```

  Triton's code has `iota[:, None]` where `[None, :]` belongs. The kernel
  gives 16.5 where eager PyTorch gives 66, on both backends. With 3 x 3,
  `var` and `std` fail on Triton with `ShapeMismatch` between `[3, 3]` and
  `[4, 1]`, an accident of padding and no placement check. A 4 x 3 x 4
  value's variance along the last dim is 0 for 20 on Triton and 87525.4
  under pallas-interpret. Operands written with the result's rank are
  right.
- Since: on `main` when this entry was added.
- Why deferred: five places must agree and every backend reads the rule.
  Placing the operand as typed turns a `helion.experimental.backward`
  gradient wrong and breaks a `pallas_pre_broadcast=True` kernel, because
  two passes drop a `None` first.
- Pinned by: `test/test_padded_range_variance.py::test_a_value_with_two_dims_of_one_size_keeps_its_padded_buffer`
  (the `ShapeMismatch` of the variance of 3 x 3).

## padded-extra-buffer-of-a-value-with-two-dims-of-one-size

- Area: `inductor_lowering.create_extra_node`, the fake value of a
  lowering's extra buffer (`mean`, `var`, `std`, `var_mean`), on every
  backend but Pallas, except in CuTe's computed fragments, which take the
  sizes of Inductor's buffer. Measured on Triton's CPU interpreter.
- What is wrong: where the buffer or a value it is computed from has a
  literal size above one at two dims (`sizes_tell_dims_apart`), or a
  `while` loop stands below it, the padded factories make the fake value.
  A fully concrete shape is rounded up to powers of two, `_mask_to` finds
  no block for a dim that is no power of two, and the padding lanes join
  the reduction.

  ```python
  for tile in hl.tile(out.size(0)):
      values = (
          hl.arange(4).unsqueeze(1).unsqueeze(2) * 100
          + hl.arange(4).unsqueeze(0).unsqueeze(2) * 10
          + hl.arange(3)
      ).float()
      out[tile] = values.var(2).sum(1).sum(0) + tile.index * 0
  ```

  This gives 48 where eager PyTorch gives 16, because the fourth lane of
  the dim of three joins the sum of squared deviations. Values whose
  sizes all differ are right.
- Since: on `main` when this entry was added.
- Why deferred: sizes cannot tell this value from one hit by
  `lower-rank-operand-placed-at-the-first-dim-of-its-size`, where the
  padded size can be what stops a wrong result. That placement has to be
  corrected first.
- Pinned by: none (`test/test_padded_range_variance.py::test_sizes_tell_dims_apart`
  holds which shapes keep the padded value;
  `test/test_cute_fragment_reduced_rows.py::test_the_squared_deviations_of_twelve_lanes`
  holds the computed fragment, which is right).

## epilogue-split-through-a-view-that-regroups-the-tile

- Area: epilogue subtiling tile split (`_trace_pointwise_chain`,
  `_clone_pointwise_piece`), under a config that names `epilogue_subtile`.
- What is wrong: the chain ahead of a store takes every `aten` op, views
  included, and the split runs each op on halves of the tile with the
  op's own arguments. A view that keeps the split dim but regroups the
  tile's elements cannot run on a half.

  ```python
  for tile_m, tile_n in hl.tile([x.size(0), x.size(1)]):
      tile = x[tile_m, tile_n]
      out[tile_m, tile_n] = tile.transpose(0, 1).reshape(tile_m, tile_n) * 2.0
  ```

  With a 64 x 64 input and `block_sizes=[64, 64], epilogue_subtile=2` on
  Triton (a B200), the split code fails to compile with `ShapeMismatch`
  between kernel operands. Without the option the kernel is right. A
  search draws the option only for contractions of 1,024 elements or
  more.
- Since: on `main` when this entry was added.
- Why deferred: other views split right (same-dim reshape, permute alone,
  new axis with its removal, 0 of 4,096 elements wrong). A rule that
  spares them must say per op which arguments a piece changes, and needs
  a census and device runs.
- Pinned by: none.

## epilogue-slice-split-beside-a-second-operand-or-a-reduction

- Area: epilogue subtiling slice split
  (`_find_static_slice_split_candidate`, `_rewrite_chain`), Triton configs
  with `epilogue_subtile` and `indexing="tensor_descriptor"`.
- What is wrong: the split halves the chain's head along the dim under
  the full slice and leaves other arguments whole. Three kinds of chain
  are offered it and fail before anything is stored. Without the option
  they are right. First, the head read by a product's second argument.

  ```python
  for tile_m in hl.tile(x.size(0), block_size=16):
      v = x[tile_m, :]
      out[tile_m, :] = torch.sigmoid(v) * v
  ```

  With 64 x 32 tensors and `epilogue_subtile=2` this raises
  `ShapeMismatch` between `[u0, 16]` and `[u0, (u1//2)]` at render.
  Second, an outside operand behind a reduction or view fails the same
  way. Third, a reduction ahead of the slice.

  ```python
  for tile_n in hl.tile(x3.size(2), block_size=16):
      out[:, tile_n] = x3[:, :, tile_n].sum(0)
  ```

  With `x3` of 8 x 64 x 16 this raises `ValueError` from `reshape()` in
  Triton's shape check, measured in Triton's CPU interpreter. With pointer
  indexing it is right on a B200.
- Since: on `main` when this entry was added.
- Why deferred: a check that follows the slice dim through each op was
  measured and left out. It removed the split from 65 more Triton and 124
  more CuTe candidates, including correct chains, and broke one kernel through
  the
  tile split.
- Pinned by: none.

## cute-free-range-matched-to-a-tile-by-size

- Area: CuTe placement of a free `hl.arange` without a dedicated lane.
- What is wrong: `_cute_iota_expr` matches by size or divisibility.
  An unrelated tile or slice then shares the range's coordinate, so
  writes land on a diagonal. The following results come from running
  rendered code thread by thread on CPU at a2f18c2d0.

  ```python
  for tile in hl.tile(src.size(0)):
      value = src[tile, 0][:, None].expand(tile.block_size, 4)
      hl.store(out, [idx[tile], 1, hl.arange(4)], value)
  ```

  With 16 rows, 48 of 64 writes are wrong for blocks of 4, 8 or 16.
  Blocks of 1 or 2 and a full slice in place of the range work.

  ```python
  for tile in hl.tile(m):
      index = rows[tile]
      fill = hl.full([tile], 3.0, dtype=w.dtype)
      value = fill[:, None].expand(index.size(0), 4)
      hl.store(out, [index, tile.index, hl.arange(4)], value)
  ```

  For 10 rows and the same three failing block sizes, 108, 204 and 300
  elements differ from a loop over the tile.

  ```python
  for tile in hl.tile(m):
      index = rows[tile]
      fill = hl.full([tile], 3.0, dtype=data.dtype)
      value = fill[:, None, None].expand(index.size(0), 3, 1)
      hl.store(out, [index, tile.index, slice(None), hl.arange(3)], value)
  ```

  With a three-element slice and a three-element range, even a block of
  1 misses 66 of 2,178 elements on the 11 × 22 × 3 × 3 output.

  ```python
  hl.store(out, [idx[tile], tile.begin, hl.arange(4)], value)
  ```

  Using `tile.begin` or `tile.id` in the first store also misplaces the
  range at blocks of 4, 8 or 16.
- Since: on `main` when this entry was added.
- Why deferred: Size cannot establish whether a range runs along the
  block or across it. Extending `FreeArangeLanes` to follow each value
  dimension changes thread placement in working kernels too.
- Pinned by: none.

## cute-range-takes-the-bound-of-another-branch

- Area: CuTe backend, loads and stores along a free `hl.arange`
  (`cute/emitters/memory_access.py`, the lookup in `synthetic_arange_axes`).
- What is wrong: ranges in two branches share a thread axis, and the launch
  gives it the threads of the longer one. An access asks whether its thread is
  inside its range, but takes the first range that was lowered for this
  dimension and size of the tensor, whatever its length. With `x` of 32 x 32,
  `a` and `b` of 8 x 32 and `total` of 8:

  ```python
  for i in hl.grid(8):
      total[i] = (x[i, hl.arange(32)] * 2).sum(-1)
      if i < 4:
          c = hl.arange(4)
          a[i, c] = x[i, c] + 1
      else:
          d = hl.arange(8)
          b[i, d] = x[i, d] + 1
  ```

  At the default config both stores ask for `thread_idx()[1] < 4`, and 16
  elements of `b` keep their old value. Ranges of 2 and 4 elements lose 8, those
  of 8 and 16 lose 32, and with 8 and 4 the second store writes 16 elements too
  many. All were wrong in 20 of 20 launches on a B200, with static and dynamic
  shapes. Without the sum they are right, and so are ranges of 4 and 32.

  The loads of a sum in a later phase can get such a bound, too. Then the
  threads past it add zeros, and store that to the place of the sum. In
  `_sums_whose_loads_test_the_other_axis` of
  `test/test_cute_launch_thread_coverage.py`, half of the threads do so if its
  first loop has `hl.arange(2)` and `hl.arange(4)` in two branches instead of
  `columns`. Which store comes last decides. That sum was right in 40 of 40
  launches on a B200, while the store of the longer range lost 16 elements in
  each.
- Since: on `main` when this entry was added.
- Why deferred: the repair changes the code of programs that work. An access
  has to find its ranges from its index backwards, through tables, branches and
  loops. A draft of that changes the code of one in seven configs of random
  kernels, so it needs measurements of its own.
- Pinned by: none.

## cute-free-ranges-met-through-a-value-on-two-thread-axes

- Area: CuTe backend, thread axis of free `hl.arange` nodes outside the
  lane model (`_cute_iota_expr`, `_cute_free_arange_axis_expr`), at
  block sizes where a free range gets an axis of its own.
- What is wrong: A free range gets its axis by the key of its first use
  as an index (`cute_free_arange_indexed_dim_key`). Two ranges that must
  share one coordinate do so only when those keys happen to be equal.

  ```python
  for tile in hl.tile(data.size(0)):
      rows = hl.arange(8).unsqueeze(1)
      cols = hl.arange(4)
      shifted_rows = rows + hl.load(offsets, [hl.arange(4)])
      value = hl.load(data, [tile, shifted_rows, cols])
      hl.store(out, [tile, slice(None), cols], value)
  ```

  With `data` 10 x 9 x 4 and `out` 10 x 8 x 4, the two ranges render as
  `thread_idx()[2]` and `thread_idx()[1]`, and 160 of 320 elements
  differ from eager at blocks of 1 and 2. A stored value loaded through
  another range fails alike when a loop carries it.

  ```python
  for row in hl.tile(x.size(0)):
      acc = hl.zeros([3], dtype=x.dtype)
      for _ in hl.grid(2):
          acc = acc + src[hl.arange(3)]
      out3[hl.arange(3), row] = acc[:, None] + x[row, 0][None, :]
  ```

  With `x` 6 x 4, the load's range renders at `thread_idx()[1]` and the
  store's at `thread_idx()[2]`, and 12 of 18 elements differ from eager
  at the default config and at blocks of 1, 2, 4 and 8.
  `_loaded_row_beside_a_view` at a block of 1 differs in 30 of 800
  elements. All three are CPU renders run thread by thread, not run on
  a device.
- Since: on `main` when this entry was added.
- Why deferred: Each range's coordinate is decided when it is lowered
  and recorded nowhere, so a refusal cannot tell these kernels from
  their right twins. The fix plans the placement of all free ranges of
  a kernel before any is emitted, which changes axes in kernels that
  compile today.
- Pinned by: `test/test_cute_paired_free_ranges.py::
  test_a_range_that_reaches_the_index_through_a_value_is_no_partner`
  and `test_an_index_that_varies_with_the_same_range_is_no_partner`
  hold the right twins of the first kernel, and
  `test_ranges_that_meet_through_a_value_joined_with_a_fill_share_an_axis`
  those of the loop-carried one. `test/test_cute_repeated_block_ids.py::
  test_a_broadcast_store_of_loaded_columns_outside_the_lane_model_is_refused`
  pins the refusal of `_loaded_row_beside_a_view` above a block of one
  element. The first kernel, the loop-carried one and the block of 1
  are pinned by none.

## cute-row-at-an-index-of-static-size-without-its-mask

- Area: CuTe loads and stores of a row at an index tensor in which the row's
  dim has a static size, with sums and means of the loaded row, and of what is
  0 where the load is (`v * 2`, `v - w`, `v * w`). Such an index has an
  `hl.arange` that broadcasts, `view` or `unsqueeze` of one, `hl.full([i, 6], 2)`
  of a tile `i` and fewer than 16 columns, or one address that `expand` spreads
  over the row. (A shape of numbers alone is padded as a whole:
  `padded-static-extent-typed-as-its-lane-count`.) A range in an index of one
  dim is affected where a sum in chunks (`reduction_loops`) stands behind the
  loop that loads the row. The default config and searched ones. The code of the
  staged schedules (`resident_reductions.py`) runs no lane past a row and is
  right, but a config that names one gets the ordinary code where the row has one
  element a thread.
- What is wrong: A row can run on more lanes than it has elements. The sum
  leaves its own mask out, because a load gives 0 in the lanes past the row.
  But the load finds the row's mask by the sizes in its index
  (`_cute_combined_mask`, `helion/_compiler/cute/emitters/memory_access.py`):
  a slice has the size of the sum's block, a static size is only a number, and
  a range is looked for behind an index of one dim (`cute_arange_index_source`).
  So these lanes load what lies at their address, and the sum adds it.

  ```python
  for i in hl.tile(7):
      out[i] = x[hl.arange(48) + 64 * i.index[:, None]].sum(-1)
  ```

  With 448 values `x` = 1, 2, 3, ... the first sum is 2080 for 1176 on a GB300
  (`main` 18fd45b6e, default config). It is right with `hl.arange(48)[None, :]`,
  whose dim gets the size of the block, with `.amax(-1)`, and on Triton. The
  address is checked at its upper end only: where the range is subtracted, the
  lanes past it can read in front of `x`.

  A store takes the mask of the first block of that length that has one and that
  no dim before has taken. If the range's dim comes ahead of a tile's as long,
  whose last part is not full, that is the tile's mask, and the lanes past the row
  store too:

  ```python
  at = splits * rows * hl.arange(34).unsqueeze(1).unsqueeze(2) + row
  flat[at] = t.permute(2, 0, 1)  # t is [s, r, 34], row [1, s, r]
  ```

  With 34 splits, 4 of them a tile, and rows on 64 threads, 3,060 elements behind
  `flat` were written on a GB300 (`main` d8314c0eb). The `hl.full` and the sum in
  chunks were run on a CPU model of the threads only.

  In the ordinary schedule, where a thread holds several columns of a row, a
  column sum beside sums that depend on each other is refused if a load, store or
  atomic of the kernel has an index tensor with a dim of static size other than 1
  (`_indexes_by_a_static_size`, `helion/_compiler/cute/lane_loops/split.py`). So is
  every loop of such a kernel that gets through the split of a lane loop only because
  `torch.fmax` and `torch.fmin` of FP32 and the exact GELU are pure
  (`CuteRegeneration.run`, `helion/_compiler/cute/kernel_generators.py`). With
  `torch.maximum` in their place it compiles, and its sum can be wrong.
- Since: present on `main` when listed.
- Why deferred: A mask by the size alone is not enough. It has to hold for the
  lanes of a rolled sum, whose loop is not open at the load. An index of one
  address for all lanes takes none, so that a value that is the same in every
  thread stays so, and its sum has to keep a mask of its own instead. And a
  range has to be followed through views and loads. That changes the generated
  code of loads that are right today, whose times have to be measured.
- Pinned by: none. `test_dependent_sums_decline_an_index_of_static_size` in
  `test/test_cute_lane_carry_nest.py` and `test/test_cute_doubted_helpers.py` hold the
  refusals.

## one-tiles-index-tensor-at-two-dims-indexes-by-block

- Area: One tile's index tensor at two dims of a subscript
  (`x3[1, c, c]`) in a load, assignment, `hl.store` or atomic. Triton
  at every block size, CuTe at a block of 1, reference mode with a
  fixed block size below the tile's extent.
- What is wrong: The statement on whole tensors reaches the 36 elements
  `(c[i], c[j])` of six columns, but the code indexes each block against
  itself.

  ```python
  for tile in hl.tile(cols.size(0)):
      c = cols[tile]
      hl.atomic_add(out, [1, c, c], 1.0)
  ```

  With `out` of 3 x 6 x 6 zeros, Triton's code in its CPU interpreter
  adds to 6 elements at a block of 1, 12 at 2, 20 at 4 and all 36 at 8.
  Reference mode gives 12 with `block_size=2`. The default covers this tile.
  With a sized reduction, `TritonReductionHeuristic` can seed a smaller block
  on sm90 and sm100. For `dst[c, c, :] = y[c, c, :] * 2` on two columns beside
  rows of 9000, TileIR on B200 writes two of four pairs at its default block
  of 1. CuTe assignment and `hl.store` write 6 elements at block size 1 and
  refuse larger blocks. CuTe refuses the atomic at every block size. Pallas
  and Metal refuse by name.
- Since: on `main` when this entry was added.
- Why deferred: A refusal at bind time would also take the configs whose
  block holds the tile, the default among them, where the code is right.
  The check belongs in each backend's lowering per config, a redesign on
  four backends.
- Pinned by: the seed's block where it holds the tile, in
  `test/test_autotuner_heuristics.py::TestTritonReductionHeuristic::test_tile_index_at_two_dims_keeps_its_block`,
  and the result of that kernel at the autotune-off default where the
  reduction seed is that default, in
  `::test_tile_index_at_two_dims_reaches_every_pair_at_the_default`. The
  first test also holds five seeds that split a tile: 128 for 256 columns
  with dynamic shapes, 1 for two columns beside a kept axis that cannot
  be whole, 1 for the first of two tiles in one grid, and 16 for 32 int8
  columns, once as the tile's own block and once as a block that the
  kernel derives. No test holds the elements that a split tile reaches.

## hl-reduce-other-outside-an-integer-inputs-dtype

- Area: Triton and reference mode, integer fill overflow and
  implicit range padding of any dtype in `hl.reduce`.
- What is wrong: On B200, `hl.reduce(add, x[t, :], dim=0, other=300)`
  on six uint8 rows in a tile of eight wraps 300 to 44 per padded
  row. Reference mode uses PyTorch fill conversion and rejects 300.
  For an ordinary partial tile, compiled code also folds the fill of
  each masked row. Reference mode only folds live rows, overwriting
  its initial fill. With six uint8 ones in eight lanes, fills -255
  and -1 give 8 and 4 in compiled sums and 6 in reference mode.
  With 1.5 the compiled sum adds 1 per masked lane.

  With `row = hl.load(x, [i, hl.arange(5)])`, the Triton interpreter
  includes three padding elements in `hl.reduce(add, row, dim=0,
  other=1.5)`. For rows of zeros and ones this gives 3 and 8 with
  int32 and 4.5 and 9.5 with float32. Reference mode has no such
  range padding and gives 0 and 5 in both cases.
- Since: Both range differences reproduced on `18fd45b6e`.
  PR #5255 extended masked fills to ranges and slots beyond k.
- Why deferred: Rejecting out-of-range fills at bind time would
  break previously accepted kernels. That compatibility decision
  remains open. Matching ordinary and implicit padding requires
  tracking the physical extent through views and arithmetic.
- Pinned by: `test_negative_byte_fills_on_gpu` covers the accepted
  negative integer conversions. No test requires overflow to wrap.

## compares-and-float-tests-of-fp8-tensors

- Area: The six compares and `torch.isnan`, `torch.isinf`,
  `torch.isfinite` of one-byte float tensors on the CuTe backend, and
  every `float8_e8m0fnu` kernel on the Triton backend.
- What is wrong: eager has `==`, `!=` and the three tests for each of the
  dtypes, and no ordered compare. It compares values: a NaN is unequal to
  itself, the two zeros are equal, and a number counts as the value of the
  dtype that it converts to (0.3 as 0.3125 for `float8_e4m3fn` and for
  `float8_e5m2`). Of a tensor that holds every byte value once, the
  elements for which each test is true, on the CPU and on a B200:

  ```
  dtype            isnan  isinf  isfinite
  float8_e4m3fn        2      0       254
  float8_e5m2          6      2       248
  float8_e8m0fnu       1      0       255
  ```

  The kernels are `out[tile, :] = torch.isnan(x[tile, :])` in
  `for tile in hl.tile(x.size(0)):`, the same with the other two tests,
  with a compare of two tensors (`x[tile, :] == y[tile, :]`) and with a
  compare of a tensor and a number (`x[tile, :] > 0.3`), on a B200 at
  origin/main a2f18c2d0 (CuTe DSL 4.8.1, Triton 3.9.0). For two tensors,
  `x` holds a byte value per row and `y` one per column: each of the
  65,536 pairs of bytes once. An element is wrong when it differs from the
  compare of the fp32 values of the bytes, which is eager's `==` and `!=`
  for all 65,536 pairs.

  On the CuTe backend, whose DSL compares two fp8 values by their bytes:

  1. Two `float8_e4m3fn` tensors: `==` and `!=` are wrong for 4 pairs
     (+0.0 and -0.0 are unequal, and each of the NaN bytes 0x7F and 0xFF
     is equal to itself), `<` and `>` for 48,768 pairs, `<=` and `>=` for
     48,770: the order of the bytes.
  2. A `float8_e4m3fn` tensor and a number: `x == 0.5` is False for the
     byte that is 0.5, and `x == 0.3` for the byte that is 0.3125 (1 wrong
     byte value of 256 each, `x != 0.3` likewise); `x > 0.3` and `0.3 < x`
     are wrong for 171 byte values of 256, `x <= 0` for 127.
  3. `torch.isnan` of a `float8_e4m3fn` tensor returns False for the two
     NaN bytes and `torch.isfinite` True for them: 2 wrong byte values of
     256 each. The code is `operator.ne(load, load)` and
     `operator.eq(load, load)`.
  4. `torch.isinf` of a `float8_e4m3fn` tensor does not compile: the DSL's
     "error[INTERNAL]: The compiler could not build valid IR for this
     code" (`cute.math.isinf(load)`).
  5. `float8_e5m2`: no compare of two tensors and none of the three tests
     compiles ("NVVM backend compilation failed"). A compare with a number
     compiles and takes the number as it is, not as the value of the dtype:
     `x == 0.3` is False for the byte that is 0.3125, where eager's is
     True (1 wrong byte value of 256, `x != 0.3` likewise). `x == 0.5` and
     `x <= 0` are right.
  6. None of the three tests of a `float8_e8m0fnu` tensor compiles ("NVVM
     backend compilation failed").

  On the Triton backend:

  7. No kernel with a `float8_e8m0fnu` tensor compiles:
     `KeyError: 'float8_e8m0fnu'`, for a compare and a test as for any
     other operation.

  On the Triton backend the six compares of two `float8_e4m3fn` or two
  `float8_e5m2` tensors are right for every pair of bytes, a compare of
  one with a number (0.3, 17, 1e9, 1e-9, an infinity, a NaN) and
  `torch.isnan`, `torch.isinf` and `torch.isfinite` of one for every byte
  value: the values are compared and tested in fp32, a number as the
  value of the dtype that eager converts it to.
- Since: on `main` when this entry was added.
- Why deferred: A fix converts fp8 operands to fp32 in every compare,
  which nine more modules of `helion/_compiler/cute/` write or match by
  name. It changes fp8 kernels that compile today and needs CuTe device
  runs. Neither NVVM nor Triton computes with `float8_e8m0fnu`.
- Pinned by: none.

## sign-of-zero-from-extrema-of-opposite-zeros

- Area: `torch.fmax` and `torch.fmin` on the Triton backend, and
  `torch.maximum`, `torch.minimum` and 16-bit `torch.fmax` and
  `torch.fmin` on the CuTe backend; there also float32 `torch.fmax` and
  `torch.fmin` as the combine function of `hl.reduce`.
- What is wrong: Of two zeros of opposite sign, eager on a B200 returns
  +0.0 as the larger and -0.0 as the smaller in either operand order.
  Eager on the CPU does not order them. The kernel is
  `out[tile, :] = torch.fmax(x[tile, :], y[tile, :])` and the same with
  the other three operations. Results for (x, y) = (+0, -0), (-0, +0),
  (+0, +0), (-0, -0) in this order, the kernels on a B200, are below.

  ```
                          fmax         fmin         maximum      minimum
  eager on a B200         +0 +0 +0 -0  -0 -0 +0 -0  +0 +0 +0 -0  -0 -0 +0 -0
  eager on the CPU        -0 +0 +0 -0  -0 +0 +0 -0  +0 -0 +0 -0  +0 -0 +0 -0
  Triton, float32         -0 +0 +0 -0  -0 +0 +0 -0  +0 +0 +0 -0  -0 -0 +0 -0
  Triton, float16         -0 +0 +0 -0  -0 +0 +0 -0  +0 +0 +0 -0  -0 -0 +0 -0
  Triton, bfloat16        -0 +0 +0 -0  -0 +0 +0 -0  +0 +0 +0 -0  -0 -0 +0 -0
  CuTe, float32           +0 +0 +0 -0  -0 -0 +0 -0  -0 +0 +0 -0  -0 +0 +0 -0
  CuTe, float16           -0 +0 +0 -0  -0 +0 +0 -0  -0 +0 +0 -0  -0 +0 +0 -0
  CuTe, bfloat16          -0 +0 +0 -0  -0 +0 +0 -0  -0 +0 +0 -0  -0 +0 +0 -0
  ```

  Each kernel row that differs from eager on a B200 differs in one pair
  of four and returns its second operand. Inductor's
  `where(isnan(y) | (y < x), x, y)` returns `y` for two zeros. The CuTe
  rows and Triton's float32 row are origin/main a2f18c2d0. The CuTe
  float32 row is the statement's. As the combine function of `hl.reduce`
  (`hl.reduce(torch.fmax, x[tile, :], dim=1)`) the two are Inductor's
  select and return their second operand: -0 +0 +0 -0 for the four pairs
  on a GB300, for `torch.fmax` and for `torch.fmin`. Over a longer row of
  zeros the result has the sign of the last zero that the last of the
  row's threads folded (read from the fold, not measured). A tile loop
  that folds each tile's such reduction into a carried value with the
  same call (`peak = torch.fmax(peak, hl.reduce(torch.fmax, x[tile_m,
  tile_n], dim=1))`) is no part of this gap: CuTe keeps it one element
  a trip, where the statement is the native call. Under `fast_math` it
  is folded with the select, by the user's opt-in (docs/backends.md).
- Since: on `main` when this entry was added.
- Why deferred: IEEE 754 leaves this zero to the implementation and
  eager's two devices differ, so the right answer is a decision first.
  A fix replaces the select in kernels that run today on both backends
  and needs device runs of both.
- Pinned by: the zero that the Triton kernel of float16 and of bfloat16
  returns, by
  `test/test_triton_narrow_floats.py::test_fmax_of_every_16_bit_value_and_each_special_value_equals_eager`;
  the other rows by none.

## reduction-over-a-tile-of-a-symbolic-fixed-block-size

- Area: Compiler, reductions lowered through Inductor under
  `static_shapes=False` with a PyTorch build that has
  pytorch/pytorch#203251, for a tile whose fixed block size is a symbol
  in a kernel that specializes the tiled length.
- What is wrong: The reduction is refused when the kernel is bound.

  ```python
  BLOCK = 4

  @helion.kernel(static_shapes=False)
  def kernel(x, y):
      hl.specialize(x.size(0))
      n = x.size(0)
      out = torch.zeros([(n + BLOCK - 1) // BLOCK], dtype=x.dtype, device=x.device)
      for tile in hl.tile(n, block_size=BLOCK):
          values = x[tile] + y[tile]
          out[tile.id] = torch.sum(values * values, dim=-1)
      return out
  ```

  The result is `ReductionOnNonTile: Reduction must be over a tile or
  reduction dimension, got u0`. Without the `hl.specialize` line, with a
  literal block size or with `static_shapes=True` the kernel compiles
  and equals eager. PyTorch 2.14.1 compiles every form.
  `test_deepseek_v3_tp_megakernels_compile` fails the same way on a B200
  with such a build. By code reading, not a bisect, `_constrain_unify`
  writes `shape_env.replacements` without advancing the version counter,
  so the tile's size reaches Inductor as the global's symbol.
- Since: on `main` when this entry was added, with such a PyTorch build.
- Why deferred: Three fixes were built and each broke another place that
  tells a tile by its block's symbol, among them a wrong `torch.mean`
  over a partial last tile. A fix changes the unifier with every reader
  of a block's resolved expression, judged under two PyTorch versions.
- Pinned by: none.

## cute-padded-value-reshaped-by-its-lanes

- Area: CuTe, a reshape or view of a value that the threads of a kernel
  compute (`helion/_compiler/cute/computed_fragment.py`), where one of the
  value's extents is no power of two.
- What is wrong: The value is held in the next power of two lanes. A
  reshape takes its live elements in order where the call names its sizes in
  the kernel's own body, or gives all elements one axis, and the live length
  of every axis is known (`ReshapeArguments`,
  `FragmentCompiler.compact_reshape`). Elsewhere it takes the lanes in
  order, padding included:

  1. A helper function makes the call: `def rows_of(v, width): return
     v.reshape(-1, width)`. Inside `for i in hl.grid(x.size(0)):`, with
     `x = torch.arange(72.).view(3, 4, 6)` and
     `v = x[i, hl.arange(4), hl.arange(6)]`,

     ```python
     out[i, hl.arange(3)] = hl.cumsum(rows_of(v, 8).sum(-1), dim=0)
     ```

     gives 15, 66 and 153 for 28, 120 and 276 in the first row: the sums
     of rows of six. `v.reshape(-1, 8)` in the kernel is right.

  2. A size in the call has as many lanes as the fixed block size of a tile
     that the value has an axis of, or as a repeat of that axis: 12 for
     `v.repeat(3, 1)` in a tile of 4. With `x = torch.arange(18.).view(3, 6)`
     and `y = torch.zeros(3, 12)`,

     ```python
     columns = x[i, hl.arange(6)]
     for t in hl.tile(12, block_size=8):
         v = columns[None, :] + y[i, t][:, None]
         w = v.reshape(v.size(1), -1)
         out[i, t.id, hl.arange(6)] = hl.cumsum(w.sum(1), dim=0)
     ```

     gives 15, 30, 45, 60, 75 and 90 for the first tile, for 16, 36, 60,
     76, 96 and 120: the sums of the rows of `v`. The six columns have eight
     lanes. It is right with `block_size=16`.

  Measured on a GB300, with the same numbers on origin/main.
- Since: on `main` when this entry was added.
- Why deferred: A helper is run on traced tensors, and its body has no
  types. There the literal 8 and the size of a load of six columns are both
  the number 8. In the second form the trace takes the fixed size of the
  tile for that number too: the shape of `w` there is that of `v`, so the
  masks of the tile are put on the wrong axis. Both need the live extents in
  the trace, which every backend that pads shares
  (`padded-static-extent-typed-as-its-lane-count`).
- Pinned by: none. `test_opaque_helper_dot`
  (`test/test_cute_fragment_reduced_rows.py`) holds a product of two such
  views, which is right.

## merged-partial-tile-beside-blocks-of-one-counts-past-its-end

- Area: Triton, CuTe and Pallas, a reduction over tiles that a reshape merges,
  if one of them is a partial tile and the blocks of the others are 1 (the masks
  of `_mask_to` in the `tracing_ops.py` of each backend).
- What is wrong: the merged dim gets no mask, so the elements past the end of
  the partial tile count. Reference mode leaves them out:

  ```python
  for i in hl.grid(16):
      total = hl.zeros([], dtype=torch.float32)
      for a, b in hl.tile([6, 1], block_size=[8, 1]):
          total = total + (x[i, a, b] + 1).reshape(-1).sum(-1)
      out[i] = total
  ```

  For `x` of ones this is 12 in reference mode, and 14 on Triton and CuTe in
  20 of 20 launches on a B200, without `block_size` as well. Pallas counts the
  whole block in its interpreter, too. A `mean` divides by 8 instead of 6. A
  load past the end gives 0, so a sum of plain loads is right, but their product
  is 0. With `.sum(-1).sum(-1)` the elements are left out.

  With wider blocks beside the partial tile it is a rule that a merged dim
  counts whole blocks (`_Fold` in `helion/runtime/ref_mode.py`), which reference
  mode follows, too. Of 744 cases with two or three tiles, run in Triton's
  interpreter, in a model of CuTe's threads and in reference mode, only the 183
  with blocks of 1 beside the partial tile differ in a sum, `amax` or `mean`,
  but for the means of `mean-and-var-beside-a-padded-factory-tensor-divide-by-its-padded-size`.
- Since: on `main` when this entry was added.
- Why deferred: the repair also changes kernels that are right today. A tile of
  dynamic size gets the mask even if it is full at run time, on Triton as well as
  on CuTe, and that has to be timed on both. It gets a commit of its own.
- Pinned by: none.

## padded-static-extent-typed-as-its-lane-count

- Area: device code on every backend that pads tensor factories
  (`Backend.pad_factory_tensors_to_power_of_2`: all but Pallas; measured
  on Triton and CuTe, read in Metal's code, not checked on FlyDSL): a
  value with a static extent that is not a power of two, made by a tensor
  factory whose shape is fully static (`hl.zeros([3])`, `hl.full`,
  `torch.zeros`), by a load through a literal `hl.arange` of such a
  length, or by a slice of that length in a kernel that holds such a
  range, including its size queries and reductions. CuTe serial row nests
  and single grids on Triton or TileIR with a mean, variance or standard
  deviation can join a static width to a full slice under the conditions
  below. CuTe's join leaves `len()` unchanged. On Triton and TileIR,
  reading the factory's size prevents the join. The atomics and indexed
  stores through
  such lanes are `triton-padded-factory-shapes-reach-indexed-effects`.
- What is wrong: such an extent is held in the next power of two lanes,
  and while device code is traced the value is created with that many
  elements: `_PadTensorFactoryMode` (`helion/_compiler/tensor_utils.py`)
  pads a fully static factory shape to plain numbers (except for
  joined extents on CuTe, Triton and TileIR). A load through a literal range
  makes its result through such a factory. From then on the value is a tensor of
  four elements where eager has three, and its type does not say that the
  fourth lane is no element. Inside
  `for row in hl.tile(x.size(0)):`, with `x` six rows of eight columns:

  1. Its size is the lane count.

     ```python
     v = hl.zeros([3], dtype=x.dtype)
     out[row, :] = x[row, :] + v.numel()
     ```

     gives `x + 4` for `x + 3`. So do `v.size(0)`, `v.shape[0]` and
     `len(v)`, and `src[hl.arange(3)].numel()`. `hl.arange(3).numel()` and
     `hl.zeros([4]).numel()` are right.

  2. A reduction takes the padding lanes in.

     ```python
     v = hl.zeros([3], dtype=x.dtype) + 1.0
     out[row] = v.sum()
     ```

     gives 4.0 for 3.0, and so do `hl.reduce(add, v, other=0.0)`, a
     `torch.zeros` and `hl.full([3], 1.0)`; five elements give 8.0. The
     code sums `tl.full([_RDIM_SIZE_1], 0.0) + 1.0` over its four lanes
     with no mask. `hl.zeros([3]).sum()` is right, as the fourth lane
     holds 0, and so is `src[hl.arange(3)].sum()`, whose lanes the
     reduction masks.

  3. A slice beside a range of its length.

     ```python
     r = hl.arange(5)
     extra[r, row] = src[r][:, None] + x[row, 0][None, :]
     out[row] = (x[row, 1:6] - 1.0).sum(-1)
     ```

     adds three lanes of `0 - 1` to every row's sum (7.0 for the first
     row's 10.0). Without the load through the range of five the slice of
     five columns has its own dim and mask and the sum is right; with it
     the slice's dim is the plain number 8 and the reduction masks the
     tile only. `torch.sort(x[row, 1:6] - 1.0, dim=-1)` is wrong in that
     kernel as well.

  Measured on origin/main (a2f18c2d0) with Triton's CPU interpreter. CuTe
  pads the same factories. On a CPU model of its threads its code for
  form 1 gives `x + 4`, and its code for form 2 gives 4.0 for the
  `torch.zeros` and 3.0 for `hl.zeros` and `hl.full`, whose lanes its
  fragment masks by the shape the call was given (`declared_shape`,
  `helion/_compiler/cute/computed_fragment.py`). Bound for CuTe on the
  CPU, `hl.reduce` over the factory's dim is refused
  (`BackendUnsupported`). CuTe's code for form 3, run on that model,
  gives -8.0 for every row of an `x` whose rows give 2, -2, 2, 2, -3 and
  34, and the same kernel without the range is right on it. No CuTe
  kernel of these forms was run on a device. Bound for Metal on the CPU,
  the code of form 1 adds the constant 4 and the code of form 2 sums a
  group of 4; Metal refuses the range of form 3, and none of its code
  was run. FlyDSL was not checked.

  On CuTe one such tensor is typed by its extent. In a kernel that is a
  serial row nest (`Backend.joins_factory_extents`;
  `helion/_compiler/cute/serial_row_nest.py`: one root loop over one
  `hl.tile` or `hl.grid` row loop, with no call outside a closed list),
  an op between the tensor and a full slice of its extent pins the
  slice's dim to the power of two; device IR then types the slice again
  on a dim of the extent and every factory tensor of that extent with it
  (`CompileEnvironment.renew_factory_pinned_extents`). With `x` six rows
  of five columns and `v = hl.zeros([5], dtype=x.dtype)` in the outer
  loop, the row loop's `out[mb, :] = x[mb, :] + v[None, :] + v.numel()`
  gives `x + 5` on the thread model, as do `v.size(0)` and `v.shape[0]`,
  and the sum of a `torch.zeros([5]) + 1.0` gives 5.0. Triton gives
  `x + 8` and 8.0 in this example. Its join requires a mean, variance or
  standard deviation in the grid (see
  `mean-and-var-beside-a-padded-factory-tensor-divide-by-its-padded-size`).
  `len(v)` gives 8 on both. With a helper call in the nest, a `while`
  loop for its rows, no op between
  the tensor and the slice, or one loop in place of the two, nothing is
  joined and CuTe gives `x + 8` and 8.0 as well; a tensor of three
  elements beside eight columns, as in the forms above, meets no slice
  of its extent.
- Since: on `main` when this entry was added.
- Why deferred: Using `padded_extent_dim` in `_PadTensorFactoryMode`
  repaired the examples but changed five Triton configuration specs.
  Adding or dropping a `reduction_loops` slot breaks saved configs,
  including those in `test_grid_sum_of_a_load_over_a_padded_range`.
- Pinned by: none.

## 16-bit-sum-of-matmuls-rounded-on-the-way

- Area: fp16 sums of matmuls. On Triton, Gluon and TileIR, each kernel that
  `widen_accumulators` leaves as it is. On CuTe, a sum that a loop makes
  in another way than by one matmul that adds to it, or over the part of K
  that a tile of the grid spans.
- What is wrong: eager adds a product up in fp32 and rounds the result
  once. An fp16 sum that reaches 65520 becomes infinite and stays so, where
  the terms to come would bring it back into range. Inside the range each
  rounding can lose half a unit in the last place of the sum:

  ```python
  for tile_m, tile_n in hl.tile([a.size(0), b.size(1)]):
      acc = hl.zeros([tile_m, tile_n], dtype=torch.float16)
      for tile_k in hl.tile(a.size(1)):
          acc = hl.dot(a[tile_m, tile_k], b[tile_k, tile_n], acc=acc) * 1
      out[tile_m, tile_n] = acc
  ```

  Without the `* 1` this kernel is right. Triton adds up in fp16, or
  rounds the product before the sum gets it, where a kernel has one of
  these:
  - A matmul that is not in a loop (`a[tile_m, :]`), or two matmuls.
  - Another loop, or a branch.
  - A loop over K that does more than add the matmul: `* 1`,
    `acc + a[tile_m, tile_k] @ b[tile_k, tile_n]`, or a second reader of
    the sum, of a load for a factor or of its tensor (`a @ a`). Attention
    with an fp16 `acc` is of this kind, as its loop also sums the weights.
  - A factor or a start that the program may have stored before it loads it,
    by a store or an atomic of that tensor or of one that overlaps it,
    through a device pointer, or by another Helion op with an effect, such as
    `hl.inline_triton`, `hl.triton_kernel`, inline assembly or a remote
    copy. (Of two arguments that overlap the pass knows what the binding
    knows: `triton-gluon-overlap-across-storage-wrappers`.)
  - A tile of K that the program gives a size (`block_size=64`), or a loop
    over K with a bound that the program loads, or takes from a tile of the
    grid whose size the config picks.
  - A tunable or a block size that the program registers, for whatever use.
  - A factor that is more than a loaded tile or its transpose, or a start
    that is neither a constant nor such a tile.
  - A tile that is loaded at an index in which the config has a part, such as
    the `begin` of a tile whose size it picks.
  - Factors of another dtype, or an `out_dtype`.

  Measured on a B200 with fp16 tensors: `a` 64 x 128 of 256.0, `b` 128 x
  64 zeros but for a first row of 256.0 and a last one of -256.0, K tiles
  of 32 and 64 and the default config, so that every result is 0.0. Triton
  gives infinities or NaN for every element that it stores, in each form of
  the list (`block_size=64` with the -256.0 in row 63, and `a @ a` with an
  `a` of 128 x 128 whose lower half is -256.0). CuTe does for `* 1`,
  `acc + a @ b`, two matmuls, a second reader of the sum and a loop over the
  part of K that a tile of the grid spans, and is right for the others that
  it takes.
- Since: on `main` when the entry was added, and there on Triton for every
  fp16 accumulator.
- Why deferred: each fix changes the speed or the results of kernels that
  are right today.
  - Triton has to wait for a sum that is converted in each pass: on a B200,
    the best config of a GEMM of 2048 x 512 x 2048 ran at 0.68x to 0.72x of
    its speed then, for a sum that the loop reads, for `* 1`, and for fixed
    and registered tile sizes. With a matmul in the grid itself, 66 of 298
    random configs were more than 3% slower with an fp32 sum, and the best
    one of a kernel ran at 0.91x to 1.07x.
  - Beside a second reader of a load, Triton 3.9 can give one of the
    readers the values of another pass
    (`triton-reads-another-pass-beside-an-fp32-sum`). Matmuls that share a
    load are such readers.
  - With a factor masked by `tile_k.index % 3 != 0`, ptxas gives wrong
    sums at some configs. They were not the same ones for fp16 and fp32.
  - Where the config decides how much of a sum a loop adds, an fp32 sum
    would be rounded once for each part, and eager adds up all parts first.
    From 65504, a part that adds 20 gives infinity then, and in fp16 two
    tiles that add 10 each leave 65504, as eager does. An index computed
    from `tile.begin` can decide it, a tunable or a registered block size
    can in a branch of the wrapper, a stored factor can
    (`a[tile_m, :] = b[tile_m, :] * tile_m.block_size`), and a start can
    (`c[tile_m, tile_n] * tile_m.block_size`): to take a computed start or a
    stored tile, the pass would have to follow it back through each op.
  - A product of factors of another dtype would have to be added up in
    place: the best config ran at 0.80x with bf16 factors in a loop (1024 x
    1024 x 1024), and at 0.89x with fp32 factors outside of loops (4096 x
    128 x 256).
  - On CuTe the fold of the matmul keeps a running fp32 sum of its own
    (`dot_acc`) beside the carried value, and carrying it through more than
    one matmul changes the code of the tensor-core kernels as well.
- Pinned by: `test_the_sums_that_keep_their_code`,
  `test_a_factor_that_the_program_may_store_is_left` and
  `test_other_dtypes_keep_their_code` in `test/test_wide_accumulators.py`,
  for the code of each form on Triton.

## triton-reads-another-pass-beside-an-fp32-sum

- Area: Triton 3.9.0 on sm_90 and newer, a `tl.dot` that adds up in place
  (its accumulator has the dtype of its result) in a pipelined loop which also
  reads that sum, or a load for that `tl.dot`, for something else. The loop of
  a persistent kernel over its programs is one too (`range_num_stages`). Not
  the default config of the kernel below.
- What is wrong: a `tl.dot` with an fp32 accumulator adds up in place and
  runs on while the next passes start. Triton keeps a load for as many passes
  as its first reader needs, so a later one, such as a second `tl.dot` that
  the pass waits for, reads the elements of another pass. There is no error:

  ```python
  for n, d in hl.tile([a.size(0), b.size(1)]):
      p = hl.zeros([n, d], dtype=torch.float32)
      q = hl.zeros([n, d], dtype=torch.float32)
      for k in hl.tile(a.size(1)):
          p = hl.dot(a[n, k], b[k, d], acc=p)
          q = q + ((a[n, k] + a2[n, k]) @ b[k, d]) * 2
      out0[n, d] = p
      out1[n, d] = q
  ```

  Measured on a GB300 with fp16 factors of small integers, 128 x 256 by 256 x
  64: `out1` is wrong in 7,056 to 7,265 of 8,192 elements at each of 12
  configs with `range_warp_specializes=[False, True]` (K tiles of 32 to 128, 2
  and 3 stages, 4 and 8 warps), and right at the default one. Warp
  specialization is not needed: of 800 random kernels with one to three such
  sums at 5 configs each, 133 configs were wrong, 54 of them without it. On an
  H100 `p` came out wrong at 3 stages and 8 warps where the loop also took
  `b[k, d].amax(0)`, with fp32, and `torch.maximum(m, p)`, with fp16. So did
  an fp16 `p = hl.dot(a[n, k] * b[k, d].amax(1)[None, :], b[k, d], acc=p)`
  at 3 of 13 configs, where one `tl.dot` reads the load in two ways. A
  prefetch whose index or mask reads the load counts as well: beside one, an
  fp32 sum was wrong at 9 of 1,206 random configs on an H100.
- Since: on `main` when the entry was added.
- Why deferred: the error is in Triton's loop pipeliner
  (triton-lang/triton#12757, and #12738 for a load that sm_90's wgmma shares).
  A guard here has to find every second reader of a load behind Triton's own
  merging of equal loads, and what it does then (no warp specialization, one
  stage, or a load of its own) changes the code and the speed of attention
  kernels, which are right today at the configs that the search finds.
- Pinned by: none.

## sort-orders-padded-range-lanes

- Area: Triton backend, `torch.sort`, `torch.argsort` and `torch.topk`
  in a device loop over a value that holds the padding lanes of a
  literal `hl.arange`.
- What is wrong: `hl.arange(3)` runs over four lanes, and the selection
  orders the padding lane among the three elements.

  ```python
  for tile in hl.tile(out.size(2)):
      v = src[hl.arange(3)]                      # 2 3 1
      s = torch.argsort(v, descending=True)
      out[s, 0, tile] = 1
  ```

  With `out` three rows inside a buffer of five, this kernel in Triton's
  CPU interpreter stores five elements outside `out`. The values of
  `torch.sort(v)` stored through the range are 0 1 2 for 1 2 3. With the
  range itself sorted and its indices as the index the process ends with
  signal 11. On origin/main the descending argsort kernels counted 8
  right, 16 wrong, 4 storing outside and 2 ending the process.
  `stable=True` is refused.
- Since: on `main` when this entry was added.
- Why deferred: no lane arrangement is right for every reader. An
  attempt that sorted the padding lane last and masked the readers turned
  140 of 1,407 right kernels wrong. Most cases share the root of
  `padded-static-extent-typed-as-its-lane-count`.
- Pinned by: `test_stable_sort_of_lanes_that_may_be_padding_is_refused` in
  `test/test_triton_selection.py` holds the refusal of the stable sort;
  none for the readers of the default overload or of a top-k.

## integer-element-with-a-symbolic-int-computed-in-int64

- Area: shared element-wise lowering (`convert_arg`), every backend. An
  integer element narrower than Int64 in an operation with a symbolic
  integer (loop index, tile `begin` or `block_size`, int argument).
- What is wrong: eager wraps the result into the tensor's dtype. The
  lowering declares the symbolic integer as Int64 and never converts
  back. In nested `hl.grid` loops with Int8 `x` and Int64 `out`,
  `out[j] = x[j] * i` with `x[j]` of 100 and `i` of 2 stores 200 for
  eager's -56. Measured on a B200 and in Triton's CPU interpreter, 304
  cells differ over Int8, Int32 and UInt8 elements. `(x[j] ** n) * m`
  differs on a B200 as well. Triton refuses a loop-carried
  `value = x[j] * i` as int32 reassigned to int64. A tile `x[tile] * i`
  is right. The other backends were judged by their rendered code.
- Since: on `main` when the entry was added (reproduced at 1b187725a).
  The product of an element's power, `(x[j] ** n) * m`, since the integer
  power of an element by an int argument compiles: `main` refuses that
  kernel.
- Why deferred: the conversion is a dozen lines, but `x[j] + m` with `m`
  of 2**40 stored wide would change from Python's result to eager's
  wrapped one. That is a language decision raised with the user, and it
  changes 41 of 5,628 generated Triton records.
- Pinned by: `test/test_unsigned_index_operand.py::test_an_int8_element_times_an_index_is_computed_in_int64`;
  the floor division by an int argument by
  `test/test_triton_narrow_floor_division.py::test_an_element_by_an_int_argument_keeps_its_int64_quotient`.

## float-floor-division-on-pallas-tileir-flydsl

- Area: float floor division on the Pallas, TileIR and FlyDSL backends,
  and the float remainders of TileIR and FlyDSL.
- What is wrong: these backends keep `FloorDivision.INDUCTOR`, the floor
  of the rounded quotient, which is one too high where the exact quotient
  lies just below a whole number (`1.0 // 0.1` is 10 for eager's 9). In
  Pallas interpret mode 551 of 2704 float32 pairs differ from eager's
  CPU kernel for `a // b`. XLA also compiles a division by a constant as
  a reciprocal product, so eager's algorithm is not right there as it
  stands. TileIR's compiler fails on `libdevice.fmod` and
  `libdevice.copysign`. FlyDSL's handler inherits Triton text that names
  `libdevice` and `tl`, which a FlyDSL module lacks. TileIR and FlyDSL
  code was generated on the CPU and not run.
- Since: on `main` when this entry was added.
- Why deferred: each backend needs a quotient its compiler keeps exact,
  judged on hardware that was not available (a TPU, the TileIR
  toolchain, ROCm with FlyDSL).
- Pinned by: the lowering they keep, in
  `test/test_rounded_division.py::TestRoundedDivision::test_a_backend_without_a_remainder_keeps_inductors_lowering`
  and
  `test/test_pallas.py::TestPallas::test_float_floor_division_keeps_inductors_lowering`.

## flydsl-persistent-reductions-of-short-rows

- Area: persistent reductions on FlyDSL, as in the default config, over rows
  of fewer than 64 columns.
- What is wrong: All 64 lanes load an element and are folded, without a mask.
  `out[row] = x[row, :].sum(-1)` with `x` fp32 of 4 x 32 generates this.

  ```python
  indices_1 = fx.thread_idx.x % 64
  fx.copy_atom_call(flydsl_atom_0, fx.slice(flydsl_div_0, (None, indices_1)), _r_x)
  load = fx.memref_load_vec(_r_x)
  sum_1 = _flydsl_wsum(load.reduce(ReductionOp.ADD, ...)).to(fx.Float32)
  ```

  So a sum takes the 32 elements behind its row as well. This is read from the
  generated code and was not run. 65 columns roll, and that loop has a mask.
- Since: on `main` when this entry was added.
- Why deferred: Found beside a change of the reductions around `while` loops.
  The mask is a change of FlyDSL's strategy that needs a ROCm GPU.
- Pinned by: none.

## scalar-forms-that-differ-from-cuda-eager

- Area: a Python number beside a float tensor in device code, five forms
  left in a generated scalar table against eager on a B200. CuTe, and
  Triton in form 4.
- What is wrong: the kernel's value is not CUDA eager's. (1)
  `torch.div(e, x)` at fp16 and bf16 divides the number's fp32 value,
  where eager divides its 16-bit value (45 cells). (2)
  `torch.clamp_min(x, e)` with `e` of 1 + 2**-11 + 2**-40 at fp16 clamps
  to 1.0009765625 for CUDA's 1.0. (3) `torch.where(x > 0, x, e).double()` with
  fp32 `x = 0.0` and a tunable `e = -0.0` gives +0.0 where eager gives -0.0.
  (4)
  `torch.div(x, e, rounding_mode="trunc")` with fp32 `x = 2147483904.0` and an
  int tunable of -5 gives -429496768.0 for CUDA's -429496800.0. (5) A float
  kernel argument reaches the kernel in fp32, so that `e` is 1.0 where eager
  rounds the double once. Forms 1 to 3 and 5 were not measured on Triton.
- Since: on `main` when this entry was added.
- Why deferred: in forms 2, 4 and 5 CUDA eager, CPU eager and torch
  2.14.1 disagree, so the target is a language decision. Forms 1, 3 and 5
  change shared lowering, launch signatures or the text of every affected
  kernel. Form 1 would also affect unmeasured Triton and Pallas cases.
- Pinned by: none.

## float-power-by-a-half-of-the-device-loop

- Area: `x ** q` for a float scalar `q` that the device loop computes or
  reassigns, on backends that compile a float power by a scalar value
  (CuTe and those sharing its lowering, not Triton with PyTorch 2.12 and
  later).
- What is wrong: eager computes a scalar power of 0.5 with `sqrt` and of
  -0.5 with `rsqrt`, which differ from `pow` at -0.0 and -inf. The kernel
  computes `pow` for a scalar of the device loop.

  ```python
  for tile in hl.tile(x.size(0)):
      q = 0.5 * (tile.begin + 1)
      out[tile] = x[tile] ** q
  ```

  With one tile (`q` is 0.5) and fp32 `x` of -0.0, 0.0, -inf, inf, this
  kernel stores 0.0, 0.0, inf, inf for eager's -0.0, 0.0, NaN, inf.
  Measured on a B200 with CuTe and under the Pallas interpreter. With
  -0.5 it stores inf, inf, 0.0, 0.0 for -inf, inf, NaN, 0.0. Host scalars
  and config values are compared and select eager's root. A name
  reassigned in a nested loop or branch is `pow` where it holds no one
  number.
- Since: on `main` when this entry was added.
- Why deferred: the device holds the scalar in fp32, where 0.5000000001
  is 0.5, so selecting the root there would be wrong for such doubles.
  Telling them apart needs the scalar's double in device code
  (`float-arguments-read-as-fp32`).
- Pinned by: `test/test_scalar_power.py` holds that a power by a scalar of
  the device loop selects no root, and one by a name inside the loop that
  assigns it again or behind a branch that assigned it; `test_pallas.py`
  holds the first one's values for -0.5.

## loop-scalar-exponent-out-of-range

- Area: float power by a scalar value, the CuTe backend and the others
  that share its lowering.
- What is wrong: eager raises when the dtype of the power cannot hold a
  scalar exponent. Two forms have no such check and compute `pow(x, inf)`.
  The first is a scalar that the device loop computes, the second an
  argument whose power the host function cannot prove reached.

  ```python
  for tile in hl.tile(x.size(0)):
      out[tile] = x[tile] ** tile.begin
  ```

  ```python
  for tile in hl.tile(x.size(0)):
      if x[tile].sum() > 0:
          out[tile] = x[tile] ** p
  ```

  On a B200 with CuTe, the first kernel with an fp16 `x` of 131,072 ones
  stores 1.0 in every element, where eager raises for `x ** 65536`.
  Under the Pallas interpreter, the second with a bf16 `x` of 2.0 and
  `p = 1e39` stores inf in every element, where eager raises.
- Since: on `main` when this entry was added.
- Why deferred: device code cannot raise, and no backend lets a kernel
  report a condition to its host function after it ran. A check at
  launch raises where a branch guards the power and eager does not.
- Pinned by: `test/test_host_exponent_checks.py` holds that the host
  function has no check for a scalar computed in the device loop and none
  for a power under a branch or in a loop of a computed range.

## cute-operations-of-numbers-alone-are-pythons

- Area: CuTe backend, a pointwise operation whose operands are all
  numbers when the DSL traces the kernel (fills, Python numbers, config
  values).
- What is wrong: the host computes these, not the device. All four forms
  below were measured on a B200 against CUDA eager.
  1. A function of an fp32 or fp64 number is the host's value.
     `torch.rsqrt(torch.full_like(v, 5.3, dtype=torch.float64))` is
     0.4343722427630694, eager's 0.43437224276306935. 29 of 528 kernels
     differ.
  2. A float fill beyond an integer dtype's range converts as the host's
     C cast does. `torch.full_like(v, 1e30).to(torch.int32)` is -2**31,
     eager's 2**31 - 1.
  3. The int32 minimum floor-divided by a fill of -1 overflows on the
     device. Its reciprocal is -2147483648.0, eager's
     -4.656612873077393e-10.
  4. An expression with `x ** -0.5` of an fp32 or fp64 number stays in
     the DSL's doubles. `torch.full_like(v, 5.3) ** -0.5` is
     0.4343722462654114, eager's 0.434372216463089. Beside that root of
     a fill of 0.7, `base * 0.3` is 0.20999999344348907, eager's
     0.21000000834465027.
- Since: on `main` when this entry was added.
- Why deferred: giving these operations to the device changes the text
  of every kernel with an operation of numbers and makes fp32 quotients
  the device's `/`. The compiler still folds a function of a constant
  behind a bit cast, and forms 2 and 3 are undefined in C.
- Pinned by: `test/test_cute_tunable_scalar_cast.py` holds the text of a
  function of a fill (`cute.math` of the DSL's constant) beside the host's
  and eager's reciprocal roots, the text of an expression with the root
  of a number in a power, in one graph and across a branch and a nested
  loop, and the DSL's conversion of a fill beyond int32's range.

## clamp-bound-not-a-python-integer

- Area: compiled kernels, the Triton and the CuTe backends: `torch.clamp`,
  `clamp_min`, `clamp_max` and `clip` of an integer tensor by a scalar
  bound outside the tensor's dtype that the clamp call does not write as
  an integer. That is a bound that is no Python integer where the op is
  traced: a module constant, an integer argument of the kernel, a size
  under dynamic shapes, a tunable, a block size, a loop value such as
  `tile.begin`, and what host or device code computes from one of them.
  It is also a Python integer that reaches the call another way than as
  its text: a name bound to a literal, a size under static shapes or
  under `hl.specialize`, what a host statement or a call computes from
  those, and every bound of a clamp in a function that the kernel calls
  from outside its source or in a combine function of `hl.reduce` or
  `hl.associative_scan`. A bound that the call writes,
  `torch.clamp_min(x[tile], -5)`, is traced as eager applies it only in
  a kernel whose clamps of integer tensors all write their bounds and
  that registers no tunable: one clamp of an integer tensor by a bound
  that is not written, anywhere in the kernel, or one tunable, keeps the
  conversion of every written bound of that kernel. On the
  CuTe backend also a clamp of a uint64 tensor by a scalar bound below
  zero that the trace keeps, for the elements from `2**63` up that are
  below the bound's 64 bits. The clamped value need not be a load: on
  the CuTe backend the result of a sort or a gather of uint8 or uint32
  elements is clamped by the converted bound as well
  (`torch.clamp_min(torch.sort(x[tile, :]).values, LIMIT)` with `LIMIT =
  -5` at module level takes its maximum with `cutlass.Uint8(LIMIT)`, as
  the clamp of a load does); at origin/main 9f249f95a that sort and that
  gather do not compile, since their element read is a signed value
  beside an unsigned zero.
- What is wrong: since PyTorch 2.15 (pytorch/pytorch#193169) eager compares
  the elements with the bound as it is: a lower bound below the dtype's
  range, or an upper bound above it, changes no element. The lowering
  converts the bound to the tensor's dtype first, so the bound wraps and
  clamps elements that eager leaves alone. Each line below stands in
  `for tile in hl.tile(x.size(0)):`; `x` holds the 256 values of uint8
  where no dtype is named.

  ```python
  LIMIT = 300  # at module level
  out[tile] = torch.clamp_max(x[tile], LIMIT)        # clamps at 44

  doubled = high * 2  # before the loop; high: int = 150
  out[tile] = torch.clamp_max(x[tile], doubled)      # clamps at 44

  limit = hl.register_tunable("limit", IntegerFragment(1, 64, 4))
  out[tile] = torch.clamp_min(x[tile], limit - 9)    # clamps at 251

  # x uint32, hl.tile(x.size(0), block_size=4)
  out[tile] = torch.clamp_min(x[tile], tile.begin - 5)

  # x int64, high: int = 2**63 + 5
  out[tile] = torch.clamp_max(x[tile], high)
  ```

  Triton's code, run through Triton's CPU interpreter at origin/main
  9f249f95a, returns 211, 211 and 251 wrong elements of 256 for the first
  three. The fourth clamps the tiles that begin at 0 and 4 from below at
  4294967291 and 4294967295: their 8 elements are wrong. In the fifth
  Triton types an integer argument of `2**63` or more uint64 and compares
  the elements with it as unsigned numbers, so every negative element above
  `5 - 2**63` becomes `5 - 2**63` where eager returns `x`; the CuTe launcher
  refuses such an argument.

  On a B200 the Triton backend returns those counts (211, 211, 251, 8 and
  12 of 36 elements), and the CuTe backend the first four. For a signed
  tensor the bound is converted in the same way: the second kernel with
  the 256 values of int8 clamps at 44 on both backends, 83 wrong elements.

  A Python integer that the call does not write is converted in the same
  way (`table` has 300 entries, under static shapes; `capped` is a
  function at module level that returns `torch.clamp_max(v, 300)`):

  ```python
  low = -5  # before the loop
  out[tile] = torch.clamp_min(x[tile], low)             # clamps at 251
  out[tile] = torch.clamp_max(x[tile], table.size(0))   # clamps at 44
  high = 150 * 2  # before the loop
  out[tile] = torch.clamp_max(x[tile], high)            # clamps at 44
  out[tile] = capped(x[tile])                           # clamps at 44
  ```

  On a B200, at origin/main 9f249f95a and here, the Triton and the CuTe
  backend return 251, 211, 211 and 211 wrong elements of 256; so do a size
  that `hl.specialize` fixes, `abs(-300)` and a function from outside the
  kernel that is passed 300 (211 each). On the Triton backend a combine
  function of `hl.reduce` that clamps its maximum at 300 returns 44 for
  the seven of eight rows whose maximum is larger. The CuTe backend
  lowers that combine function as well and converts the bound in the same
  way (its code takes the minimum with `cutlass.Uint8(44)`): on a GB300
  both backends return 44 for those seven rows.

  A written bound keeps its conversion in a kernel that holds a clamp of
  an integer tensor by a bound that is not written, or that registers a
  tunable (`low: int` is -5 where the kernel runs):

  ```python
  out[0, tile] = torch.clamp_min(x[tile], -5)          # clamps at 251
  out[1, tile] = torch.clamp_max(x[tile], low + 105)
  ```

  On a B200, at origin/main 9f249f95a and here, both backends return 251
  wrong elements of 256 in the first row (here none in a kernel whose
  second clamp writes 100, where origin/main has the same 251). The two
  conversions of `torch.clamp(x[tile], low, 300)` return 44 for every
  element, 255 wrong of 256, and eager's result for an input of 44s: a
  written bound that was dropped beside a converted one would leave 251
  there, so the trace does not tell the clamps of a kernel apart.

  For uint64 the CuTe backend compares a bound that is not below zero
  unsigned, which is eager's result for every element. A bound below zero
  changes no element in eager; the CuTe backend compares the elements
  with one that the trace keeps as signed 64-bit integers, the bound's
  bits kept, as it did with every bound while a uint64 element was a
  signed register: an element from `2**63` up is a negative number there.
  On a B200, over 64 elements (0 to 31, and four times each 0, 1, 5, the
  two values at the middle of the range, the middle plus 5, the maximum
  minus 5 and the maximum), at origin/main 9f249f95a and here: with
  `low: int = -5`, `torch.clamp_min(x, low)` leaves the elements below
  `2**63`, as eager does, and replaces the ones above that are below
  `2**64 - 5` (12 wrong), where the Triton backend, which converts the
  bound, has 60 wrong, as both backends have for uint8.

  A generated probe of one clamp a kernel (`clamp_min` or `clamp_max` of an
  int8, uint8, uint32, int64 or uint64 tensor by one or two operators over
  a literal, a module constant, an integer argument, a size, a tunable, a
  block size or a tile's begin or end, in a host statement and in the
  loop, and the other clamp forms by such bounds) holds 5,506 kernels
  whose bound is a symbolic integer where the clamp is traced and lies
  outside the tensor's dtype where the kernel runs, whose form eager
  accepts (it changes no element for such a bound), and whose Triton code
  runs in the interpreter. At origin/main 9f249f95a, 5,387 of them return
  wrong elements; the other 119 are right because the converted bound
  clamps nothing either. It holds 3,378 more kernels whose bound is a
  Python integer outside the dtype that the call does not write and that
  eager accepts: 621 by a name bound to a literal expression, 621 by a
  size under static shapes and 571 by a size that `hl.specialize` fixes,
  each in a host statement; 439 by a literal expression with a call or an
  operator other than `+`, `-`, `*`, `**` and `<<`; the others by what
  the trace computed from a size, a block size, an argument, a tunable,
  a loop value, a float literal or a module constant. In Triton's CPU
  interpreter at origin/main 9f249f95a, 512 of them return wrong
  elements; for the other 2,866 the interpreter raises an
  `OverflowError` on the constant, a Python integer outside the dtype (a
  B200 runs such a kernel with the constant converted: the cells above).
- Since: on `main` when this entry was added; eager changed with PyTorch
  2.15.
- Why deferred: the bound's range is unknown where the clamp is lowered.
  The general fix is a range analysis for host scalars with the widths
  device code uses, which changes clamps that are right today. An
  unwritten Python integer cannot be told from a number taken at a
  symbol's hint (`python-number-taken-at-a-hint`).
- Pinned by: the first five kernels on Triton, in
  `test/test_clamp_bounds.py::test_a_bound_that_is_no_python_integer_is_converted`;
  the stock lowering of a Python integer that the call does not write, in
  `test/test_clamp_bounds.py::test_a_bound_that_the_call_does_not_write_keeps_its_lowering`
  and `::test_a_clamp_in_a_combine_function_keeps_its_lowering`; that of
  a written bound beside one, in
  `::test_a_bound_that_is_not_written_keeps_every_bound_of_its_kernel`,
  `::test_the_clamps_of_every_loop_of_a_kernel_are_looked_at_together`
  and `::test_no_bound_is_dropped_in_a_kernel_with_a_tunable`; on the CuTe
  backend,
  `test/test_cute_integer_extrema.py::test_a_clamp_of_uint64_elements_by_a_number_compares_by_its_sign`
  and `::test_a_clamp_of_other_elements_by_a_number_is_lowered_as_before`,
  and the wrong elements themselves in
  `test/test_cute_integer_extrema_cuda.py::test_a_clamp_of_uint64_elements_by_a_number_equals_eager`.

## int-of-a-negative-symbolic-quotient-floors

- Area: tracing of scalars, every backend, `int()` of a true division of
  a symbolic integer by an integer with a negative, non-integer quotient.
- What is wrong: Python's `int()` truncates toward zero, and the kernel
  computes the floor. Inside
  `for tile in hl.tile(x.size(0), block_size=4):`,
  `out[tile] = x[tile] + int((-tile.block_size) / 3)` adds -2 where
  Python adds -1, in Triton's CPU interpreter with int32 elements.
  PyTorch's `ShapeEnv.simplify` replaces
  `TruncToInt(IntTrueDiv(-s, 3))` by `FloorDiv(-s, 3)` without asking
  for the quotient's sign.
- Since: on `main` when this entry was added.
- Why deferred: the rewrite and the operations are PyTorch's (2.13, 2.14
  and the 2.16 development build), so the fix belongs there. Avoiding it
  here means recognizing the pattern in the typing of every scalar
  expression, for every backend.
- Pinned by: none.

## triton-16-bit-remainder-of-a-range-lost-by-ptxas

- Area: Triton backend with Triton 3.9.0, which assembles with
  `ptxas-blackwell` 13.4.59: a remainder of a range by a constant that the
  kernel keeps in a window of the range and stores as fp16 or bf16.
- What is wrong: some elements have the remainder of another column. With
  `out` of fp16 and `[320, 240]`,

  ```python
  for i in hl.tile(320):
      r = hl.arange(240)
      a = torch.remainder(r - 60, 7).to(torch.float32)
      a = torch.where((r >= 60) & (r < 120), a, 0.0)
      out[i, :] = a.expand(i, 240).to(torch.float16)
  ```

  the columns 69, 77, 85, 93, 101 and 109 of every row are 1, and not 2, 3,
  4, 5, 6 and 0. An H100, a B200, a GB200 and a GB300 give the same, at the
  default config. The divisors 3, 5, 6, 9, 11 and 13 have 6 to 8 such columns
  each. A store as fp32, a quotient in place of the remainder, and the window
  without `r < 120` are right.

  LLVM computes the remainder in 16 bits for two columns at a time
  (`add.s16x2`, `mul.hi.s16` by 18725 for the 7). Worked out by hand, that PTX
  gives the right values, and the kernel is right with
  `PTXAS_OPTIONS="--opt-level 0"`. At the levels 1, 2 and 3 it is wrong.
- Since: on `main` when the entry was added.
- Why deferred: the wrong step is NVIDIA's assembler. To avoid it here, LLVM
  must not narrow the remainders of a range, which changes kernels that are
  right today.
- Pinned by: none.

## negation-of-the-least-int16-read-wider-is-32768

- Area: Triton backend on NVIDIA GPUs, through the bundled assembler
  (`ptxas`, `ptxas-blackwell`), an int16 negation that is stored wider,
  shifted right, or taken by an extremum.
- What is wrong: eager's negation of an int16 -32768 wraps to -32768, and
  the kernel's is +32768 where a wider value reads it. With `x` of int16
  and `out` of int64,

  ```python
  for tile in hl.tile(x.size(0)):
      out[tile] = -x[tile]
  ```

  stores 32768 for -32768 on a B200 under Triton 3.7.1 with PyTorch
  2.13.0. So do `0 - x[tile]` and `x[tile] * -1`, and `(-x[tile]) >> 1`
  stores 16384 for eager's -16384. `torch.where(-x[tile] > 0, 1, 0)` is
  eager's (the comparison is compiled without the negation), and so is
  every other value of `x` in these forms, -32767 and -1 among them, and
  every value of an int8 and of an int32 `x`. Under that build
  `out[tile] = x[tile] // -1` stores 32768 and `(x[tile] // -1) >> 1`
  stores 16384 for -32768 as well: the statements that PyTorch 2.13.0
  and 2.14.1 write for the division, and the conversion of its quotient
  to int16, fold to the same negation (the nightly's end in an
  addition). A quotient that is stored into an int16 tensor, compared,
  or divided again is eager's, and so is the shifted quotient by a
  tensor or by an int argument of -1. Under Triton 3.8.0 with PyTorch
  2.14.1 and under Triton 3.9.0 with the nightly every cell above is
  eager's on the B200.

  The wrong step is the assembler's. The three Tritons compile the
  negation to the same PTX, `neg.s16` and then `cvt.s64.s16` (with
  `shr.s16` between them for the shift). For a B200 (sm_100a),
  `ptxas-blackwell` 13.3.33 (Triton 3.8.0) and 13.4.59 (Triton 3.9.0)
  assemble it into a sign extension from 16 bits, the negation in the
  32-bit register, a second sign extension from 16 bits, and the
  widening; `ptxas-blackwell` 13.1.80 (Triton 3.7.1) leaves the second
  extension out, so the register holds +32768 when it is widened or
  shifted. Behind `add.s16` and `sub.s16` all three extend again.

  Read from the machine code, and not measured on such a GPU: below
  sm_100 Triton 3.7.1 and 3.8.0 assemble with `ptxas` (12.8.93 and
  12.9.86), and Triton 3.9.0 does below sm_90 (12.9.86). Both leave the
  second extension out for an A10G (sm_86), under the three Tritons,
  and for an H100 (sm_90a) under Triton 3.7.1 and 3.8.0; Triton 3.9.0
  assembles for sm_90a with `ptxas-blackwell` 13.4.59, which has it.

  An extremum reads the negation there too. For sm_86, Triton 3.9.0's
  `ptxas` assembles `max.s16` and `min.s16` behind `neg.s16` into the
  32-bit `IMNMX` of the negated register ahead of its sign extension, so
  the extremum compares +32768; sm_90 and sm_100 compare 16-bit lanes
  (`VIMNMX.S16x2`). The reproducer:

  ```python
  for tile in hl.tile(x.size(0)):
      out[tile] = torch.clamp(-x[tile], -5, 7)
  ```

  of an int16 `x` is -32768 at -32768, where eager is -5. Emulating that
  sm_86 machine code over the 65,536 int16 values, the cells that differ
  from eager are the reproducer's one and two of
  `torch.maximum(torch.clamp(torch.maximum(-x, -(x * 2)), max=40000),
  -(x + 1))`: 16383 at -16384 and -16385 at 16384 (eager: 16384 and
  -16384). CI's A10G job (Triton 3.9.0+gitb7ddcf86, PyTorch
  2.17.0.dev20261208) failed the int16 case before the test accepted both
  outcomes.
  The same test matches eager on a B200 under Triton 3.9.0 with PyTorch 2.16
  and with that nightly.
- Since: on `main` when this entry was added. Measured at `1b187725a` on
  a B200 for the forms of the negation stored wider: wrong under Triton
  3.7.1 with PyTorch 2.13.0, eager's under Triton 3.8.0 with PyTorch
  2.14.1 and under Triton 3.9.0 with the nightly. For sm_86 and sm_90 it
  is read from the machine code that each Triton's assembler writes for
  the same PTX; it is not measured on an A10G or an H100. Of the two
  extremum forms, the reproducer's Triton code is the same at upstream
  main `dc131531b`; there the clamp of the second keeps its bound,
  converted to the int16 -25536, which makes 65,535 of the 65,536 cells
  other than eager's on every device (emulated; the sm_86 machine code
  computes that code's own int16 values there).
- Why deferred: the wrong step is NVIDIA's assembler. LLVM folds every
  form of the negation tried to `neg.s16`, so a fix needs an unfoldable
  statement in every int16 negation read wider, which changes kernels
  that are right today and takes a device of each architecture to judge.
- Pinned by: none on the CPU: the PTX is the same under the builds that
  are right and the one that is wrong, and only a device shows the
  number. `test/test_misc.py`,
  `test_narrow_integer_quotients_wrap_as_their_dtype_does`, launches the
  reproducer above and, where the device returns 32768 for it, holds
  the two quotient cells to eager's number or to this entry's;
  `test_integer_clamp_by_literals_outside_the_dtype_equals_eager`
  launches the extremum's reproducer once and, where the device returns
  -32768 for it, holds the three int16 cells above to eager's number or
  to this entry's.

## pallas-tpu-argreduce-returns-the-last-of-equal-extrema

- Area: `torch.argmax` and `torch.argmin` over a dim in Pallas kernels on
  a TPU, `PallasBackend.argreduce_result_expr` (`jnp.argmax` or
  `jnp.argmin`). Not under `pallas-interpret`.
- What is wrong: CI's Pallas TPU job (JAX 0.12.1, libtpu 0.0.53.2)
  measured the first repro, in an earlier version that compiled it, at
  `block_size=8` on the 16 x 28 float32 input from `extremum_rows()` in
  `helion/_testing/max_min_dim_kernels.py`, with NaNs replaced by 7.0.

  ```python
  value, index = torch.max(x[tile_n, :], dim=-1)
  ```

  Rows with a repeated maximum gave the last position of the maximum
  where eager returns the first, and a row of all -inf gave index 127,
  outside the row. Rows without ties were eager's. `pallas-interpret`
  returned eager's results. The second repro renders the same
  `jnp.argmax(load, axis=1)`.

  ```python
  out[tile_n] = torch.argmax(x[tile_n, :], dim=-1).to(torch.int32)
  ```

  It is eager's under `pallas-interpret`. Argmin and rows with NaN were
  not run on a TPU.
- Since: on `main` when this entry was added, by its code: the argreduce
  is the same `jnp.argmax`/`jnp.argmin` there. It was not run there on a
  TPU (no TPU was at hand, and upstream's Pallas argreduce test,
  `test_argmin_reduction`, takes random rows without ties); the entry
  was recorded on the maintainer's decision without that run.
- Why deferred: a first-index form changes the generated code and timing
  of every Pallas argreduce. Only a TPU can judge it, since
  `pallas-interpret` already returns eager's indices.
- Pinned by: `test/test_pallas.py`,
  `test_tpu_argmax_returns_the_last_of_equal_maxima`, on a TPU only:
  the plain argmax above (`pallas_argmax_reduction`) on these rows, each
  row that repeats its maximum held to the last position of the maximum
  (127 for the row of -inf, the measured index) and each other row to
  eager's index; its message gives the kernel's and eager's indices of
  the rows that differ. Under `pallas-interpret`,
  `test_argmax_reduction_returns_the_first_of_equal_maxima` holds the
  same kernel on these rows to eager's indices.

## integer-operation-with-an-unsigned-index-is-typed-unsigned

- Area: Triton, `index_dtype=torch.uint32` and `torch.uint64`, integer
  element-wise operations with a loop index or tile `begin` operand
  (`InductorLowering.input_asts`).
- What is wrong: the index is a Python int to the program but has the
  index type in Triton's code. Under UInt64,
  `out[j] = torch.maximum(x[j] * i, y[j])` with Int64 `x[j]` of -3, `i`
  of 5 and `y[j]` of 100 stores -15 for eager's 100, and `x[j] < i` reads
  the element unsigned. `-3 // 2` is 9223372036854775806 with PyTorch
  2.16.0a0 and is refused with 2.14.1. A loop-carried `value = x[j] * i`
  is refused under UInt64, and the floor division is refused under
  UInt32. Measured on a B200 with Triton 3.9.0. An index from 2**63 is
  read unsigned where eager wraps it.
- Since: on `main` when the entry was added (reproduced at 1b187725a).
- Why deferred: an Int64 cast of the index fixes these cells but turns
  `xf[0] * (i + 1)` at index 2**63 + 5 from eager's 1.38e19 to -1.38e19.
  A narrower cast for index dtypes up to 32 bits turned 108 of 1,320
  interpreter cells right and 14 into refusals (`m // (j + 1)`, `m` of
  2**63 + 5). The reading is a language decision raised with the user.
- Pinned by: `test/test_unsigned_index_operand.py`:
  `test_signs_beside_a_uint64_root_index_are_read_unsigned`,
  `test_a_floor_division_by_a_uint32_root_index_is_refused` and
  `test_an_index_from_2_to_the_63_is_read_unsigned`.

## computed-integer-below-zero-beside-an-unsigned-index

- Area: Triton, unsigned `index_dtype`, integers computed from a loop
  index by subtraction or signed floor division (`SympyExprLowering`).
- What is wrong: with index `i` of a nested grid and int argument `m`,
  `3 - i`, `i - 1` and `m // (i + 1)` are written over the unsigned
  device name. Triton refuses them at any index value ("Cannot perform a
  binary operation between an unsigned tensor and a negative scalar", or
  different signedness for the division). Measured on a B200. Under
  UInt32 and UInt64 all five index forms are refused (30 cells). Under
  UInt8 and UInt16 only a nested grid with a step argument is refused (6
  cells). The CPU interpreter refuses the root grid's statements under
  UInt32 and UInt64.
- Since: on `main` when the entry was added (reproduced at 1b187725a).
- Why deferred: under UInt64 no 64-bit type holds both a negative
  difference and an index from 2**63. Under narrower dtypes the measured
  Int64 reading fixes these but turns 14 working cells into refusals. It
  waits on the decision in
  `integer-operation-with-an-unsigned-index-is-typed-unsigned`.
- Pinned by: `test/test_unsigned_index_operand.py::test_a_computed_integer_below_zero_is_refused_under_uint32_and_uint64`.

## int-argument-typed-by-its-value-on-triton

- Area: Triton, int arguments in device code as operands of integer
  element-wise operations and in computed integers
  (`helion/_compiler/inductor_lowering.py`).
- What is wrong: Triton types a number argument by its launch value,
  Int32 where it fits, UInt64 from 2**63 and Int64 between. With `n` of
  2**30, `fout[0] = xf[0] + (n + n)` wraps at 32 bits and stores
  -2147483648.0 for eager's 2147483648.0 (10 cells). With `m` of
  2**63 + 5 and an Int64 `xi[0]` of 3, `xi[0] < m` is 1 for eager's 0,
  and floor division and maximum are unsigned too (16 cells). Measured
  on a B200 with PyTorch 2.16.0a0 and Triton 3.9.0, and in Triton's CPU
  interpreter. With PyTorch 2.14.1 Triton refuses the floor division.
- Since: on `main` when the entry was added (reproduced at 1b187725a).
- Why deferred: the type is fixed at launch, after the text is written.
  An Int64 cast makes both rows eager's but turns `xf[0] * (n + 1)` at
  2**63 + 5 from 1.38e19 to -1.38e19, and changes the code of every
  kernel with an int argument.
- Pinned by: `test/test_unsigned_index_operand.py::test_an_int_argument_is_computed_with_in_the_type_of_its_value`.

## looped-reduction-over-a-symbolic-stop-near-int32-on-triton

- Area: Triton, Gluon and TileIR, rolled reductions (`reduction_loops`)
  over a symbolic extent under 32- or 64-bit index dtypes, the automatic
  one included. Not 8- or 16-bit index dtypes, nor multi-element
  `torch.max` or `torch.min` kernels, which take the host's bounds.
- What is wrong: the loop is `tl.range(0, n, _REDUCTION_BLOCK_1)` with a
  counter typed by `n` at launch. With `x = a.expand(-1, n)`,
  `reduction_loops=[256]` and `x[tile_m, :].sum(-1)`, the sm_100 PTX
  compiled on the CPU for n = 2**31 - 1 uses `add.s32` and `setp.lt.s32`,
  so the counter wraps to -2**31 and the loop does not end. Without
  static shapes, an argmax over
  `a.expand(-1, 1 << 33)[row, s : (2**27 + 1) * s]` with `s` of 32
  computes `134217728 * s` in int32 as 0. Triton's CPU interpreter
  (Triton 3.9.0) returns 2147483647 per row for eager's 0.
- Since: on `main` when the entry was added (reproduced at 148b6d980).
- Why deferred: host-computed bounds change every such loop and compiled
  slower. On a GB300 pretuned rms_norm at 2048 x 16384 took 39.36 µs
  against 29.12 and 28.74, and layer_norm at 8192 x 5120 took 45.50 µs
  against 41.41 and 40.51. Fixing the computed extent alone changes
  other kernels' PTX and SASS, which nobody has timed.
- Pinned by: `test/test_reduction_strategy.py::test_a_looped_argmax_over_an_int_argument_keeps_its_loop`
  and
  `test/test_reduction_strategy.py::test_a_looped_norm_over_a_dynamic_size_keeps_its_loops`
  (the loop to the extent under the 32- and 64-bit index dtypes), and
  `test/test_reduction_strategy.py::test_a_computed_symbolic_extent_comes_from_the_host`
  (the extent that device code computes under the automatic index
  dtype); `test/test_reduction_strategy.py::test_torch_max_over_a_symbolic_extent_takes_the_hosts_bounds`
  holds the kernels with `torch.max` out of it.

## where-arms-of-two-dtypes-selected-in-the-device-languages-promotion

- Area: mixed-dtype `torch.where` in the common lowering on Triton,
  Gluon, TileIR and Pallas outside the supported dataflow below. Metal and FlyDSL continue
  to use device promotion. CuTe converts both arms in its own lowering.
- What is wrong: an Int8 tile beside a UInt8 tile should select in Int16.
  Triton instead selects in UInt8. For example, in a tile over three
  elements, with Int8 `a = [-3, -5, -7]`, UInt8 `b = [201, 202, 203]`,
  Int32 `y = [4, 100, 0]` and an Int64 output, this still stores
  `[202, 252, 204]` for eager's `[202, -4, 204]` on a B200:

  ```python
  for t in hl.tile(y.size(0), block_size=4):
      out[t] = torch.where(y[t] > 50, a[t], b[t]) + 1
  ```

  A 0-d tensor beside a tile of the same category can likewise
  select in the wider device dtype where eager keeps the tile's
  dtype. A Float32 element of 0.3 beside an 8-bit float tile selected
  0.3 for eager's 0.3125 on Triton. Four 8-bit float cases failed to
  compile in its CPU interpreter. The original Float16 tile and Float32
  element probes with a wider store now pass.

  The Triton lowerings and Pallas convert an fp16 arm beside a bf16 one
  in every selection. Mixed byte arms and scalar/tile pairs within the
  integer (signed types and UInt8) or floating
  (fp16, bf16, fp32 and fp64) category they convert in chains of selections over loads
  and simple integer arithmetic on a load with a literal. Readers
  must be covered selections, stores, conversions or sums, including
  padding masks before a sum. Triton's scalar callbacks for reductions
  and 1-D scans also promote the arms.
- Since: reproduced at `1b187725a`. The example with the addition
  reproduced on a B200 before and after the load and reader checks.
- Why deferred: an arbitrary operand may be held wider than its traced
  dtype, and a reader may rely on that. Narrowing a coordinate of 32768
  to UInt8 loses it, and narrowing Int64 to Int8 under an outer UInt8
  select turns -3 into 253. General support needs each operation's
  representation and each reader's promotion on each backend.
- Pinned by: `test/test_where_device_promotion.py` covers mixed loads,
  integer wrapping, a nested reader and a padded sum on Triton.
  `test_where_rounds_scalar_before_widening` covers Pallas. None for
  the remaining arithmetic reader.

## triton-function-of-a-constant-fill-is-the-compilers

- Area: Triton backend, a libdevice function of a fill constant such as
  `torch.full_like(v, 5.3)`.
- What is wrong: The compiler folds the function of a `tl.full` constant
  to the correctly rounded fp32. Eager uses the device's result, which differs
  by one unit in the last place for some `torch.rsqrt` and `torch.exp` inputs.

  ```python
  for tile in hl.tile(x.size(0)):
      v = x[tile]
      out[tile] = torch.rsqrt(torch.full_like(v, 5.3))
  ```

  stores 0.4343722462654114 where eager has 0.434372216463089.
  `torch.exp` of a fill of 0.7 stores 2.0137526988983154 for eager's
  2.0137529373168945. Measured on a B200 against CUDA eager. A tensor
  operand with the same number (`torch.rsqrt(v * 5.3)`) matches eager.
  Other numbers, 16-bit fills and functions of several operands were
  not measured.
- Since: on `main` when this entry was added, for `torch.rsqrt` and
  `torch.exp` of a fill.
- Why deferred: A fix passes the fill as a launch value instead of a
  literal. That changes the generated code of every Triton kernel with a
  function of a fill and trades the correctly rounded value for the
  device's. It needs a census and device measurements.
- Pinned by: none.

## integer-number-stored-into-an-fp8-tensor

- Area: stores and fills of `float8_e4m3fn` or `float8_e5m2` tensors
  with int arguments or values past the largest finite value (448 and
  57344), Triton and CuTe backends.
- What is wrong: in `for tile in hl.tile(out.size(0)):` with `out` of
  one of the two dtypes, on the Triton backend `out[tile] = n`
  (`n: int`) does not compile, whatever `n` holds, and neither does
  `out[tile] = 449` for
  `float8_e4m3fn` or `out[tile] = 57345` for `float8_e5m2`: the store
  hands the integer to Triton, which converts a float to an fp8 type and
  no integer (`CompilationError: ... cannot cast int32[...] to <...,
  fp8e4nv>`, from Triton's compiler for an NVIDIA target, without a
  GPU). Eager stores the argument's value where the dtype holds it
  (`out[0:2] = n` is 3.0 for 3) and refuses an integer past the dtype
  (`RuntimeError: value cannot be converted to type c10::Float8_e4m3fn
  without overflow`). A number written within the dtype's finite values,
  an integer or a float, is stored as eager stores it.

  A float past the largest finite value, written or a float argument,
  compiles and is stored as Triton converts it, where eager refuses it
  as it refuses the integer (PyTorch 2.13 and 2.14 store what a tensor's
  conversion gives instead): on a B200, 60000.0, 1e9 and an infinity
  are 448.0 in `float8_e4m3fn`, which has no infinity, and in
  `float8_e5m2` 60000.0 is 57344.0 and 1e9 an infinity (a float number
  stored there is an infinity from 61440 on, as a converted element
  is). Below compute capability 8.9 under Triton 3.7 and 3.8 the
  conversion into `float8_e5m2` is made in the kernel instead, with
  the same values; a written number past fp32's range, which Triton
  holds as an fp64 value, is converted to fp32 first (1e100 is an
  infinity).

  A fill follows the store. With an int argument,
  `hl.full([tile], n, dtype=out.dtype)`, `torch.full_like(out[tile], n)`
  and `torch.where(flags[tile], n, out[tile])` do not compile, whatever
  `n` holds (the same `cannot cast`), and neither does an expression of
  int arguments (`n + 1`); eager fills with the argument's value where
  the dtype holds it and refuses an integer past the dtype. With a
  float argument past the dtype the fill compiles and has the value
  that the store of such an argument has. `hl.full` also takes an
  element of a float16, bfloat16 or float32 tensor
  (`hl.full([tile], y[0], dtype=out.dtype)`), which it converts as the
  elements of a tensor are converted to the dtype, where eager's
  `torch.full` takes the element as a number and refuses one past the
  dtype: on a B200 an infinity of a float16 or float32 `y` fills
  `float8_e4m3fn` with 448.0, and 60000.0 of a float32 `y` fills
  `float8_e5m2` with 57344.0. A rounding of a float argument that
  fills the tile (`torch.sym_int(s)`) is converted in the same way:
  for 1e9 it is 448.0 in `float8_e4m3fn` and an infinity in
  `float8_e5m2`, where eager refuses the integer.
  A fill with a number that is written past the dtype, and `hl.full`
  with an element of a tensor of another dtype (float64, a bool or
  integer dtype, the other fp8 dtype), are refused by name
  (`BackendUnsupported: ... a fill of a torch.float8_e4m3fn tensor
  with 449.0, which is past the largest finite value of the dtype`):
  neither reaches this entry.

  On the CuTe backend the written integer past the dtype compiles and
  is stored where eager refuses it: on a B200, 449 is 448.0 and 100000
  a NaN in `float8_e4m3fn`, 57345 is 57344.0 and 100000 an infinity in
  `float8_e5m2`. An integer written within the dtype is right there.
- Since: on `main` when this entry was added; reproduced at `9f249f95a`,
  where the CuTe backend generates the same module for these stores,
  and where the floats past the dtype are stored as well (the same
  values, but 57344.0 for 1e9 in `float8_e5m2`). The fills with an int
  argument do not compile at `9f249f95a` either. There `hl.full` with an
  element of a float16, bfloat16 or float32 tensor compiles and fills
  as Triton converts the element (448.0 for an infinity in
  `float8_e4m3fn`, and 57344.0 in `float8_e5m2`, where eager fills with
  the infinity), and a fill with a rounding of a float argument fills
  with the argument (448.0 and 57344.0 for 1e9).
- Why deferred: an argument's value is not known when the kernel is
  compiled, and generated code cannot refuse it at run time. Converting
  the argument gives every integer past the dtype a value where eager
  refuses: the question that
  `atomic-number-operand-outside-the-targets-dtype` leaves open for the
  store into an integer tensor, whose answer also covers the float
  argument, which compiles today and is converted. A written integer
  past the dtype has no value in eager; refusing it by name is that
  same decision for the store, since a written float past the dtype
  compiles today. A fill's int argument is the store's question. An
  element or a rounding past the dtype is the float argument's: the
  kernel does not know the value when it is compiled, and it converts
  it.
- Pinned by: `test/test_triton_narrow_floats.py`,
  `test_an_integer_past_an_fp8_dtype_is_stored_as_it_is_written` (the
  written integer under Triton),
  `test_a_float_stored_into_float8_e5m2_is_an_infinity_from_61440_on`
  (the float store under Triton),
  `test_an_int_argument_that_fills_an_fp8_tile_is_written_as_it_is`
  (the fill with an int argument),
  `test_a_value_that_fills_an_fp8_tile_is_converted_as_an_element_is`
  and
  `test_a_rounding_that_fills_an_fp8_tile_is_converted_as_an_fp64_element_is`
  (the fill with an element and with a rounding),
  `test_a_fill_with_a_number_past_an_fp8_dtype_is_refused` and
  `test_an_element_that_triton_does_not_convert_is_refused` (the two
  refusals),
  `test_each_kind_of_value_converted_to_e5m2_equals_eager_at_the_ties`,
  `test_the_conversion_to_e5m2_made_in_the_kernel_equals_eager_in_the_interpreter`
  and
  `test_a_float_tunable_converted_to_e5m2_in_the_kernel_is_converted_from_fp32`
  (a written 1e100 stored into `float8_e5m2` as an infinity, in the first
  a float argument of -1e10 filled and stored as one, in the third a float
  tunable of 1e100; the last two where the conversion is made in the
  kernel, below compute capability 8.9 under Triton 3.7 and 3.8).

## sum-of-negative-zeros-is-negative-zero

- Area: CuTe, full rows of negative zeros in a floating sum or mean.
  The analogous Metal reduction has not been measured.
- What is wrong: for 128 float32 values of -0.0, a tile of 128 and
  `out[t] = x[t].sum()`, CuTe on B200 stores -0.0 where eager
  stores +0.0. Triton and Pallas now include the positive-zero
  identity.
- Since: reproduced on `b4cc1b1e8`.
- Why deferred: the CuTe reductions include warp, staged and
  fused implementations. Preserving the sign across all of them
  changes generated math for working kernels and requires timing
  each schedule separately. The Metal path needs MPS validation.
- Pinned by: none. Adding `cute` to the backends of
  `test_float_sum_starts_with_positive_zero` reproduces the failure.

## per-thread-stepped-grid-takes-a-thread-axis

- Area: per-thread planning (CuTe and Metal) of a nested `hl.grid` with
  a number step other than 1 and automatic threads, in
  `plan_per_thread_loop_strategy` and `PerThreadNDTileStrategy`.
- What is wrong: The grid's block is sized by its step. The planner and
  the strategy read that size as elements to spread over threads, so
  the grid takes a thread axis that its loop does not index.

  ```python
  for i in hl.grid(x.size(0)):
      for j in hl.grid(0, 5, 2):
          out[i, j] = x[i, j]
  ```

  CuTe launches `block=(2, 1, 1)` and every thread runs the whole loop.
  The step also shares a sibling's axis, moves a nested tile one launch
  axis out, and counts in the thread budget. `hl.grid(4, -1, -2)`
  beside a tile with `block_sizes=[8, 2]` is refused with a launch axis
  of -2. Stored values were right in 110 CuTe kernels run on a CPU
  model of the threads. Metal code was rendered only. Nothing ran on a
  device.
- Since: on `main` when the entry was added (reproduced at be339aaf5).
- Why deferred: A strategy that gives the block an extent of 1 was
  measured on 118 kernels against `main`. On CuTe it refused 8 kernels
  that compile today and changed the launch in 58. The planner's
  readers and `_normalize_collective_sibling_threads` must change too,
  which needs device timings and Metal hardware.
- Pinned by: `test/test_stepped_grid_under_tile.py::test_a_cute_stepped_grid_takes_a_thread_axis_of_its_step`
  holds the launch of two threads under a root grid and the refusal of
  the descending grid beside a tile.

## cute-impure-asm-repeats-on-threads-of-an-axis-it-does-not-index

- Area: CuTe backend, a statement with
  `hl.inline_asm_elementwise(..., is_pure=False)` that does not index a
  launch thread axis with several threads per block (a nested tile's
  axis or a stepped grid's).
- What is wrong: Every thread of a block runs every statement, and an
  impure asm has no guard, so it runs once per thread of the axis.

  ```python
  for tile in hl.tile(x.size(0)):
      for j in hl.grid(0, 128, 1):
          out[tile, j] = hl.inline_asm_elementwise(
              "mov.f32 $0, $1;", "=f,f", [x[tile, 0]],
              dtype=torch.float32, is_pure=False, pack=1,
          )
      for k in hl.tile(x.size(1)):
          out2[tile, k] = x[tile, k]
  ```

  With 32 x 128 tensors and `block_sizes=[32, 2]` the launch is
  `block=(32, 2, 1)` and the asm runs 8,192 times for the loop's 4,096.
  Measured on a CPU model of CuTe's threads that counts the calls, not
  on a device. With no grid, the asm ahead of the nested tile runs 64
  times for 32. `hl.grid(0, 128, 64)` with `block_sizes=[8, 2]`
  launches `block=(8, 64, 1)` and runs it 4,096 times for 64. The
  stored values are right.
- Since: on `main` when the entry was added (reproduced at be339aaf5).
- Why deferred: Later statements that every thread runs read the asm's
  value, so the asm, the store and the statements between them need one
  owner, with no barrier that a thread can skip (`add_thread_barriers`).
  That changes generated code that is right today. Refusing the
  statement would newly refuse kernels that compile on `main`.
- Pinned by: none.

## cute-conversions-of-fp8-tensors

- Area: CuTe backend, conversion of integer, float16, bfloat16 and
  float32 tensors to `float8_e5m2` (`.to` or a store), and scans of
  `float8_e4m3fn` elements.
- What is wrong: On a B200, `out[tile] = x[tile].to(out.dtype)` and
  `out[tile] = x[tile]` saturate at +57344 or -57344 for values of magnitude
  at least 61440, including infinities, preserving the sign, where eager's
  `x.to(out.dtype)` gives the infinity. The conversion is
  `cvt.rn.satfinite.e5m2x2.f32`, which saturates. Affected sources are
  float16, bfloat16, float32, int32, int64, uint32 and uint64. Float64
  sources, written numbers, integer conversions in a register program and
  operands reread by a folded matmul take the infinity as eager does.
  Separately,
  `hl.associative_scan(larger, x[tile_r, tile_c], dim=0)` over
  `float8_e4m3fn`, with `larger` a `torch.where` on `.float()` compares,
  fails with `CompilerDiagnosticError` (NVVM backend, `arith.uitofp`).
  The same scan over `float8_e5m2` compiles.
- Since: on `main` when this entry was added: the CuTe backend converts
  to `float8_e5m2` with the same instruction at `9f249f95a`, and its
  scan of `float8_e4m3fn` elements is the same statement there and at
  `0e2971df2`.
- Why deferred: The conversion sits in `dtypes.cute_cast_text` and in
  the packed store `vec_utils._store_fp8_vec`, which matches the scalar
  text. A select in the first breaks packet stores (four failures in
  `test_persistent_row_store_is_one_fp8_packet`), and a vector select
  needs CuTe device timing. The scan depends on
  `compares-and-float-tests-of-fp8-tensors`.
- Pinned by: `test/test_cute_fp8_vector_store.py::test_cuda_fp8_conversion_packets_match_scalar`
  checks saturation for both signs. No test pins the scan failure.

## cute-if-branch-load-slots

- Area: CuTe backend, `load_eviction_policies` slots of kernels with an
  `if` that block sizes decide, from `ConfigSpec.memory_op_facts` and
  `DeviceIR.config_memory_op_facts`, and the seeds that read them. The
  streaming-input and row-stream-retention seeds take their slots from
  the loads that their config's code lowers
  (`cute_row_stream_retention._code_load_facts`).
- What is wrong: The facts number the loads of both branches. CuTe
  emits the live branch alone, so every load behind the `if` has an
  earlier slot in the code than its fact gives, and a policy set at a
  fact's slot lands on a later load.

  ```python
  for tile_m, tile_n in hl.tile([m, n]):
      scale = b[tile_n]
      if tile_n.block_size > 64:
          scale = scale + s[tile_n]
      out[tile_m, tile_n] = x[tile_m, tile_n] * scale[None, :] + b[tile_n][None, :]
  ```

  At `block_sizes=[8, 32]` the facts give `b` slot 0, `s` slot 1, `x`
  slot 2 and the second `b` slot 3. The code has three loads, and
  `load_eviction_policies=["", "", "first", ""]` puts the policy on the
  second load of `b` instead of `x` (rendered on the CPU). Triton emits
  both branches and matches the facts.
- Since: on `main` when this entry was added; the docstrings of
  `memory_op_facts` and `config_memory_op_fact_pairs` name it.
- Why deferred: A fix renumbers the slots in the code or in the facts.
  Either changes which loads existing configs reach, pinned configs and
  autotune caches among them, and the seeds must be measured again on a
  GPU. A renumbering in the code also has to reach `_code_load_facts`.
- Pinned by: `test/test_better_benchmark_polish.py`
  (`test_a_pick_that_lowers_an_if_has_no_load_moves`).

## triton-explicit-range-scans-lose-the-logical-lane-domain

- Area: Triton scans over a load indexed by a non-power-of-two
  `hl.arange`, their reductions and indexed memory operations.
- What is wrong: In `for row in hl.grid(x.size(0))` with
  `cols = hl.arange(5)` and `v = hl.load(x, [row, cols])`,
  `hl.associative_scan(torch.maximum, v, 0, reverse=True)` on negative
  inputs folds trailing zero padding lanes into the live suffix. On a
  GB300 against eager, 20 elements were wrong at 4 by 5 and 800 at 4 by
  200. All 1,024 matched at 4 by 256. With
  `p = hl.cumprod(v, 0, reverse=True, dtype=torch.int32)` feeding
  `hl.atomic_add(counts, [row, p], p)`, a row of ones performs zero
  updates where five are due, and eight on a runtime-selected
  `hl.full([5], 1, torch.int32)` branch. A reverse BF16 sum over five
  negative zeros returned positive zeros on the GB300.
- Since: reproduced on main at `3bf38e354`, and on the same GB300 with
  the BF16 and stack-padding corrections present.
- Why deferred: The scan, its consumers and indexed effects must share
  a logical lane domain through value and control-flow merges. One
  fixed mask cannot cover a runtime branch between a five-lane scan and
  an eight-lane factory, and a scan-input identity alone adds three
  wrong updates to the correct zero row.
- Pinned by: the strict expected failure
  `test/test_padded_range_reduction.py::test_reverse_scans_of_the_range_match_eager`
  covers reverse products feeding reductions.

## triton-padded-factory-shapes-reach-indexed-effects

- Area: Triton logical tensor shapes for indexing, atomics and their
  consumers.
- What is wrong: inside `for row in hl.grid(counts.size(0))`, create
  `idx = hl.full([3], 0, torch.int32)` and add 1 with
  `old = hl.atomic_add(counts, [row, idx], 1)`. Reference mode performs
  three additions and `old.numel()` is three. Compiled Triton uses four for
  both. With a loaded zero scalar `delta`, `idx + delta` also gives four
  destinations. A subtraction can therefore hide two wrong fours on main.
  With a zero scalar `v = x[row]`, a bare
  `hl.atomic_add(hits, [row, torch.stack((v, v, v)) + 1], 1)` likewise
  performs four additions at column one. An unused assignment has the
  same live effect. On a seven-initialized target the compiled result
  is eleven and the reference result is ten.
  With a one-column table and `i = torch.stack((v, v, v))`, a raw
  `hl.load(table, [row, i])` or `hl.store(table, [row, i], 7)` can
  instead fail compilation. The singleton pointer's broadcast still
  requests a non-power-of-two width of three. A zero-valued input
  `v` has three valid copies of the one column in the reference.
  Returning a row minimum from a zero-add atomic on a row initialized at
  seven gives seven. Masking only the fourth write would leave its returned
  word undefined. The caller's bare or unused assignment must retain the
  same live effect.
  The physical suffix of a five-value literal reverse product whose three
  padded inputs are twos is `[8, 4, 2]`. A separate physically padded
  factory address can add all three and contribute 14 beyond the live
  eager sum. The literal scan returns the correct five live products and
  retains those original physical words.
- Since: the four additions, four-element reported result and derived
  factory shapes reproduce at `cf3ff1757` and on GB300. The direct versus
  derived and direct versus result-size differences remain zero on this
  revision; an isolated write-only mask changed them to minus one.
- Why deferred: A local write mask changed a correct row minimum from
  seven to zero and a correct subtraction. The logical geometry must be
  carried through factory padding, address arithmetic, reductions and
  shape queries, and raw stack load and store still need a value-domain
  proof.
- Pinned by: none. Direct effect counts, returned values, physical suffixes
  and their separate eager references were measured on GB300.

## triton-for-loop-variable-lost-behind-a-while-loop

- Area: a pass of Triton's own (`tritongpu-remove-layout-conversions` of
  Triton 3.9.0), behind the code that Helion generates; the Triton backend.
- What is wrong: a `for` loop loses a variable that it computes, behind a
  `while` loop whose results nothing needs, if it refers to one of them as
  the value that its first pass replaces. With `x` fp32 of 64 elements:

  ```python
  for tile in hl.tile(x.size(0)):
      a = x[tile]
      b = a + 1
      steps = hl.full([], 0, dtype=torch.int32)
      while steps < 2:
          a = b
          steps = steps + 1
      for _ in range(3):
          a = b
          b = b * 2
      out[tile] = a
  ```

  `out` is `x + 1`, what the `while` loop leaves in `a`, in 64 of 64 rows,
  where reference mode has `4 * (x + 1)` (a B200, block sizes 1, 8 and 32).
  The generated code says what the kernel says, and Triton's frontend
  carries both variables through the `for` loop. The same loops in plain
  Triton are wrong as well: the pass takes the variables of the `while` loop
  for unused, `steps` in its condition too, which is `true` behind the pass.
  Later passes drop that loop, and `a` from the `for` loop. With a `for` loop
  in the place of the `while` loop the kernel is right, and so it is if the
  second loop reads `a`, or may have no pass (`range(n)`). CuTe is right.
- Since: on `main` when this entry was added.
- Why deferred: the defect is in Triton. A new SSA value for `a`, as
  `name_loop_starts_apart` gives one to other loop variables, does not help:
  the select folds ahead of the pass. `a = tl.zeros_like(a)` ahead of the
  `for` loop does, in most of the programs tried in plain Triton. It would
  change the code of other loops than those, and takes a rule of its own for
  which of them need it.
- Pinned by: none.

## triton-loop-variable-lost-beside-a-snippet

- Area: the loops of a kernel with a snippet of `hl.inline_triton` that is
  more than one expression of names, constants and unary and binary
  operators, with its arguments filled in, such as one with a statement, a
  call or a comparison (`helion/_compiler/triton/loop_starts.py`,
  `is_arithmetic`); the Triton and Gluon backends.
- What is wrong: Triton's frontend takes a loop variable for unchanged if
  the first pass gives it the value that it has ahead of the loop.
  `name_loop_starts_apart` gives such a variable a start of its own, but not
  in these kernels. With `x` fp32 of 64 elements:

  ```python
  for tile in hl.tile(x.size(0)):
      value = x[tile]
      last = value
      for _ in range(3):
          last = value
          value = value + 1
      out[tile] = hl.inline_triton(
          "total = {0} + 1\ntotal", args=(last,), output_like=last
      )
  ```

  `out` is `x + 1` in 64 of 64 rows (a B200), where the source says `x + 3`.
  With the snippet `{0} + 1` it is right. A loop in the snippet itself
  loses its variable in the same way, as in plain Triton.
- Since: on `main` when this entry was added.
- Why deferred: the pass has to know what Triton makes of each statement:
  which names it changes, which hold a tuple, what it does not compile. It
  knows that for the forms of the code that Helion generates. A snippet can
  use all of Triton's language, so it takes a model of all of the frontend.
  A start in a wrong place does not compile (`tl.where` of a tuple), or it
  brings triton-for-loop-variable-lost-behind-a-while-loop to a kernel that
  is right.
- Pinned by: `test/test_triton_loop_starts.py::test_a_snippet_beyond_arithmetic_keeps_the_code_of_its_kernel`.

## triton-scalar-view-rank-in-scan-combines

- Area: dtype promotion after a rank-changing view in a multidimensional
  Triton scan combine. The varying-lane and scalar indexing failures
  previously listed here are fixed.
- What is wrong: scan int32 rows `[256, 1]` along dim 1 with two rows per
  tile. Set `v = a | b` in the combine. Eager ends in 257 on both rows
  of a full tile and 1 on a single row or tail, where `v.squeeze(0)`
  removes the row dimension. Triton ends in 1 for every row with
  `(v.byte() | v.squeeze(0)).int()` and 257 for every row with
  `torch.where(v == 0, v.byte(), v.squeeze(0)).int()`.
- Since: reproduced at `161507efc` and on `main` at `21ea95a4c` in
  Triton's CPU interpreter, including a three-row input. At the latter
  revision both results hold with dtype assertions on or off.
- Why deferred: tracing on a single row fixes arithmetic dtypes too
  early, while Triton promotes the two arms of `where` itself. A correct
  lowering must track the live slice rank for each configuration and tail.
- Pinned by: `test/test_padded_range_reduction.py::test_scalar_combine_inputs_preserve_eager_promotion`
  checks the full two-row `where` case. No pin for the wrong results.

## triton-singleton-tail-value-is-not-broadcast-to-every-write

- Area: Triton indexed writes from a partial tile to a factory with a
  larger declared width.
- What is wrong: For `x = [0, 0, 0, 0, 7]`, iterate
  `hl.tile(5, block_size=4)` and run
  `hl.atomic_add(counts, [hl.full([4], 0, torch.int32)], x[tile] + 1)`.
  On the second iteration reference mode broadcasts 8 to four valid
  positions, so the total is 36. Compiled Triton contributes
  `[8, 1, 1, 1]`, so the total is 15. Reproduced on GB300 against
  reference execution.
- Since: reproducible on main at `cf3ff1757` and on the same GB300 with the
  literal scan producer correction.
- Why deferred: The source becomes a singleton on one runtime iteration
  while the address keeps its full physical width. The write lowering
  must tell that broadcast from an ordinary partial tile and distribute
  the live value. Truncating the destination would drop updates.
- Pinned by: none. The nonzero five-element example was reproduced on
  GB300 and compared with reference execution.

## second-holder-reads-the-rebound-value

- Area: code generation for the merge behind a loop or branch (`_phi` in
  `helion/language/_tracing_ops.py`, which makes two values one variable
  with `merge_variable_names`); measured on the Triton and CuTe backends
  at the default config: a loop or branch that rebinds a name of a tensor
  whose value has a second holder, in a kernel whose device code updates
  a tensor in place (`CompilerState.updates_in_place`): any, also in a
  function that it calls. In such a kernel also a `while` loop whose body
  swaps or rotates values behind a branch or a loop, of different tensors
  too. And, in any kernel, a `while` loop that rebinds a
  name of a tensor and that has a read of another name that holds the same
  tensor, itself or in a container (a tuple, a list or a dict). That goes by
  the source of the loop: a read in an arm that the config rules out counts,
  one of another item of the container, and an assignment in an arm, whose
  other arm hands the old value on. So it does with `reduction_loops` set, as
  a row that a `while` loop uses stays persistent.
- What is wrong: the merge behind a loop or branch makes the old and the
  new value of a name that the statement rebinds one variable, which the
  statement writes. A second holder of the old value that is read later
  gets a variable of its own (`GraphInterpreter._shares_a_rebound_variable`),
  but not in these kernels, as an update in place may have to reach it.
  There it reads the statement's value. With `x` fp32 of m x n:

  ```python
  for tile in hl.tile(m):
      other = x[tile, 1] * 2
      other += 1
      e = x[tile, 0] + 0.0
      c = e.detach()  # or: (c,) = (e,)
      for j in hl.grid(n):  # or: if flag[0] > 0:
          e = e * 0
      out[tile, 0] = c + other
  ```

  `out[:, 0]` lacks `x[:, 0]` in 8 of 8 rows, with the loop and with the
  branch on both backends (a B200, on a random 8 x 6 input). With
  `other = other + 1` in the place of the update it is right, and so are
  `c = e.clone()` and `c = e` in either kernel.

  A `while` loop that reads one tensor by two names does the same in every
  kernel, if it rebinds one of them. With `x` fp32 of 64 elements:

  ```python
  for tile in hl.tile(x.size(0)):
      a = x[tile]
      (b,) = (a,)  # or: b = a.float()
      step = hl.full([], 0, dtype=torch.int32)
      while step < 3:
          b = b + a
          step = step + 1
      out[tile] = b
  ```

  `out` is `8 * x` on both backends (a B200), where eager mode has `4 * x`:
  each pass adds the new `b`. With a `for` loop it is right, and so it is with
  `b = a`, `a.clone()` or `a.detach()`, and if the `while` loop does not read
  `a`. A loop starts from a copy of such a tensor (`WalkDeviceAST._start_apart`).
  A `for` loop gets it ahead of the trace of its body. The body of a `while`
  loop is traced with the tensors from ahead of the loop: it may ask `b is a`,
  itself or in a function from outside the kernel, or update `b` in place,
  which `a` has to see. Its copies are made behind the trace, when the graph
  does not tell any more which name a statement read.

  So does a loop that reads only `pair[1]` of `pair = (a, 2 * a)`, or of
  `pair = {0: a, 1: 2 * a}`: with
  `b = b + pair[1]` twice, `100 * a + b` is `505 * x`, in eager mode
  `105 * x`.

  In a kernel that updates a tensor in place, the values that a loop's body
  leaves in one variable also join what its names held ahead of the loop.
  With `x` fp32 of 64 elements:

  ```python
  for tile in hl.tile(x.size(0)):
      v, w, saved = x[tile], x[tile] * 2, x[tile] * 3
      other = x[tile] + 0.0
      other += 1
      for _ in range(2):
          total = v + w + saved
          v, w = total, total.clone()
          saved = w.detach()
      out[tile] = v + w + saved + other
  ```

  `out` is `82 * x + 1` on both backends (a B200), where eager mode has
  `55 * x + 1`: the first pass reads one value for the three names. With
  `saved = w` the clone gets a variable of its own (`_results_apart`). Here
  a view of the clone is a result as well, and an update of either has to
  reach the other, so the two have to be told from `total` together.

  In such a kernel, a `while` loop whose body swaps two values behind a
  branch or a loop is wrong too. With `x` fp32 of 64 elements and `flag` a
  one-element tensor:

  ```python
  for tile in hl.tile(x.size(0)):
      a, b = x[tile], x[tile] + 10
      other = x[tile] + 0.0
      other += 1
      step = hl.full([], 0, dtype=torch.int32)
      while step < 3:
          if flag[0] > 0:
              a, b = a + 1, b + 2
          a, b = b, a
          step = step + 1
      out[0, tile], out[1, tile], out[2, tile] = a, b, other
  ```

  With ones for `x` and `flag`, `a` and `b` are 7 and 6 on both backends (an
  H100), where eager mode has 16 and 5: each pass starts with `b = a`. Without
  `other += 1` the two results get variables of their own
  (`WhileLoopGraphInfo._move_results`). A kernel with an update keeps them as
  they are, as two names of a loop may hold one tensor there, `a = b.detach()`
  in place of the swap. The merges then make one variable of the copies that
  the body has of them, also the merges of a later or an outer loop, and an
  update of either copy has to reach the other.

  And an update in place can miss a name that eager mode updates. With `x`
  fp32 of 64 elements:

  ```python
  for tile in hl.tile(x.size(0)):
      v, w = x[tile] * 2, x[tile] * 3
      for _i in range(2):
          if flag[0] > 0:
              t = x[tile] + 1
              v, w = t, t.detach()
          else:
              s = x[tile] + 2
              v, w = s, s.detach()
      for _j in range(3):
          v += 1
      out[tile] = 100 * v + w
  ```

  With `flag[0] = 1`, CuTe has `100 * (x + 4) + (x + 1)` in 64 of 64 rows (a
  B200), where eager mode has `101 * (x + 4)`: an arm gives `w` a variable of
  its own, which the second loop does not change. On Triton `v` and `w` are
  one variable there, and the result is right.

  The copy that `c = e` makes is wrong where the statement updates the
  tensor in place: in eager mode `c` is a second name of that one tensor
  and sees the update. With `x` fp32 of m x n and `flag` a one-element
  tensor:

  ```python
  for tile in hl.tile(m):
      e = x[tile, 0] + 0.0
      for j in hl.grid(n):
          c = e
          if flag[0] > 0:
              e.add_(1.0)
          out[tile, 2] = c
      out[tile, 1] = e
  ```

  `out[:, 2]` differs from reference mode in 8 of 8 rows where the branch
  is taken, on both backends (the same device and input), and `out[:, 1]`
  is right; with `e = e + 1.0` in the place of the update both columns
  are right.
- Since: on `main` when this entry was added.
- Why deferred: a kernel means what eager mode does, where an update in
  place reaches every name and view of the tensor. The compiler has to know
  which names hold one tensor for that, through copies, views, the merges
  of loops and branches and every call, for a function outside the kernel
  also from its source. That is a change of its own. Until then the
  statement is left as it is wherever an update in place may reach the
  value. The `while` loop takes another way to trace its body: one that
  records which name each statement reads, where the tracer goes by the
  tensor, and that answers `b is a` as eager mode does.
- Pinned by: `test/test_control_flow.py::TestControlFlowJoins::test_an_update_in_place_leaves_shared_variables_alone`
  (a kernel that updates in place keeps one variable), and
  `test_a_while_loop_moves_no_value_where_a_tensor_is_updated_in_place` in
  the same class.

## tile-index-written-by-a-loop-or-branch

- Area: code generation for the merge behind a loop or branch (`_phi` in
  `helion/language/_tracing_ops.py`, `merge_variable_names`) and for a
  tile's index (`tile_index` in `helion/language/tile_ops.py`, which
  hands out the tile's own index variable); measured on the Triton and
  CuTe backends at the default config, which indexes by pointer on
  Triton: a loop or branch inside a tile loop that rebinds a name of the
  tile's index or updates it in place.
- What is wrong: the index of a tile is a tensor whose variable the
  generated code reads itself, for the loads and stores of the tile that
  address by it: Triton's pointer indexing, which is the default, and the
  CuTe code measured here. (By reading, a `tensor_descriptor` access and
  a `block_ptr` access take their offsets from the tile's offset,
  `BlockedSubscriptIndexing.create`, and not from the index's variable;
  neither was measured.) The merge behind a
  loop or branch makes the old and the new value of a name one variable.
  So a statement that rebinds a name of the index, by an assignment or by
  an update in place, writes the index's variable, and every such load
  and store of the tile behind the statement works on the rows that the
  statement left there. A name is the index's variable when it holds the
  index handed on by a helper or a tuple target,
  `tile.index.to(tile.index.dtype)`, a view (`tile.index.detach()`), what
  `index.copy_(index)` returns, a copy that is lowered to its operand's
  variable (`clone`, `** 1`, `torch.round`, `floor`, `ceil`, `trunc`,
  `torch.cat([index])`), or a tensor that the index is copied into
  (`c.copy_(tile.index)`). `index = tile.index` alone is refused when a
  loop or branch assigns the name (`CannotModifyHostVariableOnDevice`),
  and not when it calls an in-place method on it (`index.mul_(0)`), which
  writes the variable as well. With `def same(value): return value`
  outside the kernel, `x` fp32 of m x n and `out` created as zeros:

  ```python
  for tile in hl.tile(m):
      index = same(tile.index)
      for j in hl.grid(n):
          index = index * 0  # or: index *= 0
      out[tile, 0] = x[tile, 1]
      out[tile, 1] = index.to(torch.float32)
  ```

  Every store of the tile lands in row 0: 7 of 8 rows of `out[:, 0]`
  differ from reference mode, with either spelling, on both backends
  (generated code at the default config, executed on the CPU, Triton in
  its interpreter and CuTe thread by thread through scalar stand-ins for
  the DSL, on a random 8 x 6 input), and the same 7 rows with
  `if flag[0] > 0: index = index * 0` where the branch is taken.

  A second name of the index is on the same variable. With
  `index, other = pair(tile.index)` (`def pair(value): return value,
  value`), `index *= 0` in the loop and `out[tile, 1] =
  other.to(torch.float32)`, the same 7 rows of `out[:, 0]` are wrong.
  With the reversal of the tile's rows in an arm (`index.mul_(-1)`, then
  `index.add_(m - 1)`), the tile's loads and stores work on a permutation
  of its rows, so `out[:, 0]` is right, and `other` is wrong in 8 of 8
  rows where the arm is taken: it holds the row that the lane now works
  on, where reference mode has the reversal.

  With values outside the tensor (`index = index + 100`, `index += 100`,
  `index.add_(100)` in the statement) those loads and stores address
  memory that is not the tensor's, and nothing checks them. On the CPU
  the process ends by a signal or does not end, an error of some class is
  raised, or Triton's interpreter returns what it read; none of these
  programs was run on a device.

  Over a generated family (23 ways a name comes to hold the index; eight
  spellings of a change to zero: an assignment, an augmented assignment,
  an in-place method, `torch.Tensor.mul_(index, 0)`, `out=`, a slice
  assignment, a function that updates its parameter, with and without
  assigning its result; a loop, an arm, a `while` loop, an arm inside a
  loop, a loop inside an arm and straight-line code; both backends, two
  paths, executed as above): 978 of 4416 results have a wrong element in
  the tile's own load and store. With the reversal in the place of the
  zero (an assignment, an augmented assignment, in-place methods), 124
  of 1656 results are wrong, each in a second name. And of 207 programs
  with values outside the tensor (the same three spellings in a loop, an
  arm and a `while` loop), each run in a process of its own, 192 address
  memory outside it.
- Since: on `main` when this entry was added.
- Why deferred: the statement has to stop writing the index's variable,
  and no rule for one statement does that without turning results wrong
  that are right today. A statement that writes a permutation of the
  tile's rows into the index's variable, as the reversal above, moves the
  tile's loads and stores and every name on that variable together: each
  lane works on another row of the tile, with the names holding that row,
  which is the kernel without the statement. This kernel is right today
  on both paths, on both backends:

  ```python
  for tile in hl.tile(m):
      index = same(tile.index)
      other = index
      if flag[0] > 0:
          index.mul_(-1)
          index.add_(m - 1)
      out[tile, 0] = x[tile, 1]
      out[tile, 1] = (index * ((m - 1) - index)).to(torch.float32)
      out[tile, 2] = other.to(torch.float32)
  ```

  In reference mode `other` is the tensor that the arm reverses, so row i
  of `out[:, 2]` holds m - 1 - i. In the generated code the assignment
  `other = index` makes a copy of the value, which an update in place of
  `index` does not reach, so `other` keeps i. That is a second defect of
  `main`, on both backends: in eager mode the two names are one tensor
  (with `e` a tensor of the tile, `c = e` and then `e.add_(x[tile, 1])`
  leave `c` with the old value in 8 of 8 rows, where reference mode has
  the update). The lane stores `other` into the row that the arm moved it
  to, m - 1 - i: the two defects cancel. A copy that takes the statement
  off the index's
  variable stops the tile from moving, the lane stores i into row i, and
  8 of 8 rows of `out[:, 2]` are wrong where the arm is taken. Four fixes
  were built and measured on the family above and on programs written
  against each of them, and each turned results wrong that are right
  today: a tensor of its own for the index behind its node, which its
  names share while the tile reads the index, in two forms (42 results of
  five programs, the kernel above among them; 60 results of seven
  programs and 12 of the family's); a copy for the statement where
  nothing else reads the index's tensor or no update in place reaches it
  (21 results of a set of eleven programs and 12 of a generated set of
  126); and a copy for the statement only in a kernel that has one name
  of the index from its node to the end (32 results of five programs: a
  second statement, on a clone of the first one's result or inside its
  body, then writes the copy's variable beside a second name). So a fix
  has to decide for the kernel as a whole which values are the tile's
  index and which are tensors of their own: the IR has to keep a tile's
  index and its copies apart from where they are made, which is a
  redesign of how tracing and the merges of loops and branches name them,
  and it needs the decision of the second defect above, which is the
  user's and has not been taken: whether a second name of a tensor sees
  an update in place, as in eager mode, or holds the copy that the
  assignment makes today. Refusing the
  statement instead, with an error where a merge would write a tile's
  index variable, turns kernels into errors that compile and are right
  today, the kernel above and every rebinding that changes no value among
  them; how many kernels have such a merge is a census that was not
  taken.
- Pinned by: none.

## while-loop-reduction-binding-dropped-when-rolled

- Area: `DeviceFunction.dead_code_elimination`, Triton and CuTe with
  `reduction_loops` set, and CuTe argmax at its default config.
- What is wrong: A `while` loop that binds its carried variable directly
  to a reduction of a row that it loads loses that binding. The elimination
  runs ahead of the final rename, finds no read of the result's own name and
  deletes its statement. With `x` fp32 of 8 x 3 x 64 and `out` of 8 rows, run
  this.

  ```python
  for rows in hl.tile(x.shape[0]):
      last = hl.zeros([rows], dtype=x.dtype)
      steps = hl.full([], 0, dtype=torch.int32)
      while steps < 3:
          last = x[rows, 1, :].amax(-1)
          steps = steps + 1
      out[rows] = last
  ```

  At `block_sizes=[4]`, `reduction_loops=[16]`, `out` differs from
  reference mode in 8 of 8 rows, also with `.sum(-1)` and `torch.argmax`,
  on Triton's CPU interpreter and on CuTe on a B200. With
  `reduction_loops` unset all are right except CuTe's argmax.
- Since: on `main` when this entry was added.
- Why deferred: Counting reads per rename group was built and withdrawn
  after three review rounds. It turns kernels of
  `second-holder-reads-the-rebound-value` wrong that are right today, and
  each guard for them proved incomplete.
- Pinned by: none.

## loop-beside-an-update-in-place

- Area: kernels whose names share variables (`CompilerState.names_share_variables`):
  something updates a value in place, or a `while` loop changes a tensor that it reads
  by two names (second-holder-reads-the-rebound-value). There a loop or a branch that
  changes any value: `ReductionRoller.start_new_graph` where a reduction rolls (Triton
  and CuTe, with `reduction_loops` set or by the default config: at 64 rows CuTe from 33
  to 256 columns and above 1,024, Triton on an H100 above 16,384), `merge_equal_values`
  (CuTe) and `DeviceIR.keep_rebound_values` (CuTe, and Triton with `epilogue_subtile`).
- What is wrong: What is read behind the loop or the branch can have the new value for
  the old one. With `x` fp32 ones of 64 x 65, on a GB300:

  ```python
  for row in hl.tile(x.size(0)):
      first = x[row, 0] + 0.0
      first += 1
      v = x[row, :]
      p = v - v.amax(-1, keepdim=True)
      q = v - v.amax(-1, keepdim=True)
      a, b = v, v * 2
      before = b * 4
      for _ in range(3):
          b = a * 0.5
          a = a + 1
      later = b + before
      for _ in range(2):
          p, q = p * 2, q + 1
      out[0, row] = a.sum(-1) + first
      out[1, row] = later.sum(-1)
      rows[row, :] = p + q * 3
  ```

  - The sweep of the second sum runs the first loop again. It loses `a = a + 1` and
    computes `before` from the new `b`: `out[1]` is 162.5 for 617.5, on both backends
    with `block_sizes=[1], reduction_loops=[16]` and on CuTe at the default config.
  - CuTe computes `p` and `q` once and gives them one variable: `rows` is 8 for 6 at
    both configs. The loop may also be what updates a value: `p` and `q` two sums
    `v.sum(-1)` over 32 ones and `for _ in range(2): p += 1` make `p + q` 68 for 66.

  A rewrite can let a later node read a value from ahead of the loop. With `x` fp32 and
  `y` fp16, ones of 64 x 64:

  ```python
  for i, j in hl.tile([x.size(0), x.size(1)]):
      first = x[i, j] + 0.0
      first += 1
      a, c = y[i, j], x[i, j] * 3
      wide, total = a.float(), x[i, j] * 2 + c
      for _ in range(2):
          a, c = a + 1, c + 1
      out[0, i, j] = (wide * y[i, j].float()).half() + a
      out[1, i, j] = total
      out[2, i, j] = c + first
  ```

  - CuTe multiplies `a` in place of `wide`: `out[0]` is 6 for 4 at the default config.
  - With `block_sizes=[16, 16], epilogue_subtile=2` the pieces of the second store
    compute `total` from the new `c`: `out[1]` is 7 for 5 on both backends.

  Without the updates in place all of these are right.
- Since: on `main` when this entry was added.
- Why deferred: In such a kernel two names of one value have one variable: an update in
  place has to reach both, and of a `while` loop the graph does not tell which name the
  body read. So a view of `q` reads what the loop gives `q`
  (second-holder-reads-the-rebound-value), and with a variable of its own for `p` or
  `q` kernels go wrong that are right today because the two errors cancel, as
  `same = q[:, :]` ahead of `if flag > 0: q = -p` and `p - same` behind it. Nothing
  tells yet which names an update has to reach.
- Pinned by: none. `test_a_repeated_loop_in_a_kernel_with_an_update_in_place` and
  `test_a_while_loop_that_reads_a_tensor_by_two_names_stays_as_it_is` hold kernels of
  both kinds that are right.

## rolled-reduction-bound-by-a-for-loop-or-a-branch

- Area: `ReductionRoller` and `control_flow_parent_entries`, Triton and
  CuTe with `reduction_loops` set, and CuTe at every config for the `for`
  loop.
- What is wrong: A reduction that a `for` loop or branch binds directly
  to its carried variable is rolled with the sweep around the statement.
  With `x` fp32 of 8 x 3 x 64 and `out` of 8 rows, run this.

  ```python
  for rows in hl.tile(x.shape[0]):
      last = hl.zeros([rows], dtype=x.dtype)
      for step in hl.grid(x.shape[1]):
          last = x[rows, step, :].amax(-1)
      out[rows] = last
  ```

  On Triton at `block_sizes=[4]`, `reduction_loops=[16]`, `last` combines
  over all steps and `out` differs from reference mode in 8 of 8 rows
  (CPU interpreter). CuTe refuses the kernel at either config with
  `BackendUnsupported` from `_loop_carry_slots`. The branch form, a `.sum(-1)`
  bound under `if take > 0` with integer argument `take = 1`, reads an unbound
  name when
  rolled, giving `UnboundLocalError` in Triton's interpreter and
  `NameError` in the CuTe DSL.
- Since: on `main` when this entry was added.
- Why deferred: Refusing the roll was built and withdrawn with the fix of
  `while-loop-reduction-binding-dropped-when-rolled`. Its second-holder
  guard was incomplete, and it also refused branches with a config-known
  test that compile and are right today.
- Pinned by: `test/test_rolled_control_flow.py::test_a_for_loop_that_binds_a_reduction_is_refused_by_name`
  (CuTe's refusal).

## shared-holders-keyed-per-path

- Area: Call keys in `helion/runtime/kernel.py`
  (`_nested_fast_dispatch_key`, `_specialization_key`), every backend,
  for nested tuples or lists that share holders.
- What is wrong: A shared holder is keyed and walked once per path, so
  key time and size double with each level of sharing. No result is
  wrong, but a call with enough levels does not return.

  ```python
  level = [1.5]
  for _ in range(16):
      level = [level, level]  # 17 lists, 2**16 paths to the number

  def scale(t, held=level):
      return t * 3.0

  kernel(x, scale)  # the kernel: `out[tile] = fn(x[tile])`
  ```

  Measured on CPU without compiling at 10, 14 and 16 levels. With the
  list as the default above, the fast key takes 1.5 ms, 27 ms and 0.35 s
  per call, and the key's repr has 96 thousand, 1.5 million and 6.2
  million characters. With the list as the kernel's own argument the
  fast key takes 2.4 ms, 43 ms and 0.18 s.
- Since: on `main` when the entry was added.
- Why deferred: The key nests as the value nests, so it is as large as
  the unfolding, and Python's `hash` visits every path too. Sharing
  structure across keys, comparison, hashing and the repr
  (`CacheKeyBase.stable_hash`) is a redesign of the key.
- Pinned by: none.

## dataclass-field-never-assigned

- Area: argument keys and typing in `helion/runtime/kernel.py`, every
  backend, for a dataclass with an unassigned `init=False` field.
- What is wrong: The call below raises AttributeError for the unset field
  before a key exists, although nothing reads the field. Eager runs the
  function.

  ```python
  @dataclasses.dataclass(eq=False)
  class Options:
      scale: float = 2.5
      later: object = dataclasses.field(init=False)

  def scaled(t, options=Options()):
      return t * options.scale

  kernel(x, scaled)  # the kernel: `out[tile] = fn(x[tile])`
  # AttributeError: 'Options' object has no attribute 'later'
  ```

  As a default the error comes from the generated `__hash__` in
  `_constant_key`, from `_contains_tensor` or from
  `_input_fragment_aliases`, depending on how the object hashes. As an
  argument it comes from the `"dataclass"` entry of
  `_specialization_extractors`. Measured on CPU with nothing compiled, 44
  of 44 calls raise under Triton and CuTe. On a B200 the default, a
  default list and a default tuple raise.
- Since: on `main` when the entry was added.
- Why deferred: reading the field with a `dataclasses.MISSING` default is
  no fix. For a default, reading it so in the walks for fragments and in
  `_contains_tensor`, and catching the hash's AttributeError, makes the
  call return with the default keyed by its identity (an `eq=False`
  object's own equality is its identity): the key reads none of the
  object's fields. Measured with those changes in place: `held.scale = 3.0`
  between two calls leaves the key equal, and the second call returns the
  first call's result in 24 of 24 forms (the four kinds, the unset field
  first and last, the default, a default list and a default tuple), where
  the call raises today. A key that reads the fields of what a default
  holds, as the key of a default that has one does, is not enough either.
  With such a key for these defaults the call after a change is wrong
  where it raises today in 52 of the 56 kinds of default that hold a part
  which that key does not read, on a B200 under Triton and CuTe (the four
  kinds of dataclass, the unset field first and last, by seven kinds of
  part, the part changed between two calls: a NumPy array of numbers, a
  writable and a read-only `memoryview`, an instance, an enum member, a
  container of the user's own, an attribute of the object outside its
  fields; the other 4 raise `ValueError`, a writable `memoryview` in a
  dataclass that is hashed by its fields). And with a key only where every
  part of the default keys by value, the attribute outside the fields, set
  between two calls, still leaves the key equal in 8 of 8 kinds. The body
  reads such an object through its class and through the metadata of the
  functions it holds as well (kinds (1) and (2) of
  `function-argument-key-misses-baked-values`), so no key of it reads all
  that the kernel bakes, and a sound fix is the fix of those kinds. For an
  argument the read moves the error from one function that types an
  argument field by field to the next: the key has no extractor for a field
  without a value (`TypeError: unsupported argument type`); given one,
  `_walk_input_tensors` raises on the field; with that read, the bind
  raises in `CompileEnvironment.to_fake`, which has no fake value for it.
  `TypeInfo.from_example`, `_has_unspecialized_numeric_value`, the
  container identities (`helion/_compiler/container_identity.py`) and the
  autotuner's reads of a record's fields (`_record_field_values` in
  `helion/autotuner/accuracy.py`, `record_fields` in
  `helion/autotuner/kernel_args.py`) read every field as well. A fix
  decides what such a field is in each: a key, so that assigning the field
  later is a new specialization; a dataclass type without the attribute; a
  fake that leaves it unset. That changes how defaults are keyed and how
  arguments are typed, and is no local correction.
- Pinned by: none.

## modules-of-one-name-are-found-by-name

- Area: kernels and functions of two modules with one name, every backend
  (`HostFunction.global_scope_origin` and `import_from_module`, the `import`
  in generated code, `_function_key`, `_register_source_module`).
- What is wrong: a program can load two files as `rows`, or one file twice.
  `sys.modules` has the second module from then on, and code of the first one
  is looked up there as well:
  - A kernel of the first module raises an InternalError (`AssertionError`) when
    it is bound. One that was bound before and compiles now reads the globals of
    the second module, without an error.
  - With `def shift(v): return v + BIAS` in both files, `kernel(x, first.shift)`
    and `kernel(x, second.shift)` share a binding, which has the `BIAS` of the
    first: the key of a function is its code object, and the two are equal.
    `kernel(x, second.shift, first.shift)` has the `BIAS` of the second twice.
  - `import pkg.rows` gives the attribute of the package. A second `pkg.rows`
    that a program loads by its path reads the globals of the first one.
  - A worker that runs the jobs of two kernels keeps the first file that it got
    as `rows`.

  All were reproduced on the CPU, the first three with CuTe and Triton.
- Since: on `main` when the entry was added.
- Why deferred: a kernel has to keep its module, and each later step has to take
  it from there and not by its name: the `import` in the code, which
  `torch.compile` and exported files load by themselves, the key that every
  call with a function argument builds, and the files that a search ships.
- Pinned by: none.

## function-argument-key-misses-baked-values

- Area: keys of a function passed as a kernel argument (`_function_key`,
  `_constant_key`, fast dispatch key, prepared guard) in
  `helion/runtime/kernel.py`, every compiling backend.
- What is wrong: A kernel bakes what its trace reads through a function
  argument's defaults and cells, and the key reads less, so a later call
  silently reuses the stale kernel. With `def fn(x, tile, d=scale)`
  returning `x + d.value`, setting `scale.value = 5` after a first call
  with 2 still gives `x + 2`, where reference mode gives `x + 5`. Missed
  kinds are (1) attributes, (2) function metadata such as `__name__`,
  (3) dict entry order and `1` versus `1.0` keys, (4) elements of
  object-free NumPy arrays, `memoryview` items and user containers,
  (5) values more than 100 holders deep. Measured on a B200 under Triton
  and CuTe, 68 of 1,358 cells are wrong for kinds (1) and (3), none with
  `HELION_INTERPRET=1`. Kinds (2), (4) and (5) were each wrong in
  separate runs.
- Since: on `main` when the entry was added.
- Why deferred: A project of its own, since the specialization key, the
  fast dispatch key and the prepared guard must agree on every read.
  Attribute reads drew new findings in each of four review rounds, a byte
  digest costs 37 milliseconds for 64 MiB per call, and the
  attribute-reading version slowed the fast key of a plain closure from
  3.86 to 4.36 microseconds.
- Pinned by: `test/test_fast_dispatch_key.py::TestFastDispatchKey::test_attribute_of_a_default_is_not_in_the_key`
  (`"The attribute set in place is the key it was."`, `"The element of a
  NumPy array set in place is the key it was."`, `"The cell of a helper
  below 2,000 nested deques rebound is the key it was."`).

## lifted-function-reads-a-cell-type

- Area: function kernel arguments traced with lifted closure cells
  (`helion/_compiler/lift_closures.py`), every compiling backend.
- What is wrong: During tracing a number in a closure cell is a symbolic
  scalar (`torch.SymInt`, `torch.SymFloat`, `torch.SymBool`), not an
  `int`, `float` or `bool`. A body that tests the cell's type silently
  takes a different branch than eager from the first call. With `fn`
  returning `x + (2 if isinstance(k, float) else 5)` and `k = 1.0` in a
  cell, the kernel returns `x + 5` and reference mode `x + 2`. Measured
  on a B200 under Triton and CuTe, the 8 of 14 forms where eager answers
  True are wrong, including `type(k) is float` and numbers in a tuple or
  list. None is wrong with `HELION_INTERPRET=1`.
- Since: on `main` when the entry was added.
- Why deferred: Baking the number compiles a kernel per value, which
  changes generated code and compile count for closures that work today.
  `torch.SymFloat` is no subclass of `float`, and `k.__class__` and
  `match` class patterns cannot be replaced through the lifted
  function's builtins.
- Pinned by: none.

## pallas-jax-local-output-writeback-needs-an-adapter

- Area: Pallas JAX output writeback and ordinary Torch output allocation
  for an initialized local tensor that is returned or rebound.
- What is wrong: The kernel below returns `[17, 17, 17, -73]` for an
  int32 input on the ordinary Torch entry. With a JAX int32 input its
  `jax_fn` raises an assertion at the launcher's in-place output
  writeback, because the fresh `y` is a plain Torch tensor without an
  adapter.

  ```python
  @helion.kernel(backend="pallas", config=helion.Config(block_sizes=[]))
  def write_three(x):
      y = torch.full((4,), -73, dtype=x.dtype, device=x.device)
      for t in hl.tile(3, block_size=1):
          y[t] = 17
      return y
  ```

  A fully written `y: torch.Tensor = torch.empty(...)` raises the same
  assertion on static and dynamic JAX bindings, while the unannotated
  form passes. Separately, the unannotated `y = torch.empty(...)` then
  `y = torch.full((4,), -73, ...)` loses the final `-73` on static and
  dynamic Torch and JAX.
- Since: reproduced on `main` at `03d1bdecc` using CPU Mosaic.
- Why deferred: The JAX host wrapper needs an owner for the initialized
  array whose identity survives writes, returned views and later
  launches, and the existing adapter tracks caller arguments. A trial
  that admitted annotated assignments fixed both JAX bindings but lost a
  correct suffix word on six normal Torch bindings.
- Pinned by: `test/test_pallas.py::TestPallasJaxFn::test_jax_fn_rebinds_inplace_output`
  covers the working caller-owned case. The four-word fresh factory above
  and both annotated factory spellings were checked separately.

## pallas-consecutive-root-grids-branch-in-python

- Area: Pallas program dispatch for two consecutive top-level loops.
- What is wrong: A width-128 tile loop adds one to a 256-element int32
  input, then a second width-128 tile loop adds two to a 128-element
  input. The generated program branches in Python on
  `pl.program_id(0) < 2`, and all three loop modes raise
  `TracerBoolConversionError` during JAX tracing. A second independent
  root with a stepped child, such as `hl.grid(0, 12, step=4)`, fails the
  same way, while each single root returns the expected words alone.
- Since: reproduced on main `dc131531b` in the Pallas CPU interpreter.
  On `03d1bdecc`, a literal four-row root and a second root using
  `hl.grid(0, 12, step=4)` raised the same tracer error. Each single
  root returned the expected words independently on CPU Mosaic.
- Why deferred: Root dispatch also controls each operand's window.
  Replacing the branch by two `pl.when` guards still adds one twice to
  each of the 256 words of the first input, since both inputs get
  whole-array BlockSpecs. A fix needs branch-local root coordinates and
  transfers, or separately ordered launches.
- Pinned by: none.

## pallas-ordered-carry-needs-contiguous-groups-in-row-order

- Area: Pallas `pallas_loop_type="fori_loop"`, the ordered carry of a
  jagged row tile (`ordered_carry.emit_carry_store`) with groups that are
  not contiguous or not in row order.
- What is wrong: A carried store writes whole blocks of rows with 0 in
  rows the group does not own, and one saved window of S rows gives a
  neighbour's rows back. Nothing checks that the saved window is the one
  the next group begins in.

  ```python
  for g in hl.grid(starts.shape[0]):
      s, e = starts[g], ends[g]
      for st in hl.tile(s, e):
          for dt in hl.tile(0, D):
              val = jagged[st, dt]
              out1[st, dt] = val + 1.0
              out2[st, dt] = val + 2.0
  ```

  For the kernel above, groups `[0, 3)` then `[17, 20)` add row 1 into
  rows 17 and 18 (184 for 172). Groups out of row order zero an earlier
  group's rows, so `[8, 11)` then `[0, 3)` leaves rows 8 to 10 at 0. The
  table below gives the result per group order.

  ```
  groups as they run     input        upstream main        with the check
  [0,3) [17,20)          either       rows 17, 18 wrong    right
  [8,11) [0,3)           either       rows 8 to 10 are 0   rows 8 to 10 are 0
  [16,19) [0,3) [21,24)  equal rows   right                rows 16 to 18 are 0
  [16,19) [0,3) [21,24)  rows differ  rows 16 to 18 wrong  rows 16 to 18 are 0
  [8,11) [0,3) [12,14)   equal rows   right                rows 8 to 10 are 0
  [8,11) [0,3) [12,14)   rows differ  rows 8 to 10 wrong   rows 8 to 10 are 0
  [0,3) [40,45) [5,8)    equal rows   right                right
  [0,3) [40,45) [5,8)    rows differ  rows 0 to 2 wrong    rows 0 to 2 wrong
  ```

  Each line holds for `out1` and `out2`, with `jagged` of 32 x 128
  (48 x 128 in the last two lines) and `block_sizes=[16, 128]`, where S
  is 8. Equal rows means a tensor of ones, and rows differ means
  `10 * r + 1` in row `r`. Measured under `pallas-interpret`, and nothing
  ran on a TPU. Groups from one offsets tensor are contiguous and right.
- Since: on `main` when this entry was added.
- Why deferred: The ranges are data, so compile time cannot refuse them
  without refusing correct kernels with separate begin and end tensors.
  The check that remembers the carry's window, the table's last column,
  fixes the first form and breaks two kernels that are right today.
  Fixing out-of-order groups is a redesign of the carry.
- Pinned by: none.

## pallas-tile-loop-over-part-of-a-dim

- Area: Pallas backend, all loop types (root grid, `fori_loop`,
  `emit_pipeline`), an `hl.tile` loop over part of a dim that its tile
  indexes. Measured under `pallas-interpret`, TPU status not known.
- What is wrong: a wrong result without an error.

  ```python
  for t in hl.tile(5):       # x and out of 12 elements, out zeros
      out[t] = x[t] + 1.0
  ```

  writes `out[5:8]` as well at a block size of 4, and `out[5:12]` at a
  block size of 128. The load is 0 past the loop's end, and the store
  writes its whole block (`out[pl.ds(offset_0, _BLOCK_SIZE_0)] = v_1`,
  `out[:] = v_1[:12]`), so the elements between the loop's end and the
  block's end get what the statement computes from 0. The same store
  written `hl.store(out, [t], x[t] + 1.0, extra_mask=True)`, which
  upstream main at 9252655f2 refuses, compiles at the commit that adds
  this entry as the plain store, with the same elements wrong (3 of 12 at
  a block size of 4, 7 of 12 at 128). Under a flattened loop
  (`flatten_loops`) a gather is not selected by the loop's mask
  (`codegen._tile_of_a_flattened_loop`):
  `out[:, a, b] = x[hl.arange(2), a, b]` under `hl.tile([8, n])`, blocks
  of 8 and 128, x and out of (2, 8, 128), called with n = 100, writes x
  into columns 100 to 127 (448 of 2,048 elements), on upstream main at
  9252655f2 as here.

  ```python
  for t in hl.tile(b, e):    # two int arguments, called with 2 and 6
      out[t] = x[t] + 1.0
  ```

  reads and writes elements 0 to 3 in place of 2 to 5, and writes the
  rest of the block as above. Where a BlockSpec tiles the dim, or one
  block covers it, the tile is addressed as `:`, which is the block that
  starts at 0 or at `pid * block`: the loop's begin reaches the tile's
  mask only.

  On upstream main at a2f18c2d0. One loop, 78 cells (the bounds two int
  arguments, one int argument, numbers, a size less 2, 2 to a size; the
  default block size, 4 and 128; static and dynamic shapes): 60 are
  wrong, and the 18 that are right are a loop over the whole dim and an
  `hl.grid`. `hl.tile(2, 6)` at a block size of 4 is right: the range is
  a whole number of blocks, addressed with `pl.ds`. Nested loops, 36
  cells with such a loop as the inner or the outer one, under the three
  loop types: 26 are wrong and 10 raise an error of JAX about a shape. A
  load alone (a sum over the tile) is right when the loop begins at 0,
  and wrong when it does not and the dim is addressed as `:`
  (`hl.tile(b, e)` called with 2 and 7 sums elements 0 to 4).

  A zero-based inner `emit_pipeline` loop can store a prefix of
  whole blocks with fixed-size transfers. In
  `test/test_pallas_load_store.py::TestPallasVmemScalarLoad::test_pipeline_under_negative_root_grid`,
  two blocks of 16 update the first 32 of 40 rows and the last eight
  stay intact. A partial final block within a longer output still needs
  a dynamic transfer size, which JAX's CPU interpreter cannot trace.
- Since: on `main` when this entry was added.
- Why deferred: The fix redesigns tiling. A tile must be addressed by
  its loop's begin, which takes the dim out of BlockSpec tiling, and
  stores must merge under the tile's mask. That changes generated code
  of working kernels, and its padding and DMA order need a TPU.
- Pinned by: none.

## pallas-output-block-revisited-after-other-blocks

- Area: Pallas BlockSpec of a written tensor
  (`PallasBackend._compute_block_spec_info`,
  `_pallas_build_block_specs`) whose block index ignores a multi-step
  grid dim behind a faster one. Measured under `pallas-interpret` and
  in CI on a TPU v7x.
- What is wrong: a wrong result without an error.

  ```python
  for tile_bh, tile_m in hl.tile([batch * heads, rows], block_size=[1, None]):
      b = tile_bh.begin // heads
      h = tile_bh.begin % heads
      out[b, h, tile_m, :] = x[tile_bh.begin, tile_m, :]
  ```

  With `x` of (8, 256, 128), `out` of (2, 4, 256, 128) and a block size
  of 64, `out` is blocked by the row tile alone (`_block_spec_info`
  `((None, None, 64, None), (None, None, 1, None))`) and the grid (8, 4)
  runs the row tile fastest. Each program writes back its whole block,
  the 64 rows of every head, so the rows of the other heads get what the
  buffer held: 14 of the 32 (head, 64-row) tiles are wrong, rows 0 to 127
  of heads 0 to 6, on upstream main at fd96941c2. The same with `out`
  given to the kernel (an in-place output). Right: the same kernel with
  the row tile slowest (`loop_orders=[[1, 0]]`, or the tile written
  `hl.tile([rows, batch * heads], block_size=[None, 1])`), where
  consecutive programs share a block that no program comes back to; and
  a kernel whose every program writes its whole block
  (`out[:, :, tile_m, :] = x4[:, :, tile_m, :] + 1.0` under the first
  grid), which comes back to each block and rewrites it whole. In CI a
  TPU v7x (the job test-tpu-py3.12-pytorch-nightly-pallas-tpu) ran the
  root form of examples/fp8_attention.py, which stores
  `out[b, h, tile_m, :]` under
  `hl.tile([batch_heads, seq_len], block_size=[1, None])`, and failed
  test_fp8_attention with 3676 of 131072 elements outside its tolerance.
  JAX's TPU interpreter (`pltpu.InterpretParams`) refuses such an output
  block as one that the grid revisits.

  In the suite, under `pallas-interpret` (`test/test_pallas*.py` and
  `test/test_examples.py`), two kernels have such an output.
  `helion_flex_attention_kernel` stores its (B, H, M) `lse` one head per
  grid step in a block of every head (`((1, None, 128), (0, None, 2))`
  under the grid (2, 4, 2)): test_flex_attention and
  test_flex_attention_block_mask, which check the attention output, pass,
  and test_flex_attention_block_mask_lse, which checks the `lse`, is an
  expected failure on Pallas for this reason. The `out` of
  `helion_mamba2_chunk_scan_kernel` is blocked by the batch alone under
  the grid (8, 1, 1, 2, 4), and test_mamba2_chunk_scan passes there.
- Since: on `main` when this entry was added.
- Why deferred: The launcher sees the BlockSpec, not each program's
  stores, so a refusal would reject kernels that rewrite their whole
  block and are right. Changing grid order, BlockSpecs or aliasing
  alters VMEM use and timing of working kernels, which only a TPU can
  judge.
- Pinned by: test/test_examples.py::TestExamples::test_flex_attention_block_mask_lse,
  an expected failure on Pallas. examples/fp8_attention.py keeps its loop
  form on the Pallas backend (`_fp8_attention_kernel_pallas`), whose
  output is one block that no program leaves.

## pallas-slice-shorter-than-its-traced-range

- Area: Pallas backend, every loop type, a slice with a device-computed
  bound (`x[b:b + n]`) where Python's slice is shorter than `n`.
  Measured under `pallas-interpret`, no TPU run.
- What is wrong: Silent wrong result. The range keeps its traced length
  `n`, and `gather._rows_of_index` gives positions past Python's stop no
  row, so they load 0 and store nothing.

  ```python
  for p in hl.grid(1):  # x and out of 6 elements
      b = p - 7
      out[hl.arange(b + 1, b + 3)] = x[b : b + 2]
  ```

  `x[-7:-5]` is `x[0:1]`, which eager broadcasts into rows 0 and 1 of
  `out`. Here the range loads `[x[0], 0]` and row 1 gets 0. A max or a
  mean over such a slice also takes the 0. In a table of 146 such
  cells, 136 are wrong.
- Since: on `main` when this entry was added: the kernel above and the
  table's 136 cells are wrong on main d69cfe6b5.
- Why deferred: Python's length is a run-time value and the trace holds
  one length. No fill value fits every reader, since a broadcast wants
  the element, a sum wants 0 and a max wants the dtype's smallest value.
  A fix needs a run-time mask that reductions and broadcasts honor, and
  a refusal would reject slices that are right.
- Pinned by: `test_a_clipped_slice_keeps_its_traced_length` of
  test/test_pallas_gather_tile_mask.py, which holds the kernel's 0 in row
  1 under the three loop types.

## pallas-int-argument-arithmetic-wraps-at-32-bits

- Area: Pallas backend, every loop type, sums and products of a
  kernel's int arguments in device code, computed in int32. Measured
  under `pallas-interpret`, no TPU run.
- What is wrong: a wrong result without an error where such a sum or
  product passes int32 and a tensor takes it.

  ```python
  for tile in hl.tile(x.size(0)):
      out[tile] = x[tile] + n * m
  ```

  With a float32 `x` of ones, `n = 50000` and `m = 100000` every element
  is 705032704.0 where eager gives 5000000000.0: the product modulo
  2**32. `70000 * 70000` gives 605032704.0 for 4899999744.0, and
  `x[tile] + (n + m)` with `n = m = 2000000000` gives -294967296.0 for
  4000000000.0. Into an int32 tensor `out[tile] = n * m` stores 605032704
  for `70000 * 70000`, where eager's assignment raises. Measured under
  `pallas-interpret` on main at 9f249f95a, with static and with dynamic
  shapes; nothing ran on a TPU.

  The numbers themselves are refused where int32 does not hold them: the
  call raises for an int argument of 2**31 or more ("value cannot be
  converted to type int32 without overflow") and for an int64 tensor
  ("Pallas/TPU does not support torch.int64 tensors"). The gap is the
  arithmetic of arguments that each fit.

  A plain store of such an expression into a float tensor,
  `out[tile] = n * m`, raised on main when the kernel was launched
  (``Invalid dtype for `swap` ``) and compiles since a store converts a
  scalar to the tensor's dtype: it is right while the result fits int32
  and has the wrapped number past it, as the form above has. So has the
  store written `hl.store(out, [tile], n * m, extra_mask=True)`, which
  upstream main at 9252655f2 refuses (8 of 8 elements wrong for
  `50000 * 100000`, as the plain store here).
- Since: on `main` when this entry was added.
- Why deferred: JAX computes on 32-bit integers by default. Python's
  result needs `jax_enable_x64`, which changes every other number, or a
  wider form of each int argument. A refusal cannot see run-time values
  and would reject arithmetic that fits.
- Pinned by: `test_int_argument_arithmetic_wraps_at_32_bits` of
  test/test_pallas.py, which holds the wrapped number of both forms.

## device-and-or-computes-both-operands

- Area: a kernel's `and` / `or` in device code on every backend
  (`WalkDeviceAST.visit_BoolOp`). Visible under Pallas statically
  unrolled loops.
- What is wrong: The right operand is computed whatever the left one
  is. The repro runs under `pallas_loop_type="unroll"` with a load
  buffer count of 2, `x` of (16, 384) and block sizes `[8, 128]`.

  ```python
  for rows in hl.tile(x.size(0)):
      for cols in hl.tile(x.size(1)):
          if cols.begin > 0 and x.size(1) // cols.begin > 1:
              out[rows, cols] = x[rows, cols] + 1
          else:
              out[rows, cols] = x[rows, cols] - 1
  ```

  It raises `ZeroDivisionError` during tracing in interpret mode,
  because the first block's `cols.begin` is 0 where Python's `and` does
  not divide. The `or` form and both under `not` fail the same way.
  With an int argument the division is JAX's and does not raise.
- Since: on `main` when this entry was added.
- Why deferred: A short-circuit operand needs a graph of its own, as an
  `if` body does. `visit_BoolOp` and every backend's `and` / `or` code
  would take graphs in place of values, a redesign on every backend.
- Pinned by: none.

## cute-guard-of-many-boolean-terms-nests-too-deep

- Area: CuTe, the guards of loads and stores
  (`reassociate_boolean_guards()` in `boolean_guards.py`, `_conjunction()`
  and `_disjunction()` in `affine_vector_io.py`).
- What is wrong: An `and` or `or` whose terms are all known to be Boolean
  is written as `a and (b and (c and ...))`, one level a term, and Helion's
  printer runs out of stack at 163 of them. This kernel has 170 with nine
  inputs and 16 lanes, and raises `RecursionError` instead of compiling:

  ```python
  def shifted_sum(xs, out):  # xs[j]: [1022 + j], out: [1021], fp32
      for t in hl.tile(out.size(0)):
          v = hl.zeros([t], dtype=torch.float32)
          for j in hl.static_range(9):
              v = v + xs[j][t.index + j + 1]
          out[t] = v

  config = helion.Config(
      block_sizes=[256], num_threads=[16], cute_vector_widths=[16]
  )
  kernel = helion.kernel(shifted_sum, backend="cute", config=config)
  xs = [torch.ones(1022 + j, device="cuda") for j in range(9)]
  kernel(xs, torch.empty(1021, device="cuda"))
  ```

  With eight inputs (153 terms) or with 8 lanes it compiles (`main`
  93d5a17b6). A search skips a config that does not compile. Called 300
  frames deeper, the printer stops at 113 terms. In a pointwise tile that its
  lanes do not divide, a bound is one term, not one a lane, if the index at
  lane 0 and the limit are both multiples of the lanes: at 16 lanes, six of
  twelve loads `x[j, t.index + 8 * (j + 1)]` of `x: [12, 1120]`. They have 124
  terms and compile.
- Since: on `main` when the entry was added.
- Why deferred: `cutlass.Boolean(x) and (False and 1 // 0 > 0)` compiles, as
  the Python `False` stops what is nested behind it. Groups of terms, and
  parts that are computed ahead, combine it with the DSL's value first, and
  what follows is computed: under DSL 4.8.1 the flat chain raises
  `ZeroDivisionError`. So a limited depth needs a proof that the later terms
  cannot raise, or nested `if` statements, for which a call's argument or
  the test of a `while` has no place. `_defined_for_any_values()` in
  `affine_vector_io.py` proves it for comparisons of sums and products, once
  it is told which names are integers, and not for a remainder.
- Pinned by: none.

## triton-launch-on-a-noncurrent-device

- Area: Triton default launcher in eager execution on a multi-GPU
  host, where the launch device can differ from the binding's target.
- What is wrong: Measured on two B200s with device 0 current. The first
  repro raises `ValueError: Pointer argument cannot be accessed from
  Triton (cpu tensor?)` on a cold call and after a warmup on device 1.
  It works inside `with torch.cuda.device(x.device)`.

  ```python
  @helion.kernel(autotune_effort="none", backend="triton")
  def plus(x):
      out = torch.empty_like(x)
      for t in hl.tile(x.size(0)):
          out[t] = x[t] + 1
      return out

  x = torch.ones(64, device="cuda:1")
  plus(x)
  ```

  In the second repro `shape` is on GPU 0 and `x` is first on GPU 1,
  then on GPU 0, each call inside `with torch.cuda.device(x.device)`.

  ```python
  @helion.kernel(autotune_effort="none", backend="triton", static_shapes=True)
  def read(shape, x):
      out = torch.empty_like(x)
      for t in hl.tile(shape.size(0)):
          out[t] = x[t] + 1
      return out
  ```

  With 64-element inputs both calls use one bound kernel targeting GPU
  0. Results are correct on these identical GPUs. A wrong target on
  mixed hardware is inferred, not measured.
- Since: reproduced with and without the AOT discovery change, including
  on upstream main at `4cad43b53` with an ordinary kernel.
- Why deferred: Selecting a launch context changes the hot path of
  every Triton kernel, and the binding needs its target before code
  generation. Switching on tensor operands misses prefetch-only grids
  and leaves seeds and autotuning on the original GPU. With that
  experimental switch a two-config search ran on GPU 1 while all 3,946
  `do_bench` events recorded on GPU 0.
- Pinned by: none.

## indirect-memory-effects-in-inline-assembly

- Area: compiler memory dependencies for `hl.inline_asm_elementwise`.
- What is wrong: An impure assembly snippet can store through addresses
  loaded from a tensor, and the dependency checker records no write.
  Use the store from `test_dead_code_side_effects.py` with operands
  `[addresses[t], x[t]]` in a 256-element tile, then read
  `scratch[(t.index + 32) % 256]`. If the addresses point into
  `scratch`, the reader may run before another warp's write. Triton CPU
  code generation kept the assembly but emitted no barrier, while
  `scratch[t] = x[t]` emitted one.
- Since: reproduced on `main` at `a2f18c2d0`.
- Why deferred: The interface declares purity but cannot name the
  memory an operand touches. Treating every impure snippet as touching
  all memory adds barriers or rules out schedules for working kernels,
  which needs evaluation across backends.
- Pinned by: none. The tests in `test_dead_code_side_effects.py` check that
  the assembly survives dead-code elimination, not its memory dependencies.

## ambiguous-multi-input-reduction-callback

- Area: plain Python callbacks in compiled and eager `hl.reduce` with
  two or more input tensors.
- What is wrong: A callback that accepts both two operand tuples and
  all element tensors is called differently by the two modes when its
  parameter count is at least four but not twice the input count.

  ```python
  def combine(left, right, i=0, j=1, *, op=torch.add):
      return op(left[i], right[i]), op(left[j], right[j])

  # In a kernel, for tile t spanning x = tensor([1, 2, 4, 8]):
  a, b = hl.reduce(combine, (x[t], x[t] + 1), dim=0)
  ```

  Eager passes two tuples and gives 15 and 19. The compiler passes four
  element tensors, binds the last two to `i` and `j`, and Triton fails
  to lower `aten.index.Tensor`. With
  `def combine(a, b, c=None, d=None, add=torch.add)` and a body summing
  corresponding tuple elements when `c is None` and otherwise taking pairwise
  maxima of `(a, c)` and `(b, d)`, both lower and differ silently, eager
  `(15, 19)` and compiled `(8, 9)`.
- Since: Both examples reproduced on `main` at `a2f18c2d0`.
- Why deferred: Choosing one interpretation changes the argument types
  of working compiled or eager callbacks. It needs a migration path,
  such as deprecating the ambiguous signatures first.
- Pinned by: The `legacy_options` eager case in
  `test/test_decorated_tuple_combine.py` preserves the working tuple
  callback. No test requires the compiled failure.

## reduce-combine-traced-on-one-element-vectors

- Area: `hl.reduce` with a combine function whose result depends on the
  rank or the shape of its operands, where the compiler lowers the combine
  function from a graph traced on tensors of shape `[1]`
  (`helper_function.trace_combine_graph`). The CuTe backend always does
  (`Backend.trace_scalar_combines` is False for it): its scans on `main`,
  and its fold of a custom combine function
  (`reduce_ops._fold_custom_reduce`). Triton, Gluon and TileIR trace a
  reduction's combine function on rank-zero operands and fall back to
  shape `[1]` where that trace raises an error that is not Helion's or
  returns a result of another dtype than its operand.
  `triton-scalar-view-rank-in-scan-combines` has Triton's scans.
- What is wrong: the reference mode calls the combine function with two
  elements, tensors of rank zero (`helion/language/reduce_ops.py`,
  `t[tuple(full_idx)]`). A combine function that tells rank zero from
  shape `[1]` is another function in the two modes:

  ```python
  def combine(a, b):
      return a + b + a.ndim

  # In a kernel, for tile t over the rows of x:
  out[t] = hl.reduce(combine, x[t, :], dim=1)
  ```

  For a row of eight zeros the reference mode returns 0. The CuTe fold
  lowers the graph traced on `[1]` (`v_0 = _reduce_left + _reduce_right`,
  `v_1 = 1`, `v_2 = v_0 + v_1`), which adds the constant 1 at each of the
  seven combines, so the compiled row is 7. That is read from the
  generated code, rendered on the CPU; it was not run on a device.
  Triton's helper for this combine function is right
  (`v_1 = tl.full([], 0.0, tl.float32)`). It is wrong for one that takes
  the fallback:

  ```python
  def combine(a, b):
      return a + b + a.to(torch.int64) * 0 + a.ndim
  ```

  On int32 operands the result is int64. For an int32 `x` of 4 by 8 zeros
  and block size 4 the reference mode returns `[0, 0, 0, 0]` and Triton's
  code, run in Triton's CPU interpreter, `[7, 7, 7, 7]`. The CuTe
  backend's own case on `main` is a scan: `hl.associative_scan(combine,
  x[t], dim=0)` over a 1-D `x` with the first combine function adds the
  constant 1 at each step of the scan (`v_0 = scan_peer + scan_value`,
  `v_1 = 1`, `v_2 = v_0 + v_1`) where the reference mode adds 0 (rendered
  on the CPU).
- Since: on `main` when this entry was added: Triton's fallback case is
  reproduced at origin/main 00c43f38b, the CuTe scan at bb3a64893. The
  CuTe backend refuses a custom combine function in `hl.reduce` there,
  and reaches the gap for reductions since it folds one.
- Why deferred: on the CuTe backend, tracing a combine function on
  rank-zero operands as Triton does changes the graph of every scan over
  a 1-D input and of every `hl.reduce` that compiles there on `main`
  (the backend recognizes a built-in combine function by that graph,
  `reduce_ops._builtin_reduction_type`), and of every custom combine
  function that it folds: the shapes in it and the decompositions its
  operators take, so the generated code would have to be compared and
  the device suites of the scans and the reductions run. The cost lies
  in the scans and the built-in reductions, which work today; tracing
  the reductions alone on rank zero would leave the scans' part. On
  Triton the fallback is for the graphs that the native region of
  `tl.reduce` cannot take as traced on rank zero, a result that the
  promotion of rank-zero operands widens among them; tracing those on
  rank zero too takes a rule for where such a result is narrowed that
  agrees with the reference mode. Refusing the callbacks that tell the
  ranks apart takes a second trace of every combine function and a rule
  for when two graphs are the same function, which would also refuse
  callbacks that work today wherever the two traces merely decompose
  differently.
- Pinned by: none.

## index-tensor-out-of-bounds

- Area: loads and stores through an index tensor in device loops on
  Triton and CuTe, plus Pallas scalar, one-hot and indirect DMA accesses.
- What is wrong: compiled code does not consistently bound tensor indices.
  The CuTe scalar exchange for compressed split panels bounds explicit
  scalar coordinates, masked gathers and stores on both sides. An unmasked
  vector read of a singleton input reads its sole element, as reference
  indexing does. A scalar tile attribute retains its requested position.
  Ordinary Triton pointer accesses can omit the mask
  (`tl.store(out + (indices_0 + 1) * 1, v_2, None)`). Triton tensor
  descriptor loads check that the tile overlaps the tensor before narrowing
  its origin; lanes outside the tensor return zero, including on the masked
  pointer fallback for an overlapping tile with an invalid native origin.
  CuTe ordinarily checks `index < size` for a vector index or a scalar
  loaded or computed in device code, so a negative element can read or write
  outside the tensor. (Both bounds are checked where each lane stores the one
  output of a `torch.topk` into its own column of a tensor. Through a stack
  tensor only `index < size` is.) When an unsigned word from a pointer-table member or
  a widened integer half of a virtual unbind can change a subsequent
  computation, CuTe checks both bounds of unproved tensor coordinates in
  their logical integer width. A partial tile still checks its active lanes
  as well as their computed positions. An upper-only proof keeps the
  lower check on these signed coordinates. In these kernels, and on a
  copy whose member subscript includes a rank-zero tensor, a two-dimensional
  pointer-table copy retains the selected offset and member bound at the
  source. A matching store with independent table lanes writes the original
  loaded value. A protected unmasked vector read of a singleton input,
  member or ordinary tensor, broadcasts its only element. An index tensor
  behind a slice keeps its bound beside the mask of a tile of the slice's
  extent, unless it also runs along a masked tile of another extent. The
  slice is one of part of a dim, or a full one in a pointer table's copy or
  in a store repeated across a tile's block. (The copy of the rows that an
  index gathers has no bound for the index tensors of its destination.)
  Outside these cases a partial-tile mask can still omit the live index
  bound. A
  kernel with a store through a stack tensor under an `extra_mask`, which
  compiles only since CuTe takes `hl.store` on a stack tensor, takes a
  vector index at that store and at a load in one form only, in which no
  element is negative: the index of a tile that begins at zero or at a
  literal above it, alone, or plus numbers of zero or more where the
  tile's loop ends at a number of the bind and its last index plus the
  numbers fits a signed index type. A store into a tensor takes no tensor
  of indices in such a kernel. Every other position of such a kernel, and
  of a kernel that scans unsigned elements across warps (which compiles
  only since the totals of such a scan take their type), is a tile, a
  number or a tile's begin that numbers of the bind keep inside its dim.
  CuTe checks both bounds at the original integer width for a rank-zero
  tensor argument used directly as the index: an out-of-range load returns
  zero, and an out-of-range store or atomic does not write. Most explicit
  device loads such as `idx[()]` still use the ordinary bounds logic above;
  a restored numerical member word is an exception.
  With CuTe's
  `cute_staged_indexed_rows` enabled, a matched BF16 projection bank is
  an exception: its scalar fallback wraps in-range negative flattened row
  indices and checks both ends, even if no site can use shared staging.
  If the compiler cannot identify the emitted scalar phase, it rejects
  the staged configuration. Other indexed reads do not gain this guard. See
  `test/test_cute_staged_indexed_rows.py::test_fixed_rows_replay_signed_inputs_and_negative_bank_indices`.
  The generic lowering can read before the packed operand at a negative
  row index. A CuTe grouped worklist that places rows through an
  owner-checked table zero-fills those inputs before the contraction.
  A tcgen05 row-scatter sink (`helion/_compiler/cute/tcgen05/row_scatter_epilogue.py`)
  checks both ends (`0 <= dst < dest.shape[0]`) of each loaded destination-row
  index before issuing an indirect row store or relaxed `atomic_add`, so
  out-of-range negative or past-the-end indices do not write outside `dest`.

  ```python
  for tile in hl.tile(out.size(0)):
      out[tile.index + 1] = (tile.index + 1).float()
  ```

  With `out` a view of four elements of a larger buffer, the Triton code,
  run through Triton's CPU interpreter, writes 4.0 into the buffer element
  behind the view; `out[tile] = x[tile.index + 1]` reads that element.
  Reference mode does not follow: it stores the elements in range only, and
  a load returns the edge element.

  Explicit coordinates on a size-one input can also disagree. For a
  four-lane `hl.arange(4)`, Triton and ordinary CuTe can broadcast the
  only element. CuTe computed fragments and masked eager loads check
  physical bounds. Computed-fragment stores also check physical bounds.
  Bare tile loads in eager mode broadcast the singleton to each live
  lane and apply the per-lane mask, as compiled tile loads do. Triton
  and eager already differed on singleton loads at `362b7b182`.

  CuTe also checks an index as the kernel's index type holds it, after the
  arithmetic that made it. Under the default 32-bit index type a flat index
  far outside a tensor wraps and can land on elements the tensor holds: the
  load passes `index < size` and returns them. Reference mode forms the
  index in the same type and reads the same elements.

  ```python
  for g, tm, tn in hl.tile([groups, m, n], block_size=[1, bm, bn]):
      start = offsets[g.begin]
      count = offsets[g.begin + 1] - start
      base = (position[0] // 16) * 8
      acc = hl.zeros([tm, tn], dtype=torch.float32)
      for r in hl.tile(count, block_size=bk):
          row = start + r.index
          right = buffer[base + row[:, None] * n + tn.index[None, :]]
          acc = torch.addmm(acc, lhs[row, tm].T, right)
      out[g.begin, tm, tn] = acc.to(out.dtype)
  ```

  With `n` 256, a two-row `lhs`, a `buffer` of three rows whose first row
  holds NaN, a `position` of zero and `offsets` `[2**24, 2**24 + 1, ...]`,
  the group's one row is row 2**24. Its flat index `2**24 * 256` is
  `2**32`, element 0 in 32 bits: the ordinary lowering reads the buffer's
  first row there, beside zeros of `lhs` (a row index past a matrix is
  checked as it is), and stores NaN. Reference mode wraps the same way,
  reads that row beside the edge row of `lhs`, and stores NaN too.

  CuTe's ragged-K grouped GEMM also evaluates the wrapped flat subscript
  of this group, with per-element bounds. Its device regression compares
  the resulting NaNs to eager and to the ordinary lowering.

  Under Pallas's one-hot lowering an element of an index tensor reads
  and writes no memory outside the tensor. One in `[-size, 0)` counts
  from the end, as eager counts it, in a gather and in a float store
  through an index tensor. For an index outside `[-size, size)`, a
  gather gives 0 and a store writes nothing, where eager raises.
  Measured under `pallas-interpret`, which
  has no other lowering, with index tensors of one dim that fill their
  block. An int32 store through an index tensor is refused by name, and
  an atomic through one raises `NotImplementedError`.

  An unmasked local scalar load on Pallas can read data for an index outside
  `[-size, size)`. For example, with 65 columns, a roll by a scalar
  tensor holding 128 selects column 0 because the rotate uses a padded
  width of 128. Eager raises. A valid negative scalar index counts
  from the last logical column. With an explicit `extra_mask`, local
  and staged loads check scalar tensor offsets against `[0, size)`
  and read zero outside it. Symbolic
  input sizes use the original extent. Local references without a host
  origin fall back to the reference shape, which can include padding.
  See `test/test_pallas_load_store.py::TestPallasVmemScalarLoad`.

  Scalar tensor stores, atomics and scalar window addresses in a `fori_loop`
  count valid negative indices from the end as well. A grid index map
  that reads scalar metadata counts from the end of the panel axis.
  Grid selections and scalar DMA window transfers clamp their physical
  addresses. Unmasked accesses outside `[-size, size)` can still read
  or write a real panel where eager raises.

  Under Pallas's DMA lowering (`pallas_indirect_access_mode="dma"`, on
  a TPU only, and the default for a table too large for the one-hot
  lowering) an index tensor's element is the leading index of each
  member's HBM transfer as it is, with no clamp or check:
  `dma.emit_immediate_indirect_transfer` builds the transfer's
  `table.at[{index}, ...]` and `dma.indirect_group_statements` puts the
  element there (`member_hbm.replace("{index}", ...)`). A gather reads
  there and a paired `hl.store` writes there. This is known by reading
  the code; it was not measured, for lack of a TPU.
- Since: on `main` when this entry was added.
- Why deferred: a fix decides what an out-of-range index means in device
  code, where eager PyTorch raises. It adds a mask or check to every
  indexed load and store of every backend, changing generated code and
  timing.
- Pinned by: reference mode's side only (no test holds the compiled store),
  in
  `test/test_ref_eager.py::TestRefEagerMisc::test_store_leaves_out_index_elements_out_of_range`
  and `test_singleton_tile_load_does_not_expand_explicit_coordinates`
  in the same class;
  the placed worklist's rows in
  `test/test_cute_grouped_row_placement.py::test_placed_rows_are_the_rows_of_the_source`;
  the wrapped flat index in
  `test/test_cute_ragged_k_gemm.py::test_a_wrapped_flat_index_uses_the_modular_reduction`
  (the ordinary lowering's bound and the interpreted source, beside the
  ragged-K lowering's statements) and, on the device,
  `test_a_row_reached_through_a_wrapped_index_on_device` (the three
  kernels).

## non-boolean-extra-mask

- Area: `hl.load` and `hl.store` with a non-boolean `extra_mask` in
  reference mode, Triton and CuTe.
- What is wrong: the readers disagree and the docstrings name no mask
  type. Take `x` of shape (4, 3), `flag = keep[g]` inside `hl.grid(4)`
  and `hl.load(x, [g, t], extra_mask=flag)` or the matching `hl.store`
  inside `hl.tile(3)`. The reference load raises "where expected
  condition to be a boolean tensor" for int64, reads the low bit of
  uint8 and raises `NotImplementedError` for float, while the reference
  store reads truth. Under `TRITON_INTERPRET=1` the Triton load reads the
  low bit (int64 [0, 1, 2, 3] loads rows 1 and 3) and the Triton store
  refuses with "Mask must have boolean scalar type". CuTe reads truth in
  both. All were reproduced on a CPU.
- Since: on `main` when this entry was added (each line above reproduced
  on `6972d8c3b`, on a CPU).
- Why deferred: which reading belongs to the language is a decision
  about public behaviour. Any choice alters generated Triton code, the
  results of programs that compile today, or what reference mode accepts.
- Pinned by: none. `test_a_masked_load_keeps_the_ordinary_lowering` in
  `test/test_cute_ragged_k_gemm.py` binds two kernels with an int64 mask
  and renders them under CuTe, to show that a lowering declines a masked
  load; it runs them neither in reference mode nor on a device.

## cute-grouped-launch-reads-offsets-of-another-integer-type

- Area: CuTe grouped schedules that read groups on the device (tcgen05
  worklists, dense and register-MMA row unions), launched with a layout
  of another integer type than the bind's.

  This requires a direct call of the compiled function or host code
  that retypes the layout at launch. A normal call rebinds. For a row
  union with a guarded output, `MmaDagAliasGuard` rejects a different
  layout dtype except for a narrower signed type. In that case only
  the arithmetic in the bound type can differ. A guarded worklist
  output or a plan naming `device_layout_dtype` requires the bound
  type for the guarded reads. Every device worklist on an SM107 bind
  that supports physical K128 fusion names it, fused or not.
- What is wrong: the kernel loads each entry of the layout by the width of
  the launch's type, as a signed number, and converts it to the type of
  the bind before the source's arithmetic runs (`cutlass.Int32(load)` in
  the code of an int32 bind). Two kinds of entry become another number.
  One that the bind's type does not hold, in a wider type: the launcher's
  own check takes an int32 and an int64 layout for any worklist but the
  N,M one on the 64-row source tile (and every worklist whose plan names
  `device_layout_dtype`). And one
  in the upper half of an unsigned type. With a fresh unguarded output,
  the two row unions accept every integer type with a pointer type and read
  128 of eight unsigned bits as -128. And where every entry converts
  exactly, the source's arithmetic still runs in the type of the bind and
  not in the launch's. Under a wider layout a difference of two entries
  that the bind's type holds can wrap in it: with the int64 offsets
  `[-2**31, 256, 256, 256, 256]` under an int32 bind of the kernel below,
  the source gives group 0 its 256 rows, and the kernel's subtraction
  wraps and gives it none. Under a narrower signed layout a difference
  that wraps in the launch's type is computed without the wrap. Both by
  reading the kernel: neither was launched.

  ```python
  for g, tm, tn in hl.tile(
      [groups, a.size(0), n], block_size=[1, None, None]
  ):
      group = g.index.sum()
      start = offsets[group]
      count = offsets[group + 1] - start
      first = torch.clamp_min(start, 0)
      size = torch.clamp_min(
          torch.clamp_min(count, 0) + torch.clamp_max(start, 0), 0
      )
      idx = first + tm.index
      live = tm.index < size
      acc = hl.zeros([tm, tn], dtype=torch.float32)
      for tk in hl.tile(k):
          x = hl.load(a, [idx, tk], extra_mask=live[:, None])
          acc = torch.addmm(acc, x, b[tk, tn])
      hl.store(out, [idx, tn], acc.to(out.dtype), extra_mask=live[:, None])
  ```

  With 256 rows of BF16, a 128x128 matrix `b` that the four groups share,
  static shapes, `cute_segmented_matmul_tiling=True` and int32 offsets,
  the bind's default config is the N,M worklist. Its compiled function,
  called with the int64 offsets `[3 - 2**32, 7, 7, 7, 7]`: by the source,
  in 64 bits, group 0 starts at row 0 and has 7 rows; the kernel reads the
  first entry as 3. Measured on a GB300 with an output that the kernel
  allocates filled with a sentinel (`out = torch.full((a.size(0), n),
  sentinel, dtype=a.dtype, device=a.device)`, which the bind proves fresh
  and no launch guards): rows 3 to 6 hold the product and rows 0 to 2 the
  sentinel.

  The same bind under the dense row union
  (`tcgen05_grouped_dense_row_union=True`, block sizes 128, 64, 128) or
  the register-MMA row union, its compiled function called with the uint8
  offsets `[0, 64, 128, 192, 255]`: the kernel reads 0, 64, -128, -64 and
  -1. Not launched: origin/main offers the two schedules at device
  capability (10, 0) alone, and no such device was at hand. Read from the
  kernel that the launch compiles, without a device: its PTX loads the
  five entries with `ld.global.s8` and is, byte for byte, the PTX of the
  same launch with int8 offsets.
- Since: on `main` when this entry was added.
- Why deferred: Refusing by type turns away launches that are right
  today, and host checks or conversion copy the layout at every launch.
  Changing the load alters the generated code of every cached or tuned
  kernel and needs device runs of each schedule.
- Pinned by: no test launches an entry that the conversion changes. The
  launches that are taken, on a CPU (the launcher's path, with what it
  builds and issues stubbed):
  `test/test_cute_grouped_admissions.py::test_a_worklist_beyond_those_a_bind_had_names_the_type_of_its_layout`
  (a worklist that names no type, on 64-bit offsets) and
  `test/test_cute_grouped_read_sink.py::test_a_row_union_into_a_fresh_output_is_held_to_its_offsets`
  (both row unions, on 64-bit and 16-bit offsets). On a device,
  `test/test_cute_grouped_output_guard.py::test_a_ring_past_seven_stages_is_launched_on_the_type_of_its_binds_layout`
  (64-bit offsets that 32 bits hold store the bind's result under a
  worklist that names no type). The refusals of a row union whose output
  the launch guards:
  `test/test_cute_grouped_read_sink.py::test_the_launch_refuses_other_tensors_than_the_bind`
  (the offsets of 64 bits and of 8 unsigned bits) and
  `test_the_layout_check_takes_spare_elements_and_reads_narrower_signed_values`
  of that module.

## cute-worklist-default-ignores-statements-beside-it

- Area: CuTe grouped tcgen05 worklists whose root loop holds a statement
  beside the matmul and its store, on 256-row binds or explicit configs.
- What is wrong: The heuristic's proofs ignore such a statement. The
  collective path emits a kept statement at the top level of the kernel
  function, so it runs once a thread of every CTA and not once a tile.

  ```python
  for g, tm, tn in hl.tile([groups, rows, n], block_size=[1, bm, bn]):
      group = g.index.sum()
      start = offsets[group]
      size = offsets[group + 1] - start
      idx = start + tm.index
      live = tm.index < size
      acc = hl.zeros([tm, tn], dtype=torch.float32)
      for tk in hl.tile(k, block_size=bk):
          x = hl.load(a, [idx, tk], extra_mask=live[:, None])
          acc = torch.addmm(acc, x, weights[group, tn, tk].T)
      hl.store(out, [idx, tn], acc.to(out.dtype), extra_mask=live[:, None])
      hl.device_print("tile")
  ```

  With BF16, 256 rows, four groups of 512 columns and block sizes 256,
  128 and 64, the promoted N,M default and its 11 seeds compile with the
  print at top level. The generic `block_sizes=[128, 16, 16]` prints once
  a lane of every thread. A refused statement such as
  `hl.atomic_add(counts, [0], 1)` or `kept[tn] = other[tn]` leaves a
  generic default and no worklist seed, and an explicit worklist config
  raises `BackendUnsupported`. Measured by binding and rendering on a
  CPU.
- Since: on `main` when this entry was added.
- Why deferred: Running a kept statement once a tile means redesigning
  how the collective path emits it for every worklist. A bind gate on
  kept statements takes the worklist from kernels that are exact today
  and does not repair the print.
- Pinned by: on a device,
  `test/test_cute_grouped_worklist_runtime.py::test_promoted_grouped_worklist_seed_runs_exactly`
  (the promoted default launches beside a store of a worklist entry, and
  the store is exact) and
  `test/test_cute_grouped_worklist_runtime.py::test_side_store_of_rewritten_worklist_scaffolding_is_refused`
  (code generation refuses a store it cannot keep). On a CPU,
  `test/test_cute_grouped_worklist_tma_binds.py::test_statement_beside_a_256_row_worklist_adds_no_seed`
  holds the generic default and the empty seed list beside `kept[tn] =
  other[tn]` and beside the print of an element, and the promoted worklist
  beside a prefetch and the store of a constant,
  `test_statement_beside_the_worklist_keeps_the_128_row_tile` of that
  module the generic default of a 128-row buffer beside each statement, and
  `test/test_cute_grouped_admissions.py::test_disqualified_bind_gets_neither_the_offer_nor_the_kernel`
  what such a bind is offered and what an explicit config meets beside a
  copy, a print and the store of a constant.
  `test/test_cute_role_local_renders.py::TestWorklistScaffolding::test_impure_asm_beside_the_product_reads_the_actual_tile`
  checks a side load and a manufactured index passed to inline assembly.
  `test/test_cute_grouped_worklist_tma_binds.py::test_a_kept_print_is_printed_once_a_thread_by_either_lowering`
  holds where the print of a text stands under the promoted worklist and
  under the generic config.

## triton-native-nested-range-width

- Area: Ordinary nested `hl.grid` and `hl.tile` on Triton, Gluon and
  TileIR.
- What is wrong: Native loops can narrow bounds to the storage index
  type. With Int32 indexing, Python `lo=2**32` and `hi=4` make the empty
  `hl.grid(lo, hi)` run four times. With Int8 indexing,
  `hl.tile(-64, hi, block_size=4)` at `hi=129` can skip all 49 tiles.
  Int64 indexing gives zero and 49. Loaded wide bounds can narrow too.
  Even in Int64, loaded bounds `[2**63 - 3, 2**63 - 1)` at width 4 wrap
  the increment after the last tile, so the loop can continue. A dynamic
  descending stride cannot rely on literal negative step normalization.
  As a workaround, iterate a zero-based span and add the base.
- Since: The narrow-header cases reproduce on unmodified main at
  `0092ca313`; the dynamic-stride and loaded-bound cases also reproduce
  on the stack base `4b86f71b0`.
- Why deferred: Grouped GEMM and jagged attention share these counters.
  A replacement must keep their fast paths and saved static-range
  configs, and widening changes compiled code for ordinary inputs.
- Pinned by: The native nested-loop compatibility tests exercise working
  boundary and saved-config behavior, not the incorrect iteration counts.

## observed-tile-count-arithmetic

- Area: An observed `tile.count` inside an ordinary nested device
  loop. Root tiles and eager evaluation have separate count paths.
- What is wrong: On Triton, a nested tile over loaded Int8 bounds
  `[-64, 65)`, width 4 and `index_dtype=torch.int8` runs 33 tiles but
  can report -31, as checked in the generated code. With loaded Int64
  bounds `[-2**62, 2**62 - 1)` and width 4, adding 3 for ceiling
  division can overflow although the result fits. At width 1,
  `[-2**62, 2**62)` needs a count above INT64_MAX. Pallas cannot hold a
  count above INT32_MAX with JAX 64-bit arithmetic disabled. As a
  workaround, pass a host-computed count or split the interval.
- Since: These nested calculations reproduce on main and the
  originally submitted Cartesian-grid patch. The Triton Int8 loop's
  iteration count and stored value were checked in its generated code.
- Why deferred: A replacement must keep endpoint signedness through each
  backend's conversions and define a count larger than a signed device
  value. Direct Uint64 conversion can zero-extend negative CuTe values,
  and UInt32 casts on Pallas can discard distance.
- Pinned by: none of the incorrect counts are required by tests.

## cute-nested-loop-narrows-runtime-bounds

- Area: Ordinary nested CuTe loops with a signed 32-bit counter and
  runtime bounds.
  Computed fragments use a [separate lowering](https://github.com/pytorch/helion/pull/4672).
- What is wrong: a runtime exclusive stop of `2**31` becomes `-2**31`,
  so an ascending loop can silently skip every write:

  ```python
  import torch
  import helion
  import helion.language as hl

  @helion.kernel(backend="cute", config=helion.Config(block_sizes=[]))
  def fill(out, lo, hi):
      for row in hl.grid(2):
          for tile in hl.tile(lo, hi, block_size=4):
              out[row, tile.index - tile.begin] = 7
      return out

  out = torch.full((2, 4), -1, device="cuda", dtype=torch.int64)
  print(fill(out, 2**31 - 4, 2**31))
  ```

  Both rows should contain four sevens. CPU replay with signed 32-bit
  conversion left all eight cells at -1; the same kernel with `(0, 4)`
  wrote all eight. Offline SM100a compilation confirmed a signed 32-bit
  comparison after narrowing the 64-bit stop. For this example, pass
  `count = hi - lo` from the host and use `hl.tile(0, count, block_size=4)`
  and `out[row, tile] = 7`. This writes all eight cells. If the body needs
  the absolute coordinate, add its Int64 origin to `tile.index.to(torch.int64)`.
  Split the range on the host if its count or counter increments cannot fit.
  A runtime step must also be nonzero; ordinary nested loops without the
  gather check do not validate this precondition.

  Runtime bounds that fit Int32 can still leave the loop without an end.
  The counter takes one more step after the last tile, and a step past
  `2**31 - 1` wraps below the stop. `fill(out, 2**31 - 6, 2**31 - 1)`
  has tiles at `2**31 - 6` and `2**31 - 2`; its counter then wraps to
  `-2**31 + 2`, and no value it takes from there reaches the stop. The
  tiles it goes on with have wrapped coordinates, which are below the
  stop and pass its mask. Offline SM100a compilation shows the loop's
  only exit: `add.s32` of 4 to the counter, then a signed 32-bit
  `setp.lt` against the stop. The extent of a tensor is such a bound in
  a kernel with `static_shapes=False`: a nested `hl.tile(n)` with a
  block size of 64 over a row of `2**31 - 1` elements compiles to the
  same exit, with `add.s32` of 64. Neither kernel was launched.
  Operands that are known at compile time (literals, static shapes, and
  the tunables and block sizes of the config) are checked there, with
  `BackendUnsupported`: a bound has to fit Int32, a step has to be
  nonzero and fit in magnitude, and a range whose begin, end and step
  are all known is refused when it has two or more tiles and its counter
  would pass Int32 after the last one (a single such tile compiles to
  its body, without a loop). Two of these checks are for a loop that is
  entered and keeps its Int32 counter: the magnitude of a block size
  that is a number or a `block_sizes` entry, and the counter after the
  last tile. A range that is known to be empty, or to be inside a loop
  that is, passes them, and so does the loop of a gather where it counts
  in Int64. A runtime operand is not checked.
- Since: reproduced on `main` at `5a17ffd4f` and on the rebased parent
  `83addb13d`; the counter's wrap after the last tile on `main` at
  `354f13853`.
- Why deferred: A trapping check before every nested loop stopped 202
  CuTe tests from selecting or compiling their schedules. A fix must
  keep those schedules while widening counters or checking operands.
- Pinned by: none for the incorrect no-gather result, and none for the
  loop that does not end.

## cute-segment-worklist-runs-every-row-of-a-record

- Area: CuTe tcgen05 segment-metadata worklist under
  `tcgen05_grouped_mode="worklist_nm"`, for a root whose M range is one
  tile of the block's largest size.
- What is wrong: The worklist takes a record's row count from the
  metadata and computes every row, where the source stops at its M
  range. With `hl.tile([records.size(0), 256, n], ...)` and
  `block_m = hl.register_block_size(256)`, a 449-row record gets rows 0
  to 255 from the source and the generic default, read on a CPU. The
  worklist also stores rows 256 to 448, per the device tests, and
  `validate_tcgen05_grouped_worklist_rows` accepts the record. In a
  caller's tensor this replaces values. The size is the rounded bound,
  so a registration of 192 behaves the same.
- Since: on `main` at `a157afaba` when the entry was added, where a root
  of any M range has the worklist.
- Why deferred: Refusing the one-tile spelling makes ten repository
  kernels, a pretuned kernel and saved configs `InvalidConfig` until
  respelled. Decided on 2026-11-28 that the idiom keeps working and only
  other ranges inside the rows are refused.
- Pinned by: `test_grouped_worklist_nm_runtime_and_graph_replay` (a record
  of 449 rows) and `test_grouped_worklist_nm_clc_runtime_and_graph_replay`
  (records of 1024 rows) in `test/test_cute_deepgemm_selected.py`;
  `test_segment_root_m_range_that_reaches_the_rows_is_a_worklist` (the
  one-tile cases, a registration of 192 among them) in
  `test/test_cute_grouped_root_origin.py`.

## cute-persistent-tcgen05-contraction-under-an-if

- Area: CuTe tcgen05 pipeline under persistent pid types
  (`persistent_blocked`, `persistent_interleaved`) and its search surface,
  for a contraction under an `if` that the device decides.
- What is wrong: a tile that runs its contraction only where loaded data
  says so,

      for m, n in hl.tile((a.shape[0], w.shape[1])):
          if m.begin < rows[0]:
              acc = hl.zeros([m, n], dtype=torch.float32)
              for k in hl.tile(a.shape[1]):
                  acc = torch.addmm(acc, a[m, k], w[k, n])
              out[m, n] = acc.to(torch.bfloat16)

  is a tcgen05 candidate like the same loop without the `if`. A persistent
  schedule partitions the statements of a tile by role without entering an
  `if`, and a config with a persistent pid type is refused when it is
  compiled (`BackendUnsupported`: "a persistent tcgen05 kernel runs a
  product whose K loop is a statement of its tile loop; this kernel has
  the K loop inside another loop or a branch of it (pid_type='flat' has
  no persistent schedule)"). Where the default schedule is persistent the
  default config is refused, so the kernel does not compile under
  `autotune_effort="none"`.
  Measured on a GB300 on `main` at `a157afaba`, where such a config ended
  in an internal error of that partition: this kernel on BF16 operands of
  4096 x 4096 with its default config, and its batched form (four groups of
  128 x 256 x 512, the condition on each group's live rows) with its
  default config and with an explicit `persistent_interleaved` one. A flat
  pid type with a one-CTA tile (`block_sizes=[128, 128, 64]`) compiled for
  both, and the results were right. A branch that codegen folds (a test of
  the tile's size) is not affected: that kernel ran under its persistent
  default.
  Bound without a device for a B200 and for a GB300, each with its SM
  count, the kernels read the same for both: the default of each is
  `persistent_interleaved`, the two under the `if` are refused at their
  default and at the one-CTA tile under either persistent pid type, and
  so is the first with `if m.begin + 256 <= a.shape[0]:`, a condition on
  the tile's position that reads no tensor. A search of the first kernel
  (for a GB300, BF16 operands of 4096 x 4096) starts from nothing that
  compiles: its default and its 45 compiler seeds are each refused when
  they are compiled, and its accuracy baseline, which tries the default
  (the reference config as well) and 8 more configs that it samples, all
  of a persistent pid type, finds none that compiles and raises
  `InvalidConfig`.
  A kernel with a second product in the other side of a branch on block
  sizes goes wrong in two more ways. With the plain product for the
  tiles in front of the last 128 rows under `block_m < 128`, and a
  product from an accumulator of ones under `block_m >= 128`,

      small = hl.constexpr(block_m < 128)
      large = hl.constexpr(block_m >= 128)
      for tm, tn in hl.tile([m, n], block_size=[block_m, block_n]):
          if large:
              ones = hl.full([tm, tn], 1.0, dtype=torch.float32)
              for tk in hl.tile(k, block_size=block_k):
                  ones = torch.addmm(ones, a[tm, tk], b[tk, tn])
              other[tm, tn] = ones.to(other.dtype)
          if small:
              if tm.begin + 128 < m:
                  acc = hl.zeros([tm, tn], dtype=torch.float32)
                  for tk in hl.tile(k, block_size=block_k):
                      acc = torch.addmm(acc, a[tm, tk], b[tk, tn])
                  out[tm, tn] = acc.to(out.dtype)

  (`block_m`, `block_n` and `block_k` are registered block sizes; the
  operands are all-one BF16 tensors of 256 x 32 and 32 x 64), measured
  on a GB300: the compiler's seed `block_sizes=[64, 16, 32]`,
  `pid_type="persistent_interleaved"` renders the generic lowering and
  stores 0.0 in the live rows of `out`, where 32 belongs, and its seed
  `block_sizes=[64, 32, 32]` with the same pid type renders the tcgen05
  pipeline under the `if`, and its launch ends in `CUDA error:
  unspecified launch failure`. Those are the seeds that were launched:
  the kernel's default (flat, the generic lowering) and its other seeds
  were not, and no search has run over it.
- Since: on `main` at `a157afaba` when the entry was added.
- Why deferred: Whether the contraction is under a device branch depends
  on the config, so tcgen05 must be declined per config, and the three
  planners, seed filters and register-chain admission must follow. That
  changes search surfaces and defaults and needs device work.
- Pinned by: in `test/test_cute_mma_batch_scalars.py`,
  `test_a_branch_around_a_batched_contraction_is_refused_under_its_default_pin`:
  a batched GEMM over a root from batch 1 whose contraction runs under
  `if batch.end < batches:`, a condition on the batch tile's position,
  bound without a device: the refusal of its default config and the flat
  pipeline's render. In `test/test_cute_grouped_root_origin.py`,
  `test_persistent_pipeline_does_not_compile_a_contraction_under_a_branch`:
  the entry's first kernel with the condition on the tile's position, from
  row 0, bound without a device: the same two.

## cute-tcgen05-gemm-misaddresses-offset-roots

- Area: CuTe tcgen05 pipeline of a plain GEMM on tcgen05 targets, under a
  config that names block sizes and leaves the PID type at its `flat` default.
- What is wrong: The pipeline takes a matrix tile by its index, the root
  offset divided by the tile size, which drops a root's begin inside a
  tile. With `hl.tile([1, 0], [m + 1, n])`, the contraction under
  `if tile_m.begin + 256 <= m`, BF16 1024 x 512 with depth 256 and
  `Config(block_sizes=[128, 128, 64])`, a GB300 launch wrote rows
  [0, 768) where the source names [1, 769). Renders read on a CPU for
  B200 and GB300 show the same index under [16, 16, 16], [32, 32, 32],
  [64, 64, 64] and [128, 256, 64]. [256, 256, 64] renders the generic
  lowering, which uses the offset. Default and seed configs are
  persistent and are refused first
  (cute-persistent-tcgen05-contraction-under-an-if).
- Since: on `main` at `a157afaba` when the entry was added.
- Why deferred: A fix changes plain GEMM code generation in the MMA
  analysis, planner and search surface, config by config, and needs
  device launches. Handing the contraction no MMA node also removes the
  universal MMA staging, which addresses a row by the root's offset.
- Pinned by: `test_plain_pipeline_from_row_one_takes_a_row_tile_by_its_index`
  in `test/test_cute_grouped_root_origin.py`: the render. No test launches
  this kernel.

## cute-worklist-table-written-past-its-version-counter

- Area: the CuTe backend's grouped tcgen05 worklist for a host worklist (a
  root over the records of a table: a group, its first row, its rows to
  load and its rows to store): the bind's runtime specialization on the
  table and the launcher's schedule metadata.
- What is wrong: a worklist is bound and launched by the values of its
  table, read on the host: their class selects the binding, and the
  launcher copies the records into the schedule's metadata, which the
  product runs by. Both keep what they read under the table's identity, its
  data pointer and its version counter, so records written without
  advancing the counter reach neither: the next call is given the binding
  of the records the table held before, and the launcher finds the metadata
  it copied from them under the same key.
  What is read late is the binding and that metadata, not every read of
  the table: a statement of the kernel that loads the table itself, beside
  the product, is a load in the generated kernel and reads the table of
  the launch. The worklist of `_worklist_matmul` in
  `test/test_cute_grouped_worklist_runtime.py`, whose side statement
  stores `worklist[work_id, 3]`, renders that load on the device beside
  the schedule's constants (on a CPU; not launched around such a write).
  A table that a kernel fills in place is written that way. Under Triton's
  CPU interpreter a Helion kernel that stores the starts of the table it
  is given (`table[tile, 1] = starts[tile]`) left the table's version
  counter at 0, where a torch write in place moved it to 1; of
  `increment_version`, `_unsafe_set_version_counter`, `_bump_version` and
  `bump_version` only the first occurs in a file under `helion/`, and no
  launch calls it (`ArgsSnapshot.restore`, after a search). So are a write
  through `table.data`, through a numpy array that shares the table's memory
  (`torch.from_numpy`) and through another holder of its DLPack capsule
  (`torch.from_dlpack(table)`), which is how a kernel of another library
  writes a tensor.

  ```python
  out = kernel(a, weights, table)  # bound and launched by the records
  fill(table, sizes)               # a kernel rewrites the records in place
  out = kernel(a, weights, table)  # by the records of the first call
  ```

  Bound without a device for a GB300 and not launched: a first bind over
  records of one class, records of another class written through `.data`,
  through numpy memory and through DLPack, a second bind. Each time the
  counter stayed where it was, the second bind returned the first binding
  (its default the worklist), and the launcher's cache key of the table
  was the key of before. The same records written by a torch operation in
  place, and the same records in a new tensor (`table.clone()`), each gave
  another binding, whose default is no worklist, and another key; the
  launcher also holds the table of a metadata entry by a weak reference
  and takes the entry for that tensor only.
  The launcher's source states the limit ("Version-bypassing writes to
  ordinary tensors remain unsupported; users must rewarm with the final
  metadata values", `_tcgen05_grouped_static_metadata_cache_key`); no
  document of the language does, and no error is raised. A table made
  under `torch.inference_mode()` has no version counter: for it the values
  themselves are the key, read at every call. Reference mode
  (`HELION_INTERPRET=1`) runs the function's statements at every call and
  reads the table then: called on a CPU around a write through `.data`, with
  the product spelled `accum + x @ w.T` (its `addmm` calls `aten::mm.dtype`,
  which has no CPU kernel), the second call returned the product of the
  records written.
- Since: on `main` at `a157afaba` when the entry was added.
- Why deferred: too large by the second meaning in `AGENTS.md` (Fix What
  You Find): a fix alters the timing of programs that work today, in the
  launcher, which the commit that added this entry does not touch, and
  judging it takes a device. Both keys read a table's state through
  `_tcgen05_grouped_tensor_mutation_key`
  (`helion/runtime/cute/launcher.py`): the version counter of an ordinary
  tensor, and the values of an inference tensor, copied to the host. The
  classifier that picks the binding
  (`_Tcgen05GroupedWorklistCompatibilityClassifier` in that file, which
  `register_tcgen05_grouped_worklist_runtime_specialization`,
  `helion/_compiler/cute/grouped_worklist.py`, registers for the table)
  keeps its answer for a tensor under that state, and the metadata is
  kept under the key that `_tcgen05_grouped_static_metadata_cache_key`
  makes from it; the pin reads it through
  `_tcgen05_grouped_tensor_cache_key`. Seeing
  a write that leaves the counter alone takes the table's values at every
  call, the inference tensor's path: for a table on the device a copy to
  the host and a synchronization in every launch of every worklist kernel
  that works today. That commit changes what a bind plans and what code
  generation refuses, under `helion/_compiler/cute/`, and neither of the
  two files above. What the copy costs a launch has to be timed on a
  device; and while a CUDA graph is captured no host read is possible
  (the first function above refuses an inference tensor's table there:
  "inference tensor grouped metadata is unsupported during CUDA graph
  capture"), so what a captured worklist kernel does then has to be
  settled and run on a device too. Advancing the counter after a Helion
  kernel's stores, which no backend's launch does today, would cover
  Helion's own kernels only: the writes through `.data`, numpy memory and
  DLPack happen outside Helion.
- Pinned by: `test_a_write_past_the_version_counter_keeps_the_binding_pin`
  in `test/test_cute_role_local_renders.py` (the three writes, the new
  tensor and the torch write, on a CPU).

## cute-batch-tile-scalars-refused

- Area: the CuTe tensor-core lowerings of a batched GEMM over a batch tile
  of one batch: the lowerings that address the batch at its tile
  (`plan_tcgen05_pipeline` in `helion/_compiler/cute/cute_mma.py`,
  `detect_warp_mma_gemm` in `helion/_compiler/cute/cute_warp_mma_gemm.py`)
  and the thread-local tcgen05 epilogue
  (`helion/_compiler/cute/fragment_epilogue.py`).
- What is wrong: In-bounds kernels over
  `hl.tile([b, m, n], block_size=[1, None, None])` that use a batch-tile
  scalar in a subscript do not compile under their default config. All
  results are bound without a device for a B200 (BF16, 4 x 512 x 256 and
  4 x 256 x 512). First, a batch off the tile's begin, such as
  `out[batch.end, tile_m, tile_n]` with `b + 1` output batches, is
  refused under the default and under the 60 of 150 other configs that
  render the pipeline. The other 90 render the generic lowering. Second,
  storing `(acc * scale[batch.end]).to(out.dtype)` at `out[batch.begin]`
  ends the bind with `BackendUnsupported` on every target. The load at
  `scale[batch.begin]` does too except in split-panel programs. Third, a load at `batch.begin + 1`
  under a rank 3 accumulator is refused under the default and all 150
  configs. Fourth, a rank 2 epilogue value such as
  `(acc * torch.exp(scale[address])).to(out.dtype)` stored at the tile's
  end is refused the same way.
- Since: on `main` at `a157afaba` when the entry was added, with another
  outcome for three of the kinds. There the default config of the first
  kind renders a tensor-core lowering with every batch at the tile's
  begin, so the kernel loads or stores the tile's own batch where the
  source names the next; over the root from batch 1 the default config
  ends in the role partitioner's `InternalError`
  (cute-persistent-tcgen05-contraction-under-an-if), and a flat config
  renders that lowering. The bind of the second kind ends in an
  `IndexError` there, on every target. Rendering the default config of the
  third ends in `list index out of range` there, as it does under 30 of
  the 150 configs; the region's plan refuses the other 120. The fourth is
  refused there as it is here.
- Why deferred: A lowering that follows the source subscripts would make
  out-of-bounds programs of the same forms load or store outside their
  tensors (index-tensor-out-of-bounds). Telling them apart needs a range
  analysis of subscripts over tile loops and branches, which the backend
  lacks beyond `_prove_uniform_index_in_bounds`.
- Pinned by: in `test/test_cute_mma_batch_scalars.py`,
  `test_a_batch_off_its_tiles_begin_is_refused_pin` over the cases of
  `_REFUSED_INSIDE` (the first kind),
  `test_a_load_of_one_entry_at_a_tiles_scalar_ends_the_bind_pin` (the
  second), `test_a_load_at_no_scalar_of_a_tile_is_refused_by_the_plan_pin`
  (the third) and
  `test_a_table_scaled_value_of_rank_two_is_refused_by_its_plan_pin` (the
  fourth).

## cute-gather-rereads-loaded-tiles

- Area: CuTe `torch.gather`, where a store between its two operands changes
  the first one's tensor and the second one has to stay behind it. It is
  computed there from more than loads and pure ATen or tile operations (the
  value of a loop, a branch or an atomic, `hl.full`, `hl.dot`), or loads
  behind an operation that may write its tensor: a store into that tensor or
  one that may share its memory (a kernel bound under a `torch.compile` trace
  cannot tell), or any other effect.
- What is wrong: The gather reads the source buffer again instead of the
  tile that the kernel already loaded. It runs where memory holds what it
  loads (`order_gathers.py`), and here is no such place. The kernel below
  should return the saved tile's value 1 and returns the stored 0.

  ```python
  import torch
  import helion
  import helion.language as hl

  @helion.kernel(
      backend="cute", static_shapes=True, config=helion.Config(block_sizes=[1, 1])
  )
  def gather_after_write(x):
      out = torch.empty_like(x)
      for m, n in hl.tile(x.shape):
          saved = x[m, n]
          x[m, n] = saved - 1
          out[m, n] = torch.gather(saved, 0, x[m, n])
      return out

  x = torch.ones((1, 1), device="cuda", dtype=torch.int64)
  print(gather_after_write(x))
  ```
- Since: The kernel above returns `[[0]]` in the CPU model
  (`helion/_testing/cute_thread_model.py`), on `18fd45b6e` and with
  `order_gathers.py`.
- Why deferred: Reusing the saved tile may require moving values between
  threads. In eager PyTorch, save `snapshot = x.clone()` before the write
  and gather from it outside the kernel. For tile-local indices,
  [gather each tile separately](docs/backends.md#cute-dsl).
- Pinned by: `test_no_load_passes_an_assembly` in
  `test/test_cute_gathers_ahead_of_stores.py` (the order of the operations).

## linear-attention-delta-rule-bf16-backward

- Area: backward of `helion.experimental.linear_attention` `DELTA_RULE`
  for bfloat16 inputs, Triton backend, measured on MI350.
- What is wrong: build FLA `DeltaNet(hidden_size=256, num_heads=4,
  use_short_conv=True, qk_norm="l2", use_beta=True)` with the CPU generator
  seeded to `s`, then cast to bfloat16. After `torch.manual_seed(42)`, draw
  `hidden = torch.randn(2, 128, 256, device="cuda", dtype=torch.bfloat16)` and
  replace `chunk_delta_rule` with the engine.
  Against a float32 reference the input gradient of `out.sum()` is
  0.070-0.113 off in relative norm for seeds 0..15 and 42, where FLA's
  bf16 kernels are 0.0073-0.0077 off. Both forwards are 0.0067-0.0070 off
  and the float32 engine is 4.5e-7 off, so the engine's bf16 chunk
  backward rounds where FLA's does not. Against FLA's bf16 kernels the
  error exceeds the test bound of 0.10 for seeds 2, 6, 7 and 8, and is
  0.070 at seed 42.
- Since: on `main` when this entry was added.
- Why deferred: widening the rounding intermediate changes the backward
  kernels' dtypes, memory use, configs and timing. Judging it takes
  accuracy and timing runs on the NVIDIA GPUs the engine is tuned for.
- Pinned by: the bound of 0.10 against FLA's bf16 kernels, at the seed-42
  weights, of
  `test/test_examples.py::TestExamples::test_linear_monkeypatch_delta_rule`.

## cute-grouped-reduce-charged-above-its-buffer

- Area: the shared-memory check of the CuTe strided thread reduction
  (`grouped_reduce` in `emit_strided_thread_reduction` of
  `helion/_compiler/cute/reduction_emitter.py`, for a group of whole warps,
  `group_span % 32 == 0`), for the reduces that
  `_cute_grouped_reduce_shared_two_stage` routes to its interleaved block
  form: a power-of-two `pre` of at least 64 that divides `group_span`,
  and, by one element, to its serial form (`pre=1`, one group of 2 to 8
  warps). A budget between the reduce's buffer and the charge refuses a
  reduce that fits: the budget of kernels on GPUs with 101376 bytes of
  opt-in shared memory per block (sm_86, sm_89 and sm_120 parts), and
  that of CPU binds under a device model or a reduction budget below the
  charge (135168 bytes for an 8-byte reduce at `pre=512,
  group_span=1024`), such as the RTX 5090 model (`target_facts.RTX5090`).
  The lane-loop finalize
  (`register_tile_reductions._finalize_marker`) charges each copy of a
  cross-warp combine other than a sum or a product by the same count
  (read in the code, not measured).
- What is wrong: the check charges
  `group_count * pre * (group_span // 32 + 1)` elements, but the
  interleaved block form allocates `group_count * (group_span + pre)`. A
  reduce that fits is refused with `BackendUnsupported` (strided
  reduction exceeds the shared-memory budget).

  ```python
  for tile_m in hl.tile(m):
      acc = hl.zeros([tile_m], dtype=x.dtype)
      for tile_n in hl.tile(n):
          acc = acc + torch.sum(x[tile_m, tile_n], dim=-1)
      out[tile_m] = acc
  ```

  With int64 or float64 `x` of [1024, 8] at `block_sizes=[512, 2],
  num_threads=[512, 2]` (`pre=512, group_span=1024`), 135168 bytes are
  charged and 12288 allocated. On a CPU bind under the RTX5090 model with
  a 101376-byte budget both are refused, and float32 renders. The
  lane-loop finalize charges the same count, read in the code and not
  measured.
- Since: on `main` when this entry was added.
- Why deferred: charging the routed buffer
  (`smem_footprint._shared_two_stage_elements`) admits configs that have
  never run on sm_86, sm_89 or sm_120 GPUs and changes code and timing
  there. Judging it takes runs on such parts.
- Pinned by: the 20000-byte case of
  `test/test_cute_sibling_layout_safety.py::test_unavailable_strided_reduce_storage_does_not_fall_back_to_wrong_warp`,
  which expects the int64 reduce at `pre=128, group_span=1024` refused
  under that budget (with the routed charge at the emitter's check it
  renders; tried on `c0e91ae08`).

## vector-lane-reduction-hoist

- Area: CuTe `hoist_warp_reduce` and the lane loops it leaves alone, at
  configs with a `cute_vector_widths` entry above 1.
- What is wrong: the pass checks only some statements of a vector lane
  loop, and a loop it leaves alone keeps a per-lane reduce whose result
  is read as the tile's. Two kernels over fp32 `x` of 16 x 126 at
  `block_sizes [4, 128]`, `num_threads [0, 32]`,
  `cute_vector_widths [1, 4]` follow. In the column loop set `v = x[tile_m,
  tile_n]`. Initialize per-row `total` and `top` with
  `hl.zeros([tile_m])` before that loop and store them afterwards.

  ```python
  # the write is placed ahead of the tile's loads
  x[tile_m, 0] = total
  total = total + v.sum(-1)
  # total and top, read after the loop, are one lane's
  x[tile_m, tile_n] = v + 1
  total = v.sum(-1)
  top = v.amax(-1)
  ```

  `_per_lane_reduce_escape()` also misses other spellings. `KEEP` is the
  load and element store that keep the V-loop, and `RED(x)` is
  `cute.arch.warp_reduction_sum(x, threads_in_group=4)`. Each list below
  is accepted by `hoist_warp_reduce_from_vloop()` and left as written. Run
  each list inside `for tile_offset_1 in range(0, 16, 16):` after setting
  `tile_end = cutlass.Int32(tile_offset_1 + 16)`. Start `acc`, `acc1`, `acc2`
  and `row` at 0, `flag` true, `best` at -inf and `share` at
  0.5. Use ones for `_v0` where specified and 1 to 16 otherwise. On a model of
  four threads in lockstep each stores the first value in its
  comment where the program stores the second.

  ```python
  # a conditional expression hides the count, ones: acc 9 for 0
  count = cutlass.Float32(tile_end - tile_offset_1)
  for vec_lane_1 in cutlass.range_constexpr(4):
      KEEP
      denom = count if flag else v
      s = cutlass.Float32(RED(v))
      d = v - s / denom
      acc = acc + cutlass.Float32(RED(d * d))
  # a count under a named mask's control, ones: acc 9 for 0
  weight = cutlass.Float32(0.0)
  for j in range(16):
      keep = tile_offset_1 + j < tile_end
      if keep:
          weight = weight + 1
  for vec_lane_1 in cutlass.range_constexpr(4):
      KEEP
      s = cutlass.Float32(RED(v))
      d = v - s / weight
      acc = acc + cutlass.Float32(RED(d * d))
  # a count a call writes into a fragment under a merged spelling (renames frag_9=frag): acc 2.710938 for 4.25
  count = cutlass.Float32(tile_end - tile_offset_1)
  frag = cute.make_rmem_tensor((1,), cutlass.Float32)
  frag_9.fill(count)
  for vec_lane_1 in cutlass.range_constexpr(4):
      KEEP
      s = cutlass.Float32(RED(v))
      mean_c = s / frag[0]
      acc = acc + (mean_c - acc) * share
      acc1 = acc1 + cutlass.Float32(RED(v * v))
  # a lane's partial taken by a branch and stored after the loop: out1[row] 58 for 136
  for vec_lane_1 in cutlass.range_constexpr(4):
      KEEP
      s = cutlass.Float32(RED(v))
      if s > best:
          best = s
      acc = acc + cutlass.Float32(RED(v * v))
  (out1.iterator + row).store(best)
  ```

  Some related forms are refused today by `_refuse_unchecked_vloops()`.
  Also refused: a reduce of a value computed from a reduce's result and
  from no value of a lane (`sum(amax(v).expand_as(v))`,
  `_reduces_a_result_alone()`); and a reduce of a lane's values that the
  pass does not fold (a combine that is none of
  `reduce_call.DIRECT_COMBINES`) whose result a folded reduce's input, a
  per-element store or a packet append of the lane reads.
  A loop whose reduces all hoist is refused where a statement that reads
  no value of a lane appends to a packet store's list or is an
  `hl.atomic_add` for each element of the lane
  (`_try_hoist_one_vloop()`), and where the fold loops of two reduces would
  run an atomic, or assembly that is not pure, twice or in another order
  with an access that may touch the same memory
  (`_fold_loops_reorder_a_write()`); a store at one
  address (`row[tile_m] = torch.sum(v, dim=-1)`) hoists and compiles. A loop that
  stays is refused where an append, a store or an atomic at the lane's
  address, or a store at one address takes a value computed from a
  lane's partial (`_stores_a_partial()`), but for the carry as the lane
  ends stored at one address, which the last lane stores as the
  statement behind the loop would. An `hl.atomic_add` at one address is
  judged only where its value spans the lane's axis and the loop holds a
  reduction over its own block: a split-K matmul's add of each lane's
  own sum stays, and so does a store of its running sum.
  Four forms stay open. Three are wrong beside a second store that keeps
  the loop (`out[tile_m, tile_n] = v * 2`), for `x = torch.randint(-4, 5,
  (2, 512), generator=torch.Generator().manual_seed(2)).to(torch.float32)`
  at `block_sizes=[1, 256]`, `num_threads=[0, 32]`,
  `cute_vector_widths=[1, 8]` and static shapes. A partial taken by a
  branch (the last list above): `if part > best: best = part` behind
  `part = torch.sum(v, dim=-1)`, with `best` from -inf, leaves [18, 20]
  for [-52, 46] in a CPU model of the device. A carry whose update, made
  once a lane, is not the update made once a tile, stored in a row:
  `total = total * 0.5 + torch.sum(v, dim=-1)` from 0 leaves
  [-5.22, 12.41] for [-104, 52], and
  `top = torch.maximum(top, torch.sum(v, dim=-1))` from -inf leaves
  [18, 20] for [-52, 46], in the model and on a GB300. An atomic of another
  operation than an add at one address, of a value computed from a
  lane's partial: `hl.atomic_max(count, [0], part[:, None].expand_as(v))`
  behind `part = torch.sum(v, dim=-1)` and `total = total + part`, with
  `count` from -99, leaves 20 for 46, in the model and on a GB300. The
  fourth is read from the code and was not run: a partial that reaches a
  store through memory, or through a call that changes an argument,
  which the names of the lane body do not show.
- Since: on `main` when this entry was added; the statement lists were
  measured on a5e5b3a09.
- Why deferred: the passes decide by text patterns, so fixing these
  forms leaves the next spelling open. It needs a redesign with one
  parser for every cross-thread reduce and a model of the lane loop. An
  atomic of another operation than an add needs a rule that matches its
  operation with the reduction's and tells a lane's own result from a
  value the loop carries.
- Pinned by: the refusals above, test/test_cute_vector_lane_partials.py
  (`test_an_unfoldable_loop_that_keeps_an_own_block_reduction_is_refused`,
  `test_an_own_block_loop_is_refused_wherever_it_stands`,
  `test_a_reduce_of_another_block_with_a_site_key_is_no_own_block_site`,
  `test_a_loop_the_walk_does_not_reach_is_checked`,
  `test_a_count_updated_in_the_loop_stays_the_tiles_extent`; for a
  statement that keeps reduces of which one reads a reduce's result,
  `test_a_statement_that_keeps_two_reduces_one_of_which_reads_the_other_is_refused`
  and
  `test_a_reduce_that_reads_a_carried_partial_is_refused_around_a_statement`,
  and under a `while`, a `try` or a `match`
  `test_a_loop_the_walk_does_not_reach_is_refused_for_a_reduce_that_reads_a_partial`
  and `test_a_loop_the_walk_does_not_reach_stays_where_the_walk_leaves_it`),
  and for a reduce of a reduce's result alone and a reduce the pass
  does not fold in a fold loop test/test_cute_lane_free_reductions.py
  (`test_a_reduce_of_a_reduce_result_alone_is_refused`,
  `test_an_unfolded_reduce_of_a_lane_value_that_reads_a_result_is_refused`,
  `test_a_lane_value_that_reads_a_reduce_the_pass_does_not_fold_is_refused`,
  `test_a_partial_of_a_reduce_the_pass_does_not_fold_stored_per_element_is_refused`,
  `test_a_reduce_the_pass_does_not_fold_of_a_carried_partial_is_refused`),
  and for a packet store's list test/test_cute_lane_taken_for_block.py
  (`test_an_append_that_reads_no_lane_is_refused_behind_a_hoisted_loop`,
  `test_a_lane_free_value_stored_over_the_tile_is_refused_at_vector_lanes`,
  `test_an_append_of_a_partial_is_refused_in_a_loop_that_stays`,
  `test_an_append_of_no_partial_stays_in_a_loop_that_stays`,
  `test_an_element_stored_from_a_partial_is_refused_in_a_loop_that_stays`,
  `test_a_partial_stored_over_the_tile_is_refused_in_a_loop_that_stays`,
  `test_a_partial_stored_by_the_element_is_refused_in_a_loop_that_stays`,
  `test_a_partial_stored_at_one_address_is_refused_in_a_loop_that_stays`,
  `test_a_partial_stored_in_a_row_is_refused_in_a_loop_that_stays`,
  `test_a_carry_stored_in_a_row_for_some_lanes_is_refused`,
  `test_a_carry_updated_under_a_condition_compiles_stored_in_a_row`,
  `test_carries_changed_under_a_condition_compile_stored_in_rows`,
  `test_a_maximum_written_as_an_if_compiles_stored_in_a_row`,
  `test_the_carries_stored_in_rows_behind_their_updates_compile`,
  `test_the_carries_that_are_linear_in_a_sum_compile_stored_in_rows`,
  `test_a_split_matmuls_running_sum_stays_at_one_address`,
  `test_an_atomic_of_a_partial_is_refused_in_a_loop_that_stays`,
  `test_an_add_of_a_partial_for_each_element_is_refused_in_a_loop_that_stays`,
  `test_an_add_of_the_maximum_for_each_element_is_refused_behind_hoisted_reductions`,
  `test_a_maximum_of_each_lanes_own_maximum_compiles`,
  `test_a_sum_over_another_block_is_added_by_each_lane_of_n`);
  and for an atomic or assembly that two reductions read
  test/test_cute_hoist_warp_reduce_unit.py
  (`test_two_reductions_that_would_repeat_or_reorder_an_atomic_are_refused`,
  `test_a_fence_orders_the_accesses_of_every_tensor`,
  `test_assembly_that_is_not_pure_runs_once`);
  the forms above, none.

## cute-second-lane-fold-loads-behind-a-store-the-call-may-alias

- Area: CuTe `hoist_warp_reduce`, two or more reductions beside a store of
  the element, at configs with a `cute_vector_widths` entry above 1 whose
  elements are loaded one by one. Only in code that serves calls which the
  binding does not check: a module of the ahead-of-time cache without a
  structural policy, and a kernel that a `torch.compile` graph runs on its
  own buffers.
- What is wrong: each reduction gets a fold loop, and the second one loads
  its elements again, behind the stores of the first.
  `KernelTensors.store_keeps_loads()` allows that where the two tensors are
  proven apart, by the storages of the tensors that the kernel was bound to.
  A call with one tensor for both reads the stored values.

  ```python
  # reduced over the first dim of a 4096 x 64 tensor; total and top are stored
  for tile_r in hl.tile(n):
      v = x[tile_r, tile]
      out[tile_r, tile] = v + 1
      total = total + v.sum(0)
      top = torch.maximum(top, v.amax(0))
  ```

  Bound to two tensors, generated as such a module (`without_storage_facts`)
  and called with `x` as `out`, the maximum is 9 for 8 on a B200, in all 18
  configs tried. The sum and the stored values are right, and so is a call
  with two tensors.
- Since: 2e6bb3da1, which folds reductions past stores.
- Why deferred: with the pairs that hold for every call
  (`MemoryFacts.disjoint`) such a loop keeps its reductions, one for each
  lane, and configs with several packets a thread are refused. That is
  slower in every graph and module, also where no call aliases. One fold
  loop for all reductions would load each element once. It is a form of its
  own, with timings of its own.
- Pinned by: none.

## cute-bare-matmul-in-a-k-loop-sums-every-k-tile

- Area: CuTe backend, the scalar matmul fallback (`matmul_fallback.py`,
  `_cute_running_sum_route()`): a matmul in a loop over K tiles whose
  result is stored without an accumulator, at configs where a thread
  holds several elements of the K tile (`block_sizes` above
  `num_threads` on K, at any `cute_vector_widths`) and K takes several
  tiles.
- What is wrong: the store holds the sum over every K tile so far where
  the program stores the tile's product, so the result depends on the
  config.

  ```python
  for tile_m, tile_n in hl.tile([m, n]):
      for tile_k in hl.tile(k):
          out[tile_m, tile_n] = x[tile_m, tile_k] @ y[tile_k, tile_n]
  ```

  The fallback adds each K lane's product to a per-thread running sum
  (`dot_acc`), which it zeroes once ahead of the K loop, and stores the
  sum of it across the threads: `_cute_running_sum_route()` names that
  reduction of the whole K extent as what a stored bare matmul lowers
  to. With one element a thread there is no K lane loop, and each K
  tile's product is stored alone. For fp32 `x` of 2 x 256 and `y` of
  256 x 1, integers of -4..4 from `torch.Generator().manual_seed(2)`
  (`x` drawn first), with static and dynamic shapes alike, in a model of
  the device on the CPU (threads in lockstep; nothing was run on a
  device): at `block_sizes=[1, 1, 128]`, `num_threads=[1, 1, 32]`, two
  K tiles of four elements a thread, `out` is [46, 23], the contraction
  over all of K, for the last tile's [88, 71], with
  `cute_vector_widths=[1, 1, 4]` and `[1, 1, 1]` alike; at
  `block_sizes=[1, 1, 64]` with `cute_vector_widths=[1, 1, 2]`, four
  tiles, [46, 23] for [11, 46]; at `block_sizes=[1, 1, 32]`, eight
  tiles of one element a thread, the program's [21, 26]. With K in one
  tile (`block_sizes=[1, 1, 256]`, `cute_vector_widths=[1, 1, 8]`) the
  store is right. A second store in the K loop
  (`aux[tile_m, tile_k] = x[tile_m, tile_k] * 2`) changes none of these
  values. The accumulated forms (`acc = acc + x[tile_m, tile_k] @
  y[tile_k, tile_n]`, `torch.addmm`) are right at these configs.
- Since: on `main` when the entry was added (57fd9c067).
- Why deferred: the fallback has a route that sums each K tile, the
  "owned" one (`_emit_cute_owned_product_sum()`, which completes a
  tile's sum before its consumers and keeps no running sum), and
  `_cute_running_sum_route()` sends a bare stored matmul down the
  "running" one, whose whole-K reduction it states as that lowering.
  Choosing the owned route for a bare store changes the generated code
  of the one-tile kernels that are right today (a staged product sum
  for each tile where the running sum is reduced once), and it refuses
  every sum but one in fp32, int32 or int64 ("staged matmul sum requires
  FP32, int32 or int64"), which compile today. Which stored matmuls
  rely on the whole-K value, and what the other route costs them, takes
  its own validation and measurements (the tuned matmul records are
  rendered on a device).
- Pinned by: none.

## whole-kept-axis-passes-the-triton-tensor-limit

- Area: Triton default chunk of a rollable axis that no sized reduction
  reads, including the sm90 and sm100 reduction seed.
- What is wrong: The default keeps such an axis whole up to 4096 elements
  whatever the tile's other dims hold, and Triton refuses tensors above
  2**20 elements. With fp32 `x` of 8 x 512 x 4096 and `out` a tensor
  argument of 8 x 512

  ```python
  for tile in hl.tile(x.size(0)):
      out[tile, :] = x[tile, :, :].sum(-1)
  ```

  autotuning off fails to compile on a B200 with a `CompilationError`,
  "numel (2097152) exceeds triton maximum tensor numel (1048576)".
  `block_sizes [1]`, `reduction_loops [8]` compiles and is right. With
  `out` allocated in the kernel the seed rolls the axis at 8, yet three
  forms still fail. They are a second constant store `flags[tile, :] = 1.0`,
  `x` of 2 x 16 x 1048576, and dynamic shapes with a first call of
  8 x 512 x 16 and a second of 8 x 512 x 4096.
- Since: on `main` when the entry was added, where the seed kept the
  default chunk of every such axis and each of these kernels failed in
  the same way. "[autotuner] Size the axis a reduction keeps in the
  Triton reduction seed" narrowed it on sm90 and sm100 to the forms under
  Area.
- Why deferred: each form takes a change of its own, outside the seed.
  - A chunk below the default runs the kernel's accesses in another
    order, so a kernel can take one only where that order is shown not to
    matter and the chunk's tiles are known. For two tensor arguments that
    takes keying the binding on which arguments overlap
    (`register_tensor_alias_specializations`), a check of the storage
    spans of the tensor arguments at every call of such a kernel, and it
    changes the seed, and so the default code, of kernels with an output
    argument that compile today: both take timings of their own. For two
    views of one buffer it takes the proof per element that
    `rolled-sweep-interleaves-overlapping-views` waits for, and for a
    constant or broadcast store, a prefetch or an atomic, live tiles that
    record their regions.
  - Rows of more than 2**19 elements take a chunk of 1, which no config
    holds (`ReductionLoopSpec._normalize` raises it to 8, and the looped
    reduction rejects a block of 1), or a roll of the reduced axis, for
    which the roller gives the kernel no slot beside the kept one.
  - A seed is sized for the extents of the call that binds it. Sizing it
    for every later call takes a bound on the other dims of the tile, or
    a binding keyed on them, which splits the bindings of kernels that
    share one today.
  - On other targets no seed stands in for the default: the default chunk
    itself would have to read the other dims of the tile, which changes
    the default config of every Triton kernel with such an axis.
- Pinned by: none for the error. The seeds that keep the default chunk are
  in `test/test_autotuner_heuristics.py::TestTritonReductionHeuristic`:
  `test_copy_between_arguments_keeps_the_default_chunk` and
  `test_copied_axis_beside_an_unseen_tile_keeps_the_default_chunk`.

## autotune-multi-leaves-the-registered-range-of-a-later-shape

- Area: Triton, CuTe and Pallas: `Kernel.autotune_multi` over arg sets for
  which one block has different registered ranges.
- What is wrong: `_materialize_multi_shape_config` fits each candidate to the
  first arg set and passes the same config on to the others.
  `BlockSizeSpec._normalize` raises a block to its least size, but does not
  hold it to the registered maximum. So a later arg set is measured, and runs,
  with a block that its kernel rules out.

  ```python
  def add_one(x, most: hl.constexpr):  # [4096]
      out = torch.empty_like(x)
      block = hl.register_block_size(1, most)
      for tile in hl.tile(x.size(0), block_size=block):
          out[tile] = x[tile] + 1
      return out
  ```

  Bound with `most=64` first and `most=8` second, these are two bindings with
  one search space, and a candidate with blocks of 64 keeps them for the second
  (bound on a CPU at `main` 93d5a17b6, Triton and CuTe). This kernel is right in
  any block. One that relies on its maximum need not be.
- Since: on `main` when the entry was added.
- Why deferred: Many kernels register a maximum that comes from a shape, as
  `hl.register_block_size(x.size(0))`, so the arg sets of a joint search often
  have different ranges. Holding each candidate to the smallest one changes the
  configs of kernels that are right today, on each of these backends, and takes
  measurements to judge. A config that a user writes may also leave a range on
  purpose, and is normalized in the same place.
- Pinned by: none.

## cute-seed-opens-search-knobs-at-some-extents

- Area: CuTe search space (`cute_flat_fields`) of a pointwise kernel with
  an outer-invariant operand along its contiguous axis, or of a sum over a
  slice or a loop, and `Kernel.autotune_multi`.
- What is wrong: The search varies `cute_vloop_sink` and `cute_lane_unroll`
  only when a seed sets them, and
  `CutePointwiseVecHeuristic._broadcast_hoist_seeds` fits some extents
  only. Bind only, B200 model

  ```python
  for tile_n, tile_c in hl.tile([n, c]):
      out[tile_n, tile_c] = x[tile_n, tile_c] * weight[tile_c] + bias[tile_c]
  ```

  With fp32 `x` of `[64, 256]` the search takes `cute_lane_unroll` from 1,
  2, 4, 8 and 16 and both `cute_vloop_sink` values. With `[24, 256]` it
  holds them at 1 and False. The fields differ in `search_choices` alone,
  so `ConfigSpec.structural_fingerprint` differs and `autotune_multi` over
  both shapes raises `InvalidAPIUsage` ("structurally compatible ConfigSpec
  instances"). bf16 behaves the same.

  A sum over a slice has the same where only one of two bindings has a
  transposed input:

  ```python
  for tile_y, tile_x in hl.tile(out.size()):
      row = a[tile_y, tile_x, :].float() + b[tile_y, tile_x, :].float()
      out[tile_y, tile_x] = torch.sum(row, -1)
  ```

  With bf16 `a` of `[4, 96, 128]`, a `b` like it and `b =
  torch.empty(4, 128, 96, dtype=torch.bfloat16).mT` differ in `cute_vloop_sink`
  and `cute_lane_unroll`, which `cute_strided_reduction_sites` opens for the
  second, and in `cute_grid_lane_jam`, which a seed of the second opens. fp16
  and fp32 behave the same. int32 and fp64 differ in `cute_grid_lane_jam` alone.

  A sum over a loop beside two or more grid axes has the same, since its seeds
  (`CuteSplitColumnReductionHeuristic`) fit by the extents, by the layouts and by
  the SMs:

  ```python
  for tile_z, tile_x in hl.tile(out.size()):
      acc = hl.zeros([tile_z, tile_x], dtype=torch.float32)
      for tile_r in hl.tile(a.size(1)):
          row = a[tile_z, tile_r, tile_x].float() + b[tile_z, tile_r, tile_x].float()
          acc = acc + torch.sum(row, dim=1)
      out[tile_z, tile_x] = acc
  ```

  With bf16 `a` of `[z, 4, 104]` and `b = torch.empty(4, 104, z,
  dtype=torch.bfloat16).permute(2, 0, 1)` (bound on a CPU with 152 modeled SMs), a
  `z` of 320 has a seed that opens `cute_vloop_sink` and `cute_lane_unroll`, and one
  of 288 has none. That seed is newer than this entry (#6063). Those of longer loops
  are not, nor are those beside one grid axis (`CuteColumnReductionHeuristic`): sums
  of bf16 `[4096, 4096]` over the rows have them, and of `[4000, 4001]` not.
- Since: on `main` when the entry was added.
- Why deferred: Opening or closing the knobs at every extent changes what
  searches time and choose for working kernels, and needs a census and
  timings. Comparing `choices` alone in `autotune_multi` makes the joint
  search depend on arg set order, which is the user's decision.
  `cute_staged_load` and `cute_atomic_add_slots` do depend on it
  (`multi_shape_optional_fields`).
  `autotune_multi` took bindings of a sum with and without a transposed output
  together before sums had that option, and would refuse them now if the
  option had to agree.
- Pinned by: none.

## cute-transposed-copy-seed-lost-for-registered-blocks-of-one

- Area: CuTe, the start configs of a transposed copy
  (`CuteCoalescedTransposeCopyHeuristic`, `block_swizzle`) whose batch, `k` or
  `q` block is registered as (1, 1), and its untuned default.
- What is wrong: `get_seed_configs` names no size for such a block, and
  `_seq_config_list` ends in `NotImplementedError`. `rank_compiler_seed_configs`
  catches that, so the kernel loses these seeds, and the default with them, with
  only a debug log. No value is wrong.

  ```python
  one = hl.register_block_size(1, 1)
  two = hl.register_block_size(1, 1)
  for g, k, r in hl.tile([768, 16, 32], block_size=[one, two, None]):
      out[g, k, r, :] = x[g, r, k, :].transpose(1, 2)
  ```

  For int8 `x` of `[768, 32, 16, 16]` the default stores without the rewrite.
  With `block_size=[1, 1, None]` it has 32 rows in 32 threads, 8 tiles a block
  and the rewrite (bound on a CPU at `main` 93d5a17b6). Over 60 random
  copies of 3 to 48 MB on an H100, tensors that start at a 16-byte boundary run
  at 2.02x with the seed as their default.
- Since: on `main` when the entry was added.
- Why deferred: The repair, a size of 1 for these blocks, changes the default.
  Where a tensor starts one element behind such a boundary, the rewrite does not
  run, and the ordinary body runs in its layout: 0.72x over the same 60 copies,
  and 200 to 3,461 us in the worst. Literal blocks of 1 have that today (0.64x).
  So the default needs a layout for these tensors first, with timings.
- Pinned by: none.

## cute-fragment-captures-across-reused-tile-blocks

- Area: CuTe computed fragments in nested loops that share one
  `hl.register_block_size`.
- What is wrong: In a four-lane outer tile save `ids = outer.index` and
  `saved_end = outer.end`. In a nested two-lane tile with the same block
  ID and origin zero compute `v = ids + inner.begin`, then store
  `torch.cumsum(v, dim=0)` to all of `out`, `v.sum()` to `metrics[0]` and
  `saved_end` to `metrics[1]`. CPU replay of the generated CuTe kernel
  writes `[0, 1, 0, 0]`, 1 and 2 instead of `[0, 1, 3, 6]`, 6 and 4. No
  singleton load or indirect store is needed.
- Since: Present on main at both the stack base `a2f18c2d0` and the
  current main `29c1bc1f2`: CPU replay returns the same wrong values
  there, on the parent `ddfc9ec52`, and on the corrected fragment load.
- Why deferred: Reductions and scans resolve symbolic shape axes against
  the active block, and scalar bounds outlive their loop. Keeping distinct
  bindings needs a loop provenance change beyond fragment-load indexing.
  The workaround is distinct block IDs or consuming the capture before the
  inner loop.
- Pinned by: none.

## triton-grid-product-stored-in-int64

- Area: Python grid-index arithmetic stored as a value, in Triton and in
  ordinary and computed-fragment CuTe kernels.
- What is wrong: For an Int64 output of shape (1, 2), nest
  `for i in hl.grid(2, 4)` inside `for r in hl.grid(1)` and store
  `out[r, i - 2] = i * 2**30`. Eager stores [2147483648, 3221225472]. Both
  backends multiply in Int32 and their SM103 programs store
  [-2147483648, -1073741824], even with `index_dtype=torch.int64`. For a
  top-level Triton grid explicit Int64 gives the eager values. The default
  Triton interpreter reproduces the top-level wrap but misses the nested
  one. Unchecked CuTe computed fragments also multiply in Int32 by default
  but widen first under explicit Int64.
- Since: Pristine main at `229afece6` for both backends; also reproduced
  on `6e81e9c09` for Triton.
- Why deferred: Ordinary lowering must tell Python index arithmetic used
  as a value from address arithmetic and typed tensor math. A fix needs
  coverage of existing configurations and the cost of widening ordinary
  kernels. This entry concerns unchecked stores only.
- Pinned by: `test_grid_induction_product_uses_kernel_index_type` in
  `test/test_cute_fragment_loop_captures.py` checks computed-fragment
  index widths; it does not exercise the ordinary nested-store overflow.

## cpp-fake-mode-tile-provenance

- Area: All Helion backends when PyTorch builds C++ fake tensors
  (`CPP_FAKETENSOR=1`, November 2026 nightly).
- What is wrong: `create_fake_tensor_mode(ShapeEnv())` raises
  `AttributeError` ('CppFakeTensorMode' object has no attribute
  '_get_output_tensor_from_cache_entry') before binding a kernel.
  `CPP_FAKETENSOR=1 pytest test/test_fake_tensor.py::test_fake_tensor_mode_supports_cond`
  reproduces it without CUDA.
- Since: reproduced on upstream main at `f1d2bf392`.
- Why deferred: Skipping the hook makes all three
  `test_bmm_cast_keeps_distinct_tile_axes` cases lose a symbolic tile at
  the cast (the second multiply's `m_block_id` is `None`). A private Python
  mode still receives C++ fake inputs from Dynamo, and
  `_overlap_aliases((x[:4], x[4:8]))` on a strict C++ fake tensor calls
  `data_ptr()` and raises. Alias and layout proofs
  (`CompileEnvironment.live_example_input`) need agreement across backends.
- Pinned by: `test/test_fake_tensor.py::test_fake_tensor_mode_supports_cond`
  and `test_bmm_cast_keeps_distinct_tile_axes` exercise these constraints in
  the normal Python mode. No C++ mode support is asserted.

## triton-raw-storage-lazy-negative-inputs

- Area: Compiled Triton kernels that consume raw storage of lazy-negative
  views. The shipped B200 MLA preset is the measured example.
- What is wrong: The launcher receives the storage address, not the
  logical negation. With `m` the published `flash_mla.py` module, inputs
  from `m._make_inputs(65, seed=41)` and `q` from `m._kernel_args`,
  `m.flash_mla` called on `torch._neg_view(q)` equals its result for `q`,
  which is incorrect. On B200 with PyTorch 2.14.1 the maximum absolute
  error against `m.reference` on the negated query was 1.390625 for the
  view and 0.00390625 after `resolve_neg()`. Cache reuse exposes the
  problem here but is not required for it.
- Since: reproduced on `main` at `f1d2bf392`.
- Why deferred: Callers can pass `tensor.resolve_neg()`, and a read-only
  kernel could materialize its input. Neither covers other raw-pointer
  consumers or writes through negative views. A shared fix must handle
  fresh and cached launches, graph capture and write propagation.
- Pinned by: none.

## triton-gluon-overlap-across-storage-wrappers

- Area: Triton and Gluon eager binding, prepared-call guards and in-kernel
  ordering for arguments that share memory.
- What is wrong: `y = torch.from_dlpack(x)` shares all bytes of a
  contiguous `x` under a different PyTorch storage. In
  `_store_then_load_argument` of `test/test_storage_alias_keys.py`, bind
  `(x, y)` instead of `(x, x.view_as(x))` with static shapes and a
  four-warp, one-row tile. The ordinary view emits a CTA barrier between
  the write to `x` and the cross-lane read. The DLPack pair reuses the
  disjoint binding, emits none and passes the disjoint prepared guard.
  Both were reproduced with the actual CPU code generators for Triton and
  Gluon. No numerical failure rate is claimed.
- Since: Reproduced on bare main at `fae7cd0e9`, `ba2e8c720` and `854fbf8ce`. The overlap-aware binding from #4531 handles views of one PyTorch storage; it did not cover multiple storage wrappers over one allocation.
- Why deferred: This needs a runtime change shared by both backends.
  Overlap detection, cached partitions and the fast prepared guard must
  agree on occupied bytes and device across storage identities, without
  querying pointers on fake tensors.
- Pinned by: Existing `test/test_storage_alias_keys.py` controls cover same-storage views and disjoint inputs; none currently pins ordering for the DLPack pair.

## grouped-d-shift-store-below-output

- Area: CuTe grouped GEMM over a device layout with a config that names
  `tcgen05_grouped_d_shift=True`. No search proposes the option.
- What is wrong: The shift stores every tile of a group through one rank-3
  TensorMap based M rows below the output (`append_epilogue_tma_wrapper`,
  `arg.iterator - shape0 * stride0`). A group's partial last tile is then
  a store whose box leaves the tensor. Descriptors whose extents hold
  128 KiB get the large allocation class, and PTX ISA 9.5 leaves such a
  store undefined unless 128 KiB from the descriptor's address are
  accessible, here memory the kernel does not own.

  ```python
  out = torch.empty((rows, columns), device=a.device, dtype=a.dtype)
  for group_tile, row_tile, column_tile in hl.tile(
      [groups, rows, columns], block_size=[1, block_m, block_n]
  ):
      group = group_tile.index.sum()
      start = offsets[group]
      extent = offsets[group + 1] - offsets[group]
      row_indices = start + row_tile.index
      valid = row_tile.index < extent
      acc = hl.zeros([row_tile, column_tile], dtype=torch.float32)
      for inner in hl.tile(reduction, block_size=block_k):
          left = hl.load(a, [row_indices, inner], extra_mask=valid[:, None])
          acc = torch.addmm(acc, left, weights[group, column_tile, inner].T)
      hl.store(out, [row_indices, column_tile], acc, extra_mask=valid[:, None])
  ```

  With bf16 `a` of 2048 x 2048, `weights` of 16 x 1536 x 2048, int32
  `offsets` and `helion.Config(block_sizes=[256, 128, 64],
  pid_type="persistent_interleaved", tcgen05_cluster_m=2,
  tcgen05_grouped_mode="worklist_nm", tcgen05_grouped_full_allocation_a=True,
  tcgen05_grouped_d_shift=True)`, the wrapper plans carry
  `'bounded_output_shift': True`. Measured on a B200 (driver 580.82.07)
  only, a store through such a descriptor writes the in-bounds bytes and
  touches no other page. No wrong result or fault is known.
- Since: on `main` when this entry was added, where the autotuner proposed
  the option as well (178 of the 214 compiler seeds of the binding above,
  and a coordinate of every search of it). "[cutedsl] Keep the bounded
  grouped D shift out of autotune seeds and search" narrowed it to configs
  that name the option.
- Why deferred: The CuTe DSL chooses the descriptor class inside compiled
  host code that Helion cannot reach. Per-group or cleared small-class
  descriptors change generated code and timing for every such config (on
  that B200 the same config without the option is 0.1% to 6.5% slower),
  and refusing the option breaks saved configs.
- Pinned by: the descriptor's address and extents, in
  `test/test_cute_grouped_d_shift.py::test_fixed_bounded_d_view_and_live_coordinates_mask_exact_rows`;
  that a config which names the option still compiles to it, and that no
  search proposes it, in `test/test_cute_grouped_d_shift_gate.py`
  (`test_an_explicit_config_keeps_the_shift_and_its_code`,
  `test_a_search_gets_no_seed_that_stores_through_the_shift`).

## cute-flash-sentinel-start-taken-for-minus-inf

- Area: CuTe fused flash attention forward
  (`_attention_loop_starts_fused`) for kernels whose running max starts at
  a finite sentinel such as `-1e30`. Not a collapsed kernel whose stage is
  captured as flex regions (`collapsed_flex_match.py`): its plan carries
  the start (`AttentionScorePlan.sentinel_start`) and its bodies finish
  each row with it.
- What is wrong: Fused bodies start rows from `(m, l, acc) = (-inf, 0, 0)`
  but are taken for a sentinel start `m0` at or below about -2.5e9 (fp32).
  Results differ on rows that see no score above `m0`. Each case compares
  eager (`ref_mode=helion.RefMode.EAGER`) with the fused body at
  `block_sizes=[1, 128, 128]` on a B200, shape (1, 2, 256, 64).
  `_attention_from` with `hl.constexpr` starts `-(2**32)`, 1.0 and 0.0 on
  bf16 `q = 2**16`, `k = -(2**16)`, `v = 1` stores 0 eagerly and 1 fused.
  `cute_row_kv_begin_mask_attention_with_lse` started at `-1e30`, fp16,
  `kv_begin = 256` on rows 128 to 255, stores an LSE of `-1e30` eagerly
  and `-inf` fused. `cute_biased_attention` started at `-1e30` with an
  fp16 bias of `-inf` on those rows stores 0 eagerly and NaN fused.
- Since: on `main` when the entry was added. `main` at `6972d8c3b` fuses
  every start and gives the same three results; the start check that came
  with this entry declines the other starts and leaves the sentinel.
- Why deferred: Declining the sentinel moves the six fused attention-gym
  variants and `attention_mla` to the generic lowering. Reproducing it
  needs an epilogue in every body family that combines the kernel's start
  with the body's result, with device tests for each family.
- Pinned by: `test/test_cute_flash_start_values.py`,
  `test_a_running_max_from_minus_infinity_or_a_sentinel_is_fused[sentinel-max]`,
  holds that the sentinel start is fused. None holds the three results.

## cute-flash-exponent-centring-at-large-scores

- Area: CuTe backend, the fused flash attention forward, the dedicated
  plans and the FlexAttention kernel (the bodies' exp2 packets in
  `helion/_compiler/cute/_flash_runtime.py`, for example
  `fa4_disc_exp_convert_store_pipe`), for scores so large that an fp32 ulp
  of the scaled row max is a visible part of a base-2 exponent.
- What is wrong: the bodies compute each probability as
  `exp2(fma(score, scale, -(row_max * scale)))`. The product inside the
  FMA is exact; the subtracted `row_max * scale` was rounded to fp32. The
  kernel as written rounds `score * scale` for every element (the scale is
  on Q, or a multiply of the scores) and subtracts the rounded max, so the
  largest score of a row sits at exactly 0 and its probability is 1. In
  the body the exponent of the row max is the rounding error of
  `row_max * scale`, up to half an ulp: nothing at a softmax's usual
  scores, up to 256 at a scaled max of 4.6e9, where every probability of
  the row flushes to 0 or overflows.

  ```python
  # examples/attention.py's forward, the output alone
  qk = torch.bmm(q * qk_scale, k.transpose(1, 2), torch.float32)
  m_ij = torch.maximum(m_i, torch.amax(qk, -1))
  p = torch.exp2(qk - m_ij[:, :, None])
  ```

  On fp16 operands of shape (1, 2, 256, 64) with `q = 16384`, `k = -24576`
  and `v = 1`, every score is `-3 * 2**33 * log2(e) / 8`, about -4.6e9.
  The statements give the softmax of equal scores, an output of 1; the
  fused body at `block_sizes=[1, 128, 128]` stores NaN (every probability
  is 0 and so is the row sum). Measured on a GB300 on `main` at
  `377b8f286` with the dedicated dense plan; the FlexAttention plan runs
  the same bodies. A plan whose multiplier is 1 is exact: `row_max * 1`
  is not rounded. That is a collapsed kernel whose stage has a score
  region (`helion/_compiler/cute/collapsed_flex_match.py`, which gives the
  region every multiply). A collapsed kernel with a mask-only stage does
  not have the gap either: its plan subtracts the row max before it
  scales (`AttentionScorePlan.centre_before_scale`, the `centre_first`
  form of `_flash_runtime.centred_exponent_pair`), so a row's largest
  score is at exactly 0 at any size, as on the generic lowering it had
  before it was captured as flex regions. The gap is the dedicated plans'
  and the FlexAttention kernel's.
- Since: on `main` when the entry was added.
- Why deferred: the fix is to subtract the row max before the scale is
  applied, one more packed operation per pair of scores in the hot loop
  of every fused attention kernel. With every exp2 packet centring that
  way and the autotuned configs pinned, six attention kernels with
  dedicated plans ran 1.8% to 13.9% slower on a GB300 (alibi 2.534 to
  2.735 ms, softcap 3.672 to 3.738, prefix-LM 2.168 to 2.470, sliding
  window 0.764 to 0.799, gemma2 0.348 to 0.372, GQA causal 1.460 to
  1.501). Taking that for scores no softmax has is the user's decision;
  the form exists as a plan flag for the bodies a flex plan resolves to
  (the fa4 pair body's chunked softmax and the pair-hosted walk), and
  the dedicated plans' other bodies (the causal resident and stateful
  softmaxes, the one-pass and row programs, the alternating family)
  would need it first.
- Pinned by: `test/test_cute_collapsed_flex_gpu.py`,
  `test_scores_of_billions_are_centred_like_the_kernel`, holds the form
  that centres first; none holds the dedicated plans' result.

## tile-index-traced-narrower-than-widened-root

- Area: `tile.index` of a Triton root grid whose lane coordinates codegen
  widens to Int64 (`_root_coordinate_dtype` in `tile_strategy.py`).
- What is wrong: `tile.index` is traced with the kernel's index dtype
  (Int32 by default) while codegen uses Int64. All results are from the
  Triton interpreter on the CPU. With `pid_type="persistent_blocked"`,
  `HELION_DEBUG_DTYPE_ASSERTS=1` and `bs = hl.register_block_size(4)`, use two
  eight-element int64 outputs. First run `for t in hl.tile(0, block_size=bs):
  out[t.index % 8] = t.index`. The second root `hl.tile(2**31, 2**31 + 2,
  block_size=bs)` storing
  `other[t.index % 8] = t.index` gives `[-2147483648, -2147483647]`
  instead of `[2147483648, 2147483649]`. Without the asserts, with
  `static_shapes=False` and `hl.tile(start, stop, block_size=4)` from
  `2**40 - 3` to `2**40 + 3`, `tile.index * 2` stores the low 32 bits (-6
  to 4) and `tile.index - tile.begin` stores `2**40 + 0` to `2**40 + 3`
  instead of 0 to 3. For `hl.tile(2, 5)` and an Int32 `x` of 2**31 - 1 at
  index 4, `x[tile] * tile.index` is 8589934588 where reference mode has
  -4.
- Since: #4671 (`92ae27838`), which chose each root's coordinate width
  apart from the storage index type.
- Why deferred: The width codegen picks depends on the config and on host
  size origins, while `tile.index` is traced once, before any config, for
  a block id that several roots can share. Tracing Int64 for every such
  root changes the generated code of ordinary shifted roots.
- Pinned by: `test_an_empty_root_does_not_narrow_a_later_live_root` in
  `test/test_cartesian_grid_codegen.py` runs with `debug_dtype_asserts`
  off and checks the stores above without the asserts. In
  `test/test_unsigned_index_operand.py`,
  `test_a_wide_tiles_index_times_a_number_keeps_its_low_32_bits` holds
  the narrowed product and
  `test_a_shifted_tiles_index_times_a_tile_is_computed_in_int64` the
  index with a tile.

## aot-export-serves-other-input-classes

- Area: AOT standalone export in compile mode (`HELION_AOT_MODE=compile`),
  Triton and CuTe, dynamic exports and, of the static export, the base
  pointer residue and the default dtype. In that mode also the calls in
  process under another default dtype, on every backend.
- What is wrong: a dynamic export without a structural policy holds the
  code of one binding, the one whose compile-mode call exported last, and
  sends every admitted call to it. Its dispatcher checks the index width,
  the values of `hl.specialize` and `hl.constexpr` inputs and the zero
  predicates of scalar expressions (`CompileEnvironment.input_zero_checks`).
  Among several stored configs the heuristic's key picks one. It misses
  runtime input specializations (`CompileEnvironment.runtime_input_specializations`,
  including CuTe's `cute_persistent_vec_alignment_matrix_v4` packet residues),
  other size guard facts (`BoundKernel._guarded_input_facts`), dtype and rank.
  The code is the binding's own, generated with its dispatch guards taken
  as enforced, so it holds for the class of the exporting call alone.

  A size guard fact, Triton. A compile-mode call of `add_one` below with a
  `[64, 1]` input exports a kernel without the second dim (the binding's
  fact is `x.size(1) == 1`), and the exported function returns 511 wrong
  elements of 512 for a `[64, 8]` input. In process the two shapes are two
  bindings and both results are right. Measured with Triton's CPU
  interpreter as the launcher:

  ```python
  # CUDA_VISIBLE_DEVICES="" HELION_AOT_MODE=compile \
  #     HELION_AOT_DATA_DIR=$PWD/aot python repro.py
  import pathlib
  from unittest.mock import patch

  import torch

  import helion
  from helion._hardware import HardwareInfo
  from helion._testing import cpu_render_target
  from helion._testing.cute_codegen import load_generated_module
  from helion._testing.triton_codegen import interpret_triton_kernel

  here = pathlib.Path(__file__).resolve().parent
  (here / "k.py").write_text(
      "import torch\n"
      "import helion.language as hl\n"
      "def add_one(x):\n"
      "    out = torch.empty_like(x)\n"
      "    for tile in hl.tile(x.size()):\n"
      "        out[tile] = x[tile] + 1\n"
      "    return out\n"
  )
  (here / "aot").mkdir(exist_ok=True)
  (here / "aot" / "heuristic_add_one.py").write_text(
      "CONFIGS = [{'block_sizes': [8, 8]}]\n"
      "def autotune_add_one(*args):\n"
      "    return CONFIGS[0]\n"
  )
  kernel = helion.aot_kernel(
      load_generated_module(here / "k.py").add_one, backend="triton"
  )
  # The process has no device.
  hardware = HardwareInfo("cuda", "none", "13.0", "sm100")
  with (
      cpu_render_target(),
      patch(
          "helion.autotuner.aot_cache.get_hardware_info",
          return_value=hardware,
      ),
  ):
      x = torch.randn(64, 1)
      # What a compile-mode call does.
      kernel.bind((x,)).autotune((x,), force=False)
  add_one = load_generated_module(here / "k_add_one_standalone.py").add_one
  y = torch.randn(64, 8)
  wrong = add_one(y, _launcher=interpret_triton_kernel) != y + 1
  print(int(wrong.sum()), "of", y.numel())
  ```

  Packet residues, CuTe. A row sum, `out[row] = x[row, :].float().sum(-1)`
  for `row in hl.tile(x.shape[0])`, with the stored config
  `block_sizes=[1], reduction_loops=[32], num_threads=[1, 4],
  cute_vector_widths=[8, 1]`, is exported by a compile-mode call with a
  fresh `[64, 64]` bf16 input: its kernel loads a row in packets of eight
  lanes. The exported function launches that kernel for an input of the
  same shape two bytes into its storage, and for a `[64, 61]` input. In
  process the three inputs are three bindings, and the code of the other
  two has no packet load. These are launches recorded on CPU from the
  generated source; no device ran them. The static export keys a variant
  by dtype, shape and stride, so it launches the packet kernel for the
  `[64, 64]` view two bytes into its storage as well.

  The default dtype, any export. `out[i] = (x[i] * 0.1).to(torch.float64)`
  for an int32 `x`, exported under float32 and called under
  `torch.set_default_dtype(torch.float64)`, differs from eager in 2,554 of
  3,000 elements with Triton and in 2,574 with CuTe (B200), with static
  dispatch keys and without. In process the call has a binding of its own,
  except in compile mode where the config comes from the AOT cache or a
  custom `autotuner_fn`: such a call may write a file, and runs the program
  of the first call (`Kernel._default_dtype_key`).

  Under a structural policy the export keeps a variant for each class of
  the runtime input specializations and raises `ValueError` ("No standalone
  variant") for the unaligned view and for the `[64, 61]` input. It keeps
  the scalar zero predicates but misses other size guard facts.
  `add_one` exported at `[1, 64]` with the CuTe
  backend launches the kernel of `[1, 64]` for a `[9, 64]` input (recorded
  on CPU). The two inputs are two bindings with one variant key and other
  code, so a compile-mode call of the second into the same file stops with
  `StructuralPolicyError` ("Dynamic standalone binding collision"), in
  either order.
  One guard fact is not generated into a dynamic export's code: whether an
  input of a load under an `extra_mask` has elements
  (`key_masked_load_zero_extents`). An AOT cache holds a dynamic-shape
  binding to code generated without the guard facts, in every mode
  (`AOTAutotuneCache._hold_to_exported_code`,
  `CompileEnvironment.guard_facts_enforced`), where no masked load rests on
  that one, so a table with elements and one without share a variant whose
  code holds for both.
- Since: reproduced on `main` at `a3a16f6c4`.
- Why deferred: the export is built on one binding's code per file. A class
  check in the dispatcher would refuse calls served correctly today, and
  per-class variants or guard-free code change which calls a file accepts
  or how fast it serves them.
- Pinned by: `test_a_plain_dynamic_export_rejects_a_binding_the_hook_answers_otherwise_for`
  and `test_dynamic_standalone_still_accepts_pointer_config` in
  `test/test_aot_autotuning.py` hold the design (the binding that exports
  last writes the file, which serves the calls of other shapes), and
  `test_dynamic_standalone_checks_baked_inputs` and
  `test_dynamic_standalone_checks_zero_predicates` its input checks.

## cute-pair-lane-math-in-an-unversioned-aot-export

- Area: CuTe, the standalone export of an unversioned AOT bundle
  (`aot_compile.generate_standalone_file`) of a kernel whose lanes
  `cute_pair_lane_math` pairs, at a config that does not turn the option
  off: fp32 exps in lanes that the config unrolls (`cute_lane_unroll`)
  were run; by reading, the pass's paired log1ps and exact divisions are
  calls of helpers in the same way, and so are the packed bf16 and fp16
  maxima and minima of `pack_half_extremum_folds`, which the same gate
  turns on.
- What is wrong: the option is on wherever the kernel offers it
  (`pipeline._pair_lane_math_on`), and its gate has no condition for a
  binding whose code such a bundle may hold
  (`ConfigSpec.unversioned_aot_code`), which the gates of
  `cute_asm_packets` and `cute_masked_packets` have. A paired exp is a
  call of `_cute_exp_f32x2_parts`, whose import
  (`from helion._compiler.cute.device.ptx import exp_f32x2_parts as
  _cute_exp_f32x2_parts`) is not among the Helion imports that the export
  takes: it raises `ValueError: unsupported Helion import in standalone
  AOT input`, where it writes the module of the same config with
  `cute_pair_lane_math=False`. Reproducer, on the CPU (`cpu_bind` at
  capability (10, 0), then `config_spec.unversioned_aot_owner = True`):
  the one statement `out[tile_s, tile_c] = torch.sum(torch.exp(x[tile_s,
  :, tile_c]), dim=1)` in `for tile_s, tile_c in hl.tile([splits,
  channels])`, `static_shapes=True`, on an fp32 tensor of 8 x 100 x 48 at
  `block_sizes=[1, 16]`, `num_threads=[0, 16, 2]`,
  `reduction_loops=[16]`, `cute_lane_unroll=8`. The code holds one
  `_cute_exp_f32x2_parts(` call and the import, with the option set and
  with the option not named, and the export raises; with the option
  False it writes a module of 60 lines; the binding's default config,
  which has no lanes to pair, is exported (53 lines). Run on `main` at
  e073a804c.
- Since: on `main` when the entry was added.
- Why deferred: both fixes change what works today, and which one is a
  decision about the option. The condition that the other two gates have
  takes a lowering that is on by default from every binding that a bundle
  may hold and that has lanes to pair, in the process that tunes and runs
  it as well as in the export, so what it costs those kernels takes
  measurements on a device. An export that takes the helpers, by their
  imports or with their source inlined as the Helion-free output of
  `to_code` inlines its helpers, changes the fixed set of imports that the
  export's contract is.
- Pinned by: none.

## cute-packet-helpers-in-an-unversioned-aot-export

- Area: CuTe, the standalone export of an unversioned AOT bundle
  (`aot_compile.generate_standalone_file`) of a kernel at a config whose
  lanes store or load packets by a helper: the packet stores of
  `vec_utils` were run, and the predicated loads of `masked_packet_load`
  beside them.
- What is wrong: the export takes no packet helper: it raises
  `ValueError: unsupported Helion import in standalone AOT input` for the
  import of `_cute_store_u16_vec` or `_cute_store_u32_vec`
  (`helion._compiler.cute.vec_utils`). The gates of a binding whose code
  such a bundle may hold (`ConfigSpec.unversioned_aot_code`) keep out
  copied rows, and bool, integer, fp64 and FP8 stores into a caller's
  tensor, but not the fp16, bf16 and fp32 stores of a tile's lanes.
  Reproducer, on the CPU (`cpu_bind`, then
  `config_spec.unversioned_aot_owner = True`):

  ```python
  @helion.kernel(backend="cute", static_shapes=True)
  def doubled(x):
      out = torch.empty_like(x)
      for tile_m, tile_n in hl.tile(x.shape):
          out[tile_m, tile_n] = x[tile_m, tile_n] * 2.0
      return out
  ```

  on a bf16 or an fp32 tensor of 64 x 1024 at `block_sizes=[1, 256]`,
  `num_threads=[0, 32]`, `cute_vector_widths=[1, 8]`: the code imports
  `store_u16_vec` (bf16) or `store_u32_vec` (fp32) and the export raises;
  at `cute_vector_widths=[1, 1]` and at the default config it writes the
  module. `rows_of_eight` of `test/test_cute_picked_row_packets.py` at its
  eight-lane config imports `masked_packet_load.load_v16b_if` as well. Run
  on `main` at e073a804c.
- Since: on `main` when the entry was added.
- Why deferred: both fixes change what works today. Keeping packets out of
  every binding that a bundle may hold takes the vector lanes from kernels
  that are tuned and run in process with them, which takes measurements on
  a device. An export that takes the helpers changes the fixed set of
  imports that the export's contract is, as for
  cute-pair-lane-math-in-an-unversioned-aot-export.
- Pinned by: none.

## dispatch-does-not-key-guarded-values

- Area: binding dispatch (`BoundKernel._guarded_input_facts`,
  `_number_key`) and the static-shape stand-in (`_to_fake_tensor`), every
  backend, measured through a CuTe masked tile packet.
- What is wrong: a trace turns a value that it compares into a literal under
  a guard, and takes some values of its example inputs for constants. The
  key of a binding does not hold every such value. It holds the sizes that
  the trace of a dynamic-shape binding specializes, replaces or equates and
  the `!= 1` guards that code generation records, every tensor size of a
  static-shape binding, and a value that the kernel `hl.specialize`s. It
  does not hold a guard that only bounds a size of a dynamic-shape binding.
  A dynamic binding checks the zero predicates of scalar expressions on
  sizes, strides and storage offsets. For a helper that reads a stride
  of a view it creates, the zero checks on input strides can miss a
  change of positive stride (form 5 of `host-tensor-under-a-device-name`).
  A static trace still reads 0 for
  every input's storage offset. Both key a plain number argument by type
  alone and omit numbers the wrapper reads from tensor data.
  A tensor that the wrapper sizes by `min(driver.size(0), 64)`
  is traced, for a driver of 128 elements, with the literal extent 64
  under the guard `driver.size(0) > 64`. A smaller positive driver can
  get the same binding and run code generated for 64 elements on a
  shorter tensor.

  ```python
  CONFIG = helion.Config(
      block_sizes=[1, 64], num_threads=[0, 16], cute_vector_widths=[1, 4]
  )

  @helion.kernel(
      backend="cute",
      static_shapes=False,
      config=CONFIG,
      ignore_warnings=[helion.exc.TensorOperationInWrapper],
  )
  def rows_of_flags(driver, flags):
      k = min(driver.size(0), 64)
      table = torch.zeros([k], dtype=torch.float16, device=driver.device)
      n = flags.size(0)
      out = torch.empty([n, 64], dtype=torch.float16, device=driver.device)
      for tile_n, tile_k in hl.tile([n, 64]):
          keep = flags[tile_n]
          out[tile_n, tile_k] = hl.load(
              table, [None, tile_k], extra_mask=(keep > 0)[:, None]
          )
      return out
  ```

  `flags` holds eight int32 zeros, so every load is masked off and the
  program is valid for a table of any length. In the original reproducer,
  after a call with an fp32 driver of 128 elements, a call with a driver
  of 0 elements used the same binding and stopped with
  `CUDA error: an illegal memory access was
  encountered`: the kernel loads the table in packets of four elements, a
  packet whose mask fails reads the table's first elements, and the table
  has none. A driver of 8 elements returns zeros. Measured on `main` at
  `a3a16f6c4` on a B200 with PyTorch 2.15.0. On CPU, drivers of 8, 16,
  64 and 256 elements still share the binding of 128. A driver of 0
  now gets a separate binding whose code omits the packet load.

  With `static_shapes=True` each length of the driver has a binding of its
  own, and the program fails the same way where the number is no tensor
  size. The kernel takes `(flags, n: int)` and sizes the table by
  `min(n, 64)`, or takes `(flags, lengths)` and sizes it by
  `min(int(lengths[0].item()), 64)`. In both, a call for 0 after a call for
  128 is served by the same binding and stops with the same error, and a
  call for 8 returns zeros (the same revision and machine). On CPU the
  trace of the first has the guard `n > 64` on the argument, the trace of
  the second equates the number that it read with its hint, 8192, and a
  number from a tuple argument or from a module global is guarded like the
  argument. A kernel that binds while a profiler runs records no guard at
  all (`KernelCompiler._compilation_context` suppresses them) and has the
  same literal.

  The third form takes `(flags)` and sizes the table by
  `64 - flags.storage_offset()`. A static-shape trace stands in for an
  input with a tensor of its own at the input's sizes and strides
  (`CompileEnvironment._to_fake_tensor`, `torch.empty_strided`), so it
  reads 0 for the offset of every input, with no symbol and no guard, and
  the table has 64 elements in the trace whichever view binds first;
  `_tensor_key` keys a tensor by its dtype, sizes and strides. With
  `backing` an int32 tensor of 128 zeros, a call with `backing[64:72]`
  stops with the same error, as the first call of the kernel and after a
  call with `backing[:8]`, which the same binding serves, and a call with
  `backing[56:64]` returns zeros, first or second (the same revision and
  machine). A dynamic-shape trace has the offset as a symbol and the
  table's extent as 64 less that symbol.

  Whatever code generation takes from a literal extent of such a tensor is
  reached the same way; the packet is the reader that was measured.
- Since: on `main` when the entry was added.
- Why deferred: keying bounding guards and number values multiplies
  bindings, compiles and autotunes for every backend, and data-read numbers
  cannot be keyed. Giving the trace the real storage offset changes
  stand-in layouts for all static-shape kernels.
- Pinned by: none.

## cute-packets-trust-what-the-wrapper-read

- Area: CuTe reductions over rows whose length the wrapper changes after
  binding. See `dispatch-does-not-key-guarded-values`.
- What is wrong: the alignment proof now keeps packets off an unproved
  row. The reduction can still count the columns it saw at bind. Let
  `limits` be a module with a mutable integer `which`.

  ```python
  @helion.kernel(backend="cute", static_shapes=True, config=helion.Config(
      block_sizes=[2], num_threads=[2, 16], cute_vector_widths=[4, 1],
      reduction_loops=[64],
  ))
  def total(x, given, out):
      shape = x.new_empty((8, 64 + limits.which)).shape
      v = (given.view, given.resize_)[limits.which](shape)
      for i in hl.tile(8):
          out[i] = given[i, :].sum(-1)
      return out
  ```

  Bind with `limits.which = 0` and reuse with 1. Give each call an fp32
  `x` of shape `[8, 64]`, a fresh `torch.ones(1024)[:512].view(8, 64)`
  as `given` and an `out` of length 8. The second call has 65 ones per
  row. The CPU thread model sums 64 in every row, also after another
  root loop. The generated code on `8d0f08a77` has the same constant
  extent and can also issue misaligned loads. The original packet
  failures for a folded width, a mutable dtype and a selected output
  are covered by `test/test_cute_input_view_layout.py`.
- Since: on `main` at `8d0f08a77`.
- Why deferred: the input's keyed shape predates the indirect metadata
  write. Fixing the extent requires tracking the effect of the selected
  method across aliases and specializing or re-planning the reduction.
- Pinned by: none.

## a-pick-between-arguments-launches-on-the-traced-one

- Area: the launch, every backend, where the wrapper picks one of its
  arguments by a value the binding's key does not hold.
- What is wrong: with a module `limits`

  ```python
  @helion.kernel(static_shapes=True)
  def doubled(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
      rows = (a, b)[limits.which]
      for i in hl.tile(rows.size(0)):
          rows[i] = 2 * rows[i]
      return rows
  ```

  a call with `limits.which` at 1, after one with 0, returns `b`, as the
  wrapper reads `limits.which` again. But the kernel runs on `a`: `a` is
  doubled and `b` stays as it was. `rows = b if limits.which else a` does the
  same. Measured on a B200 with the CuTe and the Triton backend.
- Since: on `main` when the entry was added.
- Why deferred: the picked tensor has the type of the argument, and with it
  the argument's name, by which the launch passes it
  (`DeviceFunction.tensor_arg`). A name of its own for each pick changes the
  launch and the alias facts of every kernel that takes its tensors out of a
  list, on every backend.
- Pinned by: none.

## triton-interpreter-runs-no-exact-libdevice-lowering

- Area: Triton backend under Triton's interpreter (`TRITON_INTERPRET=1`,
  CPU tensors), every lowering that calls
  `triton.language.extra.libdevice`.
- What is wrong: the interpreter's libdevice stubs return None, so the
  kernel raises `InterpreterError` ("cannot convert None of type <class
  'NoneType'> to tensor"). The repro is `out[tile] = torch.exp(x[tile])`,
  or `torch.exp2` or `torch.erf`, on 64 float32 or float64 values with
  `autotune_effort="none"`. At the commit that added this entry, exp, exp2
  and erf without `fast_math` all raise it, with or without
  `TORCHINDUCTOR_USE_FAST_MATH=1`, while the `fast_math` exp and exp2 run.
  Measured on the CPU of an MI350 host, triton-rocm 3.9.0.
- Since: on `main` when the entry was added.
- Why deferred: lowering text calls libdevice directly, Inductor's
  `TritonOverrides` included. A fix must implement each libdevice function
  for the interpreter, or route every call and dtype through a wrapper with
  an interpreter branch as `fast_expf` does.
- Pinned by: none.

## cute-lane-fold-carries-across-lanes

- Area: CuTe cross-lane reduction fold (`fold_lane_reductions`), lane
  bodies without an `if` of their own, configs with several packets a
  thread along a reduced axis.
- What is wrong: the fold splits a lane loop into one loop per reduction.
  A read of a register cache element that a later per-lane statement
  stores then sees the wrong lane's value.

  ```python
  cache = cute.make_rmem_tensor((1,), cutlass.Float32)
  cache[0] = cutlass.Float32(5)
  for lane_1 in cutlass.range_constexpr(2):
      acc = cutlass.Float32(0)
      acc = acc + cache[0] * cutlass.Float32(lane_1 + 1)
      red = cute.arch.warp_reduction_sum(acc)
      cache[0] = cutlass.Float32(lane_1)
      acc2 = cutlass.Float32(0)
      acc2 = acc2 + cutlass.Float32(lane_1)
      red2 = cute.arch.warp_reduction_sum(acc2)
  ```

  Expected `red` is 5 (lanes add 5 and 0). The folded code adds 5 and 10
  and gives 15, while `red2` is right. The same fails with one reduction
  when the read goes through another name for the same registers
  (`alias = cache`, `cache[None]`, a call result). Measured with a
  one-thread interpreter of the pass's input and output, not on hardware.
- Since: on `main` (db6889215) when this entry was added.
- Why deferred: a correct guard needs element-level flow and alias
  analysis of the lane body, which is a redesign of the guard. A per-cache
  refusal would refuse folds that are right today, such as a cache each
  lane fills before reading it.
- Pinned by: none.

## supervisor-cleanup-walks-all-of-proc

- Area: Linux test and review supervisors on kernels without a readable
  `/proc/thread-self/children`, where adopted workers are found through
  `/proc/<pid>/stat`.
- What is wrong: on cancellation, two mandatory discovery walks of 3 s
  each exhaust the parent's 6 s cleanup limit. In
  `test_cleanup_slow_discovery_keeps_the_signal_and_reap_deadlines`, set
  the walk cost to 3 s and adopt just PID 124, with a command and one
  detached worker that both ignore TERM. The first walk ends at 3 s, the
  second starts at 3.03 s, and the worker is not found before the
  deadline. The runner reports unconfirmed cleanup and retains its GPU
  claim. The delay is simulated. No 3 s walk has been measured.
- Since: reproduced on main at `4cad43b53`, where the supervisor also
  walks on every poll and the same simulation fails at 1.5 s per walk.
  The supervisor now tracks children between walks and uses the kernel's
  per-thread list when available. At 1.5 s per walk the two-worker test
  finishes in 5.04 s, including staggered exits. After a command
  finishes on its own the supervisor allows up to 30 s for worker
  exit, while keeping the same signal deadlines. This extra wait ends
  if the parent cancels or exits.
- Why deferred: when one walk costs half the timeout, no polling change
  makes both generations visible in time. A fix needs another way to track
  descendants across forks and session changes, and a longer deadline
  changes the cancellation contract.
- Pinned by: none at 3 s. The 1.5 s case and adoption without a direct
  child exit are covered by the cleanup tests in `test/test_autoreview.py`.

## cute-tcgen05-allocation-after-relinquish

- Area: CuTe plain tcgen05 matmul path (`cute_mma._emit_mma_pipeline`),
  kernels whose CTA allocates TMEM more than once.
- What is wrong: a CTA allocates TMEM once per product loop it runs, as
  with two products in two K loops or one product in a `while` or `range`
  loop.

  ```python
  for tile_m, tile_n in hl.tile([m, n], block_size=[block_m, block_n]):
      acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
      for tile_k in hl.tile(k, block_size=block_k):
          acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
      out[tile_m, tile_n] = acc.to(out.dtype)
      second = hl.zeros([tile_m, tile_n], dtype=torch.float32)
      for tile_k in hl.tile(k, block_size=block_k):
          second = torch.addmm(second, c[tile_m, tile_k], d[tile_k, tile_n])
      other[tile_m, tile_n] = second
  ```

  On the TMA path this renders allocate, relinquish, free, allocate,
  relinquish, free, and the DSL forbids an allocation after the relinquish.
  No failure of it is known. On a GB300, 1,742 sequences of launches of 13
  kernels were right: one to three products in a tile, in loops and
  branches, alone and with other tcgen05 kernels before or behind them.
  Scalar producers give up the permit behind the store.

  A CTA that holds TMEM while it allocates more keeps the permit where the
  CTAs of its kernel could run out of TMEM on an SM
  (`passes.pdl._keep_tmem_permit`). One that holds none does not, as no
  other CTA of its SM could allocate until its last pass: with it,
  `out[m, n] = acc` in a loop of three passes takes 330 us instead of 111
  for 4096 x 1024 x 512 BF16.

  The CTAs of kernels on other streams are not counted, as codegen does not
  know them. Eight CTAs that hold 32 columns each and gave up the permit
  can wait for 32 more while a CTA of another kernel holds the permit and
  256 columns, and waits for 256 more. No launch did: 640 sets of kernels
  on two or three streams were right, among them 396 made for this case.
  With the permit kept in every kernel no CTA could wait for them, but a
  kernel whose CTAs have room takes 812 us then instead of 185.
- Since: on `main` when the entry was added.
- Why deferred: one shared allocation per CTA is a redesign of the TMEM
  lifecycle in code shared by every tcgen05 kernel, so it changes kernels
  that run today. Refusing a second allocation kept needing more analysis
  and changes which programs compile.
- Pinned by: `test_tmem_allocations_after_the_permit_is_given_up` in
  `test/test_cute_role_local_renders.py` (the render order of both
  shapes).

## cute-segmented-matmul-clamps-wide-offsets

- Area: CuTe segmented-matmul normalization
  (`segmented_matmul.normalize_segmented_matmuls`, under
  `cute_segmented_matmul_tiling=True`, off by default), offsets wider than
  row indices.
- What is wrong: the source narrows a start to the row index type, but
  the rewrite clamps start and extent in the offsets' type first.

  ```python
  for group in hl.grid(offsets.size(0) - 1):
      start = offsets[group]
      end = offsets[group + 1]
      count = end - start
      if count != 0:
          for row, column in hl.tile([count, n]):
              acc = hl.zeros([row, column], dtype=torch.float32)
              for reduction in hl.tile(k):
                  x = a[start + row.index, reduction]
                  acc = torch.addmm(acc, x, b[reduction, column])
              out[start + row.index, column] = acc.to(out.dtype)
  ```

  With int64 offsets `[-2**32, -2**32 + 1, -2**32 + 1, -2**32 + 1,
  -2**32 + 1]` the source stores row 0 in reference mode. The rewritten
  function clamps the extent to `max(1 - 2**32, 0)` and stores no row on a
  CPU, and the device worklist's table holds none. The strided persistent
  worklist fails the same way on a B200 under `index_dtype=torch.int16`
  with int32 offsets `[-65536, -65535]` over 64 by 64 operands. It stores
  no row, and the generic lowering stores row 0. Other worklist forms and
  preludes calling `helion.cdiv` are not rewritten for such offsets.
- Since: on `main` when this entry was added.
- Why deferred: the device worklist proves its layout by matching the two
  clamps on the offsets' loads
  (`cute_mma._rank3_rhs_packed_offsets_lhs_info`), so a cast before the
  clamp leaves no grouped plan (tried). A fix reaches that proof and
  changes generated code for every rewritten int64-offset kernel.
- Pinned by: `test_rewrite_clamps_a_wide_start_that_the_source_narrows`
  (the source and the rewritten function in reference mode on a CPU, side
  by side) and
  `test_emitted_device_metadata_preserves_clipped_signed_ranges` (the
  worklist's table for the rewritten clamps), both in
  `test/test_cute_shared_rhs_grouped.py`. The forms that are not rewritten
  for such offsets, beside the strided worklist that is:
  `test_offsets_wider_than_the_row_indices` in
  `test/test_cute_grouped_persistent_admission.py` and
  `test_prelude_cdiv_is_rewritten_where_offsets_are_no_wider_than_rows` in
  `test/test_cute_shared_rhs_grouped.py`.

## index-type-chosen-from-element-count

- Area: kernel index type selection and strided address arithmetic, CuTe
  and Triton, explicit `index_dtype` and automatic indexing.
- What is wrong: under explicit `index_dtype=torch.int32` the product of
  row and stride overflows.

  ```python
  @helion.kernel(index_dtype=torch.int32)
  def add_one(x, out):
      for tile in hl.tile(x.size(0)):
          out[tile] = x[tile] + 1
      return out

  base = torch.zeros(2100 * 2**20, dtype=torch.int8)
  x = base[:: 2**20]  # 2,100 elements; the last at offset 2,200,961,024
  out = torch.zeros(2100, dtype=torch.int8)
  ```

  Measured on a CPU, the CuTe thread simulator addresses an element
  outside the storage, and Triton's interpreter without static shapes
  ends in a segmentation fault. Triton with static shapes refuses with
  `IndexOffsetOutOfRangeForInt32`. Automatic indexing now takes int64 for
  this view but misses a tensor in a closure cell. Binding
  `_row_sum_plus_callable` with dynamic shapes on a (5, 64) tensor and
  `_rows_of(table)` chooses int32 on both backends, though row 4 has
  offset 2**31 (generated source checked on CPU).

  ```python
  table = torch.empty_strided((5,), (2**29,), device="meta")
  ```

  With dynamic shapes it also misses a tensor the kernel allocates. Bound
  on two int8 vectors of 2**16 elements, this kernel takes int32 indices
  for an output of 2**32 elements (read from the bind and code, not run).
  With static shapes CuTe takes int64, except where the bind does not fix
  a size of the tensor (an int argument, a block size, a dynamic dimension)
  or where a stride that it does not fix puts fewer than 2**31 elements
  further apart, and Triton refuses an access that int32 cannot reach.

  ```python
  @helion.kernel(static_shapes=False)
  def outer_add(x, y):
      out = torch.empty([x.size(0), y.size(0)], dtype=x.dtype, device=x.device)
      for tile_i, tile_j in hl.tile(out.size()):
          out[tile_i, tile_j] = x[tile_i][:, None] + y[tile_j][None, :]
      return out
  ```

  Under `index_dtype=torch.uint32`, CuTe PTX for sm_103a extends the
  offset as signed (`mul.lo.s32`, `cvt.s64.s32`, `add.s64`), so an offset
  of 2**31 or more lands before the tensor. This is read from the PTX and
  not observed on a device.
- Since: on `main` when the entry was added.
- Why deferred: explicit int32 may be deliberate, and wide products or
  launch checks need device measurements. Closure cells need a common walk
  that may run caller code. A kernel of dynamic shapes, or with a size or
  stride that is an argument or a block size, serves others than those of
  its trace, so an allocated tensor needs a check in the host function.
  Unsigned extension touches at least eight CuTe emit sites.
- Pinned by: Triton's refusal with explicit int32 under static shapes in
  `test/test_tensor_descriptor_codegen.py::test_descriptor_fallback_widens_before_multiplying_a_large_stride`
  (a meta tensor of 512 elements with a row stride of 2**29), and the index
  types that CuTe takes for an output of 3.3 billion elements in
  `test/test_cute_tcgen05_schedule_facts.py::test_the_indices_reach_an_output_that_the_kernel_creates`
  (int32 where it is explicit or the shapes are dynamic) and
  `::test_a_size_that_is_an_argument_does_not_choose_the_indices`. These read
  the bind and the generated source. No test runs the overflow or holds the
  unsigned offset.

## grouped-worklist-refused-by-its-layout-type

- Area: CuTe grouped tcgen05 worklists over a layout of a type that the
  worklist schedule does not read (`worklist_schedule_reads_layout` in
  `helion/_compiler/cute/cute_mma.py`). Offsets or split sizes: ones of
  either width under unsigned row indices (`index_dtype=torch.uint32` or
  `torch.uint64`), and int32 ones under signed 64-bit row indices, which a
  kernel has by its `index_dtype` or because an input has more than
  2**31 - 1 elements, where one of four conditions fails. The schedule
  reads such a layout where four things hold. One is the kernel's: the
  worklist stores into a tensor that the kernel allocates and that is
  proved apart from the bind's inputs, from the product's two operands
  and from the layout (a kernel that writes the storage of its
  worklist's records is planned no worklist, `_kernel_writes_tensor`,
  and is not in this gap). Three are the config's: it does not name
  `tcgen05_grouped_d_shift`; it does not name full coverage
  (`tcgen05_grouped_full_coverage` of `fixed_tma_dense` or
  `fixed_tma_dense_local`, which a B200 is offered); and what its
  worklist's scheduler counts in int32 stays at or under 2**31 - 1
  (`_worklist_counts_fit_int32`: the rows and the columns that the text
  is compiled for, each rounded up to the config's tile, and the tiles
  of as many such sources as the kernel has groups). A host worklist
  (`worklist[w, 0..3]`): a table of another type than the row indices,
  among them the int64 table that `torch.tensor` makes of Python
  integers, under the default int32 row indices.
- What is wrong: the kernel is planned as a worklist, but the rewrite
  does not take the cast that the lowering writes ahead of the row index
  and row mask. Each affected worklist config raises `BackendUnsupported`
  ("segment scalar scaffold replacement failed"), so the default and all
  seeds fail on the 20 GB300 binds of
  `test/test_cute_grouped_index_width.py`. One-CTA seeds of
  `_offsets_into` are refused first by the packed B TensorMap check.
  `_host_one_mask` is also refused under plain block sizes. Caller-named
  plain configs otherwise render the generic lowering.
- Since: on `main` when the entry was added.
- Why deferred: teaching `_owned_scalar_statement_expr_rewrite_plan` the
  other casts lets kernels reach unlisted defects that must be cured
  first. These are the signed-only prologue assertion, worklists that
  load what they stored, int32 scheduler counts, Int32 metadata
  addresses, and a `0.0` select where PyTorch gives NaN (measured on
  GB300). Declining instead worsens `index-tensor-out-of-bounds` for
  configs that compile today.
- Pinned by: `test/test_cute_grouped_index_width.py`:
  `test_a_device_layout_the_schedule_refuses_is_planned_and_refused` and
  `test_a_host_worklist_the_schedule_refuses_is_planned_and_refused`
  (sixteen binds: the seeds, the default and its refusal, and the refusal
  of a worklist config that a caller names),
  `test_an_int32_layout_under_int64_rows_is_read_under_four_conditions`
  and `test_a_config_that_names_full_coverage_keeps_the_refusal`
  (each of that cast's conditions off, alone, and the refusal that the
  kernel keeps), and
  `test_a_one_mask_host_worklist_is_refused_under_plain_block_sizes_too`.

## cute-segment-worklist-zero-fills-unloaded-rows

- Area: CuTe tcgen05 segment-metadata worklist under
  `tcgen05_grouped_mode="worklist_nm"`, for a store under the load's mask
  and a record that loads fewer rows than its extent. Host-built and
  device-read tables alike.
- What is wrong: the worklist stores 0.0 into the rows between a
  record's rows to load and its extent, which the source does not store.

  ```python
  import torch
  import helion
  import helion.language as hl

  @helion.kernel(
      backend="cute", static_shapes=True, autotune_effort="none"
  )
  def contract(a, weights, records, out):
      rows, columns = a.size(0), weights.size(1)
      bm = hl.register_block_size(256)
      bn = hl.register_block_size(128)
      bk = hl.register_block_size(64)
      for work, tm, tn in hl.tile(
          [records.size(0), rows, columns], block_size=[1, bm, bn]
      ):
          w = work.begin
          group = records[w, 0]
          start = records[w, 1]
          local = tm.index
          row = start + local
          loaded = local < records[w, 2]
          acc = hl.zeros([tm, tn], dtype=torch.float32)
          for tk in hl.tile(a.size(1), block_size=bk):
              x = hl.load(a, [row, tk], extra_mask=loaded[:, None])
              acc = torch.addmm(acc, x, weights[group, tn, tk].T)
          hl.store(
              out, [row, tn], acc.to(out.dtype), extra_mask=loaded[:, None]
          )
      return out

  # One 1 a row of `a`, small integer weights: a product is one weight.
  bf16 = torch.bfloat16
  index = torch.arange(256, device="cuda")
  a = torch.zeros([256, 128], dtype=bf16, device="cuda")
  a[index, (7 * index + 3) % 128] = 1
  g = torch.arange(4, device="cuda")[:, None, None]
  n = torch.arange(256, device="cuda")[None, :, None]
  k = torch.arange(128, device="cuda")[None, None, :]
  weights = (8 * (g + 1) + (n + 3 * k) % 7).to(bf16)
  table = [
      [2, 0, 64, 64], [0, 64, 48, 64], [3, 128, 32, 64], [1, 192, 64, 64]
  ]
  records = torch.tensor(table, dtype=torch.int32, device="cuda")
  out = torch.full([256, 256], -3.0, dtype=bf16, device="cuda")

  source = out.clone()
  for which, first, load, _extent in table:
      kept = slice(first, first + load)
      product = a[kept].float() @ weights[which].float().T
      source[kept] = product.to(bf16)

  differ = contract(a, weights, records, out) != source
  wrong_rows = differ.any(dim=1).nonzero().flatten().tolist()
  print(int(differ.sum()), wrong_rows, out[differ].unique().tolist())
  ```

  On a GB300 the default config and the other compiler seed each
  overwrite 12,288 elements that should stay -3.0, in rows 112 to 127
  and 160 to 191 of all 256 columns, also with int64 records and
  `index_dtype=torch.int64` (4 of 4 runs). `block_sizes=[16, 16, 16]` without
  a worklist is correct (2 of
  2). That is measured where the destination is one map of the whole
  output. For a map per record (96 or 192 columns, caller-named worklist
  config) the same `cute.where` select is read from generated code and
  was not run.
- Since: reproduced on `main` at `a157afaba`, on a GB300.
- Why deferred: the fix changes the store epilogue
  (`_codegen_cute_store_tcgen05_tile`) and the timing of every N,M
  worklist with this mask, which needs device runs to judge. A launch
  refusal or declining the worklist cannot target only the wrong calls
  and stops ones that are right.
- Pinned by: on a CPU, in `test/test_cute_grouped_index_width.py`, over
  the kernel and the table above,
  `test_a_one_mask_host_worklist_stores_zero_beyond_the_loaded_rows` (the
  select of the loaded rows and the one store of the whole tile in the
  code of the bind's default, where the destination is one map of the
  whole output) and
  `test_a_one_mask_host_worklist_stores_zero_through_a_records_own_map`
  (the same over 96 columns under a worklist config that a caller names,
  where each record has its map). No test launches it.

## to-code-specializes-sizes-for-later-configs

- Area: `BoundKernel.to_code` on a binding with symbolic input sizes, on
  backends whose code generation reads `int(size)`. Measured on CuTe for
  B200 and GB300 without static shapes. Not on Metal.
- What is wrong: sizes that one `to_code` call specializes stay in the
  bound kernel's shape environment, so a config's code depends on
  earlier calls. For `grouped_gemm_jagged` with `static_shapes=False`,
  `cute_segmented_matmul_tiling=True`, BF16 `A` [640, 128] `B` [128, 128] and
  offsets `torch.arange(5, dtype=torch.int32) * 160`,
  `to_code(Config(block_sizes=[16, 16, 16]))` first gives
  `tile_offset_2 = cutlass.Int64(pid_2) * _BLOCK_SIZE_2` and afterwards
  `pid_2 * _BLOCK_SIZE_2`. Use `block_sizes=[256, 128, 64]`,
  `pid_type="persistent_interleaved"`, `tcgen05_grouped_mode="worklist_nm"`,
  `tcgen05_cluster_m=2` and `tcgen05_ab_stages=7`. Adding
  `tcgen05_grouped_full_allocation_a=True` causes refusal. After either
  attempt, it has 640 in place of `A_packed_size_0`. The later code is
  right under its guards, but an autotune search can time code that a
  fresh process does not generate for the stored config. A kernel that is
  generated twice (`CuteRegeneration.run`) has the later code at once.
- Since: on `main` when the entry was added.
- Why deferred: undoing a specialization needs a transaction over at
  least fifteen mostly private torch ShapeEnv attributes, its caches and
  a lock, and a mistake drops a needed guard. Render workers keep guards
  the parent lacks, and resetting every render changes generated code on
  every backend.
- Pinned by: none.

## poison-claims-under-configured-allocator

- Area: autotuner accuracy check, `poison_cached_device_memory` in
  `helion/autotuner/accuracy.py`; every backend on a CUDA or ROCm device,
  in a process whose caching allocator is not in its default
  configuration: with an allocator setting of any name
  (`PYTORCH_ALLOC_CONF`, or set while running), with an expandable segment
  on the device, inside `torch.cuda.use_mem_pool`, or with a torch that
  does not report the allocator's settings
  (`torch._C._accelerator_getAllocatorSettings`). An allocator that is not
  torch's caching one (`backend:cudaMallocAsync`,
  `torch.cuda.memory.change_current_allocator`) is not among them: it lists
  no blocks, so the poison is skipped there as a whole and the first search
  of the process says so.
- What is wrong: the poison claims each free block by an allocation of its
  size, which is exact only in the default configuration. Under
  `roundup_power2_divisions`, a `no_split` pool or after disabling expandable
  segments while earlier ones still exist, (1) claims can miss stale blocks
  and (2) calls can reserve
  additional segments. Also (3) the probe's block keeps its last 512 bytes and
  (4) the in-process fallback runs unpoisoned. In a fresh process on GB300
  with torch 2.14.0, free a marked
  2560-byte uint8 tensor beside a 512-byte one, set
  `roundup_power2_divisions:2`, and call the poison three times. Restore the
  previous setting and allocate 2560 bytes. The freed block returned with the
  marker in bytes 2048 to 2559 and every call reserved 2 MiB.
- Since: on `main` when the entry was added (reproduced at `6972d8c3b`).
  In the default configuration, defects 3 and 4 were on `main` as well
  and were fixed with the change that added this entry; defects 1 and 2
  do not arise there.
- Why deferred: exact claims must mirror the allocator's rounding grid,
  split and segment rules, which its settings do not fully report. Writing
  free blocks by address changes the cost of a judged run and needs its
  own measurements.
- Pinned by: `test_poison_claims_by_allocator_configuration` (the claims
  made in each configuration),
  `test_poison_cached_device_memory_under_allocator_rounding` (the
  reproducer) and
  `test_poison_cached_device_memory_beside_an_expandable_segment` in
  `test/test_autotuner_accuracy.py`.

## autotune-copies-split-storages-over-one-allocation

- Area: autotuner argument copies (`_clone_args` in
  `helion/autotuner/kernel_args.py`), every backend.
- What is wrong: aliases are found by storage object, not by the memory
  behind it. With `y = torch.from_dlpack(x)` over a contiguous `x`,
  `_clone_args((x, y), None, idx_to_clone=(0,))` copies `x` alone and
  returns `y` itself. Expected is two results that still alias. Actual is
  that a write to the first does not show in the second, and a write to
  the second reaches the caller's `x`. Selecting both gives two unrelated
  copies. Measured on CPU and on MPS (M4 Pro). CUDA runs the CPU's code
  and was not measured.
- Since: on `main` when the entry was added; reproduced at `8b8c8618a`.
- Why deferred: the copies would have to group arguments by covered byte
  ranges, copy each group once and rebuild every view, since `deepcopy`
  memoizes by storage object. That redesigns argument copying for every
  backend and needs CUDA hardware to judge.
- Pinned by: none.

## cute-raw-unsigned-member-joins-use-the-native-carrier

- Area: CuTe pointer-table member loads with an explicit or implicit
  bounds mask, and raw selections of signed and unsigned carriers.
- What is wrong: CuTe DSL 4.8.1 loads the signed native register through
  an unsigned byte or word pointer. Joining it with the unsigned fill of
  an inactive lane raises `TYPE_UNSTABLE_JOIN`. With
  `bank = hl.stacktensor_like(example, dev_ptrs[0])` in an 8-wide tile,
  both `hl.load(bank, [tile], extra_mask=enabled[0])` and
  `hl.join(bank[tile], example[tile])` fail on GB300 before any output is
  written. A partial final tile or a runtime bound gives the same implicit
  mask. A bound that `cute_proven_bounds` removes keeps the unmasked
  behavior.
- Since: both forms were refused on main e55a682f4 before the program
  wrote its output, as they are on the numerical consumer correction.
- Why deferred: restoring Uint8/Uint32 at the pointer read returned the
  right bytes in a GB300 prototype. It also admits raw joins and selected
  pointer copies, which need proof of member coordinates, destination and
  write ownership.
- Pinned by: the runtime-mask, proven-bound, and raw-member-selection
  tests in `test/test_stack_tensor.py`, including an ordinary `hl.join`
  arm and the unmasked member/quotient arm.

## torch-compile-drops-stack-tensor-stores

- Area: `torch.compile` with an AOT backend (`aot_eager`, `inductor`) over
  a kernel that stores through `hl.stacktensor_like` by subscript, Triton
  and CuTe.
- What is wrong: the capture declares of a kernel the values it returns and
  the params that it records as written in place (`infer_output_spec` in
  `helion/_compiler/_dynamo/variables.py`). A store through a stack tensor
  writes memory behind addresses that the kernel reads on the device, which is
  neither. The captured graph holds the kernel's call, and a backend that runs
  it as it is runs the kernel. An AOT backend makes the graph functional and
  keeps the call for what the capture declares: where the function drops what
  the kernel returns, and where the tensor that it gives for a written param
  is one it made itself and never reads, the call's node is dead, the backend
  removes it, and the compiled function never stores.

  ```python
  import torch
  import helion
  import helion.language as hl

  @helion.kernel
  def publish(ptrs, template, x):
      out = torch.empty_like(template)
      for tile in hl.tile(template.size(0)):
          tensors = hl.stacktensor_like(template, ptrs[:])
          tensors[tile] = x[:, tile]
          out[tile] = template[tile]
      return out

  @torch.compile
  def step(ptrs, template, x):
      publish(ptrs, template, x)
      return x
  ```

  Captured on a CPU under Triton and under CuTe, with a forward compiler
  that prints the graph it is handed and compiles nothing: the graph of
  `step` holds no kernel node. With the returned tensor used the node is in
  the graph. A written param keeps the call no better where the function
  discards it: with `out` a param of `publish`, for which `step` gives
  `torch.empty_like(template)` and which it never reads, the graph holds
  no kernel node either; it holds one where `step` returns that tensor.
  Launched on a GB300 under Triton and under CuTe, three members of eight
  elements, both forms: with `backend="eager"`, which runs the captured
  graph as it is, the 24 elements hold the stored values; with
  `backend="aot_eager"` and with `backend="inductor"` none does.

  The second case is no dropped call: the kernel runs, and its write is
  overwritten. The capture clones the arguments that it records as written in
  place, among them each one that it adds to that record because a returned
  tensor shares its storage (the argument itself, or a view of it). The
  functional call runs the kernel on the clones and copies each clone
  back. A row's address still
  points into the argument itself: the store lands there, and the copy back of
  the clone, which the store never reached, overwrites it. With a table whose
  first row is the address of `out`, a kernel that stores `x` through the rows
  and returns `out`, and a function that returns what the kernel returns:
  launched on a GB300 under Triton and under CuTe with `out` set to a
  sentinel, `backend="eager"` returned the stored values in all eight elements
  of `out`, and `backend="aot_eager"` and `backend="inductor"` returned the
  sentinel in all eight, while the two members behind the other rows held
  their stored values.

  A row can also name a graph input `r` absent from the kernel arguments.
  With `_store_and_return` from `test/test_stack_tensor_store_call.py`
  and its return kept, the Inductor scheduler on CPU fused two reads
  of `r + 1` on opposite sides of the call into one node before it.
  With `r.zero_()` before the call instead, Triton's CPU interpreter
  under `aot_eager` stored [2, ..., 9] in another row but copied eight
  zeros back over `r`. The eager graph backend stored [2, ..., 9] in
  both rows.

  A store through a stack tensor also prevents the capture from using
  the effect token for writes to ordinary tensors. For example, add a
  `dst` parameter to `_store_and_return` and call the module helper
  `_put_by_keyword(dst, tile, x[tile])` inside the loop. The capture
  still reports no written inputs. An unrecorded host branch selecting
  the destination can also hide the write. Discarding the result can
  drop both stores. Computed views retain their ordinary input owners.

  A kernel that returns no tensor (nothing, or numbers alone, which are
  constants of the capture) and of which the capture records no param as
  written is not in this gap: nothing could keep its call, and the step
  that makes the graph functional refuses it by name.
- Since: on `main` at `6972d8c3b` when this entry was added.
- Why deferred: keeping the store needs a third kind of captured effect, a
  write to memory the graph does not hold, carried through
  functionalization and dead code elimination. A refusal cannot be local,
  since the capture knows neither how the caller uses the result nor where
  a row points.
- Pinned by: `test_a_functional_graph_drops_a_store_beside_an_unused_effect`
  in `test/test_stack_tensor_store_call.py` holds, under Triton and CuTe,
  the graph that an AOT backend's forward compiler is handed in both forms,
  without the kernel's call, and with it where the function returns the
  written tensor;
  `test_a_capture_keeps_a_subscript_store_beside_another_effect` holds what
  the capture declares of the two kernels: the returned value or the
  written param, and nothing of the store. None holds the store through a
  row at a cloned argument, which shows in a launch alone.

## torch-compile-positional-clone-can-escape-through-a-view

- Area: positional or subscript write captured by the ordinary Helion HOP
  on Triton or CuTe, reproduced with `aot_eager`.
- What is wrong: a kernel writes ones into `x` and returns
  `(x.view(-1),)`. The caller fills that returned view with sevens and
  then reads `x`. Eager returns four sevens. `aot_eager` can return four
  ones, because the caller changed a view of the private clone and not of
  its own tensor.
- Since: the live returned-view witness reproduces on main `71bc64699`
  and `29e7a08e8`, as well as the submitted parent `f9d807e8a`.
- Why deferred: rebuilding the returned view on the caller's tensor needs
  its base, offset, sizes and strides to survive the AOT fake,
  functionalization and native lowering. Changing the ordinary positional
  clone path would alter existing output aliasing and fusion.
- Pinned by: `test_positional_returned_view_publishes_a_later_write` in
  `test/test_stack_tensor_store_call.py`.

## cute-store-exchange-takes-unequal-extents

- Area: CuTe store exchanges whose full-slice sizes depend on runtime
  inputs or whose render omits dispatch guards.
- What is wrong: a three-row source and a four-row destination can both
  launch four lanes, and unguarded code exchanges values at that padded
  width, although PyTorch refuses the assignment.

  ```python
  @helion.kernel(backend="cute", static_shapes=False, autotune_effort="none")
  def rows(x, out):
      for col in hl.tile(x.size(1), block_size=4):
          out[:, col] = x[:, col]
      return out
  ```

  On GB300 the static version of this kernel, with a three-row `x` and a
  four-row `out`, produced three data rows and a fourth row of zeros.
  Guarded static stores now compare the logical sizes and raise
  `ShapeMismatch`. Rendering a 1×3 pointer table into four rows without
  dispatch guards still emits the exchange.
- Since: reproduced on `6972d8c3b`, before the pointer-table changes.
- Why deferred: independently supplied symbolic sizes must be compared in
  the launch path or bound by a guard. Equal sizes at one trace do not
  cover every call to a dynamic kernel.
- Pinned by: `test_static_logical_extents_must_match_before_a_store_exchange`
  in `test/test_cute_second_reads.py` covers the guarded refusal and the
  remaining unguarded code.

## cute-pointer-table-load-read-at-its-store

- Area: CuTe pointer tables (`hl.stacktensor_like`), covering a load stored
  as loaded, a store through a table, and device-bounded slice stores.
- What is wrong: The copy `out[:, :, tile] = tensors[tile]` becomes a loop
  over the table's second dim that loads members where it stores them. In
  the first repro the table entries are the destination's rows reversed.
  PyTorch leaves rows of 22 then 11. On a GB300 the kernel returned 22 in
  all eight elements.

  ```python
  import torch
  import helion
  import helion.language as hl

  @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
  def copy_rows(dev_ptrs, example, out):
      for tile in hl.tile(example.size(0), block_size=4):
          tensors = hl.stacktensor_like(example, dev_ptrs[:, :])
          value = tensors[tile]
          out[:, :, tile] = value
      return out

  out = torch.empty(1, 2, 4, device="cuda", dtype=torch.int32)
  out[0, 0] = 11
  out[0, 1] = 22
  table = torch.as_tensor(
      [[out[0, 1].data_ptr(), out[0, 0].data_ptr()]],
      device="cuda",
      dtype=torch.uint64,
  )
  example = torch.zeros(4, device="cuda", dtype=torch.int32)
  print(copy_rows(table, example, out))
  ```

  The ordinary reread under only the store mask dropped the load's
  `extra_mask` (30 of 60 wrong through a 3 x 5 table) and its bound. Layouts
  that capture member bounds or column masks can preserve those guards. It
  compares almost no
  table extent with the destination. Under dynamic shapes a 1 x 2 table
  into `[1, 1, 4]` wrote four elements outside it. Dims find launch axes by
  length, so `tensors[tile] = src[:, :, tile]` wrote only 4 of the 16
  buffers of a 4 x 4 table.

  Other failures of the copy loop include a store mask taken once
  per thread (48 of 60 wrong when only the first column is enabled)
  and an intervening write to the first member read back at the copy
  (4 of 60 wrong, also with `hl.atomic_add`). Storing a 1 x 2 table
  into `[3, 1, 2, 4]` caused an illegal memory access. With Inductor
  under `torch.compile`, a 1 x M table of `[K, 8]` members rendered
  with M bounding the first member axis and no parameter for K.

  The **earlier positional walk** over other selections produced
  these counts on device. A three-address `dev_ptrs[:]` copied into one
  eight-element row wrote 24 elements outside it, also under dynamic
  shapes. A two-entry tile over three addresses wrote three elements
  past the row. A registered block over two addresses wrote one past it.
  With `hl.tile(ends[i])`, end 2 and 32 threads, the rendered store
  addressed 31 elements outside the row. The launch counted the three
  inside the backing allocation. The positional walk also wrote 16
  elements outside `[1, 3, 8]` for `dev_ptrs[None, :]` and eight outside
  `[2, 3, 8]` for a value one dimension short of the selection.

  By code inspection, the current walk (`value_dim_positions`) still
  uses the table coordinate for a full destination dimension paired
  with `dev_ptrs[:]`, a tile of the table or a unit-stride range from
  zero. Those accesses can overrun a shorter destination. The
  `hl.tile(ends[i])` loop still launches the full block and stores
  without masking the excess threads. The walk now places the
  `dev_ptrs[None, :]` and one-dimension-short forms correctly.

  A device-bounded slice constructed by calling `slice`, such as
  `rows[slice(4 * i, 4 * i + 8)] = 7`, lacks an end check even at
  unit stride. The second repro uses a step of two. **Launch it only
  with the member inside a larger allocation covering elements 16 and
  18 as well.**

  ```python
  @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
  def every_second(ptrs, template):
      for i in hl.grid(4):
          rows = hl.stacktensor_like(template, ptrs[0])
          rows[4 * i : 4 * i + 8 : 2] = 7
  ```

  With a 16-element member, PyTorch's last slice is elements 12 and 14. The
  rendered kernel stores at 12, 14, 16 and 18 with no condition, two of
  them behind the member. This result is rendered, not launched.
- Since: On `main` at `6972d8c3b` when this entry was added.
- Why deferred: `_codegen_cute_store_stack_load` needs launch axes owned by
  a dim, not found by length, which is a redesign. Storing the value where
  its load stands changes generated code of copies that are right today,
  and a slice bound changes the mask of every bounded subscript.
- Pinned by: in `test/test_cute_second_reads.py`,
  `test_the_copy_of_a_whole_table_loops_to_the_tables_second_extent` holds the
  loop as it renders, by the extent it runs to and the index that its step
  gives the destination (a 1 x 2 table into `[1, 1, 4]` under the sizes of a
  call, a 2 x 1 table into `[2, 2, 4]`, a 1 x 2 table into `[1, 2, 4]` and a 1
  x 1 table into `[1, 0, 4]`), and
  `test_copy_of_one_table_entry_preserves_the_destination_row` checks rows
  under static and dynamic shapes. The incompatible one-row destination and
  the empty mask remain covered by
  `test_incompatible_single_member_copy_keeps_its_coordinate_or_empty_mask`.
  `test_a_table_longer_than_the_destinations_second_dim_is_refused` and
  `test_incompatible_member_copy_past_the_destination_is_refused` cover
  the checked and unguarded renders of incompatible extents. The
  cells "a table's rows as they are loaded, by the subscript", "a table's rows
  as they are loaded, under a mask" and "the store of a load through a stack
  tensor of a loaded address, as it is loaded" of
  `test_the_forms_and_what_decides_them` hold the three refusals that keep a
  kernel of a masked store from the copy. None holds the read at the store,
  the masks and the bound that the loop drops, the entries and the elements a
  shared axis leaves out, the other selections that the walk pairs, or the
  slice at a value of the device.
  `test_stack_load_2d_dev_ptrs` in `test/test_stack_tensor.py` runs the loop
  through a 4 x 4 table over 4 elements, a table of the destination's first
  two lengths, with no store in between and no mask, and compares the result
  with PyTorch's.

## host-fake-tensors-lose-pinned-cpu-allocation-state

- Area: host type propagation for pinned CPU allocations, their views and
  host control-flow joins, including a CPU factory before a CUDA kernel.
- What is wrong: For `torch.empty(2, pin_memory=True)`, native `is_pinned()`
  and `is_pinned(device="cuda")` return true and the installed FakeTensor
  returns false. A CUDA writer that selects two 128-word rows for a pin and
  one otherwise writes one row on PyTorch 2.13 and 2.17. On 2.17,
  `torch.arange(2**53, 2**53 + 3, dtype=torch.float32, pin_memory=True)`
  has four native elements and three under FakeTensor. The 2.13/2.14 fake
  rejects that factory.
- Since: reproduced on main at `38ba5406a` and `a283b7ae2`.
- Why deferred: Pinning is an allocator property shared by aliases, so a
  repair needs a storage-level contract for joins, views, sparse layouts
  and the queried accelerator. A GB300 trial that rebuilt a four-element
  pinned fake turned a correct two-row program into one row, losing 128
  written words.
- Pinned by: `test/test_fake_tensor.py::test_host_arange_preserves_installed_pinned_factory_behavior`.

## host-factory-default-device-can-differ-from-the-binding-device

- Area: device selection for a host-side PyTorch factory in a kernel whose
  first device-bearing argument is nested.
- What is wrong: Call a kernel with `((cuda_backing,), carrier)` and run
  `p = torch.empty(4)` in host code. Write two rows to the CUDA backing when
  `p.device.type == "meta"` and one otherwise. The compiler types `p` on
  CUDA, but the emitted factory uses `carrier.device`. A Meta carrier
  returns a Meta tensor and the kernel writes one row where two are
  expected. CPU and CUDA carriers give correct one-row results.
- Since: reproduced on main at `a283b7ae2` on a GB300. With 128
  columns, the Meta run leaves exactly 128 expected words untouched.
- Why deferred: Moving the default to the nested launch input changes the
  observable device of working CPU and Meta allocations. Typing factories on
  the secondary tensor needs that device in cached host decisions, because
  one binding accepts equal-shape CPU and Meta carriers. The choice also
  feeds output allocation and Inductor's host-device read tracking.
- Pinned by: manually run the two-row `torch.empty` case above with
  an eight-row backed CUDA buffer. The adjacent range case is
  `test/test_grid.py::TestGrid::test_host_arange_uses_the_extent_of_the_emitted_factory`.

## host-range-rank-changes-can-leave-device-indexing-specialized

- Area: device indices of a host tensor allocated from a range's whole
  shape when a caller's TorchFunctionMode changes the range's rank.
- What is wrong: Let `p = torch.arange(2**53, 2**53 + 3,
  dtype=torch.float32, device=x.device)` and
  `y = torch.full(p.shape, -73, dtype=x.dtype, device=x.device)`, then write
  `y[..., c] = 17` in `hl.tile(y.size(-1), block_size=1)`. The first call
  binds a one-dimensional device index. A later call on that binding under
  a mode returning a 2×3 range writes only the first row, and three of six
  live GB300 words kept the sentinel. The normal first call on main left
  one of four live words unchanged.
- Since: reproduced on main at `7cb34b62a`.
- Why deferred: Device rank fixes the axes in generated addressing and
  ellipsis expansion. A changing rank needs a distinct device
  specialization or rank-polymorphic address lowering. A trial that tracked
  the host count but dropped the index rank turned eight correct zeros into
  eight threes.
- Pinned by: none for index rank. The maintained host-range caller-mode
  test checks the scalar metadata case and its untouched guard words.

## host-range-with-variable-placement-can-set-a-static-device-allocation-width

- Area: register-local tensors from `hl.full` or `hl.zeros` in a device
  loop whose static dimension comes from an emitted host range.
- What is wrong: Pass a CUDA output as `(out,)` and a separate CPU or Meta
  `carrier`. Set `p = torch.arange(2**53, 2**53 + 3, dtype=torch.float32,
  device=carrier.device)` and `n = p.numel()`. In
  `for t in hl.tile(8, block_size=8)`, store
  `torch.sum(hl.full([t, n], 1, dtype=out.dtype), 1)` into `out[t]`. The CPU
  range has four elements but the static device tile can have three
  columns, and all eight live sums are three. The Meta range has three
  elements and its eight sums are correct.
- Since: reproduced on main at `2ef1ac46b` on GB300. Both placement
  controls retained their complete programs and all backing guards
  after the host-range correction.
- Why deferred: A device-local allocation needs a fixed register layout at
  compile time, while the emitted range can select either width later. An
  unconditional four-column tile breaks the working Meta program. A fix
  needs a launch-time variant or a layout that masks unused capacity in
  every consumer.
- Pinned by: manually run the eight-sum fixture above with a
  16-element output initialized to -73 and inspect its untouched suffix.

## host-arange-out-can-misrepresent-caller-storage

- Area: host `torch.arange(..., out=destination)` with mutable CPU or CUDA
  storage, notably overlapping views and dynamic shapes.
- What is wrong: on PyTorch 2.14, a range from `2**53` to `2**53 + 3`
  with a float step of one expands an empty int64 `out` to four elements
  on CPU and CUDA. The installed fake expands it to three. Even
  `torch.arange(4, out=p)` on a contiguous `(2, 2)` tensor preserves
  the native shape but can flatten the fake to `(4,)`. With dynamic
  `(2, 2)` and `(3, 2)` calls the same code can require either rank.
  At runtime the same-size strided out keeps its strides and storage
  offset; a size mismatch resizes the original object. A GB300 kernel
  selecting its row count by the returned panel rank left 128 of its
  expected words untouched on main. A CUDA-first host wrapper may also
  inject its CUDA device into a CPU output unless the call specifies
  its device explicitly.
- Since: reproduced on main at `38ba5406a` and `a283b7ae2`.
- Why deferred: The mutable operation must preserve the caller's object,
  storage, layout and warnings on accepted and rejected calls. Trial
  corrections made results depend on which destination device was bound
  first, and an allocator-mode guard made a warmed CUDA binding miss the
  cache under `torch.compile(fullgraph=True)`. A repair needs
  destination-aware cache and capture behavior.
- Pinned by: `test/test_fake_tensor.py::test_mutable_arange_keeps_the_installed_value_and_layout`.

## host-range-metadata-in-general-python-can-retain-the-fake-count

- Area: range-dependent host control, opaque collection results and tensor
  metadata feeding a CUDA program.
- What is wrong: With `p = torch.arange(2**53, 2**53 + 3,
  dtype=torch.float32, device=x.device)` the fake tensor has three entries
  and the real one four. A helper returning `tuple(range(p.numel()))`
  exposes the fake count, so reading the final member in a fixed
  eight-word writer returns two instead of three. Selecting
  `x if p.numel() == 3 else x[::2]` can bake in the first stride. A
  four-lane sum of the selected view and the original input had three
  wrong values.
- Since: reproduced on main `03d1bdecc` on GB300.
- Why deferred: A general fix must preserve the executed choices of Python
  helpers, aliased storage, rank-changing views and caller modes across
  binding reuse. Trials that specialized the count on CUDA or made all
  layouts runtime values each broke other cases, including a previously
  valid rank-changing conditional.
- Pinned by: `test/test_grid.py::TestGrid::test_a_range_dependent_host_assignment_keeps_its_executed_length`
  covers the working conditional reassignment. The two incorrect
  numerical examples above were run separately.

## device-selected-host-tensor-metadata

- Area: Triton and CuTe device control flow that selects a host tensor
  reference, followed by a metadata query on it.
- What is wrong: In a static-shape kernel, `x` and `y` are views of shape
  `[16, 4]` with column strides 2 and 4. A loop over
  `hl.tile(x.size(0), block_size=8)` sets `src = x`, rebinds `src = y`
  when `rows.begin > 0`, and stores
  `out[rows] = x[rows, 0] + src.stride(1)`. The expected stride is 2 for
  the first tile and 4 for the second. The branch yields an SSA tensor
  with no unique host origin, so the query sees that temporary's layout.
  On the CPU Triton interpreter the emitted branch referenced an undefined
  `_host_tensor` and the launch failed. Using the selected tensor as a
  memory operand is refused with `TypeInferenceError`.
- Since: reproduced on main at `765934824`. A single dominating binding used for storage and metadata now keeps
  the layout of its source.
- Why deferred: The selected pointer and its layout must flow through
  device branches and loop state, with every load, store and metadata
  query agreeing, also under dynamic shapes. Device tensor arguments each
  name one host expression, so a local alias rewrite cannot do this.
- Pinned by: `test/test_device_host_tensor_alias.py::test_an_unproven_branch_does_not_acquire_a_storage_reference`
  checks the explicit refusal of a dynamic memory operand. The metadata query above was run separately.

## render-history-changes-source

- Area: code generation for `static_shapes=False` kernels
  (`CompileEnvironment.resolve_broadcast_dim`,
  `DeviceFunction.tensor_size`), every backend but Metal, as read by the
  autotuner.
- What is wrong: A config's source depends on earlier renders of the bound
  kernel, because comparing a size with 1 records the answer in the shape
  environment. With `x` of 256 elements and `bias` of one, a tile loop
  storing `out[tile] = x[tile] * scale + bias[tile]` with
  `scale = bias.size(0)` first passes `bias_size_0` as an argument. After
  any other render the same config emits `symnode_0 = 1` and no such
  argument (Triton, H200). Both are right for the bound arguments, but the
  timed source need not be the one that runs. One case is Triton's
  `finalize_ephemeral_cache` dropping the winner. Another is a CuTe source
  that came from a render worker.
- Since: on `main` when the entry was added.
- Why deferred: Resolving size-1 comparisons the same way on every render
  changes generated code for every such kernel on every backend but Metal,
  which needs measurements of its own. Backends with render workers also
  need what to-code-specializes-sizes-for-later-configs describes.
- Pinned by: none. The check that
  keeps the render pool from handing over such a source is pinned by
  `test/test_render_worker_sources.py::TestRenderWorkerSources::test_workers_give_the_sources_of_a_batch_rendered_in_turn`
  (the three workers forked before the first render resolved the size are
  stale): it pins the change of the shape state, not that of the source.

## filter-edits-a-shared-opaque-tunable-in-place

- Area: `autotune_config_filter` with opaque config values that
  `_copy_config_structure` keeps as they are, every backend.
- What is wrong: Configs share opaque values by identity, so a filter that
  edits one in place edits every holder. With
  `user_defined_tunables={"selected": EnumFragment((L([1]), L([2])))}`,
  `L` a list subclass, a filter appending 2 to `config["selected"]` of one
  config leaves a second config holding `[1, 2]`. After a search, for
  `Config(load_eviction_policies=["last"], tag=L([1]))` and a filter
  appending 2 to `tag`, the proposal is rejected but the returned
  selection, measured with `tag == [1]`, holds `[1, 2]`. Both were
  reproduced on CPU.
- Since: on `main` when the entry was added.
- Why deferred: Sharing is deliberate, since `_config_value_key` keys
  opaque values by identity and contents and no user copy hook runs.
  Copying them for filters or refusing edits changes the config-identity
  contract that every search and the handoff read.
- Pinned by: none.

## cute-launch-takes-another-element-type

- Area: the CuTe launcher, for a launch through a bind's host function
  (from `BoundKernel.compile_config`) on a tensor of another element type.
- What is wrong: `launcher._validate_compiled_dtypes` compares only
  tensors whose type a plan or module statement names, so others launch
  unchecked. Measured on a CPU, where launches were marshalled and
  wrappers compiled but nothing was launched, `plain_mm_into` was bound on
  BF16 with `a` of [4096, 1024], `b` of four columns and `out` of
  [4096, 4] under the modelled GB300. An FP16 `out` compiles to the same
  PTX as the bind's launch (822 lines) and nothing is raised. An FP32
  `out` stops the wrapper's compile. A scalar-producer GEMM under the
  modelled B200 gives the same PTX for an FP16 `out` (553 lines), while an
  FP16 `a` or `b` fails with a CuTe DSL type error. Paged attention with
  every BF16 tensor replaced by FP16 also marshals and compiles. Device
  results were not measured.
- Since: on `main` when the entry was added.
- Why deferred: The repair states each floating-point tensor's type in
  `_helion_cute_compiled_dtypes` after every generated kernel, changing
  every such module's text. Three passes that find statements by
  `_helion_cute_wrapper_plans` need review, and each family's device lane
  must show no refused launch. Integer tensors accepted as int32 or int64
  need a per-plan decision.
- Pinned by: `test_an_fp16_output_that_no_plan_names_is_marshalled` and
  `test_an_fp16_query_on_a_bf16_paged_attention_bind_is_marshalled` in
  `test/test_cute_launch_dtypes.py`: the marshalling of a paged
  attention kernel's launch, and of the launch of the first GEMM's
  kernel and tensors, which the test binds under the modelled B200
  (`tcgen05_target`) and holds to one operand plan and no output
  descriptor there as well.

## host-call-trusts-a-fake-mode-with-state-of-the-callers

- Area: trust of torch modes around a host `torch.ops` call
  (`host_modes_trusted`, used by `_is_known_host_call` and the binding
  key), every backend.
- What is wrong: a bind under a caller's `FakeTensorMode` takes a host
  `torch.ops` call as known, though caller code can run inside that call
  at launch. The trace runs under Helion's own fake mode, which takes
  the caller's off the dispatch stack, so `_is_known_host_call` never
  sees it. The key's answer is True for a stock `FakeTensorMode` even
  with a replaced `mode.dispatch` or converter. Untrusted fake modes
  share one cache entry with modes the trace sees, so whichever bind
  comes first serves both. Measured with PyTorch 2.13 are the
  predicate's answers and a Triton CPU bind under a forwarding
  `dispatch` classified as known. No kernel was compiled to a wrong
  result.
- Since: on `main` when the entry was added.
- Why deferred: the fix reads the caller's modes before the trace and
  trusts only Helion's fake mode. That changes host-call classification,
  bindings and cache keys for every bind with a host `torch.ops` call
  under a stock fake mode, on every backend.
- Pinned by: `test/test_specialize_runtime_metadata.py`,
  `test_a_fake_mode_of_the_callers_is_trusted_for_host_calls` and
  `test_a_host_call_is_known_under_a_fake_mode_of_the_callers`.

## capture-trusts-a-dispatch-mode-that-stays-on

- Area: the mode answer in a binding key under Dynamo capture
  (`_HostModesTrustedExtractor`), a kernel called under `torch.compile`.
- What is wrong: the captured answer reads function modes alone,
  assuming Dynamo runs a frame under a dispatch mode eagerly. Dynamo
  does trace a frame under a dispatch mode whose
  `ignore_compile_internals()` is True. With
  `pick = lambda x: x + 1 if extractor(()) else x - 1` on a zero under
  such a passthrough mode, eager gives -1 and
  `torch.compile(pick, fullgraph=True, backend="eager")` gives 1, on
  PyTorch 2.13 and the 2026-12-04 nightly. A captured call is then keyed
  as trusted while the mode's Python runs inside host calls. Only the
  answer was measured. No kernel was compiled to a wrong result.
- Since: on `main` when the entry was added.
- Why deferred: Dynamo 2.13 cannot trace `_len_torch_dispatch_stack`
  under `fullgraph`. Running the extractor outside the frame changes
  every backend's captured launch, and refusing trust under capture
  makes every such host call opaque.
- Pinned by: `test/test_specialize_runtime_metadata.py`,
  `test_the_modes_key_under_capture_misses_a_compile_ignored_mode`.

## untrusted-torch-modes-share-one-binding

- Area: the key of a bind with a host `torch.ops` call
  (`host_modes_trusted`, read by `_HostModesTrustedExtractor`), every
  backend.
- What is wrong: the key holds one trusted-or-not answer, so all calls
  under untrusted modes share one binding. A trace under a function mode
  that answers `torch.ops.aten.clone(x)` in another dtype folds a branch
  on that dtype into the code, and a later call under a different
  untrusted mode gets that code. The predicate also trusts what a mode's
  class and `__dict__` say about themselves. A `torch.device` context
  with a `dict` subclass `__dict__` that hides its hook, a hook under a
  `str` subclass key, and a dispatch mode whose metaclass equals a
  registered class are all trusted. Measured with PyTorch 2.13 are the
  predicate's answers. No kernel was compiled to a wrong result.
- Since: on `main` when the entry was added.
- Why deferred: the fix stops sharing bindings between untrusted modes
  and makes the predicate ask builtin objects alone. Both change
  bindings and cache keys of working programs with a host `torch.ops`
  call on every backend.
- Pinned by: `test/test_specialize_runtime_metadata.py`,
  `test_the_proofs_mode_question_asks_builtin_objects_alone` (the
  predicate's answers; it binds no kernel).

## exact-metadata-does-not-ask-a-captured-tensor-through-caller-code

- Area: the key of a bind that registers the `input_tensor_metadata`
  fact (`_input_tensor_metadata`, `_captured_tensor_metadata`), with
  `static_shapes=False`, every backend.
- What is wrong: the trace takes a captured tensor's sizes and strides
  through Python (`t.stride()`), which caller code can answer, and the
  key does not ask that code. A captured non-plain tensor is keyed
  without exact sizes and strides. With float32 tables
  `torch.empty(n).as_subclass(Derived)` of 512 and 384 elements, the 512
  bind serves 384, and under CuTe it answers that exact metadata holds.
  Under a function mode, or a `stride` assigned to `torch.Tensor`,
  answering `(2,)` and `(3,)` for two stride-1 tables, both get one bind
  traced with stride 2. A dispatch mode answering `aten.as_strided` does
  the same for views `torch.empty(1152)[:384]`, captured or passed.
  Measured on CPU under Triton and CuTe are the bind chosen and the
  trace's stride. No kernel was run to a wrong result.
- Since: on `main` when the entry was added.
- Why deferred: reading captured strides through Python can mutate an
  argument whose metadata the key already holds, even on calls that
  pass every argument. Refusing the fact for such binds changes code
  and seeds of working CuTe kernels and needs that backend's lanes and
  timings.
- Pinned by: `test/test_binding_guard_schema.py`,
  `test_exact_input_metadata_leaves_out_a_captured_tensor_of_a_subclass`
  (the subclass) and
  `test_exact_input_metadata_does_not_ask_a_torch_mode_for_a_captured_tensor`
  (the torch function mode; the attribute assigned to the class and the
  dispatch mode have no test).

## cute-held-bind-launches-a-tensor-with-a-method-of-its-own

- Area: launch check of a CuTe bind held by the index reach proof
  (`host_values.refuse_unheld_launches`), grouped layout with static
  shapes and 32-bit row indices.
- What is wrong: a held bind checks each call's torch modes and each
  tensor's class, dtype, sizes and strides, but not instance attributes.
  A method assigned to a plain tensor after the bind was made is not
  seen.

  ```python
  out = kernel(a, weights, ends)          # makes the held bind
  later = a.clone()
  later.size = lambda *args: other_sizes
  kernel(later, weights, ends)            # reaches the held bind
  ```

  The second call reaches the held bind and is launched, measured on CPU
  with a stand-in for the compiled callable. Host code calling that
  method would run the caller's function. No kernel was run to a wrong
  result, since held-bind host code calls no tensor method but `size`.
  Checked static AOT worklists do reject shadowing instance attributes.
- Since: the commit that added the launch check. The check asked for an
  empty `__dict__` at first, which refused calls that ran before it: an
  `nn.Buffer` is a plain tensor that holds `persistent` and `_is_buffer`,
  and `torch._dynamo.mark_dynamic` leaves its marks on a plain tensor.
- Why deferred: by the user's decision in the last review round.
  Requiring an empty `__dict__` refused valid calls (`nn.Buffer`,
  `mark_dynamic` marks), and a narrower callable-attribute check was not
  reviewed.
- Pinned by: `test/test_cute_grouped_index_width.py`,
  `test_a_later_call_with_a_method_assigned_to_a_tensor_is_not_modelled`.

## cute-held-bind-unchecked-under-a-custom-benchmark-fn

- Area: ordinary CuTe autotune search of a held grouped bind with a
  caller-provided `autotune_benchmark_fn`.
- What is wrong: the search checks its caller once, at its start
  (`host_values.refuse_an_unheld_search`). A benchmark function can then
  enter a Python-running torch mode around a direct `compile_config`
  candidate, so host operations execute under a mode the bind did not
  trace. This was found by code inspection, not measured. The AOT
  `measure_fn` workflow is not affected. It produces candidates without
  unverified call facts, and checked single-device static worklists
  enforce caller and tensor guards in measured and exported code.
- Since: the commit that added the held-bind launch check.
- Why deferred: by the user's decision in the original review's last
  round. Wrapping benchmark callbacks in the bound launch check, or
  rendering candidates without per-call facts, affects ordinary
  autotuning.
- Pinned by: none for a custom benchmark outside AOT. The checked AOT
  cases are in `test_cute_grouped_large_device_seeds.py` and
  `test_cute_grouped_admissions.py`.

## cute-persistent-lane-sums-chain

- Area: CuTe persistent reductions (`lane_loops/split.py` accumulate
  pass), float32 sums, configs with many lanes per thread. At the
  default config an rdim of 8192 gives each thread 256 lanes. Rows under
  `cute_reduction_schedule` "resident" and "pipelined"
  (`resident_reductions.py`) add up the same way without
  `cute_reduction_local_tree`.
- What is wrong: a thread sums its lanes as a chain, `acc = acc + v`,
  where stock Inductor's Triton kernel folds in a tree. A chain of equal
  values can round from the third add, so a constant rdim's sum is inexact
  where stock's is exact. Measured with welford_vs_stock on GB300
  (default config, float32, 10 seeds), a LayerNorm over [64, 8192] with
  constant rdims gives y 255 float32 spacings off the bias and a nonzero
  variance, while stock and eager are exact. A BatchNorm over
  [32, 512, 7, 7] of 1000 + 0.01x gives 22829 spacings against stock's
  21243. Within one binade, up to 8192 fp16 or 65536 bf16 values sum exactly
  in fp32. This hides the constant reduction dimension in the bf16 sweep.
- Since: on `main` (a5e5b3a09) when this entry was added. helion.inductor's
  rules that make power-of-two and BatchNorm-over-a-cat rdims one block
  (`HelionScheduling.rolls_factory_rdim()`,
  `HelionChoices.parts_stay_persistent()`) take only sums of 16-bit values
  (`HelionKernel.rdim_reads_sum_exactly()`: the loads' dtypes and the
  values its sums and Welford means add; a cat of 16-bit channels), so the
  constant rdims above do not reach it through those rules.
- Why deferred: a tree fold changes code and timing of every persistent
  reduction. The bbhc-g05-tf prototype measured +1.1% median at 8 lanes
  and +0.5% to +4.1% at 16 to 32 lanes, so it needs measurement over
  every persistent kernel.
- Pinned by: none.

## cute-looped-sums-chain

- Area: the CuTe backend's reductions in a loop over `tile_r`, float32 sums, at
  configs whose loop takes many trips: at the default block of 32 elements, 256
  trips for a rdim of 8192.
- What is wrong: each trip adds the sum of its block to one accumulator,

      for tile_offset_1 in range(cutlass.Int32(0), cutlass.Int32(8192), ...):
          sum_1 = cutlass.Float32(_cute_grouped_reduce_warp(tmp0, 'sum', ...))
          acc = acc_copy_0 + sum_1

  a chain of 256 adds, as cute-persistent-lane-sums-chain has over a thread's
  lanes. `x.flip(-1).sum(-1)` of 512 float32 rows on a GB200, default config,
  error against float64 in float32 spacings, mean / worst:

  | Rows | CuTe | Triton | Stock Inductor |
  | --- | ---: | ---: | ---: |
  | 2048, each constant | 4.5 / 14 | 0 / 0 | 0 / 0 |
  | 8192, each constant | 20 / 54 | 0 / 0 | 0.5 / 2 |
  | 32768, each constant | 79 / 239 | 0 / 0 | 2.4 / 8 |
  | 8192, uniform random | 2.1 / 12 | 0.4 / 1.5 | 0.4 / 1.5 |

  Without the flip the kernel reads each row as one block, and CuTe is as close as
  stock.
- Since: on `main` (4a18d02be) when this entry was added. helion.inductor loops over
  a rdim past 1024 that no input names, as here the flipped one.
- Why deferred: the fix keeps several partial sums across trips, or gives the default
  config larger blocks for a long rdim. Either changes the generated code and the
  timing of every looped reduction, and needs its own measurement over them.
- Pinned by: none.

## cute-ptxas-lost-spill

- Area: the CuTe backend with ptxas 13.4.59, which nvidia-cutlass-dsl 4.8.1 and
  4.9.0 embed, at -O2 and -O3 (its default), for a kernel whose values do not
  fit in its registers. ptxas then saves registers to the stack: `nvdisasm -c`
  marks the instructions `(*"SpillRefill"*)`. Configs come there by many
  threads a CTA, wide vector lanes, `cute_reduction_reloads="register"`, a long
  row on few threads under `cute_reduction_schedule`, and what lowers the
  register limit (`cute_min_blocks_per_mp`, `cute_pipeline_row_packets`). Many
  kernels that spill are right.
- What is wrong: ptxas can overwrite a value that such a kernel still needs.
  The values are then wrong in the same elements in every launch. The PTX is
  right. On a B200 this kernel, on float16 `torch.randn` inputs x [32, 64,
  256], pos [64, 256], weight [256] and bias [256] and a float16 out [32, 64,
  256],

  ```python
  @helion.kernel(
      backend="cute",
      static_shapes=True,
      config=helion.Config(
          block_sizes=[16, 32],
          reduction_loops=[64],
          loop_orders=[[1, 0]],
          cute_vector_widths=[8, 8, 8],
          cute_reduction_reloads=["register"],
          cute_min_blocks_per_mp=2,
          cute_store_policy="streaming",
          load_eviction_policies=[
              *("l1_l2_last", "", "", "", "nc_l2_first"),
              *("", "", "", "", "", "", ""),
          ],
      ),
  )
  def layer_norm(x, pos, weight, bias, out):
      for b, s in hl.tile([out.size(0), out.size(1)]):
          t0 = x[b, s, :].to(torch.float32)
          t1 = pos[s, :].to(torch.float32)
          w = weight[:].to(torch.float32)
          v = bias[:].to(torch.float32)
          t = t0 + t1
          mean = (torch.sum(t, -1) / 256.0).reshape([b, s, 1])
          c = t - mean
          var = torch.sum(c * c, -1) / 256.0
          scale = torch.rsqrt(var + 1e-05).reshape([b, s, 1])
          n = c * scale
          out[b, s, :] = (n * w + v).to(torch.float16)
  ```

  has 223,490 of 524,288 values wrong against PyTorch, by up to 11.9, at -O2
  and -O3, and none at -O0 and -O1 (`cute_ptxas_opt_level`). A small change
  of the source or the config hides it. In the PTX of another kernel, cut
  down to 191 instructions, the event is this, at `-O2 --maxrregcount=25`:

      LDL.LU.64 R10, [R1+0x20]                     // loads the pair R10, R11
      LDL.LU R11, [R1]                             // another value, in R11
      FMUL2 R14, R14.F32x2.HI_LO, R10.F32x2.HI_LO  // first read of the pair

  This loop, on int32 x and int64 y [5, 7, 8192] of -2 to 2, keeps 1024 fp32
  values in the registers of a thread under `cute_reduction_schedule="resident"`
  with 32 threads, vectors of 4 and `cute_reduction_reloads="register"`:

  ```python
  for s in hl.tile(x.size(0)):
      acc = hl.zeros([s, x.size(2)], dtype=torch.float32)
      acc2 = hl.zeros([s, x.size(2)], dtype=torch.float32)
      for r in hl.tile(x.size(1)):
          row = (x[s, r, :].to(torch.float32)) * y[s, r, :].to(torch.float32)
          row = row - torch.sum(row, dim=-1, keepdim=True)
          a[s, r, :] = (row * 1.0)
          b[s, r, :] = (row * 2.0)
          c[s, r, :] = (row * 3.0).to(torch.int32)
          acc = acc + row.sum(1)
          acc2 = acc2 + (row * x[s, r, :].to(torch.float32)).sum(1)
      p[0, s, :] = acc
      p[1, s, :] = acc2
  ```

  On a GB300 one of the 256 columns of each thread is wrong at -O2 and -O3, and
  none at -O0 and -O1 from the same PTX. In its disassembly one reloaded pair
  has a half that is overwritten unread.

  The accuracy check of a search (`Settings.autotune_accuracy_check`) rejects
  a config whose wrong values it sees. A config that somebody names is not
  checked.
- Since: on `main` when the entry was added (reproduced on d357bab86).
- Why deferred: the defect is in ptxas, and no option was found that avoids
  it at an acceptable cost. -O0 was right wherever it was tried, but on a
  private set of Inductor kernels that spill it runs at 0.05 to 0.66 times
  the speed of -O3. -O1 is right for the kernel above at every register
  limit from 24 to 62, where -O2 and -O3 are wrong at 10 of the 39, but
  other kernels that spill are wrong at -O1 at some limits; and
  `place_chunks_with_layout` (`pretuned_kernels/dist_moe`), which does not
  spill and is right at -O3, is wrong at -O1. To assemble only the kernels
  that spill in another way, the launcher would have to read each cubin and
  compile those kernels twice.
- Pinned by: none.

## ptxas-comparison-that-only-nan-fails

- Area: both GPU backends, a comparison, minimum, maximum or clamp of an
  fp32 value whose sign ptxas knows, with a bound that each number passes:
  of `torch.abs(v)`, `-torch.abs(v)` or `v * v`. On CuTe also comparisons
  of the first two in bf16. fp64 values are right.
- What is wrong: ptxas takes the comparison for true, and NaN passes it.

      for i in hl.tile(y.size(0)):
          v = y[i]
          out[i] = torch.where(torch.abs(v) > -0.25, 1.0, 2.0)

  For a NaN eager gives 2.0. CuTe gives 1.0, untuned with
  `static_shapes=True` on an H100, and so it does for `torch.abs(v) >= 0.0`
  and `-torch.abs(v) < 0.5`. `torch.clamp(torch.abs(v), max=-0.25)` is
  -0.25 there and not NaN. With `v * v > -0.25` Triton is wrong as well.
  It is right for the other kernels named here.

  The PTX is right. The machine code has no comparison:

      abs.f32     %r6, %r5;
      setp.gt.f32 %p1, %r6, 0fBE800000;              // -0.25
      selp.f32    %r7, 0f3F800000, 0f40000000, %p1;  // 1.0 or 2.0

  ptxas 12.8.93, 12.9.86 and 13.0.88 drop it at -O1, -O2 and -O3 and keep
  it at -O0, and 13.4.59, which nvidia-cutlass-dsl 4.8.1 embeds, drops it
  at its default.
- Since: on `main` when the entry was added.
- Why deferred: the defect is in ptxas. -O0 is right, but it changes the
  code and the timing of every kernel. A repair in Helion has to write
  such a comparison as a test for NaN, and for that it has to know of a
  value's sign what ptxas knows, which can come from any op ahead of it.
- Pinned by: none. `test/test_inductor_backend.py::TestInductorCute::test_rounded_quotients`
  holds that the quotients of `helion/inductor/lowering/rounded_quotients.py`,
  which test for NaN themselves, keep it.

## subnormal-constant-is-zero-where-the-host-flushes

- Area: the Triton and the CuTe backend, an fp32 constant other than 0 and
  below 2**-126 in size, in a kernel that is compiled while the host flushes
  subnormal numbers (`torch.set_flush_denormal(True)`).
- What is wrong: the kernel has 0 for the constant, and keeps it when the
  mode is off again. To see it, start a new process with an empty
  `TRITON_CACHE_DIR`:

      torch.set_flush_denormal(True)
      # the kernel, compiled here
      for i in hl.tile(x.size(0)):
          out[i] = torch.where(x[i] > 0, 2.0**-127, 1.0)
      torch.set_flush_denormal(False)

  For an `x` of 1.0 the kernel gives 0.0 on a GB200, on both backends.
  Eager rounds the number on the host as well, so it gives 0.0 while the
  mode is on, and 2**-127 behind the last line. Triton loses each such
  constant, also those of `x[i] <= 1e-38`, `x[i] + 2.0**-127` and
  `torch.clamp(x[i], min=2.0**-127)`, and its disk cache gives the kernel to
  later processes, whose host need not flush. CuTe keeps the constants of
  these three, where eager has 0 while the mode is on, and loses those of
  `torch.where`, `torch.full_like` and `hl.full`.
- Since: on `main` when the entry was added.
- Why deferred: what a kernel should have on such a host is a decision. With
  the constant in both modes it differs from eager while the mode is on.
  With eager's 0 each cache of compiled kernels needs the mode in its key,
  Triton's own disk cache among them. Either way the change is in the
  compile and launch path of both backends.
- Pinned by: none. `test/test_inductor_passes.py::TestRoundedQuotients::test_declines`
  holds that `helion/inductor/lowering/rounded_quotients.py` writes no such
  constant.

## kernel-timer-trace-falls-one-event-short-under-load

- Area: NVIDIA CUDA activity traces in `helion/autotuner/benchmarking.py`,
  outside the cold timer's repeated graph replays behind a pin release.
- What is wrong: A profiler session can lose an activity under load
  (3 of 4 or 399 of 400 events on H100, `main` 4c10a917f). Simulating
  the loss with `stand_in_trace` on `main` 161507efc, dropping a marker
  from two runs of [flush, marker, work] or [flush, work, marker] cached
  a failed calibration for that sequence or general prelude. A missing
  marker also made windows with sequence work, a general prelude,
  `grad_to_none`, ordinary fixed repetitions or a single-call probe
  unreadable. Multi-kernel calls can silently read short in both adaptive
  and fixed windows. Drop the last B from three [flush, marker, A, B]
  calls with A taking 1 us, a 10 ns gap and B taking 3 us, and
  `_kernel_trace_samples` gives 1 us for the last call instead of 4.01 us.
- Since: present on `main` when listed. The window split came with
  5737deda5 (#4347).
- Why deferred: Ordinary calls and preludes can legitimately vary their
  launches. A retry can repeat side effects or exceed a fixed call budget.
  Distinguishing lost activities from real variation needs a reliable
  signal from the profiler or independent launch accounting. The cause of
  the loss in the profiler remains unknown.
- Pinned by: `test_kernel_timer_bounds_retries_of_short_windows` checks
  that fixed calls and single-call probes are not repeated.

## inductor-var-mean-nonfinite-mean

- Area: the mean of `torch.var_mean` on CUDA, in stock Inductor and
  helion.inductor (Triton and CuTe).
- What is wrong: measured on B200 with PyTorch 2.17.0.dev20261201, an rdim
  holding one infinity and finite values can give a mean of inf where
  eager gives NaN.

  ```python
  def stats(x):
      return torch.var_mean(x, -1, correction=0)

  x = torch.ones(4, 16, device="cuda")
  for i in range(3):
      x[i, i] = float("inf")
  ```

  The first three means are NaN in eager and inf with either compiled
  backend. The first three variances are NaN in all three implementations. At
  an rdim of 3, eager
  gives [NaN, inf, NaN] and stock Inductor gives [inf, inf, inf].
- Since: reproduced for rdims of 16 and 17 on main at `148b6d980` with
  both Helion backends, and for all three sizes with stock Inductor.
- Why deferred: matching eager needs its Welford order, thread assignment
  and merges. Returning NaN for every infinite mean is wrong at an rdim
  of 3. The change replaces the reduction strategy of working kernels and
  moves finite results and performance.
- Pinned by: none.

## inductor-value-compared-with-its-own-max

- Area: a program that compares a computed value with that value's own max or min
  over a dim, on CUDA, in stock Inductor and helion.inductor (CuTe and Triton). In
  helion.inductor also the argmax or argmin of a sum that reads a product, if it is a
  float64, an int64 or a uint32 (which eager does not reduce), or over an rdim of more
  than 2**32 elements.
- What is wrong: the comparison can hold for no element, where eager has one at
  least. Such an argmax makes that comparison itself, and then gives
  9223372036854775807.

  ```python
  def peaks(x):              # fp32 [4096, 100], torch.randn
      z = x * 0.7
      t = z + 1.5
      return z, t == t.amax(-1, True)
  ```

  On a GB300, 853 of the 4,096 rdims have no True with CuTe's default config, and
  514 at an rdim of 4,096, with stock Inductor, too. With `t == t.amax()`, whose max
  is a kernel of its own, 3 of 12 whole results have none with Triton, and at
  [4096, 4096] 4 of 12 with Triton and with stock Inductor.
  The max and the comparison each compute `t`. Where `z` is stored the product is
  rounded, and elsewhere the compiler fuses it into the sum.

  ```python
  def bucket(x, b):          # x full of 5.0, b int64: 1 at [:, 7] and 0 elsewhere
      z = x * 0.7
      return z, z - z.amax(-1, True), ((z - 2.5).long() * 2**20 + b).argmax(-1)
  ```

  On a B200 the argmax gives that index for all 4,096 rdims of 100 with CuTe's default
  config, and with Triton in one of 39 random configs.
- Since: reproduced on main at `a9fcebf24`, `bucket()` at `db5472c66`. Any other argmax
  of such a sum had the same defect until it took one pass (`HelionKernel.arg_reduce()`).
- Why deferred: `fp_contraction=False` in the kernel that compares repairs `peaks()`,
  but breaks `(t == t.amax(0, True)) & (t == t.amax(1, True))`, which is right: the
  max over dim 0 comes from another kernel, which still fuses the product. Every
  kernel that computes `t` would have to drop its fused products, which the
  scheduler does not know when it emits the first.
  For the argmax, 64 bits leave no room for the index in the one integer that
  `arg_reduce()` reduces, nor do 32 for an index of more than 32. Storing the sum
  first, for both passes to load, costs a launch and a buffer where the two agree, too:
  `(x * 0.7 + 1.5).argmax(-1)` in float64 at [65536, 512] goes from 55 to 130 us, and
  the argmax of `(x * 700 + 1.5).long()` from 27 to 108 (B200, CuTe, quick searches).
  `torch.argmax` of the block has a max and a search for it as well where CuTe unrolls
  the lanes of a thread (`_lane_loop_reduction_expr()`).
- Pinned by: none.

## inductor-div-by-constant-reciprocal

- Area: division by a constant on a GPU, lowered by Inductor's `div_prim`
  to a reciprocal multiply, in stock Inductor and helion.inductor on
  every backend.
- What is wrong: where `1 / c` is not exact (`c` not a power of two),
  `x * fl(1 / c)` can be one ulp from eager's correctly rounded `x / c`, and
  a later cancellation turns that ulp into a large error. A BatchNorm
  backward over fp16 inputs that are all 1000.0 (sweep_variants.py's
  "offset" distribution, `1000 + 0.01 * x`, rounds to 1000.0 in fp16), with
  `n = 7168` values per channel:

  ```python
  s1 = g.float().sum([0, 2, 3])                   # 7168000.0, exact in any order
  dx = (g.float() - s1.view(c) / n) * invstd * w  # eager: 1000.0 - 1000.0 = 0
  # compiled: s1 * 0.000139508928... = 1000.0000610, so dx = -6.1e-5 * invstd * w
  ```

  Every compiled form is off where eager is exact: in sweep_variants.py's
  fp16 "offset" variants of a BatchNorm backward over 300-1000 channels of
  16-32 images of 14-17 x 14-17 (8 of 80 variants), dx is 45.8 fp16
  spacings off for stock Inductor and for helion.inductor's one-kernel
  BatchNorm backward, 62.5 for its layout split (H100, autotune effort
  none), against a float64 reference.
- Since: on `main` when this entry was added; the lowering is Inductor's.
- Why deferred: keeping the division where `fl(1 / c)` is inexact costs a
  division per element and moves the results of all such graphs, which
  needs its own reach and timing study.
- Pinned by: none.

## unrolled-sequence-index-types-a-library-call-with-an-unselected-mapping

- Area: shared type inference, all backends, for a device library call
  whose keyword mapping is selected by an `hl.static_range` index.
- What is wrong: with `options = ({"unused_keyword": 1}, {}, {})`,
  `torch.sum(x[t], **options[i])` in `for i in hl.static_range(1, 3)`
  should receive an empty mapping on both iterations. The type pass models
  `options[i]` with the first mapping and raises `TorchOpTracingError` for
  an unexpected keyword before the device walk. Binding on a CPU under
  Triton and CuTe reports that error.
- Since: reproduced on main at `64b6f8405` before checked keyword expansion.
- Why deferred: arbitrary library calls can dispatch on keyword values
  such as `dim` or `keepdim`, so dropping representative keywords can
  infer another shape. A fix must type each selected iteration, which
  changes compile-time specialization of working kernels.
- Pinned by: `test_unselected_keywords_do_not_change_a_torch_call_in_a_static_loop`
  in `test/test_cartesian_grid_codegen.py` (expected failure).

## torch-compile-unmarked-output-layout

- Area: ordinary Triton and CuTe HOP results that refer to globals or
  depend on an input's storage offset.
- What is wrong: returning a module-global tensor loses Python identity.
  A comparison with the global gives True in eager and False under AOT.
  When a kernel chooses a result by storage offset, eager can report
  int32 where the isolated HOP binding assumes offset zero and reports
  float32. Fake outputs now use the captured strides, including transposed
  layouts and noncanonical singleton strides. For an unmodified input
  versus another tensor of matching shape, dtype and device, capture
  can guard a choice on whether the input offset is zero. Other choices
  can still be refused for nonstandard strides, or an apparently
  contiguous result can conceal a different layout when neither arm
  is a direct input.
- Since: main at `64b6f8405`.
- Why deferred: global results need a guardable reference to the caller's
  object. The host choice needs to agree across capture, functionalization
  and native lowering even when the functional copy starts at a different
  offset.
- Pinned by: `test_unmarked_global_result_keeps_python_identity` and
  `test_unmarked_offset_selected_dtype_matches_eager` in
  `test/test_device_host_tensor_alias.py`.

## torch-compile-copies-an-argument-whose-rows-overlap-densely

- Area: `torch.compile` of a function that calls a kernel, with the graph
  backends `eager`, `aot_eager` and `inductor`, for an argument that the
  kernel writes and whose rows overlap.
- What is wrong: with `x = torch.ones(68).as_strided((8, 12), (8, 1))`, rows
  of 12 elements that begin 8 apart, this kernel doubles what two rows share
  twice, as eager PyTorch does. Called under `torch.compile`, it doubles all
  elements once: 28 of the 68 are wrong.

  ```python
  for _ in hl.tile(1, block_size=1):
      for i, j in hl.tile([8, 12], block_size=[1, 16]):
          x[i, j] = x[i, j] * 2
  ```

  The graph clones the argument, which gives each row elements of its own,
  runs the kernel on the clone and copies it back. Measured on a GB300 at
  `c2b23131b`: `inductor` with Triton and CuTe, `static_shapes` or not,
  flattened tiles or not; `eager` and `aot_eager` with Triton,
  `static_shapes` and unflattened tiles alone.
- Since: on `main` when the entry was added.
- Why deferred: the functional copy of the kernel (`_clone_tensors`) would
  have to keep such a layout. That could make `eager` and `aot_eager` right,
  where `x[i] = x[i] * 2` for each row, without a Helion kernel, is right.
  With `inductor` those statements are wrong in the same 28 elements, so its
  buffers would have to keep the layout, too. This changes the copies of
  every kernel in a graph, and was found by a change to `flatten_loops`.
- Pinned by: none.

## augmented-assignment-does-not-reach-a-views-aliases

- Area: device tracing of augmented assignment
  (`WalkDeviceAST.visit_AugAssign`, `helion/_compiler/device_ir.py`),
  every backend.
- What is wrong: device code traces `alias += y` as `alias = alias + y`,
  which rebinds the name, where eager's `Tensor.__iadd__` updates `alias` in
  place, and so the tensor it views and that tensor's other views. The
  update never reaches them:
  ```python
  for t in hl.tile(x.size(0)):
      base = x[t]
      alias = base.view([t, 1])
      alias += alias
      out[t] = base
  ```
  stores `x` where eager stores `2 * x` (Metal on an M4 Pro). The add, whose
  result nothing reads, is dropped before lowering, and the view with it
  when nothing else consumes it. Where a backend lowers the view and a later
  statement reads the base or another alias, that read gets the old value:
  Triton's and CuTe's `view` and `reshape` (by reading; it needs a CUDA host
  to run), and Metal's `unsqueeze`, `squeeze` and `permute` pass-throughs.
  Metal's singleton-axis `view` and `reshape` refuse a kernel with an
  augmented assignment to a name, a helper it defines included, whenever
  such a view survives to lowering.
- Since: on `main` when the entry was added.
- Why deferred: tracing would have to carry storage aliasing through
  augmented assignment and through loop and branch bodies, which trace
  copies of their tensors. That is a redesign of name binding.
- Pinned by: none.

## metal-repeated-store-loop-unproven-storage

- Area: Metal device loops repeated per lane where
  `lane_fold.jam_lanes_into_loops` cannot restore tile order. The loop
  stores to one buffer and reads or writes it at another address, or
  accesses two buffers on storage the allocator cannot vouch for
  (Torch 2.9 to 2.11 or a foreign DLPack `MTLBuffer`).
- What is wrong: a lane can overwrite the next lane's input or change
  which store writes an element last. For distinct arguments the launch
  refuses a shown overlap. For an unproven pair or accesses to a
  single buffer at potentially overlapping addresses it interleaves the
  lanes in statement order where the lane jam applies, including the
  four-row copy and reversal. Examples that can keep the loop whole
  include more than 64 copies, lane-dependent control flow, a carry
  between lanes, a live lane value after the loop, a top-k selection,
  an atomic add or lane arrays beyond the per-thread budget.
  Rendered on CPU for two [128, 32] tensors
  with `lane_arg_relations` returning `((0, 1, False),)`,
  `block_sizes=[128, 16]` and `num_threads=[1, 16]`, this still emits the
  column loop inside the 128-lane loop. If distinct buffer handles
  overlap with `out` one row ahead of `x`, row 0 overwrites row 1's input.

  ```python
  for rows in hl.tile(128):
      for cols in hl.tile(32):
          out[rows, cols] = x[rows, cols]
  ```

  With one [128, 32] tensor and the same config, replacing the assignment
  with `x[rows, cols] = x[127 - rows.index, cols]` emits the same loop
  order. Row 127 reads the copy of itself already stored into row 0.
  With `x[rows, cols] = 1.0` followed by
  `x[127 - rows.index, cols] = 2.0`, the rendered order leaves rows
  64 through 127 at 1 instead of 2.

- Since: on `main` at `57246ef7` without any overlap check. Reproduced
  the in-place reversal at `b4cc1b1e8` and the two stores at `1f05186fc`
  on `origin/main` by rendering MSL on CPU.
- Why deferred: refusing unproven pairs would reject disjoint MPS
  launches on older Torch. Different addresses in one buffer can also
  belong to disjoint slices. Restoring order for arbitrary lane counts
  and control flow needs a different placement or an ownership proof.
- Pinned by: none for the remaining cases. `test/test_metal_repeated_loop.py`
  checks the bounded copy, reversal, paired stores and reduction beside the copy.

## overlapping-captures-leave-the-streams-on-a-capture

- Area: autotuner `capture_output` in concurrent threads, all backends.
- What is wrong: streams are now restored even when captures end out of
  order, but the active redirect is process-wide. Let A enter a capture,
  B enter another, A print `"A"` with `flush=True`, B leave and A leave.
  B captures `"A\n"` and A gets the empty string. A compiler diagnostic
  can appear in a different configuration's log.
- Since: reproduced at `8a9046071` on both descriptor-backed streams
  and `StringIO`.
- Why deferred: native output to a shared descriptor carries no thread
  identity. Separating logs needs process isolation or serialization of
  the compilations, which can have dependencies on each other.
- Pinned by: `test/test_capture_output.py` covers restoration in both
  modes. No test requires per-thread attribution.

## cute-barrier-proof-takes-operations-approximately

- Area: the proof by which the CuTe backend leaves out a thread barrier
  between two accesses of one tensor, one of them a store, and lets a thread
  run its lanes one after the other (`AddressMaps`,
  `helion/_compiler/cute/address_maps.py`).
- What is wrong: the proof takes some operations in an index for what they
  are on most addresses only:

  - A cast to 8 or 16 bits counts as its operand, and a sum in such a type
    does not wrap.
  - A cast of a sum of floats counts as the sum of the casts.
  - An operation on constants that leaves their type, such as one in the
    header of a loop, does not wrap.
  - A quotient or a remainder of a number that leaves 32 bits counts as that
    of the number: `(n * 2**26) // 2**24` as `4 * n`, also for `n = 32`, where
    the product is `-2**31`.
  - A number below zero keeps its value where it meets an unsigned one:
    `(n - 4) // cutlass.Uint32(7)` counts as -1 for `n = 3`, and is 613566756.

  So the element that one thread or lane loads and another one stores can
  look like two elements. This loop moves 256 columns by one place, in place:

  ```
  for row in hl.grid(x.size(0)):
      for tile in hl.tile(256):
          x[row, tile] = x[row, (tile.index + 257).to(torch.uint8).to(torch.int32)]
  ```

  At `block_sizes=[256]` and `num_threads=[128]` each thread loads and stores
  a column, and then another one that it takes for apart. About 518,000 of
  the 1,048,576 elements of 4,096 rows of fp32 were wrong in each of 20
  launches (GB300, on `main` at ebd2f0080). With 256 threads its code has no
  barrier either; 20 launches were right.
- Since: on `main` when the entry was added.
- Why deferred: the translation of an index carries no types. A cast to 8
  bits is a remainder by 256, which the proof knows, but every sum of such
  values wraps too, and the proof would have to tell which sums are ones of
  8 bits. Unknown values instead are no way out, as was seen when remainders
  were tried as such: lanes that work today were refused, for the same
  unknown value in both indices counts as two.
- Pinned by: none.

## cute-loop-length-reads-typed-constants-as-integers

- Area: `_serial_span()` in `helion/_compiler/cute/interchanged_store_dce.py`,
  the proof of how many rows a loop inside a lane loop has at most. The CuTe
  backend uses it where the rows' loop runs outside the lanes.
- What is wrong: a constant with a cast to a type that holds it counts as a
  Python integer, and sums and comparisons with it as ones of integers. The
  DSL computes them in the type of the constants, and wraps. So the proof
  takes this loop of 257 rows for one row:

  ```
  for s in hl.tile(1):
      zero = torch.full((), 0, dtype=torch.uint8, device=x.device)
      one = torch.full((), 1, dtype=torch.uint8, device=x.device)
      for r in hl.tile(s.begin, s.begin + 2 + (zero - one).to(torch.int32)):
          ...
  ```

  With a sum over 768 columns and one over the rows in the loop, at 96 threads
  of 8 lanes, the kernel is right (GB300, `main` at 59b792de0), for each row
  has elements of its own in the tensor that it stores. A wrong value takes
  rows that share elements; the one kernel tried with such rows is refused
  for another reason.
- Since: on `main` when the entry was added.
- Why deferred: a cast says nothing about the type of a sum, so the proof has
  to follow the DSL's types through arithmetic, comparisons and names. Three
  attempts that did so for constants alone left forms that the proof read
  wrongly, and others that `main` compiles were refused.
- Pinned by: none.

## cute-enclosing-lane-loop-repeats-accesses

- Area: CuTe, a tile or slice lane loop around a reduction lowered in an
  inner lane loop. Where neither placement in one pass nor the two passes
  of `lane_loops/placement.py` can schedule the body, the enclosing loop
  keeps its original order. This includes a readback across a barrier
  with more inputs to save than the two passes can unroll.
- What is wrong: the enclosing loop can repeat a per-tile access after
  a per-lane update of the same element. For example, at
  `block_sizes=[n]`, `num_threads=[1, 1]`, with scalar lanes,

  ```python
  @helion.kernel(backend="cute", static_shapes=True)
  def readback(x: torch.Tensor, y: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
      for tile in hl.tile(x.size(0)):
          out[tile.begin] = y[tile.begin, :].sum(-1)
          out[tile] = x[tile] + out[tile.begin]
      return out

  n = 128
  buf = torch.arange(1.0, 2 * n)
  x, out = buf[:n], buf[n - 1 :]
  y = torch.ones(n, 16)
  ```

  On the CPU thread model (`execute_thread_program`), at both 128 and
  1024, the first lane stores 17 and each subsequent lane stores the
  sum, 16, back over it. Only the first element differs from eager.
  With `x[0] = 0` the repeated store leaves the correct value.
- Since: reproduced on `origin/main` at c6a76869d with the halves of one
  buffer of 2 * n elements as `x` and `out`, and the same first-element
  errors. There the enclosing loop ran unchecked. With `static_shapes` such
  halves are right since "[cutedsl] Prove views of one storage disjoint by
  their elements", which proves views of equal strides apart. Without it,
  arguments of one storage count as one tensor, and the halves are wrong
  from `n = 4` on.
- Why deferred: the two arguments may share elements. The compiler cannot
  move the barrier and readback across the load of x. The final stores
  can change later lanes' inputs, so even moving just the initial store
  out of the loop is insufficient. The two-pass schedule keeps the
  inputs in trace-time lists for up to 64 lanes per thread
  (`_MAX_UNROLLED_LANES`). Splitting that list into chunks would let the
  first chunk overwrite a later chunk's inputs. A general solution needs
  storage for live values across the entire tile, with a plan for their
  types, lifetimes and scratch space when they exceed the thread's
  register budget. Unrolling an arbitrarily wide tile can exhaust the
  compiler, and rejecting the shape would break working calls.
- Pinned by: `test_wide_readback_keeps_a_working_config` in
  test/test_cute_lane_loop_distribution.py checks that the zero case
  still works. No test requires a wrong value.

## cute-register-tile-without-an-order

- Area: CuTe, the lanes of a slice around the loop over one vector of rows
  per thread (a register tile,
  `DeviceGridState.nest_reduction_lane_outside_vector_tiles`).
- What is wrong: `wrap_body` refuses any other nest of lane loops in which a
  loop repeats an access that it must not, two lanes of a thread conflict, or
  a barrier has no place. It keeps this one as it is, and some of these
  nests give wrong values. Three bodies of `for row in hl.tile(x.size(0)):`,
  with fp32 tensors and `static_shapes=True`:

  ```python
  out[row, :] = x[row, :] + 1
  out[row, :4] = out[row, :4] + 1
  ```

  At 4 x 8, `block_sizes=[4]`, `num_threads=[1, 1, 1]` and
  `cute_vector_widths=[1, 1, 4]`, each of a thread's 8 lanes adds 1 to all
  four elements in front. These 16 elements are wrong in the CPU thread model.

  ```python
  out[row, :] = p[row][:, None] + y[row, :]
  p[row] = g[row]
  ```

  In the same way both statements run here for one column after another, so
  all columns but the first add the new `p[row]`. With `out` of 1,024 x 4,
  `block_sizes=[32]`, `num_threads=[16, 1]` and `cute_vector_widths=[1, 2]`
  these are 3,072 elements in all of 20 launches on a B200. This nest is not
  even checked: `_tensors_lie_apart` takes the packet of `p` for a tensor that
  may share its elements.

  ```python
  out[row, 0:32] = x[row, 0:1] + 1
  out[row, :] = y[row, :]
  total[row] = z[row, :].sum(-1)
  ```

  The reduction belongs to the lanes of `:`, whose loop a later pass splits.
  No barrier orders the two stores between the threads of a row. At 128 x 256
  and the default config up to 8 elements were wrong in 18 of 100 launches on
  an H100.
- Since: on `main` when the entry was added (measured at a469dcf92, the
  second kernel at a9fcebf24).
- Why deferred: the first two kernels need their loops the other way round,
  with the rows outside, and the first one the barrier ahead of its second
  load (`mark_intra_loop_raw_barriers`) in front of the nest. Now that barrier
  is pinned in every lane loop, so with the rows outside
  (`cute_vector_widths=[1, 1, 1]`) the config is refused. The second kernel is
  right with them outside, in 20 launches on a B200. A second try of this
  kind in `wrap_body` was measured on a B200, on 1,936 pairs of a random kernel
  and a config: 51 of 79 wrong pairs became right. It also changed the code of
  46 pairs that are right today, and the packet load of one kernel had a
  misaligned address then. So it is a change of its own, with timings and a fix
  for that load. In the third kernel the barrier belongs between two loops
  that only the later split makes. Refusing these nests refuses right values
  too, 28 of 3,180 such pairs on GB300s.
- Pinned by: the `_a_front_from_its_row` cases of
  `test_a_register_tile_without_a_reduction_keeps_its_stores_in_order` in
  test/test_cute_lane_loop_distribution.py, whose values are right in such a
  nest. No test requires a wrong value.

## cute-lane-loop-runs-accesses-lane-by-lane

- Area: CuTe lane loops of several lanes per thread, scalar ones or the
  packets of a flattened tile (`helion/_compiler/cute/lane_loops/`), and
  thread barriers, for stores or a load and a store through two arguments
  that share storage.
- What is wrong: a thread runs loads and stores once per lane, where the
  program finishes each statement over a tile first.
  `_lane_split_reorders_aliasing_memory` compares no store with another
  store, and `add_thread_barriers` does not pair two arguments by their
  place in shared storage. Two stores at `block_sizes [1, 1024]`,
  `num_threads [0, 32]`, `cute_vector_widths [1, 1]`,
  `cute_lane_layouts ["blocked", "strided"]`, inside
  `for tile_r in hl.tile(rows):`.

  ```python
  for tile_v in hl.tile(vocab):
      x = logits[tile_r, tile_v] + bias[tile_v]
      block_max = torch.amax(x, dim=-1)
      block_sum = torch.sum(torch.exp(x - block_max[:, None]), dim=-1)
      ...  # the online combine into run_max and run_sum
      out[tile_r, tile_v] = x
      negated[tile_r, tile_v] = -x
  ```

  With `out = buffer[:, :-32]`, `negated = buffer[:, 32:]`, fp32 `logits`
  64 x 3001 and `buffer` 64 x 3033 on B200, all 2969 doubly written
  elements of a row hold `out`'s value. The program leaves `negated`'s
  value on 2905. At `num_threads [0, 1024]` there is no lane loop and no
  barrier, and 15,762 to 25,842 of 194,112 elements differed in every
  launch. A load and a store at `block_sizes [64, 16]`,
  `num_threads [64, 1]`.

  ```python
  for tile_r, tile_c in hl.tile(x.shape):
      copy[tile_r, tile_c] = x[tile_r, tile_c]
  ```

  With `x = buffer[:, :-1]`, `copy = buffer[:, 1:]` and an int64 `buffer`
  of 512 x 17 on B200, 7680 of 8704 elements differ in each of 40
  launches, with `static_shapes` and without. At `num_threads [64, 16]`
  the result is a race.

  Atomics through two such views, and views of another element size
  (`x.view(torch.int64)`), are compared by subscript in the same way.
- Since: on `main` when the entry was added (the two stores reproduced at
  `377b8f286` and at `a5e5b3a09`, with the same counts; the load and the
  store at `a5e5b3a09`).
- Why deferred: a fix needs a proof per element and lane that places both
  views in their shared buffer by offset and stride, which neither
  `_lane_accesses_are_iteration_independent` nor the address maps read.
  Without it, working loops would be refused or split, which needs the
  CuTe GPU lanes and timings.
- Pinned by: the last assertions of
  `test/test_cute_fallback_tile.py::test_a_load_that_a_write_may_reach_takes_no_seed`
  (the load and the store of the two views, beside an atomic add, in one
  pass over a thread's 16 lanes), the last assertion of
  `test/test_cute_fallback_tile.py::test_two_writes_that_may_overlap_take_no_seed`
  (two stores alone, beside an atomic add, in one pass over a thread's 16
  lanes) and of
  `test/test_cute_tile_vec_stored.py::test_two_stores_that_may_overlap_take_no_seed`
  (the config's code holds both stores in one pass over the lanes).

## cute-lane-loop-runs-masked-accesses-lane-by-lane

- Area: CuTe lane loops of several lanes per thread
  (`helion/_compiler/cute/lane_loops/`), for two accesses of one element by
  different lanes, one of them a store, where each has a mask or a test of
  the lane's own index or one address does not depend on the lane. Also
  two atomics that take tickets from one counter. Not where the lanes are
  those of one packet and their loop is cut at a barrier between the two
  (`helion/_compiler/cute/split_lanes_at_barriers.py` says which ones are).
- What is wrong: a thread runs both accesses for one lane before the next
  lane, where the program makes the first one for the whole tile. The lane
  that stores can come ahead of a lane that has to load before it.

  ```python
  for r, c in hl.tile([x.size(0), 8192], block_size=[1, 8192]):
      old = hl.load(x, [r.index[:, None], 0], extra_mask=(c.index >= 0)[None, :])
      y[r, c] = old + 3
      hl.store(x, [r.index[:, None], 0], old + 1, extra_mask=(c.index == 0)[None, :])
  ```

  Each column should read what `x` held before. On a B200 with 512 rows of
  fp32, the untuned config was wrong in 100 of 100 launches, and so were 20
  random configs. Two masked stores were wrong in 8 of 21 configs, the
  untuned one not among them. Beside a reduction over the lanes, the side of
  a branch that does not have the reduction runs lane by lane, too.

  A lane also takes both of its tickets before the next lane takes one.

  ```python
  for i in hl.tile(256, block_size=256):
      add = v[i]
      a[i] = hl.atomic_add(n, [0], add)
      b[i] = hl.atomic_add(n, [0], add)
  ```

  With zeros in the first half of `v` and ones in the second, `b` should be
  128 or more in the first half, as the program takes all of `a` first. With
  128 threads and strided lanes, on a B200, the least was 0 in each of 50
  launches.
- Since: on `main` when the entry was added.
- Why deferred: a refusal takes configs that are right today, untuned ones
  among them. The fix is to split the lane loop between the two statements,
  which changes the code of loops that work and needs the CuTe GPU lanes
  and timings.
- Pinned by: the tickets, by
  `test/test_cute_warp_atomic.py::test_a_thread_takes_the_tickets_of_two_elements`.

## cute-barrier-between-taking-and-releasing-a-lock

- Area: CuTe backend, the barriers that `add_thread_barriers`
  (`helion/_compiler/cute/lane_loops/barriers.py`) places in a kernel whose
  threads wait for one another in a `while` loop.
- What is wrong: the thread that holds a lock waits at the barrier for the
  threads that wait for the lock.

  ```python
  for i in hl.tile(rows.size(0), block_size=64):
      row = rows[i]
      while hl.atomic_cas(lock, [row], 0, 1) == 1:
          pass
      x[row] = x[row] + 1
      hl.atomic_xchg(lock, [row], 0)
  ```

  Two threads of a block can have equal rows, so the load and the store of
  `x` count as a race, and the untuned config puts a barrier between them,
  ahead of the release. That is read from the generated code. The kernel
  was not launched, as it would block the GPU.
- Since: on `main` when the entry was added.
- Why deferred: the pass does not know which accesses a lock protects. A
  refusal takes locks that no two threads of a block share, which work.
- Pinned by: none.

## cute-races-where-one-more-barrier-can-hang

- Area: CuTe backend, a kernel that one more block-wide barrier can hang
  (`another_barrier_can_hang`, `helion/_compiler/cute/loop_lengths.py`): a
  `while` loop whose condition loads again, in each iteration, what the
  kernel writes, a `for` loop whose length comes from such a tensor, or a
  sum or a scan over threads in a branch or loop that others may skip. An
  operation that `_Values._combined` does not know counts as such a sum.
- What is wrong: `add_thread_barriers` leaves some races there without a
  barrier and without a refusal: a store that some threads skip or whose
  address a branch picks, a load behind two stores, two atomics that do not
  commute, a store beside an atomic, accesses along an axis that only
  the launch sizes, and the packets of a row that `reduction_loops` rolls
  and several threads run. A root loop that has such a `while` or `for` loop or
  such a sum in it, or beside it in one phase of a persistent launch, gets no
  barrier for an axis that a later loop claims either (`end_idle_threads`).
  Behind a `while` loop or around one, two lanes of a
  thread may also make two atomics in the wrong order. The races stay where
  no thread waits for another one, too, as here.

  ```python
  for r, c in hl.tile([y.size(0), 1024], block_size=[1, 1024]):
      while y[r, c] < 3:
          y[r, c] = y[r, c] + 1
      x[r, 0] = 1.0
      hl.store(x, [r.index[:, None], 0], hl.full([r, c], 2.0),
               extra_mask=c.index[None, :] < 32)
  ```

  Each row of `x` should end as two. On a B200 with 512 rows, the untuned
  config left a one in up to 501 of them in each of 100 launches.

  The threads of `c` run the update of a whole row here.

  ```python
  size = hl.register_block_size(64)
  for i, c in hl.tile([33, 256], block_size=[size, 256]):
      while hl.atomic_cas(lock, [i, c], 0, 1) == 1:
          pass
      hl.atomic_xchg(lock, [i, c], 0)
      x[i, :] = x[i, :] - y[i, :]
  ```

  With `block_sizes [64]`, `num_threads [16, 64]`, `reduction_loops [256]`
  and `cute_vector_widths` of 4, up to 8,340 of the 8,448 elements of `x` were
  wrong in each of 100 launches on a B200. With widths of 1 and 256 threads
  for `c` the row gets a barrier and was right in 100 launches.
- Since: on `main` when the entry was added.
- Why deferred: where a thread does wait for another one, as for a lock,
  the barrier hangs a kernel that works today. A refusal takes such
  kernels as well. To tell them apart takes a proof that each thread alone
  writes what its condition or length loads, or that all threads of a warp
  come to the sum. The address maps compare the accesses of one body, and
  these are in several graphs.
- Pinned by: the locks, by
  `test/test_cute_lane_loop_distribution.py::test_threads_that_wait_for_one_another_get_no_new_barrier`
  and, for packets, `test_packets_of_a_row_behind_a_lock_get_no_barrier`
  there, and the others by
  `test/test_cute_loop_lengths.py::test_a_kernel_gets_no_new_barrier_that_can_hang_it`.

## cute-races-on-an-outer-dim-where-no-barrier-can-stand

- Area: CuTe backend, two accesses to one element of which one is a store. What
  decides on one of them, or on where it is, is an element of an outer dim of a tile
  over several (`c` of `for c, d in hl.tile([64, 4])`) or the variable of a loop that
  begins at another place on each thread (`hl.grid(c.index, c.index + 2)`). And no
  block-wide barrier can stand between the two:
  - in a branch or loop that some threads may skip,
  - in a kernel that one more barrier can hang (`another_barrier_can_hang`),
  - in two lanes of one thread,
  - in a loop with a reduction over the lanes of its threads, for two iterations,
    or if the barrier cannot stand behind the reduction (`_defer_past_lane_reduces`),
  - in a loop with another placeholder that a later pass fills in, such as
    `_helion_pending_collective_mma`.

  Nor does the pass place any in a nest where the second access of such a pair is a store of
  a thread without an element, or reads one. An element decides on the store, and it lacks
  the mask of a tile that may end ahead of its threads, as
  `hl.tile([13, 4], block_size=[16, 4])` does (`stored_past_the_end`). That is so for what
  `cute-threads-without-an-element-leave-a-value` names: a value read behind the loop over the
  tile, and a root loop that goes without these masks.
- What is wrong: the threads make the two in any order, and nothing says so. The
  barrier pass places what it can for the outer dims and refuses nothing for
  them (`_add_barriers` in `helion/_compiler/cute/lane_loops/nest_check.py`).

  ```python
  for i in hl.grid(a.size(0)):
      for c, d in hl.tile([64, 4], block_size=[64, 4]):
          if x[0, d] > 0:
              a[i] = 6
              if ids[c] > 0:
                  a[i] = 9
  ```

  With ones in `x`, a one in `ids[5]` and zeros elsewhere in `ids`, each of 512
  `a[i]` should end as 9. On a B200 the untuned config left a 6 in all of them,
  in each of 100 launches. As `for d, c in hl.tile([4, 64])`, where `c` is the
  inner dim, the kernel is refused.
- Since: on `main` when the entry was added. Before the pass knew the outer
  dims, such a pair had no barrier in any place.
- Why deferred: a refusal takes kernels that are right, as one where every
  thread passes both tests. Nothing here can tell those apart, and they
  compile today. An order takes a branch that ends at the barrier and a second
  one on the same condition behind it.
  The store of a thread without an element is wrong by itself. As long as it is made,
  a barrier would only make it the last one in each launch: with `if ids[c] < 1`, no
  such `c` and a tile of 13 in 16 threads, `a[i]` ended as 6 in 60 of 60 launches on a
  B200 without the mask and the barrier, and as 9 in 60 of 60 with the barrier alone.
  The pass does not ask whether a zero passes the test, as it does not with `ids[c] > 0`.
  Nor does it ask where in the nest a barrier would stand. So such a nest keeps all the
  races that it had.
- Pinned by: two tests,
  `test/test_cute_outer_dims_of_a_tile.py::test_a_kernel_without_a_place_for_the_barrier_stays_as_it_is` and
  `::test_a_store_that_a_thread_without_an_element_makes_takes_no_barrier`.

## cute-two-updates-where-no-barrier-can-stand

- Area: CuTe backend, two atomics on one element that do not commute, such
  as a maximum and an add, or whose old values the kernel uses, where no
  block-wide barrier can stand between them: in a branch or loop that some
  threads may skip, on the two sides of a branch, or as one atomic in two
  iterations of such a loop.
- What is wrong: the program makes the first one for the whole tile and
  then the second. Without a barrier the threads make them in any order.

  ```python
  for i in hl.grid(n.size(0)):
      for c in hl.tile(v.size(1), block_size=256):
          if v[i, c] > 0:
              hl.atomic_max(n, [i], v[i, c])
              hl.atomic_add(n, [i], one[c])
  ```

  With int32 10 in columns 0 to 63 of `v`, 20 in columns 128 to 191 and
  zeros elsewhere, ones in `one` and zeros in `n`, each row of `n` should
  end as 148. On a B200 with 4096 rows, the untuned config left 138 in up
  to 22 of them in each of 50 launches.

  Here the two halves of a tile take turns on the same elements.

  ```python
  for t in hl.grid(x.size(0) // 64):
      for i in hl.tile(64, block_size=64):
          seen = hl.zeros([i])
          for k in hl.grid(late[i]):
              seen = seen + v[(i.index + k * 4099) % 65536]
          for j in hl.grid(lengths[i]):
              old = hl.atomic_add(x, [64 * t + p[j, i]], 1)
              out[t, j, i] = old + (seen < 0).to(torch.int32)
  ```

  `x` and `v` have 65536 elements, zeros and ones. `p[0]` holds 0 to 63 and
  `p[1]` the same with the halves swapped, `lengths` a 2 for each element, and
  `late` 300 for the second half, which so comes late. `out[:, 0]` should be
  zero. On a B200, untuned, up to half of it was not in each of 50 launches.
- Since: on `main` when the entry was added.
- Why deferred: a refusal takes kernels that are right, such as one whose
  branch `if c.index == 1:` sends one thread to both. The order takes a
  branch that ends at the barrier and a second one on the same condition
  for the rest, and in place of such a loop one that all threads run as
  often as the longest. Both change every barrier in a branch or loop.
- Pinned by: the code of the branches, by
  `test/test_cute_loop_lengths.py::test_two_updates_where_no_barrier_can_stand_are_not_refused`,
  and of a loop, by
  `test/test_cute_loop_lengths.py::test_such_a_loop_that_needs_no_barrier_has_none`.

## cute-packets-of-a-row-in-a-loop-that-threads-may-leave

- Area: CuTe rows that `reduction_loops` rolls in a `while` loop, and two
  accesses of which at least one is a packet (`cute_vector_widths` above 1).
- What is wrong: no barrier can stand in a loop that threads may leave at
  different times. Two element accesses that need one there are refused. With
  a packet the two are neither ordered nor refused, and the threads that run
  one row race.

  ```python
  for i in hl.tile(33):
      total = hl.zeros([i])
      for c in hl.tile(256):
          total = total + y[i, c].sum(-1)
      out[i] = total
      step = hl.zeros([], dtype=torch.int32)
      while step < 1:
          x[i, :] = x[i, :] - y[i, :]
          step = step + 1
  ```

  At `block_sizes [64, 128]`, `num_threads [16, 64]`, `reduction_loops [256]`
  and `cute_vector_widths [2, 2, 2]`, up to 4,159 of the 8,448 elements of `x`
  were wrong in each of 100 launches on a B200. Flags under
  `cute_bool_byte_packets` load as a packet and are stored one by one:
  `x[i, :] = torch.logical_not(x[i, :])` in that loop is wrong as well, in a
  CPU model of the threads.

  So is a row at a loaded index that a tile has twice:

  ```python
  for i in hl.tile(256):
      step = hl.zeros([], dtype=torch.int32)
      while step < 1:
          x[rows[i], :] = x[rows[i], :] + y[i, :]
          step = step + 1
  ```

  With zeros in `x`, ones in `y` (both 256 x 256) and each row eight times in
  a tile of `rows`, at `block_sizes [64]`, `num_threads [64, 4]`,
  `reduction_loops [256]` and `cute_vector_widths [2, 2]`, up to 7,424 of the
  8,192 elements of these rows were not one in each of 100 launches.

  The pass leaves the packets out in a branch and in an `hl.grid` loop of a
  length per thread too. The rows tried there had no packets and were refused.
- Since: on `main` when the entry was added.
- Why deferred: a refusal takes kernels that are right, such as one whose loop
  `while step + c.index < 1:` lets a single thread run each row, or whose
  `rows` is a permutation. To tell them apart, the pass would have to know which
  threads run the loop, and it checks the row before the loop is complete. The
  order takes a loop that all threads run as often as the longest
  (cute-two-updates-where-no-barrier-can-stand).
- Pinned by: `test/test_cute_lane_loop_distribution.py::test_packets_of_a_row_in_a_while_loop_get_no_barrier`.

## cute-later-thread-axis-without-a-place-for-a-barrier

- Area: CuTe backend, a loop that updates a tensor ahead of a loop or a
  free `hl.arange` that claims one more thread axis, with any `pid_type`
  and number of root loops, default config: where no barrier for this axis
  can stand in the loop, and its threads along the axis cannot leave it.
  They cannot
  - if they have work further down in the same tile;
  - if the threads of a persistent loop wait for each other, in a barrier
    or in a sum over a warp, and the loop takes an address or a branch from
    an element that it stores with no barrier between, or accesses a tensor
    in a form that the pass does not read (`_has_other_accesses`);
  - if `_idle_axes` does not know that a call in the loop needs none of them
    (`_PER_THREAD_CALLS`);
  - if only the launch knows the block's size (a block size as an argument).

  A register tile with its reduction gets no barriers either
  (`DeviceGridState.wrap_body`), so it counts as such a loop. Neither does a
  loop that one more barrier can hang
  (cute-races-where-one-more-barrier-can-hang).

  Where such threads store nothing, they can still load a wrong element.
  In `v = n[i] + 1`, `n[i] = v`, `q[i] = p[v]` one that loads `n[i]`
  behind the store of another thread gets a `v` that is one too many, and
  `p[v]` can lie outside `p`. That is so on `main`, too.
- What is wrong: the first loop needs barriers along the later axis, and
  none can stand there. This program has no race:

  ```python
  for b in hl.tile(x.size(0), block_size=1):
      for i in hl.tile(p.size(1)):
          if g[b, i.begin] > 0:
              t = w[b, i]
              for r in hl.grid(16):
                  t = t + w[r, i]
              p[b, i] = p[b, i] + t
      c = hl.arange(32)
      x[b, c] = x[b, c] + 1
  ```

  With `block=(32, 32, 1)`, 32 threads run each `i`, and one that loads
  `p[b, i]` after another one has stored it adds `t` twice. On a B200, with
  `g` of ones, `p` of 512 x 256, 4,096 x 256 and 4,096 x 1,024 elements was
  wrong in all of 100 launches each. The barrier would stand in a branch
  that codegen cannot prove uniform. The threads can neither end nor skip
  the whole tile, since `x[b, c]` needs them.
- Since: on `main` when this entry was added.
- Why deferred: refusing the kernel would refuse default configs that give
  right values. `end_idle_threads`
  (`helion/_compiler/cute/idle_threads.py`) takes root loops as a whole. To
  keep threads out of a part of one takes a proof of what that part leaves
  to the statements behind it, in variables and in shared memory.
- Pinned by: `test_a_loop_without_a_place_for_a_barrier_stays_as_it_was`
  (`test/test_cute_idle_threads.py`).

## cute-store-in-a-loop-of-a-length-per-thread

- Area: CuTe backend, a store in a `for` loop whose length differs from
  thread to thread, or in a `while` loop, where several threads of a tile
  store to one element and the value changes from iteration to iteration.
  Also a store or an atomic in a `while` loop where several lanes of one
  thread do so. The pass refuses some of these: an atomic that a `for` loop
  inside the tile runs, and a store that two ordered rounds of such a loop
  may make to one element.
- What is wrong: the program makes the store of all elements once for each
  iteration. The threads run the iterations at their own speed, so a slow
  one can store its first value behind the last value of another.

  ```python
  for i in hl.grid(a.size(0)):
      for c in hl.tile(64, block_size=64):
          for k in hl.grid(lengths[c]):
              a[i, 0] = k
  ```

  `a` has 512 rows, and `lengths` is 3 for the first half of the elements
  and 1 for the second. Each row should end as 2. On a GB300, untuned, 291
  to 465 rows ended as 0 in each of 50 launches. With 3 for all elements
  all rows were right.

  A thread runs a `while` loop to its end for one lane, and then for the
  next one.

  ```python
  for i in hl.grid(8):
      for c in hl.tile(8):
          step = ids[0] * 0
          while step < 2:
              a[i, (c.index + step) % 8] = x[i, c] + 100 * step
              step = step + 1
  ```

  Each element should end as its left neighbour in `x` plus 100. With
  `ids[0] = 0` and int32 `x`, on a GB300, it did with 8 threads and not with
  4, 2 or 1, in 20 of 20 launches each. `hl.atomic_xchg` in place of the
  store is the same. With a `for` loop in place of the `while` loop these
  configs are refused.
- Since: on `main` when the entry was added.
- Why deferred: a barrier in the loop would wait for the threads that have
  left it. A refusal takes kernels that are right, such as one in which a
  single thread runs the loop. The order takes a loop that all threads run
  as often as the longest, each with its store under a condition, which
  changes every such loop. For the lanes of a `while` loop the pass takes
  the loop apart like a branch, and compares its statements once. To pair
  its iterations takes the values that they carry.
- Pinned by: none.

## cute-barrier-pass-keeps-the-addresses-of-one-name

- Area: CuTe backend, `add_thread_barriers`
  (`helion/_compiler/cute/lane_loops/barriers.py`), for a device loop that
  uses two names of one tensor, beside another access of it.
- What is wrong: the pass takes the loop as one statement and keeps the
  addresses of the last name only (`modelled`). Here it sees `x[t]` and not
  the element through `alias`, and puts no barrier ahead of the loop.

  ```python
  alias = x[: x.size(0)]
  for t in hl.tile(old.size(0), block_size=64):
      step, seen = hl.zeros([t], dtype=torch.int32), hl.zeros([t])
      while step < late[t]:
          seen = seen + v[(t.index + step * 4099) % 65536]
          step = step + 1
      old[t] = x[t] + (seen < 0).to(torch.int32)
      for _ in hl.grid(2):
          hl.atomic_add(alias, [t.begin + (t.index - t.begin + 32) % 64], 1)
          hl.atomic_add(x, [t], 1)
  ```

  All tensors have 65536 elements: int32 zeros in `x`, fp32 ones in `v`, and
  in `late` 300 for the first half of each tile and zero for the rest, so
  half of the threads come late. `old` should be zero. On a B200, untuned, up
  to half of it was not in each of 50 launches. With `x` in place of `alias`
  a barrier stands ahead of the loop, and all were right.
- Since: on `main` when the entry was added.
- Why deferred: with the addresses of both names, a kernel in which threads
  wait for one another got a barrier that can hang it. And two names can be
  compared only once both views are placed in their buffer
  (cute-lane-loop-runs-accesses-lane-by-lane).
- Pinned by: none.

## rolled-sweep-interleaves-overlapping-views

- Area: reduction rolling (`ReductionRoller`,
  `helion/_compiler/roll_reduction.py`), every backend that rolls reductions
  (not Pallas), with `reduction_loops` set and overlapping views stored and
  loaded over the reduction dim, or both stored over it. On Triton also a
  coordinate that the host code takes from a tensor the sweep stores to.
- What is wrong: statements share a sweep that runs a chunk at a time,
  and `_effect_may_change_read` proves no store against a load of its own
  sweep. Nothing compares two stores. With `buf` 32 x 80 bf16 on B200 at `block_sizes [4]`,
  `reduction_loops [32]` (CuTe `num_threads [4, 1]`,
  `cute_vector_widths [1, 1]`), the first kernel takes
  `x = buf[:, 1:65]`, `dst = buf[:, :64]`, `buf` ones with
  `buf[:, 1] = 2`.

  ```python
  for tile_m in hl.tile(m):
      dst[tile_m, :] = (-x[tile_m, :].to(torch.float32)).to(dst.dtype)
      out[tile_m] = torch.sum(x[tile_m, :].to(torch.float32), dim=-1)
  ```

  The program gives -62 per row. Triton returns -60 and CuTe 65. The
  second kernel takes `x = buf[:, 15:79]`, `dst = buf[:, 16:80]`, `buf`
  random.

  ```python
  for tile_m in hl.tile(m):
      x_tile = x[tile_m, :]
      dst[tile_m, :] = x_tile
      out[tile_m] = torch.sum(x_tile.to(torch.float32), dim=-1)
  ```

  The program leaves the old `x` in `dst`. Triton leaves 32 elements
  wrong and CuTe 2015 of 2048, with all 32 row sums wrong on both.

  The third kernel stores one row twice, to `a = buf[:, :300]` and
  `b = buf[:, 159:]` of a bf16 `buf` of 33 x 459, with a random `x` of
  33 x 300 (`torch.randn`).

  ```python
  for tile_m in hl.tile(m):
      row = x[tile_m, :]
      a[tile_m, :] = row
      b[tile_m, :] = row
  ```

  The program leaves `x` in all of `b`. At `block_sizes [16]`,
  `reduction_loops [64]` (CuTe `num_threads [4, 1]`, `cute_vector_widths
  [1, 1]`) a later chunk of `a` overwrites an earlier one of `b`: of the
  33 x 141 elements that the two views share, all but five are wrong in
  each of 40 launches on a B200, on Triton and on CuTe.

  Two more kernels reach a later chunk through one tensor, on Triton (H100):

  ```python
  # z = buf.unfold(1, 64, 1), buf: 32 x 65 random integers (fp32)
  for r in hl.tile(z.size(0)):
      z[r, 1, :] = z[r, 0, :] + 1

  # c: 1 x 3 x 64 twos (int64), x: 1 x 64 and q: 1 x 3 x 64 zeros
  i = c[0, 0, c.size(2) - 1]
  for r in hl.tile(x.size(0)):
      c[r, 0, :] = c[r, 0, :] - 1
      q[r, i, :] = x[r, :] + 1
  ```

  At `block_sizes [1]`, `reduction_loops [32]` the first has 62 of 4,096
  elements wrong. In the second the first chunk stores its 32 ones to row 2 of
  `q`, not to row 1, as each chunk loads `i` again. With 8,192 columns the
  default config is wrong in both. CuTe is right with the first and refuses
  the second in chunks.
- Since: on `main` when the entry was added (reproduced at `2058e0628`,
  with the same values; the third kernel at `2360f7d77`, the last two at
  `003ebefee`).
- Why deferred: ending the sweep or refusing to roll needs a per-element
  proof over view offsets and strides, where the binding keys only whether
  two storages, or on CuTe the elements of two views, lie apart. It changes
  which configs roll on every backend and needs lanes and timings. Storages
  alone are too coarse: `i = c[0, 1, 0]` above, and `z[r, 0, :] = z[r, 0, :] + 1`,
  are right at Triton's default config with rows of 2**21 elements, and do
  not compile with the row whole. Nor can the sweep always end ahead of the
  statement that reads `i`. With `row = c[r, 0, :]`, `c[r, 0, :] = row - 1`,
  `q[r, i, :] = row + 1` the second sweep would load `row` again behind the
  store to it, which the roller refuses. With `i = c[0, 1, 0]` that kernel is
  right today, also at 2**21 elements.
- Pinned by: none on a device. The CuTe render of one sweep over views
  shifted like the second kernel's (a load of `x` per element ahead of the
  store of `dst`) is in
  `test/test_cute_dynamic_vector_reduction.py::test_a_roll_restores_no_store_it_accesses_ahead_at_another_address`.

## cute-packet-store-flushes-behind-a-later-access

- Area: CuTe packet stores of a lane body, in a looped reduction with
  `reduction_loops` at a reduction vector width above 1, or in a tile lane.
- What is wrong: the store goes as a packet whose flush runs after the
  V-loop, behind the later access: the flush overwrites a later store of
  the elements, and a reload reads them from before the store. A packet
  store that a later statement of its lane body observes returns to
  per-element stores (`demote_reordered_tile_vec_stores`), with three
  exceptions, in which a restored store would run ahead of an access that
  precedes it, in the lane's next elements
  (`_cute_accesses_ahead_of_site`: the stored tensor or one not proven
  disjoint from it at another address than the store's, another packet
  store of such a tensor at another address, or anything through an
  address that is built on no tensor argument):
  - A roll (`CuteLoopedReductionEmitter.finish_lane_loop_body`) restores
    none of its packet stores once the statements ahead of one of them do
    that: also a store that nothing reaches ahead keeps its packet behind
    its later accesses. Not so behind a load in a `while` loop or a
    branch that, by the walk of the barriers, may read the store: if its
    address is built on a tensor argument, the store leaves its packet, or
    the config is refused (`check_reloaded_stores`).
  - A tile lane keeps the packet of such a store when all that observes
    it is a later access through an address built on no tensor argument
    (a stack tensor's pointer). A later statement that names the stored
    tensor, or one not proven disjoint from it, restores the store
    whatever precedes it.
  - A component packet of a tile lane (`component_group_refusal`), whose
    sibling stores return to per-element stores together, keeps its group
    behind a later load or store through an address built on no tensor
    argument when such an access also stands ahead of its last sibling,
    before the siblings or between them. (An access that names the stored
    tensor, or one not proven disjoint from it, refuses the group wherever
    it stands, and so does a load whose pointer names no tensor at all,
    not in its offsets either.)

  On a B200, a roll at `block_sizes [4]`, `num_threads [4, 1]`,
  `reduction_loops [32]`, `cute_vector_widths [16, 1]`, with
  `static_shapes` and without:

  ```python
  for tile_m in hl.tile(m):
      x_tile = x[tile_m, :].to(torch.float32)
      dst[tile_m, :] = x_tile.to(dst.dtype)
      hl.store(
          dst,
          [tile_m, slice(None)],
          (-x_tile).to(dst.dtype),
          extra_mask=x_tile < 0,
      )
      out[tile_m] = torch.sum(x_tile, dim=-1)
  ```

  The program leaves `abs(x)` in `dst`.
  - `x = buf[:, 1:65]` and `dst = buf[:, :64]` of a random 32 x 80 bf16
    buffer (`x`, whose rows begin 2 bytes into a packet, loads per
    element): 1018 of the 2048 elements end negative, every negative one.
  - `x_tile` read through a stack tensor's pointer
    (`hl.stacktensor_like(template, pointers[0])[tile_m, :]`) to a random
    32 x 64 bf16 tensor, `dst` a tensor of its own: 1025 of the 2048
    elements, every negative one.

  A tile lane at `block_sizes [1024]`, `num_threads [128]`,
  `cute_vector_widths [1, 8]`, `cute_lane_layouts ["blocked", "blocked"]`,
  `static_shapes`, on 2 x 1024 bf16 tensors, with `pointers[0]` the rows
  of a third tensor and `pointers[1]` those of `dst`:

  ```python
  for row, col in hl.tile([rows, columns], block_size=[1, None]):
      first = hl.stacktensor_like(template, pointers[0])
      second = hl.stacktensor_like(template, pointers[1])
      value = x[row.begin, col]
      first[row.begin, col] = value
      dst[row.begin, col] = value
      second[row.begin, col] = -value
      out[row.begin, col] = value
  ```

  The program leaves `-x` in `dst`; all 2048 elements hold `x`.

  Each kernel is right at 1-element vectors (`cute_vector_widths [1, 1]`).
  The component packet's form was not run: its group is decided as on
  `main` for such a lane body.
- Since: on `main` when the entry was added (reproduced at `2058e0628`,
  with the same counts).
- Why deferred: restoring the store is wrong when the accesses ahead reach
  what earlier lane elements stored. Telling the cases apart needs the
  per-element offset proof of `rolled-sweep-interleaves-overlapping-views`
  and, for a pointer, facts that the binding does not hold.
- Pinned by: the renders that keep the packet store behind the later
  access, in `test/test_cute_dynamic_vector_reduction.py`:
  `test_a_roll_restores_no_store_it_accesses_ahead_at_another_address`
  (a roll's shifted views and pointer), the second half of
  `test_a_tile_lane_store_behind_which_a_pointer_is_accessed_stays_per_element`
  (a tile lane's shifted views) and, for a tile lane's pointer ahead of
  the store, the decision in
  `test_a_pointer_alone_restores_a_tile_lane_store_nothing_reaches_ahead`;
  a component packet's, in
  `test/test_cute_component_packets.py::test_group_refusal_accepts_a_whole_group`.

## cute-early-packet-reads-ahead-of-a-store

- Area: CuTe tile loops, and rows that `reduction_loops` rolls, that load a
  packet without a predicate and store to the same memory
  (`pipeline_inner_loads`).
- What is wrong: the first packet of a trip is loaded one trip ahead, before
  the statements of the trip ahead of it run. Nothing asks whether these store
  to the elements it loads, so it holds the values from before the store. (The
  further packets of `cute_pipeline_row_packets` do ask, and a packet with a
  predicate rides only where the kernel never writes its tensor.) At
  `block_sizes [1, 64]`, `num_threads [1, 16]`, `cute_vector_widths [1, 4]`,
  with an fp32 `x` of 8 x 256:

  ```python
  for ty in hl.tile(4, block_size=rows):
      total = hl.zeros([ty])
      for tx in hl.tile(256, block_size=cols):
          v = x[ty, tx]
          total = total + v.sum(1)
          hl.store(
              x,
              [ty.index[:, None], tx.index[None, :] + 64],
              v + 1,
              extra_mask=(tx.index + 64 < 256)[None, :],
          )
      out[ty] = total
  ```

  Each trip should load what the one before it stored. On a B200 all four sums
  are wrong in each of 20 launches, with `static_shapes` and without, also
  where the store goes to a view of `x` that is a second argument.

  The rows of a tensor can overlap as well. With `x = memory.as_strided((4,
  1024), (256, 1))` and `x[ty, tx] = v + 1` as the store, at `block_sizes [4,
  256]`, `num_threads [0, 64]`, three of four sums are wrong in each of 20
  launches: another thread stores what the next packet of a row loads.

  An update in place whose rows are apart, `x[ty, tx] = f(x[ty, tx])`, is right.
- Since: on `main` when the entry was added.
- Why deferred: the pass would have to prove that a store and the next packet
  touch different elements: by their addresses in one row, by the strides
  between rows and by the offsets of views. To wait for every store to the
  tensor instead would take the early loads from updates in place, which work
  today, and only timings can judge that.
- Pinned by: none.

## cute-overlapping-views-left-unordered

- Area: CuTe backend, two accesses, one of them a store, through two names
  of one storage: two views that the host code makes, two arguments that
  share storage (`first` and `first[0, 0]`), a device pointer
  (`hl.stacktensor_like`), or one tensor whose rows overlap
  (`x.as_strided((3, 64), (32, 1))`). A load behind a store inside an `if`
  or `while`, a store behind a load or another store anywhere, and, where
  rows overlap, the load of the next row in a loop of the device.
- What is wrong: `mark_intra_loop_raw_barriers` places no barrier in a
  branch and none ahead of a store, and the thread-barrier pass compares
  subscripts alone. It takes `a[i, c]` and `ahead[i, c]` for one element, so
  the config gets neither a barrier nor a refusal, and a thread can load
  its neighbour's element before that one stores it. (Where `reduction_loops`
  rolls a row that is stored in packets and without a mask, a load behind it
  through another view or argument is refused unless it is proven to miss the
  store: `_cute_reloaded_stores`. With `static_shapes` two arguments count as
  two storages there, and a load through a device pointer is not refused.)

  ```python
  ahead = a[:, 1:]
  for i in hl.grid(8):
      for c in hl.tile(7):
          if x[i, c] > 3:
              a[i, c] = x[i, c]
              out[i, c] = ahead[i, c]
  ```

  CPU render at `block_sizes=[8]`, with and without `static_shapes`; not
  run on a GPU. Without the branch the walk places a barrier, but not where
  the two statements stand the other way round, nor between two stores.

  A store behind a load, through two arguments:

  ```python
  for tile_m, tile_n in hl.tile([m, n]):
      acc = hl.zeros([tile_m, tile_n], dtype=torch.float64)
      for tile_k in hl.tile(k):
          acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
      saved = scale[()]
      first[tile_m, tile_n] = acc
      out[tile_m, tile_n] = acc + saved
  ```

  called with a zero `first` and `scale = first[0, 0]`, with
  `static_shapes=True`. The program adds 0. Each thread loads the scalar
  ahead of its own store, and nothing orders the thread that stores
  `first[0, 0]` behind the other threads' loads. On a GB300 at `main` `e073a804c`, fp64 `[1, 256] @ [256, 256]` at
  `block_sizes=[1, 256, 64]` (one tile of 256 threads, a column each)
  added the product's first element, 3.697, in the worst of 20 calls.
  `[4, 64] @ [64, 256]` at `block_sizes=[4, 256, 64]` matched eager in 20
  calls, which is no guarantee: its code has no more order. The fp16 call
  takes the tcgen05 pipeline, which loads the scalar ahead of its stores,
  and matched in 20 calls.

  Rows of 12 elements that begin 8 apart, `x = torch.ones(68).as_strided((8,
  12), (8, 1))`, doubled one after the other: the threads load a row while
  others still store the one before it. On a GB300, 28 of the 68 elements were
  wrong in each of 200 launches; Triton had all right.

  ```python
  for _ in hl.tile(1, block_size=1):
      for i, j in hl.tile([8, 12], block_size=[1, 16]):
          x[i, j] = x[i, j] * 2
  ```
- Since: on `main` when the entry was added.
- Why deferred: a barrier hangs where threads take the branch differently,
  and a refusal takes kernels that are right, such as one that uses
  `a[:, :4]` and `a[:, 4:]`. The walk, the thread barriers and the lane
  loops would have to compare where two views lie in the storage.
- Pinned by: none.

## cute-serial-scan-copy-depends-on-an-inner-lane

- Area: CuTe serial scans in place on a tile with lane loops on two axes.
- What is wrong: A scan along the outer lane loop can be refused even for
  one 8 x 16 tile. With static shapes, `block_sizes=[8, 16]` and
  `num_threads=[2, 4]` this should write the column sums up to each row.
  A CPU render raises `BackendUnsupported` because the copy of `x` would
  repeat after a store in the next iteration of `lane_0`.

  ```python
  for r, c in hl.tile(x.shape):
      x[r, c] = hl.cumsum(x[r, c], dim=0)
  ```

  The same refusal occurs for this pair of scans with either value
  of the constexpr `masked`, even for four disjoint arguments.

  ```python
  for r, c in hl.tile(x.shape):
      x[r, c] = hl.cumsum(x[r, c], dim=0)
      y[r, c] = hl.cumsum(y[r, c], dim=1)
      if masked:
          out[r, c] = hl.load(z, [r, c], extra_mask=c.index % 2 == 0) + 1
      else:
          out[r, c] = z[r, c] + 1
  ```
- Since: Reproduced on `main` at `e94ac7183`.
- Why deferred: The copy must precede the outer row loop but needs the
  column coordinate defined inside it. Interchanging the loops puts a
  second scan along the columns in the same position. Supporting both
  needs storage for all the columns a thread owns or separate loop nests
  with the reads and writes between them ordered, including a shifted
  view of `z` passed as `out`. The placement pass emits each loop once.
- Pinned by: none.

## cute-ranked-row-beside-a-store-through-another-name

- Area: CuTe backend, a sort, a top-k or the serial fallback of a scan of a
  row, in a loop that stores to the row's memory through another name: a view
  that the host code makes, a tensor that it picks (`y = x if first > 0 else
  z`), `y = torch.from_dlpack(x)` as a second argument, or another row of an
  argument whose rows overlap.
- What is wrong: these lowerings read their row again for each element, or
  copy it once if the loop stores to it. A serial scan can order a
  copy against a later store through another argument in a single lane
  loop, or finish an independent earlier store in a separate pass.
  Outside those cases the thread barriers compare subscripts alone, so
  nothing orders the read and the store of another thread through another
  view. At `block_sizes=[1]`, `num_threads=[1, 8]`
  each row of `out` should hold the sorted row of `right`, and 5 of the 32
  elements differ, or 25 if the threads run in the opposite order:

  ```python
  right, below = x[:, 16:], x[1:, 8:]
  for row in hl.tile(4):  # x is 8 x 32
      value, _ = torch.sort(right[row + 1, 8:], dim=-1)
      below[row, 12:20] = 0
      out[row, :] = value
  ```

  A tensor that the host code picks and the DLPack pair are two memories to
  the trace, and the row is not even copied. With
  `y = torch.from_dlpack(x)`, `y[row, column], _ =
  torch.sort(x[row, column], dim=-1)` in nested tile loops has 8,058 of 8,192
  elements wrong on a B200 at `block_sizes=[1, 64]`, `num_threads=[1, 1]`.
  Nor is a row whose elements another row of the same argument holds: with
  symbolic strides the proof takes two rows for apart. With
  `x = torch.arange(1.0, 25.0).unfold(0, 16, 8)` this returns zeros on one
  thread, not 9 to 16:

  ```python
  for row in hl.tile(1):
      loaded = x[row, 8:]
      x[row + 1, :8] = 0  # the same eight elements
      out[row, :], _ = torch.sort(loaded, dim=-1)
  ```

  The first and the last were run in the CPU thread model
  (`helion/_testing/cute_thread_model.py`). A plain load in place of the sort
  has no barrier in the first case either
  (`cute-overlapping-views-left-unordered`).
- Since: on `main` when the entry was added.
- Why deferred: The binding records which storages overlap, but a pair of
  arguments has no guarded relative offset. Treating all such accesses as
  conflicts can refuse working kernels, such as a sort into `a[:, 4:]`
  from `a[:, :4]`. Ordering them across branches and reduction passes needs
  storage coordinates in the barrier and placement proofs. A symbolic row
  stride can describe either a padded tensor or overlapping rows.
- Pinned by: none.

## cute-static-shapes-leave-overlapping-arguments-unordered

- Area: CuTe barrier walk for tensor arguments that share storage, with
  `static_shapes=True` or with FakeTensor arguments of an outer trace,
  within a tile body and from one root loop to the next.
- What is wrong: `mark_intra_loop_raw_barriers` relates accesses by
  `_storage_id`, and each argument gets its own fake storage unless the
  backend sets `orders_overlapping_inputs`, which CuTe does not. This
  walk places no `cute.arch.sync_threads()` between a store and a load
  through the other argument. A serial scan has its own check below.
  The first repro should return the negated `x` reversed.
  On a B200, 384 to 512 of 1024 elements were wrong in each of 20
  launches.

  ```python
  @helion.kernel(
      backend="cute",
      static_shapes=True,
      config=helion.Config(block_sizes=[1024], num_threads=[1024]),
  )
  def negate_then_read_reversed(x, alias):
      n = x.size(0)
      out = torch.empty_like(x)
      for tile in hl.tile(n):
          x[tile] = -x[tile]
          out[tile] = alias[(n - 1) - tile.index]
      return out

  x = torch.randn(1024, device="cuda")
  out = negate_then_read_reversed(x, x)
  ```

  The second, with one 32 x 64 bf16 tensor as `x` and `dst` at `block_sizes
  [4]`, `num_threads [4, 1]`, `reduction_loops [32]`, `cute_vector_widths [16,
  1]`, returns all 32 row
  sums from before the store.

  ```python
  for tile_m in hl.tile(m):
      dst[tile_m, :] = (-x[tile_m, :].to(torch.float32)).to(dst.dtype)
      out[tile_m] = torch.sum(x[tile_m, :].to(torch.float32), dim=-1)
  ```

  A serial scan can use the binding's storage facts to order a copy
  before a later store through another argument, or give a leading
  store its own pass and barrier. Where it cannot place the copy or
  separate the store, it can still read back stored elements on one
  thread too. A sort and a top-k have the same problem
  (`cute-ranked-row-beside-a-store-through-another-name`).

  Both are right with real tensors without `static_shapes`. The outer
  trace case was rendered on CPU and not run on a device.

  Two root loops that share a launch are ordered no better than one tile
  body. A root loop that stores through `scratch` ahead of a GEMM over `a`:

  ```python
  for tile_r, tile_c in hl.tile([m, k]):
      scratch[tile_r, tile_c] = scratch[tile_r, tile_c] * 0
  for tile_m, tile_n in hl.tile([m, n]):
      acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
      for tile_k in hl.tile(k):
          acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
      out[tile_m, tile_n] = acc.to(out.dtype)
  ```

  called as `gemm(a, a, b)` with bf16 `a` of [777, 555] and `b` of
  [555, 520] (the operand is read in place: `stage_aligned_operands`
  copies no operand beside an argument that may share its storage). The
  program returns zeros, and so does the kernel at its default config,
  which launches each loop on its own (`cute_loop_configs`): in each of 7
  calls on a GB300, and of 7 with `a.view_as(a)` as `scratch`. With a
  config of one launch, as the reference config of a search is, it
  returned max |out| 18.0 to 23.6 and 17.1 to 22.8: no barrier stands
  between the first loop's stores and the GEMM's loads through the other
  name. It returned zeros in each of 5 calls without `static_shapes`.
  With the first loop storing through `a` itself the kernel is refused
  when it is bound under `static_shapes` (no `pid_type` is left: the
  barrier between the loops needs a persistent kernel).
- Since: on `main` when the entry was added (reproduced at `2058e0628`,
  with the same counts).
- Why deferred: setting `orders_overlapping_inputs` for CuTe changes the
  cache keys, bindings, packets and lane loops of every kernel given
  overlapping arguments. Five CuTe CPU lane tests fail with it and the GPU
  lanes were not run. Outer FakeTensors have no addresses to partition.
- Pinned by: none.

## sequence-trace-timer-reads-low

- Area: autotuner trace timer behind a sequence's work
  (`_kernel_trace_samples` with `work_events`), `flush` prelude regime,
  CuTe candidates and `kernel` regime final windows on any backend. Not
  behind a sequence that runs from a CUDA graph
  (`KernelSequence(replayed=True)`), whose windows read replays between
  CUDA events (`benchmarking._sequence_batches`).
- What is wrong: a call is read from the start of the work's last kernel
  plus `D`, that kernel's median duration in the five closing runs. On a
  device the first calls of a window run that kernel faster, so they read
  low and can lower the window's median or leave it at zero or less,
  which is no reading. In the synthetic repro every candidate ends 40 us
  past its work, and the four readings are 0.040, 0.040, 0.030 and -0.001
  ms.

  ```python
  import statistics
  from helion.autotuner import benchmarking as b

  def reading(early, short):
      # 100 x [flush, marker, work, candidate], then 5 x [flush, marker, work];
      # the work runs `short` ns shorter in the first `early` calls
      events, t = [], 0

      def emit(name, gap, ns):
          nonlocal t
          t += gap
          events.append(b._TraceEvent(name, t, t + ns))
          t += ns

      for call in range(100):
          emit("flush", 5_000, 50_000)
          emit(b._TRACE_MARKER, 5_000, 1_000)
          emit("work", 5_000, 1_000_000 - (short if call < early else 0))
          emit("candidate", 2_000, 38_000)  # ends 40 us past the work
      for _ in range(5):
          emit("flush", 5_000, 50_000)
          emit(b._TRACE_MARKER, 5_000, 1_000)
          emit("work", 5_000, 1_000_000)
      samples = b._kernel_trace_samples(
          events, 100, 1, work_events=1, alone_runs=5
      )
      return statistics.median(ms for _start, ms in samples)

  reading(0, 0)        # 0.040
  reading(40, 10_000)  # 0.040
  reading(60, 10_000)  # 0.030
  reading(60, 41_000)  # -0.001
  ```

  On a B200, one quick CuTe search of `sum_sum_sum_db49054473fe` logged
  34 windows without a reading. Windows behind its 363 us kernel read
  0.81 of the expected value at the median.
- Since: "[autotuner] Time sequence kernels with launch gaps; prefer
  releasing configs" (#4932), which made the reading. Until #5108 a
  window with one call at zero or less had no reading either; that part
  is fixed. On `main` at `a5e89668b`.
- Why deferred: every remedy changes what each window costs or reads. A
  warmup that covers the drift is tens to hundreds of launches per window,
  and the other forms lengthen windows or stop charging a dependent
  launch. Choosing again takes cold full searches on a device.
- Pinned by: the low reading and the window without one, in
  `test/test_benchmark_prelude.py::test_a_traced_window_behind_a_sequence_reads_from_the_end_of_its_work`
  (closing runs that read the work's last kernel 2 and 5 us longer than
  the calls do read a plain launch of 8 us at 6 and 3 us; 12 us longer,
  with every call at -4 us, is no reading: "zero or less").

## torch-compile-keeps-the-first-outcome-of-a-host-decision

- Area: Dynamo's capture of a kernel call with dynamic inputs, on every
  backend that captures the Helion higher-order operator and with every
  graph backend. The kernel's host code runs in the bind of the capture
  (`Kernel._bind_isolated`), where a comparison of sizes is taken at the
  hints and recorded in Helion's ShapeEnv alone; `infer_output_spec` in
  `helion/_compiler/_dynamo/variables.py` gives the caller no guard for
  it. One form is narrower. A call with a tensor-bearing container
  fixes the sizes that its compound results read
  (`_guard_unfaithful_results`): a capture whose result reads the decided
  size compiles once per size, with the right sizes and numbers in its
  results, and a capture on a constant arm leaves no guard (third case
  below). And one form is outside this gap: a comparison of host code
  on a size that a capture rebuilt for another kernel's result (its
  `m // 2` rows), with sizes, strides and numbers of the arguments,
  none of them data-dependent. It is a guard of the caller, and fixes
  the size as well where the Inductor lowering's placeholder would
  decide otherwise (`_decided_against_placeholders`). Over
  data-dependent rows of another kernel's result the decision keeps its
  outcome like any other.
- What is wrong: host code that decides on an input size (the builtin
  `min` or `max` of a size, a comparison or an `int()` of a size in a
  helper that the kernel calls) decides at the sizes of the captured
  call. The caller gets the result of that outcome and no guard, so a
  later call with the other outcome reuses the graph. Compile
  `lambda x: call(x)` with `torch.compile(dynamic=True, fullgraph=True)`,
  where `call` runs this kernel as `out, count = head(x)` and returns
  `out + count`.

  ```python
  @helion.kernel(static_shapes=False, autotune_effort="none")
  def head(x):
      out = torch.empty_like(x)
      for t in hl.tile(x.size()):
          out[t] = x[t] + 1
      return out, min(x.size(0), 5) + 1
  ```

  For a tensor of `n` zeros the first element should be `min(n, 5) + 2`.
  On a B200 with Triton and PyTorch 2.17, each case in a process of its
  own:
  - The eager graph backend, lengths 3 and then 7: 5 and then 9, in one
    compile. The second call should return 7: capture took
    `x.size(0) + 1` for the count. Lengths 7 and then 3: 7 twice, where
    capture took the constant 6.
  - Inductor, lengths 7 and then 3: 7 twice. With lengths 3 and then 7
    the first call is refused ("Helion kernel trace or compile
    environment differed between Dynamo capture and Inductor lowering"):
    the lowering binds the placeholder 64 for a dynamic size and decides
    the other way there.
  - The same kernel body over `items[0]`, called as `head_of([x])`,
    lengths 3, 7 and then 4: 5, 7 and 7 in two compiles, with both
    graph backends. Length 3 fixes the size that the count reads;
    length 7 takes the constant, which no guard follows, and length 4
    reuses that graph.
  - Rows that the caller's ShapeEnv does not back,
    `torch._dynamo.decorators.mark_unbacked(x, 0)` before the call or
    `head(x[x >= 0])`: length 3 returns 7 at the first call with the
    eager and aot_eager graph backends. The bind decides on such a size
    at a made-up value. Inductor refuses as above.
- Since: on `main` when the entry was added. At `161507efc` the cases
  give the same values, with two differences. `head(x[x >= 0])` fails
  there (`NameError: name 'u0' is not defined` with the eager graph
  backend); the `mark_unbacked` form returns 7 for length 3 there too.
  And a compound result was the value of the first call there, under no
  guard, where it is rebuilt over the caller's sizes now: the eager
  graph backend with lengths 3 and then 7 returned 5 twice. That value
  hid this gap where the correct value of a later call happened to
  equal it. Four such pairs of calls, right at `161507efc` and wrong
  at the second call now, with the count the kernel returns. With both
  graph backends: `min(x.size(0), x.size(1)) + 1` for shapes (3, 7) and
  then (7, 3) returns 8 for 4, and `max(x.size(0) // 2, 4)` for lengths
  9 and then 6 returns 3 for 4. With the eager graph backend, where
  Inductor refuses the first call at both commits:
  `min(x.size(0), 5) + 1` for lengths 5 and then 7 returns 8 for 6, and
  that count of `x[1:]`, a size that is compound in the caller, for
  lengths 6 and then 8 returns 8 for 6. Two forms that failed at the
  first call at `161507efc` compile now with the eager graph backend
  and keep an outcome in the same way; Inductor refuses their first
  call as above. A kernel that returns `min(x.size(0), 16)`, called on
  `x[1:]` (`Unexpected type in sourceless builder` there), returns 8,
  24 and 10 for lengths 9, 25 and 11, the second for 16. A kernel that
  returns `min(x.size(0), cap) + 1`, called with `cap=x.size(1)`
  (`unsupported argument type: SymInt` there), returns 9, 25 and 9 for
  shapes (8, 16), (24, 16) and (8, 16), the second for 17.
- Why deferred: the decision has to become a guard of the caller, by
  replaying the comparisons that Helion's ShapeEnv recorded on the
  caller's sizes (the guard of an equality that held names a symbol
  that the bind replaced, which no input size carries afterwards), and
  the Inductor lowering, which binds a placeholder for each dynamic
  size, has to take the same decision. Fixing each decided size instead
  was tried: a kernel that only bounds a loop with `min(n, 64)`, which
  compiles once today and is right below the cap, then compiles once
  per size, and `fullgraph=True` fails at Dynamo's recompile limit on
  the ninth.
  Fixing the sizes that a compound result reads beside a decision was
  tried too: the later capture that its guard brings about can decide
  otherwise than the lowering's placeholder, and Inductor then refuses
  a call that reused the first graph before (`max(x.size(0) // 2, 4)`
  at 6 rows after 9). Lowering at the sizes of
  the captured call allocates example tensors as large as the inputs,
  and a later call on the other side of the decision then runs code
  that was generated for the first one. A decision on a data-dependent
  size has no guard to become: refusing each one also refuses the loop
  bound `min(n, 4096)` over such rows, which is right today with the
  eager and aot_eager graph backends.
- Pinned by: none for a decision that no guard follows. The container
  form whose result reads the decided size is in
  `test_container_call_fixes_sizes_of_compound_results`, a decision
  that only bounds a loop, which compiles once, in
  `test_dynamic_shapes_host_code_on_another_kernels_rows`, and the
  guarded decision on another kernel's rows, with the loop bound over
  data-dependent rows that keeps its outcome, in
  `test_dynamic_shapes_host_decision_on_rebuilt_rows_is_guarded`, all in
  `test/test_torch_compile.py`.

## torch-compile-makes-up-the-size-of-a-result-over-data-dependent-rows

- Area: `infer_output_spec` in `helion/_compiler/_dynamo/variables.py`
  (`_remap_or_resolve`), on PyTorch 2.15 and later with the eager and
  aot_eager graph backends: the size of a result tensor that reads a
  data-dependent size of the caller through a remainder of floats that
  may have lost a trunc (`_float_remainder`). That is every remainder
  of floats except one under `round`, or under a floor with a positive
  divisor. One under `math.ceil` counts, also where the kernel wrote no
  trunc. Inductor refuses the call ("trace or compile environment
  differed").
- What is wrong: SymPy drops a trunc around such a remainder without a
  trace, so capture cannot tell whether the expression still has the
  kernel's value. It does not rebuild the size over the caller's sizes,
  and no guard fixes a data-dependent size. The graph gets the size at
  a made-up value of the data-dependent size. The kernel computes the
  right tensor when it runs, and a caller that reads the tensor's size
  gets the made-up number.

  ```python
  def bucket_rows(rows):
      return math.trunc(rows / 2 % 2.0) + 2

  @helion.kernel(static_shapes=False, autotune_effort="none")
  def bucket(x):
      out = x.new_zeros([bucket_rows(x.size(0))])
      for t in hl.tile(out.size(0)):
          out[t] = out[t] + 1
      return out

  def sized(x):
      y = bucket(x[x >= 0])
      return y, y.size(0)

  with torch._dynamo.config.patch(capture_dynamic_output_shape_ops=True):
      compiled = torch.compile(
          sized, dynamic=True, fullgraph=True, backend="eager"
      )
      print([compiled(torch.arange(float(n), device="cuda"))[1] for n in (6, 7, 8)])
  ```

  On a B200 with Triton and PyTorch 2.17 this prints `[2, 2, 2]`. The
  tensors have 3, 3 and 2 ones, which is right, so the first two sizes
  should be 3. With `math.ceil` in place of `math.trunc` the tensors
  have 3, 4 and 2 ones and the sizes are `[2, 2, 2]` as well. The
  aot_eager graph backend and PyTorch 2.15.0 give the same.
- Since: on `main` when the entry was added: `161507efc` prints the
  same for both, also on PyTorch 2.14.1, where this code prints
  `[3, 3, 2]`, and `[3, 4, 2]` with `math.ceil`: a trunc stays in the
  expression there, and capture rebuilds the size.
- Why deferred: a trunc is lost in SymPy before capture sees the
  expression (torch's `Mod` and `PythonMod` claim an integer for float
  operands). What is left has another value wherever the remainder is
  not whole, and does not say whether a trunc was there:
  `math.ceil(math.trunc(r))` and `math.ceil(r)` leave the same
  expression. A fix outside torch needs a symbol of the caller for
  the size that the graph defines from the result tensor, which capture
  does not have for a kernel's result: it refuses a kernel whose own
  result size is data-dependent for that reason. Refusing this call too
  would refuse the programs that use only the tensor, which are right.
- Pinned by: none.

## torch-compile-loses-the-leaves-of-container-arguments

- Area: using a runtime-selected return alias inside a compiled function
  with a tensor container argument, reproduced with Triton and `aot_eager`.
- What is wrong: the kernel's write now survives a discarded result and
  omitted tensor defaults are graph operands. A later in-place PyTorch
  operation through the result can still lose its write. With
  `_existing_runtime_result` from
  `test/test_stack_tensor_store_call.py`, call the following function on
  `torch.zeros(4)` and `torch.arange(4.0)`.

  ```python
  def change(out, src):
      r = _existing_runtime_result((out,), src)["value"]
      r.fill_(9)
      return out.clone(), r is out
  ```

  Eager returns four nines and True. Under
  `torch.compile(change, backend="aot_eager", fullgraph=True)` the Triton
  CPU interpreter returns [1, 2, 3, 4] and False. At offset one the kernel
  returns an independent tensor, so substituting `out` unconditionally
  would publish a write to the wrong object.
- Since: the missing identity and later write reproduce at `8a9046071`,
  where even the kernel's own write could disappear and leave four zeros.
- Why deferred: both Dynamo's identity checks and AOT's handling of later
  mutations need a proven runtime choice of alias, including the caller's
  storage metadata. Preserving the actual result at execution time alone
  cannot restore a write the graph has already removed.
- Pinned by: none for `fill_` or in-graph identity. In
  `test/test_stack_tensor_store_call.py`,
  `test_runtime_selected_output_preserves_identity_and_writes` covers the
  returned object outside the graph and
  `test_selected_result_and_its_owner_both_see_later_writes` covers
  subsequent Helion writes.

## mean-and-var-beside-a-padded-factory-tensor-divide-by-its-padded-size

- Area: Triton and TileIR full slices pinned to a static factory's padded width.
  Also Triton reductions over partial tile axes merged by a view.
  The built-in Triton and TileIR backends restore the logical dimension for a
  static width in a single top-level grid with a mean, variance or
  standard deviation when `factory_extent_calls` in
  `helion/_compiler/factory_extents.py` admits the operations and shapes.
  This covers `examples/rms_norm.py`'s `rms_norm_bwd`. The remaining
  cases include dynamic widths, multiple grids, explicit ranges,
  matmuls, unrecognized calls, multiple static axes larger than one in
  a device value or across a call's outputs, and device size queries
  (including `getattr` and `len`). Gluon retains its previous layout.
  Metal and FlyDSL were not tested. Pallas does not pad factories.
  CuTe uses its own serial row rule and rejected the single-loop mean
  and variance below without the range on B200 (reduction nested in a
  different lane owner).
- What is wrong: for static float32 inputs `x` of 64 by 96 ones and `w`
  of 96 zeros, `block_sizes=[8]`, the following returns 0.75 on B200.

  ```python
  out = torch.empty_like(x)
  for mb in hl.tile(x.size(0)):
      acc = w.new_zeros(96)
      values = x[mb, :]
      out[mb, :] = (
          values * values.mean(-1)[:, None] + acc[None, :]
          + w[hl.arange(96)][None, :]
      )
  ```

  The mean divides by 128. Without the last term it divides by 96
  and the result is 1. With a dynamic width, `acc = x.new_zeros(96)`
  and no range, the result is 0.75 for the same data. A variance over
  the padded dimension can also include padding in its squared deviations.

  A merged axis can also lose the live extent. On Triton's interpreter
  at `18fd45b6e`, take `x = torch.arange(6.).reshape(2, 3)` and
  `for i, j in hl.tile(x.shape, block_size=[4, 4])`. The mean of
  `(x[i, j] * (hl.arange(j.block_size) + 1)).view(-1)` divides the
  correct sum 34 by 16 instead of 6. This still happens with the
  reference fix, which gives 34/6 in reference mode.

  On zeros of shape (2, 6) with a column tile `t` of width 4, take
  `a = x[:, t].flatten()` and use only its shape. On the final tile,
  `torch.ones(a.shape).reshape(2, -1).sum(-1).sum()` gives 8 in
  Triton's interpreter and 4 in reference mode. This also reproduces
  on `baed2c77d`. The generated reshape can recover the tile mask in
  other contexts, including `test_folded_shape_reuse_matches_triton`,
  where the kernel also consumes the values of `a`.
- Since: reproduced without a range on `main` at `4c10a917f`.
- Why deferred: an unconditional join breaks existing programs and saved
  configs, such as `reduction_loops=[None]` rejected with "expected 0,
  got 1". A general fix needs per-axis logical sizes through shape
  queries, helper calls, indexing and views. In a merged axis a
  corrected divisor also needs a mask on the reshaped numerator,
  including after arithmetic that changes the padding. See
  `padded-static-extent-typed-as-its-lane-count`.
- Pinned by: `test_reshape_folds_two_partial_axes` and
  `test_folded_pointwise_over_two_tiles_matches_triton` check live means
  in reference mode. The range and repeated-axis config tests and the derived
  shape test in `test/test_reductions.py` protect the working cases.
  `test_row_statistics_beside_a_padded_factory` and the RMSNorm backward
  test in `test/test_examples.py` cover the corrected statistics.

## fp8-conversions-before-triton-3-9

- Area: Triton 3.7 and 3.8 FP8 conversions below CUDA capability 9.0.
- What is wrong: These releases truncate fp32 to fp16 before rounding
  to FP8. At capability 8.9, `1.125 + 2**-20` lands on a tie and
  converts to `float8_e5m2` 1.0 instead of eager's 1.25. Below 8.9 the
  emulated fp16 to e5m2 conversion rounds ties away from zero. Here
  fp16 1.125 becomes 1.25 instead of 1.0.

  ```
  out[tile] = torch.full_like(x[tile], math.floor(scale))  # scale = -17.9
  ```

  This e5m2 fill gave -20 instead of -16 in CI on A10G with PyTorch
  2.13.0 and Triton 3.7.1. The first issue also affects conversions
  through fp32 to `float8_e4m3fn`. Triton 3.9 matches eager.
- Since: on `main` when the entry was added.
- Why deferred: Correct rounding for these older releases needs a
  separate lowering and validation on GPUs below capability 9.0.
- Pinned by: `test/test_triton_narrow_floats.py`: where
  `_triton_rounds_fp8e5_ties_to_even()` finds the second defect,
  `test_a_16_bit_quotient_that_fills_an_fp8_tile_equals_eager` expects its
  `float8_e5m2` fill to be 1.25 and
  `test_a_rounding_that_fills_an_fp8_tile_equals_eager` expects -20 for its
  tie (-18). No test pins the first.

## interrupt-inside-process-start-leaves-the-child-untracked

- Area: autotuner, every fork-method `multiprocessing.Process.start` from
  the main thread (`process_utils.start_without_collection`), on every
  backend.
- What is wrong: an interrupt that arrives during the fork is raised in
  the parent as `os.fork` returns inside CPython's `Popen._launch`,
  before the pid is stored. The child runs untracked, so pool cleanup
  cannot signal or reap it, and four pipe descriptors stay open. Measured
  with an `os.fork` that raises `KeyboardInterrupt` after forking, when
  the render pool still forked its own workers, a render worker still ran
  12 s after `RenderAhead.close`. With a `SupervisedWorker` no render
  worker is left, but one zombie supervisor is. A direct Linux precompile
  waits for the parent to accept its pidfd before running the compiler.
  An interrupted start closes that connection, so the child exits without
  compiling, but the zombie and four descriptors can still remain.
- Since: on `main` when the entry was added.
- Why deferred: no code after the fork can close the window. The fix
  forks from another thread, which redesigns the launch of every worker
  from a process with CUDA initialized. A narrower change that swaps the
  signal handlers around the start is untried.
- Pinned by: none.

## cute-exchange-grid-progress-rests-on-dispatch-order

- Area: the CuTe `cute_mma_dag` tensor-memory region renderer's exchange
  grids, `cute_mma_dag_split="fixup"` and `"pair"` over more than one N
  tile (`cute_mma_dag_cluster > 1`): a full-slice GEMM with a row
  reduction along the split axis (matmul + layernorm).
- What is wrong: the launch is an ordinary one, and its forward progress
  rests on an order of dispatch that CUDA does not document. The CTAs of
  a row tile (its N tiles; under the pair split each with its cluster
  peer) store their partials of an exchange round in the launcher's
  workspace, as records that carry the launch's tag, and every thread
  reads the records of its row again until each of them carries that
  tag (`emit_fixup_exchange`, `ld_relaxed_gpu_b64`): a CTA spins until
  every CTA of its row tile has stored. (On `main` the CTAs added an
  arrival to a counter of the row tile and thread 0 spun until all had
  arrived; the wait is for the same peers.) A
  spinning CTA keeps its SM. Where CUDA starts a launch's CTAs in the
  order of their block index, at most one row tile is partly resident at
  any time and its CTAs are fewer than the SMs, so another CTA always
  runs and the grid ends. Under an order that starts some CTAs of many
  row tiles and the last CTA of none, every resident CTA waits for one
  without an SM and the launch does not end. The launcher checks what a
  host can (`cooperative_residency.require_waiting_grid_residency`: a
  regular stream of the current context with the device's full SM
  allocation, and one SM per CTA that waits for another); that is
  necessary and not sufficient. Nor does the check see other launches:
  fixup grids on several streams at once, each with a partly resident
  row tile, can together hold every SM with CTAs whose peers no SM is
  left for, under any order of dispatch. No launch has been seen to
  hang: the grids' GPU tests and benchmarks ran on a GB300 at 4, 8 and
  16 N tiles, and fixup grids of a GEMM that centers its rows, launched
  from several streams at once (24 and 48 streams with one grid of 8192
  CTAs each at a time, 60 rounds; 16 and 48 streams with grids of 1024
  CTAs, 200 rounds), all returned on its 152 SMs. Those runs show no
  more about the order of dispatch than that, and no reproducer is
  known.
- Since: the fixup grid was on `main` when the entry was added, without
  the launcher's check: there a launch on a green-context stream, or on
  a device with fewer SMs than the CTAs that wait for each other, could
  hang as well.
- Why deferred: a protocol that is safe under any order hands out the
  work by arrival (a CTA takes a ticket and runs that ticket's tile)
  instead of by block index: a ticket base per launch in the workspace,
  adjacent tickets for the two CTAs of a pair, and every coordinate of
  the grid's emitter read from the ticket. (The ticket a CTA draws today,
  `emit_fixup_ticket`, names the launch its records belong to and no
  tile.) That is a redesign of the
  grid, it changes the code and the timing of every kernel on it, and it
  can be judged only by runs on a device. A cooperative launch sized to
  the grid would refuse the grids of more CTAs than are resident at
  once, which run today. Launches that hold each other's SMs are beyond
  the tickets as well: they take that cooperative launch, or an exchange
  in which a resident CTA gives up its place before its peers arrive
  (the accumulator lives in the CTA's tensor memory until the row sums
  are known), which is another design of the split.
- Pinned by: `test_cute_mma_dag_tcgen05.py::test_an_exchange_grid_is_refused_where_its_ctas_cannot_be_resident`
  (the launcher's check).

## triton-fixed-tile-block-not-a-power-of-two

- Area: Triton and backends sharing its range lowering (TileIR, Gluon),
  for a tile loop with a fixed block size that is not a power of two.
- What is wrong: such a kernel does not compile. The tile index renders
  as `tl.arange(0, _BLOCK_SIZE_k)` with `_BLOCK_SIZE_k = tl.constexpr(3)`
  (`TritonBackend.arange_expr`), which Triton refuses.

  ```python
  @helion.kernel(autotune_effort="none")
  def add_one(x):
      out = torch.empty_like(x)
      for tile in hl.tile(x.size(0), block_size=3):
          out[tile] = x[tile] + 1
      return out

  add_one(torch.randn(12, device="cuda"))
  ```

  This kernel fails on a B200 with
  `CompilationError: arange's range must be a power of 2`. At #5409,
  `hl.tile([m, n], block_size=[1, 3])` and paged attention at 24/8 heads with
  `block_sizes=[1, 1, 1]` also failed. Since #5662,
  `examples/paged_attention.py` splits each query group using its largest
  power-of-two divisor (the lowest set bit).
  The CuTe backend accepts such a tile.
- Since: on `main` when the entry was added.
- Why deferred: the index would have to run over the next power of two
  with a mask of the lanes past the block size. Every access, reduction,
  view and dot over the tile must then carry that mask.
- Pinned by: none for arbitrary fixed tiles. The example workaround is
  covered by `test_paged_attention_split_head_groups` in
  `test/test_examples.py`.

## xpu-bound-kernel-reuses-another-models-dot-minimum

- Area: bound kernel reuse on XPU for input tensor subclasses that report
  an XPU device different from their storage device, behind another
  device-bearing argument.
- What is wrong: the key avoids running a custom device getter, so a
  second call can reuse the first model's minimum dot tile. Take a static
  matmul with a leading `torch.empty(256)` and two (256, 256) float16
  `_make_wrapper_subclass` operands on CPU. Their `device` property and
  `__torch_dispatch__` report `torch.device("xpu", index)`. Bound with
  index 0 and then index 1, the second binding keeps an 8-row minimum
  where a fresh binding takes 16. This was reproduced on CPU with the
  simulated Intel compiler, with no kernel launched.
- Since: the same 8 versus 16 result reproduced on `648e44022`.
- Why deferred: reading the reported device for a key can run arbitrary
  code. Correct reuse must record and replay the trace's device reads.
  Disabling reuse for all wrapped operands would affect subclasses that
  compile today.
- Pinned by: none for a wrapper reporting a different device.
  `test_xpu_tensor_subclass_keys_do_not_invoke_device_overrides`
  covers the physical device and the no-callback requirement.

## tileir-scan-of-a-matrix-product

- Area: TileIR on B200, a scan of a matrix product in one device program.
- What is wrong: the scan returns wrong partial sums. Run the kernel
  below on two 64 by 32 FP32 tensors of integers from -2 through 2, with
  seed 20.

  ```python
  @helion.kernel(config=helion.Config(block_sizes=[32]))
  def product_then_scan(a, b):
      out = a.new_empty([a.size(0), b.size(0)])
      for row in hl.tile(a.size(0)):
          out[row, :] = hl.cumsum(a[row, :] @ b[:, :].T, 1, reverse=True)
      return out
  ```

  On B200, 4004 of the 4096 values differed from
  `(a @ b.T).flip(1).cumsum(1).flip(1)`, with maximum absolute error 217.
  All values are exactly representable. The product alone and the scan of
  a stored product both matched. The generated backward of a single-loop
  matrix product now materializes such products in PyTorch.
- Since: reproduced on main at `148b6d980` with the CI compiler
  (Triton-to-tile-IR `817190b130`) and PyTorch 2.13.0. The underlying
  `tl.dot` followed by `tl.associative_scan` also failed in the forward
  direction, and on FP16 and BF16 operands in reverse.
- Why deferred: it needs a way to split dependent operations across
  launches or a fix in the TileIR compiler. Reversing the product
  orientation only changes which tile sizes fail. Forcing IEEE FP32
  products slowed a 128 by 128 by 128 tile from 24 to 1580 microseconds
  over 65536 rows.
- Pinned by: none for hand-written kernels. The generated backward
  workaround is covered by `test_cumsum_before_square_matmul` and
  `test_tileir_scans_of_both_matmul_inputs` in `test/test_autodiff.py`.

## cute-cross-thread-reduction-under-a-per-thread-branch

- Area: CuTe backend, a cross-thread reduction (warp shuffles or the
  shared-memory two-stage combine), a scan over several warps, an
  exchange through shared memory (`hl.split`) or an atomic with one update
  for the whole tile inside an `if` or `while` that threads take
  differently, at every pid type. The warp shuffles and the atomic also
  inside a `for` loop that threads run a different number of times.
- What is wrong: the `if` becomes a per-thread branch with the combine
  inside, so only threads whose element takes the branch reach it. The
  shuffles name lanes that skip them, and the barriers wait for threads
  that never arrive.

  ```python
  out = x.new_zeros([8, 2])
  for row in hl.tile(x.size(0)):
      if row.index % 2 == 0:
          for col in hl.tile(x.size(1)):
              out[row, col.id] = x[row, col].sum(-1)
  ```

  For x of shape 8 x 256 at `block_sizes=[2, 128]`, the CPU render puts
  the column sum under `if v_3:`. At `num_threads=[2, 64]` it is
  `_cute_grouped_reduce_shared_two_stage`, and at `num_threads=[2, 16]`
  it is `_cute_grouped_reduce_warp`. A uniform `if row.begin == 0:` guard
  around the store renders the same way. Not run on a GPU.

  The condition can also be one number that differs by thread, as `n > 0`
  behind `if c.index == 1: n = n + 2`. Where a `for` loop has a different
  length on each thread, or a condition differs between the tiles that
  `cute_tiles_per_block` puts side by side, a barrier refuses the config
  (`cute/loop_lengths.py`), but the shuffles stay:

  ```python
  for i in hl.grid(8):
      for c in hl.tile(8):
          total = w[i, 0] * 0
          for _ in hl.grid(ids[c]):
              total = total + w[i, :].sum(-1)
          out[i, c] = total
  ```

  For fp32 `w` of 8 x 4 at `block_sizes=[8]`, the loop holds
  `cute.arch.warp_reduction_sum` over the one warp of the block, and lanes
  with a zero in `ids` skip it. CPU render, not run on a GPU.

  An atomic with one update for the tile is made by its first thread, or by
  none if that thread skips it. With `if c.index == 1:` around
  `hl.atomic_add(n, [i], 1)`, for `c` in `hl.tile(8)`, all of `n` stayed zero
  on a B200.
- Since: on `main` when the entry was added.
- Why deferred: no pass proves that every thread of a warp or block
  reaches a combine, and `_every_thread_names_within` does not follow
  persistent grid loops. A participation proof or an identity-masked
  lowering changes or refuses kernels that compile today.
- Pinned by: none.

## cute-threads-without-an-element-leave-a-value

- Area: CuTe backend, a tile that ends ahead of its threads, and a value
  that a branch or loop on an element makes and that is read behind the
  loop over the tile, or that decides on a cross-thread reduction or on
  where a `for` loop begins. Also all stores that an element of such a tile decides
  on and that have no dim of it, in a root loop where one of them would need a
  barrier that cannot stand, or that is refused with their masks. Where the kernel is
  refused behind its last root loop, that holds for each of them.
- What is wrong: a thread past the end of the tile has no element and loads
  a zero, so it goes where a zero goes. **A `while` loop that makes such a
  value may never end**:

  ```python
  for i in hl.grid(3):
      steps = hl.zeros([], dtype=torch.int32)
      for c in hl.tile(13):  # a tile of 16 threads
          n = ids[c]
          while n != 1:      # for ever on the threads 13 to 15
              n, steps = n // 2, steps + 1
      out[i, 0] = steps
  ```

  Behind a branch such a thread can hold another value than all threads with
  an element:

  ```python
  for i in hl.grid(3):
      v = hl.zeros([], dtype=torch.int32)
      for c in hl.tile(11):
          if ids[c] >= 50:   # which all elements pass
              v = x[i, 3]
      for d in hl.tile(16):  # the same threads
          out[i, d] = v      # zeros in the columns 11 to 15
  ```

  With every `ids[c]` at 100 that was so in 20 of 20 launches on a B200, at
  the default config. With `if ids[c] < 50` and every `ids[c]` at 0 the
  zero takes the branch as well, and the result is right. A store at one
  place, `out[i, 9] = v`, is made by all threads and was right in 200 of 200
  launches, by which one came last.

  Where the value is loaded in the branch or loop, `a[i, 0] = 4` and then
  `v = a[i, 0]`, that store is made all the same if no element comes to it.

  A store is made all the same, too, beside another access to its tensor, a store ahead
  of it or a load behind it, if no barrier can stand between the two
  (`cute-races-on-an-outer-dim-where-no-barrier-can-stand`): both are in one branch or
  loop on an element of a second tile, or in two tiles of a loop in such a branch, or the
  barrier would have to wait for a reduction. Then no store of the root loop has such a
  mask (`MasksBesideDimsRefused` in `cute/lane_loops/barriers.py`), also if the pass takes
  barriers back for another store that has none. In a kernel that one more barrier can hang
  (`another_barrier_can_hang`) that holds for the store alone, as here beside the sum. There
  it holds for a store that has no other access beside it as well, if the tile is one of
  several and it stores a value that is no plain number: a thread without an element in the
  last tile would leave what an earlier one gave it (`is_a_flag` in `_keep_ordered_stores`
  knows plain numbers alone).

  ```python
  for i in hl.grid(3):
      for c in hl.tile(13):
          a[i, 0] = 3
          if ids[c] < 50:      # every ids[c] is 100
              a[i, 0] = 4      # yet a[i, 0] ends as 4
          if ids[c] < 200:
              out[i, 0] = x[i, c].sum(-1)
  ```
- Since: on `main` when the entry was added.
- Why deferred: a mask can only take the branch or loop away from such a
  thread, which breaks the form with `ids[c] < 50`. For this reason all that
  such a value comes from keeps the code without the mask (`_kept` in
  `cute/loop_lengths.py`). A `for` loop that begins at such a value can hold
  a barrier, to which all threads have to come. A fix has to give the value
  of a thread with an element to the others behind the loop, or to let such
  a thread make the store. The stores of the last kernel need every thread
  where a zero passes the test as all elements do: each makes both and ends with
  the 4. With a mask on the second one, a thread past the end would make the first
  one alone, and its 3 could come behind the 4 of the others. A fix has to take
  the store of such a thread away at both places, and ahead of any other tile.
- Pinned by: `test_threads_that_a_kernel_needs_stay` in
  `test/test_cute_padding_in_branches.py`, for the kernels that are right.

## cute-threads-without-an-element-load-outside-a-tensor

- Area: CuTe backend, a tile that ends ahead of its threads, and a load
  whose place is inside its tensor only for the elements that come to it.
- What is wrong: a thread past the end of the tile has no element and loads
  a zero, so it goes where a zero goes, and makes the loads there:

  ```python
  for i in hl.grid(3):
      for c in hl.tile(13):         # a tile of 16 threads
          if skip[i, c] == 0:       # ones in the last row
              out[i, c] = x[i, 5]   # x has two rows
  ```

  No element of the last row takes the branch, so every access of the program
  is inside, but the threads 13 to 15 load `x[2, 5]`. It is the same for a
  place that a branch makes, and for a loop that begins at an element, as
  `hl.grid(first[c], first[c] + 2)`. No result comes from such a load, but a
  loop there can run as often as the loaded number says, and an address
  outside of all memory of the launch ends it with an error. Such a thread
  also runs all `n` rounds of `hl.grid(n - ids[c])`.
- Since: on `main` when the entry was added.
- Why deferred: a mask on every load whose place is not proven inside costs
  speed. On a B200 sums over `range(i, n)` ran at 0.46x to 0.97x with it, and
  two loads in a branch on an element at 0.72x to 1.00x. A mask on the loop
  or on the test of the branch would do for all that is in it. But it sends
  such a thread to the other side of the branch, to the loads there, and
  gives it other results than before, on which further loads can depend. And
  a loop or branch that some threads skip must not hold a barrier.
- Pinned by: none.

## integer-to-bf16-above-2-24-rounds-once

- Area: integer to bf16 conversions on Triton and CuTe, and so in the
  kernels of helion.inductor.
- What is wrong: eager converts an integer to fp32 and then to bf16, so
  16842753 rounds to 16842752 and then, as a tie, to 16777216. Both
  backends round once and give 16908288. This holds even when the kernel
  spells out both steps, as in
  `x[tile_x].to(torch.float32).to(torch.bfloat16)` on
  `torch.full((128,), 16842753, device="cuda")`. Integers up to 2**24 are
  exact in fp32 and round as in eager.
- Since: reproduced on main at d357bab86.
- Why deferred: the compilers of both backends fold the two conversions
  into one. Keeping them apart takes a barrier in each, in every kernel
  that converts an integer.
- Pinned by: none.

## searches-drop-options-they-do-not-search

- Area: a search that starts from a config it did not draw, on every
  backend: the user's `autotune_seed_configs` in any search, and cached
  configs under `autotune_initial_population_strategy="from_best_available"`
  and in `helion.from_cache()`.
- What is wrong: a search holds a config as a row with one slot per option
  that it searches (`ConfigGeneration.flatten`). An option without a slot
  is dropped, and nothing says so: a control file while
  `autotune_search_acf` is empty, or an option that only
  `autotune_config_overrides` of an earlier search set. The search then
  times, and can return, another config than the one it was given:

  ```python
  seed = helion.Config(block_sizes=[32], advanced_controls_file="old.acf")

  @helion.kernel(autotune_seed_configs=[seed])
  def double(x):
      out = torch.empty_like(x)
      for i in hl.tile(x.size(0)):
          out[i] = x[i] * 2
      return out
  ```

  `RandomSearch` and `PatternSearch`, the latter with either initial
  population, time `block_sizes=[32]` without the file, and so does
  `CachedFiniteSearch` for a cached config that names it (on `main` at
  747ade5ea, on CPU, Triton and CuTe).
- Since: on `main` when the entry was added.
- Why deferred: to keep the option, everything that copies, moves, encodes,
  compares, saves or reads back a row has to carry it beside the row: the
  populations, their neighbors and mutations, the surrogate, the finalists
  and the `flat_config` of a cache entry. It also takes a rule per option.
  CuTe leaves some options without a slot so that no start brings them into
  a search: `tcgen05_grouped_d_shift` stores through a descriptor that
  spans memory outside the output (`grouped_d_shift.py`), and only the
  user's overrides may turn it on.
- Pinned by: none.

## cute-one-architecture-per-process

- Area: CuTe in a process that runs kernels on GPUs of two architectures, such
  as an H100 and a B200.
- What is wrong: the DSL reads `CUTE_DSL_ARCH` when `cutlass.cute` is imported,
  and without it asks for the architecture of device 0. Helion sets the variable
  for the device of each launch (`_ensure_cute_dsl_arch_env()`), after that
  import, so it has no effect on the DSL:

      import cutlass.cute
      os.environ["CUTE_DSL_ARCH"] = "sm_100a"
      CuTeDSL._get_dsl().envar.arch  # that of device 0

  Every kernel is compiled for device 0, and does not run on the other GPU. (The
  disk cache keys it by both architectures, so a process that has only the other GPU
  does not load that one.) Two threads that launch on the two GPUs
  can also read the value that the other one set, and two such GPUs with as many
  SMs share one launcher, whose key has no architecture.
- Since: on `main` when this entry was added. From reading the code and from the
  lines above: no machine with two architectures was at hand.
- Why deferred: the DSL has one architecture for a process. Its compile takes a
  target (`cute.GPUArch`), but refuses to build a module that runs for one that a
  GPU of `envar.arch` cannot run. So Helion would have to switch the DSL's own
  setting for each compile, under the compile lock, and keep a launcher for each
  architecture. Judging that takes a machine with two.
- Pinned by: none.

## autotune-with-a-process-group-compiles-through-triton

- Area: autotuning after `torch.distributed.init_process_group`, on every backend
  whose kernels do not compile through Triton (CuTe, Pallas, Metal, FlyDSL), of
  - a kernel with a process group: one that it names (`hl.ProcessGroupName`), or that
    of all ranks, which a kernel gets with a symmetric-memory argument, with
    `distributed=True` or `HELION_DISTRIBUTED=1`, and every kernel gets on a PyTorch
    without `torch.distributed._symmetric_memory.is_symm_mem_tensor`;
  - a kernel with `hl.remote_barrier`, `hl.make_async_remote_copy`, a store through
    `hl.stacktensor_like`, or inline assembly with an effect.
- What is wrong: the search ends in `NoConfigFound` before it launches the kernel:

      dist.init_process_group("gloo", store=dist.HashStore(), rank=0, world_size=1)

      @helion.kernel(backend="cute")
      def double(x, group: hl.ProcessGroupName):
          out = torch.empty_like(x)
          for tile in hl.tile(x.size(0)):
              out[tile] = x[tile] * 2
          return out

      double(torch.ones(256, device="cuda"), dist.group.WORLD.group_name)

  With Triton the ranks compile each config ahead of its launch, and one that fails on
  a rank is skipped on all.
- Since: on `main` when this entry was added.
- Why deferred: without that step a rank learns of its own failure in the launch only,
  while the others wait for it in the next exchange. They need another way to agree
  on a failed config, in each of the search's steps that launches one. For a kernel
  that writes through pointers see `autotune-runs-store-through-device-pointers`.
- Pinned by: `test_a_kernel_is_tuned_in_a_program_with_torch_distributed`
  (`test_autotuner_compile_ahead.py`) and
  `test_a_launch_that_a_rank_must_not_make_alone_is_refused`
  (`test_precompile_shim.py`).

## autotune-baseline-fn-leaves-a-written-argument-alone

- Area: autotuning with `autotune_baseline_fn`, on every backend, where the
  function leaves an argument alone that the kernel writes.
- What is wrong: a candidate has copies of its own of the arguments that the
  function wrote. It shares the others, with the writes of the candidates before
  it, and the accuracy check compares either no argument or all of them. So a
  search whose configs are all right fails, or does not compare them, where

  - the kernel's result depends on such an argument:

        @helion.kernel(autotune_baseline_fn=lambda x: x + 1)
        def bump(x):
            for tile in hl.tile(x.size(0)):
                x[tile] = x[tile] + 1
            return x

    `bump(x)` raises `NoConfigFound` with Triton: the second run on the same
    copy returns `x + 2`. With `HELION_AUTOTUNE_BENCHMARK_SUBPROCESS=0` the
    first config that is checked passes and every later one fails (25 were
    checked with Triton, 100 with CuTe), so no other one can win.
  - the function writes another argument. For a kernel that writes `x * 2` to
    `out` and counts in `hits`, and a function that writes `out` only, the check
    compares `hits` too and the search raises `NoConfigFound`. Before this entry was
    added, an `out` that held the result already counted as an input: such a search
    compared nothing and took a config. So did one with an fp8 `out` under
    `autotune_fp8_accuracy="bitwise"` and an fp32 `hits` where what the kernel writes
    is within the default tolerances (0.01, absolute and relative) of what it held:
    they applied to both.
  - an input holds a NaN. It counts as written, so that the check compares it,
    and with it every argument, as above.

  Measured on a B200. A function that writes what the kernel writes has none of
  this.
- Since: on `main` when this entry was added.
- Why deferred: every candidate would need a copy of each argument that the
  kernel may write, and the check would have to know which of them the function
  wrote, in the worker as well. A search that works today, of a kernel that
  updates a large cache in place while the function returns the result only,
  would then hold a second cache on the device and copy it for each run. And an
  argument that is not compared at all would hide a config that writes wrong
  values to it.
- Pinned by: none.

## autotune-runs-store-through-device-pointers

- Area: autotuning, on every backend, of a kernel that updates memory through a
  table of device pointers (`hl.stacktensor_like()`), such as
  `tensors[tile] += x[tile][None, :]`.
- What is wrong: every candidate that runs in the program's own process updates
  the caller's memory. The search keeps no copy of it and does not put it back:

      @helion.kernel(autotune_effort="quick")
      def add(x, pointers, like):
          hl.specialize(pointers.size(0))
          for tile in hl.tile(x.size(0)):
              tensors = hl.stacktensor_like(like, pointers[:])
              tensors[tile] += x[tile][None, :]

      x = torch.ones(4096, device="cuda")
      a, b, like = (torch.zeros_like(x) for _ in range(3))
      pointers = torch.tensor([a.data_ptr(), b.data_ptr()], dtype=torch.uint64)
      add(x, pointers.cuda(), like)

  With `HELION_AUTOTUNE_BENCHMARK_SUBPROCESS=0` this call left 241,430 in `a` and
  `b` with Triton, and 508,342 with CuTe, on a B200. For an `@helion.aot_kernel`,
  `HELION_AOT_MODE=collect` runs the kernel once more.
  In the benchmark worker, the default, the pointers lead nowhere, and the search
  raises `NoConfigFound`.
- Since: on `main` when this entry was added.
- Why deferred: only the arguments are known to the search. A copy of the pointers
  leads to the same memory. To restore what they lead to, it would have to read
  the table and to copy each tensor by its address, with the shape and the strides
  of the tensor that `hl.stacktensor_like()` is given, for every table that the
  kernel loads. The autotuner has nothing of that kind.
- Pinned by: none.

## kernel-stores-move-no-version-counter

- Area: a call of a kernel that writes a tensor of the caller's from its device
  code, on every backend, where autograd has saved that tensor.
- What is wrong: PyTorch's in-place operations move the version counter of the
  tensor that they write, and a pending backward pass that saved the tensor
  raises then. A kernel's stores and atomics move no counter, so the pass reads
  the new values without an error:

      @helion.kernel(autotune_effort="none")
      def add_one(x):
          for tile in hl.tile(x.size(0)):
              x[tile] += 1.0

      x = torch.zeros(8, device="cuda")
      w = torch.ones(8, device="cuda", requires_grad=True)
      loss = (w * x).sum()  # d loss / d w is x: zeros
      add_one(x)
      loss.backward()  # w.grad is ones. After x.add_(1.0) this raises.

  Measured on a B200 with Triton and with CuTe, also for a store beside the
  elements of the argument, through `torch.as_strided()`.
- Since: on `main` when this entry was added.
- Why deferred: every call would have to move the counters of the tensors that it
  writes. That takes about 0.6 us for one tensor, beside 13 us for the smallest
  CuTe launch and 23 us for the smallest Triton one, in launch paths that the
  commit that added this entry does not touch. And a program that updates a saved
  tensor by a kernel on purpose, such as a cache, would raise.
- Pinned by: none.
## static-layout-outlives-an-in-place-change-under-another-name

- Area: every backend with `static_shapes=True`. The bound kernel's key
  holds each tensor argument's sizes and strides, and the device code is
  written with them: the Triton backend's loads, and in the CuTe backend
  what reads an operand in place by the layout of its binding (the
  `cp.async` producer of an M-contiguous A). The register-MMA family
  addresses its operands by the bound strides too and is not in the
  area: its launch refuses a tensor of other sizes or strides
  (`launcher._validate_held_layouts`).
- What is wrong: host code that replaces an argument's storage, strides
  or shape in place ahead of the loops, through another argument that is
  the same tensor, leaves the device code with the layout that was
  bound. The trace gives each parameter a tensor of its own, so
  `scratch.set_(fresh)` changes nothing about `a` there.

  ```python
  def gemm(a, scratch, b, fresh):
      m = a.size(0)
      k, n = b.size()
      scratch.set_(fresh)
      out = torch.empty([m, n], dtype=a.dtype, device=a.device)
      for tile_m, tile_n in hl.tile([m, n]):
          acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
          for tile_k in hl.tile(k):
              acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
          out[tile_m, tile_n] = acc.to(out.dtype)
      return out
  ```

  called as `gemm(a, a, b, fresh)` with bf16 tensors on a GB300, against
  the same function under `helion.RefMode.EAGER`:
  1. The Triton backend, `a` every other column of a [777, 1110] buffer
     (strides (1110, 2)), `b` of [555, 520] and a contiguous `fresh` of
     [777, 555]: the kernel differs by another value each run (661,
     2.0e4, 2.9e4). Its load is
     `tl.load(a + (indices_0[:, None] * 1110 + indices_2[None, :] * 2), ...)`,
     which reads past the end of the new storage. With `a` of
     [777, 555], `b` of [16, 520] and `fresh` of [777, 16]: NaN.
  2. The CuTe backend with `cute_stage_unaligned_operands=False`, an
     M-contiguous `a` (`randn(512, 1018).T`) replaced by its contiguous
     copy, `b` of [512, 640]: the `cp.async` producer copies by the bound
     strides, and the kernel differs by 164 (so does the Triton backend).

  Where the new tensor has the bound layout over the elements the kernel
  reads (the tensor whose first rows the operand was, a tensor of the
  same shape and strides) the results are eager's within the tolerance
  of the accumulation order (0.25 and 0.5 on these operands), and with
  `static_shapes=False` the Triton cases are. An operand that the CuTe
  backend re-lays out on the host (`stage_aligned_operands`) is read from
  a copy that the host function takes first, of the tensor as it was
  passed; the pass leaves an operand in place where host code may write
  it through another argument, so the operand of the call above is read
  in place at the default setting too (no staging statement in a CPU
  bind of it; not run on a device with the pass on).
- Since: on `main` when the entry was added. At `4f3c195e0` the two
  cases return the same.
- Why deferred: the specialization is what `static_shapes` is for, and
  every load of every static-shape kernel is written with it. A fix
  either compares each tensor argument's layout with the bound one where
  the kernel launches, on every call of every static-shape kernel (code
  and timing of programs that work today, in both backends), or follows
  in the trace which names are one tensor. The second was tried for the
  case above (a host call traced on one input's tensor refreshes the
  other inputs whose source is the same object, and a global that is
  it): the Triton cases then equalled eager, and its review found what
  it did not model: the other names' storage provenance and the
  disjointness proofs read from it, the hints of the symbols the
  refreshed tensors get, a mutation through a conditional selection of
  two tensors, a global reached through another module, and bindings
  made by an outer trace. That is a model of one tensor under several
  names in the compile environment, which every backend's storage and
  layout proofs read: a redesign of how inputs are traced, with its own
  review and lanes.
- Pinned by: none.

## callable-record-closure-not-keyed

- Area: the dispatch keys of a callable record argument
  (`helion/runtime/kernel.py`: the namedtuple and dataclass keys, the fast
  key and the prepared guard), for a record whose `fn` and `__closure__`
  are properties, as the epilogue objects of
  `benchmarks/cute/compare_matmul_backends.py` are. Wrong results were
  measured under the CuTe backend, whose generated code holds a captured
  tensor's dtype; a pointwise kernel that adds such a capture was right
  under Triton and CuTe.
- What is wrong: the key walks the record's fields, a `bool` or `int`
  field by type, and never the cells that its `__closure__` returns, which
  the kernel reads on every call (`lift_closures`). A record that picks
  its captured tensor by such a field keeps its key when the field flips,
  so the call reuses the binding traced for the other tensor.

  ```python
  class Pick(NamedTuple):
      second: bool
      rows: tuple[torch.Tensor, torch.Tensor]  # fp16 and bf16, shape [n]

      @property
      def fn(self):
          r = self.rows[self.second]
          return lambda acc, tile: acc + r[tile[1]]

      def __call__(self, acc, tile):
          return self.fn(acc, tile)

      @property
      def __closure__(self):
          return self.fn.__closure__

  # examples/matmul.py's kernel: c[tile_m, tile_n] = epilogue(acc, (tile_m, tile_n))
  gemm(a, b, Pick(False, (r16, rbf)))  # right
  gemm(a, b, Pick(True, (r16, rbf)))  # the same binding
  ```

  fp16 `a` [4096, 256] and `b` [256, 1024] on a GB300 under the CuTe
  backend's default config: the second call reads the bf16 row's bits as
  fp16, 3589154 of 4194304 elements wrong. The same capture in a plain
  function binds apart: a function's cells are keyed (`_function_key`).
  An exact-shape operand (a residual `r[tile[0], tile[1]]`) behind such a
  record binds apart as well where the kernel is a tcgen05 GEMM with the
  tcgen05 search enabled and the cell holds a tensor of the traced dtype
  and rank at the bind: the CuTe backend keys it on its dtype, its
  alignment and its shape, or its rank where the kernel's shapes are
  dynamic (`memory_ops.register_captured_tma_alignment_specialization`).
  A row vector's dtype, and a captured dtype without that specialization,
  still need a key. Measured on `main` at `377b8f28`. Zero-size,
  zero-stride and concrete helper-stride guards now replay a callable
  record's selected cell on prepared and cached calls. They do not
  establish the dtype of that cell.
- Since: on `main` when the entry was added.
- Why deferred: the fix keys what a record's `__closure__` returns in the
  base key, the fast key and the prepared guard, as a function's cells
  are. Reading that property builds a closure, so every dispatch of every
  kernel that takes such a record pays for it in the call path all
  backends share. The matmul benchmark's kernels take these records, and
  its launch-bound targets were brought to parity by taking microseconds
  out of that path: the change needs their measurements. Whether such a
  record is keyed by its fields or by its closure is also a statement
  about kernel arguments, which is the user's to make.
- Pinned by: none.

## cute-forced-persistent-refuses-pid-types-its-facts-restore

- Area: the CuTe backend's tcgen05 GEMMs under
  `autotune_force_persistent=True` whose persistent pid types the search
  surface first vetoes and a fact that is registered later restores: the
  exact-tile FP8 GEMMs of `register_full_tile_schedule_facts` below; by
  reading, `register_n_edge_cluster_schedule_facts` and
  `register_pipeline_smem_facts` put pid types back the same way.
- What is wrong: the binding is refused although the finished surface
  offers a persistent pid type. The setting takes `flat` and `xyz` away
  when the compile environment is built;
  `surface.narrow_autotune_to_validated_configs` then vetoes
  `persistent_blocked` and `persistent_interleaved`
  (`_TWO_CTA_PERSISTENT_PID_VETO`), the second of which is the kernel's
  last pid_type, and `ConfigSpec.disallow_pid_type` refuses to take that
  one away; the facts that restore the two for such a kernel are
  registered behind it. `vector_scaled_mm` of
  `helion._testing.cute_dense_tcgen05` at `scaled_args(128, 5120, 2880)`
  and at `(4096, 2880, 4096)`, bound on the CPU for a modelled sm_100
  device: without the setting the spec allows `flat`,
  `persistent_blocked` and `persistent_interleaved`
  (`full_tile_restored_pid_types` holds the two); with it the bind
  raises `BackendUnsupported`, "any pid_type for this kernel. Ruled out
  flat (autotune_force_persistent is set), xyz
  (autotune_force_persistent is set), persistent_blocked (tcgen05
  two-CTA launch-grid contract does not allow persistent pid types
  here), persistent_interleaved (tcgen05 two-CTA launch-grid contract
  does not allow persistent pid types here)", which is not what the
  finished surface would say, with assertions on and under `python -O`
  alike. At `(256, 2048, 4096)`, where nothing is vetoed, the forced
  bind keeps the two persistent pid types.
- Since: on `main` when the entry was added. At `57fd9c067` the same two
  binds fail with assertions on (`IndexError: tuple index out of range`:
  the assertion in `ConfigSpec.disallow_pid_type`, then the handler of
  the failed compile) and succeed under `python -O`, with the two
  persistent pid types; since #5698, which replaced the assertion by a
  refusal that stands in every mode, they are refused in both.
- Why deferred: letting these kernels bind is more than taking the
  refusal away. The veto and its restoration are two steps of a bind,
  and the forced removal stands ahead of both because the planner reads
  which grids are allowed, so the spec is without a pid_type in between,
  where a failure of any other step would read as this one. And the
  kernels that bind then reach config repairs that, by reading, hand a
  restored pid type's unsupported tile the `flat` grid without asking
  whether it is allowed, which under the setting it is not
  (`_fix_full_tile_schedule_search_config`,
  `_fix_n_edge_cluster_schedule_search_config` in
  `tcgen05_config/repair.py`), as they could under `python -O` before
  #5698. The fix is the order in which a bind narrows and restores its
  pid types together with those repairs, for every tcgen05 GEMM under
  the setting, judged with the setting on a device.
- Pinned by: none.

## cute-bare-product-in-a-fixed-k-loop-reduces-the-whole-k

- Area: the CuTe backend's MMA lowerings of a product without an
  accumulator (`hl.dot(a[tm, tk], b[tk, tn])` with nothing added to it)
  in a K loop whose block size the program holds below K
  (`hl.register_block_size(64, 64)`): the tcgen05 pipeline, and the
  register-MMA family (`cute_matmul_family="warp_mma"`) on every tile it
  runs, a partial last M tile among them.
- What is wrong: the program overwrites the product in every trip of the
  loop, so its result is the product of the last K block, and the MMA
  lowerings return the product over the whole K.
  `cute_mma._mma_accumulates_its_loop_carry` takes a product without an
  accumulator for a reduction of the whole K extent. That is the program
  where the config sizes the K tile (eager PyTorch runs such a loop as
  one tile), and not where the program sizes it. With

  ```python
  bk = hl.register_block_size(64, 64)
  out = torch.empty([m, n], dtype=torch.float32, device=a.device)
  for tm, tn in hl.tile([m, n]):
      part = hl.zeros([tm, tn], dtype=torch.float32)
      for tk in hl.tile(k, block_size=bk):
          part = hl.dot(a[tm, tk], b[tk, tn], out_dtype=torch.float32)
      out[tm, tn] = part
  ```

  on all-ones bf16 `[16, 256] @ [256, 128]` the program returns 64: four
  trips of 64 under `helion.RefMode.EAGER` (run on the CPU with fp32
  operands and `torch.matmul` as the product, since the eager `hl.dot`
  has no CPU kernel for `out_dtype`). The code generated for the kernel's
  default config (`block_sizes=[64, 64, 64]`, the tcgen05 pipeline) adds
  the `cute.gemm` of every k-block of `range(0, 256, 64)` into one
  accumulator fragment, which it commits behind the loop, and the
  register-MMA family's body (`block_sizes=[64, 16, 32]`, two warps) runs
  the `mma.sync` steps of all four chunks into one set of accumulators:
  256 each. That is read from the code generated on the CPU for a modelled
  148-SM device; the kernels were not run on a device. The default config
  is the pipeline's at 64, 65 and 1 rows as well.
- Since: on `main` when the entry was added (the generated code is that
  of `57fd9c067`).
- Why deferred: the matcher's rule is every MMA lowering's, and what
  replaces it is first a statement about the language. With a range
  (`hl.register_block_size(32, 64)`) the program's result is another one
  for every block size a config picks, so a fix has to say what such a
  program means (eager's largest block, or no program at all) before it
  can say which kernels keep an MMA lowering. And it changes results that
  callers read today: a kernel written with a bare product over a K block
  it registers returns the whole GEMM on the tcgen05 pipeline, the one
  every dense GEMM takes, and would return the last block's product (or be
  refused) afterwards. Judging that takes the programs that use the form
  and runs of both lowerings on a device.
- Pinned by: none.

## cute-load-fusion-carries-a-load-across-a-change-it-does-not-see

- Area: the CuTe backend's two-pass load fusion
  (`helion/_compiler/cute/fuse_two_pass_loads.py`) under the reload
  policies that fuse (`auto`, `register`, `register_prefetch`, `smem`),
  on statement lists written by hand. No kernel is known to generate one
  of the forms below.
- What is wrong: a later sweep reads the value an earlier sweep loaded,
  or computed from its load, where the two loads have one key (the load's
  text with the pure definitions ahead of it inlined,
  `_canonical_load_text`) and no guard finds a change between them. The
  guards know a change by its form: a call that may write a tensor the
  load may read (`_LexicalMemoryOrder`, whose stores are calls and no
  other statement, and `_tensor_arg_roots`, which resolves an address to
  the tensor arguments it spells as `name.iterator`), a subscript store
  or a fragment write where the key subscripts a name
  (`_stores_elements`, `_subscript_reads`), a name of the key that a
  sweep or a statement between the sweeps binds (`_unstable_names`). A
  change in another form is not seen. The 32 forms of 1 to 3 below were
  each run through `fuse_two_pass_loads` alone (CPU) with
  `reload_modes={7: "register"}` and every pair of tensors proven
  disjoint, in one of two bodies; the two of 4 are keys, which
  `_canonical_load_text` alone was run on:

  ```python
  BEFORE
  for synthetic_lane_7 in range(8):
      seed = (y.iterator + OFFSET).load()
      word = (x.iterator + synthetic_lane_7).load()
      mixed = CHAIN(word + seed)
      acc = acc + mixed
  CHANGE
  seed2 = (y.iterator + LATER).load()
  for synthetic_lane_7 in range(8):
      word = (x.iterator + synthetic_lane_7).load()
      mixed = CHAIN(word + seed2)
      (out.iterator + synthetic_lane_7).store(mixed)
  ```

  ```python
  for synthetic_lane_7 in range(8):
      v = LOAD
      acc = acc + v
  BETWEEN
  for synthetic_lane_7 in range(8):
      v = LOAD
      (out.iterator + synthetic_lane_7).store(v)
  ```

  `CHAIN(v)` is `_cute_inline_asm_elementwise((v,), asm=...,
  constraints='=r,r', dtype=cutlass.Uint32, is_pure=True)` over eight
  repeats of `mul.lo.u32 $0, $1, 3449720151; add.u32 $0, $0, 7;`. `LATER`
  is `OFFSET`, and `LOAD` is `(table.iterator + synthetic_lane_7).load()`,
  unless a form says otherwise. `x`, `y` and `out` are Uint32 tensors in
  the first body, `table`, `other` and `out` Float32 tensors in the
  second. In each of the 32 forms the second sweep of the result reads
  the first sweep's fragment: the first body's second loop no longer
  computes the chain, the second body's no longer loads. The same list
  without the change gives the same result, as it should. With a change
  the guards know in its place (a `.store(...)` call into `y` or `table`,
  `table[0] = fresh`, a subscript store through the name the key
  subscripts, a rebinding of a name the key reads) the second sweep
  loads again. Under `register_prefetch` the 32 are carried alike; under
  `smem` the 12 of the second body are, and the first body's value is
  not carried at all; `gmem` fuses nothing. `auto` fuses neither body,
  with or without the change: for a reduction's sweeps it does not use
  the proven disjointness, so the second sweep's store into `out` may
  write the tensor loaded. With the second body's second sweep adding
  `v` up instead (`acc2 = acc2 + v`), `auto` carries the 10 forms of 2
  as well; the two of 3 load again there, their store into `other`
  being one that may reach `table`.
  1. The key reads a Python container or a register fragment that is
     changed in place (the first body; 20 forms). The key inlines a
     container's definition where one stands ahead (`offs = [0]` and the
     offset `offs[0]` give the key `y.iterator + [0][0]`), which leaves
     it no name that a store could be held against; and where the key
     keeps the container's name, a change that is neither a binding of
     that name nor a subscript store is not seen.
     - Through a second name, with `q = offs` ahead and the change
       `q[0] = 1`: `offs = cute.make_rmem_tensor(1, cutlass.Int32)`
       (and `q[0] = 0` behind the copy), `offs = [0]` or `offs = [0] +
       [1]`, each with the offset `offs[0]`; `offs = [0]` with the
       offset `(offs if flag else spare)[0]`. And `offs = {0: 0}` with
       the change `q |= {0: 1}` and the offset `offs[0]`.
     - By `append` or `+=` through a second name of a list that the body
       does not make (`BEFORE` is `q = offs`): `q.append(1)` with the
       offset `offs[-1]`, `operator.getitem(offs, -1)`, `len(offs) - 1`,
       `max(offs)` or `int(bool(offs))`; `q += [1]` with `offs[-1]`.
       And `offs = q = []` with `q.append(1)` and `int(bool(offs))`. An
       `append` through the list's own name (`offs.append(1)` and
       `offs[-1]`) is carried the same way.
     - By a slice store into an element: `rows = [[]]` with the change
       `rows[0][0:0] = [1]` and the offset `int(rows == [[]])`.
     - Through a name that no assignment ties to the name read: `offs =
       []; q = ident(offs)` or `offs = []; q = (offs,)[0]` with
       `q.append(1)` and `int(bool(offs))`; `offs = []; r = ident(offs)`
       with `offs.append(1)` and `int(bool(r))`.
     - Between two reads saved ahead of both sweeps (`OFFSET` is
       `before`, `LATER` is `after`, no `CHANGE`): `BEFORE` is `offs =
       [0]; q = offs; before = int(bool(offs)); q.clear(); after =
       int(bool(offs))`; or, with `offs = []`, the same around `give =
       q.append; give(1)` or around `q.__iadd__([1])`.
  2. Memory written through a subscript (the second body; 10 forms).
     `BETWEEN` is `(table.iterator + 0)[0] = fresh`; `table.iterator[0] =
     fresh`; `p = table.iterator; p[0] = fresh`; `g =
     cute.make_tensor(table.iterator, layout); g[0] = fresh`; `for p in
     (table.iterator,): p[0] = fresh`; or `for p in ptrs: p[0] = fresh`
     behind one of `ptrs = []; ptrs.append(table.iterator)`, `ptrs = [];
     ptrs += [table.iterator]`, `ptrs = []; alias, n = ptrs, 0;
     alias.append(table.iterator)`, `ptrs = alias = [];
     alias.append(table.iterator)` and `ptrs = [None]; ptrs[0], =
     (table.iterator,)`.
  3. A mask that reads memory, and a store's address (the second body; 2
     forms). `LOAD` is `(table.iterator + synthetic_lane_7).load() if
     other[synthetic_lane_7] != 0 else cutlass.Float32(0)` and `BETWEEN`
     is `(other.iterator + 0).store(fresh)`: the mask's read of `other`
     is no load to the pass. And `BETWEEN` is `(p +
     other.iterator.alignment).store(fresh)`: the store counts as one
     into `other` alone, whatever `p` addresses.
  4. A key that does not mean what the load's text means (2 forms:
     `_canonical_load_text` alone, no sweeps and no result of the pass).
     With `j = 0` defined ahead, the key of a load at
     `y.iterator + max([j for j in (1,)])` is that of a load at
     `y.iterator + max([0 for j in (1,)])`: a definition is inlined into
     a name that a comprehension binds. With the later sweep's
     `vec_lane_2` spelled as the first sweep's `vec_lane_1`, the key of
     a load at `y.iterator + max((0, 1), key=lambda vec_lane_1:
     vec_lane_2)` reads `lambda vec_lane_1: vec_lane_1`: the rename gives
     a free name of the lambda's body the spelling of its parameter. No
     carried value was reproduced from either key: in the first body
     with `j = 0` ahead, the first offset and the second as `LATER`, the
     second loop still computes the chain, and so it does with the first
     offset in both places; no body was run for the lambda.
- Since: on `main` when the entry was added (at `57fd9c067` the 32
  forms are carried and the two keys read as above).
- Why deferred: the guards enumerate the forms in which a statement can
  change what a key reads, and over Python statements that enumeration
  has no end: what a name holds, and which statement changes it, cannot
  be read off the name's bindings (a call may return its argument, a
  container may hold another, a method may be called under any name, a
  pointer may reach a list by any route). Corrections inside the pass as
  it is were written and reviewed for 25 of the 34 forms (about 540 lines
  of guards for the containers a key reads alone), with parametrized
  tests. Each was right for the forms it was written for, and each of
  18 review rounds found further forms of the same families. Nine forms
  are still carried with them: of 2 the last four pointer lists, of 1
  the three names that no assignment ties and the saved reads around
  `give(1)` and `q.__iadd__([1])`. The fix is another safety argument
  for the pass: a rule by evidence (a subscript of a name is a register
  access, and a name holds a scalar or a tensor, only where every
  binding of the name says so; a body with a statement outside the forms
  that the code generators emit is left alone), or a proof of the pass's
  output against its input. Either changes which bodies the pass fuses
  under every reload policy that fuses, and so the generated code and
  the timing of the looped reductions that fuse today, which takes the
  CuTe lanes and measurements of those kernels to judge. The corrections
  and their reviews are kept with the work that added this entry (its
  branch `hc/bb-oracle-load-fusion`, unpublished when the entry was
  added).
- Pinned by: none.

## fp32-quotient-within-2-ulp-or-contracted

- Area: every float32 `/` that a kernel writes, without `fast_math`, on
  the Triton and the CuTe backend. A mean spelled `torch.sum(x, -1) / n`
  is such a quotient. The statistics are not: `torch.mean`, and the mean
  and the variance of `torch.var`, `torch.std` and `torch.var_mean`,
  divide their sum by the count with the correctly rounded division
  (`inductor_lowering_extra._divided_by_count`), except a `torch.mean`
  that the staged epilogue of a fused GEMM computes (3). A quotient whose
  node rounds it to an integer
  (`rounding_mode=`, `//`) and `torch.addcdiv`'s are `div.rn` as well
  (`GenerateASTFromInductor.div_rn`). A plain quotient with an fp16 or
  bf16 result rounds to that dtype before its consumer uses it. The
  fp32 division that precedes this rounding can still have the error
  described here.
- What is wrong: the `/` is `div.full.f32` (on CuTe the launcher's
  `-prec-div=0`), which is within 2 ulp and is not the IEEE quotient
  (`(n * c) / n` is not `c`), and which ptxas computes as a product with
  the divisor's reciprocal that the device compilers contract into an add
  that reads it. Measured on a GB300 at the default configs, with the
  same counts on both backends unless one is named, on operands for which
  eager's statements are exact:
  (1) A quotient that an add or a subtract reads is contracted into it,
  and a difference that the statements make exactly 0 is not 0:

      mean = torch.sum(row, dim=-1) / n
      out[tile, :] = row - mean[:, None]

  for rows of one bf16 value `c` gives `-c * 2**-25` at `n = 768` where
  eager gives 0: `FFMA R4, R7, -0.00130208..., R4`, an `add.f32` that
  libNVVM's `-fma=1` leaves unrounded. With 256 such rows (-9.7 to 11.3)
  every row of `out` holds a nonzero at `n` = 96, 192, 384 and 768 and
  none does at 1024, for the count as a Python number, a scalar argument
  and a tensor element. With 257 rows (-7.3 to 13.1) every
  element is off at 7, 768 and 1000 (3.9e-7 to 6.2e-7); at 96 every
  element is on Triton, and on CuTe for the Python number only, so what
  is contracted depends on the code of the config. A LayerNorm's
  statements on that mean with a tensor count (`var = torch.sum(d * d,
  dim=-1) / n`, `d * torch.rsqrt(var + eps) * w + b`) are off in every
  element where eager returns the bias: by 0.341 at 768 columns and 0.526
  at 1000 with an epsilon of 1e-12, by 1.2e-4 and 2.0e-4 with 1e-5.
  `fp_contraction=False` stops the contraction and leaves the quotient of
  (2): 0.686 in 177,000 of 257,000 elements at 1000 columns.
  With static shapes and a Python-number divisor Inductor's `div_prim`
  writes `sum * (1 / n)` before Helion's handler sees a division, and
  that written product is contracted (`fuse_fma`, libNVVM, Triton's fp
  fusion); only `fp_contraction=False` closes it.
  `examples/layer_norm.py::layer_norm_fwd` divides by a Python number: on
  Triton in float32 it returns the bias of such rows off by 0.455 at 768
  columns with an epsilon of 1e-12 (1.5e-4 with 1e-5) in every element;
  on CuTe it equals `F.layer_norm` at 768 and at 1000 returns what eager's
  own statements do, 0.863 from `F.layer_norm` in 177,000 of 257,000
  elements (3.8e-4 with 1e-5). `examples/matmul_layernorm.py`,
  `examples/jagged_layer_norm.py` and `examples/welford.py` centre on a
  `/` the same way (read, not run).
  (2) A quotient that nothing contracts is still `div.full.f32`'s. With
  300 rows of one bf16 value (-9.7 to 11.3) and `cnt` a float32 tensor
  that holds the number of columns:

      means[tile] = torch.sum(row, dim=-1) / cnt[tile]
      centred = row - means[tile][:, None]

  `centred` is not 0 in 186,000 of 300,000 elements at 1000 columns
  (9.5e-7), in 1,089 of 9,900 at 33 and in none at 384. A LayerNorm's
  statements on that mean are off by 1.04 in those elements at 1000
  columns with an epsilon of 1e-12 and by 4.5e-4 with 1e-5 (0.229 and
  8.0e-5 at 33 columns); so are they when a first kernel stores the means
  and a second one centres on them. `row - (scale[tile] * mean)[:, None]`
  with a tensor `scale` that holds 1.0, and
  `row - torch.sqrt(mean * mean)[:, None]` on rows of nonnegative values,
  leave 9.5e-7 in the same 186,000 elements.
  `quot[tile] = a[tile] / b[tile]; out[tile] = quot[tile] - c[tile]` with
  `a = c * b` exactly (`c` 65,536 bf16 values from -40 to 60, `b`
  integers from 3 to 999) leaves 3.8e-6 in 11,880 elements.
  A compare, a truncation and a floor read the quotient's last bit as a
  whole unit: `torch.where(a[tile] / b[tile] >= c[tile], 1.0, 0.0)` with
  `a = c * b` exactly (`c` from 1 to 61) is 0 where eager returns 1 in
  2,746 of 65,536 elements, and `(a[tile] / b[tile]).to(torch.int32)` and
  `torch.floor(a[tile] / b[tile])` with `a` an exact multiple of `b` (1 to
  3999 times an integer from 3 to 999) are one below eager's in 3,109 of
  65,536; the compare and the truncation the same with
  `fp_contraction=False`.
  Under `cute_exact_division` the CuTe backend returns eager's bits in
  every kernel of (1) and (2) whose divisor is a tensor, the compare, the
  truncation and the floor among them. A Python-number divisor stays the
  contracted product. For a scalar argument the rows of (1) then differ
  from eager's own statement, a product with the scalar's reciprocal on a
  CUDA device, in 177,000 of 257,000 elements at 1000 columns: those in
  which eager's statement is not 0.
  (3) The staged epilogue of a fused GEMM computes a kernel's
  `torch.mean` itself, in place of the lowering's division
  (`tcgen05/epilogue_dag.py` takes `aten.mean.dim` among its row and
  subgroup reductions; `tcgen05/staged_epilogue.py` finishes it). Where
  the epilogue guards its columns (`col_guard_needed`: the column block
  does not divide the matmul's width, outside the head-pair layout),
  every tile divides its sum with `/` by its own guarded count, full
  tiles included. Otherwise, and for a subgroup, it is the product with
  the host's reciprocal of the count, the form of eager's CUDA
  `torch.mean`, written with a `*` that a reader may contract as in (1).
  So the `torch.mean` of a matmul's columns is the lowering's `div.rn`
  at the configs that keep its statements and one of these two at those
  whose epilogue is staged.
  The fused matmul moments (`cute_mma_dag_tcgen05_regions.py`,
  `emit_second_moment` and Chan's update: `value - total / width`) take
  no `torch.mean`: they match a mean that the kernel writes as
  `torch.sum(...) / extent` (`aten.div.Tensor`), a quotient of (1), and
  write it with `/` again. Both read, not run: no tcgen05 kernel was
  launched for this entry.
- Since: (1) and (2) on CuTe since `div.full.f32` became the default
  (aaf24f4d9, #4462), and on Triton on `main` when the entry was added,
  as (3) was.
- Why deferred: (1) and (2) are the default numerics of every fp32 `/`
  on both backends. Closing them is the IEEE division as the default
  (`cute_exact_division` on CuTe, about nine more instructions per
  division that its hoist does not take, the reverse of #4462;
  `tl.div_rn` on Triton) with a Python-number divisor kept a division.
  `AGENTS.md` leaves a change to the numerics of fp32 `/` to the user,
  and it changes the generated code and the timing of every kernel that
  divides, which takes measurements on an idle GPU to judge. Rounding
  only the reader (`add.rn.f32`) stops the contraction and leaves (2).
  Rounding only the quotients that an add or a subtract reads leaves the
  stored, multiplied, compared and truncated ones of (2), and it has to
  be decided once for a quotient: a reduction that runs in a loop of its
  own is generated from a copy of the division, and a quotient that this
  reduction and a subtract both read must not get two values. (3) The
  staged epilogue is part of the fused GEMM, whose code and results the
  rounded statistics leave as they are: the rounded division there
  replaces a product of the form eager's CUDA `torch.mean` has, or a
  `/`, in the epilogue of kernels that are tuned and timed, and judging
  it takes tcgen05 launches and timings on a B300-class GPU.
- Pinned by: `test/test_cute_tcgen05_staged_epilogue.py::test_staged_epilogue_guards_amin_mean_int64_target_and_ewg_refusal`
  (the staged mean's product with the reciprocal, (3)); none for (1) and
  (2).

## cute-float-sum-in-one-chain-per-thread

- Area: the CuTe backend's float `sum` reductions where one thread adds
  many lanes: a rolled reduction (`reduction_loops`; the `{name}_acc`
  accumulator that `LoopedReductionStrategy.codegen_reduction` names and
  `CuteLoopedReductionEmitter` adds the lanes to) and a lane loop over a
  tile wider than its threads (`{name}_lane_acc`, `lane_loops/split.py`),
  at a config with few threads along the reduced dim. That count is the
  config's and the kernel's: the block a reduction shares with the other
  loops of its row, as in the reproducer, or a searched `num_threads`.
- What is wrong: the thread holds one scalar fp32 accumulator and adds
  every lane of every trip to it in sequence, so a row of `n` elements on
  `t` threads is `t` chains of `n / t` adds, and the rounding error grows
  with the chain. For a `[8192, 262144]` bf16 `x` and fp32 `row_sum_out`
  and `prob_sums` of 8192 elements:

      m, n = x.shape
      block_n = hl.register_block_size(32, n)
      for tile_m in hl.tile(m):
          vals = x[tile_m, :].to(torch.float32)
          row_max = torch.amax(vals, dim=-1)
          row_sum = torch.sum(torch.exp(vals - row_max[:, None]), dim=-1)
          row_sum_out[tile_m] = row_sum
          acc = hl.zeros([tile_m, block_n], dtype=torch.float32)
          for tile_n in hl.tile(n, block_size=block_n):
              probs = torch.exp(x[tile_m, tile_n].to(torch.float32) - row_max[:, None])
              acc = acc + probs / row_sum[:, None]
          prob_sums[tile_m] = torch.sum(acc, dim=-1)

  The full-slice reductions share the row's block with the loop that
  tiles the same dim by 32, so at the default config
  (`block_sizes=[32, 1]`, `reduction_loops=[4096]`) the kernel launches
  `block=(32, 32, 1)`: 32 threads along the row, each adding 128 lanes in
  each of 64 trips, 8192 adds a thread. `row_sum_out` is then 4.6 from
  eager's at 2.27e5 and 8.9 at 2.62e5 on rows of nearly equal values
  (`x[:, 1::2] = -0.3125` over zeros, and `1e-4 * randn`: the
  better-benchmark audit's `two_level_columns` and `g_tiny_1e-4` inputs
  of `amax_sum_sum_4325c394b077`; 2.0 and 3.4 times the harness's gate of
  1e-5 of the largest value), where eager is 0.04 and 0.05 from the
  float64 sum; measured on a GB300. The first three statements of the row
  loop alone, without the second loop, launch `block=(1024, 1, 1)` at
  their default config: 1024 threads of 256 adds, 0.14 and 0.03 from
  eager, inside the gate. The Triton backend is 0.08 and 0.03 from eager
  on both kernels (0.03 and 0.01 of that gate). The terms are positive,
  so the sum's condition number is 1: the error is the chain's, not the
  input's.
  `benchmarks/cute/better_benchmark/PORTING.md` ("Long split sums") works
  around the same accumulator with fp64 in one port.
- Since: on `main` when the entry was added.
- Why deferred: the fix is another accumulation structure in the
  emitters (a trip's lanes into a partial and the partial into the
  accumulator, and a one-trip fold of more than about 128 lanes in
  chunks). It changes the generated code and the last bits of every CuTe
  kernel whose thread adds more than one lane a trip, the statement forms
  that the lane passes match (lane pairs, vector widths, lane unroll, the
  reduction sequences), and the time of the reductions, which takes the
  CuTe lanes and measurements on an idle GPU to judge.
- Pinned by: none.

## cute-reduction-in-a-serial-loop-inside-the-lanes

- Area: the CuTe backend, a reduction over a dim of a tile in a device loop
  inside the tile, where a thread holds several of the tile's elements
  (`CuteReductionEmitter._lane_reduce_marker_unsupported`); a half of `hl.split`
  with one element a row too (`x[rows, :].reshape([rows, 1, 2])`).
- What is wrong: the lanes of a thread run around the device loop, so the
  reduction has the elements of one lane only:

  ```python
  for rows, cols in hl.tile([n, d]):
      v = x[rows, cols]
      for _ in range(2):
          v = v - v.sum(0, keepdim=True)
      out[rows, cols] = v
  ```

  `x = torch.arange(32.0).view(8, 4)` at `block_sizes=[4, 4]`,
  `num_threads=[2, 4]`: column 0 of the first tile is 0, 0, 0, 0 for 48, 52,
  56, 60, on an H100. `mean` and `amax` are wrong too, on a B200, and so is a
  result that the loop stores. With a thread per row they are right.
- Since: on `main` when this entry was added.
- Why deferred: with a `_helion_lane_reduce` marker there, all of these are
  right or refused. But sums that are right today are then refused: `acc = acc +
  x[r, tile].sum(0)` in a loop inside `for tile in hl.tile(m)`, where `acc` adds
  up the lanes' shares. To tell them apart, the passes that place the lane
  loops have to know which results a loop around the lanes adds up.
- Pinned by: none.

## rolled-branch-runs-once-per-chunk

- Area: `ReductionRoller`, every backend, a branch that uses a row in one of its
  arms, with `reduction_loops` set (the default for long rows).
- What is wrong: the loop over the row's chunks runs the whole `if`, so the other
  arm runs once a chunk as well. What it does not do along the row it does again:

  ```
  for r in hl.tile(y.size(0), block_size=1):
      if x[0, 0] < 0:
          y[r, :] = y[r, :] * 2
      else:
          hl.atomic_add(p, [0, 1], 1.0)
  ```

  With 5 rows of 24 columns and `reduction_loops=[8]`, `p[0, 1]` is 15 for 5
  (GB300, Triton and CuTe, `main` at c7a9c07a9). An arm that stores a number it
  loaded is wrong as well where the loop changes that number between two trips:
  `p[r, 0] = y[r, 3]`, with `y[r, :] = y[r, :] + 1` behind the `if`, is off by
  one on Triton. CuTe refuses that one. The default config of these rows is right.
- Since: on `main` when the entry was added.
- Why deferred: many such arms are right, because doing them again changes nothing
  (a store of a number, a maximum). Which ones takes the loads and stores of each
  path through the branch, and those of the whole loop. A row that stays
  persistent instead does not compile on Triton above 2**20 columns.
- Pinned by: none.

## number-as-long-as-a-rolled-row-takes-its-chunk

- Area: `CompileEnvironment.resolve_block_id` in kernels with `reduction_loops` set (the
  default for long rows), Triton (Gluon and TileIR were not run). CuTe is right.
- What is wrong: a value has a second dim whose size the kernel gives as a number, and
  that is the length of a rolled row. The number is taken for the row, so the dim has the
  lanes of one chunk:

  ```python
  for r in hl.tile(x.size(0)):       # x: 8 x 64 random integers (fp32), s: 8 x 64
      s[r, :] = x[r, :, None].expand(-1, -1, 64).sum(-1)
  ```

  At `block_sizes [1]`, `reduction_loops [8]`, 501 of 512 elements of `s` are wrong
  (H100): `s[0, j]` adds up 8 copies of `x[0, j % 8]`, of `x[0, j % 8 + 8]` and so on for
  all 8 chunks, and not 64 of `x[0, j]`. The default config is wrong from 1,024 columns on
  (8,024 of 8,192 elements, chunks of 128).
- Since: on `main` when the entry was added (003ebefee).
- Why deferred: the number needs a dim of its own in the tile, and placement, masks and
  loops of every backend find the block of a dim by its size. Keeping the row whole instead
  refuses kernels that are right today: `.sum((1, 2))` of such a value is right in chunks,
  where two of these errors cancel, and with 2,048 columns it does not compile whole.
- Pinned by: none. `ReductionRoller.computes_the_same_rolled` keeps such a row whole beside
  a wider one that rolls (`test/test_rolled_reduction_stores.py::test_a_row_stays_whole_beside_another_one_if_its_loop_may_differ`).

## narrower-row-stays-whole-in-tiles-that-are-too-large

- Area: `DeviceIR._pin_unplaced_followers`, Triton (Gluon and TileIR share the rule and
  were not run), kernels with two rows of which one body stores a single value along the
  wider one and also goes along the narrower one.
- What is wrong: the narrower row stays whole, and its tile can have more than 2**20
  elements, which Triton refuses. So no config compiles:

  ```python
  for r in hl.tile(x.size(0)):       # x: [8, 512, 4096]
      if x[0, 0, 0] < 99:
          out[r, :] = x[r, :, :].sum(-1)
      else:
          hl.atomic_add(z, [r], x[r, 0, 0])
      p[r, :] = y[r, 0][:, None].expand(-1, y.size(1))
  for r in hl.tile(y.size(0)):       # y: [8, 1024]
      s[r, :] = y[r, :] * 2
  ```

  A loop over the 512 would run the `else` once per chunk. Such rows stay whole
  (`ReductionRoller.computes_the_same_rolled`), also where nothing takes the `else`. The
  same with `first = y[r, 1] + 0.0; first += 1; z[r] = first` and the sum without a branch
  in place of the `if` and its `else`. With static shapes, at `block_sizes=[1, 1]`,
  `reduction_loops=[8, None]`, both were right before #5988 (H100).

  The row stays whole as well
  - with `static_shapes=False`, as the binding also serves calls whose rows fit in a tile;
  - if a tunable sets the block size, which then counts as 1, as
    `block_size=helion.next_power_of_2(rows)` with a `rows` of two or more;
  - if the only tile that is too large has up to 2**22 elements and is that of a store or
    an atomic for whose value `trace_pointwise_chain` finds a chain, as for
    `o[r, :, None] * d[None, None, :]`, which `epilogue_subtile` may cut in four.

  Where it rolls, the kernel's other rows do so by the same rule. A wider one stays whole
  beside `z[r, 1, :] = z[r, 0, :] + 1` if `z` overlaps itself, and with more than 2**20
  elements that refuses the kernel.

  And an export refuses a config that rolls such a row, as it asks no call whether two
  tensors overlap.
- Since: #5988 (2d7be890c).
- Why deferred: a loop over such a row is wrong in other kernels
  (`rolled-branch-runs-once-per-chunk`, `loop-beside-an-update-in-place`), and telling
  the two apart takes the fixes of those entries. With dynamic shapes each call would
  have to ask for the size of its rows, and two bindings of a kernel that do not read the
  same facts of a call trace it again each time.
- Pinned by: `test/test_rolled_reduction_stores.py::test_a_row_that_stays_whole_ignores_its_chunk`,
  `::test_two_rows_stay_as_they_were_with_dynamic_shapes`,
  `::test_a_wider_row_stays_whole_if_its_loop_may_compute_something_else`.

## cute-stack-takes-one-member-beside-as-many-rows

- Area: the CuTe backend's lowering of `torch.stack` (`cute/cute_reshape.py`), for a
  stack along a row in a tile of as many rows as the stack has members.
- What is wrong: each column takes the member of its own place. The place is looked
  up by the length of the stack among all blocks, and the tile has that length too.
  So no thread is taken for it, and every column gets the first member:

  ```
  for r in hl.tile(x.size(0)):
      p[r, :] = torch.stack([x[r, 3], x[r, 2], x[r, 1], x[r, 0]], dim=1)
  ```

  With 4 x 4 of fp32, 12 of the 16 elements of `p` are wrong at the default config,
  with 8 members and rows 56 of 64, with 16 of each 240 of 256 (GB300, `main` at
  c7a9c07a9). With 3 or 32 rows it is right.
- Since: on `main` when the entry was added.
- Why deferred: the place in the stack has to follow the row that the store writes,
  which the lowering of the stack does not see. That needs a coordinate that the two
  share, as ranges have one.
- Pinned by: none.

## tril-counts-rows-from-the-start-of-its-tile

- Area: `torch.tril` and `torch.triu` of the rows of a tile. Seen on Triton and CuTe;
  the decomposition that gives it is shared by every backend.
- What is wrong: PyTorch's decomposition compares the columns with
  `torch.arange(rows)`. The rows are those of one tile, so each tile counts from 0:

  ```
  for r in hl.tile(x.size(0)):
      p[r, :] = torch.tril(x[r, :], 0)
  ```

  With 512 x 512 ones the default config gives 130,048 wrong elements on Triton and
  122,880 on CuTe (H100, `main` at c7a9c07a9), `torch.triu` as many. With one tile of
  all rows both are right.
- Since: on `main` when the entry was added.
- Why deferred: the fix belongs into the decomposition, which every backend uses. It
  has to add the start of the tile to the number of the row, so it changes the code of
  kernels that are right today as well, those with one tile of all rows, on Pallas and
  Metal too. To judge that takes a TPU and a Mac. The change that found the defect is one
  of the reduction loops and does not touch the tracing.
- Pinned by: none.

## cute-quotient-of-an-index-below-zero

- Area: the CuTe backend with nvidia-cutlass-dsl 4.8.1 and 4.9.0, a floor
  quotient or C's remainder of an int32 index plus an offset below zero, or a
  quotient or a remainder of an index by a divisor below zero, in a loop over
  the elements of a thread that stays a loop.
- What is wrong: some of the quotients of a sum below zero are one too low.
  In

  ```python
  for tile_n in hl.tile(192):
      i = tile_n.index
      out[tile_n] = (x[:, tile_n] + ((-60 + i) // 8).float()).sum(0)
  ```

  with a `[24, 192]` x of fp32 zeros, 37 elements of `out` are 24 too low at
  `block_sizes=[32]`, `num_threads=[2, 8]` and 21 at `block_sizes=[64]`,
  `num_threads=[8, 8]`, `reduction_loops=[8]` (H100, GB300). The same elements
  are as far off for `(i + n) // 8` with an argument `n` of -60 and for
  `torch.div(-60 + i, 8, rounding_mode="trunc")`, and 192 too high for
  `torch.fmod(-60 + i, 8)`. `(i - 60) // 8` and `(-60 + i) % 8` are right, and so
  are the default config and the first twelve start configs of this kernel.

  The DSL alone does it as well, for a divisor of 7 too. In
  `for lane in range(16): i = base + lane` it computes `(i + -60) // 8` as -8
  for i = 5, not -7: its PTX takes the remainder of the first lane and counts
  on from there, back to zero at 8, which holds from zero on only.

  With a divisor below zero, indices from zero on are wrong as well. In
  `for t in hl.tile(1, 8193): out[t] = torch.fmod(t.index, -8)` the first start
  config has 1024 wrong elements for fp32 and 4608 for fp16 (GB300), and there
  are such for `t.index // -8` and `(-61 + t.index) % -8`. Without a search the
  elementwise kernels that take a quotient of an index run one element per
  thread (`divides_an_index`), which is right.
- Since: on `main` when the entry was added.
- Why deferred: the defect is in the DSL. To print `x + -60` as `x - 60`
  does not help an offset that is below zero at the launch only, and a
  quotient of another form changes the code of every kernel that has one.
- Pinned by: none; for the default of elementwise kernels
  `test/test_cute_pointwise_defaults.py`,
  `test_quotients_of_indices_keep_single_elements`.

## cute-ptxas-lost-quotient

- Area: the CuTe backend on GB300 (sm_103a) with ptxas 13.4.59, which
  nvidia-cutlass-dsl 4.8.1 and 4.9.0 embed, at -O2 and -O3 (its default),
  for a thread that runs 32 lanes without a loop and splits a flat index
  into `i // 385` and `i % 385`.
- What is wrong: some lanes store to a wrong column. The PTX is right. This
  kernel, with `static_shapes=True`,

      for m, n in hl.tile([385, 511]):
          value = x[m, n].to(torch.float32)
          largest = torch.maximum(value, y[n, m].T)
          out0[m, n] = largest
          out1[m, n] = largest > 0
          out2[m, n] = (-value).to(torch.int32).to(torch.uint8)

  has a column-major float64 x, a row-major float32 y, and row-major outputs
  of float32, bool and uint8. At `block_sizes=[128, 256]`,
  `num_threads=[4, 256]`, `loop_orders=[[1, 0]]`, `flatten_loops=[True]`,
  `cute_vector_widths=[16, 16]`, `cute_lane_unroll=16`,
  `cute_proven_bounds=True` and `cute_fmnmx_extrema=True`, about 24,800
  elements of out0, 18,500 of out1 and 24,300 of out2 are wrong, of 196,735
  each, for normal random inputs times 40, on `main` at 829f652d5 with
  either DSL. At -O1 and -O0 (`cute_ptxas_opt_level`) all launches were
  right. In four of the 32 lanes ptxas computes the column again before the
  store, but without its multiplication, and shifts the remainder instead:

      // PTX, i = 32 * thread + lane
      mul.hi.u32 %r156, %r155, 1427937179
      shr.u32    %r39, %r156, 7            // n = i // 385
      mul.lo.s32 %r157, %r39, 385
      sub.s32    %r38, %r155, %r157        // m = i % 385

      // -O3
      IMAD.HI.U32 R14, R15, 0x551c979b, RZ
      SHF.R.U32.HI R14, RZ, 0x7, R14       // i // 385
      IMAD R14, R14, -0x181, R15           // m
      SHF.R.U32.HI R16, RZ, 0x7, R14       // m >> 7, stored as n

  `cute-ptxas-lost-spill` is another event: there a value loaded back from
  the stack is overwritten.
- Since: on `main` when the entry was added; seen at ebd2f0080 as well. The
  default config is right, and a search drops the config when its outputs
  differ from the default's. A config that somebody names is not checked.
- Why deferred: the defect is in ptxas. -O1 is right here, but it changes the
  code and the timing of every CuTe kernel. A form of `//` and `%` that keeps
  ptxas from computing the quotient again has not been tried.
- Pinned by: none.

## triton-tf32-operands-truncated

- Area: FP32 dots of the Triton backend with `dot_precision="tf32"`, its
  default.
- What is wrong: `tl.dot(a, b, input_precision="tf32")` hands FP32 words to
  the tensor core, which drops the low 13 bits of each. `torch.matmul` rounds
  to the nearest TF32 number. For

      for i, j in hl.tile(out.shape):
          out[i, j] = hl.dot(x[i, :], w[:, j])

  with x and w of 64 x 64 and uniform in [0, 1), the norm of the error
  against FP64 is 6.5e-4 of the norm of the product on a GB300. `x @ w` in
  eager mode with TF32 allowed has 4.4e-5, and so has the CuTe backend.
- Since: on `main` when the entry was added.
- Why deferred: the results of every FP32 product of the default backend
  would change, and each word costs a conversion. This is for the maintainers
  to decide. `(x.to(tl.int32, bitcast=True) + 4096) & -8192`, cast back, is a
  finite block rounded.
- Pinned by: none. `run_triton(..., rounded_operands=True)` in
  `helion/_testing/cute_mma_dag.py` rounds the operands of a reference.

## cute-tensor-core-dataflow-tf32-operands-truncated

- Area: FP32 dots of the CuTe backend with `cute_mma_dag="tcgen05"` and
  `dot_precision="tf32"`.
- What is wrong: the tensor core reads the operand tiles of these dots, or
  the accumulator of a dot before, as FP32 words and drops the low 13 bits
  of each. The warps' MMA of the same loop (`cute_mma_dag="warp"`) reads
  rounded words, so the error of one kernel depends on its config. For

      for i, j in hl.tile(out.shape):
          acc = hl.zeros([i, j], dtype=torch.float32)
          for k in hl.tile(x.size(1)):
              acc = torch.addmm(acc, x[i, k] * s[i, k], w[k, j])
          out[i, j] = acc

  with x and s of 512 x 128 and w of 128 x 256, uniform in [0, 1), and
  `block_sizes=[64, 64, 64]`, the norm of the error against FP64 is 6.8e-4 of
  the norm of the product with `"tcgen05"` on a GB300, and 3.7e-5 with
  `"warp"`, as in eager mode.
- Since: on `main` when the entry was added.
- Why deferred: the tiles reach shared memory in several ways. TMA can round
  on its way, the threads that write the others have to, and tensor memory
  cannot be rounded in place.
- Pinned by: `test/test_cute_mma_dag_tcgen05.py`,
  `test_region_programs_match_the_triton_backend`, which compares with
  Triton's truncated operands.
