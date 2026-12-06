# Known Gaps

Defects that are on `main`, that someone found, and whose fix was deferred
because it would be too large a change (`AGENTS.md`, Fix What You Find). An
entry is a defect that can be reproduced from what it says: a wrong result,
a crash or an internal error on a valid program, memory read or written
outside a tensor, or a false fact in an analysis that later decisions read.
A limit is not a gap: a dtype or a form that a backend declines with its own
error, an optimization that does not cover a form, a search that spends a
candidate it could have skipped. The list is no wish list, and no reason to
leave a defect alone: a gap whose fix turns out to be small is fixed, and
its entry goes.

Who edits the list:

- Whoever defers a defect adds its entry and names it in the reply to the
  user; `AGENTS.md`, Fix What You Find, says in which commit. The reviewers
  check an entry with the commit that adds or edits it, and do not raise a
  listed gap against a change that leaves it as it is. A `Deferred:` review
  note cites the entry by its heading (`AGENTS.md`, Answering the findings).
- The commit that fixes a gap removes its entry. A commit that narrows a
  gap, or that learns more about one, updates its entry: an entry is true at
  the commit that holds it.

Entry format: a `## slug` heading (lowercase words joined by hyphens), then
these labelled lines.

- Area: the component, and the backends or configs that reach the defect.
- What is wrong: the exact form, with a reproducer of a few lines where one
  exists (the statements that matter, and the loops they stand in), and what
  was measured where.
- Since: the change that introduced it when that is known; otherwise that it
  was on `main` when the entry was added.
- Why deferred: what a fix would take.
- Pinned by: the tests that hold the current behavior, or none.

## host-tensor-under-a-device-name

- Area: device code that gives a tensor of the host a name (`w = y` inside
  the `hl.tile` or `hl.grid` loop, a tuple target, the element of a static
  loop over a tuple of tensors) or reads one out of a host list under a
  name, and then uses the name; every backend.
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
     of the tensor (`w.stride(0)`, `w.is_contiguous()`, `w is y`,
     `id(w)`, `torch.Tensor.stride(w, 0)`, `getattr(w, "stride")`), in
     the body of an inner loop and in the arm of a branch as well, which
     the tracer hands a copy of each value bound outside. These reads
     stay on a copy:
     - through a name with a second binding, or assigned from one. With
       `a = x[tile]`, `o = x[tile] + 1`, `w = a` and then
       `for _ in hl.grid(2): if x[0] > 100: w = o` (never taken),
       `if w is a:` takes the else arm; and in
       `for _ in hl.grid(2):` the body `if w is a: ...` followed by
       `w = o` takes the else arm on both trips, where eager takes the
       true arm on the first.
     - in a Python function of the kernel's module called with the name
       (`def first_stride(t): return t.stride(0)`, then
       `out[tile] = x[tile] + first_stride(w)` with `w = y`), and of a
       view of the name (`w.t().stride(0)`): with every second element
       of a tensor as `y`, each adds 1 where eager adds 2, 8 of 8
       elements, and is right with `y` in place of `w`.
     - `w.storage_offset()` is 0 whatever the tensor's offset: with
       `y = torch.arange(10.0)[2:]` the kernel adds 0 where eager adds
       2, and it is right for a tensor that starts its storage. With
       static shapes that is the tensor's own read: the code computes
       with the constant 0 whatever view a call passes, in the loop and
       in a host statement alike. Without static shapes the tensor's
       own read in the loop does not bind (`InductorLoweringError`, "no
       origin found") and a host statement is right. Of 590 cells that
       read the tensor's own offset in 59 ways (5 inputs, both shape
       modes), 190 are right, 224 wrong and 176 raise at `main`
       9f249f95a, with Triton's code in its CPU interpreter and CuTe's
       on a CPU model of its threads.
     Run in Triton's CPU interpreter, on CuTe's thread simulator and
     under pallas-interpret, with static shapes and without (the view
     with static shapes).
- Since: on `main` when this entry was added.
- Why deferred: #5234 follows a name only where one assignment dominates
  its reads, its source stays fixed and every live use of the copy is
  covered. Beyond that, for 1 to 3 the fix changes what the tracer binds
  for a name (the tensor in place of the copy, and a join of what a
  branch or a loop binds), or resolves a copy to its tensor at the bind
  from the record that `_new_var` and `_phi` keep
  (`CompilerState.ssa_inputs`), which the tile-dependency analysis reads
  to tell allocations apart. Both change which programs bind and what
  every later pass is handed: a built version of the first passed the
  CPU lanes and refused the kernels
  of `test/test_tile_dependency.py::TestTileDependency::test_ssa_copies_keep_allocation_identity`
  and `test/test_distributed.py::TestDistributedTileDependencies::test_peer_view_ssa_copies_keep_their_owner`,
  which read a name in an inner loop and rebind it there. A drafted
  version of the second (not in the repository), which also handed out
  what a branch or a loop binds, failed at its first reading: two kernels
  that are right on `main`, a static loop's element bound again inside a
  branch or an `hl.grid` loop, no longer compiled, and a stride read
  through a name of two tensors was wrong where `main` raises. Judging
  the fix takes tables of its own against that model. For 1, a local
  fix was built and run on 9252655f2 with the commit that added this
  entry: leaving a placeholder's copies, and the copies of such copies,
  to dead-code elimination. It removed the copies of a dropped prefetch,
  but not of one in an arm, whose own copy of its operand reads them;
  it deleted a copy that a loop's renaming keeps alive: with
  `s = torch.tensor(7.0)`, `v = x[0]`, then
  `for _ in hl.grid(2): v = s`, then `hl.store(out, [tile], v)` stored
  `x[0]`, wrong in 8 of 8 elements in Triton's CPU interpreter and on
  CuTe's thread simulator, where the kernel fails at the launch without
  it; and where a stride is read from the copy (`w = y` with every
  second element of a tensor as `y`, then
  `out[tile] = x[tile] + w.stride(0)` in an arm or an inner loop), the
  kernel ran and added 1 where eager adds 2, 8 of 8 elements, where it
  fails at the launch without it. A rule that removes only the dead
  copies has to know every loop's and branch's renames and which
  metadata reads keep a copy, the bookkeeping of forms 2 and 3. For 2,
  applying #5234's metadata rewrite to a kernel whose planned uses are
  all metadata reads changes the generated code of such kernels that
  compile today, in upstream's resolver, which the commit that added
  this entry does not touch (#5234 keeps them on the existing path on
  purpose). A refusal at code generation is no fix for 1 and 2: it
  would decide there what the backend's compiler decides, whether a use
  in a side of an `if` is compiled, which is why the commit that added
  this entry names the tensor at the launch. For 5, a name with
  a second binding holds another value on each trip of a loop, and the
  tracer reads a body once: following such a name needs the join of
  forms 1 to 3, whose draft folded `if a is b:` in a loop that rebinds
  `a` to the first trip's answer. A module's function runs unseen by
  the tracer: handing it the tensor in place of the copy hands the
  tensor to every operation made there, the first way of forms 1 to 3.
  A view of the name is a node that the tracer makes from the copy, with
  the copy's layout: its read is right only once the copy is laid out as
  the tensor is, a change to every copy that `_new_var` makes.
  Reading the storage offset at each call is not a local change. A
  drafted fix (the read as a host scalar with an origin, as a stride is
  read) gave every kernel that reads the offset one more argument and
  made the offset a value of the call wherever `main` has a constant: a
  root tile's begin on Pallas went from an error to a wrong result (4
  cells), `float()` of the offset turned a kernel that is right at
  offset 0 into an error and `int()` an error into a wrong result (1 and
  2 cells), and with those mended 13 right cells still became wrong or
  an error and 2 errors wrong results where the tracer needs a number (a
  block size, `bool()`, a ternary in the loop, a host `range`,
  `hl.arange`, `max`, a device factory's size, `hl.specialize`), each
  needing a rule of its own; and a function that the kernel calls is run
  on the traced tensor, so its read stays the constant 0 under static
  shapes. Until the tensor's own read is a value of the call, a name
  keeps the copy's 0, the tensor's own value under static shapes.
- Pinned by: `test/test_unloaded_host_tensors.py::test_a_rebound_item_of_a_host_list_still_keeps_its_first_tensor`
  (form 3 with the branch, in Triton's CPU interpreter),
  `test/test_unloaded_host_tensors.py::test_a_copy_that_only_a_dropped_prefetch_takes_has_an_entry`
  (form 1, CuTe's and Pallas's code) and
  `test/test_unloaded_host_tensors.py::test_the_record_names_an_inner_loop_or_a_branch_by_its_words`
  (form 2's record on the four backends).

## cute-topk-store-mask-without-a-thread-for-its-flags

- Area: compiled kernels, CuTe backend: a `torch.topk` output stored under
  an `extra_mask` with a flag per stored column, where the flags vary along
  the row with no load below them, through a statement that `_flag_sources`
  (`helion/_compiler/cute/topk_store_mask.py`) does not place and whose
  value is not computed when the kernel is compiled (a scan of a fill, a
  scan of an `hl.arange`), and the store has no thread that holds both a
  column's flag and its selected value.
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
- Why deferred: both ways to close it are larger than the fix that left it.
  Computing a column's value on the thread that holds its flag means
  addressing the rank-sort selection by the lane of the stored row instead
  of the sorted dim's: another lane model for the top-k store
  (`_cute_topk_store_index_exprs` and the selection it reads), which changes
  the code of every top-k store. Refusing takes knowing that the flags
  vary. With no load below the statement, that is a model of what the
  statement does to a column (a scan of a fill or of a range varies, the
  same scan compared with 0 does not): an interpreter for every statement
  that is no ATen operation. A refusal without it takes the masks with one
  flag per row behind the same statements, which compile and are right
  today.
- Pinned by: the store without a guard that the kernel above and the scan of a
  range compile to, in
  `test/test_cute_selection_network.py::test_topk_store_keeps_its_code_where_no_thread_has_an_unplaced_flag`.

## cute-surplus-threads-on-a-narrower-root-row

- Area: compiled kernels, CuTe backend: a kernel of several root loops in
  which one root has a full slice that no reduction reduces (`second[s, :]
  = y[s, :] * 2`) and another root's row puts more threads on the same
  thread axis of the launch. Reached where the narrower row has no mask
  that stops those threads: static shapes, with a power-of-two length or
  a rolled row whose length is a multiple of its trip.
- What is wrong: root loops share one launch, the per-axis maximum of
  their thread shapes. A full slice lays its row on T threads of one axis
  and indexes it `thread_idx()[axis] + lane * T`. Where another root makes
  that axis wider, the threads from T on run the row's statements too,
  each from its own thread index, and nothing holds them off. A tile keeps
  its thread mask under a wider launch; a reduction strategy does not: the
  persistent one elides the mask of a static power-of-two extent, the
  rolled one that of a multiple of its trip, and the launch check
  (`_reject_multi_root_reduction_surplus`,
  `helion/_compiler/cute/backend.py`) refuses only the rows that a
  reduction reduces. With `x`, `first` of 10 x 32, `y`, `second` of
  64 x 16, static shapes and the default config:

  ```python
  for r in hl.tile(x.size(0)):
      first[r, :] = x[r, :] * 2
  for s in hl.tile(y.size(0)):
      second[s, :] = y[s, :] * 2
  ```

  the launch is `block=(32, 1, 1)`, and the second root indexes its row by
  `indices_3 = cutlass.Int32(cute.arch.thread_idx()[0])` without a mask.
  Threads 16 to 31 load and store columns 16 to 31 of a 16-column row: the
  next row's elements, with that row's own values, so that `second` is
  eager's, and behind the last row 16 elements outside `y` and outside
  `second`. On a CPU model of the launch (every thread of every block
  runs the generated code, the tensors in sentinel buffers) 1,024 loads
  and 1,024 stores have a column past the row, 16 of each are no element
  of their tensor, and 16 sentinel elements behind `second` are
  overwritten. A store into part of a wider output is wrong as well: with
  `x`, `first` of 2 x 32, `y` of 3 x 16, `second` of 3 x 24 and
  `second[s, 4 : y.size(1) + 4] = y[s, :] * 2` in the second loop, 20 of
  the 72 elements of `second` differ from eager's on that model, in
  columns that the statement does not name.

  On that model, at the commit that adds this entry, over kernels of two
  and three root loops with such rows
  (shapes, block sizes, thread counts, rolled rows, vector widths,
  atomics, statements of other kinds, values with a literal dim; 20,135
  cases, 16,266 of which compile): 3,385 have an access with a coordinate
  outside its dim, each of them an access outside its tensor, 2,830 a
  store outside it; 2,887 of them store eager's values and 498 do not.
  The model runs the blocks, and the threads of a block, in a fixed
  order. In 367 of the 2,887 (and in 188 of the 498) an element of an
  output is stored by several threads with unequal values, and the
  value that stays is the one this order leaves, eager's in the 367; on
  a device the order of the stores would decide such an element.
  `cute-free-range-load-stored-along-a-symbolic-slice` has one such
  kernel with its stores. None of these kernels was run on a device:
  each has an access outside its tensor.
  Over `torch.topk` stores under an `extra_mask` beside another root
  (2,900 cases, 1,431 of which compile): 270, each with an access outside
  its tensor, 33 with a store outside it, 7 with other values than
  eager's. Every one of these cases has static shapes and is out of
  bounds on `main` as well. The counts are those of the commit that adds
  this entry; `main` has 3,642 and 284 such cases, and the others are
  refused at that commit.
- Since: on `main` when this entry was added.
- Why deferred: holding those threads off is no mask in one place. It
  alters the generated code of programs that work today, and judging it
  takes measurements of its own. Whether a row is narrower than its launch
  axis is known when every root's body exists: the kernel has to be
  generated, judged by the launch check and generated again with the row
  masked. A mask is right only under statements that follow a row's mask:
  that takes a list of the statement kinds the mask was run against, a
  refusal for a row without a bounds mask under any other statement, and
  other lowerings for two stores that address a row by lanes that are not
  its own (a `torch.topk` store, the store of an `hl.split` view). So
  every kernel of several root loops with such a row gets other code (a
  mask, a second generation, scalar lanes where the row was one vector for
  each thread), and kernels that compile today are refused, some of them
  right: the two sets of cases above are what judging that took.
- Pinned by: none.

## cute-two-rows-of-one-root-on-one-thread-axis

- Area: compiled kernels, CuTe backend: a kernel of several root loops in
  which one root has two full slices on threads (`second[tile, :, :] =
  y[tile, :, :] * 2`) and one of the two is as long as a full slice of
  another root. Static and symbolic shapes.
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

  On that model, over kernels of two and three root loops (the 20,135
  cases of `cute-surplus-threads-on-a-narrower-root-row`), 997 cases that
  compile store other values than eager's for this reason, on `main` and
  on the stack that adds this entry: 609 in bounds (198 with static and
  411 with symbolic shapes) and 388 with static shapes that also have an
  access outside their tensor, the threads past a narrower row of that
  entry.
- Since: on `main` when this entry was added.
- Why deferred: the fix is a dataflow analysis with its own tables, a
  project of its own. The two rows cannot simply be refused: kernels
  whose rows meet only in values that are one number along both are
  right today and have to keep compiling. A launch check therefore has
  to decide, for every value over both rows, whether it may vary along
  one of them, through every operation, assignment, branch and loop of
  the kernel. A refusal was built that way and measured (the 997 cases
  refused, no right case of 23,161 refused), and it refused right
  kernels that no table held in two review rounds: first a row that a
  reduction had dropped, then a value behind a plain assignment, a loop
  or a branch. The other fix, a thread axis for each of the two rows,
  changes the launch shape and the generated code of every such kernel.
- Pinned by: none.

## cute-two-slices-of-one-store-on-one-reduction-dim

- Area: compiled kernels, CuTe backend: a store whose subscript has two
  full slices of one length while the stored value's shape does not show
  one block on two dims. Reached with symbolic shapes by a value with a
  literal dim as long as the row beside it, and with static and with
  symbolic shapes by a number stored through index tensors where a full
  slice and the dim left behind the index have one length.
- What is wrong: slices of one length share a reduction dim, also where
  their size expressions are equal only at the sizes the kernel was
  bound at (`CompileEnvironment.allocate_reduction_dimension`), and the
  store indexes both dims of its target with that dim's one lane
  coordinate. With `y` of 3 x 32, `second` of 3 x 32 x 32 and symbolic
  shapes, in a kernel of this one loop:

  ```python
  for tile in hl.tile(y.size(0)):
      second[tile, :, :] = y[tile, :].unsqueeze(-1).expand(-1, -1, 32) * 2
  ```

  the generated store uses one coordinate, `indices_1`, for both sliced
  dims of `second`, a diagonal: 2,976 of its 3,072 elements differ from
  eager's on a CPU model of the launch (every thread of every block
  runs the generated code), with the default config and with
  `block_sizes=[1]`. With symbolic shapes the literal 32 names no block,
  and the check of a store's subscript (`_check_store_target`,
  `helion/_compiler/cute/repeated_block_ids.py`) counts tiles and tensor
  indices, no full slice. Behind a first root loop `first[tile, :] =
  x[tile, :] * 2` over `x` of 2 x 32, 2,976 are wrong as well, and
  with static shapes that kernel is refused, because the value's own
  shape repeats the block ("tile shape [u2, u1, 32] binds block id 1 to
  two axes of one tensor"). On that model, over the 20,135 cases of
  `cute-surplus-threads-on-a-narrower-root-row`, which all have a first
  root loop, 210 cases store other values than eager's for this reason,
  on `main`
  and on the stack that adds this entry: seven forms of a value with a
  literal dim (among them expanded, created and selected values), each
  with symbolic shapes; every such case that compiles is wrong.

  A number has no shape that could repeat a block, and reaches the
  defect at the default config, with static shapes too. With `out` of
  2 x 2 x 3 x 2 and `cols = [0, 1]`, inside
  `for tile_r, tile_c in hl.tile([out.size(1), cols.size(0)]):`, the
  store `out[:, tile_r.index[:, None], None, cols[tile_c][:, None]] = 7`
  writes 8 of its 16 elements on that model, `out[0, :, 0:2, 0]` and
  `out[1, :, 0:2, 1]`: the sliced dim and the dim left behind the index,
  both of two elements, on one coordinate. It does so with static and
  with symbolic shapes, on `main` and on the commit that adds this
  paragraph; in `out` of 4 x 2 x 3 x 2, where the two dims differ in
  length, it writes all 32.
- Since: on `main` when this entry was added.
- Why deferred: counting a store's slices by the reduction dim they run
  on refuses stores that are right. Some lowerings address a slice
  through other coordinates than its dim's lane: the dim of an
  `hl.split` or chunk view, the target of a stack-tensor load, a slice
  ahead of a point index. A check built that way reaches every CuTe
  store with two slices of one length, in kernels of one root loop too;
  it refused the 210 cases, and it refused right stores three times: in
  the tables above, in the CuTe CPU lane and in review, each time
  another form. It has to follow the store lowering's own mapping of
  subscript entries to value dims for every form of store, in
  subsystems that the work which found it does not touch (views, stack
  tensors), and judging it takes the suite's kernels before and after.
- Pinned by: none.

## cute-load-behind-per-lane-atomics-reads-early-lanes

- Area: compiled kernels, CuTe backend: a load that follows per-lane
  atomics on its tensor in a tile body whose lane loop walks several
  elements of the tile per thread, where the body holds a nested
  reduction or the comparison of an `hl.rand` draw (a placeholder that a
  later pass expands), so that its lane loop nest is kept whole.
- What is wrong: the load stands inside the lane loop, behind each
  lane's atomic (and the barrier the thread-barrier pass puts between
  them where threads share the element), so it reads the atomics of the
  lanes up to its own, where the program loads after every atomic of the
  tile. With `x` of 1024 x 32 (bfloat16, `x[i, j] = ((32 * i + j) * 7 +
  3) % 9 - 4`), `count` of 32 (float32, `count[j] = j + 1`), static
  shapes, `block_sizes=[1024, 16]`, `num_threads=[1, 4]`,
  `cute_vector_widths=[1, 4]`, `cute_lane_layouts=["strided", "blocked"]`
  and `cute_vloop_sink=True`, the body of a kernel of `(x, count)` that
  returns `out`:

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

  `count[16 * tile + 1]` is written by the second lane of thread 0 of
  the tile, and every thread's first lane loads it behind its own first
  atomic and the barrier: thread 0's first lane before that write
  always, another thread's first lane before or after it as the threads
  are scheduled. On a CPU model of the launch (the threads of a block
  take turns from one barrier to the next), against the kernel's loops
  run in Python: with the threads in order 2 of the 32 elements of `out`
  differ, thread 0's first lane in each tile (`out[0]` is 1.0 for 2.0,
  `out[16]` 306.0 for 323.0: `old` times 2 and 18 for 3 and 19); with
  the threads in reverse order 8 differ, the first lane of every thread.
  A load of the first lane's element, `count[tile_n.id * block_n]`, is
  right: only the first lane's atomic writes it. The same in a body
  whose only placeholder is a dropout mask, the body of a kernel of
  `(x, count, seeds)` with `cute_rng_stream="word0"`, `x` and `count` of
  16 (float32, `x[i] = i + 1`, `count[i] = 10 * i + 3`),
  `seeds = torch.tensor([12345])` and one thread walking eight elements
  (`block_sizes=[8]`, `num_threads=[1]`):

  ```python
  out = torch.empty_like(x)
  for tile in hl.tile(x.size(0)):
      keep = hl.rand([tile], seed=seeds[0]) > 0.1
      hl.atomic_add(count, [tile], 1.0)
      c = count[tile.begin + 1]
      out[tile] = keep.to(torch.float32) * x[tile] * c
  return out
  ```

  That seed keeps 13 of the 16 elements, `out[0]` and `out[8]`
  among them; on the model these two, each tile's first lane, take the
  count before the second lane's atomic (`out[0]` is 13.0 for 14.0,
  `out[8]` 837.0 for 846.0); with
  `c = count[tile.begin]` every kept element is right.
- Since: on `main` before "[cutedsl] Fix reduction kernels that failed
  to compile or gave wrong results (#4935)" for one layout: the kernel
  above with one thread and all 16 columns as vector lanes
  (`num_threads=[1, 1]`, `cute_vector_widths=[1, 16]`) compiles at
  be339aaf5, and of the variants loading `count[tile_n.id * 16 + k]`
  the 15 with `k > 0` are wrong on the model. #4935, which keeps the
  barrier in the tile's lane loop beside the nested reduction, admitted
  the layouts with several threads on the columns, the reproducer's
  among them (refused at be339aaf5).
- Why deferred: the load has to run after every lane's atomic: the
  atomics in a lane loop of their own, the barrier, the load once and
  the work on its value in a second lane loop, a redistribution of the
  nest that the pass expanding the placeholder (the lane split lowering
  the nested reduction, the expansion of the draw's comparison) would
  have to build; or a refusal that knows which lane's atomic writes the
  loaded element, from the load's index and the atomic's index in every
  lane. A refusal by the form alone refuses right kernels: the load of
  the first lane's element above, and of any element a first lane
  writes; refused in the dropout body, the right `count[tile.begin]`
  variant is refused too.
- Pinned by: test/test_cute_vloop_sink.py,
  `test_a_load_of_a_later_lanes_element_after_the_atomics_runs_per_lane`
  (the atomic, the barrier and the load in one lane loop).

## cute-held-pointer-store-touches-no-tensor

- Area: CuTe backend, the lane-loop nest check
  (`lane_loops/statements.py`, `_tensor_accesses`, read by
  `distribute_lane_loops` and the full nest's check), a per-lane store
  through a pointer of unknown origin in a root body, at configs whose
  tile has a lane loop.
- What is wrong: a store whose address's base is a pointer of unknown
  origin, `cute.make_ptr(...)` of an address (a stack tensor's member
  pointer) or a name the body does not bind from a tensor's iterator, is
  read as touching no tensor, or only the tensor its offset names, so a
  lane-invariant load of the tensor the pointer points into stays in the
  lane loop as if no lane wrote it. (A pointer the body binds from a
  tensor's iterator, `ptr = buf.iterator + offset`, ahead of the store on
  every path, writes that tensor: `_held_pointer_tensors()`; in a body
  that origin/main leaves whole, behind the placeholders the distribution
  reads, a lane loop the lane split keeps whole or a root body whose lane
  loop a reverse scan reversed, a store of unknown origin writes every
  tensor of the body.) Given to `distribute_lane_loops()` with one row
  lane loop of eight lanes on a thread
  (`indices_0 = tile_offset_0 + cutlass.Int32(lane_0)`), the body

  ```python
  acc = cutlass.Float32(7.0)
  if flag:
      (cute.make_ptr(cutlass.Float32, cutlass.Int64(addr), cute.AddressSpace.gmem) + cutlass.Int32(indices_0)).store(acc)
  w = (buf.iterator + cutlass.Int32(tile_offset_0 + 1) * cutlass.Int32(buf.layout.stride[0])).load()
  (out.iterator + cutlass.Int32(indices_0) * cutlass.Int32(out.layout.stride[0])).store(acc * w)
  ```

  keeps the load of `buf[tile_offset_0 + 1]` in the lane loop after the
  branch, where lane 0 reads it before lane 1's store: run on that thread
  (`flag` true, `addr` the address of `buf`, `buf` zeros, `tile_offset_0`
  0) the code stores 0 in `out[0]` where the program stores 49 (the other
  seven elements are right). With the store spelled through the tensor's
  name the nest is refused ("a lane-invariant load of buf would repeat
  before a per-lane store to it"). No kernel of the CuTe test suite is
  wrong by it: the stack tensors' stores are its only form there, and read
  as a write of every tensor such a store changes the placement of no
  kernel but the two of `test_size_one_stack_tensor_store`
  (test/test_specialize.py), which it refuses, and those are right on the
  CPU thread model, also with `x` among the stacked tensors.
- Since: on `main` when this entry was added (measured on a5e5b3a09).
- Why deferred: a store that may write any tensor read as a write of every
  tensor in a root body refuses right kernels
  (`test_size_one_stack_tensor_store`). The check has to know which tensor
  a pointer of unknown origin points into: the address `cute.make_ptr`
  takes is a runtime value (a stack tensor's member, loaded from its
  pointer table), an analysis of pointers the nest check does not have.
- Pinned by: test/test_cute_lane_loop_distribution.py,
  `test_a_store_through_a_pointer_bound_from_a_tensor_writes_that_tensor`
  (the `make_ptr` case placed as above) and
  `test_a_store_of_unknown_origin_writes_every_tensor_where_origin_main_kept_the_nest`.

## cute-free-range-load-stored-along-a-symbolic-slice

- Area: CuTe backend: the thread axis of a free `hl.arange` (one bound
  to no tile), `cute/aten_lowering.py::_cute_iota_expr`, where a value
  loaded through the range is stored along a full slice whose size is a
  symbol. Symbolic shapes.
- What is wrong: the range is the dim of the loaded value that the
  store's slice spans, so its elements belong on the lanes of that
  slice's reduction dim. With symbolic shapes the range's literal length
  names no block, and the lowering gives the range another thread axis
  than the slice's: an axis of its own, or the axis of a tile whose
  block size is a multiple of the range's length. A thread then loads
  the range's element that its coordinate on the range's axis names and
  stores it at its coordinate on the slice's axis. What that stores
  differs between the two axes. With `w`, `second` of 3 x 2 and symbolic
  shapes, in a kernel of this one loop:

  ```python
  for tile in hl.tile(w.size(0)):
      second[tile, :] = w[tile, hl.arange(2)] * 2
  ```

  the slice renders as `thread_idx()[0]`, and for
  `w = [[1, 2], [3, 4], [5, 6]]` eager gives
  `[[2, 4], [6, 8], [10, 12]]`.

  1. An axis of its own, at `block_sizes=[1]`:
     `iota = cutlass.Int32(cute.arch.thread_idx()[1])`, and the launch
     has two threads along it. Every element of the slice is stored by
     both, each with its own column of `w`: a write race of unequal
     values in which one of them stays. A CPU model of the launch (every
     thread of every block runs the generated code, in order) keeps the
     second thread's, `[[4, 4], [8, 8], [12, 12]]`; a B200 kept the
     first thread's, `[[2, 2], [6, 6], [10, 10]]`, in each of 20
     launches.

  2. The row tile's axis, at the default block size of 4:
     `iota = cutlass.Int32(cute.arch.thread_idx()[1]) // 2`, so the
     column of `w` that a thread loads follows from its row's place in
     the block. Every element has one writer and there is no race: each
     row of `second` repeats one column of `w`, and which column depends
     on the row. The model and a B200, in each of 20 launches, give
     `[[2, 2], [6, 6], [12, 12]]`. With block sizes 2 and 8 every
     element has one writer on the model as well.

  With either config 3 of the 6 elements of `second` differ from
  eager's. With static shapes none differs at either config, on the
  model and on a B200. Behind a first root loop
  `first[tile, :] = x[tile, :] * 2` over `x` of 2 x 16, 3 are wrong on
  the model as well: with `block_sizes=[1, 1]` by the race of the first
  case, with the default config by the one writer of the second. These
  results are the same on `main` and on the stack that adds this entry.
  On that model, over the cases of this form in the 20,135 of
  `cute-surplus-threads-on-a-narrower-root-row`, which all have a first
  root loop (ranges of 2, 4, 8, 16 and 32 elements), all 104 that
  compile with symbolic shapes are wrong and all 106 that compile with
  static shapes store eager's values, on `main` and on the stack that
  adds this entry. That is the model's result, which runs the blocks in
  a fixed order: 54 of the 106 are cases of that entry, with an access
  outside their tensor, and in each of the 54, on the stack that adds
  this entry, an element is stored by several threads with unequal
  values; on a device the order of the stores would decide it, and none
  was run on one. With `x` of 2 x 16, `w` and `second` of 3 x 2, static
  shapes and `block_sizes=[1, 1]`, the threads past the row of 2 store
  the 0 of their masked load into the next rows' elements and behind
  the tensor: 48 stores, 36 of them outside `second` on 14 places, and
  4 elements whose writers wrote unequal values. The other 52 are in
  bounds.
- Since: on `main` when this entry was added.
- Why deferred: the lane of a free range is decided where the range is
  lowered, from the blocks that are active there; that its value is
  stored along a slice is known at the store. The lane model of free
  ranges (`cute/iota_utils.py`, `FreeArangeLanes`) would have to cover
  the dims that a range's value ends up in, which moves the free ranges
  of kernels that work today to other thread axes: it changes the
  generated code and the timing of those kernels, and judging that takes
  device measurements of them.
- Pinned by: none.

## staged-load-offer-splits-autotune-multi-by-shape

- Area: the CuTe search space (`cute_staged_load`, offered where
  `helion/_compiler/cute/staged_loads.py`'s `transposed_load_sites` holds)
  and `Kernel.autotune_multi`, which tunes several bindings of a kernel
  together only when their structural fingerprints are equal; CuTe kernels
  with static shapes whose loads run along another tile than a store (a
  transposing copy).
- What is wrong: `transposed_load_sites` compares the tiles on the dims of
  stride 1 of a load and of a store, and those sets are equal for a
  transposing kernel at a shape where every dim but one has size 1, so the
  field is offered at some shapes of a kernel and not at others, and
  `autotune_multi` refuses the two shapes together with `InvalidAPIUsage`
  ("autotune_multi requires structurally compatible ConfigSpec instances;
  arg_sets[1] is incompatible with the anchor"):

  ```python
  import torch

  import helion
  from helion._testing.cute_codegen import cpu_bind
  import helion.language as hl


  @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
  def from_channels_last(x: torch.Tensor) -> torch.Tensor:
      n, plane, channels = x.shape
      out = torch.empty([n, channels, plane], dtype=x.dtype, device=x.device)
      for tile_n, tile_s, tile_c in hl.tile([n, plane, channels]):
          out[tile_n, tile_c, tile_s] = x[tile_n, tile_s, tile_c].permute(0, 2, 1)
      return out


  wide = cpu_bind(from_channels_last, (torch.empty(4, 48, 96, dtype=torch.bfloat16),))
  flat = cpu_bind(from_channels_last, (torch.empty(4, 1, 1, dtype=torch.bfloat16),))
  a = wide.config_spec.structural_fingerprint()
  b = flat.config_spec.structural_fingerprint()
  print(a == b, [row[0] for row in a if row not in b])  # False ['cute_staged_load']
  ```

  `autotune_multi([(x_wide,), (x_flat,)])` on a GPU compares exactly these
  fingerprints (`effective_fingerprint`, with no advanced-controls files
  and no scalar overrides) and raises before it tunes. Measured on the CPU
  at upstream `a5e5b3a09` (the call itself needs a current accelerator):
  the pair above differs by the `cute_staged_load` entry alone, and over
  the ten kinds of `test/test_cute_transposed_store_seeds.py`'s
  `_SITE_SHAPES` (74 shapes), 26 of the 398 pairs of shapes of one kind
  differ, all by that entry (from channels last 16, NCHW to NHWC 9, from
  channels last with its dim 2 expanded 1).
- Since: "[cutedsl] Stage a CTA's transposed loads in a swizzled
  shared-memory image" (#4945), which added the knob and its offer.
- Why deferred: At `[4, 1, 1]` the strides cannot tell a transposed
  layout from a same-layout copy: every dim of the contiguous
  `[4, 1, 1]` input and output has stride 1, so both sides' stride-1
  tiles are `{n, s, c}`, and
  `transposed_stores.stride_one_dims` (the dims of stride 1, and among
  several of them the size-1 ones) gives `{s, c}` on both sides. The rule
  that closes the reproducer's pair offers the field also when a load and
  a store index the same tiles in another order. It has two costs. It
  adds `cute_staged_load`, at every shape, to permuted-subscript kernels
  whose bound layouts make the access a copy in memory, such as the
  reproducer with `x` passed as `torch.empty(4, 96, 48).permute(0, 2, 1)`,
  which has no such field today. And it leaves the split for kernels
  transposed by strides with the same subscript order: `out[n, s, c] =
  x[n, s, c]` with `x` a permuted view is offered the field at
  `[4, 48, 96]` and not at `[4, 1, 1]`, where every stride is 1. So the
  rule changes the search spaces of programs that work today, in the
  staged-load subsystem, and judging it takes measurements; a complete fix
  needs an admission that reads no strides at degenerate shapes.
- Pinned by: none. `test/test_cute_transposed_store_seeds.py`'s
  `_fingerprint`, which leaves the field out of the fingerprints that its
  tests compare across shapes, names this entry.

## reference-mode-tile-index-narrow-index-dtype

- Area: reference mode (`HELION_INTERPRET=1`): `tile.index` /
  `hl.tile_index` (`RefTile.index`, `helion/language/ref_tile.py`) and
  subscripts by an index tensor, with the setting `index_dtype` at an
  integer dtype other than int32 and int64 (measured: int16, int8, uint8,
  uint32; uint16 and uint64 take the same path), for a tile whose
  coordinates fit int32.

- What is wrong: Triton's code gives a tile's index the kernel's index
  dtype. Reference mode gives it int64 when the index dtype is int64; at
  every other setting it gives int32 for a tile whose coordinates fit
  int32, so arithmetic on the index that leaves the index dtype's range
  differs:

      @helion.kernel(index_dtype=torch.int16)
      def k(x):  # int64, 64 elements
          out = torch.empty_like(x)
          for tile in hl.tile(x.size(0)):
              out[tile] = x[tile] + tile.index * 256 * 256
          return out

  Under Triton on a B200 the product wraps in int16 and `k` returns `x`;
  with `HELION_INTERPRET=1` it returns `x + 65536 * arange(64)`. The same
  holds at int8 and uint8 for a product of 256, and at uint32 for a value
  below zero (`tile.index - 1` is 4294967295 for index 0 under Triton and
  -1 in reference mode). Arithmetic that stays inside the index dtype,
  gathers `r[tile.index]` and stores `out[tile.index] = ...` are right at
  these settings.

  Triton's code converts the product of the index and a number to the
  index dtype and keeps the coordinate in a sum with a number: where a
  loaded stop of 32769 passes an int16 index dtype, at coordinate 32768
  `tile.index * 2` is 0 and `tile.index + 1` is 32769. With a tile it
  computes in the coordinate's int32, as reference mode does:
  `x[tile] * tile.index` under int8, with an int8 `x` of 127 at index 2,
  is 254 in Triton's CPU interpreter and in reference mode, where an int8
  product is -2.

  A tile whose coordinates leave int32 is another case: its index is
  int64 in reference mode at every setting, these four included, and
  `tile-index-traced-narrower-than-widened-root` holds what Triton's code
  computes on it at them.

  An index tensor from `hl.arange` has the kernel's index dtype in both
  modes, and reference mode cannot index with it:
  `x[hl.arange(tile.block_size) + tile.begin]` raises PyTorch's
  `IndexError` at int16, int8 and uint8, and `NotImplementedError` at
  uint32 (`torch.arange` has none), where Triton's code is right.

  CuTe gives a tile's index Int32 at an index dtype of int16, int8, uint8
  or uint16 (`CuteBackend.tile_index_dtype`): generated on the CPU, its
  code for `k` at these settings is its code at int32, text for text, so
  by its code the product does not wrap there, as in reference mode. At
  uint32 the generated index is Uint32, as Triton's. Under CuTe `k` was
  not run on a device.

- Since: on `main` when the entry was added.

- Why deferred: PyTorch indexes with int32 and int64 tensors only: an
  int16 or int8 index tensor raises, a uint8 one is taken for a mask, and
  `torch.arange` has no uint32. A tile index of the kernel's narrow dtype
  has to be widened wherever reference mode indexes with a tensor: every
  subscript handler of `helion/runtime/ref_mode.py` and the reference
  implementations of `hl.load`, `hl.store` and the atomics, for the index
  and for every value a kernel computes from it. That alters results of
  programs that work today (gathers and stores by a tile's index at these
  settings are right in reference mode, and raise with a narrow index) in
  code that the fix for the int64 setting does not touch, and judging it
  takes tables of its own over every kind of index entry at every setting.

- Pinned by: `test/test_int64_indexing.py::TestInt64Indexing::
  test_int16_tile_index_in_reference_mode` (a gather, a store and
  arithmetic inside int16 are right in reference mode).

## tile-index-and-range-pair-by-block

- Area: Triton's lowering of a subscript whose index tensors broadcast
  together (`SubscriptIndexing` in `helion/_compiler/indexing_strategy.py`,
  typed through `CompileEnvironment.should_broadcast_tensor_indexers`): a
  tile's index tensor (`r[tile]`, `tile.index`) that shares a dim of the
  value with an index built from a range (`hl.arange`). The two share one
  beside a 0-d index tensor, and where the index from ranges has several
  dims.
- What is wrong: 1-D index tensors index independently, each a dim of its
  own, and an integer beside them changes nothing. A 0-d index tensor in
  the integer's place counts as an index tensor: the three broadcast
  together, as in PyTorch, and the two 1-D ones share one dim of the
  value. The code pairs their lanes within a block, so the elements that a
  load, a store or an atomic reaches depend on the block size:

  ```python
  for tile in hl.tile(r.size(0)):
      row = rows[0]
      a = hl.arange(r.size(0))
      c = r[tile]
      out[c, a, row] = (a * 100.0)[:]
  ```

  With `out` of 6 x 6 x 3 zeros, `rows = [1, 0]` and `r = [3, 0, 5, 1, 4,
  2]`, the default config's block of 8 holds the tile's six elements and
  the kernel stores PyTorch's `out[r[i], i, 1] = 100 * i`, six elements.
  With `block_sizes=[1]` a block's one element of `c` broadcasts against
  the range, and the kernel stores `out[r[i], j, 1] = 100 * j` for every
  `i` and `j`, 36 elements: what the integer's kernel stores at every
  block size (`out[c, a, 1] = (a * 100.0)[None, :]`; with the value of one
  dim it is refused, `RankMismatch`). With `block_sizes=[2]` or `[4]`
  Triton refuses the shapes ("Cannot make_shape_compatible: incompatible
  dimensions at index 0: 2 and 8"). The same with the range ahead
  (`out[a, c, row]`), with a number stored, with a load, and with
  `tile.index` for `c` in an `hl.atomic_add`.

  An index tensor of several dims broadcasts with the tile's without a 0-d
  index tensor, and its lanes pair with the tile's by the block in the
  same way:

  ```python
  for tile in hl.tile(r.size(0)):
      a = hl.arange(out.size(1))
      columns = a[:, None] * 0 + a[None, :]
      out[r[tile], columns] = 1.0
  ```

  stores PyTorch's six elements `out[r[j], j]` of a 6 x 6 tensor with one
  block of 8, and all 36 in blocks of one element; `out[r[tile][:, None],
  a[:, None] * 6 + a[None, :]] = 1.0` stores PyTorch's 36 elements of a 6
  x 36 tensor with one block of 8, and all 216 in blocks of one element.
  Measured in Triton's CPU interpreter under Triton 3.7.1, 3.8.0 and 3.9.
- Since: on `main` when the entry was added.
- Why deferred: what index tensors that broadcast together select where
  one of them is a tile's is a decision about the language, not a
  correction. Read as dims of their own they give a region that no block
  size changes; read as PyTorch's pairs, the tile's lanes meet the other
  index's only within a block, and a rule for that (a refusal, or a
  pairing across blocks) changes kernels that compile today.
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

- Area: Triton's lowering of a subscript whose index tensors do not stand
  together (`SubscriptIndexing.compute_per_dim_indexing` in
  `helion/_compiler/indexing_strategy.py`, where
  `CompileEnvironment.should_broadcast_tensor_indexers` is false): an index
  tensor of two dims or more with a tile, a slice or an integer between it
  and another index tensor (one that has a dim, a 0-d one, or the same
  index tensor again), in a store (where a tile's own index is the tile)
  and in an atomic.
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
- Since: on `main` when the entry was added.
- Why deferred: index tensors that stand apart have no layout for one of
  several dims. Giving each of its dims a place takes the positions that
  the lowering computes for index tensors that broadcast together, in the
  typing of the value as well as in the code, and decides what two index
  tensors that stand apart select: PyTorch broadcasts them together and
  puts their dims first, compiled code gives each a place of its own
  (`reference-mode-index-tensors-apart-broadcast-together`). It
  changes kernels that compile today at some block sizes, and some of
  these subscripts are PyTorch's result at every block size
  (`out[x, 1, a2, z]`, `out[x, tile, a2]`), which the subscript's form
  does not tell from the others.
- Pinned by: `test/test_index_tensor_broadcast.py::test_an_index_of_two_dims_apart_from_one_with_a_dim_compiles_as_it_did` holds PyTorch's result where one block holds the tile; what smaller blocks give is not held. `test/test_index_tensor_broadcast.py::test_an_index_of_two_dims_apart_from_a_zero_dim_index_renders` holds that the code of such a subscript with a 0-d index tensor renders, and `test/test_index_tensor_broadcast.py::test_an_index_of_two_dims_beside_a_range_and_a_zero_dim_index_matches_eager` the store and the atomic add through `[x, 1, a2, z]` to PyTorch's result.

## zero-dim-index-counts-among-index-tensors

- Area: type propagation of a subscript with index tensors
  (`type_info._device_indexing_size`, through
  `CompileEnvironment.tensor_indexer_broadcast_group`,
  `tensor_indexers_are_cartesian` and `tensor_indexer_broadcast_sources`),
  every backend: a 0-d index tensor in a group of consecutive index
  tensors whose other index tensors are all 1-D, two or more of them,
  whatever the 1-D ones are (index tensors of two tiles or of one tile
  twice, an `hl.arange`, a 1-D host tensor). And reference mode's atomics
  (`helion/language/atomic_ops.py`, `_ref_update`) and `hl.store`
  (`helion/language/memory_ops.py`), which read such a 0-d index tensor
  as an integer.
- What is wrong: two or more 1-D index tensors index independently, each
  a dim of its own, and an int beside them changes nothing:

  ```python
  for tile_m, tile_n in hl.tile(out.shape):
      out[tile_m, tile_n] = x3[1, rows[tile_m], cols[tile_n]]
  ```

  is the [m, n] block. With a 0-d index tensor for the int
  (`row = idx[0]`, `x3[row, rows[tile_m], cols[tile_n]]`) the three count
  as index tensors that broadcast, the two 1-D ones are no longer all the
  index tensors, and the value is broadcast like PyTorch, to [m] elements:
  storing it to `out[tile_m, tile_n]` fails with `RankMismatch: Expected
  ndim=2, but got ndim=1`. One tile's index tensor used twice changes
  the same way and compiles: with `c = cols[tile_n]`, `x3[1, c, c]` has
  the shape [n, n] and `x3[row, c, c]` the shape [n], the diagonal, which
  is PyTorch's result for both spellings. The rule asks only for the
  ranks, so index tensors that are no tile's change the same way: with
  `c = hl.arange(4)`, `x3[1, c, c]` has the shape [4, 4] and `x3[row, c,
  c]` the shape [4]. A store and an atomic follow the rule as the load
  does: with `a = hl.arange(6)` and `b = hl.arange(6)`, `hl.store`, an
  assignment of a number and `hl.atomic_add` through `[a, 3, 3, a]` or
  `[3, a, b, 3]` reach the 36 elements of a dim each, in compiled code
  (Triton's, in its CPU interpreter) and in reference mode alike, on
  upstream main as well, where PyTorch's indexing on whole tensors
  pairs the two ranges and reaches six; the index tensor of a tile of
  one element in the integers' place (`[a, c, c, a]`, `[c, a, b, c]`
  with `c = r[tile]` and one element in `r`) gives the integers'
  result. Beside fewer than two 1-D index tensors a 0-d index tensor
  indexes like an int. A 0-d host tensor given as the index
  itself (a kernel argument) counts among the index tensors on Triton
  as one that the body loads does (with `out` of 1 x 2 x 3 and a host
  tensor for `rows[0]`, the atomic below adds to three of the six
  elements with `block_sizes=[2, 2]`).

  Where no shape is compared the pairing compiles: in an atomic, in a
  store of a number, and in a store or a load through index tensors
  gathered through the tiles. On Triton the elements such an access
  reaches then depend on the block sizes. With `out` of 2 x 2 x 3 zeros
  and `rows = [1, 0]`,

  ```python
  for tile_r, tile_c in hl.tile([out.size(1), out.size(2)]):
      hl.atomic_add(out, [rows[0], tile_r.index, tile_c.index], 1)
  ```

  adds to three of the six elements of `out[1]` with `block_sizes=[2, 2]`,
  where a block pairs the two tiles' lanes, and to all six with `[1, 2]`
  and `[1, 1]`. CuTe adds to all six at every block size. The same with
  index tensors gathered through the tiles (`r[tile_r]`, `c[tile_c]`).
  Any other 1-D index tensor in a tile's place is paired the same way:
  beside one tile's index and a range (`[rows[0], tile_r.index,
  hl.arange(out.size(2))]`) the atomic pairs the tile's lanes with the
  range, which is code that Triton rejects with `block_sizes=[2, 2]`
  and adds what the integer adds with `[1, 2]`.

  Two kinds of such a subscript are refused by name. With a new axis in
  front of or behind the three entries the value has a dim outside their
  broadcast, and Triton's lowering refuses the subscript
  (`BackendUnsupported`: "... whether the 1-D index tensors then pair up
  or index a dim each is not decided"). A subscript whose first index
  tensor stands in it again (`[row, row, r[tile_r], c[tile_c]]`, with
  a 0-d index tensor that the body loads or a 0-d host tensor) is
  refused wherever type propagation gives its shape to a result or
  compares it with a value: loaded or assigned a tensor, in `hl.load`
  and in an atomic. Which step refuses it depends on the backend.
  Triton's lowering pairs the lanes, which is PyTorch's result at a
  config whose blocks each hold their tile (below): there the kernel
  binds, and the lowering refuses the subscript config by config. The
  other backends refuse it when the kernel is bound, since none has
  PyTorch's result at any block size: the code of CuTe and of Metal runs
  a thread for every pair of the two tiles' lanes, and Pallas has no
  such indirect access. `hl.store` and an assignment of a number compare
  no shape and are left to each lowering: the one that Triton and Metal
  share refuses them config by config, and CuTe compiles them, to the
  tiles' block at every block size. The
  refusals are of 1-D index tensors whose lanes two tiles give, or a
  tile and a tensor that no tile gives: those pair by the block. The 1-D
  index tensors of one tile (one of them twice, the tile's own index,
  two gathered through it) and tensors of one length that no tile gives
  (a range, a host tensor) pair the same elements at every block size:
  such a subscript compiles beside the 0-d index tensor, to PyTorch's
  pairs, also with a new axis and with its first index tensor standing
  again. An operand is a lane source as well: where the value of the
  store or atomic, or an `extra_mask`, has a dim that the region does
  not have (a tile's block through a range, the block of another tile
  than the index tensors'), the subscript stays refused. So is an
  access with an operand that has dims ahead of the region's (`out[c, a,
  z] = y[tile][None, :]`, Triton's own error on upstream main): without
  the leading dim it would be the paired store of the value without it. A
  mask that
  runs along the region changes none of this: a masked `hl.load` or
  `hl.store` through such a subscript compiles, pairs and is refused as
  the access without the mask is. One difference: a masked `hl.load`
  through a range that stands twice (`a = hl.arange(...)`, which no tile
  gives), whose mask is a tile's block, is refused by name while the
  tile's loop has several blocks: the mask is a second lane source. The
  load without the mask compiles; its value has the range's lanes, and
  stored to the tile (`res[tile] = hl.load(...)`) it is Triton's shape
  error at those block sizes. A tile is a
  lane source while its loop has several blocks. Where one block holds
  its whole extent (both known when the kernel is compiled: the extent
  of a static shape, and the block of the config or the one
  `hl.tile(..., block_size=8)` fixes; the default config gives six
  elements a block of 8) its lanes are the elements of that extent, as
  a range's: the index tensors of two such tiles of one extent and such
  a tile's block through a range of that extent compile, to PyTorch's
  pairs, and are refused in smaller blocks. A tile's block counts as the
  region's dim by its tile, not by its size: two tiles whose blocks the
  kernel fixes at one number stay two lane sources while those blocks
  do not hold their extents. A store through the
  tiles' own indexes (`out[rows[0], tile_r.index, tile_c.index] = 1`) is
  not among the refused subscripts: the tile-index rewrite makes the
  entries tiles, and the store addresses their block.

  A tile's own index among the paired index tensors (`tile.index`) is
  replaced by its tile in a load or a store after type propagation, and
  the lowering then addresses a region of more dims than the value was
  typed with:

  ```python
  for tile_r, tile_c in hl.tile([out.size(1), out.size(2)]):
      out[rows[0], r[tile_r], tile_c.index] = y[tile_r]
  ```

  passes type propagation with the three paired (one dim, the value's),
  where the same assignment with an integer for `rows[0]` is a
  `RankMismatch`, and would store to the two tiles' block. Triton's
  lowering refuses such an assignment, and a load through such a
  subscript, by name (`BackendUnsupported`: "... a 0-d index tensor that
  was typed together with a tile's index ..."), but for two cases. One
  tile's index twice in blocks of one element, where the block against
  itself is the one pair: there the assignment compiles, to PyTorch's
  pairs. And a copy through one subscript (`out[x, z, tile.index] =
  src[x, z, tile.index] * 2.0`) whose region holds each tile's block at
  one dim: its load and its store address the same region, and the
  kernel is the one with the tile written in the place of its index, at
  every block size. A number, and the value of an `hl.store` call, which
  nothing compares with a region, are stored as beside an integer. CuTe
  compiles the assignment (its code on a thread model stores the two
  tiles' block at `block_sizes` of [1, 2] and [1, 1]).

  Reference mode takes the other reading in an atomic and in `hl.store`
  (a subscript assignment pairs the index tensors there as compiled code
  does): it reads the 0-d
  index tensor as an integer and gives each 1-D index tensor a dim of
  its own, where compiled code pairs them; with a new axis beside such
  index tensors it raises by name in an atomic, and in `hl.store` where
  the new axis stands in front. With one tile's index tensor
  used twice,

  ```python
  for tile in hl.tile(cols.size(0)):
      row = rows[tile.begin]
      c = cols[tile]
      hl.atomic_add(out, [row, c, c], 1.0)
  ```

  compiled code adds to the pairs `(c[i], c[i])`, 4 elements for 4
  columns, at blocks of 1, 2 and 4 on Triton and on CuTe; the kernel
  with `ref_mode=RefMode.EAGER` adds to all 16 elements `(c[i], c[j])`.
- Since: on `main` when this entry was added.
- Why deferred: what a 0-d index tensor beside index tensors selects is a
  decision about the language, not a correction. Read as an integer it
  gives the tiles' block, which no block size changes; read as an index
  tensor, which it is where its range is checked (in range for
  `0 <= index < size`, not counted from the end), it pairs, as eager
  PyTorch does where the tiles are as long as each other. Either reading
  changes kernels that compile today: `x3[row, c, c]` with
  `c = cols[tile]`, which reads `x3[row]` elementwise at `[c, c]` today
  (the [n] diagonal, equal to eager PyTorch), would become the [n, n]
  block. The two readings are reference mode's and compiled code's for
  an atomic: bringing one to the other is that decision. What is wrong
  under both is that the elements reached depend on the block sizes.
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

## reference-mode-index-tensors-apart-broadcast-together

- Area: reference mode (`ref_mode=RefMode.EAGER`, `HELION_INTERPRET=1`): a
  subscript load, a subscript store and an atomic in a device loop whose
  index has two index tensors, not both one-dimensional, with a tile, a
  slice or an integer between them, in a subscript also with an `...`,
  or with a `None` between them; in a subscript, the `...` and the
  `None` where no index tensor stands at a position past the tensor's
  last dim
  (`helion/runtime/ref_mode.py`, `_handle_getitem` and `_handle_setitem`;
  `helion/language/atomic_ops.py`, `_ref_lane_coords`).
- What is wrong: CuTe's generated code gives each of the two index
  tensors its dims at its own place and does not broadcast them against
  each other; Triton's code generation does not compile such an index
  (below). Reference mode indexes with PyTorch, which broadcasts them
  together and, with a tile or a slice between, puts their dims first.
  Where the sizes do not fit, that raises. Where they fit, it loads or
  stores other elements with no error: two index tensors of the same
  length, in a load and in a store or an atomic of a number. With `x`
  int32 of 2 x 3 x 2 holding 1 to 12, `r = tile_r.index[:, None]` and
  `c = tile_c.index[:, None]`, inside
  `for tile_r, tile_c in hl.tile([x.size(0), x.size(2)]):`

  ```python
  out[tile_r, :, tile_c] = x[r, :, c]
  out[r, :, c] = 5
  hl.atomic_add(out, [r, slice(None), c], 5)
  ```

  the load gives `[[1, 3], [1, 3], [1, 3]]` for `out[0]`, where `x[0]` is
  `[[1, 2], [3, 4], [5, 6]]`, and the store and the atomic write
  `out[0, :, 0]` and `out[1, :, 1]` only. A tile in place of the slice
  gives the same in the three statements, and an `...` in the two
  subscripts. With an integer, `x[r, 1, c]` returns `x[0, 1, 0]` and
  `x[1, 1, 1]`, each twice, and `out[r, 1, c] = 5` and
  `hl.atomic_add(out, [r, 1, c], 5)` write those two elements. `hl.load`
  and `hl.store` raise for these forms (`torch.meshgrid: Expected 0D or
  1D tensor`).

  The compiled side was measured on the CPU, with the commit that adds
  this entry. CuTe's code, run thread by thread on a model of its launch
  (`execute_pointwise_thread_program`,
  `helion/_testing/cute_thread_simulator.py`), loads `x` and writes all
  twelve elements, in the store and in the atomic, with the slice and
  with the tile, and in the two subscripts with the `...`; with the
  integer it loads and writes the four elements of `[:, 1, :]`. It
  stores each element once. Triton's code generation stops at an
  assertion for every one of these statements, `hl.load` and `hl.store`
  among them, raised as `InductorLoweringError`: for the three above
  `Invalid index 3 for shape [u0, u2, u1]`
  (`TileStrategyDispatch.expand_str`, `helion/_compiler/tile_dispatch.py`),
  and with the integer an assertion that has no message
  (`SubscriptIndexing.compute_per_dim_indexing`,
  `helion/_compiler/indexing_strategy.py`). It stops there on `main` as
  well, so no Triton kernel has a result for them.

  With a `None` between the two index tensors, a subscript whose index
  names every dim of the tensor raises: the `None` puts the last index
  tensor at a position past the last dim
  (`refuse_none_between_index_tensors`). So does a subscript with an
  `...` that stands for no dim there, `x[r, ..., c]` for `x` of two dims
  (`refuse_index_tensor_past_last_dim`), but for a number stored through
  a column and a row, which every layout stores alike. An atomic takes
  the index with the `None`:
  `hl.atomic_add(out, [r, None, c], 5)` in `out` of 2 x 2 writes
  `out[0, 0]` and `out[1, 1]`, where CuTe's code writes all four
  elements. A subscript whose index leaves a dim of the tensor behind it
  does not raise and takes PyTorch's layout too. With `x` int32 of
  2 x 2 x 2 holding 1 to 8, `r` and `c` as above and the tiles over the
  first two dims,

  ```python
  out[tile_r, :, tile_c, :] = x[r, None, c]
  out[r, None, c] = 5
  ```

  the load gives `[[1, 2], [1, 2]]` for `out[0, 0]` and `[[7, 8], [7, 8]]`
  for `out[1, 0]`, where CuTe's code gives `x[0]` and `x[1]`, and the
  store writes `out[0, 0]` and `out[1, 1]` only, where CuTe's code
  writes all eight elements. With `c = tile_c.index[None, :]`, a column
  and a row, the load gives `[[1, 2], [1, 2]]` and `[[5, 6], [5, 6]]`, and
  the store is right. Triton's code generation stops at the same
  assertion for the four (`Invalid index 5 for shape [u0, 1, u1, u2]`).

  A load has another wrong result than on `main` through
  `[r, None, row, c]` with a one-dimensional `r`, a zero-dimensional
  `row`, a `c` of one element and a dim behind the index. With `b` int32
  of 2 x 2 x 1 x 2 holding 1 to 8 and `row` 1,
  `a[tile_r, :, tile_c, :] = b[tile_r.index, None, row,
  tile_c.index[:, None]]` gives `3 4 3 4`, where CuTe's code gives
  `3 4 7 8`. `main` gives `1 2 1 2`: it clamps `row` to the dim at its
  position in the index, which has one element, and here `row` is
  clamped to its own dim. No element that was right is wrong.

  The atomics lay their index out themselves (`_ref_lane_coords`): index
  tensors that are not all one-dimensional broadcast together into dims
  at the first one's place, whatever stands between them, which is the
  atomic's result above.

  One kind of subscript store takes PyTorch's layout through the code it
  had on `main`, which is kept because it is right for some inputs. A
  tensor stored through a
  tile between an index tensor of two dims and a zero-dimensional one,
  which the direct assignment refuses for its shape, is broadcast
  against PyTorch's layout of the indexed elements and cut by the tile
  (`_masked_by_bounds`): right for a value that is constant along the
  index tensor's dim, and wrong for one that varies. With `x` int64 of
  2 x 3 holding 1 to 6, `out` of 2 x 3 x 4 and `row` 1,
  `out[tile_r.index[:, None], tile_m, row] = x[tile_r, tile_m] + 0`
  stores `1 2 3` in both rows of `out[:, :, 1]`, where CuTe's code
  stores `1 2 3` and `4 5 6`: 3 of 24 elements, as on `main`. The direct
  assignment alone raises for that store, and for the store of a
  constant value, which is right, with it; the exception is a gain that
  is given up to have the constant back.

  A gathered index tensor brings elements that a tile's own index does
  not have: one out of range, and one past the size of the dim at the
  index tensor's position in the index, to which `main` clamped it. A
  number stored through two index tensors with dims in such an index,
  with an element out of range, is stored at the clamped indices, each
  index tensor clamped to the dim at its position in the index, as on
  `main` (`_handle_setitem`), where that store ran on `main`: no index
  tensor stands at a position past the last dim, and every clamped
  index is inside the dim it indexes. Any other store of a number
  drops the pair out of range. The pair, clamped, may name an element
  that the layout with each index tensor's dims at its own place writes,
  or one that no layout writes. With `r` a column of a tile's index and
  `c` a column gathered from the columns 0 and -1,
  `out[:, r, None, c] = 7` in `out` of 2 x 2 x 3 x 2 writes column 0 of
  both rows, which is that layout without the element out of range; if
  the pair is dropped, the second row stays unwritten. With `c` a row
  gathered from the columns 0 and 5, `out[r, None, c] = 7` in `out` of
  2 x 3 x 2 writes columns 0 and 1 of both rows, where that layout
  writes column 0; if the pair is dropped, column 0 alone is written.
  With the two columns 0 and 5 in the first store, column 0 of the first
  row and column 1 of the second are written, and the second row's
  column 0 stays unwritten with the pair dropped as well. `main`'s store
  is kept, so that no store that is right on `main` is wrong; dropping
  the pair, as a store through an index of integers, slices, tiles and
  index tensors does, is the other choice.
- Since: on `main` when this entry was added.
- Why deferred: reference mode would have to lay such an index out itself,
  each index tensor's dims in place, as it does for one-dimensional index
  tensors. For that it has to tell the dim of one element that `[:, None]`
  adds from the dim that a tile of one element gives, which no shape
  shows: it takes marks on the tensors, carried through the arithmetic and
  the subscripts between the tile and the index. Refusing the forms
  instead takes kernels that are right today: where the two tensors form
  a product (`tile_r.index[:, None]` and `tile_c.index[None, :]`), the
  store of a number with a slice between them and all three statements
  with an integer between them equal CuTe's code, and in a tile of one
  element a product cannot be told from the others.
- Pinned by: the two results that `main`'s code brings back, in
  `test/test_ref_eager.py::TestRefEagerMisc::test_store_through_a_tile_beside_a_column_as_before`
  (the varying value stored by its first row) and
  `test/test_ref_eager.py::TestRefEagerMisc::test_store_of_a_number_through_none_keeps_the_clamped_store`
  (a number at the clamped indices: a store that is right through them
  and one that is wrong). No test holds the other wrong results.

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
- Why deferred: what a number outside the dtype means in an atomic is a
  decision about the language. Eager itself has two answers, the wrapped
  value in arithmetic and in a comparison and an error in a store and in
  a clamp, and an exchange and an extremum are nearer to the second.
  Raising for a scalar argument takes a guard in the generated code of
  every atomic that has one, which is other code and timing for kernels
  that run today; refusing a written number at compile time is the same
  decision. For the store eager's answer is the error, and the decision
  is which compiled kernels keep compiling: one that stores a number past
  the range for its wrapped value (a bit pattern above `2**31` into an
  int32) compiles on Triton and CuTe today, and a scalar argument takes
  the same guard in every store of one. The fill of a written number
  is the store's case: eager's answer is the error, and refusing the
  number takes away the kernels above, which compile today.
- Pinned by: none.

## container-changed-in-place

- Area: the types of lists and dicts (`helion/_compiler/type_info.py`:
  `CollectionType.propagate_setitem`, which changes the type object in
  place, `CollectionType.propagate_getitem`, which reads it, and
  `CallableType.propagate_call`, which runs a call on proxies;
  `TypePropagation.visit_AugAssign` in
  `helion/_compiler/type_propagation.py`) and the lowering of device code
  that reads them back (`WalkDeviceAST.visit_Name`, `visit_Subscript`,
  `visit_Assign` and `visit_AugAssign` in `helion/_compiler/device_ir.py`),
  every backend.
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
  as `len` does. In device code,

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
- Why deferred: the fix gives a container's type an order: the statements
  typed before a change keep the contents they were typed with, the ones
  after it see the change, under every name of the object, in type
  propagation and in the lowering of device code, which evaluates these
  statements a second time on lists of its own. That is a change to how
  type propagation represents containers, and to what kernels that compile
  today are compiled with: marking a changed list as holding contents that
  only the run knows was tried, and it refused kernels that are right (a
  device loop that reads `parts[0]` ahead of a call that clears `parts`;
  `torch.stack(parts).sum(0)` after a call that extended `parts`, which is
  typed with the old length and right where the result does not depend on
  it). It also takes a decision on the language: whether a list in a kernel
  is one object under all its names, which `+=` under a second name relies
  on.
- Pinned by: `test/test_generate_ast.py::
  TestItemThatAContainerOfDeviceCodeDoesNotHave::
  test_item_that_a_host_call_added_gets_the_error_of_a_literal_index` (the
  subscript of an item that a call added); the other forms: none.

## host-control-flow-binds-as-if-it-ran

- Area: type propagation of host code, the scopes of loops and branches
  (`TypePropagation.visit_For`, `visit_While`, `visit_If`,
  `LocalScope.merge_if_else` in `helion/_compiler/type_propagation.py`),
  every backend. The names of host code are what device code is compiled
  with.
- What is wrong: host code that nests loops and branches, or holds a loop
  that may run no iteration, gets another binding of a name than Python
  reads, and the kernel computes with it, without an error.

  `visit_For` opens a scope for a loop's target and what its body binds and
  returns with it still open; the code that types the block around the loop
  then closes the loop's scope for its own. A branch with a host loop in it
  keeps what it bound ahead of the loop as if the branch always ran:

  ```python
  factor = 2
  if x.sum() > 1000000:  # not taken when the kernel runs
      factor = 3
      for _ in range(2):
          pass
  for tile in hl.tile(x.size(0)):
      out[tile] = x[tile] * factor
  ```

  computes `x * 3` for `x * 2`. A host loop in the body of a host loop
  loses what the outer body binds after it:

  ```python
  factor = 0
  for _ in range(1):
      for _ in range(1):
          pass
      factor = 2
  ```

  leaves 0. A name that code which may not run binds is joined with its
  earlier binding only when that is a binding of the same block: with
  `factor = 2` ahead of it, `for _ in range(2):` around
  `if x.sum() > 1000000: factor = 3` compiles 3. A loop that may run no
  iteration binds as if it ran: after `factor = 2` and
  `kept = [t for t in (1, 2) if x.sum() > 1000000]`, the loop
  `for t in kept: factor = 3` compiles 3, and so does
  `while x.sum() > 1000000: factor = 3` in the body of a host loop. The
  `else` block of a loop is typed as the alternative of its body, with the
  names as they were ahead of the loop: `n = 1`, then `for t in (2, 3): n = 4`
  with `else: m = n`, compiles `m` as 1.

  Measured against Python, with the kernel bound on the CPU and its Triton
  code run through Triton's CPU interpreter: 42 of 454 kernels with host
  loops and branches nested in each other, and 126 of 384 kernels with
  loops that may run no iteration or have an `else` block, compute another
  value.
- Since: on `main` when this entry was added.
- Why deferred: closing the scope is not the fix by itself. What the loop
  binds then has to reach the scope around it as Python has it: as it is
  when the loop has an iteration, and joined with what the names held
  before when only the run knows whether it has one. Closing the scope alone
  was measured on the 384 kernels: it makes 18 wrong that are right today,
  where the open scope hides the missing join for a loop in a loop's body.
  The join changes what kernels with nested host control flow are compiled
  with, beyond the 168: where a name then has more than one possible value,
  the kernel reads it when it runs instead of having one compiled in.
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
- Why deferred: what an in-place update means for a second name of the
  tensor is a decision about the language: eager's aliasing, or the copy
  that `c = e` makes and the rebinding that `+=` is lowered as today. The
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

- Area: static loop unrolling (`StaticLoopUnroller._unroll_loop`), which
  runs ahead of type propagation: host and device code, every backend,
  every config.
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
- Why deferred: Python's element is the object that its expression gave at
  the loop's start. A later assignment of a name does not reach it; an
  update in place of that object does. The unroller rewrites the AST ahead
  of type propagation and knows neither types nor aliases, and each of the
  two ways to fix the defect there turns loops wrong that are right today.
  Both were built and measured, on both backends:

  - Evaluating the elements ahead of the loop, into names of their own. An
    element that has to follow an update keeps the old value
    (`for v in (e, f): acc = acc + v; f += 1.0`; `for v in (e, f): f += v`;
    `for v in (e, f.view(-1)):` with `f.add_(1.0)`), because two names of
    one tensor do not share an update
    (in-place-update-of-a-tensor-with-two-names). `step += 1` is one
    statement for both cases: it binds a number again and updates a tensor
    in place. And an iterable that binds a name between two elements
    (`for k in (step, (step := step + 1)):`) is read out of order.
  - Reading the names of the loop's start through second names bound ahead
    of it, with the evaluation left where it is. A late read is right today
    where two changes of the body cancel, and correcting one of them breaks
    it: `for k in (1, step if step > 0 else -step):` with `step = -step`;
    `step * sign` with `step = -step; sign *= -1`;
    `if flag[0] > 0: f = f * 2.0` followed by `f = f * 0.5`, where the
    branch's assignment reaches the second name of the tensor; `f * 2.0`
    behind `f.add_(1.0); f = f - 1.0`; `for v in (f, f):` with
    `v.add_(1.0); f = f + 1.0`. And a loop whose corrected element has a
    type that a device loop cannot merge with the first one stops compiling
    (`kind = torch.float64`, then `for kind in (torch.float32, kind):`).

  A fix needs the type of each element and what an update in place means
  for a second name of a tensor: unrolling during or behind type
  propagation, with the question of that entry decided.
- Pinned by: none. `test/test_static_loop_elements.py` holds the loops
  named here that are right today, which a fix has to keep right.

## tensor-storage-property-taken-at-trace-time

- Area: tracing of host values, every backend; measured on Triton and
  CuTe. A kernel that reads where a tensor argument lies in its storage,
  `x.storage_offset()`, `x.data_ptr()` or `x.is_contiguous()`, and
  computes with the value. This also affects Triton device tensor
  descriptors with dynamic shapes when PyTorch specializes a zero
  storage offset.
- What is wrong: the read is evaluated on the tensor that the kernel is
  traced with, and the generated code holds its value as a constant. With
  static shapes, the default, that tensor starts its storage whatever
  view the kernel is called with, so the offset is 0 from the first call
  on:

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

  The generated host function keeps the statement
  `offset = x.storage_offset()`, and the device code adds the constant 0.
  The read in the loop (`y[tile] + x.storage_offset()`) and in a
  subscript (`z[x.storage_offset()]`) give the same constant. Measured
  at origin/main 9f249f95a on the CPU, Triton's code in Triton's
  interpreter and CuTe's code thread by thread, each of the three forms
  bound with a view at offset 0 or 2 and called again with a view at
  offset 2 or 5: on each backend the 3 calls with a view at offset 0 are
  right and the 9 calls with another view compute with 0. The second call
  reuses the bound kernel on Triton and binds anew to the same code on
  CuTe. `x.data_ptr()` is taken in the same way: `x.data_ptr() % 1024`
  adds 0 at every call, whatever the pointer of the call's tensor (Python
  added 832, 840 and 852 for views at offsets 0, 2 and 5 of one float32
  storage).

  With `static_shapes=False` and a symbolic input offset, a statement
  ahead of the loop reads each call's offset. Reading the offset in the
  loop or in a subscript raises `InductorLoweringError` ("no origin
  found") at bind time. PyTorch 2.17 nightly can trace an owning tensor
  or a view initially at offset zero with a literal zero. In that case a
  device computation can retain zero on a later call, including when the
  read appears ahead of the loop. On `c79d6ed4f` with PyTorch
  `2.17.0.dev20261212+cu132` on a GB300, a kernel that saved
  `offset = x.storage_offset()`, allocated `out = torch.empty_like(y)`
  and wrote `out[tile] = y[tile] + offset` added 0 on both calls when
  passed first a 4-by-4 input at offset 0 and then one at offset 2.
  Eager added 2 on the second call. Starting with an owning tensor and
  starting with a view at zero gave the same result. A dynamic read of
  `x.data_ptr()` raises `TorchOpTracingError`.

  On Triton `x.is_contiguous()` keeps the bool of the call that bound
  the kernel. A second call with the other layout computes with the first call's
  answer, strided then contiguous and the reverse. It is so for the read
  in the loop, in a statement ahead of the loop, in a host `if`, of a
  view made in host code (`x[1:].is_contiguous()`), of an item of a list
  argument, through `torch.Tensor.is_contiguous(x)`, in a function that
  host code calls, and behind `x.t_()`: 16 second calls of 16. The same
  fact asked of the stride (`x.stride(0) == 1`) is right there. CuTe
  binds anew for the other layout and is right in the seven of those
  forms that ran on the CPU, and with static shapes both backends bind
  anew, since the key holds the strides.

  Under `torch.compile(..., dynamic=True)` the `x.is_contiguous()` read
  is refused. Inductor's lowering traces the kernel with a tensor whose
  strides are 1 in every dim, so `x.is_contiguous()` has one answer at
  Dynamo's capture and may have another at the lowering, and the compile
  then raises `InductorError` ("Helion kernel trace or compile
  environment differed between Dynamo capture and Inductor lowering").
  The first compiled call of a kernel that was not bound before raises
  for a dense matrix and for a strided vector, ahead of any launch (on
  the CPU), and passes that check for a transposed matrix, a padded one
  and a dense vector. A kernel that an eager call bound with a strided
  matrix serves the compiled call with that matrix and raises at the
  compiled call with the dense one: at origin/main 9f249f95a on a B200
  under Triton, 2 of the 6 orders of a dense, a transposed and a padded
  (4, 6) matrix; the 6 orders are right with `dynamic=False`, and a
  kernel that reads no contiguity is right in all 12.

  A host statement such as `x.as_strided([16], [1], x.storage_offset())`
  constructs the view using the current tensor. An offset passed by the
  caller as an `int` argument also uses the caller's value. There is a
  separate defect when selecting device tensor descriptors. A folded
  offset from another argument can hide an input to the alignment proof.
  In a code-generation check of the cross-storage view from
  `test_tensor_descriptor_on_view_of_shared_storage_keys_storage_bases`,
  the initial binding had three separate allocations, all at storage
  offset zero. The directly loaded tensors `x` and `a` owned their
  allocations. The view's backing argument `b` was a leading slice of
  the third allocation. On the second call the direct loads stayed
  aligned. The offset-supplying argument changed backing alignment while
  the other two arguments stayed fixed.
  The observed facts on the same main revision and nightly were:

  | Alignment check | First binding | Second binding |
  | --- | --- | --- |
  | Direct tensor arguments meet descriptor alignment | Yes | Yes |
  | Derived view meets descriptor alignment | Yes | No |
  | Descriptors in selected program | 4 | 4 |

  Both selections returned the same bound kernel. The first aligned
  call ran on the GPU. For the second call, the check inspected the
  selected program and the tensor metadata without launching it.
- Since: on `main` when this entry was added.
- Why deferred: with static shapes the tensor of the trace is made from
  the argument's sizes and strides alone
  (`CompileEnvironment._to_fake_tensor`), and the key of a bound kernel
  holds no offset. A read that follows each call's tensor needs that
  tensor or that key changed for every kernel with static shapes: the
  proof that a tensor descriptor's base is aligned
  (`CompileEnvironment.tensor_descriptor_base_is_aligned`) reads the
  trace tensor's offset, and an offset in the key binds a kernel anew for
  every view it is called with. Refusing the read by name would take the
  uses that are right today: a tensor that starts its storage, and the
  offset handed back to `as_strided`. Apart from this entry's pin, no
  kernel of the examples, benchmarks and tests read the offset with
  static shapes when the entry was added (of the 109 reads of
  `storage_offset()` in `examples/`, `benchmarks/`, `test/` and
  `helion/_testing/`, 3 stood in a kernel, each with
  `static_shapes=False`).

  The dynamic descriptor case also needs to preserve the source of a
  folded offset through host views and use it for both live dispatch and
  exported kernels.

  Following each call's contiguity with dynamic shapes takes three
  changes: in the keys of a bound kernel, in the AOT export and in the
  fusion path of `torch.compile`. The read has to register a runtime
  input specialization on its input's contiguity where the method call
  is typed (`TensorAttributeType.propagate_call` and
  `CallableType.propagate_call`): that makes 10 of the 16 second calls
  bind anew, and leaves a view made in host code, an argument that host
  code transposes in place and a read in a function that host code
  calls, which have no input whose answer is their own. That key part
  has to be the classifier of canonical layouts
  (`_CanonicalLayoutClassifier`), or a call under a `torch.compile`
  capture leaves the warmed dispatch (`_capture_safe_specialization`)
  and the structural AOT export refuses the kernel
  (`export_runtime_guards`); the classifier then needs a field that
  decides a class which symbolic metadata does not prove, and its
  exported definition a field for it. And the answer of the capture has
  to be carried into Inductor's lowering
  (`helion/_compiler/_inductor/template_buffer.py`), or the kernels that
  the first two changes make right go on raising under a dynamic
  capture.
- Pinned by: the offset read ahead of the loop with static shapes, by
  `test/test_tensor_storage_properties.py::test_static_shapes_compute_with_a_storage_offset_of_zero`,
  and the refusal of a dense matrix's contiguity under a dynamic capture,
  by `test_a_dynamic_capture_refuses_a_dense_matrixs_contiguity` of that
  module; none for the data pointer and for the 16 second calls.

## dynamic-storage-offset-symbol-assumed-positive

- Area: tracing with dynamic shapes, every backend: the symbol of a tensor
  argument's storage offset, on PyTorch releases without
  pytorch/pytorch#208616 (2.15 and earlier; Helion's CI tests 2.13 and 2.14).
  Measured in PyTorch's fakeification alone (the reproducer below); that the
  CuTe backend's q4_gs32_zpf16 KV attention proof, which reads the inputs'
  offset symbols and their guards
  (`bf16_kv_attention._input_offsets_free`), misses such a comparison
  is inferred from it, not run.
- What is wrong: with `static_shapes=False` the environment's ShapeEnv keeps
  0 symbolic (`specialize_zero_one=False`), and PyTorch's fakeification
  creates a storage offset's symbol with `create_symbol`'s default
  `positive=True`. A tensor that starts its storage is traced with a symbol
  sympy treats as positive, so a comparison of its offset with 0 folds to
  False without a guard:

  ```python
  env = ShapeEnv(specialize_zero_one=False)
  mode = FakeTensorMode(shape_env=env)
  t = torch.zeros(4, 3, 2, 80, dtype=torch.uint8)  # at offset 0
  f = mode.fake_tensor_converter.from_real_tensor(mode, t, shape_env=env, source=LocalSource("k"))
  bool(f.storage_offset() == 0)  # False, and env.guards stays empty
  ```

  A host value that branches on `x.storage_offset() == 0` (through
  `torch.sym_ite`, for one) takes the nonzero arm for the very tensor the
  binding was traced with, and a proof or a key that reads the guards to
  learn which offsets the trace covered sees none. The reproducer was run on
  CPU with PyTorch 2.15 at the commit that adds this entry; no kernel of the
  tests reads it. With pytorch/pytorch#208616 (nightlies from 2026-12-11) the
  same reproducer traces the offset as the constant 0, and a nonzero offset
  gets a symbol that admits 0, so the fold is gone there; a dynamic binding
  then holds such a tensor's offset as a constant, as a static one does
  (tensor-storage-property-taken-at-trace-time; the q4 plan probes those
  bindings at symbolic offsets).
- Since: on `main` when this entry was added.
- Why deferred: the symbol is created inside PyTorch's
  `_create_symbolic_sizes_strides_storage_offset`, with no argument for its
  positivity; Helion would have to recreate every dynamic input's storage
  offset symbol on those releases (as
  `CompileEnvironment._at_symbolic_storage_offset` does for the q4 plan's
  probe, with `positive=None`), and the guards and keys of every dynamic
  binding would change with it.
- Pinned by: none.

## python-number-taken-at-a-hint

- Area: tracing of scalars, every backend: a Python conversion or
  comparison of a symbolic value that runs where the kernel is traced and
  hands the kernel a Python number. Eight forms. Forms 1 to 5 are `int()`
  (form 5 also `float()`) of an expression of a tile's block size; every
  config whose block size is not the one the trace assumed. Forms 6 to 8
  are `min()` of a block size in a host statement, `int()` of a float
  expression of a block size, and a limit of `F.hardtanh` that is an
  integer argument of the kernel; each of the three is a defect of its
  own.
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
- Why deferred: the number is made in the trace, before a backend sees the
  loop, so no backend's code is the place to stop it.
  `CompileEnvironment.check_config_values_unspecialized` refuses a value of
  `hl.register_tunable` that the trace evaluated at its hint; the same
  refusal for a block size's symbol that the trace replaced by anything but
  a named size would cover the five forms on every backend. It changes
  which kernels compile on every backend and in every form: a kernel that
  takes such a number is right at its default block size and compiles
  today. That needs a census of its own first, of the suite, the examples
  and the ported benchmark kernels, for kernels that evaluate a block size
  at its hint and work today. Forms 6 and 7 evaluate a block size at its
  hint as well. Form 8 evaluates an integer argument of the kernel, which
  a refusal for a block size's symbol does not name: for it the
  expression has to stay symbolic and be computed in host or device
  code, which changes the typing of scalars in the trace for every
  backend. It is a change of its own.
- Pinned by: `test/test_cute_block_size_sources.py` holds form 2 on CuTe,
  the element loop's refusal and the lane loop's render, and
  `test/test_metal_block_size_sources.py` its render on Metal; none for
  the numbers. That a clamp by such a number (forms 6 and 8) keeps
  its lowering is held, in the trace of every backend, by
  `test/test_clamp_bounds.py::test_a_number_that_tracing_took_at_a_hint_keeps_its_lowering`,
  and that a uint8 clamp by the integer of form 6 keeps its constant on
  CuTe by
  `test/test_cute_integer_extrema.py::test_a_uint8_clamp_by_an_integer_taken_at_a_hint_keeps_its_constant`.

## python-conversion-taken-at-the-binding-call

- Area: tracing of scalars, every backend: `int()` or `bool()` of an
  integer that depends on an integer argument of the kernel, and `int()`,
  `float()` or `bool()` of a float computed from integer arguments or,
  without static shapes, from a size. The conversion runs where the
  kernel is traced and hands the kernel a Python number; every later call
  with other values of those arguments, or with another size.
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
- Why deferred: what makes every call right is a key of the bound kernel
  by the value that the conversion asked for. That changes the kernel's
  dispatch key and the number of compiles of programs that work today: a
  project of its own, raised with the user. The few lines that refuse the
  conversion in device code instead, as `float(n)` is refused, stop
  kernels that compile today and are right at the values they are called
  with: for `int()` of a float alone that is 9 of the 22 forms on each
  backend. That is a new public behavior, and the user's decision as
  well.
- Pinned by: none.

## host-reads-of-a-filtered-list

- Area: host code of every backend. Type propagation of a collection whose
  contents only the run knows: the result of a filtered comprehension
  (`TypePropagation._evaluate_comprehension` in
  `helion/_compiler/type_propagation.py`), what the host code builds from
  it, and the reads of both (`CollectionType.propagate_getitem` and
  `_runtime_item`, `SequenceType.propagate_getitem`,
  `ClassType.propagate_attribute` and `TypeInfo.propagate_iter` in
  `helion/_compiler/type_info.py`; the tuple-target assignment,
  `TypePropagation._assign`).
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
- Why deferred: a fix types each read by what the runs can have at its
  place: the item itself where every run has one kind there, the first
  item as before with what else a run may have beside it, and a refusal
  where that proves a run for which the kernel is wrong. That is a design
  for the typing of host containers, not a correction of one rule: such a
  fix was written and reviewed three times, and each review found another
  route by which it handed out what the runs do not have. A fix has to
  cover all of these, with no kernel that is right today becoming wrong
  or refused and none that is refused today becoming wrong:
  - two collections of the same kinds in another layout (a pair
    `(float, int)` and a list of floats before an int), neither of which
    is read at the other's positions;
  - an index of the run, for a number and for an item of a collection
    that is another collection in another run;
  - a name beside a star, which may not be used, in the comparisons and
    truth tests that fold for the representative's value;
  - tensors of one dtype and rank and other static sizes, by every read:
    a subscript, an index of the run, a name beside a star, a helper's
    result, a slice (also one that the representative shows empty), a
    tuple or a dict that an index selects, an unpacking;
  - a tensor behind a value that is no tensor in an element, which is
    refused today where it is used as a tensor and must not start to
    compile with another tensor's sizes;
  - reads that are right only because two filtered lists have one length,
    which the typing does not know.

  Form 2 alone has no local fix either. What makes two subscripts right
  (`_runtime_item`: each number read is a value of the run) was measured
  for the names of an unpacking and for a field read by its name. For
  every name, it refuses 84 kernels of the survey that are right: an
  unpacking that takes a None beside the list compiles today, and
  `_runtime_item` refuses what is no number, tensor or collection. For
  numbers only, it turns 233 wrong kernels of the survey right and moves
  no other, but outside the survey a number that every run has stops
  being that number: with `kept = [k for k in (4, 4) if k <= x.size(0)]`
  and `size, *rest = kept`, `x.reshape(2, size)` compiles today, the
  literal that both elements share, and is refused with it
  (`shape '[2, u0]' is invalid for input of size 8`). A representative
  number stands for several values or is the one value that every run
  has, and the typing does not record which.
- Pinned by: none.

## host-scalar-float-floor-division

- Area: host scalar expressions in device code (a kernel's `float` argument
  and what is computed from it, a `torch.SymFloat`), on the Triton backend.
  CuTe, Pallas, Metal and FlyDSL refuse the expression
  (`BackendUnsupported`), and with it `math.floor(s / r)`, the integer
  whose float it is (the first three refuse every rounding of an operand
  that holds a quotient of float scalars: `float-arguments-read-as-fp32`).
  TileIR prints Triton's text and was not run.
- What is wrong: `//` of such scalars is PyTorch's `SymFloat.__floordiv__`,
  `sym_float(math.floor(a / b))`: the floor of the rounded quotient, one too
  high where the exact quotient lies just below a whole number. Python, and
  the `//` of tensors, divide the dividend less its remainder. With
  `s: float` and `r: float` kernel arguments:

  ```python
  for tile in hl.tile(x.size(0)):
      out[tile] = x[tile] + (s // 0.1)
  ```

  The Triton code adds
  `tl.cast(libdevice.floor(tl.cast(truediv, tl.float64)) + 0.0, tl.float32)`
  with `truediv = s / 0.1`, the floor of the float32 quotient (an integer
  would take it as `triton_helpers.rounding_to_int(tl.cast(s / 0.1,
  tl.float64), tl.int64, 'floor')`). On a B200 it adds 10.0 for `s = 1.0`,
  70.0 for 7.0 and 25.0 for 2.5, where Python's `s // 0.1`, and float32's,
  is 9.0, 69.0 and 24.0. `s // r` with `r = 0.1` is the same, and
  `0.7 // s` with `s = 0.1` adds 7.0 for 6.0. On `main` the code is
  `triton_helpers.rounding_to_int(s / 0.1, tl.int64, 'floor') + 0.0`, and
  the values are the same.
- Since: on `main` when this entry was added.
- Why deferred: the value is a symbolic expression that PyTorch builds,
  `ToFloat(FloorToInt(FloatTrueDiv(s, 0.1)))`, the one that
  `float(math.floor(s / 0.1))` builds, for which the floor of the quotient
  is right. Python's result takes a symbolic float floor division of its
  own (`SymFloat` has no remainder to build it from): in PyTorch, or a new
  function that type propagation and the device IR's tracing produce in
  place of `SymFloat.__floordiv__`, that the ShapeEnv evaluates for hints
  and that the expression printer of every backend prints.
- Pinned by: none for the value. The refusals: `test/test_pallas.py`
  (`test_a_scalar_function_without_a_pallas_form_is_refused`),
  `test/test_host_scalar_expressions.py`
  (`test_metal_refuses_a_scalar_function_it_has_no_text_for`) and
  `test/test_scalar_printer.py`
  (`test_the_floor_division_of_float_scalars_stays_refused`, CuTe).

## float-scalar-rounding-without-libdevice

- Area: scalar expressions of device code on the backends that print
  through the Triton printer without Triton's compiler and have no
  rounding form of their own: TileIR and FlyDSL. The rounding of a
  `float` kernel argument, of a float value that the host computes from
  one, or of a remainder of such scalars (`s % r`), to an integer by
  `math.floor`, `math.ceil`, `math.trunc` or `torch.sym_int`.
- What is wrong: under a PyTorch whose symbolic functions take the
  rounding of an integer symbol for the integer (`FloorToInt(n)` is `n`),
  the rounding is dropped, and the kernel computes with the scalar itself
  (with the remainder). With `s: float`,

  ```python
  for tile in hl.tile(x.size(0)):
      out[tile] = x[tile] + math.floor(s)
  ```

  adds 1.5 for `s = 1.5`, where Python adds 1; a whole value is right.
  Every backend did this while a float argument's symbol was named an
  integer, whose rounding such a PyTorch drops. The Triton backend rounds
  with Inductor's text, which calls libdevice, and Pallas and Metal with
  forms of their own, as does CuTe (`cute.math` on a Float64). For the two
  backends above the printer leaves every rounding that PyTorch dropped
  for integer symbols unrounded
  (`HelionTritonPrinter._print_rounding_to_int` asks `was_an_integer`), so
  that a kernel that rounds a whole float compiles and computes as it did;
  a rounding that PyTorch kept (`math.floor(s / 2)` in device code,
  `round(s)`) is Inductor's text there, as it was.

  A PyTorch that keeps the rounding of an integer symbol (`FloorToInt(n)`
  stays a rounding) dropped none, and no value is wrong there: every
  rounding is Inductor's libdevice call, on `main` and here. TileIR's
  compiler takes libdevice's floor and ceiling, which round as Python
  does, and fails on its trunc and llrint (`PassManager::run`), the calls
  of `math.trunc` and `round`; the FlyDSL backend refuses the rounding by
  name where `main` wrote it into a module that has no libdevice.

  FlyDSL is read from the printer's text, under a PyTorch of each kind,
  and was not run.  TileIR's kernels ran on a B200 under PyTorch 2.13,
  CI's TileIR job's, which keeps the rounding of an integer symbol: the
  floor and the ceiling of a float argument, of a quotient and of a
  rounding were Python's numbers at the values probed, and every kernel
  with a truncation or a `round` failed in TileIR's compiler, at this
  commit as below it.
- Since: on `main` when this entry was added.
- Why deferred: each backend needs a rounding of its own. TileIR's
  compiler fails on libdevice's trunc and llrint (`PassManager::run`;
  `test/test_misc.py` skips its libdevice tests there for that reason),
  and a FlyDSL module has no libdevice: a rounding that either compiles
  has to be found and measured on that backend, which the machines this
  was written on do not have (Triton's own `tl.floor` and `tl.ceil` call
  no libdevice and are what to try first on TileIR; truncation and the
  flush of a float32 subnormal would still need an answer there).
  Refusing the kernels instead would turn away those that are right
  today for whole values.
- Pinned by: `test/test_host_scalar_expressions.py`
  (`test_tileir_keeps_a_float_scalar_s_rounding_as_it_was`,
  `test_flydsl_refuses_a_scalar_function_it_has_no_text_for`).

## round-decimal-in-float32-without-float64

- Area: host scalar expressions in device code on the Triton backend, on a
  device without float64 (some XPU devices): `round(x, n)` of a float
  scalar expression that is no bare argument.
- What is wrong: Inductor's form rounds `10**n * x` in the scalar's
  float32 and multiplies by the float32 `10**-n`. With `s: float` and
  `r: float`,

  ```python
  for tile in hl.tile(x.size(0)):
      out[tile] = x[tile] + round(s / r, 1)
  ```

  is `libdevice.nearbyint(10.0 * (s / r)) * 0.1` and adds 0.8 for
  `s = 0.85`, `r = 1.0`, where Python rounds the float32 0.85
  (0.8500000238) to 0.9: ten times it is 8.5 in float32, a tie. Measured on
  a B200 on `main`, where every device has that form, and at this entry's
  commit with the printer's float64 check patched to fail. A device with
  float64 computes the product in float64
  (`HelionTritonPrinter._print_RoundDecimal`) and adds 0.9. `round(s, n)`
  of a bare argument is refused without float64; it was an internal error.
- Since: on `main` when this entry was added.
- Why deferred: no float32 product rounds a decimal place correctly, so the
  form needs arithmetic of its own (a product in two float32 words, or a
  correction step), and what replaces it has to be measured on a device
  without float64, which the machines this was written on do not have.
  Refusing the form there would turn away kernels that compile today.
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
- What is wrong: an integer that device code computes from a float is an
  int64 (a `long` on Metal), which does not hold a whole float from 2**63.
  Python's integer is unbounded; eager takes one below 2**64 as a uint64
  and raises `OverflowError` from there and below -2**63. With `s: float`
  and `n: int`,

  ```python
  for tile in hl.tile(x.size(0)):
      out[0, tile] = x[tile] + (round(s) + 1)
      out[1, tile] = x[tile] + math.floor(s * n)
  ```

  For `s = 1.5 * 2**63` and `n = 1` the kernel adds -9.223372e18 in the
  first row and 9.223372e18 in the second, where Python's number is
  1.3835058e19 in both: on a B200 under Triton, on `main` and at this
  entry's commit. For `s = 2.5` both rows are right.
  The rounding alone, where a float takes it (`x[tile] + round(s)`, a
  stored value, `torch.where`'s number), is the float rounding and has no
  integer in between (`host_function.float_rounding`): right at every
  float. The same arithmetic over `math.floor(s)`, `math.ceil(s)` and
  `math.trunc(s)` is an int64 as well, since this entry's commit: on
  `main` SymPy dropped those roundings (every symbol was named an
  integer), so `x[tile] + (math.floor(s) + 1)` computed `s + 1` in floats
  there, right for a whole `s` of any size and wrong for every `s` with a
  fraction. (That is a PyTorch that takes the rounding of an integer
  symbol for the integer; under one that keeps it, `main` computes the
  int64 as well.) On a B200 under Triton, at this entry's commit, that kernel
  adds -9.223372e18 for `s = 1.5 * 2**63`, 2**63, -1.5 * 2**63,
  3.4028235e38 and -3.4028235e38 (the saturated integer plus one wraps),
  where `main` adds `s + 1`; for -2**63, 3e10, 1.5, -1.5 and 2**-149 it
  is right, where `main` is wrong at 1.5 and -1.5.
  Under CuTe that kernel has these values at these arguments as well (a
  B200), where `main` added `s + 1`. The two rows above raised under
  CuTe on `main` (Triton's text in a CuTe kernel) and are refused by
  name there.
- Since: `round(s) + 1` and `math.floor(s * n)`: on `main` when this
  entry was added. Integer arithmetic over `math.floor(s)`,
  `math.ceil(s)` and `math.trunc(s)`: since the commit that added this
  entry, which keeps the rounding of a float scalar where `main` dropped
  it, under CuTe and Metal as well.
- Why deferred: computing the whole integer expression in float64 where a
  float takes it would be right past 2**63 and inexact between 2**53 and
  2**63, where the int64 arithmetic is exact (a product such as
  `math.floor(s) * n`): which range a kernel's integers serve is a
  decision about the language's integers, not a local correction, and
  integers past 64 bits would need a representation that no backend has.
  What a follow-up can refuse: where integer arithmetic takes the rounding
  of a float argument, the host function has the argument before the
  launch and can raise for one whose rounding an int64 does not hold, as
  a Triton launch raises for an int argument below -(2**63) or from
  2**64 (one from 2**63 launches as a UInt64:
  `int-argument-typed-by-its-value-on-triton`).
- Pinned by: `test/test_host_scalar_expressions.py`
  (`test_a_float_takes_a_rounding_with_no_integer_in_between`, the int64
  text of `math.floor(s) + 1`).

## float-arguments-read-as-fp32

- Area: compiled kernels, the Triton and CuTe backends and Pallas: a Python
  float argument of a kernel (`def k(x: torch.Tensor, s: float)`) where
  device code computes with it what Python computes with the double: a
  scalar expression of the argument (a rounding, a comparison) and, on
  Triton and CuTe, an fp64 tensor's operand (Pallas declines an fp64
  tensor by name).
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
- Why deferred: the type of a scalar argument is part of every kernel's
  launch on both backends (the signature Triton specializes a kernel by, the
  CuTe launcher's argument schema and its caches). Passing a double changes
  the generated code and the launch of every kernel with a float argument,
  fp32 and 16-bit ones included, which would then convert it themselves.
  A Pallas kernel has no place for a double as it is traced: the launcher
  traces it with JAX's 64-bit mode off (`_x64_scoped_jit_fn`: Pallas's
  index arithmetic is int32) and declines fp64 tensors, so the argument
  would take that mode, which changes what JAX makes of every other
  number of the kernel, or a wider form of its own with every operator on
  it. The roundings that CuTe, Pallas and Metal refuse wait for it,
  and those of a quotient of ints for a quotient that is Python's,
  which Triton's rounding does not have either
  (`int-quotient-divided-in-float32`):
  computed from a float32 argument, or with a float32 quotient, their
  number can miss Python's (the quotient above; `round(s)` for
  `s = 1.4999999999`, whose float32 is
  1.5; `math.floor(n / m + 1)` for `n = 2**24 + 1`, which a float32
  quotient of ints does not hold), so they stay the errors they were.
- Pinned by: none for the values. The refusals: `test/test_pallas.py`
  (`test_a_scalar_function_without_a_pallas_form_is_refused`),
  `test/test_host_scalar_expressions.py`
  (`test_metal_refuses_a_scalar_function_it_has_no_text_for`) and
  `test/test_scalar_printer.py`
  (`test_a_rounding_that_was_triton_text_stays_refused`, CuTe), each
  with the roundings of `helion/_testing/host_scalars.py`
  (`REFUSED_ROUNDINGS`).

## scalar-truncation-rewritten-before-lowering

- Area: host scalar expressions in device code, every backend that
  compiles the expression: `math.trunc` (and `torch.sym_int`, which
  truncates) of a quotient of two `int` kernel arguments, and of a
  remainder of two `float` kernel arguments.
- What is wrong: PyTorch's symbolic functions rewrite the truncation
  before a printer of Helion sees a rounding, in two ways. With
  `n: int`, `m: int`, `s: float` and `r: float` kernel arguments:

  ```python
  for tile in hl.tile(x.size(0)):
      out[tile] = x[tile] + math.trunc(n / m)
  ```

  computes the floor division of the two ints, where Python truncates
  the double `n / m`. A negative quotient that is not whole is floored:
  for `n = -7` and `m = 3` (and for 7 and -3) the kernel adds -3 where
  Python adds -2. A quotient that is not negative can be wrong as well,
  where its double is a whole number that the quotient is below: for
  `n = 2**54 - 1` and `m = 2` the double quotient is `2**53`, and the
  kernel adds 9007199254740991 where Python adds 9007199254740992; for
  `n = 3 * 2**60 - 1` and `m = 2**60` it is 3.0, and the kernel adds 2
  where Python adds 3. Where the double quotient is exact and not
  negative, the floor division is Python's number (3 for 7 and 2); it
  is at 7 and 3 as well (2), whose double is not exact. Triton's code
  is `triton_helpers.div_floor_integer(n, m)`. The expression is
  `TruncToInt(IntTrueDiv(u0, u1))` when Helion's device function asks
  `ShapeEnv.simplify` for it (`DeviceFunction._resolve_for_config`), and
  `(u0//u1)` when it comes back: `ShapeEnv.simplify`
  (`torch/fx/experimental/symbolic_shapes.py`, lines 7829 to 7840 of
  torch 2.16.0a0+gitaf8e8d1) replaces every such atom,

  ```python
  # TruncToInt(IntTrueDiv(a,b)) == FloorDiv(a, b)
  trunc_replacements[atom] = FloorDiv(base, divisor)
  ```

  which holds for the exact quotient where it is not negative, as a
  quotient of sizes is; Python truncates its double.

  ```python
  for tile in hl.tile(x.size(0)):
      out[tile] = x[tile] + math.trunc(s % r)
  ```

  adds the remainder itself. For `s = 7.5` and `r = 2.0` the kernel adds
  1.5 where Python adds 1; `math.trunc(s % 1)` adds 0.5 for 0 at
  `s = 1.5`. Triton's code is `triton_helpers.remainder_integer(s, r)`
  with no rounding behind it. The call of `math.trunc` hands type
  propagation `PythonMod(zuf0, zuf1)`, the remainder: PyTorch's
  `TruncToInt.eval` (`torch/utils/_sympy/functions.py`, line 1360)
  returns its operand,

  ```python
  if number.is_integer is True and not number.is_Float:
      return number
  ```

  and `PythonMod` declares `is_integer: bool = True` for its class
  (line 472), whatever its operands are. `FloorToInt.eval` and
  `CeilToInt.eval` ask `_is_integer_check_safe(number)` instead (lines
  628 and 608), which looks at a remainder's operands, so
  `math.floor(s % r)` and `math.ceil(s % r)` keep their rounding.

  The remainder's half is that of a PyTorch whose `TruncToInt.eval` has
  that test. One whose `TruncToInt.eval` returns a number's truncation
  alone keeps the truncation of a remainder, and Helion's printers see
  it: there Triton's code is the libdevice truncation of the remainder
  and the kernel adds Python's 1 at 7.5 and 2.0, on `main` and here (on
  the CPU, with libdevice's function computed by numpy). The quotient's
  half is the same under both: `ShapeEnv.simplify` rewrites it.

  Measured on the CPU at eight sets of arguments against Python, on
  `main` at 9f249f95a and at this entry's commit alike: the quotient is
  wrong at the two sets with a negative quotient in Triton's CPU
  interpreter, in a numpy model of CuTe's scalars and under
  `pallas-interpret`; the remainder at 7 of 8 sets (`s % r`) and 6 of 8
  (`s % 1`) in Triton's interpreter and under `pallas-interpret`. The
  two pairs with an `n` past `2**53` were run beside those sets in
  Triton's interpreter alone, at both trees, with a float64 `x` (a
  float32 one does not hold 9007199254740991). CuTe
  refuses a remainder of float scalars by name. Metal's code holds the
  floor division and the unrounded remainder; nothing ran on a Metal
  device or on a GPU. `torch.sym_int` of either operand gives the same
  numbers (-3 and 1.5, in Triton's interpreter). A host statement above
  the loop (`t = math.trunc(n / m)`, `t = math.trunc(s % r)`) computes
  Python's number there (-2 and 1).
- Since: on `main` when this entry was added.
- Why deferred: the wrong step is in PyTorch, not in Helion. For the
  quotient, what Python computes is the truncation of the double
  quotient; a truncating integer division is not that number (it gives
  9007199254740991 and 2 at the two pairs with an `n` past `2**53`, as
  the floor division does). Helion would have to keep the atom of a
  quotient of int arguments away from `ShapeEnv.simplify` and print its
  truncation, as it prints the roundings of such a quotient that
  PyTorch keeps. Under Triton such a rounding reads the float32
  quotient today (`HelionTritonPrinter._print_rounding_to_int`), which
  misses Python's number past `2**24`; the quotient that is Python's,
  the float64 division of the two ints where a float64 holds both, is
  what `int-quotient-divided-in-float32` defers. `HelionCutePrinter`,
  `HelionPallasPrinter` and Metal's `_MetalPrinter` refuse a rounding
  that SymPy keeps for integer symbols (`_print_rounding_to_int`): each
  would need a form of its own for the truncation of a kernel that it
  compiles today, and Pallas and Metal have no float64 to divide in.
  For the remainder, the rounding is gone when
  the call returns: `math.trunc`, `torch.sym_int` and `int` of such an
  operand would have to be intercepted in type propagation and in the
  device IR's tracing, with a rounding function of Helion's own (an
  unevaluated `TruncToInt` is dropped again by the next substitution)
  and its text in every backend's printer. Either changes what is
  generated, or what compiles, for a truncated quotient or remainder on
  four backends. Who holds such a form, by the source: one kernel of the
  test suite truncates an integer quotient, the half of a block size,
  which is not negative and exact in a double
  (`torch.sym_int(tile_b.block_size / 2)` in
  `test/test_reduction_strategy.py`): the rewrite is right for it. No
  example and none of the benchmark ports
  (`benchmarks/cute/better_benchmark/kernels`) rounds a quotient or a
  remainder of scalars.
- Pinned by: `test/test_host_scalar_expressions.py`
  (`test_pytorch_rewrites_two_truncations_of_scalars`, the two
  rewrites on PyTorch's functions;
  `test_a_truncation_that_pytorch_rewrites_computes_another_number`,
  the two kernels' code run in Triton's CPU interpreter; under a
  PyTorch that keeps the truncation of a remainder both pin that the
  truncation is there).

## int-quotient-divided-in-float32

- Area: host scalar expressions in device code, the Triton backend: the
  true division of two int scalars (`n / m` of `int` kernel arguments)
  and what reads it: a rounding to an integer that PyTorch keeps
  (`math.floor`, `math.ceil` and `round`, and `math.trunc` where
  `scalar-truncation-rewritten-before-lowering` does not apply), and
  every reader that is no rounding. CuTe, Pallas and Metal refuse a
  rounding of the quotient by name (`BackendUnsupported`); their other
  readers of the quotient were not run.
- What is wrong: Triton divides two ints in float32
  (`triton/language/semantic.py` of triton 3.9.0, line 325: "int / int
  (cast to tl.float32)"), where Python's quotient is a double, and the
  text that Inductor's printer writes for the quotient is `n / m`.

  ```python
  for tile in hl.tile(x.size(0)):
      out[tile] = x[tile] + math.floor(n / m)
  ```

  adds 16777216 for `n = 2**24 + 1` and `m = 1` where Python adds
  16777217 (a float32 does not hold `2**24 + 1`), and 3002399841058816
  for `n = 2**53 + 3` and `m = 3` where Python adds 3002399751580331.
  `math.trunc(n / m + 1)` adds 16777216 for 16777218 at the first pair,
  and with a float argument `s`, `math.floor(s + n / m)` adds 16777216
  for 16777217 at `s = 0.9`, `n = 2**24 + 1` and `m = 1`. Triton's code
  for the floor above is
  `floor = triton_helpers.rounding_to_int(n / m, tl.int64, 'floor')`.
  Of six such roundings (`math.floor`, `math.ceil` and `round` of
  `n / m`, `math.trunc(n / m + 1)`, `math.floor(n / m * 2)` and
  `math.floor(-(n / m))`) at 23 pairs with a divisor that is not 0 (an
  int64 `x`, in Triton's CPU interpreter with libdevice's functions
  computed by numpy), on `main` at 9f249f95a and at this entry's commit
  alike: 76 cells have Python's number, 56 another, and 6 are an error
  of Triton's (an int argument from `2**63` is a uint64, which Triton
  does not divide by a signed int). Of the 42 cells of the 7 pairs with
  both ints below `2**53` in size, 23 have another number.

  ```python
  for tile in hl.tile(x.size(0)):
      out[tile] = x[tile] * (n / m)
  ```

  With a float64 `x`, for `n = 7` and `m = 3` the kernel multiplies by
  2.3333332538604736 where Python multiplies by 2.3333333333333335, and
  for `n = 2**24 + 1` and `m = 1` by 16777216.0 for 16777217.0;
  `n = 7` and `m = 2` is right. Triton's code is `truediv = n / m`,
  `v_0 = tl.cast(truediv, tl.float64)` and `v_1 = load * v_0`: the
  float32 quotient, widened. Measured in Triton's CPU interpreter, at
  both trees.
- Since: on `main` when this entry was added.
- Why deferred: for a rounding, a float64 quotient under it changes
  results that are right today, and judging it takes tables of its own.
  A rounding that divides the float64s of the two ints
  (`tl.cast(n, tl.float64) / tl.cast(m, tl.float64)`) was measured
  against `main` in Triton's CPU interpreter. It has Python's number
  in the 23 cells above, and for three kinds of operand it makes a
  result wrong that `main` has right. An int of `2**53` or more: its
  conversion rounds ahead of the division, where Python divides the
  exact ints and rounds once, and for `n = 2**54 + 5` and
  `m = 2**53 + 3` the floor is 1, where Python and the float32 quotient
  have 2. A float argument beside the quotient: the kernel has the
  argument's float32 (`float-arguments-read-as-fp32`), and for
  `s = 0.9`, `n = 1` and `m = 10`, `math.floor(s + n / m)` adds 0 from
  the float32 0.9 and a float64 0.1, where Python and the float32 sum
  have 1. Arithmetic that SymPy folds
  (`float-sum-of-an-int-quotient-folded`): the expression of
  `math.floor((n / m + 9007199254740992.0) - 9007199254740992.0)` is
  that of `math.floor(n / m)`, `FloorToInt(IntTrueDiv(u0, u1))`, and
  for `n = 2**25 - 1` and `m = 2**24` Python adds 2 (its sum rounds to
  `2**53 + 2`), as `main` does with the float32 quotient, 2.0, where
  the floor of the float64 quotient is 1. So it is at that pair with
  the constant subtracted first and added after, with
  `4503599627370496.0` for the constant, and with
  `9007199254740991.0` subtracted (2 for 3). The first two kinds can
  be guarded where the rounding is printed (a select on the sizes of
  the two ints; the float64 quotient for a quotient alone or with one
  constant). The third cannot: the expression is the same, and so is
  the device graph, `floor = math.floor(truediv)` for both kernels.
  While the loop is traced the floor's operand is the `sub` of the
  sum; PyTorch's `make_fx` then replaces a node by an earlier one with
  the same expression, here the `truediv` (`dedupe_symints` of
  `torch/_inductor/fx_passes/dedupe_symint_uses.py`, called at line
  2015 of `torch/fx/experimental/proxy_tensor.py`, torch
  2.16.0a0+gitaf8e8d1). The guard needs what Python's operations were,
  recorded while the loop is traced: a change of the tracing, and of
  how the device IR holds a scalar that the loop computes, which is
  its SymPy expression today. For a reader that is no rounding, the
  quotient's type follows from Triton's typing of scalars, and a
  float64 quotient is right only for a reader that takes a float64.
  That reader is not known where the quotient is printed: the quotient
  is a statement of its own (`truediv = n / m`) ahead of the operation
  that reads it, and a name, a branch or a sum can stand between the
  two, as `HelionTritonPrinter._print_FloatPow` says of a power. That
  is the project of `float-arguments-read-as-fp32`, a double scalar
  whose readers convert it themselves. Pallas and Metal have no
  float64.
- Pinned by: `test/test_host_scalar_expressions.py`
  (`test_a_float_takes_a_rounding_with_no_integer_in_between`: the text
  of a rounding of the quotient, Inductor's for `n / 2` as it is:
  `floor = triton_helpers.rounding_to_int(n / 2, tl.int64, 'floor')`
  where PyTorch has that helper); none for the reader that is no
  rounding, and none for the numbers that miss Python's.

## float-sum-of-an-int-quotient-folded

- Area: host scalar expressions in device code, every backend that
  compiles the expression: a sum of float constants with a float that
  the device loop computes, the quotient of two `int` kernel arguments.
- What is wrong: PyTorch's symbolic floats add and subtract their SymPy
  expressions, and SymPy adds the constants of a sum (`Add.flatten`):
  `(q + c) - c` is `q` there, and not in IEEE arithmetic, where the
  sum rounds first.

  ```python
  for tile in hl.tile(x.size(0)):
      out[tile] = x[tile] + math.floor(
          (n / m + 9007199254740992.0) - 9007199254740992.0
      )
  ```

  Python's sum rounds to an even integer, and the kernel floors the
  quotient: it adds 1 where Python adds 2 for `n = 3` and `m = 2`, 3
  for 4 at 7 and 2, and 5 for 6 at 59 and 10. Triton's code is
  `floor = triton_helpers.rounding_to_int(n / m, tl.int64, 'floor')`,
  with no constant. A reader that is no rounding,
  `x[tile] * ((n / m + 9007199254740992.0) - 9007199254740992.0)`,
  multiplies by 1.5 where Python multiplies by 2.0 at 3 and 2: in
  Triton's CPU interpreter, in CuTe's thread simulator (a model) and
  under `pallas-interpret`; Metal's code is
  `truediv = static_cast(float, n) / m` and `v_0 = load * truediv`
  (read, not run). On `main` at 9f249f95a and at this entry's commit
  alike. CuTe, Pallas and Metal refuse the rounding by name at this
  entry's commit (`BackendUnsupported`), as they refuse any rounding
  of a quotient of ints. A float argument's sums are the host's
  (`_preserve_host_float_operation`): with a float argument `s` in
  place of `n / m` the launcher is handed
  `s + 9007199254740992.0 - 9007199254740992.0`, and both kernels have
  Python's number at `s = 1.5` and 3.5 where they ran, at both trees.
- Since: on `main` when this entry was added.
- Why deferred: the fold is SymPy's, on the expression of a symbolic
  float of PyTorch's symbolic shapes, when the loop's sum is traced.
  No line of Helion's does it, so no local correction exists. A sum
  that keeps Python's rounding needs a value of its own for each float
  operation of a device loop, in place of one expression: a change to
  how the device IR holds a scalar that a loop computes, on every
  backend.
- Pinned by: none.

## pallas-root-loop-bound-of-one-element

- Area: Pallas backend, the launch of a kernel whose loop outside device
  code has a tensor of one dim and one element for a bound (the
  launcher's grid in the generated host function). Measured under
  `pallas-interpret`; nothing ran on a TPU, so whether the device has
  it is not known.
- What is wrong: the kernel compiles, and its launch raises.

  ```python
  for tile in hl.tile(end):      # end = torch.tensor([3], dtype=torch.int32)
      out[tile] = x[tile] + 1    # x and out of 64 elements
  ```

  raises `ValueError: Grid must consist of Python integers and JAX
  Arrays: (<class 'torch.Tensor'>,)` when the kernel is called. The
  host function writes the launcher's grid from the device's read of
  the bound, `((max(0, end[0] - 0) + _BLOCK_SIZE_0 - 1) //
  _BLOCK_SIZE_0,)`, and evaluates it over the torch tensor: the count
  is a tensor where the launcher takes an integer. Called with a bound
  of 0 the kernel launches, since `max(0, ...)` is the number 0 then,
  and its result is eager's: the loop is empty. (A 0-dim tensor in the
  same place has no element zero on the host: every launch of a grid
  whose count reads it raised, and such a kernel is refused when its
  code is generated.) Triton and CuTe compile the kernel.

  On upstream main at a5e5b3a09.
- Since: on `main` when this entry was added.
- Why deferred: a refusal when the kernel is compiled would refuse a
  call that works, the empty loop, and the fix that makes the launch
  work cannot be judged here. The count of a loop's blocks is written
  once for every backend, as the device's read of the bound
  (`tile_strategy._range_tensor_value`, `Backend.scalar_load_expr`);
  Pallas's launcher evaluates that text on the host and takes Python
  integers. A fix writes the count a second time for the host, as an
  integer read of the bound. The loop that launches then covers part
  of its dim, which is the listed `pallas-tile-loop-over-part-of-a-dim`:
  the same loop with its bound read by `Tensor.item()` launches today,
  and writes elements 3 to 63 with what the statement computes from 0.
  So the launch fix alone turns an error into a wrong result, and
  judging the two together takes a TPU.
- Pinned by: `test/test_pallas_tensor_loop_bound.py`, under Pallas's
  interpreter: the launch error of the bound of one element, and the
  empty loop that launches.

## store-value-of-a-tiles-block-over-a-whole-dim

- Area: compiled kernels, Triton and CuTe backends: a subscript
  assignment, `hl.store` (also under an `extra_mask` of the tile's block),
  `hl.atomic_add` and `hl.atomic_cas` whose value is a tile's block where
  the subscript addresses a whole dim (a full slice, an `hl.arange` over
  the dim). Metal refuses each form that has an integer beside the slice
  or the range; with a 0-d index tensor in the integer's place it renders
  the assignment and `hl.store` through the slice, on upstream main as
  well (`out[row, :] = y[tile]`: in the rendered code every thread of the
  tile stores its element to each element of the row; rendered on the
  CPU, not run). Pallas refuses the range
  and the masked store, and raises on the slice when the kernel runs.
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
- Since: on `main` when this entry was added.
- Why deferred: the statement is right where one block holds the dim, as
  reference mode runs it, so it cannot be an error when the kernel
  binds. The check belongs where a config's block sizes are known, in
  each backend's lowering of a store, an assignment and an atomic: a
  value's dim that is a tile's block has to sit on a region dim of that
  tile, told apart from the dims of one element that those lowerings
  broadcast on purpose. It would refuse, at every block size, kernels
  that run today where their shapes agree: judging it takes the generated
  code of the suite and of the ports on every backend.
- Pinned by: `test/test_index_tensor_broadcast.py::test_an_atomic_of_a_tiles_block_over_a_sliced_dim_is_right_where_one_block_holds_it` holds the atomics through a slice ahead of 0-d index tensors where one block holds the dim; what smaller blocks give is not held. The refused set:
  `test/test_index_tensor_broadcast.py::test_an_operand_of_other_lanes_through_an_index_tensor_that_stands_twice`.

## atomic-add-of-a-one-element-value-block-under-triton-3-8

- Area: Triton backend under Triton 3.8.0 and 3.7.1: an atomic add of a
  value through index tensors that stand together and a tile, at a
  block size of 1 (`hl.atomic_add(out, [x, tile, 1], ...)` and
  `[x, rows[0], tile]`, with `x` an index tensor of two dims and the
  value the tile's block, one element along each other dim).
- What is wrong: the same generated code is eager's under Triton 3.9
  and another result under Triton 3.8.0 and 3.7.1 in Triton's CPU
  interpreter: Helion renders one text for the kernel under the three
  Tritons (by digest, at blocks of 1, 2 and 8). No device ran those two
  versions here, and what compiled Triton 3.8.0 or 3.7.1 does with the
  code is not measured (their TTIR was not read).

  ```python
  for tile in hl.tile(v.size(0)):
      x = 6 * hl.arange(4)[:, None] + hl.arange(6)[None, :]
      hl.atomic_add(out, [x, tile, 1], v[tile][None, None, :])
  ```

  With `out` of 24 x 6 x 3 zeros, `v` the six values 1 to 6 and
  `block_sizes=[1]`, run as written on upstream main a5e5b3a09 in
  Triton's CPU interpreter on a view inside a larger buffer: under 3.9
  the 144 elements of PyTorch's `out[x, :, 1] += v` on whole tensors
  hold eager's value and the rest of `out` stays zero; under 3.8.0 and
  3.7.1, 6 of the 144 hold eager's value and the others values that
  change from run to run (between 78 and 114 elements changed in 18 runs
  of this add and the next, here and on upstream main). The same add
  through `[x, rows[0], tile]` (`out` of 24 x 3 x 6, `rows = [1, 0]`)
  does the same. Its reach is the block size of 1: at blocks of 2 and 8
  both adds are eager's under each Triton, and `hl.store` of the same
  value through `[x, tile, 1]` is eager's at each block under each.
  Such a kernel's default config has a block of 8, and its config space
  has block sizes from 1 to 8, so a search can pick the block of 1. A
  value with dims of one element ahead of the region
  (`v[tile][None, None, None, :]`) is this same add here, where those
  dims are dropped, and Triton's rank error on upstream main.
  `store-value-of-a-tiles-block-over-a-whole-dim` notes the same
  behavior of these Tritons at a block of one element for its own forms.
- Since: on `main` when the entry was added.
- Why deferred: it is not Helion's code: the text is the same under the
  three Tritons and is eager's under 3.9; what differs is the older
  versions' interpreter. A refusal by Triton version would refuse
  kernels that are right under 3.9, and the code that compiled Triton
  3.8.0 and 3.7.1 runs is not measured.
- Pinned by: none. Under those Tritons the result changes from run to
  run, so no test can hold it.

## negative-symbolic-int-index-not-normalized

- Area: compiled kernels: a load, a store or an atomic in a device loop
  through a subscript with an integer entry that is symbolic (an int
  argument of the kernel, an int that a host statement computes from one, a
  tunable, a coordinate of a loop). On the Triton and CuTe backends: such
  an entry outside its dim when the kernel runs, and a literal entry
  outside its dim; and the tile of a loop that begins below 0 as an entry.
  On Pallas: a 0-d index tensor below 0 as the entry of a rolled scalar
  load.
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
  two dims and a tile inside a grid). Reference mode takes Python's
  slice of the tile: `x[-4:-2]` counts from the end, and `x[-2:0]` is
  empty.

  Pallas has its own lowering of a scalar index. In its interpret mode on
  the CPU, of 32 cells with a negative int argument inside its dim (a
  load, a store, `hl.atomic_add` and `hl.atomic_cas`; the entry in the
  first dim and in the last; `-1` and `-size`; static and dynamic shapes)
  28 equal eager and 4 are refused (a load with the entry in the first dim
  under dynamic shapes: "Pallas VMEM scalar load requires a static
  resident extent"). A 0-d index tensor is no integer of the program, and
  Pallas's rolled scalar load uses its element as it is: with a last dim
  of 65 elements, which the load pads to 128 lanes, the roll counts a
  negative element from the end of the 128 lanes, so -1 reads a padding
  lane (zeros) and -65 reads column 63, for a tensor that the host holds
  and for an element that the body loads (interpret mode; on origin/main
  as well), where an int argument of -1 or -65 reads eager's column. That
  is what `index-tensor-out-of-bounds` lists of an index tensor's
  elements on Triton and CuTe; its area names this Pallas case and
  points here. Metal's code is rendered and not run: it has Triton's
  select.
- Since: on `main` when this entry was added.
- Why deferred: an index outside its dim is `index-tensor-out-of-bounds`'s
  question asked of a scalar: what device code does with an index for
  which eager raises (a bound on every access, or a refusal when the
  kernel is called), and the answer has to be one for an index tensor's
  elements and for a scalar. A tile of negative coordinates has no meaning
  that eager gives it: a slice that ends at 0, or crosses it, is empty, so
  "from the end" exists for the loop's coordinates and not for its tile.
  What such a tile addresses (the elements from the end, nothing, or a
  refusal where the begin is known to be negative) is a decision about
  the language, and its code a select in every access through a tile.
  What a 0-d index tensor below 0 selects on Pallas is
  `index-tensor-out-of-bounds`'s question itself, asked of one more
  backend. For a literal, a check when the kernel is compiled is no fix
  either: a statement that never runs is no error in eager, and a kernel
  may hold one (`bounds[1]` of a tensor of one element in a loop that may
  run zero times,
  `test/test_cute_mma_dag_uniform_bounds.py::test_loop_local_bound_without_bounds_proof_is_not_speculated`).
- Pinned by: `test/test_zero_dim_index_subscripts.py::
  test_a_negative_symbolic_int_index_counts_from_the_end` (the select's
  text, which keeps an index below `-size` as it is; no test runs an index
  outside its dim), and `test/test_pallas_load_store.py::
  TestPallasVmemScalarLoad::test_a_zero_dim_index_tensor_keeps_the_roll_alone`
  (the roll's text for a 0-d index tensor, run at an element inside its
  dim). The test of `bounds[1]` above binds a kernel with a literal past
  its dim.

## load-through-scalars-is-rank-0

- Area: compiled kernels, Triton backend, the pointer lowering: an unmasked
  load whose subscript holds only scalars, `None`s and slices of one
  element (`x[3, None]`, `x[row, None, None]`, `x[3:4]`), the value that
  an atomic other than `hl.atomic_cas` returns through such a subscript
  (`hl.atomic_add(out, [row, slice(None)], 1)` on an `[N, 1]` tensor), a
  consumer whose code reads the rank of either or takes its rank from
  it (`torch.where`, `hl.join`), a block of one element beside tiles that
  `flatten_loops` made one dim (a pointwise operand, a stored value, a
  mask, an index tensor), and a `bool` mask of one element that the code
  holds as a block, at a pointer of fewer dims.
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
- Why deferred: the local fix (the block shaped zero for the unmasked load
  as well) was built and reviewed three times. With its dims the load is a
  block where every consumer had a scalar, and Triton pairs a block with a
  pointer, a mask and another block by rank: the fix needed a rule for
  every operand of a store, an atomic, the CAS and a mask, per kind of
  pointer and of target, and still failed ten kernels that compile on
  origin/main: a load of two dims of one element in a loop whose tiles are
  flattened is a `[1, 1]` block beside blocks of one physical dim, and
  `w[tile_m, tile_n] + x[3, None, None]` broadcasts to `[1, B]` where the
  scalar gives `[B]`. A fix that is right there has to tell a kept block
  from a scalar by something other than its typed dims, in every operand
  rule and in pointwise arithmetic, in every config of the loops.

  The operands of one element wait for the same thing: a rule that drops
  such an operand's leading dims goes by its type, and the type does not
  say what the code holds. `tl.reshape` of a scalar to `[1]` is an error
  of Triton's compilation ("'dtype' object has no attribute 'numel'"),
  and `out[tile] = x[3, None, None]` and
  `extra_mask=x[3, None, None] > 0`, typed `[1, 1]` and scalars in the
  code, compile today because Triton splats a scalar: a reshape of every
  operand that is typed with one element would fail them, and none
  leaves the mask of `hl.full` a block of more dims than its pointer.

  The correction in the consumers was built as well: each lowering that
  reads such a value's rank reshapes it to no dims, which Triton takes
  of a scalar and of a block alike, and broadcasts that to the dims it
  needs. It took a rule in each of them (the subscript and `unsqueeze`,
  `view`, `expand`, the pointwise operands, `torch.where`, the reshape
  of a pointwise reduction, scans, `permute`, `torch.stack`, `sort`,
  `topk`, `gather`, `hl.join`, index tensors, the operands of stores,
  atomics, `hl.atomic_cas` and masks, a stack tensor's mask and the
  value of a tensor descriptor), changed the code of kernels that
  compile today, and in three reviews in a row failed kernels that
  origin/main gets right, where `flatten_loops` makes tiles one dim or
  where another operand holds another rank than its type has:
  `torch.cumsum(torch.where(x[tile] > 0, x[tile], hl.full([1, 1],
  0.0)), 0)` summed along the tile, and `table[ids[3, None, None],
  cols[tile_m, tile_n]]` and `hl.join(w[tile_m, tile_n],
  x[3, None, None])` ended under `flatten_loops` in "Expected pointer
  argument to have shape ...". Its rule for a block pointer runs only
  under a Triton older than the 3.9 these tables were compiled with.
  The subscript and the `unsqueeze` stand alone: they have one operand,
  and their result's dims are all of one element.
- Pinned by: none.

## and-or-of-symbolic-numbers-in-device-code

- Area: the language's `and` / `or` in device code between numbers that are
  symbolic while the kernel is compiled, such as int and float arguments:
  `_and` / `_or` of `helion/language/_tracing_ops.py`: their fakes, and the
  code that the backends print for them. Bools, comparisons, a concrete
  left operand and host statements are not part of it.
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
- Why deferred: a fix has four parts, in every backend's device code. The
  fakes give two symbolic numbers a fresh symbol of the operands' type and
  a node, where they give a bool today. Each backend prints a select for
  numbers: Triton has no code of its own for the two ops, Pallas needs
  `jnp.where` for numbers while bools keep `&` and their own `or` (the
  tests of statically unrolled loops must stay Python bools), Metal a
  conditional expression, and CuTe's code for a literal operand has to be
  checked.
  Every `and` / `or` of bools and every chained comparison that compiles
  today has to keep its generated code, which takes a census of the suite
  and of the ported kernels. And the result is
  judged per backend: on a GPU for Triton and CuTe, a TPU for Pallas and a
  device for Metal. With the select, `n or 1` can be written in device code
  again.
  The order of the parts matters for Pallas. Its code for an `or` of two
  bools (a helper that takes `|` for a traced left operand and is Python's
  `or` for one that Python decides) judges an `and` / `or` node by its
  operands and believes the fake value of every other node
  (`_is_symbolic_bool` in `helion/_compiler/pallas/tracing_ops.py`). That
  is right only while no other node carries the bool fake of an `or` of
  numbers whose value is a traced number, such as
  `(tile.block_size - 256) or n`, which is `n` at a block size of 256:
  `5 | 7` is 7 where Python's `5 or 7` is 5. Today each such form is
  refused ahead of the `or` that would read it. A name merged by an `if`
  or carried around a loop, and a name read after the loop or `if` that
  assigned it, are refused while the device IR is built (the fake of
  `_phi` takes no symbolic bool). A name read inside a nested `if` or loop
  is derived again
  from the fake's expression, and its code generation raises the `no
  origin` error above. A change that lets one of them compile, for example
  by giving the fake's symbol an origin, has to give two symbolic numbers a
  number for their fake value first.
- Pinned by: none. `test/test_and_or_of_numbers.py` and
  `test/test_pallas.py` (`test_and_of_two_numbers_is_refused`) hold the
  refusals that stand in front of it, and
  `test_or_of_numbers_is_not_handed_on_as_a_bool` the refusals that
  Pallas's `or` of two bools relies on.

## symbolic-bool-number-taken-at-a-hint

- Area: tracing of scalars, every backend: a Python conversion of a
  symbolic bool that runs where the kernel is traced and hands the kernel a
  Python number or a Python bool. The bool is a comparison of a tile's
  block size, of an integer argument of the kernel or, without static
  shapes, of a size. A bool that compares a loop symbol (a grid index, or
  a tile's `begin`, `end`, `id` or `count`) is not in this entry: its
  conversions in the kernel's code, and in a Python function that the
  kernel calls with the bool, the symbol or the tile, are refused with a
  `TypeInferenceError`.
- What is wrong: the conversion is `int(bool)` or `bool()`. It is written
  (`int(b)`, `bool(b)`), or torch's own where the bool stands in `+`, `-`
  or `*` (`SymBool.__add__`, `__sub__`, `__mul__` and their reflected
  forms promote it with `int(bool)`), or made by a function that the
  kernel calls with the bool (`sum`, `any`, `all`, `torch.sym_int`,
  `operator.add`, `operator.truth`, an `if` in a helper function), by
  `in`, or by `==` of two tuples or two lists, which takes the truth of
  the `==` of each pair of items (`(n > 5,) == (True,)`, `(n,) == (9,)`).
  It runs on the hint of the bool's symbol, and the code holds the
  result as a constant: `v_0 = tl.full([], 1.0, tl.float32)` on Triton,
  `v_0 = jnp.array(1, dtype=jnp.float32)` on Pallas and `v_0 = 1` on CuTe.
  Each form is measured with `out[tile] = x[tile] + <form>` in
  `for tile in hl.tile(x.size(0)):` over float32 elements, at origin/main
  a2f18c2d0 and at the commit that added this entry, with the same outcome
  at both.

  1. A comparison of a block size. The hint is the loop's default block
     size. `(tile.block_size > 64) + 1` over 1024 elements adds 1 at every
     block size: right at a block size of 16, and every element wrong at
     256 and at 1024. At a block size of 256 the other conversions of that
     bool are wrong the same way, 25 uses in all: the arithmetic with the
     bool on either side, with a float and with a second bool, `int(b)`,
     `bool(b)`, the functions named above, a helper's `if` and `in`. Each
     is the same in Triton's code in Triton's CPU interpreter, in the
     kernel under pallas-interpret, and in CuTe's code bound on a CPU and
     run on a model of its threads.
  2. A comparison of an integer argument of the kernel. The hint is the
     value of the call that binds the kernel.
     `out[tile] = x[tile] + ((n > 5) + 1)` with `n: int`: the code bound
     with `n = 9` holds 2.0 and the code bound with 3 holds 1.0, and a
     later call with the other value reuses it. Under pallas-interpret one
     kernel called with 9 and then with 3 adds 2 in the second call where
     Python adds 1, and 1 for 2 in the other order; `int(n > 5)` is wrong
     the same way. On Triton no call was made on a GPU: `Kernel.bind`
     returns the same bound kernel for both values (on a CPU), and its
     code, run in Triton's CPU interpreter with the second value, is wrong
     the same way. So is the code of `x[tile] + ((n > 5,) == (True,))` and
     of `x[tile] + ((n,) == (9,))`: bound with 9 it adds 1 at 3, and bound
     with 3 it adds 0 at 9.
  3. A comparison of a size, without static shapes. The hint is the size
     of the call that binds the kernel.
     `out[tile] = x[tile] + ((x.size(0) > 64) + 1)` in a kernel with
     `static_shapes=False`: under pallas-interpret one kernel called with
     1024 elements and then with 32 adds 2 in the second call where Python
     adds 1, and 1 for 2 in the other order; `int(x.size(0) > 64)` is
     wrong the same way. On Triton no call was made on a GPU:
     `Kernel.bind` returns the same bound kernel for both sizes (on a
     CPU), and its code, run in Triton's CPU interpreter with the second
     size, is wrong the same way. With static shapes the comparison is a
     Python bool, each size binds a kernel of its own, and both calls are
     right.

  The bool alone, its `not`, an `if` on it and its use beside a tensor
  (`x[tile] * b`) are right: for a block size at 256, and for an argument
  and a size in the call that binds the kernel and in a later call, in
  both orders. `float(b)` of the bool of a block size or of an argument is
  no number taken at a hint: binding fails with `TorchOpTracingError`,
  which holds torch's `TypeError: float() argument must be a string or a
  real number, not 'SymBool'`.
- Since: on `main` when this entry was added.
- Why deferred: the number is made in the trace, before a backend sees the
  loop, so no backend's code is the place to stop it, and each of the two
  fixes changes programs that work today on every backend. A refusal like
  the one for a loop symbol would refuse kernels that are right: a kernel
  that converts a comparison of a block size is right at the loop's
  default block size, and one that converts a comparison of an argument or
  of a size is right in every call whose comparison agrees with the first
  call's. It needs a census of its own first, of the suite, the examples
  and the ported benchmark kernels, for kernels that take such a number
  and work today. Keeping the bool symbolic was tried for the arithmetic,
  with a promotion in the one function that evaluates a binary operator
  (`torch.sym_ite(b, 1, 0)`, whose expression is printed as a conditional
  expression): for an argument, Triton's code is right in both call orders
  in Triton's CPU interpreter, and the kernel raises
  `TracerBoolConversionError` under pallas-interpret, whose code needs its
  own text for the conditional; CuTe was not run on a device. It changes
  the generated code of every such kernel on every backend, and it does
  not reach `int()`, `bool()` or a conversion inside a called function,
  which have no symbolic result to hand back. A third way, for an argument
  and a size: put the bool's backed symbols into `env.specialized_vars`
  when it is converted, as `CompileEnvironment.is_singleton_size` does
  for a size that is 1, so that a call whose comparison disagrees binds a
  kernel of its own. It changes the number of compiles, and with it the
  code, of kernels that work today.
- Pinned by: `test/test_loop_symbol_bool.py::test_a_bool_of_no_loop_symbol_is_not_refused`
  holds that conversions of a bool of an argument, of a size and of a
  block size bind; none for the numbers.

## symbolic-bool-value-takes-float-comparisons-as-complementary

- Area: tracing of scalars, every backend: a symbolic bool that compares
  a float (`a > 5.0` with `a: float`) and is negated, or combined with
  its opposite comparison, where device code is written from the bool's
  value in the trace and not from what the kernel computes. A Python
  conversion of a symbolic bool (`int(b)`, `b + 1`) is another defect:
  `symbolic-bool-number-taken-at-a-hint`.
- What is wrong: the value of a symbolic bool while the kernel is traced
  is a sympy expression, and sympy's logic takes `a > 5.0` and `a <= 5.0`
  as each other's negation: its `Not` of one is the other, so is its
  `Xor` of one with `True`, its `Or` of the two is `True` and its `And`
  `False`. A NaN makes both comparisons false, so Python's
  `not (a > 5.0)` is `True` where `a <= 5.0` is `False`. The kernel
  computes its own `not`, `and` and `or`, but device code that is written
  from the value is wrong for a NaN, and right for every other float.
  In a loop `for tile in hl.tile(x.size(0)):` with `a = NaN`:

  1. The `not` beside the opposite comparison.
     `out[0, tile] = x[tile] + (a > 5.0)` and
     `out[1, tile] = x[tile] + (not (a <= 5.0))` compute one
     `gt = a > 5.0` for both rows: 0 and 0 are added, Python adds 0 and 1.
     The device walk reads the variable that holds an equal expression.
  2. A comparison of the `not`.
     `out[tile] = x[tile] + ((not (a > 5.0)) == False)` adds 1, Python 0:
     the code compares `a <= 5.0` with `False`.
  3. A host statement's `not`, read in the loop. With
     `flag = not (a <= 5.0)` before the loop,
     `out[0, tile] = x[tile] + (a > 5.0)` and
     `out[1, tile] = x[tile] + flag` add 1 and 1, Python 0 and 1: the
     loop's own comparison reads the host variable.
  4. `^`. `out[tile] = x[tile] + ((a > 5.0) ^ True)` adds 0, Python 1.
  5. `or` and `|` of the two comparisons, written again. With
     `either = (a > 5.0) or (a <= 5.0)` before the loop,
     `out[tile] = x[tile] + either` adds 1, Python 0; so does
     `out[tile] = x[tile] + ((a > 5.0) | (a <= 5.0))`. The loop's own
     `(a > 5.0) or (a <= 5.0)`, read where it stands, is right.
  6. A function that the kernel calls on the bool.
     `out[tile] = x[tile] + torch.sym_not(a > 5.0)` adds 0, Python 1.
  7. An expression of integers that is a NaN. With `n: int` at 0,
     `out[tile] = x[tile] + ((not (n * math.inf > 5.0)) == False)` adds
     1, Python 0.

  What was run: Triton's code in Triton's CPU interpreter, all seven
  forms at origin/main a2f18c2d0 and at the commit that added this
  entry, with the same additions at both; forms 1 to 6 are right there
  at 7.0 and 2.0, form 7 at `n = 3`. Under pallas-interpret forms 1 and
  2 at both trees and forms 3 to 6 at the commit, with the same wrong
  additions; form 7 was not run there. CuTe was not run: its code is
  written from the same values. By the code and not run: a `while`
  loop's test, and the equality that a join of two branches asks of two
  symbolic bools (`NumericType.known_equal`).

  Loud, and no part of the defect: in device code `==` and `!=` of a
  symbolic bool with the int 0 or 1, and `is` / `is not` with a bool,
  are refused with `TypeInferenceError`, for every bool. They are not
  computed from the bool's value instead (`b == 1` as `b == True`),
  because of this defect: sympy folds the `|` of form 5 to `true`, so
  `((a > 5.0) | (a <= 5.0)) == 1` computed that way adds 1 for a NaN
  where Python adds 0 (measured), and no check of the value can see a
  comparison that is no longer in it. `==` and `!=` with `True` or
  `False` are computed from the value: right for a comparison that is no
  negation (`(a > 5.0) == False` adds 1 for a NaN, as Python does), wrong
  for form 2.
- Since: on `main` when this entry was added.
- Why deferred: the fix is a redesign of how device code takes a
  symbolic bool, not a local correction. The value is built wherever
  symbolic bools are negated or combined:
  - the fake of `_not` in `helion/language/_tracing_ops.py`
    (`sympy.Not`): the device walk's `not` (`_trace_not` in
    `helion/_compiler/device_ir.py`). Forms 1 and 2.
  - `_eval_unary_impl` in `helion/_compiler/type_info.py`
    (`torch.sym_not`): type propagation's `not`, the value of a host
    statement. Form 3.
  - `_eval_binary_op` in the same file (`left ^ right`, sympy's `Xor`;
    `left | right`, `left & right`), in both passes. Forms 4 and 5.
  - the fakes of `_and` and `_or` in `helion/language/_tracing_ops.py`
    (`sympy.And`, `sympy.Or`) and `_bool_op` in
    `helion/_compiler/type_propagation.py` (`left.value | right.value`).
    Form 5.
  - `visit_Call` in `helion/_compiler/device_ir.py` and
    `CallableType.propagate_call` in `helion/_compiler/type_info.py`: a
    Python function that the kernel calls is run on the kernel's values
    and uses torch's own operators (`torch.sym_not`, `operator.xor`, or
    `^` in a helper function). Form 6.

  A predicate in the first two places was built and measured: the value
  `Eq(b, False)`, which sympy keeps, for a bool that names a symbol that
  is no integer. Forms 1 to 3 are right with it; forms 4 to 7 are as
  they are. A predicate on the sides of each comparison, which form 7
  needs (the kind of the symbols does not say whether an expression can
  be a NaN), could reach `^`, `|` and `&` in the same way. None reaches
  form 6: there is no place in Helion that builds that value. So the
  defect is not in the places that negate. It is that the value of a
  comparison of a float is a sympy relation, which sympy's logic
  rewrites wherever it meets one. The fix has to keep what the kernel
  computes instead of that value wherever device code reads a symbolic
  bool (a comparison of the bool, a variable reused for an equal
  expression, a host variable read in a loop, a scalar that a nested
  device graph captures, in every backend's printer), or give such a
  comparison a value that sympy cannot rewrite. Either changes the
  generated code of kernels that negate or combine such comparisons and
  work today for every float but a NaN.
- Pinned by: none.

## lower-rank-operand-placed-at-the-first-dim-of-its-size

- Area: where a pointwise operand of lower rank than the result is placed
  (`TileStrategyDispatch.broadcast_expand_dims` in
  `helion/_compiler/tile_dispatch.py`, and the code that states the same
  rule: `rebound_dims.operand_positions`,
  `cute/cute_reshape.py::rebound_block_dims`, Metal's
  `free_arange._broadcast_positions` and
  `positional_rebind._operand_positions`). Measured on Triton's CPU
  interpreter and under pallas-interpret.
- What is wrong: an operand's dim goes to the first dim of the result that
  its block names, and the block of a literal dim is found by the dim's
  size. Where two dims of the result have one size, an operand that
  broadcasting aligns with the last of them is placed at the first:

  ```python
  for tile in hl.tile(out.size(0)):
      values = (hl.arange(4).unsqueeze(1) * 10 + hl.arange(4)).float()
      out[tile] = values.mean(1).sum() + tile.index * 0
  ```

  Triton's code has `iota[:, None]` for the second range, where
  `[None, :]` is its place, so the value is 4 x 1: the kernel gives 16.5
  where eager PyTorch gives 66 (`sum` 66 for 264, `amax` 66 for 72, `var`
  317.625 for 6.667, `std` 28.579 for 5.164), the same numbers on Triton
  and under pallas-interpret. With two dims of three elements `amax`
  gives 33 for 36 on both. On Triton `var`, `std` and `var_mean` do not
  compile there (`ShapeMismatch: Shape mismatch between [3, 3] and
  [4, 1]`); under pallas-interpret `var` gives 134.444 and `std` 15.556
  for 3. Triton's stop is an accident of padding, not a check of the
  placement: the
  variance's first buffer is the sum of the mean with the reduced dim
  kept, 3 x 1 for any value of three rows; the node that stands for it
  has a padded value, 4 x 1, and the broadcast check of the squared
  deviations' lowering compares that with the value of 3 x 3.
  `inductor_lowering.create_extra_node` keeps the padded value where the
  buffer, or a value that it is computed from through any number of
  statements, has two dims of one size
  (`tensor_utils.sizes_tell_dims_apart`): the values in the bodies of the
  `for` loops and the branches below the buffer are asked too, and a
  `while` loop below it, which is not entered, keeps the padded value;
  with the buffer's own size the two kernels would compile and give a
  variance of 0 for 3. Nothing stops a value of 4 x 3 x 4 whose last
  operand has one dim: its variance along the last dim is 0 for 20 on
  Triton and 87525.4 under pallas-interpret. Both
  operands written with the result's rank (`hl.arange(4)[:, None] * 10 +
  hl.arange(4)[None, :]`) are right, and so are two dims of different
  sizes.
- Since: on `main` when this entry was added.
- Why deferred: the rule stands in the five places above, which have to
  agree, and the views, reshapes and reductions of every backend read it.
  A correction alters results of programs that work today, in subsystems
  that the lowering in which this entry was found does not touch. Two
  kernels are right through the first match: another pass has dropped a
  `None` of a subscript and typed the operand without it, and the first
  match puts the operand where the `None` had it. With the operand placed
  as it is typed, the gradient of `x` that `helion.experimental.backward`
  gives for `acc = acc + (x[tile_k, tile_m] * c[tile_k, None]).sum(0)`
  with `x` of 64 x 32 turns wrong
  (`autodiff-subscript-entries-by-position`; its gradient of `c` is wrong
  either way). And a Pallas kernel with `pallas_pre_broadcast=True` that
  is right today no longer compiles: a `running` of [b, 2], carried
  through an inner loop that uses `running[:, :, None]`, is added after
  that loop to an `acc` of [b, 2, 128] as `acc[:, None, :, :] +
  running[:, None, :, None]`, and the sum is expanded to [b, 2, 2, 128];
  with 8 rows in one block JAX raises `ValueError` for [8, 8, 2, 128]
  against [8, 2, 2, 128]. It is one of the
  pre-broadcast kernels that `pallas-subscript-entries-by-position`
  calls right today at the end of its form 16, where the pass drops both
  `None`s of `running[:, None, :, None]`; it is not that form's own
  kernel, which fails already. Those two passes have to keep the `None`
  they drop before the placement can follow the typed operand; after
  that it has to be judged on each backend's suite.
- Pinned by: `test/test_padded_range_variance.py::test_a_value_with_two_dims_of_one_size_keeps_its_padded_buffer`
  (the `ShapeMismatch` of the variance of 3 x 3).

## padded-extra-buffer-of-a-value-with-two-dims-of-one-size

- Area: `inductor_lowering.create_extra_node`, the fake value of a buffer
  that a lowering makes beside its result (the sum of a `mean`; the mean
  and the squared deviations of `var`, `std` and `var_mean`), on every
  backend that pads the tensor factories (all but Pallas). Measured on
  Triton's CPU interpreter.
- What is wrong: where the buffer's shape, or the shape of a value it is
  computed from through any number of statements, has
  a literal size above one at two dims
  (`tensor_utils.sizes_tell_dims_apart`; the values in the bodies of the
  `for` loops and the branches below the buffer are asked too), or where
  a `while` loop stands below the buffer, the buffer's fake value is made
  by the padded factories, as every such buffer's was. A fully concrete
  shape they round up, each dim to a power of two; a `_mask_to` of the
  value then finds no block for a dim that is no power of two, and the
  lanes past that dim join the reduction. (A shape that also holds a
  symbol is not rounded: a literal dim below 16 stays and one of 16 or
  more is named by the reduction dim of its size, so its mask is found.
  This entry is about fully concrete shapes.)

  ```python
  for tile in hl.tile(out.size(0)):
      values = (
          hl.arange(4).unsqueeze(1).unsqueeze(2) * 100
          + hl.arange(4).unsqueeze(0).unsqueeze(2) * 10
          + hl.arange(3)
      ).float()
      out[tile] = values.var(2).sum(1).sum(0) + tile.index * 0
  ```

  gives 48 where eager PyTorch gives 16. The value is right here: the
  last range has a size of its own and stands at its dim. The fourth lane
  of the dim of three joins the sum of the squared deviations. A value
  whose sizes all differ (3 x 5, 4 x 3, a range of three alone) has a
  buffer of its own size and the right variance.
- Since: on `main` when this entry was added.
- Why deferred: sizes do not tell this value from one of the same shape
  whose operand stands at the wrong one of two dims of one size
  (`lower-rank-operand-placed-at-the-first-dim-of-its-size`). For such a
  value the padded size can be what stops a kernel that would return a
  wrong result: it is for the variance of 3 x 3 there, where the padding
  changes the buffer of the mean; it stops nothing in the kernel above,
  whose mean has a buffer of 4 x 4 x 1, the same padded or not. A guard
  that reads sizes cannot single out the shapes where the stop fires, so
  giving these buffers their own size takes the correction of that
  placement first.
- Pinned by: none (`test/test_padded_range_variance.py::test_sizes_tell_dims_apart`
  holds which shapes keep the padded value).

## epilogue-split-through-a-view-that-regroups-the-tile

- Area: epilogue subtiling (`helion/_compiler/epilogue_subtiling.py`:
  `_trace_pointwise_chain`, `_clone_pointwise_piece`), the tile split, under
  a config that names `epilogue_subtile`.
- What is wrong: the chain of ops ahead of a store takes every `aten` op,
  views among them, and the split runs each op of the chain on the halves
  of the tile with the op's own arguments. A view that keeps the split
  tile's dim but regroups the tile's elements cannot run on a half:

  ```python
  for tile_m, tile_n in hl.tile([x.size(0), x.size(1)]):
      tile = x[tile_m, tile_n]
      out[tile_m, tile_n] = tile.transpose(0, 1).reshape(tile_m, tile_n) * 2.0
  ```

  With a 64 x 64 input, `block_sizes=[64, 64], epilogue_subtile=2` on
  Triton (a B200): `ShapeMismatch: Shape mismatch between kernel operands`
  at the compile of the split code; without the option the kernel is right.
  The bind offers the split for it
  (`ConfigSpec.epilogue_subtile_candidate_enabled`). A search draws the
  option only for a kernel with a contraction of 1,024 elements or more, so
  such a store meets the error through a config that names it.
- Since: on `main` when this entry was added.
- Why deferred: the other views of a chain split right, measured the same
  way with 0 of 4,096 elements wrong: a view of the same dims
  (`tile.reshape(tile_m, tile_n)`), a permute alone
  (`out[tile_n, tile_m] = tile.permute(1, 0) * 2.0`) and a new axis with
  its removal. Among the candidates of the suite's tests on Triton, 97 have
  a view, a squeeze, a permute, an unsqueeze, an expand, an alias or a
  matmul on the chain, and 9 of the 250 ported `better_benchmark` kernels a
  permute. A rule that refuses the form above without taking the split from
  those has to say, per op, which of its arguments a piece changes; it
  needs a census of these chains and device runs of its own. The checks
  that exist withhold the split from a chain that gives up a dim of the
  tile (a reduction of it, a view that folds it into another dim) and from
  a chain without a value ahead of it.
- Pinned by: none.

## epilogue-slice-split-beside-a-second-operand-or-a-reduction

- Area: epilogue subtiling (`helion/_compiler/epilogue_subtiling.py`:
  `_find_static_slice_split_candidate`, `_rewrite_chain`,
  `_clone_pointwise_piece`), the split along a full slice of the store's
  subscript, which a store through a tensor descriptor takes ahead of the
  tile split: a Triton config that names `epilogue_subtile` and stores
  through descriptors (`indexing="tensor_descriptor"`, which
  `ConfigSpec.fix_epilogue_subtile_store_indexing` sets for the stores of
  a subtiling config that lists its indexing per memory op).
- What is wrong: the slice split halves the one value at the head of the
  chain along its dim under the `:` and runs each op of the chain on a half
  with the op's other arguments as they are. A chain whose elementwise
  ops, ahead of any other op, meet an operand from outside it over the
  slice is not offered that split
  (`_whole_operand_spans_slice`). Three other kinds of chain do not follow
  the halves either and are offered it: the config fails before anything
  is stored, and without the option the kernels are right. The errors
  below are those of static shapes. With symbolic shapes a descriptor
  config with `epilogue_subtile=2` is refused when the code is rendered
  (`BackendUnsupported`: "derived tensor shapes involving a padded or
  rolled reduction axis"), for these three kernels and for three that
  split right with static shapes. The head read by a second argument of
  a product:

  ```python
  for tile_m in hl.tile(x.size(0), block_size=16):
      v = x[tile_m, :]
      out[tile_m, :] = torch.sigmoid(v) * v
  ```

  With `x` and `out` of 64 x 32 and
  `indexing="tensor_descriptor", epilogue_subtile=2`: `ShapeMismatch: Shape
  mismatch between [u0, 16] and [u0, (u1//2)]` when the code is rendered
  (a select that reads the head twice, `torch.where(v > 0, v, 0.0)`,
  splits right). An operand from outside over the slice that enters the
  chain behind a reduction or a view: `out[tile_m, :] = x3[tile_m, :,
  :].sum(-1) + y[tile_m, :]` with `x3` of 8 x 64 x 16, `y` of 8 x 64 and
  a block of 4: `ShapeMismatch: Shape mismatch between [u0, 32] and [u0,
  u1]` at render. A reduction of a dim ahead of the slice, which moves
  the slice to another dim of the head:

  ```python
  for tile_n in hl.tile(x3.size(2), block_size=16):
      out[:, tile_n] = x3[:, :, tile_n].sum(0)
  ```

  With `x3` of 8 x 64 x 16 and `out` of 64 x 16, the head is halved along
  the summed dim, and each half's sum, of 64 rows, is reshaped to the 32
  rows of a piece: `ValueError: reshape() cannot change total number of
  elements in tensor` from Triton's shape check
  (`triton/language/semantic.py`), measured in Triton's CPU interpreter,
  which builds the code through that check. With pointer indexing this
  store is split along its tile and is right (a B200).
- Since: on `main` when this entry was added.
- Why deferred: the slice split is right for other chains that leave the
  head's rank or read the head twice, measured in the interpreter: the
  select above, a transpose stored through `out[:, tile_n, tile_m]`, and a
  row reduction behind the slice (`x[tile_m, :, :].sum(-1)`). A rule for
  the three kinds has to follow the dim under the slice through each op of
  the chain (a reduction, a view, a permute) and to know which arguments
  of an op the split halves (the head in a select, not in a product). A
  check of that reach, which admits a chain only when each op is
  elementwise in the head's rank with no other operand over the slice's
  dim, or reduces dims behind it, was measured and left out: beyond the
  chains that are withheld now it takes the slice split from 65 more
  candidates among the suite's tests on Triton, from 124 more on CuTe
  and from 4 more in the 250 ported `better_benchmark` kernels, those
  right chains among them; and a store it refused went on to the tile
  split, which broke one that is right today (`out[:, tile_m, tile_n] =
  x[:, tile_m, tile_n].transpose(1, 2).reshape(4, tile_m, tile_n) * 2.0`
  at `block_sizes=[64, 64]`: right split along the leading slice, a
  `reshape()` error where it runs split along the tile). Judging such a
  rule takes a census of those chains by value.
- Pinned by: none.

## pallas-subscript-entries-by-position

- Area: Pallas backend: two analyses of a subscript with a `None`, in
  `helion/_compiler/pallas/` `backend.py` and `tracing_ops.py`. Forms 14
  and 17 at the default config; form 16 needs `pallas_pre_broadcast=True`.
- What is wrong: these sites take the position of a subscript entry for a
  dim of the value or of the tensor. The two differ behind a `None` (a
  position and a value dim, no tensor dim) and behind a scalar index (a
  position and a tensor dim, no value dim). An audit of the backend found
  sixteen forms; 14 and 16 below are the ones that are left, under the
  audit's numbers. The backend answers the other fourteen. It places
  what stands behind a subscript entry by the dims of the value that the
  entry makes, which corrects eight (1 to 3, 7 to 10 and 12) and, for an
  int32 table, 13; it declines 11 and, for a float table, 13 with
  errors of their own (`gather.build_gather_plan`,
  `plan_tiling.minimum_resident_block_elements`), which makes them limits
  of the backend; and 4, the float gather's `None` axis, is recorded in
  `pallas-one-hot-products-spread-non-finite`. A store or an atomic
  drops its subscript's new axes from the value it writes, which
  corrects 5 and 6, and the backend declines 15, a store with a `None`
  on a row tile that the ordered carry stitches, with an error of its
  own (`ordered_carry.emit_carry_store`): a limit as well. Form 17 is
  from an audit of every reader of a subscript in the compiler, and is
  form 14's analysis again. None of the three below returns a wrong
  result: forms 14 and 17 are another block-size space, form 16 an
  error on a valid program.

  Measured under `pallas-interpret` (JAX's interpret mode on the CPU),
  with fp32 inputs of 128 x 128 where no shape is given; reproduced on
  upstream main at a2f18c2d0, and the same with the other fourteen
  answered as above.
  There is no TPU on the machine: nothing was compiled for one, and what
  form 14's block does there is not known.

  Form 14. `backend.adjust_block_size_constraints`: a load `b[None, t]`
  that a helper function makes (`b` of 256) is charged to dim 1 of a 1-D
  tensor, alignment 1 for 128: the block's minimum is 8 and its default
  32, where `b[t]` gives 128 and 128. Bind only.

  Form 17. The same analysis, in its walk over the kernel's source
  (`TensorTiledAccessAnalyzer.visit_Subscript`), skips a literal `None`
  only. A new axis spelled `torch.newaxis` counts as a dim, and the tile
  behind it is charged to the next one: for `x` of 512 x 512,
  `x[torch.newaxis, tile_m, tile_n]` gives the block minimums [128, 128]
  and the default blocks [128, 128], where `x[None, tile_m, tile_n]` and
  `x[tile_m, tile_n]` give [8, 128] and [32, 128]. With no subscript in
  the source, form 14's walk reads `hl.load(x, [None, tile_m, tile_n])`
  as the minimums [128, 1] and the default blocks [128, 32]. Bind only.

  Form 16. `tracing_ops._annotate_pre_broadcast` and
  `_rewrite_outer_subscripts_for_pre_broadcast` drop every `None` of a
  subscript that ends in one. With a carried `running` of [b, 2],
  `acc + running[:, None, :, None]` (also `[:, :, None, None]`) for an
  `acc` of [b, 2, 2, 128] raises `ShapeMismatch: Shape mismatch between
  [u0, 2, 2, 128] and [1, u0, 2, 128]` in the loop; the same add after
  the loop raises `InductorLoweringError: AssertionError: expect_true
  failed for Eq(2, u0)`. Both are right with `pallas_pre_broadcast=False`,
  and the one after the loop also with the axes added in two steps
  (`running[:, :, None][:, None, :, :]`). Dropping only the trailing
  `None`, the one that stands for the pre-broadcast dim, makes the three
  kernels right (tried). It also changes the code of kernels that are
  right today: where the sizes tell the dims apart, a later step puts the
  dropped axis back (`x[:, :]`, then `[:, None, :, :]`), and those
  kernels would load `x[:, None, :]` instead.
- Since: on `main` when this entry was added.
- Why deferred: each of the corrections is a few lines, and each changes
  what kernels that work today get. Form 16's changes the code of
  kernels that are right today in the pre-broadcast path, an optimization
  for the TPU that cannot be judged without one. Form 14's moves the
  block-size space, the minimum and the default, of every kernel whose
  helper function loads with a `None`, which is a question of what a TPU
  block may be and not of what the kernel computes. Form 17's does the
  same for every kernel that spells the axis `torch.newaxis` or loads
  through `hl.load` with a `None`.
- Pinned by: none.

## autodiff-subscript-entries-by-position

- Area: `helion/experimental/autodiff.py` (`helion.experimental.backward`):
  forward kernels with a `None` or a bare int in the subscript of a load or
  a store. Triton backend.
- What is wrong: the analysis of the forward graph takes the position of a
  subscript entry for the host tensor's dim, and a load stands for its
  whole host tensor. A `None` (a value dim, no host dim) or an int (a host
  dim, no value dim) moves every dim behind it and changes the value's
  rank, which the placeholder that stands for the load does not follow.

  Measured on upstream main at a2f18c2d0, on CPU tensors: the generated
  backward kernels ran through Triton's CPU interpreter
  (`TRITON_INTERPRET=1`) and were compared with `torch.autograd`. No GPU
  was used.

  1. Wrong gradients without an error.
     `GraphAnalyzer.extract_computation_graph` turns a load into a
     placeholder that has the host tensor's dims:

     ```python
     for tile_m in hl.tile(m):
         out[tile_m, None] = x[tile_m, :, None].sum(-2)
     ```

     With `x` of 8 x 12 the generated backward loads
     `grad_out[None, tile_1]`, the rows' gradient by the tile of the
     columns, where the twin `out[tile_m] = x[tile_m, :].sum(-1)` loads
     `grad_out[tile_0, None]`. `grad_out` has 8 elements and the
     columns' tile 12 lanes, so the load reads 4 lanes of memory behind
     `grad_out`. The gradient of `x` is wrong in every run, by an amount
     that differs from run to run of one generated backward: 3.69 where
     the 4 lanes hold small numbers (the error of the 8 columns read
     inside `grad_out`), and 1.5e+03, 1.22e+08, 2.14e+17 and 8.69e+19
     in four of eight runs (upstream main at 9f249f95a among them).
     With `x` of 8 x 8 no lane lies behind `grad_out`, and the gradient
     is wrong by 2.76 in every run. Two more: `out[tile_m, tile_n] = x[tile_m,
     tile_n] * t[3, None, tile_n]` with `x` and `t` of 4 x 12 takes
     `t[3]` for every row of `t`, and both gradients are wrong (by up to
     4.57 and 4.8); `acc = acc + (x[tile_k, tile_m] * c[tile_k,
     None]).sum(0)` in a nested tile loop, with `x` of 64 x 32 and `c` of
     64, gives a wrong gradient of `c` (by up to 21.6). With `x` of
     8 x 12 and `t` of 4 x 12, or `x` of 64 x 16, the last two are
     refused (`AutodiffNotSupported: ... scan-based autodiff failed
     during AOT differentiation: Attempting to broadcast a dimension
     ...`).
  2. `IndexError: tuple index out of range` out of `backward()`.
     `GraphAnalyzer._subscript_tile_dim` returns the position of the
     scanned tile, and `_emit_scan_form_reshape` reads the host's shape
     there: in the loop

     ```python
     for tile_m in hl.tile(m):
         acc = hl.zeros([tile_m], dtype=torch.float32)
         for tile_k in hl.tile(k):
             acc = acc + (x[tile_m, tile_k] * w[tile_k]).sum(-1)
         out[tile_m] = acc
     ```

     (`x` of 8 x 64, `w` of 64, gradients right) with `w[None, tile_k]`
     for `w[tile_k]`, or with `x[tile_m, None, tile_k]` and an `acc` of
     `[tile_m, 1]`.
  3. The same error from `GraphAnalyzer._resolve_block_size_to_input_dim`:
     the loop of form 2 with `out[None, tile_m] = acc[None, :]` for its
     store.
  4. `_validate_no_subscript_permutation` compares the positions of the
     tiles between accesses: `out[tile_m, tile_n] = x[None, tile_m,
     tile_n].squeeze(0) * y[tile_m, tile_n]` is refused as a "load/store
     subscript permutation ... the same tile dims ['block_size_0',
     'block_size_1'] are indexed in different orders". With the check
     replaced by a no-op both gradients equal autograd's. The refusal is
     the module's own error, for a permutation the kernel does not have.
- Since: on `main` when this entry was added.
- Why deferred: the backward generator models a load as its whole host
  tensor and reads subscript positions as host dims at four places. New
  axes and integer subscripts need a model of the subscript in that
  analysis (which dim of the value each entry makes), with the gradient
  checks of the experimental autodiff over its forms: a rework of the
  analysis, not a local correction.
- Pinned by: none.

## cute-free-range-matched-to-a-tile-by-size

- Area: CuTe backend: the placement of a free `hl.arange` (one bound to
  no tile) on a thread axis, `cute/aten_lowering.py::_cute_iota_expr`,
  where the lane model of free ranges (`cute/iota_utils.py`,
  `FreeArangeLanes`) gives the range no lane of its own. Reached at
  block sizes that are the range's length or a multiple of it, and at
  every block size beside a full slice over a dim of the range's length
  (static shapes).
- What is wrong: without a lane from the model, the lowering gives a
  free range the thread axis of an active block whose size is the
  range's length or a multiple of it, as it does for a range that runs
  along a tile. It takes such a block also where the block runs along
  another entry of the range's own subscript, and the range is a dim of
  its own. On one thread axis the two then address a diagonal. Four
  stores, CPU binds and renders on upstream main at a2f18c2d0 with the
  rendered code run thread by thread on the CPU; nothing ran on a GPU.

  1. An integer beside the range:

     ```python
     for tile in hl.tile(src.size(0)):
         value = src[tile, 0][:, None].expand(tile.block_size, 4)
         hl.store(out, [idx[tile], 1, hl.arange(4)], value)
     ```

     The range renders as `thread_idx()[0]` at a block of 4, as that
     `// 2` at 8 and `// 4` at 16: the row tile's axis. With 16 rows, 48
     of the 64 stored elements are wrong at a block of 4, 8 and 16, and
     none at 1 and 2, where no block matches and the range gets an axis
     of its own. `out[idx[tile], 1, :]` is right at every block.
  2. The range behind a tile that the store repeats for a value it
     broadcasts along it (the store that
     `memory_ops._codegen_cute_store_expand_broadcast_tile` lowers with a
     loop over the tile), where the value comes from no load of the
     range:

     ```python
     for tile in hl.tile(m):
         index = rows[tile]
         fill = hl.full([tile], 3.0, dtype=w.dtype)
         value = fill[:, None].expand(index.size(0), 4)
         hl.store(out, [index, tile.index, hl.arange(4)], value)
     ```

     The range renders as in the first store (`thread_idx()[0]` at a
     block of 4, that `// 2` at 8 and `// 4` at 16). With 10 rows, 108,
     204 and 300 of the 800 elements of `out` (10 x 20 x 4) differ from
     the kernel's loop at a block of 4, 8 and 16, and none at 1 and 2.
     The same with a value spread from one element
     (`w[2].expand(n)[:, None].expand(n, 4)`). The store through `:` in
     the range's place is right at every block, and so is the store of a
     value loaded through the same range, whose coordinate the lowering
     gives the store's range.
  3. The range beside a full slice over a dim of its own length:

     ```python
     for tile in hl.tile(m):
         index = rows[tile]
         fill = hl.full([tile], 3.0, dtype=data.dtype)
         value = fill[:, None, None].expand(index.size(0), 3, 1)
         hl.store(out, [index, tile.index, slice(None), hl.arange(3)], value)
     ```

     The slice's dim has three elements, as the range has, and the range
     renders as the slice's own coordinate (`iota = indices_1 - 0`). With
     11 rows, 66, 126, 246, 438 and 726 of the 2,178 elements of `out`
     (11 x 22 x 3 x 3) differ from the kernel's loop at a block of 1, 2,
     4, 8 and 16. A block of one stores through the generic store, the
     others through the loop of the second store: the placement is the
     same in both.
  4. A scalar of the tile beside the range, `tile.begin` or `tile.id`
     in the integer's place of the first store:

     ```python
     hl.store(out, [idx[tile], tile.begin, hl.arange(4)], value)
     ```

     The range is placed as in the first store, and the counts are its
     counts: 48 of the 1,024 elements of `out` differ from the loop's
     result at a block of 4, 8 and 16, and none at 1 and 2, with either
     scalar. On upstream main (a2f18c2d0) the range of this store is
     placed in the same way (`thread_idx()[0]` at a block of 4, that
     `// 2` at 8 and `// 4` at 16), under a second defect: the
     expand-broadcast store lowering
     (`memory_ops._codegen_cute_store_expand_broadcast_tile`) takes the
     scalar's block for a tile to sweep and stores along the whole tile,
     with the range's coordinate as the placement gave it. 64, 96, 160
     and 288 elements differ there at a block of 2, 4, 8 and 16 with
     `tile.begin`, and 176, 120, 176 and 288 with `tile.id`. Here that
     lowering declines a scalar: the sweep is gone, and the placement of
     this entry is what is left.
- Since: on `main` when this entry was added.
- Why deferred: a free range has no block, so its thread axis is decided
  per kernel: a lane of its own where the lane model follows every value
  of the range, and this match of sizes everywhere else. The match
  cannot tell a block that the range runs along from one that only has
  its size: for the stores above the lowering would have to know that
  the matched block runs along another entry of the range's own
  subscript, and in general which dim of each value a range ends up in.
  That is the model extended to the kernels it leaves, or the match
  replaced. Either changes which axis a range takes in kernels that
  compile today, the right ones among them, so the fix needs the
  generated code of every kernel with a free range compared before and
  after: a project of its own.
- Pinned by: none.

## cute-free-ranges-met-through-a-value-on-two-thread-axes

- Area: CuTe backend: the thread axis of a free `hl.arange` (one bound to
  no tile), `cute/aten_lowering.py::_cute_iota_expr` and
  `_cute_free_arange_axis_expr`, where two free ranges run along one dim
  of the shape that a load's or store's index tensors broadcast to, and
  one of them reaches the subscript through a value: an index tensor
  loaded through it, or an op through which a range is not followed to
  an index (`torch.abs`). Also a store through one free range of a value
  that was loaded through another, in a kernel that the lane model of
  free ranges leaves: where a loop carries the value, and at a block of
  one element where another op the model has no rule for (a `view`)
  stands among the kernel's ranges. Block sizes at which a free range
  gets a thread axis of its own (not the range's length or a multiple
  of it).
- What is wrong: outside the lane model of free ranges
  (`cute/iota_utils.py`, `FreeArangeLanes`), a free range gets its thread
  axis by a key of its first use as an index
  (`cute_free_arange_indexed_dim_key`: the entry's position and the size
  of the dim it indexes; with the range's length, start and step). Two
  ranges that have to run on one coordinate, because a subscript reads
  element `j` of a dim at both, share an axis only when those keys
  happen to be equal.

  ```python
  for tile in hl.tile(data.size(0)):
      rows = hl.arange(8).unsqueeze(1)
      cols = hl.arange(4)
      shifted_rows = rows + hl.load(offsets, [hl.arange(4)])
      value = hl.load(data, [tile, shifted_rows, cols])
      hl.store(out, [tile, slice(None), cols], value)
  ```

  With `data` of 10 x 9 x 4, `offsets` of four integers and `out` of 10
  x 8 x 4, static shapes: the range inside the offsets' load has the key
  `(0, '4')` and renders as `cute.arch.thread_idx()[2]`, `cols` has
  `(2, '4')` and renders as `cute.arch.thread_idx()[1]`, and 160 of the
  320 elements of `out` differ from eager at blocks of 1 and 2 (CPU bind
  and render on upstream main at a2f18c2d0, the rendered code run thread
  by thread on the CPU; nothing ran on a GPU). With `weights =
  hl.load(offsets, [cols])` ahead of those statements (and added to the
  stored value), `cols` has the key `(0, '4')` as well, both ranges
  render as `thread_idx()[1]`, and the kernel is right at those blocks.
  So is `rows + hl.load(offsets, [cols])`, with one range, and a partner
  `rows + torch.abs(other) // 2` whose range `other` has the key of
  `cols` through a load of its own. (At blocks of 4, 8 and 16 each of
  these kernels differs in 240 of 320:
  cute-free-range-matched-to-a-tile-by-size.)

  The stored value is one more way for two ranges to meet: the store
  writes element `j` of the value at index `j` of its own range. The
  lane model follows the loaded value through pointwise ops to the
  store and gives the two ranges one axis; an operand made of fills
  (`hl.zeros`, `hl.full`, `torch.zeros_like`, pointwise ops of them)
  brings no coordinate and is left out. The model does not follow a
  variable to the values a loop gives it:

  ```python
  for row in hl.tile(x.size(0)):
      acc = hl.zeros([3], dtype=x.dtype)
      for _ in hl.grid(2):
          acc = acc + src[hl.arange(3)]
      out3[hl.arange(3), row] = acc[:, None] + x[row, 0][None, :]
  ```

  With `x` of 6 x 4, `src` of eight elements and `out3` of 3 x 6, static
  shapes: the load's range renders as `cute.arch.thread_idx()[1]` and
  the store's as `cute.arch.thread_idx()[2]` (`block=(8, 3, 3)` at the
  default config; axes 0 and 1 at a block of 1), so every element of
  `out3` is stored three times, once with each element of the load's
  lane. With the threads in launch order 12 of the 18 elements differ
  from eager, at the default config and at blocks of 1, 2, 4 and 8 (CPU
  bind and render, the rendered code run thread by thread on the CPU
  with every store recorded: model only, not run on a device; the same
  cells on upstream main at 9f249f95a). `hl.zeros([3]) + hl.full([3],
  2.0)` as the start of `acc` gives the same cells. Triton's code of the
  kernel is eager's in its CPU interpreter at those configs. Without
  the loop (`acc = hl.zeros([3]) + src[hl.arange(3)]`, either operand
  first, or a value made of fills in the fill's place) both ranges
  render on one axis and the kernel is right, and so it is with one
  `r = hl.arange(3)` for the load and the store.

  A kernel that the model leaves for another op meets the same defect
  where no refusal stands. `test/test_cute_repeated_block_ids.py`'s
  `_loaded_row_beside_a_view` loads four columns through one range and
  stores them through another across the rows of a tile, beside a
  `view` of another value loaded through a range. Above a block of one
  element its store is refused ("a store broadcast across a reused tile
  of a value loaded through a range and without that tile, in a kernel
  whose ranges are not all on one lane"). At a block of 1, with `data`
  of 10 x 4 and `rows = arange(10)`, the columns are loaded at
  `thread_idx()[0]` and stored at `thread_idx()[1]` (`block=(4, 4,
  1)`): 40 of the 800 elements are stored four times with unequal
  values and 30 differ from eager (the same model; the same cell on
  upstream main at 9f249f95a). Two kernels of the same form are right
  at a block of 1: `_loaded_columns_through_one_range_beside_a_view`,
  with one range node for the load and the store, and the first
  kernel with its columns loaded from `cube[0, 0, hl.arange(4)]`, whose
  two range nodes have the same key at their first uses.

  Two ranges that are both indexes of the subscript, each through the
  ops a range is followed through, are refused ("two hl.arange() index
  tensors of one load/store run along one dim of the shape they
  broadcast to on different thread coordinates").
- Since: on `main` when this entry was added.
- Why deferred: whether the other range runs on this range's coordinate
  is the outcome of that range's own placement (`_cute_iota_expr`: a
  block by its size, a slice's coordinate, a lane of the model, the key
  of its first use), made when that range is lowered, before this one or
  after it. A refusal at the subscript cannot tell the kernel above from
  its right twins without repeating that placement for another node.
  The fix is a placement planned for all the free ranges of a kernel
  before any is emitted, with one axis for the ranges that meet in a
  broadcast dim through values: the lane model's work, which leaves
  such a kernel without lanes today, and a change of the axes of ranges
  in kernels that compile today.

  The two stored-value kernels are that same work. The model reads a
  kernel's values as nodes and joins lanes where nodes meet; where the
  loop adds to it, `acc` is the loop's variable, and its lane would
  have to come from the loop's assignments, the values the variable
  takes later, not from the fill it starts as. For the kernel beside
  the `view`, the refusal above a block of one element sits in the
  lowering of the broadcast store
  (`_codegen_cute_store_expand_broadcast_tile`), which returns at its
  gate for a block of one element before it reads the value's load;
  the generic store that then lowers the statement reads none of it,
  and `_cute_refuse_ranges_of_one_broadcast_dim` compares two index
  tensors of one access, where these ranges are in two. The refusal's
  condition, moved ahead of the gate, holds for the two right kernels
  named above as well. What tells the wrong kernel from them is the
  thread coordinate that each range was given, which `_cute_iota_expr`
  decides by its rules in order and records nowhere: the generic store
  would have to walk the stored value to its load's range and compare
  the two coordinates, for every store.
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

## one-tiles-index-tensor-at-two-dims-indexes-by-block

- Area: compiled kernels and reference mode: a subscript that holds one
  tile's index tensor at two dims (`c = cols[tile]`, `x3[1, c, c]`) and no
  index tensor that no tile gives, in a load, a subscript assignment,
  `hl.store` and an atomic. Triton compiles it at every block size. CuTe
  compiles the assignment and `hl.store` in blocks of one element and
  refuses them by name in larger blocks, and the atomic at every block
  size; Pallas and Metal refuse each access by name. Reference mode with
  a block size fixed below the tile's extent.
- What is wrong: 1-D index tensors index a dim each
  (`zero-dim-index-counts-among-index-tensors`), so the statement on whole
  tensors reaches the 36 elements `(c[i], c[j])` of six columns. The code
  indexes the tile's block against itself, block after block, and what
  it reaches depends on the block size:

  ```python
  for tile in hl.tile(cols.size(0)):
      c = cols[tile]
      hl.atomic_add(out, [1, c, c], 1.0)
  ```

  With `out` of 3 x 6 x 6 zeros and six columns, Triton's code in its CPU
  interpreter adds to the six elements `(c[i], c[i])` at a block of 1
  (the ones that PyTorch's indexing on whole tensors pairs), to 12
  elements at a block of 2 and 20 at a block of 4 (each block against
  itself: neither reading), and to the 36 at a block of 8, which holds
  the tile. `out[1, c, c] = 5.0`, `hl.store(out, [1, c, c], 5.0)` and the
  load `x3[1, c, c].sum(dim=(0, 1))` reach the same elements at each
  block size. A block size that the kernel fixes at the tile's extent or
  more (`hl.tile(cols.size(0), block_size=8)`) has one config and reaches
  the 36; fixed below it (`block_size=2`) it reaches the 12. Reference
  mode does the same: the 36 elements with `hl.tile(n)` and with
  `block_size=8`, the 12 with `block_size=2`. The default config's block
  holds a small tile (8 for six elements), so the kernel is the statement
  on whole tensors until a search or a longer tensor gives it a smaller
  block. With an index tensor that no tile gives beside the two
  (`out[c, a, c]` with a range `a`) the subscript is refused by name when
  the kernel is bound, unless no config can split the tile. CuTe (its
  code on a thread model): the assignment and `hl.store` store the six
  elements `(c[i], c[i])` at a block of 1 and are refused in other blocks
  ("a store subscript indexes two axes of one tensor by block id 0"), the
  atomic is refused at every block size, and the load above for its
  reduction over two dims. Pallas (interpret mode) and Metal (its
  render) refuse the four accesses by name.
- Since: on `main` when this entry was added.
- Why deferred: a refusal when the kernel is bound would take the configs
  whose block holds the tile, the default config among them, where the
  code is the statement on whole tensors. The check belongs in each
  backend's lowering, config by config, so that a search skips the blocks
  that split the tile and keeps the ones that hold it: a redesign of how
  a tile at two dims is refused, on four backends, judged by the
  generated code of the suite and of the ports.
- Pinned by: none.

## hl-reduce-other-outside-an-integer-inputs-dtype

- Area: Triton backend: `hl.reduce` over an integer input with an `other`
  that is no value of the input's dtype: a float with a fraction, an
  infinity, a NaN, a number past the dtype's range.
- What is wrong: `other` is what compiled code puts into the lanes that
  hold no element: the masked rows of a partial tile, the lanes past a
  padded `hl.arange`, the slots past the `k` of a `torch.topk` whose `k`
  is not a power of two. Reference mode has no such lane. It builds its
  output with `torch.full(shape, other, dtype=input.dtype)` and overwrites
  it with the reduction of the elements, so it gives that reduction for
  an `other` that `torch.full` takes (it truncates `1.5`, and wraps `-1`
  for a uint8) and raises for one it rejects (an infinity, a NaN, `1e30`,
  `300` for a uint8, `2147483648` for an int32). Compiled code puts
  `tl.full([], other, dtype)` into each of those lanes; a float that is
  an integer of the dtype is that integer first (`1.0` is `1`). With
  `add` as the combine function:
  - On a B200 that text does not compile for a float of these kinds nor
    for `-1` with a uint8, and it wraps an integer past the range without
    a word: `hl.reduce(add, x[tile, :], dim=0, other=300)` over six uint8
    rows in a tile of eight counts 44 for each of the two masked rows (98
    for 10). Measured for the masked rows of a tile, whose fill was this
    text before the lanes past a range and the slots past `k` took it as
    well; those two were not run on a device.
  - Triton's CPU interpreter truncates `1.5`, in all three places: with
    `row = hl.load(x, [i, hl.arange(5)])` and
    `hl.reduce(add, row, dim=0, other=1.5)`, int32 rows that add up to 0,
    5 and 16777215 give 3, 8 and 16777218 (three lanes of 1). It raises
    for the other kinds (`OverflowError: cannot convert float infinity to
    integer`, `Python integer 300 out of bounds for uint8`), in all three
    places, for `float("-inf")` with `torch.maximum` as well, whose result
    the fill cannot change.
- Since: on `main` when this entry was added. "[triton] Preserve stack
  precision and mask padded reductions and reverse scans (#5255)" gave
  the lanes past a range and the slots past `k` the fill of the masked
  rows. Before it a float `other` past a range promoted the block to
  float32, and the slots past `k` were reduced unfilled.
- Why deferred: a fix has to choose what such an `other` means: reference
  mode's reading (truncate a fraction, raise for an infinity), a refusal
  when the kernel is bound, or the fill of the dtype's nearest value.
  That is a decision about the language of `hl.reduce`, not a
  correction of the lowering.
- Pinned by: none.

## compares-and-float-tests-of-fp8-tensors

- Area: the six compares and `torch.isnan`, `torch.isinf` and
  `torch.isfinite` of a tensor of a one-byte float dtype (`float8_e4m3fn`,
  `float8_e5m2`, `float8_e8m0fnu`): all of them on the CuTe backend; on the
  Triton backend every kernel with a `float8_e8m0fnu` tensor.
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
- Why deferred: on CuTe the DSL's conversion of an fp8 value to fp32 is
  exact, so a fix converts the fp8 operands of every compare, or an fp8
  value where it is loaded. The Inductor handler is one place of several:
  nine more modules of `helion/_compiler/cute/` write a compare of their
  own or match one in the generated code by its name
  (`register_program.py`, `uniform_comparison.py`, `packed_operand.py`,
  `flash_score_mod.py`, `cute_flash_gated.py`, `packet_loads.py`,
  `literal_offset_loads.py`, `scalar_ast.py`, `staged_stores.py`), and
  `operator.<compare>` stands in 27 of its files. The fix changes the code
  of fp8 kernels that compile today, and whether fp8 values should be
  computed in fp32 from the load on is a design question with CuTe device
  runs of its own. Forms 6 and 7 are a dtype that neither NVVM nor Triton
  computes with.
- Pinned by: none.

## sign-of-zero-from-extrema-of-opposite-zeros

- Area: `torch.fmax` and `torch.fmin` on the Triton backend;
  `torch.maximum` and `torch.minimum`, and `torch.fmax` and `torch.fmin`
  of 16-bit floats, on the CuTe backend.
- What is wrong: of two zeros of opposite sign, eager on a B200 returns
  +0.0 as the larger and -0.0 as the smaller, in either operand order.
  Eager on the CPU does not order the two zeros: `torch.fmax` and
  `torch.fmin` return their second operand there, `torch.maximum` and
  `torch.minimum` their first. A kernel whose row below differs from the
  B200's does not order them either and returns its second operand. The
  two zeros are equal as numbers; the sign is visible to `torch.signbit`,
  to `torch.copysign`, to a division by the result and to a view of its
  bits. The kernel is `out[tile, :] = torch.fmax(x[tile, :], y[tile, :])`
  in `for tile in hl.tile(x.size(0)):`, and the same with the three other
  operations. The results for the pairs (x, y) = (+0, -0), (-0, +0),
  (+0, +0), (-0, -0), in this order, the kernels on a B200:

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

  A row that differs from eager on a B200 differs in one pair of the four:
  `torch.fmax` and `torch.fmin` on Triton in every float width (Inductor's
  `where(isnan(y) | (y < x), x, y)` returns `y` for two zeros), on CuTe
  `torch.maximum` and `torch.minimum` in every width and `torch.fmax` and
  `torch.fmin` of the 16-bit floats. The CuTe rows and Triton's float32
  row are origin/main a2f18c2d0. `torch.fmax` and `torch.fmin` of float16
  and bfloat16 did not compile on Triton there; they compile since
  `torch.isnan` of a 16-bit float is tested in fp32, and return what the
  float32 kernel returns.
- Since: on `main` when this entry was added.
- Why deferred: IEEE 754 leaves the zero that a maximum or a minimum of
  two zeros returns to the implementation, and eager's two devices return
  different ones, so which is right is a decision before it is a fix. A
  fix writes an extremum that orders the zeros in place of the select, in
  float32 kernels that compile and run today on both backends, and is
  judged by device runs of both.
- Pinned by: the zero that the Triton kernel of float16 and of bfloat16
  returns, by
  `test/test_triton_narrow_floats.py::test_fmax_of_every_16_bit_value_and_each_special_value_equals_eager`;
  the other rows by none.

## reduction-over-a-tile-of-a-symbolic-fixed-block-size

- Area: compiler, the reductions Helion lowers through Inductor, under
  `static_shapes=False` with a PyTorch build that has pytorch/pytorch#203251
  (the Nov 18 2026 nightly and later): a tile whose fixed block size is a
  symbol, such as a module global, in a kernel that specializes the tiled
  length (`hl.specialize(x.size(0))`).
- What is wrong: a reduction over such a tile is refused when the kernel
  specializes the length the tile runs over.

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

  `ReductionOnNonTile: Reduction must be over a tile or reduction
  dimension, got u0`, when the kernel is bound. The same kernel without
  the `hl.specialize` line compiles and equals eager on such a build, and
  so do the forms with a literal block size and with `static_shapes=True`
  (of ten forms near this one, the four that specialize the length are
  refused and the six others are right). With PyTorch 2.14.1 and with the
  Nov 2 2026 nightly all ten compile and equal eager.
  `test/test_pretuned_kernels.py::test_deepseek_v3_tp_megakernels_compile`
  fails the same way on a B200 with such a build (the attention megakernel
  tiles by a module global); CI runs it with PyTorch 2.14.1.

  `allocate_block_size` gives the tile a block symbol of its own and
  unifies it with the global's through `_constrain_unify`, which writes
  `shape_env.replacements` and does not advance the version counter that
  `ShapeEnv._set_replacement` advances. Torch caches resolved expressions
  by its version counters, so which of the two symbols a size shows
  depends on the caches' other keys; #203251 added the value ranges'
  version to them (found by reading the two builds, not by a bisect).
  Since then the tile's size reaches Inductor as the
  global's symbol, which names no block.
- Since: on `main` when this entry was added, with such a PyTorch build.
- Why deferred: three fixes were built, and each one broke another place
  that tells a tile by its block's symbol. The version step in
  `_constrain_unify` makes every build resolve the symbol at once, and a
  tile sized by a tunable expression (`block_size=helion.next_power_of_2(
  rows)`) that CuTe compiles today is refused by its literal-dims rule.
  Finding the block through the replacement in `ReductionLowering` lets
  `torch.mean`, `torch.var` and `torch.std` compile and divide a partial
  last tile by the block size, as their count reads the resolved size.
  Handing Inductor the size by the block's own symbol gives two tiles of
  one global one tile-extent symbol (`cached_create_unbacked_symint` keys
  by the resolved expression), and a mean over both is wrong; keyed by the
  block, two such tiles in one loop nest still are. A fix changes the
  unifier together with every reader of a block variable's resolved
  expression, `_sympy_()` calls and cache keys alike, and is judged under
  an older and a newer PyTorch.
- Pinned by: none.

## padded-static-extent-typed-as-its-lane-count

- Area: device code on every backend that pads tensor factories
  (`Backend.pad_factory_tensors_to_power_of_2`: all but Pallas; measured
  on Triton and CuTe, read in Metal's code, not checked on FlyDSL): a
  value with a static extent that is not a power of two, made by a tensor
  factory whose shape is fully static (`hl.zeros([3])`, `hl.full`,
  `torch.zeros`), by a load through a literal `hl.arange` of such a
  length, or by a slice of that length in a kernel that holds such a
  range; its size queries and the reductions over it. Not, on CuTe, the
  `numel()`, `size()`, `shape` and reductions of a factory tensor that a
  serial row nest joins to its full slices (the last paragraph of "What
  is wrong"); its `len()` stays. The atomics and indexed stores through
  such lanes are `triton-padded-factory-shapes-reach-indexed-effects`.
- What is wrong: such an extent is held in the next power of two lanes,
  and while device code is traced the value is created with that many
  elements: `_PadTensorFactoryMode` (`helion/_compiler/tensor_utils.py`)
  pads a fully static factory shape to plain numbers (an extent that CuTe
  joins excepted, below), and a load through a literal range makes its
  result through such a factory. From then on the value is a tensor of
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
  and the sum of a `torch.zeros([5]) + 1.0` gives 5.0; Triton, which
  joins nothing, gives `x + 8` and 8.0. `len(v)` gives 8 on both. With a
  helper call in the nest, a `while` loop for its rows, no op between
  the tensor and the slice, or one loop in place of the two, nothing is
  joined and CuTe gives `x + 8` and 8.0 as well; a tensor of three
  elements beside eight columns, as in the forms above, meets no slice
  of its extent.
- Since: on `main` when this entry was added.
- Why deferred: the three forms have one fix: the factory types such an
  extent by the reduction dim of its size (`padded_extent_dim`), which
  has the extent and a mask, as it does for the padded dim of
  `hl.zeros([tile, 400])` and for an extent that CuTe joins. A prototype
  of that one line of `_PadTensorFactoryMode` makes the forms right on
  Triton's CPU interpreter (`len(v)` is refused) and form 3 right on the
  CuTe thread model. Of 2,622 kernels that select from, reduce or store
  through a value fed by a padded range it turns 661 wrong ones and 21
  that store outside their tensor right and none of the 1,387 right ones
  wrong (84 more sort with `stable` and are refused with and without
  it), and it changes the render of none of the ported benchmark points.
  But it changes the config space of kernels that hold such an extent. Of
  the suite's tests on Triton, 7 change code and 5 their config spec: a
  `reduction_loops` slot appears or goes (the slot that a padded range
  keeps for older configs is gone), and the explicit configs of
  `test/test_reductions.py::TestReductions::test_grid_sum_of_a_load_over_a_padded_range`
  are rejected (`Too many values for config['reduction_loops']`). Saved
  Triton configs have to keep loading, so a fix first decides how such a
  dim enters the config spec, on Triton and CuTe and the other backends
  that pad: CuTe then compiles `hl.reduce` over such a factory, which it
  refuses today.
- Pinned by: none.

## quotient-of-16-bit-tensors-read-before-it-is-rounded

- Area: Triton backend, the true division of two float16 tensors
  (`GenerateASTFromInductor.truediv`,
  `inductor_lowering._rounded_result_dtype`) and the arithmetic and the
  compares that read the quotient in the same kernel. Measured on a B200
  (a quotient past float16's range) and in Triton's CPU interpreter (one
  inside it and one below it). CuTe renders the same statements for these
  kernels and was not run.
- What is wrong: eager rounds the quotient of two float16 tensors to
  float16 before the next operation, and `docs/api/settings.md` (under
  `Settings.cute_exact_division`, of the division that CuTe shares with
  the Triton backend) says: "A 16-bit division is done in fp32 and
  rounded back." Triton's `/` promotes 16-bit operands to fp32, and the
  lowering rounds the quotient back only where what reads it casts
  (`truediv`'s docstring: "the result stays fp32 ...; the consumer
  casts"). A store casts it, and so do the float tests `isnan`, `isinf`
  and `signbit`
  (`TritonHandlerOpOverrides.float_test`) and a fill by `hl.full`
  (`TritonBackend.filled_scalar_expr`). The arithmetic and the compares
  below do not: they compute with the fp32 quotient, and where that lies
  outside float16's range their result is not eager's. `x`, `y` and `two`
  are float16 tensors of six rows of eight columns that hold 65504 (the
  largest float16), 0.5 and 2.0: the quotient is the finite 131008 in fp32
  and an infinity in float16.

  ```python
  for tile in hl.tile(x.size(0)):
      q = x[tile, :] / y[tile, :]
      out[tile, :] = torch.isfinite(q)
  ```

  gives True for eager's False. With another last line:
  `out[tile, :] = q - q` stores 0 for eager's NaN, and `torch.isnan(q - q)`
  is False for True; `out[tile, :] = q * y[tile, :]` stores 65504 for
  eager's infinity; `out[tile, :] = q == x[tile, :] * two[tile, :]` is
  False for True (the product of two float16 tensors is a float16 value,
  an infinity). The code of the first kernel and of the difference:

  ```python
  v_0 = load / load_1
  v_1 = tl_math.abs(v_0)
  v_2 = tl.full([], float('inf'), tl.float16)
  v_3 = v_1 != v_2
  v_4 = v_0 == v_0
  v_5 = v_4 & v_3
  ```

  ```python
  v_0 = load / load_1
  v_1 = v_0 - v_0
  ```

  Measured on a B200 on origin/main (a2f18c2d0) and at this entry's
  commit, with the same five wrong results on both. Right at this
  entry's commit: the quotient itself stored, `torch.isinf(q)` (False for
  True on origin/main, where the test read the fp32 value), and
  `torch.isinf(x[tile, :] / 0.5)`, whose quotient by a number
  `_rounded_result_dtype` rounds (`div = tl.cast(v_1, tl.float16)`).
  With bfloat16 tensors and bfloat16's largest value the five kernels are
  right: bfloat16 has fp32's exponent range, and that quotient is an
  infinity in fp32 as well. A bfloat16 quotient is held in fp32 by the
  same code, with 24 bits where eager keeps 8, so what a kernel computes
  from it can differ from eager's in its last bits; no bfloat16 kernel
  that shows that was run.

  Inside float16's range the results differ as well: the next operation
  reads 24 bits of the quotient where eager's reads 11. `x`, `y` and `z`
  are float16 tensors of 4,096 random elements in [0.75, 3.75],
  [1.75, 8.75] and [0.375, 1.875]; the kernels ran in Triton's CPU
  interpreter and were compared with eager on the CPU bit for bit.
  `(x / y) * z` differs in 1,063 elements, `(x / y) + z` in 564 and
  `(x / y) / z` in 1,038, each by one unit in the last place
  (1.671875 / 5.546875 * 0.89208984375 is 0.268798828125 for eager's
  0.26904296875). `z - (x / y)` differs in 1,177: in 841 by one unit, in
  the others by more, where the subtraction cancels (3.7421875 /
  8.7265625 is 0.4287109375 in float16; subtracted from that value the
  kernel stores -0.00011629 for eager's 0.0). No element differs where
  the quotient is stored, in `(x * y) * z`, or in the four operations on
  a quotient that was stored first and loaded. Below float16's range,
  with `x` 2**-14 and `y` and `z` 4096, the quotient 2**-26 is nonzero in
  fp32 and zero in float16: `(x / y) * z` stores 2**-14 for eager's 0.0.
  The same results at origin/main 1b187725a and at this entry's commit.
  These kernels were not run on a device, nor with bfloat16 tensors.
- Since: on `main` when this entry was added.
  Three forms that do not compile on `main` (the first two fail in
  Triton's compiler, the third raises when it is bound) compile now and
  reach it too, each reading the fp32 quotient: `(x / y) // z`,
  `torch.div(x / y, 0.3, rounding_mode="trunc")` and `(x / y) ** 2.5`
  of float16 tensors. With 4,096 random elements in [7.5, 37.5],
  [1.75, 8.75] and [0.375, 1.875], in Triton's CPU interpreter against
  eager on the CPU, the first differs in 5 elements and the second in
  6, where the same kernels on a quotient that was stored first and
  loaded differ in 0 and in 2 (that kernel multiplies by the number's
  reciprocal, as eager does on a CUDA device, and the reference is
  eager on the CPU). The power was not run: the interpreter has no
  `pow`.
- Why deferred: a fix is one more case of `_rounded_result_dtype`, the
  quotient of two 16-bit tensors cast to its dtype where it is computed.
  That adds a cast to the generated code of every Triton kernel that
  divides two 16-bit tensors and changes the results of those that compute
  with the quotient, in the last bit as well as at an overflow: it alters
  the generated code and the results of programs that work today, in the
  division's lowering, which a change to sorts and float tests does not
  otherwise touch, so that judging it takes measurements of its own. The
  fix makes the lowering do what the documentation describes.
- Pinned by: none;
  `test/test_triton_narrow_floats.py::test_isinf_of_a_16_bit_quotient_equals_eager`
  holds the cast of the float tests, which the entry excludes.

## sort-orders-padded-range-lanes

- Area: Triton backend: `torch.sort`, `torch.argsort` and `torch.topk` in a
  device loop, of a value that holds the lanes that pad a literal
  `hl.arange` to a power of two (a load through the range, a gather
  through it, the old values of an atomic over it, an expression of the
  range).
- What is wrong: `hl.arange(3)` runs over four lanes, and the selection
  orders the fourth lane among the three elements. What reads its result
  does not know which lane is no element.

  ```python
  for tile in hl.tile(out.size(2)):
      v = src[hl.arange(3)]                      # 2 3 1
      s = torch.argsort(v, descending=True)
      out[s, 0, tile] = 1
  ```

  With `out` three rows inside a buffer of five, the Triton code, run
  through Triton's CPU interpreter, stores five elements of the buffer
  outside `out`: the padding lane's index names a row of its own. The same
  indices reduced (`hl.reduce(add, s, other=0)`) give 6 for 3. The values
  of `torch.sort(v)` stored through the range (`out[hl.arange(3), tile] =
  s[:, None]`) are 0 1 2 for 1 2 3: the padding lane, loaded as 0, sorts
  first. With the range itself sorted and its indices as the index (`v =
  ((r + 1) % 3 + 1) * 1.0`) the process ends with signal 11.

  Measured on origin/main (a2f18c2d0) over kernels of this form, with a
  load, an atomic's old values or the range as the value and nothing
  between the selection and its reader (a store through the range, a
  reduction, a store's index): `torch.argsort(v, descending=True)` 8
  right, 16 wrong, 4 that store outside, 2 that end the process;
  `torch.sort(v)` 52 right, 33 wrong, 1 that stores outside, 1 that ends
  the process; `torch.sort(v, descending=True)` 58 right, 26 wrong; the
  values of `torch.topk(v, 3)` 66 right, 19 wrong, 1 outside, 1 that ends
  the process, and its indices 12 right, 12 wrong, 4 outside, 2 that end
  the process. `torch.sort(..., stable=True)` of such a value is refused
  (`BackendUnsupported`), so that the flag does not reach these results.
  A range of a power-of-two length has no such lane.

  `hl.reduce` over the result of a `torch.topk` of such a value puts its
  `other` into the slot past `k`, as it does for every top-k whose `k` is
  no power of two ("[triton] Preserve stack precision and mask padded
  reductions and reverse scans (#5255)"). The padding lane is in one of
  the slots, and where the top-k selected it, the element it displaced is
  in the slot past `k` and is left out: the sum of
  `torch.topk(v, 3, largest=False).values` over 2 3 1 is 3 for 6, the
  padding lane's 0 with 1 and 2 (Triton's CPU interpreter); reading every
  slot, as before #5255, gave 6. A
  sort of the range's own three values knows their extent, and in
  `hl.reduce` the lane past it takes `other`: 11 of the wrong kernels
  counted above are right with that (5 of `torch.sort(v)`, 2 of the
  descending sort, 4 of the argsort).
- Since: on `main` when this entry was added.
- Why deferred: the lanes of a selection's result have no arrangement
  that is right for every reader. A reader that can be masked (a store
  through the range, a reduction, a second top-k) needs the elements in
  the first lanes, so the padding lane would have to sort last under
  every order, dtype and NaN, while a reader that cannot (a scan from the
  other end, an op that reshapes the result, the result as an index) is
  right today only in the order the lanes have now. A fix carries the
  range's length through the selection to every reader of its result and
  masks or refuses each one, which changes the results of kernels that
  are right today: an attempt that sorted the padding lane last and
  followed the result to its readers turned 140 of 1,407 right kernels
  wrong and refused 50 more (counted with the stable sorts lowered, 20
  of them right). Most of these results have the root that
  `padded-static-extent-typed-as-its-lane-count` names and defers: of
  the 2,622 kernels of the table these counts come from, 748 are wrong
  and 21 store outside their tensor on origin/main, and with that
  entry's prototype above this commit 661 and 21 of them are right and
  87 stay wrong.
- Pinned by: `test_stable_sort_of_lanes_that_may_be_padding_is_refused` in
  `test/test_triton_selection.py` holds the refusal of the stable sort;
  none for the readers of the default overload or of a top-k.

## integer-element-with-a-symbolic-int-computed-in-int64

- Area: compiled kernels, the element-wise lowering that every backend
  shares (`convert_arg`, `helion/_compiler/inductor_lowering.py`): an
  ELEMENT of an integer tensor narrower than Int64 (`x[j]` at a grid's
  index, a value without a dim; measured for Int8, Int16, Int32 and UInt8)
  in an operation with a symbolic integer: a loop's index, a tile's `begin`
  or `block_size`, an int argument.

- What is wrong: the trace gives the operation the tensor's dtype, as
  eager PyTorch does for a tensor and a Python int, which it wraps into
  that dtype. The lowering declares the symbolic integer to its IR as an
  Int64 value without a dim, the IR promotes two such values to Int64, and
  nothing converts the result back:

      for j in hl.grid(x.size(0)):      # x Int8, out Int64
          for i in hl.grid(n):
              out[j] = x[j] * i

  Triton's code is `v_0 = tl.cast(load, tl.int64)` and
  `v_1 = v_0 * offset_1` (CuTe, Metal and Pallas convert the load the same
  way, by their rendered code). With `x[j]` of 100 and `i` of 2 the kernel
  stores 200 and eager has -56. A tile (`x[tile] * i`, a tensor with a dim)
  keeps its dtype, `v_0 = tl.cast(offset_1, tl.int8)` and `v_1 = load * v_0`,
  and is eager's.

  Measured on a B200 and in Triton's CPU interpreter, the same cells in
  both: the product and `torch.maximum(x[j] * i, y[j])` of an Int32
  element (2**30 times 4), an Int8 element (100 times 2) and a UInt8
  element (253 times 5), and the sum of a UInt8 element (253 plus 5), for
  the index of a root grid and of a nested grid with and without a step,
  a nested tile's `begin` and `block_size`, under each of the eight
  integer index dtypes: 304 cells are not eager's. Where the result is
  stored into a tensor of the element's dtype, the store's conversion
  wraps it and `+`, `-` and `*` are eager's by their low bits; the
  difference shows where the wide result is read first: stored into a
  wider tensor, an operand of a maximum, compared, divided, shifted right.
  Under `index_dtype=torch.uint64` the wide result is unsigned as well
  (`integer-operation-with-an-unsigned-index-is-typed-unsigned`).

  The integer power of an element by an int argument, `x[j] ** n`, is
  computed in the element's dtype and is eager's (the kernel was refused,
  a `LoweringException`, before that power was lowered). Its product with
  a second int argument, `(x[j] ** n) * m`, is an element's value times a
  symbolic integer and is computed in Int64: for an Int8 element of 10,
  `n` of 2 and `m` of 2 the kernel stores 200 into an Int64 tensor and
  eager has -56. Measured on a B200 for an Int8, an Int16, an Int32 and a
  UInt8 element whose power fits the dtype and whose product does not:
  not eager's in the four.

  A value carried through a loop changes its type: `value = x[j] * 0`
  ahead of a nested loop and `value = x[j] * i` inside it are an Int32 and
  an Int64, and Triton's compiler refuses the kernel ("Loop-carried
  variable ... has initial type int32 but is re-assigned to int64"), for
  Int8, Int16 and Int32 tensors under every index dtype (compiled for the
  `cuda` target without a GPU).

- Since: on `main` when the entry was added (reproduced at 1b187725a).
  The product of an element's power, `(x[j] ** n) * m`, since the integer
  power of an element by an int argument compiles: `main` refuses that
  kernel.

- Why deferred: converting the lowering's integer result to the trace's
  dtype where the two differ is a dozen lines, and it makes the 304 cells
  eager's. It also changes a result that is Python's today:

      for j in hl.grid(x.size(0)):      # x Int32, out Int64, m = 2**40
          out[j] = x[j] + m

  stores `m + x[j]` today, and eager's `x[j]` with the conversion (eager
  wraps the Python int into Int32, where 2**40 is 0). A narrow index plus a
  wide base, stored wide, is a kernel that works today. Which of the two an
  integer element with a symbolic integer computes is a question about the
  language, what a loop index or an int argument is in an integer
  operation, and it moves results in both directions; it is raised with
  the user. In the suite's generated Triton code the conversion changes 41
  of 5,628 records, in 32 tests: megakernel code checks (19 records),
  Gluon unit kernels (16), new-axis subscripts (4), an integer power's
  host check (1) and the example `grouped_gemm_jagged_persistent` (1).

- Pinned by: `test/test_unsigned_index_operand.py::test_an_int8_element_times_an_index_is_computed_in_int64`;
  the floor division by an int argument by
  `test/test_triton_narrow_floor_division.py::test_an_element_by_an_int_argument_keeps_its_int64_quotient`.

## float-floor-division-on-pallas-tileir-flydsl

- Area: float floor division on the Pallas, TileIR and FlyDSL backends, and
  the float remainders of the latter two.
- What is wrong: a float `//` keeps Inductor's lowering on these backends
  (`FloorDivision.INDUCTOR`), the floor of the rounded quotient
  (`jnp.floor(a / b)`, `libdevice.floor(a / b)`, `fmath.floor(a / b)`),
  where the other backends compute the quotient of the dividend less its
  remainder, as eager does. It is one too high where the exact quotient
  lies just below a whole number (`1.0 // 0.1` is 10 for eager's 9); on the
  Triton backend, which had the same lowering, 8349 of 20000 float32
  products `k * d` floor-divided by `d` differed from eager on a B200.
  - Pallas: in interpret mode (JAX on the CPU), of 2704 float32 operand
    pairs 551 differ from eager's CPU kernel for `a // b` and 402 for
    `a // 0.1`. Eager's algorithm is not right there as it stands: XLA
    compiles a division by a constant as a product with its reciprocal
    (`v / 0.1` under `jax.jit` differs from the IEEE quotient in 587 of 4096
    float32 values around 1e7), and with that `-1469924.75 // 0.1` is
    -14699249, where eager and the floor of the quotient give -14699248.
  - TileIR's compiler fails on `libdevice.fmod` and on
    `libdevice.copysign` (`PassManager::run`); `test/test_misc.py` skips
    their tests there.
  - FlyDSL's op handler (`FlyDSLOpOverrides`) inherits Triton's text, which
    names what a FlyDSL module does not have: `torch.fmod` of two float
    tensors prints `libdevice.fmod(load, load_1)`, and `torch.remainder`
    and `%` print `load % load_1` with `libdevice.signbit(...)` and
    `tl.float32`. The handler's guard for an op without a FlyDSL form
    (`__getattr__`) does not see these, since the base class has them.

  No TPU, TileIR toolchain or FlyDSL is on the machine this was written
  on: the code of a float `//` was generated for TileIR with
  `ENABLE_TILE=1` and for FlyDSL with the environment check stubbed, on the
  CPU, and not run.
- Since: on `main` when this entry was added.
- Why deferred: each needs a quotient its compiler keeps exact (for
  Pallas, a division that XLA does not rewrite; for TileIR and FlyDSL, a
  remainder to begin with: `a - trunc(a / b) * b` is not one), judged on
  its hardware: a TPU, the TileIR toolchain, ROCm with FlyDSL.
- Pinned by: the lowering they keep, in
  `test/test_rounded_division.py::TestRoundedDivision::test_a_backend_without_a_remainder_keeps_inductors_lowering`
  and
  `test/test_pallas.py::TestPallas::test_float_floor_division_keeps_inductors_lowering`.

## scalar-keyword-not-a-python-number

- Area: `torch.add` with `alpha=`, `torch.addcmul` and `torch.addcdiv`
  with `value=`, in a device loop, where the keyword is no Python number:
  a tunable (`hl.register_tunable`, before or in the device loop), a value
  that host code computes, a float argument of the kernel, or a block
  size. Inductor's lowerings of the three; Triton and CuTe.
- What is wrong: the kernel does not compile, where eager computes the
  result.

  ```python
  def kernel(x, y, s: float):        # or s = hl.register_tunable(...)
      out = torch.empty_like(x)
      for tile in hl.tile(x.size(0)):
          out[tile] = torch.addcmul(x[tile], y[tile], y[tile], value=s)
      return out
  ```

  raises `InductorLoweringError` when the kernel is bound: "Error in
  codegen for node addcmul (aten.addcmul.default): must be real number,
  not TensorBox" (CuTe's text; the Triton backend bound on the CPU says
  "float() argument must be a string or a real number, not
  'TensorBox'"). So does `torch.addcdiv(..., value=s)`, and so does
  `torch.add(x[tile], y[tile], alpha=s)` with tensors on the device (it
  binds with CPU tensors). Measured on a B200 with fp16 and bf16 tensors
  on CuTe (each of the three with a tunable of either kind, a
  host-computed value, an argument and a block size), and with
  `torch.add` and `torch.addcmul` on Triton. The failure is loud: no such
  kernel returns a result. With a literal (`value=0.7`, `alpha=0.7`) the
  three compile and equal eager.
- Since: on `main` when this entry was added.
- Why deferred: a fix was built, a commit that scales `add`, `addcmul` and
  `addcdiv` by a scalar kernel argument, and its reviews showed that it
  changes the results of programs that work today, in subsystems the
  16-bit rounding does not touch: on Triton the argument form takes
  `libdevice.mul_rn`, which flushes a subnormal product (1588 elements
  on a B200), and routing a Python number through the same function
  changes 30,602 of 61,440 elements of the Pallas table. Judging that
  takes measurements and a TPU of its own.
- Pinned by: none.

## int-config-constant-read-through-a-double

- Area: an `int` constant of the config (a tunable that
  `hl.register_tunable` registers, or a value that host code computes
  from one) that fp32 does not hold, read as a float in device code:
  Triton's fills and `torch.where`, and `masked_fill` on Triton and
  CuTe.
- What is wrong: eager reads a Python int beside a float tensor as an
  integer scalar and converts it in fp32: 2**62 + 2**38 + 1 is 2**62 +
  2**39. The kernel converts the int's double, 2**62 + 2**38, which lies
  in the middle of two fp32 values and rounds to 2**62.

  ```python
  e = hl.register_tunable("big", EnumFragment((2**62 + 2**38 + 1, 5)))
  for tile in hl.tile(x.size(0)):
      u = x[tile]                              # x is fp32
      out[0, tile] = torch.full_like(u, e)     # Triton
      out[1, tile] = u.masked_fill(u > 0, e)   # Triton and CuTe
  ```

  Measured on a B200 with fp16, bf16 and fp32 tensors, the tunable
  registered before the device loop and inside it, and eight ints: 7,
  -5, 2**24 + 1, 2**31 + 129, 2**53 + 1, 2**62 + 2**38 + 1, its
  negative, and 2**62 + 2**54 + 2**38 + 1 (its fp32 number lies above
  the middle of two bf16 values, its double's fp32 number in it):
  - Triton: `torch.full_like(x, e)`, `hl.full`, a fill read by `*` or by
    `torch.maximum`, both arms of `torch.where` and `masked_fill` hold
    the number that the double rounds to (`tl.full([...], e,
    tl.float32)`): at fp32 for the last three ints, at bf16 for the
    last. Its `+`, `-`, `*`, `%`, `torch.fmod` and comparisons equal
    eager.
  - CuTe: `x.masked_fill(mask, e)` of an fp32 tensor, the last three
    ints. The decomposition of `masked_fill` converts the value with
    `float()` before a backend reads it (`sym_float = e + 0.0` in the
    kernel). Its fills, its `torch.where`, its operators and its
    comparisons equal eager: the kernel converts the constant when it
    is traced (`cute/handler_ops.py::config_constant_in_dtype`).

  An int that fp32 holds (7, -5), and one whose double rounds as the
  integer does (2**24 + 1, 2**31 + 129, 2**53 + 1), equal eager in each
  of these on both backends.
- Since: on `main` when this entry was added. There CuTe's fills, its
  `torch.where`, its fp32 operators and its comparisons differ as well.
- Why deferred: a Triton kernel is compiled from its source text, and
  `tl.full` converts the `tl.constexpr` parameter from the int's double.
  Converting the constant as eager does takes a statement of the host
  function and one more constant argument of the kernel for every float
  dtype that reads it, which every call of every Triton kernel with a
  tunable in a fill or a `torch.where` then pays, or another way for
  Triton kernels to take a tunable: a change to a backend that this
  entry's commit does not touch. For `masked_fill` the conversion is in
  the decomposition that every backend traces: handing the integer on
  changes the traced graph of each backend's `masked_fill` by a value
  that is no Python number.
- Pinned by: none.

## scalar-forms-that-differ-from-cuda-eager

- Area: a Python number beside a float tensor in device code, in the
  six forms below; CuTe, and Triton in forms 4 and 6. They are what a
  generated table of scalar operands (32 binary operations and 16 sinks
  of one scalar, a literal, a tunable or an argument, fp16, bf16 and
  fp32, against eager on a B200) still shows as different after the
  commit that rounds a number converted to a 16-bit float type.
- What is wrong: the kernel's value is not the one that eager computes
  on CUDA. `x` is a tile of the tensor, `e` the number.
  1. `torch.div(e, x)` and `torch.true_divide(e, x)`, the number first,
     at fp16 and bf16 (45 cells): eager makes the number a tensor of
     the dtype and divides that (0.7 is fp16's 0.7001953125, and
     x = -15.046875 gives -0.046539306640625); the kernel divides the
     number's fp32 value (-0.0465087890625). `e / x` is equal.
  2. `torch.clamp_min(x, e)` and `torch.clamp_max(x, e)`, `e` a float
     within 2**-40 of the middle of two numbers of the dtype (6 cells;
     1 + 2**-11 + 2**-40 at fp16): CUDA eager clamps to 1.0, the bound
     converted through fp32; the kernel clamps to 1.0009765625, one
     rounding of the double, which is also what CPU eager does.
     `torch.clamp(x, min=e)` equals CUDA eager.
  3. `torch.where(x > 0, x, e).double()`, `e` a tunable of -0.0, at
     fp32 (1 cell): 0.0 for x = 0.0, eager's -0.0. An fp32 float operand
     is the DSL's constant, which does not tell -0.0 from 0.0.
  4. `torch.div(x, e, rounding_mode="trunc")`, `e` an int tunable of
     -5, at fp32, on CuTe and on Triton (1 cell each): 2147483904.0
     gives -429496768.0, the truncated quotient, which is also CPU
     eager's; CUDA eager multiplies by the reciprocal, -429496800.0.
  5. A float argument of the kernel, or a host value computed from one,
     within an fp32 rounding of the middle of two numbers of a 16-bit
     dtype, in a store, a fill, `torch.fmod`, `%`, a comparison,
     `torch.where` and `masked_fill` (19 cells a source and 16-bit
     dtype): the argument is an fp32 value of the kernel, so
     1 + 2**-11 + 2**-40 is 1.0 there; eager, on the CPU and on CUDA,
     rounds the double once, 1.0009765625.
  6. An int literal that fp32 does not hold, written in the statement
     beside an fp32 or bf16 tensor, in `+`, `-`, `*`, `%`, `/`,
     `torch.fmod`, a comparison, a clamp bound or `masked_fill` (45
     cells on CuTe, 62 on Triton). Eager converts the int to fp32 and
     computes there.
     On CuTe, `x * (2**31 + 129)` is 6442451456.0 for x = 3.0, eager's
     6442451968.0: the CuTe DSL types a literal past int32 as an Int64
     and computes the operation in fp64.
     On Triton that statement equals eager. The cells there are the
     literals whose double lies in the middle of two fp32 numbers
     (2**62 + 2**38 + 1, its negative and 2**62 + 2**54 + 2**38 + 1),
     in those statements and in a fill, a fill read by `*` or by
     `torch.maximum`, and both arms of `torch.where`:
     `x * (2**62 + 2**38 + 1)` is 2**62 for x = 1.0, eager's
     2**62 + 2**39. The literal reaches fp32 through its double
     (`tl.full([], 4.611686293305295e+18, tl.float32)` in the generated
     code), which rounds to 2**62.

  Eager was read on the CPU as well, with torch 2.16.0a0 (the build of
  the measurements) and with 2.14.1: forms 1, 3 and 4 are there as
  said above on both. In forms 2 and 5 torch 2.14.1 gives 1.0 on
  the CPU: it converts a Python float to a 16-bit dtype through fp32,
  as the kernel's argument is converted. Forms 1 to 3 and 5 were not
  measured on Triton, and form 6 not on the CPU.
- Since: on `main` when this entry was added.
- Why deferred: in forms 2, 4 and 5 eager has no one rule: CUDA and the
  CPU differ on one build (2, 4), and torch 2.14.1 differs from
  2.16.0a0 (2, 5), so a lowering that follows one is wrong for the
  other; which eager a kernel has to equal there is a decision about
  the language. Form 5 also needs a float argument to reach the kernel
  as a double: the launch signature of every kernel with a float
  argument. Form 1 is a rule of the lowering that every backend shares
  (which dtype the scalar of a 16-bit `div` is read in): changing it
  alters results on Triton and Pallas, which were not measured. Form 3
  takes every
  fp32 float operand of a kernel out of the DSL's Python numbers, the
  text of every kernel with one. Form 6 is how the shared lowering
  hands an integer literal to an
  operation, on both backends: the literal reaches no conversion of a
  scalar, and giving it one changes the text of every kernel with an
  int literal beside a float tensor.
- Pinned by: none.

## triton-remainder-flushes-subnormals

- Area: Triton backend, the float32 and bfloat16 remainders `torch.fmod`,
  `torch.remainder` and `%` (`libdevice.fmod`, `HelionTritonOverrides.mod`).
- What is wrong: Triton compiles libdevice flush-to-zero (its
  `enable_reflect_ftz`), so `libdevice.fmod` reads a subnormal float32
  operand as zero and returns zero for a subnormal remainder, where eager's
  `fmod` is exact. On a B200 against eager: of 5000 float32 operand pairs
  around the smallest normal number, 3570 differ for each of `torch.fmod`,
  `torch.remainder` and `%` (`fmod(3.26e-38, 3.04e-38)` is 0.0 for
  2.23e-39, and a zero by a subnormal is NaN for 0.0), and 3525 of the
  bfloat16 pairs; with a literal divisor, 511 of the 5000 float32 dividends
  (`x % 0.1` is 0.0 for a subnormal `x`, and `x % -0.3` is 0.0 for -0.3).
  Float64 and fp16 results are eager's, the CuTe backend's remainder is
  exact, and float floor division scales such operands around its
  remainder (`inductor_lowering_extra._floor_divide_float`).
- Since: on `main` when this entry was added.
- Why deferred: that scaling is two compares, three selects and three
  multiplies an element. In the remainders it would go into every Triton
  kernel that takes a float32 one, kernels that are right today for every
  operand that is not subnormal: it changes their generated code and their
  timing, and takes a census and timings of its own.
- Pinned by: none.

## float-power-by-a-half-of-the-device-loop

- Area: compiled kernels, a backend that compiles a float power by a
  scalar value (the CuTe backend, and the others that share its
  lowering; the Triton backend refuses the form with PyTorch 2.12 and
  later): `x ** q` for a float scalar `q` that the device loop computes,
  from a tile's bounds or from an argument and such a value, or that a
  loop or a branch inside the device loop assigns again, read inside that
  loop or behind the loop or the branch.
- What is wrong: eager computes a power by a scalar of 0.5 with `sqrt` and
  one by -0.5 with `rsqrt`, which differ from `pow` at -0.0 and at -inf
  (`sqrt` has -0.0 and NaN where `pow(x, 0.5)` has +0.0 and +inf; `rsqrt`
  has -inf and NaN where `pow(x, -0.5)` has +inf and +0.0). The kernel
  computes `pow` for a scalar of the device loop, whatever its value.

  ```python
  for tile in hl.tile(x.size(0)):
      q = 0.5 * (tile.begin + 1)
      out[tile] = x[tile] ** q
  ```

  With one tile (`q` is 0.5) and an fp32 `x` of -0.0, 0.0, -inf and inf,
  on a B200 with the CuTe backend and under the Pallas interpreter: the
  kernel stores 0.0, 0.0, inf, inf where eager has -0.0, 0.0, NaN, inf,
  and with -0.5 it stores inf, inf, 0.0, 0.0 where eager has -inf, inf,
  NaN, 0.0. A scalar that the host function has (an argument of the
  kernel, host arithmetic on one, a copy of either) is compared there and
  selects eager's kernel. So does a value of the config that the loop
  reads (a tunable that it declares, a copy of one, a number that it
  computes from such tunables alone), compared when the kernel's code is
  generated: that number is the double that the loop's statements
  compute, in their order. A name that a nested loop or a branch assigns
  again (`e = h`, then `e = e + 0.5`) holds that number in a copy made
  ahead of the statement, in a loop or a branch that only reads the name,
  and in a branch ahead of its own assignment. It holds no one number
  where the power reads it inside the loop that assigns it (a `while`
  loop too, and through a branch nested in that loop), which carries it,
  or behind that loop or behind a branch one of whose arms assigns it:
  the power is `pow` there, of the kernel's variable. Behind a branch
  whose two arms assign the name it is that `pow` as well, on the
  backends that compiled the form on `main` (under the Pallas interpreter
  it ran; Metal's code was generated); the CuTe backend, whose compile
  failed for every read of such a name, refuses the power.
- Since: on `main` when this entry was added.
- Why deferred: the device has the scalar in fp32, where a double beside
  0.5 (0.5000000001) is 0.5. Selecting the root by the device's value
  gives such a double the root's results, where eager computes `pow` and
  the kernel does today. Telling the two apart takes the scalar's double in
  device code (`float-arguments-read-as-fp32`), for every scalar that the
  device loop computes.
- Pinned by: `test/test_scalar_power.py` holds that a power by a scalar of
  the device loop selects no root, and one by a name inside the loop that
  assigns it again or behind a branch that assigned it; `test_pallas.py`
  holds the first one's values for -0.5.

## ldexp-float-exponent-power-dtype

- Area: device code, the backends that compile `torch.ldexp(x, n)` with a
  float `n` or an integer `x` (Pallas, Metal, and Triton with PyTorch
  2.11): Inductor's lowering of the op, which PyTorch 2.11 and later have.
  The Triton backend refuses the form with PyTorch 2.12 and later; with
  2.11 it compiles the lowering (read from the code: no such environment
  ran it). The CuTe backend refuses the form.
- What is wrong: eager defines `ldexp(x, n)` as `x * pow(2.0, n)`, the power
  in the dtype of `n` (for a 0-dim `n` under an fp64 or 16-bit `x`, in the
  dtype the two promote to; fp32 for an integer `n`), a 16-bit power
  rounded, and the product in the dtype the two promote to. Inductor's
  lowering computes the power and the product in the dtype of `x` (fp32 for
  an integer one), unrounded.

  ```python
  for tile in hl.tile(x.size(0)):
      out[tile] = torch.ldexp(x[tile], n[tile])
  ```

  Under the Pallas interpreter on the CPU, with `x` of 0.5: an fp32 `x` and
  an fp16 `n` of 16 give 32768, where eager's fp16 `2.0 ** 16.0` overflows
  and it returns inf (the same with `n[0]` for the exponent); an fp16 `x`
  with an fp32 `n`, and a bf16 `x` with an fp16 `n`, fail when the kernel
  runs ("Invalid dtype for `swap`. Ref dtype: float32. Value dtype:
  float16", and "Value dtype: bfloat16" for the bf16 `x`), since eager's
  result is fp32 and the kernel's has the dtype of `x`. Operands of one
  dtype, an integer `n` and an integer `x` with an fp32 or integer `n` are
  equal to eager.
- Since: on `main` when this entry was added.
- Why deferred: a lowering by eager's rule (the dtype of the power by the
  dtypes and the ranks of both operands, a 16-bit power computed in fp32
  and rounded) changes the results and the result dtypes of kernels that
  compile today on Pallas and Metal, whose devices (TPU, MPS) were not at
  hand to compare with eager; only the Pallas interpreter runs here.
- Pinned by: none.

## pallas-power-that-is-a-fill-with-ones

- Area: the Pallas backend: a power whose result is one constant, stored
  into a tile. Inductor lowers a power with a literal exponent of 0 or a
  literal base of 1 to a fill with ones (`x ** 0`, `1 ** x`, `1.0 ** x`).
- What is wrong: the kernel binds and fails when it runs.

  ```python
  for tile in hl.tile(x.size(0)):
      out[tile] = x[tile] ** 0
  ```

  Under the Pallas interpreter on the CPU (`HELION_PALLAS_INTERPRET=1`),
  with an fp32 or an int32 `x` of 16 elements: "ValueError: Invalid shape
  for `swap`. Ref shape: (16,). Expected shape: (16,). Value shape: ()."
  The same for `1 ** x` (int32, fp32) and `1.0 ** x` (fp32). The fill
  reads no tensor, and the generated kernel stores a value without
  dimensions:

  ```python
  v_0 = jnp.array(1, dtype=jnp.float32)
  out[:] = v_0
  ```

  `broadcast_value_for_store` (`helion/_compiler/pallas/codegen.py`)
  broadcasts a stored value when its traced shape is not the tile's, and
  the traced shape of the fill is the tile's. `torch.ones_like(v)`,
  `torch.full_like(v, 1.0)`, `v * 0 + 1` and `v ** 0 + v` store eager's
  values: the first two are built with their shape (`jnp.full`), the
  others read `v`. Not run on a TPU.
- Since: on `main` when this entry was added.
- Why deferred: the Pallas backend has to give a value that reads no
  tensor the shape of its tile, where it prints the constant or at every
  store. Either changes the code that it generates for kernels that work,
  and the interpreter is the only Pallas execution on this hardware:
  judging the change takes a TPU.
- Pinned by: none.

## loop-scalar-exponent-out-of-range

- Area: device code, a backend that compiles a float power by a scalar
  value (the CuTe backend, and the others that share its lowering; the
  Triton backend refuses the form with PyTorch 2.12 and later): a power
  by a scalar that the device loop computes (`x[tile] ** tile.begin`), or
  by an argument where the host function cannot tell whether the power is
  reached.
- What is wrong: eager converts a scalar exponent to the dtype of the
  power and raises when the dtype cannot hold it ("value cannot be
  converted to type c10::Half without overflow"). A literal exponent is
  refused that way when the kernel is compiled, and an argument of the
  kernel by the host function when the kernel is called, for a power that
  the host function knows the launch to reach (every loop around it has
  an iteration). Two powers have neither check, and the kernel converts
  the scalar, to an infinity, and computes `pow(x, inf)`: one by a scalar
  that the device loop computes (from a tile's bounds, or from an integer
  argument by arithmetic written in the loop), and one by an argument
  under a branch of the device loop or in a loop whose range the device
  loop computes (`hl.tile(ends[i])`), where the host function cannot tell
  before the launch whether the power is reached.

  ```python
  for tile in hl.tile(x.size(0)):
      out[tile] = x[tile] ** tile.begin
  ```

  ```python
  for tile in hl.tile(x.size(0)):
      if x[tile].sum() > 0:
          out[tile] = x[tile] ** p
  ```

  On a B200 with the CuTe backend and an fp16 `x` of 131,072 ones, whose
  `tile.begin` passes 65504, the largest fp16 value: the kernel runs and
  stores 1.0 in every element (`pow(1, inf)` past that value), where
  eager raises for `x ** 65536`. Under the Pallas interpreter, the second
  kernel with a bf16 `x` of 2.0 and `p = 1e39` stores inf in every
  element, where eager raises for the power it reaches.
- Since: on `main` when this entry was added.
- Why deferred: device code cannot raise, and the host function has no
  value to check before the launch, or cannot tell whether the power is
  reached: a check for the launch raises where a branch guards the power
  (`if p < 1000.0:`) and eager does not. Raising takes a way for a kernel
  to report a condition to its host function after it ran, which no
  backend has. Refusing the forms would stop kernels that compile and are
  right while the scalar stays in the dtype's range.
- Pinned by: `test/test_host_exponent_checks.py` holds that the host
  function has no check for a scalar computed in the device loop and none
  for a power under a branch or in a loop of a computed range.

## triton-libdevice-flushes-subnormals

- Area: Triton backend, float32 and bfloat16: `torch.rsqrt`, `torch.exp2`,
  and the powers that are lowered to them or to `libdevice.pow`
  (`x ** -0.5`, `2 ** x`, `x ** 0.1`, `x ** y`).
- What is wrong: Triton compiles libdevice flush-to-zero (its
  `enable_reflect_ftz`), which is the cause of
  `triton-remainder-flushes-subnormals` as well: a libdevice function reads
  a subnormal float32 operand as zero and returns zero for a subnormal
  result. On a B200 against eager, with 11,032 operands a dtype of which
  four are subnormal: `torch.rsqrt(x)` is inf for a positive subnormal
  operand and -inf for a negative one, where eager has a finite value
  (1.3043817e19 for 5.877e-39) and NaN: 4 elements at float32 and 4 at
  bfloat16. `torch.exp2(x)` differs where the result is subnormal: 9
  elements at float32 and 6 at bfloat16. The powers have these elements
  too: `x ** -0.5` is the kernel of `torch.rsqrt` (4), a bfloat16 `2 ** x`
  that of `torch.exp2` (6), and a power that calls `libdevice.pow` differs
  for the smallest subnormal operand and for its negative (`x ** 0.1`,
  `x ** -0.3` and `x ** y` with a tensor of 0.5 or of -0.5: 1 element;
  `x ** y` with a tensor of 1 or of -1: 2). Float64 and fp16 results are
  eager's, and so are the CuTe backend's.
- Since: on `main` when this entry was added, for `torch.rsqrt` and
  `torch.exp2`. The powers did not compile on Triton there (every power
  that reaches `ops.pow` raised an internal error); they have these
  elements since the commit that added this entry.
- Why deferred: the flush is a launch option of Triton, on by default, for
  every kernel that calls libdevice. Turning it off changes the compiled
  code and the timing of all of them, which takes a census and timings of
  its own, and whether Helion pins a launch option of Triton is a decision
  about the backend. Scaling a subnormal operand around each call, as float
  floor division does around its remainder, is a rewrite of each of these
  lowerings with the cost that `triton-remainder-flushes-subnormals` gives.
- Pinned by: none. `test/test_misc.py` (`test_float_powers_match_eager`)
  takes normal operands and, under Triton's default launch, leaves an
  element unchecked where eager's result is subnormal.

## triton-16-bit-truncating-division-by-a-number

- Area: Triton backend on a device that is not CUDA (an XPU),
  `torch.div(x, n, rounding_mode="trunc")` of a float16 or bfloat16 tensor
  by a Python number.
- What is wrong: the generated code is one that does not compile where it
  could be run. With `x` a float16 or a bfloat16 tensor:

  ```python
  for tile in hl.tile(x.size(0)):
      out[tile] = torch.div(x[tile], 7, rounding_mode="trunc")
  ```

  Inductor lowers the quotient by a number to a product with its
  reciprocal on every device but the CPU and truncates that; the handler
  rounds a product with a literal to the 16-bit dtype
  (`GenerateASTFromInductor.mul`, which asks no device), and
  `libdevice.trunc` takes float32 and float64:

  ```python
  v_0 = tl.full([], 0.14285714285714285, tl.float32)
  v_1 = tl.cast(load * v_0, tl.float16)
  v_2 = libdevice.trunc(v_1)
  ```

  On a CUDA device this text was `CompilationError: at 10:10: ... v_2 =
  libdevice.trunc(v_1) ... (triton.language.float16)` for every divisor
  tried (a B200), and a CUDA device now computes the division in float32
  and rounds it once, as eager's CUDA kernel does
  (`inductor_lowering._truncates_a_host_scalar_division`). That rule is
  eager's on CUDA and applies there only, so another device keeps the text
  above. It was not run on an XPU: none is on the machine that measured
  this, and Intel's `libdevice.trunc` could not be read there. A tensor
  divisor and a scalar kernel argument are lowered to a division, not to
  this product, and a float32 or float64 product is not rounded before it
  is truncated.
- Since: on `main` when this entry was added.
- Why deferred: judging a fix takes an XPU. What the division has to
  compute there is what eager's XPU kernel computes, which is not the CUDA
  kernel (for two float16 tensors it truncates the unrounded quotient,
  `inductor_lowering._rounds_before_truncating`), and whether the text
  compiles there at all depends on Intel's `libdevice.trunc`. Leaving the
  product in float32 on every device would turn a refusal to compile into
  a value that nobody has compared with eager.
- Pinned by: none.

## cute-operations-of-numbers-alone-are-pythons

- Area: CuTe backend, a pointwise operation whose operands are all numbers
  to the DSL when it traces the kernel: a fill (`torch.full_like(x, 7)`), a
  Python number, a value of the config, a conversion or an operation of
  such. No instruction of the device computes such an operation. The DSL
  computes its arithmetic itself, in Python, on the doubles that its float
  constants hold whatever their type; its conversion to an integer type is
  the host's; and a `cute.math` function of a constant is computed by the
  compiler, on the host. An operation with a tensor's elements among its
  operands is the device's and is not affected. Where one statement can
  say what eager computes, the backend writes it: a fill and a number
  converted to fp16, bf16 or fp32 as the dtype holds them
  (`handler_ops.rounded_number`, `number_operand_in_fp32`), the result of
  each operation rounded to its dtype, a 16-bit one through fp32 with its
  scalar in fp32, as eager's kernels compute it
  (`number_result_in_dtype`), a
  float remainder (`remainder_of_numbers`), a division by a zero
  (`zero_divisor_of_numbers`) and the products of a power that eager
  multiplies out (`product_in_a_power_of_a_number`). The forms below
  remain.
- What is wrong: the number is another one than eager's. `v` is a tile of
  an fp32 tensor; measured on a B200 against CUDA eager.
  1. A function of an fp32 or fp64 number that the device does not round
     correctly is the host's value. `torch.rsqrt(torch.full_like(v, 5.3,
     dtype=torch.float64))` is 0.4343722427630694, the host's
     `1 / sqrt(x)`, eager's 0.43437224276306935. Of 528 kernels (33
     one-operand functions of a fill in fp16, bf16, fp32 and fp64, the
     numbers 5.3 and 0.7, stored and read by a product) 29 differ, all in
     fp32 or fp64: `atanh`, `cosh`, `erfc`, `exp`, `rsqrt`, `sinh`, `tan`
     and `tanh`. Of the 2,000 numbers 0.01 to 20.00, the device's `rsqrt`
     is not the host's `1 / sqrt(x)` for 720 in fp32 and 540 in fp64. A
     power of a number is such a function where eager calls one: a float
     exponent that is no row of eager's table is Python's power (right in
     the 132 kernels measured). Its row of -0.5 is form 4.
  2. A conversion of a float fill to an integer dtype is the DSL's (18 of
     3,824 kernels of numbers alone: each operation as a value and as a
     divisor; fills of int32, int64, uint8, fp32 and fp64 and Python
     numbers; operands of both signs, past 2**53 and at a dtype's bounds):
     a float beyond the dtype's range converts as the host's C cast does
     (`cutlass.Int32(full)`). `torch.full_like(v, 1e30).to(torch.int32)`
     is -2**31, and 0 to int8 and uint8, which are eager's values on the
     CPU; eager on CUDA, which the kernel was compared with, has 2**31 - 1,
     -1 and 255.
  3. The minimum of int32 divided by -1 (2 of the 3,824: floor and
     truncating division by a fill, as a divisor). This one is the
     device's: the divisor of an integer division by a tensor is a select
     (`_nonzero_divisor`), a value of the kernel, and the device's
     division overflows. `1.0 / torch.floor_divide(torch.full_like(v,
     -2**31, dtype=torch.int32), torch.full_like(v, -1,
     dtype=torch.int32)).float()` is -2147483648.0, eager's
     -4.656612873077393e-10 (eager's quotient wraps to the minimum).
  4. An expression of numbers with the reciprocal root of a number in an
     fp32 or fp64 power (`x ** -0.5`) is computed as on origin/main: the
     DSL computes the whole expression in doubles, of the fill as it is
     written, and a store or a conversion of a value rounds the result
     (`keeps_the_dsls_doubles`, `reciprocal_root_of_a_number`). No number
     of such an expression is rounded. Eager's root is the device's
     `rsqrtf`, which is not the nearest fp32 for 474 of the 2,000 numbers;
     the compiler computes `cute.math.rsqrt` of a constant itself, as in
     form 1; and Python's power, rounded to fp32, is the nearest.
     `torch.full_like(v, 5.3) ** -0.5` is 0.4343722462654114, eager's
     0.434372216463089. Of the 30 fp32 and fp64 kernels of the row (the
     base a fill, a 0-dim tensor, a fill of a fill; stored, widened, read
     by a product with 3.0; 5.3 and 0.7) 9 differ, all in fp32: the root
     of 5.3 stored (3) and the root of either number widened to fp64 (6),
     the same kernels with the same values as on origin/main. With each
     result of the expression rounded as the other operations of numbers
     are, the 3 widened roots of 0.7 are eager's and the 3 products of the
     root of 5.3 are not (`(torch.full_like(v, 5.3) ** -0.5) * 3.0` is
     then 1.303116798400879 for eager's 1.3031166791915894, which the
     doubles' product is when the store rounds it): eager's values decide
     for neither, and the expression keeps what it had. The expression is
     the root's across the graphs of the kernel: the fill ahead of a
     branch or a nested loop whose graph holds the root keeps its double
     too. Another operation of numbers that reads a number of the
     expression is computed with it, in doubles, as on origin/main, in
     the same graph or in another: beside the root of
     `base = torch.full_like(v, 0.7)`, `base * 0.3` is
     0.20999999344348907, eager's 0.21000000834465027, where a product of
     numbers without a root is eager's. A 16-bit root is not such an
     expression: it is the device's, computed in fp32 and converted, and
     is eager's. The kernels of the row that equal eager, on origin/main
     and here: fp32 9 and 9 of 18, fp64 12 and 12 of 12 (origin/main's
     code and its values); fp16 12 and 18 of 18, bf16 6 and 18 of 18. By
     where the root stands against its fill (144 kernels: the same graph,
     a branch, a nested loop, a branch in a nested loop, two graphs out,
     the root in one arm of a branch and `base * 0.3` in the other,
     `base * 0.3` or `base + 0.3` beside the root, `base * 0.3` ahead of
     the root's branch; stored and times 3.0; 5.3 and 0.7): fp32 17 and 17
     of 36, fp64 36 and 36 of 36, fp16 30 and 36 of 36, bf16 17 and 36 of
     36. The 19 fp32 kernels that differ have origin/main's values: the
     stored root of 5.3 (5) and 14 of the 16 with such another operation.
- Since: on `main` when this entry was added.
- Why deferred: the one place that gives every such operation to the
  device is where a pointwise node loads its operands: a number that a
  node of numbers alone reads would enter the lowering as a value of the
  kernel, written by the bits of the number that its dtype holds, in place
  of the rules above. That changes the text of every kernel with an
  operation of numbers, makes an fp32 quotient of two numbers the device's
  `/` (the documented departure of `Settings.cute_exact_division`, which
  these quotients do not have today), takes a 64-bit bit cast for fp64,
  and leaves form 1 to a compiler that may still compute a function of a
  constant behind a bit cast: the compiler does for the root of form 4
  (the base of the fp64 root of 5.3 written by its bits gave form 1's
  0.4343722427630694), so that root needs its base as an argument of the
  launch, which the compiler does not see. Form 2 has no defined result
  (C leaves the conversion undefined, and eager's two devices differ).
  Form 3 is a division that C leaves undefined.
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
  the seven of eight rows whose maximum is larger (the CuTe backend
  refuses a custom combine function).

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
- Why deferred: the bound's range is not known where the clamp is lowered.
  The bound is a symbolic expression of values of the launch, of the config
  and of the device loop, and device code computes it in a type of its own:
  an int32 expression that overflows has the bits of a negative number,
  Triton types an integer argument by its value, and an expression of
  tunables is folded into a constant. Three versions of a fix each closed
  one kind of bound (host scalars capped by their value range, bounds that
  host code computes, constants of the config), and the review of each
  found the next kind. The general fix is a range analysis for host
  scalars together with the widths device code computes them in: a project
  of its own, which changes the generated code of clamps that are right
  today (every clamp by a size or an argument whose range is not proved).
  A Python integer that the call does not write cannot be told, where the
  clamp is traced, from a number that tracing took at a symbol's hint
  (`python-number-taken-at-a-hint`), whose conversion can be the bound
  that the kernel has where it runs: only the text of the call is the
  author's number for certain. Telling the two apart takes a record of
  every evaluation of a symbolic value while the kernel is traced, the
  ones that leave no guard among them, with the compiler's own set apart,
  or the fix of that entry: a change of the tracing of scalars for every
  backend. A written bound beside a bound that is not written keeps its
  conversion because the pair of conversions can be right where one of
  them alone is not, and the value can pass from one clamp to the other
  through other ops, loops, branches and tensors that the kernel stores
  and loads again: dropping it there takes an analysis of the kernel's
  values, or the fix above. With a tunable, a config can give the
  clamped tensor another dtype than the trace's
  (`selected_tunable_types`), so the bound's place in the dtype's range
  is not known where the clamp is traced. For uint64 a number below
  zero can be the 64 bits of a bound of `2**63` or more that tracing
  took at a hint or that device code computed (-5 for `2**64 - 5`): the
  signed comparison is right for such a bound on the elements from
  `2**63` up, and eager's rule for the number -5 is right on the ones
  below.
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

- Area: tracing of scalars, every backend: `int()` of a true division of
  a symbolic integer by an integer, where the quotient is negative and no
  integer.
- What is wrong: Python's `int()` truncates toward zero; the kernel
  computes the floor, which is one less. Inside
  `for tile in hl.tile(x.size(0), block_size=4):`,
  `out[tile] = x[tile] + int((-tile.block_size) / 3)` adds -2 where
  Python adds -1, and `int((-tile.block_size) / 8)` adds -1 where Python
  adds 0: Triton's code holds the constants -2 and -1 (run in Triton's
  CPU interpreter at origin/main 9f249f95a, int32 elements). The number
  follows the block size of the loop, 4, and not the symbol's hint, so
  this is no form of `python-number-taken-at-a-hint`. The expression is
  `TruncToInt(IntTrueDiv(-s, 3))` of the block size's symbol `s`, and
  PyTorch's `ShapeEnv.simplify`
  (`torch/fx/experimental/symbolic_shapes.py`, under the comment
  `TruncToInt(IntTrueDiv(a,b)) == FloorDiv(a, b)`) replaces it by
  `FloorDiv(-s, 3)` without asking for the quotient's sign.
- Since: on `main` when this entry was added.
- Why deferred: the rewrite is PyTorch's (2.13, 2.14 and the 2.16
  development build have it), and `int()` and `/` of a symbolic scalar
  are PyTorch's operations: no code of this repository builds the
  expression or simplifies it. The fix belongs in PyTorch, as a rewrite
  that asks for the operands' signs. Avoiding it here would mean
  recognizing the pattern in the typing of every scalar expression before
  PyTorch simplifies it, a change to the tracing of scalars for every
  backend.
- Pinned by: none.

## negation-of-the-least-int16-read-wider-is-32768

- Area: the Triton backend on an NVIDIA GPU, through the assembler that
  the installed Triton ships (`ptxas`, `ptxas-blackwell`). The negation of
  an int16 tile (`-x`, `0 - x`, `x * -1`) whose result is stored into a
  wider tensor or shifted to the right, or that an extremum takes
  (`torch.clamp`, `torch.maximum`, `torch.minimum`) where the assembler
  compares in 32 bits; under PyTorch 2.13.0 and 2.14.1 also the floor
  division of an int16 tile by the number -1, which compiles to that
  negation.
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
  2.17.0.dev20261208) fails the int16 case of the test that holds both;
  the same test is eager's on a B200 under Triton 3.9.0 with PyTorch 2.16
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
- Why deferred: the wrong step is NVIDIA's assembler, below Helion and
  below Triton's compiler. Every form of an int16 negation that was
  tried (the unary minus, zero less the value, the product with -1, the
  negation in int32 converted back) is folded by LLVM to
  `sub i16 0, x` and printed as `neg.s16`, so another form of the
  negation does not write around it. What is left is to change the
  generated code of every int16 negation that is read wider, by a
  statement the compiler cannot fold away, which changes kernels that
  are right under the newer assemblers and takes a device of each
  architecture to judge.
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

## pallas-16-bit-power-computed-on-16-bit-lanes

- Area: the Pallas backend on a real TPU: `torch.pow` and `**` of a
  float16 or bfloat16 tensor by a float exponent, which is a `pow` of
  eager's table (no root, reciprocal or product). Pallas emits
  `jnp.power` of the 16-bit operands, and the power is made on 16-bit
  lanes; the rule that computes a 16-bit operation in fp32 and rounds it
  once covers Triton and CuTe, not Pallas.
- What is wrong: with `x` a bfloat16 tensor and, inside
  `for tile in hl.tile(x.size(0)):`,

  ```python
  out[tile] = x[tile] ** 0.501
  ```

  (`jnp.power(v, jnp.array(0.501, dtype=jnp.bfloat16))`; 0.501 is 0.5 in
  bfloat16) CI's TPU job gives 2**32, 4.295e9, at 2e19, where the root is
  4.47e9: 3.76e-2 relative. That number is what a logarithm taken in
  bfloat16 gives: log2(2e19), 64.12, is 64.0 in bfloat16 (its spacing is
  0.5 there), and 0.5 * 64 = 32. The other seven operands of that row
  were within 1e-2 there; the power by -0.4999 (-0.5 in bfloat16), which
  the test checks next, was not reached. The interpreter is within 1e-2
  for every one of them. float16 was not measured on a TPU.
- Since: on `main` when this entry was added: the same `jnp.power` of
  bfloat16 operands is rendered at upstream main `dc131531b`.
- Why deferred: the fix is a few lines:
  `create_fp16_to_fp32_fallback_lowering` returns the operation unchanged
  under Pallas, and `_fp32_power` would
  leave the power out of that exception (fp32 operands, one rounding, as
  on Triton and CuTe). The exception is a choice of "[Pallas] Skip fp32
  fallback for unary transcendentals on TPU" (#2268): Mosaic computes
  16-bit transcendentals natively, and the fp32 round trip doubles each
  element's VMEM working set. So the fix changes the generated code, the
  timing and the memory of every 16-bit power on a TPU, and only a TPU
  can judge it: Pallas's interpreter already computes this power within
  1e-2 at both trees, so no CPU test tells the fixed code from today's.
- Pinned by: `test/test_pallas.py`,
  `test_scalar_exponent_powers_follow_eagers_table`, whose two bfloat16
  rows take a tolerance of 1e-1 on a real TPU and 1e-2 under the
  interpreter.

## integer-operation-with-an-unsigned-index-is-typed-unsigned

- Area: Triton, `index_dtype=torch.uint32` and `torch.uint64`: an integer
  element-wise operation with a loop's index or a tile's `begin` among its
  operands (`InductorLowering.input_asts`,
  `helion/_compiler/inductor_lowering.py`).

- What is wrong: to the user's program the index is a Python int, and the
  element-wise lowering declares it to its IR as an Int64. In Triton's
  code it has the kernel's index type, and the operation is written over
  that name:

      for j in hl.grid(x.size(0)):        # x, y, out Int64
          for i in hl.grid(n):
              out[j] = torch.maximum(x[j] * i, y[j])    # v_0 = load * offset_1

  Triton promotes an Int64 and a UInt64 to UInt64. Under
  `index_dtype=torch.uint64` the product is a UInt64 and the maximum is
  taken unsigned: with `x[j]` of -3 and `i` of 5 the kernel stores -15
  where eager has `y[j]` of 100. A comparison (`x[j] < i`) reads the
  element as unsigned in the same way. A value carried through the loop
  (`value = x[j] * 0` ahead of it, `value = x[j] * i` inside) changes from
  Int64 to UInt64, and Triton's compiler refuses the kernel ("Loop-carried
  variable ... has initial type int64 but is re-assigned to uint64 in
  loop"). Under `index_dtype=torch.uint32`, which promotes beside an Int64
  to Int64, Triton refuses the floor division of an integer element by
  `i + 1` ("Cannot use /, #, or % with ... because they have different
  signedness").

  The floor division `x[j] // (i + 1)` under UInt64 depends on PyTorch's
  lowering of `//` (Inductor's `TritonOverrides.floordiv`, which Helion's
  falls back to for a dividend that may be below zero). Where that
  lowering first replaces the dividend by
  `ops.where(shift, ops.sub(a, b), a)` (it divides `a - b` for two
  operands below zero: PyTorch 2.16.0a0, not 2.13 or 2.14), the
  difference with the UInt64 divisor makes the dividend a UInt64 and the
  quotient is unsigned: -3 // 2 is 9223372036854775806. Without that step
  the dividend stays an Int64 beside the UInt64 divisor and Triton refuses
  the division, as under UInt32.

  Measured on a B200 with PyTorch 2.16.0a0 and Triton 3.9.0, against eager
  PyTorch on the element and the Python int, for the index of a root grid,
  of a nested grid without a step, with a number step and with a step
  argument, and for a nested tile's `begin`. Under UInt64 the maximum and
  the comparison of an Int64 element and the comparison of an Int32 and of
  an Int8 element are not eager's: 20 cells. Under UInt64 the floor
  division of an Int64, Int32 and Int8 element is not eager's: 15 cells;
  with PyTorch 2.14.1 and Triton 3.8.0 (compiled for the `cuda` target
  without a GPU) Triton refuses those 15 and the 5 of a UInt8 element,
  which the newer lowering computes as eager does. Under UInt32 the floor
  division of an Int64, Int32, Int8 and UInt8 element is refused with both
  builds: 20 cells. Triton's CPU interpreter, where the root grid's index
  is typed as on a device, has the root grid's values and refusals. Under
  UInt8 and UInt16, which promote beside an Int64 to Int64, the cells are
  eager's.

  Every reader takes an index of 2**63 or more as the unsigned value,
  where eager wraps the Python int into the tensor's dtype before it
  computes. For a root grid of one program at an index of 2**63 - 1,
  2**63, 2**63 + 5 or 2**64 - 2 and an element of 3, 7, -3 or -7, with
  the index and with `i + 1`, on a B200 and in the interpreter: `<` is not
  eager's in 16 of the 32 cells of an Int64 element (`3 < i` is 1 at
  2**63 + 5, where the int is below zero in an Int64 and eager has 0) and
  in 52 of the 64 of an Int32 and an Int8 element (`7 < i` is 1, where the
  int is 5 in an Int32 and eager has 0; `3 < i` is eager's). `//` with
  PyTorch 2.16.0a0 is not eager's in 30 of the 32 and in 44 of the 64
  cells, and 16 more of the 64 have no eager value (the int wraps to 0 and
  eager's division raises); with PyTorch 2.14.1 Triton refuses all 96.

- Since: on `main` when the entry was added (reproduced at 1b187725a).

- Why deferred: a cast of the index to Int64 where an integer operation
  takes it makes the UInt64 and UInt32 cells above eager's (on a B200
  with PyTorch 2.16.0a0: the 35, the 20, and the 46 cells of an Int64
  element at an index from 2**63), and the carried value compiles. It
  also changes results that are eager's today, because an operand does
  not know its reader and no 64-bit type holds both readings. Measured on
  a B200 with the cast written under an unsigned index dtype, for the
  operand of an integer operation and for the symbols of an integer that
  the kernel computes (which the subtractions of the next entry need):

      eager's, and the kernel's today              with the cast
      Int32 3 at index 2**63 + 5: `<` 1            0
      xf[0] * (n + 1), n = 2**63 + 5:  1.38e19     -1.38e19
      xf[0] * (i + 1), i = 2**63 + 5:  1.38e19     -1.38e19
      y[math.ceil(s)], s = 1.5:  y[2]              y[1]

  The first row is a narrow element's comparison under UInt64 (4 of the
  12 `<` cells above that are eager's; 28 of the 52 others become
  eager's). The second is a float reader of an int argument, which is a
  UInt64 to Triton (`int-argument-typed-by-its-value-on-triton`), under
  UInt32 and UInt8. The third is a float reader of the index under UInt64
  (`xf` is a Float32 of 1.5; in Triton's CPU interpreter, the cast written
  into the generated text). The last is a float argument's rounding among
  the symbols of a computed integer, under UInt32 and UInt8
  (`tl.cast(tl.cast(s, tl.int64), tl.float64)`): the symbols are not all
  integers, and the lowering prints them without their device types.

  An index dtype of 32 bits or fewer has no index that an Int64 does not
  hold, and a narrower cast was measured for it: the loop-index and
  `begin` symbols alone, under UInt8, UInt16 and UInt32 alone, where
  device code computes with them (`InductorLowering.input_asts`,
  `DeviceFunction.user_sympy_expr`). Over the five indexes, eight other
  operands (a number, an int argument of 7, of 2**40 and of 2**63 + 5, an
  Int64 and an Int8 element, a size, a float argument) and eleven
  operations (`+`, `-` both ways, `*`, `//`, `%`, `<`, `>=`, `==`, a
  minimum, a maximum), 1,320 cells in Triton's CPU interpreter, it turns
  108 cells right, none wrong, and 14 that are Python's today into
  Triton's refusal:

      for j in hl.grid(x.size(0)):       # index_dtype=torch.uint32
          out[0, j] = m // (j + 1)       # m = 2**63 + 5
          out[1, j] = m % (j + 1)

  An int argument from 2**63 is a UInt64 to Triton
  (`int-argument-typed-by-its-value-on-triton`). Beside the unsigned
  index both operands are unsigned and the results are Python's; beside
  an Int64 index Triton refuses the division for its signedness (8 cells
  under UInt32, for the four indexes that have the index type there; 6
  for the index of a nested grid with a step argument under UInt8, UInt16
  and UInt32). No narrower cast escapes them: the argument's type is its
  value's at the call, which the lowering does not have when it writes
  the text.

  Which reading an integer operation gives an index of 2**63 or more, an
  integer computed from it, and an index beside an argument that is a
  UInt64, is a decision about the language: what a loop's index is under
  an unsigned `index_dtype`. It is raised with the user.

- Pinned by: `test/test_unsigned_index_operand.py`:
  `test_signs_beside_a_uint64_root_index_are_read_unsigned`,
  `test_a_floor_division_by_a_uint32_root_index_is_refused` and
  `test_an_index_from_2_to_the_63_is_read_unsigned`.

## computed-integer-below-zero-beside-an-unsigned-index

- Area: Triton, an unsigned `index_dtype`: an integer that the kernel
  computes from a loop's index by a subtraction, or by a floor division of
  a signed integer (`SympyExprLowering`,
  `helion/_compiler/inductor_lowering.py`).

- What is wrong: the computed integer is written over its symbols' device
  names, and a subtraction is written with a number below zero:

      for j in hl.grid(n):
          for i in hl.grid(k):
              out[0, j] = 3 - i            # sub = 3 + -1 * offset_1
              out[1, j] = i - 1            # sub_1 = -1 + offset_1
              out[2, j] = m // (i + 1)     # div_floor_integer(m, 1 + offset_1)

  Where the index is an unsigned value in Triton's code, its compiler
  refuses the three statements, whatever the index's value is: "Cannot
  perform a binary operation between an unsigned tensor and a negative
  scalar", and for the int argument's signed dividend "Cannot use /, #,
  or % with ... because they have different signedness". Measured on a
  B200 for a number minus the index, an int argument minus the index and
  an int argument floor-divided by the index plus one: under UInt32 and
  UInt64 they are refused for the index of a root grid, of a nested grid
  without a step, with a number step and with a step argument, and for a
  nested tile's `begin` (30 cells); under UInt8 and UInt16 they are
  refused for the index of a nested grid with a step argument (6 cells)
  and compute Python's integers for the other four. Triton's CPU
  interpreter refuses the root grid's statements under UInt32 and UInt64
  with the same messages.

- Since: on `main` when the entry was added (reproduced at 1b187725a).

- Why deferred: under UInt64 no 64-bit type holds both a difference
  below zero and an index of 2**63 or more, and a computed integer does
  not know its reader. Read as an Int64, `xf[0] * (i + 1)` at an index of
  2**63 + 5 goes from eager's 1.38e19 to -1.38e19; read as the UInt64
  that it is, `3 - i` cannot be written. Under UInt8, UInt16 and UInt32
  every index fits an Int64, and reading the loop-index and `begin`
  symbols as Int64 where the kernel computes with them was measured (the
  entry above has the table: 1,320 cells, 108 turned right): it makes
  these statements Python's, and it turns 14 cells that are Python's
  today into Triton's refusal, an int argument from 2**63 floor-divided
  by, or taken modulo, an expression of the index (`m // (j + 1)`). The
  symbols of a computed integer are not all indexes: an int argument,
  whose type is its value's at the call, and a float argument under
  `math.ceil` are among them, and a cast of every symbol changes their
  results (the rows are in the entry above). Which operand's reading
  wins is the decision that the entry above raises with the user. The
  kernel's computed integers are printed by
  `DeviceFunction.user_sympy_expr`; subscripts and loop bounds are
  printed apart from it and would keep their text.

- Pinned by: `test/test_unsigned_index_operand.py::test_a_computed_integer_below_zero_is_refused_under_uint32_and_uint64`.

## int-argument-typed-by-its-value-on-triton

- Area: Triton: an int argument in device code, as an operand of an
  integer element-wise operation (`InductorLowering.input_asts`) and in
  an integer that the kernel computes from it (`SympyExprLowering`), both
  in `helion/_compiler/inductor_lowering.py`.

- What is wrong: Triton types a number argument by its value at the
  launch: Int32 where an Int32 holds it, UInt64 from 2**63, Int64 between.
  The kernel's text names the argument, so its arithmetic has that type,
  where the program's is a Python int:

      for i in hl.grid(1):        # xf Float32, xi Int64; n, m int arguments
          fout[0] = xf[0] + (n + n)               # add = 2 * n
          iout[0] = (xi[0] < m).to(iout.dtype)    # v_0 = load < m

  With `n` of 2**30 the sum wraps at 32 bits: the kernel stores
  -2147483648.0 for eager's 2147483648.0, and `xi[0] + (n + n)` is
  -2147483645 for 2147483651 (10 cells under Int32, Int64, UInt8, UInt32
  and UInt64 indexes). With `m` of 2**63 + 5 the comparison, the floor
  division and the maximum of `xi[0] * m` beside an Int64 element of 3,
  and the floor division beside one of -3, are unsigned, where eager
  wraps the int into Int64: `3 < m` is 1 for eager's 0 (16 cells: those
  four under each of Int32, Int64, UInt32 and UInt64 indexes). Measured
  on a B200 with PyTorch 2.16.0a0 and Triton 3.9.0, and in Triton's CPU
  interpreter, which types the argument as a device does. With PyTorch
  2.14.1, whose lowering of `//` leaves the Int64 dividend as it is,
  Triton refuses the floor division by the UInt64 argument for its
  signedness (compiled for the `cuda` target without a GPU); the
  comparison is 1 there as well. Pallas's twin of the first row is
  `pallas-int-argument-arithmetic-wraps-at-32-bits`.

- Since: on `main` when the entry was added (reproduced at 1b187725a).

- Why deferred: the type comes from Triton's reading of the Python int's
  value at the launch, after the kernel's text is written. A cast of the
  argument to Int64 where the text names it makes both rows eager's, and
  it turns a result that is eager's today into another: a float reader of
  an argument of 2**63 + 5, `xf[0] * (n + 1)`, goes from 1.38e19 to
  -1.38e19 (the second row of the table in
  `integer-operation-with-an-unsigned-index-is-typed-unsigned`: the same
  conflict as for an index of that size). The cast would also be written
  for every int argument of an operation or of a computed integer, under
  every index dtype: a change of the code of every kernel with one.

- Pinned by: `test/test_unsigned_index_operand.py::test_an_int_argument_is_computed_with_in_the_type_of_its_value`.

## where-arms-of-two-dtypes-selected-in-the-device-languages-promotion

- Area: compiled kernels, the lowering of `torch.where` that Triton,
  Pallas, Metal and FlyDSL share (`codegen_where`,
  `helion/_compiler/aten_lowering.py`): a where whose two arms have
  different dtypes. CuTe's lowering (`codegen_where_cute`) converts both
  arms to the where's dtype and is not reached.
- What is wrong: the trace types the where as PyTorch does: it promotes
  the two arms (an Int8 beside a UInt8 is an Int16), and a 0-d tensor does
  not raise a tile's dtype within its category (an Int64 element beside an
  Int8 tile is an Int8; a Float32 element beside a Float16 tile is a
  Float16). The lowering writes the arms as they are
  (`where = tl.where(v_1, load_1, load_2)`), and the device language
  selects in its own promotion of the two: Triton makes an Int8 beside a
  UInt8 a UInt8 and takes the wider of two integers or floats; JAX
  promotes a 0-d array with a tile as NumPy does. What reads the where
  converts it afterwards, which is too late.

  ```python
  for t in hl.tile(out.size(0)):                  # a Int8, b UInt8, out Int64
      out[t] = torch.where(y[t] > 50, a[t], b[t])
  ```

  Where the where takes `a[t]` of -3, Triton's code stores 253 and eager
  has -3. With a 0-d second arm, `torch.where(y[t] > 50, b[0], a[t])`:
  an Int64 `b[0]` of 300 beside the Int8 tile stores 300 where eager has
  44, and a Float32 `b[0]` of 0.3 beside a Float16 tile stores
  0.30000001192092896 where eager has 0.300048828125.

  Measured over 30 cases of `torch.where(y[t] > 50, A, OTHER)` on a tile
  of three elements, each arm order, read by a store into an Int64 or
  Float64 tensor and by a sum over the padded tile (120 cells), eager
  PyTorch on the whole tensors the reference. A is a tile's load; OTHER a
  tile of another dtype, a 0-d element, a number, an int or float
  argument, the tile's index tensor, or another where.
  Triton, in its CPU interpreter: 20 cells are not eager's: an Int8 beside
  a UInt8 tile (4), the where of a where of them (4), an Int8 tile with
  an Int64 element (4) and with a UInt8 element (4), a Float16 tile with
  a Float32 element (2) and a Float32 tile with a Float64 element (2); 2
  more are of an 8-bit float tile with a Float32 element (0.3 where eager
  rounds to 0.3125), and 4 of an 8-bit float where do not compile. 84
  are eager's, and 10 have no eager value (eager raises). On a B200 the
  same 22 are not eager's (and one sum of Float32 values, whose adds a
  device orders otherwise than eager).
  Pallas, in its interpreter flavour with 32-bit readers: 6 cells are not
  eager's (a UInt8 element beside an Int8 tile, 4; a Float32 element
  beside a Float16 tile, 2), 74 are, 8 have no eager value and 32 are
  refused (a 64-bit tensor).
  Metal writes the arms as they are in the 60 cells it renders (60 are
  refused); its code was not run, and neither was FlyDSL's.
- Since: on `main` when the entry was added (reproduced at 1b187725a).
- Why deferred: the fix is a conversion of each arm to the where's dtype
  in `codegen_where`, and it is right only with two proofs that the
  lowering does not have. Of the arms: a conversion by the traced dtype is
  eager's only where the generated code holds the arm in that dtype, and
  it does not for a tile's index, which is traced with the kernel's index
  dtype and held in at least 32 bits
  (`tile-index-traced-narrower-than-widened-root`), or for an integer
  element with a symbolic integer, which is held in Int64
  (`integer-element-with-a-symbolic-int-computed-in-int64`): the
  conversion wraps a coordinate of 32768 under a UInt8 index dtype, which
  is Python's today. Of the readers: a converted where is narrower than
  the device language's promotion made it, and a reader that still
  selects by that promotion gets another result. With
  `inner = torch.where(c1[t], a[t], b[0])` of an Int8 tile and an Int64
  element, `torch.where(c2[t], inner, u[t] + 0)` with a UInt8 `u` stores
  eager's -3 today, in Int64; with the inner where converted to its Int8
  and the outer one left alone (its second arm is an operation's result,
  of which the lowering does not know what the code holds) it stores 253.
  A conversion of the wheres whose two arms are loads was measured: it
  makes the 20 cells above eager's on Triton and the 6 on Pallas, changes
  the where line of 64 of the 120 cells on each, and turns that outer
  where from right to wrong, in the interpreter and on a B200. Closing
  both sides is a pass over what the code holds for every operand and
  what every reader of a where assumes, on each backend, with tables and
  device runs of its own.
- Pinned by: `test/test_where_device_promotion.py`, in Triton's CPU
  interpreter:
  `test_an_int8_arm_beside_a_uint8_arm_is_selected_as_a_uint8`,
  `test_an_int64_element_beside_an_int8_tile_is_not_wrapped` and
  `test_a_float32_element_beside_a_float16_tile_is_not_rounded` hold
  today's values beside eager's;
  `test_a_where_of_a_wider_where_and_a_uint8_is_eagers` holds the reader
  of "Why deferred", which is eager's today.

## dynamic-size-of-zero-declared-positive

- Area: device code that reads a tensor's size or stride with
  `static_shapes=False`, every backend: the decisions that the trace or
  the printer takes from the symbol's sympy assumptions.
- What is wrong: PyTorch's `ShapeEnv` declares a size and a stride
  `positive`, and without static shapes Helion keeps a size or a stride of
  0 symbolic (its range starts at 0; `specialize_zero_one` follows
  `static_shapes`), so that one bound kernel serves 0, 1 and larger sizes.
  sympy decides an expression or a relation of such a symbol from the
  declaration, and the code holds the decision:

  ```python
  for i in hl.grid(out.size(0)):
      out[i] = max(x.size(0), 1)
  ```

  stores `x.size(0)` itself: `Max(s, 1)` is `s` for a positive `s`.
  Bound with an `x` of 4 elements and called with an empty one, it stores
  0 where Python stores 1, in Triton's code on Triton's CPU interpreter
  and in CuTe's code on a CPU model of its threads (measured at
  a5e5b3a09); a kernel bound at a first call with 0 elements has the same
  code. The other forms of device code that read the declaration, each
  wrong at a size or stride of 0 and right at every other:
  - an extremum that sympy decides: `max(x.size(0) - 1, 0)` is
    `x.size(0) - 1`, `min(x.size(0), 1)` is 1 and `max(1 - x.size(0), 0)`
    is 0;
  - a comparison: `if x.size(0) > 0:`, `>= 1` and `== 0` are decided while
    the code is written (Triton's code tests `True` or `False`), so one
    branch is taken at every size;
  - a remainder: `(x.size(0) - 1) % 3`, and `(x.stride(0) - 1) % 3` of an
    expanded tensor, print as `%` (the numerator is nonnegative for a
    positive size), whose integer remainder truncates in Triton's code and
    in CuTe's (`helion/_compiler/cute/integer_helpers.py`).

  Where sympy folds an extremum, by the declaration, to a number other
  than the extremum of its operands as the trace has them at 0 elements,
  a binding at a first call with 0 elements fails in the trace instead
  (`int(sym)=1 != hint=0`; 0 and 1 for the `max`): `min(x.size(0), 1)`,
  `max(1 - x.size(0), 0)`, and `min(max(x.size(0), 1), 1)`, whose inner
  `max` is the size, 0 there, though its 1 is right. `min(x.size(0), 0)`
  folds to 0, which is right at every size, and binds.
  `dynamic-shapes-empty-input-reshape-fails-to-bind` is the same
  declaration read by PyTorch's reshape.
- Since: on `main` when the entry was added.
- Why deferred: the cause is the declaration, and every consumer of it
  reads it. A fix at the cause either creates the sizes and strides that
  can be 0 as nonnegative symbols, which changes what sympy decides and
  can change the code of any kernel without static shapes on every
  backend, or keys a size of 0 apart and makes it static, which changes
  the dispatch of every such kernel and which calls share a binding;
  either takes a census and timings of its own. A fix of one consumer
  changes the code of kernels that are right at every size but 0, and
  needs the same. One was measured: an extremum of such a size kept
  unfolded (in `compute_symbolic_min_max`), on the CPU as above, makes two
  kernels that are right at every nonzero size worse. `out[i] = 3 **
  min(x.size(0), 1)`, which stores 3 at a5e5b3a09, is refused on Triton
  and on CuTe, which lower a scalar integer power to an exponent that is
  no number only for a power-of-two base (`helion/_compiler/integer_power.py`);
  `out[i] = min(65536 * x.size(0), 1)` into an Int32 `out` stores 0 for 1
  at a size of 65536 on Triton, which computes the product in the size
  argument's Int32 (`int-argument-typed-by-its-value-on-triton`).
- Pinned by: none.

## triton-float-tunable-read-as-fp32-beside-fp64

- Area: Triton backend, a float constant of the config (a tunable that
  `hl.register_tunable` registers, before the device loop or in it, or a
  float that the host or the device loop computes from one) as the
  operand of an operation with an fp64 tensor: `*`, `+`, `-`, `/`,
  `torch.fmod`, a bound of `torch.clamp`; and such a float outside
  float32's normal numbers with an fp32 tensor, where the device loop
  binds it to a name.
- What is wrong: the kernel computes with the constant rounded to fp32,
  where eager computes with the double.

  ```python
  e = hl.register_tunable("e", EnumFragment((0.1, 2.5)))
  for tile in hl.tile(x.size(0)):
      out[tile] = x[tile] * e                 # x is fp64
  ```

  With `e` of 0.1 the kernel multiplies by 0.10000000149011612: -7.0
  gives -0.7000000104308128, where eager has -0.7000000000000001. The
  generated code converts the operand to the tensor's dtype with
  `tl.cast` (`GenerateASTFromInductor.to_dtype`,
  `helion/_compiler/inductor_lowering.py`: the conversion that Inductor
  asks for):

  ```python
  def _helion_k(x, out, e: tl.constexpr):
      ...
      v_0 = tl.cast(e, tl.float64)
      v_1 = load * v_0
  ```

  `e` is the Python float there. Triton's `tl.cast` makes a tensor of
  its operand before it converts, and types a Python float within
  float32's range as float32 (`to_tensor_type`,
  `triton/language/semantic.py`). A tunable that the device loop
  registers is the same (`v_0 = 0.1`, `v_1 = tl.cast(v_0, tl.float64)`).
  The double is in the kernel: a fill and a select of the same constant
  are written `tl.full([...], e, tl.float64)` and are eager's, and so is
  a literal operand (`x[tile] * 0.1` is `tl.full([], 0.1, tl.float64)`).

  A float that the device loop computes from a tunable of the host
  (`f = e * 2.0` in the loop) is worse. The host computes it, the kernel
  takes it as a `tl.constexpr` parameter and copies it to a name of its
  own (`host_float_0 = host_float`), and Triton makes a float32 tensor
  of a Python float that is assigned to a name: every reader of the copy
  has float32's number, a fill and a select too.

  The same typing goes the other way for a float outside float32's
  normal numbers, which Triton types float64: bound to a name in the
  kernel (`v_0 = 1e-40`), it makes an operation with an fp32 tensor a
  float64 one. `x[tile] * e` with a tunable of 1e-40 in the device loop
  is the product with the double, rounded to fp32, where eager
  multiplies by float32's subnormal.

  This is another path than `float-arguments-read-as-fp32`. A float
  argument is float32 when it reaches the kernel, because the launch
  passes it so; this constant is a double in the kernel and is narrowed
  by the kernel's own text. The statement is the same for both
  (`tl.cast(s, tl.float64)` for an argument `s`).

  Measured in Triton's CPU interpreter against torch, each kernel bound
  as a CUDA kernel on the CPU, 64 fp64 values, twelve readers of the
  scalar: `x * e`, `x + e`, `e - x`, `x / e`, `e / x`,
  `torch.fmod(x, e)`, `torch.clamp(x, min=e)`, a select, a fill, a fill
  under `torch.maximum`, a comparison and `masked_fill`. With 0.1 from a
  tunable before the loop, from one in the loop, from `f = e * 2.0`
  ahead of the loop, and from that statement in the loop with the
  tunable in the loop, the first seven are computed with float32's
  number; the select, the two fills and `masked_fill` hold the double
  and are eager's, and the comparison reads float32's number, which none
  of the 64 values tells from the double. With `f = e * 2.0` in the loop
  and the tunable ahead of it, eleven are computed with float32's number
  and the comparison shows none again. With 0.5, which float32 holds,
  and with 1e-40, which is below float32's normal numbers and which
  Triton types float64, the twelve are eager's from every source. At
  fp32, 0.1 and 0.5 are eager's in all of them. With 1e-40 at fp32 (its
  `torch.fmod` did not run in the interpreter) the other eleven are
  eager's where the operation reads the `tl.constexpr` parameter itself;
  where the kernel binds the number to a name (the tunable of the loop,
  the copy of a host value) `x * e`, `x / e` and `e / x` are not (54, 1
  and 9 of the 64 elements with the tunable in the loop). The CuTe
  backend writes `cutlass.Float64(e)` for the constant beside an fp64
  tensor and is eager's (its generated code in the thread model on the
  CPU, 64 values). Not run on a device. Not measured: 16-bit tensors,
  Metal.
- Since: on `main` when this entry was added (reproduced at 1b187725a).
- Why deferred: a fix writes a number of the kernel as a constant of the
  tensor's dtype where the conversion is written
  (`tl.full([], e, tl.float64)`), and for that the reader has to know
  where its operand comes from. `to_dtype` is given the operand's text
  and the dtype that Inductor converts from, and both are the same for
  a float of the config, a float argument of the kernel and an fp32
  tensor operand: a name, float32. `tl.full([], x, tl.float64)` cannot
  be written for every float operand: it is right for a number and for
  a value without a dim, and Triton refuses it for a tensor with one
  ("only accepts size-1 tensor"). The kernel's text tells a number in
  two cases, a `tl.constexpr` parameter and a name that the open block
  binds to a literal. It does not for the copy of a host value, which is
  a float32 tensor from its assignment on, in fills too, and whose name
  a loop that carries it binds again: whether a copy still holds the
  config's number is a question to the graph that the kernel is
  generated from, not to its text, and every reader of a scalar would
  have to ask it. That is a change to how scalars of the config reach
  every Triton kernel, to be judged with a census of the generated code
  and a device run of its own.
- Pinned by: `test/test_triton_float_tunable_fp64.py`
  (`test_a_float_tunable_times_a_float64_tensor_is_float32s_number`)
  holds, in Triton's CPU interpreter, that the product is with float32's
  0.1 and that the fill of the same kernel is the double.

## round-to-decimals-multiplies-by-a-reciprocal

- Area: `torch.round(x, decimals=d)` of a float tensor in device code.
  Measured on Triton and CuTe; the decomposition is Inductor's, in the
  table that every backend traces with.
- What is wrong: the kernel computes `round(x * 10**d) * (1.0 / 10**d)`,
  Inductor's decomposition of `aten.round.decimals`
  (`torch/_inductor/decomposition.py`, `round_dec`), with both scales
  Python floats. Eager's kernel converts the scale `10**|d|` to the
  tensor's dtype and divides by it where the decomposition multiplies by a
  reciprocal: `nearbyint(x * scale) / scale`, and
  `nearbyint(x / scale) * scale` for a negative `d`
  (`UnaryFractionKernels.cu`).

  ```python
  for tile in hl.tile(x.size(0)):
      out[tile] = torch.round(x[tile], decimals=2)
  ```

  Measured on a B200 against eager on the device, on `main` and at this
  entry's commit alike, 1,024 values a cell (ties at each scale, numbers
  between -10 and 10, magnitudes from 1e-6 to 1e6, random numbers, the
  zeros, the infinities, a NaN), four float dtypes by nine values of `d`
  (0, 1, 2, 3, 5, 8, -1, -2, -5). Triton and CuTe have the same count in
  every cell, and 18 of the 36 cells are wrong:
  - The reciprocal rounds another way, and elements are one unit in the
    last place off. float32: 118 (`d` = 1), 253 (2), 512 (3), 308 (5) and
    61 (8) of 1,024. float64: 300, 130, 126, 536 and 131 for the same
    `d`, 2 for -1 and 35 for -5. bfloat16: 321 for 5 (up to three units),
    247 for 8 (up to two) and 2 for -5.
  - The scale does not fit the dtype: float16 with `d` = 5, 8 or -5. The
    scale is an infinity in float16, so eager's result is a NaN in all
    1,024 elements; the kernel's is a NaN in one, the NaN of the input.
  - Right in every element: `d` = 0 and -2 in all four dtypes; 1, 2, 3 and
    -1 in float16 and bfloat16; -1 and -5 in float32.

  Eager on the CPU rounds a 16-bit tensor in float32
  (`UnaryOpsKernel.cpp`): for float16 with these three `d` it gives a
  number for a number, where eager on a device gives a NaN. The counts
  above are against the device. The in-place method
  `x.round_(decimals=d)` does not compile (it is refused by name), so it
  does not reach this.
- Since: on `main` when this entry was added.
- Why deferred: the fix is a decomposition of Helion's own for
  `aten.round.decimals` that divides by the scale in the tensor's dtype. It
  changes the results of kernels that compile today, in a lowering that
  the commit which found this does not touch (it lowers in-place methods,
  and leaves this one refused): half of the cells above get other values.
  For a 16-bit tensor, whose arithmetic the kernels do in float32, it has
  to build what eager computes on a device (a scale rounded to the 16-bit
  dtype, an infinity for five decimals), which is not what eager computes
  on the CPU. Judging it takes device measurements over dtypes and
  decimals on every backend.
- Pinned by: none for the function. `test/test_in_place_methods.py`
  (`test_rounding_to_decimals_in_place_is_refused`) holds that the in-place
  method is not given this form.

## negation-of-positive-zero-is-positive-zero-under-triton-3-7

- Area: the negation of a float tile (`torch.neg`, `-x`, `Tensor.neg`,
  `torch.negative`, and the in-place `neg_` and `negative_`) on the
  Triton backend under Triton 3.7.
- What is wrong: eager's negation of +0.0 is -0.0, and the kernel's is
  +0.0. Triton 3.7 writes the unary minus of a value of any type as the
  type's zero less the value (`minus` in `triton/language/semantic.py`:
  `self.sub(_0, input, True)`), and 0.0 - 0.0 is +0.0. Triton 3.8 and
  3.9 negate a float (`create_fneg`). With `x` of float32 elements of
  +0.0,

  ```python
  for tile in hl.tile(x.size(0)):
      out[tile] = torch.neg(x[tile])
  ```

  stores +0.0 for eager's -0.0 on a B200 under Triton 3.7.1 with
  PyTorch 2.13.0. So do `-x[tile]`, `x[tile].neg()`,
  `torch.negative(x[tile])` and the negation of a computed zero
  (`torch.neg(x[tile] * 2)`), and a float16, bfloat16 and float64 `x`:
  20 of 20 cells; `1 / torch.neg(x[tile])` is +inf for eager's -inf in
  the four dtypes. The in-place `a.neg_()` and `a.negative_()` of a
  tile `a` are lowered as `torch.neg` and store +0.0 as well (8 of 8
  cells). A value that is not +0.0 is negated as eager negates it
  (1,000 float32 and 1,000 float16 values, a NaN and an infinity among
  them). Under Triton 3.8.0 with PyTorch 2.14.1 and under Triton 3.9.0
  every cell is eager's.
- Since: on `main` when this entry was added; reproduced at `1b187725a`
  on a B200 under Triton 3.7.1 for the four functional forms, the
  reciprocal and the computed zero (the two methods do not compile
  there).
- Why deferred: the fix is a negation of a float that flips the sign
  bit, in place of the unary minus that the generated code has for
  every float negation: it changes the text of every Triton kernel
  with one, so judging it takes comparisons of the generated PTX and of
  timing of its own, under each Triton.
- Pinned by: none. `test/test_misc.py`,
  `test_unary_in_place_methods_match_eager`, holds `neg_` of a zero to
  the sign that `torch.neg` gives under the installed Triton.

## triton-function-of-a-constant-fill-is-the-compilers

- Area: Triton backend, a libdevice function whose operand is a number
  that the kernel writes: a fill (`torch.full_like(v, 5.3)`), which the
  generated code holds as a constant (`tl.full([...], 5.3, tl.float32)`).
  The compiler computes the function of such a constant itself. A tensor
  operand is the device's and is not affected. The CuTe side of the same
  family is `cute-operations-of-numbers-alone-are-pythons`, form 1.
- What is wrong: the number is another one than eager's, by one unit in
  the last place, for `torch.rsqrt` and `torch.exp` of some fp32 numbers.
  The compiler's value is the nearest fp32 of the function; eager's is
  the device's `rsqrt` or `exp`, which is a unit off for these.

  ```python
  for tile in hl.tile(x.size(0)):
      v = x[tile]
      out[tile] = torch.rsqrt(torch.full_like(v, 5.3))
  ```

  stores 0.4343722462654114 where eager has 0.434372216463089 (the text
  is `libdevice.rsqrt(tl.full([...], 5.3, tl.float32))`), and
  `torch.exp` of a fill of 0.7 stores 2.0137526988983154 for eager's
  2.0137529373168945. With a tensor operand that holds the same number
  (`torch.rsqrt(v * 5.3)` for a tile of ones) both are eager's. Measured
  on a B200 against CUDA eager, on `main` and at this entry's commit
  alike: 35 one-operand float functions of an fp32 and of an fp64 fill
  of 5.3 and of 0.7, 140 kernels (on `main` the two fp64 `torch.sqrt`
  do not compile). Six differ from eager; these two are the ones whose
  tensor operand does not; the other four differ with a tensor operand
  as well and are not a matter of the constant. The other spellings
  have the same value where they compile: `fill.rsqrt()`,
  `fill ** -0.5`, `torch.pow(fill, -0.5)` and the in-place
  `fill.rsqrt_()`, `fill.pow_(-0.5)` and `fill.exp_()`. Not measured:
  other numbers than 5.3 and 0.7, 16-bit fills, and functions of more
  than one operand.
- Since: on `main` when this entry was added, for `torch.rsqrt` and
  `torch.exp` of a fill.
- Why deferred: a fix keeps the constant from the compiler: the fill of a
  kernel that applies a function to it would be a value of the launch (an
  argument or a load) in place of `tl.full` of a literal. That changes
  the generated code of every Triton kernel with a function of a fill,
  kernels that work today, in the printing of fills and constants, which
  the commit that found this does not touch (it lowers in-place methods
  as their functional forms). The value that the compiler computes is the
  correctly rounded one, so the change would trade it for the device's.
  Judging it takes a census of the kernels whose text changes and device
  measurements of their values and timing.
- Pinned by: none.

## written-negative-zero-is-positive-zero-under-triton-3-7-and-3-8

- Area: a `-0.0` that a kernel writes as the value of a store, of a fill
  (`hl.full`, `torch.full_like`, `Tensor.new_full`) or as the number of
  a `torch.where` or a `masked_fill`, on the Triton backend under
  Triton 3.7 and 3.8.
- What is wrong: eager stores -0.0 and the kernel stores +0.0. Triton
  3.7 and 3.8 build a constant that equals 0 as the null value of its
  type (`scalar_constant` in `triton/language/semantic.py`), and -0.0
  equals 0; Triton 3.9 does so for an integer type only, and is right.
  With `x` and `out` of one float dtype and a float32 `w`, each of

  ```python
  out[tile] = -0.0
  out[tile] = hl.full([tile], -0.0, dtype=out.dtype)
  out[tile] = torch.full_like(x[tile], -0.0)
  out[tile] = x[tile].new_full(x[tile].size(), -0.0)
  out[tile] = torch.where(w[tile] > 0, -0.0, x[tile])
  out[tile] = torch.where(w[tile] > 0, x[tile], -0.0)
  out[tile] = x[tile].masked_fill(w[tile] > 0, -0.0)
  ```

  stores +0.0 where eager stores -0.0 on a B200 under Triton 3.8.0 and
  under 3.7.1: for float16, bfloat16, float32 and float64 in all seven
  (28 cells), and for `float8_e4m3fn` and `float8_e5m2` in the first to
  the sixth (12 cells; the seventh was not measured for them). 40 of
  the 56 cells measured are wrong; under Triton 3.9.0 none is. The
  other 16 are arithmetic with the number in the four dtypes
  (`x[tile] * -0.0`, `torch.copysign(x[tile], -0.0)`,
  `torch.clamp(x[tile], max=-0.0)`, `(x[tile] - x[tile]) + -0.0`),
  whose constant is written by its bits and is -0.0. So is a number
  that is no zero and that an fp8 dtype rounds to -0.0, stored into a
  tensor of that dtype (`out[tile] = -1e-100`): the store writes the
  dtype's value by its bits, and only the number that is a zero as it
  is written.
- Since: on `main` when this entry was added; reproduced at `1b187725a`
  on a B200 under Triton 3.8.0 and 3.7.1, in the same 40 cells.
- Why deferred: the fix is known, the constant written by its bits as
  the arithmetic's is, and it is not taken alone. A kernel's sum of
  lanes that all hold -0.0 is -0.0 where eager's is +0.0, under every
  Triton (`sum-of-negative-zeros-is-negative-zero`), and under Triton
  3.7 and 3.8 the +0.0 of these writers hides that: with the fix a sum
  or a mean over a tile that such a -0.0 fills turns from eager's +0.0
  to -0.0 there, which is what Triton 3.9 computes on `main`. Measured
  with the fix on a B200, float32, float16 and float64, a tile that its
  block holds whole and one of three elements in a block of four: 27 of
  36 cells turn (the sums of `torch.full_like`, `hl.full` and
  `new_full` and the mean of `torch.full_like`, 24; the sum of a
  `torch.where` whose every lane takes the number, whole, 3). The store
  into an fp8 tensor alike: with its -0.0 written by its bits, the sum
  and the mean of a whole tile that the kernel then loads from that
  tensor, converted to float32, turn in 8 of 8 cells (the sum, stored
  and under `torch.signbit`, and the mean; both dtypes). The sum's own
  fix comes first, and it is in the lowering of every float sum: it
  alters the generated code of every kernel with one, so judging it
  takes comparisons of the generated PTX and of timing of its own.
- Pinned by: `test/test_triton_narrow_floats.py`,
  `test_a_float_written_for_an_fp8_tensor_is_rounded_once` (the text of
  the store into an fp8 tensor); none for the other writers.

## integer-number-stored-into-an-fp8-tensor

- Area: an integer stored into a `float8_e4m3fn` or `float8_e5m2` tensor
  that is an int argument of the kernel, on the Triton backend, or that
  is written in the kernel and lies past the dtype's largest finite
  value (448 and 57344), on the Triton and the CuTe backend; and a
  float past that value, written or a float argument, on the Triton
  backend. On the Triton backend also the fill of such a tensor
  (`hl.full`, `torch.full_like`, the value beside the tensor in
  `torch.where`) with an int argument, with a float argument or a
  rounding of one past that value, and `hl.full` with an element of a
  float16, bfloat16 or float32 tensor past it.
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
  as it refuses the integer: on a B200, 60000.0, 1e9 and an infinity
  are 448.0 in `float8_e4m3fn`, which has no infinity, and in
  `float8_e5m2` 60000.0 is 57344.0 and 1e9 an infinity (a float number
  stored there is an infinity from 61440 on, as a converted element
  is).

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
  refusals).

## sum-of-negative-zeros-is-negative-zero

- Area: `torch.sum`, `Tensor.sum(dim)` and the mean of a float tile whose
  lanes all hold -0.0 and that its block holds whole, on the Triton
  backend; on the Pallas backend the sum and the mean of such a fill of
  -0.0.
- What is wrong: eager's sum of elements that are all -0.0 is +0.0. A
  kernel's is -0.0 where every lane that the reduction reads holds
  -0.0. With `x` of four float32 elements of -0.0,

  ```python
  for tile in hl.tile(x.size(0), block_size=4):
      out[tile] = x[tile].sum()
  ```

  stores -0.0 for eager's +0.0 on a B200, under Triton 3.9.0, 3.8.0 and
  3.7.1. With `x` of three elements under the same block size the
  result is +0.0: the lane past the tile's extent is loaded as +0.0, so
  the sign depends on whether the block size divides the extent.

  Measured there with `x` of -0.0 and a positive `w`, for float32,
  float16 and float64, a tile of four elements (whole) and one of three
  (padded) in a block of four:

  ```python
  x[tile].sum()
  torch.where(w[tile] > 0, -0.0, x[tile]).sum()
  torch.full_like(x[tile], -0.0).sum()
  hl.full([tile], -0.0, dtype=x.dtype).sum()
  x[tile].new_full(x[tile].size(), -0.0).sum()
  torch.full_like(x[tile], -0.0).mean()
  ```

  Under Triton 3.9.0, 18 of the 36 cells are -0.0 for eager's +0.0: the
  six forms for the whole tile. For three elements all six are +0.0. A
  fill of -0.0 follows the loaded tile in that since "[triton] Fill an
  fp8 tile with the value that eager converts the number to": until
  then it gave -0.0 with either extent, since the mask analysis took
  -0.0 for the sum's identity and dropped the mask of the lane past
  the extent, which holds -0.0 as well; it keeps that mask now. With
  `x` of `float8_e4m3fn` or `float8_e5m2` and the tile converted to
  float32 ahead of the reduction, 12 of 24 cells alike. Under Triton
  3.8.0 and 3.7.1 a written -0.0 is +0.0
  (`written-negative-zero-is-positive-zero-under-triton-3-7-and-3-8`),
  which hides the sign in the five forms with the number: there the
  loaded whole tile alone is -0.0 (3 of the 36 cells and 2 of the 24).

  A fill of an fp8 tile with a number that the dtype rounds to -0.0 and
  float32 does not (-1e-9) is refused by name under Triton and does not
  reach this; one that float32 rounds to -0.0 too (-1e-100) compiles as
  it did, holds -0.0 under every Triton and reaches this for the whole
  tile, as it did.

  A tile that a kernel loads from a tensor into which it has stored a
  number is a loaded tile. With `buf` of an fp8 dtype and
  `buf[tile] = -1e-9`, which the dtype rounds to -0.0,
  `buf[tile].to(torch.float32).sum()` and the mean of a whole tile are
  -0.0 under the three Tritons (4 of 4 cells; +0.0 for three elements),
  and so are they with -1e-100, and with the written -0.0 under Triton
  3.9.0.

  On the Pallas backend in interpret mode, on the CPU, with float32:
  the sum and the mean of a fill of -0.0 (`hl.full`, `torch.full_like`)
  are -0.0 for the whole tile and +0.0 for three elements; the sums of
  the loaded tile and of the `torch.where` are +0.0 with either extent.
  On the CuTe and the Metal backend the sum is
  `cute.arch.warp_reduction_sum` and `helion_red.group_sum` of the
  lanes, with +0.0 in a lane past the extent; neither was run.
- Since: on `main` when this entry was added; reproduced at `1b187725a`
  on a B200 (Triton) and on the CPU (Pallas), where the fill of -0.0
  gives -0.0 for three elements as well, for all but the tile loaded
  after the store of -1e-100. That store does not compile there
  (Triton makes an fp64 constant of a number below 2**-126 and
  converts no fp64 value to an fp8 type); the kernel has this sum since
  the commit that added this entry, which stores the number as eager
  does.
- Why deferred: the fix is in the lowering of the reduction, an add of
  +0.0 behind every float sum or a start value: it changes the
  generated code of every kernel with a float sum that works today, so
  judging it takes comparisons of the generated PTX and timing on a
  quiet machine.
- Pinned by: none for the whole tile. `test/test_masking.py`,
  `test_mask_full_of_negative_zero`, and `test/test_fill_masks.py`,
  `test_a_sum_over_a_fill_of_negative_zero_keeps_its_mask`, hold the
  padded tile's +0.0.

## per-thread-stepped-grid-takes-a-thread-axis

- Area: the per-thread backends' planning of a nested `hl.grid` with a
  number step other than 1 that has automatic threads: CuTe and Metal,
  through `plan_per_thread_loop_strategy`
  (`helion/_compiler/per_thread_planning.py`) and
  `PerThreadNDTileStrategy` (`helion/_compiler/tile_strategy.py`). Static
  and dynamic shapes.
- What is wrong: the block of an `hl.grid` is sized by its step
  (`GridIndexType.allocate`), the stride between two iterations, and both
  the planner (`uses_thread_axis_for`, `tile_loop_thread_count`) and the
  strategy (`_thread_extent_for_axis`) read that size as a number of
  elements to spread over threads. The grid gets a thread axis of the
  step's extent, which its plain loop does not index:

  ```python
  for i in hl.grid(x.size(0)):
      for j in hl.grid(0, 5, 2):
          out[i, j] = x[i, j]
  ```

  CuTe launches `block=(2, 1, 1)` for this kernel, and `(7, 1, 1)` with a
  step of 7: every thread of a block runs the whole loop and stores every
  element. Three more things follow from the axis:

  1. Beside a sibling loop the step shares the sibling's axis. Under a
     root tile, `for j in hl.grid(0, 5, 7)` beside a tile of block 2
     launches `(8, 7, 1)`. A step below zero is an extent of "-2", which
     the launch refuses: `for j in hl.grid(4, -1, -2)` beside that tile
     with `block_sizes=[8, 2]` stops with "launch axis 1 (-2) is sized by
     a kernel argument and the kernel's strategies share no single launch
     shape", where the same kernel with `block_sizes=[1024, 2]` compiles
     and is right.
  2. A tile nested inside the grid lies one launch axis further out.
     With `for a in hl.tile(x.size(0))` around `for j in hl.grid(0, 4,
     2)` around `for u in hl.tile(x.size(2))` and `block_sizes=[8, 16]`
     the strategies' launch shape is (8, 2, 16) and the inner tile's
     index reads the third thread component.
  3. The budget counts the step. For that nest with `block_sizes=[8,
     128]` the planner counts 8 x 2 x 128 threads, over a block's 1,024,
     and gives the inner tile one thread and 128 lanes, where the two
     tiles need 1,024.

  In the kernels that were measured the values are right. CuTe's code of
  118 kernels with such a grid (beside a tile in both orders, under a
  root tile of one thread, under a root grid around a copy, a sum carried
  through memory and an atomic add, around one and two nested tiles, over
  two dims) was bound on the CPU: the 8 descending grids beside a tile
  within the budget are refused, and the other 110 were run on a model of
  CuTe's threads, every tensor a view between guard elements, and
  compared with Python's loops; `thread_block_dims()` and the launch were
  read while the code was made. Metal's code of the same kernels was
  rendered and not evaluated. In a copy the threads of the axis store
  the same value to the same element. A statement that reads what it
  writes (`out[i, j] = out[i, j] + 1`, a sum carried through memory) has
  a `cute.arch.sync_threads()` between its load and its store
  (`add_thread_barriers`, `helion/_compiler/cute/lane_loops/barriers.py`):
  every thread of the axis loads before one stores, all store the same
  value, and on the model the element is incremented once. That is
  measured in 15 more kernels on the same model, an increment under a
  root grid and an increment and a carried sum beside a tile, with steps
  of 2, 7 and -2: the 2 descending grids within the budget are refused,
  and 13 are right, 6 of them with the barrier, at launches of
  (2, 1, 1), (7, 1, 1), (8, 2, 1) and (8, 7, 1). An atomic add in the
  loop is issued by the first thread of the axis. An inline asm that the
  kernel declares impure runs once a thread of the axis
  (`cute-impure-asm-repeats-on-threads-of-an-axis-it-does-not-index`).
  None of these kernels was run on a device.
- Since: on `main` when the entry was added (reproduced at be339aaf5).
- Why deferred: without the axis the blocks around the grid move. A
  strategy that gives such a block an extent of 1 was built and measured
  on those 118 kernels against `main`. On CuTe 8 kernels that compile
  today were refused (a tile inside the grid moved onto the launch's
  third axis with more than its 64 threads, or the nest needed more
  threads than the planner had counted: `block_sizes=[2, 2, 128]`,
  `[8, 8, 64]`, `[4, 32, 32]`), the launch changed in 58 and an index
  read another thread component in 34. The 8 descending grids beside a
  tile compiled, with a writer a thread of the sibling's axis, as a grid
  without a step has there. On Metal 14 kernels that are refused today
  rendered, 6 renders changed, and an index read another `tid` component
  in 20. The planner's three readers and
  `_normalize_collective_sibling_threads` count the same axis and have to
  change with the strategy: another launch layout for every nest with
  such a grid on two backends, to be judged with timings on a device and,
  for Metal, on hardware that this work did not have.
- Pinned by: `test/test_stepped_grid_under_tile.py::test_a_cute_stepped_grid_takes_a_thread_axis_of_its_step`
  holds the launch of two threads under a root grid and the refusal of
  the descending grid beside a tile.

## cute-impure-asm-repeats-on-threads-of-an-axis-it-does-not-index

- Area: compiled kernels, CuTe backend: a statement with
  `hl.inline_asm_elementwise(..., is_pure=False)` that does not index a
  thread axis of the launch on which a block has several threads. The
  axis is a nested tile's, where the statement stands in the outer
  tile's body ahead of that tile or in the body of a nested `hl.grid`
  beside it, with or without a step; or it is the axis that a nested
  grid's number step takes
  (`per-thread-stepped-grid-takes-a-thread-axis`).
- What is wrong: every thread of a block runs every statement of the
  nest, and a tile's mask or an atomic's leader predicate guards single
  accesses (`helion/_compiler/cute/lane_loops/barriers.py`). For a
  statement that does not index an axis this is right where each thread
  of the axis stores the same value, where a barrier stands between a
  load and a store of one element, and where the axis' first thread
  issues an atomic. An inline asm that the kernel declares impure has no
  such guard and runs once a thread of the axis:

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

  With tensors of 32 x 128 and `block_sizes=[32, 2]` the launch is
  `block=(32, 2, 1)`, both threads of the second axis run the grid's
  loop, and the asm runs 8,192 times for the loop's 4,096. Measured on
  the CPU: the code is bound there and run on a model of CuTe's threads
  with the `mov` as a function that returns its operand and counts its
  calls. Not run on a device. On `main` be339aaf5 and at the commit that
  added this entry:

  1. No grid: `out[tile, 0] = ...` with that asm, in the tile's body
     ahead of the nested tile, runs it 64 times for 32, with
     `block_sizes=[32, 2]` and with `[8, 2]`.
  2. A grid beside the tile, the kernel above: 8,192 calls for 4,096
     with a step of 1, and 4,096 for 2,048 with a step of 2.
  3. The step's own axis: `hl.grid(0, 128, 64)` with
     `block_sizes=[8, 2]` launches `block=(8, 64, 1)`, and the asm runs
     4,096 times for 64.

  At the commit that added this entry it is also reached where a grid
  with a number step above 1 has one thread and the nested tile keeps
  its threads: `hl.grid(0, 128, 64)` with `block_sizes=[32, 2]` and
  `num_threads=[32, 2]` launches `block=(32, 2, 1)` and runs the asm 128
  times for 64. On `main` be339aaf5 that grid's block walks its step as
  lanes: 4,032 elements are stored that the loop does not visit, and the
  asm runs 8,192 times.

  The values that these kernels store are Python's: the threads of the
  axis store the same value. A copy, an increment and an atomic add in
  the grid's body beside the tile are right on that model at the commit
  that added this entry (27 kernels: steps of 64, 1 and 2 under the
  three configs above), each atomic issued once.
- Since: on `main` when the entry was added (reproduced at be339aaf5).
- Why deferred: the fix is one owner for such a statement on every axis
  that it does not index, and that is no guard in one place. The asm's
  value is read by the statements behind it, which every thread runs:
  with the asm on the axis' first thread alone the other threads have no
  value to store, so the store and each statement between the two need
  the same owner, and no barrier may come to stand where a thread can
  skip it (`add_thread_barriers` places the barriers of a nest in which
  every thread runs every statement list). That changes the generated
  code of the kernels with a statement outside a nested tile, whose
  stores, sums and atomics are right today, and takes a table over the
  statement kinds and timings on a device. Refusing the statement where
  a block has several threads on such an axis is a new refusal of
  kernels that compile on `main` (forms 1 to 3), with a table of its own
  over the places where a statement can stand and the launch shapes.
  For the step's own axis the owner is the launch without that axis,
  which `per-thread-stepped-grid-takes-a-thread-axis` measures.
- Pinned by: none.

## cute-conversions-of-fp8-tensors

- Area: an integer, float16, bfloat16 or float32 tensor converted to
  `float8_e5m2` on the CuTe backend, with `x.to(dtype)` or by a store
  into a tensor of the dtype; and a scan of `float8_e4m3fn` elements
  there.
- What is wrong: in `for tile in hl.tile(out.size(0)):`, both
  `out[tile] = x[tile].to(out.dtype)` and `out[tile] = x[tile]`, against
  eager's `x.to(out.dtype)` on a B200:

  1. A value of 61440 or more in magnitude that the kernel loads or
     computes and converts to `float8_e5m2` is 57344, the dtype's
     largest finite value, and so is an infinity that it loads (a
     float32 -inf is -57344.0). Eager rounds such a value to the
     infinity: 61440 is halfway between 57344 and 65536, the value that
     the next exponent would hold. The DSL's conversion is the PTX
     instruction `cvt.rn.satfinite.e5m2x2.f32`, which saturates at the
     largest finite value. From float16, bfloat16 and float32, and from
     int32, int64, uint32 and uint64 where the conversion is the
     pointwise lowering's (`.to`, a store, `hl.full`, a computed
     fragment); of every float16 and bfloat16 value, 258 and 28,706. A
     float64 value has the infinity, which the backend selects beside
     its rounding of a float64 source; so has an integer that a
     register program converts (`out[row, :, :] = x[row, :, :].to(
     torch.float8_e5m2)` in a grid loop), whose conversion has the
     same select, and a number that the kernel writes (`hl.full([tile],
     1000000.0, dtype=torch.float32).to(torch.float8_e5m2)`), which is
     emitted as a constant and converted with that select as well.

  And on a B200:

  2. A scan over `float8_e4m3fn` elements does not compile:
     `hl.associative_scan(larger, x[tile_r, tile_c], dim=0)` with
     `larger(left, right)` returning `torch.where(left.float() >
     right.float(), left, right)` ends in `CompilerDiagnosticError:
     NVVM backend compilation failed` ("missing
     `LLVMTranslationDialectInterface` registration for dialect for op:
     arith.uitofp"). The backend makes the scan's stream of the loaded
     byte with `cutlass.Float8E4M3FN(<byte>)`, an integer-to-float
     conversion of the byte. With `float8_e5m2` elements, which a
     thread loads as values of the dtype, it compiles. A select of
     `float8_e4m3fn` elements, `out[tile] = torch.where(mask[tile],
     x[tile], 0)`, compiles and is eager's into a tensor of the dtype, a
     float32 and an int32 one (0 of 4096 elements differ in each): the
     select bitcasts the loaded byte to the dtype ("[cutedsl] Add
     affine byte-stride coalesced transpose-copy and FP8 vectorized
     packet stores", #5388), and a conversion of its value to another
     dtype takes the value's fp32.

  Right in every value measured: a bool and an integer converted to
  `float8_e4m3fn` (every 8-bit and int16 value; -70000 to 70000, the
  powers of two with their neighbours and the extremes of the wider
  ones), a bool, int8, int16 and uint8 to `float8_e5m2`, float16,
  bfloat16 and float32 to `float8_e4m3fn`, float64 to both dtypes (a
  float64 value is rounded once: the backend rounds it to odd in fp32
  first), every value below 61440 in magnitude from the other dtypes to
  `float8_e5m2`, and every byte of both dtypes
  to every other dtype where eager defines the conversion: a NaN is a
  NaN with other bits, and a `float8_e5m2` value that an int8 or an
  int16 does not hold, for which eager's C cast is not defined, is the
  DSL's (4 and 9 of the 256 elements differ from eager on the device).
  A uint16 tensor is declined by name.
- Since: on `main` when this entry was added: the CuTe backend converts
  to `float8_e5m2` with the same instruction at `9f249f95a`, and its
  scan of `float8_e4m3fn` elements is the same statement there and at
  `0e2971df2`.
- Why deferred: form 1's conversion is written in two places:
  `dtypes.cute_cast_text`, for one value, and the packed store of a
  row's lanes (`vec_utils._store_fp8_vec`, which
  `persistent_branch_vec` places), which converts the lanes with one
  vector truncation, the same saturating instruction, and recognizes
  the scalar conversion by its text, `cutlass.Float8E5M2(<value>)`. A
  select beside the first, the infinity's byte for a value of 61440 or
  more, takes the packet from every kernel that stores `float8_e5m2`
  rows, and the packed store still saturates at 57344: with the select
  in `cute_cast_text` for every source,
  `test/test_cute_fp8_vector_store.py::test_persistent_row_store_is_one_fp8_packet`
  fails for 2, 4, 8 and 16 lanes of `float8_e5m2` (the CuTe CPU lane of
  that module and of the five others whose generated code holds an fp8
  conversion: 221 passed, 4 failed, these four). The fix is the select in
  vector form inside the packet helper and the pass that places it:
  the generated code and the timing of every fp8 packet store, which
  take CuTe device runs of their own.
  Form 2 is the question of `compares-and-float-tests-of-fp8-tensors`,
  whether a `float8_e4m3fn` element is a value of its dtype from the
  load on: a scan retypes the byte where it needs a value (a select and
  a store into the dtype bitcast it), and the loads, stores and packets
  of every `float8_e4m3fn` kernel hold bytes.
- Pinned by: none.

## cute-if-branch-load-slots

- Area: CuTe backend, the `load_eviction_policies` slots of a kernel whose
  device code has an `if` that the config's block sizes decide.
  `ConfigSpec.memory_op_facts` and `DeviceIR.config_memory_op_facts` give
  the slots, and what sets a policy by them reads a false fact: the
  streaming-input and row-stream-retention seeds
  (`_cute_streaming_input_cache_policies` in
  `helion/_compiler/cute/autotune/heuristics/cute.py`,
  `cute_row_stream_retention.py`) and the cache-hint polish of the
  better-benchmark harness, which leaves such kernels' load policies out
  (`polish.bound_hints`).
- What is wrong: the facts number the loads of both branches of an `if`.
  Where the block sizes decide its condition, the CuTe lowering emits the
  live branch alone and numbers its loads without the other branch's, so
  every load behind the `if` has an earlier slot in the code than its fact
  gives it, and a policy set at a fact's slot lands on a later load.

  ```python
  for tile_m, tile_n in hl.tile([m, n]):
      scale = b[tile_n]
      if tile_n.block_size > 64:
          scale = scale + s[tile_n]
      out[tile_m, tile_n] = x[tile_m, tile_n] * scale[None, :] + b[tile_n][None, :]
  ```

  At `block_sizes=[8, 32]` the facts give `b` slot 0, `s` slot 1, `x` slot 2
  and the second `b` slot 3. The generated code has three loads, and
  `load_eviction_policies=["", "", "first", ""]` puts the policy on the
  second load of `b`; `x` loads without one (rendered on the CPU). The
  Triton lowering emits both branches and its slots are the facts'.
- Since: on `main` when this entry was added; the docstrings of
  `memory_op_facts` and `config_memory_op_fact_pairs` name it.
- Why deferred: a fix renumbers the slots, either in the code (the CuTe
  lowering counting the dropped branch's loads) or in the facts (leaving
  them out for a config that drops the branch). Either changes which loads
  the policy lists of existing configs of such kernels reach: their
  generated code and timing change, pinned configs and autotune caches
  among them, and the seeds above have to be measured again on a GPU.
- Pinned by: `test/test_better_benchmark_polish.py`
  (`test_a_pick_that_lowers_an_if_has_no_load_moves`).

## triton-explicit-range-scans-lose-the-logical-lane-domain

- Area: Triton scans over a load indexed by a non-power-of-two
  `hl.arange`, their reductions and indexed memory operations.
- What is wrong: in `for row in hl.grid(x.size(0))`, let
  `cols = hl.arange(5)` and `v = hl.load(x, [row, cols])`. For negative
  inputs, `hl.associative_scan(torch.maximum, v, 0, reverse=True)` folds
  trailing zero lanes into the live suffix. A GB300 comparison with an
  eager suffix maximum found 20 incorrect elements at 4 by 5 and 800 at
  4 by 200. All 1,024 elements at 4 by 256 and all output guards matched.
  For an indexed effect, take one row of zeros and one row of ones, let
  `p = hl.cumprod(v, 0, reverse=True, dtype=torch.int32)`, optionally
  replace `p` with `hl.full([5], 1, torch.int32)` under a runtime flag,
  and call `hl.atomic_add(counts, [row, p], p)` on zeroed two-bin rows.
  The one row performs zero updates on the scan branch and eight on the
  factory branch. Five are due on each. A factory deliberately declared
  with eight lanes does owe eight updates. Replacing its size with
  `v.size(0)` currently produces the same physical eight in the factory's
  graph, even though the eager size of the loaded row is five.
  A reverse BF16 sum over five negative zeros from the same range folds
  positive-zero padding into every live result. The GB300 returned five
  positive zeros per row on main and with correct BF16 word arithmetic.
  The Triton interpreter now agrees with that compiled outcome. Its
  earlier arithmetic on encoded integers happened to leave three of
  the five negative signs intact.
- Since: reproduced on main at `3bf38e354`, and on the same GB300 with
  the BF16 and stack-padding corrections present.
- Why deferred: the scan, its consumers and indexed effects need to share
  a logical lane domain through value and control-flow merges. A single
  fixed mask cannot cover both sides when a runtime branch chooses a
  five-lane scan or an eight-lane factory. The compiler must preserve
  legitimate eight-lane effects, five-lane shape-derived factories, and
  existing correct conditional gathers while distinguishing source-level
  logical sizes from their padded representation. A scan-input identity
  alone can introduce three new updates to the formerly correct zero row.
  The separate factory and atomic-result shape case is described in
  `triton-padded-factory-shapes-reach-indexed-effects`.
- Pinned by: the strict expected failure
  `test/test_padded_range_reduction.py::test_reverse_scans_of_the_range_match_eager`
  covers reverse products feeding reductions.

## triton-padded-factory-shapes-reach-indexed-effects

- Area: logical tensor shapes for Triton indexing, atomics and their consumers.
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
- Why deferred: the indexing and value paths must agree on the original
  logical geometry through PyTorch factory padding, elementwise address
  arithmetic, captures and shape consumers. A local write mask changed
  a correct row minimum from seven to zero and changed a previously
  correct subtraction, even for a true three-element stack used as the
  index or addend. Resolving it requires carrying the logical result
  through ordinary reductions and folded shape queries as well as writes.
  An arbitrary literal-stack CAS on an unproved padded coordinate stays
  on its existing path. Its physical width and inactive address must
  be proved together before exposing another lane to Triton's maskless
  CAS. The independent safety correction covers singleton pointers
  and CAS operands with a proven padded iota, empty allocations, and
  negative inactive offsets. Raw stack load and store admission still
  needs the missing value-domain proof.
- Pinned by: none. Direct effect counts, returned values, physical suffixes
  and their separate eager references were measured on GB300.

## triton-tuple-scan-can-lose-a-later-tile-extent

- Area: reverse Triton tuple scans whose later operand has a tile extent
  but whose first operand exposes only its padded physical width.
- What is wrong: in `hl.tile(5, block_size=8)`, scan
  `(hl.full([5], 2, torch.int32), x[tile] + 2)` in reverse, multiplying
  the first slot and summing the second. With five input ones, the last
  live pair can be `(16, 9)` rather than `(2, 3)`. Two distinct tiles
  over five values likewise produce `(16, 9, 9)` when the two later
  slots are summed. In contrast, scanning factories declared as `[8]`
  and `[tile.block_size]` really has eight values. Its position four must
  give `(16, 12)` for fills two and three and must not be truncated to
  `(2, 3)`.
- Since: the known missing bound and the correct full-width control
  reproduce on GB300 at `cf3ff1757` and with the literal scan
  correction. The 4,096-row two-tile control has identical results on
  those revisions.
- Why deferred: a tile's live extent and its full block size can share
  the same fake symbol. A valid repair must carry the source distinction
  through tuple operands and recognize equivalent bounds from separately
  generated tiles, including their origins and offsets. Borrowing a
  predicate from a later symbol alone changed the previously correct
  eight-value program on GB300.
- Pinned by: `test/test_associative_scan.py::TestAssociativeScan::test_declared_block_size_in_tuple_scan_keeps_its_full_width`
  protects the previously correct eight-lane case.

## triton-separate-inline-sources-can-share-globals

- Area: multiple independent inline Triton source strings in one generated
  module.
- What is wrong: first copy a fragment with `SCALE = tl.constexpr(3)`,
  an `operation(x, SCALE)` that adds its arguments, and an entry that
  returns `operation(x, SCALE)`. Then copy a second fragment with
  `SCALE = tl.constexpr(5)`, a different `operation(x, SCALE)` that
  multiplies, and an entry returning `operation(x, 2) + SCALE`. Running
  the second entry on the first entry's result should give `(x + 3)*2 + 5`.
  Both functions can instead see the second fragment's global bindings.
  For integer inputs 0 through 65,535 the 65,536 results differ on GB300.
- Since: reproducible on main at `cf3ff1757` and with the literal-scan
  correction. Reserving generated scan helper names leaves the source
  fragments' own globals in their original module namespace.
- Why deferred: correctly isolating these fragments must preserve
  definition-time globals and builtins in decorators and defaults, copied
  dependencies, local/closure bindings and assignments that introduce
  names. A global rename that fixes the two fragments changed a working
  builtin default and a Triton decorator in other sources. Isolation of
  independently supplied modules belongs to the inline emitter.
- Pinned by: none. The two 65,536-element programs were compared with the
  independent eager expression and guarded outputs.

## triton-inline-dependencies-can-lose-imports-and-definition-order

- Area: `hl.triton_kernel` source copied into the Triton module.
- What is wrong: a copied `import triton.language as lang` is dropped, so
  `return lang.where(v >= 0, v + 2, v - 3)` cannot resolve `lang`. When
  a fragment defines a helper, assigns `alias = helper`, and uses
  `n=len(alias.arg_names)` in a second helper's default, the assignment
  can run before the first helper is defined.
- Since: both failures reproduce on main at `3bf38e354`, with or without
  a scan. Retaining all assignments after all definitions still evaluates
  the second function's default too early.
- Why deferred: the transitive exporter can put the entry before its
  dependencies and flatten distinct functions under one name. Simply
  copying the imports and rebinding aliases after all functions changes
  `inc(x) - double(x)` into zero when two modules both export a function
  named `transform`. That experiment gave seven wrong results for inputs
  -4 through 3. Restoring dependency identities and definition-time
  evaluation without sharing globals between separate inline calls is
  an independent change to the source emitter. The same boundary applies
  to the documented plain Python function object (FX refuses it on main)
  and a raw source that JIT-wraps an existing constexpr helper. Recovering
  either one in isolation admitted a neighboring same-named inline helper:
  for inputs -32,768 through 32,767 it changed a compile error into 65,535
  or 65,536 wrong integer results, respectively.
- Pinned by: none. The copied module import, late default and same-named
  dependency examples were run against the parent and a separate
  source-emission prototype.

## triton-scalar-view-rank-in-scan-combines

- Area: Triton lowering and debugging of rank-changing temporaries inside
  a custom scan callback.
- What is wrong: use `return (a.unsqueeze(0) * b).squeeze(0)` as the
  reverse-scan combine over three bf16 values. The PyTorch 2.17/Triton
  3.9 CPU debugger sees a scalar, but the emitted operand indexes it
  with `param_0[None, :]` and raises “too many indices for tensor of rank
  0.” Native Triton 3.8 on GB300 can instead reject a `tensor<1xbf16>`
  combine result where `tt.scan` requires a scalar `bf16`.
- Since: the debugger failure and native rejection reproduce on main
  `cf3ff1757` and with the numerical bf16 word operators. The direct
  `hl.join`/ `hl.split` variant also reaches the existing
  `NotAllowedInHelperFunction` check before bf16 arithmetic.
- Why deferred: callback tracing represents slots with a one-element
  fake shape, whereas the native and interpreter scan regions receive
  scalars. Correcting shape-changing operators requires preserving
  true scalar rank through the callback graph and restoring the declared
  rank at its outputs across both code generators. A numeric helper
  cannot repair an invalid index emitted before it runs.
- Pinned by: none. The one-element view rejection was reproduced in the
  Triton 3.9 CPU interpreter and the Triton 3.8 native verifier.

## triton-interpreter-bfloat16-custom-comparison-and-constant

- Area: CPU `TRITON_INTERPRET=1` execution of user-defined scan combines
  with bfloat16 comparisons or ordinary mixed scalar constants.
- What is wrong: scan the bf16 row `[-1, -2, -3]` in reverse with
  `return torch.where(a > b, a, b)`. The interpreter compares the
  unsigned storage words and produces `[-3, -3, -3]` instead of
  `[-1, -2, -3]`. A different callback, `return a + b + 1.0`, on
  three zeros fails at the generated `tl.full([], 1.0, tl.bfloat16)`
  because the Triton 3.8 interpreter builder has no `get_bf16`.
- Since: both forms reproduce with PyTorch 2.14/Triton 3.8 on main
  `cf3ff1757` and with the scalar and array word-arithmetic fixes.
- Why deferred: fixing these throughout custom graphs requires interpreting
  bf16 comparisons with the backend's unordered NaN and signed-zero
  rules, and the separate typed-constant construction and promotion of
  mixed operands on supported interpreter versions. The numerical word
  path for operations receiving two physical bf16 operands handles
  addition and multiplication. The native Triton programs use their
  original comparison and constant handling.
- Pinned by: none. The three-word results and builder exception were
  reproduced in the real CPU interpreter.

## triton-singleton-tail-value-is-not-broadcast-to-every-write

- Area: Triton indexed writes from a partially occupied tile to a
  factory with a larger declared width.
- What is wrong: for `x = [0, 0, 0, 0, 7]`, iterate
  `for tile in hl.tile(5, block_size=4)` and run
  `hl.atomic_add(counts, [hl.full([4], 0, torch.int32)], x[tile] + 1)`.
  The first four lanes contribute four ones. On the second iteration the
  reference broadcasts 8 to four valid positions and the total is 36.
  Compiled Triton instead contributes `[8, 1, 1, 1]`, for 15 total.
  Keeping all four destination lanes preserves the number of writes.
- Since: reproducible on main at `cf3ff1757` and on the same GB300 with the
  literal scan producer correction.
- Why deferred: the source's logical shape can become a singleton on
  one runtime iteration while the address still has its full physical
  width. The write lowering must distinguish that broadcast from an
  ordinary partial tile and distribute the live value, including already
  computed expressions. Truncating the destination would remove updates.
- Pinned by: none. The nonzero five-element example was reproduced on
  GB300 and compared with reference execution.

## triton-saved-reduction-chunk-does-not-slice-a-stack-selector

- Area: Triton reduction rolling over a materialized `torch.stack`.
- What is wrong: in an eight-element tile of fp32 ones, set
  `v = x[tile]+1` and store `torch.stack((v,v,v)).prod(0)`. With
  `reduction_loops=[2]`, SM103a reports ShapeMismatch for the two-row
  rolled operand and full four-row selector.
- Since: main as of `1c9e9cbc7`.
- Why deferred: correcting the dimensions of that saved setting requires
  coordinated slicing or root-local persistence in the reduction roller,
  factories and index expressions. Pinning a whole shared slot can make
  an independent 32768-by-64 row sum exceed Triton's maximum tensor size.
  Changing an operand's dtype or its initial padding cannot slice it.
- Pinned by: none for this saved chunk on this revision.

## generated-kernel-name-can-shadow-a-backend-helper

- Area: generated module names in CuTe, Triton and Gluon.
- What is wrong: the device function is named `_helion_<kernel>`. A backend
  can also import a native helper under that identifier. On current main,
  render `helion._testing.cute_worklist_program.gated.fn` under the
  name `tc_prog`, keeping its original body and binding it with static
  shapes and 32-bit indices to `(*operands(n=512, width=256), "swiglu")`
  on GB300. Its ordinary grouped default both imports the program runtime
  as `_helion_tc_prog` and defines `_helion_tc_prog`. The definition
  replaces the imported module. Its epilogue applies `.lanes_hold` to
  the device function instead of the module that implements it. The
  placed-row helper (`_helion_tc_place`) and Gluon's ring module
  (`_helion_ring`) use the same naming scheme. The tcgen05 prologue and
  host tensor descriptor choose a distinct alias when their names collide.
- Since: the generated program above has both bindings at 797a4f555.
- Why deferred: a general solution needs distinct names for *module
  imports*, *device functions*, and *source parameters* at every emitter.
  Both generating a device function and looking it up in precompile
  workers, materialized-fission children, and backend launch wrappers
  currently reconstruct its name. Changing all private device names
  changes generated modules across backends. Refusing the name whenever
  a backend lists the helper would also refuse kernels that use only
  ordinary pointers. The static grouped AOT helper allowlist does not
  admit the failing worklist-program module.
  Renaming every helper instead requires changing its emitting sites and
  consumers such as `cross_loop_codegen.py`, which recognizes Gluon's
  current helper alias by name. A real ordinary-pointer kernel named
  `tensor_descriptor` still runs with its device name also in the import
  list, so rejecting any duplicate at module assembly is too broad.
- Pinned by: none for the remaining program case. The generated source
  reproducer above shows the collision.

## pytest-faulthandler-dump-crashes-concurrent-linear-examples

- Area: the CuTe GPU test lane on aarch64, CPython 3.12.16+meta,
  pytest 9.2.0, PyTorch 2.17.0.dev20261204+cu132 and a GB300.
- What is wrong: two pytest workers can exit with SIGSEGV while emitting
  a Python thread dump. On the original four-worker run both traces
  stopped partway through printing a frame. The two affected tests can
  also pass on their own. On pristine main, run the four neighboring
  examples together:

  ```sh
  python scripts/run_tests.py --backend cute --lane gpu \
    test/test_examples.py::TestExamples::test_linear_retention \
    test/test_examples.py::TestExamples::test_linear_mamba2_ssd \
    test/test_examples.py::TestExamples::test_linear_delta_rule \
    test/test_examples.py::TestExamples::test_linear_gated_delta_rule \
    -- -n 4 -vv
  ```

  At the standard 120-second diagnostic dump, both delta-rule workers
  crashed and the retention and Mamba examples passed. Both isolated
  reruns passed. Running the same four tests with only the diagnostic
  timer changed (`-o faulthandler_timeout=600` in the pytest arguments)
  passed all four in 2m39s. Their existing assertion checks and
  per-example 600-second failure timeouts remained in effect.
- Since: reproduced on pristine `b1244f4e1`. The runner and the four
  examples are identical in `64b6f8405`.
- Why deferred: isolating the native fault during Python frame dumping
  requires debugging the interpreter and its interaction with the
  runtime. Moving the shared runner's diagnostic timer changes hang
  reporting for all backends. The packet lowering leaves that mechanism
  unchanged.
- Pinned by: the four existing tests above, when run concurrently on the
  affected build. Their isolated numerical checks pass.

## second-holder-reads-the-rebound-value

- Area: code generation for the merge behind a loop or branch (`_phi` in
  `helion/language/_tracing_ops.py`, which makes two values one variable
  with `merge_variable_names`); measured on the Triton and CuTe backends
  at the default config: a loop or branch that rebinds a name of a tensor
  whose value has a second holder.
- What is wrong: the merge behind a loop or branch makes the old and the
  new value of a name that the statement rebinds one variable, which the
  statement writes. A second holder of the old value is that variable too
  wherever nothing gave it one of its own, and reads the statement's
  value afterwards: a helper's result or parameter, a tuple target, a copy
  that is lowered to its operand's variable (`clone`). The sharing has
  the other direction too: where the name that the statement rebinds
  itself holds such a copy of a live value (`last = saved.clone()` ahead
  of a loop that rebinds `last`), the operand `saved` is the statement's
  variable and reads its value afterwards. A plain assignment
  `c = e` ahead of the statement, in the place of the helper in the
  kernel below, gives `c` a variable of its own and is right there on
  both backends. With `def same(value): return value` outside the kernel
  and `x` fp32 of m x n:

  ```python
  for tile in hl.tile(m):
      e = x[tile, 0] + 0.0
      c = same(e)  # or: (c,) = (e,)  or: c = e.clone()
      for j in hl.grid(n):
          e = e * 0
      out[tile, 0] = c
  ```

  `out[:, 0]` is zero in 8 of 8 rows, where reference mode has `x[:, 0]`,
  with each of the three spellings on both backends (generated code at
  the default config, executed on the CPU, Triton in its interpreter and
  CuTe thread by thread through scalar stand-ins for the DSL, on a random
  8 x 6 input). The same 8 rows with `if flag[0] > 0: e = e * 0` in the
  place of the loop where the branch is taken (the helper, the clone),
  and with a `while` loop that runs (the helper). The other direction,
  with `x` fp32 of 8 x 3 x 64 at `block_sizes=[4]`:
  `saved = hl.zeros([rows], dtype=x.dtype)`, `last = saved.clone()`, a
  `while` loop of three steps that binds `last` to
  `x[rows, 1, :].amax(-1)`, then `out[rows] = saved`: `out` holds the
  maximum in 8 of 8 rows where reference mode has zero, on Triton (its
  CPU interpreter) and on CuTe (a B200), and so it does with `detach` in
  the place of `clone`.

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
  is taken, on both backends (generated code at the default config,
  executed on the CPU as above, on a random 8 x 6 input), and `out[:, 1]`
  is right; with `e = e + 1.0` in the place of the update both columns
  are right. A fix takes the decision under "Why deferred" and then knows
  which names hold one tensor, through copies, views, the merges of loops
  and branches and every call.
- Since: on `main` when this entry was added.
- Why deferred: the statement has to take a copy of the value for the
  name it rebinds wherever the value has another holder that is read
  again. That was built, as one change with a rule for a tile's index
  (`tile-index-written-by-a-loop-or-branch`), and that change has not
  landed: the index rule turned results wrong that are right today, in
  four builds. Without that rule the change has not been measured, and it
  is no local correction: it gives a variable to copies that are names
  today, so it alters the generated code of kernels that are right today
  (23 of 2472 generated programs that are right on every path took a
  copy, with the same results). Where an update in place may reach the
  value, the statement has to be left as it is: in eager mode a second
  name of a tensor sees an update in place of it. Whether a kernel means
  that aliasing or the copy of the value that an assignment `c = e`
  makes today is a decision about the language; that decision is the
  user's and has not been taken. And a
  copy where nothing is updated in place is not safe as it stands
  either: in a `while` loop whose body hands one name of a value what
  another name of it holds (`e, c = c, new`), that copy turned 152 of
  3808 results wrong that are right today (a generated family of 816
  programs), so such loops have to be told apart as well. Judging the
  change takes the test lanes and the code censuses of its own.
- Pinned by: none.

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
  (generated code at the default config, executed on the CPU as in the
  entry above, on a random 8 x 6 input), and the same 7 rows with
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

- Area: dead-code elimination of generated device code
  (`DeviceFunction.dead_code_elimination` in
  `helion/_compiler/device_function.py`, which asks
  `dead_assignment_elimination` of `helion/_compiler/ast_read_writes.py`
  about names); the Triton and CuTe backends with `reduction_loops` set,
  and CuTe at its default config for an argmax.
- What is wrong: a `while` loop that binds the variable it carries
  directly to a reduction loses that binding, and the name holds behind
  the loop what it held ahead of it. The reduction's result has a name of
  its own until the final rename merges it with the carried name; the
  elimination runs ahead of that rename, finds no read of the result's
  name and deletes the statement that computes it. With `x` fp32 of
  8 x 3 x 64 and `out` of 8 rows:

  ```python
  for rows in hl.tile(x.shape[0]):
      last = hl.zeros([rows], dtype=x.dtype)
      steps = hl.full([], 0, dtype=torch.int32)
      while steps < 3:
          last = x[rows, 1, :].amax(-1)
          steps = steps + 1
      out[rows] = last
  ```

  At `block_sizes=[4]`, `reduction_loops=[16]` `out` differs from
  reference mode in 8 of 8 rows, and so it does with `.sum(-1)` and with
  `torch.argmax(x[rows, 1, :], dim=-1)` (an int64 `last`), on Triton
  (generated code in its CPU interpreter) and on CuTe (a B200). With
  `reduction_loops` unset all three are right on Triton, and amax and sum
  on CuTe; CuTe's argmax is wrong in 8 of 8 rows at its default config as
  well.
- Since: on `main` when this entry was added.
- Why deferred: the fix is to count the reads of a variable in that
  elimination, not of a name: a name is read when any name of its rename
  group is. It was built, with the fix of
  `rolled-reduction-bound-by-a-for-loop-or-a-branch`, and withdrawn after
  three review rounds. With it a second holder of the value that the loop
  rebinds (`second-holder-reads-the-rebound-value`) reads the loop's
  result where it keeps the old value today, so results that are right on
  `main` turned wrong. A guard that kept `main`'s elimination in kernels
  with such a holder was found incomplete in each of the two rounds that
  followed it: by where the holder is read (inside the loop's own body)
  and by what the old value is (an element of an op with two results),
  then by direction (the rebound value is itself a copy of a live value,
  `last = saved.clone()`). The variable of
  a rebound value can be shared with values computed from it and with
  values it is computed from, and a guard has to ask in both directions,
  through every lowering that returns its operand's variable. So the fix
  needs the second-holder gap closed first, or a guard that is shown
  complete over both directions.
- Pinned by: none.

## rolled-reduction-bound-by-a-for-loop-or-a-branch

- Area: the reduction roller (`ReductionRoller` in
  `helion/_compiler/roll_reduction.py`) and the owner of a nested graph
  (`control_flow_parent_entries` in `helion/_compiler/device_ir.py`);
  the Triton and CuTe backends with `reduction_loops` set, and CuTe at
  every config for the `for` loop.
- What is wrong: a reduction that a `for` loop or a branch binds directly
  to the variable it carries is rolled with its sweep around the
  statement. With `x` fp32 of 8 x 3 x 64, `out` of 8 rows and an int
  argument `take` that is 1:

  ```python
  for rows in hl.tile(x.shape[0]):
      last = hl.zeros([rows], dtype=x.dtype)
      for step in hl.grid(x.shape[1]):
          last = x[rows, step, :].amax(-1)
      out[rows] = last
  ```

  On Triton at `block_sizes=[4]`, `reduction_loops=[16]` the sweep
  encloses the `step` loop, so `last` is combined over all steps where
  the loop leaves the last step's maximum: `out` differs from reference
  mode in 8 of 8 rows (generated code in Triton's CPU interpreter); with
  `reduction_loops` unset it is right. On CuTe the kernel is refused at
  either config, where it should compile: `BackendUnsupported` ("a loop
  that binds a reduction whose sweep would enclose the loop") from
  `_loop_carry_slots` of `helion/_compiler/cute/fragment_context.py`,
  which is handed the loop's call in the roller's graph of the reduction
  as the owner of the loop's graph, with the loop's results passed on
  whole.

  With `if take > 0: last = x[rows, 0, :].sum(-1)` in the place of the
  loop, at `reduction_loops=[16]` the generated code reads the result
  ahead of the sweep that computes it: an unbound name, an
  `UnboundLocalError` in Triton's interpreter and a `NameError` when the
  CuTe DSL compiles the kernel. With `reduction_loops` unset the branch
  is right on both backends. (Metal refuses a rolled reduction under an
  `if` by a check of its own, `MetalLoopedReductionStrategy`.)

  A loop or branch that uses the dim otherwise
  (`acc = acc + x[rows, step, :].sum(-1)`) is offered no
  `reduction_loops` slot and is right.
- Since: on `main` when this entry was added.
- Why deferred: the fix is to refuse the roll of a dim whose sweep would
  enclose a loop or a branch that itself reduces over it, so that the dim
  stays persistent, and to give a nested graph an owner that a root
  reaches. It was built, with the fix of
  `while-loop-reduction-binding-dropped-when-rolled`, and withdrawn with
  it after three review rounds: a kernel with a second holder of the
  value that the statement rebinds
  (`second-holder-reads-the-rebound-value`) is right today exactly where
  it loses the statement's result, and the guard for such kernels was
  not complete (Why deferred of
  `while-loop-reduction-binding-dropped-when-rolled`). Its refusal of
  the configs that do not compile today was too wide as well: a branch
  whose test is known for the config (`if bs > 4:` on a registered block
  size) and whose live arm does not reduce compiles and is right today,
  and was refused. CuTe's refusal of the `for` loop by name stands in
  the place of an assertion that failed for the same kernels; it stays
  until the roll is refused and the loop's graph has that owner.
- Pinned by: `test/test_rolled_control_flow.py::test_a_for_loop_that_binds_a_reduction_is_refused_by_name`
  (CuTe's refusal).

## shared-holders-keyed-per-path

- Area: the keys of a call, `helion/runtime/kernel.py`
  (`_nested_fast_dispatch_key`, `_specialization_key` with `_sequence_key`,
  `_walk_input_tensors` and, for the exact metadata,
  `_walk_input_and_closure_tensors`), every backend: a tuple or list whose
  items share holders of numbers, as a kernel argument or as the default of
  a function argument.
- What is wrong: a holder that several items share is keyed, and walked for
  tensors, once for every path to it, so the time of each call's key and
  the size of the key double with every level of sharing. No result is
  wrong; a call with enough levels does not return.

  ```python
  level = [1.5]
  for _ in range(16):
      level = [level, level]  # 17 lists, 2**16 paths to the number

  def scale(t, held=level):
      return t * 3.0

  kernel(x, scale)  # the kernel: `out[tile] = fn(x[tile])`
  ```

  Measured on CPU without compiling, at 10, 14 and 16 levels. With the list
  as the default above, the fast key (`Kernel._fast_dispatch_key`) takes
  1.5 ms, 27 ms and 0.35 s for each call and the specialization key as much,
  and the key's repr, which the autotune cache hashes, has 96 thousand, 1.5
  million and 6.2 million characters. With the list as the kernel's own
  argument the fast key takes 2.4 ms, 43 ms and 0.18 s, and the
  specialization key 1.9 ms, 36 ms and 0.16 s. A tuple costs what the list
  costs. Binding keys the default again (`guard_fragment_call_input`):
  about 0.5 s at 14 levels and 1.5 to 2 s at 16.
- Since: on `main` when the entry was added.
- Why deferred: the key of such a value is its items' keys, nested as the
  value nests, so the key itself is as large as the unfolding, and Python's
  own `hash` of such a tuple visits every path as well. Skipping a holder
  that was walked before, as the walks for fragments do, does not help: the
  key would have to share what the value shares, in these walks and in
  what compares, hashes and prints a key (`CacheKeyBase.stable_hash` hashes
  the repr). That is a redesign of the key.
- Pinned by: none.

## dataclass-field-never-assigned

- Area: the keys and the typing of a call's arguments,
  `helion/runtime/kernel.py`, every backend: a dataclass with a field that
  was never assigned (`init=False` without a default), held by the default
  of a function argument or passed as an argument.
- What is wrong: the call raises AttributeError for the unset field before
  it has a key, though nothing reads the field; eager runs the function.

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

  As a default the object raises in one of three places, by what Python's
  `hash` of the default does. `_constant_key` hashes the default: a
  dataclass with `unsafe_hash=True` or `frozen=True` raises there, in its
  generated `__hash__`, as the default, a keyword default or in a default
  tuple (only TypeError is caught). An `eq=False` object hashes by identity
  and raises next in those three, in `_contains_tensor`, which reads every
  field. A plain dataclass, and every kind in a default list or dict,
  cannot be hashed and is keyed by identity; the walk for tunable fragments
  (`_input_fragment_aliases`) then reads every field. As an argument (the
  kernel's argument, in a tuple, list, dict or dataclass argument, in a
  closure cell of a function argument) every kind raises in the
  `"dataclass"` entry of `_specialization_extractors`, which reads every
  field into the key. Measured on CPU, nothing compiled: four kinds of
  dataclass in five places of a default and six of an argument, 44 calls,
  under Triton and CuTe alike; on a B200 the default, a default list and a
  default tuple raise at each of two calls.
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

## function-argument-key-misses-baked-values

- Area: the keys of a function that is a kernel argument
  (`helion/runtime/kernel.py`: `_function_key`, `_constant_key`, the fast
  dispatch key and the prepared guard), on every compiling backend.
  Reference mode runs the function as it is.
- What is wrong: a kernel bakes whatever its trace reads of a function
  argument's defaults, of what they reach and of the functions it holds,
  and the key reads less. The call after such a value changes reuses the
  kernel compiled for the old value: a wrong result, silently. The kinds
  deferred here: (1) an attribute: of an instance of a class, of a class,
  of an enum member, of a function, of a `functools.partial`, of a tensor,
  of an instance of a subclass of a built-in type, of a dataclass outside
  its fields, and the cells of a function that an attribute holds; (2) a
  function's `__name__` and the rest of its metadata, where its body reads
  them; (3) what the key of a dict does not tell apart, where the dict is
  in a cell or holds only values that key by value: the order of its
  entries, and `1` and `1.0` as a key; (4) the elements of a NumPy array
  or record whose dtype holds no object (numbers, strings, records of
  them), the items of a `memoryview` and of any other object that holds
  items and is neither one of the standard library's containers nor a
  NumPy array or record that holds objects (a subclass of `bytearray` or
  of `array.array`, a container of the user's own); (5) what a default
  holds more than 100 holders and functions deep, where the read of it
  ends: counted on the way by which the read first comes to it, since the
  read goes through a holder's items in order and enters each holder
  once.

      class Scale:
          def __init__(self, value):
              self.value = value

      scale = Scale(2)

      def fn(x, tile, d=scale):
          return x + d.value

      kernel(x, fn)   # x + 2
      scale.value = 5
      kernel(x, fn)   # x + 2 again; x + 5 in reference mode

  where the kernel's tile loop does `out[tile] = fn(x[tile], tile)`.
  Measured on a B200 under Triton and CuTe: 70 kinds of value by their
  place (a default of the argument, a cell of it, a cell of a helper that
  a tuple default holds) by a change between two calls, 1,358 cells, each
  call against the function run in eager PyTorch. The call after a change
  of kinds (1) and (3) is wrong in 68 cells: 63 by an attribute (39 set in
  place, 20 on a value that compares equal to the one it replaces, 4 a
  cell of a function that an attribute holds) and 5 by a dict (3 its
  entries in another order, 2 a key that is `1` or `1.0`). None is wrong
  with `HELION_INTERPRET=1`. Run apart, each wrong at the call after the
  change: an instance that holds a list, an item of the list replaced in
  place; kind (2), a helper renamed whose name the body reads, the helper
  in a cell of the argument, as a default and in a tuple default; kind
  (3), a dict of two names to numbers, or of two numbers to names, as the
  default and in a tuple default, built again with its entries in the
  other order, where the body reads the first entry (6 kinds of call);
  kind (4), a NumPy array of numbers as a default and in a list default
  and a `memoryview` in a list default, an item replaced in place; kind
  (5), a helper below 2,000 nested `collections.deque`, its cell rebound. A
  function argument whose cells or defaults reach a function that reaches
  itself (the argument, a helper it holds, a Helion API function) has no
  key and is refused with a `TypeError` (`_function_key`).
- Since: on `main` when the entry was added.
- Why deferred: a project of its own. The rule to reach is that every call
  behaves as a first call with its values would, and none of the five
  kinds has a local end. Kind (1): the few lines that read `vars()` of an
  instance miss a slot, a class attribute behind the instance, a property,
  what `__getattr__` answers, and the attributes of a tensor, of a function
  and of an instance of a subclass of a built-in type. Four review rounds
  of a version that read attributes fixed the kinds each had named and
  drew 1, 2, 4 and 4 new findings, each one more thing a trace can read
  off a Python value. Kind (2): the two lines that add `__name__` to a
  function's key leave `__qualname__`, `__doc__`, `__module__`, the
  annotations and the function's own `__dict__`, which are kind (1) on a
  function. Kind (3): the few lines that read a dict default entry by
  entry leave the fast dispatch key of the same default, which sorts the
  entries and compares the keys as the specialization key does
  (`_function_defaults_fast_dispatch_key`), serving the old kernel; the
  order and the key types belong in the one key that a dict has as an
  argument, in a cell, as a constexpr and as a default (`_mapping_key`),
  and that changes the key of every dict argument. Kind (4): the few lines
  that key a NumPy array without objects or a `memoryview` by a digest of
  its bytes read the whole buffer on every call, 37 milliseconds for 64 MiB,
  where such a default is a lookup table or a memory-mapped file
  (`numpy.memmap`); and the items of a container of the user's own are
  what its own methods answer, which a key cannot ask without running
  the user's code on every call. Kind (5): the key is as nested as what
  was read, and Python 3.12 raises `RecursionError` from the comparison
  and the repr of a tuple nested 10,000 deep, which the caches and the
  autotune cache's file name ask of a key. So the read ends at a fixed
  depth, the same one wherever the key is asked, and a key for a value
  nested deeper has to be flat. What is left takes a design that says
  which values a default may be, keys those by value and refuses the
  rest, in all three walks: the specialization key, the fast
  dispatch key and the prepared guard must agree on every read, since a
  read added to one leaves the other two serving the old kernel. It needs
  timing of its own: each read costs every call with a function argument,
  and the version with attribute reads took the fast key of a plain
  closure from 3.86 to 4.36 microseconds.
- Pinned by: `test/test_fast_dispatch_key.py::TestFastDispatchKey::test_attribute_of_a_default_is_not_in_the_key`
  (`"The attribute set in place is the key it was."`, `"The element of a
  NumPy array set in place is the key it was."`, `"The cell of a helper
  below 2,000 nested deques rebound is the key it was."`).

## lifted-function-reads-a-cell-type

- Area: a function that is a kernel argument and whose body the trace
  runs with its closure cells lifted (`helion/_compiler/lift_closures.py`),
  on every compiling backend. Reference mode runs the function as it is.
- What is wrong: Python runs the lifted function's body while the kernel
  is traced, each closure cell holding the fake that the trace made of its
  value. A number in a cell is a runtime input of the kernel, and its fake
  is a symbolic scalar (`torch.SymInt`, `torch.SymFloat`, `torch.SymBool`),
  no instance of `int`, `float` or `bool`. A body that reads the type of
  such a cell, or of a number in a tuple or list in one, is answered "not
  that type" and takes another branch than eager PyTorch, from the first
  call on: a wrong result, silently.

      def make(k):
          def fn(x, tile):
              return x + (2 if isinstance(k, float) else 5)

          return fn

      kernel(x, make(1.0))   # x + 5; x + 2 in reference mode

  where the kernel's tile loop does `out[tile] = fn(x[tile], tile)`.
  Measured on a B200 under Triton and CuTe, 14 forms, one call each
  against the function run in eager PyTorch. The 8 where eager answers
  True are wrong: `isinstance(k, float)` of a float; `isinstance(k, int)`
  of an int and of a bool; `isinstance(k, bool)` of a bool; `type(k) is
  float` of a float; `isinstance(d[1], float)` of a float in a tuple and
  in a list; `isinstance(d[1], int)` of an int in a tuple. The 6 where it
  answers False are right. None is wrong with `HELION_INTERPRET=1`.
- Since: on `main` when the entry was added.
- Why deferred: a redesign of what a number in a cell is in the trace. It
  is a runtime input, so that a cell rebound to another number reuses the
  kernel; a body that reads its type needs the number itself. Baking the
  number, with a key by its value, compiles a kernel per value for every
  program that passes a closure over a number, which works today: its
  generated code and its compile count change. A fake that answers as its
  number would is no local change either: `torch.SymFloat` is no subclass
  of `float`, and of the spellings a body can use (`isinstance`, `type(k)
  is`, `k.__class__`, a `match` class pattern) only the first two go
  through names that the lifted function's builtins could replace, and a
  replaced `type` is no class any more.
- Pinned by: none.

## pallas-jax-local-output-writeback-needs-an-adapter

- Area: Pallas JAX output writeback and ordinary Torch output allocation
  when an initialized tensor is returned or the host reuses its local name.
- What is wrong: the following kernel returns `[17, 17, 17, -73]` for
  an int32 input with the ordinary Torch entry. With a JAX int32 input
  its `jax_fn` raises at the launcher's in-place output writeback.

  ```python
  @helion.kernel(backend="pallas", config=helion.Config(block_sizes=[]))
  def write_three(x):
      y = torch.full((4,), -73, dtype=x.dtype, device=x.device)
      for t in hl.tile(3, block_size=1):
          y[t] = 17
      return y
  ```

  The fresh `y` is a plain Torch tensor. The launcher materializes its
  initial values as a JAX array, then expects an adapter for the writeback.
  Supplying the initialized destination as a caller argument produces all
  four expected words on both entries. A launcher variant that accepts
  the plain tensor and leaves the wrapper's return binding intact
  returned four copies of `-73` in the same check.
  An ordinary annotated assignment also affects a fully written
  empty buffer. Replace the factory above by
  `y: torch.Tensor = torch.empty((4,), dtype=x.dtype, device=x.device)`
  and write `y[t] = x[t] + 1` over all four elements. With an int32
  input `[0, 1, 2, 3]`, the ordinary Torch entry returned
  `[1, 2, 3, 4]`. Both static and dynamic JAX bindings raised the same
  assertion. The equivalent unannotated assignment passed on both
  entries with both settings.
  Ordinary Torch also loses an initializer in the unannotated
  reassignment `y = torch.empty((4,), ...); y = torch.full((4,), -73,
  ...)` followed by the same three writes. The earlier allocation
  records the name as output-only, and the later factory is retargeted
  to Meta. Static and dynamic Torch and JAX each missed the final `-73`
  on main. Annotating the first assignment preserves that sentinel on
  the ordinary Torch entry, as the controls below check.
- Since: reproduced on `main` at `03d1bdecc` using CPU Mosaic.
- Why deferred: the JAX host wrapper needs an owner for the initialized
  array whose identity survives writes, returned views and subsequent
  launches. The existing adapter tracks caller arguments. This change
  affects JAX output and alias handling independently of host range sizes.
  A trial admitting annotated assignments in both output classification
  and allocation retargeting fixed both four-word JAX bindings. It lost
  a previously correct suffix word on six normal Torch bindings. These
  used `y.fill_(-73)`, `y.reshape(4).fill_(-73)`, or rebound `y` to an
  initialized tensor, before writing only the first three elements.
  Each ran with static and dynamic shapes. Choosing between input-backed
  and output-only transfers requires the defining allocation, host writes
  through aliases and the reaching value at the device launch.
- Pinned by: `test/test_pallas.py::TestPallasJaxFn::test_jax_fn_rebinds_inplace_output`
  covers the working caller-owned case. The four-word fresh factory above
  and both annotated factory spellings were checked separately.

## pallas-consecutive-root-grids-branch-in-python

- Area: Pallas program dispatch for two consecutive top-level loops.
- What is wrong: use a width-128 tile loop to add one to a 256-element
  int32 input, then a second width-128 tile loop to add two to another
  128-element input. The generated program branches in Python on
  `pl.program_id(0) < 2`. All three loop modes raise
  `TracerBoolConversionError` during JAX tracing. The same dispatch
  prevents execution when a second, independent root has a stepped child.
- Since: reproduced on main `dc131531b` in the Pallas CPU interpreter.
  On `03d1bdecc`, a literal four-row root and a second root using
  `hl.grid(0, 12, step=4)` raised the same tracer error. Each single
  root returned the expected words independently on CPU Mosaic.
- Why deferred: root dispatch also controls each operand's window. On
  this example the launcher assigns both inputs whole-array BlockSpecs.
  Translating the Python branch to two `pl.when` guards still adds one
  twice to each of the 256 words in the first input. A combined launch
  needs branch-local root coordinates and transfers for different input
  extents, or separately ordered launches with suitable argument and
  alias lifetimes. Correcting a single root's DMA ownership leaves this
  independent dispatch problem in place.
- Pinned by: none.

## pallas-one-hot-products-spread-non-finite

- Area: Pallas backend, the one-hot lowering of a load or a store with an
  index tensor on a floating-point tensor
  (`helion/_compiler/pallas/gather.py`, `emit_gather` and
  `emit_scatter_store`): `pallas_indirect_access_mode="one_hot"`, the
  default where that mode is legal and the only mode under
  `pallas-interpret`. Tensors that hold a NaN or an infinity.
- What is wrong: the gather contracts a one-hot matrix of the indices with
  the table (`jax.lax.dot_general`), and the store projects its values
  through one. Every element of the result is then a sum of products with
  0 or 1, and `0 * NaN` and `0 * inf` are NaN: a value that is not finite
  reaches the rows that do not select it. Finite values are exact as
  numbers; a `-0.0` loses its sign: gathered or stored, it comes out
  `+0.0`, the sum of its product and the `+0.0` products of the other
  rows. (A store whose target an inner loop stages can compute a value
  that is not finite from finite tensors in a padding lane of its
  block: `pallas-index-tensor-store-writes-its-padding-lanes`.)

  Measured on upstream main at a2f18c2d0 under `pallas-interpret` (JAX's
  interpret mode on the CPU) against eager PyTorch, fp32, default config.
  There is no TPU on the machine: nothing was compiled for one.

  ```python
  for tile_m, tile_n in hl.tile(out.shape):
      out[tile_m, tile_n] = table[idx[tile_m], tile_n]
  ```

  with a `table` of 128 x 128 and 128 indices, none of them 7:

  1. `table[7, 3] = nan`: the 128 elements of column 3 of the result are
     NaN. Eager has none.
  2. `table[7, 5] = inf`: the 128 elements of column 5 are NaN.
  3. `table[8, 9] = inf`, with row 8 selected once: that element is `inf`
     as in eager, and the other 127 of column 9 are NaN.

  The store `out[idx[tile_m], tile_n] = values[tile_m, tile_n]` with a
  permutation for `idx` and one NaN among the values of column 3 makes the
  128 elements of that column NaN, where eager has one; with one `inf`,
  127 of them are NaN.

  A float gather with a `None` in its subscript reaches the product in
  one form only: the `None` behind every entry and at its own dim of the
  value, `table[idx[tile_m], tile_n, None]`, which is the first kernel
  with a unit axis (items 1 to 3 hold for it). The other forms do not:

  - Where the `None` stands at another dim of the value than its
    position in the subscript (behind an index tensor of two or more
    dims, `table1[idx2[tile_a, tile_b], None]`; behind a scalar index,
    `table[idx[tile_m], 3, None]`), the gather selects its row by the
    one-hot mask (`emit_gather`: a `jnp.where`, then the maximum over
    the rows) and equals eager for a table with a NaN, an infinity or a
    `-0.0`, selected or not.
  - Where the `None` stands ahead of the index tensor, or behind it with
    a dim of the table still to come
    (`table[idx[tile_m], None, tile_n]`), the gather is declined by
    name (`BackendUnsupported`).

  Three forms that are declined would reach the product as well if they
  were lowered: a scalar index ahead of the index tensor of a float
  gather, the `None` of the second item above, and a `None` in the
  subscript of a store through an index tensor, which the scatter
  declines.
- Since: on `main` when this entry was added.
- Why deferred: the product is the lowering. It is what puts a gather on
  the TPU's matrix unit (`preferred_element_type`,
  `Precision.HIGHEST`), and both remedies replace it for every float
  gather and store: a `jnp.where` on the one-hot mask and a sum over the
  gathered dim, or a product over the table with its NaN and infinities
  zeroed plus products that put them back where they are selected. Either
  changes the generated code and the timing of every Pallas kernel with a
  float gather, and can only be judged on a TPU.
- Pinned by: the forms that are declined. The float gather's, in
  `test/test_pallas_subscript_value_dims.py`: the two cases of
  `test_float_gather_declines_a_new_axis_ahead_of_the_index_tensor` and
  the `int_then_gather` case of `test_gather_beside_a_scalar_index`. The
  scatter's, in `test/test_pallas_subscript_stores.py`:
  `test_store_through_an_index_tensor_declines_a_new_axis`. No test holds
  items 1 to 3.

## pallas-ordered-carry-needs-contiguous-groups-in-row-order

- Area: Pallas backend, `pallas_loop_type="fori_loop"`: the ordered carry
  of a jagged row tile whose window is not compact
  (`ordered_carry.emit_carry_store`), with groups whose row ranges are not
  contiguous or do not run in row order.
- What is wrong: a carried store writes whole blocks of rows. A group
  writes the blocks that hold its rows, from the aligned row at or before
  its first, with 0 in every row it does not own. The carry, one aligned
  window of S rows (the sublane), gives a neighbour's rows back: a group
  whose end is unaligned saves the window of its last row, and a group
  whose begin is unaligned adds the saved window to the first S rows it
  writes. That is right when every group begins where the group before it
  ended. Nothing asks whether the saved window is the one the group begins
  in (the code's comment: "assumes contiguous group offsets; a gap folds a
  stale carry"), and one window is saved, the last.

  ```python
  for g in hl.grid(starts.shape[0]):
      s, e = starts[g], ends[g]
      for st in hl.tile(s, e):
          for dt in hl.tile(0, D):
              val = jagged[st, dt]
              out1[st, dt] = val + 1.0
              out2[st, dt] = val + 2.0
  ```

  1. Groups in row order, one of which begins unaligned in another window
     than the one the saved carry is of: it adds that carry's rows to its
     own. `[0, 3)` then `[17, 20)`: rows 17 and 18 are wrong (184 for 172,
     the value of row 1 added). The same for `[0, 3)` `[9, 11)` (rows 9
     and 10) and, across a group that saves nothing, for `[0, 3)`
     `[16, 24)` `[25, 27)` (rows 25 and 26). A later group that begins
     aligned folds nothing and is right (`[0, 3)` `[16, 19)`), and so are
     two groups in one window with rows between them that neither owns
     (`[0, 3)` `[5, 8)`).
  2. Groups out of row order: a group zeroes the rows that an earlier
     group owns in the blocks it writes, past its own window as well, and
     the carry it folds is the last one saved, of whichever window.
     `[8, 11)` then `[0, 3)`: the second group writes rows 0 to 15, and
     rows 8 to 10 are 0. `[16, 19)` `[0, 3)` `[21, 24)`: the third group
     zeroes rows 16 to 18 and folds rows 0 to 2 into them, which is right
     where those rows are equal and wrong otherwise (2 for 162).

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

  Each line is of `out1` and `out2` alike, with `jagged` of 32 x 128
  (48 x 128 in the last two lines) and `block_sizes=[16, 128]`, where S is
  8; "equal rows" is a tensor of ones, "rows differ" has `10 * r + 1` in
  row `r`. Where a cell is wrong, the wrong elements, of those the groups
  own in an output, are 256 of 768 in the first line, 384 of 768 in the
  second, 384 of 1152 in the third and fourth, 384 of 1024 in the fifth
  and sixth and 384 of 1408 in the last. "The check" is the local remedy
  under Why deferred. Measured under `pallas-interpret` (JAX's interpret
  mode on the CPU) on upstream main at a2f18c2d0, for the last column with
  the check added to its carry; nothing ran on a TPU. Groups given by one
  offsets tensor (`offsets[g]` and `offsets[g + 1]`) are contiguous and
  right.
- Since: on `main` when this entry was added.
- Why deferred: the ranges are data, so nothing can refuse them where the
  kernel compiles, short of admitting the carry only for a begin and an
  end that are neighbours in one tensor, which refuses kernels with
  separate begin and end tensors that are contiguous and right today.

  The local remedy is none. It has the carry remember the window it was
  saved in (a second scratch of the carry's kind) and the fold take the
  carry only when that window is not before the group's own. It was built
  and measured, the last column of the table: the three cases of form 1
  become right, and two kernels that are right today become wrong, in 384
  of 1152 and 384 of 1024 elements. Withholding the stale fold lays bare
  the zeros that the group wrote over an earlier group's rows. No test on
  the saved window and the group's own can tell the two apart: the second
  group of line 1 and the third group of line 3 both begin in the window
  at row 16 with a carry saved in the window at row 0.

  A remedy that worsens nothing has to go on folding as today once a
  group has run out of row order. Beside the window it was saved in, the
  carry would have to hold the end of the group before and a flag that
  stays set: three values per carry, written by every group and not only
  by one that saves. That is other code and more scratch state in every
  carried kernel, to be judged on a TPU, and it leaves form 2 as wrong as
  it is. For form 2 a group would have to leave the rows it does not own,
  which takes a read of the block it writes, and the loop's output buffer
  does not hold the tensor's rows; or the groups would have to run in row
  order. Either is a redesign of the carry.
- Pinned by: none.

## pallas-inner-loop-staging-misses-branch-accesses

- Area: Pallas backend, an inner loop that `fori_loop` or `emit_pipeline`
  lowers, with an `if` in its body: a tensor that the loop's own
  statements only store and a branch loads, or that they only load and a
  branch stores (`tracing_ops._classify_loop_tensors`). Measured under
  `pallas-interpret`; nothing ran on a TPU.
- What is wrong: a wrong result without an error.

  ```python
  # out, x, y: float32, 128 x 256; block_sizes=[128, 128]; flag = 1
  for tm in hl.tile(out.size(0)):
      for tn in hl.tile(out.size(1)):
          if flag > 0:
              y[tm, tn] = out[tm, tn] * 2.0
          out[tm, tn] = x[tm, tn]
  ```

  Under `fori_loop` every element of `y` differs from eager's `out * 2`
  (32,768 of 32,768, half of them NaN), with static and with dynamic
  shapes. So does the kernel with its store written
  `hl.store(out, [tm, tn], x[tm, tn], extra_mask=True)` (static shapes),
  which upstream main at 9252655f2 refuses and the commit that adds this
  entry compiles as the plain store. And with the body

  ```python
          y[tm, tn] = out[tm, tn] + x[tm, tn]
          if flag > 0:
              out[tm, tn] = y[tm, tn] + 1.0
  ```

  the branch's store does not reach `out`: every element differs from
  eager's `out + x + 1` under `fori_loop`, where `out` comes back as it
  was passed in, and on upstream main at 9f249f95a under `emit_pipeline`
  with static shapes as well.

  `_classify_loop_tensors` files a tensor as loaded or stored by the
  load and store nodes of the loop's own graph. The arms of an `if` are
  graphs of their own, which it does not read. A tensor that the loop's
  statements only store gets a scratch that is copied out after the body
  and never filled, so the branch's load reads what the scratch held
  (NaN in the first block under the interpreter, the previous block's
  store in the second). A tensor that they only load is staged as an
  input, and the branch's store into it is never copied out. With
  `flag = 0` both kernels are right, and so is a branch that stores a
  tensor which the loop's statements leave alone
  (`y[tm, tn] = x[tm, tn] * 2.0` in the branch of the first kernel).
  Under `emit_pipeline` the first kernel raises under the interpreter
  (`ValueError: Did not ask for inval to be discharged but it was`).
  On upstream main at ecab55893 a tensor that the loop's statements
  or an arm load before they store it stays on the outer BlockSpec under
  `emit_pipeline`
  (`tracing_ops._emit_pipeline_read_before_write_storages` reads the
  arms): with static shapes both kernels raise that error there, with
  either `flag`, and with dynamic shapes the first kernel is right.

  A branch that loads or stores the loop's own window or the tile's rows
  whole, 40 cells (four such bodies and one without a branch; `flag` 0
  and 1; the two loop types; static and dynamic shapes): on upstream
  main at 9f249f95a 10 are wrong, each with `flag = 1`; 14 are right and
  16 raise. On upstream main at ecab55893 and at the commit that adds
  this entry 8 are wrong, each under `fori_loop` with `flag = 1`; 18 are
  right and 14 raise.

  A store with a `None` in its subscript in such a loop, among the
  loop's statements or in the branch, is declined by name
  (`BackendUnsupported`,
  `tracing_ops._decline_new_axis_write_beside_a_branch`: an inner loop
  whose own statements hold an `if` while a graph below them, the
  branch's arms or a loop nested in it, holds a load, a store or an
  atomic) rather than added to the kernels that reach the defect. On
  upstream main at 9f249f95a such a store raises JAX's
  ``Invalid shape for `swap` ``, because the value kept the new axis.
  The form is declined as a whole: with `flag = 0`, and where the branch
  touches no tensor of the loop's statements, such a kernel would be
  right.

  A store of a scalar of another dtype is not declined. With an int
  argument `n` and a float32 `out`, the first kernel with
  `out[tm, tn] = n` for its store raises JAX's
  ``Invalid dtype for `swap` `` on upstream main at 9f249f95a; the store
  converts the scalar now, the kernel compiles, and under `fori_loop`
  with `flag = 1` `y` is wrong in every element (with `flag = 0` it is
  right).
- Since: on `main` when this entry was added.
- Why deferred: the fix is new staging rules, not a local correction.
  The classification has to take in the accesses of the arms, and each
  of them has to be compared, across graphs, with the window that the
  loop stages. Tried without that compare: with the body
  `y[tm, tn] = out[tm, tn] + x[tm, tn]` and the branch
  `out[tm, :] = y[tm, :] + 1.0`, which stores the tile's rows whole, the
  kernel is right today with `flag = 0` under `fori_loop`, and it raised
  JAX's `add got incompatible shapes for broadcasting: (128, 256), (128,
  128)`: the tensor was staged in the block's window, and the arm
  addressed the rows. A tensor that an arm touches in another window has
  to stay on its own ref. `_classify_loop_tensors` is the one
  classification of both loop types: under `emit_pipeline` a tensor that
  a branch loads before the loop stores it already stays on the outer
  BlockSpec (`_emit_pipeline_read_before_write_storages`). And the fix
  adds transfers to a `fori_loop`'s DMA schedule, the scratch's fill
  ahead of the body and its copy-out behind it, for a tensor that only a
  branch touches: their order around the branch has to be judged on a
  TPU.
- Pinned by: `test_new_axis_store_in_an_inner_loop_with_a_branch` of
  test/test_pallas_subscript_stores.py holds the refusal of the store
  through a new axis. No test holds the wrong result.

## pallas-index-tensor-store-writes-its-padding-lanes

- Area: Pallas backend, the one-hot store through an index tensor
  (`helion/_compiler/pallas/gather.py`, `emit_scatter_store`) in a tile
  whose block has more lanes than the index tensor has elements, inside
  an inner loop that `fori_loop` or `emit_pipeline` lowers and that
  stages the store's target through a scratch or a pipeline buffer.
  Measured under `pallas-interpret`; nothing ran on a TPU.
- What is wrong: a wrong result without an error.

  ```python
  # out: float32, 128 x 4, every element 7; idx = arange(1, 128) (int32);
  # values: float32, 127 x 4; block_sizes=[128, 128],
  # pallas_loop_type="fori_loop"
  for tile in hl.tile(idx.size(0)):
      for tile_n in hl.tile(out.size(1)):
          out[idx[tile], tile_n] = values[tile, tile_n]
  ```

  Eager leaves row 0, which no index names, at 7; it comes back 0 (4 of
  512 elements), with static and with dynamic shapes. The tile's block
  has 128 lanes for the 127 elements, and the loads of `idx[tile]` and
  `values[tile, tile_n]` are 0 in the lane past them. The store's
  one-hot has no mask for that lane there: it names row 0 with the value
  0, and as the last lane that names the row it is the row's writer
  (`is_last_writer`). A value that the statement computes from the
  padded load (`1.0 / values[tile, tile_n]`) is an infinity in that
  lane, and the store's products spread `0 * inf`: the rows that the
  store names come back NaN, where every tensor of the kernel is finite
  (`pallas-one-hot-products-spread-non-finite` is the product's own
  entry; there the tensors hold the value that is not finite).

  Where no loop stages the target (the root grid, `unroll`, an inner
  loop that leaves the target on its own ref) the lanes that the index
  tensor's tile masks name no row, and a select takes their value out
  ahead of the products (`gather._scatter_lane_terms`). On upstream main
  at 9f249f95a those stores have the defect as well: with `out` of eight
  7s, `idx = [3, 4, 5, 1, 2, 6]` and `values` of 1 to 6,
  `out[idx[tile]] = values[tile]` gives 0 in row 0 there.

  Stores through an index tensor, 2,508 cells (six forms of the store;
  the stored value loaded or computed; extents and block sizes; static
  and dynamic shapes; targets of zeros, of 7s and a ramp): 1,122 are
  wrong on upstream main at 9f249f95a, and 48 at the commit that adds
  this entry on that base, each in an inner loop that stages the
  target; there 1,632 are right and 828 raise. On upstream main at
  ecab55893, and at the commit that adds this entry, such a store under
  `emit_pipeline` with static shapes into a target of 4 columns
  compiles, where it raised JAX's `Incompatible shapes for
  broadcasting` on upstream main at af54dda3a: the kernel above under
  `emit_pipeline` is wrong in the same 4 of 512 elements. The census on
  ecab55893, at the commit that adds this entry before its last changes
  (a marked slice's rows, the selection of a lane's value whose row is
  outside the dim): 1,170 wrong on upstream main, 96 at the commit, each
  in an inner loop that stages the target (48 of them cells that raised
  before upstream's #5219); there 1,632 are right and 780 raise.
- Since: on `main` when this entry was added.
- Why deferred: the lanes of a staged target cannot be masked before the
  loop fills what it stages. A row that only a padding lane named keeps
  the block's previous content once the lane is masked, and in such a
  loop the block is a scratch or a buffer that nothing filled
  (`pallas-index-tensor-store-in-an-inner-loop-loses-unnamed-rows`).
  Tried, with the lanes masked there as well: the kernel above with a
  target of zeros is right today, because the padding lane writes
  eager's 0 into row 0, and it has NaN in row 0 with the mask (4 of 512
  elements). So the mask of a staged target goes in with that entry's
  fix, which is in the staging of every inner loop and takes a TPU to
  judge.
- Pinned by: `test_store_through_an_index_tensor_in_an_inner_loop` of
  test/test_pallas_mask_select.py holds the kernel above with a target
  of zeros, and that its lanes are not masked.

## pallas-index-tensor-store-in-an-inner-loop-loses-unnamed-rows

- Area: Pallas backend, the one-hot store through an index tensor
  (`gather.emit_scatter_store`) inside an inner loop that `fori_loop` or
  `emit_pipeline` lowers and that stages the store's target
  (`tracing_ops._classify_loop_tensors`, `_codegen_fori_loop`,
  `_codegen_emit_pipeline`). Measured under `pallas-interpret`; nothing
  ran on a TPU.
- What is wrong: a wrong result without an error: the rows of the target
  that no index names do not keep their value.

  ```python
  # out: float32, 256 x 4, every element 7; idx: int32, the 128 even
  # rows; values: float32, 128 x 4; block_sizes=[128, 128],
  # pallas_loop_type="fori_loop"
  for tile in hl.tile(idx.size(0)):
      for tile_n in hl.tile(out.size(1)):
          out[idx[tile], tile_n] = values[tile, tile_n]
  ```

  The 128 rows that `idx` names hold `values`; the other 128 come back
  NaN (512 of 1,024 elements), with static and with dynamic shapes. With
  256 columns and 128 of the 256 rows named the other rows come back NaN
  under `fori_loop` and under `emit_pipeline` with static shapes (32,768
  of 65,536 elements).

  The store ends in `jnp.where(<rows touched>, updates, <the block>)`: a
  row that no lane names takes the block's previous content.
  `_classify_loop_tensors` files the tensor of a store node under the
  stored tensors only. A `fori_loop` then stages it through a scratch
  that it copies out after the body and never fills, and an
  `emit_pipeline` loop streams it through an output buffer, which
  nothing fills either: the previous content is what the scratch or the
  buffer held. A kernel whose index names every row of the block has no
  row to lose, and under `pallas_loop_type="unroll"` the rows keep their
  value.

  The store alone in an inner loop, 1,260 cells (the stored value loaded
  or computed; 4 and 256 columns; the three loop types; static and
  dynamic shapes; seven index tensors; targets of zeros, of 7s and a
  ramp): on upstream main at 9f249f95a 548 are wrong, 352 under
  `fori_loop`, 88 under `emit_pipeline` and 108 under `unroll`, where
  they are the padding lanes of
  `pallas-index-tensor-store-writes-its-padding-lanes`; 187 are right
  and 525 raise. At the commit that adds this entry on that base the 108
  are right, and the 440 under `fori_loop` and `emit_pipeline` are as
  they were. On upstream main at ecab55893, and at the commit that adds
  this entry, the store under `emit_pipeline` with static shapes into a
  target of 4 columns compiles, where it raised JAX's `Incompatible
  shapes for broadcasting` on upstream main at af54dda3a, and loses the
  rows: the kernel above under `emit_pipeline` is wrong in 512 of 1,024
  elements. The census on ecab55893, at the commit that adds this entry
  before its last changes (a marked slice's rows, the selection of a
  lane's value whose row is outside the dim): 636 wrong on upstream main;
  at the commit the 108 under `unroll` are right and 528 under `fori_loop`
  (352) and `emit_pipeline` (176) are wrong, 88 more than on 9f249f95a,
  cells that raised before upstream's #5219; 312 are right and 420 raise.
- Since: on `main` when this entry was added.
- Why deferred: the fix is in the staging that every inner loop goes
  through, not in the scatter. The store has to count there as a load
  of its block, so that a `fori_loop` fills its scratch ahead of the
  body: one more transfer per iteration for such a kernel. An
  `emit_pipeline` loop does not fill an output buffer, so there the
  target has to leave the pipeline, as a tensor that the loop loads
  before it stores it does
  (`tracing_ops._emit_pipeline_read_before_write_storages`). Whether the
  added transfer is right on the device beside the copy out, and what it
  costs, takes a TPU to judge. A refusal of the form would refuse the
  kernels whose index names every row, which are right.
- Pinned by: none.

## pallas-tile-loop-over-part-of-a-dim

- Area: Pallas backend, each of its loop types (the root grid,
  `fori_loop`, `emit_pipeline`): an `hl.tile` loop whose range is not the
  whole dim of a tensor that its tile indexes
  (`plan_tiling._update_tiling_decision`, `codegen._tile_pattern_code`,
  `PallasBackend._compute_block_spec_info`, the store of `memory_ops`).
  Measured under `pallas-interpret`; nothing ran on a TPU, so whether
  the device has it is not known.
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
- Since: on `main` when this entry was added.
- Why deferred: the fix is a redesign of how the backend tiles a dim,
  not a local correction. Each loop type takes a tile for a block of the
  dim: the BlockSpecs, the `fori_loop` DMA windows and `emit_pipeline`'s
  buffers slice a tensor from 0 in whole blocks. A tile has to be
  addressed by its loop's begin wherever that is not 0, which takes the
  dim out of BlockSpec tiling in the three loop types, and a store and
  an atomic have to be merged under the tile's mask, which makes every
  stored tensor one that the kernel reads (the launcher's output-only
  tensors, the DMA write-back) for each loop that is not proven to
  cover its dim. That alters the generated code of kernels that work
  today, wherever two tensors' sizes are equal only at run time, and
  judging its padding and DMA order takes a TPU.
- Pinned by: none.

## pallas-output-blocks-that-no-grid-step-visits

- Area: Pallas backend, a launch whose root grid is lowered through
  `pltpu.emit_pipeline` with BlockSpec blocks (`_pallas_pl_kernel_jit_fn`
  in `helion/runtime/pallas/launcher.py`): a tensor that the kernel writes
  and of which some block is visited by no grid step, as under a root grid
  or tile over part of a blocked dim, or a tile's or a root grid's index
  written at two dims, which makes one grid dim the block index of both
  (`out[i, i, :, :] = x[i, i, :, :] + 1.0` under `hl.grid(6)` over
  (6, 6, 8, 128) visits the diagonal blocks alone). Measured under
  `pallas-interpret`; nothing ran on a TPU.
- What is wrong: a wrong result without an error. Such a block is neither
  written nor copied from the tensor that the kernel was given, and comes
  back as the launch's output buffer held it.

  ```python
  for tile in hl.tile(y.size(0)):  # out zeros(3, 256, 256), rows [1, 0],
      z = rows[0]                  # y of 256 elements, block size 128
      out[z, tile.index, tile.index] = 1.0
  ```

  The two entries of the tile make one grid dim the block index of dims 1
  and 2 (`_block_spec_info` `((None, 128, 128), (None, 0, 0))`), so the
  two programs visit the blocks `[:, :128, :128]` and `[:, 128:, 128:]`:
  there `out[1]` is 1 and `out[0]` and `out[2]` keep their zeros, as
  compiled Helion writes the store (each program's tile by its tile;
  reference mode, which runs the loop as one tile, pairs the two index
  tensors beside this 0-d one and fills the whole of `out[1]` beside an
  integer, and PyTorch pairs them). The blocks `[:, :128, 128:]` and
  `[:, 128:, :128]`, 98,304 elements, are NaN in every element: compiled
  Helion's reading leaves all of them at zero, and so do PyTorch's and
  reference mode's beside the 0-d `z`; beside an integer `z` reference
  mode has the 32,768 of them in `out[1]` at one and the other 65,536 at
  zero. The same NaN with an integer for `z` and with a `None` behind the
  entries
  (`out[z, tile.index, tile.index, None] = 1.0`), which compiles where
  the commit that adds this entry corrects stores through a `None`.

  ```python
  for t in hl.tile(128):           # x and out of 256 elements, out zeros,
      out[t] = x[t] + 1.0          # block size 128
  ```

  writes `out[:128]` and leaves NaN in `out[128:]`, and so do
  `out[t] = out[t] + x[t] + 1.0`, a kernel that reads `out`, an
  `out = torch.zeros_like(x)` of the host code, and the store written
  `hl.store(out, [t], x[t] + 1.0, extra_mask=True)` (128 of 256
  elements), which upstream main at 9252655f2 refuses and the commit that
  adds this entry compiles as the plain store. That loop covers part of
  the dim (`pallas-tile-loop-over-part-of-a-dim` lists what it writes past
  its end inside a block it visits); here the block past it is one that no
  step visits. With blocks of 4 along dims of 8 the tile-twice store is
  right: the tensors are whole refs, which every step holds.

  A root `hl.grid` over part of a dim leaves the blocks it does not visit
  the same way (`hl.grid(1)` over rows of (6, 8, 128) writes row 0 and
  leaves rows 1 to 5 NaN), and so does one with a begin or a step, whose
  programs take the blocks 0 to its number of programs - 1
  (`pallas-root-grid-program-takes-block-p`).

  `pl.kernel` gets a new output buffer for each tensor that the pipeline
  streams. A tensor that the kernel writes is passed in as well, and the
  kernel built by `_pallas_make_reordered_kernel` copies its block into
  the output's block at each grid step (`_pallas_inplace_copy`); the
  launcher aliases the input to the output only for a tensor that stays
  in HBM (`hbm_alias_input_by_output`). Interpret mode fills a new buffer
  with NaN. On a TPU, by reading, such a block holds what the device
  memory held. On `main` d69cfe6b5 the two kernels without a `None` give
  these elements.
- Since: on `main` when this entry was added.
- Why deferred: a fix aliases each streamed tensor that the kernel writes
  to its output (as the launcher does with `jax.new_ref` for a tensor that
  stays in HBM), or copies it whole into the output buffer before the
  pipeline. Either changes the launch of every Pallas kernel that writes
  a tensor it is given, on a TPU, where its aliasing and its cost can be
  judged only on the device.
- Pinned by: test/test_pallas_subscript_stores.py,
  `test_new_axis_store_through_a_tile_twice_in_blocks_of_128`, an expected
  failure under `pallas-interpret` and skipped on a TPU.

## pallas-root-grid-program-takes-block-p

- Area: Pallas backend, a root `hl.grid` with a begin or a step whose
  index addresses a dim that a BlockSpec tiles: the launcher's BlockSpec
  of the dim (`_index_for_dim` in `helion/runtime/pallas/launcher.py`),
  the panel that a loaded index selects (its scalar-prefetch selector),
  and the BlockSpecs of the tensors that an inner `emit_pipeline` loop
  stages (`_outer_pid_*` of `_codegen_emit_pipeline` in
  `helion/_compiler/pallas/tracing_ops.py`). Measured under
  `pallas-interpret`; nothing ran on a TPU.
- What is wrong: a wrong result without an error. Program `p` streams the
  block `p` of the dim, the last block for a `p` past it, and the panel
  of the index tensor's element `p`, where the kernel's index is
  `begin + p * step`, counted from the end below zero.

  ```python
  for i in hl.grid(1, x.size(0)):  # x and out of (6, 8, 128), out zeros
      out[i, :, :] = x[i, :, :] + 1.0
  ```

  writes rows 0 to 4 for rows 1 to 5 and leaves row 5 NaN
  (`pallas-output-blocks-that-no-grid-step-visits`), under the three loop
  types, and so does the same store written with `hl.store` and
  `extra_mask=True` (2,048 of 6,144 elements), which upstream main at
  9252655f2 refuses and the commit that adds this entry compiles as the
  plain store; `hl.grid(0, 6, 2)`
  writes rows 0 to 2 and leaves rows 3 to 5 NaN. Wrong as well: a grid
  whose programs visit the blocks of its indices in another order where
  the kernel reads the index as a number (`hl.grid(5, -1, -1)` with
  `out[i, :, :] = x[i, :, :] + i` adds `5 - p` to row `p`), and the panel
  of a loaded index (`out[:, :] = table[ids[i], :, :]` under
  `hl.grid(1, 2)` and `unroll`, one program, takes `ids[0]`'s). Right: a
  grid whose index addresses
  no block (a whole ref, an arithmetic subscript such as `out[2 * i]`, a
  tensor that an inner `fori_loop` stages in HBM, whose DMAs take the
  index) and one whose programs visit the blocks of their indices without
  reading the index as a number (`hl.grid(-6, 0)`, and `hl.grid(5, -1,
  -1)` with the plain store).
- Since: on `main` when this entry was added.
- Why deferred: the fix gives program `p` the block of its index: for
  each of the three readers an entry `begin + p * step`, counted from the
  end below zero, with the begin and the step as host code where they are
  values of the call. A first version of it, measured apart from this
  list, has to get right what it did not: the launcher's cache, keyed
  without the block spec info, keeps the first call's map for a begin
  that is a value of the call; a block that the map sends a program back
  to after other blocks ran comes back as the stale buffer held it where
  that program stores nothing (`if i >= 0:` under `hl.grid(5, -2, -1)`,
  right on `main` through the clamp); the `to_code(jax_fn=True)`
  standalone keeps the block spec info of the call it captures; the
  compact worklist's reader of a BlockSpec's grid dims; and the blocks
  that the indices skip are still left to the buffer. It changes the
  launch of kernels that compile on `main`, a project of its own.
- Pinned by: none.

## pallas-slice-shorter-than-its-traced-range

- Area: Pallas backend, every loop type: a slice whose bound the device
  code computes (`x[b:b + n]` with `b` from a grid index, an int argument
  or a tile attribute, which the device IR makes `hl.arange(b, b + n)`)
  where Python's slice is shorter than `n`: a bound that Python clips (a
  start below `-size`, a stop past `size`), a range that crosses zero (a
  start below zero, which counts from the end, and a stop at or above
  zero, which does not), or one that Python makes empty; read by a reader
  that sees the positions past Python's stop: a store of the slice, or of
  a value computed from it (elementwise, or by a sum over another dim),
  into other positions, and a max or a mean over the slice's dim.
  Measured under `pallas-interpret`; nothing ran on a TPU.
- What is wrong: a wrong result without an error. The range keeps its
  traced length `n`. `gather._rows_of_index` gives its first positions the
  rows of Python's slice and the positions past Python's stop no row, so
  they load 0 and store nothing. A store through the same positions (of
  the slice, of a value computed from it elementwise or by a sum over
  another dim) and a sum over the slice's dim get Python's result; a
  reader that sees the positions past the stop does not.

  ```python
  for p in hl.grid(1):  # x and out of 6 elements
      b = p - 7
      out[hl.arange(b + 1, b + 3)] = x[b : b + 2]
  ```

  `x[-7:-5]` is `x[0:1]`, which eager broadcasts into rows 0 and 1 of
  `out`. Here the range loads `[x[0], 0]` and the explicit range stores it
  into rows 0 and 1: row 1 gets 0. On main at d69cfe6b5, with general
  values and `out = x.clone()`, row 1 is wrong as well and holds `x[1]`:
  there the range is an index tensor whose elements below zero name no
  row, so the load gives `[0, 0]` and the store writes nothing (with
  another `out` both rows keep what they held). Main is right only where
  rows 0 and 1 of `out` already hold `x[0]` (ones): the dropped store hid
  the load's 0, and the store that names its rows here shows it. A max
  and a mean over such a slice take the 0 of each position past the stop
  (a max of negative elements is 0; a mean divides by `n`), and a store
  of it through another range of `n` positions writes 0 where eager
  broadcasts the one element.

  A table of these slices (`b` from -9 to 8, `n` of 1, 2, 3, 7 and 14,
  over (6, 128) with general values; a store through the same slice,
  through an explicit range and through another slice, each of the
  values and of their reciprocals; a sum, a max and a mean over the
  slice's dim; a sum over the other dim stored through the same slice and
  through an explicit range) has 146 cells of this form that eager runs:
  136 are wrong here, and each is wrong on main d69cfe6b5 in as many
  elements (108) or in more (28); the other 10, a store through another
  slice that Python clips to the same length, are right.
- Since: on `main` when this entry was added: the kernel above and the
  table's 136 cells are wrong on main d69cfe6b5.
- Why deferred: Python's length is a value of the run (the stop less the
  start, each counted from the end and clipped to the dim), and the trace
  holds one length for the range. No value of the positions past the stop
  fits every reader: a broadcast wants the one element in each, a sum 0, a
  max the smallest value of the dtype, a mean no position at all, and a
  store through the same positions drops them whatever they hold. A fix
  takes the length of the run to each reader (a mask that reductions and
  broadcasts honor), or refuses every slice whose bound is a value of the
  call, which would refuse the ones that are right.
- Pinned by: `test_a_clipped_slice_keeps_its_traced_length` of
  test/test_pallas_gather_tile_mask.py, which holds the kernel's 0 in row
  1 under the three loop types.

## pallas-dma-gather-not-masked-by-its-tiles

- Area: Pallas backend on a TPU, an indirect load in the DMA lowering
  (`pallas_indirect_access_mode="dma"`, `tensorcore_plan.DmaGatherPlan`)
  whose index the kernel computes instead of loading it
  (`DmaAccessSpec.index_access is None`).
- What is wrong: by reading. Nothing in this entry was run: interpret
  mode admits no DMA access (`tensorcore_plan`: `(set(), {}) if
  env.settings.pallas_interpret`), so without a TPU the config has no
  `"dma"` choice, and the lowering has no plan and no rendered code.

  `codegen.load_expr` returns the scratch buffer that the indirect
  transfer fills (`{dma_ref}[...]`) without the mask of the load's
  tiles. A load's value is 0 in the lanes that its tiles mask, and a sum
  that reads it does not mask again; the one-hot gather, the other
  lowering of the same load, selects its value by that mask
  (`codegen.select_gathered_by_load_mask`).

  An index that is itself a load has no lane past its tile's range in
  this lowering: `tensorcore_plan.dma_access_admission` offers only the
  block sizes that divide the loop's extent, and the schedulers refuse
  any other (`tracing_ops._collect_indirect_accesses`: `InvalidConfig:
  indirect DMA block size ... does not divide scheduler extent ...`). A
  computed index has neither check: `dma_access_admission` takes every
  power-of-two block up to the table's row count, and
  `_collect_indirect_accesses` admits its transfer as it is. The
  transfer copies one row for each lane of the block
  (`plan.group_count`). So in

  ```python
  # table3: float32, 256 x 8 x 128; idx: int32, 100 entries
  # static_shapes=True, block_sizes=[32],
  # pallas_indirect_access_mode="dma"
  for tile_m in hl.tile(idx.size(0)):
      rows = idx[tile_m] + 1
      out[:, :] = out[:, :] + table3[rows, :, :].sum(0)
  ```

  the last tile holds 4 indices and 28 lanes past them. Where the
  launcher pads `idx` with zeros, `idx[tile_m]` is 0 there and `rows`
  is 1, and the sum would take row 1 of the table 28 times more than
  eager does; in a partial block that is not padded those lanes hold
  unspecified values, and `rows` could leave the table. (The loop adds
  into all of `out` from every program of its grid, which is
  deterministic because the programs run in order.) Whether this kernel
  is planned in the DMA mode at all is not known. In the one-hot mode it
  gave 128 for 100 in every element with a table of ones, under
  `pallas-interpret` on upstream main at a2f18c2d0, before the one-hot
  gather selected by the mask: there the lanes held 0.
- Since: on `main` when this entry was added.
- Why deferred: it takes a TPU to see whether the kernel above reaches
  the DMA gather, and then to judge a select behind the scratch read:
  the scratch's shape against the value's, and whether a kernel that is
  right today keeps its result.
- Pinned by: none.

## pallas-int-argument-arithmetic-wraps-at-32-bits

- Area: Pallas backend, every loop type: a sum or a product of a kernel's
  int arguments in device code. An int argument is an int32 there, and
  JAX computes with it in int32.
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
- Why deferred: the arithmetic is JAX's on its default 32-bit integers.
  Computing it as Python does takes 64-bit integers for a kernel's int
  arguments (`jax_enable_x64`, which also changes what JAX makes of every
  other number, or a wider form of each int argument and of every
  operator on it), in a backend that refuses int64 tensors by name. A
  refusal cannot tell the kernels apart: the arguments' values are not
  known when the kernel is compiled, so it would take every sum and
  product of int arguments, which are right inside 32 bits.
- Pinned by: `test_int_argument_arithmetic_wraps_at_32_bits` of
  test/test_pallas.py, which holds the wrapped number of both forms.

## device-and-or-computes-both-operands

- Area: a kernel's own `and` / `or` in device code, on every backend.
  `WalkDeviceAST.visit_BoolOp` of `helion/_compiler/device_ir.py` builds the
  node of every operand before it combines them, so the right operand is
  computed whatever the left one is; only an operand that is no symbol and
  already decides stops it. It shows where computing the right operand
  fails: under Pallas, whose statically unrolled loops compute a test in
  Python while the kernel is traced.
- What is wrong: in a statically unrolled Pallas loop that buffers its
  loads (`pallas_loop_type="unroll"`, a load buffer count of 2), with `x`
  of (16, 384) and block sizes `[8, 128]`,

  ```python
  for rows in hl.tile(x.size(0)):
      for cols in hl.tile(x.size(1)):
          if cols.begin > 0 and x.size(1) // cols.begin > 1:
              out[rows, cols] = x[rows, cols] + 1
          else:
              out[rows, cols] = x[rows, cols] - 1
  ```

  raises `ZeroDivisionError` while the kernel is traced (interpret mode):
  the first block's `cols.begin` is 0, where Python's `and` does not
  divide. The same for `cols.begin == 0 or x.size(1) % cols.begin == 0`
  and for both under `not`. The expression assigned to a name above an
  `if` and read inside it is right: the nested graph derives it again as
  one printed expression, whose operands after the first are evaluated
  only where Python evaluates them. With an int argument in place of
  `cols.begin` the division is JAX's and does not raise.
- Since: on `main` when this entry was added.
- Why deferred: an operand that is evaluated only when the one before it
  does not decide is a graph of its own, as the body of an `if` is.
  `visit_BoolOp` would trace every operand after the first into such a
  graph, with its inputs and outputs, and every backend's code for `and` /
  `or` would take graphs in place of values: a redesign of how device code
  represents the two operators, on every backend.
- Pinned by: none.

## aot-heuristic-result-ignores-stride

- Area: result caching for an unversioned model in static AOT compile mode.
- What is wrong: set `key_demo(x) = int(x.stride(0) == 2)` with config
  slots `block_sizes=[16]` and `[32]`. Compile `torch.arange(7)`, then
  `torch.arange(14)[::2]` with the same kernel and model.
  The selected results are 16 and 16, although the second input's key is
  1 and its slot specifies 32. The saved result is looked up by extracted
  shape features before the model's selector sees the new stride.
- Since: reproduced on main at `854fbf8ce`.
- Why deferred: choosing an appropriate cache identity for model-defined keys,
  or reevaluating the key before reuse, changes selection and cache behavior
  for existing models beyond the compiler/export path being integrated.
- Pinned by: none.

## aot-heuristic-discovery-reads-the-first-gpu

- Area: heuristic discovery for AOT kernels (`helion.aot_kernel`, every
  backend) on a machine whose GPUs differ in kind. The entries that
  `pretuned_kernels/_example_kernel.py` builds look their file up for the
  device of the kernel's tensors and are not affected.
- What is wrong: Put `k`, an `aot_kernel` of one `hl.tile` loop, in `k.py`
  beside `_helion_aot_k_cuda_sm90.py`, whose `autotune_k` returns
  `block_sizes=[16]`, and `_helion_aot_k_cuda_sm100.py`, whose returns
  `[32]` (`key_k` returns 0 in both), on a machine with an SM90 H100 at
  ordinal 0 and an SM100 B200 at ordinal 1:

  ```python
  x = torch.ones(64, device="cuda:1")
  bound = k.bind((x,))
  config = bound.settings.autotuner_fn(bound, (x,)).autotune()
  print(config.config["block_sizes"])
  ```

  This prints `[16]`, the H100's config, for a kernel on the B200. With
  the two devices exchanged it prints `[32]`, the B200's config, for a
  kernel on the H100. `find_heuristic_file`, the lookup behind the
  kernel's binding key and its config, takes no device and reads
  `get_hardware_info()`, the first GPU; the tuned-config cache names its
  hardware in the same way. One device's kind was simulated through its
  device properties (name and capability) on a machine of B200s: these
  are reproduced selections, not measured kernel failures on mixed
  hardware.
- Since: reproduced on main at `a3a16f6c4`.
- Why deferred: An AOT kernel loads one key function per process, before
  a kernel is bound and without a device (`HeuristicKeyFunction`), and
  the config lookup (`AOTAutotuneCache`) has to read the file that the
  key came from: changing only the config lookup would pair one file's
  key with another file's configs. A fix selects the model from the
  device of a call's arguments in the key function, which runs before
  binding for every AOT kernel, and gives the discovery cache a hardware
  identity: without a structural policy its key names the kernel and the
  data directory, not the hardware. End-to-end validation needs GPUs of two
  kinds in one machine.
- Pinned by: none.

## indirect-memory-effects-in-inline-assembly

- Area: compiler memory dependencies for `hl.inline_asm_elementwise`.
- What is wrong: an impure assembly snippet can store through addresses
  loaded from a tensor. The dependency checker treats the loaded addresses
  as ordinary computed values; it does not record the write. For example,
  use the store from `test_dead_code_side_effects.py` with operands
  `[addresses[t], x[t]]` in a 256-element tile, then read
  `scratch[(t.index + 32) % 256]` into an output. If the addresses point
  to the corresponding elements of `scratch`, the reader may run before
  another warp's write. With Triton CPU code generation the assembly was
  present, but there was no barrier. Replacing the assembly with
  `scratch[t] = x[t]` emitted a barrier.
- Since: reproduced on `main` at `a2f18c2d0`.
- Why deferred: the assembly interface declares purity but has no way to
  identify the memory read or written by arbitrary register operands. An
  unknown-memory effect must reach dependency checks, reduction dimension
  merging and schedule selection. Treating every impure snippet as reading
  and writing all memory can introduce barriers or rule out schedules for
  working kernels even when the snippet only inspects a register. This
  needs its own compatibility and performance evaluation across backends.
- Pinned by: none. The tests in `test_dead_code_side_effects.py` check that
  the assembly survives dead-code elimination, not its memory dependencies.

## ambiguous-multi-input-reduction-callback

- Area: Plain Python callbacks in compiled and eager `hl.reduce` with two
  or more input tensors. Decorated reduction callbacks use the same layout
  in both modes.
- What is wrong: If a plain callback accepts both two operand tuples and all
  their element tensors, the modes can disagree when the declared parameter
  count is at least four but differs from twice the number of inputs.
  Optional positional arguments or `*args` can make both calls valid.
  For example:

  ```python
  def combine(left, right, i=0, j=1, *, op=torch.add):
      return op(left[i], right[i]), op(left[j], right[j])

  # In a kernel, for tile t spanning x = tensor([1, 2, 4, 8]):
  a, b = hl.reduce(combine, (x[t], x[t] + 1), dim=0)
  ```

  Eager passes two tuples and produces 15 and 19. The compiler passes
  four element tensors, binding the last two to `i` and `j`; Triton
  fails to lower the resulting `aten.index.Tensor`. To request tuples
  unambiguously, write `def combine(left, right, *, i=0, j=1, op=torch.add)`.

  When both bodies lower, the same ambiguity can silently change the result:
  `def combine(a, b, c=None, d=None, add=torch.add)` can sum corresponding
  tuple entries if `c is None` and otherwise return pairwise maxima of
  `(a, c)` and `(b, d)`. On the same inputs eager returns `(15, 19)`,
  whereas the compiled result is `(8, 9)`.
- Since: Both examples reproduced on `main` at `a2f18c2d0`.
- Why deferred: Choosing one interpretation for signatures that accept
  both would change the argument types of currently working compiled or
  eager callbacks. A common convention needs a migration path, such as
  deprecating the ambiguous signatures before changing their interpretation.
- Pinned by: The `legacy_options` eager case in
  `test/test_decorated_tuple_combine.py` preserves the working tuple
  callback. No test requires the compiled failure.

## ptxas-signed-extrema-chains

- Area: CuTe backend, elementwise integer extrema. The chain rule of
  `helion/_compiler/cute/handler_ops.py` (`_nan_extremum`,
  `_in_extremum_chain`, `_same_elements_operand`), integer `torch.fmax` /
  `torch.fmin` (`aten_lowering.NumericExtremumLowering`), and chains written
  as compares and selects. Whatever reads the chain's row has its wrong
  elements: a store, a sort, a bounded gather.

- What is wrong: ptxas (CUDA 13.3, sm_100a) fuses two signed Int32 or Int16
  maxima, or two minima, of three values into one three-operand instruction
  and loses the negation of one operand: `max(max(-a, -b), -c)` returns wrong
  elements, silently. The backend avoids the fusion by comparing unsigned keys
  in the links of a chain that it recognizes: two `torch.maximum` /
  `torch.minimum` / `torch.clamp` extrema of one kind joined directly, through
  copies and views (a `repeat` of one along every dim and a flip of no dim
  among them), through a value identity that an operation and a literal name
  (`+ 0`, `* 1`, a rounding, `-(-x)`, to int64 and back, ...), through a
  variable that an extremum assigned, and the link that a loop carries. The
  forms below compile to the same chain and are not recognized. Their int32
  and int16 results are wrong; int8, unsigned and int64 are right. Keys on
  either of the two links are enough.

  Measured on a B200 against eager. `x` is a [16, 256] tensor of int32 or
  int16 values over the dtype's whole range; counts are wrong elements of
  4,096 for int32 and for int16 (in brackets: int16 in packets of four or
  eight elements) at each of six thread layouts, or wrong rows of 16 at each
  of three (1, 4 and 16 rows per block).

  Forms 1 and 2 put BETWEEN into

      out = torch.empty_like(x)
      for tile_m, tile_n in hl.tile([x.size(0), x.size(1)]):
          v = x[tile_m, tile_n]
          inner = torch.maximum(-v, -(v * 2))
          out[tile_m, tile_n] = torch.maximum(BETWEEN, -(v + 1))

  and compare with
  `torch.maximum(torch.maximum(-x, -(x * 2)), -(x + 1))`.

  1. A stack of the inner maximum with an unbind of it:
     BETWEEN = `torch.stack([inner, inner], dim=-1).unbind(-1)[0]`.
     2,803 and 2,788 (1,388).
  2. A computation that leaves the value as it is by the values or the range
     of its operands, and not by its operation and a literal:
     `inner + (v - v)`; `inner + (v * 0)`; `torch.where(v == v, inner, v)`;
     `torch.clamp(inner, max=-(lowest + 1))`, an upper clamp at the dtype's
     highest value (`lowest`: a `hl.constexpr` argument, its lowest value);
     `inner.to(torch.float64).to(x.dtype)`.
     2,803 and 2,788 (1,388) each.
  3. Form 2 in a loop's body, with the later maximum handed on and no plain
     copy between the two:

         out = torch.empty([x.size(0)], dtype=x.dtype, device=x.device)
         for tile_m in hl.tile(x.size(0)):
             last = hl.zeros([tile_m], dtype=x.dtype)
             for column in hl.grid(x.size(1)):
                 value = x[tile_m, column]
                 inner = torch.maximum(-value, -(value * 2))
                 moved = inner + (value - value)
                 last = torch.maximum(moved, -(value + 1))
             out[tile_m] = last

     against the last column of the expression above: 11 and 13 rows. (With
     `kept = moved` and `torch.maximum(kept, ...)` the later link is keyed and
     the rows are right.)
  4. A negation pair around a conversion pair, or the reverse, on the value
     that a loop's body hands back:

         out = torch.empty([x.size(0)], dtype=x.dtype, device=x.device)
         for tile_m in hl.tile(x.size(0)):
             best = hl.full([tile_m], lowest, dtype=x.dtype)
             for column in hl.grid(x.size(1)):
                 top = torch.maximum(best, -x[tile_m, column])
                 best = torch.neg(torch.neg(top).to(torch.int64).to(x.dtype))
             out[tile_m] = best

     (`lowest`: a `hl.constexpr` argument, the dtype's lowest value), also as
     `torch.neg(torch.neg(top.to(torch.int64))).to(x.dtype)`, against
     `torch.amax(-x, dim=-1)`: 8 and 10 rows. The walk from a link towards
     its users follows one pair, not a pair inside a pair. On the value the
     body takes in, and between two maxima, the same forms are right (found
     from the later link).
  5. A widening in two steps and back, int16 only (for int32 the first step
     is no conversion): BETWEEN =
     `inner.to(torch.int32).to(torch.int64).to(x.dtype)` in the frame of
     forms 1 and 2: 2,788 (1,388). On the value a loop's body hands back
     (`best = torch.maximum(best, -x[tile_m, column]).to(torch.int32)
     .to(torch.int64).to(x.dtype)`): 10 rows. The rule follows a conversion
     to one wider integer and back.
  6. The chain written as compares and selects, with `v` as above:

         a, b, c = -v, -(v * 2), -(v + 1)
         first = torch.where(a > b, a, b)
         out[tile_m, tile_n] = torch.where(first > c, first, c)

     2,603 and 2,599 (1,350), on another input of the same kind. The
     generated code holds no extremum; the toolchain makes one of the compare
     and the select.
  7. Integer `torch.fmax` / `torch.fmin`:
     `torch.fmax(torch.fmax(-v, -(v * 2)), -(v + 1))`.
     2,603 and 2,599 (1,350), on the input of form 6. They keep their signed
     form on purpose (Why deferred).

  Over the probe set of 1,449 cases behind forms 1 to 3 (92 forms of two
  extrema with something between them, each at its layouts for int32, int16
  and int8), 78 are wrong: 12 of form 1, 60 of form 2, 6 of form 3. Forms 4
  and 5, with the same forms on the value a loop's body takes in (54 cases):
  21, of which 12 of form 4 and 9 of form 5. Forms 6 and 7: 24 of their 36
  cases.

  Not measured: a select on a dim of size one, or a narrow over the whole
  extent, on the value that a loop's body takes in or hands back, as in

      best = torch.maximum(best, -x[tile_m, column]).unsqueeze(0).select(0, 0)

  inside `for column in hl.grid(x.size(1))`. Between two maxima in
  straight-line code these two emit no statement, the later link is keyed,
  and the results are right. At a loop's boundary neither part of the rule
  sees them: that they copy shows in their operand's sizes, not in their
  literal arguments, and the statement in which a loop hands its value back
  is emitted after the body. A `repeat` of one and a flip of no dim in that
  place were wrong (8 and 10 rows of 16) before the chain rule followed them.

  This entry was recorded on 2026-11-22 with `nvidia-cutlass-dsl` pinned at
  4.7.0, whose assembler is release 13.3 (V13.3.27); the pin moved to 4.8.1
  on 2026-11-24, and the backend takes no older DSL. A launch assembles
  with the compiler built into the DSL, not with a `ptxas` command, and the
  binaries of 4.8.1 name "Cuda compilation tools, release 13.4, V13.4.59".
  Listed from those binaries for sm_100a and sm_103a, the seven forms above
  as plain kernels (24 kernels, int32 and int16) and 12 further spellings of
  such chains keep their negations, by count: each binary holds a
  three-operand extremum, each single chain has as many negated operands in
  it as its PTX has negated values, and in the loop spellings every loaded
  value that enters an extremum is negated. Launched on a GB300, all 36
  return PyTorch's elements; no launch on a B200 was made. The `ptxas`
  command of release 13.0 (V13.0.88) assembles the same PTX with the
  negation of one operand lost in each single chain: a listing that is to
  say what a launch executes comes from the DSL's own binary. What this
  entry says is wrong, and its counts, are the recorded ones; under the
  pinned DSL nothing of it was measured again beyond these listings and
  launches. A masked store through a stack tensor beside form 2 is launched
  by
  `test/test_stack_tensor.py::TestStackTensor::test_stack_store_call_with_mask_beside_a_signed_extremum_chain`.

  A sort or a bounded gather of a row that holds such a chain returns its
  wrong elements too. Int32 `v = x[tile_m, :]` in [16, 256] row tiles, on
  another input of the same kind, with the chain stored, sorted along the
  row (`torch.sort`, its values) or gathered along the row by a loaded index
  (`cute_fragment_bounded_gather`), wrong elements of 4,096: form 2
  (`inner + (v - v)`, `torch.where(v == v, inner, v)`) and form 6: 2,782
  stored, 4,079 sorted, 2,741 gathered; form 1: 2,782 stored, and neither a
  sort nor a gather (the row of a stack is no fragment row); the directly
  joined chain: none.

  Rows that read a tile's index, pass a squeeze or, as a sort's keys, come
  out of inline assembly have a provable length only in a kernel that takes
  no signed-integer extremum
  (`fragment_context._fragment_logical_shape` and
  `_static_selection_extent`, by
  `handler_ops.kernel_has_signed_integer_extrema`), so the sorts, top-ks and
  bounded gathers that those rows make provable add no program that reaches
  this gap. That gate goes when the gap is closed.

- Since: on origin/main, where the directly joined chain and the chains
  through views, copies and identities are wrong as well (764 of the 1,449
  cases; main keys the Int32 combine of a reduction loop only). Narrowed by
  "[cutedsl] Fix integer extrema in reductions and register regions" (the
  accumulates of reductions, register programs), "[cutedsl] Add
  cute_guarded_lanes, cute_fmnmx_extrema and N-D packet tile seeds" (directly
  joined elementwise links and the link a loop carries), "[cutedsl] Fold
  vector lanes in the reduction's own dtype" (the lane fold of an integer
  extremum) and "[cutedsl] Follow views and copies in integer extremum chains"
  (links behind views, copies, value identities and variables: 696 wrong
  cases of the 1,449 before it, 78 after).

- Why deferred: the complete workaround is unsigned keys on every Int32 and
  Int16 extremum, and it does not fit the backend as it is.
  - The grouped GEMM worklist schedule, the row-union MMA pipeline and the
    persistent tcgen05 plan read the plain text of their Int32 index extrema
    back. With keys on every elementwise extremum 277 tests of the CuTe CPU
    lane fail (the `test_cute_grouped_*` modules,
    `test_cute_shared_rhs_grouped.py`, `test_cute_flex_score_mod.py`,
    `test_cute_mma_dag_scalar_indices.py`). Following a chain through every
    elementwise node instead, the rule that needs no list of operations,
    fails 275 tests of that lane (267 in 15 grouped and shared-RHS matmul
    modules), keys extrema that are no chain (`inner + 1`) and changes one
    ported better-benchmark kernel.
  - A top-k's sorting networks are built from integer `torch.fmax` /
    `torch.fmin` over encoded keys; keying those slows a default bf16 top-k
    by 20% on a B200.
  - Form 6 has no extremum in the generated code to put keys on.
  - Forms 4 and 5 are identities by their operations alone and were found by
    the last review of "[cutedsl] Follow views and copies in integer extremum
    chains", which ships without them. Measured as an experiment on top of that
    commit: one pass over the graph in order for the walk towards a link's
    users, and a walk back through consecutive widening conversions, make all
    54 cases right, change no pinned test, no other probe table and no ported
    kernel, and pass the CuTe CPU lane. They need pins and a review.
  Closing forms 1 to 3 for good takes keys on every Int32 and Int16 extremum,
  and so the matmul lowerings changed to read keyed index text. A ptxas that
  keeps the negation closes all seven, and the keys can then go.

- Pinned by: `test/test_cute_integer_extrema.py::
  test_numeric_extrema_keep_the_plain_form` holds form 7's signed code (its
  docstring names the wrong results). No test holds the wrong results of
  forms 1 to 6. The rule next to them is pinned in
  `test/test_cute_fmnmx_extrema.py`: what is keyed by
  `test_the_links_of_an_int32_or_int16_chain_compare_unsigned_keys`,
  `test_lower_clamp_bounds_a_relu_and_a_carried_maximum_are_links`,
  `test_links_that_copies_and_views_separate_compare_unsigned_keys`,
  `test_links_that_value_identities_separate_compare_unsigned_keys` and
  `test_an_extremum_that_reads_the_variable_of_another_is_keyed` (the later
  link only); what stays plain, and has to while other lowerings read the
  text, by `test_extrema_outside_a_chain_keep_the_plain_form`,
  `test_a_conversion_that_narrows_the_value_is_no_identity` and the plain
  look-alikes of the identities test. On a GPU,
  `test/test_cute_guarded_lanes_cuda.py::
  test_chains_of_integer_extrema_of_negated_values_equal_eager` compares the
  covered chains with eager; a fix for a form above adds it there. The gate
  on those rows is pinned by `test/test_cute_integer_extrema.py::
  test_computed_keys_add_no_sort_to_a_kernel_with_an_integer_extremum`,
  `test_computed_operands_add_no_gather_to_a_kernel_with_an_integer_extremum`
  and `test_a_kernel_that_is_being_lowered_counts_as_one_with_an_extremum`,
  which go with it.

## tensor-descriptor-choices-use-the-current-gpu

- Area: `ConfigSpec` load, store, atomic and prefetch indexing choices
  for an explicitly targeted GPU, and the descriptor-dependent epilogue
  choices. CuTe and Triton share this detection.
- What is wrong: With Triton's tensor-descriptor API installed, put an
  SM80 A100 at the current ordinal and request an SM100 B200 at another
  ordinal. In a fresh process, this reports an SM100 target but no
  `tensor_descriptor` choice:

  ```python
  spec = ConfigSpec(backend=CuteBackend(), device=torch.device("cuda:1"),
                    target_device_capability=(10, 0))
  print(spec.target_device_capability, spec.valid_indexing_types())
  ```

  With simulated device properties, the result was `(10, 0)` and
  `("pointer", "block_ptr")`. Reverse the two devices in another fresh
  process and request `(8, 0)`: the SM80 spec incorrectly offers
  `("pointer", "tensor_descriptor")`. Atomic and prefetch choices
  follow the same wrong-device decision. The calculation caches one
  answer based on `torch.cuda.current_device()`. Bound kernels already
  pass the target's capability explicitly; direct CuTe specs can now
  resolve it from their requested device, but share the same indexing
  calculation. These are reproduced configuration results, not measured
  kernel failures on mixed hardware.
- Since: Reproduced on upstream main at `f1d2bf392` with the explicit
  capability used by a bound kernel, and on the direct-spec path after
  requested-device capability resolution.
- Why deferred: A target-aware answer must agree across the search
  space, descriptor lowering and epilogue validation, while preserving
  Triton's installed API checks, ROCm/XPU behavior and saved configs.
  Changing only the indexing menu can advertise a descriptor that a
  later stage still rejects. End-to-end validation of both directions
  requires devices on opposite sides of the SM90 boundary; the release
  was qualified on homogeneous B200s.
- Pinned by: No test pins the incorrect indexing choices.

## grid-floors-use-the-current-gpu

- Area: the search floors of the grid block sizes
  (`ConfigSpec.raise_grid_block_minimums`; Triton, Gluon, TileIR, CuTe and
  FlyDSL, the backends whose grid policy raises them) and what reads
  them, in a process that uses GPUs with different numbers of compute
  units.
- What is wrong: The floors are sized from a budget of
  `num_compute_units() * 64` programs for each root grid (a floor is
  rounded down to a power of two, so the grid at the floors can be larger
  than the budget). `num_compute_units` (`helion/_compat.py`) reads
  `torch.cuda.current_device()`, not the device a kernel is bound for, and
  caches its first answer for the process. With a device 0 of 128 compute
  units and a device 1 of 148 (simulated device properties), it returns
  128 with device 0 current and 128 again with device 1 current; a fresh
  process with device 1 current gets 148. The floor follows the count:

  ```python
  for tile in hl.tile(x.size(0)):  # x: fp32, [262145, 64]
      out[tile] = x[tile, :].sum(-1)
  ```

  starts its search at blocks of 32 rows with 128 units and at blocks of
  16 with 148 (CuTe, CPU bind, the probe patched to each count). So a
  kernel bound for device 1 gets one floor or the other by which device
  the process asked about first. Seeds that read the floors follow them,
  bound the same way. That loop's `cute_subwarp_rows` seeds take blocks
  of 32 rows with 128 units and of 16 with 148. The fallback seed
  (`CuteFallbackTileHeuristic`), the one seed of an int32 add over
  `[3001, 289]` tiled along both dims, takes blocks of `[32, 2]` and of
  `[16, 2]`. A 1-D pointwise loop of more than a warp does not show it at
  these sizes: its search starts at a warp whatever the budget gives
  (`floor_single_axis_pointwise_warp_search`), so an int64 add over
  262145 elements starts at blocks of 32 with either count. These are
  reproduced configuration results, not measurements on mixed hardware.
- Since: on `main` when the entry was added (the probe and the floors
  reproduced at `377b8f286`, the floors again at `a5e5b3a09` and at
  `fd96941c2`).
- Why deferred: The floors belong to a bound kernel, and devices can share
  one: the binding key holds the device type and its compute capability
  (`_device_specialization_key`, `helion/runtime/kernel.py`), and the SM
  count or a product name only where the backend's seed heuristics ask for
  it (the specialization facts they register, or own when they fire; the
  named targets of `compiler_promotion_specialization_key`); it does not
  hold the device. Reading the count of the spec's own device in the floor
  (`device_num_sm(self.device)` for a CUDA device) would correct GPUs
  whose kernels are bound apart; GPUs whose counts differ would still
  reuse the first binding's floors wherever they share one bound kernel. A
  whole fix puts the count into the binding key of every kernel with a
  floored grid, which changes which bound kernels and search spaces
  devices share on these backends, and it has to be agreed with the CPU
  models and tests that give the two probes different counts (128 for
  `num_compute_units`, the modelled device's 148 for `device_num_sm`).
  Checking it on a device takes a machine with two kinds of GPU.
- Pinned by: none.

## amd-cdna-tunables-follow-the-first-current-gpu

- Area: the Triton backend's AMD CDNA tunables, which
  `TritonBackend.supports_config_key`, `ConfigSpec` and its cache-modifier
  and eviction-policy menus gate on `_compat.supports_amd_cdna_tunables()`:
  `matrix_instr_nonkdim`, `xcd_remap` and the `.cg`, `.cs` and `.wt` cache
  modifiers (`flatten_dot_stores` asks the compile device instead,
  `_compat.is_amd_cdna_device`). Reached on a ROCm host whose GPUs mix CDNA
  and RDNA architectures.
- What is wrong: `supports_amd_cdna_tunables()` reads the architecture of
  `torch.cuda.current_device()` through the `functools.cache`d
  `_amd_base_arch()` and `_is_amd_cdna()`, so every kernel of the process
  gets the answer for the GPU that was current at the first call, not for
  the device it is compiled for. Simulated with device 0 an RDNA gfx1100
  and device 1 a CDNA gfx942 (patched `torch.cuda.current_device` and
  `get_device_properties`, `_compat._is_hip` forced true), a fresh process
  that first asks with device 0 current answers False again with device 1
  current, and `TritonBackend().supports_config_key("matrix_instr_nonkdim")`
  (likewise `xcd_remap`) stays False, so a kernel whose tensors are on
  device 1 rejects such a config as `Unsupported config keys` and leaves
  the tunables out of its search. In the other order both answers are
  True, and a kernel on the RDNA device is offered `matrix_instr_nonkdim`
  and the CDNA cache modifiers in its search; `xcd_remap` is accepted there
  but stays out of the search, since `ConfigSpec.num_xcd` follows the
  compile device. Not measured on mixed hardware.
- Since: on `main` when the entry was added (reproduced at `4c10a917f`).
- Why deferred: the same gate also sets the `num_warps` and `num_stages`
  ranges, the eviction-policy and cache-modifier menus and the backend's
  `matrix_instr_nonkdim` fragment; neither the gate nor
  `Backend.supports_config_key(key)` takes a device. Making all of them
  follow the compile device changes the search spaces, fingerprints and
  normalized configs of existing AMD kernels on the hosts it reaches, for
  tunables the change that added this entry does not otherwise touch, and
  judging that takes a host that mixes CDNA and RDNA GPUs.
- Pinned by: none.

## amd-cdna-gate-counts-gcn5-apus

- Area: the Triton backend's AMD CDNA tunables gated on
  `_compat.supports_amd_cdna_tunables()` (`matrix_instr_nonkdim`,
  `xcd_remap`, the `.cg`, `.cs` and `.wt` cache modifiers, the AMD
  `num_warps` and `num_stages` ranges and eviction-policy menu), on a ROCm
  host whose GPU is a GCN 5 APU, `gfx909` or `gfx90c`.
- What is wrong: `_compat._is_amd_cdna()` counts every architecture from
  `gfx908` to `gfx9ff` as CDNA, so it answers True for these two APUs, which
  LLVM's AMDGPUUsage lists as GFX9 APUs without MFMA instructions. With
  `torch.cuda.get_device_properties` patched to report `gfx90c:xnack-` and
  `_compat._is_hip` forced true, `supports_amd_cdna_tunables()` is True and
  the search of a Triton matmul offers `matrix_instr_nonkdim` (0, 16, 32)
  and the CDNA cache modifiers. What Triton does with those choices on such
  a GPU was not measured (no such hardware here). `flatten_dot_stores`
  leaves the two out (`_compat.is_amd_cdna_device`).
- Since: on `main` when the entry was added (reproduced at `4c10a917f`).
- Why deferred: normalization fills in `matrix_instr_nonkdim` for every
  Triton kernel there, so configs saved on these GPUs carry it. Leaving the
  APUs out of the gate makes those configs fail with `Unsupported config
  keys`, which the rule that saved Triton configs keep loading forbids. A
  fix needs these keys accepted and dropped on such targets while RDNA keeps
  rejecting them, and judging what the narrower menus do to the search there
  takes the hardware.
- Pinned by: `test_saved_amd_tunables_keep_loading_on_a_gcn5_apu` in
  `test/test_flatten_dot_stores.py` (saved configs keep loading).

## index-tensor-out-of-bounds

- Area: compiled kernels, Triton and CuTe backends: a load or a store in a
  device loop through an index tensor. Pallas backend: a rolled scalar
  load through a 0-d index tensor below 0, which
  `negative-symbolic-int-index-not-normalized` measures.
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
  outside the tensor. When an unsigned word from a pointer-table member or
  a widened integer half of a virtual unbind can change a subsequent
  computation, CuTe checks both bounds of unproved tensor coordinates in
  their logical integer width. A partial tile still checks its active lanes
  as well as their computed positions. An upper-only proof keeps the
  lower check on these signed coordinates. In these kernels, and on a
  copy whose member subscript includes a rank-zero tensor, a two-dimensional
  pointer-table copy retains the selected offset and member bound at the
  source. A matching store with independent table lanes writes the original
  loaded value. A protected unmasked vector read of a singleton input,
  member or ordinary tensor, broadcasts its only element. Outside
  these cases a partial-tile mask can still omit the live index bound. A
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
  through an index tensor. One outside `[-size, size)` has no row: a
  gather gives 0 for it (NaN through the one-hot product where a float
  table holds a NaN or an infinity:
  `pallas-one-hot-products-spread-non-finite`) and a store stores
  nothing, where eager raises. Measured under `pallas-interpret`, which
  has no other lowering, with index tensors of one dim that fill their
  block. An int32 store through an index tensor is refused by name, and
  an atomic through one raises `NotImplementedError`. A 0-d index
  tensor is a scalar index, not a gather:
  `negative-symbolic-int-index-not-normalized`.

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
- Why deferred: a fix decides what an index out of range means in device
  code (eager PyTorch raises) and adds a mask or a check to every indexed
  load and store of every backend, whose generated code and timing change.
- Pinned by: reference mode's side only (no test holds the compiled store),
  in
  `test/test_ref_eager.py::TestRefEagerMisc::test_store_leaves_out_index_elements_out_of_range`;
  the placed worklist's rows in
  `test/test_cute_grouped_row_placement.py::test_placed_rows_are_the_rows_of_the_source`;
  the wrapped flat index in
  `test/test_cute_ragged_k_gemm.py::test_a_wrapped_flat_index_uses_the_modular_reduction`
  (the ordinary lowering's bound and the interpreted source, beside the
  ragged-K lowering's statements) and, on the device,
  `test_a_row_reached_through_a_wrapped_index_on_device` (the three
  kernels).

## non-boolean-extra-mask

- Area: `hl.load` and `hl.store` with an `extra_mask` whose type is not
  boolean: reference mode, Triton and CuTe.
- What is wrong: the readers of one mask read it four ways, and the
  docstrings of `hl.load` and `hl.store` do not say which type a mask has.
  With `x` of shape (4, 3) and a mask of one value a row,

      for g in hl.grid(4):
          flag = keep[g]
          for t in hl.tile(3):
              out[g, t] = hl.load(x, [g, t], extra_mask=flag)

  and the same loop with `hl.store(out, [g, t], x[g, t], extra_mask=flag)`:
  - The reference load (`RefMode.EAGER`) joins the mask to its bounds masks
    by `&` and hands the result to `torch.where`. An int64 mask raises
    "where expected condition to be a boolean tensor". A uint8 mask is read
    by its low bit, under a deprecation warning of torch: [2, 3, 1, 0]
    loads rows 1 and 2. A float mask raises `NotImplementedError` in the
    `&`.
  - The reference store converts the mask (`extra_mask.to(torch.bool)`)
    and reads its truth: an int64 mask [2, 3, 3, 3] stores all four rows,
    [0, 1, 2, 3] rows 1 to 3.
  - The Triton load joins the mask to the tile masks by `&` and reads the
    low bit: under `TRITON_INTERPRET=1` an int64 mask [2, 3, 3, 3] zeros
    row 0 and loads rows 1 to 3, and [0, 1, 2, 3] loads rows 1 and 3.
  - The Triton store refuses the mask, under the same interpreter: "Mask
    must have boolean scalar type".
  - CuTe reads the mask's truth in both: the generated load is
    `... .load() if flag and mask_1 else cutlass.Float32(0)`, and the
    store stands under `if flag and mask_1:`.
- Since: on `main` when this entry was added (each line above reproduced
  on `6972d8c3b`, on a CPU).
- Why deferred: which reading is the language's is a decision about public
  behaviour. Any choice alters generated Triton code and the results of
  programs that compile today, or what reference mode accepts, in
  subsystems that the commit which added this entry does not touch.
- Pinned by: none. `test_a_masked_load_keeps_the_ordinary_lowering` in
  `test/test_cute_ragged_k_gemm.py` binds two kernels with an int64 mask
  and renders them under CuTe, to show that a lowering declines a masked
  load; it runs them neither in reference mode nor on a device.

## cute-grouped-launch-reads-offsets-of-another-integer-type

- Area: CuTe backend, the grouped schedules of a kernel that reads its
  groups on the device (the tcgen05 worklists over an offsets or a
  split-sizes layout, and the dense row union and the register-MMA row
  union of a matrix that the groups share), launched with a layout of
  another integer type than the one their bind had. Two launches reach it:
  the function that a bind compiled, called with other tensors than the
  bind's (`BoundKernel.compile_config` returns it), and host code that
  retypes the layout at the launch alone. A masked 256-row offset pair
  offered with `tcgen05_grouped_specialized_int=True` also checks the type of every
  tensor before the raw compiled function runs any host code.
  A call of the kernel or of a
  bound kernel binds for the tensors of the call and does not reach it: a
  bind for a layout of another type than int32 gets neither row union, and
  the generic lowering reads each entry in its type. Three kinds of
  launch are held to the bind's type and, but for the one case that the
  first names, do not reach it either: a row union whose output the
  launch guards (`MmaDagAliasGuard`: the guard refuses every other type
  but a narrower signed one, which reaches the arithmetic in the bind's
  type alone, the last consequence below); a worklist behind the launch's
  guard of a caller's output (one on immutable descriptors, or one with
  `tcgen05_grouped_balanced_workers="retire_idle"`), which is held to the
  bound layout of every read; and
  a worklist whose plan names the type of its layout
  (`device_layout_dtype`), whose launch on a layout of any other type is
  refused by name: a worklist that stores a program of its accumulator
  (`grouped_worklist_program`; behind the launch's guard of a caller's
  output, which borrows the output's descriptor, it names none and is
  held to the bound layout of every read, as above; behind the guard of
  the program's stored tensors alone
  (`cute_mma._guarded_program_buffers`), which holds the layout of no
  read, it names the type), a worklist
  whose rows are placed through a table (`grouped_row_placement`), a
  worklist whose weights are read through a permuted view of their rows
  (behind the launch's guard of a caller's output it is held to the
  bound layouts instead, as the kind above), an N,M ring past seven
  stages, a row tile
  above 128 rows on a buffer whose row tile the worklist heuristic
  reopened (on a scalar-keyed bind only a checked search config names
  the type; explicit unmarked configs preserve the original route), and an
  M,N worklist of a held bind with static shapes whose
  worklist owns its root loop and has no fresh-output proof, an M,N
  worklist over weights stored along N, a 1-CTA M,N worklist
  (`cluster_m=1, source_m in (64, 128)`), an unpadded-offset worklist
  (`offsets_implicit_zero`), a `GROUPED_MAILBOX` CLC worklist
  (`mailbox_clc`), a grouped dual-B worklist (1-CTA or 2-CTA),
  any worklist on a narrow-carrier bind (`grouped_carrier_bm < 256` or
  `grouped_carrier_bn < 128`), a worklist with a grouped pointwise epilogue
  or scatter-add sink (`grouped_epilogue`), a gathered-A or pointwise
  A-prologue worklist (`tcgen05_grouped_a_producer`), a wide-N
  (`mma_n=512`) or cooperative N-cluster (`grouped_a_coop`) worklist, and
  a worklist whose panels hold
  mixed rows (`tcgen05_grouped_mixed_rows`), each with that proof too
  (`cute_mma._worklist_names_layout_type`), and every config of a
  ragged-K grouped GEMM, whose rewritten launch plan names the type
  (`ragged_k_gemm_codegen.rewrite_plans`). An N,M worklist on the 64-row
  source tile does not reach it either: its launch takes an int32 layout
  alone ("source64 device offsets require the proved Int32 layout
  dtype"). Every other worklist config reaches it, the default and the
  other seeds of a bind among them, and so does each row union into an
  output that is proved fresh.
- What is wrong: the kernel loads each entry of the layout by the width of
  the launch's type, as a signed number, and converts it to the type of
  the bind before the source's arithmetic runs (`cutlass.Int32(load)` in
  the code of an int32 bind). Two kinds of entry become another number.
  One that the bind's type does not hold, in a wider type: the launcher's
  own check takes an int32 and an int64 layout for any worklist but the
  N,M one on the 64-row source tile (and every worklist whose plan names
  `device_layout_dtype`). And one
  in the upper half of an unsigned type: the two row unions, whose launch
  takes every integer type that the launcher has a pointer type for, read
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
- Why deferred: too large by the second meaning in `AGENTS.md` (Fix What
  You Find): each repair alters what launches that work today are served,
  or what their kernels compute, in the load and the conversion of a
  layout's entries in the prologues of the worklists and row unions that
  binds have today, which the commit that added this entry leaves as they
  are, and judging it takes device runs of each schedule. Four repairs
  were weighed. Refusing a layout by its type turns away launches that are
  right today: a wider layout whose entries and their differences the
  bind's type holds, an unsigned one whose entries lie in its lower half
  and do not decrease, a narrower signed one whose own arithmetic does
  not wrap. Where a launch
  is refused that way, it is one of a worklist that no bind has for its
  default or among its seeds without the commit that added this entry, one
  of the worklist over a view of the weights' rows, whose kernel had no
  worklist before the commit that took the view (the generic lowering,
  or, where the view's worklist runs a program of its accumulator, no
  lowering at all; that commit names the refusal), or one of a row union whose output the launch guards: a launch
  into memory
  that the kernel does not own, where the guard holds each tensor to the
  layout that the kernel addresses, the offsets' type with the rest. Here
  the launches would be those of the default and the seeds of every bind
  of these schedules. Reading the entries at the launch, and refusing an
  entry that the bind's type does not hold, copies the layout from the
  device at every launch of a schedule whose point is that the device
  reads its groups, and judges a CUDA graph by the entries of its capture,
  which the layout of a replay need not hold. Converting the layout to
  the bind's type on the host before a launch repairs an unsigned table
  alone (a wider entry is narrowed there as in the kernel, and the
  arithmetic stays in the bind's type), needs the bind's type in the plan
  of every kernel of these schedules, and launches the kernel on a copy
  that has to outlive the launch, under a CUDA graph for as long as the
  graph is replayed; by reading, nothing of it was built. Clamping an
  entry in the type of the launch before the conversion, or loading it by
  the launch's signedness (which also needs a pointer type of every
  unsigned width in what the launcher marshals), changes the generated
  code of every kernel of these schedules, and with it the code of every
  such kernel that is cached or tuned.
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

- Area: CuTe backend, grouped tcgen05 worklists in a kernel whose root loop
  holds a statement of its own beside the grouped matmul and its store: the
  worklist that the autotuner's heuristic promotes to the default of a 256-row
  bind, that bind's worklist seeds, and a worklist config given explicitly to
  any bind. A 128-row bind is offered no worklist beside such a statement. An
  N,M ring past seven stages and a guarded caller's output are neither offered
  nor compiled there, and the collective-MMA coordinates stay out of such a
  bind's search (`Tcgen05GroupedWorklistAnalysis.owns_every_write`).
- What is wrong: the heuristic's proofs look at the matmul and at what reads
  its nodes, not at such a statement. The collective path decides about it
  when it generates the code. It runs the rest of the loop body once a
  thread: it keeps a statement over values that are uniform across the work
  tile, and it refuses one that reads per-element tile coordinates and,
  under a CTA pair, an `hl.atomic_add`. A statement that runs for every row
  or column of the tile under every K block that a worklist of the bind
  can take leaves the kernel no worklist plan (one under some K blocks
  alone leaves it the worklists of the others), and so does
  the `hl.atomic_add` of one element that was measured below, which runs
  once a tile: such a bind lists no worklist and its default is a generic
  one. Two things are left.
  A statement that the collective path keeps runs once a thread of every
  CTA, not once a tile. And a worklist config given explicitly to a bind
  with a refused statement raises `BackendUnsupported` where it is
  compiled. This includes effectful inline assembly consuming a side load
  or a manufactured per-element index.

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

  With BF16 operands of 256 rows, 256 reduction columns and four groups of
  512 output columns, an output the kernel allocates, static shapes, 32-bit
  row indices and registered block sizes of 256, 128 and 64, the default is
  the promoted N,M worklist (`block_sizes=[256, 128, 64]`,
  `tcgen05_grouped_mode="worklist_nm"`, a CTA pair); it and the bind's 11
  seeds compile, and the print stands at the top level of the kernel
  function: it runs once a thread of every CTA, not once a tile. The
  generic lowering does not print it once a tile either: under
  `block_sizes=[128, 16, 16]`, the default that this bind has without a
  worklist, the print stands in the loop over a thread's lanes
  (`for lane_0 in range(8):`), outside every test of a row or a column,
  and every thread of every CTA prints it once a lane. A
  statement that the collective path refuses leaves the kernel no worklist
  plan: with
  `hl.atomic_add(counts, [0], 1)`, `hl.atomic_add(kept, [tn], other[tn])`,
  `kept[tn] = other[tn]` or `hl.device_print("column ", kept[tn])` as the
  last statement the bind's default is a generic config
  (`block_sizes=[128, 16, 16]`) that compiles the statement per element,
  and it lists no worklist seed. Measured by binding and rendering on a
  CPU.
- Since: on `main` when this entry was added.
- Why deferred: too large by the first meaning in `AGENTS.md` (Fix What You
  Find): the fix is a redesign of how the collective path runs a statement
  that it keeps, not a local correction. The bind already plans no worklist
  beside a statement that reads per-element tile coordinates
  (`_per_element_statement_beside_the_product`, asked by
  `analyze_tcgen05_grouped_worklist`), which is why those forms have a
  generic default. What is left is a statement that the collective path
  keeps: it emits the rest of the loop body at the top level of the kernel
  function, where every thread of every CTA runs it. Running it once a
  tile means choosing one thread of one CTA of the tile for each kind of
  statement that is kept (a print, a store of a constant, a store of a
  worklist entry), in the code that the collective path emits for every
  worklist. A gate at bind on every kept statement instead takes the
  worklist, and the default promoted from it, from kernels that run
  exactly today: a store of a worklist entry beside a host worklist among
  them (the tests below), and a store of a constant, whose value does not
  depend on how often it runs. A gate on the print alone (no worklist
  planned or promoted beside a kept print, or the refusal of a print of
  an element widened to every print) does not repair the print: the
  kernel then has the generic default measured above, which prints the
  text once a lane of every thread, and it loses a worklist whose stores
  are exact. Printing once a tile is a change to how this backend runs a
  statement of a tile's body that reads no element, in the generic
  lowering as in the collective path.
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

## bound-tensor-builtin-typed-as-any-callable

- Area: host type propagation (`CallableType.propagate_call`), under every
  backend: a method of a tensor that reaches a host call through a value.
- What is wrong: the value is the tensor's bound builtin (`getattr(x,
  name)(...)`, a name that holds `getattr(x, name)`,
  `torch.Tensor.name.__get__(x)(...)`), and its call is typed as any
  callable's, with the tensor none of the call's tensors, where
  `x.name(...)` is typed as the method call.
  - With a tensor argument and a tensor result the bind aborts. The host
    statements `out = torch.zeros((m, n), dtype=a.dtype, device=a.device)`
    and `getattr(out, "set_")(a)`, ahead of a device loop that stores to
    `out`, raise `TorchOpTracingError: AttributeError: 'NoneType' object
    has no attribute 'startswith'` under the Triton and the CuTe backend:
    once the call has run, the check for a torch operation in the wrapper
    reads the callable's `__module__`, which is None for a bound builtin.
  - Without a tensor argument the call binds, and the host trace does not
    track the receiver as it tracks the tensors of a method call. `value =
    torch.zeros_like(x)` for a 5x7 `x`, then `if flag > 0: getattr(value,
    "t_")()`: bound with `flag == 1` under static shapes, the generated
    host code launches a grid of 7 rows for a call with `flag == 0`, whose
    tensor has 5 rows. With `value.t_()` it launches 5.
  - Measured on a CPU against the source of `main` by 25 cases, not in the
    tree, that bind kernels in the two spellings: 12 fail under the CuTe
    backend and 10 of the 21 that Triton runs, by the abort, by the launch
    above, or by a TensorOperationInWrapper warning that `getattr(x,
    "neg")()` does not give and `x.neg()` does.
- Since: on `main` when the entry was added.
- Why deferred: too large by the first meaning in `AGENTS.md` (Fix What You
  Find): the fix is a redesign of how host typing types a call of a
  tensor's method, one path where there are two, not a local correction.
  The two paths differ in more than the receiver: the method path
  (`TensorAttributeType.propagate_call`, `helion/_compiler/type_info.py`)
  has its own argument handling and lacks checks that the callable path
  makes (`CallableType.propagate_call` of that file: a collection that
  stands for its elements, the wrong-device warning), and the callable
  path gives the host trace's trackers the call's arguments alone
  (`track_runtime_layout_mutations`, `propagate_runtime_tensor_layout` and
  `register_tensor_factory_layout` of `CompileEnvironment`,
  `helion/_compiler/compile_environment.py`). Each local correction moves
  one difference and leaves the others. Typing the bound call as the
  method call changes host typing and diagnostics for both spellings,
  under every backend: the bound spelling would lose the callable path's
  checks or the method spelling gain them. Keeping the callable's typing,
  reading a `__module__` that is None and handing the receiver to the
  trackers lets the programs that abort today bind, and has to settle what
  the trackers do with the receiver of a bound call, as they act on a
  method call's: the storage offset behind a conditional `set_`, a change
  of rank under an `if` on a compile-time value in a bound call that binds
  today, and the layout of the `new_*` factories of a receiver whose
  layout the launch chooses.
- Pinned by: for the grouped CuTe schedules, three tests of
  test/test_cute_grouped_read_sink.py,
  `test_a_method_called_through_a_value_proves_nothing`,
  `test_a_method_called_through_a_value_is_held_under_no_index_type` and
  `test_a_result_with_its_receivers_storage_is_no_fresh_output`. A bind
  that calls a method through a value is not held
  (`cute_mma._held_bind_proven`), under 32-bit row indices or 64-bit ones:
  it keeps the plan it had and takes nothing that asks for a held bind. No
  test holds the abort or the launch.

## triton-native-nested-range-width

- Area: Ordinary nested `hl.grid` and `hl.tile` on Triton, Gluon and TileIR.
  Cartesian roots, descriptors and CuTe fragment loops use separate lowering.
- What is wrong: Ordinary native loops can narrow bounds to the storage
  index type. With Int32 indexing, two Python arguments `lo=2**32` and
  `hi=4` make an empty `hl.grid(lo, hi)` execute four times. A vector
  `hl.tile(-64, hi, block_size=4)` with Python `hi=129` and Int8
  indexing can skip all 49 tiles. Loaded wide integers
  can narrow too: for an interval starting at `2**32 + 1`, an Int32
  counter can enable all four lanes of a partial tile. Int64 indexing
  gives zero and 49 iterations for these two Python examples. Widen an
  expression's operands before doing arithmetic that might overflow.
  Even with Int64 indexing, the increment after the last live tile must
  fit. With loaded bounds `[2**63 - 3, 2**63 - 1)` and width 4, that
  increment wraps below the stop and the loop can continue. A dynamic
  descending stride also cannot rely on the native normalization of a
  literal negative step. Iterate over a bounded zero-based span and
  add the base to each live coordinate instead.
- Since: The narrow-header cases reproduce on unmodified main at
  `0092ca313`; the dynamic-stride and loaded-bound cases also reproduce
  on the stack base `4b86f71b0`.
- Why deferred: These native counters are also used for grouped GEMM and
  jagged attention. A general replacement has to preserve their native
  fast paths and saved static-range configs while handling tail masks,
  signed and unsigned arguments and dynamic stride direction. Widening
  all potentially large counters changes compiled code for ordinary
  inputs. This root-grid change leaves the native lowering in place;
  selecting and measuring a replacement is a separate compiler change.
- Pinned by: The native nested-loop compatibility tests exercise working
  boundary and saved-config behavior, not the incorrect iteration counts.

## observed-tile-count-arithmetic

- Area: An observed `tile.count` inside an ordinary nested device
  loop. Root tiles and eager evaluation have separate count paths.
- What is wrong: On Triton, a nested tile over loaded Int8 bounds
  `[-64, 65)`, width 4 and `index_dtype=torch.int8` executes 33 tiles
  but can report -31. With loaded signed Int64 bounds
  `[-2**62, 2**62 - 1)`, width 4 and `index_dtype=torch.int64`,
  adding 3 for ceiling division can overflow even though the result
  fits. At width 1, `[-2**62, 2**62)` needs a count above INT64_MAX.
  Pallas likewise cannot represent a count above INT32_MAX in a
  signed scalar with JAX 64-bit arithmetic disabled.
- Since: These nested calculations reproduce on main and the
  originally submitted Cartesian-grid patch. The Triton Int8 loop's
  iteration count and stored value were checked in its generated code.
- Why deferred: A replacement must preserve the signedness of the native
  loop's endpoints through each backend's integer conversions, retain
  Python arithmetic for static bounds, and define how a body consumes a
  result larger than a signed device value. Direct conversion to Uint64
  can zero-extend negative CuTe values; casting both Pallas bounds to
  UInt32 can discard a full word of distance. If the bounds are known
  on the host, pass the calculated count as a representable scalar.
  Split larger intervals if the result does not fit.
- Pinned by: none of the incorrect counts are required by tests.

## cute-nested-loop-narrows-runtime-bounds

- Area: ordinary nested CuTe loops with a signed 32-bit counter, including
  those with 8- or 16-bit storage indices. A gather
  that reads its source tile again checks dynamic loop bounds before that
  read. Computed fragments use a separate lowering
  ([fragment loop widths](https://github.com/pytorch/helion/pull/4672)).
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
- Why deferred: inserting a trapping check before every nested loop
  prevented 202 existing CuTe tests from selecting or compiling their
  schedules, including collective matmuls with bounds read from GPU
  memory. A general fix must preserve those schedules while widening their
  counters or checking their operands before narrowing. The wrap after
  the last tile takes the same fix: the Int64 counter that the loop of a
  gather has, or a check of where the last tile ends.
- Pinned by: none for the incorrect no-gather result, and none for the
  loop that does not end.

## cute-segment-worklist-runs-every-row-of-a-record

- Area: the CuTe tcgen05 segment-metadata worklist (a grouped GEMM whose
  root runs one work item a record of a metadata table), under a config that
  names `tcgen05_grouped_mode="worklist_nm"` (or a search that picks it),
  for a root whose M range is one tile of its M block's largest size: the
  upper bound the block's registration records, which is the size the
  kernel passes to `hl.register_block_size` rounded up to a power of two
  (256 for a registration of any size from 129 to 256), or the block's
  literal size.
- What is wrong: the worklist takes a record's row count from the metadata
  and computes every row the record names, where the source's root stops at
  its M range. The idiom's earlier spelling is
  `hl.tile([records.size(0), 256, n], block_size=[1, block_m, block_n])`
  with `block_m = hl.register_block_size(256)`, its rows masked with
  `tile_m.index < records[work.begin, 2]` (`_selected_kernel` of
  `test/test_cute_deepgemm_selected.py`,
  `benchmarks/cute/deepgemm_selected_path.py`). The source computes at most
  the first 256 rows of a record, and so does the kernel's default config,
  which is the generic lowering: for a record of 449 rows the interpreted
  source (reference mode) writes rows 0 to 255 and leaves the rest as
  allocated, and the default config's row loop is the root's
  (`num_blocks_1 = cutlass.Int32((cutlass.Int64(256) + _BLOCK_SIZE_0 - 1)
  // _BLOCK_SIZE_0)`). The worklist, which renders only under the config
  that names it, differs from both: the launcher's
  `validate_tcgen05_grouped_worklist_rows` holds a record inside the
  activations' rows, not inside the root's range, and accepts a record of
  449 rows under `source_m_tile=256`. Rows 256 to 448 of that record are
  stored by the worklist and left alone by the source. In a fresh output
  they hold what the source leaves uninitialized; the proof also takes a
  store into a caller's tensor, whose values they replace.

  Every other spelling is held to the rows: the root's M range reaches the
  activations' rows, or the kernel is no worklist candidate. A range that
  reaches them is the rows themselves, the rows in whole tiles
  (`((a.size(0) + 255) // 256) * 256`, which keeps the M block's
  [128, 256] sizes at every row count) or a constant that static shapes
  show to be no less. One tile of the block's largest size is the one
  range inside the rows that still has the worklist. The size is the
  rounded bound, not the number the kernel wrote: a 256-row range on a
  block that registers 192 has the worklist, with the gap described
  above (rows 256 to 448 of a 449-row record), and a 192-row range on
  that block does not.

  The source's and the default config's rows are read on a CPU on `main`
  (reference mode; the render); the worklist's are those of the device
  tests named below.
- Since: on `main` at `a157afaba` when the entry was added, where a root
  of any M range has the worklist.
- Why deferred: what is left is to refuse the one-tile spelling, and
  every kernel of the idiom spells it: ten in the repository (in
  `test/test_autotuner_heuristics.py`,
  `test/test_cute_deepgemm_selected.py`,
  `test/test_cute_grouped_worklist_runtime.py`,
  `test/test_cute_shared_rhs_grouped.py`,
  `test/test_cute_tcgen05_direct_entry_tma_operands.py`,
  `benchmarks/cute/deepgemm_selected_path.py`,
  `benchmarks/cute/grouped_gemm_provider_campaign.py` and
  `pretuned_kernels/grouped_gemm_deepgemm`), and a user's kernel written
  after them. Refused, the config that names such a kernel's worklist,
  which computes every row today and which its tests expect to, is an
  InvalidConfig until the root is respelled: that alters what working
  programs outside this change do (benchmarks, a pretuned kernel and their
  saved configs). The respelling was measured on a device, on `main` at
  `6972d8c3b`: with the nine roots of then in whole tiles, the GPU lane of the
  eight modules that hold or bind them passes but for two pins that move
  with the spelling
  (the worklist fact's static M of 256 in
  `test_grouped_worklist_dynamic_hints_do_not_narrow_search`, and the
  launch's refusal of a worklist over no rows, whose root is then empty).
  Retiring the one-tile spelling (the refusal, with the kernels respelled)
  is a decision about the idiom, not a correction of the proof. Decided
  on 2026-11-28: the idiom keeps working as it is, and only the other
  ranges inside the rows are refused.
- Pinned by: `test_grouped_worklist_nm_runtime_and_graph_replay` (a record
  of 449 rows) and `test_grouped_worklist_nm_clc_runtime_and_graph_replay`
  (records of 1024 rows) in `test/test_cute_deepgemm_selected.py`;
  `test_segment_root_m_range_that_reaches_the_rows_is_a_worklist` (the
  one-tile cases, a registration of 192 among them) in
  `test/test_cute_grouped_root_origin.py`.

## cute-persistent-tcgen05-contraction-under-an-if

- Area: the CuTe tcgen05 pipeline under a persistent pid type
  (`persistent_blocked`, `persistent_interleaved`), and the search surface
  that offers it (`helion/_compiler/cute/search_surface.py`), for a kernel
  whose contraction runs under an `if` the device decides (a condition on
  loaded data or on a tile's position); for a kernel with a second
  product, also a config of a persistent pid type that renders the
  generic lowering.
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
- Why deferred: the fix is a project of its own. Whether a contraction
  runs under a branch the device decides is a fact of a config (a branch
  on block sizes folds under one config and not under another), so the
  choice of the MMA implementation has to decline tcgen05 per config,
  from a walk of the code generator's graphs, and every consumer that
  follows that choice has to ask the same answer: the lane-loop
  suppression, the operand placeholders, the fragment-epilogue plan and
  the specialized-MMA plan, once per codegen pass, fission stages
  included. Bind-time candidacy and the seed heuristics then have to
  drop what no config can lower, or the kernel keeps tcgen05 keys and
  seeds that render the generic lowering or fail, while the
  register-chain admission must still accept a chain whose second
  contraction starts from the first loop's result. The flat pipeline's
  barriers under a branch that some threads skip have not been examined.
  A fix that keeps the contraction off the tcgen05 pipeline per config
  reaches the search surface, the three planners, the seed filters and the
  register-chain admission. It changes the search surface and the default
  of every kernel with such an `if` and needs device work of its own: not
  a fix inside the commit that found it.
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

- Area: the CuTe tcgen05 pipeline of a plain GEMM (a zero accumulator and a
  right operand that is not grouped) on a target with tcgen05, under a
  config whose pid type is `flat`: a config that names block sizes and no
  pid type.
- What is wrong: the pipeline takes a tile of a matrix dimension by its
  index, the root's offset divided by the tile, which drops a root's begin
  inside a tile. A root of an operand's extent that starts at row 1 is in
  bounds where a device branch keeps its tiles inside the operands:

      for tile_m, tile_n in hl.tile([1, 0], [m + 1, n]):
          if tile_m.begin + 256 <= m:
              acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
              for tile_k in hl.tile(k):
                  acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
              out[tile_m, tile_n] = acc.to(out.dtype)

  Under `Config(block_sizes=[128, 128, 64])` the kernel (BF16, 1024 x 512
  with a depth of 256) renders a one-tile pipeline inside the branch, with
  `tile_offset_0 = begin_0 + pid_0 * _BLOCK_SIZE_0`, the operand's TMA box
  at `floordiv_nonneg(tile_offset_0, 128)` and the store at
  `tile_offset_0 // cutlass.Int32(128)`. On a GB300 it writes rows
  [0, 768) where the source names [1, 769). [16, 16, 16], [32, 32, 32],
  [64, 64, 64] and [128, 256, 64] render the pipeline with the same index;
  [256, 256, 64] renders the generic lowering, which addresses a row by
  the offset.

  The kernel is a tcgen05 candidate. Its default config and its seed
  configs name persistent pid types and do not reach the pipeline: each
  is refused by the persistent schedule
  (cute-persistent-tcgen05-contraction-under-an-if). The wrong result
  needs a config that names block sizes.

  The renders are read on a CPU for the B200 and the GB300 model; the
  launch ran on `main` at `a157afaba`.
- Since: on `main` at `a157afaba` when the entry was added.
- Why deferred: a fix alters the code generation of plain GEMMs, in the
  plain path's MMA analysis, its planner and its search surface, which
  the change that found the defect leaves alone, and judging it takes
  launches on a device. It keeps the pipeline off a contraction whose
  root starts inside a tile, and it has to do so where the planner
  chooses the implementation, config by config, with the kernel's tcgen05
  search following that choice. The short way, handing such a contraction
  no MMA node, also takes away the universal MMA staging, which addresses
  a row by the root's offset and renders for this kernel under
  `HELION_CUTE_MMA_IMPL=universal` and a config that also names the
  blocks' threads
  (`Config(block_sizes=[16, 16, 16], num_threads=[16, 16, 16])`).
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
  counter at 0, where a torch write in place moved it to 1; none of
  `increment_version`, `_unsafe_set_version_counter`, `_bump_version` and
  `bump_version` occurs in a file under `helion/`. So are a write through
  `table.data`, through a numpy array that shares the table's memory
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

## tile-block-size-subscript-read-as-the-tile

- Area: tracing (`tile_block_size` in `helion/language/tile_ops.py`), every
  backend: a subscript that is a tile's `block_size`.
- What is wrong: `tile.block_size` is traced as the tile's own symbol (the
  fake of `tile_block_size` returns its argument), so the subscript
  `x[tile.block_size]` reaches the lowerings as the tile, and they address
  the tile where the source names one index, the block size. In a root of
  tiles one batch wide,

      for batch, tile_m, tile_n in hl.tile(
          [b, m, n], block_size=[1, None, None]
      ):
          acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
          for tile_k in hl.tile(k):
              acc = torch.addmm(
                  acc,
                  a[batch.begin, tile_m, tile_k],
                  w[batch.begin, tile_k, tile_n],
              )
          out[batch.block_size, tile_m, tile_n] = acc.to(out.dtype)

  every tile names `out[1]`. Rendered without a device (BF16 operands of
  4 x 512 x 256 and 4 x 256 x 512, an output of five batches), each
  lowering stores the tile's own batch. The CuTe tcgen05 pipeline of the
  default config (the kernel is a tcgen05 candidate) takes the batch of
  the store box from `tile_offset_0`, and so does the pipeline under
  `Config(block_sizes=[16, 16, 16])`. CuTe's generic lowering, on a
  target without tensor cores, stores at `indices_0`, which is
  `tile_offset_0`. Triton's default config stores at
  `indices_0 = offset_0 + tl.zeros([1], tl.int32)`. A kernel whose compile
  ends in an error for another reason reaches the gap once that reason is
  fixed. With the stored value scaled by one entry of a table,
  `(acc * scale[batch.end]).to(out.dtype)`, Triton stores at the same
  `indices_0`; under CuTe the table's load ends the bind
  (cute-batch-tile-scalars-refused), so the kernel does not reach the
  store there. Launched on a GB300 with that kernel's contraction under
  `if batch.end < 2:`, so that one tile runs and names `out[1]` alone,
  Triton's default config writes `out[0]` and leaves `out[1]` as it was.
  Reference mode (`HELION_INTERPRET=1`) runs the source: it writes
  `out[1]` alone and does not show the gap.
- Since: on `main` at `a157afaba` when the entry was added.
- Why deferred: the fix is in the tracing that every backend shares. The
  trace cannot tell `x[tile.block_size]` from `x[tile]`: both hand the
  lowering the block's symbol. Kernels use that identity for sizes
  (`hl.arange(tile.block_size)`, `hl.full([row.block_size,
  col.block_size], ...)`, a reshape to `[tile.block_size, n]`), so a symbol
  of its own for `tile.block_size` changes the shapes traced from it, and
  a mark on the subscript instead has to be read by the indexing of every
  backend. Either way the generated code of kernels that work today
  changes, and judging that takes the lanes of every backend, some of
  which run only on hardware of their own.
- Pinned by: in `test/test_cute_mma_batch_scalars.py`,
  `test_a_block_size_subscript_stores_the_tiles_own_batch_pin` (the two
  CuTe renders) and
  `test_a_block_size_subscript_under_a_scaled_value_ends_the_bind_pin`
  (the scaled kernel's bind under CuTe); in
  `test/test_tile_block_size_subscript.py`,
  `test_a_block_size_subscript_stores_the_tiles_own_batch_under_triton_pin`
  (both kernels under Triton; skipped in reference mode, which generates
  no code).

## cute-batch-tile-scalars-refused

- Area: the CuTe tensor-core lowerings of a batched GEMM over a batch tile
  of one batch: the lowerings that address the batch at its tile
  (`plan_tcgen05_pipeline` in `helion/_compiler/cute/cute_mma.py`,
  `detect_warp_mma_gemm` in `helion/_compiler/cute/cute_warp_mma_gemm.py`)
  and the thread-local tcgen05 epilogue
  (`helion/_compiler/cute/fragment_epilogue.py`).
- What is wrong: a right program that reads a scalar of its batch tile in a
  subscript does not compile under its own default config
  (`autotune_effort="none"`), though each of its loads and stores is
  inside its tensor: on a target with tcgen05 the kernel is a candidate of
  the tcgen05 search and its default config is refused, or its bind is
  refused on every target. Four kinds are known.
  The first names a batch off its tile's begin, in a store of the
  contraction's value or in an operand:

      for batch, tile_m, tile_n in hl.tile(
          [b, m, n], block_size=[1, None, None]
      ):
          acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
          for tile_k in hl.tile(k):
              acc = torch.addmm(
                  acc,
                  a[batch.begin, tile_m, tile_k],
                  w[batch.begin, tile_k, tile_n],
              )
          out[batch.end, tile_m, tile_n] = acc.to(out.dtype)

  with an output of `b + 1` batches. The tensor-core lowerings address the
  batch of a batched contraction at the begin of its batch tile, and
  refuse the kernel: "a batched contraction that loads or stores a batch
  at a scalar of its batch tile other than the tile's begin". Refused so
  are the store at the tile's end into an output of a batch more, of a
  plain value and of a compared one and beside a loop of its own, and the
  operands or the store at the end of a tile over a root from batch 1
  that runs its contraction under `if batch.end < batches:`.
  The second loads one entry of a table at a scalar of the batch tile
  under the stored value, `(acc * scale[batch.end]).to(out.dtype)`, at
  the tile's begin as at its end. At the tile's begin the epilogue takes
  such a load only from a program that splits a view that moves
  elements between threads (the split-panel admission in
  `_ordinary_epilogue_decline` in `helion/_compiler/cute/cute_mma.py`);
  at the tile's end it takes the load from no kernel. The bind of every
  other kernel ends in `BackendUnsupported` ("a load of one entry at a
  scalar of a tile").
  The third loads the entry at `batch.begin + 1`, an integer that is no
  tile and no scalar of one, under the value of an accumulator of rank 3:
  a kernel that the epilogue takes no such load from (the second kind's
  condition) stays a candidate of the search, and each of its configs is
  refused ("tcgen05 thread-local epilogue ownership proof rejected this
  config").
  The fourth stores a value of an accumulator of rank 2 that the
  epilogue's region takes, such as the table-scaled
  `(acc * torch.exp(scale[address])).to(out.dtype)`, at the end of the
  batch tile, or at its begin into an output of a batch more than the
  operands: the region's plan emits the store at the tile's begin, into
  a destination of the contraction's batches, and refuses each config
  with the same text. Stored at the tile's begin into an output of the
  operands' batches, the value is planned.
  Bound without a device for a B200 (BF16 operands of 4 x 512 x 256 and
  4 x 256 x 512) over a batch tile of one batch. For the first kind the
  default config, the first seed of the search and a flat config of a
  pipeline's tile are refused, and of 150 configs of other block sizes (M
  and N from 16 to 512, K from 16 to 256, each under the default's
  `pid_type` and under a flat one) the store at the tile's end is refused
  under the 60 that render the pipeline on `main` and renders the generic
  lowering, which stores at the tile's end, under the other 90, as on
  `main`. Where the source fixes every block size at a pipeline's tile
  (`block_size=[1, 128, 128]`, K at 64) no config is left: the default
  config and each `pid_type` are refused, where `main` renders the
  pipeline, with the tile's own batch, under all five. For the third and
  the fourth kind the default config and each of those 150 are refused.
  The tensor-core lowerings take a batch tile of one batch alone: over a
  wider tile (the config's width under a config of two batches,
  `block_size=[2, None, None]`, an argument bound with 4) no plan is
  asked, and a kernel of the first and of the third kind renders the
  generic lowering, as on `main`. On a target with warp MMA alone, with
  the universal MMA alone and without tensor cores a kernel of the first,
  the third and the fourth kind is no candidate of the search, and its
  default config renders the generic lowering, as on `main`. The bind of
  the second kind ends whatever the tile's width and the target.
  Reference mode (`HELION_INTERPRET=1`) runs the source and generates no
  code: it shows none of these refusals.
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
- Why deferred: the fix is a project of its own. A lowering that compiles
  these kernels under those configs loads and stores at the subscripts
  that the source names, as the generic lowering does, which bounds an
  index tensor from above alone, and a tile and an integer subscript not
  at all (index-tensor-out-of-bounds). The same source forms come from
  programs that leave a tensor (`out[batch.end]` into the operands' own
  batches, `a[batch.end]` on the last tile): under those configs their
  render stays inside its tensors today, addressing the tile's own batch,
  or ends in an error, and under a lowering that follows the source it
  loads or stores outside them. Compiling the right programs and no others takes
  telling the two apart: for each subscript of the operands' loads, of
  the stores of the value, of the stores that the epilogue adopts and of
  the loads under them, its sign and its largest value over the ranges of
  its tiles' loops; for each such loop its begin and its step, an inner
  loop that begins at an outer tile's scalar and a root that begins below
  zero among them; and the branches around the contraction
  (`if batch.end < batches:`). The backend has no range analysis of a
  kernel's subscripts today, apart from the bounds that the thread-local
  epilogue proves for a tile-uniform index of a load that it takes
  (`_prove_uniform_index_in_bounds` in
  `helion/_compiler/cute/fragment_epilogue.py`): the matchers
  (`_analyze_mma_output_stores` in `helion/_compiler/cute/cute_mma.py`,
  `analyze_tcgen05_fragment_epilogue_candidate` in
  `helion/_compiler/cute/fragment_epilogue.py`) otherwise read the tiles of the
  subscripts and static extents alone. For the second and the third kind
  the lowering that would take the load over is also the one of
  tile-block-size-subscript-read-as-the-tile: with the stored value scaled
  by `scale[batch.end]` and stored at `out[batch.block_size]`, a kernel
  whose load is handed on binds and stores the tile's own batch, as
  Triton's render of that kernel does.
- Pinned by: in `test/test_cute_mma_batch_scalars.py`,
  `test_a_batch_off_its_tiles_begin_is_refused_pin` over the cases of
  `_REFUSED_INSIDE` (the first kind),
  `test_a_load_of_one_entry_at_a_tiles_scalar_ends_the_bind_pin` (the
  second), `test_a_load_at_no_scalar_of_a_tile_is_refused_by_the_plan_pin`
  (the third) and
  `test_a_table_scaled_value_of_rank_two_is_refused_by_its_plan_pin` (the
  fourth).

## cute-gemm-scaled-by-a-tile-scalar-default-refused

- Area: the CuTe tcgen05 pipeline (the contraction's matcher in
  `helion/_compiler/cute/cute_mma.py`, the store's code generation in
  `helion/_compiler/cute/memory_ops.py` and
  `helion/_compiler/cute/tcgen05/store_epilogue.py`), on a target with
  tcgen05: a plain GEMM whose stored value is scaled by one entry of a
  table at a scalar of a tile, or whose value is stored into one plane of
  an output of rank 3.
- What is wrong: the kernel

      for tile_m, tile_n in hl.tile([m, n]):
          acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
          for tile_k in hl.tile(k):
              acc = torch.addmm(acc, a[tile_m, tile_k], w[tile_k, tile_n])
          out[tile_m, tile_n] = (acc * scale[tile_m.begin]).to(out.dtype)

  is a candidate of the tcgen05 search, and its default config is refused
  where the store is generated ("tcgen05 MMA path does not yet emit
  per-block-id indices and masks for non-whitelisted fused epilogues that
  follow the MMA"). So the kernel does not compile under its own default
  (`autotune_effort="none"`), though the generic lowering compiles it.
  Bound without a device for a B200 and a GB300 (BF16 operands of
  512 x 256 and 256 x 512, a table of 512 entries): the default config
  (block sizes [256, 256, 64], `pid_type="persistent_interleaved"`) and
  the 12 seeds of the search are refused with that text, and so are the
  block sizes [16, 16, 16], [64, 64, 64] and [128, 128, 64] under a flat
  and under the default `pid_type`. `Config(block_sizes=[256, 256, 64],
  pid_type="flat")` and the block sizes [512, 512, 256] render the generic
  lowering: a tile above the pipeline's one-CTA tile under a flat
  `pid_type` is not the pipeline's. The refusal has its own error; no
  config computes a wrong result.
  A second kernel has the same cause, a plain GEMM that stores its value
  into one plane of an output of rank 3, the plane a number or a scalar of
  the M tile (`out[0, tile_m, tile_n] = acc.to(out.dtype)`, or the same at
  `out[tile_m.end, tile_m, tile_n]`). The store's subscripts are not the
  contraction's tiles, so the contraction has no store analysis, and the
  kernel is a candidate all the same. Bound without a device for a B200
  (BF16 operands of 256 x 256, an output of 257 x 256 x 256; the plane 0
  and the tile's end), its default config (the same block sizes and
  `pid_type`) and the 6 seeds of its search are refused at another place
  of the store's code generation ("tcgen05 matmul store requires the
  exact zero-offset output tile axes"). Of seven block sizes from
  [16, 16, 16] to [256, 256, 64], each alone and under each of the four
  values of `pid_type`, the five configs with [256, 256, 64] render the
  generic lowering, which stores at the subscript that the source names,
  and the other thirty are refused with that text.
- Since: on `main` at `a157afaba` when the entry was added.
- Why deferred: the candidate question and the default take the kernel
  for the pipeline's, and the code generation that the default selects
  refuses it. For the first kernel the fragment epilogue's extraction
  refuses the region; for both the store analysis of the contraction
  (`_analyze_mma_output_stores`) is None, and the kernel is a candidate
  all the same, because the matcher asks for a store analysis of batched
  and of doubly transposed contractions alone
  (`needs_output_store_analysis` in `analyze_cute_mma_node`). A fix alters
  the generated code and the launches of programs that work today, in
  the plain contraction's candidate question, which the change that
  found the defect leaves alone, and judging it takes a device.
  For the first kernel a fix has to ask a store analysis of every plain
  contraction, and the analysis is None today for kernels that the
  pipeline renders as well: a GEMM stored into every second column of a
  wider output (`out[:, ::2]`, neither trailing stride 1) has none, and
  its default config and 5 seeds render a text with tcgen05 instructions.
  Telling the two apart takes a census over every GEMM kernel of the test
  lanes and of the benchmarks, with their defaults and seeds.
  For the second kernel the fix is a check of the store in
  `analyze_cute_mma_node`: a contraction without a batch axis whose value
  is stored into an output of rank 3 at an integer or a scalar, its M
  tile and its N tile is no candidate, as the kernel's doubly transposed
  twin is none today. The check asks no second answer of the store
  analysis and takes no view store. Tried in a tree that was not
  committed (BF16 operands of 256 x 256; the planes 0 and 7 and the
  tile's end), it takes these kernels alone of ten that were bound (the
  others: the first kernel, a plain GEMM, the GEMM into `out[:, ::2]`,
  and `colliding_mm`, `skewed_mm`, `head_split_mm` and
  `fanout_head_split_mm` of `helion/_testing/cute_radix_store.py`), and
  it changes what the kernel's configs render.
  The five configs that work today, those that render the generic
  lowering, `Config(block_sizes=[256, 256, 64], pid_type="flat")` among
  them, lose `cute.arch.griddepcontrol_wait()`,
  `cute.arch.griddepcontrol_launch_dependents()` and
  `_helion_cute_use_pdl = True`: they do not name `cute_pdl`, whose
  default is on while the kernel is a tcgen05 candidate and off once it
  is none.
  For the plane at the tile's end, the configs of the collective MMA
  family that the kernel's search then starts from render today as well,
  when a config names them, and the 184 of those 236 that name an M block
  of 32 or 64 render an M block of 128 today, the least that the
  candidate's M block takes, and the block that they name under the
  check.
  For the plane at a number the default config becomes the MMA DAG's
  tcgen05 text (`cute_mma_dag='tcgen05'`, block sizes [128, 128, 128],
  TMA loads and a staged store), which no config of the kernel can name
  today ("cute_mma_dag is available only for matched warp-MMA state
  recurrence kernels"), so that no device has run it for this kernel.
  For the plane at the tile's end the default becomes the generic
  lowering at [16, 16, 16].
  Every text of the default and the seeds under the check, read on a
  CPU, addresses the plane that the source names; the launches without
  PDL and the results of the tensor-core texts are a device's to judge.
- Pinned by: `test/test_cute_gemm_scaled_by_a_tile_scalar.py`,
  `test_a_gemm_scaled_by_a_tile_scalar_is_refused_under_its_default_pin`
  (the candidate, the default and the seeds refused, the config that
  renders the generic lowering) and, for the second kernel,
  `test_a_gemm_stored_into_one_plane_is_refused_under_its_default_pin`
  (no store analysis, the candidate, the default and the first seed
  refused, the config that renders the generic lowering and its store at
  the plane that the source names).

## cute-gather-rereads-loaded-tiles

- Area: CuTe `torch.gather` after a write through an alias of the source.
- What is wrong: The gather reads the source buffer again. If another
  argument shares that storage, an intervening store can replace the value
  that the kernel already loaded, even with one thread.

  ```python
  import torch
  import helion
  import helion.language as hl

  @helion.kernel(
      backend="cute", static_shapes=True, config=helion.Config(block_sizes=[1, 1])
  )
  def gather_after_write(x, alias, ids):
      out = torch.empty_like(x)
      for m, n in hl.tile(ids.shape):
          saved = x[m, n]
          alias[m, n] = 0
          out[m, n] = torch.gather(saved, 0, ids[m, n])
      return out

  x = torch.ones((1, 1), device="cuda")
  ids = torch.zeros_like(x, dtype=torch.int64)
  print(gather_after_write(x, x.view_as(x), ids))
  ```

- Since: On main at `4ca0e2699`, this kernel compiled for SM100a. CPU
  replay of the generated code returned `[[0.0]]`; the saved tile held
  `[[1.0]]`, so the gather should return `[[1.0]]`.
- Why deferred: In a tile with multiple threads, gathering from the saved
  values may require moving them between threads. Keeping the memory reread
  instead requires proving that intervening stores cannot change its source,
  including through other kernel arguments.
  To preserve the original values, save `snapshot = x.clone()` before the
  write in eager PyTorch. In the one-tile example above, call
  `torch.gather(snapshot, 0, ids)` outside the compiled kernel. With
  tile-local indices, [gather each tile
  separately](docs/backends.md#cute-dsl); index zero in a later tile selects
  that tile's first row.
- Pinned by: none.

## cute-serial-scan-rereads-stored-source

- Area: CuTe `hl.cumsum` / `hl.associative_scan` of a loaded tile in a
  config whose scan takes the serial fallback (`_cute_codegen_serial_scan`
  of `helion/_compiler/cute/scan_ops.py`: a blocked lane layout with
  several elements per thread, and the other geometries the register scan
  declines), in a kernel that stores to the scanned tensor.
- What is wrong: The fallback computes each element's prefix by reading
  the tile's positions from memory again, at the scan. A store that
  reaches the source before then replaces values the tile had loaded: the
  statement's own store in an earlier lane of the thread when the scan is
  stored in place, or any store between the load and the scan.

  ```python
  import torch
  import helion
  import helion.language as hl

  @helion.kernel(
      backend="cute",
      static_shapes=True,
      config=helion.Config(block_sizes=[1, 256], num_threads=[1, 64]),
  )
  def cumsum_in_place(x):
      m, n = x.shape
      for row in hl.tile(m):
          for col in hl.tile(n):
              x[row, col] = hl.cumsum(x[row, col], dim=1)
      return x

  print(cumsum_in_place(torch.ones(4, 256, device="cuda"))[0])
  ```

  Each row should hold 1 to 256. On a B200, 764 of the 1024 elements were
  wrong: every thread walks four elements, and its second lane reads the
  prefixes that its first lane stored. With `saved = x[row, col]`, then
  `x[row, col] = saved * 0.0`, then `out[row, col] = hl.cumsum(saved,
  dim=1)` in the same loops and config, all 1024 elements of `out` were
  wrong. Both kernels are right with `num_threads=[1, 256]` and with
  `cute_lane_layouts=["blocked", "strided"]`, which take the register
  scan. A `cute_cluster_n` split of the scanned axis, which has only the
  serial fallback, does not reach the defect: `apply_cluster_split`
  refuses a split whose tile a scan reads again from a tensor the kernel
  stores to.
- Since: On main at `377b8f286` when the entry was added.
- Why deferred: The fallback has only memory to read: the values the tile
  loaded are in other lanes and, on a thread-split axis, in other threads.
  Scanning those needs the pass that the register scan lacks for a blocked
  layout of several elements per thread. Keeping the reread needs a proof
  that no store reaches the source between the tile's load and the scan:
  the statement's own store from other lanes and threads, which the lane
  loop nest check would have to count against a read of the whole tile,
  and stores of other statements and through other kernel arguments, the
  proof that `cute-gather-rereads-loaded-tiles` waits for.
- Pinned by: none.

## linear-attention-delta-rule-bf16-backward

- Area: the backward of `helion.experimental.linear_attention`'s
  `LinearAttentionVariant.DELTA_RULE` for bfloat16 inputs (Triton backend;
  measured on MI350), as FLA's `DeltaNet` reaches it in
  `test/test_examples.py::TestExamples::test_linear_monkeypatch_delta_rule`.
- What is wrong: build FLA's `DeltaNet(hidden_size=256, num_heads=4,
  expand_k=1.0, expand_v=1.0, use_short_conv=True, qk_norm="l2",
  use_gate=False, use_beta=True)` with the CPU generator seeded to `s`, cast
  it to bfloat16, draw `hidden = torch.randn(2, 128, 256, device="cuda",
  dtype=torch.bfloat16)` after `torch.manual_seed(42)`, and replace
  `fla.layers.delta_net.chunk_delta_rule` by the engine's forward as that
  test's adapter does (it L2-normalizes q and k itself, as
  `use_qk_l2norm_in_kernel` asks). The float32 reference is the same layer
  (the bf16-rounded weights in float32) on the same input in float32, with
  `helion._testing.linear_attention_utils.chunked_linear_attn_reference` in
  place of `chunk_delta_rule` (q and k L2-normalized and q multiplied by the
  layer's scale first: the reference does neither). Against it, the input
  gradient of `out.sum()` is 0.070-0.113 off (relative norm) for s = 0..15
  and 42, where FLA's own bf16 kernels are 0.0073-0.0077 off; the forward of
  both is 0.0067-0.0070 off. With the adapter normalizing q and k in float32
  and rounding them back to bfloat16, as FLA's l2norm kernels do, the
  gradient is still 0.069-0.113 off (the forward 0.0064-0.0066). In float32
  the engine is 4.5e-7 from the reference, so the recurrence is right and
  the engine's bf16 chunk backward rounds where FLA's does not. Against
  FLA's bf16 kernels, the test's measure, the gradient error exceeds the
  test's bound of 0.10 for s = 2, 6, 7 and 8 (0.102-0.113) and is 0.070 for
  s = 42, the weights the test draws. The same on origin/main at `4c10a917f`
  (s = 2, 7, 8, 42: 0.071-0.114 off the reference, FLA 0.0073-0.0075).
- Since: on `main` when this entry was added.
- Why deferred: finding and widening the intermediate that rounds changes
  the engine's backward kernels (their dtypes, register and shared-memory
  use, and so their configs and timing) in an experimental subsystem that
  the change adding this entry does not otherwise touch; judging it takes
  accuracy and timing runs on the NVIDIA GPUs the engine is tuned for.
- Pinned by: the bound of 0.10 against FLA's bf16 kernels, at the seed-42
  weights, of
  `test/test_examples.py::TestExamples::test_linear_monkeypatch_delta_rule`.

## softmax-two-pass-inf-tiles

- Area: `examples/softmax.py`, `softmax_two_pass`: a property of its
  statements, at a config whose column block is smaller than the row.
- What is wrong: a row whose leading column tiles hold only `-inf` comes
  back NaN where `torch.softmax` returns zeros and a one. In such a tile
  `mi_next` is `-inf`, and both `torch.exp(mi - mi_next)` and
  `torch.exp(values - mi_next[:, None])` take the exponential of
  `-inf - -inf`. A row of 64 elements that is `-inf` up to its last element
  is NaN with a column block of 32 and right with one of 64 (the kernel's
  statements in reference mode).
- Since: on `main` when this entry was added.
- Why deferred: passes of the CuTe backend match this recurrence by its
  statements and are specified to keep its NaN
  (`helion/_compiler/cute/online_to_3pass.py`: "leading all--inf logical
  tiles must still poison the denominator"). A guard in the example changes
  what they match, and has to be timed on the softmax benchmarks.
- Pinned by: the NaN that the rewrite of that pass keeps after a leading
  tile of `-inf`, in
  `test/test_cute_online_to_3pass_guards.py::test_first_logical_tile_not_a_lane_subgroup_controls_poison`
  and
  `test/test_cute_online_to_3pass_guards.py::test_global_max_and_sum_cannot_replace_first_tile_statistic`.

## cute-online-pair-sums-lanes-in-their-own-frames

- Area: CuTe backend, the online pair of `fold_lane_reductions`
  (`helion/_compiler/cute/fold_lane_reductions.py`: `_online_pair_plan`
  and the combine that `fold_loop` emits for it), at configs that give a
  thread several packets of its tile (a `cute_vector_widths` entry above 1
  on a tile wider than its threads' packets). The pair takes a device loop
  that reduces its tile by an fp32 max and then by an fp32 sum of
  `exp(x - frame)` over the values the max folded, for a `frame` computed
  from that max between the two reductions.
- What is wrong: the two reductions are fused into one pass over the
  packets. Each lane (one packet of a thread) folds its own max, sums
  against a frame computed from that max, with 0 in place of a max of
  `-inf`, and is rescaled to the tile's frame after the cross-thread max;
  a lane of `-inf` gets the term 0. That is not always the sum the
  statements compute. Two kernels over an fp32 `x` of 8 x 512 at
  `block_sizes [1, 256]`, `num_threads [1, 32]`,
  `cute_vector_widths [1, 4]` (two packets of four columns per thread and
  tile). Each is `for tile_m in hl.tile(m):` around
  `for tile_n in hl.tile(n):`; below is what follows
  `v = x[tile_m, tile_n]` in the column loop. `total` is a per-row value
  (`hl.zeros` of `[tile_m]`) that starts ahead of the column loop and is
  stored after it; `lowest` is `floor[tile_m]` of an fp32 `floor`, read
  ahead of it.

  ```python
  # on a floor of -inf: 0 for a row of -inf, where the statements give
  # NaN (exp(-inf - -inf)), and with fast_math=True NaN for a row of
  # -3e38, or of -1e10, with a 0 in columns 0 and 256, where they give
  # 2.0; on a floor of +inf: NaN for a row of 1.0, where they give 0
  frame = torch.maximum(lowest, torch.amax(v, dim=-1))
  total = total + torch.exp(v - frame[:, None]).sum(dim=-1)
  # NaN for a row of -100 with a 0 in columns 0 and 256, where the
  # statements give 2.0
  top = torch.amax(v, dim=-1)
  total = total + torch.exp(v - (top + top)[:, None]).sum(dim=-1)
  ```

  The first kernel's combine gives each lane the term

  ```python
  cutlass.Float32(0) if _fold_parts_[0] == cutlass.Float32(float('-inf')) \
      else _fold_parts__2[0] * cute.math.exp(_fold_parts__1[0] - _pair_frame)
  ```

  of the lane's max, sum and frame (`_pair_frame` is the tile's frame,
  with 0 in place of `-inf`). The zero is what the statements sum for a
  lane of `-inf` under a frame above `-inf`, and not under a frame of
  `-inf`; and a lane whose frame is the tile's frame of `+inf` is
  multiplied by `exp(inf - inf)`. With `fast_math` the lane's exponent is
  `fma(x, C, -S)` for `S` the lane's frame times `C = log2(e)`
  (`_helion_scaled_0_lane = v_0_lane * 1.4426950408889634`), a rounded
  product; the lane's frame is the larger of the floor and the lane's
  max, on a floor of `-inf` a finite lane max itself. For a frame below
  about -2.36e38 (on that floor a lane of the lowest fp32 or bf16
  values, the padding of a mask) `S` is `-inf`, and the lane sums
  `exp2(inf)`. Short of that the rounding of `S` alone can overflow the
  lane: at a lane max of -1e10 on a floor of `-inf` the fp32 spacing at
  `S` is 1024, and the exponent of the lane's max comes to 439.7. Either
  lane is then rescaled by 0 beside a tile max of 0. In the second
  kernel the plan asks of the frame only that it does not decrease with
  the max (`_is_monotone_in`), which `top + top` meets while it lies
  below a negative max: a lane of -100 sums `exp(100)`, inf in fp32,
  against its own frame of -200 (`v_0_lane = _pair_root + _pair_root`)
  and is rescaled by `exp(-200)`, which is 0.

  These results are read from the loops as rendered on CPU and worked in
  fp32, not from a launch. Both kernels render the pair at that config,
  and at 64 x 4096 in 19 of the 40 seeds of each though not in the
  default config; so do bf16 rows read with `.to(torch.float32)`. The
  device tests of a fix that was attempted (Why deferred) failed with
  this pass on a B200, on these kernels and this config: on the rows with
  a tile of `-inf` on a floor of `-inf` and the row under a floor of
  `+inf` of the first, on four of the five rows of its `fast_math` test,
  and on the row of -100 of the second, NaN where eager PyTorch returns
  2.0. An online softmax whose frame is the running max and whose running
  sum is rescaled by `exp(run_max - new_max)` forms the pair too. Without
  `fast_math` these inputs do not show in it: its frame is at least every
  lane's max, and its result is NaN in every lowering from a leading
  tile of `-inf` on, by that rescale (`exp(-inf - -inf)`), and from a
  tile that holds `+inf` on, by that tile's own sum (`exp(inf - inf)`)
  and by the rescale of every tile after it. With `fast_math` it renders
  the statements above, a lane's frame being the larger of the running
  max and the lane's max: while the running max is that low, as it is in
  a row's first tile, a lane of -1e10 or one below -2.36e38 gives the
  same NaN beside a tile max of 0.
- Since: on `main` when this entry was added (rendered at `377b8f286`,
  at `a5e5b3a09` and at `fd96941c2`, where the kernels have the 40 seeds).
- Why deferred: the correction looks local, a stricter test of the frame
  and another select in the combine, and was attempted as one, in a
  commit of its own on `377b8f286` that was not landed. It took more.
  The frame has to be the max raised by values that do not depend on it,
  and the combine has to give a lane of `-inf`, a lane in the tile's own
  frame and, with `fast_math`, a lane whose sum overflowed what the
  statements sum for it: other code per tile and lane in every fused
  pair, the online softmax kernels that are right today among them,
  which was not timed. The attempt's review met more inputs of the kind,
  worked by hand and not rendered for this entry: a frame that is NaN
  for one lane alone, a scale of zero. And the pass, fused or in two
  folds, places the statements of a lane body by what their text reads
  and assigns. For bodies written by hand, which no kernel was found to
  emit, the review traced a name read above its assignment, a name bound
  per lane and once, and a V-loop's variable read outside its loop, and
  held each against the fix: a loop whose frame the stricter test
  declines compiles as two folds, so the fix has more loops reach them.
  The review ran twelve rounds and ended with three findings open, at
  474 changed lines of the pass and about 750 of its tests. `main` has
  since come to refuse three of those bodies, which the pass of
  `377b8f286` folded, whether their frame fuses or compiles as two folds
  (`refuse_reads_ahead` and `refuse_plain_carries` in `fold_loop`, from
  "[cutedsl] Pack NCHW flat tiles, channel operands, bool bytes and
  jammed stores"): a lane statement that reads a name which a statement
  run once assigns below it, a statement run once that reads a name
  which a V-loop below it assigns again, and a statement run once that
  reassigns a V-loop's local. It still folds others, among them a V-loop
  local with the name of the max reduce's result (in two folds the sum's
  lane loop runs that V-loop again and subtracts its last element) and,
  fused, a statement between the reductions that reads the max V-loop's
  variable or assigns its name (it runs once, ahead of the lane loop)
  and a frame assigned below the sum's V-loop (each lane computes it
  ahead of that V-loop). A fix is the two changes above together with
  the rest of a model of the lane bodies the pass takes (as for
  `vector-lane-reduction-hoist`; `cute-lane-fold-carries-across-lanes`
  holds what the fold's guard leaves open for the elements of a register
  cache), timed on the kernels that fuse and run over the CuTe GPU
  lanes: a project of its own.
- Pinned by: the zero term of a lane of `-inf`, in
  `test/test_cute_lane_fold_reductions.py::test_online_pair_zeroes_the_rescaled_term_of_an_empty_lane`.
  No test holds a frame below the max or an overflowing lane.

## vector-lane-reduction-hoist

- Area: CuTe backend, `hoist_warp_reduce` and the lane loops it leaves
  alone, at configs with a `cute_vector_widths` entry above 1.
- What is wrong: the pass that runs a vector lane loop's cross-thread reduce
  once per tile checks only some of the loop's other statements, and a loop
  it leaves alone keeps a per-lane reduce whose result is read as the
  tile's. It leaves a loop alone for a reduce it cannot hoist (such as one
  whose dtype nothing states, or whose input is carried from lane to lane)
  and for a statement of the lane that its fold loops have no place for:
  one behind the last reduce, one between two reduces that no reduce reads,
  one ahead of the first that the first fold loop cannot take (a store
  beside several reduces whose tensor is not proven apart from the tensors
  the loop reads, an atomic update). Where only such a statement keeps the
  loop and one of its reduces reads a reduce's result, of its own lane or,
  through a value the loop carries, of the lane before, the config is
  refused. The pass follows the result through the names of the lane
  body (a name a statement may bind, or whose element it stores into),
  and not through memory or a call that changes an argument. The loop
  stays where no reduce reads one that way, and where a reduce does not
  hoist. A loop under a `while`, a `try` or a `match`, which the hoist
  does not walk, stays as written with such a statement or without, and
  is refused for such a reduce wherever its reduces would hoist.
  (Refused wherever the loop stands in the body, by
  `_refuse_unchecked_vloops()`: a V-loop of `unfoldable_vec_lanes`, the
  reduction lowering's record that its lanes are distinct outputs of a
  reduction over another block, that holds a reduction over its own block,
  a call recorded for its lane variable as a fold site with the same key
  and the same input (`fold_site_identity()`); and a V-loop under a
  `while`, a `try` or a `match`, which the hoist does not walk, where
  `_per_lane_reduce_escape()` gives a reason or, as above, every reduce
  of it would hoist and one of them reads a reduce's result. A count the
  loop updates from
  itself (`weight = weight * 2.0`) stays the tile's extent there. Every
  other loop it leaves alone is as this entry describes.)
  Three kernels at `block_sizes [4, 128]`, `num_threads [0, 32]`,
  `cute_vector_widths [1, 4]`. Each is `for tile_m in hl.tile(m):` around
  `for tile_n in hl.tile(n):` over an fp32 `x` of 16 x 126; below is what
  follows `v = x[tile_m, tile_n]` in the column loop. `total`, `top` and
  `count` are per-row values (`hl.zeros` of `[tile_m]`) that start ahead of
  the column loop and are stored after it. (The store and one reduction,
  `total = v.sum(-1)` alone, fold since the pass runs a loop's stores in its
  fold loop, and so do a store and several reductions when the store's
  tensor is proven apart from every tensor the loop reads:
  `KernelTensors.store_keeps_loads()`. Inductor's looped Welford beside a
  store that may write a tensor the loop reads, whose per-lane merge reads
  the tile's count, `tile_r.end - tile_r.begin`, is refused:
  `_per_lane_reduce_escape()`.)

  ```python
  # the write is placed ahead of the tile's loads
  x[tile_m, 0] = total
  total = total + v.sum(-1)
  # total and top, read after the loop, are one lane's
  x[tile_m, tile_n] = v + 1
  total = v.sum(-1)
  top = v.amax(-1)
  # counts the lanes with a positive element, not the tiles
  count = count + torch.any(v > 0, dim=-1)
  ```
  The check of a loop the hoist leaves in place
  (`_per_lane_reduce_escape()`) misses other spellings of these forms.
  Each statement list below is the body of
  `for tile_offset_1 in range(0, 16, 16):` after
  `tile_end = cutlass.Int32(tile_offset_1 + 16)`. `KEEP` stands for
  `v = cutlass.Float32(_v0[vec_lane_1])` and the element store
  `(out0.iterator + cutlass.Int32(lane_base + vec_lane_1)).store(cutlass.BFloat16(v))`,
  which keep the V-loop in place, and `RED(x)` for
  `cute.arch.warp_reduction_sum(x, threads_in_group=4)`. Given to
  `hoist_warp_reduce_from_vloop()` as the pipeline calls it, with the
  rename groups its comment names, each list is accepted and left as
  written. Run on a model of four threads in lockstep (a per-thread value
  is an array over the threads, `RED` sums it) against the program (the
  tile's statements once, every reduction over the whole tile; the renamed
  spellings one variable), from `acc`, `acc1` and `acc2` 0, `row` 0,
  `flag` true, `best` -inf, `vals` an empty list and `share`, a value from
  outside the list, 0.5, with `_v0` ones where the comment says so and 1
  to 16 otherwise (lane partials 10, 26, 42 and 58), each stores the value
  its comment gives where the program stores the other:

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
  # a reduction inlined into a per-element value, ones: vals[0] -3 for -15
  for vec_lane_1 in cutlass.range_constexpr(4):
      KEEP
      d = v - RED(v)
      vals.append(d)
      acc = acc + cutlass.Float32(RED(v * v))
  # a lane's partial stored at an address the same in every lane: out1[row] 58 for 136
  for vec_lane_1 in cutlass.range_constexpr(4):
      KEEP
      s = cutlass.Float32(RED(v))
      (out1.iterator + row).store(s)
      acc = acc + cutlass.Float32(RED(v * v))
  # a lane's partial taken by a branch and stored after the loop: out1[row] 58 for 136
  for vec_lane_1 in cutlass.range_constexpr(4):
      KEEP
      s = cutlass.Float32(RED(v))
      if s > best:
          best = s
      acc = acc + cutlass.Float32(RED(v * v))
  (out1.iterator + row).store(best)
  ```
- Since: on `main` when this entry was added; the statement lists were
  measured on a5e5b3a09.
- Why deferred: the passes decide from the text of generated code, by
  patterns that each know some spellings, and a fix of these forms leaves
  the next spelling open. It needs a redesign: one parser for every
  cross-thread reduce, hoisting only bodies whose every statement it
  recognizes, and a model of the lane loop to test it against.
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
  and `test_a_loop_the_walk_does_not_reach_stays_where_the_walk_leaves_it`);
  the forms above, none.

## reduction-over-a-broadcast-rdim

- Area: CuTe backend, a persistent reduction whose input does not vary
  along the rdim (a value broadcast over it, `expand`), at the default
  config and with `num_threads` given for the rdim alike.
- What is wrong: the launch keeps no thread for the rdim, while the
  reduction folds as many consecutive lanes as the rdim has elements, so
  each row reduces its neighbours' values. helion.inductor's amax over
  `[0, 2]` of an fp64 `[8, 48, 1]` input broadcast over N (stride 0)
  emits

  ```python
  for tile_x in hl.tile(48):
      rdim = hl.zeros([tile_x, 8]).size(1)
      tmp0 = in0[tile_x]
      tmp1 = tmp0.reshape([tile_x, 1]).expand(tile_x, rdim)
      tmp2 = torch.amax(tmp1, -1)
      out0[tile_x] = tmp2
  ```

  which launches `block=(1, 32, 1)`, tile_x on thread axis 1, and reduces
  with `cute.arch.warp_reduction_max(..., threads_in_group=8)`: 42 of the
  48 outputs were wrong on GB300. `torch.sum` emits
  `warp_reduction_sum(..., threads_in_group=8)` the same way.
- Since: on `main` when the entry was added: the wrong outputs were
  measured on a GB300 at an earlier base, and the kernel's generated CuTe
  source (its launch and its warp reduce), re-rendered at 2f8739ca2: the
  same code (2f8739ca2 is the stack's merge base on origin/main; CPU
  render at the default config, CuTe DSL 4.8.1).
- Why deferred: the launch drops a reduction's thread axis that no load
  indexes, while the reduction emitter sizes its fold by the rdim's
  extent. Making them agree (keep the axis in the launch, or fold in each
  thread with the broadcast's multiplicity for sums and products) changes
  the launch planning of every reduction strategy, whose generated code
  and timing for kernels that work today would need measurements of their
  own.
- Pinned by: none.

## rolled-graph-subscripts-unresolved

- Area: `DeviceIRAnalysis.memory_op_facts`
  (`helion/_compiler/device_ir_analysis.py`), the per-subscript fields
  (`subscript_affine_block_ids`, `subscript_block_ids`,
  `subscript_index_scales`) of the ops in the rolled alternative graph of a
  full slice's loop. The readers of those fields reach it: the coalescing
  axes of `device_ir.py` (the loop over `memory_op_facts` that picks
  `coalescing_sensitive` block ids), the CuTe heuristics and store policies
  (`helion/_compiler/cute/`).
- What is wrong: in the rolled graph a subscript computed outside the loop
  is a placeholder, and the fields read the placeholder instead of what the
  enclosing graph passes in. For

  ```
  for tile in hl.tile(out.size(0)):
      out[tile, :] = x[2 * tile.index, :]   # x: [8192, 96] bf16
  ```

  the load lists `subscript_affine_block_ids == (0, None)` in graph 0 and
  `(None, None)` in its rolled copy (graph 1), so the copy looks like a
  full-extent op of the whole tensor (786432 elements against a 96-element
  row). `pointwise_fact` takes `max_op_slab_numel` from the ops outside
  rolled graphs, so the seed's starvation cap does not read the copy.
  Reproduced, bind only, on upstream main at 111948cb.
- Since: on `main` when the entry was added.
- Why deferred: resolving the placeholder (as `_placeholder_resolver` does
  for `gather_numel` and `row_gather`) changes these fields for every kernel
  with a full slice whose subscripts are computed outside the slice loop,
  and with them the coalescing axes and the CuTe seeds and store policies;
  judging it takes a census and timings of its own on every backend.
- Pinned by: `test/test_autotuner_heuristics.py::TestPointwiseGatheredSlab::test_rolled_copy_of_an_op_reads_its_index_in_the_enclosing_graph`.

## pointwise-seed-grid-axes-uncounted

- Area: the Triton pointwise seed on sm100
  (`TritonPointwiseSeedHeuristic._warps_for_sm100`,
  `helion/_compiler/autotuner_heuristics/triton.py`), its residency term,
  for every kernel with an `hl.grid` axis or a masked last tile, row
  lookups (`PointwiseElementwiseFact.row_gather`) included.
- What is wrong: the residency term counts programs as
  `total_numel // tile_numel`. `total_numel` multiplies the tiled block dims
  only, so an `hl.grid` axis is left out and a nested `hl.tile` under it, a
  loop inside the program, is counted as programs; the floor also drops a
  masked last tile. `max_op_slab_numel` charges a grid axis as untiled
  fan-out, which lifts the starvation cap. Bind only, B200 model:

  ```
  for i in hl.grid(ids.size(0)):            # 4096 ids
      for tile_d in hl.tile(table.size(1)):  # table: [32768, 1024] bf16
          out[i, tile_d] = table[ids[i], tile_d]
  ```

  launches 4096 programs; the term counts 1024 // 4 = 256 and the seed is
  `([4], 16)` (upstream main at 111948cb: `([1], None)`, its tile smaller
  because main charges the table's rows). `table[ids[tile_t], tile_d]` with
  6144 ids of a `[12288, 513]` table launches 1536 programs and counts 769:
  `([4, 1024], 8)` (main: `([2, 1024], None)`). The same count on main
  gives `([4], 16)` for `x[i, tile_d] * 2` under `hl.grid` over a
  `[4096, 256]` x.
- Since: on `main` when the entry was added. The row lookups reach it since
  the sm100 warps rule caps only their lanes term.
- Why deferred: reading the launched grid
  (`TritonH100MatmulHeuristic._launch_grid`, which itself reads a symbolic
  grid extent at the generic size hint) changes the warps of every sm100
  pointwise kernel with an `hl.grid` axis or a masked tile, the cells the
  sm100 seed was tuned on among them; judging it takes timings of its own.
- Pinned by: `test/test_autotuner_heuristics.py::TestPointwiseGatheredSlab::test_rows_behind_a_loaded_index_get_no_lane_warps_on_b200`
  (`"grid index on the last dim"`, 768 programs counted for 4 launched).

## pointwise-seed-tunable-region-lanes

- Area: the Triton pointwise seed on sm100
  (`TritonPointwiseSeedHeuristic._warps_for_sm100`) for a gather whose
  region is sized by a registered tunable.
- What is wrong: `gather_numel` is `None` for such a region, so
  `pointwise_fact` charges the op its untiled extents, the whole table, as
  `max_op_slab_numel`, and the starvation cap does not bound the warps
  (the grid is 32 programs, so a row lookup gets the residency warps). For

  ```
  width = hl.register_tunable("width", PowerOfTwoFragment(1, 64, 8))
  for tile_t in hl.tile(ids.size(0)):        # 64 ids
      cols = hl.arange(width)
      out[tile_t.index[:, None], cols[None, :]] = table[
          ids[tile_t][:, None], cols[None, :]  # table: [8192, 64] bf16
      ]
  ```

  `max_op_slab_numel` is 524288 and the seed is `([2], 16)`: 16 warps for a
  program of 16 elements at the default width (128 at the widest). Upstream
  main at 111948cb gives the same seed. Bind only.
- Since: on `main` when the entry was added.
- Why deferred: counting the region at the tunable's default
  (`CompileEnvironment.tunable_default_hint` in `_numel_at_unit_tiles`) is
  not enough on its own: it also shrinks the slab, and the register-capped
  `BLOCK_FLOOR` then puts all 64 tokens in one `[64]` tile, one program for
  148 SMs (bind only). The fix waits on that floor for the row axis of
  whole-row tiles, a change of the pointwise seed's tiles on every target
  that needs timings of its own.
- Pinned by: `test/test_autotuner_heuristics.py::TestPointwiseGatheredSlab::test_rows_behind_a_loaded_index_get_no_lane_warps_on_b200`
  (`"rows of a tunable width"`).

## pointwise-slab-counts-rolled-copies

- Area: `DeviceIRAnalysis.pointwise_fact`
  (`helion/_compiler/device_ir_analysis.py`), `slab_numel` and `sfu_ops`,
  read by the Triton pointwise seed's byte and register budgets and its
  warps on every target.
- What is wrong: `memory_op_facts` lists the ops of a full slice's rolled
  alternative graph next to the originals (one indexing slot each, which is
  right for the config), and `slab_numel` sums both, though a config runs
  one of the two. For `out[tile, :] = x[2 * tile.index, :]` (x
  `[8192, 96]` bf16) the load and store add 288 and their copies 288 more:
  `slab_numel` is 576, also on upstream main at 111948cb. Every pointwise
  kernel with a full slice is charged about twice its slab (rope among
  them). `sfu_ops` walks the rolled graphs too: `torch.cos(torch.sin(
  table[ids[tile_t], :]))` counts 4 where a config runs 2, which crosses
  `SFU_W8` (3); 4096 ids of a `[4096, 512]` table get `([8], 8)` on B200,
  the same on upstream main.
- Since: on `main` when the entry was added.
- Why deferred: dropping the copies from the sum halves the slab of every
  pointwise kernel with a full slice, and with it their tiles on sm90,
  sm100 and sm120 (`[32]` to `[64]` for the kernel above on B200), and
  dropping them from `sfu_ops` moves the warps of every such kernel with a
  transcendental; judging it takes timings of its own.
- Pinned by: `test/test_autotuner_heuristics.py::TestPointwiseGatheredSlab::test_rolled_copy_of_an_op_reads_its_index_in_the_enclosing_graph`
  (`slab_numel == 576`).

## cute-seed-opens-search-knobs-at-some-extents

- Area: the CuTe search space (`cute_flat_fields`,
  `helion/_compiler/cute/autotune/search_surface.py`) of a pointwise kernel
  with an operand along its contiguous axis that does not vary over an
  outer axis, and `Kernel.autotune_multi` over shapes of such a kernel.
- What is wrong: the search varies `cute_vloop_sink` and `cute_lane_unroll`
  on a kernel one of whose seeds sets them, and the pointwise family's seed
  with several rows a thread
  (`CutePointwiseVecHeuristic._broadcast_hoist_seeds`), which sets both,
  fits some extents of a kernel and not others. One kernel then has two
  search spaces (`ConfigSpec.structural_fingerprint`), and
  `autotune_multi`, which compares the fingerprints of its arg sets, raises
  `InvalidAPIUsage` ("structurally compatible ConfigSpec instances") for
  two shapes of it. Bind only, B200 model:

  ```python
  for tile_n, tile_c in hl.tile([n, c]):
      out[tile_n, tile_c] = x[tile_n, tile_c] * weight[tile_c] + bias[tile_c]
  ```

  With an fp32 `x` of `[64, 256]` two seeds set the knobs and the search
  takes `cute_lane_unroll` from 1, 2, 4, 8 and 16 and `cute_vloop_sink`
  from both values; with `[24, 256]` no seed does and the search holds them
  at 1 and False. `[4096, 256]`, `[512, 256]` and `[4096, 24]` read as the
  first, `[4, 256]` as the second, and bf16 the same. The two fields have
  the same `choices` at every shape and differ in their `search_choices`
  alone: the first shape's seeds with the knobs on normalize to themselves
  and render at the second. A kernel whose structure opens a knob has it
  at every extent and is not affected in that knob: both for a reduction
  over a strided full slice and for a flattened gather along one tile
  stored along another, `cute_vloop_sink` alone for a batched layout
  change whose stores can be staged, `cute_lane_unroll` alone for a lone
  row, for a row under a device loop and for a pointwise kernel with a
  load under an `extra_mask` or at a computed or gathered coordinate
  (`pointwise_guarded_lane_sites`).
- Since: on `main` when the entry was added.
- Why deferred: there are two ways out, and neither is a local correction.
  Giving such a kernel one search space, by opening the two knobs on its
  structure or by holding them closed, adds them to its search at the
  extents the seed does not fit or takes them from it at the extents it
  fits: either changes what a search times and chooses for kernels that
  work today, and judging it takes a census of the kernels whose search
  space moves and timings of its own. Letting `autotune_multi` compare the
  two fields by their `choices` alone leaves the two search spaces as they
  are and changes what a public method accepts and does: the first arg set
  anchors config generation, so the joint search would vary the two knobs
  or hold them by the order of its arg sets, and with the 24-row shape
  first it could not reach the configs that are the other shape's seeds.
  Which of the two `autotune_multi` should do is the user's decision.
- Pinned by: none.

## ref-eager-singleton-tile-load

- Area: Eager indexing and Triton and CuTe loads of a statically known
  size-one axis, including CuTe computed fragments.
- What is wrong: With `x = torch.ones(1)` and `hl.tile(4, block_size=4)`,
  the compiled bare-tile load broadcasts across all four live lanes and
  sums to 4. Eager mode slices the tensor and sums to 1. An explicit
  all-true lane mask gives the same discrepancy. With an explicit coordinate
  tensor such as `hl.arange(4)`, Triton and ordinary CuTe can still broadcast
  a singleton, whereas computed fragments and masked eager loads check
  physical bounds. Computed-fragment tile stores also check physical bounds.
- Since: Triton and eager already differed on main at `362b7b182`.
  Ordinary CuTe already broadcast these loads. Computed CuTe fragments
  now use the same rule when the input extent is provably one.
- Why deferred: Matching the documented compiled load requires changing
  eager tile slicing and explicit-mask evaluation together. It would
  change the ref-mode results of existing programs; the user asked to
  keep the documented compiled rule and track the eager change separately.
- Pinned by: `test_singleton_tile_broadcast_feeds_fragment_sum_and_scan`
  and `test_masked_singleton_tile_applies_each_lane_mask` in
  `test/test_cute_fragment_value_codegen.py` check the compiled rule.
  No test requires the eager discrepancy.

## cute-fragment-captures-across-reused-tile-blocks

- Area: CuTe computed fragments in nested loops using the same
  `hl.register_block_size`.
- What is wrong: In a four-lane outer tile, save `ids = outer.index` and
  `saved_end = outer.end`. In a nested two-lane tile with the same block
  ID and origin zero, compute `v = ids + inner.begin`, then
  `out[:] = torch.cumsum(v, dim=0)`, `metrics[0] = v.sum()` and
  `metrics[1] = saved_end`. CPU replay of the generated CuTe kernel
  writes `[0, 1, 0, 0]`, 1, and 2 instead of `[0, 1, 3, 6]`, 6, and 4.
  The fixed contiguous destinations require neither a singleton load nor
  an indirect store.
- Since: Present on main at both the stack base `a2f18c2d0` and the
  current main `29c1bc1f2`: CPU replay returns the same wrong values
  there, on the parent `ddfc9ec52`, and on the corrected fragment load.
- Why deferred: Reductions and scans resolve symbolic shape axes against
  the active block, and scalar bounds can outlive the loop where they
  were defined. Preserving distinct bindings through symbolic scalar
  expressions, fragment transformations and nested graph placeholders
  requires a change to loop provenance beyond fragment-load indexing.
  A workaround is to use distinct block IDs or to consume the captured
  value before entering the inner loop.
- Pinned by: none.

## triton-grid-product-stored-in-int64

- Area: Python grid-index arithmetic used as a stored value in Triton and
  in ordinary and computed-fragment CuTe kernels.
- What is wrong: For an Int64 output of shape (1, 2), nest
  `for i in hl.grid(2, 4)` inside `for r in hl.grid(1)` and store
  `out[r, i - 2] = i * 2**30`. Eager stores [2147483648, 3221225472].
  With default indexing, both backends multiply in Int32 and sign-extend
  the result. Their SM103 programs store [-2147483648, -1073741824].
  An explicit `index_dtype=torch.int64` still gives those negative values
  for this nested loop on both backends. For the top-level Triton grid,
  explicit Int64 indexing does give the eager values. The default Triton
  interpreter reproduces the top-level wrap but misses the nested one.
  Unchecked CuTe computed fragments also evaluate the product in Int32
  with default indexing. Unlike the ordinary nested lowering, a computed
  fragment widens the index before multiplication under explicit Int64 indexing.
- Since: Pristine main at `229afece6` for both backends; also reproduced
  on `6e81e9c09` for Triton.
- Why deferred: Ordinary lowering must distinguish Python index arithmetic
  used as a value from address arithmetic and explicitly typed tensor math.
  Correcting it calls for separate coverage of existing configurations and
  the cost of widening ordinary kernels. This entry concerns unchecked
  stores only.
- Pinned by: `test_grid_induction_product_uses_kernel_index_type` in
  `test/test_cute_fragment_loop_captures.py` checks computed-fragment
  index widths; it does not exercise the ordinary nested-store overflow.

## cpp-fake-mode-tile-provenance

- Area: all Helion backends when PyTorch constructs C++ fake tensors
  (`CPP_FAKETENSOR=1` on the November 2026 nightly).
- What is wrong: `create_fake_tensor_mode(ShapeEnv())` raises
  `AttributeError: 'CppFakeTensorMode' object has no attribute
  '_get_output_tensor_from_cache_entry'` before binding a kernel.
  `CPP_FAKETENSOR=1 pytest test/test_fake_tensor.py::test_fake_tensor_mode_supports_cond`
  reproduces it without CUDA.
- Since: reproduced on upstream main at `f1d2bf392`.
- Why deferred: the C++ implementation does not use Python's dispatch
  cache or expose its output-rebuilding hook. Simply skipping that hook
  allows the conditional test to run, but all three
  `test_bmm_cast_keeps_distinct_tile_axes` cases then lose a symbolic tile
  at the cast between two matrix multiplies: the second multiply's
  `m_block_id` is `None` instead of the first multiply's block ID. A
  private Python mode constructed under
  `torch._dynamo.config.patch(use_cpp_fake_tensor=False)` passes those
  eager tests (all six cases in the module), but still receives C++ fake
  inputs from Dynamo. On main, `_overlap_aliases((x[:4], x[4:8]))` with
  a 16-element strict C++ fake tensor calls `data_ptr()` and raises; the
  Python-fake case returns the expected disjoint identity. The alias
  partition and `CompileEnvironment.live_example_input` both use a
  Python-subclass check to distinguish trace inputs from concrete storage.
  A constructor switch alone cannot guarantee that callers using the C++
  mode will keep fake addresses out of native layout and alias proofs.
  Supporting that mode across backends needs agreement on those proofs as
  well as on symbolic tile provenance.
- Pinned by: `test/test_fake_tensor.py::test_fake_tensor_mode_supports_cond`
  and `test_bmm_cast_keeps_distinct_tile_axes` exercise these constraints in
  the normal Python mode. No C++ mode support is asserted.

## triton-raw-storage-lazy-negative-inputs

- Area: compiled Triton kernels that consume a tensor's raw storage without
  first resolving PyTorch's negative view bit. The shipped B200 MLA preset
  is a measured example.
- What is wrong: a lazy-negative view has the original storage address but
  represents the negated values. The Triton launcher receives the address,
  not that logical negation. With `m` the published `flash_mla.py` module:

      data = m._make_inputs(65, seed=41)
      q, kv, pages, lengths, scale = m._kernel_args(data)
      def call(x):
          return m.flash_mla(x, kv, pages, lengths, scale)
      ordinary = call(q)
      negative = torch._neg_view(q)
      assert torch.equal(call(negative), ordinary)  # incorrect
      materialized = negative.resolve_neg()
      expected = m.reference(dict(data, query=materialized))
      torch.testing.assert_close(call(materialized), expected, atol=0.01, rtol=0)

  On B200 with PyTorch 2.14.1, the maximum absolute error against this
  reference was 1.390625 for the view and 0.00390625 after resolving it.
  Cache reuse exposes the problem in this reproducer; it is not required
  for the distinction between physical and logical values.
- Since: reproduced on `main` at `f1d2bf392`.
- Why deferred: a caller can pass `tensor.resolve_neg()`; materializing in
  the body of an individual read-only kernel could protect that input
  too. Neither addresses other raw-pointer consumers or writes through
  negative views. A shared fix must account for both fresh and cached
  launches and for graph capture. Materializing a temporary for a writable
  argument without propagating its writes would itself be incorrect.
- Pinned by: none.

## triton-gluon-overlap-across-storage-wrappers

- Area: Triton and Gluon eager binding, prepared-call guards, and in-kernel ordering of accesses to arguments that share memory.
- What is wrong: For an ordinary contiguous tensor `x`, `y = torch.from_dlpack(x)` can share all of its bytes but have a different PyTorch storage. In `test/test_storage_alias_keys.py`'s `_store_then_load_argument`, bind `(x, y)` instead of `(x, x.view_as(x))` with static shapes and a four-warp, one-row tile. The ordinary view emits a CTA barrier between the write to `x` and the cross-lane read of the other argument. The DLPack pair reuses the disjoint binding and emits none. The prepared guard for disjoint inputs also accepts this pair. Both outcomes were reproduced with the actual CPU code generators for Triton and Gluon. The missing barrier is established; no particular numerical failure rate is claimed. Where aliasing is required, use the same tensor or an ordinary PyTorch view of it.
- Since: Reproduced on bare main at `fae7cd0e9`, `ba2e8c720` and `854fbf8ce`. The overlap-aware binding from #4531 handles views of one PyTorch storage; it did not cover multiple storage wrappers over one allocation.
- Why deferred: This requires a runtime change shared by Triton and Gluon. Concrete overlap detection, its cached partitions and the fast prepared guard must agree on the occupied bytes and device even when storage identities differ, without querying pointers on fake tensors. Gemma's new preset does not write its input weights, and its eager guard rejects overlapping concrete ranges before launch.
- Pinned by: Existing `test/test_storage_alias_keys.py` controls cover same-storage views and disjoint inputs; none currently pins ordering for the DLPack pair.

## grouped-d-shift-store-below-output

- Area: CuTe backend, a grouped GEMM over a device layout (offsets or split
  sizes) at a config that names `tcgen05_grouped_d_shift=True`: a config
  passed to the kernel or read from the autotune cache, or a candidate of a
  search whose `autotune_config_overrides` name the option. No search
  proposes the option on its own
  (`helion/_compiler/cute/grouped_d_shift.py`, `d_shift_searched`).
- What is wrong: the bounded D shift stores every tile of a group through
  one host-encoded rank-3 TensorMap whose address is M rows below the output
  (`helion/runtime/cute/host_wrappers/tcgen05.py`,
  `append_epilogue_tma_wrapper`: `arg.iterator - shape0 * stride0`, with the
  extents (M, N, M + 1), or (N, M, M + 1) for an N,M worklist), so that the
  rows past a group's end fall outside the row extent and are not written.
  The last tile of every group whose rows do not fill it is then a store
  whose box leaves the tensor. `cuTensorMapEncodeTiled` gives a descriptor
  the large allocation class once its extents hold 128 KiB, and PTX ISA 9.5
  ("Out of Boundary Access") leaves such a store undefined unless the
  128 KiB from the descriptor's address are accessible: here that is memory
  below the output, which the kernel does not own.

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

  With a bf16 `a` of 2048 x 2048, `weights` of 16 x 1536 x 2048, int32
  `offsets`, block sizes registered as (256, 128, 64) and the config
  `helion.Config(block_sizes=[256, 128, 64],
  pid_type="persistent_interleaved", tcgen05_cluster_m=2,
  tcgen05_grouped_mode="worklist_nm", tcgen05_grouped_full_allocation_a=True,
  tcgen05_grouped_d_shift=True)`, the wrapper plans of the generated code
  carry `'bounded_output_shift': True` and its store of the output names no
  per-group descriptor; without the last option the store names the group's
  own descriptor, which is based on the group's first row inside the output.
  Measured on a B200 (driver 580.82.07) only: a store through a descriptor
  of the shift's geometry writes the in-bounds bytes and touches no other
  page, while a load through it reads below the output; the shift never
  loads. No wrong result and no fault is known, and no other device or
  driver was measured.
- Since: on `main` when this entry was added, where the autotuner proposed
  the option as well (178 of the 214 compiler seeds of the binding above,
  and a coordinate of every search of it). "[cutedsl] Keep the bounded
  grouped D shift out of autotune seeds and search" narrowed it to configs
  that name the option.
- Why deferred: the descriptor's class is chosen where the CuTe DSL encodes
  the descriptor, inside its compiled host code, which Helion cannot reach.
  A small-class descriptor takes a CuTe DSL on PTX ISA 9.5 (`.alloc_small`
  on `tensormap.replace`), a descriptor that Helion encodes itself and
  passes to `cuTensorMapSetAllocationClass` (CUDA 13.5), or a copy that the
  kernel makes and clears on the device as CuTe DSL 4.8.1 does: its
  experimental `tensormap_replace`
  (`cutlass/experimental/primitives/nvvm_wrapper.py`) clears bit 21 of
  32-bit word 2 of a descriptor whose `global_dim` or `global_stride` it
  replaces (its "always-safe out-of-bounds fetch mode"), unless its caller
  passes `keep_oob_fetch_window`. The shift's descriptor is static and the
  kernel holds no copy of it: making and clearing one is other generated
  code for every config that names the option, judged on a device by the
  pages its stores touch and by what it costs. Storing the tail
  tiles through the group's own descriptor instead, a copy that the kernel
  rewrites per group and clears to the small class
  (`helion/_compiler/cute/tensormap_alloc_class.py`), changes the generated
  code and the timing of every config that names the option, and gives up
  the fixed descriptors the option exists for (on that B200 the same config
  without the option is 0.1% to 6.5% slower), so it takes device timings of
  its own. Refusing the option would stop saved configs and cache entries
  from compiling.
- Pinned by: the descriptor's address and extents, in
  `test/test_cute_grouped_d_shift.py::test_fixed_bounded_d_view_and_live_coordinates_mask_exact_rows`;
  that a config which names the option still compiles to it, and that no
  search proposes it, in `test/test_cute_grouped_d_shift_gate.py`
  (`test_an_explicit_config_keeps_the_shift_and_its_code`,
  `test_a_search_gets_no_seed_that_stores_through_the_shift`).

## cute-flash-sentinel-start-taken-for-minus-inf

- Area: CuTe backend, the fused flash attention forward
  (`helion/_compiler/cute/analysis/attention_match.py`,
  `_attention_loop_starts_fused`), for a kernel whose running max starts
  at a finite sentinel, the `-1e30` of `benchmarks/cute/attngym_kernels.py`
  and of `helion._testing.cute_attention_kernels.attention_mla`.
- What is wrong: the fused bodies start every row from `(m, l, acc) =
  (-inf, 0, 0)`, and they are taken for a kernel that starts from a
  sentinel `m0` at or below `-_running_max_sentinel_bound` (about -2.5e9
  for fp32) with `acc = 0` and `l != 0`. The two agree on a row that sees
  a score above `m0`. On a row that sees none, the kernel as written
  keeps its running max at `m0`, so that a score below it adds nothing
  to the start, and the fused body computes from its own start. Three
  forms of it, each the kernel's statements run eagerly
  (`ref_mode=helion.RefMode.EAGER`) against the fused body at
  `block_sizes=[1, 128, 128]` on a B200:
  - Finite scores at or below the sentinel. `_attention_from` of
    `test/test_cute_flash_start_values.py` with its three starts passed as
    compile-time constants, `hl.constexpr(-(2**32))`, `hl.constexpr(1.0)`
    and `hl.constexpr(0.0)` (a plain float is a runtime scalar, whose
    start is not fused), on bf16 operands of shape (1, 2, 256, 64) with
    `q = 2**16`,
    `k = -(2**16)` and `v = 1`: every score is about -5e10. Eager stores
    0 (`m` stays at the sentinel, `p = exp2(score - m)` is 0, and
    `acc / l` is `0 / 1`); the fused body stores 1, the softmax of equal
    scores. (fp8 operands reach such scores under a runtime scale. The fa4
    body, which an even KV tile count takes, takes them from a sentinel
    start as on `main`; the single-tile family, which takes the other fp8
    geometries, declines fp8 operands over a sentinel start,
    `_attention_fp8_sentinel_start`.)
  - The LSE of a row that sees no key.
    `cute_row_kv_begin_mask_attention_with_lse` of
    `test/test_cute_backend.py` with its running max started at `-1e30`,
    on fp16 operands of shape (1, 2, 256, 64) with `kv_begin = 256` on
    rows 128 to 255: both store an output of 0 on those rows; eager
    stores `m + log2(l) = -1e30` and the fused body `-inf`. (This is the
    fa4 body, the reproducer's default at its two KV tiles. The single-tile
    body with two score stages, the default at three KV tiles, stores the
    same `-inf` at shape (1, 2, 384, 64) with `kv_begin = 384` on rows 256
    to 383. The single-warpgroup body, which one KV tile takes, declines a
    per-row KV bound over a sentinel start,
    `_attention_row_bound_sentinel_start`.)
  - The output of a row that an additive bias hides.
    `cute_biased_attention` of the same file with its running max started
    at `-1e30`, on fp16 operands of shape (1, 2, 256, 64) with an fp16
    bias of `-inf` on rows 128 to 255: eager stores 0 on those rows and
    the fused body NaN. It divides by the zero row sum: the normalizer
    that maps a zero row sum to 0 (`empty_row_normalizer` and
    `_flash_ws_inv_sum_source` in `helion/_compiler/cute/cute_flash.py`)
    is rendered for a per-row KV bound and a BlockMask, not for a bias.
    At sequence 128 the small biased body takes this kernel and stores 0.
- Since: on `main` when the entry was added. `main` at `6972d8c3b` fuses
  every start and gives the same three results; the start check that came
  with this entry declines the other starts and leaves the sentinel.
- Why deferred: the fused bodies have no start but their own. Declining
  the sentinel moves the six fused attention-gym variants and
  `attention_mla` to the generic lowering, and the sentinel is how such a
  kernel has to be written: where a mask hides a KV tile from a row, a
  start of `-inf` computes `-inf - -inf`. Reproducing the sentinel means
  an epilogue, in every body family, that combines the kernel's start
  with the body's result (`m = max(m0, m)` and both statistics rescaled
  by `exp2` of the differences), with the device tests of each family. A
  proof that no score reaches the sentinel needs a bound of the operands
  and of every score transform (fp16 operands have one, bf16 operands do
  not), and says nothing of a row that sees no key.
- Pinned by: `test/test_cute_flash_start_values.py`,
  `test_a_running_max_from_minus_infinity_or_a_sentinel_is_fused[sentinel-max]`,
  holds that the sentinel start is fused. None holds the three results.

## cute-full-sum-evaluates-its-divisor-early

- Area: the CuTe host tail's full sum with a divisor
  (`helion/_compiler/cute/host_full_sum.py`,
  `helion.runtime.cute.full_sum.try_full_sum`), with `cute_host_paired_sum`
  "mapped" or "narrow", on the audited ATen build only: on every other
  build the helper returns before it evaluates the divisor.
- What is wrong: for `total = torch.sum(out) / x.size(0)` Python evaluates
  the sum and then the divisor, each once. On the audited build the helper
  evaluates the divisor first (`divisor_fn`), then runs its proofs, then
  launches the sum. `_host_scalar` admits any name, attribute and subscript
  typed as a number and the metadata calls of any tensor, so evaluating
  the divisor can run code of the caller (the `__torch_function__` of a
  tensor subclass `x`, a property such as `cfg.n`). Two forms:
  1. A call that the helper answers has evaluated the divisor before the
     sum. Code that changes `out` while the divisor is evaluated changes
     the result: with an ordinary CUDA `out` of 128 ones and an `x.size(0)`
     that calls `out.zero_()` and returns 2, the statement gives 64 and the
     helper's kernel reads zeros.
  2. A call that the helper declines after that (a tensor it does not
     take, a divisor whose value is a tensor or a `bool`, a mode that the
     divisor's own code installs) has evaluated the divisor, and the
     original statement evaluates it again: code that runs in it runs
     twice. A mode that is active when the helper is called is no such
     case: the helper declines before the divisor.

  Both forms run on the audited build (torch 2.16.0.dev20261026+cu130):
  with a divisor function that zeroes `out` and returns 2 the helper
  returns 0 where the statement gives 64, and called on a CPU, a strided or
  an fp16 tensor it reads a counting divisor once and returns `None`.
- Since: on `main` since the divisor support of the full host sum
  (`d32e9cade`), where the divisor was an argument of the helper's call:
  the second form held on every build and under a mode, the first on the
  audited build, the only one where the helper answers. "[cutedsl] Fix the
  full host sum's fallback and its divisor's reciprocal" keeps the helper
  from evaluating the divisor on an unaudited build and under a mode of
  the caller, which leaves the audited build without one.
- Why deferred: evaluating the divisor after the proofs lets its code
  invalidate them before the launch, so the proofs would have to run a
  second time, on the one build where the helper is meant to save host
  time; and the order of sum and divisor can only be kept by proving at run
  time that the divisor runs no code of the caller (its tensor operands
  ordinary, its number operands of exact type, the admission narrowed to
  tensor metadata and typed names) or by splitting the launch, which gives
  back the elementwise launch that the divisor support removed. Either is
  a new hand-over of the divisor: the first narrows the divisors that the
  helper takes today, and both change the host time of the calls it
  answers, on the audited build, which no CI job runs.
- Pinned by: `test_runtime_helper_reads_the_divisor_before_its_proofs` in
  `test/test_cute_host_full_sum.py` (the divisor is read once by a call
  that the proofs then decline).

## tile-index-traced-narrower-than-widened-root

- Area: `tile.index` of a Triton root grid whose lane coordinates codegen
  widens to Int64, read under `debug_dtype_asserts`, or, where the
  coordinates leave the kernel's index dtype, in arithmetic that the
  lowering converts to that dtype, or in an operation with a tile, which
  is computed in the coordinates' Int64 whatever their range
  (`_root_coordinate_dtype` in `tile_strategy.py` has the full rule).
  Among such roots: a shifted or strided root whose bounds are not all
  literals; a zero-based one whose end is a scalar argument or a loaded
  Int64, UInt32 or UInt64 tensor; one with literal bounds whose padded
  lanes pass Int32, or whose tile width the config does not fix; and a
  zero-based root over a tensor's size once a wide empty argument widens
  the grid.
- What is wrong: `tile.index` is traced with the kernel's index dtype
  (Int32 by default, the fake of `tile_index` in `language/tile_ops.py`),
  while codegen gives the root's coordinates Int64. With two Int64 outputs
  of 8 elements and `pid_type="persistent_blocked"`,

      bs = hl.register_block_size(4)
      for t in hl.tile(0, block_size=bs):
          out[t.index % 8] = t.index
      for t in hl.tile(2**31, 2**31 + 2, block_size=bs):
          other[t.index % 8] = t.index

  stores `other[:2] == [2147483648, 2147483649]`, the tile's indices, but with
  `HELION_DEBUG_DTYPE_ASSERTS=1` the second root's index is cast to its
  traced Int32 (`load_1 = tl.cast(load_1, tl.int32)`) and the stores are
  `[-2147483648, -2147483647]` (the Triton interpreter on the CPU).

  Without the asserts the same mismatch shows where the lowering of an
  operation on the index converts to the traced dtype. With two Int64
  outputs of 8 elements,

      @helion.kernel(static_shapes=False)
      def k(doubled, lane, start, stop):
          for tile in hl.tile(start, stop, block_size=4):
              doubled[tile.index & 7] = tile.index * 2
              lane[tile.index & 7] = tile.index - tile.begin

  and `start = 2**40 - 3`, `stop = 2**40 + 3`, the code stores the
  products' low 32 bits in `doubled` (-6, -4, -2, 0, 2, 4 for the six
  coordinates: `tl.cast(indices_0 * v_0, tl.int32)`) and `2**40 + 0` to
  `2**40 + 3` in `lane` (`tile.begin` is `tl.cast(offset_0, tl.int32)`),
  where reference mode, whose index holds the coordinates in Int64, stores
  twice the coordinate and the offset in the tile, 0 to 3. The index
  itself is the coordinate in the code too: stored, under
  `.to(torch.int64)`, `+ 1` and `& 7`. With `index_dtype` set to Int16,
  Int8, UInt8 or UInt32 the same two are narrowed to that dtype; with
  Int64, and with `start = 3`, both are what reference mode stores (the
  Triton interpreter on the CPU).

  An operation of the index with a tile is computed in the coordinates'
  Int64 where the coordinates fit Int32 as well: for `hl.tile(2, 5)` with
  int arguments and an Int32 `x` of 2**31 - 1 at index 4,
  `x[tile] * tile.index` is 8589934588 in Triton's CPU interpreter, where
  reference mode and an Int32 product have -4; the sum and the maximum of
  the product differ in the same way.
- Since: #4671 (`92ae27838`), which chose each root's coordinate width
  apart from the storage index type.
- Why deferred: the width codegen picks depends on the config (the
  configured tile width decides whether the last tile's padded lanes pass
  Int32) and on host size origins, while `tile.index` is traced once,
  before any config, for a block id that several roots can share (here
  through one registered block size). Tracing Int64 for every root some
  config could widen changes the generated code of ordinary shifted roots;
  a traced dtype per root and config needs the tracer to see codegen's
  decision.
- Pinned by: `test_an_empty_root_does_not_narrow_a_later_live_root` in
  `test/test_cartesian_grid_codegen.py` runs with `debug_dtype_asserts`
  off and checks the stores above without the asserts. In
  `test/test_unsigned_index_operand.py`,
  `test_a_wide_tiles_index_times_a_number_keeps_its_low_32_bits` holds
  the narrowed product and
  `test_a_shifted_tiles_index_times_a_tile_is_computed_in_int64` the
  index with a tile.

## dynamic-shapes-empty-input-reshape-fails-to-bind

- Area: tracing a kernel's wrapper with `static_shapes=False`, every
  backend.
- What is wrong: a kernel whose wrapper reshapes an input through a product
  of its sizes fails to bind when the call that is traced has a zero extent
  in that input:

      @helion.kernel(static_shapes=False)
      def copy_rows(w3):
          w = w3.view(w3.size(0) * w3.size(1), w3.size(2))
          out = torch.empty_like(w)
          for tile in hl.tile(w.size()):
              out[tile] = w[tile]
          return out

  `copy_rows.bind((torch.empty(0, 2, 64),))` raises `TorchOpTracingError:
  AssertionError: 2 not in VR[1, 1]`, from a range that PyTorch's `ShapeEnv`
  refines for a guard of the reshape, and `(3, 0, 64)` raises
  `TorchOpTracingError: ZeroDivisionError: integer modulo by zero`, in
  `torch._refs._reshape_view_helper_core_alg`. `(3, 2, 64)` and `(0, 1, 64)`
  bind, and so does every one of them with `static_shapes=True`. Eager
  PyTorch reshapes all of them. A call with `(0, 2, 64)` after one with
  `(16, 2, 64)` is traced again and raises the same error. Measured on
  `main` at `dfd3c9cfa` with PyTorch 2.15.0: the binds on CPU and the two
  calls on a B200, with the Triton and the CuTe backend.
- Since: on `main` when the entry was added.
- Why deferred: with dynamic shapes every size is traced as a symbol, a size
  of zero included (`specialize_zero_one` follows `static_shapes`), and the
  symbolic reshape of PyTorch takes a size symbol for a positive number. A
  fix makes the extents of zero of a traced call static, which changes
  what a binding of every backend is keyed on and which calls it serves, or
  changes how PyTorch reshapes a tensor with symbolic sizes.
  `dynamic-size-of-zero-declared-positive` lists the consumers of the same
  declaration in device code.
- Pinned by: none.

## inductor-dynamic-graph-does-not-guard-specialized-sizes

- Area: a kernel called inside `torch.compile` with dynamic shapes
  (`helion/_compiler/_dynamo`, `helion/_compiler/_inductor`); measured with
  the CuTe backend.
- What is wrong: a kernel that specializes the size of an input with
  `hl.specialize` runs, inside a compiled dynamic-shape graph, at other
  sizes than the one its code was generated for:

  ```python
  CONFIG = helion.Config(
      block_sizes=[1, 64], num_threads=[0, 16], cute_vector_widths=[1, 4]
  )

  @helion.kernel(backend="cute", static_shapes=False, config=CONFIG)
  def rows_of_flags(table, flags):
      k = hl.specialize(table.size(0))
      n = flags.size(0)
      out = torch.empty([n, k], dtype=table.dtype, device=table.device)
      for tile_n, tile_k in hl.tile([n, k]):
          keep = flags[tile_n]
          out[tile_n, tile_k] = hl.load(
              table, [None, tile_k], extra_mask=(keep > 0)[:, None]
          )
      return out

  def graph(table, flags):
      return rows_of_flags(table, flags)

  compiled = torch.compile(
      graph, fullgraph=True, backend="inductor", dynamic=True
  )
  ```

  `table` is fp16 and `flags` holds eight int32 ones. After a first call
  with a table of 64 elements, the graph's only guard on the table's size is
  `2 <= L['table'].size()[0] <= 2147483647`. A call with a table of 2
  elements, a view of a 64-element buffer, then compiles nothing and
  returns an `(8, 64)` tensor whose rows hold the buffer's 64 elements, 62
  of them from past the table's end, where the kernel's `torch.empty([n,
  k])` asks for `(8, 2)`. A table of 128 elements returns its first 64. A
  graph whose first call has a table of 128 elements fails in the lowering:
  `RuntimeError: Helion kernel trace or compile environment differed between
  Dynamo capture and Inductor lowering`. `hl.specialize` records its guard
  in the `ShapeEnv` of the kernel's own trace, whose symbols mirror the
  graph's sizes; `infer_output_spec` (`helion/_compiler/_dynamo/variables.py`)
  hands no guard on the specialized size back to Dynamo, and the lowering
  renders the kernel from placeholder inputs that give every dynamic size
  64 elements (`lower_helion_kernel`,
  `helion/_compiler/_inductor/template_buffer.py`), so the code is generated
  for 64 elements whatever the graph is called with. Measured on `main` at
  `a3a16f6c4` on a B200 with PyTorch 2.15.0.
- Since: on `main` when the entry was added.
- Why deferred: the compiled graph has to carry the specialization: a guard
  that Dynamo installs for the specialized size when the kernel is captured,
  so that another size compiles the graph again, or a size that the capture
  makes static. Either changes which graphs a kernel inside `torch.compile`
  compiles and when, for every kernel that specializes a size, and what the
  capture and the lowering have to agree on about a kernel's trace.
- Pinned by: none.

## aot-export-serves-other-input-classes

- Area: AOT standalone export in compile mode (`helion.aot_kernel` under
  `HELION_AOT_MODE=compile`), Triton and CuTe:
  `AOTAutotuneCache._maybe_run_compile` and the dispatcher that
  `aot_compile.generate_standalone_file` writes. Without a structural policy
  (the default): the dynamic export (`static_shapes=False`, also the
  default) for every class below, and the static export for the residue of
  a base pointer. With a structural policy: the dynamic export for size
  guard facts.
- What is wrong: a dynamic export without a structural policy holds the
  code of one binding, the one whose compile-mode call exported last, and
  sends every call to it. Its dispatcher checks the index width and the
  values of `hl.specialize` and `hl.constexpr` inputs; among several stored
  configs the heuristic's key picks one. It checks nothing else that the
  runtime keys a binding on: no runtime input specialization
  (`CompileEnvironment.runtime_input_specializations`, CuTe's packet
  residues `cute_persistent_vec_alignment_matrix_v3` among them), no size
  guard fact (`BoundKernel._guarded_input_facts`), no dtype and no rank.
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

  Under a structural policy the export keeps a variant for each class of
  the runtime input specializations and raises `ValueError` ("No standalone
  variant") for the unaligned view and for the `[64, 61]` input. It keeps
  none for a size guard fact: `add_one` exported at `[1, 64]` with the CuTe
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
- Why deferred: the export without a structural policy is built on one
  binding's code for every call: it keeps one binding a file, and the error
  of `_check_ordinary_dynamic_answer` says so. The runtime keeps a binding
  for each class. A check of the class in the dispatcher is not enough on
  that design: every CuTe binding of a packet dtype carries its residue
  class, whether or not its code has a packet, so the file of one binding
  would refuse most other shapes and views, calls that it serves correctly
  today among them. Serving them takes a variant for each class in the
  file, as the structural export keeps: the file's table format, a form of
  each classifier that needs no Helion import, and compile runs that visit
  every class. The other way is code that holds for every class, generated
  without the binding's dispatch guards as Inductor's render of a dynamic
  graph is: that takes the packets out of every dynamic CuTe export that
  has them and leaves to a guard what no lowering reads through that switch
  (alias classes, a dim that the binding fixed at 1, dtype and rank). The
  structural export would have to key its variants on the guard facts too,
  which turns its dynamic variants of every kernel with such a fact into
  one variant a class. Each of these changes which calls an exported file
  accepts or how fast it serves them.
- Pinned by: `test_a_plain_dynamic_export_rejects_a_binding_the_hook_answers_otherwise_for`
  and `test_dynamic_standalone_still_accepts_pointer_config` in
  `test/test_aot_autotuning.py` hold the design (the binding that exports
  last writes the file, which serves the calls of other shapes), and
  `test_dynamic_standalone_checks_baked_inputs` its two checks.

## cute-packet-base-proof-places-views-on-the-stand-in

- Area: the base-pointer proof of the CuTe backend's packets
  (`CompileEnvironment.tensor_alignment_owner`,
  `helion/_compiler/compile_environment.py`; `cute_tensor_base_is_aligned`,
  `helion/_compiler/cute/memory_ops.py`, which the packet lowerings of the
  backend read), for a tensor that the wrapper of a static-shape kernel
  views at a storage offset of its own choosing in the storage of an input
  that is itself a view at a nonzero storage offset.
- What is wrong: the proof takes the base of a view that the wrapper derives
  from an input as the input's base, whose residue the binding keys, plus
  the difference of the two storage offsets in the trace. A static-shape
  trace stands in for an input with a tensor at storage offset 0
  (`CompileEnvironment._to_fake_tensor`), so that difference is the view's
  offset from the start of the storage, not from the input. For a view
  that is placed by its input's position (a slice, a `view`, an
  `as_strided` at `x.storage_offset() + k`) the two are the same number.
  For a view at an absolute offset they differ by the input's own offset:

  ```python
  @helion.kernel(
      backend="cute",
      static_shapes=True,
      ignore_warnings=[helion.exc.TensorOperationInWrapper],
  )
  def column_sum(b):
      v = b.as_strided((2048, 764), (768, 1), 5)
      out = torch.empty([764], dtype=torch.float32, device=b.device)
      for tile_c in hl.tile(764):
          out[tile_c] = torch.sum(v[:, tile_c], 0)
      return out

  b = torch.randn(2048 * 768 + 8, device="cuda")[3:]
  ```

  `b` starts 12 bytes into its storage and `v` 20 bytes into it, which is 4
  bytes into a 16-byte packet. The trace places `v` 20 bytes past `b`, the
  binding's residue of `b` is 12, and the proof reads `(12 + 20) % 16 == 0`.
  Codegen then takes the loads of `v` as 16-byte packets in every config
  with `cute_vloop_sink` and four-element vectors on the tile, and the
  first seed of `CuteStridedReductionHeuristic` is one (`block_sizes=[64]`,
  `num_threads=[16, 8]`, `cute_vector_widths=[1, 4]`,
  `reduction_loops=[128]`): its code has eight `_cute_load_v16b_if` loads
  of `v`, and the call stops with `CUDA error: misaligned address`
  (`CUDA_ERROR_MISALIGNED_ADDRESS`). Measured on `main` at `a5e5b3a09` on a
  B200 with PyTorch 2.16.0a0 and driver 580.82.07; on CPU the same seed
  renders the same eight loads there. With `b` the whole tensor the kernel
  returns the sums.

  The other readers of the proof place such a view the same way; this
  packet is the one that was measured.
- Since: on `main` when the entry was added.
- Why deferred: the trace cannot tell the two kinds of view apart. With
  the stand-in at offset 0 a slice of the input and an absolute view have
  the same offset, and the proof is right for the first, which every slice
  and `view` of an input is. A sound proof needs the input's storage
  offset. One way is a guard on it for each input one of whose derived
  views a packet's proof reads, as a TensorMap's view has it
  (`tensor_descriptor_alignment_keys`): that the input starts its storage,
  or that its offset is a whole number of the widest packet. A binding
  with such a view then binds, compiles and searches apart for the inputs
  that fail the guard, and for those its derived views lose their packets
  in every lowering that reads the proof, the slices included, whose
  packets are right today. The other way moves the stand-in to the
  input's offset, which is the change that
  `dispatch-does-not-key-guarded-values` describes. Either changes the
  bindings, the generated code and the timing of kernels that view an
  input at an offset correctly today, across the lowerings that read the
  proof.
- Pinned by: none.

## dispatch-does-not-key-guarded-values

- Area: dispatch of a binding (`BoundKernel._guarded_input_facts` and
  `_number_key`, `helion/runtime/kernel.py`) and the stand-in of a
  static-shape input (`CompileEnvironment._to_fake_tensor`,
  `helion/_compiler/compile_environment.py`), every backend; measured
  through a masked tile packet of the CuTe backend.
- What is wrong: a trace turns a value that it compares into a literal under
  a guard, and takes some values of its example inputs for constants. The
  key of a binding does not hold every such value. It holds the sizes that
  the trace of a dynamic-shape binding specializes, replaces or equates and
  the `!= 1` guards that code generation records, every tensor size of a
  static-shape binding, and a value that the kernel `hl.specialize`s. It
  does not hold a guard that only bounds a size of a dynamic-shape binding.
  With either setting of `static_shapes` it holds a plain number argument by
  its type alone, and neither a number that the wrapper reads from a
  tensor's data (the trace takes that one at its hint) nor the storage
  offset of an input (a static-shape trace reads 0 for it, whatever the
  input's). A tensor that the wrapper sizes by `min(driver.size(0), 64)`
  is traced, for a driver of 128 elements, with the literal extent 64
  under the guard `driver.size(0) > 64`. A call that fails the guard gets
  the same binding and runs code that was generated for 64 elements on a
  tensor that the wrapper makes shorter, or empty:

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
  program is valid for a table of any length. After a call with an fp32
  driver of 128 elements, a call with a driver of 0 elements is served by
  the same binding and stops with `CUDA error: an illegal memory access was
  encountered`: the kernel loads the table in packets of four elements, a
  packet whose mask fails reads the table's first elements, and the table
  has none. A driver of 8 elements returns zeros. Measured on `main` at
  `a3a16f6c4` on a B200 with PyTorch 2.15.0. On CPU the only guard of the
  trace on an input size is that inequality, and drivers of 0, 8, 16, 64
  and 256 elements bind to the binding of 128.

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
- Why deferred: keying the guards that bound a value gives every binding
  whose trace compares one (a `min`, a `max`, a `narrow`, a branch of the
  wrapper) a binding for each outcome of each comparison, and keys a number
  argument that today is keyed by its type. The dispatch key, the fast
  dispatch schema and the guards of a prepared call grow by those facts for
  every backend, and kernels that one binding serves today bind, compile and
  autotune once a class. A number that the wrapper reads from a tensor's
  data has no value before the wrapper runs, so no key can hold it. The
  storage offset has no guard to key: a static-shape trace has its
  stand-in's offset, not the input's, and what the wrapper reads there has
  to agree with the stand-in. A wrapper that views an input's storage at
  the input's own offset (`x.as_strided(size, stride,
  x.storage_offset())`) works today at every offset through one binding
  (offsets 0, 64 and 96, the same revision and machine): the trace places
  the view on the stand-in, and the wrapper computes the offset again in
  each call. Handing the trace the input's offset at that read, as a fact
  that the key holds (`tensor_property_value` extracts it), places such a
  view that many elements past its input in the layouts that the alias and
  dependency analyses compare, unless the stand-in moves to the input's
  offset as well, and gives each offset of such a program a binding, a
  compile and a search of its own. A symbol for the offset, as a
  dynamic-shape trace has it, makes the layouts of static-shape kernels
  symbolic where code generation takes literals today. Each is a change to
  what a static-shape trace stands in with and to what its key holds, for
  every backend, and none is a correction of the read alone. The other
  way, taking nothing from a literal extent that such a value can stand
  behind, removes the packets and the other static lowerings of every
  kernel whose wrapper derives a tensor with literal extents, most of which
  no call reaches at another size (an `hl.specialize`d size, a `narrow`
  that raises for a shorter input).
- Pinned by: none.

## kernel-named-like-a-builtin-breaks-its-generated-code

- Area: the generated module of a kernel whose own name, or one of whose
  parameters' names, is a Python builtin's (`max`, `zip`, `float`, `len`,
  ...), on every backend: the module that the process compiles, the exports
  (`to_code(allow_helion_deps=False)`, `to_code(jax_fn=True)`, the
  standalone CuTe export) and the AOT standalone files.
- What is wrong: a generated module defines its kernel at module level
  under the kernel's own name. Every other load of that name which Python,
  or a library that compiles a function of the module, looks up in the
  module gets the kernel in place of the builtin: in the host code and the
  device code that the compiler writes, in text that the user gives
  `hl.inline_triton`, in the helpers that the standalone CuTe export
  carries ahead of the kernel and in the dispatchers of the AOT standalone
  files, and in the functions of the Pallas launcher that the pure-JAX
  module carries at module level. (The launcher and the tensor-map helpers
  that a dependency-free Triton export inlines, and the launcher of the
  Pallas torch standalone, bind the builtins they read in their own
  scope.) A parameter of that name does the same to the loads inside the
  host function. Each kernel below runs under names that are no builtin's.
  Measured on a B200, on main at `20a27a1f3`:
  - In the process, CuTe. `@helion.kernel(autotune_effort="none",
    static_shapes=True) def max(x, y)` with `m, k = x.size()`,
    `k2, n = y.size()`,
    `out = torch.empty([m, n], dtype=x.dtype, device=x.device)`, in
    `for tile_m, tile_n in hl.tile([m, n])` the statements
    `acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)` and
    `out[tile_m, tile_n] = acc` around a `for tile_k in hl.tile(k)` with
    `acc = torch.addmm(acc, x[tile_m, tile_k], y[tile_k, tile_n])`, called
    on two 512 x 512 bfloat16 tensors, raises
    `AttributeError: 'int' object has no attribute 'size'` in its host
    function, whose launch grid is `min(..., max(1, _NUM_SM // 2))`; so it
    does named `min`. Named `type` it raises
    `TypeError: type() missing 1 required positional argument: 'y'` while
    CuTe DSL compiles the device function, named `range`
    `TypeError: range() takes 2 positional arguments but 3 were given`, and
    named `locals` `TypeError: locals() missing 2 required positional
    arguments: 'x' and 'y'`: the DSL's preprocessor writes loads of these
    names into the functions that it compiles. Under a plain name with a
    third parameter `max` or `min`, which nothing reads, and called with
    `3` for it, the kernel raises `TypeError: 'int' object is not callable`
    in the same grid expression.
  - In the process, Triton. `def float(x)` with `m, n = x.size()`,
    `out = torch.empty([m], dtype=x.dtype, device=x.device)` and, in
    `for tile_m in hl.tile(m)`, the statements
    `acc = hl.full([tile_m], -math.inf, dtype=x.dtype)` and
    `out[tile_m] = acc` around a `for tile_n in hl.tile(n)` with
    `acc = torch.maximum(acc, x[tile_m, tile_n].amax(-1))`, raises
    `CompilationError: AttributeError("'constexpr' object has no attribute
    'size'")` (under CuTe `AttributeError: 'str' object has no attribute
    'size'`): the device code writes the identity as `float('-inf')`.
    `def getattr(x)` with `out = torch.empty_like(x)` and, in
    `for tile in hl.tile(x.size(0))`, `value = x[tile]` and
    `out[tile] = hl.inline_triton("{0}.to(getattr({0}, 'dtype'))", [value],
    value)` raises `CompilationError: TypeError('getattr() takes 1
    positional argument but 2 were given')`. A kernel named `min` whose
    `hl.grid(lo, hi)` has bounds loaded from tensors under
    `pid_type="persistent_blocked"` (the device code clips a worker's first
    program id with `min`), and one named `len` that returns two values
    from `hl.inline_triton` (the device code checks their count with
    `len`), raise `CompilationError` as well.
  - Exported. The standalone CuTe export of `def zip(x, y)` that stores
    `x[tile] + y[tile]`, run in an interpreter without helion, fails with
    `TypeError: zip() got an unexpected keyword argument 'strict'` in
    `_standalone_validate_args`. The AOT standalone file of the kernel
    named `tuple` with a static dispatch key fails in its dispatcher
    (`TypeError: missing a required argument: 'y'`), and the structural
    writer's file of the kernel named `int` raises
    `ValueError: AOT key returned an invalid config index`.
  - Under the Pallas interpreter (on the CPU of an MI350 host). The
    pure-JAX module of the add kernel named `len`, `set`, `enumerate` or
    `sorted` fails with `ValueError: zip() argument 2 is shorter than
    argument 1`: the launcher functions it carries at module level
    (`_pallas_prepare_args`, `_pallas_tensor_pos_map`) call the kernel's
    own entry in place of the builtin.
- Since: on `main` when the entry was added.
- Why deferred: the fix gives each such load the builtin again, which takes
  a pass over every generated module that follows Python's scoping, the
  parameters of its functions included, and, for the functions that a
  library compiles, what that library takes for a builtin: CuTe DSL
  resolves eleven builtins by their names and writes four of them into the
  functions itself; Triton refuses an alias and an import, takes some
  builtins as the attribute of a module, and takes `isinstance`, `getattr`
  and `hasattr` by their names or through a module that `triton.language`
  reaches (`tl.core.builtins.getattr`, which compiles in the kernel named
  `getattr` above). The pass has to run in `to_code`, in both exporters
  and in both AOT writers, with a table per backend. It is a change of its
  own, of about two thousand lines with its tests, in which five rounds of
  review each found further cases.
- Pinned by: none.

## kernel-named-like-a-triton-import-breaks-its-device-code

- Area: the Triton backend's generated module of a kernel whose own name is
  one of the modules that its device code reads under the names of
  `TritonBackend.library_imports` (`tl_math`, `libdevice`, `tl`, `triton`,
  `triton_helpers`, `helion_triton_helpers`, ...).
- What is wrong: the module imports the module and then defines the host
  function under the kernel's name (`def tl_math(x, *, _launcher=...)`),
  which replaces the import. When Triton compiles the device function
  (`_helion_tl_math`), its `tl_math.sin(...)` resolves to the host
  function, and the call raises `RuntimeError: Unsupported function
  referenced: <function tl_math at ...>`. `assert_no_conflicts`
  (`helion/_compiler/output_header.py`) checks the kernel's parameters and
  the globals it reads, not its own name. Kernels of one statement,
  `out[tile] = torch.sin(x[tile])` (or `torch.exp(x[tile])`) in
  `for tile in hl.tile(x.size())` with `out = torch.empty_like(x)`,
  `autotune_effort="none"`, on a 64-element float32 tensor, measured on
  MI350 (ROCm 7.0.2, triton-rocm 3.9.0) at the commit that added this
  entry: the one named `tl_math` raises it for sin, with and without
  `fast_math` (`tl_math.sin`), and the one named `libdevice` for exp
  without `fast_math` (`libdevice.exp` on ROCm); the same kernels run exp,
  sigmoid and a division otherwise, with and without `fast_math`, and
  kernels of other names run all of them. On origin/main 5be9e494f these
  two fail the same way, and so do the kernel named `tl_math` for a
  `fast_math` exp (`tl_math.exp`) and the kernels named `fast_expf` and
  `fast_dividef` for a `fast_math` sigmoid, and `fast_dividef` for a
  `fast_math` division, which run at the commit that added this entry: the
  libdevice functions that the backend imports by name are called under
  another name where the kernel's host or device function takes theirs
  (`libdevice_import` in `helion/_compiler/inductor_lowering.py`,
  `_fast_expf_function` in `helion/_compiler/triton/overrides.py`). These
  runs were in processes without Inductor's own `use_fast_math`: with
  `TORCHINDUCTOR_USE_FAST_MATH=1`, origin/main lowers the exp of a kernel
  without `fast_math` to `tl_math.exp`, which the kernel named `libdevice`
  runs, and that commit gives such a kernel the code of a default process,
  `libdevice.exp`, which it fails (measured on MI350 on both).
- Since: on `main` when the entry was added.
- Why deferred: the device code reads these modules in the text that the
  lowerings write, Inductor's `TritonOverrides` included (`tl_math.sin`,
  `libdevice.exp`, `triton_helpers.maximum`), so a fix either rewrites
  every such reference to an alias in every generated module, the exports
  and the AOT writers, or gives the host function a name that no kernel
  can take in everything that looks it up by the kernel's name:
  `BoundKernel` (`getattr(module, self.kernel.name)`), the precompile
  workers (`fn_spec.function_name`), the exports and the AOT writers. That
  is the rework that generated-kernel-name-can-shadow-a-backend-helper and
  kernel-named-like-a-builtin-breaks-its-generated-code describe for the
  device function's name and for builtins. Refusing such a name would
  refuse kernels that never read the module: the kernel named `tl_math`
  runs its exp, sigmoid and division.
- Pinned by: none.

## triton-interpreter-runs-no-exact-libdevice-lowering

- Area: the Triton backend under Triton's interpreter (`TRITON_INTERPRET=1`,
  CPU tensors): every lowering that calls a function of
  `triton.language.extra.libdevice`, Inductor's exact forms among them.
- What is wrong: the interpreter has no libdevice functions; their stubs
  return None, and the kernel raises `InterpreterError` ("cannot convert
  None of type <class 'NoneType'> to tensor"). Kernels of one statement,
  `out[tile] = torch.exp(x[tile])` (or `torch.exp2`, `torch.erf`) in
  `for tile in hl.tile(x.size())` with `out = torch.empty_like(x)`,
  `autotune_effort="none"`, on 64 float32 or float64 values: on
  origin/main 5be9e494f the exp without `fast_math` (`libdevice.exp`), the
  exp2 with and without it (`libdevice.exp2`) and the erf (`libdevice.erf`)
  raise it, and the `fast_math` exp (`tl_math.exp`) runs. In a process with
  `TORCHINDUCTOR_USE_FAST_MATH=1` origin/main lowers the exp of a kernel
  without `fast_math` to `tl_math.exp` too, which runs. At the commit that
  added this entry the `fast_math` exp (its `fast_expf` wrapper takes
  `tl.exp` under the interpreter) and the `fast_math` exp2 (`tl.exp2`) run,
  and a kernel without `fast_math` gets the exact forms in every process:
  its exp, exp2 and erf raise it, with `TORCHINDUCTOR_USE_FAST_MATH=1` as
  without it (measured on the CPU of an MI350 host, triton-rocm 3.9.0).
- Since: on `main` when the entry was added.
- Why deferred: the device code calls libdevice in the text that the
  lowerings write, Inductor's `TritonOverrides` included (`libdevice.exp`,
  `libdevice.exp2`, `libdevice.erf`, ...), so a fix either gives the
  interpreter an implementation of each libdevice function that Helion
  lowers to (in Triton's interpreter, or patched in by Helion's launcher
  under `TRITON_INTERPRET=1`), or routes each such call through a module
  wrapper with an interpreter branch, as the `fast_math` exp's
  `fast_expf` wrapper does, for every libdevice function and dtype.
- Pinned by: none.

## cute-lane-fold-carries-across-lanes

- Area: CuTe backend, the cross-lane reduction fold
  (`fold_lane_reductions`) on lane bodies without an `if` of their own, at
  configs with several packets a thread along a reduced axis.
- What is wrong: the fold splits a lane loop into one lane loop per
  reduction, and a per-lane statement whose value a later per-lane
  statement of the body leaves for the next lane runs in a lane loop that
  hands it the value from before the loop instead. For names the fold
  refuses that. For an element of a register cache it keeps the lane
  body's order only where the body has one reduction, every statement
  before it per lane and none after it (the trailing loop's store then runs
  in the reduction's lane loop); elsewhere it does not. Here the first
  reduction's lane loop reads the element that a statement after that
  reduction stores:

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

  The lanes add 5 and 0 into `red`, 5; the folded code adds 5 and 10, 15
  (`red2` is right). The same holds, with one reduction too, when the read
  goes through another name than the store, one that holds the same
  registers (`alias = cache`, a view such as `cache[None]`, or one a call
  returns).
  Measured with an interpreter of the pass's input and output (one thread)
  on `main` at db6889215, and the same with "[cutedsl] Pack NCHW flat
  tiles, channel operands, bool bytes and jammed stores". A lane body with
  an `if` of its own refuses all of these.
- Since: on `main` (db6889215) when this entry was added.
- Why deferred: deciding which element a read and a later store reach, in
  which of the split lane loops, and which names hold the same registers
  (views, calls, subscripts of runtime indices), needs an element-level
  flow and alias analysis of the lane body that the fold's guard does not
  have: a redesign of the guard. A per-cache refusal would refuse folds
  that are right today, such as a cache each lane fills before it reads
  it.
- Pinned by: none.

## supervisor-cleanup-walks-all-of-proc

- Area: `scripts/process_supervisor.py` on Linux: the cleanup of a stopped
  command in `scripts/run_tests.py` and `scripts/autoreview.py`.
- What is wrong: `_reap_children` finds the supervisor's children by reading
  `/proc/<pid>/stat` of every process on the host, in every pass of a loop
  that sleeps 10 ms (a kernel without `/proc/<pid>/task/<tid>/children`
  leaves it no shorter list). A child's grace starts when a walk first lists
  it and its KILL waits for the walk after its deadline, so slow walks spend
  the budget the cleanup is given in seconds (2.0 s of TERM grace a child,
  5.0 s for the cleanup, 0.5 s more to reap, 6.0 s in the parent): a command
  that ignores TERM over a child that ignores it too takes both graces and
  about five walks. Reproducer on any host: slow each walk in the supervisor
  process, here through the `replace_supervisor` fixture of
  `test/test_autoreview.py`,

  ```python
  replace_supervisor("""
  import time
  from pathlib import Path
  walk = Path.iterdir
  def slow(self):
      time.sleep(1.5)
      return walk(self)
  Path.iterdir = slow
  """)
  ```

  and cancel `run_subprocess` on a command that ignores TERM once its
  worker, which ignores TERM too, runs in the command's group or detached
  (the two TERM-ignoring cases of
  `test_cancellation_gives_descendants_term_grace`, with these lines in
  place of that test's clock and without its `finish_proc` limit; a try that
  does not reproduce ends `[term grace] cancelled`, and the check stops
  there, because without that clock nothing writes the signal log the test
  reads next). Where the cancellation should be confirmed it ends
  `supervisor cleanup exceeded its deadline; forcibly stopped its group,
  detached-child cleanup is unconfirmed` (the parent's limit) or `supervisor
  cleanup failed; detached-child cleanup is unconfirmed` (the supervisor's):
  on a quiet host (load 42 to 112 on 144 CPUs) in 12 of 12 cases at 1.5 s a
  walk, 6 of 6 at 1.0 s, 3 of 6 at 0.5 s and 1 of 12 at 0.25 s.
  `run_tests.py` answers these errors by keeping its GPU claim. Without the
  slowing, on a host with 3,246 to 3,452 processes one walk took 175 to
  238 ms, the loop made 4 to 6 passes a second and was bound by the CPU; at
  a load of 198 to 294 and niceness 19 the four cases of that test, then on
  a real clock, failed in 6 of 20 runs (8 cases: six times the parent's
  error, twice the supervisor's). The errors were seen again on 2026-11-29,
  under memory pressure.
- Since: on `main` when the entry was added.
- Why deferred: the walk is how the loop learns which children exist, so
  making it rare is a redesign of the cleanup, not a local correction: the
  loop has to keep the children it knows between walks, signal them from
  that list at their deadlines, walk only to discover adopted ones and take
  its end from `waitpid`. That changes when signals are sent and children
  reaped in the cleanup of every test lane and every review, which work
  today, and judging it takes measurements on loaded hosts with thousands
  of processes. It is also a change to the workflow's own tools, which
  `AGENTS.md` leaves to the user (When a tool or these instructions are
  wrong).
- Pinned by: no test holds the budget under slow walks. Two run the real
  loop on a real clock.
  `test_runner_retires_children_before_successor_and_claim_release` in
  `test/test_agent_scripts.py` (a child that ignores TERM, one grace, then
  the claim's release) fails on a slow enough host with these two errors
  (with each walk slowed by 1.5 s in two of its four modes, by 3.0 s in all
  four). The no-abort cases of
  `test_completion_or_abort_terminates_reviewer_descendants` in
  `test/test_autoreview.py` hold a command and the cleanup after it inside
  the command's limit (`timeout=5`; once the supervisor's exit is seen,
  `finish_proc` skips its 6 s wait) and fail first on that limit, `timed
  out after 5s` (any cleanup error follows after `; `): the detached case
  at 3.0 s a walk.
  `test_cancellation_gives_descendants_term_grace` runs real processes under
  a supervisor whose clock the test owns, and
  `test_cleanup_drains_late_adopted_generations` pins the grace arithmetic
  on a simulated one.

## cute-tcgen05-allocation-after-relinquish

- Area: the CuTe backend's plain tcgen05 matmul path
  (`cute_mma._emit_mma_pipeline`), for kernels whose CTA allocates TMEM
  more than once: products in two K loops under a flat config, or one
  product in a loop the CTA runs again. One form of the second kind left
  the plain path when the grouped proof stopped admitting a product in a
  loop: a host worklist (a root over the records of a table) with one mask
  for its load and its store, whose product a loop of the root runs,
  renders without tcgen05 under its plain block sizes ([128, 64, 64]).
- What is wrong: a CTA on the plain path allocates TMEM
  (`TmemAllocator.allocate`) once for each product loop it runs, so these
  kernels allocate more than once. Two plain products in two K loops over
  one registered block,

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

  and one product inside `while i < count[0]:` (a counter on the device)
  or `for _ in range(reps):`, which holds its allocation in the loop's
  body. Three effects:
  - An allocation after the permit is given up. On the TMA pipeline path
    (the merged pipeline init, `tcgen05_relinquish_permit_early`) the
    CTA gives up the TMEM allocation permit
    (`relinquish_alloc_permit`, PTX `tcgen05.relinquish_alloc_permit`)
    right after each allocation, and the DSL forbids a later one
    (`Tcgen05RelinquishAllocPermitOp`: "it is illegal for a CTA to
    perform `tcgen05.alloc` after any of its constituent threads execute
    `tcgen05.relinquish_alloc_permit`"). The two products render
    allocate, relinquish, allocate, relinquish under a flat config
    ([128, 32] x [32, 16] bf16: the default [64, 16, 16], and [64, 16, 32]
    and [128, 16, 32]), and the loop's body holds allocate, relinquish.
    With operands the TMA path does not take (scalar producers) the
    permit is given up only after both allocations: allocate, allocate,
    relinquish, relinquish.
  - Hangs with two allocations in one CTA, whether or not the permit is
    kept. On a GB300, each launch in a process of its own under a time
    limit:
    - K=32 (TMA path, the permit given up after each allocation), the
      two products under [128, 128, 16]: right on 128 CTAs ([2048, 32] x
      [32, 1024]), fewer than the 152 SMs; no return within 60 s on 1024
      CTAs ([4096, 32] x [32, 4096]) or on 8192 ([16384, 32] x
      [32, 8192]). One product on the 8192 CTAs: right. The three flat
      configs at [128, 32] x [32, 16] above: right.
    - K=36 (72-byte rows: scalar producers, the permit kept until both
      allocations), the same products and config: no return within 30 s
      on 128 CTAs or on 1024; not run on 8192. One product on 128 CTAs:
      right.
    Neither cause is established. For K=32 the renders suggest one
    (inferred, not shown by a run): each allocation asks 256 columns (a
    128 x 128 fp32 accumulator in two stages), 512 a CTA, which is all
    of an SM's TMEM, and a CTA of 192 threads and 65,672 bytes of static
    shared memory leaves room for up to 3 CTAs an SM by shared memory
    (228 KiB an SM, 1 KiB reserved a CTA; registers not counted). Two
    CTAs on one SM that each hold their first 256 columns fill the 512,
    and each then waits for its second 256. That fits right on 128 CTAs
    and no return on 1024 and 8192; no run forced one CTA an SM. For K=36
    the same count (256 an allocation, 32,856 bytes of shared memory, up
    to 6 CTAs an SM) gives no reason for a hang on 128 CTAs when each CTA
    has an SM of its own; that cause is unknown.
  - Wrong values when a product runs twice. One product inside the
    `while` above, under [128, 128, 64] (K=64): with `count[0]` 2,
    values off by up to 160 on 128 CTAs and on 1024; with `count[0]` 1,
    exact. The second pass allocates after the permit was given up (the
    first effect), but no run tells that apart from other state the pass
    reuses, so the cause is unknown.
- Since: on `main` when the entry was added.
- Why deferred: a fix that stops all three effects gives each CTA one
  TMEM allocation, shared by its products and by every pass of a loop,
  or declines a second allocation. One shared allocation is a design of
  the TMEM lifecycle: its size has to cover every product the CTA runs,
  each product's accumulator needs a place in it, and the allocation,
  the release of the permit, the teardown and the epilogue's free are
  emitted for every tcgen05 kernel by shared code, so it changes the
  generated code of kernels that run today. Declining a second
  allocation was built as a refusal, and each look at it found more
  that it had to read: which loop's graph decides that an allocation
  runs again, where the allocation is emitted (around the K loop, not at
  the product, when the product sits in a branch inside the loop), and
  which conditions count as differing between the threads of a CTA.
  Each of those changes which programs compile, and the kernels it
  refuses compile at no tcgen05 config.
- Pinned by: `test_tmem_allocations_after_the_permit_is_given_up` in
  `test/test_cute_role_local_renders.py` (the render order of both
  shapes).

## cute-segmented-matmul-clamps-wide-offsets

- Area: the CuTe backend's segmented-matmul normalization
  (`segmented_matmul.normalize_segmented_matmuls`, which runs under
  `cute_segmented_matmul_tiling=True` alone; the setting is off by
  default): a kernel of one of its two source shapes whose offsets are
  wider than its row indices, int64 offsets under the default 32-bit index
  type, and hold a start below zero whose low 32 bits are a row. Every CuTe
  config of such a kernel compiles the rewritten host function, the generic
  lowering and the device worklist alike.
- What is wrong: the source adds a group's start to the indices of its row
  tile, in the indices' type, so a 64-bit start meets 32-bit row indices as
  its low 32 bits.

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

  The normalization replaces the tile loop of a group by masked rows of the
  whole matrix and drops the rows in front of row 0 by clamps of the start
  and of the extent, which it writes in the offsets' type, before either
  meets a row index (`torch.clamp_min(start, 0)`, and
  `torch.clamp_min(torch.clamp_min(count, 0) + torch.clamp_max(start, 0), 0)`
  for the extent). A start that is negative in 64 bits and a row of `a` in
  32 loses its rows there. With the int64 offsets
  `[-2**32, -2**32 + 1, -2**32 + 1, -2**32 + 1, -2**32 + 1]` the first
  group has one row, row 0 by the source, and reference mode stores it. The
  rewritten function clamps the extent to `max(1 - 2**32, 0)`, no row: run
  in reference mode on a CPU it stores none, and the device worklist's
  table, which reads the rewritten clamps as its source, holds none. A
  start beyond the row indices' type that is not negative keeps its rows,
  since the rewritten function narrows it behind the clamp as the source
  narrows it (`2**32 + 5` is row 5 in both), and for offsets inside the row
  indices' type the two name the same rows.
- Since: on `main` when this entry was added.
- Why deferred: narrowing in front of the clamps is no change of the
  normalization alone. The device worklist proves its layout by matching
  the two clamps on the offsets' loads
  (`cute_mma._rank3_rhs_packed_offsets_lhs_info`), so with a cast between a
  load and its clamp the kernel has no grouped plan (tried: the worklist
  config of the kernel above is then refused as that of a kernel without a
  tcgen05 plan). A fix reaches that proof, the order in which the
  worklist's prologue narrows and clamps
  (`_emit_tcgen05_device_segments_setup` reads a source that writes its own
  clamps in the layout's type, and has to go on doing so), the rewrite of
  the row statements' scalars and the other readers of the clamped start,
  and it changes the generated code of every kernel that the normalization
  rewrites with int64 offsets under 32-bit row indices.
- Pinned by: `test_rewrite_clamps_a_wide_start_that_the_source_narrows`
  (the source and the rewritten function in reference mode on a CPU, side
  by side) and
  `test_emitted_device_metadata_preserves_clipped_signed_ranges` (the
  worklist's table for the rewritten clamps), both in
  `test/test_cute_shared_rhs_grouped.py`.

## index-type-chosen-from-element-count

- Area: the index type of a kernel and the address arithmetic the lowerings
  write in it; measured on CuTe and on Triton. Two mechanisms. The automatic
  type (no `index_dtype` given) is chosen from the element counts of the
  arguments: `_tensor_index_class` in `helion/runtime/kernel.py` counts a
  tensor's elements, and both the bind's choice (`_resolve_index_widths`) and
  the binding key of a kernel without static shapes
  (`_dynamic_tensor_width_key`) ask it. Reached by a tensor argument that is a
  view of few elements spaced far apart in a large storage, and by a kernel
  that allocates a tensor of more elements than any argument has. The other
  mechanism is CuTe's alone: under `index_dtype=torch.uint32` an offset of
  2**31 or more is added to a tensor's pointer as a negative number.
  The ordinary CuTe exchange for compressed split panels widens its scalar
  tensor addresses before multiplying by the physical strides. It verifies
  the input and output layouts at launch and declines synthetic K lane folds.
  A separate CuTe bind does not reach the gap: a bind every grouped
  schedule of which is refused for what is known against its output, whose
  default is the generic lowering where it was a worklist. Its kernels
  state the limit (`cute_mma.launch_index_reach`), and a launch with a
  tensor whose last element lies past it is refused
  (`launcher._validate_index_reach`).
- What is wrong: a view with few elements whose last element lies past
  2**31 - 1 elements from its first gets 32-bit indices, because the index
  type is chosen from the element count, and the generated code multiplies an
  index by the view's stride in that type.

  ```python
  def add_one(x, out):
      for tile in hl.tile(x.size(0)):
          out[tile] = x[tile] + 1
      return out

  base = torch.zeros(2100 * 2**20, dtype=torch.int8)
  x = base[:: 2**20]  # 2,100 elements; the last at offset 2,200,961,024
  out = torch.zeros(2100, dtype=torch.int8)
  ```

  Bound on `(x, out)`, the kernel takes int32 indices
  (`_tensor_index_class(x, 2**31 - 1)` is 0). Measured on a CPU, no device:
  - CuTe, with and without static shapes: the code loads
    `(x.iterator + cutlass.Int32(indices_0) * cutlass.Int32(x.layout.stride[0]))`.
    Run for every thread by `helion._testing.cute_thread_simulator`, the
    product overflows and an element outside the tensor's storage is
    addressed.
  - Triton without static shapes: the code is
    `tl.load(x + indices_0 * x_stride_0, mask_0, other=0)`. Run by Triton's
    CPU interpreter (`helion._testing.triton_codegen.interpret_triton_kernel`),
    the process ends in a segmentation fault.
  - Triton with static shapes: the kernel is refused when its code is
    generated, with `IndexOffsetOutOfRangeForInt32` ("Use
    @helion.kernel(index_dtype=torch.int64) to enable larger offsets"). That
    refusal (`SubscriptIndexing._needs_int64` in `compute_per_dim_indexing`,
    `helion/_compiler/indexing_strategy.py`) is the one answer `main` has. It
    needs the storage length the tensor's sizes and strides require as a
    concrete integer: the bind above over real tensors without static shapes,
    whose storage length stays symbolic, is not refused. CuTe's lowerings do
    not go through it: each writes its own strided offset.

  Two controls compute `x + 1` on both backends: the same view spaced 2**19
  apart (its last element at offset 1,100,480,512), without static shapes,
  and the contiguous copy of the view. So does the far view itself under
  `index_dtype=torch.int64`, without static shapes.

  The same choice misses a tensor that the kernel allocates: the type is
  chosen from the arguments (`_resolve_index_widths(settings, args)`), before
  the kernel's own tensors exist.

  ```python
  def outer_add(x, y):
      out = torch.empty([x.size(0), y.size(0)], dtype=x.dtype, device=x.device)
      for tile_i, tile_j in hl.tile(out.size()):
          out[tile_i, tile_j] = x[tile_i][:, None] + y[tile_j][None, :]
      return out
  ```

  Bound on two int8 vectors of 2**16 elements, the kernel takes int32
  indices; its output has 2**32 elements, the last row 4,294,901,760 elements
  from the first. Read from the bind and its code on a CPU, not run (the
  kernel writes 2**32 elements): CuTe, with and without static shapes, stores
  through
  `(out.iterator + cutlass.Int32(indices_0) * cutlass.Int32(out.layout.stride[0]) + ...)`,
  and Triton without static shapes through
  `tl.store(out + (indices_0[:, None] * out_stride_0 + ...), ...)`. Triton
  with static shapes refuses the kernel with `IndexOffsetOutOfRangeForInt32`,
  as above.

  The second mechanism is not the choice's, and no change of the choice
  reaches it. Under `index_dtype=torch.uint32` a kernel takes tensors of up
  to 2**32 - 1 elements (`_resolve_index_widths` compares an argument's
  element count with the type's maximum), and CuTe extends a uint32 offset to
  the address as a signed number. For `add_one` on the view above, whose last
  offset is within the range of uint32, the code loads
  `(x.iterator + cutlass.Uint32(indices_0) * cutlass.Uint32(x.layout.stride[0]))`.
  Compiled for sm_103a without a device (over a view with a step of 3), its
  PTX has `mul.lo.s32`, `cvt.s64.s32` and `add.s64` for that address, the
  instructions it has under int32: an offset of 2**31 or more lands before
  the tensor. Read from the PTX; not observed on a device.
  `helion._testing.cute_thread_simulator` takes the offset as the unsigned
  number and computes `x + 1`, so it does not show it. Triton's code without
  static shapes is `tl.load(x + indices_0 * x_stride_0, mask_0, other=0)`;
  how its compiler extends the offset was not measured.
- Since: on `main` when the entry was added.
- Why deferred: the second of the three meanings of too large in
  `AGENTS.md` (Fix What You Find) for the far view and for the unsigned
  offset, and the first for the tensor that the kernel allocates.

  The far view. Each way to close its two holes (CuTe; Triton without
  static shapes) alters the generated code, the results or the timing of
  programs that work today, in code that the change which added this entry
  does not touch (`helion/runtime/kernel.py`,
  `helion/_compiler/indexing_strategy.py` and the address arithmetic of the
  backends), and is judged by a measurement of its own on devices, for one
  the cost of a 64-bit multiply in every address under both backends:
  - Choosing the type from the offset of the last element is a change of
    `_tensor_index_class`, which serves the choice
    (`_resolve_index_widths`), the key (`_dynamic_tensor_width_key`) and
    the standalone AOT files (they link it by source). It turns the refusal
    that Triton's kernels with static shapes get today into a 64-bit
    kernel, and it changes the code of the program that pins the refusal:
    with tensor descriptors that program keeps 32-bit indices and widens
    the one product (`tl.cast(indices_0[:, None], tl.int64) * 536870912`).
  - Widening the product in generated code makes every address of every
    kernel without static shapes a 64-bit multiply, on both backends; its
    cost is measured on devices.
  - Checking the span on the host at each call is new work on the call path
    of every such kernel.
  - A refusal for CuTe alone is a new check at the CuTe bind, since its
    lowerings write their offsets in many places: a bind that succeeds today
    would raise.

  The tensor that the kernel allocates: the first meaning, a change of the
  order in which a bind is made and not a local correction. The tensor has
  no size when the type is chosen: `BoundKernel.__init__` calls
  `_resolve_index_widths` on the arguments and builds its
  `CompileEnvironment` with the result before it traces the kernel's host
  code, so the choice, or a refusal, would have to follow that trace, on
  every backend.

  The unsigned offset: the second meaning again, in CuTe's emitters. An
  address offset is cast to the index type in at least eight places of five
  modules under `helion/_compiler/cute/`, among them
  `_cute_scalar_pointer_expr` in `emitters/memory_access.py`,
  `LanePacketEmitter.base_pointer` in `emitters/lane_packets.py`,
  `_cute_flat_gather_sink_pointer` in `memory_ops.py`,
  `_codegen_cute_store_tcgen05_tile` in `tcgen05/store_epilogue.py`, and
  `_tcgen05_rank3_rhs_group_tma_setup` and
  `_rank3_rhs_safe_group_scalar_rewrite_plan` in `cute_mma.py`; the
  backend's other emitters write address templates of their own. Extending
  the offset as an unsigned number changes the code of CuTe kernels under
  uint32 indices, which are right today wherever no offset reaches 2**31.
  A limit of 2**31 - 1 for uint32 at the bind refuses kernels that bind
  today, on every backend. Judging either takes a tensor of 2**31 elements
  or more on a device.
- Pinned by: Triton's refusal under static shapes, in
  `test/test_tensor_descriptor_codegen.py::test_descriptor_fallback_widens_before_multiplying_a_large_stride`
  (a meta tensor of 512 elements with a row stride of 2**29); no test holds
  the overflow, the kernel's own tensor or the unsigned offset.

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
- What is wrong: the kernel is planned as a worklist and its worklist
  configs do not compile: none of them or, where the condition that fails
  is the config's (it names the shift or full coverage, or its tile
  takes the counts past the bound), none that it fails for. The planner's
  facts say that the schedule takes the kernel. The schedule's rewrite
  replaces the statements of the row index and of the row mask, and for
  these kernels the lowering writes a cast ahead of each that the rewrite
  does not take: of offsets or split sizes, `cutlass.Int64` under uint64
  row indices and, where a condition of that cast fails, under int64
  ones, and `cutlass.Uint32` under uint32 ones; and for a host worklist
  any cast, the `cutlass.Int32` of an int64 table included. Where the
  condition that fails is the kernel's own (its types, its store; but
  for a store into the storage of its worklist's records, for which no
  worklist is planned), the
  kernel's compiler seeds are worklists and, where a worklist
  is the default, so is its default config, and none of them compiles. The
  rewrite refuses each that reaches it (`BackendUnsupported`:
  "tcgen05_grouped_mode='worklist_nm' requires the generated N,M-oriented
  worklist tcgen05 schedule; segment scalar scaffold replacement failed").
  A one-CTA config of a kernel that stores into an argument does not reach
  it: the check of that config's packed B TensorMap refuses it first
  (`BackendUnsupported`: "one-CTA device worklists require an immutable
  full-allocation packed B TensorMap: contiguous signed-Int32-sized input,
  a pure contraction into a fresh output, and dynamic D tail masking").
  The default does not compile, and a
  search starts from seeds that fail. (A host worklist is seeded on the
  CuTe DSL release that the runtime-N instruction is validated for; on
  another release it has no worklist seed and no worklist default.)

  The kernels of `test/test_cute_grouped_index_width.py`, bound for a
  GB300:
  - `_offsets` and `_split_sizes` under unsigned row indices over each
    pair of types, and `_host` and `_host_one_mask` over each pair of
    unlike types (20 binds): the default of each and each of its seeds
    raise the refusal (119 seeds a bind of the offsets kernel, 55 of the
    split sizes kernel, 5 of each host worklist);
  - under int64 row indices over int32 offsets, a kernel for a condition
    that fails. `_offsets_into` stores into an argument and
    `_offsets_in_place` into a tensor of its own that the product also
    loads: the default of each is a worklist and raises the rewrite's
    refusal, and so does each of its seeds (17 and 17 of them) but 6
    of the 17 of `_offsets_into`, its one-CTA seeds, which the
    TensorMap check refuses first. `_offsets_over_its_layout` stores
    into the memory that it has copied its offsets into: no worklist
    is planned for a kernel that writes the storage of its worklist's
    records, and its default, which has no seed, renders without one.
    `_offsets` under a config that names the shift
    (`grouped_d_shift_config` of `helion/_testing/cute_grouped_gemm.py`)
    is refused, and compiles under the same config without the shift.
    The example `grouped_gemm_jagged`, bound for a B200, is refused
    under a config that names full coverage, either mode, and renders
    it under int32 row indices. No bind was made whose counts exceed
    the bound under a config's tile (a contiguous bfloat16 source of
    2**31 rows takes 4 GiB a column): the default of `_offsets` keeps
    the refusal where `_worklist_counts_fit_int32` is made to answer
    no, and the helper asked by itself says yes for 2**31 - 224 rows
    under a row tile of 224 and no under one of 256.

  A plain config that a caller names (block sizes, no worklist) renders the
  generic lowering for the kernels of the 20 binds, but for one: a host
  worklist with one mask for its load and its store (`_host_one_mask`
  there) is a tcgen05 pipeline under plain block sizes as well, without a
  worklist config, through the same rewrite. Such a tile is refused over a
  table of another type than the row indices, whichever the two types are
  ("statements beside a collective matmul read per-element tile
  coordinates ..."); where it is the kernel's default, for a table that
  gets no worklist seed, the default does not compile, as on `main` when
  the entry was added.
- Since: on `main` when the entry was added.
- Why deferred: the third of the three meanings of too large in
  `AGENTS.md` (Fix What You Find): a project of its own, far larger than
  the change that added this entry. That change states the rule
  (`worklist_schedule_reads_layout`) and takes the one cast whose kernels
  stay out of the gaps below, of an int32 device layout under int64 row
  indices under its four conditions. Nothing declines a kernel of this
  entry, and the rewrite is not taught the other casts
  (`_owned_scalar_statement_expr_rewrite_plan`, which
  `plan_tcgen05_pipeline` calls with its `cast_then_expr_nodes` and the
  name of the one cast it may take). What is deferred is those casts. The
  list below says, pair by pair, what the kernels of a cast would compile
  into, and two kinds of item hold a cast. One is a defect that no entry
  of this file has under a heading of its own: the prologue's assertion
  under unsigned row indices, the worklist that loads what it has stored,
  the int32 counts of the scheduler, and the two things of the list's
  last item. By the same section a defect that a change "makes worse
  (more programs or configs reach it, or more of its results are wrong)
  is never deferred", so the change that takes such a cast cures what its
  kernels then reach, in other code and judged on a device. The other is
  a bind that compiles today and would change (the plain tile of the
  one-mask form). A gap that this file lists under a heading of its own
  does not hold a cast: the worklist configs of these kernels do not
  compile today, a cast leaves the gap's code alone, and the section
  names that as the first of two cases that do not make a listed gap
  worse. The list names such gaps for the message of the change that
  takes the cast. A cast stays held as well where it is held to
  conditions under which a kernel reaches none of the listed gaps: a host
  worklist over a table of the other signed width than its row indices,
  or under uint64 row indices, whose root covers the rows of its records
  and which stores into a tensor of its own under a mask of its own
  (`_host` of `test/test_cute_grouped_index_width.py` is one). The list's
  last item says what such a cast has to change besides the rewrite and
  its conditions.

  A decline is no part of this deferral where the condition that fails is
  the kernel's own (its types, its store): none of such a kernel's
  worklist configs compiles today, its default among them where that is a
  worklist. Declined (no worklist planned), the kernel's default would be
  the generic lowering, which follows a layout out of the tensors for a
  negative start (`index-tensor-out-of-bounds`) and, under 32-bit row
  indices, addresses a tensor past their reach
  (`index-type-chosen-from-element-count`). Today a plain config that a
  caller names or a search samples has those accesses. Both gaps are
  listed, a decline leaves the code of both alone, and the configs that
  it changes do not compile today: by that first case a decline does not
  make them worse. Planning no worklist is the whole decline for the
  kernels over offsets or split sizes and for a host worklist whose store
  has a mask of its own: their plain configs render the generic lowering
  today, and a kernel that is planned no worklist has a default without
  one (`_offsets_over_its_layout`). The one-mask form of a host worklist
  needs its plain tile left to the generic lowering as well, over a table
  of another type than the row indices: that tile is a tcgen05 pipeline
  through the same rewrite without a worklist config, and is refused (the
  list's item of the plain tile). Where the condition that fails is a
  config's (an int32 layout under int64 row indices with a config that
  names the shift or full coverage, or whose tile takes the counts past
  the bound), the kernel keeps its worklist wherever one of its worklist
  configs compiles today; its default is one of them where the default's
  tile keeps the counts within the bound. A decline would move those
  configs to the generic lowering, which under these 64-bit row indices
  reaches `index-tensor-out-of-bounds` alone, and that makes the gap
  worse. (Where every tile takes the counts past the bound, no worklist
  config compiles, and the kernel is as one whose own condition fails.)
  Neither change has been made or measured for this entry; each is for a
  commit of its own whose message names the gaps that its kernels reach:
  both under 32-bit row indices, `index-tensor-out-of-bounds` under 64-bit
  ones.

  With a pair's cast taken in the rewrite:
  - offsets or split sizes of int32 under signed 64-bit row indices, where
    a condition of their cast fails. A config that names
    `tcgen05_grouped_d_shift=True` reaches
    `grouped-d-shift-store-below-output` (it is stopped under this pair by
    this refusal alone and would compile). A worklist that stores into an
    output argument, or into a tensor of the kernel's own that the product
    also loads, would, for a call whose stored tensor lies in an operand's
    memory, load what it has stored: the work items of a worklist store
    while others still load. For an output argument the worklist's plan
    asks whether the bind proves it apart from the tensors that it
    loads, and where the bind does not, the launch carries an alias
    guard that refuses an output whose bytes overlap a loaded
    argument's (`_grouped_worklist_alias_plan`;
    test/test_cute_output_in_operand_memory.py). One tensor that the
    kernel both loads and stores, as `_offsets_in_place` does, has no
    such guard: the guard compares no argument with itself. The
    bind has that proof for an output argument
    (`tensors_have_proven_disjoint_storage` in
    `helion/_compiler/runtime_tensor_guards.py`, by the storage facts that
    `register_matmul_alias_specializations` in
    `helion/_compiler/cute/search_surface.py` puts into the key of a
    kernel with a matmul fact or with a store into an input's memory), and
    a worklist over a layout of the row indices' type compiles without
    it: `_offsets_into` and `_host_one_mask_into` of the test module,
    int32 under int32, each bound with an output of its own and with an
    output inside the weights' memory, have those facts in the bind's key,
    the proof says yes for the first output and, against the weights, no
    for the second, and the default of both binds is a worklist
    (rendered on a CPU; the second bind's guard was not read from a
    render of this module, and no such call was launched for this
    entry). The cast asks the proof, for a tensor that the kernel
    allocates (`_worklist_stores_own_tensor`), and asks it against the
    layout as well: the prologue of every CTA reads the offsets or split
    sizes, and a kernel can hold them in memory that it allocates and
    stores into. `_offsets_over_its_layout` of the test module does;
    the plan takes no worklist for such a kernel before the cast is
    asked, whatever the two types, and the test shows the cast's own
    answer with that line of the plan switched off (bound on a CPU; no
    such call was
    launched for this entry). A config that names full coverage has a
    prologue and a store of its own (`full_row_union_statements` and the
    full coverage plan of `plan_tcgen05_pipeline`), which no test renders
    or launches over an int32 layout under int64 row indices: the cast
    leaves such a config refused until one does. A worklist beyond the
    bound of its counts is the item of the scheduler's counts below;
  - offsets or split sizes under unsigned row indices, uint64 ones among
    them, still compile no worklist. The worklist's prologue is written for
    signed row indices (`_emit_tcgen05_device_segments_setup` in
    `helion/_compiler/cute/cute_mma.py` asserts
    `row_dtype in (torch.int32, torch.int64)`), so the refusal becomes an
    internal error until the prologue is written for unsigned ones. Under
    uint32 row indices, besides, an offset of 2**31 or more is added to a
    pointer as a negative number (`index-type-chosen-from-element-count`);
  - a host worklist of int32 or int64 under signed row indices of the other
    width, or under uint64 row indices, which the backend writes as
    `cutlass.Int64`: the lowering casts a record's fields to the type of
    the row indices, each in a statement of its own, and writes the rest as
    for a table of that type, so with its casts taken the kernel is the
    kernel over a table of the row indices' type, and it reaches whichever
    of three defects that kernel has on `main`. A root of one M tile
    computes rows of a record that the source leaves alone
    (`cute-segment-worklist-runs-every-row-of-a-record`). A store into an
    output argument is the first item's: the worklist's plan does not ask
    the proof that the bind has of the argument. A store under the load's
    mask writes zero into the rows between a record's rows to load and its
    extent (`cute-segment-worklist-zero-fills-unloaded-rows`);
  - a host worklist under uint32 row indices reaches that offset of 2**31
    or more (`index-type-chosen-from-element-count`), in the worklist's own
    store epilogue;
  - a worklist beyond what its scheduler counts would schedule other tiles
    than its groups have: over an int32 device layout under int64 row
    indices a config keeps the refusal by that cast's condition on the
    counts, which is asked for the config's own tile, and with the cast
    of a host table of the other signed width taken it would compile.
    The scheduler
    that the text creates (`StaticPersistentGroupTileScheduler` of the CuTe
    DSL, through `_tcgen05_group_search_scheduler_create_expr` in
    `helion/_compiler/cute/tcgen05/scheduler_pids.py`) rounds a group's
    rows and the columns up to its cluster tile, multiplies the two counts
    and adds the products of the groups up, each in int32: with a cluster
    tile of 224 rows, a group of 2**31 - 223 rows has a negative count of
    row tiles in that arithmetic (read from the scheduler's source; no such
    kernel was bound). Counting in 64 bits takes a scheduler of this
    repository's in place of the DSL's;
  - the plain tile of the one-mask form: taking its casts changes binds
    that compile today (without static shapes the same plain configs render
    the generic lowering, and would render a tcgen05 tile); and leaving the
    tile to the generic lowering under static shapes as well gives such a
    bind the default with the accesses above
    (`index-tensor-out-of-bounds`, `index-type-chosen-from-element-count`),
    a decline, of which the paragraph above speaks;
  - a cast of a host table for only the kernels that reach none of the
    items above. Every host worklist that it takes stores under a mask of
    its own, and such a worklist has two things on `main` over a table of
    the row indices' type, each in code of the worklist's own and each read
    in the generated code of `_host` over such a table (int32 under int32
    row indices, int64 under int64 ones); no call that shows either was
    launched for this entry. Under a config whose tiles read the table on
    the device (`_worklist_config()` of the test module), a record's rows
    to load are read at an address that is computed from the table's
    strides in `cutlass.Int32` under either type of row indices
    (`metadata_load_expr` in `_grouped_worklist_nm_valid_store_m_stmts`,
    `helion/_compiler/cute/tcgen05/scheduler_pids.py`), which a stride
    product of 2**31 or more does not fit. And under that config and the
    default alike the store selects 0.0 for the rows of a record at or
    beyond its rows to load (`cute.where(..., 0.0)` in
    `helion/_compiler/cute/tcgen05/store_epilogue.py`), where the source
    loads those rows as zeros and multiplies them by the weights: PyTorch
    computes NaN there for a weight that is not finite. Neither has an
    entry under a heading of its own (the second is not
    `cute-segment-worklist-zero-fills-unloaded-rows`, whose store has the
    load's mask). A cast makes more kernels reach both, so it has to cure
    both, in code that the worklists that compile today run. The same two
    defects prevent relaxing the
    whole-storage write check just for a disjoint scratch row. For four
    records followed by four scratch integers in one allocation,
    `scratch[w] = 0` cannot change any record. A bounded trial with a
    seven-stage N,M worklist computed all 256 rows when each group
    loaded and stored 64. On GB300, after setting the first load count
    to 48 and one weight to infinity, it stored zeros into 16 elements
    whose eager products were NaNs. With a row stride of 2**30 elements,
    the rendered load of field 2 for record 2 computes its 2**31
    offset as the record index times `cutlass.Int32(worklist.layout.stride[0])`.
    The generic default and the named worklist refusal for this allocation
    are covered by `test_a_side_write_disjoint_from_the_records_still_uses_the_generic_lowering`
    in `test/test_cute_role_local_renders.py`.

    A worklist over offsets or split sizes reaches
    neither: its statements give a group one extent for its loads and its
    stores (the `device_split_sizes` branch of
    `_grouped_worklist_nm_valid_store_m_stmts`), so it stores no row that
    it did not load, and its prologue reads the layout at an address that
    it computes in `cutlass.Int64` (`_emit_tcgen05_device_segments_setup`).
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

- Area: the CuTe tcgen05 segment-metadata worklist under
  `tcgen05_grouped_mode="worklist_nm"` (a grouped GEMM whose root runs one
  work item a record of a metadata table, rows `[group, start, rows to
  load, extent]`), for a kernel whose store has the load's mask and a
  record that loads fewer rows than its extent. Every config that names the
  worklist, the bind's default among them where the grouped heuristic
  promotes the worklist, whether the tiles' records are built on the host
  or the table is read on the device. Measured where the worklist's
  destination is one map of the whole output; read from the generated code
  where it is a map for each record.
- What is wrong: the worklist stores zero into the rows between a record's
  rows to load and its extent, which the source does not store.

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

  The launch takes the table's fourth column as each record's extent
  whatever mask the store has, every tile of the extent is stored whole,
  and the store's epilogue writes zero where a row is at or beyond the
  tile's loaded rows (in the generated code a `cute.where` of the loaded
  rows, the value and `0.0`, ahead of the tile's store). For a store under
  the mask of the fourth column (`tm.index < records[w, 3]`) that is the
  source where the weights of the record's group are finite: its loads
  beyond the rows to load are masked, so the source multiplies zeros by
  the weights and stores zero there, and the tests of such kernels assert
  those zeros (`_assert_output` in `test/test_cute_deepgemm_selected.py`).
  For a weight that is not finite the source computes NaN in those rows,
  where the worklist's select stores 0.0: the last item of the list in
  `grouped-worklist-refused-by-its-layout-type` above has that case, which
  is not this entry's. The worklist proof admits the
  store under the load's mask as well (`_rank3_rhs_worklist_store_info` in
  `helion/_compiler/cute/cute_mma.py`), and its source stores the loaded
  rows alone.
  The second and the third record load 48 and 32 of their 64 rows, and
  `out` is a caller's tensor that holds -3.0. On a GB300 on `main` the call
  runs the bind's default config, which is the worklist. It and the
  compiler seed that schedules the other way (one builds the tiles' records
  on the host, the other reads the table on the device) each store 0.0 into
  12,288 elements that the source leaves at -3.0: rows 112 to 127 and 160
  to 191, in all 256 columns; so do both under int64 records and
  `index_dtype=torch.int64` (4 of 4 runs). The same bound kernel under
  `block_sizes=[16, 16, 16]`, a tcgen05 tile without a worklist, stores the
  source's values (2 of 2 runs); so does the kernel over records that load
  every row of their extent, under each of the three configs (6 of 6), and
  so does the kernel whose store has the fourth column's mask, into zeros
  that it allocates (8 of 8).
  In an output that the kernel allocates with `torch.empty` nothing shows
  the zeros: the source leaves those rows as allocated. A caller's output,
  or an allocation that holds values, loses what it held there. When the
  entry was added, none of the kernels on `main` that read such a table had
  a store under the load's mask: the ten of its tests, benchmarks and
  pretuned kernels store under the mask of the fourth column, and its
  examples have none.
  The runs above are over 256 columns, where the destination is one map of
  the whole output that the host builds (`tcgen05_grouped_fixed_tensormaps`
  in `plan_tcgen05_pipeline`, `helion/_compiler/cute/cute_mma.py`, which
  asks among other things for a column count that is a multiple of the MMA
  tile). Over 96 or 192 columns the bind of the kernel above plans no
  worklist: neither its default nor a compiler seed names one, and the
  default renders the generic lowering. A worklist config that a caller
  names there (`_worklist_config` of
  `test/test_cute_grouped_index_width.py`: the block sizes `[256, 128, 64]`
  under `tcgen05_grouped_mode="worklist_nm"`) keeps a destination map for
  each record. That map has the rows of the record's extent, the table's
  fourth column on this path as well
  (`_build_tcgen05_grouped_static_metadata` in
  `helion/runtime/cute/launcher.py` takes it as the record's size), and the
  code has the same select of the loaded rows ahead of the tile's one
  store, which goes through that map. That is read from the generated
  code; no run compared those rows.
  The M,N worklist of such a kernel (the modes `dynamic` and `direct`,
  records `[group, start, rows, 0]` of one tile each) leaves the rows
  beyond a record's rows: each record's destination map has the record's
  rows, and the tile is stored through it. That is read from the generated
  code; no run compared those rows.
- Since: reproduced on `main` at `a157afaba`, on a GB300.
- Why deferred: the second of the three meanings of too large in
  `AGENTS.md` (Fix What You Find): the fix alters the generated code and
  the timing of kernels that are right today, in a lowering that the change
  which added this entry does not touch, and it is judged by device runs.
  The fix is a store of its own for a partial tile under N,M: a destination
  map for each record that has its rows to load, as the M,N schedules
  have, or a masked store of the rows that a tile loads. On both N,M paths
  every tile is stored whole (`_codegen_cute_store_tcgen05_tile` in
  `helion/_compiler/cute/tcgen05/store_epilogue.py`, which writes the
  select of the loaded rows ahead of the tile's store): through the one
  map of the whole output where the host builds that, and elsewhere
  through the record's map, which the same function gives the rows of the
  record's extent. So either fix changes the store epilogue of every N,M
  worklist whose store has the load's mask, each right today wherever
  nothing shows the tail; the values and what the tail then costs are read
  on a device. Where each record has its map, it is not known whether
  giving that map the rows to load would be enough: no generated code
  stores through a map of the rows to load under N,M today, and what the
  store then writes is read on a device as well. A refusal at launch of
  a table with a record that loads fewer rows than its extent, or declining
  the N,M worklist for a store under the load's mask
  (`_rank3_rhs_worklist_store_info` in `helion/_compiler/cute/cute_mma.py`
  admits it), cannot be aimed at the calls that are wrong, and stops ones
  that are right. The zeros are right in a tensor that the kernel allocates
  and leaves uninitialized, and wrong where the rows held values. For a
  tensor that the kernel allocates the compile environment records the
  allocation and whether it starts as zeros (`_fresh_allocation_storages`
  and `_zero_filled_allocation_storages` in
  `helion/_compiler/compile_environment.py`), not that it is left
  uninitialized: `torch.full` with a fill other than a literal +0, and
  `clone`, are recorded as `torch.empty` is.
  For a caller's tensor nothing at compile time or at launch says what the
  rows hold, so a refusal stops as well the caller whose output is zero or
  unread there. And a decline takes the worklist from kernels whose records
  all load their whole extent.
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

- Area: `BoundKernel.to_code` on a binding with a symbolic input size (a
  kernel without static shapes, or one bound over an outer trace's fake
  tensors), on a backend whose code generation reads a symbolic size as
  an integer (`int(size)`); measured on CuTe, for a B200 and a GB300, on
  a kernel without static shapes. Whatever generates more than one
  config on one bound kernel reaches it, an autotune search above all.
- What is wrong: the sizes a `to_code` call specializes stay in the bound
  kernel's shape environment, as a replacement, a range and a guard, and
  every config generated afterwards on that bound kernel computes with
  the integers. The code of a config therefore depends on the calls made
  before it. Bind `examples/grouped_gemm.py`'s `grouped_gemm_jagged` with
  `static_shapes=False` and `cute_segmented_matmul_tiling=True` for a BF16
  `A` of [640, 128], a BF16 `B` of [128, 128] and the offsets
  `torch.arange(5, dtype=torch.int32) * 160`, and let `generic` be
  `helion.Config(block_sizes=[16, 16, 16])`. Two forms, each on a bound
  kernel of its own:
  1. One config generated again. `bound.to_code(generic)` three times: the
     first code has `tile_offset_2 = cutlass.Int64(pid_2) * _BLOCK_SIZE_2`,
     the second and the third have `tile_offset_2 = pid_2 * _BLOCK_SIZE_2`.
     The generic lowering asks the tcgen05 planner, which declines, and
     the planner's operand checks specialize K and N on the way
     (`_static_int` and `int(lhs_k_size)` in `plan_tcgen05_pipeline`).
  2. A config generated after another one. `generic`; then the N,M
     worklist config (`block_sizes=[256, 128, 64]`,
     `pid_type="persistent_interleaved"`,
     `tcgen05_grouped_mode="worklist_nm"`, `tcgen05_cluster_m=2`,
     `tcgen05_ab_stages=7`), whose plan specializes the row count
     (`m_size = int(lhs_m_size)`); then `generic`, which differs from the
     second code of form 1: it has 640 where that has the argument
     `A_packed_size_0`, and it launches its dependents without the test
     of the last CTAs. Whether the config in between has code does not
     matter. The worklist config renders. With
     `tcgen05_grouped_full_allocation_a=True` added it is refused after
     the specialization ("full-allocation physical A requires ...") and
     leaves the same 640 behind.
     On a bound kernel of its own either config leaves three sizes as
     integers: K and N, as `generic` does, and the row count. This
     refusal could be decided before the row count is read (the planner
     knows by then that the groups share one `B`), and so could others,
     one at a time. That moves single refusals and does not close the
     gap: the planner has many refusals after its size reads, and a
     config that renders leaves the same sizes.

  The offsets' values do not decide any of it: with the uneven offsets
  `torch.tensor([0, 37, 200, 461, 640], dtype=torch.int32)` every code of
  the two forms is the same text, and so is the refusal.

  The later code is other code, not wrong code. It is right for the
  sizes its bound kernel is called with: the three sizes of this kernel
  are in the dispatch key from the bind on, and the test the code lost
  holds in each of the 160 CTAs of its grid. (On a binding the kernel's
  dispatch manages, an input size that a call specialized and the
  dispatch key does not hold is keyed by the next call that returns
  code: `BoundKernel._guarded_input_facts` makes a guard fact of each
  replacement whose symbols are all sizes or strides of tensor inputs.)
  What does not hold is that a config has one code. An autotune search
  with render workers (CuTe's default) generates each candidate in a
  child forked from the parent, and the parent generates a candidate
  itself when its worker failed or timed out: a candidate that code
  generation refuses is generated again in the parent, and every child
  forked afterwards inherits the sizes it specialized. The parent also
  generates a batch of fewer than two candidates. After the search it
  generates the selected config again where the source the search timed
  came from a worker, and that code can differ from the timed one; a
  selected config the parent generated itself keeps the code it was
  timed with. Without workers every candidate is generated on the one
  bound kernel. Either way a search can time code that a fresh process
  does not generate for the config it stores, and the time its selection
  reads is a fact about other code. Where every input extent of the
  binding is concrete, as with static shapes over real tensors, no input
  size is left to specialize and the two forms do not arise; a binding
  over the fake tensors of an outer trace keeps their symbolic sizes
  under static shapes too.
- Since: on `main` when the entry was added.
- Why deferred: no part of it has a small fix.
  - Taking back what a call specialized when it raises (form 2 with the
    refused config) is a transaction over state that is
    not Helion's. Torch builds a ShapeEnv to only ever learn, and it has
    to be put back in place, because the fake tensors' sizes hold it.
    That takes at least fifteen of its attributes, most of them private,
    on every torch from 2.9 (`guards`, `axioms`, `replacements`,
    `replacements_slocs`, `divisible`, `fake_tensor_cache`,
    `var_to_range`, `symbol_guard_counter`, `deferred_runtime_asserts`,
    `num_deferred_runtime_asserts`, `size_like`,
    `_resimplify_floor_div_axioms`, `_prev_cache_key`, and
    `_version_counter` and `_replacements_version_counter`, which have to
    advance instead). It takes torch's method caches: `evaluate_expr`
    answers a question it was asked before from an `lru_cache` without
    recording the guard and the replacement again (measured while trying
    it: after a restore `int(size)` returned the integer and the
    environment knew nothing of it). It takes Helion's own
    records of specialized symbols, and the symbols the failed call made,
    which the environment keeps by their key (measured: a ShapeEnv that
    forgot one gave its name to the next symbol made, and two unrelated
    extents compared equal), with the ranges they were made with. It
    has to span the export steps that run after code generation, which
    can refuse a call for what its code holds. And it needs
    a lock from the snapshot to the publication of the guard facts: a
    restore beside another render on the bound kernel takes the guard
    from under code that was specialized by it. A mistake in any of this
    gives code without a guard it needs, where the defect gives other
    code that is right under its guards. That is a redesign of how the
    renders of a bound kernel share its shape environment, inside
    `to_code`, which every backend runs.
  - Taking back what a call that returns code specialized (form 1, and
    form 2 with the config that renders) makes every render the bound
    kernel's first. It alters the generated code of every config that
    is generated second or later and whose code depends on a size an
    earlier call specialized, on every backend, the final render of a
    config a search selects among them. Whether those kernels should run
    the specialized or the unspecialized code is a question of their
    measured time.
  - Keeping the parent of a search from generating code, so that every
    candidate is a worker's (a worker for a batch of one too, and a
    refused candidate's error taken from its worker), would help the
    search alone and is not small either. The parent generates a failed
    candidate again on purpose: to raise the real error, and to tell a
    failure that only happens in a forked child from a failure of the
    config. A candidate whose worker timed out, and every candidate of a
    search without workers (no fork mode, workers given up after
    failing), would still be generated in the parent.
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
- What is wrong: before a run the accuracy check judges, the poison claims
  every free block of the allocator by an allocation of the block's size
  (a block of the small pool above 1 MiB in pieces of 1 MiB and a rest),
  so that the run's fresh outputs read poison and not an earlier run's
  values. Those claims are exact only where the allocator serves a
  request, at the size asked for, from the smallest free block that holds
  it. That is known of the default configuration alone: torch's caching
  allocator without a setting, in its own pool, on a device without an
  expandable segment. In the configurations above the poison has four
  defects; the paragraph behind them says which configuration has which.
  1. A claim can miss its block. Under `roundup_power2_divisions` its size
     is rounded up to the next division of its power-of-two interval; a
     pool made with `torch.cuda.MemPool(no_split=True)` hands a block out
     whole to the first claim it can hold; once `expandable_segments` has
     been turned off, the allocator serves no request from the free blocks
     of the expandable segments it made before. The block, or the part of
     it behind the tensor that was given it, keeps its contents: a judged
     run that recycles it reads the previous run's values.
  2. A claim that misses is served from a larger free block, or from a
     segment the allocator reserves for it. The claims are held until all
     are made, so where the next call's claims miss that segment again,
     every call reserves one more.
  3. The blocks are listed while the poison's probe allocation (512 bytes)
     is alive, so the free block the probe was split from is listed
     without the probe's bytes. Where its claim is served from that
     block, it covers the block's front, and the block's last 512 bytes
     keep their contents. A pool that does not split gives the probe a
     free block whole: none of that block is listed, and all of it behind
     the probe's 512 bytes keeps its contents.
  4. The accuracy check's in-process fallback (a check the benchmark
     worker cannot make, `LocalBenchmarkProvider._benchmark_function_subprocess`)
     runs its launch without the poison: no block is claimed for it.

  Every configuration above has 3 and 4. 1 and 2 need one of the causes
  that 1 names. Under `max_split_size_mb` alone no claim
  misses: the limit keeps a block from the requests below
  it only from the limit up (above 20 MiB), and the claim for such a block
  is the block's own size. The reproducer's scene and free blocks of 17
  to 44 MiB were poisoned under `max_split_size_mb:21` as they are with
  the default settings on `main`, all but the last 512 bytes of the
  probe's block (3), and no call reserved memory.

  Reproducer for 1 to 3, in a fresh process (blocks that earlier work
  left free change which block serves what): allocate uint8 tensors of
  2560 bytes, filled with a marker, and of 512 bytes; free the first;
  switch the allocator to `roundup_power2_divisions:2`; call
  `poison_cached_device_memory` three times; switch back and allocate 2560
  bytes. On a GB300 with torch 2.14.0 the new tensor is the freed block,
  its bytes 2048 to 2559 hold the marker, and every call reserved a 2 MiB
  segment: behind its first MiB the segment has 1045504 free bytes, a
  size the allocator rounds to 1 MiB, which no free block holds once the
  claims of 1 MiB are made. For expandable segments, in a fresh process:
  under `expandable_segments:True` allocate two tensors of 1 MiB and free
  the second; switch to `expandable_segments:False` (by name: an emptied
  settings string leaves the setting on); call the poison six times. On
  the same machine the calls reserved 4 MiB, then 2 MiB each.
- Since: on `main` when the entry was added (reproduced at `6972d8c3b`).
  In the default configuration, defects 3 and 4 were on `main` as well
  and were fixed with the change that added this entry; defects 1 and 2
  do not arise there.
- Why deferred: a claim reaches a block only through requests that the
  allocator serves from that block and that cover it. Under rounding that
  takes, for every block, sizes on the rounding grid that sum to the
  block's size (8, 6 and 3 MiB for a block of 17 MiB under two divisions;
  no such sizes exist for some blocks, a large-pool block between 1 and
  2 MiB that is off the grid among them), made in an order in which best
  fit serves each from that block and from no other. The grid follows
  from the setting (one division count, or a table of counts by size
  interval) through a rule the poison would have to mirror, a pool does
  not say whether it splits its blocks, and whether the allocator serves
  the blocks of its expandable segments is a setting whose state its
  settings string does not tell once it has been emptied. Variants of the
  present claims move the defects instead of removing them: claiming the
  probe's block whole turns its claim into one that is rounded (2560
  bytes, where 2048 land), and releasing a missed claim at once reserves
  less in most layouts but lets a later claim take the block that the
  missed one would have held, so a block that is poisoned today stays
  stale. Covering every free byte in these configurations takes writing
  free blocks by address instead of through allocations, which changes
  what an accuracy-judged run costs and needs its own measurements.
  Telling the configurations apart, setting by setting, is the other half
  of the work: each one that is to get the default configuration's claims
  needs its selection rules checked against those claims first (a split
  limit alone looks like a candidate).
- Pinned by: `test_poison_claims_by_allocator_configuration` (the claims
  made in each configuration),
  `test_poison_cached_device_memory_under_allocator_rounding` (the
  reproducer) and
  `test_poison_cached_device_memory_beside_an_expandable_segment` in
  `test/test_autotuner_accuracy.py`.

## autotune-baseline-keeps-clones-past-their-use

- Area: the accuracy baseline of an autotune
  (`helion/autotuner/benchmark_provider.py`,
  `helion/autotuner/kernel_args.py`), every backend. The cost is device
  memory: copies of the kernel's arguments that are alive when the next
  one is allocated, up to one for each failed attempt, or until the next
  collection.
- What is wrong: The baseline runs each attempt on a clone of the kernel's
  arguments and keeps some clones past their use. With automatic collection
  off and the fake provider of
  `test/test_benchmark_provider_reference_baseline.py`, count the earlier
  clones that are alive at each `_clone_args` of a reference config that
  fails at block sizes 8, 4 and 2 and runs at 1. A run that raises its
  error inside an `except` block, without `from`, gives 0, 1, 2, 3: the
  error keeps the one it handled, whose traceback holds the attempt's
  frames, and `_drop_tracebacks` follows `__cause__` only. Arguments with a
  cycle of their own, a dataclass record and a callback that closes over
  it, give 0, 1 for a config that fails at 8 and runs at 4: the shrink
  retry leaves the failed clone to the collector, which device allocations
  do not start. After a successful baseline the first clone of such an
  argument that the kernel mutates is left to it likewise, beside
  `baseline_post_args`. One more holder outlives the baseline. `source =
  torch.arange(4); list(_input_tree_leaves((source, 1))); del source`
  leaves the tensor alive, because the nested generator `walk` refers to
  itself and keeps the graph it read; `_compute_baseline` reads the
  baseline's clone with it for the mutation check.
- Since: on `main` when the entry was added; each count reproduced at
  `a5e5b3a09`.
- Why deferred: The holders sit in the attempt loop and in a tree helper
  that four callers share, and each fix needs a test with automatic
  collection off. Before Python 3.11 an `except` block keeps the traceback
  of the exception it handles until it ends, so what that traceback
  reaches is freed only after the block; CI does not run Python 3.10. A
  fix that began with the shrink retry alone grew by a holder in each
  review round: it is a project of its own.
- Pinned by: none.

## autotune-copies-split-storages-over-one-allocation

- Area: the autotuner's copies of a kernel's arguments (`_clone_args` in
  `helion/autotuner/kernel_args.py`), every backend.
- What is wrong: the copies find aliases by storage object, not by the
  memory behind it. `y = torch.from_dlpack(x)` over a contiguous `x` is
  another storage object over the same bytes. `_clone_args((x, y), None,
  idx_to_clone=(0,))` copies `x` alone and returns `y` itself, so a write
  to the first result does not show through the second, and a write to
  the second writes the caller's `x`; selecting both gives two unrelated
  copies. Measured on CPU and on MPS (an M4 Pro); CUDA runs the CPU's
  code.
- Since: on `main` when the entry was added; reproduced at `8b8c8618a`.
- Why deferred: the copies would have to group arguments by the byte
  ranges their storages cover, not by storage or pointer (on CPU,
  `torch.from_dlpack(x[1:])` gets a storage that starts 4 bytes into
  `x`'s, and fake tensors have no pointer), then copy each group once and
  rebuild every view over the copy, since `deepcopy` memoizes by storage
  object, while subclasses and other special tensors need its hooks. That
  redesigns how every backend's autotune copies its arguments, and judging
  it on CUDA takes hardware of its own.
- Pinned by: none.

## dot-zero-partner-can-leak-nonfinite-padding

- Area: Triton and CuTe compiler masking of an incomplete K tile passed to `hl.dot`.
- What is wrong: take a 16×31 fp32 matrix filled with `2**127`, a
  distinct device scale containing the same value, and a 31×16 matrix of
  ones. A K=32 tile computes `2 * (scale[0] - a[m, k])` before the
  dot. Its live left inputs are zero, but the inactive lane can overflow
  and multiply infinity by the right input's zero. All 256 outputs can
  be NaN instead of zero. K=32 logical inputs and a scale of 128 gave
  the expected values; the output backing remained intact.

      for m, n in hl.tile([16, 16], block_size=[16, 16]):
          acc = hl.zeros([m, n], torch.float32)
          for k in hl.tile(a.size(1), block_size=32):
              acc = hl.dot(2 * (scale[0] - a[m, k]), b[k, n], acc=acc)
          out[m, n] = acc

- Since: reproduced on pristine main `3bf38e354` on GB300 using floating
  tensor inputs only. It also reproduces on e55a682f4 when an ordinary
  byte read selects the dot; no unsigned pointer-table read is present.
- Why deferred: forcing masks on every operand with runtime-unknown
  padding also changes tensor-core specialization in working FlexAttention
  and BT16 KDA recurrence kernels. An independent general dot-padding
  candidate changed both native paths; validating their alternate
  schedules and performance requires a separate compiler change.
- Pinned by: `test_render_d256_cooperative_pair_load_warp` and
  `test_render_extra_k_slot_deepens_the_k_ring_alone` cover two working
  schedules affected by that general change.

## cute-raw-unsigned-member-joins-use-the-native-carrier

- Area: CuTe pointer-table member loads with an explicit or implicit
  bounds mask, and raw selections of signed and unsigned register carriers.
- What is wrong: CuTe DSL 4.8.1 loads the signed native register through an
  unsigned byte or word pointer. Joining that register with the unsigned
  fill of a potentially inactive lane raises `TYPE_UNSTABLE_JOIN`. The same
  failure occurs when a raw member and ordinary unsigned load are selected
  together. For example, each of these uses fails on GB300:

      for tile in hl.tile(example.numel(), block_size=8):
          bank = hl.stacktensor_like(example, dev_ptrs[0])
          masked = hl.load(bank, [tile], extra_mask=enabled[0])
          out[tile] = masked.long()

  The raw selection can be reproduced separately:

      for tile in hl.tile(example.numel(), block_size=8):
          bank = hl.stacktensor_like(example, dev_ptrs[0])
          joined = hl.join(bank[tile], example[tile])
          out[tile, :] = joined.long()

  A partial final tile or a runtime bound on the member or pointer table
  supplies the same kind of implicit mask. A configured `cute_proven_bounds`
  pass can remove a provably true table/tile bound; that case then has the
  established unmasked numerical behavior.
- Since: both forms were refused on main e55a682f4 before the program
  wrote its output, as they are on the numerical consumer correction.
- Why deferred: restoring Uint8/Uint32 at the pointer read itself has been
  prototyped on GB300, and the masked rows then return the right bytes.
  This also admits raw joins and selected pointer copies whose downstream
  reads and writes no longer have the original refusal. The recorded
  `cute-pointer-table-load-read-at-its-store` case uses the selected table
  coordinates at a different destination, so admitting those copies
  requires proving the member coordinates, destination and write
  ownership through the full operation. The numerical consumer change
  preserves the established raw type checks.
- Pinned by: the runtime-mask, proven-bound, and raw-member-selection
  tests in `test/test_stack_tensor.py`, including an ordinary `hl.join`
  arm and the unmasked member/quotient arm.

## torch-compile-drops-stack-tensor-stores

- Area: `torch.compile` with an AOT backend (`aot_eager`, `inductor`), which
  makes the captured graph functional and removes dead calls, of a function
  that calls a kernel which stores through a stack tensor
  (`hl.stacktensor_like`) by the subscript form (`tensors[tile] = value`), in
  two cases: the function uses nothing else of the kernel (it drops the tensor
  that the kernel returns, or gives for the param that the kernel writes a
  tensor that it makes and never reads), or a row of the stack tensor points
  into the storage of an argument that the capture clones (the arguments that
  it records as written in place, among them those it adds because a returned
  tensor shares their storage); where the kernel's call is captured as a node
  of the graph; Triton and CuTe.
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
  tensor shares its storage (the argument itself, or a view of it). An
  argument that the kernel writes and the capture does not record
  (torch-compile-drops-keyword-stores) is not cloned. The functional call runs
  the kernel on the clones and copies each clone back. A row's address still
  points into the argument itself: the store lands there, and the copy back of
  the clone, which the store never reached, overwrites it. With a table whose
  first row is the address of `out`, a kernel that stores `x` through the rows
  and returns `out`, and a function that returns what the kernel returns:
  launched on a GB300 under Triton and under CuTe with `out` set to a
  sentinel, `backend="eager"` returned the stored values in all eight elements
  of `out`, and `backend="aot_eager"` and `backend="inductor"` returned the
  sentinel in all eight, while the two members behind the other rows held
  their stored values.

  A kernel that returns no tensor (nothing, or numbers alone, which are
  constants of the capture) and of which the capture records no param as
  written is not in this gap: nothing could keep its call, and the step
  that makes the graph functional refuses it by name.
- Since: on `main` at `6972d8c3b` when this entry was added.
- Why deferred: a captured call has two kinds of effect, a value it returns
  and an argument it writes in place, and the passes between the capture and
  the lowering keep a call for those alone. The memory behind the rows of a
  stack tensor is no argument of the call: to keep the store, the capture
  needs a third kind of effect, a write to memory that the graph does not
  hold, which functionalization and dead code elimination have to carry: a
  redesign of the capture. A refusal of the kernels that are dropped is no
  local correction: where a kernel is captured, and where its call is made
  functional, it is not known whether the function uses the value it returns
  or reads the tensor it wrote, and a kernel whose value is used, and whose
  rows point into no cloned argument, is captured right today. `hl.store` on a
  stack tensor, which no capture held before a backend took the call, is
  refused by name where the kernel is captured, so no kernel reaches this gap
  by the call. A row that points into a cloned argument is the same missing
  effect from its other side: the functional call cannot redirect an address
  that it does not hold, and where a row points is a value of the run, which
  the capture cannot read to refuse the kernel. To run such a kernel, call it
  outside the compiled function, or use what it returns where no row of the
  stack tensor points into the storage of an argument that the capture records
  as written in place, which are the ones it clones.
- Pinned by: `test_a_functional_graph_drops_a_store_beside_an_unused_effect`
  in `test/test_stack_tensor_store_call.py` holds, under Triton and CuTe,
  the graph that an AOT backend's forward compiler is handed in both forms,
  without the kernel's call, and with it where the function returns the
  written tensor;
  `test_a_capture_keeps_a_subscript_store_beside_another_effect` holds what
  the capture declares of the two kernels: the returned value or the
  written param, and nothing of the store. None holds the store through a
  row at a cloned argument, which shows in a launch alone.

## torch-compile-drops-keyword-stores

- Area: an AOT backend (`aot_eager` or `inductor`) captures a Helion call
  that mutates caller storage by keyword outside the direct-input case.
- What is wrong: the ordinary mutation record can still omit a write
  behind a helper, a computed destination, a layout observation such
  as `out.stride(0)`, or other host code outside the checked form.
  A resultless kernel with such a keyword write still declares no
  effect and can be removed. A kernel can also write a tensor and
  return a runtime-selected input or a fresh tensor;
  if that returned value is discarded, AOT can remove the unrecorded write.
  For instance, take `out = items[0]`, write `src + 1` to it with
  `hl.store(tensor=out, ...)`, and return a dict whose tensor is either
  `out` or a separately produced `src + 2`. With `src=[1,2,3,4]` at
  offset one, a caller consuming the dict gets [3,4,5,6] and the backing
  holds [2,3,4,5]. A caller discarding the dict can leave four zeros.
- Since: the loss and the correct live-return case reproduce on
  `71bc64699` and `29e7a08e8`. A direct keyword store or atomic is
  recorded for supplied tensor operands when the wrapper contains grids,
  scalar shape expressions (including fixed `torch.numel` and
  `hl.register_block_size`), and a constant or direct input return, if any.
  Calls reached through user-module attributes or bare global aliases use
  the ordinary path because those references can change between calls. Tensor uses must be logical
  memory accesses or shape/type metadata. Multiple formals for the same
  graph value use one functional clone.
- Why deferred: a computed destination, an omitted tensor default, or a
  dynamic result alias can require cloning differently from the existing
  HOP. A cloned returned input is a different Python object, while replacing
  a sampled input can lose a genuine fresh result. Preserving all these
  paths needs a return-alias and effect contract that survives AOT dead-code
  elimination. The direct-input amendment leaves other wrappers on the
  existing capture path.
- Pinned by: `test_unrecorded_resultless_keyword_layout_observer`,
  `test_runtime_selected_output_keeps_the_existing_capture` and
  `test_discarded_runtime_selected_output_can_lose_a_keyword_write` in
  `test/test_stack_tensor_store_call.py`. The direct store, atomic, argument
  identity and overlap controls in the same module cover the corrected case.

## torch-compile-positional-clone-can-escape-through-a-view

- Area: a positional/subscript write captured by the ordinary Helion
  HOP on Triton or CuTe; the following reproduction uses `aot_eager`.
- What is wrong: a kernel writes ones into `x` and returns
  `(x.view(-1),)`. A caller fills that returned view with sevens and
  reads `x`. Eager returns four sevens; `aot_eager` can instead return
  four ones because it changed a view of the private clone.
- Since: the live returned-view witness reproduces on main `71bc64699`
  and `29e7a08e8`, as well as the submitted parent `f9d807e8a`.
- Why deferred: reproducing a returned view on the caller's original
  tensor requires its base, offset, sizes and strides to survive the
  AOT fake, functionalization and native lowering. Changing the ordinary
  positional clone path would alter existing output aliasing and fusion.
  Direct keyword mutation capture does not change that path.
- Pinned by: `test_positional_returned_view_publishes_a_later_write` in
  `test/test_stack_tensor_store_call.py`.

## cute-store-exchange-takes-unequal-extents

- Area: CuTe store exchanges whose logical full-slice sizes depend on
  runtime inputs or whose render omits dispatch guards. A literal partial
  slice can also share its extent with a different launch axis.
- What is wrong: a three-row source and a four-row destination can both
  launch four lanes. The unguarded code exchanges values using that padded
  width, although PyTorch refuses the assignment. For example:

  ```python
  @helion.kernel(backend="cute", static_shapes=False, autotune_effort="none")
  def rows(x, out):
      for col in hl.tile(x.size(1), block_size=4):
          out[:, col] = x[:, col]
      return out
  ```

  On main at `64b6f8405`, the static version with a three-row source
  and a four-row output produced three data rows and a fourth row of
  zeros on GB300. Guarded static stores now compare the reduction axes'
  logical sizes and raise `ShapeMismatch` for this assignment. Rendering
  a 1×3 pointer table into four rows without dispatch guards still emits
  the exchange.

  On main at `112115f4c`, the literal store `out[1:4, col] = x[:, col]`
  can use a three-column tile's mask for a separate three-row slice.
  The fourth row lane writes a sentinel. A reduction over
  `x[1:4, col]` can similarly include the fourth row. This includes
  otherwise valid shapes with a backed source and destination. The
  literal partial slice of a scalar-selected source with a type-preserving
  pointer load now uses its own row axis, for stores and arithmetic. Ordinary
  literal partial-slice loads and stores retain the earlier mask selection.
- Since: reproduced on `6972d8c3b`, before the pointer-table changes.
- Why deferred: validating independently supplied symbolic sizes requires
  comparing them in the launch path or establishing a binding guard.
  Equal sizes at one trace do not cover every call to a dynamic kernel.
  Applying the address-axis mask to every literal partial slice changes
  ordinary loads, stores and reductions. The independent fix in #5164
  is covered by its own CPU and device tests.
- Pinned by: `test_static_logical_extents_must_match_before_a_store_exchange`
  in `test/test_cute_second_reads.py` covers the guarded refusal and the
  remaining unguarded code.

## cute-pointer-table-load-read-at-its-store

- Area: CuTe, a pointer table of two dims (`hl.stacktensor_like(example,
  dev_ptrs[:, :])`): a load through it whose value is stored as it is, `out[:,
  :, tile] = tensors[tile]`, and a store through it, `tensors[tile] = value`;
  a load through any other selection of a pointer table, one entry of it among
  them (`hl.stacktensor_like(example, dev_ptrs[1, :])`, `dev_ptrs[:]` of a
  table of one dim, `dev_ptrs[1]`), whose value is stored as it is; a load or
  a store through a stack tensor whose members have two dims of one length,
  or a dim of the table's length;
  and a store through a stack tensor at a slice whose bound is a value of the
  device.
- What is wrong: The store of the load is lowered as a loop over the table's
  second dim that loads the table's entries and the members where it stores
  them, not where the kernel loads them, and that takes the table's two
  extents for the destination's first two. The counts below are launches on a
  GB300 at `6972d8c3b`, each compared element by element with what PyTorch
  leaves for the same statement (a load under a mask, or at an index behind
  its member, giving zero there). Where a count names a read or a store
  outside a member, a table or a destination, that tensor lay inside a larger
  allocation of the test, and the count is of that allocation's elements; one
  launch stored behind its allocation as well, and its sentence says so.

  The loop reads its own stores back when an entry of the table points into
  the destination:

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

  The table's two entries are the destination's two rows in reverse order.
  PyTorch loads both rows before it stores, and the destination then holds the
  rows `[22, 22, 22, 22]` and `[11, 11, 11, 11]`. The loop stores 22 into the
  first row and then loads the first row through the second entry: the kernel
  returned 22 in all eight elements.

  A write between the table's load and the store of its value is read back the
  same way where it writes a member. With `example[tile] = x[tile]`, with
  `hl.atomic_add(example, [tile], x[tile])`, and with that store inside a loop
  or a branch of device code, each between `value = tensors[tile]` and `out[:,
  :, tile] = value` and with `example` the first member of a 3 x 5 table, the
  kernel returned that member's four elements as the write left them (4 of 60
  elements). With the write into a tensor that no entry points at, and with
  the write behind the copy, it returned PyTorch's values. Behind the copy no
  barrier stands between the loop and the later store, so one thread's store
  can still come before another thread's load of that element through an entry
  (rendered).

  One comparison stands in front of the loop, of the table's second extent
  with the destination's where both are numbers of the kernel (the two
  refusals below). Nothing else of the loop compares the table's extents, or
  the value's dims, with the destination's (two extents that launch with the
  same number of threads do not reach the loop:
  cute-store-exchange-takes-unequal-extents):
  - a table dim of one under a longer destination dim, which PyTorch
    broadcasts: a 1 x 2 table stored into `[2, 2, 4]` returned, in 8 of 16
    elements, the member behind an address that lay after the table's one row
    (the loop reads the table at the destination's coordinate), and a 2 x 1
    table left 8 of 16 elements unwritten (the loop walks the table's one
    column), that one under static and under dynamic shapes;
  - a destination dim of one under a longer table dim, which PyTorch refuses:
    a 1 x 2 table stored into `[1, 1, 4]` wrote four elements outside the
    destination, at index 1 of its second dim, under static and under dynamic
    shapes (rendered, the loop's second step stores at `out[0, 1]` under no
    condition). Under static shapes this copy is refused now; under dynamic
    shapes, where the loop is `for stack_dim in range(dev_ptrs_size_1)`, it is
    written as it was;
  - a value of fewer dims than the subscript it is stored at, which `hl.store`
    aligns from the right, is stored at the loop's places all the same: the
    value of a table of one entry, stored by `hl.store(out, [full, full, full,
    full, tile], tensors[tile])` into `[1, 1, 2, 2, 8]`, left 16 of 32
    elements (into `[1, 1, 2, 3, 8]` it was stored right), and the value of a
    1 x 2 table stored at one dim more into `[3, 1, 2, 4]` is read at the
    destination's first coordinate, behind the table's one row: the launch
    ended in an illegal memory access; and inside a loop of two steps (`for
    step in hl.grid(2)` around `hl.store(out, [full, full, full, full, tile],
    tensors[step, tile])`, a table of one entry of members of `[2, 8]`, into
    `[1, 1, 2, 2, 8]`), where PyTorch leaves the last step's row in every
    element, the rows at index 0 of the destination's fourth dim held the
    first step's row (16 of 32 elements, every one of them written);
  - a member dim of one under a longer destination dim: a 2 x 1 table of
    members of `[1, 8]` stored by `out[:, :, :, tile] = tensors[:, tile]` into
    `[2, 1, 2, 8]` left 16 of 32 elements;
  - a destination without elements, which PyTorch refuses: the copy of a 2 x 2
    table of members of four elements into `[2, 2, 0]`, and `out[:, :, 0,
    tile] = tensors[tile]` into `[1, 1, 0, 4]`, each ended in an illegal
    memory access.

  Stored at integer indices in front of full dims (`out[0, 0, :, :, tile] =
  tensors[tile]`), which the loop does not take, the value of a table of one
  entry reaches one row of the destination: into `[1, 1, 2, 3, 8]` it left 40
  of 48 elements, into `[1, 1, 2, 2, 8]` 24 of 32.

  Under dynamic shapes the loop runs over the table's own extent, a size of
  the call (rendered: `for stack_dim in range(dev_ptrs_size_1)`), and nothing
  compares it with the destination's where that code runs. Under
  `torch.compile` with Inductor, which binds every dynamic size at one
  placeholder, sizes that are equal there are one block of the trace: for a 1
  x M table of members of `[K, 8]` the loop's threads index the member's first
  dim under the bound of the table's second size, and the device function has
  no parameter for K (rendered).

  In a kernel with protected numerical coordinates, or with a rank-zero
  tensor in the member subscript, a store that owns independent, complete
  table lanes at matching source and destination coordinates writes the
  already-loaded value with its original mask. A serial column copy holds the
  source member offset and coordinate bounds across intervening assignments.
  Trailing gathered dimensions count the blocks of their index tensors when
  proving independence from the table's own axes. A row mask expanded with
  zero column stride is still independent of the column. For a varying mask,
  ordinary full-column loads and gathered positions are captured when they
  execute, with a varying input mask and the indexed bounds evaluated for
  that column. Views, scalar fills, index ranges and pointwise computations
  use the corresponding logical axis. This includes predicates derived from
  several tensors or from an input overwritten after its load.
  Other serial layouts whose varying predicate has no materialized column
  value still have the ordinary omission described below. These
  qualifications also apply to the examples of a re-read member offset and
  an intervening store.

  The ordinary loop drops the load's `extra_mask`: it reads the members again
  under the store's mask alone. An `extra_mask` of the store is taken by the one value
  the thread has of it, for every step of the loop. Through a 3 x 5 table of
  members of four elements, the kernel returned other values than PyTorch
  under a load's mask along the tile (30 of 60 elements), with values along
  the table's rows and the tile and none along its second dim (30 of 60), and
  with a value for each entry, true in the table's first column alone (48 of
  60), and under a store's mask of that last kind (48 of 60). Under a store's
  mask that has no extent along the table's second dim, and under masks that
  are true everywhere, it returned PyTorch's values.

  The loop drops the load's own bound as well: `out[:, :, tile] =
  tensors[tile.index + 1]` reads one element behind each member, where the
  load lowered where it stands gives zero. The 15 elements behind the 15
  members of a 3 x 5 table were returned as the memory held them (15 of 60
  elements).

  A store through the table (`tensors[tile] = value`) takes its entry by the
  thread's coordinates on launch axes, which a literal dim finds by its
  length. Two table dims of one length share one axis: a thread holds entry
  `[i, i]`, and the entries off that diagonal get no store. `tensors[tile] =
  src[:, :, tile]` wrote 4 of the 16 buffers of a 4 x 4 table and 5 of the 25
  of a 5 x 5 table. Where the dim the tile walks has that length too (an 8 x 8
  table over 8 elements) the table's second dim takes the tile's axis, and all
  64 buffers were written, none with its own values. A 4 x 5 table was written
  right. (Each launched on a GB300.)

  A scalar pointer-table selection contributes no dimension to its member.
  Compatible source and destination shapes use the ordinary store at the
  destination coordinates. Leading singleton dimensions can be squeezed
  or broadcast. A configured one-element tile is safe on repeated axes.
  An exchange refuses a read that separates coordinates its writer
  used together, including a load-mask exchange. Independent full-slice
  slots remain valid. A type-preserving scalar-selected load guards its
  literal source rows independently of its consumers. A direct copy uses the destination coordinates.
  The row and broadcast checks cover scalar selections with static
  member coordinates. Destination parts and tensor-valued indices
  keep their prior copy route. A nominally complete source cannot prove
  which lanes of a partial destination may be stored. Device-dependent
  clipped source dimensions also use the prior lowering. On a five-element member with values 201
  through 205, copying `member[4*i:4*i+4]` to `out[i, :]` for two
  rows should repeat 205 in every column of the second row. On main,
  the unmasked signed copy wrote 205 followed by three zeros. The
  explicit-mask example read the following three backing elements.

  Remaining selections outside the two-dimensional loop use a walk that
  pairs the store's entries with the value's dims (`value_dim_positions`): a
  full dim of the destination that stands against pointers taken in the
  table's own order from its first (the whole dim, a tile, a range from 0)
  takes the table's coordinate there, and every other full dim its own index.
  Pointers of a shifted or stepped slice of the table, or of an index tensor
  that is no range from 0, against a full dim, and two full dims that take
  one coordinate, are refused (`BackendUnsupported`). One comparison stands
  in front of the walk, of the number that the table's subscript has at a
  full dim's place, the two subscripts read by position, with that dim's
  extent where it is a number of the kernel (the two refusals below). The
  counts of this paragraph and the next were launched while the walk paired
  the entries of the table's subscript with the destination's dims by
  position; what the walk by dims does with each form is said with it, by
  reading where nothing else is said, not launched. No extent of the table is
  compared with the destination's, and a full dim against the table's own
  pointers takes the table's coordinate under both walks:
  `hl.stacktensor_like(example, dev_ptrs[:])` of three addresses, copied by
  `out[:, tile] = tensors[tile]` into one row, shapes that PyTorch refuses, wrote the row's 8 elements and 24 elements outside the
  destination, and 24 elements outside it under dynamic shapes too. A tile of
  the table keeps a dim as a slice does: launched into one row, tiles of two
  of a table of three and a tile of a registered block size over a table of
  two each wrote one of the row's 8 elements and 3 and 1 elements outside the
  destination. A loop to an end read on the device (`for entries in
  hl.tile(ends[i])`) is launched with the threads of its block size, 32 in
  that launch, whatever the end, and its store runs under no mask, each
  thread at the row of its number: launched
  into one row with an end of two, it wrote one of the row's 8 elements and,
  by its render, 31 elements outside the destination; the launch counted the 3
  that lay inside the test's allocation, and the other 28 lay behind that
  allocation.

  The positional walk stored the following forms wrong; the walk by dims
  stores them at PyTorch's places, a full dim against a table dim of one
  entry, against an inserted axis of the table's subscript or against no
  pointer taking its own index (by reading): a table of one entry under a longer
  destination dim, which PyTorch broadcasts (launched into three rows, it left
  16 of 24 elements); `dev_ptrs[None, 1]` into `[3, 2, 8]`, which PyTorch
  broadcasts (left 32 of 48); `dev_ptrs[:, 1]` with members of `[2, 8]`,
  copied by `out[:, :, tile] = tensors[:, tile]` (both rows of each member at
  index 1 of the destination's second dim); `dev_ptrs[None, :]` of three
  addresses, copied by `out[:, :, tile] = tensors[tile]` into `[1, 3, 8]`
  (launched, it left 16 of the 24 elements and wrote 16 outside the
  destination); and a value of one dim fewer than its selection
  (`hl.store(out, [slice(None), slice(None), tile], tensors[tile])` of three
  addresses into `[2, 3, 8]`; launched, it left 32 of 48 elements and wrote 8
  outside the destination). Refused now: a tensor of indices of the table that
  is no range from 0 (`out[:, tile] = rows[tile]` through
  `dev_ptrs[entries.index + 1]`, two of three addresses into one row, stored
  the two members at rows 1 and 2) and a part that begins behind the table's
  first entry (`hl.stacktensor_like(example, dev_ptrs[1:3, 2:4])` into `[2,
  2, 4]` loaded the entries `[1, 2]` and `[2, 3]` and stored them at `out[1,
  2]` and `out[2, 3]`; launched, it wrote none of the destination's 16
  elements and 8 elements outside it).

  A scalar selection of the table (`dev_ptrs[1]`) makes no dim of the value,
  and a full dim of the destination takes its own index. Shapes that PyTorch
  refuses are then stored inside the destination where they were stored
  behind it: a two-row member through `dev_ptrs[1]` into one row under dynamic
  shapes, which wrote eight elements past it, stores at row 0 (rendered);
  under static shapes the refusal below takes it, as it takes
  `dev_ptrs[None, 1]`, `dev_ptrs[1, None]` and `dev_ptrs[None, 1, 2]` into `[1,
  2, 8]`, which PyTorch accepts (launched under the positional walk, each wrote
  none of the 16 elements and 16 or 8 outside the destination). A member of no
  rows is loaded under a mask that never holds; under the positional walk it
  was stored, a zero at each element of the number's row (launched, shapes
  that PyTorch refuses: into two rows 8 of the 16 elements were written, into
  one row none of its 8 and 8 outside the destination), and under the walk by
  dims the zeros go to the destination's own rows. A singleton source row
  broadcasts to both destination rows. A scalar-selected member of eight
  elements broadcasts to a destination of two rows. A `[2, 8]` member also
  broadcasts into `[1, 2, 8]` or `[3, 2, 8]`, and a leading unit member
  dimension can be squeezed. A destination of `[2, 2, 8]` with the same
  full-slice block on both non-singleton axes is refused. A fixed one-element
  tile may appear on two axes: its single element is the requested diagonal
  coordinate. Equal-length member axes can share a launch axis (see below).

  Not settled by reading, and not launched under the walk by dims:
  `hl.stacktensor_like(example, dev_ptrs[1, :])` of a 3 x 5 table, copied by
  `out[:, tile] = tensors[tile]` into one row (shapes that PyTorch refuses),
  stored the five members at `out[1]` under the positional walk (launched, it
  wrote none of the row's 8 elements and 8 outside the destination); under
  static shapes the refusal below takes it, and under dynamic shapes the walk
  by dims gives the row the table's second coordinate, so that the five
  members go to rows 0 to 4 of a destination of one. Tiles of one entry,
  whose pair PyTorch broadcasts, were stored at the rows of their indices
  (launched into one row, the second tile of two wrote one element outside
  the destination); the walk by dims gives a full dim its own index against a
  pointer dim whose extent the trace knows to be one, and a tile's extent is
  its block size. A slice of the
  destination in front of a full dim (`out[0:3, :, tile] = tensors[tile]`
  through a 3 x 2 table into `[3, 2, 8]`: under the positional walk 40 of 48
  elements were not PyTorch's and 8 were written outside the destination) and
  `out[entries, :, tile] = rows[tile]` through `dev_ptrs[entries.index + 1,
  :]` of a 4 x 3 table (three members along a destination dim of one) keep
  the slice's and the tensor's own coordinates beside the table's coordinate
  at the full dim.

  The members' own dims find their launch axes by their length too, in every
  lowering of a stack tensor: the check that refuses an ordinary tensor with
  one block on two axes leaves stack tensors out. Two dims of the members of
  one length, or a dim of the members with the length of a dim of the table
  that a thread indexes, share an axis, and a thread reaches their diagonal
  alone. In the loop's copy of members of two dims (`out[:, :, :, tile] =
  tensors[:, tile]`) a 2 x 3 table of members of `[2, 8]` left 48 of 96
  elements, a 2 x 1 table of such members 16 of 32, and a 3 x 3 table of
  members of `[3, 8]` 144 of 216; in its copy of members of three dims
  (`out[:, :, :, :, tile] = tensors[:, :, tile]`) a 1 x 1 table of members of
  `[2, 2, 8]` left 16 of 32. The loop walks the table's second dim itself, so
  a table whose two dims have one length, and a member dim of the second dim's
  length, share nothing there: the 4 x 4 table of
  `test_stack_load_2d_dev_ptrs`, members of `[3, 8]` through tables of 2 x 3,
  2 x 2 and 1 x 3 entries, and members of `[2, 3, 8]` through one entry were
  copied right. A load through a table of one dim that is stored as it is, and
  a store through such a table, share axes the same way. Launched on a GB300
  with `int32` rows of eight elements, each destination set to a sentinel:
  through a table of two entries of members of `[2, 8]`, the load stored as it
  is (`out[:, :, tile] = tensors[:, tile]`) wrote the rows `[0, 0]` and `[1,
  1]` and left 16 of 32 elements, and the store (`tensors[:, tile] = src[:, :,
  tile]`) wrote one row of each member, the row of its own index; through
  three entries both were right. A value that arithmetic or a conversion takes
  first is refused there (`BackendUnsupported`, a block id bound to two axes
  of one tensor), as through a table whose two dims have one length.

  A store through a stack tensor at a slice whose bound is a value of the
  device (a grid index, a tile's bound) addresses the slice's elements by
  their lane, with no bound against the member's extent, where the slice
  reaches the store as a slice: written in the subscript with a step that is
  not one, or made by a call (`rows[slice(4 * i, 4 * i + 8)] = 7`), whatever
  its step. One spelling stops at the member's end: the slice written in the
  subscript with both bounds and a step of one, or none (`rows[4 * i : 4 * i +
  8] = 7`), traces to a tensor of indices and is stored under an upper bound
  alone, which keeps a slice whose indices are not negative from running past
  the end. Of the other spellings, `rows[tile.begin : tile.end]` is the tile
  itself, and a slice written with a bound left out (`rows[4 * i :] = 7`) does
  not compile (`InductorLoweringError`).

  ```python
  @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
  def every_second(ptrs, template):
      for i in hl.grid(4):
          rows = hl.stacktensor_like(template, ptrs[0])
          rows[4 * i : 4 * i + 8 : 2] = 7
  ```

  With a member of 16 elements PyTorch's last slice, `rows[12:20:2]`, is the
  elements 12 and 14. Rendered, the kernel is launched with four lanes a grid
  step and stores at element `4 * i + 2 * lane` with no condition: the last
  grid step stores at the elements 12, 14, 16 and 18, two of them behind the
  member. (Launch it only with the member inside a larger allocation.) The
  called slice above is launched with eight lanes and stores at element `4 * i
  + lane` with no condition, where the written one stores under `4 * i + lane
  < 16`. The kernel is right while its slices stay inside the member: `rows[4
  * i : 4 * i + 4 : 2] = 7` is launched with two lanes and stores at the
  elements `4 * i` and `4 * i + 2`. A slice with literal bounds is cut to the
  member's extent where the kernel is traced (`rows[12:20:2] = 7` is launched
  with two lanes).

  Two refusals take copies of this entry. Both judge extents that are numbers
  of the trace while the binding's dispatch guards are in force
  (`CompileEnvironment.dispatch_guards_enforced`), so that such a number is
  the size of every call: every extent of an argument under static shapes,
  and under dynamic shapes an extent that the kernel writes as a number (a
  destination that it allocates with one) and an argument's extent at a dim
  that a `torch.compile` graph keeps static. The loop is refused for a value
  with the dims of its selection where the table's second extent, of two or
  more, is longer than the destination's second extent (`ShapeMismatch`),
  shapes that PyTorch refuses: the loop's steps inside the destination's
  extent store inside it and its later steps at indices that the dim does
  not have (the 1 x 2 table into `[1, 1, 4]` above stores four elements
  inside and four behind; into `[1, 0, 4]` its store stands under the mask of
  the dim without elements and stored nothing, and the shapes are refused all
  the same). The walk is refused where the table's subscript, read against
  the destination's by position, gives a full dim of the destination with at
  least one element a number at or past its extent (`BackendUnsupported`, "a
  store of a load through a pointer table that gives dim 0 of the destination,
  of extent 1, the index 1 of the table's subscript"): the positional walk
  stored every element at that index, which the dim does not have, and the
  walk by dims keeps the refusal for the copies it took. The refusal judges
  that alone, and not which memory the store would then reach. A
  destination whose stride there is the number zero in the trace is not
  refused: every index of such a dim is one memory. A shape-preserving one-row
  copy through `dev_ptrs[1]` uses row zero with both zero and nonzero
  destination strides. Of the stores above, under static shapes, the
  refused ones include the two-row copy through `dev_ptrs[1]` into one
  row, the member of no rows into one row, `dev_ptrs[None, 1]`,
  `dev_ptrs[1, None]` and `dev_ptrs[None, 1, 2]` into `[1, 2, 8]`, the value
  of `[2, 1, 8]` into one row, and `dev_ptrs[1, :]` into one row; their counts above are what they stored
  before the refusals. Scalar-selected copies also check for independent
  coordinates on non-singleton axes. Under dynamic
  shapes an argument's extent is a symbol of the trace, also where
  `hl.specialize` fixes it, and these copies are not refused: the 1 x 2 table
  into `[1, 1, 4]`, the plain copy through `dev_ptrs[1]` into one row and the
  member of no rows into one row were launched there too, with the counts
  above, under the positional walk (the walk by dims stores the last two at
  the destination's own rows). One case is apart: where `torch.compile`
  renders the kernel into a graph, a dim whose size is a number in the graph is a number of the
  trace. Into a graph without a symbolic size or stride the kernel is
  rendered with the binding's guards, and the two copies are refused as under
  static shapes. Into a graph with one it is rendered without the guards, a
  number of the trace is not the size of every call, and nothing is refused
  (rendered: the loop over both entries of the 1 x 2 table into `[1, 1, 4]`,
  and the store at row 0 of one row). A table
  extent that is not the longer, a table extent of one over a destination dim
  without elements, a value of another rank than its selection in the loop, a
  number inside its dim, a destination dim without elements in the walk, and a
  tile, a part or a tensor of indices of the table at a full dim's place are
  stored as they were. At a destination dim without elements the store
  stands under that dim's mask, which never holds: rendered and run thread
  by thread on a CPU, a 1 x 1 table into `[1, 0, 8]` and the copy through
  `dev_ptrs[1]` into a destination of no rows store nothing.

  A kernel that stores through a stack tensor under an `extra_mask` reaches no
  copy of a load through a table: it compiles in listed forms alone, and three
  refusals by name keep it from the copy (`_unlisted_access` in
  `helion/_compiler/cute/view_ops.py`): "an access through a stack tensor
  without an extra_mask", which the copy's own load by a subscript is and
  which is asked first, "a load through a pointer table" for one under an
  `extra_mask`, and the store into a tensor of a load through one loaded
  address as it is loaded.
- Since: On `main` at `6972d8c3b` when this entry was added.
- Why deferred: The copy's lowering (`_codegen_cute_store_stack_load` in
  `helion/_compiler/cute/memory_ops.py`) loads where it stores, compares no
  extent of the table with the destination's, and finds launch axes by
  length; its repair is a series of changes with tests of their own, a
  project of its own. The two refusals above take what two numbers of the
  kernel settle: the loop's second extents, which meet by position where the
  value has the dims of its selection, and a number that the table's subscript
  has at a full dim's place. Refusing the other extents that a kernel's
  numbers prove wrong is a redesign of that lowering, not a local
  correction. And the numbers are not every
  call's: under dynamic shapes they are sizes of a call, and into a graph that
  keeps a size or a stride symbolic Inductor renders the kernel without the
  binding's guards (`helion/_compiler/_inductor/template_buffer.py`), where a
  part's bound, a loop's length and a made tensor's size are numbers of the
  trace at the placeholder's value, so a comparison there refuses kernels that
  the graph's other calls run right; the two refusals judge nothing there.
  The walk maps the two subscripts onto each other by dims; what it and the
  loop both lack is a launch axis that a dim owns whatever its length: a dim
  finds its thread axis by its length in the copy, in a store through a table
  and in the members' dims of every lowering of a stack tensor, and the check
  that refuses one block on two axes of an ordinary tensor
  (`check_repeated_block_ids` in
  `helion/_compiler/cute/repeated_block_ids.py`) leaves stack tensors out.
  Storing the value where its load stands, which would end the reads at the
  store, the dropped masks and the dropped bound, hands the copy to the store
  that every other load takes, on those axes: it changes the generated code
  and the launch of copies that are right today, and a table whose two dims
  have one length, the 4 x 4 table of `test_stack_load_2d_dev_ptrs` among
  them, is copied right only because the loop runs the table's second dim
  apart. Judging that takes the CuTe lanes and timings of its own. Where an
  entry of the table points is a value of the run, which the backend cannot
  read when it compiles, so no rule over the copy's form settles the entries
  that point into the destination. The slice of a stack tensor at a value of
  the device has its lanes from the mask of the subscript, which the
  subscript of every tensor shares: a slice with bounds has its block's term
  there and none for the extent, so a term for it changes the generated code
  of every kernel that holds one, the ones whose slices stay inside their
  tensor among them.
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
  host control-flow joins. A CPU factory may precede a CUDA kernel.
- What is wrong: with a nonempty CPU allocation made by
  `torch.empty(2, pin_memory=True)`, native `is_pinned()` and
  `is_pinned(device="cuda")` return true. The installed FakeTensor reports
  false. The explicit `device="cpu"` query returns false on both.
  A CUDA writer selecting two 128-word rows for a pin and one otherwise
  writes only one row when bound on PyTorch 2.13 or 2.17. On 2.17,
  `torch.arange(2**53, 2**53 + 3, dtype=torch.float32, pin_memory=True)`
  has four native elements and three under FakeTensor. The 2.13/2.14
  fake rejects that factory. Its direct storage pin query can also
  refuse the internal Meta `aten.set_.source_Storage` operation,
  which 2.17 accepts.
- Since: reproduced on main at `38ba5406a` and `a283b7ae2`.
- Why deferred: pinning is an allocator property shared by aliases.
  Changing the pinned range’s fake length alone also changes programs
  that currently return the correct result. For that same range `p`,
  `1 if p.numel() == 4 and not p.is_pinned() else 2` gives two natively
  and with the original fake. A GB300 trial that first required installed
  admission and rebuilt a four-element pinned fake gave one, losing 128
  written words in both a direct kernel and an opaque host helper.
  A program that queries allocator state keeps the installed fake.
  An incoming allocation or an unrelated factory can still have an
  incorrect pinned bit during earlier host type propagation. A general
  repair needs a storage-level allocator contract for joins, views,
  sparse layouts and the queried accelerator.
- Pinned by: `test/test_fake_tensor.py::test_host_arange_preserves_installed_pinned_factory_behavior`.

## host-factory-default-device-can-differ-from-the-binding-device

- Area: device selection for an ordinary host-side PyTorch factory in a
  Helion kernel whose first device-bearing argument is nested.
- What is wrong: call a kernel with `((cuda_backing,), carrier)`, where
  `carrier` is a top-level tensor. Write two rows to the CUDA backing
  when `p.device.type == "meta"` and one otherwise, after
  `p = torch.empty(4)` in host code. The compiler types `p` on CUDA,
  but the emitted factory uses `carrier.device`. A Meta carrier
  returns a Meta tensor and writes one row instead of two. A CPU carrier
  returns a CPU tensor and a CUDA carrier returns a CUDA tensor. Both
  one-row controls are correct.
- Since: reproduced on main at `a283b7ae2` on a GB300. With 128
  columns, the Meta run leaves exactly 128 expected words untouched.
- Why deferred: moving the default to the nested launch input changes
  the observable device of currently working CPU and Meta allocations.
  Typing all factories on the secondary tensor instead needs the
  secondary device reflected in cached host decisions. The same binding
  currently accepts equal-shape CPU and Meta carriers. Host factory
  device choices also feed standalone output allocation and Inductor's
  host-device read tracking. A named fresh range in a host shape
  computation can supply its actual extent when placement changes.
  A helper that forces a backed input size to a Python index can prevent
  binding before a device launch. On `2ef1ac46b`, a helper returning
  `torch.empty(operator.index(x.size(0) + p.numel()) // 3)` rejected
  a dynamic six-element input. Reusing a speculative six-element
  hint on a nine-element input missed 128 words on GB300. Preserving
  this ordinary refusal requires no extra execution of the helper.
- Pinned by: manually run the two-row `torch.empty` case above with
  an eight-row backed CUDA buffer. The adjacent range case is
  `test/test_grid.py::TestGrid::test_host_arange_uses_the_extent_of_the_emitted_factory`.

## host-range-rank-changes-can-leave-device-indexing-specialized

- Area: device indices of a host tensor allocated from a range's whole
  shape when a PyTorch caller override changes the range's rank.
- What is wrong: let `p = torch.arange(2**53, 2**53 + 3,
  dtype=torch.float32, device=x.device)`, create
  `y = torch.full(p.shape, -73, dtype=x.dtype, device=x.device)`, then
  perform `y[..., c] = 17` in `hl.tile(y.size(-1), block_size=1)`.
  A normal first call binds a one-dimensional device index. A subsequent
  call on that binding under a TorchFunctionMode that returns a 2×3
  range still writes just the first row. Three of six live GB300
  words retained the sentinel. The normal first call on main left one
  of its four live words unchanged.
  A constexpr choice between this variable-rank allocation and a
  fixed-shape allocation retains the same restriction. For the selected
  variable allocation, eight fixed-grid writes of
  `p.numel() - 3 * y[..., 0].numel()` all correctly returned zero
  on main under the 2×3 override. Tracking the host count while
  dropping the possible device-index rank produced eight threes.
  A separate one-axis target `for (t,) in hl.tile(p.shape, block_size=[1])`
  also keeps the bound rank. Main wrote three of four guarded words.
  Writing an explicit one-axis extent `(p.numel(),)` allowed the
  scalar host read to supply all four words in the checked compiler.
- Since: reproduced on main at `7cb34b62a`.
- Why deferred: device rank determines the axes represented in the
  generated addressing and ellipsis expansion. Supporting a changing
  rank requires a distinct device specialization or rank-polymorphic
  address lowering. The named host extent correction preserves the
  existing device-indexed whole-shape program. A whole-shape allocation
  used only for a host scalar size query can read its actual result.
- Pinned by: none for index rank. The maintained host-range caller-mode
  test checks the scalar metadata case and its untouched guard words.

## host-range-with-variable-placement-can-set-a-static-device-allocation-width

- Area: register-local tensors made by `hl.full` or `hl.zeros` in a
  device loop that obtains a static dimension from an emitted host range.
- What is wrong: pass a CUDA output as `(out,)` and a separate CPU or
  Meta tensor as `carrier`. Set `p = torch.arange(2**53, 2**53 + 3,
  dtype=torch.float32, device=carrier.device)`, then `n = p.numel()`.
  In `for t in hl.tile(8, block_size=8)`, store
  `torch.sum(hl.full([t, n], 1, dtype=out.dtype), 1)` into `out[t]`.
  The CPU range has four elements, but the static device tile can have
  three columns. All eight live sums are three. The Meta range has
  three elements and all eight sums are correct.
- Since: reproduced on main at `2ef1ac46b` on GB300. Both placement
  controls retained their complete programs and all backing guards
  after the host-range correction.
- Why deferred: a device-local allocation needs a fixed register layout
  when its kernel is compiled. The emitted host range can subsequently
  select either width through a secondary device. Compiling an
  unconditional four-column tile changes the working Meta program.
  Specializing a device register allocation on that emitted value
  needs a launch-time variant or a layout that masks unused capacity
  throughout its consumers. A local device factory that directly reads
  `p.numel()` or its named width also remains on the installed path.
- Pinned by: manually run the eight-sum fixture above with a
  16-element output initialized to -73 and inspect its untouched suffix.

## host-arange-out-can-misrepresent-caller-storage

- Area: host `torch.arange(..., out=destination)` with mutable CPU or
  CUDA storage, notably overlapping views and dynamic shapes.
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
- Why deferred: the mutable operation must preserve the caller’s object,
  storage, layout, constants and warnings on both successful and rejected
  calls. Arbitrary CPU arguments may already be pinned; see
  `host-fake-tensors-lose-pinned-cpu-allocation-state`. An experimental
  corrected shape for a pinned `(2, 2)` output turned
  `1 if p.ndim == 2 and not p.is_pinned() else 2` from a correct two-row
  writer into one row, with 128 wrong words. With a first argument on
  CUDA, equal-sized secondary CPU and CUDA destinations reuse one bound
  kernel. A device-dependent layout correction then produced different
  results according to which destination was bound first. Adding an
  allocator-mode guard also made an existing warmed CUDA binding miss
  the cache during `torch.compile(fullgraph=True)` with
  `torch_compile_fusion=False`. Main captured and ran that same program.
  A repair therefore also needs destination-aware cache and capture
  behavior, plus runtime layout handling when the eventual size can fit
  or resize a symbolic output.
- Pinned by: `test/test_fake_tensor.py::test_mutable_arange_keeps_the_installed_value_and_layout`.

## host-range-metadata-in-general-python-can-retain-the-fake-count

- Area: range-dependent host control, opaque collection results and tensor
  metadata that feeds a CUDA program.
- What is wrong: let `p = torch.arange(2**53, 2**53 + 3,
  dtype=torch.float32, device=x.device)`. A Python helper returning
  `tuple(range(p.numel()))` can expose its three fake entries to the
  compiler even though its real result has four. Reading the final
  member in a fixed eight-word writer returns two instead of three.
  Selecting `x if p.numel() == 3 else x[::2]` can likewise bake in the
  first stride. A four-lane sum of the selected view and the original
  input had three wrong values.
- Since: reproduced on main `03d1bdecc` on GB300.
- Why deferred: a general correction has to preserve the executed
  choices of Python helpers, aliased storage, rank-changing views and
  caller modes across binding reuse. A trial that specialized a count
  on CUDA fixed the two-view sum but kept four after a conditional
  reassignment and after a caller resized the range to two. A warmed
  caller mode returning three also wrote a fourth word. Treating all
  observable layouts as runtime values made a previously valid
  rank-changing conditional read dimension one of a vector. The
  bounded shape correction leaves these host programs on the
  installed compilation path. Handling their full effects and
  specialization is a separate compiler project.
- Pinned by: `test/test_grid.py::TestGrid::test_a_range_dependent_host_assignment_keeps_its_executed_length`
  covers the working conditional reassignment. The two incorrect
  numerical examples above were run separately.

## host-subscript-short-of-the-tensors-rank-is-an-internal-error

- Area: host tensor subscripts that still reach device padding. These
  include indices returned by calls, record and container selections,
  rebound or mutated arguments, scalar index tensors, data-dependent
  boolean masks and expressions outside the proven integer subset.
- What is wrong: on a matrix, `coordinate = (0,) if choose else (1,)`
  followed by `row = x[coordinate]` ends in an internal error at bind.
  Padding constructs a tuple containing the selected tuple and a trailing
  slice. In a root header it can change a basic row into an advanced
  selection with extent one instead of the matrix width.
- Since: padding a lone index dates to "Support tensor value assignment in
  subscript indexing (#3324)". A direct integer, native integer math,
  a tensor's shape field or non-scalar integer index at the first
  direct host lookup, and
  a once-bound tuple of basic coordinates now keep Python's indexing.
- Why deferred: for more general computed keys the traced Python value
  can differ in kind from the value returned at the next call. An integer
  and a boolean can compare equal and index tensors with different ranks.
  A top-level tuple and a list have different semantics. A symbolic
  integer selected by general control flow can also acquire an unbacked
  sample index of 8192 even when its actual values fit a short axis;
  a scalar selected from two integer literals has a safe row witness.
  A tensor argument observed after a host metadata mutation needs an
  appropriate per-call rank and dtype proof. An opaque helper that
  conditionally squeezes a one-element input index can switch advanced
  selection to a scalar view. Even a native squeeze can be a no-op at
  bind and change rank on reuse with another integer axis. Its earlier
  layout evidence cannot establish the new rank. Even a starred
  expansion can invoke a user iterator and change that rank. Scalar
  index tensors may
  require a host scalar read, and boolean masks have a data-dependent
  shape. Index calls such as `idx.unsqueeze_(0)` can mutate storage or
  rank if visited again during augmented assignment. General admission
  requires tracking kind, dimensions and effects at each host use.
- Pinned by: `test/test_host_tensor_slices.py::
  test_computed_host_tuple_index_still_requires_index_kind_provenance`.

## host-comparison-record-length-uses-the-representative-arity

- Area: ordinary host `min` and `max` over records of unequal length
  used to size an allocation or a device grid.
- What is wrong: with `p = 0 if choose else 2` and
  `record = min((p, True), (1, 0, 0))`, a host allocation of
  `len(record)` takes sizes two and three on the two calls, while a
  one-element tile over that size launches three programs on both.
- Since: reproduced on main at `64b6f8405`, before the change to host
  tensor subscripts.
- Why deferred: the comparison selects an entire record by runtime
  lexicographic order, and its arity and projected fields can vary
  together. A correction has to preserve previously valid ordinary
  uses and propagate the actual host result into shape and launch
  arguments. A representative chosen during binding cannot establish
  either. This affects general Python call and collection inference
  across the backends, beyond basic host tensor indexing.
- Pinned by: none.

## device-selected-host-tensor-metadata

- Area: Triton and CuTe device control flow selecting a host tensor reference from different
  sources, followed by a metadata query on the selected reference.
- What is wrong: for a static-shape kernel, two views of shape `[16, 4]`
  with column strides 2 and 4, and an output of 16 elements:

      for rows in hl.tile(x.size(0), block_size=8):
          src = x
          if rows.begin > 0:
              src = y
          out[rows] = x[rows, 0] + src.stride(1)

  The expected stride contribution is 2 for the first tile and 4 for the
  second. The branch produces an SSA tensor with no unique host origin.
  The stride query sees the layout of that temporary. On the CPU Triton
  interpreter the emitted branch also referenced an undefined
  `_host_tensor` and the kernel failed to launch. Accessing the selected
  tensor as a memory operand is refused with `TypeInferenceError`.
- Since: reproduced on main at `765934824`. A single dominating binding used for storage and metadata now keeps
  the layout of its source.
- Why deferred: a device-selected reference needs the selected pointer
  and its layout to flow through device branches or loop state. Each load,
  store and metadata query must agree on that selection, including under
  dynamic shapes. Existing device tensor arguments each name one host
  expression. A local alias rewrite cannot implement this representation.
- Pinned by: `test/test_device_host_tensor_alias.py::test_an_unproven_branch_does_not_acquire_a_storage_reference`
  checks the explicit refusal of a dynamic memory operand. The metadata query above was run separately.

## torch-compile-names-no-argument-for-a-host-branchs-pick

- Area: `torch.compile` of a kernel call, every backend whose calls are
  captured as the kernel's higher-order op: the arguments that the capture
  reports as mutated (`mutated_inputs`,
  `helion/_compiler/_dynamo/variables.py`).
- What is wrong: a kernel whose host code picks, in a branch, the tensor
  that it stores into:

  ```python
  import torch

  import helion
  from helion._compiler._dynamo.variables import infer_output_spec
  from helion._testing import cpu_render_target
  import helion.language as hl


  @helion.kernel(backend="triton")
  def into_a_branch(
      x: torch.Tensor, given: torch.Tensor, fresh: bool
  ) -> torch.Tensor:
      out = torch.empty_like(given) if fresh else given
      for tile in hl.tile(out.size(0)):
          out[tile] = x[tile] + 1
      return out


  x = torch.zeros([8])
  with cpu_render_target():
      spec = infer_output_spec(into_a_branch, (x, x.clone(), False))
  print(spec["mutated_inputs"])
  ```

  prints `[]` (run on a CPU) for a call that stores into `given`. The
  capture finds the argument behind a written host tensor by the identity
  of its traced storage, and a branch's pick is traced with a storage of
  its own. Functionalization clones the arguments that the capture names
  and takes a call that names none for free of effects. So a compiled
  function that calls such a kernel for its store alone holds no call of
  the kernel after functionalization, and one that reads the kernel's
  result runs the kernel on the graph's own buffer for `given`, with no
  clone: the store goes into the caller's tensor without the graph knowing
  (both measured on a CPU, in the graph that is handed to Inductor).
- Since: on `main` when the entry was added; reproduced at `be6510b7b`.
- Why deferred: naming every argument that a pick may be makes each of
  them a written argument at every call. The kernel then runs on clones
  that are copied back also where the call's branch picks another tensor,
  a returned pick is no longer the caller's tensor, and a pick between two
  arguments in one storage has to be refused. That alters the results and
  the copies of compiled functions that work today, in the `torch.compile`
  integration, and has to be judged there.
- Pinned by: `test/test_cute_output_in_operand_memory.py::
  test_inductors_render_of_an_output_that_a_host_branch_picks_carries_the_guard`
  (the empty `mutated_inputs` of a grouped worklist kernel; CuTe's render
  of such a kernel for Inductor does not take the pick for apart from the
  tensors it loads).

## precompile-released-process-group-identity

- Area: POSIX autotuning, between a compiler worker's release by the
  precompile queue and the completion or cancellation of its future.
- What is wrong: The future retains the numeric group ID after its worker
  has been reaped. If the group has also finished, the system may assign
  that number to a different process group. Two paths can signal it:
  cancelling the released future, and completing one whose exit status
  was taken by another reaper when its compile result failed or was
  missing. The latter also runs when SIGCHLD is ignored. Either signal
  can reach processes outside this compile. On Linux
  at `6c1191562`, a real worker that started no grandchildren was joined
  and released. With the group-signal function replaced by a recorder,
  cancellation still requested the original numeric ID. No group was
  signalled in this check.
- Since: `8eec2eff2` (#4891).
- Why deferred: A fix needs ownership of the process group from launch
  through the final cleanup decision, across both fork and spawn workers.
  The queue currently releases completed worker descriptors before starting
  another compile. Multiprocessing can also reap children during a new
  process start, and callers can ignore SIGCHLD or reap a child themselves.
  Merely postponing the queue's own wait cannot keep the identity alive in
  those cases. Changing the worker lifetime requires preserving bounded
  descriptors, parallel queue scheduling and cancellation of live compiler
  descendants across these existing entry points.
- Pinned by: in `test/test_precompile_shim.py`, the live-grandchild
  cancellation test covers a group with a surviving member.
  `test_child_without_an_exit_status_is_dropped_unclosed` records the
  cleanup signal requested during ordinary completion after an outside
  reaper consumed the exit status. The numeric-ID reuse window has no
  direct test.

## render-timeout-signals-a-reaped-group

- Area: the render pool's timeout branch (`RenderFuture.wait`), fork mode
  on POSIX: CuTe candidates and, on NVIDIA GPUs, the built-in Triton
  backend's.
- What is wrong: a render worker that passes its deadline is sent
  SIGTERM and waited for up to 10 seconds with
  `render_pool._wait_for_exit`, which reaps it as soon as it has exited.
  Its process group is then sent SIGKILL (`signal_process_tree`), for
  what the worker started and left in the group. When the worker went at
  the SIGTERM and nothing is left in its group, the reap has freed the
  group's ID before that SIGKILL, and the system may have given the
  number to a new process group, which `os.killpg` then signals. The
  window is the time between the reap and the SIGKILL, and takes the
  process IDs to wrap around to the worker's within it; it was read from
  the code and not reproduced. The precompile queue's timeout branch has
  the same sequence (`precompile-released-process-group-identity` holds
  the queue's other paths to a freed group ID).
- Since: `f26cff520` (#4085) for CuTe; "[autotuner] Render Triton
  candidates in forked workers ahead of precompiles" brings Triton's
  render timeouts to the branch.
- Why deferred: the wait has to see that the worker exited without
  reaping it, so that the worker's ID holds the group's number until the
  last signal is sent, and `process_exited`, which every bounded wait of
  the autotuner polls, reaps through `multiprocessing`. The benchmark
  worker, the precompile queue and the render pool each have their own
  kill-and-reap sequence; the maintainer decided that they are unified in
  one helper that owns the group from launch to the last signal, after
  the Triton render workers have landed, and that this fix goes there
  instead of into each sequence beforehand.
- Pinned by: none. Of the render pool's timeout tests
  (`test/test_autotuner_render_pool.py`), one has a worker whose
  descendant ignores SIGTERM and keeps the group alive at the SIGKILL;
  the others have a worker that goes at the SIGTERM and leaves nothing
  in its group, the sequence above without the reuse of the ID.

## render-history-changes-source

- Area: code generation for kernels bound with `static_shapes=False`
  (`CompileEnvironment.resolve_broadcast_dim`,
  `DeviceFunction.tensor_size`), every backend; read by the autotuner,
  which times one render of a config and runs another.
- What is wrong: the source a config renders to depends on what the bound
  kernel rendered before. A render that compares a size with 1 records the
  answer in the shape environment, and a later render emits the constant
  where the earlier one passed the size as an argument. For

      out = torch.empty_like(x)
      for tile in hl.tile(x.size(0)):
          scale = bias.size(0)
          out[tile] = x[tile] * scale + bias[tile]

  with `x` of 256 elements and `bias` of one, the first render of a config
  on a fresh binding passes `bias_size_0` to the kernel and casts it, and
  the render of the same config after any other render has `symnode_0 = 1`
  and no such argument (Triton, H200, at a1a127c35). Both are right for the
  bound arguments, and the guard is published before either runs. But the
  autotuner's timing of a candidate is of the source its render produced
  then, and the selected config can be rendered again before it runs, so
  the source that was timed need not be the one that runs. It is rendered
  again where its compiled kernel is no longer cached: Triton's ephemeral
  compile cache drops the winner's entry when the search ends
  (`finalize_ephemeral_cache`), which is the case above. It is also
  rendered again where its source came from a render worker of a backend
  whose renders register specializations (CuTe). Where the timed kernel
  stays in the compile cache (a config that CuTe rendered in the parent,
  or one that Triton loaded from a render worker's source), it is the one
  that runs.
  A render worker's source is the render in the parent's state at the
  worker's fork, and what the worker's render records is lost with it. The
  parent's state therefore stays where it was while workers render, and
  the render of the selected config after the search gives the source that
  was timed, unless the parent rendered a config itself in between: a
  batch of one config (which gets no workers), a config whose worker
  failed, timed out or could not be forked, and every config once the
  workers are off for the kernel.
  `render_pool.RenderAhead` can hand out a worker's source only when it is
  the one the parent would render at that point (`shape_state`,
  `render_pool.shape_env_state`), for a consumer that keeps the kernel it
  loads from that source. The Triton search asks for it: a config whose
  worker source is not that one is rendered in the parent, so a batch has
  the sources, and the parent the state, of a batch rendered in turn
  without workers, and workers add nothing to the gap there. The CuTe
  search does not ask for it, because
  every config the parent then rendered itself would move the state under
  the sources already timed. That check also counts the reduction blocks a
  render allocates with static shapes (Triton's tensor-descriptor check,
  for a slice of size 1) as a precaution: a later render of
  `out[tile, :, :] = x[tile, :, :]` with `x` of shape (256, 1, 64) has the
  same source with and without that block (Triton, H200, at 29c1bc1f2).
- Since: on `main` when the entry was added.
- Why deferred: making a render independent of earlier ones means
  resolving size-1 comparisons the same way on every render (replaying the
  recorded replacements before the first, or undoing them after each),
  which changes the generated code of every `static_shapes=False` kernel
  that compares a size with 1, on every backend; judging it takes
  measurements of its own.
- Pinned by: none. The check that
  keeps the render pool from handing over such a source is pinned by
  `test/test_render_worker_sources.py::TestRenderWorkerSources::test_workers_give_the_sources_of_a_batch_rendered_in_turn`
  (the three workers forked before the first render resolved the size are
  stale): it pins the change of the shape state, not that of the source.

## precompile-reap-has-no-deadline

- Area: the precompile queue's reaps of the children it kills or waits
  for (`PrecompileFuture.cancel`, the timeout branch of
  `PrecompileFuture._mark_complete`, and `PrecompileFuture.__call__`, which
  the baseline precompile uses), fork and spawn mode, every backend with a
  precompile pool.
- What is wrong: after it kills a child's process group with SIGKILL, the
  parent reaps the child with `process.join()` and no timeout
  (`PrecompileFuture.cancel`, the timeout branch of `_mark_complete`). The
  join returns once the kernel has torn the child down. A child that stays
  in an uninterruptible state (a device driver that does not finish its
  teardown) is never reaped, and the search hangs in the join, past every
  autotune timeout and budget and with no message that the reap stalled
  (the timeout branch, with failure reports on, has warned "SIGKILL
  required" before; `cancel` says nothing).
  The joins that are given a timeout above zero do not bound the wait
  either: `process.join(self.seconds_left())` in
  `PrecompileFuture.__call__` and `process.join(10)` after the SIGTERM of
  the timeout branch.
  `multiprocessing`'s `Popen.wait(timeout)` waits that long for the
  child's sentinel only; once the sentinel reads end-of-file it calls
  `waitpid` without `WNOHANG`, unless the timeout is zero (CPython 3.13,
  `multiprocessing/popen_fork.py`). A
  child that has closed its descriptors and is still in teardown holds
  that call, for any timeout above zero. A spawn-mode precompile child
  runs the kernel on the device. A fork-mode child never touches the
  driver, but it can stall in uninterruptible I/O (the `fsync` of its
  result file in `_write_result_file`), which holds the reap after
  SIGKILL in the same way.
  The benchmark worker bounds the same wait
  (`benchmark_worker._wait_for_exit`, whose docstring records a teardown
  that held such a `waitpid` for over a minute on a loaded GPU): it polls
  instead of blocking, refuses another worker while the killed one's
  sentinel stays open, and otherwise starts one beside it after a further
  bounded wait, with a warning. The render pool bounds its workers' reaps
  too (`render_pool._wait_for_exit`, `RenderFuture._reap_killed`): a
  worker holds no device state, so one that outlives its kill is given up
  with a warning and taken off `multiprocessing`'s list of children,
  which its exit hook joins without a deadline.
  The timed join is reproduced with `multiprocessing` alone: a fork child
  that runs `os.closerange(3, 256); time.sleep(2)` holds the parent's
  `process.join(0.5)` for 2.0s (CPython 3.13.17). A child that stays
  stuck after SIGKILL was not staged; that part is from reading.
- Since: on `main` when the entry was added.
- Why deferred: a deadline on the reap needs a policy for the child that
  outlives it, and a timeout on the joins is not one (see above): the
  wait has to poll without blocking, as the benchmark worker's does. The
  child's process object cannot be closed while it lives, it may still
  hold device memory, and the queue would have to track it and decide
  whether to start further precompiles beside it (the benchmark worker
  does both, depending on the child's sentinel).
  That is a redesign of the queue's accounting of its children and a new
  behavior of the search, which is the user's decision.
- Pinned by: none.

## metal-loop-counter-overflows-int

- Area: the Metal printer (`helion/_compiler/metal/msl_ast_walker.py`), every
  `range` / `tl.range` loop it emits: rolled reductions (`reduction_loops`)
  and device loops. The rolled `torch.topk` refuses a static extent whose
  loop would pass `INT_MAX` and does not roll a symbolic one.
- What is wrong: each loop's counter is a signed `int`
  (`for (int {var} = {start}; {cond}; {var} += {step})`). A loop whose last
  trip ends at or past 2**31 increments the counter past `INT_MAX`, which is
  undefined behavior in MSL. A rolled row sum over
  `torch.empty(1, 1, device="mps").expand(1, 2**31 - 1)` with
  `block_sizes=[1], reduction_loops=[128]` renders, on `main`,
  `for (int roffset_1 = 0; roffset_1 < 2147483647; roffset_1 += _REDUCTION_BLOCK_1)`,
  whose last `+= 128` takes `roffset_1` from 2147483520 to 2**31. Metal
  configs have no `index_dtype` to widen it.
- Since: on `main` when the entry was added.
- Why deferred: the counter's type is shared by every loop the printer emits,
  so a wider or unsigned counter changes the generated code, register use and
  timing of every Metal kernel with a loop, including descending `hl.grid`
  loops that need a signed counter; judging it takes Metal-wide measurements.
- Pinned by: none.

## cute-launch-takes-another-element-type

- Area: the CuTe launcher, for a launch through the host function of a
  bind (what `BoundKernel.compile_config` returns) on a tensor of another
  element type than the bind's. A call of the kernel binds the other type
  anew and does not reach it. A masked 256-row offset pair opened by a
  separately keyed plain integer checks every tensor argument at entry to
  the raw compiled host function when its config carries
  `tcgen05_grouped_specialized_int=True`. Explicit unmarked configs keep
  their earlier launch treatment.
  The launcher compares a tensor with the
  type its kernel was compiled for where the kernel names the tensor and
  the type (`launcher._validate_compiled_dtypes`): in the operand, output
  and auxiliary plans of the tcgen05 matmul family, in seven attention
  plans (`helion_flash`, `helion_flash_row_mma`,
  `helion_small_biased_attention`, `helion_flash_gated`,
  `helion_flash_gated_row_mma`, `helion_flash_bwd`,
  `helion_flash_bwd_row_mma`) and in what two native modules state
  themselves (the raw warp TF32 kernel's of its four tensors, the flat
  grouped template's of its bias). A tensor whose type neither a plan
  nor its module's statement names is not compared:
  - in the tcgen05 matmul family, every tensor but the ones that an
    operand plan, an output descriptor, the TensorMap of an auxiliary
    input or such a statement names. Among them: an output that a kernel
    stores without a descriptor; an input of the epilogue that a kernel
    reads without a TensorMap; the operands of a kernel that takes them
    through scalar producers, without TensorMaps (the one that was
    measured has no list of plans at all); and, of the integer tensors
    that a grouped plan names itself without a type, its layout and the
    N and K sizes of a kernel that has them. The launcher reads each of
    those itself and takes a tensor of int32 or of int64 for it,
    whichever the bind's was (`_tcgen05_grouped_static_layout_arg`,
    `_tcgen05_grouped_static_size_arg`). A layout is held to the bind's
    type in the launches that
    cute-grouped-launch-reads-offsets-of-another-integer-type lists: a
    worklist whose plan names the type (`device_layout_dtype`, including
    1-CTA M,N, unpadded-offset, `GROUPED_MAILBOX` CLC, grouped dual-B, and
    narrow-carrier worklists),
    an N,M worklist on the 64-row source
    tile, and what the launch's guard compares. The two tables of external
    direct pointers are not among them: the launcher holds them to int64
    and int32 on every such launch
    (`_tcgen05_grouped_external_direct_metadata_args`). Nor are the two
    destinations and the two tables of a grouped worklist that places its
    rows, which stores without an output descriptor: the launcher holds
    both destinations to the element type the kernel was compiled for
    and both tables to int32 on every such launch
    (`_validate_tcgen05_grouped_placed_rows`);
  - of an attention kernel whose plan is compared, every tensor but the
    ones that the comparison reads. It reads the query, keys, values and
    output; of a forward kernel also, where its plan names them, a bias,
    the log-sum-exp output, the row maxima, the ALiBi slopes and the
    inputs of a row epilogue; of a backward kernel the nine tensors of
    its plan. Among the others are the integer tensors (the document ids
    and the row bounds that a fused forward plan names, each of which
    may be of either of two integer types; the tables of a flex kernel;
    the tensors that the gate of a gated kernel reads, which no plan
    names, such as the sequence offsets of
    `examples/jagged_hstu_attn.py`, int64 in the bind that was
    rendered), a floating-point tensor that a gate reads (by reading the
    gated writer, a gate loads floating-point elements as well as
    integer ones), and the auxiliary buffers of a flex kernel;
  - the tensors of the kernels of eleven other plan kinds: eight of the
    26 in the registry of host wrapper emitters (`HOST_WRAPPER_EMITTERS`)
    when this entry was written, and the three that the SM120
    block-scaled and attention lowerings have added since,
    `block_scaled_warp_mma_sm120`, `nvfp4_attention_sm120` and
    `bf16_kv_attention`. Those three are in none of the kind sets
    whose tensors a launch compares (`TCGEN05_OPERAND_PLAN_KINDS`,
    `ATTENTION_PLAN_KINDS` and `ATTENTION_BACKWARD_PLAN_KINDS` of
    `helion/runtime/cute/launch_descriptor.py`), so the gap reaches
    their tensors by the code; no kernel of any of them was rendered
    for this entry. The plans of the eight name tensors and no type, or no
    tensor, but for the layouts that the block-scaled plans named below
    record and the types that the guard of a grouped output names (the
    `helion_mma_dag_alias` item). Each of the eight, with
    the function under `helion/_compiler/cute/` that writes its plan,
    and among the tensors that the plan names:
    - the two operands and the output: `helion_warp_mma_gemm`
      (`codegen_warp_mma_gemm`; also the inputs of its epilogue, and by
      name the offsets of a grouped kernel) and `gathered_mma_tma`
      (`emit_gathered_mma_region`);
    - operands, scales, output and workspace, and the types that the
      kernel rounds in (`round_dtypes`): `block_scaled_mma`
      (`to_wrapper_dict`). A batched plan of this kind also records the
      element type and the layout of every tensor of the caller's that
      it names (`batch_operand_layouts`; not its workspace, which the
      host allocates), and so does the plan of one NVFP4 product
      (`operand_layouts`); the wrapper refuses a launch in which one of
      them differs. The tensors of one MXFP8 product, whose plan records
      no layout, are what is still launched in another element type;
    - the tensors of its TensorMaps: `helion_paged_attention`
      (`codegen_paged_attention`) and `helion_mma_dag_tma`
      (`tma_wrapper_plan`), the second with each element's size in
      bytes;
    - every tensor of its program: `helion_mma_dag_alias`
      (`mma_dag_alias_plan`). One plan of this kind does name types:
      the one that guards the output of a grouped schedule at the launch
      (`grouped_sink_alias_plan`) names the type of every tensor that
      the kernel loads and of the output, and the guard refuses a launch
      on another (`_check_compiled_layout`,
      `helion/runtime/cute/host_wrappers/mma_dag.py`), but for a loaded
      tensor of a narrower signed integer type and for the worklist's
      own layout. Behind that guard the operands and the output of a
      register-MMA row union and the output of a dense one are compared,
      whatever their own plans name;
    - no tensor: `helion_mma_dag_fixup` (`codegen_mma_dag_tcgen05`) and
      `helion_register_subblocks` (`codegen_register_subblocks`);
  - the tensors of a kernel of any family that has no wrapper plan and
    states nothing of its tensors: it is compared with nothing. Beyond
    the GEMM with scalar producers below, no such kernel was measured.
- What is wrong: the host function launches the tensors it is handed
  without a rebind. The launcher builds their pointers and the wrapper's
  schema from their own element types, while the kernel's MMA, its
  shared-memory tiles and its copies are of the types that the bind
  compiled. Measured on a CPU, where a launch is marshalled and its
  wrapper compiled, with a tensor of another element type and the same
  sizes in the place of one of the bind's: an FP16 tensor for a BF16
  one, unless a line names another pair. Nothing was launched, so what
  such a launch computes on a device was not measured. "The same PTX"
  below is a comparison line for line with three names masked: the
  launch's, the kernel's and the sizes of the byte arrays.
  - A tcgen05 GEMM whose plans hold an operand plan and no output
    descriptor: `plain_mm_into` (`helion._testing.cute_dense_tcgen05`)
    bound on BF16 tensors, `a` of [4096, 1024], `b` the first four
    columns of a [1024, 8] tensor and `out` of [4096, 4], under the
    modelled GB300 (`gb300_target`) and the bind's default config. Its
    host function, handed an FP16 `out`, issues a launch that is
    marshalled and compiles to the same PTX as the bind's own launch
    (822 lines): that kernel stores BF16 encodings, here into an FP16
    tensor, and nothing is raised. An FP32 `out` stops the wrapper's
    compile ("`copy` currently only supports equal source and
    destination element type bit width").
  - A tcgen05 GEMM with scalar producers, which has no list of plans:
    the same kernel bound on BF16 tensors, `a` of [512, 256] (a
    [512, 257] tensor without its first column: off the 16-byte rule of
    a TensorMap), `b` of [256, 512] and `out` of [512, 512], under the
    modelled B200 (`tcgen05_target`) and the bind's default config. An
    FP16 `out` is marshalled and compiles to the same PTX as the bind's
    own launch (553 lines). An FP16 `a` or `b` is marshalled and stops
    the wrapper's compile with a type error of the CuTe DSL (the two
    branches of a producer's conditional have two types): no kernel
    comes of it. By reading the emitter, a producer's other branch is a
    zero of the bind's type for either operand, so an operand of any
    other type meets the same rule.
  - A grouped worklist's layout: the worklist under the bounded output
    shift of `test/test_cute_launch_dtypes.py`, bound on int32 offsets.
    int64 offsets in their place are marshalled, with the launcher's own
    reading of the layout replaced as that module's tests replace it; by
    reading, that reading takes a layout of int32 or int64
    (`_tcgen05_grouped_static_layout_arg`), and int32 alone under the
    wide source tile. The wrapper was not compiled.
  - Paged attention (`helion_paged_attention` with
    `helion_mma_dag_alias`), with every BF16 tensor of a marshalled
    launch replaced by an FP16 tensor of the same sizes: the two kernels
    that `test_the_cold_depth_renders_and_compiles_with_the_role`
    (`test/test_cute_paged_attention_prefetch_cold.py`) compiles are
    marshalled and compile through the CuTe DSL, and the test passes
    with its own assertions.
  - Not measured: the kernels of the other seven kinds; of the attention
    kernels whose plans are compared, the integer tensors, the tensors
    that a gate reads and the auxiliary buffers; an input of the
    epilogue that a tcgen05 kernel reads without a TensorMap; and the
    N and K sizes that a grouped plan names. By reading the launcher's
    marshalling and the host wrapper emitters of the eight kinds,
    neither compares a tensor's element type, but for the guard of a
    grouped output's plan named above (`_check_compiled_layout`) and the
    block-scaled emitter's comparisons named above.
  - Not part of the gap: two kinds of the tcgen05 family that name no
    type of their own (`tcgen05_grouped_static_persistent`,
    `helion_tcgen05_split_k`). The operands and outputs of their kernels
    are compared by the operand and output plans beside them, where a
    kernel has those (the split-K kernel that was rendered has an
    operand plan and no output descriptor: its output is of the first
    form above). One grouped plan does name a type: that of a worklist
    which places its rows records the element type of its two
    destinations (`row_placement_dtype`, or `borrowed_d_dtype` behind the
    launch guard), and the launcher compares both destinations with it
    (`_validate_tcgen05_grouped_placed_rows`), as the Area says. The
    split-K plan names no tensor, and of the integer
    tensors that a grouped plan names, the layout and the sizes are in
    the list of the Area. And the recurrences (`chunk_prepare_tma`,
    `chunk_recurrence_sm100`, `chunk_recurrence_warp_dv4`,
    `gdn_recurrence_sm100`), whose marshalling holds the tensors of
    their plans to fixed dtypes (`chunk_prepare_tensor_map_specs`,
    `chunk_recurrence_tensor_map_specs`,
    `validate_gdn_recurrence_launch_args`).
- Since: on `main` when the entry was added.
- Why deferred: the repair is a project of its own. It states the
  element type of each floating-point tensor argument, from the bind's
  own tensors, after every generated kernel, with or without plans
  (`host_metadata.post_kernel_metadata_statements` writes the statements
  after a kernel that the lowering generates), in the attribute that two
  native modules state and the comparison reads
  (`_helion_cute_compiled_dtypes`). That is one more statement in the
  text of every generated module with such a tensor, of every family.
  Three compiler passes find a module's statements by the name
  `_helion_cute_wrapper_plans` (`grouped_prefix_adaptive_n_codegen.py`,
  `pdl_release.py`, `split_k_workspace_codegen.py`), and each has to be
  read for whether a kernel that it composes or rewrites keeps a new
  sibling statement. And each family's device lane has to show that no
  launch of the suite is refused. Naming the output in the operand plan
  of a kernel that stores without a descriptor would close that form
  alone, and only for a kernel that has an operand plan; it changes the
  plan literal, so the module text and the wrapper key, of every such
  kernel: of the first GEMM above, which stores with a `copy`, of the
  split-K kernel whose pass deletes the descriptor
  (`split_k_workspace_codegen.py`), and of others not read. The integer
  tensors of the Area are a question of their own, which a statement of
  the bind's types does not answer as it stands: the launcher reads a
  grouped layout and the sizes itself and takes either of two integer
  types for each, and a document id or a row bound of an attention
  kernel may be of either, so each plan has to say whether its kernel
  reads the type of the launch's tensor or that of the bind's before a
  tensor of another integer type can be refused.
- Pinned by: `test_an_fp16_output_that_no_plan_names_is_marshalled` and
  `test_an_fp16_query_on_a_bf16_paged_attention_bind_is_marshalled` in
  `test/test_cute_launch_dtypes.py`: the marshalling of a paged
  attention kernel's launch, and of the launch of the first GEMM's
  kernel and tensors, which the test binds under the modelled B200
  (`tcgen05_target`) and holds to one operand plan and no output
  descriptor there as well.

## metal-mpp-int8-accumulates-through-float-before-m5

- Area: the Metal backend's MPP matmuls of int8 operands into an int32
  accumulator (`metal_matmul="mpp"`, `mpp_matmul.py`), measured on an M4
  Pro under macOS 27; the M5 Max is exact. Other GPUs before the M5 are
  not measured.
- What is wrong: an int32 accumulator past 2**24 loses its low bits, as a
  float32 sum would. With int8 tensors `x` (32 x 1072) and `y`
  (1072 x 128), zero except `x[:, :1064] = 127`, `x[:, 1064] = 9`,
  `y[:1040] = 127`, `y[1040:1064] = 1` and `y[1064] = 1`, every element
  of `acc = torch.addmm(acc, x[tm, tk], y[tk, :])` over `hl.tile(k)`,
  from `hl.zeros([tm, n], dtype=torch.int32)`, is 2**24 + 1 in eager
  PyTorch, and 2**24 from `main`'s MPP lowering at
  `block_sizes=[32, 16], num_warps=4` on the M4 Pro. Helion emits
  `int8_t` operands into an `int` destination; the rounding is inside
  MPP's `matmul2d`.
- Since: on `main` when the entry was added.
- Why deferred: a fix chooses another lowering of int8 matmuls on the
  GPUs that round (the fragment or scalar path, or a split of K whose
  partial sums stay below 2**24), which changes the generated code and
  timing of every int8 MPP matmul there and takes measurements on each.
- Pinned by: none.

## ref-eager-partial-tile-size-sums-padding

- Area: reference mode (`HELION_INTERPRET=1`, every backend): a tile given
  as a size to `expand`, `view`, `reshape` or a torch factory
  (`torch.zeros`, `torch.ones`, `torch.full`, `new_zeros` and the like) in
  the last, partial tile of its loop. helion.inductor emits such a kernel
  for a value broadcast over the runs of a reduction (`over_tile_r()`).
- What is wrong: ref mode gives a tile in those size arguments its block
  size (`convert_size_arg`, through
  `RefModeTorchFunctionMode._handle_size_arg_method`,
  `_handle_factory_func` and `_handle_factory_method`), also in a partial
  tile, so a reduction over such a dim adds the padding lanes, and a
  `-1` beside the tile reshapes rows wrongly; compiled code masks the
  padding lanes.

  ```python
  @helion.kernel(static_shapes=True, autotune_effort="none")
  def k(x: torch.Tensor) -> torch.Tensor:  # x: [16, 128]
      out = torch.empty([16], device=x.device, dtype=x.dtype)
      for tile_x, tile_q in hl.tile([16, 3], block_size=[None, 4]):
          v = x[tile_x, :].reshape([tile_x, 1, 128])
          v = v.expand(tile_x, tile_q, 128)
          out[tile_x] = torch.sum(torch.sum(v, -1), -1)
      return out
  ```

  Compiled (Triton, H100) it returns `3 * x.sum(-1)`; in ref mode
  `4 * x.sum(-1)`. In `hl.tile(3, block_size=4)`,
  `x[tile, :].reshape(tile, -1).sum(-1)` of a `[3, 8]` `x` reshapes the
  loaded `[3, 8]` to `[4, 6]` and returns wrong sums, and a loaded dim,
  which holds the tile's 3 live lanes, cannot be sized by the tile:
  `x[tile].reshape([tile, 1])` raises "shape '[4, 1]' is invalid for input
  of size 3" and `x[tile][:, None].expand(tile, 8)` raises "The expanded
  size of the tensor (4) must match the existing size (3) at non-singleton
  dimension 0", forms that compiled code takes. Measured on `main` at
  354f13853 and at a5e5b3a09.

  At an index tensor, a store or an atomic (`helion/language/atomic_ops.py`,
  `_ref_broadcast`; `helion/runtime/ref_mode.py`, `_handle_setitem`) of a
  value that a tile sizes raises in a last tile of fewer elements than the
  block, where reference mode cuts such a value for arithmetic and for a
  store or an atomic at the tile itself:

  ```python
  for tile in hl.tile(x.size(0), block_size=4):
      hl.atomic_add(out, [idx[tile]], torch.ones([tile]))
      # also [tile.index], and: out[idx[tile]] = torch.full([tile], 3.0)
  ```

  With 6 elements the second tile, of two, raises `RuntimeError: The
  expanded size of the tensor (2) must match the existing size (4)` (the
  store: `shape mismatch: value tensor of shape [4] cannot be broadcast
  to indexing result of shape [2]`). With 7 elements the second tile has
  three, and the three statements raise in the same way (`(3) must match
  the existing size (4)`, `... of shape [3]`). The eight atomics share the
  implementation. Triton's code, run through Triton's CPU interpreter,
  runs the three statements and updates the six elements, and the seven.
  At an index tensor nothing tells reference mode that the value's dim is
  a tile's: the index is a tensor of the tile's elements and the value an
  ordinary tensor of the block's length. Cutting every longer value to the
  lanes hides shapes that are wrong (four values at an index of one lane).
- Since: on `main` (354f13853) when this entry was added. `convert_size_arg`
  has given the block size since db41224c4 (#495), so that `reshape` can
  mix tiles with `tile.block_size` expressions.
- Why deferred: ref mode holds a tile's dim at its live length in some
  values (loads, `hl.full`, `hl.zeros`, `tile.index`) and at its block size
  in others (the size arguments above), and reconciles the two only in
  stores and in binary ops without a size-one dim (`_handle_binary_op`).
  A local fix does not hold: giving the tile its live length in `expand`
  (where it broadcasts a size-one dim or meets a load's live lanes) and in
  `view`/`reshape` (where the block sizes do not hold the elements) makes
  valid programs that run in ref mode today raise:
  `torch.zeros([tile, 1]) + y[None, :].expand(tile, 8)` ("The size of
  tensor a (4) must match the size of tensor b (3)") and, with two partial
  tiles, `torch.ones([tile_x, 1]).expand(tile_x, tile_q).reshape(tile_x,
  tile_q)` ("shape '[4, 4]' is invalid for input of size 12"), measured;
  and with `expand` alone, `torch.ones([1]).expand(tile).reshape(tile)`
  ("shape '[4]' is invalid for input of size 3"). Giving the live length
  only where the block size raises (a loaded dim in `expand`, and the live
  lengths in `view`/`reshape` where the block sizes do not hold the
  elements) turns `x[tile][:, None].expand(tile, 8).reshape(tile, -1)`
  from an error into rows sorted wrongly (sums of 6, 10, 14 for 8, 16, 24),
  and `x[row][:, None].expand(row, col).view(row, col)` with a live row and
  a padded column still raises, measured. A fix has to carry each tile
  axis's extent through the factories, the size arguments and the binary
  ops alike: a redesign of ref mode's tile sizes, with a pass over the
  ref-eager suite.
- Pinned by: none. `test/test_inductor_backend.py::TestInductorBackend::
  test_reduction_runs_count_a_broadcast_value`, which reaches it through
  helion.inductor, skips ref mode.

## host-call-trusts-a-fake-mode-with-state-of-the-callers

- Area: the trust of the torch modes around a host `torch.ops` call
  (`host_modes_trusted`, `helion/_compiler/tensor_utils.py`, asked for a
  host call by `_is_known_host_call` in `helion/_compiler/type_info.py`
  and by the binding's key), every backend.
- What is wrong: a bind under a `FakeTensorMode` of the caller's takes a
  host `torch.ops` call as known, and code of the caller's can run inside
  that call at a launch, where it can restride a tensor that the call
  does not take. Two things make it so. The trace never asks the caller's
  fake mode: the compiler traces under a fake mode of its own
  (`CompileEnvironment.__enter__`), which takes the caller's off the
  dispatch stack until the trace ends, and `_is_known_host_call` asks
  `host_modes_trusted()` inside it, so no check of the caller's instance
  there changes the classification. And the key's answer, read outside
  the trace, is True under a stock `FakeTensorMode` whatever the instance
  holds: the class's registered `__torch_dispatch__` hands every call to
  `self.dispatch`, which a caller can replace on the instance
  (`mode.dispatch = fn`) and which reads the instance's state (its
  converter, `mode.fake_tensor_converter = obj`, its `shape_env`, its
  flags). A fake mode that the key does not trust (an instance with a
  `__torch_dispatch__` of its own, a class that is not registered)
  shares the key's answer with every other mode that is not trusted, so
  its bind, which takes the host call as known, and the bind under a
  mode that the trace sees, whose host call is opaque, are one cache
  entry: whichever is made first serves both. What was
  measured, with PyTorch 2.13: the predicate's answer under a mode with a
  `dispatch` or a converter of the caller's, and a Triton bind on a CPU
  under a mode with a forwarding `dispatch`, whose host call is
  classified as known and whose `dispatch` no call of the trace reaches;
  no kernel was compiled to a wrong result for this entry.
- Since: on `main` when the entry was added.
- Why deferred: too large by the second meaning in `AGENTS.md` (Fix What
  You Find). Closing it means reading the caller's modes before the
  trace begins and trusting no fake mode but Helion's own in both
  places, which changes the classification of host calls, and with it
  the bindings and the cache keys, of every bind with a host `torch.ops`
  call under a stock fake mode, on every backend. The CuTe proof of a
  bind's sizes and strides asks a question of its own before the trace
  begins, which trusts no fake mode (`call_modes_held`).
- Pinned by: `test/test_specialize_runtime_metadata.py`,
  `test_a_fake_mode_of_the_callers_is_trusted_for_host_calls` and
  `test_a_host_call_is_known_under_a_fake_mode_of_the_callers`.

## capture-trusts-a-dispatch-mode-that-stays-on

- Area: the mode answer in a binding's key while Dynamo captures
  (`_HostModesTrustedExtractor`, `helion/runtime/kernel.py`, the
  extractor of a bind with a host `torch.ops` call), a kernel called from
  a function under `torch.compile`.
- What is wrong: the captured answer reads the function modes alone, on
  the premise that Dynamo runs a frame under a dispatch mode eagerly.
  Dynamo traces a frame under a dispatch mode whose
  `ignore_compile_internals()` is True. With `pick = lambda x: x + 1 if
  extractor(()) else x - 1` and a zero, under a passthrough
  dispatch mode of that kind, `pick` gives -1 eagerly and
  `torch.compile(pick, fullgraph=True, backend="eager")` gives 1, with
  PyTorch 2.13 and with the nightly of 2026-12-04. A captured call is
  then keyed as trusted under a mode whose Python runs inside its host
  torch calls. What was measured is the answer; no kernel was compiled to
  a wrong result for this entry.
- Since: on `main` when the entry was added.
- Why deferred: Dynamo of PyTorch 2.13 does not trace a read of the
  dispatch stack (`_len_torch_dispatch_stack` ends the capture of a
  `fullgraph` function), so the captured answer cannot ask it there. A
  fix either runs the mode extractor outside the traced frame for every
  captured call, which changes how each backend's captured launch
  dispatches, or refuses the trusted answer under capture, which gives
  every captured bind with a host `torch.ops` call the opaque call.
- Pinned by: `test/test_specialize_runtime_metadata.py`,
  `test_the_modes_key_under_capture_misses_a_compile_ignored_mode`.

## untrusted-torch-modes-share-one-binding

- Area: the key of a bind with a host `torch.ops` call
  (`host_modes_trusted`, `helion/_compiler/tensor_utils.py`, read by
  `_HostModesTrustedExtractor` in `helion/runtime/kernel.py`), every
  backend.
- What is wrong: the key holds one answer of the torch modes of a call,
  trusted or not, so every call under modes that are not trusted shares
  one binding. A trace under such a mode takes that mode's host-call
  results as they come (a function mode that answers
  `torch.ops.aten.clone(x)` in another element type folds a branch on
  that type into the code), and a later call under another mode that is
  not trusted gets that code. The predicate, besides, asks a mode's class
  and `__dict__` by their own answers: a `torch.device` context whose
  `__dict__` is a `dict` subclass that denies the hook it holds, one whose
  hook is stored under a `str` subclass key that answers `==` as it
  likes, and a dispatch mode whose class a metaclass makes equal to a
  registered one are all trusted, and share the binding of the calls
  under no mode while their Python runs inside the host call. What was
  measured is the predicate's answers under those modes, with PyTorch
  2.13; no kernel was compiled to a wrong result for this entry.
- Since: on `main` when the entry was added.
- Why deferred: too large by the second meaning in `AGENTS.md` (Fix What
  You Find). The fix stops sharing bindings between calls under modes
  that are not trusted (a compile for each, or a key of the mode's
  identity) and then makes the predicate ask builtin objects alone; both
  change the bindings and the cache keys of working programs with a host
  `torch.ops` call, on every backend.
- Pinned by: `test/test_specialize_runtime_metadata.py`,
  `test_the_proofs_mode_question_asks_builtin_objects_alone` (the
  predicate's answers; it binds no kernel).

## bind-kept-under-a-shorter-key-that-disagrees-with-its-own

- Area: the lookup of a call that leaves a default out
  (`Kernel._bind` and its `_specialization_aliases`,
  `helion/runtime/kernel.py`), every backend.
- What is wrong: a call that leaves out a default which is taken to key
  the same in every call (`_default_key_is_fixed`; a call that leaves
  another default out has no shorter key, it is keyed as the call that
  passes it) is keyed twice, before the default is applied and after, and
  the bind is kept under both keys without a comparison of what the two
  hold of the passed arguments.
  Reading a key runs code that a caller can supply (it iterates the
  `_dynamo_static_indices` of every tensor argument, it asks a tensor of
  a subclass for its sizes through the subclass's `__torch_function__`,
  where that tensor is an argument or in a cell of a function argument
  that is not `hl.constexpr`, and it calls a `key=` function of the
  kernel at the end of each reading). Where that
  code changes an argument between the readings (it moves one of two
  overlapping views onto storage of its own), the bind is traced for the
  arguments as they became and kept under the shorter key of the
  arguments as they were: a later call with
  overlapping views gets the bind that was traced for tensors that lie
  apart. What was measured, on a CPU under the Triton backend: which bind
  the later call gets. No kernel was run to a wrong result for this entry.
  A restride of a tensor between the readings was measured under the CuTe
  backend at each reading of a call: there the later call with the far
  strides gets a bind of its own
  (`test/test_cute_grouped_index_width.py`,
  `test_a_far_call_is_never_served_by_a_bind_of_a_compact_trace`).
  Two more forms of it were measured on a CPU under the Triton and CuTe
  backends, each with a `flag: hl.constexpr = False` left out and the
  change made by a tensor's `_dynamo_static_indices`. With dynamic shapes
  and binds that register the exact metadata of their inputs: after a
  call of 8 elements that leaves the flag out, which gives the shorter
  key its cache key, and a call of 32 elements that passes it, a tensor
  of 16 elements that the second reading resizes to 32 gets the bind of
  32 elements, which is kept under the shorter key's cache key of 16; a
  later call of 16 elements gets it. (So it does where the resize is made
  by the `__torch_function__` of a tensor subclass, the second time that
  the bind asks that tensor for its sizes: of a tensor that a function
  argument captures, and of one that is an argument.) With
  `torch.device("cuda")` ahead of
  the tensor and two devices of different capabilities (modelled), a
  second reading that changes the current device leaves the second
  device's bind under the shorter key of the first, where a later call on
  the first device finds it.
- Since: on `main` when the entry was added.
- Why deferred: too large by the first meaning in `AGENTS.md` (Fix What
  You Find). To keep a bind under the shorter key only where the two keys
  agree is no comparison of the two signatures alone. What both hold of a
  call is the entries of the passed arguments, the entries of which
  tensors overlap and which fragments are one, the device of the call (a
  passed argument's, or a default's where none is passed), whether the
  call is distributed, and, in the cache key of the shorter signature,
  the results of the extras and of the compiler facts, which have to be
  those of the key that selected the bind. `Kernel._bind` does not hand
  that key to the call that left the default out, and code of the
  caller's runs inside such a comparison as well (the hash and the `==`
  of an `hl.constexpr` object). The fix reworks how `_bind` hands a bind
  and its key to the shorter signature, on the bind path of every kernel
  with such a default, on every backend.
- Pinned by: `test/test_specialize_runtime_metadata.py`,
  `test_a_bind_is_kept_under_a_shorter_key_that_its_own_key_disagrees_with`
  (the views; the two other forms have no test).

## exact-metadata-does-not-ask-a-captured-tensor-through-caller-code

- Area: the key of a bind that registers the exact metadata of its inputs
  (the `input_tensor_metadata` fact; `_input_tensor_metadata`,
  `_walk_input_and_closure_tensors` and `_captured_tensor_metadata`,
  `helion/runtime/kernel.py`), with `static_shapes=False`, every backend.
- What is wrong: the trace lifts a tensor that a function argument
  captures as an input of the kernel, and takes its sizes and strides
  from what the tensor answers when Python asks it (`t.stride()` in the
  conversion to a fake tensor). A bind that registers the fact holds the
  hints of that trace for the sizes and strides of every call
  (`CompileEnvironment.exact_input_metadata_holds`). Code of the caller's
  can give those answers: the class of the tensor, an attribute of the
  tensor, an attribute that the caller assigns to the class
  `torch.Tensor` or `nn.Parameter`, a torch function mode around the
  bind. The key asks none of it, so it does not hold what such a trace
  took.
  A captured tensor that is no plain `torch.Tensor` (its class is not
  `torch.Tensor` or `nn.Parameter` itself, it holds a `size` or a
  `stride` of its own, or it is marked for Python dispatch, as one that
  was made of a class with a `__torch_dispatch__` and assigned the class
  `torch.Tensor` afterwards) is in the key by its element type, its size
  bucket, its dimensions marked static and, unless `index_dtype` is
  `torch.int64`, its index-width class, and not by its exact sizes and
  strides: a call whose captured tensor differs in those alone gets the
  bind. `def k(x, addend_of)` adds `addend_of(rows)` to a row sum, where
  `addend_of` reads a table that it captures: with float32 tables
  `torch.empty(n).as_subclass(Derived)` of 512 and of 384 elements, which
  agree in the other four, the bind for 512 serves the table of 384, and
  under the CuTe backend it answers that the exact metadata holds.
  A captured plain `torch.Tensor` is in the key by the sizes and strides
  that `torch.Tensor` has for it (None for what it has none of: the
  strides of a sparse CSR tensor, the sizes of a nested tensor). Under a
  torch function mode that answers `stride()` for two tables of 384
  elements and stride 1 with `(2,)` and `(3,)`, both have one key and get
  one bind, whose trace took the stride 2. So it is where the caller
  assigns a `stride` to the class
  `torch.Tensor` that answers `(2,)` and `(3,)` for those tables: the
  trace looks the method up on the tensor, and the key reads the sizes,
  the strides and the layout of a captured tensor by the methods and the
  descriptor of the C base class `torch._C.TensorBase`, which cannot be
  assigned to.
  A torch dispatch mode of the caller's gives the trace other strides as
  well, and not of a captured tensor alone: the conversion of a view to a
  fake tensor makes its strides with `aten.as_strided`, which the mode
  answers. With a mode that answers it for two views
  `torch.empty(1152)[:384]` with the strides `(2,)` and `(3,)`, both get
  one bind, whose trace took the stride 2, where the views are captured
  and where they are the argument of `def k(x)`; the key holds the stride
  1 that the tensors have.
  What was measured, on a CPU under the Triton and CuTe backends: which
  bind the second call gets, the stride of the trace, and that answer
  (under the dispatch mode, the bind of the captured views gives it
  under CuTe). No kernel was run to a wrong result for this entry. (On
  `main` when the entry was added, the key held no captured tensor's
  exact sizes or strides at all, and each of these forms gave one bind
  there as well.)
- Since: on `main` when the entry was added.
- Why deferred: the key cannot ask what the trace asked. Those answers
  come from code of the caller's (a `__torch_function__`, a
  `__torch_dispatch__` where the class has strides of its own, a `stride`
  method or attribute, of the tensor or assigned to the class
  `torch.Tensor`, a torch function mode or dispatch mode), and that
  code would then run in every reading of a key, where no reading asks a
  captured tensor for its strides now, and none makes a fake tensor. Code
  of the caller's that runs while a key is read is what
  bind-kept-under-a-shorter-key-that-disagrees-with-its-own is about; to
  run more of it waits for that entry's rework of `Kernel._bind`. Without
  asking, a bind whose trace has lifted such a tensor, or was made under
  such a mode or with such an attribute on the class, must not answer
  that the exact metadata holds: that takes
  the answer from every bind with a callback that captures a tensor
  subclass or that is made under a torch function mode or dispatch mode
  (a `with torch.device(...)` block is a torch function mode), wherever a
  hint is taken for a proof (the compile environment, and the passes and
  seed heuristics that register the fact), and changes the code and the
  seeds of kernels that work today under the CuTe backend, which takes
  that backend's lanes and timings to judge.
- Pinned by: `test/test_binding_guard_schema.py`,
  `test_exact_input_metadata_leaves_out_a_captured_tensor_of_a_subclass`
  (the subclass) and
  `test_exact_input_metadata_does_not_ask_a_torch_mode_for_a_captured_tensor`
  (the torch function mode; the attribute assigned to the class and the
  dispatch mode have no test).

## cute-held-bind-launches-a-tensor-with-a-method-of-its-own

- Area: the launch check of a CuTe bind that the index reach proof holds
  (`host_values.refuse_unheld_launches`,
  `helion/_compiler/cute/host_values.py`): a kernel with a grouped layout
  under static shapes and 32-bit row indices.
- What is wrong: a held bind asks every call its torch modes and, of each
  tensor, its class, element type, sizes and strides; it does not ask
  whether the tensor holds an attribute of its own. A caller who assigns
  a method to the instance of a plain tensor after the bind was made,

  ```python
  out = kernel(a, weights, ends)          # makes the held bind
  later = a.clone()
  later.size = lambda *args: other_sizes
  kernel(later, weights, ends)            # reaches the held bind
  ```

  gets the held bind for the second call, and host code of the bind that
  calls that method on the tensor runs the caller's function where the
  trace ran torch's. The call that a bind is made for is not held with
  such a tensor. What was measured, on a CPU with a stand-in for the
  compiled callable: that the second call reaches the held bind and is
  launched. No kernel was run to a wrong result for this entry; the host
  code that a held bind is written in calls no method of a tensor but
  `size`.
  Checked static AOT worklists reject instance attributes that shadow a
  tensor method before the generated host performs its first operation.
- Since: the commit that added the launch check. The check asked for an
  empty `__dict__` at first, which refused calls that ran before it: an
  `nn.Buffer` is a plain tensor that holds `persistent` and `_is_buffer`,
  and `torch._dynamo.mark_dynamic` leaves its marks on a plain tensor.
- Why deferred: by the user's decision on this change's last review
  round. A narrower question (an attribute of the tensor's own whose
  value can be called) was not reviewed.
- Pinned by: `test/test_cute_grouped_index_width.py`,
  `test_a_later_call_with_a_method_assigned_to_a_tensor_is_not_modelled`.

## cute-held-bind-unchecked-under-a-custom-benchmark-fn

- Area: an ordinary CuTe autotune search of a held grouped bind with a
  caller-provided `autotune_benchmark_fn`.
- What is wrong: the search checks its caller once, where it begins
  (`host_values.refuse_an_unheld_search`). A benchmark function can then
  enter a Python-running torch mode around a direct `compile_config`
  candidate. Its host operations execute under a mode the bind did not
  trace. This remaining form was identified by code inspection.
  The AOT `measure_fn` workflow now produces candidates without
  unverified call facts. Checked single-device static worklists enforce
  their caller and tensor guards in both measured and exported code.
- Since: the commit that added the held-bind launch check.
- Why deferred: by the user's decision on the original review's last
  round. Wrapping ordinary benchmark callbacks in the bound launch check,
  or rendering their candidates without per-call facts, affects ordinary
  autotuning.
- Pinned by: none for a custom benchmark outside AOT. The checked AOT
  cases are in `test_cute_grouped_large_device_seeds.py` and
  `test_cute_grouped_admissions.py`.

## cute-persistent-lane-sums-chain

- Area: the CuTe backend's persistent reductions (`lane_loops/split.py`'s
  accumulate pass), float32 sums, at configs that leave a thread many lanes:
  a persistent rdim without packets stays on one warp (the 32-thread cap of
  `CutePersistentReductionEmitter`), so at the default config (32 rdims per
  CTA) an rdim of 8192 gives each thread 256 lanes.
- What is wrong: a thread adds its lanes into one accumulator in lane
  order, `acc = acc + v` across the lane loop, where stock Inductor's
  Triton kernel of the same graph folds a thread's elements in a tree. A
  chain of k adds of one value rounds from the third add on (3c needs more
  bits than c), and a tree of a power-of-two count does not, so a constant
  rdim's sum is inexact where stock's is exact. welford_vs_stock on GB300
  with main's lane fold (a5e5b3a09's; default config, float32, 10 seeds): a
  LayerNorm over
  [64, 8192] whose rdims are constant gives y 255 float32 spacings off the bias
  and a variance that is not exactly 0, where stock's persistent kernel
  and eager are exact; a BatchNorm over [32, 512, 7, 7] of 1000 + 0.01x
  gives y 22829 spacings against stock's 21243. 16-bit values hide the
  constant rdim: they sum exactly within a binade in float32 in any order
  (`binade_sums_exact()`), so its mean is exact and its centered squares are
  0, and the sweep's bf16 cases pass. A rdim that is not constant still
  rounds its sums in the chain where stock rounds them in a tree, the
  variance's float32 squared deviations too.
- Since: on `main` (a5e5b3a09) when this entry was added. helion.inductor's
  rules that make power-of-two and BatchNorm-over-a-cat rdims one block
  (`HelionScheduling.rolls_factory_rdim()`,
  `HelionChoices.parts_stay_persistent()`) take only sums of 16-bit values
  (`HelionKernel.rdim_reads_sum_exactly()`: the loads' dtypes and the
  values its sums and Welford means add; a cat of 16-bit channels), so the
  constant rdims above do not reach it through those rules.
- Why deferred: the fix folds a thread's lanes in a tree (trees over the
  lanes of a trip, then per-lane partials across trips), which changes the
  generated code and the timing of every persistent reduction. The
  bbhc-g05-tf prototype measured +1.1% median at 8 lanes and +0.5% to
  +4.1% at 16 to 32 lanes on persistent LayerNorms, and per-lane partials
  across rolled chunks +0.5% geomean; it needs its own measurement over
  every persistent kernel.
- Pinned by: none.

## cute-ptxas-o3-tile-loop-miscompile

- Area: the CuTe backend on GB300 (sm_103a) with the ptxas of CUDA 13.0.88
  that nvidia-cutlass-dsl 4.8.1 runs at its default -O3, at searched configs
  of a persistent reduction whose CTA loops over its tile at runtime. Seen
  at a GoogleFnet layer's fused kernel: a dropout, a residual add and a
  LayerNorm over an rdim of 768 float32 values that also store the real view
  of a complex64 output, at `block_sizes=[4]`,
  `num_threads=[1, 64]`, `reduction_loops=[1024]`, `cute_vector_widths`
  `[1, 1]` or `[1, 8]` and `cute_lane_unroll` 2 or 16: a runtime loop over
  the CTA's four rdims, two a trip, each with three sweeps of 16 lanes and
  two shared-memory reductions.
- What is wrong: the PTX is sound (only `.global` and `.shared` accesses, no
  local memory, every masked lane resolved at compile time), but its -O3
  cubin faults ("an illegal memory access was encountered", "operation not
  supported on global/shared address space") or writes the outputs that
  read the weight and bias 12-60% off, depending on the process; the same
  PTX assembled at -O2 (`cute_compile_options="--ptxas-options='-O2'"` on
  the launcher call), -O1 or -O0 is right. compute-sanitizer (memcheck,
  racecheck, synccheck) and cuda-gdb runs pass. Unrolling the tile loop or
  the lane loops at compile time, or dropping any one of the stores, avoids
  the failure at a config, and other configs of the changed code fail
  instead. This kernel, with `cute_rng_stream="word0"` and
  `static_shapes=True`, x and residual [2048, 768] float32, weight and bias
  [768], and complex_out `torch.view_as_real` of a [2048, 768] complex64
  tensor:

      for tile_x in hl.tile(x.size(0)):
          rdim = hl.zeros([tile_x, 768]).size(1)
          offsets = (
              hl.arange(rdim) + 768 * tile_x.index.reshape([tile_x, 1])
          ).to(torch.int32)
          keep = (
              hl.rand(
                  [], seed=seed[()],
                  offsets=offsets.to(torch.int64) & 0xFFFFFFFF,
              )
              > 0.1
          )
          keep_out[tile_x, :] = keep
          dropped = (
              keep.to(torch.float32) * x[tile_x, :] * 1.1111111111111112
              + residual[tile_x, :]
          )
          centered = dropped - (torch.sum(dropped, -1) / 768.0).reshape(
              [tile_x, 1]
          )
          rstd = torch.rsqrt(
              torch.sum(centered * centered, -1) / 768.0 + 1e-12
          )
          normalized = centered * rstd.reshape([tile_x, 1])
          normalized_out[tile_x, :] = normalized
          y = normalized * weight[:] + bias[:]
          out[tile_x, :] = y
          complex_out[tile_x, :, 0] = y
          complex_out[tile_x, :, 1] = torch.zeros_like(y)
          rstd_out[tile_x] = rstd * 0.0013020833333333333

  at the config above with `cute_vector_widths=[1, 1]`,
  `cute_lane_unroll=2` and `cute_reduction_reloads=["register"]` faults in
  every fresh process (3 of 3) on `main` at a5e5b3a09 (GB300), and so it
  does with `cute_lane_unroll=16` and with `cute_vector_widths=[1, 8]`;
  each of the three runs right in 2 of 2 processes with the launcher call's
  `cute_compile_options="--ptxas-options='-O2'"`, and
  `cute_reduction_reloads=["auto"]` runs right at -O3.
- Since: on `main` (a5e5b3a09) when this entry was added; a defect of the
  toolchain, not of the code Helion generates. A search drops such configs
  (the fault, or its accuracy check against the default config's outputs),
  but a config that passed in the search's process may fail in another.
  helion.inductor assembles the kernels that store a complex output's parts
  at -O2 (`Settings.cute_ptxas_opt_level`), so the kernels it writes for
  GoogleFnet's layers do not reach it; a kernel of this shape written by
  hand still does, at ptxas's default level, unless it sets the level.
- Why deferred: the fix is ptxas's. Helion could assemble every CuTe kernel
  at -O2, or unroll every runtime tile loop, but either changes the code or
  the timing of every CuTe kernel (unrolling changed the default or seed
  code of 821 of 1737 better-benchmark training kernels), and an unrolled
  form failed at another config of the same kernel.
- Pinned by: test_inductor_passes.py,
  `test_a_kernel_that_stores_complex_parts_asks_ptxas_for_o2` (the kernels
  helion.inductor assembles at -O2); none for the miscompile itself.

## kernel-timer-trace-falls-one-event-short-under-load

- Area: the kernel timer of `helion/autotuner/benchmarking.py`, which reads
  windows from the CUDA activity trace (the flush's footprint in
  `_traced_flush_events`, a window's calls in `_do_bench_kernel_durations`)
  and which better-benchmark's `--cold-timer trace` uses; NVIDIA devices.
- What is wrong: now and then a profiling session's trace comes back one
  event short of the work it ran, and the timer refuses it.
  `test/test_better_benchmark.py::test_a_trace_cold_round_reads_a_graph_from_the_kernel_trace`
  in the GPU lane's form (`HELION_BACKEND=triton pytest -n 11 -m '(not
  cpu_only or cuda) and not slow' test/test_better_benchmark.py`, whose 11
  workers take the module's 9 GPU tests one per fresh worker), beside a
  CPU-heavy job on a 184-core H100 host, failed 1 of 10 runs on `origin/main`
  4c10a917f and 1 of 10 with the change that adds this entry. It failed in
  learning the flush ("the CUDA activity trace shows 3 events for two
  flushed markers", then `RuntimeError: --cold-timer trace needs the kernel
  timer: the CUDA activity trace is held by another tool or shows other
  work`) or in the window ("kernel timer could not split 399 trace events
  into 100 flushed calls", `KernelTraceUnreadable`). Serially in module
  order without the extra job, it passed 10 of 10 runs on each tree. Where
  the event goes missing (CUPTI, Kineto or torch.profiler's event list) is
  not known.
- Since: on `main` when the entry was added; the test came with fc994c57a
  (#4642), the window's split with 5737deda5 (#4347).
- Why deferred: a fix has to find the cause in the profiler's activity
  collection, or change how the timer treats a trace one event short (a
  retry, or a warm-up session per process). Either changes the kernel
  timer's behavior in the autotuner, and judging it takes repeated GPU runs
  under load.
- Pinned by: none; the test above fails when a trace comes back short.

## pallas-nested-dma-scratch-binds-outer

- Area: Pallas backend (`helion/_compiler/pallas/codegen.py`,
  `_find_dma_scratch_loop`): nested `fori_loop` and `emit_pipeline` loops that
  both DMA-route the same tensor through VMEM scratches.  (Under
  `emit_pipeline`, tensors that are read before written are kept on the outer
  BlockSpec kernel-wide and no longer reach this gap; load-only or store-only
  nested `emit_pipeline` loops still share `_find_dma_scratch_loop`.)
- What is wrong: `_find_dma_scratch_loop` returns the first active loop that
  DMA-routes a tensor (`next(_iter_dma_scratch_loops(...))`).  When an outer
  `fori_loop` writes `out[tile_m, :] = x[tile_m, :] + 1.0` and an inner
  `fori_loop` updates `out[tile_m, tile_n] = out[tile_m, tile_n] + 2.0`, the
  inner body's load and store bind to the outer loop's scratch while the inner
  loop's DMA transfers its own scratch, silently returning `x + 5` instead of
  `x + 3`.

  A store through a new axis would reach the same code
  (`out[tile_m, None, :] = (x[tile_m, :] + 1.0)[:, None, :]` in place of
  the first store, `out[tile_m, None, tile_n] = ...` in place of the
  inner one, or a store in a loop of its own beside the two). It is
  declined by name (`BackendUnsupported`,
  `codegen.note_new_axis_write`): a store or an atomic with a `None` in
  its subscript into a tensor that two nested loops stage anywhere in
  the kernel. On upstream main at a2f18c2d0 such a store raises JAX's
  ``Invalid shape for `swap` `` (`Value shape: (128, 1, 256)`), because
  the value kept the new axis. The two stores written with `hl.store`
  and `extra_mask=True`, which upstream main at 9252655f2 refuses
  ("extra_mask on stores is not supported"), compile as the plain stores
  and are as wrong (32,768 of 32,768 elements under `fori_loop`, blocks
  of 128, at the commit that adds this paragraph).
- Since: on `main` at `300037a6d` (already documented in
  `_find_dma_scratch_loop`'s TODO and `@unittest.expectedFailure`).
- Why deferred: fixing nested same-tensor DMA scratches requires redesigning
  three coupled Pallas subsystems rather than a local change: (1) switching
  `_find_dma_scratch_loop` to pick the innermost loop alone is broken because
  the outer loop's VMEM writes have not been flushed to HBM before the inner
  loop's DMA reads from HBM (giving `x + 1` instead of `x + 3`); (2) keeping
  the tensor on the outer scratch instead requires making `_tile_pattern_code`
  (`helion/_compiler/pallas/codegen.py`, which currently returns `":"` for
  every tiled dim when `in_pipeline` is True) loop-scope-aware so dims owned
  by the scratch owner or loops enclosing it emit `":"` while dims of loops
  nested inside it emit `pl.ds(...)`, changing indexing across pipelined Pallas
  kernels; and (3) `_classify_loop_tensors`
  (`helion/_compiler/pallas/tracing_ops.py`) only scans the current loop's own
  graph, so outer loops do not classify stores occurring inside nested loops
  for writeback DMA.
- Pinned by: `test/test_pallas.py`,
  `TestPallas.test_fori_loop_nested_same_tensor_scratch_miscompiles`
  (`@unittest.expectedFailure`).

## inductor-div-by-constant-reciprocal

- Area: helion.inductor on every backend, and stock Inductor alike: a
  division by a constant, which Inductor's lowering (`div_prim`) turns into
  a multiplication by the reciprocal rounded to the compute dtype on a GPU
  (pytorch/pytorch#157959 turned it off on the CPU for its precision), and
  helion.inductor keeps.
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
- Why deferred: the fix changes the code of every division by a constant:
  a user lowering of `aten.div` under `cuda_backend == "helion"` that keeps
  the division where `fl(1 / c)` is inexact, correctly rounded (`div.rn`;
  Helion's fp32 `/` is within 2 ulp, AGENTS.md, and
  `helion/inductor/lowering/softmax_division.py` already chooses between
  a reciprocal and the division by `ieee_division()` for softmax), costs a
  division per element where `x` is elementwise and moves the results of
  all such graphs, which takes a reach and timing of its own. For this
  instance a pivot shift of the BatchNorm backward's sums would do without
  it: sum `g - p` for a value `p` of the channel, and compute dx's
  `g - s1 / n` as `(g - p) - sum(g - p) / n`, which is 0 here in any
  rounding.
- Pinned by: none.

## unrolled-sequence-index-types-a-library-call-with-an-unselected-mapping

- Area: shared type inference on all backends for a device library call
  with a keyword mapping selected by an index from `hl.static_range`.
- What is wrong: `options = ({"unused_keyword": 1}, {}, {})` followed by
  `torch.sum(x[t], **options[i])` in `for i in hl.static_range(1, 3)`
  receives an empty mapping on both iterations. The type pass instead
  models `options[i]` using the first mapping and raises
  `TorchOpTracingError` for an unexpected keyword before the device walk.
  On a CPU, binding the reproducer under Triton and CuTe reports that error.
- Since: reproduced on main at `64b6f8405` before checked keyword expansion.
- Why deferred: registered language APIs have a signature that can
  exclude impossible names from a representative call. Arbitrary library
  calls can dispatch on their argument types and keyword values. Dropping
  representative keywords from those calls can infer a different output
  shape (for example a reduction's `dim` or `keepdim`). Correcting this
  requires typing the selected iterations or modelling their alternative
  configurations instead of executing a single representative call. This
  would change compile-time specialization and shapes of working kernels.
- Pinned by: `test_unselected_keywords_do_not_change_a_torch_call_in_a_static_loop`
  in `test/test_cartesian_grid_codegen.py` (expected failure).

## torch-compile-unmarked-output-layout

- Area: the Triton and CuTe mutation HOP fake for ordinary tensor
  results outside the newly resolved local reference accesses.
- What is wrong: a result allocated as
  `empty_strided((1, n), (2*n, 1))` has an observable singleton-axis
  stride of `2*n`. The ordinary HOP fake allocates an empty contiguous
  tensor and reports `n`. At `n=4`, the eager and fake strides are
  (8, 1) and (4, 1). The same fake reports contiguous strides for
  a noncontiguous output, such as the transposed result of a two-kernel
  add/scale chain. A subsequent consumer can select or materialize a
  different layout because its producer's actual strides are missing. A
  kernel that directly returns a tensor held in a module global also
  loses Python identity. On main the eager identity check returns True
  and the AOT version returns False.
- A host choice can also change the dtype or shape of an output.
  On a sliced float32 input at offset 1, a kernel returns a float32
  tensor and, second, either that tensor at offset 0 or a fresh int32
  tensor otherwise. Eager reports int32 for the second output. The
  isolated HOP bind uses offset 0 and a compiled dtype query returns
  false. The ordinary control reproduces on main 329695bdb. A newly
  resolved storage kernel refuses host reads of storage offset that
  would feed its result capture.
- Since: main at `64b6f8405` uses `torch.empty(shape)` for each of these
  output leaves, without storing their object or storage relationships.
- Why deferred: changing fake layouts for all existing captured kernels
  changes native fusion outside stable host references. A transposed
  two-kernel add/scale chain previously included a final transpose copy.
  A prototype preserving its actual layout removed that GPU launch.
  The general change needs its own Dynamo, Inductor and performance checks.
  A newly resolved alias that makes this layout observable is rejected at
  capture, before any inaccurate fake can reach a consumer. The new
  capture also refuses externally allocated or distinct view outputs sharing storage.
  Preserving these generally requires carrying their identity through
  the HOP fake and native multi-output lowering.
- Pinned by: `test_unmarked_output_fake_keeps_its_singleton_stride` in
  and `test_unmarked_global_result_keeps_python_identity` (identity),
  and `test_unmarked_offset_selected_dtype_matches_eager` (offset-
  dependent dtype), all in `test/test_device_host_tensor_alias.py`.

## augmented-assignment-does-not-reach-a-views-aliases

- Area: device tracing of augmented assignment
  (`WalkDeviceAST.visit_AugAssign`, `helion/_compiler/device_ir.py`), on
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
- Why deferred: device tracing would have to carry storage aliasing through
  augmented assignment, and through loop and branch bodies, which trace
  copies of their tensors: a redesign of how device code binds names.
- Pinned by: none.

## metal-repeated-store-loop-unproven-storage

- Area: Metal backend, a device loop that lane placement repeats whole once
  per lane and that stores to a buffer argument
  (`helion/_compiler/metal/repeated_loop.py`, `register_repeated_stores`),
  called with MPS tensors whose storage PyTorch's MPS allocator does not
  vouch for: any MPS tensor on Torch 2.9 to 2.11, which lack
  `torch._C._mps_host_alias_storage`, or a foreign `MTLBuffer` that DLPack
  hands over on later Torch.
- What is wrong: each lane's pass of the loop stores before the next lane's
  pass loads, where the tile program loads first, so the loop computes the
  program only while its stored buffer shares no bytes with the other
  buffers of its lane loop. The launch (`metal_jit._MetalKernel._msl`)
  refuses a call that shows such an overlap (views of one storage or of one
  host allocation), but runs a call whose two distinct MPS handles it can
  show neither apart nor overlapping (`buffer_overlap._relation` returns
  None); two such handles over one allocation get the reorder. Inside
  `for rows in hl.tile(4):`, at `block_sizes=[4, 16], num_threads=[1, 16]`,

  ```python
  for cols in hl.tile(32):
      out[rows, cols] = x[rows, cols]
  ```

  keeps the `cols` loop inside the `rows` lane loop. Rendered on a CPU, a
  call on shifted views of one tensor is refused, and the same call with
  that relation forced to None runs.
- Since: on `main` at `57246ef7` without any check: there such a loop runs
  on every overlapping call, shifted views of one tensor included (rendered
  on a CPU). The check that refuses the overlaps a call shows came with
  "[metal] Prove lane-loop memory effects and parallelize slice epilogues".
- Why deferred: refusing the pairs a call cannot show apart would refuse
  every MPS launch of such a config on Torch 2.9 to 2.11, which ran before.
  A precise fix needs an ownership proof those versions do not offer, or a
  lane placement that never repeats a store loop over buffer arguments, a
  change to the placement the CuTe backend shares.
- Pinned by: `test/test_metal_repeated_loop.py`,
  `test_launch_refuses_unproven_pairs_only_where_the_schedule_needs_them_apart`;
  `test/test_metal.py`,
  `TestMetalLaneLoopReductions.test_store_loop_repeated_per_lane_runs_without_ownership_check`.

## metal-selected-loads-unproven-storage

- Area: Metal backend, masked loads that `select_masked_loads`
  (`helion/_compiler/metal/msl_ast_walker.py`) makes unconditional, in a
  kernel whose launch plans don't key on `lane_arg_relations` (no lane
  loops, slice epilogues, kept slice positions, visible-max replays or
  `metal_tile_stash`, `metal_jit._MetalKernel._plan_keys_relations`),
  called with tensors whose
  storages the call cannot prove apart: any two MPS tensors on Torch 2.9 to 2.11, which lack
  `torch._C._mps_host_alias_storage`, or a foreign `MTLBuffer` that DLPack
  hands over on later Torch.
- What is wrong: a selected load's masked-off lanes read element 0 of their
  buffer and discard it. A buffer that only loads, with no other parameter
  on its storage, is selected even where another argument's distinct storage
  covers its bytes, so a masked-off lane may read element 0 while another
  thread writes those bytes through the other argument: a data race on a
  value the select discards. Rendered on a CPU at `block_sizes=[8]`,
  `num_threads=[8]` (one element a thread, no lane loop),

  ```python
  @helion.kernel(backend="metal", static_shapes=True)
  def shifted_copy(x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
      for t in hl.tile(x.size(0)):
          out[t] = hl.load(x, [t], extra_mask=t.index > 0)
      return out
  ```

  with `x` and `out` 7-element float32 `torch.frombuffer` views of one
  allocation, `out` starting 6 elements before `x`, never reads `x[0]` and
  never writes what it reads, yet loads `x` as
  `_helion_masked(x[(mask ? index : 0)], ...)`: the masked-off lane of
  `t = 0` reads `x[0]` while the thread of `t = 6` writes those bytes as
  `out[6]`.
- Since: on `main` when this entry was added. "[metal] Move bfloat lane runs
  four lanes at a time as their bits" loads such buffers under their masks
  in the kernels whose launch plans key on `lane_arg_relations`; a kernel
  whose masked loads keep their slice positions keys on them ("[metal] Deal
  slice lanes in blocks; keep a masked load's unmasked positions"), and so
  does one whose config sets `metal_tile_stash` ("[metal] Read a tile
  loop's loads from registers in a later loop over its tiles").
- Why deferred: the same check in every kernel keys every kernel's launch
  plan on `lane_arg_relations` (about 2 us more host time a launch on an
  M4 Pro) and changes the generated code of masked loads in kernels that
  work today with tensors PyTorch allocated.
- Pinned by: none.

## inductor-compute-cast-skips-emulated-rounding

- Area: helion.inductor's casts under `emulate_precision_casts`, Triton and
  CuTe kernels.
- What is wrong: a cast to bf16 or fp16 that computes in float32
  (`ops.to_dtype(x, dtype)` with compute types) widens a float32 `x`
  without rounding it to the narrow dtype, as stock Triton does
  (`triton_compute_type()`). The mode's round trips in the IR round the
  low-precision pointwise ops, but a lowering that ends with such a cast and
  no barrier leaves its result unrounded for a consumer fused after it:
  `quantized_decomposed.dequantize_per_channel(..., out_dtype=torch.bfloat16)`
  (`torch/_inductor/lowering.py`, its final `ops.to_dtype(val, out_dtype)`),
  then `.sum(dim=-1)`. For a 64 x 128 int8 input whose rows start
  `[1, 2, -3]` and are zero otherwise, per-row scale `1.00390625`, zero
  point 0, axis 0, the three values round in bf16 to 1, 2 and -3.015625, so
  eager's row sum is -0.015625; the unrounded float32 values sum to 0.
  Derived from reading Inductor's lowerings; not yet run on a CUDA device.
  Metal rounds every such cast (`rounds_narrow_casts()` in
  `helion/inductor/codegen/overrides.py`), as stock Inductor's
  `MetalOverrides.to_dtype()` does.
- Since: on `main` when the entry was added (helion.inductor took the mode
  on Triton and CuTe with "[inductor] Honor emulate_precision_casts as stock
  Inductor does").
- Why deferred: rounding every compute-typed narrow cast on Triton and CuTe
  changes their generated code and results under the mode, against stock
  Triton's, which only CUDA measurements can judge; the change that found
  the gap is about Metal.
- Pinned by: none.

## overlapping-captures-leave-the-streams-on-a-capture

- Area: the autotuner's `capture_output` (`helion/autotuner/logger.py`),
  every backend, in a process where two threads autotune at once (two
  kernels first called from two threads: `_first_compile_lock` is per
  bound kernel, and nothing serializes the searches of the process).
- What is wrong: the capture redirects stdout and stderr of the whole
  process and puts back at its exit what it found. Captures of two threads
  do not leave in the order they entered: when thread A enters, B enters, A
  leaves and B leaves, B saved A's capture file as "the stream" and
  restores it after A has left. stdout and stderr then stay on that removed
  file for the rest of the process, and what the process prints is lost.
  With streams that have no descriptor (the Python-level capture),
  `sys.stdout` and `sys.stderr` stay on A's `StringIO` in the same way.
  Until then the two captures also take each other's text. Reproduced on
  main at `a5e5b3a09` with two threads and three `threading.Event`s:

  ```python
  def a():
      with capture_output():
          a_in.set()
          b_in.wait()
      a_out.set()

  def b():
      a_in.wait()
      with capture_output():
          b_in.set()
          a_out.wait()
  ```

  After both threads are joined, `os.fstat(sys.stdout.fileno())` is the
  capture file's (`st_nlink == 0`), not the device stdout was opened on.
- Since: on `main` when the entry was added.
- Why deferred: the redirect is process-wide, so a capture cannot tell its
  thread's output from another's, and no local change gives both threads
  their text. A lock around the capture would hold one thread's compiles
  and benchmarks while the other's run, which changes the timing of
  programs that autotune from several threads today; letting only one
  thread capture would leave the other's failure reports without their
  compiler output.
  Putting the streams back alone, with the text still crossed, takes the
  capture's state out of the capture: a process-wide registry of the
  active captures, in which the first one's saved descriptors outlive it
  and a capture that leaves hands the streams to the newest one left. That
  registry has to cover captures that found different streams (a
  `sys.stdout` replaced between them, a descriptor-level capture beside a
  Python-level one), the null device that a failed flush points the
  descriptors at while another capture holds them, and the child forked
  while another thread's capture is in the registry. It is a redesign of
  the component, for a state that a rule on searches removes. Whether a
  process runs one search at a time, or which of the above the autotuner
  does, is a rule for searches as a whole and the user's decision.
- Pinned by: none.

## cute-lane-loop-runs-accesses-lane-by-lane

- Area: CuTe backend, lane loops of several scalar lanes per thread (a
  tile wider than its threads at `cute_vector_widths` 1,
  `helion/_compiler/cute/lane_loops/`), around a device loop with a store
  through one tensor argument and another store, or a load, through
  another argument that shares its storage (two overlapping views of one
  buffer). At a thread per element the two stores, like the load and the
  store, are unordered across threads, by the same pairing of the thread
  barriers (the thread-per-element launches of each case under "What is
  wrong").
- What is wrong: a thread runs the loop's loads and stores once per lane,
  the stores of one lane ahead of the loads and of the first store of the
  next, where the program loads a tile before it stores it and finishes
  the first store of a tile before it begins the second. An element that
  two stores write, from two lanes of one thread, keeps the later lane's
  value and not the later store's; a lane that loads an element which an
  earlier lane of its thread stored reads the stored value, and not what
  the tensor held before the tile's store. The two cases escape
  different checks. A loop with reductions is split into passes, and the
  split proves every store against the loads that feed its reductions,
  through whichever argument: two arguments are one tensor to it unless
  they are proven apart (`_lane_split_reorders_aliasing_memory`). It
  compares no store with another store. A loop without reductions is not
  split, and its accesses are ordered by the thread barriers
  (`lane_loops/barriers.add_thread_barriers`), which refuse a load that
  meets another lane's store of its tensor ("across the lanes":
  `x[tile] = x[tile + 1]`) and pair the accesses of one tensor name: two
  arguments that share storage are two names under `static_shapes` and
  are not paired; without it the views of one real tensor are one name
  (`_current_rename_groups`) and are compared by subscript, so the load
  and the store of the copy below, both at `[tile_r, tile_c]`, count as
  one thread's and one lane's own element whatever the views' offsets.

  Two stores: at `block_sizes [1, 1024]`, `num_threads [0, 32]`,
  `cute_vector_widths [1, 1]`, `cute_lane_layouts ["blocked", "strided"]`,
  inside `for tile_r in hl.tile(rows):`, with the row's running max and
  sum carried through the loop and stored after it:

  ```python
  for tile_v in hl.tile(vocab):
      x = logits[tile_r, tile_v] + bias[tile_v]
      block_max = torch.amax(x, dim=-1)
      block_sum = torch.sum(torch.exp(x - block_max[:, None]), dim=-1)
      ...  # the online combine into run_max and run_sum
      out[tile_r, tile_v] = x
      negated[tile_r, tile_v] = -x
  ```

  called with `out = buffer[:, :-32]` and `negated = buffer[:, 32:]`, for
  fp32 `logits` of 64 x 3001 and `buffer` of 64 x 3033: a thread's strided
  lanes are 32 elements apart, the distance of the two views. On B200 each
  of the 2969 elements of a row that both stores write holds the value of
  the store to `out`. Run tile by tile, the program leaves the value of
  the store to `negated` on 2905 of them: all but the first 32 elements of
  the second and of the third tile, which those tiles' stores to `out`
  overwrite. (What such a program leaves depends on its tile size; the
  reference is the program at the config's.) The kernel matched its
  program at four blocked lanes per thread on a 128-element tile, a
  config in which the two writes of an element come from two threads.
  (So it did at a 256-element tile of 8-wide vector lanes on `main`;
  `hoist_warp_reduce` refuses that config now, for the reductions the
  stores keep in the vector lane loop.) With a thread per element on
  tiles of 64, of 128 and of 1024 elements two threads make the two
  writes as well; the launches of those configs compared the buffer, and
  not the maxima and sums the kernel returns. The buffer held the
  program's values in each launch on the tiles of 64 and of 128
  elements, and in no launch on the 1024-element tile
  (`num_threads [0, 1024]`), 15,762 to 25,842 of its 194,112 elements
  differing, the counts of a race: at a thread per element the kernel
  has no lane loop, and its code holds no barrier between one thread's
  store to `out` and another's to `negated`, on any of the three tiles.
  A loop of the two stores alone, without the reductions, renders the same
  pass (both stores in one loop over a thread's 32 lanes, strided or
  blocked). In each launch it left `out`'s value on all 2969 elements at
  strided lanes, as the loop with the reductions does, and the program's
  values at blocked lanes. (The launches of the thread-per-element tiles
  and of the two stores alone were made on `main` at `40c7f4c20`, 10 of
  each, and again at the commit that added this entry, 30 of each.)

  A load and a store: at `block_sizes [64, 16]`, `num_threads [64, 1]`,

  ```python
  for tile_r, tile_c in hl.tile(x.shape):
      copy[tile_r, tile_c] = x[tile_r, tile_c]
  ```

  called with `x = buffer[:, :-1]` and `copy = buffer[:, 1:]`, for an
  int64 `buffer` of 512 x 17 that holds 0 to 8703: a thread's 16 lanes are
  the columns of a row, and each lane loads the element that the lane
  before it stored. On B200 every row holds its first element in all 17
  columns, where the program leaves in columns 1 to 16 what columns 0 to
  15 held: 7680 of the 8704 elements differ, with `static_shapes` and
  without, in each of 40 launches. With a thread per element
  (`num_threads [64, 16]`) the kernel has no lane loop, and the barriers'
  pairing shows between threads: the code holds no barrier between one
  thread's load and another's store through the other argument, and the
  result is a race, whose counts are those of a run. When the entry was
  written the call left the program's values in 28 of 40 launches with
  `static_shapes` and in 1 of 40 without (32 to 416 elements differed in
  the others). In 42 later rounds of 40, 11 of them on `main` at
  `40c7f4c20` and the others at the commit that added this entry, it
  left them in 31 to 40 with `static_shapes` and in 0 to 3 without (32
  to 352 elements differed in the others). The counts vary from run to
  run on one tree and do not tell the two trees apart: without
  `static_shapes`, one run of 10 rounds at that commit left them in none
  of 40 and another in up to 3, and one on `main` in 0 to 2. The default
  config left them in each of 40.
- Since: on `main` when the entry was added (the two stores reproduced at
  `377b8f286` and at `a5e5b3a09`, with the same counts; the load and the
  store at `a5e5b3a09`).
- Why deferred: a fix orders the accesses (the loads of a thread's lanes
  ahead of their stores, a pass over the lanes per store) or refuses the
  loop. For two stores the split would have to compare the stores of a
  loop with one another as it compares them with the loads; for a load
  and a store the barriers would have to pair the accesses of two
  arguments that are not proven apart by where they lie in the storage
  they share: under `static_shapes` they do not pair them, and without
  it they pair those of one real tensor's views by subscript alone.
  Either needs a proof finer than the tensors' storage: two stores of one
  tensor at different elements (`out[tile, 0]` and `out[tile, 1]`) are
  right today, and must be neither split nor refused. That is a proof
  per element and lane (`_lane_accesses_are_iteration_independent`, the
  barriers' address maps), which reads one tensor's subscripts: for two
  views it has to place both in the buffer they share, by their offsets
  and strides, which neither proof reads today. Without it every loop
  that stores two arguments, or loads one and stores another, where the
  two are not proven apart, would be refused or split, in every lowering
  that builds a lane loop (the reduction split and the plain loop,
  strided and blocked lanes). Either way it changes which configs
  compile, or the code they compile to, for loops that work today, so
  judging it takes the CuTe GPU lanes and readings of its own. The order
  of two threads' accesses of one element is no lane loop's to decide:
  it takes the same pairing in the thread barriers.
- Pinned by: the last assertions of
  `test/test_cute_fallback_tile.py::test_a_load_that_a_write_may_reach_takes_no_seed`
  (the load and the store of the two views, beside an atomic add, in one
  pass over a thread's 16 lanes), the last assertion of
  `test/test_cute_fallback_tile.py::test_two_writes_that_may_overlap_take_no_seed`
  (two stores alone, beside an atomic add, in one pass over a thread's 16
  lanes) and of
  `test/test_cute_tile_vec_stored.py::test_two_stores_that_may_overlap_take_no_seed`
  (the config's code holds both stores in one pass over the lanes).

## rolled-sweep-interleaves-overlapping-views

- Area: reduction rolling (`ReductionRoller`,
  `helion/_compiler/roll_reduction.py`), every backend, at a config with
  `reduction_loops` set: a tile body that stores over the reduction dim
  into one view and loads over it from a view of the same storage that
  overlaps the stored one at other elements.
- What is wrong: the statements over the reduction dim that follow one
  another share a sweep, and a sweep runs a chunk at a time
  (`reduction_loops` elements on Triton; one element, or the V elements of
  a packet, per thread on CuTe), where the program finishes each statement
  over the whole row before it begins the next. A store of one chunk
  reaches elements that a load of the sweep reads in another chunk. The
  roller proves a store against the loads that a later sweep replays
  (`_effect_may_change_read`), and no store against a load of its own
  sweep. With `buf` a 32 x 80 bf16 buffer, on a B200 at `block_sizes [4]`,
  `reduction_loops [32]` (CuTe: `num_threads [4, 1]`,
  `cute_vector_widths [1, 1]`), with `static_shapes` and without:

  ```python
  for tile_m in hl.tile(m):
      dst[tile_m, :] = (-x[tile_m, :].to(torch.float32)).to(dst.dtype)
      out[tile_m] = torch.sum(x[tile_m, :].to(torch.float32), dim=-1)
  ```

  called with `x = buf[:, 1:65]` and `dst = buf[:, :64]`, `buf` ones with
  `buf[:, 1] = 2`: every row sum is -62 in the program, whose second read
  of `x` sees the 63 elements that the store negated. Triton returns -60
  in all 32 rows (the second read of a chunk comes before the next chunk
  negates its last element) and CuTe 65 (the second read of an element
  comes before the next element's store).

  ```python
  for tile_m in hl.tile(m):
      x_tile = x[tile_m, :]
      dst[tile_m, :] = x_tile
      out[tile_m] = torch.sum(x_tile.to(torch.float32), dim=-1)
  ```

  called with `x = buf[:, 15:79]` and `dst = buf[:, 16:80]`, `buf` random:
  the program leaves the old `x` in `dst`. Triton leaves 32 elements
  wrong, one per row, and all 32 row sums: the first element that the
  second chunk loads is the last that the first chunk stored. CuTe leaves
  2015 of the 2048 elements wrong and all 32 row sums: every load after a
  row's first reads what the element before it stored. (At
  `cute_vector_widths [16, 1]`, where a store reaches memory 16 elements
  at a time, 95 elements.)
- Since: on `main` when the entry was added (reproduced at `2058e0628`,
  with the same values).
- Why deferred: a fix ends the sweep between a store and a later load of
  an overlapping view, or refuses to roll the body (a load ahead of the
  store has no sweep to move to: its later chunks follow the store's
  earlier ones), and either needs a proof finer than the tensors'
  storage: one view stored and loaded again at one subscript, and two
  slices of one buffer that do not overlap, are right today and must be
  neither split nor refused. That is a proof per element over the views' offsets and
  strides, where the binding keys only whether two arguments' storages
  overlap (`tensors_have_proven_disjoint_storage`). It changes which
  configs roll, or the code they compile to, on every backend, for
  kernels that pass two views of one buffer and work today, so judging it
  takes every backend's lanes and timings of its own.
- Pinned by: none on a device. The CuTe render of one sweep over views
  shifted like the second kernel's (a load of `x` per element ahead of the
  store of `dst`) is in
  `test/test_cute_dynamic_vector_reduction.py::test_a_roll_restores_no_store_it_accesses_ahead_at_another_address`.

## cute-packet-store-flushes-behind-a-later-access

- Area: CuTe backend, the packet stores of a lane body
  (a looped reduction with `reduction_loops` set at a reduction vector
  width above 1, or a tile lane): a lane body in which statements ahead of
  a packet store access what may be its elements at another address than
  the store's, and a later statement accesses again the elements of that
  store or, in a roll, of any of the roll's packet stores.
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
    its later accesses.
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
- Why deferred: restoring the store is right where the accesses ahead of
  it leave alone what the lane's earlier elements stored, and wrong where
  they reach it. With a view shifted the other way than the first
  example's (`x = buf[:, 15:79]`, `dst = buf[:, 16:80]`), every load
  would read what the element before it stored, where the packets are
  wrong at their lanes' boundaries only. Telling the two apart takes the
  proof per element over the views' offsets that
  `rolled-sweep-interleaves-overlapping-views` waits for, and for a
  pointer a fact about where it points, which the binding does not hold.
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

## cute-static-shapes-leave-overlapping-arguments-unordered

- Area: CuTe backend, where the trace gives each tensor argument a fake
  storage of its own: with `static_shapes=True`, and with or without it
  for arguments that are FakeTensors of an outer trace (Dynamo,
  `make_fx`). A tile body that stores through one tensor argument and
  loads through another argument that shares its storage (the same tensor
  passed twice, a view of it, an overlapping slice of one buffer).
- What is wrong: the accesses through the two arguments are ordered as
  accesses of two tensors. The barrier walk
  (`mark_intra_loop_raw_barriers`,
  `helion/_compiler/loop_dependency_checker.py`) relates accesses by
  storage (`_storage_id`). Under static shapes every argument has a fake
  storage of its own, and the walk merges those of arguments that overlap
  at runtime only for a backend with `orders_overlapping_inputs`
  (`CompileEnvironment.input_storage_aliases`), which Triton sets and CuTe
  does not. So no `cute.arch.sync_threads()` orders a store before another
  thread's load of the stored element through the other argument, and a
  lowering that such a barrier stops takes the load ahead of the store.
  Without `static_shapes` real tensor arguments that overlap get one
  fake storage (`CompileEnvironment._to_fake_tensor`), the walk orders a
  load behind a store through the other argument, and the kernels below
  have the barrier; Triton's have it either way. An argument that is a
  FakeTensor of an outer trace gets a storage of its own whatever the
  setting: rendered on CPU without `static_shapes` for two slices of one
  outer FakeTensor, or for one passed twice, the first kernel below has
  no barrier (not run on a device).

  One fake storage does not order every tile body of two such arguments
  either. With it the arguments are also one name to the lane-loop and
  thread-barrier passes (`_current_rename_groups`,
  `helion/_compiler/tile_strategy.py`), which compare two accesses by
  their subscripts, as those of one tensor, and not by where the two
  views lie in the storage. A store behind another thread's load is
  theirs to order on CuTe (`lane_loops/barriers.add_thread_barriers`),
  not the walk's (`intra_loop_barriers_order_reads`). So without
  `static_shapes` the copy `copy[tile] = x[(n - 1) - tile.index]` through
  two slices of one buffer gets their barrier, and the copy
  `copy[tile_r, tile_c] = x[tile_r, tile_c]` through two views a column
  apart gets none, as under `static_shapes`: at a thread per element,
  launches of it go wrong either way.
  `cute-lane-loop-runs-accesses-lane-by-lane` has that kernel and its
  launches. "Right without `static_shapes`" is said below of this
  entry's kernels, called with real tensors.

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

  The program returns the negated `x`, reversed. On a B200, 384 to 512 of
  the 1024 elements of `out` were wrong in each of 20 launches (512 in
  each at `num_threads=[256]`, a config that the kernel refuses without
  `static_shapes`: no barrier orders the lanes of its lane loop). The
  kernel is right with `static_shapes=False`.

  In a looped reduction at a reduction vector width above 1, the missing
  barrier lets a packet load pass a packet store of the same elements
  (`_cute_looped_unroll_uniform_definitions` lets a packet load pass a
  store's per-lane append, and a barrier stop it):

  ```python
  for tile_m in hl.tile(m):
      dst[tile_m, :] = (-x[tile_m, :].to(torch.float32)).to(dst.dtype)
      out[tile_m] = torch.sum(x[tile_m, :].to(torch.float32), dim=-1)
  ```

  called with one random 32 x 64 bf16 tensor as `x` and as `dst`, at
  `block_sizes [4]`, `num_threads [4, 1]`, `reduction_loops [32]`,
  `cute_vector_widths [16, 1]`: all 32 row sums are those of `x` from
  before the store, the negation of the program's. At that config the
  first kernel of `cute-packet-store-flushes-behind-a-later-access`,
  called with one 32 x 70 view of a random 32 x 80 bf16 buffer as `x` and
  as `dst`, leaves 1028 elements negative, every negative one of the 64
  columns that flush as packets: the chunk that straddles column 70 loads
  `x` per element ahead of the store, at the store's address under
  another name. Both kernels are right at `cute_vector_widths [1, 1]`,
  and without `static_shapes`.
- Since: on `main` when the entry was added (reproduced at `2058e0628`,
  with the same counts).
- Why deferred: `orders_overlapping_inputs` keys every binding of a
  kernel on the overlap partition of its arguments (`_overlap_aliases`)
  and has the barrier walk merge their storages. Set for CuTe, it gives
  the first kernel its barrier, and it changes the cache keys and the
  bindings of every CuTe kernel that is given overlapping arguments, and
  with the barriers the packets and the lane loops of their code. With
  the property alone, five tests of the CuTe CPU lane that pin CuTe's own
  alias specializations fail (in `test_cute_scan_specialization.py`,
  `test_cute_persistent_store_packets.py`,
  `test_cute_interchanged_store_dce.py` and
  `test_cute_register_tile_reductions.py`); the GPU lanes were not run.
  Reconciling the two alias mechanisms and judging the new bindings takes
  the CuTe lanes and timings of their own. For FakeTensors of an outer
  trace the property is not enough: they have no addresses, so the
  partition merges one tensor passed twice alone, and two overlapping
  views of one would need overlap facts that the binding does not hold.
- Pinned by: none.

## sequence-trace-timer-reads-low

- Area: the autotuner's trace timer behind a sequence's work
  (`benchmarking._kernel_trace_samples` with `work_events`, the windows
  `_do_bench_kernel_durations` builds for a `KernelSequenceWork`), in
  every search made inside `benchmark_prelude.timed_behind` in the `flush`
  regime (`autotune_prelude_regime`): the default, and the regime of the
  later kernels of a better-benchmark port. A later kernel of a graph
  that helion.inductor tunes searches in the `cycle` regime, which has
  another timer, unless `HELION_AUTOTUNE_PRELUDE_REGIME=flush` is set or
  `HELION_BENCHMARK_CUDAGRAPH` is off. In such a search: its candidate
  windows and re-timings, once it reads its candidates from the CUDA
  activity trace, which the searches of CuTe do. And every window of its
  final selection that is timed in the `kernel` regime, as the ranking
  regime or as the second column, on any backend (it is CuTe's default
  regime), also where the search kept CUDA events for its candidates.
  The event timers are not affected.
- What is wrong: a call behind the work is read from the start of the
  work's last kernel plus `D`, that kernel's median duration in the five
  runs of [flush, marker, work] that close the traced window, to the end
  of the call's last kernel, and a window reads the median of its settled
  calls. The reading takes the last kernel to run in every call as it
  runs in the closing runs. On a device it does not: the first calls of a
  window run it faster than the later ones (why was not measured; a
  window follows a pause in which the next kernel is compiled or loaded),
  and the closing runs come last. So a call reads low by what its work's
  last kernel is short of `D`, and the window's median is taken over the
  calls after that: each short call moves down among the others, and the
  median with it. Where every call adds the same, as in the reproducer
  below, short calls that are fewer than half of the settled calls leave
  the median as it was, and more than half lower it by what the median
  call is short. Where the calls' own readings are spread, as on a
  device, a minority of short calls can lower the median as well, to a
  lower reading, a short call's own or another call's (calls that end 50,
  20 and 40 us past their work read 40 us; with the first call's work 15
  us short they read 35, 20 and 40 us and the window 35 us, and with it
  40 us short 10, 20 and 40 us and the window 20 us). Where the median
  comes out at zero or less, the window has no reading.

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

  In every call the candidate ends 40 us past its work. The first two
  windows read 0.040 ms: in the second the work ran 1% shorter than in the
  closing runs in 40 of the 100 calls, which the median passes over. In
  the third it did in 60 of them, and the window reads 0.030 ms, 25% low.
  In the fourth it ran 4.1% shorter in those 60 and the median is -0.001
  ms: `_do_bench_kernel_durations` gives such a window no reading ("read
  zero or less behind its work (60 of 100 calls)"), although 40 of its
  calls read 40 us. For a search's candidate or re-timing the timer then
  raises `KernelTraceUnreadable`: the config has no reading (one that was
  re-timed keeps the reading it had), and a search whose first configs
  all lose theirs keeps CUDA events. A window of the final selection
  reads infinite, which the selection takes as an incomplete reading: in
  a round the finalist is left out unless no finalist completes its
  rounds, and in the screen it ranks last, where the incumbent, a pinned
  seed, the default's defender and a releasing twin still go on to the
  rounds.

  The tree's own search shows it on a device. On a B200, at the commit
  that added this entry (on `origin/main` `40c7f4c20`; its trace timer is
  main's, the same `_kernel_trace_samples` and
  `_do_bench_kernel_durations` as at `a5e89668b`), one run of
  `HELION_BACKEND=cute HELION_FORCE_AUTOTUNE=1
  HELION_AUTOTUNE_EFFORT=quick HELION_AUTOTUNE_RANDOM_SEED=1234 python
  benchmarks/cute/better_benchmark/autotune.py sum_sum_sum_db49054473fe
  --backend cute --output record.json` logged "kernel timer read zero or
  less behind its work (k of n calls)" for 34 windows, k from 50% to 99%
  of n. The counts here are of that run. 32 are of the search of the
  kernel behind a 129 us kernel, whose best initial config read 6.3 us:
  12 while it reads its initial population from the trace ("The CUDA
  activity trace read 8 of the initial configs in neither of two
  passes", and those leave the population), 19 candidates ("No reading
  of ...") and one finalist. The other two are finalists of the kernel
  behind a 363 us kernel.

  Every traced window of the benchmark worker was recorded in that run
  (`_kernel_trace_samples` wrapped, its result unchanged): 1,453 windows
  behind a sequence's work, on the port's five later kernels. A window's
  reading is set here against what its candidate ends past the end of its
  own call's work, the median over its calls: what a call reads when its
  work's last kernel runs as long as in the closing runs. (A candidate
  that starts under the work's tail and slows it reads more than that,
  which the timer intends.) Both are computed as medians over every call
  recorded, those of a window's first millisecond included, which the
  timer leaves out (two or three calls in each of the 34 windows above).
  So computed, 33 of the 34 come out at zero or less; the other, with
  148 of its 295 settled calls at zero or less, comes out at +64 ns, and
  is counted below as the timer had it, without a reading. Without each
  window's first two calls, or its first three, the median readings
  below are the same to two places and the counts differ by up to three
  windows.

  - Behind the 363 us kernel the windows read 0.81 of it at the median,
    and 47 of 122 read more than 25% low (2 more have no reading). Behind
    the 129 us kernel: 0.85, and 41 of 143 (32 more have none). Behind a
    44 us kernel, for candidates that end 1.8 to 12.6 us past it: 0.94,
    and 48 of 237. Behind kernels of 12 and 5 us, for candidates that end
    42 us and more past them, all 951 read 0.97 to 1.01.
  - Per window, the work's last kernel read shorter than in the closing
    runs by 7.2 us in the first fifth of the calls and by 0.4 us in the
    last fifth behind the 363 us kernel, by 2.6 and 0.3 us behind the 129
    us kernel (medians over the windows).
  - 95 windows hold a call at zero or less, all behind those three
    kernels. The 34 without a reading are among them; the other 61 read
    0.00 to 1.66 of what their candidate ends past its call's work, 0.45
    at the median.

  The drift was measured more widely on a B200 at `a5e5b3a09`, with the
  windows recorded in the same way. That base predates "[autotuner] Keep
  a traced window behind work when one call reads zero or less" (#5108),
  the only change to `_do_bench_kernel_durations` and
  `_kernel_trace_samples` since, which changed how a window is read from
  its calls and not how it is traced. 16 better-benchmark ports, per
  kernel the old full search's config, three seeds and the untuned
  config, each read once and then three more times in one process, every
  kernel behind the earlier kernels of its port. 553 windows behind a
  sequence's work, on 33 later kernels.

  - The work's last kernel slows down over a window, and the closing runs
    read it as the last calls do. Behind a last kernel of 36 us or more
    (17 kernels), the first fifth of a window's calls runs it 5% to 21%
    shorter than the closing runs on ten and 0.1% to 3.3% shorter on
    seven. Its median duration in the first fifth, in the last fifth and
    in the closing runs, on the ten: 1,052, 1,240 and 1,223 us; 371, 403
    and 402 us; 333, 387 and 383 us; 322, 378 and 376 us; 345, 366 and
    364 us; 168, 184 and 186 us; 128, 134 and 135 us; 44.2, 52.4 and 52.4
    us; 40.0, 50.4 and 51.0 us; 37.3, 40.3 and 40.5 us. On two of the
    seven: 181, 189 and 187 us; 952, 953 and 954 us. Behind a last kernel
    under 36 us, 9 of 16 kernels show 1% or less (3.42 us throughout;
    35.55, 35.55 and 35.65 us), six show 4% to 19% (2.02, 2.50 and 2.50
    us), and on one the closing runs read it shorter than the calls do
    (2.62, 2.62 and 2.11 us).
  - Over all the calls of a window the last kernel read shorter than in
    the closing runs by 2.4 to 11.2 us on nine of those 17 kernels (per
    kernel, the median over its windows): 2.5 us at 38 us, 3.2 us at 47
    and 49 us, 2.4 us at 131 us, 3.5 us at 183 us, 6.3, 11.2 and 8.0 us
    at 357, 372 and 387 us, and 8.9 us at 1.2 ms. On the other eight, of
    41 to 952 us, the median is -1.2 to +1.4 us: +0.5 us on another
    kernel of 47 us, -1.2 us at 377 us (the kernel of 322, 378 and 376 us
    above) and +1.4 us at 952 us among them. Single windows reach 34 us
    at 183 us, 53 us at 387 us and 86 us at 1.2 ms, and 39 and 52 us at
    377 and 952 us.
  - 60 windows hold a call at zero or less (1% to 91% of their calls), on
    10 of the 33 kernels. At that base none of them had a reading. By
    today's rule, estimated from every call recorded then, 46 of them
    read, at 0.02 to 1.33 of what their candidate ends past its call's
    work (0.70 at the median), and 14 have no reading, on 8 kernels: 51%
    to 91% of their calls are at zero or less, behind last kernels of 53
    us to 1.26 ms, for candidates that end 2.2 to 45 us past their call's
    work. (An estimate, not a measurement: the median of all of a
    window's recorded calls, where the timer leaves out the calls of a
    window's first millisecond and keeps no more than the window's count
    of timed calls. The counts are the same without each window's first
    five calls.)
  - Three re-readings of one config in one process were 2.2% apart at
    the median and 20% at the 90th percentile, over the 46 configs whose
    windows all read at that base.

  What a search loses by it: a reading holds what the device drifted in
  its window, two windows of one config differ by it, and configs that
  differ by less rank by their windows. The candidates that add least
  lose most: the fastest configs of a short kernel behind a long one read
  furthest under what they add, and are the first to have no reading, no
  second one when the search re-times them, or an incomplete one in the
  final selection.
- Since: "[autotuner] Time sequence kernels with launch gaps; prefer
  releasing configs" (#4932), which made the reading. Until #5108 a
  window with one call at zero or less had no reading either; that part
  is fixed. On `main` at `a5e89668b`.
- Why deferred: every remedy changes what each window behind a sequence
  costs or reads, and takes a device to judge. A warmup that covers the
  drift is tens to hundreds of launches per window (the first fifth of a
  window's calls still runs the last kernel 5% to 21% short on the ten
  kernels listed above) where a search's windows warm up for 1 ms today.
  Runs of the work alone among the timed calls, in place of the five that
  close the window, lengthen every window and put launches without a
  candidate between the calls it is timed in. Reading from the end of the
  work's last kernel in the same call (the form the change had first) no
  longer charges a dependent launch for slowing that kernel. The change
  that made the reading chose between two forms with cold full searches
  of 239 graphs on a GB300; choosing again takes a measurement of that
  kind.
- Pinned by: the low reading and the window without one, in
  `test/test_benchmark_prelude.py::test_a_traced_window_behind_a_sequence_reads_from_the_end_of_its_work`
  (closing runs that read the work's last kernel 2 and 5 us longer than
  the calls do read a plain launch of 8 us at 6 and 3 us; 12 us longer,
  with every call at -4 us, is no reading: "zero or less").

## cycle-regime-search-settles-on-the-trace-timer

- Area: the timer a search says it reads its candidates with
  (`PopulationBasedSearch._settle_candidate_timer`), in a search that is
  timed behind a benchmark prelude in the `cycle` regime
  (`autotune_prelude_regime`: what helion.inductor sets for a kernel
  timed behind another unless the user chose the regime or turned
  `HELION_BENCHMARK_CUDAGRAPH` off, and
  `HELION_AUTOTUNE_PRELUDE_REGIME=cycle`), on a backend that names a
  short-kernel bound (`Backend.autotune_short_kernel_below_us`: CuTe).
  It is reached where `_settle_candidate_timer` moves a search behind a
  prelude to the trace: the benchmark worker's trace probe succeeds, and
  the search is none of those that the function's docstring lists as
  keeping CUDA events. Under `HELION_BENCHMARK_CUDAGRAPH=1` no search
  reaches it: the provider refuses a prelude there
  (`benchmark_prelude_unsupported`), so none is timed behind the work.
  The reproducer below ran with the variable unset.
- What is wrong: `_settle_candidate_timer` chooses the timer of a
  search's candidates without asking for the regime. Behind a prelude it
  moves the search to the CUDA activity trace whatever its best config
  reads: it asks the worker's trace probe (`_kernel_timer_usable`, a
  profiling session in the benchmark worker), sets `traces_candidates`
  and the provider's `trace_search_candidates`, reads the members of
  the initial population within the trace's reach once more
  (`_read_on_settled_timer`) and logs that it times the candidates "by
  their kernels' durations in the CUDA activity trace". In the cycle
  regime no window is read from the trace: the worker's job hands a
  candidate behind a prelude to `benchmark_prelude.time_sequence_cycles`
  before it looks at `trace_kernel_durations` (`BenchmarkJob.__call__`),
  so a reading is the time the candidate adds to a CUDA-graph replay of
  back-to-back cycles, before the move and after it. The flag is set
  although no window is read from the trace, and what reads it takes
  cycle readings for trace readings:

  - `reads_kernel_durations` is true. A step then counts as a tie
    (`PatternSearch._reading_tolerance`) or as no improvement
    (`DifferentialEvolutionSearch._stop_tolerance`) by
    `pattern_search.trace_tie_tolerance`, one of whose floors is in ticks
    of the trace's clock (`candidate_timer_tick`: 32 ns), and a
    `HeuristicSearch` gives its contests no slack (`_contest`). Where the
    worker's probe fails (a build without CUDA activity, another tool
    holding the activity API) the same search keeps the event timer's
    rules, for the same cycle readings.
  - The members of the initial population within the trace's reach of
    the best (`_settled_reach`) are read a second time, in cycles again,
    and one that has no reading in either of two passes leaves the
    population.
  - The probe's profiling session leaves the CUDA activity API attached
    to the worker process in which the cycles are then timed
    (`_settle_candidate_timer` says what that does to the launches of a
    process).

  ```python
  import torch

  import helion
  from helion.autotuner import PatternSearch
  from helion.autotuner.benchmark_prelude import KernelSequence
  from helion.autotuner.benchmark_prelude import timed_behind
  import helion.language as hl


  @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
  def work(x: torch.Tensor) -> torch.Tensor:
      out = torch.empty_like(x)
      for tile in hl.tile(x.size()):
          value = x[tile]
          for _ in range(24):
              value = torch.sin(value) * 0.75 + 0.25
          out[tile] = value
      return out


  @helion.kernel(backend="cute", static_shapes=True, autotune_prelude_regime="cycle")
  def short(y: torch.Tensor) -> torch.Tensor:
      out = torch.empty_like(y)
      for tile in hl.tile(y.size()):
          out[tile] = y[tile] * 2.0 + 1.0
      return out


  if __name__ == "__main__":  # (the benchmark worker imports this module)
      x = torch.rand(1 << 20, device="cuda")
      y = work(x)
      bound = work.bind((x,))
      sequence = KernelSequence()
      sequence.record(bound.compile_config(bound._config, allow_print=False), (x,), y)
      with timed_behind(sequence.prelude((y,))):
          search = PatternSearch(
              short.bind((y,)), (y,), initial_population=4, copies=1, max_generations=1
          )
          search.autotune()
      print(search.traces_candidates, search.reads_kernel_durations)  # True True
  ```

  On a B200, with the helion of `origin/main` `a5e89668b` and at the
  commit that added this entry, the search of the 2 us kernel behind the
  24 us one logs "Timing every candidate behind a prelude of 1 earlier
  kernel call(s), in back-to-back cycles of the prelude's work and the
  candidate over rotating argument copies" and then "The best initial
  config reads 2.2 us (under 64 us): timing this search's candidates by
  their kernels' durations in the CUDA activity trace", and prints `True
  True`. What the trace's rules, the second reading and the attached
  activity API change in the config a search returns was not measured.
- Since: "[autotuner] Time prelude candidates in back-to-back cycles of
  the work" (#5109), which added the regime and left the choice of the
  timer as it was. The sequences of helion.inductor reach it without a
  setting since "[inductor] Tune a kernel behind the call before in the
  cycle regime" (#5110). On `main` at `a5e89668b`.
- Why deferred: a fix decides which timer a search in the cycle regime
  has, and with it the rules of every such search. Left on CUDA events,
  it gets the rules that were sized for one flushed launch between two
  events (a fixed improvement delta, the contest slack of a
  `HeuristicSearch`); kept on the trace's rules under a true name, its
  ties still count ticks of a clock the cycles are not read by. A cycle
  reading is a median of differences between timed batches of replays,
  and what it repeats to was measured for neither. Either choice changes
  the configs that helion.inductor's sequence tuning returns by default
  on CuTe, and whether the probe's profiling session runs in the worker
  that times the cycles. Judging it takes searches of kernel sequences on
  a device, as the regime itself was chosen (#5109: five GEMM chains on a
  GB300).
- Pinned by: none.

## best-of-k-picks-by-cuda-events

- Area: `autotune_best_of_k > 1` (`AutotuneCacheBase._run_rebench_round`)
  of a CuTe pattern, LFBO or differential-evolution search that settles
  on a finer timer than CUDA events after its initial population
  (`PopulationBasedSearch._settle_candidate_timer`): the CUDA activity
  trace in the benchmark worker for a kernel under 64 us, or batched graph
  replays in the autotuning process for one under 1024 us. (On ROCm the
  round reads its trials' configs on the replays the trials settled on.)
- What is wrong: every trial ranks its candidates on the settled timer, but
  the round that picks among the trials' configs builds a fresh search and
  times them with `benchmark_batch`, whose provider has not settled:
  `trace_search_candidates` and `replay_search_candidates` are False, so
  each config is read between CUDA events around one flushed launch, which
  on a B200 reads in steps of about 2 us with the launch latency in it.
  Trial configs that the trials' timer tells apart can therefore tie in the
  round, and `min` over the round's readings returns the first of the tied
  trials, whichever is faster.
- Since: on `main` since best-of-K (#2652) met the trace-timed searches.
- Why deferred: the round would have to read the configs on the timer the
  trials settled on (settle the fresh search's timer as a search does, the
  trace in the worker), which changes which config best-of-K returns for
  CuTe on NVIDIA, where it has to be measured.
- Pinned by: none.

## retimed-device-fault-stays-a-finalist

- Area: the final selection of every search but the CuTe flash search, on
  every backend; the CuTe flash search quarantines such a config, and so
  does the ROCm search's probe of its best initial config's graph replays
  in the worker (`PopulationBasedSearch._settle_on_graph_replays`), and so
  does a seed-only initial population that settling its timer leaves
  without a reading, for its seeds that ran, before it takes the random
  fallback (`PopulationBasedSearch.benchmark_initial_population`).
- What is wrong: a re-timing in the benchmark worker that leaves a sticky
  device error (an illegal memory access) gives the member an infinite
  reading and leaves its benchmark status as it was
  (`_resolve_isolated_rebenchmark_results`), but the final-selection
  history ranks a config by its lowest finite reading
  (`_finalist_history_perf`, `_member_low_water_perf`), in the snapshots
  it refreshes after a re-timing too
  (`_refresh_benchmarked_members_after_rebenchmark`). The config can stay
  a finalist, and Triton's single-pass
  final verification (quick effort, or
  `HELION_AUTOTUNE_FINAL_SELECTION_ROUNDS=0`), which interleaves its
  finalists in the autotuning process, launches it there again, where the
  same fault leaves the caller's device context unusable.
  `best_perf_so_far` also keeps the faulted config's reading.
- Since: on `main` when the entry was added.
- Why deferred: the history ranks by low-water readings and keeps a failed
  duplicate's last successful snapshot by design; dropping a config whose
  re-timing faulted takes the
  quarantine of the CuTe flash search's verified history (its member, its
  snapshots, its source aliases,
  `_invalidate_cute_flash_rebenchmark_failures`) to every search, which
  changes which configs reach the final selection on every backend.
- Pinned by: none.
