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
  binds a tuple target (`a, b = y, z`) to the tensor itself. With
  `x = torch.arange(8.0)`, `y = x + 100`, `z = x + 200`,
  `s = torch.tensor(7.0)` and `out` of zeros, each form in a kernel of its
  own, bound on the CPU at `main` 9f249f95a:

  1. A load, a store or a prefetch addressed through the name. A load or
     a store (`w = y; out[tile] = w[tile]`, `w = out; w[tile] = y[tile]`)
     raises a `KeyError` of the copy's `FakeTensor` when the code is
     generated, under Triton, CuTe and Metal; under Pallas the store does,
     and the load's code holds the undefined name `_host_tensor`. CuTe's
     computed-fragment path follows the copy and compiles such a kernel
     (`renamed = x; out[batch, :, :] = renamed[batch, :, :] + 1.0` over
     static shapes with a tile of block 1). A prefetch
     (`w = y; hl.prefetch(w, [tile])`) raises the same `KeyError` under
     Triton where it has PTX; where the prefetch is dropped (CuTe, Pallas,
     Metal, and Triton without PTX) the copy's own statement stays in the
     code and names the undefined `_host_tensor`, a `NameError` at the
     launch.
  2. Another use of the name compiles to the undefined name, a
     `NameError` at the launch, on the four backends: an operation
     (`w = s; out[tile] = x[tile] + w`, which is refused with
     `HostTensorDirectUsage` when it names `s` itself), and a branch or an
     inner loop that reads the name, if only for its size
     (`w = y`, then `if x[0] > -1: out[tile] = x[tile] + w.size(0)`).
     A name that a branch or a loop binds to one of two
     tensors (`if x[0] > -1: v = y`, `else: v = x`, then
     `hl.store(out, [slice(None)], v)`) is a join of two copies, which no
     refusal follows: its uses raise the `KeyError` of form 1 or compile
     to the undefined name, and read no other tensor's values. (An operand
     of a memory operation that is refused under the tensor's own name is
     refused under a name of one tensor as well.)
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
     element, 7 of 8. Tuple targets that a loop swaps (`a, b = y, z`,
     then in `for i in hl.grid(8)`: `out[i] = a[i]` followed by
     `a, b = b, a`) store `y` in every element where eager stores `y` and
     `z` in turn, 4 of 8. Run in Triton's CPU interpreter and on CuTe's
     thread simulator.
  4. An item of a host list is the item that the tracer holds, whatever
     device code did to the list before. With `cached = [x]` above the
     loop and `def _swap(items, tensor): items[0] = tensor` in the
     kernel's module, `_swap(cached, y)` followed by
     `out[tile] = cached[0][tile]`, or by `v = cached[0]` and
     `out[tile] = v[tile]`, stores `x` where eager stores `y`; and
     `if x[0] > 100: cached[0] = y` (not taken) followed by the same reads
     stores `y` where eager stores `x`: 8 of 8 elements in each, in
     Triton's CPU interpreter and on CuTe's thread simulator.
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
- Why deferred: for 1 to 3 the fix changes what the tracer binds for a
  name (the tensor in place of the copy, and a join of what a branch or a
  loop binds), or resolves a copy to its tensor at the bind from the
  record that `_new_var` and `_phi` keep (`CompilerState.ssa_inputs`),
  which the tile-dependency analysis reads to tell allocations apart.
  Both change which programs bind and what every later pass is handed: a
  built version of the first passed the CPU lanes and refused the kernels
  of `test/test_tile_dependency.py::TestTileDependency::test_ssa_copies_keep_allocation_identity`
  and `test/test_distributed.py::TestDistributedTileDependencies::test_peer_view_ssa_copies_keep_their_owner`,
  which read a name in an inner loop and rebind it there. A drafted
  version of the second (not in the repository), which also handed out
  what a branch or a loop binds, failed at its first reading: two kernels
  that are right on `main`, a static loop's element bound again inside a
  branch or an `hl.grid` loop, no longer compiled, and a stride read
  through a name of two tensors was wrong where `main` raises. Judging
  the fix takes tables of its own against that model. A refusal is no fix
  for form 1: its remedy, a load, does not apply to the tensor that a
  load, a store or a prefetch addresses. For 4, the type and the
  traced value of a list are one object for every statement that names
  it, with no order of changes: following a change means versions of
  containers in type propagation and in the tracer. For 5, a name with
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
  (form 3 with the branch, in Triton's CPU interpreter).

## api-function-marks-on-a-wrapper

- Area: a user's function that carries the attributes of an API function
  (`functools.wraps`, `functools.update_wrapper`) and is taken for that
  function where it reaches a kernel: named in the kernel's text, or as a
  value (a kernel argument, an element of a container: its lifted copy
  keeps the attributes). Three kinds: a wrapper of a device loop
  (`hl.tile`, `hl.grid`, `hl.jagged_tile`); a wrapper, called on the host,
  of one of the seven API functions that host code may call
  (`hl.specialize`, `hl.register_block_size`, `hl.register_tunable`,
  `hl.barrier`, `hl.pdl_wait`, `hl.pdl_launch_dependents`,
  `hl.prefetch_code`); and a wrapper of one of the two of them that device
  code may call too, called there (`hl.register_tunable`,
  `hl.register_block_size`). The places that ask `is_api_func` of such a
  value: type propagation (`CallableType.propagate_call` in
  `helion/_compiler/type_info.py`, `visit_For` in
  `helion/_compiler/type_propagation.py`), the code generation of a device
  loop and of a host call (`helion/_compiler/generate_ast.py`) and the
  opaque-call test of `helion/_compiler/device_ir.py`. Every backend.
  Reference mode runs the wrapper's body and is right.
- What is wrong: `is_api_func` reads the `_helion_api` attribute, and
  `functools.wraps` copies it with the rest of an API function's
  `__dict__`, so these places take the wrapper for the API function it
  wraps. The call is typed by that function's type function from the
  call's arguments, a loop or a host call is generated by its code
  generator, and the wrapper's body is not what the kernel does:

      @functools.wraps(hl.tile)
      def first_half(n):
          return hl.tile(n // 2)

      for tile in first_half(out.size(0)):   # loops over every element
          out[tile] = x[tile] + 1

  Measured on a B200 under Triton and CuTe: that kernel loops over all 128
  elements where its text asks for 64; a wrapper that takes the tensor
  (`hl.tile(t.size(0))`) writes 7 of 128; a wrapper of `hl.specialize` of
  half the size, called on the host, loops over the whole size; what a
  wrapper's body adds (`hl.tile(n, block_size=16)`) is not in the kernel.
  A wrapper with another calling convention than the function's raises
  `InternalError: TypeError` for six of the seven: for `hl.specialize` on
  the host and for `hl.register_tunable` on the host and in device code,
  whose type functions do not take the wrapper's arguments, and on the
  host for `hl.barrier`, `hl.pdl_wait`, `hl.pdl_launch_dependents` and
  `hl.prefetch_code`, whose host call has `too many positional arguments`
  for the code generator. `hl.register_block_size` takes a first argument
  for its minimum; in device code outside a loop's `block_size` the device
  walk runs its wrapper's body (a body that calls the function is refused
  by that call, `NotAllowedOnDevice`), and the type function has
  registered a block size that nothing uses. A wrapper that only passes
  its arguments on is right. Not part of this:
  - a wrapper of an API function for device code that is no loop
    (`hl.atomic_add`, `hl.load`, `hl.device_print` and the like). It is a
    helper, typed and traced through its own body (`is_device_op_wrapper`);
  - a wrapper called in device code where the function may not be called.
    Taken for the function, it is refused with the function's own error
    before an argument is read, whatever its calling convention, for
    `hl.specialize`, `hl.barrier` and the three PDL functions
    (`SpecializeOnDevice`, `BarrierOnlyAllowedAtTopLevel`, `PdlPlacement`).
    For `hl.specialize` the same function without the attributes is not
    refused: a helper's call of `hl.specialize` in device code compiles
    and runs.
- Since: on `main` when the entry was added.
- Why deferred: the fix alters kernels that work today and takes a design.
  In each of the three kinds the same function without the attributes does
  not compile or does not run, so there is no helper path for the wrapper
  to take. A helper cannot return a device loop (`TorchOpTracingError`). A
  host helper that calls `hl.specialize` is typed through the fake, and
  then the host code runs it at the kernel's call, outside a compile
  (`NotInsideKernel`). `hl.register_tunable`'s fake refuses a helper, on
  the host and in device code (`TypeInferenceError`), and the other five
  have no fake (`TorchOpTracingError`; `NotAllowedOnDevice` where the
  device walk makes the call). So a kernel that calls a wrapper which
  passes its arguments on to one of them compiles only because the wrapper
  is taken for the function. Making the body count takes device loops and
  host API calls made through helpers; refusing every such wrapper breaks
  the ones that are right.
- Pinned by: `test/test_closures.py::TestClosures::test_a_wrapper_of_a_device_loop_is_still_the_loop`.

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
  `_walk_input_tensors`), every backend: a tuple or list whose items share
  holders of numbers, as a kernel argument or as the default of a function
  argument.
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
  key would have to share what the value shares, in the three walks and in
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

## pallas-nested-fori-loops-stage-one-tensor

- Area: Pallas backend, `pallas_loop_type="fori_loop"`: nested loops that
  each stage the same tensor through a DMA scratch of their own
  (`codegen._find_dma_scratch_loop`, `vmem_name`, the fori loops' DMA
  schedule).
- What is wrong: a wrong result without an error.

  ```python
  for _ in hl.grid(1):
      for tile_m in hl.tile(m):
          out[tile_m, :] = x[tile_m, :] + 1.0
          for tile_n in hl.tile(n):
              out[tile_m, tile_n] = out[tile_m, tile_n] + 2.0
  ```

  With `x` of 128 x 256 at `block_sizes=[128, 128]` every element of the
  result is `x + 5` where eager gives `x + 3` (measured under
  `pallas-interpret` on upstream main at a2f18c2d0; nothing ran on a
  TPU). The outer loop stages a row of `out` in `out_buf` and writes it
  back when its body ends; the inner loop copies its columns from HBM
  into `out_buf_1` and back. The inner load and store name the first
  loop that stages the tensor, the outer one, so each of the two inner
  iterations adds 2 to the whole row in `out_buf`.

  A store through a new axis would reach the same code
  (`out[tile_m, None, :] = (x[tile_m, :] + 1.0)[:, None, :]` in place of
  the first store, `out[tile_m, None, tile_n] = ...` in place of the
  inner one, or a store in a loop of its own beside the two). It is
  declined by name (`BackendUnsupported`,
  `codegen.note_new_axis_write`): a store or an atomic with a `None` in
  its subscript into a tensor that two nested loops stage anywhere in
  the kernel. On upstream main at a2f18c2d0 such a store raises JAX's
  ``Invalid shape for `swap` `` (`Value shape: (128, 1, 256)`), because
  the value kept the new axis.

  `_find_dma_scratch_loop`'s comment calls the remedy local: resolve
  against the current loop. Tried (the innermost loop on the statement
  stack): the inner load and store then name `out_buf_1`, and every
  element is `x + 1`. The inner loop reads HBM before the outer loop's
  row has been written there, and the outer loop's write-back then
  covers what the inner loop stored.
- Since: on `main` when this entry was added; the lookup's comment and
  the expected failure came with "[pallas] Fix ragged/data-dependent
  fori_loop stores (#2804)".
- Why deferred: no choice of scratch for the inner access is right while
  two scratches hold one tensor without being kept coherent: the outer
  loop's pending store has to reach the inner loop before it reads (a
  flush, or staging the inner loop from the outer scratch), and what the
  inner loop stored has to reach the outer scratch before its write-back.
  That is a redesign of how nested fori loops stage a tensor, and its
  DMA ordering has to be judged on a TPU.
- Pinned by: the expected failure
  `test_fori_loop_nested_same_tensor_scratch_miscompiles` of
  test/test_pallas.py.

## pallas-emit-pipeline-loop-reads-a-tensor-it-stores

- Area: Pallas backend, an inner loop that `pallas_loop_type="emit_pipeline"`
  lowers (`tracing_ops._codegen_emit_pipeline`): a tensor that the loop's
  body loads before it stores it. Measured under `pallas-interpret`;
  nothing ran on a TPU, so whether the device has it is not known.
- What is wrong: a wrong result without an error.

  ```python
  # out, x: float32, 128 x 256; static shapes, block_sizes=[128, 128],
  # pallas_loop_type="emit_pipeline"
  for tile_m in hl.tile(out.size(0)):
      for tile_n in hl.tile(out.size(1)):
          out[tile_m, tile_n] = out[tile_m, tile_n] + x[tile_m, tile_n]
  ```

  Eager gives `out + x`; every element comes back NaN (32,768 of 32,768).
  The pipeline streams a tensor that the body stores through an output
  buffer, also where the body loads it (`if key in loop_window.stored:
  continue  # Handle as output instead`), and nothing fills an output
  buffer ahead of the body: the load reads what the buffer held, NaN
  under the interpreter. The same holds for `out[S] += x[S]`,
  `out[S] = out[S] * 2.0`, a load and a store in two statements, and
  `out[S] = torch.where(mask[S], x[S], out[S])`, which is wrong where the
  mask is false. A statement that does not load the tensor it stores is
  right, and so is a load behind the loop's first store of the tensor
  (`out[S] = x[S] * 2.0; out[S] = out[S] + 1.0`), which reads what that
  store put into the buffer. The kernel above is right under `fori_loop`,
  whose scratch is filled and copied out. With dynamic shapes the
  pipeline raises JAX's `TypeError: Shapes must be 1D sequences of
  concrete values` under the interpreter.

  On upstream main at 9f249f95a and at the commit that adds this entry:
  read-modify-write statements in an inner loop, 504 cells (five
  statements and a control; nine sizes and block configs; the loop
  types; static and dynamic shapes): 66 are wrong, each under
  `emit_pipeline`, named or as the default of a loop with static bounds;
  328 are right and 110 raise.

  A store with a `None` in its subscript into such a tensor
  (`out[tile_m, tile_n, None] = out[tile_m, tile_n, None] + ...`) is
  declined by name (`BackendUnsupported`,
  `tracing_ops._decline_new_axis_store_loaded_first`) rather than added
  to the kernels that reach the defect. On upstream main at 9f249f95a it
  raises JAX's ``Invalid shape for `swap` `` (`Value shape: (128, 128,
  1)`), because the value kept the new axis. A `None` in the load alone
  (`out[tile_m, tile_n] = (out[tile_m, tile_n, None] + ...)[:, :, 0]`)
  compiles on upstream main and is wrong there as the kernel above.

  A store of a scalar of another dtype is not declined. With an int
  argument `n` and a float32 `out`,
  `y[tile_m, tile_n] = out[tile_m, tile_n] * 2.0; out[tile_m, tile_n] = n`
  raises JAX's ``Invalid dtype for `swap` `` on upstream main at
  9f249f95a; the store converts the scalar now, the kernel compiles, and
  under `emit_pipeline` with static shapes `y` is wrong in every element
  (it is right under `fori_loop`).
- Since: on `main` when this entry was added.
- Why deferred: the remedy is not local to the pipeline's specs. Tried:
  an `emit_pipeline` loop whose body loads a tensor before it stores it
  streams no tensor, so that each access reads and writes the tensor's
  own ref. That decides more than this statement. A streamed store is
  clamped to the loop's end along the pipeline's dims, and a store to a
  tensor's own ref writes its whole block
  (`pallas-tile-loop-over-part-of-a-dim`), so every other store of the
  loop over part of a dim changes what it writes. A refusal for the
  stores that lose their clamp left out the target of a store through
  an index tensor, which the pipeline never streamed, and a kernel that
  raised became wrong. Where a store's extent is decided, streamed or
  not, has to be one place before a loop can leave the pipeline. Whether
  the unstreamed body is right on the device, and what the loop costs
  without its buffers, takes a TPU to judge. Streaming the tensor
  through an input and an output buffer of one window has not been
  tried.
- Pinned by: `test_new_axis_store_into_a_tensor_that_a_pipeline_loads_first`
  of test/test_pallas_subscript_stores.py holds the refusal of the store
  through a new axis. No test holds the wrong result.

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
  shapes. And with the body

  ```python
          y[tm, tn] = out[tm, tn] + x[tm, tn]
          if flag > 0:
              out[tm, tn] = y[tm, tn] + 1.0
  ```

  the branch's store does not reach `out`: every element differs from
  eager's `out + x + 1` under `fori_loop`, where `out` comes back as it
  was passed in, and under `emit_pipeline` with static shapes.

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

  On upstream main at 9f249f95a and at the commit that adds this entry:
  a branch that loads or stores the loop's own window or the tile's rows
  whole, 40 cells (four such bodies and one without a branch; `flag` 0
  and 1; the two loop types; static and dynamic shapes): 10 are wrong,
  each with `flag = 1`; 14 are right and 16 raise.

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
  takes in a branch's load counts as loaded before it is stored, which
  is `pallas-emit-pipeline-loop-reads-a-tensor-it-stores` and takes that
  entry's decision first. And the fix adds transfers to a `fori_loop`'s
  DMA schedule, the scratch's fill ahead of the body and its copy-out
  behind it, for a tensor that only a branch touches: their order around
  the branch has to be judged on a TPU.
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
  this entry, each in an inner loop that stages the target; there 1,632
  are right and 828 raise.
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
  and 525 raise. At the commit that adds this entry the 108 are right,
  and the 440 under `fori_loop` and `emit_pipeline` are as they were.
- Since: on `main` when this entry was added.
- Why deferred: the fix is in the staging that every inner loop goes
  through, not in the scatter. The store has to count there as a load
  of its block, so that a `fori_loop` fills its scratch ahead of the
  body: one more transfer per iteration for such a kernel. An
  `emit_pipeline` loop does not fill an output buffer, so there the
  target has to leave the pipeline, which is the decision of
  `pallas-emit-pipeline-loop-reads-a-tensor-it-stores`: the extent of
  the loop's other stores changes with it. Whether the added transfer is
  right on the device beside the copy out, and what it costs, takes a
  TPU to judge. A refusal of the form would refuse the kernels whose
  index names every row, which are right.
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
  block's end get what the statement computes from 0.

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
  and has the wrapped number past it, as the form above has.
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
  as compares and selects.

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
  covered chains with eager; a fix for a form above adds it there.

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

## index-tensor-out-of-bounds

- Area: compiled kernels, Triton and CuTe backends: a load or a store in a
  device loop through an index tensor.
- What is wrong: compiled code does not consistently bound tensor indices.
  Ordinary Triton pointer accesses can omit the mask
  (`tl.store(out + (indices_0 + 1) * 1, v_2, None)`). Triton tensor
  descriptor loads check that the tile overlaps the tensor before narrowing
  its origin; lanes outside the tensor return zero, including on the masked
  pointer fallback for an overlapping tile with an invalid native origin.
  CuTe can check only
  `index < size` for a vector index or a scalar loaded or computed in device
  code, so a negative element can read or write outside the tensor.
  CuTe checks both bounds at the original integer width for a rank-zero
  tensor argument used directly as the index: an out-of-range load returns
  zero, and an out-of-range store or atomic does not write. This does not
  extend to an index loaded explicitly with `idx[()]`.
  With CuTe's
  `cute_staged_indexed_rows` enabled, a matched BF16 projection bank is
  an exception: its scalar fallback wraps in-range negative flattened row
  indices and checks both ends, even if no site can use shared staging.
  If the compiler cannot identify the emitted scalar phase, it rejects
  the staged configuration. Other indexed reads do not gain this guard. See
  `test/test_cute_staged_indexed_rows.py::test_fixed_rows_replay_signed_inputs_and_negative_bank_indices`.

  ```python
  for tile in hl.tile(out.size(0)):
      out[tile.index + 1] = (tile.index + 1).float()
  ```

  With `out` a view of four elements of a larger buffer, the Triton code,
  run through Triton's CPU interpreter, writes 4.0 into the buffer element
  behind the view; `out[tile] = x[tile.index + 1]` reads that element.
  Reference mode does not follow: it stores the elements in range only, and
  a load returns the edge element.
- Since: on `main` when this entry was added.
- Why deferred: a fix decides what an index out of range means in device
  code (eager PyTorch raises) and adds a mask or a check to every indexed
  load and store of every backend, whose generated code and timing change.
- Pinned by: reference mode's side only (no test holds the compiled store),
  in
  `test/test_ref_eager.py::TestRefEagerMisc::test_store_leaves_out_index_elements_out_of_range`.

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
- Since: reproduced on `main` at `5a17ffd4f` and on the rebased parent
  `83addb13d`.
- Why deferred: inserting a trapping check before every nested loop
  prevented 202 existing CuTe tests from selecting or compiling their
  schedules, including collective matmuls with bounds read from GPU
  memory. A general fix must preserve those schedules while widening their
  counters or checking their operands before narrowing.
- Pinned by: none for the incorrect no-gather result.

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

## memory-op-facts-behind-new-axis

- Area: the device-IR analysis whose `memory_op_facts` the autotuner's
  seeds and heuristics read (`helion/_compiler/device_ir_analysis.py`),
  every backend: a load or a store whose subscript holds `None`.
- What is wrong: a fact takes its per-dim tuples (`subscript_block_ids`,
  `subscript_strides` and the tuples beside them) by position in the
  subscript, and a `None` takes a position and no dim of the tensor, so
  behind it the tuples are a dim off.

  ```python
  for tile_m, tile_n in hl.tile([m, n]):
      out[tile_m, tile_n] = x[tile_m, tile_n] + bias[None, tile_n]
  ```

  The load of `bias` records `subscript_block_ids == (None,)`, where
  `bias[tile_n][None, :]` records the column tile's block. A store
  `out[None, tile_m, tile_n] = ...` into an 8 x 64 `out` records
  `(None, row)` with strides `(64, 1)`: the row tile on the stride-1 dim.
  What reads the tuples misses the access or takes the wrong tile for a
  dim. No wrong result is known; the CuTe store policy does not read the
  store facts of a kernel that has such a store.
- Since: on `main` when this entry was added.
- Why deferred: the correction is local, but it changes what the heuristics
  see for kernels that work today, and with that the seeds, hints and
  policies those kernels get on every backend. It takes a census of the
  configs that change and timings of its own.
- Pinned by: the store's tuples, in
  `test/test_cute_packet_store_policy.py::test_a_store_under_a_new_axis_keeps_the_policy`.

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

## vector-lane-reduction-hoist

- Area: CuTe backend, `hoist_warp_reduce` and the lane loops it leaves
  alone, at configs with a `cute_vector_widths` entry above 1.
- What is wrong: the pass that runs a vector lane loop's cross-thread reduce
  once per tile does not check the loop's other statements, and a loop it
  leaves alone keeps a per-lane reduce whose result is read as the tile's.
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
- Since: on `main` when this entry was added.
- Why deferred: the passes decide from the text of generated code, by
  patterns that each know some spellings, and a fix of these forms leaves
  the next spelling open. It needs a redesign: one parser for every
  cross-thread reduce, hoisting only bodies whose every statement it
  recognizes, and a model of the lane loop to test it against.
- Pinned by: none.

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

## fused-product-drops-carried-binding

- Area: CuTe backend, `fuse_fma`, default configs included.
- What is wrong: a product that one addition reads is fused into that
  addition and its statement deleted, also when its name is read again
  after the loop.

  ```python
  other = hl.zeros([tile_m], dtype=torch.float32)
  last = hl.full([tile_m], 100.0, dtype=torch.float32)
  for tile_n in hl.tile(n):
      v = x[tile_m, tile_n]
      last = torch.amin(v, dim=-1) * 0.01
      other = last + 0.5
  out[tile_m] = other * 1000.0 + last
  ```

  At the default config the tile loop holds
  `other = cute.math.fma(amin, v_0, v_2)` and no statement that binds
  `last`, which keeps its initial 100. With the pass replaced by the
  identity the statement is there.
- Since: on `main` when this entry was added.
- Why deferred: the pass counts a product's reads by name, ahead of the pass
  that renames loop-carried values. A fix changes which products contract,
  and with that the floating-point results of kernels that compile today,
  so it needs a census of generated code and a GPU run of its own.
- Pinned by: none.

## carried-update-repeats-per-lane

- Area: CuTe backend, the placement of statements in lane loops, default
  configs included.
- What is wrong: a tile loop's carried update is placed inside the lane loop
  when the loop body also holds a nested tile loop with a reduction, so it
  runs once per lane. Inside `for tile_m in hl.tile(m):`, with `x` and `out`
  fp32 of m x n:

  ```python
  run = hl.zeros([tile_m], dtype=torch.float32)
  for tile_a in hl.tile(n):
      va = x[tile_m, tile_a]
      acc = hl.zeros([tile_m, tile_a], dtype=torch.float32)
      for tile_b in hl.tile(n):
          vb = x[tile_m, tile_b]
          acc = acc + torch.tanh(va[:, :, None] * vb[:, None, :]).sum(-1)
      run = run + 1.0
      out[tile_m, tile_a] = acc * run[:, None]
  ```

  At the default config on a 16 x 16 input, the generated code, executed on
  the CPU, stores 240 of 256 elements that differ from reference mode. The
  same loop without the nested one is right.
- Since: on `main` when this entry was added.
- Why deferred: refusing the placement would refuse the default config of
  such a kernel, so the fix is a lane split that keeps the carried update
  outside the lane loop: a change to how lane loops are built, with the
  CuTe GPU lanes behind it.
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
  widens to Int64, read under `debug_dtype_asserts`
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
  off and checks the stores above without the asserts.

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
  `hl.inline_triton`, and in the launcher and the helpers that an export
  carries ahead of the kernel. A parameter of that name does the same to
  the loads inside the host function. Each kernel below runs under names
  that are no builtin's. Measured on a B200, on main at `20a27a1f3`:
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
  - Exported. The dependency-free Triton export of
    `def enumerate(x, y)` that stores `x[tile] + y[tile]`, run in an
    interpreter without helion, fails in its first launch with
    `TypeError: enumerate() missing 1 required positional argument: 'y'`
    (the inlined launcher calls `enumerate` in every launch). The
    standalone CuTe export of the same kernel named `zip` fails with
    `TypeError: zip() got an unexpected keyword argument 'strict'` in
    `_standalone_validate_args`. The AOT standalone file of the kernel
    named `tuple` with a static dispatch key fails in its dispatcher
    (`TypeError: missing a required argument: 'y'`), and the structural
    writer's file of the kernel named `int` raises
    `ValueError: AOT key returned an invalid config index`.
  - Under the Pallas interpreter. The torch standalone of the add kernel
    named `len` fails in `_pallas_prepare_args`
    (`TypeError: len() missing 1 required positional argument: 'y'`) and its
    pure-JAX module in the kernel's own entry
    (`ValueError: zip() argument 2 is shorter than argument 1`).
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
  product in a loop the CTA runs again.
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

## fused-nvfp4-layout-compared-on-samples

- Area: CuTe native NVFP4 contraction with `cute_scaled_prepare="fused"`
  (`helion/_compiler/cute/block_scaled_fused.py`), which reads the packed
  operands and their swizzled scales in place.
- What is wrong: `fused_geometry` takes the kernel's byte and scale
  addresses for the layouts its consumer reads when the two agree on
  sample points (`_sample`: rows 0 to 383, `rows - 129` and `rows - 1`; K
  groups 0 to 11, `groups - 5` and `groups - 1`). An address that differs
  elsewhere is accepted, and the consumer then reads the plain layout. In
  the kernel of `examples/nvfp4_gemm.py`, add
  `(tile_k.index[:, None] // 12) % 2` to `w_scale_offsets`: with K = 512
  (32 groups) the kernel reads the next scale byte for groups 12 to 23.
  Bound on a CPU target at 256 x 256, with a weight scale tensor one byte
  longer, and rendered with `helion.Config(block_sizes=[64, 32, 2],
  cute_scaled_mma=True, cute_scaled_prepare="fused",
  cute_scaled_cluster_m=1, cute_scaled_tile_n=128, cute_scaled_tile_k=128,
  cute_scaled_stages=2)`, the plan in the generated code is
  `prepare="fused"` for a row-contiguous and for a K-contiguous weight:
  products of groups 12 to 23 use the wrong scale byte wherever
  neighbouring bytes differ. (Without `cute_scaled_cluster_m=1`, and for
  the row-contiguous weight on 256-column tiles, the plan is the tiled
  preparation.) `_side_mode` compares the operands' byte addresses on the
  same samples.
- Since: on `main` when the entry was added (`6972d8c3b`).
- Why deferred: a comparison at every row and group is too slow at real
  shapes, so a sound proof compares the address recipes themselves. The
  planner hands this module rendered expressions, not recipes: the fix
  replaces the eligibility check and the form its inputs take.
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

## precompile-reap-has-no-deadline

- Area: the autotuner's reaps of the children it kills or waits for. The
  precompile queue (`PrecompileFuture.cancel`, the timeout branch of
  `PrecompileFuture._mark_complete`, and `PrecompileFuture.__call__`, which
  the baseline precompile uses), fork and spawn mode, every backend with a
  precompile pool; and the render pool's workers (`RenderFuture.wait` and
  `RenderFuture.cancel`).
- What is wrong: after it kills a child's process group with SIGKILL, the
  parent reaps the child with `process.join()` and no timeout
  (`PrecompileFuture.cancel`, the timeout branch of `_mark_complete`,
  `RenderFuture.wait` after a render timeout, `RenderFuture.cancel`). The
  join returns once the kernel has torn the child down. A child that stays
  in an uninterruptible state (a device driver that does not finish its
  teardown) is never reaped, and the search hangs in the join, past every
  autotune timeout and budget and with no message that the reap stalled
  (the timeout branch, with failure reports on, has warned "SIGKILL
  required" before; `cancel` says nothing).
  The joins that are given a timeout above zero do not bound the wait
  either: `process.join(self.seconds_left())` in
  `PrecompileFuture.__call__`, `process.join(10)` after the SIGTERM of
  the timeout branch, and in `RenderFuture.wait` the join for the time
  the render has left and the `process.join(10)` after its SIGTERM.
  `multiprocessing`'s `Popen.wait(timeout)` waits that long for the
  child's sentinel only; once the sentinel reads end-of-file it calls
  `waitpid` without `WNOHANG`, unless the timeout is zero (CPython 3.13,
  `multiprocessing/popen_fork.py`; `RenderFuture.wait` passes zero once
  the render's deadline has passed, and that join does not block). A
  child that has closed its descriptors and is still in teardown holds
  that call, for any timeout above zero. A spawn-mode precompile child
  runs the kernel on the device. A render worker never touches the
  driver, but it can stall in uninterruptible I/O (the `fsync` of its
  result file in `_write_result_file`), which holds the reap after
  SIGKILL in the same way.
  The benchmark worker bounds the same wait
  (`benchmark_worker._wait_for_exit`, whose docstring records a teardown
  that held such a `waitpid` for over a minute on a loaded GPU): it polls
  instead of blocking, refuses another worker while the killed one's
  sentinel stays open, and otherwise starts one beside it after a further
  bounded wait, with a warning.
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
  anew and does not reach it. The launcher compares a tensor with the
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
    `_tcgen05_grouped_static_size_arg`). The two tables of external
    direct pointers are not among them: the launcher holds them to int64
    and int32 on every such launch
    (`_tcgen05_grouped_external_direct_metadata_args`);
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
  - the tensors of the kernels of eight other plan kinds, of the 26 in
    the registry of host wrapper emitters (`HOST_WRAPPER_EMITTERS`)
    when this entry was written (the SM120 block-scaled and attention
    lowerings have since added two kinds, which this entry does not
    cover). Their plans name tensors and no type, or no tensor. Each
    kind, with
    the function under `helion/_compiler/cute/` that writes its plan,
    and among the tensors that the plan names:
    - the two operands and the output: `helion_warp_mma_gemm`
      (`codegen_warp_mma_gemm`; also the inputs of its epilogue, and by
      name the offsets of a grouped kernel) and `gathered_mma_tma`
      (`emit_gathered_mma_region`);
    - operands, scales, output and workspace, and the types that the
      kernel rounds in (`round_dtypes`): `block_scaled_mma`
      (`to_wrapper_dict`);
    - the tensors of its TensorMaps: `helion_paged_attention`
      (`codegen_paged_attention`) and `helion_mma_dag_tma`
      (`tma_wrapper_plan`), the second with each element's size in
      bytes;
    - every tensor of its program: `helion_mma_dag_alias`
      (`mma_dag_alias_plan`);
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
    neither compares a tensor's element type.
  - Not part of the gap: two kinds of the tcgen05 family that name no
    type of their own (`tcgen05_grouped_static_persistent`,
    `helion_tcgen05_split_k`). The operands and outputs of their kernels
    are compared by the operand and output plans beside them, where a
    kernel has those (the split-K kernel that was rendered has an
    operand plan and no output descriptor: its output is of the first
    form above). The split-K plan names no tensor, and of the integer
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
