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
  this entry names the tensor at the launch. For 4, the type and the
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
  (form 3 with the branch, in Triton's CPU interpreter),
  `test/test_unloaded_host_tensors.py::test_a_copy_that_only_a_dropped_prefetch_takes_has_an_entry`
  (form 1, CuTe's and Pallas's code) and
  `test/test_unloaded_host_tensors.py::test_the_record_names_an_inner_loop_or_a_branch_by_its_words`
  (form 2's record on the four backends).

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
  for tile in hl.tile(x.size(0)):  # x, y: 262145 int64 elements
      out[tile] = x[tile] + y[tile]
  ```

  starts its search at blocks of 32 with 128 units and at blocks of 16
  with 148 (CuTe, CPU bind, the probe patched to each count). So a kernel
  bound for device 1 gets one floor or the other by which device the
  process asked about first. Seeds that read the floors follow them,
  bound the same way. The `cute_subwarp_rows` seeds of a row sum over an
  fp32 `x` of `[262145, 64]` (`out[tile] = x[tile, :].sum(-1)`) take
  blocks of 32 rows with 128 units and of 16 with 148. The fallback seed
  (`CuteFallbackTileHeuristic`), the one seed of an int32 add over
  `[3001, 289]` tiled along both dims, takes blocks of `[32, 2]` and of
  `[16, 2]`. Its `get_seed_configs`, called on the 262145-element loop
  above, returns 32 threads on a block of 32 with 128 units and no seed
  with 148, but a bind does not plant it there:
  `cute_pointwise_min_blocks` seeds that loop, alike at both counts.
  These are reproduced configuration results, not measurements on mixed
  hardware.
- Since: on `main` when the entry was added (the probe and the floors
  reproduced at `377b8f286`, the floors again at `a5e5b3a09`).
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

## index-tensor-out-of-bounds

- Area: compiled kernels, Triton and CuTe backends: a load or a store in a
  device loop through an index tensor.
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
  worklist over weights stored along N and a worklist whose panels hold
  mixed rows (`tcgen05_grouped_mixed_rows`), each with that proof too
  (`cute_mma._worklist_names_layout_type`), and every config of a
  ragged-K grouped GEMM, whose rewritten launch plan names the type
  (`ragged_k_gemm_codegen.rewrite_plans`). A worklist on the 64-row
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
  one on the 64-row source tile. And one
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

## nested-loop-tuple-bounds-do-not-compile

- Area: a loop over several dimensions inside another device loop
  (`hl.grid` or `hl.tile`) whose begin or end is written as a tuple or is a
  tensor's size, under Triton, CuTe and Metal. The trace hands the loop's
  operands to its call as the program wrote them
  (`WalkDeviceAST.visit_For`, `helion/_compiler/device_ir.py`), and the
  shared code generation of a device loop reads them
  (`codegen_device_loop`, `helion/_compiler/tile_strategy.py`), as does,
  under Metal, the search surface of a kernel whose matmuls lower on
  fragments (`_loop_bounds`, `helion/_compiler/metal/backend.py`).
- What is wrong: the kernel binds, and its default config ends in an
  internal error: `InductorLoweringError`, "Error in codegen for node
  _for_loop", over the `AssertionError` of `assert isinstance(ends, list)`
  (of `assert isinstance(begins, list)` where the begin is a tuple). Under
  Metal a kernel whose matmuls lower on fragments (the fragment plan of
  `_register_search_surface`) fails at the bind already, while its search
  surface is registered: the bare
  `AssertionError` of `assert isinstance(begins, list) and
  isinstance(ends, list)` in `_loop_bounds`, for example a root of
  `x @ w.T` beside `hl.tile(c.shape, block_size=[2, 2])` under
  `hl.grid(1)`.

  ```python
  @helion.kernel(static_shapes=True)
  def nested(x):
      out = torch.zeros_like(x)
      for t in hl.grid(x.size(0)):
          for i, j in hl.grid((x.size(1), x.size(2))):
              out[t, i, j] = x[t, i, j] + 1
      return out
  ```

  The loop written with a list, `hl.grid([x.size(1), x.size(2)])`,
  compiles, and so do the tuple forms at the root loop. Each of these ends
  in the error beside a list twin that compiles: `hl.grid((m, n))`,
  `hl.grid(y.size())`, `hl.tile((m, n))`, `hl.grid((1, 0), (m, n))`,
  `hl.tile((1, 0), (m, n))`, `hl.tile((1, 0), y.size())` and
  `hl.grid((lo, 0), (hi, n))` over two Python integers. An explicit `None`
  end reaches the same assertion with a list too: `hl.grid([m, n], None)`.
  Reference mode runs the kernel above: under `HELION_INTERPRET=1` it
  returns the expected tensor.
  Measured on a CPU, for a 4 x 6 x 5 fp32 `x` and a 6 x 5 `y`: the bind and
  the default config's compile under `backend="triton"` and under
  `backend="cute"`, and the calls in reference mode; under
  `backend="metal"`, the kernel above and the matmul kernel's bind, with an
  8 x 64 `x`, a 32 x 64 `w` and a 4 x 4 `c`. Nothing was launched.
- Since: on `main` when the entry was added.
- Why deferred: too large by the third meaning in `AGENTS.md` (Fix What You
  Find): a project of its own, a change of the loop forms the language
  accepts. Handing a tuple begin or end to the call as a list where
  `visit_For` builds it makes each tuple form above compile, to the text of
  its list twin (measured with that change made in the process, under both
  backends). The programs then are the list form's, with its listed gaps:
  where they end in an error today, they would compile to texts that this
  file lists as wrong. Under Triton with `index_dtype=torch.int32` the loop
  over two Python integers renders the list form's header,
  `for offset_1 in tl.range(tl.cast(lo, tl.int32), tl.cast(hi, tl.int32))`,
  the narrowed bounds of `triton-native-nested-range-width`, and a nested
  `hl.tile((lo, 0), (hi, n))` whose `count` is read renders the list form's
  text, the loop of `observed-tile-count-arithmetic`. And the trace reads
  a neighbouring spelling in a way of its own: an explicit `None` end is
  taken for the end (`WalkDeviceAST._extract_tile_range`), so
  `hl.grid((m, n), None)` ends in the assertion with the tuple handed
  over as a list too.
  A fix gives a tuple and a `None` end one reading in the
  trace and in the code generation that reads the loop's call; with the
  trace alone changed, the programs above go from this error to the list
  form's two gaps.
  A tuple of steps is no part of this deferral: the trace leaves it out
  of the loop's call (`visit_For`), so that beside list bounds
  `hl.grid([0, 0], [m, n], (2, 1))` compiles and steps by a block size
  where the list `[2, 1]` steps by 2. That is a wrong reading with a
  local fix (a tuple step read as a list), a bug of `main` to be fixed in
  a commit of its own.
- Pinned by: `test_a_nested_loop_with_a_tuple_of_ends_does_not_compile_pin`
  in `test/test_cute_role_local_renders.py` (the kernel above under CuTe on
  a CPU: the error's class, its first words and the assertion under it).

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
  and at 64 x 4096 in 19 of the 36 seeds of each though not in the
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
- Since: on `main` when this entry was added (rendered at `377b8f286`
  and at `a5e5b3a09`).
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
  hoist.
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
  stored along another, `cute_lane_unroll` alone for a lone row and for a
  row under a device loop.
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
- Pinned by: `test/test_cute_masked_element_columns.py`, for a padded
  window: `test_the_layout_is_not_planted_where_no_other_seed_unrolls_lanes`
  (24 batch elements: no seed unrolls lanes and the search holds
  `cute_lane_unroll` at 1) beside
  `test_a_window_no_packet_divides_gets_element_columns` (512: a seed
  does).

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
  (`tensor_descriptor_alignment_key`): that the input starts its storage,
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
  name of the one cast it may take). Either cure, applied to every kernel
  of a pair, makes other gaps worse, and by the same section a defect that
  a change "makes worse (more programs or configs reach it, or more of its
  results are wrong) is never deferred": a change that declines, or that
  takes a pair's cast, has to cure the gaps that its kernels then reach,
  each in other code and judged on a device. That is claimed for a decline
  and for every cast that the rewrite does not take, and among those casts
  for one that is held to conditions under which a kernel reaches none of
  the gaps that the list below names by an entry: a host worklist over a
  table of the other signed width than its row indices, or under uint64
  row indices, whose root covers the rows of its records and which stores
  into a tensor of its own under a mask of its own (`_host` of
  `test/test_cute_grouped_index_width.py` is one). The list's last item
  says what such a cast has to change besides the rewrite and its
  conditions.

  Declined (no worklist planned), the kernel's default would be the generic
  lowering, which follows a layout out of the tensors for a negative start
  (`index-tensor-out-of-bounds`) and, under 32-bit row indices, addresses a
  tensor past their reach (`index-type-chosen-from-element-count`). Today a
  plain config that a caller names or a search samples has those accesses,
  and the default is refused: a decline makes both gaps reach the default
  of every such kernel.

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
    (`index-tensor-out-of-bounds`, `index-type-chosen-from-element-count`);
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
    computes NaN there for a weight that is not finite. A cast makes more
    kernels reach both, so it has to cure both, in code that the worklists
    that compile today run. The same two defects prevent relaxing the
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
  them (`hl.stacktensor_like(example, dev_ptrs[1, :])`, `dev_ptrs[1:3, 2:4]`,
  `dev_ptrs[None, :]`, `dev_ptrs[:]` of a table of one dim, `dev_ptrs[1]`),
  whose value is stored as it is; a load or a store through a stack tensor
  whose members have two dims of one length, or a dim of the table's length;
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
  pairs the entries of the table's subscript with the
  destination's dims by position: a full dim of the destination takes the
  index that the table has at its place. One comparison stands in the walk, of
  a number that a full dim takes with that dim's extent where it is a number
  of the kernel (the two refusals below). No extent of the table is compared
  with the destination's: `hl.stacktensor_like(example, dev_ptrs[:])` of three
  addresses, copied by `out[:, tile] = tensors[tile]` into one row, shapes
  that PyTorch refuses, wrote the row's 8 elements and 24 elements outside the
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
  allocation. Tiles of one entry, whose pair PyTorch broadcasts, are stored at
  the rows of their indices: launched into one row, the second tile of two
  wrote one element outside the destination, and under a mask that holds in
  the first tile alone the store was PyTorch's. What follows is rendered, not
  launched, where nothing else is said. A table of one entry under a longer
  destination dim, which PyTorch broadcasts, stores one row: launched into
  three rows, it left 16 of 24 elements. For a scalar table selection and an incompatible
  value shape, the old walk still substitutes the table coordinate for the
  first full row. A two-row member stored through `dev_ptrs[1]` into one
  row under dynamic shapes wrote eight elements past it. Under static
  shapes the extent check below refuses this case.
  A singleton source row now broadcasts to both destination rows. A member
  of no rows is loaded under a mask that never holds and stored without it, a zero at each
  element of the number's row: launched under static and under dynamic shapes,
  shapes that PyTorch refuses, into two rows 8 of the 16 elements were
  written, and into one row none of its 8 and 8 outside the destination; a
  member of two rows into no rows wrote nothing. An inserted axis of the table
  beside the number is the value's first dim, and the destination's dim at its
  place takes the number: `dev_ptrs[None, 1]` and `dev_ptrs[1, None]`, copied
  by `out[:, :, tile] = tensors[:, tile]` into `[1, 2, 8]`, each wrote none of
  the 16 elements and 16 outside the destination (launched), `dev_ptrs[None,
  1]` into `[3, 2, 8]`, which PyTorch broadcasts, left 32 of 48, and
  `dev_ptrs[None, 1, 2]` of a 3 x 5 table gives the destination's first two
  dims the two numbers (launched into `[1, 2, 8]`: none of the 16 elements and
  8 outside the destination). Equal-length member axes can share a launch
  axis (see below). Incompatible scalar-selected shapes and selections that
  retain a table dimension still reach the positional walk.
  A scalar-selected member of eight elements broadcasts to a destination
  of two rows. A `[2, 8]` member also broadcasts into `[1, 2, 8]`
  or `[3, 2, 8]`, and a leading unit member dimension can be squeezed.
  A destination of `[2, 2, 8]` with the same full-slice block on both
  non-singleton axes is refused. A fixed one-element tile may appear on
  two axes: its single element is the requested diagonal coordinate.
  A table selection retaining an actual table axis still follows the
  positional walk. For example,
  `hl.stacktensor_like(example, dev_ptrs[1, :])` of a 3 x 5 table, copied by
  `out[:, tile] = tensors[tile]`, stores the five members at `out[1]`
  (launched into one row, shapes that PyTorch refuses, it wrote none of the
  row's 8 elements and 8 outside the destination), and `dev_ptrs[:, 1]` with
  members of `[2, 8]`, copied by `out[:, :, tile] = tensors[:, tile]`, stores
  both rows of each member at index 1 of the destination's second dim. An
  inserted axis shifts the places: `dev_ptrs[None, :]` of three addresses,
  copied by `out[:, :, tile] = tensors[tile]` into `[1, 3, 8]`, gives the
  destination's first dim, of one element, the table's index (launched, it
  left 16 of the 24 elements and wrote 16 outside the destination). So does a
  slice of the destination in front of a full dim (`out[0:3, :, tile] =
  tensors[tile]` through a 3 x 2 table gives the destination's first two dims
  one index; launched into `[3, 2, 8]`, 40 of 48 elements were not PyTorch's
  and 8 were written outside the destination), and a value of one dim fewer
  than its selection (`hl.store(out, [slice(None), slice(None), tile],
  tensors[tile])` of three addresses into `[2, 3, 8]` likewise; launched, it
  left 32 of 48 elements and wrote 8 outside the destination). At a tensor of
  indices of the table the place holds the index: `out[:, tile] = rows[tile]`
  through `dev_ptrs[entries.index + 1]`, two of three addresses into one row,
  shapes that PyTorch refuses, stores the two members at rows 1 and 2, the
  indices of their addresses in the table, and `out[entries, :, tile] =
  rows[tile]` through `dev_ptrs[entries.index + 1, :]` of a 4 x 3 table stores
  three members along a destination dim of one. At a slice the place holds the
  part's position in the table: `hl.stacktensor_like(example, dev_ptrs[1:3,
  2:4])`, copied by `out[:, :, tile] = tensors[tile]` into `[2, 2, 4]`, loads
  the entries `[1, 2]` and `[2, 3]`, the part's two dims of one length on one
  axis, and stores their members at `out[1, 2]` and `out[2, 3]`; launched, it
  wrote none of the destination's 16 elements and 8 elements outside it.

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
  the same). The walk is refused where a full dim of the destination with at
  least one element takes a number at or past its extent
  (`BackendUnsupported`, "a store of a load through a pointer table that
  gives dim 0 of the destination, of extent 1, the index 1 of the table's
  subscript"): every element that it
  stores goes to that index, which the dim does not have. The refusal judges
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
  `hl.specialize` fixes it, and these copies are written as they were: the
  1 x 2 table into `[1, 1, 4]`, the plain copy through `dev_ptrs[1]` into one
  row and the member of no rows into one row were launched there too, with the
  counts above. One case is apart: where `torch.compile` renders the kernel
  into a graph, a dim whose size is a number in the graph is a number of the
  trace. Into a graph without a symbolic size or stride the kernel is
  rendered with the binding's guards, and the two copies are refused as under
  static shapes. Into a graph with one it is rendered without the guards, a
  number of the trace is not the size of every call, and nothing is refused
  (rendered: the loop over both entries of the 1 x 2 table into `[1, 1, 4]`,
  and the store at row 1 of one row). A table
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
  `helion/_compiler/cute/memory_ops.py`) loads where it stores and pairs two
  subscripts by position, and its repair is a series of changes with tests of
  their own, a project of its own. The two refusals above take what two
  numbers of the kernel settle without that pairing: the loop's second
  extents, which meet by position where the value has the dims of its
  selection, and a number that the walk has already given a full dim.
  Refusing the other extents that a kernel's numbers prove wrong is a redesign
  of that lowering, not a local correction. A dim that the table's subscript
  keeps (a slice, a tile, a part) reaches a full dim of the destination
  through the walk, and which extent of the table meets which dim of the
  destination is the pairing that the walk itself gets wrong, so a refusal by
  those extents has to rebuild that pairing. And the numbers are not every
  call's: under dynamic shapes they are sizes of a call, and into a graph that
  keeps a size or a stride symbolic Inductor renders the kernel without the
  binding's guards (`helion/_compiler/_inductor/template_buffer.py`), where a
  part's bound, a loop's length and a made tensor's size are numbers of the
  trace at the placeholder's value, so a comparison there refuses kernels that
  the graph's other calls run right; the two refusals judge nothing there.
  Giving each dim of the
  destination the index of the value's dim at its place, under a value of
  another rank than its selection and behind a number, an inserted axis of
  the table's subscript, a tensor of indices or the start of a part, is a
  mapping of the two subscripts onto each other in place of the walk, which
  has to leave the stores that are right today as they are (a number of the
  destination's own in front of the member's dims, the whole of a table of one
  dim). What that mapping and the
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
  stays in the compile cache (a config that CuTe rendered in the parent),
  it is the one that runs.
  A render worker's source is the render in the parent's state at the
  worker's fork, and what the worker's render records is lost with it. The
  parent's state therefore stays where it was while workers render, and
  the render of the selected config after the search gives the source that
  was timed, unless the parent rendered a config itself in between: a
  batch of one config (which gets no workers), a config whose worker
  failed, timed out or could not be forked, and every config once the
  workers are off for the kernel.
- Since: on `main` when the entry was added.
- Why deferred: making a render independent of earlier ones means
  resolving size-1 comparisons the same way on every render (replaying the
  recorded replacements before the first, or undoing them after each),
  which changes the generated code of every `static_shapes=False` kernel
  that compares a size with 1, on every backend; judging it takes
  measurements of its own.
- Pinned by: none.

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
    worklist whose plan names the type (`device_layout_dtype`), a
    worklist on the 64-row source tile, and what the launch's guard
    compares. The two tables of external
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
    `bf16_kv_attention_sm120`. Those three are in none of the kind sets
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
  loops, slice epilogues or visible-max replays,
  `metal_jit._MetalKernel._plan_keys_relations`), called with tensors whose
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
  in the kernels whose launch plans key on `lane_arg_relations`.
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

- Area: CuTe backend, the bf16, fp16 or fp32 packet stores of a lane body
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
