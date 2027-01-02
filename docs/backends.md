# Choosing a Backend

Helion compiles the same Python tile language through several code generation
backends. Choose a backend for your hardware before autotuning; Helion tunes
configurations within that backend, and does not search across backends.

**On NVIDIA B200 or B300, we recommend `HELION_BACKEND=cute` for better
performance.** Install the {ref}`CuTe dependencies <cute-backend-installation>`
and use PyTorch built with CUDA 13 or later. Triton remains the default on all
hardware; Helion emits a once-per-process recommendation when another backend
is used on these GPUs, without changing your selection.

The recommendation uses Python's `UserWarning`, like the experimental-backend
warning. If you turn warnings into errors (`-W error` or pytest's
`filterwarnings = ["error"]`), the first matching compilation raises an
exception. Python's warning filters can ignore this recommendation by message;
Helion's `ignore_warnings` setting applies to `helion.exc.BaseWarning` instead.

## Supported Backends and Status

```{include} ../README.md
:start-after: <!-- backend-table-start -->
:end-before: <!-- backend-table-end -->
```

These labels describe **Helion's integration**, not the maturity of the
underlying compiler. They match the backend states in this Helion version:

- **Stable:** the established compatibility path. Hardware, operation and
  dependency restrictions still apply.
- **Beta:** usable for evaluation and workloads covered by the backend, but
  backend-specific options do not have a backwards-compatibility guarantee.
- **Experimental:** under development, with incomplete coverage and evolving
  behavior. Helion warns once when an experimental backend is used.

## Selecting a Backend

Set the environment variable before importing modules that define kernels:

```bash
HELION_BACKEND=cute python my_kernel.py
```

Or choose per kernel:

```python
import helion
import torch

@helion.kernel(backend="cute")
def my_kernel(x: torch.Tensor) -> torch.Tensor:
    ...
```

An explicit `backend=` argument takes precedence over `HELION_BACKEND`.
Without either, Helion uses `triton`. Environment defaults are read when a
kernel is defined, usually at import time. Selecting a backend does not
install its dependencies, move input tensors to a different device, or
automatically fall back to another backend when an operation is unsupported.
See {doc}`api/settings` for the full settings reference.

## Backend Details

### Triton

[Triton](https://github.com/triton-lang/triton) is the default and a good
starting point for NVIDIA and AMD GPUs. Follow {doc}`installation` for the
PyTorch and Triton requirements. Its search space includes tile sizes, warps,
pipeline stages and indexing strategies, subject to the installed compiler
and hardware. Triton remains useful when you need its operation coverage or
existing Triton-specific configurations.

A root grid and a loop nested inside a kernel use different lowering paths.
The Cartesian root checks do not widen ordinary nested Triton loops.
Use `index_dtype=torch.int64` for wider signed coordinates. Its bounds,
coordinate arithmetic, and the increment after the last tile must fit in
signed 64 bits. Widen device operands before doing arithmetic. For an
interval near the signed limit, iterate from zero and add the base to
the live coordinates. See the `triton-native-nested-range-width` entry in
[Known Gaps](https://github.com/pytorch/helion/blob/main/KNOWN_GAPS.md).

### CuTe DSL

[CuTe DSL](https://github.com/NVIDIA/cutlass) exposes NVIDIA-specific layouts,
memory transfers and matrix instructions. Helion's beta backend uses them for
Blackwell optimizations, including TMA transfers, tensor-core matrix
multiplication and warp-specialized schedules. On **B200/B300**, start with
`HELION_BACKEND=cute` for better performance, then measure your workload.

Use the pinned `helion[cute]` dependencies for the Helion version you install;
for a source checkout, use `pip install -e '.[cute]'` or
`./scripts/install_cute.sh`. See the
{ref}`CuTe installation instructions <cute-backend-installation>`.
The backend requires a CUDA 13+ build of PyTorch, even if a newer system CUDA
toolkit is already installed. The B200/B300 recommendation does not imply
that every Blackwell GPU has the same instructions or performance profile.

When CuTe implements `torch.gather` by reading its source tile again, it
supports rectangular loads such as `x[rows, cols]`, `x[1, rows, cols]`, and
`x[row, :]` for an `hl.grid` row. Gather indices are relative to the tile.
CuTe can also gather from a one-dimensional source such as `x[row, lane]`,
where `lane = hl.arange(n)` is a direct `int32` or `int64` sequence
starting at zero with step one. Its length `n` can be a tile size. When
`n` is shorter than the axis, the gather selects from that prefix.
The other subscripts must be integer literals
or scalar `hl.grid` coordinates that select a fixed plane. Each gather index
must be nonnegative and smaller than both `n` and the size of the indexed
dimension of `x`.

CuTe can also gather from a computed FP32 or Int32 tile, the result of an
elementwise operation, when the x lanes of one CUDA warp hold its gathered
axis: a tile axis covering exactly `[0, 32)`, one element per lane, on
CUDA x (the first axis of the loop order that takes threads), in a
two-axis `hl.tile` loop that is the kernel's only one, with no nested loop
or branch around the gather. The other axis must be a warp-uniform tile coordinate. The index
is an `int64` tensor computed from the lane's tile index, the row's tile
index and integer constants (constant tensors of any shape, such as
`hl.zeros([1, 32], dtype=torch.int64)`, included) with `+`, `-`, `*`,
`//` and `%`, which take PyTorch's floor semantics, `&`, `|`, `^`, `~`,
comparisons, `torch.logical_and`, `torch.logical_or`, `torch.logical_not`
and integer conversions, through unit dims, full slices and expands. Its value at every lane of every row must be in `[0, 32)`, every
intermediate must fit its dtype and the kernel's coordinate type, and every
Python number the dtype its operation computes in, as in
`(lane.index % 8)[None, :]`,
`(lane.index - lane.index % 8)[None, :]`,
`(lane.index ^ 13)[None, :].expand_as(v).to(torch.int64)` or
`2 * (row.index % 16)[:, None] + (lane.index % 8 // 4)[None, :]`. Its
gathered dim follows the lane, or does not vary (it has one element, or it
is a constant's) and selects one value per row, and its other dim follows
the row. An index that reads the row
needs a row tile with a constant range of at most 65,536 rows. The
kernel's writes must be stores with no atomics, in-place operations or
opaque inline assembly, and its index type must not be `torch.uint32` or
`torch.uint64`. A store into a two-dimensional tensor with static strides,
contiguous columns and rows that do not overlap, at the row tile and at a
column that varies injectively with the lane, such as `lane` or
`lane.index * 2 + 1`, is admitted on its own; beside a store of the
following kind into its storage, it counts in that store's proof. A store
may also index with
integer expressions of the lane and the row like the gather's, as
`[row.index[:, None] + (lane.index // 8 * n)[None, :], (lane.index % 8)[None, :]]`
(one lane per row and slot) or `[row.index[:, None] + (lane.index * n)[None, :], 0]`
under `extra_mask=(lane.index < 4)[None, :]`, when the row tile's range is
constant, of at most 65,536 rows, and the tensor has static sizes, strides
and storage offset. Counting every store to its storage and the parts of
the masks that are functions of the lane and the row, no element may be
written by two threads, every index of a thread that may write must be
inside its dim, and nothing else in the kernel may read that storage. The
proof counts the storages that the kernel's tensors share; tensor arguments
that alias one another are taken as distinct, as elsewhere in Helion. A
tensor that the host code selects counts as every tensor it can be. A
store of that kind, and every store into its storage, writes into the
storage of an argument or of an allocation of the host code, through one
tensor and not through a selected one, and not into a storage that an
opaque call of the host code may have returned a view of; a store of that
kind is refused in a kernel whose host code points a tensor at another
storage. The
final launch must keep exactly 32 x threads.

CuTe cannot replay a nontrivial explicit load mask, a jagged tile, a scalar
tensor subscript, a transformed subscript such as `lane + 1`, or correlated
subscripts such as `x[lane, lane]`. Older versions could compile some of these
forms and read the wrong elements. To gather from such a source, return the
selected values from the Helion kernel and call PyTorch's
`torch.gather` on that output, within each tile if the indices are tile-local.

Ordinary nested CuTe loops use signed 32-bit counters. Bounds and steps
that are known at compile time (literals, static shapes, and the tunables
and block sizes of the config) are checked then: a bound must fit, and a
step must be nonzero and fit in magnitude.
The counter is stepped once more after the last tile, and that value must
fit as well when a range with known bounds and step has two or more
tiles: with static shapes, a nested `hl.tile` over a row of `2**31 - 1`
elements compiles with a block size of 1 and is rejected with a block
size of 64, whose last tile would end at `2**31`.
Two of these checks are for a loop that is entered and counts in 32 bits:
the magnitude of a block size that is a number or a `block_sizes` entry,
and the counter after the last tile. A range that is known to be empty,
or to be inside a loop that is, passes them, and so does a gather's loop
where it counts in 64 bits.
When a gather reads its source tile again inside such a loop, CuTe also
checks dynamic bounds and steps it cannot prove safe before entering the
loop, and counts in 64 bits where the step after the last tile may not
fit. Floating-point bounds convert toward zero; these checks reject NaN
and infinity.

Other ordinary nested loops can silently narrow runtime bounds and do not
check a runtime step for zero. Nor do they check where the last tile of a
runtime range ends: when the counter's step after it passes `2**31 - 1`,
the loop may never end, or may run further tiles at wrapped coordinates
before it does. This applies with 8- or 16-bit storage
indices, too: these counters still use 32 bits. For a
short range with a large origin, pass its length and iterate from zero.
If you need the absolute coordinate, add the origin in 64-bit arithmetic.
Split larger ranges on the host so each loop's counter and increments fit.
Computed fragments and root grids use separate loop lowerings.

For `hl.reduce` with a combine function of your own (one that CuTe does not
recognize as a built-in reduction such as a sum or a maximum), CuTe folds
the elements of the reduced dimension and leaves out the padding past them,
which is what Helion's reference mode returns; `other` is the result of an
empty reduction. Triton folds `other` once for every padded element of a
block instead, so pass an identity of your combine function as `other`:
the padding then adds nothing on either backend. (The order in which a
floating-point combine folds the elements can still differ between
backends and block sizes.) Over the dimension of an explicit `hl.tile`
loop, CuTe folds a loop that does nothing but reduce each tile and fold the
result into loop-carried values with the same combine function
(`carry = combine(carry, hl.reduce(combine, ..., dim=<the tile's dim>))`,
the operands in either order, the carried values and the results of one
dtype and shape and read by nothing else) as one reduction over the whole
loop: each thread folds its elements in a tree, the threads' partials are
joined behind the loop, and the carried value is the fold's first operand
(its last one where the statement passes it as the right operand): it is
combined with the first partial of one thread, not with the reduction of
all elements. The
associativity and commutativity that `hl.reduce` asks of the combine
function therefore cover that statement too, and the block size and the
thread count change which elements a thread holds and how they are grouped,
not only how many trips the loop takes. The statement's combine is then
computed as the reduction's own is, from the combine function's graph.
That graph differs from the statement where the combine function calls
`torch.fmax` or `torch.fmin`: it holds the decomposition every `hl.reduce`
uses, which returns its right operand on a tie between `+0.0` and `-0.0`
(as the Triton backend computes the statement), where eager PyTorch on a
GPU and the same call on `float32` values in a statement of a CuTe kernel
return `+0.0` for `torch.fmax` and `-0.0` for `torch.fmin` (on 16-bit
floats that call returns its right operand too). CuTe therefore folds such
a loop only in a kernel that sets `fast_math`; a tie between the two zeros
then returns the right operand of each combine of the fold, so which zero
the loop returns follows the grouping. Without `fast_math` the loop is not
folded and its statement stays the native call. In any loop over a tile
that such a reduction reduces and that CuTe does not fold, the tile holds
one element per trip. The combine
function has
to return the dtype of its inputs. A callback over several inputs has to be
one that the reference mode and the compiler call alike. A plain Python
function whose signature takes both two tuples and their elements, with
four or more parameters but not two per input
(`def combine(a, b, c=None, d=None, op=torch.add)` over two inputs), gets
tuples from the first and elements from the second, so make parameters
behind the operands keyword-only; a combine decorated with `@helion.kernel`
gets the reference mode's layout from both. CuTe refuses a combine of
another dtype and a callback that the two modes call differently with
`BackendUnsupported`. The combine function is also evaluated on values
that are no elements (an accumulator's initial `other`, a lane without an
element, whose result is discarded), so it has to be defined for every
value of its inputs' dtype.

### TileIR

TileIR feeds Triton code through NVIDIA's CUDA Tile IR toolchain. Use it to
evaluate that compiler on supported Blackwell hardware. Install
[Triton-to-tile-IR](https://github.com/triton-lang/Triton-to-tile-IR), then set
both `ENABLE_TILE=1` and `HELION_BACKEND=tileir`. Prefer a separate environment
when comparing it with upstream Triton, since they provide different Triton
distributions. The {doc}`tileir_backend` guide explains its `num_ctas` and
`occupancy` knobs and unsupported operations. For B200/B300 performance, our
starting recommendation is CuTe.

### Pallas

[Pallas](https://docs.jax.dev/en/latest/pallas/index.html) targets Google TPUs.
Install `helion[pallas-tpu]` for JAX's TPU dependencies. Running with PyTorch
TPU tensors also requires a compatible `torch_tpu` installation; the extra
does not install that bridge. TPU setup depends on your PyTorch and TPU runtime.

For development without a TPU, install `helion[pallas-cpu]` and set
`HELION_BACKEND=pallas HELION_PALLAS_INTERPRET=1`. Interpret mode executes on
CPU for correctness and lowering checks; its timings do not predict TPU
performance. `pallas-interpret` is a test-runner alias, not a `HELION_BACKEND`
value. Pallas has its own dtype, operation and layout restrictions.

### Gluon

[Gluon](https://github.com/triton-lang/triton/tree/main/python/tutorials/gluon)
is an experimental alternative that compiles Helion's Triton lowering through
Gluon, with explicit layout and Blackwell scheduling support. It currently
requires NVIDIA compute capability 10.x and Triton 3.8 or later. Use
`HELION_BACKEND=gluon` to evaluate it; do not assume that Triton configs or
features, such as block-pointer indexing, are supported unchanged.

### Metal

Metal generates Metal Shading Language for Apple GPUs. Use
`HELION_BACKEND=metal` with an MPS-capable PyTorch installation on macOS and
inputs on `device="mps"`. **PyTorch 2.16 or newer is recommended**; some Metal
kernels may not compile on older PyTorch versions. This experimental path has
different dtype and operation coverage from the Linux GPU backends; the CUDA
examples need their input-device selection adapted.

### FlyDSL

FlyDSL generates kernels for AMD GPUs. Install a compatible ROCm build of
PyTorch and the `flydsl` package, then set `HELION_BACKEND=flydsl`. ROCm
PyTorch uses `device="cuda"` for GPU tensors. This experimental backend has
a smaller configuration surface and incomplete operation coverage; Triton is
the stable starting point on AMD.

## FlexAttention with Inductor

Register Helion once before compiling, then call PyTorch's `flex_attention`
as usual. This experimental integration uses the default `torch.compile`
backend. Importing the module alone does not register the lowerings.

```python
import torch
from torch.nn.attention.flex_attention import create_block_mask, flex_attention
from helion.inductor.lowering.flex_attention import (
    register_flex_attention,
    unregister_flex_attention,
)


def causal(b, h, q, kv):
    return q >= kv


device = "cuda" if torch.cuda.is_available() else "mps"
q, k, v = [
    torch.randn(1, 2, 384, 64, device=device, dtype=torch.float16)
    for _ in range(3)
]
mask = create_block_mask(causal, None, None, 384, 384, device="cpu").to(device)

register_flex_attention()
try:
    attention = torch.compile(flex_attention, fullgraph=True, dynamic=False)
    out = attention(q, k, v, block_mask=mask)
    # With PyTorch #211671, you can also require Helion for a specific call:
    # out = attention(q, k, v, block_mask=mask, kernel_options={"BACKEND": "HELION"})
finally:
    unregister_flex_attention()
```

Registration covers forward and backward. Keep it active through any lazy
backward pass. Registering again in the same context is a no-op. A single
unregister call restores previous lowerings and cache settings. Unregistering
again is harmless.

**Requirements and fallback:**

- **PyTorch and device:** This integration targets PyTorch 2.17's private
  operator signatures. It uses CuTe on NVIDIA SM10x with CuTe DSL installed,
  or Metal on MPS. Other devices and incompatible signatures fall through.
- **Inputs:** Use static, contiguous FP16 or BF16 tensors with fixed layouts,
  equal batches, head width 64, matching key/value head counts and lengths,
  and sequence lengths divisible by 128. Other shapes or layouts fall through.
- **Mask and modifiers:** Use an unsliced 128-by-128 `BlockMask` with both
  full and partial block tables. Modifiers must be pointwise and capture no
  buffers. The score modifier must use the score. Unsupported cases such as
  sliced tables and reductions fall through to Inductor.
- **Training:** CuTe needs a supported fused backward pattern, such as
  additive score bias. Otherwise backward can fall back independently.
  PyTorch rejects compiled FlexAttention training on MPS before lowering.
- **Automatic selection:** With `AUTO` or no `BACKEND`, Inductor tries named
  providers in registration order when supported, then the previous user
  lowering and native Inductor. Explicit built-in choices bypass Helion.
  If the native backend also lacks support, its error is reported.
- **Explicit selection:** With [PyTorch #211671](https://github.com/pytorch/pytorch/pull/211671),
  `BACKEND="HELION"` tries only Helion and raises if a requirement above is
  not met. Stock PyTorch rejects this name. Use `AUTO` instead.
- **Registration lifetime:** Register, compile, run backward and unregister
  in the same execution context (thread and asyncio task). Unregistering from
  another context raises and leaves the registration intact. Registering from
  a fresh context also raises. Use `finally` before the owning thread or task
  exits, or the registration can remain active for the rest of the process.
  Lowerings are process-wide. Serialize the whole register-to-unregister
  sequence across threads. Do not compile FlexAttention in another thread or
  task while Helion is registered.
- **Caching:** On builds with the proposed `cache_key=` extension to
  [PyTorch #211671](https://github.com/pytorch/pytorch/pull/211671), Inductor
  and AOTAutograd can reuse compiled code when the registration and settings
  match. If a provider in the chain has no key, PyTorch skips caching for
  FlexAttention graphs. On older builds, registration
  disables compiler caches in the current context until you unregister.
  Registration does not invalidate existing Dynamo graphs. Do not reuse
  compiled functions across changes in registration.

## Switching, Tuning and Deployment

Keep the algorithm in portable `helion.language` and PyTorch operations when
you intend to compare backends. Inline compiler code, assembly, supported
dtypes and some operations are backend-specific.

Helion does not support `torch.gather` on a scalar source such as
`torch.gather(x[0], dim, ids[0])`. For `dim=0` or `dim=-1`, use `x[0]`
directly if the index is known to be zero. If the index must be checked,
perform the gather in eager PyTorch.

Retune for each backend and target device. A `helion.Config` saved for one
backend is not a portable performance preset: another backend may reject its
keys or interpret shared knobs differently. Remove incompatible explicit
`config=`/`configs=` values before tuning the new backend. Compare correctness
and performance on the same hardware and representative inputs, with
autotuning enabled; `autotune_effort="none"` is for iteration, not performance
comparisons.

Deploy the selected backend with its runtime dependencies and configurations
tuned for it. See {doc}`deployment_autotuning` and {doc}`api/config`.
To implement an external backend, see the experimental {doc}`api/backend_api`.
