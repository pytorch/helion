# Config

The `Config` class represents kernel optimization parameters that control how Helion kernels are compiled and executed.

```{eval-rst}
.. currentmodule:: helion

.. autoclass:: Config
   :members:
   :show-inheritance:
```

## Overview

**Config** objects specify **optimization parameters** that control how Helion kernels run on the hardware.

### Key Characteristics

- **Performance-focused**: Control GPU resource allocation, memory access patterns, and execution strategies
- **Autotuned**: The autotuner searches through different Config combinations to find optimal performance
- **Kernel-specific**: Each kernel can have different optimal Config parameters based on its computation pattern
- **Hardware-dependent**: Optimal configs vary based on GPU architecture and problem size

### Config vs Settings

| Aspect | Config | Settings |
|--------|--------|----------|
| **Purpose** | Control execution performance | Control compilation behavior |
| **Autotuning** | ✅ Automatically optimized | ❌ Never autotuned |
| **Examples** | `block_sizes`, `num_warps`, `indexing` | `print_output_code`, `print_repro`, `autotune_effort` |
| **When to use** | Performance optimization | Development, debugging, environment setup |


Configs are typically discovered automatically through autotuning, but can also be manually specified for more control.

Choose the backend with `backend=` or `HELION_BACKEND` before tuning; it is
a {doc}`settings` choice, not a `Config` parameter. Config keys and their
meaning can differ between backends. Retune for the selected backend and
hardware instead of reusing another backend's explicit configs. See
{doc}`../backends` for status and selection guidance.

## Configuration Parameters

### Block Sizes and Resources

```{eval-rst}
.. autoattribute:: Config.block_sizes

   List of tile sizes for ``hl.tile()`` loops. Each value controls the number of elements processed per GPU thread block for the corresponding tile dimension.

.. autoattribute:: Config.reduction_loops

   Configuration for reduction operations within loops.

.. autoattribute:: Config.reduction_splits

   ROCm Triton only. The number of programs (a power of two, 1 to 32768) that
   split a row reduction, one entry for the reduction it applies to. Without
   it, a kernel such as ``out[tile_m] = x[tile_m, :].sum(-1)`` gives each
   program whole rows, so a few long rows run on a few compute units. With
   ``reduction_splits=[S]`` the row is cut into chunks of about ``n / S``
   elements (whole loop blocks for a looped reduction) and the launch grid
   gets a second axis of a program per chunk (``S`` at most): each reduces
   one chunk of the row and stores its partial result, in the reduction's
   accumulator dtype (fp32 for fp16 and bf16 sums, int64 for integer sums),
   into a workspace that the generated host code allocates; after the launch
   the host code combines the partials with ``torch.sum``, ``torch.amax`` or
   ``torch.amin`` and stores them into the output through the kernel's casts
   (one more launch, and one more for each cast on the way to the output's
   dtype). Float sums are rounded in another order, never from
   half-precision partials; integer sums, max and min give the same values.

   That host step costs time on every call, about 5.5 us of host time on an
   MI350 host (the workspace's ``torch.empty`` and the ``torch.sum``). A
   kernel called eagerly pays it in full, while CUDA and HIP graphs hide it:
   an fp32 sum of ``[1, 131072]`` split 128 ways ran in 5.2 us graph-timed
   against 9.6 us unsplit, but took 15.9 us a call eagerly against 10.2 us
   unsplit.

   It applies to a kernel with one root loop over one ``hl.tile`` (from 0,
   unit step) and no other device loops, whose body loads tiles of rows of a
   static length (``x[tile, :]`` of an ``[m, n]`` tensor among them, no extra
   mask; ``static_shapes``, the default, makes it static), combines them
   elementwise, reduces them once over the row with a sum, amax or amin, and
   stores the result, through casts, into a 1-D output that the tile's range
   covers (``out[tile] = ...``), with float or integer dtypes throughout.
   Other kernels ignore it, as do kernels compiled into an Inductor graph
   with a fused prologue or epilogue (there a persistent reduction rolls into
   loops of the chunk the split gave each program, two elements at least),
   and bindings whose extents or dtypes it cannot take (an output longer than
   the tile's range, rows that broadcast a dim of 1). Defaults to no split
   (``1``). The autotuner, which on ROCm ranks short kernels by graph replay
   and so does not see the host step, offers splits only where an eager call
   does not lose: rows that the kernel's loads read at least 2 MiB of
   (``[1, 524288]`` fp32 broke even eagerly on MI350, longer rows gained),
   and fewer than eight rows per compute unit, seeded with about two programs
   per compute unit; for other rows it keeps ``1``. ``autotune_multi`` tunes
   its shapes in the search space of the first one, so the first shape's rows
   decide whether splits are tried for all of them. A config may set it for
   shorter rows, for example for a kernel run under graphs.

.. autoattribute:: Config.num_warps

   Number of warps (groups of 32 threads) per thread block. Higher values increase parallelism but may reduce occupancy.

.. autoattribute:: Config.num_stages

   Number of pipeline stages for software pipelining. Higher values can improve memory bandwidth utilization.
```

### CuTe Compiler Pipeline

`cute_compiler_pipeline="default"` keeps the SDK compiler options unchanged.
`"opt2"` requests optimization level 2 for CuTe kernels generated from the
configuration, including specialized schedules and auxiliary fill/reduction
launches. Fixed runtime host-sum helpers keep their SDK defaults; their interfaces
do not take per-configuration compiler options. Autotuning searches both choices
while retaining the configured population and time limits and compiler seed list.
Exact enumeration includes both choices, which can double the number of
configurations when neither choice is overridden. The choice participates in
generated code and compile-cache keys. Existing configs that omit it retain
the default behavior; the added search dimension invalidates older persistent
autotune fingerprints once.

An explicit optimization level in `CUTE_DSL_COMPILER_OPT` overrides the requested
level, so searching both choices then repeats the same pipeline. Unrelated
compiler options do not disable the choice. The SDK captures these settings when
creating its DSL environment, so set them before starting the process. Leave the
override unset to autotune the pipeline; Helion does not modify process environment
settings between configurations.

### Loop Optimizations

```{eval-rst}
.. autoattribute:: Config.loop_orders

   Permutation of loop iteration order for each ``hl.tile()`` loop. Used to optimize memory access patterns.

.. autoattribute:: Config.flatten_loops

   Whether to flatten nested loops for each ``hl.tile()`` invocation.

.. autoattribute:: Config.range_unroll_factors

   Unroll factors for ``tl.range`` loops in generated Triton code.

.. autoattribute:: Config.range_warp_specializes

   Whether to enable warp specialization for ``tl.range`` loops.

.. autoattribute:: Config.range_num_stages

   Number of pipeline stages for ``tl.range`` loops.

.. autoattribute:: Config.range_multi_buffers

   Controls ``disallow_acc_multi_buffer`` parameter for ``tl.range`` loops.

.. autoattribute:: Config.range_flattens

   Controls ``flatten`` parameter for ``tl.range`` loops.

.. autoattribute:: Config.static_ranges

   Whether to use ``tl.static_range`` instead of ``tl.range``.

.. autoattribute:: Config.reduction_fusion

   Fold multiple independent looped reductions that read the same operand into one loop with a single shared load. On Metal, and on Triton in a kernel that sets ``fast_math``, it also folds a looped max and the sum of ``exp(x - max)`` over the same row (softmax, log_softmax, cross entropy) into one loop with an online softmax; Triton needs the setting as the online softmax's rescales can round a sum less accurately than the two loops. Trades global-memory bandwidth for register pressure and arithmetic, so it is autotuned.
```

### Execution and Indexing

```{eval-rst}
.. autoattribute:: Config.pid_type

   Program ID layout strategy:

   - ``"flat"``: Standard linear program ID assignment
   - ``"xyz"``: 3D program ID layout
   - ``"persistent_blocked"``: Persistent kernels with blocked work distribution
   - ``"persistent_interleaved"``: Persistent kernels with interleaved distribution

.. autoattribute:: Config.l2_groupings

   Controls reordering of program IDs to improve L2 cache locality.

.. autoattribute:: Config.xcd_remap

   AMD CDNA only. Remaps program IDs into contiguous per-XCD regions to improve
   L2 locality on multi-XCD GPUs (MI300/MI350). Supported for ``pid_type``
   ``"flat"`` (remap the program id), ``"persistent_blocked"`` (remap the
   worker's block assignment), and ``"persistent_interleaved"`` (remap each
   virtual pid); composes with ``l2_groupings``. Best for tiled-reuse kernels
   (matmul, MoE, attention); not for simple rowwise streaming kernels.

.. autoattribute:: Config.indexing

   Memory indexing strategy for load and store operations. Can be specified as:

   **Single strategy (applies to all loads and stores - backward compatible):**

   .. code-block:: python

      indexing="block_ptr"  # All loads and stores use block pointers

   **Per-operation strategies (list, one per load/store in execution order):**

   .. code-block:: python

      # 2 loads + 1 store = 3 indexing strategies
      indexing=["pointer", "pointer", "block_ptr"]  # loads use pointer, store uses block_ptr

   **Empty/omitted (defaults to** ``"pointer"`` **for all operations):**

   .. code-block:: python

      # indexing not specified - all loads and stores use pointer indexing

   **Valid strategies:**

   - ``"pointer"``: Pointer-based indexing (default)
   - ``"tensor_descriptor"``: Tensor descriptor indexing (requires Hopper+ GPU)
   - ``"block_ptr"``: Block pointer indexing (Triton < 3.9 only; newer Triton removed block pointers, so this value is lowered as ``"pointer"`` and the autotuner no longer searches it)

   .. note::
      When using a list, provide one strategy for each load and store operation in the order
      they appear in the kernel. Loads and stores share one numbering: a kernel that loads
      ``x``, stores ``a``, then loads ``y`` and stores ``b`` takes the list
      ``[load x, store a, load y, store b]``, not its loads ahead of its stores.
      Two cases leave that order: a load of a ``tile.index`` value or of a stack tensor
      is not counted in its place (the list keeps an entry for it at its end, which is
      not read), and a config that rolls a reduction (``reduction_loops``) numbers the
      loads that the reduction's loop does not need ahead of the loop's.

.. autoattribute:: Config.transposed_dot_loads

   ROCm Triton only. Loads a 2-D tile whose one use is its transpose into
   ``hl.dot`` (``hl.dot(k[i, tile_t, :].T, v)``) in the transposed order instead
   of transposing the loaded tile, so Triton can copy it to shared memory and
   read it back with transposing reads, which lets the loop pipeline it. It
   applies to pointer loads of bf16 and fp16 tiles inside device loops, indexed
   only by scalars, tiles and full slices, with no extra mask and no dim of size
   or block size 1; other loads keep the transpose. Faster for some kernels and
   schedules and slower for others (measured on MI350, gfx950, whose transposing
   reads it relies on; other ROCm targets search it unmeasured), so the
   autotuner searches it for kernels with such a load; a config without it
   keeps the transpose (``False``).

.. autoattribute:: Config.prefetch_indexing

   Form of each ``hl.prefetch``, in the same formats as ``indexing`` (a single string, or a
   list with one entry per prefetch in code order). The key exists on the Triton and Gluon
   backends compiling for NVIDIA (PTX) targets, for kernels where some prefetch can take the
   ``"tensor_descriptor"`` form; the prefetches of other kernels there lower in the pointer
   form, and other targets drop prefetches.

   - ``"pointer"`` (default): one bulk L2 prefetch per row segment, else a per-element prefetch
   - ``"tensor_descriptor"``: TMA box prefetches of the tile the subscript describes, from a
     tensor map the host builds (requires Hopper+ GPU); a prefetch keeps the pointer form when a
     box cannot describe it (a gather, an extra mask, box rows not a multiple of 16 bytes), when
     its tensor is not a kernel input or a view starting a multiple of 16 bytes past one (not a
     tensor host code allocates), under the cudaMallocAsync allocator, and for a call whose
     tensor has no 16-byte aligned base
```

### Epilogue Optimization

```{eval-rst}
.. autoattribute:: Config.epilogue_subtile

   Split factor for the epilogue (pointwise ops + store) along a tile dimension.
   Splits the store from ``[BLOCK_M, BLOCK_N]`` into
   ``SUBTILE_FACTOR × [BLOCK_M, BLOCK_N / SUBTILE_FACTOR]``, reducing the accumulator
   shared-memory footprint and enabling extra pipeline stages.

   **Valid values:**

   - ``None``: Disabled (default)
   - ``2``: Split epilogue into 2 sub-tiles
   - ``4``: Split epilogue into 4 sub-tiles (when K ≥ 16384)

   **Requirements:**

   - Blackwell (sm_100+) GPU with tensor descriptor support
   - Automatically discovered by the autotuner when the K dimension is ≥ 1024

   **Interactions:**

   - Incompatible with ``flatten_loops=True``
   - Forces store indexing to ``"tensor_descriptor"``

   See the :doc:`epilogue subtiling example </examples/epilogue_subtiling>` for usage patterns.

.. autoattribute:: Config.flatten_dot_stores

   AMD CDNA only (Triton backend). Store a multi-dimensional tile that holds
   a matmul result as a flat 1-D tensor. This applies to stores with
   ``"pointer"`` indexing whose value is a dot accumulator, possibly through
   pointwise ops such as a cast or a bias add and carried out of the ``for``
   loops that accumulate it; other stores (block pointers, tensor descriptors,
   Inductor-fused epilogues, broadcast values, a dot result that a device
   ``if`` takes from outside it, a tile that shares a dimension between
   flattened loops, and a store whose ``extra_mask`` is not a tensor, such as
   a Boolean ``hl.register_tunable``, or has a dimension that no tile indexes)
   keep their form. Triton's AMD backend
   otherwise stores such a tile straight from the MFMA register layout (8
   bytes a lane per row with the 16x16 instructions); the flat store makes
   it rearrange the tile through shared memory, so that each lane usually
   writes 16 contiguous bytes of a contiguous output. It pairs well with the
   ``".cs"`` store cache modifier, which then skips the write-back of the
   output. The stored values are the same. Defaults to ``False``; the
   autotuner searches it for kernels with such a store.
```

### Dot subtiling (Triton)

`dot_subtile_size` partitions an eligible 2D intermediate shared by two
`hl.dot` operations. For example, `helion.Config(dot_subtile_size=64)`
splits a shared dimension of 256 into four independent pieces. The producer
computes separate output tiles and the consumer accumulates across them. A
loop-carried state stays partitioned across iterations; the kernel does not
need to gather pieces from a full state tensor.

The size is a width in elements, not a split factor like `epilogue_subtile`.
Omitting the key or setting it to `None` disables partitioning.
Explicit widths must be powers of two of at least 16. A dot pair is left
unchanged if its shared dimension cannot be divided into 2 to 16 equal pieces
at that width.
Partitioning also skips dots whose explicit `out_dtype` differs from the
accumulator dtype, preserving rounding before accumulation.
Kernels with tile dependencies between top-level loops stay unsplit.

The autotuner only searches this option for eligible kernels. It considers
the unsplit version and widths of at least 32 that produce 2 to 8 pieces for
at least one dot pair. This does not change the untuned default.

### Memory and Caching

```{eval-rst}
.. autoattribute:: Config.load_eviction_policies

   Eviction policies for loads issued from device loops. A single value applies
   to every tunable load. A list supplies policies in tunable-load order.

   - ``""``: No eviction policy (omitted)
   - ``"first"``: Maps to Triton ``eviction_policy='evict_first'``
   - ``"last"``: Maps to Triton ``eviction_policy='evict_last'``
   - CuTe also accepts ``"streaming"`` and ``"l1_l2_first"`` for evict-first
     hints, ``"l2_last"`` and ``"l1_l2_last"`` for retention hints, and
     ``"nc_l2_first"`` for eligible read-only loads. Each memory operation
     uses the hints its hardware load form supports.

   Notes:

   - With a shorter list, the remaining loads use their default policy.
   - An explicit ``eviction_policy=...`` argument passed to ``hl.load`` overrides this config.
```

## Usage Examples

### Manual Config Creation

```python
import torch
import helion
import helion.language as hl

# Create a specific configuration
config = helion.Config(
    block_sizes=[64, 32],      # 64 elements per tile in dim 0, 32 in dim 1
    num_warps=8,               # Use 8 warps (256 threads) per block
    num_stages=4,              # 4-stage pipeline
    pid_type="xyz"             # Use 3D program ID layout
)

# Use with kernel
@helion.kernel(config=config)
def my_kernel(x: torch.Tensor) -> torch.Tensor:
    result = torch.zeros_like(x)
    for i, j in hl.tile(x.shape):
        result[i, j] = x[i, j] * 2
    return result
```

### Eviction Policy Example

```python
import torch
import helion
import helion.language as hl

@helion.kernel(
    config={
        "block_size": 16,
        "load_eviction_policies": ["", "last"],  # second load uses evict_last
    }
)
def kernel_with_eviction(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        a = hl.load(x, [tile])                 # No eviction policy
        b = hl.load(y, [tile])                 # Will use evict_last from config
        out[tile] = a + b
    return out

# Explicit policy on hl.load overrides config:
# hl.load(x, [tile], eviction_policy="evict_first")
```

### Per-Load Indexing Example

```python
import torch
import helion
import helion.language as hl

# Single indexing strategy for all loads and stores (backward compatible)
@helion.kernel(config={"indexing": "block_ptr"})
def kernel_uniform_indexing(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        a = hl.load(x, [tile])  # Load: uses block_ptr
        b = hl.load(y, [tile])  # Load: uses block_ptr
        out[tile] = a + b       # Store: uses block_ptr
    return out

# Per-operation indexing strategies for fine-grained control
# One entry per load and store, numbered together in the order the kernel has them
@helion.kernel(
    config={
        "block_size": 16,
        "indexing": ["pointer", "pointer", "block_ptr"],  # 2 loads + 1 store
    }
)
def kernel_mixed_indexing(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        a = hl.load(x, [tile])  # First load: pointer indexing
        b = hl.load(y, [tile])  # Second load: pointer indexing
        out[tile] = a + b       # Store: block_ptr indexing
    return out
```

### Config Serialization

```python
# Save config to file
config.save("my_config.json")

# Load config from file
loaded_config = helion.Config.load("my_config.json")

# JSON serialization
config_dict = config.to_json()
restored_config = helion.Config.from_json(config_dict)
```

### Autotuning with Restricted Configs

```python
# Restrict autotuning to specific configurations
configs = [
    helion.Config(block_sizes=[32, 32], num_warps=4),
    helion.Config(block_sizes=[64, 16], num_warps=8),
    helion.Config(block_sizes=[16, 64], num_warps=4),
]

@helion.kernel(configs=configs)
def matrix_multiply(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    m, k = a.size()
    k2, n = b.size()
    assert k == k2, f"size mismatch {k} != {k2}"
    out = torch.empty([m, n], dtype=a.dtype, device=a.device)

    for tile_m, tile_n in hl.tile([m, n]):
        acc = hl.zeros([tile_m, tile_n], dtype=torch.float32)
        for tile_k in hl.tile(k):
            acc = torch.addmm(acc, a[tile_m, tile_k], b[tile_k, tile_n])
        out[tile_m, tile_n] = acc

    return out
```

## See Also

- {doc}`settings` - Compilation settings and environment variables
- {doc}`kernel` - Kernel execution and autotuning
- {doc}`autotuner` - Autotuning configuration
