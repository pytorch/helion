# Settings

The `Settings` class controls compilation behavior and debugging options for Helion kernels.

```{eval-rst}
.. currentmodule:: helion

.. autoclass:: Settings
   :members:
   :show-inheritance:
```

## Overview

**Settings** control the **compilation process** and **development environment** for Helion kernels.

### Key Characteristics

- **Not autotuned**: Settings remain constant across all kernel configurations
- **Meta-compilation**: Control the compilation process itself, debugging output, and development features
- **Environment-driven**: Often configured via environment variables
- **Development-focused**: Primarily used for debugging, logging, and development workflow optimization

### Settings vs Config

| Aspect | Settings | Config |
|--------|----------|--------|
| **Purpose** | Control compilation behavior | Control execution performance |
| **Autotuning** | ❌ Never autotuned | ✅ Automatically optimized |
| **Examples** | `print_output_code`, `autotune_effort` | `block_sizes`, `num_warps` |
| **When to use** | Development, debugging, environment setup | Performance optimization |

Settings can be configured via:

1. **Environment variables**
2. **Keyword arguments to `@helion.kernel`**

If both are provided, decorator arguments take precedence.

```{note}
Helion reads the environment variables for `Settings` when the
`@helion.kernel` decorator defines the function (typically at import
time). One can modify Kernel.settings to change settings
for an already defined kernel.
```

## Backend Selection

```{eval-rst}
.. autoattribute:: Settings.backend
```

Use `HELION_BACKEND=cute` or `@helion.kernel(backend="cute")` to select CuTe.
We recommend it on NVIDIA B200/B300 for better performance, with CUDA 13+
PyTorch and the CuTe dependencies installed. Triton remains the default.
The decorator argument overrides the environment variable, which is read
when the kernel is defined. Backend selection is not autotuned.

See {doc}`../backends` for all supported backends, their status and requirements.

## Configuration Examples

### Using Environment Variables

```bash
HELION_PRINT_OUTPUT_CODE=1 HELION_AUTOTUNE_EFFORT=none python my_kernel.py
```

### Using Decorator Arguments

```python
import logging
import torch
import helion
import helion.language as hl

@helion.kernel(
    autotune_effort="none",           # Skip autotuning
    print_output_code=True,            # Debug: show generated code
    print_repro=True,                  # Debug: show Helion kernel code, config, and caller code as a standalone repro script
)
def my_kernel(x: torch.Tensor) -> torch.Tensor:
    result = torch.zeros_like(x)
    for i in hl.grid(x.size(0)):
        result[i] = x[i] * 2
    return result
```


## Settings Reference

### Core Compilation Settings

```{eval-rst}
.. currentmodule:: helion

.. autoattribute:: Settings.index_dtype

   The data type used for index variables in generated code. By default Helion uses
   ``torch.int64`` when an input tensor's element count, any dimension, or the
   element offset from the first element to the last of a strided view exceeds
   ``torch.iinfo(torch.int32).max``. Pallas launches contiguous copies, so
   its choice ignores the source strides. This check walks the argument pytree
   and the fields of unregistered dataclasses. Use explicit ``torch.int64`` for
   large tensors in closure cells. An empty tensor's dimensions still count:
   its size can supply an independent grid axis. An explicitly narrow index type
   still rejects excess elements, but an empty input keeps the selected storage
   index type and can supply a wider grid coordinate. Override via ``HELION_INDEX_DTYPE=<dtype>``
   (or set it to ``auto`` to keep the automatic behavior).

.. autoattribute:: Settings.dot_precision

   Precision mode for dot product operations.
   - For Triton backend, this is initialized from the ``TRITON_F32_DEFAULT`` environment variable (defaulting to ``"tf32"``).
   - For Pallas backend, this is initialized from the ``JAX_DEFAULT_MATMUL_PRECISION`` environment variable (defaulting to ``"default"``).

   Supported values depend on the backend:
   - Triton (GPU): ``"tf32"``, ``"tf32x3"``, ``"ieee"``
   - Pallas (TPU): ``"default"``, ``"high"``, ``"highest"`` and portable Triton aliases are accepted.

   However, unified mappings exist so you can use any value on any backend:
   - On Triton: ``"default"`` maps to ``"tf32"``, ``"high"`` maps to ``"tf32x3"``, and ``"highest"`` maps to ``"ieee"``.
   - On Pallas/TPU: all values currently emit JAX default precision. JAX ``"high"``/``"highest"`` fp32 dot precision is not used because it is less compatible with PyTorch eager references on the supported TPU stack.

   A ``"tf32"`` dot multiplies numbers of 11 significant bits. The CuTe backend rounds FP32 operands to the nearest such number, as ``torch.matmul`` does with TF32 allowed, except under ``cute_mma_dag="tcgen05"``. There, and in the Triton backend, the tensor core drops the other bits, so that the results differ and are less accurate.

.. autoattribute:: Settings.cute_rng_stream

   CuTe defaults to ``"auto"``. Explicit ``hl.rand`` uses all four Philox outputs:
   logical offset ``i`` selects word ``i % 4`` from counter ``i // 4``. The stream
   depends on the seed and logical offset, independently of tile size or packet
   vectorization. This changes the sequence from the earlier CuTe default.

   Set ``cute_rng_stream="word0"`` or ``HELION_CUTE_RNG_STREAM=word0`` to retain
   the previous sequence. Other backends still default to ``"word0"``.
   Under ``"auto"``, implicit Torch random operations, ``hl.randint`` and
   ``hl.rand4x`` retain their existing behavior. Explicit ``"philox4"`` selects
   the same uniform stream but rejects these other RNG operations. The policy
   is serialized with settings and emitted reproduction decorators.

.. autoattribute:: Settings.cute_graph_cse

   CuTe only. When ``True`` (the default) duplicate reductions of the traced
   device IR, and the pure chains between them, are merged before code
   generation: a ``softmax`` and a ``log_softmax`` of one operand share their
   ``amax``, ``exp`` and ``sum`` sweeps. Two identical pure operators on the
   same inputs are bitwise identical, so results never change. Set
   ``cute_graph_cse=False`` or ``HELION_CUTE_GRAPH_CSE=0`` to keep the graph as
   traced, which bisects a structural-matcher regression against the pass. The
   two graphs roll different reduction sweeps, so their configs differ in shape;
   printed repros record the value in their ``@helion.kernel`` decorator and
   replay the graph they were emitted from whatever the replay environment.

.. autoattribute:: Settings.cute_promote_half_atomic_outputs

   CuTe only. ``hl.atomic_add`` into a float16 tensor rounds to float16 on
   every add (the reference semantics, what the Triton backend emits). When
   ``True`` the CuTe backend instead accumulates a *fresh* float16 allocation
   that the kernel only ever writes through ``hl.atomic_add`` in a float32
   twin and casts it to float16 once on return: more accurate (one rounding
   instead of one per add), at the price of one extra elementwise kernel per
   call (about 1.5 us in a CUDA graph) and results that differ from the other
   backends. ``False`` (the default, ``HELION_CUTE_PROMOTE_HALF_ATOMIC_OUTPUTS=0``)
   keeps the requested float16 storage; the collective vector epilogues then
   use native packed ``f16x2`` / ``bf16x2`` reductions (the scalar half atomic
   is a compare-and-swap loop on sm_100, so a lane-loop fallback is slow).

   With the promotion off, a split-K kernel's rounding depends on the config
   the autotuner picks: the atomic routes (the collective vector epilogue,
   and the split-K workspace schedule's reducer-free epilogue,
   ``cute_split_k_atomic_epilogue``) round each K partition's fp32 partial to
   float16 as it is added, while the workspace schedule's reducer form sums
   the fp32 partials and rounds once; two configs of the same kernel can thus
   differ by a few float16 ulps on large-K outputs. ``True`` restores
   config-independent fp32 accumulation (every route accumulates the fp32
   twin and casts once) at the cost of the extra cast kernel.

.. autoattribute:: Settings.cute_ptxas_opt_level

   CuTe only. The optimization level ptxas assembles the kernel at, ``0`` to
   ``3`` (its ``-O`` option, passed as ``--ptxas-options='-O2'`` in the
   launcher's compile options); ``None`` (the default) keeps ptxas's own
   ``-O3``. ``HELION_CUTE_PTXAS_OPT_LEVEL`` applies one to every kernel.

.. autoattribute:: Settings.cute_exact_division

   CuTe only. By default (``False``) CuTe divides 32-bit and 16-bit floats as
   the Triton backend does: ``div.full.f32``, within 2 ulp over the full range
   (ptxas scales the operands, takes the divisor's reciprocal and multiplies;
   there is no slow path, and the reciprocal of a loop-invariant divisor is
   computed once). A 16-bit division is done in fp32 and rounded back. The
   quotients are bit for bit the Triton backend's; about a quarter of fp32
   quotients differ from eager PyTorch's in the last bits, 16-bit ones almost
   never. The generated code keeps ``/``: the launcher compiles the kernel with
   libNVVM's ``-prec-div=0``. A 32-bit or 16-bit quotient that is then
   truncated (``torch.div(..., rounding_mode="trunc")``) is the correctly
   rounded one in every mode, a floor division (``//``,
   ``rounding_mode="floor"``) is computed as eager PyTorch computes it in
   every mode, and float64 division is IEEE under both division options.

   So is, in every mode but ``fast_math`` and on the Triton backend as well,
   a statistic's sum over its count: ``torch.mean``, and the mean and the
   variance of ``torch.var``, ``torch.std`` and ``torch.var_mean``, divide
   with the correctly rounded division (``tl.div_rn`` on Triton,
   ``div.rn.f32`` on CuTe; a float64 statistic keeps ``/``). The mean of a
   row of one value whose sum is exact (16-bit values summed in float32,
   for one) is then that value at every count, and the row is centred on it
   to zero, as eager's ``torch.var_mean`` and ``F.layer_norm`` centre it.
   Eager's own
   ``torch.mean`` multiplies by the count's reciprocal on a CUDA device, and
   the kernel's mean differs from it in the last place where that product
   misses the quotient. For such a row of one value that is at 30% of the
   counts up to 65536, 7 and 1000 among them and not 96 or 768. For other
   rows it is at nearly every count that is no power of two: for a third
   of the sums at 96 and 768, and for more than half at 7 and 1000. A mean
   the kernel writes itself as
   ``torch.sum(x, -1) / n`` is not covered: it is the ``/`` above, within
   2 ulp, which the device compilers may contract into the subtract that
   centres on it, so a row of one value is not centred to zero
   (``KNOWN_GAPS.md``, ``fp32-quotient-within-2-ulp-or-contracted``). Take
   the mean of a row with ``torch.mean`` in the kernel that centres on it.
   One ``torch.mean`` is not covered either: that of a matmul's columns
   where the CuTe backend fuses it into the GEMM's staged epilogue. That
   epilogue divides with ``/`` in every tile where it guards its columns
   (a width that the column block does not divide, in most layouts) and
   multiplies by the count's reciprocal, as eager does on a CUDA device,
   where it does not (the same entry).

   A truncating division by a Python number is no quotient on a CUDA
   device: it is the product with the number's reciprocal, as eager PyTorch
   computes it there (``torch.div(x, 41, rounding_mode="trunc")`` is 0
   where ``x`` is 41; by a tensor, a scalar kernel argument or a tunable
   holding 41 it is 1).

   When ``True`` (``HELION_CUTE_EXACT_DIVISION=1``) fp32 division is the IEEE
   round-to-nearest quotient, eager's, bit for bit. An fp32 division by a
   scalar that is invariant across an element loop (a softmax row sum, a
   kernel-wide temperature) hoists the divisor's correctly rounded reciprocal
   and its admission window out of the loop and divides with the Markstein
   sequence (``q = RN(x*y)``, ``r = RN(x - d*q)``, ``RN(q + r*y)``), speculated
   over the loop: when some dividend left the window the loop runs again as
   written, with ``div.rn.f32`` itself
   (``helion/_compiler/cute/exact_division.py`` states the argument); the
   config knob ``cute_exact_div_form`` (``"redo"``, ``"plain"``) picks the form
   per kernel, so the autotuner can keep the plain division where a kernel sits
   at the register cap (the knob is exposed for every kernel whose traced graph
   divides fp32 by a scalar or a broadcast row value; a loop the redo form
   cannot re-execute keeps its plain division, and where the pass proves no
   divisor loop-invariant both forms render identically). ``fast_math`` is
   unaffected: its fp32 division is the approximate ``cute.math.div`` with or
   without this setting.

.. autoattribute:: Settings.static_shapes

   When enabled, tensor shapes are treated as compile-time constants for optimization. Default is ``True``.
   Set ``HELION_STATIC_SHAPES=0`` the default if you need a compiled kernel instance to serve many shape variants.

.. autoattribute:: Settings.fast_math

   If ``True``, enable fast math approximations. This activates both Helion-level optimizations
   (e.g. fast sigmoid, the CuTe flash-attention polynomial exp2 packets, and on Triton the
   online-softmax fold of a looped max and its exp-sum that a config's ``reduction_fusion`` asks
   for) and Inductor-level fast math (flush-to-zero exp, fast online softmax, etc.). May reduce
   numerical precision and change NaN/Inf behavior. Default is ``False``.
   Controlled by ``HELION_FAST_MATH=1``.

   On CuTe the setting also decides whether a tile loop that folds each tile's ``hl.reduce`` into
   loop-carried values is lowered as one reduction when its combine function calls
   ``torch.fmax`` or ``torch.fmin``: only with ``True``, since the fold computes those calls from
   their decomposition, which returns its right operand on a tie between ``+0.0`` and ``-0.0`` and
   so can return another zero than the statement, which orders the two zeros of ``float32``
   values (see :doc:`../backends`). With ``False`` such a loop runs one element per trip.

.. autoattribute:: Settings.fp_contraction

   Whether the backend compilers may contract a floating-point multiply and the add or subtract
   that reads it into one fused multiply-add (FMA), which rounds once where the source rounds
   twice. A new, additive setting: its default, ``True``, keeps the behavior from before it
   existed. ``HELION_FP_CONTRACTION=0`` sets ``False`` for every kernel.

   With ``False``, every product and every sum the kernel writes separately is rounded on its
   own, as PyTorch eager rounds each op of a chain such as ``x * y + z``, and which products
   round on their own no longer depends on the config (which products a compiler contracts can
   depend on the block size and the number of warps; a reduction's order still does):

   - Triton (and Gluon): the kernel compiles with Triton's ``enable_fp_fusion=False``, so LLVM
     contracts nothing and ptxas runs with ``--fmad=false`` (PTX ``mul.rn.f32`` and
     ``add.rn.f32`` where the default has ``fma.rn.f32``). Triton's process-wide
     ``TRITON_FORCE_DISABLE_FP_FUSION=1`` disables contraction for every kernel and wins over
     ``True``. Helion names the option only for ``False``, so with ``True`` Triton's default
     decides: ``TRITON_DEFAULT_FP_FUSION``, on in Triton 3.9, which warns that it turns off in
     3.10. Builds of Triton that have ``TRITON_ALLOW_FP_FUSION`` contract nothing unless it is
     set, whatever the kernel's options.
   - CuTe: libNVVM compiles with ``-fma=0`` and ptxas with ``--fmad=false``, and the backend's
     rewrites that write a separate multiply and add as one explicit FMA skip the kernel: the
     contraction of ``t = a * b; w = t + c`` into ``cute.math.fma``, the paired square sums of
     an RMS norm's row (``cute_packed_row_publication`` is not offered) and, under
     ``fast_math``, the packings into ``fma_packed_f32x2`` and BF16x2 FMAs and the rank-1
     recurrence templates, whose kernels then take the generic lowering. The attention
     templates (flash, paged and conditional attention, a flash kernel's fused row epilogue
     included) compute in forms of their own, such as their scores' scale and biases folded into
     ``exp2``'s argument, and keep the FMAs they write.
   - Metal: the shader starts with ``#pragma clang fp contract(off)``, ahead of its include,
     and the backend's own fusion of a separately written multiply and add into
     ``metal::fma`` skips the kernel.

   An FMA the program asks for stays fused: ``torch.addcmul`` (Inductor's ``ops.fma`` on CUDA
   and XPU; on Metal, which lowers it as a multiply and an add, its product rounds), and the
   internal steps of math functions such as ``exp``, ``erf`` and the IEEE division of
   ``cute_exact_division``. TileIR, Pallas and FlyDSL raise ``BackendUnsupported`` for
   ``False``. helion.inductor sets it on the kernels it generates while Inductor's
   ``emulate_precision_casts`` is on, as stock Inductor compiles its Triton kernels then.

.. autoattribute:: Settings.split_k_reduction

   The split-K reductions the compiler may introduce into a dot's K loop, where several
   CTAs each compute part of K and their partial products meet through memory. A new,
   additive setting: its default, ``"accumulator"``, keeps the behavior from before it
   existed.

   - ``"accumulator"`` (default): split-K is searched; the partials are summed in the
     accumulator dtype (fp32 for floating-point dots).
   - ``"output"``: as ``"accumulator"``, and a dot with a 16-bit (``bfloat16`` or ``float16``)
     output may also keep or exchange its partials rounded to that dtype, where a split-K form
     offers it; the sum itself stays fp32. On the CuTe backend this offers
     ``tcgen05_split_k_exchange="output"`` on the 4-CTA cluster split (``tcgen05_split_k=2``
     with ``tcgen05_cluster_m=2, tcgen05_cluster_n=2``): each CTA pair sends its partner the
     half of the tile it does not store as packed 16-bit values, and the receiver adds them to
     its own fp32 partials; and ``cute_split_k_partials="output"`` on the split-K workspace
     schedule over a plain GEMM store: the producer writes each partition's partials rounded
     to the output dtype, and the reducer widens them to fp32 for the same sum.
   - ``"none"``: no split-K. The search, the compiler seeds and the defaults offer none, and a
     config that asks for one is refused (or, while autotuning, repaired to the unsplit loop):
     on the CuTe backend ``tcgen05_split_k`` and the split-K workspace schedule
     (``cute_split_k_workspace`` over a plain GEMM store).

   ``torch.compile(backend="helion")`` sets it on every generated kernel with a
   dot of 16-bit operands from ``torch.backends.cuda.matmul``'s reduced-precision flags for
   that dtype (``allow_bf16_reduced_precision_reduction`` and
   ``allow_bf16_reduced_precision_reduction_split_k``, or the ``fp16`` pair), as cuBLASLt
   reads them for the operand type: both ``True`` gives ``"output"``, a ``False``
   reduced-precision flag gives ``"accumulator"``, and a ``False`` split-K flag gives
   ``"none"``. Warps of one CTA sharing a K loop (their partials summed in fp32 inside the
   CTA, as cuBLASLt's no-split-K scheme still slices K inside a threadblock), and a kernel
   that splits K itself (``hl.atomic_add`` of partial products), keep their reductions.
   Controlled by ``HELION_SPLIT_K_REDUCTION=accumulator|output|none``, except in the kernels
   ``torch.compile`` generates with a 16-bit dot, where the value from torch's flags takes
   precedence.

.. autoattribute:: Settings.cute_flash_env_overrides

   CuTe flash-attention knob channel: a mapping of ``HELION_CUTE_FLASH_*`` names to
   values the kernel resolves as if they were set in the environment. The channel is
   captured once when the kernel binds (the process environment overlaid with this
   mapping); environment changes made after the bind do not reach the bound kernel.
   Default is ``{}``.

.. autoattribute:: Settings.persistent_reserved_sms

   Reserve this many streaming multiprocessors when launching persistent kernels. Default is ``0`` (use all SMs).
   Configure globally with ``HELION_PERSISTENT_RESERVED_SMS`` or per-kernel via ``@helion.kernel(..., persistent_reserved_sms=N)``.
```

### Autotuning Settings

```{eval-rst}
.. autoattribute:: Settings.force_autotune

   Force autotuning even when explicit configs are provided. Default is ``False``. Controlled by ``HELION_FORCE_AUTOTUNE=1``.
   The result is still saved to the cache so subsequent runs can reuse it. Use ``HELION_SKIP_CACHE=1`` instead to skip both reading and writing the cache.

.. autoattribute:: Settings.autotune_force_persistent

   Restrict ``pid_type`` choices to the persistent strategies (``"persistent_blocked"`` or ``"persistent_interleaved"``).
   Default is ``False``. Enable globally with ``HELION_AUTOTUNE_FORCE_PERSISTENT=1`` or per kernel via ``@helion.kernel(..., autotune_force_persistent=True)``.

.. autoattribute:: Settings.autotune_log_level

   Controls verbosity of autotuning output using Python logging levels:

   - ``logging.CRITICAL``: No autotuning output
   - ``logging.WARNING``: Only warnings and errors
   - ``logging.INFO``: Standard progress messages (default)
   - ``logging.DEBUG``: Verbose debugging output

   You can also use ``0`` to completely disable all autotuning output. Controlled by ``HELION_AUTOTUNE_LOG_LEVEL``.

.. autoattribute:: Settings.autotune_log

   When set, Helion writes per-config telemetry (run id, timestamp, config id, generation, status, perf, compile time, config) to ``<value>.csv`` and mirrors the autotune log to ``<value>.log`` (for population-based autotuners: ``PatternSearch``, ``DifferentialEvolution``). Both append, so runs sharing one base path accumulate.
   CSV rows join to ``.meta.jsonl`` via two hashes: ``run_id`` for the invocation — hash(kernel source, shapes, dtypes, hardware, codegen settings) — and ``config_id`` for the config. The codegen settings hashed into ``run_id`` are: backend, dot_precision, fast_math, static_shapes, index_dtype, allow_warp_specialize, triton_do_not_specialize, pallas_interpret, debug_dtype_asserts, persistent_reserved_sms (the full settings are recorded in ``.meta.jsonl``). Same config_id across started/ok/error and re-benchmarks. The full config is written inline in the trailing ``config`` column of the CSV; it is also stored in the ``.meta.jsonl`` configs map, which is written only when ``autotune_log_details`` is enabled (see below). Controlled by HELION_AUTOTUNE_LOG.



.. autoattribute:: Settings.autotune_log_details

   Opt-in to the cost-model dataset sidecar. When enabled (``HELION_AUTOTUNE_LOG_DETAILS=1``) and ``autotune_log`` is set, Helion appends one JSON record per run to ``<autotune_log>.meta.jsonl``: the kernel identity (``run_id``, name, source, shapes, dtypes, hardware), the full ``helion.settings`` (JSON-safe via ``json.dumps(default=str)``, so ``torch.dtype``/callables become strings), an ``ir_graph`` (see below), and a ``configs`` map from ``config_id`` to the config tested.
   ``ir_graph`` is a config-independent, node-link dump of the kernel's device IR (the per-tile computation lowered to the Triton kernel body), captured once per run. Load it with ``networkx.node_link_graph(record["ir_graph"], edges="edges")`` (requires ``networkx>=3.4``). It is ``null`` when the device IR is unavailable or extraction fails. Block dimensions stay symbolic in the dump; recover concrete tile sizes by joining with each config's ``block_sizes``. Because the device IR is a function of ``run_id``'s inputs, every record sharing a ``run_id`` carries an identical ``ir_graph``.
   Recover a measured ``(config, perf)`` sample by joining a CSV row to its record: ``meta[run_id]["configs"][row["config_id"]]``. ``run_id`` may recur (re-runs, processes, ``autotune_best_of_k``), but the ``configs`` maps are union-safe (same ``config_id`` implies the same config), so de-duplicating on ``run_id`` is lossless. Searches restricted to user-pinned ``configs`` (without ``force_autotune``) are excluded as a biased slice (``.csv``/``.log`` still written); setting this without ``autotune_log`` collects nothing and warns once.
   Controlled by ``HELION_AUTOTUNE_LOG_DETAILS``.

   This flag also appends ``<autotune_log>.trace.jsonl`` with timestamped search
   stages, config evaluations, rebenchmarks, selection, and exact LLM prompts
   and responses. The ``selected`` event names the returned config; where a
   search returns a simpler config of the kernel it measured (CuTe: without
   load-eviction policies the code does not depend on), no trial row carries
   that config's id and the event's ``measured_config_id`` names the config
   the kernel was timed under. Recording is disabled by default; set
   ``HELION_AUTOTUNE_LOG=/tmp/run`` and ``HELION_AUTOTUNE_LOG_DETAILS=1`` before
   importing the kernel. Each trace uses a per-search ``run_id``, distinct from
   the identity used by the CSV and metadata.

.. autoattribute:: Settings.autotune_log_search_space

    Enable search space analysis logging after autotuning. When enabled, Helion logs:

    - **Search space summary**: Total search space size, enabled/disabled features with reasons, shape constraints
    - **Coverage metrics**: Configs tested vs. total space, coverage percentage
    - **Feature exploration report**: Per-feature statistics showing how many options were tested (e.g., "pid_type: 2/8 options tested (25.0%)")
    - **Exploration quality**: Average and minimum feature coverage, highlighting poorly explored features (<50%)

    The total search space size is the exact combinatorial product of every
    dimension's cardinality (an arbitrary-precision integer, so for large kernels
    it can be very large); it is reported as ``unknown`` only when some
    dimension's cardinality cannot be determined.

    Default is ``False``. Controlled by ``HELION_AUTOTUNE_LOG_SEARCH_SPACE`` (set to ``1`` to enable).

    See :doc:`autotuner` for example output and the :py:mod:`helion.autotuner.search_space_logger` module for implementation details.

.. autoattribute:: Settings.autotune_log_search_space_verbose

    Additionally log each individual search-space restriction *live* (at ``INFO``) the moment it is
    applied during kernel compilation, on top of the end-of-run summary. This surfaces *why* the search
    space shrank as it happens, for example:

    - ``Autotuner feature restriction: pid_type='xyz' disabled (data-dependent loop bounds require a persistent kernel ...)``
    - ``Autotuner feature restriction: tcgen05 search narrowed to validated configs (matmul kernel with CuTe tcgen05 backend)``

    Enabling this implies ``autotune_log_search_space`` (the summary is produced as well). Default is
    ``False``. Controlled by ``HELION_AUTOTUNE_LOG_SEARCH_SPACE_VERBOSE`` (set to ``1`` to enable).

.. autoattribute:: Settings.autotune_log_search_space_path

    Optional path to save search space analysis as JSON. When set, Helion writes one JSON file per
    autotuned kernel/shape. The kernel name and the autotuner's stable cache hash are injected into the
    filename stem (matching the ``.best_config`` cache key) so distinct kernels/shapes do not overwrite
    each other:

    - ``<stem>.<kernel>.<hash>.json``: a single report combining the search-space description (dimensions,
      possible values, constraints, total size) with the exploration outcome (per-dimension observed values
      and coverage, configs tested, valid/invalid attempts).

    For example, ``autotune_log_search_space_path="/tmp/analysis.json"`` yields a file like
    ``/tmp/analysis.my_kernel.3f9a1c2e.json``.
    A directory (existing path or trailing separator) is also accepted, in which case the default
    ``autotune_search_space.json`` filename is used inside it. Requires ``autotune_log_search_space`` to be enabled.
    Default is ``None`` (only logs to console). Controlled by ``HELION_AUTOTUNE_LOG_SEARCH_SPACE_PATH``.

.. autoattribute:: Settings.autotune_compile_timeout

   Timeout in seconds for one precompile subprocess during autotuning (and how long after a render worker's start the
   autotuner waits for it before generating that config's code itself, or twice the longest render of the kernel it
   has seen where that is longer; a CuTe worker still compiling by then has left the code, which is used), and the benchmark worker's deadline for a
   candidate's compile and first call (never below ``autotune_benchmark_timeout``; a candidate past it is recorded as
   failed to compile and the search goes on). The worker's deadline is armed once the worker is ready, so a fresh
   worker's start is not the candidate's, and ``autotune_adaptive_timeout`` lowers it along with the setting. With a
   precompile pool (``autotune_precompile`` on the Triton backend) the accuracy baseline's configs are precompiled
   under this timeout before they run in-process: one past it backs off to smaller block sizes (or the next fallback
   config) instead of hanging the search. When every attempt of the autotuning reference config is past it, the
   search stops with ``InvalidConfig`` without trying sampled configs where that config is the baseline (raise the
   timeout if the kernel's compile needs longer), and keeps the execution default's output unchecked where the
   reference only checks a promoted default. Default is ``60``. Controlled by ``HELION_AUTOTUNE_COMPILE_TIMEOUT``.

.. autoattribute:: Settings.autotune_worker_start_timeout

   Seconds a fresh benchmark worker may take to start (the spawned interpreter, its imports and the device
   initialization) before it is killed and the candidate recorded as a worker failure. Default is ``None``: twice
   the worker's compile deadline, at least ``120``. Controlled by ``HELION_AUTOTUNE_WORKER_START_TIMEOUT``.

.. autoattribute:: Settings.autotune_precompile

   Select the autotuner precompile mode, which adds parallelism and
   checks for errors/timeouts. ``"fork"`` (default) is faster but does
   not include the error check run, ``"spawn"`` runs kernel warm-up in a
   fresh process including running to check for errors, or None to
   disables precompile checks altogether. Controlled by
   ``HELION_AUTOTUNE_PRECOMPILE``. In ``"fork"`` mode the CuTe and Triton
   backends also generate candidate code in forked render workers (Triton
   for kernels on NVIDIA GPUs), ahead of the compiles, the CuTe workers compile
   it too, and where they rendered
   candidates of a search without an ``autotune_config_filter``, the workers
   render the simpler configs the search tries in place of its selection after
   it (CuTe: without the load-eviction policies the selected code does not
   depend on), several at a time.

.. autoattribute:: Settings.autotune_random_seed

   Seed used for autotuner random number generation. Defaults to ``HELION_AUTOTUNE_RANDOM_SEED`` if set, otherwise a time-based value.

.. autoattribute:: Settings.autotune_precompile_jobs

   Cap the number of concurrent Triton precompile subprocesses. ``None`` (default) uses the machine CPU count.
   Also the number of render workers (CuTe, Triton) alive at once; unset, they default to the CPUs the process
   may run on, divided by the autotuning processes on the node, capped at 32. With ``1`` Triton has no render
   workers and generates candidate code serially. A render worker that does not exit within a bounded wait after
   it was killed is given up with a warning and no longer counts.
   Controlled by ``HELION_AUTOTUNE_PRECOMPILE_JOBS``.
   When using ``"spawn"`` precompile mode, Helion may automatically lower this cap if free GPU memory is limited.

.. autoattribute:: Settings.autotune_max_generations

   Override the default number of generations set for Pattern Search and Differential Evolution Search autotuning algorithms with HELION_AUTOTUNE_MAX_GENERATIONS=N or @helion.kernel(autotune_max_generations=N).

   Lower values result in faster autotuning but may find less optimal configurations.

   ``HeuristicSearch`` times a fixed number of configs unless this is set (10 at ``quick`` effort, 100 at ``full``). With it, the search runs until it converges, at most ``N`` generations of 40 timed configs each and at least one: ``N=0``, which gives the other searches no generation, gives it one generation.

   On the CuTe backend the default search at ``quick`` effort is ``HeuristicSearch`` with 100 timed configs (see :doc:`autotuner`), so there this setting asks for a search until convergence where it capped the generations of ``LFBOTreeSearch`` before: at most 40 timed configs with ``N=1`` (and with ``N=0``, which ran ``LFBOTreeSearch`` without a generation), and more than the default's 100 where ``N`` is 3 or more and the search keeps improving. ``autotune_budget_seconds`` bounds it as before. A kernel that keeps ``LFBOTreeSearch`` as its default search there (the kernel of a ``torch.distributed`` process group, and a kernel of a ``helion.inductor`` graph that another kernel runs right behind or that the graph calls back to back) has its generations capped as before.

.. autoattribute:: Settings.autotune_budget_seconds

   Wall-clock budget in seconds for autotuning. When the budget is exceeded, Helion returns the best configuration found so far. Controlled by ``HELION_AUTOTUNE_BUDGET_SECONDS``.
   Default is ``None`` (no budget). While this is unset, a search at an effort below ``full`` runs under a default budget on the CuTe backend (600 seconds) and on the Metal backend (300 seconds).

.. autoattribute:: Settings.autotune_handoff

   Experimental: Helion warns when it runs, and its API may change. Enable automatic native-source optimization after configuration search, on the kernel together with ``autotune_handoff_agent``: ``@helion.kernel(..., autotune_handoff=True, autotune_handoff_agent=agent)``. Off by default. Uses the existing search budget or search completion, then saves standalone kernels beside the autotune logs and asks ``autotune_handoff_agent`` for replacement sources until the hand-off budget runs out. Each proposal records a round.

   Standalone handoff input files reject Python callbacks in the supported
   argument tree, including declared record fields, on both save and load.
   This also rejects older files that pickled callbacks by name: replay cannot
   preserve their captured tensors and alignment. Pass tensor and scalar
   operands explicitly. Tensor-only files retain their existing alias and
   alignment behavior. This restriction does not apply to the autotuner's
   benchmark subprocess callback transport.

.. autoattribute:: Settings.autotune_handoff_budget_seconds

   Time budget for native-source rounds, excluding search and export. Defaults to 1500 seconds.

.. autoattribute:: Settings.autotune_handoff_agent

   The source agent ``autotune_handoff`` requires: a callable that takes a ``helion.autotuner.HandoffRequest`` and returns replacement sources, keyed by the request's source paths, or ``None`` to end the session. The request carries the task prompt (the bundle's ``prompt.md`` with the session deadline), the retained sources, feedback on the previous proposal (``None`` at first), and the ``time.monotonic()`` deadline. Helion validates and measures each proposal against the incumbent and keeps it only if it is faster beyond the measurement noise. Calls are synchronous and Helion does not interrupt them, so the agent must return by the deadline. An exception ends the session, as do 20 invalid proposals in a row. Each autotuned specialization runs its own session with the same agent; a session's first request has ``feedback`` ``None``. Helion runs no agent of its own: how the agent produces sources (a model API, a coding-agent CLI) and any confinement of that agent are the caller's. Pass as ``@helion.kernel(..., autotune_handoff_agent=agent)``.

.. autoattribute:: Settings.autotune_ignore_errors

   Continue autotuning even when candidate configurations raise recoverable runtime errors (for example, GPU out-of-memory). If an in-process candidate encounters an unrecoverable device error, such as a CUDA assertion or illegal memory access, the search raises ``helion.exc.TritonUnrecoverableRuntimeError`` even when this option is enabled. This applies to Triton and CuTe: the device context cannot safely run another candidate. Default is ``False``. Controlled by ``HELION_AUTOTUNE_IGNORE_ERRORS``.

.. autoattribute:: Settings.autotune_accuracy_check

   Validate each candidate configuration against a baseline output before accepting it. A NaN that matches a NaN at the same position counts as accurate; a NaN on one side only does not. Default is ``True``. Controlled by ``HELION_AUTOTUNE_ACCURACY_CHECK``.

   Unchecked searches have separate cache keys. The old default key could contain an unchecked winner, so both default and unchecked searches can require retuning after the upgrade.

   With the default baseline and tolerances, an fp16 or bf16 tensor leaf of the output or a written argument that fails the elementwise comparison gets a second check. Each error may exceed its local tolerance by up to one unit in the last place (ULP) at the largest finite magnitude in the baseline tensor. This extra allowance is capped at eight times the RMS-scaled absolute tolerance. The whole tensor's relative L2 error must be at most one unit roundoff (``eps/2``). This can admit small isolated errors. NaNs and infinities must still match. Tensors inside opaque dataclasses and callback captures keep the elementwise comparison.

   A second local run of the baseline on fresh copies of the inputs measures variation from unordered updates. If twice its relative L2 error is below 1 (the error of an all-zero result against a nonzero baseline), each limit is the larger of its original value and twice the corresponding measurement (maximum excess or relative L2 error). Calibration is skipped for distributed kernels, kernels that draw fresh random seeds, kernels whose output shapes depend on a tuned block size and out-of-memory failures. Setting either baseline tolerance, a custom baseline or a custom check disables both the extra run and the roundoff allowance. Handoff evaluation keeps the elementwise comparison.

   A bool or integer tensor may hold what rounding decides, such as the sign of a sum that is almost zero. When a configuration first fails the check, the baseline runs up to seven more times: on its inputs, and six times on copies whose floats moved by 1/128 of themselves, half of them up and half down. Where these runs give an element two values, it may have either, and where they give more, any between the least and the largest. A tensor is still compared as a whole if it changes on the same inputs, or if it is a bool tensor of which more than half changes. So is every tensor if

   - the kernel computes an index, a loop bound or a condition from a float, or reads an integer or bool tensor that it writes (as an atomic does) or that its host code computes,
   - an integer or bool argument shares its memory with another argument,
   - it has an opaque op or random numbers, or writes through a device pointer,
   - it is distributed, or its output shapes depend on a tuned block size,
   - a baseline tolerance, a custom baseline or a custom check is set.

   Before the runs the check judges, the free blocks of PyTorch's caching CUDA allocator are filled with a poison byte, so that a config that reads an output before writing it does not pass on values an earlier run left in the memory it recycles. This covers the baseline runs (the execution default's, where it differs, and the autotuning reference config's) and each candidate where the allocator is PyTorch's own in its default configuration; under a configured allocator (``PYTORCH_ALLOC_CONF`` settings, a memory pool of the caller, expandable segments) the poison is partial, and a baseline computed by ``autotune_baseline_fn`` is not preceded by it. Under an allocator backend that is not PyTorch's own (``backend:cudaMallocAsync``, a pluggable allocator) freed-memory poisoning before the accuracy-checked runs of that process is skipped, because its allocator lists no blocks: those runs are judged without it, and the first search of the process logs a warning that names the backend. A backend chosen in ``PYTORCH_ALLOC_CONF`` is the benchmark worker's too; an allocator installed with ``torch.cuda.memory.change_current_allocator`` is not, and the candidates the worker checks are then poisoned as under PyTorch's own allocator.

.. autoattribute:: Settings.autotune_baseline_atol

   Absolute tolerance for baseline output comparison during autotune accuracy checks. For floating-point tensors the default is ``1e-2 * max(1, rms(baseline))`` per tensor, including when only the relative tolerance is set. Both tolerances default to zero under ``autotune_fp8_accuracy="bitwise"`` only when every tensor of the outputs and of the arguments that the baseline wrote is fp8 and neither tolerance is set. (A tensor given to an opaque op such as ``hl.inline_triton`` counts as written.) An explicit absolute tolerance disables this scaling.

.. autoattribute:: Settings.autotune_baseline_rtol

   Relative tolerance for baseline output comparison during autotune accuracy checks. The default is ``1e-2``, with the same all-fp8 exception as ``autotune_baseline_atol``.

.. autoattribute:: Settings.autotune_baseline_accuracy_check_fn

   Replaces the default accuracy check (and the ``autotune_baseline_atol`` / ``autotune_baseline_rtol`` tolerances and the ``autotune_fp8_accuracy`` mode) with ``check(actual, expected)``, which raises ``AssertionError`` to reject a candidate. :class:`helion.autotuner.AccuracyCheck` builds one from tolerances and an fp8 mode of its own (``fp8_accuracy``, ``"ulp"`` by default), optionally scaling ``atol`` by each output's rms or peak magnitude; the autotune cache keys it by its fields, so a tuned config is reused only under an equal check. Ordinary searches distinguish the presence of an arbitrary callback from the default check. Its identity is not fingerprinted. CuTe flash autotune results with such a callback are one-shot. Default is ``None``.

.. autoattribute:: Settings.autotune_fp8_accuracy

   How autotune accuracy checks compare fp8 output tensors against the baseline. ``"ulp"`` (default) compares dequantized values: each finite element must lie within one fp8 ulp plus the tolerances (a ``float8_e8m0fnu`` element within one exponent step, without the tolerances), NaN and infinite elements must match exactly, and the one-ulp differences must not be systematically one-directional. ``"bitwise"`` requires identical bytes whenever every output, and every argument that the baseline wrote, is fp8 and no explicit tolerance is set. (A tensor given to an opaque op such as ``hl.inline_triton`` counts as written.) Explicit zero tolerances (``autotune_baseline_atol=0`` with ``autotune_baseline_rtol=0``) select ``"bitwise"`` whatever this setting says. Ignored when ``autotune_baseline_accuracy_check_fn`` is set: that check replaces the default one (an :class:`helion.autotuner.AccuracyCheck` compares fp8 outputs by its own ``fp8_accuracy``). Controlled by ``HELION_AUTOTUNE_FP8_ACCURACY``.

.. autoattribute:: Settings.autotune_search_acf

   List of PTXAS config file paths to search during autotuning. Empty list (default) disables the feature. An empty string entry represents not passing a config. Controlled by ``HELION_AUTOTUNE_SEARCH_ACF`` (comma-separated paths).

.. autoattribute:: Settings.autotune_rebenchmark_threshold

   Controls how aggressively Helion re-runs promising configs to avoid outliers. Default is ``1.5`` (re-benchmark anything within 1.5x of the best).

.. autoattribute:: Settings.autotune_l2_flush_sweep

   Follow every L2 flush of the autotuner's timers, in the search and in the final selection, with a sweep that reads a buffer of twice the L2 with evict-last loads and so displaces the lines earlier calls loaded or stored with an evict-last hint. Those lines survive the flush, which writes ordinary lines, so without the sweep a hinted candidate reads part of its operands warm from its second timed call on, and the search favors hints that a kernel running between other kernels does not profit from. Each timed call then runs behind [flush, sweep] (and a benchmark prelude's work after them), and the reading leaves the sweep out as it leaves the flush out: the CUDA activity trace reads the call's own kernels, and CUDA events time single calls with the flush and the sweep before the start event. A short kernel timed as CUDA graph replays (``HELION_BENCHMARK_CUDAGRAPH=1``) is then timed as single flushed replays instead of batches minus a graph of the flushes alone, which read hinted calls low with the sweep inside. A regime that never flushes (``HELION_AUTOTUNE_L2_FLUSH=0``) does not sweep either. The winners of searches with the sweep get autotune cache keys of their own. Default is ``False``. Controlled by ``HELION_AUTOTUNE_L2_FLUSH_SWEEP``.

.. autoattribute:: Settings.autotune_prelude_regime

   How a search timed behind a benchmark prelude (the kernel calls before it in a sequence, ``benchmark_prelude.timed_behind``, the regime of helion.inductor's ``tune_in_sequence``) times its candidates. ``"flush"`` (the default): every timed call follows an L2 flush and the prelude's work, and the reading leaves the work out. ``"cycle"``: every window of the search and of its final selection captures CUDA graphs of back-to-back cycles over rotating copies of the prelude's tensors (aiming at a round that reads three times the L2, within 2 to 16 copies and fewer where one rotation would outlast 20 ms), one of the work alone and one of the work and the candidate, without a flush; the reading is the median difference of their times per cycle, the time the candidate adds to a cycle, which includes what it does to the next cycle's work: the L2 lines it leaves, and the early launch of that work when the candidate releases its dependents (PDL). The winners of searches in the ``cycle`` regime get autotune cache keys of their own. helion.inductor's ``tune_in_sequence`` searches every kernel it times behind another kernel in the ``cycle`` regime unless ``HELION_AUTOTUNE_PRELUDE_REGIME`` is set or ``HELION_BENCHMARK_CUDAGRAPH`` is off. Controlled by ``HELION_AUTOTUNE_PRELUDE_REGIME``.

.. autoattribute:: Settings.autotune_progress_bar

   Toggle the interactive progress bar during autotuning. Default is ``True``. Controlled by ``HELION_AUTOTUNE_PROGRESS_BAR``.

.. autoattribute:: Settings.autotune_config_overrides

   Dict of config key/value pairs to force during autotuning. Useful for disabling problematic candidates or pinning experimental options. A search builds every candidate it generates with them, including the configs an LLM proposes in an LLM-guided or LLM-seeded search.
   Provide JSON via ``HELION_AUTOTUNE_CONFIG_OVERRIDES='{"num_warps": 4}'`` for global overrides.
   An entry of None in ``reduction_loops`` keeps that reduction persistent, and ``{"reduction_loop": None}`` sets every entry to None: the configs the autotuner generates and the default config that effort ``"none"`` runs hold None for the reduction, and the thread budget does not roll its None into chunks, in any config. Of the overrides, only these entries of None reach that default config; the others, chunks of ``reduction_loops`` among them, apply to the configs autotuning generates. The entries name the reduction loops by their positions in a config: a reduction the list leaves off takes its defaults, as in a config, and an entry of None for a reduction Helion cannot roll is met, as that reduction is persistent already. A config given explicitly (``config=``, ``configs=``) or saved keeps the chunks it gives. Where the backend cannot hold such a None, the reduction rolls into chunks, and a warning says so: the default config is the one without the override, and the generated configs take the chunk of the autotuning reference config. A row wider than the reduction threads of a backend whose persistent reductions cover no more than those (FlyDSL, 64 of them), or, where a persistent reduction is one tile over the row's padded extent, wider than a tile (2**20 elements on Triton), rolls in every config, given and generated ones too: a given config's None takes that chunk where a persistent reduction is one tile, and rolls as normalization rolls it without the override elsewhere. Where a persistent reduction is one tile, a row of an extent known only at run time (``static_shapes=False``) has no tile size to check: one wider than a tile when the kernel binds rolls as above, and where the autotuning reference config loops over a narrower one, the default config is the one without the override, and the generated and given configs hold the None unchecked, as a given None does without the override. Otherwise each config holds the None where the backend takes it: one the backend refuses to normalize or to render with it, but takes rolled, rolls, be it the default config, a given or a generated one, or one passed to ``to_code`` or ``compile_config`` (a Triton tile of the padded row and the config's other blocks past 2**20 elements; CuTe lays out one row past its threads per loop; Metal folds the lanes of one reduction dim of static extent, at most 64 a thread), with one warning per binding. A config refused both ways raises what it raised without the override, and a config that rolls at its render still reads None. An error of the backend's own compiler past the render (Triton's, the CuTe DSL's) is not caught: it fails that config as it would.
   Configs handed to a search as they are (``configs=[...]``) are timed as given. A backend fits the fields it derives from an overridden one; the other fields of a config are not changed, and a config that is not valid with an override is left out like any other invalid candidate. Where that is the default config (an override that needs another option set, which the default leaves off), the search starts from the seed configs, the cached configs and its samples: the pattern and differential-evolution searches log that they leave the default out, and a random search leaves it out without a line.
   The accuracy baseline's fallback configs (the compiler's seed configs and then sampled configs, tried when the autotuning reference config and its smaller block sizes are refused) are candidates like the search's own: they are built with these values and pass ``autotune_config_filter`` before they are compiled. The autotuning reference config and the execution default are the kernel's own configs and are compiled as they are.

.. autoattribute:: Settings.autotune_effort

   Select the autotuning effort preset. Available values:

   - ``"none"`` – skip autotuning and run the default configuration.
   - ``"quick"`` – limited search for faster runs with decent performance. Uses ``from_best_available`` initial population strategy (no random padding). On the CuTe backend the default search at this effort is ``HeuristicSearch`` with a budget of 100 timed configs, which has no initial population (see :doc:`autotuner`: what keeps ``LFBOTreeSearch`` there, which includes a kernel of a ``helion.inductor`` graph that another kernel runs right behind or that the graph calls back to back, and which settings do not apply).
   - ``"full"`` – exhaustive autotuning (current default behavior). Uses ``from_random`` initial population strategy.

   Each preset also sets a default initial population strategy (see :doc:`../deployment_autotuning` for details).
   Users can still override individual ``autotune_*`` settings; explicit values win over the preset. Controlled by ``HELION_AUTOTUNE_EFFORT``.

.. autoattribute:: Settings.autotune_best_available_max_configs

   Maximum number of cached configs to use when seeding the initial population with the ``from_best_available`` strategy, and of the results of earlier searches of the same kernel that any other search starts from. With ``0`` a search starts from no cached config.
   Default is ``20``. Controlled by ``HELION_BEST_AVAILABLE_MAX_CONFIGS``.

.. autoattribute:: Settings.autotune_best_available_max_cache_scan

   Maximum number of cache files to scan when searching for matching configs in the ``from_best_available`` strategy.
   Default is ``500``. Controlled by ``HELION_BEST_AVAILABLE_MAX_CACHE_SCAN``.

```

### Autotuning Cache

Helion stores the best-performing configs discovered during autotuning in an on-disk cache so subsequent runs can skip the search.

- `HELION_CACHE_DIR`: Override the directory used to store cache entries. Defaults to PyTorch’s `torch._inductor` cache path (typically `/tmp/torchinductor_$USER/helion`).
- `HELION_SKIP_CACHE`: Set to `1` to skip both reading and writing the autotuning cache. Useful for one-off experiments that should not affect cached state. To re-tune and save the result, use `HELION_FORCE_AUTOTUNE=1` instead.
- `TRITON_STORE_BINARY_ONLY`: During autotuning, Helion sets this Triton environment variable to `1` by default, skipping storage of intermediate representations (`.ttir`, `.ttgir`, `.llir`, etc.) and keeping only compiled binaries and metadata. This reduces Triton cache disk usage by approximately 40%. To retain IRs for debugging, set `TRITON_STORE_BINARY_ONLY=0` before running.
- `HELION_KEEP_CACHE`: Set to `1` to keep the backend compile-cache entries for all candidate configs evaluated during autotuning. By default, Helion uses an ephemeral cache directory during autotuning (in place of `TRITON_CACHE_DIR` for the Triton backend and of `CUTE_DSL_CACHE_DIR` for the CuTe backend) and only preserves the winning config's cache entry, avoiding significant disk bloat. Enable this if you need to inspect the compiled artifacts of non-winning configs for debugging. (`HELION_KEEP_TRITON_CACHE` is a deprecated alias that still works for the Triton backend.)

See :class:`helion.autotuner.LocalAutotuneCache` for details on cache keys and behavior.

### Debugging and Development

```{eval-rst}
.. autoattribute:: Settings.print_output_code

   Print generated code to stderr. Default is ``False``. Controlled by ``HELION_PRINT_OUTPUT_CODE=1``.

.. autoattribute:: Settings.print_repro

   Print Helion kernel code, config, and caller code to stderr as a standalone repro script. Default is ``False``. Controlled by ``HELION_PRINT_REPRO=1``.

.. autoattribute:: Settings.output_origin_lines

   Annotate generated code with ``# src[<file>:<line>]`` comments indicating the originating Helion statements.
   Default is ``True``. Controlled by ``HELION_OUTPUT_ORIGIN_LINES`` (set to ``0`` to disable).

.. autoattribute:: Settings.ignore_warnings

   List of warning types to suppress during compilation. Default is an empty list.
   Accepts comma-separated warning class names from ``helion.exc`` via ``HELION_IGNORE_WARNINGS`` (for example, ``HELION_IGNORE_WARNINGS=TensorOperationInWrapper``).

.. autoattribute:: Settings.debug_dtype_asserts

   Emit ``tl.static_assert`` dtype checks after each lowering step. Default is ``False``. Controlled by ``HELION_DEBUG_DTYPE_ASSERTS``.
   A combine function that is traced on one-element vectors gets none: in a scan over several dimensions they stand in for slices, whose values can have other dtypes.
```

### Device Execution Modes

```{eval-rst}
.. autoattribute:: Settings.allow_warp_specialize

   Allow warp specialization for ``tl.range`` calls. Default is ``True``. Controlled by ``HELION_ALLOW_WARP_SPECIALIZE``.

.. autoattribute:: Settings.ref_mode

   Select the reference execution strategy. ``RefMode.OFF`` runs compiled kernels (default); ``RefMode.EAGER`` runs the interpreter for debugging. Controlled by ``HELION_INTERPRET``.
```

### Autotuner Hooks

```{eval-rst}
.. autoattribute:: Settings.autotuner_fn

   Override the callable that constructs autotuner instances. Accepts the same signature as :func:`helion.runtime.settings.default_autotuner_fn`.
   Pass a replacement callable via ``@helion.kernel(..., autotuner_fn=...)`` or ``helion.kernel(autotuner_fn=...)`` at definition time.

.. autoattribute:: Settings.autotune_benchmark_input_banks

   Number of independent argument banks per benchmark graph cycle (default ``1``).
   Set ``HELION_AUTOTUNE_BENCHMARK_INPUT_BANKS`` or pass the setting to
   ``@helion.kernel``. Values above one require the built-in isolated CUDA
   benchmark provider, ``HELION_BENCHMARK_CUDAGRAPH=1``, and a ``replay`` or
   ``off`` L2 regime for search and final selection. The final target must match
   the final regime explicitly: ``HELION_AUTOTUNE_TARGET_REGIME=replay`` for
   replay, or ``HELION_AUTOTUNE_TARGET_REGIME=0`` for off. To select resident
   timing throughout, also set ``HELION_AUTOTUNE_L2_FLUSH=0`` and
   ``HELION_AUTOTUNE_FINAL_L2_FLUSH=0``. Custom benchmark callbacks and
   ``autotune_multi`` and autotune handoff are unsupported with multiple banks.

   Each bank preserves tensor values, shapes, strides, storage offsets and
   aliases while using independent storage. Setup and cloning happen before
   timing. Replay captures one cold bank cycle; off captures an untimed full
   bank cycle followed by a timed full cycle. Results are reported per kernel
   call. The usual graph memory budget includes the cloned input storages and
   retained outputs of every captured cycle (both cycles in off mode);
   an unaffordable bank count fails rather than changing the requested count.
   The bank count changes the autotune cache identity, not the kernel config.
   Resident searches also distinguish their search and final L2 regimes.
   The ``input_clone.v6`` clone-semantics key invalidates earlier loose,
   remote and AOT autotune cache entries on every backend, including default
   one-bank replay searches and searches with custom accuracy callbacks. This
   version detects callback-only tensor mutations and isolates their candidate
   copies while preserving shared closure cells across callbacks, including
   serialization to the benchmark worker. The parent and worker must use
   matching Helion versions. Saved ``Config`` values still load unchanged;
   autotune caches may need retuning and AOT data may need regeneration.
   GPU event nodes time
   exactly one complete cycle inside the graph. Replay's L2 flush or off's
   untimed primer precedes the start event; host submission time is excluded.
   Failed captures cannot substitute another timing mode.
   Final verification uses the isolated worker even on backends whose default
   policy interleaves finalists. Mirrored refinement preserves forward/reverse
   sample ordering while measuring complete bank cycles in that worker.
   Long kernels still execute complete warmup, capture and timed cycles; the
   single-call early-probe shortcut does not apply to this explicit graph mode.

.. autoattribute:: Settings.autotune_benchmark_fn

   Custom benchmark function for rebenchmarking during autotuning. Should have the signature
   ``(fns: list[Callable[[], object]], *, repeat: int, desc: str | None = None) -> list[float]``.
   If ``None`` (default), uses the built-in benchmark function.
   Pass a replacement callable via ``@helion.kernel(..., autotune_benchmark_fn=...)`` at definition time.
   Helion fingerprints the filter and timer together for search results, AOT collection
   and compiled graphs. It includes Python code, the SHA-256 of each available source
   file in full, defaults, closure values, directly read globals (including nested
   functions) and shared containers. A module read directly contributes its name,
   version and file digest when available. Editing an unrelated line in the same
   file can therefore cause another search and compile.

   Prefer Python functions over callable objects or bound methods. Use simple values
   such as integers, lists, tuples or Helion configs for their state. Sets of strings
   or enum members work for membership tests. Use a tuple when order matters, since
   set iteration order can change across processes. Unsupported state, such as a
   captured tensor or logger, prevents reuse. A resumed AOT collection can tune a
   shape again and add another record. A process with ``HELION_DISALLOW_AUTOTUNING=1``
   can fail on a graph miss. Use a fixed config for that deployment if the callback
   cannot be described.

   During lowering, ``torch.compile`` uses your filter and timer together if their
   state still matches graph capture. For example, a timer can append readings to
   a list you supplied. If the state changed before selection, lowering uses a
   private copy of the captured state. Writes to copied containers, closure
   variables and globals then stay in the copy. The same rule applies to an AOT
   ``key=`` function. A cache hit can skip callbacks entirely. Changes to a list
   or counter that a callback reads can also cause a miss on the next search.

   Keep callbacks deterministic. Helion cannot track arbitrary inputs such as the
   contents of a file a callback opens, environment variables it reads or changes
   to a module attribute in memory. After changing one of those inputs, invalidate
   the graph and retune the kernel as described in the exceptions documentation.
```

Built-in values for ``HELION_AUTOTUNER`` include ``"LFBOTreeSearch"`` (default; on the CuTe backend at ``quick`` effort the default is ``"HeuristicSearch"`` with the budget of ``full`` effort, see {doc}`autotuner`), ``"LFBOPatternSearch"``, ``"DESurrogateHybrid"``, ``"PatternSearch"``, ``"DifferentialEvolutionSearch"``, ``"FiniteSearch"``, ``"HeuristicSearch"``, and ``"RandomSearch"``.

## Environment Variable Reference

| Environment Variable | Maps To | Description |
|----------------------|---------|-------------|
| ``HELION_BACKEND`` | ``backend`` | Code generation backend (default ``triton``). Set before defining kernels; an explicit ``backend=`` wins. CuTe is recommended on B200/B300 and requires CUDA 13+ PyTorch and the CuTe dependencies. See {doc}`../backends` for supported values, status and requirements. |
| ``TRITON_F32_DEFAULT`` | ``dot_precision`` | Sets default floating-point precision for Triton dot products (``"tf32"``, ``"tf32x3"``, ``"ieee"``). This variable does not apply to the Pallas backend. |
| ``JAX_DEFAULT_MATMUL_PRECISION`` | ``dot_precision`` | Accepts JAX matmul precision values for Pallas dot products (``"default"``, ``"high"``, ``"highest"``, etc., mapped to Helion ``DotPrecision``). On TPU these values emit Pallas default precision. This variable does not apply to the Triton backend. |
| ``HELION_INDEX_DTYPE`` | ``index_dtype`` | Choose the index dtype (accepts any ``torch.<dtype>`` name, e.g. ``int64``), or set to ``auto``/unset to allow Helion to pick ``int32`` vs ``int64`` based on input sizes and strides (and, under CuTe with static shapes, on the tensors that the kernel creates, if the bind fixes their sizes). |
| ``HELION_STATIC_SHAPES`` | ``static_shapes`` | Set to ``0``/``false`` to disable global static shape specialization. |
| ``HELION_FAST_MATH`` | ``fast_math`` | Set to ``1`` to enable fast math approximations (Helion-level and Inductor-level). May reduce numerical precision and change NaN/Inf behavior and the sign of a zero. |
| ``HELION_FP_CONTRACTION`` | ``fp_contraction`` | Set to ``0`` to round every float product and sum on its own: no FMA contraction (Triton ``enable_fp_fusion=False``, CuTe libNVVM ``-fma=0``, Metal ``#pragma clang fp contract(off)``). Default ``1``. |
| ``HELION_SPLIT_K_REDUCTION`` | ``split_k_reduction`` | ``accumulator`` (default) allows split-K with partials summed in the accumulator dtype, ``output`` also lets a 16-bit output's partials be kept or exchanged in its dtype, ``none`` disables split-K. |
| ``HELION_PERSISTENT_RESERVED_SMS`` | ``persistent_reserved_sms`` | Reserve this many streaming multiprocessors when launching persistent kernels (``0`` uses all available SMs). |
| ``HELION_FORCE_AUTOTUNE`` | ``force_autotune`` | Force the autotuner to run even when explicit configs are provided. The result is saved to the cache. |
| ``HELION_AUTOTUNE_FORCE_PERSISTENT`` | ``autotune_force_persistent`` | Restrict ``pid_type`` to persistent kernel strategies during config search. |
| ``HELION_DISALLOW_AUTOTUNING`` | ``check_autotuning_disabled`` | Hard-disable autotuning; kernels must supply explicit configs when this is ``1``. |
| ``HELION_AUTOTUNE_COMPILE_TIMEOUT`` | ``autotune_compile_timeout`` | Maximum seconds for one precompile subprocess (an accuracy-baseline config past it backs off to smaller block sizes; the search stops with ``InvalidConfig`` when every attempt of the autotuning reference config, as the baseline, is past it), and for a candidate's compile and first call in the benchmark worker (a candidate past it is recorded as failed to compile). |
| ``HELION_AUTOTUNE_WORKER_START_TIMEOUT`` | ``autotune_worker_start_timeout`` | Maximum seconds a fresh benchmark worker may take to start before it is killed; the start is never charged to a candidate's compile deadline. Default: twice the compile deadline, at least ``120``. |
| ``HELION_AUTOTUNE_LOG_LEVEL`` | ``autotune_log_level`` | Adjust logging verbosity; accepts names like ``INFO`` or numeric levels. |
| ``HELION_AUTOTUNE_LOG`` | ``autotune_log`` | Base filename for per-config CSV telemetry and mirrored autotune logs. |
| ``HELION_AUTOTUNE_LOG_DETAILS`` | ``autotune_log_details`` | Enable cost-model dataset sidecar (``.meta.jsonl``) with full configs map. |
| ``HELION_AUTOTUNE_LOG_SEARCH_SPACE`` | ``autotune_log_search_space`` | Enable search space analysis logging (default ``0``). Set to ``1`` to enable. |
| ``HELION_AUTOTUNE_LOG_SEARCH_SPACE_VERBOSE`` | ``autotune_log_search_space_verbose`` | Also log each search-space restriction live at ``INFO`` as it is applied (default ``0``). Implies ``HELION_AUTOTUNE_LOG_SEARCH_SPACE``. |
| ``HELION_AUTOTUNE_LOG_SEARCH_SPACE_PATH`` | ``autotune_log_search_space_path`` | Optional path to save search space analysis JSON files. |
| ``HELION_AUTOTUNE_PRECOMPILE`` | ``autotune_precompile`` | Select the autotuner precompile mode (``"fork"`` (default), ``"spawn"``, or disable when empty). |
| ``HELION_AUTOTUNE_PRECOMPILE_JOBS`` | ``autotune_precompile_jobs`` | Cap the number of concurrent Triton precompile subprocesses and of render workers (CuTe, Triton); with ``1`` Triton generates candidate code serially. |
| ``HELION_CUTE_RNG_STREAM`` | ``cute_rng_stream`` | CuTe RNG policy: ``auto``, ``word0`` or ``philox4``. |
| ``HELION_CUTE_GRAPH_CSE`` | ``cute_graph_cse`` | Set to ``0`` to keep duplicate reductions (and the pure chains between them) of the traced device IR as traced on CuTe, for bisecting structural-matcher regressions. Default ``1``; results are bitwise identical either way. |
| ``HELION_CUTE_EXACT_DIVISION`` | ``cute_exact_division`` | Set to ``1`` for IEEE round-to-nearest fp32 division on CuTe (eager's quotient bit for bit; a division by a loop-invariant scalar goes through the hoisted Markstein sequence). Default ``0``: ``div.full.f32``, within 2 ulp, bit for bit the Triton backend's division. |
| ``HELION_CUTE_PTXAS_OPT_LEVEL`` | ``cute_ptxas_opt_level`` | CuTe only. Set to ``0``-``3`` to assemble every CuTe kernel at that ptxas ``-O`` level. Default unset: ptxas's own ``-O3``. |
| ``HELION_CUTE_PROMOTE_HALF_ATOMIC_OUTPUTS`` | ``cute_promote_half_atomic_outputs`` | Set to ``1`` to accumulate a fresh float16 ``hl.atomic_add`` output in float32 and cast once on return (more accurate, one extra kernel per call, differs from the Triton backend). Default ``0``: add into the float16 storage with native packed half reductions. |
| ``HELION_AUTOTUNE_RANDOM_SEED`` | ``autotune_random_seed`` | Seed used for randomized autotuning searches. |
| ``HELION_AUTOTUNE_MAX_GENERATIONS`` | ``autotune_max_generations`` | Upper bound on generations for Pattern Search and Differential Evolution. ``HeuristicSearch`` runs until it converges when this is set, at most that many generations of 40 timed configs and at least one (also for ``0``); it is the default search on the CuTe backend at ``quick`` effort, but for the kernels that keep ``LFBOTreeSearch`` there, whose generations this caps (see {doc}`autotuner`). |
| ``HELION_AUTOTUNE_BENCHMARK_INPUT_BANKS`` | ``autotune_benchmark_input_banks`` | Independent argument banks per benchmark graph cycle (default ``1``). Multiple banks require the built-in isolated CUDA provider and matching replay/off search and final timing regimes; reported latency is per kernel call. |
| ``HELION_AUTOTUNE_BUDGET_SECONDS`` | ``autotune_budget_seconds`` | Wall-clock budget for an autotune run. |
| ``HELION_AUTOTUNE_ACCURACY_CHECK`` | ``autotune_accuracy_check`` | Toggle baseline validation for candidate configs. |
| ``HELION_AUTOTUNE_EFFORT`` | ``autotune_effort`` | Select autotuning preset (``"none"``, ``"quick"``, ``"full"``). On the CuTe backend ``"quick"`` runs ``HeuristicSearch`` with 100 timed configs where ``HELION_AUTOTUNER`` names no search (not for the kernel of a process group, nor for a kernel that another kernel of its sequence runs right behind or that its graph calls back to back: they keep ``LFBOTreeSearch``; see {doc}`autotuner`). |
| ``HELION_AUTOTUNE_SEARCH_ACF`` | ``autotune_search_acf`` | Comma-separated list of PTXAS config file paths to search during autotuning. |
| ``HELION_AUTOTUNER_INITIAL_POPULATION`` | (effort profile) | Override the initial population strategy (``"from_random"``, ``"from_best_available"``). A kernel that sets it (or ``autotune_initial_population_strategy``) keeps ``LFBOTreeSearch`` as its default search on the CuTe backend at ``quick`` effort. |
| ``HELION_BEST_AVAILABLE_MAX_CONFIGS`` | ``autotune_best_available_max_configs`` | Maximum cached configs to seed when using ``from_best_available`` strategy, and maximum results of earlier searches of the same kernel to start from. |
| ``HELION_BEST_AVAILABLE_MAX_CACHE_SCAN`` | ``autotune_best_available_max_cache_scan`` | Maximum cache files to scan when using ``from_best_available`` strategy. |
| ``HELION_REBENCHMARK_THRESHOLD`` | ``autotune_rebenchmark_threshold`` | Re-run configs whose performance is within a multiplier of the current best. |
| ``HELION_AUTOTUNE_FINAL_SELECTION_ROUNDS`` | (effort profile ``final_selection``) | Rounds of the full-effort final selection, which picks the returned config with harness-grade windows after the search (and after the finishing phase and any backend refinement): a 5 s thermal warmup, one 500+500 ms screen of the retained shortlist when it is longer than the finalists (the search's best configs and the configs it pinned: the pattern searches pin the compiler's seeds, the user's seed configs, the autotuning reference config and, where they start ``from_random``, what earlier searches of the kernel returned, a differential-evolution search the first three and only when it starts ``from_best_available``; on the CuTe backend, whose heuristics plant 50 to 170 seeds for a tensor-core kernel, a compiler seed the search read beyond 1.25x of its best reading loses its pinned place, except the best four compiler seeds, the seed that stands for the code the kernel runs without autotuning where a compiler seed was promoted to its default config, and the seeds still on a CUDA-event reading, which the search's timer never read: the screen reads them, or the rounds where the shortlist is too short for a screen, which take every shortlisted config still on a CUDA-event reading, a seed or not; where a budget sheds the screen, the rounds read the ones their ranking takes), then the best 8 survivors plus the best seed and the search's incumbent run 4 rounds of 500+500 ms steady windows in alternating order; the median across rounds decides and a finalist that misses a round cannot win. On an NVIDIA CUDA device, a selection that flushes L2 before every timed call in every regime it may time in, and whose windows CUDA events or the activity trace time, times its finalists on one set of the kernel's arguments, each window after displacing the lines earlier ones pinned with evict-last hints (a kernel's time depends on where its operands sit, by more than finalists differ); one in a warm regime (``replay``, ``0``), one timed by a wall-clock worker or by a backend's own steady timer, one on a ROCm build, one of a kernel whose ``autotune_baseline_fn`` left alone an argument that the kernel writes, and one in the autotuning process of a kernel that takes the caller's tensor objects alone give each finalist a private copy where device memory allows. Where the kernel's surface names family knobs (knobs whose value picks a distinct kernel body, such as the CuTe flash pipeline family), the best shortlisted config of up to 2 families the ranking would drop, each within 1.25x of the best reading, joins the shortlist and the survivors (``F`` rows of the final-selection table): the search's short windows run at boost clocks while the steady windows run at the sustained, power-capped clock, which depends on the body's energy per call, so a body the search ranks 1-6% behind can win the windows. This adds about 60-150 s to every full-effort autotune on every backend (the search's own 50-200 ms windows mis-rank finalists by 3-6% on power-limited GPUs, and a window needs about 500 ms of warmup after the idle gap between windows before the B200 power limiter settles). ``0`` restores the single-pass final verification and its ``HELION_AUTOTUNE_FINAL_REBENCHMARK_*`` knobs, which the selection otherwise ignores (warned once). Under ``HELION_AUTOTUNE_BUDGET_SECONDS`` the search phase keeps the phase's estimated time back plus the wall time of one search generation (the generation in flight finishes its benchmark pass after the budget check); together they take at most a quarter of the budget, so a long generation shortens the selection rather than the search, except that the selection's smallest plan (up to four finalists: two survivors plus the seed and the incumbent, two rounds, no screen or thermal warmup, about 11-17 s) stays reserved past that generation whenever a quarter of the budget covers it (budgets under about 70 s do not, and skip the selection). The phase is sized to whatever is left when it starts: the screen goes first, then the second regime's column, then the family quota, then rounds (down to 2), then survivors (down to 2), then the thermal warmup; it is skipped when even that does not fit. |
| ``HELION_AUTOTUNE_TARGET_REGIME`` | (effort profile ``final_selection``) | The L2 regime the full-effort final selection selects by. The search times candidates in the regime of ``HELION_AUTOTUNE_L2_FLUSH`` (``call``: flush before every timed call, the default; ``replay``: one flush, then a burst of back-to-back calls; ``0``: never flushed) and the final selection in ``HELION_AUTOTUNE_FINAL_L2_FLUSH`` (default: the search's regime, ``replay`` for a resident search; with ``HELION_AUTOTUNE_L2_FLUSH`` unset the CuTe backend selects in ``kernel``: flushed before every call like ``call``, each sample the span of the call's kernels in the CUDA activity trace, which CUDA events time too coarsely to rank its finalists; its windows run in the benchmark worker, a warmup and at most 1000 timed calls traced in one session; it falls back to ``call`` when the finalists are timed in-process or by a wall-clock worker, under a process group, without CUDA activity tracing, or when the worker's trace probe fails, e.g. another tool holds the activity API; a CuTe search that kept CUDA events for its candidates because its best initial config reads at or above the bound of that choice (64 us in the benchmark worker, 1024 us, one replay batch of kernel time, where its candidates are timed in the autotuning process; see ``HELION_AUTOTUNE_L2_FLUSH``), and not because it has a ratio objective, runs behind a benchmark prelude or under ``HELION_BENCHMARK_CUDAGRAPH=1``, selects in ``call`` instead when none of the three variables names a regime (``HELION_AUTOTUNE_TARGET_REGIME`` unset or ``auto``), unless its best reading has come under that bound by the time it selects (it then selects in the backend's regime): an event step is small against such a kernel and a profiling session changes what it times by an amount that depends on the config, so its finalists are ranked as its candidates were, per flushed call between CUDA events, and each window is read by the central mean of its event times (their mean without the stalled samples and without the lowest and the highest tenth) instead of their median, which is a value of the event clock's grid; a window of batched graph replays keeps its median; with one of the three variables set to a regime the selection runs as named, in ``kernel`` where the names leave the regime to the backend). Each of the three variables also accepts ``kernel``; ``HELION_AUTOTUNE_L2_FLUSH=kernel`` keeps the search per-call flushed (``call``) and names the trace timer for the final selection; it does not decide which timer reads the search's own candidates (see ``HELION_AUTOTUNE_L2_FLUSH``: a short CuTe search moves to the trace under ``call`` and ``kernel`` alike). A warm regime dilutes a kernel's cold start to a fraction of a reading, so finalists that differ only in how the first call treats its operands (an L2 eviction hint on a state load, a prefetch, a pipeline depth) tie there while they differ by 20-40% per call flushed. Unset or ``auto``: the finalists tied within the policy's ``tie_tolerance`` (1%) of the best median in a ``replay`` or ``0`` selection are timed again for ``tiebreak_rounds`` (2) rounds of the same windows per call flushed (in ``kernel`` for the CuTe backend, else ``call``) and the cold medians break the tie (the warm pick stands unless a tied rival is faster cold by more than the tolerance); a ``call`` selection takes no second column. ``call`` / ``replay`` / ``0`` / ``kernel``: every finalist is timed in that regime as well (when it is not the selection's regime already) and that column selects outright, the finalists' recorded time being its median; set it to the regime the kernel is scored in. In rotating-bank searches (``HELION_AUTOTUNE_BENCHMARK_INPUT_BANKS > 1``) selecting in ``0`` with ``HELION_AUTOTUNE_TARGET_REGIME=0`` (no second L2 regime), finalists tied within ``tie_tolerance`` (1%) at sustained clocks whose settled search readings diverge by more than ``tie_tolerance`` additionally run ``tiebreak_rounds`` alternating rested burst rounds (0.25 s idle, 0+5 ms windows, L2 ``0``) to break the tie while keeping their sustained median as recorded perf. The final-selection table reports both columns; the second column costs ``tiebreak_rounds`` windows per finalist timed in it, is the second item shed under a budget, and is reserved for only where the regimes or rested burst tie-breaking call for one. This is not ``HELION_AUTOTUNE_FINAL_L2_FLUSH``, which moves the whole phase (shortlist screen, survivors and rounds) into one regime: under ``TARGET_REGIME=call`` on a ``replay`` selection the shortlist is still screened warm, so a shortlist member that is good only cold can be screened out before the ``call`` column sees it; ``FINAL_L2_FLUSH=call`` is the cheaper choice when only the per-call flushed pick matters, the target regime the one for seeing both columns. |
| ``HELION_AUTOTUNE_L2_FLUSH`` | (search timer) | The L2 regime the search times its candidates in: ``call`` (flush before every timed call, the default), ``replay`` (one flush, then a burst of back-to-back calls), ``0`` (never flushed) or ``kernel`` (for the search the same as ``call``; it names the trace timer for the final selection); ``HELION_AUTOTUNE_TARGET_REGIME`` describes the regimes and the final selection's. The timer of a search in the ``call`` regime is one CUDA event pair around each flushed launch, which reads the kernel plus the launch latency (about 4.6 us on a B200) in steps of about 2 us, too coarse to rank the configs of a kernel of a few microseconds. A CuTe pattern, LFBO or differential-evolution search whose initial population's best config reads below 64 us that way therefore moves to the CUDA activity trace, the timer of the CuTe final selection: it reads that population once more on the trace, which replaces the CUDA-event readings (a config the trace reads in neither of two passes leaves the initial population, since its CUDA-event reading cannot be compared with the others; every config the events read within 1024 us is read again, and one they read beyond 1024 us is read again unless they read it beyond the best event reading, taken once for every kernel its call launches, plus the best reading times the re-timing threshold, at least 1: such a config keeps its event reading, and as long as the events add no more than the best event reading to a launch, the other timer reads it beyond that threshold of the best too), and times every later candidate and every re-timing from the trace, in the benchmark worker, after displacing the L2 lines that earlier candidates' evict-last loads left resident on the shared arguments (with a sweep of a buffer of its own: the lines of the buffer that the window's flushes write would stay in L2 through the window). The single-pass final verification of such a search (quick effort, or ``HELION_AUTOTUNE_FINAL_SELECTION_ROUNDS=0``) is read from the trace too, at most 1000 timed calls per finalist, in the benchmark worker also under ``HELION_AUTOTUNE_FINAL_REBENCHMARK_ISOLATED=0``. Its pattern-search paths and polish rounds count a step within the repeatability of those readings (three spreads of the population's re-readings, at least 0.5% and 1.5 steps of the trace's 32 ns clock) as a tie instead of the fixed 0.1%: a path stops on a tie, and the polish descent moves across one only to code it has not timed, for at most three rounds without a new lowest reading. The early stop of a differential-evolution search (``min_improvement_delta`` and ``patience``; on by default in ``DESurrogateHybrid``) reads the same repeatability: a best reading that moved less than it over ``patience`` generations is no improvement, also where the delta is 0. (The surrogate hybrid re-times no config during its generations, so for it the repeatability is the 0.5% and the clock's steps.) A window whose trace cannot be read, or a job the benchmark worker cannot take, gives no reading rather than a CUDA-event reading: a new candidate counts as failed and a re-timed config keeps the reading it had. A search behind a prelude with ``autotune_prelude_regime="cycle"`` keeps the cycle timer throughout. It uses the fixed rule and the same contest slack as event timings. These searches keep CUDA events and the fixed rule: one whose kernel is longer; the LLM-guided search, which has no initial population (so does the LLM stage of the LLM-seeded hybrid, whose readings the second stage's surrogate drops if that stage moves to the trace); the CuTe flash search, whose terminal refinement re-times with wall-clock sweeps in the autotuning process; a multi-shape search; a search under ``HELION_BENCHMARK_CUDAGRAPH=1``, which times its candidates as graph replays; one whose worker cannot trace; one with ``autotune_benchmark_fn``, which re-times with the user's function; one inside ``find_handoff``, whose session ranks and returns the readings of every batch; one whose ``autotune_budget_seconds`` is used up by the initial population, or runs out while that population is read again (the passes stop there and every config keeps its CUDA-event reading); and one whose trace reads none of the initial configs. A config whose kernel leaves a sticky device error in the benchmark worker while the population is read again has failed, not been read: it counts as failed from there on, whichever timer the search goes on with. A search whose candidates are timed in the autotuning process (``autotune_benchmark_subprocess`` off, or ``torch.distributed`` initialized) has no worker to trace in, and there an event pair around one flushed launch also holds the launch's time on the host (on a GB300, grouped projections of 21 and 40 us read 40 and 51 us, the configs of the shorter one alike). A CuTe search timed there, or a Triton search on ROCm, whose best initial config reads below 1024 us (one replay batch of kernel time, rather than the 64 us of the worker's event clock: the host time in a sample does not shrink with the kernel) moves to batched CUDA graph replays instead: every later candidate, re-timing and per-call flushed final-selection window is one captured graph of [flush, launch] pairs that holds about a millisecond of kernel time (at most 64 launches) against a graph of the same flushes, which leaves the host out and reads in steps under half a percent of a kernel of 16 us or more (a shorter kernel fills the 64 launches without reaching that kernel time: a 3 us kernel reads in steps of 2%); the initial population is read once more that way, with the same exception (a config the events read beyond 1024 us and beyond that bound keeps its event reading), and the tie rule above applies with the steps of a replay sample. A candidate's window starts by displacing the L2 lines that earlier windows' evict-last loads left resident on the shared arguments, as a traced window does; a re-timing pass, which interleaves its configs on those arguments, does not displace them between two configs, so each config of a pass reads with the lines any of them pinned and can read lower there than in a window of its own. It keeps CUDA events for a kernel with a process group (its ranks launch in lockstep), with ``autotune_benchmark_fn``, on a backend with its own timer, with rotating input banks, behind a benchmark prelude, under ``HELION_AUTOTUNE_L2_FLUSH_SWEEP`` (whose graph replays are single ones), under ``HELION_BENCHMARK_CUDAGRAPH=0``, on a device without CUDA graphs, and when the best initial config's launch cannot be captured; a later candidate that cannot be captured is read with CUDA events, above what a batch reads, one whose first flushed replay outlasts the timer's windows (50 ms or more, where the backend's searches probe for long kernels) is read from that one replay, with its flush and its graph launch (about 0.04 ms on a GB300, under a thousandth of such a launch), and a re-timing or a final-selection window gives a config it cannot read from such a batch no reading: a re-timed config keeps the reading it had, and a finalist without a reading in a round cannot win. On ROCm, whose build has no trace timer and whose event pair reads a floor of about 6.5 us for every kernel up to a few microseconds (MI350, ROCm 7.0.2: dozens of vector_add configs tied at the best reading), a Triton pattern, LFBO or differential-evolution search whose best initial config reads below 64 us in its benchmark worker moves to the same batched graph replays there: whether the best config's launch can be captured is asked of the worker, every later candidate, re-timing and per-call flushed final-selection window is read there from such batches, with the exceptions above, and a re-reading of the initial population stops when the budget runs out, as on the trace. Its single-pass final verification (quick effort, or ``HELION_AUTOTUNE_FINAL_SELECTION_ROUNDS=0``) interleaves the finalists' batched replays in the autotuning process, as Triton interleaves their events there by default (``HELION_AUTOTUNE_FINAL_REBENCHMARK_ISOLATED=1`` reads them in the worker). A HIP event reads in 40 ns steps, so its tie rule counts those steps. Graph captures on ROCm all use one side stream per device: there a process that has launched kernels on three or more distinct side streams before its first cooperative launch runs every later cooperative (``hl.barrier``) launch about 4.5x slower (MI350, ROCm 7.0.2, with HIP's default of four hardware queues per device). |
| ``HELION_AUTOTUNE_L2_FLUSH_SWEEP`` | ``autotune_l2_flush_sweep`` | Follow every L2 flush of the search and the final selection with a sweep that displaces the L2 lines earlier calls pinned with evict-last hints, which survive the flush (default ``0``). The readings leave the sweep out as they leave the flush out; graph-replayed short kernels are timed as single flushed replays rather than batches minus a flush-only graph. |
| ``HELION_AUTOTUNE_PRELUDE_REGIME`` | ``autotune_prelude_regime`` | How a search behind a benchmark prelude times its candidates: ``flush`` (default; a flush and the prelude's work before every timed call) or ``cycle`` (CUDA graphs of back-to-back cycles of the work and the candidate over rotating argument copies, reading what the candidate adds to a cycle of the work alone). helion.inductor's ``tune_in_sequence`` uses ``cycle`` for kernels timed behind another unless this variable is set or ``HELION_BENCHMARK_CUDAGRAPH`` is off. |
| ``HELION_AUTOTUNE_PROGRESS_BAR`` | ``autotune_progress_bar`` | Enable or disable the progress bar UI during autotuning. |
| ``HELION_AUTOTUNE_IGNORE_ERRORS`` | ``autotune_ignore_errors`` | Continue autotuning even when recoverable runtime errors occur. |
| ``HELION_AUTOTUNE_CONFIG_OVERRIDES`` | ``autotune_config_overrides`` | Supply JSON forcing particular autotuner config key/value pairs. |
| ``TRITON_STORE_BINARY_ONLY`` | Triton (autotuning) | Set to ``1`` during autotuning to skip Triton intermediate IRs, reducing cache size ~40%. Set to ``0`` to retain IRs for debugging. |
| ``HELION_CACHE_DIR`` | ``LocalAutotuneCache`` | Override the on-disk directory used for cached autotuning artifacts. |
| ``HELION_SKIP_CACHE`` | ``LocalAutotuneCache`` | When set to ``1``, skip both reading and writing the autotuning cache entirely. |
| ``HELION_ASSERT_CACHE_HIT`` | ``AutotuneCacheBase`` | When set to ``1``, require a cache hit; raises ``CacheAssertionError`` on cache miss with detailed diagnostics. |
| ``HELION_AUTOTUNE_CACHE`` | ``autotune_cache`` | Cache class to use (``"LocalAutotuneCache"`` (default), ``"StrictLocalAutotuneCache"``, ``"RemoteAutotuneCache"``, ``"StrictRemoteAutotuneCache"``, ``"AOTAutotuneCache"``). |
| ``HELION_REMOTE_CACHE_BACKEND`` | (used by ``RemoteAutotuneCache`` and warm-start) | Fully-qualified class path to a ``RemoteCacheBackend`` subclass (e.g. ``mypackage.cache.RedisBackend``); enables remote read-through/write-through caching and, when the backend overrides ``list()``, remote warm-start lookups for ``from_best_available`` / ``helion.from_cache``. |
| ``HELION_BENCHMARK_CUDAGRAPH`` | (benchmarking) | Wrap ``run_example``'s timing loop in CUDA-graph capture/replay so launch overhead is amortized for both helion and the torch baseline. Unset, it is on inside ``run_example``; autotuning then times calls eagerly, except a call that launches several kernels (CuTe's split-K workspace schedule and materialized fission modules), which the search's trace timer and the per-call kernel timer read as a replay of one captured graph, on the scale of its one-kernel rivals' eager calls (the event timers and a benchmark prelude in the ``flush`` regime keep it eager; the ``cycle`` regime, ``autotune_prelude_regime``, captures the prelude's work and the candidate in CUDA graphs, and so do the windows of a search that reads its candidates from the trace, and those of the ``kernel`` regime, in the ``flush`` regime behind the prelude of a sequence that its harness runs as replays of one CUDA graph, ``KernelSequence(replayed=True)``, as better-benchmark's port regime does: they read the replays between CUDA events). Set ``0`` to opt out of these (behind such a sequence the search then keeps CUDA events, and better-benchmark's harness does not call its sequence a replayed one; an explicit ``HELION_AUTOTUNE_PRELUDE_REGIME=cycle`` still captures its graphs: the variable only keeps helion.inductor from choosing that regime); ``1`` to enable globally. Capture silently falls back to non-CG if unavailable (no CUDA, nested capture); HIP graphs are captured as CUDA graphs are. Note: ``=1`` globally also applies during autotune, which is counterproductive — each of thousands of configs triggers a fresh capture (warmup + sync per config, no reuse across configs since launch parameters differ), captured graphs accumulate memory pool allocations, and many configs raise on capture due to shape/stride differences across the search space. Prefer leaving unset (default off in autotune but for those multi-launch calls, on in ``run_example``). When it is on, kernels whose single replay takes under 64 us are timed as one captured graph holding several flushed calls minus a graph of the same flushes, because a lone replay carries the graph launch latency (4-6 us on B200, in ~2 us steps) and would read the same value for every short kernel. A short CuTe search that times its candidates in the autotuning process, and a short Triton search on ROCm, in the benchmark worker or in the autotuning process, read them from such batched replays unless this is ``0`` (see ``HELION_AUTOTUNE_L2_FLUSH``). On CUDA, a full, unbudgeted in-process ``autotune_multi`` search against a custom baseline can time short resident calls and their reference in batched graph replays when L2 flushing is off. An input whose reference cannot be batched uses ordinary timings. A long captured candidate can fill its batch with one replay. When the reference was batched, a candidate capture failure or an output-memory limit that leaves only one short replay restarts the search with ordinary timings for all inputs. Its winner is cached for the requested policy, including after such a retry. Setting the variable explicitly disables this automatic choice. |
| ``HELION_BENCHMARK_GRAPH_WARMUP`` | (benchmarking) | Before the first CUDA graph a benchmark captures, drive the process into its steady graph-dispatch state (16 eager launches on side streams, kept alive; ``steady_graph_dispatch``). A fresh process replays graphs with shorter inter-kernel gaps until it has launched about ten kernels on non-default streams, then every graph of the process replays slower for its lifetime, so without the warm-up the first candidates are ranked in one state and the rest in another. Runs once per device per process; a warm-up that cannot run is skipped (and retried at the next capture), never fatal. Defaults on; set ``0`` to measure the fast state itself (the example catalogue drivers pass this variable through to their workers). Any other value logs a warning and keeps the default. On ROCm the warm-up does not run: there, launches on three or more distinct side streams ahead of a process's first cooperative launch slow every later cooperative (``hl.barrier``) launch of the process about 4.5x (MI350). |
| ``HELION_PRINT_OUTPUT_CODE`` | ``print_output_code`` | Print generated code to stderr for inspection. |
| ``HELION_PRINT_REPRO`` | ``print_repro`` | Print Helion kernel code, config, and caller code to stderr as a standalone repro script. |
| ``HELION_OUTPUT_ORIGIN_LINES`` | ``output_origin_lines`` | Include ``# src[...]`` comments in generated code; set to ``0`` to disable. |
| ``HELION_IGNORE_WARNINGS`` | ``ignore_warnings`` | Comma-separated warning names defined in ``helion.exc`` to suppress. |
| ``HELION_ALLOW_WARP_SPECIALIZE`` | ``allow_warp_specialize`` | Permit warp-specialized code generation for ``tl.range``. |
| ``HELION_DEBUG_DTYPE_ASSERTS`` | ``debug_dtype_asserts`` | Inject dtype assertions after each lowering step, except in a combine function that is traced on one-element vectors. |
| ``HELION_INTERPRET`` | ``ref_mode`` | Run kernels through the reference interpreter when set to ``1`` (maps to ``RefMode.EAGER``). |
| ``HELION_AUTOTUNER`` | ``default_autotuner_fn`` | Select which autotuner implementation to instantiate. Default is ``"LFBOTreeSearch"``; on the CuTe backend at ``quick`` effort it is ``"HeuristicSearch"`` with the 100 timed configs of ``full`` effort (not for the kernel of a process group, nor for a kernel that another kernel of its sequence runs right behind or that its graph calls back to back: they keep ``"LFBOTreeSearch"``), and ``HELION_AUTOTUNER=LFBOTreeSearch`` selects the search that ran there before. A search named here is built from the effort profile: ``"HeuristicSearch"`` at ``quick`` effort times 10 configs. Other options: ``"LFBOPatternSearch"``, ``"DESurrogateHybrid"``, ``"PatternSearch"``, ``"DifferentialEvolutionSearch"``, ``"FiniteSearch"``, ``"HeuristicSearch"``, ``"RandomSearch"``, ``"LLMGuidedSearch"``, ``"LLMSeededSearch"``, ``"LLMSeededLFBOTreeSearch"``. See :doc:`autotuner` for LLM configuration. |

## See Also

- {doc}`config` - Kernel optimization parameters
- {doc}`exceptions` - Exception handling and debugging
- {doc}`autotuner` - Autotuning configuration
