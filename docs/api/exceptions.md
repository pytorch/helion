# Exceptions

The `helion.exc` module provides an exception hierarchy for error handling and diagnostics.

```{eval-rst}
.. currentmodule:: helion.exc
```

## Overview

Helion's exception system provides detailed error messages with automatic source location tracking. All exceptions inherit from `Base` and provide formatted error reports that help identify exactly where and why compilation failed.

Triton lowers `torch._assert_async(predicate)` and
`torch._assert_async(predicate, message)` for a predicate of one element,
with or without `TRITON_DEBUG`. CuTe can lower them for a computed rank-zero
Boolean in supported device fragments. An unsupported assertion, or a traced
assertion on a backend without this lowering, raises
`helion.exc.BackendUnsupported`. The error can name `aten._assert_async.msg`
for either spelling, because Helion traces the effect using the message
overload. A predicate whose element count is known at trace time and is not one raises
`helion.exc.TorchOpTracingError` during tracing, before backend lowering.
If the CuTe launch configuration cannot keep the check in its producing
thread block, compilation raises `helion.exc.InvalidConfig`.

A `@helion.kernel` with such a check is not searched where a compiled function
(`torch.compile`) calls it: a search launches the kernel on example inputs, for which
the check may fail. Its config is:

- the one that an eager call has selected, where the compiled function shares that
  call's binding, or where the kernel keeps its selections apart from its bindings
  ("Caching and Specialization" in the kernel documentation; `force_autotune` and
  `HELION_SKIP_CACHE` set these aside);
- else the one given to it (`config=`);
- or, of several given ones (`configs=[...]`), the first that `autotune_config_filter`
  lets through and the backend accepts. If there is none, the compile fails;
- if none are given, the one that the autotune cache holds for an eager call, or the
  shipped tuning data of a `helion.aot_kernel`, if the compiled function can have it.
  With `static_shapes=False` the cache's key can have facts of an eager call that a
  compile does not know, such as the layout of a tensor that `torch.empty_like` is
  given. Then it finds none;
- else the default config. `force_autotune` sets given configs and the cache aside.

A compiled function keeps the config of its first compile: Dynamo caches what it
compiled in the process, and Inductor on disk, for later processes as well. A process
whose kernel has another config or other settings compiles the function anew. Settings
that only log or print do not count, nor do `autotune_random_seed`, `autotune_precompile`,
`autotune_compile_timeout` and `autotune_benchmark_subprocess`. Each capture needs its
own compilation if any of the following holds.

- The kernel has a config from `set_config()` or from an `autotune()` that sets its
  given configs aside.
- A config option has a type Helion cannot describe, such as a custom class.
- Helion cannot fingerprint a filter or timer used by the search, or the AOT
  selection, including its user key. In environments that disallow autotuning
  (including `HELION_DISALLOW_AUTOTUNING=1`), a graph miss can then raise
  `AutotuningDisallowedInEnvironment`. Use a single fixed config or a callback
  with reproducible state to allow prewarming.

The graph key includes the Python filter and benchmark function as described in
{doc}`settings`. A graph with either callback makes its own selection even if an
eager call has already chosen a config. A fixed config skips these callbacks.
An `AccuracyCheck` counts by its fields. Other functions among the settings generally
count only by presence, and Helion distinguishes the default autotuner from a custom
one. `force_autotune` sets given configs aside.

After editing an untracked function or external dependency, clear Inductor's cache,
then retune searched kernels with `kernel.autotune(args)` and compile the function
again in a fresh process. Helion's search cache normally lives inside Inductor's
cache unless `HELION_CACHE_DIR` names another directory.

When the AOT cache selects a heuristic, graph capture pins the model bytes and
includes their digest in the graph key. A new process sees a changed model without
having to clear Inductor's cache. An existing graph keeps its original selection.

A config that an eager call selects afterwards reaches the function only when you clear
Inductor's cache (`TORCHINDUCTOR_CACHE_DIR`), and start a new process or call
`torch.compiler.reset()`.

The kernels that `torch.compile(..., backend="helion")` generates are searched, on the
inputs of the first call.

A false predicate triggers a CUDA device assertion at execution, which may
first be reported at the next synchronization. The assertion only tests
its predicate: CuTe must prove that an unmasked read stays in bounds if the
predicate may be computed from its value, but stores keep their normal
upper-bound mask. Skipping an out-of-bounds store lane does not itself trigger
a device assertion, nor does a read that gives 0 for an index out of range.
When a checked scalar expression depends on a runtime Python float, CuTe
declines it because the launcher passes that argument at Float32 precision.
A Float64 tensor input retains its precision.
CuTe also declines a checked fragment when a nested loop reuses a block
size registered by an enclosing active tile: the two tile bounds must
remain distinguishable for the assertion to be reliable.

CuTe embeds the UTF-8 message and its terminating null byte in the
generated device code. It accepts at most 254 bytes of message text;
a longer message raises `helion.exc.InvalidAPIUsage` at compile time.

Device assertions are also unsupported in the combine functions passed to
`hl.reduce` or `hl.associative_scan`: the compiler may discard an unused
reduction or scan along with its callback. Effectful Helion calls, such as
`hl.device_print` or `hl.inline_asm_elementwise(..., is_pure=False)`, raise
`helion.exc.NotAllowedInHelperFunction` in either combine function, even
when the result is discarded.

A traced `aten._validate_compressed_sparse_indices` also has no return
value. Backends without a lowering reject the operation instead of
compiling a kernel that omits the validation.

## Exception Hierarchy

### Base Classes

```{eval-rst}
.. autoclass:: Base
   :members:
   :show-inheritance:

.. autoclass:: BaseError
   :members:
   :show-inheritance:

.. autoclass:: BaseWarning
   :members:
   :show-inheritance:
```

## Kernel Context Errors

These exceptions occur when Helion language functions are used incorrectly with respect to kernel context:

```{eval-rst}
.. autoclass:: NotInsideKernel

   Raised when ``helion.language.*`` functions are called outside of a kernel context.

   **Example:**

   .. code-block:: python

      import helion.language as hl

      # This will raise NotInsideKernel
      result = hl.zeros([10])  # Called outside @helion.kernel

.. autoclass:: NotAllowedOnDevice

   Raised when host-only operations are used inside ``hl.tile()`` or ``hl.grid()`` loops.

.. autoclass:: DeviceAPIOnHost

   Raised when device-only APIs are called in host context.

.. autoclass:: CantReadOnDevice

   Raised when attempting to read host variables from device code.

.. autoclass:: NotAllowedInHelperFunction

   Raised when operations requiring kernel context are used in helper functions.
```

## Loop and Control Flow Errors

```{eval-rst}
.. autoclass:: LoopFunctionNotInFor

   Raised when ``hl.tile()`` or ``hl.grid()`` are called outside for loops.

   **Correct usage:**

   .. code-block:: python

      for i in hl.grid(size):  # Correct
          pass

      i = hl.grid(size)        # Raises LoopFunctionNotInFor

.. autoclass:: InvalidDeviceForLoop

   Raised for invalid for loop constructs on device (must use ``hl.tile``/``hl.grid``).

.. autoclass:: NestedDeviceLoopsConflict

   Raised when nested device loops have conflicting block sizes.

.. autoclass:: DeviceLoopElseBlock

   Raised when for...else blocks are used in device loops.

.. autoclass:: NestedGridLoop

   Raised when grid loops are not at function top level.

.. autoclass:: TopLevelStatementBetweenLoops

   Raised when statements appear between top-level loops.

.. autoclass:: LoopDependencyError

   Raised when writing to variables across loop iterations creates dependencies.
```

## Tile and Indexing Errors

```{eval-rst}
.. autoclass:: IncorrectTileUsage

   Raised when tiles are used outside tensor indexing or ``hl.*`` operations.

.. autoclass:: FailedToUnpackTile

   Raised when tuple unpacking fails for single tile.

.. autoclass:: InvalidTileRange

   Raised when ``hl.tile`` is given a range where the begin exceeds the end.

.. autoclass:: OverpackedTile

   Raised when tile is wrapped in container when indexing.

.. autoclass:: RankMismatch

   Raised when tensor rank doesn't match indexing dimensions.

   **Example:**

   .. code-block:: python

      x = torch.randn(10, 20)  # 2D tensor
      for i in hl.grid(10):
          y = x[i, j, k]       # Raises RankMismatch - too many indices

.. autoclass:: InvalidIndexingType

   Raised for invalid types in tensor subscripts.

.. autoclass:: DataDependentOutputShapeNotSupported

   Raised when operations that produce data-dependent output shapes are used inside Helion device loops.

.. autoclass:: HostTensorDirectUsage

    Raised when host tensors are used directly in device code without proper indexing.
```

## Assignment and Variable Errors

```{eval-rst}
.. autoclass:: RequiresTensorInAssignment

   Raised when non-tensor appears on RHS of assignment.

.. autoclass:: NonTensorSubscriptAssign

   Raised for invalid types in subscript assignment.

.. autoclass:: AssignmentMultipleTargets

   Raised for multiple assignment targets (``a=b=1``) on device.

.. autoclass:: InvalidAssignment

   Raised for invalid assignment targets on device.

.. autoclass:: FailedToUnpackTupleAssign

   Raised when tuple unpacking fails in assignment.

.. autoclass:: ShapeMismatch

   Raised for shape incompatibility between tensors.

.. autoclass:: UndefinedVariable

   Raised when referencing undefined variables.

.. autoclass:: CannotModifyHostVariableOnDevice

   Raised when modifying host variables inside device loops without subscript assignment.

.. autoclass:: CannotReadDeviceVariableOnHost

   Raised when attempting to read variables defined inside device loops from host context.

.. autoclass:: DeviceTensorSubscriptAssignmentNotAllowed

   Raised when attempting to assign to subscript of device tensor.
```

## Type and Inference Errors

```{eval-rst}
.. autoclass:: UnsupportedPythonType

   Raised for Python types not supported in kernels.

.. autoclass:: TypeInferenceError

   Raised for type inference failures.

.. autoclass:: CantCombineTypesInControlFlow

   Raised for type conflicts in control flow.

.. autoclass:: TracedArgNotSupported

   Raised for unsupported argument types in traced functions.

.. autoclass:: InvalidAPIUsage

   Raised for incorrect usage of Helion API functions.
```

## Configuration Errors

```{eval-rst}
.. autoclass:: InvalidConfig

   Raised for invalid kernel configurations.

.. autoclass:: NotEnoughConfigs

   Raised when insufficient configs provided for FiniteSearch.

.. autoclass:: ShapeSpecializingCall

   Raised for calls requiring shape specialization.

.. autoclass:: ShapeSpecializingAllocation

   Raised for allocations requiring specialization.

.. autoclass:: SpecializeOnDevice

   Raised when ``hl.specialize()`` is called in device loop.

.. autoclass:: SpecializeArgType

   Raised for invalid arguments to ``hl.specialize()``.

.. autoclass:: ConfigSpecFragmentWithSymInt

   Legacy exception retained for import compatibility; it is no longer raised.
   Symbolic fragment domains instead emit a ``FutureWarning``. Legacy fixed
   configurations remain supported when the selected/default scalar can be typed;
   autotuning may still fail while evaluating a symbolic domain.

.. autoclass:: AutotuningDisallowedInEnvironment

   Raised when autotuning is disabled in environment and no config is provided.
```

## Tunable Parameter Errors

```{eval-rst}
.. autoclass:: RegisterTunableArgTypes

   Raised for invalid argument types to ``hl.register_tunable()``.

.. autoclass:: TunableTypeNotSupported

   Raised for unsupported tunable parameter types.

.. autoclass:: TunableNameConflict

   Raised for duplicate tunable parameter names.

.. autoclass:: TunableSpecialized

   Raised when a tunable, or a value a helper computes from it, would be
   evaluated at its hint while the kernel is traced, so every config would
   compute with the hint.
```

## Language and Syntax Errors

```{eval-rst}
.. autoclass:: NamingConflict

   Raised when reserved variable names are used.

.. autoclass:: ClosuresNotSupported

   Raised when closures are found in kernels.

.. autoclass:: ClosureMutation

   Raised for closure variable mutation.

.. autoclass:: GlobalMutation

   Raised for global variable mutation.

.. autoclass:: StatementNotSupported

   Raised for unsupported statement types.

.. autoclass:: StarredArgsNotSupportedOnDevice

   Raised for ``*``/``**`` args in device loops.

.. autoclass:: DecoratorAfterHelionKernelDecorator

   Raised when decorators appear after ``@helion.kernel``.
```

## Grid and Execution Errors

```{eval-rst}
.. autoclass:: NoTensorArgs

   Raised for kernels with no tensor arguments.

```

## Compilation and Runtime Errors

```{eval-rst}
.. autoclass:: ErrorCompilingKernel

   Raised for compilation failures with error/warning counts.

.. autoclass:: TritonError

   Raised for errors in generated Triton programs.

.. autoclass:: InductorLoweringError

   Raised for Inductor lowering failures.

.. autoclass:: TorchOpTracingError

   Raised for Torch operation tracing errors.

.. autoclass:: InternalError

   Raised for internal compiler errors.
```

## Warning Classes

The `ignore_warnings` setting controls compiler warning classes. Backend maturity
warnings and hardware recommendations (such as selecting CuTe on B200/B300)
are once-per-process Python `UserWarning`s, controlled by Python's warning
filters instead.

Suppress any of the compiler warning classes below by including it in
`ignore_warnings`:

```{eval-rst}
.. autoclass:: TensorOperationInWrapper

   Warns when tensor operations occur outside ``hl.tile``/``hl.grid`` loops.

.. autoclass:: TensorOperationsInHostCall

   Specific variant for tensor operations in host calls.

.. autoclass:: WrongDevice

   Warns when operations return tensors on wrong device.

.. autoclass:: TiledKMatmulAccumulationWarning

   Warns when ``acc += lhs @ rhs`` pattern is used inside tiled device loops.

.. autoclass:: FastMathUnused

   Warns when a kernel uses operations (fp32 division, exp, on CuTe also
   reciprocal, rsqrt, erf, sqrt, log, log2, sin, cos and tanh, and on Triton
   sigmoid and max/min, ...)
   that the ``fast_math`` setting would lower to faster approximate forms, but
   the setting is off. Enable it with ``@helion.kernel(fast_math=True)`` or
   ``HELION_FAST_MATH=1`` when the kernel's consumers tolerate the approximations.

.. autoclass:: NestedTileUnderGridCollapse

   Warns when an ``hl.tile`` loop nested under a root ``hl.grid`` loop has
   independent iterations and collapses to a sequential in-kernel loop,
   leaving the launch grid sized only by the ``hl.grid`` iterations.  The
   decision is made after device IR lowering, so a loop whose blocks a
   backend promoted into the launch grid (CuTe's
   ``promote_partitioned_output_axis``) does not warn.  Not flagged when
   every enclosing ``hl.grid`` is a literal ``hl.grid(1)`` (a single
   program is the intent there), for loops with a loop-carried accumulator,
   or when the outermost device loop is a tile root.

```

### Warning Suppression

```python
# Suppress specific warnings
@helion.kernel(ignore_warnings=[helion.exc.TensorOperationInWrapper])
def my_kernel(x):
    y = x * 2  # This operation won't be fused, but warning suppressed
    for i in hl.grid(x.size(0)):
        pass


# Suppress all compiler warning classes by using BaseWarning
@helion.kernel(ignore_warnings=[helion.exc.BaseWarning])
def quiet_kernel(x):
    # This kernel will suppress Helion's compiler warning classes
    pass
```

## See Also

- {doc}`settings` - Configuring debug output and warning suppression
- {doc}`kernel` - Kernel execution and error contexts
