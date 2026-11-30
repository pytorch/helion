# Runtime Module

The `helion.runtime` module handles kernel execution and configuration management.

```{eval-rst}
.. currentmodule:: helion.runtime
```

## Key Classes

The runtime module provides the core execution infrastructure. For detailed documentation of individual classes, see:

- {doc}`config` - Configuration management
- {doc}`kernel` - Kernel execution
- {doc}`settings` - Compilation settings

## Utility Functions

```{eval-rst}
.. currentmodule:: helion.runtime

.. autofunction:: triton_wait_signal

.. autofunction:: get_num_sm

.. autofunction:: set_triton_allocator
```

## Exporting Metal kernels

A Metal kernel's launches can be captured as data, for another runtime to
run: `capture_metal_launches` runs the kernel's host code with a launcher
that records each launch's MSL source, grid, threadgroup and arguments,
without compiling or dispatching it.

```python
launches = helion.runtime.capture_metal_launches(kernel, args, config)
for launch in launches:
    print(launch.name, launch.grid, launch.threadgroup)
    print([(a.name, a.binding, a.written) for a in launch.arguments])
```

`MetalLaunch.to_mlx()` arranges a launch for MLX's `mx.fast.metal_kernel`:
the buffers the kernel reads become inputs and the ones it writes outputs,
torch's c10 headers are inlined into the header, runtime scalars are baked
in (but for a dynamic-shape kernel's sizes, below), and the grid counts
threads. MLX allocates fresh outputs, filled with one `init_value` that the
caller states: `None` when the kernel writes every element of its outputs,
else the value of the elements it leaves (`"captured"` takes it from the
outputs, refusing ones one value cannot reproduce, and launches that read
their sizes at run time, below).

```python
import mlx.core as mx

k = launch.to_mlx(init_value=None)  # the kernel writes all of its outputs
fn = mx.fast.metal_kernel(
    name=k.name,
    input_names=list(k.input_names),
    output_names=list(k.output_names),
    source=k.source,
    header=k.header,
)
```

A kernel compiled with dynamic shapes (`static_shapes=False`) runs one code
at every size, and so does its MLX kernel: it computes the sizes and strides
it would bake from MLX's `<input>_shape` arguments. `k.grid` and
`k.output_shapes` hold at the sizes captured; `k.runtime_sizes`
(`RuntimeSizes`) states the grid, the shape each input is bound with and
each output's shape as integer expressions of the sizes of the kernel's
arguments, with the guards those sizes must meet. `at()` checks the guards,
raising `ValueError` at sizes where Helion would run other code, and
evaluates the rest:

```python
grid, input_shapes, output_shapes = k.runtime_sizes.at({"x": (rows, 64)})
outputs = fn(
    # each input in the shape the source reads: a view of an argument
    # has the view's
    inputs=[a.reshape(s) for a, s in zip(arrays, input_shapes)],
    grid=grid,
    threadgroup=k.threadgroup,
    output_shapes=[list(s) for s in output_shapes],
    output_dtypes=[...],
)
```

The expressions and guards are tuples of strings and ints, which a runtime
evaluates with integer operations: an int, `("size", arg, d)` (dimension `d`
of the kernel's tensor argument `arg`), `("add" | "mul" | "max" | "min", a,
b, ...)` or `("floordiv" | "mod", a, b)` with Python's rounding, and guards
`("eq" | "ne" | "lt" | "le", a, b)`. A launch whose sizes cannot be read so
is refused; `dataclasses.replace(launch, sizes=None).to_mlx(...)` exports it
with the sizes captured baked in.

```{eval-rst}
.. currentmodule:: helion.runtime

.. autofunction:: capture_metal_launches

.. autoclass:: MetalLaunch
   :members:

.. autoclass:: MetalArgument

.. autoclass:: MLXKernel

.. autoclass:: RuntimeSizes
   :members:
```
