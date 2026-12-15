# Experimental APIs

APIs that are experimental, each with the stability terms its section
states.

## CuTe ahead-of-time C export

`helion.experimental.cute_export` is experimental and unstable: its names,
signatures and behavior, the files it writes and their C and C++
interfaces may change, and the module may go away, in any release, with no
deprecation period. `import helion` does not import it; import it from its
module.

A CuTe kernel can be compiled ahead of time into an object file with a plain
C entry point, so that a C or C++ program launches it with the CUDA runtime
alone: no Python, Helion or CuTe DSL at run time. `export_cute_kernel_to_c` runs
the kernel's host code with a launcher that records its launch instead of
making it, compiles the launch as Helion's launcher would compile it for
those arguments (without the TVM FFI bridge) and writes it with the CuTe
DSL's `export_to_c`:

```python
from helion.experimental import cute_export

export = cute_export.export_cute_kernel_to_c(
    kernel, args, config, "build", "my_kernel"
)
library = cute_export.build_cuda_runtime_forwards("build")
```

`args` are the kernel's arguments: tensors of the calls' dtypes, sizes and
strides (real or fake; their contents are not used: the host code runs on
zero-filled examples, to which it may apply views, operators ATen tags
`pointwise` or `reduction`, allocations like a tensor, copies, fills,
concatenation, `flip` and `repeat`, matrix products and metadata queries; any
other operator on them, such as indexing by a tensor or a copy to the host, is
refused; of any tensor, also those the host code makes, the export refuses the
reads it can name: a Python value such as `.item()` or `torch.equal`, an output
size ATen tags as computed from values such as `nonzero`'s, indexing by a mask
and any operator with a CUDA input and a CPU output or written operand, such as
a copy to the host. Beyond those, computing the launch
from the arguments' layouts alone is the host code's own responsibility: a read
by an operator without those tags, or with no operator, such as formatting a
tensor or a CPU tensor's `.tolist()`, is not seen)
and the other arguments' values. The kernel's host
code must make one launch. `build/my_kernel.o` and
`build/my_kernel.h` hold it; the header declares the entry point
`cute_dsl_my_kernel_wrapper(module, ..., grid_x, grid_y, grid_z, stream)`,
whose parameters `export.launches[0].parameters` lists. The program links
the object, the runtime forwards (one copy of `libhelion_cute_runtime.a`,
however many launches it holds; it is C++, so a C program links with
`-lstdc++`) and `-lcudart`.

`input_alignment` (16 by default) is the pointer alignment, in bytes, every
call guarantees for each tensor argument: one value for all, raised to each
tensor's element size, or one per argument (None: the element size). The
kernel is bound to zero-filled tensors of the arguments' layouts aligned to
exactly that, and its code relies on no more. The kernel is compiled for the
launch's tensor layouts, pointer alignments and grid: a call passes the
export's tensors (`export.tensors`) and then its runtime scalars
(`export.scalars`), and before each call the program checks every tensor
(dtype, sizes, the stride of every dimension of more than one element, and
the alignment of its data pointer, `export.launches[0].tensors`) and the
pairs of `export.disjoint_tensors` for overlap, and passes tensors on one GPU
of the architecture the object holds code for (`export.arch`).
`export.check(*args)` makes those checks (of the device, that the tensors
share one; which GPU is the program's to choose) and `export.launch(*args)`
runs a call from Python after them, on the device the export was compiled on.
The program also does what the kernel's host
code does around the launch: it allocates the outputs (aligned to 32 bytes,
as Helion's code generation assumes of the tensors the host code allocates)
and makes the views the launch takes. `export.launches[0].host_function` is
the host code the export generated and ran; a program that traces the host
code around the exported launch runs it with a launcher of its own
(`cute_export.LAUNCHER_PARAMETER`).

```{eval-rst}
.. currentmodule:: helion.experimental.cute_export

.. autofunction:: export_cute_kernel_to_c

.. autoclass:: CuteKernelExport
   :members:

.. autoclass:: CuteKernelLaunch
   :members:

.. autoclass:: CuteKernelTensor
   :members:

.. autoclass:: CuteKernelRange

.. autoclass:: CuteCTensor
   :members:

.. autoclass:: CuteCScalar

.. autoclass:: CuteCParameter

.. autofunction:: build_cuda_runtime_forwards

.. autodata:: LAUNCHER_PARAMETER
```
