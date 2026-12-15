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
of the architecture the object holds code for (`export.arch`). The pairs
are those of tensors in separate memory that the kernel's code takes as
apart, where the kernel writes one of them (a tensor the host code allocates
counts as written, against every tensor in other memory): tensors the
kernel only reads may overlap, such as K and V views into one cache storage.
Where the kernel may write memory the export cannot place (a store through
a stack tensor's pointers, inline assembly not declared pure, an opaque op),
every pair the kernel's code takes as apart is checked, read-only ones
included.
The check compares declared spans (each tensor's sizes and strides from its
data pointer), so the tensors of a pair must not overlap within their
declared spans, even where the elements the kernel touches would not.
Where a tensor's declared span is larger than the memory behind it (a cache
a runtime grows on demand, whose views are declared at its full size),
another tensor may lie in that span: `assume_disjoint=[i, ...]` names such
arguments by position, and the export leaves the tensors in their memory out
of every pair (`export.assume_disjoint`, `tensor.assumed_disjoint`), keeping
their dtype, layout and alignment checks. The caller then guarantees that the
memory the kernel accesses through them overlaps no other tensor of a call:
the kernel's code takes them as apart from the tensors it writes, so a call
that breaks the guarantee gives wrong results, unchecked.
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

### A kernel with a runtime size

Given fake tensors whose sizes hold one symbol M, a tensor dimension,
`export_cute_kernel_to_c` exports a kernel defined with `static_shapes=False`
whose only size that varies from call to call is M, every other size fixed and
every stride fixed or an expression of M: one compiled launch per config, each
config serving ranges of M,
as for a kernel whose best tile depends on M. The fake tensors may be a
`torch.export` program's, or `symbolic_arguments` makes them from examples and
`dynamic_shapes` in the format `torch.export.export` takes, with M one
`torch.export.Dim`. A stride may be an expression of M: `symbolic_arguments`
keeps a dense example's layout over M (a contiguous `[H, M, D]` gets strides
`(M * D, D, 1)`), and a tensor the host code makes like it (`empty_like`) has
the same:

```python
from torch.export import Dim

from helion.experimental import cute_export

M = Dim("M", min=2, max=4096)
args = cute_export.symbolic_arguments((x, bias), ({0: M}, None))
export = cute_export.export_cute_kernel_to_c(
    kernel,
    args,
    [(2, 1023, small_tile_config), (1024, None, large_tile_config)],
    "build",
    "my_kernel",
)
```

M is one `Dim`, reused wherever M appears; its min must be given and be 2 or
more (Helion specializes sizes 0 and 1, which `Dim`'s default min, 0, takes
in), and an unset max is unbounded. A second `Dim`, a derived one such as
`2 * M`, and the hints `Dim.AUTO`, `Dim.STATIC` and `Dim.DYNAMIC` are refused.
The ranges ascend without gaps and cover the program's range of M; one `Config`
instead serves every M. Each config's host code is generated for every M at
once and runs on the symbolic arguments, so its launch's grid and integer
arguments come out as expressions of M, which a launch on real tensors at an M
of the range checks; a kernel whose code holds at the example's M alone is
refused. Each config's launch is compiled once, as `build/my_kernel_r<i>.o` and
`.h`, with the layouts of the tensors that hold M taken at run time.
`export.launches[i].grid` and `.integer_arguments` give the expressions as C on
`int64_t m` (calling the functions `cute_export.C_EXPRESSION_HELPERS` defines,
which a program that writes its own C includes), `export.tensors` the layouts
with M marked (`None` in `shape`, and in `stride` for a stride that is an
expression of M, whose `stride_c` gives each stride as C on `int64_t m` and
`stride_at(m)` its value; a call's strides must be those at its M),
`export.m` where M is read, and `export.ranges` and
`export.bounds` the M each launch serves: the program's, each range up to the
largest M for which, over every M of the range up to it, its own launch's
tensors stay within the index type's reach (at their strides at M), its grid
within CUDA's limits, every value its C computes (its integer arguments, its
strides of M, each subexpression and partial result) within int64 and no
divisor is 0 (bounded over the
interval by value-range analysis, conservatively: a range can stop short of
where its launches fit, never past it), the ranges stopping at the first that
falls short of its end. The
launches take tensors and integers alone, every integer an expression of M, so
a call passes tensors only (`export.scalars` is empty). `export.launch(*tensors)`
dispatches by M and runs the range's launch from Python with a C program's
checks.

```{eval-rst}
.. currentmodule:: helion.experimental.cute_export

.. autofunction:: symbolic_arguments

.. autodata:: C_EXPRESSION_HELPERS
```

### A checked C++ launcher

`export.write_c_launcher()`, a method of `CuteKernelExport`, writes the checks
and the call of an export (of fixed shapes or by ranges of M) as a header-only
C++ launcher, `<prefix>_launch.h`, and returns its path:

```python
path = export.write_c_launcher()
```

Its `<prefix>_launch` takes the call's tensors as
`helion_cute_tensor` (data pointer, dtype as a `HELION_CUTE_<DTYPE>` code,
numbered as `c10::ScalarType` is, rank, sizes and strides in elements),
checks each against the dtype, layout and pointer alignment the launch was
compiled for and the pairs that must not overlap, reads M and picks the
range's launch (an export by ranges of M), loads the kernel module once and
calls the entry point on the current CUDA device, which the program sets to
the GPU holding the call's tensors, one of the export's architecture. A
program adapts its own tensor type and calls it:

```cpp
#include "my_kernel_launch.h"

char error[256];
if (my_kernel_launch(tensors, 3, stream, error, sizeof(error)) != 0) {
  fprintf(stderr, "%s\n", error);
}
```

The launcher also takes the call's runtime scalars (`export.scalars`), after
`count`. It returns 0 when the launch was issued, `HELION_CUTE_BAD_ARGUMENT`,
`HELION_CUTE_OUT_OF_RANGE` or `HELION_CUTE_LOAD_FAILED` when it refused the
call, or the entry point's own nonzero status. The program includes the
header in one translation unit, before the export headers (it includes them
itself, to capture their module-load errors, and refuses to compile after
them), and links each launch's object and the runtime forwards. A launcher
written outside the export's directory needs that directory on the include
path, and the method replaces an existing file only if it is a launcher.
`CuteKernelExport.write_c_launcher` is documented with the class above.
