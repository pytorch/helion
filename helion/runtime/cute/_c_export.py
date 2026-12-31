"""Ahead-of-time C export of CuTe kernels.

Helion's CuTe launcher compiles a launch when a call first makes it, so a
program that runs a Helion CuTe kernel needs Python, Helion and the CuTe DSL
at run time.  This module compiles a kernel's launch ahead of time instead
and writes it with the CuTe DSL's ``export_to_c``: an object file and a
header whose C entry point launches the kernel on a CUDA stream.  A C or C++
program links the object and one copy of the CUDA runtime forwards
(:func:`build_cuda_runtime_forwards`) and calls the entry point; nothing of
Python, Helion or the CuTe DSL runs at inference.

:func:`export_cute_kernel_to_c` binds a kernel to examples of its arguments,
generates its host code for the alignment and the argument facts the export
checks, and runs it with a launcher that records the launch instead of
making it (``_capture``); compiles the launch as Helion's launcher compiles
it (the same ``@cute.jit`` wrapper, the same compile options, the launch's
tensor layouts and pointer alignments) but without the TVM FFI bridge, which
the plain C entry point cannot take; verifies the SASS checks the kernel
declares; and exports it (``_export_c``).  The :class:`CuteKernelExport` it
returns names the files, the entry point and its parameters, and what every
call must match: each tensor's dtype, sizes, strides and pointer alignment,
and the pairs of tensors that must not overlap (of which the kernel writes
one: tensors it only reads may overlap; arguments the caller declares
disjoint are in no pair).  The kernel was compiled for
exactly these, so a call that does not match them must not launch: the
program checks them before each call (:meth:`CuteKernelExport.launch` runs a
call from Python with the same checks).

A launch qualifies when its arguments are all it needs: no workspace or
descriptor the launcher prepares on the host, no operand the launcher copies
to an aligned buffer, and no check the launcher makes of memory beyond the
launch's tensors.  Other launches are refused with ``NotImplementedError``.

This is the implementation of :mod:`helion.experimental.cute_export`, the
experimental API that exposes it; its names are not part of Helion's API.
"""

from __future__ import annotations

import ast
import contextlib
import dataclasses
from dataclasses import dataclass
from dataclasses import field
import functools
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import symtable
import tempfile
import threading
from typing import TYPE_CHECKING
from typing import Any
from typing import Literal
from typing import NoReturn
from typing import cast

import sympy
import torch
from torch._dynamo.source import TensorProperty
from torch._dynamo.source import TensorPropertySource
from torch._subclasses.fake_tensor import FakeTensor
from torch._subclasses.fake_tensor import unset_fake_temporarily
from torch.multiprocessing.reductions import StorageWeakRef
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_leaves
from torch.utils._pytree import tree_map_only

from ... import exc
from ..config import Config
from ._c_runtime_forwards import CUDA_RUNTIME_FORWARDS
from .arg_signature import TensorArgFact
from .arg_signature import pointer_alignment
from .arg_signature import scalar_cache_value
from .arg_signature import schema_bakes_layout
from .arg_signature import schema_pointer_alignment
from .launch_descriptor import STAGED_OPERAND_ALIGNMENT

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Sequence
    from collections.abc import Set as AbstractSet

    from torch._guards import Source
    from torch._ops import OpOverload

    from ..._compiler.compile_environment import RuntimeInputSpecialization
    from ..kernel import BoundKernel
    from ..kernel import Kernel

#: The keyword argument through which a host function that
#: ``BoundKernel.to_code`` generates for the CuTe backend takes its launcher:
#: ``launcher(kernel, grid, *args, block=..., cute_compile_options=...)``
#: makes each launch.  :func:`export_cute_kernel_to_c` passes a recording one; a
#: program that traces the host function
#: (:attr:`CuteKernelLaunch.host_function`) passes one of its own.
LAUNCHER_PARAMETER = "_launcher"

# The launcher's block when a launch names none (``default_cute_launcher``).
_DEFAULT_BLOCK = (256, 1, 1)
# The most pointer alignment, in bytes, a launch compiles for
# (``arg_signature.pointer_alignment``).
_MAX_ALIGNMENT = 16
_IDENTIFIER = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
# The launcher's own entries of a launch schema; a plan's entries
# (``wrapper_tensor``, ``wrapper_host_scalar``, ...) carry what the launcher
# prepares on the host, which a C program does not have.
_ARGUMENT_ENTRIES = frozenset({"tensor", "scalar", "scalar_constexpr"})
# The prefixes of the CUDA symbols an exported object calls, which
# ``CUDA_RUNTIME_FORWARDS`` defines.
_CUDA_SYMBOL_PREFIXES = ("_cuda", "_cu", "cuda_dialect_")


@dataclass(frozen=True, eq=False)
class CuteLaunch:
    """One CuTe launch a kernel's host code makes: the arguments of its call
    ``launcher(kernel, grid, *args, block=..., cute_compile_options=...)``
    (:data:`LAUNCHER_PARAMETER`), recorded instead of launched, and what the
    recording found of the launch's tensors (``_capture``); ``_export_c``
    compiles it ahead of time."""

    #: The ``@cute.kernel`` the launch runs.
    kernel: object
    #: The grid, three values.
    grid: tuple[object, object, object]
    #: The launch's arguments: tensors and scalars, in the kernel's order.
    args: tuple[object, ...]
    #: The thread block, three values.
    block: tuple[int, int, int]
    #: The launch's CuTe compile options, as the host code names them.
    compile_options: str | None
    #: Per argument, the most pointer alignment, in bytes, the export may
    #: compile for: None to take the alignment of the recorded tensor's
    #: pointer (up to 16 bytes, as Helion's launcher does).  Set where a
    #: tensor of the launch is a view of a kernel argument at an offset, whose
    #: alignment follows from the argument's and the offset's, not from the
    #: example's address.
    max_alignments: tuple[int | None, ...] = ()
    #: Per argument, the least pointer alignment, in bytes, a call must have
    #: whatever the launch compiles for: None for none.  Set for a tensor the
    #: host code allocates, which Helion's code generation takes as aligned
    #: to the allocator's granularity (``memory_ops.cute_tensor_base_is_aligned``).
    min_alignments: tuple[int | None, ...] = ()
    #: Pairs of argument positions whose tensors must not overlap: a tensor
    #: the host code allocates and every other tensor, and the tensors of
    #: arguments the binding found apart of which the kernel may write one
    #: (``_capture``, ``_written_storages``).
    disjoint: tuple[tuple[int, int], ...] = ()
    #: Positions of the launch's tensors in the memory of the arguments the
    #: caller declared disjoint (``export_cute_kernel_to_c``'s
    #: ``assume_disjoint``, ``_assume_disjoint``): in no pair of
    #: :attr:`disjoint`.
    assumed_disjoint: tuple[int, ...] = ()
    #: The host function whose run made the launch: the kernel's host code,
    #: which takes the kernel's arguments and the launcher
    #: (:data:`LAUNCHER_PARAMETER`).  A program that traces the host code
    #: around the exported launch runs it with a launcher of its own.
    entrypoint: Callable[..., object] | None = None


@dataclass(frozen=True)
class CuteCTensor:
    """A tensor argument of an exported launch: what a call passes for it."""

    #: The position of the tensor among the launch's arguments.
    index: int
    dtype: torch.dtype
    #: The sizes and strides the launch was compiled for.
    shape: tuple[int, ...]
    stride: tuple[int, ...]
    #: The alignment, in bytes, the compiled code assumes of the tensor's
    #: data pointer: a call's pointer must be a multiple of it.
    alignment: int
    #: Whether the entry point takes the tensor's sizes and strides after its
    #: pointer (``int64_t`` each, :attr:`wrapper_layout`), the layout Helion's
    #: wrapper reads at run time; else it takes the pointer alone and the
    #: layout is compiled in.
    runtime_layout: bool

    @property
    def wrapper_layout(self) -> tuple[tuple[int, ...], tuple[int, ...]]:
        """The sizes and strides of the CuTe tensor the entry point builds:
        the tensor's own, and a 0-d tensor's as a one-element rank-1 view."""
        if not self.shape:
            return (1,), (1,)
        return self.shape, self.stride

    @property
    def byte_span(self) -> int:
        """The bytes from the tensor's first element to one past its last: the
        memory a call's tensor at this layout covers (0 for an empty one)."""
        if 0 in self.shape:
            return 0
        last = sum(
            (size - 1) * stride
            for size, stride in zip(self.shape, self.stride, strict=True)
        )
        return (last + 1) * self.dtype.itemsize

    def matches(self, tensor: torch.Tensor) -> bool:
        """Whether ``tensor`` has the layout and pointer alignment the launch
        was compiled for: the dtype and the sizes, the stride of every
        dimension of more than one element (a dimension of one element moves
        no address, whatever its stride), and a data pointer that is a
        multiple of :attr:`alignment`."""
        return (
            tensor.dtype == self.dtype
            and tuple(tensor.shape) == self.shape
            and all(
                actual == expected
                for actual, expected, size in zip(
                    tensor.stride(), self.stride, self.shape, strict=True
                )
                if size != 1
            )
            and tensor.data_ptr() % self.alignment == 0
        )


@dataclass(frozen=True)
class CuteCScalar:
    """A scalar argument of an exported launch."""

    #: The position of the scalar among the launch's arguments.
    index: int
    kind: Literal["bool", "int", "float"]
    #: The value the launch was recorded with.
    value: bool | int | float
    #: Whether the value is compiled in (the kernel takes it as a
    #: ``cutlass.Constexpr``): every call has this value, and neither the
    #: call nor the entry point takes it.  Otherwise the entry point takes
    #: the call's value.
    constant: bool


@dataclass(frozen=True)
class CuteCParameter:
    """A parameter of an exported launch's C entry point."""

    #: Its name in the header.
    name: str
    #: Its C type in the header.
    c_type: str
    #: ``"module"``: the loaded kernel module (``<prefix>_Kernel_Module_t*``);
    #: ``"pointer"``, ``"size"`` and ``"stride"``: a tensor's data pointer
    #: and, for a :attr:`CuteCTensor.runtime_layout` tensor, its sizes and
    #: strides (:attr:`CuteCTensor.wrapper_layout`); ``"scalar"``: a runtime
    #: scalar; ``"grid"``: a grid value; ``"stream"``: the CUDA stream.
    role: Literal["module", "pointer", "size", "stride", "scalar", "grid", "stream"]
    #: The launch argument it carries (a pointer, size, stride or scalar).
    argument: int | None = None
    #: The dimension of a size or a stride, the axis of a grid value.
    dim: int | None = None


@dataclass(frozen=True)
class CuteKernelTensor:
    """A tensor a call of an exported kernel passes, the same in each of its
    launches."""

    #: The position of the tensor among the launch's arguments.
    index: int
    dtype: torch.dtype
    #: The sizes, None for the runtime size M.
    shape: tuple[int | None, ...]
    #: The strides, None for one that is an expression of M (a dense layout
    #: over a dimension that holds M: :attr:`stride_c`, :meth:`stride_at`).
    stride: tuple[int | None, ...]
    #: Whether the tensor is in the memory of an argument the caller declared
    #: disjoint (``export_cute_kernel_to_c``'s ``assume_disjoint``): it is in
    #: no pair that must not overlap, and the caller guarantees that the
    #: memory the kernel accesses through it overlaps no other tensor of a
    #: call.
    assumed_disjoint: bool = False
    #: Each stride as an integer expression of M's symbol, and as C on
    #: ``int64_t m`` (printed when the export runs), for a tensor with a stride
    #: of M (``_c_export_dynamic``); None when every stride is static.
    _stride: tuple[sympy.Expr, ...] | None = field(default=None, repr=False)
    _symbol: sympy.Symbol | None = field(default=None, repr=False)
    _stride_c: tuple[str, ...] | None = field(default=None, repr=False, compare=False)

    def at(self, m: int | None) -> tuple[int, ...]:
        """The sizes at M = ``m`` (None for an export of fixed shapes)."""
        return tuple(cast("int", m) if size is None else size for size in self.shape)

    def stride_at(self, m: int | None) -> tuple[int, ...]:
        """The strides at M = ``m`` (None for an export of fixed shapes)."""
        if self._stride is None:
            return cast("tuple[int, ...]", self.stride)
        return tuple(
            int(expr.xreplace({self._symbol: sympy.Integer(cast("int", m))}))
            for expr in self._stride
        )

    @property
    def stride_c(self) -> tuple[str, ...]:
        """Every dimension's stride as a C expression of ``int64_t m``, as
        :attr:`CuteKernelLaunch.grid` gives the grid: ``INT64_C(n)`` for a
        static one."""
        if self._stride_c is None:
            return tuple(f"INT64_C({stride})" for stride in self.stride)
        return self._stride_c


@dataclass(frozen=True)
class CuteKernelRange:
    """A range of M and the launch that serves it."""

    first: int
    #: The last M of the range, inclusive.
    last: int
    #: The position of the launch among :attr:`CuteKernelExport.launches`.
    launch: int


@dataclass(frozen=True, eq=False)
class CuteKernelLaunch:
    """One launch of an exported kernel, compiled ahead of time and written as
    C: the object file :attr:`object_path` and the header :attr:`header_path`,
    whose :attr:`entry_point` launches the kernel on a CUDA stream.

    A program includes the header, links the object and the CUDA runtime
    forwards (:func:`build_cuda_runtime_forwards`), loads the kernel module
    once (:attr:`module_load` on a :attr:`module_type`) and, after checking a
    call (:meth:`CuteKernelExport.check`), calls the entry point with the
    arguments :attr:`parameters` lists: the call's tensors (and the sizes and
    strides of a :attr:`CuteCTensor.runtime_layout` tensor), its runtime
    scalars, the :attr:`integer_arguments` and the :attr:`grid`, and a
    stream.  The entry point returns 0 when the launch was issued.

    The header loads the module through the macro
    ``CUTE_DSL_CUDA_ERROR_CHECK(err)``, which it defines only where it is
    not defined yet: a program that defines it before including the header
    sees the load's CUDA errors instead of their printout.
    """

    prefix: str
    object_path: Path
    header_path: Path
    #: ``cute_dsl_<prefix>_wrapper``, which returns an ``int32_t`` status.
    entry_point: str
    #: The kernel module's type, ``<prefix>_Kernel_Module_t``, and the
    #: functions that load it onto every device and unload it.
    module_type: str
    module_load: str
    module_unload: str
    #: The entry point's parameters, in order.
    parameters: tuple[CuteCParameter, ...]
    #: The launch's tensors as it was compiled: the layouts a call's tensors
    #: have (at the M the launch was compiled at, for an export by ranges of
    #: M), the pointer alignment each must have, and whether the entry point
    #: takes a tensor's layout at run time.
    tensors: tuple[CuteCTensor, ...]
    #: The launch's scalar arguments as it was recorded.
    scalars: tuple[CuteCScalar, ...]
    #: Pairs of launch argument positions whose tensors' memory
    #: (:attr:`CuteCTensor.byte_span` from the data pointer, the declared
    #: sizes and strides) must not overlap: the kernel writes one of them
    #: (a tensor the host code allocates counts as written) and reads or
    #: writes the other as a distinct tensor.  Two tensors the kernel only
    #: reads may overlap, and a tensor in the memory of an argument the
    #: caller declared disjoint is in no pair
    #: (:attr:`CuteKernelTensor.assumed_disjoint`).
    disjoint_tensors: tuple[tuple[int, int], ...]
    #: The grid the entry point is called with, as C expressions of
    #: ``int64_t m``: constants for an export of fixed shapes.  An
    #: expression may call ``helion_cute_floor_div``, ``helion_cute_max`` and
    #: ``helion_cute_min``, which :data:`C_EXPRESSION_HELPERS` defines.
    grid: tuple[str, str, str]
    #: The integer launch arguments a call computes from M: each a launch
    #: argument position and a C expression of ``int64_t m`` (as
    #: :attr:`grid`'s).  Empty for an export of fixed shapes, whose scalars a
    #: call passes.
    integer_arguments: tuple[tuple[int, str], ...]
    block: tuple[int, int, int]
    #: The compile options the launch was compiled under.
    compile_options: str
    #: The GPU architecture the object holds code for (``sm_90a``, ...), and
    #: the SM count the launch was compiled with: a kernel that sizes its
    #: work to the GPU's SMs (a persistent one) assumes that many.
    arch: str
    num_sm: int | None
    #: The number of the launch's arguments.
    num_args: int
    #: The device the launch was compiled on, which a launch from Python
    #: runs on.
    device: torch.device
    #: The host function ``BoundKernel.to_code`` generated for the launch's
    #: config: it takes the kernel's arguments and the launcher
    #: (:data:`LAUNCHER_PARAMETER`).  A program that traces the host code
    #: around the exported launch runs it with a launcher of its own.
    host_function: Callable[..., object] | None
    _compiled: object = field(repr=False)
    _grid: tuple[sympy.Expr, sympy.Expr, sympy.Expr] = field(repr=False)
    _integer_arguments: tuple[tuple[int, sympy.Expr], ...] = field(
        default=(), repr=False
    )
    _symbol: sympy.Symbol | None = field(default=None, repr=False)
    _launch_lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def grid_at(self, m: int | None = None) -> tuple[int, int, int]:
        """The grid at M = ``m`` (None for an export of fixed shapes)."""
        return cast(
            "tuple[int, int, int]",
            tuple(self._evaluate(value, m) for value in self._grid),
        )

    def integer_arguments_at(self, m: int | None = None) -> dict[int, int]:
        """The integer arguments a call computes, at M = ``m``, by position."""
        return {
            index: self._evaluate(value, m) for index, value in self._integer_arguments
        }

    def _evaluate(self, value: sympy.Expr, m: int | None) -> int:
        if self._symbol is not None:
            value = value.xreplace({self._symbol: sympy.Integer(cast("int", m))})
        return int(value)

    def _check(self, args: Sequence[object], tensors: Sequence[CuteCTensor]) -> None:
        """Raise ``ValueError`` unless ``args``, a call's launch arguments in
        the launch's order, are ones the launch was compiled for, its tensors
        at the layouts ``tensors`` (:attr:`tensors`, or theirs at the call's
        M): the checks a program makes before it calls the entry point."""
        if len(args) != self.num_args:
            raise ValueError(
                f"{self.prefix} takes {self.num_args} launch arguments, got {len(args)}"
            )
        for fact in tensors:
            tensor = args[fact.index]
            if not isinstance(tensor, torch.Tensor) or not fact.matches(tensor):
                raise ValueError(
                    f"{self.prefix}: argument {fact.index} does not have the "
                    "layout or alignment the launch was compiled for"
                )
            if tensor.is_neg() or tensor.is_conj():
                # The launch passes the data pointer, which holds the values
                # before the lazy negation or conjugation.
                raise ValueError(
                    f"{self.prefix}: argument {fact.index} is a lazily negated "
                    "or conjugated view; pass tensor.resolve_neg() or "
                    "tensor.resolve_conj()"
                )
        if len({cast("torch.Tensor", args[f.index]).device for f in tensors}) > 1:
            raise ValueError(f"{self.prefix}: a call's tensors are on one device")
        for scalar in self.scalars:
            value = args[scalar.index]
            if type(value) is not type(scalar.value):
                raise ValueError(
                    f"{self.prefix}: argument {scalar.index} is not a {scalar.kind}"
                )
            if scalar.constant and scalar_cache_value(
                scalar.kind, value
            ) != scalar_cache_value(scalar.kind, scalar.value):
                raise ValueError(
                    f"{self.prefix}: argument {scalar.index} is compiled in as "
                    f"{scalar.value!r}, got {value!r}"
                )
            if scalar.kind == "int" and not -(2**63) <= cast("int", value) < 2**63:
                # The entry point takes a runtime int as an ``int64_t``.
                raise ValueError(
                    f"{self.prefix}: argument {scalar.index} is {value}, which "
                    "does not fit in int64"
                )
        spans = {fact.index: fact.byte_span for fact in tensors}
        for first, second in self.disjoint_tensors:
            a, b = (cast("torch.Tensor", args[i]) for i in (first, second))
            if (
                spans[first]
                and spans[second]
                and a.data_ptr() < b.data_ptr() + spans[second]
                and b.data_ptr() < a.data_ptr() + spans[first]
            ):
                raise ValueError(
                    f"{self.prefix}: arguments {first} and {second} overlap; the "
                    "kernel reads and writes them as distinct tensors"
                )

    def _run(
        self,
        args: Sequence[object],
        grid: tuple[int, int, int],
        tensors: Sequence[CuteCTensor],
    ) -> None:
        """Run the compiled launch from Python on the current CUDA stream,
        after the checks of :meth:`_check`: the call a program makes of the
        entry point, without the C.  The tensors must be on :attr:`device`
        (a C program loads the module onto every device)."""
        from ..._compiler.cute.dtypes import cutlass_pointer_dtype
        from .launcher import _cute_current_stream
        from .launcher import _ensure_cuda_context
        from .launcher import _get_cute_launcher_imports

        self._check(args, tensors)
        if any(
            cast("torch.Tensor", args[fact.index]).device != self.device
            for fact in tensors
        ):
            raise ValueError(
                f"{self.prefix} launches from Python on the device it was "
                f"compiled on, {self.device}"
            )
        gmem, make_ptr, _ = _get_cute_launcher_imports()
        facts = {fact.index: fact for fact in tensors}
        values: list[object] = []
        for parameter in self.parameters:
            if parameter.role == "pointer":
                fact = facts[cast("int", parameter.argument)]
                tensor = cast("torch.Tensor", args[fact.index])
                values.append(
                    cast("Any", make_ptr)(
                        cutlass_pointer_dtype(fact.dtype),
                        tensor.data_ptr(),
                        gmem,
                        assumed_align=fact.alignment,
                    )
                )
            elif parameter.role in ("size", "stride"):
                fact = facts[cast("int", parameter.argument)]
                sizes, strides = fact.wrapper_layout
                layout = sizes if parameter.role == "size" else strides
                values.append(layout[cast("int", parameter.dim)])
            elif parameter.role == "scalar":
                values.append(args[cast("int", parameter.argument)])
            elif parameter.role == "grid":
                values.append(grid[cast("int", parameter.dim)])
        with torch.cuda.device(self.device):
            _ensure_cuda_context()
            # (One at a time, as in ``CompiledCuteLauncher.__call__``.)
            with self._launch_lock:
                cast("Any", self._compiled)(*values, _cute_current_stream())


@dataclass(frozen=True, eq=False)
class CuteKernelExport:
    """A kernel exported ahead of time as C (:func:`export_cute_kernel_to_c`): one
    compiled launch per config (:attr:`launches`).

    A call passes the export's tensors (:attr:`tensors`, in that order) and
    then its runtime scalars (:attr:`scalars`, in that order).  An export of
    fixed shapes (:attr:`m` None) has one launch, which serves every call.
    For an export by ranges of a runtime size M, a program reads M from the
    tensor and dimension :attr:`m` names, picks the range that holds it
    (:meth:`range_of`; none outside :attr:`bounds`), and calls that range's
    launch with its grid and integer arguments at M.  Either way it first
    checks the call (:meth:`check`), and :meth:`launch` runs a call from
    Python with the same checks.
    """

    prefix: str
    #: The tensors a call passes, in that order.
    tensors: tuple[CuteKernelTensor, ...]
    #: The runtime scalars a call passes after its tensors, in that order;
    #: none for an export by ranges of M, whose integers are expressions of
    #: M.  A scalar the kernel compiles in (a ``cutlass.Constexpr``) is not
    #: passed: every call has the value it was recorded with.
    scalars: tuple[CuteCScalar, ...]
    #: Where M is: the position of its tensor among :attr:`tensors`, and the
    #: dimension.  None for an export of fixed shapes.
    m: tuple[int, int] | None
    #: The smallest and largest M the export serves; None for fixed shapes.
    bounds: tuple[int, int] | None
    #: The ranges of M and the launch of each; none for fixed shapes.
    ranges: tuple[CuteKernelRange, ...]
    launches: tuple[CuteKernelLaunch, ...]
    #: The number of each launch's arguments.
    num_args: int
    #: The positions of the kernel's arguments the caller declared disjoint
    #: (``export_cute_kernel_to_c``'s ``assume_disjoint``), ascending: the
    #: tensors in their memory are in no pair that must not overlap
    #: (:attr:`CuteKernelTensor.assumed_disjoint`).
    assume_disjoint: tuple[int, ...] = ()

    @property
    def arch(self) -> str:
        """The GPU architecture the launches hold code for: a call's tensors
        are on one GPU of it."""
        return self.launches[0].arch

    @property
    def disjoint_tensors(self) -> tuple[tuple[int, int], ...]:
        """The pairs of launch argument positions whose tensors must not
        overlap, in any launch (:attr:`CuteKernelLaunch.disjoint_tensors`)."""
        return tuple(
            dict.fromkeys(
                pair for launch in self.launches for pair in launch.disjoint_tensors
            )
        )

    def range_of(self, m: int) -> CuteKernelRange:
        """The range that serves M = ``m``; ValueError outside every range."""
        if self.m is None:
            raise ValueError(f"{self.prefix} is an export of fixed shapes")
        for served in self.ranges:
            if served.first <= m <= served.last:
                return served
        bounds = cast("tuple[int, int]", self.bounds)
        raise ValueError(
            f"{self.prefix}: M={m} is outside the exported range "
            f"[{bounds[0]}, {bounds[1]}]"
        )

    def check(self, *args: object) -> None:
        """Raise ``ValueError`` unless ``args``, a call's tensors and runtime
        scalars, are ones the export serves: every tensor's dtype, sizes (at
        the call's M), the stride of every dimension of more than one element
        (another stride moves no address) and pointer alignment, every
        scalar's type, the tensor pairs that must not overlap, and that the
        tensors share one device.  The device is the caller's to choose: a
        GPU of :attr:`arch` (:meth:`launch` runs on the compile device)."""
        launch, launch_args, _, tensors = self._prepare(args)
        launch._check(launch_args, tensors)

    def launch(self, *args: object) -> None:
        """Run a call (``args`` as :meth:`check` takes them) from Python on the
        current CUDA stream, after the checks of :meth:`check`: the call a
        program makes of the entry point, without the C.  The tensors must be
        on the device the export was compiled on."""
        launch, launch_args, grid, tensors = self._prepare(args)
        launch._run(launch_args, grid, tensors)

    def write_c_launcher(self, path: str | os.PathLike[str] | None = None) -> Path:
        """Write the export's checked C++ launcher to ``path``, by default
        ``<prefix>_launch.h`` beside the export's headers, and return the
        path.  An existing file there is replaced only if it is a launcher.

        The header-only launcher's ``<prefix>_launch(tensors, count,
        <scalars>, stream, error, error_size)`` takes the call's tensors as
        ``helion_cute_tensor`` in the export's order (:attr:`tensors`) and,
        after ``count``, its runtime scalars (:attr:`scalars`) as the entry
        point takes them: none for an export by ranges of M, which computes
        its integers from M.  It checks each tensor against the dtype, layout
        (its sizes and strides at the call's M) and pointer alignment the
        launch was compiled for and the pairs that must not overlap, picks
        the range's launch by M, loads the kernel module once and calls the
        entry point on the current CUDA device.  A
        program includes it in one translation unit, before the export
        headers, and links each launch's object and the CUDA runtime forwards
        (:func:`build_cuda_runtime_forwards`)."""
        from ._c_launcher import write_c_launcher

        return write_c_launcher(self, path)

    def _prepare(
        self, args: Sequence[object]
    ) -> tuple[
        CuteKernelLaunch, list[object], tuple[int, int, int], tuple[CuteCTensor, ...]
    ]:
        """The launch that serves the call ``args``, its launch arguments, its
        grid, and its tensors' layouts at the call's M."""
        count = len(self.tensors)
        if len(args) != count + len(self.scalars):
            raise ValueError(
                f"{self.prefix} takes {count} tensors and {len(self.scalars)} "
                f"scalars, got {len(args)} arguments"
            )
        for position, tensor in enumerate(args[:count]):
            if not isinstance(tensor, torch.Tensor):
                raise ValueError(f"{self.prefix}: argument {position} is not a tensor")
        m: int | None = None
        launch = self.launches[0]
        if self.m is not None:
            holder, dim = self.m
            tensor = cast("torch.Tensor", args[holder])
            if tensor.dim() != len(self.tensors[holder].shape):
                raise ValueError(
                    f"{self.prefix}: tensor {holder} does not have the rank the "
                    "launch was compiled for"
                )
            m = int(tensor.shape[dim])
            launch = self.launches[self.range_of(m).launch]
        launch_args: list[object] = [None] * self.num_args
        for fact, value in zip(self.tensors, args[:count], strict=True):
            launch_args[fact.index] = value
        for scalar, value in zip(self.scalars, args[count:], strict=True):
            launch_args[scalar.index] = value
        for scalar in launch.scalars:
            if scalar.constant:
                launch_args[scalar.index] = scalar.value
        for index, value in launch.integer_arguments_at(m).items():
            launch_args[index] = value
        tensors = launch.tensors
        if m is not None:
            compiled = {fact.index: fact for fact in launch.tensors}
            tensors = tuple(
                dataclasses.replace(
                    compiled[fact.index], shape=fact.at(m), stride=fact.stride_at(m)
                )
                for fact in self.tensors
            )
        return launch, launch_args, launch.grid_at(m), tensors


def _xyz(values: object, what: str) -> tuple[object, object, object]:
    """``values`` padded to three with ones, as the launcher pads a grid or a
    block."""
    if not isinstance(values, (tuple, list)) or not 1 <= len(values) <= 3:
        raise ValueError(f"Invalid CuTe launch {what}: {values!r}")
    return cast(
        "tuple[object, object, object]",
        (*values, *(1 for _ in range(3 - len(values)))),
    )


# The operators host code may apply to the arguments, besides views and the
# operators tagged pointwise or reduction (``_reads_values``): allocations
# like a tensor, copies, fills, concatenation, matrix products and metadata.
# Each computes values from values, or none, at positions its operands'
# layouts give.
_HOST_ARGUMENT_OPS = frozenset(
    {
        "aten::empty_like",
        "aten::zeros_like",
        "aten::ones_like",
        "aten::full_like",
        "aten::new_empty",
        "aten::new_empty_strided",
        "aten::new_zeros",
        "aten::new_ones",
        "aten::new_full",
        "aten::clone",
        "aten::_to_copy",
        "aten::copy_",
        "aten::_unsafe_view",
        "aten::fill",
        "aten::fill_",
        "aten::zero_",
        "aten::cat",
        "aten::stack",
        "aten::flip",
        "aten::repeat",
        "aten::mm",
        "aten::bmm",
        "aten::addmm",
        "aten::baddbmm",
        "aten::sym_size",
        "aten::sym_stride",
        "aten::sym_numel",
        "aten::sym_storage_offset",
        "aten::size",
        "aten::stride",
        "aten::dim",
        "aten::numel",
        "aten::storage_offset",
        "aten::is_contiguous",
    }
)


def _on(values: object, device_type: str) -> bool:
    return any(
        isinstance(t, torch.Tensor) and t.device.type == device_type
        for t in tree_leaves(values)
    )


def _writes_host(
    func: OpOverload, args: tuple[object, ...], kwargs: dict[str, object] | None
) -> bool:
    """Whether ``func``, before it runs, has a CUDA tensor among its inputs
    and a CPU tensor among the operands its schema says it writes (``copy_``
    into a CPU tensor, ``out=``, ``_foreach_copy_``): it could put CUDA data
    where the host reads it with no operator."""
    if not _on((args, kwargs), "cuda"):
        return False
    for position, argument in enumerate(func._schema.arguments):
        if argument.alias_info is None or not argument.alias_info.is_write:
            continue
        if not argument.kwarg_only and position < len(args):
            value = args[position]
        else:
            value = (kwargs or {}).get(argument.name)
        if _on(value, "cpu"):
            return True
    return False


def _copies_to_host(args: object, result: object) -> bool:
    """Whether an operator on ``args`` that returned ``result`` had a CUDA
    tensor among its inputs and returned a CPU tensor (``.tolist()``,
    ``.cpu()``, ``aten::copy``), checked after it runs: what it returns may
    hold CUDA data the host reads with no operator."""
    return _on(args, "cuda") and _on(result, "cpu")


def _reads_scalars(func: OpOverload, args: tuple[object, ...]) -> bool:
    """Whether ``func`` on ``args`` gives host code values of any tensor in a
    way the export can name before it runs: as a Python value (``.item()``,
    ``bool(tensor)``, ``torch.equal``), or as an output size ATen tags as
    such (``nonzero``) or the count of a mask's true values (indexing by a
    mask); ``_writes_host`` and ``_copies_to_host`` name operators that
    could copy CUDA data to the host.  Host code must not compute
    from values even of tensors it makes itself, which could be random or
    uninitialized: the export would fix the layout one recording drew.  Other
    reads of such tensors, by an operator without those tags or with no
    operator (formatting, a CPU tensor's ``.tolist()``), are not seen."""
    name = func._schema.name
    if name == "aten::index":
        # Every overload: integer indices give the output their own sizes; a
        # mask, the count of its true values.
        return any(
            isinstance(t, torch.Tensor) and t.dtype in (torch.bool, torch.uint8)
            for t in tree_leaves(args[1:2])
        )
    return (
        name == "aten::is_nonzero"
        or torch.Tag.data_dependent_output in func.tags
        or torch.Tag.dynamic_output_shape in func.tags
    )


def _reads_values(func: OpOverload) -> bool:
    """Whether ``func``, on an argument's data, could give host code that
    data's values: every operator but views, those ATen tags pointwise or
    reduction, and those of ``_HOST_ARGUMENT_OPS``.  So indexing by a tensor,
    whose positions could be out of bounds on the examples.
    (``_reads_scalars`` refuses the reads of any tensor's values.)"""
    return not (
        func.is_view
        or torch.Tag.pointwise in func.tags
        or torch.Tag.reduction in func.tags
        or func._schema.name in _HOST_ARGUMENT_OPS
    )


def _refuse_read(func: OpOverload) -> NoReturn:
    raise NotImplementedError(
        f"export_cute_kernel_to_c cannot export host code that reads a "
        f"tensor's values ({func._schema.name}): it runs the host code "
        "on zero-filled examples of the arguments, to which it may "
        "apply views, operators ATen tags pointwise or reduction, "
        "allocations like a tensor, copies, fills, concatenation, flip "
        "and repeat, matrix products and metadata queries, and it may "
        "read no tensor's values as a Python value or an output size, "
        "nor apply an operator with a CUDA input and a CPU output or "
        "written operand"
    )


class _Allocations(TorchDispatchMode):
    """The storages the operators that run under it allocate: those of the
    tensors each returns that are not views and are in none of its inputs'
    storages.  Refused: an operator on data of the arguments, ``derived``
    (their storages, and those of what operators make of them), that gives
    host code the data's values (``_reads_values``); one that gives it any
    tensor's values as a Python value or an output size (``_reads_scalars``);
    and one with a CUDA input and a CPU output or written operand, which
    could copy CUDA data to the host (``_writes_host`` before it runs, for a
    written operand; ``_copies_to_host`` after, for an output).  The export
    runs the host code on zero-filled examples, so a layout or a launch value
    computed from values would be the examples'.  (Formatting a tensor,
    ``str`` or ``repr``, reads it with dispatch modes off, unseen.)"""

    def __init__(self, derived: AbstractSet[StorageWeakRef] = frozenset()) -> None:
        super().__init__()
        self.storages: set[StorageWeakRef] = set()
        self.derived: set[StorageWeakRef] = set(derived)

    def __torch_dispatch__(
        self,
        func: OpOverload,
        types: object,
        args: tuple[object, ...] = (),
        kwargs: dict[str, object] | None = None,
    ) -> object:
        inputs = {
            StorageWeakRef(t.untyped_storage())
            for t in tree_leaves((args, kwargs))
            if isinstance(t, torch.Tensor)
        }
        derived = not inputs.isdisjoint(self.derived)
        if (
            _reads_scalars(func, args)
            or _writes_host(func, args, kwargs)
            or (derived and _reads_values(func))
        ):
            _refuse_read(func)
        result = func(*args, **(kwargs or {}))
        if _copies_to_host((args, kwargs), result):
            _refuse_read(func)
        if derived:
            self.derived.update(
                StorageWeakRef(value.untyped_storage())
                for value in tree_leaves(result)
                if isinstance(value, torch.Tensor)
            )
        if not func.is_view:
            for value in tree_leaves(result):
                if isinstance(value, torch.Tensor):
                    storage = StorageWeakRef(value.untyped_storage())
                    if storage not in inputs:
                        self.storages.add(storage)
        return result


def _record_launches(
    entrypoint: Callable[..., object],
    args: Sequence[object],
    held: AbstractSet[StorageWeakRef] = frozenset(),
) -> list[CuteLaunch]:
    """The CuTe launches ``entrypoint``, a CuTe host function that
    ``BoundKernel.to_code`` generated, makes on ``args``, recorded instead of
    launched: it runs as it would (allocating its outputs) with a launcher
    that records each launch (:data:`LAUNCHER_PARAMETER`).  On real tensors
    each launch carries what its tensors' storage says against ``args``, the
    allocations of the run and the storages of the tensors the host code
    can read besides its arguments, ``held`` (``_argument_facts``); on fake
    ones the launches hold fake tensors and symbolic sizes."""
    launches: list[CuteLaunch] = []

    def record(
        kernel: object, grid: object, *launch_args: object, **kwargs: object
    ) -> None:
        block = kwargs.pop("block", _DEFAULT_BLOCK)
        options = kwargs.pop("cute_compile_options", None)
        if kwargs:
            raise exc.BackendUnsupported("cute", f"launcher kwargs: {sorted(kwargs)}")
        if options is not None and not isinstance(options, str):
            raise ValueError(f"Invalid CuTe compile options: {options!r}")
        launches.append(
            CuteLaunch(
                kernel,
                _xyz(grid, "grid"),
                tuple(launch_args),
                cast(
                    "tuple[int, int, int]",
                    tuple(int(cast("int", value)) for value in _xyz(block, "block")),
                ),
                options,
                entrypoint=entrypoint,
            )
        )

    fake = any(isinstance(arg, FakeTensor) for arg in tree_leaves(args))
    allocations = _Allocations(
        frozenset(
            StorageWeakRef(arg.untyped_storage())
            for arg in tree_leaves(args)
            if isinstance(arg, torch.Tensor) and not isinstance(arg, FakeTensor)
        )
    )
    with torch.no_grad(), contextlib.nullcontext() if fake else allocations:
        entrypoint(*args, **{LAUNCHER_PARAMETER: record})
    if fake:
        return launches
    return [
        _argument_facts(launch, args, allocations.storages, held) for launch in launches
    ]


def _strided_example(
    dtype: torch.dtype,
    shape: tuple[int, ...],
    stride: tuple[int, ...],
    device: torch.device,
    alignment: int,
) -> torch.Tensor:
    """A zero-filled tensor of ``dtype``, ``shape`` and ``stride`` on
    ``device`` whose data pointer is aligned to ``alignment`` bytes and to no
    more (up to 16): the example a launch is compiled for when its calls
    guarantee no more than that.  Its values are defined so that host code
    that indexes by them (a gather by an index argument) stays in bounds;
    they are no call's, and the export reads none of them."""
    extent = (
        0
        if 0 in shape
        else 1 + sum((size - 1) * s for size, s in zip(shape, stride, strict=True))
    )
    # The caching allocator aligns every block to more than 16 bytes, so an
    # offset of ``alignment`` bytes leaves the pointer aligned to exactly
    # that much (to 16 bytes and more for 16).
    offset = (alignment % _MAX_ALIGNMENT) // dtype.itemsize
    base = torch.zeros(offset + extent, dtype=dtype, device=device)
    return base.as_strided(shape, stride, offset)


def _example(tensor: torch.Tensor, alignment: int) -> torch.Tensor:
    """:func:`_strided_example` of ``tensor``'s dtype, layout and device."""
    return _strided_example(
        tensor.dtype,
        tuple(int(size) for size in tensor.shape),
        tuple(int(s) for s in tensor.stride()),
        tensor.device,
        alignment,
    )


def _leaf_alignment(tensor: torch.Tensor, alignment: int | None) -> int:
    """The alignment stated for ``tensor`` (None: its element size), checked
    to be a power of two multiple of its element size, at most 16."""
    itemsize = tensor.dtype.itemsize
    if alignment is None:
        alignment = itemsize
    if alignment <= 0 or alignment & (alignment - 1) or alignment % itemsize:
        raise ValueError(
            f"input_alignment {alignment} of a {tensor.dtype} tensor is not a "
            "power of two multiple of its element size"
        )
    return min(alignment, _MAX_ALIGNMENT)


def _input_alignments(
    args: Sequence[object], input_alignment: int | Sequence[int | None]
) -> list[int | None]:
    """The alignment ``input_alignment`` states for each argument, one value
    for every argument (a power of two, raised to each tensor's element size)
    or one each (None: the element size); for a container argument, the
    alignment of each of its tensors."""
    if isinstance(input_alignment, int):
        if input_alignment <= 0 or input_alignment & (input_alignment - 1):
            raise ValueError(f"input_alignment {input_alignment} is not a power of two")
        return [input_alignment] * len(args)
    alignments = list(input_alignment)
    if len(alignments) != len(args):
        raise ValueError(
            f"input_alignment names {len(alignments)} alignments for "
            f"{len(args)} arguments"
        )
    return alignments


def _examples(
    args: Sequence[object], input_alignment: int | Sequence[int | None]
) -> tuple[object, ...]:
    """``args`` with each tensor, in a container too, replaced by its
    :func:`_example` at the alignment ``input_alignment`` states for it."""
    broadcast = isinstance(input_alignment, int)

    def example(alignment: int | None) -> Callable[[torch.Tensor], torch.Tensor]:
        def make(tensor: torch.Tensor) -> torch.Tensor:
            stated = (
                max(cast("int", alignment), tensor.dtype.itemsize)
                if broadcast
                else alignment
            )
            return _example(tensor, _leaf_alignment(tensor, stated))

        return make

    return tuple(
        tree_map_only(torch.Tensor, example(alignment), arg)
        for arg, alignment in zip(
            args, _input_alignments(args, input_alignment), strict=True
        )
    )


def export_cute_kernel_to_c(
    kernel: Kernel[object],
    args: Sequence[object],
    configs: Config | Sequence[tuple[int, int | None, Config]] | None,
    directory: str | os.PathLike[str],
    prefix: str,
    *,
    input_alignment: int | Sequence[int | None] = 16,
    assume_disjoint: Sequence[int] = (),
) -> CuteKernelExport:
    """Export ``kernel``, a CuTe kernel, ahead of time as C: compile the launch
    its host code makes on calls like ``args`` and write it into
    ``directory`` as ``<prefix>.o`` and ``<prefix>.h``, whose entry point
    ``cute_dsl_<prefix>_wrapper`` launches it.  ``prefix`` is a C identifier
    unique among the launches one program links: every external symbol of
    the object carries it.

    ``args`` are the kernel's arguments: tensors, real or fake, of the calls'
    dtypes, sizes and strides, and the other arguments' values.  The
    tensors' contents are not used: the host code runs on zero-filled
    examples.  To the arguments, the host code may apply views, operators
    ATen tags pointwise or reduction, allocations like a tensor, copies,
    fills, concatenation, ``flip`` and ``repeat``, matrix products and
    metadata queries; any other operator on them is refused, since it could
    read their values (indexing by a tensor, ``.tolist()`` or another copy to
    the host).  Of any tensor, also those the host code makes, the export
    refuses the reads it can name: a Python value (``.item()``, ``bool``,
    ``torch.equal``), an output size ATen tags as computed from values
    (``nonzero``), indexing by a mask, and any operator with a CUDA input
    and a CPU output or written operand (``.tolist()`` of a CUDA tensor, a
    copy to the host).  Beyond those, computing the launch from the
    arguments' layouts alone is the host code's own responsibility: a read
    by an operator without those tags, or with no operator (formatting a
    tensor, a CPU tensor's ``.tolist()``), is not seen.  ``configs`` is the
    config to compile (None: the one ``BoundKernel.to_code`` picks).

    Given fake tensors whose sizes hold one symbol M, a tensor dimension (a
    ``torch.export`` program's, or :func:`symbolic_arguments`'s from
    ``torch.export.Dim``), the export is by ranges of M,
    of a kernel defined with ``static_shapes=False`` whose every other size
    is fixed, and every stride fixed or an expression of M (a dense layout
    over a dimension that holds M): one launch per config, ``<prefix>_r<i>`` for
    the ``i``-th distinct one, each serving the ranges of M ``configs``
    gives it, ``[(first, last, config), ...]`` ascending without gaps from
    the program's smallest M to its largest (``last`` None: on without
    end), or one config for every M.  Each config's host code is generated
    for every M at once; its grid and integer launch arguments must be
    functions of M, which the export computes in C, and its other
    arguments tensors, passed directly (not in containers).  A binding whose
    code rests on a fact of M that changes within the M served is refused,
    and so is a launch tensor at an offset into an argument (see
    :class:`CuteKernelExport` for what a call passes and
    :attr:`CuteKernelExport.bounds` for the M served).

    ``input_alignment`` is the pointer alignment, in bytes, every call
    guarantees for each tensor argument: one value for all, raised to each
    tensor's element size, or one per argument, for each tensor of a
    container argument (None: the element size).  The kernel is bound to
    zero-filled tensors of the arguments' layouts, aligned to exactly that
    (at most 16 bytes), on the arguments' CUDA device, so the launch assumes
    no more.  It is compiled for that device's architecture as Helion's
    launcher would compile it, without the TVM FFI bridge (the DSL's
    ``CUTE_DSL_ENABLE_TVM_FFI`` environment variable, which turns it on
    whatever the options say, must be unset).

    ``assume_disjoint`` names tensor arguments, by position among the
    kernel's (normalized) arguments, whose memory the caller guarantees
    disjoint: in every call, the memory the kernel accesses through each of
    them overlaps no other tensor of the call (another argument, or a tensor
    the host code allocates, which the program passes).  Their declared spans
    may overlap other tensors: a runtime may declare a view larger than the
    memory behind it (a cache it grows on demand), and another tensor may
    then lie in the view's span past that memory.  The launches leave the
    tensors in their memory out of every pair that must not overlap
    (:attr:`CuteKernelTensor.assumed_disjoint`,
    :attr:`CuteKernelExport.assume_disjoint`); their dtype, layout and
    alignment checks stay.  The kernel is bound to them apart from every
    other argument, as to any argument, so its code may take them as apart
    from a tensor it writes: a call that breaks the guarantee gives wrong
    results, and nothing checks it.  A position that is not a tensor
    argument's is refused with ``ValueError``.

    The kernel's host code is generated and runs as it would, allocating its
    outputs, with a launcher that records its launch instead of making it
    (:data:`LAUNCHER_PARAMETER`).  It must make one launch: a kernel whose
    host code makes several is refused.  The code is generated for calls
    whose tensors are aligned as stated
    (``CompileEnvironment.limit_input_alignment``): it relies on no pointer
    residue beyond what the export checks.  It may rely on facts the binding
    records of its arguments (its runtime input specializations): the
    arguments, which lie apart, become pairs that must not overlap where the
    kernel may write one of them (two tensors it only reads may overlap:
    no transformation of Helion's code generation rests on two tensors that
    nothing writes being apart, since their reads return the same values in
    any order, cached or staged); a
    tensor's canonical strides hold of every call the export serves, which
    checks every size and the stride of every dimension of more than one
    element (another stride moves no address, and the kernel is given the
    compiled layout); one device holds of a call whose tensors share one
    device, which :meth:`CuteKernelExport.check` verifies; pointer residues
    hold modulo the stated alignment.  A binding with another fact (an
    integer argument's residue, say) is refused.  So is a launch whose
    tensors are not the arguments, their views or tensors the host code
    allocates (a tensor the host code reads from a global or a closure cell,
    whose contents a program would have to supply), and a launch whose
    arguments are not all it needs: workspaces or descriptors Helion's
    launcher prepares on the host, operands it copies to an aligned buffer,
    cooperative residency checks, and the plans whose launches are checked
    against memory beyond their tensors or against one another.
    """
    args = tuple(kernel.normalize_args(*args))
    assumed = _assumed_positions(args, assume_disjoint)
    if _has_symbolic_sizes(args):
        from ._c_export_dynamic import _export_kernel_by_ranges

        return _export_kernel_by_ranges(
            kernel, args, configs, Path(directory), prefix, input_alignment, assumed
        )
    if configs is not None and not isinstance(configs, Config):
        raise TypeError(
            f"export_cute_kernel_to_c takes one Config (or None) for fixed shapes, "
            f"got {configs!r}; configs by ranges of M take symbolic arguments "
            "(symbolic_arguments)"
        )
    with unset_fake_temporarily():
        launches = _capture(kernel, args, configs, input_alignment, assumed)
        if len(launches) != 1:
            raise NotImplementedError(
                f"export_cute_kernel_to_c exports a kernel whose host code makes one "
                f"launch; {kernel.name}'s makes {len(launches)}"
            )
        launch = _export_c(launches[0], Path(directory), prefix)
    return CuteKernelExport(
        prefix=prefix,
        tensors=tuple(
            CuteKernelTensor(
                fact.index,
                fact.dtype,
                fact.shape,
                fact.stride,
                assumed_disjoint=fact.index in launches[0].assumed_disjoint,
            )
            for fact in launch.tensors
        ),
        scalars=tuple(scalar for scalar in launch.scalars if not scalar.constant),
        m=None,
        bounds=None,
        ranges=(),
        launches=(launch,),
        num_args=launch.num_args,
        assume_disjoint=assumed,
    )


def _assumed_positions(
    args: Sequence[object], assume_disjoint: Sequence[int]
) -> tuple[int, ...]:
    """The positions ``assume_disjoint`` names, ascending: each must be that
    of a tensor argument among ``args`` (the kernel's, normalized: every
    parameter's); ValueError for another."""
    positions: set[int] = set()
    for position in assume_disjoint:
        if type(position) is not int or not 0 <= position < len(args):
            raise ValueError(
                f"assume_disjoint names {position!r}, which is not the position "
                f"of one of the kernel's {len(args)} arguments"
            )
        if not isinstance(args[position], torch.Tensor):
            raise ValueError(
                f"assume_disjoint names argument {position}, which is not a "
                f"tensor ({type(args[position]).__name__})"
            )
        positions.add(position)
    return tuple(sorted(positions))


def _assume_disjoint(
    launch: CuteLaunch, args: Sequence[object], assumed: Sequence[int]
) -> CuteLaunch:
    """``launch``, recorded on ``args``, with the tensors in the memory of the
    arguments at the positions ``assumed`` (``export_cute_kernel_to_c``'s
    ``assume_disjoint``) out of every pair that must not overlap
    (:attr:`CuteLaunch.assumed_disjoint`): the caller guarantees the memory
    the kernel accesses through them apart from every other tensor."""
    if not assumed:
        return launch
    storages = {
        StorageWeakRef(cast("torch.Tensor", args[position]).untyped_storage())
        for position in assumed
    }
    exempt = tuple(
        index
        for index, arg in enumerate(launch.args)
        if isinstance(arg, torch.Tensor)
        and StorageWeakRef(arg.untyped_storage()) in storages
    )
    return dataclasses.replace(
        launch,
        disjoint=tuple(pair for pair in launch.disjoint if not set(pair) & set(exempt)),
        assumed_disjoint=exempt,
    )


def _has_symbolic_sizes(args: Sequence[object]) -> bool:
    """Whether a tensor of ``args`` (in a container too) has a size that is a
    symbol's function: fake tensors of a shape environment."""
    return any(
        isinstance(size, torch.SymInt) and bool(size.node.expr.free_symbols)
        for arg in tree_leaves(args)
        if isinstance(arg, torch.Tensor)
        for size in arg.shape
    )


def _capture(
    kernel: Kernel[object],
    args: Sequence[object],
    config: Config | None,
    input_alignment: int | Sequence[int | None],
    assumed: Sequence[int] = (),
) -> list[CuteLaunch]:
    """The CuTe launches ``kernel``'s host code makes on examples of ``args``
    (normalized: every parameter's) aligned as ``input_alignment`` states, at
    ``config``, recorded instead of launched (``export_cute_kernel_to_c``),
    the tensors in the memory of the arguments at the positions ``assumed``
    in no pair that must not overlap (``_assume_disjoint``)."""
    from torch._inductor.codecache import PyCodeCache

    args = _examples(tuple(args), input_alignment)
    tensors = [arg for arg in tree_leaves(args) if isinstance(arg, torch.Tensor)]
    if any(t.device.type != "cuda" for t in tensors):
        raise ValueError("export_cute_kernel_to_c compiles for CUDA tensors")
    bound = kernel.bind(args)
    if bound.env.backend.name != "cute":
        raise exc.BackendUnsupported(
            bound.env.backend.name, "export_cute_kernel_to_c takes a CuTe kernel"
        )
    limit = min(
        (pointer_alignment(t.data_ptr()) for t in tensors), default=_MAX_ALIGNMENT
    )
    with bound.env.limit_input_alignment(limit):
        source = bound.to_code(config)
    apart = _apart_sources(bound, args)
    module = PyCodeCache.load(source)
    held = _held_storages(source, module, bound, args)
    return [
        _assume_disjoint(_with_apart(launch, bound, apart, args), args, assumed)
        for launch in _record_launches(getattr(module, kernel.name), args, held)
    ]


def _held_storages(
    source: str, module: object, bound: BoundKernel[Any], args: Sequence[object]
) -> set[StorageWeakRef]:
    """The storages of the tensors the generated host code ``source`` can
    reach besides its arguments: each value it reads from outside them,
    whatever it then does with it, evaluated on the loaded ``module`` and
    ``args`` as the code evaluates it.  Those are the attribute chains rooted
    at a module the code imports, under the alias the host function imports
    it as (``_source_module`` for the kernel's own), every prefix
    of a chain taken whole (``_source_module.TABLES`` for
    ``_source_module.TABLES[0][:]``), and the closure cells of callable
    arguments (``fn.__closure__[i].cell_contents``), with every tensor the
    values hold (``_tensors_in``)."""
    host_function = bound.host_function
    assert host_function is not None
    # The aliases the generated code imports modules under, the kernel's
    # (``_source_module``) among them when the code reads its globals.
    modules = {item.alias for item in host_function.global_imports.values()}
    namespace = {
        **vars(module),
        **dict(zip(bound.kernel.signature.parameters, args, strict=True)),
    }
    expressions: dict[str, None] = {}
    for node, table in _scoped_nodes(source):
        if not isinstance(node, ast.Attribute):
            continue
        if (
            node.attr == "cell_contents"
            and isinstance(node.value, ast.Subscript)
            and isinstance(node.value.value, ast.Attribute)
            and node.value.value.attr == "__closure__"
        ):
            expressions[ast.unparse(node)] = None
        chain = [node.attr]
        base = node.value
        while isinstance(base, ast.Attribute):
            chain.append(base.attr)
            base = base.value
        # A variable of an alias's name in a function is not the module.
        if (
            isinstance(base, ast.Name)
            and base.id in modules
            and _names_module_level(table, base.id)
        ):
            names = [base.id, *reversed(chain)]
            for length in range(2, len(names) + 1):
                expressions[".".join(names[:length])] = None
    held: set[StorageWeakRef] = set()
    for expression in expressions:
        try:
            value = eval(expression, namespace)
        except Exception as error:
            raise NotImplementedError(
                f"The C export cannot tell which values the host code reads as "
                f"{expression}"
            ) from error
        held.update(
            StorageWeakRef(tensor.untyped_storage()) for tensor in _tensors_in(value)
        )
    return held


def _scoped_nodes(source: str) -> list[tuple[ast.AST, symtable.SymbolTable]]:
    """Every node of ``source`` with the symbol table of the scope it is
    evaluated in, as Python scopes it (:mod:`symtable`): a function's,
    class's or lambda's body in its own, its decorators, defaults and bases
    in the enclosing one; a comprehension in its own where Python gives it
    one (a generator expression, and any comprehension before Python 3.12),
    but for its first iterable, which the enclosing scope evaluates.  A
    comprehension Python inlines into its function takes the function's.

    The nodes are visited in the order Python's symbol table visits them,
    so that the scopes of one kind on one line pair with their tables in
    order."""
    tree = ast.parse(source)
    found: list[tuple[ast.AST, symtable.SymbolTable]] = []
    used: set[int] = set()
    names = {
        ast.Lambda: "lambda",
        ast.GeneratorExp: "genexpr",
        ast.ListComp: "listcomp",
        ast.SetComp: "setcomp",
        ast.DictComp: "dictcomp",
    }

    def table_of(
        node: ast.AST, name: str, parent: symtable.SymbolTable
    ) -> symtable.SymbolTable:
        # The first unused table of the name on the node's line, else the
        # enclosing one (an inlined comprehension has none).
        for child in parent.get_children():
            if (
                child.get_id() not in used
                and child.get_name() == name
                and child.get_lineno() == getattr(node, "lineno", None)
            ):
                used.add(child.get_id())
                return child
        return parent

    def visit(node: ast.AST, table: symtable.SymbolTable) -> None:
        found.append((node, table))
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            body = {id(child) for child in node.body}
            for child in ast.iter_child_nodes(node):
                if id(child) not in body:
                    visit(child, table)
            inner = table_of(node, node.name, table)
            for child in node.body:
                visit(child, inner)
        elif isinstance(node, ast.Lambda):
            visit(node.args, table)
            visit(node.body, table_of(node, "lambda", table))
        elif isinstance(
            node, (ast.GeneratorExp, ast.ListComp, ast.SetComp, ast.DictComp)
        ):
            first, *rest = node.generators
            visit(first.iter, table)
            inner = table_of(node, names[type(node)], table)
            visit(first.target, inner)
            for condition in first.ifs:
                visit(condition, inner)
            for generator in rest:
                visit(generator, inner)
            # A dict comprehension's value before its key, as Python does.
            results = (
                (node.value, node.key)
                if isinstance(node, ast.DictComp)
                else (node.elt,)
            )
            for result in results:
                visit(result, inner)
        else:
            for child in ast.iter_child_nodes(node):
                visit(child, table)

    visit(tree, symtable.symtable(source, "<generated>", "exec"))
    return found


def _names_module_level(table: symtable.SymbolTable, name: str) -> bool:
    """Whether ``name`` in the scope of ``table`` is the module's (a global,
    implicit or declared), not a variable of a function, lambda or
    comprehension around it."""
    if table.get_type() == "module":  # a str, a str enum from Python 3.13
        return True
    try:
        return table.lookup(name).is_global()
    except KeyError:
        return True


def _tensors_in(value: object) -> list[torch.Tensor]:
    """The tensors ``value`` holds in the containers Helion takes apart for a
    kernel (``CompileEnvironment.to_fake``): lists, tuples, dicts and the
    fields of dataclasses, nested."""
    found: list[torch.Tensor] = []
    seen: set[int] = set()
    pending = [value]
    while pending:
        item = pending.pop()
        if id(item) in seen:
            continue
        seen.add(id(item))
        if isinstance(item, torch.Tensor):
            found.append(item)
        elif isinstance(item, (list, tuple, set, frozenset)):
            pending.extend(item)
        elif isinstance(item, dict):
            pending.extend(item.values())
        elif dataclasses.is_dataclass(item) and not isinstance(item, type):
            pending.extend(
                getattr(item, field.name) for field in dataclasses.fields(item)
            )
    return found


# The runtime input specializations a capture's code may rest on: the input
# pointer residues (the vector-alignment classifier's and the radix packets'),
# which the code reads only modulo the input alignment limit the capture
# generates under (``input_residues_hold_modulo``); the tensor arguments that
# lie apart, which the launches carry as pairs that must not overlap; the one
# device of a placed worklist's tensors, which a call on the export's device
# has; and a tensor argument's canonical strides (a key per tensor, which names
# its sources), which hold of every call an export serves, since it checks
# every size and the stride of every dimension of more than one element (the
# kernel is given the compiled layout).  Any other is refused.
_CANONICAL_LAYOUT = "canonical_layout_v2"


def _source_value(source: Source, by_name: dict[str, object]) -> object:
    """The value ``source`` names among the kernel's arguments ``by_name``: a
    tensor argument (or a part of a container), or a size or a stride of
    one, as a runtime input specialization's classifier takes it."""
    from ..._compiler.compile_environment import _replay_tensor_input_source

    if isinstance(source, TensorPropertySource):
        tensor = cast("torch.Tensor", _replay_tensor_input_source(source.base, by_name))
        index = cast("int", source.idx)
        if source.prop == TensorProperty.SIZE:
            return tensor.size(index)
        return tensor.stride(index)
    return _replay_tensor_input_source(source, by_name)


def _apart_sources(
    bound: BoundKernel[Any],
    args: Sequence[object],
    canonical_holds: Callable[[RuntimeInputSpecialization, object], bool] | None = None,
) -> list[tuple[Source, Source]]:
    """The pairs of the kernel's arguments (as sources) that the binding to
    ``args`` found apart, from the runtime input specializations its code
    may rest on (see ``_CANONICAL_LAYOUT``); NotImplementedError for one the
    export cannot preserve, for overlapping arguments and for a placed
    worklist on several devices.

    For an export that serves many sizes (``_c_export_dynamic``),
    ``canonical_holds`` tells whether a canonical-stride fact, given its
    result on ``args`` (the binding's), holds at every size served; one that
    does not is refused."""
    from ..._compiler.compile_environment import _replay_tensor_input_source
    from ..._compiler.cute.grouped_row_placement import PLACED_ROWS_ONE_DEVICE_KEY
    from ..._compiler.cute.memory_ops import (
        _PERSISTENT_VEC_ALIGNMENT_SPECIALIZATION_KEY,
    )
    from ..._compiler.cute.memory_ops import _VEC_ALIGNMENT_BASES_SPECIALIZATION_KEY
    from ..._compiler.cute.selection.radix_selection import _PACKET_ALIGNMENT_KEY
    from ..._compiler.runtime_tensor_guards import (
        _TENSOR_DISJOINT_MATRIX_SPECIALIZATION_KEY,
    )

    specializations = bound.env.runtime_input_specializations
    supported = {
        _PERSISTENT_VEC_ALIGNMENT_SPECIALIZATION_KEY,
        _VEC_ALIGNMENT_BASES_SPECIALIZATION_KEY,
        _PACKET_ALIGNMENT_KEY,
        _TENSOR_DISJOINT_MATRIX_SPECIALIZATION_KEY,
        PLACED_ROWS_ONE_DEVICE_KEY,
    }
    unsupported = []
    by_name = dict(zip(bound.kernel.signature.parameters, args, strict=True))
    for key, specialization in specializations.items():
        identity = specialization.classifier_identity
        canonical = (
            isinstance(identity, tuple)
            and identity
            and identity[0] == _CANONICAL_LAYOUT
        )
        if canonical:
            if canonical_holds is not None and not canonical_holds(
                specialization,
                specialization.classifier(
                    tuple(
                        _source_value(source, by_name)
                        for source in specialization.sources
                    )
                ),
            ):
                unsupported.append(key)
        elif key not in supported:
            unsupported.append(key)
    if unsupported:
        raise NotImplementedError(
            "The C export cannot preserve the binding's runtime input "
            f"specializations {sorted(unsupported)}"
        )
    if PLACED_ROWS_ONE_DEVICE_KEY in specializations:
        specialization = specializations[PLACED_ROWS_ONE_DEVICE_KEY]
        placed = tuple(
            _replay_tensor_input_source(source, by_name)
            for source in specialization.sources
        )
        if not specialization.classifier(placed):
            raise NotImplementedError(
                "The C export launches on one device; the binding's placed "
                "worklist is on several"
            )
    if _TENSOR_DISJOINT_MATRIX_SPECIALIZATION_KEY not in specializations:
        return []
    sources = specializations[_TENSOR_DISJOINT_MATRIX_SPECIALIZATION_KEY].sources
    facts = cast(
        "tuple[bool | str, ...]",
        bound.env.bound_runtime_input_specialization_results[
            _TENSOR_DISJOINT_MATRIX_SPECIALIZATION_KEY
        ],
    )
    # (Two views of one storage that share no element overlap here:
    # ``_with_apart`` tells the tensors of a launch apart by their storages.)
    if any(fact is not True for fact in facts):
        raise NotImplementedError(
            "The C export of a kernel bound to overlapping tensor arguments "
            "is not supported; bind it to distinct tensors"
        )
    return [
        (left, right)
        for index, left in enumerate(sources)
        for right in sources[index + 1 :]
    ]


def _with_apart(
    launch: CuteLaunch,
    bound: BoundKernel[Any],
    apart: Sequence[tuple[Source, Source]],
    args: Sequence[object],
) -> CuteLaunch:
    """``launch``, recorded on ``args``, with the pairs of its tensors in the
    memory of two arguments the binding found apart (``_apart_sources``) of
    which the kernel may write one (``_written_storages``): the memory the
    kernel reads and writes of each.  Two arguments the kernel only reads
    may overlap."""
    from ..._compiler.compile_environment import _replay_tensor_input_source

    if not apart:
        return launch
    written = _written_storages(bound, args)
    by_name = dict(zip(bound.kernel.signature.parameters, args, strict=True))
    positions: dict[StorageWeakRef, list[int]] = {}
    for index, arg in enumerate(launch.args):
        if isinstance(arg, torch.Tensor):
            positions.setdefault(StorageWeakRef(arg.untyped_storage()), []).append(
                index
            )
    pairs: list[tuple[int, int]] = []
    for pair in apart:
        left, right = (
            cast("torch.Tensor", _replay_tensor_input_source(source, by_name))
            for source in pair
        )
        if written is not None and not (
            {
                StorageWeakRef(left.untyped_storage()),
                StorageWeakRef(right.untyped_storage()),
            }
            & written
        ):
            continue
        for a in positions.get(StorageWeakRef(left.untyped_storage()), ()):
            for b in positions.get(StorageWeakRef(right.untyped_storage()), ()):
                pairs.append((min(a, b), max(a, b)))
    return dataclasses.replace(
        launch, disjoint=tuple(dict.fromkeys((*launch.disjoint, *pairs)))
    )


def _written_storages(
    bound: BoundKernel[Any], args: Sequence[object]
) -> set[StorageWeakRef] | None:
    """The storages, among the kernel's arguments ``args``, of the tensors its
    device code may write: every use of a host tensor in the device code
    other than as the tensor a load or a prefetch reads counts as a write (a
    store, an atomic, a barrier, an operation the analysis does not know).
    A tensor the host code allocates is not among them (the launch takes it
    as written: ``_argument_facts``).  None when the device code may write
    memory the analysis cannot place: a tensor that is no argument's view, a
    store or an atomic through a stack tensor's device pointers, or any other
    op with side effects but a load, a prefetch and control flow (inline
    assembly not declared pure, ``hl.inline_triton``, ``hl.triton_kernel``,
    a distributed copy or barrier: each may write through any address it is
    given or computes); every pair is then kept."""
    from ..._compiler.compile_environment import _replay_tensor_input_source
    from ..._compiler.fx_side_effects import is_impure_node
    from ..._compiler.loop_dependency_checker import memory_write_target
    from ..._compiler.loop_dependency_checker import reaches_through_pointers
    from ...language import _tracing_ops
    from ...language import memory_ops

    reads = (memory_ops.load, memory_ops.prefetch)
    env = bound.env
    by_name = dict(zip(bound.kernel.signature.parameters, args, strict=True))
    written: set[StorageWeakRef] = set()
    host = bound.host_function
    if host is None:
        return None
    # Ops with side effects whose accesses the scan below places: loads and
    # prefetches (reads), stores and atomics (their targets), control flow.
    placed = (
        memory_ops.load,
        memory_ops.prefetch,
        _tracing_ops._phi,
        _tracing_ops._for_loop,
        _tracing_ops._for_loop_step,
        _tracing_ops._if,
        _tracing_ops._while_loop,
    )
    for graph_info in host.device_ir.graphs:
        for node in graph_info.graph.nodes:
            if node.op != "call_function":
                continue
            target = memory_write_target(node)
            if target is not None:
                if reaches_through_pointers(target):
                    return None
            elif node.target not in placed and is_impure_node(
                node, impure_random=False
            ):
                return None
    for graph_info in host.device_ir.graphs:
        for node in graph_info.graph.nodes:
            if (
                node.op != "call_function"
                or node.target is not _tracing_ops._host_tensor
            ):
                continue
            if all(
                user.op == "call_function"
                and user.target in reads
                and user.args[:1] == (node,)
                and node not in tree_leaves((user.args[1:], user.kwargs))
                for user in node.users
            ):
                continue
            fake = node.meta.get("val")
            if not isinstance(fake, torch.Tensor):
                return None
            if env.tensor_storage_is_compiler_allocated(fake):
                continue
            source = env.tensor_storage_input_source(fake)
            if source is None:
                return None
            tensor = _replay_tensor_input_source(source, by_name)
            if not isinstance(tensor, torch.Tensor):
                return None
            written.add(StorageWeakRef(tensor.untyped_storage()))
    return written


def _argument_facts(
    launch: CuteLaunch,
    args: Sequence[object],
    allocated: set[StorageWeakRef],
    held: AbstractSet[StorageWeakRef],
) -> CuteLaunch:
    """``launch`` with what its tensors' storage says of them, against the
    host function's arguments ``args``, the storages its run ``allocated``
    and those of the tensors it can read besides its arguments, ``held``.

    A tensor in the memory of a kernel argument at an offset is guaranteed
    the alignment of the argument's pointer (up to 16 bytes) reduced by the
    offset's, whatever its own address (:attr:`CuteLaunch.max_alignments`).
    A tensor the host code allocated is taken by Helion's code generation as
    aligned to the allocator's granularity less its offset into the
    allocation (:attr:`CuteLaunch.min_alignments`), and no other tensor of
    the launch overlaps it (:attr:`CuteLaunch.disjoint`).  Any other tensor,
    and any tensor in ``held`` memory (one the host code reads from the
    kernel's module or closure, even where an argument shares its memory),
    is refused: the export could not tell a program where its contents come
    from."""
    from ..._compiler.cute.memory_ops import _CUTE_ALIGNMENT_MAX_BYTES

    arguments: dict[StorageWeakRef, list[int]] = {}
    for arg in tree_leaves(args):
        if isinstance(arg, torch.Tensor):
            arguments.setdefault(StorageWeakRef(arg.untyped_storage()), []).append(
                arg.data_ptr()
            )
    caps: list[int | None] = []
    floors: list[int | None] = []
    storage_of: dict[int, StorageWeakRef] = {}
    fresh: list[int] = []
    for index, arg in enumerate(launch.args):
        cap = floor = None
        if isinstance(arg, torch.Tensor):
            pointer = arg.data_ptr()
            storage = storage_of[index] = StorageWeakRef(arg.untyped_storage())
            bases = arguments.get(storage)
            if storage in held:
                raise NotImplementedError(
                    f"The C export cannot export a launch whose argument {index} "
                    "is in the memory of a tensor the host code reads from a "
                    "global or a closure cell"
                )
            if bases is not None:
                allowed = min(
                    math.gcd(pointer_alignment(base), abs(pointer - base))
                    if pointer != base
                    else pointer_alignment(base)
                    for base in bases
                )
                if allowed < pointer_alignment(pointer):
                    cap = allowed
            elif storage in allocated:
                fresh.append(index)
                offset = pointer - arg.untyped_storage().data_ptr()
                floor = (
                    math.gcd(_CUTE_ALIGNMENT_MAX_BYTES, offset)
                    if offset
                    else _CUTE_ALIGNMENT_MAX_BYTES
                )
            else:
                raise NotImplementedError(
                    f"The C export takes launches whose tensors are the kernel's "
                    f"arguments, their views or tensors its host code allocates; "
                    f"argument {index} of this launch is none of these (a tensor "
                    "the host code reads from a global or a closure)"
                )
        caps.append(cap)
        floors.append(floor)
    disjoint = tuple(
        dict.fromkeys(
            (min(a, b), max(a, b))
            for a in fresh
            for b in storage_of
            if storage_of[b] != storage_of[a]
        )
    )
    return dataclasses.replace(
        launch,
        max_alignments=tuple(caps) if any(c is not None for c in caps) else (),
        min_alignments=tuple(floors) if any(f is not None for f in floors) else (),
        disjoint=disjoint,
    )


def _export_c(
    launch: CuteLaunch,
    directory: Path,
    prefix: str,
    *,
    runtime_layouts: frozenset[int] = frozenset(),
) -> CuteKernelLaunch:
    """``launch`` compiled ahead of time and written as C into ``directory``
    as ``<prefix>.o`` and ``<prefix>.h``.  ``runtime_layouts`` are the
    positions of tensors whose layouts the entry point takes at run time
    whatever the kernel bakes, for a launch a dynamic export calls at many
    sizes of them (``_c_export_dynamic``)."""
    from .compile_cache import TVM_FFI_COMPILE_OPTION
    from .compile_cache import _disable_mlir_multithreading
    from .compile_cache import compile_with_options
    from .compile_cache import is_tvm_ffi_compiled_function
    from .compile_cache import merge_default_compile_options
    from .host_wrappers.mma_dag import mma_dag_alias_guard
    from .launch_descriptor import cute_launch_descriptor
    from .launcher import _build_cute_schema_and_args
    from .launcher import _create_cute_wrapper
    from .launcher import _cute_arg_signature
    from .launcher import _cute_current_stream
    from .launcher import _cute_num_sm_from_arch_args
    from .launcher import _cute_refuse_negative_views
    from .launcher import _cute_stage_under_aligned_operands
    from .launcher import _cute_staged_plan_operands
    from .launcher import _ensure_cuda_context
    from .launcher import _ensure_cute_dsl_arch_env
    from .launcher import _validate_held_layouts
    from .launcher import _validate_index_reach
    from .sass_check import verify_compiled

    if not _IDENTIFIER.fullmatch(prefix):
        raise ValueError(f"The C export prefix {prefix!r} is not a C identifier")
    kernel = launch.kernel
    kernel_name = getattr(kernel, "__name__", "cute_kernel")
    args = launch.args
    grid = launch.grid
    if not all(type(value) is int for value in grid):
        raise NotImplementedError(
            f"The C export of {kernel_name} needs a static grid, got {grid!r}"
        )
    grid_xyz = cast("tuple[int, int, int]", grid)
    if min(grid_xyz) <= 0:
        raise NotImplementedError(
            f"The C export of {kernel_name} found an empty grid {grid_xyz!r}"
        )
    tensors = [arg for arg in args if isinstance(arg, torch.Tensor)]
    if not tensors:
        raise NotImplementedError(
            f"The C export of {kernel_name} needs a launch with a tensor argument"
        )
    devices = {tensor.device for tensor in tensors}
    if (
        len(devices) != 1
        or next(iter(devices)).type != "cuda"
        or any(isinstance(tensor, FakeTensor) for tensor in tensors)
    ):
        raise ValueError(
            f"The C export of {kernel_name} compiles a launch on real tensors of "
            "one CUDA device"
        )
    if any(not isinstance(arg, (torch.Tensor, bool, int, float)) for arg in args):
        raise NotImplementedError(
            f"The C export of {kernel_name} supports tensor, bool, int and "
            "float launch arguments"
        )
    caps = launch.max_alignments or (None,) * len(args)
    floors = launch.min_alignments or (None,) * len(args)
    if len(caps) != len(args) or len(floors) != len(args):
        raise ValueError(
            f"The C export of {kernel_name} needs one alignment per argument in "
            "max_alignments and min_alignments"
        )
    device = next(iter(devices))
    descriptor = cute_launch_descriptor(kernel)
    if getattr(kernel, "_helion_cute_check_residency", False):
        raise NotImplementedError(
            f"The C export of {kernel_name} cannot check the cooperative "
            "residency its launcher checks; export the single-wave config instead"
        )
    if (
        descriptor.ragged_k_sm100_plan is not None
        or descriptor.sm100_recurrence_plan is not None
        or descriptor.gdn_recurrence_plan is not None
    ):
        # Their launches are checked against memory beyond the launch's
        # tensors (a TensorMap's fetch window, a packed workspace) or against
        # one another (the recurrences' operands that must not alias).
        raise NotImplementedError(
            f"The C export of {kernel_name} cannot make the checks its launcher "
            "makes of this kernel's operands"
        )
    _cute_refuse_negative_views(args)
    signature = _cute_arg_signature(kernel, args)
    entries = list(signature.entries)
    for index, cap in enumerate(caps):
        fact = entries[index]
        if cap is not None and isinstance(fact, TensorArgFact):
            entries[index] = dataclasses.replace(
                fact, alignment=min(fact.alignment, cap)
            )
    signature = dataclasses.replace(signature, entries=tuple(entries))
    staged = _cute_staged_plan_operands(kernel)
    if _cute_stage_under_aligned_operands(kernel, args) is not None or any(
        cast("TensorArgFact", entries[index]).alignment < STAGED_OPERAND_ALIGNMENT
        for index, _ in staged
    ):
        raise NotImplementedError(
            f"The C export of {kernel_name} cannot copy an under-aligned operand "
            "to an aligned buffer as its launcher does; export with "
            f"{STAGED_OPERAND_ALIGNMENT}-byte-aligned operands"
        )
    _validate_held_layouts(kernel, args)
    _validate_index_reach(kernel, args)
    built = _build_cute_schema_and_args(
        kernel,
        args,
        grid_xyz,
        signature=signature,
        runtime_layouts=runtime_layouts,
    )
    schema = tuple(built.schema)
    if built.owned_tensors or any(
        entry[0] not in _ARGUMENT_ENTRIES for entry in schema
    ):
        raise NotImplementedError(
            f"The C export of {kernel_name} cannot prepare the workspaces or "
            "descriptors its launcher prepares on the host"
        )
    tensor_facts: list[CuteCTensor] = []
    scalar_facts: list[CuteCScalar] = []
    for fact, entry in zip(signature.entries, schema, strict=True):
        if isinstance(fact, TensorArgFact):
            alignment = schema_pointer_alignment(entry)
            cap = caps[fact.index]
            if cap is not None and alignment > cap:
                raise NotImplementedError(
                    f"The C export of {kernel_name} could not compile argument "
                    f"{fact.index} for {cap}-byte alignment"
                )
            tensor_facts.append(
                CuteCTensor(
                    index=fact.index,
                    dtype=fact.dtype,
                    shape=fact.shape,
                    stride=fact.stride,
                    alignment=max(alignment, floors[fact.index] or 1),
                    runtime_layout=not schema_bakes_layout(entry),
                )
            )
        else:
            scalar_facts.append(
                CuteCScalar(
                    index=fact.index,
                    kind=cast("Literal['bool', 'int', 'float']", fact.kind),
                    value=cast("bool | int | float", args[fact.index]),
                    constant=fact.is_constexpr,
                )
            )
    disjoint = list(launch.disjoint)
    guard = mma_dag_alias_guard(kernel, args)
    if guard is not None:
        # The launcher's check of every launch (``MmaDagAliasGuard``): a
        # tensor the kernel stores overlaps no other tensor of the plan, and
        # a tensor the plan names an alignment of is aligned to it.
        required = {guard.indices[pos]: align for pos, align in guard.aligned}
        tensor_facts = [
            dataclasses.replace(
                fact, alignment=max(fact.alignment, required.get(fact.index, 1))
            )
            for fact in tensor_facts
        ]
        for store in guard.stores:
            for other in range(len(guard.indices)):
                if other != store:
                    pair = tuple(sorted((guard.indices[store], guard.indices[other])))
                    # (but not a tensor the caller declared disjoint)
                    if pair not in disjoint and not (
                        set(pair) & set(launch.assumed_disjoint)
                    ):
                        disjoint.append(cast("tuple[int, int]", pair))
    # The steps of Helion's launcher (``_get_compiled_cute_launcher``,
    # ``CompiledCuteLauncher``) around ``cute.compile``.
    _ensure_cute_dsl_arch_env(args)
    num_sm = _cute_num_sm_from_arch_args(args)
    jit_function = _create_cute_wrapper(
        kernel, schema, launch.block, num_sm=num_sm, device=device
    )
    with torch.cuda.device(device):
        _ensure_cuda_context()
        compiled = compile_with_options(
            jit_function,
            (*built.launch_args, _cute_current_stream()),
            launch.compile_options,
            tvm_ffi=False,
        )
    if is_tvm_ffi_compiled_function(compiled):
        # The DSL turns the bridge on from its environment whatever the
        # options say (``CUTE_DSL_ENABLE_TVM_FFI``), and its export of such a
        # function writes no plain C entry point.
        raise RuntimeError(
            f"The C export of {kernel_name} compiled with the TVM FFI bridge, "
            "which CUTE_DSL_ENABLE_TVM_FFI turns on: unset it to export"
        )
    _disable_mlir_multithreading(getattr(compiled, "ir_module", None))
    # The target the module holds code for: the DSL reads its architecture
    # from the environment once (``CUTE_DSL_ARCH``), so a process that
    # compiled for another GPU first may target that one.
    major, minor = torch.cuda.get_device_capability(device)
    expected = f"sm_{major}{minor}{'a' if major >= 9 else ''}"
    # The ptxas options the module's cubin records.
    targets = set(
        re.findall(r"-arch (sm_\d+[a-z]?)\b", str(getattr(compiled, "ir_module", "")))
    )
    if not targets:
        raise RuntimeError(
            f"The C export of {kernel_name} cannot read the GPU architecture "
            "the compiled module targets (no -arch option in its cubin)"
        )
    if targets != {expected}:
        raise RuntimeError(
            f"The C export of {kernel_name} compiled for {sorted(targets)}, not "
            f"for its device's {expected}"
        )
    arch = expected
    verify_compiled(
        compiled, tuple(getattr(kernel, "_helion_cute_sass_checks", ())), kernel_name
    )
    directory.mkdir(parents=True, exist_ok=True)
    cast("Any", compiled).export_to_c(
        file_path=str(directory), file_name=prefix, function_prefix=prefix
    )
    object_path = directory / f"{prefix}.o"
    header_path = directory / f"{prefix}.h"
    header = header_path.read_text()
    _check_error_check_macro(header)
    parameters = _entry_point_parameters(header, prefix, schema)
    _check_object_symbols([object_path], prefix)
    options = " ".join(
        token
        for token in merge_default_compile_options(launch.compile_options).split()
        if token != TVM_FFI_COMPILE_OPTION
    )
    return CuteKernelLaunch(
        prefix=prefix,
        object_path=object_path,
        header_path=header_path,
        entry_point=f"cute_dsl_{prefix}_wrapper",
        module_type=f"{prefix}_Kernel_Module_t",
        module_load=f"{prefix}_Kernel_Module_Load",
        module_unload=f"{prefix}_Kernel_Module_Unload",
        parameters=parameters,
        tensors=tuple(tensor_facts),
        scalars=tuple(scalar_facts),
        disjoint_tensors=tuple(disjoint),
        grid=cast(
            "tuple[str, str, str]", tuple(f"INT64_C({value})" for value in grid_xyz)
        ),
        integer_arguments=(),
        block=launch.block,
        compile_options=options,
        arch=arch,
        num_sm=num_sm,
        num_args=len(args),
        device=device,
        host_function=launch.entrypoint,
        _compiled=compiled,
        _grid=cast(
            "tuple[sympy.Expr, sympy.Expr, sympy.Expr]",
            tuple(sympy.Integer(value) for value in grid_xyz),
        ),
    )


def _check_error_check_macro(header: str) -> None:
    """Refuse an exported header that a program cannot hand its module-load
    errors to: one that defines ``CUTE_DSL_CUDA_ERROR_CHECK`` outside an
    ``#ifndef CUTE_DSL_CUDA_ERROR_CHECK`` guard, which would replace the
    program's definition, or that loads the module without it."""
    lines = header.splitlines()
    uses = 0
    for index, line in enumerate(lines):
        if re.match(r"\s*#\s*define\s+CUTE_DSL_CUDA_ERROR_CHECK\b", line):
            previous = [text.strip() for text in lines[:index] if text.strip()]
            if previous and previous[-1].startswith(
                "#ifndef CUTE_DSL_CUDA_ERROR_CHECK"
            ):
                continue
            raise NotImplementedError(
                "The C export found a header that defines "
                "CUTE_DSL_CUDA_ERROR_CHECK without an #ifndef guard"
            )
        if "CUTE_DSL_CUDA_ERROR_CHECK(" in line:
            uses += 1
    if uses == 0:
        raise NotImplementedError(
            "The C export found a header that loads its module without "
            "CUTE_DSL_CUDA_ERROR_CHECK, so a load error would go unreported"
        )


def _expected_parameters(
    schema: Sequence[tuple[object, ...]],
) -> list[tuple[str, str, int | None, int | None]]:
    """The entry point's parameters for a launch ``schema``, as
    ``_create_cute_wrapper`` names them: ``(name, role, argument, dim)``."""
    expected: list[tuple[str, str, int | None, int | None]] = [
        ("module", "module", None, None)
    ]
    for index, entry in enumerate(schema):
        kind = entry[0]
        if kind == "tensor":
            expected.append((f"arg{index}_ptr", "pointer", index, None))
            if not schema_bakes_layout(entry):
                rank = cast("int", entry[2])
                expected.extend(
                    (f"arg{index}_shape{d}", "size", index, d) for d in range(rank)
                )
                expected.extend(
                    (f"arg{index}_stride{d}", "stride", index, d) for d in range(rank)
                )
        elif kind == "scalar":
            expected.append((f"arg{index}", "scalar", index, None))
    expected.extend(
        (f"grid_{axis}", "grid", None, dim) for dim, axis in enumerate("xyz")
    )
    expected.append(("stream", "stream", None, None))
    return expected


def _entry_point_parameters(
    header: str, prefix: str, schema: Sequence[tuple[object, ...]]
) -> tuple[CuteCParameter, ...]:
    """The parameters of the entry point the header declares, checked against
    the ones the launch's wrapper takes."""
    match = re.search(
        rf"\bint32_t\s+cute_dsl_{re.escape(prefix)}_wrapper\s*\(([^)]*)\)", header
    )
    if match is None:
        raise NotImplementedError(
            f"The C export found no entry point cute_dsl_{prefix}_wrapper in its header"
        )
    declared = []
    for text in match.group(1).split(","):
        found = re.fullmatch(r"\s*(.*?[\s*])([A-Za-z_][A-Za-z0-9_]*)\s*", text)
        if found is None:
            raise NotImplementedError(
                f"The C export cannot read the entry point parameter {text.strip()!r}"
            )
        declared.append((found.group(1).strip(), found.group(2)))
    expected = _expected_parameters(schema)
    if [name for _, name in declared] != [name for name, *_ in expected]:
        raise NotImplementedError(
            "The C export found an entry point whose parameters are not the "
            f"launch's: {[name for _, name in declared]} for "
            f"{[name for name, *_ in expected]}"
        )
    return tuple(
        CuteCParameter(
            name=name,
            c_type=c_type,
            role=cast("Any", role),
            argument=argument,
            dim=dim,
        )
        for (c_type, _), (name, role, argument, dim) in zip(
            declared, expected, strict=True
        )
    )


def cuda_runtime_forwards_source() -> str:
    """The C++ source of the CUDA runtime forwards an exported object calls
    (``helion.experimental.cute_export.CUDA_RUNTIME_FORWARDS``): build it once per
    program, with the CUDA toolkit's headers
    (:func:`build_cuda_runtime_forwards`)."""
    return CUDA_RUNTIME_FORWARDS


@functools.cache
def _cuda_runtime_forwarded_symbols() -> frozenset[str]:
    """The symbols :func:`cuda_runtime_forwards_source` defines."""
    return frozenset(
        re.findall(
            r"^(?:cudaError_t|CUresult|const char\*|void) "
            r"((?:_cu|cuda_dialect_)\w+)\(",
            CUDA_RUNTIME_FORWARDS,
            re.MULTILINE,
        )
    )


def _nm_symbols(output: str, kinds: frozenset[str] | None = None) -> set[str]:
    """The symbol names of ``nm`` output, of the ``kinds`` (types) given or
    of any."""
    found: set[str] = set()
    for line in output.splitlines():
        parts = line.split()
        if len(parts) >= 2 and (kinds is None or parts[-2] in kinds):
            found.add(parts[-1])
    return found


def _run_nm(*arguments: str) -> str:
    nm = shutil.which("nm")
    if nm is None:
        raise RuntimeError(
            "The C export checks its object's symbols with nm (binutils)"
        )
    try:
        return subprocess.run(
            [nm, *arguments], check=True, capture_output=True, text=True
        ).stdout
    except subprocess.CalledProcessError as error:
        raise RuntimeError(
            f"nm failed on the exported object: {error.stderr}"
        ) from error


def _check_object_symbols(objects: Sequence[Path], prefix: str) -> None:
    """Refuse exported objects that call a CUDA symbol the runtime forwards do
    not define, or define an external symbol without ``prefix``.

    A program links the forwards once and loads lazily, so a missing forward
    would surface only at the kernel's first call; and launches linked into
    one program merge a symbol two of them define, which would run one
    launch's code for the other."""
    paths = [str(path) for path in objects]
    undefined = _nm_symbols(_run_nm("-u", *paths), frozenset({"U"}))
    missing = sorted(
        symbol
        for symbol in undefined
        if symbol.startswith(_CUDA_SYMBOL_PREFIXES)
        and symbol not in _cuda_runtime_forwarded_symbols()
    )
    if missing:
        raise RuntimeError(
            "The C export wrote an object that calls CUDA symbols the runtime "
            "forwards do not define: " + ", ".join(missing)
        )
    word = re.compile(rf"(?:^|_){re.escape(prefix)}(?:_|$)")
    unprefixed = sorted(
        symbol
        for symbol in _nm_symbols(_run_nm("--defined-only", "--extern-only", *paths))
        if not word.search(symbol) and not symbol.startswith(("DW.ref.", "__gxx_"))
    )
    if unprefixed:
        raise RuntimeError(
            f"The C export wrote an object defining symbols without its prefix "
            f"{prefix}: " + ", ".join(unprefixed)
        )


def _cuda_toolkit() -> Path:
    """The CUDA toolkit to build against (``CUDA_HOME``), checked to match the
    CUDA that PyTorch was built with and to be new enough for the forwards
    (CUDA 12.6: ``cudaKernelSetAttributeForDevice``)."""
    from torch.utils.cpp_extension import CUDA_HOME

    if CUDA_HOME is None:
        raise RuntimeError(
            "Building the CUDA runtime forwards needs a CUDA toolkit (CUDA_HOME)"
        )
    if torch.version.cuda is None:
        raise RuntimeError(
            "Building the CUDA runtime forwards needs a CUDA build of PyTorch"
        )
    header = Path(CUDA_HOME) / "include" / "cuda.h"
    match = re.search(
        r"^#define\s+CUDA_VERSION\s+(\d+)", header.read_text(), re.MULTILINE
    )
    if match is None:
        raise RuntimeError(f"Cannot read CUDA_VERSION from {header}")
    toolkit = int(match.group(1))
    torch_version = tuple(map(int, torch.version.cuda.split(".")[:2]))
    if toolkit < 12060 or torch_version < (12, 6):
        raise RuntimeError(
            "The CUDA runtime forwards need CUDA 12.6 or newer; "
            f"CUDA_HOME ({CUDA_HOME}) has CUDA_VERSION={toolkit} and PyTorch "
            f"was built with CUDA {torch.version.cuda}"
        )
    if toolkit // 1000 != torch_version[0]:
        raise RuntimeError(
            f"The CUDA runtime forwards need the CUDA {torch_version[0]}.x "
            f"toolkit PyTorch was built with; CUDA_HOME ({CUDA_HOME}) is CUDA "
            f"{toolkit // 1000}.x"
        )
    return Path(CUDA_HOME)


def build_cuda_runtime_forwards(
    directory: str | os.PathLike[str], name: str = "helion_cute_runtime"
) -> Path:
    """Compile :func:`cuda_runtime_forwards_source` with the host C++ compiler
    and the CUDA toolkit's headers into the static library
    ``<directory>/lib<name>.a``, and return its path.  A program links one,
    however many exported launches it holds, and the CUDA runtime
    (``-lcudart``)."""
    from torch._inductor.cpp_builder import get_cpp_compiler

    toolkit = _cuda_toolkit()
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    library = directory / f"lib{name}.a"
    with tempfile.TemporaryDirectory(dir=directory) as temporary:
        workdir = Path(temporary)
        source = workdir / "cuda_runtime_forwards.cpp"
        source.write_text(CUDA_RUNTIME_FORWARDS)
        try:
            subprocess.run(
                [
                    get_cpp_compiler(),
                    "-c",
                    "-fPIC",
                    "-O2",
                    "-std=c++17",
                    f"-I{toolkit / 'include'}",
                    str(source),
                    "-o",
                    str(workdir / "cuda_runtime_forwards.o"),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
            subprocess.run(
                [
                    shutil.which("ar") or "ar",
                    "rcs",
                    str(workdir / library.name),
                    str(workdir / "cuda_runtime_forwards.o"),
                ],
                check=True,
                capture_output=True,
                text=True,
            )
        except subprocess.CalledProcessError as error:
            raise RuntimeError(
                f"Building the CUDA runtime forwards failed: {error.stderr}"
            ) from error
        os.replace(workdir / library.name, library)
    return library
