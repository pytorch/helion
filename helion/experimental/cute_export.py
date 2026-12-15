"""Ahead-of-time C export of CuTe kernels.  Experimental.

This API is experimental and unstable: its names, signatures and behavior,
the files it writes and their C interfaces may change, or the module may go
away, in any release, with no deprecation period.

A program with a C or C++ runtime and no Python (ExecuTorch's CUDA backend,
for one) launches a Helion CuTe kernel that :func:`export_cute_kernel_to_c`
compiled ahead of time: an object file and a header per launch, whose plain
C entry point launches the kernel on a CUDA stream, and what every call must
match (a :class:`CuteKernelExport`): of fixed shapes, or by ranges of one
runtime size M given :func:`symbolic_arguments`.  The program links the
objects with the CUDA runtime forwards :func:`build_cuda_runtime_forwards`
builds.  A C++ program calls an export through the checked launcher
:meth:`CuteKernelExport.write_c_launcher` writes; a C program calls each
launch's entry point itself, after the checks :meth:`CuteKernelExport.check`
makes.

``import helion`` does not import this module; the CuTe DSL is imported when
a launch is compiled, not when the module is imported.  See the experimental
API page of the documentation.
"""

from __future__ import annotations

from ..runtime.cute._c_export import LAUNCHER_PARAMETER as LAUNCHER_PARAMETER
from ..runtime.cute._c_export import CuteCParameter as CuteCParameter
from ..runtime.cute._c_export import CuteCScalar as CuteCScalar
from ..runtime.cute._c_export import CuteCTensor as CuteCTensor
from ..runtime.cute._c_export import CuteKernelExport as CuteKernelExport
from ..runtime.cute._c_export import CuteKernelLaunch as CuteKernelLaunch
from ..runtime.cute._c_export import CuteKernelRange as CuteKernelRange
from ..runtime.cute._c_export import CuteKernelTensor as CuteKernelTensor
from ..runtime.cute._c_export import (
    build_cuda_runtime_forwards as build_cuda_runtime_forwards,
)
from ..runtime.cute._c_export import export_cute_kernel_to_c as export_cute_kernel_to_c
from ..runtime.cute._c_export_dynamic import (
    C_EXPRESSION_HELPERS as C_EXPRESSION_HELPERS,
)
from ..runtime.cute._c_export_dynamic import symbolic_arguments as symbolic_arguments

__all__ = [
    "C_EXPRESSION_HELPERS",
    "LAUNCHER_PARAMETER",
    "CuteCParameter",
    "CuteCScalar",
    "CuteCTensor",
    "CuteKernelExport",
    "CuteKernelLaunch",
    "CuteKernelRange",
    "CuteKernelTensor",
    "build_cuda_runtime_forwards",
    "export_cute_kernel_to_c",
    "symbolic_arguments",
]
