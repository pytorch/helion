"""The square root of an fp64 value on Triton.

Inductor renders ``ops.sqrt`` as ``tl.sqrt_rn``, the correctly rounded root,
which takes fp32 only: a kernel with an fp64 ``torch.sqrt`` (or ``x ** 0.5``,
which is lowered through it) did not compile.  ``tl.sqrt`` takes fp64 and is
correctly rounded there.
"""

from __future__ import annotations

import re

import pytest
import torch

import helion
from helion._testing import skipIfFn
from helion._testing import skipIfRefEagerMark
from helion._testing import skipIfTileIR
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import cpu_target
from helion._testing.cute_codegen import cuda_metadata_trace
import helion.language as hl

triton_backends = pytest.importorskip("triton.backends")
triton_compiler = pytest.importorskip("triton.compiler")
triton_knobs = pytest.importorskip("triton.knobs")
GPUTarget = pytest.importorskip("triton.backends.compiler").GPUTarget


# An NVIDIA arch that every Triton compiles with its plain ``ptxas``.
_ARCH = 80


def _compiles_ptx() -> bool:
    """Whether this Triton holds the NVIDIA compiler and its ptxas: an XPU
    build has no NVIDIA backend, and the knob raises in a build that ships
    no ptxas."""
    if "nvidia" not in triton_backends.backends:
        return False
    try:
        return bool(triton_knobs.nvidia.ptxas.path)
    except RuntimeError:
        return False


pytestmark = [
    pytest.mark.cpu_only,
    # The kernel names its backend, so other backends' lanes would only
    # repeat these tests.
    skipUnlessBackends(["triton"]),
    skipIfRefEagerMark("reads generated source"),
]


@helion.kernel(backend="triton", static_shapes=True, autotune_effort="none")
def _roots(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([2, x.size(0)], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0)):
        v = x[tile]
        out[0, tile] = torch.sqrt(v)
        out[1, tile] = v**0.5
    return out


_CASES = pytest.mark.parametrize(
    ("dtype", "element", "root", "instruction"),
    [
        (torch.float64, "fp64", "tl.sqrt(v)", "sqrt.rn.f64"),
        (torch.float32, "fp32", "tl.sqrt_rn(v)", "sqrt.rn.f32"),
    ],
    ids=["float64", "float32"],
)


@_CASES
def test_a_root_is_the_correctly_rounded_one_of_its_dtype(
    dtype: torch.dtype, element: str, root: str, instruction: str
) -> None:
    """The fp64 root is ``tl.sqrt``; the fp32 one stays ``tl.sqrt_rn``
    (``tl.sqrt`` of an fp32 value is the approximate root)."""
    with cpu_target(), cuda_metadata_trace():
        bound = cpu_bind(_roots, (torch.empty(64, dtype=dtype),))
        code = bound.to_code(bound.config_spec.default_config())
    assert re.findall(r"^\s+v_\d+ = (.*)$", code, flags=re.MULTILINE) == [root, root]


@skipIfTileIR("compiles the kernel for an NVIDIA target with Triton's own compiler")
@skipIfFn(lambda: not _compiles_ptx(), "needs Triton's NVIDIA compiler and ptxas")
@_CASES
def test_a_root_compiles_to_the_rounded_instruction(
    dtype: torch.dtype, element: str, root: str, instruction: str
) -> None:
    """The generated kernel compiles for an NVIDIA target, without a GPU, to
    the correctly rounded instruction of its dtype."""
    with cpu_target(), cuda_metadata_trace():
        bound = cpu_bind(_roots, (torch.empty(64, dtype=dtype),))
        compiled = bound.compile_config(bound.config_spec.default_config())
    kernel = compiled.__globals__["_helion__roots"]
    signature = {"x": f"*{element}", "out": f"*{element}"}
    binary = triton_compiler.compile(
        triton_compiler.ASTSource(kernel, signature, {}, {}),
        target=GPUTarget("cuda", _ARCH, 32),
    )
    roots = set(
        re.findall(r"^\s*(sqrt\.[\w.]+)", binary.asm["ptx"], flags=re.MULTILINE)
    )
    assert roots == {instruction}
