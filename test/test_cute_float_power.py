"""A float power on the CuTe backend: what the DSL's ``**`` needs to be ``pow``.

A base that is a Python number (``1.5 ** x``, ``3 ** x``): the DSL's ``**``
is a method of its values, so the base has to be one.  The backend emitted
the number as it was, and the kernel raised ``TypeError`` when it was
compiled.

An exponent that the DSL's compiler knows: it replaces a power by 0.5, -0.5,
0.75, 1, 2, 3 or -1 with roots, products and a quotient, which are not
``pow`` (a root is -0.0 and NaN at -0.0 and -inf, where the pow is +0.0 and
+inf) and round differently.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

from cutlass.cutlass_dsl import CuTeDSL
import pytest
import torch

import helion
from helion._testing import cpu_render_target
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import cpu_target
from helion._testing.cute_codegen import kernel_body
from helion._testing.cute_codegen import load_generated_module
from helion._testing.cute_codegen import power_expression
from helion._testing.cute_conditional_compile import compile_launch
from helion._testing.cute_offline_ptx import offline_ptx
import helion.language as hl

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = pytest.mark.cpu_only


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _powers(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty([4, x.size(0)], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0)):
        v = x[tile]
        w = y[tile]
        out[0, tile] = 1.5**w
        out[1, tile] = 3**w
        out[2, tile] = v**1.5
        out[3, tile] = torch.pow(v, w)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _root_exponents(x: torch.Tensor) -> torch.Tensor:
    """Exponents that the compiler takes for a root or a reciprocal: 0.75,
    the literals that fp32 rounds to 0.5, -0.5 and -1, and a tensor of 0.5."""
    out = torch.empty([5, x.size(0)], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0)):
        v = x[tile]
        out[0, tile] = v**0.75
        out[1, tile] = v**0.5000000001
        out[2, tile] = v**-0.5000000001
        out[3, tile] = v**-1.00000000001
        out[4, tile] = v ** torch.full_like(v, 0.5)
    return out


# A tensor exponent that the compiler takes for a copy, for products and for
# a quotient, one a kernel: the PTX of a kernel with several powers has the
# body of a pow as long as one of them is left.
@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _tensor_exponent_one(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        v = x[tile]
        out[tile] = v ** torch.full_like(v, 1.0)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _tensor_exponent_two(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        v = x[tile]
        out[tile] = v ** torch.full_like(v, 2.0)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _tensor_exponent_three(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        v = x[tile]
        out[tile] = v ** torch.full_like(v, 3.0)
    return out


@helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
def _tensor_exponent_minus_one(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        v = x[tile]
        out[tile] = v ** torch.full_like(v, -1.0)
    return out


def _statements(kernel: helion.Kernel, *dtypes: torch.dtype) -> list[str]:
    """The statements of ``kernel``'s device function that compute a value."""
    with cpu_render_target():
        bound = cpu_bind(kernel, tuple(torch.empty(64, dtype=d) for d in dtypes))
        body = kernel_body(bound.to_code(bound.config_spec.default_config()))
    return re.findall(r"^\s+v_\d+ = (.*)$", body, flags=re.MULTILINE)


@pytest.mark.parametrize(
    ("dtype", "element"),
    [(torch.float32, "Float32"), (torch.float64, "Float64")],
    ids=["float32", "float64"],
)
def test_the_operands_of_a_power_are_dsl_values(
    dtype: torch.dtype, element: str
) -> None:
    """The base is a name in the handler, of a number as of a value: it is
    converted in either case, a value to the type it has.  The exponent is
    one plus zero times whether the block index differs from itself:
    itself, as a value that the compiler does not know."""
    powers = [s for s in _statements(_powers, dtype, dtype) if " ** " in s]
    assert powers == [
        power_expression("v_0", "w", element),
        power_expression("v_2", "w", element),
        power_expression("v", "v_4", element),
        power_expression("v", "w", element),
    ]
    assert power_expression("v", "w") == (
        "cutlass.Float32(v) ** (cutlass.Float32(w) + cutlass.Float32(operator.ne("
        "cutlass.Float32(cute.arch.block_idx()[0]), "
        "cutlass.Float32(cute.arch.block_idx()[0]))) * 0.0)"
    )


def test_a_16_bit_power_is_an_fp32_one() -> None:
    """The lowering computes a 16-bit power in fp32, from operands in the
    dtype, and rounds it once: the operands are converted to fp32."""
    assert _statements(_powers, torch.float16, torch.float16)[:8] == [
        "1.5",
        "cutlass.Float32(w)",
        power_expression("v_0", "v_1"),
        "cutlass.Float16(v_2)",
        "3.0",
        "cutlass.Float32(w)",
        power_expression("v_4", "v_5"),
        "cutlass.Float16(v_6)",
    ]


_ROOT_OR_RECIPROCAL = re.compile(r"^\s*(sqrt|rsqrt)\.|^\s*rcp\.rn\.", re.MULTILINE)
# libdevice's pow, which the compiler inlines, evaluates its polynomials with
# fused multiply-adds; a root, a quotient and a product have none.
_POW_BODY = "fma.rn.f32"


def test_a_power_by_a_root_exponent_compiles_to_a_pow(tmp_path: Path) -> None:
    """Compiled for sm_100a, ``x ** 0.75`` was ``sqrt(sqrt(x)) * sqrt(x)``,
    the literals that round to 0.5, -0.5 and -1 and the tensor of 0.5 were
    ``sqrt``, ``rsqrt`` and ``rcp``."""
    ptx = offline_ptx(_root_exponents, (torch.ones(64),), tmp_path)
    assert _ROOT_OR_RECIPROCAL.search(ptx) is None
    assert _POW_BODY in ptx


@pytest.mark.parametrize(
    "kernel",
    [
        _tensor_exponent_one,
        _tensor_exponent_two,
        _tensor_exponent_three,
        _tensor_exponent_minus_one,
    ],
    ids=["1", "2", "3", "-1"],
)
def test_a_power_by_a_product_exponent_compiles_to_a_pow(
    kernel: helion.Kernel, tmp_path: Path
) -> None:
    """Tensor exponents of 1, 2, 3 and -1 were a copy, ``x * x``,
    ``x * x * x`` and a reciprocal; eager's kernel for a tensor exponent is
    ``pow``."""
    ptx = offline_ptx(kernel, (torch.ones(64),), tmp_path)
    assert _ROOT_OR_RECIPROCAL.search(ptx) is None
    assert _POW_BODY in ptx


def test_the_reference_instructions_name_the_folds(tmp_path: Path) -> None:
    """What the two tests above look for is in the PTX of the functions
    themselves: a root where the kernel calls one, and no fused
    multiply-add in a kernel without a ``pow``."""

    @helion.kernel(backend="cute", static_shapes=True, autotune_effort="none")
    def roots(x: torch.Tensor) -> torch.Tensor:
        out = torch.empty([3, x.size(0)], dtype=x.dtype, device=x.device)
        for tile in hl.tile(x.size(0)):
            v = x[tile]
            out[0, tile] = torch.sqrt(v)
            out[1, tile] = torch.rsqrt(v)
            out[2, tile] = v * v
        return out

    ptx = offline_ptx(roots, (torch.ones(64),), tmp_path)
    assert sorted(set(_ROOT_OR_RECIPROCAL.findall(ptx))) == ["rsqrt", "sqrt"]
    assert _POW_BODY not in ptx


def test_offline_ptx_keeps_the_ptx_of_its_own_compile_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The SDK's default compile options are one object for every compile
    of the process that passes no options, and a dump that is switched on
    in them stays on.  A compile after ``offline_ptx`` keeps no PTX: none is
    written into the SDK's dump directory (by default the working directory
    of the process, a checkout's root under pytest).  The helper's own dump
    goes where it is told, a directory with a space in its name too."""
    dump = tmp_path / "dump files"
    default = tmp_path / "default"
    dump.mkdir()
    default.mkdir()
    args = (torch.ones(64),)
    assert offline_ptx(_root_exponents, args, dump)
    launches: list[tuple[object, tuple[int, ...], tuple[torch.Tensor, ...]]] = []
    blocks: list[tuple[int, ...]] = []

    def record(
        entry: object,
        grid: tuple[int, ...],
        *tensors: torch.Tensor,
        block: tuple[int, ...],
    ) -> None:
        launches.append((entry, grid, tensors))
        blocks.append(block)

    monkeypatch.setattr(CuTeDSL._get_dsl().envar, "dump_dir", str(default))
    with cpu_target(forbid_native=False):
        name = _root_exponents.name
        module = load_generated_module(dump / f"{name}_generated.py")
        getattr(module, name)(*args, _launcher=record)
        ((entry, grid, tensors),) = launches
        assert compile_launch(entry, grid, tensors, blocks[0])
    assert not list(default.iterdir())


def _power_beside_a_stepped_inner_grid(
    x: torch.Tensor, out: torch.Tensor, n: int, e: int
) -> torch.Tensor:
    for j in hl.grid(x.size(0)):
        out[j] = x[j] ** n
        for i in hl.grid(0, e, n):
            out[j] = out[j] + i
    return out


def test_the_exponents_zero_reads_no_thread_axis() -> None:
    """The zero in a power's exponent reads the block index, which no launch
    analysis takes for a use of a thread axis.  The inner grid sizes a launch
    axis by an argument and the body has a barrier: the kernel renders with
    one thread on that axis, as without the power; a read of the thread index
    would launch the axis wide, and the barrier would refuse the kernel."""
    kernel = helion.kernel(
        _power_beside_a_stepped_inner_grid,
        backend="cute",
        static_shapes=True,
        autotune_effort="none",
    )
    x = torch.empty(8, dtype=torch.float32)
    with cpu_render_target():
        bound = cpu_bind(kernel, (x, torch.empty_like(x), 2, 6))
        code = bound.to_code(bound.config_spec.default_config())
    body = kernel_body(code)
    assert "cute.arch.sync_threads()" in body
    assert "cute.arch.thread_idx()" not in body
    assert ", n, e, block=(1, 1, 1))" in code
