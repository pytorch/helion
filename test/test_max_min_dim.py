"""``torch.max(x, dim)`` and ``torch.min(x, dim)`` in device code.

Inductor lowers the pair of values and indices as one node with two
outputs (for a CUDA tensor of a dtype other than bool an arg-reduction
that carries the value, for a CPU tensor, as here, and for bool an
``amax`` beside an ``argmax``), which Helion's reduction lowering does not
take: every backend stopped with an internal error (for these tensors
``InductorLoweringError``, "too many values to unpack", and for a rolled
reduction "'tuple' object has no attribute 'dtype'").  The pair is now
traced as eager computes it (``_extremum_with_index``): an ``argmax`` or
``argmin``, then the element at that index, which is not the ``amax`` of a
row whose maximum is a zero of both signs; Pallas, whose argmax on a TPU
returned the last of equal maxima, refuses the pair instead
(``test_pallas.py``).  Triton's generated code runs on the CPU in
Triton's interpreter and has to give eager's values bit for bit (NaN as
NaN) and eager's indices, and it has to compile for an NVIDIA
GPU where this Triton can (the interpreter does not check the types of
loop-carried values); CuTe's has to render (the values are checked on the
GPU in ``test_reductions.py``).  Both have to keep a persistent reduction
persistent and roll a rolled one.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch

import helion
from helion._testing import cpu_render_target
from helion._testing import skipIfRefEagerMark
from helion._testing import skipUnlessBackends
from helion._testing.cpu_generated_code import bind_on_cpu
from helion._testing.cpu_generated_code import run_on_cpu
from helion._testing.floor_division import same_floats
from helion._testing.max_min_dim_kernels import extremum_rows
from helion._testing.max_min_dim_kernels import max_and_min_rows
from helion._testing.max_min_dim_kernels import max_down_columns
from helion._testing.max_min_dim_kernels import max_of_an_element
from helion._testing.max_min_dim_kernels import row_maximum
from helion._testing.triton_codegen import compile_ttgir
from helion._testing.triton_codegen import compiles_for_nvidia
from helion._testing.triton_codegen import cpu_codegen as cpu_codegen
from helion._utils import triton_is_available
import helion.language as hl
from helion.runtime.settings import _get_backend

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

    from helion.runtime.kernel import BoundKernel

pytestmark = [
    pytest.mark.cpu_only,
    skipIfRefEagerMark("executes generated code, which ref mode does not make"),
]


def _eager(fn: Callable[..., object], x: torch.Tensor) -> tuple[torch.Tensor, ...]:
    if fn is max_and_min_rows:
        high = torch.max(x, -1)
        low = torch.min(x, 1, keepdim=True)
        return high.values, high.indices, low.values, low.indices
    if fn is max_down_columns:
        return tuple(torch.max(x, 0))
    if fn is max_of_an_element:
        element = torch.max(x[2, 1], 0)
        return tuple(t.expand(x.size(0)).contiguous() for t in element)
    return (torch.max(x, -1).values,)


def _input(fn: Callable[..., object], dtype: torch.dtype) -> torch.Tensor:
    x = extremum_rows(dtype)
    if dtype == torch.bfloat16:
        # The values go through fp32 even when the index is already right.
        # Include both signs and put one extremum in the rolled tail.
        rows = torch.full((2, x.size(1)), -1.0, dtype=dtype)
        rows.view(torch.int16)[0, 1] = 1
        rows.view(torch.int16)[1, 19] = 3
        x = torch.cat((x, rows, -rows))
    return x.t().contiguous() if fn is max_down_columns else x


def _config(bound: BoundKernel, reduction_loop: int | None) -> helion.Config:
    """The default config, persistent (``None``) or rolled in chunks of
    ``reduction_loop``: 28 elements are a chunk and a masked tail."""
    config = bound.config_spec.default_config()
    if "reduction_loops" not in config.config:
        # The reduction of a 0-dim element has no reduction loop.
        assert reduction_loop is None, config
        return config
    return helion.Config(**{**config.config, "reduction_loops": [reduction_loop]})


def _check_loop(code: str, reduction_loop: int | None) -> None:
    """The generated code rolls the reduction exactly when asked to: a
    config's persistent reduction can be normalized into a rolled one."""
    assert ("for roffset_" in code) == (reduction_loop is not None), code


# Each kernel persistent and rolled in fp32 (special values), the one with
# both reductions also in int32 (ties of integers, no NaN checks), in bool
# (an argreduce of the int32 image) and in bfloat16 (special values), and
# the reduction of a 0-dim element (NaN), which has no reduction loop.
CASES = [
    *(
        (fn, torch.float32, loop)
        for fn in (max_and_min_rows, max_down_columns, row_maximum)
        for loop in (None, 16)
    ),
    *(
        (max_and_min_rows, dtype, loop)
        for dtype in (torch.int32, torch.bool, torch.bfloat16)
        for loop in (None, 16)
    ),
    (max_of_an_element, torch.float32, None),
]


@pytest.mark.skipif(not triton_is_available(), reason="Triton is required")
@skipUnlessBackends(["triton"])
@pytest.mark.parametrize(
    ("fn", "dtype", "reduction_loop"),
    CASES,
    ids=lambda value: getattr(value, "__name__", str(value)),
)
def test_triton_values_and_indices_match_eager(
    fn: Callable[..., object],
    dtype: torch.dtype,
    reduction_loop: int | None,
    cpu_codegen: None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    x = _input(fn, dtype)
    bound = bind_on_cpu("triton", fn, (x,))
    code = bound.to_code(_config(bound, reduction_loop))
    _check_loop(code, reduction_loop)
    # TileIR's Triton, which this test also runs under, compiles otherwise.
    if _get_backend() != "tileir" and compiles_for_nvidia((9, 0)):
        compile_ttgir(
            code, (x,), tmp_path / "compiled.py", capability=(9, 0), num_sm=132
        )
    if dtype == torch.bfloat16 and reduction_loop is not None:
        from triton.runtime.interpreter import InterpreterBuilder

        # Triton 3.8 and triton-xpu 3.7.2 lack the identity's builder.
        monkeypatch.delattr(InterpreterBuilder, "get_bf16", raising=False)
    actual = run_on_cpu("triton", code, (x,), tmp_path, monkeypatch)
    actual = actual if isinstance(actual, tuple) else (actual,)
    for got, expected in zip(actual, _eager(fn, x), strict=True):
        assert got.dtype == expected.dtype
        assert got.shape == expected.shape
        assert bool(same_floats(got, expected).all()), (got, expected)


@pytest.mark.skipif(not triton_is_available(), reason="Triton is required")
@skipUnlessBackends(["triton"])
def test_interpreted_bfloat16_subnormal_reductions(
    cpu_codegen: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def reductions(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        high = torch.empty(x.size(0), dtype=x.dtype, device=x.device)
        total = torch.empty(x.size(0), dtype=torch.float32, device=x.device)
        for rows in hl.tile(x.size(0)):
            high[rows] = torch.amax(x[rows, :], -1)
            total[rows] = torch.sum(x[rows, :], -1, dtype=torch.float32)
        return high, total

    tiny = 2.0**-133
    x = torch.tensor(
        [[-1, tiny], [-tiny, -2 * tiny], [tiny, 3 * tiny]], dtype=torch.bfloat16
    )
    bound = bind_on_cpu("triton", reductions, (x,))
    code = bound.to_code(bound.config_spec.default_config())
    high, total = run_on_cpu("triton", code, (x,), tmp_path, monkeypatch)
    assert torch.equal(high.view(torch.int16), x.amax(-1).view(torch.int16))
    assert torch.equal(total.view(torch.int32), x.float().sum(-1).view(torch.int32))


@skipUnlessBackends(["cute"])
@pytest.mark.parametrize("reduction_loop", [None, 16])
@pytest.mark.parametrize(
    "fn",
    [max_and_min_rows, max_down_columns, row_maximum],
    ids=lambda fn: fn.__name__,
)
def test_cute_renders(fn: Callable[..., object], reduction_loop: int | None) -> None:
    x = _input(fn, torch.float32)
    bound = bind_on_cpu("cute", fn, (x,))
    with cpu_render_target():
        code = bound.to_code(_config(bound, reduction_loop))
    _check_loop(code, reduction_loop)
    assert "argmax" in code
