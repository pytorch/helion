"""The floor division of an integer tensor narrower than int32 under Triton.

Inductor's Triton text for an integer floor division types its constants
int32, so the quotient of int8, uint8, int16 or uint16 operands was an int32
in the generated code.  A store wraps it to the buffer's dtype; an operation
that reads the quotient first (a shift, a comparison, another division)
computed with a number that did not wrap.  The quotient is converted to its
dtype, the dtype eager divides in.

An element beside a symbolic integer (an int argument, a loop's index) is
divided in int64 by another rule, which this conversion leaves alone
(``KNOWN_GAPS.md``,
``integer-element-with-a-symbolic-int-computed-in-int64``).

The tests run the generated code in Triton's CPU interpreter or read it;
``test_misc.py`` holds the GPU check.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

import pytest
import torch

import helion
from helion._testing import skipIfRefEagerMark
from helion._testing import skipUnlessBackends
from helion._testing.triton_codegen import cpu_codegen as cpu_codegen
from helion._testing.triton_codegen import interpret_triton_selection
import helion.language as hl

if TYPE_CHECKING:
    from pathlib import Path
    from typing import Any

    from helion.runtime.kernel import Kernel

pytestmark = [
    pytest.mark.cpu_only,
    skipUnlessBackends(["triton"]),
    skipIfRefEagerMark("reads or interprets generated source"),
]

# The dtype's ends first: the least number by -1 leaves a signed dtype, and
# a quotient near the greatest plus 100 leaves every one of them.
_VALUES = {
    torch.int8: [-128, 127, 100, 12, -100, 7, -1, 3],
    torch.uint8: [0, 255, 250, 12, 200, 7, 1, 3],
    torch.int16: [-(2**15), 2**15 - 1, 100, 12, -100, 7, -1, 3],
    torch.int32: [-(2**31), 2**31 - 1, 100, 12, -100, 7, -1, 3],
}
_DIVISORS = {
    torch.int8: [-1, 1, 3, -3, 1, -1, 3, 1],
    torch.uint8: [1, 1, 3, 3, 7, 1, 1, 2],
    torch.int16: [-1, 1, 3, -3, 1, -1, 3, 1],
    torch.int32: [-1, 1, 3, -3, 1, -1, 3, 1],
}


@helion.kernel(backend="triton", static_shapes=True, autotune_effort="none")
def _tile_quotients(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty([7, x.size(0)], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0)):
        out[0, tile] = x[tile] // -1
        out[1, tile] = ((x[tile] // 1) + 100) >> 1
        out[2, tile] = (x[tile] // -1) >> 1
        out[3, tile] = torch.where(x[tile] // -1 > 0, 1, 0)
        out[4, tile] = torch.where(x[tile] < 0, x[tile] // -1, x[tile]) >> 1
        out[5, tile] = (x[tile] // -1) // 2
        out[6, tile] = ((x[tile] // y[tile]) + 100) >> 1
    return out


@helion.kernel(backend="triton", static_shapes=True, autotune_effort="none")
def _element_quotients(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty([7, x.size(0)], dtype=x.dtype, device=x.device)
    for i in hl.grid(x.size(0)):
        out[0, i] = x[i] // -1
        out[1, i] = ((x[i] // 1) + 100) >> 1
        out[2, i] = (x[i] // -1) >> 1
        out[3, i] = torch.where(x[i] // -1 > 0, 1, 0)
        out[4, i] = torch.where(x[i] < 0, x[i] // -1, x[i]) >> 1
        out[5, i] = (x[i] // -1) // 2
        out[6, i] = ((x[i] // y[i]) + 100) >> 1
    return out


def _eager_quotients(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return torch.stack(
        [
            x // -1,
            ((x // 1) + 100) >> 1,
            (x // -1) >> 1,
            torch.where(x // -1 > 0, 1, 0).to(x.dtype),
            torch.where(x < 0, x // -1, x) >> 1,
            (x // -1) // 2,
            ((x // y) + 100) >> 1,
        ]
    )


@helion.kernel(backend="triton", static_shapes=True, autotune_effort="none")
def _tile_by_an_argument(x: torch.Tensor, n: int) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = (x[tile] // n) >> 1
    return out


@helion.kernel(backend="triton", static_shapes=True, autotune_effort="none")
def _element_by_an_argument(x: torch.Tensor, n: int) -> torch.Tensor:
    out = torch.empty_like(x)
    for i in hl.grid(x.size(0)):
        out[i] = (x[i] // n) >> 1
    return out


@helion.kernel(backend="triton", static_shapes=True, autotune_effort="none")
def _element_by_a_symbolic_bool(x: torch.Tensor, n: int) -> torch.Tensor:
    out = torch.empty_like(x)
    for i in hl.grid(x.size(0)):
        out[i] = ((x[i] // (n > 0)) + 100) >> 1
    return out


def _code(kernel: Kernel[Any], args: tuple[object, ...]) -> str:
    bound = kernel._bind_isolated(args)
    return bound.to_code(bound.config_spec.default_config())


def _converted_quotients(code: str, dtype: torch.dtype) -> list[str]:
    """The statements of ``code`` that convert the last value of Inductor's
    sequence, the select that is zero for a zero divisor, to ``dtype``."""
    name = str(dtype).removeprefix("torch.")
    return re.findall(
        rf"^ +(v_\d+) = tl\.where\(v_\d+, v_\d+, v_\d+\)\n +v_\d+ = tl\.cast\(\1, tl\.{name}\)$",
        code,
        re.MULTILINE,
    )


@pytest.mark.parametrize("dtype", list(_VALUES), ids=lambda d: str(d)[6:])
@pytest.mark.parametrize("kernel", [_tile_quotients, _element_quotients])
def test_a_quotient_read_before_the_store_wraps_as_its_dtype_does(
    cpu_codegen: None,
    kernel: Kernel[Any],
    dtype: torch.dtype,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    x = torch.tensor(_VALUES[dtype], dtype=dtype)
    y = torch.tensor(_DIVISORS[dtype], dtype=dtype)
    code = _code(kernel, (x, y))
    # Seven quotients are converted where the dtype is narrower than int32,
    # the second division of row 5 too; an int32 quotient is one already.
    converted = _converted_quotients(code, dtype)
    assert len(converted) == (8 if dtype != torch.int32 else 0), code
    got = interpret_triton_selection(
        code, (x, y), tmp_path / "quotients.py", monkeypatch
    )
    assert isinstance(got, torch.Tensor)
    assert torch.equal(got, _eager_quotients(x, y)), got


def test_a_tile_by_an_int_argument_is_divided_in_its_dtype(
    cpu_codegen: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    x = torch.tensor(_VALUES[torch.int8], dtype=torch.int8)
    code = _code(_tile_by_an_argument, (x, -1))
    assert len(_converted_quotients(code, torch.int8)) == 1, code
    got = interpret_triton_selection(code, (x, -1), tmp_path / "tile.py", monkeypatch)
    assert isinstance(got, torch.Tensor)
    assert torch.equal(got, (x // -1) >> 1), got


def test_an_element_by_an_int_argument_keeps_its_int64_quotient(
    cpu_codegen: None,
) -> None:
    """Inductor promotes an element and a symbolic integer to int64 before
    the division, the listed gap of every operation of the two: the quotient
    is no int32 that the sequence made, and is not converted here."""
    x = torch.tensor(_VALUES[torch.int8], dtype=torch.int8)
    code = _code(_element_by_an_argument, (x, -1))
    assert re.search(r" = tl\.cast\(load, tl\.int64\)\n", code), code
    assert not _converted_quotients(code, torch.int8), code


@pytest.mark.parametrize(
    "dtype", [torch.int8, torch.uint8, torch.int16], ids=lambda d: str(d)[6:]
)
def test_an_element_by_a_symbolic_bool_is_divided_in_its_dtype(
    cpu_codegen: None,
    dtype: torch.dtype,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A symbolic bool is declared a bool to Inductor, not an int64 as a
    symbolic integer is: the pair keeps the element's dtype, and the quotient
    is the int32 of the sequence, which is converted.  (A bool argument
    itself does not trace as a divisor; a comparison of an int argument is
    a symbolic bool that does.)"""
    x = torch.tensor(_VALUES[dtype], dtype=dtype)
    code = _code(_element_by_a_symbolic_bool, (x, 3))
    assert not re.search(r" = tl\.cast\(load, tl\.int64\)\n", code), code
    assert len(_converted_quotients(code, dtype)) == 1, code
    got = interpret_triton_selection(code, (x, 3), tmp_path / "flag.py", monkeypatch)
    assert isinstance(got, torch.Tensor)
    assert torch.equal(got, ((x // True) + 100) >> 1), got
