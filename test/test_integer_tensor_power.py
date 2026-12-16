"""Powers of integers whose exponent is no literal.

Inductor multiplies out an integer tensor's power by a literal exponent and
sends every other integer power to a fallback kernel, a call into ATen,
which a Helion kernel cannot make.  These powers are lowered as eager's
kernel computes them (``powi``, ``aten/src/ATen/native/Pow.h``): square and
multiply over the bits of the exponent, wrapping as the dtype does, and for
a negative exponent 1, -1 or 0 by the base.  Eager refuses a negative scalar
exponent, and one that the dtype cannot hold, when the op is called: for an
argument of the kernel the host function makes those checks.

The tests read generated code, bound on the CPU, and call the generated
host function with a launcher that records; ``test_misc.py`` and
``test_pallas.py`` hold the values against eager.
"""

from __future__ import annotations

import math
import re
from typing import TYPE_CHECKING

import pytest
import torch

import helion
from helion import exc
from helion._testing import skipIfRefEagerMark
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import kernel_body
from helion._testing.host_checks import CHECK_RAISE
from helion._testing.host_checks import check_raises
from helion._testing.host_checks import count_launches
from helion._testing.host_checks import cute_code
from helion._testing.host_checks import host_checks
from helion._testing.triton_codegen import cpu_codegen as cpu_codegen
from helion._testing.triton_codegen import interpret_triton_selection
import helion.language as hl

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

pytestmark = [
    pytest.mark.cpu_only,
    skipIfRefEagerMark("reads generated source"),
]


def _tensor_exponent(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] ** y[tile]
    return out


def _power_of_two(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = 2 ** x[tile]
    return out


def _wrapped_bases(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([2, x.size(0)], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0)):
        v = x[tile]
        out[0, tile] = 300**v
        out[1, tile] = 257**v
    return out


def _wrapped_to_one(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = 257 ** x[tile]
    return out


def _literal_one(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = 1 ** x[tile]
    return out


def _flag_exponent(x: torch.Tensor, flag: bool) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] ** flag
    return out


def _flag_base(x: torch.Tensor, flag: bool) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = flag ** x[tile]
    return out


def _host_flag(x: torch.Tensor, n: int) -> torch.Tensor:
    out = torch.empty_like(x)
    big = n > 2
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] ** big + big ** x[tile]
    return out


def _flag_exponent_computed_in_the_loop(x: torch.Tensor, n: int) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] ** (n + n > 4)
    return out


def _flag_base_computed_in_the_loop(x: torch.Tensor, n: int) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = (n + n > 4) ** x[tile]
    return out


def _flag_of_a_tile(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] ** (tile.begin > 4)
    return out


def _sign(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = (-1) ** x[tile]
    return out


def _host_exponent(x: torch.Tensor, n: int) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        v = x[tile]
        out[tile] = v**n + (v + 1) ** n
    return out


def _host_variable(x: torch.Tensor, n: int) -> torch.Tensor:
    out = torch.empty_like(x)
    m = n - 2
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] ** m + m ** x[tile]
    return out


def _exponent_computed_in_the_loop(x: torch.Tensor, n: int) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] ** (n - 2)
    return out


def _base_computed_in_the_loop(x: torch.Tensor, n: int) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = (n + n) ** x[tile]
    return out


def _descending_loop(x: torch.Tensor, n: int, start: int) -> torch.Tensor:
    out = torch.zeros_like(x)
    for tile in hl.tile(x.size(0)):
        for _ in hl.grid(start, -1, -1):
            out[tile] = out[tile] + x[tile] ** n
    return out


def _descending_top_level_loop(x: torch.Tensor, n: int) -> torch.Tensor:
    out = torch.zeros_like(x)
    for i in hl.grid(x.size(0) - 1, -1, -1):
        out[i] = x[i] ** n
    return out


def _loop_of_an_argument_step(x: torch.Tensor, n: int, step: int) -> torch.Tensor:
    out = torch.zeros_like(x)
    for i in hl.grid(0, x.size(0), step):
        out[i] = x[i] ** n
    return out


def _second_loop(x: torch.Tensor, n: int) -> tuple[torch.Tensor, torch.Tensor]:
    doubled = torch.empty_like(x)
    power = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        doubled[tile] = x[tile] * 2
    for tile in hl.tile(x.size(0)):
        power[tile] = x[tile] ** n
    return doubled, power


def _under_a_branch(x: torch.Tensor, n: int) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        if x[tile].sum() > 0:
            out[tile] = x[tile] ** n
        else:
            out[tile] = x[tile]
    return out


def _guarded(x: torch.Tensor, n: int) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        if n >= 0:
            out[tile] = x[tile] ** n
        else:
            out[tile] = x[tile]
    return out


def _nested_loops(x: torch.Tensor, n: int) -> torch.Tensor:
    out = torch.empty_like(x)
    for rows in hl.tile(x.size(0)):
        for columns in hl.tile(x.size(1)):
            out[rows, columns] = x[rows, columns] ** n
    return out


def _counted_loop(x: torch.Tensor, n: int, count: int) -> torch.Tensor:
    out = torch.zeros_like(x)
    for rows in hl.tile(x.size(0)):
        for columns in hl.tile(count):
            out[rows, columns] = x[rows, columns] ** n
    return out


def _counted_loops(x: torch.Tensor, n: int, rows: int, columns: int) -> torch.Tensor:
    out = torch.zeros_like(x)
    for i in hl.tile(rows):
        for j in hl.tile(columns):
            out[i, j] = x[i, j] ** n
    return out


def _loop_within_a_tile(x: torch.Tensor, n: int) -> torch.Tensor:
    out = torch.zeros_like(x)
    for outer in hl.tile(x.size(0)):
        for inner in hl.tile(outer.begin, outer.end):
            out[inner] = x[inner] ** n
    return out


def _loop_from_to(x: torch.Tensor, n: int, lo: int, hi: int) -> torch.Tensor:
    out = torch.zeros_like(x)
    for tile in hl.tile(lo, hi):
        out[tile] = x[tile] ** n
    return out


def _loop_of_a_computed_range(
    x: torch.Tensor, ends: torch.Tensor, n: int
) -> torch.Tensor:
    out = torch.zeros_like(x)
    for row in hl.grid(x.size(0)):
        for columns in hl.tile(ends[row]):
            out[row, columns] = x[row, columns] ** n
    return out


def _powers_in_two_loops(x: torch.Tensor, n: int, p: int) -> torch.Tensor:
    out = torch.zeros_like(x)
    for rows in hl.tile(x.size(0)):
        first = x[rows, 0] ** n
        for columns in hl.tile(x.size(1)):
            out[rows, columns] = x[rows, columns] ** p + first[:, None]
    return out


def _element_powers_read_before_the_store(x: torch.Tensor, n: int) -> torch.Tensor:
    out = torch.zeros([6, x.size(0)], dtype=torch.float64, device=x.device)
    for i in hl.grid(x.size(0)):
        out[0, i] = x[i] ** n
        out[1, i] = (x[i] ** n) // 2
        out[2, i] = (x[i] ** n) >> 1
        out[3, i] = torch.where(x[i] ** n > 0, 1, 0)
        out[4, i] = (x[i] ** n) * 0.5
        out[5, i] = (n ** x[i]) // 2
    return out


def _checks(scalar: str, limit: int | None = None, reached: str = "") -> list[str]:
    """The conditions on which the host function raises for an integer power
    by ``scalar``, in eager's order: a negative exponent, one that int64
    cannot hold, one that the dtype (of largest value ``limit``) cannot
    hold; each only when the loops around the power have an iteration
    (``reached``)."""
    conditions = [f"{scalar} < 0", f"{scalar} > {2**63 - 1}"]
    if limit is not None:
        conditions.append(f"{scalar} > {limit}")
    return [f"{reached} and {check}" if reached else check for check in conditions]


def _cube(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] ** 3
    return out


def _first_power(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] ** 1
    return out


def _host_base(x: torch.Tensor, n: int) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = n ** x[tile]
    return out


def _base_of_flags(x: torch.Tensor, n: int) -> torch.Tensor:
    out = torch.empty([x.size(0)], dtype=torch.int64, device=x.device)
    for tile in hl.tile(x.size(0)):
        out[tile] = n ** x[tile]
    return out


def _base_of_flags_under_a_branch(x: torch.Tensor, n: int) -> torch.Tensor:
    out = torch.zeros([x.size(0)], dtype=torch.int64, device=x.device)
    for tile in hl.tile(x.size(0)):
        if x[tile].sum() > 0:
            out[tile] = n ** x[tile]
    return out


def _uint64_base_of_flags(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([x.size(0)], dtype=torch.int64, device=x.device)
    for tile in hl.tile(x.size(0)):
        out[tile] = 9223372036854775808 ** x[tile]
    return out


def _loop_scalar(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] ** tile.begin
    return out


def _float_power(x: torch.Tensor, n: int) -> torch.Tensor:
    out = torch.empty_like(x, dtype=torch.float32)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile].to(torch.float32) ** n
    return out


def _bool_base(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = True ** x[tile]
    return out


def _kernel(fn: Callable[..., torch.Tensor], backend: str) -> helion.Kernel:
    return helion.kernel(
        fn, backend=backend, static_shapes=True, autotune_effort="none"
    )


def _statements(code: str) -> list[str]:
    """The statements of a device function that compute a value."""
    return re.findall(r"^\s+v_\d+ = (.*)$", code, flags=re.MULTILINE)


def _triton_code(fn: Callable[..., torch.Tensor], *args: object) -> str:
    """``fn``'s Triton module; call it under the ``cpu_codegen`` fixture."""
    bound = _kernel(fn, "triton")._bind_isolated(args)
    return bound.to_code(bound.config_spec.default_config())


@skipUnlessBackends(["triton"])
def test_triton_tensor_exponent_squares_and_multiplies(cpu_codegen: None) -> None:
    """One select a bit of the exponent, of the product with the base's
    next square; a uint8 exponent has eight bits and no sign."""
    x = torch.empty(64, dtype=torch.uint8)
    statements = _statements(_triton_code(_tensor_exponent, x, x))
    assert statements[:13] == [
        "tl.full([], 0, tl.uint8)",
        "tl.cast(v_0, tl.uint8)",
        "tl.full([], 1, tl.uint8)",
        "tl.cast(v_2, tl.uint8)",
        "load_1 & v_3",
        "v_4 != v_1",
        "tl.where(v_5, load, v_3)",
        "load_1 >> v_3",
        "load * load",
        "v_7 & v_3",
        "v_9 != v_1",
        "v_6 * v_8",
        "tl.where(v_10, v_11, v_6)",
    ]
    assert len(statements) == 7 + 6 * 7
    assert sum(" >> " in statement for statement in statements) == 7
    assert sum(" * " in statement for statement in statements) == 14
    assert statements[-1] == "tl.where(v_46, v_47, v_42)"


@skipUnlessBackends(["triton"])
def test_triton_negative_tensor_exponent_goes_by_the_base(cpu_codegen: None) -> None:
    """A signed exponent has one bit less, and a negative one selects 1 for
    a base of 1, 1 or -1 by its lowest bit for a base of -1, else 0."""
    x = torch.empty(64, dtype=torch.int8)
    statements = _statements(_triton_code(_tensor_exponent, x, x))
    assert len(statements) == 7 + 6 * 6 + 9
    assert statements[-9:] == [
        "tl.full([], -1, tl.int8)",
        "tl.cast(v_43, tl.int8)",
        "load == v_3",
        "load == v_44",
        "tl.where(v_5, v_44, v_3)",
        "tl.where(v_46, v_47, v_1)",
        "tl.where(v_45, v_3, v_48)",
        "load_1 < v_1",
        "tl.where(v_50, v_49, v_42)",
    ]


@skipUnlessBackends(["triton"])
def test_triton_number_base_squares_are_constants(cpu_codegen: None) -> None:
    """The squares of a number base are computed when the kernel is
    compiled, wrapped as the dtype wraps them: 2, 4 and 16 for an int8
    ``2 ** x``, whose next square is zero, as is the power for any higher
    bit of the exponent, and for a negative one."""
    x = torch.empty(64, dtype=torch.int8)
    assert _statements(_triton_code(_power_of_two, x)) == [
        "tl.full([], 0, tl.int8)",
        "tl.cast(v_0, tl.int8)",
        "tl.full([], 1, tl.int8)",
        "tl.cast(v_2, tl.int8)",
        "tl.full([], 2, tl.int8)",
        "tl.cast(v_4, tl.int8)",
        "load & v_3",
        "v_6 != v_1",
        "tl.where(v_7, v_5, v_3)",
        "load >> v_3",
        "tl.full([], 4, tl.int8)",
        "tl.cast(v_10, tl.int8)",
        "v_9 & v_3",
        "v_12 != v_1",
        "tl.cast(v_8 * v_11, tl.int8)",
        "tl.where(v_13, v_14, v_8)",
        "v_9 >> v_3",
        "tl.full([], 16, tl.int8)",
        "tl.cast(v_17, tl.int8)",
        "v_16 & v_3",
        "v_19 != v_1",
        "tl.cast(v_15 * v_18, tl.int8)",
        "tl.where(v_20, v_21, v_15)",
        "v_16 >> v_3",
        "v_23 != v_1",
        "tl.where(v_24, v_1, v_22)",
        "load < v_1",
        "tl.where(v_26, v_1, v_25)",
    ]
    # A base wraps to the dtype as a tensor operand does: 300 is 44 to an
    # int8 tensor, whose square is -112.
    statements = _statements(_triton_code(_wrapped_bases, x))
    assert [s for s in statements if s.startswith("tl.full(")][:4] == [
        "tl.full([], 0, tl.int8)",
        "tl.full([], 1, tl.int8)",
        "tl.full([], 44, tl.int8)",
        "tl.full([], -112, tl.int8)",
    ]
    # 257 is 1 to it, and the power is ones.  They are written over the
    # exponent, so that they have its shape: Inductor's fill for a literal
    # base of 1 is one constant, which not every backend can store.
    assert _statements(_triton_code(_wrapped_to_one, x)) == [
        "tl.full([], 0, tl.int8)",
        "tl.cast(v_0, tl.int8)",
        "tl.full([], 1, tl.int8)",
        "tl.cast(v_2, tl.int8)",
        "load & v_1",
        "v_4 | v_3",
    ]
    assert _statements(_triton_code(_literal_one, x)) == ["tl.full([], 1, tl.int8)"]
    # ``True`` is a base of 1 too, and is written over the exponent.
    assert _statements(_triton_code(_bool_base, x)) == _statements(
        _triton_code(_wrapped_to_one, x)
    )
    # The square of -1 is 1, and so is every later one: the lowest bit of
    # the exponent decides, of a negative exponent too.
    assert _statements(_triton_code(_sign, x)) == [
        "tl.full([], 0, tl.int8)",
        "tl.cast(v_0, tl.int8)",
        "tl.full([], 1, tl.int8)",
        "tl.cast(v_2, tl.int8)",
        "tl.full([], -1, tl.int8)",
        "tl.cast(v_4, tl.int8)",
        "load & v_3",
        "v_6 != v_1",
        "tl.where(v_7, v_5, v_3)",
    ]


@skipUnlessBackends(["cute"])
def test_cute_integer_power_constants_have_the_dtype() -> None:
    """The CuTe backend holds an int64 constant as a Python number, which
    the DSL would type Int32: each constant of the power is converted, so
    that the products have 64 bits and the squares are no Python integers
    (a chain of them has no bound)."""
    x = torch.empty(64, dtype=torch.int64)
    statements = _statements(kernel_body(cute_code(_power_of_two, x)))
    assert statements[:9] == [
        "0",
        "cutlass.Int64(v_0)",
        "1",
        "cutlass.Int64(v_2)",
        "2",
        "cutlass.Int64(v_4)",
        "load & v_3",
        "operator.ne(v_6, v_1)",
        "v_5 if v_7 else v_3",
    ]
    constants = [s for s in statements if re.fullmatch(r"-?\d+", s)]
    assert constants == ["0", "1", "2", "4", "16", "256", "65536", "4294967296"]
    products = [s for s in statements if " * " in s]
    assert len(products) == 5
    assert all(re.fullmatch(r"v_\d+ \* v_\d+", s) for s in products)

    statements = _statements(kernel_body(cute_code(_tensor_exponent, x, x)))
    assert len(statements) == 7 + 6 * 62 + 9
    assert statements[-2:] == ["operator.lt(load_1, v_1)", "v_385 if v_386 else v_378"]


@skipUnlessBackends(["triton"])
def test_triton_host_exponent_is_checked_by_the_host_function(
    cpu_codegen: None, tmp_path: Path
) -> None:
    """Eager raises for a negative scalar exponent of an integer tensor and
    for one that the dtype cannot hold, when the power is called.  The
    kernel has the argument's value then too, and device code cannot raise:
    the host function checks it before the launch, once for two powers."""
    x = torch.zeros(64, dtype=torch.int8)
    code = _triton_code(_host_exponent, x, 3)
    assert host_checks(code) == _checks("n", 127)
    assert check_raises(code)[0] < code.index("_launcher(_helion")
    assert count_launches(code, _host_exponent, tmp_path, x, 3) == 1
    assert count_launches(code, _host_exponent, tmp_path, x, 127) == 1
    with pytest.raises(RuntimeError, match="^Integers to negative integer powers"):
        count_launches(code, _host_exponent, tmp_path, x, -1)
    with pytest.raises(RuntimeError, match="type int8_t without overflow$"):
        count_launches(code, _host_exponent, tmp_path, x, 128)

    # Eager converts the exponent to int64 first, and names that type for
    # one it cannot hold, whatever the tensor's dtype.
    wide = torch.zeros(64, dtype=torch.int64)
    for tensor in (x, wide):
        code = _triton_code(_host_exponent, tensor, 3)
        with pytest.raises(RuntimeError, match="type int64_t without overflow$"):
            count_launches(code, _host_exponent, tmp_path, tensor, 2**63)
    assert count_launches(code, _host_exponent, tmp_path, wide, 2**63 - 1) == 1
    # The checks are made in the order the program reaches the powers: the
    # one before a nested loop first.
    grid = torch.zeros(8, 8, dtype=torch.int8)
    code = _triton_code(_powers_in_two_loops, grid, 3, 3)
    assert host_checks(code) == [*_checks("n", 127), *_checks("p", 127)]
    with pytest.raises(RuntimeError, match="^Integers to negative integer powers"):
        count_launches(code, _powers_in_two_loops, tmp_path, grid, -1, 200)
    with pytest.raises(RuntimeError, match="type int8_t without overflow$"):
        count_launches(code, _powers_in_two_loops, tmp_path, grid, 200, -1)
    assert host_checks(_triton_code(_host_exponent, wide, 3)) == _checks("n")
    # A value that host code computes before the loop is the host's: it is
    # passed whole, and checked as the exponent.
    code = _triton_code(_host_variable, x, 3)
    assert host_checks(code) == _checks("m", 127)
    assert re.search(r"_launcher\(\w+, \(\d+,\), x, out, m, ", code)
    with pytest.raises(RuntimeError, match="^Integers to negative integer powers"):
        count_launches(code, _host_variable, tmp_path, x, 1)
    # The checks stand before the launch, whichever device loop asks.
    code = _triton_code(_second_loop, x, 3)
    assert host_checks(code) == _checks("n", 127)
    assert check_raises(code)[-1] < code.index("_launcher(_helion")
    with pytest.raises(RuntimeError, match="^Integers to negative integer powers"):
        count_launches(code, _second_loop, tmp_path, x, -1)
    # ... and for a power in a loop nested in one, which the launch reaches.
    grid = torch.zeros(8, 8, dtype=torch.int8)
    assert host_checks(_triton_code(_nested_loops, grid, 3)) == _checks("n", 127)
    # A base wraps, as a tensor operand does.
    assert host_checks(_triton_code(_host_base, x, 3)) == []
    # ... except under a bool tensor: a base that int64 cannot hold is a
    # uint64 scalar, which eager does not promote a bool tensor with.
    flags = torch.zeros(64, dtype=torch.bool)
    code = _triton_code(_base_of_flags, flags, 3)
    assert host_checks(code) == [f"n > {2**63 - 1}"]
    assert count_launches(code, _base_of_flags, tmp_path, flags, 2**63 - 1) == 1
    assert count_launches(code, _base_of_flags, tmp_path, flags, -(2**63)) == 1
    with pytest.raises(RuntimeError, match="^Promotion for uint16, uint32, uint64"):
        count_launches(code, _base_of_flags, tmp_path, flags, 2**63)
    # Triton types an int argument that fits as int32: the kernel converts
    # it, so that the squares of a base have the 64 bits of the tensor.
    assert "tl.cast(n, tl.int64)" in _statements(_triton_code(_host_base, wide, 3))
    assert "tl.cast(n, tl.int64)" in _statements(_triton_code(_host_exponent, wide, 3))


@skipUnlessBackends(["triton"])
def test_triton_host_check_is_made_when_the_power_is_reached(
    cpu_codegen: None, tmp_path: Path
) -> None:
    """Eager raises when it reaches the power, which takes an iteration of
    every loop around it: the host function makes the check when the sizes
    of those loops are positive, and not at all for a loop that is known to
    be empty."""
    grid = torch.zeros(8, 8, dtype=torch.int8)
    code = _triton_code(_counted_loop, grid, 3, 8)
    assert host_checks(code) == _checks("n", 127, "count > 0")
    assert count_launches(code, _counted_loop, tmp_path, grid, -1, 0) == 1
    assert count_launches(code, _counted_loop, tmp_path, grid, 200, -3) == 1
    with pytest.raises(RuntimeError, match="^Integers to negative integer powers"):
        count_launches(code, _counted_loop, tmp_path, grid, -1, 8)
    with pytest.raises(RuntimeError, match="type int8_t without overflow$"):
        count_launches(code, _counted_loop, tmp_path, grid, 200, 1)

    # A nested loop is reached when the loops around it are too.
    code = _triton_code(_counted_loops, grid, 3, 8, 8)
    assert host_checks(code) == [
        f"rows > 0 and columns > 0 and ({check})" for check in _checks("n", 127)
    ]
    assert count_launches(code, _counted_loops, tmp_path, grid, -1, 0, 8) == 1
    assert count_launches(code, _counted_loops, tmp_path, grid, -1, 8, 0) == 1
    with pytest.raises(RuntimeError, match="^Integers to negative integer powers"):
        count_launches(code, _counted_loops, tmp_path, grid, -1, 8, 8)

    # A descending loop has an iteration when its extent is negative.
    x = torch.zeros(64, dtype=torch.int8)
    code = _triton_code(_descending_loop, x, 3, 3)
    assert host_checks(code) == _checks("n", 127, "1 + start > 0")
    assert count_launches(code, _descending_loop, tmp_path, x, -1, -1) == 1
    with pytest.raises(RuntimeError, match="^Integers to negative integer powers"):
        count_launches(code, _descending_loop, tmp_path, x, -1, 3)
    code = _triton_code(_descending_top_level_loop, x, 3)
    assert host_checks(code) == _checks("n", 127)

    code = _triton_code(_loop_from_to, x, 3, 8, 32)
    assert host_checks(code) == _checks("n", 127, "hi + -1 * lo > 0")
    assert count_launches(code, _loop_from_to, tmp_path, x, -1, 8, 8) == 1
    with pytest.raises(RuntimeError, match="^Integers to negative integer powers"):
        count_launches(code, _loop_from_to, tmp_path, x, -1, 8, 9)

    # A tensor without elements: its loop has no iteration.
    empty = torch.zeros(0, dtype=torch.int8)
    code = _triton_code(_host_exponent, empty, 3)
    assert host_checks(code) == []
    assert count_launches(code, _host_exponent, tmp_path, empty, -1) == 1
    code = _triton_code(_nested_loops, torch.zeros(8, 0, dtype=torch.int8), 3)
    assert host_checks(code) == []


@skipUnlessBackends(["triton"])
def test_triton_output_without_helion_raises_too(
    cpu_codegen: None, tmp_path: Path
) -> None:
    """The checks raise the builtin, which the generated module imports under
    a name of its own: output without Helion's imports has them as well."""
    x = torch.zeros(64, dtype=torch.int8)
    bound = _kernel(_host_exponent, "triton")._bind_isolated((x, 3))
    code = bound.to_code(
        bound.config_spec.default_config(),
        options=helion.OutputCodeOptions(allow_helion_deps=False),
    )
    assert not re.search(r"^(import|from) helion", code, flags=re.MULTILINE)
    match = CHECK_RAISE.search(code)
    assert match is not None
    assert f"import builtins as {match.group(1)}" in code.splitlines()
    assert host_checks(code) == _checks("n", 127)
    assert count_launches(code, _host_exponent, tmp_path, x, 3) == 1
    with pytest.raises(RuntimeError, match="^Integers to negative integer powers"):
        count_launches(code, _host_exponent, tmp_path, x, -1)


@skipUnlessBackends(["cute"])
def test_cute_host_check_is_made_when_the_power_is_reached(tmp_path: Path) -> None:
    grid = torch.zeros(8, 8, dtype=torch.int8)
    code = cute_code(_counted_loop, grid, 3, 8)
    assert host_checks(code) == _checks("n", 127, "count > 0")
    assert count_launches(code, _counted_loop, tmp_path, grid, -1, 0) == 1
    with pytest.raises(RuntimeError, match="^Integers to negative integer powers"):
        count_launches(code, _counted_loop, tmp_path, grid, -1, 8)
    empty = torch.zeros(0, dtype=torch.int8)
    code = cute_code(_host_exponent, empty, 3)
    assert host_checks(code) == []
    assert count_launches(code, _host_exponent, tmp_path, empty, -1) == 1


@skipUnlessBackends(["cute"])
def test_cute_host_exponent_is_checked_by_the_host_function(tmp_path: Path) -> None:
    x = torch.zeros(64, dtype=torch.int8)
    code = cute_code(_host_exponent, x, 3)
    assert host_checks(code) == _checks("n", 127)
    assert check_raises(code)[0] < code.index("_launcher(_helion")
    assert count_launches(code, _host_exponent, tmp_path, x, 3) == 1
    with pytest.raises(RuntimeError, match="^Integers to negative integer powers"):
        count_launches(code, _host_exponent, tmp_path, x, -1)
    with pytest.raises(RuntimeError, match="type int8_t without overflow$"):
        count_launches(code, _host_exponent, tmp_path, x, 128)
    wide = torch.zeros(64, dtype=torch.int64)
    assert host_checks(cute_code(_host_exponent, wide, 3)) == _checks("n")
    # A base wraps, as a tensor operand does, and the checks are those of an
    # integer power: a float one has its own, and none for an integer
    # argument of an fp32 power, which holds every one.
    assert host_checks(cute_code(_host_base, x, 3)) == []
    assert host_checks(cute_code(_float_power, x, 3)) == []


# Elements whose square or fifth power leaves the dtype: 46341 ** 2 wraps to
# a negative int32 and 65536 ** 2 to 0; 16 ** 2 wraps to 0 in an int8 and a
# uint8, and 12 ** 2 to -112 in an int8.
_ELEMENTS = {
    torch.int32: [3, 16, 12, 181, 46341, 65536, -46341, 7],
    torch.int8: [3, 16, 12, 7, -5, 11, 2, 1],
    torch.uint8: [3, 16, 12, 7, 200, 15, 2, 1],
}


def _eager_element_powers(x: torch.Tensor, n: int) -> torch.Tensor:
    """``_element_powers_read_before_the_store`` as eager computes it,
    element by element: a Python int beside a 0-dim tensor leaves the
    tensor's dtype."""
    out = torch.zeros([6, x.size(0)], dtype=torch.float64)
    for i in range(x.size(0)):
        out[0, i] = x[i] ** n
        out[1, i] = (x[i] ** n) // 2
        out[2, i] = (x[i] ** n) >> 1
        out[3, i] = torch.where(x[i] ** n > 0, 1, 0)
        out[4, i] = (x[i] ** n) * 0.5
        out[5, i] = (n ** x[i]) // 2
    return out


@skipUnlessBackends(["triton"])
def test_triton_element_power_by_an_argument_wraps_as_the_element_does(
    cpu_codegen: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The power of an ``hl.grid`` element by an int argument, and of the
    argument by the element, is computed in the element's dtype, the dtype
    eager gives a tensor beside a Python int.  Inductor promotes the two
    0-dim operands to int64, where a square that leaves the element's dtype
    does not wrap: the store wraps it, and a division, a shift, a comparison
    or a product with a float that reads the power first would read another
    number.  The generated code, run in Triton's interpreter."""
    for dtype, values in _ELEMENTS.items():
        x = torch.tensor(values, dtype=dtype)
        name = str(dtype).removeprefix("torch.")
        code = _triton_code(_element_powers_read_before_the_store, x, 2)
        # The argument is read in the element's dtype, and neither operand
        # in an int64.
        assert f" = tl.cast(n, tl.{name})\n" in code, code
        assert not re.search(r"tl\.cast\((?:n|load(?:_\d+)?), tl\.int64\)", code), code
        for n in (2, 5):
            got = interpret_triton_selection(
                code, (x, n), tmp_path / f"{name}.py", monkeypatch
            )
            assert isinstance(got, torch.Tensor)
            assert torch.equal(got, _eager_element_powers(x, n)), (dtype, n, got)


@skipUnlessBackends(["cute"])
def test_cute_element_power_by_an_argument_is_in_the_elements_dtype() -> None:
    """As for Triton, by the code (the per-thread program of the CuTe tests
    loads no integers; ``test_misc.py`` holds the values on a device): each
    of the six powers converts the argument and the element to the
    element's dtype, and neither to an Int64."""
    names = {torch.int32: "Int32", torch.int8: "Int8", torch.uint8: "Uint8"}
    for dtype, values in _ELEMENTS.items():
        x = torch.tensor(values, dtype=dtype)
        body = kernel_body(cute_code(_element_powers_read_before_the_store, x, 2))
        assert body.count(f" = cutlass.{names[dtype]}(n)\n") == 6, body
        assert not re.search(r"cutlass\.Int64\((?:n|load(?:_\d+)?)\)", body), body


@skipUnlessBackends(["triton"])
def test_triton_refuses_what_eager_would_raise_for(cpu_codegen: None) -> None:
    """A scalar exponent computed in the device loop has no host check, and
    eager has no power of two bool operands."""
    x = torch.empty(64, dtype=torch.int32)
    with pytest.raises(exc.BackendUnsupported, match="computed in the device loop"):
        _triton_code(_loop_scalar, x)
    # ... also when the loop computes it from arguments: the kernel does that
    # arithmetic in their device types (int32 for an int that fits), and
    # the host function would check another value.
    for computed in (
        _exponent_computed_in_the_loop,
        _base_computed_in_the_loop,
        # A bool that the loop computes is such a scalar too.
        _flag_exponent_computed_in_the_loop,
        _flag_base_computed_in_the_loop,
    ):
        with pytest.raises(exc.BackendUnsupported, match="computed in the device loop"):
            _triton_code(computed, x, 3)
    with pytest.raises(exc.BackendUnsupported, match="computed in the device loop"):
        _triton_code(_flag_of_a_tile, x)
    # A power under a branch may not be reached, where eager does not raise:
    # the host function cannot make the checks for the launch.
    for branch in (_under_a_branch, _guarded):
        with pytest.raises(exc.BackendUnsupported, match="under a branch"):
            _triton_code(branch, x, 3)
    # ... and neither can it for a loop whose range the device loop computes.
    grid = torch.empty(8, 8, dtype=torch.int32)
    ends = torch.full([8], 4, dtype=torch.int32)
    with pytest.raises(exc.BackendUnsupported, match="range is computed there"):
        _triton_code(_loop_of_a_computed_range, grid, ends, 3)
    with pytest.raises(exc.BackendUnsupported, match="range is computed there"):
        _triton_code(_loop_within_a_tile, x, 3)
    # ... or for a loop whose step has no known sign.
    with pytest.raises(exc.BackendUnsupported, match="step is no number"):
        _triton_code(_loop_of_an_argument_step, x, 3, 2)
    flags = torch.empty(64, dtype=torch.bool)
    with pytest.raises(exc.InductorLoweringError, match="not implemented for 'Bool'"):
        _triton_code(_tensor_exponent, flags, flags)
    with pytest.raises(exc.InductorLoweringError, match="not implemented for 'Bool'"):
        _triton_code(_bool_base, flags)
    # A bool tensor by a bool that the loop computes is the tensor or ones by
    # that bool, lowered here for a bool that the kernel has before the loop
    # alone: the form never compiled on this backend, and is refused by name.
    for computed in (
        _flag_exponent_computed_in_the_loop,
        _flag_base_computed_in_the_loop,
    ):
        with pytest.raises(exc.BackendUnsupported, match="computed in the device loop"):
            _triton_code(computed, flags, 3)
    # A literal base that int64 cannot hold, with a bool tensor: eager's
    # error when the kernel is compiled.  An integer tensor wraps it.
    with pytest.raises(exc.InductorLoweringError, match="attempted to promote Bool"):
        _triton_code(_uint64_base_of_flags, flags)
    assert _statements(_triton_code(_uint64_base_of_flags, x))
    # ... and by an argument where the host function cannot tell whether
    # the power is reached.
    with pytest.raises(exc.BackendUnsupported, match="by a bool tensor under"):
        _triton_code(_base_of_flags_under_a_branch, flags, 3)


@skipUnlessBackends(["triton"])
@pytest.mark.parametrize("dtype", [torch.uint16, torch.uint32, torch.uint64], ids=str)
def test_triton_dtypes_without_a_power_are_refused_as_eager_refuses(
    cpu_codegen: None, dtype: torch.dtype
) -> None:
    """Eager has no power for uint16, uint32 and uint64 ("pow" not implemented
    for 'UInt16'), except by an exponent of 0 or 1, which it fills and
    copies, and of a base that is the number 1.  The powers that this
    lowering lets compile are refused for them: a tensor exponent, a number
    base, a scalar value.  A literal exponent compiled before, to the
    product wrapped in the dtype, and keeps its statements; ``True ** x``
    compiled before, to ones, and is ones."""
    x = torch.empty(64, dtype=dtype)
    narrow = str(dtype).removeprefix("torch.")
    assert _statements(_triton_code(_cube, x)) == [
        f"tl.cast(load * load, tl.{narrow})",
        f"tl.cast(v_0 * load, tl.{narrow})",
    ]
    refused = pytest.raises(
        exc.InductorLoweringError, match="not implemented for 'UInt"
    )
    with refused:
        _triton_code(_tensor_exponent, x, x)
    with refused:
        _triton_code(_power_of_two, x)
    assert _statements(_triton_code(_bool_base, x)) == [
        f"tl.full([], 0, tl.{narrow})",
        f"tl.cast(v_0, tl.{narrow})",
        f"tl.full([], 1, tl.{narrow})",
        f"tl.cast(v_2, tl.{narrow})",
        "load & v_1",
        "v_4 | v_3",
    ]
    # With an argument of the kernel eager's answer depends on its value (an
    # exponent of 0 or 1 and a base of 1 return): a refusal of the backend.
    for by_argument in (_host_exponent, _host_base):
        with pytest.raises(exc.BackendUnsupported, match="uint16, uint32 or uint64"):
            _triton_code(by_argument, x, 3)
    # ... which bind: a copy, ones, the tensor or ones by a flag, ones.
    assert _statements(_triton_code(_first_power, x)) == []
    assert _statements(_triton_code(_flag_exponent, x, True))
    assert _statements(_triton_code(_literal_one, x))


@skipUnlessBackends(["triton"])
def test_triton_bool_argument_is_an_exponent_of_one_bit(cpu_codegen: None) -> None:
    """A bool argument of the kernel is an exponent, or a base, of 0 or 1.
    It did not trace: PyTorch's reference of the power converts the scalar
    with ``int()``, a guard on the argument's value.  As an exponent it has
    one bit, is never negative and needs no check of the host function."""
    x = torch.empty(64, dtype=torch.int8)
    code = _triton_code(_flag_exponent, x, True)
    assert _statements(code) == [
        "tl.cast(flag, tl.int8)",
        "tl.full([], 0, tl.int8)",
        "tl.cast(v_1, tl.int8)",
        "tl.full([], 1, tl.int8)",
        "tl.cast(v_3, tl.int8)",
        "v_0 & v_4",
        "v_5 != v_2",
        "tl.where(v_6, load, v_4)",
    ]
    assert host_checks(code) == []
    assert "tl.cast(flag, tl.int8)" in _statements(_triton_code(_flag_base, x, True))
    # A bool computed before the loops is such a value of the host function.
    code = _triton_code(_host_flag, x, 3)
    assert "big = n > 2" in code
    assert host_checks(code) == []
    assert sum("tl.cast(big, tl.int8)" in s for s in _statements(code)) == 2
    # A bool tensor to it is the tensor or ones, eager's rows for 1 and 0,
    # and a bool base of a bool tensor is eager's error.
    flags = torch.empty(64, dtype=torch.bool)
    assert _statements(_triton_code(_flag_exponent, flags, True)) == [
        "tl.full([], True, tl.int1)",
        "tl.where(flag, load, v_0)",
    ]
    with pytest.raises(exc.InductorLoweringError, match="not implemented for 'Bool'"):
        _triton_code(_flag_base, flags, True)


@skipUnlessBackends(["cute"])
def test_cute_bool_argument_is_an_exponent_of_one_bit() -> None:
    x = torch.empty(64, dtype=torch.int8)
    code = cute_code(_flag_exponent, x, True)
    assert host_checks(code) == []
    # The flag, the constants 0 and 1, its one bit, and the select.
    statements = _statements(kernel_body(code))
    assert statements[0] == "cutlass.Int8(flag)"
    assert len(statements) == 8
    assert "cutlass.Int8(flag)" in _statements(
        kernel_body(cute_code(_flag_base, x, True))
    )
    flags = torch.empty(64, dtype=torch.bool)
    selected = _statements(kernel_body(cute_code(_flag_exponent, flags, True)))
    assert any(re.search(r"\bflag\b", statement) for statement in selected)
    with pytest.raises(exc.InductorLoweringError, match="not implemented for 'Bool'"):
        cute_code(_flag_base, flags, True)


@skipUnlessBackends(["cute"])
def test_cute_refuses_what_eager_would_raise_for() -> None:
    x = torch.empty(64, dtype=torch.int32)
    with pytest.raises(exc.BackendUnsupported, match="computed in the device loop"):
        cute_code(_loop_scalar, x)
    for computed in (
        _exponent_computed_in_the_loop,
        _base_computed_in_the_loop,
        _flag_exponent_computed_in_the_loop,
        _flag_base_computed_in_the_loop,
    ):
        with pytest.raises(exc.BackendUnsupported, match="computed in the device loop"):
            cute_code(computed, x, 3)
    for branch in (_under_a_branch, _guarded):
        with pytest.raises(exc.BackendUnsupported, match="under a branch"):
            cute_code(branch, x, 3)
    grid = torch.empty(8, 8, dtype=torch.int32)
    ends = torch.full([8], 4, dtype=torch.int32)
    with pytest.raises(exc.BackendUnsupported, match="range is computed there"):
        cute_code(_loop_of_a_computed_range, grid, ends, 3)
    with pytest.raises(exc.BackendUnsupported, match="range is computed there"):
        cute_code(_loop_within_a_tile, x, 3)
    flags = torch.empty(64, dtype=torch.bool)
    for computed in (
        _flag_exponent_computed_in_the_loop,
        _flag_base_computed_in_the_loop,
    ):
        with pytest.raises(exc.BackendUnsupported, match="computed in the device loop"):
            cute_code(computed, flags, 3)
    with pytest.raises(exc.InductorLoweringError, match="not implemented for 'Bool'"):
        cute_code(_tensor_exponent, flags, flags)
    with pytest.raises(exc.InductorLoweringError, match="attempted to promote Bool"):
        cute_code(_uint64_base_of_flags, flags)
    with pytest.raises(exc.BackendUnsupported, match="by a bool tensor under"):
        cute_code(_base_of_flags_under_a_branch, flags, 3)
    assert host_checks(cute_code(_base_of_flags, flags, 3)) == [f"n > {2**63 - 1}"]
    with pytest.raises(exc.InductorLoweringError, match="not implemented for 'Bool'"):
        cute_code(_bool_base, flags)


@skipUnlessBackends(["metal"])
def test_metal_bool_power_by_a_bool_of_the_loop_compiles() -> None:
    """The refusal of a bool tensor by a bool that the device loop computes
    is that of the backends on which the form never compiled, Triton and
    CuTe (``Backend.refuses_bool_power_by_loop_bool``).  Metal compiled the
    form and keeps it: eager has no check of such an exponent, and the power
    is the tensor or ones, selected by that bool.  An integer tensor by such
    a scalar has eager's checks, and stays refused."""
    flags = torch.empty(64, dtype=torch.bool)
    bound = cpu_bind(_kernel(_flag_exponent_computed_in_the_loop, "metal"), (flags, 3))
    code = bound.to_code(bound.config_spec.default_config())
    selected = [s for s in _statements(code) if re.search(r" if gt else ", s)]
    assert len(selected) == 1, code
    assert "metal.pow(" not in code, code
    x = torch.empty(64, dtype=torch.int32)
    with pytest.raises(exc.BackendUnsupported, match="computed in the device loop"):
        cpu_bind(_kernel(_flag_exponent_computed_in_the_loop, "metal"), (x, 3))


def _power_beside_a_stepped_inner_grid(x: torch.Tensor, n: int, e: int) -> torch.Tensor:
    out = torch.zeros_like(x)
    for j in hl.grid(x.size(0)):
        out[j] = x[j] ** n
        for i in hl.grid(0, e, n):
            out[j] = out[j] + i
    return out


_REPLACED = "is an argument `n` that the kernel also compares with a number"


@skipUnlessBackends(["triton"])
def test_triton_power_by_a_step_that_the_trace_replaced_is_refused(
    cpu_codegen: None, tmp_path: Path
) -> None:
    """An inner ``hl.grid(0, e, n)`` compares its step with 1 where it is
    traced, and bound at 1 the shape environment then holds ``n`` as 1: the
    device code would compute ``x ** 1`` at every call, and the checks read
    1.  The integer power is refused at bind, naming the argument, as it is
    without the host checks.  Bound at 2 the kernel checks each call's
    ``n``."""
    x = torch.zeros(8, dtype=torch.int8)
    with pytest.raises(exc.BackendUnsupported, match=_REPLACED):
        _triton_code(_power_beside_a_stepped_inner_grid, x, 1, 6)
    code = _triton_code(_power_beside_a_stepped_inner_grid, x, 2, 6)
    assert host_checks(code) == _checks("n", 127)
    fn = _power_beside_a_stepped_inner_grid
    assert count_launches(code, fn, tmp_path, x, 3, 6) == 1
    with pytest.raises(RuntimeError, match="^Integers to negative integer powers"):
        count_launches(code, fn, tmp_path, x, -1, 6)


@skipUnlessBackends(["cute"])
def test_cute_power_by_a_step_that_the_trace_replaced_is_refused(
    tmp_path: Path,
) -> None:
    """As under Triton: bound at 1 the integer power is refused, bound at 2
    the host function checks each call's ``n``."""
    x = torch.zeros(8, dtype=torch.int8)
    with pytest.raises(exc.BackendUnsupported, match=_REPLACED):
        cute_code(_power_beside_a_stepped_inner_grid, x, 1, 6)
    code = cute_code(_power_beside_a_stepped_inner_grid, x, 2, 6)
    assert host_checks(code) == _checks("n", 127)
    fn = _power_beside_a_stepped_inner_grid
    assert count_launches(code, fn, tmp_path, x, 3, 6) == 1
    with pytest.raises(RuntimeError, match="^Integers to negative integer powers"):
        count_launches(code, fn, tmp_path, x, -1, 6)


def _power_in_a_loop_of_a_stepped_extent(
    x: torch.Tensor, m: int, p: int
) -> torch.Tensor:
    out = torch.zeros_like(x)
    for j in hl.grid(m):
        out[j] = x[j] ** p
        for i in hl.grid(0, 6, m):
            out[j] = out[j] + i
    return out


@skipUnlessBackends(["triton"])
def test_triton_power_in_a_loop_whose_extent_the_trace_replaced_is_refused(
    cpu_codegen: None, tmp_path: Path
) -> None:
    """The loop around the power runs to ``m``, which an inner
    ``hl.grid(0, 6, m)`` compares with 1: bound at 1 the device code would
    run one iteration at every call, and is refused, naming ``m``.  Bound at
    2 the checks are made when the loop has an iteration, at each call's
    ``m``: at 0 eager reaches no power and the kernel launches."""
    x = torch.zeros(8, dtype=torch.int8)
    fn = _power_in_a_loop_of_a_stepped_extent
    with pytest.raises(exc.BackendUnsupported, match="is an argument `m` that"):
        _triton_code(fn, x, 1, 2)
    code = _triton_code(fn, x, 2, 2)
    assert host_checks(code) == _checks("p", 127, reached="m > 0")
    assert count_launches(code, fn, tmp_path, x, 0, -1) == 1
    with pytest.raises(RuntimeError, match="^Integers to negative integer powers"):
        count_launches(code, fn, tmp_path, x, 2, -1)


def _power_in_a_loop_of_a_floored_float(
    x: torch.Tensor, s: float, p: int
) -> torch.Tensor:
    out = torch.zeros_like(x)
    for j in hl.grid(math.floor(s)):
        out[j] = x[j] ** p
    return out


@skipUnlessBackends(["triton"])
def test_triton_reach_of_a_floored_float_names_the_floor(
    cpu_codegen: None, tmp_path: Path
) -> None:
    """The loop around the power runs ``math.floor(s)`` times for a float
    argument ``s``, and the check is made when that is positive.  The
    condition names the float's symbol as a float, so the floor stays: at
    ``s = 0.5`` the loop is empty, eager reaches no power and the kernel
    launches; at 2.5 the check raises eager's error."""
    x = torch.zeros(8, dtype=torch.int8)
    fn = _power_in_a_loop_of_a_floored_float
    code = _triton_code(fn, x, 2.5, 2)
    assert host_checks(code) == _checks("p", 127, reached="math.floor(s) > 0")
    assert count_launches(code, fn, tmp_path, x, 0.5, -1) == 1
    with pytest.raises(RuntimeError, match="^Integers to negative integer powers"):
        count_launches(code, fn, tmp_path, x, 2.5, -1)


def _base_beside_a_stepped_inner_grid(x: torch.Tensor, n: int, e: int) -> torch.Tensor:
    out = torch.zeros_like(x)
    for j in hl.grid(x.size(0)):
        out[j] = n ** x[j]
        for i in hl.grid(0, e, n):
            out[j] = out[j] + i
    return out


def _eager_base_beside_a_stepped_inner_grid(
    x: torch.Tensor, n: int, e: int, step: int
) -> torch.Tensor:
    out = torch.zeros_like(x)
    for j in range(x.size(0)):
        out[j] = n ** x[j] + sum(range(0, e, step))
    return out


@skipUnlessBackends(["triton"])
def test_triton_base_that_the_trace_replaced_is_refused(
    cpu_codegen: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The base of an integer power has no check, but the device code
    computes with it: bound at 1 beside an inner ``hl.grid(0, e, n)``, which
    holds ``n`` as 1, the kernel would compute ``1 ** x`` at every call, and
    is refused as the exponent is.  Bound at 2 it computes each call's
    ``n``."""
    x = torch.tensor([0, 1, 2, 3, 0, 1, 2, 3], dtype=torch.int8)
    fn = _base_beside_a_stepped_inner_grid
    with pytest.raises(exc.BackendUnsupported, match=_REPLACED):
        _triton_code(fn, x, 1, 6)
    code = _triton_code(fn, x, 2, 6)
    assert host_checks(code) == []
    for n in (2, 3):
        got = interpret_triton_selection(
            code, (x, n, 6), tmp_path / f"base_{n}.py", monkeypatch
        )
        assert torch.equal(got, _eager_base_beside_a_stepped_inner_grid(x, n, 6, n))


@skipUnlessBackends(["cute"])
def test_cute_base_that_the_trace_replaced_is_refused() -> None:
    """As under Triton: bound at 1 the power of the base ``n`` is refused."""
    x = torch.zeros(8, dtype=torch.int8)
    with pytest.raises(exc.BackendUnsupported, match=_REPLACED):
        cute_code(_base_beside_a_stepped_inner_grid, x, 1, 6)
    cute_code(_base_beside_a_stepped_inner_grid, x, 2, 6)


def _base_beside_a_literal_step(x: torch.Tensor, n: int, e: int) -> torch.Tensor:
    out = torch.zeros_like(x)
    for j in hl.grid(x.size(0)):
        out[j] = n ** x[j]
        for i in hl.grid(0, e, 2):
            out[j] = out[j] + i
    return out


def _base_beside_a_specialized_step(x: torch.Tensor, n: int, e: int) -> torch.Tensor:
    n = hl.specialize(n)
    out = torch.zeros_like(x)
    for j in hl.grid(x.size(0)):
        out[j] = n ** x[j]
        for i in hl.grid(0, e, n):
            out[j] = out[j] + i
    return out


@skipUnlessBackends(["triton"])
def test_triton_the_refusals_advice_computes_each_call(
    cpu_codegen: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The refusal of a replaced scalar advises a literal step or
    ``hl.specialize``.  Bound at 1, a kernel stepped by a literal computes a
    call at 3 with the same binding; one whose step is specialized binds
    again for 3, and each binding computes its own value."""
    x = torch.tensor([0, 1, 2, 3, 0, 1, 2, 3], dtype=torch.int8)
    with pytest.raises(exc.BackendUnsupported, match=r"hl\.specialize\(n\)"):
        _triton_code(_base_beside_a_stepped_inner_grid, x, 1, 6)
    code = _triton_code(_base_beside_a_literal_step, x, 1, 6)
    got = interpret_triton_selection(
        code, (x, 3, 6), tmp_path / "literal.py", monkeypatch
    )
    assert torch.equal(got, _eager_base_beside_a_stepped_inner_grid(x, 3, 6, 2))
    kernel = _kernel(_base_beside_a_specialized_step, "triton")
    first = kernel.bind((x, 1, 6))
    second = kernel.bind((x, 3, 6))
    assert first is not second
    for n, bound in ((1, first), (3, second)):
        code = bound.to_code(bound.config_spec.default_config())
        got = interpret_triton_selection(
            code, (x, n, 6), tmp_path / f"specialized_{n}.py", monkeypatch
        )
        assert torch.equal(got, _eager_base_beside_a_stepped_inner_grid(x, n, 6, n))


def _base_under_a_branch_in_a_stepped_extent(
    x: torch.Tensor, m: int, p: int
) -> torch.Tensor:
    out = torch.zeros_like(x)
    for j in hl.grid(m):
        if x[j] > 0:
            out[j] = p ** x[j]
        for i in hl.grid(0, 6, m):
            out[j] = out[j] + i
    return out


def _bool_base_in_a_stepped_extent(x: torch.Tensor, m: int, p: int) -> torch.Tensor:
    b = p > 3
    out = torch.zeros_like(x)
    for j in hl.grid(m):
        out[j] = b ** x[j]
        for i in hl.grid(0, 6, m):
            out[j] = out[j] + i
    return out


def _bool_exponent_in_a_stepped_extent(x: torch.Tensor, m: int, p: int) -> torch.Tensor:
    b = p > 3
    out = torch.zeros_like(x)
    for j in hl.grid(m):
        out[j] = x[j] ** b
        for i in hl.grid(0, 6, m):
            out[j] = out[j] + i
    return out


@skipUnlessBackends(["triton"])
def test_triton_scalar_without_a_check_in_a_replaced_extent_is_refused(
    cpu_codegen: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A base under a device `if`, a bool base and a bool exponent have no
    check, and the loop around them runs to `m`, which an inner
    ``hl.grid(0, 6, m)`` compares with 1: bound at 1 the device code would
    run one iteration at every call, and each is refused, naming `m`.  Bound
    at 2 the base under the `if` computes each call's rows."""
    x = torch.tensor([1, 2, 0, 1, 2, 0, 1, 2], dtype=torch.int8)
    for fn in (
        _base_under_a_branch_in_a_stepped_extent,
        _bool_base_in_a_stepped_extent,
        _bool_exponent_in_a_stepped_extent,
    ):
        with pytest.raises(exc.BackendUnsupported, match="is an argument `m` that"):
            _triton_code(fn, x, 1, 2)
    fn = _base_under_a_branch_in_a_stepped_extent
    code = _triton_code(fn, x, 2, 3)
    for m in (2, 3):
        got = interpret_triton_selection(
            code, (x, m, 3), tmp_path / f"branch_{m}.py", monkeypatch
        )
        want = torch.zeros_like(x)
        for j in range(m):
            if x[j] > 0:
                want[j] = 3 ** x[j]
            want[j] = want[j] + sum(range(0, 6, m))
        assert torch.equal(got, want), (m, got)


def _bool_of_the_replaced_argument(x: torch.Tensor, m: int, p: int) -> torch.Tensor:
    b = m > 3
    out = torch.zeros_like(x)
    for j in hl.grid(x.size(0)):
        out[j] = x[j] ** b
        for i in hl.grid(0, 1, m):
            out[j] = out[j] + i
    return out


def _base_in_an_argument_stepped_root(
    x: torch.Tensor, m: int, p: int, s: int
) -> torch.Tensor:
    out = torch.zeros_like(x)
    for j in hl.grid(0, m, s):
        out[j] = p ** x[j]
        for i in hl.grid(0, 1, m):
            out[j] = out[j] + i
    return out


def _base_in_an_argument_stepped_inner_loop(
    x: torch.Tensor, m: int, p: int, s: int
) -> torch.Tensor:
    out = torch.zeros_like(x)
    for j in hl.grid(x.size(0)):
        for _i2 in hl.grid(0, m, s):
            out[j] = out[j] + p ** x[j]
        for i in hl.grid(0, 1, m):
            out[j] = out[j] + i
    return out


@skipUnlessBackends(["triton"])
def test_triton_replaced_symbol_through_a_bool_or_a_stepped_loop_is_refused(
    cpu_codegen: None,
) -> None:
    """`b = m > 3` keeps `m` as traced (bound at 1 the shape environment's
    `m > 3` is False, and `x ** b` would compute 1 at every call), and a
    loop stepped by an argument runs to `m` from the root or inside the
    device loop: each is refused, naming `m`.  Bound at 2 they compile."""
    x = torch.tensor([1, 2, 0, 1, 2, 0, 1, 2], dtype=torch.int8)
    cases = (
        (_bool_of_the_replaced_argument, (x, 1, 2), (x, 2, 2)),
        (_base_in_an_argument_stepped_root, (x, 1, 3, 2), (x, 2, 3, 2)),
        (_base_in_an_argument_stepped_inner_loop, (x, 1, 3, 2), (x, 2, 3, 2)),
    )
    for fn, refused, compiled in cases:
        with pytest.raises(exc.BackendUnsupported, match="is an argument `m` that"):
            _triton_code(fn, *refused)
        assert "def _helion_" in _triton_code(fn, *compiled)
