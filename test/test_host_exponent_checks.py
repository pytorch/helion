"""A float power by an argument of the kernel that the dtype cannot hold.

Eager converts a scalar exponent to the dtype of the power and raises when
the dtype cannot hold it (``x_fp16 ** 1e5``: "value cannot be converted to
type c10::Half without overflow").  A literal is refused when the kernel is
compiled.  An argument has its value when the kernel is called, and device
code cannot raise: the kernel computed ``pow(x, inf)``.  The host function
makes eager's check before the launch.

The tests read generated code, bound on the CPU, and call the generated
host function with a launcher that records; ``test_misc.py`` and
``test_pallas.py`` hold the GPU and interpreter checks against eager.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import pytest
import torch

from helion._testing import skipIfRefEagerMark
from helion._testing import skipUnlessBackends
from helion._testing.host_checks import CHECK_RAISE
from helion._testing.host_checks import check_raises
from helion._testing.host_checks import count_launches
from helion._testing.host_checks import cute_code
from helion._testing.host_checks import cute_code_for_cuda
from helion._testing.host_checks import host_checks
from helion.autotuner.config_fragment import EnumFragment
import helion.language as hl

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = [
    pytest.mark.cpu_only,
    skipIfRefEagerMark("reads generated source"),
    # The Triton backend does not bind a power by an argument of the kernel.
    skipUnlessBackends(["cute"]),
]


def _float_exponent(x: torch.Tensor, p: float) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] ** p
    return out


def _integer_exponent(x: torch.Tensor, n: int) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        v = x[tile]
        out[tile] = v**n + (v * 2) ** n
    return out


def _float_base(x: torch.Tensor, p: float) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = p ** x[tile]
    return out


def _float_base_of_flags(x: torch.Tensor, p: float) -> torch.Tensor:
    out = torch.empty([x.size(0)], dtype=torch.float32, device=x.device)
    for tile in hl.tile(x.size(0)):
        out[tile] = p ** x[tile]
    return out


def _float_base_of_flags_under_a_branch(x: torch.Tensor, p: float) -> torch.Tensor:
    out = torch.zeros([x.size(0)], dtype=torch.float32, device=x.device)
    for tile in hl.tile(x.size(0)):
        if p > 0.0:
            out[tile] = p ** x[tile]
    return out


def _loop_scalar(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] ** tile.begin
    return out


def _argument_named_abs(abs: torch.Tensor, p: float) -> torch.Tensor:  # noqa: A002
    out = torch.empty_like(abs)
    for tile in hl.tile(abs.size(0)):
        out[tile] = abs[tile] ** p
    return out


def _argument_named_float(x: torch.Tensor, float: float) -> torch.Tensor:  # noqa: A002
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] ** float
    return out


def _argument_named_runtime_error(
    x: torch.Tensor,
    RuntimeError: float,  # noqa: A002
) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] ** RuntimeError
    return out


def _guarded(x: torch.Tensor, p: float) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        if p < 1000.0:
            out[tile] = x[tile] ** p
        else:
            out[tile] = x[tile]
    return out


def _nested_loops(x: torch.Tensor, p: float) -> torch.Tensor:
    out = torch.empty_like(x)
    for rows in hl.tile(x.size(0)):
        for columns in hl.tile(x.size(1)):
            out[rows, columns] = x[rows, columns] ** p
    return out


def _counted_loop(x: torch.Tensor, p: float, count: int) -> torch.Tensor:
    out = torch.zeros_like(x)
    for rows in hl.tile(x.size(0)):
        for columns in hl.tile(count):
            out[rows, columns] = x[rows, columns] ** p
    return out


def _loop_of_a_computed_range(
    x: torch.Tensor, ends: torch.Tensor, p: float
) -> torch.Tensor:
    out = torch.zeros_like(x)
    for row in hl.grid(x.size(0)):
        for columns in hl.tile(ends[row]):
            out[row, columns] = x[row, columns] ** p
    return out


def _tunable_of_the_loop(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        e = hl.register_tunable("e", EnumFragment(choices=(70000.0, 1.5)))
        out[tile] = x[tile] ** e
    return out


def _copied_exponent(x: torch.Tensor, p: float) -> torch.Tensor:
    out = torch.empty_like(x)
    for rows in hl.tile(x.size(0)):
        q = p
        for columns in hl.tile(x.size(1)):
            out[rows, columns] = x[rows, columns] ** q
    return out


# The dtype, the largest exponent it holds, and the name eager's error gives
# its type.
_LIMITS = pytest.mark.parametrize(
    ("dtype", "limit", "name"),
    [
        (torch.float16, 65504.0, "c10::Half"),
        (torch.bfloat16, 3.3895313892515355e38, "c10::BFloat16"),
        (torch.float32, 3.4028234663852886e38, "float"),
    ],
    ids=["float16", "bfloat16", "float32"],
)


@_LIMITS
def test_an_argument_the_dtype_cannot_hold_raises_as_eager(
    tmp_path: Path, dtype: torch.dtype, limit: float, name: str
) -> None:
    """The host function raises eager's error before the launch.  The
    largest value of the dtype converts, and so do an infinity and a NaN.
    An fp32 power's exponent is converted by eager's CUDA kernel alone: its
    check is that of a kernel for a CUDA device."""
    x = torch.zeros(64, dtype=dtype)
    bind = cute_code_for_cuda if dtype == torch.float32 else cute_code
    code = bind(_float_exponent, x, 1.5)
    assert host_checks(code) == [f"{limit!r} < p < 1e309 or -1e309 < p < -{limit!r}"]
    assert check_raises(code)[0] < code.index("_launcher(_helion")
    for held in (1.5, limit, -limit, math.inf, -math.inf, math.nan):
        assert count_launches(code, _float_exponent, tmp_path, x, held) == 1
    message = f"^value cannot be converted to type {name} without overflow$"
    for exponent in (limit * 1.0001, -limit * 1.0001, 1e300):
        with pytest.raises(RuntimeError, match=message):
            count_launches(code, _float_exponent, tmp_path, x, exponent)


def test_an_integer_argument_is_checked_once_for_two_powers(tmp_path: Path) -> None:
    x = torch.zeros(64, dtype=torch.float16)
    code = cute_code(_integer_exponent, x, 3)
    assert host_checks(code) == ["n > 65504 or n < -65504"]
    for held in (65504, -65504):
        assert count_launches(code, _integer_exponent, tmp_path, x, held) == 1
    for exponent in (65505, -65505):
        with pytest.raises(RuntimeError, match="type c10::Half without overflow"):
            count_launches(code, _integer_exponent, tmp_path, x, exponent)
    # No integer argument is beyond the largest bf16 or fp32 value.
    for dtype in (torch.bfloat16, torch.float32):
        wide = torch.zeros(64, dtype=dtype)
        assert host_checks(cute_code_for_cuda(_integer_exponent, wide, 3)) == []


def test_an_fp32_power_traced_on_the_cpu_has_no_check() -> None:
    """On the CPU eager reads an fp32 power's exponent as a double and
    computes ``pow``, to which one beyond the largest fp32 value is an
    infinity.  A kernel for a device other than CUDA computes that, as it
    did, and its host function has no check."""
    assert host_checks(cute_code(_float_exponent, torch.zeros(64), 1.5)) == []


def test_the_check_names_no_builtin(tmp_path: Path) -> None:
    """An argument of the kernel may have the name of a builtin, which it
    shadows in the host function: the check names none, and raises the
    builtin through the module's import of ``builtins``, under an alias of
    the host function's own."""
    x = torch.zeros(64, dtype=torch.float16)
    for fn in (
        _argument_named_abs,
        _argument_named_float,
        _argument_named_runtime_error,
    ):
        code = cute_code(fn, x, 1.5)
        for held in (1.5, -65504.0, math.inf):
            assert count_launches(code, fn, tmp_path, x, held) == 1
        for exponent in (1e5, -1e5):
            with pytest.raises(RuntimeError, match="type c10::Half without overflow"):
                count_launches(code, fn, tmp_path, x, exponent)


def test_a_power_under_a_branch_keeps_no_check(tmp_path: Path) -> None:
    """Eager raises when it reaches the power.  Under a branch of the device
    loop, or in a loop whose range the device loop computes, the host
    function cannot tell whether it is reached: a kernel that guards the
    power against the exponent launches as it did."""
    x = torch.zeros(64, dtype=torch.float16)
    code = cute_code(_guarded, x, 1.5)
    assert host_checks(code) == []
    assert count_launches(code, _guarded, tmp_path, x, 1e39) == 1
    grid = torch.zeros(8, 8, dtype=torch.float16)
    ends = torch.full([8], 4, dtype=torch.int32)
    code = cute_code(_loop_of_a_computed_range, grid, ends, 1.5)
    assert host_checks(code) == []
    assert count_launches(code, _loop_of_a_computed_range, tmp_path, grid, ends, 1e39)


def test_the_check_is_made_when_the_power_is_reached(tmp_path: Path) -> None:
    """The power is reached when every loop around it has an iteration:
    the host function makes the check when the sizes of those loops are
    positive, and a kernel whose loop is empty launches as it did."""
    check = "65504.0 < p < 1e309 or -1e309 < p < -65504.0"
    grid = torch.zeros(8, 8, dtype=torch.float16)
    assert host_checks(cute_code(_nested_loops, grid, 1.5)) == [check]
    code = cute_code(_counted_loop, grid, 1.5, 8)
    assert host_checks(code) == [f"count > 0 and ({check})"]
    assert count_launches(code, _counted_loop, tmp_path, grid, 1e39, 0) == 1
    with pytest.raises(RuntimeError, match="type c10::Half without overflow"):
        count_launches(code, _counted_loop, tmp_path, grid, 1e39, 8)
    # A tensor without elements: its loop has no iteration.
    empty = torch.zeros(0, dtype=torch.float16)
    code = cute_code(_float_exponent, empty, 1.5)
    assert host_checks(code) == []
    assert count_launches(code, _float_exponent, tmp_path, empty, 1e39) == 1


def test_a_copy_of_the_argument_is_checked_as_the_argument(tmp_path: Path) -> None:
    """``q = p`` in the device loop gives the copy a symbol of its own, also
    where a nested loop reads it.  It is the argument, which the host
    function has."""
    grid = torch.zeros(8, 8, dtype=torch.float16)
    code = cute_code(_copied_exponent, grid, 1.5)
    assert host_checks(code) == ["65504.0 < p < 1e309 or -1e309 < p < -65504.0"]
    with pytest.raises(RuntimeError, match="type c10::Half without overflow"):
        count_launches(code, _copied_exponent, tmp_path, grid, 1e39)


def test_a_tunable_of_the_device_loop_is_checked_for_its_config(
    tmp_path: Path,
) -> None:
    """A tunable that the device loop declares is a value of the config, not
    one that the loop computes: the host function checks the value of the
    config it launches (70000.0 here, which fp16 does not hold)."""
    x = torch.zeros(64, dtype=torch.float16)
    code = cute_code(_tunable_of_the_loop, x)
    assert host_checks(code) == [
        "65504.0 < 70000.0 < 1e309 or -1e309 < 70000.0 < -65504.0"
    ]
    with pytest.raises(RuntimeError, match="type c10::Half without overflow"):
        count_launches(code, _tunable_of_the_loop, tmp_path, x)


def test_what_eager_does_not_check_has_no_check() -> None:
    """An fp64 power holds every float, a scalar base is converted as a
    tensor operand is (to an infinity), and a scalar computed in the device
    loop cannot be checked by the host function."""
    wide = torch.zeros(64, dtype=torch.float64)
    assert host_checks(cute_code(_float_exponent, wide, 1.5)) == []
    x = torch.zeros(64, dtype=torch.float16)
    assert host_checks(cute_code(_float_base, x, 1.5)) == []
    assert host_checks(cute_code(_loop_scalar, x)) == []
    # A float base of a bool tensor is a float power as well (``1e19 ** x``
    # is 1e19 or 1): the check of a base under a bool tensor is that of an
    # int which int64 cannot hold.  Under a branch it compiles.
    flags = torch.zeros(64, dtype=torch.bool)
    assert host_checks(cute_code(_float_base_of_flags, flags, 1.5)) == []
    branch = cute_code(_float_base_of_flags_under_a_branch, flags, 1.5)
    assert host_checks(branch) == []


def _argument_named_underscore_runtime_error(
    x: torch.Tensor, _RuntimeError: float
) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] ** _RuntimeError
    return out


def _local_named_underscore_runtime_error(x: torch.Tensor, p: float) -> torch.Tensor:
    _RuntimeError = x.size(0)
    out = torch.empty_like(x)
    for tile in hl.tile(_RuntimeError):
        out[tile] = x[tile] ** p
    return out


def test_no_name_is_reserved_for_the_check(tmp_path: Path) -> None:
    """The check raises the builtin through the module's import of
    ``builtins`` and reserves no name: a kernel with an argument or a local
    called ``_RuntimeError`` compiles, and its host function raises eager's
    RuntimeError for an exponent that the dtype cannot hold."""
    x = torch.zeros(64, dtype=torch.float16)
    for fn in (
        _argument_named_underscore_runtime_error,
        _local_named_underscore_runtime_error,
    ):
        code = cute_code(fn, x, 1.5)
        assert len(host_checks(code)) == 1
        for held in (1.5, -65504.0, math.inf):
            assert count_launches(code, fn, tmp_path, x, held) == 1
        for exponent in (1e5, -1e5):
            with pytest.raises(RuntimeError, match="type c10::Half without overflow"):
                count_launches(code, fn, tmp_path, x, exponent)


def _argument_named_like_the_alias(
    x: torch.Tensor, _global_source0: float
) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] ** _global_source0
    return out


def _cell_named_like_the_alias(x: torch.Tensor, p: float) -> torch.Tensor:
    _global_source0 = x.size(0)

    def size() -> int:
        return _global_source0

    out = torch.empty_like(x)
    for tile in hl.tile(_global_source0):
        out[tile] = x[tile] ** p
    return out


def test_no_variable_shadows_the_check(tmp_path: Path) -> None:
    """The module's import of ``builtins`` takes an alias that no variable
    of the kernel has.  With an argument, or a local that a nested function
    reads, called ``_global_source0`` (the alias of that import in a kernel
    that imports nothing else), the check raises eager's RuntimeError, not
    an AttributeError of the variable."""
    x = torch.zeros(64, dtype=torch.float16)
    for fn in (_argument_named_like_the_alias, _cell_named_like_the_alias):
        code = cute_code(fn, x, 1.5)
        (alias,) = set(CHECK_RAISE.findall(code))
        assert alias.startswith("_global_source")
        assert alias not in {*fn.__code__.co_varnames, *fn.__code__.co_cellvars}
        assert count_launches(code, fn, tmp_path, x, 1.5) == 1
        with pytest.raises(RuntimeError, match="type c10::Half without overflow"):
            count_launches(code, fn, tmp_path, x, 1e5)


def _float_power_beside_a_stepped_inner_grid(
    x: torch.Tensor, n: int, e: int
) -> torch.Tensor:
    out = torch.empty_like(x)
    for tile in hl.tile(x.size(0)):
        acc = x[tile] ** n
        for i in hl.grid(0, e, n):
            acc = acc + i
        out[tile] = acc
    return out


def test_the_check_reads_the_scalar_as_traced(tmp_path: Path) -> None:
    """An inner ``hl.grid(0, e, n)`` compares its step with 1 where it is
    traced, and bound at 1 the shape environment then holds ``n`` as 1.  The
    check names ``n`` as the trace has it, so it reads each call's value: a
    call at 70000, which float16 cannot hold, raises eager's error."""
    x = torch.zeros(64, dtype=torch.float16)
    fn = _float_power_beside_a_stepped_inner_grid
    code = cute_code(fn, x, 1, 6)
    assert host_checks(code) == ["n > 65504 or n < -65504"]
    assert count_launches(code, fn, tmp_path, x, 3, 6) == 1
    with pytest.raises(RuntimeError, match="type c10::Half without overflow"):
        count_launches(code, fn, tmp_path, x, 70000, 6)
