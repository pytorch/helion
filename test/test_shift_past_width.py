"""Shifts by a count that moves every bit out of the tensor's dtype.

Eager converts the count to the dtype, which wraps a literal, and returns
zero when the converted count is negative or at least the width, the sign of
each element for the right shift of a signed dtype.  The backends shifted by
the count, which LLVM leaves undefined: ``x_uint8 << 9`` returned 128 for
every element on Triton, ``x_int32 >> 32`` zero for a negative one, and a
kernel that shifts by ``torch.full_like(x, 9)`` stored nothing on CuTe.  A
literal count is lowered without the shift; any other count (a tensor, a
kernel argument, a block size) is tested in the generated code.

The Triton tests run the generated code in Triton's CPU interpreter and read
it; the CuTe tests read the generated source.  NumPy, which the interpreter
computes with, defines these shifts as eager does, so the interpreter tests
check what the generated statements compute and not what a compiler makes of
an unguarded shift: ``test_misc.py`` holds the GPU checks.  One test asks
the installed Triton's compiler, without a GPU: it reads the PTX of a 64-bit
shift, whose select some releases compile away unless the count is masked.
"""

from __future__ import annotations

import functools
import inspect
import re
from typing import TYPE_CHECKING

import pytest
import torch

import helion
from helion._testing import cpu_render_target
from helion._testing import skipIfFn
from helion._testing import skipIfRefEagerMark
from helion._testing import skipIfTileIR
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import cpu_target
from helion._testing.cute_codegen import cuda_metadata_trace
from helion._testing.cute_codegen import kernel_body
from helion._testing.triton_codegen import cpu_codegen as cpu_codegen
from helion._testing.triton_codegen import interpret_triton_selection
import helion.language as hl

if TYPE_CHECKING:
    from pathlib import Path

    from helion.runtime.kernel import Kernel

pytestmark = [
    pytest.mark.cpu_only,
    skipIfRefEagerMark("reads or interprets generated source"),
]


# Counts that every dtype of the tests holds, so that Triton's interpreter
# takes their constants: below the width of each dtype (3), and 8, 16, 32
# and 64, each the width of one.
@helion.kernel(backend="triton", static_shapes=True, autotune_effort="none")
def _literal_shifts(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([12, x.size(0)], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0)):
        v = x[tile]
        out[0, tile] = v << 3
        out[1, tile] = v >> 3
        out[2, tile] = v << 8
        out[3, tile] = v >> 8
        out[4, tile] = v << 16
        out[5, tile] = v >> 16
        out[6, tile] = v << 32
        out[7, tile] = v >> 32
        out[8, tile] = v << 64
        out[9, tile] = v >> 64
        out[10, tile] = v << 100
        shifted = v << 5
        out[11, tile] = shifted >> 100
    return out


def _literal_shifts_reference(v: torch.Tensor) -> torch.Tensor:
    return torch.stack(
        [
            v << 3,
            v >> 3,
            v << 8,
            v >> 8,
            v << 16,
            v >> 16,
            v << 32,
            v >> 32,
            v << 64,
            v >> 64,
            v << 100,
            (v << 5) >> 100,
        ]
    )


# Counts that eager wraps into the dtype first: 256 is zero in an 8-bit
# dtype and 257 one, -1 is 255 in uint8 and negative in a signed dtype.
@helion.kernel(backend="triton", static_shapes=True, autotune_effort="none")
def _wrapping_shifts(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([8, x.size(0)], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0)):
        v = x[tile]
        out[0, tile] = v << 256
        out[1, tile] = v >> 256
        out[2, tile] = v << 257
        out[3, tile] = v >> 257
        out[4, tile] = v << -1
        out[5, tile] = v >> -1
        out[6, tile] = v << 65537
        out[7, tile] = v >> -255
    return out


# Counts that are not literals: a count tensor, a kernel argument, and a
# count tensor under a kernel argument as the shifted value.
@helion.kernel(backend="triton", static_shapes=True, autotune_effort="none")
def _count_kinds(x: torch.Tensor, c: torch.Tensor, n: int) -> torch.Tensor:
    out = torch.empty([6, x.size(0)], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0)):
        v = x[tile]
        w = c[tile]
        out[0, tile] = v << w
        out[1, tile] = v >> w
        out[2, tile] = v << n
        out[3, tile] = v >> n
        out[4, tile] = torch.bitwise_left_shift(n, w)
        out[5, tile] = torch.bitwise_right_shift(n, w)
    return out


# Counts that the compiler can evaluate without being literals of the shift:
# constant tensors (3 is in range for every dtype, 100 and -1 for none, 9 for
# the dtypes wider than 8 bits) and the block size.
@helion.kernel(backend="triton", static_shapes=True, autotune_effort="none")
def _constant_counts(x: torch.Tensor) -> torch.Tensor:
    out = torch.empty([8, x.size(0)], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0)):
        v = x[tile]
        out[0, tile] = v << torch.full_like(v, 3)
        out[1, tile] = v >> torch.full_like(v, 3)
        out[2, tile] = v << torch.full_like(v, 100)
        out[3, tile] = v >> torch.full_like(v, 100)
        out[4, tile] = v << (torch.full_like(v, 4) + 5)
        out[5, tile] = v >> torch.full_like(v, -1)
        out[6, tile] = v << tile.block_size
        out[7, tile] = v >> tile.block_size
    return out


def _constant_counts_reference(v: torch.Tensor, block_size: int) -> torch.Tensor:
    def full(count: int) -> torch.Tensor:
        return torch.full_like(v, count)

    return torch.stack(
        [
            v << full(3),
            v >> full(3),
            v << full(100),
            v >> full(100),
            v << (full(4) + 5),
            v >> full(-1),
            v << block_size,
            v >> block_size,
        ]
    )


# The count is converted to the result dtype of the two operands first.
@helion.kernel(backend="triton", static_shapes=True, autotune_effort="none")
def _other_dtype_counts(x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    out = torch.empty([2, x.size(0)], dtype=torch.result_type(x, c), device=x.device)
    for tile in hl.tile(x.size(0)):
        out[0, tile] = x[tile] << c[tile]
        out[1, tile] = x[tile] >> c[tile]
    return out


# An in-place shift by a count of a wider dtype is computed in the count's
# dtype and converted to the value's, which stays the dtype of the result.
@helion.kernel(backend="triton", static_shapes=True, autotune_effort="none")
def _in_place_wider_counts(x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    out = torch.empty([2, x.size(0)], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0)):
        left = x[tile] + 0
        left.bitwise_left_shift_(c[tile])
        out[0, tile] = left
        right = x[tile] + 0
        right.bitwise_right_shift_(c[tile])
        out[1, tile] = right
    return out


# A 0-dim count of a wider dtype does not widen the shift: eager converts it
# to the dtype of the dimensioned value.
@helion.kernel(backend="triton", static_shapes=True, autotune_effort="none")
def _scalar_tensor_counts(x: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    out = torch.empty([2, *x.shape], dtype=x.dtype, device=x.device)
    for row in hl.grid(x.size(0)):
        count = s[row]
        for tile in hl.tile(x.size(1)):
            out[0, row, tile] = x[row, tile] << count
            out[1, row, tile] = x[row, tile] >> count
    return out


def _rows_by_counts(
    dtype: torch.dtype, count_dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor]:
    """A row of ``_values(dtype)`` per count of ``_counts(count_dtype)``."""
    counts = torch.tensor(_counts(count_dtype), dtype=count_dtype)
    values = _values(dtype).unique()
    return values.repeat(len(counts), 1), counts


# Counts that their own ops keep in the range of every dtype of the tests (a
# mask, a remainder, a remainder times and plus a literal), and one that
# reaches the width of an 8-bit dtype.
@helion.kernel(backend="triton", static_shapes=True, autotune_effort="none")
def _proved_counts(x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
    out = torch.empty([4, x.size(0)], dtype=x.dtype, device=x.device)
    for tile in hl.tile(x.size(0)):
        v = x[tile]
        w = c[tile]
        out[0, tile] = v << (w & 7)
        out[1, tile] = v >> (w % 8)
        out[2, tile] = v << ((w % 2) * 3 + 1)
        out[3, tile] = v << (w % 9)
    return out


def _values(dtype: torch.dtype) -> torch.Tensor:
    info = torch.iinfo(dtype)
    values = [0, 1, 3, 5, 77, info.max, info.max - 1, info.min, info.min + 1]
    if dtype.is_signed:
        values += [-1, -3, -77]
    return torch.tensor(values * 3, dtype=dtype)


def _counts(dtype: torch.dtype) -> list[int]:
    """Counts of ``dtype`` on both sides of its width, at the ends of its
    range, and negative ones; for int64 also counts whose low 32 bits are a
    count in range, the part that PTX's shift takes."""
    info = torch.iinfo(dtype)
    bits = info.bits
    counts = [0, 1, 3, bits - 1, bits, bits + 1, 2 * bits - 1, info.max]
    if dtype.is_signed:
        counts += [-1, -bits, info.min, info.min + 1]
    else:
        counts += [128, 200]
    if dtype == torch.int64:
        counts += [2**32, 2**32 + 3, 2**40 + 63, -(2**32), -(2**32) + 3]
    return counts


def _values_by_counts(
    dtype: torch.dtype, count_dtype: torch.dtype
) -> tuple[torch.Tensor, torch.Tensor]:
    """Every value of ``_values(dtype)`` beside every count of
    ``_counts(count_dtype)``."""
    values = _values(dtype).unique().tolist()
    counts = _counts(count_dtype)
    x = torch.tensor([v for v in values for _ in counts], dtype=dtype)
    c = torch.tensor([k for _ in values for k in counts], dtype=count_dtype)
    return x, c


_DTYPES = [torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64]


@functools.cache
def _triton_code(kernel: Kernel[torch.Tensor], dtype: torch.dtype) -> str:
    """``kernel``'s Triton code for ``_values(dtype)``; call it under the
    ``cpu_codegen`` fixture."""
    bound = kernel._bind_isolated((_values(dtype),))
    return bound.to_code(bound.config_spec.default_config())


def _expected_shifts(
    kernel: Kernel[torch.Tensor], dtype: torch.dtype
) -> list[tuple[str, int]]:
    """Per shift of ``kernel``'s source, the operator and constant that the
    generated code holds for ``dtype``: the shift by the literal when eager's
    conversion of it lies in ``[0, width)``, else ``&`` with zero, or the
    right shift of a signed dtype by its last bit."""
    bits = torch.iinfo(dtype).bits
    literals = re.findall(r"\w+ (<<|>>) (-?\d+)", inspect.getsource(kernel.fn))
    expected = []
    for operator, literal in literals:
        # The count's bits in the dtype, read unsigned: a negative count
        # of a signed dtype is at least 2 ** (bits - 1).
        if int(literal) % (1 << bits) < bits:
            expected.append((operator, int(literal)))
        elif operator == ">>" and dtype.is_signed:
            expected.append((">>", bits - 1))
        else:
            expected.append(("&", 0))
    return expected


def _emitted_shifts(code: str, constant: str) -> list[tuple[str, int]]:
    """The operator and the constant of each statement of ``code`` that
    shifts a value or masks it; ``constant`` matches a constant's statement
    with its name and value as groups."""
    constants = dict(re.findall(constant, code, flags=re.MULTILINE))
    statements = re.findall(
        r"^\s+v_\d+ = \w+ (<<|>>|&) (\w+)$", code, flags=re.MULTILINE
    )
    return [(operator, int(constants[name])) for operator, name in statements]


@skipUnlessBackends(["triton"])
@pytest.mark.parametrize("dtype", _DTYPES, ids=str)
def test_literal_shifts_equal_eager(
    cpu_codegen: None,
    dtype: torch.dtype,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    x = _values(dtype)
    code = _triton_code(_literal_shifts, dtype)
    result = interpret_triton_selection(code, (x,), tmp_path / "shifts.py", monkeypatch)
    assert isinstance(result, torch.Tensor)
    assert torch.equal(result, _literal_shifts_reference(x))


# Ten cases: both kernels at each of the five dtypes, whose widths decide
# which of the counts move every bit out.
@skipUnlessBackends(["triton"])
@pytest.mark.parametrize("dtype", _DTYPES, ids=str)
@pytest.mark.parametrize(
    "kernel", [_literal_shifts, _wrapping_shifts], ids=["literal", "wrapping"]
)
def test_no_statement_shifts_every_bit_out(
    cpu_codegen: None, kernel: Kernel[torch.Tensor], dtype: torch.dtype
) -> None:
    code = _triton_code(kernel, dtype)
    # A negative constant of an unsigned dtype is converted from a signed one.
    constant = r"^\s+(\w+) = tl\.full\(\[\], (-?\d+), tl\.\w+\)(?:\.to\(tl\.\w+\))?$"
    assert _emitted_shifts(code, constant) == _expected_shifts(kernel, dtype)


@skipUnlessBackends(["cute"])
def test_cute_does_not_shift_every_bit_out() -> None:
    with cpu_render_target():
        bound = cpu_bind(
            helion.kernel(
                _wrapping_shifts.fn,
                backend="cute",
                static_shapes=True,
                autotune_effort="none",
            ),
            (torch.empty(64, dtype=torch.int32),),
        )
        body = kernel_body(bound.to_code(bound.config_spec.default_config()))
    constant = r"^\s+(\w+) = (?:cutlass\.Int32\()?(-?\d+)\)?$"
    # In int32 every count is out of range: 65537 does not wrap but is still
    # at least the width.  No statement shifts by a literal of the source.
    assert _emitted_shifts(body, constant) == [
        ("&", 0),
        (">>", 31),
        ("&", 0),
        (">>", 31),
        ("&", 0),
        (">>", 31),
        ("&", 0),
        (">>", 31),
    ]


@functools.cache
def _count_kinds_code(dtype: torch.dtype) -> str:
    """``_count_kinds``' Triton code for ``_values_by_counts(dtype, dtype)``
    as one program instance (the interpreter runs them one by one); call it
    under the ``cpu_codegen`` fixture."""
    bound = _count_kinds._bind_isolated((*_values_by_counts(dtype, dtype), 0))
    return bound.to_code(helion.Config(block_sizes=[256]))


def _statements(code: str) -> dict[str, str]:
    """The assignments of generated ``code``, name to expression, in one
    spelling for both backends: a constant is its number, a comparison an
    operator, a select a conditional expression, and no value is cast."""
    code = re.sub(r"tl\.full\(\[\], (-?\d+), tl\.\w+\)", r"\1", code)
    code = re.sub(r"tl\.where\((\w+), (\w+), (\w+)\)", r"\2 if \1 else \3", code)
    code = re.sub(r"operator\.ge\((\w+), (\w+)\)", r"\1 >= \2", code)
    code = re.sub(r"operator\.lt\((\w+), (\w+)\)", r"\1 < \2", code)
    code = re.sub(r"cutlass\.\w+\(([^()]*)\)", r"\1", code)
    return dict(re.findall(r"^\s+(\w+) = (.+)$", code, flags=re.MULTILINE))


_UNTESTED = ("none", 0, 0, None)


def _count_tests(code: str) -> list[tuple[str, str, int, int, int | None]]:
    """Per shift statement of ``code``: its operator, what the test of the
    count selects (``result``: the shift or a constant; ``count``: the count
    or a constant; ``none``: the count is not tested), that constant, the
    width that the count is tested against, and the constant that masks the
    count of the shift (``None``: the count is shifted by as it is)."""
    statements = _statements(code)

    def source(name: str) -> str:
        # The value that a chain of plain copies (casts, once stripped)
        # hands on as ``name``.
        while re.fullmatch(r"[A-Za-z_]\w*", statements.get(name, "")):
            name = statements[name]
        return name

    def width_tested(test: str, count: str) -> int | None:
        # ``test`` as "``count`` is not negative and below a width": the
        # width, else None.
        both = re.fullmatch(r"(\w+) & (\w+)", statements.get(test, ""))
        if both is None:
            return None
        lower = re.fullmatch(r"(\w+) >= (\w+)", statements.get(both[1], ""))
        upper = re.fullmatch(r"(\w+) < (\w+)", statements.get(both[2], ""))
        if lower is None or upper is None or statements.get(lower[2]) != "0":
            return None
        if not source(lower[1]) == source(upper[1]) == source(count):
            return None
        return int(statements[upper[2]])

    found = []
    for name, expression in statements.items():
        shift = re.fullmatch(r"(\w+) (<<|>>) (\w+)", expression)
        if shift is None:
            continue
        _, operator, count = shift.groups()
        # A kernel argument is a count without a statement.
        selected = re.fullmatch(r"(\w+) if (\w+) else (\w+)", statements.get(count, ""))
        if selected is not None:
            width = width_tested(selected[2], selected[1])
            if width is not None:
                last = int(statements[selected[3]])
                found.append((operator, "count", last, width, None))
                continue
        masked = re.fullmatch(r"(\w+) & (\w+)", statements.get(count, ""))
        tested = (
            (operator, "result", int(statements[use[2]]), width, mask)
            for value in statements.values()
            if (use := re.fullmatch(rf"{name} if (\w+) else (\w+)", value))
            for counted, mask in (
                (count, None),
                *([(masked[1], int(statements[masked[2]]))] if masked else []),
            )
            if (width := width_tested(use[1], counted)) is not None
        )
        found.append(next(tested, (operator, *_UNTESTED)))
    return found


def _expected_count_tests(
    dtype: torch.dtype, mask: int | None = None
) -> list[tuple[str, str, int, int, int | None]]:
    """``_count_tests`` of ``_count_kinds`` for ``dtype``: a left shift and
    the right shift of an unsigned dtype are selected against zero, with
    their count masked by ``mask`` where the backend masks it; the right
    shift of a signed dtype takes the last bit as its count."""
    bits = torch.iinfo(dtype).bits
    left = ("<<", "result", 0, bits, mask)
    right = (">>", "count", bits - 1, bits, None)
    if not dtype.is_signed:
        right = (">>", "result", 0, bits, mask)
    return [left, right] * 3


@skipUnlessBackends(["triton"])
@pytest.mark.parametrize("dtype", _DTYPES, ids=str)
def test_counts_that_are_no_literals_equal_eager(
    cpu_codegen: None,
    dtype: torch.dtype,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    x, c = _values_by_counts(dtype, dtype)
    code = _count_kinds_code(dtype)
    # A kernel argument in range, at the width, and negative (255 in uint8).
    for n in (3, torch.iinfo(dtype).bits, -1):
        result = interpret_triton_selection(
            code, (x, c, n), tmp_path / f"counts{n % 100}.py", monkeypatch
        )
        expected = torch.stack(
            [
                x << c,
                x >> c,
                x << n,
                x >> n,
                torch.bitwise_left_shift(n, c),
                torch.bitwise_right_shift(n, c),
            ]
        )
        assert isinstance(result, torch.Tensor)
        assert torch.equal(result, expected)


@skipUnlessBackends(["triton"])
@pytest.mark.parametrize("dtype", _DTYPES, ids=str)
def test_counts_that_the_compiler_evaluates_equal_eager(
    cpu_codegen: None,
    dtype: torch.dtype,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    x = _values(dtype)
    bound = _constant_counts._bind_isolated((x,))
    # A block size of 16 is in range for int32 and int64 only, 64 for none.
    for block_size in (16, 64):
        code = bound.to_code(helion.Config(block_sizes=[block_size]))
        result = interpret_triton_selection(
            code, (x,), tmp_path / f"constant{block_size}.py", monkeypatch
        )
        assert isinstance(result, torch.Tensor)
        assert torch.equal(result, _constant_counts_reference(x, block_size))


@skipUnlessBackends(["triton"])
@pytest.mark.parametrize(
    "dtypes", [(torch.int8, torch.int32), (torch.int64, torch.int8)], ids=str
)
def test_a_count_of_another_dtype_is_converted_first(
    cpu_codegen: None,
    dtypes: tuple[torch.dtype, torch.dtype],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    x, c = _values_by_counts(*dtypes)
    bound = _other_dtype_counts._bind_isolated((x, c))
    code = bound.to_code(helion.Config(block_sizes=[256]))
    result = interpret_triton_selection(
        code, (x, c), tmp_path / "other.py", monkeypatch
    )
    assert isinstance(result, torch.Tensor)
    assert torch.equal(result, torch.stack([x << c, x >> c]))


@skipUnlessBackends(["triton"])
@pytest.mark.parametrize("dtype", _DTYPES, ids=str)
def test_a_count_that_is_no_literal_is_tested(
    cpu_codegen: None, dtype: torch.dtype
) -> None:
    code = _count_kinds_code(dtype)
    # PTX's shift takes the low word of a 64-bit count, and the NVPTX backend
    # of some Triton releases drops the select around the shift: the shift
    # takes the count's low six bits, around which the backend keeps it.
    mask = 63 if dtype == torch.int64 else None
    assert _count_tests(code) == _expected_count_tests(dtype, mask)


@skipUnlessBackends(["triton"])
def test_an_unsigned_64_bit_count_is_masked_in_both_shifts(cpu_codegen: None) -> None:
    """Both shifts of an unsigned dtype select zero behind the shift, so
    both shift by the masked count where the count has 64 bits."""
    x = torch.zeros(4, dtype=torch.uint64)
    bound = _count_kinds._bind_isolated((x, x, 0))
    code = bound.to_code(helion.Config(block_sizes=[4]))
    assert _count_tests(code) == _expected_count_tests(torch.uint64, 63)
    assert _expected_count_tests(torch.uint64, 63)[:2] == [
        ("<<", "result", 0, 64, 63),
        (">>", "result", 0, 64, 63),
    ]


def _compiles_ptx() -> bool:
    """Whether the installed Triton holds the NVIDIA compiler and its ptxas:
    an XPU build has no NVIDIA backend, and the knob raises in a build that
    ships no ptxas."""
    if "nvidia" not in pytest.importorskip("triton.backends").backends:
        return False
    try:
        return bool(pytest.importorskip("triton.knobs").nvidia.ptxas.path)
    except RuntimeError:
        return False


@skipUnlessBackends(["triton"])
@skipIfTileIR("compiles the kernel for an NVIDIA target with Triton's own compiler")
@skipIfFn(lambda: not _compiles_ptx(), "needs Triton's NVIDIA compiler and ptxas")
@pytest.mark.parametrize("dtype", [torch.int64, torch.uint64], ids=str)
def test_the_compiled_64_bit_shift_keeps_its_select(dtype: torch.dtype) -> None:
    """The installed Triton compiles the select behind a 64-bit shift, for
    an NVIDIA target and without a GPU.

    PTX's shift gives zero from the width on and reads a 32-bit count.  The
    NVPTX backend of some Triton releases (3.7 and 3.8; 3.9 does not)
    compiles ``select(count < 64, x << count, 0)`` into that instruction
    alone, which shifts by the low word of a count from 2**32 on.  The
    generated shift takes the masked count (``count & 63``), and those
    releases keep the select around a shift by it.  With the count as it
    is, this test fails under a release that folds the select and passes
    under one that does not: it holds the mask against such a backend, and
    says so if a later one folds the masked form too.
    """
    compiler = pytest.importorskip("triton.compiler")
    target = pytest.importorskip("triton.backends.compiler").GPUTarget
    x = torch.zeros(64, dtype=dtype)
    with cpu_target(), cuda_metadata_trace():
        bound = cpu_bind(_other_dtype_counts, (x, x))
        compiled = bound.compile_config(bound.config_spec.default_config())
    element = "i64" if dtype.is_signed else "u64"
    binary = compiler.compile(
        compiler.ASTSource(
            compiled.__globals__["_helion__other_dtype_counts"],
            {"x": f"*{element}", "c": f"*{element}", "out": f"*{element}"},
            {},
            {},
        ),
        # An NVIDIA arch that every Triton compiles with its plain ``ptxas``.
        target=target("cuda", 80, 32),
    )
    ptx = binary.asm["ptx"]
    # The left shift, and the right shift of the unsigned dtype (that of
    # the signed one is ``shr.s64``, by a count that is in range).
    shifts = re.findall(r"^\s*(shl\.b64|shr\.u64)\s+(%rd\d+),", ptx, flags=re.MULTILINE)
    selected = ["shl.b64"] if dtype.is_signed else ["shl.b64", "shr.u64"]
    assert [name for name, _ in shifts] == selected
    for _, shifted in shifts:
        assert re.search(
            rf"^\s*selp\.b64\s+%rd\d+,[^;]*{shifted}\b", ptx, flags=re.MULTILINE
        ), ptx


@skipUnlessBackends(["cute"])
@pytest.mark.parametrize("dtype", [torch.uint8, torch.int32, torch.int64], ids=str)
def test_cute_tests_a_count_that_is_no_literal(dtype: torch.dtype) -> None:
    with cpu_render_target():
        bound = cpu_bind(
            helion.kernel(
                _count_kinds.fn,
                backend="cute",
                static_shapes=True,
                autotune_effort="none",
            ),
            (*_values_by_counts(dtype, dtype), 0),
        )
        body = kernel_body(bound.to_code(bound.config_spec.default_config()))
    # NVVM drops the select around a 64-bit shift and passes the low word
    # of the count to PTX: the shift takes the count's low six bits.
    mask = 63 if dtype == torch.int64 else None
    assert _count_tests(body) == _expected_count_tests(dtype, mask)
    # The arms of a select have one type: a bare literal would be Int32.
    name = {torch.uint8: "Uint8", torch.int32: "Int32", torch.int64: "Int64"}[dtype]
    assert len(re.findall(rf" = cutlass\.{name}\(0\)$", body, flags=re.MULTILINE)) == 6


@skipUnlessBackends(["cute"])
def test_cute_types_a_block_size_as_the_count_of_a_select() -> None:
    """A block size is a bare number in the DSL, which types it Int32: as
    the count that a select takes for an int64 shift it is written in the
    dtype, the type of the select's other arm."""
    with cpu_render_target():
        bound = cpu_bind(
            helion.kernel(
                _constant_counts.fn,
                backend="cute",
                static_shapes=True,
                autotune_effort="none",
            ),
            (_values(torch.int64),),
        )
        body = kernel_body(bound.to_code(bound.config_spec.default_config()))
    (count,) = re.findall(
        r"^\s+(\w+) = cutlass\.Int64\(_BLOCK_SIZE_0_\w*\)$", body, flags=re.MULTILINE
    )
    (last_bit,) = re.findall(
        rf"^\s+\w+ = {count} if \w+ else (\w+)$", body, flags=re.MULTILINE
    )
    assert re.search(
        rf"^\s+{last_bit} = cutlass\.Int64\(63\)$", body, flags=re.MULTILINE
    )


# int32 by int64 counts is a 64-bit shift, int8 by int32 counts a 32-bit one.
@skipUnlessBackends(["triton"])
@pytest.mark.parametrize(
    "dtypes", [(torch.int32, torch.int64), (torch.int8, torch.int32)], ids=str
)
def test_an_in_place_shift_by_a_wider_count_equals_eager(
    cpu_codegen: None,
    dtypes: tuple[torch.dtype, torch.dtype],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    x, c = _values_by_counts(*dtypes)
    bound = _in_place_wider_counts._bind_isolated((x, c))
    code = bound.to_code(helion.Config(block_sizes=[256]))
    result = interpret_triton_selection(
        code, (x, c), tmp_path / "in_place.py", monkeypatch
    )
    expected = torch.stack(
        [x.clone().bitwise_left_shift_(c), x.clone().bitwise_right_shift_(c)]
    )
    assert isinstance(result, torch.Tensor)
    assert torch.equal(result, expected)
    # The count is tested against the width of the dtype it is shifted in,
    # and the count of the selected 64-bit shift is masked.
    width = torch.iinfo(dtypes[1]).bits
    assert _count_tests(code) == [
        ("<<", "result", 0, width, 63 if width == 64 else None),
        (">>", "count", width - 1, width, None),
    ]


@skipUnlessBackends(["cute"])
def test_cute_shifts_in_place_by_a_wider_count_in_its_dtype() -> None:
    with cpu_render_target():
        bound = cpu_bind(
            helion.kernel(
                _in_place_wider_counts.fn,
                backend="cute",
                static_shapes=True,
                autotune_effort="none",
            ),
            _values_by_counts(torch.int32, torch.int64),
        )
        body = kernel_body(bound.to_code(bound.config_spec.default_config()))
    # A 64-bit shift: the arms of its selects are Int64, and the count of
    # the selected shift is masked.
    assert _count_tests(body) == [
        ("<<", "result", 0, 64, 63),
        (">>", "count", 63, 64, None),
    ]
    assert len(re.findall(r" = cutlass\.Int64\(0\)$", body, flags=re.MULTILINE)) == 2
    assert len(re.findall(r" = cutlass\.Int64\(63\)$", body, flags=re.MULTILINE)) == 1
    assert not re.search(
        r"^\s+v_\d+ = cutlass\.Int32\((?:0|31)\)$", body, flags=re.MULTILINE
    )


@skipUnlessBackends(["triton"])
@pytest.mark.parametrize("dtype", [torch.int8, torch.int32], ids=str)
def test_a_count_that_its_ops_keep_in_range_is_not_tested(
    cpu_codegen: None,
    dtype: torch.dtype,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    x, c = _values_by_counts(dtype, dtype)
    bound = _proved_counts._bind_isolated((x, c))
    code = bound.to_code(helion.Config(block_sizes=[256]))
    result = interpret_triton_selection(
        code, (x, c), tmp_path / "proved.py", monkeypatch
    )
    expected = torch.stack(
        [x << (c & 7), x >> (c % 8), x << ((c % 2) * 3 + 1), x << (c % 9)]
    )
    assert isinstance(result, torch.Tensor)
    assert torch.equal(result, expected)
    # ``w % 9`` reaches 8, the width of int8, and is below that of int32.
    last = ("<<", "result", 0, 8, None) if dtype == torch.int8 else ("<<", *_UNTESTED)
    assert _count_tests(code) == [
        ("<<", *_UNTESTED),
        (">>", *_UNTESTED),
        ("<<", *_UNTESTED),
        last,
    ]


# int32 values by 0-dim int64 counts are shifted in int32, int8 by int32 in
# int8.
@skipUnlessBackends(["triton"])
@pytest.mark.parametrize(
    "dtypes", [(torch.int32, torch.int64), (torch.int8, torch.int32)], ids=str
)
def test_a_wider_count_of_no_dimension_is_tested_in_the_values_dtype(
    cpu_codegen: None,
    dtypes: tuple[torch.dtype, torch.dtype],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    x, s = _rows_by_counts(*dtypes)
    bound = _scalar_tensor_counts._bind_isolated((x, s))
    code = bound.to_code(helion.Config(block_sizes=[16]))
    result = interpret_triton_selection(
        code, (x, s), tmp_path / "scalar.py", monkeypatch
    )
    expected = torch.stack(
        [
            torch.stack([row << count for row, count in zip(x, s, strict=True)]),
            torch.stack([row >> count for row, count in zip(x, s, strict=True)]),
        ]
    )
    assert expected.dtype == dtypes[0]
    assert isinstance(result, torch.Tensor)
    assert torch.equal(result, expected)
    width = torch.iinfo(dtypes[0]).bits
    assert _count_tests(code) == [
        ("<<", "result", 0, width, None),
        (">>", "count", width - 1, width, None),
    ]


@skipUnlessBackends(["cute"])
def test_cute_tests_a_wider_count_of_no_dimension_in_the_values_dtype() -> None:
    with cpu_render_target():
        bound = cpu_bind(
            helion.kernel(
                _scalar_tensor_counts.fn,
                backend="cute",
                static_shapes=True,
                autotune_effort="none",
            ),
            _rows_by_counts(torch.int32, torch.int64),
        )
        body = kernel_body(bound.to_code(bound.config_spec.default_config()))
    # A 32-bit shift: Int32 arms, no mask of the count.
    assert _count_tests(body) == [
        ("<<", "result", 0, 32, None),
        (">>", "count", 31, 32, None),
    ]
    assert not re.search(r"^\s+v_\d+ = cutlass\.Int64\(", body, flags=re.MULTILINE)
