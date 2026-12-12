"""CPU tests: a backend that holds a packed ``float4_e2m1fn_x2`` tensor as bytes
does not compute with them.

A byte of such a tensor packs two fp4 values.  The Triton backends bind the
tensor's storage as uint8 and the CuTe backend holds its elements as
``Uint8`` values, so an operation on the elements would run on the bytes as
numbers, where eager PyTorch has no operation at all.
``helion/_compiler/packed_values.py`` refuses those operations by name on
both backends; ``test/test_cute_unsigned_values.py`` has its cases one by
one, on the CuTe backend, and this module, on the Triton backend, the ones
that it compiled to arithmetic on the bytes and what it keeps compiling.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING
from typing import cast

import pytest
import torch

import helion
from helion import exc
from helion._testing import skipIfRefEagerMark
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import cpu_bind
from helion._testing.triton_codegen import interpret_triton_selection
import helion.language as hl

if TYPE_CHECKING:
    from pathlib import Path

pytestmark = [
    pytest.mark.cpu_only,
    pytest.mark.cpu_render,
    skipUnlessBackends(["triton"]),
    skipIfRefEagerMark("reads compiler state, which ref mode does not build"),
]

# A Triton function that hands its operand back, for ``hl.triton_kernel``.
_PASSED_ON = """
@triton.jit
def passed_on(value):
    return value
"""


def _whether_equal(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    # A bool for each pair of elements (not ``operator.eq``: the scan and the
    # reduction name the function they trace).
    return torch.eq(left, right)


def _the_left(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    return left


def _as_packed(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    return left.view(torch.float4_e2m1fn_x2)


@helion.kernel(static_shapes=True, autotune_effort="none")
def _numbers_as_bytes(x: torch.Tensor, operation: hl.constexpr) -> torch.Tensor:
    """A scan or a reduction of uint8 elements whose function returns each
    element's byte as packed fp4 values: no tensor of the kernel is packed
    outside that function."""
    out = torch.zeros_like(x)
    for tile in hl.tile(x.size(0)):
        if operation == "hl.associative_scan":
            out[tile, :] = hl.associative_scan(_as_packed, x[tile, :], dim=1)
        else:
            out[tile, 0] = hl.reduce(_as_packed, x[tile, :], dim=1)
    return out


@helion.kernel(static_shapes=True, autotune_effort="none")
def _bytes(
    x: torch.Tensor,
    index: torch.Tensor,
    table: torch.Tensor,
    counts: torch.Tensor,
    operation: hl.constexpr,
) -> tuple[torch.Tensor, torch.Tensor]:
    """One operation on a packed tile of ``x``, or on its first element."""
    out = torch.zeros(x.size(), dtype=torch.float32, device=x.device)
    packed = torch.zeros_like(x)
    for tile in hl.tile(x.size(0)):
        loaded = x[tile, :]
        at = index[tile, :]
        if operation == "the index of a load":
            out[tile, :] = table[0, loaded]
        elif operation == "the value of hl.atomic_add":
            hl.atomic_add(counts, [0, at], loaded)
        elif operation == "the extra_mask of a load":
            out[tile, :] = hl.load(table, [0, at], extra_mask=loaded)
        elif operation == "the test of an if":
            if x[0, 0]:
                out[tile, :] = table[0, at]
        elif operation == "the end of a loop":
            for step in hl.grid(x[0, 0]):
                out[tile, step] = table[0, step]
        elif operation == "an extremum":
            packed[tile, 0] = torch.amax(loaded, dim=1)
        elif operation == "a store of 1.0":
            packed[tile, :] = 1.0
        elif operation == "a compare with a number":
            out[tile, :] = torch.where(loaded == 3, table[0, at], 0.0)
        elif operation == "a reduction whose function compares":
            packed[tile, 0] = hl.reduce(_whether_equal, loaded, dim=1)
        elif operation == "a scan whose function compares":
            packed[tile, :] = hl.associative_scan(_whether_equal, loaded, dim=1)
        elif operation == "a reduction whose function selects":
            packed[tile, 0] = hl.reduce(_the_left, loaded, dim=1)
        elif operation == "a copy":
            packed[tile, :] = loaded
        elif operation == "the decode":
            low, high = hl.float4_e2m1fn_x2_to_float32(loaded)
            out[tile, :] = low + high
        elif operation == "a copy through .to":
            packed[tile, :] = loaded.to(x.dtype, copy=True)
        elif operation == "torch.slice_scatter":
            packed[tile, :] = torch.slice_scatter(loaded, x[tile, :], dim=1)
        elif operation == "inline assembly":
            out[tile, :] = hl.inline_asm_elementwise(
                "mov.b32 $0, $1;", "=r,r", [loaded], torch.int32, True, 1
            )
        elif operation == "inline assembly that makes bytes":
            packed[tile, :] = hl.inline_asm_elementwise(
                "mov.b32 $0, $1;", "=r,r", [at], torch.float4_e2m1fn_x2, True, 1
            )
        elif operation == "inline Triton":
            packed[tile, :] = hl.inline_triton(
                "{0}", args=(loaded,), output_like=loaded
            )
        elif operation == "a Triton function":
            packed[tile, :] = hl.triton_kernel(
                _PASSED_ON, args=(loaded,), output_like=loaded
            )
        else:
            out[tile, :] = table[0, loaded.view(torch.uint8).long()]
    return out, packed


def _render(operation: str) -> str:
    arguments = (
        torch.empty(8, 16, dtype=torch.float4_e2m1fn_x2),
        torch.empty(8, 16, dtype=torch.int64),
        torch.empty(4, 256),
        torch.empty(4, 256, dtype=torch.int64),
        operation,
    )
    bound = cpu_bind(_bytes, arguments)
    return bound.to_code(bound.config_spec.default_config())


# One case for each kind of place where a byte was a number, and for the
# function of a reduction and of a scan, whose result is stored as bytes.
_REFUSALS = [
    ("the index of a load", "a float4_e2m1fn_x2 tensor as the index of a load:"),
    (
        "the value of hl.atomic_add",
        "a float4_e2m1fn_x2 tensor as the value of hl.atomic_add:",
    ),
    (
        "the extra_mask of a load",
        "a float4_e2m1fn_x2 tensor as the extra_mask of a load:",
    ),
    ("the test of an if", "a float4_e2m1fn_x2 tensor as the test of an if:"),
    ("the end of a loop", "a float4_e2m1fn_x2 tensor as the end of a loop:"),
    ("an extremum", "aten.amax.default of a float4_e2m1fn_x2 tensor:"),
    (
        "a store of 1.0",
        "a store with the number 1.0 for the elements of a float4_e2m1fn_x2 tensor:",
    ),
    (
        "a compare with a number",
        "aten.eq.Scalar of a float4_e2m1fn_x2 tensor and the number 3:",
    ),
    (
        "a reduction whose function compares",
        (
            "a function of hl.reduce that makes a torch.bool element of "
            "float4_e2m1fn_x2 elements:"
        ),
    ),
    (
        "a scan whose function compares",
        (
            "a function of hl.associative_scan that makes a torch.bool element of "
            "float4_e2m1fn_x2 elements:"
        ),
    ),
]


@pytest.mark.parametrize(
    ("operation", "refusal"), _REFUSALS, ids=[case[0] for case in _REFUSALS]
)
def test_an_operation_on_packed_fp4_bytes_as_numbers_is_refused(
    operation: str, refusal: str
) -> None:
    """Each of these compiled: the byte was a position, an addend, a
    condition, a count of steps, an operand of ``max``, ``1.0`` and ``3``
    were bytes, and the bool that a reduction's or a scan's function made
    of two bytes was stored as one.  The refusal names the backend and the
    operation."""
    backend = _bytes.settings.backend
    message = rf"Backend '{backend}' does not support: {re.escape(refusal)}"
    with pytest.raises(exc.BackendUnsupported, match=message):
        _render(operation)


# One case for each form that the rule keeps on this backend.
@pytest.mark.parametrize(
    "operation",
    [
        "a copy",
        "a copy through .to",
        "the decode",
        "the bytes as uint8",
        "torch.slice_scatter",
        "inline assembly",
        "inline assembly that makes bytes",
        "inline Triton",
        "a Triton function",
        "a reduction whose function selects",
    ],
)
def test_packed_fp4_bytes_are_moved_decoded_viewed_and_handed_on(
    operation: str,
) -> None:
    """A copy of the bytes, also through ``.to(x.dtype, copy=True)``, their
    decode, the numbers of the bytes through ``.view(torch.uint8)`` (which
    the refusal's text points to), a copy that ``torch.slice_scatter``
    makes, the bytes as the operand or the result of the author's own
    assembly or Triton code, which takes them as raw bits, and a reduction
    whose function hands on one of its two elements render as they did."""
    code = _render(operation)
    if operation == "a Triton function":
        assert "def passed_on(value):" in code
    assert "tl.store(packed" in code or "tl.store(out" in code


@pytest.mark.parametrize("operation", ["hl.associative_scan", "hl.reduce"])
def test_a_function_that_makes_packed_fp4_bytes_of_other_elements_is_refused(
    operation: str,
) -> None:
    """The result of a scan or a reduction has its input's dtype.  A
    function that returns packed bytes for uint8 elements would hand them
    on as numbers: refused, although nothing outside the function is
    packed."""
    backend = _numbers_as_bytes.settings.backend
    refusal = (
        rf"Backend '{backend}' does not support: a function of {re.escape(operation)} "
        r"that makes a float4_e2m1fn_x2 element of elements of another dtype:"
    )
    arguments = (torch.empty(8, 16, dtype=torch.uint8), operation)
    with pytest.raises(exc.BackendUnsupported, match=refusal):
        bound = cpu_bind(_numbers_as_bytes, arguments)
        bound.to_code(bound.config_spec.default_config())


def test_the_uint8_view_of_packed_fp4_bytes_computes_what_the_bytes_did(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A kernel that means the bytes says so with ``.view(torch.uint8)``, the
    way out that the refusal names.  The refused index of a load, with the
    view: the kernel compiles, and in Triton's CPU interpreter it reads the
    table at the bytes, which is what the same kernel without the view did
    before the rule."""
    row = torch.arange(8)[:, None]
    column = torch.arange(16)[None, :]
    codes = ((19 * row + 5 * column + 1) % 256).to(torch.uint8)
    table = (torch.arange(256).float() * 0.5 + 1.0)[None, :].repeat(4, 1)
    arguments = (
        codes.view(torch.float4_e2m1fn_x2),
        torch.zeros(8, 16, dtype=torch.int64),
        table.contiguous(),
        torch.zeros(4, 256, dtype=torch.int64),
        "the bytes as uint8",
    )
    bound = cpu_bind(_bytes, arguments)
    code = bound.to_code(bound.config_spec.default_config())
    out, _ = cast(
        "tuple[torch.Tensor, torch.Tensor]",
        interpret_triton_selection(code, arguments, tmp_path / "bytes.py", monkeypatch),
    )
    assert torch.equal(out, table[0][codes.long()])
