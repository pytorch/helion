"""A tensor that is passed where an operation takes a number.

PyTorch reads the tensor with ``Tensor.item()``: the value of
``torch.full_like(x, y[0])``, of ``torch.full`` and of ``Tensor.new_full``.
On the host the statement runs as it is written, and the kernel compiles.
Device code has no such read, and the call is refused where it stands.
Both failed with an internal error that named the kernel's first device
loop (``PendingUnbackedSymbolNotFound``).  PyTorch keeps what it read on
the tensor, so a second read of one tensor is a case of its own: two host
statements, and a device statement behind a host statement.  A host
statement whose result depends on a tensor's data failed with an internal
error too and is refused by name: a tensor of such a size
(``torch.nonzero``, ``torch.arange`` of an element, a mask subscript, a
slice bound that is an element), a tensor at such a position (an index that
is an element or a number that ``Tensor.item()`` read) and a number that
``Tensor.tolist()`` reads.  A tensor that bounds a loop outside device code
and that no variable holds (``hl.tile(n[2])``) is refused when the kernel is
bound, by the check of a root loop's arguments; the module holds that under
Pallas.  The kernels are bound on CPU; under Pallas's interpreter the host
statements also run.
"""

from __future__ import annotations

import dataclasses
import re

import pytest
import torch
from torch.fx.experimental.symbolic_shapes import ShapeEnv
from torch.fx.experimental.symbolic_shapes import free_symbols

import helion
from helion._compiler.type_info import _held_symbols
from helion._testing import DEVICE
from helion._testing import cpu_render_target
from helion._testing import skipIfRefEagerMark
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import cpu_bind
import helion.language as hl

pytestmark = [
    pytest.mark.cpu_only,
    skipIfRefEagerMark("binds kernels; ref mode binds none"),
]

_BOUND_ON_CPU = skipUnlessBackends(["triton", "cute"])


@helion.kernel(static_shapes=True, autotune_effort="none")
def host_full_like(x: torch.Tensor, y: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    z = torch.full_like(x, y[0])
    for tile in hl.tile(out.size(0)):
        out[tile] = x[tile] + z[tile]
    return out


@helion.kernel(static_shapes=True, autotune_effort="none")
def host_full(x: torch.Tensor, y: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    z = torch.full([x.size(0)], y[0] * 2, dtype=x.dtype, device=x.device)
    for tile in hl.tile(out.size(0)):
        out[tile] = x[tile] + z[tile]
    return out


@helion.kernel(static_shapes=True, autotune_effort="none")
def host_new_full(x: torch.Tensor, y: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    z = x.new_full([x.size(0)], y.sum())
    for tile in hl.tile(out.size(0)):
        out[tile] = x[tile] + z[tile]
    return out


@helion.kernel(static_shapes=True, autotune_effort="none")
def host_twice(x: torch.Tensor, y: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """Two host statements read one tensor."""
    s = y[0]
    z = torch.full_like(x, s)
    w = x.new_full([x.size(0)], s)
    for tile in hl.tile(out.size(0)):
        out[tile] = x[tile] + z[tile] + w[tile]
    return out


@helion.kernel(static_shapes=True, autotune_effort="none")
def device_behind_host(
    x: torch.Tensor, y: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    """A device statement reads the tensor that a host statement has read."""
    s = y[0]
    z = torch.full_like(x, s)
    for tile in hl.tile(out.size(0)):
        out[tile] = torch.full_like(x[tile], s) + z[tile]
    return out


_ON_THE_HOST = {
    "static_shapes": True,
    "autotune_effort": "none",
    "ignore_warnings": [helion.exc.TensorOperationInWrapper],
}


@helion.kernel(**_ON_THE_HOST)
def host_nonzero(x: torch.Tensor, y: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    c = torch.nonzero(y)
    for tile in hl.tile(out.size(0)):
        out[tile] = x[tile] + c.size(0)
    return out


@helion.kernel(**_ON_THE_HOST)
def host_arange(x: torch.Tensor, y: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """The size of ``torch.arange`` is the number that it reads."""
    c = torch.arange(y[2])
    for tile in hl.tile(out.size(0)):
        out[tile] = x[tile] + c.size(0)
    return out


@helion.kernel(**_ON_THE_HOST)
def host_arange_behind_a_fill(
    x: torch.Tensor, y: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    """A fill has read the tensor first, and PyTorch keeps a read on the
    tensor: ``torch.arange`` must not be handed the fill's dropped symbol."""
    s = y[2]
    z = torch.full_like(x, s)
    c = torch.arange(s)
    for tile in hl.tile(out.size(0)):
        out[tile] = x[tile] + z[tile] + c.size(0)
    return out


@helion.kernel(**_ON_THE_HOST)
def host_mask_read(x: torch.Tensor, y: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    c = y[y > 0]
    for tile in hl.tile(out.size(0)):
        out[tile] = x[tile] + c.size(0)
    return out


@helion.kernel(**_ON_THE_HOST)
def host_mask_assigned(
    x: torch.Tensor, y: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    w = x.clone()
    w[w > 3] = 0
    for tile in hl.tile(out.size(0)):
        out[tile] = x[tile] + w[tile]
    return out


@helion.kernel(**_ON_THE_HOST)
def host_element_index(
    x: torch.Tensor, y: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    """PyTorch reads an index that is a tensor's element as a number."""
    n = y.long()
    c = x[n[2]]
    for tile in hl.tile(out.size(0)):
        out[tile] = x[tile] + c
    return out


@helion.kernel(**_ON_THE_HOST)
def host_slice_bound(
    x: torch.Tensor, y: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    """PyTorch reads a slice bound that is a tensor's element as a number,
    and stops where it needs that number."""
    n = y.long()
    c = x[: n[2]]
    for tile in hl.tile(out.size(0)):
        out[tile] = x[tile] + c.size(0)
    return out


@helion.kernel(**_ON_THE_HOST)
def host_zero_dim_mask(
    x: torch.Tensor, y: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    c = x[y[0] > 0]
    for tile in hl.tile(out.size(0)):
        out[tile] = x[tile] + c.size(0)
    return out


@helion.kernel(**_ON_THE_HOST)
def host_item_index(
    x: torch.Tensor, y: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    """A number that ``Tensor.item()`` read is no index that PyTorch can
    place: it reports the number as out of bounds."""
    v = y.long()[2].item()
    c = x[v]
    for tile in hl.tile(out.size(0)):
        out[tile] = x[tile] + c
    return out


@helion.kernel(**_ON_THE_HOST)
def host_index_outside(
    x: torch.Tensor, y: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    c = x[100]
    for tile in hl.tile(out.size(0)):
        out[tile] = x[tile] + c
    return out


@helion.kernel(**_ON_THE_HOST)
def bound_without_a_variable(
    x: torch.Tensor, y: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    n = y.long()
    out[:] = 0
    for tile in hl.tile(n[2]):
        out[tile] = x[tile] + 1
    return out


@helion.kernel(**_ON_THE_HOST)
def host_tolist(x: torch.Tensor, y: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    """A number read otherwise than by ``Tensor.item()``."""
    v = y[0].tolist()
    for tile in hl.tile(out.size(0)):
        out[tile] = x[tile] + v
    return out


@helion.kernel(static_shapes=True, autotune_effort="none")
def device_tolist(x: torch.Tensor, y: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    for tile in hl.tile(out.size(0)):
        out[tile] = x[tile] + y[0].tolist()
    return out


@helion.kernel(static_shapes=True, autotune_effort="none")
def device_of_a_host_constant(
    x: torch.Tensor, y: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    """PyTorch knows the value of the host tensor."""
    c = torch.tensor(2.5)
    for tile in hl.tile(out.size(0)):
        out[tile] = x[tile] + torch.full_like(x[tile], c)
    return out


@helion.kernel(static_shapes=True, autotune_effort="none")
def device_of_its_own_constant(
    x: torch.Tensor, y: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    """The device statement makes the tensor that it reads."""
    for tile in hl.tile(out.size(0)):
        out[tile] = x[tile] + torch.full_like(x[tile], torch.tensor(2.5))
    return out


@helion.kernel(static_shapes=True, autotune_effort="none")
def device_full_like(
    x: torch.Tensor, y: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    """The read stands in the second device loop."""
    for tile in hl.tile(out.size(0)):
        out[tile] = x[tile] * 2
    for tile in hl.tile(out.size(0)):
        out[tile] = torch.full_like(x[tile], y[0])
    return out


@helion.kernel(static_shapes=True, autotune_effort="none")
def device_new_full(
    x: torch.Tensor, y: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    for tile in hl.tile(out.size(0)):
        out[tile] = x[tile] + x[tile].new_full([1], y[0] * 2)
    return out


@helion.kernel(static_shapes=True, autotune_effort="none")
def device_full_like_of_a_number(
    x: torch.Tensor, y: torch.Tensor, out: torch.Tensor
) -> torch.Tensor:
    for tile in hl.tile(out.size(0)):
        out[tile] = x[tile] + torch.full_like(x[tile], 2.5)
    return out


_HOST = [
    (host_full_like, ["z = torch.full_like(x, y[0])"]),
    (
        host_full,
        ["z = torch.full([x.size(0)], y[0] * 2, dtype=x.dtype, device=x.device)"],
    ),
    (host_new_full, ["z = x.new_full([x.size(0)], y.sum())"]),
    (host_twice, ["z = torch.full_like(x, s)", "w = x.new_full([x.size(0)], s)"]),
]
_HOST_IDS = ["full_like", "full", "new_full", "one_tensor_twice"]


def _operands() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    x = torch.arange(64, dtype=torch.float32) / 8
    y = torch.tensor([1.5, 0.25, 3.0, -2.0])
    return x, y, torch.zeros(64)


@_BOUND_ON_CPU
@pytest.mark.parametrize(("kernel", "statements"), _HOST, ids=_HOST_IDS)
def test_a_host_statement_that_reads_a_tensor_as_a_number_compiles(
    kernel: helion.Kernel, statements: list[str]
) -> None:
    """The host function keeps each statement as it is written."""
    with cpu_render_target():
        bound = cpu_bind(kernel, _operands())
        code = bound.to_code(bound.config_spec.default_config())
    lines = [line.strip() for line in code.splitlines()]
    assert [statement for statement in statements if statement in lines] == statements


_SIZE = "{} produces a data-dependent output shape"
_MASK = _SIZE.format("Boolean mask indexing (tensor[boolean_mask])")
_UNKNOWN = "its result depends on a value that is not known when the kernel is compiled"
_DataDependent = helion.exc.DataDependentOutputShapeNotSupported

# A host statement whose result depends on a tensor's data, ten cases by
# three things.  What the result is: a tensor of such a size, a tensor at
# such a position (an index that is a tensor's element or a number that
# ``Tensor.item()`` read), a number that is read otherwise than by
# ``Tensor.item()``.  The statement's form, since a call and a subscript are
# typed in two places: a call (which one, and whether another statement read
# the tensor first), a subscript that is read and one that is assigned.  And
# how PyTorch failed: it left a symbol pending, or it stopped in the
# subscript, at a number that it needs (a slice bound, a 0-dim mask) or that
# it cannot place (an item as the index).
_HELD = [
    (host_nonzero, _DataDependent, _SIZE.format("torch.nonzero()"), "torch.nonzero(y)"),
    (host_arange, _DataDependent, _SIZE.format("torch.arange()"), "torch.arange(y[2])"),
    (
        host_arange_behind_a_fill,
        _DataDependent,
        _SIZE.format("torch.arange()"),
        "c = torch.arange(s)",
    ),
    (host_mask_read, _DataDependent, _MASK, "c = y[y > 0]"),
    (host_mask_assigned, _DataDependent, _MASK, "w[w > 3] = 0"),
    (
        host_element_index,
        helion.exc.TypeInferenceError,
        _UNKNOWN,
        "c = x[n[2]]",
    ),
    (host_slice_bound, helion.exc.TypeInferenceError, _UNKNOWN, "c = x[: n[2]]"),
    (host_zero_dim_mask, helion.exc.TypeInferenceError, _UNKNOWN, "c = x[y[0] > 0]"),
    (host_item_index, helion.exc.TypeInferenceError, _UNKNOWN, "c = x[v]"),
    (
        host_tolist,
        helion.exc.TypeInferenceError,
        "Tensor.tolist() returns a value that depends on a tensor's data",
        "v = y[0].tolist()",
    ),
]
_HELD_IDS = [
    "nonzero",
    "arange",
    "arange_behind_a_fill",
    "mask_read",
    "mask_assigned",
    "element_index",
    "slice_bound",
    "zero_dim_mask",
    "item_index",
    "tolist",
]


@_BOUND_ON_CPU
@pytest.mark.parametrize(
    ("kernel", "error_type", "refusal", "statement"), _HELD, ids=_HELD_IDS
)
def test_a_host_statement_whose_result_depends_on_data_is_refused(
    kernel: helion.Kernel,
    error_type: type[Exception],
    refusal: str,
    statement: str,
) -> None:
    """The refusal names the operation and stands at the host statement.
    Such a kernel failed with an internal error: at its first device loop,
    naming neither (``PendingUnbackedSymbolNotFound``), or at the subscript
    (``GuardOnDataDependentSymNode``)."""
    with (
        cpu_render_target(),
        pytest.raises(error_type, match=re.escape(refusal)) as error,
    ):
        cpu_bind(kernel, _operands())
    assert type(error.value) is error_type
    assert statement in str(error.value)
    assert "hl.tile(out.size(0))" not in str(error.value)


@skipUnlessBackends(["pallas"])
@pytest.mark.parametrize(
    ("kernel", "error_type", "refusal", "statement"), _HELD, ids=_HELD_IDS
)
def test_a_host_statement_whose_result_depends_on_data_is_refused_under_pallas(
    kernel: helion.Kernel,
    error_type: type[Exception],
    refusal: str,
    statement: str,
) -> None:
    operands = tuple(operand.to(DEVICE) for operand in _operands())
    with pytest.raises(error_type, match=re.escape(refusal)) as error:
        kernel.bind(operands)
    assert type(error.value) is error_type
    assert statement in str(error.value)


@_BOUND_ON_CPU
def test_a_written_index_outside_the_tensor_keeps_pytorchs_error() -> None:
    """The control of the item's refusal: PyTorch's ``IndexError`` is taken
    for an unknown number only where the index holds one.  A written index
    is refused with what PyTorch says of it."""
    with (
        cpu_render_target(),
        pytest.raises(
            helion.exc.TypeInferenceError, match="index 100 is out of bounds"
        ) as error,
    ):
        cpu_bind(host_index_outside, _operands())
    assert type(error.value) is helion.exc.TypeInferenceError
    assert "not known when the kernel is compiled" not in str(error.value)


@skipUnlessBackends(["pallas"])
def test_a_root_loop_bound_without_a_variable_is_refused_under_pallas() -> None:
    """The launch passes a root loop's tensor bound by the host name that
    holds it; a bound written in the loop's call has none, and the bind
    refuses it with the words of test/test_cartesian_grid_codegen.py's
    test of Triton and CuTe."""
    operands = tuple(operand.to(DEVICE) for operand in _operands())
    with pytest.raises(
        helion.exc.InvalidAPIUsage,
        match=re.escape(
            "hl.tile argument `n[2]` is a tensor computed in host code, inside "
            "the loop call."
        ),
    ):
        bound_without_a_variable(*operands)


@_BOUND_ON_CPU
def test_a_device_call_that_returns_a_number_read_from_data_is_refused() -> None:
    """Device code has no ``Tensor.tolist()``: the refusal names the call
    and stands at its statement."""
    with (
        cpu_render_target(),
        pytest.raises(
            helion.exc.NotAllowedOnDevice, match=re.escape("Tensor.tolist()")
        ) as error,
    ):
        cpu_bind(device_tolist, _operands())
    assert "x[tile] + y[0].tolist()" in str(error.value)


@_BOUND_ON_CPU
def test_a_device_statement_with_a_written_number_is_not_refused() -> None:
    """The control of the refusal: ``torch.full_like`` of a number that the
    kernel writes reads no tensor, and compiles."""
    with cpu_render_target():
        bound = cpu_bind(device_full_like_of_a_number, _operands())
        bound.to_code(bound.config_spec.default_config())


# A device read is refused whatever PyTorch kept or knows of the tensor.  The
# first two read a tensor of their own statement, which makes a symbol.  The
# others read a host tensor: one that a host statement has read before, whose
# symbol was dropped (PyTorch keeps the read on the tensor), and one whose
# value PyTorch knows and reads without a symbol.
_REFUSED = [
    (device_full_like, "torch.full_like()", "torch.full_like(x[tile], y[0])"),
    (device_new_full, "Tensor.new_full()", "x[tile].new_full([1], y[0] * 2)"),
    (device_behind_host, "torch.full_like()", "torch.full_like(x[tile], s)"),
    (device_of_a_host_constant, "torch.full_like()", "torch.full_like(x[tile], c)"),
]
_REFUSED_IDS = ["full_like", "new_full", "behind_a_host_read", "a_host_constant"]


def _refused(error: pytest.ExceptionInfo[BaseException], statement: str) -> None:
    assert statement in str(error.value)
    assert "x[tile] * 2" not in str(error.value)


@_BOUND_ON_CPU
@pytest.mark.parametrize(("kernel", "name", "statement"), _REFUSED, ids=_REFUSED_IDS)
def test_a_device_statement_that_reads_a_tensor_as_a_number_is_refused(
    kernel: helion.Kernel, name: str, statement: str
) -> None:
    """The refusal names the call and stands at the call's statement, in
    whichever device loop that is."""
    refusal = f"{name} with a tensor where it takes a number"
    with (
        cpu_render_target(),
        pytest.raises(helion.exc.NotAllowedOnDevice, match=re.escape(refusal)) as error,
    ):
        cpu_bind(kernel, _operands())
    _refused(error, statement)


@skipUnlessBackends(["pallas"])
@pytest.mark.parametrize(("kernel", "name", "statement"), _REFUSED, ids=_REFUSED_IDS)
def test_a_device_statement_that_reads_a_tensor_as_a_number_is_refused_under_pallas(
    kernel: helion.Kernel, name: str, statement: str
) -> None:
    """The same refusals where the tensors are CPU tensors, whose values
    PyTorch knows where it made them from numbers."""
    refusal = f"{name} with a tensor where it takes a number"
    operands = tuple(operand.to(DEVICE) for operand in _operands())
    with pytest.raises(
        helion.exc.NotAllowedOnDevice, match=re.escape(refusal)
    ) as error:
        kernel.bind(operands)
    _refused(error, statement)


@skipUnlessBackends(["pallas"])
def test_a_device_statement_that_reads_its_own_constant_tensor_equals_eager() -> None:
    """Left as it was: PyTorch reads a tensor that the device statement made
    from a number as that number, and the statement compiles."""
    x, y, out = (operand.to(DEVICE) for operand in _operands())
    torch.testing.assert_close(device_of_its_own_constant(x, y, out), x + 2.5)


@dataclasses.dataclass
class _Holder:
    sizes: torch.Size
    count: int


def test_which_symbols_a_result_holds() -> None:
    """A fresh symbol that a call's result holds is a value that depends on
    data, and is not taken for a number that the call read.  The holder is
    the symbolic number, a container that ``tree_leaves`` opens (a
    ``torch.Size`` is one), or a dataclass, which ``tree_leaves`` leaves
    closed.  A tensor's size is told from a number by the holders asked for."""
    size = ShapeEnv().create_unbacked_symint()
    symbol = free_symbols(size)
    assert len(symbol) == 1
    assert _held_symbols(size) == symbol
    assert _held_symbols(torch.Size([size, 1])) == symbol
    assert _held_symbols({"sizes": [(size, 2)]}) == symbol
    assert _held_symbols(_Holder(torch.Size([size]), 1)) == symbol
    assert _held_symbols([_Holder(torch.Size([2]), 1), 2.5]) == set()
    assert _held_symbols(_Holder(torch.Size([size]), 1), (torch.Tensor,)) == set()


@skipUnlessBackends(["pallas"])
@pytest.mark.parametrize(("kernel", "statements"), _HOST, ids=_HOST_IDS)
def test_a_host_statement_that_reads_a_tensor_as_a_number_equals_eager(
    kernel: helion.Kernel, statements: list[str]
) -> None:
    x, y, out = (operand.to(DEVICE) for operand in _operands())
    filled = {
        host_full_like: torch.full_like(x, y[0]),
        host_full: torch.full([64], y[0] * 2, dtype=x.dtype, device=x.device),
        host_new_full: x.new_full([64], y.sum()),
        host_twice: torch.full_like(x, y[0]) + x.new_full([64], y[0]),
    }[kernel]
    torch.testing.assert_close(kernel(x, y, out), x + filled)
