"""What Python decides from a name of a tensor while a kernel is traced.

``w = y`` in device code binds ``w`` to a copy of ``y`` in the tracer:
another object, laid out anew.  A layout read through the name
(``w.stride(0)``, ``w.is_contiguous()``) and an identity comparison
(``w is y``) are decided while the kernel is traced.  Where the kernel's
source binds ``w`` once and ``y`` at most once, they are asked of the tensor
that the name names, so the kernel has the code of the one that uses the
tensor's own name.  The body of a loop and the arm of a branch read a name
bound outside them through another copy, which is followed in the same way
for a name with at most one binding.  A view of the name (``w.t()``) is
another object than the tensor, and a name with a second binding may hold
another value on each trip of a loop: both are asked themselves.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch

import helion
from helion._compiler.host_function import CompilerState
from helion._testing import skipIfRefEagerMark
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import cpu_bind
from helion._testing.triton_codegen import interpret_triton_selection
import helion.language as hl

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

# These tests inspect tensor provenance or the code generated from it.
# Reference mode runs the kernel's Python, where a name is the tensor.
pytestmark = [
    pytest.mark.cpu_only,
    skipIfRefEagerMark("reads generated code, which ref mode does not build"),
]

# One render a kernel, tensor and shape mode: twins are shared between the
# cases.
_CODES: dict[tuple[str, str, bool], tuple[str, str]] = {}


def test_a_join_can_revisit_a_copy_but_must_distinguish_views() -> None:
    state = CompilerState()
    source = value = torch.empty(4)
    for _ in range(8):
        # An in-place method in a branch returns its copy of the input.
        copy = torch.empty_like(value)
        state.record_ssa_copy(copy, (value,))
        state.named_copies[copy.untyped_storage()] = copy
        joined = torch.empty_like(value)
        state.record_ssa_copy(joined, (value, copy))
        value = joined
    assert state.ssa_source(value) is source
    assert state.named_tensor(value) is source

    # These leaves have one storage but are different tensor objects.
    other = source.view_as(source)
    mixed = torch.empty_like(value)
    state.record_ssa_copy(mixed, (value, other))
    assert state.ssa_source(mixed) is None
    assert state.named_tensor(mixed) is mixed
    # The later ambiguous join also invalidates its inputs.
    assert state.ssa_source(value) is None


def _vector() -> torch.Tensor:
    return torch.arange(8, dtype=torch.float32)


def _strided() -> torch.Tensor:
    # Every second element of a tensor: a stride of 2, not contiguous.
    return torch.arange(16, dtype=torch.float32)[::2]


def _matrix() -> torch.Tensor:
    # Strides (6, 1); those of its transpose are (1, 6).
    return torch.arange(24, dtype=torch.float32).reshape(4, 6)


def _dense() -> torch.Tensor:
    return _vector() + 100


def _code(
    fn: Callable[..., torch.Tensor],
    y: Callable[[], torch.Tensor],
    static_shapes: bool,
) -> tuple[str, str]:
    """The kernel's code at its default config for the tensor that ``y``
    makes: as generated, and without its comments and with its own name
    written ``KERNEL``.  Two kernels that differ in a name of a tensor alone
    have one such text."""
    key = (fn.__name__, y.__name__, static_shapes)
    if key not in _CODES:
        kernel = helion.kernel(fn, static_shapes=static_shapes, autotune_effort="none")
        bound = cpu_bind(kernel, (_vector(), y(), _vector() + 200))
        code = bound.to_code(bound.config_spec.default_config())
        lines = [
            line for line in code.splitlines() if not line.lstrip().startswith("#")
        ]
        _CODES[key] = (code, "\n".join(lines).replace(fn.__name__, "KERNEL"))
    return _CODES[key]


def stride_of_the_tensor(
    x: torch.Tensor, y: torch.Tensor, z: torch.Tensor
) -> torch.Tensor:
    out = torch.zeros_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] + y.stride(0)
    return out


def stride_through_a_name(
    x: torch.Tensor, y: torch.Tensor, z: torch.Tensor
) -> torch.Tensor:
    out = torch.zeros_like(x)
    for tile in hl.tile(x.size(0)):
        w = y
        out[tile] = x[tile] + w.stride(0)
    return out


def strides_of_the_tensor(
    x: torch.Tensor, y: torch.Tensor, z: torch.Tensor
) -> torch.Tensor:
    out = torch.zeros_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] + y.stride()[0]
    return out


def strides_through_a_name_of_a_name(
    x: torch.Tensor, y: torch.Tensor, z: torch.Tensor
) -> torch.Tensor:
    out = torch.zeros_like(x)
    for tile in hl.tile(x.size(0)):
        w = y
        v = w
        out[tile] = x[tile] + v.stride()[0]
    return out


def contiguity_of_the_tensor(
    x: torch.Tensor, y: torch.Tensor, z: torch.Tensor
) -> torch.Tensor:
    out = torch.zeros_like(x)
    for tile in hl.tile(x.size(0)):
        if y.is_contiguous():
            out[tile] = x[tile] + 1
        else:
            out[tile] = x[tile] + 2
    return out


def contiguity_through_a_name(
    x: torch.Tensor, y: torch.Tensor, z: torch.Tensor
) -> torch.Tensor:
    out = torch.zeros_like(x)
    for tile in hl.tile(x.size(0)):
        w = y
        if w.is_contiguous():
            out[tile] = x[tile] + 1
        else:
            out[tile] = x[tile] + 2
    return out


def stride_of_the_tensor_in_a_helper(
    x: torch.Tensor, y: torch.Tensor, z: torch.Tensor
) -> torch.Tensor:
    out = torch.zeros_like(x)

    def first_stride(t):
        return t.stride(0)

    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] + first_stride(y)
    return out


def stride_of_a_name_in_a_helper(
    x: torch.Tensor, y: torch.Tensor, z: torch.Tensor
) -> torch.Tensor:
    out = torch.zeros_like(x)

    def first_stride(t):
        return t.stride(0)

    for tile in hl.tile(x.size(0)):
        w = y
        out[tile] = x[tile] + first_stride(w)
    return out


def stride_of_the_transposed_tensor(
    x: torch.Tensor, y: torch.Tensor, z: torch.Tensor
) -> torch.Tensor:
    out = torch.zeros_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] + y.t().stride(0)
    return out


def stride_of_a_transposed_view_of_a_name(
    x: torch.Tensor, y: torch.Tensor, z: torch.Tensor
) -> torch.Tensor:
    out = torch.zeros_like(x)
    for tile in hl.tile(x.size(0)):
        w = y
        out[tile] = x[tile] + w.t().stride(0)
    return out


@pytest.mark.parametrize(
    ("named", "twin", "y", "static_shapes"),
    [
        (stride_through_a_name, stride_of_the_tensor, _strided, True),
        # Without static shapes the stride is a symbol of the host tensor.
        (stride_through_a_name, stride_of_the_tensor, _strided, False),
        (strides_through_a_name_of_a_name, strides_of_the_tensor, _strided, False),
        (contiguity_through_a_name, contiguity_of_the_tensor, _strided, True),
        (contiguity_through_a_name, contiguity_of_the_tensor, _strided, False),
        (
            stride_of_a_name_in_a_helper,
            stride_of_the_tensor_in_a_helper,
            _strided,
            True,
        ),
        # The view is of the name's copy and has the copy's storage: it is
        # read itself, not as the tensor that the copy names.
        (
            stride_of_a_transposed_view_of_a_name,
            stride_of_the_transposed_tensor,
            _matrix,
            True,
        ),
    ],
)
def test_a_layout_read_through_a_name_has_the_code_of_the_tensor(
    named: Callable[..., torch.Tensor],
    twin: Callable[..., torch.Tensor],
    y: Callable[[], torch.Tensor],
    static_shapes: bool,
) -> None:
    assert _code(named, y, static_shapes)[1] == _code(twin, y, static_shapes)[1]


def tensor_is_itself(x: torch.Tensor, y: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    out = torch.zeros_like(x)
    for tile in hl.tile(x.size(0)):
        if y is y:
            out[tile] = 1
        else:
            out[tile] = 2
    return out


def name_is_the_tensor(
    x: torch.Tensor, y: torch.Tensor, z: torch.Tensor
) -> torch.Tensor:
    out = torch.zeros_like(x)
    for tile in hl.tile(x.size(0)):
        w = y
        if w is y:
            out[tile] = 1
        else:
            out[tile] = 2
    return out


def name_of_a_name_is_the_tensor(
    x: torch.Tensor, y: torch.Tensor, z: torch.Tensor
) -> torch.Tensor:
    out = torch.zeros_like(x)
    for tile in hl.tile(x.size(0)):
        w = y
        v = w
        if v is y:
            out[tile] = 1
        else:
            out[tile] = 2
    return out


def two_names_of_one_tensor(
    x: torch.Tensor, y: torch.Tensor, z: torch.Tensor
) -> torch.Tensor:
    out = torch.zeros_like(x)
    for tile in hl.tile(x.size(0)):
        w = y
        v = y
        if w is v:
            out[tile] = 1
        else:
            out[tile] = 2
    return out


def tensor_is_not_itself(
    x: torch.Tensor, y: torch.Tensor, z: torch.Tensor
) -> torch.Tensor:
    out = torch.zeros_like(x)
    for tile in hl.tile(x.size(0)):
        if y is not y:
            out[tile] = 1
        else:
            out[tile] = 2
    return out


def name_is_not_the_tensor(
    x: torch.Tensor, y: torch.Tensor, z: torch.Tensor
) -> torch.Tensor:
    out = torch.zeros_like(x)
    for tile in hl.tile(x.size(0)):
        w = y
        if w is not y:
            out[tile] = 1
        else:
            out[tile] = 2
    return out


def name_is_another_tensor(
    x: torch.Tensor, y: torch.Tensor, z: torch.Tensor
) -> torch.Tensor:
    out = torch.zeros_like(x)
    for tile in hl.tile(x.size(0)):
        w = y
        if w is z:
            out[tile] = 1
        else:
            out[tile] = 2
    return out


def device_value_is_itself(
    x: torch.Tensor, y: torch.Tensor, z: torch.Tensor
) -> torch.Tensor:
    out = torch.zeros_like(x)
    for tile in hl.tile(x.size(0)):
        a = x[tile]
        if a is a:
            out[tile] = a + 1
        else:
            out[tile] = a + 2
    return out


def name_of_a_device_value_is_the_value(
    x: torch.Tensor, y: torch.Tensor, z: torch.Tensor
) -> torch.Tensor:
    out = torch.zeros_like(x)
    for tile in hl.tile(x.size(0)):
        a = x[tile]
        b = a
        if b is a:
            out[tile] = a + 1
        else:
            out[tile] = a + 2
    return out


def name_of_a_value_that_was_replaced(
    x: torch.Tensor, y: torch.Tensor, z: torch.Tensor
) -> torch.Tensor:
    out = torch.zeros_like(x)
    for tile in hl.tile(x.size(0)):
        a = x[tile]
        b = a
        a = a + 1
        if b is a:
            out[tile] = a + 1
        else:
            out[tile] = a + 2
    return out


def view_of_a_name_of_a_device_value(
    x: torch.Tensor, y: torch.Tensor, z: torch.Tensor
) -> torch.Tensor:
    out = torch.zeros_like(x)
    for tile in hl.tile(x.size(0)):
        a = x[tile]
        b = a
        if b.view(-1) is a:
            out[tile] = a + 1
        else:
            out[tile] = a + 2
    return out


@pytest.mark.parametrize(
    ("named", "twin", "static_shapes"),
    [
        (name_is_the_tensor, tensor_is_itself, True),
        (name_is_the_tensor, tensor_is_itself, False),
        (name_of_a_name_is_the_tensor, tensor_is_itself, True),
        (two_names_of_one_tensor, tensor_is_itself, True),
        (name_is_not_the_tensor, tensor_is_not_itself, True),
        # A name of one tensor is not another tensor: the arm of ``is not``.
        (name_is_another_tensor, tensor_is_not_itself, True),
        (name_of_a_device_value_is_the_value, device_value_is_itself, True),
    ],
)
def test_a_name_is_the_tensor_that_it_names(
    named: Callable[..., torch.Tensor],
    twin: Callable[..., torch.Tensor],
    static_shapes: bool,
) -> None:
    named_code = _code(named, _dense, static_shapes)[1]
    assert named_code == _code(twin, _dense, static_shapes)[1]


def stride_by_the_class_of_the_tensor(
    x: torch.Tensor, y: torch.Tensor, z: torch.Tensor
) -> torch.Tensor:
    out = torch.zeros_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] + torch.Tensor.stride(y, 0)
    return out


def stride_by_the_class_of_a_name(
    x: torch.Tensor, y: torch.Tensor, z: torch.Tensor
) -> torch.Tensor:
    out = torch.zeros_like(x)
    for tile in hl.tile(x.size(0)):
        w = y
        out[tile] = x[tile] + torch.Tensor.stride(w, 0)
    return out


def contiguity_by_the_class_of_the_tensor(
    x: torch.Tensor, y: torch.Tensor, z: torch.Tensor
) -> torch.Tensor:
    out = torch.zeros_like(x)
    for tile in hl.tile(x.size(0)):
        if torch.Tensor.is_contiguous(y):
            out[tile] = x[tile] + 1
        else:
            out[tile] = x[tile] + 2
    return out


def contiguity_by_the_class_of_a_name(
    x: torch.Tensor, y: torch.Tensor, z: torch.Tensor
) -> torch.Tensor:
    out = torch.zeros_like(x)
    for tile in hl.tile(x.size(0)):
        w = y
        if torch.Tensor.is_contiguous(w):
            out[tile] = x[tile] + 1
        else:
            out[tile] = x[tile] + 2
    return out


def stride_by_getattr_of_the_tensor(
    x: torch.Tensor, y: torch.Tensor, z: torch.Tensor
) -> torch.Tensor:
    out = torch.zeros_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] + getattr(y, "stride")(0)  # noqa: B009
    return out


def stride_by_getattr_of_a_name(
    x: torch.Tensor, y: torch.Tensor, z: torch.Tensor
) -> torch.Tensor:
    out = torch.zeros_like(x)
    for tile in hl.tile(x.size(0)):
        w = y
        out[tile] = x[tile] + getattr(w, "stride")(0)  # noqa: B009
    return out


def identity_by_id_of_the_tensor(
    x: torch.Tensor, y: torch.Tensor, z: torch.Tensor
) -> torch.Tensor:
    out = torch.zeros_like(x)
    for tile in hl.tile(x.size(0)):
        if id(y) == id(y):
            out[tile] = 1
        else:
            out[tile] = 2
    return out


def identity_by_id_of_a_name(
    x: torch.Tensor, y: torch.Tensor, z: torch.Tensor
) -> torch.Tensor:
    out = torch.zeros_like(x)
    for tile in hl.tile(x.size(0)):
        w = y
        if id(w) == id(y):
            out[tile] = 1
        else:
            out[tile] = 2
    return out


@pytest.mark.parametrize(
    ("named", "twin", "y", "static_shapes"),
    [
        # A stride spelled as a call has the code of the attribute of the
        # tensor's own name, which reads the layout of each call
        # (test_device_tensor_stride.py): a twin in the same spelling would
        # share a stride taken from the layout that the kernel was bound
        # with.  Without static shapes that layout is a dense matrix's,
        # whose first stride the fake tensor has as its second size.
        (stride_by_the_class_of_the_tensor, stride_of_the_tensor, _matrix, False),
        (stride_by_the_class_of_a_name, stride_of_the_tensor, _strided, True),
        (stride_by_the_class_of_a_name, stride_of_the_tensor, _matrix, False),
        (stride_by_getattr_of_the_tensor, stride_of_the_tensor, _matrix, False),
        (stride_by_getattr_of_a_name, stride_of_the_tensor, _strided, True),
        (stride_by_getattr_of_a_name, stride_of_the_tensor, _matrix, False),
        (
            contiguity_by_the_class_of_a_name,
            contiguity_by_the_class_of_the_tensor,
            _strided,
            True,
        ),
        (identity_by_id_of_a_name, identity_by_id_of_the_tensor, _strided, True),
    ],
)
def test_a_read_spelled_as_a_call_has_the_code_of_the_tensor(
    named: Callable[..., torch.Tensor],
    twin: Callable[..., torch.Tensor],
    y: Callable[[], torch.Tensor],
    static_shapes: bool,
) -> None:
    # ``torch.Tensor.stride(w, 0)``, ``getattr(w, "stride")(0)`` and
    # ``id(w)`` take the name as an argument and make no node either.
    assert _code(named, y, static_shapes)[1] == _code(twin, y, static_shapes)[1]


@skipUnlessBackends(["triton"])
@pytest.mark.parametrize(
    "fn",
    [
        stride_of_the_tensor,
        stride_through_a_name,
        stride_by_the_class_of_the_tensor,
        stride_by_the_class_of_a_name,
        stride_by_getattr_of_the_tensor,
        stride_by_getattr_of_a_name,
    ],
)
def test_a_stride_read_follows_the_layout_of_each_call(
    fn: Callable[..., torch.Tensor],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Without static shapes a bound kernel is called with other layouts of
    # the shape it was bound with: the code made for a dense matrix, whose
    # first stride is its second size, runs with a padded one.
    code = _code(fn, _matrix, False)[0]
    padded = torch.empty_strided(_matrix().shape, (20, 1))
    result = interpret_triton_selection(
        code, (_vector(), padded, _vector() + 200), tmp_path / "kernel.py", monkeypatch
    )
    torch.testing.assert_close(result, _vector() + 20)


def _cube() -> torch.Tensor:
    # Strides (12, 4, 1).
    return torch.zeros(2, 3, 4)


def _permuted_cube() -> torch.Tensor:
    # The cube's shape with strides (1, 8, 2).
    return torch.zeros(3, 4, 2).permute(2, 0, 1)


def size_at_a_made_tensor_s_stride(
    x: torch.Tensor, y: torch.Tensor, z: torch.Tensor
) -> torch.Tensor:
    made = torch.empty((3, 4), device=x.device)
    n = made.size(made.stride(1))
    out = torch.zeros_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] + n
    return out


def size_at_a_made_tensor_s_stride_by_the_class(
    x: torch.Tensor, y: torch.Tensor, z: torch.Tensor
) -> torch.Tensor:
    made = torch.empty((3, 4), device=x.device)
    n = made.size(torch.Tensor.stride(made, 1))
    out = torch.zeros_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] + n
    return out


def size_at_a_made_tensor_s_stride_by_getattr(
    x: torch.Tensor, y: torch.Tensor, z: torch.Tensor
) -> torch.Tensor:
    made = torch.empty((3, 4), device=x.device)
    n = made.size(getattr(made, "stride")(1))  # noqa: B009
    out = torch.zeros_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] + n
    return out


def size_at_a_made_tensor_s_stride_in_the_loop(
    x: torch.Tensor, y: torch.Tensor, z: torch.Tensor
) -> torch.Tensor:
    made = torch.empty((3, 4), device=x.device)
    out = torch.zeros_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] + made.size(made.stride(1))
    return out


def size_at_the_stride_of_a_name_of_a_made_tensor(
    x: torch.Tensor, y: torch.Tensor, z: torch.Tensor
) -> torch.Tensor:
    made = torch.empty((3, 4), device=x.device)
    out = torch.zeros_like(x)
    for tile in hl.tile(x.size(0)):
        w = made
        out[tile] = x[tile] + w.size(torch.Tensor.stride(w, 1))
    return out


def size_at_a_specialized_stride(
    x: torch.Tensor, y: torch.Tensor, z: torch.Tensor
) -> torch.Tensor:
    hl.specialize(y.stride(2))
    n = y.size(y.stride(2))
    out = torch.zeros_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] + n
    return out


def size_at_a_specialized_stride_by_the_class(
    x: torch.Tensor, y: torch.Tensor, z: torch.Tensor
) -> torch.Tensor:
    hl.specialize(y.stride(2))
    n = y.size(torch.Tensor.stride(y, 2))
    out = torch.zeros_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] + n
    return out


def size_at_a_specialized_stride_by_getattr(
    x: torch.Tensor, y: torch.Tensor, z: torch.Tensor
) -> torch.Tensor:
    hl.specialize(y.stride(2))
    n = y.size(getattr(y, "stride")(2))  # noqa: B009
    out = torch.zeros_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] + n
    return out


def size_at_an_argument_s_stride(
    x: torch.Tensor, y: torch.Tensor, z: torch.Tensor
) -> torch.Tensor:
    n = y.size(y.stride(2))
    out = torch.zeros_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] + n
    return out


def size_at_an_argument_s_stride_by_the_class(
    x: torch.Tensor, y: torch.Tensor, z: torch.Tensor
) -> torch.Tensor:
    n = y.size(torch.Tensor.stride(y, 2))
    out = torch.zeros_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] + n
    return out


def size_at_an_argument_s_stride_by_getattr(
    x: torch.Tensor, y: torch.Tensor, z: torch.Tensor
) -> torch.Tensor:
    n = y.size(getattr(y, "stride")(2))  # noqa: B009
    out = torch.zeros_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile] + n
    return out


def test_a_stride_that_every_call_has_is_a_literal_in_the_loop() -> None:
    # Without static shapes a stride is a symbol of the layout that a call
    # has, unless every call has it: that of a tensor that the kernel makes
    # is a literal, so ``size`` takes it as a dimension, also through a name
    # and spelled as the class's method.
    twin = _code(size_at_a_made_tensor_s_stride_in_the_loop, _matrix, False)[1]
    named = _code(size_at_the_stride_of_a_name_of_a_made_tensor, _matrix, False)[1]
    assert named == twin


@skipUnlessBackends(["triton"])
@pytest.mark.parametrize(
    ("fn", "y", "size"),
    [
        # The made tensor's strides are (4, 1): the size of dimension 1.
        (size_at_a_made_tensor_s_stride, _matrix, 4),
        (size_at_a_made_tensor_s_stride_by_the_class, _matrix, 4),
        (size_at_a_made_tensor_s_stride_by_getattr, _matrix, 4),
        # A stride that ``hl.specialize`` fixed, at two layouts of one shape:
        # the cube's last stride is 1 and the permuted one's 2, so the size
        # is that of dimension 1 and of dimension 2.
        (size_at_a_specialized_stride, _cube, 3),
        (size_at_a_specialized_stride_by_the_class, _cube, 3),
        (size_at_a_specialized_stride_by_getattr, _cube, 3),
        (size_at_a_specialized_stride, _permuted_cube, 4),
        (size_at_a_specialized_stride_by_the_class, _permuted_cube, 4),
        (size_at_a_specialized_stride_by_getattr, _permuted_cube, 4),
    ],
)
def test_a_stride_that_every_call_has_is_a_literal(
    fn: Callable[..., torch.Tensor],
    y: Callable[[], torch.Tensor],
    size: int,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Each spelling of the read gives ``size`` a literal without static
    # shapes: nine kernels and layouts, each bound once.
    code = _code(fn, y, False)[0]
    result = interpret_triton_selection(
        code, (_vector(), y(), _vector() + 200), tmp_path / "kernel.py", monkeypatch
    )
    torch.testing.assert_close(result, _vector() + size)


@pytest.mark.parametrize(
    "fn",
    [
        size_at_an_argument_s_stride,
        size_at_an_argument_s_stride_by_the_class,
        size_at_an_argument_s_stride_by_getattr,
    ],
)
def test_a_stride_that_a_call_decides_is_no_literal(
    fn: Callable[..., torch.Tensor],
) -> None:
    # An argument's stride is that of each call's layout without static
    # shapes, in every spelling: it cannot stand where a literal is needed.
    # A literal there would be the stride of the layout that the kernel was
    # bound with, for every later layout.
    kernel = helion.kernel(fn, static_shapes=False, autotune_effort="none")
    with pytest.raises(
        helion.exc.TypeInferenceError, match=r"Tensor\.size\(\) args must be literals"
    ):
        cpu_bind(kernel, (_vector(), _cube(), _vector() + 200))


def value_compared_in_a_loop_that_replaces_it(
    x: torch.Tensor, y: torch.Tensor, z: torch.Tensor
) -> torch.Tensor:
    out = torch.zeros_like(x)
    for tile in hl.tile(x.size(0)):
        a = x[tile]
        b = a
        for _ in hl.grid(2):
            if a is b:
                out[tile] = 1
            else:
                out[tile] = 2
            a = a + 1
    return out


def name_bound_in_a_loop_and_compared_behind_it(
    x: torch.Tensor, y: torch.Tensor, z: torch.Tensor
) -> torch.Tensor:
    out = torch.zeros_like(x)
    for tile in hl.tile(x.size(0)):
        a = x[tile]
        b = a
        c = a
        for _ in hl.grid(4):
            c = b
            b = b + 1
        if c is a:
            out[tile] = a + 1
        else:
            out[tile] = a + 2
    return out


@skipUnlessBackends(["triton"])
@pytest.mark.parametrize(
    ("fn", "expected"),
    [
        # The second trip compares the ``a`` of the first trip's last line.
        (value_compared_in_a_loop_that_replaces_it, lambda x: torch.full_like(x, 2)),
        # ``c`` is the ``b`` of the loop's third trip.
        (name_bound_in_a_loop_and_compared_behind_it, lambda x: x + 2),
    ],
)
def test_a_name_with_a_second_binding_is_asked_itself(
    fn: Callable[..., torch.Tensor],
    expected: Callable[[torch.Tensor], torch.Tensor],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A loop that binds a name again gives it another value on each trip:
    # what the tracer reads once says nothing of the next, and such a name
    # is followed nowhere, in the loop or behind it.
    code = _code(fn, _dense, True)[0]
    result = interpret_triton_selection(
        code,
        (_vector(), _dense(), _vector() + 200),
        tmp_path / "kernel.py",
        monkeypatch,
    )
    torch.testing.assert_close(result, expected(_vector()))


def name_compared_in_an_inner_loop(
    x: torch.Tensor, y: torch.Tensor, z: torch.Tensor
) -> torch.Tensor:
    out = torch.zeros_like(x)
    for tile in hl.tile(x.size(0)):
        a = x[tile]
        b = a
        for _ in hl.grid(2):
            if b is a:
                out[tile] = a + 1
            else:
                out[tile] = a + 2
    return out


def name_compared_in_an_arm(
    x: torch.Tensor, y: torch.Tensor, z: torch.Tensor
) -> torch.Tensor:
    out = torch.zeros_like(x)
    for tile in hl.tile(x.size(0)):
        a = x[tile]
        b = a
        if x[0] > -1:
            if b is a:
                out[tile] = a + 1
            else:
                out[tile] = a + 2
    return out


@skipUnlessBackends(["triton"])
@pytest.mark.parametrize(
    "fn", [name_compared_in_an_inner_loop, name_compared_in_an_arm]
)
def test_a_read_in_a_body_follows_a_name_bound_outside_it(
    fn: Callable[..., torch.Tensor],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A loop's body and a branch's arm read the values bound outside them
    # through copies of their own.  A name with one binding is not bound
    # again inside: its copy there is the object that the name holds
    # outside, on every trip and in either arm.
    code = _code(fn, _dense, True)[0]
    result = interpret_triton_selection(
        code,
        (_vector(), _dense(), _vector() + 200),
        tmp_path / "kernel.py",
        monkeypatch,
    )
    torch.testing.assert_close(result, _vector() + 1)


@skipUnlessBackends(["triton"])
@pytest.mark.parametrize(
    ("fn", "y", "expected"),
    [
        (stride_through_a_name, _strided, lambda x: x + 2),
        (contiguity_through_a_name, _strided, lambda x: x + 2),
        (name_is_the_tensor, _strided, torch.ones_like),
        (name_of_a_device_value_is_the_value, _strided, lambda x: x + 1),
        # ``a = a + 1`` gave ``a`` another value than the one ``b`` names.
        (name_of_a_value_that_was_replaced, _strided, lambda x: x + 3),
        # A view of a name is another object than the value: the else arm.
        (view_of_a_name_of_a_device_value, _strided, lambda x: x + 2),
        # The first stride of the transposed matrix is 1, the matrix's is 6.
        (stride_of_a_transposed_view_of_a_name, _matrix, lambda x: x + 1),
    ],
)
def test_a_read_through_a_name_computes_what_eager_computes(
    fn: Callable[..., torch.Tensor],
    y: Callable[[], torch.Tensor],
    expected: Callable[[torch.Tensor], torch.Tensor],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    code = _code(fn, y, True)[0]
    result = interpret_triton_selection(
        code, (_vector(), y(), _vector() + 200), tmp_path / "kernel.py", monkeypatch
    )
    torch.testing.assert_close(result, expected(_vector()))
