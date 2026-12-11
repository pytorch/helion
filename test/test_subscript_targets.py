"""A subscript as the target of an augmented assignment or of a loop in
device code.

``WalkDeviceAST._assign`` stores a tensor into a tensor for such a target
and asserted both.  The assertions were wrong four ways:

- An item of a list or a dict as the target, and a number for a tensor,
  are valid Python and ended in ``InternalError: AssertionError``.  They
  are refused with ``NonTensorSubscriptAssign``; the plain assignment
  ``items[0] = ...`` is another statement (``WalkDeviceAST.visit_Assign``)
  and compiles.
- A stack tensor is no ``torch.Tensor`` and ended in the same error, though
  ``hl.store`` takes one.  It is stored, as by the plain assignment.
- A tensor that device code computed passed them and failed in the code
  generation of the store.  It gets the plain assignment's
  ``DeviceTensorSubscriptAssignmentNotAllowed``.
- A tensor of the host that a loop hands over as its element passed them
  and was stored without being loaded: the generated code named a
  placeholder.  It is refused with ``HostTensorDirectUsage``.
"""

from __future__ import annotations

from pathlib import Path
import tempfile

import pytest
import torch

import helion
from helion import exc
from helion._testing import RefEagerTestDisabled
from helion._testing import TestCase
from helion._testing import onlyBackends
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import cpu_target
from helion._testing.triton_codegen import interpret_triton_selection
import helion.language as hl

pytestmark = pytest.mark.cpu_only


def _item_of_a_list_augmented(x: torch.Tensor) -> torch.Tensor:
    """``x + 1`` in Python."""
    out = torch.zeros_like(x)
    for tile in hl.tile(x.size(0)):
        items = [x[tile]]
        items[0] += 1
        out[tile] = items[0]
    return out


def _items_of_a_list_augmented_by_a_loop_index(x: torch.Tensor) -> torch.Tensor:
    """``x + 3`` in Python: 1 and 2 are added to the two items."""
    out = torch.zeros_like(x)
    for tile in hl.tile(x.size(0)):
        items = [x[tile], x[tile]]
        for i in hl.static_range(2):
            items[i] += i + 1
        out[tile] = items[0] + items[1] - x[tile]
    return out


def _item_of_a_dict_augmented(x: torch.Tensor) -> torch.Tensor:
    """``x + 2`` in Python."""
    out = torch.zeros_like(x)
    for tile in hl.tile(x.size(0)):
        entries = {"a": x[tile]}
        entries["a"] += 2
        out[tile] = entries["a"]
    return out


def _item_of_a_list_as_a_loop_target(x: torch.Tensor) -> torch.Tensor:
    """``x + 2`` in Python: the item is the loop's last index."""
    out = torch.zeros_like(x)
    for tile in hl.tile(x.size(0)):
        items = [0, 0]
        for items[0] in hl.static_range(3):
            pass
        out[tile] = x[tile] + items[0]
    return out


def _item_of_a_list_as_the_target_of_a_loop_over_a_name(
    x: torch.Tensor,
) -> torch.Tensor:
    """``x + 5`` in Python.  The tuple is read by its name, so the loop is
    not unrolled into assignments before the lowering."""
    out = torch.zeros_like(x)
    for tile in hl.tile(x.size(0)):
        items = [0, 0]
        numbers = (4, 5)
        for items[1] in numbers:
            pass
        out[tile] = x[tile] + items[1]
    return out


def _slice_of_a_tensor_as_a_loop_target(x: torch.Tensor) -> torch.Tensor:
    """``x + 2`` in Python: the slice holds the loop's last index."""
    out = torch.zeros_like(x)
    for tile in hl.tile(x.size(0)):
        for out[tile] in hl.static_range(3):
            pass
        out[tile] = out[tile] + x[tile]
    return out


def _slice_of_a_device_tensor_augmented(x: torch.Tensor) -> torch.Tensor:
    """``x * 2 + 1`` in Python.  ``tmp`` is computed in device code: it has
    no memory to store into."""
    out = torch.zeros_like(x)
    for tile in hl.tile(x.size(0)):
        tmp = x[tile] * 2
        tmp[:] += 1
        out[tile] = tmp
    return out


def _slice_of_a_device_tensor_assigned(x: torch.Tensor) -> torch.Tensor:
    """The plain assignment of the kernel above."""
    out = torch.zeros_like(x)
    for tile in hl.tile(x.size(0)):
        tmp = x[tile] * 2
        tmp[:] = tmp[:] + 1
        out[tile] = tmp
    return out


def _slice_of_a_stack_tensor_augmented(
    x: torch.Tensor, dev_ptrs: torch.Tensor, example: torch.Tensor
) -> None:
    hl.specialize(dev_ptrs.size(0))
    for tile in hl.tile(x.size(0)):
        tensors = hl.stacktensor_like(example, dev_ptrs[:])
        tensors[tile] += x[tile][None, :]


# The plain assignment of the kernel above.  No docstring: the generated
# wrapper would carry it, and the two kernels' code is compared.
def _slice_of_a_stack_tensor_assigned_its_sum(
    x: torch.Tensor, dev_ptrs: torch.Tensor, example: torch.Tensor
) -> None:
    hl.specialize(dev_ptrs.size(0))
    for tile in hl.tile(x.size(0)):
        tensors = hl.stacktensor_like(example, dev_ptrs[:])
        tensors[tile] = tensors[tile] + x[tile][None, :]


def _host_tensor_as_a_loop_element(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """``x`` in Python.  The loop hands over ``x`` itself, a tensor of the
    host that no device statement has loaded."""
    out = torch.zeros_like(x)
    sources = (x, x)
    for _ in hl.grid(1):
        for out[:] in sources:
            pass
    return out


def _host_tensor_of_a_list_assigned_after_the_loop(
    x: torch.Tensor, y: torch.Tensor
) -> torch.Tensor:
    """``x`` in Python: the list holds ``x`` while the loop runs.  The
    compiler holds one type for the list, which the assignment after the
    loop changes: loading the element would store ``y``."""
    out = torch.zeros_like(x)
    sources = [x]
    for _ in hl.grid(1):
        for out[:] in sources:
            pass
    sources[0] = y
    return out


def _merged_host_tensor_as_a_loop_element(
    x: torch.Tensor, y: torch.Tensor
) -> torch.Tensor:
    """``y`` in Python: the branch that is not taken binds ``x``."""
    out = torch.zeros_like(x)
    if x.sum() > 1000000:
        v = x
    else:
        v = y
    sources = (v, v)
    for _ in hl.grid(1):
        for out[:] in sources:
            pass
    return out


def _host_tensor_as_a_loop_element_for_a_stack_tensor(
    values: torch.Tensor, dev_ptrs: torch.Tensor, example: torch.Tensor
) -> None:
    hl.specialize(dev_ptrs.size(0))
    sources = (values,)
    for _ in hl.grid(1):
        tensors = hl.stacktensor_like(example, dev_ptrs[:])
        for tensors[:] in sources:
            pass


def _host_tensor_assigned_twice(x: torch.Tensor) -> torch.Tensor:
    """``x``: the plain assignments load the tensor of the host."""
    out = torch.zeros_like(x)
    for _ in hl.grid(1):
        out[:] = x
        out[:] = x
    return out


def _slice_of_a_tensor_augmented(x: torch.Tensor) -> torch.Tensor:
    """``x + 3``: a tensor is stored into a tensor."""
    out = torch.zeros_like(x)
    for tile in hl.tile(x.size(0)):
        out[tile] = x[tile]
        out[tile] += 3
    return out


def _item_of_a_list_assigned_its_sum(x: torch.Tensor) -> torch.Tensor:
    """``x + 1``: the plain assignment that the augmented one stands for."""
    out = torch.zeros_like(x)
    for tile in hl.tile(x.size(0)):
        items = [x[tile]]
        items[0] = items[0] + 1
        out[tile] = items[0]
    return out


def _item_of_a_list_as_the_target_of_a_loop_over_a_tuple(
    x: torch.Tensor,
) -> torch.Tensor:
    """``x + 5``: a loop over a tuple display is unrolled into assignment
    statements before the lowering (``StaticLoopUnroller``)."""
    out = torch.zeros_like(x)
    for tile in hl.tile(x.size(0)):
        items = [0, 0]
        for items[1] in (4, 5):
            pass
        out[tile] = x[tile] + items[1]
    return out


def _interpret(fn, x: torch.Tensor) -> torch.Tensor | None:
    """What the kernel bound on the CPU computes when its Triton code runs
    through Triton's CPU interpreter; ``None`` for another backend, whose
    code is generated and not run."""
    with cpu_target():
        bound = cpu_bind(helion.kernel(fn, static_shapes=True), (x,))
        code = bound.to_code(bound.config_spec.default_config())
    if bound.settings.backend != "triton":
        return None
    with (
        tempfile.TemporaryDirectory() as tmp,
        pytest.MonkeyPatch.context() as monkeypatch,
    ):
        result = interpret_triton_selection(
            code, (x,), Path(tmp) / "kernel.py", monkeypatch
        )
    assert isinstance(result, torch.Tensor)
    return result


def _code_without_comments(fn, args: tuple[torch.Tensor, ...]) -> list[str]:
    """The lines of the code generated for the kernel bound on the CPU,
    without the comments, which quote the kernel's source, and with the
    kernel's name replaced."""
    with cpu_target():
        bound = cpu_bind(helion.kernel(fn), args)
        code = bound.to_code(bound.config_spec.default_config())
    return [
        line.replace(fn.__name__, "kernel")
        for line in code.splitlines()
        if not line.lstrip().startswith("#")
    ]


@onlyBackends(["triton", "cute"])
class TestSubscriptTargetsInDeviceCode(RefEagerTestDisabled, TestCase):
    def test_item_of_a_list_or_dict_and_a_number_for_a_tensor_are_refused(self):
        x = torch.arange(8.0)
        for fn, expected, got in (
            (_item_of_a_list_augmented, x + 1, "SequenceType("),
            (_items_of_a_list_augmented_by_a_loop_index, x + 3, "SequenceType("),
            (_item_of_a_dict_augmented, x + 2, "DictType("),
            (_item_of_a_list_as_a_loop_target, x + 2, "SequenceType("),
            (
                _item_of_a_list_as_the_target_of_a_loop_over_a_name,
                x + 5,
                "SequenceType(",
            ),
            (_slice_of_a_tensor_as_a_loop_target, x + 2, "TensorType("),
        ):
            with self.subTest(kernel=fn.__name__):
                python = helion.kernel(fn, ref_mode=helion.RefMode.EAGER)(x)
                torch.testing.assert_close(python, expected, rtol=0, atol=0)
                with (
                    cpu_target(),
                    self.assertRaisesRegex(
                        exc.NonTensorSubscriptAssign,
                        "Expected tensor in subscript assignment, got "
                        + got.replace("(", r"\("),
                    ),
                ):
                    cpu_bind(helion.kernel(fn, static_shapes=True), (x,))

    def test_device_tensor_gets_the_error_of_the_plain_assignment(self):
        x = torch.arange(8.0)
        for fn in (
            _slice_of_a_device_tensor_augmented,
            _slice_of_a_device_tensor_assigned,
        ):
            with self.subTest(kernel=fn.__name__):
                python = helion.kernel(fn, ref_mode=helion.RefMode.EAGER)(x)
                torch.testing.assert_close(python, x * 2 + 1, rtol=0, atol=0)
                with (
                    cpu_target(),
                    self.assertRaisesRegex(
                        exc.DeviceTensorSubscriptAssignmentNotAllowed, "'tmp'"
                    ),
                ):
                    cpu_bind(helion.kernel(fn, static_shapes=True), (x,))

    def test_stack_tensor_is_stored_as_by_the_plain_assignment(self):
        """The augmented statement generates the code of ``tensors[tile] =
        tensors[tile] + ...``, line for line but for the comments that
        quote the source.  (test/test_stack_tensor.py runs both on a
        device.)"""
        x = torch.arange(16.0)
        args = (x, torch.zeros(3, dtype=torch.uint64), x)
        code = _code_without_comments(_slice_of_a_stack_tensor_augmented, args)
        self.assertIn("kernel", "\n".join(code))
        self.assertEqual(
            code,
            _code_without_comments(_slice_of_a_stack_tensor_assigned_its_sum, args),
        )

    def test_host_tensor_of_a_loop_is_refused(self):
        """A loop's element that is a tensor of the host is not loaded by
        this branch: the element comes from a container, and the compiler
        holds one type for a list, which a statement after the loop can
        change (the second kernel: loading would store ``y`` where Python
        stores ``x``)."""
        x = torch.arange(8.0)
        y = x + 100
        for fn, expected in (
            (_host_tensor_as_a_loop_element, x),
            (_host_tensor_of_a_list_assigned_after_the_loop, x),
            (_merged_host_tensor_as_a_loop_element, y),
        ):
            with self.subTest(kernel=fn.__name__):
                python = helion.kernel(fn, ref_mode=helion.RefMode.EAGER)(x, y)
                torch.testing.assert_close(python, expected, rtol=0, atol=0)
                with (
                    cpu_target(),
                    self.assertRaisesRegex(exc.HostTensorDirectUsage, "in op 'store'"),
                ):
                    cpu_bind(helion.kernel(fn, static_shapes=True), (x, y))
        with (
            cpu_target(),
            self.assertRaisesRegex(
                exc.HostTensorDirectUsage, "host tensor 'values' in op 'store'"
            ),
        ):
            cpu_bind(
                helion.kernel(_host_tensor_as_a_loop_element_for_a_stack_tensor),
                (torch.zeros(3, 8), torch.zeros(3, dtype=torch.uint64), x),
            )

    def test_targets_that_compiled_compile_as_before(self):
        x = torch.arange(8.0)
        for fn, expected in (
            (_slice_of_a_tensor_augmented, x + 3),
            (_item_of_a_list_assigned_its_sum, x + 1),
            (_item_of_a_list_as_the_target_of_a_loop_over_a_tuple, x + 5),
            (_host_tensor_assigned_twice, x),
        ):
            with self.subTest(kernel=fn.__name__):
                python = helion.kernel(fn, ref_mode=helion.RefMode.EAGER)(x)
                torch.testing.assert_close(python, expected, rtol=0, atol=0)
                result = _interpret(fn, x)
                if result is not None:
                    torch.testing.assert_close(result, expected, rtol=0, atol=0)
