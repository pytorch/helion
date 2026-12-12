"""Device code is traced as type propagation evaluates it: with PyTorch's
Python dispatcher.

PyTorch infers the result of some operations (``torch.addcmul``,
``torch.addcdiv``, the tensor shifts) with a Python function that expands
the operands to their common shape itself.  Type propagation ran that
function under the Python dispatcher; the trace of the device function ran
it without, where ``Tensor.expand`` reaches a kernel that takes concrete
sizes only, and a tile's are symbolic: an operand that broadcasts along one
of two tile dimensions failed with an internal error (``SymIntArrayRef
expected to contain only concrete integers``).  These tests bind such
kernels on the CPU; the device results are checked in
``test_broadcasting.py``.
"""

from __future__ import annotations

from typing import Any

import pytest
import torch

import helion
from helion._testing import skipIfRefEagerMark
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import aten_operations
from helion._testing.cute_codegen import cpu_bind
from helion._testing.cute_codegen import cpu_target
from helion._testing.cute_codegen import cuda_metadata_trace
import helion.language as hl

pytestmark = [
    pytest.mark.cpu_only,
    skipUnlessBackends(["cute", "triton"]),
    skipIfRefEagerMark("checks the generated code, which ref mode does not build"),
]


def _column(x: torch.Tensor, y: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(y)
    for r, c in hl.tile(y.size()):
        out[r, c] = torch.addcmul(y[r, c], x[r, 0:1], y[r, c])
    return out


def _column_as_the_first(
    x: torch.Tensor, y: torch.Tensor, w: torch.Tensor
) -> torch.Tensor:
    out = torch.empty_like(y)
    for r, c in hl.tile(y.size()):
        out[r, c] = torch.addcmul(x[r, 0:1], x[r, c], y[r, c], value=2.0)
    return out


def _row(x: torch.Tensor, y: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(y)
    for r, c in hl.tile(y.size()):
        out[r, c] = torch.addcdiv(y[r, c], x[r, c], y[0:1, c], value=0.5)
    return out


def _zero_dim(x: torch.Tensor, y: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(y)
    for r, c in hl.tile(y.size()):
        out[r, c] = torch.addcmul(y[r, c], x[r, c], w[()])
    return out


def _shifted(x: torch.Tensor, y: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(y)
    for r, c in hl.tile(y.size()):
        out[r, c] = (y[r, c] >> x[r, 0:1]) + (y[r, c] << x[0:1, c])
    return out


def _operations(fn: Any, dtype: torch.dtype) -> list[torch.fx.Node]:
    """The aten operations of ``fn``, bound and rendered on the CPU for the
    lane's backend."""
    kernel = helion.kernel(fn, static_shapes=True, autotune_effort="none")
    operands = (
        torch.ones(32, 64, dtype=dtype),
        torch.ones(32, 64, dtype=dtype),
        torch.tensor(1, dtype=dtype),
    )
    with cpu_target(), cuda_metadata_trace():
        bound = cpu_bind(kernel, operands)
        bound.to_code(bound.config_spec.default_config())
    return aten_operations(bound)


@pytest.mark.parametrize(
    ("fn", "dtype", "targets"),
    [
        (_column, torch.float32, [torch.ops.aten.addcmul.default]),
        (_column_as_the_first, torch.float32, [torch.ops.aten.addcmul.default]),
        (_row, torch.float32, [torch.ops.aten.addcdiv.default]),
        (_zero_dim, torch.float32, [torch.ops.aten.addcmul.default]),
        (
            _shifted,
            torch.int32,
            [torch.ops.aten.__rshift__.Tensor, torch.ops.aten.__lshift__.Tensor],
        ),
    ],
    ids=["column", "column-first", "row", "zero-dim", "shifts"],
)
def test_an_operand_that_broadcasts_is_traced(
    fn: Any, dtype: torch.dtype, targets: list[object]
) -> None:
    operations = _operations(fn, dtype)
    for target in targets:
        # The operation itself, of operands that differ in shape: its result
        # has the two tile dimensions.
        (node,) = (node for node in operations if node.target is target)
        assert len(node.meta["val"].shape) == 2, node.format_node()
        sizes = {
            str(arg.meta["val"].shape)
            for arg in node.args
            if isinstance(arg, torch.fx.Node)
            and isinstance(arg.meta["val"], torch.Tensor)
        }
        assert len(sizes) > 1, (node.format_node(), sizes)
