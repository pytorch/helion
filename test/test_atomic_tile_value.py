"""A tile as the value of an atomic operation.

A tile is an index: ``hl.atomic_add(out, [tile], tile)`` has no value to
add.  ``hl.store`` refuses a tile as its value with ``IncorrectTileUsage``.
"""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING

import pytest
import torch

import helion
from helion import exc
from helion._testing import cpu_render_target
from helion._testing import skipIfRefEagerMark
from helion._testing import skipUnlessBackends
from helion._testing.cute_codegen import cpu_bind
import helion.language as hl

if TYPE_CHECKING:
    from collections.abc import Callable

pytestmark = [
    pytest.mark.cpu_only,
    skipUnlessBackends(["triton", "cute"]),
    skipIfRefEagerMark("binds on the CPU, and runs reference mode itself"),
]

# The op that the kernels call, set by the test: the atomics below share
# one signature, and a kernel cannot take an op as an argument.
_OP = hl.atomic_add
_ATOMICS = [
    hl.atomic_add,
    hl.atomic_xchg,
    hl.atomic_max,
    hl.atomic_min,
    hl.atomic_and,
    hl.atomic_or,
    hl.atomic_xor,
]
_NO_VALUE = "used in the value of an atomic operation"


def _tile_as_value(out: torch.Tensor) -> torch.Tensor:
    for tile in hl.tile(out.size(0)):
        _OP(out, [tile], tile)
    return out


def _tile_indices_as_value(out: torch.Tensor) -> torch.Tensor:
    for tile in hl.tile(out.size(0)):
        _OP(out, [tile], tile.index)
    return out


def _tile_as_expected(out: torch.Tensor) -> torch.Tensor:
    for tile in hl.tile(out.size(0)):
        hl.atomic_cas(out, [tile], tile, 1)
    return out


def _tile_as_new_value(out: torch.Tensor) -> torch.Tensor:
    for tile in hl.tile(out.size(0)):
        hl.atomic_cas(out, [tile], 0, tile)
    return out


def _tile_indices_as_both_values(out: torch.Tensor) -> torch.Tensor:
    for tile in hl.tile(out.size(0)):
        hl.atomic_cas(out, [tile], tile.index, tile.index)
    return out


def _bind(fn: Callable[..., object]) -> str:
    kernel = helion.kernel(fn, static_shapes=True, autotune_effort="none")
    with cpu_render_target():
        bound = cpu_bind(kernel, (torch.zeros(16, dtype=torch.int32),))
        return bound.to_code(bound.config_spec.default_config())


def _reference(fn: Callable[..., object]) -> object:
    kernel = helion.kernel(fn, static_shapes=True, ref_mode=helion.RefMode.EAGER)
    return kernel(torch.zeros(16, dtype=torch.int32))


@pytest.mark.parametrize("op", _ATOMICS)
def test_an_atomic_refuses_a_tile_as_its_value(
    op: Callable[..., object], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Was an ``InternalError`` in the trace ("Tile(0) ... is not tracked
    with proxy") and a ``TypeError`` in reference mode.  The tile's indices
    are a value."""
    monkeypatch.setattr(sys.modules[__name__], "_OP", op)
    with pytest.raises(exc.IncorrectTileUsage, match=_NO_VALUE):
        _bind(_tile_as_value)
    with pytest.raises(exc.IncorrectTileUsage, match=_NO_VALUE):
        _reference(_tile_as_value)
    assert _bind(_tile_indices_as_value)


def test_atomic_cas_refuses_a_tile_as_either_value() -> None:
    for fn in (_tile_as_expected, _tile_as_new_value):
        with pytest.raises(exc.IncorrectTileUsage, match=_NO_VALUE):
            _bind(fn)
        with pytest.raises(exc.IncorrectTileUsage, match=_NO_VALUE):
            _reference(fn)
    assert _bind(_tile_indices_as_both_values)
