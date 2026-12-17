"""Host records: namedtuples that a kernel takes as arguments or reads from
globals.

The kernels run through Triton's CPU interpreter, so the checks are of the
values a caller gets, for each record that can arrive.
"""

from __future__ import annotations

from typing import NamedTuple

import pytest
import torch

import helion
from helion._testing import skipIfRefEagerMark
from helion._testing import skipUnlessBackends
from helion._testing.triton_codegen import cpu_codegen as cpu_codegen
from helion._testing.triton_codegen import interpret_triton_selection
from helion._utils import triton_is_available
import helion.language as hl

pytestmark = [
    pytest.mark.cpu_only,
    # The kernels name their backend, so other backends' lanes would only
    # repeat these tests.
    skipUnlessBackends(["triton"]),
    pytest.mark.skipif(
        not triton_is_available(), reason="Triton is required for source generation"
    ),
    skipIfRefEagerMark("executes generated source through Triton's CPU interpreter"),
]


class _OwnIter(NamedTuple):
    """Holds and lists (first, second), and iterates them the other way round."""

    first: torch.Tensor
    second: torch.Tensor

    def __iter__(self):
        return iter((self.second, self.first))


class _SameOrder(NamedTuple):
    """Iterates by an ``__iter__`` of its own, in the order of its fields."""

    first: torch.Tensor
    second: torch.Tensor

    def __iter__(self):
        return iter((self.first, self.second))


class _Prefix(NamedTuple):
    """Iterates its first field only; the other one has a default."""

    first: torch.Tensor
    scale: float = 1.0

    def __iter__(self):
        return iter((self.first,))


class _Flip(NamedTuple):
    """Iterates its tensors in field order or the other way round, as its
    last field says: two records of it can have one specialization key."""

    first: torch.Tensor
    second: torch.Tensor
    flip: bool

    def __iter__(self):
        if self.flip:
            return iter((self.second, self.first, self.flip))
        return iter((self.first, self.second, self.flip))


class _Pair(NamedTuple):
    first: torch.Tensor
    second: torch.Tensor


class _OwnAsdict(_Pair):
    """Iterates as its tuple does; its ``_asdict()`` pairs each field name
    with the other field's value."""

    __slots__ = ()

    def _asdict(self):
        return {"first": self.second, "second": self.first}


def _source(fn, args) -> str:
    bound = helion.kernel(
        fn, backend="triton", static_shapes=True, autotune_effort="none"
    )._bind_isolated(args)
    return bound.to_code(bound.config_spec.default_config())


def _run(fn, args, path, monkeypatch):
    return interpret_triton_selection(_source(fn, args), args, path, monkeypatch)


def _one_record(record, unpack: hl.constexpr):
    if unpack:
        first, second = record
    else:
        first = record.first
    out = torch.empty_like(first)
    for row in hl.tile(out.size(0)):
        out[row, :] = first[row, :] + 1
    return out


def _tensors():
    # Of different dtypes and shapes: a kernel compiled for the wrong one is
    # seen.  Where that happens here it is compiled for the smaller one, so
    # it stays inside the tensor it is given.
    wide = torch.arange(16, dtype=torch.int32).reshape(2, 8) + 100
    small = torch.arange(8, dtype=torch.float32).reshape(2, 4)
    return wide, small


# A record that a kernel reads from a global, not from an argument.
_GLOBAL_RECORD = _OwnIter(*_tensors())


def _reads_a_global(x: torch.Tensor):
    first = _GLOBAL_RECORD.first
    out = torch.empty_like(first)
    for row in hl.tile(out.size(0)):
        out[row, :] = first[row, :] + 1
    return out


def test_a_namedtuple_argument_that_iterates_in_another_order_is_refused(
    cpu_codegen, tmp_path, monkeypatch
):
    """Copies of a namedtuple that a kernel takes are made by iterating it
    (the autotuner's, the host's unpacking), so a class that iterates other
    values than its fields in their order is refused when the kernel binds:
    its fields the other way round, or one of them left out.  So are a
    binding that an equal key would reuse and such a record read from a
    global.  A class whose ``__iter__`` yields its fields in their order is
    an argument as before, and the kernel reads the fields off the tuple,
    not from an ``_asdict()`` that a subclass defines."""
    wide, small = _tensors()
    refused = pytest.raises(
        helion.exc.TypeInferenceError, match="_[A-Za-z]+ cannot be used in a kernel"
    )
    for unpack in (False, True):
        with refused:
            _source(_one_record, (_OwnIter(wide, small), unpack))
        record = _SameOrder(wide, small)
        out = _run(
            _one_record, (record, unpack), tmp_path / f"same{unpack}.py", monkeypatch
        )
        torch.testing.assert_close(out, wide + 1, rtol=0, atol=0)
    with refused:
        _source(_one_record, (_Prefix(wide, 3.0), False))
    with refused:
        _source(_reads_a_global, (small,))
    kernel = helion.kernel(
        _one_record, backend="triton", static_shapes=True, autotune_effort="none"
    )
    kernel.bind((_Flip(small, wide, False), False))
    with refused:
        kernel.bind((_Flip(wide, small, True), False))
    record = _OwnAsdict(wide, small)
    out = _run(_one_record, (record, False), tmp_path / "asdict.py", monkeypatch)
    torch.testing.assert_close(out, wide + 1, rtol=0, atol=0)
