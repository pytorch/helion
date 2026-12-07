"""The test helpers and the DAG mark agree with the runtime's default ``ref_mode``.

A test that asks whether it runs in ref eager mode has to get the answer the
kernels it runs get: ``Settings.ref_mode`` takes ``true``, ``yes`` and ``on``
beside ``1``, so a helper that compared the variable with ``"1"`` ran its
compiled-mode checks against kernels that ran eagerly."""

from __future__ import annotations

from typing import TYPE_CHECKING
import unittest

import pytest
import torch

import helion
from helion import exc
from helion._testing import RefEagerTestBase
from helion._testing import RefEagerTestDisabled
from helion._testing import in_ref_eager_mode
from helion._testing import skipIfNormalMode
from helion._testing import skipIfRefEager
from helion._testing import skipIfRefEagerMark
from helion._testing.cute_mma_dag import compiled_path_mark
from helion.runtime.settings import RefMode

if TYPE_CHECKING:
    from collections.abc import Callable

pytestmark = pytest.mark.cpu_only

# (the variable's value, whether it selects ref eager mode); None is unset.
_SPELLINGS: tuple[tuple[str | None, bool], ...] = (
    (None, False),
    ("", False),
    ("0", False),
    ("false", False),
    ("no", False),
    ("off", False),
    ("1", True),
    ("true", True),
    ("yes", True),
    ("on", True),
    ("TRUE", True),
    (" 1 ", True),
)


def _set_interpret(monkeypatch: pytest.MonkeyPatch, value: str | None) -> None:
    # TRITON_INTERPRET=1 beside a true HELION_INTERPRET is an error of its own,
    # and so is ref eager mode under HELION_PRINT_OUTPUT_CODE.
    monkeypatch.delenv("TRITON_INTERPRET", raising=False)
    monkeypatch.delenv("HELION_PRINT_OUTPUT_CODE", raising=False)
    if value is None:
        monkeypatch.delenv("HELION_INTERPRET", raising=False)
    else:
        monkeypatch.setenv("HELION_INTERPRET", value)


def _skips(decorator: Callable[[Callable[[], None]], Callable[[], None]]) -> bool:
    def test() -> None:
        pass

    return getattr(decorator(test), "__unittest_skip__", False)


def _disabled_class_skips() -> bool:
    class Case(RefEagerTestDisabled, unittest.TestCase):
        def runTest(self) -> None:
            pass

    result = unittest.TestResult()
    Case().run(result)
    assert result.wasSuccessful()
    return len(result.skipped) == 1


def _base_class_mode() -> bool:
    seen: list[bool] = []

    class Case(RefEagerTestBase, unittest.TestCase):
        def runTest(self) -> None:
            seen.append(self._in_ref_eager_mode)
            # In ref eager mode the base fails a test that ran no kernel.
            self.skipTest("reads the mode alone")

    result = unittest.TestResult()
    Case().run(result)
    assert result.wasSuccessful()
    assert len(result.skipped) == 1
    (mode,) = seen
    return mode


def test_ref_eager_helpers_read_the_variable_as_the_runtime_does(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    for value, eager in _SPELLINGS:
        _set_interpret(monkeypatch, value)
        # The table states what the runtime does, and the runtime confirms it.
        assert (helion.Settings().ref_mode is RefMode.EAGER) is eager, value
        assert in_ref_eager_mode() is eager, value
        assert skipIfRefEagerMark("reason").mark.args == (eager,), value
        assert _skips(skipIfRefEager("reason")) is eager, value
        assert _skips(skipIfNormalMode("reason")) is not eager, value
        assert _disabled_class_skips() is eager, value
        assert _base_class_mode() is eager, value
        # The mark of the tests that launch on a device asks for CUDA too.
        with monkeypatch.context() as cuda:
            cuda.setattr(torch.cuda, "is_available", lambda: True)
            assert compiled_path_mark().mark.args == (eager,), value
            cuda.setattr(torch.cuda, "is_available", lambda: False)
            assert compiled_path_mark().mark.args == (True,), value


def test_ref_eager_helpers_refuse_a_value_the_runtime_refuses(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _set_interpret(monkeypatch, "maybe")
    with pytest.raises(ValueError, match="HELION_INTERPRET must be one of"):
        helion.Settings()
    with pytest.raises(ValueError, match="HELION_INTERPRET must be one of"):
        in_ref_eager_mode()
    # Triton's interpreter beside ref eager mode: an error for both as well.
    _set_interpret(monkeypatch, "true")
    monkeypatch.setenv("TRITON_INTERPRET", "1")
    with pytest.raises(exc.IncompatibleInterpretModes):
        helion.Settings()
    with pytest.raises(exc.IncompatibleInterpretModes):
        in_ref_eager_mode()
