"""Check that the autotuner released the process object of an exited child,
or a worker and its supervisor."""

from __future__ import annotations

import contextlib
from typing import TYPE_CHECKING
from unittest.mock import patch

import pytest

from ..autotuner import process_utils

if TYPE_CHECKING:
    from collections.abc import Iterator
    import multiprocessing as mp
    from types import ModuleType


def assert_released(process: mp.process.BaseProcess) -> None:
    """``process`` went through ``release_exited_process``, which closed it
    (that is what frees its descriptors) where closing is safe beside other
    threads' process starts. On older Pythons the object is only dropped,
    which a test that still holds it cannot observe."""
    if not process_utils._CLOSE_IS_THREAD_SAFE:
        return
    with pytest.raises(ValueError, match="process object is closed"):
        process.is_alive()


def assert_worker_released(worker: process_utils.SupervisedWorker) -> None:
    """``worker`` went through ``SupervisedWorker.close``, which let go of
    its connection and of its supervisor's process object (released then,
    or once the supervisor has exited)."""
    assert worker._connection is None
    assert worker._process is None


@contextlib.contextmanager
def recorded_workers(
    module: ModuleType, **overrides: object
) -> Iterator[list[process_utils.SupervisedWorker]]:
    """The workers that ``module`` (which imported ``SupervisedWorker``)
    starts inside the block, in order. ``overrides`` replace methods of
    those workers."""
    started: list[process_utils.SupervisedWorker] = []

    class Recorded(process_utils.SupervisedWorker):
        def __init__(self, *args: object, **kwargs: object) -> None:
            super().__init__(*args, **kwargs)  # pyrefly: ignore[bad-argument-type]
            started.append(self)

    for name, method in overrides.items():
        setattr(Recorded, name, method)
    with patch.object(module, "SupervisedWorker", Recorded):
        yield started
