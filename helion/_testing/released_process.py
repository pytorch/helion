"""Check that the autotuner released a worker and its supervisor."""

from __future__ import annotations

import contextlib
from typing import TYPE_CHECKING
from unittest.mock import patch

from ..autotuner import process_utils

if TYPE_CHECKING:
    from collections.abc import Iterator


def assert_worker_released(worker: process_utils.SupervisedWorker) -> None:
    """``worker`` went through ``SupervisedWorker.close``, which let go of
    its connection and of its supervisor's process object (released then,
    or once the supervisor has exited)."""
    assert worker._connection is None
    assert worker._process is None


@contextlib.contextmanager
def recorded_workers(
    **overrides: object,
) -> Iterator[list[process_utils.SupervisedWorker]]:
    """The workers that a ``process_utils.WorkerGroup`` makes inside the
    block, started or not, in order. ``overrides`` replace methods of
    those workers."""
    started: list[process_utils.SupervisedWorker] = []

    class Recorded(process_utils.SupervisedWorker):
        def __init__(self, *args: object, **kwargs: object) -> None:
            super().__init__(*args, **kwargs)  # pyrefly: ignore[bad-argument-type]
            started.append(self)

    for name, method in overrides.items():
        setattr(Recorded, name, method)
    with patch.object(process_utils, "SupervisedWorker", Recorded):
        yield started
