"""Check that the autotuner released the process object of an exited child."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from ..autotuner import process_utils

if TYPE_CHECKING:
    import multiprocessing as mp


def assert_released(process: mp.process.BaseProcess) -> None:
    """``process`` went through ``release_exited_process``, which closed it
    (that is what frees its descriptors) where closing is safe beside other
    threads' process starts. On older Pythons the object is only dropped,
    which a test that still holds it cannot observe."""
    if not process_utils._CLOSE_IS_THREAD_SAFE:
        return
    with pytest.raises(ValueError, match="process object is closed"):
        process.is_alive()
