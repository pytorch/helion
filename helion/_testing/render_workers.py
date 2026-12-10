"""Drive a render pool (``helion.autotuner.render_pool``) from a test."""

from __future__ import annotations

import os
import tempfile
from typing import TYPE_CHECKING

from helion.autotuner.logger import AutotuningLogger
from helion.autotuner.render_pool import CudaDeviceFacts
from helion.autotuner.render_pool import RenderAhead

if TYPE_CHECKING:
    from collections.abc import Callable

    import helion
    from helion.autotuner.render_pool import RenderFuture


def render_all(
    bound: object,
    configs: list[helion.Config],
    timeout: float,
    each: Callable[[int, RenderFuture], None],
    **options: object,
) -> list[str]:
    """Render ``configs`` in a pool of three workers, calling ``each`` with
    every config's index and future in turn (between the pool's ``take``
    calls, as the provider's streaming loop does); the files left in the
    pool's result directory."""
    # None for a kernel bound on CPU: its workers answer for no device.
    facts = CudaDeviceFacts.capture(bound.env.device)  # pyrefly: ignore[missing-attribute]
    with tempfile.TemporaryDirectory() as tmp:
        counter = iter(range(10**6))
        pool = RenderAhead(
            bound,  # pyrefly: ignore[bad-argument-type]
            configs,
            jobs=3,
            timeout=timeout,
            facts=facts,
            result_path=lambda: os.path.join(tmp, f"render_{next(counter)}.pkl"),
            log=AutotuningLogger(bound.settings),  # pyrefly: ignore[missing-attribute]
            **options,  # pyrefly: ignore[bad-argument-type]
        )
        try:
            for index in range(len(configs)):
                each(index, pool.take(index))
        finally:
            pool.close()
        return os.listdir(tmp)
