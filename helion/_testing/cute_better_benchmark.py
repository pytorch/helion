"""The better-benchmark ports (``benchmarks/cute/better_benchmark``) for the
tests that bind or run them."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

if TYPE_CHECKING:
    import types


def common() -> types.ModuleType:
    """``benchmarks/cute/better_benchmark/common.py``, which loads the ports.
    A test that needs a port skips where the import cannot find
    ``benchmarks.cute.better_benchmark``, as in fbcode's test targets, which
    do not package ``benchmarks/``; imported at module level, it failed the
    module's listing there. Any other failing import still fails the test."""
    try:
        from benchmarks.cute.better_benchmark import common
    except ModuleNotFoundError as error:
        if error.name not in {
            "benchmarks",
            "benchmarks.cute",
            "benchmarks.cute.better_benchmark",
        }:
            raise
        pytest.skip("benchmarks/ is not packaged with the tests")

    return common
