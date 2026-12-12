"""The Triton family warns of a device tensor that holds more elements per
thread than ``thread_tensor_elements_limit`` (``exc.OversizedThreadTensor``),
once per kernel: a row reduced whole in registers past the limit warns, a
narrower one does not, and ``ignore_warnings`` silences it.  Triton renders
on CPU.
"""

from __future__ import annotations

import contextlib
import io

import pytest
import torch

import helion
from helion import exc
from helion._testing import skipIfRefEager
from helion._testing import skipUnlessBackends
from helion._testing.triton_codegen import cpu_codegen as cpu_codegen
from helion._utils import triton_is_available
import helion.language as hl

pytestmark = [
    pytest.mark.cpu_only,
    skipUnlessBackends(["triton"]),
    pytest.mark.skipif(
        not triton_is_available(), reason="Triton is required for source generation"
    ),
]


def _row_sum(x: torch.Tensor) -> torch.Tensor:
    m, _n = x.size()
    out = x.new_empty([m])
    for tile_m in hl.tile(m):
        out[tile_m] = x[tile_m, :].sum(-1)
    return out


row_sum = helion.kernel(backend="triton", autotune_effort="none")(_row_sum)
row_sum_quiet = helion.kernel(
    backend="triton",
    autotune_effort="none",
    ignore_warnings=[exc.OversizedThreadTensor],
)(_row_sum)

# One row a program, reduced whole in registers by 4 warps.
CONFIG = helion.Config(block_sizes=[1], num_warps=4)


def _stderr_of(kernel: helion.Kernel, columns: int) -> str:
    bound = kernel._bind_isolated((torch.empty(2, columns),))
    buffer = io.StringIO()
    with contextlib.redirect_stderr(buffer):
        bound.to_code(CONFIG)
        bound.to_code(CONFIG)
    return buffer.getvalue()


@skipIfRefEager("renders generated code")
def test_a_row_past_the_limit_warns_once(cpu_codegen: None) -> None:
    # 131072 elements over 128 threads: 1024 a thread.
    stderr = _stderr_of(row_sum, 131072)
    assert stderr.count("WARNING[OversizedThreadTensor]") == 1
    assert "holds 1024 elements in each of 128 threads" in stderr


@skipIfRefEager("renders generated code")
def test_a_row_within_the_limit_does_not_warn(cpu_codegen: None) -> None:
    # 65536 elements over 128 threads: 512 a thread, the limit.
    assert "OversizedThreadTensor" not in _stderr_of(row_sum, 65536)


@skipIfRefEager("renders generated code")
def test_ignore_warnings_silences_it(cpu_codegen: None) -> None:
    assert "OversizedThreadTensor" not in _stderr_of(row_sum_quiet, 131072)
