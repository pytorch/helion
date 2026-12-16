"""Pretuned expert operations for the CuTe backend."""

from __future__ import annotations

from functools import cache
from importlib import import_module
import threading
from typing import TYPE_CHECKING
from weakref import WeakKeyDictionary

import torch

from . import _bindings
import helion
from helion.exc import BackendUnsupported
from helion.exc import InvalidConfig
from helion.runtime.ref_mode import is_ref_mode_enabled

if TYPE_CHECKING:
    from helion.runtime.kernel import BoundKernel
    from helion.runtime.kernel import Kernel

# Regular wheels install kernels here. Checkouts keep them next to the presets.
if str(_bindings.TABLES.parent) not in __path__:
    __path__.append(str(_bindings.TABLES.parent))

__all__ = ["grouped_bf16_gemm"]


@cache
def _portable_grouped_gemm() -> Kernel[torch.Tensor]:
    original = import_module(".kernels.helion_grouped", __name__)._project_mma
    return helion.kernel(
        original.fn,
        backend="cute",
        static_shapes=True,
        config=helion.Config(block_sizes=[16, 16, 16]),
    )


_grouped_support: WeakKeyDictionary[BoundKernel[torch.Tensor], bool] = (
    WeakKeyDictionary()
)
_probe_lock = threading.Lock()


def _grouped_default(portable_bound: BoundKernel[torch.Tensor]) -> Kernel[torch.Tensor]:
    """Choose the declared schedule only when its code can be generated for this binding."""
    if is_ref_mode_enabled(portable_bound.kernel.settings):
        return portable_bound.kernel
    original = import_module(".kernels.helion_grouped", __name__)._project_mma
    # Code generation uses the binding's FakeTensorMode. Use its first-compile
    # lock so an ordinary launch cannot enter that mode during this probe.
    with portable_bound._first_compile_lock:
        with _probe_lock:
            supported = _grouped_support.get(portable_bound)
        if supported is None:
            try:
                portable_bound.to_code(original.configs[0])
            except (BackendUnsupported, InvalidConfig):
                supported = False
            else:
                supported = True
            with _probe_lock:
                _grouped_support[portable_bound] = supported
    return original if supported else portable_bound.kernel


def grouped_bf16_gemm(
    rows: torch.Tensor,
    expert_weights: torch.Tensor,
    expert_offsets: torch.Tensor,
    *,
    out: torch.Tensor,
) -> torch.Tensor:
    """Multiply each expert's BF16 rows by its weight matrix on an SM100 or SM103 GPU.

    ``rows`` is [M, K], ``expert_weights`` is [E, N, K], and ``out`` is
    [M, N]. For expert e, rows in [offsets[e], offsets[e+1]) are multiplied
    by expert_weights[e].T. Offsets are nondecreasing device integers between
    0 and M. Empty experts are valid. Rows outside the intervals retain their
    values in ``out``, which must not overlap the operands. Returns ``out``.
    """
    if rows.ndim != 2 or expert_weights.ndim != 3:
        raise ValueError("expected rows [M, K] and expert_weights [E, N, K]")
    experts, width, reduction = expert_weights.shape
    if (
        rows.size(1) != reduction
        or expert_offsets.shape != (experts + 1,)
        or out.shape != (rows.size(0), width)
    ):
        raise ValueError("incompatible grouped GEMM operand, offset or output shapes")
    if (
        rows.dtype != torch.bfloat16
        or expert_weights.dtype != rows.dtype
        or out.dtype != rows.dtype
    ):
        raise TypeError("rows, expert_weights and out must be bfloat16")
    if expert_offsets.dtype not in (torch.int32, torch.int64):
        raise TypeError("expert_offsets must be int32 or int64")
    if rows.device.type != "cuda" or any(
        t.device != rows.device for t in (expert_weights, expert_offsets, out)
    ):
        raise ValueError(
            "grouped BF16 GEMM requires all tensors on the same CUDA device"
        )
    if not (experts and rows.size(0) and width):
        return out
    values = (rows, expert_weights, expert_offsets, out)
    portable = _portable_grouped_gemm()
    if is_ref_mode_enabled(portable.settings):
        return portable(*values)
    selected = _bindings.find_pretuned_kernel(
        "helion_grouped._project_mma", values, _bindings.TABLES.parent
    )
    if selected is None:
        selected = _grouped_default(portable.bind(values))
    return selected(*values)
