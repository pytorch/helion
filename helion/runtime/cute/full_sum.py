"""One host ``sum``/``mean`` of a 1-D FP32 tensor with ATen's single-CTA tree.

``torch.sum(x)`` / ``x.mean()`` of a contiguous 1-D FP32 tensor of at least
128 elements that ATen reduces in one CTA (``setReduceConfig``:
``vectorize_input``, ``block_width = min(last_pow2(numel // 4), 512)``, no
cross-CTA pass) is computed by :func:`full_sum_kernel`
(``helion._compiler.cute.full_sum_runtime``), which reproduces that addition
tree exactly. The same ATen fingerprint as the paired sum gates the
replacement; every unsupported case executes the original host call.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING
from typing import cast

import torch
from torch.utils._python_dispatch import _get_current_dispatch_mode_stack

from .paired_sum import _compatible_aten_sum
from .paired_sum import _ordinary_tensor

if TYPE_CHECKING:
    from collections.abc import Callable

MIN_VECTORIZED_NUMEL = 128
MAX_BLOCK_WIDTH = 512
MAX_VALUES_PER_THREAD = 256
# ``alignof(aligned_vector<float, 4>)``: a less aligned input makes ATen
# reduce a head of elements separately (another tree).
INPUT_ALIGNMENT = 16


@dataclass(frozen=True)
class FullSumPlan:
    numel: int
    width: int
    factor: float  # ATen's MeanOps factor (float32(1) / numel), 1.0 for sum


def _last_pow2(value: int) -> int:
    return 1 << (value.bit_length() - 1)


def full_sum_plan(numel: int) -> FullSumPlan | None:
    """``None`` when ATen would use another tree (short inputs, global reduce)."""
    if numel < MIN_VECTORIZED_NUMEL:
        return None
    lanes = numel // 4
    width = _last_pow2(lanes) if lanes < MAX_BLOCK_WIDTH else MAX_BLOCK_WIDTH
    values_per_thread = -(-numel // width)
    if values_per_thread >= MAX_VALUES_PER_THREAD:
        return None
    # ``static_cast<float>(num_output_elements) / numel`` in FP32 arithmetic.
    factor = float(
        (
            torch.tensor(1.0, dtype=torch.float32)
            / torch.tensor(float(numel), dtype=torch.float32)
        ).item()
    )
    return FullSumPlan(numel, width, factor)


def _reciprocal_factor(divisor: object) -> float | None:
    """ATen's multiplier for ``tensor / divisor`` with a host number.

    ``div_true_kernel_cuda`` multiplies by the reciprocal of a CPU scalar
    divisor, which it takes in FP64 and narrows: ``inv_b =
    static_cast<opmath_t>(high_prec_t(1.0) / iter.scalar_value<high_prec_t>(2))``
    with ``high_prec_t = double``, then ``MulFunctor<opmath_t>``, FP32 for an
    FP32 tensor (``BinaryDivTrueKernel.cu`` at the audited revision, and
    since pytorch/pytorch#169507; before it the reciprocal was one over the
    divisor's FP32 value).

    ``None`` for anything that is not a plain Python number. Of an instance
    of a subclass ATen reads the value it stores (``PyFloat_AS_DOUBLE``, the
    digits of an ``int``), which its ``__float__`` or ``__index__`` need not
    return, so that value is read here as well. An ``int`` is taken from
    -2**63 up to 2**64, the integers ATen wraps; one outside is ``None``,
    for the statement to raise ATen's error.
    """
    kind = type(divisor)
    if kind is bool:
        return None
    if issubclass(kind, float):
        wrapped = float.__float__(cast("float", divisor))
    elif issubclass(kind, int):
        stored = int.__index__(cast("int", divisor))
        if not -(2**63) <= stored < 2**64:
            return None
        wrapped = float(stored)
    else:
        return None
    reciprocal = torch.tensor(1.0, dtype=torch.float64) / torch.tensor(
        wrapped, dtype=torch.float64
    )
    return float(reciprocal.to(torch.float32).item())


# TensorBase supplies the metadata read by _ordinary_tensor and try_full_sum.
# An override can replace a checked divisor method before divisor_fn runs.
_OPERAND_METADATA = (
    "__getattribute__",
    "layout",
    "is_neg",
    "is_conj",
    "device",
    "ndim",
    "dtype",
    "requires_grad",
    "stride",
    "data_ptr",
    "size",
)


def _plain_tensor(value: object) -> bool:
    if type(value) is not torch.Tensor:
        return False
    attributes = vars(value)
    return type(attributes) is dict and not attributes


def _plain_divisor_inputs(inputs: tuple[tuple[object, str | None], ...]) -> bool:
    """Only exact numbers and unmodified metadata methods can run early."""
    for value, method in inputs:
        if method is None:
            if type(value) is not int and type(value) is not float:
                return False
        elif method in vars(torch.Tensor) or not _plain_tensor(value):
            # A subclass, property or instance override can mutate the sum's
            # operand, install a mode, or observe an extra metadata read.
            return False
    return True


def try_full_sum(
    tensor: torch.Tensor,
    *,
    mean: bool,
    _launcher: Callable[..., object],
    divisor: object = None,
    divisor_fn: Callable[[], object] | None = None,
    divisor_inputs: tuple[tuple[object, str | None], ...] | None = None,
) -> torch.Tensor | None:
    """Return the sum/mean as a fresh 0-d tensor, or ``None`` to run the original.

    The divisor is the host number of a ``torch.sum(x) / divisor`` site: the
    result is the sum times the FP32 reciprocal that ATen multiplies by
    (``_reciprocal_factor``). Unsupported dispatch, gradients, dtypes, layouts, alignments,
    lengths, divisors and library builds keep the exact original call. The
    library build is asked first, as in ``try_paired_sum_cast``: on an
    unaudited build the proofs below would only cost host time on every call.

    Generated divisors are arithmetic over the numbers and metadata reads
    in ``divisor_inputs``. Older files with an unchecked ``divisor_fn`` take
    the original statement, which evaluates the divisor once after the sum.
    """
    if not _compatible_aten_sum():
        return None
    scaled = divisor is not None or divisor_fn is not None
    if divisor_fn is not None and (
        divisor_inputs is None
        or not vars(torch.Tensor).keys().isdisjoint(_OPERAND_METADATA)
        or not _plain_tensor(tensor)
        or not _plain_divisor_inputs(divisor_inputs)
    ):
        return None
    if (
        torch._C._is_torch_function_mode_enabled()
        or _get_current_dispatch_mode_stack()
        or torch.Tensor.sum is not torch._C.TensorBase.sum
        or torch.Tensor.mean is not torch._C.TensorBase.mean
        or torch.sum is not torch._C._VariableFunctions.sum
        or torch.mean is not torch._C._VariableFunctions.mean
        or torch.Tensor.new_empty is not torch._C.TensorBase.new_empty
    ):
        return None
    if (
        not _ordinary_tensor(tensor)
        or tensor.device.type != "cuda"
        or tensor.ndim != 1
        or tensor.dtype != torch.float32
        or tensor.requires_grad
        or tensor.stride(0) != 1
        or tensor.data_ptr() % INPUT_ALIGNMENT
    ):
        return None
    plan = full_sum_plan(tensor.size(0))
    if plan is None:
        return None
    if divisor_fn is not None:
        divisor = divisor_fn()
    # After the dispatch state: the reciprocal is computed with tensors, which
    # a mode of the caller would see (and a device mode would move or refuse).
    factor: float | None = None
    if scaled:
        factor = _reciprocal_factor(divisor)
        if mean or factor is None:
            return None
    from ..._compiler.cute.full_sum_runtime import full_sum_kernel

    output = tensor.new_empty((1,))
    if factor is None:
        factor = plan.factor if mean else 1.0
    # ``factor`` is a runtime FP32 scalar of the kernel: every divisor value
    # shares the one compiled kernel of this ``(numel, width, scale)``.
    _launcher(
        full_sum_kernel,
        (1, 1, 1),
        tensor,
        output,
        plan.numel,
        plan.width,
        factor,
        mean or scaled,
        block=(plan.width, 1, 1),
    )
    return output.view(())
