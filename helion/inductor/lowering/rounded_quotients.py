"""An fp64 quotient that is rounded to fp32, computed in fp32.

A program that scales a tensor to FP8 computes the scale in fp64:

    (448.0 / torch.clamp(x.double(), min=1e-12)).float()

A GPU divides fp64 values many times slower than fp32 ones. One fp32 division that
rounds to the nearest gives the same bits for each fp32 x but NaN, which gives a NaN:

    tmp1 = 448.0
    tmp2 = hl.full([], tmp1, dtype=torch.float32)
    tmp3 = hl._div_rn(tmp2, tmp0)
    tmp4 = 9.999999960041972e-13    # the fp32 number next to 1e-12, which is below it
    tmp5 = tmp0 <= tmp4
    tmp6 = 447999985582080.0        # the fp32 number next to 448 / 1e-12
    tmp7 = torch.where(tmp5, tmp6, tmp3)
    tmp8 = torch.isnan(tmp0)
    tmp9 = torch.where(tmp8, tmp0, tmp7)

The bound need not be an fp32 number: below it the quotient is a constant, which Python
computes in fp64. Then the dividend has to be a number.

Why the bits are the same. Let c and m be fp32 numbers and B the middle of two neighbors
in fp32, where the rounding turns. c and m have at most 24 significant bits and B has 25.

- c / m is not B: then c and B * m, a number of at most 49 bits, differ by 2**-49 of
  their size or more. fp64 computes c / m, or c * (1 / m), which is what PyTorch makes of
  448.0 / x, with an error of less than 2**-51 of its size. So fp64 and the fp32 division
  find c / m on the same side of B.
- c / m is B: then c = B * m. A B of 25 bits would give c as many, so B has fewer. That is
  so only where the quotient is subnormal in fp32, and B = k * 2**-150 for an odd k. fp64
  holds this c / m, and both divisions round it to the even neighbor. But 1 / m is exact
  only for a power of two: 147 * 2**-30 times the reciprocal of 49 * 2**120 rounds to
  2**-149, and the quotient to 2**-148. With abs(c) >= 1 no such m is left. Write m as
  n * 2**e with an odd n. Then c = k * n * 2**(e - 150) has the odd part k * n < 2**24, and
  c >= 1 asks for e >= 127. The only fp32 number with such an e has n = 1.

So a product with the reciprocal is replaced for abs(c) >= 1 only. A quotient by a number
stays as it is: x / 98.0 is a product with the reciprocal, too, in eager mode and in
Inductor, and for some subnormal x that is not the quotient.
"""

from __future__ import annotations

import dataclasses
import math
import operator
from typing import TYPE_CHECKING
from typing import Any
from unittest.mock import patch

import torch
from torch._inductor import config as inductor_config
from torch._inductor import ir
from torch._inductor.ops_handler import WrapperHandler
from torch._inductor.virtualized import V
from torch._inductor.virtualized import ops
from torch.utils import _pytree as pytree

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Sequence

# The ops that may stand between the conversion to fp64 and the division, on a number.
# fp32 holds what they make of its numbers, unless a bound is none of them.
_STEPS: dict[str, Callable[..., float]] = {
    "maximum": max,
    "minimum": min,
    "abs": abs,
    "neg": operator.neg,
}


def _fp32(value: float) -> float:
    """The fp32 number next to `value`. torch.tensor(1e-38, dtype=torch.float32) is 0 on a
    host that flushes subnormal numbers (torch.set_flush_denormal), and this is not."""
    if math.isnan(value):
        return value
    if abs(value) < 2.0**128:
        # The exponent of the last bit that fp32 has for a number of this size.
        last = max(math.frexp(value)[1] - 24, -149)
        rounded = math.ldexp(round(math.ldexp(value, -last)), last)
        if abs(rounded) < 2.0**128:
            return math.copysign(rounded, value)
    return math.copysign(math.inf, value)


def _held(number: float) -> bool:
    return _fp32(number) == number


def _written(number: float) -> bool:
    """Whether each host writes `number`, rounded to fp32, into a kernel. A subnormal one,
    below 2**-126, can become 0 on a host that flushes them
    (subnormal-constant-is-zero-where-the-host-flushes in KNOWN_GAPS.md)."""
    rounded = _fp32(number)
    return rounded == 0 or abs(rounded) >= 2.0**-126


@dataclasses.dataclass(frozen=True)
class _Operand:
    """`number`, or what `steps` make of `x`, a value of the kernel in `dtype`. fp32 holds
    each value of x."""

    number: float | None = None
    x: Any = None
    dtype: torch.dtype | None = None
    # The ops on x in their order, each with its bound if it has one.
    steps: tuple[tuple[str, tuple[float, ...]], ...] = ()

    def beyond(self) -> dict[int, float]:
        """For each clamp whose bound fp32 does not hold, by its place in `steps`: what the
        later steps make of the bound."""
        found = {}
        for at, (_, bounds) in enumerate(self.steps):
            if not all(map(_held, bounds)):
                (number,) = bounds
                for later, others in self.steps[at + 1 :]:
                    number = _STEPS[later](number, *others)
                found[at] = number
        return found


@dataclasses.dataclass(frozen=True)
class _Quotient:
    """`dividend` / `divisor` in fp64. The divisor is no number."""

    dividend: _Operand
    divisor: _Operand
    # Whether the program multiplies the dividend by the reciprocal.
    by_reciprocal: bool = False

    def rounds_alike(self) -> bool:
        """Whether an fp32 division gives what fp64 gives, rounded to fp32."""
        number = self.dividend.number
        # (Not for zero: a host that flushes subnormal numbers takes 1e-310 for it, and
        # 0 / 0 is a NaN.)
        if number is not None and not (
            number and math.isfinite(number) and _held(number)
        ):
            return False
        if self.by_reciprocal:
            assert number is not None
            if abs(number) < 1:
                return False
        beyond = self.divisor.beyond()
        # Beyond a bound that fp32 does not hold the quotient has to be a number.
        if self.dividend.beyond() or (beyond and number is None):
            return False
        numbers = [
            *map(self.at, beyond.values()),
            *(
                bound
                for operand in (self.dividend, self.divisor)
                for _, bounds in operand.steps
                for bound in bounds
            ),
        ]
        if number is not None:
            numbers.append(number)
        return all(map(_written, numbers))

    def at(self, divisor: float) -> float:
        """The fp64 quotient where the divisor is this number, for a dividend that is a
        number."""
        dividend = self.dividend.number
        assert dividend is not None
        return (1.0 / divisor) * dividend if self.by_reciprocal else dividend / divisor

    def in_fp32(self) -> Any:  # noqa: ANN401
        """The quotient in the kernel."""
        values, clamped = [], []
        # For each bound that fp32 does not hold: how an element beyond it compares with
        # the fp32 number next to it, and the quotient there.
        beyond: list[tuple[str, Any, float, float]] = []
        for operand in (self.dividend, self.divisor):
            if operand.number is not None:
                values.append(_constant(operand.number))
                continue
            value = operand.x
            if operand.dtype != torch.float32:
                value = ops.to_dtype(value, torch.float32, src_dtype=operand.dtype)
            assert operand.dtype is not None
            if operand.dtype.is_floating_point and any(
                bounds for _, bounds in operand.steps
            ):
                clamped.append(value)
            numbers = operand.beyond()
            for at, (op, bounds) in enumerate(operand.steps):
                if at not in numbers:
                    value = getattr(ops, op)(value, *map(_constant, bounds))
                    continue
                (number,) = bounds
                near = _fp32(number)
                if op == "maximum":
                    compare = "le" if near < number else "lt"
                else:
                    compare = "ge" if near > number else "gt"
                beyond.append((compare, value, near, _fp32(self.at(numbers[at]))))
            values.append(value)
        result = ops.div_rn(*values)
        for compare, value, near, number in reversed(beyond):
            test = getattr(ops, compare)(value, _constant(near))
            result = ops.where(test, _constant(number), result)
        # A NaN stays one:
        #
        #     tmp8 = torch.isnan(tmp0)
        #     tmp9 = torch.where(tmp8, tmp0, tmp7)
        #
        # For tmp0 = -abs(y) no number is above 1e-12, and ptxas takes
        # `tmp0 <= 9.999999960041972e-13` for true on a NaN, too
        # (ptxas-comparison-that-only-nan-fails in KNOWN_GAPS.md). Without these two lines
        # 448 / clamp(-abs(y), min=1e-12) is 447999985582080.0 there on CuTe.
        for value in clamped:
            result = ops.where(ops.isnan(value), value, result)
        return result


def _constant(number: float) -> Any:  # noqa: ANN401
    return ops.constant(number, torch.float32)


@dataclasses.dataclass(frozen=True)
class _Kept:
    """An fp64 value that the kernel has not computed, and the op that computes it."""

    meaning: _Operand | _Quotient
    op: str
    args: tuple[Any, ...]
    kwargs: dict[str, Any]


def _meaning(op: str, args: tuple[Any, ...]) -> _Operand | _Quotient | None:
    """What `op` makes of `args`, if it is an operand or a quotient of operands."""
    if op == "constant":
        number, dtype = args
        if dtype == torch.float64 and type(number) in (int, float):
            return _Operand(float(number))
        return None
    meanings = [arg.meaning if isinstance(arg, _Kept) else None for arg in args]
    match op, meanings:
        case ("abs" | "neg", [_Operand(number=None) as operand]):
            return dataclasses.replace(operand, steps=(*operand.steps, (op, ())))
        case (
            ("maximum" | "minimum"),
            [_Operand(number=None) as operand, _Operand(number=float(bound))]
            | [_Operand(number=float(bound)), _Operand(number=None) as operand],
        ) if bound and not math.isnan(bound):
            # (The maximum of -0.0 and 0.0 may be either, and a quotient by it is an
            # infinity of its sign.)
            return dataclasses.replace(operand, steps=(*operand.steps, (op, (bound,))))
        case "reciprocal", [_Operand(number=None) as divisor]:
            return _Quotient(_Operand(1.0), divisor)
        case "truediv", [_Operand() as dividend, _Operand(number=None) as divisor]:
            return _Quotient(dividend, divisor)
        case (
            "mul",
            [_Quotient(), _Operand(number=float()) as dividend]
            | [_Operand(number=float()) as dividend, _Quotient()],
        ):
            (quotient,) = (arg for arg in args if isinstance(arg.meaning, _Quotient))
            if quotient.op == "reciprocal":
                divisor = quotient.meaning.divisor
                return _Quotient(dividend, divisor, by_reciprocal=True)
    return None


class _Fp64Steps(WrapperHandler):
    """The handler for the ops of an fp64 value ahead of its rounding. It keeps the steps of
    a quotient, which the kernel computes only if another op reads one."""

    def to_dtype(
        self,
        x: Any,  # noqa: ANN401
        dtype: torch.dtype,
        src_dtype: torch.dtype | None = None,
        use_compute_types: bool = True,
    ) -> Any:  # noqa: ANN401
        kwargs = {"src_dtype": src_dtype, "use_compute_types": use_compute_types}
        if (
            dtype == torch.float64
            and src_dtype is not None
            and (src_dtype == torch.float32 or src_dtype.itemsize <= 2)
        ):
            operand = _Operand(x=x, dtype=src_dtype)
            return _Kept(operand, "to_dtype", (x, dtype), kwargs)
        return self._compute("to_dtype", (x, dtype), kwargs)

    def _default(self, name: str, args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:  # noqa: ANN401
        if not kwargs and (meaning := _meaning(name, args)) is not None:
            return _Kept(meaning, name, args, kwargs)
        return self._compute(name, args, kwargs)

    def _compute(self, name: str, args: tuple[Any, ...], kwargs: dict[str, Any]) -> Any:  # noqa: ANN401
        args, kwargs = pytree.tree_map(self._computed, (args, kwargs))
        # (The body of a masked op runs under the handler that it finds.)
        with V.set_ops_handler(self._inner):
            return getattr(self._inner, name)(*args, **kwargs)

    def _computed(self, value: Any) -> Any:  # noqa: ANN401
        if isinstance(value, _Kept):
            return self._compute(value.op, value.args, value.kwargs)
        return value


def _rounded_in_fp32(x: ir.TensorBox, device: torch.device) -> ir.TensorBox | None:
    """The fp64 value `x`, rounded to fp32 by a division in fp32, or None if it is no
    quotient for that."""
    load = x.make_loader()

    def quotient(index: Sequence[Any]) -> _Quotient | None:
        with V.set_ops_handler(_Fp64Steps(V.get_ops_handler())):
            value = load(index).value
        if (
            isinstance(value, _Kept)
            and isinstance(value.meaning, _Quotient)
            and value.meaning.rounds_alike()
        ):
            return value.meaning
        return None

    def inner_fn(index: Sequence[Any]) -> Any:  # noqa: ANN401
        found = quotient(index)
        assert found is not None
        return found.in_fp32()

    rounded = ir.Pointwise(
        device=device,
        dtype=torch.float32,
        inner_fn=inner_fn,
        ranges=list(x.get_size()),
    )
    # Outside a kernel, as Loops.inner_fn_opcount() does.
    with (
        V.set_ops_handler(V.MockHandler()),
        patch.object(ir.FlexibleLayout, "allow_indexing", True),
    ):
        if quotient(*rounded.inner_fn_args()) is None:
            return None
    return ir.TensorBox.create(rounded)


def lowering_of_rounded_quotients(
    replaced: Callable[..., Any] | None,
) -> Callable[..., Any]:
    """The user lowering of prims.convert_element_type: _rounded_in_fp32() for fp64 to fp32
    with cuda_backend "helion" on an NVIDIA GPU, else the replaced entry (a user's lowering,
    or None for Inductor's)."""

    def lowering(
        x: object, dtype: torch.dtype, *args: object, **kwargs: object
    ) -> object:
        if (
            inductor_config.cuda_backend == "helion"
            and torch.version.hip is None
            and dtype == torch.float32
            and isinstance(x, ir.TensorBox)
            and x.get_dtype() == torch.float64
            and (device := x.get_device()) is not None
            and device.type == "cuda"
            and (rounded := _rounded_in_fp32(x, device)) is not None
        ):
            return rounded
        return None if replaced is None else replaced(x, dtype, *args, **kwargs)

    return lowering
