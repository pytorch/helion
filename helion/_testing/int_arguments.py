"""What the compiler asked of a kernel's int arguments."""

from __future__ import annotations

from typing import TYPE_CHECKING

from torch._dynamo.source import LocalSource

if TYPE_CHECKING:
    from helion.runtime.kernel import BoundKernel


def int_argument_asks(bound: BoundKernel[object]) -> list[str]:
    """The comparisons of the kernel's int arguments with numbers that the
    compiler made while it bound ``bound`` and generated its code.

    The ShapeEnv answers such a comparison with the value the argument has
    at the call that compiles the kernel, records the answer as a guard and,
    for an equality, puts the number in the argument's place in every later
    expression.  A bound kernel is not keyed by the values of its int
    arguments, so each of these compiled it for the first call's value: a
    kernel that serves every call has none.
    """
    shape_env = bound.env.shape_env
    arguments = {
        symbol
        for symbol, sources in shape_env.var_to_sources.items()
        if sources and isinstance(sources[0], LocalSource)
    }
    asks = [
        str(guard.expr)
        for guard in shape_env.guards
        if guard.expr.free_symbols & arguments
    ]
    asks += [
        f"{symbol} = {value}"
        for symbol, value in shape_env.replacements.items()
        if symbol in arguments
    ]
    return asks
