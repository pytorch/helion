# SPDX-License-Identifier: Apache-2.0
"""Python's ``and`` / ``or`` / ``not`` for the code of a Pallas kernel.

Python's operators ask their operand for its truth.  A JAX tracer does not
give one (``TracerBoolConversionError``), so a kernel's ``and`` / ``or`` /
``not`` of traced bools cannot be Python's.  The bitwise forms take a tracer,
but they are no replacement for an operand that Python decides while the
kernel is traced (a comparison of a block size, of a tunable, of a position
of a statically unrolled loop), because kernels rely on Python's operators
there: ``and`` / ``or`` stop at the operand that decides
(``n > 0 and total // n > 1`` never divides by zero), and their result is the
operand itself, a Python bool where the test of a plain ``if`` needs one.

Generated code cannot tell the two kinds of operand apart when it is written,
so these functions ask when it runs: an operand whose truth Python can ask
for is treated as Python treats it, and a JAX array that gives none, which a
tracer is, takes the bitwise form.  The operands after the first are
callables, and none is called after an operand that decides.
"""

from __future__ import annotations

import jax.numpy as jnp

# NOTE: dependency-free generated code embeds the functions it calls, each
# alone, behind ``import jax.numpy as jnp`` (``_embedded_helper_source`` in
# backend.py).  A top-level name of that code is a name a kernel cannot
# have, so:
# - a function uses nothing of this module but ``jnp``, the name that the
#   code of a ``not`` read before (``jnp.logical_not``): no helper of the
#   module's own, no ``import jax`` and no type-only import (the callables
#   are ``object``);
# - the functions carry the names generated code calls.  ``_helion_<name>``
#   is the device function of the kernel ``<name>``, and no kernel is called
#   ``or``, ``and`` or ``not``;
# - a builtin that a function names is looked up in that code's globals when
#   the function runs, where the host function carries the kernel's name.  The
#   exception classes are therefore defaults, bound when the function is
#   defined: the embedded functions stand ahead of the host function, so a
#   kernel named ``TypeError`` leaves them the builtin.  ``isinstance`` is
#   read as it is: the launcher embedded in that code calls it on every
#   launch.


def _helion_or(
    first: object,
    *rest: object,
    _no_truth: tuple[type[Exception], ...] = (TypeError, ValueError),
) -> object:
    """``first or rest[0]() or ...``; ``rest`` are callables.

    A true operand ends it, and no operand after it is called.  Without a
    tracer in front of it that operand is the result, as with Python's ``or``;
    behind a tracer, whose truth cannot be asked, the result is the ``|`` of
    the operands so far.
    """
    result = value = first
    traced = False
    for operand in rest:
        try:
            if value:
                return result
        except _no_truth:
            if not isinstance(value, jnp.ndarray):
                raise
            traced = True
        # pyrefly: ignore [not-callable]
        value = operand()
        # pyrefly: ignore [unsupported-operation]
        result = result | value if traced else value
    return result


def _helion_and(
    first: object,
    *rest: object,
    _no_truth: tuple[type[Exception], ...] = (TypeError, ValueError),
) -> object:
    """``first and rest[0]() and ...``: as ``_helion_or``, with a false
    operand ending it and ``&`` behind a tracer."""
    result = value = first
    traced = False
    for operand in rest:
        try:
            if not value:
                return result
        except _no_truth:
            if not isinstance(value, jnp.ndarray):
                raise
            traced = True
        # pyrefly: ignore [not-callable]
        value = operand()
        # pyrefly: ignore [unsupported-operation]
        result = result & value if traced else value
    return result


def _helion_not(
    value: object,
    *,
    _no_truth: tuple[type[Exception], ...] = (TypeError, ValueError),
) -> object:
    """``not value``: Python's bool where Python can ask, ``jnp.logical_not``
    for a tracer, whose truth cannot be asked."""
    try:
        return not value
    except _no_truth:
        if not isinstance(value, jnp.ndarray):
            raise
        return jnp.logical_not(value)
