"""Trace-time helpers of a carried fold (``carried_fold_lowering.py``):
``device_value`` for the lanes and the carried value that the fold's
combines read and for the copy that the fold emits for a group whose index
conditions all hold (``cute_fold_valid_groups``), ``all_hold`` for that
copy's condition.

Called during ``@cute.kernel`` tracing (plain Python), so no ``@cute.jit``
wrapper is needed.

The CuTe DSL runs ``a if test else b`` on the device where ``test`` is a
value of the device, and up to its release 4.8.1 also where it is a constant
of a DSL type (4.9.0 decides that select when it traces, as Python's, so
these helpers take such a condition for one Python decides).  The
select hands on its operand as a value of the device of the operand's type: a
constant is rounded to that type there (a bare Python scalar to the type
``cutlass.as_numeric`` gives it), the elements of a tuple or a list each by
themselves (a list of one element as that element), and the DSL refuses a
select whose operands differ in type.  Where ``test`` is a bare Python
value, Python selects: the operand goes on as it is, a constant with
Python's precision, which the DSL computes with in Python's arithmetic when
it traces the kernel, and the other operand is not evaluated at all.

A constant lane (``torch.zeros_like(values)``) and a constant carried value
are such numbers too: what a combine computes of them alone would be
Python's arithmetic, so each enters its combine through ``device_value``.
The copy for valid lanes has no selects on the index conditions.  These two
helpers keep it to what the general copy computes.
"""

from __future__ import annotations

import math

import cutlass
from cutlass._mlir import ir
from cutlass.base_dsl.ast_helpers import ifExp_executor
from cutlass.base_dsl.dsl import is_dynamic_expression


def _selected(value: object) -> object:
    """The DSL's own select of ``value`` against itself, on a condition that
    is a value of the device in every release (a constant made one;
    ``ifExp_executor`` is what its preprocessor makes of ``a if test else
    b``): what a select on the device hands on, whatever ``value`` is."""
    return ifExp_executor(
        pred=cutlass.Boolean(cutlass.Boolean(True).ir_value()),
        block_args=(),
        then_block=lambda: value,
        else_block=lambda: value,
    )


def device_value(value: object) -> object:
    """``value`` as a select on the device hands it on: a constant becomes a
    value of the device of its DSL type, which no operation of the DSL
    computes with when it traces the kernel; a value of the device is
    itself.

    A scalar constant is made one directly, which is what the select does
    with it (``test_cute_carried_fold.py`` holds the two side by side).
    Anything else that is no scalar of the DSL goes through the DSL's
    select itself, which decides what it hands on of a structure (the
    elements of a tuple or a list as values of the device, a list of one
    element as that element).  So does a negative zero, which takes the
    ``0.0`` of its insertion context where it is made directly (the DSL
    keys its float constants by Python equality) and keeps its sign in the
    select's own region."""
    # pyrefly: ignore [missing-attribute]
    if isinstance(value, ir.Value):
        return value
    if isinstance(value, (bool, int, float)):
        numeric = cutlass.as_numeric(value)
    elif isinstance(value, cutlass.Numeric):
        numeric = value
    else:
        return _selected(value)
    payload = numeric.value
    if not isinstance(payload, (bool, int, float)):
        return value
    if isinstance(payload, float) and payload == 0 and math.copysign(1.0, payload) < 0:
        return _selected(numeric)
    return type(numeric)(numeric.ir_value())


def all_hold(holds: object, test: object) -> object:
    """``holds & test`` for a condition ``test`` that every release of the
    DSL selects on on the device: a value of the device.  Where Python
    decides the selects on ``test`` (a bare Python value when the kernel is
    traced, or a constant of a DSL type, which CuTe DSL 4.9.0 decides as
    Python's), a bare False, for good: the generated code tests ``holds is
    not False`` at trace time, evaluates no further condition and does not
    trace the copy for valid lanes, which stands for selects on the device;
    the group runs its general copy."""
    if holds is False or not is_dynamic_expression(test):
        return False
    if isinstance(test, cutlass.Numeric) and isinstance(test.value, (bool, int, float)):
        return False
    return holds & test  # type: ignore[operator]
