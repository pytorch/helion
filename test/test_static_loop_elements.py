"""Static iteration in generated code against the same kernel run eagerly.

Run on the CPU through Triton's interpreter and the CuTe scalar stand-ins.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch

from helion._testing import skipIfRefEagerMark
from helion._testing import skipUnlessBackends
from helion._testing.cpu_generated_code import default_code_once
from helion._testing.cpu_generated_code import eager_reference
from helion._testing.cpu_generated_code import run_on_cpu
from helion._testing.cpu_generated_code import small_rows
from helion._testing.triton_codegen import cpu_codegen as cpu_codegen
from helion._utils import triton_is_available
import helion.language as hl

if TYPE_CHECKING:
    from collections.abc import Callable
    from pathlib import Path

pytestmark = [
    pytest.mark.cpu_only,
    skipIfRefEagerMark("executes generated code, which ref mode does not make"),
]


def names_that_nothing_changes(x: torch.Tensor, flag: torch.Tensor) -> torch.Tensor:
    m, n = x.size()
    out = torch.empty([m, 2], dtype=torch.float32, device=x.device)
    for rows in hl.tile(m):
        e = x[rows, 0] + 0.0
        f = x[rows, 1] + 0.0
        acc = hl.zeros([rows], dtype=torch.float32)
        for v in (e, f):
            acc = acc + v
        out[rows, 0] = acc
        out[rows, 1] = f
    return out


def pairs_that_nothing_changes(x: torch.Tensor, flag: torch.Tensor) -> torch.Tensor:
    m, n = x.size()
    out = torch.empty([m, 2], dtype=torch.float32, device=x.device)
    for rows in hl.tile(m):
        e = x[rows, 0] + 0.0
        f = x[rows, 1] + 0.0
        acc = hl.zeros([rows], dtype=torch.float32)
        for a, b in ((e, 2.0), (f, 3.0)):
            acc = acc + a * b
        out[rows, 0] = acc
        out[rows, 1] = f
    return out


def constants_in_host_code(x: torch.Tensor, flag: torch.Tensor) -> torch.Tensor:
    m, n = x.size()
    out = torch.empty([m, 2], dtype=torch.float32, device=x.device)
    total = 0
    for k in (1, 2, 3):
        total = total + k
    for rows in hl.tile(m):
        out[rows, 0] = x[rows, 0] * total
        out[rows, 1] = x[rows, 1]
    return out


def element_with_an_augmented_assignment(
    x: torch.Tensor, flag: torch.Tensor
) -> torch.Tensor:
    """``f += 1.0`` updates the tensor in place, and the second element is
    that tensor."""
    m, n = x.size()
    out = torch.empty([m, 2], dtype=torch.float32, device=x.device)
    for rows in hl.tile(m):
        e = x[rows, 0] + 0.0
        f = x[rows, 1] + 0.0
        acc = hl.zeros([rows], dtype=torch.float32)
        for v in (e, f):
            acc = acc + v
            f += 1.0
        out[rows, 0] = acc
        out[rows, 1] = f
    return out


def element_added_to_itself(x: torch.Tensor, flag: torch.Tensor) -> torch.Tensor:
    """The second iteration adds the updated ``f`` to itself."""
    m, n = x.size()
    out = torch.empty([m, 2], dtype=torch.float32, device=x.device)
    for rows in hl.tile(m):
        e = x[rows, 0] + 0.0
        f = x[rows, 1] + 0.0
        for v in (e, f):
            f += v
        out[rows, 0] = e
        out[rows, 1] = f
    return out


def view_of_a_tensor_updated_in_place(
    x: torch.Tensor, flag: torch.Tensor
) -> torch.Tensor:
    """The second element is a view of ``f``, and has the update."""
    m, n = x.size()
    out = torch.empty([m, 2], dtype=torch.float32, device=x.device)
    for rows in hl.tile(m):
        e = x[rows, 0] + 0.0
        f = x[rows, 1] + 0.0
        acc = hl.zeros([rows], dtype=torch.float32)
        for v in (e, f.view(-1)):
            acc = acc + v
            f.add_(1.0)
        out[rows, 0] = acc
        out[rows, 1] = f
    return out


def assignment_expression_in_the_iterable(
    x: torch.Tensor, flag: torch.Tensor
) -> torch.Tensor:
    """The first element is the ``step`` ahead of the assignment
    expression."""
    m, n = x.size()
    out = torch.empty([m, 2], dtype=torch.float32, device=x.device)
    step = n
    total = 0
    for k in (step, (step := step + 1)):
        total += k
    for rows in hl.tile(m):
        out[rows, 0] = x[rows, 0] * total
        out[rows, 1] = x[rows, 1] * step
    return out


def conditional_element_and_a_negation(
    x: torch.Tensor, flag: torch.Tensor
) -> torch.Tensor:
    """Read late, the test and the arm both see the negated ``step``, and
    the element is the ``step`` of the loop's start again."""
    m, n = x.size()
    out = torch.empty([m, 2], dtype=torch.float32, device=x.device)
    step = n
    total = 0
    for k in (1, step if step > 0 else -step):
        step = -step
        total += k
    for rows in hl.tile(m):
        out[rows, 0] = x[rows, 0] * total
        out[rows, 1] = x[rows, 1] * step
    return out


def two_names_that_change_together(x: torch.Tensor, flag: torch.Tensor) -> torch.Tensor:
    """Read late, ``step * sign`` is the product of the loop's start: both
    factors changed sign, one by an assignment and one by ``*=``."""
    m, n = x.size()
    out = torch.empty([m, 2], dtype=torch.float32, device=x.device)
    step = n
    sign = 1
    total = 0
    for k in (1, step * sign):
        step = -step
        sign *= -1
        total += k
    for rows in hl.tile(m):
        out[rows, 0] = x[rows, 0] * total
        out[rows, 1] = x[rows, 1] * step
    return out


def arm_then_a_restoring_assignment(
    x: torch.Tensor, flag: torch.Tensor
) -> torch.Tensor:
    """Where the arm is taken, the halving undoes its doubling, and the
    second element is the ``f`` of the loop's start."""
    m, n = x.size()
    out = torch.empty([m, 2], dtype=torch.float32, device=x.device)
    for rows in hl.tile(m):
        e = x[rows, 0] + 0.0
        f = x[rows, 1] + 0.0
        acc = hl.zeros([rows], dtype=torch.float32)
        for v in (e, f):
            acc = acc + v
            if flag[0] > 0:
                f = f * 2.0
            f = f * 0.5
        out[rows, 0] = acc
        out[rows, 1] = f
    return out


def new_value_behind_an_update_and_its_inverse(
    x: torch.Tensor, flag: torch.Tensor
) -> torch.Tensor:
    """Read late, ``f * 2.0`` is computed from the ``f`` of the loop's
    start: the assignment undoes the update in place."""
    m, n = x.size()
    out = torch.empty([m, 2], dtype=torch.float32, device=x.device)
    for rows in hl.tile(m):
        e = x[rows, 0] + 0.0
        f = x[rows, 1] + 0.0
        acc = hl.zeros([rows], dtype=torch.float32)
        for v in (e, f * 2.0):
            acc = acc + v
            f.add_(1.0)
            f = f - 1.0
        out[rows, 0] = acc
        out[rows, 1] = f
    return out


def update_through_the_target_mirrored_by_an_assignment(
    x: torch.Tensor, flag: torch.Tensor
) -> torch.Tensor:
    """Both elements refer to the original tensor even when the body
    rebinds f after updating the target in place."""
    m, n = x.size()
    out = torch.empty([m, 2], dtype=torch.float32, device=x.device)
    for rows in hl.tile(m):
        f = x[rows, 1] + 0.0
        for v in (f, f):
            v.add_(1.0)
            f = f + 1.0
        out[rows, 0] = v
        out[rows, 1] = x[rows, 1]
    return out


def dtype_target_among_its_elements(
    x: torch.Tensor, flag: torch.Tensor
) -> torch.Tensor:
    """The second kind must remain float64 even after the first binding."""
    m, n = x.size()
    out = torch.empty([m, 2], dtype=torch.float32, device=x.device)
    for rows in hl.tile(m):
        kind = torch.float64
        for kind in (torch.float32, kind):  # noqa: B020
            out[rows, 0] = x[rows, 0].to(kind).to(x.dtype)
        out[rows, 1] = x[rows, 1]
    return out


def rebound_and_computed_elements(x: torch.Tensor, flag: torch.Tensor) -> torch.Tensor:
    m, n = x.size()
    out = torch.empty([m, 2], dtype=torch.float32, device=x.device)
    for rows in hl.tile(m):
        e = x[rows, 0] + 0.0
        f = x[rows, 1] + 0.0
        acc = hl.zeros([rows], dtype=torch.float32)
        for v in (e, f):
            f = f * 2.0
            acc = acc + v
        out[rows, 0] = acc
        for v in [x[rows, 1], e * 2.0, x[rows, 2] + e]:
            e = e + 1.0
            acc = acc + v
        out[rows, 1] = acc
    return out


def computed_before_in_place_updates(
    x: torch.Tensor, flag: torch.Tensor
) -> torch.Tensor:
    m, n = x.size()
    out = torch.empty([m, 2], dtype=torch.float32, device=x.device)
    for rows in hl.tile(m):
        e = x[rows, 0] + 0.0
        f = x[rows, 1] + 0.0
        acc = hl.zeros([rows], dtype=torch.float32)
        for v in (e, f * 2.0):
            acc = acc + v
            f.add_(1.0)
        out[rows, 0] = acc
        for v in [e, f * 2.0]:
            acc = acc + v
            f += 1.0
        out[rows, 1] = acc
    return out


def load_before_store(x: torch.Tensor, flag: torch.Tensor) -> torch.Tensor:
    m, n = x.size()
    out = torch.zeros_like(x)
    for rows in hl.tile(m):
        for v in (x[rows, 1], out[rows, 0]):
            out[rows, 0] = v + 1.0
    return out


def host_display_order(x: torch.Tensor, flag: torch.Tensor) -> torch.Tensor:
    m, n = x.size()
    out = torch.empty([m, 2], dtype=torch.float32, device=x.device)
    step = 3
    total = 0
    for k in (1, step, step + 1):
        step = step * 2
        total += k
    step = 3
    other = 0
    for k in [1, step, step + 1]:
        step += 1
        other += k
    for k in (1, (step := step + 1)):
        other += step * k
    for rows in hl.tile(m):
        out[rows, 0] = x[rows, 0] * total
        out[rows, 1] = x[rows, 1] * other
    return out


def held_view_and_value(x: torch.Tensor, flag: torch.Tensor) -> torch.Tensor:
    m, n = x.size()
    out = torch.empty([m, 2], dtype=torch.float32, device=x.device)
    for rows in hl.tile(m):
        f = x[rows, 1] + 0.0
        acc = hl.zeros([rows], dtype=torch.float32)
        for v in [f, f.view(-1), f * 2]:
            f += 1.0
            acc = acc + v
        out[rows, 0] = acc
        out[rows, 1] = f
    return out


def device_display_walrus(x: torch.Tensor, flag: torch.Tensor) -> torch.Tensor:
    m, n = x.size()
    out = torch.empty([m, 2], dtype=torch.float32, device=x.device)
    for rows in hl.tile(m):
        f = x[rows, 1] + 0.0
        acc = hl.zeros([rows], dtype=torch.float32)
        for v in (f, (f := f + 1.0)):
            acc = acc + v + f
        out[rows, 0] = acc
        out[rows, 1] = f
    return out


def conditional_in_place_update(x: torch.Tensor, flag: torch.Tensor) -> torch.Tensor:
    m, n = x.size()
    out = torch.empty([m, 2], dtype=torch.float32, device=x.device)
    for rows in hl.tile(m):
        e = x[rows, 0] + 0.0
        f = x[rows, 1] + 0.0
        acc = hl.zeros([rows], dtype=torch.float32)
        for v in (e, f):
            acc = acc + v
            if flag[0] > 0:
                f.add_(1.0)
        out[rows, 0] = acc
        out[rows, 1] = f
    return out


def repeated_host_alias(x: torch.Tensor, flag: torch.Tensor) -> torch.Tensor:
    out = torch.zeros_like(x)
    for rows in hl.tile(x.size(0)):
        acc = hl.zeros([rows], dtype=torch.float32)
        for i in hl.static_range(2):
            source = x
            acc = acc + source[rows, i]
        out[rows, 0] = acc
    return out


def heterogeneous_tuple(x: torch.Tensor, flag: torch.Tensor) -> torch.Tensor:
    out = torch.zeros_like(x)
    heterogeneous = (x, 1)
    for rows in hl.tile(x.size(0)):
        acc = x[rows, 0]
        for idx in hl.static_range(2):
            item = heterogeneous[idx]
            if idx == 0:
                acc = acc + item[rows, 1]
            else:
                acc = acc + item
        out[rows, 0] = acc
    return out


def counted_while_after_a_display(x: torch.Tensor, flag: torch.Tensor) -> torch.Tensor:
    out = torch.zeros_like(x)
    for rows in hl.tile(x.size(0)):
        i = 0
        for _value in (x[rows, 0],):
            i += 1
        while i < 3:
            i += 1
        out[rows, 0] = x[rows, 0] + i

        # The target itself can overwrite the counter, even when unpacked.
        j = 0
        for j, _value in [(1, x[rows, 0]), (2, x[rows, 1])]:  # noqa: B007
            pass
        while j < 4:
            j += 1
        out[rows, 1] = x[rows, 1] + j
    return out


def counted_while_comparisons(x: torch.Tensor, flag: torch.Tensor) -> torch.Tensor:
    out = torch.zeros_like(x)
    for rows in hl.tile(x.size(0)):
        i = 0
        j = 0
        while i != 3:
            i += 1
            j += 1
        # The first loop updated both counters.
        while j < 4:
            j += 1
        while i == 3:
            i -= 1
        out[rows, 0] = x[rows, 0] + i
        out[rows, 1] = x[rows, 1] + j
    return out


def nested_counted_whiles(x: torch.Tensor, flag: torch.Tensor) -> torch.Tensor:
    out = torch.zeros_like(x)
    for rows in hl.tile(x.size(0)):
        acc = x[rows, 0]
        i = 0
        # The outer loop unrolls in source. Typing finds 3, 2, 1 inner trips.
        while i < 3:
            j = i
            while j < 3:
                j += 1
                acc = acc + 1
            i += 1
        out[rows, 0] = acc

        acc = x[rows, 1]
        start = 1
        i = start
        j = 0
        # Both counts become known in typing. Only the first trip runs
        # the inner loop, even though the last trip visits it too.
        while i < 4:
            while j < 3:
                j += 1
                acc = acc + 1
            i += 1
        out[rows, 1] = acc
    return out


def mutated_tensor_counters(x: torch.Tensor, flag: torch.Tensor) -> torch.Tensor:
    def advance(counter):
        return counter.add_(1)

    out = torch.zeros_like(x)
    for rows in hl.tile(x.size(0)):
        i = torch.zeros([], dtype=torch.int32, device=x.device)
        i.add_(1)
        while i == 0:
            i += 1
        out[rows, 0] = x[rows, 0] + i

        j = torch.zeros([], dtype=torch.int32, device=x.device)
        held = (j,)
        advance(held[0])
        while j < 3:
            j += 1
        out[rows, 1] = x[rows, 1] + j

        k = torch.zeros([], dtype=torch.int32, device=x.device)
        alias = k
        while k < 3:
            alias.add_(1)
            k += 1
        out[rows, 2] = x[rows, 2] + k
    return out


def aliased_tensor_counters(x: torch.Tensor, flag: torch.Tensor) -> torch.Tensor:
    out = torch.zeros_like(x)
    for rows in hl.tile(x.size(0)):
        i = torch.zeros([], dtype=torch.int32, device=x.device)
        a = i
        a.add_(1)
        while i != 3:
            i += 1
        a.add_(2)
        out[rows, 0] = x[rows, 0] + i + a

        # An assignment instead of += leaves the alias behind.
        j = torch.zeros([], dtype=torch.int32, device=x.device)
        b = j
        b.add_(1)
        while j < 3:
            j = j + 1
        out[rows, 1] = x[rows, 1] + j + 10 * b

        # Reading the counter in arithmetic is safe to unroll. A runtime
        # loop couldn't carry the Python integer count.
        k = torch.zeros([], dtype=torch.int32, device=x.device)
        c = k
        acc = x[rows, 2]
        count = 0
        while k < 3:
            acc += c.float()
            k += 1
            count += 1
        out[rows, 2] = acc + count
    return out


def skipped_counter_rebinding(x: torch.Tensor, flag: torch.Tensor) -> torch.Tensor:
    out = torch.zeros_like(x)
    for rows in hl.tile(x.size(0)):
        i = torch.zeros([], dtype=torch.int32, device=x.device)
        (alias,) = (i,)
        count = 0
        while i < 0:
            count += 1
            i = i + 1
        alias.add_(1)
        out[rows, 0] = x[rows, 0] + i + count

        # The first loop is skipped, so writes still reach both names.
        # The next loop runs and separates them. Its start depends on
        # the value read from flag, which the compiler cannot assume.
        j = torch.zeros([], dtype=torch.int32, device=x.device)
        before = j
        before.add_(flag[0].int())
        while j < 2:
            j = j + 1
        between = j
        while j < 3:
            j = j + 1
        before.add_(4)
        out[rows, 1] = x[rows, 1] + between + 10 * j
    return out


def _read_counter(counter: torch.Tensor) -> torch.Tensor:
    return torch.abs(counter)


class _Increment:
    def __add__(self, counter: torch.Tensor) -> torch.Tensor:
        return counter.add_(1)


def _update_counter(counter: torch.Tensor) -> torch.Tensor:
    return _Increment() + counter


def read_only_counter_calls(x: torch.Tensor, flag: torch.Tensor) -> torch.Tensor:
    def clone(counter):
        return counter.add_(1)

    out = torch.zeros_like(x)
    for rows in hl.tile(x.size(0)):
        # A Python count requires unrolling. The clone is independent,
        # while a view can be read directly but must not escape to a write.
        i = torch.zeros([], dtype=torch.int32, device=x.device)
        alias = i
        magnitude = torch.abs
        count = 0
        acc = x[rows, 0]
        total = x[rows, 2]
        while i < 3:
            acc += alias.clone().float()
            acc += magnitude(alias).float()
            acc += _read_counter(alias).float()
            acc += alias.view([]).float()
            acc += x[alias, 1]
            total = total.add(alias)
            count += 1
            i += 1
        out[rows, 0] = acc + count
        out[rows, 2] = total

        # The helper's name says nothing about its effects. The outer
        # operation reads its input, but computing that input writes j.
        j = torch.zeros([], dtype=torch.int32, device=x.device)
        while j < 3:
            torch.abs(clone(j.view([])))
            j += 1

        # A Python helper can hide an update even in an addition.
        k = torch.zeros([], dtype=torch.int32, device=x.device)
        while k < 3:
            _update_counter(k)
            k += 1
        out[rows, 1] = x[rows, 1] + j + 10 * k
    return out


def calls_before_counted_whiles(x: torch.Tensor, flag: torch.Tensor) -> torch.Tensor:
    def snapshot(counter):
        return counter.clone()

    out = torch.zeros_like(x)
    for rows in hl.tile(x.size(0)):
        # A Python count requires both loops to unroll. The second
        # starts from the value left by the first.
        i = torch.zeros([], dtype=torch.int32, device=x.device)
        magnitude = torch.abs
        start = magnitude(i)
        count = 0
        while i < 3:
            i += 1
            count += 1
        out[rows, 0] = x[rows, 0] + start + count

        alias = i
        saved = snapshot(alias)
        read = alias.abs
        previous = read()
        while i < 5:
            i += 1
            count += 1
        out[rows, 1] = x[rows, 1] + saved + previous + count

        # The binding at loop entry hides an earlier write.
        j = torch.zeros([], dtype=torch.int32, device=x.device)
        operation = _update_counter
        operation(j)
        operation = torch.abs
        before = operation(j)
        while j < 3:
            j += 1

        # Only the second static step writes the counter.
        k = torch.zeros([], dtype=torch.int32, device=x.device)
        for effect in (torch.abs, _update_counter):
            effect(k)
        while k < 3:
            k += 1
        out[rows, 2] = x[rows, 2] + j + 10 * before + 100 * k
    return out


def _scaled_counter(counter: torch.Tensor, *, scale: int = 2) -> torch.Tensor:
    value = counter * scale
    value.add_(1)
    return value


def counter_helper_effects(x: torch.Tensor, flag: torch.Tensor) -> torch.Tensor:
    def snapshot(counter):
        value = counter.clone()
        add_into(value, counter)
        value.add_(counter)
        return value

    def increment(value):
        value.add_(1)
        return value

    def scale_and_shift(counter):
        value = snapshot(counter)
        return _scaled_counter(increment(value))

    def as_scalar(counter):
        value = counter.view([])
        return value  # noqa: RET504 - an alias, unlike snapshot

    def advance(counter):
        value = counter
        return increment(value)

    out = torch.zeros_like(x)
    for rows in hl.tile(x.size(0)):
        # Reads before and inside the loop must allow unrolling. A
        # runtime loop cannot carry the Python integer count.
        i = torch.zeros([], dtype=torch.int32, device=x.device)
        add_into = torch.Tensor.add_
        start = snapshot(i)
        start.add_(i)
        step = 1
        acc = x[rows, 0]
        count = 0
        while i < 3:
            local = i.clone()
            local = local + step
            local += count
            local.add_(i)
            acc = acc + local + scale_and_shift(i) + as_scalar(i)
            count += 1
            i += 1
        out[rows, 0] = acc + start + count
        k = torch.zeros([], dtype=torch.int32, device=x.device)
        total = x[rows, 2]
        while k < 3:
            total = total + _scaled_counter(counter=k, scale=count)
            total = total + _scaled_counter(counter=k, scale=count * 2 + 1)
            count += 1
            k += 1
        out[rows, 2] = total + count

        # A local variable can also be an alias. Treating this as a
        # snapshot would start the loop from the original zero.
        j = torch.zeros([], dtype=torch.int32, device=x.device)
        advance(j)
        while j < 3:
            j += 1
        out[rows, 1] = x[rows, 1] + j
    return out


def tensor_counters_after_rebinding(
    x: torch.Tensor, flag: torch.Tensor
) -> torch.Tensor:
    def advance():
        return k.add_(1)

    out = torch.zeros_like(x)
    for rows in hl.tile(x.size(0)):
        i = torch.zeros([], dtype=torch.int32, device=x.device)
        view = i.view([])
        i.add_(1)
        view.add_(3)
        view += 2
        while i < 2:
            i += 1
        out[rows, 0] = x[rows, 0] + i

        # The first addition updates both names only on the first trip.
        j = torch.zeros([], dtype=torch.int32, device=x.device)
        a = j
        for _ in (1, 2):
            j += 1
            a = a + 1
        while a < 4:
            a += 1
        out[rows, 1] = x[rows, 1] + j + 10 * a

        k = torch.zeros([], dtype=torch.int32, device=x.device)
        b = k
        b += 3
        b = 10
        advance()
        while k < 5:
            k += 1
        out[rows, 2] = x[rows, 2] + k + b
    return out


def target_updates_display_elements(
    x: torch.Tensor, flag: torch.Tensor
) -> torch.Tensor:
    m, n = x.size()
    out = torch.empty([m, 2], dtype=torch.float32, device=x.device)
    for rows in hl.tile(m):
        e = x[rows, 0] + 0.0
        f = x[rows, 1] + 0.0
        for v in (e, f):
            v.add_(1.0)
        out[rows, 0] = e
        out[rows, 1] = f
    return out


def target_leaves_branch_and_loop(x: torch.Tensor, flag: torch.Tensor) -> torch.Tensor:
    out = torch.zeros_like(x)
    for rows in hl.tile(x.size(0)):
        v = x[rows, 0]
        if flag[0] > 0:
            for v in (x[rows, 0] + 1, x[rows, 0] + 2):  # noqa: B007
                pass
        out[rows, 0] = v
        for _j in range(2):
            for v in (v + 1, v + 2):  # noqa: B007, B020
                pass
        out[rows, 1] = v
    return out


def target_bound_only_on_a_later_step(
    x: torch.Tensor, flag: torch.Tensor
) -> torch.Tensor:
    out = torch.zeros_like(x)
    for rows in hl.tile(x.size(0)):
        v = x[rows, 0]
        if flag[0] > 0:
            for i in hl.static_range(2):
                if i == 1:
                    for v in (x[rows, 0] + 1, x[rows, 0] + 2):  # noqa: B007
                        pass
        out[rows, 0] = v
        for _j in range(2):
            for i in hl.static_range(2):
                if i == 1:
                    for v in (v + 1, v + 2):  # noqa: B007, B020
                        pass
        out[rows, 1] = v
    return out


def updates_through_iteration_targets(
    x: torch.Tensor, flag: torch.Tensor
) -> torch.Tensor:
    out = torch.zeros_like(x)
    for rows in hl.tile(x.size(0)):
        v = x[rows, 0] + 0.0
        w = x[rows, 1] + 1.0
        if flag[0] > 0:
            [v.add_(1.0) for v in (v,)]
        out[rows, 0] = v
        for _j in range(2):
            [q.add_(2.0) for _, q in enumerate([v if i else w for i in (0, 1)])]
        out[rows, 1] = v + w
        if flag[0] > 0:
            for a in (v,):
                a.add_(1.0)
            for b in (w,):
                b += 2.0
        out[rows, 2] = v + w * 2
    return out


def _bump(delta: float, value: torch.Tensor) -> torch.Tensor:
    return value.add_(delta)


def later_argument_updates_through_iteration_targets(
    x: torch.Tensor, flag: torch.Tensor
) -> torch.Tensor:
    out = torch.zeros_like(x)
    for rows in hl.tile(x.size(0)):
        v = x[rows, 0] + 0.0
        if flag[0] > 0:
            [_bump(1.0, v) for v in (v,)]
        out[rows, 0] = v
    return out


def function_updates_through_iteration_targets(
    x: torch.Tensor, flag: torch.Tensor
) -> torch.Tensor:
    out = torch.zeros_like(x)
    for rows in hl.tile(x.size(0)):
        v = x[rows, 0] + 0.0
        w = -x[rows, 1] - 1.0
        if flag[0] > 0:
            [torch.Tensor.add_(v, 1.0) for v in (v,)]
            [torch.relu_(q) for q in (w,)]
        out[rows, 0] = v
        out[rows, 1] = w
        for _j in range(2):
            [torch.ops.aten.add_.Scalar(q, 2.0) for q in (v, w)]
        out[rows, 2] = v + w
    return out


def iteration_update_keeps_identity(
    x: torch.Tensor, flag: torch.Tensor
) -> torch.Tensor:
    out = torch.zeros_like(x)
    for rows in hl.tile(x.size(0)):
        v = x[rows, 0] + 0.0
        alias = v
        if flag[0] > 0:
            # Updating a temporary should leave v alone.
            [q.add_(1.0) for q in (v + 2.0,)]
        out[rows, 0] = v if alias is v else -v
        for _i in hl.static_range(4):
            if flag[0] > 0:
                [q.add_(1.0) for q in (v,)]
        out[rows, 1] = v if alias is v else -v
    return out


# Loops that nothing changes.
UNCHANGED = [
    names_that_nothing_changes,
    pairs_that_nothing_changes,
    constants_in_host_code,
]
# Preserve tensor references and the order of bindings in a display.
FOLLOWED = [
    element_with_an_augmented_assignment,
    element_added_to_itself,
    view_of_a_tensor_updated_in_place,
    assignment_expression_in_the_iterable,
]
# Controls where rebinding and mutation previously cancelled each other.
CANCELLED = [
    conditional_element_and_a_negation,
    two_names_that_change_together,
    arm_then_a_restoring_assignment,
    new_value_behind_an_update_and_its_inverse,
    update_through_the_target_mirrored_by_an_assignment,
    dtype_target_among_its_elements,
]
CASES = [
    *UNCHANGED,
    *FOLLOWED,
    *CANCELLED,
    # Evaluate a display once and type the element selected on each step.
    rebound_and_computed_elements,
    computed_before_in_place_updates,
    host_display_order,
    repeated_host_alias,
    heterogeneous_tuple,
    # A counted while starts with the values left by preceding loops.
    counted_while_after_a_display,
    counted_while_comparisons,
    nested_counted_whiles,
    mutated_tensor_counters,
    aliased_tensor_counters,
    skipped_counter_rebinding,
    read_only_counter_calls,
    calls_before_counted_whiles,
    counter_helper_effects,
    tensor_counters_after_rebinding,
    # Track references and writes through views, targets and helper calls.
    held_view_and_value,
    conditional_in_place_update,
    device_display_walrus,
    target_updates_display_elements,
    target_leaves_branch_and_loop,
    target_bound_only_on_a_later_step,
    updates_through_iteration_targets,
    function_updates_through_iteration_targets,
    later_argument_updates_through_iteration_targets,
    iteration_update_keeps_identity,
]


def _inputs() -> tuple[torch.Tensor, torch.Tensor]:
    return small_rows(), torch.tensor([2.0])


@pytest.mark.skipif(not triton_is_available(), reason="Triton is required")
@skipUnlessBackends(["triton"])
@pytest.mark.parametrize("fn", [*CASES, load_before_store], ids=lambda fn: fn.__name__)
def test_triton_static_loop_is_right(
    fn: Callable[..., torch.Tensor],
    cpu_codegen: None,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with torch.inference_mode(
        fn
        in (
            held_view_and_value,
            function_updates_through_iteration_targets,
            tensor_counters_after_rebinding,
        )
    ):
        code = default_code_once("triton", fn, _inputs())
    actual = run_on_cpu("triton", code, _inputs(), tmp_path, monkeypatch)
    torch.testing.assert_close(actual, eager_reference(fn, _inputs()))


@skipUnlessBackends(["cute"])
@pytest.mark.parametrize("fn", CASES, ids=lambda fn: fn.__name__)
def test_cute_static_loop_is_right(
    fn: Callable[..., torch.Tensor],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    code = default_code_once("cute", fn, _inputs())
    if fn is dtype_target_among_its_elements:
        assert "cutlass.Float64" in code
    actual = run_on_cpu("cute", code, _inputs(), tmp_path, monkeypatch)
    torch.testing.assert_close(actual, eager_reference(fn, _inputs()))
