"""Kernels of reductions over r that pass over x in two orders, which helion.inductor
fuses (choices.match_loop_order): on the CPU, from the generated kernels."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING
from unittest import mock

import pytest
import torch

from helion._compat import requires_torch_version
from helion._testing.inductor_cpu import cuda_tensor
from helion._testing.inductor_cpu import helion_sources
from helion._testing.inductor_cpu import stock_inductor_fusion

if not requires_torch_version("2.16"):
    pytest.skip("helion.inductor needs torch 2.16", allow_module_level=True)

from torch._inductor import config as inductor_config
from torch._inductor.scheduler import FusionResult
from torch._inductor.scheduler import Scheduler

from helion.inductor import choices
from helion.inductor import fusion_plan
from helion.inductor.codegen.kernel import HelionKernel
from helion.inductor.codegen.scheduling import HelionScheduling

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Iterator

pytestmark = pytest.mark.cpu_only

Y, X, R = 1024, 64, 256
BACKENDS = pytest.mark.parametrize("backend", ["cute", "triton"])


@pytest.fixture(autouse=True)
def _stock_inductor_fusion() -> Iterator[None]:
    with stock_inductor_fusion():
        yield


def _tiles(fn: Callable[..., object], *args: torch.Tensor, **options) -> list[str]:
    """The loops over x of each kernel."""
    options = {"autotune_effort": "full", **options}
    return [
        re.search(r"hl\.tile\((.*)\):", source)[1]  # pyrefly: ignore
        for source in helion_sources(fn, *args, **options)
    ]


def _centered(a):
    return a - a.mean(-1, keepdim=True)


def _turned(y):
    return y.permute(1, 0, 2)


def _centered_and_sum(a):
    y = _centered(a)
    return y, _turned(y).sum(-1)


@BACKENDS
def test_a_sum_in_another_loop_order_joins(backend: str) -> None:
    a = cuda_tensor(Y, X, R)
    (source,) = helion_sources(
        _centered_and_sum, a, backend=backend, autotune_effort="full"
    )
    assert f"in hl.tile([{Y}, {X}]):" in source
    assert source.count(" = in0[") == 1


def test_not_without_a_search() -> None:
    """The default config of two loops over x can be far slower than that of a flat one."""
    a = cuda_tensor(Y, X, R)
    assert _tiles(_centered_and_sum, a, autotune_effort="none") == [
        str(Y * X),
        f"[{X}, {Y}]",
    ]


@pytest.mark.parametrize(
    "fn",
    [
        # Both load a scalar, too, which Inductor counts as shared data.
        lambda a: (
            (y := _centered(a * a[0, 0, 0])),
            (_turned(y) * a[0, 0, 0]).sum(-1),
        ),
        # Several reductions of the turned y, one of which reads the other.
        lambda a: (
            (y := _centered(a)),
            (s := _turned(y).sum(-1, keepdim=True)),
            (_turned(y) * s).amax(-1),
        ),
        # Three loops over x
        lambda a: (
            (y := _centered(a.view(Y, 16, 4, R))),
            y.permute(1, 0, 2, 3).sum(-1),
        ),
        # Loops of one length, and an array that both load in the order that they have.
        # Only the smaller y decides.
        lambda a: (
            (y := _centered(z := a.view(256, 256, R)).to(torch.bfloat16)),
            (_turned(y).float() * z).sum(-1),
        ),
        # The first two can fuse with the loops that they have, and go first. The sum
        # would have the third one's loops otherwise, and the maximum its own.
        lambda a: (
            a.amax(-1),
            (s := a.sum(-1, keepdim=True)),
            ((_turned(a) - _turned(s)) * a.view(X, Y, R)).sum(-1),
        ),
        # Neither sum needs the other, but the product that joins one of them needs both.
        lambda a: (
            a * (a.sum(-1) + (_turned(a) * a.view(X, Y, R)).sum(-1).t())[..., None]
        ),
    ],
    ids=[
        "a scalar",
        "two reductions",
        "three dims",
        "one length",
        "a pair first",
        "a product of both",
    ],
)
def test_one_kernel(fn: Callable[..., object]) -> None:  # Each case is another rule.
    assert len(_tiles(fn, cuda_tensor(Y, X, R))) == 1


@pytest.mark.parametrize(
    ("fn", "kernels"),
    [
        # The dims that the first one reduces are others.
        (lambda a: ((y := _centered(a)), y.permute(2, 1, 0).sum(-1)), 2),
        # Part of x
        (lambda a: ((y := _centered(a)), _turned(y[:, 1:]).sum(-1)), 2),
        # Two that only read a common array
        (lambda a: (a.sum(-1), _turned(a * 2).amax(-1)), 2),
        # The first one computes y in two loops over r, and the second one reads it in
        # one: they fuse with the loops that they have.
        (
            lambda a: (
                (y := _centered(a).view(128, 128, 8, 16) * a[:, :, :8, None]),
                y.view(128, 128, 128).sum(-1),
            ),
            1,
        ),
        # The flat sum is in the kernel of the mean. With the loops of the maximum that
        # kernel could not have it, and the maximum would save no launch.
        (
            lambda a: (
                _turned(t := a * 2 + 1).contiguous(),
                t.flatten(0, 1).sum(-1),
                _turned(y := _centered(t)).amax(-1),
                y.contiguous(),
            ),
            2,
        ),
    ],
    ids=["other dims", "part of x", "siblings", "a view", "a flat sum"],
)
def test_other_kernels_stay(fn: Callable[..., object], kernels: int) -> None:
    a = cuda_tensor(128, 128, 128)
    tiles = _tiles(fn, a)
    with mock.patch.object(choices, "match_loop_order", return_value=0):
        assert tiles == _tiles(fn, a)
    assert len(tiles) == kernels


def _with_max(z):
    """The turned z + 1.5 and its max over r."""
    t = _turned(z) + 1.5
    return t, t.amax(-1, keepdim=True)


@pytest.mark.parametrize(
    ("read", "softmax"),
    [
        (lambda z: ((_turned(z) + 1.5).double().argmax(-1),), False),
        (
            lambda z: (m := _with_max(z)[1], (_turned(z) + 1.5 == m).any(-1)),
            False,
        ),
        # No comparison
        (
            lambda z: (m := _with_max(z)[1], (m - _with_max(z)[0]).sqrt().amin(-1)),
            False,
        ),
        # The max is one result of a softmax's reduction.
        (
            lambda z: (
                (d := (t := _turned(z) + 1.5) - (m := t.amax(-1, keepdim=True)))
                .exp()
                .sum(-1, keepdim=True),
                m,
                (d == 0).any(-1),
            ),
            True,
        ),
        # The comparison is in the last of three kernels, which loads z in any plan, or a
        # copy of z that the first kernel stores.
        (
            lambda z: (
                m := _with_max(z)[1],
                z + 1.5 == _turned(m.amax(0, keepdim=True)),
            ),
            False,
        ),
        (
            lambda z: (
                m := _with_max(z)[1],
                v := z.double(),
                v + 1.5 == _turned(m.amax(0, keepdim=True)),
            ),
            False,
        ),
    ],
    ids=["argmax", "comparison", "root", "softmax", "another kernel", "a copy"],
)
def test_no_product_for_its_own_max(read: Callable[..., object], softmax: bool) -> None:
    """In Inductor's kernels all readers load z. In one the compiler could fuse the product
    into one of the two sums, and no element would equal the max."""

    def fn(a):
        z = a * a.mean(-1, keepdim=True)
        return z, *read(z)

    a = cuda_tensor(Y, X, R)
    tiles = _tiles(fn, a)
    with mock.patch.object(choices, "match_loop_order", return_value=0):
        assert tiles == _tiles(fn, a)
    # If each pass computed the same value, it would be a better plan.
    with (
        mock.patch.object(fusion_plan, "_can_miss_own_max", return_value=False),
        mock.patch.object(
            HelionKernel,
            "online_softmax_reduce",
            autospec=True,
            side_effect=HelionKernel.online_softmax_reduce,
        ) as reduce,
    ):
        assert len(_tiles(fn, a)) < len(tiles)
    assert reduce.called == softmax


def test_a_max_that_meets_no_value() -> None:
    """Nothing reads the max of z * 2, the next one is of sums, and the last one of an
    input, which has the same bits for all who load it."""

    def fn(a, b):
        z = a * a.mean(-1, keepdim=True)
        y = _centered(a)
        s = _turned(y).sum(-1)
        rest = b - b.amax(-1, keepdim=True) + _turned(z).sum(-1, keepdim=True)
        return z, (_turned(z) * 2).amax(-1), y, s.amax(0), rest

    args = cuda_tensor(Y, X, R), cuda_tensor(X, Y, R)
    with mock.patch.object(choices, "match_loop_order", return_value=0):
        before = len(_tiles(fn, *args))
    assert len(_tiles(fn, *args)) < before


@pytest.mark.parametrize(
    ("fn", "runs"),
    [
        (lambda a: (_centered(a), a.amax(-1)), 0),
        # The dims in one order, but two of one length
        (lambda a: (_centered(z := a.view(256, 256, R)), z.amax(-1)), 1),
        (_centered_and_sum, 1),
    ],
    ids=["one order", "one length", "two orders"],
)
def test_runs_of_the_fusion(fn: Callable[..., object], runs: int) -> None:
    with mock.patch.object(fusion_plan, "_fused", wraps=fusion_plan._fused) as fused:
        _tiles(fn, cuda_tensor(Y, X, R))
    assert fused.call_count == runs


def test_an_update_keeps_the_loops_that_it_needs() -> None:
    """The sum reads `a` in the order in which the update stores it, and `b` in two."""

    def fn(a, b, d):
        total = (_turned(b) * a).sum(-1)
        a.copy_((a + _centered(d)) * b)
        return total

    args = [cuda_tensor(128, 128, 128) for _ in range(3)]
    tiles = _tiles(fn, *args)
    with mock.patch.object(choices, "match_loop_order", return_value=0):
        assert tiles == _tiles(fn, *args) == ["[128, 128]"]


def test_beside_a_sum_over_x() -> None:
    """fusion_plan fuses this graph several times, for the producer of the last sum."""

    def fn(a, b):
        y = b * 2
        return *_centered_and_sum(a), y, (y * b).sum(0)

    args = cuda_tensor(Y, X, R), cuda_tensor(65536, 384)
    tiles = _tiles(fn, *args)
    assert f"[{Y}, {X}]" in tiles and f"[{X}, {Y}]" not in tiles


def test_a_mean_stays_in_its_loop_over_r() -> None:
    """In a loop its blocks of B elements add up a / B, which is finite for larger values
    than a sum of a. With CuTe the one kernel would read an r of 2048 as one block. It is
    one in two kernels, too, if it is 256 long."""

    def fn(a, w):
        variance, mean = torch.var_mean(a, -1, keepdim=True)
        return variance, mean, (_turned(a - mean) * w).sum(-1)

    def loops(backend: str, r: int) -> list[bool]:
        args = cuda_tensor(64, 16, r), cuda_tensor(16, 64, r)
        sources = helion_sources(fn, *args, autotune_effort="full", backend=backend)
        return [f"for tile_r in hl.tile({r}):" in source for source in sources]

    assert loops("cute", 2048) == [True, False]
    assert loops("triton", 2048) == [True]
    assert loops("cute", 256) == loops("triton", 256) == [False]


def test_the_order_is_that_of_the_kernels_around() -> None:
    """z needs both reductions and loads `a` in [y, x, r], where `b` and `c` lie in
    [x, y, r]."""

    def fn(a, b, c):
        first = a.sum(-1)
        second = (_turned(a) * b * c * first.t()[..., None]).sum(-1)
        return a * second.t()[..., None] + first[..., None]

    args = cuda_tensor(Y, X, R), cuda_tensor(X, Y, R), cuda_tensor(X, Y, R)
    assert _tiles(fn, *args) == [f"[{Y}, {X}]"]


@pytest.mark.parametrize("reduced", ["innermost", "outermost"])
def test_the_order_is_that_in_memory(reduced: str) -> None:
    """`a` lies in [y, x, r] or [r, y, x] and the others in [x, y, r] or [r, x, y],
    whichever of the two kernels loads them."""

    def array(*x):
        return cuda_tensor(*((*x, R) if reduced == "innermost" else (R, *x)))

    def r_last(*arrays):
        return arrays if reduced == "innermost" else [a.movedim(0, -1) for a in arrays]

    def first(a, b, c, d):
        a, b, _, _ = r_last(a, b, c, d)
        y = _centered(b).contiguous()
        return y, (_turned(y) * a).sum(-1)

    def second(a, b, c, d):
        a, b, c, d = r_last(a, b, c, d)
        y = _centered(a).contiguous()
        return y, (_turned(y) * b * c * d).sum(-1)

    args = array(Y, X), array(X, Y), array(X, Y), array(X, Y)
    for fn in (first, second):
        assert _tiles(fn, *args) == [f"[{X}, {Y}]"]


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_the_second_one_reads_what_y_holds(dtype: torch.dtype) -> None:
    def fn(a):
        y = _centered(a)
        return y, _turned(y).sum(-1, dtype=torch.int32)

    (source,) = helion_sources(
        fn, cuda_tensor(Y, X, R, dtype=dtype), autotune_effort="full"
    )
    (whole,) = re.findall(r"(\w+) = (\w+)\.to\(torch\.int32\)", source)
    rounded = re.findall(
        rf"(\w+) = (\w+)\.to\(torch\.bfloat16\)\n +{whole[1]} = \1\.to\(torch\.float32\)",
        source,
    )
    assert len(rounded) == (dtype == torch.bfloat16)


def test_an_update_in_place_runs_behind_both_sums() -> None:
    """One sums the old values and the other one the new ones, from a single load."""

    def fn(a):
        total = _turned(a).sum(-1)
        y = _centered(a)
        a.copy_(y)
        return total, _turned(y).sum(-1)

    (source,) = helion_sources(fn, cuda_tensor(Y, X, R), autotune_effort="full")
    body = [line.strip() for line in source.splitlines()]
    (load,) = [line.split()[0] for line in body if " = in0[" in line]
    (store,) = [i for i, line in enumerate(body) if line.startswith("in0[")]
    sums = [i for i, line in enumerate(body) if "torch.sum(" in line]
    assert len(sums) == 2 and max(sums) < store
    assert f"torch.sum({load}, -1)" in body[sums[0]]


def test_a_pair_that_does_not_fuse_keeps_its_loops() -> None:
    """The loops of a trial are off the node again before Inductor looks at another pair."""
    a = cuda_tensor(Y, X, R)
    plain = helion_sources(_centered_and_sum, a, autotune_effort="full")
    assert len(plain) == 1
    fuses = HelionScheduling.can_fuse
    refused = []

    def no_two_reductions(self, node1, node2):
        if node1.is_reduction() and node2.is_reduction():
            refused.append((node1, node2))
            return False
        return fuses(self, node1, node2)

    with mock.patch.object(HelionScheduling, "can_fuse", no_two_reductions):
        apart = helion_sources(_centered_and_sum, a, autotune_effort="full")
    assert refused
    with mock.patch.object(choices, "match_loop_order", return_value=0):
        assert apart == helion_sources(_centered_and_sum, a, autotune_effort="full")
    assert len(apart) == 2


@pytest.mark.parametrize(
    "options",
    [{}, {"benchmark_fusion": True}, {"loop_ordering_after_fusion": False}],
    ids=["asked", "benchmark_fusion", "no loop ordering"],
)
def test_not_where_inductor_keeps_the_loops(options: dict[str, bool]) -> None:
    """Inductor permutes no loops with loop_ordering_after_fusion off, and with
    benchmark_fusion it would time the two as they are."""
    asked = []

    def orders(*nodes):
        asked.append(nodes)
        return iter(())

    with (
        mock.patch.object(choices, "other_loop_orders", orders),
        inductor_config.patch(options),
        # (benchmark_fusion needs a GPU for its times.)
        mock.patch.object(
            Scheduler, "speedup_by_fusion", lambda *nodes: FusionResult.fuse(True)
        ),
    ):
        helion_sources(_centered_and_sum, cuda_tensor(Y, X, R), autotune_effort="full")
    assert bool(asked) == (not options)
