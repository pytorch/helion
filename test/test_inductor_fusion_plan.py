"""How helion.inductor chooses among the fusions of a graph whose split sums read what
it computes (fusion_plan): on the CPU, from the generated kernels."""

from __future__ import annotations

import pickle
import re
from typing import TYPE_CHECKING
from unittest import mock

import pytest
import torch
from torch._inductor import config as inductor_config
from torch._inductor.codegen.simd import SIMDScheduling

from helion._compat import requires_torch_version
from helion._testing.inductor_cpu import FAKE_MODE
from helion._testing.inductor_cpu import cuda_tensor
from helion._testing.inductor_cpu import helion_output_code
from helion._testing.inductor_cpu import helion_sources
from helion._testing.inductor_cpu import stock_inductor_fusion

if not requires_torch_version("2.16"):
    pytest.skip("helion.inductor needs torch 2.16", allow_module_level=True)

from torch._inductor.custom_graph_pass import CustomSchedulerPass
from torch._inductor.scheduler import Scheduler

from helion.inductor import config as helion_config
from helion.inductor import fusion_plan
from helion.inductor import refusals
from helion.inductor.support import MIX_ORDER_FINISHES

if TYPE_CHECKING:
    from collections.abc import Callable
    from collections.abc import Iterator

pytestmark = pytest.mark.cpu_only

FP32 = torch.float32.itemsize
# So few rows that Inductor mixes no sum over x with one over r.
UNMIXED = (2048, 8192)

# PyTorch 2.16.0 does not have it, and some of its nightlies do.
_needs_avoid_modular_indexing = pytest.mark.skipif(
    not hasattr(inductor_config, "avoid_modular_indexing"),
    reason="Inductor has no option avoid_modular_indexing",
)


@pytest.fixture(autouse=True)
def _stock_inductor_fusion() -> Iterator[None]:
    with stock_inductor_fusion():
        yield


@pytest.fixture
def plans() -> Iterator[list[fusion_plan.Traffic]]:
    """What the kernels of each plan of a compile move: Inductor's own first, then one
    for each order."""
    seen: list[fusion_plan.Traffic] = []
    count = fusion_plan.traffic

    def recording(*args):
        seen.append(count(*args))
        return seen[-1]

    with mock.patch.object(fusion_plan, "traffic", recording):
        yield seen


def _with_gathers(plan: fusion_plan.Traffic) -> int:
    return plan.num_bytes + sum(gather.num_bytes for gather in plan.gathers)


def _searched(fn: Callable[..., object], *args: torch.Tensor, code=False, **options):
    emit = helion_output_code if code else helion_sources
    return emit(fn, *args, autotune_effort="full", **options)


def _own_plan(fn: Callable[..., object], *args: torch.Tensor, code=False, **options):
    with mock.patch.object(fusion_plan, "_has_orders", lambda nodes: False):
        return _searched(fn, *args, code=code, **options)


def _split_first(x):
    # The loop of a mixed pair takes no row with a stride, so y stays outside.
    y = x * x.flatten()[:768:2]
    return y, y.sum(-1), (y * x).sum(0)


def _split_last(x):
    y = x * x[:1]
    return y, y.amax(), (y * x).sum(-1)


def _split_between(x):
    y = x * x.flatten()[:768:2]
    z = y * x
    return y, z, (y * x).sum(0), z.sum(-1)


@pytest.mark.parametrize(
    ("fn", "order", "kernel"),
    [
        (_split_first, "FIRST", ("out0[tile_y, tile_r, tile_x] =", "torch.sum(")),
        (_split_last, "LAST", ("out0[tile_x, :] =", "torch.sum(")),
        (
            _split_between,
            "BETWEEN",
            ("out0[tile_y, tile_r, tile_x] =", "out1[tile_y, tile_r, tile_x] ="),
        ),
    ],
)
@pytest.mark.parametrize("backend", ["cute", "triton"])
def test_each_order_is_the_only_best_one_somewhere(
    fn: Callable[..., object], order: str, kernel: tuple[str, ...], backend: str, plans
) -> None:
    x = cuda_tensor(65536, 384)
    sources = _searched(fn, x, backend=backend)
    own, *ordered = plans
    found = dict(zip((o.name for o in fusion_plan.ProducerOrder), ordered, strict=True))
    least = found.pop(order)
    assert all(least < plan for plan in found.values())
    assert least.num_bytes < own.num_bytes
    assert least.launches <= own.launches
    # The plan that is kept is the one that the graph runs.
    assert any(all(text in source for text in kernel) for source in sources)
    assert sources != _own_plan(fn, x, backend=backend)


def _chain(x, w):
    y = x * w
    z = y.relu()
    return y, z, z.sum(0), (z * x).sum(0)


def _small_operand(x, w):
    m = w + 0.1 * x.mean(0)
    y = x - m
    return m, y, y.sum(-1), (y * x).sum(0)


def _shared_scale(x, w):
    y = x * w[:, :1]
    return y, y.sum(-1), (y * x * w[:, :1]).sum(0)


def _shared_scale_joined(x, w):
    c = w[:, :1]
    y = x * c
    z = y * x
    return y, z, (y * x * c).sum(0), (z * c).sum(0), z.sum(-1)


@pytest.mark.parametrize(
    ("fn", "saved"),
    [
        # The splits of z.sum(0) and (z * x).sum(0) join each other before either can
        # take z, which first waits for y. The two of them then take both.
        (_chain, 2),
        # y waits for one row of m, not for an array of its own size.
        (_small_operand, 1),
        # The split loads the scale c as y does. That is not what they share.
        (_shared_scale, 1),
        (_shared_scale_joined, 2),
    ],
)
def test_a_split_takes_its_producer(fn, saved: int, plans) -> None:
    x, r = UNMIXED
    _searched(fn, cuda_tensor(x, r), cuda_tensor(1, r))
    own, *ordered = plans
    least = min(plan for plan in ordered if plan.launches <= own.launches)
    # The arrays that are not loaded or stored again, up to a few sums.
    size = x * r * FP32
    assert own.num_bytes - least.num_bytes == pytest.approx(saved * size, rel=0.06)


def test_a_sum_that_is_not_split_has_its_producer_in_each_order(plans) -> None:
    # The mean of c is its sum times 1 / 8, a node that could join the sum before c does.
    # Then the plans that give y to its split would have one launch more than Inductor's.
    def fn(x, a, b):
        c = a + b
        return *_split_first(x), c, c.view(8, -1).mean(0)

    args = cuda_tensor(65536, 384), *(cuda_tensor(1, 8, 64, 128) for _ in range(2))
    sources = _searched(fn, *args)
    own, *ordered = plans
    assert all(plan.launches <= own.launches for plan in ordered)
    assert any("out0[tile_y, tile_r, tile_x] =" in source for source in sources)
    (joined,) = [source for source in sources if "out0[:, tile_x] =" in source]
    assert "torch.sum(" in joined


def test_a_tie_keeps_inductors_plan(plans) -> None:
    def fn(x):
        y = x.relu()
        return y, y.sum(0)

    x = cuda_tensor(65536, 64)
    sources = _searched(fn, x)
    assert len(plans) == 4
    assert len(set(plans)) == 1
    assert sources == _own_plan(fn, x)


def _save_a_few_bytes(x, w, b):
    centered = x - x.amax(1, keepdim=True)
    y, z = centered * w, centered + b
    return z.sum(0), y.sum(0), z.to(torch.bfloat16), y


def _save_a_launch(x, w, b):
    y = x * w + b
    return y, y - y.amax(1, keepdim=True), y.sum(0).sqrt()


@pytest.mark.parametrize(
    ("fn", "shape", "dtype", "is_taken"),
    [
        (_save_a_few_bytes, (65536, 384), torch.float32, False),
        (_save_a_launch, (1048576, 16), torch.bfloat16, True),
    ],
)
def test_a_plan_has_to_save_a_hundredth_or_a_launch(
    fn, shape: tuple[int, int], dtype: torch.dtype, is_taken: bool, plans
) -> None:
    # One order of the first loads `b` once less: 1.5 kB of 356 MB.
    w, b = cuda_tensor(shape[1]), cuda_tensor(shape[1])
    args = cuda_tensor(*shape, dtype=dtype), w, b
    sources = _searched(fn, *args)
    own, *ordered = plans
    least = min(plan for plan in ordered if plan.launches <= own.launches)
    assert 0.99 * own.num_bytes < least.num_bytes < own.num_bytes
    assert (least.launches < own.launches) == is_taken
    assert (sources != _own_plan(fn, *args)) == is_taken


def test_a_plan_with_more_launches_is_not_taken(plans) -> None:
    # With the splits first the kernels load and store 1% less, in one launch more.
    def fn(x, w):
        y = x * w
        return y, (y * x).sum(0), (y > 0).float().mean(), y.square().mean(-1)

    args = cuda_tensor(65536, 384), cuda_tensor(1, 384)
    sources = _searched(fn, *args)
    own, first, *_ = plans
    assert first.num_bytes < 0.99 * own.num_bytes
    assert first.launches == own.launches + 1
    assert sources == _own_plan(fn, *args)


def test_the_hundredth_is_of_the_gathers_too(plans) -> None:
    # One order loads `x` once less, 1.5% of the bytes without t[i] and 0.8% with it.
    def fn(x, t, i):
        return *_split_first(x), t[i]

    x, t = cuda_tensor(65536, 384), cuda_tensor(2**20, 1536)
    args = x, t, cuda_tensor(2**20, dtype=torch.int64)
    options = {"assert_indirect_indexing": False}
    sources = _searched(fn, *args, **options)
    own, least = plans[0], min(plans)
    assert least.num_bytes < 0.99 * own.num_bytes
    assert own.num_bytes - least.num_bytes < 0.01 * _with_gathers(own)
    assert sources == _own_plan(fn, *args, **options)


def _centered(x, a):
    s = x + a
    y = s - torch.var_mean(s, -1, keepdim=True)[1]
    return y, y.sum(0)


def _flipped(x, a):
    s = x.flip(-1)
    y = s - torch.var_mean(s, -1, keepdim=True)[1]
    z = y * a[0]
    return z, z.sum(0), y.sum(-1), z - z.sum(-1, keepdim=True)


def _mean_loops(sources: list[str]) -> bool:
    """Whether a kernel takes a mean and variance in a loop, whose blocks scale x."""
    return any("/ tile_r.block_size" in source for source in sources)


@pytest.mark.parametrize(
    ("fn", "shape", "backend", "loops", "is_taken"),
    [
        # Every plan reads the row as one block.
        (_centered, (131072, 384), "cute", False, True),
        (_centered, (131072, 384), "triton", False, True),
        # In the other plan the kernel of the mean computes y as well. CuTe then reads
        # the row as one block, and Triton in a loop as before.
        (_centered, (16384, 2048), "cute", True, False),
        (_centered, (16384, 2048), "triton", True, True),
        # The kernel of the mean loads x backwards. No input names its row, and it loops.
        # In the plan with the fewest bytes it computes z as well, and a[0] names the row.
        # CuTe takes another one, which leaves that kernel as it is.
        (_flipped, (16384, 2048), "cute", True, True),
        (_flipped, (16384, 2048), "triton", True, True),
    ],
)
def test_a_mean_stays_in_its_loop(
    fn, shape: tuple[int, int], backend: str, loops: bool, is_taken: bool, plans
) -> None:
    args = cuda_tensor(*shape), cuda_tensor(*shape)
    own = _own_plan(fn, *args, backend=backend)
    sources = _searched(fn, *args, backend=backend)
    assert min(plans).num_bytes < 0.99 * plans[0].num_bytes
    assert _mean_loops(own) == _mean_loops(sources) == loops
    assert (sources != own) == is_taken


@pytest.mark.parametrize("backend", ["cute", "triton"])
def test_a_mean_in_a_loop_does_not_join_a_mixed_pair(backend: str, plans) -> None:
    # The pair of the mean and the sum over x would load x, c, d and e once less. It
    # reads each row as one block.
    def fn(x, a, b, c, d, e):
        y = a.float() * b.float()
        v, m = torch.var_mean(x + c + d + e, -1)
        return y, v, m, (y + a + b + x + c + d + e).sum(0)

    integers = [cuda_tensor(8192, 2048, dtype=torch.int64) for _ in range(5)]
    args = cuda_tensor(8192, 2048), *integers
    sources = _searched(fn, *args, backend=backend)
    own, least = plans[0], min(plans)
    assert least.num_bytes < 0.99 * own.num_bytes
    assert own.means and not least.means
    assert sources == _own_plan(fn, *args, backend=backend)


@pytest.mark.parametrize("scores", [True, False])
@pytest.mark.parametrize("backend", ["cute", "triton"])
def test_a_mean_stays_in_a_loop_that_other_reads_make(
    backend: str, scores: bool, plans
) -> None:
    # The kernel of the mean loads every other element of x, and loops. In the other plan
    # it loads y. Once Inductor has merged the loops, that is one run of memory, which the
    # kernel reads as one block, whatever the tiling scores say.
    def fn(x, w):
        a, c = x[:, ::2], w[:, :1]
        y = a * c
        s = y.float()
        v, m = torch.var_mean(s, -1, correction=0)
        return y, v, m, s.amax(-1), (y + a + c).amax(0)

    half = torch.bfloat16
    args = cuda_tensor(65536, 160, dtype=half), cuda_tensor(1, 80, dtype=half)
    with inductor_config.patch({"triton.coalesce_tiling_analysis": scores}):
        own = _own_plan(fn, *args, backend=backend)
        sources = _searched(fn, *args, backend=backend)
    assert min(plans).num_bytes < 0.99 * plans[0].num_bytes
    assert _mean_loops(own) and sources == own


@pytest.mark.parametrize("backend", ["cute", "triton"])
def test_a_layer_norm_beside_a_split_leaves_it_its_plan(backend: str) -> None:
    # Its kernel is the same in both plans.
    def fn(z, x):
        return torch.nn.functional.layer_norm(z, [3072]), *_split_first(x)

    args = cuda_tensor(64, 3072), cuda_tensor(65536, 384)
    own = _own_plan(fn, *args, backend=backend)
    sources = _searched(fn, *args, backend=backend)
    assert sources != own
    (norm,) = (source for source in own if "hl.tile(64)" in source)
    assert norm in sources


def test_views_of_one_array_are_loads_of_their_own(plans) -> None:
    # Joined, both sums load x in one kernel, but in two views of it, which is as much
    # as two kernels load.
    def fn(x):
        y = x.relu()
        return y, y.sum(0), (y * x.flip(0)).sum(0)

    _searched(fn, cuda_tensor(65536, 64))
    # At least x twice and y once.
    assert all(plan.num_bytes >= 3 * 65536 * 64 * FP32 for plan in plans)


def test_a_mixed_pair_loads_once_and_stores_its_partials(plans) -> None:
    # A kernel for y, one for the three sums, which loads y once though it walks it in
    # two orders, and a launch for both sums over x that adds up their partials, one row
    # of each for each 32 x (on a GB300).
    def fn(x, w):
        y = x * w
        return y, y.amax(-1), (y * y).sum(0), y.sum(0)

    x, r = 65536, 384
    _searched(fn, cuda_tensor(x, r), cuda_tensor(x, r))
    partials, row = x // 32 * r * FP32, r * FP32
    expected = 4 * x * r * FP32 + x * FP32 + 2 * (2 * partials + row)
    assert plans[0] == fusion_plan.Traffic(expected, 3 if MIX_ORDER_FINISHES else 4)


def _launches(text: str) -> int:
    """The Helion kernels that a module calls, and the partials that PyTorch adds up."""
    calls = r"\bhelion_(?!in_sequence)\w+\(|\.sum\(dim=0\)"
    return len(re.findall(calls, text.split("def call(")[1]))


def _two_rounded(x, w):
    y = x * w
    return y, y.amax(-1), (y * y).sum(0).bfloat16(), y.sum(0).bfloat16()


def _wide_rounded(x, w):
    y = x * w
    return y, y.amax((1, 2)), (y * y).sum(0).bfloat16(), y.sum(0).bfloat16()


def _a_product(x, w):
    y = x * w
    return y, y.amax(-1), y.prod(0), y.sum(0).bfloat16()


def _parts_of_a_row(x, w):
    # No part lies in one piece.
    y = x * w
    return y, y.amax((1, 2)), torch.cat(((y * y).sum(0), y.sum(0)), 1)


@pytest.mark.skipif(
    not MIX_ORDER_FINISHES, reason="this PyTorch asks no kernel to end the sums"
)
@pytest.mark.parametrize(
    ("fn", "shape", "ends", "stored"),
    [
        # One launch ends both sums and rounds them. No kernel loads them again.
        (_two_rounded, (65536, 384), 1, 2 * 2),
        (_wide_rounded, (65536, 12, 32), 1, 2 * 2),
        # torch.prod takes the partials of the product.
        (_a_product, (65536, 384), 2, FP32 + 2),
        (_parts_of_a_row, (65536, 12, 32), 2, 2 * FP32),
        # A graph of two launches ends each sum of so many partials of few columns, which
        # counts as one. Then a kernel rounds each.
        (_two_rounded, (524320, 17), 4, 2 * (FP32 + FP32 + 2)),
    ],
)
def test_the_sums_of_a_loop_end_together_where_they_can(
    fn, shape: tuple[int, ...], ends: int, stored: int, plans
) -> None:
    _searched(fn, cuda_tensor(*shape), cuda_tensor(*shape))
    x, r = shape[0], torch.Size(shape[1:]).numel()
    partials = (x + 31) // 32 * r * FP32
    # A kernel for y, and the loop, which loads y and stores amax() and the partials
    expected = 4 * x * r * FP32 + x * FP32 + 2 * 2 * partials + r * stored
    assert plans[0] == fusion_plan.Traffic(expected, 2 + ends)


def test_a_sum_that_another_node_joined_is_read_finished(plans) -> None:
    # The pair of both sums gives up the last kernel of y.sum(0). The partials of the
    # pair are added up in a launch of their own, and s * s reads s.
    def fn(x, w):
        y = x * w
        s = y.sum(0)
        return y, y.amax(-1), s, s * s

    x, r = 65536, 384
    args = cuda_tensor(x, r), cuda_tensor(x, r)
    _searched(fn, *args)
    partials, row = x // 32 * r * FP32, r * FP32
    expected = 4 * x * r * FP32 + x * FP32 + 2 * partials + 3 * row
    assert plans[0] == fusion_plan.Traffic(expected, 4)
    assert _launches(_own_plan(fn, *args, code=True)) == 4


def _halves(x, z, a, t, i):
    first, second = x.chunk(2, 0)
    y = z.relu()
    return y, (y * first).sum(-1), (y * second).sum(0)


def _transposed(x, z, a, t, i):
    y = z.relu()
    return y, (y * z).sum(0), a.sum(-1), (a * a.T).sum(0)


def _two_orders(x, z, a, t, i):
    y = z.view(8, 65536, 48).relu()
    return y, y.amax((0, 2)), y.permute(1, 2, 0).square().sum(0)


def _shared_gather(x, z, a, t, i):
    y = z.relu()
    return y, (y * t[i]).sum(-1), (y * t[i]).sum(0)


@pytest.mark.parametrize(
    ("fn", "arrays"),
    [
        # In arrays of 65536 x 384 float32: z, y; y and both halves of x
        (_halves, 5),
        # z, y; a and a.T
        (_transposed, 2 + 2 * 4096**2 / (65536 * 384)),
        # z, y; y with its r walked as [8, 48] and as [48, 8]
        (_two_orders, 4),
        # z, y; y and a gather for each sum
        (_shared_gather, 5),
    ],
)
def test_the_sums_of_a_mixed_pair_share_what_both_read(fn, arrays, plans) -> None:
    x, z = cuda_tensor(131072, 384), cuda_tensor(65536, 384)
    a, t = cuda_tensor(4096, 4096), cuda_tensor(2**20, 384)
    i = cuda_tensor(65536, dtype=torch.int64)
    _searched(fn, x, z, a, t, i, assert_indirect_indexing=False)
    # And the partials of the sums over x
    moved = _with_gathers(plans[0])
    assert moved == pytest.approx(arrays * 65536 * 384 * FP32, rel=0.04)


@pytest.mark.parametrize("backend", ["cute", "triton"])
def test_a_list_that_a_split_leaves_costs_a_launch(backend: str, plans) -> None:
    # Inductor's plan computes all members of the list in one launch. The split of
    # (a * x).sum(0) can take a, but then the others have a launch of their own.
    def fn(x, *short):
        a, *others = torch._foreach_add([x, *short], 1)
        return a, *others, a.sum(-1), (a * x).sum(0)

    args = cuda_tensor(16384, 384), *map(cuda_tensor, (64, 32, 16))
    text = helion_output_code(fn, *args, autotune_effort="full", backend=backend)
    own, first, *_ = plans
    assert first < own and first.launches == own.launches + 1
    assert _launches(text) == own.launches


def test_the_readers_of_a_whole_sum_of_a_mixed_pair_have_a_launch(plans) -> None:
    # A sum over x with this many results is not split, so s * s joins it. Inductor
    # emits s * s behind the launch that adds up the partials. b * s reads s, not them.
    def fn(x, a, b):
        s = a.sum(0)
        return *_split_first(x), a.sum(-1), s, s * s, b * s

    args = cuda_tensor(65536, 384), cuda_tensor(12288, 16384), cuda_tensor(4096, 16384)
    text = _own_plan(fn, *args, code=True)
    _searched(fn, *args)
    assert plans[0].launches == _launches(text)
    x, a, b = (arg.numel() * FP32 for arg in args)
    # x, y; y, x; a and its partials, twice; b, b * s
    assert plans[0].num_bytes == pytest.approx(4 * x + a + 2 * a / 16 + 2 * b, rel=0.01)


def test_a_graph_with_a_cpu_node_has_orders(plans) -> None:
    def fn(x, t, i):
        return *_split_first(x), torch.arange(3) * 2, t[i], *torch.var_mean(t, -1)

    with FAKE_MODE:
        t, i = torch.empty(100, 2000), torch.empty(5, dtype=torch.int64)
    _searched(fn, cuda_tensor(65536, 384), t, i)
    assert min(plans) < plans[0]


def _chunks(x, z, i, t, w, c):
    a, b, c = x.chunk(3, -1)
    y = a * b * c + z
    return y, (y * z).sum(-1), (y * a * b * c).amax(0)


def _gather(x, z, i, t, w, c):
    g = t[i]
    y = g * z + z.exp()
    return y, (y * g).sum(-1), (y * z * z.sin()).amax(0)


def _two_gathers(x, z, i, t, w, c):
    y = t[i] * z + t[i + 1]
    return y, y.sum(0)


def _small_table(x, z, i, t, w, c):
    y = z * c[i][:, None]
    return y, y.sum(0)


def _windows(x, z, i, t, w, c):
    y = w[1:] * w[:-1] + z
    return y, y.sum(0)


def _long_windows(x, z, i, t, w, c):
    y = t[1:65537] * t[:65536] + t[131072:196608] + z
    return y, y.sum(0)


@pytest.mark.parametrize(
    ("fn", "arrays"),
    [
        # Each number is in arrays of 65536 x 384 float32. y = f(x, z) with the split,
        # then the sum of y * z: 3/2 for the three halves, z, y; y, z.
        (_chunks, 1.5 + 2 + 2),
        # t[i], z, y; y, t[i]
        (_gather, 3 + 2),
        # Both gathers, z, y, all in the split's kernel
        (_two_gathers, 4),
        # z, y, and the table of 384 elements
        (_small_table, 2),
        # The windows overlap: w once, z, y
        (_windows, 3),
        # Two that overlap and one apart from them, z, y
        (_long_windows, 4),
    ],
)
def test_slices_and_gathers_load_what_they_take(fn, arrays: float, plans) -> None:
    x = cuda_tensor(65536, 1152, dtype=torch.float16)
    z = cuda_tensor(65536, 384)
    i = cuda_tensor(65536, dtype=torch.int64)
    t, w, c = cuda_tensor(2**20, 384), cuda_tensor(65537, 384), cuda_tensor(384)
    _searched(fn, x, z, i, t, w, c, assert_indirect_indexing=False)
    own, *others = map(_with_gathers, plans)
    assert own == pytest.approx(arrays * 65536 * 384 * FP32, rel=0.02)
    assert all(moved >= own * 0.98 for moved in others)


def _one_lookup_in_both_sums(h, t, i, j):
    # Inductor joins the sums in a kernel that loads t[i] once. If the split takes y
    # instead, h is loaded once less, and t[i] once more. (The loop of both sums takes
    # no row with a stride, so y stays outside.)
    y = h * h.flatten()[:768:2]
    return y, (y * t[i]).sum(-1), (y * h * t[i]).sum(0)


def _two_lookups_in_one_table(h, t, i, j):
    # In Inductor's plan the split takes y. If the sum over the rows takes it instead,
    # its kernel loads t[i] and t[j], and the split's loads h again.
    y = t[i] * h
    return y, (y * t[j]).sum(-1), (y * h).amax(0)


@pytest.mark.parametrize(
    ("fn", "low", "table", "changes"),
    [
        (_one_lookup_in_both_sums, torch.float16, torch.float32, False),
        (_one_lookup_in_both_sums, torch.float32, torch.float16, True),
        (_two_lookups_in_one_table, torch.float16, torch.float32, False),
    ],
)
def test_a_plan_pays_for_the_gathers_that_only_inductors_can_share(
    fn, low: torch.dtype, table: torch.dtype, changes: bool
) -> None:
    h, t = cuda_tensor(65536, 384, dtype=low), cuda_tensor(2**20, 384, dtype=table)
    i, j = (cuda_tensor(65536, dtype=torch.int64) for _ in range(2))
    options = {"assert_indirect_indexing": False}
    own = _own_plan(fn, h, t, i, j, **options)
    assert (_searched(fn, h, t, i, j, **options) != own) == changes


def test_a_gather_of_a_full_sum_costs_one_element_an_iteration(plans) -> None:
    def fn(x, t, i):
        return *_split_first(x), t[i].sum()

    t, i = cuda_tensor(2**20), cuda_tensor(65537, dtype=torch.int64)
    _searched(fn, cuda_tensor(65536, 384), t, i, assert_indirect_indexing=False)
    (gather,) = plans[0].gathers
    assert gather.num_bytes == pytest.approx(65537 * FP32, rel=0.01)


def test_a_gather_that_waits_for_a_kernel_without_a_dtype() -> None:
    # index_put_ waits for the sort, an aten kernel with two outputs.
    def fn(x, b, i, v):
        s, _ = b.sort(0)
        b.index_put_((i,), v)
        return s, *_split_first(x)

    x, b, v = cuda_tensor(65536, 384), cuda_tensor(1024, 64), cuda_tensor(32, 64)
    i = cuda_tensor(32, dtype=torch.int64)
    assert _searched(fn, x, b, i, v, assert_indirect_indexing=False)


def _product(b, x, h, i):
    y = x * b
    return y, (y * b).sum(-1), (y * h).amax(0)


def _gathered_product(b, x, h, i):
    y = x[i] * b
    return y, (y * b).sum(-1), (y * h).amax(0)


@pytest.mark.parametrize("read", [_product, _gathered_product])
def test_an_array_that_another_kernel_wrote_in_place_is_loaded(read, plans) -> None:
    # The kernel of b[m] = v, index_put_, has no tensor output. In Inductor's plan two
    # kernels load b after it, and one if the first sum takes y.
    def fn(b, m, v, x, h, i):
        b[m] = v
        return read(b, x, h, i)

    b, x = cuda_tensor(65536, 384), cuda_tensor(65536, 384)
    m = cuda_tensor(65536, 384, dtype=torch.bool)
    h = cuda_tensor(65536, 384, dtype=torch.float16)
    i = cuda_tensor(65536, dtype=torch.int64)
    _searched(fn, b, m, cuda_tensor(1000), x, h, i, assert_indirect_indexing=False)
    saved = plans[0].num_bytes - min(plans).num_bytes
    assert saved == pytest.approx(65536 * 384 * FP32, rel=0.02)


def test_a_split_and_its_producer_read_what_another_kernel_wrote_in_place() -> None:
    def fn(b, m, v):
        b[m] = v
        y = b * 2
        return y, (y * b).sum(0)

    args = cuda_tensor(65536, 384), cuda_tensor(65536, 384, dtype=torch.bool)
    for effort in ("full", "none"):
        assert helion_sources(fn, *args, cuda_tensor(1000), autotune_effort=effort)


def test_one_order_written_with_other_loops_is_one_load(plans) -> None:
    # y and y * x walk [z, r, y, x] with the loops of the image or with one flat loop.
    def fn(x, w):
        y = x - w
        return y, y.sum((0, 2, 3)), y * x

    n = 64 * 128 * 56 * 56 * FP32
    _searched(fn, *(cuda_tensor(64, 128, 56, 56) for _ in range(2)))
    # x, w, y and y * x once, and a few sums.
    assert all(plan.num_bytes == pytest.approx(4 * n, rel=0.01) for plan in plans)


def test_a_write_in_place_does_not_load_what_it_waits_for(plans) -> None:
    def fn(x, b):
        y = x * b
        out = y, y.sum(0), y.sum(-1)
        b.add_(1)
        return out

    _searched(fn, cuda_tensor(65536, 384), cuda_tensor(65536, 384))
    n = 65536 * 384 * FP32
    # y = x * b; the pair's load of y; b + 1.
    assert plans[0].num_bytes == pytest.approx((3 + 1 + 2) * n, rel=0.02)


@_needs_avoid_modular_indexing
def test_a_producer_left_alone_gets_its_own_loops_back() -> None:
    # Inductor's own plan is kept here, and its run left a producer with the loops of
    # a split that did not take it.
    def fn(x, z):
        y = x + z.view(32, 64, 8192).transpose(0, 1).reshape(UNMIXED)
        return y.sum(0), y.square().mean(-1)

    args = cuda_tensor(*UNMIXED), cuda_tensor(*UNMIXED)
    with inductor_config.patch(avoid_modular_indexing=True):
        assert _searched(fn, *args) == _own_plan(fn, *args)


def test_only_searched_graphs_that_the_fusion_does_not_time_have_orders(plans) -> None:
    ask, answers = fusion_plan._has_orders, []

    def asking(nodes):
        # These time kernels of their own while they fuse.
        for option in (
            "benchmark_fusion",
            "benchmark_kernel",
            "max_autotune",
            "max_autotune_gemm",
        ):
            with inductor_config.patch({option: True}):
                answers.append(ask(nodes))
        # Without a search the default decides the time as much as the loads.
        with helion_config.patch(autotune_effort="none"):
            answers.append(ask(nodes))
        # Stock Inductor.
        with inductor_config.patch(cuda_backend="triton"):
            answers.append(ask(nodes))
        return ask(nodes)

    with mock.patch.object(fusion_plan, "_has_orders", asking):
        _searched(_split_first, cuda_tensor(65536, 384))
    assert answers == [False] * 6
    assert len(plans) == 4


@_needs_avoid_modular_indexing
def test_a_refused_reindex_leaves_the_producer_alone() -> None:
    # Under this option Inductor keeps indices affine. It refuses the split's three
    # loops for y, which copies w with four.
    def fn(x, w):
        y = x + w.view(384, 16, 16, 256).permute(3, 2, 1, 0).reshape(65536, 384)
        return y.sum(0), (y * x).sum(0), y.amax(-1), y * 2

    with inductor_config.patch(avoid_modular_indexing=True):
        for effort in ("full", "none"):
            args = cuda_tensor(65536, 384), cuda_tensor(65536, 384)
            assert helion_sources(fn, *args, autotune_effort=effort)


def _state(nodes) -> list[object]:
    return [
        (
            type(group).__name__,
            group.get_name(),
            node.get_name(),
            str(getattr(node, "_sizes", None)),
            sorted(map(str, node.read_writes.reads)),
            sorted(map(str, node.unmet_dependencies)),
            sorted(node.ancestors),
        )
        for group in nodes
        for node in group.get_nodes()
    ]


def test_a_run_leaves_nothing_behind() -> None:
    # In-place writes wait for the readers of what they overwrite, and the fusion drops
    # these dependencies as it goes. Inductor's own order, run once more at the end,
    # gives its first plan again, and the plan that is kept is that of its run.
    def fn(x, b):
        y = x * b
        z = y.relu()
        out = y, z, (y * x).sum(0), z.sum(-1), y.amax(-1)
        b.add_(1)
        x.mul_(b)
        return out

    kept, runs = [], []
    fuse = fusion_plan.LeastTraffic.fuse

    def twice(self, scheduler, unfused, nodes):
        once = scheduler.fuse_nodes
        runs.append(_state(nodes))

        def recording(before):
            after = once(before)
            runs.append(_state(after))
            return after

        with mock.patch.object(scheduler, "fuse_nodes", recording):
            kept.append(_state(fuse(self, scheduler, unfused, nodes)))
            before = unfused.restore()
            # Inductor keeps them by node, whatever its loops are.
            assert not SIMDScheduling.candidate_tilings.cache_info().currsize
            return scheduler.fuse_nodes(before)

    with mock.patch.object(fusion_plan.LeastTraffic, "fuse", twice):
        _searched(fn, cuda_tensor(65536, 384), cuda_tensor(65536, 384))
    own, *ordered, again = runs
    assert again == own
    assert kept[0] in ordered and kept[0] != own


def _sums_of_slices(x, w):
    # Far from the last sum, and one kernel can still run the two.
    first = x.sum(-1)
    # Each two of these load one array, and no two can fuse.
    slices = [part.sum(-1) for part in x.split(24, 1)]
    y = x.relu()
    # In one kernel once the loops of x.t() are turned.
    turned = x.t() + 1, x * w
    return first, *slices, *turned, y, (y * x).sum(0), x.sum(0)


@pytest.mark.parametrize("backend", ["cute", "triton"])
def test_the_runs_share_what_cannot_fuse(backend: str) -> None:
    # Of each question, whether Inductor was asked.
    asked: list[bool] = []
    can_fuse = refusals.Refusals.can_fuse
    fuse = fusion_plan.LeastTraffic.fuse

    def checked(self, *nodes, **options):
        ask, calls = self.ask, []

        def asking(*args, **kwargs):
            calls.append(args)
            # A mixed pair asks about each of its sides.
            with mock.patch.object(self, "ask", ask):
                return ask(*args, **kwargs)

        with mock.patch.object(self, "ask", asking):
            answer = can_fuse(self, *nodes, **options)
        asked.append(bool(calls))
        if not calls:
            assert answer is ask(*nodes, **options) is False
        return answer

    first: list[int] = []

    def after_inductors_run(self, *args):
        first.append(len(asked))
        return fuse(self, *args)

    def far(_self, node1, node2):
        return abs(node1.min_order - node2.min_order) > 8

    with (
        mock.patch.object(refusals.Refusals, "can_fuse", checked),
        mock.patch.object(fusion_plan.LeastTraffic, "fuse", after_inductors_run),
        mock.patch.object(Scheduler, "are_long_distant_nodes", far),
    ):
        args = cuda_tensor(65536, 384), cuda_tensor(384)
        _searched(_sums_of_slices, *args, backend=backend)
    # The runs after Inductor's own have most answers from it.
    later = asked[first[0] :]
    assert later
    assert sum(later) < 0.3 * len(later)


def test_a_refusal_is_for_the_loops_that_were_asked_about() -> None:
    # A pointwise node that can fuse keeps the loops that it takes for that, and the
    # conditionals of a graph can move it (_with_conditionals_as_in()).
    def fn(x, w):
        y = x * w
        return y, y.sum(-1), (y * x).sum(0)

    numbers = []

    def changed(_self, scheduler, unfused, nodes):
        node, *_ = unfused.restore()
        loops, place = node.snapshot_loop_state(), node.min_order

        def number():
            numbers.append(scheduler.can_fuse.__self__._loops(node))

        number()
        node.apply_new_loop_order([1, 0])
        number()
        node.restore_loop_state(loops)
        node.min_order += 1
        number()
        node.min_order = place
        number()
        return scheduler.fuse_nodes(unfused.restore())

    with mock.patch.object(fusion_plan.LeastTraffic, "fuse", changed):
        _searched(fn, cuda_tensor(65536, 384), cuda_tensor(384))
    first, turned, moved, again = numbers
    assert first == again
    assert len({first, turned, moved}) == 3


def test_conditionals_keep_the_order_of_inductors_plan(plans) -> None:
    def cond(p, x):
        branches = (lambda a: (a.sin(),)), (lambda a: (a.cos(),))
        return torch.ops.higher_order.cond(p, *branches, (x,))[0]

    # A kernel for y and the last sum moves the least, but runs `second` first.
    def turned(p, x, u, _v):
        y = x.relu()
        first, second = cond(p, y), cond(p, u)
        return first, second, y.sum(-1), (y * x + second).sum(0)

    # Another plan is taken, and the loops of the list share a launch.
    def kept(p, x, u, v):
        f, g = torch._foreach_add([u, v], 1)
        first = cond(p, x[0])
        second, third = cond(p, first + x.exp().sum(0)), cond(p, f)
        y = x.relu()
        return second, third, g, y, y.sum(-1), (y * x).sum(0)

    args = torch.tensor(True), cuda_tensor(65536, 384), cuda_tensor(384)
    for fn, order in ((turned, ["0", "1"]), (kept, ["0", "1", "2"])):
        plans.clear()
        code = _searched(fn, *args, cuda_tensor(64), code=True)
        assert re.findall(r"# subgraph: true_graph_(\d)", code) == order
    own, *ordered = plans
    assert min(ordered) < own


@pytest.mark.parametrize(
    "option", ["_pre_fusion_custom_pass", "_post_fusion_custom_pass"]
)
def test_a_pass_that_the_user_has_set_stays(option: str) -> None:
    calls = []

    def users(nodes):
        calls.append(option)
        return nodes

    x = cuda_tensor(65536, 384)
    own = _own_plan(_split_first, x)
    # Nothing is copied for a choice that does not come.
    with mock.patch.object(fusion_plan, "SchedulerState", None):
        # Set after helion.inductor was imported, then before
        with inductor_config.patch({option: users}):
            assert _searched(_split_first, x) == own
        with inductor_config.patch(
            _pre_fusion_custom_pass=None, _post_fusion_custom_pass=None
        ):
            setattr(inductor_config, option, users)
            fusion_plan.register_fusion_plan()
            assert _searched(_split_first, x) == own
    assert calls == [option] * 2


def test_both_passes_are_registered_with_keys_for_inductors_cache() -> None:
    options = "_pre_fusion_custom_pass", "_post_fusion_custom_pass"
    with inductor_config.patch(dict.fromkeys(options)):
        fusion_plan.register_fusion_plan()
        passes = [getattr(inductor_config, option) for option in options]
        fusion_plan.register_fusion_plan()
        assert [getattr(inductor_config, option) for option in options] == passes
        assert all(isinstance(p, CustomSchedulerPass) and p.uuid() for p in passes)


def test_the_config_can_be_written_into_a_script_and_saved() -> None:
    # The script that reproduces a failed compile sets each option that is not at its
    # default. PyTorch leaves out the pass before the fusion. Only the line of the other
    # pass runs here: with fbtriton the script also sets inductor_choices_class, to a name
    # that does not resolve.
    script = inductor_config.codegen_config()
    (line,) = (s for s in script.splitlines() if "._post_fusion_custom_pass = " in s)
    saved = pickle.loads(inductor_config.save_config())
    with inductor_config.patch(_post_fusion_custom_pass=None):
        exec(line, {"torch": torch})
        for remade in (
            inductor_config._post_fusion_custom_pass,
            saved["_post_fusion_custom_pass"],
        ):
            assert isinstance(remade, fusion_plan.LeastTraffic)
